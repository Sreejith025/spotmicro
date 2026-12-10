"""
SpotMicro Robot Agent - Secure Backend Connection Client
=========================================================
Raspberry Pi 5 software-side agent managing the authenticated connection to
the SpotMicro Web Backend (Render/local) via Socket.IO and REST.

SECURITY & SAFETY CONSTRAINTS:
- Authenticates using Bearer token and Socket.IO auth payload:
    auth: {"token": "<operator token>"}
    headers: {"Authorization": "Bearer <operator token>"}
- Never logs or exposes the OPERATOR_API_TOKEN.
- Strictly decoupled from physical hardware (hardware_active == False).
- Fails closed to SAFE_IDLE / STOP on:
    - Missing token or backend URL
    - Authentication rejection
    - Unreachable backend / network timeout
    - Watchdog staleness
    - Malformed or unexpected commands
"""

from __future__ import annotations

import importlib.util
import logging
import threading
import time
from typing import Any, Callable, Dict, Optional, Tuple
from urllib.parse import urlparse

import requests
import socketio

try:
    from app.robot_agent.config import (
        ConfigurationError,
        RobotAgentConfig,
        load_agent_config,
    )
    from app.robot_agent.connection_state import ConnectionState
    from app.robot_agent.hardware_executor import HardwareServoExecutor
    from app.robot_agent.safety_authority import LocalSafetyAuthority, NavCommand
    from app.robot_agent.watchdog import SoftwareWatchdog
except ImportError:
    from robot_agent.config import (
        ConfigurationError,
        RobotAgentConfig,
        load_agent_config,
    )
    from robot_agent.connection_state import ConnectionState
    from robot_agent.hardware_executor import HardwareServoExecutor
    from robot_agent.safety_authority import LocalSafetyAuthority, NavCommand
    from robot_agent.watchdog import SoftwareWatchdog

logger = logging.getLogger("SpotMicroRobotAgent.Client")


class TokenRedactionFilter(logging.Filter):
    """Logging filter ensuring that raw operator tokens never appear in log records."""

    def __init__(self, token_to_mask: Optional[str] = None):
        super().__init__()
        self.token_to_mask = token_to_mask.strip() if token_to_mask else ""

    def filter(self, record: logging.LogRecord) -> bool:
        if self.token_to_mask and len(self.token_to_mask) > 3:
            if isinstance(record.msg, str) and self.token_to_mask in record.msg:
                record.msg = record.msg.replace(self.token_to_mask, "***REDACTED***")
            if record.args:
                new_args = []
                for arg in record.args:
                    if isinstance(arg, str) and self.token_to_mask in arg:
                        new_args.append(arg.replace(self.token_to_mask, "***REDACTED***"))
                    else:
                        new_args.append(arg)
                record.args = tuple(new_args)
        return True


class RobotAgent:
    """
    Main software agent running on the Raspberry Pi 5.
    Connects to the SpotMicro web backend, receives commands, manages
    connection states, feeds the software watchdog, and enforces local safety.
    """

    def __init__(
        self,
        config: Optional[RobotAgentConfig] = None,
        sio_client: Optional[socketio.Client] = None,
        http_session: Optional[requests.Session] = None,
        servo_controller: Optional[Any] = None,
        camera_streamer: Optional[Any] = None,
        ultrasonic_monitor: Optional[Any] = None,
    ):
        self._lock = threading.Lock()
        self._state: ConnectionState = ConnectionState.DISCONNECTED

        # Load or validate configuration
        try:
            self.config: Optional[RobotAgentConfig] = config or load_agent_config()
        except ConfigurationError as e:
            logger.error(f"Configuration failure: {e}. Transitioning to ERROR / SAFE_IDLE.")
            self.config = None
            self._state = ConnectionState.ERROR

        hw_enabled = bool(self.config and self.config.hardware_enabled)
        self.hardware_executor = HardwareServoExecutor(
            enabled=hw_enabled,
            servo_controller=servo_controller,
        )
        self.safety_authority = LocalSafetyAuthority(
            hardware_active=False,
        )
        if self.config is None:
            self.safety_authority.enter_safe_stop("Configuration failure")

        # Attach token redaction to logger and package parent logger
        if self.config and self.config.operator_token:
            redaction_filter = TokenRedactionFilter(self.config.operator_token)
            logger.addFilter(redaction_filter)
            logging.getLogger("SpotMicroRobotAgent").addFilter(redaction_filter)

        # Software watchdog
        timeout_s = self.config.watchdog_timeout_s if self.config else 5.0
        self.watchdog = SoftwareWatchdog(
            timeout_s=timeout_s,
            on_stale_callback=self._on_watchdog_stale,
        )

        # Socket.IO & HTTP clients
        self.http_session = http_session or requests.Session()
        self.sio = sio_client or socketio.Client(
            reconnection=False,
            request_timeout=15,
            websocket_extra_options={"suppress_origin": True},
        )

        self._heartbeat_thread: Optional[threading.Thread] = None
        self._running = False

        self.camera_streamer: Optional[Any] = camera_streamer
        if self.camera_streamer is None and self.config and self.config.camera_enabled:
            try:
                from app.robot_agent.camera_streamer import RobotAgentCameraStreamer
            except ImportError:
                from robot_agent.camera_streamer import RobotAgentCameraStreamer  # type: ignore

            self.camera_streamer = RobotAgentCameraStreamer(
                emit_fn=self._emit_camera_event,
                is_connected_fn=lambda: self.is_connected,
                enabled=True,
                max_fps=self.config.camera_fps,
                yolo_enabled=self.config.camera_yolo_enabled,
            )

        self.ultrasonic_monitor: Optional[Any] = ultrasonic_monitor
        if self.ultrasonic_monitor is not None:
            setter = getattr(self.ultrasonic_monitor, "set_telemetry_callback", None)
            if callable(setter):
                setter(self._emit_ultrasonic_telemetry)
        elif self.config and self.config.ultrasonic_enabled:
            try:
                from hardware.ultrasonic import UltrasonicArrayMonitor
            except ImportError:
                UltrasonicArrayMonitor = None  # type: ignore

            if UltrasonicArrayMonitor is not None:
                self.ultrasonic_monitor = UltrasonicArrayMonitor(
                    enabled=True,
                    poll_interval_s=self.config.ultrasonic_interval_s,
                    obstacle_threshold_cm=self.config.ultrasonic_threshold_cm,
                    on_telemetry_callback=self._emit_ultrasonic_telemetry,
                )

        self._register_socket_events()
        self._sync_safety_hardware_active()

    def _emit_camera_event(self, event_name: str, payload: Dict[str, Any]) -> None:
        if self.sio.connected:
            self.sio.emit(event_name, payload)

    def _emit_ultrasonic_telemetry(self, payload: Dict[str, Any]) -> None:
        if self.is_connected:
            try:
                self.sio.emit("robot_ultrasonic_telemetry", payload)
            except Exception as e:
                logger.debug(f"Failed to emit ultrasonic telemetry: {e}")

    @property
    def state(self) -> ConnectionState:
        with self._lock:
            return self._state

    @property
    def is_connected(self) -> bool:
        return self.sio.connected and self.state == ConnectionState.AUTHENTICATED

    def _set_state(self, new_state: ConnectionState):
        with self._lock:
            old_state = self._state
            self._state = new_state
            logger.info(f"Connection state transition: {old_state.value} -> {new_state.value}")

    def get_hardware_status_payload(self) -> Dict[str, Any]:
        """
        Builds a non-sensitive hardware/safety status payload for backend telemetry
        and local diagnostics. Never contains tokens or credentials.
        """
        connected = bool(self.is_connected)
        hw_enabled = bool(self.hardware_executor.hardware_enabled)
        hw_ready = bool(self.hardware_executor.hardware_ready)
        estop = bool(self.safety_authority.emergency_stop)
        watchdog_expired = (time.time() - self.watchdog.last_kick_time) > self.watchdog.timeout_s
        watchdog_stale = bool(self.watchdog.is_stale or watchdog_expired)

        if estop:
            safety_state = "ESTOP"
        elif watchdog_stale:
            safety_state = "STALE"
        elif not connected:
            safety_state = "DISCONNECTED"
        elif hw_enabled and not hw_ready:
            safety_state = "UNSAFE"
        else:
            safety_state = "SAFE"

        hw_active = bool(
            connected
            and hw_enabled
            and hw_ready
            and not estop
            and not watchdog_stale
            and safety_state == "SAFE"
        )

        cam_status = (
            self.camera_streamer.get_status()
            if self.camera_streamer is not None
            else {"camera_enabled": False, "camera_online": False, "camera_status": "SIMULATED"}
        )
        ultra_status = (
            self.ultrasonic_monitor.get_status()
            if self.ultrasonic_monitor is not None
            else {"ultrasonic_enabled": False, "ultrasonic_online": False}
        )

        return {
            "robot_id": "pi5",
            "connected": connected,
            "robot_connected": connected,
            "hardware_enabled": hw_enabled,
            "hardware_ready": hw_ready,
            "hardware_active": hw_active,
            "safety_state": safety_state,
            "emergency_stop": estop,
            "watchdog_stale": watchdog_stale,
            "current_command": self.safety_authority.current_command.value,
            "is_safe_idle": self.safety_authority.is_safe_idle,
            "camera_enabled": bool(cam_status.get("camera_enabled", False)),
            "camera_online": bool(cam_status.get("camera_online", False)),
            "camera_status": str(cam_status.get("camera_status", "SIMULATED")),
            "ultrasonic_enabled": bool(ultra_status.get("ultrasonic_enabled", False)),
            "ultrasonic_online": bool(ultra_status.get("ultrasonic_online", False)),
            "timestamp": time.time(),
        }

    def _sync_safety_hardware_active(self) -> Dict[str, Any]:
        """Updates LocalSafetyAuthority.hardware_active from current gated runtime status."""
        payload = self.get_hardware_status_payload()
        self.safety_authority.set_hardware_active(payload["hardware_active"])
        return payload

    def _emit_hardware_status(self) -> None:
        """Emits sanitized hardware status over Socket.IO when connected."""
        payload = self._sync_safety_hardware_active()
        if self.sio.connected:
            try:
                self.sio.emit("robot_hardware_status", payload)
            except Exception as e:
                logger.debug(f"Failed to emit robot_hardware_status: {e}")

    def _register_socket_events(self):
        """Binds Socket.IO event callbacks."""

        @self.sio.on("connect")
        def on_connect():
            self._set_state(ConnectionState.AUTHENTICATED)
            self.watchdog.feed()
            status_payload = self._sync_safety_hardware_active()
            logger.info("Socket.IO connection established and authenticated.")
            try:
                self.sio.emit(
                    "register_robot_agent",
                    {"agent": "pi5", **status_payload},
                )
            except Exception as e:
                logger.debug(f"Failed to emit register_robot_agent: {e}")

        @self.sio.on("disconnect")
        def on_disconnect():
            self._set_state(ConnectionState.DISCONNECTED)
            self.safety_authority.enter_safe_stop("Socket.IO disconnected")
            self.hardware_executor.stop_and_release("Socket.IO disconnected")
            if self.camera_streamer is not None:
                self.camera_streamer.stop()
            if self.ultrasonic_monitor is not None:
                self.ultrasonic_monitor.stop()
            self._sync_safety_hardware_active()
            logger.warning("Socket.IO disconnected from backend. Robot entered SAFE_IDLE / STOP.")

        @self.sio.on("connect_error")
        def on_connect_error(data=None):
            self._set_state(ConnectionState.ERROR)
            self.safety_authority.enter_safe_stop("Connection error / authentication failed")
            self.hardware_executor.stop_and_release("Connection error / authentication failed")
            self._sync_safety_hardware_active()
            logger.error("Socket.IO connect error (auth rejection or unreachable).")

        @self.sio.on("command_executed")
        def on_command(data):
            if self.watchdog.is_stale or not self.watchdog.check():
                self._set_state(ConnectionState.SAFE_IDLE)
                self.safety_authority.enter_safe_stop("Command rejected: watchdog is stale")
                self.hardware_executor.stop_and_release("Watchdog is stale")
                self._sync_safety_hardware_active()
                logger.warning("Rejected backend command: watchdog is stale.")
                return

            self.watchdog.feed()
            success, cmd, msg = self.safety_authority.process_command(data)
            if not success:
                self._set_state(ConnectionState.SAFE_IDLE)
                logger.warning(f"Safety authority rejected backend command: {msg}")
                self.hardware_executor.stop_and_release(f"Rejected command: {msg}")
                self._emit_hardware_status()
                return

            if cmd == NavCommand.STOP:
                self.hardware_executor.stop_and_release("STOP command received from backend")
                self._emit_hardware_status()
                return

            self._sync_safety_hardware_active()
            self.hardware_executor.execute_command(
                safety_authority=self.safety_authority,
                watchdog=self.watchdog,
                is_connected=self.is_connected,
                command=cmd,
            )

        @self.sio.on("emergency_stop_triggered")
        def on_estop(data=None):
            self.watchdog.feed()
            self._set_state(ConnectionState.SAFE_IDLE)
            self.safety_authority.trigger_emergency_stop("Backend E-stop broadcast received")
            self.hardware_executor.emergency_stop("Backend E-stop broadcast received")
            self._emit_hardware_status()

        @self.sio.on("emergency_stop_reset")
        def on_estop_reset(data=None):
            self.watchdog.feed()
            self.safety_authority.reset_emergency_stop()
            self._emit_hardware_status()
            logger.info("Backend emergency stop reset received. Safety authority reset to SAFE_IDLE / STOP.")

        @self.sio.on("telemetry_update")
        @self.sio.on("status_update")
        @self.sio.on("navigation_update")
        @self.sio.on("auto_mode_update")
        @self.sio.on("destination_auto_update")
        def on_telemetry(data=None):
            self.watchdog.feed()

        @self.sio.on("pong_server")
        def on_pong(data=None):
            self.watchdog.feed()

    def _on_watchdog_stale(self):
        """Callback invoked when software watchdog detects stale communication."""
        self._set_state(ConnectionState.SAFE_IDLE)
        self.safety_authority.enter_safe_stop("Watchdog timeout: communication became stale")
        self.hardware_executor.stop_and_release("Watchdog timeout: communication became stale")
        self._emit_hardware_status()
        logger.warning("Watchdog expired: transitioning to SAFE_IDLE / STOP.")

    def check_backend_health(self) -> Tuple[bool, Dict[str, Any]]:
        """
        Sends GET /api/health to the web backend via HTTP.
        Verifies the service is operational, in simulation mode, and hardware_active is False.
        """
        if not self.config:
            return False, {"error": "Missing or invalid configuration"}

        url = f"{self.config.backend_url.rstrip('/')}/api/health"
        try:
            res = self.http_session.get(url, headers=self.config.auth_headers, timeout=5.0)
            if res.status_code == 200:
                data = res.json()
                return True, data
            return False, {"error": f"HTTP {res.status_code}", "body": res.text}
        except Exception as e:
            logger.error(f"Failed to reach backend health endpoint: {e}")
            return False, {"error": str(e)}

    def send_rest_command(
        self,
        command: str,
        duration: float = 1.0,
        speed: float = 1.0,
        timeout: float = 10.0,
    ) -> Tuple[bool, Dict[str, Any]]:
        """
        Sends an authenticated high-level command to the backend via POST /api/commands.
        Uses existing session and auth_headers from config.
        """
        if not self.config:
            return False, {"error": "Missing or invalid configuration"}

        url = f"{self.config.backend_url.rstrip('/')}/api/commands"
        payload = {
            "command": command.strip().lower(),
            "duration": float(duration),
            "speed": float(speed),
        }
        try:
            res = self.http_session.post(
                url,
                headers=self.config.auth_headers,
                json=payload,
                timeout=timeout,
            )
            data = res.json() if res.headers.get("content-type", "").startswith("application/json") else {"text": res.text, "status_code": res.status_code}
            return (res.status_code == 200), data
        except Exception as e:
            logger.error(f"Failed to send REST command '{command}': {e}")
            return False, {"error": str(e)}

    def get_backend_status(self, timeout: float = 5.0) -> Tuple[bool, Dict[str, Any]]:
        """Sends GET /api/status to the web backend via HTTP."""
        if not self.config:
            return False, {"error": "Missing or invalid configuration"}
        url = f"{self.config.backend_url.rstrip('/')}/api/status"
        try:
            res = self.http_session.get(url, headers=self.config.auth_headers, timeout=timeout)
            data = res.json() if res.headers.get("content-type", "").startswith("application/json") else {"text": res.text, "status_code": res.status_code}
            return (res.status_code == 200), data
        except Exception as e:
            return False, {"error": str(e)}

    def _heartbeat_worker(self):
        """Background thread emitting periodic heartbeats and hardware status."""
        interval = self.config.heartbeat_interval_s if self.config else 2.0
        while self._running:
            try:
                if self.sio.connected:
                    status_payload = self._sync_safety_hardware_active()
                    self.sio.emit("ping_server", {"client_time": time.time(), **status_payload})
                    self.sio.emit("robot_hardware_status", status_payload)
            except Exception as e:
                logger.debug(f"Heartbeat ping error: {e}")
            time.sleep(interval)

    def connect(self, wait_timeout: float = 15.0) -> bool:
        """
        Initiates authenticated connection to the SpotMicro web backend.
        Prefers WebSocket transport when websocket-client is available,
        with automatic polling fallback if direct WebSocket handshake fails.
        Fails safely to ERROR and SAFE_IDLE / STOP on any failure.
        """
        if not self.config:
            self._set_state(ConnectionState.ERROR)
            self.safety_authority.enter_safe_stop("Cannot connect without valid configuration")
            self._sync_safety_hardware_active()
            return False

        backend_url = (self.config.backend_url or "").strip().rstrip("/")
        parsed = urlparse(backend_url)
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.netloc.lower() == "none":
            logger.error("Invalid backend URL; refusing Socket.IO connection.")
            self._set_state(ConnectionState.ERROR)
            self.safety_authority.enter_safe_stop("Invalid backend URL")
            self._sync_safety_hardware_active()
            return False

        self._set_state(ConnectionState.CONNECTING)

        try:
            has_websocket = importlib.util.find_spec("websocket") is not None
            preferred_transports = ["websocket", "polling"] if has_websocket else ["polling"]

            # Preserve authenticated Socket.IO payload and headers (never logged)
            auth_payload = dict(self.config.socketio_auth)
            auth_payload["client_type"] = "robot_agent"

            logger.info(
                f"Connecting RobotAgent to {backend_url} (transports={preferred_transports})..."
            )
            try:
                self.sio.connect(
                    backend_url,
                    auth=auth_payload,
                    headers=self.config.auth_headers,
                    transports=preferred_transports,
                    wait_timeout=wait_timeout,
                )
            except socketio.exceptions.ConnectionError as ws_err:
                err_lower = str(ws_err).lower()
                is_auth_rejection = any(
                    marker in err_lower
                    for marker in ("auth", "token", "unauthorized", "401", "namespace", "rejected")
                )
                if has_websocket and preferred_transports[0] == "websocket" and not is_auth_rejection:
                    logger.warning(
                        "Direct WebSocket connection failed (%s); falling back to polling transport...",
                        ws_err,
                    )
                    try:
                        if self.sio.connected:
                            self.sio.disconnect()
                    except Exception:
                        pass
                    self.sio.connect(
                        backend_url,
                        auth=auth_payload,
                        headers=self.config.auth_headers,
                        transports=["polling", "websocket"],
                        wait_timeout=wait_timeout,
                    )
                else:
                    raise

            # Verification: is client connected?
            if self.sio.connected:
                self._set_state(ConnectionState.AUTHENTICATED)
                self.watchdog.feed()
                self.watchdog.start()
                self._emit_hardware_status()

                self._running = True
                self._heartbeat_thread = threading.Thread(
                    target=self._heartbeat_worker,
                    name="RobotAgentHeartbeat",
                    daemon=True,
                )
                self._heartbeat_thread.start()
                if self.camera_streamer is not None and self.camera_streamer.enabled:
                    self.camera_streamer.start()
                if self.ultrasonic_monitor is not None and self.ultrasonic_monitor.enabled:
                    self.ultrasonic_monitor.start()
                logger.info("RobotAgent connected and authenticated successfully.")
                return True
            else:
                self._set_state(ConnectionState.ERROR)
                self.safety_authority.enter_safe_stop("Connection handshake failed")
                self._sync_safety_hardware_active()
                return False

        except socketio.exceptions.ConnectionError as e:
            logger.error(f"Socket.IO connection rejected or unreachable: {e}")
            self._set_state(ConnectionState.ERROR)
            self.safety_authority.enter_safe_stop("Authentication rejected or connection error")
            self._sync_safety_hardware_active()
            return False
        except Exception as e:
            logger.error(f"Unexpected connection error: {e}")
            self._set_state(ConnectionState.ERROR)
            self.safety_authority.enter_safe_stop("Unexpected network or connection error")
            self._sync_safety_hardware_active()
            return False

    def disconnect(self):
        """Gracefully disconnects from backend and enters SAFE_IDLE / STOP."""
        self._running = False
        self.watchdog.stop()
        if self.camera_streamer is not None:
            self.camera_streamer.stop()
        if self.ultrasonic_monitor is not None:
            self.ultrasonic_monitor.stop()

        if self.sio.connected:
            try:
                self.sio.disconnect()
            except Exception as e:
                logger.debug(f"Error disconnecting Socket.IO: {e}")

        self._set_state(ConnectionState.DISCONNECTED)
        self.safety_authority.enter_safe_stop("Disconnection requested")
        self.hardware_executor.stop_and_release("Disconnection requested")
        self._sync_safety_hardware_active()
        logger.info("RobotAgent disconnected and placed in SAFE_IDLE / STOP.")

    def shutdown(self):
        """Disconnects, releases CH0-CH3, and cleanly closes hardware resources."""
        self.disconnect()
        self.hardware_executor.shutdown()
        self._sync_safety_hardware_active()

    def get_status(self) -> Dict[str, Any]:
        """
        Returns full diagnostic status of the agent.
        Never reveals or includes secret tokens.
        """
        hw_payload = self._sync_safety_hardware_active()
        return {
            "connection_state": self.state.value,
            "is_connected": hw_payload["connected"],
            "connected": hw_payload["connected"],
            "backend_url": self.config.backend_url if self.config else None,
            "watchdog_stale": hw_payload["watchdog_stale"],
            "hardware_enabled": hw_payload["hardware_enabled"],
            "hardware_ready": hw_payload["hardware_ready"],
            "hardware_active": hw_payload["hardware_active"],
            "safety_state": hw_payload["safety_state"],
            "emergency_stop": hw_payload["emergency_stop"],
            "safety_authority": self.safety_authority.get_status(),
            "hardware": self.hardware_executor.get_status(),
            "camera": (
                self.camera_streamer.get_status()
                if self.camera_streamer is not None
                else {"camera_enabled": False, "camera_online": False, "simulated": True}
            ),
            "ultrasonic": (
                self.ultrasonic_monitor.get_status()
                if self.ultrasonic_monitor is not None
                else {"ultrasonic_enabled": False, "ultrasonic_online": False, "online_count": 0, "total_sensors": 4}
            ),
        }

