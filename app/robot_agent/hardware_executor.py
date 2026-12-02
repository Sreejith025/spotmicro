"""
SpotMicro Robot Agent - Safety-Gated Hardware Servo Executor
=============================================================
Bridges authenticated high-level RobotAgent commands validated by
LocalSafetyAuthority to the 4-channel PCA9685 ServoController (CH0-CH3).

SAFETY CONSTRAINTS:
- Hardware execution is DISABLED by default (SPOTMICRO_HARDWARE_ENABLED=false).
- Only high-level commands: FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT, STOP.
- Maps ONLY to predefined conservative static test poses on CH0-CH3.
- Refuses movement if:
    - emergency stop is active
    - watchdog is stale
    - robot agent is disconnected
    - command is invalid or unauthorized by LocalSafetyAuthority
    - hardware is disabled
    - any target channel is outside CH0-CH3
- STOP and Emergency Stop immediately release CH0-CH3.
- Never logs tokens, credentials, or secrets.
"""

from __future__ import annotations

import logging
import threading
from typing import Any, Dict, List, Optional, Tuple

try:
    from hardware.config import ACTIVE_SERVO_CHANNELS, COMMAND_TEST_POSES
    from hardware.servo_controller import ServoController
except ImportError:
    from servo_controller import ServoController  # type: ignore
    from config import ACTIVE_SERVO_CHANNELS, COMMAND_TEST_POSES  # type: ignore

try:
    from app.robot_agent.safety_authority import LocalSafetyAuthority, NavCommand
    from app.robot_agent.watchdog import SoftwareWatchdog
except ImportError:
    from robot_agent.safety_authority import LocalSafetyAuthority, NavCommand
    from robot_agent.watchdog import SoftwareWatchdog

logger = logging.getLogger("SpotMicroRobotAgent.HardwareExecutor")

SUPPORTED_MOVEMENT_COMMANDS = frozenset({
    NavCommand.FORWARD,
    NavCommand.BACKWARD,
    NavCommand.TURN_LEFT,
    NavCommand.TURN_RIGHT,
})


class HardwareServoExecutor:
    """
    Safety-gated executor translating authorized high-level NavCommands
    into conservative CH0-CH3 servo test poses.
    """

    def __init__(
        self,
        enabled: bool = False,
        servo_controller: Optional[ServoController] = None,
        command_poses: Optional[Dict[str, Dict[int, float]]] = None,
    ):
        self._lock = threading.Lock()
        self._hardware_enabled: bool = bool(enabled)
        self._hardware_ready: bool = False
        self._init_error: Optional[str] = None
        self._allowed_channels: Tuple[int, ...] = tuple(ACTIVE_SERVO_CHANNELS)
        self._last_affected_channels: List[int] = []
        self._last_execution_status: str = "idle"

        source_poses = command_poses if command_poses is not None else COMMAND_TEST_POSES
        self._command_poses: Dict[str, Dict[int, float]] = {
            k: dict(v) for k, v in source_poses.items()
        }

        self._controller: Optional[ServoController] = servo_controller
        if self._hardware_enabled:
            if self._controller is None:
                try:
                    self._controller = ServoController(
                        allowed_channels=self._allowed_channels,
                        enabled=True,
                    )
                    self._hardware_ready = bool(self._controller.is_initialized)
                    if not self._hardware_ready:
                        self._init_error = "ServoController did not report initialized"
                except Exception as e:
                    self._hardware_ready = False
                    self._init_error = str(e)
                    logger.error(
                        f"hardware_enabled=True, hardware_ready=False (initialization failed): {e}. "
                        "Hardware execution disabled fail-closed."
                    )
            else:
                try:
                    self._controller.enabled = True
                    initialized = bool(self._controller.initialize())
                    self._hardware_ready = bool(initialized and self._controller.is_initialized)
                    if not self._hardware_ready:
                        self._init_error = "Injected ServoController failed to initialize"
                except Exception as e:
                    self._hardware_ready = False
                    self._init_error = str(e)
                    logger.error(
                        f"hardware_enabled=True, hardware_ready=False (controller initialization failed): {e}. "
                        "Hardware execution disabled fail-closed."
                    )
        else:
            if self._controller is not None:
                self._controller.enabled = False
            logger.info(
                "HardwareServoExecutor initialized with hardware execution DISABLED "
                "(SPOTMICRO_HARDWARE_ENABLED=false). No physical PWM will be generated."
            )

    @property
    def hardware_enabled(self) -> bool:
        """Software permission flag (SPOTMICRO_HARDWARE_ENABLED)."""
        with self._lock:
            return self._hardware_enabled

    @property
    def hardware_ready(self) -> bool:
        """True only when hardware is enabled and controller initialized without error."""
        with self._lock:
            return bool(
                self._hardware_enabled
                and self._hardware_ready
                and self._init_error is None
                and self._controller is not None
                and self._controller.is_initialized
            )

    @property
    def enabled(self) -> bool:
        return self.hardware_ready

    @property
    def allowed_channels(self) -> Tuple[int, ...]:
        return self._allowed_channels

    @property
    def init_error(self) -> Optional[str]:
        with self._lock:
            return self._init_error

    def _validate_pose_channels(self, pose: Dict[int, float]) -> Tuple[bool, List[int], str]:
        if not isinstance(pose, dict) or not pose:
            return False, [], "Pose mapping is empty or invalid"
        channels = sorted(pose.keys())
        for ch in channels:
            if isinstance(ch, bool) or not isinstance(ch, int) or ch not in self._allowed_channels:
                return (
                    False,
                    channels,
                    f"Channel {ch!r} rejected: outside allowed channels {list(self._allowed_channels)}",
                )
        return True, channels, "ok"

    def stop_and_release(self, reason: str = "STOP commanded") -> bool:
        """
        Immediately stops/releases CH0-CH3. Always accepted.
        Generates zero PWM when hardware execution is disabled.
        """
        with self._lock:
            if not self._hardware_enabled or not self._hardware_ready or self._controller is None:
                self._last_affected_channels = []
                self._last_execution_status = f"noop_disabled ({reason})"
                logger.info(
                    f"Command=STOP, hardware_enabled={self._hardware_enabled}, hardware_ready={self._hardware_ready}, "
                    f"channels=[], result=success (hardware execution inactive; no PWM generated; reason={reason})"
                )
                return True

            try:
                released = self._controller.release_all()
                self._last_affected_channels = list(released)
                self._last_execution_status = f"released ({reason})"
                logger.info(
                    f"Command=STOP, hardware_enabled=True, channels={released}, "
                    f"result=success ({reason})"
                )
                return True
            except Exception as e:
                self._last_execution_status = f"release_error ({e})"
                logger.error(
                    f"Command=STOP, hardware_enabled=True, channels={list(self._allowed_channels)}, "
                    f"result=failure, error={e}"
                )
                return False

    def emergency_stop(self, reason: str = "Emergency stop active") -> bool:
        """
        Immediately releases CH0-CH3 on emergency stop.
        Releases controller channels whenever a controller is initialized.
        """
        with self._lock:
            if self._controller is None or (not self._hardware_ready and not self._controller.is_initialized):
                self._last_affected_channels = []
                self._last_execution_status = f"estop_noop_disabled ({reason})"
                logger.warning(
                    f"Command=EMERGENCY_STOP, hardware_enabled={self._hardware_enabled}, "
                    f"hardware_ready={self._hardware_ready}, channels=[], "
                    f"result=success (hardware inactive; no PWM generated; reason={reason})"
                )
                return True

            try:
                released = self._controller.release_all()
                self._last_affected_channels = list(released)
                self._last_execution_status = f"estop_released ({reason})"
                logger.warning(
                    f"Command=EMERGENCY_STOP, hardware_enabled={self._hardware_enabled}, channels={released}, "
                    f"result=released ({reason})"
                )
                return True
            except Exception as e:
                self._last_execution_status = f"estop_release_error ({e})"
                logger.error(
                    f"Command=EMERGENCY_STOP, hardware_enabled={self._hardware_enabled}, "
                    f"channels={list(self._allowed_channels)}, result=failure, error={e}"
                )
                return False

    def execute_command(
        self,
        safety_authority: LocalSafetyAuthority,
        watchdog: SoftwareWatchdog,
        is_connected: bool,
        command: NavCommand,
    ) -> Tuple[bool, str]:
        """
        Executes a high-level command ONLY after verifying all safety preconditions:
        1. STOP is always accepted and releases CH0-CH3.
        2. Emergency stop must NOT be active.
        3. LocalSafetyAuthority must authorize the exact command (not SAFE_IDLE).
        4. RobotAgent must be connected/authenticated.
        5. SoftwareWatchdog must NOT be stale.
        6. Command must be in {FORWARD, BACKWARD, TURN_LEFT, TURN_RIGHT}.
        7. Hardware execution must be explicitly enabled (SPOTMICRO_HARDWARE_ENABLED=true).
        8. Target channels must be strictly within CH0-CH3.
        """
        if not isinstance(command, NavCommand):
            reason = f"Invalid command type: {command!r}"
            logger.warning(
                f"Command={command!r}, hardware_enabled={self.enabled}, channels=[], "
                f"result=rejected, reason={reason}"
            )
            self.stop_and_release(reason)
            return False, reason

        # STOP is always accepted
        if command == NavCommand.STOP:
            ok = self.stop_and_release("STOP command accepted")
            return ok, "STOP executed: channels released."

        # Gate 1: Emergency Stop check
        if safety_authority.emergency_stop:
            reason = "Emergency stop is active"
            logger.warning(
                f"Command={command.value}, hardware_enabled={self.enabled}, channels=[], "
                f"result=rejected, reason={reason}"
            )
            self.emergency_stop(reason)
            return False, f"Refused: {reason}"

        # Gate 2: LocalSafetyAuthority authorization check (never bypass safety authority)
        if safety_authority.current_command != command or safety_authority.is_safe_idle:
            reason = (
                f"Command '{command.value}' not authorized by LocalSafetyAuthority "
                f"(current={safety_authority.current_command.value}, safe_idle={safety_authority.is_safe_idle})"
            )
            logger.warning(
                f"Command={command.value}, hardware_enabled={self.enabled}, channels=[], "
                f"result=rejected, reason={reason}"
            )
            self.stop_and_release("Unauthorized hardware command")
            return False, f"Refused: {reason}"

        # Gate 3: Connected/authenticated check
        if not is_connected:
            reason = "Robot agent is disconnected"
            logger.warning(
                f"Command={command.value}, hardware_enabled={self.enabled}, channels=[], "
                f"result=rejected, reason={reason}"
            )
            self.stop_and_release(reason)
            return False, f"Refused: {reason}"

        # Gate 4: Watchdog staleness check
        if watchdog.is_stale or not watchdog.check():
            reason = "Software watchdog is stale"
            logger.warning(
                f"Command={command.value}, hardware_enabled={self.enabled}, channels=[], "
                f"result=rejected, reason={reason}"
            )
            self.stop_and_release(reason)
            return False, f"Refused: {reason}"

        # Gate 5: Command must be one of the supported high-level movement poses
        if command not in SUPPORTED_MOVEMENT_COMMANDS or command.value not in self._command_poses:
            reason = f"Unsupported hardware command '{command.value}'"
            logger.warning(
                f"Command={command.value}, hardware_enabled={self.enabled}, channels=[], "
                f"result=rejected, reason={reason}"
            )
            self.stop_and_release(reason)
            return False, f"Refused: {reason}"

        pose = self._command_poses[command.value]

        # Gate 6: Hardware enable flag & initialization readiness protection
        with self._lock:
            if not self._hardware_enabled or not safety_authority.hardware_active:
                self._last_affected_channels = []
                self._last_execution_status = f"skipped_disabled ({command.value})"
                logger.info(
                    f"Command={command.value}, hardware_enabled={self._hardware_enabled}, "
                    f"hardware_ready={self._hardware_ready}, channels=[], "
                    "result=skipped (hardware execution is disabled or inactive; no servo PWM generated)"
                )
                return False, "Hardware execution is disabled (SPOTMICRO_HARDWARE_ENABLED=false)."

            if not self._hardware_ready or self._controller is None or not self._controller.is_initialized:
                reason = self._init_error or "ServoController is not initialized"
                self._last_affected_channels = []
                self._last_execution_status = f"not_ready ({reason})"
                logger.error(
                    f"Command={command.value}, hardware_enabled=True, hardware_ready=False, channels=[], "
                    f"result=rejected, reason={reason}"
                )
                return False, f"Refused: {reason}"

            # Gate 7: Channel whitelist check (CH0-CH3 only)
            channels_ok, channels_list, ch_err = self._validate_pose_channels(pose)
            if not channels_ok:
                self._last_affected_channels = []
                self._last_execution_status = f"rejected ({ch_err})"
                logger.error(
                    f"Command={command.value}, hardware_enabled=True, channels={channels_list}, "
                    f"result=rejected, reason={ch_err}"
                )
                self._controller.release_all()
                return False, f"Refused: {ch_err}"

            # Execute conservative static pose
            try:
                applied = self._controller.set_pose(pose)
                if applied:
                    self._last_affected_channels = channels_list
                    self._last_execution_status = f"executed ({command.value})"
                    logger.info(
                        f"Command={command.value}, hardware_enabled=True, channels={channels_list}, "
                        "result=success"
                    )
                    return True, f"Executed {command.value} pose on channels {channels_list}"
                else:
                    self._last_affected_channels = []
                    self._last_execution_status = f"disabled ({command.value})"
                    logger.info(
                        f"Command={command.value}, hardware_enabled=False, channels=[], "
                        "result=skipped (controller disabled)"
                    )
                    return False, "ServoController reported hardware disabled."
            except Exception as e:
                self._last_execution_status = f"failure ({e})"
                logger.error(
                    f"Command={command.value}, hardware_enabled=True, channels={channels_list}, "
                    f"result=failure, reason={e}"
                )
                try:
                    self._controller.release_all()
                except Exception:
                    pass
                return False, f"Hardware execution error: {e}"

    def process_and_execute(
        self,
        safety_authority: LocalSafetyAuthority,
        watchdog: SoftwareWatchdog,
        is_connected: bool,
        payload: Any,
    ) -> Tuple[bool, NavCommand, str]:
        """
        Routes an incoming command payload through LocalSafetyAuthority first,
        then forwards the resulting authorized NavCommand to hardware execution.
        """
        ok, cmd, msg = safety_authority.process_command(payload)
        if not ok:
            self.stop_and_release(f"Safety authority rejected command: {msg}")
            return False, cmd, msg

        if cmd == NavCommand.STOP:
            self.stop_and_release("STOP command processed")
            return True, NavCommand.STOP, msg

        hw_ok, hw_msg = self.execute_command(
            safety_authority=safety_authority,
            watchdog=watchdog,
            is_connected=is_connected,
            command=cmd,
        )
        return hw_ok, cmd, hw_msg

    def shutdown(self):
        """Releases CH0-CH3 and safely closes the ServoController."""
        with self._lock:
            if self._controller is not None:
                try:
                    self._controller.close()
                except Exception as e:
                    logger.error(f"Error closing ServoController: {e}")
            self._hardware_ready = False
            self._last_affected_channels = []
            self._last_execution_status = "shutdown"
            logger.info("HardwareServoExecutor shut down cleanly.")

    def get_status(self) -> Dict[str, Any]:
        """Returns non-sensitive hardware execution status."""
        with self._lock:
            ctrl_ready = bool(
                self._hardware_enabled
                and self._hardware_ready
                and self._init_error is None
                and self._controller is not None
                and self._controller.is_initialized
            )
            return {
                "hardware_enabled": self._hardware_enabled,
                "hardware_ready": ctrl_ready,
                "allowed_channels": list(self._allowed_channels),
                "controller_initialized": bool(self._controller and self._controller.is_initialized),
                "init_error": self._init_error,
                "last_affected_channels": list(self._last_affected_channels),
                "last_execution_status": self._last_execution_status,
            }

