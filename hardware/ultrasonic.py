"""
SpotMicro Four-Direction HC-SR04 Ultrasonic Sensor Monitor (Raspberry Pi 5)
=============================================================================
Polls all four HC-SR04 sensors sequentially using gpiozero.DistanceSensor to
avoid acoustic cross-talk, handles missing echoes/exceptions safely, and emits
structured distance telemetry without blocking camera or RobotAgent loops.

Confirmed BCM GPIO Mapping:
- Front (J7):  TRIG=GPIO23, ECHO=GPIO24
- Rear  (J8):  TRIG=GPIO5,  ECHO=GPIO6
- Left  (J9):  TRIG=GPIO17, ECHO=GPIO27
- Right (J10): TRIG=GPIO22, ECHO=GPIO26

SAFETY RULES:
- Missing echoes, out-of-range values, and sensor exceptions are ALWAYS reported
  as None (JSON null) with valid=False — NEVER as a false 400 cm clear reading.
- Lazy-imports gpiozero only when monitoring starts (or accepts mock factory).
- Cleanly closes all GPIO resources on stop/shutdown.
- Does not touch servos, PCA9685, or actuator movement logic.
"""

from __future__ import annotations

import importlib
import logging
import math
import threading
import time
import warnings
from typing import Any, Callable, Dict, Optional, Tuple

try:
    from hardware.config import (
        ULTRASONIC_DEFAULT_THRESHOLD_CM,
        ULTRASONIC_MAX_DISTANCE_CM,
        ULTRASONIC_MIN_DISTANCE_CM,
        ULTRASONIC_PINS,
    )
except ImportError:
    ULTRASONIC_PINS = {
        "front": {"connector": "J7", "trig": 23, "echo": 24},
        "rear": {"connector": "J8", "trig": 5, "echo": 6},
        "left": {"connector": "J9", "trig": 17, "echo": 27},
        "right": {"connector": "J10", "trig": 22, "echo": 26},
    }
    ULTRASONIC_MIN_DISTANCE_CM = 2.0
    ULTRASONIC_MAX_DISTANCE_CM = 400.0
    ULTRASONIC_DEFAULT_THRESHOLD_CM = 30.0

logger = logging.getLogger("SpotMicroUltrasonic")

POLL_ORDER: Tuple[str, ...] = ("front", "rear", "left", "right")


def _stop_sensor_background_queue(sensor: Any) -> None:
    """
    Stops and detaches gpiozero SmoothedInputDevice._queue BEFORE trigger/echo
    pins are closed so background fill threads cannot dereference _trigger=None.
    """
    queue = getattr(sensor, "_queue", None)
    if queue is None:
        return
    stop_fn = getattr(queue, "stop", None)
    if callable(stop_fn):
        try:
            stop_fn()
        except (AttributeError, RuntimeError):
            pass
    try:
        sensor._queue = None
    except Exception:
        pass


class _ManagedDistanceSensor:
    """
    Synchronous lifecycle wrapper around gpiozero.DistanceSensor.
    - Stops the internal GPIOQueue background fill thread immediately after creation
      to eliminate parallel ultrasonic firing (cross-talk) and close-time races.
    - Synchronizes every single-shot _read() and idempotent close() under a lock.
    """

    def __init__(self, raw_sensor: Any, max_distance_m: float):
        self._sensor = raw_sensor
        self._max_distance_m = float(max_distance_m)
        self._lock = threading.Lock()
        self._closed = False
        _stop_sensor_background_queue(self._sensor)

    @property
    def distance(self) -> Optional[float]:
        with self._lock:
            sensor = self._sensor
            if self._closed or sensor is None:
                return None
            if getattr(sensor, "closed", False):
                return None
            if getattr(sensor, "_trigger", None) is None:
                return None

            read_fn = getattr(sensor, "_read", None)
            if callable(read_fn):
                raw_norm = read_fn()
                if raw_norm is None:
                    return None
                max_m = float(getattr(sensor, "max_distance", self._max_distance_m))
                return float(raw_norm) * max_m

            return getattr(sensor, "distance", None)

    def close(self) -> None:
        with self._lock:
            if self._closed:
                return
            self._closed = True
            sensor = self._sensor
            self._sensor = None

        if sensor is None:
            return
        _stop_sensor_background_queue(sensor)
        close_fn = getattr(sensor, "close", None)
        if callable(close_fn):
            close_fn()


def _default_gpiozero_sensor_factory(
    direction: str,
    trig_pin: int,
    echo_pin: int,
    max_distance_m: float,
) -> Any:
    """
    Lazily imports gpiozero.DistanceSensor, stops its background queue thread,
    and returns a synchronized single-shot wrapper.
    """
    gpiozero_mod = importlib.import_module("gpiozero")
    distance_sensor_cls = getattr(gpiozero_mod, "DistanceSensor")

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", message=".*no echo.*")
        raw_sensor = distance_sensor_cls(
            echo=echo_pin,
            trigger=trig_pin,
            max_distance=max_distance_m,
            queue_len=1,
            partial=False,
        )
        return _ManagedDistanceSensor(raw_sensor, max_distance_m=max_distance_m)


def _warning_is_no_echo(warning_record: warnings.WarningMessage) -> bool:
    """Returns True if a recorded warning indicates an ultrasonic echo timeout."""
    cat_name = getattr(warning_record.category, "__name__", "").lower()
    msg = str(warning_record.message).lower()
    return ("noecho" in cat_name) or ("no echo" in msg) or ("no_echo" in msg)


class UltrasonicArrayMonitor:
    """
    Non-blocking sequential poller for SpotMicro's four HC-SR04 sensors.
    """

    def __init__(
        self,
        enabled: bool = True,
        poll_interval_s: float = 0.25,
        inter_sensor_delay_s: float = 0.06,
        max_distance_m: float = ULTRASONIC_MAX_DISTANCE_CM / 100.0,
        min_distance_cm: float = ULTRASONIC_MIN_DISTANCE_CM,
        obstacle_threshold_cm: float = ULTRASONIC_DEFAULT_THRESHOLD_CM,
        pin_map: Optional[Dict[str, Dict[str, Any]]] = None,
        sensor_factory: Optional[Callable[[str, int, int, float], Any]] = None,
        on_telemetry_callback: Optional[Callable[[Dict[str, Any]], None]] = None,
        sleep_fn: Optional[Callable[[float], None]] = None,
    ):
        if poll_interval_s <= 0:
            raise ValueError("poll_interval_s must be strictly positive.")
        if inter_sensor_delay_s < 0:
            raise ValueError("inter_sensor_delay_s must be non-negative.")
        if max_distance_m <= 0:
            raise ValueError("max_distance_m must be strictly positive.")

        self._enabled = bool(enabled)
        self.poll_interval_s = float(poll_interval_s)
        self.inter_sensor_delay_s = float(inter_sensor_delay_s)
        self.max_distance_m = float(max_distance_m)
        self.max_distance_cm = self.max_distance_m * 100.0
        self.min_distance_cm = float(min_distance_cm)
        self.obstacle_threshold_cm = float(obstacle_threshold_cm)
        self.pin_map = {
            direction: dict(cfg)
            for direction, cfg in (pin_map or ULTRASONIC_PINS).items()
        }
        self._sensor_factory = sensor_factory or _default_gpiozero_sensor_factory
        self._on_telemetry = on_telemetry_callback
        self._sleep_fn = sleep_fn

        self._lock = threading.Lock()
        self._io_lock = threading.RLock()
        self._stop_event = threading.Event()
        self._running = False
        self._thread: Optional[threading.Thread] = None
        self._sensors: Dict[str, Any] = {}
        self._init_errors: Dict[str, str] = {}
        self._latest_telemetry: Optional[Dict[str, Any]] = None
        self._polls_completed = 0

    @property
    def enabled(self) -> bool:
        return self._enabled

    @property
    def is_running(self) -> bool:
        with self._lock:
            return self._running

    def set_telemetry_callback(self, callback: Optional[Callable[[Dict[str, Any]], None]]) -> None:
        """Sets or replaces the callback invoked when a fresh poll cycle completes."""
        with self._lock:
            self._on_telemetry = callback

    def _wait(self, seconds: float) -> None:
        if seconds <= 0:
            return
        if self._sleep_fn is not None:
            self._sleep_fn(seconds)
        else:
            self._stop_event.wait(seconds)

    def _init_sensors(self) -> int:
        """Initializes all configured HC-SR04 sensors cleanly; isolates per-sensor failures."""
        with self._io_lock:
            self._close_sensors()
            self._stop_event.clear()
            self._init_errors.clear()
            initialized = 0
            for direction in POLL_ORDER:
                cfg = self.pin_map.get(direction)
                if not cfg:
                    self._init_errors[direction] = "Missing pin configuration"
                    continue
                trig = int(cfg["trig"])
                echo = int(cfg["echo"])
                try:
                    sensor = self._sensor_factory(direction, trig, echo, self.max_distance_m)
                    if sensor is None:
                        self._init_errors[direction] = "Sensor factory returned None"
                        continue
                    self._sensors[direction] = sensor
                    self._init_errors.pop(direction, None)
                    initialized += 1
                except Exception as e:
                    self._init_errors[direction] = str(e)
                    logger.warning(
                        "Failed to initialize %s HC-SR04 (%s TRIG=GPIO%d ECHO=GPIO%d): %s",
                        direction,
                        cfg.get("connector", "?"),
                        trig,
                        echo,
                        e,
                    )
            return initialized

    def _close_sensors(self) -> None:
        """Stops any background sensor queues first, then closes all GPIO handles safely."""
        with self._io_lock:
            sensors_to_close = list(self._sensors.items())
            self._sensors.clear()
            for direction, sensor in sensors_to_close:
                if sensor is None:
                    continue
                _stop_sensor_background_queue(sensor)
                close_fn = getattr(sensor, "close", None)
                if callable(close_fn):
                    try:
                        close_fn()
                    except Exception as e:
                        logger.debug("Error closing %s ultrasonic sensor: %s", direction, e)

    def read_sensor(self, direction: str) -> Dict[str, Any]:
        """
        Reads one HC-SR04 sensor safely in centimetres.
        Never converts missing echoes or out-of-range timeouts into 400 cm.
        """
        cfg = self.pin_map.get(direction, {})
        connector = str(cfg.get("connector", "?"))
        trig_pin = cfg.get("trig")
        echo_pin = cfg.get("echo")

        base = {
            "connector": connector,
            "trig_pin": trig_pin,
            "echo_pin": echo_pin,
            "unit": "cm",
            "simulated": False,
        }

        with self._io_lock:
            if self._stop_event.is_set():
                return {
                    **base,
                    "distance_cm": None,
                    "valid": False,
                    "status": "unavailable",
                    "obstacle_warning": False,
                    "error": "Sensor monitor stopped",
                }

            sensor = self._sensors.get(direction)
            if sensor is None:
                return {
                    **base,
                    "distance_cm": None,
                    "valid": False,
                    "status": "error" if direction in self._init_errors else "unavailable",
                    "obstacle_warning": False,
                    "error": self._init_errors.get(direction, "Sensor not initialized"),
                }

            try:
                with warnings.catch_warnings(record=True) as caught:
                    warnings.simplefilter("always")
                    raw_metres = sensor.distance
            except Exception as e:
                return {
                    **base,
                    "distance_cm": None,
                    "valid": False,
                    "status": "error",
                    "obstacle_warning": False,
                    "error": str(e),
                }

        if any(_warning_is_no_echo(w) for w in caught):
            return {
                **base,
                "distance_cm": None,
                "valid": False,
                "status": "no_echo",
                "obstacle_warning": False,
                "error": "No echo received (timeout)",
            }

        if raw_metres is None or isinstance(raw_metres, bool):
            return {
                **base,
                "distance_cm": None,
                "valid": False,
                "status": "unavailable",
                "obstacle_warning": False,
                "error": "Unavailable reading",
            }

        try:
            metres_val = float(raw_metres)
        except (TypeError, ValueError):
            return {
                **base,
                "distance_cm": None,
                "valid": False,
                "status": "unavailable",
                "obstacle_warning": False,
                "error": "Non-numeric sensor output",
            }

        if not math.isfinite(metres_val):
            return {
                **base,
                "distance_cm": None,
                "valid": False,
                "status": "unavailable",
                "obstacle_warning": False,
                "error": "Non-finite sensor output",
            }

        dist_cm = round(metres_val * 100.0, 1)

        # gpiozero returns max_distance (4.0 m = 400.0 cm) when an echo times out;
        # never emit a false 400 cm clear reading for missing echoes.
        if dist_cm >= (self.max_distance_cm - 0.1):
            return {
                **base,
                "distance_cm": None,
                "valid": False,
                "status": "no_echo",
                "obstacle_warning": False,
                "error": "Echo timeout / max range (>= 400 cm) treated as unavailable",
            }

        if dist_cm < self.min_distance_cm:
            return {
                **base,
                "distance_cm": None,
                "valid": False,
                "status": "out_of_range",
                "obstacle_warning": False,
                "error": f"Below minimum HC-SR04 range ({dist_cm:.1f} cm < {self.min_distance_cm:.1f} cm)",
            }

        obstacle_warning = dist_cm < self.obstacle_threshold_cm
        return {
            **base,
            "distance_cm": dist_cm,
            "valid": True,
            "status": "obstacle" if obstacle_warning else "ok",
            "obstacle_warning": obstacle_warning,
            "error": None,
        }

    def poll_once(self) -> Dict[str, Any]:
        """
        Polls all 4 sensors sequentially with inter-sensor settle delays to prevent
        ultrasonic cross-talk, updates latest snapshot, and returns structured telemetry.
        """
        sensors_out: Dict[str, Dict[str, Any]] = {}
        for idx, direction in enumerate(POLL_ORDER):
            if self._stop_event.is_set():
                break
            sensors_out[direction] = self.read_sensor(direction)
            if idx < len(POLL_ORDER) - 1 and self.inter_sensor_delay_s > 0:
                self._wait(self.inter_sensor_delay_s)

        # Ensure all 4 keys exist even if stopped mid-cycle
        for direction in POLL_ORDER:
            if direction not in sensors_out:
                cfg = self.pin_map.get(direction, {})
                sensors_out[direction] = {
                    "connector": str(cfg.get("connector", "?")),
                    "trig_pin": cfg.get("trig"),
                    "echo_pin": cfg.get("echo"),
                    "distance_cm": None,
                    "valid": False,
                    "status": "unavailable",
                    "obstacle_warning": False,
                    "unit": "cm",
                    "simulated": False,
                    "error": "Polling stopped",
                }

        online_count = sum(1 for s in sensors_out.values() if s.get("valid"))
        any_warning = any(s.get("obstacle_warning") for s in sensors_out.values())
        if online_count == len(POLL_ORDER):
            overall_state = "LIVE"
        elif online_count > 0:
            overall_state = "DEGRADED"
        else:
            overall_state = "UNAVAILABLE"

        payload: Dict[str, Any] = {
            "robot_id": "pi5",
            "front_distance_cm": sensors_out["front"]["distance_cm"],
            "rear_distance_cm": sensors_out["rear"]["distance_cm"],
            "left_distance_cm": sensors_out["left"]["distance_cm"],
            "right_distance_cm": sensors_out["right"]["distance_cm"],
            "sensors": sensors_out,
            "sensor_status": {
                "enabled": self._enabled,
                "connected": online_count > 0,
                "state": overall_state,
                "online_count": online_count,
                "total_sensors": len(POLL_ORDER),
                "polling_interval_s": self.poll_interval_s,
                "inter_sensor_delay_s": self.inter_sensor_delay_s,
            },
            "obstacle_threshold_cm": self.obstacle_threshold_cm,
            "obstacle_detected": any_warning,
            "simulated": False,
            "timestamp": time.time(),
        }

        with self._lock:
            self._latest_telemetry = payload
            self._polls_completed += 1
            callback = self._on_telemetry

        if callback is not None and not self._stop_event.is_set():
            try:
                callback(payload)
            except Exception as e:
                logger.debug("Ultrasonic telemetry callback error: %s", e)

        return payload

    def _poll_loop(self) -> None:
        while not self._stop_event.is_set():
            cycle_start = time.perf_counter()
            self.poll_once()
            elapsed = time.perf_counter() - cycle_start
            remaining = max(0.01, self.poll_interval_s - elapsed)
            self._stop_event.wait(remaining)

    def start(self) -> bool:
        """Initializes GPIO sensors and starts background sequential polling."""
        if not self._enabled:
            logger.info("UltrasonicArrayMonitor disabled (SPOTMICRO_ULTRASONIC_ENABLED=false).")
            return False

        with self._lock:
            if self._running:
                return True

        self._stop_event.clear()
        initialized = self._init_sensors()
        if initialized == 0:
            logger.warning(
                "UltrasonicArrayMonitor could not initialize any HC-SR04 sensors; keeping telemetry UNAVAILABLE."
            )

        with self._lock:
            self._running = True
            self._thread = threading.Thread(
                target=self._poll_loop,
                name="RobotAgentUltrasonicPoll",
                daemon=True,
            )
            self._thread.start()

        logger.info(
            "UltrasonicArrayMonitor started (initialized=%d/4, interval=%.2fs, delay=%.3fs).",
            initialized,
            self.poll_interval_s,
            self.inter_sensor_delay_s,
        )
        return initialized > 0

    def stop(self) -> None:
        """Stops polling thread cleanly and closes all GPIO resources."""
        self._stop_event.set()
        with self._lock:
            was_running = self._running
            self._running = False
            thread = self._thread
            self._thread = None

        if thread is not None and thread.is_alive():
            thread.join(timeout=2.0)

        self._close_sensors()
        if was_running:
            logger.info("UltrasonicArrayMonitor stopped and GPIO resources closed.")

    def get_latest_telemetry(self) -> Optional[Dict[str, Any]]:
        """Returns the most recent telemetry snapshot, or None if not yet polled."""
        with self._lock:
            return dict(self._latest_telemetry) if self._latest_telemetry is not None else None

    def get_status(self) -> Dict[str, Any]:
        """Returns non-sensitive ultrasonic monitor status."""
        with self._lock:
            latest = self._latest_telemetry
            online_count = (
                latest["sensor_status"]["online_count"]
                if latest and isinstance(latest.get("sensor_status"), dict)
                else 0
            )
            return {
                "ultrasonic_enabled": self._enabled,
                "ultrasonic_online": bool(self._running and online_count > 0),
                "online_count": online_count,
                "total_sensors": len(POLL_ORDER),
                "running": self._running,
                "polls_completed": self._polls_completed,
                "init_errors": dict(self._init_errors),
            }

