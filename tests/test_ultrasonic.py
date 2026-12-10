"""
Unit Tests for SpotMicro Four-Direction HC-SR04 Ultrasonic Sensor Integration
=============================================================================
Verifies confirmed BCM GPIO mapping, sequential polling (anti-cross-talk),
valid cm readings, no-echo -> null handling (never false 400 cm), exception
isolation, clean GPIO resource shutdown, and non-blocking RobotAgent telemetry.

All tests run in software-only mode with mocked gpiozero DistanceSensor objects
and verify SPOTMICRO_HARDWARE_ENABLED=false / zero servo activation.
"""

from __future__ import annotations

import sys
import threading
import time
import types
import unittest
import warnings
from pathlib import Path
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hardware.config import ULTRASONIC_PINS
from hardware.ultrasonic import (
    POLL_ORDER,
    UltrasonicArrayMonitor,
    _ManagedDistanceSensor,
)
from app.robot_agent.client import RobotAgent
from app.robot_agent.config import RobotAgentConfig, load_agent_config


class _DistanceSensorNoEcho(UserWarning):
    """Mimics gpiozero.exc.DistanceSensorNoEcho warning."""


class _MockDistanceSensor:
    def __init__(self, distance_fn, name: str, log_list: list[str] | None = None):
        self._distance_fn = distance_fn
        self._name = name
        self._log_list = log_list
        self.closed = False

    @property
    def distance(self):
        if self._log_list is not None:
            self._log_list.append(self._name)
        return self._distance_fn()

    def close(self):
        self.closed = True


class TestUltrasonicIntegration(unittest.TestCase):
    def test_confirmed_bcm_gpio_mapping(self):
        expected = {
            "front": ("J7", 23, 24),
            "rear": ("J8", 5, 6),
            "left": ("J9", 17, 27),
            "right": ("J10", 22, 26),
        }
        self.assertEqual(set(ULTRASONIC_PINS.keys()), set(expected.keys()))
        for direction, (connector, trig, echo) in expected.items():
            cfg = ULTRASONIC_PINS[direction]
            self.assertEqual(cfg["connector"], connector)
            self.assertEqual(cfg["trig"], trig)
            self.assertEqual(cfg["echo"], echo)

    def test_sequential_polling_valid_readings_and_gpio_pin_wiring(self):
        poll_sequence: list[str] = []
        sleep_calls: list[float] = []
        created_pins: dict[str, tuple[int, int, float]] = {}

        def factory(direction: str, trig: int, echo: int, max_dist_m: float):
            created_pins[direction] = (trig, echo, max_dist_m)
            # Simulate 15 cm bench test across all 4 directions (0.15 m)
            return _MockDistanceSensor(lambda: 0.15, direction, poll_sequence)

        monitor = UltrasonicArrayMonitor(
            enabled=True,
            poll_interval_s=0.1,
            inter_sensor_delay_s=0.025,
            obstacle_threshold_cm=30.0,
            sensor_factory=factory,
            sleep_fn=sleep_calls.append,
        )
        monitor._init_sensors()
        try:
            payload = monitor.poll_once()
            self.assertEqual(tuple(poll_sequence), POLL_ORDER)
            self.assertEqual(sleep_calls, [0.025, 0.025, 0.025])
            self.assertEqual(created_pins["front"][:2], (23, 24))
            self.assertEqual(created_pins["rear"][:2], (5, 6))
            self.assertEqual(created_pins["left"][:2], (17, 27))
            self.assertEqual(created_pins["right"][:2], (22, 26))

            for d in POLL_ORDER:
                self.assertEqual(payload[f"{d}_distance_cm"], 15.0)
                self.assertTrue(payload["sensors"][d]["valid"])
                self.assertTrue(payload["sensors"][d]["obstacle_warning"])
                self.assertEqual(payload["sensors"][d]["status"], "obstacle")
            self.assertEqual(payload["sensor_status"]["state"], "LIVE")
            self.assertEqual(payload["sensor_status"]["online_count"], 4)
            self.assertTrue(payload["obstacle_detected"])
            self.assertFalse(payload["simulated"])
        finally:
            sensors_snapshot = dict(monitor._sensors)
            monitor.stop()
            for sensor in sensors_snapshot.values():
                self.assertTrue(sensor.closed)

    def test_no_echo_and_400cm_timeout_return_null_never_400(self):
        def factory(direction: str, _t: int, _e: int, _m: float):
            if direction == "front":
                # gpiozero emits DistanceSensorNoEcho warning and returns max_distance (4.0 m)
                def warn_no_echo():
                    warnings.warn("no echo received", _DistanceSensorNoEcho)
                    return 4.0

                return _MockDistanceSensor(warn_no_echo, direction)
            if direction == "rear":
                # Raw max range 4.0 m -> 400.0 cm without warning must still be rejected
                return _MockDistanceSensor(lambda: 4.0, direction)
            if direction == "left":
                return _MockDistanceSensor(lambda: None, direction)
            return _MockDistanceSensor(lambda: 0.85, direction)  # 85.0 cm valid clear

        monitor = UltrasonicArrayMonitor(
            enabled=True,
            inter_sensor_delay_s=0.0,
            obstacle_threshold_cm=30.0,
            sensor_factory=factory,
        )
        monitor._init_sensors()
        try:
            payload = monitor.poll_once()
            self.assertIsNone(payload["front_distance_cm"])
            self.assertFalse(payload["sensors"]["front"]["valid"])
            self.assertEqual(payload["sensors"]["front"]["status"], "no_echo")

            self.assertIsNone(payload["rear_distance_cm"])
            self.assertFalse(payload["sensors"]["rear"]["valid"])
            self.assertEqual(payload["sensors"]["rear"]["status"], "no_echo")

            self.assertIsNone(payload["left_distance_cm"])
            self.assertFalse(payload["sensors"]["left"]["valid"])
            self.assertEqual(payload["sensors"]["left"]["status"], "unavailable")

            self.assertEqual(payload["right_distance_cm"], 85.0)
            self.assertTrue(payload["sensors"]["right"]["valid"])
            self.assertFalse(payload["sensors"]["right"]["obstacle_warning"])
            self.assertEqual(payload["sensors"]["right"]["status"], "ok")
            self.assertEqual(payload["sensor_status"]["state"], "DEGRADED")
            self.assertEqual(payload["sensor_status"]["online_count"], 1)
        finally:
            monitor.stop()

    def test_sensor_exceptions_isolated_safely(self):
        def factory(direction: str, _t: int, _e: int, _m: float):
            if direction == "front":
                raise RuntimeError("GPIO pin busy")
            if direction == "left":
                def raise_read():
                    raise OSError("Echo pin timeout")
                return _MockDistanceSensor(raise_read, direction)
            return _MockDistanceSensor(lambda: 0.45, direction)

        monitor = UltrasonicArrayMonitor(
            enabled=True,
            inter_sensor_delay_s=0.0,
            sensor_factory=factory,
        )
        initialized = monitor._init_sensors()
        self.assertEqual(initialized, 3)
        try:
            payload = monitor.poll_once()
            self.assertIsNone(payload["front_distance_cm"])
            self.assertFalse(payload["sensors"]["front"]["valid"])
            self.assertEqual(payload["sensors"]["front"]["status"], "error")

            self.assertIsNone(payload["left_distance_cm"])
            self.assertFalse(payload["sensors"]["left"]["valid"])
            self.assertEqual(payload["sensors"]["left"]["status"], "error")

            self.assertEqual(payload["rear_distance_cm"], 45.0)
            self.assertEqual(payload["right_distance_cm"], 45.0)
        finally:
            monitor.stop()

    def test_robot_agent_emits_ultrasonic_telemetry_without_hardware_activation(self):
        mock_sio = MagicMock()
        mock_sio.connected = True

        def factory(direction: str, _t: int, _e: int, _m: float):
            return _MockDistanceSensor(lambda: 0.50, direction)

        monitor = UltrasonicArrayMonitor(
            enabled=True,
            poll_interval_s=0.05,
            inter_sensor_delay_s=0.005,
            obstacle_threshold_cm=30.0,
            sensor_factory=factory,
        )
        cfg = RobotAgentConfig(
            backend_url="https://spotmicro-backend.onrender.com",
            operator_token="ultrasonic-test-token-123",
            watchdog_timeout_s=2.0,
            heartbeat_interval_s=0.05,
            hardware_enabled=False,
            ultrasonic_enabled=True,
            ultrasonic_interval_s=0.05,
        )
        agent = RobotAgent(config=cfg, sio_client=mock_sio, ultrasonic_monitor=monitor)
        try:
            self.assertTrue(agent.connect())
            time.sleep(0.22)
            emitted = [c.args for c in mock_sio.emit.call_args_list]
            ultra_events = [args[1] for args in emitted if args[0] == "robot_ultrasonic_telemetry"]
            ping_events = [args[1] for args in emitted if args[0] == "ping_server"]

            self.assertGreaterEqual(len(ultra_events), 1)
            self.assertGreaterEqual(len(ping_events), 2)
            sample = ultra_events[-1]
            self.assertEqual(sample["front_distance_cm"], 50.0)
            self.assertEqual(sample["rear_distance_cm"], 50.0)
            self.assertEqual(sample["left_distance_cm"], 50.0)
            self.assertEqual(sample["right_distance_cm"], 50.0)
            self.assertIn("timestamp", sample)
            self.assertFalse(agent.safety_authority.hardware_active)
            for forbidden in ("adafruit_pca9685", "board", "busio", "RPi.GPIO"):
                self.assertNotIn(forbidden, sys.modules)
        finally:
            sensors_snapshot = dict(monitor._sensors)
            agent.shutdown()
            for sensor in sensors_snapshot.values():
                self.assertTrue(sensor.closed)

    def test_config_defaults_keep_hardware_disabled(self):
        cfg = load_agent_config(
            backend_url="https://spotmicro-backend.onrender.com",
            operator_token="tok-ultrasonic-cfg",
        )
        self.assertFalse(cfg.hardware_enabled)
        self.assertFalse(cfg.ultrasonic_enabled)

    def test_managed_distance_sensor_prevents_background_thread_trigger_race(self):
        """
        Reproduces gpiozero DistanceSensor's _queue + _trigger=None close race and
        verifies _ManagedDistanceSensor stops _queue immediately so zero background
        fill threads run in parallel or touch _trigger.pin after close().
        """
        thread_errors: list[Exception] = []
        active_queues: list[object] = []

        class _FakePin:
            state = False

        class _FakeTrigger:
            def __init__(self):
                self.pin = _FakePin()

            def close(self):
                self.pin = None

        class _FakeQueue(threading.Thread):
            def __init__(self, read_fn):
                super().__init__(daemon=True)
                self._read_fn = read_fn
                self.stopping = threading.Event()
                self.start()

            def run(self):
                while not self.stopping.is_set():
                    try:
                        self._read_fn()
                    except Exception as exc:
                        thread_errors.append(exc)
                        break
                    self.stopping.wait(0.005)

            def stop(self):
                self.stopping.set()
                if self.is_alive():
                    self.join(timeout=2.0)

        class _FakeGpioZeroDistanceSensor:
            def __init__(self, echo, trigger, max_distance=4.0, queue_len=1, partial=False):
                self.echo = echo
                self.trigger = trigger
                self.max_distance = max_distance
                self._trigger = _FakeTrigger()
                self.closed = False
                self._no_echo_mode = (echo == 6)  # Simulate Rear J8 missing echo
                self._queue = _FakeQueue(self._read)
                active_queues.append(self._queue)

            def _read(self):
                # Mirrors gpiozero DistanceSensor._read accessing self._trigger.pin.state
                self._trigger.pin.state = True
                self._trigger.pin.state = False
                if self._no_echo_mode:
                    warnings.warn("no echo received", _DistanceSensorNoEcho)
                    return 1.0
                return 0.15 / self.max_distance  # 15.0 cm normalized

            def close(self):
                # Intentionally reproduces gpiozero's close order (_trigger cleared first!)
                if self._trigger is not None:
                    self._trigger.close()
                self._trigger = None
                if getattr(self, "_queue", None) is not None:
                    self._queue.stop()
                    self._queue = None
                self.closed = True

        fake_mod = types.ModuleType("gpiozero")
        fake_mod.DistanceSensor = _FakeGpioZeroDistanceSensor

        with patch.dict(sys.modules, {"gpiozero": fake_mod}):
            monitor = UltrasonicArrayMonitor(enabled=True, inter_sensor_delay_s=0.0)
            self.assertEqual(monitor._init_sensors(), 4)
            # Every background _queue thread must already be stopped right after init
            for q in active_queues:
                self.assertFalse(q.is_alive())
            try:
                payload = monitor.poll_once()
                self.assertEqual(payload["front_distance_cm"], 15.0)
                self.assertIsNone(payload["rear_distance_cm"])
                self.assertEqual(payload["sensors"]["rear"]["status"], "no_echo")
                self.assertEqual(payload["left_distance_cm"], 15.0)
                self.assertEqual(payload["right_distance_cm"], 15.0)
                self.assertEqual(payload["sensor_status"]["online_count"], 3)
            finally:
                raw_handles = [
                    m._sensor
                    for m in monitor._sensors.values()
                    if isinstance(m, _ManagedDistanceSensor)
                ]
                monitor.stop()
                for raw in raw_handles:
                    self.assertTrue(raw.closed)

        self.assertEqual(thread_errors, [])

    def test_repeated_init_poll_shutdown_and_post_stop_safety(self):
        created: list[_MockDistanceSensor] = []

        def factory(direction: str, _t: int, _e: int, _m: float):
            sensor = _MockDistanceSensor(lambda: 0.25, direction)
            created.append(sensor)
            return sensor

        monitor = UltrasonicArrayMonitor(
            enabled=True,
            inter_sensor_delay_s=0.0,
            sensor_factory=factory,
        )

        for cycle in range(3):
            self.assertEqual(monitor._init_sensors(), 4)
            payload = monitor.poll_once()
            self.assertEqual(payload["front_distance_cm"], 25.0)
            self.assertEqual(payload["sensor_status"]["online_count"], 4)
            monitor.stop()
            self.assertTrue(all(s.closed for s in created))

            # Polling while stopped must never read closed GPIO handles
            after_stop = monitor.poll_once()
            for d in POLL_ORDER:
                self.assertIsNone(after_stop[f"{d}_distance_cm"])
                self.assertFalse(after_stop["sensors"][d]["valid"])

        # Background start/stop cycle cleanup
        self.assertTrue(monitor.start())
        time.sleep(0.12)
        monitor.stop()
        self.assertTrue(all(s.closed for s in created))


if __name__ == "__main__":
    unittest.main()

