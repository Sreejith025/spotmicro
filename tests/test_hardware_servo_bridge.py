"""
SpotMicro Stage 3 Hardware Integration Unit & Safety Tests
==========================================================
Verifies the safety-gated 4-channel PCA9685 hardware execution layer
(CH0-CH3 only, address 0x40, 50 Hz) using a pure-Python fake PCA9685 driver.

SAFETY CONSTRAINTS:
- Automated tests NEVER import board, busio, adafruit_pca9685, or RPi.GPIO.
- Automated tests NEVER move physical servos.
- SPOTMICRO_HARDWARE_ENABLED defaults to false.
"""

from __future__ import annotations

import io
import logging
import os
import sys
import time
import unittest
from pathlib import Path
from typing import Dict, List
from unittest.mock import MagicMock, patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

import requests
import socketio

from app.robot_agent.client import RobotAgent
from app.robot_agent.config import ConfigurationError, RobotAgentConfig, load_agent_config
from app.robot_agent.connection_state import ConnectionState
from app.robot_agent.hardware_executor import HardwareServoExecutor
from app.robot_agent.safety_authority import LocalSafetyAuthority, NavCommand
from app.robot_agent.watchdog import SoftwareWatchdog
from hardware.config import (
    ACTIVE_SERVO_CHANNELS,
    COMMAND_TEST_POSES,
    PCA9685_ADDRESS,
    SERVO_FREQUENCY,
    SERVO_MAX_SAFE_ANGLE,
    SERVO_MIN_SAFE_ANGLE,
)
from hardware.servo_controller import ServoController


class FakeChannel:
    """In-memory mock PCA9685 channel recording duty_cycle history."""

    def __init__(self, index: int):
        self.index = index
        self._duty_cycle: int = 0
        self.writes: List[int] = []

    @property
    def duty_cycle(self) -> int:
        return self._duty_cycle

    @duty_cycle.setter
    def duty_cycle(self, value: int):
        self._duty_cycle = int(value)
        self.writes.append(int(value))


class FakePCA9685:
    """In-memory mock PCA9685 16-channel driver (no I2C hardware access)."""

    def __init__(self, address: int = 0x40):
        self.address = address
        self.frequency = 0
        self.channels: List[FakeChannel] = [FakeChannel(i) for i in range(16)]
        self.deinit_called = False

    def deinit(self):
        self.deinit_called = True


class TestHardwareConfigAndDefaults(unittest.TestCase):
    """Verifies hardware configuration defaults and conservative limits."""

    def test_hardware_enabled_defaults_to_false(self):
        with patch.dict(
            os.environ,
            {
                "SPOTMICRO_BACKEND_URL": "https://spotmicro-backend.onrender.com",
                "SPOTMICRO_OPERATOR_API_TOKEN": "test-token-default-hw",
            },
            clear=True,
        ):
            cfg = load_agent_config()
            self.assertFalse(cfg.hardware_enabled)

    def test_invalid_hardware_enabled_env_fails_closed(self):
        with patch.dict(
            os.environ,
            {
                "SPOTMICRO_BACKEND_URL": "https://spotmicro-backend.onrender.com",
                "SPOTMICRO_OPERATOR_API_TOKEN": "test-token-invalid-hw",
                "SPOTMICRO_HARDWARE_ENABLED": "maybe",
            },
            clear=True,
        ):
            with self.assertRaises(ConfigurationError):
                load_agent_config()

    def test_conservative_angle_limits_and_channels(self):
        self.assertEqual(PCA9685_ADDRESS, 0x40)
        self.assertEqual(SERVO_FREQUENCY, 50)
        self.assertEqual(ACTIVE_SERVO_CHANNELS, (0, 1, 2, 3))
        self.assertGreater(SERVO_MIN_SAFE_ANGLE, 0.0)
        self.assertLess(SERVO_MAX_SAFE_ANGLE, 180.0)

        for cmd_name, pose in COMMAND_TEST_POSES.items():
            self.assertEqual(set(pose.keys()), {0, 1, 2, 3}, f"{cmd_name} must target CH0-CH3 only")
            for ch, angle in pose.items():
                self.assertGreaterEqual(angle, SERVO_MIN_SAFE_ANGLE)
                self.assertLessEqual(angle, SERVO_MAX_SAFE_ANGLE)


class TestServoControllerSafety(unittest.TestCase):
    """Verifies low-level ServoController constraints (0x40, 50Hz, CH0-CH3, safe limits)."""

    def test_hardware_disabled_generates_no_pwm_and_no_imports(self):
        fake_pca = FakePCA9685()
        controller = ServoController(enabled=False, pca=fake_pca)

        self.assertFalse(controller.enabled)
        self.assertFalse(controller.is_initialized)
        self.assertFalse(controller.set_angle(0, 90.0))
        self.assertFalse(controller.set_pose({0: 90.0, 1: 90.0, 2: 90.0, 3: 90.0}))

        for ch in fake_pca.channels:
            self.assertEqual(ch.writes, [])

        for forbidden in ("adafruit_pca9685", "board", "busio", "RPi.GPIO"):
            self.assertNotIn(forbidden, sys.modules)

    def test_hardware_enabled_controls_only_ch0_to_ch3(self):
        fake_pca = FakePCA9685()
        controller = ServoController(enabled=True, pca=fake_pca)

        self.assertTrue(controller.enabled)
        self.assertTrue(controller.is_initialized)
        self.assertEqual(fake_pca.frequency, 50)
        self.assertEqual(controller.address, 0x40)

        self.assertTrue(controller.set_pose({0: 105.0, 1: 75.0, 2: 105.0, 3: 75.0}))

        for ch in range(4):
            self.assertEqual(len(fake_pca.channels[ch].writes), 1)
            self.assertGreater(fake_pca.channels[ch].duty_cycle, 0)
        for ch in range(4, 16):
            self.assertEqual(fake_pca.channels[ch].writes, [])

    def test_channel_outside_0_to_3_rejected(self):
        fake_pca = FakePCA9685()
        controller = ServoController(enabled=True, pca=fake_pca)

        for bad_ch in (-1, 4, 5, 11, 15, 99, True, "0"):
            with self.subTest(bad_ch=bad_ch):
                with self.assertRaises(ValueError):
                    controller.set_angle(bad_ch, 90.0)  # type: ignore[arg-type]
                with self.assertRaises(ValueError):
                    controller.release(bad_ch)  # type: ignore[arg-type]

        # Atomic pose validation: channel 4 in pose prevents ANY channel from moving
        with self.assertRaises(ValueError):
            controller.set_pose({0: 90.0, 4: 90.0})
        self.assertEqual(fake_pca.channels[0].writes, [])

    def test_conservative_angle_clamping(self):
        fake_pca = FakePCA9685()
        controller = ServoController(enabled=True, pca=fake_pca)

        # Attempting extreme 0 or 180 degrees clamps to conservative limits
        controller.set_angle(0, 0.0)
        dc_min = fake_pca.channels[0].duty_cycle

        controller2 = ServoController(enabled=True, pca=FakePCA9685())
        controller2.set_angle(0, SERVO_MIN_SAFE_ANGLE)
        self.assertEqual(dc_min, controller2.pca.channels[0].duty_cycle)

        controller.set_angle(1, 180.0)
        dc_max = fake_pca.channels[1].duty_cycle
        controller2.set_angle(1, SERVO_MAX_SAFE_ANGLE)
        self.assertEqual(dc_max, controller2.pca.channels[1].duty_cycle)

    def test_release_all_and_close_zero_pwm_and_deinit(self):
        fake_pca = FakePCA9685()
        controller = ServoController(enabled=True, pca=fake_pca)
        controller.set_pose({0: 100.0, 1: 80.0, 2: 100.0, 3: 80.0})

        released = controller.release_all()
        self.assertEqual(released, [0, 1, 2, 3])
        for ch in range(4):
            self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)

        controller.close()
        self.assertTrue(fake_pca.deinit_called)
        self.assertFalse(controller.enabled)
        self.assertFalse(controller.is_initialized)


class TestHardwareRobotAgentIntegration(unittest.TestCase):
    """Tests full RobotAgent -> LocalSafetyAuthority -> HardwareServoExecutor -> ServoController flow."""

    def setUp(self):
        self.test_token = "stage3-hardware-test-token-secret-123"

    def _build_agent(self, hardware_enabled: bool, connected: bool = True):
        fake_pca = FakePCA9685()
        servo_ctrl = ServoController(enabled=hardware_enabled, pca=fake_pca)
        cfg = RobotAgentConfig(
            backend_url="https://spotmicro-backend.onrender.com",
            operator_token=self.test_token,
            watchdog_timeout_s=0.3,
            heartbeat_interval_s=0.1,
            hardware_enabled=hardware_enabled,
        )

        mock_sio = MagicMock(spec=socketio.Client)
        mock_sio.connected = connected
        handlers = {}

        def mock_on(event):
            def decorator(func):
                handlers[event] = func
                return func
            return decorator

        mock_sio.on.side_effect = mock_on
        mock_http = MagicMock(spec=requests.Session)

        agent = RobotAgent(
            config=cfg,
            sio_client=mock_sio,
            http_session=mock_http,
            servo_controller=servo_ctrl,
        )
        return agent, fake_pca, servo_ctrl, mock_sio, handlers

    def test_01_hardware_disabled_no_pwm_and_clear_log(self):
        """1. hardware disabled -> no PWM and logs state hardware execution is disabled."""
        log_stream = io.StringIO()
        handler = logging.StreamHandler(log_stream)
        hw_logger = logging.getLogger("SpotMicroRobotAgent.HardwareExecutor")
        hw_logger.addHandler(handler)
        hw_logger.setLevel(logging.INFO)

        try:
            agent, fake_pca, _, _, handlers = self._build_agent(hardware_enabled=False, connected=True)
            agent.connect()
            self.assertFalse(agent.safety_authority.hardware_active)
            self.assertFalse(agent.hardware_executor.enabled)

            handlers["command_executed"]({"command": "forward"})

            # Safety layer processed the command, but ZERO PWM generated
            self.assertEqual(agent.safety_authority.current_command, NavCommand.FORWARD)
            for ch in fake_pca.channels:
                self.assertEqual(ch.writes, [])

            logs = log_stream.getvalue().lower()
            self.assertIn("disabled", logs)
            self.assertNotIn(self.test_token, logs)
        finally:
            hw_logger.removeHandler(handler)
            agent.shutdown()

    def test_02_hardware_enabled_only_ch0_to_ch3_for_high_level_commands(self):
        """2. hardware enabled -> executes high-level commands ONLY on CH0-CH3."""
        agent, fake_pca, _, _, handlers = self._build_agent(hardware_enabled=True, connected=True)
        try:
            agent.connect()
            self.assertTrue(agent.safety_authority.hardware_active)
            self.assertTrue(agent.hardware_executor.enabled)

            for cmd_str in ("forward", "backward", "left", "right"):
                handlers["command_executed"]({"command": cmd_str})
                for ch in range(4):
                    self.assertGreater(fake_pca.channels[ch].duty_cycle, 0)
                for ch in range(4, 16):
                    self.assertEqual(fake_pca.channels[ch].writes, [])
        finally:
            agent.shutdown()

    def test_03_invalid_or_unsupported_command_no_movement(self):
        """3. invalid/malformed/unsupported/raw-angle command -> no movement & released."""
        agent, fake_pca, _, _, handlers = self._build_agent(hardware_enabled=True, connected=True)
        try:
            agent.connect()
            # Start with a valid forward pose
            handlers["command_executed"]({"command": "forward"})
            writes_after_forward = [len(fake_pca.channels[i].writes) for i in range(4)]

            # Invalid, raw angle, malformed, and unsupported commands must release/stop
            for bad_payload in (
                {"command": "SET_SERVO_ANGLE_90"},
                {"command": "jump"},
                {"command": "wait"},
                {"command": "avoid_obstacle"},
                {"angles": {0: 180}},
                None,
            ):
                handlers["command_executed"](bad_payload)
                for ch in range(4):
                    self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
                for ch in range(4, 16):
                    self.assertEqual(fake_pca.channels[ch].writes, [])

            # Re-check no non-zero PWM was written during bad payloads
            for ch in range(4):
                non_zero_writes = [w for w in fake_pca.channels[ch].writes[writes_after_forward[ch]:] if w != 0]
                self.assertEqual(non_zero_writes, [])
        finally:
            agent.shutdown()

    def test_04_emergency_stop_releases_all_four_channels(self):
        """4. emergency stop -> all four channels immediately released and further movement blocked."""
        agent, fake_pca, _, _, handlers = self._build_agent(hardware_enabled=True, connected=True)
        try:
            agent.connect()
            handlers["command_executed"]({"command": "forward"})
            for ch in range(4):
                self.assertGreater(fake_pca.channels[ch].duty_cycle, 0)

            handlers["emergency_stop_triggered"]({"message": "Operator E-Stop"})
            self.assertTrue(agent.safety_authority.emergency_stop)
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)

            # Subsequent forward command blocked while E-stop active
            handlers["command_executed"]({"command": "forward"})
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
        finally:
            agent.shutdown()

    def test_05_stop_releases_all_four_channels_and_always_accepted(self):
        """5. STOP -> all four channels released, even during E-stop or disconnect."""
        agent, fake_pca, _, mock_sio, handlers = self._build_agent(hardware_enabled=True, connected=True)
        try:
            agent.connect()
            handlers["command_executed"]({"command": "backward"})
            for ch in range(4):
                self.assertGreater(fake_pca.channels[ch].duty_cycle, 0)

            handlers["command_executed"]({"command": "stop"})
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)

            # STOP still accepted under emergency stop and disconnect
            agent.safety_authority.trigger_emergency_stop("Lock")
            mock_sio.connected = False
            ok, msg = agent.hardware_executor.execute_command(
                agent.safety_authority,
                agent.watchdog,
                is_connected=False,
                command=NavCommand.STOP,
            )
            self.assertTrue(ok)
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
        finally:
            agent.shutdown()

    def test_06_watchdog_stale_blocks_movement_and_releases(self):
        """6. watchdog stale -> refuses movement and releases CH0-CH3."""
        agent, fake_pca, _, _, handlers = self._build_agent(hardware_enabled=True, connected=True)
        try:
            agent.connect()
            handlers["command_executed"]({"command": "forward"})
            for ch in range(4):
                self.assertGreater(fake_pca.channels[ch].duty_cycle, 0)

            # Force watchdog expiration
            time.sleep(0.35)
            agent._on_watchdog_stale()
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)

            # Delayed forward command while watchdog is stale must NOT move servos
            handlers["command_executed"]({"command": "forward"})
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
        finally:
            agent.shutdown()

    def test_07_disconnected_robot_blocks_movement_and_releases(self):
        """7. disconnected robot -> refuses movement and releases CH0-CH3."""
        agent, fake_pca, _, mock_sio, handlers = self._build_agent(hardware_enabled=True, connected=True)
        try:
            agent.connect()
            handlers["command_executed"]({"command": "turn_left"})
            for ch in range(4):
                self.assertGreater(fake_pca.channels[ch].duty_cycle, 0)

            # Disconnect immediately stops/releases servos
            handlers["disconnect"]()
            mock_sio.connected = False
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)

            # Movement attempt while disconnected is refused
            ok, reason = agent.hardware_executor.execute_command(
                agent.safety_authority,
                agent.watchdog,
                is_connected=False,
                command=NavCommand.FORWARD,
            )
            self.assertFalse(ok)
            self.assertIn("not authorized", reason.lower())
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
        finally:
            agent.shutdown()

    def test_08_channel_outside_0_to_3_rejected_by_executor(self):
        """8. channel outside 0-3 -> rejected by executor before any PWM is written."""
        fake_pca = FakePCA9685()
        servo_ctrl = ServoController(enabled=True, pca=fake_pca)
        bad_poses = {
            "FORWARD": {0: 100.0, 4: 100.0},
            "BACKWARD": {0: 80.0},
            "TURN_LEFT": {0: 80.0},
            "TURN_RIGHT": {0: 100.0},
        }
        executor = HardwareServoExecutor(
            enabled=True,
            servo_controller=servo_ctrl,
            command_poses=bad_poses,
        )
        safety = LocalSafetyAuthority(hardware_active=True)
        watchdog = SoftwareWatchdog(timeout_s=2.0)

        safety.process_command("forward")
        ok, msg = executor.execute_command(safety, watchdog, is_connected=True, command=NavCommand.FORWARD)

        self.assertFalse(ok)
        self.assertIn("outside allowed", msg.lower())
        for ch in fake_pca.channels:
            non_zero = [w for w in ch.writes if w != 0]
            self.assertEqual(non_zero, [])

    def test_cannot_bypass_local_safety_authority(self):
        """Direct HardwareServoExecutor call without LocalSafetyAuthority authorization is refused."""
        agent, fake_pca, _, _, _ = self._build_agent(hardware_enabled=True, connected=True)
        try:
            agent.connect()
            # Safety authority is still in STOP/SAFE_IDLE
            ok, msg = agent.hardware_executor.execute_command(
                agent.safety_authority,
                agent.watchdog,
                is_connected=True,
                command=NavCommand.FORWARD,
            )
            self.assertFalse(ok)
            self.assertIn("LocalSafetyAuthority", msg)
            for ch in fake_pca.channels:
                non_zero = [w for w in ch.writes if w != 0]
                self.assertEqual(non_zero, [])
        finally:
            agent.shutdown()

    def test_no_hardware_modules_imported_during_tests(self):
        """Confirms physical hardware libraries remain absent from sys.modules."""
        for forbidden in ("adafruit_pca9685", "board", "busio", "RPi.GPIO"):
            self.assertNotIn(forbidden, sys.modules)


class TestDynamicHardwareStatusAndHeartbeat(unittest.TestCase):
    """
    Tests Scenarios A-H & Transport/Heartbeat reporting for RobotAgent dynamic
    hardware status distinction (hardware_enabled vs hardware_ready vs hardware_active).
    """

    def setUp(self):
        self.test_token = "stage4-status-test-token-789"

    def _make_agent(self, hardware_enabled: bool, servo_controller=None, sio_connected: bool = True):
        cfg = RobotAgentConfig(
            backend_url="https://spotmicro-backend.onrender.com",
            operator_token=self.test_token,
            watchdog_timeout_s=0.3,
            heartbeat_interval_s=0.08,
            hardware_enabled=hardware_enabled,
        )
        mock_sio = MagicMock(spec=socketio.Client)
        mock_sio.connected = sio_connected
        handlers = {}

        def mock_on(event):
            def decorator(func):
                handlers[event] = func
                return func
            return decorator

        mock_sio.on.side_effect = mock_on
        mock_http = MagicMock(spec=requests.Session)
        agent = RobotAgent(
            config=cfg,
            sio_client=mock_sio,
            http_session=mock_http,
            servo_controller=servo_controller,
        )
        return agent, mock_sio, handlers

    def test_A_default_simulation_status(self):
        """A. Default SPOTMICRO_HARDWARE_ENABLED=false -> disabled, not ready, inactive."""
        agent, _, _ = self._make_agent(hardware_enabled=False, servo_controller=None, sio_connected=False)
        try:
            st = agent.get_status()
            self.assertFalse(st["connected"])
            self.assertFalse(st["hardware_enabled"])
            self.assertFalse(st["hardware_ready"])
            self.assertFalse(st["hardware_active"])
            self.assertEqual(st["safety_state"], "DISCONNECTED")
            self.assertFalse(st["emergency_stop"])
        finally:
            agent.shutdown()

    def test_B_connected_but_hardware_disabled_reports_inactive(self):
        """B. Connected Robot Agent with hardware_enabled=false -> hardware_active=false."""
        fake_pca = FakePCA9685()
        ctrl = ServoController(enabled=False, pca=fake_pca)
        agent, mock_sio, _ = self._make_agent(hardware_enabled=False, servo_controller=ctrl, sio_connected=True)
        try:
            self.assertTrue(agent.connect())
            st = agent.get_status()
            self.assertTrue(st["connected"])
            self.assertFalse(st["hardware_enabled"])
            self.assertFalse(st["hardware_ready"])
            self.assertFalse(st["hardware_active"])
            self.assertEqual(st["safety_state"], "SAFE")
            for ch in fake_pca.channels:
                self.assertEqual(ch.writes, [])
        finally:
            agent.shutdown()

    def test_C_hardware_enabled_but_init_fails_is_fail_closed(self):
        """C. SPOTMICRO_HARDWARE_ENABLED=true but PCA9685 init fails -> enabled=True, ready=False, active=False."""
        broken_ctrl = MagicMock(spec=ServoController)
        broken_ctrl.is_initialized = False
        broken_ctrl.initialize.side_effect = OSError("I2C bus 1 / PCA9685 0x40 not found")

        agent, mock_sio, handlers = self._make_agent(
            hardware_enabled=True,
            servo_controller=broken_ctrl,
            sio_connected=True,
        )
        try:
            agent.connect()
            st = agent.get_status()
            self.assertTrue(st["hardware_enabled"])
            self.assertFalse(st["hardware_ready"])
            self.assertFalse(st["hardware_active"])
            self.assertEqual(st["safety_state"], "UNSAFE")
            self.assertFalse(agent.safety_authority.hardware_active)
            self.assertIn("not found", agent.hardware_executor.init_error or "")

            # Attempting forward command refuses safely
            handlers["command_executed"]({"command": "forward"})
            broken_ctrl.set_pose.assert_not_called()
        finally:
            agent.shutdown()

    def test_D_hardware_enabled_and_initialized_no_auto_movement(self):
        """D. Hardware enabled & initialized -> ready=True, active=True on connect, ZERO auto movement."""
        fake_pca = FakePCA9685()
        ctrl = ServoController(enabled=True, pca=fake_pca)
        agent, mock_sio, _ = self._make_agent(hardware_enabled=True, servo_controller=ctrl, sio_connected=True)
        try:
            # Before connect: active must remain False
            st_before = agent.get_status()
            self.assertTrue(st_before["hardware_enabled"])
            self.assertTrue(st_before["hardware_ready"])
            self.assertFalse(st_before["hardware_active"])

            self.assertTrue(agent.connect())
            st = agent.get_status()
            self.assertTrue(st["connected"])
            self.assertTrue(st["hardware_enabled"])
            self.assertTrue(st["hardware_ready"])
            self.assertTrue(st["hardware_active"])
            self.assertEqual(st["safety_state"], "SAFE")
            self.assertEqual(agent.safety_authority.current_command, NavCommand.STOP)
            self.assertTrue(agent.safety_authority.is_safe_idle)

            # Critical Requirement 8: ZERO servo PWM emitted on startup/connect
            for ch in fake_pca.channels:
                self.assertEqual(ch.writes, [])
        finally:
            agent.shutdown()

    def test_E_and_F_estop_and_reset_status_and_no_auto_resume(self):
        """E & F. E-stop forces hardware_active=False & safety_state=ESTOP; reset keeps SAFE_IDLE / STOP."""
        fake_pca = FakePCA9685()
        ctrl = ServoController(enabled=True, pca=fake_pca)
        agent, _, handlers = self._make_agent(hardware_enabled=True, servo_controller=ctrl, sio_connected=True)
        try:
            agent.connect()
            handlers["command_executed"]({"command": "forward"})
            for ch in range(4):
                self.assertGreater(fake_pca.channels[ch].duty_cycle, 0)

            # E. E-Stop
            handlers["emergency_stop_triggered"]({"message": "Operator E-Stop"})
            st_estop = agent.get_status()
            self.assertFalse(st_estop["hardware_active"])
            self.assertEqual(st_estop["safety_state"], "ESTOP")
            self.assertTrue(st_estop["emergency_stop"])
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)

            # F. Reset E-Stop -> SAFE_IDLE / STOP, no automatic movement
            handlers["emergency_stop_reset"]({"message": "Cleared"})
            self.assertEqual(agent.safety_authority.current_command, NavCommand.STOP)
            self.assertTrue(agent.safety_authority.is_safe_idle)
            self.assertFalse(agent.safety_authority.emergency_stop)
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
        finally:
            agent.shutdown()

    def test_G_disconnect_clears_hardware_active_and_stops(self):
        """G. Disconnect forces hardware_active=False, safety_state=DISCONNECTED, and STOP."""
        fake_pca = FakePCA9685()
        ctrl = ServoController(enabled=True, pca=fake_pca)
        agent, mock_sio, handlers = self._make_agent(hardware_enabled=True, servo_controller=ctrl, sio_connected=True)
        try:
            agent.connect()
            handlers["command_executed"]({"command": "forward"})

            handlers["disconnect"]()
            mock_sio.connected = False
            st = agent.get_status()
            self.assertFalse(st["connected"])
            self.assertFalse(st["hardware_active"])
            self.assertEqual(st["safety_state"], "DISCONNECTED")
            self.assertEqual(agent.safety_authority.current_command, NavCommand.STOP)
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
        finally:
            agent.shutdown()

    def test_H_watchdog_timeout_clears_hardware_active_and_stops(self):
        """H. Watchdog timeout forces hardware_active=False, safety_state=STALE, and STOP."""
        fake_pca = FakePCA9685()
        ctrl = ServoController(enabled=True, pca=fake_pca)
        agent, _, handlers = self._make_agent(hardware_enabled=True, servo_controller=ctrl, sio_connected=True)
        try:
            agent.connect()
            handlers["command_executed"]({"command": "forward"})
            time.sleep(0.35)
            agent._on_watchdog_stale()

            st = agent.get_status()
            self.assertFalse(st["hardware_active"])
            self.assertEqual(st["safety_state"], "STALE")
            self.assertEqual(agent.safety_authority.current_command, NavCommand.STOP)
            for ch in range(4):
                self.assertEqual(fake_pca.channels[ch].duty_cycle, 0)
        finally:
            agent.shutdown()

    def test_heartbeat_payload_contains_hardware_status_and_no_secrets(self):
        """Heartbeat emits robot_hardware_status with required fields and zero secrets."""
        fake_pca = FakePCA9685()
        ctrl = ServoController(enabled=True, pca=fake_pca)
        agent, mock_sio, _ = self._make_agent(hardware_enabled=True, servo_controller=ctrl, sio_connected=True)
        try:
            agent.connect()
            time.sleep(0.15)
            emitted_events = [call.args[0] for call in mock_sio.emit.call_args_list]
            self.assertIn("robot_hardware_status", emitted_events)
            self.assertIn("ping_server", emitted_events)

            hw_calls = [c for c in mock_sio.emit.call_args_list if c.args[0] == "robot_hardware_status"]
            payload = hw_calls[-1].args[1]
            for key in (
                "robot_id",
                "connected",
                "hardware_enabled",
                "hardware_ready",
                "hardware_active",
                "safety_state",
                "emergency_stop",
            ):
                self.assertIn(key, payload)
            self.assertNotIn(self.test_token, str(payload))
            self.assertNotIn("token", payload)
        finally:
            agent.shutdown()


if __name__ == "__main__":
    unittest.main()

