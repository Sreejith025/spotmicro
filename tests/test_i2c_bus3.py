"""
SpotMicro I2C Bus 3 Migration & Hardware Diagnostics Unit Tests
===============================================================
Verifies centralized I2C Bus 3 configuration, ServoController and BNO055 IMU
bus-3 initialization, read-only diagnostics, and strict hardware module isolation
during software-only test runs.
"""

from __future__ import annotations

import os
import sys
import types
import unittest
from pathlib import Path
from unittest.mock import patch

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from hardware.config import (
    ACTIVE_SERVO_CHANNELS,
    BNO055_ADDRESS,
    BNO055_ADDRESSES,
    BNO055_ALTERNATE_ADDRESS,
    I2C_BUS,
    I2C_DEVICE_PATH,
    I2C_SCL_GPIO,
    I2C_SDA_GPIO,
    PCA9685_ADDRESS,
    PCA9685_ALL_CALL_ADDRESS,
    SERVO_CHANNELS,
    SERVO_FREQUENCY,
    SERVO_MAX_SAFE_ANGLE,
    SERVO_MIN_SAFE_ANGLE,
    SERVO_NEUTRAL_ANGLE,
)
from hardware.i2c_bus import create_i2c_bus, get_i2c_device_path
from hardware.i2c_diagnostics import (
    BNO055_EXPECTED_CHIP_ID,
    format_diagnostics_report,
    run_i2c_diagnostics,
)
from hardware.imu import IMU
from hardware.servo_controller import ServoController


class FakeI2CBus:
    """In-memory mock CircuitPython/Blinka I2C bus recording transactions."""

    def __init__(self, devices: dict[int, dict[int, int]] | None = None):
        self.devices = devices or {}
        self.writes: list[tuple[int, bytes]] = []
        self.reads: list[tuple[int, bytes]] = []
        self.locked = False
        self.deinit_called = False

    def try_lock(self) -> bool:
        if self.locked:
            return False
        self.locked = True
        return True

    def unlock(self) -> None:
        self.locked = False

    def scan(self) -> list[int]:
        return sorted(self.devices.keys())

    def writeto(self, address: int, buffer: bytes | bytearray, *, start: int = 0, end: int | None = None) -> None:
        self.writes.append((address, bytes(buffer[start:end])))

    def writeto_then_readfrom(
        self,
        address: int,
        out_buffer: bytes | bytearray,
        in_buffer: bytearray,
        *,
        out_start: int = 0,
        out_end: int | None = None,
        in_start: int = 0,
        in_end: int | None = None,
    ) -> None:
        out_bytes = bytes(out_buffer[out_start:out_end])
        self.reads.append((address, out_bytes))
        if address not in self.devices:
            raise OSError(f"Remote I/O error at 0x{address:02x}")
        reg = out_bytes[0] if out_bytes else 0
        val = self.devices[address].get(reg, 0x00)
        end_idx = len(in_buffer) if in_end is None else in_end
        for idx in range(in_start, end_idx):
            in_buffer[idx] = val

    def deinit(self) -> None:
        self.deinit_called = True


class _FakeChannel:
    def __init__(self):
        self._duty_cycle = 0
        self.writes: list[int] = []

    @property
    def duty_cycle(self) -> int:
        return self._duty_cycle

    @duty_cycle.setter
    def duty_cycle(self, value: int) -> None:
        self._duty_cycle = int(value)
        self.writes.append(int(value))


class TestCentralizedI2CBus3Config(unittest.TestCase):
    """Verifies central configuration values and preservation of servo settings."""

    def test_i2c_bus3_constants(self):
        self.assertEqual(I2C_BUS, 3)
        self.assertEqual(I2C_SDA_GPIO, 16)
        self.assertEqual(I2C_SCL_GPIO, 20)
        self.assertEqual(I2C_DEVICE_PATH, "/dev/i2c-3")
        self.assertEqual(get_i2c_device_path(), "/dev/i2c-3")
        self.assertEqual(PCA9685_ADDRESS, 0x40)
        self.assertEqual(PCA9685_ALL_CALL_ADDRESS, 0x70)
        self.assertEqual(BNO055_ADDRESS, 0x28)
        self.assertEqual(BNO055_ALTERNATE_ADDRESS, 0x29)
        self.assertEqual(BNO055_ADDRESSES, (0x28, 0x29))

    def test_preserved_servo_settings(self):
        self.assertEqual(SERVO_FREQUENCY, 50)
        self.assertEqual(ACTIVE_SERVO_CHANNELS, (0, 1, 2, 3))
        self.assertEqual(SERVO_MIN_SAFE_ANGLE, 45.0)
        self.assertEqual(SERVO_MAX_SAFE_ANGLE, 135.0)
        self.assertEqual(SERVO_NEUTRAL_ANGLE, 90.0)
        self.assertEqual(len(SERVO_CHANNELS), 4)

    def test_no_board_i2c_or_bus1_in_hardware_drivers(self):
        import ast

        hardware_dir = PROJECT_ROOT / "hardware"
        for py_file in hardware_dir.glob("*.py"):
            content = py_file.read_text(encoding="utf-8")
            self.assertNotIn("/dev/i2c-1", content, f"{py_file.name} must not reference /dev/i2c-1")
            tree = ast.parse(content, filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    owner = getattr(node.func.value, "id", None)
                    if owner in ("busio", "board") and node.func.attr == "I2C":
                        self.fail(f"{py_file.name} must not call {owner}.I2C()")
                    if node.func.attr == "SMBus" and node.args:
                        first = node.args[0]
                        if isinstance(first, ast.Constant) and first.value == 1:
                            self.fail(f"{py_file.name} must not open SMBus(1)")


class TestI2CBusFactoryAndDrivers(unittest.TestCase):
    """Tests ExtendedI2C Bus 3 initialization for PCA9685 and BNO055 without hardware."""

    def test_create_i2c_bus_checks_device_node_on_linux(self):
        with patch("hardware.i2c_bus.sys.platform", "linux"), patch(
            "hardware.i2c_bus.os.path.exists", return_value=False
        ):
            with self.assertRaises(FileNotFoundError) as ctx:
                create_i2c_bus(3)
            self.assertIn("/dev/i2c-3", str(ctx.exception))
            self.assertIn("GPIO16", str(ctx.exception))

    def test_create_i2c_bus_uses_extended_i2c_bus3(self):
        captured_bus_ids: list[int] = []
        fake_ext_bus_mod = types.ModuleType("adafruit_extended_bus")

        class FakeExtendedI2C:
            def __init__(self, bus_id: int):
                captured_bus_ids.append(bus_id)
                self.bus_id = bus_id

        fake_ext_bus_mod.ExtendedI2C = FakeExtendedI2C  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"adafruit_extended_bus": fake_ext_bus_mod}):
            bus = create_i2c_bus(I2C_BUS, check_device_node=False)
            self.assertEqual(captured_bus_ids, [3])
            self.assertEqual(bus.bus_id, 3)

    def test_servo_controller_uses_bus3_with_zero_pwm_on_init(self):
        fake_i2c = FakeI2CBus({0x40: {0x00: 0x00}})
        created_pca: list[tuple[object, int]] = []
        fake_pca_mod = types.ModuleType("adafruit_pca9685")

        class MockPCA9685:
            def __init__(self, i2c_obj, address: int = 0x40):
                created_pca.append((i2c_obj, address))
                self.frequency = 0
                self.channels = [_FakeChannel() for _ in range(16)]
                self.deinit_called = False

            def deinit(self) -> None:
                self.deinit_called = True

        fake_pca_mod.PCA9685 = MockPCA9685  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"adafruit_pca9685": fake_pca_mod}), patch(
            "hardware.servo_controller.create_i2c_bus", return_value=fake_i2c
        ) as bus_mock:
            ctrl = ServoController(enabled=True)
            bus_mock.assert_called_once_with(3)
            self.assertEqual(len(created_pca), 1)
            self.assertIs(created_pca[0][0], fake_i2c)
            self.assertEqual(created_pca[0][1], 0x40)
            self.assertEqual(ctrl.pca.frequency, 50)
            for ch in ctrl.pca.channels:
                self.assertEqual(ch.writes, [])

            ctrl.close()
            self.assertTrue(fake_i2c.deinit_called)

    def test_imu_uses_bus3_and_auto_detects_0x29(self):
        fake_i2c = FakeI2CBus({0x29: {0x00: BNO055_EXPECTED_CHIP_ID}})
        init_calls: list[tuple[object, int]] = []
        fake_bno_mod = types.ModuleType("adafruit_bno055")

        class MockBNO055:
            def __init__(self, i2c_obj, address: int = 0x28):
                init_calls.append((i2c_obj, address))
                if address != 0x29:
                    raise ValueError("Not at 0x28")
                self.temperature = 28
                self.acceleration = (0.0, 0.0, 9.81)
                self.gyro = (0.01, -0.02, 0.0)
                self.magnetic = (10.0, 20.0, 30.0)
                self.euler = (180.0, 1.5, -0.5)
                self.quaternion = (1.0, 0.0, 0.0, 0.0)

        fake_bno_mod.BNO055_I2C = MockBNO055  # type: ignore[attr-defined]

        with patch.dict(sys.modules, {"adafruit_bno055": fake_bno_mod}), patch(
            "hardware.imu.create_i2c_bus", return_value=fake_i2c
        ) as bus_mock:
            imu = IMU()
            bus_mock.assert_called_once_with(3)
            self.assertEqual(init_calls, [(fake_i2c, 0x29)])
            self.assertEqual(imu.address, 0x29)
            sample = imu.read()
            self.assertEqual(sample["temperature"], 28)
            self.assertEqual(sample["euler"], (180.0, 1.5, -0.5))
            self.assertEqual(imu.get_status()["device_path"], "/dev/i2c-3")
            imu.close()
            self.assertTrue(fake_i2c.deinit_called)

    def test_imu_disabled_does_not_open_bus(self):
        imu = IMU(enabled=False)
        self.assertFalse(imu.is_initialized)
        with self.assertRaises(RuntimeError):
            imu.read()


class TestI2CDiagnostics(unittest.TestCase):
    """Tests non-destructive I2C Bus 3 diagnostic reporting."""

    def test_diagnostics_detects_pca9685_and_bno055_read_only(self):
        fake_i2c = FakeI2CBus(
            {
                0x40: {0x00: 0x01},
                0x28: {0x00: BNO055_EXPECTED_CHIP_ID},
            }
        )
        report = run_i2c_diagnostics(i2c=fake_i2c)

        self.assertEqual(report["bus"], 3)
        self.assertEqual(report["sda_gpio"], 16)
        self.assertEqual(report["scl_gpio"], 20)
        self.assertTrue(report["bus_open"])
        self.assertTrue(report["pca9685"]["detected"])
        self.assertEqual(report["pca9685"]["address"], "0x40")
        self.assertTrue(report["bno055"]["detected"])
        self.assertEqual(report["bno055"]["address"], "0x28")
        # Read-only probe: zero writes issued
        self.assertEqual(fake_i2c.writes, [])

        text = format_diagnostics_report(report)
        self.assertIn("I2C BUS: 3", text)
        self.assertIn("SDA GPIO: 16", text)
        self.assertIn("SCL GPIO: 20", text)
        self.assertIn("PCA9685: DETECTED at 0x40", text)
        self.assertIn("BNO055: DETECTED at 0x28", text)

    def test_diagnostics_reports_missing_device_node_clearly(self):
        report = run_i2c_diagnostics(device_exists_fn=lambda _bus: False)
        self.assertFalse(report["device_exists"])
        self.assertFalse(report["bus_open"])
        self.assertFalse(report["pca9685"]["detected"])
        self.assertFalse(report["bno055"]["detected"])
        self.assertIn("/dev/i2c-3", report["error"])

    def test_diagnostics_reports_missing_devices_independently(self):
        fake_i2c = FakeI2CBus({0x40: {0x00: 0x00}})
        report = run_i2c_diagnostics(i2c=fake_i2c)
        self.assertTrue(report["pca9685"]["detected"])
        self.assertFalse(report["bno055"]["detected"])
        self.assertIn("0x28", report["bno055"]["error"])
        self.assertIn("0x29", report["bno055"]["error"])

    def test_no_hardware_modules_imported_after_tests(self):
        for forbidden in (
            "adafruit_pca9685",
            "adafruit_bno055",
            "adafruit_extended_bus",
            "board",
            "busio",
            "RPi.GPIO",
        ):
            self.assertNotIn(forbidden, sys.modules)


if __name__ == "__main__":
    unittest.main()
