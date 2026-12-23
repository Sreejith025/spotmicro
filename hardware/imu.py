"""
SpotMicro BNO055 9-DOF IMU Driver (Software I2C Bus 3)
======================================================
Safe interface for the Bosch BNO055 IMU over Linux `/dev/i2c-3`
(GPIO16 SDA / GPIO20 SCL) at configurable addresses (0x28 or 0x29).

SAFETY & DESIGN NOTES:
- Does NOT use `board.I2C()` or `busio.I2C(board.SCL, board.SDA)` (GPIO2/GPIO3).
- Uses `hardware.i2c_bus.create_i2c_bus(I2C_BUS)` (`adafruit_extended_bus.ExtendedI2C`)
  so Blinka/BNO055 works cleanly over Linux `i2c-gpio` (which also handles BNO055
  clock stretching reliably).
- Hardware modules are lazy-imported only when initializing a live device, allowing
  software tests to inject a mock `sensor` or `i2c` without hardware dependencies.
- Does NOT alter BNO055 calibration parameters during read or diagnostics.
"""

from __future__ import annotations

import importlib
import logging
from typing import Any, Dict, Iterable, Optional, Tuple

try:
    from hardware.config import (
        BNO055_ADDRESSES,
        I2C_BUS,
    )
    from hardware.i2c_bus import create_i2c_bus, get_i2c_device_path
except ImportError:
    _cfg = importlib.import_module("config")
    _i2c_mod = importlib.import_module("i2c_bus")
    BNO055_ADDRESSES = _cfg.BNO055_ADDRESSES
    I2C_BUS = _cfg.I2C_BUS
    create_i2c_bus = _i2c_mod.create_i2c_bus
    get_i2c_device_path = _i2c_mod.get_i2c_device_path

logger = logging.getLogger("SpotMicroHardware.IMU")


class IMU:
    """BNO055 I2C IMU wrapper targeting the configured SpotMicro I2C bus (Bus 3)."""

    def __init__(
        self,
        bus: int = I2C_BUS,
        address: Optional[int] = None,
        addresses: Iterable[int] = BNO055_ADDRESSES,
        enabled: bool = True,
        i2c: Optional[Any] = None,
        sensor: Optional[Any] = None,
    ):
        self.bus = int(bus)
        self.candidate_addresses: Tuple[int, ...] = (
            (int(address),) if address is not None else tuple(int(a) for a in addresses)
        )
        if not self.candidate_addresses:
            raise ValueError("BNO055 candidate addresses cannot be empty")

        self.address: Optional[int] = int(address) if address is not None else None
        self.enabled: bool = bool(enabled)
        self._i2c: Optional[Any] = i2c
        self._owns_i2c: bool = False
        self.sensor: Optional[Any] = sensor
        self._initialized: bool = False

        if self.sensor is not None:
            self._initialized = True
        elif self.enabled:
            self.initialize()

    @property
    def is_initialized(self) -> bool:
        return self._initialized and self.sensor is not None

    def initialize(self) -> bool:
        """Initializes BNO055 on I2C bus 3 across configured addresses (0x28, 0x29)."""
        if not self.enabled:
            logger.info("IMU.initialize() skipped: IMU hardware access is disabled.")
            return False

        if self._initialized and self.sensor is not None:
            return True

        adafruit_bno055 = importlib.import_module("adafruit_bno055")

        if self._i2c is None:
            self._i2c = create_i2c_bus(self.bus)
            self._owns_i2c = True

        ordered_candidates = list(self.candidate_addresses)
        if hasattr(self._i2c, "try_lock") and hasattr(self._i2c, "scan"):
            try:
                if self._i2c.try_lock():
                    try:
                        present = set(self._i2c.scan())
                    finally:
                        self._i2c.unlock()
                    matching = [addr for addr in ordered_candidates if addr in present]
                    if matching:
                        ordered_candidates = matching
            except Exception:
                pass

        last_err: Optional[Exception] = None
        for addr in ordered_candidates:
            try:
                self.sensor = adafruit_bno055.BNO055_I2C(self._i2c, address=addr)
                self.address = addr
                self._initialized = True
                logger.info(
                    f"BNO055 IMU initialized (bus={self.bus}, dev={get_i2c_device_path(self.bus)}, "
                    f"address=0x{addr:02x})"
                )
                return True
            except Exception as err:
                last_err = err

        addr_list = ", ".join(f"0x{a:02x}" for a in self.candidate_addresses)
        raise RuntimeError(
            f"BNO055 IMU not detected on I2C bus {self.bus} ({get_i2c_device_path(self.bus)}) "
            f"at addresses [{addr_list}]: {last_err}"
        ) from last_err

    def read(self) -> Dict[str, Any]:
        """Reads BNO055 orientation and motion telemetry without modifying calibration."""
        if not self._initialized or self.sensor is None:
            if not self.enabled:
                raise RuntimeError("IMU is disabled")
            self.initialize()

        assert self.sensor is not None
        return {
            "temperature": self.sensor.temperature,
            "acceleration": self.sensor.acceleration,
            "gyro": self.sensor.gyro,
            "magnetic": self.sensor.magnetic,
            "euler": self.sensor.euler,
            "quaternion": self.sensor.quaternion,
        }

    def get_status(self) -> Dict[str, Any]:
        """Returns non-intrusive BNO055 configuration and connection status."""
        return {
            "bus": self.bus,
            "device_path": get_i2c_device_path(self.bus),
            "address": f"0x{self.address:02x}" if self.address is not None else None,
            "candidate_addresses": [f"0x{a:02x}" for a in self.candidate_addresses],
            "enabled": self.enabled,
            "initialized": self.is_initialized,
        }

    def close(self) -> None:
        """Closes owned I2C bus resources safely."""
        self.sensor = None
        self._initialized = False
        if self._owns_i2c and self._i2c is not None and hasattr(self._i2c, "deinit"):
            try:
                self._i2c.deinit()
            except Exception as e:
                logger.error(f"Error closing IMU I2C bus: {e}")
            self._i2c = None
            self._owns_i2c = False


if __name__ == "__main__":
    print(f"BNO055 IMU module configured for I2C bus {I2C_BUS} ({get_i2c_device_path(I2C_BUS)}).")
