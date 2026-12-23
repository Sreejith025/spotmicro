"""
SpotMicro Centralized I2C Bus Factory (Software I2C Bus 3)
==========================================================
Provides CircuitPython/Blinka-compatible I2C bus initialization targeting the
configured Linux software I2C device (default: /dev/i2c-3 on GPIO16 SDA / GPIO20 SCL).

IMPORTANT:
- Standard Blinka `board.I2C()` / `busio.I2C(board.SCL, board.SDA)` defaults to
  the damaged hardware I2C-1 pins (GPIO2/GPIO3) and must NOT be used.
- Uses `adafruit_extended_bus.ExtendedI2C(bus_id)` for full compatibility with
  `adafruit_pca9685` and `adafruit_bno055`.
- Lazy-imports hardware modules only when creating a live I2C bus so software
  unit tests never import Blinka or touch kernel I2C device nodes.
"""

from __future__ import annotations

import importlib
import logging
import os
import sys
from typing import Any, List, Optional

try:
    from hardware.config import (
        I2C_BUS,
        I2C_DEVICE_PATH,
        I2C_SCL_GPIO,
        I2C_SDA_GPIO,
    )
except ImportError:
    _cfg = importlib.import_module("config")
    I2C_BUS = _cfg.I2C_BUS
    I2C_DEVICE_PATH = _cfg.I2C_DEVICE_PATH
    I2C_SCL_GPIO = _cfg.I2C_SCL_GPIO
    I2C_SDA_GPIO = _cfg.I2C_SDA_GPIO

logger = logging.getLogger("SpotMicroHardware.I2CBus")


def get_i2c_device_path(bus_id: int = I2C_BUS) -> str:
    """Returns the Linux character device path for the given I2C bus ID."""
    if isinstance(bus_id, bool) or not isinstance(bus_id, int) or bus_id < 0:
        raise ValueError(f"I2C bus ID must be a non-negative integer, got {bus_id!r}")
    if bus_id == I2C_BUS:
        return I2C_DEVICE_PATH
    return f"/dev/i2c-{bus_id}"


def i2c_device_exists(bus_id: int = I2C_BUS) -> bool:
    """Checks whether `/dev/i2c-<bus_id>` exists on the host filesystem."""
    return os.path.exists(get_i2c_device_path(bus_id))


class _SMBus2ExtendedI2CAdapter:
    """
    Minimal CircuitPython `busio.I2C`-compatible wrapper around `smbus2.SMBus`
    for Linux `/dev/i2c-*` when `adafruit_extended_bus` is not installed.
    """

    def __init__(self, bus_id: int):
        smbus2 = importlib.import_module("smbus2")
        self._smbus2 = smbus2
        self._bus_id = bus_id
        self._bus = smbus2.SMBus(bus_id)
        self._locked = False

    def try_lock(self) -> bool:
        if self._locked:
            return False
        self._locked = True
        return True

    def unlock(self) -> None:
        self._locked = False

    def scan(self) -> List[int]:
        found: List[int] = []
        for addr in range(0x08, 0x78):
            try:
                self._bus.read_byte(addr)
                found.append(addr)
            except OSError:
                continue
        return found

    def writeto(self, address: int, buffer: bytes | bytearray | memoryview, *, start: int = 0, end: Optional[int] = None) -> None:
        payload = bytes(buffer[start:end])
        msg = self._smbus2.i2c_msg.write(address, payload)
        self._bus.i2c_rdwr(msg)

    def readfrom_into(self, address: int, buffer: bytearray, *, start: int = 0, end: Optional[int] = None) -> None:
        slice_end = len(buffer) if end is None else end
        length = slice_end - start
        if length <= 0:
            return
        msg = self._smbus2.i2c_msg.read(address, length)
        self._bus.i2c_rdwr(msg)
        buffer[start:slice_end] = bytes(msg)

    def writeto_then_readfrom(
        self,
        address: int,
        out_buffer: bytes | bytearray | memoryview,
        in_buffer: bytearray,
        *,
        out_start: int = 0,
        out_end: Optional[int] = None,
        in_start: int = 0,
        in_end: Optional[int] = None,
    ) -> None:
        out_payload = bytes(out_buffer[out_start:out_end])
        slice_end = len(in_buffer) if in_end is None else in_end
        length = slice_end - in_start
        write_msg = self._smbus2.i2c_msg.write(address, out_payload)
        if length <= 0:
            self._bus.i2c_rdwr(write_msg)
            return
        read_msg = self._smbus2.i2c_msg.read(address, length)
        self._bus.i2c_rdwr(write_msg, read_msg)
        in_buffer[in_start:slice_end] = bytes(read_msg)

    def deinit(self) -> None:
        if self._bus is not None:
            self._bus.close()
            self._bus = None


def create_i2c_bus(
    bus_id: int = I2C_BUS,
    *,
    check_device_node: Optional[bool] = None,
) -> Any:
    """
    Opens the specified Linux I2C bus using `adafruit_extended_bus.ExtendedI2C`.

    Args:
        bus_id: Linux I2C bus number (default: hardware.config.I2C_BUS = 3).
        check_device_node: Override whether to verify `/dev/i2c-<bus_id>` exists
            before opening (defaults to True on Linux).

    Returns:
        An initialized `ExtendedI2C` (or `smbus2` fallback) object compatible with
        Adafruit CircuitPython drivers (`PCA9685`, `BNO055_I2C`).
    """
    dev_path = get_i2c_device_path(bus_id)
    should_check = sys.platform.startswith("linux") if check_device_node is None else bool(check_device_node)

    if should_check and not os.path.exists(dev_path):
        raise FileNotFoundError(
            f"I2C device node {dev_path} does not exist (expected software I2C bus {bus_id} "
            f"on SDA=GPIO{I2C_SDA_GPIO}, SCL=GPIO{I2C_SCL_GPIO}). "
            f"Verify dtoverlay=i2c-gpio,bus={bus_id},i2c_gpio_sda={I2C_SDA_GPIO},i2c_gpio_scl={I2C_SCL_GPIO} "
            "in /boot/firmware/config.txt."
        )

    try:
        ext_bus_mod = importlib.import_module("adafruit_extended_bus")
        extended_i2c_cls = getattr(ext_bus_mod, "ExtendedI2C")
        i2c = extended_i2c_cls(bus_id)
        logger.info(
            f"Opened I2C bus {bus_id} ({dev_path}) via adafruit_extended_bus.ExtendedI2C "
            f"(SDA=GPIO{I2C_SDA_GPIO}, SCL=GPIO{I2C_SCL_GPIO})"
        )
        return i2c
    except ImportError as ext_err:
        try:
            i2c = _SMBus2ExtendedI2CAdapter(bus_id)
            logger.warning(
                f"adafruit_extended_bus not installed ({ext_err}); opened {dev_path} via smbus2 fallback."
            )
            return i2c
        except ImportError as smbus_err:
            raise ImportError(
                f"Cannot open I2C bus {bus_id} ({dev_path}): neither 'adafruit_extended_bus' "
                f"({ext_err}) nor 'smbus2' ({smbus_err}) is available. "
                "Install with: pip install adafruit-extended-bus"
            ) from ext_err

