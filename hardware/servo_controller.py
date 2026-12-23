"""
SpotMicro PCA9685 Hardware Servo Controller
=========================================
Safe hardware interface for the PCA9685 16-channel PWM driver
(I2C bus 3 /dev/i2c-3 on GPIO16 SDA / GPIO20 SCL, address 0x40, 50 Hz).

SAFETY CONSTRAINTS:
- Hardware output is DISABLED by default (enabled=False).
- Hardware modules (adafruit_extended_bus, adafruit_pca9685) are imported lazily
  ONLY when enabled=True and initialized with real hardware.
- Only configured allowed channels (default: CH0-CH3) may ever be actuated.
- Conservative mechanical angle limits (default: 45 deg - 135 deg) are enforced.
- release_all() and close() zero PWM on all allowed channels.
"""

from __future__ import annotations

import importlib
import logging
import math
import threading
from typing import Any, Dict, Iterable, List, Optional, Tuple

try:
    from hardware.config import (
        ACTIVE_SERVO_CHANNELS,
        I2C_BUS,
        PCA9685_ADDRESS,
        SERVO_FREQUENCY,
        SERVO_MAX_SAFE_ANGLE,
        SERVO_MIN_SAFE_ANGLE,
    )
    from hardware.i2c_bus import create_i2c_bus, get_i2c_device_path
except ImportError:
    _cfg = importlib.import_module("config")
    _i2c_mod = importlib.import_module("i2c_bus")
    ACTIVE_SERVO_CHANNELS = _cfg.ACTIVE_SERVO_CHANNELS
    I2C_BUS = _cfg.I2C_BUS
    PCA9685_ADDRESS = _cfg.PCA9685_ADDRESS
    SERVO_FREQUENCY = _cfg.SERVO_FREQUENCY
    SERVO_MAX_SAFE_ANGLE = _cfg.SERVO_MAX_SAFE_ANGLE
    SERVO_MIN_SAFE_ANGLE = _cfg.SERVO_MIN_SAFE_ANGLE
    create_i2c_bus = _i2c_mod.create_i2c_bus
    get_i2c_device_path = _i2c_mod.get_i2c_device_path

logger = logging.getLogger("SpotMicroHardware.ServoController")


class ServoController:
    """Thread-safe, channel-restricted PCA9685 servo controller."""

    def __init__(
        self,
        address: int = PCA9685_ADDRESS,
        frequency: int = SERVO_FREQUENCY,
        allowed_channels: Iterable[int] = ACTIVE_SERVO_CHANNELS,
        min_angle: float = SERVO_MIN_SAFE_ANGLE,
        max_angle: float = SERVO_MAX_SAFE_ANGLE,
        enabled: bool = False,
        pca: Optional[Any] = None,
        bus: int = I2C_BUS,
        i2c: Optional[Any] = None,
    ):
        self.bus = int(bus)
        self.address = int(address)
        self.frequency = int(frequency)
        if self.frequency <= 0:
            raise ValueError(f"Servo frequency must be positive, got {frequency}")

        channels_tuple = tuple(sorted(set(allowed_channels)))
        for ch in channels_tuple:
            if isinstance(ch, bool) or not isinstance(ch, int) or not (0 <= ch <= 15):
                raise ValueError(f"Invalid PCA9685 channel in allowed_channels: {ch!r}")
        if not channels_tuple:
            raise ValueError("allowed_channels cannot be empty")
        self._allowed_channels: Tuple[int, ...] = channels_tuple

        if min_angle < 0 or max_angle > 180 or min_angle >= max_angle:
            raise ValueError(
                f"Invalid angle bounds [{min_angle}, {max_angle}]: must satisfy 0 <= min < max <= 180"
            )
        self.min_angle = float(min_angle)
        self.max_angle = float(max_angle)

        self._lock = threading.RLock()
        self.enabled: bool = bool(enabled)
        self.pca: Optional[Any] = pca
        self._i2c: Optional[Any] = i2c
        self._owns_i2c: bool = False
        self._initialized: bool = False

        if self.enabled:
            self.initialize()
        else:
            logger.info(
                "ServoController constructed with hardware execution DISABLED "
                f"(bus={self.bus}, address=0x{self.address:02x}, allowed_channels={list(self._allowed_channels)})"
            )

    @property
    def allowed_channels(self) -> Tuple[int, ...]:
        return self._allowed_channels

    @property
    def is_initialized(self) -> bool:
        with self._lock:
            return self._initialized and self.pca is not None

    def initialize(self) -> bool:
        """
        Safely initializes the PCA9685 hardware (or injected mock driver) at 0x40, 50 Hz.
        Refuses hardware initialization if enabled is False.
        """
        with self._lock:
            if not self.enabled:
                logger.info("ServoController.initialize() skipped: hardware execution is disabled.")
                return False

            if self._initialized and self.pca is not None:
                return True

            if self.pca is None:
                adafruit_pca9685 = importlib.import_module("adafruit_pca9685")

                if self._i2c is None:
                    self._i2c = create_i2c_bus(self.bus)
                    self._owns_i2c = True

                self.pca = adafruit_pca9685.PCA9685(self._i2c, address=self.address)

            self.pca.frequency = self.frequency
            self._initialized = True
            logger.info(
                f"ServoController initialized (bus={self.bus}, dev={get_i2c_device_path(self.bus)}, "
                f"address=0x{self.address:02x}, frequency={self.frequency}Hz, "
                f"allowed_channels={list(self._allowed_channels)})"
            )
            return True

    def _validate_channel(self, channel: int) -> int:
        if isinstance(channel, bool) or not isinstance(channel, int):
            raise ValueError(f"Channel must be an integer, got {channel!r}")
        if channel not in self._allowed_channels:
            raise ValueError(
                f"Channel {channel} rejected: outside allowed channels {list(self._allowed_channels)}"
            )
        return channel

    def _validate_and_clamp_angle(self, angle: float) -> float:
        if isinstance(angle, bool) or not isinstance(angle, (int, float)):
            raise ValueError(f"Angle must be a finite number, got {angle!r}")
        numeric_angle = float(angle)
        if not math.isfinite(numeric_angle):
            raise ValueError(f"Angle must be finite, got {angle!r}")

        clamped = max(self.min_angle, min(self.max_angle, numeric_angle))
        if clamped != numeric_angle:
            logger.warning(
                f"Clamped requested angle {numeric_angle:.2f} deg to conservative limit {clamped:.2f} deg "
                f"[{self.min_angle:.1f}, {self.max_angle:.1f}]"
            )
        return clamped

    def set_angle(self, channel: int, angle: float) -> bool:
        """
        Sets servo angle on an allowed channel (CH0-CH3) when hardware is enabled.
        Rejects disallowed channels before generating any PWM.
        """
        valid_channel = self._validate_channel(channel)
        safe_angle = self._validate_and_clamp_angle(angle)

        with self._lock:
            if not self.enabled:
                logger.info(
                    f"Hardware execution DISABLED: ignoring set_angle(channel={valid_channel}, angle={safe_angle:.1f})"
                )
                return False

            if not self._initialized or self.pca is None:
                self.initialize()
            if self.pca is None:
                raise RuntimeError("PCA9685 driver is not initialized")

            # Approximate 500-2500 us pulse range at 50 Hz
            min_pulse = 500.0
            max_pulse = 2500.0
            pulse_us = min_pulse + (safe_angle / 180.0) * (max_pulse - min_pulse)

            freq = float(getattr(self.pca, "frequency", self.frequency) or self.frequency)
            period_us = 1_000_000.0 / freq
            duty_cycle = int((pulse_us / period_us) * 65535)

            self.pca.channels[valid_channel].duty_cycle = duty_cycle
            logger.info(
                f"Servo PWM updated: channel={valid_channel}, angle={safe_angle:.1f} deg, duty_cycle={duty_cycle}"
            )
            return True

    def set_pose(self, channel_angles: Dict[int, float]) -> bool:
        """
        Atomically validates all target channels and angles before actuating any servo.
        """
        if not isinstance(channel_angles, dict) or not channel_angles:
            raise ValueError("channel_angles must be a non-empty dict mapping channel -> angle")

        validated: List[Tuple[int, float]] = []
        for ch, ang in sorted(channel_angles.items()):
            validated.append((self._validate_channel(ch), self._validate_and_clamp_angle(ang)))

        with self._lock:
            if not self.enabled:
                logger.info(
                    f"Hardware execution DISABLED: ignoring set_pose for channels={[ch for ch, _ in validated]}"
                )
                return False

            for ch, ang in validated:
                self.set_angle(ch, ang)
            return True

    def release(self, channel: int) -> bool:
        """Releases PWM signal (duty_cycle = 0) on a single allowed channel."""
        valid_channel = self._validate_channel(channel)
        with self._lock:
            if self.pca is None:
                logger.info(
                    f"Hardware uninitialized/disabled: release(channel={valid_channel}) completed with no PWM."
                )
                return False

            self.pca.channels[valid_channel].duty_cycle = 0
            logger.info(f"Servo PWM released: channel={valid_channel}, duty_cycle=0")
            return True

    def release_all(self) -> List[int]:
        """Immediately stops/releases all allowed channels (CH0-CH3)."""
        with self._lock:
            if self.pca is None:
                logger.info(
                    "Hardware uninitialized/disabled: release_all() completed with no PWM."
                )
                return []

            released: List[int] = []
            for ch in self._allowed_channels:
                try:
                    self.pca.channels[ch].duty_cycle = 0
                    released.append(ch)
                except Exception as e:
                    logger.error(f"Failed to release servo channel {ch}: {e}")
            logger.info(f"Released servo channels {released} (duty_cycle=0)")
            return released

    def close(self):
        """Releases all allowed servo channels and safely deinitializes PCA9685."""
        with self._lock:
            try:
                self.release_all()
            finally:
                if self.pca is not None:
                    try:
                        self.pca.deinit()
                    except Exception as e:
                        logger.error(f"Error during PCA9685 deinit: {e}")
                    self.pca = None
                if self._owns_i2c and self._i2c is not None and hasattr(self._i2c, "deinit"):
                    try:
                        self._i2c.deinit()
                    except Exception as e:
                        logger.error(f"Error during I2C deinit: {e}")
                    self._i2c = None
                    self._owns_i2c = False
                self._initialized = False
                self.enabled = False
                logger.info("ServoController closed cleanly.")


if __name__ == "__main__":
    print("PCA9685 servo controller module ready.")
