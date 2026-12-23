"""
SpotMicro I2C Bus 3 Hardware Diagnostics (Read-Only, Zero Servo Motion)
=======================================================================
Verifies software I2C Bus 3 (/dev/i2c-3 on GPIO16 SDA / GPIO20 SCL) and
independently probes PCA9685 (0x40) and BNO055 (0x28 or 0x29).

SAFETY CONSTRAINTS:
- Strictly READ-ONLY bus scan and register ID probes by default.
- NEVER writes servo PWM duty cycles or moves actuators during detection.
- NEVER alters BNO055 calibration or neutral servo angles.
"""

from __future__ import annotations

import argparse
import importlib
import json
import sys
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence

try:
    from hardware.config import (
        BNO055_ADDRESSES,
        I2C_BUS,
        I2C_SCL_GPIO,
        I2C_SDA_GPIO,
        PCA9685_ADDRESS,
    )
    from hardware.i2c_bus import create_i2c_bus, get_i2c_device_path, i2c_device_exists
except ImportError:
    _cfg = importlib.import_module("config")
    _i2c_mod = importlib.import_module("i2c_bus")
    BNO055_ADDRESSES = _cfg.BNO055_ADDRESSES
    I2C_BUS = _cfg.I2C_BUS
    I2C_SCL_GPIO = _cfg.I2C_SCL_GPIO
    I2C_SDA_GPIO = _cfg.I2C_SDA_GPIO
    PCA9685_ADDRESS = _cfg.PCA9685_ADDRESS
    create_i2c_bus = _i2c_mod.create_i2c_bus
    get_i2c_device_path = _i2c_mod.get_i2c_device_path
    i2c_device_exists = _i2c_mod.i2c_device_exists

PCA9685_MODE1_REG = 0x00
BNO055_CHIP_ID_REG = 0x00
BNO055_EXPECTED_CHIP_ID = 0xA0


def _read_register_u8(i2c: Any, address: int, register: int) -> Optional[int]:
    """Reads 1 byte from `register` at `address` using read-only repeated start."""
    if not hasattr(i2c, "writeto_then_readfrom"):
        return None
    out_buf = bytes([register & 0xFF])
    in_buf = bytearray(1)
    locked = False
    if hasattr(i2c, "try_lock"):
        locked = bool(i2c.try_lock())
        if not locked:
            raise RuntimeError("Could not acquire I2C bus lock for read probe")
    try:
        i2c.writeto_then_readfrom(address, out_buf, in_buf)
    finally:
        if locked and hasattr(i2c, "unlock"):
            i2c.unlock()
    return int(in_buf[0])


def _scan_addresses(i2c: Any) -> List[int]:
    """Returns sorted 7-bit I2C addresses responding on `i2c`."""
    if not hasattr(i2c, "scan"):
        return []
    locked = False
    if hasattr(i2c, "try_lock"):
        locked = bool(i2c.try_lock())
        if not locked:
            raise RuntimeError("Could not acquire I2C bus lock for scan")
    try:
        return sorted(int(addr) for addr in i2c.scan())
    finally:
        if locked and hasattr(i2c, "unlock"):
            i2c.unlock()


def _probe_pca9685(
    i2c: Any,
    scanned: Sequence[int],
    address: int = PCA9685_ADDRESS,
) -> Dict[str, Any]:
    addr_hex = f"0x{address:02x}"
    try:
        if scanned and address not in scanned:
            return {
                "detected": False,
                "address": addr_hex,
                "mode1": None,
                "error": f"No I2C ACK at {addr_hex} on scan",
            }
        mode1 = _read_register_u8(i2c, address, PCA9685_MODE1_REG)
        if not scanned and mode1 is None:
            return {
                "detected": False,
                "address": addr_hex,
                "mode1": None,
                "error": f"PCA9685 at {addr_hex} could not be probed (bus lacks scan/read)",
            }
        return {
            "detected": True,
            "address": addr_hex,
            "mode1": f"0x{mode1:02x}" if mode1 is not None else None,
            "error": None,
        }
    except Exception as err:
        return {
            "detected": False,
            "address": addr_hex,
            "mode1": None,
            "error": f"Failed reading PCA9685 at {addr_hex}: {err}",
        }


def _probe_bno055(
    i2c: Any,
    scanned: Sequence[int],
    addresses: Iterable[int] = BNO055_ADDRESSES,
) -> Dict[str, Any]:
    candidate_list = [int(a) for a in addresses]
    candidate_hex = [f"0x{a:02x}" for a in candidate_list]
    errors: List[str] = []

    for addr in candidate_list:
        addr_hex = f"0x{addr:02x}"
        if scanned and addr not in scanned:
            errors.append(f"{addr_hex}: no ACK")
            continue
        try:
            chip_id = _read_register_u8(i2c, addr, BNO055_CHIP_ID_REG)
            if chip_id is None:
                if addr in scanned:
                    return {
                        "detected": True,
                        "address": addr_hex,
                        "chip_id": None,
                        "candidate_addresses": candidate_hex,
                        "error": None,
                    }
                errors.append(f"{addr_hex}: read unsupported")
                continue
            if chip_id == BNO055_EXPECTED_CHIP_ID:
                return {
                    "detected": True,
                    "address": addr_hex,
                    "chip_id": f"0x{chip_id:02x}",
                    "candidate_addresses": candidate_hex,
                    "error": None,
                }
            errors.append(
                f"{addr_hex}: unexpected CHIP_ID 0x{chip_id:02x} (expected 0x{BNO055_EXPECTED_CHIP_ID:02x})"
            )
        except Exception as err:
            errors.append(f"{addr_hex}: {err}")

    return {
        "detected": False,
        "address": None,
        "chip_id": None,
        "candidate_addresses": candidate_hex,
        "error": "; ".join(errors) if errors else f"No BNO055 found at {candidate_hex}",
    }


def run_i2c_diagnostics(
    bus: int = I2C_BUS,
    pca_address: int = PCA9685_ADDRESS,
    bno_addresses: Iterable[int] = BNO055_ADDRESSES,
    *,
    i2c: Optional[Any] = None,
    device_exists_fn: Optional[Callable[[int], bool]] = None,
    bus_factory: Optional[Callable[[int], Any]] = None,
    verify_drivers: bool = False,
) -> Dict[str, Any]:
    """
    Runs non-destructive I2C Bus 3 diagnostics for SpotMicro hardware.
    Zero PWM servo commands or calibration writes are issued.
    """
    dev_path = get_i2c_device_path(bus)
    exists_fn = device_exists_fn or i2c_device_exists
    factory = bus_factory or create_i2c_bus

    exists = True if i2c is not None else bool(exists_fn(bus))
    result: Dict[str, Any] = {
        "bus": int(bus),
        "sda_gpio": I2C_SDA_GPIO,
        "scl_gpio": I2C_SCL_GPIO,
        "device_path": dev_path,
        "device_exists": exists,
        "bus_open": False,
        "scanned_addresses": [],
        "pca9685": {
            "detected": False,
            "address": f"0x{pca_address:02x}",
            "mode1": None,
            "error": None,
        },
        "bno055": {
            "detected": False,
            "address": None,
            "chip_id": None,
            "candidate_addresses": [f"0x{int(a):02x}" for a in bno_addresses],
            "error": None,
        },
        "driver_verification": None,
        "error": None,
    }

    if not exists:
        msg = (
            f"Device node {dev_path} missing. Confirm /boot/firmware/config.txt contains "
            f"dtoverlay=i2c-gpio,bus={bus},i2c_gpio_sda={I2C_SDA_GPIO},i2c_gpio_scl={I2C_SCL_GPIO}."
        )
        result["error"] = msg
        result["pca9685"]["error"] = msg
        result["bno055"]["error"] = msg
        return result

    opened_here = False
    bus_obj = i2c
    try:
        if bus_obj is None:
            bus_obj = factory(bus)
            opened_here = True
        result["bus_open"] = True

        scanned = _scan_addresses(bus_obj)
        result["scanned_addresses"] = [f"0x{a:02x}" for a in scanned]
        result["pca9685"] = _probe_pca9685(bus_obj, scanned, address=pca_address)
        result["bno055"] = _probe_bno055(bus_obj, scanned, addresses=bno_addresses)

        if verify_drivers:
            result["driver_verification"] = _verify_python_drivers(
                bus=bus,
                pca_address=pca_address,
                bno_address=(
                    int(result["bno055"]["address"], 16)
                    if result["bno055"]["address"]
                    else None
                ),
                bno_addresses=bno_addresses,
            )
    except Exception as err:
        result["error"] = str(err)
        if not result["pca9685"]["detected"] and not result["pca9685"]["error"]:
            result["pca9685"]["error"] = str(err)
        if not result["bno055"]["detected"] and not result["bno055"]["error"]:
            result["bno055"]["error"] = str(err)
    finally:
        if opened_here and bus_obj is not None and hasattr(bus_obj, "deinit"):
            try:
                bus_obj.deinit()
            except Exception:
                pass

    return result


def _verify_python_drivers(
    *,
    bus: int,
    pca_address: int,
    bno_address: Optional[int],
    bno_addresses: Iterable[int],
) -> Dict[str, Any]:
    """
    Tests actual Python `ServoController` (init ONLY, zero servo angles/PWM) and
    `IMU` (`read()` ONLY, no calibration changes) on `bus`.
    """
    try:
        from hardware.imu import IMU
        from hardware.servo_controller import ServoController
    except ImportError:
        IMU = importlib.import_module("imu").IMU
        ServoController = importlib.import_module("servo_controller").ServoController

    verification: Dict[str, Any] = {
        "pca9685_driver": {"ok": False, "error": None},
        "bno055_driver": {"ok": False, "error": None, "sample": None},
    }

    ctrl: Optional[ServoController] = None
    try:
        ctrl = ServoController(address=pca_address, bus=bus, enabled=True)
        verification["pca9685_driver"] = {
            "ok": bool(ctrl.is_initialized),
            "frequency_hz": getattr(ctrl.pca, "frequency", None),
            "error": None,
        }
    except Exception as err:
        verification["pca9685_driver"] = {"ok": False, "error": str(err)}
    finally:
        if ctrl is not None:
            try:
                ctrl.close()
            except Exception:
                pass

    imu: Optional[IMU] = None
    try:
        imu = IMU(bus=bus, address=bno_address, addresses=bno_addresses, enabled=True)
        sample = imu.read()
        verification["bno055_driver"] = {
            "ok": True,
            "address": imu.get_status()["address"],
            "sample": sample,
            "error": None,
        }
    except Exception as err:
        verification["bno055_driver"] = {"ok": False, "sample": None, "error": str(err)}
    finally:
        if imu is not None:
            try:
                imu.close()
            except Exception:
                pass

    return verification


def format_diagnostics_report(report: Dict[str, Any]) -> str:
    """Formats diagnostic output in clear human-readable lines."""
    lines = [
        f"I2C BUS: {report['bus']}",
        f"SDA GPIO: {report['sda_gpio']}",
        f"SCL GPIO: {report['scl_gpio']}",
        f"DEVICE NODE: {report['device_path']} ({'EXISTS' if report['device_exists'] else 'MISSING'})",
        f"BUS OPEN: {'OK' if report['bus_open'] else 'FAILED'}",
    ]

    if report.get("scanned_addresses"):
        lines.append(f"SCAN ADDRESSES: {', '.join(report['scanned_addresses'])}")

    pca = report["pca9685"]
    if pca["detected"]:
        mode_note = f" (MODE1={pca['mode1']})" if pca.get("mode1") else ""
        lines.append(f"PCA9685: DETECTED at {pca['address']}{mode_note}")
    else:
        lines.append(f"PCA9685: NOT DETECTED at {pca['address']} ({pca.get('error') or 'unknown error'})")

    bno = report["bno055"]
    if bno["detected"]:
        chip_note = f" (CHIP_ID={bno['chip_id']})" if bno.get("chip_id") else ""
        lines.append(f"BNO055: DETECTED at {bno['address']}{chip_note}")
    else:
        lines.append(
            f"BNO055: NOT DETECTED at {' or '.join(bno['candidate_addresses'])} "
            f"({bno.get('error') or 'unknown error'})"
        )

    if report.get("driver_verification") is not None:
        dv = report["driver_verification"]
        pca_dv = dv["pca9685_driver"]
        bno_dv = dv["bno055_driver"]
        lines.append(
            f"PCA9685 DRIVER: {'PASS' if pca_dv['ok'] else 'FAIL'}"
            + (f" ({pca_dv.get('error')})" if pca_dv.get("error") else "")
        )
        lines.append(
            f"BNO055 DRIVER: {'PASS' if bno_dv['ok'] else 'FAIL'}"
            + (f" ({bno_dv.get('error')})" if bno_dv.get("error") else "")
        )

    if report.get("error") and not report["bus_open"]:
        lines.append(f"ERROR: {report['error']}")

    return "\n".join(lines)


def main(argv: Optional[List[str]] = None) -> int:
    parser = argparse.ArgumentParser(description="SpotMicro I2C Bus 3 Hardware Diagnostics")
    parser.add_argument("--bus", type=int, default=I2C_BUS, help=f"I2C bus ID (default: {I2C_BUS})")
    parser.add_argument(
        "--verify-drivers",
        action="store_true",
        help="Also test Python ServoController init (zero servo movement) and IMU read()",
    )
    parser.add_argument("--json", action="store_true", help="Output diagnostic results as JSON")
    args = parser.parse_args(argv)

    report = run_i2c_diagnostics(bus=args.bus, verify_drivers=args.verify_drivers)
    if args.json:
        print(json.dumps(report, indent=2, default=str))
    else:
        print(format_diagnostics_report(report))

    ok = bool(report["bus_open"] and report["pca9685"]["detected"] and report["bno055"]["detected"])
    if args.verify_drivers and report.get("driver_verification"):
        dv = report["driver_verification"]
        ok = ok and bool(dv["pca9685_driver"]["ok"] and dv["bno055_driver"]["ok"])
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
