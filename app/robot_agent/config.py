"""
SpotMicro Robot Agent - Configuration Module
============================================
Handles environment configuration for the Raspberry Pi robot agent.
Extracts and validates SPOTMICRO_BACKEND_URL and SPOTMICRO_OPERATOR_API_TOKEN.

SECURITY & SAFETY RULES:
- Never hardcode tokens or default secrets.
- Fails closed with ConfigurationError if token or backend URL is missing.
- Masked __repr__ and string representations prevent secret leakage in logs.
"""

from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Dict, List, Optional
from urllib.parse import urlparse


class ConfigurationError(ValueError):
    """Raised when robot agent configuration is invalid or missing required values."""
    pass


@dataclass(frozen=True)
class RobotAgentConfig:
    """Immutable runtime configuration for SpotMicro Robot Agent."""
    backend_url: str
    operator_token: str
    watchdog_timeout_s: float = 5.0
    heartbeat_interval_s: float = 2.0
    hardware_enabled: bool = False
    camera_enabled: bool = False
    camera_fps: float = 5.0
    camera_yolo_enabled: bool = False
    ultrasonic_enabled: bool = False
    ultrasonic_interval_s: float = 0.25
    ultrasonic_threshold_cm: float = 30.0

    def __post_init__(self):
        if not self.backend_url or not isinstance(self.backend_url, str):
            raise ConfigurationError("Missing or invalid SPOTMICRO_BACKEND_URL.")
        
        parsed = urlparse(self.backend_url.strip())
        if parsed.scheme not in ("http", "https") or not parsed.netloc or parsed.netloc.lower() == "none":
            raise ConfigurationError(
                f"Invalid SPOTMICRO_BACKEND_URL '{self.backend_url}'. Must begin with http:// or https://"
            )

        if not self.operator_token or not isinstance(self.operator_token, str) or not self.operator_token.strip():
            raise ConfigurationError("Missing or empty SPOTMICRO_OPERATOR_API_TOKEN.")

        if self.watchdog_timeout_s <= 0:
            raise ConfigurationError("watchdog_timeout_s must be strictly positive.")

        if self.heartbeat_interval_s <= 0:
            raise ConfigurationError("heartbeat_interval_s must be strictly positive.")

        if not isinstance(self.hardware_enabled, bool):
            raise ConfigurationError("hardware_enabled must be a boolean.")

        if not isinstance(self.camera_enabled, bool):
            raise ConfigurationError("camera_enabled must be a boolean.")

        if self.camera_fps <= 0 or self.camera_fps > 30:
            raise ConfigurationError("camera_fps must be within (0, 30].")

        if not isinstance(self.camera_yolo_enabled, bool):
            raise ConfigurationError("camera_yolo_enabled must be a boolean.")

        if not isinstance(self.ultrasonic_enabled, bool):
            raise ConfigurationError("ultrasonic_enabled must be a boolean.")

        if self.ultrasonic_interval_s <= 0:
            raise ConfigurationError("ultrasonic_interval_s must be strictly positive.")

        if self.ultrasonic_threshold_cm <= 0:
            raise ConfigurationError("ultrasonic_threshold_cm must be strictly positive.")

    def __repr__(self) -> str:
        """Sanitized representation that never prints the actual secret token."""
        return (
            f"RobotAgentConfig(backend_url='{self.backend_url}', "
            f"operator_token='***REDACTED***', "
            f"watchdog_timeout_s={self.watchdog_timeout_s}, "
            f"heartbeat_interval_s={self.heartbeat_interval_s}, "
            f"hardware_enabled={self.hardware_enabled})"
        )

    def __str__(self) -> str:
        return self.__repr__()

    @property
    def auth_headers(self) -> dict[str, str]:
        """HTTP Authorization Bearer header dictionary."""
        return {"Authorization": f"Bearer {self.operator_token.strip()}"}

    @property
    def socketio_auth(self) -> dict[str, str]:
        """Socket.IO handshake authentication dictionary."""
        return {"token": self.operator_token.strip()}


def _strip_inline_comment(raw_value: str) -> str:
    """Strips surrounding quotes and trailing unquoted comments from a .env value."""
    val = raw_value.strip()
    if not val:
        return ""
    if val[0] in ("'", '"'):
        quote_char = val[0]
        end_idx = val.find(quote_char, 1)
        if end_idx != -1:
            return val[1:end_idx].strip()
    # Strip inline comment only when preceded by whitespace on unquoted values
    for idx, ch in enumerate(val):
        if ch == "#" and idx > 0 and val[idx - 1].isspace():
            val = val[:idx].strip()
            break
    return val.strip("'\"")


def _get_project_root() -> Path:
    """Returns the SpotMicro repository root (~/spotmicro)."""
    return Path(__file__).resolve().parent.parent.parent


def _load_dotenv_if_present(dotenv_path: Optional[str] = None) -> List[str]:
    """
    Safely loads environment variables from an untracked local .env file
    when variables are missing or empty in os.environ.
    Supports UTF-8 BOM, optional 'export ' prefixes, quotes, and inline comments.
    Does not require python-dotenv.

    Returns the list of .env file paths that were read.
    """
    candidates: List[Path] = []
    if dotenv_path:
        candidates.append(Path(dotenv_path))
    else:
        project_root = _get_project_root()
        # Check project root .env first, then current working directory .env
        for candidate in (project_root / ".env", Path.cwd() / ".env"):
            resolved = candidate.resolve()
            if resolved not in candidates:
                candidates.append(resolved)

    loaded_files: List[str] = []
    for candidate in candidates:
        if not candidate.is_file():
            continue
        try:
            with open(candidate, "r", encoding="utf-8-sig") as f:
                for raw_line in f:
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    if line.startswith("export "):
                        line = line[7:].strip()
                    if "=" not in line:
                        continue
                    k, v = line.split("=", 1)
                    k = k.strip()
                    v = _strip_inline_comment(v)
                    if k and not os.environ.get(k, "").strip():
                        os.environ[k] = v
            loaded_files.append(str(candidate))
        except Exception:
            pass

    return loaded_files


def get_safe_config_diagnostic(dotenv_path: Optional[str] = None) -> Dict[str, Any]:
    """
    Loads .env if present and returns sanitized configuration diagnostics.
    NEVER includes the actual operator API token.
    """
    loaded_files = _load_dotenv_if_present(dotenv_path)
    backend_url = os.environ.get("SPOTMICRO_BACKEND_URL", "").strip()
    token = os.environ.get("SPOTMICRO_OPERATOR_API_TOKEN", "").strip()
    raw_hw = os.environ.get("SPOTMICRO_HARDWARE_ENABLED", "false").strip()
    try:
        hw_enabled = _parse_bool_env(raw_hw, default=False)
    except ConfigurationError:
        hw_enabled = False

    raw_ultra = os.environ.get("SPOTMICRO_ULTRASONIC_ENABLED", "false").strip()
    try:
        ultra_enabled = _parse_bool_env(raw_ultra, default=False)
    except ConfigurationError:
        ultra_enabled = False

    return {
        "dotenv_loaded_from": loaded_files,
        "backend_url_status": "SET" if backend_url else "MISSING",
        "backend_url": backend_url or None,
        "token_status": "SET" if token else "MISSING",
        "token_length": len(token),
        "hardware_enabled": hw_enabled,
        "ultrasonic_enabled": ultra_enabled,
    }


def _parse_bool_env(raw_val: Optional[str], default: bool = False) -> bool:
    """Parses a boolean environment variable, failing closed on invalid input."""
    if raw_val is None or not str(raw_val).strip():
        return default
    normalized = str(raw_val).strip().lower()
    if normalized in ("true", "1", "yes", "on"):
        return True
    if normalized in ("false", "0", "no", "off"):
        return False
    raise ConfigurationError(f"Invalid boolean value for SPOTMICRO_HARDWARE_ENABLED: {raw_val!r}")


def load_agent_config(
    backend_url: Optional[str] = None,
    operator_token: Optional[str] = None,
    watchdog_timeout_s: Optional[float] = None,
    heartbeat_interval_s: Optional[float] = None,
    hardware_enabled: Optional[bool] = None,
    camera_enabled: Optional[bool] = None,
    camera_fps: Optional[float] = None,
    camera_yolo_enabled: Optional[bool] = None,
    ultrasonic_enabled: Optional[bool] = None,
    ultrasonic_interval_s: Optional[float] = None,
    ultrasonic_threshold_cm: Optional[float] = None,
    dotenv_path: Optional[str] = None,
) -> RobotAgentConfig:
    """
    Loads configuration from explicitly provided parameters, local .env, or environment:
    - SPOTMICRO_BACKEND_URL
    - SPOTMICRO_OPERATOR_API_TOKEN
    - SPOTMICRO_WATCHDOG_TIMEOUT_S (optional, default 5.0)
    - SPOTMICRO_HEARTBEAT_INTERVAL_S (optional, default 2.0)
    - SPOTMICRO_HARDWARE_ENABLED (optional, default false)

    Raises ConfigurationError if required settings are absent or invalid.
    """
    _load_dotenv_if_present(dotenv_path)

    resolved_url = backend_url or os.environ.get("SPOTMICRO_BACKEND_URL", "").strip()
    resolved_token = operator_token or os.environ.get("SPOTMICRO_OPERATOR_API_TOKEN", "").strip()

    if watchdog_timeout_s is None:
        raw_watchdog = os.environ.get("SPOTMICRO_WATCHDOG_TIMEOUT_S", "5.0").strip()
        try:
            watchdog_timeout_s = float(raw_watchdog)
        except ValueError:
            raise ConfigurationError(f"Invalid SPOTMICRO_WATCHDOG_TIMEOUT_S: {raw_watchdog}")

    if heartbeat_interval_s is None:
        raw_heartbeat = os.environ.get("SPOTMICRO_HEARTBEAT_INTERVAL_S", "2.0").strip()
        try:
            heartbeat_interval_s = float(raw_heartbeat)
        except ValueError:
            raise ConfigurationError(f"Invalid SPOTMICRO_HEARTBEAT_INTERVAL_S: {raw_heartbeat}")

    if hardware_enabled is None:
        hardware_enabled = _parse_bool_env(
            os.environ.get("SPOTMICRO_HARDWARE_ENABLED", "false"),
            default=False,
        )

    if camera_enabled is None:
        camera_enabled = _parse_bool_env(
            os.environ.get("SPOTMICRO_CAMERA_ENABLED", "false"),
            default=False,
        )

    if camera_fps is None:
        raw_cam_fps = os.environ.get("SPOTMICRO_CAMERA_FPS", "5.0").strip()
        try:
            camera_fps = float(raw_cam_fps)
        except ValueError:
            raise ConfigurationError(f"Invalid SPOTMICRO_CAMERA_FPS: {raw_cam_fps}")

    if camera_yolo_enabled is None:
        camera_yolo_enabled = _parse_bool_env(
            os.environ.get("SPOTMICRO_CAMERA_YOLO", "false"),
            default=False,
        )

    if ultrasonic_enabled is None:
        ultrasonic_enabled = _parse_bool_env(
            os.environ.get("SPOTMICRO_ULTRASONIC_ENABLED", "false"),
            default=False,
        )

    if ultrasonic_interval_s is None:
        raw_u_int = os.environ.get("SPOTMICRO_ULTRASONIC_INTERVAL_S", "0.25").strip()
        try:
            ultrasonic_interval_s = float(raw_u_int)
        except ValueError:
            raise ConfigurationError(f"Invalid SPOTMICRO_ULTRASONIC_INTERVAL_S: {raw_u_int}")

    if ultrasonic_threshold_cm is None:
        raw_u_thresh = os.environ.get("SPOTMICRO_ULTRASONIC_THRESHOLD_CM", "30.0").strip()
        try:
            ultrasonic_threshold_cm = float(raw_u_thresh)
        except ValueError:
            raise ConfigurationError(f"Invalid SPOTMICRO_ULTRASONIC_THRESHOLD_CM: {raw_u_thresh}")

    return RobotAgentConfig(
        backend_url=resolved_url,
        operator_token=resolved_token,
        watchdog_timeout_s=watchdog_timeout_s,
        heartbeat_interval_s=heartbeat_interval_s,
        hardware_enabled=hardware_enabled,
        camera_enabled=camera_enabled,
        camera_fps=camera_fps,
        camera_yolo_enabled=camera_yolo_enabled,
        ultrasonic_enabled=ultrasonic_enabled,
        ultrasonic_interval_s=ultrasonic_interval_s,
        ultrasonic_threshold_cm=ultrasonic_threshold_cm,
    )

