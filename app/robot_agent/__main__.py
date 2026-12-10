"""
SpotMicro Robot Agent CLI Entrypoint
====================================
Starts the authenticated Raspberry Pi 5 Robot Agent connecting to the
SpotMicro Render Web Backend.

Usage:
    python -m app.robot_agent
    python -m app.robot_agent --check

SAFETY CONSTRAINTS:
- SPOTMICRO_HARDWARE_ENABLED defaults to false.
- Startup NEVER issues automatic servo movement (remains in SAFE_IDLE / STOP).
- Cleanly releases CH0-CH3 and shuts down on SIGINT / SIGTERM.
- Never prints or logs API tokens or credentials.
"""

from __future__ import annotations

import argparse
import json
import logging
import signal
import sys
import time

from app.robot_agent.client import RobotAgent
from app.robot_agent.config import (
    ConfigurationError,
    get_safe_config_diagnostic,
    load_agent_config,
)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="SpotMicro Robot Agent Runner")
    parser.add_argument(
        "--check",
        action="store_true",
        help="Print current safe config/agent/hardware status and exit without connecting.",
    )
    parser.add_argument(
        "--wait-timeout",
        type=float,
        default=15.0,
        help="Socket.IO connection timeout in seconds (default: 15.0).",
    )
    parser.add_argument(
        "--camera",
        action="store_true",
        default=None,
        help="Enable optional throttled JPEG camera streaming over Socket.IO.",
    )
    parser.add_argument(
        "--camera-fps",
        type=float,
        default=None,
        help="Max camera streaming FPS when --camera is enabled (default: 5.0).",
    )
    parser.add_argument(
        "--camera-yolo",
        action="store_true",
        default=None,
        help="Enable non-blocking YOLO11n inference in camera thread if weights exist.",
    )
    parser.add_argument(
        "--ultrasonic",
        action="store_true",
        default=None,
        help="Enable sequential HC-SR04 4-direction ultrasonic sensor polling.",
    )
    parser.add_argument(
        "--ultrasonic-interval",
        type=float,
        default=None,
        help="Ultrasonic polling interval in seconds (default: 0.25).",
    )
    parser.add_argument(
        "--ultrasonic-threshold",
        type=float,
        default=None,
        help="Obstacle warning distance threshold in centimetres (default: 30.0).",
    )
    args = parser.parse_args(argv)

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] [%(levelname)s] [%(name)s] %(message)s",
        datefmt="%H:%M:%S",
    )
    logger = logging.getLogger("SpotMicroRobotAgent.Runner")

    diag = get_safe_config_diagnostic()
    logger.info(
        "Config diagnostic: BACKEND_URL=%s, TOKEN=%s, HARDWARE_ENABLED=%s, dotenv=%s",
        diag["backend_url_status"],
        diag["token_status"],
        str(diag["hardware_enabled"]).lower(),
        diag["dotenv_loaded_from"] or "none",
    )

    if args.check:
        try:
            cfg = load_agent_config(
                ultrasonic_enabled=args.ultrasonic,
                ultrasonic_interval_s=args.ultrasonic_interval,
                ultrasonic_threshold_cm=args.ultrasonic_threshold,
            )
            agent = RobotAgent(config=cfg)
        except ConfigurationError as e:
            logger.warning(f"Configuration check: {e}. Creating fail-closed safe agent.")
            agent = RobotAgent(config=None)
        output = {
            "diagnostic": diag,
            "agent_status": agent.get_status(),
        }
        print(json.dumps(output, indent=2))
        agent.shutdown()
        return 0

    try:
        cfg = load_agent_config(
            camera_enabled=args.camera,
            camera_fps=args.camera_fps,
            camera_yolo_enabled=args.camera_yolo,
            ultrasonic_enabled=args.ultrasonic,
            ultrasonic_interval_s=args.ultrasonic_interval,
            ultrasonic_threshold_cm=args.ultrasonic_threshold,
        )
    except ConfigurationError as e:
        logger.error(f"Configuration error: {e}")
        return 1

    agent = RobotAgent(config=cfg)
    stopping = False

    def _handle_signal(signum, _frame):
        nonlocal stopping
        logger.info(f"Received signal {signum}; shutting down RobotAgent safely...")
        stopping = True

    signal.signal(signal.SIGINT, _handle_signal)
    signal.signal(signal.SIGTERM, _handle_signal)

    try:
        connected = agent.connect(wait_timeout=args.wait_timeout)
        status = agent.get_status()
        logger.info(
            "Startup status: "
            f"connected={status['connected']}, "
            f"hardware_enabled={status['hardware_enabled']}, "
            f"hardware_ready={status['hardware_ready']}, "
            f"hardware_active={status['hardware_active']}, "
            f"safety_state={status['safety_state']}, "
            f"command={status['safety_authority']['current_command']}"
        )
        if not connected:
            logger.error("Failed to establish authenticated connection to backend.")
            agent.shutdown()
            return 1

        while not stopping and agent.sio.connected:
            time.sleep(0.5)
    finally:
        agent.shutdown()

    return 0


if __name__ == "__main__":
    sys.exit(main())

