#!/usr/bin/env python3
"""Read-only Feetech motor ID scan for XLeRobot bring-up.

This intentionally avoids XLerobot.connect(), calibration, configure(), torque
commands, and all motor writes. It only opens serial ports, broadcasts pings,
prints detected IDs/model numbers, and closes the ports without disabling torque.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot.motors.feetech import FeetechMotorsBus

from xlerobot_device_map import (
    EXPECTED_LEFT_HEAD_IDS,
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    PORT_LEFT_HEAD,
    PORT_RIGHT_BASE,
)

DEFAULT_PORTS = (
    ("robot_left_head", PORT_LEFT_HEAD),
    ("robot_right_base", PORT_RIGHT_BASE),
)


def classify(ids: set[int]) -> str:
    if ids == EXPECTED_LEFT_HEAD_IDS:
        return "matches robot_left_head: left arm IDs 1-6 + head IDs 7-8"
    if ids == EXPECTED_RIGHT_BASE_IDS:
        return "matches robot_right_base: right arm IDs 1-6 + base IDs 7-9"
    if not ids:
        return "no servo IDs detected"
    return "unexpected/partial ID set; inspect wiring, power, and motor IDs before proceeding"


def scan_port(label: str, port: str, baudrate: int, retries: int) -> dict[int, int]:
    print(f"\n[{label}] {port}")
    if not Path(port).exists():
        print("  missing serial path")
        return {}

    bus = FeetechMotorsBus(port=port, motors={})
    connected = False
    try:
        bus.connect(handshake=False)
        connected = True
        bus.set_baudrate(baudrate)
        ids_models = bus.broadcast_ping(num_retry=retries) or {}
    except Exception as exc:  # keep bring-up output useful; do not retry with writes
        print(f"  scan failed: {exc.__class__.__name__}: {exc}")
        ids_models = {}
    finally:
        if connected:
            try:
                bus.disconnect(disable_torque=False)
            except Exception as exc:
                print(f"  warning: close failed: {exc.__class__.__name__}: {exc}")

    ids = set(ids_models)
    if ids_models:
        for motor_id, model_number in sorted(ids_models.items()):
            print(f"  id={motor_id}: model={model_number}")
    print(f"  result: {classify(ids)}")
    return ids_models


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--port",
        action="append",
        metavar="LABEL=PATH",
        help="Scan one labelled port. May be repeated. Defaults to this Pi's two known controllers.",
    )
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    if args.port:
        ports = []
        for item in args.port:
            if "=" not in item:
                raise SystemExit(f"Invalid --port {item!r}; expected LABEL=PATH")
            label, path = item.split("=", 1)
            ports.append((label, path))
    else:
        ports = list(DEFAULT_PORTS)

    print("Read-only Feetech scan. No torque/config/calibration writes are sent.")
    print("With 12V servo power OFF, detecting no IDs is expected.\n")
    for label, port in ports:
        scan_port(label, port, args.baudrate, args.retries)


if __name__ == "__main__":
    main()
