#!/usr/bin/env python3
"""Manual XLeRobot calibration runner for Raspberry Pi bring-up.

Opens only the two motor-controller serial buses, verifies the expected ID/model
sets, runs XLerobot.calibrate(), and disconnects with torque disabled. It does
not connect cameras, call configure(), run teleop, or send action commands.

Calibration writes motor homing offsets and position limits. Review the physical
safety setup before using this script.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from xlerobot_device_map import (
    EXPECTED_LEFT_HEAD_IDS,
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    PORT_LEFT_HEAD,
    PORT_RIGHT_BASE,
)


CONFIRM_PHRASE = "CALIBRATE XLEROBOT"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-id",
        default="xlerobot",
        help="Calibration file id. Defaults to %(default)r.",
    )
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument(
        "--confirm-writes",
        action="store_true",
        help="Required. Acknowledge that this calibration writes motor settings.",
    )
    return parser.parse_args()


def print_safety_notice(robot_id: str) -> None:
    print("Manual XLeRobot calibration. This writes motor calibration data.")
    print("Avoids XLerobot.connect(), cameras, configure(), teleop, and actions.")
    print(f"Calibration id: {robot_id}")
    print("\nBefore continuing, verify all of the following:")
    print("  1. Wheels are lifted or mechanically blocked.")
    print("  2. Arms and head are supported, clear of the body, and safe to move by hand.")
    print("  3. No payload is held in either gripper.")
    print("  4. 12V cutoff is within reach.")
    print("  5. The latest read-only ID scan matched robot_left_head IDs 1-8 and robot_right_base IDs 1-9.")


def require_serial_paths() -> None:
    missing = []
    for label, port in (("robot_left_head", PORT_LEFT_HEAD), ("robot_right_base", PORT_RIGHT_BASE)):
        if not Path(port).exists():
            missing.append((label, port))

    if not missing:
        return

    print("Missing expected serial paths:")
    for label, port in missing:
        print(f"  {label}: {port}")
    raise SystemExit(1)


def require_confirm_writes(confirm_writes: bool) -> None:
    if not confirm_writes:
        print("\nRefusing to start because --confirm-writes was not provided.")
        print("Re-run with --confirm-writes only after the physical safety setup is reviewed.")
        raise SystemExit(2)


def require_confirmation_phrase() -> None:
    answer = input(f"\nType {CONFIRM_PHRASE!r} to open motor buses and start calibration: ")
    if answer.strip() != CONFIRM_PHRASE:
        print("Confirmation did not match. Exiting before opening serial ports.")
        raise SystemExit(2)


def expected_models(bus: Any) -> dict[int, int]:
    return {motor.id: bus.model_number_table[motor.model] for motor in bus.motors.values()}


def verify_bus(label: str, bus: Any, expected_ids: set[int], baudrate: int, retries: int) -> None:
    print(f"\n[{label}] {bus.port}")
    bus.connect(handshake=False)
    bus.set_baudrate(baudrate)

    ids_models = bus.broadcast_ping(num_retry=retries) or {}
    found_ids = set(ids_models)
    if found_ids != expected_ids:
        expected = ",".join(str(motor_id) for motor_id in sorted(expected_ids))
        found = ",".join(str(motor_id) for motor_id in sorted(found_ids)) or "none"
        raise RuntimeError(f"{label} ID mismatch: expected {expected}; found {found}")

    model_expectations = expected_models(bus)
    wrong_models = {
        motor_id: (model_expectations[motor_id], model_number)
        for motor_id, model_number in ids_models.items()
        if model_expectations[motor_id] != model_number
    }
    if wrong_models:
        lines = [f"{label} model mismatch:"]
        for motor_id, (expected_model, found_model) in sorted(wrong_models.items()):
            lines.append(f"  id={motor_id}: expected model {expected_model}, found {found_model}")
        raise RuntimeError("\n".join(lines))

    print(f"  verified IDs: {','.join(str(motor_id) for motor_id in sorted(found_ids))}")


def backup_existing_calibration(calibration_fpath: Path) -> None:
    if not calibration_fpath.is_file():
        return

    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_fpath = calibration_fpath.with_name(f"{calibration_fpath.name}.{timestamp}.bak")
    shutil.copy2(calibration_fpath, backup_fpath)
    print(f"Backed up existing calibration to {backup_fpath}")


def disconnect_bus(label: str, bus: Any) -> None:
    if not bus.is_connected:
        return

    try:
        bus.disconnect(disable_torque=True)
        print(f"  {label}: disconnected with torque disabled")
    except Exception as exc:
        print(f"  {label}: warning: disconnect failed: {exc.__class__.__name__}: {exc}")


def main() -> None:
    args = parse_args()
    print_safety_notice(args.robot_id)
    require_confirm_writes(args.confirm_writes)
    require_serial_paths()
    require_confirmation_phrase()

    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    robot = XLerobot(XLerobotConfig(id=args.robot_id, cameras={}))
    backup_existing_calibration(robot.calibration_fpath)

    try:
        print("\nOpening and verifying motor buses before calibration.")
        verify_bus("robot_left_head", robot.bus_left_head, EXPECTED_LEFT_HEAD_IDS, args.baudrate, args.retries)
        verify_bus("robot_right_base", robot.bus_right_base, EXPECTED_RIGHT_BASE_IDS, args.baudrate, args.retries)

        print("\nStarting XLerobot.calibrate(). Follow the prompts carefully.")
        robot.calibrate()
        print(f"\nCalibration saved to {robot.calibration_fpath}")
    finally:
        print("\nDisconnecting motor buses with torque disabled.")
        if "robot" in locals():
            disconnect_bus("robot_left_head", robot.bus_left_head)
            disconnect_bus("robot_right_base", robot.bus_right_base)


if __name__ == "__main__":
    main()
