#!/usr/bin/env python3
"""Tiny first-motion test for XLeRobot bring-up.

Moves one selected position-mode joint a small raw delta from its current
position, then returns near start.  Intentionally avoids XLerobot.connect(),
cameras, configure(), teleop, and action commands.  This is safer than running
the official teleop/pi0.5 examples which can move both arms immediately.

Usage:
    python bringup/tiny_motion_test.py --confirm-writes --joint head_pan
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode

from xlerobot_device_map import (
    EXPECTED_LEFT_HEAD_IDS,
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    PORT_LEFT_HEAD,
    PORT_RIGHT_BASE,
)

CONFIRM_PHRASE = "TINY MOTION XLEROBOT"
DEFAULT_DELTA = 20
MOVE_WAIT_S = 2.0
RETURN_WAIT_S = 2.0

LEFT_HEAD_JOINTS: set[str] = {
    "left_arm_shoulder_pan",
    "left_arm_shoulder_lift",
    "left_arm_elbow_flex",
    "left_arm_wrist_flex",
    "left_arm_wrist_roll",
    "left_arm_gripper",
    "head_pan",
    "head_tilt",
}

RIGHT_BASE_JOINTS: set[str] = {
    "right_arm_shoulder_pan",
    "right_arm_shoulder_lift",
    "right_arm_elbow_flex",
    "right_arm_wrist_flex",
    "right_arm_wrist_roll",
    "right_arm_gripper",
}

BASE_WHEEL_JOINTS: set[str] = {
    "base_left_wheel",
    "base_back_wheel",
    "base_right_wheel",
}

ALL_SUPPORTED_JOINTS = sorted(LEFT_HEAD_JOINTS | RIGHT_BASE_JOINTS)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--joint",
        default="head_pan",
        choices=ALL_SUPPORTED_JOINTS,
        help="Joint to test. Defaults to %(default)r.",
    )
    parser.add_argument(
        "--delta",
        type=int,
        default=DEFAULT_DELTA,
        help=f"Raw encoder delta from current position. Defaults to %(default)d.",
    )
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument(
        "--robot-id",
        default="xlerobot",
        help="Calibration file id. Defaults to %(default)r.",
    )
    parser.add_argument(
        "--confirm-writes",
        action="store_true",
        help="Required. Acknowledge that this moves a motor.",
    )
    return parser.parse_args()


def print_safety_notice(joint: str, delta: int) -> None:
    print("Tiny first-motion XLeRobot test.")
    print(f"Joint: {joint}")
    print(f"Raw delta: {delta}")
    print("\nBefore continuing, verify all of the following:")
    print("  1. Wheels are lifted or mechanically blocked.")
    print("  2. Arms and head are supported, clear of the body, and safe to move.")
    print("  3. 12V cutoff is within reach.")
    print("  4. Calibration is complete and healthy (run read_only_position_check first).")
    print("  5. The selected joint is free to move a small amount.")


def require_confirm_writes(confirm_writes: bool) -> None:
    if not confirm_writes:
        print("\nRefusing to start because --confirm-writes was not provided.")
        print("Re-run with --confirm-writes only after the physical safety setup is reviewed.")
        raise SystemExit(2)


def require_confirmation_phrase() -> None:
    answer = input(f"\nType {CONFIRM_PHRASE!r} to open motor buses and run tiny motion test: ")
    if answer.strip() != CONFIRM_PHRASE:
        print("Confirmation did not match. Exiting before opening serial ports.")
        raise SystemExit(2)


def require_serial_paths() -> None:
    missing = []
    for label, port in (
        ("robot_left_head", PORT_LEFT_HEAD),
        ("robot_right_base", PORT_RIGHT_BASE),
    ):
        if not Path(port).exists():
            missing.append((label, port))
    if not missing:
        return
    print("Missing expected serial paths:")
    for label, port in missing:
        print(f"  {label}: {port}")
    raise SystemExit(1)


def expected_models(bus: Any) -> dict[int, int]:
    return {motor.id: bus.model_number_table[motor.model] for motor in bus.motors.values()}


def verify_bus(label: str, bus: Any, expected_ids: set[int], baudrate: int, retries: int) -> None:
    print(f"\n[{label}] {bus.port}")
    bus.connect(handshake=False)
    bus.set_baudrate(baudrate)
    ids_models = bus.broadcast_ping(num_retry=retries) or {}
    found_ids = set(ids_models)
    if found_ids != expected_ids:
        expected = ",".join(str(mid) for mid in sorted(expected_ids))
        found = ",".join(str(mid) for mid in sorted(found_ids)) or "none"
        raise RuntimeError(f"{label} ID mismatch: expected {expected}; found {found}")
    model_expectations = expected_models(bus)
    wrong_models = {
        mid: (model_expectations[mid], model_number)
        for mid, model_number in ids_models.items()
        if model_expectations[mid] != model_number
    }
    if wrong_models:
        lines = [f"{label} model mismatch:"]
        for mid, (exp, fnd) in sorted(wrong_models.items()):
            lines.append(f"  id={mid}: expected model {exp}, found {fnd}")
        raise RuntimeError("\n".join(lines))
    print(f"  verified IDs: {','.join(str(mid) for mid in sorted(found_ids))}")


def require_existing_calibration(robot: Any, joint: str) -> None:
    if not robot.calibration_fpath.is_file():
        raise SystemExit(f"Existing calibration file not found: {robot.calibration_fpath}")
    if joint not in robot.calibration:
        names = ", ".join(sorted(robot.calibration))
        raise SystemExit(f"Joint {joint!r} not found in calibration. Available: {names}")


def check_joint_range(joint: str, cal: MotorCalibration, raw: int) -> None:
    if raw < cal.range_min or raw > cal.range_max:
        print(f"  WARNING: {joint} at {raw}, outside calibration [{cal.range_min}, {cal.range_max}]")
    if cal.range_max - cal.range_min < 100:
        print(f"  WARNING: {joint} calibration range is very narrow ({cal.range_min}-{cal.range_max})")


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
    print_safety_notice(args.joint, args.delta)
    require_confirm_writes(args.confirm_writes)
    require_serial_paths()
    require_confirmation_phrase()

    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    robot = XLerobot(XLerobotConfig(id=args.robot_id, cameras={}))
    require_existing_calibration(robot, args.joint)

    # Determine which physical bus the selected joint lives on
    if args.joint in LEFT_HEAD_JOINTS:
        bus_label = "robot_left_head"
        port = PORT_LEFT_HEAD
        expected_ids = EXPECTED_LEFT_HEAD_IDS
        bus: FeetechMotorsBus = robot.bus_left_head
    elif args.joint in RIGHT_BASE_JOINTS:
        bus_label = "robot_right_base"
        port = PORT_RIGHT_BASE
        expected_ids = EXPECTED_RIGHT_BASE_IDS
        bus = robot.bus_right_base
    else:
        raise SystemExit(f"Joint {args.joint!r} is a base-wheel joint; not supported yet.")

    try:
        verify_bus(bus_label, bus, expected_ids, args.baudrate, args.retries)

        cal = robot.calibration[args.joint]
        initial_raw = bus.read("Present_Position", args.joint, normalize=False)
        print(f"  current {args.joint}: {initial_raw}  (cal range: {cal.range_min}-{cal.range_max})")
        check_joint_range(args.joint, cal, initial_raw)

        # Torque must be off to write Operating_Mode on Feetech servos.
        bus.disable_torque(args.joint, num_retry=2)
        bus.write("Operating_Mode", args.joint, OperatingMode.POSITION.value)

        # Re-read position right before enabling torque, then prime Goal_Position
        # to that value so torque-on does not lurch from a stale target.
        start_raw = bus.read("Present_Position", args.joint, normalize=False)
        if abs(start_raw - initial_raw) > max(5, abs(args.delta)):
            raise RuntimeError(
                f"{args.joint} drifted from {initial_raw} to {start_raw} while torque was off; "
                "aborting before enabling torque."
            )
        bus.write("Goal_Position", args.joint, start_raw, normalize=False)
        bus.enable_torque(args.joint, num_retry=2)
        print(f"  torque enabled with hold goal = {start_raw} (no lurch)")
        time.sleep(0.2)

        goal_raw = start_raw + args.delta
        if goal_raw < cal.range_min or goal_raw > cal.range_max:
            print(f"  WARNING: goal {goal_raw} outside cal range [{cal.range_min}, {cal.range_max}]")

        bus.write("Goal_Position", args.joint, goal_raw, normalize=False)
        print(f"  -> commanding {args.joint} to {goal_raw} (delta={args.delta:+d})")
        time.sleep(MOVE_WAIT_S)

        after_raw = bus.read("Present_Position", args.joint, normalize=False)
        actual_delta = after_raw - start_raw
        print(f"  after move: {after_raw}  (actual delta: {actual_delta:+d})")

        # Return close to start
        bus.write("Goal_Position", args.joint, start_raw, normalize=False)
        time.sleep(RETURN_WAIT_S)

        final_raw = bus.read("Present_Position", args.joint, normalize=False)
        print(f"  final:      {final_raw}  (return delta: {final_raw - start_raw:+d})")

        print("\nTiny motion test completed successfully.")
    finally:
        print("\nDisconnecting motor bus with torque disabled.")
        if "bus" in locals() and bus.is_connected:
            try:
                bus.disable_torque(args.joint, num_retry=5)
                print(f"  {args.joint}: torque disabled")
            except Exception as exc:
                print(f"  warning: torque-disable failed: {exc.__class__.__name__}: {exc}")
            disconnect_bus(bus_label, bus)


if __name__ == "__main__":
    main()
