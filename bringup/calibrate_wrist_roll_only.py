#!/usr/bin/env python3
"""Repair XLeRobot wrist-roll calibration entries.

Loads the existing calibration JSON, recalibrates the selected wrist-roll joints,
updates only those JSON entries, and writes only their homing/min/max records.
Avoids XLerobot.connect(), cameras, configure(), teleop, and action commands.
"""

from __future__ import annotations

import argparse
import shutil
from datetime import datetime
from pathlib import Path
from typing import Any

from lerobot.motors import MotorCalibration
from lerobot.motors.feetech import OperatingMode

from xlerobot_device_map import (
    EXPECTED_LEFT_HEAD_IDS,
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    PORT_LEFT_HEAD,
    PORT_RIGHT_BASE,
)


CONFIRM_PHRASE = "REPAIR WRIST ROLL"
LEFT_WRIST = "left_arm_wrist_roll"
RIGHT_WRIST = "right_arm_wrist_roll"


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-id",
        default="xlerobot",
        help="Calibration file id. Defaults to %(default)r.",
    )
    parser.add_argument(
        "--side",
        choices=("both", "left", "right"),
        default="both",
        help="Which robot-relative wrist roll to repair. Defaults to %(default)r.",
    )
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument(
        "--confirm-writes",
        action="store_true",
        help="Required. Acknowledge that this writes wrist-roll calibration settings.",
    )
    return parser.parse_args()


def print_safety_notice(robot_id: str, side: str) -> None:
    print("Wrist-roll-only XLeRobot calibration repair.")
    print("Updates only wrist-roll calibration entries and motor records.")
    print("Avoids XLerobot.connect(), cameras, configure(), teleop, and actions.")
    print(f"Calibration id: {robot_id}")
    print(f"Side: {side}")
    print("\nBefore continuing, verify all of the following:")
    print("  1. Wheels are lifted or mechanically blocked.")
    print("  2. Arms and head are supported, clear of the body, and safe to move by hand.")
    print("  3. 12V cutoff is within reach.")
    print("  4. You know which joint is wrist roll: rotate the gripper/wrist around the forearm axis.")
    print("  5. Existing full calibration is mostly good and only wrist-roll ranges need repair.")


def require_confirm_writes(confirm_writes: bool) -> None:
    if not confirm_writes:
        print("\nRefusing to start because --confirm-writes was not provided.")
        print("Re-run with --confirm-writes only after the physical safety setup is reviewed.")
        raise SystemExit(2)


def require_confirmation_phrase() -> None:
    answer = input(f"\nType {CONFIRM_PHRASE!r} to open motor buses and repair wrist-roll calibration: ")
    if answer.strip() != CONFIRM_PHRASE:
        print("Confirmation did not match. Exiting before opening serial ports.")
        raise SystemExit(2)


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


def backup_existing_calibration(calibration_fpath: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_fpath = calibration_fpath.with_name(f"{calibration_fpath.name}.{timestamp}.bak")
    shutil.copy2(calibration_fpath, backup_fpath)
    print(f"Backed up existing calibration to {backup_fpath}")
    return backup_fpath


def require_existing_calibration(robot: Any) -> None:
    if not robot.calibration_fpath.is_file():
        raise SystemExit(f"Existing calibration file not found: {robot.calibration_fpath}")

    expected_names = set(robot.bus_left_head.motors) | set(robot.bus_right_base.motors)
    missing = [name for name in expected_names if name not in robot.calibration]
    if missing:
        missing_names = ", ".join(sorted(missing))
        raise SystemExit(f"Existing calibration is missing entries: {missing_names}")


def print_previous_wrist_calibration(robot: Any, motor_name: str) -> None:
    calibration = robot.calibration[motor_name]
    print(
        f"  previous {motor_name}: homing_offset={calibration.homing_offset}, "
        f"range_min={calibration.range_min}, range_max={calibration.range_max}"
    )


def set_half_turn_homing_clamped(bus: Any, motor_name: str) -> int:
    """Set wrist homing while handling the Feetech signed-offset edge case."""
    bus.reset_calibration([motor_name])
    actual_positions = bus.sync_read("Present_Position", [motor_name], normalize=False)
    homing_offsets = bus._get_half_turn_homings(actual_positions)
    offset = int(homing_offsets[motor_name])

    model = bus._get_motor_model(motor_name)
    max_offset = int((bus.model_resolution_table[model] - 1) / 2)
    clamped_offset = max(-max_offset, min(max_offset, offset))
    if clamped_offset != offset:
        print(f"  clamped homing offset from {offset} to {clamped_offset}")

    bus.write("Homing_Offset", motor_name, clamped_offset)
    return clamped_offset


def repair_wrist_roll(label: str, bus: Any, motor_name: str, robot: Any) -> None:
    print(f"\nRepairing {label}: {motor_name}")
    previous_calibration = robot.calibration[motor_name]
    print_previous_wrist_calibration(robot, motor_name)

    calibration_may_have_changed = False
    try:
        bus.disable_torque(motor_name)
        bus.write("Operating_Mode", motor_name, OperatingMode.POSITION.value)
        input(f"Move only {label} wrist roll to the middle of its safe rotation range, then press ENTER....")

        calibration_may_have_changed = True
        homing_offset = set_half_turn_homing_clamped(bus, motor_name)
        print(
            f"Rotate only {label} wrist roll through its safe usable roll range. "
            "Do not force hard stops. Press ENTER to stop recording..."
        )
        range_mins, range_maxes = bus.record_ranges_of_motion([motor_name])

        motor = bus.motors[motor_name]
        calibration = MotorCalibration(
            id=motor.id,
            drive_mode=0,
            homing_offset=homing_offset,
            range_min=range_mins[motor_name],
            range_max=range_maxes[motor_name],
        )

        bus.write_calibration({motor_name: calibration}, cache=False)
        robot.calibration[motor_name] = calibration
        robot._save_calibration()
        print(
            f"  updated {motor_name}: homing_offset={calibration.homing_offset}, "
            f"range_min={calibration.range_min}, range_max={calibration.range_max}"
        )
        print(f"  saved {motor_name} to {robot.calibration_fpath}")
    except Exception:
        if calibration_may_have_changed:
            print(f"  repair failed; restoring previous {motor_name} calibration")
            try:
                bus.write_calibration({motor_name: previous_calibration}, cache=False)
                robot.calibration[motor_name] = previous_calibration
                robot._save_calibration()
                print(f"  restored previous {motor_name} calibration")
            except Exception as restore_exc:
                print(
                    f"  warning: failed to restore previous {motor_name} calibration: "
                    f"{restore_exc.__class__.__name__}: {restore_exc}"
                )
        raise


def disconnect_wrist_bus(label: str, bus: Any, motor_name: str) -> None:
    if not bus.is_connected:
        return

    try:
        bus.disable_torque(motor_name, num_retry=5)
    except Exception as exc:
        print(f"  {label}: warning: wrist torque-disable failed: {exc.__class__.__name__}: {exc}")

    try:
        bus.disconnect(disable_torque=False)
        print(f"  {label}: disconnected")
    except Exception as exc:
        print(f"  {label}: warning: disconnect failed: {exc.__class__.__name__}: {exc}")


def main() -> None:
    args = parse_args()
    print_safety_notice(args.robot_id, args.side)
    require_confirm_writes(args.confirm_writes)
    require_serial_paths()
    require_confirmation_phrase()

    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    robot = XLerobot(XLerobotConfig(id=args.robot_id, cameras={}))
    require_existing_calibration(robot)
    backup_existing_calibration(robot.calibration_fpath)

    repair_left = args.side in {"both", "left"}
    repair_right = args.side in {"both", "right"}

    try:
        if repair_left:
            verify_bus("robot_left_head", robot.bus_left_head, EXPECTED_LEFT_HEAD_IDS, args.baudrate, args.retries)
            repair_wrist_roll("robot-left", robot.bus_left_head, LEFT_WRIST, robot)

        if repair_right:
            verify_bus("robot_right_base", robot.bus_right_base, EXPECTED_RIGHT_BASE_IDS, args.baudrate, args.retries)
            repair_wrist_roll("robot-right", robot.bus_right_base, RIGHT_WRIST, robot)

        print(f"\nUpdated calibration saved to {robot.calibration_fpath}")
    finally:
        print("\nDisconnecting wrist-roll buses.")
        if "robot" in locals():
            if repair_left:
                disconnect_wrist_bus("robot_left_head", robot.bus_left_head, LEFT_WRIST)
            if repair_right:
                disconnect_wrist_bus("robot_right_base", robot.bus_right_base, RIGHT_WRIST)


if __name__ == "__main__":
    main()
