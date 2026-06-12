#!/usr/bin/env python3
"""Targeted pi0.5 calibration range repair for XLeRobot arm joints.

Repairs selected arm-joint calibration records one at a time for pi0.5 range or
scale mismatches where calibration does not cover observed state/action ranges.

Safety constraints:
- avoids XLerobot.connect(), cameras, configure(), teleop, dataset recording,
  pi0.5 inference, and action commands
- opens only the motor bus required for the selected joints
- verifies expected IDs/models before calibration writes
- backs up the calibration JSON before the first repair
- saves after each successfully repaired joint
- restores that joint's previous calibration if a repair fails after touching it

Do not fake wider JSON ranges. Repair only after placing the joint at the
physical middle and sweeping its real safe usable range.
"""

from __future__ import annotations

import argparse
import json
import shutil
import sys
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


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "software" / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from pi05_calibration_diagnostic import build_report, print_report  # noqa: E402
from pi05_xlerobot_common import JOINT_ORDER  # noqa: E402


CONFIRM_PHRASE = "REPAIR PI05 CALIBRATION"
STATUS_RANK = {"OK": 0, "BORDERLINE": 1, "REPAIR": 2}

PRIORITY_JOINTS = (
    "left_arm_shoulder_pan",
    "left_arm_wrist_flex",
    "left_arm_wrist_roll",
    "right_arm_shoulder_pan",
    "right_arm_wrist_flex",
    "right_arm_wrist_roll",
)

BORDERLINE_JOINTS = (
    "right_arm_shoulder_lift",
    "right_arm_elbow_flex",
)

REPAIRABLE_JOINTS = tuple(joint for joint in JOINT_ORDER if not joint.endswith("gripper"))


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-id", default="xlerobot", help="Calibration file id. Defaults to %(default)r.")
    parser.add_argument(
        "--joint",
        action="append",
        choices=REPAIRABLE_JOINTS,
        help="Repair one selected non-gripper arm joint. Repeat for multiple joints.",
    )
    parser.add_argument(
        "--priority-joints",
        action="store_true",
        help="Repair the six high-priority pi0.5 mismatch joints.",
    )
    parser.add_argument(
        "--borderline-joints",
        action="store_true",
        help="Also repair the borderline right shoulder-lift and elbow-flex joints.",
    )
    parser.add_argument(
        "--all-repairable",
        action="store_true",
        help="Repair every non-gripper pi0.5 arm joint. Use only if each joint can be safely swept.",
    )
    parser.add_argument(
        "--restore-from-backup",
        type=Path,
        help="Restore selected joint calibration records from a backup JSON and write them to the motors.",
    )
    parser.add_argument(
        "--allow-narrower",
        action="store_true",
        help="Allow saving a repair candidate whose raw span is narrower than the previous calibration.",
    )
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument(
        "--confirm-writes",
        action="store_true",
        help="Required. Acknowledge that this writes motor calibration settings.",
    )
    parser.add_argument(
        "--borderline-raw-ticks",
        type=int,
        default=50,
        help="Raw-span deficit threshold used for before/after range reporting.",
    )
    args = parser.parse_args()

    if not any((args.joint, args.priority_joints, args.borderline_joints, args.all_repairable)):
        parser.error("select at least one joint with --joint, --priority-joints, --borderline-joints, or --all-repairable")
    return args


def ordered_unique(values: list[str] | tuple[str, ...]) -> list[str]:
    seen: set[str] = set()
    result: list[str] = []
    for value in values:
        if value not in seen:
            result.append(value)
            seen.add(value)
    return result


def selected_joints(args: argparse.Namespace) -> list[str]:
    joints: list[str] = []
    if args.all_repairable:
        joints.extend(REPAIRABLE_JOINTS)
    if args.priority_joints:
        joints.extend(PRIORITY_JOINTS)
    if args.borderline_joints:
        joints.extend(BORDERLINE_JOINTS)
    if args.joint:
        joints.extend(args.joint)
    return ordered_unique(joints)


def print_safety_notice(robot_id: str, joints: list[str]) -> None:
    print("Targeted XLeRobot pi0.5 calibration range repair.")
    print("This writes calibration only for explicitly selected joints.")
    print("This helper avoids XLerobot.connect(), cameras, configure(), teleop, pi0.5 inference, and actions.")
    print(f"Calibration id: {robot_id}")
    print("Selected joints:")
    for joint in joints:
        print(f"  {joint}")
    print("\nBefore continuing, verify all of the following:")
    print("  1. Wheels are lifted or mechanically blocked.")
    print("  2. Arms are supported, clear of the body, table, cables, and pinch hazards.")
    print("  3. 12V cutoff is within reach.")
    print("  4. You can identify each selected joint and move only that joint by hand.")
    print("  5. You will sweep only the safe usable range and will not force hard stops.")


def require_confirm_writes(confirm_writes: bool) -> None:
    if not confirm_writes:
        print("\nRefusing to start because --confirm-writes was not provided.")
        print("Re-run with --confirm-writes only after the physical safety setup is reviewed.")
        raise SystemExit(2)


def require_confirmation_phrase() -> None:
    answer = input(f"\nType {CONFIRM_PHRASE!r} to open required motor buses and repair calibration: ")
    if answer.strip() != CONFIRM_PHRASE:
        print("Confirmation did not match. Exiting before opening serial ports.")
        raise SystemExit(2)


def bus_label_for_joint(joint: str) -> str:
    if joint.startswith("left_arm_"):
        return "robot_left_head"
    if joint.startswith("right_arm_"):
        return "robot_right_base"
    raise KeyError(joint)


def required_bus_labels(joints: list[str]) -> list[str]:
    return ordered_unique([bus_label_for_joint(joint) for joint in joints])


def require_serial_paths(bus_labels: list[str]) -> None:
    port_by_label = {
        "robot_left_head": PORT_LEFT_HEAD,
        "robot_right_base": PORT_RIGHT_BASE,
    }
    missing = [(label, port_by_label[label]) for label in bus_labels if not Path(port_by_label[label]).exists()]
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
    if not bus.is_connected:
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


def bus_for_label(robot: Any, label: str) -> Any:
    if label == "robot_left_head":
        return robot.bus_left_head
    if label == "robot_right_base":
        return robot.bus_right_base
    raise KeyError(label)


def verify_required_buses(robot: Any, labels: list[str], baudrate: int, retries: int) -> None:
    for label in labels:
        if label == "robot_left_head":
            verify_bus(label, robot.bus_left_head, EXPECTED_LEFT_HEAD_IDS, baudrate, retries)
        elif label == "robot_right_base":
            verify_bus(label, robot.bus_right_base, EXPECTED_RIGHT_BASE_IDS, baudrate, retries)
        else:
            raise KeyError(label)


def backup_existing_calibration(calibration_fpath: Path) -> Path:
    timestamp = datetime.now().strftime("%Y%m%d-%H%M%S")
    backup_fpath = calibration_fpath.with_name(f"{calibration_fpath.name}.{timestamp}.bak")
    shutil.copy2(calibration_fpath, backup_fpath)
    print(f"Backed up existing calibration to {backup_fpath}")
    return backup_fpath


def load_calibration_json(calibration_fpath: Path) -> dict[str, MotorCalibration]:
    data = json.loads(calibration_fpath.read_text())
    calibration: dict[str, MotorCalibration] = {}
    for name, item in data.items():
        calibration[name] = MotorCalibration(
            id=int(item["id"]),
            drive_mode=int(item.get("drive_mode", 0)),
            homing_offset=int(item["homing_offset"]),
            range_min=int(item["range_min"]),
            range_max=int(item["range_max"]),
        )
    return calibration


def require_existing_calibration(robot: Any) -> None:
    if not robot.calibration_fpath.is_file():
        raise SystemExit(f"Existing calibration file not found: {robot.calibration_fpath}")

    expected_names = set(robot.bus_left_head.motors) | set(robot.bus_right_base.motors)
    missing = [name for name in expected_names if name not in robot.calibration]
    if missing:
        raise SystemExit("Existing calibration is missing entries: " + ", ".join(sorted(missing)))


def set_half_turn_homing_clamped(bus: Any, motor_name: str) -> int:
    """Set homing while handling the Feetech signed-offset edge case."""
    bus.reset_calibration([motor_name])
    actual_positions = bus.sync_read("Present_Position", [motor_name], normalize=False, num_retry=2)
    homing_offsets = bus._get_half_turn_homings(actual_positions)
    offset = int(homing_offsets[motor_name])

    model = bus._get_motor_model(motor_name)
    max_offset = int((bus.model_resolution_table[model] - 1) / 2)
    clamped_offset = max(-max_offset, min(max_offset, offset))
    if clamped_offset != offset:
        print(f"  clamped homing offset from {offset} to {clamped_offset}")

    bus.write("Homing_Offset", motor_name, clamped_offset)
    return clamped_offset


def print_joint_report(robot: Any, joint: str, borderline_raw_ticks: int, label: str) -> None:
    print(f"\n{label} pi0.5 range report for {joint}:")
    print_report([build_report(robot, joint, borderline_raw_ticks)])


def candidate_report(robot: Any, joint: str, calibration: MotorCalibration, borderline_raw_ticks: int):
    previous = robot.calibration[joint]
    robot.calibration[joint] = calibration
    try:
        return build_report(robot, joint, borderline_raw_ticks)
    finally:
        robot.calibration[joint] = previous


def candidate_rejection_reason(before_report: Any, after_report: Any, allow_narrower: bool) -> str | None:
    if allow_narrower:
        return None
    if after_report.raw_span < before_report.raw_span:
        return f"candidate span {after_report.raw_span} is narrower than previous span {before_report.raw_span}"
    if STATUS_RANK[after_report.status] > STATUS_RANK[before_report.status]:
        return f"candidate status {after_report.status} is worse than previous status {before_report.status}"
    return None


def repair_joint(robot: Any, joint: str, borderline_raw_ticks: int, allow_narrower: bool) -> None:
    label = bus_label_for_joint(joint)
    bus = bus_for_label(robot, label)
    previous_calibration = robot.calibration[joint]

    print(f"\nRepairing {joint} on {label}")
    print(
        f"  previous: homing_offset={previous_calibration.homing_offset}, "
        f"range_min={previous_calibration.range_min}, range_max={previous_calibration.range_max}"
    )
    before_report = build_report(robot, joint, borderline_raw_ticks)
    print(f"\nBefore pi0.5 range report for {joint}:")
    print_report([before_report])

    calibration_may_have_changed = False
    try:
        bus.disable_torque(joint, num_retry=2)
        bus.write("Operating_Mode", joint, OperatingMode.POSITION.value)
        input(f"Move only {joint} to the middle of its safe usable range, then press ENTER....")

        calibration_may_have_changed = True
        homing_offset = set_half_turn_homing_clamped(bus, joint)
        print(
            f"Sweep only {joint} through its full safe usable range. "
            "Do not force hard stops. Press ENTER to stop recording..."
        )
        range_mins, range_maxes = bus.record_ranges_of_motion([joint])

        motor = bus.motors[joint]
        calibration = MotorCalibration(
            id=motor.id,
            drive_mode=0,
            homing_offset=homing_offset,
            range_min=int(range_mins[joint]),
            range_max=int(range_maxes[joint]),
        )

        after_report = candidate_report(robot, joint, calibration, borderline_raw_ticks)
        print(f"\nCandidate pi0.5 range report for {joint}:")
        print_report([after_report])
        rejection_reason = candidate_rejection_reason(before_report, after_report, allow_narrower)
        if rejection_reason is not None:
            raise RuntimeError(f"Rejecting calibration repair: {rejection_reason}")

        bus.write_calibration({joint: calibration}, cache=False)
        robot.calibration[joint] = calibration
        robot._save_calibration()
        print(
            f"  updated: homing_offset={calibration.homing_offset}, "
            f"range_min={calibration.range_min}, range_max={calibration.range_max}"
        )
        print(f"  saved {joint} to {robot.calibration_fpath}")
        print_joint_report(robot, joint, borderline_raw_ticks, "After")
    except Exception:
        if calibration_may_have_changed:
            print(f"  repair failed; restoring previous {joint} calibration")
            try:
                bus.write_calibration({joint: previous_calibration}, cache=False)
                robot.calibration[joint] = previous_calibration
                robot._save_calibration()
                print(f"  restored previous {joint} calibration")
            except Exception as restore_exc:
                print(
                    f"  warning: failed to restore previous {joint} calibration: "
                    f"{restore_exc.__class__.__name__}: {restore_exc}"
                )
        raise


def restore_joint_from_backup(
    robot: Any,
    joint: str,
    backup_calibration: dict[str, MotorCalibration],
    borderline_raw_ticks: int,
) -> None:
    if joint not in backup_calibration:
        raise RuntimeError(f"Backup calibration does not contain {joint!r}")

    label = bus_label_for_joint(joint)
    bus = bus_for_label(robot, label)
    previous_calibration = robot.calibration[joint]
    restored_calibration = backup_calibration[joint]

    print(f"\nRestoring {joint} on {label}")
    print_joint_report(robot, joint, borderline_raw_ticks, "Current")
    print(f"  backup: homing_offset={restored_calibration.homing_offset}, "
          f"range_min={restored_calibration.range_min}, range_max={restored_calibration.range_max}")
    print("\nBackup pi0.5 range report for " + joint + ":")
    print_report([candidate_report(robot, joint, restored_calibration, borderline_raw_ticks)])

    calibration_may_have_changed = False
    try:
        bus.disable_torque(joint, num_retry=2)
        calibration_may_have_changed = True
        bus.write_calibration({joint: restored_calibration}, cache=False)
        robot.calibration[joint] = restored_calibration
        robot._save_calibration()
        print(f"  restored {joint} from backup and saved {robot.calibration_fpath}")
        print_joint_report(robot, joint, borderline_raw_ticks, "Restored")
    except Exception:
        if calibration_may_have_changed:
            print(f"  restore failed; attempting to put current pre-restore calibration back for {joint}")
            try:
                bus.write_calibration({joint: previous_calibration}, cache=False)
                robot.calibration[joint] = previous_calibration
                robot._save_calibration()
                print(f"  restored current pre-restore {joint} calibration")
            except Exception as restore_exc:
                print(
                    f"  warning: failed to restore current pre-restore {joint} calibration: "
                    f"{restore_exc.__class__.__name__}: {restore_exc}"
                )
        raise


def disconnect_required_buses(robot: Any, joints: list[str]) -> None:
    print("\nDisconnecting repair buses.")
    joints_by_label: dict[str, list[str]] = {label: [] for label in required_bus_labels(joints)}
    for joint in joints:
        joints_by_label[bus_label_for_joint(joint)].append(joint)

    for label, bus_joints in joints_by_label.items():
        bus = bus_for_label(robot, label)
        if not bus.is_connected:
            continue
        for joint in bus_joints:
            try:
                bus.disable_torque(joint, num_retry=5)
                print(f"  {joint}: torque disabled")
            except Exception as exc:
                print(f"  {joint}: warning: torque-disable failed: {exc.__class__.__name__}: {exc}")
        try:
            bus.disconnect(disable_torque=False)
            print(f"  {label}: disconnected")
        except Exception as exc:
            print(f"  {label}: warning: disconnect failed: {exc.__class__.__name__}: {exc}")


def main() -> None:
    args = parse_args()
    joints = selected_joints(args)
    bus_labels = required_bus_labels(joints)

    print_safety_notice(args.robot_id, joints)
    if args.restore_from_backup is not None:
        print(f"Restore mode: selected joints will be restored from {args.restore_from_backup}")
        print("Restore mode does not ask you to move joints, but it still writes motor calibration registers.")
    require_confirm_writes(args.confirm_writes)
    require_serial_paths(bus_labels)
    require_confirmation_phrase()

    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    robot = XLerobot(XLerobotConfig(id=args.robot_id, use_degrees=True, cameras={}))
    require_existing_calibration(robot)
    backup_existing_calibration(robot.calibration_fpath)

    try:
        verify_required_buses(robot, bus_labels, args.baudrate, args.retries)
        if args.restore_from_backup is not None:
            if not args.restore_from_backup.is_file():
                raise RuntimeError(f"Backup file not found: {args.restore_from_backup}")
            backup_calibration = load_calibration_json(args.restore_from_backup)
            for joint in joints:
                restore_joint_from_backup(robot, joint, backup_calibration, args.borderline_raw_ticks)
        else:
            for joint in joints:
                repair_joint(robot, joint, args.borderline_raw_ticks, args.allow_narrower)
        print(f"\nUpdated calibration saved to {robot.calibration_fpath}")
    finally:
        disconnect_required_buses(robot, joints)


if __name__ == "__main__":
    main()
