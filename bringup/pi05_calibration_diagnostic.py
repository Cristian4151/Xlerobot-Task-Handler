#!/usr/bin/env python3
"""Read-only pi0.5 calibration range diagnostic for XLeRobot.

By default this script only loads the cached LeRobot calibration JSON and
compares its normalized degree ranges with the pi0.5 observed state/action
ranges. It does not open motor buses, write calibration, enable torque, open
cameras, run configure(), or send actions.

Use --read-robot-state only after the normal powered read-only safety review.
That mode opens the two Feetech buses for ID verification and Present_Position
reads only; it still does not send torque, calibration, configure, or action
writes.
"""

from __future__ import annotations

import argparse
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


REPO_ROOT = Path(__file__).resolve().parents[1]
EXAMPLES_DIR = REPO_ROOT / "software" / "examples"
if str(EXAMPLES_DIR) not in sys.path:
    sys.path.insert(0, str(EXAMPLES_DIR))

from pi05_xlerobot_common import (  # noqa: E402
    JOINT_ORDER,
    OBSERVED_ACTION_LIMITS,
    OBSERVED_STATE_LIMITS,
    connect_robot_buses,
    disconnect_robot_buses,
    read_robot_state,
    state_out_of_range,
)


PI05_FULL_START_POS = {
    "left_arm_shoulder_pan": 0.0,
    "left_arm_shoulder_lift": -90.0,
    "left_arm_elbow_flex": 45.0,
    "left_arm_wrist_flex": 85.0,
    "left_arm_wrist_roll": -90.0,
    "left_arm_gripper": 50.0,
    "right_arm_shoulder_pan": 0.0,
    "right_arm_shoulder_lift": -90.0,
    "right_arm_elbow_flex": 45.0,
    "right_arm_wrist_flex": 85.0,
    "right_arm_wrist_roll": -90.0,
    "right_arm_gripper": 50.0,
}


@dataclass(frozen=True)
class RangeReport:
    joint: str
    raw_min: int
    raw_max: int
    raw_span: int
    local_lo: float
    local_hi: float
    state_lo: float
    state_hi: float
    action_lo: float
    action_hi: float
    needed_raw_span: int | None
    deficit_raw_span: int
    status: str


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--robot-id", default="xlerobot", help="Calibration file id. Defaults to %(default)r.")
    parser.add_argument(
        "--borderline-raw-ticks",
        type=int,
        default=50,
        help="Raw-span deficit at or below this value is reported as BORDERLINE instead of REPAIR.",
    )
    parser.add_argument(
        "--fail-on-mismatch",
        action="store_true",
        help="Exit non-zero if any joint is REPAIR or BORDERLINE.",
    )
    parser.add_argument(
        "--read-robot-state",
        action="store_true",
        help="Open motor buses for powered read-only 12D state reads. No torque/action/calibration writes.",
    )
    parser.add_argument(
        "--state-sanity-margin",
        type=float,
        default=20.0,
        help="Margin used when reporting live-state pi0.5 observed-range warnings.",
    )
    parser.add_argument(
        "--compare-start-pose",
        action="store_true",
        help="With --read-robot-state, compare live state to the pi0.5 recording FULL_START_POS.",
    )
    parser.add_argument(
        "--start-pose-tolerance-deg",
        type=float,
        default=10.0,
        help="Allowed non-gripper difference for --compare-start-pose.",
    )
    parser.add_argument(
        "--start-pose-tolerance-gripper",
        type=float,
        default=10.0,
        help="Allowed gripper difference for --compare-start-pose.",
    )
    return parser.parse_args()


def make_robot(robot_id: str) -> Any:
    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    return XLerobot(XLerobotConfig(id=robot_id, use_degrees=True, cameras={}))


def calibration_path_text(robot: Any) -> str:
    return str(robot.calibration_fpath)


def require_existing_calibration(robot: Any) -> None:
    if not robot.calibration_fpath.is_file():
        raise SystemExit(f"Existing calibration file not found: {robot.calibration_fpath}")

    missing = [joint for joint in JOINT_ORDER if joint not in robot.calibration]
    if missing:
        raise SystemExit("Calibration is missing pi0.5 arm entries: " + ", ".join(missing))


def bus_for_joint(robot: Any, joint: str) -> Any:
    if joint in robot.bus_left_head.motors:
        return robot.bus_left_head
    if joint in robot.bus_right_base.motors:
        return robot.bus_right_base
    raise KeyError(joint)


def local_normalized_range(robot: Any, joint: str) -> tuple[float, float, int | None]:
    bus = bus_for_joint(robot, joint)
    motor = bus.motors[joint]
    calibration = robot.calibration[joint]
    raw_span = int(calibration.range_max - calibration.range_min)

    if motor.norm_mode.name == "DEGREES":
        model = motor.model
        max_res = bus.model_resolution_table[model] - 1
        mid = (calibration.range_min + calibration.range_max) / 2
        lo = (calibration.range_min - mid) * 360 / max_res
        hi = (calibration.range_max - mid) * 360 / max_res
        return float(min(lo, hi)), float(max(lo, hi)), int(max_res)

    if motor.norm_mode.name == "RANGE_0_100":
        return 0.0, 100.0, None

    if motor.norm_mode.name == "RANGE_M100_100":
        return -100.0, 100.0, None

    raise NotImplementedError(f"Unsupported norm mode {motor.norm_mode.name!r} for {joint}")


def overlap_width(a: tuple[float, float], b: tuple[float, float]) -> float:
    lo = max(a[0], b[0])
    hi = min(a[1], b[1])
    return max(0.0, hi - lo)


def build_report(robot: Any, joint: str, borderline_raw_ticks: int) -> RangeReport:
    calibration = robot.calibration[joint]
    raw_min = int(calibration.range_min)
    raw_max = int(calibration.range_max)
    raw_span = raw_max - raw_min
    local_lo, local_hi, max_res = local_normalized_range(robot, joint)
    state_lo, state_hi = OBSERVED_STATE_LIMITS[joint]
    action_lo, action_hi = OBSERVED_ACTION_LIMITS[joint]

    expected_lo = min(state_lo, action_lo)
    expected_hi = max(state_hi, action_hi)
    covers_expected = local_lo <= expected_lo and local_hi >= expected_hi

    needed_raw_span: int | None
    if max_res is None:
        needed_raw_span = None
        deficit = 0 if covers_expected else raw_span
    else:
        needed_abs_deg = max(abs(expected_lo), abs(expected_hi))
        needed_raw_span = int(np.ceil(2 * needed_abs_deg * max_res / 360))
        deficit = max(0, needed_raw_span - raw_span)

    if covers_expected:
        status = "OK"
    elif deficit <= borderline_raw_ticks:
        status = "BORDERLINE"
    else:
        status = "REPAIR"

    return RangeReport(
        joint=joint,
        raw_min=raw_min,
        raw_max=raw_max,
        raw_span=raw_span,
        local_lo=local_lo,
        local_hi=local_hi,
        state_lo=float(state_lo),
        state_hi=float(state_hi),
        action_lo=float(action_lo),
        action_hi=float(action_hi),
        needed_raw_span=needed_raw_span,
        deficit_raw_span=deficit,
        status=status,
    )


def print_report(reports: list[RangeReport]) -> None:
    header = (
        f"{'joint':25s} {'raw_min':>7s} {'raw_max':>7s} {'span':>5s} "
        f"{'local':>19s} {'pi05_state':>21s} {'pi05_action':>21s} "
        f"{'need':>5s} {'def':>5s} {'status':>10s}"
    )
    print(header)
    print("-" * len(header))
    for r in reports:
        need = "-" if r.needed_raw_span is None else str(r.needed_raw_span)
        print(
            f"{r.joint:25s} {r.raw_min:7d} {r.raw_max:7d} {r.raw_span:5d} "
            f"[{r.local_lo:7.3f},{r.local_hi:7.3f}] "
            f"[{r.state_lo:8.3f},{r.state_hi:8.3f}] "
            f"[{r.action_lo:8.3f},{r.action_hi:8.3f}] "
            f"{need:>5s} {r.deficit_raw_span:5d} {r.status:>10s}"
        )


def print_overlap_details(reports: list[RangeReport]) -> None:
    print("\nOverlap details:")
    for r in reports:
        local = (r.local_lo, r.local_hi)
        state = (r.state_lo, r.state_hi)
        action = (r.action_lo, r.action_hi)
        print(
            f"  {r.joint}: state_overlap={overlap_width(local, state):.3f}, "
            f"action_overlap={overlap_width(local, action):.3f}"
        )


def print_full_span_warnings(reports: list[RangeReport]) -> None:
    full_span_reports = [
        r for r in reports if not r.joint.endswith("gripper") and r.raw_min == 0 and r.raw_max >= 4095
    ]
    if not full_span_reports:
        return

    print("\nFull-span calibration notes:")
    for r in full_span_reports:
        print(
            f"  {r.joint}: raw range is 0-4095, so local 0 is raw midpoint 2047.5 and "
            "the calibration file no longer provides a mechanical end-stop clamp for this joint."
        )
    print("  This can be acceptable for genuinely continuous roll joints, but is suspicious for limited joints.")


def print_start_pose_comparison(state: np.ndarray, args: argparse.Namespace) -> None:
    print("\nComparison against pi0.5 recording FULL_START_POS:")
    print("  Only meaningful if the robot was manually placed in that visual start pose before this read.")
    print("  joint                         live   expected      delta  status")
    print("  -------------------------  -------  --------  ---------  ------")
    any_bad = False
    for idx, joint in enumerate(JOINT_ORDER):
        live = float(state[idx])
        expected = PI05_FULL_START_POS[joint]
        delta = live - expected
        tolerance = args.start_pose_tolerance_gripper if joint.endswith("gripper") else args.start_pose_tolerance_deg
        status = "OK" if abs(delta) <= tolerance else "CHECK"
        any_bad = any_bad or status == "CHECK"
        print(f"  {joint:25s} {live:8.3f} {expected:9.3f} {delta:10.3f}  {status}")
    if any_bad:
        print("  Start-pose mismatch suggests a calibration zero/sign/pose mismatch. Do not assume pi0.5 will adapt.")
    else:
        print("  Start-pose values are close to the recording convention within the configured tolerances.")


def print_live_state(robot: Any, args: argparse.Namespace) -> None:
    print("\nConnecting motor buses for powered read-only state check...")
    connect_robot_buses(robot, verify_ids=True)
    state = read_robot_state(robot)
    print("Live 12D state using XLerobotConfig(use_degrees=True):")
    for idx, joint in enumerate(JOINT_ORDER):
        print(f"  {joint}: {state[idx]:.3f}")

    warnings = state_out_of_range(state, margin=args.state_sanity_margin)
    if warnings:
        print("Live-state pi0.5 observed-range warnings:")
        for warning in warnings:
            print(f"  {warning}")
    else:
        print("Live state is within pi0.5 observed ranges plus margin.")

    if args.compare_start_pose:
        print_start_pose_comparison(state, args)


def main() -> None:
    args = parse_args()
    robot = make_robot(args.robot_id)
    require_existing_calibration(robot)

    print("XLeRobot pi0.5 calibration diagnostic")
    print(f"Calibration file: {calibration_path_text(robot)}")
    print("Default mode is calibration-file only: no motor buses, cameras, torque, or actions are touched.")
    print("Local ranges are the normalized values used by XLerobotConfig(use_degrees=True).\n")

    reports = [build_report(robot, joint, args.borderline_raw_ticks) for joint in JOINT_ORDER]
    print_report(reports)
    print_overlap_details(reports)
    print_full_span_warnings(reports)

    counts: dict[str, int] = {}
    for report in reports:
        counts[report.status] = counts.get(report.status, 0) + 1
    print("\nSummary: " + ", ".join(f"{status}={count}" for status, count in sorted(counts.items())))

    if args.read_robot_state:
        try:
            print_live_state(robot, args)
        finally:
            disconnect_robot_buses(robot, disable_torque=False)

    if args.fail_on_mismatch and any(r.status != "OK" for r in reports):
        raise SystemExit(1)


if __name__ == "__main__":
    main()
