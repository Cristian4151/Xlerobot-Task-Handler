#!/usr/bin/env python3
"""Guarded pi0.5 RunPod control loop for XLeRobot.

Motor writes require ``--enable-motor-writes``. Keep dry-run validation in
``10_pi05_remote_dry_run.py``.
"""

from __future__ import annotations

import argparse
import json
import shlex
import time
from pathlib import Path

import numpy as np

from pi05_xlerobot_common import (
    CAMERA_FOURCC,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    DEFAULT_TASK,
    EXPECTED_ACTION_SHAPE,
    JOINT_ORDER,
    LiveCameraReader,
    OBSERVED_ACTION_LIMITS,
    OBSERVED_STATE_LIMITS,
    PI05_TRAINING_START_POSE,
    PI05_TRAINING_START_POSE_BY_JOINT,
    Pi05FrameAdapter,
    clamp_action_target,
    connect_robot_buses,
    disconnect_robot_buses,
    effective_action_limits,
    make_observation,
    make_policy_client,
    make_robot,
    physical_action_limits,
    prime_and_enable_arm_torque,
    read_robot_state,
    state_out_of_range,
    stop_and_disable,
    validate_actions,
    verify_arm_position_modes,
    write_arm_goal_positions,
)


BUILTIN_START_POSE_SOURCE = "built-in pi0.5 FULL_START_POS"

PI05_START_POSE_BY_JOINT = {
    **PI05_TRAINING_START_POSE_BY_JOINT,
}
PI05_START_POSE = PI05_TRAINING_START_POSE.copy()
DEFAULT_START_POSE_FILE = (
    Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "xlerobot" / "pi05_start_pose.json"
)
GRIPPER_JOINTS = ("left_arm_gripper", "right_arm_gripper")
MANUAL_GRIPPER_TOLERANCE = 1.0
MANUAL_GRIPPER_TIMEOUT_S = 5.0


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="127.0.0.1", help="OpenPI policy server host or full ws(s):// URL")
    parser.add_argument("--port", type=int, default=8000, help="OpenPI policy server port; ignored when --host is a full ws(s):// URL")
    parser.add_argument("--api-key", default=None, help="Optional OpenPI policy server API key")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Language prompt sent to the policy")
    parser.add_argument("--infer-timeout-s", type=float, default=300.0, help="Timeout for one policy inference. 0 disables.")
    parser.add_argument("--connect-timeout-s", type=float, default=10.0, help="Websocket connect/metadata timeout. 0 disables.")
    parser.add_argument(
        "--websocket-ping-interval-s",
        type=float,
        default=0.0,
        help="Websocket keepalive ping interval. 0 disables pings for long blocking inference.",
    )
    parser.add_argument(
        "--websocket-ping-timeout-s",
        type=float,
        default=20.0,
        help="Websocket keepalive ping timeout. Ignored when ping interval is 0.",
    )
    parser.add_argument("--robot-id", default="xlerobot", help="Calibration id")
    parser.add_argument(
        "--queries",
        type=int,
        default=1,
        help="Maximum number of policy commands to execute. In interactive mode, 0 means prompt until stop.",
    )
    parser.add_argument(
        "--actions-per-query",
        type=int,
        default=5,
        help=f"Number of actions to execute from each {EXPECTED_ACTION_SHAPE} policy response",
    )
    parser.add_argument("--control-hz", type=float, default=60.0, help="Action execution rate")
    parser.add_argument(
        "--max-joint-delta-deg",
        type=float,
        default=1.5,
        help="Max per-step change for non-gripper joints after clamping",
    )
    parser.add_argument(
        "--max-gripper-delta",
        type=float,
        default=2.0,
        help="Max per-step change for grippers after clamping",
    )
    parser.add_argument(
        "--no-dataset-action-limits",
        action="store_true",
        help="Use only calibration-derived physical limits, not observed dataset action limits",
    )
    parser.add_argument(
        "--state-sanity-margin",
        type=float,
        default=20.0,
        help="Abort if state is outside dataset observed ranges by more than this margin",
    )
    parser.add_argument(
        "--allow-state-out-of-range",
        action="store_true",
        help="Warn instead of aborting on state sanity range failures",
    )
    parser.add_argument("--camera-width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument("--camera-fourcc", default=CAMERA_FOURCC)
    parser.add_argument("--camera-warmup-frames", type=int, default=5)
    parser.add_argument(
        "--stop-file",
        type=Path,
        default=Path("/tmp/xlerobot_pi05_stop"),
        help="If this file exists during the run, stop immediately",
    )
    parser.add_argument(
        "--deadman-file",
        type=Path,
        help="Optional file that must exist before every query/action step",
    )
    parser.add_argument(
        "--enable-motor-writes",
        action="store_true",
        help="Required. Allows this script to enable torque and write arm Goal_Position values",
    )
    parser.add_argument(
        "--print-every-action",
        action="store_true",
        help="Print every raw/safe action pair. Default prints one line per policy query",
    )
    parser.add_argument(
        "--non-interactive",
        action="store_true",
        help="Run configured queries immediately after arming instead of prompting for operator commands",
    )
    parser.add_argument(
        "--move-to-start-pose",
        action="store_true",
        help="After enabling torque, move arms to the captured operator-approved start pose before policy commands",
    )
    parser.add_argument(
        "--start-pose-file",
        type=Path,
        default=DEFAULT_START_POSE_FILE,
        help="JSON file storing the operator-approved start pose captured with the capture-start command",
    )
    parser.add_argument(
        "--allow-builtin-start-pose",
        action="store_true",
        help="Allow the old hard-coded pi0.5 FULL_START_POS if --start-pose-file does not exist",
    )
    parser.add_argument(
        "--policy-frame-adapter",
        choices=("start-offset", "identity"),
        default="start-offset",
        help="Coordinate adapter between robot-local calibration and pi0.5 training frame",
    )
    parser.add_argument(
        "--adapt-gripper-frame",
        action="store_true",
        help="Also offset gripper coordinates. Default leaves grippers in robot-local 0..100 frame.",
    )
    parser.add_argument(
        "--policy-flip-joint",
        action="append",
        choices=JOINT_ORDER,
        default=[],
        help="Reverse one joint's PI05 delta mapping while preserving the captured start pose. Repeatable.",
    )
    parser.add_argument(
        "--start-pose-max-joint-vel-deg-s",
        type=float,
        default=15.0,
        help="Max non-gripper joint speed while moving to the pi0.5 start pose",
    )
    parser.add_argument(
        "--start-pose-max-gripper-vel-s",
        type=float,
        default=20.0,
        help="Max gripper units per second while moving to the pi0.5 start pose",
    )
    parser.add_argument(
        "--start-pose-max-joint-lead-deg",
        type=float,
        default=5.0,
        help="Max non-gripper command lead over measured position during the start-pose move",
    )
    parser.add_argument(
        "--start-pose-max-gripper-lead",
        type=float,
        default=10.0,
        help="Max gripper command lead over measured position during the start-pose move",
    )
    parser.add_argument(
        "--start-pose-tolerance-deg",
        type=float,
        default=5.0,
        help="Non-gripper tolerance for considering the pi0.5 start pose reached",
    )
    parser.add_argument(
        "--start-pose-tolerance-gripper",
        type=float,
        default=3.0,
        help="Gripper tolerance for considering the pi0.5 start pose reached",
    )
    parser.add_argument(
        "--start-pose-timeout-s",
        type=float,
        default=30.0,
        help="Abort if moving to the pi0.5 start pose takes longer than this",
    )
    return parser.parse_args()


def print_safety_notice(args: argparse.Namespace) -> None:
    print("XLeRobot guarded pi0.5 control runner.")
    print("This script will only command the 12 arm joints; base and head are not policy-controlled.")
    print("Before continuing, verify:")
    print("  1. 12V cutoff or independent emergency stop is tested and within reach.")
    print("  2. Wheels are lifted or blocked; base should not move.")
    print("  3. Arms are clear of people, cables, table edges, and pinch hazards.")
    print("  4. All three camera roles are visually verified and not swapped.")
    print("  5. Dummy dry-run and real-observation/no-write dry-run have already passed.")
    print("  6. The RunPod policy server is the intended XLeRobot checkpoint.")
    print(f"Run shape: queries={args.queries}, actions_per_query={args.actions_per_query}, control_hz={args.control_hz}")
    print(f"Delta limits: joints={args.max_joint_delta_deg}, grippers={args.max_gripper_delta}")
    print(
        "Start pose: "
        f"move_to_start={args.move_to_start_pose}, "
        f"file={args.start_pose_file}, "
        f"joint_vel={args.start_pose_max_joint_vel_deg_s}, "
        f"gripper_vel={args.start_pose_max_gripper_vel_s}, "
        f"joint_lead={args.start_pose_max_joint_lead_deg}, "
        f"gripper_lead={args.start_pose_max_gripper_lead}"
    )
    flipped = ",".join(args.policy_flip_joint) if args.policy_flip_joint else "none"
    print(
        f"Policy frame adapter: {args.policy_frame_adapter}, "
        f"adapt_grippers={args.adapt_gripper_frame}, flipped_joints={flipped}"
    )
    print(f"Stop file: {args.stop_file}")
    if args.deadman_file is not None:
        print(f"Deadman file required: {args.deadman_file}")


def require_motor_enable(args: argparse.Namespace) -> None:
    if not args.enable_motor_writes:
        print("Refusing to start because --enable-motor-writes was not provided.")
        raise SystemExit(2)
    print("--enable-motor-writes provided; opening hardware for preflight and allowing later arm torque.")


def check_runtime_abort(args: argparse.Namespace) -> None:
    if args.stop_file is not None and args.stop_file.exists():
        raise RuntimeError(f"Stop file exists: {args.stop_file}")
    if args.deadman_file is not None and not args.deadman_file.exists():
        raise RuntimeError(f"Deadman file is missing: {args.deadman_file}")


def enforce_state_sanity(state: np.ndarray, args: argparse.Namespace) -> None:
    warnings = state_out_of_range(state, margin=args.state_sanity_margin)
    if not warnings:
        return
    for warning in warnings:
        print(f"state_warning: {warning}")
    if not args.allow_state_out_of_range:
        raise RuntimeError(
            "State sanity check failed. Re-check state units/order before motor-enabled policy control. "
            "In interactive mode, use 'start' to move to the captured PI05 start pose before 'once'."
        )


def warn_state_sanity_without_blocking(state: np.ndarray, args: argparse.Namespace) -> None:
    warnings = state_out_of_range(state, margin=args.state_sanity_margin)
    if not warnings:
        return
    print(
        "Initial PI05 policy-frame state is outside observed ranges. "
        "Interactive torque enable is still allowed because it only primes current positions; "
        "policy execution remains gated. Use 'start' before 'once'."
    )
    for warning in warnings:
        print(f"state_warning: {warning}")


def print_state_warnings(state: np.ndarray, args: argparse.Namespace) -> None:
    warnings = state_out_of_range(state, margin=args.state_sanity_margin)
    for warning in warnings:
        print(f"state_warning: {warning}")


def sleep_until(next_tick: float) -> float:
    now = time.perf_counter()
    if now < next_tick:
        time.sleep(next_tick - now)
    return next_tick


def print_preflight_help() -> None:
    print("Preflight commands before arm torque is enabled:")
    print("  status | s          print current 12D arm state")
    print("  ranges              print local calibration vs pi0.5 observed ranges")
    print("  dry                 request one live policy response without moving")
    print("  task TEXT           set the language prompt for future policy requests")
    print("  show                show the current language prompt")
    print("  capture-start       save current arm state as the operator-approved start pose")
    print("  compare-start       print current state vs saved start pose")
    print("  enable              run final state gate, prime goals, and enable arm torque")
    print("  start               enable torque and move arms to saved start pose")
    print("  help | h | ?        show this help")
    print("  stop | quit | q     exit without enabling torque")


def print_operator_help() -> None:
    print("Armed operator commands:")
    print("  dry                 request one live policy response without moving")
    print("  once | o            request one policy response and execute the configured action prefix")
    print("                      gated by PI05 state sanity; run 'start' first if state warnings appear")
    print("  steps N | repeat N run N bounded guarded once-steps without prompting between steps")
    print("  run | auto          run all remaining configured commands without more prompts")
    print("  start | start-pose  move arms to saved start pose")
    print("  open-grippers       command both grippers to their effective high limit")
    print("  close-grippers      command both grippers to their effective low limit")
    print("  grippers N          command both grippers to target N, clamped to effective limits")
    print("  left-gripper N      command only the left gripper to target N")
    print("  right-gripper N     command only the right gripper to target N")
    print("  status | s          print current 12D arm state")
    print("  ranges              print local calibration vs pi0.5 observed ranges")
    print("  limits              print effective action limits only")
    print("  capture-start       save current arm state as the operator-approved start pose")
    print("  compare-start       print current state vs saved start pose")
    print("  task TEXT           set the language prompt for future policy requests")
    print("  show                show the current language prompt")
    print("  actions N           set actions-per-query for future commands")
    print("  delta N             set non-gripper max per-step delta")
    print("  gripper-delta N     set gripper max per-step delta")
    print("  help | h | ?        show this help")
    print("  stop | quit | q     stop and disable torque")


def print_status(robot, args: argparse.Namespace, frame_adapter: Pi05FrameAdapter) -> None:
    robot_state = read_robot_state(robot)
    policy_state = frame_adapter.robot_to_policy_state(robot_state)
    print("  robot-local state:")
    for idx, joint in enumerate(JOINT_ORDER):
        print(f"    {joint}: {robot_state[idx]:.3f}")
    if frame_adapter.enabled:
        print("  PI05 policy-frame state:")
        for idx, joint in enumerate(JOINT_ORDER):
            print(f"    {joint}: {policy_state[idx]:.3f}")
    print_state_warnings(policy_state, args)
    print(
        f"  actions_per_query={args.actions_per_query}, "
        f"max_joint_delta={args.max_joint_delta_deg}, max_gripper_delta={args.max_gripper_delta}"
    )


def print_limits(limits: dict[str, tuple[float, float]]) -> None:
    for joint in JOINT_ORDER:
        lo, hi = limits[joint]
        print(f"  {joint}: [{lo:.3f}, {hi:.3f}]")


def print_ranges(robot, limits: dict[str, tuple[float, float]], frame_adapter: Pi05FrameAdapter) -> None:
    physical = physical_action_limits(robot)
    print(
        "  joint                      robot_physical         pi05_state            pi05_action           "
        "pi05_action_as_robot  effective_robot"
    )
    print(
        "  -------------------------  ----------------------  --------------------  --------------------  "
        "--------------------  --------------------"
    )
    for joint in JOINT_ORDER:
        phys_lo, phys_hi = physical[joint]
        state_lo, state_hi = OBSERVED_STATE_LIMITS[joint]
        action_lo, action_hi = OBSERVED_ACTION_LIMITS[joint]
        action_robot_lo, action_robot_hi = frame_adapter.policy_limit_to_robot(joint, action_lo, action_hi)
        eff_lo, eff_hi = limits[joint]
        print(
            f"  {joint:25s} "
            f"[{phys_lo:8.3f},{phys_hi:8.3f}] "
            f"[{state_lo:8.3f},{state_hi:8.3f}] "
            f"[{action_lo:8.3f},{action_hi:8.3f}] "
            f"[{action_robot_lo:8.3f},{action_robot_hi:8.3f}] "
            f"[{eff_lo:8.3f},{eff_hi:8.3f}]"
        )


def start_pose_path(args: argparse.Namespace) -> Path:
    return args.start_pose_file.expanduser()


def vector_to_joint_dict(values: np.ndarray) -> dict[str, float]:
    values = np.asarray(values, dtype=np.float32)
    if values.shape != (len(JOINT_ORDER),):
        raise ValueError(f"Expected start pose shape ({len(JOINT_ORDER)},), got {values.shape}")
    return {joint: float(values[idx]) for idx, joint in enumerate(JOINT_ORDER)}


def load_start_pose(args: argparse.Namespace) -> tuple[np.ndarray, str]:
    path = start_pose_path(args)
    if path.is_file():
        data = json.loads(path.read_text())
        if isinstance(data, dict) and "pose" in data:
            pose_data = data["pose"]
        else:
            pose_data = data

        if isinstance(pose_data, dict):
            missing = [joint for joint in JOINT_ORDER if joint not in pose_data]
            if missing:
                raise ValueError("Start pose file is missing joints: " + ", ".join(missing))
            pose = np.array([float(pose_data[joint]) for joint in JOINT_ORDER], dtype=np.float32)
        else:
            pose = np.asarray(pose_data, dtype=np.float32)

        if pose.shape != (len(JOINT_ORDER),):
            raise ValueError(f"Expected start pose shape ({len(JOINT_ORDER)},), got {pose.shape}")
        if not np.all(np.isfinite(pose)):
            raise ValueError("Start pose file contains non-finite values")
        return pose, str(path)

    if args.allow_builtin_start_pose:
        return PI05_START_POSE.copy(), BUILTIN_START_POSE_SOURCE

    raise RuntimeError(
        f"Start pose file not found: {path}. Move the arms by hand to the desired physical start pose "
        "while torque is disabled, run 'capture-start' at the preflight prompt, then use 'start' or --move-to-start-pose. "
        "Pass --allow-builtin-start-pose only if you explicitly want the old hard-coded pose."
    )


def make_frame_adapter(args: argparse.Namespace) -> Pi05FrameAdapter:
    if args.policy_frame_adapter == "identity":
        return Pi05FrameAdapter.identity()

    if args.policy_frame_adapter != "start-offset":
        raise ValueError(f"Unsupported policy frame adapter: {args.policy_frame_adapter}")

    robot_start, source = load_start_pose(args)
    if source == BUILTIN_START_POSE_SOURCE:
        raise RuntimeError(
            "start-offset frame adapter requires a captured robot-local start pose file, not the built-in PI05 pose. "
            "Move the arms by hand to the dataset-like physical start pose, run 'capture-start', then retry."
        )
    print(f"Using policy frame adapter start pose: {source}")
    return Pi05FrameAdapter.from_start_pose(
        robot_start,
        include_grippers=args.adapt_gripper_frame,
        flipped_joints=set(args.policy_flip_joint),
    )


def print_frame_adapter(adapter: Pi05FrameAdapter) -> None:
    print(f"Policy frame adapter: {adapter.name}")
    if not adapter.enabled:
        print("  identity mapping: robot coordinates are sent directly to PI05")
        return
    print("  robot_to_policy = scale * robot + offset; policy_action_to_robot = (policy_action - offset) / scale")
    for line in adapter.describe_offsets():
        print(f"  {line}")


def save_start_pose(robot, args: argparse.Namespace) -> None:
    state = read_robot_state(robot)
    path = start_pose_path(args)
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "description": "Operator-approved physical start pose for guarded pi0.5 XLeRobot runs.",
        "created_unix_s": time.time(),
        "joint_order": list(JOINT_ORDER),
        "pose": vector_to_joint_dict(state),
    }
    path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    print(f"Saved start pose to {path}")
    print(f"  pose={np.round(state, 3).tolist()}")


def start_pose_target_with_limits(
    robot,
    limits: dict[str, tuple[float, float]],
    args: argparse.Namespace,
) -> tuple[np.ndarray, np.ndarray, str, str]:
    requested, source = load_start_pose(args)
    if source == BUILTIN_START_POSE_SOURCE:
        clamp_limits = limits
        limit_source = "policy effective limits"
    else:
        clamp_limits = physical_action_limits(robot)
        limit_source = "physical calibration limits"

    target = requested.copy()
    for idx, joint in enumerate(JOINT_ORDER):
        lo, hi = clamp_limits[joint]
        target[idx] = float(np.clip(target[idx], lo, hi))
    return target, requested, source, limit_source


def start_pose_tolerances(args: argparse.Namespace) -> np.ndarray:
    return np.array(
        [args.start_pose_tolerance_gripper if joint.endswith("gripper") else args.start_pose_tolerance_deg for joint in JOINT_ORDER],
        dtype=np.float32,
    )


def print_start_pose_status(
    robot,
    limits: dict[str, tuple[float, float]],
    args: argparse.Namespace,
    frame_adapter: Pi05FrameAdapter,
) -> None:
    state = read_robot_state(robot)
    policy_state = frame_adapter.robot_to_policy_state(state)
    target, requested, source, limit_source = start_pose_target_with_limits(robot, limits, args)
    tolerances = start_pose_tolerances(args)
    print(f"  start_pose_source: {source}")
    print(f"  start_pose_limits: {limit_source}")
    print("  joint                        current     saved_start    command_target  delta_to_target   tolerance")
    print("  -------------------------  ----------  ------------  --------------  ---------------  ----------")
    for idx, joint in enumerate(JOINT_ORDER):
        delta = float(target[idx] - state[idx])
        clamped_note = " clamped" if abs(float(target[idx]) - float(requested[idx])) > 1e-4 else ""
        print(
            f"  {joint:25s} {state[idx]:10.3f} {requested[idx]:12.3f} "
            f"{target[idx]:14.3f} {delta:15.3f} {tolerances[idx]:10.3f}{clamped_note}"
        )
    if frame_adapter.enabled:
        print(f"  PI05 policy-frame state at current pose: {np.round(policy_state, 3).tolist()}")
    print_state_warnings(policy_state, args)


def start_pose_reached(state: np.ndarray, target: np.ndarray, args: argparse.Namespace) -> bool:
    return bool(np.all(np.abs(target - state) <= start_pose_tolerances(args)))


def move_to_start_pose(
    *,
    robot,
    limits: dict[str, tuple[float, float]],
    args: argparse.Namespace,
    frame_adapter: Pi05FrameAdapter,
    dt: float,
) -> None:
    target, requested, source, limit_source = start_pose_target_with_limits(robot, limits, args)
    print(f"Using start pose source: {source}")
    print(f"Using start pose limits: {limit_source}")
    raw_clamps = []
    for idx, joint in enumerate(JOINT_ORDER):
        if abs(float(target[idx]) - float(requested[idx])) > 1e-4:
            raw_clamps.append(f"{joint}: {requested[idx]:.3f}->{target[idx]:.3f}")
    if raw_clamps:
        print("start_pose target clamps: " + "; ".join(raw_clamps))

    hard_limits = physical_action_limits(robot)
    joint_step = args.start_pose_max_joint_vel_deg_s * dt
    gripper_step = args.start_pose_max_gripper_vel_s * dt
    max_steps = np.array([gripper_step if joint.endswith("gripper") else joint_step for joint in JOINT_ORDER], dtype=np.float32)
    max_leads = np.array(
        [args.start_pose_max_gripper_lead if joint.endswith("gripper") else args.start_pose_max_joint_lead_deg for joint in JOINT_ORDER],
        dtype=np.float32,
    )
    hard_lows = np.array([hard_limits[joint][0] for joint in JOINT_ORDER], dtype=np.float32)
    hard_highs = np.array([hard_limits[joint][1] for joint in JOINT_ORDER], dtype=np.float32)

    print("Moving arms to pi0.5 recording start pose...")
    deadline = time.perf_counter() + args.start_pose_timeout_s
    next_tick = time.perf_counter()
    last_progress = 0.0
    command = read_robot_state(robot)

    while True:
        check_runtime_abort(args)
        current = read_robot_state(robot)
        error = target - current
        if start_pose_reached(current, target, args):
            break
        now = time.perf_counter()
        if now > deadline:
            print_start_pose_status(robot, limits, args, frame_adapter)
            raise RuntimeError("Timed out moving to pi0.5 start pose")

        command += np.clip(target - command, -max_steps, max_steps)
        command = np.clip(command, hard_lows, hard_highs)
        command = np.clip(command, current - max_leads, current + max_leads)
        write_arm_goal_positions(robot, command)

        if now - last_progress >= 0.5:
            joint_errors = [abs(float(error[idx])) for idx, joint in enumerate(JOINT_ORDER) if not joint.endswith("gripper")]
            gripper_errors = [abs(float(error[idx])) for idx, joint in enumerate(JOINT_ORDER) if joint.endswith("gripper")]
            joint_leads = [abs(float(command[idx] - current[idx])) for idx, joint in enumerate(JOINT_ORDER) if not joint.endswith("gripper")]
            gripper_leads = [abs(float(command[idx] - current[idx])) for idx, joint in enumerate(JOINT_ORDER) if joint.endswith("gripper")]
            print(
                f"  start_pose progress max_joint_error={max(joint_errors):.2f} "
                f"max_gripper_error={max(gripper_errors):.2f} "
                f"max_joint_lead={max(joint_leads):.2f} "
                f"max_gripper_lead={max(gripper_leads):.2f}"
            )
            last_progress = now

        next_tick += dt
        sleep_until(next_tick)

    final_state = read_robot_state(robot)
    print("Reached pi0.5 start pose within configured tolerance.")
    print(f"  final_state={np.round(final_state, 3).tolist()}")


def confirm_start_pose_before_policy(args: argparse.Namespace) -> None:
    if args.non_interactive:
        return
    answer = input("Verify the pi0.5 start pose. Type 'continue' to allow policy commands, or anything else to stop> ")
    if answer.strip().lower() not in {"continue", "c", "yes", "y"}:
        raise RuntimeError("Operator did not confirm pi0.5 start pose")


def set_positive_float(args: argparse.Namespace, attr: str, raw_value: str, label: str) -> None:
    value = float(raw_value)
    if value <= 0:
        raise ValueError(f"{label} must be > 0")
    setattr(args, attr, value)
    print(f"{label} set to {value}")


def set_actions_per_query(args: argparse.Namespace, raw_value: str) -> None:
    value = int(raw_value)
    if value < 1 or value > EXPECTED_ACTION_SHAPE[0]:
        raise ValueError(f"actions must be in [1, {EXPECTED_ACTION_SHAPE[0]}]")
    args.actions_per_query = value
    print(f"actions_per_query set to {value}")


def parse_manual_gripper_value(raw_value: str) -> float:
    value = float(raw_value)
    if not np.isfinite(value):
        raise ValueError("gripper target must be finite")
    return value


def gripper_limit_targets(limits: dict[str, tuple[float, float]], *, high: bool) -> dict[str, float]:
    limit_idx = 1 if high else 0
    return {joint: limits[joint][limit_idx] for joint in GRIPPER_JOINTS}


def write_gripper_goal_positions(robot, targets: dict[str, float]) -> None:
    left = {joint: float(value) for joint, value in targets.items() if joint.startswith("left_arm_")}
    right = {joint: float(value) for joint, value in targets.items() if joint.startswith("right_arm_")}
    if left:
        robot.bus_left_head.sync_write("Goal_Position", left, num_retry=2)
    if right:
        robot.bus_right_base.sync_write("Goal_Position", right, num_retry=2)


def execute_manual_gripper_move(
    *,
    robot,
    limits: dict[str, tuple[float, float]],
    args: argparse.Namespace,
    targets: dict[str, float],
    dt: float,
) -> None:
    target_by_joint: dict[str, float] = {}
    clamps: list[str] = []
    for joint, requested in targets.items():
        if joint not in GRIPPER_JOINTS:
            raise ValueError(f"manual gripper command does not support {joint!r}")
        if not np.isfinite(requested):
            raise ValueError(f"{joint} target must be finite")
        lo, hi = limits[joint]
        target = float(np.clip(float(requested), lo, hi))
        target_by_joint[joint] = target
        if abs(target - float(requested)) > 1e-4:
            clamps.append(f"{joint}: {requested:.3f}->{target:.3f}")

    if not target_by_joint:
        return

    print("manual_gripper targets: " + ", ".join(f"{joint}={target:.3f}" for joint, target in target_by_joint.items()))
    if clamps:
        print("manual_gripper clamps: " + "; ".join(clamps))

    initial_state = read_robot_state(robot)
    command = {joint: float(initial_state[JOINT_ORDER.index(joint)]) for joint in target_by_joint}
    deadline = time.perf_counter() + MANUAL_GRIPPER_TIMEOUT_S
    next_tick = time.perf_counter()
    last_progress = 0.0

    while True:
        check_runtime_abort(args)
        current = read_robot_state(robot)
        errors = {
            joint: abs(float(target) - float(current[JOINT_ORDER.index(joint)]))
            for joint, target in target_by_joint.items()
        }
        if all(error <= MANUAL_GRIPPER_TOLERANCE for error in errors.values()):
            print(
                "manual_gripper reached: "
                + ", ".join(
                    f"{joint}={current[JOINT_ORDER.index(joint)]:.3f}" for joint in target_by_joint
                )
            )
            return

        now = time.perf_counter()
        if now > deadline:
            print(
                "manual_gripper timeout: "
                + ", ".join(
                    f"{joint}_error={error:.3f}" for joint, error in errors.items()
                )
            )
            return

        goals: dict[str, float] = {}
        for joint, target in target_by_joint.items():
            lo, hi = limits[joint]
            command[joint] += float(np.clip(target - command[joint], -args.max_gripper_delta, args.max_gripper_delta))
            goals[joint] = float(np.clip(command[joint], lo, hi))
            command[joint] = goals[joint]
        write_gripper_goal_positions(robot, goals)

        if now - last_progress >= 0.5:
            print(
                "  manual_gripper progress "
                + ", ".join(f"{joint}_error={error:.2f}" for joint, error in errors.items())
            )
            last_progress = now

        next_tick += dt
        sleep_until(next_tick)


def execute_dry_query(
    *,
    args: argparse.Namespace,
    robot,
    camera_reader: LiveCameraReader,
    client,
    frame_adapter: Pi05FrameAdapter,
) -> None:
    check_runtime_abort(args)
    frames = camera_reader.read_rgb_frames()
    robot_state = read_robot_state(robot)
    policy_state = frame_adapter.robot_to_policy_state(robot_state)
    print_state_warnings(policy_state, args)
    observation = make_observation(frames, policy_state, args.task)

    start = time.perf_counter()
    response = client.infer(observation)
    infer_ms = (time.perf_counter() - start) * 1000.0
    actions = validate_actions(response["actions"])
    first_robot_target = frame_adapter.policy_to_robot_action(actions[0])
    print(
        f"dry infer_ms={infer_ms:.1f} actions_shape={actions.shape} "
        f"policy_first={np.round(actions[0], 3).tolist()} "
        f"robot_first={np.round(first_robot_target, 3).tolist()}"
    )


def prompt_preflight_command(
    *,
    robot,
    limits: dict[str, tuple[float, float]],
    args: argparse.Namespace,
    camera_reader: LiveCameraReader,
    client,
    frame_adapter: Pi05FrameAdapter,
) -> str:
    while True:
        check_runtime_abort(args)
        command = input("pi05[preflight] command (help/status/ranges/dry/enable/start/stop)> ").strip()
        if not command:
            print("Type 'status', 'ranges', 'dry', 'enable', 'start', 'stop', or 'help'.")
            continue

        try:
            parts = shlex.split(command)
        except ValueError as exc:
            print(f"Invalid command: {exc}")
            continue
        if not parts:
            continue

        verb = parts[0].lower()
        try:
            if verb in {"enable", "arm"}:
                return "enable"
            if verb in {"start", "start-pose", "enable-start", "home"}:
                return "enable_start"
            if verb in {"stop", "quit", "q", "exit"}:
                return "stop"
            if verb in {"help", "h", "?"}:
                print_preflight_help()
                continue
            if verb in {"status", "s"}:
                print_status(robot, args, frame_adapter)
                continue
            if verb in {"ranges", "range"}:
                print_ranges(robot, limits, frame_adapter)
                continue
            if verb in {"capture-start", "save-start"}:
                save_start_pose(robot, args)
                continue
            if verb in {"compare-start", "start-status"}:
                print_start_pose_status(robot, limits, args, frame_adapter)
                continue
            if verb == "dry":
                execute_dry_query(
                    args=args,
                    robot=robot,
                    camera_reader=camera_reader,
                    client=client,
                    frame_adapter=frame_adapter,
                )
                continue
            if verb in {"show", "prompt"} and len(parts) == 1:
                print(f"task: {args.task}")
                continue
            if verb == "task":
                if len(parts) < 2:
                    raise ValueError("usage: task TEXT")
                args.task = command.partition(" ")[2].strip()
                print(f"task set to: {args.task}")
                continue
        except (ValueError, RuntimeError) as exc:
            print(f"Command failed: {exc}")
            continue

        print(f"Unknown command {verb!r}. Type 'help'.")


def prompt_operator_command(
    *,
    robot,
    limits: dict[str, tuple[float, float]],
    args: argparse.Namespace,
    query_idx: int,
    frame_adapter: Pi05FrameAdapter,
    dt: float,
) -> str:
    while True:
        check_runtime_abort(args)
        total = "unlimited" if args.queries == 0 else str(args.queries)
        command = input(f"pi05[armed {query_idx}/{total}] command (help/dry/once/steps/grippers/run/start/status/stop)> ").strip()
        if not command:
            print(
                "Type 'once' to run one policy command, 'steps N' to run N bounded commands, "
                "'open-grippers', 'close-grippers', 'start', or 'help'."
            )
            continue

        try:
            parts = shlex.split(command)
        except ValueError as exc:
            print(f"Invalid command: {exc}")
            continue
        if not parts:
            continue

        verb = parts[0].lower()
        try:
            if verb in {"once", "o", "step"}:
                return "once"
            if verb == "dry":
                return "dry"
            if verb in {"steps", "repeat"}:
                if len(parts) != 2:
                    raise ValueError("usage: steps N")
                steps = int(parts[1])
                if steps < 1:
                    raise ValueError("steps must be >= 1")
                return f"steps:{steps}"
            if verb in {"run", "auto"}:
                if args.queries == 0:
                    print("Refusing unlimited auto-run. Use 'once' repeatedly, or restart with a finite --queries value.")
                    continue
                return "run"
            if verb in {"start", "start-pose", "home"}:
                return "start"
            if verb in {"open-grippers", "open-gripper"}:
                if len(parts) != 1:
                    raise ValueError("usage: open-grippers")
                execute_manual_gripper_move(
                    robot=robot,
                    limits=limits,
                    args=args,
                    targets=gripper_limit_targets(limits, high=True),
                    dt=dt,
                )
                continue
            if verb in {"close-grippers", "close-gripper"}:
                if len(parts) != 1:
                    raise ValueError("usage: close-grippers")
                execute_manual_gripper_move(
                    robot=robot,
                    limits=limits,
                    args=args,
                    targets=gripper_limit_targets(limits, high=False),
                    dt=dt,
                )
                continue
            if verb in {"grippers", "set-grippers"}:
                if len(parts) != 2:
                    raise ValueError("usage: grippers N")
                target = parse_manual_gripper_value(parts[1])
                execute_manual_gripper_move(
                    robot=robot,
                    limits=limits,
                    args=args,
                    targets={joint: target for joint in GRIPPER_JOINTS},
                    dt=dt,
                )
                continue
            if verb in {"left-gripper", "right-gripper"}:
                if len(parts) != 2:
                    raise ValueError(f"usage: {verb} N")
                joint = "left_arm_gripper" if verb == "left-gripper" else "right_arm_gripper"
                execute_manual_gripper_move(
                    robot=robot,
                    limits=limits,
                    args=args,
                    targets={joint: parse_manual_gripper_value(parts[1])},
                    dt=dt,
                )
                continue
            if verb in {"stop", "quit", "q", "exit"}:
                return "stop"
            if verb in {"help", "h", "?"}:
                print_operator_help()
                continue
            if verb in {"status", "s"}:
                print_status(robot, args, frame_adapter)
                continue
            if verb in {"ranges", "range"}:
                print_ranges(robot, limits, frame_adapter)
                continue
            if verb in {"capture-start", "save-start"}:
                save_start_pose(robot, args)
                continue
            if verb in {"compare-start", "start-status"}:
                print_start_pose_status(robot, limits, args, frame_adapter)
                continue
            if verb == "limits":
                print_limits(limits)
                continue
            if verb in {"show", "prompt"} and len(parts) == 1:
                print(f"task: {args.task}")
                continue
            if verb == "task":
                if len(parts) < 2:
                    raise ValueError("usage: task TEXT")
                args.task = command.partition(" ")[2].strip()
                print(f"task set to: {args.task}")
                continue
            if verb in {"actions", "horizon"}:
                if len(parts) != 2:
                    raise ValueError("usage: actions N")
                set_actions_per_query(args, parts[1])
                continue
            if verb in {"delta", "joint-delta"}:
                if len(parts) != 2:
                    raise ValueError("usage: delta N")
                set_positive_float(args, "max_joint_delta_deg", parts[1], "max_joint_delta_deg")
                continue
            if verb in {"gripper", "gripper-delta"}:
                if len(parts) != 2:
                    raise ValueError("usage: gripper-delta N")
                set_positive_float(args, "max_gripper_delta", parts[1], "max_gripper_delta")
                continue
        except (ValueError, RuntimeError) as exc:
            print(f"Command failed: {exc}")
            continue

        print(f"Unknown command {verb!r}. Type 'help'.")


def execute_policy_query(
    *,
    query_idx: int,
    args: argparse.Namespace,
    robot,
    camera_reader: LiveCameraReader,
    client,
    limits: dict[str, tuple[float, float]],
    frame_adapter: Pi05FrameAdapter,
    dt: float,
) -> None:
    check_runtime_abort(args)
    frames = camera_reader.read_rgb_frames()
    robot_state = read_robot_state(robot)
    policy_state = frame_adapter.robot_to_policy_state(robot_state)
    enforce_state_sanity(policy_state, args)
    observation = make_observation(frames, policy_state, args.task)

    start = time.perf_counter()
    response = client.infer(observation)
    infer_ms = (time.perf_counter() - start) * 1000.0
    actions = validate_actions(response["actions"])
    print(
        f"query={query_idx} infer_ms={infer_ms:.1f} actions_shape={actions.shape} "
        f"policy_first={np.round(actions[0], 3).tolist()} "
        f"robot_first={np.round(frame_adapter.policy_to_robot_action(actions[0]), 3).tolist()}"
    )

    next_tick = time.perf_counter()
    for action_idx, policy_target in enumerate(actions[: args.actions_per_query]):
        check_runtime_abort(args)
        current = read_robot_state(robot)
        current_policy = frame_adapter.robot_to_policy_state(current)
        robot_target = frame_adapter.policy_to_robot_action(policy_target)
        safe_target, notes = clamp_action_target(
            robot_target,
            current,
            limits,
            max_joint_delta=args.max_joint_delta_deg,
            max_gripper_delta=args.max_gripper_delta,
        )
        write_arm_goal_positions(robot, safe_target)

        if args.print_every_action or action_idx == 0:
            print(
                f"  action={action_idx} robot_current={np.round(current, 3).tolist()} "
                f"policy_current={np.round(current_policy, 3).tolist()} "
                f"robot_target={np.round(robot_target, 3).tolist()} "
                f"safe_robot={np.round(safe_target, 3).tolist()}"
            )
        if notes and (args.print_every_action or action_idx == 0):
            shown = notes[:6]
            suffix = f" (+{len(notes) - len(shown)} more)" if len(notes) > len(shown) else ""
            print("  clamp_notes: " + "; ".join(shown) + suffix)

        next_tick += dt
        sleep_until(next_tick)


def main() -> None:
    args = parse_args()
    if args.actions_per_query < 1 or args.actions_per_query > EXPECTED_ACTION_SHAPE[0]:
        raise SystemExit(f"--actions-per-query must be in [1, {EXPECTED_ACTION_SHAPE[0]}]")
    if args.queries < 0:
        raise SystemExit("--queries must be >= 0")
    if args.non_interactive and args.queries == 0:
        raise SystemExit("--queries=0 is only allowed in interactive mode")
    if args.control_hz <= 0:
        raise SystemExit("--control-hz must be > 0")
    if args.max_joint_delta_deg <= 0 or args.max_gripper_delta <= 0:
        raise SystemExit("delta limits must be > 0")
    if args.start_pose_max_joint_vel_deg_s <= 0 or args.start_pose_max_gripper_vel_s <= 0:
        raise SystemExit("start pose velocity limits must be > 0")
    if args.start_pose_max_joint_lead_deg <= 0 or args.start_pose_max_gripper_lead <= 0:
        raise SystemExit("start pose command lead limits must be > 0")
    if args.start_pose_tolerance_deg <= 0 or args.start_pose_tolerance_gripper <= 0:
        raise SystemExit("start pose tolerances must be > 0")
    if args.start_pose_timeout_s <= 0:
        raise SystemExit("--start-pose-timeout-s must be > 0")

    dt = 1.0 / args.control_hz

    print_safety_notice(args)
    frame_adapter = make_frame_adapter(args)
    print_frame_adapter(frame_adapter)
    require_motor_enable(args)
    check_runtime_abort(args)

    robot = None
    camera_reader = None
    motor_cleanup_required = False
    try:
        print("Connecting to policy server...")
        client = make_policy_client(
            host=args.host,
            port=args.port,
            api_key=args.api_key,
            infer_timeout_s=args.infer_timeout_s,
            connect_timeout_s=args.connect_timeout_s,
            websocket_ping_interval_s=args.websocket_ping_interval_s,
            websocket_ping_timeout_s=args.websocket_ping_timeout_s,
        )
        get_metadata = getattr(client, "get_server_metadata", None)
        if get_metadata is not None:
            print(f"server_metadata: {get_metadata()}")

        robot = make_robot(args.robot_id)
        print("Connecting and verifying motor buses...")
        connect_robot_buses(robot, verify_ids=True)
        verify_arm_position_modes(robot)

        limits = effective_action_limits(
            robot,
            use_dataset_limits=not args.no_dataset_action_limits,
            frame_adapter=frame_adapter,
        )
        print("Effective robot-frame action limits:")
        for joint in JOINT_ORDER:
            lo, hi = limits[joint]
            print(f"  {joint}: [{lo:.3f}, {hi:.3f}]")

        camera_reader = LiveCameraReader(
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            fourcc=args.camera_fourcc,
            warmup_frames=args.camera_warmup_frames,
            allow_missing=False,
        )
        print("Opening live cameras...")
        camera_reader.open()

        initial_state = read_robot_state(robot)
        initial_policy_state = frame_adapter.robot_to_policy_state(initial_state)
        print(f"Initial state: {np.round(initial_state, 3).tolist()}")
        if frame_adapter.enabled:
            print(f"Initial PI05 policy-frame state: {np.round(initial_policy_state, 3).tolist()}")
        print_state_warnings(initial_policy_state, args)

        move_to_start_after_enable = args.move_to_start_pose
        if args.non_interactive:
            if move_to_start_after_enable:
                _, source = load_start_pose(args)
                print(f"Validated start pose source before torque enable: {source}")
            if move_to_start_after_enable:
                print("Initial state warnings are allowed for the dedicated start-pose move; final start pose is still gated.")
                print_state_warnings(initial_policy_state, args)
            else:
                enforce_state_sanity(initial_policy_state, args)
            print("Priming arm Goal_Position to present pose and enabling arm torque...")
            motor_cleanup_required = True
            prime_and_enable_arm_torque(robot)
        else:
            print_preflight_help()
            command = prompt_preflight_command(
                robot=robot,
                limits=limits,
                args=args,
                camera_reader=camera_reader,
                client=client,
                frame_adapter=frame_adapter,
            )
            if command == "stop":
                print("Operator requested stop before torque enable.")
                return
            if command == "enable_start":
                move_to_start_after_enable = True
            if move_to_start_after_enable:
                _, source = load_start_pose(args)
                print(f"Validated start pose source before torque enable: {source}")

            state_before_enable = read_robot_state(robot)
            policy_state_before_enable = frame_adapter.robot_to_policy_state(state_before_enable)
            if move_to_start_after_enable:
                print("Initial state warnings are allowed for the dedicated start-pose move; final start pose is still gated.")
                print_state_warnings(policy_state_before_enable, args)
            else:
                warn_state_sanity_without_blocking(policy_state_before_enable, args)
            print("Priming arm Goal_Position to present pose and enabling arm torque...")
            motor_cleanup_required = True
            prime_and_enable_arm_torque(robot)

        if move_to_start_after_enable:
            move_to_start_pose(robot=robot, limits=limits, args=args, frame_adapter=frame_adapter, dt=dt)
            print_start_pose_status(robot, limits, args, frame_adapter)
            enforce_state_sanity(frame_adapter.robot_to_policy_state(read_robot_state(robot)), args)
            if args.move_to_start_pose:
                confirm_start_pose_before_policy(args)

        if not args.non_interactive:
            print_operator_help()

        query_idx = 0
        repeat_steps_remaining = 0
        while args.queries == 0 or query_idx < args.queries:
            if not args.non_interactive and repeat_steps_remaining == 0:
                command = prompt_operator_command(
                    robot=robot,
                    limits=limits,
                    args=args,
                    query_idx=query_idx,
                    frame_adapter=frame_adapter,
                    dt=dt,
                )
                if command == "stop":
                    print("Operator requested stop.")
                    break
                if command == "dry":
                    execute_dry_query(
                        args=args,
                        robot=robot,
                        camera_reader=camera_reader,
                        client=client,
                        frame_adapter=frame_adapter,
                    )
                    continue
                if command.startswith("steps:"):
                    repeat_steps_remaining = int(command.split(":", 1)[1])
                if command == "start":
                    move_to_start_pose(robot=robot, limits=limits, args=args, frame_adapter=frame_adapter, dt=dt)
                    print_start_pose_status(robot, limits, args, frame_adapter)
                    continue
                if command == "run":
                    args.non_interactive = True
            elif repeat_steps_remaining > 0:
                print(f"bounded_step remaining={repeat_steps_remaining}")

            execute_policy_query(
                query_idx=query_idx,
                args=args,
                robot=robot,
                camera_reader=camera_reader,
                client=client,
                limits=limits,
                frame_adapter=frame_adapter,
                dt=dt,
            )
            query_idx += 1
            if repeat_steps_remaining > 0:
                repeat_steps_remaining -= 1

        print("Policy run completed; disabling torque.")
    except KeyboardInterrupt:
        print("Interrupted by Ctrl+C; disabling torque.")
    finally:
        if camera_reader is not None:
            camera_reader.close()
        if robot is not None:
            if motor_cleanup_required:
                stop_and_disable(robot)
            else:
                disconnect_robot_buses(robot, disable_torque=False)


if __name__ == "__main__":
    main()
