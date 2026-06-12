#!/usr/bin/env python3
"""OpenPI/pi0.5 remote inference dry-run for XLeRobot.

No motor commands are sent. Default inputs are mock joint state and black camera
frames; optional modes add read-only robot state and live camera frames.
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from pi05_xlerobot_common import (
    CAMERA_FOURCC,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    DEFAULT_TASK,
    JOINT_ORDER,
    LiveCameraReader,
    Pi05FrameAdapter,
    connect_robot_buses,
    disconnect_robot_buses,
    make_dummy_frames,
    make_observation,
    make_policy_client,
    make_robot,
    read_robot_state,
    state_out_of_range,
    validate_actions,
)


DEFAULT_START_POSE_FILE = (
    Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "xlerobot" / "pi05_start_pose.json"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="localhost", help="OpenPI policy server host or full ws(s):// URL")
    parser.add_argument("--port", type=int, default=8000, help="OpenPI policy server port; ignored when --host is a full ws(s):// URL")
    parser.add_argument("--api-key", default=None, help="Optional OpenPI policy server API key")
    parser.add_argument("--steps", type=int, default=3, help="Number of inference requests to send")
    parser.add_argument("--task", default=DEFAULT_TASK, help="Language prompt sent to the policy")
    parser.add_argument("--sleep-s", type=float, default=0.0, help="Delay between requests")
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
    parser.add_argument(
        "--read-robot-state",
        action="store_true",
        help="Read arm joint state from motor buses without configure/torque/action writes",
    )
    parser.add_argument(
        "--read-cameras",
        action="store_true",
        help="Read live RGB camera frames without opening motor controllers or sending writes",
    )
    parser.add_argument(
        "--allow-missing-cameras",
        action="store_true",
        help="In --read-cameras mode, replace missing/read-failed cameras with black dummy frames",
    )
    parser.add_argument("--camera-width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument("--camera-fourcc", default=CAMERA_FOURCC)
    parser.add_argument("--camera-warmup-frames", type=int, default=3)
    parser.add_argument("--robot-id", default="xlerobot", help="Calibration id for read-only state mode")
    parser.add_argument(
        "--policy-frame-adapter",
        choices=("identity", "start-offset"),
        default="identity",
        help="Optional coordinate adapter for read-only robot state before sending to PI05",
    )
    parser.add_argument(
        "--start-pose-file",
        type=Path,
        default=DEFAULT_START_POSE_FILE,
        help="Captured robot-local start pose used by --policy-frame-adapter start-offset",
    )
    parser.add_argument(
        "--adapt-gripper-frame",
        action="store_true",
        help="Also offset gripper coordinates for --policy-frame-adapter start-offset",
    )
    parser.add_argument(
        "--policy-flip-joint",
        action="append",
        choices=JOINT_ORDER,
        default=[],
        help="Reverse one joint's PI05 delta mapping while preserving the captured start pose. Repeatable.",
    )
    parser.add_argument(
        "--state-sanity-margin",
        type=float,
        default=20.0,
        help="Warn if read robot state is outside dataset observed ranges by more than this margin",
    )
    return parser.parse_args()


def load_start_pose(path: Path) -> np.ndarray:
    data = json.loads(path.expanduser().read_text())
    pose_data = data["pose"] if isinstance(data, dict) and "pose" in data else data
    if isinstance(pose_data, dict):
        missing = [joint for joint in JOINT_ORDER if joint not in pose_data]
        if missing:
            raise ValueError("Start pose file is missing joints: " + ", ".join(missing))
        return np.array([float(pose_data[joint]) for joint in JOINT_ORDER], dtype=np.float32)
    return np.asarray(pose_data, dtype=np.float32)


def make_frame_adapter(args: argparse.Namespace) -> Pi05FrameAdapter:
    if args.policy_frame_adapter == "identity":
        return Pi05FrameAdapter.identity()
    if not args.read_robot_state:
        raise SystemExit("--policy-frame-adapter start-offset requires --read-robot-state")
    start_pose = load_start_pose(args.start_pose_file)
    return Pi05FrameAdapter.from_start_pose(
        start_pose,
        include_grippers=args.adapt_gripper_frame,
        flipped_joints=set(args.policy_flip_joint),
    )


def main() -> None:
    args = parse_args()

    robot = None
    camera_reader = None
    frame_adapter = make_frame_adapter(args)
    if frame_adapter.enabled:
        print("Using start-offset PI05 frame adapter for read-only state.")
        for line in frame_adapter.describe_offsets():
            print(f"  {line}")
    if args.read_robot_state:
        print("Connecting read-only motor buses. No configure, torque, or action writes will be sent.")
        robot = make_robot(args.robot_id)
        connect_robot_buses(robot, verify_ids=True)

    if args.read_cameras:
        print("Opening live cameras. Motor controllers are untouched by camera mode.")
        camera_reader = LiveCameraReader(
            width=args.camera_width,
            height=args.camera_height,
            fps=args.camera_fps,
            fourcc=args.camera_fourcc,
            warmup_frames=args.camera_warmup_frames,
            allow_missing=args.allow_missing_cameras,
        )
        camera_reader.open()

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

    try:
        for step in range(args.steps):
            robot_state = read_robot_state(robot) if robot is not None else np.zeros((len(JOINT_ORDER),), dtype=np.float32)
            state = frame_adapter.robot_to_policy_state(robot_state)
            if robot is not None:
                for warning in state_out_of_range(state, margin=args.state_sanity_margin):
                    print(f"state_warning: {warning}")

            frames = camera_reader.read_rgb_frames() if camera_reader is not None else make_dummy_frames()
            observation = make_observation(frames, state, args.task)

            start = time.perf_counter()
            response = client.infer(observation)
            dt_ms = (time.perf_counter() - start) * 1000.0

            actions = validate_actions(response["actions"])
            first_robot_action = frame_adapter.policy_to_robot_action(actions[0]) if frame_adapter.enabled else actions[0]
            print(
                f"step={step} infer_ms={dt_ms:.1f} actions_shape={actions.shape} "
                f"policy_first={np.round(actions[0], 3).tolist()} "
                f"robot_first={np.round(first_robot_action, 3).tolist()}"
            )

            if args.sleep_s > 0:
                time.sleep(args.sleep_s)
    finally:
        if camera_reader is not None:
            camera_reader.close()
        if robot is not None:
            disconnect_robot_buses(robot, disable_torque=False)


if __name__ == "__main__":
    main()
