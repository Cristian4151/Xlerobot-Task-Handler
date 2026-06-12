#!/usr/bin/env python3
"""Common XLeRobot pi0.5 RunPod client utilities."""

from __future__ import annotations

import functools
import sys
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import msgpack
import numpy as np
import websockets.sync.client
from PIL import Image


REPO_ROOT = Path(__file__).resolve().parents[2]
BRINGUP_DIR = REPO_ROOT / "bringup"
if str(BRINGUP_DIR) not in sys.path:
    sys.path.insert(0, str(BRINGUP_DIR))

from xlerobot_device_map import (  # noqa: E402
    CAMERA_FOURCC,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    EXPECTED_LEFT_HEAD_IDS,
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    HEAD_CAMERA,
    LEFT_WRIST_CAMERA,
    RIGHT_WRIST_CAMERA,
)


JOINT_ORDER = (
    "left_arm_shoulder_pan",
    "left_arm_shoulder_lift",
    "left_arm_elbow_flex",
    "left_arm_wrist_flex",
    "left_arm_wrist_roll",
    "left_arm_gripper",
    "right_arm_shoulder_pan",
    "right_arm_shoulder_lift",
    "right_arm_elbow_flex",
    "right_arm_wrist_flex",
    "right_arm_wrist_roll",
    "right_arm_gripper",
)

DEFAULT_TASK = "Put the pieces on the table into the box and close the lid"
EXPECTED_ACTION_SHAPE = (50, len(JOINT_ORDER))
PI05_TRAINING_START_POSE_BY_JOINT = {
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
PI05_TRAINING_START_POSE = np.array(
    [PI05_TRAINING_START_POSE_BY_JOINT[joint] for joint in JOINT_ORDER], dtype=np.float32
)

CAMERA_PATHS = {
    "head": HEAD_CAMERA,
    "left_wrist": LEFT_WRIST_CAMERA,
    "right_wrist": RIGHT_WRIST_CAMERA,
}

STRONG_SLOW_ARM_P_COEFFICIENT = 32
STRONG_SLOW_ARM_I_COEFFICIENT = 0
STRONG_SLOW_ARM_D_COEFFICIENT = 48
STRONG_SLOW_ARM_ACCELERATION = 64
STRONG_SLOW_ARM_GOAL_VELOCITY_DEG_S = 20.0
STRONG_SLOW_ARM_MAX_TORQUE_LIMIT = 1000
STRONG_SLOW_ARM_PROTECTION_CURRENT = 500

OBSERVATION_IMAGE_KEYS = {
    "head": "image/head",
    "left_wrist": "image/left_wrist",
    "right_wrist": "image/right_wrist",
}

OBSERVED_STATE_LIMITS = {
    "left_arm_shoulder_pan": (-66.021980, 10.285714),
    "left_arm_shoulder_lift": (-90.549454, 21.626373),
    "left_arm_elbow_flex": (-17.978022, 57.098900),
    "left_arm_wrist_flex": (41.186813, 95.428574),
    "left_arm_wrist_roll": (-122.241760, -35.120880),
    "left_arm_gripper": (1.076716, 49.528938),
    "right_arm_shoulder_pan": (-65.186813, 24.219780),
    "right_arm_shoulder_lift": (-97.802200, 66.593407),
    "right_arm_elbow_flex": (-93.758240, 69.846153),
    "right_arm_wrist_flex": (6.769231, 95.208794),
    "right_arm_wrist_roll": (-156.835159, 109.978020),
    "right_arm_gripper": (1.500682, 50.068214),
}

OBSERVED_ACTION_LIMITS = {
    "left_arm_shoulder_pan": (-66.374107, 11.165911),
    "left_arm_shoulder_lift": (-90.684433, 21.962715),
    "left_arm_elbow_flex": (-19.403177, 56.792145),
    "left_arm_wrist_flex": (41.004894, 95.107025),
    "left_arm_wrist_roll": (-122.869492, -34.633377),
    "left_arm_gripper": (0.269179, 49.882233),
    "right_arm_shoulder_pan": (-65.783005, 24.873838),
    "right_arm_shoulder_lift": (-99.032997, 66.028259),
    "right_arm_elbow_flex": (-96.018005, 72.590065),
    "right_arm_wrist_flex": (4.901870, 95.052078),
    "right_arm_wrist_roll": (-157.117065, 110.677315),
    "right_arm_gripper": (0.375171, 50.017052),
}


class LiveCameraReader:
    """OpenCV reader for the three XLeRobot RGB cameras."""

    def __init__(
        self,
        *,
        width: int = CAMERA_WIDTH,
        height: int = CAMERA_HEIGHT,
        fps: int = CAMERA_FPS,
        fourcc: str = CAMERA_FOURCC,
        warmup_frames: int = 3,
        allow_missing: bool = False,
    ) -> None:
        self.width = width
        self.height = height
        self.fps = fps
        self.fourcc = fourcc
        self.warmup_frames = max(0, warmup_frames)
        self.allow_missing = allow_missing
        self.caps: dict[str, cv2.VideoCapture | None] = {}

    def open(self) -> None:
        failures: list[str] = []
        for label, path in CAMERA_PATHS.items():
            if not Path(path).exists():
                failures.append(f"{label}: missing {path}")
                self.caps[label] = None
                continue

            cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
            if not cap.isOpened():
                failures.append(f"{label}: failed to open {path}")
                self.caps[label] = None
                continue

            cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*self.fourcc))
            cap.set(cv2.CAP_PROP_FRAME_WIDTH, self.width)
            cap.set(cv2.CAP_PROP_FRAME_HEIGHT, self.height)
            cap.set(cv2.CAP_PROP_FPS, self.fps)
            self.caps[label] = cap

        for _ in range(self.warmup_frames):
            for cap in self.caps.values():
                if cap is not None:
                    cap.read()

        if failures and not self.allow_missing:
            self.close()
            raise RuntimeError("Camera open failed:\n" + "\n".join(f"  {line}" for line in failures))

    def read_rgb_frames(self) -> dict[str, np.ndarray]:
        frames: dict[str, np.ndarray] = {}
        failures: list[str] = []
        for label in CAMERA_PATHS:
            cap = self.caps.get(label)
            if cap is None:
                if self.allow_missing:
                    frames[label] = make_dummy_image(self.height, self.width)
                    continue
                failures.append(f"{label}: not open")
                continue

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                if self.allow_missing:
                    frames[label] = make_dummy_image(self.height, self.width)
                    continue
                failures.append(f"{label}: read failed")
                continue

            frames[label] = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)

        if failures:
            raise RuntimeError("Camera read failed:\n" + "\n".join(f"  {line}" for line in failures))
        return frames

    def close(self) -> None:
        for cap in self.caps.values():
            if cap is not None:
                cap.release()
        self.caps.clear()


def make_dummy_image(height: int = CAMERA_HEIGHT, width: int = CAMERA_WIDTH) -> np.ndarray:
    return np.zeros((height, width, 3), dtype=np.uint8)


def make_dummy_frames() -> dict[str, np.ndarray]:
    return {label: make_dummy_image() for label in CAMERA_PATHS}


def convert_to_uint8(img: np.ndarray) -> np.ndarray:
    if np.issubdtype(img.dtype, np.floating):
        return (255 * img).astype(np.uint8)
    return img.astype(np.uint8, copy=False)


def resize_with_pad(images: np.ndarray, height: int, width: int, method: int = Image.BILINEAR) -> np.ndarray:
    if images.shape[-3:-1] == (height, width):
        return images

    original_shape = images.shape
    images = images.reshape(-1, *original_shape[-3:])
    resized = np.stack([_resize_with_pad_pil(Image.fromarray(im), height, width, method) for im in images])
    return resized.reshape(*original_shape[:-3], *resized.shape[-3:])


def _resize_with_pad_pil(image: Image.Image, height: int, width: int, method: int) -> Image.Image:
    cur_width, cur_height = image.size
    if cur_width == width and cur_height == height:
        return image

    ratio = max(cur_width / width, cur_height / height)
    resized_height = int(cur_height / ratio)
    resized_width = int(cur_width / ratio)
    resized_image = image.resize((resized_width, resized_height), resample=method)

    zero_image = Image.new(resized_image.mode, (width, height), 0)
    pad_height = max(0, int((height - resized_height) / 2))
    pad_width = max(0, int((width - resized_width) / 2))
    zero_image.paste(resized_image, (pad_width, pad_height))
    return zero_image


def pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype: {obj.dtype}")

    if isinstance(obj, np.ndarray):
        return {
            b"__ndarray__": True,
            b"data": obj.tobytes(),
            b"dtype": obj.dtype.str,
            b"shape": obj.shape,
        }

    if isinstance(obj, np.generic):
        return {
            b"__npgeneric__": True,
            b"data": obj.item(),
            b"dtype": obj.dtype.str,
        }

    return obj


def unpack_array(obj: dict[bytes, Any]) -> Any:
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


NumpyPacker = functools.partial(msgpack.Packer, default=pack_array)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_array)


def make_observation(frames_rgb: dict[str, np.ndarray], state: np.ndarray, task: str) -> dict[str, Any]:
    state = validate_state(state)
    obs: dict[str, Any] = {"state": state, "prompt": task}
    for label, obs_key in OBSERVATION_IMAGE_KEYS.items():
        if label not in frames_rgb:
            raise ValueError(f"Missing camera frame for {label!r}")
        frame = frames_rgb[label]
        if frame.ndim != 3 or frame.shape[2] != 3:
            raise ValueError(f"{label} frame must be HWC RGB with 3 channels, got {frame.shape}")
        obs[obs_key] = convert_to_uint8(resize_with_pad(frame, 224, 224))
    return obs


class LongInferenceWebsocketClientPolicy:
    """OpenPI websocket client with configurable keepalive and receive timeout.

    The PyPI openpi_client defaults to websocket keepalive pings. Some policy
    servers block the websocket event loop during the first JAX inference/compile,
    causing the client to close an otherwise healthy long-running request. This
    client keeps the same msgpack protocol but lets the caller disable pings.
    """

    def __init__(
        self,
        *,
        host: str,
        port: int | None,
        api_key: str | None,
        infer_timeout_s: float | None,
        connect_timeout_s: float | None,
        ping_interval_s: float | None,
        ping_timeout_s: float | None,
    ) -> None:
        if host.startswith(("ws://", "wss://")):
            self._uri = host
        else:
            self._uri = f"ws://{host}"

        # Full ws(s) URLs already include the endpoint authority.
        if port is not None and not host.startswith(("ws://", "wss://")):
            self._uri += f":{port}"

        self._packer = NumpyPacker()
        self._unpackb = unpackb
        self._infer_timeout_s = infer_timeout_s
        headers = {"Authorization": f"Api-Key {api_key}"} if api_key else None
        self._ws = websockets.sync.client.connect(
            self._uri,
            compression=None,
            max_size=None,
            additional_headers=headers,
            open_timeout=connect_timeout_s,
            ping_interval=ping_interval_s,
            ping_timeout=ping_timeout_s,
        )
        self._server_metadata = self._unpackb(self._ws.recv(timeout=connect_timeout_s))

    def get_server_metadata(self) -> dict[str, Any]:
        return self._server_metadata

    def infer(self, obs: dict[str, Any]) -> dict[str, Any]:
        self._ws.send(self._packer.pack(obs))
        response = self._ws.recv(timeout=self._infer_timeout_s)
        if isinstance(response, str):
            raise RuntimeError(f"Error in inference server:\n{response}")
        return self._unpackb(response)


def make_policy_client(
    *,
    host: str,
    port: int,
    api_key: str | None,
    infer_timeout_s: float,
    connect_timeout_s: float,
    websocket_ping_interval_s: float,
    websocket_ping_timeout_s: float,
) -> LongInferenceWebsocketClientPolicy:
    ping_interval = None if websocket_ping_interval_s <= 0 else websocket_ping_interval_s
    ping_timeout = None if websocket_ping_timeout_s <= 0 else websocket_ping_timeout_s
    return LongInferenceWebsocketClientPolicy(
        host=host,
        port=port,
        api_key=api_key,
        infer_timeout_s=infer_timeout_s if infer_timeout_s > 0 else None,
        connect_timeout_s=connect_timeout_s if connect_timeout_s > 0 else None,
        ping_interval_s=ping_interval,
        ping_timeout_s=ping_timeout,
    )


def validate_state(state: np.ndarray) -> np.ndarray:
    state = np.asarray(state, dtype=np.float32)
    if state.shape != (len(JOINT_ORDER),):
        raise ValueError(f"Expected state shape ({len(JOINT_ORDER)},), got {state.shape}")
    if not np.all(np.isfinite(state)):
        raise ValueError(f"State contains non-finite values: {state}")
    return state


def validate_actions(actions: Any) -> np.ndarray:
    actions = np.asarray(actions, dtype=np.float32)
    if actions.shape != EXPECTED_ACTION_SHAPE:
        raise ValueError(f"Expected action chunk shape {EXPECTED_ACTION_SHAPE}, got {actions.shape}")
    if not np.all(np.isfinite(actions)):
        raise ValueError("Action chunk contains non-finite values")
    return actions


@dataclass(frozen=True)
class Pi05FrameAdapter:
    """Translate between current robot calibration and PI05's training frame."""

    name: str
    policy_start: np.ndarray
    robot_start: np.ndarray
    scale: np.ndarray
    offset: np.ndarray

    @classmethod
    def identity(cls) -> "Pi05FrameAdapter":
        zeros = np.zeros((len(JOINT_ORDER),), dtype=np.float32)
        ones = np.ones((len(JOINT_ORDER),), dtype=np.float32)
        return cls(name="identity", policy_start=zeros, robot_start=zeros, scale=ones, offset=zeros)

    @classmethod
    def from_start_pose(
        cls,
        robot_start: np.ndarray,
        *,
        include_grippers: bool = False,
        flipped_joints: set[str] | None = None,
    ) -> "Pi05FrameAdapter":
        robot_start = validate_state(robot_start)
        policy_start = PI05_TRAINING_START_POSE.copy()
        scale = np.ones((len(JOINT_ORDER),), dtype=np.float32)
        for joint in flipped_joints or set():
            scale[JOINT_ORDER.index(joint)] = -1.0

        if not include_grippers:
            for idx, joint in enumerate(JOINT_ORDER):
                if joint.endswith("gripper"):
                    scale[idx] = 1.0
                    policy_start[idx] = robot_start[idx]

        offset = policy_start - (scale * robot_start)
        name = "start-affine" if flipped_joints else "start-offset"
        return cls(name=name, policy_start=policy_start, robot_start=robot_start, scale=scale, offset=offset)

    @property
    def enabled(self) -> bool:
        return bool(np.any(np.abs(self.offset) > 1e-4))

    def robot_to_policy_state(self, robot_state: np.ndarray) -> np.ndarray:
        return (self.scale * validate_state(robot_state)) + self.offset

    def policy_to_robot_action(self, policy_action: np.ndarray) -> np.ndarray:
        return (validate_state(policy_action) - self.offset) / self.scale

    def policy_limit_to_robot(self, joint: str, lo: float, hi: float) -> tuple[float, float]:
        idx = JOINT_ORDER.index(joint)
        robot_lo = float((lo - self.offset[idx]) / self.scale[idx])
        robot_hi = float((hi - self.offset[idx]) / self.scale[idx])
        return min(robot_lo, robot_hi), max(robot_lo, robot_hi)

    def describe_offsets(self) -> list[str]:
        lines: list[str] = []
        for idx, joint in enumerate(JOINT_ORDER):
            lines.append(
                f"{joint}: robot_start={self.robot_start[idx]:.3f}, "
                f"policy_start={self.policy_start[idx]:.3f}, scale={self.scale[idx]:+.0f}, "
                f"offset={self.offset[idx]:+.3f}"
            )
        return lines


def state_out_of_range(state: np.ndarray, *, margin: float) -> list[str]:
    state = validate_state(state)
    warnings: list[str] = []
    for idx, joint in enumerate(JOINT_ORDER):
        lo, hi = OBSERVED_STATE_LIMITS[joint]
        value = float(state[idx])
        if value < lo - margin or value > hi + margin:
            warnings.append(f"{joint}={value:.3f} outside observed [{lo:.3f}, {hi:.3f}] +/- {margin:.1f}")
    return warnings


def expected_models(bus: Any) -> dict[int, int]:
    return {motor.id: bus.model_number_table[motor.model] for motor in bus.motors.values()}


def verify_bus(label: str, bus: Any, expected_ids: set[int]) -> None:
    if not bus.is_connected:
        bus.connect(handshake=False)
    bus.set_baudrate(FEETECH_BAUDRATE)
    ids_models = bus.broadcast_ping(num_retry=2) or {}
    found_ids = set(ids_models)
    if found_ids != expected_ids:
        expected = ",".join(str(mid) for mid in sorted(expected_ids))
        found = ",".join(str(mid) for mid in sorted(found_ids)) or "none"
        raise RuntimeError(f"{label} ID mismatch: expected {expected}; found {found}")

    model_expectations = expected_models(bus)
    wrong = {
        mid: (model_expectations[mid], mn)
        for mid, mn in ids_models.items()
        if model_expectations[mid] != mn
    }
    if wrong:
        lines = [f"{label} model mismatch:"]
        for mid, (expected, found) in sorted(wrong.items()):
            lines.append(f"  id={mid}: expected model {expected}, found {found}")
        raise RuntimeError("\n".join(lines))


def connect_robot_buses(robot: Any, *, verify_ids: bool = True) -> None:
    if verify_ids:
        verify_bus("robot_left_head", robot.bus_left_head, EXPECTED_LEFT_HEAD_IDS)
        verify_bus("robot_right_base", robot.bus_right_base, EXPECTED_RIGHT_BASE_IDS)
    else:
        robot.bus_left_head.connect()
        robot.bus_right_base.connect()


def disconnect_robot_buses(robot: Any, *, disable_torque: bool) -> None:
    for bus in (robot.bus_left_head, robot.bus_right_base):
        if bus.is_connected:
            bus.disconnect(disable_torque=disable_torque)


def make_robot(robot_id: str):
    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    return XLerobot(XLerobotConfig(id=robot_id, use_degrees=True, cameras={}))


def read_robot_state(robot: Any) -> np.ndarray:
    left = robot.bus_left_head.sync_read("Present_Position", robot.left_arm_motors, num_retry=2)
    right = robot.bus_right_base.sync_read("Present_Position", robot.right_arm_motors, num_retry=2)
    joints = {**left, **right}
    return validate_state(np.array([float(joints[name]) for name in JOINT_ORDER], dtype=np.float32))


def bus_for_joint(robot: Any, joint: str) -> Any:
    if joint in robot.bus_left_head.motors:
        return robot.bus_left_head
    if joint in robot.bus_right_base.motors:
        return robot.bus_right_base
    raise KeyError(joint)


def physical_action_limits(robot: Any) -> dict[str, tuple[float, float]]:
    limits: dict[str, tuple[float, float]] = {}
    for joint in JOINT_ORDER:
        bus = bus_for_joint(robot, joint)
        motor = bus.motors[joint]
        norm_name = motor.norm_mode.name
        if norm_name == "DEGREES":
            calibration = bus.calibration[joint]
            model = motor.model
            max_res = bus.model_resolution_table[model] - 1
            mid = (calibration.range_min + calibration.range_max) / 2
            lo = (calibration.range_min - mid) * 360 / max_res
            hi = (calibration.range_max - mid) * 360 / max_res
        elif norm_name == "RANGE_0_100":
            lo, hi = 0.0, 100.0
        elif norm_name == "RANGE_M100_100":
            lo, hi = -100.0, 100.0
        else:
            raise NotImplementedError(f"Unsupported norm mode {norm_name!r} for {joint}")
        limits[joint] = (float(min(lo, hi)), float(max(lo, hi)))
    return limits


def effective_action_limits(
    robot: Any,
    *,
    use_dataset_limits: bool = True,
    frame_adapter: Pi05FrameAdapter | None = None,
) -> dict[str, tuple[float, float]]:
    physical = physical_action_limits(robot)
    if not use_dataset_limits:
        return physical

    adapter = frame_adapter or Pi05FrameAdapter.identity()

    limits: dict[str, tuple[float, float]] = {}
    for joint in JOINT_ORDER:
        phys_lo, phys_hi = physical[joint]
        data_lo, data_hi = OBSERVED_ACTION_LIMITS[joint]
        data_robot_lo, data_robot_hi = adapter.policy_limit_to_robot(joint, data_lo, data_hi)
        lo = max(phys_lo, data_robot_lo)
        hi = min(phys_hi, data_robot_hi)
        if lo > hi:
            raise ValueError(
                f"No overlap between physical and adapted dataset action limits for {joint}: "
                f"physical={phys_lo, phys_hi}, dataset_robot={data_robot_lo, data_robot_hi}"
            )
        limits[joint] = (lo, hi)
    return limits


def clamp_action_target(
    target: np.ndarray,
    current: np.ndarray,
    limits: dict[str, tuple[float, float]],
    *,
    max_joint_delta: float,
    max_gripper_delta: float,
) -> tuple[np.ndarray, list[str]]:
    target = validate_state(target)
    current = validate_state(current)
    safe = np.empty_like(target)
    notes: list[str] = []

    for idx, joint in enumerate(JOINT_ORDER):
        lo, hi = limits[joint]
        requested = float(target[idx])
        clamped = float(np.clip(requested, lo, hi))
        max_delta = max_gripper_delta if joint.endswith("gripper") else max_joint_delta
        limited = float(np.clip(clamped, float(current[idx]) - max_delta, float(current[idx]) + max_delta))
        safe[idx] = limited

        if abs(clamped - requested) > 1e-4:
            notes.append(f"{joint}: clamp {requested:.3f}->{clamped:.3f}")
        if abs(limited - clamped) > 1e-4:
            notes.append(f"{joint}: delta {clamped:.3f}->{limited:.3f}")

    return safe, notes


def action_vector_to_goal_dict(action_12d: np.ndarray) -> dict[str, float]:
    action_12d = validate_state(action_12d)
    return {f"{joint}.pos": float(action_12d[idx]) for idx, joint in enumerate(JOINT_ORDER)}


def split_arm_goal_dict(action_12d: np.ndarray) -> tuple[dict[str, float], dict[str, float]]:
    action = action_vector_to_goal_dict(action_12d)
    left = {key.removesuffix(".pos"): value for key, value in action.items() if key.startswith("left_arm_")}
    right = {key.removesuffix(".pos"): value for key, value in action.items() if key.startswith("right_arm_")}
    return left, right


def write_arm_goal_positions(robot: Any, action_12d: np.ndarray) -> None:
    left, right = split_arm_goal_dict(action_12d)
    if left:
        robot.bus_left_head.sync_write("Goal_Position", left, num_retry=2)
    if right:
        robot.bus_right_base.sync_write("Goal_Position", right, num_retry=2)


def verify_arm_position_modes(robot: Any) -> None:
    wrong: list[str] = []
    for joint in JOINT_ORDER:
        bus = bus_for_joint(robot, joint)
        mode = bus.read("Operating_Mode", joint, normalize=False, num_retry=2)
        if mode != 0:
            wrong.append(f"{joint}: Operating_Mode={mode}, expected 0 POSITION")
    if wrong:
        raise RuntimeError("Arm joints are not all in position mode:\n" + "\n".join(f"  {line}" for line in wrong))


def feetech_goal_velocity_raw(deg_s: float) -> int:
    if deg_s <= 0:
        raise ValueError("Goal velocity must be > 0")
    return int(round(float(deg_s) * 4096.0 / 360.0))


def configure_strong_slow_arm_motors(robot: Any) -> dict[str, Any]:
    goal_velocity_raw = feetech_goal_velocity_raw(STRONG_SLOW_ARM_GOAL_VELOCITY_DEG_S)
    profile = {
        "p": STRONG_SLOW_ARM_P_COEFFICIENT,
        "i": STRONG_SLOW_ARM_I_COEFFICIENT,
        "d": STRONG_SLOW_ARM_D_COEFFICIENT,
        "acceleration": STRONG_SLOW_ARM_ACCELERATION,
        "goal_velocity_deg_s": STRONG_SLOW_ARM_GOAL_VELOCITY_DEG_S,
        "goal_velocity_raw": goal_velocity_raw,
        "max_torque_limit": STRONG_SLOW_ARM_MAX_TORQUE_LIMIT,
        "protection_current": STRONG_SLOW_ARM_PROTECTION_CURRENT,
    }
    for bus, motors in (
        (robot.bus_left_head, robot.left_arm_motors),
        (robot.bus_right_base, robot.right_arm_motors),
    ):
        if not motors:
            continue
        bus.disable_torque(motors, num_retry=2)
        torque_limits: dict[str, int] = {}
        for motor in motors:
            bus.write("Operating_Mode", motor, 0, normalize=False, num_retry=2)
            bus.write("P_Coefficient", motor, STRONG_SLOW_ARM_P_COEFFICIENT, normalize=False, num_retry=2)
            bus.write("I_Coefficient", motor, STRONG_SLOW_ARM_I_COEFFICIENT, normalize=False, num_retry=2)
            bus.write("D_Coefficient", motor, STRONG_SLOW_ARM_D_COEFFICIENT, normalize=False, num_retry=2)
            if not motor.endswith("gripper"):
                bus.write("Max_Torque_Limit", motor, STRONG_SLOW_ARM_MAX_TORQUE_LIMIT, normalize=False, num_retry=2)
                bus.write("Protection_Current", motor, STRONG_SLOW_ARM_PROTECTION_CURRENT, normalize=False, num_retry=2)
                max_torque = STRONG_SLOW_ARM_MAX_TORQUE_LIMIT
            else:
                max_torque = int(bus.read("Max_Torque_Limit", motor, normalize=False, num_retry=2))
            if max_torque <= 0:
                raise RuntimeError(f"{motor}: Max_Torque_Limit={max_torque}, refusing to set zero runtime torque")
            torque_limits[motor] = max_torque
        bus.sync_write("Torque_Limit", torque_limits, normalize=False, num_retry=2)
        bus.sync_write("Acceleration", dict.fromkeys(motors, STRONG_SLOW_ARM_ACCELERATION), normalize=False, num_retry=2)
        bus.sync_write("Goal_Velocity", dict.fromkeys(motors, goal_velocity_raw), normalize=False, num_retry=2)
    return profile


def prime_and_enable_arm_torque(robot: Any) -> None:
    left_raw = robot.bus_left_head.sync_read(
        "Present_Position", robot.left_arm_motors, normalize=False, num_retry=2
    )
    right_raw = robot.bus_right_base.sync_read(
        "Present_Position", robot.right_arm_motors, normalize=False, num_retry=2
    )
    robot.bus_left_head.sync_write("Goal_Position", left_raw, normalize=False, num_retry=2)
    robot.bus_right_base.sync_write("Goal_Position", right_raw, normalize=False, num_retry=2)
    if robot.base_motors:
        robot.bus_right_base.sync_write(
            "Goal_Velocity", dict.fromkeys(robot.base_motors, 0), normalize=False, num_retry=2
        )
    robot.bus_left_head.enable_torque(robot.left_arm_motors, num_retry=2)
    robot.bus_right_base.enable_torque(robot.right_arm_motors, num_retry=2)


def stop_and_disable(robot: Any) -> None:
    if not robot:
        return
    for bus, motors in (
        (robot.bus_left_head, getattr(robot, "left_arm_motors", [])),
        (robot.bus_right_base, getattr(robot, "right_arm_motors", [])),
    ):
        if bus.is_connected and motors:
            try:
                present = bus.sync_read("Present_Position", motors, normalize=False, num_retry=2)
                bus.sync_write("Goal_Position", present, normalize=False, num_retry=2)
            except Exception as exc:
                print(f"warning: failed to prime hold before torque disable: {exc.__class__.__name__}: {exc}")

    if robot.bus_right_base.is_connected and getattr(robot, "base_motors", []):
        try:
            robot.bus_right_base.sync_write(
                "Goal_Velocity", dict.fromkeys(robot.base_motors, 0), normalize=False, num_retry=2
            )
        except Exception as exc:
            print(f"warning: failed to command base stop: {exc.__class__.__name__}: {exc}")

    for label, bus in (("robot_left_head", robot.bus_left_head), ("robot_right_base", robot.bus_right_base)):
        if not bus.is_connected:
            continue
        try:
            bus.disable_torque(num_retry=5)
            print(f"{label}: torque disabled")
        except Exception as exc:
            print(f"warning: failed to disable torque on {label}: {exc.__class__.__name__}: {exc}")
        try:
            bus.disconnect(disable_torque=False)
            print(f"{label}: disconnected")
        except Exception as exc:
            print(f"warning: failed to disconnect {label}: {exc.__class__.__name__}: {exc}")
