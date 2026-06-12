#!/usr/bin/env python3
"""Keyboard-first XLeRobot skill recorder.

Writes torch-free raw episodes under ``skills/<skill>/raw``. Convert them with
``13_convert_skill_to_lerobot.py`` on a machine with a working torch install.
Xbox teleop is still available with ``--teleop xbox``.
"""

from __future__ import annotations

import argparse
import json
import os
import select
import shutil
import sys
import termios
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

# pygame joystick input does not require a display.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")

import cv2
import numpy as np
import pygame

try:
    import evdev
except ImportError:  # pragma: no cover - depends on Pi runtime package set
    evdev = None

from lerobot.model.SO101Robot import SO101Kinematics

from pi05_xlerobot_common import (
    CAMERA_FOURCC,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_PATHS,
    CAMERA_WIDTH,
    JOINT_ORDER,
    configure_strong_slow_arm_motors,
    connect_robot_buses,
    disconnect_robot_buses,
    make_robot,
    physical_action_limits,
    prime_and_enable_arm_torque,
    read_robot_state,
    stop_and_disable,
    validate_state,
    verify_arm_position_modes,
    write_arm_goal_positions,
)


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKILLS_ROOT = REPO_ROOT / "skills"
DEFAULT_MOVEMENT_RECORDING_DIR = Path("/tmp/xlerobot_movement_recording")
DEFAULT_START_POSE_FILE = (
    Path.home() / ".cache" / "huggingface" / "lerobot" / "calibration" / "robots" / "xlerobot" / "pi05_start_pose.json"
)
DEFAULT_PROMPT = "Move the right hand to the red X"
CAMERA_KEYS = ("head", "left_wrist", "right_wrist")
JOINT_NAMES = tuple(f"{joint}.pos" for joint in JOINT_ORDER)

LEFT_JOINT_MAP = {
    "shoulder_pan": "left_arm_shoulder_pan",
    "shoulder_lift": "left_arm_shoulder_lift",
    "elbow_flex": "left_arm_elbow_flex",
    "wrist_flex": "left_arm_wrist_flex",
    "wrist_roll": "left_arm_wrist_roll",
    "gripper": "left_arm_gripper",
}
RIGHT_JOINT_MAP = {
    "shoulder_pan": "right_arm_shoulder_pan",
    "shoulder_lift": "right_arm_shoulder_lift",
    "elbow_flex": "right_arm_elbow_flex",
    "wrist_flex": "right_arm_wrist_flex",
    "wrist_roll": "right_arm_wrist_roll",
    "gripper": "right_arm_gripper",
}

LEFT_KEYMAP = {
    "x+": "left_stick_up",
    "x-": "left_stick_down",
    "y+": "left_stick_right",
    "y-": "left_stick_left",
    "shoulder_pan+": "left_stick_pressed_right",
    "shoulder_pan-": "left_stick_pressed_left",
    "pitch+": "lb_up",
    "pitch-": "lb_down",
    "wrist_roll+": "lb_right",
    "wrist_roll-": "lb_left",
    "gripper+": "left_trigger",
}
RIGHT_KEYMAP = {
    "x+": "right_stick_up",
    "x-": "right_stick_down",
    "y+": "right_stick_right",
    "y-": "right_stick_left",
    "shoulder_pan+": "right_stick_pressed_right",
    "shoulder_pan-": "right_stick_pressed_left",
    "pitch+": "rb_up",
    "pitch-": "rb_down",
    "wrist_roll+": "rb_right",
    "wrist_roll-": "rb_left",
    "gripper+": "right_trigger",
}

# SDL reports this Xbox Series X controller as:
# 0/1 = left stick X/Y, 2/3 = right stick X/Y, 4/5 = triggers.
# On this Pi/controller pairing, raw axis 5 is LT and raw axis 4 is RT.
LEFT_STICK_X_AXIS = 0
LEFT_STICK_Y_AXIS = 1
RIGHT_STICK_X_AXIS = 2
RIGHT_STICK_Y_AXIS = 3
LEFT_TRIGGER_AXIS = 5
RIGHT_TRIGGER_AXIS = 4
AXIS_DEADZONE = 0.5
TRIGGER_THRESHOLD = 0.5

LB_BUTTON = 4
RB_BUTTON = 5
LEFT_STICK_BUTTON = 9
RIGHT_STICK_BUTTON = 10

# Direct-joint keyboard teleop deliberately avoids the XY IK path that has been
# failing in the Xbox recorder. Values are evdev key names, not terminal chars.
KEYBOARD_LEFT_KEYMAP = {
    "shoulder_pan+": ("KEY_Q",),
    "shoulder_pan-": ("KEY_E",),
    "shoulder_lift+": ("KEY_W",),
    "shoulder_lift-": ("KEY_S",),
    "elbow_flex+": ("KEY_A",),
    "elbow_flex-": ("KEY_D",),
    "wrist_flex+": ("KEY_Z",),
    "wrist_flex-": ("KEY_X",),
    "wrist_roll+": ("KEY_R",),
    "wrist_roll-": ("KEY_F",),
    "gripper+": ("KEY_T",),
    "gripper-": ("KEY_G",),
}
KEYBOARD_RIGHT_KEYMAP = {
    "shoulder_pan+": ("KEY_KP7", "KEY_7", "KEY_HOME"),
    "shoulder_pan-": ("KEY_KP9", "KEY_9", "KEY_PAGEUP"),
    "shoulder_lift+": ("KEY_KP8", "KEY_8", "KEY_UP"),
    "shoulder_lift-": ("KEY_KP2", "KEY_2", "KEY_DOWN"),
    "elbow_flex+": ("KEY_KP4", "KEY_4", "KEY_LEFT"),
    "elbow_flex-": ("KEY_KP6", "KEY_6", "KEY_RIGHT"),
    "wrist_flex+": ("KEY_KP1", "KEY_1", "KEY_END"),
    "wrist_flex-": ("KEY_KP3", "KEY_3", "KEY_PAGEDOWN"),
    "wrist_roll+": ("KEY_KPSLASH", "KEY_SLASH"),
    "wrist_roll-": ("KEY_KPASTERISK",),
    "gripper+": ("KEY_KPPLUS", "KEY_EQUAL"),
    "gripper-": ("KEY_KPMINUS", "KEY_MINUS"),
}

KEYBOARD_REQUIRED_KEYS = ("KEY_TAB", "KEY_Q", "KEY_W", "KEY_A", "KEY_D")

KEYBOARD_DEFAULT_JOINT_STEP_DEG = 1.0
KEYBOARD_DEFAULT_ELBOW_LIFT_STEP_DEG = 1.0
KEYBOARD_DEFAULT_SHOULDER_LIFT_STEP_DEG = 1.0
KEYBOARD_DEFAULT_GRIPPER_STEP = 1.0
KEYBOARD_DEFAULT_ELBOW_DOWN_STEP_DEG = 0.5
KEYBOARD_DEFAULT_SHOULDER_DOWN_STEP_DEG = 1.0
KEYBOARD_DEFAULT_MAX_JOINT_TARGET_LEAD_DEG = 10.0
KEYBOARD_DEFAULT_MAX_GRIPPER_TARGET_LEAD = 10.0
KEYBOARD_ACTIVE_MAX_JOINT_DELTA_DEG = 1.0
KEYBOARD_ACTIVE_MAX_ELBOW_LIFT_JOINT_DELTA_DEG = 3.0
KEYBOARD_ACTIVE_MAX_SHOULDER_LIFT_JOINT_DELTA_DEG = 6.0
KEYBOARD_ACTIVE_MAX_GRAVITY_DOWN_JOINT_DELTA_DEG = 1.5
KEYBOARD_GRAVITY_ASSISTED_JOINT_SUFFIXES = ("shoulder_lift", "elbow_flex")


@dataclass
class KeyboardEvents:
    toggle_control_mode: bool = False
    force_text_mode: bool = False


@dataclass
class ControllerSnapshot:
    axes: list[float]
    buttons: list[int]
    hat: tuple[int, int]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", help="Skill folder name under skills/, e.g. move_right_hand_to_red_x")
    parser.add_argument("--skill-dir", type=Path, help="Explicit skill folder path. Overrides --skill/--skills-root.")
    parser.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT)
    parser.add_argument("--no-camera", action="store_true", help="Record movement data only; skip camera capture and video files.")
    parser.add_argument(
        "--movement-recording-dir",
        type=Path,
        default=DEFAULT_MOVEMENT_RECORDING_DIR,
        help="Movement-only output directory used with --no-camera. Replaced on each saved recording.",
    )
    parser.add_argument("--prompt", help="Initial prompt for this run; appended to prompts.txt if new")
    parser.add_argument("--robot-id", default="xlerobot", help="Calibration id")
    parser.add_argument(
        "--fps",
        type=float,
        default=float(CAMERA_FPS),
        help="Control and recording loop rate. Defaults to the configured camera FPS.",
    )
    parser.add_argument("--camera-width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument("--camera-fourcc", default=CAMERA_FOURCC)
    parser.add_argument("--video-fourcc", default="mp4v", help="OpenCV VideoWriter fourcc for raw MP4 files")
    parser.add_argument("--dummy-cameras", action="store_true", help="Write black video frames instead of opening cameras")
    parser.add_argument("--allow-missing-cameras", action="store_true", help="Use black frames for missing/read-failing cameras")
    parser.add_argument("--dry-run", action="store_true", help="Use dummy state/cameras and do not open robot hardware")
    parser.add_argument(
        "--teleop",
        choices=("keyboard", "xbox", "none"),
        default="keyboard",
        help="Manual teleop backend. Keyboard uses evdev and starts in text-command mode.",
    )
    parser.add_argument(
        "--allow-no-controller",
        "--allow-no-teleop",
        dest="allow_no_controller",
        action="store_true",
        help="Run terminal commands even if the selected teleop device is not detected",
    )
    parser.add_argument(
        "--keyboard-device",
        type=Path,
        action="append",
        default=[],
        help="Explicit evdev keyboard event path. Can be supplied multiple times; otherwise keyboard devices are auto-detected.",
    )
    parser.add_argument(
        "--keyboard-joint-step-deg",
        type=float,
        default=KEYBOARD_DEFAULT_JOINT_STEP_DEG,
        help="Direct keyboard joint target step per control tick",
    )
    parser.add_argument(
        "--keyboard-lift-step-deg",
        type=float,
        default=None,
        help="Legacy override for both shoulder/elbow lift steps; split options below are preferred",
    )
    parser.add_argument(
        "--keyboard-elbow-lift-step-deg",
        type=float,
        default=None,
        help="Direct keyboard step for elbow lift keys (d/6); larger gives lift authority",
    )
    parser.add_argument(
        "--keyboard-shoulder-lift-step-deg",
        type=float,
        default=None,
        help="Direct keyboard step for shoulder lift keys (w left, 2 right); target builds up to the lead cap",
    )
    parser.add_argument(
        "--keyboard-gripper-step",
        type=float,
        default=KEYBOARD_DEFAULT_GRIPPER_STEP,
        help="Direct keyboard gripper target step per control tick",
    )
    parser.add_argument(
        "--keyboard-elbow-down-step-deg",
        type=float,
        default=KEYBOARD_DEFAULT_ELBOW_DOWN_STEP_DEG,
        help="Direct keyboard step for elbow down keys (a/4); lower default slows gravity-assisted downward motion",
    )
    parser.add_argument(
        "--keyboard-shoulder-down-step-deg",
        type=float,
        default=KEYBOARD_DEFAULT_SHOULDER_DOWN_STEP_DEG,
        help="Direct keyboard step for shoulder down keys (s left, 8 right); lower default slows gravity-assisted downward motion",
    )
    parser.add_argument(
        "--keyboard-max-joint-target-lead-deg",
        type=float,
        default=KEYBOARD_DEFAULT_MAX_JOINT_TARGET_LEAD_DEG,
        help="Max active keyboard joint target lead from measured position before safety delta clamp",
    )
    parser.add_argument(
        "--keyboard-max-gripper-target-lead",
        type=float,
        default=KEYBOARD_DEFAULT_MAX_GRIPPER_TARGET_LEAD,
        help="Max active keyboard gripper target lead from measured position before safety delta clamp",
    )
    parser.add_argument(
        "--keyboard-lift-max-joint-delta-deg",
        type=float,
        default=None,
        help="Legacy override for both shoulder/elbow lift clamps; split options below are preferred",
    )
    parser.add_argument(
        "--keyboard-elbow-lift-max-joint-delta-deg",
        type=float,
        default=None,
        help="Max active elbow lift delta per loop for keyboard teleop",
    )
    parser.add_argument(
        "--keyboard-shoulder-lift-max-joint-delta-deg",
        type=float,
        default=None,
        help="Max active shoulder lift delta per loop for keyboard teleop",
    )
    parser.add_argument(
        "--keyboard-gravity-down-max-joint-delta-deg",
        type=float,
        default=KEYBOARD_ACTIVE_MAX_GRAVITY_DOWN_JOINT_DELTA_DEG,
        help="Max active shoulder/elbow gravity-down delta per loop; lower reduces gravity-assisted jerk",
    )
    parser.add_argument("--skip-id-verify", action="store_true", help="Skip powered bus ID/model verification")
    parser.add_argument("--capture-start", action="store_true", help="Capture current 12D arm pose to start_pose.json and exit")
    parser.add_argument(
        "--start-pose-file",
        type=Path,
        help=(
            "JSON start pose file shared with 11_pi05_guarded_control.py. "
            "Defaults to the hardware start pose except dry-run capture-start, which writes under --movement-recording-dir."
        ),
    )
    parser.add_argument(
        "--enable-motor-writes",
        action="store_true",
        help="Required for hardware mode. Allows arm torque enable and Goal_Position writes.",
    )
    parser.add_argument("--stop-file", type=Path, default=Path("/tmp/xlerobot_skill_capture_stop"))
    parser.add_argument("--episode-limit", type=int, default=0, help="Stop after saving this many episodes. 0 means unlimited.")
    parser.add_argument("--max-joint-delta-deg", type=float, default=1.0, help="Max non-gripper action delta per loop")
    parser.add_argument("--max-gripper-delta", type=float, default=2.0, help="Max gripper action delta per loop")
    parser.add_argument("--reset-max-joint-vel-deg-s", type=float, default=15.0)
    parser.add_argument("--reset-max-gripper-vel-s", type=float, default=20.0)
    parser.add_argument("--reset-max-joint-lead-deg", type=float, default=5.0)
    parser.add_argument("--reset-max-gripper-lead", type=float, default=10.0)
    parser.add_argument("--reset-tolerance-deg", type=float, default=5.0)
    parser.add_argument("--reset-tolerance-gripper", type=float, default=3.0)
    parser.add_argument("--reset-timeout-s", type=float, default=30.0)
    parser.add_argument("--idle-teleop", dest="idle_teleop", action="store_true", default=True)
    parser.add_argument("--no-idle-teleop", dest="idle_teleop", action="store_false")
    parser.add_argument("--print-clamps", action="store_true", help="Print safety clamp notes while teleoperating")
    parser.add_argument(
        "--debug-teleop",
        action="store_true",
        help="Print one compact line per active teleop tick: keys, measured, target, safe, deltas",
    )
    args = parser.parse_args()

    if args.skill_dir is None and not args.skill and not args.no_camera:
        parser.error("provide --skill or --skill-dir, or use --no-camera for the temp movement-only recorder")
    if args.skill and Path(args.skill).is_absolute():
        parser.error("--skill must be a folder name under --skills-root, not an absolute path")
    if args.skill and any(part in {"", ".", ".."} for part in Path(args.skill).parts):
        parser.error("--skill must not contain empty, '.', or '..' path components")
    if args.fps <= 0:
        parser.error("--fps must be > 0")
    if args.camera_fps <= 0:
        parser.error("--camera-fps must be > 0")
    if args.max_joint_delta_deg <= 0 or args.max_gripper_delta <= 0:
        parser.error("action delta limits must be > 0")
    legacy_lift_step = args.keyboard_lift_step_deg
    args.keyboard_elbow_lift_step_deg = (
        args.keyboard_elbow_lift_step_deg
        if args.keyboard_elbow_lift_step_deg is not None
        else legacy_lift_step if legacy_lift_step is not None else KEYBOARD_DEFAULT_ELBOW_LIFT_STEP_DEG
    )
    args.keyboard_shoulder_lift_step_deg = (
        args.keyboard_shoulder_lift_step_deg
        if args.keyboard_shoulder_lift_step_deg is not None
        else legacy_lift_step if legacy_lift_step is not None else KEYBOARD_DEFAULT_SHOULDER_LIFT_STEP_DEG
    )
    legacy_lift_delta = args.keyboard_lift_max_joint_delta_deg
    args.keyboard_elbow_lift_max_joint_delta_deg = (
        args.keyboard_elbow_lift_max_joint_delta_deg
        if args.keyboard_elbow_lift_max_joint_delta_deg is not None
        else legacy_lift_delta if legacy_lift_delta is not None else KEYBOARD_ACTIVE_MAX_ELBOW_LIFT_JOINT_DELTA_DEG
    )
    args.keyboard_shoulder_lift_max_joint_delta_deg = (
        args.keyboard_shoulder_lift_max_joint_delta_deg
        if args.keyboard_shoulder_lift_max_joint_delta_deg is not None
        else legacy_lift_delta if legacy_lift_delta is not None else KEYBOARD_ACTIVE_MAX_SHOULDER_LIFT_JOINT_DELTA_DEG
    )

    if (
        args.keyboard_joint_step_deg <= 0
        or args.keyboard_elbow_lift_step_deg <= 0
        or args.keyboard_shoulder_lift_step_deg <= 0
        or args.keyboard_gripper_step <= 0
    ):
        parser.error("keyboard step sizes must be > 0")
    if args.keyboard_elbow_down_step_deg <= 0:
        parser.error("--keyboard-elbow-down-step-deg must be > 0")
    if args.keyboard_shoulder_down_step_deg <= 0:
        parser.error("--keyboard-shoulder-down-step-deg must be > 0")
    if args.keyboard_max_joint_target_lead_deg <= 0 or args.keyboard_max_gripper_target_lead <= 0:
        parser.error("keyboard target lead limits must be > 0")
    if (
        args.keyboard_elbow_lift_max_joint_delta_deg <= 0
        or args.keyboard_shoulder_lift_max_joint_delta_deg <= 0
        or args.keyboard_gravity_down_max_joint_delta_deg <= 0
    ):
        parser.error("keyboard active delta limits must be > 0")
    if args.reset_max_joint_vel_deg_s <= 0 or args.reset_max_gripper_vel_s <= 0:
        parser.error("reset velocity limits must be > 0")
    if args.reset_timeout_s <= 0:
        parser.error("--reset-timeout-s must be > 0")
    if len(args.video_fourcc) != 4:
        parser.error("--video-fourcc must be exactly four characters")
    if len(args.camera_fourcc) != 4:
        parser.error("--camera-fourcc must be exactly four characters")
    if not args.no_camera and abs(float(args.fps) - float(args.camera_fps)) > 1e-3:
        print(
            "warning: --fps differs from --camera-fps; blocking camera reads can make "
            "the actual episode rate differ from the nominal dataset FPS."
        )
    if not args.dry_run and not args.enable_motor_writes:
        parser.error("hardware mode refuses to run without --enable-motor-writes")
    return args


def resolve_skill_dir(args: argparse.Namespace) -> Path:
    if args.no_camera:
        return args.movement_recording_dir.expanduser().resolve()
    if args.skill_dir is not None:
        return args.skill_dir.expanduser().resolve()
    return (args.skills_root.expanduser() / args.skill).resolve()


def skill_name_from_dir(args: argparse.Namespace, skill_dir: Path) -> str:
    if args.no_camera and not args.skill:
        return skill_dir.name
    return args.skill if args.skill else skill_dir.name


def movement_recording_dir(args: argparse.Namespace) -> Path:
    return args.movement_recording_dir.expanduser().resolve()


def movement_recording_exists(args: argparse.Namespace) -> bool:
    path = movement_recording_dir(args)
    return all((path / name).exists() for name in ("action.npy", "timestamps.npy", "meta.json"))


def atomic_write_json(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    tmp_path.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\n")
    tmp_path.replace(path)


def remove_path(path: Path) -> None:
    if path.is_dir():
        shutil.rmtree(path)
    elif path.exists():
        path.unlink()


def ensure_skill_folder(skill_dir: Path, skill_name: str, prompt: str) -> list[str]:
    skill_dir.mkdir(parents=True, exist_ok=True)
    raw_dir(skill_dir).mkdir(parents=True, exist_ok=True)
    (skill_dir / "lerobot").mkdir(parents=True, exist_ok=True)

    skill_json = skill_dir / "skill.json"
    if not skill_json.exists():
        atomic_write_json(
            skill_json,
            {
                "name": skill_name,
                "created_unix_s": time.time(),
                "raw_format": "xlerobot_skill_raw_v1",
                "robot_type": "xlerobot",
                "joint_order": list(JOINT_ORDER),
                "camera_keys": list(CAMERA_KEYS),
            },
        )

    prompts_path = skill_dir / "prompts.txt"
    if not prompts_path.exists():
        prompts_path.write_text(prompt.strip() + "\n")
    return load_prompts(skill_dir, fallback=prompt)


def raw_dir(skill_dir: Path) -> Path:
    return skill_dir / "raw"


def load_prompts(skill_dir: Path, *, fallback: str) -> list[str]:
    prompts_path = skill_dir / "prompts.txt"
    prompts = []
    if prompts_path.exists():
        prompts = [line.strip() for line in prompts_path.read_text().splitlines() if line.strip()]
    return prompts or [fallback.strip()]


def append_prompt(skill_dir: Path, prompt: str) -> list[str]:
    prompt = prompt.strip()
    prompts = load_prompts(skill_dir, fallback=prompt)
    if prompt and prompt not in prompts:
        with (skill_dir / "prompts.txt").open("a") as f:
            f.write(prompt + "\n")
        prompts.append(prompt)
    return prompts


def start_pose_path(args: argparse.Namespace) -> Path:
    if args.start_pose_file is not None:
        return args.start_pose_file.expanduser()
    if args.dry_run and args.capture_start:
        return movement_recording_dir(args) / "dry_run_start_pose.json"
    return DEFAULT_START_POSE_FILE


def vector_to_joint_dict(values: np.ndarray) -> dict[str, float]:
    values = validate_state(values)
    return {joint: float(values[idx]) for idx, joint in enumerate(JOINT_ORDER)}


def save_start_pose(args: argparse.Namespace, skill_name: str, pose: np.ndarray) -> None:
    pose = validate_state(pose)
    path = start_pose_path(args)
    payload = {
        "skill": skill_name,
        "description": "Operator-approved XLeRobot skill start pose in PI05 12D arm order.",
        "created_unix_s": time.time(),
        "joint_order": list(JOINT_ORDER),
        "pose": vector_to_joint_dict(pose),
    }
    atomic_write_json(path, payload)
    print(f"Saved start pose to {path}")
    print(f"  pose={np.round(pose, 3).tolist()}")


def load_start_pose(args: argparse.Namespace) -> np.ndarray:
    path = start_pose_path(args)
    if not path.exists():
        raise RuntimeError(
            f"Start pose file not found: {path}. Move the arms to the desired pose and run capture-start first."
        )
    data = json.loads(path.read_text())
    pose_data = data.get("pose", data) if isinstance(data, dict) else data
    if isinstance(pose_data, dict):
        missing = [joint for joint in JOINT_ORDER if joint not in pose_data]
        if missing:
            raise ValueError("Start pose file is missing joints: " + ", ".join(missing))
        pose = np.array([float(pose_data[joint]) for joint in JOINT_ORDER], dtype=np.float32)
    else:
        pose = np.asarray(pose_data, dtype=np.float32)
    return validate_state(pose)


def episode_index_from_path(path: Path) -> int | None:
    if not path.name.startswith("episode_"):
        return None
    suffix = path.name.removeprefix("episode_").split(".", 1)[0]
    return int(suffix) if suffix.isdigit() else None


def saved_episode_dirs(skill_dir: Path) -> list[Path]:
    episodes = []
    for path in raw_dir(skill_dir).glob("episode_*"):
        if path.is_dir() and path.name.endswith(".in_progress"):
            continue
        if path.is_dir() and episode_index_from_path(path) is not None:
            episodes.append(path)
    return sorted(episodes, key=lambda p: episode_index_from_path(p) or -1)


def next_episode_index(skill_dir: Path) -> int:
    indices = [episode_index_from_path(path) for path in saved_episode_dirs(skill_dir)]
    return (max(idx for idx in indices if idx is not None) + 1) if indices else 0


def delete_last_episode(skill_dir: Path) -> None:
    episodes = saved_episode_dirs(skill_dir)
    if not episodes:
        print("No saved raw episodes to delete.")
        return
    last = episodes[-1]
    shutil.rmtree(last)
    print(f"Deleted {last}")


class SkillCameraReader:
    def __init__(self, args: argparse.Namespace) -> None:
        self.width = args.camera_width
        self.height = args.camera_height
        self.fps = args.camera_fps
        self.fourcc = args.camera_fourcc
        self.no_camera = args.no_camera
        self.dummy = args.dummy_cameras or args.dry_run
        self.allow_missing = args.allow_missing_cameras
        self.caps: dict[str, cv2.VideoCapture | None] = {}

    def open(self) -> None:
        if self.no_camera:
            print("Camera capture disabled; recording movement data only.")
            return
        if self.dummy:
            print("Using dummy black camera frames.")
            return

        failures = []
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

        for _ in range(3):
            for cap in self.caps.values():
                if cap is not None:
                    cap.read()

        if failures and not self.allow_missing:
            self.close()
            raise RuntimeError("Camera open failed:\n" + "\n".join(f"  {line}" for line in failures))
        if failures:
            print("Camera warnings; missing cameras will use black frames:")
            for failure in failures:
                print(f"  {failure}")

    def read_rgb_frames(self) -> dict[str, np.ndarray]:
        if self.no_camera:
            return {}
        if self.dummy:
            return {label: np.zeros((self.height, self.width, 3), dtype=np.uint8) for label in CAMERA_KEYS}

        frames: dict[str, np.ndarray] = {}
        failures = []
        for label in CAMERA_KEYS:
            cap = self.caps.get(label)
            if cap is None:
                if self.allow_missing:
                    frames[label] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                else:
                    failures.append(f"{label}: not open")
                continue
            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                if self.allow_missing:
                    frames[label] = np.zeros((self.height, self.width, 3), dtype=np.uint8)
                else:
                    failures.append(f"{label}: read failed")
                continue
            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            if frame_rgb.shape[:2] != (self.height, self.width):
                frame_rgb = cv2.resize(frame_rgb, (self.width, self.height), interpolation=cv2.INTER_AREA)
            frames[label] = frame_rgb

        if failures:
            raise RuntimeError("Camera read failed:\n" + "\n".join(f"  {line}" for line in failures))
        return frames

    def close(self) -> None:
        for cap in self.caps.values():
            if cap is not None:
                cap.release()
        self.caps.clear()


class RawEpisodeRecorder:
    def __init__(
        self,
        *,
        skill_dir: Path,
        skill_name: str,
        episode_index: int,
        prompt: str,
        notes: str,
        args: argparse.Namespace,
    ) -> None:
        self.skill_dir = skill_dir
        self.skill_name = skill_name
        self.episode_index = episode_index
        self.prompt = prompt
        self.args = args
        if args.no_camera:
            self.final_dir = args.movement_recording_dir.expanduser().resolve()
            self.tmp_dir = self.final_dir.with_name(self.final_dir.name + ".in_progress")
            self.video_dir: Path | None = None
        else:
            self.tmp_dir = raw_dir(skill_dir) / f"episode_{episode_index:06d}.in_progress"
            self.final_dir = raw_dir(skill_dir) / f"episode_{episode_index:06d}"
            self.video_dir = self.tmp_dir / "videos"
        self.states: list[np.ndarray] = []
        self.actions: list[np.ndarray] = []
        self.timestamps: list[float] = []
        self.created_unix_s = time.time()
        self.notes = notes
        self.writers: dict[str, cv2.VideoWriter] = {}
        self.started_perf_s = time.perf_counter()

    @property
    def num_frames(self) -> int:
        return len(self.timestamps)

    def duration_s(self) -> float:
        if self.num_frames < 2:
            return 0.0
        return max(0.0, float(self.timestamps[-1] - self.timestamps[0]))

    def effective_fps(self) -> float:
        duration = self.duration_s()
        if self.num_frames < 2 or duration <= 0.0:
            return float(self.args.fps)
        return float((self.num_frames - 1) / duration)

    def open(self) -> None:
        if self.args.no_camera:
            if self.tmp_dir.exists():
                remove_path(self.tmp_dir)
            self.tmp_dir.mkdir(parents=True)
            print(f"Recording movement-only episode to {self.final_dir}: {self.prompt!r}")
            return

        if self.tmp_dir.exists() or self.final_dir.exists():
            raise RuntimeError(f"Episode directory already exists: {self.tmp_dir} or {self.final_dir}")
        if self.video_dir is None:
            raise RuntimeError("video_dir is not set")
        self.video_dir.mkdir(parents=True)
        fourcc = cv2.VideoWriter_fourcc(*self.args.video_fourcc)
        for label in CAMERA_KEYS:
            path = self.video_dir / f"{label}.mp4"
            writer = cv2.VideoWriter(str(path), fourcc, self.args.fps, (self.args.camera_width, self.args.camera_height))
            if not writer.isOpened():
                self.close_writers()
                raise RuntimeError(f"Failed to open video writer for {path}")
            self.writers[label] = writer
        print(f"Recording episode {self.episode_index:06d}: {self.prompt!r}")

    def append(self, state: np.ndarray, action: np.ndarray, timestamp: float, frames_rgb: dict[str, np.ndarray] | None) -> None:
        self.states.append(validate_state(state).copy())
        self.actions.append(validate_state(action).copy())
        self.timestamps.append(float(timestamp))

        if self.args.no_camera:
            return
        if frames_rgb is None:
            raise ValueError("Camera frames are required when --no-camera is not set")
        for label in CAMERA_KEYS:
            if label not in frames_rgb:
                raise ValueError(f"Missing frame for camera {label}")
            frame_rgb = frames_rgb[label]
            if frame_rgb.shape[:2] != (self.args.camera_height, self.args.camera_width):
                frame_rgb = cv2.resize(frame_rgb, (self.args.camera_width, self.args.camera_height), interpolation=cv2.INTER_AREA)
            frame_bgr = cv2.cvtColor(frame_rgb.astype(np.uint8, copy=False), cv2.COLOR_RGB2BGR)
            self.writers[label].write(frame_bgr)

    def close_writers(self) -> None:
        for writer in self.writers.values():
            writer.release()
        self.writers.clear()

    def _meta(self) -> dict[str, Any]:
        return {
            "raw_format": "xlerobot_movement_only_v1" if self.args.no_camera else "xlerobot_skill_raw_v1",
            "skill": self.skill_name,
            "episode_index": self.episode_index,
            "prompt": self.prompt,
            "fps": self.args.fps,
            "requested_fps": self.args.fps,
            "effective_fps": self.effective_fps(),
            "duration_s": self.duration_s(),
            "robot_id": self.args.robot_id,
            "use_degrees": True,
            "joint_order": list(JOINT_ORDER),
            "joint_names": list(JOINT_NAMES),
            "camera_keys": [] if self.args.no_camera else list(CAMERA_KEYS),
            "no_camera": self.args.no_camera,
            "camera_width": self.args.camera_width,
            "camera_height": self.args.camera_height,
            "camera_fps": self.args.camera_fps,
            "camera_fourcc": self.args.camera_fourcc,
            "video_fourcc": self.args.video_fourcc,
            "num_frames": self.num_frames,
            "created_unix_s": self.created_unix_s,
            "saved_unix_s": time.time(),
            "notes": self.notes,
        }

    def save(self) -> Path | None:
        self.close_writers()
        if self.num_frames == 0:
            self.discard()
            print("Episode had zero frames; discarded.")
            return None
        np.save(self.tmp_dir / "state.npy", np.asarray(self.states, dtype=np.float32))
        np.save(self.tmp_dir / "action.npy", np.asarray(self.actions, dtype=np.float32))
        np.save(self.tmp_dir / "timestamps.npy", np.asarray(self.timestamps, dtype=np.float64))
        atomic_write_json(self.tmp_dir / "meta.json", self._meta())
        if self.args.no_camera and self.final_dir.exists():
            remove_path(self.final_dir)
        self.tmp_dir.replace(self.final_dir)
        kind = "movement-only episode" if self.args.no_camera else f"episode {self.episode_index:06d}"
        print(f"Saved {kind} with {self.num_frames} frames to {self.final_dir}")
        return self.final_dir

    def discard(self) -> None:
        self.close_writers()
        if self.tmp_dir.exists():
            remove_path(self.tmp_dir)
        print(f"Discarded episode {self.episode_index:06d}")


@dataclass
class PreparedReplay:
    episode_dir: Path
    actions: np.ndarray
    timestamps: np.ndarray


class XboxArmController:
    def __init__(self, kinematics: SO101Kinematics, joint_map: dict[str, str], initial_state: np.ndarray, prefix: str) -> None:
        self.kinematics = kinematics
        self.joint_map = joint_map
        self.prefix = prefix
        self.degree_step = 2.0
        self.xy_step = 0.005
        self.current_x = 0.1629
        self.current_y = 0.1131
        self.pitch = 0.0
        self.gripper_closed = False
        self.target_positions = self._state_to_targets(initial_state)
        self._sync_pitch_reference()
        self.ik_offset_sl, self.ik_offset_ef = self._ik_offsets_from_targets()

    def _state_to_targets(self, state: np.ndarray) -> dict[str, float]:
        state = validate_state(state)
        by_joint = {joint: float(state[idx]) for idx, joint in enumerate(JOINT_ORDER)}
        return {local: by_joint[full] for local, full in self.joint_map.items()}

    def sync_to_state(self, state: np.ndarray) -> None:
        self.target_positions = self._state_to_targets(state)
        self._sync_pitch_reference()
        self.current_x = 0.1629
        self.current_y = 0.1131
        # Re-anchor IK to the measured calibration pose at reset/replay sync.
        self.ik_offset_sl, self.ik_offset_ef = self._ik_offsets_from_targets()

    def accept_safe_target(self, state: np.ndarray) -> None:
        # Keep held targets aligned with the clamped command while preserving pitch.
        self.target_positions = self._state_to_targets(state)

    def _current_xy_ik(self) -> tuple[float, float]:
        shoulder_lift, elbow_flex = self.kinematics.inverse_kinematics(self.current_x, self.current_y)
        return float(shoulder_lift), float(elbow_flex)

    def _ik_offsets_from_targets(self) -> tuple[float, float]:
        ik_sl, ik_ef = self._current_xy_ik()
        return (
            self.target_positions["shoulder_lift"] - ik_sl,
            self.target_positions["elbow_flex"] - ik_ef,
        )

    def _sync_pitch_reference(self) -> None:
        self.pitch = (
            self.target_positions["wrist_flex"]
            + self.target_positions["shoulder_lift"]
            + self.target_positions["elbow_flex"]
        )

    def target_from_input(self, current_state: np.ndarray, key_state: dict[str, bool]) -> tuple[dict[str, float], bool]:
        validate_state(current_state)
        target_positions = dict(self.target_positions)
        pitch = self.pitch
        input_active = False
        pose_changed = False

        if key_state.get("shoulder_pan+"):
            target_positions["shoulder_pan"] += self.degree_step
            input_active = True
        if key_state.get("shoulder_pan-"):
            target_positions["shoulder_pan"] -= self.degree_step
            input_active = True
        if key_state.get("wrist_roll+"):
            target_positions["wrist_roll"] += self.degree_step
            input_active = True
        if key_state.get("wrist_roll-"):
            target_positions["wrist_roll"] -= self.degree_step
            input_active = True

        if key_state.get("gripper+"):
            target_positions["gripper"] = 2.0
            self.gripper_closed = True
            input_active = True
        elif self.gripper_closed:
            target_positions["gripper"] = 90.0
            self.gripper_closed = False
            input_active = True

        if key_state.get("pitch+"):
            pitch += self.degree_step
            pose_changed = True
            input_active = True
        if key_state.get("pitch-"):
            pitch -= self.degree_step
            pose_changed = True
            input_active = True

        moved_xy = False
        if key_state.get("x+"):
            self.current_x += self.xy_step
            moved_xy = True
            input_active = True
        if key_state.get("x-"):
            self.current_x -= self.xy_step
            moved_xy = True
            input_active = True
        if key_state.get("y+"):
            self.current_y += self.xy_step
            moved_xy = True
            input_active = True
        if key_state.get("y-"):
            self.current_y -= self.xy_step
            moved_xy = True
            input_active = True
        if moved_xy:
            shoulder_lift, elbow_flex = self._current_xy_ik()
            target_positions["shoulder_lift"] = shoulder_lift + self.ik_offset_sl
            target_positions["elbow_flex"] = elbow_flex + self.ik_offset_ef
            pose_changed = True

        if pose_changed:
            target_positions["wrist_flex"] = -target_positions["shoulder_lift"] - target_positions["elbow_flex"] + pitch

        if input_active:
            self.target_positions = target_positions
            self.pitch = pitch
        return {full_joint: target_positions[local] for local, full_joint in self.joint_map.items()}, input_active


class KeyboardJointArmController:
    def __init__(
        self,
        joint_map: dict[str, str],
        initial_state: np.ndarray,
        *,
        joint_step_deg: float,
        elbow_lift_step_deg: float,
        shoulder_lift_step_deg: float,
        gripper_step: float,
        elbow_down_step_deg: float,
        shoulder_down_step_deg: float,
    ) -> None:
        self.joint_map = joint_map
        self.joint_step_deg = float(joint_step_deg)
        self.elbow_lift_step_deg = float(elbow_lift_step_deg)
        self.shoulder_lift_step_deg = float(shoulder_lift_step_deg)
        self.gripper_step = float(gripper_step)
        self.elbow_down_step_deg = float(elbow_down_step_deg)
        self.shoulder_down_step_deg = float(shoulder_down_step_deg)
        self.shoulder_lift_sign = 1.0 if joint_map["shoulder_lift"].startswith("left_arm_") else -1.0
        self.target_positions = self._state_to_targets(initial_state)
        self.last_active_locals: set[str] = set()

    def _state_to_targets(self, state: np.ndarray) -> dict[str, float]:
        state = validate_state(state)
        by_joint = {joint: float(state[idx]) for idx, joint in enumerate(JOINT_ORDER)}
        return {local: by_joint[full] for local, full in self.joint_map.items()}

    def sync_to_state(self, state: np.ndarray) -> None:
        self.target_positions = self._state_to_targets(state)

    def accept_safe_target(self, state: np.ndarray) -> None:
        self.target_positions = self._state_to_targets(state)

    def accept_safe_target_for_active_joints(self, state: np.ndarray) -> None:
        safe_targets = self._state_to_targets(state)
        for local in self.last_active_locals:
            self.target_positions[local] = safe_targets[local]

    def clip_to_limits(self, limits: dict[str, tuple[float, float]]) -> None:
        for local, full in self.joint_map.items():
            lo, hi = limits[full]
            self.target_positions[local] = float(np.clip(self.target_positions[local], lo, hi))

    def cap_active_targets_to_measured(
        self,
        state: np.ndarray,
        limits: dict[str, tuple[float, float]],
        *,
        max_joint_lead: float,
        max_gripper_lead: float,
    ) -> None:
        state = validate_state(state)
        by_joint = {joint: float(state[idx]) for idx, joint in enumerate(JOINT_ORDER)}
        for local in self.last_active_locals:
            full = self.joint_map[local]
            lo, hi = limits[full]
            max_lead = max_gripper_lead if full.endswith("gripper") else max_joint_lead
            measured = by_joint[full]
            lo = max(lo, measured - max_lead)
            hi = min(hi, measured + max_lead)
            self.target_positions[local] = float(np.clip(self.target_positions[local], lo, hi))

    def active_full_joints(self) -> set[str]:
        return {self.joint_map[local] for local in self.last_active_locals}

    def target_dict(self) -> dict[str, float]:
        return {full_joint: self.target_positions[local] for local, full_joint in self.joint_map.items()}

    def target_from_input(self, current_state: np.ndarray, key_state: dict[str, bool]) -> tuple[dict[str, float], bool]:
        validate_state(current_state)
        target_positions = dict(self.target_positions)
        deltas = dict.fromkeys(target_positions, 0.0)
        active_locals: set[str] = set()

        shoulder_plus_delta = (
            self.shoulder_lift_step_deg if self.shoulder_lift_sign > 0 else self.shoulder_down_step_deg
        )
        shoulder_minus_delta = (
            -self.shoulder_down_step_deg if self.shoulder_lift_sign > 0 else -self.shoulder_lift_step_deg
        )
        joint_actions = (
            ("shoulder_pan+", "shoulder_pan", self.joint_step_deg),
            ("shoulder_pan-", "shoulder_pan", -self.joint_step_deg),
            ("shoulder_lift+", "shoulder_lift", shoulder_plus_delta),
            ("shoulder_lift-", "shoulder_lift", shoulder_minus_delta),
            ("elbow_flex+", "elbow_flex", self.elbow_down_step_deg),
            ("elbow_flex-", "elbow_flex", -self.elbow_lift_step_deg),
            ("wrist_flex+", "wrist_flex", self.joint_step_deg),
            ("wrist_flex-", "wrist_flex", -self.joint_step_deg),
            ("wrist_roll+", "wrist_roll", self.joint_step_deg),
            ("wrist_roll-", "wrist_roll", -self.joint_step_deg),
            ("gripper+", "gripper", self.gripper_step),
            ("gripper-", "gripper", -self.gripper_step),
        )
        for action, joint, delta in joint_actions:
            if key_state.get(action):
                deltas[joint] += delta
                active_locals.add(joint)

        input_active = bool(active_locals)
        for joint in active_locals:
            target_positions[joint] = target_positions[joint] + deltas[joint]

        if input_active:
            self.target_positions = target_positions
        self.last_active_locals = active_locals
        return self.target_dict(), input_active


@dataclass
class RuntimeState:
    args: argparse.Namespace
    skill_dir: Path
    skill_name: str
    prompts: list[str]
    prompt_index: int
    current_prompt: str
    pending_notes: str = ""
    recorder: RawEpisodeRecorder | None = None
    prepared_replay: PreparedReplay | None = None
    replaying: bool = False
    running: bool = True
    saved_this_run: int = 0
    dry_state: np.ndarray | None = None
    control_mode: bool = False


def read_controller_snapshot(joystick: pygame.joystick.Joystick) -> ControllerSnapshot:
    pygame.event.pump()
    axes = [float(joystick.get_axis(i)) for i in range(joystick.get_numaxes())]
    buttons = [int(joystick.get_button(i)) for i in range(joystick.get_numbuttons())]
    hat = joystick.get_hat(0) if joystick.get_numhats() > 0 else (0, 0)
    return ControllerSnapshot(axes=axes, buttons=buttons, hat=hat)


def axis(snapshot: ControllerSnapshot, index: int) -> float:
    return snapshot.axes[index] if len(snapshot.axes) > index else 0.0


def button(snapshot: ControllerSnapshot, index: int) -> bool:
    return bool(snapshot.buttons[index]) if len(snapshot.buttons) > index else False


def get_xbox_key_state(snapshot: ControllerSnapshot, keymap: dict[str, str]) -> dict[str, bool]:
    left_stick_pressed = button(snapshot, LEFT_STICK_BUTTON)
    right_stick_pressed = button(snapshot, RIGHT_STICK_BUTTON)
    lb_pressed = button(snapshot, LB_BUTTON)
    rb_pressed = button(snapshot, RB_BUTTON)
    state: dict[str, bool] = {}

    for action, control in keymap.items():
        if control == "left_trigger":
            state[action] = axis(snapshot, LEFT_TRIGGER_AXIS) > TRIGGER_THRESHOLD
        elif control == "right_trigger":
            state[action] = axis(snapshot, RIGHT_TRIGGER_AXIS) > TRIGGER_THRESHOLD
        elif control == "left_stick_up":
            state[action] = (not left_stick_pressed) and (not lb_pressed) and axis(snapshot, LEFT_STICK_Y_AXIS) < -AXIS_DEADZONE
        elif control == "left_stick_down":
            state[action] = (not left_stick_pressed) and (not lb_pressed) and axis(snapshot, LEFT_STICK_Y_AXIS) > AXIS_DEADZONE
        elif control == "left_stick_left":
            state[action] = (not left_stick_pressed) and (not lb_pressed) and axis(snapshot, LEFT_STICK_X_AXIS) < -AXIS_DEADZONE
        elif control == "left_stick_right":
            state[action] = (not left_stick_pressed) and (not lb_pressed) and axis(snapshot, LEFT_STICK_X_AXIS) > AXIS_DEADZONE
        elif control == "right_stick_up":
            state[action] = (not right_stick_pressed) and (not rb_pressed) and axis(snapshot, RIGHT_STICK_Y_AXIS) < -AXIS_DEADZONE
        elif control == "right_stick_down":
            state[action] = (not right_stick_pressed) and (not rb_pressed) and axis(snapshot, RIGHT_STICK_Y_AXIS) > AXIS_DEADZONE
        elif control == "right_stick_left":
            state[action] = (not right_stick_pressed) and (not rb_pressed) and axis(snapshot, RIGHT_STICK_X_AXIS) < -AXIS_DEADZONE
        elif control == "right_stick_right":
            state[action] = (not right_stick_pressed) and (not rb_pressed) and axis(snapshot, RIGHT_STICK_X_AXIS) > AXIS_DEADZONE
        elif control == "left_stick_pressed_right":
            state[action] = left_stick_pressed and (not lb_pressed) and axis(snapshot, LEFT_STICK_X_AXIS) > AXIS_DEADZONE
        elif control == "left_stick_pressed_left":
            state[action] = left_stick_pressed and (not lb_pressed) and axis(snapshot, LEFT_STICK_X_AXIS) < -AXIS_DEADZONE
        elif control == "right_stick_pressed_right":
            state[action] = right_stick_pressed and (not rb_pressed) and axis(snapshot, RIGHT_STICK_X_AXIS) > AXIS_DEADZONE
        elif control == "right_stick_pressed_left":
            state[action] = right_stick_pressed and (not rb_pressed) and axis(snapshot, RIGHT_STICK_X_AXIS) < -AXIS_DEADZONE
        elif control == "lb_up":
            state[action] = lb_pressed and axis(snapshot, LEFT_STICK_Y_AXIS) < -AXIS_DEADZONE
        elif control == "lb_down":
            state[action] = lb_pressed and axis(snapshot, LEFT_STICK_Y_AXIS) > AXIS_DEADZONE
        elif control == "lb_right":
            state[action] = lb_pressed and axis(snapshot, LEFT_STICK_X_AXIS) > AXIS_DEADZONE
        elif control == "lb_left":
            state[action] = lb_pressed and axis(snapshot, LEFT_STICK_X_AXIS) < -AXIS_DEADZONE
        elif control == "rb_up":
            state[action] = rb_pressed and axis(snapshot, RIGHT_STICK_Y_AXIS) < -AXIS_DEADZONE
        elif control == "rb_down":
            state[action] = rb_pressed and axis(snapshot, RIGHT_STICK_Y_AXIS) > AXIS_DEADZONE
        elif control == "rb_right":
            state[action] = rb_pressed and axis(snapshot, RIGHT_STICK_X_AXIS) > AXIS_DEADZONE
        elif control == "rb_left":
            state[action] = rb_pressed and axis(snapshot, RIGHT_STICK_X_AXIS) < -AXIS_DEADZONE
        else:
            state[action] = False
    return state


def evdev_key_code(name: str) -> int | None:
    if evdev is None:
        return None
    return evdev.ecodes.ecodes.get(name)


def evdev_key_name(code: int) -> str:
    if evdev is None:
        return str(code)
    name = evdev.ecodes.KEY.get(code, str(code))
    if isinstance(name, list):
        return name[0]
    return str(name)


def keyboard_required_codes() -> set[int]:
    return {code for code in (evdev_key_code(name) for name in KEYBOARD_REQUIRED_KEYS) if code is not None}


def keyboard_action_codes() -> set[int]:
    names: set[str] = set()
    for keymap in (KEYBOARD_LEFT_KEYMAP, KEYBOARD_RIGHT_KEYMAP):
        for keys in keymap.values():
            names.update(keys)
    return {code for code in (evdev_key_code(name) for name in names) if code is not None}


class EvdevKeyboardTeleop:
    def __init__(self, devices: list[Any]) -> None:
        self.devices = devices
        self.pressed: set[str] = set()
        self.press_order: dict[str, int] = {}
        self._event_counter = 0

    @classmethod
    def open(cls, device_paths: list[Path]) -> "EvdevKeyboardTeleop":
        if evdev is None:
            raise RuntimeError("evdev is not installed; install python-evdev or use --teleop xbox/none")

        devices = []
        failures = []
        if device_paths:
            for path in device_paths:
                try:
                    devices.append(evdev.InputDevice(str(path.expanduser())))
                except OSError as exc:
                    failures.append(f"{path}: {exc}")
        else:
            required = keyboard_required_codes()
            action_codes = keyboard_action_codes()
            for path in sorted(evdev.list_devices()):
                try:
                    device = evdev.InputDevice(path)
                    key_codes = set(device.capabilities().get(evdev.ecodes.EV_KEY, []))
                    if required <= key_codes or bool(action_codes & key_codes):
                        devices.append(device)
                    else:
                        device.close()
                except OSError as exc:
                    failures.append(f"{path}: {exc}")

        if not devices:
            details = (" Failures: " + "; ".join(failures)) if failures else ""
            raise RuntimeError(
                "No evdev keyboard device found. Use --keyboard-device /dev/input/eventN "
                "or check input-device permissions." + details
            )

        for device in devices:
            print(f"Using keyboard teleop device: {device.path} ({device.name})")
        return cls(devices)

    @property
    def device_name(self) -> str:
        return ", ".join(f"{device.path}:{device.name}" for device in self.devices)

    def close(self) -> None:
        for device in self.devices:
            try:
                device.close()
            except OSError:
                pass
        self.devices.clear()
        self.pressed.clear()

    def poll(self) -> KeyboardEvents:
        events = KeyboardEvents()
        if not self.devices:
            return events

        readable, _, _ = select.select(self.devices, [], [], 0)
        for device in readable:
            try:
                device_events = device.read()
            except OSError as exc:
                print(f"warning: keyboard device {device.path} read failed: {exc}")
                try:
                    device.close()
                except OSError:
                    pass
                self.devices.remove(device)
                continue

            for event in device_events:
                if event.type != evdev.ecodes.EV_KEY:
                    continue
                key_name = evdev_key_name(event.code)
                if event.value == 0:
                    self.pressed.discard(key_name)
                    self.press_order.pop(key_name, None)
                    continue
                self.pressed.add(key_name)
                if event.value == 1:
                    self._event_counter += 1
                    self.press_order[key_name] = self._event_counter
                    if key_name == "KEY_TAB":
                        events.toggle_control_mode = True
                    elif key_name == "KEY_ESC":
                        events.force_text_mode = True
        return events

    def key_state(self, keymap: dict[str, tuple[str, ...]]) -> dict[str, bool]:
        state = {action: any(key in self.pressed for key in keys) for action, keys in keymap.items()}
        for positive, negative in (
            ("shoulder_pan+", "shoulder_pan-"),
            ("shoulder_lift+", "shoulder_lift-"),
            ("elbow_flex+", "elbow_flex-"),
            ("wrist_flex+", "wrist_flex-"),
            ("wrist_roll+", "wrist_roll-"),
            ("gripper+", "gripper-"),
        ):
            if not (state.get(positive) and state.get(negative)):
                continue
            positive_order = self._latest_action_order(keymap[positive])
            negative_order = self._latest_action_order(keymap[negative])
            if positive_order > negative_order:
                state[negative] = False
            elif negative_order > positive_order:
                state[positive] = False
            else:
                state[positive] = False
                state[negative] = False
        return state

    def _latest_action_order(self, keys: tuple[str, ...]) -> int:
        return max((self.press_order.get(key, 0) for key in keys if key in self.pressed), default=0)


def print_help() -> None:
    print("Commands:")
    print("  help                    show commands")
    print("  status                  show skill, prompt, episode count, recording state")
    print("  prompt TEXT             set prompt for the next episode")
    print("  show                    show current prompt")
    print("  capture-start           save current 12D arm pose as skill start pose")
    print("  reset                   move both arms to skill start pose")
    print("  start                   begin recording a new episode")
    print("  stop                    stop and save current episode")
    print("  discard                 stop and delete current in-progress episode")
    print("  prepare replay [N]      load latest or episode N, then move arms to start pose")
    print("  start replay            replay the prepared episode's recorded commands")
    print("  delete-last             delete the latest saved raw episode")
    print("  notes TEXT              add a note to current or next episode metadata")
    print("  quit                    stop safely and exit")
    print("Keyboard teleop: starts in TEXT MODE; press Tab for direct joint arm control, Tab/Esc returns to commands")
    print("  left arm: q/e pan, w shoulder lift, s shoulder down, a elbow down, d elbow lift, z/x wrist flex, r/f wrist roll, t/g gripper")
    print("  right arm: 7/9 pan, 8 shoulder down, 2 shoulder lift, 4 elbow down, 6 elbow lift, 1/3 wrist flex, slash/asterisk wrist roll, +/- gripper")
    print("Recorder lifecycle commands remain terminal-only. Use --teleop xbox to use the old Xbox backend.")
    print("With --no-camera, recordings are movement-only and replace the configured temp recording directory.")


def print_status(runtime: RuntimeState, teleop_device_name: str | None) -> None:
    print(f"skill: {runtime.skill_name}")
    if runtime.args.no_camera:
        print(f"movement_recording_dir: {movement_recording_dir(runtime.args)} exists={movement_recording_exists(runtime.args)}")
    else:
        print(f"skill_dir: {runtime.skill_dir}")
    print(f"prompt: {runtime.current_prompt}")
    if not runtime.args.no_camera:
        print(f"saved_raw_episodes: {len(saved_episode_dirs(runtime.skill_dir))}")
    print(f"recording: {runtime.recorder is not None}")
    if runtime.recorder is not None:
        print(f"current_episode: {runtime.recorder.episode_index:06d}, frames={runtime.recorder.num_frames}")
    if runtime.prepared_replay is not None:
        print(
            f"prepared_replay: {runtime.prepared_replay.episode_dir.name}, "
            f"commands={runtime.prepared_replay.actions.shape[0]}"
        )
    print(f"replaying: {runtime.replaying}")
    print(f"start_pose: {start_pose_path(runtime.args)} exists={start_pose_path(runtime.args).exists()}")
    print(f"teleop: {runtime.args.teleop}")
    print(f"teleop_device: {teleop_device_name or 'none'}")
    if runtime.args.teleop == "keyboard":
        print(f"keyboard_mode: {'control' if runtime.control_mode else 'text'}")
    if runtime.pending_notes:
        print(f"pending_notes: {runtime.pending_notes}")


def command_base_stop(robot: Any | None) -> None:
    if robot is None or not robot.bus_right_base.is_connected:
        return
    robot.bus_right_base.sync_write("Goal_Velocity", dict.fromkeys(robot.base_motors, 0), normalize=False, num_retry=2)


def current_state(runtime: RuntimeState, robot: Any | None) -> np.ndarray:
    if runtime.args.dry_run:
        if runtime.dry_state is None:
            runtime.dry_state = np.zeros((len(JOINT_ORDER),), dtype=np.float32)
            runtime.dry_state[5] = 90.0
            runtime.dry_state[11] = 90.0
        return runtime.dry_state.copy()
    if robot is None:
        raise RuntimeError("Robot is not initialized")
    return read_robot_state(robot)


def dry_limits() -> dict[str, tuple[float, float]]:
    return {joint: ((0.0, 100.0) if joint.endswith("gripper") else (-180.0, 180.0)) for joint in JOINT_ORDER}


def clip_state_to_limits(state: np.ndarray, limits: dict[str, tuple[float, float]]) -> np.ndarray:
    return np.array(
        [float(np.clip(state[idx], *limits[joint])) for idx, joint in enumerate(JOINT_ORDER)],
        dtype=np.float32,
    )


def is_keyboard_gravity_assisted_joint(joint: str) -> bool:
    return joint.endswith(KEYBOARD_GRAVITY_ASSISTED_JOINT_SUFFIXES)


def is_keyboard_gravity_assisted_delta(joint: str, delta: float) -> bool:
    if joint.endswith("elbow_flex"):
        return delta > 0
    if joint.endswith("shoulder_lift"):
        lift_sign = 1.0 if joint.startswith("left_arm_") else -1.0
        return delta * lift_sign < 0
    return False


def keyboard_lift_max_delta(joint: str, elbow_max_delta: float, shoulder_max_delta: float) -> float:
    if joint.endswith("shoulder_lift"):
        return shoulder_max_delta
    if joint.endswith("elbow_flex"):
        return elbow_max_delta
    return KEYBOARD_ACTIVE_MAX_JOINT_DELTA_DEG


def clamp_teleop_target(
    target: np.ndarray,
    current: np.ndarray,
    limits: dict[str, tuple[float, float]],
    *,
    max_joint_delta: float,
    max_gripper_delta: float,
    keyboard_active_joints: set[str],
    keyboard_elbow_lift_max_joint_delta: float,
    keyboard_shoulder_lift_max_joint_delta: float,
    keyboard_gravity_down_max_joint_delta: float,
) -> tuple[np.ndarray, list[str]]:
    target = validate_state(target)
    current = validate_state(current)
    safe = np.empty_like(target)
    notes: list[str] = []

    for idx, joint in enumerate(JOINT_ORDER):
        lo, hi = limits[joint]
        requested = float(target[idx])
        clamped = float(np.clip(requested, lo, hi))
        requested_delta = clamped - float(current[idx])
        if joint.endswith("gripper"):
            max_delta = max_gripper_delta
        elif joint in keyboard_active_joints:
            if is_keyboard_gravity_assisted_joint(joint) and is_keyboard_gravity_assisted_delta(joint, requested_delta):
                max_delta = min(max_joint_delta, keyboard_gravity_down_max_joint_delta)
            elif is_keyboard_gravity_assisted_joint(joint) and abs(requested_delta) > 1e-6:
                max_delta = max(
                    max_joint_delta,
                    keyboard_lift_max_delta(
                        joint,
                        keyboard_elbow_lift_max_joint_delta,
                        keyboard_shoulder_lift_max_joint_delta,
                    ),
                )
            else:
                max_delta = max(max_joint_delta, KEYBOARD_ACTIVE_MAX_JOINT_DELTA_DEG)
        else:
            max_delta = max_joint_delta
        limited = float(np.clip(clamped, float(current[idx]) - max_delta, float(current[idx]) + max_delta))
        safe[idx] = limited

        if abs(clamped - requested) > 1e-4:
            notes.append(f"{joint}: clamp {requested:.3f}->{clamped:.3f}")
        if abs(limited - clamped) > 1e-4:
            notes.append(f"{joint}: delta {clamped:.3f}->{limited:.3f}")

    return safe, notes


def sync_controllers(
    controllers: list[Any],
    state: np.ndarray,
    limits: dict[str, tuple[float, float]] | None = None,
) -> None:
    # Anchor controller-held targets inside physical limits.
    clipped = clip_state_to_limits(state, limits) if limits is not None else state
    for controller in controllers:
        controller.sync_to_state(clipped)


def clipped_start_pose(runtime: RuntimeState, limits: dict[str, tuple[float, float]]) -> np.ndarray:
    target = load_start_pose(runtime.args)
    return np.array([np.clip(target[idx], *limits[joint]) for idx, joint in enumerate(JOINT_ORDER)], dtype=np.float32)


def reset_tolerances(runtime: RuntimeState) -> np.ndarray:
    return np.array(
        [
            runtime.args.reset_tolerance_gripper if joint.endswith("gripper") else runtime.args.reset_tolerance_deg
            for joint in JOINT_ORDER
        ],
        dtype=np.float32,
    )


def max_start_pose_errors(state: np.ndarray, target: np.ndarray) -> tuple[float, float]:
    errors = np.abs(validate_state(target) - validate_state(state))
    joint_errors = [float(errors[idx]) for idx, joint in enumerate(JOINT_ORDER) if not joint.endswith("gripper")]
    gripper_errors = [float(errors[idx]) for idx, joint in enumerate(JOINT_ORDER) if joint.endswith("gripper")]
    return max(joint_errors), max(gripper_errors)


def resolve_replay_episode_dir(args: argparse.Namespace, skill_dir: Path, selector: str | None) -> Path:
    selector = (selector or "latest").strip()
    if args.no_camera:
        movement_dir = movement_recording_dir(args)
        if selector in {"", "latest", "last", "0", "000000"}:
            return movement_dir
        path = Path(selector).expanduser()
        return path if path.is_absolute() else movement_dir.parent / path

    if selector in {"", "latest", "last"}:
        episodes = saved_episode_dirs(skill_dir)
        if not episodes:
            raise RuntimeError(f"No saved raw episodes under {raw_dir(skill_dir)}")
        return episodes[-1]
    if selector.isdigit():
        return raw_dir(skill_dir) / f"episode_{int(selector):06d}"
    path = Path(selector).expanduser()
    return path if path.is_absolute() else raw_dir(skill_dir) / path


def load_replay_episode(args: argparse.Namespace, skill_dir: Path, selector: str | None) -> PreparedReplay:
    episode_dir = resolve_replay_episode_dir(args, skill_dir, selector)
    if not episode_dir.is_dir():
        raise RuntimeError(f"Replay episode not found: {episode_dir}")

    action_path = episode_dir / "action.npy"
    timestamps_path = episode_dir / "timestamps.npy"
    missing = [str(path) for path in (action_path, timestamps_path) if not path.exists()]
    if missing:
        raise RuntimeError("Replay episode is missing files: " + ", ".join(missing))

    actions = np.asarray(np.load(action_path), dtype=np.float32)
    timestamps = np.asarray(np.load(timestamps_path), dtype=np.float64)
    if actions.ndim != 2 or actions.shape[1] != len(JOINT_ORDER):
        raise ValueError(f"{action_path}: expected shape (N, {len(JOINT_ORDER)}), got {actions.shape}")
    if actions.shape[0] == 0:
        raise ValueError(f"{action_path}: replay episode has zero actions")
    if timestamps.shape != (actions.shape[0],):
        raise ValueError(f"{timestamps_path}: expected shape ({actions.shape[0]},), got {timestamps.shape}")
    if not np.all(np.isfinite(actions)) or not np.all(np.isfinite(timestamps)):
        raise ValueError(f"{episode_dir}: replay arrays contain non-finite values")
    if np.any(np.diff(timestamps) < -1e-6):
        raise ValueError(f"{timestamps_path}: timestamps must be non-decreasing")

    state_path = episode_dir / "state.npy"
    if state_path.exists():
        states = np.load(state_path, mmap_mode="r")
        if states.shape != actions.shape:
            raise ValueError(f"{state_path}: shape {states.shape} does not match action shape {actions.shape}")

    meta_path = episode_dir / "meta.json"
    if meta_path.exists():
        meta = json.loads(meta_path.read_text())
        if tuple(meta.get("joint_order", JOINT_ORDER)) != JOINT_ORDER:
            raise ValueError(f"{meta_path}: joint_order does not match PI05 JOINT_ORDER")
        if "num_frames" in meta and int(meta["num_frames"]) != actions.shape[0]:
            raise ValueError(f"{meta_path}: num_frames does not match action count {actions.shape[0]}")

    return PreparedReplay(episode_dir=episode_dir, actions=actions, timestamps=timestamps)


def validate_replay_actions_within_limits(
    actions: np.ndarray,
    limits: dict[str, tuple[float, float]],
    episode_dir: Path,
) -> None:
    violations = []
    margin = 1e-3
    for idx, joint in enumerate(JOINT_ORDER):
        lo, hi = limits[joint]
        observed_lo = float(np.min(actions[:, idx]))
        observed_hi = float(np.max(actions[:, idx]))
        if observed_lo < lo - margin or observed_hi > hi + margin:
            violations.append(f"{joint}: [{observed_lo:.3f}, {observed_hi:.3f}] outside [{lo:.3f}, {hi:.3f}]")
    if violations:
        raise RuntimeError(
            f"Refusing replay because {episode_dir} has commands outside current limits:\n"
            + "\n".join(f"  {line}" for line in violations)
        )


def assert_at_start_pose(runtime: RuntimeState, robot: Any | None, limits: dict[str, tuple[float, float]]) -> None:
    target = clipped_start_pose(runtime, limits)
    state = current_state(runtime, robot)
    errors = np.abs(target - state)
    tolerances = reset_tolerances(runtime)
    if bool(np.all(errors <= tolerances)):
        return

    max_joint_error, max_gripper_error = max_start_pose_errors(state, target)
    raise RuntimeError(
        "Current pose is not at the saved start pose. Run 'prepare replay' again. "
        f"max_joint_error={max_joint_error:.2f}, max_gripper_error={max_gripper_error:.2f}"
    )


def prepare_replay(
    runtime: RuntimeState,
    robot: Any | None,
    limits: dict[str, tuple[float, float]],
    controllers: list[Any],
    selector: str | None,
) -> None:
    if runtime.recorder is not None:
        print("Refusing replay prepare while recording. Stop or discard first.")
        return
    replay = load_replay_episode(runtime.args, runtime.skill_dir, selector)
    validate_replay_actions_within_limits(replay.actions, limits, replay.episode_dir)
    move_to_start_pose(runtime, robot, limits, controllers, require_measured=True)
    assert_at_start_pose(runtime, robot, limits)
    runtime.prepared_replay = replay
    duration = float(replay.timestamps[-1] - replay.timestamps[0]) if replay.timestamps.shape[0] > 1 else 0.0
    print(f"Prepared replay {replay.episode_dir.name}: {replay.actions.shape[0]} commands, duration={duration:.2f}s")


def start_replay(
    runtime: RuntimeState,
    robot: Any | None,
    limits: dict[str, tuple[float, float]],
    controllers: list[Any],
) -> None:
    if runtime.recorder is not None:
        print("Refusing replay while recording. Stop or discard first.")
        return
    if runtime.prepared_replay is None:
        print("No replay prepared. Run 'prepare replay' first.")
        return

    replay = runtime.prepared_replay
    assert_at_start_pose(runtime, robot, limits)
    validate_replay_actions_within_limits(replay.actions, limits, replay.episode_dir)
    command_base_stop(robot)

    first_timestamp = float(replay.timestamps[0])
    start_perf = time.perf_counter()
    runtime.replaying = True
    print(f"Starting replay {replay.episode_dir.name}: {replay.actions.shape[0]} commands")
    try:
        for idx, action in enumerate(replay.actions):
            if runtime.args.stop_file.exists():
                raise RuntimeError(f"Stop file exists: {runtime.args.stop_file}")
            target_time = start_perf + max(0.0, float(replay.timestamps[idx]) - first_timestamp)
            sleep_until(target_time)
            if runtime.args.dry_run:
                runtime.dry_state = action.copy()
            else:
                if robot is None:
                    raise RuntimeError("Robot is not initialized")
                write_arm_goal_positions(robot, action)
    finally:
        runtime.replaying = False
        runtime.prepared_replay = None
        state = current_state(runtime, robot)
        sync_controllers(controllers, state, limits)
        command_base_stop(robot)
    print(f"Replay complete: {replay.episode_dir.name}")


def start_recording(runtime: RuntimeState) -> None:
    if runtime.recorder is not None:
        print("Already recording.")
        return
    runtime.prepared_replay = None
    episode_index = 0 if runtime.args.no_camera else next_episode_index(runtime.skill_dir)
    recorder = RawEpisodeRecorder(
        skill_dir=runtime.skill_dir,
        skill_name=runtime.skill_name,
        episode_index=episode_index,
        prompt=runtime.current_prompt,
        notes=runtime.pending_notes,
        args=runtime.args,
    )
    recorder.open()
    runtime.pending_notes = ""
    runtime.recorder = recorder


def stop_recording(runtime: RuntimeState, robot: Any | None) -> None:
    if runtime.recorder is None:
        print("Not recording.")
        return
    saved_path = runtime.recorder.save()
    runtime.recorder = None
    command_base_stop(robot)
    if saved_path is not None:
        runtime.saved_this_run += 1
        if runtime.args.episode_limit and runtime.saved_this_run >= runtime.args.episode_limit:
            print(f"Episode limit reached: {runtime.args.episode_limit}")
            runtime.running = False


def discard_recording(runtime: RuntimeState, robot: Any | None) -> None:
    if runtime.recorder is None:
        print("Not recording.")
        return
    runtime.recorder.discard()
    runtime.recorder = None
    command_base_stop(robot)


def move_to_start_pose(
    runtime: RuntimeState,
    robot: Any | None,
    limits: dict[str, tuple[float, float]],
    controllers: list[Any],
    *,
    require_measured: bool = False,
) -> None:
    if runtime.recorder is not None:
        print("Refusing reset while recording. Stop or discard first.")
        return
    target = clipped_start_pose(runtime, limits)

    if runtime.args.dry_run:
        runtime.dry_state = target.copy()
        sync_controllers(controllers, target, limits)
        print("Dry-run reset complete.")
        return

    if robot is None:
        raise RuntimeError("Robot is not initialized")

    sync_controllers(controllers, target, limits)
    dt = 1.0 / runtime.args.fps
    max_steps = np.array(
        [
            runtime.args.reset_max_gripper_vel_s * dt if joint.endswith("gripper") else runtime.args.reset_max_joint_vel_deg_s * dt
            for joint in JOINT_ORDER
        ],
        dtype=np.float32,
    )
    max_leads = np.array(
        [
            runtime.args.reset_max_gripper_lead if joint.endswith("gripper") else runtime.args.reset_max_joint_lead_deg
            for joint in JOINT_ORDER
        ],
        dtype=np.float32,
    )
    tolerances = reset_tolerances(runtime)
    lows = np.array([limits[joint][0] for joint in JOINT_ORDER], dtype=np.float32)
    highs = np.array([limits[joint][1] for joint in JOINT_ORDER], dtype=np.float32)
    deadline = time.perf_counter() + runtime.args.reset_timeout_s
    command = current_state(runtime, robot)
    next_tick = time.perf_counter()
    print("Moving arms to skill start pose...")
    while True:
        if runtime.args.stop_file.exists():
            raise RuntimeError(f"Stop file exists: {runtime.args.stop_file}")
        measured = current_state(runtime, robot)
        error = target - measured
        measured_reached = bool(np.all(np.abs(error) <= tolerances))
        if measured_reached:
            sync_controllers(controllers, measured, limits)
            print("Reached skill start pose.")
            return
        now = time.perf_counter()
        if now > deadline:
            max_joint_error, max_gripper_error = max_start_pose_errors(measured, target)
            raise RuntimeError(
                "Timed out moving to skill start pose "
                f"(max_joint_error={max_joint_error:.2f}, max_gripper_error={max_gripper_error:.2f})"
            )
        command += np.clip(target - command, -max_steps, max_steps)
        command = np.clip(command, lows, highs)
        command = np.clip(command, measured - max_leads, measured + max_leads)
        write_arm_goal_positions(robot, command)
        if bool(np.all(np.abs(target - command) <= 1e-4)) and not require_measured:
            final_state = current_state(runtime, robot)
            max_joint_error, max_gripper_error = max_start_pose_errors(final_state, target)
            sync_controllers(controllers, final_state, limits)
            if bool(np.all(np.abs(target - final_state) <= tolerances)):
                print("Reached skill start pose.")
            else:
                print(
                    "Commanded skill start pose; holding measured pose "
                    f"(measured max_joint_error={max_joint_error:.2f}, max_gripper_error={max_gripper_error:.2f})."
                )
            return
        next_tick += dt
        sleep_until(next_tick)


def parse_prepare_replay_command(command: str, rest: str) -> tuple[bool, str | None]:
    if command in {"prepare-replay", "prepare_replay"}:
        return True, rest.strip() or None
    if command == "prepare":
        verb, _, selector = rest.strip().partition(" ")
        if verb.lower() == "replay":
            return True, selector.strip() or None
    return False, None


def is_start_replay_command(command: str, rest: str) -> bool:
    if command in {"start-replay", "start_replay", "replay"}:
        return True
    return command == "start" and rest.strip().lower() == "replay"


def handle_command(
    line: str,
    runtime: RuntimeState,
    robot: Any | None,
    limits: dict[str, tuple[float, float]],
    controllers: list[Any],
    teleop_device_name: str | None,
) -> None:
    line = line.strip()
    if not line:
        return
    command, _, rest = line.partition(" ")
    command = command.lower()
    prepare_replay_command, replay_selector = parse_prepare_replay_command(command, rest)
    try:
        if command in {"help", "h", "?"}:
            print_help()
        elif command in {"status", "s"}:
            print_status(runtime, teleop_device_name)
        elif command == "prompt":
            if runtime.recorder is not None:
                print("Refusing prompt changes while recording.")
                return
            if not rest.strip():
                print("Usage: prompt TEXT")
                return
            runtime.current_prompt = rest.strip()
            if runtime.args.no_camera:
                if runtime.current_prompt not in runtime.prompts:
                    runtime.prompts.append(runtime.current_prompt)
            else:
                runtime.prompts = append_prompt(runtime.skill_dir, runtime.current_prompt)
            runtime.prompt_index = runtime.prompts.index(runtime.current_prompt)
            print(f"prompt: {runtime.current_prompt}")
        elif command == "show":
            print(f"prompt: {runtime.current_prompt}")
        elif command == "capture-start":
            state = current_state(runtime, robot)
            save_start_pose(runtime.args, runtime.skill_name, state)
            sync_controllers(controllers, state, limits)
            runtime.prepared_replay = None
        elif command == "reset":
            move_to_start_pose(runtime, robot, limits, controllers)
        elif prepare_replay_command:
            prepare_replay(runtime, robot, limits, controllers, replay_selector)
        elif is_start_replay_command(command, rest):
            start_replay(runtime, robot, limits, controllers)
        elif command == "start":
            start_recording(runtime)
        elif command == "stop":
            stop_recording(runtime, robot)
        elif command == "discard":
            discard_recording(runtime, robot)
        elif command == "delete-last":
            if runtime.recorder is not None:
                print("Refusing delete-last while recording.")
                return
            if runtime.args.no_camera:
                path = movement_recording_dir(runtime.args)
                if path.exists():
                    remove_path(path)
                    print(f"Deleted {path}")
                else:
                    print("No movement-only recording to delete.")
            else:
                delete_last_episode(runtime.skill_dir)
            runtime.prepared_replay = None
        elif command == "notes":
            if runtime.recorder is not None:
                runtime.recorder.notes = rest.strip()
                print("Updated current episode notes.")
            else:
                runtime.pending_notes = rest.strip()
                print("Updated pending notes.")
        elif command in {"quit", "q", "exit"}:
            if runtime.recorder is not None:
                stop_recording(runtime, robot)
            runtime.running = False
        else:
            print(f"Unknown command: {command}. Type help.")
    except Exception as exc:
        print(f"command error: {exc.__class__.__name__}: {exc}")


def read_terminal_commands() -> list[str]:
    if not sys.stdin.isatty():
        return []
    lines = []
    while True:
        readable, _, _ = select.select([sys.stdin], [], [], 0)
        if not readable:
            break
        line = sys.stdin.readline()
        if not line:
            break
        lines.append(line)
    return lines


class TerminalModeGuard:
    def __init__(self) -> None:
        self.fd = sys.stdin.fileno() if sys.stdin.isatty() else None
        self.saved_attrs = termios.tcgetattr(self.fd) if self.fd is not None else None
        self.control_mode = False

    def drain(self) -> None:
        if self.fd is None:
            return
        while True:
            readable, _, _ = select.select([self.fd], [], [], 0)
            if not readable:
                return
            try:
                if not os.read(self.fd, 4096):
                    return
            except OSError:
                return

    def enter_control(self) -> None:
        if self.fd is None or self.saved_attrs is None or self.control_mode:
            return
        attrs = termios.tcgetattr(self.fd)
        attrs[3] &= ~(termios.ECHO | termios.ICANON)
        attrs[6][termios.VMIN] = 0
        attrs[6][termios.VTIME] = 0
        termios.tcsetattr(self.fd, termios.TCSANOW, attrs)
        self.control_mode = True
        self.drain()

    def enter_text(self) -> None:
        if self.fd is None or self.saved_attrs is None or not self.control_mode:
            return
        self.drain()
        termios.tcsetattr(self.fd, termios.TCSANOW, self.saved_attrs)
        self.control_mode = False

    def close(self) -> None:
        if self.fd is not None and self.saved_attrs is not None:
            termios.tcsetattr(self.fd, termios.TCSANOW, self.saved_attrs)
        self.control_mode = False


def set_keyboard_control_mode(runtime: RuntimeState, terminal: TerminalModeGuard, enabled: bool) -> None:
    if runtime.control_mode == enabled:
        return
    runtime.control_mode = enabled
    if enabled:
        terminal.enter_control()
        print("\nCONTROL MODE: direct keyboard arm control active. Press Tab or Esc for text commands.")
    else:
        terminal.enter_text()
        print("\nTEXT MODE: teleop paused. Type commands; press Tab for arm control.")


def sleep_until(next_tick: float) -> float:
    now = time.perf_counter()
    if now < next_tick:
        time.sleep(next_tick - now)
    return next_tick


def init_xbox_controller(args: argparse.Namespace) -> tuple[pygame.joystick.Joystick | None, str | None]:
    if args.teleop != "xbox":
        return None, None
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        if args.allow_no_controller or args.dry_run:
            print("No Xbox controller detected; terminal commands remain available.")
            return None, None
        raise RuntimeError("No Xbox controller detected. Use --allow-no-controller for terminal-only operation.")
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    name = joystick.get_name()
    print(f"Using controller: {name}")
    return joystick, name


def init_keyboard_teleop(args: argparse.Namespace) -> tuple[EvdevKeyboardTeleop | None, str | None]:
    if args.teleop != "keyboard":
        return None, None
    try:
        keyboard = EvdevKeyboardTeleop.open(args.keyboard_device)
    except RuntimeError as exc:
        if args.allow_no_controller or args.dry_run:
            print(f"No keyboard teleop device available; terminal commands remain available: {exc}")
            return None, None
        raise
    return keyboard, keyboard.device_name


def print_startup(runtime: RuntimeState, teleop_device_name: str | None) -> None:
    print("XLeRobot skill capture")
    if runtime.args.no_camera:
        print(f"movement_recording_dir: {movement_recording_dir(runtime.args)}")
    else:
        print(f"skill_dir: {runtime.skill_dir}")
    print(f"prompt: {runtime.current_prompt}")
    print(
        f"fps={runtime.args.fps}, motor_writes={runtime.args.enable_motor_writes}, "
        f"dry_run={runtime.args.dry_run}, no_camera={runtime.args.no_camera}"
    )
    print(f"teleop={runtime.args.teleop}, device={teleop_device_name or 'none'}")
    print_help()
    if runtime.args.teleop == "keyboard":
        print("TEXT MODE: type recorder commands. Press Tab to enter keyboard arm control.")
    if not start_pose_path(runtime.args).exists():
        print("No start_pose.json yet. Manually place the arms safely, then run capture-start.")


def apply_teleop_step(
    runtime: RuntimeState,
    robot: Any | None,
    cameras: SkillCameraReader,
    controllers: list[Any],
    limits: dict[str, tuple[float, float]],
    key_states: list[dict[str, bool]] | None,
    snapshot: ControllerSnapshot | None = None,
    raw_keys: set[str] | None = None,
) -> None:
    measured = current_state(runtime, robot)
    target = measured.copy()

    if key_states is None:
        key_states = [{}, {}]

    input_active = False
    keyboard_active_joints: set[str] = set()
    for controller, key_state in zip(controllers, key_states, strict=True):
        controller_target, controller_active = controller.target_from_input(measured, key_state)
        if isinstance(controller, KeyboardJointArmController):
            controller.clip_to_limits(limits)
            if controller_active:
                controller.cap_active_targets_to_measured(
                    measured,
                    limits,
                    max_joint_lead=runtime.args.keyboard_max_joint_target_lead_deg,
                    max_gripper_lead=runtime.args.keyboard_max_gripper_target_lead,
                )
                keyboard_active_joints.update(controller.active_full_joints())
            controller_target = controller.target_dict()
        input_active = input_active or controller_active
        for joint, value in controller_target.items():
            target[JOINT_ORDER.index(joint)] = value

    # Xbox damping matches 5_xlerobot_teleop_xbox.py:268-276.
    # Keyboard speed is limited by the clamps below.
    kp = 0.2
    for i, joint in enumerate(JOINT_ORDER):
        if joint.endswith("gripper"):
            continue
        if runtime.args.teleop == "keyboard":
            continue
        lo, hi = limits[joint]
        measured_clipped = float(min(max(float(measured[i]), lo), hi))
        target[i] = float(measured_clipped + kp * (target[i] - measured_clipped))

    safe_target, notes = clamp_teleop_target(
        target,
        measured,
        limits,
        max_joint_delta=runtime.args.max_joint_delta_deg,
        max_gripper_delta=runtime.args.max_gripper_delta,
        keyboard_active_joints=keyboard_active_joints if runtime.args.teleop == "keyboard" else set(),
        keyboard_elbow_lift_max_joint_delta=runtime.args.keyboard_elbow_lift_max_joint_delta_deg,
        keyboard_shoulder_lift_max_joint_delta=runtime.args.keyboard_shoulder_lift_max_joint_delta_deg,
        keyboard_gravity_down_max_joint_delta=runtime.args.keyboard_gravity_down_max_joint_delta_deg,
    )
    if runtime.args.print_clamps and notes:
        print("clamps: " + "; ".join(notes))

    if runtime.args.debug_teleop and input_active:
        active: list[str] = []
        for label, ks in zip(("L", "R"), key_states, strict=True):
            active.extend(f"{label}:{k}" for k, v in ks.items() if v)
        parts = [f"keys=[{' '.join(active)}]"]
        if raw_keys:
            parts.append("raw_keys=[" + " ".join(sorted(raw_keys)) + "]")
        if snapshot is not None:
            axes_s = ",".join(f"{snapshot.axes[i]:+.2f}" for i in range(min(6, len(snapshot.axes))))
            parts.append(f"axes=[{axes_s}]")
        for prefix in ("left", "right"):
            for joint_suffix in (
                "shoulder_pan",
                "shoulder_lift",
                "elbow_flex",
                "wrist_flex",
                "wrist_roll",
                "gripper",
            ):
                i = JOINT_ORDER.index(f"{prefix}_arm_{joint_suffix}")
                parts.append(
                    f"{prefix[0]}_{joint_suffix}: m={float(measured[i]):+.2f} "
                    f"t={float(target[i]):+.2f} s={float(safe_target[i]):+.2f} "
                    f"d={float(safe_target[i] - measured[i]):+.2f}"
                )
        if notes:
            parts.append("clamps=" + "; ".join(notes))
        print(" | ".join(parts))

    if runtime.args.dry_run:
        runtime.dry_state = safe_target.copy()
    else:
        if robot is None:
            raise RuntimeError("Robot is not initialized")
        write_arm_goal_positions(robot, safe_target)
    # Xbox targets sync only during active input; idle sync can absorb arm sag.
    # Keyboard direct-joint control only accepts active joints to avoid drift.
    if input_active and runtime.args.teleop == "xbox":
        for controller in controllers:
            controller.accept_safe_target(safe_target)
    elif input_active and runtime.args.teleop == "keyboard":
        for controller in controllers:
            if isinstance(controller, KeyboardJointArmController):
                controller.accept_safe_target_for_active_joints(safe_target)

    if runtime.recorder is not None:
        frames = None if runtime.args.no_camera else cameras.read_rgb_frames()
        timestamp = time.perf_counter() - runtime.recorder.started_perf_s
        runtime.recorder.append(measured, safe_target, timestamp, frames)


def run_capture(runtime: RuntimeState) -> None:
    robot = None
    torque_enabled = False
    cameras = SkillCameraReader(runtime.args)
    joystick: pygame.joystick.Joystick | None = None
    keyboard: EvdevKeyboardTeleop | None = None
    teleop_device_name: str | None = None
    terminal = TerminalModeGuard()

    try:
        if runtime.args.dry_run:
            runtime.dry_state = np.zeros((len(JOINT_ORDER),), dtype=np.float32)
            runtime.dry_state[5] = 90.0
            runtime.dry_state[11] = 90.0
            limits = dry_limits()
            if runtime.args.capture_start:
                save_start_pose(runtime.args, runtime.skill_name, runtime.dry_state)
                return
        else:
            robot = make_robot(runtime.args.robot_id)
            connect_robot_buses(robot, verify_ids=not runtime.args.skip_id_verify)
            limits = physical_action_limits(robot)

            if runtime.args.capture_start:
                state = read_robot_state(robot)
                save_start_pose(runtime.args, runtime.skill_name, state)
                return

            command_base_stop(robot)
            profile = configure_strong_slow_arm_motors(robot)
            print(
                "Applied strong/slow arm motor profile: "
                f"P={profile['p']}, I={profile['i']}, D={profile['d']}, "
                f"Acceleration={profile['acceleration']}, "
                f"Goal_Velocity={profile['goal_velocity_deg_s']:.1f}deg/s "
                f"(raw={profile['goal_velocity_raw']}), "
                f"non-gripper Max_Torque_Limit/Torque_Limit={profile['max_torque_limit']}, "
                f"Protection_Current={profile['protection_current']}"
            )
            verify_arm_position_modes(robot)
            prime_and_enable_arm_torque(robot)
            torque_enabled = True

        cameras.open()
        joystick, xbox_name = init_xbox_controller(runtime.args)
        keyboard, keyboard_name = init_keyboard_teleop(runtime.args)
        teleop_device_name = xbox_name or keyboard_name
        initial_state = current_state(runtime, robot)
        # Clip to physical limits before seeding the controller, so an arm resting
        # below its calibrated lo (gravity sag) doesn't anchor the IK offset OOR.
        initial_state_clipped = clip_state_to_limits(initial_state, limits)
        if runtime.args.teleop == "xbox":
            controllers = [
                XboxArmController(SO101Kinematics(), LEFT_JOINT_MAP, initial_state_clipped, prefix="left"),
                XboxArmController(SO101Kinematics(), RIGHT_JOINT_MAP, initial_state_clipped, prefix="right"),
            ]
        else:
            controllers = [
                KeyboardJointArmController(
                    LEFT_JOINT_MAP,
                    initial_state_clipped,
                    joint_step_deg=runtime.args.keyboard_joint_step_deg,
                    elbow_lift_step_deg=runtime.args.keyboard_elbow_lift_step_deg,
                    shoulder_lift_step_deg=runtime.args.keyboard_shoulder_lift_step_deg,
                    gripper_step=runtime.args.keyboard_gripper_step,
                    elbow_down_step_deg=runtime.args.keyboard_elbow_down_step_deg,
                    shoulder_down_step_deg=runtime.args.keyboard_shoulder_down_step_deg,
                ),
                KeyboardJointArmController(
                    RIGHT_JOINT_MAP,
                    initial_state_clipped,
                    joint_step_deg=runtime.args.keyboard_joint_step_deg,
                    elbow_lift_step_deg=runtime.args.keyboard_elbow_lift_step_deg,
                    shoulder_lift_step_deg=runtime.args.keyboard_shoulder_lift_step_deg,
                    gripper_step=runtime.args.keyboard_gripper_step,
                    elbow_down_step_deg=runtime.args.keyboard_elbow_down_step_deg,
                    shoulder_down_step_deg=runtime.args.keyboard_shoulder_down_step_deg,
                ),
            ]
        print_startup(runtime, teleop_device_name)

        next_tick = time.perf_counter()
        while runtime.running:
            if runtime.args.stop_file.exists():
                print(f"Stop file exists: {runtime.args.stop_file}")
                if runtime.recorder is not None:
                    stop_recording(runtime, robot)
                break

            if keyboard is not None:
                keyboard_events = keyboard.poll()
                if keyboard_events.toggle_control_mode:
                    set_keyboard_control_mode(runtime, terminal, not runtime.control_mode)
                elif keyboard_events.force_text_mode and runtime.control_mode:
                    set_keyboard_control_mode(runtime, terminal, False)

            if runtime.args.teleop == "keyboard" and runtime.control_mode:
                terminal.drain()
            else:
                for line in read_terminal_commands():
                    handle_command(line, runtime, robot, limits, controllers, teleop_device_name)
                    if not runtime.running:
                        break
            if not runtime.running:
                break

            snapshot = None
            key_states: list[dict[str, bool]] | None = None
            raw_keys: set[str] | None = None
            if runtime.args.teleop == "xbox":
                snapshot = read_controller_snapshot(joystick) if joystick is not None else None
                if snapshot is not None:
                    key_states = [get_xbox_key_state(snapshot, LEFT_KEYMAP), get_xbox_key_state(snapshot, RIGHT_KEYMAP)]
            elif runtime.args.teleop == "keyboard" and runtime.control_mode and keyboard is not None:
                key_states = [keyboard.key_state(KEYBOARD_LEFT_KEYMAP), keyboard.key_state(KEYBOARD_RIGHT_KEYMAP)]
                raw_keys = set(keyboard.pressed)

            if runtime.recorder is not None or (runtime.args.idle_teleop and runtime.prepared_replay is None):
                apply_teleop_step(runtime, robot, cameras, controllers, limits, key_states, snapshot, raw_keys)

            next_tick += 1.0 / runtime.args.fps
            sleep_until(next_tick)
    except KeyboardInterrupt:
        print("Interrupted by operator.")
        if runtime.recorder is not None:
            stop_recording(runtime, robot)
    finally:
        terminal.close()
        if keyboard is not None:
            keyboard.close()
        if runtime.recorder is not None:
            stop_recording(runtime, robot)
        cameras.close()
        pygame.quit()
        if robot is not None:
            if torque_enabled:
                stop_and_disable(robot)
            else:
                disconnect_robot_buses(robot, disable_torque=False)


def main() -> None:
    args = parse_args()
    skill_dir = resolve_skill_dir(args)
    skill_name = skill_name_from_dir(args, skill_dir)
    initial_prompt = (args.prompt or DEFAULT_PROMPT).strip()
    if args.no_camera:
        prompts = [initial_prompt]
        current_prompt = initial_prompt
    else:
        prompts = ensure_skill_folder(skill_dir, skill_name, initial_prompt)
        if args.prompt and args.prompt.strip():
            prompts = append_prompt(skill_dir, args.prompt.strip())
            current_prompt = args.prompt.strip()
        else:
            current_prompt = prompts[0]
    prompt_index = prompts.index(current_prompt) if current_prompt in prompts else 0
    runtime = RuntimeState(
        args=args,
        skill_dir=skill_dir,
        skill_name=skill_name,
        prompts=prompts,
        prompt_index=prompt_index,
        current_prompt=current_prompt,
    )
    run_capture(runtime)


if __name__ == "__main__":
    main()
