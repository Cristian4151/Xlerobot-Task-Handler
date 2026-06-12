#!/usr/bin/env python3
"""Convert XLeRobot raw skill captures to a LeRobot v3 dataset.

This script intentionally imports ``LeRobotDataset`` only after argument parsing
and validation setup. On the Raspberry Pi, ``import torch`` is known to fail;
run with ``--dry-run`` there, and do real conversion on RunPod/laptop/another
machine with working torch.
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from pi05_xlerobot_common import CAMERA_HEIGHT, CAMERA_WIDTH, JOINT_ORDER, validate_state


REPO_ROOT = Path(__file__).resolve().parents[2]
DEFAULT_SKILLS_ROOT = REPO_ROOT / "skills"
CAMERA_KEYS = ("head", "left_wrist", "right_wrist")
JOINT_NAMES = tuple(f"{joint}.pos" for joint in JOINT_ORDER)
FPS_TOLERANCE = 0.75


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--skill", help="Skill folder name under skills/, e.g. move_right_hand_to_red_x")
    parser.add_argument("--skill-dir", type=Path, help="Explicit skill folder path. Overrides --skill/--skills-root.")
    parser.add_argument("--skills-root", type=Path, default=DEFAULT_SKILLS_ROOT)
    parser.add_argument("--repo-id", help="LeRobot repo id. Defaults to local/xlerobot_<skill_name>.")
    parser.add_argument("--output-dir", type=Path, help="LeRobot dataset root. Defaults to skills/<skill>/lerobot.")
    parser.add_argument("--fps", type=int, help="Override dataset FPS. Defaults to first raw episode meta fps.")
    parser.add_argument("--overwrite", action="store_true", help="Delete an existing lerobot/ dataset before conversion")
    parser.add_argument("--resume", action="store_true", help="Append raw episodes after existing LeRobot episode count")
    parser.add_argument("--dry-run", action="store_true", help="Validate raw episodes without importing torch/LeRobotDataset")
    parser.add_argument(
        "--allow-fps-mismatch",
        action="store_true",
        help="Warn instead of failing on metadata, timestamp, or video-container FPS mismatches",
    )
    parser.add_argument("--allow-missing-videos", action="store_true", help="Use black frames for missing camera videos")
    parser.add_argument("--image-writer-processes", type=int, default=0)
    parser.add_argument("--image-writer-threads", type=int, default=4)
    parser.add_argument("--batch-encoding-size", type=int, default=1)
    parser.add_argument("--vcodec", default="libsvtav1")
    args = parser.parse_args()

    if args.skill_dir is None and not args.skill:
        parser.error("provide --skill or --skill-dir")
    if args.skill and Path(args.skill).is_absolute():
        parser.error("--skill must be a folder name under --skills-root, not an absolute path")
    if args.overwrite and args.resume:
        parser.error("--overwrite and --resume are mutually exclusive")
    return args


def resolve_skill_dir(args: argparse.Namespace) -> Path:
    if args.skill_dir is not None:
        return args.skill_dir.expanduser().resolve()
    return (args.skills_root.expanduser() / args.skill).resolve()


def skill_name_from_dir(args: argparse.Namespace, skill_dir: Path) -> str:
    return args.skill if args.skill else skill_dir.name


def raw_episode_dirs(skill_dir: Path) -> list[Path]:
    raw_dir = skill_dir / "raw"
    episodes = []
    for path in raw_dir.glob("episode_*"):
        if not path.is_dir() or path.name.endswith(".in_progress"):
            continue
        suffix = path.name.removeprefix("episode_").split(".", 1)[0]
        if suffix.isdigit():
            episodes.append(path)
    return sorted(episodes, key=lambda p: int(p.name.removeprefix("episode_").split(".", 1)[0]))


def load_meta(episode_dir: Path) -> dict[str, Any]:
    path = episode_dir / "meta.json"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}")
    return json.loads(path.read_text())


def load_arrays(episode_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    state = np.load(episode_dir / "state.npy")
    action = np.load(episode_dir / "action.npy")
    timestamps = np.load(episode_dir / "timestamps.npy")
    if state.ndim != 2 or state.shape[1] != len(JOINT_ORDER):
        raise ValueError(f"{episode_dir}: state.npy shape must be (N, {len(JOINT_ORDER)}), got {state.shape}")
    if action.shape != state.shape:
        raise ValueError(f"{episode_dir}: action.npy shape {action.shape} does not match state {state.shape}")
    if timestamps.shape != (state.shape[0],):
        raise ValueError(f"{episode_dir}: timestamps.npy shape {timestamps.shape} does not match frame count {state.shape[0]}")
    if not np.all(np.isfinite(state)) or not np.all(np.isfinite(action)) or not np.all(np.isfinite(timestamps)):
        raise ValueError(f"{episode_dir}: arrays contain non-finite values")
    if timestamps.shape[0] > 1 and bool(np.any(np.diff(timestamps) <= 0)):
        raise ValueError(f"{episode_dir}: timestamps must be strictly increasing")
    for row in state:
        validate_state(row)
    for row in action:
        validate_state(row)
    return state.astype(np.float32), action.astype(np.float32), timestamps.astype(np.float64)


def open_video(episode_dir: Path, camera_key: str, *, allow_missing: bool) -> cv2.VideoCapture | None:
    path = episode_dir / "videos" / f"{camera_key}.mp4"
    if not path.exists():
        if allow_missing:
            return None
        raise FileNotFoundError(f"Missing video: {path}")
    cap = cv2.VideoCapture(str(path))
    if not cap.isOpened():
        if allow_missing:
            return None
        raise RuntimeError(f"Failed to open video: {path}")
    return cap


def effective_fps_from_timestamps(timestamps: np.ndarray) -> float | None:
    if timestamps.shape[0] < 2:
        return None
    duration = float(timestamps[-1] - timestamps[0])
    if duration <= 0.0:
        return None
    return float((timestamps.shape[0] - 1) / duration)


def check_fps_close(args: argparse.Namespace, message: str) -> None:
    if args.allow_fps_mismatch:
        print("warning: " + message)
    else:
        raise ValueError(message)


def validate_fps_value(args: argparse.Namespace, episode_dir: Path, label: str, actual: float, expected: float) -> None:
    if abs(actual - expected) <= FPS_TOLERANCE:
        return
    check_fps_close(
        args,
        f"{episode_dir}: {label} FPS {actual:.3f} differs from dataset fps {expected:.3f} "
        f"by more than {FPS_TOLERANCE:.2f}",
    )


def validate_episode(episode_dir: Path, args: argparse.Namespace, expected_fps: int | None) -> tuple[dict[str, Any], np.ndarray, np.ndarray, np.ndarray]:
    meta = load_meta(episode_dir)
    state, action, timestamps = load_arrays(episode_dir)
    frames = state.shape[0]
    if int(meta.get("num_frames", frames)) != frames:
        raise ValueError(f"{episode_dir}: meta num_frames={meta.get('num_frames')} but arrays have {frames}")
    if list(meta.get("joint_order", JOINT_ORDER)) != list(JOINT_ORDER):
        raise ValueError(f"{episode_dir}: joint_order does not match PI05 JOINT_ORDER")
    episode_fps = float(meta.get("fps", expected_fps or 0))
    if episode_fps <= 0:
        raise ValueError(f"{episode_dir}: meta fps must be > 0, got {episode_fps}")
    if expected_fps is not None:
        validate_fps_value(args, episode_dir, "meta", episode_fps, float(expected_fps))
        timestamp_fps = effective_fps_from_timestamps(timestamps)
        if timestamp_fps is not None:
            validate_fps_value(args, episode_dir, "timestamp effective", timestamp_fps, float(expected_fps))

    for camera_key in CAMERA_KEYS:
        cap = open_video(episode_dir, camera_key, allow_missing=args.allow_missing_videos)
        if cap is None:
            print(f"warning: {episode_dir}: using black frames for missing {camera_key}")
            continue
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        video_fps = float(cap.get(cv2.CAP_PROP_FPS))
        cap.release()
        if count > 0 and count != frames:
            raise ValueError(f"{episode_dir}: {camera_key}.mp4 frame count {count} does not match arrays {frames}")
        if expected_fps is not None and video_fps > 0:
            validate_fps_value(args, episode_dir, f"{camera_key}.mp4 container", video_fps, float(expected_fps))
    return meta, state, action, timestamps


def infer_dataset_fps(args: argparse.Namespace, episodes: list[Path]) -> int:
    if args.fps is not None:
        return args.fps
    meta = load_meta(episodes[0])
    fps = int(round(float(meta.get("fps", 0))))
    if fps <= 0:
        raise ValueError(f"Could not infer fps from {episodes[0] / 'meta.json'}; pass --fps")
    return fps


def make_features(height: int, width: int) -> dict[str, dict[str, Any]]:
    features: dict[str, dict[str, Any]] = {
        "observation.state": {"dtype": "float32", "shape": (len(JOINT_ORDER),), "names": list(JOINT_NAMES)},
        "action": {"dtype": "float32", "shape": (len(JOINT_ORDER),), "names": list(JOINT_NAMES)},
    }
    for camera_key in CAMERA_KEYS:
        features[f"observation.images.{camera_key}"] = {
            "dtype": "video",
            "shape": (height, width, 3),
            "names": ["height", "width", "channels"],
        }
    return features


def read_video_frame(cap: cv2.VideoCapture | None, *, height: int, width: int, episode_dir: Path, camera_key: str, frame_index: int) -> np.ndarray:
    if cap is None:
        return np.zeros((height, width, 3), dtype=np.uint8)
    ok, frame_bgr = cap.read()
    if not ok or frame_bgr is None:
        raise RuntimeError(f"{episode_dir}: {camera_key}.mp4 ended before frame {frame_index}")
    frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
    if frame_rgb.shape[:2] != (height, width):
        frame_rgb = cv2.resize(frame_rgb, (width, height), interpolation=cv2.INTER_AREA)
    return frame_rgb.astype(np.uint8, copy=False)


def convert_episode(dataset: Any, episode_dir: Path, args: argparse.Namespace, height: int, width: int) -> int:
    meta, state, action, _timestamps = validate_episode(episode_dir, args, int(dataset.meta.fps))
    prompt = str(meta.get("prompt") or meta.get("task") or "")
    if not prompt:
        raise ValueError(f"{episode_dir}: meta.json has no prompt")

    caps = {camera_key: open_video(episode_dir, camera_key, allow_missing=args.allow_missing_videos) for camera_key in CAMERA_KEYS}
    try:
        for frame_index in range(state.shape[0]):
            frame = {
                "observation.state": state[frame_index],
                "action": action[frame_index],
                "task": prompt,
            }
            for camera_key, cap in caps.items():
                frame[f"observation.images.{camera_key}"] = read_video_frame(
                    cap,
                    height=height,
                    width=width,
                    episode_dir=episode_dir,
                    camera_key=camera_key,
                    frame_index=frame_index,
                )
            dataset.add_frame(frame)
        dataset.save_episode()
    finally:
        for cap in caps.values():
            if cap is not None:
                cap.release()
    return state.shape[0]


def main() -> None:
    args = parse_args()
    skill_dir = resolve_skill_dir(args)
    skill_name = skill_name_from_dir(args, skill_dir)
    episodes = raw_episode_dirs(skill_dir)
    if not episodes:
        raise SystemExit(f"No raw episodes found under {skill_dir / 'raw'}")

    fps = infer_dataset_fps(args, episodes)
    validated = [validate_episode(episode_dir, args, fps) for episode_dir in episodes]
    total_frames = sum(state.shape[0] for _meta, state, _action, _timestamps in validated)
    print(f"Validated {len(episodes)} raw episodes, {total_frames} frames at {fps} FPS.")
    if args.dry_run:
        print("Dry run only; not importing LeRobotDataset.")
        return

    repo_id = args.repo_id or f"local/xlerobot_{skill_name}"
    output_dir = (args.output_dir or (skill_dir / "lerobot")).expanduser().resolve()
    height = int(validated[0][0].get("camera_height", CAMERA_HEIGHT))
    width = int(validated[0][0].get("camera_width", CAMERA_WIDTH))

    if args.overwrite and output_dir.exists():
        shutil.rmtree(output_dir)

    from lerobot.datasets.lerobot_dataset import LeRobotDataset

    if output_dir.exists() and (output_dir / "meta").exists():
        if not args.resume:
            raise SystemExit(f"LeRobot dataset already exists at {output_dir}. Use --resume or --overwrite.")
        dataset = LeRobotDataset.resume(
            repo_id=repo_id,
            root=output_dir,
            image_writer_processes=args.image_writer_processes,
            image_writer_threads=args.image_writer_threads,
            batch_encoding_size=args.batch_encoding_size,
            vcodec=args.vcodec,
        )
        start_raw_episode = int(dataset.meta.total_episodes)
        episodes_to_convert = episodes[start_raw_episode:]
        print(f"Resuming existing dataset with {start_raw_episode} episodes; converting {len(episodes_to_convert)} new raw episodes.")
    else:
        dataset = LeRobotDataset.create(
            repo_id=repo_id,
            fps=fps,
            features=make_features(height, width),
            root=output_dir,
            robot_type="xlerobot",
            use_videos=True,
            image_writer_processes=args.image_writer_processes,
            image_writer_threads=args.image_writer_threads,
            batch_encoding_size=args.batch_encoding_size,
            vcodec=args.vcodec,
        )
        episodes_to_convert = episodes

    converted_frames = 0
    try:
        for episode_dir in episodes_to_convert:
            frames = convert_episode(dataset, episode_dir, args, height, width)
            converted_frames += frames
            print(f"Converted {episode_dir.name}: {frames} frames")
    finally:
        dataset.finalize()

    print(f"Converted {len(episodes_to_convert)} episodes / {converted_frames} frames to {output_dir}")
    print(f"repo_id: {repo_id}")


if __name__ == "__main__":
    main()
