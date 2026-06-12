#!/usr/bin/env python3
"""Open the verified XLeRobot cameras and read frames without touching motors."""

from __future__ import annotations

import argparse
from pathlib import Path

import cv2

from xlerobot_device_map import (
    CAMERA_FOURCC,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    HEAD_CAMERA,
    LEFT_WRIST_CAMERA,
    RIGHT_WRIST_CAMERA,
)


DEFAULT_CAMERAS = {
    "head": HEAD_CAMERA,
    "left_wrist": LEFT_WRIST_CAMERA,
    "right_wrist": RIGHT_WRIST_CAMERA,
}


def read_camera(label: str, path: str, width: int, height: int, fps: int, fourcc: str, frames: int) -> bool:
    print(f"\n[{label}] {path}")
    if not Path(path).exists():
        print("  missing camera path")
        return False

    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("  failed to open camera")
        return False

    try:
        cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
        cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
        cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
        cap.set(cv2.CAP_PROP_FPS, fps)

        good_frames = 0
        last_shape = None
        last_mean = None
        for _ in range(frames):
            ok, frame = cap.read()
            if not ok or frame is None:
                continue
            good_frames += 1
            last_shape = frame.shape
            last_mean = float(frame.mean())
    finally:
        cap.release()

    print(f"  frames_read: {good_frames}/{frames}")
    if last_shape is not None:
        print(f"  last_shape: {last_shape}")
    if last_mean is not None:
        print(f"  last_mean_brightness: {last_mean:.1f}")
    if good_frames == 0:
        print("  result: no frames captured")
        return False

    print("  result: camera read successfully")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        choices=sorted(DEFAULT_CAMERAS),
        action="append",
        help="Read one camera. May be repeated. Defaults to all cameras.",
    )
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--fps", type=int, default=CAMERA_FPS)
    parser.add_argument("--fourcc", default=CAMERA_FOURCC)
    parser.add_argument("--frames", type=int, default=30)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_labels = args.camera if args.camera else list(DEFAULT_CAMERAS)

    print("Read-only camera check. This does not touch motor controllers.")
    print("Recommended for bring-up with 12V motor/servo power OFF.")

    ok = True
    for label in camera_labels:
        ok = read_camera(
            label,
            DEFAULT_CAMERAS[label],
            args.width,
            args.height,
            args.fps,
            args.fourcc,
            args.frames,
        ) and ok

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
