#!/usr/bin/env python3
"""Preview the verified XLeRobot cameras without touching motors."""

from __future__ import annotations

import argparse
import time
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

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


def open_camera(label: str, path: str, width: int, height: int, fps: int, fourcc: str) -> cv2.VideoCapture | None:
    print(f"[{label}] {path}")
    if not Path(path).exists():
        print("  missing camera path")
        return None

    cap = cv2.VideoCapture(path, cv2.CAP_V4L2)
    if not cap.isOpened():
        print("  failed to open camera")
        return None

    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    cap.set(cv2.CAP_PROP_FPS, fps)
    print("  opened")
    return cap


def make_tile(label: str, frame: np.ndarray | None, tile_width: int, tile_height: int, message: str = "") -> np.ndarray:
    if frame is None:
        tile = np.zeros((tile_height, tile_width, 3), dtype=np.uint8)
        cv2.putText(tile, label, (12, 30), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
        cv2.putText(tile, message or "no frame", (12, 68), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 160, 255), 2)
        return tile

    tile = cv2.resize(frame, (tile_width, tile_height), interpolation=cv2.INTER_AREA)
    brightness = float(tile.mean())
    cv2.rectangle(tile, (0, 0), (tile_width, 42), (0, 0, 0), thickness=-1)
    cv2.putText(tile, label, (12, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(tile, f"mean={brightness:.1f}", (tile_width - 145, 28), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (200, 255, 200), 1)
    if message:
        cv2.putText(tile, message, (12, tile_height - 16), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 200, 255), 2)
    return tile


def save_snapshot(snapshot_dir: Path, grid: np.ndarray, frames: dict[str, np.ndarray | None]) -> None:
    snapshot_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    grid_path = snapshot_dir / f"xlerobot_cameras_{stamp}_grid.jpg"
    cv2.imwrite(str(grid_path), grid)
    print(f"saved {grid_path}")

    for label, frame in frames.items():
        if frame is None:
            continue
        frame_path = snapshot_dir / f"xlerobot_cameras_{stamp}_{label}.jpg"
        cv2.imwrite(str(frame_path), frame)
        print(f"saved {frame_path}")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--camera",
        choices=sorted(DEFAULT_CAMERAS),
        action="append",
        help="Preview one camera. May be repeated. Defaults to all cameras.",
    )
    parser.add_argument("--width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--fps", type=int, default=CAMERA_FPS)
    parser.add_argument("--fourcc", default=CAMERA_FOURCC)
    parser.add_argument("--tile-width", type=int, default=426)
    parser.add_argument("--tile-height", type=int, default=320)
    parser.add_argument("--frames", type=int, default=0, help="Number of frames to read. 0 means run until q/Esc/Ctrl+C.")
    parser.add_argument("--no-window", action="store_true", help="Read frames without opening a GUI window.")
    parser.add_argument("--snapshot-dir", type=Path, help="Save a grid and per-camera JPG when pressing s, or at end with --no-window.")
    parser.add_argument("--reconnect-delay", type=float, default=1.0, help="Seconds between camera reconnect attempts.")
    parser.add_argument("--failure-threshold", type=int, default=3, help="Consecutive read failures before reopening a camera.")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    camera_labels = args.camera if args.camera else list(DEFAULT_CAMERAS)
    failure_threshold = max(1, args.failure_threshold)
    reconnect_delay = max(0.0, args.reconnect_delay)

    print("Camera preview grid. This does not touch motor controllers.")
    print("Recommended for bring-up with 12V motor/servo power OFF.")
    print("Controls: q/Esc quit, s save snapshot.")

    caps = {
        label: open_camera(label, DEFAULT_CAMERAS[label], args.width, args.height, args.fps, args.fourcc)
        for label in camera_labels
    }
    last_frames: dict[str, np.ndarray | None] = dict.fromkeys(camera_labels)
    good_counts = dict.fromkeys(camera_labels, 0)
    fail_counts = dict.fromkeys(camera_labels, 0)
    consecutive_failures = dict.fromkeys(camera_labels, 0)
    reconnect_attempts = dict.fromkeys(camera_labels, 0)
    now = time.monotonic()
    next_reconnect_time = {
        label: now + reconnect_delay if caps[label] is None else 0.0
        for label in camera_labels
    }
    frame_idx = 0
    grid: np.ndarray | None = None

    try:
        while args.frames <= 0 or frame_idx < args.frames:
            loop_start = time.perf_counter()
            tiles = []
            for label in camera_labels:
                cap = caps[label]
                message = ""
                if cap is None:
                    now = time.monotonic()
                    if now >= next_reconnect_time[label]:
                        reconnect_attempts[label] += 1
                        print(f"[{label}] reconnect attempt {reconnect_attempts[label]}")
                        cap = open_camera(label, DEFAULT_CAMERAS[label], args.width, args.height, args.fps, args.fourcc)
                        caps[label] = cap
                        if cap is not None:
                            consecutive_failures[label] = 0
                            print(f"[{label}] reconnected")
                        else:
                            next_reconnect_time[label] = now + reconnect_delay
                    message = "reconnecting" if caps[label] is None else "reconnected"
                else:
                    ok, frame = cap.read()
                    if ok and frame is not None:
                        last_frames[label] = frame
                        good_counts[label] += 1
                        if consecutive_failures[label]:
                            print(f"[{label}] recovered after {consecutive_failures[label]} read failures")
                        consecutive_failures[label] = 0
                    else:
                        fail_counts[label] += 1
                        consecutive_failures[label] += 1
                        message = f"read failed ({consecutive_failures[label]})"
                        if consecutive_failures[label] >= failure_threshold:
                            print(
                                f"[{label}] {consecutive_failures[label]} consecutive read failures; "
                                "releasing camera and scheduling reconnect"
                            )
                            cap.release()
                            caps[label] = None
                            next_reconnect_time[label] = time.monotonic() + reconnect_delay
                            message = "reconnecting"
                tiles.append(make_tile(label, last_frames[label], args.tile_width, args.tile_height, message))

            grid = cv2.hconcat(tiles)
            frame_idx += 1

            if not args.no_window:
                cv2.imshow("XLeRobot camera preview", grid)
                key = cv2.waitKey(1) & 0xFF
                if key in (ord("q"), 27):
                    break
                if key == ord("s") and args.snapshot_dir is not None:
                    save_snapshot(args.snapshot_dir, grid, last_frames)

            target_dt = 1.0 / max(args.fps, 1)
            elapsed = time.perf_counter() - loop_start
            if elapsed < target_dt:
                time.sleep(target_dt - elapsed)
    finally:
        for cap in caps.values():
            if cap is not None:
                cap.release()
        if not args.no_window:
            cv2.destroyAllWindows()

    print("\nframes_read:")
    ok = True
    for label in camera_labels:
        count = good_counts[label]
        fails = fail_counts[label]
        reconnects = reconnect_attempts[label]
        suffix = f", read_failures={fails}" if fails else ""
        if reconnects:
            suffix += f", reconnect_attempts={reconnects}"
        print(f"  {label}: {count}/{frame_idx}{suffix}")
        ok = ok and count > 0

    if args.no_window and args.snapshot_dir is not None and grid is not None:
        save_snapshot(args.snapshot_dir, grid, last_frames)

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
