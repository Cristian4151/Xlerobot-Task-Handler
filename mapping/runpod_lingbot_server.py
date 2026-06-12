#!/usr/bin/env python3
"""RunPod websocket receiver and LingBot-Map reconstruction launcher.

The Pi streams compressed head-camera frames here.  This server writes each
session to disk and can launch LingBot-Map batch reconstruction on stop or at a
coarse periodic interval.
"""

from __future__ import annotations

import argparse
import asyncio
import os
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

try:
    from websockets.asyncio.server import serve
except ImportError:  # pragma: no cover - older websockets
    from websockets.server import serve  # type: ignore

from mapping_common import (
    DEFAULT_WS_PORT,
    PROTOCOL_VERSION,
    append_jsonl,
    atomic_write_json,
    pack_message,
    sanitize_name,
    unpack_message,
    utc_stamp,
)


class SessionWriter:
    def __init__(self, output_root: Path, start_message: dict[str, Any]) -> None:
        requested = sanitize_name(str(start_message.get("session_id") or utc_stamp()))
        self.session_dir = self._unique_session_dir(output_root, requested)
        self.session_id = self.session_dir.name
        self.frame_dir = self.session_dir / "frames"
        self.frame_dir.mkdir(parents=True, exist_ok=True)
        self.frames_jsonl = self.session_dir / "frames.jsonl"
        self.frame_count = 0
        self.started_utc = utc_stamp()
        self.start_message = dict(start_message)
        atomic_write_json(
            self.session_dir / "session.json",
            {
                "session_id": self.session_id,
                "status": "running",
                "started_utc": self.started_utc,
                "frame_count": self.frame_count,
                "start_message": self._json_safe(self.start_message),
            },
        )

    @staticmethod
    def _unique_session_dir(root: Path, requested: str) -> Path:
        root.mkdir(parents=True, exist_ok=True)
        candidate = root / requested
        if not candidate.exists():
            return candidate
        for index in range(1, 1000):
            candidate = root / f"{requested}_{index:03d}"
            if not candidate.exists():
                return candidate
        raise RuntimeError(f"Could not allocate session directory for {requested!r}")

    @staticmethod
    def _json_safe(value: Any) -> Any:
        if isinstance(value, bytes):
            return f"<bytes:{len(value)}>"
        if isinstance(value, dict):
            return {str(k): SessionWriter._json_safe(v) for k, v in value.items()}
        if isinstance(value, (list, tuple)):
            return [SessionWriter._json_safe(v) for v in value]
        return value

    def write_frame(self, message: dict[str, Any]) -> Path:
        frame_index = int(message.get("frame_index", self.frame_count))
        image_jpeg = message.get("image_jpeg")
        if not isinstance(image_jpeg, (bytes, bytearray)):
            raise ValueError("frame message missing binary image_jpeg")

        frame_path = self.frame_dir / f"{frame_index:06d}.jpg"
        frame_path.write_bytes(bytes(image_jpeg))
        record = {
            "frame_index": frame_index,
            "timestamp_s": float(message.get("timestamp_s", 0.0)),
            "image": str(frame_path.relative_to(self.session_dir)),
            "base_cmd": self._json_safe(message.get("base_cmd", {})),
        }
        append_jsonl(self.frames_jsonl, record)
        self.frame_count += 1
        if self.frame_count % 25 == 0:
            self.write_status("running")
        return frame_path

    def write_status(self, status: str, extra: dict[str, Any] | None = None) -> None:
        payload = {
            "session_id": self.session_id,
            "status": status,
            "started_utc": self.started_utc,
            "updated_utc": utc_stamp(),
            "frame_count": self.frame_count,
            "start_message": self._json_safe(self.start_message),
        }
        if extra:
            payload.update(extra)
        atomic_write_json(self.session_dir / "session.json", payload)


class LingbotRunner:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self._active_tasks: set[asyncio.Task] = set()

    @property
    def available(self) -> bool:
        return bool(self.args.model_path and self.args.lingbot_root and not self.args.no_reconstruct)

    def reconstruct(self, session: SessionWriter, reason: str) -> dict[str, Any]:
        if not self.available:
            return {"started": False, "reason": "LingBot reconstruction is not configured"}
        if session.frame_count < self.args.min_reconstruct_frames:
            return {
                "started": False,
                "reason": f"only {session.frame_count} frames; need {self.args.min_reconstruct_frames}",
            }

        lingbot_root = Path(self.args.lingbot_root).expanduser().resolve()
        batch_demo = Path(self.args.batch_demo or lingbot_root / "demo_render" / "batch_demo.py")
        if not batch_demo.exists():
            raise FileNotFoundError(f"Missing LingBot batch_demo.py: {batch_demo}")

        run_name = f"recon_{reason}_{utc_stamp()}"
        recon_dir = session.session_dir / run_name
        recon_dir.mkdir(parents=True, exist_ok=True)
        log_path = recon_dir / "lingbot_batch_demo.log"
        cmd = [
            self.args.python,
            str(batch_demo),
            "--input_folder",
            str(session.frame_dir),
            "--output_folder",
            str(recon_dir),
            "--model_path",
            str(Path(self.args.model_path).expanduser()),
            "--mode",
            self.args.mode,
            "--image_extension",
            ".jpg,.jpeg,.png",
            "--min_images",
            str(self.args.min_reconstruct_frames),
            "--num_scale_frames",
            str(self.args.num_scale_frames),
            "--keyframe_interval",
            str(self.args.keyframe_interval),
            "--save_predictions",
        ]
        if self.args.mode == "windowed":
            cmd += ["--window_size", str(self.args.window_size), "--overlap_keyframes", str(self.args.overlap_keyframes)]
        if self.args.use_sdpa:
            cmd.append("--use_sdpa")
        if not self.args.render_video:
            cmd.append("--no_render")
        if self.args.save_glb:
            cmd.append("--save_glb")
        for extra in self.args.extra_lingbot_arg:
            cmd.append(extra)

        atomic_write_json(
            recon_dir / "command.json",
            {"cwd": str(lingbot_root), "cmd": cmd, "reason": reason, "frames": session.frame_count},
        )
        start = time.perf_counter()
        print(f"[{session.session_id}] starting LingBot reconstruction ({reason}) with {session.frame_count} frames")
        with log_path.open("w", encoding="utf-8") as log_file:
            returncode = subprocess.run(cmd, cwd=str(lingbot_root), stdout=log_file, stderr=subprocess.STDOUT).returncode
        elapsed_s = time.perf_counter() - start
        result = {
            "started": True,
            "returncode": returncode,
            "elapsed_s": elapsed_s,
            "reconstruction_dir": str(recon_dir),
            "log_path": str(log_path),
            "reason": reason,
        }
        atomic_write_json(recon_dir / "result.json", result)
        atomic_write_json(session.session_dir / "latest_reconstruction.json", result)
        print(f"[{session.session_id}] LingBot reconstruction finished rc={returncode} in {elapsed_s:.1f}s")
        return result

    def maybe_start_background(self, session: SessionWriter, reason: str) -> None:
        if not self.available:
            return
        self._active_tasks = {task for task in self._active_tasks if not task.done()}
        if self._active_tasks:
            return
        task = asyncio.create_task(asyncio.to_thread(self.reconstruct, session, reason))
        self._active_tasks.add(task)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default="0.0.0.0")
    parser.add_argument("--port", type=int, default=DEFAULT_WS_PORT)
    parser.add_argument("--api-key", default=os.environ.get("XLEROBOT_MAPPING_API_KEY"))
    parser.add_argument("--output-root", type=Path, default=Path("/workspace/xlerobot_mapping_sessions"))
    parser.add_argument("--lingbot-root", default=os.environ.get("LINGBOT_MAP_ROOT", "/workspace/lingbot-map"))
    parser.add_argument("--model-path", default=os.environ.get("LINGBOT_MAP_MODEL"))
    parser.add_argument("--batch-demo", default=None)
    parser.add_argument("--python", default=sys.executable)
    parser.add_argument("--no-reconstruct", action="store_true", help="Only receive frames; do not launch LingBot")
    parser.add_argument("--reconstruct-on-stop", action=argparse.BooleanOptionalAction, default=True)
    parser.add_argument("--blocking-stop-reconstruction", action="store_true")
    parser.add_argument("--reconstruct-every-n-frames", type=int, default=0)
    parser.add_argument("--min-reconstruct-frames", type=int, default=8)
    parser.add_argument("--mode", choices=("streaming", "windowed"), default="streaming")
    parser.add_argument("--num-scale-frames", type=int, default=8)
    parser.add_argument("--keyframe-interval", type=int, default=2)
    parser.add_argument("--window-size", type=int, default=64)
    parser.add_argument("--overlap-keyframes", type=int, default=8)
    parser.add_argument("--use-sdpa", action="store_true")
    parser.add_argument("--render-video", action="store_true", help="Also render LingBot MP4 output")
    parser.add_argument("--save-glb", action="store_true")
    parser.add_argument("--extra-lingbot-arg", action="append", default=[])
    return parser.parse_args()


def is_authorized(websocket: Any, args: argparse.Namespace) -> bool:
    if not args.api_key:
        return True
    headers = getattr(websocket, "request_headers", None)
    request = getattr(websocket, "request", None)
    if headers is None and request is not None:
        headers = getattr(request, "headers", None)
    auth = headers.get("Authorization") if headers is not None else None
    return auth == f"Api-Key {args.api_key}"


async def run_server(args: argparse.Namespace) -> None:
    runner = LingbotRunner(args)

    async def handler(websocket: Any, _path: str | None = None) -> None:
        if not is_authorized(websocket, args):
            await websocket.close(code=1008, reason="unauthorized")
            return

        await websocket.send(
            pack_message(
                {
                    "type": "server_metadata",
                    "protocol": PROTOCOL_VERSION,
                    "server": "xlerobot-lingbot-map-runpod",
                    "reconstruction_configured": runner.available,
                    "output_root": str(args.output_root),
                }
            )
        )
        session: SessionWriter | None = None

        async for raw in websocket:
            if isinstance(raw, str):
                raw = raw.encode("utf-8")
            message = unpack_message(raw)
            msg_type = message.get("type")
            if msg_type == "start_session":
                session = SessionWriter(args.output_root, message)
                print(f"[{session.session_id}] session started at {session.session_dir}")
                await websocket.send(
                    pack_message(
                        {
                            "type": "session_started",
                            "protocol": PROTOCOL_VERSION,
                            "session_id": session.session_id,
                            "session_dir": str(session.session_dir),
                        }
                    )
                )
            elif msg_type == "frame":
                if session is None:
                    raise RuntimeError("Received frame before start_session")
                session.write_frame(message)
                every = max(0, args.reconstruct_every_n_frames)
                if every and session.frame_count % every == 0:
                    runner.maybe_start_background(session, f"frame_{session.frame_count:06d}")
            elif msg_type == "stop_session":
                if session is None:
                    await websocket.send(pack_message({"type": "session_stopped", "frames": 0}))
                    continue
                session.write_status("stopped")
                result: dict[str, Any] | None = None
                if args.reconstruct_on_stop:
                    if args.blocking_stop_reconstruction:
                        result = await asyncio.to_thread(runner.reconstruct, session, "stop")
                    else:
                        runner.maybe_start_background(session, "stop")
                        result = {"started": runner.available, "background": True}
                await websocket.send(
                    pack_message(
                        {
                            "type": "session_stopped",
                            "protocol": PROTOCOL_VERSION,
                            "session_id": session.session_id,
                            "frames": session.frame_count,
                            "reconstruction": result,
                        }
                    )
                )
                print(f"[{session.session_id}] session stopped after {session.frame_count} frames")
                session = None
            else:
                await websocket.send(pack_message({"type": "error", "error": f"unknown message type {msg_type!r}"}))

    print(f"RunPod mapping server listening on {args.host}:{args.port}")
    print(f"Output root: {args.output_root}")
    if runner.available:
        print(f"LingBot root: {args.lingbot_root}")
        print(f"LingBot model: {args.model_path}")
    else:
        print("LingBot reconstruction is not configured; server will only receive frames.")
    async with serve(handler, args.host, args.port, max_size=None, compression=None):
        await asyncio.Future()


def main() -> None:
    asyncio.run(run_server(parse_args()))


if __name__ == "__main__":
    main()
