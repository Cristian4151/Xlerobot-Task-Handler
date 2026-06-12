#!/usr/bin/env python3
"""XLeRobot mapping bridge message utilities."""

from __future__ import annotations

import json
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import cv2
import msgpack
import numpy as np


PROTOCOL_VERSION = 1
DEFAULT_WS_HOST = "127.0.0.1"
DEFAULT_WS_PORT = 8765


def utc_stamp() -> str:
    return datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")


def sanitize_name(value: str) -> str:
    cleaned = re.sub(r"[^A-Za-z0-9_.-]+", "_", value.strip())
    return cleaned.strip("._") or utc_stamp()


def build_ws_uri(host: str, port: int | None = None) -> str:
    if host.startswith(("ws://", "wss://")):
        return host
    if port is None:
        return f"ws://{host}"
    return f"ws://{host}:{port}"


def pack_array(obj: Any) -> Any:
    if isinstance(obj, (np.ndarray, np.generic)) and obj.dtype.kind in ("V", "O", "c"):
        raise ValueError(f"Unsupported dtype for msgpack array: {obj.dtype}")
    if isinstance(obj, np.ndarray):
        return {
            "__ndarray__": True,
            "data": obj.tobytes(),
            "dtype": obj.dtype.str,
            "shape": obj.shape,
        }
    if isinstance(obj, np.generic):
        return {
            "__npgeneric__": True,
            "data": obj.item(),
            "dtype": obj.dtype.str,
        }
    return obj


def unpack_array(obj: dict[str, Any]) -> Any:
    if obj.get("__ndarray__"):
        return np.ndarray(buffer=obj["data"], dtype=np.dtype(obj["dtype"]), shape=obj["shape"])
    if obj.get("__npgeneric__"):
        return np.dtype(obj["dtype"]).type(obj["data"])
    return obj


def pack_message(message: dict[str, Any]) -> bytes:
    return msgpack.packb(message, default=pack_array, use_bin_type=True)


def unpack_message(payload: bytes) -> dict[str, Any]:
    return msgpack.unpackb(payload, raw=False, object_hook=unpack_array)


def encode_jpeg(frame_bgr: np.ndarray, quality: int) -> bytes:
    quality = int(max(1, min(100, quality)))
    ok, encoded = cv2.imencode(".jpg", frame_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("cv2.imencode('.jpg', ...) failed")
    return encoded.tobytes()


def decode_jpeg_to_bgr(data: bytes) -> np.ndarray:
    arr = np.frombuffer(data, dtype=np.uint8)
    frame = cv2.imdecode(arr, cv2.IMREAD_COLOR)
    if frame is None:
        raise ValueError("Invalid JPEG payload")
    return frame


def atomic_write_json(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, sort_keys=True) + "\n")
    tmp.replace(path)


def append_jsonl(path: Path, data: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(data, sort_keys=True) + "\n")
