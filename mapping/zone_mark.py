#!/usr/bin/env python3
"""Mark rough 3D zone points from LingBot predictions and optional VLM detections."""

from __future__ import annotations

import argparse
import base64
import json
import math
import os
import re
import urllib.request
from pathlib import Path
from typing import Any

import cv2
import numpy as np

from mapping_common import atomic_write_json, utc_stamp


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--predictions", type=Path, required=True, help="LingBot per-frame NPZ directory or session/recon directory")
    parser.add_argument("--zone", action="append", default=[], help="Zone label to ask the VLM for. Repeatable.")
    parser.add_argument("--detections-json", type=Path, help="Skip VLM and use detections JSON")
    parser.add_argument("--output", type=Path, default=Path("zones.json"))
    parser.add_argument("--contact-sheet", type=Path, help="Where to save the VLM contact sheet")
    parser.add_argument("--frame-step", type=int, default=10, help="Use every Nth frame in the VLM contact sheet")
    parser.add_argument("--max-frames", type=int, default=24)
    parser.add_argument("--tile-width", type=int, default=240)
    parser.add_argument("--tile-height", type=int, default=180)
    parser.add_argument("--vlm-url", default=os.environ.get("VLM_URL"), help="OpenAI-compatible chat completions endpoint")
    parser.add_argument("--vlm-model", default=os.environ.get("VLM_MODEL", "gpt-4o-mini"))
    parser.add_argument("--vlm-api-key", default=os.environ.get("VLM_API_KEY") or os.environ.get("OPENAI_API_KEY"))
    parser.add_argument("--prompt-extra", default="")
    parser.add_argument("--extrinsic-frame", choices=("c2w", "w2c"), default="c2w")
    parser.add_argument("--depth-search-radius", type=int, default=4)
    return parser.parse_args()


def resolve_predictions_path(path: Path) -> Path:
    path = path.expanduser().resolve()
    if path.is_dir() and list(path.glob("frame_*.npz")):
        return path
    if path.is_file() and path.suffix == ".npz":
        return path
    if path.is_dir():
        candidates = list(path.rglob("frame_000000.npz"))
        if candidates:
            newest = max(candidates, key=lambda p: p.stat().st_mtime)
            return newest.parent
    raise FileNotFoundError(f"Could not find LingBot frame_*.npz predictions under {path}")


def list_frame_indices(predictions: Path) -> list[int]:
    if predictions.is_file():
        with np.load(predictions, allow_pickle=False) as data:
            if "images" not in data:
                raise ValueError(f"{predictions} does not contain images")
            return list(range(int(data["images"].shape[0])))
    indices = []
    for frame_path in sorted(predictions.glob("frame_*.npz")):
        match = re.search(r"frame_(\d+)\.npz$", frame_path.name)
        if match:
            indices.append(int(match.group(1)))
    if not indices:
        raise ValueError(f"No frame_*.npz files found in {predictions}")
    return indices


def load_frame_npz(predictions: Path, frame_index: int) -> dict[str, np.ndarray]:
    if predictions.is_file():
        with np.load(predictions, allow_pickle=False) as data:
            num_frames = int(data["images"].shape[0])
            out = {}
            for key in data.files:
                value = np.asarray(data[key])
                out[key] = value[frame_index] if value.ndim > 0 and value.shape[0] == num_frames else value
            return out
    path = predictions / f"frame_{frame_index:06d}.npz"
    if not path.exists():
        raise FileNotFoundError(path)
    with np.load(path, allow_pickle=False) as data:
        return {key: np.asarray(data[key]) for key in data.files}


def image_to_hwc_uint8(image: np.ndarray) -> np.ndarray:
    image = np.asarray(image)
    while image.ndim == 4 and image.shape[0] == 1:
        image = image[0]
    if image.ndim == 3 and image.shape[0] in (1, 3):
        image = image.transpose(1, 2, 0)
    if image.ndim != 3 or image.shape[2] != 3:
        raise ValueError(f"Unsupported image shape: {image.shape}")
    if np.issubdtype(image.dtype, np.floating):
        if float(np.nanmax(image)) <= 1.5:
            image = image * 255.0
    return np.clip(image, 0, 255).astype(np.uint8)


def depth_to_hw(depth: np.ndarray) -> np.ndarray:
    depth = np.asarray(depth, dtype=np.float32)
    while depth.ndim == 4 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim == 3 and depth.shape[-1] == 1:
        depth = depth[..., 0]
    if depth.ndim == 3 and depth.shape[0] == 1:
        depth = depth[0]
    if depth.ndim != 2:
        raise ValueError(f"Unsupported depth shape: {depth.shape}")
    return depth


def matrix_3x3(value: np.ndarray) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    while value.ndim > 2 and value.shape[0] == 1:
        value = value[0]
    if value.shape != (3, 3):
        raise ValueError(f"Expected 3x3 intrinsic, got {value.shape}")
    return value


def extrinsic_to_c2w(value: np.ndarray, frame: str) -> np.ndarray:
    value = np.asarray(value, dtype=np.float32)
    while value.ndim > 2 and value.shape[0] == 1:
        value = value[0]
    if value.shape == (3, 4):
        mat = np.eye(4, dtype=np.float32)
        mat[:3, :4] = value
    elif value.shape == (4, 4):
        mat = value.astype(np.float32)
    else:
        raise ValueError(f"Expected 3x4 or 4x4 extrinsic, got {value.shape}")
    if frame == "w2c":
        mat = np.linalg.inv(mat)
    return mat


def choose_frame_indices(indices: list[int], step: int, max_frames: int) -> list[int]:
    step = max(1, step)
    selected = indices[::step]
    if len(selected) <= max_frames:
        return selected
    stride = max(1, math.ceil(len(selected) / max_frames))
    return selected[::stride][:max_frames]


def make_contact_sheet(predictions: Path, indices: list[int], args: argparse.Namespace) -> Path:
    out = args.contact_sheet or args.output.with_name(args.output.stem + "_contact_sheet.jpg")
    cols = min(4, max(1, math.ceil(math.sqrt(len(indices)))))
    rows = math.ceil(len(indices) / cols)
    sheet = np.zeros((rows * args.tile_height, cols * args.tile_width, 3), dtype=np.uint8)
    for slot, frame_index in enumerate(indices):
        data = load_frame_npz(predictions, frame_index)
        image = image_to_hwc_uint8(data["images"])
        tile = cv2.resize(image, (args.tile_width, args.tile_height), interpolation=cv2.INTER_AREA)
        tile = cv2.cvtColor(tile, cv2.COLOR_RGB2BGR)
        cv2.rectangle(tile, (0, 0), (args.tile_width, 28), (0, 0, 0), thickness=-1)
        cv2.putText(tile, f"frame {frame_index}", (8, 20), cv2.FONT_HERSHEY_SIMPLEX, 0.58, (255, 255, 255), 2)
        row, col = divmod(slot, cols)
        sheet[row * args.tile_height : (row + 1) * args.tile_height, col * args.tile_width : (col + 1) * args.tile_width] = tile
    out.parent.mkdir(parents=True, exist_ok=True)
    cv2.imwrite(str(out), sheet)
    return out


def load_detections(path: Path) -> list[dict[str, Any]]:
    data = json.loads(path.expanduser().read_text())
    if isinstance(data, dict):
        data = data.get("zones", data.get("detections", []))
    if not isinstance(data, list):
        raise ValueError("detections JSON must be a list or an object with zones/detections")
    return [dict(item) for item in data]


def extract_json_object(text: str) -> dict[str, Any]:
    try:
        return json.loads(text)
    except json.JSONDecodeError:
        pass
    match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", text, flags=re.DOTALL)
    if match:
        return json.loads(match.group(1))
    start = text.find("{")
    end = text.rfind("}")
    if start >= 0 and end > start:
        return json.loads(text[start : end + 1])
    raise ValueError(f"Could not parse JSON from VLM response: {text[:500]}")


def call_openai_compatible_vlm(args: argparse.Namespace, contact_sheet: Path, selected_indices: list[int]) -> list[dict[str, Any]]:
    if not args.vlm_url:
        raise SystemExit("--vlm-url or VLM_URL is required unless --detections-json is supplied")
    if not args.zone:
        raise SystemExit("At least one --zone is required unless --detections-json is supplied")

    b64 = base64.b64encode(contact_sheet.read_bytes()).decode("ascii")
    prompt = (
        "You are marking rough navigation zones in an XLeRobot mapping contact sheet. "
        "Each tile is labeled with its source frame number. For each requested zone, choose the best visible frame "
        "and return the point as x_frac/y_frac in that source frame, where 0,0 is top-left and 1,1 is bottom-right. "
        "Return strict JSON only: {\"zones\":[{\"name\":str,\"frame_index\":int,\"x_frac\":float,\"y_frac\":float,\"confidence\":float,\"rationale\":str}]}. "
        f"Requested zones: {args.zone}. Available frame labels: {selected_indices}. {args.prompt_extra}"
    )
    payload = {
        "model": args.vlm_model,
        "temperature": 0,
        "messages": [
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {"url": f"data:image/jpeg;base64,{b64}"}},
                ],
            }
        ],
    }
    headers = {"Content-Type": "application/json"}
    if args.vlm_api_key:
        headers["Authorization"] = f"Bearer {args.vlm_api_key}"
    request = urllib.request.Request(args.vlm_url, data=json.dumps(payload).encode("utf-8"), headers=headers)
    with urllib.request.urlopen(request, timeout=180) as response:
        reply = json.loads(response.read().decode("utf-8"))
    if "choices" in reply:
        content = reply["choices"][0]["message"]["content"]
        parsed = extract_json_object(content)
    else:
        parsed = reply
    zones = parsed.get("zones", parsed.get("detections", [])) if isinstance(parsed, dict) else parsed
    if not isinstance(zones, list):
        raise ValueError(f"VLM response did not contain a zones list: {parsed}")
    return [dict(item) for item in zones]


def detection_pixel(detection: dict[str, Any], image_shape: tuple[int, int, int]) -> tuple[int, int]:
    height, width = image_shape[:2]
    if "x_frac" in detection and "y_frac" in detection:
        u = int(round(float(detection["x_frac"]) * (width - 1)))
        v = int(round(float(detection["y_frac"]) * (height - 1)))
    else:
        u = int(round(float(detection.get("u", detection.get("x")))))
        v = int(round(float(detection.get("v", detection.get("y")))))
    return max(0, min(width - 1, u)), max(0, min(height - 1, v))


def depth_at(depth: np.ndarray, u: int, v: int, radius: int) -> float:
    value = float(depth[v, u])
    if np.isfinite(value) and value > 0:
        return value
    y0, y1 = max(0, v - radius), min(depth.shape[0], v + radius + 1)
    x0, x1 = max(0, u - radius), min(depth.shape[1], u + radius + 1)
    window = depth[y0:y1, x0:x1]
    valid = window[np.isfinite(window) & (window > 0)]
    if valid.size == 0:
        raise ValueError(f"No valid depth near pixel ({u}, {v})")
    return float(np.median(valid))


def pixel_to_world(u: int, v: int, depth_value: float, intrinsic: np.ndarray, c2w: np.ndarray) -> np.ndarray:
    fx, fy = float(intrinsic[0, 0]), float(intrinsic[1, 1])
    cx, cy = float(intrinsic[0, 2]), float(intrinsic[1, 2])
    point_cam = np.array([(u - cx) * depth_value / fx, (v - cy) * depth_value / fy, depth_value, 1.0], dtype=np.float32)
    return (c2w @ point_cam)[:3]


def mark_detection(predictions: Path, detection: dict[str, Any], args: argparse.Namespace) -> dict[str, Any]:
    frame_index = int(detection["frame_index"])
    data = load_frame_npz(predictions, frame_index)
    image = image_to_hwc_uint8(data["images"])
    depth = depth_to_hw(data["depth"])
    intrinsic = matrix_3x3(data["intrinsic"])
    c2w = extrinsic_to_c2w(data["extrinsic"], args.extrinsic_frame)
    u, v = detection_pixel(detection, image.shape)
    z = depth_at(depth, u, v, args.depth_search_radius)
    point = pixel_to_world(u, v, z, intrinsic, c2w)
    return {
        "name": str(detection.get("name", detection.get("zone", "zone"))),
        "frame_index": frame_index,
        "pixel": [int(u), int(v)],
        "depth": z,
        "point_3d": [float(x) for x in point],
        "confidence": float(detection.get("confidence", 0.0)),
        "rationale": detection.get("rationale", ""),
        "raw_detection": detection,
    }


def main() -> None:
    args = parse_args()
    predictions = resolve_predictions_path(args.predictions)
    indices = list_frame_indices(predictions)
    selected = choose_frame_indices(indices, args.frame_step, args.max_frames)
    contact_sheet = make_contact_sheet(predictions, selected, args)
    print(f"Contact sheet: {contact_sheet}")

    detections = load_detections(args.detections_json) if args.detections_json else call_openai_compatible_vlm(args, contact_sheet, selected)
    zones = []
    errors = []
    for detection in detections:
        try:
            zones.append(mark_detection(predictions, detection, args))
        except Exception as exc:
            errors.append({"detection": detection, "error": f"{exc.__class__.__name__}: {exc}"})

    result = {
        "created_utc": utc_stamp(),
        "predictions": str(predictions),
        "contact_sheet": str(contact_sheet),
        "extrinsic_frame": args.extrinsic_frame,
        "zones": zones,
        "errors": errors,
    }
    atomic_write_json(args.output, result)
    print(f"Saved zones: {args.output} ({len(zones)} zones, {len(errors)} errors)")


if __name__ == "__main__":
    main()
