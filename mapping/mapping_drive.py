#!/usr/bin/env python3
"""Drive XLeRobot with an Xbox controller while streaming mapping frames to RunPod.

Controls only the mobile base, streams the head camera by default, and imports
no torch.
"""

from __future__ import annotations

import argparse
import os
import sys
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import cv2
import numpy as np

os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame  # noqa: E402
import websockets.sync.client  # noqa: E402

REPO_ROOT = Path(__file__).resolve().parents[1]
BRINGUP_DIR = REPO_ROOT / "bringup"
SOFTWARE_DIR = REPO_ROOT / "software"
for path in (BRINGUP_DIR, SOFTWARE_DIR):
    if str(path) not in sys.path:
        sys.path.insert(0, str(path))

from xlerobot_device_map import (  # noqa: E402
    CAMERA_FOURCC,
    CAMERA_FPS,
    CAMERA_HEIGHT,
    CAMERA_WIDTH,
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    HEAD_CAMERA,
)

from mapping_common import (  # noqa: E402
    DEFAULT_WS_HOST,
    DEFAULT_WS_PORT,
    PROTOCOL_VERSION,
    build_ws_uri,
    encode_jpeg,
    pack_message,
    sanitize_name,
    unpack_message,
    utc_stamp,
)


LEFT_STICK_X_AXIS = 0
LEFT_STICK_Y_AXIS = 1
RIGHT_STICK_X_AXIS = 2

BUTTON_A = 0
BUTTON_B = 1
BUTTON_X = 2
BUTTON_Y = 3
BUTTON_LB = 4
BUTTON_RB = 5
BUTTON_BACK = 6

DEADMAN_BUTTONS = {
    "none": None,
    "lb": BUTTON_LB,
    "rb": BUTTON_RB,
    "a": BUTTON_A,
    "b": BUTTON_B,
    "x": BUTTON_X,
    "y": BUTTON_Y,
}


@dataclass
class ControllerSnapshot:
    axes: list[float]
    buttons: list[int]
    hat: tuple[int, int]


@dataclass
class BaseCommand:
    x: float
    y: float
    theta: float
    speed_scale: float
    deadman: bool

    def as_dict(self) -> dict[str, float | bool]:
        return {
            "x": self.x,
            "y": self.y,
            "theta": self.theta,
            "speed_scale": self.speed_scale,
            "deadman": self.deadman,
        }


class EdgeButtons:
    def __init__(self) -> None:
        self._previous: dict[str, bool] = {}

    def rising(self, name: str, value: bool) -> bool:
        previous = self._previous.get(name, False)
        self._previous[name] = value
        return value and not previous


class MappingWebsocketClient:
    def __init__(self, uri: str, api_key: str | None, timeout_s: float) -> None:
        headers = {"Authorization": f"Api-Key {api_key}"} if api_key else None
        kwargs = dict(compression=None, max_size=None, open_timeout=timeout_s)
        try:
            self.ws = websockets.sync.client.connect(uri, additional_headers=headers, **kwargs)
        except TypeError:
            self.ws = websockets.sync.client.connect(uri, extra_headers=headers, **kwargs)
        metadata = unpack_message(self.ws.recv(timeout=timeout_s))
        if metadata.get("type") != "server_metadata":
            raise RuntimeError(f"Unexpected server metadata: {metadata}")
        print(f"RunPod mapping server: {metadata}")
        self.timeout_s = timeout_s

    def request(self, message: dict[str, Any]) -> dict[str, Any]:
        self.ws.send(pack_message(message))
        reply = self.ws.recv(timeout=self.timeout_s)
        return unpack_message(reply)

    def send(self, message: dict[str, Any]) -> None:
        self.ws.send(pack_message(message))

    def close(self) -> None:
        self.ws.close()


class BaseMotorController:
    def __init__(self, args: argparse.Namespace) -> None:
        self.args = args
        self.robot = None
        self.bus = None
        self.base_motors: list[str] = []

    def open(self) -> None:
        from lerobot.motors.feetech import OperatingMode
        from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

        self.robot = XLerobot(XLerobotConfig(id=self.args.robot_id, cameras={}))
        self.bus = self.robot.bus_right_base
        print(f"Opening robot_right_base bus: {self.bus.port}")
        self.bus.connect(handshake=False)
        self.bus.set_baudrate(self.args.baudrate)
        if not self.args.skip_id_verify:
            ids_models = self.bus.broadcast_ping(num_retry=self.args.retries) or {}
            found_ids = set(ids_models)
            if found_ids != EXPECTED_RIGHT_BASE_IDS:
                expected = ",".join(str(mid) for mid in sorted(EXPECTED_RIGHT_BASE_IDS))
                found = ",".join(str(mid) for mid in sorted(found_ids)) or "none"
                raise RuntimeError(f"robot_right_base ID mismatch: expected {expected}; found {found}")
            print(f"Verified robot_right_base IDs: {','.join(str(mid) for mid in sorted(found_ids))}")

        self.base_motors = list(self.robot.base_motors)
        self.bus.disable_torque(self.base_motors, num_retry=2)
        for motor in self.base_motors:
            self.bus.write("Operating_Mode", motor, OperatingMode.VELOCITY.value)
            self.bus.write("Goal_Velocity", motor, 0, normalize=False)
        self.bus.enable_torque(self.base_motors, num_retry=2)
        print("Base wheel torque enabled with zero velocity primed.")

    def send(self, command: BaseCommand) -> None:
        if self.robot is None or self.bus is None:
            return
        wheel_raw = self.robot._body_to_wheel_raw(command.x, command.y, command.theta, max_raw=self.args.max_wheel_raw)
        self.bus.sync_write("Goal_Velocity", wheel_raw, normalize=False, num_retry=self.args.retries)

    def stop(self) -> None:
        if self.bus is not None and self.bus.is_connected and self.base_motors:
            self.bus.sync_write("Goal_Velocity", dict.fromkeys(self.base_motors, 0), normalize=False, num_retry=2)

    def close(self) -> None:
        if self.bus is None or not self.bus.is_connected:
            return
        try:
            self.stop()
        except Exception as exc:
            print(f"warning: base stop failed during close: {exc.__class__.__name__}: {exc}")
        try:
            self.bus.disable_torque(self.base_motors, num_retry=5)
            print("Base wheel torque disabled.")
        except Exception as exc:
            print(f"warning: base torque disable failed: {exc.__class__.__name__}: {exc}")
        self.bus.disconnect(disable_torque=False)
        print("robot_right_base disconnected.")


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", default=DEFAULT_WS_HOST, help="RunPod mapping websocket host or full ws(s):// URL")
    parser.add_argument("--port", type=int, default=DEFAULT_WS_PORT, help="RunPod mapping websocket port")
    parser.add_argument("--api-key", default=None, help="Optional websocket API key")
    parser.add_argument("--connect-timeout-s", type=float, default=10.0)
    parser.add_argument("--session-id", default=None, help="Mapping session id. Defaults to a UTC timestamp.")
    parser.add_argument("--note", default="", help="Free-form note stored in the RunPod session metadata")
    parser.add_argument("--camera-path", default=HEAD_CAMERA)
    parser.add_argument("--camera-width", type=int, default=CAMERA_WIDTH)
    parser.add_argument("--camera-height", type=int, default=CAMERA_HEIGHT)
    parser.add_argument("--camera-fps", type=int, default=CAMERA_FPS)
    parser.add_argument("--camera-fourcc", default=CAMERA_FOURCC)
    parser.add_argument("--stream-fps", type=float, default=5.0, help="JPEG frames per second sent to RunPod")
    parser.add_argument("--jpeg-quality", type=int, default=85)
    parser.add_argument("--duration-s", type=float, default=0.0, help="Stop after this many seconds. 0 runs until Back/Ctrl+C.")
    parser.add_argument("--no-runpod", action="store_true", help="Drive without connecting to the mapping server")
    parser.add_argument("--robot-id", default="xlerobot")
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument("--skip-id-verify", action="store_true")
    parser.add_argument("--enable-base-writes", action="store_true", help="Required to command wheel motors")
    parser.add_argument("--deadman-button", choices=sorted(DEADMAN_BUTTONS), default="lb")
    parser.add_argument("--deadzone", type=float, default=0.12)
    parser.add_argument("--max-xy-speed", type=float, default=0.12, help="m/s at full stick and speed scale 1.0")
    parser.add_argument("--max-theta-speed", type=float, default=35.0, help="deg/s at full stick and speed scale 1.0")
    parser.add_argument("--max-wheel-raw", type=int, default=1200, help="Hard cap for raw Goal_Velocity per wheel")
    return parser.parse_args()


def open_head_camera(args: argparse.Namespace) -> cv2.VideoCapture:
    path = Path(args.camera_path)
    if not path.exists():
        raise FileNotFoundError(f"Missing camera path: {path}")
    cap = cv2.VideoCapture(str(path), cv2.CAP_V4L2)
    if not cap.isOpened():
        raise RuntimeError(f"Failed to open camera: {path}")
    cap.set(cv2.CAP_PROP_FOURCC, cv2.VideoWriter_fourcc(*args.camera_fourcc))
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, args.camera_width)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, args.camera_height)
    cap.set(cv2.CAP_PROP_FPS, args.camera_fps)
    for _ in range(3):
        cap.read()
    print(f"Opened head camera: {path}")
    return cap


def init_controller() -> pygame.joystick.Joystick:
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        raise RuntimeError("No Xbox/controller joystick detected by pygame")
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"Using controller: {joystick.get_name()}")
    return joystick


def read_controller(joystick: pygame.joystick.Joystick) -> ControllerSnapshot:
    pygame.event.pump()
    axes = [float(joystick.get_axis(i)) for i in range(joystick.get_numaxes())]
    buttons = [int(joystick.get_button(i)) for i in range(joystick.get_numbuttons())]
    hat = joystick.get_hat(0) if joystick.get_numhats() > 0 else (0, 0)
    return ControllerSnapshot(axes=axes, buttons=buttons, hat=hat)


def axis(snapshot: ControllerSnapshot, index: int) -> float:
    return snapshot.axes[index] if len(snapshot.axes) > index else 0.0


def button(snapshot: ControllerSnapshot, index: int | None) -> bool:
    if index is None:
        return True
    return bool(snapshot.buttons[index]) if len(snapshot.buttons) > index else False


def apply_deadzone(value: float, deadzone: float) -> float:
    mag = abs(value)
    if mag <= deadzone:
        return 0.0
    return float(np.sign(value) * (mag - deadzone) / max(1.0 - deadzone, 1e-6))


def controller_to_base_command(
    snapshot: ControllerSnapshot,
    args: argparse.Namespace,
    speed_scale: float,
) -> BaseCommand:
    deadman = button(snapshot, DEADMAN_BUTTONS[args.deadman_button])
    if not deadman:
        return BaseCommand(0.0, 0.0, 0.0, speed_scale, False)

    lx = apply_deadzone(axis(snapshot, LEFT_STICK_X_AXIS), args.deadzone)
    ly = apply_deadzone(axis(snapshot, LEFT_STICK_Y_AXIS), args.deadzone)
    rx = apply_deadzone(axis(snapshot, RIGHT_STICK_X_AXIS), args.deadzone)

    x_cmd = -ly * args.max_xy_speed * speed_scale
    y_cmd = -lx * args.max_xy_speed * speed_scale
    theta_cmd = -rx * args.max_theta_speed * speed_scale
    return BaseCommand(x_cmd, y_cmd, theta_cmd, speed_scale, True)


def print_safety(args: argparse.Namespace) -> None:
    print("XLeRobot mapping drive.")
    print("Controls: hold deadman, left stick translates, right stick X rotates, D-pad up/down changes speed, Back exits.")
    print(f"Deadman: {args.deadman_button}")
    if not args.enable_base_writes:
        print("Base writes are disabled; this will stream camera/controller data only.")
    else:
        print("Before moving: verify floor is clear, 12V cutoff is reachable, and camera cable/hub strain is safe.")


def main() -> None:
    args = parse_args()
    print_safety(args)
    session_id = sanitize_name(args.session_id or f"xlerobot_mapping_{utc_stamp()}")

    client = None
    cap = None
    base = None
    frame_idx = 0
    speed_levels = [0.35, 0.7, 1.0]
    speed_index = 0
    edges = EdgeButtons()

    try:
        if not args.no_runpod:
            uri = build_ws_uri(args.host, args.port)
            print(f"Connecting to mapping server: {uri}")
            client = MappingWebsocketClient(uri, args.api_key, args.connect_timeout_s)
            reply = client.request(
                {
                    "type": "start_session",
                    "protocol": PROTOCOL_VERSION,
                    "session_id": session_id,
                    "camera": "head",
                    "camera_path": args.camera_path,
                    "width": args.camera_width,
                    "height": args.camera_height,
                    "camera_fps": args.camera_fps,
                    "stream_fps": args.stream_fps,
                    "jpeg_quality": args.jpeg_quality,
                    "note": args.note,
                }
            )
            if reply.get("type") != "session_started":
                raise RuntimeError(f"Unexpected start_session reply: {reply}")
            session_id = str(reply.get("session_id", session_id))
            print(f"RunPod session started: {reply}")

        joystick = init_controller()
        cap = open_head_camera(args)

        if args.enable_base_writes:
            base = BaseMotorController(args)
            base.open()

        print("Mapping loop started.")
        start_time = time.monotonic()
        target_dt = 1.0 / max(args.stream_fps, 0.1)
        while True:
            loop_start = time.perf_counter()
            elapsed_s = time.monotonic() - start_time
            if args.duration_s > 0 and elapsed_s >= args.duration_s:
                print("Duration reached; stopping.")
                break

            snapshot = read_controller(joystick)
            if button(snapshot, BUTTON_BACK):
                print("Back pressed; stopping session.")
                break

            if edges.rising("dpad_up", snapshot.hat[1] == 1):
                speed_index = min(speed_index + 1, len(speed_levels) - 1)
                print(f"Speed scale: {speed_levels[speed_index]:.2f}")
            if edges.rising("dpad_down", snapshot.hat[1] == -1):
                speed_index = max(speed_index - 1, 0)
                print(f"Speed scale: {speed_levels[speed_index]:.2f}")

            command = controller_to_base_command(snapshot, args, speed_levels[speed_index])
            if base is not None:
                base.send(command)

            ok, frame_bgr = cap.read()
            if not ok or frame_bgr is None:
                if base is not None:
                    base.stop()
                raise RuntimeError("Head camera read failed during mapping")

            if client is not None:
                client.send(
                    {
                        "type": "frame",
                        "protocol": PROTOCOL_VERSION,
                        "session_id": session_id,
                        "frame_index": frame_idx,
                        "timestamp_s": elapsed_s,
                        "image_jpeg": encode_jpeg(frame_bgr, args.jpeg_quality),
                        "base_cmd": command.as_dict(),
                    }
                )

            frame_idx += 1
            sleep_s = target_dt - (time.perf_counter() - loop_start)
            if sleep_s > 0:
                time.sleep(sleep_s)
    finally:
        if base is not None:
            base.close()
        if cap is not None:
            cap.release()
        if client is not None:
            try:
                try:
                    reply = client.request(
                        {
                            "type": "stop_session",
                            "protocol": PROTOCOL_VERSION,
                            "session_id": session_id,
                            "frames": frame_idx,
                        }
                    )
                    print(f"RunPod stop reply: {reply}")
                except Exception as exc:
                    print(f"warning: failed to send stop_session: {exc.__class__.__name__}: {exc}")
            finally:
                client.close()
        pygame.quit()
        print(f"Mapping session ended: session_id={session_id}, frames={frame_idx}")


if __name__ == "__main__":
    main()
