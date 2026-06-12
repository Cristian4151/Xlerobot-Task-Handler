#!/usr/bin/env python3
"""Tiny first-motion test for a single XLeRobot base omniwheel.

Sends one short velocity pulse to a selected base wheel (ID 7/8/9 on
robot_right_base), then commands velocity 0 and reads back present
velocity to confirm the wheel stopped.  Intentionally avoids
XLerobot.connect(), cameras, configure(), arm joints, teleop, and
position-mode operation.

Usage:
    python bringup/tiny_base_wheel_test.py --confirm-writes --wheel base_left_wheel
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from lerobot.motors.feetech import FeetechMotorsBus, OperatingMode

from xlerobot_device_map import (
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    PORT_RIGHT_BASE,
)

CONFIRM_PHRASE = "TINY WHEEL XLEROBOT"
DEFAULT_VELOCITY = 100
DEFAULT_PULSE_S = 0.3
DEFAULT_STOP_WAIT_S = 0.3
MAX_VELOCITY_MAGNITUDE = 500  # hard cap regardless of --velocity

BASE_WHEEL_JOINTS: list[str] = [
    "base_left_wheel",
    "base_back_wheel",
    "base_right_wheel",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--wheel",
        default="base_left_wheel",
        choices=BASE_WHEEL_JOINTS,
        help="Wheel to pulse. Defaults to %(default)r.",
    )
    parser.add_argument(
        "--velocity",
        type=int,
        default=DEFAULT_VELOCITY,
        help=(
            "Signed Goal_Velocity (15-bit sign-magnitude). Capped at "
            f"|{MAX_VELOCITY_MAGNITUDE}|. Defaults to %(default)d."
        ),
    )
    parser.add_argument(
        "--pulse",
        type=float,
        default=DEFAULT_PULSE_S,
        help="Seconds to hold the pulse before commanding 0. Defaults to %(default).1f.",
    )
    parser.add_argument(
        "--stop-wait",
        type=float,
        default=DEFAULT_STOP_WAIT_S,
        help="Seconds to wait after commanding 0 before reading. Defaults to %(default).1f.",
    )
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    parser.add_argument(
        "--robot-id",
        default="xlerobot",
        help="Calibration file id. Defaults to %(default)r.",
    )
    parser.add_argument(
        "--confirm-writes",
        action="store_true",
        help="Required. Acknowledge that this spins a wheel briefly.",
    )
    return parser.parse_args()


def print_safety_notice(wheel: str, velocity: int, pulse: float) -> None:
    print("Tiny first-motion XLeRobot base-wheel test.")
    print(f"Wheel: {wheel}")
    print(f"Velocity: {velocity:+d} (15-bit sign-magnitude)")
    print(f"Pulse duration: {pulse:.2f} s")
    print("\nBefore continuing, verify all of the following:")
    print("  1. All three wheels are lifted off the ground or mechanically blocked.")
    print("     The base must not be able to translate or rotate.")
    print("  2. Nothing within reach of the selected wheel's tread.")
    print("  3. 12V cutoff is within reach.")
    print("  4. Calibration is complete (run read_only_position_check first if unsure).")
    print("  5. No arm is leaning on the base in a way that loads the wheel.")


def require_confirm_writes(confirm_writes: bool) -> None:
    if not confirm_writes:
        print("\nRefusing to start because --confirm-writes was not provided.")
        print("Re-run with --confirm-writes only after the physical safety setup is reviewed.")
        raise SystemExit(2)


def require_confirmation_phrase() -> None:
    answer = input(f"\nType {CONFIRM_PHRASE!r} to open motor bus and run base-wheel pulse: ")
    if answer.strip() != CONFIRM_PHRASE:
        print("Confirmation did not match. Exiting before opening serial port.")
        raise SystemExit(2)


def require_serial_path() -> None:
    if Path(PORT_RIGHT_BASE).exists():
        return
    print(f"Missing expected serial path:\n  robot_right_base: {PORT_RIGHT_BASE}")
    raise SystemExit(1)


def cap_velocity(value: int) -> int:
    if value == 0:
        raise SystemExit("--velocity must be non-zero (use 0 only internally for stop commands).")
    capped = max(-MAX_VELOCITY_MAGNITUDE, min(MAX_VELOCITY_MAGNITUDE, value))
    if capped != value:
        print(f"  velocity capped from {value:+d} to {capped:+d}")
    return capped


def expected_models(bus: Any) -> dict[int, int]:
    return {motor.id: bus.model_number_table[motor.model] for motor in bus.motors.values()}


def verify_bus(bus: Any, expected_ids: set[int], baudrate: int, retries: int) -> None:
    print(f"\n[robot_right_base] {bus.port}")
    bus.connect(handshake=False)
    bus.set_baudrate(baudrate)
    ids_models = bus.broadcast_ping(num_retry=retries) or {}
    found_ids = set(ids_models)
    if found_ids != expected_ids:
        expected = ",".join(str(mid) for mid in sorted(expected_ids))
        found = ",".join(str(mid) for mid in sorted(found_ids)) or "none"
        raise RuntimeError(f"robot_right_base ID mismatch: expected {expected}; found {found}")
    model_expectations = expected_models(bus)
    wrong_models = {
        mid: (model_expectations[mid], model_number)
        for mid, model_number in ids_models.items()
        if model_expectations[mid] != model_number
    }
    if wrong_models:
        lines = ["robot_right_base model mismatch:"]
        for mid, (exp, fnd) in sorted(wrong_models.items()):
            lines.append(f"  id={mid}: expected model {exp}, found {fnd}")
        raise RuntimeError("\n".join(lines))
    print(f"  verified IDs: {','.join(str(mid) for mid in sorted(found_ids))}")


def disconnect_bus(bus: Any) -> None:
    if not bus.is_connected:
        return
    try:
        bus.disconnect(disable_torque=True)
        print("  robot_right_base: disconnected with torque disabled")
    except Exception as exc:
        print(f"  robot_right_base: warning: disconnect failed: {exc.__class__.__name__}: {exc}")


def main() -> None:
    args = parse_args()
    velocity = cap_velocity(args.velocity)
    print_safety_notice(args.wheel, velocity, args.pulse)
    require_confirm_writes(args.confirm_writes)
    require_serial_path()
    require_confirmation_phrase()

    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    robot = XLerobot(XLerobotConfig(id=args.robot_id, cameras={}))
    if args.wheel not in robot.bus_right_base.motors:
        raise SystemExit(
            f"Wheel {args.wheel!r} not present on robot_right_base bus. "
            f"Available: {sorted(robot.bus_right_base.motors)}"
        )

    bus: FeetechMotorsBus = robot.bus_right_base

    try:
        verify_bus(bus, EXPECTED_RIGHT_BASE_IDS, args.baudrate, args.retries)

        present_velocity = bus.read("Present_Velocity", args.wheel, normalize=False)
        print(f"  initial {args.wheel} Present_Velocity: {present_velocity}")
        if present_velocity != 0:
            print(
                f"  WARNING: wheel is already reporting non-zero velocity ({present_velocity}); "
                "this can happen if the wheel was spun by hand recently."
            )

        bus.disable_torque(args.wheel, num_retry=2)
        bus.write("Operating_Mode", args.wheel, OperatingMode.VELOCITY.value)

        # Prime Goal_Velocity = 0 so torque-on doesn't kick the wheel.
        bus.write("Goal_Velocity", args.wheel, 0, normalize=False)
        bus.enable_torque(args.wheel, num_retry=2)
        print(f"  torque enabled with Goal_Velocity = 0 (no kick)")
        time.sleep(0.1)

        bus.write("Goal_Velocity", args.wheel, velocity, normalize=False)
        print(f"  -> pulsing {args.wheel} at Goal_Velocity = {velocity:+d} for {args.pulse:.2f} s")
        time.sleep(args.pulse)

        bus.write("Goal_Velocity", args.wheel, 0, normalize=False)
        print(f"  -> commanded Goal_Velocity = 0")
        time.sleep(args.stop_wait)

        final_velocity = bus.read("Present_Velocity", args.wheel, normalize=False)
        print(f"  final {args.wheel} Present_Velocity: {final_velocity}")
        if abs(final_velocity) > 5:
            print(
                f"  WARNING: wheel is still moving after stop ({final_velocity}); "
                "lift the base and re-check before further runs."
            )

        print("\nTiny base-wheel test completed successfully.")
    finally:
        print("\nDisconnecting motor bus with torque disabled.")
        if "bus" in locals() and bus.is_connected:
            try:
                # Belt-and-braces: command Goal_Velocity 0 before torque off.
                bus.write("Goal_Velocity", args.wheel, 0, normalize=False)
            except Exception as exc:
                print(f"  warning: final Goal_Velocity=0 write failed: {exc.__class__.__name__}: {exc}")
            try:
                bus.disable_torque(args.wheel, num_retry=5)
                print(f"  {args.wheel}: torque disabled")
            except Exception as exc:
                print(f"  warning: torque-disable failed: {exc.__class__.__name__}: {exc}")
            disconnect_bus(bus)


if __name__ == "__main__":
    main()
