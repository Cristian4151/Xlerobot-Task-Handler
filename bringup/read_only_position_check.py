#!/usr/bin/env python3
"""Read raw Feetech present positions for XLeRobot bring-up.

This intentionally avoids XLerobot.connect(), calibration, configure(), torque
commands, and all motor writes. It only opens serial ports, reads raw
Present_Position values, and closes the ports without disabling torque.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from lerobot.motors import Motor, MotorNormMode
from lerobot.motors.feetech import FeetechMotorsBus

from xlerobot_device_map import FEETECH_BAUDRATE, PORT_LEFT_HEAD, PORT_RIGHT_BASE


def motor(motor_id: int, norm_mode: MotorNormMode = MotorNormMode.RANGE_M100_100) -> Motor:
    return Motor(motor_id, "sts3215", norm_mode)


LEFT_HEAD_MOTORS = {
    "left_arm_shoulder_pan": motor(1),
    "left_arm_shoulder_lift": motor(2),
    "left_arm_elbow_flex": motor(3),
    "left_arm_wrist_flex": motor(4),
    "left_arm_wrist_roll": motor(5),
    "left_arm_gripper": motor(6, MotorNormMode.RANGE_0_100),
    "head_pan": motor(7),
    "head_tilt": motor(8),
}

RIGHT_BASE_MOTORS = {
    "right_arm_shoulder_pan": motor(1),
    "right_arm_shoulder_lift": motor(2),
    "right_arm_elbow_flex": motor(3),
    "right_arm_wrist_flex": motor(4),
    "right_arm_wrist_roll": motor(5),
    "right_arm_gripper": motor(6, MotorNormMode.RANGE_0_100),
    "base_left_wheel": motor(7),
    "base_back_wheel": motor(8),
    "base_right_wheel": motor(9),
}

DEFAULT_BUSES = {
    "robot_left_head": (PORT_LEFT_HEAD, LEFT_HEAD_MOTORS),
    "robot_right_base": (PORT_RIGHT_BASE, RIGHT_BASE_MOTORS),
}


def read_bus(label: str, port: str, motors: dict[str, Motor], baudrate: int, retries: int) -> bool:
    print(f"\n[{label}] {port}")
    if not Path(port).exists():
        print("  missing serial path")
        return False

    bus = FeetechMotorsBus(port=port, motors=motors)
    connected = False
    try:
        bus.connect(handshake=False)
        connected = True
        bus.set_baudrate(baudrate)
        positions = bus.sync_read("Present_Position", normalize=False, num_retry=retries)
    except Exception as exc:  # keep bring-up output useful; do not retry with writes
        print(f"  read failed: {exc.__class__.__name__}: {exc}")
        return False
    finally:
        if connected:
            try:
                bus.disconnect(disable_torque=False)
            except Exception as exc:
                print(f"  warning: close failed: {exc.__class__.__name__}: {exc}")

    for name, value in positions.items():
        print(f"  {name}: {value}")
    print("  result: present positions read successfully")
    return True


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--bus",
        choices=sorted(DEFAULT_BUSES),
        action="append",
        help="Read one bus. May be repeated. Defaults to both buses.",
    )
    parser.add_argument("--baudrate", type=int, default=FEETECH_BAUDRATE)
    parser.add_argument("--retries", type=int, default=0)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    bus_labels = args.bus if args.bus else list(DEFAULT_BUSES)

    print("Read-only Feetech present-position check. No writes are sent.")
    print("Keep wheels lifted or the robot immobilized for powered checks.")

    ok = True
    for label in bus_labels:
        port, motors = DEFAULT_BUSES[label]
        ok = read_bus(label, port, motors, args.baudrate, args.retries) and ok

    if not ok:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
