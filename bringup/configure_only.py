#!/usr/bin/env python3
"""XLeRobot configure-only bring-up utility.

Runs XLerobot.configure() once. Goal_Position and Goal_Velocity are primed to
the current state before the final all-motor `enable_torque()` call. Avoids
XLerobot.connect() camera setup, teleop, action commands, dataset recording, and
pi0.5 inference.

XLerobot.configure() writes the following EEPROM (persistent) registers:

- Return_Delay_Time = 0, Maximum_Acceleration = 254, Acceleration = 254
  on all 17 motors.
- Operating_Mode = POSITION on the 14 head + arm joints, VELOCITY on the
  3 base wheels (no-op if already set).
- P_Coefficient = 16 (factory default 32), I_Coefficient = 0,
  D_Coefficient = 32 on all 17 motors.
- Max_Torque_Limit = 500, Protection_Current = 250, Overload_Torque = 25
  on both grippers.

Then it calls enable_torque() on both buses, energizing all 17 motors.
The script holds for HOLD_S seconds, disables torque, and disconnects.

Usage:
    python bringup/configure_only.py --confirm-writes --robot-id xlerobot
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Any

from xlerobot_device_map import (
    EXPECTED_LEFT_HEAD_IDS,
    EXPECTED_RIGHT_BASE_IDS,
    FEETECH_BAUDRATE,
    PORT_LEFT_HEAD,
    PORT_RIGHT_BASE,
)

CONFIRM_PHRASE = "CONFIGURE XLEROBOT"
HOLD_S = 2.0
POSITION_DRIFT_LIMIT = 10
WHEEL_VELOCITY_LIMIT = 5

POSITION_JOINTS: list[str] = [
    "left_arm_shoulder_pan",
    "left_arm_shoulder_lift",
    "left_arm_elbow_flex",
    "left_arm_wrist_flex",
    "left_arm_wrist_roll",
    "left_arm_gripper",
    "head_pan",
    "head_tilt",
    "right_arm_shoulder_pan",
    "right_arm_shoulder_lift",
    "right_arm_elbow_flex",
    "right_arm_wrist_flex",
    "right_arm_wrist_roll",
    "right_arm_gripper",
]

WHEEL_JOINTS: list[str] = [
    "base_left_wheel",
    "base_back_wheel",
    "base_right_wheel",
]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--robot-id",
        default="xlerobot",
        help="Calibration file id. Defaults to %(default)r.",
    )
    parser.add_argument(
        "--confirm-writes",
        action="store_true",
        help="Required. Acknowledges that this writes EEPROM and energizes all 17 motors.",
    )
    return parser.parse_args()


def print_safety_notice() -> None:
    print("XLeRobot configure-only helper.")
    print("\nThis writes persistent EEPROM settings to all 17 motors:")
    print("  - P_Coefficient = 16 (factory default 32) — affects holding stiffness.")
    print("  - I_Coefficient = 0, D_Coefficient = 32.")
    print("  - Return_Delay_Time = 0, Maximum_Acceleration = 254, Acceleration = 254.")
    print("  - Operating_Mode (POSITION for 14 head/arm, VELOCITY for 3 wheels — no-op if already set).")
    print("  - Max_Torque_Limit = 500, Protection_Current = 250, Overload_Torque = 25 on both grippers.")
    print("Then enables torque on all 17 motors for a brief hold, then disables torque.")
    print("\nBefore continuing, verify all of the following:")
    print("  1. All 3 wheels lifted or mechanically blocked.")
    print("  2. Both arms physically supported in safe poses, away from body.")
    print("  3. Head clear to rotate.")
    print("  4. Both grippers empty.")
    print("  5. 12V cutoff within reach.")
    print("  6. read_only_position_check passed recently.")


def require_confirm_writes(confirm_writes: bool) -> None:
    if not confirm_writes:
        print("\nRefusing to start because --confirm-writes was not provided.")
        print("Re-run with --confirm-writes only after the physical safety setup is reviewed.")
        raise SystemExit(2)


def require_confirmation_phrase() -> None:
    answer = input(f"\nType {CONFIRM_PHRASE!r} to open motor buses and run configure: ")
    if answer.strip() != CONFIRM_PHRASE:
        print("Confirmation did not match. Exiting before opening serial ports.")
        raise SystemExit(2)


def require_serial_paths() -> None:
    missing = []
    for label, port in (
        ("robot_left_head", PORT_LEFT_HEAD),
        ("robot_right_base", PORT_RIGHT_BASE),
    ):
        if not Path(port).exists():
            missing.append((label, port))
    if not missing:
        return
    print("Missing expected serial paths:")
    for label, port in missing:
        print(f"  {label}: {port}")
    raise SystemExit(1)


def expected_models(bus: Any) -> dict[int, int]:
    return {motor.id: bus.model_number_table[motor.model] for motor in bus.motors.values()}


def verify_bus(label: str, bus: Any, expected_ids: set[int]) -> None:
    print(f"\n[{label}] {bus.port}")
    bus.connect(handshake=False)
    bus.set_baudrate(FEETECH_BAUDRATE)
    ids_models = bus.broadcast_ping(num_retry=0) or {}
    found_ids = set(ids_models)
    if found_ids != expected_ids:
        expected = ",".join(str(mid) for mid in sorted(expected_ids))
        found = ",".join(str(mid) for mid in sorted(found_ids)) or "none"
        raise RuntimeError(f"{label} ID mismatch: expected {expected}; found {found}")
    model_expectations = expected_models(bus)
    wrong = {
        mid: (model_expectations[mid], mn)
        for mid, mn in ids_models.items()
        if model_expectations[mid] != mn
    }
    if wrong:
        lines = [f"{label} model mismatch:"]
        for mid, (exp, fnd) in sorted(wrong.items()):
            lines.append(f"  id={mid}: expected model {exp}, found {fnd}")
        raise RuntimeError("\n".join(lines))
    print(f"  verified IDs: {','.join(str(mid) for mid in sorted(found_ids))}")


def bus_for_joint(robot: Any, joint: str) -> Any:
    if joint in robot.bus_left_head.motors:
        return robot.bus_left_head
    if joint in robot.bus_right_base.motors:
        return robot.bus_right_base
    raise SystemExit(f"Joint {joint!r} not present on either bus.")


def disconnect_bus(label: str, bus: Any) -> None:
    if not bus.is_connected:
        return
    try:
        bus.disconnect(disable_torque=True)
        print(f"  {label}: disconnected with torque disabled")
    except Exception as exc:
        print(f"  {label}: warning: disconnect failed: {exc.__class__.__name__}: {exc}")


def main() -> None:
    args = parse_args()
    print_safety_notice()
    require_confirm_writes(args.confirm_writes)
    require_serial_paths()
    require_confirmation_phrase()

    from lerobot.robots.xlerobot import XLerobot, XLerobotConfig

    robot = XLerobot(XLerobotConfig(id=args.robot_id, cameras={}))

    try:
        verify_bus("robot_left_head", robot.bus_left_head, EXPECTED_LEFT_HEAD_IDS)
        verify_bus("robot_right_base", robot.bus_right_base, EXPECTED_RIGHT_BASE_IDS)

        # Start with torque off so Goal_* priming cannot move a motor.
        robot.bus_left_head.disable_torque(num_retry=2)
        robot.bus_right_base.disable_torque(num_retry=2)
        print("\nDefensive disable_torque on both buses: done.")

        print("\nReading present state before configure()...")
        positions_before: dict[str, int] = {}
        for joint in POSITION_JOINTS:
            bus = bus_for_joint(robot, joint)
            positions_before[joint] = bus.read("Present_Position", joint, normalize=False)
            print(f"  {joint}: {positions_before[joint]}")
        velocities_before: dict[str, int] = {}
        for wheel in WHEEL_JOINTS:
            v = robot.bus_right_base.read("Present_Velocity", wheel, normalize=False)
            velocities_before[wheel] = v
            print(f"  {wheel}: Present_Velocity = {v}")
            if v != 0:
                raise RuntimeError(
                    f"{wheel} reports Present_Velocity={v} before configure(); "
                    "lift the base and re-check before continuing."
                )

        print("\nPriming Goal_Position = Present_Position on 14 position joints; "
              "Goal_Velocity = 0 on 3 wheels.")
        for joint, pos in positions_before.items():
            bus = bus_for_joint(robot, joint)
            bus.write("Goal_Position", joint, pos, normalize=False, num_retry=2)
        for wheel in WHEEL_JOINTS:
            robot.bus_right_base.write("Goal_Velocity", wheel, 0, normalize=False, num_retry=2)

        print("\nCalling XLerobot.configure() — writes EEPROM and enables torque on all 17 motors.")
        robot.configure()
        print(f"Holding torque-enabled for {HOLD_S:.1f} s...")
        time.sleep(HOLD_S)

        print("\nReading state after configure() hold:")
        drift_warnings: list[str] = []
        for joint in POSITION_JOINTS:
            bus = bus_for_joint(robot, joint)
            after = bus.read("Present_Position", joint, normalize=False)
            delta = after - positions_before[joint]
            tag = ""
            if abs(delta) > POSITION_DRIFT_LIMIT:
                tag = f"  WARNING: drift {delta:+d} > {POSITION_DRIFT_LIMIT}"
                drift_warnings.append(f"{joint} drift {delta:+d}")
            print(f"  {joint}: {after}  (delta {delta:+d}){tag}")
        wheel_warnings: list[str] = []
        for wheel in WHEEL_JOINTS:
            v = robot.bus_right_base.read("Present_Velocity", wheel, normalize=False)
            tag = ""
            if abs(v) > WHEEL_VELOCITY_LIMIT:
                tag = f"  WARNING: |v|={abs(v)} > {WHEEL_VELOCITY_LIMIT}"
                wheel_warnings.append(f"{wheel} Present_Velocity={v}")
            print(f"  {wheel}: Present_Velocity = {v}{tag}")

        if drift_warnings or wheel_warnings:
            print("\nConfigure-only completed with warnings:")
            for w in drift_warnings + wheel_warnings:
                print(f"  - {w}")
        else:
            print("\nConfigure-only test completed successfully (no drift, no wheel motion).")
    finally:
        print("\nDisabling torque and disconnecting both buses.")
        for label, bus in (
            ("robot_left_head", robot.bus_left_head),
            ("robot_right_base", robot.bus_right_base),
        ):
            try:
                if bus.is_connected:
                    bus.disable_torque(num_retry=5)
                    print(f"  {label}: torque disabled")
            except Exception as exc:
                print(f"  {label}: warning: torque-disable failed: {exc.__class__.__name__}: {exc}")
            disconnect_bus(label, bus)


if __name__ == "__main__":
    main()
