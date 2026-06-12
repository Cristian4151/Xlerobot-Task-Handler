# To Run on the host
'''
PYTHONPATH=src python -m lerobot.robots.xlerobot.xlerobot_host --robot.id=my_xlerobot
'''

# To Run the teleop:
'''
PYTHONPATH=src python -m examples.xlerobot.teleoperate_XBOX
'''

import os
import time
import numpy as np
import math

# pygame joystick input reads /dev/input/event* through udev.
os.environ.setdefault("SDL_VIDEODRIVER", "dummy")
import pygame

from lerobot.robots.xlerobot import XLerobotConfig, XLerobot
from lerobot.model.SO101Robot import SO101Kinematics


# Rerun imports torch through lerobot.types; torch fails on this Pi.
# Run visualization from a machine with a working torch install.
def _init_rerun(*args, **kwargs):
    pass


def log_rerun_data(*args, **kwargs):
    pass

# Keymaps (semantic action: controller mapping) - Intuitive human control
LEFT_KEYMAP = {
    # Left stick controls left arm XY (when not pressed)
    'x+': 'left_stick_up', 'x-': 'left_stick_down',
    'y+': 'left_stick_right', 'y-': 'left_stick_left',
    # Left stick pressed controls left arm shoulder_pan
    'shoulder_pan+': 'left_stick_pressed_right', 'shoulder_pan-': 'left_stick_pressed_left',
    # LB pressed controls left arm pitch and wrist_roll
    'pitch+': 'lb_up', 'pitch-': 'lb_down',
    'wrist_roll+': 'lb_right', 'wrist_roll-': 'lb_left',
    # Left trigger controls left gripper
    'gripper+': 'left_trigger',
    # Head motors
    "head_motor_1+": 'b', "head_motor_1-": 'x',
    "head_motor_2+": 'a', "head_motor_2-": 'y',
}
RIGHT_KEYMAP = {
    # Right stick controls right arm XY (when not pressed)
    'x+': 'right_stick_up', 'x-': 'right_stick_down',
    'y+': 'right_stick_right', 'y-': 'right_stick_left',
    # Right stick pressed controls right arm shoulder_pan
    'shoulder_pan+': 'right_stick_pressed_right', 'shoulder_pan-': 'right_stick_pressed_left',
    # RB pressed controls right arm pitch and wrist_roll
    'pitch+': 'rb_up', 'pitch-': 'rb_down',
    'wrist_roll+': 'rb_right', 'wrist_roll-': 'rb_left',
    # Right trigger controls right gripper
    'gripper+': 'right_trigger',
}

# Base control keymap - D-pad drives the omni base in translation only.
BASE_KEYMAP = {
    'forward': 'dpad_up', 'backward': 'dpad_down',
    'left': 'dpad_left', 'right': 'dpad_right',
}

# Global reset key for all components
RESET_KEY = 'back'

# SDL reports this Xbox Series X controller as:
#   0/1 = left stick X/Y, 2/3 = right stick X/Y.
# On this Pi/controller pairing, the trigger axes are reversed relative to
# the physical trigger labels: raw axis 5 is LT, raw axis 4 is RT.
# Triggers rest at -1.0 and rise when pressed.
LEFT_STICK_X_AXIS = 0
LEFT_STICK_Y_AXIS = 1
RIGHT_STICK_X_AXIS = 2
RIGHT_STICK_Y_AXIS = 3
LEFT_TRIGGER_AXIS = 5
RIGHT_TRIGGER_AXIS = 4
AXIS_DEADZONE = 0.5
TRIGGER_THRESHOLD = 0.5

LEFT_JOINT_MAP = {
    "shoulder_pan": "left_arm_shoulder_pan",
    "shoulder_lift": "left_arm_shoulder_lift",
    "elbow_flex": "left_arm_elbow_flex",
    "wrist_flex": "left_arm_wrist_flex",
    "wrist_roll": "left_arm_wrist_roll",
    "gripper": "left_arm_gripper",
}
RIGHT_JOINT_MAP = {
    "shoulder_pan": "right_arm_shoulder_pan",
    "shoulder_lift": "right_arm_shoulder_lift",
    "elbow_flex": "right_arm_elbow_flex",
    "wrist_flex": "right_arm_wrist_flex",
    "wrist_roll": "right_arm_wrist_roll",
    "gripper": "right_arm_gripper",
}

HEAD_MOTOR_MAP = {
    "head_motor_1": "head_pan",
    "head_motor_2": "head_tilt",
}

class SimpleHeadControl:
    def __init__(self, initial_obs, kp=0.2):
        self.kp = kp
        self.degree_step = 1
        # Initialize head motor positions from observation using the real
        # robot motor names (HEAD_MOTOR_MAP value side) so first-frame target
        # equals present position and there is no startup drift toward zero.
        self.target_positions = {
            motor: initial_obs.get(f"{HEAD_MOTOR_MAP[motor]}.pos", 0.0)
            for motor in HEAD_MOTOR_MAP
        }
        self.zero_pos = dict.fromkeys(HEAD_MOTOR_MAP, 0.0)

    def move_to_zero_position(self, robot):
        self.target_positions = self.zero_pos.copy()
        action = self.p_control_action(robot)
        robot.send_action(action)

    def handle_keys(self, key_state):
        if key_state.get('head_motor_1+'):
            self.target_positions["head_motor_1"] += self.degree_step
            print(f"[HEAD] head_motor_1: {self.target_positions['head_motor_1']}")
        if key_state.get('head_motor_1-'):
            self.target_positions["head_motor_1"] -= self.degree_step
            print(f"[HEAD] head_motor_1: {self.target_positions['head_motor_1']}")
        if key_state.get('head_motor_2+'):
            self.target_positions["head_motor_2"] += self.degree_step
            print(f"[HEAD] head_motor_2: {self.target_positions['head_motor_2']}")
        if key_state.get('head_motor_2-'):
            self.target_positions["head_motor_2"] -= self.degree_step
            print(f"[HEAD] head_motor_2: {self.target_positions['head_motor_2']}")

    def p_control_action(self, robot):
        obs = robot.get_observation()
        action = {}
        for motor in self.target_positions:
            current = obs.get(f"{HEAD_MOTOR_MAP[motor]}.pos", 0.0)
            error = self.target_positions[motor] - current
            control = self.kp * error
            action[f"{HEAD_MOTOR_MAP[motor]}.pos"] = current + control
        return action

class SimpleTeleopArm:
    def __init__(self, kinematics, joint_map, initial_obs, prefix="left", kp=0.2):
        self.kinematics = kinematics
        self.joint_map = joint_map
        self.prefix = prefix  # To distinguish left and right arm
        self.kp = kp
        # Initial joint positions
        self.joint_positions = {
            "shoulder_pan": initial_obs[f"{prefix}_arm_shoulder_pan.pos"],
            "shoulder_lift": initial_obs[f"{prefix}_arm_shoulder_lift.pos"],
            "elbow_flex": initial_obs[f"{prefix}_arm_elbow_flex.pos"],
            "wrist_flex": initial_obs[f"{prefix}_arm_wrist_flex.pos"],
            "wrist_roll": initial_obs[f"{prefix}_arm_wrist_roll.pos"],
            "gripper": initial_obs[f"{prefix}_arm_gripper.pos"],
        }
        # Set initial x/y to fixed values
        self.current_x = 0.1629
        self.current_y = 0.1131
        self.pitch = 0.0
        self.gripper_closed = False
        # Set the degree step and xy step
        self.degree_step = 2
        self.xy_step = 0.005
        # Neutral controller state should hold the current pose, not drive to zero.
        self.target_positions = self.joint_positions.copy()
        self.zero_pos = {
            'shoulder_pan': 0.0,
            'shoulder_lift': 0.0,
            'elbow_flex': 0.0,
            'wrist_flex': 0.0,
            'wrist_roll': 0.0,
            'gripper': 0.0
        }

    def move_to_zero_position(self, robot):
        print(f"[{self.prefix}] Moving to Zero Position: {self.zero_pos} ......")
        self.target_positions = self.zero_pos.copy()  # Use copy to avoid reference issues
        
        # Reset kinematic variables to their initial state
        self.current_x = 0.1629
        self.current_y = 0.1131
        self.pitch = 0.0
        
        # Don't let handle_keys recalculate wrist_flex - set it explicitly
        self.target_positions["wrist_flex"] = 0.0
        
        action = self.p_control_action(robot)
        robot.send_action(action)

    def handle_keys(self, key_state):
        # Joint increments
        if key_state.get('shoulder_pan+'):
            self.target_positions["shoulder_pan"] += self.degree_step
            print(f"[{self.prefix}] shoulder_pan: {self.target_positions['shoulder_pan']}")
        if key_state.get('shoulder_pan-'):
            self.target_positions["shoulder_pan"] -= self.degree_step
            print(f"[{self.prefix}] shoulder_pan: {self.target_positions['shoulder_pan']}")
        if key_state.get('wrist_roll+'):
            self.target_positions["wrist_roll"] += self.degree_step
            print(f"[{self.prefix}] wrist_roll: {self.target_positions['wrist_roll']}")
        if key_state.get('wrist_roll-'):
            self.target_positions["wrist_roll"] -= self.degree_step
            print(f"[{self.prefix}] wrist_roll: {self.target_positions['wrist_roll']}")
        
        # Trigger held closes the gripper; release opens it again.
        if key_state.get('gripper+'):
            self.target_positions["gripper"] = 2
            if not self.gripper_closed:
                print(f"[{self.prefix}] gripper: CLOSED")
            self.gripper_closed = True
        elif self.gripper_closed:
            self.target_positions["gripper"] = 90
            print(f"[{self.prefix}] gripper: OPEN")
            self.gripper_closed = False
        
        if key_state.get('pitch+'):
            self.pitch += self.degree_step
            print(f"[{self.prefix}] pitch: {self.pitch}")
        if key_state.get('pitch-'):
            self.pitch -= self.degree_step
            print(f"[{self.prefix}] pitch: {self.pitch}")

        # XY plane (IK)
        moved = False
        if key_state.get('x+'):
            self.current_x += self.xy_step
            moved = True
            print(f"[{self.prefix}] x+: {self.current_x:.4f}, y: {self.current_y:.4f}")
        if key_state.get('x-'):
            self.current_x -= self.xy_step
            moved = True
            print(f"[{self.prefix}] x-: {self.current_x:.4f}, y: {self.current_y:.4f}")
        if key_state.get('y+'):
            self.current_y += self.xy_step
            moved = True
            print(f"[{self.prefix}] x: {self.current_x:.4f}, y+: {self.current_y:.4f}")
        if key_state.get('y-'):
            self.current_y -= self.xy_step
            moved = True
            print(f"[{self.prefix}] x: {self.current_x:.4f}, y-: {self.current_y:.4f}")
        if moved:
            joint2, joint3 = self.kinematics.inverse_kinematics(self.current_x, self.current_y)
            self.target_positions["shoulder_lift"] = joint2
            self.target_positions["elbow_flex"] = joint3
            print(f"[{self.prefix}] shoulder_lift: {joint2}, elbow_flex: {joint3}")

        # Wrist flex is always coupled to pitch and the other two
        self.target_positions["wrist_flex"] = (
            -self.target_positions["shoulder_lift"]
            -self.target_positions["elbow_flex"]
            + self.pitch
        )
        # print(f"[{self.prefix}] wrist_flex: {self.target_positions['wrist_flex']}")

    def p_control_action(self, robot):
        obs = robot.get_observation()
        current = {j: obs[f"{self.prefix}_arm_{j}.pos"] for j in self.joint_map}
        action = {}
        for j in self.target_positions:
            error = self.target_positions[j] - current[j]
            control = self.kp * error
            action[f"{self.joint_map[j]}.pos"] = current[j] + control
        return action
    

# --- XBOX Controller Mapping ---
def get_xbox_key_state(joystick, keymap):
    """
    Map XBOX controller state to semantic action booleans using the provided keymap.
    """
    # Read axes, buttons, hats
    axes = [joystick.get_axis(i) for i in range(joystick.get_numaxes())]
    buttons = [joystick.get_button(i) for i in range(joystick.get_numbuttons())]
    hats = joystick.get_hat(0) if joystick.get_numhats() > 0 else (0, 0)
    
    # Get stick pressed states
    left_stick_pressed = bool(buttons[9]) if len(buttons) > 9 else False
    right_stick_pressed = bool(buttons[10]) if len(buttons) > 10 else False
    lb_pressed = bool(buttons[4]) if len(buttons) > 4 else False
    rb_pressed = bool(buttons[5]) if len(buttons) > 5 else False

    # Map controller state to semantic actions
    state = {}
    for action, control in keymap.items():
        if control == 'left_trigger':
            state[action] = axes[LEFT_TRIGGER_AXIS] > TRIGGER_THRESHOLD if len(axes) > LEFT_TRIGGER_AXIS else False
        elif control == 'right_trigger':
            state[action] = axes[RIGHT_TRIGGER_AXIS] > TRIGGER_THRESHOLD if len(axes) > RIGHT_TRIGGER_AXIS else False
        elif control == 'a':
            state[action] = bool(buttons[0])
        elif control == 'b':
            state[action] = bool(buttons[1])
        elif control == 'x':
            state[action] = bool(buttons[2])
        elif control == 'y':
            state[action] = bool(buttons[3])
        elif control == 'back':
            state[action] = bool(buttons[6])
        elif control == 'dpad_up':
            state[action] = hats[1] == 1
        elif control == 'dpad_down':
            state[action] = hats[1] == -1
        elif control == 'dpad_left':
            state[action] = hats[0] == -1
        elif control == 'dpad_right':
            state[action] = hats[0] == 1
        # Left stick controls (when not pressed)
        elif control == 'left_stick_up':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[LEFT_STICK_Y_AXIS] < -AXIS_DEADZONE) if len(axes) > LEFT_STICK_Y_AXIS else False
        elif control == 'left_stick_down':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[LEFT_STICK_Y_AXIS] > AXIS_DEADZONE) if len(axes) > LEFT_STICK_Y_AXIS else False
        elif control == 'left_stick_left':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[LEFT_STICK_X_AXIS] < -AXIS_DEADZONE) if len(axes) > LEFT_STICK_X_AXIS else False
        elif control == 'left_stick_right':
            state[action] = (not left_stick_pressed) and (not lb_pressed) and (axes[LEFT_STICK_X_AXIS] > AXIS_DEADZONE) if len(axes) > LEFT_STICK_X_AXIS else False
        # Right stick controls (when not pressed)
        elif control == 'right_stick_up':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[RIGHT_STICK_Y_AXIS] < -AXIS_DEADZONE) if len(axes) > RIGHT_STICK_Y_AXIS else False
        elif control == 'right_stick_down':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[RIGHT_STICK_Y_AXIS] > AXIS_DEADZONE) if len(axes) > RIGHT_STICK_Y_AXIS else False
        elif control == 'right_stick_left':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[RIGHT_STICK_X_AXIS] < -AXIS_DEADZONE) if len(axes) > RIGHT_STICK_X_AXIS else False
        elif control == 'right_stick_right':
            state[action] = (not right_stick_pressed) and (not rb_pressed) and (axes[RIGHT_STICK_X_AXIS] > AXIS_DEADZONE) if len(axes) > RIGHT_STICK_X_AXIS else False
        # Left stick pressed controls
        elif control == 'left_stick_pressed_right':
            state[action] = left_stick_pressed and (not lb_pressed) and (axes[LEFT_STICK_X_AXIS] > AXIS_DEADZONE) if len(axes) > LEFT_STICK_X_AXIS else False
        elif control == 'left_stick_pressed_left':
            state[action] = left_stick_pressed and (not lb_pressed) and (axes[LEFT_STICK_X_AXIS] < -AXIS_DEADZONE) if len(axes) > LEFT_STICK_X_AXIS else False
        # Right stick pressed controls
        elif control == 'right_stick_pressed_right':
            state[action] = right_stick_pressed and (not rb_pressed) and (axes[RIGHT_STICK_X_AXIS] > AXIS_DEADZONE) if len(axes) > RIGHT_STICK_X_AXIS else False
        elif control == 'right_stick_pressed_left':
            state[action] = right_stick_pressed and (not rb_pressed) and (axes[RIGHT_STICK_X_AXIS] < -AXIS_DEADZONE) if len(axes) > RIGHT_STICK_X_AXIS else False
        # LB pressed controls (only when stick is moved)
        elif control == 'lb_up':
            state[action] = lb_pressed and (abs(axes[LEFT_STICK_Y_AXIS]) > AXIS_DEADZONE) and (axes[LEFT_STICK_Y_AXIS] < -AXIS_DEADZONE) if len(axes) > LEFT_STICK_Y_AXIS else False
        elif control == 'lb_down':
            state[action] = lb_pressed and (abs(axes[LEFT_STICK_Y_AXIS]) > AXIS_DEADZONE) and (axes[LEFT_STICK_Y_AXIS] > AXIS_DEADZONE) if len(axes) > LEFT_STICK_Y_AXIS else False
        elif control == 'lb_right':
            state[action] = lb_pressed and (abs(axes[LEFT_STICK_X_AXIS]) > AXIS_DEADZONE) and (axes[LEFT_STICK_X_AXIS] > AXIS_DEADZONE) if len(axes) > LEFT_STICK_X_AXIS else False
        elif control == 'lb_left':
            state[action] = lb_pressed and (abs(axes[LEFT_STICK_X_AXIS]) > AXIS_DEADZONE) and (axes[LEFT_STICK_X_AXIS] < -AXIS_DEADZONE) if len(axes) > LEFT_STICK_X_AXIS else False
        # RB pressed controls (only when stick is moved)
        elif control == 'rb_up':
            state[action] = rb_pressed and (abs(axes[RIGHT_STICK_Y_AXIS]) > AXIS_DEADZONE) and (axes[RIGHT_STICK_Y_AXIS] < -AXIS_DEADZONE) if len(axes) > RIGHT_STICK_Y_AXIS else False
        elif control == 'rb_down':
            state[action] = rb_pressed and (abs(axes[RIGHT_STICK_Y_AXIS]) > AXIS_DEADZONE) and (axes[RIGHT_STICK_Y_AXIS] > AXIS_DEADZONE) if len(axes) > RIGHT_STICK_Y_AXIS else False
        elif control == 'rb_right':
            state[action] = rb_pressed and (abs(axes[RIGHT_STICK_X_AXIS]) > AXIS_DEADZONE) and (axes[RIGHT_STICK_X_AXIS] > AXIS_DEADZONE) if len(axes) > RIGHT_STICK_X_AXIS else False
        elif control == 'rb_left':
            state[action] = rb_pressed and (abs(axes[RIGHT_STICK_X_AXIS]) > AXIS_DEADZONE) and (axes[RIGHT_STICK_X_AXIS] < -AXIS_DEADZONE) if len(axes) > RIGHT_STICK_X_AXIS else False
        else:
            state[action] = False
    return state

def get_base_action(joystick, robot):
    """
    Get base action from XBOX controller input.

    D-pad controls translation only: up/down forward/back, left/right strafe.
    Rotation is intentionally left unmapped for this bring-up pass.
    """
    hats = joystick.get_hat(0) if joystick.get_numhats() > 0 else (0, 0)

    speed_setting = robot.speed_levels[robot.speed_index]
    xy_speed = speed_setting["xy"]

    x_cmd = 0.0
    y_cmd = 0.0

    if hats[1] == 1:   # D-pad up
        x_cmd += xy_speed
    if hats[1] == -1:  # D-pad down
        x_cmd -= xy_speed
    if hats[0] == -1:  # D-pad left
        y_cmd += xy_speed
    if hats[0] == 1:   # D-pad right
        y_cmd -= xy_speed

    return {"x.vel": x_cmd, "y.vel": y_cmd, "theta.vel": 0.0}

def get_base_speed_control(joystick, robot):
    """
    Edge-triggered base speed control.

    LB alone decreases speed, RB alone increases speed. Bumpers used with sticks
    remain arm modifiers and do not change base speed.
    """
    axes = [joystick.get_axis(i) for i in range(joystick.get_numaxes())]
    buttons = [joystick.get_button(i) for i in range(joystick.get_numbuttons())]
    hats = joystick.get_hat(0) if joystick.get_numhats() > 0 else (0, 0)

    lb_pressed = bool(buttons[4]) if len(buttons) > 4 else False
    rb_pressed = bool(buttons[5]) if len(buttons) > 5 else False

    sticks_neutral = not any(
        len(axes) > idx and abs(axes[idx]) > AXIS_DEADZONE
        for idx in (LEFT_STICK_X_AXIS, LEFT_STICK_Y_AXIS, RIGHT_STICK_X_AXIS, RIGHT_STICK_Y_AXIS)
    )
    dpad_neutral = hats == (0, 0)

    speed_step = 0
    if sticks_neutral and dpad_neutral:
        if lb_pressed and not rb_pressed:
            speed_step = -1
        elif rb_pressed and not lb_pressed:
            speed_step = 1

    last_speed_step = getattr(get_base_speed_control, "_last_speed_step", 0)
    if speed_step != 0 and last_speed_step == 0:
        old_index = robot.speed_index
        robot.speed_index = max(0, min(robot.speed_index + speed_step, len(robot.speed_levels) - 1))
        if robot.speed_index != old_index:
            print(f"[BASE] Speed level {robot.speed_index + 1}: {robot.speed_levels[robot.speed_index]}")
    get_base_speed_control._last_speed_step = speed_step


def main():
    FPS = 30
    # id="xlerobot" matches the calibration file at
    # ~/.cache/huggingface/lerobot/calibration/robots/xlerobot/xlerobot.json.
    # Without it, robot.id defaults to None and the calibration path becomes
    # .../xlerobot/None.json, which doesn't exist and triggers manual recalibration.
    robot_config = XLerobotConfig(id="xlerobot")
    robot = XLerobot(robot_config)
    try:
        robot.connect()
        print(f"[MAIN] Successfully connected to robot")
    except Exception as e:
        print(f"[MAIN] Failed to connect to robot: {e}")
        print(robot_config)
        print(robot)
        return

    _init_rerun(session_name="xlerobot_teleop_xbox")

    # Init XBOX controller
    pygame.init()
    pygame.joystick.init()
    if pygame.joystick.get_count() == 0:
        print("No XBOX controller detected!")
        return
    joystick = pygame.joystick.Joystick(0)
    joystick.init()
    print(f"[MAIN] Using controller: {joystick.get_name()}")

    # Init the arm and head instances
    obs = robot.get_observation()
    kin_left = SO101Kinematics()
    kin_right = SO101Kinematics()
    left_arm = SimpleTeleopArm(kin_left, LEFT_JOINT_MAP, obs, prefix="left")
    right_arm = SimpleTeleopArm(kin_right, RIGHT_JOINT_MAP, obs, prefix="right")
    head_control = SimpleHeadControl(obs)

    print("[MAIN] Holding current arm/head pose. Zero reset is disabled for bring-up.")

    try:
        while True:
            pygame.event.pump()
            left_key_state = get_xbox_key_state(joystick, LEFT_KEYMAP)
            right_key_state = get_xbox_key_state(joystick, RIGHT_KEYMAP)
            
            # Check for global reset (back button)
            buttons = [joystick.get_button(i) for i in range(joystick.get_numbuttons())]
            global_reset = bool(buttons[6]) if len(buttons) > 6 else False
            
            # Handle global reset for all components
            if global_reset:
                print("[MAIN] Back button pressed; zero reset is disabled for bring-up. Stopping base.")
                robot.stop_base()
                continue

            # Handle both arms separately and simultaneously
            left_arm.handle_keys(left_key_state)
            right_arm.handle_keys(right_key_state)
            head_control.handle_keys(left_key_state)  # Head controlled by left arm keymap

            left_action = left_arm.p_control_action(robot)
            right_action = right_arm.p_control_action(robot)
            head_action = head_control.p_control_action(robot)

            # Get base action and speed control from controller
            get_base_speed_control(joystick, robot)
            base_action = get_base_action(joystick, robot)

            # Merge all actions
            action = {**left_action, **right_action, **head_action, **base_action}
            robot.send_action(action)

            obs = robot.get_observation()
            log_rerun_data(obs, action)
            time.sleep(1.0 / FPS)
    finally:
        robot.disconnect()
        print("Teleoperation ended.")

if __name__ == "__main__":
    main()
