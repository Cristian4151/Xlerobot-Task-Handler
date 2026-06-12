# Xlerobot Task Handler

Working snapshot for running task-oriented XLeRobot experiments from a Raspberry Pi, with the robot kept behind explicit safety gates before any motor-writing script can move hardware.

This repository is focused on the parts I needed for practical task execution:

- pi0.5/OpenPI remote policy inference against an XLeRobot dual-arm setup
- dry-run validation before enabling motors
- guarded arm-control execution with state/action sanity checks
- keyboard/Xbox skill capture for reusable demonstrations
- conversion of raw captures into LeRobot datasets
- RunPod-side mapping and zone-marking utilities
- safer bring-up tools for device checks, calibration repair, and configuration

## Main Additions

### pi0.5 task execution

The pi0.5 workflow lives in `software/examples`.

- `10_pi05_remote_dry_run.py` sends mock, read-only, or camera-backed observations to a remote policy server without writing motor commands.
- `11_pi05_guarded_control.py` runs the policy on the real robot only after explicit arming and `--enable-motor-writes`.
- `pi05_xlerobot_common.py` contains the shared observation packing, websocket policy client, camera readers, joint ordering, limits, calibration frame adapter, and motor write helpers.

Typical dry-run:

```bash
python software/examples/10_pi05_remote_dry_run.py \
  --host <policy-server-host> \
  --read-robot-state \
  --read-cameras \
  --policy-frame-adapter start-offset
```

Guarded control requires an explicit write flag:

```bash
python software/examples/11_pi05_guarded_control.py \
  --host <policy-server-host> \
  --enable-motor-writes
```

Use dry-run first. The guarded runner only commands the 12 arm joints; base and head are not policy-controlled there.

### Skill capture and dataset conversion

The skill-capture path is designed to record demonstrations on the Pi without requiring a working local torch install.

- `12_xbox_skill_capture.py` records raw skill episodes under `skills/<skill>/raw`.
- Keyboard teleop is the default because it avoids the XY IK path that was unreliable during capture.
- Xbox teleop is still available with `--teleop xbox`.
- `13_convert_skill_to_lerobot.py` validates and converts raw episodes into a LeRobot v3 dataset on a machine where torch works.

Record a skill:

```bash
python software/examples/12_xbox_skill_capture.py \
  --skill move_right_hand_to_red_x \
  --teleop keyboard
```

Validate on the Pi without importing torch:

```bash
python software/examples/13_convert_skill_to_lerobot.py \
  --skill move_right_hand_to_red_x \
  --dry-run
```

Convert on a RunPod, laptop, or other machine with torch and LeRobot available:

```bash
python software/examples/13_convert_skill_to_lerobot.py \
  --skill move_right_hand_to_red_x \
  --overwrite
```

### Bring-up and calibration safety

The `bringup` folder contains Pi-specific utilities for checking hardware before running policies.

- `xlerobot_device_map.py` pins camera and serial device paths for this robot.
- `read_only_motor_scan.py`, `read_only_position_check.py`, and `read_only_camera_check.py` are intended to be run before write-capable tools.
- `configure_only.py` runs configuration with explicit confirmation and primes present positions before torque is enabled.
- `pi05_calibration_diagnostic.py` compares calibration ranges against pi0.5 observed ranges.
- `pi05_repair_calibration_ranges.py` repairs selected arm-joint calibration records one at a time, backing up calibration before writes.

Example configure-only command:

```bash
python bringup/configure_only.py --confirm-writes --robot-id xlerobot
```

Do not run write-capable bring-up scripts until the robot is physically supported, wheels are lifted or blocked, grippers are empty, and the 12V cutoff is within reach.

### Mapping bridge

The `mapping` folder contains a lightweight bridge for collecting mapping frames and commands while keeping the Pi side torch-free.

- `mapping_drive.py` drives the base with an Xbox controller and streams the head camera.
- `mapping_common.py` holds the websocket/message utilities shared by Pi and RunPod scripts.
- `runpod_lingbot_server.py` is the RunPod-side websocket server for receiving frames and returning mapping results.
- `zone_mark.py` marks rough 3D zone points from mapping predictions and optional vision-model detections.
- `upload_runpod_bridge.sh` uploads only the RunPod-side mapping bridge files.

Upload the RunPod bridge files:

```bash
RUNPOD_HOST=<host> RUNPOD_PORT=<port> ./upload_runpod_bridge.sh
```

Drive and stream mapping data:

```bash
python mapping/mapping_drive.py \
  --host <runpod-host> \
  --enable-base-writes
```

## Safety Model

The scripts in this snapshot intentionally separate read-only validation from motor-writing execution.

- Read-only checks should pass before any script opens a write path.
- Motor writes require explicit flags such as `--confirm-writes` or `--enable-motor-writes`.
- Guarded control clamps policy actions against observed and physical limits.
- Start-pose and frame-adapter logic exists to avoid sending policy-frame actions directly into a mismatched robot calibration frame.
- Stop/deadman files are supported by the guarded control path for operator intervention.

This code still controls physical hardware. Keep the robot supported, keep clear of pinch points, and keep power cutoff available.

## Repository Layout

```text
bringup/                  Pi hardware checks, configuration, calibration repair
mapping/                  RunPod mapping bridge and zone marking
software/examples/        pi0.5 dry-run, guarded control, skill capture, conversion
software/src/robots/      XLeRobot and two-wheel robot integrations
simulation/               ManiSkill, MuJoCo, and Isaac simulation assets/scripts
web_control/              Remote browser control client/server
XLeVR/                    VR websocket/control utilities
```

## Notes

This snapshot intentionally excludes local planning notes, generated docs builds, private TLS key material, and Markdown files other than this README.

Footnote: this work is based on the original XLeRobot project: https://github.com/Vector-Wangel/XLeRobot
