"""Stable device paths for this Raspberry Pi XLeRobot bring-up."""

HEAD_CAMERA = "/dev/v4l/by-path/platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.1:1.0-video-index0"
LEFT_WRIST_CAMERA = "/dev/v4l/by-path/platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.2.3:1.0-video-index0"
RIGHT_WRIST_CAMERA = "/dev/v4l/by-path/platform-fd500000.pcie-pci-0000:01:00.0-usb-0:1.2.2:1.0-video-index0"

ROBOT_LEFT_HEAD_CONTROLLER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5AB0158655-if00"
ROBOT_RIGHT_BASE_CONTROLLER = "/dev/serial/by-id/usb-1a86_USB_Single_Serial_5A7C123106-if00"

# Verified by powered read-only ID scan and manual side check.
PORT_LEFT_HEAD = ROBOT_LEFT_HEAD_CONTROLLER
PORT_RIGHT_BASE = ROBOT_RIGHT_BASE_CONTROLLER

# Legacy pi05_dual_arm names for the same physical buses.
PORT_RIGHT_HEAD = PORT_LEFT_HEAD
PORT_LEFT_BASE = PORT_RIGHT_BASE

CAMERA_WIDTH = 640
CAMERA_HEIGHT = 480
CAMERA_FPS = 15
CAMERA_FOURCC = "MJPG"

FEETECH_BAUDRATE = 1_000_000

# Robot-relative grouping for the 3-omniwheel XLeRobot.
EXPECTED_LEFT_HEAD_IDS = {1, 2, 3, 4, 5, 6, 7, 8}
EXPECTED_RIGHT_BASE_IDS = {1, 2, 3, 4, 5, 6, 7, 8, 9}

# Legacy branch-topology aliases.
EXPECTED_RIGHT_HEAD_IDS = EXPECTED_LEFT_HEAD_IDS
EXPECTED_LEFT_BASE_IDS = EXPECTED_RIGHT_BASE_IDS
