#!/usr/bin/env python3
"""Keyboard-first entrypoint for the XLeRobot skill recorder.

The implementation remains in ``12_xbox_skill_capture.py`` for compatibility
with existing commands and project notes.
"""

from __future__ import annotations

import importlib.util
import sys
from pathlib import Path


def main() -> None:
    impl_path = Path(__file__).with_name("12_xbox_skill_capture.py")
    spec = importlib.util.spec_from_file_location("xlerobot_skill_capture_impl", impl_path)
    if spec is None or spec.loader is None:
        raise RuntimeError(f"Unable to load recorder implementation from {impl_path}")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module
    spec.loader.exec_module(module)
    module.main()


if __name__ == "__main__":
    main()
