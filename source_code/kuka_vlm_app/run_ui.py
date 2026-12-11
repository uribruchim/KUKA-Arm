#!/usr/bin/env python3
"""Start the existing UI with an immutable launcher-selected capability mode."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import runpy
import sys


def blocked(*_args, **_kwargs):
    raise RuntimeError(
        "Physical execution is unavailable in demo mode. "
        "Close the application and use the dedicated Physical launcher."
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--mode", choices=("demo", "physical"), required=True)
    parser.add_argument("--ui-script", type=Path, required=True)
    args = parser.parse_args()
    os.environ["KUKA_APP_MODE"] = args.mode
    sys.path.insert(0, str(args.ui_script.resolve().parent))

    if args.mode == "demo":
        # Patch before vlm_ui imports these callbacks by name. This is a hard
        # launcher boundary, not merely a hidden UI control.
        import vlm_ui_backend

        vlm_ui_backend.arm_physical_execution = blocked
        vlm_ui_backend.execute_physical_once = blocked

    runpy.run_path(str(args.ui_script), run_name="__main__")


if __name__ == "__main__":
    main()
