#!/usr/bin/env python3
"""Validate the launcher configuration and print shell-safe assignments."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import shlex
import sys


def fail(message: str) -> "NoReturn":
    raise ValueError(message)


def require_string(mapping, key, section):
    value = mapping.get(key)
    if not isinstance(value, str) or not value.strip():
        fail(f"{section}.{key} must be a non-empty string")
    return value


def require_int(mapping, key, section, minimum, maximum):
    value = mapping.get(key)
    if isinstance(value, bool) or not isinstance(value, int):
        fail(f"{section}.{key} must be an integer")
    if not minimum <= value <= maximum:
        fail(f"{section}.{key} must be in [{minimum}, {maximum}]")
    return value


def assignment(name, value):
    return f"{name}={shlex.quote(str(value))}"


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("config", type=Path)
    args = parser.parse_args()

    try:
        data = json.loads(args.config.read_text(encoding="utf-8"))
        if data.get("schema_version") != 1:
            fail("schema_version must be 1")
        app = data.get("app")
        runtime = data.get("runtime")
        security = data.get("security")
        if not all(isinstance(item, dict) for item in (app, runtime, security)):
            fail("app, runtime, and security must be JSON objects")

        host = require_string(app, "host", "app")
        allowed_hosts = security.get("allowed_hosts")
        if not isinstance(allowed_hosts, list) or host not in allowed_hosts:
            fail("app.host must be explicitly listed in security.allowed_hosts")
        if host != "127.0.0.1":
            fail("the current UI requires app.host to be 127.0.0.1")
        if security.get("allow_gradio_share") is not False:
            fail("security.allow_gradio_share must remain false")
        if security.get("default_mode") not in {"demo", "physical"}:
            fail("security.default_mode must be demo or physical")

        port = require_int(app, "port", "app", 1024, 65535)
        if port != 7860:
            fail("the current UI requires app.port to be 7860")
        values = {
            "APP_HOST": host,
            "APP_PORT": port,
            "HEALTH_TIMEOUT": require_int(
                app, "health_timeout_seconds", "app", 5, 300
            ),
            "ARTIFACT_ROOT": require_string(app, "artifact_root", "app"),
            "LOG_ROOT": require_string(app, "log_root", "app"),
            "LOCK_FILE": require_string(app, "lock_file", "app"),
            "ROS_SETUP": require_string(runtime, "ros_setup", "runtime"),
            "WORKSPACE_SETUP": require_string(
                runtime, "workspace_setup", "runtime"
            ),
            "VLM_PYTHON": require_string(runtime, "vlm_python", "runtime"),
            "UI_SCRIPT": require_string(runtime, "ui_script", "runtime"),
            "DEFAULT_MODE": security["default_mode"],
        }
        for key in ("ROS_SETUP", "WORKSPACE_SETUP", "VLM_PYTHON", "UI_SCRIPT"):
            if not Path(values[key]).is_file():
                fail(f"{key} does not exist: {values[key]}")
        print("\n".join(assignment(key, value) for key, value in values.items()))
        return 0
    except (OSError, json.JSONDecodeError, ValueError) as exc:
        print(f"Invalid KUKA VLM configuration: {exc}", file=sys.stderr)
        return 2


if __name__ == "__main__":
    raise SystemExit(main())
