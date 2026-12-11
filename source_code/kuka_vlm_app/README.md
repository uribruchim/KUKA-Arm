# KUKA VLM local application wrapper

This directory adds a managed launcher around the existing local Gradio UI. It
does not replace the perception, geometry, MoveIt, safety, or KUKA driver code.

## Modes

- `demo` is the mode for RViz-only evaluation. The launcher replaces both physical-arming and
  physical-execution callbacks with fail-closed handlers before the UI module
  is loaded.
- `physical` is selected by the lab configuration when invoked without an
  argument. It exposes the existing double-approval execution flow. Starting the
  application never sends a robot command; all existing frozen-plan, RViz,
  authorization, fresh-state, and execution checks still apply.

Run explicitly from a terminal:

```bash
/home/lab/kuka_vlm_app/kuka-vlm-launch demo
/home/lab/kuka_vlm_app/kuka-vlm-launch physical
```

The launcher validates `config.json`, loads ROS 2 and the workspace, acquires a
single-instance lock, writes a timestamped log, waits for the local health URL,
and then opens Chromium in app mode when available. If Chromium/Chrome is not
installed, it uses `xdg-open`. It never installs a browser.

The server remains bound by the existing UI to `127.0.0.1:7860`, with Gradio
sharing disabled. Stop it by closing the launcher terminal or pressing Ctrl+C.

## Desktop launchers

Two launchers are provided under `desktop/`. They intentionally use
`Terminal=true` so startup failures and the active physical/demo mode remain
visible. To install them for this user, copy them to
`/home/lab/.local/share/applications/` and mark the copies executable. This
repository does not perform that installation automatically.

## Configuration

Set `KUKA_VLM_CONFIG` to select another validated JSON file. The schema is
deliberately small. It rejects non-loopback binding, Gradio sharing, unknown
modes, invalid ports, and missing runtime files. Keep machine paths and model
selection in config; do not put credentials in it.

The launcher does not start or own MoveIt/RViz. Start the normal mock or
physical-support stack separately, so the existing backend can verify the
required controller state at the appropriate step.
