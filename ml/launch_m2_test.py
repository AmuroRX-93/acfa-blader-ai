#!/usr/bin/env python3
"""One-click M2 Test Launcher: starts rl_bridge.py + ACFA in RL Train Speedup mode."""

from __future__ import annotations

import argparse
import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path

LAUNCHER_JSON = Path("/Users/yuzhe/Desktop/ACFA Windows 测试版.app/Contents/Resources/launcher.json")
BRIDGE_PY = Path(__file__).resolve().parent / "rl_bridge.py"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--present-div", type=int, default=6)
    ap.add_argument("--render", action="store_true", help="Keep 3D battle rendering ON (slower)")
    ap.add_argument("--record", action="store_true", default=True)
    args = ap.parse_args()

    cfg = json.loads(LAUNCHER_JSON.read_text())
    env = os.environ.copy()
    env.update(cfg["environment"])
    env["ACFA_RL_TRAIN"] = "1"
    env["ACFA_RL_PORT"] = str(args.port)
    env["ACFA_RL_PRESENT_DIV"] = str(args.present_div)
    env["ACFA_RL_NO_RENDER"] = "0" if args.render else "1"

    bridge_cmd = [sys.executable, "-u", str(BRIDGE_PY), "--port", str(args.port)]
    if args.record:
        bridge_cmd.append("--record")

    print(f"[m2-test] Starting bridge: {' '.join(bridge_cmd)}")
    bridge = subprocess.Popen(bridge_cmd)
    time.sleep(0.5)

    print(f"[m2-test] Launching ACFA (ACFA_RL_TRAIN=1, NO_RENDER={env['ACFA_RL_NO_RENDER']}, port={args.port})...")
    print("[m2-test] Menus render normally at 60Hz; battle skips 3D draws for max turbo speed!")
    game = subprocess.Popen([cfg["wine"], *cfg["arguments"]], cwd=cfg["cwd"], env=env)

    try:
        game.wait()
    except KeyboardInterrupt:
        game.terminate()
    finally:
        bridge.terminate()
        try:
            bridge.wait(timeout=3)
        except subprocess.TimeoutExpired:
            bridge.kill()


if __name__ == "__main__":
    main()
