#!/usr/bin/env python3
"""One-click Multi-Worker ACFA Real-Engine Transformer Trainer Launcher.

Examples:
  # 3 parallel ACFA instances running live PPO evolution (0% GPU, isolated saves):
  python3 run_train.py --mode ppo --auto-arena --workers 3
"""

from __future__ import annotations

import argparse
import json
import os
import shutil
import subprocess
import threading
import time
from pathlib import Path

LAUNCHER_JSON = Path("/Users/yuzhe/Desktop/ACFA Windows 测试版.app/Contents/Resources/launcher.json")
ML_DIR = Path(__file__).resolve().parent
VENV_PY = ML_DIR / ".venv" / "bin" / "python"
TRAIN_PY = ML_DIR / "train_acfa_rl.py"


def to_wine_z_path(p: Path) -> str:
    return "Z:" + str(p).replace("/", "\\")


def prepare_worker_user_dir(src_save: Path, worker_idx: int) -> Path:
    w_user = ML_DIR / "workers" / f"w{worker_idx}" / "user"
    w_save = w_user / "savedata"
    if not w_save.exists():
        w_user.mkdir(parents=True, exist_ok=True)
        shutil.copytree(src_save, w_save)
    return w_user


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect_bt", "bc", "ppo", "eval"], required=True)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--workers", type=int, default=1, help="Number of parallel ACFA instances (1..4)")
    ap.add_argument("--device", type=str, default="cpu", help="cpu (keeps GPU free!) or mps")
    ap.add_argument("--epochs", type=int, default=30)
    ap.add_argument("--auto-arena", action="store_true")
    ap.add_argument("--rematch-forever", action="store_true", help="Always RETRY the same opponent (focused boss grinding)")
    ap.add_argument("--auto-boot", action="store_true", help="Auto-navigate from Title Screen into Free Arena on startup/respawn")
    ap.add_argument("--auto-respawn", action="store_true", help="Automatically respawn any crashed Wine worker for 24/7 training")
    ap.add_argument("--num-opponents", type=int, default=30)
    ap.add_argument("--num-stages", type=int, default=12)
    ap.add_argument("--render", action="store_true", help="Keep 3D battle rendering ON")
    ap.add_argument("--resume", action="store_true")
    args = ap.parse_args()

    train_cmd = [
        str(VENV_PY), "-u", str(TRAIN_PY),
        "--mode", args.mode,
        "--port", str(args.port),
        "--device", args.device,
        "--epochs", str(args.epochs),
        "--num-opponents", str(args.num_opponents),
        "--num-stages", str(args.num_stages),
    ]
    if args.auto_arena:
        train_cmd.append("--auto-arena")
    if args.rematch_forever:
        train_cmd.append("--rematch-forever")
    if args.auto_boot:
        train_cmd.append("--auto-boot")
    if args.resume:
        train_cmd.append("--resume")

    if args.mode == "bc":
        raise SystemExit(subprocess.call(train_cmd))

    cfg = json.loads(LAUNCHER_JSON.read_text())
    src_save = Path(cfg["save"])

    print(f"[run-train] Starting multi-worker trainer: {' '.join(train_cmd)}")
    trainer = subprocess.Popen(train_cmd)
    time.sleep(0.8)

    stop_ev = threading.Event()
    procs_lock = threading.Lock()
    active_procs: dict[int, subprocess.Popen] = {}

    def build_worker_launch(wi: int) -> tuple[list[str], dict[str, str], str]:
        env = os.environ.copy()
        env.update(cfg["environment"])
        env["ACFA_RL_TRAIN"] = "1"
        env["ACFA_RL_PORT"] = str(args.port)
        env["ACFA_RL_PRESENT_DIV"] = "1" if args.render else "30"
        env["ACFA_RL_NO_RENDER"] = "0" if args.render else "1"
        env["ACFA_ARETHA_TEST"] = "1"  # Include modded NEXT Prototype (Aretha) as a hard boss in Arena rotation!

        game_args = list(cfg["arguments"])
        if args.workers > 1:
            w_user = prepare_worker_user_dir(src_save, wi)
            w_dir = w_user.parent
            w_dxmt = w_dir / "dxmt-cache"
            w_dxmt.mkdir(parents=True, exist_ok=True)
            env["DXMT_SHADER_CACHE_PATH"] = str(w_dxmt)
            env["ACFA_METRICS_FILE"] = to_wine_z_path(w_dir / "host-metrics.txt")
            if "--user" in game_args:
                game_args[game_args.index("--user") + 1] = to_wine_z_path(w_user)
            desc = f"Worker {wi} (isolated user={w_user}, dxmt={w_dxmt})"
        else:
            desc = f"ACFA (mode={args.mode}, NO_RENDER={env['ACFA_RL_NO_RENDER']}, auto_arena={args.auto_arena})"
        return [cfg["wine"], *game_args], env, desc

    def worker_supervisor(wi: int, initial_delay: float) -> None:
        if initial_delay > 0:
            if stop_ev.wait(initial_delay):
                return
        attempt = 0
        while not stop_ev.is_set():
            attempt += 1
            cmd, env, desc = build_worker_launch(wi)
            if attempt == 1:
                print(f"[run-train] Launching {desc}...")
            else:
                print(f"[run-train] Auto-respawning {desc} (attempt #{attempt})...")
            p = subprocess.Popen(cmd, cwd=cfg["cwd"], env=env)
            with procs_lock:
                active_procs[wi] = p
            rc = p.wait()
            if stop_ev.is_set() or not args.auto_respawn:
                print(f"[run-train] Worker {wi} exited (rc={rc}).")
                break
            print(f"[run-train] Worker {wi} exited (rc={rc}); respawning in 4s...")
            if stop_ev.wait(4.0):
                break

    threads: list[threading.Thread] = []
    for wi in range(max(1, args.workers)):
        t = threading.Thread(target=worker_supervisor, args=(wi, wi * 2.5), daemon=True)
        t.start()
        threads.append(t)

    try:
        while any(t.is_alive() for t in threads):
            time.sleep(0.5)
    except KeyboardInterrupt:
        stop_ev.set()
    finally:
        stop_ev.set()
        with procs_lock:
            for p in active_procs.values():
                if p.poll() is None:
                    p.terminate()
        trainer.terminate()
        try:
            trainer.wait(timeout=3)
        except subprocess.TimeoutExpired:
            trainer.kill()


if __name__ == "__main__":
    main()
