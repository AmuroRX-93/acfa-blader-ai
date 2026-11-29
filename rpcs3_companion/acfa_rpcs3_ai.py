#!/usr/bin/env python3
"""ACFA (BLJM55005) Learned Causal Transformer Companion for RPCS3.

Connects to RPCS3's built-in PINE IPC Server (127.0.0.1:28012), reads ONLY human-observable
telemetry (positions, velocities, heading, AP, own EN, faction mask), runs pure-NumPy
blader_transformer.bin at 60Hz, and drives a virtual controller or keyboard.

Examples:
  # 1) Safe read-only HUD test (verifies RPCS3 PINE IPC & actor tracking first):
  python3 acfa_rpcs3_ai.py --backend dryrun

  # 2) Live play on macOS (using RPCS3 Keyboard Pad Handler):
  python3 acfa_rpcs3_ai.py --backend keyboard --layout regular_b

  # 3) Live play on Windows (full analog sticks + 2nd-stage QB via ViGEmBus):
  python3 acfa_rpcs3_ai.py --backend vgamepad --layout regular_b
"""

from __future__ import annotations

import argparse
import math
import time
from pathlib import Path

from acfa_reader import AcfaRpcs3Reader
from pad_output import LAYOUTS, make_backend
from pine_client import PineClient, PineError
from tf_inference import BladerTransformerNumpy, wrap_angle


DEFAULT_WEIGHTS = Path(__file__).resolve().parent.parent / "bin" / "blader_transformer.bin"


def main() -> None:
    ap = argparse.ArgumentParser(description="ACFA BLJM55005 Causal Transformer Companion for RPCS3")
    ap.add_argument("--host", default="127.0.0.1", help="RPCS3 PINE IPC host")
    ap.add_argument("--port", type=int, default=28012, help="RPCS3 PINE IPC port (default 28012)")
    ap.add_argument("--weights", type=Path, default=DEFAULT_WEIGHTS, help="Path to blader_transformer.bin")
    ap.add_argument("--backend", choices=["dryrun", "keyboard", "vgamepad"], default="dryrun")
    ap.add_argument("--layout", choices=list(LAYOUTS.keys()), default="regular_b")
    ap.add_argument("--hz", type=float, default=60.0, help="Control loop frequency (default 60Hz)")
    args = ap.parse_args()

    if not args.weights.exists():
        raise SystemExit(f"Weight file not found: {args.weights}")

    policy = BladerTransformerNumpy(args.weights)
    layout = LAYOUTS[args.layout]
    backend = make_backend(args.backend)
    pine = PineClient(args.host, args.port)
    reader = AcfaRpcs3Reader(pine)

    print(f"[rpcs3-ai] Loaded {args.weights.name} ({policy.n_params} params, ctx={policy.ctx_len}, d={policy.d_model})")
    print(f"[rpcs3-ai] Backend={args.backend} | Layout={args.layout} | Target={args.host}:{args.port}")
    print("[rpcs3-ai] Waiting for RPCS3 PINE IPC (enable via RPCS3: Manage -> IPC Settings -> Enable IPC Server)...")

    dt_target = 1.0 / max(args.hz, 10.0)
    was_in_combat = False
    frame = 0

    try:
        while True:
            if pine.sock is None:
                try:
                    pine.connect()
                    ver = pine.version()
                    gid = pine.game_id()
                    print(f"[rpcs3-ai] Connected to RPCS3 ({ver}) | Game ID: {gid}")
                    if gid and "BLJM55005" not in gid:
                        print(f"[rpcs3-ai] WARNING: Expected BLJM55005 (ACFA JP), got {gid!r}")
                except (OSError, PineError):
                    time.sleep(1.0)
                    continue

            t0 = time.monotonic()
            try:
                snap = reader.poll()
            except (OSError, PineError) as exc:
                print(f"[rpcs3-ai] PINE disconnected ({exc}), reconnecting...")
                backend.neutral()
                policy.reset()
                reader.reset_match()
                pine.close()
                time.sleep(1.0)
                continue

            if snap.in_combat and snap.player.valid and snap.enemy.valid:
                if not was_in_combat:
                    was_in_combat = True
                    policy.reset()
                    frame = 0
                    print(
                        f"[rpcs3-ai] === COMBAT START | pActor=0x{snap.player.actor:08x} "
                        f"eActor=0x{snap.enemy.actor:08x} hostiles={snap.n_hostiles} allies_ignored={snap.n_allies_filtered} ==="
                    )
                p, e = snap.player, snap.enemy
                p_ap_r = p.cur_ap / max(p.max_ap, 1.0)
                e_ap_r = e.cur_ap / max(e.max_ap, 1.0)
                obs21 = policy.extract_fair_obs(
                    p.x, p.y, p.z, p.vx, p.vy, p.vz,
                    p.heading, p.yaw_rate, 0.0,
                    e.x, e.y, e.z, e.vx, e.vy, e.vz,
                    snap.player_en_ratio, p_ap_r, e_ap_r,
                )
                act = policy.step(obs21)
                backend.apply(act, layout)
                frame += 1

                if frame % 30 == 1:
                    dx, dy, dz = e.x - p.x, e.y - p.y, e.z - p.z
                    dist = math.sqrt(dx * dx + dy * dy + dz * dz)
                    yaw_deg = math.degrees(wrap_angle(math.atan2(dx, dz) - p.heading))
                    en_str = f"{snap.player_en_ratio*100:.0f}%" if snap.en_valid else "N/A"
                    print(
                        f"[rpcs3-ai] f={frame:5d} dist={dist:5.1f}m yaw={yaw_deg:+5.1f}deg "
                        f"pAP={p.cur_ap:5.0f} eAP={e.cur_ap:5.0f} pEN={en_str:>4s} "
                        f"L=({act['lx']:+.2f},{act['ly']:+.2f}) R=({act['rx']:+.2f},{act['ry']:+.2f}) "
                        f"lb={act['l_blade']} rb={act['r_blade']} bo={act['boost']} ob={act['ob']} qb={act['qb_cls']} "
                        f"[hostiles={snap.n_hostiles} allies_ign={snap.n_allies_filtered}]"
                    )
            else:
                if was_in_combat:
                    was_in_combat = False
                    backend.neutral()
                    policy.reset()
                    print("[rpcs3-ai] === COMBAT END -> controls released ===")

            elapsed = time.monotonic() - t0
            if elapsed < dt_target:
                time.sleep(dt_target - elapsed)
    except KeyboardInterrupt:
        print("\n[rpcs3-ai] Exiting cleanly...")
    finally:
        backend.close()
        pine.close()


if __name__ == "__main__":
    main()
