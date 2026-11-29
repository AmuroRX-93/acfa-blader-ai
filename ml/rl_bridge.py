#!/usr/bin/env python3
"""M2 ACFA Real-Engine RL Gym Bridge & Trajectory Recorder.

Listens on 127.0.0.1:<port> for acfa-player-ai.exe running with:
  ACFA_RL_TRAIN=1 ACFA_RL_PORT=5555

Protocol (packed little-endian, matching player_blader_ai.cpp):
  Game -> Python: RlObsPacket (136 bytes, magic = 0x4146524C "AFRL")
  Python -> Game: RlActPacket (32 bytes,  magic = 0x41464143 "AFAC")
"""

from __future__ import annotations

import argparse
import math
import socket
import struct
import time
from pathlib import Path
import numpy as np

OBS_MAGIC = 0x4146524C
ACT_MAGIC = 0x41464143

# <IIQ I 7f 9f 8f 4f 5B 3x  = 4+4+8+4 + 28 + 36 + 32 + 16 + 5 + 3 = 140? Let's verify!
# Wait: u32(4)+u32(4)+u64(8)+u32(4) = 20
# elapsed + 6 ap/en = 7 floats = 28 -> 48
# player 9 floats = 36 -> 84
# enemy 8 floats = 32 -> 116
# bt 4 floats = 16 -> 132
# bt 5 u8 + 3 pad = 8 -> 140 bytes!
OBS_FMT = "<IIQI7f9f8f4f5B3x"
OBS_SIZE = struct.calcsize(OBS_FMT)
assert OBS_SIZE == 140, f"Unexpected OBS_SIZE={OBS_SIZE}"

# <II 4f 5B x H = 8 + 16 + 5 + 1 + 2 = 32 bytes
ACT_FMT = "<II4f5BxH"
ACT_SIZE = struct.calcsize(ACT_FMT)
assert ACT_SIZE == 32, f"Unexpected ACT_SIZE={ACT_SIZE}"

# XInput button masks for optional menu automation
XINPUT_A = 0x1000
XINPUT_B = 0x2000
XINPUT_DPAD_DOWN = 0x0002


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def compute_episode_score(won: bool, p_ap_ratio: float, elapsed_sec: float) -> float:
    """User's core objective: faster kill * higher remaining AP ratio (no EN shaping)."""
    if not won:
        return -1.0 * (1.0 - p_ap_ratio)
    speed_factor = 60.0 / max(elapsed_sec, 5.0)
    return (0.5 + p_ap_ratio) * speed_factor


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--save-dir", type=Path, default=Path(__file__).resolve().parent / "data")
    ap.add_argument("--record", action="store_true", help="Save BT trajectories to .npz files")
    args = ap.parse_args()

    if args.record:
        args.save_dir.mkdir(parents=True, exist_ok=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(1)
    print(f"[rl-bridge] Listening on 127.0.0.1:{args.port} (OBS={OBS_SIZE}B, ACT={ACT_SIZE}B, record={args.record})")

    ep_idx = 0
    while True:
        conn, addr = srv.accept()
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[rl-bridge] Connected from {addr}")

        ep_rows: list[list[float]] = []
        ep_acts: list[list[float]] = []
        in_duel = False
        prev_p_ap = None
        prev_e_ap = None
        t0 = time.monotonic()
        frames_window = 0

        try:
            while True:
                raw = recv_exact(conn, OBS_SIZE)
                if raw is None:
                    break
                vals = struct.unpack(OBS_FMT, raw)
                magic, ver, step_id, flags = vals[0], vals[1], vals[2], vals[3]
                if magic != OBS_MAGIC:
                    print(f"[rl-bridge] Bad magic 0x{magic:08x}, closing")
                    break

                in_gameplay = bool(flags & 1)
                duel_bound = bool(flags & 2)
                duel_finished = bool(flags & 4)
                en_valid = bool(flags & 8)
                bodies_valid = bool(flags & 16)

                elapsed_sec = vals[4]
                p_ap, p_ap_max, e_ap, e_ap_max, p_en, p_en_max = vals[5:11]
                p_state = vals[11:20]   # px..p_pitch (9)
                e_state = vals[20:28]   # ex..e_yaw_rate (8)
                bt_cont = vals[28:32]   # lx, ly, rx, ry
                bt_disc = vals[32:37]   # l_blade, r_blade, boost, ob, qb_cls

                frames_window += 1
                now = time.monotonic()
                if now - t0 >= 1.0:
                    fps = frames_window / (now - t0)
                    speedup = fps / 60.0
                    en_pct = (p_en * 100.0 / p_en_max) if (en_valid and p_en_max > 0) else -1.0
                    print(
                        f"[rl-bridge] {fps:5.1f} Hz ({speedup:4.2f}x) | gp={int(in_gameplay)} duel={int(duel_bound)} "
                        f"fin={int(duel_finished)} t={elapsed_sec:5.1f}s pAP={p_ap:.0f}/{p_ap_max:.0f} "
                        f"eAP={e_ap:.0f}/{e_ap_max:.0f} pEN={p_en:.0f}/{p_en_max:.0f}({en_pct:.0f}%)"
                    )
                    t0 = now
                    frames_window = 0

                if in_gameplay and duel_bound and bodies_valid and not duel_finished:
                    if not in_duel:
                        in_duel = True
                        ep_rows.clear()
                        ep_acts.clear()
                        prev_p_ap = p_ap
                        prev_e_ap = e_ap
                        print(f"[rl-bridge] === Episode {ep_idx} START (pAP={p_ap:.0f}, eAP={e_ap:.0f}, pEN={p_en:.0f}/{p_en_max:.0f}) ===")

                    # Per-frame step reward (aligned with fast kill + low damage, zero EN shaping)
                    d_enemy = max(0.0, (prev_e_ap - e_ap)) / max(e_ap_max, 1.0) if prev_e_ap is not None else 0.0
                    d_player = max(0.0, (prev_p_ap - p_ap)) / max(p_ap_max, 1.0) if prev_p_ap is not None else 0.0
                    step_rew = 2.0 * d_enemy - 1.5 * d_player - 0.0005
                    prev_p_ap, prev_e_ap = p_ap, e_ap

                    if args.record:
                        en_ratio = (p_en / p_en_max) if (en_valid and p_en_max > 0) else 0.5
                        ep_rows.append([
                            elapsed_sec,
                            p_ap / max(p_ap_max, 1.0),
                            e_ap / max(e_ap_max, 1.0),
                            en_ratio,
                            float(en_valid),
                            *p_state,
                            *e_state,
                            step_rew,
                        ])
                        ep_acts.append([*bt_cont, *[float(x) for x in bt_disc]])

                elif in_duel and (duel_finished or not in_gameplay):
                    won = (e_ap <= 0.0 and p_ap > 0.0)
                    p_ratio = p_ap / max(p_ap_max, 1.0)
                    score = compute_episode_score(won, p_ratio, elapsed_sec)
                    print(
                        f"[rl-bridge] === Episode {ep_idx} END: {'WIN' if won else 'LOSE/ABORT'} "
                        f"t={elapsed_sec:.2f}s pAP={p_ratio*100:.1f}% score={score:.3f} frames={len(ep_rows)} ==="
                    )
                    if args.record and len(ep_rows) >= 60:
                        out = args.save_dir / f"ep_{ep_idx:04d}_{'win' if won else 'loss'}.npz"
                        np.savez_compressed(
                            out,
                            obs=np.asarray(ep_rows, dtype=np.float32),
                            act=np.asarray(ep_acts, dtype=np.float32),
                            won=np.bool_(won),
                            elapsed=np.float32(elapsed_sec),
                            score=np.float32(score),
                        )
                        print(f"[rl-bridge] Saved {out.name}")
                    ep_idx += 1
                    in_duel = False
                    prev_p_ap = prev_e_ap = None

                # Reply with mode=0 (use Turbo Shinkai BT) during M2/M3 recording
                reply = struct.pack(ACT_FMT, ACT_MAGIC, 0, 0.0, 0.0, 0.0, 0.0, 0, 0, 0, 0, 0, 0)
                conn.sendall(reply)
        except Exception as exc:
            print(f"[rl-bridge] Connection closed: {exc}")
        finally:
            conn.close()


if __name__ == "__main__":
    main()
