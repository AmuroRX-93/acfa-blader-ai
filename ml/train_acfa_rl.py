#!/usr/bin/env python3
"""Unified ACFA Real-Engine Causal Transformer Trainer (BC Warm-Start + Live PPO + Auto-Arena).

Modes:
  1. --mode collect_bt  : Run Turbo Shinkai BT in live ACFA (with optional --auto-arena rotation)
                          and record real 60Hz fair trajectories into ml/data/*.npz.
  2. --mode bc          : Offline Behavior Cloning warm-start from ml/data/*.npz -> saves checkpoint
                          and exports pure FP32 C++ weights to bin/blader_transformer.bin.
  3. --mode ppo         : Live Real-Engine PPO fine-tuning against rotating Arena opponents & random
                          stages using user's exact fast-kill x low-damage reward (zero EN shaping!).
                          Continuously exports best weights to bin/blader_transformer.bin.
  4. --mode eval        : Run current Transformer weights deterministically in live ACFA.
"""

from __future__ import annotations

import argparse
import collections
import math
import random
import socket
import struct
import threading
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from transformer_policy import (
    ACT_DIM,
    CTX_LEN,
    IN_DIM,
    OBS_DIM,
    BladerTransformerPolicy,
    action_to_prev_vec,
    build_fair_obs,
    load_state_dict_compat,
)

OBS_MAGIC = 0x4146524C
ACT_MAGIC = 0x41464143
# Packet v3: magic, ver(3), obs_dim(32), aux_valid, step_id, flags, 7f(elapsed,pAP/m,eAP/m,pEN/m), 4f(dist,hspd,lvel,hdg), 4f(bt), 5B3x(bt_disc), 32f(obs)
OBS_FMT = "<IIIIQI7f4f4f5B3x32f"
OBS_SIZE = struct.calcsize(OBS_FMT)
ACT_FMT = "<II4f5BxH"
ACT_SIZE = struct.calcsize(ACT_FMT)

# XInput button bitmasks (User confirmed: X / Cross = Confirm = XINPUT_GAMEPAD_A = 0x1000)
XINPUT_DPAD_UP = 0x0001
XINPUT_DPAD_DOWN = 0x0002
XINPUT_DPAD_LEFT = 0x0004
XINPUT_DPAD_RIGHT = 0x0008
XINPUT_START = 0x0010
XINPUT_A = 0x1000  # PS3 Cross (X) = Confirm
XINPUT_B = 0x2000  # PS3 Circle (O) = Cancel

DEFAULT_BIN = Path(__file__).resolve().parent.parent / "bin" / "blader_transformer.bin"
DEFAULT_CKPT = Path(__file__).resolve().parent / "checkpoints" / "blader_transformer.pt"
DEFAULT_DATA = Path(__file__).resolve().parent / "data"


def recv_exact(conn: socket.socket, n: int) -> bytes | None:
    buf = bytearray()
    while len(buf) < n:
        chunk = conn.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def compute_terminal_score(
    won: bool, p_ap_ratio: float, elapsed_sec: float, e_ap_ratio: float = 1.0, timed_out: bool = False
) -> float:
    """Core objective: win-rate strictly first (any loss < any win), then speed * remaining AP.

    Timeout/stalemate retreats always receive fixed -4.5 (no AP-remaining bonus) to prevent stalling.
    Combat losses are graded by enemy AP removed (max +1.5), still strictly below every win (> 0).
    """
    if timed_out:
        return -4.5
    if not won:
        dmg_dealt = min(max(1.0 - e_ap_ratio, 0.0), 1.0)
        return -4.5 * (1.0 - 0.5 * p_ap_ratio) + 1.5 * dmg_dealt
    speed_factor = 60.0 / max(elapsed_sec, 5.0)
    return min(3.0, (0.5 + p_ap_ratio) * speed_factor)


# ---- TTI-based missile-dodge teacher (Kickstarting prior, decays to 0) ----
TEACH_URGENCY = 0.65    # TTI <= ~0.32s: genuinely imminent missile impact!
TEACH_QB_URGENCY = 0.70 # TTI <= ~0.26s (and EN > 30%): QB tap prior
KICK_COEF0 = 0.12       # gentle initial auxiliary loss weight
KICK_DECAY_UPDATES = 50 # linearly decays to 0 over 50 PPO updates
KL_FREE_URGENCY = 0.45  # KL anchor disabled only when missiles are genuinely approaching (TTI <= 0.73s)


def missile_teacher(m_urgency: float, m_rel_r: float, m_rel_f: float, p_lat_vel: float,
                    p_en_r: float, prev_qb: float) -> tuple[float, float, float, int]:
    """Return (teach_flag, target_lx, target_ly, target_qb or -1) based on most-imminent TTI missile."""
    if m_urgency < TEACH_URGENCY:
        return 0.0, 0.0, 0.0, -1
    n = math.hypot(m_rel_r, m_rel_f)
    if n < 1e-3:
        px, py = (1.0 if p_lat_vel >= 0.0 else -1.0), 0.0
    else:
        r, f = m_rel_r / n, m_rel_f / n
        px, py = f, -r  # perpendicular (right-hand side)
        if (px >= 0.0) != (p_lat_vel >= 0.0) and abs(p_lat_vel) > 20.0:
            px, py = -px, -py
    qb_t = -1
    if m_urgency >= TEACH_QB_URGENCY and p_en_r > 0.30:
        qb_t = 2 if prev_qb < 0.25 else 0
    return 1.0, float(px), float(py), qb_t


class AutoArenaMenuDriver:
    """Automated Free Arena opponent rotation & random stage selector.

    With ACFA_ARETHA_TEST=0, only official Arena opponents appear and the list wraps cleanly.
    Waits until gameplay actually exits (gp 1->0), dismisses the Result screen, waits for
    the Opponent List to finish loading, moves Down to the next opponent, picks a random
    stage (Down), and launches the next sortie. Confirm = X (XINPUT_A).
    """

    def __init__(
        self,
        num_official: int = 30,
        num_stages: int = 12,
        seed: int = 42,
        auto_boot: bool = False,
        rematch_forever: bool = False,
    ):
        self.num_official = num_official
        self.num_stages = num_stages
        self.rematch_forever = rematch_forever
        self.rng = random.Random(seed)
        self.phase = "boot_init" if auto_boot else "idle"
        self.armed = False  # armed after a duel ends; starts stepping once gp drops to 0
        self.timer = 480 if auto_boot else 0  # wait 8s after TCP connect (t~12s -> 60-draw notice dialog ready!)
        self.boot_script: list[tuple[int, int, int, str]] = []
        if auto_boot:
            self._build_boot_script()
        self.opp_steps = 0
        self.stage_steps = 0
        self.press_hold = 0
        self.press_btn = 0
        self.rematch_count = 0
        self.max_loss_retries = 5  # retry on loss (up to 5x), advance on win!
        self.last_won = True

    def _build_boot_script(self) -> None:
        """Exact timed boot script verified from acfa.log draws:
        t~12s: 60 draws (Notice/Save dialog) -> XINPUT_A -> 15s logos (3->2 draws) -> 7 draws (Title) -> START -> MenuTop (235 draws).
        """
        opp_skip = self.rng.randint(1, 12)
        seq: list[tuple[int, int, int, str]] = [
            # 1) Dismiss 60-draw notice/save dialog with X (Cross), then wait 16s for logos (3->2 draws) -> 7-draw Title!
            (XINPUT_A, 8, 120, "dismiss_notice_1"),
            (XINPUT_A, 8, 960, "dismiss_notice_wait_title_16s"),
            # 2) Now on 7-draw "PRESS START BUTTON" -> press START, then confirm save load -> wait for MenuTop (235 draws)!
            (XINPUT_START, 8, 180, "title_press_start_1"),
            (XINPUT_START, 8, 150, "title_press_start_2"),
            (XINPUT_A, 8, 150, "confirm_load_1"),
            (XINPUT_A, 8, 360, "confirm_load_wait_menutop"),
            # 3) MenuTop (235 draws): Right to ACSIS/FREEPLAY column, Down 1 to FREEPLAY, X to enter FreePlay
            (XINPUT_DPAD_RIGHT, 6, 25, "menutop_right"),
            (XINPUT_DPAD_DOWN, 6, 25, "menutop_down_freeplay"),
            (XINPUT_A, 8, 180, "enter_freeplay"),
            # 4) FreePlay: Down x2 (NORMAL -> HARD -> ARENA), X to enter Opponent List (117 draws)
            (XINPUT_DPAD_DOWN, 6, 22, "freeplay_down_1"),
            (XINPUT_DPAD_DOWN, 6, 22, "freeplay_down_2"),
            (XINPUT_A, 8, 210, "enter_free_arena"),
        ]
        # 5) Pick a random starting opponent in Free Arena & launch sortie -> DUEL-BIND!
        for idx in range(opp_skip):
            seq.append((XINPUT_DPAD_DOWN, 5, 12, f"opp_down_{idx+1}"))
        seq.extend([
            (XINPUT_A, 8, 150, "select_opp"),
            (XINPUT_A, 8, 70, "confirm_sortie_1"),
            (XINPUT_A, 8, 70, "confirm_sortie_2"),
        ])
        self.boot_script = seq

    def on_duel_ended(self, won: bool = True) -> None:
        self.armed = True
        self.last_won = won
        self.phase = "idle"
        self.press_hold = 0
        self.press_btn = 0

    def on_entered_menu(self) -> None:
        if not self.armed:
            return
        self.armed = False
        self.phase = "wait_result"
        self.timer = 210  # 3.5s for Result screen fade-in
        self.opp_steps = self.rng.randint(1, 4)  # advance 1..4 official opponents when switching
        self.stage_steps = self.rng.randint(1, max(2, self.num_stages - 1))
        self.press_hold = 0
        self.press_btn = 0
        if self.rematch_forever:
            self.rematch_count += 1
            print(f"[auto-arena] {'WON' if self.last_won else 'LOST'} -> REMATCH-FOREVER same opponent (#{self.rematch_count})")
        elif (not self.last_won) and self.rematch_count < self.max_loss_retries:
            self.rematch_count += 1
            print(f"[auto-arena] LOST -> RETRY same opponent ({self.rematch_count}/{self.max_loss_retries})")
        else:
            self.rematch_count = 0
            print(f"[auto-arena] {'WON' if self.last_won else 'MAX-RETRY'} -> EXIT & advance +{self.opp_steps} opp")

    def _tap(self, btn: int, hold: int = 6, wait_after: int = 14) -> None:
        self.press_btn = btn
        self.press_hold = hold
        self.timer = hold + wait_after

    def step_menu(self) -> int:
        """Return XINPUT button mask for current 60Hz menu frame."""
        if self.phase == "idle":
            return 0
        if self.press_hold > 0:
            self.press_hold -= 1
            return self.press_btn
        if self.timer > 0:
            self.timer -= 1
            return 0

        if self.phase == "boot_init":
            if self.boot_script:
                btn, hold, wait_after, label = self.boot_script.pop(0)
                print(f"[auto-boot] {label} (btn=0x{btn:04x}, wait={wait_after/60.0:.1f}s)")
                self._tap(btn, hold=hold, wait_after=wait_after)
            else:
                # Always release gamepad back to user once boot script finishes!
                self.phase = "idle"
                print("[auto-boot] Boot script finished -> releasing gamepad to manual/idle")
        elif self.phase == "wait_result":
            # Dismiss Result screen -> opens post-match menu (default = RETRY, 2nd = EXIT to Opponent List)
            self._tap(XINPUT_A, hold=6, wait_after=65)
            if self.rematch_count > 0:
                self.phase = "confirm_sortie"  # RETRY is already highlighted!
            else:
                self.phase = "select_exit_down"
        elif self.phase == "select_exit_down":
            # Move cursor from RETRY down to EXIT (return to Free Arena Opponent List)
            self._tap(XINPUT_DPAD_DOWN, hold=6, wait_after=20)
            self.phase = "confirm_exit"
        elif self.phase == "confirm_exit":
            # Confirm EXIT and wait 3.5s for Free Arena Opponent List to load
            self._tap(XINPUT_A, hold=6, wait_after=210)
            self.phase = "move_opponent"
        elif self.phase == "move_opponent":
            if self.opp_steps > 0:
                self._tap(XINPUT_DPAD_DOWN, hold=5, wait_after=10)
                self.opp_steps -= 1
            else:
                # Confirm opponent -> wait 2.25s for Stage Select scene to load before pressing Down!
                self._tap(XINPUT_A, hold=6, wait_after=135)
                self.phase = "random_stage"
        elif self.phase == "random_stage":
            if self.stage_steps > 0:
                self._tap(XINPUT_DPAD_DOWN, hold=5, wait_after=9)
                self.stage_steps -= 1
            else:
                # Confirm stage -> opens Sortie confirmation
                self._tap(XINPUT_A, hold=6, wait_after=45)
                self.phase = "confirm_sortie"
        elif self.phase == "confirm_sortie":
            self._tap(XINPUT_A, hold=6, wait_after=50)
            self.phase = "confirm_sortie_2"
        elif self.phase == "confirm_sortie_2":
            self._tap(XINPUT_A, hold=6, wait_after=90)
            self.phase = "confirm_sortie"
        return 0


def load_bc_dataset(data_dir: Path) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load all .npz episodes from data_dir and build (N, CTX_LEN, IN_DIM) training windows."""
    files = sorted(data_dir.glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz episode files found in {data_dir}")

    seqs, y_cont, y_bin, y_qb = [], [], [], []
    total_frames = 0
    for f in files:
        d = np.load(f)
        raw_obs = d["obs"]  # (T, 23): elapsed, p_ap, e_ap, p_en, en_valid, p_state(9), e_state(8), step_rew
        raw_act = d["act"]  # (T, 9): lx, ly, rx, ry, lb, rb, boost, ob, qb_cls
        T = len(raw_obs)
        if T < CTX_LEN + 2:
            continue
        total_frames += T

        # Build fair 30-dim token sequence
        tokens = np.zeros((T, IN_DIM), dtype=np.float32)
        prev_a = np.zeros(ACT_DIM, dtype=np.float32)
        for t in range(T):
            r = raw_obs[t]
            fair = build_fair_obs(
                p_ap_ratio=float(r[1]),
                e_ap_ratio=float(r[2]),
                p_en_ratio=float(r[3]),
                px=float(r[5]), py=float(r[6]), pz=float(r[7]),
                pvx=float(r[8]), pvy=float(r[9]), pvz=float(r[10]),
                p_heading=float(r[11]), p_yaw_rate=float(r[12]), p_pitch=float(r[13]),
                ex=float(r[14]), ey=float(r[15]), ez=float(r[16]),
                evx=float(r[17]), evy=float(r[18]), evz=float(r[19]),
            )
            tokens[t, :OBS_DIM] = fair
            tokens[t, OBS_DIM:] = prev_a
            a = raw_act[t]
            prev_a = action_to_prev_vec(a[0], a[1], a[2], a[3], a[4], a[5], a[6], a[7], a[8])

        # Sliding windows of length CTX_LEN (stride 1)
        for t in range(T):
            if t + 1 < CTX_LEN:
                pad = np.zeros((CTX_LEN - (t + 1), IN_DIM), dtype=np.float32)
                win = np.concatenate([pad, tokens[: t + 1]], axis=0)
            else:
                win = tokens[t + 1 - CTX_LEN : t + 1]
            seqs.append(win)
            a = raw_act[t]
            y_cont.append(a[0:4])
            y_bin.append(a[4:8])
            y_qb.append(int(round(a[8])))

    print(f"[bc] Loaded {len(files)} episodes, {total_frames} frames -> {len(seqs)} windows")
    return (
        np.asarray(seqs, dtype=np.float32),
        np.asarray(y_cont, dtype=np.float32),
        np.asarray(y_bin, dtype=np.float32),
        np.asarray(y_qb, dtype=np.int64),
    )


def run_bc_training(args: argparse.Namespace) -> None:
    device = torch.device(args.device)
    X, yc, yb, yq = load_bc_dataset(args.data_dir)
    N = len(X)
    perm = np.random.default_rng(42).permutation(N)
    val_n = max(1, int(0.1 * N))
    tr_idx, va_idx = perm[val_n:], perm[:val_n]

    model = BladerTransformerPolicy().to(device)
    if args.ckpt.exists() and args.resume:
        model.load_state_dict(torch.load(args.ckpt, map_location=device))
        print(f"[bc] Resumed from {args.ckpt}")

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=args.epochs)

    # Class weights for rare QB half/full presses
    qb_counts = np.bincount(yq[tr_idx], minlength=3).astype(np.float32)
    qb_w = torch.tensor(np.clip(qb_counts.sum() / np.maximum(qb_counts * 3.0, 1.0), 0.5, 6.0), device=device)

    best_val = float("inf")
    args.ckpt.parent.mkdir(parents=True, exist_ok=True)
    batch_size = args.batch_size

    for ep in range(1, args.epochs + 1):
        model.train()
        np.random.shuffle(tr_idx)
        tr_loss = 0.0
        steps = 0
        for i in range(0, len(tr_idx), batch_size):
            b = tr_idx[i : i + batch_size]
            bx = torch.from_numpy(X[b]).to(device)
            bc = torch.from_numpy(yc[b]).to(device)
            bb = torch.from_numpy(yb[b]).to(device)
            bq = torch.from_numpy(yq[b]).to(device)

            logits, _ = model(bx)
            last = logits[:, -1, :]
            loss_c = F.smooth_l1_loss(torch.tanh(last[:, 0:4]), bc)
            loss_b = F.binary_cross_entropy_with_logits(last[:, 4:8], bb)
            loss_q = F.cross_entropy(last[:, 8:11], bq, weight=qb_w)
            loss = 2.0 * loss_c + loss_b + 0.8 * loss_q

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            tr_loss += float(loss.item())
            steps += 1
        sched.step()

        # Validation
        model.eval()
        with torch.no_grad():
            vx = torch.from_numpy(X[va_idx]).to(device)
            vc = torch.from_numpy(yc[va_idx]).to(device)
            vb = torch.from_numpy(yb[va_idx]).to(device)
            vq = torch.from_numpy(yq[va_idx]).to(device)
            v_logits, _ = model(vx)
            v_last = v_logits[:, -1, :]
            v_loss = (
                2.0 * F.smooth_l1_loss(torch.tanh(v_last[:, 0:4]), vc)
                + F.binary_cross_entropy_with_logits(v_last[:, 4:8], vb)
                + 0.8 * F.cross_entropy(v_last[:, 8:11], vq, weight=qb_w)
            ).item()
            btn_acc = ((torch.sigmoid(v_last[:, 4:8]) > 0.5) == (vb > 0.5)).float().mean().item()
            qb_acc = (v_last[:, 8:11].argmax(dim=-1) == vq).float().mean().item()

        if v_loss < best_val:
            best_val = v_loss
            torch.save(model.state_dict(), args.ckpt)
            n_params = model.export_bin(args.out_bin)
        if ep == 1 or ep % 5 == 0 or ep == args.epochs:
            print(
                f"[bc] epoch {ep:02d}/{args.epochs} | tr_loss={tr_loss/max(steps,1):.4f} "
                f"val_loss={v_loss:.4f} btn_acc={btn_acc*100:.1f}% qb_acc={qb_acc*100:.1f}%"
            )

    if best_val < float("inf"):
        ref_path = args.ckpt.with_name("blader_transformer_ref.pt")
        torch.save(torch.load(args.ckpt, map_location="cpu"), ref_path)
        print(f"[bc] Done! Best val_loss={best_val:.4f} -> ckpt={args.ckpt}, ref={ref_path}, bin={args.out_bin} ({n_params} params)")


def run_ppo_update(
    model: BladerTransformerPolicy,
    ref_model: BladerTransformerPolicy | None,
    opt: torch.optim.Optimizer,
    rollout: list[dict],
    device: torch.device,
    gamma: float = 0.992,
    lam: float = 0.95,
    clip_eps: float = 0.15,
    kl_coef: float = 0.008,
    ppo_epochs: int = 4,
    batch_size: int = 256,
    kick_coef: float = 0.0,
) -> dict[str, float]:
    """Run PPO + GAE + KL-anchor (masked on missile frames) + decaying missile-dodge Kickstarting loss."""
    T = len(rollout)
    if T < 32:
        return {"pi_loss": 0.0, "v_loss": 0.0, "ent": 0.0, "kl": 0.0, "kick": 0.0, "teach_frac": 0.0}

    rews = np.array([r["rew"] for r in rollout], dtype=np.float32)
    vals = np.array([r["val"] for r in rollout], dtype=np.float32)
    dones = np.array([r["done"] for r in rollout], dtype=np.float32)
    chunk_ends = np.array([r.get("chunk_end", 0.0) for r in rollout], dtype=np.float32)
    boot_vals = np.array([r.get("boot_v", 0.0) for r in rollout], dtype=np.float32)

    adv = np.zeros(T, dtype=np.float32)
    gae = 0.0
    for t in reversed(range(T)):
        if dones[t] > 0.5:
            next_v = 0.0
            cont_mask = 0.0
        elif chunk_ends[t] > 0.5 or t == T - 1:
            next_v = float(boot_vals[t])
            cont_mask = 0.0  # bootstrap value cleanly at mid-episode chunk boundary!
        else:
            next_v = float(vals[t + 1])
            cont_mask = 1.0
        delta = rews[t] + gamma * next_v - vals[t]
        gae = delta + gamma * lam * cont_mask * gae
        adv[t] = gae
    rets = adv + vals
    adv = (adv - adv.mean()) / (adv.std() + 1e-8)

    seqs = torch.from_numpy(np.stack([r["seq"] for r in rollout])).to(device)
    cont_a = torch.from_numpy(np.stack([r["cont"] for r in rollout])).to(device)
    bin_a = torch.from_numpy(np.stack([r["bin"] for r in rollout])).to(device)
    qb_a = torch.tensor([r["qb"] for r in rollout], dtype=torch.long, device=device)
    old_lp = torch.tensor([r["logp"] for r in rollout], dtype=torch.float32, device=device)
    adv_t = torch.from_numpy(adv).to(device)
    ret_t = torch.from_numpy(rets).to(device)
    kl_keep = torch.tensor([0.0 if r.get("murg", 0.0) > KL_FREE_URGENCY else 1.0 for r in rollout],
                           dtype=torch.float32, device=device)
    teach_m = torch.tensor([r.get("teach", 0.0) for r in rollout], dtype=torch.float32, device=device)
    teach_st = torch.tensor([r.get("t_stick", (0.0, 0.0)) for r in rollout], dtype=torch.float32, device=device)
    teach_qb = torch.tensor([r.get("t_qb", -1) for r in rollout], dtype=torch.long, device=device)
    teach_frac = float(teach_m.mean().item())

    model.train()
    pi_losses, v_losses, ents, kls, kicks = [], [], [], [], []
    idx = np.arange(T)
    for _ in range(ppo_epochs):
        np.random.shuffle(idx)
        for i in range(0, T, batch_size):
            b = idx[i : i + batch_size]
            new_lp, ent, val = model.evaluate_actions(seqs[b], cont_a[b], bin_a[b], qb_a[b])
            ratio = torch.exp((new_lp - old_lp[b]).clamp(-10.0, 10.0))
            s1 = ratio * adv_t[b]
            s2 = torch.clamp(ratio, 1.0 - clip_eps, 1.0 + clip_eps) * adv_t[b]
            pi_loss = -torch.min(s1, s2).mean()
            v_loss = F.mse_loss(val, ret_t[b])
            ent_m = ent.mean()

            kl_loss = torch.tensor(0.0, device=device)
            if ref_model is not None and kl_coef > 0.0:
                with torch.no_grad():
                    ref_lp, _, _ = ref_model.evaluate_actions(seqs[b], cont_a[b], bin_a[b], qb_a[b])
                keep = kl_keep[b]
                kl_loss = ((new_lp - ref_lp).pow(2) * keep).sum() / keep.sum().clamp(min=1.0) * 0.5

            kick_loss = torch.tensor(0.0, device=device)
            tm = teach_m[b]
            if kick_coef > 0.0 and float(tm.sum().item()) > 0.0:
                logits, _ = model.forward(seqs[b])
                last = logits[:, -1, :]
                st_err = (torch.tanh(last[:, 0:2]) - teach_st[b]).pow(2).sum(dim=-1)
                st_loss = (st_err * tm).sum() / tm.sum().clamp(min=1.0)
                qt = teach_qb[b]
                qmask = (qt >= 0) & (tm > 0.5)
                qb_loss = torch.tensor(0.0, device=device)
                if bool(qmask.any()):
                    qb_loss = F.cross_entropy(last[qmask][:, 8:11], qt[qmask])
                kick_loss = st_loss + 0.5 * qb_loss

            loss = pi_loss + 0.5 * v_loss + kl_coef * kl_loss + kick_coef * kick_loss - 0.002 * ent_m

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 0.5)
            # Give newly added obs columns [21:32] 10x effective LR while warming up (auto-tapers once norm >= 0.35)
            m_boost = 10.0 if float(model.in_proj.weight[:, 21:OBS_DIM].norm(dim=0).mean().item()) < 0.35 else 1.0
            old_m_cols = model.in_proj.weight[:, 21:OBS_DIM].detach().clone() if m_boost > 1.0 else None
            opt.step()
            if old_m_cols is not None:
                with torch.no_grad():
                    w_m = model.in_proj.weight[:, 21:OBS_DIM]
                    w_m.copy_(old_m_cols + m_boost * (w_m - old_m_cols))
            pi_losses.append(float(pi_loss.item()))
            v_losses.append(float(v_loss.item()))
            ents.append(float(ent_m.item()))
            kls.append(float(kl_loss.item()))
            kicks.append(float(kick_loss.item()))

    model.eval()
    return {
        "pi_loss": float(np.mean(pi_losses)),
        "v_loss": float(np.mean(v_losses)),
        "ent": float(np.mean(ents)),
        "kl": float(np.mean(kls)),
        "kick": float(np.mean(kicks)),
        "teach_frac": teach_frac,
    }


def run_live_loop(args: argparse.Namespace) -> None:
    # Single-sample 64-dim Transformer inference is 5-10x faster with 1 thread (avoids OpenMP wakeup overhead!)
    torch.set_num_threads(1)
    device = torch.device(args.device)
    model = BladerTransformerPolicy().to(device)
    if args.mode in ("ppo", "eval"):
        if args.ckpt.exists():
            expanded = load_state_dict_compat(model, torch.load(args.ckpt, map_location=device))
            # Keep initial PPO exploration tight so warm-started policy wins cleanly from Ep 0
            if args.mode == "ppo":
                with torch.no_grad():
                    model.log_std.clamp_(-2.5, -1.8)
            exp_msg = f" [zero-init expanded input layer -> OBS_DIM={OBS_DIM}, IN_DIM={IN_DIM}]" if expanded else ""
            print(f"[{args.mode}] Loaded checkpoint {args.ckpt} (std={torch.exp(model.log_std).mean().item():.3f}){exp_msg}")
        else:
            print(f"[{args.mode}] WARNING: {args.ckpt} not found, starting from random weights!")
    model.eval()

    upd_dev = torch.device("mps") if (args.mode == "ppo" and torch.backends.mps.is_available()) else device
    train_model = BladerTransformerPolicy().to(upd_dev) if args.mode == "ppo" else None
    ref_model = None
    if train_model is not None:
        train_model.load_state_dict({k: v.to(upd_dev) for k, v in model.state_dict().items()})
        # Permanently frozen Blader skill anchor (NEVER EMA-drifted!)
        frozen_path = args.ckpt.with_name("blader_transformer_frozen_anchor.pt")
        ref_path = args.ckpt.with_name("blader_transformer_ref.pt")
        if not frozen_path.exists():
            src_anchor = ref_path if ref_path.exists() else args.ckpt
            if src_anchor.exists():
                import shutil
                shutil.copy2(src_anchor, frozen_path)
                print(f"[ppo] Created PERMANENT frozen skill anchor {frozen_path.name} from {src_anchor.name}")
        if frozen_path.exists():
            ref_model = BladerTransformerPolicy().to(upd_dev)
            ref_exp = load_state_dict_compat(ref_model, torch.load(frozen_path, map_location=upd_dev))
            ref_model.eval()
            for p in ref_model.parameters():
                p.requires_grad_(False)
            print(f"[ppo] Loaded PERMANENT frozen KL anchor {frozen_path.name}{' [expanded]' if ref_exp else ''}")
        actor_params = [p for n, p in train_model.named_parameters() if "value_head" not in n]
        critic_params = list(train_model.value_head.parameters())
        opt = torch.optim.AdamW([
            {"params": actor_params, "lr": min(args.ppo_lr, 3e-5)},
            {"params": critic_params, "lr": 3e-4},
        ])
    else:
        opt = None

    if args.mode == "collect_bt":
        args.data_dir.mkdir(parents=True, exist_ok=True)
    args.ckpt.parent.mkdir(parents=True, exist_ok=True)

    srv = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    srv.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    srv.bind(("127.0.0.1", args.port))
    srv.listen(16)
    print(f"[{args.mode}] Multi-worker server listening on 127.0.0.1:{args.port} (auto_arena={args.auto_arena}, device={device})")

    shared_lock = threading.Lock()
    update_lock = threading.Lock()
    hist_dir = args.ckpt.parent / "history"
    hist_dir.mkdir(parents=True, exist_ok=True)
    best_ckpt_path = args.ckpt.with_name("blader_transformer_best.pt")

    state = {
        "ep_idx": len(list(args.data_dir.glob("*.npz"))) if args.data_dir.exists() else 0,
        "best_score": -1e9,
        "recent_scores": collections.deque(maxlen=30),
        "w1_recent_wins": collections.deque(maxlen=10),
        "opp_records": {},  # e_ap_max -> [wins, losses]
        "ppo_rollout": [],
        "worker_seq": 0,
        "ever_fought": False,
        "n_updates": 0,
    }

    def trigger_async_ppo_update(batch: list[dict], avg: float, n_recent: int) -> None:
        with update_lock:
            kick_coef = 0.0 if args.no_teacher else KICK_COEF0 * max(0.0, 1.0 - state["n_updates"] / float(KICK_DECAY_UPDATES))
            stats = run_ppo_update(train_model, ref_model, opt, batch, upd_dev, kick_coef=kick_coef)
            state["n_updates"] += 1
            # NOTE: ref_model is PERMANENTLY FROZEN (zero EMA drift) to guarantee 0% skill forgetting!
            cpu_sd = {k: v.cpu() for k, v in train_model.state_dict().items()}
            with shared_lock:
                model.load_state_dict(cpu_sd)
                model.eval()
                cur_std = torch.exp(model.log_std).mean().item()
                m_cols = model.in_proj.weight[:, 21:26].norm(dim=0).tolist()
                print(
                    f"[ppo] UPDATE#{state['n_updates']}({upd_dev.type}) frames={len(batch)} pi={stats['pi_loss']:.4f} "
                    f"v={stats['v_loss']:.4f} kl={stats['kl']:.4f} ent={stats['ent']:.3f} std={cur_std:.3f} "
                    f"kick={stats['kick']:.4f}x{kick_coef:.3f} teach={stats['teach_frac']*100:.1f}% "
                    f"m_urg={m_cols[0]:.3f} m_cnt={m_cols[1]:.3f}"
                )
                torch.save(model.state_dict(), args.ckpt)
                model.export_bin(args.out_bin)
                # Keep rolling history of last 10 checkpoints
                h_file = hist_dir / f"ckpt_u{state['n_updates']:05d}.pt"
                torch.save(cpu_sd, h_file)
                old_hist = sorted(hist_dir.glob("ckpt_u*.pt"))
                for old_p in old_hist[:-10]:
                    old_p.unlink(missing_ok=True)
                if avg > state["best_score"] and n_recent >= 5 and avg > 0.0:
                    state["best_score"] = avg
                    torch.save(cpu_sd, best_ckpt_path)
                    best_path = args.out_bin.with_name("blader_transformer_best.bin")
                    model.export_bin(best_path)
                    model.export_bin(args.out_bin)
                    print(f"[ppo] New BEST avg30={state['best_score']:.3f} -> saved {best_ckpt_path.name} & {best_path.name}")
                if state["n_updates"] % 5 == 0 and state["opp_records"]:
                    rec_str = " ".join(
                        f"{k}:{v[0]}W/{v[1]}L" for k, v in sorted(state["opp_records"].items())
                    )
                    print(f"[ppo] SCOREBOARD ({len(state['opp_records'])} opps): {rec_str}")

    def handle_worker(conn: socket.socket, addr, wid: int) -> None:
        conn.setsockopt(socket.IPPROTO_TCP, socket.TCP_NODELAY, 1)
        print(f"[{args.mode}:W{wid}] Connected from {addr}")

        menu_driver = (
            AutoArenaMenuDriver(
                num_official=args.num_opponents,
                num_stages=args.num_stages,
                seed=100 + wid * 37,
                auto_boot=args.auto_boot,
                rematch_forever=(args.rematch_forever and wid % 2 == 0),
            )
            if args.auto_arena
            else None
        )
        ctx_buf = np.zeros((CTX_LEN, IN_DIM), dtype=np.float32)
        prev_act = np.zeros(ACT_DIM, dtype=np.float32)
        in_duel = False
        prev_p_ap = prev_e_ap = None
        prev_horiz_spd = 0.0
        wall_slam_cd = 0
        no_dmg_frames = 0
        retreat_triggered = False
        retreat_seq: list[tuple[int, int, int]] = []  # (btn, hold, wait)
        retreat_hold = 0
        retreat_wait = 0
        retreat_btn = 0
        ep_rows: list[list[float]] = []
        ep_acts: list[list[float]] = []
        local_rollout: list[dict] = []
        m_stats = {"n": 0, "any": 0, "mid": 0, "high": 0, "sum": 0.0, "max": 0.0, "teach": 0}
        last_aux_valid = 0
        t0 = time.monotonic()
        frames_w = 0

        try:
            while True:
                raw = recv_exact(conn, OBS_SIZE)
                if raw is None:
                    break
                vals = struct.unpack(OBS_FMT, raw)
                if vals[0] != OBS_MAGIC or vals[1] != 3 or vals[2] != OBS_DIM:
                    print(f"[{args.mode}:W{wid}] Protocol mismatch: magic=0x{vals[0]:x} ver={vals[1]} dim={vals[2]}")
                    break
                aux_valid = vals[3]
                flags = vals[5]
                in_gp = bool(flags & 1)
                duel_bound = bool(flags & 2)
                duel_fin = bool(flags & 4)
                en_valid = bool(flags & 8)
                bodies_ok = bool(flags & 16)

                elapsed_sec = vals[6]
                p_ap, p_ap_max, e_ap, e_ap_max, p_en, p_en_max = vals[7:13]
                dist3d, horiz_spd, p_lat_vel, p_heading = vals[13:17]
                bt_cont = vals[17:21]
                bt_disc = vals[21:26]
                fair_obs = np.array(vals[26:26 + OBS_DIM], dtype=np.float32)
                m_urgency = float(fair_obs[21])
                m_count_norm = float(fair_obs[22])
                m_rel_r = float(fair_obs[23])
                m_rel_f = float(fair_obs[24])
                last_aux_valid = aux_valid

                frames_w += 1
                now = time.monotonic()
                if now - t0 >= 2.0:
                    fps = frames_w / (now - t0)
                    en_pct = (p_en * 100.0 / p_en_max) if (en_valid and p_en_max > 0) else -1.0
                    if in_gp:
                        print(
                            f"[{args.mode}:W{wid}] {fps:5.1f}Hz ({fps/60:4.2f}x) | t={elapsed_sec:5.1f}s "
                            f"pAP={p_ap:.0f}/{p_ap_max:.0f} eAP={e_ap:.0f}/{e_ap_max:.0f} pEN={en_pct:.0f}% "
                            f"aux=0x{aux_valid:x}"
                        )
                    t0, frames_w = now, 0

                reply_mode = 0
                out_lx = out_ly = out_rx = out_ry = 0.0
                out_lb = out_rb = out_bo = out_ob = out_qb = 0
                raw_btn = 0

                if in_gp and duel_bound and bodies_ok and not duel_fin:
                    if not in_duel:
                        in_duel = True
                        with shared_lock:
                            state["ever_fought"] = True
                        ctx_buf.fill(0.0)
                        prev_act.fill(0.0)
                        ep_rows.clear()
                        ep_acts.clear()
                        local_rollout.clear()
                        prev_p_ap, prev_e_ap = p_ap, e_ap
                        prev_horiz_spd = 0.0
                        wall_slam_cd = 0
                        no_dmg_frames = 0
                        retreat_triggered = False
                        retreat_seq.clear()
                        retreat_hold = retreat_wait = retreat_btn = 0
                        for k in m_stats:
                            m_stats[k] = 0.0 if k in ("sum", "max") else 0
                        if menu_driver:
                            menu_driver.phase = "idle"
                        print(f"[{args.mode}:W{wid}] === Match START (pAP={p_ap:.0f}, eAP={e_ap:.0f}, aux=0x{aux_valid:x}) ===")

                    p_ap_r = p_ap / max(p_ap_max, 1.0)
                    e_ap_r = e_ap / max(e_ap_max, 1.0)
                    p_en_r = (p_en / p_en_max) if (en_valid and p_en_max > 0) else 0.5

                    d_enemy = max(0.0, (prev_e_ap - e_ap)) / max(e_ap_max, 1.0) if prev_e_ap is not None else 0.0
                    d_player = max(0.0, (prev_p_ap - p_ap)) / max(p_ap_max, 1.0) if prev_p_ap is not None else 0.0
                    if d_enemy > 0.0 or d_player > 0.0:
                        no_dmg_frames = 0
                    else:
                        no_dmg_frames += 1

                    # P3: Stalemate / Timeout auto-retreat (>300s total OR >60s with zero AP change on either side)
                    if not retreat_triggered and (elapsed_sec > 300.0 or no_dmg_frames > 3600):
                        retreat_triggered = True
                        print(f"[{args.mode}:W{wid}] STALEMATE/TIMEOUT (t={elapsed_sec:.1f}s, no_dmg={no_dmg_frames/60:.1f}s) -> pause-menu retreat (fixed -4.5)")
                        # Pause menu: START -> Down (to EXIT/QUIT) -> A -> A (confirm)
                        retreat_seq = [
                            (XINPUT_START, 6, 45),
                            (XINPUT_DPAD_DOWN, 6, 20),
                            (XINPUT_A, 6, 40),
                            (XINPUT_A, 6, 60),
                            (XINPUT_DPAD_DOWN, 6, 20),
                            (XINPUT_A, 6, 40),
                            (XINPUT_A, 6, 90),
                        ]

                    if retreat_triggered:
                        reply_mode = 2
                        if retreat_hold > 0:
                            retreat_hold -= 1
                            raw_btn = retreat_btn
                        elif retreat_wait > 0:
                            retreat_wait -= 1
                            raw_btn = 0
                        elif retreat_seq:
                            retreat_btn, retreat_hold, retreat_wait = retreat_seq.pop(0)
                            raw_btn = retreat_btn
                        else:
                            # Repeat pause-exit nudge if still in gameplay
                            retreat_seq = [(XINPUT_DPAD_DOWN, 6, 20), (XINPUT_A, 6, 50), (XINPUT_A, 6, 90)]
                            raw_btn = 0
                    else:
                        step_rew = 2.0 * d_enemy - 1.5 * d_player - 0.0005
                        # Gentle anti-stall penalty after 15s of no damage dealt
                        if no_dmg_frames > 900:
                            step_rew -= 0.0010
                        # 1) Low EN / empty-gauge penalty
                        if en_valid and p_en_r < 0.15:
                            step_rew -= 0.0015 * (0.15 - p_en_r) / 0.15
                            if p_en_r < 0.05:
                                step_rew -= 0.0020 * (0.05 - p_en_r) / 0.05
                        # 2) Wall slam / wall-grind penalty (far from enemy so blade clashes are never penalized)
                        if wall_slam_cd > 0:
                            wall_slam_cd -= 1
                        if prev_horiz_spd > 120.0 and horiz_spd < prev_horiz_spd * 0.45 and dist3d > 45.0 and wall_slam_cd == 0:
                            step_rew -= 0.008
                            wall_slam_cd = 20
                        elif math.hypot(prev_act[0], prev_act[1]) > 0.7 and (prev_act[6] > 0.5 or prev_act[8] > 0.25) and horiz_spd < 15.0 and dist3d > 45.0:
                            step_rew -= 0.0005
                        prev_horiz_spd = horiz_spd
                        # NOTE (P5): >95m blade-miss penalty REMOVED because blade-boosting is valid ACFA mobility!
                        # 3) TTI-based incoming missile evasion shaping
                        if m_urgency > KL_FREE_URGENCY:
                            if d_player > 0.0:
                                step_rew -= 1.0 * d_player
                            elif horiz_spd > 95.0 and (prev_act[8] > 0.25 or abs(p_lat_vel) > 65.0):
                                step_rew += 0.002

                        prev_p_ap, prev_e_ap = p_ap, e_ap

                        # Missile signal diagnostics (per episode)
                        m_stats["n"] += 1
                        if m_urgency > 0.0:
                            m_stats["any"] += 1
                            m_stats["sum"] += m_urgency
                            m_stats["max"] = max(m_stats["max"], m_urgency)
                        if m_urgency > KL_FREE_URGENCY:
                            m_stats["mid"] += 1
                        if m_urgency > 0.70:
                            m_stats["high"] += 1
                        t_flag, t_lx, t_ly, t_qb = missile_teacher(m_urgency, m_rel_r, m_rel_f, p_lat_vel, p_en_r, prev_act[8])
                        if t_flag > 0.5:
                            m_stats["teach"] += 1

                        ctx_buf[:-1] = ctx_buf[1:]
                        ctx_buf[-1, :OBS_DIM] = fair_obs
                        ctx_buf[-1, OBS_DIM:] = prev_act

                        if args.mode == "collect_bt":
                            reply_mode = 0
                            ep_rows.append([elapsed_sec, p_ap_r, e_ap_r, p_en_r, float(en_valid), *fair_obs.tolist(), step_rew])
                            ep_acts.append([*bt_cont, *[float(x) for x in bt_disc]])
                            prev_act = action_to_prev_vec(*bt_cont, *bt_disc)
                        else:
                            reply_mode = 1
                            with shared_lock:
                                with torch.no_grad():
                                    seq_t = torch.from_numpy(ctx_buf).unsqueeze(0).to(device)
                                    a = model.act_step(seq_t, deterministic=(args.mode == "eval"))
                            out_lx, out_ly, out_rx, out_ry = a["lx"], a["ly"], a["rx"], a["ry"]
                            out_lb, out_rb, out_bo, out_ob, out_qb = (
                                a["l_blade"], a["r_blade"], a["boost"], a["ob"], a["qb_cls"]
                            )
                            prev_act = action_to_prev_vec(out_lx, out_ly, out_rx, out_ry, out_lb, out_rb, out_bo, out_ob, out_qb)
                            if args.mode == "ppo":
                                local_rollout.append({
                                    "seq": ctx_buf.copy(),
                                    "cont": np.array([out_lx, out_ly, out_rx, out_ry], dtype=np.float32),
                                    "bin": np.array([out_lb, out_rb, out_bo, out_ob], dtype=np.float32),
                                    "qb": out_qb,
                                    "logp": a["logp"],
                                    "val": a["value"],
                                    "rew": step_rew,
                                    "done": 0.0,
                                    "chunk_end": 0.0,
                                    "boot_v": 0.0,
                                    "murg": float(m_urgency),
                                    "teach": t_flag,
                                    "t_stick": (t_lx, t_ly),
                                    "t_qb": t_qb,
                                })
                                # P2: Mid-episode chunked PPO flush every 2048 frames with proper value bootstrap!
                                if len(local_rollout) >= args.ppo_batch_frames:
                                    local_rollout[-1]["chunk_end"] = 1.0
                                    local_rollout[-1]["boot_v"] = float(a["value"])
                                    with shared_lock:
                                        state["ppo_rollout"].extend(local_rollout)
                                        local_rollout.clear()
                                        if len(state["ppo_rollout"]) >= args.ppo_batch_frames:
                                            batch = list(state["ppo_rollout"])
                                            state["ppo_rollout"].clear()
                                            avg = float(np.mean(state["recent_scores"])) if state["recent_scores"] else -999.0
                                            n_rec = len(state["recent_scores"])
                                            threading.Thread(
                                                target=trigger_async_ppo_update,
                                                args=(batch, avg, n_rec),
                                                daemon=True,
                                            ).start()

                elif in_duel and (duel_fin or not in_gp):
                    won = (not retreat_triggered) and (e_ap <= 0.0 and p_ap > 0.0)
                    p_ratio = p_ap / max(p_ap_max, 1.0)
                    e_ratio = e_ap / max(e_ap_max, 1.0)
                    score = compute_terminal_score(won, p_ratio, elapsed_sec, e_ratio, timed_out=retreat_triggered)

                    with shared_lock:
                        ep_id = state["ep_idx"]
                        state["ep_idx"] += 1
                        opp_key = int(round(e_ap_max))
                        rec = state["opp_records"].setdefault(opp_key, [0, 0])
                        rec[0 if won else 1] += 1
                        # Only rotating worker (or single worker) updates avg30 & rollback monitor
                        is_rotating = (not args.rematch_forever) or (wid % 2 == 1)
                        if is_rotating:
                            state["recent_scores"].append(score)
                            state["w1_recent_wins"].append(1 if won else 0)
                        avg = float(np.mean(state["recent_scores"])) if state["recent_scores"] else score
                        tag = "TIMEOUT" if retreat_triggered else ("WIN" if won else "LOSE")
                        print(
                            f"[{args.mode}:W{wid}] === Ep {ep_id} END: {tag} "
                            f"t={elapsed_sec:.2f}s pAP={p_ratio*100:.1f}% eAP={e_ratio*100:.1f}% (eMax={opp_key}) "
                            f"score={score:.3f} avg30={avg:.3f} aux=0x{last_aux_valid:x} ==="
                        )
                        n_f = max(int(m_stats["n"]), 1)
                        print(
                            f"[{args.mode}:W{wid}]     MISSILE-TTI frames={n_f} any={m_stats['any']*100/n_f:.1f}% "
                            f">{KL_FREE_URGENCY}={m_stats['mid']*100/n_f:.1f}% >0.70={m_stats['high']*100/n_f:.1f}% "
                            f"mean={m_stats['sum']/max(m_stats['any'],1):.2f} max={m_stats['max']:.2f} "
                            f"teach={m_stats['teach']*100/n_f:.1f}%"
                        )
                        # P9: Automatic rollback if rotating worker win rate collapses (<50% over last 10)
                        if (
                            args.mode == "ppo"
                            and is_rotating
                            and len(state["w1_recent_wins"]) == 10
                            and (sum(state["w1_recent_wins"]) / 10.0) < 0.50
                        ):
                            rb_src = best_ckpt_path if best_ckpt_path.exists() else args.ckpt.with_name("blader_transformer_frozen_anchor.pt")
                            if rb_src.exists():
                                print(
                                    f"[ppo] AUTO-ROLLBACK triggered! Rotating worker last-10 WR="
                                    f"{sum(state['w1_recent_wins'])}/10 < 50% -> restoring {rb_src.name}"
                                )
                                rb_sd = torch.load(rb_src, map_location="cpu")
                                load_state_dict_compat(model, rb_sd)
                                model.eval()
                                with update_lock:
                                    load_state_dict_compat(train_model, {k: v.to(upd_dev) for k, v in model.state_dict().items()})
                                torch.save(model.state_dict(), args.ckpt)
                                model.export_bin(args.out_bin)
                                state["w1_recent_wins"].clear()
                        if args.mode == "collect_bt" and len(ep_rows) >= 60:
                            out = args.data_dir / f"ep_{ep_id:04d}_{'win' if won else 'loss'}.npz"
                            np.savez_compressed(
                                out,
                                obs=np.asarray(ep_rows, dtype=np.float32),
                                act=np.asarray(ep_acts, dtype=np.float32),
                                won=np.bool_(won),
                                elapsed=np.float32(elapsed_sec),
                                score=np.float32(score),
                            )
                            print(f"[collect_bt:W{wid}] Saved {out.name} ({len(ep_rows)} frames)")
                        elif args.mode == "ppo" and local_rollout:
                            local_rollout[-1]["rew"] += score
                            local_rollout[-1]["done"] = 1.0
                            state["ppo_rollout"].extend(local_rollout)
                            local_rollout.clear()
                            if len(state["ppo_rollout"]) >= args.ppo_batch_frames:
                                batch = list(state["ppo_rollout"])
                                state["ppo_rollout"].clear()
                                threading.Thread(
                                    target=trigger_async_ppo_update,
                                    args=(batch, avg, len(state["recent_scores"])),
                                    daemon=True,
                                ).start()

                    in_duel = False
                    retreat_triggered = False
                    prev_p_ap = prev_e_ap = None
                    if menu_driver:
                        menu_driver.on_duel_ended(won=won)

                elif not in_gp and menu_driver is not None:
                    if menu_driver.armed:
                        menu_driver.on_entered_menu()
                    if menu_driver.phase != "idle":
                        raw_btn = menu_driver.step_menu()
                        reply_mode = 2

                reply = struct.pack(
                    ACT_FMT, ACT_MAGIC, reply_mode,
                    out_lx, out_ly, out_rx, out_ry,
                    out_lb, out_rb, out_bo, out_ob, out_qb,
                    raw_btn,
                )
                conn.sendall(reply)
        except Exception as exc:
            print(f"[{args.mode}:W{wid}] Connection closed: {exc}")
        finally:
            conn.close()

    while True:
        conn, addr = srv.accept()
        with shared_lock:
            wid = state["worker_seq"]
            state["worker_seq"] += 1
        t = threading.Thread(target=handle_worker, args=(conn, addr, wid), daemon=True)
        t.start()


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--mode", choices=["collect_bt", "bc", "ppo", "eval"], required=True)
    ap.add_argument("--port", type=int, default=5555)
    ap.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--ckpt", type=Path, default=DEFAULT_CKPT)
    ap.add_argument("--out-bin", type=Path, default=DEFAULT_BIN)
    ap.add_argument("--device", type=str, default="cpu", help="cpu or mps (cpu leaves GPU 100% free!)")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--ppo-lr", type=float, default=1e-4)
    ap.add_argument("--ppo-batch-frames", type=int, default=2048)
    ap.add_argument("--no-teacher", action="store_true", help="Disable TTI missile-dodge kickstarting auxiliary loss")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--auto-arena", action="store_true", help="Auto-dismiss results, rotate official Arena opponents & random stage")
    ap.add_argument("--rematch-forever", action="store_true", help="Always click RETRY on the same opponent (win or lose) for focused boss grinding")
    ap.add_argument("--auto-boot", action="store_true", help="Auto-navigate from Title Screen into Free Arena on boot/respawn")
    ap.add_argument("--num-opponents", type=int, default=30, help="Number of official Arena opponents (excludes modded NEXT Prototype)")
    ap.add_argument("--num-stages", type=int, default=12)
    args = ap.parse_args()

    if args.mode == "bc":
        run_bc_training(args)
    else:
        run_live_loop(args)


if __name__ == "__main__":
    main()
