"""Pure-NumPy Causal Transformer inference runtime for blader_transformer.bin (magic 0x41465446).

Zero PyTorch dependency! Matches player_blader_ai.cpp TransformerRuntime bit-for-bit:
  - 21 human-observable fair features + 9 prev_act = 30-dim input
  - 16-frame rolling causal context window
  - 3-layer, 4-head, d_model=64 Transformer (~0.4 ms/frame on CPU)
  - Outputs: lx, ly, rx, ry, l_blade, r_blade, boost, ob (with 0.6s debounce), qb_cls (0/1/2)
"""

from __future__ import annotations

import math
import struct
from pathlib import Path

import numpy as np


MAGIC = 0x41465446  # "AFTF"
VERSION = 1
OBS_DIM = 32
ACT_DIM = 9
IN_DIM = 41
OUT_DIM = 11


def wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


def _layernorm(x: np.ndarray, w: np.ndarray, b: np.ndarray) -> np.ndarray:
    mean = x.mean(axis=-1, keepdims=True)
    var = ((x - mean) ** 2).mean(axis=-1, keepdims=True)
    return (x - mean) / np.sqrt(var + 1e-5) * w + b


def _gelu_tanh(x: np.ndarray) -> np.ndarray:
    return 0.5 * x * (1.0 + np.tanh(0.7978845608 * (x + 0.044715 * x * x * x)))


class BladerTransformerNumpy:
    """Loads exported blader_transformer.bin and runs 60Hz inference in pure NumPy."""

    def __init__(self, bin_path: Path):
        data = bin_path.read_bytes()
        hdr = struct.unpack_from("<9I", data, 0)
        if hdr[0] != MAGIC or hdr[1] != VERSION:
            raise ValueError(f"Invalid weight file {bin_path}: magic=0x{hdr[0]:08x} ver={hdr[1]}")
        self.in_dim, self.ctx_len, self.d_model, self.n_layers, self.n_heads, self.d_ff, self.out_dim = hdr[2:9]
        if self.in_dim != IN_DIM or self.out_dim != OUT_DIM:
            raise ValueError(f"Unexpected dims: in={self.in_dim} out={self.out_dim}")

        W = np.frombuffer(data, dtype=np.float32, offset=36)
        pos = 0

        def take(shape: tuple[int, ...]) -> np.ndarray:
            nonlocal pos
            n = 1
            for s in shape:
                n *= s
            arr = W[pos : pos + n].reshape(shape).copy()
            pos += n
            return arr

        D, FF, T = self.d_model, self.d_ff, self.ctx_len
        self.in_w = take((D, self.in_dim))
        self.in_b = take((D,))
        self.pos_emb = take((T, D))
        self.layers = []
        for _ in range(self.n_layers):
            self.layers.append({
                "ln1_w": take((D,)), "ln1_b": take((D,)),
                "qkv_w": take((3 * D, D)), "qkv_b": take((3 * D,)),
                "proj_w": take((D, D)), "proj_b": take((D,)),
                "ln2_w": take((D,)), "ln2_b": take((D,)),
                "fc1_w": take((FF, D)), "fc1_b": take((FF,)),
                "fc2_w": take((D, FF)), "fc2_b": take((D,)),
            })
        self.lnf_w = take((D,))
        self.lnf_b = take((D,))
        self.head_w = take((self.out_dim, D))
        self.head_b = take((self.out_dim,))

        self.causal_mask = np.triu(np.full((T, T), -1e9, dtype=np.float32), k=1)
        self.ctx_buf = np.zeros((T, IN_DIM), dtype=np.float32)
        self.prev_act = np.zeros((ACT_DIM,), dtype=np.float32)
        self.ob_hold = 0
        self.ob_debounce = 0
        self.n_params = pos

    def reset(self) -> None:
        self.ctx_buf.fill(0.0)
        self.prev_act.fill(0.0)
        self.ob_hold = 0
        self.ob_debounce = 0

    @staticmethod
    def extract_fair_obs(
        px: float, py: float, pz: float,
        pvx: float, pvy: float, pvz: float,
        p_heading: float, p_yaw_rate: float, p_pitch: float,
        ex: float, ey: float, ez: float,
        evx: float, evy: float, evz: float,
        en_ratio: float, p_ap_ratio: float, e_ap_ratio: float,
        m_urgency: float = 0.0, m_count_norm: float = 0.0,
        m_rel_r: float = 0.0, m_rel_f: float = 0.0, m_rel_u: float = 0.0,
        e_facing_me: float = 0.0, e_yaw_rate: float = 0.0,
        p_pa_ratio: float = 0.0, p_grounded: float = 0.0,
        p_ob_active: float = 0.0, p_lock_state: float = 0.0,
    ) -> np.ndarray:
        raw_dx, raw_dy, raw_dz = ex - px, ey - py, ez - pz
        horiz_dist = math.hypot(raw_dx, raw_dz)
        dist3d = math.sqrt(raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz)

        fwd_x, fwd_z = math.sin(p_heading), math.cos(p_heading)
        right_x, right_z = math.cos(p_heading), -math.sin(p_heading)

        rel_r = raw_dx * right_x + raw_dz * right_z
        rel_f = raw_dx * fwd_x + raw_dz * fwd_z
        rel_u = raw_dy

        rvx, rvy, rvz = evx - pvx, evy - pvy, evz - pvz
        rel_vr = rvx * right_x + rvz * right_z
        rel_vf = rvx * fwd_x + rvz * fwd_z
        rel_vu = rvy

        p_vr = pvx * right_x + pvz * right_z
        p_vf = pvx * fwd_x + pvz * fwd_z
        p_vu = pvy

        desired_yaw = math.atan2(raw_dx, raw_dz)
        yaw_err = wrap_angle(desired_yaw - p_heading)
        desired_pitch = math.atan2(raw_dy, max(horiz_dist, 1.0))
        pitch_err = desired_pitch - p_pitch

        return np.array([
            math.tanh(rel_r / 200.0),
            math.tanh(rel_u / 120.0),
            math.tanh(rel_f / 200.0),
            min(2.0, max(0.0, dist3d / 500.0)),
            min(2.0, max(0.0, horiz_dist / 500.0)),
            math.tanh(rel_vr / 250.0),
            math.tanh(rel_vu / 150.0),
            math.tanh(rel_vf / 250.0),
            math.tanh(p_vr / 250.0),
            math.tanh(p_vu / 150.0),
            math.tanh(p_vf / 250.0),
            math.sin(yaw_err),
            math.cos(yaw_err),
            math.sin(pitch_err),
            math.cos(pitch_err),
            min(2.0, max(-2.0, p_yaw_rate * 4.0)),
            min(1.5, max(-1.5, p_pitch)),
            math.log1p(dist3d) / 7.0,
            min(1.0, max(0.0, en_ratio)),
            min(1.0, max(0.0, p_ap_ratio)),
            min(1.0, max(0.0, e_ap_ratio)),
            min(1.0, max(0.0, m_urgency)),
            min(1.0, max(0.0, m_count_norm)),
            min(1.0, max(-1.0, m_rel_r)),
            min(1.0, max(-1.0, m_rel_f)),
            min(1.0, max(-1.0, m_rel_u)),
            min(1.0, max(-1.0, e_facing_me)),
            min(2.0, max(-2.0, e_yaw_rate * 4.0)),
            min(1.0, max(0.0, p_pa_ratio)),
            min(1.0, max(0.0, p_grounded)),
            min(1.0, max(0.0, p_ob_active)),
            min(1.0, max(0.0, p_lock_state)),
        ], dtype=np.float32)

    def step(self, obs21: np.ndarray) -> dict[str, float | int]:
        self.ctx_buf[:-1] = self.ctx_buf[1:]
        self.ctx_buf[-1, :OBS_DIM] = obs21
        self.ctx_buf[-1, OBS_DIM:] = self.prev_act

        T, D, H = self.ctx_len, self.d_model, self.n_heads
        HD = D // H
        scale = 1.0 / math.sqrt(float(HD))

        x = self.ctx_buf @ self.in_w.T + self.in_b + self.pos_emb
        for L in self.layers:
            xn = _layernorm(x, L["ln1_w"], L["ln1_b"])
            qkv = xn @ L["qkv_w"].T + L["qkv_b"]  # (T, 3D)
            q = qkv[:, :D].reshape(T, H, HD).transpose(1, 0, 2)       # (H, T, HD)
            k = qkv[:, D : 2 * D].reshape(T, H, HD).transpose(1, 0, 2)
            v = qkv[:, 2 * D :].reshape(T, H, HD).transpose(1, 0, 2)
            att = (q @ k.transpose(0, 2, 1)) * scale + self.causal_mask
            att -= att.max(axis=-1, keepdims=True)
            att = np.exp(att)
            att /= att.sum(axis=-1, keepdims=True)
            out = (att @ v).transpose(1, 0, 2).reshape(T, D)
            x = x + (out @ L["proj_w"].T + L["proj_b"])

            xn2 = _layernorm(x, L["ln2_w"], L["ln2_b"])
            ff = _gelu_tanh(xn2 @ L["fc1_w"].T + L["fc1_b"])
            x = x + (ff @ L["fc2_w"].T + L["fc2_b"])

        last = _layernorm(x[-1], self.lnf_w, self.lnf_b)
        logits = last @ self.head_w.T + self.head_b

        lx = float(math.tanh(float(logits[0])))
        ly = float(math.tanh(float(logits[1])))
        rx = float(math.tanh(float(logits[2])))
        ry = float(math.tanh(float(logits[3])))
        lb = 1 if logits[4] > 0.0 else 0
        rb = 1 if logits[5] > 0.0 else 0
        bo = 1 if logits[6] > 0.0 else 0
        ob_raw = 1 if logits[7] > 0.0 else 0
        qb_cls = int(np.argmax(logits[8:11]))

        # 0.6s OB toggle debounce (matches player_blader_ai.cpp)
        if self.ob_debounce > 0:
            self.ob_debounce -= 1
        if ob_raw and self.ob_debounce == 0:
            self.ob_hold = 6
            self.ob_debounce = 36
        ob_out = 1 if self.ob_hold > 0 else 0
        if self.ob_hold > 0:
            self.ob_hold -= 1

        self.prev_act[:] = [lx, ly, rx, ry, float(lb), float(rb), float(bo), float(ob_raw), 0.5 * float(qb_cls)]
        return {
            "lx": lx, "ly": ly, "rx": rx, "ry": ry,
            "l_blade": lb, "r_blade": rb, "boost": bo, "ob": ob_out, "qb_cls": qb_cls,
        }
