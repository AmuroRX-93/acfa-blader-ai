"""Causal Transformer Policy for ACFA 1v1 Blader AI (Fair Human-Observable Inputs).

Shared feature & binary weight contract with player_blader_ai.cpp:
  OBS_DIM  = 21 (ego-centric geometry/vel/angles + own real EN + own/enemy real AP)
  ACT_DIM  = 9  (prev_lx, prev_ly, prev_rx, prev_ry, prev_lb, prev_rb, prev_boost, prev_ob, prev_qb_lvl)
  IN_DIM   = 30
  CTX_LEN  = 16 (60Hz sliding window)
  OUT_DIM  = 11 (4 cont sticks tanh + 4 bin buttons sigmoid + 3-class QB softmax)
  Binary magic: 0x41465446 ("AFTF"), version: 1
"""

from __future__ import annotations

import math
import struct
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

OBS_DIM = 32
ACT_DIM = 9
IN_DIM = OBS_DIM + ACT_DIM  # 41
CTX_LEN = 16
OUT_DIM = 11
WEIGHT_MAGIC = 0x41465446  # "AFTF"
WEIGHT_VERSION = 1


def load_state_dict_compat(model: nn.Module, sd: dict[str, torch.Tensor]) -> bool:
    """Load state_dict with zero-init input-layer expansion for OBS_DIM upgrades (e.g. 21/24 -> 32, IN_DIM 30/33 -> 41).

    Preserves cols [0:old_obs] verbatim, zero-initializes new obs cols [old_obs:new_obs],
    and shifts prev_act cols [old_obs:old_in] -> [new_obs:new_in].
    Returns True if input-layer expansion was performed.
    """
    expanded = False
    w_key = "in_proj.weight"
    if w_key in sd and hasattr(model, "in_proj"):
        old_w = sd[w_key]
        new_in = model.in_proj.weight.shape[1]
        old_in = old_w.shape[1]
        if old_in < new_in:
            old_obs = old_in - ACT_DIM
            new_obs = new_in - ACT_DIM
            new_w = torch.zeros_like(model.in_proj.weight, device=old_w.device, dtype=old_w.dtype)
            new_w[:, :old_obs] = old_w[:, :old_obs]
            new_w[:, new_obs:] = old_w[:, old_obs:]
            sd = dict(sd)
            sd[w_key] = new_w
            expanded = True
    model.load_state_dict(sd)
    return expanded


def wrap_angle(a: float) -> float:
    a = math.fmod(a + math.pi, 2.0 * math.pi)
    return a + math.pi if a < 0.0 else a - math.pi


def clamp(v: float, lo: float, hi: float) -> float:
    return lo if v < lo else (hi if v > hi else v)


def build_fair_obs(
    p_ap_ratio: float,
    e_ap_ratio: float,
    p_en_ratio: float,
    px: float, py: float, pz: float,
    pvx: float, pvy: float, pvz: float,
    p_heading: float, p_yaw_rate: float, p_pitch: float,
    ex: float, ey: float, ez: float,
    evx: float, evy: float, evz: float,
    m_urgency: float = 0.0,
    m_count_norm: float = 0.0,
    m_rel_r: float = 0.0,
    m_rel_f: float = 0.0,
    m_rel_u: float = 0.0,
    e_facing_me: float = 0.0,
    e_yaw_rate: float = 0.0,
    p_pa_ratio: float = 0.0,
    p_grounded: float = 0.0,
    p_ob_active: float = 0.0,
    p_lock_state: float = 0.0,
) -> np.ndarray:
    """Build 32-dim fair human-observable ego-centric state vector (matches C++ extract_fair_obs v3)."""
    raw_dx = ex - px
    raw_dy = ey - py
    raw_dz = ez - pz
    horiz_dist = math.hypot(raw_dx, raw_dz)
    dist3d = math.sqrt(raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz)

    fwd_x = math.sin(p_heading)
    fwd_z = math.cos(p_heading)
    right_x = math.cos(p_heading)
    right_z = -math.sin(p_heading)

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

    obs = np.empty(OBS_DIM, dtype=np.float32)
    obs[0] = math.tanh(rel_r / 200.0)
    obs[1] = math.tanh(rel_u / 120.0)
    obs[2] = math.tanh(rel_f / 200.0)
    obs[3] = clamp(dist3d / 500.0, 0.0, 2.0)
    obs[4] = clamp(horiz_dist / 500.0, 0.0, 2.0)
    obs[5] = math.tanh(rel_vr / 250.0)
    obs[6] = math.tanh(rel_vu / 150.0)
    obs[7] = math.tanh(rel_vf / 250.0)
    obs[8] = math.tanh(p_vr / 250.0)
    obs[9] = math.tanh(p_vu / 150.0)
    obs[10] = math.tanh(p_vf / 250.0)
    obs[11] = math.sin(yaw_err)
    obs[12] = math.cos(yaw_err)
    obs[13] = math.sin(pitch_err)
    obs[14] = math.cos(pitch_err)
    obs[15] = clamp(p_yaw_rate * 4.0, -2.0, 2.0)
    obs[16] = clamp(p_pitch, -1.5, 1.5)
    obs[17] = math.log1p(dist3d) / 7.0
    obs[18] = clamp(p_en_ratio, 0.0, 1.0)
    obs[19] = clamp(p_ap_ratio, 0.0, 1.0)
    obs[20] = clamp(e_ap_ratio, 0.0, 1.0)
    obs[21] = clamp(m_urgency, 0.0, 1.0)
    obs[22] = clamp(m_count_norm, 0.0, 1.0)
    obs[23] = clamp(m_rel_r, -1.0, 1.0)
    obs[24] = clamp(m_rel_f, -1.0, 1.0)
    obs[25] = clamp(m_rel_u, -1.0, 1.0)
    obs[26] = clamp(e_facing_me, -1.0, 1.0)
    obs[27] = clamp(e_yaw_rate * 4.0, -2.0, 2.0)
    obs[28] = clamp(p_pa_ratio, 0.0, 1.0)
    obs[29] = clamp(p_grounded, 0.0, 1.0)
    obs[30] = clamp(p_ob_active, 0.0, 1.0)
    obs[31] = clamp(p_lock_state, 0.0, 1.0)
    return obs


def action_to_prev_vec(
    lx: float, ly: float, rx: float, ry: float,
    l_blade: float, r_blade: float, boost: float, ob: float, qb_cls: float,
) -> np.ndarray:
    return np.array(
        [lx, ly, rx, ry, float(l_blade), float(r_blade), float(boost), float(ob), 0.5 * float(qb_cls)],
        dtype=np.float32,
    )


class CausalSelfAttention(nn.Module):
    def __init__(self, d_model: int, n_heads: int, ctx_len: int):
        super().__init__()
        assert d_model % n_heads == 0
        self.d_model = d_model
        self.n_heads = n_heads
        self.head_dim = d_model // n_heads
        self.qkv = nn.Linear(d_model, 3 * d_model)
        self.proj = nn.Linear(d_model, d_model)
        mask = torch.tril(torch.ones(ctx_len, ctx_len, dtype=torch.bool))
        self.register_buffer("causal_mask", mask.view(1, 1, ctx_len, ctx_len), persistent=False)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        B, T, C = x.shape
        qkv = self.qkv(x).view(B, T, 3, self.n_heads, self.head_dim)
        q, k, v = qkv[:, :, 0].transpose(1, 2), qkv[:, :, 1].transpose(1, 2), qkv[:, :, 2].transpose(1, 2)
        att = (q @ k.transpose(-2, -1)) * (1.0 / math.sqrt(self.head_dim))
        att = att.masked_fill(~self.causal_mask[:, :, :T, :T], float("-inf"))
        att = F.softmax(att, dim=-1)
        y = (att @ v).transpose(1, 2).contiguous().view(B, T, C)
        return self.proj(y)


class TransformerBlock(nn.Module):
    def __init__(self, d_model: int, n_heads: int, d_ff: int, ctx_len: int):
        super().__init__()
        self.ln1 = nn.LayerNorm(d_model, eps=1e-5)
        self.attn = CausalSelfAttention(d_model, n_heads, ctx_len)
        self.ln2 = nn.LayerNorm(d_model, eps=1e-5)
        self.fc1 = nn.Linear(d_model, d_ff)
        self.fc2 = nn.Linear(d_ff, d_model)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = x + self.attn(self.ln1(x))
        h = self.fc1(self.ln2(x))
        # Exact tanh-approximation GELU matching C++ inference
        h = F.gelu(h, approximate="tanh")
        x = x + self.fc2(h)
        return x


class BladerTransformerPolicy(nn.Module):
    """Causal Transformer Actor-Critic. Only Actor weights are exported to C++ .bin."""

    def __init__(
        self,
        in_dim: int = IN_DIM,
        ctx_len: int = CTX_LEN,
        d_model: int = 64,
        n_layers: int = 3,
        n_heads: int = 4,
        d_ff: int = 128,
        out_dim: int = OUT_DIM,
    ):
        super().__init__()
        self.in_dim = in_dim
        self.ctx_len = ctx_len
        self.d_model = d_model
        self.n_layers = n_layers
        self.n_heads = n_heads
        self.d_ff = d_ff
        self.out_dim = out_dim

        self.in_proj = nn.Linear(in_dim, d_model)
        self.pos_emb = nn.Parameter(torch.zeros(ctx_len, d_model))
        nn.init.normal_(self.pos_emb, mean=0.0, std=0.02)
        self.blocks = nn.ModuleList([TransformerBlock(d_model, n_heads, d_ff, ctx_len) for _ in range(n_layers)])
        self.ln_f = nn.LayerNorm(d_model, eps=1e-5)
        self.actor_head = nn.Linear(d_model, out_dim)

        # Training-only PPO parameters (not exported to C++ runtime)
        self.log_std = nn.Parameter(torch.full((4,), -2.0))
        self.value_head = nn.Linear(d_model, 1)

    def encode(self, seq: torch.Tensor) -> torch.Tensor:
        # seq: (B, T, in_dim)
        T = seq.shape[1]
        x = self.in_proj(seq) + self.pos_emb[:T].unsqueeze(0)
        for blk in self.blocks:
            x = blk(x)
        return self.ln_f(x)

    def forward(self, seq: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        h = self.encode(seq)
        logits = self.actor_head(h)          # (B, T, 11)
        values = self.value_head(h).squeeze(-1)  # (B, T)
        return logits, values

    def act_step(self, seq_1t: torch.Tensor, deterministic: bool = False):
        """Run single-step inference on (1, T, in_dim) and return action dict + log_prob + value."""
        logits, values = self.forward(seq_1t)
        last = logits[0, -1]  # (11,)
        val = values[0, -1]

        stick_mean = torch.tanh(last[0:4])
        std = torch.exp(self.log_std.clamp(-3.0, 0.0))
        bin_logits = last[4:8]
        qb_logits = last[8:11]

        if deterministic:
            sticks = stick_mean
            bins = (torch.sigmoid(bin_logits) > 0.5).float()
            qb_cls = torch.argmax(qb_logits)
            logp = torch.tensor(0.0, device=last.device)
        else:
            dist_c = torch.distributions.Normal(stick_mean, std)
            sticks = dist_c.sample().clamp(-1.0, 1.0)
            dist_b = torch.distributions.Bernoulli(logits=bin_logits)
            bins = dist_b.sample()
            dist_q = torch.distributions.Categorical(logits=qb_logits)
            qb_cls = dist_q.sample()
            logp = dist_c.log_prob(sticks).sum() + dist_b.log_prob(bins).sum() + dist_q.log_prob(qb_cls)

        return {
            "lx": float(sticks[0].item()),
            "ly": float(sticks[1].item()),
            "rx": float(sticks[2].item()),
            "ry": float(sticks[3].item()),
            "l_blade": int(bins[0].item()),
            "r_blade": int(bins[1].item()),
            "boost": int(bins[2].item()),
            "ob": int(bins[3].item()),
            "qb_cls": int(qb_cls.item()),
            "logp": float(logp.item()),
            "value": float(val.item()),
        }

    def evaluate_actions(self, seq: torch.Tensor, cont_act: torch.Tensor, bin_act: torch.Tensor, qb_act: torch.Tensor):
        """Evaluate log_prob, entropy, and value on last timestep of (B, T, in_dim)."""
        logits, values = self.forward(seq)
        last = logits[:, -1, :]
        val = values[:, -1]

        stick_mean = torch.tanh(last[:, 0:4])
        std = torch.exp(self.log_std.clamp(-3.0, 0.0)).unsqueeze(0).expand_as(stick_mean)
        dist_c = torch.distributions.Normal(stick_mean, std)
        dist_b = torch.distributions.Bernoulli(logits=last[:, 4:8])
        dist_q = torch.distributions.Categorical(logits=last[:, 8:11])

        logp = dist_c.log_prob(cont_act).sum(dim=-1) + dist_b.log_prob(bin_act).sum(dim=-1) + dist_q.log_prob(qb_act)
        ent = dist_c.entropy().sum(dim=-1) + dist_b.entropy().sum(dim=-1) + dist_q.entropy()
        return logp, ent, val

    def export_bin(self, path: Path) -> int:
        """Export pure FP32 actor weights for zero-dependency C++ inference."""
        path.parent.mkdir(parents=True, exist_ok=True)
        tensors: list[np.ndarray] = []

        def add(t: torch.Tensor) -> None:
            tensors.append(t.detach().cpu().contiguous().numpy().astype("<f4"))

        add(self.in_proj.weight)
        add(self.in_proj.bias)
        add(self.pos_emb)
        for blk in self.blocks:
            add(blk.ln1.weight)
            add(blk.ln1.bias)
            add(blk.attn.qkv.weight)
            add(blk.attn.qkv.bias)
            add(blk.attn.proj.weight)
            add(blk.attn.proj.bias)
            add(blk.ln2.weight)
            add(blk.ln2.bias)
            add(blk.fc1.weight)
            add(blk.fc1.bias)
            add(blk.fc2.weight)
            add(blk.fc2.bias)
        add(self.ln_f.weight)
        add(self.ln_f.bias)
        add(self.actor_head.weight)
        add(self.actor_head.bias)

        header = struct.pack(
            "<9I",
            WEIGHT_MAGIC,
            WEIGHT_VERSION,
            self.in_dim,
            self.ctx_len,
            self.d_model,
            self.n_layers,
            self.n_heads,
            self.d_ff,
            self.out_dim,
        )
        with path.open("wb") as f:
            f.write(header)
            for arr in tensors:
                f.write(arr.tobytes())
        return sum(arr.size for arr in tensors)
