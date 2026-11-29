# ACFA Blader AI — Causal Transformer Player Agent

A learned-weight **Causal Transformer** player AI for ***Armored Core: For Answer*** (PS3 JP `BLJM55005`), trained end-to-end inside a semi-native multi-worker engine harness using **strictly human-observable telemetry**, and deployable with zero PyTorch dependency via both embedded C++ (`acfa-player-ai.exe`) and an external **RPCS3 Companion Tool** (`rpcs3_companion/`).

---

## Key Highlights

- **100% Human-Observable Fair Telemetry**: Uses only information visible to a human player on screen/HUD (positions, velocities, heading/pitch, own EN, AP, incoming missile proximity/direction, enemy facing, PA/grounded/OB state). Never reads opponent inputs, opponent hidden EN, or hidden internal parts (FCS/Generator/Boosters/OB/FRS).
- **Compact & Fast Causal Transformer**:
  - `d_model = 64`, `3` layers, `4` attention heads, `d_ff = 128`, `16`-frame (60 Hz) causal context window
  - `32`-dim fair observation + `9`-dim previous action = `41`-dim input → `11`-dim action head (4 continuous sticks `tanh`, 4 binary buttons `sigmoid`, 3-class Quick Boost pressure `softmax`)
  - **104,971 FP32 parameters** (`~410 KB` binary `.bin`), running in **~0.4 ms/frame** on CPU in pure C++ or pure NumPy (zero PyTorch required at inference time).
- **Zero-Loss Weight Expansion**: Supports upgrading the observation vector (e.g., `21 → 24 → 32` dims) via zero-initialized input projection expansion (`max_logit_diff = 0.00e+00` on frame 0), preserving 100% of previously trained combat skill.
- **Robust Multi-Worker PPO Training Harness**:
  - Single-Source-of-Truth C++ feature extraction (`RlObsPacket v3`) eliminating C++/Python feature drift
  - Per-missile Time-To-Impact (`TTI`) tracking covering both homing and lost-lock straight-flying missiles, plus 3D direction (`right`, `forward`, `up`)
  - 2048-frame chunked mid-episode PPO updates with GAE value bootstrapping
  - Permanently frozen skill anchor (`KL` regularization active on non-missile frames, relaxed on imminent missile frames)
  - Stalemate/timeout pause-menu auto-retreat (fixed `-4.5` penalty), rolling checkpoint history, per-opponent win/loss tracking, and automatic rollback on rotating-worker regression
- **PS3 Lua `setjmp`/`longjmp` Stability Fix**: Includes a C++ exception-based replay wrapper for ACFA's statically recompiled PS3 Lua `setjmp`/`longjmp` paths, eliminating recurring `0xc0000005` crashes during long unattended multi-worker training runs.

---

## Repository Structure

```text
.
├── source/
│   └── player_blader_ai.cpp        # Link-time --wrap hooks, C++ obs v3 extractor, BT teacher, C++ Transformer runtime
├── build_player_ai.py              # Self-contained --wrap build script (zero modifications to base objects.a)
├── ml/
│   ├── transformer_policy.py       # PyTorch Causal Transformer policy, zero-init weight loader, FP32 .bin exporter
│   ├── train_acfa_rl.py            # Unified BC warm-start + live multi-worker PPO trainer + Auto-Arena menu driver
│   ├── run_train.py                # Multi-worker Wine/ACFA process supervisor with isolated saves & auto-respawn
│   ├── rl_bridge.py                # Standalone bridge utilities
│   ├── launch_m2_test.py           # Training harness smoke test
│   └── checkpoints/
│       ├── blader_transformer.pt               # Current PyTorch checkpoint
│       ├── blader_transformer_ref.pt           # Clean reference checkpoint
│       └── blader_transformer_frozen_anchor.pt # Permanently frozen KL anchor
├── bin/
│   ├── blader_transformer.bin      # Exported FP32 runtime weights (41-dim input, 104,971 params)
│   └── blader_transformer_best.bin # Best exported FP32 weights
└── rpcs3_companion/
    ├── README.md                   # RPCS3 PINE IPC companion setup & usage guide
    ├── acfa_rpcs3_ai.py            # Main 60 Hz external AI loop for RPCS3
    ├── acfa_reader.py              # Read-only PINE memory reader (faction filter + sticky target lock)
    ├── pine_client.py              # RPCS3 PINE IPC client
    ├── tf_inference.py             # Zero-dependency pure-NumPy Causal Transformer runtime
    └── pad_output.py               # Keyboard (macOS/Linux) & ViGEmBus XInput (Windows) output backends
```

> **Note**: Proprietary game binaries, recompiled executables (`acfa-player-ai.exe`, `objects.a`), user savedata, and shader caches are intentionally excluded via `.gitignore`.

---

## Observation Space (`v3`, 32 Fair Features)

Computed once in C++ (`TransformerRuntime::extract_fair_obs`) and shared identically between live C++ inference and PPO training:

| Indices | Group | Description |
|---|---|---|
| `0..2` | Enemy Relative Position | Ego-centric `tanh(rel_right/200)`, `tanh(rel_up/120)`, `tanh(rel_fwd/200)` |
| `3..4` | Distance | Clamped 3D distance and horizontal distance (`/ 500m`) |
| `5..7` | Relative Velocity | Ego-centric enemy-minus-player velocity `(vr, vu, vf)` |
| `8..10` | Own Velocity | Ego-centric player velocity `(vr, vu, vf)` |
| `11..14` | Aim Error | `sin/cos(yaw_err)`, `sin/cos(pitch_err)` |
| `15..17` | Self Attitude & Log Dist | `yaw_rate * 4`, `pitch`, `log1p(dist3d) / 7` |
| `18..20` | Gauges | Own EN ratio, own AP ratio, enemy AP ratio |
| `21..25` | Incoming Missiles (TTI) | Most-imminent missile `urgency = 1/(1 + TTI/0.6)`, count within 400m `tanh(cnt/8)`, unit 3D direction `(rel_r, rel_f, rel_u)` |
| `26..27` | Enemy Facing | `e_facing_me` (`+1` aimed at player, `-1` player behind enemy), `e_yaw_rate * 4` |
| `28..31` | Self Tactical State | Own PA ratio, grounded flag, OB active flag, lock state slot (reserved `0.0` until verified) |

---

## Quick Start

### 1. Run with RPCS3 (No Compilation Needed)
See [`rpcs3_companion/README.md`](rpcs3_companion/README.md) for full setup instructions using RPCS3's built-in **PINE IPC** server and pure NumPy inference on `bin/blader_transformer.bin`.

### 2. Multi-Worker PPO Training (Semi-Native Port Harness)
```bash
# Example: 2 parallel workers (W0 grinds a specific boss via --rematch-forever, W1 rotates all 31 Arena opponents)
python3 -u ml/run_train.py \
  --mode ppo \
  --auto-arena \
  --rematch-forever \
  --auto-respawn \
  --workers 2 \
  --num-opponents 31
```

### 3. Rebuild Embedded C++ Hook Module
```bash
python3 build_player_ai.py
```
Requires the parent semi-native ACFA port build tree (`compile_commands.json` and unmodified base `objects.a`).

---

## Roadmap

- **Combat Perception**: Runtime verification of PA / grounded / OB signals, FCS red-lock state, and non-missile projectile awareness (rifles/grenades/rockets/lasers).
- **All-Round Weapon Interface**: Action-head expansion with negative-bias zero-impact initialization for back weapons, shoulder units, L/R weapon switching, manual purge, hangar weapons, and Assault Armor (with loadout-masked action gating).
- **Story Mission Support**: Multi-enemy observation slots (beyond the primary locked target) and enemy archetype conditioning.

---

## Disclaimer & Fair Play

This project is intended for single-player AI research, Arena benchmarking, and consenting AI-vs-AI / AI-sparring lobbies. Do not use external automation in unconsenting online matches. No copyrighted game assets or binaries are distributed in this repository.

---

## License

This project is licensed under the **GNU General Public License v3.0 (GPL-3.0)** — see the [LICENSE](LICENSE) file for details.
