# ACFA (BLJM55005) RPCS3 External Companion Tool

Runs the trained pure-weight Causal Transformer (`bin/blader_transformer.bin`, ~410 KB FP32) externally against **RPCS3** for single-player missions, Free Arena, and consenting RPCN (1.20 / 1.40) sparring lobbies.

- **Zero modifications** to RPCS3 or game files
- **100% human-observable fair inputs**: reads only positions, velocities, headings, AP, own EN, and faction flags — never opponent inputs or hidden enemy EN
- **Zero PyTorch dependency**: pure-NumPy inference (`~0.4 ms/frame` on CPU), with `actor + 0x23c` ally/enemy faction filtering, 8-slot independent velocity tracking + sticky target lock, and 0.6s OB toggle debounce

---

## Step 1: Enable PINE IPC in RPCS3
1. Open **RPCS3** and go to **Manage → IPC Settings**.
2. Check **Enable IPC Server**, keep the default port **`28012`**, and click OK.

---

## Step 2: Verify Telemetry in Read-Only Mode (Recommended)
Run with Python 3 (`numpy` required):
```bash
python3 acfa_rpcs3_ai.py --backend dryrun
```
Enter any ACFA (`BLJM55005`) sortie. The terminal prints live distance, yaw error, AP, EN, and predicted AI actions every 0.5s so you can verify telemetry before enabling controller output.

---

## Step 3: Enable Live Control
- **macOS (driverless via RPCS3 Keyboard mapping)**:
  1. Install `pip install pynput` and grant Accessibility permission to your terminal in *System Settings → Privacy & Security → Accessibility*.
  2. Configure RPCS3 pad input as **Keyboard** matching `pad_output.py` defaults (Left Stick `WASD`, Right Stick `IJKL`, `L2=Q`, `R2=E`, `Square=Z`, `Cross=X`, `Circle=C`, `Triangle=V`, `L3=F`).
  3. Run:
     ```bash
     python3 acfa_rpcs3_ai.py --backend keyboard --layout regular_b
     ```
     (`regular_a` and `simple` layouts are also supported.)

- **Windows (recommended — full analog sticks + 138/255 dual-stage QB pressure)**:
  1. Install the ViGEmBus driver and `pip install vgamepad`.
  2. Configure RPCS3 pad input as **XInput**.
  3. Run:
     ```bash
     python3 acfa_rpcs3_ai.py --backend vgamepad --layout regular_b
     ```

> **Online Etiquette**: Before testing in RPCN (including 1.20 / 1.40 lobbies), always inform the host and opponents and only use this tool in consenting AI sparring rooms.
