// Embedded C++ Behavior-Tree Player Blader AI ("Turbo Shinkai" / 爆改真改刀机AI) for Arena 1v1.
// Self-contained link-time wrapper module (--wrap): zero modifications to objects.a!
// Toggle ON/OFF in gameplay: Controller SELECT/BACK (XINPUT_GAMEPAD_BACK), or keyboard F9.
#define WIN32_LEAN_AND_MEAN
#include <winsock2.h>
#include <ws2tcpip.h>
#include <windows.h>
#include <xinput.h>

#include <algorithm>
#include <atomic>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <memory>
#include <mutex>
#include <string>
#include <vector>

#include "common/bytes.h"
#include "ppu/ppu_recomp.h"
#include "runtime/config.h"
#include "runtime/game/frame_policy.h"
#include "runtime/game/menu_mouse.h"
#include "runtime/gamepads.h"
#include "runtime/input.h"
#include "runtime/log.h"
#include "runtime/memory.h"
#include "runtime/sysdialog.h"
#include "runtime/ui/overlay.h"

namespace {

constexpr float kPi = 3.14159265358979323846f;
constexpr float kDegToRad = kPi / 180.0f;

// Verified ACFA JP guest offsets (from kbm-controller-priority-20261026/input_hooks.cpp).
constexpr u32 kPlayerViewVtable = 0x01226c50;
constexpr u32 kTutorialViewVtable = 0x01226b90;
constexpr u32 kPlayerTurnSetSite = 0x006ef320;
constexpr u32 kOperatorTurnSiteB = 0x006e25dc;
constexpr u32 kPitchState = 48;
constexpr u32 kBodyRow2 = 464;
constexpr u32 kBodyPosition = 480;
constexpr u32 kYawRate = 516;
constexpr u32 kSlotCount = 19;
constexpr u32 kSlotBoost = 10;
constexpr u32 kSlotOveredBoost = 11;
constexpr u32 kSlotQuickBoost = 12;
constexpr u32 kSlotRightWeapon = 13;
constexpr u32 kSlotLeftWeapon = 14;

// Verified ACFA JP Arena duel component & actor offsets (from acfa-aretha-duel-result.cpp,
// ai-telemetry-fields.h, f_007df838, f_00703158, f_008ddf00/f_008ddf30).
constexpr u32 kDuelElapsed = 0x04;
constexpr u32 kDuelFinished = 0x08;
constexpr u32 kDuelPlayerActor = 0x0c;
constexpr u32 kDuelEnemyActor = 0x10;
constexpr u32 kActorPos = 0x40;
constexpr u32 kActorFactionMask = 0x234;  // 3x u32 bitmask checked by 0x002d6970 in f_0090c048
constexpr u32 kFcsFilterMask = 0xa0;      // 3x u32 hostile filter mask on FCS object
constexpr u32 kFcsOwnerActor = 0xd4;      // owner actor pointer on FCS object
constexpr u32 kActorApCurrent = 0x2d8;
constexpr u32 kActorApMax = 0x2dc;
constexpr u32 kActorBehavior = 0x2fc;
constexpr u32 kActorLockEnable = 0x328;
constexpr u32 kBehaviorMover = 0xd8;
constexpr u32 kMoverEnergyObj = 0xa0;
constexpr u32 kEnergyFlags = 0x00;
constexpr u32 kEnergyCurrent = 0x04;
constexpr u32 kEnergyMax = 0x08;

float rf(u32 ea) {
  u32 bits = ppu::r32(ea);
  float f;
  std::memcpy(&f, &bits, 4);
  return f;
}

float wrap_angle(float a) {
  a = std::fmod(a + kPi, 2.0f * kPi);
  return a < 0.0f ? a + kPi : a - kPi;
}

SHORT stick_short(float v) {
  float c = std::clamp(v, -1.0f, 1.0f);
  int iv = int(std::lround(c * 32767.0f));
  return SHORT(std::clamp(iv, -32767, 32767));
}

bool finite3(float x, float y, float z) {
  return std::isfinite(x) && std::isfinite(y) && std::isfinite(z);
}

// Apply an ACFA live action-table input code to XINPUT_GAMEPAD.
// Codes: 08=Circle(B), 09=Triangle(Y), 0a=Square(X), 0b=Cross(A),
//        0c=L1(LB), 0d=L2(LT), 0e=R1(RB), 0f=R2(RT), 10=L3, 11=R3.
void press_code(XINPUT_GAMEPAD& g, u8 code, u8 pressure = 255) {
  switch (code) {
    case 0x08: g.wButtons |= XINPUT_GAMEPAD_B; break;
    case 0x09: g.wButtons |= XINPUT_GAMEPAD_Y; break;
    case 0x0a: g.wButtons |= XINPUT_GAMEPAD_X; break;
    case 0x0b: g.wButtons |= XINPUT_GAMEPAD_A; break;
    case 0x0c: g.wButtons |= XINPUT_GAMEPAD_LEFT_SHOULDER; break;
    case 0x0d: g.bLeftTrigger = std::max(g.bLeftTrigger, pressure); break;
    case 0x0e: g.wButtons |= XINPUT_GAMEPAD_RIGHT_SHOULDER; break;
    case 0x0f: g.bRightTrigger = std::max(g.bRightTrigger, pressure); break;
    case 0x10: g.wButtons |= XINPUT_GAMEPAD_LEFT_THUMB; break;
    case 0x11: g.wButtons |= XINPUT_GAMEPAD_RIGHT_THUMB; break;
    default: break;
  }
}

struct AcSample {
  u32 body = 0;
  float x = 0, y = 0, z = 0;
  float vx = 0, vy = 0, vz = 0;
  float heading = 0;
  float yaw_rate = 0;
  u64 tick = 0;
  bool valid = false;
};

struct DuelTelemetry {
  u32 component = 0;
  u32 player_actor = 0;
  u32 enemy_actor = 0;
  float elapsed_sec = 0.0f;
  u32 finished = 0;
  float player_ap = 0.0f;
  float player_ap_max = 0.0f;
  float enemy_ap = 0.0f;
  float enemy_ap_max = 0.0f;
  float player_en = 0.0f;
  float player_en_max = 0.0f;
  u32 player_en_flags = 0;
  bool ap_valid = false;
  bool en_valid = false;
  u64 tick = 0;
};

struct WorldState {
  std::mutex mu;
  u64 obs_tick = 0;
  AcSample player;
  AcSample enemy;
  // 8-slot independent enemy tracker + sticky target lock (prevents multi-enemy ping-pong!)
  static constexpr int kMaxEnemies = 8;
  AcSample enemy_slots[kMaxEnemies]{};
  u32 enemy_slot_actors[kMaxEnemies]{};
  u32 locked_enemy_body = 0;
  u64 lock_since_tick = 0;
  // Universal actor & team/faction registry (filters out allies like Old King in Story Missions!)
  static constexpr int kMaxActors = 64;
  u32 known_actors[kMaxActors]{};
  int known_actor_count = 0;
  u32 tracked_player_actor = 0;
  u32 player_mask[3]{};
  bool player_mask_valid = false;
  u32 player_fcs_mask[3]{};
  bool player_fcs_mask_valid = false;
  u32 logged_ally_bodies[8]{};
  int logged_ally_count = 0;
  DuelTelemetry duel;
  float player_pitch = 0.0f;
  bool pitch_valid = false;
  // Per-missile TTI tracker (updated by f_007ec5c0 hook; tracks BOTH homing and lost-lock missiles!)
  struct MissileSlot {
    u32 obj = 0;
    float prev_dist = 0.0f;
    u64 last_lf = 0;
  };
  static constexpr int kMaxTrackedMissiles = 128;
  MissileSlot missile_slots[kMaxTrackedMissiles]{};
  u64 missile_frame = 0;
  int missile_count = 0;
  float nearest_missile_dist = 1e9f;
  float best_m_urgency = 0.0f;
  u64 last_missile_logic_frame = 0;
  float m_urgency = 0.0f;
  float m_count_norm = 0.0f;
  float m_rel_r = 0.0f;
  float m_rel_f = 0.0f;
  float m_rel_u = 0.0f;
  u32 missile_log_count = 0;
  // Verified self tactical state (PA, Grounded, OB, Lock)
  float p_pa_ratio = 0.0f;
  bool pa_valid = false;
  float p_grounded = 0.0f;
  bool ground_valid = false;
  bool ground_vt_logged = false;
  float p_ob_active = 0.0f;
  bool ob_valid = false;
  float p_lock_state = 0.0f;
  bool lock_valid = false;
  // Live in-game action codes (defaults to Regular-A: Square=L, Cross=R, L2=Boost, R2=QB, Tri=OB).
  u8 code_left_blade = 0x0a;
  u8 code_right_blade = 0x0b;
  u8 code_boost = 0x0d;
  u8 code_qb = 0x0f;
  u8 code_ob = 0x09;
  bool codes_logged = false;
};

WorldState g_world;
std::atomic<u32> g_ai_player_state{0};
std::atomic<u32> g_ai_player_turn{0};
std::atomic<u32> g_ai_player_mover{0};
std::atomic<u32> g_player_en_obj{0};
std::atomic<u32> g_player_pa_obj{0};
std::atomic<u32> g_last_valid_lua_alloc{0};
std::atomic<u32> g_lua_guard_hits{0};
std::atomic<bool> g_ai_enabled{false};
std::atomic<u64> g_logic_frame_counter{0};
std::atomic<u64> g_present_counter{0};

bool rl_train_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("ACFA_RL_TRAIN");
    return s && s[0] == '1';
  }();
  return on;
}

bool rl_no_render_enabled() {
  static const bool on = [] {
    const char* s = std::getenv("ACFA_RL_NO_RENDER");
    return s && s[0] == '1';
  }();
  return on;
}

int rl_port() {
  static const int port = [] {
    const char* s = std::getenv("ACFA_RL_PORT");
    return (s && s[0]) ? std::atoi(s) : 0;
  }();
  return port;
}

int rl_present_divisor() {
  static const int div = [] {
    const char* s = std::getenv("ACFA_RL_PRESENT_DIV");
    int v = (s && s[0]) ? std::atoi(s) : 8;
    return std::clamp(v, 1, 60);
  }();
  return div;
}

#pragma pack(push, 1)
struct RlObsPacket {
  u32 magic;         // 0x4146524C ("AFRL")
  u32 version;       // 3 (Single-Source-of-Truth C++ obs vector!)
  u32 obs_dim;       // 32
  u32 aux_valid;     // bit0=pa_valid, bit1=ground_valid, bit2=ob_valid, bit3=lock_valid
  u64 step_id;
  u32 flags;         // bit0=in_gameplay, bit1=duel_bound, bit2=duel_finished, bit3=en_valid, bit4=bodies_valid
  float elapsed_sec;
  float player_ap, player_ap_max;
  float enemy_ap, enemy_ap_max;
  float player_en, player_en_max;
  float dist3d, horiz_spd, lat_vel, p_heading;
  float bt_lx, bt_ly, bt_rx, bt_ry;
  u8 bt_l_blade, bt_r_blade, bt_boost, bt_ob, bt_qb_cls;
  u8 pad_align[3];
  float obs[32];
};

struct RlActPacket {
  u32 magic;         // 0x41464143 ("AFAC")
  u32 mode;          // 0=use BT, 1=use NN logical action, 2=raw menu pad
  float lx, ly, rx, ry;
  u8 l_blade, r_blade, boost, ob, qb_cls;
  u8 pad0;
  u16 raw_buttons;
};
#pragma pack(pop)

struct RlSocketClient {
  bool wsa_init = false;
  SOCKET sock = INVALID_SOCKET;
  u64 next_retry_ms = 0;

  void close_sock() {
    if (sock != INVALID_SOCKET) {
      closesocket(sock);
      sock = INVALID_SOCKET;
    }
  }

  bool ensure_connected(int port) {
    if (port <= 0) return false;
    if (sock != INVALID_SOCKET) return true;
    u64 now_ms = GetTickCount64();
    if (now_ms < next_retry_ms) return false;
    next_retry_ms = now_ms + 500;

    if (!wsa_init) {
      WSADATA wd{};
      if (WSAStartup(MAKEWORD(2, 2), &wd) != 0) return false;
      wsa_init = true;
    }
    SOCKET s = socket(AF_INET, SOCK_STREAM, IPPROTO_TCP);
    if (s == INVALID_SOCKET) return false;

    int nodelay = 1;
    setsockopt(s, IPPROTO_TCP, TCP_NODELAY, reinterpret_cast<const char*>(&nodelay), sizeof(nodelay));
    DWORD timeout_ms = 15000;
    setsockopt(s, SOL_SOCKET, SO_RCVTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));
    setsockopt(s, SOL_SOCKET, SO_SNDTIMEO, reinterpret_cast<const char*>(&timeout_ms), sizeof(timeout_ms));

    sockaddr_in addr{};
    addr.sin_family = AF_INET;
    addr.sin_port = htons(u16(port));
    addr.sin_addr.s_addr = htonl(INADDR_LOOPBACK);
    if (connect(s, reinterpret_cast<sockaddr*>(&addr), sizeof(addr)) != 0) {
      closesocket(s);
      return false;
    }
    sock = s;
    LOG_I("player-ai", "RL-BRIDGE connected to 127.0.0.1:%d", port);
    return true;
  }

  bool send_all(const void* buf, int len) {
    const char* p = static_cast<const char*>(buf);
    int sent = 0;
    while (sent < len) {
      int n = send(sock, p + sent, len - sent, 0);
      if (n <= 0) return false;
      sent += n;
    }
    return true;
  }

  bool recv_all(void* buf, int len) {
    char* p = static_cast<char*>(buf);
    int got = 0;
    while (got < len) {
      int n = recv(sock, p + got, len - got, 0);
      if (n <= 0) return false;
      got += n;
    }
    return true;
  }

  bool exchange(int port, const RlObsPacket& obs, RlActPacket& act) {
    if (!ensure_connected(port)) return false;
    if (!send_all(&obs, int(sizeof(obs))) || !recv_all(&act, int(sizeof(act))) || act.magic != 0x41464143u) {
      LOG_W("player-ai", "RL-BRIDGE disconnected from 127.0.0.1:%d, falling back to BT", port);
      close_sock();
      return false;
    }
    return true;
  }
};

RlSocketClient g_rl_client;
u64 g_rl_step_id = 0;

// ---- Zero-Dependency Pure C++ Causal Transformer Inference Engine ----
struct TransformerRuntime {
  static constexpr u32 kMagic = 0x41465446u;  // "AFTF"
  static constexpr u32 kVersion = 1u;
  static constexpr int kObsDim = 32;
  static constexpr int kActDim = 9;
  static constexpr int kInDim = 41;
  static constexpr int kOutDim = 11;

  u32 in_dim = 0, ctx_len = 0, d_model = 0, n_layers = 0, n_heads = 0, d_ff = 0, out_dim = 0;
  std::vector<float> weights;
  bool loaded = false;

  // Offsets into weights[]
  size_t off_in_w = 0, off_in_b = 0, off_pos = 0;
  struct LayerOff {
    size_t ln1_w, ln1_b, qkv_w, qkv_b, proj_w, proj_b;
    size_t ln2_w, ln2_b, fc1_w, fc1_b, fc2_w, fc2_b;
  };
  std::vector<LayerOff> layers;
  size_t off_lnf_w = 0, off_lnf_b = 0, off_head_w = 0, off_head_b = 0;

  // Rolling context window [ctx_len][in_dim] + prev_act[9]
  std::vector<float> ctx_buf;
  float prev_act[kActDim] = {};

  void reset_context() {
    std::fill(ctx_buf.begin(), ctx_buf.end(), 0.0f);
    std::memset(prev_act, 0, sizeof(prev_act));
  }

  static std::string default_weight_path() {
    char exe_path[MAX_PATH] = {};
    DWORD n = GetModuleFileNameA(nullptr, exe_path, MAX_PATH);
    std::string s(exe_path, n);
    size_t slash = s.find_last_of("\\/");
    if (slash != std::string::npos) s.resize(slash + 1);
    return s + "blader_transformer.bin";
  }

  bool load(const std::string& path) {
    FILE* f = std::fopen(path.c_str(), "rb");
    if (!f) {
      loaded = false;
      return false;
    }
    u32 hdr[9] = {};
    if (std::fread(hdr, sizeof(u32), 9, f) != 9 || hdr[0] != kMagic || hdr[1] != kVersion) {
      std::fclose(f);
      loaded = false;
      return false;
    }
    in_dim = hdr[2]; ctx_len = hdr[3]; d_model = hdr[4];
    n_layers = hdr[5]; n_heads = hdr[6]; d_ff = hdr[7]; out_dim = hdr[8];
    if (in_dim != kInDim || out_dim != kOutDim || ctx_len == 0 || ctx_len > 64 ||
        d_model == 0 || n_heads == 0 || (d_model % n_heads) != 0) {
      std::fclose(f);
      loaded = false;
      return false;
    }

    size_t pos = 0;
    auto alloc = [&](size_t cnt) { size_t o = pos; pos += cnt; return o; };
    off_in_w = alloc(size_t(d_model) * in_dim);
    off_in_b = alloc(d_model);
    off_pos = alloc(size_t(ctx_len) * d_model);
    layers.resize(n_layers);
    for (u32 l = 0; l < n_layers; ++l) {
      auto& L = layers[l];
      L.ln1_w = alloc(d_model); L.ln1_b = alloc(d_model);
      L.qkv_w = alloc(size_t(3 * d_model) * d_model); L.qkv_b = alloc(3 * d_model);
      L.proj_w = alloc(size_t(d_model) * d_model); L.proj_b = alloc(d_model);
      L.ln2_w = alloc(d_model); L.ln2_b = alloc(d_model);
      L.fc1_w = alloc(size_t(d_ff) * d_model); L.fc1_b = alloc(d_ff);
      L.fc2_w = alloc(size_t(d_model) * d_ff); L.fc2_b = alloc(d_model);
    }
    off_lnf_w = alloc(d_model); off_lnf_b = alloc(d_model);
    off_head_w = alloc(size_t(out_dim) * d_model); off_head_b = alloc(out_dim);

    weights.resize(pos);
    size_t got = std::fread(weights.data(), sizeof(float), pos, f);
    std::fclose(f);
    if (got != pos) {
      loaded = false;
      return false;
    }
    ctx_buf.assign(size_t(ctx_len) * in_dim, 0.0f);
    reset_context();
    loaded = true;
    LOG_I("player-ai", "TF-AI loaded %s (%zu params, d=%u L=%u H=%u ctx=%u)",
          path.c_str(), pos, d_model, n_layers, n_heads, ctx_len);
    return true;
  }

  static void layernorm(const float* x, const float* w, const float* b, float* y, int D) {
    float mean = 0.0f;
    for (int i = 0; i < D; ++i) mean += x[i];
    mean /= float(D);
    float var = 0.0f;
    for (int i = 0; i < D; ++i) { float d = x[i] - mean; var += d * d; }
    float inv = 1.0f / std::sqrt(var / float(D) + 1e-5f);
    for (int i = 0; i < D; ++i) y[i] = (x[i] - mean) * inv * w[i] + b[i];
  }

  static void linear(const float* x, const float* w, const float* b, float* y, int in_f, int out_f) {
    for (int o = 0; o < out_f; ++o) {
      const float* row = w + size_t(o) * in_f;
      float s = b[o];
      for (int i = 0; i < in_f; ++i) s += row[i] * x[i];
      y[o] = s;
    }
  }

  static float gelu_tanh(float x) {
    return 0.5f * x * (1.0f + std::tanh(0.7978845608f * (x + 0.044715f * x * x * x)));
  }

  static void extract_fair_obs(const AcSample& p, const AcSample& e, float p_pitch, bool pitch_valid,
                               const DuelTelemetry& duel,
                               float m_urgency, float m_count_norm, float m_rel_r, float m_rel_f, float m_rel_u,
                               float p_pa_ratio, float p_grounded, float p_ob_active, float p_lock_state,
                               float out[kObsDim]) {
    float raw_dx = e.x - p.x, raw_dy = e.y - p.y, raw_dz = e.z - p.z;
    float horiz_dist = std::hypot(raw_dx, raw_dz);
    float dist3d = std::sqrt(raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz);

    float fwd_x = std::sin(p.heading), fwd_z = std::cos(p.heading);
    float right_x = std::cos(p.heading), right_z = -std::sin(p.heading);

    float rel_r = raw_dx * right_x + raw_dz * right_z;
    float rel_f = raw_dx * fwd_x + raw_dz * fwd_z;
    float rel_u = raw_dy;

    float rvx = e.vx - p.vx, rvy = e.vy - p.vy, rvz = e.vz - p.vz;
    float rel_vr = rvx * right_x + rvz * right_z;
    float rel_vf = rvx * fwd_x + rvz * fwd_z;
    float rel_vu = rvy;

    float p_vr = p.vx * right_x + p.vz * right_z;
    float p_vf = p.vx * fwd_x + p.vz * fwd_z;
    float p_vu = p.vy;

    float desired_yaw = std::atan2(raw_dx, raw_dz);
    float yaw_err = wrap_angle(desired_yaw - p.heading);
    float desired_pitch = std::atan2(raw_dy, std::max(horiz_dist, 1.0f));
    float pitch_val = pitch_valid ? p_pitch : 0.0f;
    float pitch_err = desired_pitch - pitch_val;

    float en_r = (duel.en_valid && duel.player_en_max > 0.0f) ? (duel.player_en / duel.player_en_max) : 0.5f;
    float pap_r = (duel.player_ap_max > 0.0f) ? (duel.player_ap / duel.player_ap_max) : 1.0f;
    float eap_r = (duel.enemy_ap_max > 0.0f) ? (duel.enemy_ap / duel.enemy_ap_max) : 1.0f;

    out[0] = std::tanh(rel_r / 200.0f);
    out[1] = std::tanh(rel_u / 120.0f);
    out[2] = std::tanh(rel_f / 200.0f);
    out[3] = std::clamp(dist3d / 500.0f, 0.0f, 2.0f);
    out[4] = std::clamp(horiz_dist / 500.0f, 0.0f, 2.0f);
    out[5] = std::tanh(rel_vr / 250.0f);
    out[6] = std::tanh(rel_vu / 150.0f);
    out[7] = std::tanh(rel_vf / 250.0f);
    out[8] = std::tanh(p_vr / 250.0f);
    out[9] = std::tanh(p_vu / 150.0f);
    out[10] = std::tanh(p_vf / 250.0f);
    out[11] = std::sin(yaw_err);
    out[12] = std::cos(yaw_err);
    out[13] = std::sin(pitch_err);
    out[14] = std::cos(pitch_err);
    out[15] = std::clamp(p.yaw_rate * 4.0f, -2.0f, 2.0f);
    out[16] = std::clamp(pitch_val, -1.5f, 1.5f);
    out[17] = std::log1p(dist3d) / 7.0f;
    out[18] = std::clamp(en_r, 0.0f, 1.0f);
    // Enemy facing toward player (+1 = enemy aimed directly at player, -1 = player behind enemy back)
    float e_fwd_x = std::sin(e.heading), e_fwd_z = std::cos(e.heading);
    float e_facing_me = (horiz_dist > 1e-3f) ? ((-raw_dx * e_fwd_x - raw_dz * e_fwd_z) / horiz_dist) : 0.0f;

    out[19] = std::clamp(pap_r, 0.0f, 1.0f);
    out[20] = std::clamp(eap_r, 0.0f, 1.0f);
    out[21] = std::clamp(m_urgency, 0.0f, 1.0f);
    out[22] = std::clamp(m_count_norm, 0.0f, 1.0f);
    out[23] = std::clamp(m_rel_r, -1.0f, 1.0f);
    out[24] = std::clamp(m_rel_f, -1.0f, 1.0f);
    out[25] = std::clamp(m_rel_u, -1.0f, 1.0f);
    out[26] = std::clamp(e_facing_me, -1.0f, 1.0f);
    out[27] = std::clamp(e.yaw_rate * 4.0f, -2.0f, 2.0f);
    out[28] = std::clamp(p_pa_ratio, 0.0f, 1.0f);
    out[29] = std::clamp(p_grounded, 0.0f, 1.0f);
    out[30] = std::clamp(p_ob_active, 0.0f, 1.0f);
    out[31] = std::clamp(p_lock_state, 0.0f, 1.0f);
  }

  void infer_step(const AcSample& p, const AcSample& e, float p_pitch, bool pitch_valid,
                  const DuelTelemetry& duel,
                  float m_urgency, float m_count_norm, float m_rel_r, float m_rel_f, float m_rel_u,
                  float p_pa_ratio, float p_grounded, float p_ob_active, float p_lock_state,
                  float& lx, float& ly, float& rx, float& ry,
                  u8& lb, u8& rb, u8& bo, u8& ob, u8& qb_cls) {
    const int T = int(ctx_len), D = int(d_model), H = int(n_heads), HD = D / H, FF = int(d_ff);
    // Shift context left by 1 frame
    std::memmove(ctx_buf.data(), ctx_buf.data() + kInDim, size_t(T - 1) * kInDim * sizeof(float));
    float* cur_tok = ctx_buf.data() + size_t(T - 1) * kInDim;
    extract_fair_obs(p, e, p_pitch, pitch_valid, duel,
                     m_urgency, m_count_norm, m_rel_r, m_rel_f, m_rel_u,
                     p_pa_ratio, p_grounded, p_ob_active, p_lock_state, cur_tok);
    std::memcpy(cur_tok + kObsDim, prev_act, kActDim * sizeof(float));

    const float* W = weights.data();
    std::vector<float> x(size_t(T) * D);
    for (int t = 0; t < T; ++t) {
      linear(ctx_buf.data() + size_t(t) * kInDim, W + off_in_w, W + off_in_b, x.data() + size_t(t) * D, kInDim, D);
      const float* pe = W + off_pos + size_t(t) * D;
      for (int d = 0; d < D; ++d) x[size_t(t) * D + d] += pe[d];
    }

    std::vector<float> norm(size_t(T) * D);
    std::vector<float> qkv(size_t(T) * 3 * D);
    std::vector<float> attn_out(size_t(T) * D);
    std::vector<float> proj_out(D);
    std::vector<float> ff_hid(FF);
    float scores[64];
    float scale = 1.0f / std::sqrt(float(HD));

    for (u32 li = 0; li < n_layers; ++li) {
      const auto& L = layers[li];
      for (int t = 0; t < T; ++t) {
        layernorm(x.data() + size_t(t) * D, W + L.ln1_w, W + L.ln1_b, norm.data() + size_t(t) * D, D);
        linear(norm.data() + size_t(t) * D, W + L.qkv_w, W + L.qkv_b, qkv.data() + size_t(t) * 3 * D, D, 3 * D);
      }
      for (int t = 0; t < T; ++t) {
        for (int h = 0; h < H; ++h) {
          const float* q = qkv.data() + size_t(t) * 3 * D + h * HD;
          float max_s = -1e30f;
          for (int k = 0; k <= t; ++k) {
            const float* kv = qkv.data() + size_t(k) * 3 * D + D + h * HD;
            float s = 0.0f;
            for (int i = 0; i < HD; ++i) s += q[i] * kv[i];
            s *= scale;
            scores[k] = s;
            if (s > max_s) max_s = s;
          }
          float sum_e = 0.0f;
          for (int k = 0; k <= t; ++k) { scores[k] = std::exp(scores[k] - max_s); sum_e += scores[k]; }
          float inv_e = 1.0f / sum_e;
          float* out_h = attn_out.data() + size_t(t) * D + h * HD;
          std::memset(out_h, 0, size_t(HD) * sizeof(float));
          for (int k = 0; k <= t; ++k) {
            float w = scores[k] * inv_e;
            const float* v = qkv.data() + size_t(k) * 3 * D + 2 * D + h * HD;
            for (int i = 0; i < HD; ++i) out_h[i] += w * v[i];
          }
        }
        linear(attn_out.data() + size_t(t) * D, W + L.proj_w, W + L.proj_b, proj_out.data(), D, D);
        for (int d = 0; d < D; ++d) x[size_t(t) * D + d] += proj_out[d];

        layernorm(x.data() + size_t(t) * D, W + L.ln2_w, W + L.ln2_b, norm.data() + size_t(t) * D, D);
        linear(norm.data() + size_t(t) * D, W + L.fc1_w, W + L.fc1_b, ff_hid.data(), D, FF);
        for (int i = 0; i < FF; ++i) ff_hid[i] = gelu_tanh(ff_hid[i]);
        linear(ff_hid.data(), W + L.fc2_w, W + L.fc2_b, proj_out.data(), FF, D);
        for (int d = 0; d < D; ++d) x[size_t(t) * D + d] += proj_out[d];
      }
    }

    // Final LayerNorm + Actor Head on last token (T - 1)
    layernorm(x.data() + size_t(T - 1) * D, W + off_lnf_w, W + off_lnf_b, norm.data(), D);
    float logits[kOutDim];
    linear(norm.data(), W + off_head_w, W + off_head_b, logits, D, kOutDim);

    lx = std::tanh(logits[0]);
    ly = std::tanh(logits[1]);
    rx = std::tanh(logits[2]);
    ry = std::tanh(logits[3]);
    lb = (logits[4] > 0.0f) ? 1 : 0;
    rb = (logits[5] > 0.0f) ? 1 : 0;
    bo = (logits[6] > 0.0f) ? 1 : 0;
    ob = (logits[7] > 0.0f) ? 1 : 0;
    qb_cls = 0;
    if (logits[9] > logits[8] && logits[9] >= logits[10]) qb_cls = 1;
    else if (logits[10] > logits[8] && logits[10] > logits[9]) qb_cls = 2;

    prev_act[0] = lx; prev_act[1] = ly; prev_act[2] = rx; prev_act[3] = ry;
    prev_act[4] = float(lb); prev_act[5] = float(rb); prev_act[6] = float(bo);
    prev_act[7] = float(ob); prev_act[8] = 0.5f * float(qb_cls);
  }
};

TransformerRuntime g_tf;
bool g_tf_init_attempted = false;
bool g_use_transformer = false;
bool g_prev_f10 = false;

void register_known_actor(u32 actor) {
  if (actor < 0x10000u || !rt::vm::committed(actor, 0x330)) return;
  std::lock_guard lk(g_world.mu);
  for (int i = 0; i < g_world.known_actor_count; ++i) {
    if (g_world.known_actors[i] == actor) return;
  }
  if (g_world.known_actor_count < WorldState::kMaxActors) {
    g_world.known_actors[g_world.known_actor_count++] = actor;
  }
}

u32 find_actor_near_locked(float x, float y, float z, u32 exclude_actor) {
  u32 best_a = 0;
  float best_d2 = 225.0f;  // 15.0m radius match between body pos and actor pos
  auto check = [&](u32 a) {
    if (!a || a == exclude_actor || a < 0x10000u || !rt::vm::committed(a, 0x330)) return;
    float cur_ap = rf(a + kActorApCurrent);
    float max_ap = rf(a + kActorApMax);
    if (!std::isfinite(cur_ap) || !std::isfinite(max_ap) || max_ap <= 10.0f || max_ap > 1e7f ||
        cur_ap < -1.0f || cur_ap > max_ap * 1.1f) return;
    float ax = rf(a + kActorPos), ay = rf(a + kActorPos + 4), az = rf(a + kActorPos + 8);
    if (!finite3(ax, ay, az)) return;
    float dx = ax - x, dy = ay - y, dz = az - z;
    float d2 = dx * dx + dy * dy + dz * dz;
    if (d2 < best_d2) {
      best_d2 = d2;
      best_a = a;
    }
  };
  if (g_world.duel.ap_valid) {
    check(g_world.duel.player_actor);
    check(g_world.duel.enemy_actor);
  }
  for (int i = 0; i < g_world.known_actor_count; ++i) {
    check(g_world.known_actors[i]);
  }
  return best_a;
}

void observe_ac_body(u32 turn_obj, u32 body_ea, float x, float y, float z,
                     float fwd_x, float fwd_z, float yaw_rate) {
  if (!body_ea || !finite3(x, y, z)) return;
  if (!std::isfinite(fwd_x) || !std::isfinite(fwd_z)) return;
  if (std::fabs(x) > 1e6f || std::fabs(y) > 1e6f || std::fabs(z) > 1e6f) return;

  u32 player_turn = g_ai_player_turn.load(std::memory_order_relaxed);
  if (!player_turn) return;

  std::lock_guard lk(g_world.mu);
  ++g_world.obs_tick;
  float heading = std::atan2(fwd_x, fwd_z);

  auto update_sample = [&](AcSample& dst) {
    if (dst.valid && dst.body == body_ea) {
      float nvx = (x - dst.x) * 60.0f;
      float nvy = (y - dst.y) * 60.0f;
      float nvz = (z - dst.z) * 60.0f;
      if (std::fabs(nvx) < 1500.0f && std::fabs(nvy) < 1500.0f && std::fabs(nvz) < 1500.0f) {
        dst.vx = dst.vx * 0.65f + nvx * 0.35f;
        dst.vy = dst.vy * 0.65f + nvy * 0.35f;
        dst.vz = dst.vz * 0.65f + nvz * 0.35f;
      } else {
        dst.vx = dst.vy = dst.vz = 0.0f;
      }
    } else {
      dst.vx = dst.vy = dst.vz = 0.0f;
    }
    dst.body = body_ea;
    dst.x = x;
    dst.y = y;
    dst.z = z;
    dst.heading = heading;
    dst.yaw_rate = std::isfinite(yaw_rate) ? yaw_rate : 0.0f;
    dst.tick = g_world.obs_tick;
    dst.valid = true;
  };

  auto evict_enemy_body = [&](u32 b) {
    for (int i = 0; i < WorldState::kMaxEnemies; ++i) {
      if (g_world.enemy_slots[i].valid && g_world.enemy_slots[i].body == b) {
        g_world.enemy_slots[i].valid = false;
        g_world.enemy_slot_actors[i] = 0;
      }
    }
    if (g_world.locked_enemy_body == b) g_world.locked_enemy_body = 0;
    if (g_world.enemy.valid && g_world.enemy.body == b) g_world.enemy.valid = false;
  };

  if (turn_obj == player_turn) {
    update_sample(g_world.player);
    // Track player actor & team/faction ID (works in BOTH Arena and Story Missions!)
    u32 pa = g_world.duel.ap_valid ? g_world.duel.player_actor : g_world.tracked_player_actor;
    if (!pa || !rt::vm::committed(pa, 0x330)) {
      pa = find_actor_near_locked(x, y, z, 0);
    }
    if (pa && rt::vm::committed(pa, 0x330)) {
      u32 m0 = ppu::r32(pa + kActorFactionMask);
      u32 m1 = ppu::r32(pa + kActorFactionMask + 4);
      u32 m2 = ppu::r32(pa + kActorFactionMask + 8);
      if (g_world.tracked_player_actor != pa) {
        g_world.tracked_player_actor = pa;
        LOG_I("player-ai", "FACTION-BIND player_actor=0x%08x mask=(0x%08x,0x%08x,0x%08x)", pa, m0, m1, m2);
      }
      g_world.player_mask[0] = m0;
      g_world.player_mask[1] = m1;
      g_world.player_mask[2] = m2;
      g_world.player_mask_valid = true;
      // In Story Missions (no 1v1 duel component), feed live player AP & EN to Transformer!
      if (!g_world.duel.ap_valid) {
        float pap = rf(pa + kActorApCurrent), papm = rf(pa + kActorApMax);
        if (std::isfinite(pap) && std::isfinite(papm) && papm > 10.0f) {
          g_world.duel.player_ap = pap;
          g_world.duel.player_ap_max = papm;
        }
        u32 en_obj = g_player_en_obj.load(std::memory_order_relaxed);
        if (en_obj && rt::vm::committed(en_obj, 0x10)) {
          float ce = rf(en_obj + kEnergyCurrent), me = rf(en_obj + kEnergyMax);
          if (std::isfinite(ce) && std::isfinite(me) && me > 10.0f && me < 1e7f && ce >= 0.0f && ce <= me * 1.15f) {
            g_world.duel.player_en = ce;
            g_world.duel.player_en_max = me;
            g_world.duel.en_valid = true;
          }
        }
      }
    }
  } else if (g_world.player.valid && body_ea != g_world.player.body) {
    // 0) Universal Ally/Enemy Faction Filter (exact 0x002d6970 bitmask check!) + Dead/Unlockable Filter
    u32 ea = find_actor_near_locked(x, y, z, g_world.tracked_player_actor);
    if (ea && rt::vm::committed(ea, 0x330)) {
      u32 tm0 = ppu::r32(ea + kActorFactionMask);
      u32 tm1 = ppu::r32(ea + kActorFactionMask + 4);
      u32 tm2 = ppu::r32(ea + kActorFactionMask + 8);
      u32 lock_en = ppu::r32(ea + kActorLockEnable);
      float cur_ap = rf(ea + kActorApCurrent);

      bool is_ally = false;
      // Never filter out the confirmed 1v1 Arena opponent!
      bool is_duel_enemy = (g_world.duel.ap_valid && ea == g_world.duel.enemy_actor);
      if (!is_duel_enemy && g_world.player_mask_valid && g_world.player_mask[2] != 0u) {
        // Word 2 (actor + 0x23c) is the exact faction/team bit (e.g. 0x2000 = player/allies, 0x4000 = hostiles).
        if ((tm2 & g_world.player_mask[2]) != 0u) {
          is_ally = true;
        }
      }
      if (is_ally) {
        evict_enemy_body(body_ea);
        bool already_logged = false;
        for (int i = 0; i < g_world.logged_ally_count; ++i) {
          if (g_world.logged_ally_bodies[i] == body_ea) { already_logged = true; break; }
        }
        if (!already_logged && g_world.logged_ally_count < 8) {
          g_world.logged_ally_bodies[g_world.logged_ally_count++] = body_ea;
          LOG_I("player-ai", "ALLY-FILTER ignored teammate body=0x%08x actor=0x%08x mask=(0x%08x,0x%08x,0x%08x)",
                body_ea, ea, tm0, tm1, tm2);
        }
        return;
      }
      if (cur_ap <= 0.0f || lock_en == 0) {
        evict_enemy_body(body_ea);
        return;
      }
    }

    // 1) Update this enemy's own independent slot (preserves smooth velocity per enemy!)
    int slot_idx = -1;
    int oldest_idx = 0;
    u64 oldest_tick = UINT64_MAX;
    for (int i = 0; i < WorldState::kMaxEnemies; ++i) {
      if (g_world.enemy_slots[i].valid && g_world.enemy_slots[i].body == body_ea) {
        slot_idx = i;
        break;
      }
      if (!g_world.enemy_slots[i].valid) {
        if (slot_idx < 0) slot_idx = i;
      } else if (g_world.enemy_slots[i].tick < oldest_tick) {
        oldest_tick = g_world.enemy_slots[i].tick;
        oldest_idx = i;
      }
    }
    if (slot_idx < 0) slot_idx = oldest_idx;
    update_sample(g_world.enemy_slots[slot_idx]);
    if (ea) g_world.enemy_slot_actors[slot_idx] = ea;

    // 2) Sticky target selection with hysteresis (prevents ping-pong in 1v5 / 2v2!)
    auto dist3_to_player = [&](const AcSample& s) {
      float dx = s.x - g_world.player.x, dy = s.y - g_world.player.y, dz = s.z - g_world.player.z;
      return std::sqrt(dx * dx + dy * dy + dz * dz);
    };

    int locked_idx = -1;
    int best_idx = -1;
    float best_d = 1e30f;
    for (int i = 0; i < WorldState::kMaxEnemies; ++i) {
      const auto& s = g_world.enemy_slots[i];
      if (!s.valid || (g_world.obs_tick - s.tick) > 45) continue;
      if (s.body == g_world.locked_enemy_body) locked_idx = i;
      float d = dist3_to_player(s);
      if (d < best_d) {
        best_d = d;
        best_idx = i;
      }
    }

    int chosen_idx = locked_idx;
    if (chosen_idx < 0) {
      chosen_idx = best_idx;
      if (chosen_idx >= 0) {
        g_world.locked_enemy_body = g_world.enemy_slots[chosen_idx].body;
        g_world.lock_since_tick = g_world.obs_tick;
      }
    } else if (best_idx >= 0 && best_idx != chosen_idx) {
      float cur_d = dist3_to_player(g_world.enemy_slots[chosen_idx]);
      // Only break lock if another enemy is MUCH closer (<55% dist & <180m) AND lock held >= 1.5s
      if (best_d < cur_d * 0.55f && best_d < 180.0f && (g_world.obs_tick - g_world.lock_since_tick) > 90) {
        chosen_idx = best_idx;
        g_world.locked_enemy_body = g_world.enemy_slots[chosen_idx].body;
        g_world.lock_since_tick = g_world.obs_tick;
      }
    }
    if (chosen_idx >= 0) {
      g_world.enemy = g_world.enemy_slots[chosen_idx];
      // In Story Missions, also update locked enemy AP for HUD/Transformer observation!
      u32 chosen_a = g_world.enemy_slot_actors[chosen_idx];
      if (!g_world.duel.ap_valid && chosen_a && rt::vm::committed(chosen_a, 0x2e0)) {
        float eap = rf(chosen_a + kActorApCurrent), eapm = rf(chosen_a + kActorApMax);
        if (std::isfinite(eap) && std::isfinite(eapm) && eapm > 10.0f) {
          g_world.duel.enemy_ap = eap;
          g_world.duel.enemy_ap_max = eapm;
        }
      }
    }
  }
}

void observe_duel_component(u32 comp) {
  if (!comp || !rt::vm::committed(comp, 0x20)) return;
  u32 p_actor = ppu::r32(comp + kDuelPlayerActor);
  u32 e_actor = ppu::r32(comp + kDuelEnemyActor);
  if (!p_actor || !e_actor || p_actor == e_actor) return;
  if (!rt::vm::committed(p_actor, 0x300) || !rt::vm::committed(e_actor, 0x2e0)) return;

  float p_ap = rf(p_actor + kActorApCurrent);
  float p_ap_max = rf(p_actor + kActorApMax);
  float e_ap = rf(e_actor + kActorApCurrent);
  float e_ap_max = rf(e_actor + kActorApMax);
  bool ap_ok = std::isfinite(p_ap) && std::isfinite(p_ap_max) && p_ap_max > 0.0f && p_ap >= 0.0f && p_ap <= p_ap_max * 1.05f &&
               std::isfinite(e_ap) && std::isfinite(e_ap_max) && e_ap_max > 0.0f && e_ap >= 0.0f && e_ap <= e_ap_max * 1.05f;
  if (!ap_ok) return;

  float elapsed = rf(comp + kDuelElapsed);
  if (!std::isfinite(elapsed) || elapsed < 0.0f || elapsed > 36000.0f) elapsed = 0.0f;
  u32 finished = ppu::r32(comp + kDuelFinished);

  float p_en = 0.0f, p_en_max = 0.0f;
  u32 p_en_flags = 0;
  bool en_ok = false;
  auto try_read_en_obj = [&](u32 en_obj) -> bool {
    if (!en_obj || !rt::vm::committed(en_obj, 0x10)) return false;
    float ce = rf(en_obj + kEnergyCurrent);
    float me = rf(en_obj + kEnergyMax);
    if (std::isfinite(ce) && std::isfinite(me) && me > 10.0f && me < 1e7f && ce >= 0.0f && ce <= me * 1.15f) {
      p_en = ce;
      p_en_max = me;
      p_en_flags = ppu::r32(en_obj + kEnergyFlags);
      return true;
    }
    return false;
  };

  u32 tracked_en = g_player_en_obj.load(std::memory_order_relaxed);
  en_ok = try_read_en_obj(tracked_en);

  bool log_new_duel = false;
  bool log_match_end = false;
  {
    std::lock_guard lk(g_world.mu);
    bool was_finished = (g_world.duel.component == comp) && (g_world.duel.finished != 0);
    if (g_world.duel.component != comp || g_world.duel.player_actor != p_actor || g_world.duel.enemy_actor != e_actor) {
      log_new_duel = true;
      g_player_en_obj.store(0, std::memory_order_relaxed);
      en_ok = false;
      p_en = p_en_max = 0.0f;
    }
    if (!was_finished && finished != 0) {
      log_match_end = true;
    }
    g_world.duel.component = comp;
    g_world.duel.player_actor = p_actor;
    g_world.duel.enemy_actor = e_actor;
    g_world.duel.elapsed_sec = elapsed;
    g_world.duel.finished = finished;
    g_world.duel.player_ap = p_ap;
    g_world.duel.player_ap_max = p_ap_max;
    g_world.duel.enemy_ap = e_ap;
    g_world.duel.enemy_ap_max = e_ap_max;
    g_world.duel.player_en = p_en;
    g_world.duel.player_en_max = p_en_max;
    g_world.duel.player_en_flags = p_en_flags;
    g_world.duel.ap_valid = true;
    g_world.duel.en_valid = en_ok;
    g_world.duel.tick = g_world.obs_tick;
  }

  if (log_new_duel) {
    LOG_I("player-ai", "DUEL-BIND comp=0x%08x pActor=0x%08x AP=%.0f/%.0f EN=%.0f/%.0f(%d) eActor=0x%08x AP=%.0f/%.0f",
          comp, p_actor, p_ap, p_ap_max, p_en, p_en_max, int(en_ok), e_actor, e_ap, e_ap_max);
  }
  if (log_match_end) {
    float p_ratio = p_ap_max > 0.0f ? (p_ap / p_ap_max) : 0.0f;
    float e_ratio = e_ap_max > 0.0f ? (e_ap / e_ap_max) : 0.0f;
    LOG_I("player-ai", "DUEL-END elapsed=%.2fs result=%s pAP=%.0f/%.0f(%.1f%%) eAP=%.0f/%.0f(%.1f%%) pEN=%.0f/%.0f",
          elapsed, (e_ap <= 0.0f && p_ap > 0.0f) ? "WIN" : (p_ap <= 0.0f && e_ap > 0.0f) ? "LOSE" : "DRAW",
          p_ap, p_ap_max, p_ratio * 100.0f, e_ap, e_ap_max, e_ratio * 100.0f, p_en, p_en_max);
  }
}

void observe_action_table(u32 table) {
  if (!table || !rt::vm::committed(table, kSlotCount)) return;
  u8 codes[kSlotCount];
  for (u32 i = 0; i < kSlotCount; ++i) {
    codes[i] = ppu::r8(table + i);
    if (codes[i] > 0x17 && codes[i] < 0xfe) return;
  }
  std::lock_guard lk(g_world.mu);
  bool changed = (g_world.code_left_blade != codes[kSlotLeftWeapon] ||
                  g_world.code_right_blade != codes[kSlotRightWeapon] ||
                  g_world.code_boost != codes[kSlotBoost] ||
                  g_world.code_qb != codes[kSlotQuickBoost] ||
                  g_world.code_ob != codes[kSlotOveredBoost]);
  if (codes[kSlotLeftWeapon] <= 0x11) g_world.code_left_blade = codes[kSlotLeftWeapon];
  if (codes[kSlotRightWeapon] <= 0x11) g_world.code_right_blade = codes[kSlotRightWeapon];
  if (codes[kSlotBoost] <= 0x11) g_world.code_boost = codes[kSlotBoost];
  if (codes[kSlotQuickBoost] <= 0x11) g_world.code_qb = codes[kSlotQuickBoost];
  if (codes[kSlotOveredBoost] <= 0x11) g_world.code_ob = codes[kSlotOveredBoost];
  if (!g_world.codes_logged || changed) {
    g_world.codes_logged = true;
    LOG_I("player-ai", "auto-detected live controls: LBlade=0x%02x RBlade=0x%02x Boost=0x%02x QB=0x%02x OB=0x%02x",
          g_world.code_left_blade, g_world.code_right_blade, g_world.code_boost, g_world.code_qb, g_world.code_ob);
  }
}

// ---- Behavior Tree ("Turbo Shinkai" / 爆改真改刀机) ----
enum class BTStatus { Failure, Running, Success };

struct Blackboard {
  AcSample player;
  AcSample enemy;
  DuelTelemetry duel;
  float player_pitch = 0.0f;
  bool pitch_valid = false;
  float m_urgency = 0.0f;
  float m_count_norm = 0.0f;
  float m_rel_r = 0.0f;
  float m_rel_f = 0.0f;
  float m_rel_u = 0.0f;
  float p_pa_ratio = 0.0f;
  float p_grounded = 0.0f;
  float p_ob_active = 0.0f;
  float p_lock_state = 0.0f;
  u32 aux_valid = 0;
  u8 code_left_blade = 0x0a;
  u8 code_right_blade = 0x0b;
  u8 code_boost = 0x0d;
  u8 code_qb = 0x0f;
  u8 code_ob = 0x09;

  // Derived tactical geometry
  float dx = 0, dy = 0, dz = 0;
  float horiz_dist = 0;
  float dist3d = 0;
  float yaw_err = 0;    // + means enemy is to our RIGHT
  float pitch_err = 0;  // + means enemy is ABOVE us

  // Persistent combat state (60 Hz)
  u64 frame = 0;
  float virtual_en = 1.0f;
  bool en_recovering = false;

  int qb_timer = 0;
  int qb_cooldown = 0;
  float qb_dir_x = 0.0f;
  float qb_dir_y = 0.0f;

  int strafe_sign = 1;
  int strafe_switch_timer = 38;

  int slash_hand = 0;        // alternating 0=right, 1=left
  int slash_hold_timer = 0;
  int slash_active_hand = 0; // 0=right, 1=left, 2=twin
  int slash_recovery = 0;
  int slash_cooldown = 0;

  // Overed Boost (OB) assault state machine
  bool ob_active = false;
  int ob_tap_timer = 0;      // frames to hold OB button (toggle pulse)
  int ob_active_timer = 0;   // frames spent in OB
  int ob_cooldown = 0;

  int qt_timer = 0;
  int qt_dir = 1;
  int qt_cooldown = 0;
  bool qb_is_qt = false;  // true = Quick Turn (Left Stick strictly neutral 0,0!)

  XINPUT_GAMEPAD pad{};
  // Logical action snapshot for RL teacher export
  float act_lx = 0.0f, act_ly = 0.0f, act_rx = 0.0f, act_ry = 0.0f;
  u8 act_l_blade = 0, act_r_blade = 0, act_boost = 0, act_ob = 0, act_qb_cls = 0;

  void reset_combat_timers() {
    virtual_en = 1.0f;
    en_recovering = false;
    qb_timer = 0;
    qb_cooldown = 0;
    qb_is_qt = false;
    slash_hold_timer = 0;
    slash_recovery = 0;
    slash_cooldown = 0;
    ob_active = false;
    ob_tap_timer = 0;
    ob_active_timer = 0;
    ob_cooldown = 0;
    qt_timer = 0;
    qt_cooldown = 0;
    strafe_switch_timer = 32;
  }

  void set_move(float right_x, float forward_y) {
    // XInput: sThumbLX +right, sThumbLY +up (forward). sys_io.cpp inverts Y for PS3.
    act_lx = std::clamp(right_x, -1.0f, 1.0f);
    act_ly = std::clamp(forward_y, -1.0f, 1.0f);
    pad.sThumbLX = stick_short(act_lx);
    pad.sThumbLY = stick_short(act_ly);
  }

  void set_look(float turn_right, float look_up) {
    act_rx = std::clamp(turn_right, -1.0f, 1.0f);
    act_ry = std::clamp(look_up, -1.0f, 1.0f);
    pad.sThumbRX = stick_short(act_rx);
    pad.sThumbRY = stick_short(act_ry);
  }

  void trigger_qb(float right_x, float forward_y, int min_cooldown = 14) {
    if (qb_timer > 0 || qb_cooldown > 0) return;
    if (virtual_en < 0.14f) return;
    float len = std::hypot(right_x, forward_y);
    if (len > 0.01f) {
      qb_dir_x = right_x / len;
      qb_dir_y = forward_y / len;
    } else {
      qb_dir_x = float(strafe_sign);
      qb_dir_y = 0.6f;
    }
    qb_is_qt = false;
    qb_timer = 6;  // 2 frames half-press (2nd-stage prime) + 4 frames full-press
    qb_cooldown = min_cooldown;
    virtual_en = std::max(0.0f, virtual_en - 0.15f);
  }

  void trigger_qt(int dir) {
    // True ACFA Quick Turn (QT): Left Stick MUST be neutral (0, 0) + Right Stick full ±1 + QB pulse!
    qb_is_qt = true;
    qb_dir_x = 0.0f;
    qb_dir_y = 0.0f;
    qt_dir = (dir >= 0) ? 1 : -1;
    qb_timer = 6;
    qb_cooldown = 12;
    qt_cooldown = 16;
    virtual_en = std::max(0.0f, virtual_en - 0.12f);
  }
};

BTStatus node_update_sensors_and_aim(Blackboard& bb) {
  ++bb.frame;
  std::memset(&bb.pad, 0, sizeof(bb.pad));

  float raw_dx = bb.enemy.x - bb.player.x;
  float raw_dy = bb.enemy.y - bb.player.y;
  float raw_dz = bb.enemy.z - bb.player.z;
  float raw_dist = std::sqrt(raw_dx * raw_dx + raw_dy * raw_dy + raw_dz * raw_dz);

  // Target velocity lead only at mid/long range; at close blade range (<120m) aim directly at hitbox!
  float lead_t = std::clamp((raw_dist - 110.0f) / 480.0f, 0.0f, 0.20f);
  bb.dx = raw_dx + bb.enemy.vx * lead_t;
  bb.dy = raw_dy + bb.enemy.vy * lead_t;
  bb.dz = raw_dz + bb.enemy.vz * lead_t;
  bb.horiz_dist = std::hypot(bb.dx, bb.dz);
  bb.dist3d = std::sqrt(bb.dx * bb.dx + bb.dy * bb.dy + bb.dz * bb.dz);

  // Heading convention: Front is local -Z (-row2), atan2(front.x, front.z).
  // Verified from aretha-aim-telemetry.h ("Front is local -Z") + input_hooks.cpp (heading grows on right turn).
  float desired_yaw = std::atan2(bb.dx, bb.dz);
  bb.yaw_err = wrap_angle(desired_yaw - bb.player.heading);

  float desired_pitch = std::atan2(bb.dy, std::max(bb.horiz_dist, 1.0f));
  bb.pitch_err = bb.pitch_valid ? (desired_pitch - bb.player_pitch) : desired_pitch;

  // PD camera tracking (right stick) with yaw_rate damping.
  float turn_cmd = std::clamp(bb.yaw_err * 2.8f - bb.player.yaw_rate * 4.0f, -1.0f, 1.0f);
  if (std::fabs(bb.yaw_err) < 1.5f * kDegToRad) turn_cmd *= 0.25f;

  float pitch_cmd = std::clamp(bb.pitch_err * 1.8f, -0.85f, 0.85f);
  if (std::fabs(bb.pitch_err) < 3.0f * kDegToRad) pitch_cmd = 0.0f;
  bb.set_look(turn_cmd, pitch_cmd);

  if (bb.qb_cooldown > 0) --bb.qb_cooldown;
  if (bb.qt_cooldown > 0) --bb.qt_cooldown;
  if (bb.slash_cooldown > 0) --bb.slash_cooldown;
  if (bb.slash_recovery > 0) --bb.slash_recovery;
  if (bb.ob_cooldown > 0) --bb.ob_cooldown;
  if (bb.ob_tap_timer > 0) {
    --bb.ob_tap_timer;
    press_code(bb.pad, bb.code_ob);
  }
  if (bb.strafe_switch_timer > 0) {
    --bb.strafe_switch_timer;
  } else {
    bb.strafe_sign = -bb.strafe_sign;
    bb.strafe_switch_timer = 22 + int((bb.frame * 37u + u64(bb.dist3d)) % 25u);
  }

  // Blader generator virtual EN recharge (~0.45/s when not in OB).
  if (!bb.ob_active) {
    bb.virtual_en = std::min(1.0f, bb.virtual_en + 0.0075f);
  }
  return BTStatus::Success;
}

// Branch 1: True ACFA Quick Turn (QT) — Left Stick neutral (0,0) + Right Stick full ±1 + QB pulse!
BTStatus node_quick_turn(Blackboard& bb) {
  if (bb.qt_timer <= 0) {
    if (std::fabs(bb.yaw_err) < 55.0f * kDegToRad || bb.qt_cooldown > 0 || bb.virtual_en < 0.14f) {
      return BTStatus::Failure;
    }
    if (bb.ob_active) {
      bb.ob_active = false;
      bb.ob_tap_timer = 4;
      bb.ob_cooldown = 45;
    }
    // Cancel any pending directional QB so Left Stick is 100% neutral for QT!
    bb.qt_timer = 8;
    bb.trigger_qt((bb.yaw_err >= 0.0f) ? 1 : -1);
  }
  --bb.qt_timer;
  // Early exit if QT already whipped us onto the target.
  if (std::fabs(bb.yaw_err) < 20.0f * kDegToRad && bb.qb_timer <= 0) {
    bb.qt_timer = 0;
    return BTStatus::Failure;
  }
  bb.set_move(0.0f, 0.0f);                // MUST be centered so game triggers QT, NOT side-QB!
  bb.set_look(float(bb.qt_dir), 0.0f);    // Full Right Stick in target turn direction.
  return BTStatus::Running;
}

// Branch 2: Active OB Charge & OB-Slash (OB 突袭砍人!).
BTStatus node_ob_assault(Blackboard& bb) {
  if (bb.ob_active) {
    ++bb.ob_active_timer;
    bb.virtual_en = std::max(0.0f, bb.virtual_en - 0.0065f);

    // Match enemy altitude while rocketing in.
    if (bb.dy > 10.0f) press_code(bb.pad, bb.code_boost);

    // Rocket straight in with slight juke weave.
    bb.set_move(float(bb.strafe_sign) * 0.25f, 1.0f);

    // OB 砍人! Once within 260m and roughly lined up (<38 deg), slash directly out of OB!
    if (bb.dist3d < 260.0f && std::fabs(bb.yaw_err) < 38.0f * kDegToRad) {
      bb.ob_active = false;
      bb.ob_active_timer = 0;
      bb.ob_cooldown = 55;
      bool twin = (bb.dist3d < 175.0f && std::fabs(bb.yaw_err) < 24.0f * kDegToRad);
      bb.slash_active_hand = twin ? 2 : bb.slash_hand;
      bb.slash_hand = 1 - bb.slash_hand;
      bb.slash_hold_timer = 8;
      bb.slash_cooldown = 15;
      LOG_I("player-ai", "OB-SLASH! hand=%d dist=%.1f yaw=%.1fdeg", bb.slash_active_hand, bb.dist3d, bb.yaw_err / kDegToRad);
      if (bb.slash_active_hand == 0 || bb.slash_active_hand == 2) press_code(bb.pad, bb.code_right_blade);
      if (bb.slash_active_hand == 1 || bb.slash_active_hand == 2) press_code(bb.pad, bb.code_left_blade);
      return BTStatus::Running;
    }

    // Cancel OB cleanly if overshot, off-angle, timed out, or low EN.
    if (bb.ob_active_timer > 95 || std::fabs(bb.yaw_err) > 52.0f * kDegToRad || bb.virtual_en < 0.22f) {
      bb.ob_active = false;
      bb.ob_active_timer = 0;
      bb.ob_tap_timer = 4;
      bb.ob_cooldown = 55;
    }
    return BTStatus::Running;
  }

  // Trigger OB Charge when enemy is mid-far (>= 330m), aligned, and we have EN!
  if (bb.dist3d >= 330.0f && std::fabs(bb.yaw_err) < 22.0f * kDegToRad &&
      bb.ob_cooldown <= 0 && bb.virtual_en >= 0.45f && bb.slash_hold_timer <= 0) {
    bb.ob_active = true;
    bb.ob_active_timer = 0;
    bb.ob_tap_timer = 4;
    press_code(bb.pad, bb.code_ob);
    bb.set_move(0.0f, 1.0f);
    return BTStatus::Running;
  }

  return BTStatus::Failure;
}

// Branch 3: Active Blade Swing & Tight Forward/Side Cancel-QB.
BTStatus node_blade_followup(Blackboard& bb) {
  if (bb.slash_hold_timer > 0) {
    --bb.slash_hold_timer;
    // Full forward lunge into the blade homing vector.
    bb.set_move(float(bb.strafe_sign) * 0.15f, 1.0f);
    if (bb.dy > 8.0f && bb.virtual_en > 0.15f) {
      press_code(bb.pad, bb.code_boost);
      bb.virtual_en = std::max(0.0f, bb.virtual_en - 0.002f);
    }
    if (bb.slash_active_hand == 0 || bb.slash_active_hand == 2) press_code(bb.pad, bb.code_right_blade);
    if (bb.slash_active_hand == 1 || bb.slash_active_hand == 2) press_code(bb.pad, bb.code_left_blade);
    if (bb.slash_hold_timer == 0) {
      bb.strafe_sign = -bb.strafe_sign;
      if (bb.dist3d > 140.0f) {
        // Still chasing (刀推追人): short forward-diagonal QB cancel right into next blade!
        bb.slash_recovery = 8;
        bb.trigger_qb(float(bb.strafe_sign) * 0.45f, 0.92f, 10);
      } else {
        // Close hit: crisp lateral cancel-QB to dodge counter-shot, stay in kill-zone!
        bb.slash_recovery = 11;
        bb.trigger_qb(float(bb.strafe_sign) * 0.88f, -0.25f, 10);
      }
    }
    return BTStatus::Running;
  }

  if (bb.slash_recovery > 0) {
    float fwd = (bb.dist3d > 120.0f) ? 0.85f : (bb.dist3d < 55.0f ? -0.45f : 0.35f);
    bb.set_move(float(bb.strafe_sign) * 0.78f, fwd);
    if (bb.dy > 12.0f && bb.virtual_en > 0.20f) {
      press_code(bb.pad, bb.code_boost);
      bb.virtual_en = std::max(0.0f, bb.virtual_en - 0.0025f);
    }
    return BTStatus::Running;
  }

  return BTStatus::Failure;
}

BTStatus node_en_recovery(Blackboard& bb) {
  if (bb.virtual_en < 0.14f) bb.en_recovering = true;
  if (bb.en_recovering && bb.virtual_en >= 0.42f) bb.en_recovering = false;
  if (!bb.en_recovering) return BTStatus::Failure;

  float fwd = (bb.dist3d > 180.0f) ? 0.85f : 0.30f;
  bb.set_move(float(bb.strafe_sign) * 0.85f, fwd);
  return BTStatus::Running;
}

// Branch 4: Blade-Dash Pursuit & Kill-Zone Assault (刀推追人 + 贴脸双刀斩, dist < 325m!).
BTStatus node_kill_zone_blade(Blackboard& bb) {
  float cone_deg = (bb.dist3d < 160.0f) ? 52.0f : 36.0f;
  if (bb.dist3d >= 325.0f || std::fabs(bb.yaw_err) > cone_deg * kDegToRad) return BTStatus::Failure;

  // Match enemy altitude aggressively so blade homing locks vertically too.
  if (bb.dy > 6.0f && bb.virtual_en > 0.16f) {
    press_code(bb.pad, bb.code_boost);
    bb.virtual_en = std::max(0.0f, bb.virtual_en - 0.0025f);
  }

  // Trigger Blade Lunge (刀推追人 from <= 315m, Twin-Blade Cross-Slash when <= 155m & within 26 deg)!
  if (bb.dist3d < 315.0f && bb.slash_cooldown <= 0) {
    bool twin = (bb.dist3d < 155.0f && std::fabs(bb.yaw_err) < 26.0f * kDegToRad);
    bb.slash_active_hand = twin ? 2 : bb.slash_hand;
    bb.slash_hand = 1 - bb.slash_hand;
    bb.slash_hold_timer = twin ? 8 : 7;
    bb.slash_cooldown = twin ? 18 : 13;
    LOG_I("player-ai", "SLASH! hand=%d dist=%.1f yaw=%.1fdeg dy=%.1f", bb.slash_active_hand, bb.dist3d, bb.yaw_err / kDegToRad, bb.dy);

    bb.set_move(float(bb.strafe_sign) * 0.15f, 1.0f);
    if (bb.slash_active_hand == 0 || bb.slash_active_hand == 2) press_code(bb.pad, bb.code_right_blade);
    if (bb.slash_active_hand == 1 || bb.slash_active_hand == 2) press_code(bb.pad, bb.code_left_blade);
    return BTStatus::Running;
  }

  // Between blade swings: aggressive forward-diagonal QB lunge!
  bb.set_move(float(bb.strafe_sign) * 0.35f, 0.96f);
  if (bb.qb_cooldown <= 0 && bb.virtual_en > 0.22f) {
    bb.trigger_qb(float(bb.strafe_sign) * 0.35f, 0.96f, 12);
  }
  return BTStatus::Running;
}

BTStatus node_spiral_rush(Blackboard& bb) {
  if (bb.dist3d >= 520.0f) return BTStatus::Failure;

  if (std::fabs(bb.yaw_err) > 48.0f * kDegToRad) {
    float turn_side = (bb.yaw_err >= 0.0f) ? 1.0f : -1.0f;
    bb.set_move(turn_side * 0.85f, 0.35f);
    return BTStatus::Running;
  }

  // Forward-biased helical rush (actually overtakes back-pedaling NEXTs!).
  float lat = float(bb.strafe_sign) * 0.42f;
  float fwd = 0.94f;
  bb.set_move(lat, fwd);

  bool hop_phase = ((bb.frame / 36u) % 3u) == 0u;
  if ((bb.dy > 8.0f || (hop_phase && bb.dy > -15.0f)) && bb.virtual_en > 0.26f) {
    press_code(bb.pad, bb.code_boost);
    bb.virtual_en = std::max(0.0f, bb.virtual_en - 0.0025f);
  }

  if (bb.qb_cooldown <= 0 && bb.virtual_en > 0.26f) {
    bb.trigger_qb(lat, fwd, 13);
  }
  return BTStatus::Running;
}

BTStatus node_long_range_close(Blackboard& bb) {
  if (std::fabs(bb.yaw_err) > 42.0f * kDegToRad) {
    float turn_side = (bb.yaw_err >= 0.0f) ? 1.0f : -1.0f;
    bb.set_move(turn_side * 0.8f, 0.3f);
    return BTStatus::Running;
  }

  float lat = float(bb.strafe_sign) * 0.28f;
  float fwd = 0.98f;
  bb.set_move(lat, fwd);

  if (bb.dy > 14.0f && bb.virtual_en > 0.30f) {
    press_code(bb.pad, bb.code_boost);
    bb.virtual_en = std::max(0.0f, bb.virtual_en - 0.0025f);
  }

  if (bb.qb_cooldown <= 0 && bb.virtual_en > 0.30f) {
    bb.trigger_qb(lat, fwd, 13);
  }
  return BTStatus::Running;
}

void apply_qb_envelope(Blackboard& bb) {
  if (bb.qb_timer <= 0) return;
  --bb.qb_timer;
  if (bb.qb_is_qt) {
    // True Quick Turn (QT): Left Stick MUST remain neutral (0,0), Right Stick pinned full ±1!
    bb.set_move(0.0f, 0.0f);
    bb.set_look(float(bb.qt_dir), 0.0f);
  } else {
    bb.set_move(bb.qb_dir_x, bb.qb_dir_y);
  }
  // 2-frame half-press (138) primes ACFA 2nd-stage QB/QT, then 4-frame full-press (255).
  u8 pressure = (bb.qb_timer >= 4) ? 138 : 255;
  press_code(bb.pad, bb.code_qb, pressure);
}

int g_nn_ob_hold = 0;
int g_nn_ob_debounce = 0;

void reset_nn_filters() {
  g_nn_ob_hold = 0;
  g_nn_ob_debounce = 0;
}

void build_pad_from_logical(const Blackboard& bb, float lx, float ly, float rx, float ry,
                            u8 l_blade, u8 r_blade, u8 boost, u8 ob, u8 qb_cls, XINPUT_GAMEPAD& out_pad) {
  std::memset(&out_pad, 0, sizeof(out_pad));
  out_pad.sThumbLX = stick_short(lx);
  out_pad.sThumbLY = stick_short(ly);
  out_pad.sThumbRX = stick_short(rx);
  out_pad.sThumbRY = stick_short(ry);
  if (l_blade) press_code(out_pad, bb.code_left_blade);
  if (r_blade) press_code(out_pad, bb.code_right_blade);
  if (boost) press_code(out_pad, bb.code_boost);
  // OB is a toggle button: debounce to prevent 1->0->1 chatter from spamming OB on/off!
  if (g_nn_ob_debounce > 0) --g_nn_ob_debounce;
  if (ob && g_nn_ob_hold == 0 && g_nn_ob_debounce == 0) {
    g_nn_ob_hold = 4;
    g_nn_ob_debounce = 36;  // >= 0.6s between OB toggles
  }
  if (g_nn_ob_hold > 0) {
    --g_nn_ob_hold;
    press_code(out_pad, bb.code_ob);
  }
  if (qb_cls == 1) press_code(out_pad, bb.code_qb, 138);
  else if (qb_cls >= 2) press_code(out_pad, bb.code_qb, 255);
}

bool is_code_pressed(const XINPUT_GAMEPAD& g, u8 code) {
  switch (code) {
    case 0x08: return (g.wButtons & XINPUT_GAMEPAD_B) != 0;
    case 0x09: return (g.wButtons & XINPUT_GAMEPAD_Y) != 0;
    case 0x0a: return (g.wButtons & XINPUT_GAMEPAD_X) != 0;
    case 0x0b: return (g.wButtons & XINPUT_GAMEPAD_A) != 0;
    case 0x0c: return (g.wButtons & XINPUT_GAMEPAD_LEFT_SHOULDER) != 0;
    case 0x0d: return g.bLeftTrigger > 64;
    case 0x0e: return (g.wButtons & XINPUT_GAMEPAD_RIGHT_SHOULDER) != 0;
    case 0x0f: return g.bRightTrigger > 64;
    case 0x10: return (g.wButtons & XINPUT_GAMEPAD_LEFT_THUMB) != 0;
    case 0x11: return (g.wButtons & XINPUT_GAMEPAD_RIGHT_THUMB) != 0;
    default: return false;
  }
}

u8 qb_pressure_class(const XINPUT_GAMEPAD& g, u8 code) {
  if (code == 0x0d) return g.bLeftTrigger >= 200 ? 2 : (g.bLeftTrigger >= 80 ? 1 : 0);
  if (code == 0x0f) return g.bRightTrigger >= 200 ? 2 : (g.bRightTrigger >= 80 ? 1 : 0);
  return is_code_pressed(g, code) ? 2 : 0;
}

void tick_behavior_tree(Blackboard& bb) {
  bb.act_lx = bb.act_ly = bb.act_rx = bb.act_ry = 0.0f;
  bb.act_l_blade = bb.act_r_blade = bb.act_boost = bb.act_ob = bb.act_qb_cls = 0;
  if (node_update_sensors_and_aim(bb) != BTStatus::Success) return;
  if (node_quick_turn(bb) == BTStatus::Failure) {
    if (node_blade_followup(bb) == BTStatus::Failure) {
      if (node_ob_assault(bb) == BTStatus::Failure) {
        if (node_en_recovery(bb) == BTStatus::Failure) {
          if (node_kill_zone_blade(bb) == BTStatus::Failure) {
            if (node_spiral_rush(bb) == BTStatus::Failure) {
              node_long_range_close(bb);
            }
          }
        }
      }
    }
  }
  apply_qb_envelope(bb);
  bb.act_l_blade = is_code_pressed(bb.pad, bb.code_left_blade) ? 1 : 0;
  bb.act_r_blade = is_code_pressed(bb.pad, bb.code_right_blade) ? 1 : 0;
  bb.act_boost = is_code_pressed(bb.pad, bb.code_boost) ? 1 : 0;
  bb.act_ob = is_code_pressed(bb.pad, bb.code_ob) ? 1 : 0;
  bb.act_qb_cls = qb_pressure_class(bb.pad, bb.code_qb);

  if ((bb.frame % 30u) == 1u) {
    float p_en_pct = (bb.duel.en_valid && bb.duel.player_en_max > 0.0f)
                         ? (bb.duel.player_en * 100.0f / bb.duel.player_en_max)
                         : -1.0f;
    LOG_I("player-ai", "tick=%llu t=%.1fs dist=%.1f yaw=%.1fdeg ob=%d pAP=%.0f/%.0f eAP=%.0f/%.0f pEN=%.0f/%.0f(%.0f%%) rx=%d lx=%d ly=%d btn=0x%04x lt=%u rt=%u",
          (unsigned long long)bb.frame, bb.duel.elapsed_sec, bb.dist3d, bb.yaw_err / kDegToRad, int(bb.ob_active),
          bb.duel.player_ap, bb.duel.player_ap_max, bb.duel.enemy_ap, bb.duel.enemy_ap_max,
          bb.duel.player_en, bb.duel.player_en_max, p_en_pct,
          int(bb.pad.sThumbRX), int(bb.pad.sThumbLX), int(bb.pad.sThumbLY),
          unsigned(bb.pad.wButtons), unsigned(bb.pad.bLeftTrigger), unsigned(bb.pad.bRightTrigger));
  }
}

std::mutex g_pad_mu;
Blackboard g_bt;
bool g_prev_select = false;
bool g_prev_f9 = false;
bool g_was_in_gameplay = false;
int g_rumble_ticks = 0;
LARGE_INTEGER g_last_tick{};
u64 g_last_logic_frame = 0;
XINPUT_GAMEPAD g_cached_pad{};
bool g_have_cached_pad = false;
bool g_rl_auto_enabled = false;

}  // namespace

// ---- Link-Time Wrappers (--wrap) ----

extern "C" {

bool __real__ZN2rt4pads3getEiP13_XINPUT_STATE(int port, XINPUT_STATE* out);
bool __wrap__ZN2rt4pads3getEiP13_XINPUT_STATE(int port, XINPUT_STATE* out) {
  bool ok = __real__ZN2rt4pads3getEiP13_XINPUT_STATE(port, out);
  if (port != 0 || !out) return ok;

  std::lock_guard lk(g_pad_mu);
  const bool in_gameplay = (rt::game::input_context() == rt::game::InputContext::Gameplay) &&
                           !rt::sysdlg::active() &&
                           (rt::ui::pad_mode() == rt::ui::PadMode::Normal);

  const bool rl_mode = rl_train_enabled();
  if (rl_mode && !g_rl_auto_enabled) {
    g_rl_auto_enabled = true;
    g_ai_enabled.store(true, std::memory_order_relaxed);
    LOG_I("player-ai", "=== RL TRAIN MODE ACTIVE (port=%d, present_div=%d) ===", rl_port(), rl_present_divisor());
  }

  // Rate-limit edge detection & BT tick to ~60Hz in normal play, or 1:1 per logic frame in RL train mode!
  LARGE_INTEGER now, freq;
  QueryPerformanceCounter(&now);
  QueryPerformanceFrequency(&freq);
  double dt_ms = g_last_tick.QuadPart
                     ? double(now.QuadPart - g_last_tick.QuadPart) * 1000.0 / double(freq.QuadPart)
                     : 100.0;
  u64 cur_logic = g_logic_frame_counter.load(std::memory_order_relaxed);
  bool step_now = (rl_mode && in_gameplay) ? (cur_logic != g_last_logic_frame || dt_ms >= 14.0) : (dt_ms >= 14.0);
  if (step_now) g_last_logic_frame = cur_logic;

  if (!g_tf_init_attempted) {
    g_tf_init_attempted = true;
    if (g_tf.load(TransformerRuntime::default_weight_path())) {
      g_use_transformer = true;
    }
  }

  const bool phys_select = ok && ((out->Gamepad.wButtons & XINPUT_GAMEPAD_BACK) != 0);
  const bool phys_start = ok && ((out->Gamepad.wButtons & XINPUT_GAMEPAD_START) != 0);
  const bool f9_down = rt::input_has_focus() && rt::input_key_down(VK_F9);
  const bool f10_down = rt::input_has_focus() && rt::input_key_down(VK_F10);

  if (step_now) {
    g_last_tick = now;
    bool select_edge = in_gameplay && phys_select && !g_prev_select;
    bool f9_edge = f9_down && !g_prev_f9;
    bool f10_edge = f10_down && !g_prev_f10;
    g_prev_select = in_gameplay && phys_select;
    g_prev_f9 = f9_down;
    g_prev_f10 = f10_down;

    if (f10_edge) {
      if (!g_use_transformer) {
        if (g_tf.load(TransformerRuntime::default_weight_path())) {
          g_use_transformer = true;
          LOG_I("player-ai", "=== AI POLICY SWITCHED -> TRANSFORMER WEIGHTS (F10) ===");
        } else {
          LOG_W("player-ai", "F10 pressed but blader_transformer.bin not found; staying on BT");
        }
      } else {
        g_use_transformer = false;
        g_bt.reset_combat_timers();
        LOG_I("player-ai", "=== AI POLICY SWITCHED -> TURBO SHINKAI BT (F10) ===");
      }
    }

    if (select_edge || f9_edge) {
      bool next = !g_ai_enabled.load(std::memory_order_relaxed);
      g_ai_enabled.store(next, std::memory_order_relaxed);
      if (next) {
        g_bt.reset_combat_timers();
        g_tf.reset_context();
        reset_nn_filters();
        g_rumble_ticks = 10;
        if (!rt::input_isolated()) rt::pads::vibrate(0, 36000, 28000);
        LOG_I("player-ai", "=== BLADER AI ENABLED (%s) ===",
              (g_use_transformer && g_tf.loaded) ? "Causal Transformer Weights" : "Turbo Shinkai BT");
      } else {
        g_rumble_ticks = 5;
        g_have_cached_pad = false;
        if (!rt::input_isolated()) rt::pads::vibrate(0, 14000, 18000);
        LOG_I("player-ai", "=== BLADER AI DISABLED (Manual Control) ===");
      }
    } else if (g_rumble_ticks > 0) {
      if (--g_rumble_ticks == 0 && !rt::input_isolated()) rt::pads::vibrate(0, 0, 0);
    }
  }

  // Always strip SELECT during gameplay so pressing the toggle button never leaks to the game.
  if (ok && in_gameplay) {
    out->Gamepad.wButtons &= WORD(~XINPUT_GAMEPAD_BACK);
  }

  if (!in_gameplay) {
    if (g_was_in_gameplay) {
      g_bt.reset_combat_timers();
      g_tf.reset_context();
      g_have_cached_pad = false;
      g_player_en_obj.store(0, std::memory_order_relaxed);
      g_player_pa_obj.store(0, std::memory_order_relaxed);
      {
        std::lock_guard wlk(g_world.mu);
        g_world.known_actor_count = 0;
        g_world.tracked_player_actor = 0;
        g_world.player_mask_valid = false;
        g_world.player_fcs_mask_valid = false;
        g_world.logged_ally_count = 0;
        g_world.locked_enemy_body = 0;
        g_world.enemy.valid = false;
        for (int i = 0; i < WorldState::kMaxEnemies; ++i) {
          g_world.enemy_slots[i].valid = false;
          g_world.enemy_slot_actors[i] = 0;
        }
        g_world.duel = DuelTelemetry{};
        g_world.missile_frame = 0;
        g_world.missile_count = 0;
        g_world.nearest_missile_dist = 1e9f;
        g_world.best_m_urgency = 0.0f;
        g_world.last_missile_logic_frame = 0;
        g_world.m_urgency = 0.0f;
        g_world.m_count_norm = 0.0f;
        g_world.m_rel_r = 0.0f;
        g_world.m_rel_f = 0.0f;
        g_world.m_rel_u = 0.0f;
        std::memset(g_world.missile_slots, 0, sizeof(g_world.missile_slots));
        g_world.p_pa_ratio = 0.0f; g_world.pa_valid = false;
        g_world.p_grounded = 0.0f; g_world.ground_valid = false;
        g_world.p_ob_active = 0.0f; g_world.ob_valid = false;
        g_world.p_lock_state = 0.0f; g_world.lock_valid = false;
      }
    }
    g_was_in_gameplay = false;
    // In RL train mode with a connected bridge, let Python drive menu navigation / opponent rotation!
    if (rl_mode && rl_port() > 0 && step_now) {
      RlObsPacket obs{};
      obs.magic = 0x4146524Cu;
      obs.version = 3;
      obs.obs_dim = TransformerRuntime::kObsDim;
      obs.step_id = ++g_rl_step_id;
      obs.flags = 0;  // in_gameplay = 0
      RlActPacket act{};
      if (g_rl_client.exchange(rl_port(), obs, act) && act.mode == 2) {
        std::memset(&g_cached_pad, 0, sizeof(g_cached_pad));
        g_cached_pad.wButtons = act.raw_buttons;
        g_have_cached_pad = true;
      } else {
        g_have_cached_pad = false;
      }
    }
    if (rl_mode && g_have_cached_pad) {
      out->Gamepad = g_cached_pad;
      return true;
    }
    return ok;
  }
  g_was_in_gameplay = true;

  if (!g_ai_enabled.load(std::memory_order_relaxed)) return ok;

  // AI is active in gameplay: block ALL other physical controller inputs (only SELECT/F9 toggles off).
  if (step_now || !g_have_cached_pad) {
    u64 cur_tick = 0;
    {
      std::lock_guard wlk(g_world.mu);
      cur_tick = g_world.obs_tick;
      g_bt.player = g_world.player;
      g_bt.enemy = g_world.enemy;
      g_bt.duel = g_world.duel;
      g_bt.player_pitch = g_world.player_pitch;
      g_bt.pitch_valid = g_world.pitch_valid;
      u64 cur_lf = g_logic_frame_counter.load(std::memory_order_relaxed);
      if (g_world.last_missile_logic_frame > 0 && cur_lf >= g_world.last_missile_logic_frame &&
          (cur_lf - g_world.last_missile_logic_frame) <= 3u) {
        g_bt.m_urgency = g_world.m_urgency;
        g_bt.m_count_norm = g_world.m_count_norm;
        g_bt.m_rel_r = g_world.m_rel_r;
        g_bt.m_rel_f = g_world.m_rel_f;
        g_bt.m_rel_u = g_world.m_rel_u;
      } else {
        g_bt.m_urgency = 0.0f;
        g_bt.m_count_norm = 0.0f;
        g_bt.m_rel_r = 0.0f;
        g_bt.m_rel_f = 0.0f;
        g_bt.m_rel_u = 0.0f;
      }
      // Read live PA, Grounded, OB directly from verified guest structs
      u32 pa_obj = g_player_pa_obj.load(std::memory_order_relaxed);
      if (pa_obj && rt::vm::committed(pa_obj + 0x2f4u, 0x70u)) {
        float pa_max = rf(pa_obj + 0x35cu);
        float pa_ovr = rf(pa_obj + 0x2f8u);
        float pa_cur = (std::isfinite(pa_ovr) && pa_ovr >= 0.0f) ? pa_ovr : rf(pa_obj + 0x2f4u);
        if (std::isfinite(pa_max) && pa_max > 10.0f && pa_max < 1e7f && std::isfinite(pa_cur) && pa_cur >= 0.0f && pa_cur <= pa_max * 1.15f) {
          g_world.p_pa_ratio = std::clamp(pa_cur / pa_max, 0.0f, 1.0f);
          g_world.pa_valid = true;
        }
      }
      if (g_world.player.valid && g_world.player.body && rt::vm::committed(g_world.player.body, 0x54u)) {
        u32 bvt = ppu::r32(g_world.player.body);
        if (bvt == 0x0122640cu) {
          g_world.p_grounded = (ppu::r32(g_world.player.body + 0x4cu) != 0u) ? 1.0f : 0.0f;
          g_world.ground_valid = true;
        } else if (bvt == 0x01226d88u) {
          u32 sub = ppu::r32(g_world.player.body + 4u);
          if (sub && rt::vm::committed(sub + 0x140u, 4u)) {
            g_world.p_grounded = (ppu::r32(sub + 0x140u) != 0u) ? 1.0f : 0.0f;
            g_world.ground_valid = true;
          }
        } else if (!g_world.ground_vt_logged) {
          g_world.ground_vt_logged = true;
          LOG_I("player-ai", "GROUND-VT body=0x%08x vt=0x%08x (unrecognized, keeping grounded=0)", g_world.player.body, bvt);
        }
      }
      u32 mv = g_ai_player_mover.load(std::memory_order_relaxed);
      if (mv && rt::vm::committed(mv + 0xccu, 4u)) {
        g_world.p_ob_active = (ppu::r32(mv + 0xccu) != 0u) ? 1.0f : 0.0f;
        g_world.ob_valid = true;
      }
      g_bt.p_pa_ratio = g_world.pa_valid ? g_world.p_pa_ratio : 0.0f;
      g_bt.p_grounded = g_world.ground_valid ? g_world.p_grounded : 0.0f;
      g_bt.p_ob_active = g_world.ob_valid ? g_world.p_ob_active : 0.0f;
      g_bt.p_lock_state = g_world.lock_valid ? g_world.p_lock_state : 0.0f;
      g_bt.aux_valid = (g_world.pa_valid ? 1u : 0u) | (g_world.ground_valid ? 2u : 0u) |
                       (g_world.ob_valid ? 4u : 0u) | (g_world.lock_valid ? 8u : 0u);
      g_bt.code_left_blade = g_world.code_left_blade;
      g_bt.code_right_blade = g_world.code_right_blade;
      g_bt.code_boost = g_world.code_boost;
      g_bt.code_qb = g_world.code_qb;
      g_bt.code_ob = g_world.code_ob;
    }

    bool bodies_ok = g_bt.player.valid && g_bt.enemy.valid &&
                     (cur_tick - g_bt.player.tick) <= 120 && (cur_tick - g_bt.enemy.tick) <= 120;
    const bool use_local_tf = (!rl_mode && bodies_ok && g_use_transformer && g_tf.loaded);
    if (use_local_tf) {
      ++g_bt.frame;
      float lx, ly, rx, ry;
      u8 lb, rb, bo, ob, qb;
      g_tf.infer_step(g_bt.player, g_bt.enemy, g_bt.player_pitch, g_bt.pitch_valid, g_bt.duel,
                      g_bt.m_urgency, g_bt.m_count_norm, g_bt.m_rel_r, g_bt.m_rel_f, g_bt.m_rel_u,
                      g_bt.p_pa_ratio, g_bt.p_grounded, g_bt.p_ob_active, g_bt.p_lock_state,
                      lx, ly, rx, ry, lb, rb, bo, ob, qb);
      build_pad_from_logical(g_bt, lx, ly, rx, ry, lb, rb, bo, ob, qb, g_cached_pad);
      if ((g_bt.frame % 30u) == 1u) {
        float dx = g_bt.enemy.x - g_bt.player.x, dy = g_bt.enemy.y - g_bt.player.y, dz = g_bt.enemy.z - g_bt.player.z;
        float dist = std::sqrt(dx * dx + dy * dy + dz * dz);
        float yaw_err = wrap_angle(std::atan2(dx, dz) - g_bt.player.heading);
        float en_pct = (g_bt.duel.en_valid && g_bt.duel.player_en_max > 0.0f)
                           ? (g_bt.duel.player_en * 100.0f / g_bt.duel.player_en_max) : -1.0f;
        LOG_I("player-ai", "[TF-AI] tick=%llu dist=%.1f yaw=%.1fdeg pAP=%.0f eAP=%.0f pEN=%.0f%% L=(%.2f,%.2f) R=(%.2f,%.2f) lb=%u rb=%u bo=%u ob=%u qb=%u",
              (unsigned long long)g_bt.frame, dist, yaw_err / kDegToRad,
              g_bt.duel.player_ap, g_bt.duel.enemy_ap, en_pct,
              lx, ly, rx, ry, unsigned(lb), unsigned(rb), unsigned(bo), unsigned(ob), unsigned(qb));
      }
    } else if (bodies_ok) {
      tick_behavior_tree(g_bt);
      g_cached_pad = g_bt.pad;
    } else {
      std::memset(&g_bt.pad, 0, sizeof(g_bt.pad));
      g_cached_pad = g_bt.pad;
    }
    if (rl_mode && rl_port() > 0) {
      RlObsPacket obs{};
      obs.magic = 0x4146524Cu;
      obs.version = 3;
      obs.obs_dim = TransformerRuntime::kObsDim;
      obs.aux_valid = g_bt.aux_valid;
      obs.step_id = ++g_rl_step_id;
      obs.flags = 1u | (g_bt.duel.ap_valid ? 2u : 0u) | (g_bt.duel.finished ? 4u : 0u) |
                  (g_bt.duel.en_valid ? 8u : 0u) | (bodies_ok ? 16u : 0u);
      obs.elapsed_sec = g_bt.duel.elapsed_sec;
      obs.player_ap = g_bt.duel.player_ap;
      obs.player_ap_max = g_bt.duel.player_ap_max;
      obs.enemy_ap = g_bt.duel.enemy_ap;
      obs.enemy_ap_max = g_bt.duel.enemy_ap_max;
      obs.player_en = g_bt.duel.player_en;
      obs.player_en_max = g_bt.duel.player_en_max;
      float rdx = g_bt.enemy.x - g_bt.player.x, rdy = g_bt.enemy.y - g_bt.player.y, rdz = g_bt.enemy.z - g_bt.player.z;
      obs.dist3d = std::sqrt(rdx * rdx + rdy * rdy + rdz * rdz);
      obs.horiz_spd = std::hypot(g_bt.player.vx, g_bt.player.vz);
      float rx_v = std::cos(g_bt.player.heading), rz_v = -std::sin(g_bt.player.heading);
      obs.lat_vel = g_bt.player.vx * rx_v + g_bt.player.vz * rz_v;
      obs.p_heading = g_bt.player.heading;
      obs.bt_lx = g_bt.act_lx; obs.bt_ly = g_bt.act_ly;
      obs.bt_rx = g_bt.act_rx; obs.bt_ry = g_bt.act_ry;
      obs.bt_l_blade = g_bt.act_l_blade; obs.bt_r_blade = g_bt.act_r_blade;
      obs.bt_boost = g_bt.act_boost; obs.bt_ob = g_bt.act_ob; obs.bt_qb_cls = g_bt.act_qb_cls;
      if (bodies_ok) {
        TransformerRuntime::extract_fair_obs(
            g_bt.player, g_bt.enemy, g_bt.player_pitch, g_bt.pitch_valid, g_bt.duel,
            g_bt.m_urgency, g_bt.m_count_norm, g_bt.m_rel_r, g_bt.m_rel_f, g_bt.m_rel_u,
            g_bt.p_pa_ratio, g_bt.p_grounded, g_bt.p_ob_active, g_bt.p_lock_state, obs.obs);
      }

      RlActPacket act{};
      if (g_rl_client.exchange(rl_port(), obs, act)) {
        if (act.mode == 1) {
          build_pad_from_logical(g_bt, act.lx, act.ly, act.rx, act.ry,
                                 act.l_blade, act.r_blade, act.boost, act.ob, act.qb_cls, g_cached_pad);
        } else if (act.mode == 2) {
          std::memset(&g_cached_pad, 0, sizeof(g_cached_pad));
          g_cached_pad.wButtons = act.raw_buttons;
        }
      }
    } else if (!bodies_ok) {
      g_have_cached_pad = false;
      std::memset(&out->Gamepad, 0, sizeof(out->Gamepad));
      return true;
    }
    g_have_cached_pad = true;
  }

  out->Gamepad = g_cached_pad;
  return true;
}

void __real__ZN3ppu19hook_input_turn_setERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&));
void __wrap__ZN3ppu19hook_input_turn_setERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&)) {
  u32 view = u32(ctx.r[3]);
  u32 vt = (view && rt::vm::committed(view, 4)) ? ppu::r32(view) : 0;
  u32 lr = u32(ctx.lr);
  if (lr == kPlayerTurnSetSite || vt == kPlayerViewVtable || vt == kTutorialViewVtable) {
    if (view && rt::vm::committed(view + 12, 4)) {
      g_ai_player_state.store(ppu::r32(view + 12), std::memory_order_relaxed);
    }
    u32 table = (lr == kPlayerTurnSetSite) ? u32(ctx.r[28]) : (lr == kOperatorTurnSiteB) ? u32(ctx.r[27]) : 0;
    if (table) observe_action_table(table);
  }
  __real__ZN3ppu19hook_input_turn_setERNS_7ContextEPFvS1_E(ctx, orig);
}

static void note_player_turn_from_ctx(ppu::Ctx& ctx) {
  u32 ctl = u32(ctx.r[3]);
  u32 input = u32(ctx.r[4]);
  u32 state = g_ai_player_state.load(std::memory_order_relaxed);
  if (!state || !input || !rt::vm::committed(input + 12, 4) || ppu::r32(input + 12) != state ||
      !rt::vm::committed(ctl + 4, 4))
    return;
  u32 a = ppu::r32(ctl + 4);
  if (!a || !rt::vm::committed(a + 156, 4)) return;
  u32 b = ppu::r32(a + 156);
  if (!b || !rt::vm::committed(b + 268, 4)) return;
  g_ai_player_mover.store(b, std::memory_order_relaxed);
  u32 obj = ppu::r32(b + 268);
  if (obj && g_ai_player_turn.exchange(obj, std::memory_order_relaxed) != obj) {
    LOG_I("player-ai", "tracked player turn object 0x%08x", obj);
  }
}

void __real__ZN3ppu18hook_ac_turn_inputERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&));
void __wrap__ZN3ppu18hook_ac_turn_inputERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&)) {
  note_player_turn_from_ctx(ctx);
  __real__ZN3ppu18hook_ac_turn_inputERNS_7ContextEPFvS1_E(ctx, orig);
}

void __real__ZN3ppu20hook_ac_turn_input_bERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&));
void __wrap__ZN3ppu20hook_ac_turn_input_bERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&)) {
  note_player_turn_from_ctx(ctx);
  __real__ZN3ppu20hook_ac_turn_input_bERNS_7ContextEPFvS1_E(ctx, orig);
}

void __real__ZN3ppu19hook_ac_turn_updateERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&));
void __wrap__ZN3ppu19hook_ac_turn_updateERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&)) {
  u32 obj = u32(ctx.r[3]);
  __real__ZN3ppu19hook_ac_turn_updateERNS_7ContextEPFvS1_E(ctx, orig);
  if (obj && rt::vm::committed(obj + 4, 4)) {
    u32 body = ppu::r32(obj + 4);
    if (body && rt::vm::committed(body + kBodyRow2, 56)) {
      // ACFA front vector is local -Z (-row2), verified in aretha-aim-telemetry.h.
      observe_ac_body(obj, body,
                      rf(body + kBodyPosition), rf(body + kBodyPosition + 4), rf(body + kBodyPosition + 8),
                      -rf(body + kBodyRow2), -rf(body + kBodyRow2 + 8), rf(body + kYawRate));
    }
  }
}

void __real__ZN3ppu16hook_look_updateERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&));
void __wrap__ZN3ppu16hook_look_updateERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&)) {
  u32 look = u32(ctx.r[3]);
  u32 input = u32(ctx.r[4]);
  u32 state = g_ai_player_state.load(std::memory_order_relaxed);
  bool is_player = state && input && rt::vm::committed(input + 12, 4) && (ppu::r32(input + 12) == state);
  __real__ZN3ppu16hook_look_updateERNS_7ContextEPFvS1_E(ctx, orig);
  if (is_player && look && rt::vm::committed(look + kPitchState, 4)) {
    float p = rf(look + kPitchState);
    if (std::isfinite(p)) {
      std::lock_guard lk(g_world.mu);
      g_world.player_pitch = p;
      g_world.pitch_valid = true;
    }
  }
}

void __real__Z10f_00b14a10RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00b14a10RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 comp = u32(ctx.r[3]);
  __real__Z10f_00b14a10RN3ppu7ContextE(ctx);
  observe_duel_component(comp);
}

void __real__Z10f_008a96b0RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_008a96b0RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 actor = u32(ctx.r[3]);
  __real__Z10f_008a96b0RN3ppu7ContextE(ctx);
  if (actor) register_known_actor(actor);
}

void __real__Z10f_00888fc8RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00888fc8RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 actor = u32(ctx.r[3]);
  __real__Z10f_00888fc8RN3ppu7ContextE(ctx);
  if (actor) register_known_actor(actor);
}

void __real__Z10f_0090c048RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_0090c048RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 fcs = u32(ctx.r[3]);
  u32 cand = u32(ctx.r[4]);
  if (cand) register_known_actor(cand);
  if (fcs >= 0x10000u && rt::vm::committed(fcs + kFcsOwnerActor, 4)) {
    u32 owner = ppu::r32(fcs + kFcsOwnerActor);
    if (owner) register_known_actor(owner);
  }
  __real__Z10f_0090c048RN3ppu7ContextE(ctx);
}

void __real__Z10f_008ddf30RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_008ddf30RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 en_obj = u32(ctx.r[3]);
  __real__Z10f_008ddf30RN3ppu7ContextE(ctx);
  if (!en_obj || g_player_en_obj.load(std::memory_order_relaxed) == en_obj) return;
  if (!rt::vm::committed(en_obj, 0x10)) return;
  float ce = rf(en_obj + kEnergyCurrent);
  float me = rf(en_obj + kEnergyMax);
  if (!std::isfinite(ce) || !std::isfinite(me) || me <= 10.0f || me > 1e7f || ce < 0.0f || ce > me * 1.15f) return;

  u32 p_actor = 0, e_actor = 0;
  u64 min_other_d = UINT64_MAX;
  {
    std::lock_guard lk(g_world.mu);
    if (g_world.duel.ap_valid) {
      p_actor = g_world.duel.player_actor;
      e_actor = g_world.duel.enemy_actor;
    } else if (g_world.tracked_player_actor) {
      p_actor = g_world.tracked_player_actor;
      for (int i = 0; i < g_world.known_actor_count; ++i) {
        u32 a = g_world.known_actors[i];
        if (!a || a == p_actor) continue;
        u64 d = (en_obj >= a) ? u64(en_obj - a) : u64(a - en_obj);
        if (d < min_other_d) min_other_d = d;
      }
    }
  }
  if (!p_actor) return;
  u64 dp = (en_obj >= p_actor) ? u64(en_obj - p_actor) : u64(p_actor - en_obj);
  u64 de = e_actor ? ((en_obj >= e_actor) ? u64(en_obj - e_actor) : u64(e_actor - en_obj)) : min_other_d;
  if (dp < de && (e_actor != 0 || dp < 0x200000u)) {
    u32 prev = g_player_en_obj.exchange(en_obj, std::memory_order_relaxed);
    if (prev != en_obj) {
      LOG_I("player-ai", "EN-BIND player en_obj=0x%08x EN=%.0f/%.0f (dp=0x%llx de=0x%llx)",
            en_obj, ce, me, (unsigned long long)dp, (unsigned long long)de);
    }
  }
}

void __real__Z10f_00893c50RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00893c50RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 pa_obj = u32(ctx.r[3]);
  __real__Z10f_00893c50RN3ppu7ContextE(ctx);
  if (!pa_obj || g_player_pa_obj.load(std::memory_order_relaxed) == pa_obj) return;
  if (!rt::vm::committed(pa_obj + 0x2f4u, 0x70u)) return;
  float pa_max = rf(pa_obj + 0x35cu);
  float pa_cur = rf(pa_obj + 0x2f4u);
  if (!std::isfinite(pa_max) || !std::isfinite(pa_cur) || pa_max <= 10.0f || pa_max > 1e7f ||
      pa_cur < 0.0f || pa_cur > pa_max * 1.15f) return;

  u32 p_actor = 0, e_actor = 0;
  {
    std::lock_guard lk(g_world.mu);
    p_actor = g_world.duel.ap_valid ? g_world.duel.player_actor : g_world.tracked_player_actor;
    e_actor = g_world.duel.ap_valid ? g_world.duel.enemy_actor : 0u;
  }
  if (!p_actor) return;
  u64 dp = (pa_obj >= p_actor) ? u64(pa_obj - p_actor) : u64(p_actor - pa_obj);
  u64 de = e_actor ? ((pa_obj >= e_actor) ? u64(pa_obj - e_actor) : u64(e_actor - pa_obj)) : UINT64_MAX;
  if (dp < de && (e_actor != 0u || dp < 0x200000u)) {
    if (g_player_pa_obj.exchange(pa_obj, std::memory_order_relaxed) != pa_obj) {
      LOG_I("player-ai", "PA-BIND player pa_obj=0x%08x PA=%.0f/%.0f (dp=0x%llx de=0x%llx)",
            pa_obj, pa_cur, pa_max, (unsigned long long)dp, (unsigned long long)de);
    }
  }
}

void __real__Z10f_007ec5c0RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_007ec5c0RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 out_dir = u32(ctx.r[3]);
  u32 missile_obj = u32(ctx.r[4]);
  u32 target_info = u32(ctx.r[5]);
  u32 mat = u32(ctx.r[6]);
  __real__Z10f_007ec5c0RN3ppu7ContextE(ctx);
  if (!target_info || !mat || !rt::vm::committed(target_info, 0x18u) || !rt::vm::committed(mat + 0x20u, 28u)) return;
  bool is_homing = (ppu::r32(target_info) == 0u);  // f_007ec5c0 branches to homing at 0x007ec668 when *(r5) == 0
  u32 tgt = is_homing ? ppu::r32(target_info + 0x14u) : 0u;
  float mx = rf(mat + 0x30u), my = rf(mat + 0x34u), mz = rf(mat + 0x38u);
  if (!finite3(mx, my, mz)) return;

  u64 cur_lf = g_logic_frame_counter.load(std::memory_order_relaxed);
  std::lock_guard lk(g_world.mu);
  if (!g_world.player.valid) return;
  bool is_arena = g_world.duel.ap_valid;
  u32 pa = is_arena ? g_world.duel.player_actor : g_world.tracked_player_actor;
  u32 ea = is_arena ? g_world.duel.enemy_actor : 0u;

  float dx = mx - g_world.player.x;
  float dy = my - g_world.player.y;
  float dz = mz - g_world.player.z;
  float d3 = std::sqrt(dx * dx + dy * dy + dz * dz);
  if (!std::isfinite(d3) || d3 < 0.1f || d3 > 1200.0f) return;

  // Per-missile closing speed tracking (keyed by missile_obj)
  float v_close = 400.0f;  // measured ACFA missile speed (~420 m/s) default on spawn frame
  bool had_prev = false;
  if (missile_obj) {
    int slot = -1, oldest = 0;
    u64 old_lf = UINT64_MAX;
    for (int i = 0; i < WorldState::kMaxTrackedMissiles; ++i) {
      if (g_world.missile_slots[i].obj == missile_obj) { slot = i; break; }
      if (g_world.missile_slots[i].obj == 0u || (cur_lf > g_world.missile_slots[i].last_lf + 15u)) {
        if (slot < 0) slot = i;
      } else if (g_world.missile_slots[i].last_lf < old_lf) {
        old_lf = g_world.missile_slots[i].last_lf;
        oldest = i;
      }
    }
    if (slot < 0) slot = oldest;
    auto& ms = g_world.missile_slots[slot];
    if (ms.obj == missile_obj && cur_lf > ms.last_lf && (cur_lf - ms.last_lf) <= 4u) {
      float dt = float(cur_lf - ms.last_lf) / 60.0f;
      v_close = (ms.prev_dist - d3) / dt;
      had_prev = true;
    }
    ms.obj = missile_obj;
    ms.prev_dist = d3;
    ms.last_lf = cur_lf;
  }

  bool threats_player = false;
  if (is_homing) {
    if (pa != 0u && tgt == pa) {
      threats_player = true;
    } else if (is_arena && tgt != 0u && (ea == 0u || tgt != ea) && out_dir && rt::vm::committed(out_dir, 12u)) {
      // Arena-only fallback (Story Missions require exact tgt == pa to avoid ally false positives!)
      float hx = rf(out_dir), hy = rf(out_dir + 4u), hz = rf(out_dir + 8u);
      if (finite3(hx, hy, hz) && ((-dx * hx - dy * hy - dz * hz) / d3) > 0.90f) threats_player = true;
    }
  } else {
    // Lost-lock straight-flying missile: check if its flight vector (-mat[0x20..0x28]) is aimed straight at player!
    if (d3 < 350.0f && (!had_prev || v_close > 80.0f)) {
      float fx = -rf(mat + 0x20u), fy = -rf(mat + 0x24u), fz = -rf(mat + 0x28u);
      if (finite3(fx, fy, fz)) {
        float fn = std::sqrt(fx * fx + fy * fy + fz * fz);
        if (fn > 1e-3f && ((-dx * fx - dy * fy - dz * fz) / (d3 * fn)) > 0.92f) threats_player = true;
      }
    }
  }
  if (!threats_player) return;
  // Ignore missiles already passed and receding rapidly
  if (had_prev && v_close < -20.0f) return;

  if (cur_lf != g_world.missile_frame) {
    g_world.missile_frame = cur_lf;
    g_world.missile_count = 0;
    g_world.nearest_missile_dist = 1e9f;
    g_world.best_m_urgency = 0.0f;
  }
  if (d3 < 400.0f) ++g_world.missile_count;
  if (d3 < g_world.nearest_missile_dist) g_world.nearest_missile_dist = d3;

  float eff_v = std::clamp(v_close, 60.0f, 1200.0f);
  float tti = d3 / eff_v;  // seconds to impact
  float urg = std::clamp(1.0f / (1.0f + tti / 0.6f), 0.0f, 1.0f);

  g_world.m_count_norm = std::clamp(std::tanh(float(g_world.missile_count) / 8.0f), 0.0f, 1.0f);
  if (urg >= g_world.best_m_urgency) {
    g_world.best_m_urgency = urg;
    g_world.m_urgency = urg;
    float fwd_x = std::sin(g_world.player.heading);
    float fwd_z = std::cos(g_world.player.heading);
    float right_x = std::cos(g_world.player.heading);
    float right_z = -std::sin(g_world.player.heading);
    float rel_r = dx * right_x + dz * right_z;
    float rel_f = dx * fwd_x + dz * fwd_z;
    g_world.m_rel_r = std::clamp(rel_r / d3, -1.0f, 1.0f);
    g_world.m_rel_f = std::clamp(rel_f / d3, -1.0f, 1.0f);
    g_world.m_rel_u = std::clamp(dy / d3, -1.0f, 1.0f);
    g_world.last_missile_logic_frame = cur_lf;
    ++g_world.missile_log_count;
    if (g_world.missile_log_count <= 5u || (g_world.missile_log_count % 300u) == 0u) {
      LOG_I("player-ai", "MISSILE-TTI #%u homing=%d cnt400=%d dist=%.1fm vClose=%.0f tti=%.2fs urg=%.2f dir=(%.2f,%.2f,%.2f)",
            g_world.missile_log_count, int(is_homing), g_world.missile_count,
            d3, eff_v, tti, urg, g_world.m_rel_r, g_world.m_rel_f, g_world.m_rel_u);
    }
  }
}

// ---- Root Fix for Recompiled PS3 Lua setjmp/longjmp (fixes 0xc0000005 guest read 0x15 in f_00d35188!) ----
// Root cause: ACFA's statically recompiled PS3 longjmp (f_00bb0f18 -> f_010f5e24) restores guest registers
// (ctx.r[1], ctx.r[13..31], ctx.lr) and executes x86-64 `retq` back into luaD_throw instead of unwinding
// the host x86-64 stack to setjmp (f_00bb06d8). Execution then continues past noreturn luaD_throw with a
// rewound guest SP, corrupting L and crashing in f_00eb86a0 / f_00d35188.
// Fix: Wrap ALL 4 Lua setjmp callers (f_00eb8588 luaD_rawrunprotected, f_00eb9050 luaD_pcall, f_00eb8b58
// lua_resume, f_00ec2228 lua_newstate) + f_00bb06d8 (setjmp) + f_00eb8628 (luaD_throw) + f_00bb0f18 (longjmp).
// On throw, C++ exception cleanly unwinds the host x86-64 stack back to the exact setjmp caller, restores
// guest ctx + L->errorJmp/errfunc, and replays into f_00bb06d8 returning 1 so ACFA's native Lua error cleanup runs.
struct LuaLongjmpException {
  u32 L;
  u32 lj;
  int errcode;
};

// One frame per active guest setjmp site. On a Lua error we unwind the host stack (C++ exception) back to
// the wrapper of the function that called setjmp, re-enter it from its entry, and when it reaches setjmp
// again we restore EXACTLY the guest state captured at the original setjmp (all regs + its stack frame +
// post-error lua_State) and return 1 -- i.e. a faithful longjmp, without relying on the broken guest one.
static constexpr u32 kLuaStateSnap = 0x64u;  // lua_State bytes [0, 0x64) (errorJmp @0x58, errfunc @0x5c, alloc @0x60)

struct LuaTryFrame {
  u32 L = 0;
  bool L_ok = false;
  u32 lj = 0;
  bool in_replay = false;
  bool replay_hit = false;
  int caught_err = 0;
  u32 entry_sp = 0;
  u32 frame_lo = 0;
  std::vector<u8> frame_mem;
  u8 entry_L[kLuaStateSnap] = {};
  u8 post_L[kLuaStateSnap] = {};
  ppu::Ctx sj_ctx{};
};

static thread_local std::vector<std::unique_ptr<LuaTryFrame>> tls_lua_try_stack;

static bool lua_lj_is_active(u32 lj) {
  if (lj == 0u) return false;
  for (auto it = tls_lua_try_stack.rbegin(); it != tls_lua_try_stack.rend(); ++it) {
    if ((*it)->lj == lj) return true;
  }
  return false;
}

static void run_with_lua_setjmp_frame(ppu::Ctx& ctx, void (*real_fn)(ppu::Ctx&), const char* tag) {
  u8* mem = rt::vm::base();
  auto fr = std::make_unique<LuaTryFrame>();
  fr->L = u32(ctx.r[3]);
  fr->L_ok = (fr->L >= 0x10000u && rt::vm::committed(fr->L, kLuaStateSnap));
  fr->entry_sp = u32(ctx.r[1]);
  if (fr->L_ok) std::memcpy(fr->entry_L, mem + fr->L, kLuaStateSnap);
  LuaTryFrame* self = fr.get();
  ppu::Ctx entry_ctx = ctx;
  tls_lua_try_stack.push_back(std::move(fr));
  struct PopGuard {
    ~PopGuard() {
      if (!tls_lua_try_stack.empty()) tls_lua_try_stack.pop_back();
    }
  } pop_guard;

  try {
    real_fn(ctx);
    return;
  } catch (const LuaLongjmpException& ex) {
    if (self->lj == 0u || ex.lj != self->lj) throw;  // belongs to an outer protected call
    u32 n = g_lua_guard_hits.fetch_add(1, std::memory_order_relaxed);
    if (n < 20u || (n % 100u) == 0u) {
      LOG_W("player-ai", "LUA-LONGJMP caught in %s L=0x%08x lj=0x%08x status=%d (hits=%u)", tag, self->L,
            self->lj, ex.errcode, n + 1u);
    }
    self->caught_err = ex.errcode;
    if (self->L_ok) {
      std::memcpy(self->post_L, mem + self->L, kLuaStateSnap);  // keep error state (top/msg/ci...)
      std::memcpy(mem + self->L, self->entry_L, kLuaStateSnap);  // prologue must see entry-time state
    }
    self->in_replay = true;
    ctx = entry_ctx;
  }
  real_fn(ctx);  // re-enter; our setjmp hook turns this into "setjmp returned 1"
  if (!self->replay_hit) {
    LOG_W("player-ai", "LUA-LONGJMP replay in %s did not reach setjmp (L=0x%08x)", tag, self->L);
  }
}

void __real__Z10f_00eb8588RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00eb8588RN3ppu7ContextE(ppu::Ctx& ctx) {
  run_with_lua_setjmp_frame(ctx, __real__Z10f_00eb8588RN3ppu7ContextE, "luaD_rawrunprotected");
}

void __real__Z10f_00eb9050RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00eb9050RN3ppu7ContextE(ppu::Ctx& ctx) {
  run_with_lua_setjmp_frame(ctx, __real__Z10f_00eb9050RN3ppu7ContextE, "luaD_pcall");
}

void __real__Z10f_00eb8b58RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00eb8b58RN3ppu7ContextE(ppu::Ctx& ctx) {
  run_with_lua_setjmp_frame(ctx, __real__Z10f_00eb8b58RN3ppu7ContextE, "lua_resume");
}

void __real__Z10f_00bb06d8RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00bb06d8RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 jb = u32(ctx.r[3]);
  if (!tls_lua_try_stack.empty() && jb >= 4u) {
    LuaTryFrame& top = *tls_lua_try_stack.back();
    u8* mem = rt::vm::base();
    if (top.in_replay && top.lj == jb - 4u) {
      // Faithful longjmp: restore guest frame memory, post-error lua_State and registers from setjmp time.
      if (!top.frame_mem.empty()) std::memcpy(mem + top.frame_lo, top.frame_mem.data(), top.frame_mem.size());
      if (top.L_ok) std::memcpy(mem + top.L, top.post_L, kLuaStateSnap);
      ctx = top.sj_ctx;
      if (rt::vm::committed(top.lj + 0x224u, 4u)) ppu::w32(top.lj + 0x224u, static_cast<u32>(top.caught_err));
      ctx.r[3] = 1u;
      top.in_replay = false;
      top.replay_hit = true;
      return;
    }
    if (top.lj == 0u && !top.in_replay) {
      u32 sp = u32(ctx.r[1]);
      ppu::w64(sp + 0x28u, ctx.r[2]);  // the import stub saves TOC here; caller reloads r2 from it
      top.lj = jb - 4u;
      if (sp < top.entry_sp && top.entry_sp - sp <= 0x10000u && rt::vm::committed(sp, top.entry_sp - sp)) {
        top.frame_lo = sp;
        top.frame_mem.assign(mem + sp, mem + top.entry_sp);
      }
      ctx.r[3] = 0u;
      top.sj_ctx = ctx;
      return;
    }
  }
  __real__Z10f_00bb06d8RN3ppu7ContextE(ctx);
}

void __real__Z10f_00eb8628RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00eb8628RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 L = u32(ctx.r[3]);
  int errcode = static_cast<int32_t>(u32(ctx.r[4]));
  if (L >= 0x10000u && rt::vm::committed(L, 0x60u)) {
    u32 lj = ppu::r32(L + 0x58u);
    if (lj != 0u && lua_lj_is_active(lj)) {
      if (rt::vm::committed(lj + 0x224u, 4u)) {
        ppu::w32(lj + 0x224u, static_cast<u32>(errcode));
      }
      throw LuaLongjmpException{L, lj, errcode};
    }
  }
  __real__Z10f_00eb8628RN3ppu7ContextE(ctx);
}

void __real__Z10f_00bb0f18RN3ppu7ContextE(ppu::Ctx& ctx);
void __wrap__Z10f_00bb0f18RN3ppu7ContextE(ppu::Ctx& ctx) {
  u32 jb = u32(ctx.r[3]);
  if (jb >= 4u) {
    u32 lj = jb - 4u;
    if (lua_lj_is_active(lj)) {
      int errcode = rt::vm::committed(lj + 0x224u, 4u) ? static_cast<int32_t>(ppu::r32(lj + 0x224u)) : 0;
      if (errcode == 0) errcode = static_cast<int32_t>(u32(ctx.r[4]));
      throw LuaLongjmpException{0u, lj, errcode};
    }
  }
  __real__Z10f_00bb0f18RN3ppu7ContextE(ctx);
}

// ---- M2 RL Training Speedup Wrappers (100% pass-through when ACFA_RL_TRAIN != 1) ----

void __real__ZN3ppu16hook_fixed_frameERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&));
void __wrap__ZN3ppu16hook_fixed_frameERNS_7ContextEPFvS1_E(ppu::Ctx& ctx, void (*orig)(ppu::Ctx&)) {
  if (!rl_train_enabled()) {
    __real__ZN3ppu16hook_fixed_frameERNS_7ContextEPFvS1_E(ctx, orig);
    return;
  }
  // In RL train mode: run exact 60Hz battle physics step (dt = 1/60) with ZERO sleep!
  if (rt::game::mission_running()) {
    ctx.f[1] = 1.0 / 60.0;
    g_logic_frame_counter.fetch_add(1, std::memory_order_relaxed);
  }
  orig(ctx);
}

void __real__ZN2rt3gpu7display16wait_next_vblankEv();
void __wrap__ZN2rt3gpu7display16wait_next_vblankEv() {
  if (rl_train_enabled() && rt::game::mission_running()) return;
  __real__ZN2rt3gpu7display16wait_next_vblankEv();
}

void __real__ZN2rt3gpu15present_textureEP24ID3D11ShaderResourceViewjj(void* srv, u32 w, u32 h);
void __wrap__ZN2rt3gpu15present_textureEP24ID3D11ShaderResourceViewjj(void* srv, u32 w, u32 h) {
  if (rl_train_enabled() && rt::game::mission_running()) {
    u64 n = g_present_counter.fetch_add(1, std::memory_order_relaxed);
    int div = rl_no_render_enabled() ? 30 : rl_present_divisor();
    if ((n % u64(div)) != 0) return;
  }
  __real__ZN2rt3gpu15present_textureEP24ID3D11ShaderResourceViewjj(srv, w, h);
}

// Pure GPU draw-skip wrappers when ACFA_RL_NO_RENDER=1 in battle (zero guest/RSX sync impact!).
void __real__ZN2rt3gpu8Recorder4DrawEjj(void* self, u32 count, u32 start);
void __wrap__ZN2rt3gpu8Recorder4DrawEjj(void* self, u32 count, u32 start) {
  if (rl_no_render_enabled() && rt::game::mission_running()) return;
  __real__ZN2rt3gpu8Recorder4DrawEjj(self, count, start);
}

void __real__ZN2rt3gpu8Recorder11DrawIndexedEjji(void* self, u32 count, u32 start, s32 base_vertex);
void __wrap__ZN2rt3gpu8Recorder11DrawIndexedEjji(void* self, u32 count, u32 start, s32 base_vertex) {
  if (rl_no_render_enabled() && rt::game::mission_running()) return;
  __real__ZN2rt3gpu8Recorder11DrawIndexedEjji(self, count, start, base_vertex);
}

void __real__ZN2rt3gpu8Recorder15UpdateConstantsEP12ID3D11BufferjPKvjj(void* self, void* buf, u32 off, const void* data, u32 bytes, u32 total);
void __wrap__ZN2rt3gpu8Recorder15UpdateConstantsEP12ID3D11BufferjPKvjj(void* self, void* buf, u32 off, const void* data, u32 bytes, u32 total) {
  if (rl_no_render_enabled() && rt::game::mission_running()) return;
  __real__ZN2rt3gpu8Recorder15UpdateConstantsEP12ID3D11BufferjPKvjj(self, buf, off, data, bytes, total);
}

void __real__ZN2rt3gpu8Recorder21ClearRenderTargetViewEP22ID3D11RenderTargetViewPKf(void* self, void* v, const float* color);
void __wrap__ZN2rt3gpu8Recorder21ClearRenderTargetViewEP22ID3D11RenderTargetViewPKf(void* self, void* v, const float* color) {
  if (rl_no_render_enabled() && rt::game::mission_running()) return;
  __real__ZN2rt3gpu8Recorder21ClearRenderTargetViewEP22ID3D11RenderTargetViewPKf(self, v, color);
}

void __real__ZN2rt3gpu8Recorder21ClearDepthStencilViewEP22ID3D11DepthStencilViewjfh(void* self, void* v, u32 flags, float depth, u8 stencil);
void __wrap__ZN2rt3gpu8Recorder21ClearDepthStencilViewEP22ID3D11DepthStencilViewjfh(void* self, void* v, u32 flags, float depth, u8 stencil) {
  if (rl_no_render_enabled() && rt::game::mission_running()) return;
  __real__ZN2rt3gpu8Recorder21ClearDepthStencilViewEP22ID3D11DepthStencilViewjfh(self, v, flags, depth, stencil);
}

}  // extern "C"
