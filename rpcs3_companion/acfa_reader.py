"""BLJM55005 (ACFA JP) Read-Only Human-Observable Telemetry Reader over RPCS3 PINE IPC.

Reads ONLY human-observable state (own pos/vel/heading/yaw_rate/AP/EN + enemy pos/vel/AP).
Never reads opponent controller inputs or opponent hidden EN!
Includes:
  - Automatic ActorManager discovery (world + 0xc8 -> [begin, end))
  - Native ACFA faction/team bitmask filtering (actor + 0x23c) to ignore teammates
  - Dead/unlockable filtering (actor + 0x2d8 AP <= 0 or actor + 0x328 == 0)
  - 8-slot independent enemy tracker + sticky target lock with hysteresis
"""

from __future__ import annotations

import dataclasses
import math
import struct
import time

from pine_client import PineClient, PineError


# Verified BLJM55005 guest offsets (from EBOOT.elf & player_blader_ai.cpp)
ACTOR_VTABLE = 0x0122FE10
OFF_ACTOR_ROW2 = 0x30          # -front vector (float x, y, z)
OFF_ACTOR_POS = 0x40           # world position (float x, y, z)
OFF_ACTOR_WORLD = 0xD0         # World*
OFF_ACTOR_FACTION = 0x23C      # u32 faction/team bitmask (0x2000 = player/allies, 0x4000 = hostiles)
OFF_ACTOR_AP_CUR = 0x2D8       # float cur_ap
OFF_ACTOR_AP_MAX = 0x2DC       # float max_ap
OFF_ACTOR_BEHAVIOR = 0x2FC     # Behavior*
OFF_ACTOR_LOCK_EN = 0x328      # u32 lock_enable

OFF_WORLD_ACTOR_MGR = 0xC8     # World + 0xc8 -> ActorManager*
OFF_MGR_BEGIN = 0x08           # ActorManager + 0x08 -> u32* begin
OFF_MGR_END = 0x0C             # ActorManager + 0x0c -> u32* end

OFF_BEHAVIOR_MOVER = 0xD8
OFF_MOVER_ENERGY = 0xA0
OFF_ENERGY_CUR = 0x04
OFF_ENERGY_MAX = 0x08


def _valid_ptr(p: int) -> bool:
    return 0x10000000 <= p < 0x50000000 and (p & 3) == 0


def _wrap_angle(a: float) -> float:
    return (a + math.pi) % (2.0 * math.pi) - math.pi


@dataclasses.dataclass
class AcState:
    actor: int = 0
    x: float = 0.0
    y: float = 0.0
    z: float = 0.0
    vx: float = 0.0
    vy: float = 0.0
    vz: float = 0.0
    heading: float = 0.0
    yaw_rate: float = 0.0
    cur_ap: float = 0.0
    max_ap: float = 0.0
    faction: int = 0
    lock_enable: int = 1
    tick: int = 0
    valid: bool = False


@dataclasses.dataclass
class FrameSnapshot:
    in_combat: bool = False
    player: AcState = dataclasses.field(default_factory=AcState)
    enemy: AcState = dataclasses.field(default_factory=AcState)
    player_en_ratio: float = 0.5
    en_valid: bool = False
    n_hostiles: int = 0
    n_allies_filtered: int = 0


class AcfaRpcs3Reader:
    """Tracks World -> ActorManager -> all live ACs in BLJM55005 over PINE IPC."""

    def __init__(self, pine: PineClient):
        self.pine = pine
        self.world: int = 0
        self.mgr: int = 0
        self.player_actor: int = 0
        self.player_en_obj: int = 0
        self.tick: int = 0
        self.last_scan_time: float = 0.0
        self.player_state = AcState()
        self.enemy_slots: dict[int, AcState] = {}
        self.locked_enemy: int = 0
        self.lock_since_tick: int = 0

    def reset_match(self) -> None:
        self.world = 0
        self.mgr = 0
        self.player_actor = 0
        self.player_en_obj = 0
        self.player_state = AcState()
        self.enemy_slots.clear()
        self.locked_enemy = 0
        self.lock_since_tick = 0

    def _scan_for_world(self) -> bool:
        """Scan ACFA's dynamic AC heap (0x31000000..0x35000000) in coarse strides for any live AC actor vtable."""
        now = time.monotonic()
        if now - self.last_scan_time < 1.5:
            return False
        self.last_scan_time = now

        vtable_bytes = struct.pack(">I", ACTOR_VTABLE)
        # ACFA allocates actors on 16-byte boundaries in 0x31000000..0x35000000; probe in 128-slot batches.
        # Check common AC actor regions first (0x31800000..0x33800000).
        regions = [
            (0x31800000, 0x33800000, 0x400),
            (0x30800000, 0x31800000, 0x400),
            (0x33800000, 0x35000000, 0x400),
        ]
        for start, end, step in regions:
            addr = start
            while addr < end:
                batch = [addr + i * step for i in range(64) if addr + i * step < end]
                try:
                    chunks = self.pine.read_u64_batch(batch)
                except PineError:
                    return False
                for a, raw8 in zip(batch, chunks):
                    if raw8[:4] == vtable_bytes:
                        if self._try_bind_from_actor(a):
                            return True
                addr += 64 * step
        return False

    def _try_bind_from_actor(self, actor: int) -> bool:
        try:
            vals = self.pine.read_u32_batch([
                actor + OFF_ACTOR_WORLD,
                actor + OFF_ACTOR_AP_CUR,
                actor + OFF_ACTOR_AP_MAX,
            ])
        except PineError:
            return False
        world = vals[0]
        cur_ap = struct.unpack(">f", struct.pack(">I", vals[1]))[0]
        max_ap = struct.unpack(">f", struct.pack(">I", vals[2]))[0]
        if not _valid_ptr(world) or not (1000.0 <= max_ap <= 1e7 and 0.0 <= cur_ap <= max_ap * 1.1):
            return False
        try:
            mgr = self.pine.read_u32(world + OFF_WORLD_ACTOR_MGR)
            if not _valid_ptr(mgr):
                return False
            begin, end = self.pine.read_u32_batch([mgr + OFF_MGR_BEGIN, mgr + OFF_MGR_END])
        except PineError:
            return False
        if not (_valid_ptr(begin) and _valid_ptr(end) and begin < end and (end - begin) <= 256 * 4):
            return False
        self.world = world
        self.mgr = mgr
        return True

    def _update_sample(self, dst: AcState, actor: int, x: float, y: float, z: float,
                       fwd_x: float, fwd_z: float, cur_ap: float, max_ap: float,
                       faction: int, lock_en: int) -> None:
        heading = math.atan2(fwd_x, fwd_z)
        if dst.valid and dst.actor == actor:
            nvx = (x - dst.x) * 60.0
            nvy = (y - dst.y) * 60.0
            nvz = (z - dst.z) * 60.0
            if abs(nvx) < 1500.0 and abs(nvy) < 1500.0 and abs(nvz) < 1500.0:
                dst.vx = dst.vx * 0.65 + nvx * 0.35
                dst.vy = dst.vy * 0.65 + nvy * 0.35
                dst.vz = dst.vz * 0.65 + nvz * 0.35
            else:
                dst.vx = dst.vy = dst.vz = 0.0
            dyaw = _wrap_angle(heading - dst.heading) * 60.0
            dst.yaw_rate = dst.yaw_rate * 0.65 + (dyaw / 60.0) * 0.35
        else:
            dst.vx = dst.vy = dst.vz = 0.0
            dst.yaw_rate = 0.0
        dst.actor = actor
        dst.x, dst.y, dst.z = x, y, z
        dst.heading = heading
        dst.cur_ap, dst.max_ap = cur_ap, max_ap
        dst.faction = faction
        dst.lock_enable = lock_en
        dst.tick = self.tick
        dst.valid = True

    def poll(self) -> FrameSnapshot:
        snap = FrameSnapshot()
        if not self.mgr:
            if not self._scan_for_world():
                return snap

        try:
            begin, end = self.pine.read_u32_batch([self.mgr + OFF_MGR_BEGIN, self.mgr + OFF_MGR_END])
        except PineError:
            self.reset_match()
            return snap

        if not (_valid_ptr(begin) and _valid_ptr(end) and begin < end and (end - begin) <= 256 * 4):
            self.reset_match()
            return snap

        count = (end - begin) // 4
        if count == 0:
            self.reset_match()
            return snap

        try:
            actor_ptrs = self.pine.read_u32_batch([begin + i * 4 for i in range(count)])
        except PineError:
            self.reset_match()
            return snap

        valid_actors = [a for a in actor_ptrs if _valid_ptr(a)]
        if not valid_actors:
            self.reset_match()
            return snap

        # Batch-read all candidate actors' telemetry in ONE TCP round-trip!
        # 10 fields per actor: vtable, -fwd_x, -fwd_z, x, y, z, faction, cur_ap, max_ap, lock_en
        addrs: list[int] = []
        for a in valid_actors:
            addrs.extend([
                a,
                a + OFF_ACTOR_ROW2,
                a + OFF_ACTOR_ROW2 + 8,
                a + OFF_ACTOR_POS,
                a + OFF_ACTOR_POS + 4,
                a + OFF_ACTOR_POS + 8,
                a + OFF_ACTOR_FACTION,
                a + OFF_ACTOR_AP_CUR,
                a + OFF_ACTOR_AP_MAX,
                a + OFF_ACTOR_LOCK_EN,
            ])
        try:
            raw_u32 = self.pine.read_u32_batch(addrs)
        except PineError:
            self.reset_match()
            return snap

        self.tick += 1
        ac_rows: list[tuple[int, float, float, float, float, float, int, float, float, int]] = []
        for i, a in enumerate(valid_actors):
            b = i * 10
            vt = raw_u32[b]
            if vt != ACTOR_VTABLE:
                continue
            r2x = struct.unpack(">f", struct.pack(">I", raw_u32[b + 1]))[0]
            r2z = struct.unpack(">f", struct.pack(">I", raw_u32[b + 2]))[0]
            x = struct.unpack(">f", struct.pack(">I", raw_u32[b + 3]))[0]
            y = struct.unpack(">f", struct.pack(">I", raw_u32[b + 4]))[0]
            z = struct.unpack(">f", struct.pack(">I", raw_u32[b + 5]))[0]
            faction = raw_u32[b + 6]
            cur_ap = struct.unpack(">f", struct.pack(">I", raw_u32[b + 7]))[0]
            max_ap = struct.unpack(">f", struct.pack(">I", raw_u32[b + 8]))[0]
            lock_en = raw_u32[b + 9]
            if not (math.isfinite(x) and math.isfinite(y) and math.isfinite(z) and max_ap > 1000.0 and max_ap < 1e7):
                continue
            # ACFA front vector is -row2
            ac_rows.append((a, x, y, z, -r2x, -r2z, faction, cur_ap, max_ap, lock_en))

        if len(ac_rows) < 2:
            return snap

        # Identify player actor (first AC with player faction bit 0x2000; cached once bound)
        player_row = None
        if self.player_actor:
            for r in ac_rows:
                if r[0] == self.player_actor:
                    player_row = r
                    break
        if player_row is None:
            for r in ac_rows:
                if (r[6] & 0x2000) != 0:
                    player_row = r
                    self.player_actor = r[0]
                    break
        if player_row is None:
            player_row = ac_rows[0]
            self.player_actor = player_row[0]

        self._update_sample(
            self.player_state, player_row[0], player_row[1], player_row[2], player_row[3],
            player_row[4], player_row[5], player_row[7], player_row[8], player_row[6], player_row[9],
        )

        # Try reading player's own EN via actor -> behavior (+0x2fc) -> mover (+0xd8) -> en_obj (+0xa0)
        en_ratio = 0.5
        en_valid = False
        try:
            if not self.player_en_obj:
                beh = self.pine.read_u32(self.player_actor + OFF_ACTOR_BEHAVIOR)
                if _valid_ptr(beh):
                    mover = self.pine.read_u32(beh + OFF_BEHAVIOR_MOVER)
                    if _valid_ptr(mover):
                        eo = self.pine.read_u32(mover + OFF_MOVER_ENERGY)
                        if _valid_ptr(eo):
                            self.player_en_obj = eo
            if self.player_en_obj:
                ce, me = self.pine.read_f32_batch([
                    self.player_en_obj + OFF_ENERGY_CUR,
                    self.player_en_obj + OFF_ENERGY_MAX,
                ])
                if math.isfinite(ce) and math.isfinite(me) and 10.0 < me < 1e7 and 0.0 <= ce <= me * 1.15:
                    en_ratio = max(0.0, min(1.0, ce / me))
                    en_valid = True
        except PineError:
            self.player_en_obj = 0

        # Filter allies (same faction bit as player) & dead/unlockable targets!
        p_fac = self.player_state.faction
        allies_filtered = 0
        live_hostile_ptrs: set[int] = set()
        for r in ac_rows:
            a, x, y, z, fx, fz, fac, cap, map_, len_ = r
            if a == self.player_actor:
                continue
            if p_fac != 0 and (fac & p_fac) != 0:
                allies_filtered += 1
                self.enemy_slots.pop(a, None)
                if self.locked_enemy == a:
                    self.locked_enemy = 0
                continue
            if cap <= 0.0 or len_ == 0:
                self.enemy_slots.pop(a, None)
                if self.locked_enemy == a:
                    self.locked_enemy = 0
                continue
            live_hostile_ptrs.add(a)
            st = self.enemy_slots.get(a)
            if st is None:
                st = AcState()
                self.enemy_slots[a] = st
            self._update_sample(st, a, x, y, z, fx, fz, cap, map_, fac, len_)

        # Prune stale slots
        for k in list(self.enemy_slots.keys()):
            if k not in live_hostile_ptrs:
                self.enemy_slots.pop(k, None)
                if self.locked_enemy == k:
                    self.locked_enemy = 0

        if not self.enemy_slots:
            return snap

        # Sticky target lock with hysteresis (identical to player_blader_ai.cpp)
        def dist3(s: AcState) -> float:
            return math.sqrt(
                (s.x - self.player_state.x) ** 2
                + (s.y - self.player_state.y) ** 2
                + (s.z - self.player_state.z) ** 2
            )

        best_a = min(self.enemy_slots.keys(), key=lambda k: dist3(self.enemy_slots[k]))
        best_d = dist3(self.enemy_slots[best_a])

        if self.locked_enemy not in self.enemy_slots:
            self.locked_enemy = best_a
            self.lock_since_tick = self.tick
        elif best_a != self.locked_enemy:
            cur_d = dist3(self.enemy_slots[self.locked_enemy])
            if best_d < cur_d * 0.55 and best_d < 180.0 and (self.tick - self.lock_since_tick) > 90:
                self.locked_enemy = best_a
                self.lock_since_tick = self.tick

        snap.in_combat = self.player_state.cur_ap > 0.0
        snap.player = self.player_state
        snap.enemy = self.enemy_slots[self.locked_enemy]
        snap.player_en_ratio = en_ratio
        snap.en_valid = en_valid
        snap.n_hostiles = len(self.enemy_slots)
        snap.n_allies_filtered = allies_filtered
        return snap
