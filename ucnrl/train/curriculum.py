"""Automatic multi-stage curriculum from 15 core animatronics -> 50/20 -> 50/50 -> 50/70+."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from ucnrl.sim.constants import (
    CHAR_CIRCUS_BABY,
    CHAR_NIGHTMARE_BONNIE,
    CHAR_NIGHTMARE_MANGLE,
    ALL_50_CHARS,
    NUM_MAIN_CHARS,
    PLUSH_CHARS,
    STAGE_0_CHARS,
    STAGE_1_CHARS,
    STAGE_2_CHARS,
)

NO_PLUSH_47_CHARS: Tuple[int, ...] = tuple(c for c in ALL_50_CHARS if c not in PLUSH_CHARS)


@dataclass(frozen=True)
class CurriculumStage:
    name: str
    chars: Tuple[int, ...]
    ai_level: int
    promote_clear_rate: float
    shaping_weight: float
    xor_mode: str = "auto"  # "auto" (>=10000 pts), "off", "force"
    init_coins: int = 0     # Reverse-curriculum only (strictly 0 on all real-rule stages!)
    init_has_dc: bool = False
    pt_spawn_delay: int = 840  # Real UCN = 840 frames (14s after XOR)
    pt_watch_req: int = 100    # Real UCN = 100 frames (1.67s on CAM 06)
    pt_auto_cam6: bool = False  # Reverse-curriculum only (False on S7c3/S7d and all 50/20+ stages!)
    plush_min_hour: int = 1    # 1 = real UCN {1,3,5} AM; 3 = {3,4,5} AM bridge (forces genuine PT banish -> CAM 02 switch!)
    mon_temp: float = 1.0      # Exact on-policy post-XOR softmax temperature (strictly 1.0 on all 50/20+ stages!)
    backwards_compat_mix: bool = False  # Mix diverse random easier subsets (10/5, 25/10, 45/20, ...) into replay!
    xor_min_frame: int = 0     # training slice only: XOR can't arrive before this frame (0 on every real-rule stage)


# Ordered progression: Core -> Reverse-Curriculum DC -> Reverse-Curriculum Plushtrap -> G1 (50/20) -> 50/50 -> 50/70+
CURRICULUM_STAGES: Tuple[CurriculumStage, ...] = (
    CurriculumStage("S0_15x5", tuple(STAGE_0_CHARS), 5, 0.75, 0.50, "off"),
    CurriculumStage("S1_15x15", tuple(STAGE_0_CHARS), 15, 0.75, 0.45, "off"),
    CurriculumStage("S2_35x8", tuple(STAGE_1_CHARS), 8, 0.75, 0.40, "off"),
    CurriculumStage("S3_35x16", tuple(STAGE_1_CHARS), 16, 0.75, 0.35, "off"),
    CurriculumStage("S4_45x12", tuple(STAGE_2_CHARS), 12, 0.75, 0.30, "off"),
    CurriculumStage("S5_45x20", tuple(STAGE_2_CHARS), 20, 0.75, 0.25, "off"),
    # Reverse curriculum for the opening economy (decompiled rules): once a plushie's hour comes, leaving CAM 02 is fatal
    # until it is bought (#997-#1002), so Foxy checks on CAM 05 need the plushies bought first (15 coins each at AI 15).
    # Coins come at 11 spots x 1/20 per camera change (#660); nonstop switching gives 50 coins within ~15 s.
    # USE: Death Coin + plushie money in hand -> BUY: plushie + Death Coin money -> FARM25 -> FARM0.
    CurriculumStage("S6a_50x15_USEDC", tuple(ALL_50_CHARS), 15, 0.72, 0.50, "off", init_coins=45, init_has_dc=True),
    CurriculumStage("S6b_50x15_BUYDC", tuple(ALL_50_CHARS), 15, 0.72, 0.50, "off", init_coins=55, init_has_dc=False),
    CurriculumStage("S6c_50x15_FARM25", tuple(ALL_50_CHARS), 15, 0.72, 0.45, "off", init_coins=25, init_has_dc=False),
    CurriculumStage("S6d_50x15_FARM0", tuple(ALL_50_CHARS), 15, 0.72, 0.35, "off", init_coins=0, init_has_dc=False),
    # Decompiled-rules run (2026-12-10): S7 bars lowered 0.72/0.75 -> 0.55. Under the game's Foxy rules (#1093/#1100) the
# Plushtrap stages plateau on Foxy, not on Plushtrap; Foxy keeps training on S8/S9, whose bars are unchanged.
# Reverse curriculum for real-time XOR + Plushtrap with 3 AM Plushie staircase (+36 ignore < +105 stall < +370 banish->C2!):
    # Forces GENUINE Plushtrap banish on CAM 06 followed by CAM 02 switch, then shifts Plushies back to real 1 AM!
    CurriculumStage("S7a_50x15_PT_WATCH", tuple(ALL_50_CHARS), 15, 0.55, 0.35, "force", pt_spawn_delay=-1, pt_watch_req=18),
    CurriculumStage("S7b_50x15_PT_HOLD", tuple(ALL_50_CHARS), 15, 0.55, 0.30, "force", pt_spawn_delay=-1, pt_watch_req=100),
    # The 101 frames on CAM 06 are collected in short raises between the 0.5 s kill ticks, not in one hold
    CurriculumStage("S7c1_50x15_P3_W18", tuple(ALL_50_CHARS), 15, 0.55, 0.35, "force", pt_spawn_delay=840, pt_watch_req=18, pt_auto_cam6=True, plush_min_hour=3),
    CurriculumStage("S7c2_50x15_P3_W100", tuple(ALL_50_CHARS), 15, 0.55, 0.30, "force", pt_spawn_delay=840, pt_watch_req=100, pt_auto_cam6=True, plush_min_hour=3),
    CurriculumStage("S7c3_50x15_P3_REAL", tuple(ALL_50_CHARS), 15, 0.55, 0.25, "force", pt_spawn_delay=840, pt_watch_req=100, plush_min_hour=3),
    CurriculumStage("S7d_50x15_XOR", tuple(ALL_50_CHARS), 15, 0.55, 0.20, "force", pt_spawn_delay=840, pt_watch_req=100, plush_min_hour=1),
    # Full 50/20 real UCN + backwards-compatible random easier-subset mixing
    CurriculumStage("S8_50x20_SHAPED", tuple(ALL_50_CHARS), 20, 0.80, 0.10, "auto", backwards_compat_mix=True),
    CurriculumStage("S9_50x20_PURE", tuple(ALL_50_CHARS), 20, 0.89, 0.00, "auto", backwards_compat_mix=True),
    # High-AI uncapped progression (run at frame_skip=1 / 60 Hz with backwards-compat replay!)
    CurriculumStage("S10_50x30", tuple(ALL_50_CHARS), 30, 0.75, 0.00, "auto", backwards_compat_mix=True),
    CurriculumStage("S11_50x40", tuple(ALL_50_CHARS), 40, 0.75, 0.00, "auto", backwards_compat_mix=True),
    CurriculumStage("S12_50x50", tuple(ALL_50_CHARS), 50, 0.75, 0.00, "auto", backwards_compat_mix=True),
    CurriculumStage("S13_50x60", tuple(ALL_50_CHARS), 60, 0.65, 0.00, "auto", backwards_compat_mix=True),
    CurriculumStage("S14_50x65", tuple(ALL_50_CHARS), 65, 0.60, 0.00, "auto", backwards_compat_mix=True),
    CurriculumStage("S15_50x70", tuple(ALL_50_CHARS), 70, 0.80, 0.00, "auto", backwards_compat_mix=True),
    CurriculumStage("S16_50x75", tuple(ALL_50_CHARS), 75, 0.50, 0.00, "auto", backwards_compat_mix=True),
    CurriculumStage("S17_50x77", tuple(ALL_50_CHARS), 77, 0.50, 0.00, "auto", backwards_compat_mix=True),
    # Side drill (run alone with --start-stage 26 --max-stage 26, then resume the main ladder): full roster without the
    # three plushies, so Pirate Cove checks are safe and the policy can learn "Foxy on the desk -> check CAM 05".
    CurriculumStage("D1_47x15_FOXY_DRILL", tuple(c for c in ALL_50_CHARS if c not in (CHAR_NIGHTMARE_BONNIE, CHAR_NIGHTMARE_MANGLE, CHAR_CIRCUS_BABY)),
                    15, 0.80, 0.35, "off", init_has_dc=True),
    # Late-block slice (not on the ladder): S7d with XOR held back to >= 40 s, so Plushtrap arrives at 54 s or later,
    # right before / inside the first plushie window (late spawns are ~12 % of real nights and V8 warm lost them all)
    CurriculumStage("S7d_50x15_LATEXOR", tuple(ALL_50_CHARS), 15, 0.55, 0.20, "force", pt_spawn_delay=840, pt_watch_req=100,
                    plush_min_hour=1, xor_min_frame=2400),
)


FOXY_DRILL_STAGE = 26      # index of D1_47x15_FOXY_DRILL
LATE_XOR_STAGE = 27        # index of S7d_50x15_LATEXOR
FOXY_DRILL_FROM_STAGE = 9  # S6d_50x15_FARM0
FOXY_DRILL_UNTIL_STAGE = 10  # S6d only: on S7 it showed no Pirate Cove look after 65 s, and CAM 02 shows a plushie threat there too


def stage_ai_vector(stage: CurriculumStage, device: torch.device, jitter: int = 0) -> torch.Tensor:
    vec = torch.zeros(NUM_MAIN_CHARS, dtype=torch.int32, device=device)
    idx = torch.tensor(stage.chars, dtype=torch.long, device=device)
    vec[idx] = stage.ai_level
    if jitter > 0:
        noise = torch.randint(-jitter, jitter + 1, (len(stage.chars),), dtype=torch.int32, device=device)
        vec[idx] = (vec[idx] + noise).clamp(min=1)
    return vec


def sample_random_subset_roster(
    num_rows: int,
    max_ai: int,
    device: torch.device,
) -> torch.Tensor:
    """Sample diverse easier/uneven custom nights (e.g. 5/3, 10/5, 25/10, 45/20, uneven 50/X)
    so a single checkpoint generalizes cleanly downward as well as upward."""
    out = torch.zeros((num_rows, NUM_MAIN_CHARS), dtype=torch.int32, device=device)
    k_choices = (5, 10, 15, 20, 25, 35, 45, 50)
    easy_ais = (3, 5, 8, 10, 12, 15, 20)
    hi_ais = tuple(a for a in (20, 30, 40, 50, 60, 65) if a <= max_ai)
    for r in range(num_rows):
        mode = r % 4
        if mode == 0:
            # Sparse uniform subset (directly covers 10/5, 25/10, 35/15, 45/20, etc.)
            k = k_choices[int(torch.randint(0, len(k_choices), (1,)).item())]
            base_ai = easy_ais[int(torch.randint(0, len(easy_ais), (1,)).item())]
            base_ai = min(base_ai, max_ai)
            perm = torch.randperm(NUM_MAIN_CHARS, device=device)[:k]
            jitter = torch.randint(-2, 3, (k,), dtype=torch.int32, device=device)
            out[r, perm] = (base_ai + jitter).clamp(min=1, max=max_ai)
        elif mode == 1:
            # Uneven mixed-AI subset (~15-85% active, wide per-char AI spread)
            k = int(torch.randint(8, NUM_MAIN_CHARS + 1, (1,)).item())
            perm = torch.randperm(NUM_MAIN_CHARS, device=device)[:k]
            cap = min(max_ai, 20) if (r % 8 == 1) else max_ai
            out[r, perm] = torch.randint(1, max(2, cap + 1), (k,), dtype=torch.int32, device=device)
        elif mode == 2:
            # Hard backwards-compat edge cases: subsets WITHOUT Funtime Foxy (no DC opening!)
            # and/or WITH Foxy but WITHOUT Bonnie (figurine starts & stays Foxy!), plus 45/20
            if r % 8 == 2:
                idx = torch.tensor(STAGE_2_CHARS, dtype=torch.long, device=device)
                out[r, idx] = min(20, max_ai)
            else:
                k = k_choices[int(torch.randint(1, 6, (1,)).item())]  # 10..35 chars
                lv = easy_ais[int(torch.randint(1, len(easy_ais), (1,)).item())]  # 5..20
                perm = torch.randperm(NUM_MAIN_CHARS, device=device)[:k]
                out[r, perm] = min(lv, max_ai)
                out[r, 29] = 0  # Funtime Foxy OFF (forces Duct Lure / Vent setup without DC macro!)
                if r % 12 == 6:
                    out[r, 1] = 0  # Bonnie OFF
                    out[r, 3] = min(lv, max_ai)  # Foxy ON (solo Foxy figurine!)
        else:
            # Full-roster lower-difficulty replay (50/15, 50/20, 50/50, etc.)
            if hi_ais and max_ai > 20:
                lv = hi_ais[int(torch.randint(0, len(hi_ais), (1,)).item())]
                out[r, :] = lv
            else:
                lv = easy_ais[int(torch.randint(2, len(easy_ais), (1,)).item())]
                out[r, :] = min(lv, max_ai)
    return out


class CurriculumManager:
    """Manages per-env stage mixtures (anti-forgetting + backwards-compat + peek-ahead) and automatic promotion."""

    def __init__(
        self,
        num_envs: int,
        device: torch.device,
        start_stage: int = 0,
        max_stage: int = 17,
        eval_window: int = 256,
        late_mix: Optional[Dict[int, float]] = None,
        late_from: int = 16,
        late_replay: float = 0.05,
        stage_bars: Optional[Dict[int, float]] = None,
    ) -> None:
        self.N = num_envs
        self.device = device
        self.stage_idx = int(start_stage)
        self.max_stage = int(max_stage)
        self.eval_window = int(eval_window)
        # Late block (stage >= late_from): fixed shares of rows always play other stages with their own settings (e.g.
        # 35 % S7d + 10 % S7c3 while the target is 50/20), replay shrinks to late_replay, no peek-ahead and no Foxy drill
        self.late_mix = {int(k): float(v) for k, v in (late_mix or {}).items()}
        self.late_from = int(late_from)
        self.late_replay = float(late_replay)
        self.stage_bars = {int(k): float(v) for k, v in (stage_bars or {}).items()}  # promotion bar overrides
        if any(not (0 <= k < len(CURRICULUM_STAGES)) for k in self.late_mix) or any(
            v < 0.0 for v in list(self.late_mix.values()) + [self.late_replay]
        ) or not (sum(self.late_mix.values()) + self.late_replay < 1.0):
            raise ValueError(f"late mix {late_mix} / replay {late_replay} out of range")
        # Rows whose roster is re-drawn every 50 updates (the random easier-subset replay block only)
        self.is_replay_env = torch.zeros(num_envs, dtype=torch.bool, device=device)

        # Track which envs are running the *target* stage (vs replay/mixed)
        self.is_target_env = torch.ones(num_envs, dtype=torch.bool, device=device)
        self._recent_wins: List[float] = []
        # (start_row, end_row, stage) whose scenario settings each block of rows plays; set by build_roster
        self.cohorts: List[Tuple[int, int, CurriculumStage]] = [(0, num_envs, self.current)]

    @property
    def current(self) -> CurriculumStage:
        return CURRICULUM_STAGES[self.stage_idx]

    def build_roster(self) -> Tuple[torch.Tensor, bool, bool]:
        """Build `(N, 50)` AI roster mixing current stage (80-85%), replay/backwards-compat (15%), and peek-ahead (0-5%)."""
        ai = torch.zeros((self.N, NUM_MAIN_CHARS), dtype=torch.int32, device=self.device)
        cur = self.current

        late = bool(self.late_mix) and self.stage_idx >= self.late_from
        has_peek = self.stage_idx < self.max_stage and not late
        replay_frac = self.late_replay if late else (0.16 if cur.backwards_compat_mix else 0.15)
        n_replay = int(self.N * replay_frac) if self.stage_idx > 0 else 0
        n_peek = int(self.N * 0.05) if (self.stage_idx > 0 and has_peek) else 0
        # Foxy drill replay (decompiled-rules run): from S6d on, 12% of envs play the no-plushie Foxy drill roster at the
        # stage's AI level, so Pirate Cove checks keep being practised where they are safe (the drill alone forgot the
        # plushie / Death Coin skills, the full roster alone never learned Foxy).
        n_drill = int(self.N * 0.12) if (FOXY_DRILL_FROM_STAGE <= self.stage_idx < FOXY_DRILL_UNTIL_STAGE and not late) else 0
        mix_rows = [(k, int(self.N * f)) for k, f in sorted(self.late_mix.items()) if k != self.stage_idx] if late else []
        n_mix = sum(n for _, n in mix_rows)
        n_target = self.N - n_replay - n_peek - n_drill - n_mix
        if n_target <= 0:
            raise ValueError(f"no target rows left (replay {n_replay}, peek {n_peek}, drill {n_drill}, mix {n_mix})")

        # Target stage envs (exact config — used to measure promotion!)
        self.is_target_env.zero_()
        self.is_target_env[:n_target] = True
        ai[:n_target] = stage_ai_vector(cur, self.device, jitter=0).unsqueeze(0)
        if n_drill > 0:
            drill = CURRICULUM_STAGES[FOXY_DRILL_STAGE]
            dvec = torch.zeros(NUM_MAIN_CHARS, dtype=torch.int32, device=self.device)
            dvec[torch.tensor(drill.chars, dtype=torch.long, device=self.device)] = cur.ai_level
            ai[self.N - n_drill :] = dvec.unsqueeze(0)

        # Replay + backwards-compatible random easier subsets
        if n_replay > 0:
            if cur.backwards_compat_mix:
                ai[n_target : n_target + n_replay] = sample_random_subset_roster(n_replay, cur.ai_level, self.device)
            elif cur.chars == NO_PLUSH_47_CHARS:
                for i in range(n_target, n_target + n_replay):
                    ai[i] = stage_ai_vector(cur, self.device, jitter=2)
            else:  # first half replays the previous stage, second half the one before (each with its own scenario)
                half = n_target + n_replay // 2
                for i in range(n_target, n_target + n_replay):
                    prev_idx = max(0, self.stage_idx - (1 if i < half else 2))
                    ai[i] = stage_ai_vector(CURRICULUM_STAGES[prev_idx], self.device, jitter=2)

        # Peek-ahead envs (if below max_stage; keep Plushies off during NO_PLUSH bridge stages)
        if n_peek > 0:
            next_idx = min(self.max_stage, self.stage_idx + 1)
            peek_stage = cur if (cur.chars == NO_PLUSH_47_CHARS and CURRICULUM_STAGES[next_idx].chars != NO_PLUSH_47_CHARS) else CURRICULUM_STAGES[next_idx]
            ai[n_target + n_replay : n_target + n_replay + n_peek] = stage_ai_vector(peek_stage, self.device, jitter=0).unsqueeze(0)

        r0, r1, r2 = n_target, n_target + n_replay, n_target + n_replay + n_peek
        self.is_replay_env.zero_()
        if cur.backwards_compat_mix:
            self.is_replay_env[r0:r1] = True
        mix_coh: List[Tuple[int, int, CurriculumStage]] = []
        r = r2
        for k, n in mix_rows:
            if n > 0:
                ai[r : r + n] = stage_ai_vector(CURRICULUM_STAGES[k], self.device, jitter=0).unsqueeze(0)
                mix_coh.append((r, r + n, CURRICULUM_STAGES[k]))
                r += n

        # Scenario per block of rows (inventory, XOR rule, Plushtrap schedule / assist, plushie hours)
        coh: List[Tuple[int, int, CurriculumStage]] = [(0, n_target, cur)]
        if n_replay > 0:
            if cur.backwards_compat_mix or cur.chars == NO_PLUSH_47_CHARS:
                coh.append((r0, r1, cur))
            else:
                half = r0 + n_replay // 2
                coh.append((r0, half, CURRICULUM_STAGES[max(0, self.stage_idx - 1)]))
                coh.append((half, r1, CURRICULUM_STAGES[max(0, self.stage_idx - 2)]))
        if n_peek > 0:
            coh.append((r1, r2, peek_stage))
        coh.extend(mix_coh)
        if n_drill > 0:
            coh.append((r2 + n_mix, self.N, CURRICULUM_STAGES[FOXY_DRILL_STAGE]))
        self.cohorts = [c for c in coh if c[1] > c[0]]

        enable_xor = cur.xor_mode != "off"
        force_xor = cur.xor_mode == "force"
        return ai, enable_xor, force_xor

    def cohort_overrides(self) -> List[Tuple[int, int, dict]]:
        """SimConfig overrides per block of rows (for CohortEnv). The shaping weight stays the target stage's for every
        row so all rows share one reward scale."""
        out = []
        for a, b, st in self.cohorts:
            out.append((a, b, dict(
                enable_xor=st.xor_mode != "off", force_xor=st.xor_mode == "force",
                init_coins=st.init_coins, init_has_dc=st.init_has_dc, pt_spawn_delay=st.pt_spawn_delay,
                pt_watch_req=st.pt_watch_req, pt_auto_cam6=st.pt_auto_cam6, plush_min_hour=st.plush_min_hour,
                xor_min_frame=st.xor_min_frame,
            )))
        return out

    def record_target_wins(self, wins_flat: torch.Tensor) -> Tuple[bool, float]:
        """Record completed target-stage episode win flags; return `(promoted, rolling_clear_rate)`."""
        if wins_flat.numel() > 0:
            self._recent_wins.extend(wins_flat.float().cpu().tolist())
            if len(self._recent_wins) > self.eval_window:
                self._recent_wins = self._recent_wins[-self.eval_window :]

        clear_rate = (sum(self._recent_wins) / len(self._recent_wins)) if self._recent_wins else 0.0
        promoted = False
        if (
            self.stage_idx < self.max_stage
            and len(self._recent_wins) >= self.eval_window
            and clear_rate >= self.stage_bars.get(self.stage_idx, self.current.promote_clear_rate)
        ):
            self.stage_idx += 1
            self._recent_wins.clear()
            promoted = True
        return promoted, clear_rate

    def record_episodes(self, dones: torch.Tensor, won: torch.Tensor) -> Tuple[bool, float]:
        target_done = dones & self.is_target_env
        return self.record_target_wins(won[target_done])


class AiLadder(CurriculumManager):
    """All 50 characters at one AI level per row, and the level rises by one whenever enough nights are won: most formulas of the game are
    linear in it. Half of the rows play the current level, a tenth up to PEEK levels above it, the rest up to SPREAD levels below. No XOR, which
    only comes at exactly 10,000 points (50/20)."""

    MAIN, AHEAD, SPREAD, PEEK, NEAR = 0.5, 0.1, 12, 6, 16

    def __init__(self, num_envs: int, device: torch.device, spec: str, window: int = 1024, start: Optional[int] = None) -> None:
        """spec: "lowest:start:highest:bar", e.g. "20:25:70:0.25"; a fifth number replaces SPREAD, a sixth MAIN. With a small MAIN every level gets
        its share of the rows: what is right changes from level to level in steps, and one that is seldom played is learned badly (50/70 with a 24 % share
        of deaths by the open front vent beside 50/76 with 3 %, 2026-12-27)."""
        lo, first, hi, bar, *more = spec.split(":")
        self.SPREAD = int(more[0]) if more else self.SPREAD
        self.MAIN = float(more[1]) if len(more) > 1 else self.MAIN
        self.lo, self.hi, self.bar = int(lo), int(hi), float(bar)
        super().__init__(num_envs, device, eval_window=window)
        self.stage_idx = int(first) if start is None else int(start)  # the level; checkpoints keep it
        self.max_stage = self.hi
        n1, n2 = int(num_envs * self.MAIN), int(num_envs * (self.MAIN + self.AHEAD))
        off = torch.zeros(num_envs, dtype=torch.int32, device=device)
        peek = min(self.PEEK, 77 - int(first)) if len(more) > 1 else self.PEEK  # (nobody goes beyond 77)
        off[n1:n2] = 1 + torch.arange(n2 - n1, device=device, dtype=torch.int32) % max(1, peek)
        rest = torch.arange(num_envs - n2, device=device, dtype=torch.int32)
        off[n2:] = -1 - rest % self.SPREAD
        if self.SPREAD > 2 * self.NEAR:  # over a wide range every second one stays near the top, where the levels differ most
            off[n2:] = torch.where(rest % 2 == 0, -1 - (rest // 2) % self.NEAR, -1 - (rest // 2) % self.SPREAD)
        self.offset, self.is_target_env = off, off == 0
        self.moved = False

    @property
    def current(self) -> CurriculumStage:
        return CurriculumStage(f"50x{self.stage_idx}", tuple(ALL_50_CHARS), self.stage_idx, self.bar, 0.0, "off")

    def levels(self) -> torch.Tensor:
        return (self.stage_idx + self.offset).clamp(self.lo, 77)

    def build_roster(self) -> Tuple[torch.Tensor, bool, bool]:
        self.cohorts = [(0, self.N, self.current)]
        return self.levels().unsqueeze(1).expand(self.N, NUM_MAIN_CHARS).contiguous(), False, False

    def record_target_wins(self, wins_flat: torch.Tensor) -> Tuple[bool, float]:
        """Never a promotion that needs new environments: ``moved`` says that ``build_roster`` has new levels."""
        self._recent_wins = (self._recent_wins + wins_flat.float().cpu().tolist())[-self.eval_window:]
        rate = sum(self._recent_wins) / max(1, len(self._recent_wins))
        if len(self._recent_wins) >= self.eval_window and rate >= self.bar and self.stage_idx < self.hi:
            self.stage_idx += 1
            self._recent_wins.clear()
            self.moved = True
        return False, rate


class AiMix(CurriculumManager):
    """All 50 characters at one AI level per row, for one network that plays every level: spec "1-20=0.3,21-49=0.35,50-77=0.35" gives each range its share of
    the rows, and each level in it the same. Nothing is promoted. XOR comes where the game brings him, at exactly 10,000 points (50/20)."""

    TEST = (1, 5, 10, 15, 20, 25, 32, 40, 45, 50, 60, 70, 76, 77)  # levels of the held-out nights

    def __init__(self, num_envs: int, device: torch.device, spec: str, window: int = 1024) -> None:
        parts = []
        for x in spec.split(","):
            span, share = x.split("=")
            lo, hi = (int(v) for v in (span.split("-") if "-" in span else (span, span)))
            if not 1 <= lo <= hi <= 77:
                raise ValueError(f"--ai-ladder {spec}: levels from 1 to 77")
            parts.append((lo, hi, float(share)))
        self.lo, self.hi = min(p[0] for p in parts), max(p[1] for p in parts)
        super().__init__(num_envs, device, eval_window=window)
        total = sum(p[2] for p in parts)
        rows = [lo + torch.arange(round(num_envs * share / total)) % (hi - lo + 1) for lo, hi, share in parts]
        flat = torch.cat(rows + [rows[0][:1].expand(num_envs)])[:num_envs]
        order = torch.randperm(num_envs, generator=torch.Generator().manual_seed(7))
        self._levels = flat[order].to(device=device, dtype=torch.int32)
        self.stage_idx = self.max_stage = self.hi
        self.is_target_env = torch.ones(num_envs, dtype=torch.bool, device=device)
        self.moved = False
        self.test_levels = tuple(v for v in self.TEST if any(a <= v <= b for a, b, _ in parts))

    @property
    def current(self) -> CurriculumStage:
        return CurriculumStage(f"50x{self.lo}-{self.hi}", tuple(ALL_50_CHARS), self.hi, 2.0, 0.0, "auto")

    def levels(self) -> torch.Tensor:
        return self._levels

    def build_roster(self) -> Tuple[torch.Tensor, bool, bool]:
        self.cohorts = [(0, self.N, self.current)]
        return self._levels.unsqueeze(1).expand(self.N, NUM_MAIN_CHARS).contiguous(), True, False

    def record_target_wins(self, wins_flat: torch.Tensor) -> Tuple[bool, float]:
        self._recent_wins = (self._recent_wins + wins_flat.float().cpu().tolist())[-self.eval_window:]
        return False, sum(self._recent_wins) / max(1, len(self._recent_wins))
