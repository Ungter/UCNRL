"""Scripted monitor teacher for the Foxy / plushie / Funtime Foxy opening (decompiled rules).

Strategy (the scripted best in docs/DECOMP_SIM_AUDIT.md probes: ~84 % clears on the conflict roster at AI 15):
farm coins by switching cameras, buy every plushie in the roster on CAM 07 (#976-#978) so leaving CAM 02 is never
fatal, buy the Death Coin and use it on Foxy on CAM 05 (#1155/#1156, removes Bonnie too), read Funtime Foxy's
showtime once on CAM 06 and be on CAM 06 when that hour starts (#884-#887). Ventilation is reset when the warning shows.

It labels only the monitor head (head 9) and only when it has an opinion (-1 otherwise): the policy keeps its own
doors, tools, office clicks and every decision the teacher abstains from. It reads the critic state for Foxy /
Funtime Foxy / plushie presence and the plushie stall timing, and observations for everything it clicks on.
Used as an auxiliary imitation target during training only; never at evaluation or in the bridge.
"""

from __future__ import annotations

import torch

from ucnrl.agents.policy import policy_from_state_dict
from ucnrl.sim.constants import (
    BUY_PLUSH_ACTIONS,
    CHAR_CIRCUS_BABY,
    CHAR_FOXY,
    CHAR_FUNTIME_FOXY,
    CHAR_NIGHTMARE_BONNIE,
    CHAR_NIGHTMARE_MANGLE,
    HOUR_FRAMES,
    MACT_BUY_DEATH_COIN,
    MACT_CAM_1,
    MACT_CAM_2,
    MACT_COLLECT_COINS,
    MACT_RESET_VENT,
    MACT_SYS_CAMS,
    MACT_SYS_VENTS,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    NIGHT_FRAMES,
    NUM_MAIN_CHARS,
    PRIV_PT_IDX,
)
from ucnrl.sim.public_memory import PublicMemory
from ucnrl.sim.reflex import PlushtrapReflex

OBS_DIM = 148
P_AI, P_DEL = OBS_DIM, OBS_DIM + NUM_MAIN_CHARS            # priv layout: obs, AI / 77, deleted flags, ...
P_PLACT, P_PLGRACE = OBS_DIM + 2 * NUM_MAIN_CHARS + 25, OBS_DIM + 2 * NUM_MAIN_CHARS + 28
PLUSH = (CHAR_NIGHTMARE_BONNIE, CHAR_NIGHTMARE_MANGLE, CHAR_CIRCUS_BABY)  # = PLUSH_CHARS / BUY_PLUSH_ACTIONS order
CAM2, CAM5, CAM6, CAM7 = 1, 4, 5, 6
M0 = 33  # monitor head offset in the 67-logit mask


class MonitorTeacher:
    def __init__(self, n: int, device, minimal: bool = True) -> None:
        """minimal: label only the Death Coin on Foxy, the one look at CAM 06 that tells Funtime Foxy's hour, and the
        showtime holds (the policy keeps its own farming, shopping, vent resets and raise timing). The full teacher
        also farms, shops and parks; overriding a trained policy with it kills most nights in the full roster."""
        self.minimal = minimal
        self.n, self.dev = n, torch.device(device)
        z = lambda dt=torch.bool: torch.zeros(n, dtype=dt, device=self.dev)  # noqa: E731
        self.ftf_hour = torch.full((n,), -1.0, device=self.dev)
        self.bought = torch.zeros((n, 3), dtype=torch.bool, device=self.dev)
        self.pend = torch.full((n,), -1, dtype=torch.long, device=self.dev)
        self.pend_coins = torch.zeros(n, device=self.dev)
        self.pend_age = torch.zeros(n, device=self.dev)
        self.dc_done = z()
        self.mine = z()  # the teacher started this raise: it also parks on CAM 02 and lowers the monitor afterwards

    def reset(self, rows: torch.Tensor) -> None:
        """rows: bool mask of rows that start a new night."""
        self.ftf_hour = torch.where(rows, -1.0, self.ftf_hour)
        self.bought &= ~rows.unsqueeze(1)
        self.pend = torch.where(rows, -1, self.pend)
        self.dc_done &= ~rows
        self.mine &= ~rows

    @torch.no_grad()
    def act(self, obs: torch.Tensor, priv: torch.Tensor, mask: torch.Tensor, sampled: torch.Tensor | None = None) -> torch.Tensor:
        """Teacher labels per row: [:, 0] monitor action (head 9), [:, 1] Freddy mask (head 6, 0 = take it off so the
        monitor can go up); -1 where the teacher has no opinion."""
        n, dev = self.n, self.dev
        m = mask[:, M0:].bool()
        mon_up, mon_down = obs[:, 43] > 0.5, obs[:, 41] > 0.5
        on_c = mon_up & (obs[:, 45] > 0.5)
        cam = obs[:, 48:56].argmax(1)
        coins = (obs[:, 14] * 50.0).round()
        has_dc, dc_used = obs[:, 15] > 0.5, obs[:, 16] > 0.5
        vent_low = obs[:, 18] > 0.5
        frame = obs[:, 0] * NIGHT_FRAMES
        on_ai = lambda c: (priv[:, P_AI + c] > 0.0) & (priv[:, P_DEL + c] < 0.5)  # noqa: E731
        fox_on, ftf_on = on_ai(CHAR_FOXY), on_ai(CHAR_FUNTIME_FOXY)
        pl_ai = torch.stack([(priv[:, P_AI + c] * 77.0).round() * (priv[:, P_DEL + c] < 0.5) for c in PLUSH], 1)
        price = torch.div(pl_ai, 10, rounding_mode="floor") * 5 + 10
        unsafe = ((priv[:, P_PLACT:P_PLACT + 3] > 0.5) & (priv[:, P_PLGRACE:P_PLGRACE + 3] <= 0.0)).any(1)
        pt_out = priv[:, PRIV_PT_IDX] > 0.0  # Plushtrap out: the policy handles CAM 06 itself

        # Purchases: a click is confirmed when the coin count drops within a few frames (input delay + glide)
        self.pend_age += 1
        hit = (self.pend >= 0) & (coins < self.pend_coins)
        for k in range(3):
            self.bought[:, k] |= hit & (self.pend == k)
        self.dc_done |= hit & (self.pend == 3)
        self.pend = torch.where(hit | (self.pend_age > 8), -1, self.pend)
        # on the shop screen a roster plushie whose button is off while affordable is already bought (only when the
        # cursor isn't gliding, which hides every other button, and no overlay hides the screen)
        gliding = ~(m[:, MACT_SYS_VENTS] & m[:, MACT_SYS_CAMS])
        overlay = (obs[:, 96] > 0.5) | (obs[:, 97] > 0.5) | (obs[:, 83] > 0.5)
        on_shop = on_c & (cam == CAM7) & (~gliding) & (~overlay)
        for k, a_id in enumerate(BUY_PLUSH_ACTIONS):
            self.bought[:, k] |= on_shop & (pl_ai[:, k] > 0) & (coins >= price[:, k]) & (~m[:, a_id])
        need_pl = (pl_ai > 0) & (~self.bought)
        dc_wanted = fox_on & (~has_dc) & (~dc_used)
        # Funtime Foxy's showtime hour, read off CAM 06
        self.ftf_hour = torch.where(on_c & (cam == CAM6) & ftf_on, (obs[:, 118] * 6.0).round(), self.ftf_hour)

        want = torch.full((n,), -1, dtype=torch.long, device=dev)
        to_go = self.ftf_hour * HOUR_FRAMES - frame
        showtime = ftf_on & (self.ftf_hour > 0) & (to_go <= 120) & (to_go >= -3)
        want = torch.where(showtime, CAM6, want)
        # Funtime Foxy's hour first: one look at CAM 06 tells it (missing a showtime is a certain death)
        free = (want < 0) & (~unsafe)
        learn = free & ftf_on & (self.ftf_hour < 0)
        want = torch.where(learn, CAM6, want)
        free = (want < 0) & (~unsafe)
        use_dc = free & has_dc & fox_on
        want = torch.where(use_dc, CAM5, want)
        free = (want < 0) & (~unsafe) & (not self.minimal)
        shop = free & ((need_pl & (coins.unsqueeze(1) >= price)).any(1) | (dc_wanted & (~need_pl.any(1)) & (coins >= 10)))
        want = torch.where(shop, CAM7, want)
        free = (want < 0) & (~unsafe)
        # farm only well clear of the next showtime (it needs the monitor up for a while)
        clear_of_show = (~ftf_on) | (self.ftf_hour < 0) | (to_go > 600) | (to_go < -3)
        farm = free & (need_pl.any(1) | dc_wanted) & clear_of_show & (not self.minimal)

        act = torch.full((n,), -1, dtype=torch.long, device=dev)
        task = (want >= 0) | farm | (vent_low & (not self.minimal))
        # don't raise into a visible office threat the policy has to answer first: a standing Nightmare BB kills on the
        # raise (#409/#410), Toy Bonnie / Toy Chica / Withered Bonnie / Golden Freddy need the mask (monitor down)
        office_threat = (obs[:, 87] > 0.5) | (obs[:, 61] > 0.5) | (obs[:, 63] > 0.5) | (obs[:, 65] > 0.5) | (obs[:, 66] > 0.5)
        act = torch.where(mon_down & task & (~office_threat) & m[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, act)
        # the monitor can't go up while the mask is on or animating (#92-#97): take it off first
        mask_lbl = torch.where(mon_down & task & (~office_threat), 0, -1)
        # monitor up: get onto the camera system, then the wanted camera
        need_tab = mon_up & task & (obs[:, 45] < 0.5)
        act = torch.where(need_tab & m[:, MACT_SYS_CAMS], MACT_SYS_CAMS, act)
        cam_act = MACT_CAM_1 + want.clamp(min=0)
        go = on_c & (want >= 0) & (cam != want)
        act = torch.where(go & m.gather(1, cam_act.unsqueeze(1)).squeeze(1), cam_act, act)
        at = on_c & (want >= 0) & (cam == want)
        act = torch.where(at & (want == CAM5) & m[:, MACT_USE_DEATH_COIN], MACT_USE_DEATH_COIN, act)
        act = torch.where(at & (want == CAM6), 0, act)  # hold CAM 06 through the hour change (MACT_NOOP)
        for k, a_id in enumerate(BUY_PLUSH_ACTIONS):
            b = at & (want == CAM7) & m[:, a_id] & (act < 0) & need_pl[:, k] & (self.pend < 0)
            act = torch.where(b, a_id, act)
            self.pend = torch.where(b, k, self.pend)
            self.pend_coins = torch.where(b, coins, self.pend_coins)
            self.pend_age = torch.where(b, 0.0, self.pend_age)
        bdc = at & (want == CAM7) & dc_wanted & (~need_pl.any(1)) & m[:, MACT_BUY_DEATH_COIN] & (act < 0) & (self.pend < 0)
        act = torch.where(bdc, MACT_BUY_DEATH_COIN, act)
        self.pend = torch.where(bdc, 3, self.pend)
        self.pend_coins = torch.where(bdc, coins, self.pend_coins)
        self.pend_age = torch.where(bdc, 0.0, self.pend_age)
        # farming: pick up a visible coin, else switch between CAM 01 and CAM 03 to re-roll the spots (#660)
        fa = on_c & farm & (act < 0)
        act = torch.where(fa & m[:, MACT_COLLECT_COINS], MACT_COLLECT_COINS, act)
        nxt = torch.where(cam == 0, MACT_CAM_1 + 2, MACT_CAM_1)
        act = torch.where(fa & (act < 0) & m.gather(1, nxt.unsqueeze(1)).squeeze(1), nxt, act)
        # ventilation warning: reset it while up
        if not self.minimal:
            act = torch.where(mon_up & vent_low & m[:, MACT_RESET_VENT] & (want != CAM6), MACT_RESET_VENT, act)
        # nothing to do with the monitor up: park on CAM 02 and lower it (abstain while Plushtrap is out). The camera
        # stays where it was left, and raising off CAM 02 during a plushie's stall kills (#997-#1002). In minimal mode
        # only after a raise the teacher asked for.
        self.mine = (self.mine | (mon_up & (want >= 0))) & (~mon_down)
        idle = mon_up & (~task) & (~pt_out) & (act < 0) & (self.mine if self.minimal else torch.ones_like(self.mine))
        act = torch.where(idle & on_c & (cam != CAM2) & m[:, MACT_CAM_2], MACT_CAM_2, act)
        act = torch.where(idle & on_c & (cam == CAM2) & m[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, act)
        # Plushtrap out: only the showtime hold (also on CAM 06) is labelled; the policy runs the watch itself
        act = torch.where(pt_out & (~showtime), -1, act)
        mask_lbl = torch.where(pt_out & (~showtime), -1, mask_lbl)
        # never label an action the mask forbids
        legal = m.gather(1, act.clamp(min=0).unsqueeze(1)).squeeze(1)
        act = torch.where((act >= 0) & legal, act, -1)
        return torch.stack([act, mask_lbl], dim=1)


class Cam5CheckTeacher:
    """One short CAM 05 look per night, attached to a raise the policy itself asked for (docs/FOXY_REVIEW.md §4D/E:
    +5.4 pp on 50/20 and +9.0 pp on S7d as an assisted override, replicated on two snapshots).

    Eligible once per night, 0:38-0:58, when the policy samples "raise the monitor" while: Foxy's figurine is on the
    desk, the Death Coin is spent, Plushtrap's scared-off pose (obs 120) has been seen this night, no visible office
    threat / ad / Bonnie scramble, no mask request, and the camera system is selected on a camera other than CAM 03/05.
    Only the camera choices after that raise are labelled: CAM 05, then back to CAM 02. Everything comes from the
    actor's own observations; the policy's sampled actions stay on-policy (labels feed an auxiliary loss only).
    """

    WINDOW = (2280, 3480)

    def __init__(self, n: int, device) -> None:
        self.n, self.dev = n, torch.device(device)
        self.banish_seen = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.started = torch.zeros(n, dtype=torch.bool, device=self.dev)
        self.phase = torch.zeros(n, dtype=torch.long, device=self.dev)  # 0 idle, 1 wait for up, 2 go CAM 05, 3 back to CAM 02
        self.timer = torch.zeros(n, dtype=torch.long, device=self.dev)
        self.started_count = 0

    def reset(self, rows: torch.Tensor) -> None:
        """rows: bool mask of rows that start a new night (or whose history is unknown: they abstain until reset)."""
        self.banish_seen &= ~rows
        self.started &= ~rows
        self.phase = torch.where(rows, 0, self.phase)
        self.timer = torch.where(rows, 0, self.timer)

    @torch.no_grad()
    def act(self, obs: torch.Tensor, priv: torch.Tensor, mask: torch.Tensor, sampled: torch.Tensor | None = None) -> torch.Tensor:
        n, dev = self.n, self.dev
        m = mask[:, M0:].bool()
        frame = obs[:, 0] * NIGHT_FRAMES
        up, down = obs[:, 43] > 0.5, obs[:, 41] > 0.5
        on_cams = up & (obs[:, 45] > 0.5)
        cam = obs[:, 48:56].argmax(1)
        self.banish_seen |= obs[:, 120] > 0.5
        lbl = torch.full((n,), -1, dtype=torch.long, device=dev)
        if sampled is not None:
            clear = obs[:, [61, 63, 65, 66, 87, 96, 34]].sum(1) == 0
            start = ((~self.started) & (frame >= self.WINDOW[0]) & (frame <= self.WINDOW[1]) & clear & self.banish_seen
                     & down & m[:, MACT_TOGGLE_MON] & (sampled[:, 9] == MACT_TOGGLE_MON) & (sampled[:, 6] == 0)
                     & (obs[:, 59] > 0.5) & (obs[:, 16] > 0.5) & (obs[:, 45] > 0.5) & (obs[:, 50] < 0.5) & (obs[:, 52] < 0.5))
            self.started |= start
            self.started_count += int(start.sum())
            self.phase = torch.where(start, 1, self.phase)
            self.timer = torch.where(start, 0, self.timer)
        self.timer = torch.where(self.phase > 0, self.timer + 1, self.timer)
        # phase 1 -> 2 once the monitor is fully up
        self.phase = torch.where((self.phase == 1) & up, 2, self.phase)
        # phase 2: CAM 05 (cameras tab first if needed); seen on CAM 05 -> phase 3
        self.phase = torch.where((self.phase == 2) & on_cams & (cam == CAM5), 3, self.phase)
        p2 = self.phase == 2
        lbl = torch.where(p2 & up & (obs[:, 45] < 0.5) & m[:, MACT_SYS_CAMS], MACT_SYS_CAMS, lbl)
        lbl = torch.where(p2 & on_cams & (cam != CAM5) & m[:, MACT_CAM_1 + CAM5], MACT_CAM_1 + CAM5, lbl)
        # phase 3: back to CAM 02, then release
        done = (self.phase == 3) & on_cams & (cam == CAM2)
        p3 = (self.phase == 3) & (~done)
        lbl = torch.where(p3 & on_cams & m[:, MACT_CAM_2], MACT_CAM_2, lbl)
        # abort: monitor went down mid-job, or the job took too long; done: released
        abort = ((self.phase >= 2) & down) | (self.timer > 45)
        self.phase = torch.where(done | abort, 0, self.phase)
        return torch.stack([lbl, torch.full_like(lbl, -1)], dim=1)


class PolicyTeacher:
    """A trained policy plays beside the learner: at every step it says what it would do in the learner's night, in all heads. The fixed routines
    it was trained with (sim/reflex.py) speak through it if ``script``, for a learner that has to do without them.

    ``perfect``: it sees and hears everything at once and without error, as the simulator has it. A learner that has to wait for its eyes can't take over
    such habits (v54_teach, 2026-12-25: 39 -> 8 % wins). Otherwise it knows what the learner knows. It says nothing (-1) about a night it hasn't
    seen from the first frame."""

    sees_all = True

    def __init__(self, path: str, n: int, device, script: bool = False, flip_light: bool = False, perfect: bool = False) -> None:
        ck = torch.load(path, map_location=device, weights_only=False)
        cf = ck.get("cfg") or {}
        self.flip_light = flip_light and not cf.get("flip_light", False)
        self.reflex = PlushtrapReflex(n, device, *(cf.get(k, False) for k in ("late_pause", "foxy_look", "see_model", "fetch_coin", "foxy_glimpse", "foxy_flips"))) \
            if script and cf.get("pt_reflex") else None
        self.policy = policy_from_state_dict(ck["policy"], device).eval().requires_grad_(False)
        self.policy.prepare()
        self.perfect = perfect
        self.mem = PublicMemory(n, device, version=self.policy.mem_version) if perfect else None
        self.h = self.policy.init_hidden(n, device)[0]
        self.valid = torch.zeros(n, dtype=torch.bool, device=device)
        self.new = torch.ones(n, dtype=torch.bool, device=device)

    @property
    def owners(self) -> list:
        """What holds tensors between steps (for StepGraph)."""
        return [o for o in (self, self.mem, self.reflex) if o is not None]

    @torch.no_grad()
    def reset(self, rows: torch.Tensor) -> None:
        """These rows were given another night from outside."""
        self.valid = self.valid & ~rows

    @torch.no_grad()
    def act(self, obs: torch.Tensor, true_obs: torch.Tensor, mask: torch.Tensor, prev: torch.Tensor) -> torch.Tensor:
        """``obs``: the learner's, ``true_obs``: [n, 148] before eyes and ears, ``mask``: what the learner may do, ``prev``: what he did last -> [n, heads]."""
        # (the features of an older memory revision are the first ones of every later one)
        obs = torch.cat([true_obs, self.mem.features()], 1) if self.perfect else obs[:, : self.policy.obs_dim]
        if self.reflex is not None:
            mask = self.reflex.restrict(obs, mask)
        acts, self.h = self.policy.act_only(obs, mask, prev, self.h, prev_done=self.new)
        if self.flip_light:  # it learned while the light did nothing in flips, and holds it there: on a slumped Nightmare BB that is death now
            acts = torch.cat([acts[:, :7], torch.where(obs[:, 41:42] > 0.5, acts[:, 7:8], 0), acts[:, 8:]], 1)
        return torch.where(self.valid.unsqueeze(1), acts, -1)

    @torch.no_grad()
    def observe(self, true_obs: torch.Tensor, cmds: torch.Tensor, info: dict, done: torch.Tensor) -> None:
        if self.mem is not None:
            self.mem.reset(done)
            self.mem.observe(true_obs, cmds, 1, landed=info["landed_click"], busy=info["mouse_busy"])
        if self.reflex is not None:
            self.reflex.advance(done)
        self.valid, self.new = self.valid | done, done
