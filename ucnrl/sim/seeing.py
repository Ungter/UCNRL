"""What the eyes make of the picture (perception/live.py), for training: a few frames late, with gaps, sometimes wrong.

Like hearing.py, for what can only be seen. The table comes from what the live player was told in nights he played, beside the game's memory
(tools/probes/eye_errors.py). Only the actor gets this; the critic keeps the truth.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, Optional

import torch

from ucnrl.sim.constants import (
    HELPY_FROM,
    MACT_CLICK_GUITAR,
    MACT_COLLECT_COINS,
    NIGHT_FRAMES,
    SCROLL_MAX,
    NUM_ACTION_HEADS,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_CLICK_PARROT,
    OFF_DISMISS_EL_CHIP,
    OFF_MUTE_PHONE,
    OFF_OMC_CATCH,
    OFF_PAY_ROCKSTAR_FREDDY,
    OFF_SHOCK_SCRAP_BABY,
    OFF_TYPE_LOL,
)

COINS, AIR, DESK, FIGURINE, PBB, NBB, DARK = 14, 17, 41, 59, 83, 87, 106
AIR_SHOWN = 200.0  # below so much air (of 500, 1 every 6 frames) the picture darkens, and the observation says how far
# The simulator has Rockstar Freddy and the crate in its observations under the raised screen as well, where they begin nine times of ten, and there the player can't be told of them: he was on 4
# and 0 % of the loops, at the free desk on 86 and 95 (sessions 111 to 115). Every other sight begins where it can be seen
ROCKSTAR_FREDDY, CRATE = 90, 98
CLICK_HEADS = 8  # from this one on (office, monitor) an action is a click or a key press, before it a switch position


def hidden(slots: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """[n, slots] what can't be made out although the simulator shows it: Foxy's figurine in RXQ's darkness."""
    return (obs[:, DARK] > 0.5).unsqueeze(1) & (slots == FIGURINE)


def beneath(slots: torch.Tensor, obs: torch.Tensor) -> torch.Tensor:
    """[n, slots] what the screen covers although the simulator shows it."""
    return (obs[:, DESK] < 0.5).unsqueeze(1) & ((slots == ROCKSTAR_FREDDY) | (slots == CRATE))


TABLE = Path(__file__).with_name("eye_errors.json")
# What can be clicked only if it is seen: observation slot -> action logit (office head from 20, monitor head from 33)
_LOL, _BONNET, _PARROT, _HELPY = 20 + OFF_TYPE_LOL, 20 + OFF_CLICK_BONNET, 20 + OFF_CLICK_PARROT, 20 + OFF_CLICK_HELPY
CLICKS: Dict[int, int] = {88: 20 + OFF_OMC_CATCH, 89: 20 + OFF_CLICK_HELPY, 90: 20 + OFF_PAY_ROCKSTAR_FREDDY, 96: 20 + OFF_DISMISS_EL_CHIP,
                          99: 20 + OFF_SHOCK_SCRAP_BABY, 101: 20 + OFF_MUTE_PHONE, 110: _LOL,
                          121: 33 + MACT_COLLECT_COINS, 122: 33 + MACT_CLICK_GUITAR}


class SeeingModel:
    """``table``: slot -> [delay from, to (frames from the first one in which it could be seen to the player), share of sights not noticed at first, chance per frame to lose sight,
    mean gap (frames), false alarms per frame, their mean length (frames), their value, frames for which it is still told when it has gone]."""

    COINS_LATE = (1.0, 4.0)  # frames until a new coin count is read (851 of them, sessions 111 and 112: 1 / 2 / 3, 10 / 50 / 90 %)
    # The game steps twice in a row while it draws, most of all with the screen up in a night's first seconds: the player gets no say in
    # the second step (share of steps, live sessions 28-33)
    STUTTER, STUTTER_START, START = 0.02, 0.23, 480
    RETRY = 15.0  # who isn't noticed at first is noticed later, after so many more frames on average (Nightmare BB, 100 recorded sights)

    # Live 78 of 573 visits of the toys were told of more than 50 frames after they had come into sight, or not at all before the mask sent them away (sessions 103 to
    # 112). When the others would have been told isn't known: evenly between 50 and 170 frames, the same for both
    TOYS, TOYS_LATE, TOYS_TAIL = (61, 63), 0.14, (50.0, 170.0)

    # Without air the picture goes black. What is on the screen is told of down to 15 of air nearly as always (52 nights, sessions 111 to 115), and no more when it is gone; where in between is
    # drawn for every cue anew. New sights are noticed in the dark, too: El Chip's ad was skipped after 3 to 9 loops on all six times that it came at 35 to 58 of air (sessions 108 to 116), as
    # fast as ever. With nothing new below 45 the ad at 120 s hid the call of the same tick at AI 45, where the air is renewed as late as it goes, and the network lost 17 points there
    BLACK, DIM, NEW = 0.5, 15.0, 1.0
    HEARD = (61, 63, 84, 88, 90, 97, 101, 109, 110)

    FADE_IN = 125  # frames until the night's picture is bright enough for the numbers, and frames of Phantom BB's scare over them
    SCARED = 50

    def __init__(self, n: int, device, table: Optional[Dict[int, list]] = None, rough: bool = False) -> None:
        dev = torch.device(device)
        table = table or {int(k): v for k, v in json.loads(TABLE.read_text(encoding="utf-8"))["slots"].items()}
        self.slots = torch.tensor(list(table), device=dev)
        cols = torch.tensor([[float(q) for q in v] for v in table.values()], device=dev).T
        self.lo, self.hi, self.p_miss, self.p_gap, self.gap_len, self.p_false, self.false_len, self.value, self.tail = cols
        self.toys = torch.tensor([int(k) in self.TOYS for k in table], device=dev)
        if rough:  # (SimConfig.stir)
            self.p_false, self.false_len = self.p_false.clamp(min=2e-4), self.false_len.clamp(min=6.0)
        self.scare_col = list(table).index(PBB) if PBB in table else -1
        known = [(list(table).index(s), a) for s, a in CLICKS.items() if s in table]
        self.click_col = torch.tensor([c for c, _ in known], device=dev, dtype=torch.long)
        self.click_act = torch.tensor([a for _, a in known], device=dev, dtype=torch.long)
        z = lambda dt=torch.float32: torch.zeros((n, len(table)), dtype=dt, device=dev)  # noqa: E731
        self.age, self.delay, self.missed, self.gap, self.wrong = z(), z(), z(torch.bool), z(), z()
        self.shown, self.last, self.stays = z(), z(), z()  # what is told; what was last told rightly, and for how many frames that is still told
        self.coins, self.coins_t = torch.zeros(n, device=dev), torch.zeros(n, device=dev)  # the coin count as last read; frames it has been wrong
        self.coins_wait = torch.full((n,), self.COINS_LATE[1], device=dev)
        self.skip = torch.zeros(n, dtype=torch.bool, device=dev)
        self.held = torch.zeros((n, NUM_ACTION_HEADS), dtype=torch.int64, device=dev)
        self.covered = torch.zeros(n, dtype=torch.bool, device=dev)
        self.heard = torch.isin(self.slots, torch.tensor(self.HEARD, device=dev)).unsqueeze(0)
        self.fades, self.black = torch.full((n, len(table)), self.BLACK, device=dev), torch.zeros(n, dtype=torch.bool, device=dev)

    @torch.no_grad()
    def step(self, obs: torch.Tensor, new_night: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The simulator's observations after a frame -> what the actor gets. ``new_night``: rows that show a night's first frame."""
        if new_night is not None:
            keep = (~new_night).float().unsqueeze(1)
            self.age, self.gap, self.wrong, self.stays = self.age * keep, self.gap * keep, self.wrong * keep, self.stays * keep
            self.held = self.held * (~new_night).unsqueeze(1)
            self.coins, self.coins_t = torch.where(new_night, obs[:, COINS].float(), self.coins), self.coins_t * (~new_night)
        start_up = (obs[:, 0] * NIGHT_FRAMES < self.START) & (obs[:, 41] < 0.5)
        self.skip = torch.rand(len(obs), device=obs.device) < torch.where(start_up, self.STUTTER_START, self.STUTTER)
        x = obs.index_select(1, self.slots).float()
        on = x > 0.02
        under = beneath(self.slots, obs)
        air = ((1.0 - obs[:, AIR].float()) * AIR_SHOWN).unsqueeze(1)
        on = on & ~((hidden(self.slots, obs) | ((air < self.NEW) & ~self.heard)) & (self.shown <= 0.0)) & ~under  # who was noticed before stays noticed in the dark, but not under the screen
        r = torch.rand((6, *x.shape), device=x.device)
        length = -torch.log(r[4].clamp(min=1e-6))  # exponential, mean 1
        self.fades = torch.where(air >= AIR_SHOWN, self.BLACK + r[4] * (self.DIM - self.BLACK), self.fades)
        on, self.black = on & ((air > self.fades) | self.heard), air[:, 0] < self.BLACK
        start = on & (self.age < 0.5)
        self.delay = torch.where(start, self.lo + r[0] * (self.hi - self.lo), self.delay)
        self.missed = torch.where(start, r[1] < self.p_miss, self.missed & ((r[5] >= 1.0 / self.RETRY) | (self.slots == PBB)))  # (Phantom BB's scare never is: 104 of 104)
        # (the top of the same draw whose bottom says who isn't noticed at first: nobody is both, and every other cue keeps its random numbers)
        tail = (r[1] - (1.0 - self.TOYS_LATE)) / self.TOYS_LATE
        self.delay = torch.where(start & self.toys & (tail >= 0.0), self.TOYS_TAIL[0] + tail * (self.TOYS_TAIL[1] - self.TOYS_TAIL[0]), self.delay)
        self.age = torch.where(on, self.age + 1.0, 0.0)
        noticed = on & (self.age > self.delay) & (~self.missed)
        self.gap = torch.where(noticed & (self.gap <= 0.0) & (r[2] < self.p_gap), 1.0 + length * self.gap_len, (self.gap - 1.0).clamp(min=0.0))
        self.wrong = torch.where((~on) & (self.wrong <= 0.0) & (r[3] < self.p_false), 1.0 + length * self.false_len, (self.wrong - 1.0).clamp(min=0.0))
        off = (obs[:, COINS] - self.coins).abs() > 1e-4
        self.coins_wait = torch.where(off & (self.coins_t < 0.5), self.COINS_LATE[0] + r[0, :, 0] * (self.COINS_LATE[1] - self.COINS_LATE[0]), self.coins_wait)
        self.coins_t = torch.where(off, self.coins_t + 1.0, 0.0)
        dark = (obs[:, 0] * NIGHT_FRAMES < self.FADE_IN) | self.black
        if self.scare_col >= 0:
            dark = dark | (on[:, self.scare_col] & (self.age[:, self.scare_col] < self.SCARED))
        self.coins = torch.where((self.coins_t > self.coins_wait) & ~dark, obs[:, COINS].float(), self.coins)
        seen = noticed & (self.gap <= 0.0)
        self.last = torch.where(seen, x, self.last)
        self.stays = torch.where(seen, self.tail + 1.0, (self.stays - 1.0).clamp(min=0.0)) * ~under
        self.shown = torch.where(seen, x, torch.where((~on) & (self.stays > 0.0), self.last, torch.where((~on) & (self.wrong > 0.0) & ~under, self.value, 0.0)))
        return self.now(obs)

    @torch.no_grad()
    def hand(self, actions: torch.Tensor) -> torch.Tensor:
        """The commands that reach the game: in a step without a say the switches stay as they are and nothing is clicked or pressed."""
        out = torch.where(self.skip.unsqueeze(1), self.held, actions)
        self.held = torch.cat([out[:, :CLICK_HEADS], torch.zeros_like(out[:, CLICK_HEADS:])], dim=1)
        return out

    @torch.no_grad()
    def now(self, obs: torch.Tensor) -> torch.Tensor:
        """The same frame again."""
        out = obs.index_copy(1, self.slots, self.shown.to(obs.dtype))
        out[:, COINS] = self.coins.to(obs.dtype)
        return out

    @torch.no_grad()
    def clicks(self, obs: torch.Tensor, mask: torch.Tensor, helpy: Optional[torch.Tensor] = None, falling: bool = False,
               fish: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The action mask without the clicks on things that are there but were not noticed. ``obs``: before the eyes, after the ears. While a picture
        covers the screen every such click is legal and shows only that (see reflex.py). ``helpy``: rows that know he sits
        there without seeing him (PublicMemory.helpy_due); ``falling``: also while the screen goes down (SimConfig.fall_acts).
        ``fish``: rows in which C is legal without seeing Old Man Consequences' fish (PublicMemory.fish_due)."""
        covered = mask[:, _LOL] & (obs[:, 110] < 0.5)
        ok = mask.index_select(1, self.click_act) & ((self.shown.index_select(1, self.click_col) > 0.0) | covered.unsqueeze(1))
        out = mask.index_copy(1, self.click_act, ok)
        # Bonnet is heard, not seen (``obs`` comes from the ears). His click was legal whenever he was there: the policy learned to lean on it
        # without having heard him, and live he ended 3 of 24 nights that way. The parrot is never clicked live.
        out[:, _BONNET] = mask[:, _BONNET] & ((obs[:, 108] > 0.5) | covered)
        out[:, _PARROT] = False
        if fish is not None:
            out[:, 20 + OFF_OMC_CATCH] = out[:, 20 + OFF_OMC_CATCH] | (fish & (obs[:, 10] < 0.5))
        # (the call is heard, but his button hangs somewhere else every time)
        out[:, 20 + OFF_MUTE_PHONE] = out[:, 20 + OFF_MUTE_PHONE] & ~self.black
        if helpy is not None:
            open_desk = ((obs[:, 41] > 0.5) | ((obs[:, 44] > 0.5) & falling)) & (obs[:, 147] * SCROLL_MAX >= HELPY_FROM) & (obs[:, 10] < 0.5)
            out[:, _HELPY] = out[:, _HELPY] | (helpy & open_desk)
        return out
