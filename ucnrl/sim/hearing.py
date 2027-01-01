"""What the ears make of the sounds (perception/sounds.py), for training: late, sometimes not at all, rarely wrong.

The simulator gives every audible slot from its first to its last frame. The matched filters need a part of the sample first, and
the game's rules only say later that somebody is gone. The figures are from 14 recorded nights (35 minutes, 2026-12-24), those of Ballora,
Afton, Ennard, Molten Freddy, XOR and Bonnet from what the live player was told in sessions 101 to 112 (51 to 468 visits of each);
all looked at again in sessions 111 to 115 (52 nights, 2027-01-01).
Only the actor gets this; the critic keeps the truth.
"""

from __future__ import annotations

from typing import Optional

import torch

# slot: (frames until it is heard, from - to, share never heard, frames it lasts longer: at least 1, with 0 it would never be heard)
EARS = {
    69: (60, 95, 0.03, 6), 70: (75, 100, 0.02, 6),    # Nightmare Fredbear's, Nightmare's laugh
    # Ballora comes nine times a night, at AI 70 on each of her 19 ticks, so a miss in fifty would end one night in six or three; the ears missed none
    # of 179 (twice they named the wrong side first: sounds.py corrects that now)
    71: (21, 30, 0.0005, 3), 72: (22, 30, 0.0005, 3),  # Ballora, left and right
    73: (20, 24, 0.005, 11),                          # Afton
    75: (38, 43, 0.06, 3), 76: (57, 62, 0.12, 3),     # Ennard, Molten Freddy: 7 of 134 and 16 of 146 visits never heard
    77: (75, 90, 0.02, 12), 81: (15, 26, 0.02, 12),   # Mangle, Phantom Mangle
    95: (25, 280, 0.05, 130),                         # Music Man: the time between his cymbals (only 19 times)
    105: (30, 36, 0.02, 11), 108: (22, 28, 0.02, 25),  # XOR, Bonnet: both can be seen, but the ears are better at it
    # He is told of until his nose has been heard, 25 frames behind the click that sends him away (62 times, sessions 111 to 115).
    # Bonnet: 2 of 100 recorded visits not heard since a faint voice counts on his 5 s tick (sessions 33-40, 2026-12-25); both were silent
    # That a call goes on after its button has gone (102) is never told: live the ears believed it for 20 s after every muted call
    102: (0, 1, 1.0, 0), 103: (0, 1, 1.0, 0),         # Chica's pots are too quiet at the desk
    104: (158, 176, 0.05, 1),                         # the music box has run out 160 to 174 frames before (12 times)
}
FALSE = {71: (0.15 / 3600.0, 0.25), 72: (0.15 / 3600.0, 0.25),  # wrongly heard: per frame, and the value; Ballora's approaches on a side
         77: (1.0 / 1200.0, 1.0)}  # Mangle in the room (9 times in the 255 s of a night at 50/70, 2026-12-26)


class HearingModel:
    def __init__(self, n: int, device) -> None:
        dev = torch.device(device)
        self.slots = torch.tensor(list(EARS), device=dev)
        lo, hi, miss, tail = (torch.tensor([float(v[i]) for v in EARS.values()], device=dev) for i in range(4))
        self.lo, self.span, self.p_miss, self.length = lo, hi - lo, miss, tail
        self.p_false, self.value = (torch.tensor([float(FALSE.get(k, (0.0, 0.25))[i]) for k in EARS], device=dev) for i in range(2))
        z = lambda dt=torch.float32: torch.zeros((n, len(EARS)), dtype=dt, device=dev)  # noqa: E731
        self.age, self.delay, self.missed, self.tail, self.last, self.wrong = z(), z(), z(torch.bool), z(), z(), z()

    @torch.no_grad()
    def step(self, obs: torch.Tensor, new_night: Optional[torch.Tensor] = None) -> torch.Tensor:
        """The simulator's observations after a frame -> what the actor gets. ``new_night``: rows that show a night's first frame."""
        if new_night is not None:
            keep = (~new_night).float().unsqueeze(1)
            self.age, self.tail, self.wrong = self.age * keep, self.tail * keep, self.wrong * keep
        x = obs.index_select(1, self.slots)
        on = x > 0.02
        start = on & (self.age < 0.5)
        r = torch.rand((3, *x.shape), device=x.device)
        self.delay = torch.where(start, self.lo + r[0] * self.span, self.delay)
        self.missed = torch.where(start, r[1] < self.p_miss, self.missed)
        self.age = torch.where(on, self.age + 1.0, 0.0)
        heard = on & (self.age > self.delay) & (~self.missed)
        self.tail = torch.where(heard, self.length, (self.tail - 1.0).clamp(min=0.0))
        self.last = torch.where(heard, x, self.last)
        self.wrong = torch.where((r[2] < self.p_false) & (~on), 20.0 + 40.0 * r[0], (self.wrong - 1.0).clamp(min=0.0))
        return self.now(obs)

    @torch.no_grad()
    def now(self, obs: torch.Tensor) -> torch.Tensor:
        """The same frame again."""
        v = torch.where(self.tail > 0.0, self.last, torch.where(self.wrong > 0.0, self.value, 0.0))
        return obs.index_copy(1, self.slots, v.to(obs.dtype))
