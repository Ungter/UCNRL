"""Practice from the middle of the night.

At high AI levels most nights end within the first minute, so a learner that always starts at 12 AM hardly ever sees 3 AM. The bank puts
nights aside while they are being played (the simulator's state, the memory, ears and eyes, the network's own memory) and lets some
of the rows take one up again instead of the night they have just begun. The random numbers and the AI levels stay the row's own: a
night reached at AI 40 goes on at 70 in a row that plays 70. Every part of the night is so practised at every level from the first
hour of training on; what counts as a win is still a night played from its start (``fresh``).
"""

from __future__ import annotations

from typing import Dict, List, Sequence, Tuple

import torch

from ucnrl.sim.constants import NIGHT_FRAMES
from ucnrl.sim.public_memory import SIM_OBS_DIM, V7_FROM
from ucnrl.train.step_graph import step_owners

OWN = {"rows", "ai", "guide"}  # attributes that belong to the row, not to the night


class StateBank:
    BIN = 600  # frames: nights are kept apart by the 10 s of the clock they were put aside in

    def __init__(self, env, state: Dict[str, torch.Tensor], per_bin: int = 256, tries: int = 6, owners: Sequence[object] = ()) -> None:
        self.env, self.N, self.per, self.tries = env, env.N, per_bin, tries
        self.envs = getattr(env, "envs", None) or [env]
        self.bounds = getattr(env, "bounds", None) or [(0, env.N)]
        self.bins = NIGHT_FRAMES // self.BIN
        self.slots = self.bins * per_bin
        dev = state["obs"].device
        self.sim = torch.zeros((self.slots, self.envs[0].state_size), dtype=torch.uint8, device=dev)
        self.keys = [k for k, v in state.items() if v.ndim and v.shape[0] == self.N]
        self.kept = {k: torch.zeros((self.slots, *state[k].shape[1:]), dtype=state[k].dtype, device=dev) for k in self.keys}
        self.parts: List[Tuple[object, str, int, torch.Tensor]] = []
        for o in [*step_owners(env)[0], *owners]:
            for name, t in vars(o).items():
                if not isinstance(t, torch.Tensor) or name in OWN or self.N not in t.shape:
                    continue
                dim = list(t.shape).index(self.N)
                shape = list(t.shape)
                shape[dim] = self.slots
                self.parts.append((o, name, dim, torch.zeros(shape, dtype=t.dtype, device=dev)))
        self.count = torch.zeros(self.bins, dtype=torch.long)  # nights put aside so far, per bin
        self.level = torch.zeros(self.slots, dtype=torch.long)
        self.fresh = torch.ones(self.N, dtype=torch.bool, device=dev)  # rows whose night began at 12 AM

    def _sim(self, rows: torch.Tensor, slots: torch.Tensor, load: bool) -> None:
        for e, (a, b) in zip(self.envs, self.bounds):
            m = (rows >= a) & (rows < b) if len(self.envs) > 1 else slice(None)
            e.bank(self.sim, rows[m] - a, slots[m], load)

    @torch.no_grad()
    def put(self, state: Dict[str, torch.Tensor], levels: torch.Tensor, most: int = 24) -> None:
        """Put up to ``most`` nights per bin aside; the oldest ones in the bank make room."""
        frame = (state["obs"][:, 0].float() * NIGHT_FRAMES).round().long()
        frame, done = torch.stack([frame, state["done"].long()]).cpu()
        of = torch.div(frame, self.BIN, rounding_mode="floor").clamp(max=self.bins - 1)
        rows, slots = [], []
        for b in range(self.bins):
            r = torch.nonzero((of == b) & (done == 0) & (frame >= 240)).flatten()
            r = r[torch.randperm(len(r))[:most]]
            rows.append(r)
            slots.append(b * self.per + (self.count[b] + torch.arange(len(r))) % self.per)
            self.count[b] += len(r)
        r, s = torch.cat(rows), torch.cat(slots)
        if not len(r):
            return
        self.level[s] = levels.cpu().long()[r]
        r, s = r.to(self.sim.device), s.to(self.sim.device)
        self._sim(r, s, load=False)
        for k in self.keys:
            self.kept[k][s] = state[k][r]
        for o, name, dim, store in self.parts:
            store.index_copy_(dim, s, getattr(o, name).index_select(dim, r))

    @torch.no_grad()
    def take(self, state: Dict[str, torch.Tensor], levels: torch.Tensor, share: float, younger: int) -> int:
        """``share`` of the rows whose night began less than ``younger`` frames ago take up one from the bank instead, from any part of the
        night alike, and of a few drawn the one that was played nearest to the row's own level. Changes ``state`` and the owners in place."""
        have = torch.nonzero(self.count > 0).flatten()
        if not len(have):
            return 0
        frame = (state["obs"][:, 0].float() * NIGHT_FRAMES).round()
        ok = (frame < younger) & self.fresh & (torch.rand(self.N, device=frame.device) < share)
        r = torch.nonzero(ok).flatten().cpu()
        if not len(r):
            return 0
        lv = levels.cpu().long()[r]
        b = have[torch.randint(len(have), (len(r),))]
        s = (b.unsqueeze(1) * self.per + (torch.rand(len(r), 4 * self.tries) * self.count[b].clamp(max=self.per).unsqueeze(1)).long())
        # XOR belongs to the night (EnvState.xor_primed), not to the row's level: a night from another level in a row that plays 20 would never bring him, and one from 20
        # would bring him where the script knows nothing of him. So 20 only goes on in 20, and a row for which none was drawn keeps the night it has begun
        off = (self.level[s] - lv.unsqueeze(1)).abs() + 1000 * ((self.level[s] == 20) != (lv == 20).unsqueeze(1))
        off, k = off.min(1)
        r, s = r[off < 1000], s.gather(1, k.unsqueeze(1)).squeeze(1)[off < 1000]
        if not len(r):
            return 0
        r, s = r.to(self.sim.device), s.to(self.sim.device)
        self._sim(r, s, load=True)
        for k in self.keys:
            state[k][r] = self.kept[k][s]
        for o, name, dim, store in self.parts:
            getattr(o, name).index_copy_(dim, r, store.index_select(dim, s))
        mem = getattr(self.env, "mem", None)
        if mem is not None and mem.version >= 7:  # the level is the row's
            for k, at in (("obs", SIM_OBS_DIM + V7_FROM), ("priv", state["priv"].shape[1] - (mem.dim - V7_FROM))):
                state[k][r, at] = (mem.ai[r].float() / 77.0).to(state[k].dtype)
        self.fresh[r] = False
        return len(r)

    @torch.no_grad()
    def ended(self, term: torch.Tensor) -> torch.Tensor:
        """[T, N] ends of nights in a rollout -> those of nights played from their start. Rows start fresh again after an end."""
        whole = term & (self.fresh.unsqueeze(0) | (term.cumsum(0) > 1))
        self.fresh |= term.any(0)
        return whole
