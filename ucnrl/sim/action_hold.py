"""Commitment ("hold") actions: let the policy keep the monitor or the fan unchanged for N frames as one decision.

Two extra policy heads (constants.HOLD_HEAD_DIMS) follow the simulator's 10. Picking option k > 0 on the monitor-hold
head freezes the monitor head on NOOP for the next HOLD_MON_FRAMES[k] decisions (the view, tab and screen state stay as
they are, e.g. a full CAM 06 watch or ten seconds without a flip); on the fan-hold head it keeps the fan head on the
state chosen in that same step for HOLD_FAN_FRAMES[k] decisions (sustained cooling). The freeze is enforced through the
action mask, so frozen heads have exactly one legal action: zero log-probability and zero entropy in rollout and PPO
replay alike. All other heads keep full 60 Hz control. Remaining hold time is appended to the actor's observations.

Why: at 60 independent choices a second, an uninterrupted 101-frame watch or 30 s of cooling is exponentially unlikely
to be explored or kept (docs/EXPERIMENT_LOG.md, 2026-12-12 analysis).
"""

from __future__ import annotations

from typing import Optional

import torch

from ucnrl.sim.constants import (
    ACTION_HEAD_DIMS,
    HOLD_FAN_FRAMES,
    HOLD_HEAD_DIMS,
    HOLD_MON_FRAMES,
    NUM_ACTION_HEADS,
    TOTAL_ACTION_LOGITS,
)

_FAN_HEAD, _MON_HEAD = 4, 9
_FAN_S, _MON_S = sum(ACTION_HEAD_DIMS[:_FAN_HEAD]), sum(ACTION_HEAD_DIMS[:_MON_HEAD])  # logit offsets
_HM_S = TOTAL_ACTION_LOGITS
_HF_S = TOTAL_ACTION_LOGITS + HOLD_HEAD_DIMS[0]


class ActionHold:
    def __init__(self, n: int, device) -> None:
        self.n, self.dev = int(n), torch.device(device)
        self.mon_left = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.fan_left = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self.fan_val = torch.zeros(self.n, dtype=torch.long, device=self.dev)
        self._mon_frames = torch.tensor(HOLD_MON_FRAMES, dtype=torch.long, device=self.dev)
        self._fan_frames = torch.tensor(HOLD_FAN_FRAMES, dtype=torch.long, device=self.dev)

    @torch.no_grad()
    def reset(self, rows: Optional[torch.Tensor] = None) -> None:
        m = torch.ones(self.n, dtype=torch.bool, device=self.dev) if rows is None else rows.to(self.dev).bool()
        for t in (self.mon_left, self.fan_left, self.fan_val):
            t.masked_fill_(m, 0)

    @torch.no_grad()
    def sim_actions(self, actions: torch.Tensor) -> torch.Tensor:
        """The simulator's 10 heads of a policy action row."""
        return actions[:, :NUM_ACTION_HEADS]

    @torch.no_grad()
    def after_step(self, actions: torch.Tensor) -> None:
        """Count down active holds and start the ones chosen in this step (only possible when none is active)."""
        a = actions.to(self.dev)
        self.mon_left = (self.mon_left - 1).clamp(min=0)
        self.fan_left = (self.fan_left - 1).clamp(min=0)
        km, kf = a[:, NUM_ACTION_HEADS], a[:, NUM_ACTION_HEADS + 1]
        start_m = (km > 0) & (self.mon_left == 0)
        start_f = (kf > 0) & (self.fan_left == 0)
        self.mon_left = torch.where(start_m, self._mon_frames[km], self.mon_left)
        self.fan_left = torch.where(start_f, self._fan_frames[kf], self.fan_left)
        self.fan_val = torch.where(start_f, a[:, _FAN_HEAD], self.fan_val)

    @torch.no_grad()
    def restrict(self, mask: torch.Tensor) -> torch.Tensor:
        """[n, 67] simulator mask -> [n, 75] policy mask with the frozen heads pinned and the hold heads gated."""
        n = mask.shape[0]
        hold = torch.ones((n, sum(HOLD_HEAD_DIMS)), dtype=torch.bool, device=mask.device)
        out = torch.cat([mask, hold], dim=1)
        # a held fan state that became illegal (e.g. power out) releases the hold instead of forcing it
        held_ok = mask.gather(1, (_FAN_S + self.fan_val).unsqueeze(1)).squeeze(1)
        self.fan_left = torch.where(held_ok, self.fan_left, 0)
        mon_on, fan_on = self.mon_left > 0, self.fan_left > 0
        # frozen monitor head: only NOOP; no new monitor hold while one runs
        mon_block = out[:, _MON_S:_HM_S]
        mon_block[mon_on] = False
        mon_block[mon_on, 0] = True
        out[mon_on, _HM_S + 1:_HF_S] = False
        # frozen fan head: only the held state (always legal: the fan head has no other mask); no new fan hold
        fan_block = out[:, _FAN_S:_FAN_S + 2]
        fan_block[fan_on] = False
        fan_block[fan_on, self.fan_val[fan_on]] = True
        out[fan_on, _HF_S + 1:] = False
        return out

    @torch.no_grad()
    def features(self) -> torch.Tensor:
        return torch.stack([
            self.mon_left.float() / float(max(HOLD_MON_FRAMES)),
            self.fan_left.float() / float(max(HOLD_FAN_FRAMES)),
        ], dim=1)
