"""Several FastCUDAUCNEnv cohorts, each with its own scenario config, stepped together as one batch of rows.

The curriculum mixes target, replay, peek-ahead and drill nights in one rollout. Their scenario settings (starting
coins / Death Coin, XOR rule, Plushtrap schedule and assist, plushie hours) differ, and a single env can only hold one
set, so each group of rows gets its own env. Rows keep the order of the cohort list.
"""

from __future__ import annotations

import dataclasses
from typing import Dict, List, Optional, Sequence, Tuple

import torch

from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv
from ucnrl.sim.action_hold import ActionHold
from ucnrl.sim.constants import HOLD_ACTION_HEAD_DIMS, HOLD_OBS_DIM, NUM_ACTION_HEADS, PRIV_PLUSH_IDX
from ucnrl.sim.public_memory import MEM_VERSION, V7_FROM, PublicMemory, critic_extra
from ucnrl.sim.hearing import HearingModel
from ucnrl.sim.seeing import SeeingModel
from ucnrl.sim.reflex import PlushtrapReflex


class CohortEnv:
    """cohorts: (start_row, end_row, SimConfig overrides). Shared settings come from `base`."""

    def __init__(self, base: SimConfig, cohorts: Sequence[Tuple[int, int, Dict]], ai_levels: torch.Tensor) -> None:
        self.bounds: List[Tuple[int, int]] = []
        self.envs: List[FastCUDAUCNEnv] = []
        ai = torch.as_tensor(ai_levels, dtype=torch.int32, device="cuda")
        for k, (a, b, over) in enumerate(cohorts):
            if b <= a:
                continue
            # distinct seed per cohort: row i of every cohort would otherwise share one RNG stream; one public-memory
            # tracker runs over all rows here instead of one per cohort (each tracker step is ~40 small kernels)
            cfg = dataclasses.replace(base, num_envs=b - a, seed=base.seed + 7919 * k, public_memory=False,
                                      action_hold=False, pt_reflex=False, late_pause=False, foxy_look=False, fetch_coin=0, foxy_glimpse=False, foxy_flips=False, hear_model=False,
                                      see_model=False, **over)
            self.envs.append(FastCUDAUCNEnv(cfg, ai_levels=ai[a:b]))
            self.bounds.append((a, b))
        assert self.bounds and self.bounds[0][0] == 0, "cohorts must start at row 0 and be contiguous"
        for (_, b0), (a1, _) in zip(self.bounds, self.bounds[1:]):
            assert b0 == a1, "cohorts must be contiguous"
        self.N = self.bounds[-1][1]
        first = self.envs[0]
        self.cfg = first.cfg  # target cohort (row 0 onwards)
        self.device = first.device
        self.frame_skip = first.frame_skip
        self.mem = PublicMemory(self.N, self.device, version=base.mem_version or MEM_VERSION) if base.public_memory else None
        self.mem_dim = self.mem.dim if self.mem is not None else 0
        self.ears = HearingModel(self.N, self.device) if base.hear_model else None  # one for all rows, like the memory
        self.eyes = SeeingModel(self.N, self.device, rough=base.stir > 0) if base.see_model else None
        self.true: Optional[torch.Tensor] = None  # the observations of the last step as the simulator has them
        self.hold = ActionHold(self.N, self.device) if base.action_hold else None
        self.hold_obs_dim = HOLD_OBS_DIM if self.hold is not None else 0
        self.reflex = PlushtrapReflex(self.N, self.device, base.late_pause, base.foxy_look, base.see_model, base.fetch_coin, base.foxy_glimpse, base.foxy_flips) if base.pt_reflex else None
        assert self.reflex is None or self.mem_dim >= 14, "pt_reflex reads public memory v3 or later"
        assert not (base.late_pause or base.foxy_look) or (self.reflex is not None and self.mem is not None and self.mem.version >= 6 and base.early_clicks >= 3), \
            "late_pause and foxy_look need pt_reflex, public memory v6 and early_clicks 3"
        self.obs_dim = first.obs_dim + self.mem_dim + self.hold_obs_dim
        self.priv_dim = first.priv_dim + critic_extra(self.mem)
        self.action_head_dims = HOLD_ACTION_HEAD_DIMS if self.hold is not None else first.action_head_dims
        self.num_heads = len(self.action_head_dims)
        self.total_action_logits = sum(self.action_head_dims)
        self.mask_dim = self.total_action_logits
        self._obs_aug = (torch.empty((self.N, self.obs_dim), dtype=torch.float32, device=self.device)
                         if self.obs_dim > first.obs_dim else None)
        if self.mem is not None:
            self.mem.set_ai(ai)
            self.get_observations()  # the sub-envs start reset: record their first frame, as FastCUDAUCNEnv does

    @property
    def _helpy(self) -> Optional[torch.Tensor]:
        return self.mem.helpy_due if self.mem is not None and self.mem.version >= 7 else None

    @property
    def _fish(self) -> Optional[torch.Tensor]:
        return self.mem.fish_due if self.mem is not None and self.mem.version >= 11 else None

    def _split(self, x: Optional[torch.Tensor]):
        return [None if x is None else x[a:b] for a, b in self.bounds]

    @staticmethod
    def _cat3(outs) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        return tuple(torch.cat([o[i] for o in outs], dim=0) for i in range(3))  # type: ignore[return-value]

    def _with_mem(self, obs: torch.Tensor) -> torch.Tensor:
        """Simulator obs, then public memory features and remaining hold time when enabled."""
        if self._obs_aug is None:
            return obs
        k = obs.shape[1]
        self._obs_aug[:, :k] = obs
        if self.mem is not None:
            self._obs_aug[:, k : k + self.mem_dim] = self.mem.features()
            k += self.mem_dim
        if self.hold is not None:
            self._obs_aug[:, k:] = self.hold.features()
        return self._obs_aug

    def _out(self, obs: torch.Tensor, priv: torch.Tensor, mask: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = self._out_mask(mask)  # first: it can release an illegal hold, which the obs must show
        if self.mem is not None:
            mask = self.mem.guard(mask)
        k = obs.shape[1]
        obs = self._with_mem(obs)
        if priv.shape[1] < self.priv_dim:
            priv = torch.cat([priv, obs[:, k + V7_FROM : k + self.mem_dim]], 1)
        return obs, priv, mask if self.reflex is None else self.reflex.restrict(obs, mask)

    def _out_mask(self, mask: torch.Tensor) -> torch.Tensor:
        return mask if self.hold is None else self.hold.restrict(mask)

    @torch.no_grad()
    def reset(self, env_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs, priv, mask = self._cat3([e.reset(m) for e, m in zip(self.envs, self._split(env_mask))])
        if self.ears is not None:
            obs = self.ears.step(obs, torch.ones(self.N, dtype=torch.bool, device=self.device) if env_mask is None else env_mask.bool())
        if self.eyes is not None:
            seen = self.eyes.step(obs, torch.ones(self.N, dtype=torch.bool, device=self.device) if env_mask is None else env_mask.bool())
            obs, mask = seen, self.eyes.clicks(obs, mask, self._helpy, self.cfg.fall_acts, self._fish)
        if self.mem is not None:
            self.mem.reset(env_mask)
            self.mem.grant(priv[:, PRIV_PLUSH_IDX:PRIV_PLUSH_IDX + 3] < 0.0)
            self.mem.observe(obs)
        if self.hold is not None:
            self.hold.reset(env_mask)
        return self._out(obs, priv, mask)

    @torch.no_grad()
    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        obs, priv, mask = self._cat3([e.get_observations() for e in self.envs])
        if self.ears is not None:
            obs = self.ears.now(obs)
        if self.eyes is not None:
            obs, mask = self.eyes.now(obs), self.eyes.clicks(obs, mask, self._helpy, self.cfg.fall_acts, self._fish)
        if self.mem is not None:
            self.mem.grant(priv[:, PRIV_PLUSH_IDX:PRIV_PLUSH_IDX + 3] < 0.0)
            self.mem.observe(obs)  # same frame again: changes nothing
        return self._out(obs, priv, mask)

    @torch.no_grad()
    def set_ai_levels(self, ai_levels: torch.Tensor, env_mask: Optional[torch.Tensor] = None) -> None:
        ai = torch.as_tensor(ai_levels, dtype=torch.int32, device=self.device)
        for e, (a, b), m in zip(self.envs, self.bounds, self._split(env_mask)):
            e.set_ai_levels(ai if ai.ndim == 1 else ai[a:b], env_mask=m)
        if self.mem is not None:
            self.mem.set_ai(ai, env_mask)

    @torch.no_grad()
    def step(self, actions: torch.Tensor):
        sim_actions = actions[:, :NUM_ACTION_HEADS]  # hold heads stay in this layer
        if self.eyes is not None:
            sim_actions = self.eyes.hand(sim_actions)
        outs = [e.step(sim_actions[a:b]) for e, (a, b) in zip(self.envs, self.bounds)]
        cat = lambda i: torch.cat([o[i] for o in outs], dim=0)  # noqa: E731
        info = {k: torch.cat([o[5][k] for o in outs], dim=0) for k in outs[0][5]}
        obs, done = cat(0), cat(4)
        self.true = obs  # before ears and eyes
        if self.ears is not None:
            obs = self.ears.step(obs, done if self.cfg.auto_reset else None)
        mask = cat(2)
        if self.eyes is not None:
            seen = self.eyes.step(obs, done if self.cfg.auto_reset else None)
            obs, mask = seen, self.eyes.clicks(obs, mask, self._helpy, self.cfg.fall_acts, self._fish)
        if self.mem is not None:
            if self.cfg.auto_reset:
                self.mem.reset(done)  # these rows already show the next night's first frame
                self.mem.grant(cat(1)[:, PRIV_PLUSH_IDX:PRIV_PLUSH_IDX + 3] < 0.0)
            self.mem.observe(obs, sim_actions, self.frame_skip, landed=info["landed_click"], busy=info["mouse_busy"])
        if self.hold is not None:
            self.hold.after_step(actions)
            if self.cfg.auto_reset:
                self.hold.reset(done)
        if self.reflex is not None:
            self.reflex.advance(done if self.cfg.auto_reset else None, self.frame_skip)
        return (*self._out(obs, cat(1), mask), cat(3), done, info)
