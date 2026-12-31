"""High-speed native CUDA wrapper (FastCUDAUCNEnv) with identical API to VectorizedUCNEnv."""

from __future__ import annotations

import ctypes
from typing import Dict, Optional, Tuple

import torch

from ucnrl.sim.action_delay import ActionDelay
from ucnrl.sim.build_cuda import ensure_built
from ucnrl.sim.action_hold import ActionHold
from ucnrl.sim.public_memory import MEM_VERSION, SIM_OBS_DIM, V7_FROM, PublicMemory, critic_extra
from ucnrl.sim.hearing import HearingModel
from ucnrl.sim.seeing import SeeingModel
from ucnrl.sim.reflex import PlushtrapReflex
from ucnrl.sim.constants import (
    ACTION_HEAD_DIMS,
    HOLD_ACTION_HEAD_DIMS,
    HOLD_OBS_DIM,
    NUM_ACTION_HEADS,
    NUM_MAIN_CHARS,
    PRIV_PLUSH_IDX,
    TOTAL_ACTION_LOGITS,
)
from ucnrl.sim.env import SimConfig

_LIB: Optional[ctypes.CDLL] = None


def _get_lib() -> ctypes.CDLL:
    global _LIB
    if _LIB is None:
        dll = ensure_built()
        lib = ctypes.CDLL(str(dll))
        lib.ucn_alloc.argtypes = [ctypes.c_int, ctypes.c_uint64]
        lib.ucn_alloc.restype = ctypes.c_void_p

        lib.ucn_free.argtypes = [ctypes.c_void_p]
        lib.ucn_free.restype = None

        lib.ucn_set_ai.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p]
        lib.ucn_set_ai.restype = None

        lib.ucn_reset.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.ucn_reset.restype = None

        lib.ucn_get_obs.argtypes = [
            ctypes.c_void_p, ctypes.c_int, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.ucn_get_obs.restype = None

        lib.ucn_step.argtypes = [
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int, ctypes.c_int,
            ctypes.c_float, ctypes.c_float, ctypes.c_float,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
            ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p,
        ]
        lib.ucn_step.restype = None
        lib.ucn_set_foxy_s4_pen.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        lib.ucn_set_foxy_s4_pen.restype = None
        lib.ucn_set_foxy_cost.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        lib.ucn_set_foxy_cost.restype = None
        lib.ucn_set_foxy_soft.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_foxy_soft.restype = None
        lib.ucn_set_xor_min_frame.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_xor_min_frame.restype = None
        lib.ucn_set_power_k.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        lib.ucn_set_power_k.restype = None
        lib.ucn_set_lure_share.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        lib.ucn_set_lure_share.restype = None
        lib.ucn_set_plush_share.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        lib.ucn_set_plush_share.restype = None
        lib.ucn_set_view_rows.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_float, ctypes.c_float, ctypes.c_void_p]
        lib.ucn_set_view_rows.restype = None
        lib.ucn_set_early_clicks.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_early_clicks.restype = None
        lib.ucn_set_mask_blind.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_mask_blind.restype = None
        lib.ucn_set_cam_static.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_cam_static.restype = None
        lib.ucn_set_flip_light.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_flip_light.restype = None
        lib.ucn_set_stir.argtypes = [ctypes.c_void_p, ctypes.c_float, ctypes.c_void_p]
        lib.ucn_set_stir.restype = None
        lib.ucn_set_fall_acts.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_fall_acts.restype = None
        lib.ucn_set_mask_pointer.argtypes = [ctypes.c_void_p, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_set_mask_pointer.restype = None
        lib.ucn_state_size.argtypes = []
        lib.ucn_state_size.restype = ctypes.c_int
        lib.ucn_bank.argtypes = [ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_void_p, ctypes.c_int, ctypes.c_int, ctypes.c_void_p]
        lib.ucn_bank.restype = None
        _LIB = lib
    return _LIB


class FastCUDAUCNEnv:
    """Native sm_86 CUDA UCN simulator (~5M-20M env-steps/s on RTX 3080 Ti).

    Drop-in replacement for `VectorizedUCNEnv` on CUDA with identical `obs` (148),
    `priv_state` (308), `action_mask` (64), rewards, and death-cause semantics.
    """

    OBS_DIM = 148
    PRIV_DIM = 308
    MASK_DIM = TOTAL_ACTION_LOGITS  # 64

    def __init__(self, config: SimConfig, ai_levels: Optional[torch.Tensor] = None) -> None:
        assert torch.cuda.is_available(), "FastCUDAUCNEnv requires CUDA"
        self.cfg = config
        self.N = int(config.num_envs)
        self.device = torch.device("cuda")
        self.frame_skip = int(config.frame_skip)
        self.mem: Optional[PublicMemory] = (
            PublicMemory(self.N, self.device, version=config.mem_version or MEM_VERSION) if config.public_memory else None
        )
        self.mem_dim = self.mem.dim if self.mem is not None else 0
        assert self.OBS_DIM == SIM_OBS_DIM
        self.ears: Optional[HearingModel] = HearingModel(self.N, self.device) if config.hear_model else None
        self.eyes: Optional[SeeingModel] = SeeingModel(self.N, self.device, rough=config.stir > 0) if config.see_model else None
        self.hold: Optional[ActionHold] = ActionHold(self.N, self.device) if config.action_hold else None
        self.hold_obs_dim = HOLD_OBS_DIM if self.hold is not None else 0
        self.reflex: Optional[PlushtrapReflex] = (
            PlushtrapReflex(self.N, self.device, config.late_pause, config.foxy_look, config.see_model, config.fetch_coin, config.foxy_glimpse, config.foxy_flips) if config.pt_reflex else None
        )
        assert self.reflex is None or self.mem_dim >= 14, "pt_reflex reads public memory v3 or later"
        assert not (config.late_pause or config.foxy_look) or (self.reflex is not None and self.mem is not None and self.mem.version >= 6 and config.early_clicks >= 3), \
            "late_pause and foxy_look need pt_reflex, public memory v6 and early_clicks 3"
        self.obs_dim = self.OBS_DIM + self.mem_dim + self.hold_obs_dim
        self.priv_dim = self.PRIV_DIM + critic_extra(self.mem)
        self.action_head_dims = HOLD_ACTION_HEAD_DIMS if self.hold is not None else ACTION_HEAD_DIMS
        self.num_heads = len(self.action_head_dims)
        self.total_action_logits = sum(self.action_head_dims)
        self.mask_dim = self.total_action_logits

        self._lib = _get_lib()
        self._handle = self._lib.ucn_alloc(self.N, int(config.seed))

        # Pre-allocated output tensors on GPU (zero allocations in step loop!)
        self.ai = torch.zeros((self.N, NUM_MAIN_CHARS), dtype=torch.int32, device=self.device)
        self._obs = torch.empty((self.N, self.OBS_DIM), dtype=torch.float32, device=self.device)
        self._obs_aug = (torch.empty((self.N, self.obs_dim), dtype=torch.float32, device=self.device)
                         if self.obs_dim > self.OBS_DIM else None)
        self._priv = torch.empty((self.N, self.PRIV_DIM), dtype=torch.float32, device=self.device)
        self._mask = torch.empty((self.N, self.MASK_DIM), dtype=torch.bool, device=self.device)
        self._rew = torch.empty((self.N,), dtype=torch.float32, device=self.device)
        self._done = torch.empty((self.N,), dtype=torch.bool, device=self.device)
        self._won = torch.empty((self.N,), dtype=torch.bool, device=self.device)
        self._death = torch.empty((self.N,), dtype=torch.int32, device=self.device)
        self._surv = torch.empty((self.N,), dtype=torch.float32, device=self.device)
        self._pwr = torch.empty((self.N,), dtype=torch.float32, device=self.device)
        # controller state (what the bridge knows about its own inputs): the monitor click that took effect this step
        # (200 + action, -1 = none) and whether the pointer is still gliding
        self._landed = torch.full((self.N,), -1, dtype=torch.int32, device=self.device)
        self._busy = torch.zeros((self.N,), dtype=torch.bool, device=self.device)

        self._delay: Optional[ActionDelay] = None
        if max(config.action_delay_frames, config.action_delay_max) > 0:
            self._delay = ActionDelay(
                self.N, NUM_ACTION_HEADS, config.action_delay_frames, config.action_delay_max, self.device, config.seed
            )

        self._lib.ucn_set_foxy_s4_pen(self._handle, float(config.foxy_s4_penalty), self._stream_ptr())
        self._lib.ucn_set_foxy_cost(self._handle, float(config.foxy_cost), self._stream_ptr())
        self._lib.ucn_set_foxy_soft(self._handle, int(bool(config.foxy_soft)), self._stream_ptr())
        self._lib.ucn_set_xor_min_frame(self._handle, int(config.xor_min_frame), self._stream_ptr())
        self._lib.ucn_set_early_clicks(self._handle, int(config.early_clicks), self._stream_ptr())
        self._lib.ucn_set_mask_blind(self._handle, int(config.mask_blind), self._stream_ptr())
        self._lib.ucn_set_cam_static(self._handle, int(bool(config.cam_static)), self._stream_ptr())
        self._lib.ucn_set_flip_light(self._handle, int(bool(config.flip_light)), self._stream_ptr())
        self._lib.ucn_set_stir(self._handle, float(config.stir), self._stream_ptr())
        self._lib.ucn_set_fall_acts(self._handle, int(bool(config.fall_acts)), self._stream_ptr())
        self._lib.ucn_set_mask_pointer(self._handle, int(config.mask_pointer), self._stream_ptr())
        self._lib.ucn_set_power_k(self._handle, float(config.power_potential), self._stream_ptr())
        self._lib.ucn_set_lure_share(self._handle, float(config.lure_share), self._stream_ptr())
        self._lib.ucn_set_plush_share(self._handle, float(config.plush_share), self._stream_ptr())
        if config.view_mix:
            self._lib.ucn_set_view_rows(self._handle, *map(float, config.view_mix), self._stream_ptr())
        if ai_levels is not None:
            self.set_ai_levels(ai_levels)
        self.reset()

    def __del__(self) -> None:
        if getattr(self, "_handle", None):
            try:
                self._lib.ucn_free(self._handle)
            except Exception:
                pass
            self._handle = None

    def _out_obs(self) -> torch.Tensor:
        """Actor observations: the simulator's 148, then public memory features and remaining hold time if enabled."""
        if self._obs_aug is None:
            return self._obs
        k = self.OBS_DIM
        self._obs_aug[:, :k] = self._obs
        if self.mem is not None:
            self._obs_aug[:, k : k + self.mem_dim] = self.mem.features()
            k += self.mem_dim
        if self.hold is not None:
            self._obs_aug[:, k:] = self.hold.features()
        return self._obs_aug

    def _see(self, seen: torch.Tensor) -> None:
        self._mask.copy_(self.eyes.clicks(self._obs, self._mask, self.mem.helpy_due if self.mem is not None and self.mem.version >= 7 else None, self.cfg.fall_acts,
                                          self.mem.fish_due if self.mem is not None and self.mem.version >= 11 else None))
        self._obs.copy_(seen)

    def _out_mask(self) -> torch.Tensor:
        return self._mask if self.hold is None else self.hold.restrict(self._mask)

    def _out(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        mask = self._out_mask()  # first: it can release an illegal hold, which the obs must show
        if self.mem is not None:
            mask = self.mem.guard(mask)
        obs = self._out_obs()
        priv = self._priv if self.priv_dim == self.PRIV_DIM else torch.cat([self._priv, obs[:, self.OBS_DIM + V7_FROM : self.OBS_DIM + self.mem_dim]], 1)
        return obs, priv, mask if self.reflex is None else self.reflex.restrict(obs, mask)

    def _stream_ptr(self) -> int:
        return int(torch.cuda.current_stream(self.device).cuda_stream)

    @torch.no_grad()
    def set_ai_levels(self, ai_levels: torch.Tensor, env_mask: Optional[torch.Tensor] = None) -> None:
        t = torch.as_tensor(ai_levels, dtype=torch.int32, device=self.device)
        if t.ndim == 1:
            assert t.shape[0] == NUM_MAIN_CHARS
            if env_mask is None:
                self.ai[:] = t.unsqueeze(0)
            else:
                self.ai[env_mask] = t.unsqueeze(0)
        else:
            assert t.shape == (self.N, NUM_MAIN_CHARS)
            if env_mask is None:
                self.ai[:] = t
            else:
                self.ai[env_mask] = t[env_mask]
        self.ai = self.ai.contiguous()
        if self.mem is not None:
            self.mem.set_ai(self.ai)
        m_ptr = 0
        if env_mask is not None:
            m = env_mask.to(device=self.device, dtype=torch.uint8).contiguous()
            m_ptr = m.data_ptr()
        self._lib.ucn_set_ai(self._handle, self.ai.data_ptr(), m_ptr, self._stream_ptr())

    @property
    def state_size(self) -> int:
        """Bytes of one night in the simulator."""
        return int(self._lib.ucn_state_size())

    @torch.no_grad()
    def bank(self, store: torch.Tensor, rows: torch.Tensor, slots: torch.Tensor, load: bool) -> None:
        """Put the nights of ``rows`` aside into ``store`` ([slots, state_size] bytes) or take them up from there (train/bank.py)."""
        rows, slots = rows.long().contiguous(), slots.long().contiguous()
        assert store.dtype == torch.uint8 and store.shape[1] == self.state_size and len(rows) == len(slots)
        self._lib.ucn_bank(self._handle, store.data_ptr(), rows.data_ptr(), slots.data_ptr(), len(rows), int(load), self._stream_ptr())

    @torch.no_grad()
    def reset(self, env_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        m_ptr = 0
        if env_mask is not None:
            m = env_mask.to(device=self.device, dtype=torch.uint8).contiguous()
            m_ptr = m.data_ptr()
        if self._delay is not None:
            self._delay.reset_rows(env_mask)

        self._lib.ucn_reset(
            self._handle,
            m_ptr,
            int(self.cfg.enable_xor),
            int(self.cfg.force_xor),
            int(self.cfg.init_coins),
            int(self.cfg.init_has_dc),
            int(self.cfg.pt_watch_req),
            int(self.cfg.plush_min_hour),
            float(self.cfg.obs_noise_std),
            float(self.cfg.obs_dropout_prob),
            self._obs.data_ptr(),
            self._priv.data_ptr(),
            self._mask.data_ptr(),
            self._stream_ptr(),
        )
        if self.ears is not None:
            new = torch.ones(self.N, dtype=torch.bool, device=self.device) if env_mask is None else env_mask.to(self.device).bool()
            self._obs.copy_(self.ears.step(self._obs, new))
        if self.eyes is not None:
            self._see(self.eyes.step(self._obs, torch.ones(self.N, dtype=torch.bool, device=self.device) if env_mask is None
                                     else env_mask.to(self.device).bool()))
        if self.mem is not None:
            self.mem.reset(env_mask)
            self.mem.grant(self._priv[:, PRIV_PLUSH_IDX:PRIV_PLUSH_IDX + 3] < 0.0)
            self.mem.observe(self._obs)
        if self.hold is not None:
            self.hold.reset(env_mask)
        return self._out()

    @torch.no_grad()
    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        self._lib.ucn_get_obs(
            self._handle,
            int(self.cfg.pt_watch_req),
            float(self.cfg.obs_noise_std),
            float(self.cfg.obs_dropout_prob),
            self._obs.data_ptr(),
            self._priv.data_ptr(),
            self._mask.data_ptr(),
            self._stream_ptr(),
        )
        if self.ears is not None:
            self._obs.copy_(self.ears.now(self._obs))
        if self.eyes is not None:
            self._see(self.eyes.now(self._obs))
        if self.mem is not None:
            self.mem.observe(self._obs)  # same frame again: changes nothing
        return self._out()

    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        full = actions.to(device=self.device, dtype=torch.int64)
        acts = full[:, :NUM_ACTION_HEADS].contiguous()  # the simulator's heads (hold heads stay in the policy layer)
        if self.eyes is not None:
            acts = self.eyes.hand(acts)
        cmds = acts  # what the policy asked for, before the input delay (the memory tracks its own commands)
        if self._delay is not None:
            acts = self._delay(acts)

        self._lib.ucn_step(
            self._handle,
            acts.data_ptr(),
            int(self.frame_skip),
            int(self.cfg.high_ai_mode == "unlocked_mod"),
            int(self.cfg.enable_xor),
            int(self.cfg.force_xor),
            int(self.cfg.auto_reset),
            int(self.cfg.init_coins),
            int(self.cfg.init_has_dc),
            int(self.cfg.pt_spawn_delay),
            int(self.cfg.pt_watch_req),
            int(self.cfg.pt_auto_cam6),
            int(self.cfg.plush_min_hour),
            int(self.cfg.mouse_travel_frames),
            float(self.cfg.shaping_weight),
            float(self.cfg.obs_noise_std),
            float(self.cfg.obs_dropout_prob),
            self._obs.data_ptr(),
            self._priv.data_ptr(),
            self._mask.data_ptr(),
            self._rew.data_ptr(),
            self._done.data_ptr(),
            self._won.data_ptr(),
            self._death.data_ptr(),
            self._surv.data_ptr(),
            self._pwr.data_ptr(),
            self._landed.data_ptr(),
            self._busy.data_ptr(),
            self._stream_ptr(),
        )
        if self._delay is not None and self.cfg.auto_reset:
            self._delay.reset_rows(self._done)  # auto-reset nights start with an empty input queue and a new latency
        info = {
            "won": self._won,
            "death_cause": self._death,
            "survival_sec": self._surv,
            "power_pct": self._pwr,
            "landed_click": self._landed,
            "mouse_busy": self._busy,
        }
        if self.ears is not None:
            self._obs.copy_(self.ears.step(self._obs, self._done if self.cfg.auto_reset else None))
        if self.eyes is not None:
            self._see(self.eyes.step(self._obs, self._done if self.cfg.auto_reset else None))
        if self.mem is not None:
            if self.cfg.auto_reset:
                self.mem.reset(self._done)  # these rows already show the next night's first frame
                self.mem.grant(self._priv[:, PRIV_PLUSH_IDX:PRIV_PLUSH_IDX + 3] < 0.0)
            self.mem.observe(self._obs, cmds, self.frame_skip, landed=self._landed, busy=self._busy)
        if self.hold is not None:
            self.hold.after_step(full)
            if self.cfg.auto_reset:
                self.hold.reset(self._done)
        if self.reflex is not None:
            self.reflex.advance(self._done if self.cfg.auto_reset else None, self.frame_skip)
        return (*self._out(), self._rew, self._done, info)
