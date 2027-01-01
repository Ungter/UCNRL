"""Asymmetric Recurrent Actor-Critic (MLP + fused cuDNN GRU) with fast factored action masking.

Actor receives ONLY fair-play screen+audio observations (+ previous action one-hot).
Critic receives privileged simulator state during simulation training and is dropped at
inference / real-game deployment time.
"""

from __future__ import annotations

from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ucnrl.sim.constants import (
    ACTION_HEAD_DIMS,
    HOLD_ACTION_HEAD_DIMS,
    HOLD_HEAD_DIMS,
    HOLD_OBS_DIM,
    HOLD_TOTAL_ACTION_LOGITS,
    NUM_ACTION_HEADS,
    TOTAL_ACTION_LOGITS,
)


def _slices(dims: Tuple[int, ...]) -> Tuple[Tuple[int, int], ...]:
    return tuple((sum(dims[:i]), sum(dims[: i + 1])) for i in range(len(dims)))


_HEAD_SLICES = _slices(ACTION_HEAD_DIMS)  # the simulator's 10 heads (hold heads, if any, follow them)
# Initial "no hold" logit bias of the monitor-hold and fan-hold heads. +6 on the monitor (P(start a hold) ~0.7 % per
# frame, ~145-frame mean hold) froze the monitor about half the time and wrecked a warm start (ucn_v11_hold, first
# launch: duct / Toy Freddy deaths, 3.5 % clear); +10 freezes it ~2 % of the time and lets PPO raise holds where they pay.
HOLD_NO_HOLD_BIAS = (10.0, 8.0)
_SLICES_BY_WIDTH = {TOTAL_ACTION_LOGITS: _HEAD_SLICES, HOLD_TOTAL_ACTION_LOGITS: _slices(HOLD_ACTION_HEAD_DIMS)}
_DIMS_BY_HEADS = {NUM_ACTION_HEADS: ACTION_HEAD_DIMS, len(HOLD_ACTION_HEAD_DIMS): HOLD_ACTION_HEAD_DIMS}
_OFFSETS: dict = {n: torch.tensor([s for s, _ in _slices(d)], dtype=torch.int64) for n, d in _DIMS_BY_HEADS.items()}


def _head_groups(slices: Tuple[Tuple[int, int], ...]) -> Tuple[Tuple[int, int, int, int], ...]:
    """Neighbouring heads with equally many choices, handled in one go: (first head, heads, first logit, choices)."""
    out: list = []
    for h, (s, e) in enumerate(slices):
        if out and out[-1][3] == e - s:
            out[-1][1] += 1
        else:
            out.append([h, 1, s, e - s])
    return tuple(tuple(g) for g in out)


_GROUPS_BY_WIDTH = {w: _head_groups(s) for w, s in _SLICES_BY_WIDTH.items()}


def reset_map(done_seq: torch.Tensor, pad: int = 0) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Resets inside a [T, B] window, for ``RecurrentHeadNet.forward_seq``: (step, row) of every reset, and per step and row
    where to read the recurrent output: at which step the latest sequence started, and its number (row, or B + reset).
    ``pad``: fill the reset list up to this length with resets nobody reads, so that its shape never changes."""
    T, B = done_seq.shape
    dev = done_seq.device
    t_r, row = done_seq[1:].nonzero(as_tuple=True)  # ordered by time
    t_r, K = t_r + 1, t_r.numel()
    if pad:
        if K > pad:
            raise ValueError(f"{K} resets in the window, room for {pad}")
        t_r = torch.cat([t_r, t_r.new_full((pad - K,), T - 1)])
        row = torch.cat([row, row.new_zeros(pad - K)])
    mark = torch.full((T, B), -1, dtype=torch.long, device=dev)
    mark[t_r[:K], row[:K]] = torch.arange(K, device=dev)
    last = mark.cummax(dim=0).values  # number of the row's latest reset so far, -1 = none
    seq = torch.where(last >= 0, last + B, torch.arange(B, device=dev))
    start = torch.where(last >= 0, t_r[last.clamp(min=0)], 0) if len(t_r) else torch.zeros_like(last)
    return t_r, row, start, seq


def _ortho_init(module: nn.Module, gain: float = np.sqrt(2.0)) -> None:
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        if module.bias is not None:
            nn.init.constant_(module.bias, 0.0)
    elif isinstance(module, nn.GRU):
        for name, p in module.named_parameters():
            if "weight" in name:
                nn.init.orthogonal_(p, gain=1.0)
            elif "bias" in name:
                nn.init.constant_(p, 0.0)


def encode_actions_onehot(actions: torch.Tensor, dtype: torch.dtype = torch.float32) -> torch.Tensor:
    """Fast vectorized scatter converting `int64[..., heads]` actions (10, or 12 with hold heads) to a one-hot."""
    n = actions.shape[-1]
    out = torch.zeros((*actions.shape[:-1], sum(_DIMS_BY_HEADS[n])), dtype=dtype, device=actions.device)
    key = (n, str(actions.device))
    if key not in _OFFSETS:  # kept per device: a copy from the CPU can't be part of a recorded step
        _OFFSETS[key] = _OFFSETS[n].to(device=actions.device)
    offsets = _OFFSETS[key]
    idx = actions + offsets
    out.scatter_(-1, idx, 1.0)
    return out


def _with_mon_temp(logits: torch.Tensor, mon_temp: float, flag: torch.Tensor) -> torch.Tensor:
    """The monitor head (9) divided by its temperature where ``flag`` is set."""
    s, e = _HEAD_SLICES[9]
    inv_t = torch.where(flag, 1.0 / float(mon_temp), 1.0).unsqueeze(-1)
    return torch.cat([logits[..., :s].float(), logits[..., s:e].float() * inv_t, logits[..., e:].float()], dim=-1)


class _LayerNorm(nn.LayerNorm):
    """LayerNorm that stays in the precision of its input. Autocast would run it in fp32 and hand fp32 to a layer that rounds
    to bf16 again: same result, twice the memory traffic. (The kernel itself accumulates in fp32.)"""

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        with torch.autocast(device_type=x.device.type, enabled=False):
            return F.layer_norm(x, self.normalized_shape, self.weight.to(x.dtype), self.bias.to(x.dtype), self.eps)


class RecurrentHeadNet(nn.Module):
    """MLP encoder + fused cuDNN GRU + skip connection to output head.

    ``level_at`` (the column with the night's AI level / 77) makes it one network for many levels: what is right changes from one level to the next in steps, and
    from a single number between 0 and 1 the 0.7 million weights of u33_one couldn't tell 75 from 76 (25 of 100 nights at 76 ended at the same second, where the last air
    comes one window earlier, 2026-12-28). Every level then has its own shift of the encoder and its own gain and shift of the features, and there is one more layer.
    ``notes``: so many numbers are read off the recurrent state, for training only: what the script keeps in mind (windows.WindowTeacher.notes)."""

    def __init__(self, in_dim: int, hidden_dim: int, out_dim: int, out_gain: float, level_at: int = -1, notes: int = 0) -> None:
        super().__init__()
        self.hidden_dim, self.level_at = hidden_dim, level_at
        self.enc = nn.Sequential(
            nn.Linear(in_dim, hidden_dim),
            _LayerNorm(hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
            nn.LayerNorm(hidden_dim),  # fp32: the recurrence reads its output
            nn.SiLU(),
        )
        self.gru = nn.GRU(hidden_dim, hidden_dim, num_layers=1, batch_first=False)
        self.post = nn.Sequential(
            nn.Linear(hidden_dim * 2, hidden_dim),
            _LayerNorm(hidden_dim),
            nn.SiLU(),
        )
        self.out = nn.Linear(hidden_dim, out_dim)
        if level_at >= 0:
            self.level = nn.Embedding(78, 3 * hidden_dim)
            self.more = nn.Sequential(nn.Linear(hidden_dim, hidden_dim), _LayerNorm(hidden_dim), nn.SiLU(), nn.Linear(hidden_dim, hidden_dim))
        if notes:
            self.notes = nn.Linear(hidden_dim, notes)

        self.apply(lambda m: _ortho_init(m, gain=np.sqrt(2.0)))
        _ortho_init(self.out, gain=out_gain)
        if level_at >= 0:  # at first it does nothing: a network grown from a smaller one plays as before (grow_state_dict)
            nn.init.zeros_(self.level.weight)
            nn.init.zeros_(self.more[-1].weight)

    def _mods(self, x: torch.Tensor):
        """What the level of the rows ``x`` changes: shift of the encoder, gain and shift of the features."""
        if self.level_at < 0:
            return None
        lv = (x[..., self.level_at].float() * 77.0).round().long().clamp(0, 77)
        return self.level(lv).to(x.dtype).chunk(3, dim=-1)

    def _encode(self, x: torch.Tensor, mods) -> torch.Tensor:
        if mods is None:
            return self.enc(x)
        a = self.enc[0](x)
        return self.enc[1:](a + mods[0].to(a.dtype))

    def _features(self, e: torch.Tensor, h: torch.Tensor, mods) -> torch.Tensor:
        z = self.post(torch.cat([e, h.to(e.dtype)], dim=-1))
        if mods is None:
            return z
        z = z * (1.0 + mods[1].to(z.dtype)) + mods[2].to(z.dtype)
        return z + self.more(z)

    def step(self, x: torch.Tensor, h: torch.Tensor, done_mask: torch.Tensor | None = None) -> Tuple[torch.Tensor, torch.Tensor]:
        """Single timestep forward: x [B, in_dim], h [B, H], done_mask [B]."""
        if done_mask is not None:
            h = h * (~done_mask).float().unsqueeze(-1)
        mods = self._mods(x)
        e = self._encode(x, mods)
        g = self.gru
        with torch.autocast(device_type=x.device.type, enabled=False):  # fp32 as in `_gru`; one step needs no cuDNN call
            h_next = torch.gru_cell(e.float(), h.float(), g.weight_ih_l0, g.weight_hh_l0, g.bias_ih_l0, g.bias_hh_l0)
        return self.out(self._features(e, h_next, mods)), h_next

    def _gru(self, x: torch.Tensor, h: torch.Tensor):
        """The recurrence always runs in fp32, also under bf16 autocast: bf16 (8-bit mantissa) rounds away slow
        integration in the hidden state, so timers and counts longer than a few hundred frames can't be held."""
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.gru(x.float(), h.float())

    def _gru_by_step(self, x: torch.Tensor, h: torch.Tensor, done_seq: torch.Tensor) -> torch.Tensor:
        """[T, B, H] the recurrence one step after the other, starting from zero wherever a night begins. Thousands of small kernels: only
        for a recorded step (train/update.py), where it costs the same however many nights end."""
        g = self.gru
        with torch.autocast(device_type=x.device.type, enabled=False):
            h, out = h.float(), []
            x_gates = F.linear(x.float(), g.weight_ih_l0).unbind(0)
            keep = (~done_seq).float().unsqueeze(-1).unbind(0)
            for i, k in zip(x_gates, keep):
                h = h * k
                h = torch.ops.aten._thnn_fused_gru_cell(i, F.linear(h, g.weight_hh_l0), h, g.bias_ih_l0, g.bias_hh_l0)[0]
                out.append(h)
            return torch.stack(out)

    def forward_seq(self, x_seq: torch.Tensor, h0: torch.Tensor, done_seq: torch.Tensor, return_features: bool = False,
                    resets: Tuple[torch.Tensor, ...] | bool | None = None):
        """The whole window in one fused cuDNN call, also when nights end inside it.

        Every row runs from its first state. Each reset inside the window adds a second sequence that starts there from a
        zero state (shifted to t = 0). The GRU is causal, so at every step the output of the latest sequence started for
        that row is exact; those are picked out at the end. ``resets``: ``reset_map(done_seq)`` if already known; False: step by step instead."""
        T, B, _ = x_seq.shape
        mods = self._mods(x_seq[0])  # a row's level never changes
        e_seq = self._encode(x_seq, mods)
        h_init = h0 * (~done_seq[0]).float().unsqueeze(-1)  # a reset on the first step only clears the first state
        if resets is False:
            t_r = None
        else:
            t_r, row, start, seq = reset_map(done_seq) if resets is None else resets
        if t_r is None:
            h_seq = self._gru_by_step(e_seq, h_init, done_seq)
            h_last = h_seq[-1]
        elif (K := t_r.numel()) == 0:
            h_seq, h_last = self._gru(e_seq, h_init.unsqueeze(0))
            h_last = h_last.squeeze(0)
        else:
            tt = torch.arange(T, device=e_seq.device).unsqueeze(1)  # [T, 1]
            extra = e_seq[(tt + t_r).clamp(max=T - 1), row]  # [T, K, H]
            h0_all = torch.cat([h_init, h_init.new_zeros((K, self.hidden_dim))])
            out_all, _ = self._gru(torch.cat([e_seq, extra], dim=1), h0_all.unsqueeze(0))
            h_seq = out_all[tt - start, seq]
            h_last = h_seq[-1].float()

        z_seq = self._features(e_seq, h_seq, mods)
        out_seq = self.out(z_seq)
        if return_features:
            return out_seq, h_last, z_seq, h_seq
        return out_seq, h_last


def adapt_input_dims(state_dict: dict, policy: "AsymmetricRecurrentActorCritic") -> dict:
    """Load an older checkpoint into the current layout: observations appended since (obs 147 = office pan) and monitor
    actions appended since (31 -> 34: three plushie shop buttons + cameras tab).

    New observation and previous-action inputs get zero weights. New monitor logits copy an existing row so the
    loaded policy keeps its behaviour: the three shop buttons split the old single "buy plushie" logit (each gets
    its bias minus log 3), the cameras tab starts as a copy of CAM 02. Monitor actions are the last head, so new
    logits sit at the end of the logit block and of the one-hot block."""
    sd = dict(state_dict)
    old_l = int(sd["actor.out.weight"].shape[0]) if "actor.out.weight" in sd else TOTAL_ACTION_LOGITS
    new_l = int(getattr(policy, "n_logits", TOTAL_ACTION_LOGITS))
    old_obs = int(sd["actor.enc.0.weight"].shape[1]) - old_l
    mem = int(getattr(policy, "mem_dim", 0))
    new_base = policy.obs_dim - mem  # simulator observations (the critic's prefix)
    # memory a checkpoint already had (an older, narrower revision keeps its columns; new features get zero weights)
    old_mem = max(0, old_obs - new_base) if mem > 0 else 0
    old_base = old_obs - old_mem
    for net, new_in in (("actor", policy.obs_dim), ("critic", policy.priv_dim)):
        key = f"{net}.enc.0.weight"
        if key not in sd:
            continue
        w = sd[key]
        old_in = int(w.shape[1]) - old_l
        x_obs, x_act = w[:, :old_in], w[:, old_in:]
        z = lambda n: torch.zeros((w.shape[0], n), dtype=w.dtype, device=w.device)  # noqa: E731
        d_obs = new_base - old_base  # appended simulator obs columns (priv starts with the obs copy)
        if d_obs > 0:
            x_obs = torch.cat([x_obs[:, :old_base], z(d_obs), x_obs[:, old_base:]], dim=1)
        if net == "actor" and mem > old_mem:  # memory inputs sit after the simulator obs, actor only
            x_obs = torch.cat([x_obs, z(mem - old_mem)], dim=1)
        if new_in > x_obs.shape[1]:
            x_obs = torch.cat([x_obs, z(new_in - x_obs.shape[1])], dim=1)
        if new_l > old_l:
            x_act = torch.cat([x_act, z(new_l - old_l)], dim=1)
        sd[key] = torch.cat([x_obs, x_act], dim=1)
    if TOTAL_ACTION_LOGITS > old_l and "actor.out.weight" in sd:
        from ucnrl.sim.constants import MACT_BUY_PLUSH_NBONNIE, MACT_CAM_2

        m0 = sum(ACTION_HEAD_DIMS[:-1])
        w, b = sd["actor.out.weight"], sd["actor.out.bias"]
        buy, cam2 = m0 + MACT_BUY_PLUSH_NBONNIE, m0 + MACT_CAM_2
        rows_w, rows_b = [w], [b.clone()]
        rows_b[0][buy] = b[buy] - float(np.log(3.0))
        for j in range(old_l, TOTAL_ACTION_LOGITS):  # 64 = buy Baby, 65 = buy Mangle, 66 = cameras tab
            src = cam2 if j == TOTAL_ACTION_LOGITS - 1 else buy
            rows_w.append(w[src : src + 1])
            rows_b.append((b[src : src + 1] - (0.0 if src == cam2 else float(np.log(3.0)))))
        sd["actor.out.weight"] = torch.cat(rows_w, dim=0)
        sd["actor.out.bias"] = torch.cat(rows_b, dim=0)
    if new_l > max(old_l, TOTAL_ACTION_LOGITS) and "actor.out.weight" in sd:
        # hold heads appended: zero weights, and a bias that keeps "no hold" near-certain at first, so a warm start
        # behaves as before and only gradually learns where committing pays
        w, b = sd["actor.out.weight"], sd["actor.out.bias"]
        hb = []
        for k, d in enumerate(HOLD_HEAD_DIMS):
            col = torch.zeros(d, dtype=b.dtype, device=b.device)
            col[0] = HOLD_NO_HOLD_BIAS[k]
            hb.append(col)
        sd["actor.out.weight"] = torch.cat([w, torch.zeros((sum(HOLD_HEAD_DIMS), w.shape[1]), dtype=w.dtype, device=w.device)], dim=0)
        sd["actor.out.bias"] = torch.cat([b] + hb)
    return sd


def grow_state_dict(state_dict: dict, hidden: int) -> dict:
    """The same network with ``hidden`` units instead of its own h, a multiple of it: every unit stands there several times, and what the next layer reads from it is split up among its
    copies in unequal random shares. It answers as before (the layer norms see the same mean and variance), but the copies get different gradients and part ways."""
    sd = dict(state_dict)
    h = int(sd["actor.out.weight"].shape[1])
    if h == hidden:
        return sd
    if hidden % h:
        raise ValueError(f"a network of {h} units can only grow to a multiple of that, not to {hidden}")
    k, gen = hidden // h, torch.Generator().manual_seed(h + hidden)

    def rows(w: torch.Tensor) -> torch.Tensor:
        return torch.cat([w] * k)

    def cols(w: torch.Tensor) -> torch.Tensor:  # the units are the columns, in blocks of h
        out = []
        for part in w.split(h, dim=1):
            share = 1.0 / k + 0.5 / k * torch.randn((k, *part.shape), generator=gen).to(part)
            share = share - (share.sum(0, keepdim=True) - 1.0) / k
            out += [part * s for s in share]
        return torch.cat(out, dim=1)

    for net in ("actor", "critic"):
        p = lambda name: f"{net}.{name}"  # noqa: E731, B023
        sd[p("enc.0.weight")] = rows(sd[p("enc.0.weight")])
        sd[p("enc.3.weight")] = rows(cols(sd[p("enc.3.weight")]))
        for w in ("gru.weight_ih_l0", "gru.weight_hh_l0"):  # three gates one below the other
            sd[p(w)] = torch.cat([rows(g) for g in cols(sd[p(w)]).split(h)])
        for b in ("gru.bias_ih_l0", "gru.bias_hh_l0"):
            sd[p(b)] = torch.cat([rows(g) for g in sd[p(b)].split(h)])
        sd[p("post.0.weight")] = rows(cols(sd[p("post.0.weight")]))
        for name in ("enc.0.bias", "enc.1.weight", "enc.1.bias", "enc.3.bias", "enc.4.weight", "enc.4.bias", "post.0.bias", "post.1.weight", "post.1.bias"):
            sd[p(name)] = rows(sd[p(name)])
        sd[p("out.weight")] = cols(sd[p("out.weight")])
        if p("level.weight") in sd:
            sd[p("level.weight")] = torch.cat([torch.cat([part] * k, 1) for part in sd[p("level.weight")].split(h, 1)], 1)
            sd[p("more.0.weight")], sd[p("more.3.weight")] = rows(cols(sd[p("more.0.weight")])), rows(cols(sd[p("more.3.weight")]))
            for name in ("more.0.bias", "more.1.weight", "more.1.bias", "more.3.bias"):
                sd[p(name)] = rows(sd[p(name)])
        if p("notes.weight") in sd:
            sd[p("notes.weight")] = cols(sd[p("notes.weight")])
    return sd


def load_weights(policy: "AsymmetricRecurrentActorCritic", state_dict: dict) -> None:
    """A checkpoint of this layout or an older, narrower or smaller one. The parts it doesn't have yet (level, notes) stay as they are made, which changes nothing it does."""
    sd = grow_state_dict(adapt_input_dims(state_dict, policy), policy.hidden_dim)
    own = policy.state_dict()
    new = {k: v for k, v in own.items() if k.split(".")[1] in ("level", "more", "notes") and k not in sd}
    policy.load_state_dict({k: v for k, v in {**sd, **new}.items() if k in own or k.split(".")[1] != "notes"})


def policy_from_state_dict(state_dict: dict, device, hidden_dim: int | None = None) -> "AsymmetricRecurrentActorCritic":
    """Build the current-layout policy a checkpoint fits (with public memory if it was trained with it) and load it.
    Envs for it need SimConfig(public_memory=policy.mem_dim > 0)."""
    from ucnrl.sim.public_memory import SIM_OBS_DIM as BASE_OBS, mem_version_for_dim

    obs_dim, priv_dim = policy_dims_from_state_dict(state_dict)
    hold = int(state_dict["actor.out.weight"].shape[0]) == HOLD_TOTAL_ACTION_LOGITS
    extra = max(0, obs_dim - BASE_OBS)
    mem = extra - (HOLD_OBS_DIM if hold else 0)
    ver = mem_version_for_dim(mem) if mem else 0
    hid = int(hidden_dim or state_dict["actor.out.weight"].shape[1])
    pol = AsymmetricRecurrentActorCritic(obs_dim=BASE_OBS + extra, priv_dim=max(308, priv_dim), hidden_dim=hid, mem_dim=extra, mem_version=ver,
                                         action_hold=hold, by_level="actor.level.weight" in state_dict,
                                         notes=int(state_dict["actor.notes.weight"].shape[0]) if "actor.notes.weight" in state_dict else 0).to(device)
    load_weights(pol, state_dict)
    return pol


def check_mem_version(ckpt: dict) -> None:
    """Fail closed when a public-memory checkpoint was trained with a tracker revision this code can't reproduce
    (retired v1, or a width that doesn't match its recorded revision). A memory checkpoint without mem_version is v1."""
    from ucnrl.sim.public_memory import MEM_DIMS, SIM_OBS_DIM

    obs_dim, _ = policy_dims_from_state_dict(ckpt["policy"])
    hold = int(ckpt["policy"]["actor.out.weight"].shape[0]) == HOLD_TOTAL_ACTION_LOGITS
    mem = obs_dim - SIM_OBS_DIM - (HOLD_OBS_DIM if hold else 0)
    if mem <= 0:
        return
    trained = int((ckpt.get("cfg") or {}).get("mem_version") or 1)
    if MEM_DIMS.get(trained) != mem:
        raise ValueError(f"checkpoint trained with public-memory v{trained} ({mem} features); "
                         f"supported revisions: {MEM_DIMS}")


def policy_dims_from_state_dict(state_dict: dict) -> Tuple[int, int]:
    """(obs_dim, priv_dim) a checkpoint was trained with (encoder input minus its action one-hot)."""
    n_l = int(state_dict["actor.out.weight"].shape[0])
    return (int(state_dict["actor.enc.0.weight"].shape[1]) - n_l,
            int(state_dict["critic.enc.0.weight"].shape[1]) - n_l)


class AsymmetricRecurrentActorCritic(nn.Module):
    """Fair-play recurrent Actor + privileged recurrent Critic for UCN."""

    def __init__(self, obs_dim: int = 148, priv_dim: int = 308, hidden_dim: int = 256, mem_dim: int = 0,
                 mem_version: int = 0, action_hold: bool = False, by_level: bool = False, notes: int = 0) -> None:
        super().__init__()
        # obs_dim includes mem_dim actor-only inputs at the end: public memory (ucnrl/sim/public_memory.py) and, with
        # action_hold, the remaining hold time (ucnrl/sim/action_hold.py)
        self.obs_dim = obs_dim
        self.mem_dim = mem_dim
        self.mem_version = mem_version  # tracker revision the memory inputs follow (0 = none)
        self.action_hold = bool(action_hold)
        self.head_dims = HOLD_ACTION_HEAD_DIMS if self.action_hold else ACTION_HEAD_DIMS
        self.num_heads = len(self.head_dims)
        self.n_logits = sum(self.head_dims)
        self.priv_dim = priv_dim
        self.hidden_dim = hidden_dim

        self.by_level, self.notes = bool(by_level), int(notes)
        at = (-1, -1)
        if by_level:  # both get the night's level from the public memory (v7 and later), the critic behind its own state
            from ucnrl.sim.public_memory import MEM_DIMS, V7_FROM

            if mem_version < 7:
                raise ValueError("a network for many levels reads the level from public memory v7 or later")
            at = (obs_dim - mem_dim + V7_FROM, priv_dim - (MEM_DIMS[mem_version] - V7_FROM))
        self.actor = RecurrentHeadNet(obs_dim + self.n_logits, hidden_dim, self.n_logits, out_gain=0.01, level_at=at[0], notes=self.notes)
        self.critic = RecurrentHeadNet(priv_dim + self.n_logits, hidden_dim, 1, out_gain=1.0, level_at=at[1])
        if self.action_hold:  # fresh policies also start with holds rare (see HOLD_NO_HOLD_BIAS)
            with torch.no_grad():
                s = TOTAL_ACTION_LOGITS
                for k, d in enumerate(HOLD_HEAD_DIMS):
                    self.actor.out.bias[s] = HOLD_NO_HOLD_BIAS[k]
                    s += d

    def prepare(self) -> None:
        """Put the constants of the action heads on the policy's device (a recorded step can't fetch them from the CPU)."""
        dev = self.actor.out.weight.device
        encode_actions_onehot(torch.zeros((1, self.num_heads), dtype=torch.int64, device=dev))
        with torch.no_grad():
            self.actor.out(self.actor.out.weight.new_zeros((1, self.hidden_dim)))  # the first matrix product sets up cuBLAS

    def init_hidden(self, batch_size: int, device: torch.device) -> Tuple[torch.Tensor, torch.Tensor]:
        h_a = torch.zeros((batch_size, self.hidden_dim), dtype=torch.float32, device=device)
        h_c = torch.zeros((batch_size, self.hidden_dim), dtype=torch.float32, device=device)
        return h_a, h_c

    @staticmethod
    def _sample_masked_factored(
        logits: torch.Tensor,
        action_mask: torch.Tensor,
        deterministic: bool,
        mon_temp: float = 1.0,
        mon_temp_flag: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-tensor masked factored sampling (exact on-policy temperature scaling on MON_UP head 9)."""
        if mon_temp > 1.0 and not deterministic and mon_temp_flag is not None:
            logits = _with_mon_temp(logits, mon_temp, mon_temp_flag)
        masked = logits.float().masked_fill(~action_mask, -1e9)
        noise = None if deterministic else -torch.log(-torch.log(torch.rand_like(masked).clamp_(1e-7, 1.0 - 1e-7)))
        acts, logp = [], 0.0
        for _, n, s, d in _GROUPS_BY_WIDTH[logits.shape[-1]]:
            lp = F.log_softmax(masked[..., s:s + n * d].unflatten(-1, (n, d)), dim=-1)  # [..., heads, choices]
            a = (lp if noise is None else lp + noise[..., s:s + n * d].unflatten(-1, (n, d))).argmax(dim=-1)
            acts.append(a)
            logp = logp + lp.gather(-1, a.unsqueeze(-1)).squeeze(-1).sum(dim=-1)
        return torch.cat(acts, dim=-1), logp

    @staticmethod
    def _away(logits: torch.Tensor, anchor: torch.Tensor, action_mask: torch.Tensor) -> torch.Tensor:
        """Mean KL per step from the player with the logits ``anchor``, over the legal choices of all heads."""
        new, old = (x.float().masked_fill(~action_mask, -1e9) for x in (logits, anchor))
        kl = 0.0
        for _, n, s, d in _GROUPS_BY_WIDTH[logits.shape[-1]]:
            p, q = (F.log_softmax(x[..., s:s + n * d].unflatten(-1, (n, d)), dim=-1) for x in (old, new))
            kl = kl + (p.exp() * (p - q).clamp(min=-1e4, max=1e4)).sum(dim=(-1, -2))
        return kl.mean()

    @staticmethod
    def _eval_masked_factored(
        logits: torch.Tensor,
        action_mask: torch.Tensor,
        actions: torch.Tensor,
        mon_temp: float = 1.0,
        mon_temp_flag: torch.Tensor | None = None,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Pure-tensor exact log_prob (summed) and per-head entropy [..., NUM_ACTION_HEADS] of the 10 factored heads."""
        if mon_temp > 1.0 and mon_temp_flag is not None:
            logits = _with_mon_temp(logits, mon_temp, mon_temp_flag)
        masked = logits.float().masked_fill(~action_mask, -1e9)
        ents, logp = [], 0.0
        for h, n, s, d in _GROUPS_BY_WIDTH[logits.shape[-1]]:
            lp = F.log_softmax(masked[..., s:s + n * d].unflatten(-1, (n, d)), dim=-1)  # [..., heads, choices]
            logp = logp + lp.gather(-1, actions[..., h:h + n].unsqueeze(-1)).squeeze(-1).sum(dim=-1)
            ents.append(-(lp.exp() * lp.clamp(min=-1e4)).sum(dim=-1))
        return logp, torch.cat(ents, dim=-1)

    @torch.no_grad()
    def act_and_value(
        self,
        obs: torch.Tensor,
        priv: torch.Tensor,
        action_mask: torch.Tensor,
        prev_actions: torch.Tensor,
        h_actor: torch.Tensor,
        h_critic: torch.Tensor,
        prev_done: torch.Tensor | None = None,
        deterministic: bool = False,
        mon_temp: float = 1.0,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pa_oh = encode_actions_onehot(prev_actions)
        if prev_done is not None:
            pa_oh = pa_oh * (~prev_done).float().unsqueeze(-1)
        logits, h_a = self.actor.step(torch.cat([obs, pa_oh], dim=-1), h_actor, prev_done)
        val, h_c = self.critic.step(torch.cat([priv, pa_oh], dim=-1), h_critic, prev_done)
        # Training-only exploration gate on public evidence only (monitor up, Plushtrap not on screen, not on CAM 02 or 06:
        # the static hides him for the first frames there),
        # so identical observations always get the same sampling distribution
        mon_flag = (
            (obs[:, 43] > 0.5) & (obs[:, 119] < 0.5) & (obs[:, 49] < 0.5) & (obs[:, 53] < 0.5)
            if mon_temp > 1.0
            else None
        )
        acts, logp = self._sample_masked_factored(logits, action_mask, deterministic, mon_temp, mon_flag)
        return acts, logp, val.squeeze(-1), h_a, h_c

    @torch.no_grad()
    def odds(self, obs: torch.Tensor, prev_actions: torch.Tensor, h_actor: torch.Tensor, prev_done: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """The actor's logits for one step, before the mask, and its next state."""
        pa_oh = encode_actions_onehot(prev_actions) * (~prev_done).float().unsqueeze(-1)
        return self.actor.step(torch.cat([obs, pa_oh], dim=-1), h_actor, prev_done)

    @torch.no_grad()
    def act_only(
        self,
        obs: torch.Tensor,
        action_mask: torch.Tensor,
        prev_actions: torch.Tensor,
        h_actor: torch.Tensor,
        prev_done: torch.Tensor | None = None,
        deterministic: bool = False,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        pa_oh = encode_actions_onehot(prev_actions)
        if prev_done is not None:
            pa_oh = pa_oh * (~prev_done).float().unsqueeze(-1)
        logits, h_a = self.actor.step(torch.cat([obs, pa_oh], dim=-1), h_actor, prev_done)
        acts, _ = self._sample_masked_factored(logits, action_mask, deterministic)
        return acts, h_a

    def values_seq(self, priv_seq: torch.Tensor, prev_act_seq: torch.Tensor, done_seq: torch.Tensor, h_c0: torch.Tensor,
                   resets: Tuple[torch.Tensor, ...] | None = None) -> torch.Tensor:
        """[T, B] critic values of a window."""
        pa_oh = encode_actions_onehot(prev_act_seq, priv_seq.dtype) * (~done_seq).to(priv_seq.dtype).unsqueeze(-1)
        return self.critic.forward_seq(torch.cat([priv_seq, pa_oh], dim=-1), h_c0, done_seq, resets=resets)[0].float().squeeze(-1)

    def evaluate_sequences(
        self,
        obs_seq: torch.Tensor,
        priv_seq: torch.Tensor | None,
        mask_seq: torch.Tensor,
        prev_act_seq: torch.Tensor,
        act_seq: torch.Tensor,
        done_seq: torch.Tensor,
        h_a0: torch.Tensor,
        h_c0: torch.Tensor | None,
        mon_temp: float = 1.0,
        teach_seq: torch.Tensor | None = None,
        bc_norm: str = "label",
        resets: Tuple[torch.Tensor, ...] | None = None,
        notes_seq: torch.Tensor | None = None,
        anchor_seq: torch.Tensor | None = None,
        care_seq: torch.Tensor | None = None,
        bc_heads: Tuple[float, ...] | None = None,
    ):
        """Returns (logp, per-head entropy, values), plus the mean NLL of the teacher labels when `teach_seq`
        ([T, B, 2] long: monitor head 9, mask head 6; -1 = no label; or [T, B, heads], a whole policy's actions) is given. Without ``priv_seq`` the values are None: actor and
        critic share no weights, so a training step can finish one before it starts the other (``values_seq``) in half the memory."""
        pa_oh = encode_actions_onehot(prev_act_seq, obs_seq.dtype) * (~done_seq).to(obs_seq.dtype).unsqueeze(-1)
        resets = reset_map(done_seq) if resets is None else resets
        fs = self.actor.forward_seq(torch.cat([obs_seq, pa_oh], dim=-1), h_a0, done_seq, teach_seq is not None, resets)
        logits = fs[0]
        values = None if priv_seq is None else self.values_seq(priv_seq, prev_act_seq, done_seq, h_c0, resets)
        mon_flag = (
            (obs_seq[..., 43] > 0.5)
            & (obs_seq[..., 119] < 0.5)
            & (obs_seq[..., 49] < 0.5)
            & (obs_seq[..., 53] < 0.5)
            if mon_temp > 1.0
            else None
        )
        logp, ent = self._eval_masked_factored(logits, mask_seq, act_seq, mon_temp, mon_flag)
        self.away = None if anchor_seq is None else self._away(logits, anchor_seq, mask_seq)
        if teach_seq is None:
            return logp, ent, values
        # what the script keeps in mind, read off the recurrent state ([T, B, notes] between 0 and 1): each step says what should be remembered by now, so remembering for
        # minutes is learned although the gradient reaches back two seconds
        kept = () if notes_seq is None else (F.binary_cross_entropy_with_logits(self.actor.notes(fs[3]).float(), notes_seq.float()),)
        if teach_seq.shape[-1] == self.num_heads and bc_norm == "heads":  # a teacher with an opinion on some heads now and then (windows.WindowTeacher)
            tot = cnt = torch.zeros((), dtype=torch.float32, device=logits.device)
            for head, (s, e) in enumerate(_HEAD_SLICES[: self.num_heads]):
                lab = teach_seq[..., head]
                # over every option, legal or not: where the teacher's hand was forced the mask holds nothing else
                nll = F.cross_entropy(logits[..., s:e].float().reshape(-1, e - s), lab.clamp(min=0).reshape(-1), reduction="none").view(lab.shape)
                # a press or a shut door is a few frames among hundreds, but a press that comes two frames early can be death: not too much weight on it
                w = (lab >= 0).float() * torch.where(lab > 0, 1.0 if head in (4, 5) else 3.0, 1.0) * (3.0 if head == 9 else 1.0)
                if care_seq is not None:  # (which steps matter most: ppo.PPOConfig.bc_care)
                    w = w * care_seq
                if bc_heads is not None:  # (ppo.PPOConfig.bc_heads)
                    w = w * bc_heads[head]
                tot, cnt = tot + (nll * w).sum(), cnt + w.sum()
            return (logp, ent, values, tot / cnt.clamp(min=1.0), *kept)
        if teach_seq.shape[-1] == self.num_heads:  # what a whole policy would do (teacher.PolicyTeacher): everything may learn from it
            said = (teach_seq[..., 0] >= 0).float()
            teach_logp = self._eval_masked_factored(logits, mask_seq, teach_seq.clamp(min=0), mon_temp, mon_flag)[0]
            return logp, ent, values, -(teach_logp * said).sum() / said.sum().clamp(min=1.0)
        # The imitation gradient reaches only the actor's output rows (trunk features detached), so a strong label on
        # a few states can't reshape the shared representation the other heads rely on.
        z = fs[2].detach()
        tot = torch.zeros((), dtype=torch.float32, device=logits.device)
        cnt = torch.zeros((), dtype=torch.float32, device=logits.device)
        for col, head in enumerate((9, 6)):
            s, e = _HEAD_SLICES[head]
            lab = teach_seq[..., col]
            # bias detached: the labels are rare, and Adam would turn even a tiny loss into a full-size step on a
            # state-independent bias (it raised CAM 05 everywhere in ucn_v6b_teach)
            head_logits = F.linear(z, self.actor.out.weight[s:e], self.actor.out.bias[s:e].detach())
            lp = F.log_softmax(head_logits.float().masked_fill(~mask_seq[..., s:e], -1e9), dim=-1)
            valid = (lab >= 0).float()
            nll = -lp.gather(-1, lab.clamp(min=0).unsqueeze(-1)).squeeze(-1)
            tot = tot + (nll * valid).sum()
            cnt = cnt + valid.sum()
        # "label": mean NLL over labelled steps (scale ignores how rare labels are); "all": sum over every step in the
        # minibatch, so a label weighs like one PPO sample times bc_coef
        denom = cnt.clamp(min=1.0) if bc_norm == "label" else float(teach_seq[..., 0].numel())
        return logp, ent, values, tot / denom

    def actor_param_count(self) -> int:
        return sum(p.numel() for p in self.actor.parameters())

    def total_param_count(self) -> int:
        return sum(p.numel() for p in self.parameters())
