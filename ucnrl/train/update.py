"""One PPO gradient step on a minibatch of whole windows, recorded once as a CUDA graph and replayed.

cuDNN launches several GPU kernels for each of the window's hundreds of time steps, forward and backward, and at our small
network size launching them takes longer than running them. The recording leaves only the running.
"""

from __future__ import annotations

from typing import Dict, List, Optional, Tuple

import torch
import torch.nn as nn

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims, reset_map
from ucnrl.sim.constants import NUM_ACTION_HEADS


def head_weights(spec: str) -> Optional[Tuple[float, ...]]:
    """"3,1,..." -> a weight for every action head, left door to monitor; None if they are all 1."""
    if not spec:
        return None
    out = tuple(float(x) for x in spec.split(","))
    if len(out) != NUM_ACTION_HEADS or not all(0.0 <= x < float("inf") for x in out) or not any(out):
        raise ValueError(f"bad --bc-heads {spec!r}: {NUM_ACTION_HEADS} weights, none below 0 and not all 0")
    return None if all(x == 1.0 for x in out) else out


STATS = ("pg", "vf", "ent", "kl", "bc", "notes", "away")


def make_optimizer(policy: AsymmetricRecurrentActorCritic, lr: float) -> torch.optim.Adam:
    """Adam whose learning rates (the player's, the critic's) and step count live on the GPU, so that a recorded step can use them."""
    dev = next(policy.parameters()).device
    groups = [{"params": list(net.parameters()), "lr": torch.tensor(lr, device=dev)} for net in (policy.actor, policy.critic)]
    return torch.optim.Adam(groups, lr=torch.tensor(lr, device=dev), eps=1e-5, fused=True, capturable=True)


def load_optimizer(optimizer: torch.optim.Adam, state: dict, policy: Optional[AsymmetricRecurrentActorCritic] = None) -> None:
    """``policy``: it may have more inputs than the one that the state belongs to; what is known of their weights is nothing, as at the start."""
    if policy is not None:
        names = [f"{net}.{k}" for net in ("actor", "critic") for k, _ in getattr(policy, net).named_parameters()]
        kept = {i: dict(s) for i, s in state["state"].items()}
        for part in ("exp_avg", "exp_avg_sq"):
            wide = adapt_input_dims({names[i]: s[part] for i, s in kept.items()}, policy)
            for i, s in kept.items():
                s[part] = wide[names[i]]
        state = {**state, "state": kept}
    if len(state["param_groups"]) == 1:  # from before the critic had a rate of its own: the player's weights came first
        g, n = state["param_groups"][0], len(optimizer.param_groups[0]["params"])
        state = {**state, "param_groups": [{**g, "params": g["params"][:n]}, {**g, "params": g["params"][n:]}]}
    optimizer.load_state_dict(state)
    for g in optimizer.param_groups:
        dev = g["params"][0].device
        g.update(lr=torch.as_tensor(g["lr"], dtype=torch.float32, device=dev), fused=True, capturable=True)
        for p in g["params"]:
            if p in optimizer.state:
                optimizer.state[p]["step"] = torch.as_tensor(optimizer.state[p]["step"], dtype=torch.float32).to(dev)


class PPOUpdate:
    """``buf``: the rollout's [T, N] buffers, with ``adv``, ``ret`` and the recurrent states ``h0_a`` / ``h0_c`` [N, H].

    With [W x N, H] states the rollout is cut into W windows one after the other, each trained from the state it began with: window w of row n
    is sequence w x N + n, and the gradient doesn't reach over a cut. Windows of a whole rollout go through cuDNN, where a night that ends
    inside costs a second pass over the window; shorter ones step by step, where it costs nothing (nights at high AI levels can last a second)."""

    def __init__(self, policy: AsymmetricRecurrentActorCritic, optimizer: torch.optim.Adam, buf: Dict[str, torch.Tensor], cfg,
                 amp_dtype: Optional[torch.dtype], record: bool = True) -> None:
        self.policy, self.opt, self.buf, self.cfg, self.amp, self.record = policy, optimizer, buf, cfg, amp_dtype, record
        self.ent_coef = torch.zeros((), device=buf["obs"].device)
        self.bc_coef = torch.zeros_like(self.ent_coef)
        self.pg_coef = torch.ones_like(self.ent_coef)
        self.anchor = torch.zeros_like(self.ent_coef)  # weight of the KL from the player he was when the reward took over (buf["ref"])
        self.adv_std = torch.zeros_like(self.ent_coef)  # advantages are never scaled up beyond this, so minibatches in which nothing is at stake stay quiet
        self.mon_temp, self.bc, self.critic, self.actor = 1.0, False, True, True
        self.bc_heads = head_weights(getattr(cfg, "bc_heads", ""))
        self.N = buf["obs"].shape[1]
        self.W = buf["h0_a"].shape[0] // self.N
        self.graph: Optional[torch.cuda.CUDAGraph] = None
        self.key = None
        self.warm = False  # one plain step has been taken

    def set(self, lr: float, ent_coef: float, mon_temp: float, bc: float, pg: float = 1.0, critic: bool = True, actor: bool = True, critic_lr: float = 0.0) -> None:
        """``critic``: False leaves it out, for updates that only imitate; ``actor``: False leaves the player as he is while the critic gets to know him."""
        if (critic, actor) != (self.critic, self.actor):
            self.warm = False  # a net that joins now gets its optimizer state in a plain step: made inside a recorded one, every replay would set it back to zero
        self.critic, self.actor = critic, actor
        for g, rate in zip(self.opt.param_groups, (lr, critic_lr or lr)):
            g["lr"].fill_(rate)
        self.ent_coef.fill_(ent_coef)
        self.bc_coef.fill_(bc)
        self.pg_coef.fill_(pg)
        self.mon_temp, self.bc = mon_temp, bc > 0.0

    def _cut(self, name: str, idx: torch.Tensor) -> torch.Tensor:
        """[steps, len(idx), ...]"""
        x = self.buf[name]
        if self.W == 1:
            return x[:, idx]
        x = x.view(self.W, x.shape[0] // self.W, *x.shape[1:])
        return x[torch.div(idx, self.N, rounding_mode="floor"), :, idx % self.N].transpose(0, 1)

    def __call__(self, idx: torch.Tensor) -> List[float]:
        """One step on the rows ``idx``; returns the ``STATS``."""
        done = self._cut("done", idx)
        # the very first step creates the optimizer's state and fills caches, so it can't be a recorded one, not even when the
        # optimizer came from a checkpoint
        if not self.record or not self.warm:
            self.warm = True
            return self._step(idx, reset_map(done) if self.W == 1 else False).tolist()
        n = int(done[1:].sum()) if self.W == 1 else 0
        if self.key is None or self.key[:3] != (len(idx), self.mon_temp, (self.bc, self.critic, self.actor)) or n > self.key[3]:
            self._record(idx, 8 * ((n + 8) // 8 + 1))  # every spare row costs time, every new recording a third of a second
        self.idx.copy_(idx)
        if self.W == 1:
            for home, x in zip(self.resets, reset_map(done, pad=self.key[3])):
                home.copy_(x)
        self.graph.replay()
        return self.stats.tolist()

    def _record(self, idx: torch.Tensor, room: int) -> None:
        self.graph = self.stats = None  # frees the old recording's memory first
        self.opt.zero_grad(set_to_none=True)
        self.idx = idx.clone()
        self.resets = tuple(x.clone() for x in reset_map(torch.zeros_like(self._cut("done", idx)), pad=room)) if self.W == 1 else False
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            self.stats = self._step(self.idx, self.resets)
        self.graph, self.key = graph, (len(idx), self.mon_temp, (self.bc, self.critic, self.actor), room)

    def _step(self, idx: torch.Tensor, resets) -> torch.Tensor:
        cfg = self.cfg
        amp = lambda: torch.amp.autocast("cuda", dtype=self.amp or torch.bfloat16, enabled=self.amp is not None)  # noqa: E731
        prev, done = self._cut("prev", idx).long(), self._cut("done", idx)
        self.opt.zero_grad(set_to_none=True)

        # The actor's graph is gone before the critic's is built: they share no weights, and both at once overflowed 12 GB
        pg_loss = vf_loss = ent_loss = kl = bc_loss = kept = away = torch.zeros((), device=prev.device)
        if self.actor:
            pg_loss, ent_loss, kl, bc_loss, kept, away = self._actor(idx, prev, done, resets, amp)
        if not self.critic:
            nn.utils.clip_grad_norm_(self.policy.actor.parameters(), cfg.max_grad_norm)
            self.opt.step()
            return torch.stack([x.detach().float() for x in (pg_loss, vf_loss, ent_loss, kl, bc_loss, kept, away)])
        with amp():
            val = self.policy.values_seq(self._cut("priv", idx), prev, done, self.buf["h0_c"][idx], resets)
        vf_loss = 0.5 * ((val - self._cut("ret", idx)) ** 2).mean()  # (not clipped: returns go from -2.5 to 12, and it would move by 0.15 an update)
        (cfg.vf_coef * vf_loss).backward()

        # (each its own length: the critic's gradient, which is the larger one, must not make the player's steps shorter)
        for net in (self.policy.actor, self.policy.critic):
            nn.utils.clip_grad_norm_(net.parameters(), cfg.max_grad_norm)
        self.opt.step()
        return torch.stack([x.detach().float() for x in (pg_loss, vf_loss, ent_loss, kl, bc_loss, kept, away)])

    def _actor(self, idx: torch.Tensor, prev: torch.Tensor, done: torch.Tensor, resets, amp) -> tuple:
        """The player's losses, already sent backward: what the reward says, entropy, KL and imitation."""
        cfg = self.cfg
        adv, old_logp, obs = (self._cut(k, idx) for k in ("adv", "logp", "obs"))
        adv = (adv - adv.mean()) / torch.maximum(adv.std(), self.adv_std).clamp(min=1e-8)
        notes = self.bc and "notes" in self.buf
        with amp():
            out = self.policy.evaluate_sequences(
                obs, None, self._cut("mask", idx), prev, self._cut("act", idx).long(), done, self.buf["h0_a"][idx], None, mon_temp=self.mon_temp,
                teach_seq=self._cut("teach", idx).long() if self.bc else None, bc_norm=cfg.bc_norm, resets=resets, notes_seq=self._cut("notes", idx) if notes else None,
                anchor_seq=self._cut("ref", idx) if "ref" in self.buf else None, care_seq=self._cut("care", idx) if self.bc and "care" in self.buf else None, bc_heads=self.bc_heads)
        logp, ent = out[:2]
        bc_loss = out[3] if self.bc else logp.new_zeros(())

        logratio = logp - old_logp
        ratio = logratio.exp()
        clipped = torch.clamp(ratio, 1.0 - cfg.clip_coef, 1.0 + cfg.clip_coef)
        pg_loss = torch.max(-adv * ratio, -adv * clipped).mean()
        # Mean per-head entropy; the boosts apply to the monitor head only (head 9): screen up / screen down
        ent_sum = ent.sum(dim=-1)
        for mult, slot in ((cfg.mon_ent_mult, 43), (cfg.mon_down_ent_mult, 41)):
            if mult > 1.0:
                ent_sum = ent_sum + (mult - 1.0) * (obs[..., slot] > 0.5).float() * ent[..., 9]
        ent_loss = ent_sum.mean() / float(NUM_ACTION_HEADS)
        loss = self.pg_coef * (pg_loss - self.ent_coef * ent_loss) + self.bc_coef * bc_loss
        if notes:
            loss = loss + cfg.notes_coef * out[4]
        away, self.policy.away = self.policy.away, None
        if away is not None:
            loss = loss + self.anchor * away
        loss.backward()
        kl = ((ratio - 1.0) - logratio).mean()
        return tuple(x.detach() for x in (pg_loss, ent_loss, kl, bc_loss, out[4] if notes else torch.zeros_like(bc_loss), torch.zeros_like(bc_loss) if away is None else away))
