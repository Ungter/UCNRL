"""Decision steps recorded once as a CUDA graph and replayed.

One step of policy + simulator + memory is a few hundred small GPU kernels, and launching them one by one from Python costs far
more than running them (at 1,024 rows the GPU waited for one CPU core). ``StepGraph`` records ``steps`` of them and replays
the recording with a single call. Everything inside must stay on the GPU (no ``.item()``, no shapes that depend on data).

Tensors the steps carry over live at fixed addresses: ``state`` (observations, hidden states ...) and every tensor attribute
of the ``owners`` (action delay, public memory), which may assign new tensors to their attributes as usual.
"""

from __future__ import annotations

from typing import Callable, Dict, Iterable, List, Tuple

import torch

from ucnrl.sim.constants import FOXY_RISK, FOXY_STAY


def step_owners(env) -> Tuple[List[object], List[torch.Generator]]:
    """The objects of a FastCUDAUCNEnv or CohortEnv that hold tensors between steps, and their random generators."""
    envs = getattr(env, "envs", None) or [env]
    delays = [e._delay for e in envs if e._delay is not None]
    return [o for o in [getattr(env, "mem", None), getattr(env, "reflex", None), getattr(env, "ears", None), getattr(env, "eyes", None), *delays] if o is not None], [d.gen for d in delays]


def can_record(env) -> bool:
    return torch.cuda.is_available() and getattr(env, "hold", None) is None  # holds use masks with data-dependent shapes


class StepGraph:
    def __init__(self, body: Callable[[Dict[str, torch.Tensor]], Dict[str, torch.Tensor]], state: Dict[str, torch.Tensor],
                 owners: Iterable[object] = (), generators: Iterable[torch.Generator] = ()) -> None:
        self.state = {k: v.clone() for k, v in state.items()}
        self.slots = [(o, n, t) for o in owners for n, t in list(vars(o).items()) if isinstance(t, torch.Tensor)]
        self.graph = torch.cuda.CUDAGraph()
        for g in generators:
            self.graph.register_generator_state(g)
        with torch.no_grad(), torch.cuda.graph(self.graph):  # records only: nothing advances here
            out = body(dict(self.state))
            self._settle([(self.state[k], v) for k, v in out.items()] + [(t, getattr(o, n)) for o, n, t in self.slots])
        self._rebind()

    @staticmethod
    def _settle(pairs: List[Tuple[torch.Tensor, torch.Tensor]]) -> None:
        """Copy new values home. A value that lives in another tensor's home is cloned first: copies must not overtake it."""
        homes = {t.untyped_storage().data_ptr() for t, _ in pairs}
        todo = [(t, v.clone() if v.untyped_storage().data_ptr() in homes else v) for t, v in pairs if v is not t]
        for t, v in todo:
            t.copy_(v)

    def _rebind(self) -> None:
        for o, n, t in self.slots:
            setattr(o, n, t)

    @torch.no_grad()
    def load(self, **state: torch.Tensor) -> None:
        """Take over changes made outside the recording: new state values, and whatever the owners now hold."""
        self._settle([(self.state[k], v) for k, v in state.items()] + [(t, getattr(o, n)) for o, n, t in self.slots])
        self._rebind()

    def run(self, times: int = 1) -> Dict[str, torch.Tensor]:
        for _ in range(times):
            self.graph.replay()
        return self.state


def actor_steps(policy, env, steps: int, deterministic: bool = False, amp_dtype=None):
    """Body for ``StepGraph``: the actor plays ``steps`` decisions. state: obs, mask, h, prev, done -> the same, plus whatever
    of priv / won / death / surv / pwr / odds (what SimConfig.foxy_soft leaves of a night) the caller put into the state."""
    policy.prepare()

    def body(s: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        with torch.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            for _ in range(steps):
                act, s["h"] = policy.act_only(s["obs"], s["mask"], s["prev"], s["h"], prev_done=s["done"], deterministic=deterministic)
                obs, priv, mask, _, done, info = env.step(act)
                s.update(obs=obs, mask=mask, prev=act, done=done)
                for k, v in (("priv", priv), ("won", info["won"]), ("death", info["death_cause"]), ("surv", info["survival_sec"]),
                             ("pwr", info["power_pct"])):
                    if k in s:
                        s[k] = v
                if "odds" in s:  # (a night that is over stands still and reports nothing any more)
                    s["odds"] = torch.where(info["death_cause"] == FOXY_RISK, s["odds"] * FOXY_STAY, s["odds"])
        return s

    return body
