"""How far back does a network's own memory (the GRU state) reach, and how much does it lean on the public memory? On the graphics card, recorded steps.

    python tools/probes/memory_window.py checkpoints/live/u37_400.pt

"Window K": a second copy of the state, begun later, takes over every K seconds, so that the state never holds more than K to 2K seconds and, but for the night's first K, never less
than K. "public 0": the inputs of sim/public_memory.py at zero, except the night's level, which chooses the network's own gains. The first run was that of v58 (log, 2026-12-25 18:45 ET).
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from tools.probes.copy_eval import KEYS  # noqa: E402
from ucnrl.agents.policy import policy_from_state_dict  # noqa: E402
from ucnrl.sim.cohort_env import CohortEnv  # noqa: E402
from ucnrl.sim.constants import FOXY_RISK, FOXY_STAY, NIGHT_FRAMES  # noqa: E402
from ucnrl.sim.env import SimConfig  # noqa: E402
from ucnrl.train.step_graph import StepGraph, step_owners  # noqa: E402

BASE = 148  # inputs that are no public memory
ARMS = {"nothing changed": (0, False), **{f"window {k:g} s": (round(k * 60), False) for k in (60, 20, 10, 5, 2.5, 1, 0.3, 0.1)},
        "state blanked": (-1, False), "public 0": (0, True), "public 0, window 1 s": (60, True)}


@torch.no_grad()
def play(ck: dict, window: int, dark: bool, levels: list, nights: list, seed: int, stir: float) -> dict:
    dev = torch.device("cuda")
    pol = policy_from_state_dict(ck["policy"], dev).eval()
    ai = torch.cat([torch.full((k,), lv, dtype=torch.int32, device=dev) for lv, k in zip(levels, nights)])
    n = len(ai)
    torch.manual_seed(seed)
    env = CohortEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=True, auto_reset=False, seed=seed, public_memory=True, mem_version=pol.mem_version, foxy_soft=True,
                              stir=stir, **{k: ck["cfg"][k] for k in KEYS}), [(0, n, {})], ai.unsqueeze(1).expand(n, 50).contiguous())
    obs, _, mask = env.reset()
    keep = torch.ones(pol.obs_dim, device=dev)
    if dark:
        keep[BASE:] = 0.0
        if pol.actor.level_at >= 0:
            keep[pol.actor.level_at] = 1.0
    z = lambda dt=torch.float32, *s: torch.zeros((n, *s), dtype=dt, device=dev)  # noqa: E731
    h = pol.init_hidden(n, dev)[0]
    st = dict(obs=obs, mask=mask, prev=z(torch.int64, 10), h=h, young=h.clone(), done=~z(torch.bool), over=z(torch.bool), won=z(torch.bool), odds=z() + 1.0, f=z(torch.long)[:1])
    pol.prepare()

    def body(s: dict) -> dict:
        for _ in range(30):
            x = s["obs"][:, :pol.obs_dim] * keep
            a, new = pol.act_only(x, s["mask"], s["prev"], s["h"] * 0.0 if window < 0 else s["h"], prev_done=s["done"], deterministic=True)
            s["f"] = s["f"] + 1
            if window > 0:
                young = pol.act_only(x, s["mask"], s["prev"], s["young"], prev_done=s["done"], deterministic=True)[1]
                turn = s["f"] % window == 0
                new, s["young"] = torch.where(turn, young, new), torch.where(turn, 0.0, young)
            s["h"] = new
            obs, _, mask, _, done, info = env.step(a)
            live = ~s["over"]
            s["odds"] = torch.where((info["death_cause"] == FOXY_RISK) & live, s["odds"] * FOXY_STAY, s["odds"])
            s["won"] = torch.where(done & live, info["won"].bool(), s["won"])
            s.update(obs=obs, mask=mask, prev=a, done=done & False, over=s["over"] | done)
        return s

    owners, gens = step_owners(env)
    graph = StepGraph(body, st, owners, gens)
    for _ in range(NIGHT_FRAMES // 30 + 2):
        st = graph.run()
    assert bool(st["over"].all()), "nights left over"
    w = st["won"] * st["odds"]
    return {lv: (float(w[ai == lv].mean()), float(w[ai == lv].std() / (ai == lv).sum() ** 0.5)) for lv in levels}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("ckpt")
    p.add_argument("--levels", type=int, nargs="+", default=[20, 5, 32, 45, 60, 70, 77])
    p.add_argument("--nights", type=int, nargs="+", default=[1024, 512, 512, 512, 512, 512, 512], help="for each level")
    p.add_argument("--seed", type=int, default=2024)
    p.add_argument("--stir", type=float, default=0.0005)
    p.add_argument("--arms", nargs="+", default=list(ARMS))
    p.add_argument("--out", default="")
    a = p.parse_args()
    ck, res = torch.load(a.ckpt, map_location="cuda", weights_only=False), {}
    print(a.ckpt, dict(zip(a.levels, a.nights)), "seed", a.seed, flush=True)
    for arm in a.arms:
        t0 = time.time()
        r = res[arm] = play(ck, *ARMS[arm], a.levels, a.nights, a.seed, a.stir)
        print(f"{arm:22s} mean {sum(w for w, _ in r.values()) / len(r):6.1%}  " + "  ".join(f"{lv}: {w:5.1%} +-{e:.1%}" for lv, (w, e) in r.items()) + f"  ({time.time() - t0:.0f} s)", flush=True)
        if a.out:
            Path(a.out).write_text(json.dumps(res))
        torch.cuda.empty_cache()
