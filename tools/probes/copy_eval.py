"""How well a network copies the script, level by level, and how well the script itself does (on the graphics card, recorded steps).

    python tools/probes/copy_eval.py script --levels 1 20 41 45 49 70 --nights 256
    python tools/probes/copy_eval.py checkpoints/live/u33_b.pt --levels 70 76

Expected win rate (Foxy's luck counted), who ended the lost nights and when, the least air between the Death Coin and 75 s, and for a network the share of the script's words
on each head that it doesn't follow: ``press`` where the script wants something done, ``rest`` where it wants nothing.
"""

from __future__ import annotations

import argparse
import time
from collections import Counter

import torch

from ucnrl.agents.policy import policy_from_state_dict
from ucnrl.agents.windows import WindowTeacher
from ucnrl.sim.cohort_env import CohortEnv
from ucnrl.sim.constants import CHAR_NAMES, FOXY_RISK, FOXY_STAY, NIGHT_FRAMES
from ucnrl.sim.env import SimConfig
from ucnrl.train.step_graph import StepGraph, step_owners

HEADS = ("left", "right", "front", "side", "fan", "tool", "mask", "light", "office", "monitor")
KEYS = ("early_clicks", "mask_blind", "cam_static", "mask_pointer", "hear_model", "see_model", "flip_light", "fall_acts", "mouse_travel_frames", "action_delay_max")


@torch.no_grad()
def play(who: str, levels: list, nights: int, seed: int, filler: str, stir: float, sampled: bool = False, mem: int = 0, watch: bool = True, temp: float = 1.0) -> dict:
    dev = torch.device("cuda")
    ck = torch.load(filler if who == "script" else who, map_location=dev, weights_only=False)
    pol = policy_from_state_dict(ck["policy"], dev).eval()
    n = len(levels) * nights
    ai = torch.tensor(levels, dtype=torch.int32, device=dev).repeat_interleave(nights)
    cfg = {k: ck["cfg"][k] for k in KEYS}
    torch.manual_seed(seed)
    env = CohortEnv(SimConfig(num_envs=n, frame_skip=1, device="cuda", enable_xor=True, auto_reset=False, seed=seed, public_memory=True, mem_version=mem or max(11, pol.mem_version),
                              foxy_soft=True, stir=stir, **cfg), [(0, n, {})], ai.unsqueeze(1).expand(n, 50).contiguous())
    script = who == "script"
    t = WindowTeacher(env.mem, dev, fast=True)
    t.guide[:] = script
    obs, _, mask = env.reset()
    z = lambda dt=torch.float32, *s: torch.zeros((n, *s), dtype=dt, device=dev)  # noqa: E731
    st = dict(obs=obs, mask=mask, true=obs[:, :148].clone(), prev=z(torch.int64, 10), h=pol.init_hidden(n, dev)[0], done=~z(torch.bool), over=z(torch.bool), won=z(torch.bool), death=z(torch.int32),
              surv=z(), pwr=z(), odds=z() + 1.0, stale=z(), first=z(), left=z(), req=z(torch.long), off=z(torch.float32, 10, 2), said=z(torch.float32, 10, 2), f=z(torch.long)[:1])
    pol.prepare()

    def body(s: dict) -> dict:
        for _ in range(30):
            lab = t.act(s["obs"], s["true"], s["mask"], s["prev"]) if script or watch else None
            m = t.force(s["mask"], lab) if script else s["mask"]
            a, s["h"] = pol.act_only(s["obs"][:, :pol.obs_dim], m, s["prev"], s["h"], prev_done=s["done"], deterministic=not sampled)
            live = ~s["over"]
            if lab is not None and not script:
                for k, on in enumerate((lab > 0, lab == 0)):
                    w = (on & live.unsqueeze(1)).float()
                    s["said"][:, :, k] = s["said"][:, :, k] + w
                    s["off"][:, :, k] = s["off"][:, :, k] + w * (a != lab)
            obs, _, mask, _, done, info = env.step(a)
            s["odds"] = torch.where((info["death_cause"] == FOXY_RISK) & live, s["odds"] * FOXY_STAY, s["odds"])
            new = done & live
            for k, x in (("won", info["won"]), ("death", info["death_cause"]), ("surv", info["survival_sec"]), ("pwr", info["power_pct"])):
                s[k] = torch.where(new, x.to(s[k].dtype), s[k])
            true = env.true.float()
            t.observe(true, a, info, done & False)
            s["f"] = s["f"] + 1
            s["stale"] = torch.where(live & (true[:, 16] > 0.5) & (s["f"] < 4500), torch.maximum(s["stale"], true[:, 17]), s["stale"])
            renews = live & (s["first"] == 0) & (true[:, 16] > 0.5) & (env.mem.req_frame != s["req"]) & (s["f"] > 1500)  # the first air behind the Death Coin
            s["left"] = torch.where(renews, (1.0 - s["true"][:, 17]) * 1200.0, s["left"])
            s["first"] = torch.where(renews, s["f"].float(), s["first"])
            s["req"] = env.mem.req_frame.clone()
            s.update(obs=obs, mask=mask, true=true, prev=a, done=done & False, over=s["over"] | done)
        return s

    owners, gens = step_owners(env)
    graph = StepGraph(body, st, owners + t.owners, gens)
    t0 = time.time()
    for _ in range(NIGHT_FRAMES // 30 + 2):
        st = graph.run()
    out = {}
    for lv in levels:
        r = ai == lv
        w = (st["won"] * st["odds"])[r]
        lost = [(CHAR_NAMES[c] if 0 <= c < len(CHAR_NAMES) else str(c), round(x)) for c, x, ok in zip(st["death"][r].tolist(), st["surv"][r].tolist(), st["won"][r].tolist()) if not ok]
        by = Counter(c for c, _ in lost)
        off, said = st["off"][r].sum(0), st["said"][r].sum(0).clamp(min=1.0)
        out[lv] = dict(win=float(w.mean()), se=float(w.std() / r.sum() ** 0.5), foxy=float((1 - st["odds"][r]).mean()), power=float(st["pwr"][r & st["won"]].mean()), stale=[round(float(x), 2) for x in torch.quantile(st["stale"][r], torch.tensor([0.5, 0.9, 0.98], device=dev))],
                       first=[(round(float(a) / 60, 1), round(float(b) / 60, 1)) for a, b in zip(*(torch.quantile(st[k][r & (st["first"] > 0)], torch.tensor([0.05, 0.5, 0.95], device=dev)) for k in ("first", "left")))] if bool((r & (st["first"] > 0)).any()) else None,
                       deaths=[(c, round(100 * k / nights, 1), sorted(x for d, x in lost if d == c)[:12]) for c, k in by.most_common(5)],
                       press={h: round(100 * float(off[i, 0] / said[i, 0]), 1) for i, h in enumerate(HEADS)}, rest={h: round(1000 * float(off[i, 1] / said[i, 1]), 2) for i, h in enumerate(HEADS)})
    out["time"] = round(time.time() - t0)
    return out


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("who", help="script, or a checkpoint")
    p.add_argument("--levels", type=int, nargs="+", default=[1, 5, 10, 15, 20, 25, 32, 40, 41, 45, 49, 50, 60, 70, 76, 77])
    p.add_argument("--nights", type=int, default=256, help="per level")
    p.add_argument("--seed", type=int, default=4242)
    p.add_argument("--filler", default="checkpoints/live/u33_b.pt", help="plays what the script leaves open")
    p.add_argument("--stir", type=float, default=0.0)
    p.add_argument("--sampled", action="store_true")
    p.add_argument("--quiet", action="store_true", help="win rates only")
    a = p.parse_args()
    res = play(a.who, a.levels, a.nights, a.seed, a.filler, a.stir, a.sampled)
    print(a.who, f"{a.nights} nights a level, seed {a.seed}, {res.pop('time')} s, all levels {sum(x['win'] for x in res.values()) / len(res):.1%}")
    for lv, x in res.items():
        print(f"AI {lv:2d}: {x['win']:6.1%} +- {x['se']:.1%}  Foxy {x['foxy']:5.1%}  power {x['power']:4.1f}  air used by 75 s {x['stale']}, first renewed (s, s left; 5/50/95 %) {x['first']}")
        if not a.quiet:
            print("       " + "; ".join(f"{c} {k} % {s}" for c, k, s in x["deaths"]))
            if a.who != "script":
                print(f"       press, % not done: {x['press']}\n       rest, 1/1000 done: {x['rest']}")
