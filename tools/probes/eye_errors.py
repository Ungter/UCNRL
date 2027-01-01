"""How late, how often and how wrongly the player is told of each sight: what he was given in nights he has played (collect.py), loop by loop, beside the game's memory.

    python tools/probes/eye_errors.py recordings/session111 recordings/session112 recordings/session113 recordings/session115

Writes ucnrl/sim/eye_errors.json, the table of ucnrl/sim/seeing.py. The nights must be new to the vision network.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict
from multiprocessing import Pool
from pathlib import Path

import numpy as np
import torch

from ucnrl.bridge.cues import VISUAL_CUES, memory_cues
from ucnrl.bridge.recording import Night
from ucnrl.bridge.ucn_state import build_obs, decode_state
from ucnrl.perception.data import VISION_SLOTS
from ucnrl.perception.live import STEPS
from ucnrl.perception.train import SLOT_NAMES
from ucnrl.sim.seeing import TABLE, beneath, hidden

HEARD = (77, 81, 105, 108)  # in hearing.py: the ears report these better
SLOTS = [k for k in VISUAL_CUES if k in VISION_SLOTS and k not in HEARD]
LONG = 12  # frames: a shorter sight needn't be noticed
NEAR = 12  # frames around a sight in which a word about it is early or late, not false
GONE = 30  # frames for which a sight has to be gone to ask how long it is still told of: Phantom BB's scare is away for a frame or two in its middle, and 30 came out for 4


def runs(b: np.ndarray):
    e = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]))


def told(folder: Path) -> tuple:
    """(loop, truth, told) for every step of the player in a recorded night, up to his death."""
    n = Night(folder)
    S = list(n.states())
    dead = next((i for i, s in enumerate(S) if s.c("jumpscare") not in (0, 100)), len(S))
    t = np.array([s.t_read for s in S])
    rows, at = [], []
    with max(f for f in folder.parent.glob("player_*.jsonl") if f.stem[7:] <= folder.name).open(encoding="utf-8") as fh:  # (the last one started before the night)
        for line in fh:
            q = float(line[line.index('"q":') + 4:line.index(',"loop"')])
            if q < t[0]:
                continue
            if q > t[dead - 1]:
                break
            r = json.loads(line)
            if r["act"] is not None and r.get("obs"):
                rows.append(r["obs"][:148])
                at.append(int(np.searchsorted(t, q, side="right")) - 1)
    truth = {i: build_obs(st, memory_cues(S[i], st), mask_blind=True, cam_static=True)[0] for i in set(at) for st in (decode_state(S[i]),)}
    return np.array([S[i].loop for i in at]), np.array([truth[i] for i in at], np.float32), np.array(rows, np.float32)


def count(folder: Path) -> tuple:
    torch.set_num_threads(1)
    loop, truth, rows = told(folder)
    slots, game = torch.tensor(SLOTS), torch.from_numpy(truth)
    behind = (hidden(slots, game) | beneath(slots, game)).numpy()  # seeing.py has rules for that: neither right nor wrong, and a sight begins when it can be seen
    out = {}
    for j, k in enumerate(SLOTS):
        on, a = (truth[:, k] > 0.02) & ~behind[:, j], (rows[:, k] > 0.02) & ~behind[:, j]
        q = out[k] = dict(n=0, never=0, delay=[], shown=0, gaps=0, gap=0, off=int((~on).sum()), false=0, false_len=0, long=0, tail=[])
        for x, z in runs(on):
            long = loop[min(z, len(loop) - 1)] - loop[x] > LONG
            hit = np.nonzero(a[x:z])[0]
            q["n"] += 1
            q["long"] += long
            if not len(hit):
                q["never"] += long
                continue
            q["delay"].append(int(loop[x + hit[0]] - loop[x]))
            g = runs(~a[x + hit[0]:z])
            if a[z - 1] and z < len(a) and not on[z:z + GONE].any():
                q["tail"].append(int(np.argmin(np.append(a[z:z + GONE], False))))
            q["shown"] += int(z - x - hit[0])
            q["gaps"] += len(g)
            q["gap"] += int(sum(d - c for c, d in g))
        f = [(x, z) for x, z in runs(a & ~on) if not on[max(0, x - NEAR):z + NEAR].any()]
        q["false"], q["false_len"] = len(f), int(sum(z - x for x, z in f))
    return folder.name, len(loop), out


def main() -> None:
    nights = [p.parent for d in sys.argv[1:] for p in sorted(Path(d).glob("*/manifest.json"))]
    P = defaultdict(lambda: dict(n=0, never=0, delay=[], shown=0, gaps=0, gap=0, off=0, false=0, false_len=0, long=0, tail=[]))
    steps = 0
    with Pool(5) as pool:
        for name, n, got in pool.imap(count, nights):
            steps += n
            for k, q in got.items():
                for f, v in q.items():
                    P[k][f] += v
            print(name, n, flush=True)
    usual = sum(q["never"] for q in P.values()) / max(1, sum(q["long"] for q in P.values()))
    print(f"{steps / 3600:.0f} minutes, never noticed: {usual:.1%} of all sights\n{'cue':22s} {'sights':>6s} {'never':>6s} {'delay 10-90 %':>14s} {'gap/frame':>9s} {'gap len':>7s} {'false/frame':>11s} {'len':>5s} {'tail':>4s}")
    out = {}
    for k in SLOTS:
        q = P[k]
        lo, hi = np.quantile(q["delay"], [0.1, 0.9]) if len(q["delay"]) >= 8 else (1, 3)
        # few sights: pull towards what is usual for the others
        out[k] = row = [float(round(lo, 1)), float(round(min(hi, 60) + 1, 1)), round((q["never"] + 8.0 * usual) / (q["long"] + 8.0), 3), round(min((q["gaps"] + 2.0) / (q["shown"] + 100.0), 0.2), 4),
                        round((q["gap"] + 2.0) / (q["gaps"] + 1.0), 1), round((q["false"] + 0.2) / (q["off"] + 1.0), 6), round((q["false_len"] + 3.0) / (q["false"] + 1.0), 1),
                        0.2 if STEPS.get(k, 1) == 0 else 1.0 / STEPS.get(k, 1), float(np.median(q["tail"])) if len(q["tail"]) >= 8 else 2.0]
        print(f"{k:3d} {SLOT_NAMES.get(k, ''):18s} {q['n']:6d} {q['never']:6d} {row[0]:6.0f}-{row[1]:<7.0f} {row[3]:9.4f} {row[4]:7.1f} {row[5]:11.6f} {row[6]:5.1f} {row[8]:4.0f}")
    rows = ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in out.items())
    head = {"nights": [d.name for d in nights], "minutes": round(steps / 3600, 1)}
    TABLE.write_text("{\n" + "".join(f'"{k}": {json.dumps(v)},\n' for k, v in head.items()) + '"slots": {\n' + rows + "\n}\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
