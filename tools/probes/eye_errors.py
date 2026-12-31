"""How late, how often and how wrongly the eyes report each sight, over every frame of recorded nights they were not trained on
(the validation nights among those given).

    python tools/probes/eye_errors.py EYES.pt CLOSER.pt recordings/session2[2-7]

Writes ucnrl/sim/eye_errors.json, the table of ucnrl/sim/seeing.py.
"""

from __future__ import annotations

import json
import sys
from collections import defaultdict

import cv2
import numpy as np
import torch

from ucnrl.bridge.cues import VISUAL_CUES, memory_cues
from ucnrl.bridge.recording import Night, picture_lags
from ucnrl.bridge.ucn_state import build_obs, decode_state
from ucnrl.perception.closer import crop, load_closer
from ucnrl.perception.data import VISION_SLOTS, find_nights, is_val
from ucnrl.perception.live import STEPS, Reading, blend
from ucnrl.perception.nets import EyeNet
from ucnrl.perception.sounds import HOP, RATE, Heard, bank, to_16k
from ucnrl.perception.train import SLOT_NAMES
from ucnrl.sim.constants import STATIC_CLEAR
from ucnrl.sim.seeing import NBB, TABLE, hidden

COUNTED = (119, 120)  # they follow from the clock and the camera, so one wrong frame is only the picture's lag
EYES_FROM = "20261224_0818"  # when the eyes in use were trained: later nights are new to them
HEARD = (77, 81, 105, 108)  # in hearing.py: the ears report these better


def runs(b: np.ndarray):
    e = np.diff(np.concatenate([[0], b.astype(int), [0]]))
    return list(zip(np.nonzero(e == 1)[0], np.nonzero(e == -1)[0]))


def listen(night: Night, snaps: list, bank: dict) -> np.ndarray:
    """Per recorded state: do the ears hear one of the Toys or Withered Bonnie stare, and XOR arrive?"""
    pcm, rate, t0 = night.audio()
    pcm = pcm.astype(np.float32) / (32768 if np.abs(pcm).max() > 2 else 1)
    y, t = to_16k(pcm[: len(pcm) // 3 * 3]), np.array([s.t_read for s in snaps]) - t0
    ears, out, last, begun = Heard(bank), np.zeros((len(snaps), 2), bool), 0, False
    now = (False, False)
    for a in range(0, len(y) - HOP + 1, HOP):
        i = int(np.searchsorted(t, (a + HOP) / RATE + 0.01))  # 10 ms until the player gets it
        if i < 1:
            ears.white.push(y[a:a + HOP])
            continue
        if not begun:
            ears.new_night(a / RATE - t[0] + snaps[0].loop / 60)
            begun = True
        out[last:i] = now
        v = ears.push(y[a:a + HOP], False, False, False)
        now = (ears.stranger, v[105] > 0.5)
        last = i
    out[last:] = now
    return out


def main() -> None:
    show = {int(k) for k in sys.argv[3:] if k.isdigit()}  # list the errors on these slots
    e = torch.load(sys.argv[1], map_location="cuda", weights_only=False)
    net = EyeNet(pretrained=False).to("cuda", memory_format=torch.channels_last).eval()
    net.load_state_dict(e["net"])
    net, closer = net.half(), load_closer(sys.argv[2], torch.device("cuda"))
    cols = [VISION_SLOTS.index(k) for k in VISUAL_CUES if k in VISION_SLOTS]
    slots = [VISION_SLOTS[c] for c in cols]
    every = list(VISION_SLOTS)
    sounds = bank()
    P = defaultdict(lambda: dict(n=0, never=0, delay=[], shown=0, gaps=0, gap=0, off=0, false=0, false_len=0, long=0))
    minutes = 0.0
    nights = [d for d in find_nights(sys.argv[3:]) if is_val(d.name) or d.name > EYES_FROM]
    for d in nights:
        n = Night(d)
        S = list(n.states())
        idx = n.state_for_frame(np.array([s.loop for s in S]), picture_lags(n, S)[0])
        dead = next((i for i, s in enumerate(S) if s.c("jumpscare") not in (0, 100)), len(S))
        true_all = np.array([build_obs(st, memory_cues(s, st), mask_blind=True, cam_static=True)[0] for s in S[:dead] for st in (decode_state(s),)])
        true = true_all[:, slots]
        seen, todo, near = [], [], []

        def flush() -> None:
            with torch.inference_mode():
                q = net(torch.from_numpy(np.stack(todo)).cuda()).float()
                q[:, VISION_SLOTS.index(NBB)] = closer(torch.from_numpy(np.stack(near)).cuda()).float()
                seen.append(q.sigmoid().cpu().numpy())
            todo.clear()
            near.clear()

        for i, img in enumerate(n.frames()):
            if i >= len(idx) or idx[i] >= dead:
                break
            near.append(crop(img, S[min(len(S) - 1, idx[i] + 3)].scroll_x))  # the player's own pan is some loops ahead of the picture
            todo.append(cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
            if len(todo) == 64:
                flush()
        if todo:
            flush()
        seen = np.concatenate(seen)
        seen = np.stack([blend(seen[max(0, i - 2):i + 1]) for i in range(len(seen))])
        p = np.zeros((len(seen), len(slots)), np.float32)
        t = true[idx[: len(p)]]
        heard, reading, v = listen(n, S, sounds), Reading(), np.zeros(148)
        own = [(st.mon_ready_down, st.mask_raw != 0, s.c("flashlight on?") == 1, (st.cam_id + 1 if st.on_cams else -1) if st.mon_ready_up else 0, st.static_a < STATIC_CLEAR) for s in S for st in (decode_state(s),)]
        for i, k in enumerate(idx[: len(p)]):
            v[every] = seen[i]
            p[i] = reading.update(v, *map(bool, heard[k]), S[k].loop, float(S[k].scroll_x), *own[k])[slots]
        behind = hidden(torch.tensor(slots), torch.from_numpy(true_all[idx[: len(p)]])).numpy()  # seeing.py has a rule for that: neither right nor wrong
        p, t = np.where(behind, 0.0, p), np.where(behind, 0.0, t)
        minutes += len(p) / 3600
        for j, k in enumerate(slots):
            on, a = t[:, j] > 0.02, p[:, j] > 0.0
            q = P[k]
            for x, z in runs(on):
                q["n"] += 1
                hit = np.nonzero(a[x:z])[0]
                if not len(hit):
                    q["never"] += z - x > 12
                    if k in show and z - x > 12:
                        print("   never", k, d.name, x, z, flush=True)
                    q["long"] += z - x > 12
                    continue
                q["long"] += z - x > 12
                q["delay"].append(int(hit[0]))
                rest = a[x + hit[0]:z]
                g = runs(~rest)
                q["shown"] += int(rest.sum())
                q["gaps"] += len(g)
                q["gap"] += int((~rest).sum())
            f = runs(a & ~on)
            f = [(x, z) for x, z in f if not on[max(0, x - 6):z + 6].any() and (k not in COUNTED or z - x > 2)]
            if k in show:
                print("   false", k, d.name, *(f"{x}-{z}" for x, z in f), flush=True)
            q["off"] += int((~on).sum())
            q["false"] += len(f)
            q["false_len"] += sum(z - x for x, z in f)
        print(d.name, len(p), flush=True)
    out = {}
    print(f"{minutes:.0f} minutes\n{'cue':22s} {'sights':>6s} {'never':>6s} {'delay 10-90 %':>14s} {'gap/frame':>9s} {'gap len':>7s} {'false/frame':>11s} {'len':>5s}")
    usual = sum(q["never"] for q in P.values()) / max(1, sum(q["long"] for q in P.values()))
    print(f"never noticed: {usual:.1%} of all sights")
    for k in slots:
        q = P[k]
        lo, hi = np.quantile(q["delay"], [0.1, 0.9]) if q["delay"] else (3, 9)
        # few sights: pull towards what is usual for the others
        miss = (q["never"] + 8.0 * usual) / (q["long"] + 8.0)
        gap = (q["gaps"] + 1.0) / (q["shown"] + 100.0)
        row = [float(lo), float(max(lo + 1, min(hi, 30))), round(miss, 3), round(min(gap, 0.2), 4), round((q["gap"] + 5.0) / (q["gaps"] + 1.0), 1),
               round((q["false"] + 0.2) / (q["off"] + 1.0), 6), round((q["false_len"] + 3.0) / (q["false"] + 1.0), 1), 0.2 if STEPS.get(k, 1) == 0 else 1.0 / STEPS.get(k, 1)]
        if k not in HEARD:
            out[k] = row
        print(f"{k:3d} {SLOT_NAMES.get(k, ''):18s} {q['n']:6d} {q['never']:6d} {row[0]:6.0f}-{row[1]:<7.0f} {row[3]:9.4f} {row[4]:7.1f} {row[5]:11.6f} {row[6]:5.1f}")
    head = {"eyes": sys.argv[1], "closer": sys.argv[2], "nights": [d.name for d in nights], "minutes": round(minutes, 1)}
    rows = ",\n".join(f'"{k}": {json.dumps(v)}' for k, v in out.items())
    TABLE.write_text("{\n" + "".join(f'"{k}": {json.dumps(v)},\n' for k, v in head.items()) + '"slots": {\n' + rows + "\n}\n}\n", encoding="utf-8")


if __name__ == "__main__":
    main()
