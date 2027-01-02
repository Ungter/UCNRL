"""The player's own state as the picture shows it: the bars for usage and noise, how far the office is panned, the mask, the warning of bad air, the state
of the monitor, where Nightmarionne stands, and whether something covers all of that (a scare, an ad, the horn, a flash).

``bridge/own.py`` follows all of this from the player's inputs. This network is the check: it finds a key press that the game did not take and a view
that has drifted. Labels come from the memory that was recorded with each night; at play nothing but the picture is read.

    python -m ucnrl.perception.body extract recordings/session4[3-9] recordings/session5*
    python -m ucnrl.perception.body train --name body_v2
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path
from typing import List

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ucnrl.paths import ROOT

BARS = (14, 634, 150, 706)  # left, top, right, bottom in a 1280x720 picture: the usage and noise bars
VIEW = (256, 144)
PAN_BINS, PAN_STEP = 30, 20.0  # 0..580 game px
OUT = {"usage": 7, "noise": 7, "pan": PAN_BINS, "screen": 4, "mask": 2, "warn": 2, "face": 5, "covered": 2}
DATA = ROOT / "recordings" / "body"


def bars(img: np.ndarray) -> np.ndarray:
    """1280x720 BGR picture -> grey bars [72, 136]."""
    a, b, c, d = BARS
    return img[b:d, a:c].max(2)


def view(img: np.ndarray) -> np.ndarray:
    import cv2

    return cv2.resize(img, VIEW, interpolation=cv2.INTER_AREA)


def _conv(c: int, widths) -> List[nn.Module]:
    layers = []
    for d, s in widths:
        layers += [nn.Conv2d(c, d, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(d), nn.SiLU()]
        c = d
    return layers


class BodyNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.meter = nn.Sequential(*_conv(1, ((24, 1), (32, 2), (48, 2), (64, 2))), nn.Flatten(), nn.Linear(64 * 9 * 17, 128), nn.SiLU(), nn.Linear(128, 14))
        self.scene = nn.Sequential(*_conv(3, ((32, 2), (48, 2), (64, 1), (96, 2), (128, 1), (160, 2), (192, 1))), nn.Flatten(), nn.Linear(192 * 9 * 16, 256), nn.SiLU(),
                                   nn.Linear(256, sum(v for k, v in OUT.items() if k not in ("usage", "noise"))))

    def forward(self, bar: torch.Tensor, pic: torch.Tensor) -> torch.Tensor:
        """uint8 [n, 72, 136], uint8 [n, 144, 256, 3] -> all answers side by side in the order of ``OUT``."""
        dt = self.meter[-1].weight.dtype
        x = bar.unsqueeze(1).to(dt) / 255.0
        x = x / (x.amax((2, 3), keepdim=True) + 0.08)  # the game darkens and brightens the whole screen
        y = torch.sqrt(pic.permute(0, 3, 1, 2).to(dt) / 255.0)
        y = y / (y.mean((1, 2, 3), keepdim=True) * 4.0 + 0.1)
        return torch.cat([self.meter(x), self.scene(y)], 1)


def answers(z: np.ndarray) -> dict:
    """One row of the network's output -> name: (answer, how sure). The pan is the mean of the bins around the best one."""
    out, at = {}, 0
    for name, n in OUT.items():
        v = z[at:at + n]
        p = np.exp(v - v.max())
        p /= p.sum()
        k = int(p.argmax())
        if name == "pan":
            a, b = max(0, k - 1), min(n, k + 2)
            out[name] = (float((p[a:b] * np.arange(a, b)).sum() / p[a:b].sum()) * PAN_STEP, float(p[a:b].sum()))
        else:
            out[name] = (k, float(p[k]))
        at += n
    return out


def load_body(path: str, dev: torch.device):
    net = BodyNet().to(dev).eval()
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["net"])
    if dev.type == "cuda":
        net = net.half()
    blank = (torch.zeros((1, 72, 136), dtype=torch.uint8, device=dev), torch.zeros((1, VIEW[1], VIEW[0], 3), dtype=torch.uint8, device=dev))
    with torch.inference_mode():
        net = torch.jit.freeze(torch.jit.trace(net, blank))
        for _ in range(4):
            net(*blank)
    return net


LABELS = ("usage", "noise", "pan", "screen", "mask", "warn", "face", "covered", "alpha")


def extract(folder: Path, every: int = 9) -> str:
    import csv

    from ucnrl.bridge.recording import Night

    out = DATA / f"{folder.name}.npz"
    if out.exists():
        return f"{folder.name} is there"
    n = Night(folder)
    S = {s.loop: s for s in n.states()}
    if len(S) < 300:
        return f"{folder.name} is too short"
    t0 = float(np.median([s.t_read - s.loop / 60.0 for s in S.values()]))
    present = [float(r["present"]) for r in csv.DictReader(open(folder / "frames.csv"))]
    B, V, Y = [], [], []
    for i, img in enumerate(n.frames()):
        if i % every or i >= len(present):
            continue
        s = S.get(int(round(60.0 * (present[i] - t0))))  # the picture of a loop is presented at the nominal time of that loop, within a quarter of one
        if s is None or s.loop < 14 or s.c("jumpscare") != 0:
            continue
        office = s.active("Active 2")
        dim = max(255 - s.alt(k, 0, 255) for k in ("PhantomFscare", "PhantomFscare 2", "Active 35"))
        a = min(255, max(0, int(s.alt("Active 20", 0, 255))))
        place = int(s.alt("Active 20", 1, 5))
        B.append(bars(img))
        V.append(view(img))
        Y.append((int(s.c("useage")), int(s.c("noise")), office.x - 960 if office is not None else -1, int(s.alt("Active 15", 0)), int(s.alt("mask", 0)),
                  int(s.alt("pass out", 0) < 200), max(1, place) if place <= 4 else 0, int(s.alt("Active 34", 0) > 0 or s.alt("Active 24", 0) > 0) * 255 + min(255, dim), a))
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out, bars=np.stack(B), view=np.stack(V), y=np.array(Y, np.int16))
    return f"{folder.name} {len(Y)}"


def _load(files, most: int = 450):
    """At most so many pictures of each night: neighbours look alike."""
    def one(f):
        z = np.load(f)
        y = z["y"]
        k = np.sort(np.random.default_rng(len(y)).permutation(len(y))[:most])
        return z["bars"][k], z["view"][k], y[k]

    with ThreadPoolExecutor(12) as pool:
        parts = list(pool.map(one, files))
    return [torch.from_numpy(np.concatenate(x)) for x in zip(*parts)]


def _loss(z: torch.Tensor, y: torch.Tensor, report: bool = False):
    """Each answer only where the picture can show it."""
    usage, noise, pan, screen, mask, warn, face, cov, alpha = y.long().unbind(1)
    clear, desk = cov < 90, screen == 0
    want = {"usage": (usage, clear), "noise": (noise.clamp(max=6), clear), "screen": (screen, clear), "mask": ((mask == 2).long(), clear & desk & (mask % 2 == 0)),
            "warn": (warn, clear & desk), "face": (torch.where(alpha < 225, face, 0), clear & desk & ((alpha < 210) | (alpha >= 250))),
            "covered": ((cov >= 60).long(), (cov >= 60) | (cov < 25))}
    out, at, res = 0.0, 0, {}
    for name, n in OUT.items():
        v = z[:, at:at + n].float()
        at += n
        if name == "pan":
            ok = clear & (screen != 2) & (pan >= 0) & (pan <= 580)
            b = (pan.float() / PAN_STEP).clamp(0, PAN_BINS - 1)
            lo = b.floor().long().clamp(max=PAN_BINS - 2)
            w = b - lo
            lp = F.log_softmax(v, 1)
            e = -(lp.gather(1, lo[:, None])[:, 0] * (1 - w) + lp.gather(1, lo[:, None] + 1)[:, 0] * w)
            if report:
                p = lp.exp()
                k = p.argmax(1)
                near = (torch.arange(PAN_BINS, device=z.device)[None] - k[:, None]).abs() <= 1
                q = p * near
                got = (q * torch.arange(PAN_BINS, device=z.device)).sum(1) / q.sum(1) * PAN_STEP
                res[name] = (got - pan).abs()[ok]
        else:
            t, ok = want[name]
            e = F.cross_entropy(v, t, reduction="none", label_smoothing=0.02)
            if report:
                res[name] = (v.argmax(1) == t)[ok], v.softmax(1).amax(1)[ok]
        out = out + (e * ok).sum() / ok.sum().clamp(min=1)
    return out, res


def train(a) -> None:
    from ucnrl.perception.data import is_val

    files = sorted(DATA.glob("*.npz"))
    val = [f for f in files if is_val(f.stem)]
    dev = torch.device("cuda")
    Bt, Vt, Yt = _load([f for f in files if f not in val])
    Bv, Vv, Yv = _load(val)
    print(len(Bt), "pictures to learn from,", len(Bv), "to check on", flush=True)
    net = BodyNet().to(dev)
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.02)
    steps = a.epochs * (len(Bt) // a.batch)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=steps, pct_start=0.1)
    out = ROOT / "checkpoints" / "perception" / a.name
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        t0, tot = time.time(), 0.0
        net.train()
        order = torch.randperm(len(Bt))
        for i in range(len(Bt) // a.batch):
            k = order[i * a.batch:(i + 1) * a.batch]
            gain = (0.6 + 0.8 * torch.rand(len(k), 1, 1, 1, device=dev))
            v = (Vt[k].to(dev, non_blocking=True).float() * gain).clamp(0, 255)
            b = (Bt[k].to(dev, non_blocking=True).float() * gain[:, :, :, 0]).clamp(0, 255)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(b, v)
            loss, _ = _loss(z, Yt[k].to(dev))
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
            tot += float(loss.detach())
        net.eval()
        got = {k: [] for k in OUT}
        with torch.inference_mode():
            for i in range(0, len(Bv), 512):
                _, r = _loss(net(Bv[i:i + 512].to(dev), Vv[i:i + 512].to(dev)), Yv[i:i + 512].to(dev), report=True)
                for k, x in r.items():
                    got[k].append(x)
        line = []
        for k, x in got.items():
            if k == "pan":
                e = torch.cat(x).float()
                line.append("pan err 50/90/99 " + "/".join(f"{float(torch.quantile(e[:200000], q)):.0f}" for q in (0.5, 0.9, 0.99)))
            else:
                ok, sure = torch.cat([p[0] for p in x]).float(), torch.cat([p[1] for p in x])
                line.append(f"{k} {float(ok.mean()):.2%} (sure {float((sure > 0.9).float().mean()):.0%}: {float(ok[sure > 0.9].mean()):.2%})")
        print(f"epoch {ep + 1} loss {tot / max(1, len(Bt) // a.batch):.3f}", "; ".join(line), f"[{time.time() - t0:.0f} s]", flush=True)
        torch.save({"net": net.state_dict(), "val": [f.stem for f in val]}, out / "latest.pt")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("extract")
    e.add_argument("nights", nargs="+")
    e.add_argument("--jobs", type=int, default=8)
    t = s.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=6)
    t.add_argument("--batch", type=int, default=256)
    a = p.parse_args()
    if a.cmd == "train":
        return train(a)
    from ucnrl.perception.data import find_nights

    with ProcessPoolExecutor(a.jobs) as pool:
        for line in pool.map(extract, find_nights(a.nights)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
