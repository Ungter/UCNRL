"""Finds the MUTE CALL button. A call puts it at another place each time, and heat or a staring Toy bends the whole picture, so comparing with a template
found it on 69 % of the pictures only. A small network marks where it is; labels come from the memory that was recorded with each night.

    python -m ucnrl.perception.button extract recordings/session4[3-9] recordings/session5*
    python -m ucnrl.perception.button train --name button_v1
"""

from __future__ import annotations

import argparse
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ucnrl.paths import ROOT

SIZE, STRIDE = (640, 360), 4  # of the picture; the map of the answers is so many times smaller
DATA = ROOT / "recordings" / "button"


class ButtonNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        def block(a, b, s, d=1):
            return [nn.Conv2d(a, b, 3, stride=s, padding=d, dilation=d, bias=False), nn.BatchNorm2d(b), nn.SiLU()]
        self.net = nn.Sequential(*block(3, 24, 2), *block(24, 48, 2), *block(48, 64, 1), *block(64, 64, 1, 2), *block(64, 64, 1, 3), *block(64, 64, 1, 2), nn.Conv2d(64, 1, 1))
        self.net[-1].bias.data.fill_(-6.0)

    def forward(self, bgr: torch.Tensor) -> torch.Tensor:
        """uint8 [n, 360, 640, 3] -> logits [n, 90, 160]."""
        x = torch.sqrt(bgr.permute(0, 3, 1, 2).to(self.net[0].weight.dtype) / 255.0)
        return self.net(x / (x.mean((1, 2, 3), keepdim=True) * 4.0 + 0.1))[:, 0]


def place(z: np.ndarray) -> Tuple[float, float, float]:
    """[90, 160] logits -> (x, y in a 1280x720 picture, how sure)."""
    j, i = np.unravel_index(int(z.argmax()), z.shape)
    a, b, c, d = max(0, j - 2), j + 3, max(0, i - 2), i + 3
    w = 1.0 / (1.0 + np.exp(-z[a:b, c:d].astype(np.float64)))
    y, x = np.mgrid[a:a + w.shape[0], c:c + w.shape[1]]
    return float((w * x).sum() / w.sum() + 0.5) * STRIDE * 2, float((w * y).sum() / w.sum() + 0.5) * STRIDE * 2, float(1.0 / (1.0 + np.exp(-float(z[j, i]))))


def load_button(path: str, dev: torch.device):
    net = ButtonNet().to(dev, memory_format=torch.channels_last).eval()
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["net"])
    if dev.type == "cuda":
        net = net.half()
    blank = torch.zeros((1, SIZE[1], SIZE[0], 3), dtype=torch.uint8, device=dev)
    with torch.inference_mode():
        net = torch.jit.freeze(torch.jit.trace(net, blank))
        for _ in range(4):
            net(blank)
    return net


def extract(folder: Path) -> str:
    import csv

    import cv2

    from ucnrl.bridge.recording import Night

    out = DATA / f"{folder.name}.npz"
    if out.exists():
        return f"{folder.name} is there"
    n = Night(folder)
    S = {s.loop: s for s in n.states()}
    if len(S) < 1250:
        return f"{folder.name} is too short"
    t0 = float(np.median([s.t_read - s.loop / 60.0 for s in S.values()]))
    present = [float(r["present"]) for r in csv.DictReader(open(folder / "frames.csv"))]
    X, Y, on = [], [], 0
    for i, img in enumerate(n.frames()):
        if i >= len(present):
            break
        l = int(round(60.0 * (present[i] - t0)))
        s = S.get(l)
        if s is None or l % 1200 > 170 and i % 180 or s.c("jumpscare") != 0:
            continue
        a = s.active("mute call")
        there = a is not None and a.visible
        on = on + 1 if there else 0
        if l % 1200 <= 170 and (on % 9 != 3 if there else i % 45):
            continue
        X.append(cv2.imencode(".jpg", cv2.resize(img, SIZE, interpolation=cv2.INTER_AREA), [cv2.IMWRITE_JPEG_QUALITY, 92])[1].tobytes())
        Y.append(((a.x - s.scroll_x) / 1.5, a.y / 1.5, 1) if there else (0, 0, 0))
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(out, x=np.array(X, dtype=object), y=np.array(Y, np.float32))
    return f"{folder.name} {len(Y)}, with a button {int(sum(y[2] for y in Y))}"


def train(a) -> None:
    import cv2

    from ucnrl.perception.data import is_val

    files = sorted(DATA.glob("*.npz"))
    def load(fs):
        x, y = [], []
        for f in fs:
            z = np.load(f, allow_pickle=True)
            x += [cv2.imdecode(np.frombuffer(b, np.uint8), 1) for b in z["x"]]
            y.append(z["y"])
        return torch.from_numpy(np.stack(x)), torch.from_numpy(np.concatenate(y))
    Xt, Yt = load([f for f in files if not is_val(f.stem)])
    Xv, Yv = load([f for f in files if is_val(f.stem)])
    print(len(Xt), "to learn from,", int(Yt[:, 2].sum()), "with a button;", len(Xv), "to check on,", int(Yv[:, 2].sum()), flush=True)
    dev = torch.device("cuda")
    net = ButtonNet().to(dev, memory_format=torch.channels_last)
    steps = a.epochs * (len(Xt) // a.batch)
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=0.01)
    plan = torch.optim.lr_scheduler.OneCycleLR(opt, 3e-3, total_steps=steps, pct_start=0.1)
    gy, gx = torch.meshgrid(torch.arange(90, device=dev), torch.arange(160, device=dev), indexing="ij")
    def target(y):
        cx, cy = y[:, 0] / (2 * STRIDE) - 0.5, y[:, 1] / (2 * STRIDE) - 0.5
        return torch.exp(-((gx - cx[:, None, None]) ** 2 / 3.0 + (gy - cy[:, None, None]) ** 2 / 1.5)) * y[:, 2, None, None]
    out = ROOT / "checkpoints" / "perception" / a.name
    out.mkdir(parents=True, exist_ok=True)
    for ep in range(a.epochs):
        net.train()
        t0, tot = time.time(), 0.0
        order = torch.randperm(len(Xt))
        for i in range(len(Xt) // a.batch):
            k = order[i * a.batch:(i + 1) * a.batch]
            y = Yt[k].to(dev)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                z = net(Xt[k].to(dev))
            w = target(y)
            p = torch.sigmoid(z.float())
            loss = (F.binary_cross_entropy_with_logits(z.float(), w, reduction="none") * (0.02 + (w - p).abs() ** 1.5) * 40.0).mean((1, 2)).mean()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
            plan.step()
            tot += float(loss.detach())
        net.eval()
        got = []
        with torch.inference_mode():
            for i in range(0, len(Xv), 128):
                got += [place(m) for m in net(Xv[i:i + 128].to(dev)).float().cpu().numpy()]
        g, y = np.array(got), Yv.numpy()
        has = y[:, 2] > 0
        near = (np.abs(g[:, 0] - y[:, 0]) < 30) & (np.abs(g[:, 1] - y[:, 1]) < 8)
        print(f"epoch {ep + 1} loss {tot / max(1, len(Xt) // a.batch):.4f}; a click would hit on {near[has].mean():.1%} of the pictures with a button, where sure (> 0.4: "
              f"{(g[has, 2] > 0.4).mean():.0%}) on {near[has & (g[:, 2] > 0.4)].mean():.2%}; false {(g[~has, 2] > 0.4).mean():.2%} [{time.time() - t0:.0f} s]", flush=True)
        torch.save({"net": net.state_dict()}, out / "latest.pt")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("extract")
    e.add_argument("nights", nargs="+")
    e.add_argument("--jobs", type=int, default=8)
    t = s.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--epochs", type=int, default=12)
    t.add_argument("--batch", type=int, default=48)
    a = p.parse_args()
    if a.cmd == "train":
        return train(a)
    from ucnrl.perception.data import find_nights

    with ProcessPoolExecutor(a.jobs) as pool:
        for line in pool.map(extract, find_nights(a.nights)):
            print(line, flush=True)


if __name__ == "__main__":
    main()
