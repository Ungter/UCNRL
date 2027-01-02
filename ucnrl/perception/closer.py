"""A closer look at one place on the desk: is Nightmare BB standing there?

The eyes see the whole screen at a third of the game's size and must know a hundred things. He decides more nights than anything else, stands
at one known place (object "Active 28", #409-#412) and shows only teeth and eyes in the dark or behind the mask. So a small network of his own
looks at that place in full size. Labels come from memory, pictures from every recorded night.

    python -m ucnrl.perception.closer extract recordings/session*
    python -m ucnrl.perception.closer train --name closer_v1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch
import torch.nn as nn

from ucnrl.paths import ROOT

W, H, TOP = 448, 352, 272  # the place in a 1280x720 picture
AT = 838.0  # its left edge at pan 0; it moves with the pan (1920 game pixels are 1280 here)
DATA = ROOT / "recordings" / "closer"


def crop(img: np.ndarray, pan: float) -> np.ndarray:
    """1280x720 picture -> [H, W, 3]; black beyond the edge of the screen."""
    x = int(round(AT - pan * 2.0 / 3.0))
    out = np.zeros((H, W, 3), np.uint8)
    a, b = max(0, x), min(1280, x + W)
    if b > a:
        out[:, a - x:b - x] = img[TOP:TOP + H, a:b]
    return out


class CloserNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers, c = [], 3
        for d in (24, 48, 96, 128, 160):
            layers += [nn.Conv2d(c, d, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(d), nn.SiLU(),
                       nn.Conv2d(d, d, 3, padding=1, groups=d, bias=False), nn.BatchNorm2d(d), nn.SiLU()]
            c = d
        self.body = nn.Sequential(*layers)
        self.out = nn.Sequential(nn.Linear(2 * c, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, bgr: torch.Tensor) -> torch.Tensor:
        """uint8 [n, H, W, 3] -> logits [n]. Dark pictures are brightened: his teeth are there at a tenth of the usual light."""
        x = bgr.permute(0, 3, 1, 2).to(self.out[0].weight.dtype) / 255.0
        y = self.body(torch.sqrt(x) * 2.0 - 0.6)
        return self.out(torch.cat([y.mean((2, 3)), y.amax((2, 3))], 1)).squeeze(1)


def load_closer(path: str, dev: torch.device):
    """The network as one compiled call: uint8 crops [n, H, W, 3] -> logits [n]."""
    net = CloserNet().to(dev, memory_format=torch.channels_last).eval()
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["net"])
    if dev.type == "cuda":
        net = net.half()
    blank = torch.zeros((1, H, W, 3), dtype=torch.uint8, device=dev)
    with torch.inference_mode():
        net = torch.jit.freeze(torch.jit.trace(net, blank))
        for _ in range(4):
            net(blank)
    return net


def extract(folder: Path) -> dict:
    """Crops of one recorded night, taken with the pan the player knows: some frames newer than the one in the picture."""
    import cv2

    from ucnrl.bridge.cues import blinded
    from ucnrl.bridge.recording import Night, picture_lags
    from ucnrl.bridge.ucn_state import decode_state

    n = Night(folder)
    dst = DATA / f"{n.dir.name}.npz"
    if dst.exists():
        return {"night": n.dir.name, "cached": True}
    snaps = list(n.states())
    idx = n.state_for_frame(np.array([s.loop for s in snaps]), picture_lags(n, snaps)[0])
    dead = next((i for i, s in enumerate(snaps) if s.c("jumpscare") not in (0, 100)), len(snaps))
    info = []
    for s in snaps:
        st = decode_state(s)
        mask = st.mask_raw != 0
        use = st.mon_ready_down and not (mask and not 40 <= s.scroll_x <= 580)
        info.append((use, s.alt("Active 28", 2) == 1, mask, s.c("RXQ") == 4, s.alt("minreenas", 0) == 2, s.scroll_x, blinded(s)))
    info = np.array(info, np.float32)
    rng, jpg, rows = np.random.default_rng(int(n.dir.name[-6:])), [], []
    for i, img in enumerate(n.frames()):
        if i >= len(idx) or idx[i] >= dead:
            break
        k = int(idx[i])
        use, stands = info[k, :2]
        if not use or i % (3 if stands and not info[k, 6] else 12):
            continue
        pan = info[min(len(info) - 1, k + int(rng.integers(0, 7))), 5]
        jpg.append(cv2.imencode(".jpg", crop(img, pan), [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel())
        rows.append((*info[k, 1:], i))
    if not rows:
        return {"night": n.dir.name, "pictures": 0}
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(dst, jpg=np.concatenate(jpg), at=np.cumsum([0] + [len(j) for j in jpg]), rows=np.array(rows, np.float32))
    return {"night": n.dir.name, "pictures": len(rows), "standing": int(np.array(rows)[:, 0].sum())}


def _load(names) -> Tuple[list, np.ndarray]:
    jpg, rows = [], []
    for f in names:
        z = np.load(f)
        b, at = z["jpg"], z["at"]
        jpg += [b[x:y] for x, y in zip(at, at[1:])]
        rows.append(z["rows"])
    return jpg, np.concatenate(rows)


def train(a) -> None:
    from concurrent.futures import ThreadPoolExecutor

    import cv2

    from ucnrl.perception.data import is_val
    from ucnrl.perception.train import CKPT_DIR

    cv2.setNumThreads(1)
    files = sorted(DATA.glob("2*.npz"))
    (tj, tr), (vj, va) = _load([f for f in files if not is_val(f.stem)]), _load([f for f in files if is_val(f.stem)])
    y, dark, dolls, cover = (tr[:, k] > 0.5 for k in (0, 2, 3, 5))
    goal = np.where(cover, 0.5, y).astype(np.float32)  # a scare or an ad over the whole screen: no evidence either way
    print(f"[CLOSER] {len(tr)} pictures ({y.sum()} standing, {(y & dark).sum()} of them in the dark, {(y & dolls).sum()} behind the Minireenas), "
          f"validation {len(va)} ({int(va[:, 0].sum())})", flush=True)
    w = np.zeros(len(tr))
    for view, share in ((~dark & ~dolls, 0.22), (dark & ~dolls, 0.11), (dolls, 0.12)):
        for q in (y & view & ~cover, ~y & view & ~cover):
            w[q] = share / max(1, q.sum())
    w[cover] = 0.1 / max(1, cover.sum())
    net = CloserNet().cuda().to(memory_format=torch.channels_last)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    steps, rng = a.steps, np.random.default_rng(0)
    dec = lambda j: np.stack([cv2.imdecode(b, cv2.IMREAD_COLOR) for b in j])  # noqa: E731
    ex = ThreadPoolExecutor(10)
    todo, t0, run = [], time.time(), 0.0
    for k in range(steps):
        while len(todo) < 12:
            i = rng.choice(len(tr), a.batch, p=w / w.sum())
            todo.append((ex.submit(dec, [tj[q] for q in i]), torch.from_numpy(goal[i])))
        x, t = todo.pop(0)
        x, t = torch.from_numpy(x.result()).cuda(), t.cuda()
        x = (x.float() * (torch.rand(len(x), 1, 1, 1, device="cuda") * 0.6 + 0.7) + torch.randn(len(x), 1, 1, 1, device="cuda") * 3).clamp(0, 255)
        x = torch.roll(x, (int(rng.integers(-6, 7)), int(rng.integers(-16, 17))), (1, 2))
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, k / 200) * 0.5 * (1 + np.cos(np.pi * k / steps))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(x)
        loss = nn.functional.binary_cross_entropy_with_logits(out.float(), t * 0.98 + 0.01)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        run += float(loss.detach())
        if (k + 1) % (steps // 4) == 0:
            net.eval()
            with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16):
                p = np.concatenate([net(torch.from_numpy(z).cuda()).float().sigmoid().cpu().numpy() for z in ex.map(dec, [vj[q:q + 256] for q in range(0, len(vj), 256)])])
            net.train()
            s, msk, d, m, c = (va[:, k] > 0.5 for k in (0, 1, 2, 3, 5))
            print(f"[CLOSER] covered pictures: {np.quantile(p[c], (0.1, 0.5, 0.9)).round(2)} ({c.sum()})", flush=True)
            rep = " ".join(f"{nm}: hit {(p[s & q] > 0.5).mean():.3f} false {(p[~s & q] > 0.5).mean():.4f} ({int((s & q).sum())}/{int((~s & q).sum())})"
                           for nm, q in (("all", ~c), ("open", ~msk & ~d & ~m & ~c), ("mask", msk & ~d & ~m & ~c), ("dark", ~msk & d & ~m & ~c),
                                         ("mask+dark", msk & d & ~m & ~c), ("dolls", ~msk & m & ~c), ("mask+dolls", msk & m & ~c)))
            print(f"[CLOSER] step {k + 1} loss {run / (steps // 4):.4f} {time.time() - t0:.0f} s | {rep}", flush=True)
            run = 0.0
    (CKPT_DIR / a.name).mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "closer", "net": net.state_dict()}, CKPT_DIR / a.name / "latest.pt")


def main() -> None:
    p = argparse.ArgumentParser(description="A closer look at Nightmare BB's place")
    p.add_argument("what", choices=("extract", "train"))
    p.add_argument("nights", nargs="*")
    p.add_argument("--name", default="closer_v1")
    p.add_argument("--steps", type=int, default=6000)
    p.add_argument("--batch", type=int, default=128)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--workers", type=int, default=6)
    a = p.parse_args()
    if a.what == "train":
        return train(a)
    from concurrent.futures import ProcessPoolExecutor

    from ucnrl.perception.data import find_nights

    with ProcessPoolExecutor(a.workers) as ex:
        for f, d in [(ex.submit(extract, d), d) for d in find_nights(a.nights)]:
            try:
                print(f.result(), flush=True)
            except Exception as e:  # one broken night must not lose the rest
                print(f"{d.name}: FAILED {e!r}", flush=True)


if __name__ == "__main__":
    main()
