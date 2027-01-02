"""Which of the eleven places on a camera picture show a Faz-Coin.

The coins always lie on the same eleven spots of the room, whatever the camera ("F coin 2", #660, #973-#975), and move with the pan. So the player
looks at those spots only, in full size: one picture is enough, also through the static, and he knows where to send the pointer.

    python -m ucnrl.perception.coins extract recordings/session*
    python -m ucnrl.perception.coins train --name coins_v1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import torch
import torch.nn as nn

from ucnrl.paths import ROOT

# In game pixels (1920x1080, before the pan)
SPOTS = np.array([(429, 635), (514, 810), (624, 660), (659, 770), (779, 835), (939, 875), (1594, 875), (1754, 825), (1794, 680), (1944, 835), (2069, 705)], np.float32)
SIDE = 72  # of a patch in a 1280x720 picture; a coin is 67 wide
EDGE = 12  # a coin whose middle is closer to the edge of the screen can't be reached
DATA = ROOT / "recordings" / "coins"


def places(pan: float) -> np.ndarray:
    """[11, 2] the spots' middles in a 1280x720 picture."""
    return (SPOTS - np.array([pan, 0.0], np.float32)) / 1.5


def patches(img: np.ndarray, pan: float) -> np.ndarray:
    """1280x720 picture -> [11, SIDE, SIDE, 3], black where the screen ends."""
    out = np.zeros((len(SPOTS), SIDE, SIDE, 3), np.uint8)
    for k, (x, y) in enumerate(places(pan)):
        x, y = int(round(x)) - SIDE // 2, int(round(y)) - SIDE // 2
        a, b, c, d = max(0, x), min(1280, x + SIDE), max(0, y), min(720, y + SIDE)
        if b > a and d > c:
            out[k, c - y:d - y, a - x:b - x] = img[c:d, a:b]
    return out


class CoinNet(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        layers, c = [], 3
        for d in (24, 48, 64, 96):
            layers += [nn.Conv2d(c, d, 3, stride=2, padding=1, bias=False), nn.BatchNorm2d(d), nn.SiLU()]
            c = d
        self.body = nn.Sequential(*layers, nn.Flatten(), nn.Linear(96 * 25, 64), nn.SiLU(), nn.Linear(64, 1))

    def forward(self, bgr: torch.Tensor) -> torch.Tensor:
        """uint8 [n, SIDE, SIDE, 3] -> logits [n]."""
        x = bgr.permute(0, 3, 1, 2).to(self.body[-1].weight.dtype) / 255.0
        return self.body(torch.sqrt(x) * 2.0 - 0.8).squeeze(1)


def load_coins(path: str, dev: torch.device):
    """The network as one compiled call: uint8 patches [11, SIDE, SIDE, 3] -> logits [11]."""
    net = CoinNet().to(dev).eval()
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["net"])
    if dev.type == "cuda":
        net = net.half()
    blank = torch.zeros((len(SPOTS), SIDE, SIDE, 3), dtype=torch.uint8, device=dev)
    with torch.inference_mode():
        net = torch.jit.freeze(torch.jit.trace(net, blank))
        for _ in range(4):
            net(blank)
    return net


class CoinFinder:
    """What the player makes of it: how many coins he can reach, and where the next one is. A coin he has just taken is still in the pictures
    of the next frames; its spot counts again on the next camera, where all coins are new (#660)."""

    def __init__(self) -> None:
        self.cam, self.taken, self.goal = None, set(), None

    def update(self, prob: np.ndarray, cam: Optional[int], pan: float) -> Tuple[int, Optional[Tuple[int, int]]]:
        """``prob``: [11] from the picture (zeros while it shows another view); ``cam``: the camera on the screen, None without one ->
        (coins in reach, where to send the pointer in 1280x720 pixels)."""
        if cam != self.cam:
            self.cam, self.taken, self.goal = cam, set(), None
        at = places(pan)
        ok = [k for k in range(len(SPOTS)) if cam is not None and k not in self.taken and prob[k] > 0.5 and EDGE <= at[k, 0] <= 1280 - EDGE]
        if not ok:
            self.goal = None
            return 0, None
        if self.goal not in ok:  # from the map, where the pointer comes from
            self.goal = min(ok, key=lambda k: (at[k, 0] - 900) ** 2 + (at[k, 1] - 500) ** 2)
        return len(ok), (int(round(at[self.goal, 0])), int(round(at[self.goal, 1])))

    def took(self) -> None:
        """The pointer has been on the goal."""
        if self.goal is not None:
            self.taken.add(self.goal)
            self.goal = None


def extract(folder: Path) -> dict:
    import cv2

    from ucnrl.bridge.recording import Night, picture_lags
    from ucnrl.bridge.ucn_state import decode_state

    n = Night(folder)
    dst = DATA / f"{n.dir.name}.npz"
    if dst.exists():
        return {"night": n.dir.name, "cached": True}
    cv2.setNumThreads(1)
    snaps = list(n.states())
    idx = n.state_for_frame(np.array([s.loop for s in snaps]), picture_lags(n, snaps)[0])
    dead = next((i for i, s in enumerate(snaps) if s.c("jumpscare") not in (0, 100)), len(snaps))
    rng, jpg, lab = np.random.default_rng(int(n.dir.name[-6:])), [], []
    for i, img in enumerate(n.frames()):
        if i >= len(idx) or idx[i] >= dead:
            break
        k = int(idx[i])
        s, st = snaps[k], decode_state(snaps[k])
        if not (st.on_cams and st.mon_ready_up) or i % 2:
            continue
        there = {(int(round(a.x)), int(round(a.y))): a.val(0) == 1 for a in s.actives.get("F coin 2", [])}
        y = np.array([there.get((int(x), int(yy)), False) for x, yy in SPOTS])
        if len(there) != len(SPOTS):
            continue
        # the frames around a change belong to either side
        near = [snaps[q] for q in (max(0, k - 2), min(len(snaps) - 1, k + 2))]
        same = np.array([all(any(a.val(0) == (1 if y[j] else a.val(0)) and (a.val(0) == 1) == y[j] for a in q.actives.get("F coin 2", [])
                                 if abs(a.x - SPOTS[j, 0]) < 2 and abs(a.y - SPOTS[j, 1]) < 2) for q in near) for j in range(len(SPOTS))])
        seen = np.abs(places(s.scroll_x)[:, 0] - 640) < 640 - EDGE
        pick = np.flatnonzero(same & seen & y).tolist() + rng.permutation(np.flatnonzero(same & seen & ~y))[:2].tolist()
        if not pick:
            continue
        p = patches(img, s.scroll_x + float(rng.integers(-6, 7)))
        for j in pick:
            jpg.append(cv2.imencode(".jpg", p[j], [cv2.IMWRITE_JPEG_QUALITY, 95])[1].ravel())
            lab.append((y[j], j, st.cam_id))
    if not lab:
        return {"night": n.dir.name, "patches": 0}
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez(dst, jpg=np.concatenate(jpg), at=np.cumsum([0] + [len(j) for j in jpg]), y=np.array(lab, np.int16))
    return {"night": n.dir.name, "patches": len(lab), "coins": int(np.array(lab)[:, 0].sum())}


def train(a) -> None:
    import cv2

    from ucnrl.perception.data import is_val
    from ucnrl.perception.train import CKPT_DIR

    def load(files):
        x, y = [], []
        for f in files:
            z = np.load(f)
            b, at = z["jpg"], z["at"]
            x += [cv2.imdecode(b[p:q], cv2.IMREAD_COLOR) for p, q in zip(at, at[1:])]
            y.append(z["y"][:, 0])
        return torch.from_numpy(np.stack(x)), torch.from_numpy(np.concatenate(y)).float()

    files = sorted(DATA.glob("2*.npz"))
    (x, y), (vx, vy) = load([f for f in files if not is_val(f.stem)]), load([f for f in files if is_val(f.stem)])
    print(f"[COINS] {len(x)} patches ({int(y.sum())} coins), validation {len(vx)} ({int(vy.sum())})", flush=True)
    net = CoinNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    w, t0 = torch.where(y > 0.5, 0.5 / y.sum(), 0.5 / (1 - y).sum()), time.time()
    for k in range(a.steps):
        i = torch.multinomial(w, a.batch, replacement=True)
        b, t = x[i].cuda(), y[i].cuda()
        b = (b.float() * (torch.rand(len(b), 1, 1, 1, device="cuda") * 0.6 + 0.7)).clamp(0, 255)
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, k / 200) * 0.5 * (1 + np.cos(np.pi * k / a.steps))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(b)
        loss = nn.functional.binary_cross_entropy_with_logits(out.float(), t * 0.98 + 0.01)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (k + 1) % (a.steps // 3) == 0:
            net.eval()
            with torch.no_grad():
                p = torch.cat([net(vx[q:q + 1024].cuda()).float().sigmoid().cpu() for q in range(0, len(vx), 1024)])
            net.train()
            print(f"[COINS] step {k + 1} loss {float(loss):.4f} {time.time() - t0:.0f} s | seen {(p[vy > 0.5] > 0.5).float().mean():.4f} false {(p[vy < 0.5] > 0.5).float().mean():.4f}", flush=True)
            (CKPT_DIR / a.name).mkdir(parents=True, exist_ok=True)
            torch.save({"kind": "coins", "net": net.state_dict()}, CKPT_DIR / a.name / "latest.pt")


def main() -> None:
    p = argparse.ArgumentParser(description="Finds the Faz-Coins on a camera picture")
    p.add_argument("what", choices=("extract", "train"))
    p.add_argument("nights", nargs="*")
    p.add_argument("--name", default="coins_v1")
    p.add_argument("--steps", type=int, default=3000)
    p.add_argument("--batch", type=int, default=256)
    p.add_argument("--lr", type=float, default=2e-3)
    p.add_argument("--workers", type=int, default=5)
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
