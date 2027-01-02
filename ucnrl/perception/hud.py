"""The numbers on the screen: power, coins, temperature and the clock, read by a small network from full-size pictures.

The template matching of ``bridge/hud_ocr.py`` fails on the darkened pictures a night consists of (power never, coins on half of them, 2026-12-25).
Labels come from memory. A covered or dark number gives a flat answer, and ``Hud`` then keeps what it knew.

    python -m ucnrl.perception.hud extract recordings/session*
    python -m ucnrl.perception.hud train --name hud_v1
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import torch
import torch.nn as nn

from ucnrl.paths import ROOT

BOXES = {"power": (20, 596), "coins": (84, 40), "temp": (1190, 662), "clock": (1190, 46)}  # left, top in a 1280x720 picture
W, H = 88, 44
SIZES = {"power": (101,), "coins": (100,), "temp": (121,), "clock": (5, 6, 10, 10)}  # answers; the clock digit by digit
DATA = ROOT / "recordings" / "hud"


def crops(img: np.ndarray) -> np.ndarray:
    """1280x720 BGR picture -> [4, H, W] grey."""
    return np.stack([img[y:y + H, x:x + W].max(2) for x, y in BOXES.values()])


class HudNet(nn.Module):
    """One trunk for the four places, an own last layer for each."""

    def __init__(self) -> None:
        super().__init__()
        layers, c = [], 1
        for d, s in ((24, 1), (32, 2), (48, 1), (64, 2), (96, 2)):
            layers += [nn.Conv2d(c, d, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(d), nn.SiLU()]
            c = d
        self.trunk = nn.Sequential(*layers, nn.Flatten())
        self.out = nn.ModuleList([nn.Sequential(nn.Linear(96 * 6 * 11, 128), nn.SiLU(), nn.Linear(128, sum(s))) for s in SIZES.values()])

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """uint8 [n, 4, H, W] -> [n, all answers side by side]."""
        n = x.shape[0]
        x = x.reshape(n * 4, 1, H, W).to(self.out[0][0].weight.dtype) / 255.0
        x = x / (x.amax((2, 3), keepdim=True) + 0.08)  # the game darkens and brightens the whole screen
        f = self.trunk(x).reshape(n, 4, -1)
        return torch.cat([layer(f[:, k]) for k, layer in enumerate(self.out)], 1)


SPLITS = [q for s in SIZES.values() for q in s]


def load_hud(path: str, dev: torch.device):
    """The network as one compiled call: uint8 crops [n, 4, H, W] -> answers."""
    net = HudNet().to(dev).eval()
    net.load_state_dict(torch.load(path, map_location=dev, weights_only=False)["net"])
    if dev.type == "cuda":
        net = net.half()
    blank = torch.zeros((1, 4, H, W), dtype=torch.uint8, device=dev)
    with torch.inference_mode():
        net = torch.jit.freeze(torch.jit.trace(net, blank))
        for _ in range(4):
            net(blank)
    return net


class Hud:
    """The numbers as the player knows them: one that two pictures in a row show clearly is believed, everything else changes nothing.
    ``power``, ``coins``, ``temp``, ``clock`` (seconds)."""

    SURE = 0.9
    START = (100.0, 0.0, 60.0, 0.0)

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.now, self.last, self.fresh = list(self.START), [None] * 4, [False] * 4
        self.pictures, self.odd, self.odd_value = 0, 0, None  # pictures since the power was last read; how often in a row another number
        self.strange, self.strange_value = 0, None  # the same for the coins

    def update(self, answers: np.ndarray) -> list:
        """``answers``: one row of the network's output."""
        got, at = [], 0
        for n in SPLITS:
            z = answers[at:at + n]
            p = np.exp(z - z.max())
            got.append((int(z.argmax()), float(p.max() / p.sum())))
            at += n
        digits, sure = [v for v, _ in got[3:]], min(c for _, c in got[3:])
        read = [v if c > self.SURE else None for v, c in got[:3]]
        read.append(digits[0] * 60 + digits[1] * 10 + digits[2] + digits[3] / 10 if sure > self.SURE else None)
        self.fresh = [False] * 4
        for k, v in enumerate(read):
            before, self.last[k] = self.last[k], v
            if v is None or before is None or not (abs(v - before) <= 0.11 if k == 3 else v == before):
                continue
            if k == 0 and not self._possible_power(float(v)) or k == 1 and not self._possible_coins(float(v)):
                continue
            self.now[k], self.fresh[k] = float(v), True
        return self.now

    def _possible_coins(self, v: float) -> bool:
        """Coins come one by one and go by five or ten. A digit too many (22 for 2) was read once a minute, for up to six seconds: with it a Death Coin was thought to be bought and
        used, and Funtime Foxy, whom it sends away, ended the night at 1 AM (AI 49, 2026-12-30). A scare over them reads as 7 for half a second."""
        step = v - self.now[1]
        if step in (-10, -9, -8, -5, -4, -2, -1, 0, 1, 2, 3):  # (one or two found while a scare hid the count)
            self.strange = 0
            return True
        self.strange = self.strange + 1 if v == self.strange_value else 0
        self.strange_value = v
        return self.strange > (400 if step >= 8 else 45)

    def _possible_power(self, v: float) -> bool:
        """Power only falls, and slowly. Another number has to be read for two seconds before it is believed."""
        self.pictures += 1
        if -0.5 <= self.now[0] - v <= 3.0 + self.pictures / 20.0:
            self.pictures, self.odd = 0, 0
            return True
        self.odd = self.odd + 1 if v == self.odd_value else 0
        self.odd_value = v
        return self.odd > 100


class NightTime:
    """When the night began, from the tenths of a second on the screen, which nothing ever covers. Tenth T first shows in the picture of game loop
    6 T + 1, presented a quarter of a loop at most around its time (8 recorded nights), and the loops keep to 60 a second: so a few marks give the
    loop number at any moment. A misread clock can't move it: while the night's own time is still to be seen, no other is believed, and else only one on
    which several marks in a row agree. (Five in a row weren't enough: 2:57 was read as 0:57 for a second, and a night of 178 s began anew, 2026-12-27.)"""

    KEEP, SURE, GONE, OVER = 90, 0.9, 8.0, 3.0  # OVER: between two nights the clock is gone for longer than that
    # A picture can only be late, and on some nights most of them are: the middle of the marks put the beginning up to 0.24 loops late, 25 % of the keys were booked a loop
    # too early, and two nights of eight ended on an S that went out a loop too soon (session 101). So the earliest marks count: live they are right to 0.1 loops. (With 0.12
    # added to them 46 % of the keys of one night were booked wrongly, and Golden Freddy ended another at 5 s, session 102.) A mark far below the others comes from a moment in
    # which the game was a loop or two ahead: three of these had put the beginning off by a whole loop for 17 s
    FIRST, TAIL = 5, 0.35 / 60.0

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.marks: list = []
        self.other: list = []  # marks that say something else
        self.last, self.when, self.seen = -1, 0.0, 0.0
        self.sure = 0.0  # when all of the digits last fitted

    def update(self, answers: np.ndarray, present: float) -> None:
        """``answers``: one row of the network's output; ``present``: perf_counter time of the picture."""
        got, at = [], sum(SPLITS[:3])
        for n in SPLITS[3:]:
            z = answers[at:at + n]
            p = np.exp(z - z.max())
            got.append((int(z.argmax()), float(p.max() / p.sum())))
            at += n
        if min(c for _, c in got) < self.SURE:
            return
        t = got[0][0] * 600 + got[1][0] * 100 + got[2][0] * 10 + got[3][0]
        new = t == self.last + 1 and 0.0 < present - self.when < 0.2  # this tenth has just begun
        if t != self.last:
            self.last, self.when = t, present
        mark = present - (6 * t + 1) / 60.0
        off = mark - self.begin
        whole = 60.0 * round(off / 60.0)  # the minutes misread
        if self.marks and -0.03 < off - whole < 0.13 and (whole == 0.0 or len(self.marks) >= 20 and present - self.sure < self.GONE):
            self.seen = present
            if whole:
                return
            self.sure = present
            if new and (len(self.marks) < 5 or abs(mark - self.begin) < 0.03):
                self.marks = (self.marks + [mark])[-self.KEEP:]
                self.other = []
        elif new:
            self.other = [(m, w) for m, w in self.other if present - w < 2.5 and abs(m - mark) < 0.05] + [(mark, present)]
            # the next night, or this one was misread: five in a row; when no clock was to be seen before, three, or two that say it has just begun. (Right behind a death three
            # of these do as well: with five he joined 9 of 17 nights at loop 57 instead of 28, sessions 101 and 102)
            if len(self.marks) >= 20 and present - self.seen < self.OVER:
                self.other = []
                return
            known = self.marks and present - self.seen < (self.GONE if len(self.marks) >= 20 else 0.8)
            just = present - mark <= 1.5
            if len(self.other) >= ((3 if just else 5) if known else (2 if just else 3)):
                self.marks, self.other, self.seen = [m for m, _ in self.other], [], present

    @property
    def begin(self) -> float:
        if not self.marks:
            return 0.0
        least = float(np.median(self.marks)) - self.TAIL
        return float(np.median(sorted(m for m in self.marks if m >= least)[:self.FIRST]))


class Thermometer:
    """The temperature as somebody knows it who knows his own fan and tools: it follows exact rules (#80-#83, #133, #134). The reading
    on the screen only corrects it. Above 100 degrees, which the recordings hardly show, 115 was read as 65 for ten seconds: 2 of 12
    live nights ended by Jack-O-Chica (2026-12-25)."""

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.t = 60.0

    def update(self, frames: float, fan: bool, silent: bool, ac: bool, heater: bool, read: Optional[float]) -> float:
        """``frames``: game frames since the last call; ``silent``, ``ac``, ``heater``: the tool that is on; ``read``: a fresh reading, or None."""
        rate = (-1 / 24 if silent else -1 / 30) if fan else (1 / 120 if silent else 0.0 if ac else 1 / 60)
        rate += (1 / 15 if heater and self.t < 110.0 else 0.0) - (1 / 15 if ac else 0.0)
        self.t = min(120.0, max(60.0, self.t + rate * frames))
        if read is not None and abs(read - self.t) <= 3.0:
            self.t = min(max(self.t, read), read + 0.99)
        return self.t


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
    pics, rows, was = [], [], -1
    for i, img in enumerate(n.frames()):
        if i >= len(idx) or idx[i] >= dead:
            break
        coins = int(snaps[idx[i]].c("F coin", 0))
        if i % 15 and coins == was:
            continue
        was = coins
        st = decode_state(snaps[idx[i]])
        t = int(round(st.clock_sec * 10))
        rows.append((int(np.floor(st.power)), min(99, coins), int(snaps[idx[i]].c("power left 3", 60)), t // 600, t // 100 % 6, t // 10 % 10, t % 10))
        pics.append(crops(img))
    if not rows:
        return {"night": n.dir.name, "pictures": 0}
    DATA.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(dst, x=np.stack(pics), y=np.clip(np.array(rows), 0, None).astype(np.int16))
    return {"night": n.dir.name, "pictures": len(rows)}


def train(a) -> None:
    from ucnrl.perception.data import is_val
    from ucnrl.perception.train import CKPT_DIR

    files = sorted(DATA.glob("2*.npz"))
    load = lambda fs: tuple(torch.from_numpy(np.concatenate(q)) for q in zip(*[(z["x"], z["y"]) for f in fs for z in (np.load(f),)]))  # noqa: E731
    (x, y), (vx, vy) = load([f for f in files if not is_val(f.stem)]), load([f for f in files if is_val(f.stem)])
    print(f"[HUD] {len(x)} pictures, validation {len(vx)}", flush=True)
    y = torch.minimum(y.long(), torch.tensor(SPLITS) - 1)
    net = HudNet().cuda()
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.02)
    x, t0 = x.pin_memory(), time.time()
    seen = [torch.bincount(y[:, k], minlength=n).float() for k, n in enumerate(SPLITS)]
    w = sum((1.0 / seen[k][y[:, k]].sqrt()) for k in range(3))  # rare numbers more often
    for k in range(a.steps):
        i = torch.multinomial(w, a.batch, replacement=True) if len(w) < 2 ** 24 else torch.randint(len(x), (a.batch,))
        b, t = x[i].cuda(non_blocking=True), y[i].cuda(non_blocking=True)
        b = torch.roll(b, (int(torch.randint(-1, 2, ())), int(torch.randint(-1, 2, ()))), (2, 3))
        for g in opt.param_groups:
            g["lr"] = a.lr * min(1.0, k / 200) * 0.5 * (1 + np.cos(np.pi * k / a.steps))
        with torch.autocast("cuda", dtype=torch.bfloat16):
            out = net(b)
        loss = sum(nn.functional.cross_entropy(o.float(), t[:, q]) for q, o in enumerate(out.split(SPLITS, 1)))
        opt.zero_grad(set_to_none=True)
        loss.backward()
        opt.step()
        if (k + 1) % (a.steps // 4) == 0:
            net.eval()
            with torch.no_grad():
                p = torch.cat([net(vx[q:q + 512].cuda()).float().cpu() for q in range(0, len(vx), 512)])
            net.train()
            rep = []
            for q, (nm, o) in enumerate(zip(("power", "coins", "temp", "min", "10 s", "s", "0.1 s"), p.split(SPLITS, 1))):
                c, v = o.softmax(1).max(1)
                sure = c > 0.95
                rep.append(f"{nm} {(v == vy[:, q]).float().mean():.4f}, sure {sure.float().mean():.3f} -> {(v == vy[:, q])[sure].float().mean():.4f}")
            print(f"[HUD] step {k + 1} loss {float(loss):.3f} {time.time() - t0:.0f} s | " + " | ".join(rep), flush=True)
            (CKPT_DIR / a.name).mkdir(parents=True, exist_ok=True)
            torch.save({"kind": "hud", "net": net.state_dict()}, CKPT_DIR / a.name / "latest.pt")


def main() -> None:
    p = argparse.ArgumentParser(description="Reads the numbers on the screen")
    p.add_argument("what", choices=("extract", "train"))
    p.add_argument("nights", nargs="*")
    p.add_argument("--name", default="hud_v1")
    p.add_argument("--steps", type=int, default=4000)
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
