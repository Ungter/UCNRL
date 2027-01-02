"""One network for everything that is read from the picture: the cues of the eyes, the player's own state, the numbers, the coins, Nightmare BB and the button of a call.

These were six networks (nets.EyeNet, body, hud, coins, closer, button), each with a picture of its own. Here a ResNet-18 reads the whole picture once: the 1280x720 pixels go in
folded into 640x360 with four times the channels, so nothing is scaled away, and the parts that need detail look at its early layers where the thing they look for is. Only the small
readers of digits and bars keep their own few layers, inside the same network. It learns from pictures in the game's own colours (``true_colors`` recordings, see bridge/hdr.py).

    python -m ucnrl.perception.fused extract recordings/session10[1-9] --out recordings/fused
    python -m ucnrl.perception.fused train --name fused_v1 --data recordings/fused --eyes checkpoints/live/eyes_v5.pt
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from ucnrl.paths import ROOT
from ucnrl.perception import body, closer, coins, hud
from ucnrl.perception.data import VISION_SLOTS, is_val
from ucnrl.perception.nets import _MEAN, _STD, EyeNet, cue_loss
from ucnrl.perception.train import SLOT_NAMES, draw_weights, in_the_picture, pos_weights, report, summary
from ucnrl.sim.seeing import NBB

DATA = ROOT / "recordings" / "fused"
VERSION = 1
N_CUES, N_BODY, N_HUD, N_COINS = len(VISION_SLOTS), sum(body.OUT.values()), sum(hud.SPLITS), len(coins.SPOTS)
CUES, BODY, HUD, COINS, STANDS = (slice(a, b) for a, b in zip(np.cumsum([0, N_CUES, N_BODY, N_HUD, N_COINS]), np.cumsum([N_CUES, N_BODY, N_HUD, N_COINS, 1])))
_SQUEEZED = [k for k in body.OUT if k not in ("usage", "noise")]


def _conv(a: int, b: int, s: int = 1) -> List[nn.Module]:
    return [nn.Conv2d(a, b, 3, stride=s, padding=1, bias=False), nn.BatchNorm2d(b), nn.SiLU(inplace=True)]


def cut(f: torch.Tensor, left: torch.Tensor, top: torch.Tensor, w: int, h: int, step: float) -> torch.Tensor:
    """Pieces [n, k, c, h, w] of the feature maps f [n, c, H, W] whose cells are ``step`` pixels wide; left, top [n, k] in pixels. Zero beyond the edge."""
    if f.dtype == torch.bfloat16:  # (training: its 8 bits put a place up to 0.3 cells off, and neighbours fall together; the half floats of play are exact to 0.05)
        f = f.float()
    n, c, hh, ww = f.shape
    k = left.shape[1]
    xs = (left.unsqueeze(2) / step + torch.arange(w, device=f.device, dtype=left.dtype) + 0.5) / ww * 2.0 - 1.0
    ys = (top.unsqueeze(2) / step + torch.arange(h, device=f.device, dtype=left.dtype) + 0.5) / hh * 2.0 - 1.0
    grid = torch.stack([xs.unsqueeze(2).expand(n, k, h, w), ys.unsqueeze(3).expand(n, k, h, w)], dim=4).reshape(n, k * h, w, 2)
    return F.grid_sample(f, grid.to(f.dtype), mode="bilinear", padding_mode="zeros", align_corners=False).reshape(n, c, k, h, w).transpose(1, 2)


class FusedNet(nn.Module):
    def __init__(self, pretrained: bool = True, cells: int = 48, hidden: int = 512) -> None:
        super().__init__()
        eye = EyeNet(pretrained=pretrained, cells=cells, hidden=hidden)
        first = eye.stem[0]
        self.conv1 = nn.Conv2d(24, 64, 7, stride=2, padding=3, bias=False)
        with torch.no_grad():  # at first the four pixels of a cell count alike, as in the scaled picture, and the brightened copy not at all
            self.conv1.weight.zero_()
            self.conv1.weight[:, :12] = first.weight.repeat_interleave(4, dim=1) / 4.0
        self.early = nn.Sequential(eye.stem[1], eye.stem[2])
        self.pool, self.layer1, self.layer2, self.layer3, self.layer4 = eye.stem[3], eye.stem[4], eye.stem[5], eye.stem[6], eye.stem[7]
        self.squeeze, self.head = eye.squeeze, eye.head
        self.register_buffer("mean", torch.tensor(_MEAN).view(1, 3, 1, 1) * 255.0)
        self.register_buffer("std", torch.tensor(_STD).view(1, 3, 1, 1) * 255.0)
        self.scene = nn.Sequential(*_conv(256, 64, 2), nn.Flatten(), nn.Linear(64 * 12 * 20, 256), nn.SiLU(inplace=True), nn.Linear(256, sum(body.OUT[k] for k in _SQUEEZED)))
        self.meter = body.BodyNet().meter
        self.digits = hud.HudNet()
        self.lateral = nn.ModuleList([nn.Conv2d(c, 64, 1) for c in (64, 128, 256)])
        self.button = nn.Sequential(*_conv(64, 64), *_conv(64, 48), nn.Conv2d(48, 1, 1))
        self.button[-1].bias.data.fill_(-6.0)
        self.coin = nn.Sequential(*_conv(64, 64, 2), *_conv(64, 96, 2), nn.Flatten(), nn.Linear(96 * 25, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
        self.near = nn.Sequential(*_conv(64, 64, 2), *_conv(64, 96, 2), *_conv(96, 128, 2))
        self.stands = nn.Sequential(nn.Linear(256, 64), nn.SiLU(inplace=True), nn.Linear(64, 1))
        spots = torch.from_numpy(coins.SPOTS.copy()).float()
        self.register_buffer("spots", spots)

    def forward(self, bgr: torch.Tensor, pan: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """uint8 [n, 720, 1280, 3], [n] the view's pan in game px as the player knows it -> all answers side by side (CUES, BODY, HUD, COINS, STANDS), the map of the button [n, 90, 160]."""
        n, dt = bgr.shape[0], self.conv1.weight.dtype
        x = bgr.permute(0, 3, 1, 2).to(dt)
        grey = x.amax(1)
        a, b, c, d = body.BARS
        bar = grey[:, b:d, a:c].unsqueeze(1) / 255.0
        lit = torch.sqrt(x / 255.0)
        lit = lit / (lit.mean((1, 2, 3), keepdim=True) * 4.0 + 0.1)
        y = torch.cat([F.pixel_unshuffle((x.flip(1) - self.mean) / self.std, 2), F.pixel_unshuffle(lit, 2)], 1)
        s = self.early(self.conv1(y.contiguous(memory_format=torch.channels_last)))  # 320 x 180: a cell is 4 pixels wide
        f1 = self.layer1(self.pool(s))
        f2 = self.layer2(f1)
        f3 = self.layer3(f2)
        f4 = self.layer4(f3)
        cues = self.head[1:](torch.cat([self.squeeze(f4).flatten(1), f4.amax((2, 3))], 1))
        own = torch.cat([self.meter(bar / (bar.amax((2, 3), keepdim=True) + 0.08)), self.scene(f3)], 1)
        numbers = self.digits(torch.stack([grey[:, v:v + hud.H, u:u + hud.W] for u, v in hud.BOXES.values()], 1))
        m = self.lateral[0](f1) + F.interpolate(self.lateral[1](f2), size=(90, 160), mode="nearest") + F.interpolate(self.lateral[2](f3), size=(90, 160), mode="nearest")
        pan = pan.to(torch.float32)
        px = (self.spots[:, 0].float().unsqueeze(0) - pan.unsqueeze(1)) / 1.5 - coins.SIDE / 2
        py = (self.spots[:, 1].float() / 1.5 - coins.SIDE / 2).unsqueeze(0).expand(n, -1)
        found = self.coin(cut(s, px, py, 18, 18, 4.0).reshape(n * N_COINS, 64, 18, 18)).reshape(n, N_COINS)
        him = self.near(cut(s, (closer.AT - pan * 2.0 / 3.0).unsqueeze(1), torch.full((n, 1), float(closer.TOP), device=pan.device), closer.W // 4, closer.H // 4, 4.0).squeeze(1))
        return torch.cat([cues, own, numbers, found, self.stands(torch.cat([him.mean((2, 3)), him.amax((2, 3))], 1))], 1), self.button(m)[:, 0]


def start_from(net: FusedNet, eyes: str = "", own: str = "", numbers: str = "") -> None:
    """The experts' weights where the parts are the same."""
    if eyes:
        sd = torch.load(eyes, map_location="cpu", weights_only=False)["net"]
        eye = EyeNet(pretrained=False)
        eye.load_state_dict(sd)
        with torch.no_grad():
            net.conv1.weight[:, :12] = eye.stem[0].weight.repeat_interleave(4, dim=1) / 4.0
        net.early[0].load_state_dict(eye.stem[1].state_dict())
        for k, name in enumerate(("layer1", "layer2", "layer3", "layer4")):
            getattr(net, name).load_state_dict(eye.stem[4 + k].state_dict())
        net.squeeze.load_state_dict(eye.squeeze.state_dict())
        net.head.load_state_dict(eye.head.state_dict())
    if own:
        b = body.BodyNet()
        b.load_state_dict(torch.load(own, map_location="cpu", weights_only=False)["net"])
        net.meter.load_state_dict(b.meter.state_dict())
    if numbers:
        net.digits.load_state_dict(torch.load(numbers, map_location="cpu", weights_only=False)["net"])


def load_fused(path: str, dev: torch.device):
    """The network as one compiled call: uint8 pictures [1, 720, 1280, 3], pans [1] -> (answers, map of the button)."""
    e = torch.load(path, map_location=dev, weights_only=False)
    assert tuple(e["slots"]) == VISION_SLOTS, "this network was trained for other cues"
    assert e.get("true_colors"), "this network has only seen the clipped colours (train --old), and play gives it the game's own"
    net = FusedNet(pretrained=False).to(dev, memory_format=torch.channels_last).eval()
    net.load_state_dict(e["net"])
    if dev.type == "cuda":
        net = net.half()
    blank = (torch.zeros((1, 720, 1280, 3), dtype=torch.uint8, device=dev), torch.zeros(1, device=dev))
    with torch.inference_mode():
        net = torch.jit.freeze(torch.jit.trace(net, blank, check_trace=False))
        for _ in range(4):
            net(*blank)
    return net


def is_fused(path: str) -> bool:
    return torch.load(path, map_location="cpu", weights_only=False).get("kind") == "fused"


# ---- pictures and labels ------------------------------------------------------------------------------------------------------------------------------

def extract(folder, out: Path, every: int = 6, most: int = 0, old: bool = False) -> dict:
    """One recorded night -> ``<out>/<night>.jpg`` (pictures one behind the other) and ``.npz``. ``most``: at most so many pictures; ``old``: also a night in the clipped colours."""
    import cv2

    from ucnrl.bridge.cues import blinded, memory_cues
    from ucnrl.bridge.recording import Night
    from ucnrl.bridge.ucn_state import build_obs, decode_state

    cv2.setNumThreads(1)
    n = Night(folder)
    dst = Path(out) / n.dir.name
    if dst.with_suffix(".npz").exists() and int(np.load(dst.with_suffix(".npz"))["version"]) == VERSION:
        return {"night": n.dir.name, "cached": True}
    if not n.manifest.get("true_colors") and not old:
        return {"night": n.dir.name, "skipped": "clipped colours"}
    S = {s.loop: s for s in n.states()}
    if len(S) < 200:
        return {"night": n.dir.name, "skipped": "too short"}
    loops = np.array(sorted(S))
    dead = next((l for l in loops if S[l].c("jumpscare") not in (0, 100)), loops[-1] + 1)
    # A picture is presented at its loop's nominal time, within a quarter of a loop
    t0 = float(np.median([s.t_read - s.loop / 60.0 for s in S.values()]))
    at = np.round(60.0 * (n.frame_t - t0)).astype(int)
    fits = np.array([l in S and 14 <= l < dead for l in at])
    row: Dict[int, tuple] = {}
    for l in loops[(loops >= 12) & (loops < dead + 3)]:
        s = S[l]
        st = decode_state(s)
        cue = build_obs(st, memory_cues(s, st), mask_blind=True, cam_static=True)[0][list(VISION_SLOTS)]
        office, dim = s.active("Active 2"), max(255 - s.alt(k, 0, 255) for k in ("PhantomFscare", "PhantomFscare 2", "Active 35"))
        place = int(s.alt("Active 20", 1, 5))
        own = (int(s.c("useage")), int(s.c("noise")), office.x - 960 if office is not None else -1, int(s.alt("Active 15", 0)), int(s.alt("mask", 0)), int(s.alt("pass out", 0) < 200),
               max(1, place) if place <= 4 else 0, int(s.alt("Active 34", 0) > 0 or s.alt("Active 24", 0) > 0) * 255 + min(255, dim), min(255, max(0, int(s.alt("Active 20", 0, 255)))))
        t = int(round(st.clock_sec * 10))
        numbers = (int(np.floor(st.power)), min(99, int(s.c("F coin", 0))), int(s.c("power left 3", 60)), t // 600, t // 100 % 6, t // 10 % 10, t % 10)
        there = {(int(round(a.x)), int(round(a.y))): a.val(0) == 1 for a in s.actives.get("F coin 2", [])}
        found = [-1] * N_COINS
        if st.on_cams and st.mon_ready_up and len(there) == N_COINS and st.static_a >= 0:
            found = [int(there.get((int(x), int(y)), False)) if coins.EDGE < (x - s.scroll_x) / 1.5 < 1280 - coins.EDGE else -1 for x, y in coins.SPOTS]
        mask = st.mask_raw != 0
        desk = st.mon_ready_down and not (mask and not 40 <= s.scroll_x <= 580)
        stands = (2 if blinded(s) else int(s.alt("Active 28", 2) == 1)) if desk else -1
        a = s.active("mute call")
        call = ((a.x - s.scroll_x) / 1.5, a.y / 1.5, 1.0) if a is not None and a.visible else (0.0, 0.0, 0.0)
        row[l] = cue, own, numbers, found, stands, s.scroll_x, call
    keep, last = np.zeros(len(at), bool), None
    for i in np.flatnonzero(fits):
        r = row[at[i]]
        what = (tuple(np.round(r[0][:-1] * 2)), r[2][1], r[4])
        if i % every == 0 or (last is not None and what != last and not most):
            keep[i] = True
        last = what
    if most and keep.sum() > most:
        k = np.flatnonzero(keep)
        keep[:] = False
        w = draw_weights(np.stack([row[at[i]][0] for i in k]))
        keep[np.random.default_rng(len(k)).choice(k, most, replace=False, p=w / w.sum())] = True
    size, rows = [0], []
    out.mkdir(parents=True, exist_ok=True)
    with dst.with_suffix(".jpg").open("wb") as fh:
        for i, img in enumerate(n.frames()):
            if i >= len(at) or not keep[i]:
                continue
            jpg = cv2.imencode(".jpg", img, [cv2.IMWRITE_JPEG_QUALITY, 93])[1].tobytes()
            fh.write(jpg)
            size.append(size[-1] + len(jpg))
            rows.append(at[i])
    if not rows:
        return {"night": n.dir.name, "skipped": "no pictures"}
    # around a change the label may belong to the picture before or behind: there coins and Nightmare BB aren't told
    steady = lambda l, k: all(q not in row or row[q][k] == row[l][k] for q in (l - 2, l - 1, l + 1, l + 2))  # noqa: E731
    np.savez_compressed(dst.with_suffix(".npz"), version=VERSION, at=np.array(size, np.int64), loop=np.array(rows), cues=np.array([row[l][0] for l in rows], np.float16),
                        own=np.array([row[l][1] for l in rows], np.int16), numbers=np.clip(np.array([row[l][2] for l in rows]), 0, None).astype(np.int16),
                        coins=np.array([row[l][3] if steady(l, 3) else [-1] * N_COINS for l in rows], np.int8), stands=np.array([row[l][4] if steady(l, 4) else -1 for l in rows], np.int8),
                        pan=np.array([row[l][5] for l in rows], np.float32), call=np.array([row[l][6] for l in rows], np.float32))
    return {"night": n.dir.name, "pictures": len(rows), "MB": round(size[-1] / 1e6)}


class Album:
    """All pictures in memory as JPEG, decoded on some threads as they are needed."""

    def __init__(self, nights: List[Path]) -> None:
        self.blob, self.where, z = [], [], []
        for k, f in enumerate(nights):
            q = np.load(f)
            z.append({n: q[n] for n in q.files})
            self.blob.append(np.fromfile(f.with_suffix(".jpg"), np.uint8))
            self.where += [(k, int(a), int(b)) for a, b in zip(q["at"], q["at"][1:])]
        cat = lambda n: np.concatenate([q[n] for q in z])  # noqa: E731
        self.cues = in_the_picture(cat("cues").astype(np.float32))
        self.own, self.numbers, self.coins, self.stands, self.pan, self.call = (cat(n) for n in ("own", "numbers", "coins", "stands", "pan", "call"))

    def __len__(self) -> int:
        return len(self.where)

    def picture(self, i: int) -> np.ndarray:
        import cv2

        k, a, b = self.where[i]
        return cv2.imdecode(self.blob[k][a:b], cv2.IMREAD_COLOR)

    def batches(self, order: np.ndarray, size: int, threads: int = 14, ahead: int = 8):
        """(which ones, uint8 [n, 720, 1280, 3]). The pictures lie in a ring of buffers: a batch is good until ``ahead`` more have been asked for."""
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        pin = torch.cuda.is_available()
        ring = [torch.empty((size, 720, 1280, 3), dtype=torch.uint8, pin_memory=pin) for _ in range(ahead + 2)]

        def put(buf: np.ndarray, at: int, i: int) -> None:
            buf[at] = self.picture(i)

        with ThreadPoolExecutor(threads) as ex:
            todo, chunks, begun = deque(), [order[a:a + size] for a in range(0, len(order), size)], 0
            while begun < len(chunks) or todo:
                while begun < len(chunks) and len(todo) <= ahead:
                    buf = ring[begun % len(ring)]
                    todo.append((chunks[begun], buf, [ex.submit(put, buf.numpy(), at, int(i)) for at, i in enumerate(chunks[begun])]))
                    begun += 1
                ids, buf, fs = todo.popleft()
                for q in fs:
                    q.result()
                yield ids, buf[:len(ids)]


def weights(a: Album) -> np.ndarray:
    """How often each picture is drawn: rare cues, coins, Nightmare BB both ways, and calls more often."""
    w = draw_weights(a.cues)
    dark, dolls = (a.cues[:, VISION_SLOTS.index(k)] > 0.5 for k in (106, 109))
    for on, share in ((a.stands == 1, 0.10), ((a.stands == 1) & dark, 0.04), ((a.stands == 1) & dolls, 0.03), ((a.stands == 0) & (dark | dolls), 0.05), ((a.coins == 1).any(1), 0.10), (a.call[:, 2] > 0, 0.06)):
        rate = on.mean()
        if rate > 0:
            w = np.where(on, np.maximum(w, min(share / rate, 40.0)), w)
    for col, least in ((0, 40), (1, 60), (2, 80)):  # rare numbers
        n = np.bincount(a.numbers[:, col], minlength=128)[a.numbers[:, col]]
        w = w * np.where(n < least, 2.0, 1.0)
    return w


def losses(z: torch.Tensor, where: torch.Tensor, y: dict, pw: torch.Tensor) -> Dict[str, torch.Tensor]:
    z = z.float()
    out = {"cues": 4.0 * cue_loss(z[:, CUES], y["cues"], pw), "body": 0.15 * body._loss(z[:, BODY], y["own"])[0]}
    want = torch.minimum(y["numbers"].long(), torch.tensor(hud.SPLITS, device=z.device) - 1)
    out["numbers"] = 0.10 * sum(F.cross_entropy(o, want[:, q]) for q, o in enumerate(z[:, HUD].split(hud.SPLITS, 1)))
    known = y["coins"] >= 0
    e = F.binary_cross_entropy_with_logits(z[:, COINS], y["coins"].clamp(min=0).float() * 0.98 + 0.01, reduction="none") * torch.where(y["coins"] == 1, 3.0, 1.0)
    out["coins"] = (e * known).sum() / known.sum().clamp(min=1)
    known = y["stands"] >= 0
    goal = torch.where(y["stands"] == 2, 0.5, y["stands"].clamp(min=0).float() * 0.98 + 0.01)
    e = F.binary_cross_entropy_with_logits(z[:, STANDS].squeeze(1), goal, reduction="none") * torch.where(y["stands"] == 1, 2.0, 1.0)
    out["stands"] = (e * known).sum() / known.sum().clamp(min=1)
    gy, gx = torch.meshgrid(torch.arange(90, device=z.device), torch.arange(160, device=z.device), indexing="ij")
    cx, cy = y["call"][:, 0] / 8.0 - 0.5, y["call"][:, 1] / 8.0 - 0.5
    t = torch.exp(-((gx - cx[:, None, None]) ** 2 / 3.0 + (gy - cy[:, None, None]) ** 2 / 1.5)) * y["call"][:, 2, None, None]
    m = where.float()
    out["button"] = (F.binary_cross_entropy_with_logits(m, t, reduction="none") * (0.02 + (t - m.sigmoid()).abs() ** 1.5) * 20.0).mean()
    return out


def evaluate(net, a: Album, batch: int = 64, most: int = 8000) -> dict:
    from ucnrl.perception.button import place

    net.eval()
    order = np.arange(len(a)) if len(a) <= most else np.sort(np.random.default_rng(0).choice(len(a), most, replace=False))
    Z, got = [], []
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        for ids, x in a.batches(order, batch):
            z, m = net(x.cuda(), torch.from_numpy(a.pan[ids]).cuda())
            Z.append(z.float().cpu())
            has = np.flatnonzero((a.call[ids, 2] > 0) | (ids % 7 == 0))
            got += [(int(ids[k]), *place(m[k].float().cpu().numpy())) for k in has]
    z = torch.cat(Z)
    rep = report(z[:, CUES].sigmoid().numpy(), a.cues[order], VISION_SLOTS)
    out = {"cues": rep, "summary": summary(rep)}
    _, r = body._loss(z[:, BODY], torch.from_numpy(a.own[order]), report=True)
    out["body"] = {k: ([round(float(torch.quantile(x.float()[:200000], q)), 1) for q in (0.5, 0.9, 0.99)] if k == "pan" else (round(float(x[0].float().mean()), 4), round(float(x[0][x[1] > 0.9].float().mean()), 4))) for k, x in r.items()}
    y = torch.from_numpy(a.numbers[order]).long()
    clear = torch.from_numpy(a.own[order][:, 7] < 90)
    out["numbers"] = {}
    for q, (nm, o) in enumerate(zip(("power", "coins", "temp", "min", "10 s", "s", "0.1 s"), z[:, HUD].split(hud.SPLITS, 1))):
        c, v = o.softmax(1).max(1)
        ok = (v == y[:, q]) & clear
        out["numbers"][nm] = (round(float(ok.sum() / clear.sum()), 4), round(float((ok & (c > 0.9)).sum() / ((c > 0.9) & clear).sum().clamp(min=1)), 4))
    c, p = a.coins[order], z[:, COINS].numpy() > 0
    out["coins"] = (round(float(p[c == 1].mean()), 4), round(float(p[c == 0].mean()), 4), int((c == 1).sum()))
    s, p = a.stands[order], z[:, STANDS].squeeze(1).numpy() > 0
    out["stands"] = (round(float(p[s == 1].mean()), 4) if (s == 1).any() else None, round(float(p[s == 0].mean()), 4), int((s == 1).sum()))
    g = np.array(got)
    t = a.call[g[:, 0].astype(int)]
    has, near = t[:, 2] > 0, (np.abs(g[:, 1] - t[:, 0]) < 30) & (np.abs(g[:, 2] - t[:, 1]) < 8) & (g[:, 3] > 0.4)
    out["button"] = (round(float(near[has].mean()), 4) if has.any() else None, round(float((g[~has, 3] > 0.4).mean()), 4), int(has.sum()))
    net.train()
    return out


def tell(r: dict) -> str:
    return f"{r['summary']} body {r['body']} numbers (right, right where sure) {r['numbers']} coins (seen, false) {r['coins']} N. BB {r['stands']} button {r['button']}"


def train(a) -> None:
    import cv2

    from ucnrl.perception.train import CKPT_DIR

    cv2.setNumThreads(1)
    torch.backends.cudnn.benchmark = True
    late = set(Path(a.without).read_text(encoding="utf-8").split()) if a.without else set()
    files = [f for d in a.data for f in sorted(Path(d).glob("2*.npz")) if f.stem not in late]
    tr, va = Album([f for f in files if not is_val(f.stem)]), Album([f for f in files if is_val(f.stem)])
    print(f"[FUSED] {len(tr)} pictures to learn from, {len(va)} from {sum(is_val(f.stem) for f in files)} other nights to check on", flush=True)
    net = FusedNet(pretrained=not (a.eyes or a.resume))
    if a.resume:
        net.load_state_dict(torch.load(a.resume, map_location="cpu", weights_only=False)["net"])
    else:
        start_from(net, a.eyes, a.body, a.hud)
    net = net.cuda().to(memory_format=torch.channels_last)
    slow = [p for n, p in net.named_parameters() if n.split(".")[0] in ("conv1", "early", "layer1", "layer2", "layer3", "layer4", "squeeze", "head")]
    fast = [p for n, p in net.named_parameters() if n.split(".")[0] not in ("conv1", "early", "layer1", "layer2", "layer3", "layer4", "squeeze", "head")]
    opt = torch.optim.AdamW([{"params": slow}, {"params": fast}], lr=a.lr, weight_decay=0.02, fused=True)
    avg = {k: v.detach().clone() for k, v in net.state_dict().items()}
    floats = [k for k, v in avg.items() if v.dtype.is_floating_point]
    ours, theirs = [avg[k] for k in floats], [net.state_dict()[k] for k in floats]
    w, pw, rng = weights(tr), torch.from_numpy(pos_weights(tr.cues)).cuda(), np.random.default_rng(a.seed)
    w, steps, step, t0 = w / w.sum(), a.steps, 0, time.time()
    run: Dict[str, float] = {}
    order = rng.choice(len(tr), steps * a.batch, p=w)
    net.train()
    for ids, x in tr.batches(order, a.batch):
        rate = min(1.0, (step + 1) / 300) * 0.5 * (1 + np.cos(np.pi * step / steps))
        opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr * a.slow * rate, a.lr * rate
        x = x.cuda()  # (waited for: the buffer is filled again while the card may still be some steps behind)
        gain = torch.rand(len(x), 1, 1, 1, device="cuda") * 0.4 + 0.8  # (brightness only: the layout has to stay true to the pixel)
        x = (x.float() * gain + (torch.rand(len(x), 1, 1, 1, device="cuda") - 0.5) * 6).clamp(0, 255)
        y = {k: torch.from_numpy(getattr(tr, k)[ids]).cuda(non_blocking=True) for k in ("cues", "own", "numbers", "coins", "stands", "call")}
        # The player's own reckoning is a little off, and at the desk it is up to six loops newer than the picture while the view turns (as in closer.py)
        pan = torch.from_numpy(tr.pan[ids]).cuda() + torch.randint(-7, 8, (len(ids),), device="cuda") + (y["stands"] >= 0) * torch.randint(-24, 25, (len(ids),), device="cuda")
        with torch.autocast("cuda", dtype=torch.bfloat16):
            z, m = net(x, pan)
        ls = losses(z, m, y, pw)
        loss = sum(ls.values())
        opt.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
        opt.step()
        step += 1
        keep = min(0.998, step / (step + 20))
        with torch.no_grad():
            torch._foreach_lerp_(ours, theirs, 1 - keep)
        if step % 50 == 0:
            for k, v in ls.items():
                run[k] = run.get(k, 0.0) + float(v.detach())
        if step % a.every == 0 or step == steps:
            now = {k: v.detach().clone() for k, v in net.state_dict().items()}
            net.load_state_dict(avg)
            r = evaluate(net, va)
            print(f"[FUSED] step {step}/{steps} {time.time() - t0:.0f} s, losses", {k: round(v / (a.every / 50), 3) for k, v in run.items()}, "|", tell(r), flush=True)
            out = CKPT_DIR / a.name
            out.mkdir(parents=True, exist_ok=True)
            torch.save({"kind": "fused", "net": net.state_dict(), "slots": list(VISION_SLOTS), "report": r, "step": step, "true_colors": not a.old}, out / "latest.pt")
            net.load_state_dict(now)
            net.train()
            run = {}
    for q in r["cues"]:
        if q["n_on"]:
            print(f"{q['cue']:20s} {q['n_on']:7d} {q['hit']:.3f} {q['false'] if q['false'] is not None else float('nan'):.4f} {q.get('mean_error', '')}")
    (out / "report.json").write_text(json.dumps(r, default=str), encoding="utf-8")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    s = p.add_subparsers(dest="cmd", required=True)
    e = s.add_parser("extract")
    e.add_argument("nights", nargs="+")
    e.add_argument("--out", default=str(DATA))
    e.add_argument("--every", type=int, default=6)
    e.add_argument("--most", type=int, default=0, help="pictures of a night at most")
    e.add_argument("--old", action="store_true", help="also nights in the clipped colours")
    e.add_argument("--jobs", type=int, default=8)
    t = s.add_parser("train")
    t.add_argument("--name", required=True)
    t.add_argument("--data", nargs="+", default=[str(DATA)])
    t.add_argument("--eyes", default="")
    t.add_argument("--body", default="")
    t.add_argument("--hud", default="")
    t.add_argument("--resume", default="")
    t.add_argument("--old", action="store_true", help="the pictures have the clipped colours: a first round, not for play")
    t.add_argument("--without", default="", help="file with the names of nights to leave out (whose pictures came loops later than their labels)")
    t.add_argument("--steps", type=int, default=9000)
    t.add_argument("--every", type=int, default=1500)
    t.add_argument("--batch", type=int, default=32)
    t.add_argument("--lr", type=float, default=1e-3)
    t.add_argument("--slow", type=float, default=0.3, help="the trunk's share of the learning rate")
    t.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    if a.cmd == "train":
        return train(a)
    from concurrent.futures import ProcessPoolExecutor

    from ucnrl.perception.data import find_nights

    with ProcessPoolExecutor(a.jobs) as ex:
        for f, d in [(ex.submit(extract, d, Path(a.out), a.every, a.most, a.old), d) for d in find_nights(a.nights, any_colours=True)]:
            try:
                print(f.result(), "VAL" if is_val(d.name) else "", flush=True)
            except Exception as err:  # one broken night must not lose the rest
                print(f"{d.name}: FAILED {err!r}", flush=True)


if __name__ == "__main__":
    main()
