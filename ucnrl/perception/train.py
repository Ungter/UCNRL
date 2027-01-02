"""Train the eyes or the ears on extracted nights.

    python -m ucnrl.perception.train eyes --name eyes_v1 --epochs 6
    python -m ucnrl.perception.train ears --name ears_v1 --epochs 40

Validation uses whole nights the network never saw. The report per cue is what matters, not the loss: how often a cue that is
there is reported (hit), and how often one that isn't is (false), at a threshold of one half.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path
from typing import Dict, List, Tuple

import numpy as np
import torch

from ucnrl.paths import ROOT
from ucnrl.perception.data import AUDIO_SLOTS, FRAME_H, FRAME_W, VISION_SLOTS, is_val
from ucnrl.perception.nets import EarNet, EyeNet, cue_loss

CKPT_DIR = ROOT / "checkpoints" / "perception"
SLOT_NAMES: Dict[int, str] = {
    12: "noise", 13: "usage", 17: "vent dark", 18: "vent warning", 24: "mask going on", 25: "mask on", 41: "screen down",
    42: "rising", 43: "screen up", 44: "lowering", 45: "cams", 46: "vents", 47: "ducts", 59: "Foxy figurine", 60: "Foxy parts",
    61: "Toy Bonnie", 62: "Toy Bonnie late", 63: "Toy Chica", 64: "Toy Chica late", 65: "Withered Bonnie", 66: "Golden Freddy",
    67: "BB", 68: "JJ", 69: "N. Fredbear", 70: "Nightmare", 71: "Ballora left", 72: "Ballora right", 73: "Afton", 74: "Springtrap",
    75: "Ennard", 76: "Molten Freddy", 77: "Mangle", 78: "W. Chica jam", 79: "Phantom Freddy", 80: "Phantom Mangle cam",
    81: "Phantom Mangle", 82: "Phantom BB cam", 83: "Phantom BB", 84: "Freddles", 85: "Jack-O-Chica", 86: "Nightmarionne",
    87: "N. BB standing", 88: "OMC", 89: "Helpy", 90: "Rockstar Freddy", 91: "Rockstar Bonnie", 94: "parrot", 95: "Music Man",
    96: "El Chip", 97: "Funtime Chica", 98: "crate", 99: "Scrap Baby", 100: "Scrap Baby up", 101: "mute call", 102: "phone call",
    103: "Chica's pots", 104: "music box out", 105: "XOR", 106: "RXQ dark", 107: "N. Chica jaws", 108: "Bonnet",
    109: "Minireenas", 110: "Lolbit", 111: "Freddy (CAM 01)", 112: "Rockstar Chica L", 113: "Rockstar Chica R",
    114: "plushie threat", 115: "Lefty", 116: "music box", 117: "Foxy (CAM 05)", 118: "showtime", 119: "Plushtrap",
    120: "Plushtrap gone", 121: "coins", 122: "guitar", 123: "Toy Freddy lost", 124: "Cando", 125: "CAM 07", 147: "pan",
    **{48 + i: f"CAM 0{i + 1}" for i in range(8)}, **{126 + i: f"Mr. Hugs {i + 1}" for i in range(3)},
    **{129 + i: f"TF door {i + 1}" for i in range(3)},
    **{132 + i: f"vent map: {n}" for i, n in enumerate(("Mangle", "W. Chica", "Springtrap", "Ennard", "Molten"))},
    **{137 + i: f"duct map: {n}" for i, n in enumerate(("Happy Frog", "Mr. Hippo", "Pigpatch", "Nedd Bear", "Orville"))},
    **{142 + i: f"duct side: {n}" for i, n in enumerate(("Happy Frog", "Mr. Hippo", "Pigpatch", "Nedd Bear", "Orville"))},
}


def split(root: Path) -> Tuple[List[Path], List[Path]]:
    nights = sorted(d for d in Path(root).iterdir() if (d / "audio.npz").exists())
    return [d for d in nights if not is_val(d.name)], [d for d in nights if is_val(d.name)]


def in_the_picture(y: np.ndarray) -> np.ndarray:
    """The Toys' and Withered Bonnie's slots also hold when they are only heard. The eyes learn them from the open desk; behind the
    mask they are left out (nan), because the eyeholes show them only at some pans."""
    at = {s: k for k, s in enumerate(VISION_SLOTS)}
    toys = [at[k] for k in range(61, 66)]
    y[np.ix_(y[:, at[41]] < 0.5, toys)] = 0.0  # the screen is up or moving
    y[np.ix_((y[:, at[24]] > 0.5) | (y[:, at[25]] > 0.5), toys)] = np.nan
    return y


class Pictures:
    """All JPEGs in memory (they are small), decoded on a few threads as they are needed."""

    def __init__(self, nights: List[Path]) -> None:
        self.blob, self.at, labels = [], [], []
        for n, d in enumerate(nights):
            z = np.load(d / "vision.npz")
            assert tuple(z["slots"]) == VISION_SLOTS, f"{d.name}: extracted for other cues, extract again"
            off = z["offsets"]
            self.blob.append((d / "frames.bin").read_bytes())
            self.at += [(n, int(a), int(b)) for a, b in zip(off, off[1:])]
            labels.append(in_the_picture(z["labels"].astype(np.float32)))
        self.labels = np.concatenate(labels) if labels else np.zeros((0, len(VISION_SLOTS)), np.float32)

    def __len__(self) -> int:
        return len(self.at)

    def picture(self, i: int) -> np.ndarray:
        import cv2

        n, a, b = self.at[i]
        return cv2.imdecode(np.frombuffer(self.blob[n], np.uint8, b - a, a), cv2.IMREAD_COLOR)

    def batches(self, order: np.ndarray, size: int, threads: int = 8, ahead: int = 6):
        from collections import deque
        from concurrent.futures import ThreadPoolExecutor

        def load(ids):
            return np.stack([self.picture(i) for i in ids]), self.labels[ids]

        with ThreadPoolExecutor(threads) as ex:
            queue, chunks = deque(), [order[a:a + size] for a in range(0, len(order), size)]
            for c in chunks[:ahead]:
                queue.append(ex.submit(load, c))
            for k in range(len(chunks)):
                x, y = queue.popleft().result()
                if k + ahead < len(chunks):
                    queue.append(ex.submit(load, chunks[k + ahead]))
                yield torch.from_numpy(x), torch.from_numpy(y)


# Sights the policy can't do without: missing one of them all night cost 8 points of 70 or more (GPU, 256 nights each, 2026-12-24)
VITAL = (59, 60, 61, 63, 87, 88, 89, 90, 96, 101, 105, 107, 108, 109, 110, 120)


def draw_weights(labels: np.ndarray, slots: Tuple[int, ...] = VISION_SLOTS) -> np.ndarray:
    """How often to draw each picture: at least as often as its rarest cue needs, so rare animatronics aren't drowned; the vital
    ones three times that."""
    on = labels > 0.3  # (nan compares false)
    rate = np.maximum(on.mean(0), 1e-6)
    want = np.where(np.isin(slots[: labels.shape[1]], VITAL), 0.06, 0.02)
    w = np.where(on, np.minimum(want / rate, 60.0), 0.0).max(1)
    return np.maximum(w, 1.0)


def pos_weights(labels: np.ndarray, cap: float = 8.0) -> np.ndarray:
    on = np.maximum((labels > 0.3).mean(0), 1e-4)
    return np.clip(np.sqrt(0.5 / on), 1.0, cap).astype(np.float32)


def report(prob: np.ndarray, y: np.ndarray, slots) -> List[dict]:
    out = []
    for k, s in enumerate(slots):
        on, off = y[:, k] > 0.5, y[:, k] < 0.05
        frac = ((y[:, k] > 0.02) & (y[:, k] < 0.98)).mean() > 0.02
        r = {"slot": int(s), "cue": SLOT_NAMES.get(int(s), str(s)), "n_on": int(on.sum())}
        if on.any():
            r["hit"] = round(float((prob[on, k] > 0.5).mean()), 3)
        r["false"] = round(float((prob[off, k] > 0.5).mean()), 4) if off.any() else None
        if frac:
            r["mean_error"] = round(float(np.abs(prob[:, k] - y[:, k]).mean()), 3)
        out.append(r)
    return out


def summary(rep: List[dict]) -> dict:
    seen = [r for r in rep if r["n_on"] >= 20]
    return {"cues_tested": len(seen), "mean_hit": round(float(np.mean([r["hit"] for r in seen])), 3) if seen else None,
            "mean_false": round(float(np.mean([r["false"] for r in rep if r["false"] is not None])), 4),
            "vital_hit": round(float(np.mean([r["hit"] for r in seen if r["slot"] in VITAL] or [0.0])), 3)}


def _save(path: Path, net, kind: str, slots, rep, extra: dict) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": kind, "net": net.state_dict(), "slots": list(slots), "report": rep, **extra}, path)


def train_eyes(a) -> None:
    import cv2

    cv2.setNumThreads(1)
    dev = torch.device("cuda")
    tr_n, va_n = split(Path(a.data))
    tr, va = Pictures(tr_n), Pictures(va_n)
    print(f"[EYES] {len(tr)} pictures from {len(tr_n)} nights, validation {len(va)} from {len(va_n)}", flush=True)
    net = EyeNet().to(dev, memory_format=torch.channels_last)
    if a.resume:
        net.load_state_dict(torch.load(a.resume, map_location=dev, weights_only=False)["net"])
    body = [p for n, p in net.named_parameters() if n.startswith("stem")]
    head = [p for n, p in net.named_parameters() if not n.startswith("stem")]
    opt = torch.optim.AdamW([{"params": body, "lr": a.lr * 0.3}, {"params": head, "lr": a.lr}], weight_decay=0.02)
    weights = draw_weights(tr.labels)
    if a.hard > 1:  # what the eyes we start from get wrong comes that many times as often
        wrong = misread(net, tr, a)
        weights = np.where(wrong, weights * a.hard, weights)
        print(f"[EYES] a vital sight misread on {wrong.mean():.1%} of the pictures", flush=True)
    p = weights / weights.sum()
    pw = torch.from_numpy(pos_weights(tr.labels)).to(dev)
    per_epoch = min(a.max_per_epoch, int(len(tr) * 1.5))
    total, step = a.epochs * (per_epoch // a.batch), 0
    rng = np.random.default_rng(a.seed)
    best = -1.0
    for ep in range(a.epochs):
        net.train()
        t0, run = time.time(), 0.0
        order = rng.choice(len(tr), per_epoch, p=p)
        order = order[: len(order) // a.batch * a.batch]
        for x, y in tr.batches(order, a.batch, a.threads):
            lr = min(1.0, step / 200) * 0.5 * (1 + np.cos(np.pi * step / max(1, total)))
            opt.param_groups[0]["lr"], opt.param_groups[1]["lr"] = a.lr * 0.3 * lr, a.lr * lr
            x, y = x.to(dev, non_blocking=True), y.to(dev, non_blocking=True)
            if a.augment:  # brightness and gain only: the layout must stay true to the pixel
                g = torch.rand(len(x), 1, 1, 1, device=dev) * 0.5 + 0.75
                x = (x.float() * g + (torch.rand(len(x), 1, 1, 1, device=dev) - 0.5) * 12).clamp(0, 255)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = net(x)
            loss = cue_loss(out.float(), y, pw)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5.0)
            opt.step()
            step += 1
            run += float(loss.detach())
        rep = eval_eyes(net, va, a) if len(va) else []
        s = summary(rep) if rep else {}
        print(f"[EYES] epoch {ep + 1}/{a.epochs} loss {run / max(1, len(order) // a.batch):.4f} {s} {time.time() - t0:.0f} s", flush=True)
        score = (s.get("mean_hit") or 0) + (s.get("vital_hit") or 0) - 3 * (s.get("mean_false") or 0)
        _save(CKPT_DIR / a.name / "latest.pt", net, "eyes", VISION_SLOTS, rep, {"epoch": ep + 1, "summary": s, "val": [d.name for d in va_n]})
        if score > best:
            best = score
            _save(CKPT_DIR / a.name / "best.pt", net, "eyes", VISION_SLOTS, rep, {"epoch": ep + 1, "summary": s, "val": [d.name for d in va_n]})
    (CKPT_DIR / a.name / "report.json").write_text(json.dumps(rep, indent=0), encoding="utf-8")
    print_report(rep)


@torch.no_grad()
def misread(net, data: Pictures, a) -> np.ndarray:
    """Per picture: is a vital sight missed, or seen where it isn't?"""
    net.eval()
    cols = [k for k, s in enumerate(VISION_SLOTS) if s in VITAL]
    out = []
    for x, y in data.batches(np.arange(len(data)), 256, a.threads):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            p = net(x.cuda(non_blocking=True)).float().sigmoid().cpu()[:, cols]
        y = y[:, cols]
        out.append((((p > 0.5) & (y < 0.05)) | ((p < 0.5) & (y > 0.5))).any(1).numpy())
    return np.concatenate(out)


@torch.no_grad()
def eval_eyes(net, data: Pictures, a) -> List[dict]:
    net.eval()
    order = np.arange(len(data))
    if len(order) > a.max_val:
        order = np.sort(np.random.default_rng(0).choice(order, a.max_val, replace=False))
    ps = []
    for x, _ in data.batches(order, a.batch, a.threads):
        with torch.autocast("cuda", dtype=torch.bfloat16):
            ps.append(net(x.cuda(non_blocking=True)).float().sigmoid().cpu().numpy())
    return report(np.concatenate(ps), data.labels[order], VISION_SLOTS)


def _night_sound(d: Path) -> Tuple[torch.Tensor, torch.Tensor]:
    z = np.load(d / "audio.npz")
    assert tuple(z["slots"]) == AUDIO_SLOTS, f"{d.name}: extracted for other cues, extract again"
    k = EarNet.STRIDE
    n = len(z["mel"]) // k * k
    return torch.from_numpy(z["mel"][:n].astype(np.float32)), torch.from_numpy(z["labels"][:n][k - 1::k].astype(np.float32))


def train_ears(a) -> None:
    dev = torch.device("cuda")
    tr_n, va_n = split(Path(a.data))
    tr, va = [_night_sound(d) for d in tr_n], [_night_sound(d) for d in va_n]
    mins = sum(len(m) for m, _ in tr) / 6000
    print(f"[EARS] {mins:.1f} min from {len(tr)} nights, validation {sum(len(m) for m, _ in va) / 6000:.1f} min from {len(va)}", flush=True)
    net = EarNet().to(dev)
    ch = EarNet.channels(torch.cat([m for m, _ in tr]))
    net.mu.copy_(ch.mean(0))
    net.sd.copy_(ch.std(0).clamp(min=0.1))
    y_all = torch.cat([y for _, y in tr]).numpy()
    pw = torch.from_numpy(pos_weights(y_all)).to(dev)
    opt = torch.optim.AdamW(net.parameters(), lr=a.lr, weight_decay=0.01)
    k, seq = EarNet.STRIDE, int(a.seq_s * 100) // EarNet.STRIDE * EarNet.STRIDE
    tr = [(m, y) for m, y in tr if len(m) >= 200]
    lens = np.array([len(m) for m, _ in tr], dtype=np.float64)
    rng, steps, best = np.random.default_rng(a.seed), max(50, int(lens.sum() / seq * 4 / a.batch)), -1.0
    rep: List[dict] = []
    for ep in range(a.epochs):
        net.train()
        run, t0 = 0.0, time.time()
        for g in opt.param_groups:
            g["lr"] = a.lr * 0.5 * (1 + np.cos(np.pi * ep / a.epochs))
        for _ in range(steps):
            xs, ys, ms = [], [], []
            for n in rng.choice(len(tr), a.batch, p=lens / lens.sum()):
                m, y = tr[n]
                s = int(rng.integers(0, max(1, (len(m) - seq) // k + 1))) * k
                x, t = m[s:s + seq], y[s // k:(s + seq) // k]
                pad = seq - len(x)
                xs.append(torch.nn.functional.pad(x, (0, 0, 0, 0, 0, pad), value=-13.8))
                ys.append(torch.nn.functional.pad(t, (0, 0, 0, pad // k)))
                mk = torch.zeros(seq // k)
                mk[: len(t)] = 1.0
                if s:
                    mk[:20] = 0.0  # started mid-night: one second to hear what is already playing
                ms.append(mk)
            x, y, m = torch.stack(xs).to(dev), torch.stack(ys).to(dev), torch.stack(ms).to(dev)
            x = x + torch.randn(len(x), 1, 1, 1, device=dev) * 0.5 + torch.randn_like(x) * 0.1  # volume, hiss
            out, _ = net(x)
            loss = (torch.nn.functional.binary_cross_entropy_with_logits(out, y, pos_weight=pw, reduction="none").mean(-1) * m).sum() / m.sum()
            opt.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            run += float(loss.detach())
        if va and ((ep + 1) % 5 == 0 or ep + 1 == a.epochs):
            net.eval()
            with torch.no_grad():
                ps = [net(m[None].to(dev))[0][0].sigmoid().cpu().numpy() for m, _ in va]
            rep = report(np.concatenate(ps), torch.cat([y for _, y in va]).numpy(), AUDIO_SLOTS)
            s = summary(rep)
            print(f"[EARS] epoch {ep + 1}/{a.epochs} loss {run / steps:.4f} {s} {time.time() - t0:.0f} s", flush=True)
            score = (s.get("mean_hit") or 0) - 3 * (s.get("mean_false") or 0)
            extra = {"epoch": ep + 1, "summary": s, "val": [d.name for d in va_n]}
            _save(CKPT_DIR / a.name / "latest.pt", net, "ears", AUDIO_SLOTS, rep, extra)
            if score > best:
                best = score
                _save(CKPT_DIR / a.name / "best.pt", net, "ears", AUDIO_SLOTS, rep, extra)
    (CKPT_DIR / a.name / "report.json").write_text(json.dumps(rep, indent=0), encoding="utf-8")
    print_report(rep)


def print_report(rep: List[dict]) -> None:
    print(f"{'cue':20s} {'examples':>8s} {'hit':>6s} {'false':>7s}  error")
    for r in rep:
        if r["n_on"] or (r["false"] or 0) > 0.001:
            print(f"{r['cue']:20s} {r['n_on']:8d} {r.get('hit', float('nan')):6.2f} {r['false'] if r['false'] is not None else float('nan'):7.4f}  {r.get('mean_error', '')}")


def main() -> None:
    p = argparse.ArgumentParser(description="Train the vision (eyes) or audio (ears) network")
    p.add_argument("what", choices=("eyes", "ears"))
    p.add_argument("--data", default=str(ROOT / "recordings" / "shards"))
    p.add_argument("--name", required=True)
    p.add_argument("--epochs", type=int, default=6)
    p.add_argument("--batch", type=int, default=0)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--seq-s", type=float, default=20.0)
    p.add_argument("--threads", type=int, default=8)
    p.add_argument("--max-per-epoch", type=int, default=60000)
    p.add_argument("--max-val", type=int, default=12000)
    p.add_argument("--no-augment", dest="augment", action="store_false")
    p.add_argument("--resume", default="")
    p.add_argument("--hard", type=float, default=1.0, help="eyes, with --resume: draw pictures with a misread vital sight this many times as often")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args()
    a.batch = a.batch or (32 if a.what == "eyes" else 16)
    torch.manual_seed(a.seed)
    assert FRAME_W == 640 and FRAME_H == 360
    (train_eyes if a.what == "eyes" else train_ears)(a)


if __name__ == "__main__":
    main()
