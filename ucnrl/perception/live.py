"""The trained eyes on the running game.

``Eyes`` watches the picture in a process of its own and keeps the latest reading of every cue in the policy's observation slots
59-146. No game memory is read here. What can only be heard comes from ``sounds.Ears``.
"""

from __future__ import annotations

import time
from typing import Callable, Optional, Tuple

import numpy as np
import torch

from ucnrl.bridge.ucn_state import on_screen
from ucnrl.perception.bonnet import Crossing, pink
from ucnrl.perception.closer import crop, load_closer
from ucnrl.perception.body import OUT as BODY_ANSWERS
from ucnrl.perception.body import answers, bars, load_body, view
from ucnrl.perception.button import load_button, place
from ucnrl.perception.coins import load_coins, patches
from ucnrl.perception.face import FaceFinder
from ucnrl.perception.data import FRAME_H, FRAME_W, VISION_SLOTS
from ucnrl.perception.hud import Hud, NightTime, crops, load_hud
from ucnrl.perception.nets import EyeNet
from ucnrl.perception.office import Office
from ucnrl.perception.pan import MARGIN, PanMeter
from ucnrl.perception.sign import bad_air, by_the_right_door, digits
from ucnrl.perception.outpost import COUNT, IN, MS, OUT, OWN, READY, Outpost, answer, on_duty, told_to_start_over
from ucnrl.sim.constants import FTC_BLIND_FRAMES, MASK_VIS_SCROLL, NBB_HIT_STAND, TOY_BONNIE_BODY, TOY_BONNIE_X, TOY_CHICA_BODY, TOY_CHICA_X, TOY_K
from ucnrl.sim.seeing import NBB

FIRST, LAST = 59, 146  # the cues; HUD digits and the player's own switches (0-58) and the pan (147) are known otherwise
# Cues that are more than on / off: steps per unit (0 = continuous). Everything else is a flag, read at one half.
STEPS = {60: 5, 84: 5, 95: 3, 114: 3, 117: 10, 118: 6, 121: 11, 71: 0, 72: 0, 79: 0, 85: 0, 86: 0, 107: 0, 111: 0, 115: 0, 116: 0,
         **{i: 0 for i in range(132, 142)}}



class Visitor:
    """Toy Bonnie, Toy Chica or Withered Bonnie (slots 61-65). The ears hear that one of them stares, the same sound for all three.
    Who it is follows from the clock: they come on a tick of 15, 14 and 13 seconds (#615, #616, #825). Where a Toy stands follows from the
    time since then (#621, #622), so he is reported when the pan shows him, as in the simulator, whatever the eyes make of that very
    picture. The eyes decide where the clock leaves a choice, and may add a second visitor."""

    WHO, EVERY = (61, 63, 65), (900, 840, 780)  # game loops
    LATE = (20, 50)  # loops from the arrival to the ears' answer: 25-37 on 43 recorded visits, 46 on one
    PAUSE = 90  # a stare that comes back within this many loops is the same visit
    SURE, STAY = 12, 240  # a stare at any other time is one if it lasts so long; then he came on the last tick of the last STAY loops

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.came = np.full(3, -1)  # when each of them came (-1 = he didn't)
        self.proof = np.zeros(3)
        self.heard, self.last, self.began = False, -999, 0  # a stare is heard now; the last loop with one; the first of this one

    def _place(self, who: int, t: int, pan: float) -> Tuple[float, float]:
        """(on screen, about to strike) for one of the Toys ``t`` loops after his arrival."""
        x = max(TOY_BONNIE_X[1], TOY_BONNIE_X[0] - TOY_BONNIE_X[2] * t) if who == 0 else min(TOY_CHICA_X[1], TOY_CHICA_X[0] + TOY_CHICA_X[2] * t)
        lo, hi = TOY_BONNIE_BODY if who == 0 else TOY_CHICA_BODY
        there = on_screen(x + lo, x + hi, TOY_K, pan)
        return float(there), float(there and t > 250)

    def update(self, stare: bool, seen: np.ndarray, loop: int, pan: float) -> np.ndarray:
        """``seen``: the eyes' probabilities [148], ``pan``: the game's scroll -> values of slots 61-65."""
        v = np.zeros(5, np.float32)
        if not stare:
            self.heard = False
            return v
        ago = np.array([loop % n for n in self.EVERY])
        if not self.heard:
            self.began = loop
            if loop - self.last > self.PAUSE:
                self.came, self.proof = np.full(3, -1), np.zeros(3)
            self.came = np.where((ago >= self.LATE[0]) & (ago <= self.LATE[1]), loop - ago, self.came)
        elif self.came.max() < 0 and loop - self.began >= self.SURE:
            late = np.where(ago >= self.LATE[0], ago, 9999)
            k = int(late.argmin())
            self.came[k] = loop - ago[k] if late[k] <= self.STAY else -1
        self.heard, self.last = True, loop
        p = seen[list(self.WHO)]
        self.proof = np.maximum(self.proof, p)
        who = int(np.where(self.came >= 0, self.proof + self.came / 1000.0, -1.0).argmax()) if self.came.max() >= 0 else -1  # rather the last one
        for k in range(3):
            if k == who or p[k] > 0.5:
                if k == 2:
                    v[4] = 1.0
                elif k == who:
                    v[2 * k:2 * k + 2] = self._place(k, loop - int(self.came[k]), pan)
                else:
                    v[2 * k] = 1.0
        return v


class Settled:
    """Something in the office that changes only while the screen is up: every picture of one visit to the desk is evidence about the same
    thing. Nightmare BB: 2 false alarms in 47 visits instead of 14, and 33 instead of 31 of 35 noticed (validation nights, 2026-12-24)."""

    def __init__(self, weight: float, on: float, off: float, prior: float) -> None:
        self.weight, self.above, self.below, self.prior = weight, on, off, prior
        self.reset()

    def reset(self, odds: Optional[float] = None) -> None:
        self.odds, self.on = self.prior if odds is None else odds, False

    def update(self, p: float, dark: bool) -> bool:
        p = min(0.99, max(0.01, p))
        weight = self.weight / 4 if dark and p < 0.5 else self.weight  # not seeing him in the dark says little
        self.odds = min(8.0, max(-8.0, self.odds + min(2.0, max(-2.0, weight * float(np.log(p / (1.0 - p)))))))
        self.on = self.odds > (self.below if self.on else self.above)
        return self.on


class Plushtrap:
    """Slots 119 and 120. He comes 14 s after XOR (#1265), whom the ears hear, and leaves after 101 loops on CAM 06 (#1262), which the
    player counts himself. The eyes missed the empty stage on a third of the nights and once saw it 16 loops too early, which cost a live
    night; now they only confirm."""

    HEARD, ARRIVES, WATCH, SURE = 28, 840, 101, 15  # loops until XOR is heard; until he is there; until he leaves, and on top to be safe

    def __init__(self) -> None:
        self.reset()

    def reset(self) -> None:
        self.arrives: Optional[int] = None
        self.watched, self.last, self.gone, self.called = 0, 0, False, False

    def update(self, here: float, gone: float, xor: bool, loop: int, cam6: bool) -> Tuple[bool, bool]:
        """``here``, ``gone``: the eyes' probabilities; ``cam6``: CAM 06 is on the screen."""
        passed, self.last = max(0, min(30, loop - self.last)), loop
        if xor and not self.called:  # whatever the eyes took for him before
            self.arrives, self.watched, self.gone, self.called = loop - self.HEARD + self.ARRIVES, 0, False, True
        elif self.arrives is None and cam6 and here > 0.9:  # Dee Dee brings him without a warning (#1195)
            self.arrives = loop
        there = self.arrives is not None and loop >= self.arrives
        if there and cam6:
            self.watched += passed
            self.gone |= self.watched > self.WATCH + self.SURE or (gone > 0.5 and self.watched >= self.WATCH)
        return there and cam6 and not self.gone, cam6 and self.gone


class Reading:
    """What the networks' numbers mean, given what the player knows himself: the time, the pan, his screen, his mask and his light."""

    COVERS, DARK = (83, 96, 97), 106  # Phantom BB's scare, El Chip's ad, Funtime Chica's flash; RXQ's darkness
    # What the picture must show the desk, or that camera, for: right after a click it still shows the view before (4-7 loops, live)
    OFFICE = (59, 60, 66, 67, 68, 74, 79, 86, 87, 89, 90, 91, 94, 98, 99, 100, 108)
    CAMERA = (80, 82, 85, *range(111, 119), *range(121, 147))
    HOLES = next((a, b) for s, a, b in MASK_VIS_SCROLL if s == 87)  # pans at which the eyeholes show Nightmare BB
    EARLY = 15  # loops behind the landing of the screen

    def __init__(self) -> None:
        self.visitor, self.plushtrap = Visitor(), Plushtrap()
        self.view = False  # the picture shows the camera the player is on
        self.nbb, self.figurine = Settled(0.6, 1.0, -1.0, 0.0), Settled(0.3, 1.0, -4.0, -2.0)
        self.landed: Optional[int] = None  # loop in which the desk came back

    def reset(self) -> None:
        for x in (self.visitor, self.plushtrap, self.nbb, self.figurine):
            x.reset()
        self.landed = None

    def update(self, p: np.ndarray, stare: Optional[bool], xor: bool, loop: int, pan: float, desk: bool, mask: bool, light: bool,
               cam: int, static: bool) -> np.ndarray:
        """``p``: the eyes' probabilities [148]; ``stare``, ``xor``: what the ears hear (stare None: no ears); ``desk``: the screen is
        down; ``mask``: any of it is in front of the eyes; ``cam``: the camera on the screen (1-8, 0: none, -1: another
        system); ``static``: static still covers it -> values as the simulator writes them."""
        v = tidy(p)
        if stare is not None:
            v[61:66] = self.visitor.update(stare, p, loop, pan)
        there = self.plushtrap.update(float(p[119]), float(p[120]), xor, loop, cam == 6)
        v[119:121] = (0.0, 0.0) if static else there
        if not (desk and p[41] > 0.5):
            v[list(self.OFFICE)] = 0.0
        self.view = cam != 0 and p[43] > 0.5 and (cam < 0 or int(p[48:56].argmax()) == cam - 1)
        if not self.view:
            v[list(self.CAMERA)] = 0.0
        # Funtime Chica covers the desk only while her flash fades; then she stands there for up to 500 loops. Taken for her flash, she hid a Nightmare BB who stood in plain
        # sight (0.8 to 1.0 in both looks): two raises under him, 38.6 and 39.5 s at 20 (session 102)
        covers = [k for k in self.COVERS if k != 97 or 1 <= loop % 2100 <= FTC_BLIND_FRAMES + 6]
        clear, dark = desk and p[41] > 0.5 and not (p[covers] > 0.5).any(), bool(p[self.DARK] > 0.5)
        if not desk:
            self.nbb.reset()
            self.figurine.reset()
            self.landed = None
        elif light and pan >= NBB_HIT_STAND and self.nbb.on:
            self.nbb.reset(-8.0)  # the light laid him down
        # He only gets up with a raise, so he is there from the landing on. Who first shows up through the mask more than 15 loops behind it was not there 10 times of 13 (49 nights up to AI 40),
        # and light on the slumped one ended two of them (227.1 s, session 106; 59.1 s, session 115). The mask has to come off before the next raise anyway, and then he is seen for sure
        if desk and self.landed is None:
            self.landed = loop
        late = desk and mask and not self.nbb.on and loop - self.landed > self.EARLY
        v[87] = clear and not late and (not mask or self.HOLES[0] <= pan <= self.HOLES[1]) and self.nbb.update(float(p[87]), dark)
        v[59] = clear and not mask and self.figurine.update(float(p[59]), dark)
        return v


def tidy(v: np.ndarray) -> np.ndarray:
    """Network outputs -> values as the simulator writes them."""
    out = (v > 0.5).astype(np.float32)
    for i, n in STEPS.items():
        out[i] = round(float(v[i]) * n) / n if n else (float(v[i]) if v[i] > 0.04 else 0.0)
    return out


# Mangle, Phantom Mangle, XOR and Bonnet can be seen too, but the ears are far better at them, and the simulator has only their errors (Bonnet counts when he is seen and nobody heard him: bonnet.py). A
# false XOR started the watch for Plushtrap 14 s later, and when he really came he was taken for gone: 3 of 12 live nights (2026-12-25)
BY_EAR = (77, 81, 105, 108)
OWN_ANSWERS = [k for k in BODY_ANSWERS if k != "covered"]
# Read from the newest picture alone: which view it shows, and coins, for which a frame earlier is worth more than a false one costs
FRESH = [VISION_SLOTS.index(k) for k in (*range(41, 56), 121)]


def blend(pictures: np.ndarray) -> np.ndarray:
    """Probabilities [pictures, VISION_SLOTS] of the last (up to three) pictures -> one: a glimpse in one picture of three isn't enough."""
    out = pictures.mean(0)
    out[FRESH] = pictures[-1, FRESH]
    return out


class Eyes(Outpost):
    def __init__(self, eyes: str, closer: str, hud: str = "", coins: str = "", capture: str = "auto", body: str = "", button: str = "") -> None:
        super().__init__(watch, eyes, closer, hud, coins, capture, body, button)
        self.reading, self.crossing = Reading(), Crossing()

    def look_at(self, rect: Tuple[int, int, int, int]) -> None:
        """Where the game's picture is on the desktop."""
        self.board[IN][:4] = rect

    def reset(self) -> None:
        """A new night: forget the old one, and see nothing until the next picture."""
        self.ask()
        self.reading.reset()
        self.crossing.reset()

    @property
    def numbers(self) -> Tuple[float, float, float, float]:
        """Power, coins, temperature and clock as read from the screen; before the first picture of a night what every night begins with."""
        v = self.out[149:153]
        return tuple(float(x) for x in v) if v[2] > 0 else Hud.START

    @property
    def temperature(self) -> Optional[float]:
        """The reading of the newest picture, None if it doesn't show one clearly."""
        v = self.out[148:153]
        return float(v[3]) if v[0] else None

    @property
    def night(self) -> Tuple[float, int, float]:
        """perf_counter time at which the night began, how many marks say so, and when the clock was last seen (hud.NightTime)."""
        v = self.board[OWN]
        return float(v[0]), int(v[1]), float(v[2])

    @property
    def own(self) -> Tuple[float, dict, bool]:
        """(time of the picture, the player's own state in it: name -> (answer, how sure), nothing covers it) (body.py)."""
        v = self.board[OWN].copy()
        return float(v[3]), {k: (float(v[4 + 2 * i]), float(v[5 + 2 * i])) for i, k in enumerate(OWN_ANSWERS)}, bool(v[18])

    @property
    def button(self) -> Optional[Tuple[float, float]]:
        """Where the MUTE CALL button is, in game px on the screen; None if it isn't seen."""
        v = self.board[OWN][19:22]
        return (float(v[0]) * 1.5, float(v[1]) * 1.5) if v[2] > 0.4 else None

    @property
    def fresh_coins(self) -> bool:
        """The newest picture shows the coins."""
        return bool(self.board[OWN][22])

    @property
    def office(self) -> int:
        """Which office it is: 0 the usual one, 1-3 (office.py)."""
        return int(self.board[OWN][24])

    @property
    def pan(self) -> Tuple[float, float, float]:
        """(time of the picture, the office's pan in it, how sure) (pan.py)."""
        v = self.board[OWN][25:28].copy()
        return float(v[2]), float(v[0]), float(v[1])

    @property
    def sign(self) -> int:
        """The wet floor sign in the picture of ``pan``: 1 by the right door, -1 not there, 0 unknown (sign.py)."""
        return int(self.board[OWN][28])

    @property
    def digits(self) -> float:
        """How bright the power digits are in the picture of ``own``, 0 to 255 (sign.py)."""
        return float(self.board[OWN][31])

    @property
    def face(self) -> int:
        """At which of his places (1-4) the picture of ``pan`` shows Nightmarionne, 0 if it can't be said (face.py)."""
        return int(self.board[OWN][30])

    def look_for_button(self, on: bool) -> None:
        self.board[IN][6] = on

    @property
    def coins(self) -> np.ndarray:
        """[11] is there a coin on each of its spots; zeros while the picture doesn't show the camera the player is on yet."""
        return self.out[153:164] if self.reading.view else np.zeros(11, np.float32)

    def cues(self, heard: np.ndarray, slots: Tuple[int, ...], black: bool = False, **own) -> np.ndarray:
        """[148] with slots 59-146 filled in; a cue in ``slots`` counts when it is seen or ``heard`` (``sounds.Ears``, or game memory).
        ``own``: see ``Reading.update``. ``black``: without air the picture shows nothing. The eyes saw Phantom Freddy there on 39 % of the loops without him, Springtrap on 23 (sessions 111 to
        115): then only what is heard counts, and the ad."""
        self.board[IN][4:6] = own["pan"], own["desk"]  # where the closer look has to go, and whether it is needed
        seen = self.out[:148]
        if self.office and own["desk"]:  # the eyes don't take a rare office for the desk, and then nothing that they see there counted (killed at 6 s, 2026-12-28)
            seen = seen.copy()
            seen[41] = 1.0
        if black:
            seen = seen.copy()
            seen[[k for k in range(FIRST, LAST + 1) if k != 96]] = 0.0
        v = self.reading.update(seen, xor=bool(heard[105] > 0.5), **own)
        freddles = float(v[84])  # those in the picture; the ears hear all of them, and the network learned with the eyes' number
        v[list(slots)] = np.maximum(v[list(slots)], heard[list(slots)])
        v[list(BY_EAR)] = heard[list(BY_EAR)]
        shown = own["desk"] and seen[41] > 0.5
        rosy = float(self.board[OWN][29]) if shown and not own["mask"] and self.board[OWN][18] else 0.0
        if self.crossing.update(own["loop"], float(seen[108]) if shown else 0.0, rosy, bool(heard[108] > 0.5)):
            v[108] = 1.0
        v[84] = freddles if not black else float(heard[84])
        v[90] = float(v[90] > 0.4)  # Rockstar Freddy: seen, or heard and not gone yet
        v[:FIRST] = 0.0
        v[LAST + 1:] = 0.0
        return v


def load_eyes(path: str, dev: torch.device):
    """The network as one compiled call: uint8 pictures [n, FRAME_H, FRAME_W, 3] -> logits."""
    e = torch.load(path, map_location=dev, weights_only=False)
    assert tuple(e["slots"]) == VISION_SLOTS, "these eyes were trained for other cues"
    net = EyeNet(pretrained=False).to(dev, memory_format=torch.channels_last).eval()
    net.load_state_dict(e["net"])
    if dev.type == "cuda":
        net = net.half()
    blank = torch.zeros((1, FRAME_H, FRAME_W, 3), dtype=torch.uint8, device=dev)
    with torch.inference_mode():
        net = torch.jit.freeze(torch.jit.trace(net, blank))
        for _ in range(4):  # the first calls compile it, which takes over a second
            net(blank)
    return net


def experts(dev, path: str, closer: str, hud: str, coins: str, body: str, button: str) -> Callable:
    """The six networks from before fused.py -> what they say about a picture: (cues, numbers, coins, own state, map of the button); what wasn't asked for is None."""
    import cv2

    net, near, nbb = load_eyes(path, dev), load_closer(closer, dev), VISION_SLOTS.index(NBB)
    digits, spots = load_hud(hud, dev) if hud else None, load_coins(coins, dev) if coins else None
    own, knob = load_body(body, dev) if body else None, load_button(button, dev) if button else None

    def look(img: np.ndarray, pan: float, desk: bool, fresh: bool, call: bool) -> tuple:
        x = torch.from_numpy(cv2.resize(img, (FRAME_W, FRAME_H), interpolation=cv2.INTER_AREA)).to(dev)
        p, found = net(x.unsqueeze(0))[0].float(), None
        if desk:  # on the cameras the game needs the graphics card: with this look too it fell 3 more frames behind
            p[nbb] = near(torch.from_numpy(crop(img, pan)).to(dev).unsqueeze(0))[0].float()
        elif spots is not None:
            found = spots(torch.from_numpy(patches(img, pan)).to(dev)).float().sigmoid().cpu().numpy()
        read = digits(torch.from_numpy(crops(img)).to(dev).unsqueeze(0))[0].float().cpu().numpy() if digits is not None else None
        got = own(torch.from_numpy(bars(img)).to(dev).unsqueeze(0), torch.from_numpy(view(img)).to(dev).unsqueeze(0))[0].float().cpu().numpy() if own is not None and fresh else None
        return p.sigmoid().cpu().numpy(), read, found, got, knob(x.unsqueeze(0))[0].float().cpu().numpy() if knob is not None and fresh and call else None

    return look


def at_once(dev, path: str) -> Callable:
    """The same from the one network of fused.py."""
    from ucnrl.perception import fused

    net, nbb = fused.load_fused(path, dev), VISION_SLOTS.index(NBB)

    def look(img: np.ndarray, pan: float, desk: bool, fresh: bool, call: bool) -> tuple:
        z, where = net(torch.from_numpy(img).to(dev).unsqueeze(0), torch.tensor([pan], dtype=torch.float32, device=dev))
        z = z[0].float().cpu().numpy()
        p = 1.0 / (1.0 + np.exp(-np.clip(z[fused.CUES], -30, 30)))
        if desk:
            p[nbb] = 1.0 / (1.0 + np.exp(-np.clip(z[fused.STANDS][0], -30, 30)))
        found = None if desk else 1.0 / (1.0 + np.exp(-np.clip(z[fused.COINS], -30, 30)))
        return p, z[fused.HUD], found, z[fused.BODY] if fresh else None, where[0].float().cpu().numpy() if fresh and call else None

    return look


def watch(board: np.ndarray, path: str, closer: str, hud: str, coins: str, capture: str, body: str = "", button: str = "") -> None:
    """The eyes' process. IN: the picture's rectangle, the pan. OUT: probabilities of the last three pictures (``blend``), and the numbers. ``path``: the eyes, or the one network
    that does everything (fused.py; it wants the game's own colours, the others the clipped ones they were trained on)."""
    import cv2

    from ucnrl.bridge.capture import create_capturer
    from ucnrl.perception.fused import is_fused

    cv2.setNumThreads(1)  # the cores belong to the game and the player
    torch.set_num_threads(1)
    dev, one = torch.device("cuda" if torch.cuda.is_available() else "cpu"), is_fused(path)
    look = at_once(dev, path) if one else experts(dev, path, closer, hud, coins, body, button)
    cap, idx = create_capturer(capture, true_colors=one), list(VISION_SLOTS)
    numbers, night = Hud(), NightTime()
    office, meter, faces, turn = Office(), PanMeter(), FaceFinder(), 0
    # (not Funtime Chica: she stands there for up to 500 loops behind her flash, and in that time nothing in the picture put the player right. Own.flash knows the flash by the clock.
    # Two presses that the game missed, and Music Man came for 280 loops of a side vent that nobody knew was shut: 184.8 s at 60, session 103)
    covers = [idx.index(k) for k in Reading.COVERS if k != 97]
    minireenas = idx.index(109)
    last, have = [], -1.0
    board[READY] = 1
    with torch.inference_mode():
        while on_duty(board):
            if told_to_start_over(board, have):
                have, last = answer(board), []
                numbers.reset()
                office.reset()
            t0 = time.perf_counter()
            try:
                img = cap.grab_1280x720(tuple(int(v) for v in board[IN][:4]))
            except Exception:  # the window is gone or moving
                time.sleep(0.05)
                continue
            p, read, found, got, where = look(img, board[IN][4], bool(board[IN][5]), bool(cap.fresh), bool(board[IN][6]))
            if found is not None:
                board[OUT][153:164] = found
            last = (last + [p])[-3:]
            if read is not None:
                numbers.update(read)
                if (body or one) and cap.fresh:  # (only then the time of the picture is known)
                    night.update(read, cap.present_t)
                    board[OWN][:3] = night.begin, len(night.marks), night.seen
            if got is not None:
                got = answers(got)
                got["warn"] = (float(bad_air(img)), 1.0)  # (the networks took a dark picture or the Minireenas for it: 3 of 3 corrections by them were wrong, session 115)
                board[OWN][4:18] = [v for k in OWN_ANSWERS for v in got[k]]
                hid, sure = got["covered"]
                board[OWN][18] = not (last[-1][covers] > 0.3).any() and hid < 0.5 and sure > 0.8
                board[OWN][19:22] = place(where) if where is not None else (0.0, 0.0, 0.0)
                board[OWN][24] = office.update(img, (cap.present_t - night.begin) * 60.0)
                board[OWN][31] = digits(img)
                board[OWN][29] = pink(img, (cap.present_t - night.begin) * 60.0, board[IN][4]) if board[IN][5] else 0.0
                turn += 1
                dancers = bool(last[-1][minireenas] > 0.5)
                if turn % (4 if dancers else 2) == 0 and board[IN][5]:  # (4 ms, 10 beside the Minireenas: not in every picture)
                    board[OWN][25:27] = meter(img, office.now, dancers)
                    at = board[OWN][25] if board[OWN][26] > MARGIN else board[IN][4]
                    board[OWN][30] = faces(meter.seen, at, meter.beside if dancers else None)[0] if office.now == 0 else 0
                    board[OWN][28] = by_the_right_door(img, board[IN][4])
                    board[OWN][27] = cap.present_t
                board[OWN][3] = cap.present_t  # last: it says that the rest is there
            if not told_to_start_over(board, have):
                seen = np.zeros(148)
                seen[idx] = blend(np.stack(last))
                board[OUT][:148] = seen
                board[OUT][148:153] = (numbers.fresh[2], *numbers.now)
                board[OWN][22] = numbers.fresh[1]
            board[COUNT] += 1
            board[MS] = (time.perf_counter() - t0) * 1000.0
            time.sleep(max(0.0005, 1 / 61 - (time.perf_counter() - t0)))  # the game draws no more than 60
