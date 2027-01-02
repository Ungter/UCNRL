"""What the player knows of himself: his doors, fan, tool, mask, light, monitor, camera, view and air, followed from the keys and the pointer he moved
himself, one game loop at a time, by the rules of the event sheet (docs/UNLOCKED_GAME.md; #N = event). No game memory is read here.

``Body`` is that model. It takes the inputs with the loop that reads them and can be corrected by what the picture shows (``look``). ``snapshot`` hands
out what the rest of the bridge expects from a reading of the game's memory, filled with nothing but this.
"""

from __future__ import annotations

import collections
import math
import threading
import time
from typing import Callable, Deque, Dict, List, Optional, Tuple

import numpy as np

from ucnrl.bridge.coords import GAME_TO_BASE, on_nightmarionne
from ucnrl.bridge.phone import PhoneButton, snap
from ucnrl.bridge.ucn_memory import SPRITE_VISIBLE, ActiveObj, UCNSnapshot
from ucnrl.sim.constants import (
    FTC_BLIND_FRAMES,
    MACT_BUY_DEATH_COIN,
    MACT_CAM_2,
    MACT_CAM_5,
    MACT_CAM_6,
    MACT_CAM_7,
    MACT_RESET_VENT,
    MACT_USE_DEATH_COIN,
    MON_FLIP_FRAMES,
    NBB_HIT_STAND,
    OMC_FISH,
    SCROLL_MAX,
    omc_fish_x,
)

FPS = 60.0
DOORS = {"A": ("left door status", 22, 24), "D": ("right door status", 22, 24), "W": ("upper door staus", 14, 14), "F": ("side door status", 12, 12)}
TOOL_KEYS = {"1": 1, "2": 2, "3": 3, "4": 4, "5": 5}
TOOL_NOISE = {1: 2, 3: 1, 4: 1}
OPEN, CLOSING, CLOSED, OPENING = range(4)
DOWN, RISING, UP, FALLING = range(4)
# Buttons in game px (1920x1080): centre and half size
CAMS = {1: (1132, 904), 2: (1378, 904), 3: (1068, 825), 4: (1488, 765), 5: (1119, 669), 6: (1419, 590), 7: (1278, 504), 8: (988, 495)}
TABS = {1: (1466, 158), 2: (1466, 264), 3: (1466, 370)}
RESET, DEATH_COIN, MASK_BAR = (1560, 885, 1884, 945), (81, 177), (353, 986, 971, 1090)
LURES, DUCT_ENDS = ((390, 470), (933, 470)), {1: (330, 845), 2: (1015, 845)}  # crossings of the ducts where the lure is put (#468); "open left", "open rght"
SIGN = ((538, 913), (1912, 883))  # the wet floor sign by the left door, by the right one
COIN_CAMS = (3, 4, 5, 6, 8)
MONITOR_BAR = (957, 988, 1575, 1092)  # ("flip trigger"; its place is the frame's, its size the mask bar's) the pointer on it works like S (#92, #96)
BONNET = (243, 5200.0, 2810.0, 10.0, 58.0, 778.0)  # he comes 243 loops behind a multiple of 300, one earlier for every 5,200 of the night; his x then, px a loop, his nose (229 recorded visits)
HELPY = {0: (1017, 449), 1: (1022, 490), 2: (1030, 322), 3: (636, 338)}  # where he sits, in the usual office and in the three rare ones (#1177-#1179)
VIEW_LEFT, VIEW_RIGHT = ((831, 10), (454, 15), (234, 15)), ((1085, 10), (1485, 15), (1695, 15))  # beyond each column the view turns faster (#5-#10)
MASK_LOOPS = 9
FADED_IN = 52  # the view turns from the loop behind this one on (#24-#25): 61 of 64 nights (with 53 it was 40 px off from the start)
# Without air the picture goes black (of 500, 1 every 6 loops), and the network goes on saying where the view is: below 20 it moved a right one by 20 to 90 px 11 times of 13, and the pointer came
# to rest on Nightmarionne (258.5 s at 77, session 116; 269.9 s at 60, session 115). Below 12 nothing that is seen counts, as in training (sim/seeing.py)
DIM_AIR, BLACK_AIR = 20.0, 12.0
# When the game reads its inputs for loop L, against L / 60 s after the night began: 0.15 to 0.35 loops earlier (13 recorded nights)
READS = 0.30
RISES = 13  # loops from the one that reads an S to the first one with the screen up
POINTS = 0.20  # ... and where the pointer is (Nightmarionne's 38,000 recorded hits)
PAN_MARGIN = 0.04  # perception/pan.py: from here on nine measurements of ten are right to 6 px
PAN_LOOSE = 0.02  # ... and from here on enough of them for a second's worth to be weighed against each other
PAN_LAGS = np.array([0.0, 0.5, 1.0, 1.5, 2.0])  # by how many loops a picture may show an older view than its time says
PAN_OFF = 8.0  # the reckoned view is so far off now and then: light on Nightmare BB at 254 (250 in the game) missed him, and he ended the night (session 101)
AGAIN = 60  # loops until something that was clicked is clicked again
SCARED = 140  # loops for which Phantom BB hides the office. The eyes often miss him, and what the network makes of his picture is nonsense


def cam_pan(loop: int) -> float:
    """How far a camera's picture is panned: it swings to and fro by itself, 750 loops a round (#4 and the path of "cam follow")."""
    p = (loop - 5) % 750
    return max(0.0, min(467.0, 1.248 * p if p < 375 else 1.248 * (750 - p)))


def bonnet_x(loop: int) -> float:
    """Where Bonnet is while he crosses the office, in the office's px: within 30 px on 9 of 10 recorded loops, and his nose is 160 wide."""
    return BONNET[2] - BONNET[3] * ((loop - BONNET[0] + round(loop / BONNET[1])) % 300)


class Whereabouts:
    """Where Nightmarionne stands. He shows only because the pointer lies on him, 1 + AI / 5 of 255 more in every loop, and fades by 1 in every other, so
    for each of his places it is known how much of him there would be to see: that is followed for all four, and what the eyes see of him (late, often not
    at all, sometimes where there is nothing) says which of them it is. Whoever would have killed by now isn't there. While nothing shows he takes another
    of six places every 60 loops, two of them out of the way. Right on 97 % of the loops for which it names a place while he shows (68 recorded nights)."""

    # What the eyes (fused_v1) say when so much of him shows (SHOW): the median, and how often nothing (NOTHING), on an open desk and through a mask or a scare: 300,000 looks of
    # sessions 111 to 113, each session the same within 0.05. They are wrong for some loops at a time, so a single one counts for little (TRUST). A new network for the eyes needs new
    # numbers: with those of eyes_v5, which said 0.37 for a quarter of him where this one says 0.67, a third of him passed for nearly all, the odds went to the place with the fuller count,
    # and the pointer to and fro between two of his places (12.8 s, session 112). The likeliest place is the right one on 58 instead of 50 % of the loops in which he shows, a wrong one
    # named on 5 instead of 10; levels 5 to 77: 50 instead of 43 (table from the other sessions each time)
    EVERY, LATE, TRUST, STRAY, NOTHING = 60.0, 5, 0.03, 1.0, 0.12
    SHOW = (0.0, 0.025, 0.075, 0.125, 0.175, 0.25, 0.35, 0.45, 0.55, 0.7, 1.0)
    SEEN = (0.17, 0.22, 0.31, 0.43, 0.52, 0.67, 0.78, 0.84, 0.86, 0.88, 0.9)
    BLANK = ((0.99, 0.69, 0.27, 0.12, 0.11, 0.05, 0.04, 0.04, 0.02, 0.01, 0.01), (0.98, 0.74, 0.4, 0.28, 0.22, 0.15, 0.15, 0.15, 0.15, 0.15, 0.15))
    SLACK = 45.0  # the hits are counted this exactly over a chain of raises: only whoever shows by so much more than all of him isn't there
    LOOKS = 10  # steps in a row with nothing of him: only then he shows by less than the eyes make out (they miss him for a moment now and then)
    DOUBT = 0.02  # no place is ever ruled out by the eyes alone: a call was taken for him at place 4 for a second, and he killed from place 2 (2026-12-27)

    def __init__(self) -> None:
        self.odds = [1 / 3] + [1 / 6] * 4  # out of the way, places 1-4
        self.shows = [0.0] * 5
        self.least, self.most = [0.0] * 5, [0.0] * 5  # the same if he has stood there all the time, counted narrowly and widely
        self.blank = 0
        self.past: Deque[List[float]] = collections.deque([[0.0] * 5], maxlen=self.LATE + 1)

    def step(self, on: List[bool], add: int, touched: Optional[List[bool]] = None) -> None:
        """A loop with the pointer on these of the places 1-4; ``touched``: those it may have been on, wherever exactly the game looked."""
        touched = touched or on
        w, t = self.odds, self.shows
        for z in range(1, 5):
            t[z] = t[z] + add if on[z - 1] else max(0.0, t[z] - 1.0)
            if t[z] >= 255.0 + self.SLACK:
                w[z], t[z] = 0.0, 0.0
            for v, hit in ((self.least, on), (self.most, touched)):
                v[z] = min(255.0 + self.SLACK, v[z] + add) if hit[z - 1] else max(0.0, v[z] - 1.0)
            if self.least[z] >= 255.0 + self.SLACK:  # he hasn't; but he may have come meanwhile
                self.least[z] = self.most[z] = 130.0
        moved = 0.0
        for z in range(5):
            if t[z] <= 0.0:
                moved += w[z] / self.EVERY
                w[z] -= w[z] / self.EVERY
        for z in range(5):
            new = moved / (3.0 if z == 0 else 6.0)
            if t[z] > 0.0:
                t[z] *= w[z] / max(1e-9, w[z] + new)
            w[z] += new
        total = sum(w)
        self.odds = [v / total for v in w]
        self.past.append(list(t))

    def see(self, alpha: float, covered: bool = False) -> None:
        """So much of him (0-1) in the eyes; ``covered``: through a mask or a scare, which says half as much."""
        self.blank = self.blank + 1 if alpha < self.NOTHING and not covered else 0
        if self.blank >= self.LOOKS:
            self.least, self.most = [min(m, 90.0) for m in self.least], [min(m, 90.0) for m in self.most]
        for z, then in enumerate(self.past[0]):
            q = then / 255.0
            blank, wide = float(np.interp(q, self.SHOW, self.BLANK[covered])), 0.055 + 0.14 * min(q, 0.5)
            like = blank / 0.05 if alpha < self.NOTHING else self.STRAY + (1.0 - blank) * math.exp(-0.5 * ((alpha - float(np.interp(q, self.SHOW, self.SEEN))) / wide) ** 2) / (2.507 * wide)
            self.odds[z] = max(1e-6, self.odds[z] * like ** (self.TRUST * (0.5 if covered else 1.0)))
        total = sum(self.odds)
        self.odds = [max(self.DOUBT, v / total) for v in self.odds]
        total = sum(self.odds)
        self.odds = [v / total for v in self.odds]

    def shown(self, place: int) -> None:
        """The picture shows him at this place (perception/face.py). It was right 1,854 times of 1,854 and named a place once in 2,002 pictures without him (sessions 111 to 113, learnt from
        others), on two thirds of the pictures of an open desk; what the pointer has touched only says how much of him there would be."""
        self.odds = [v if z == place else max(self.DOUBT, v / 8.0) for z, v in enumerate(self.odds)]
        total = sum(self.odds)
        self.odds = [v / total for v in self.odds]

    @property
    def place(self) -> int:
        """1-4 if he most likely stands there and shows a little, else 0."""
        z = max(range(1, 5), key=lambda k: self.odds[k])
        return z if self.odds[z] > 0.5 and self.shows[z] >= 12.0 else 0

    @property
    def risk(self) -> Dict[int, float]:
        """What a pointer on each place is afraid of: how likely he is there, and much more if a little longer there would be death."""
        return {z: self.odds[z] * (0.1 + max(self.shows[z], (self.least[z] + self.most[z]) / 2) / 255.0) ** 3 for z in range(1, 5)}


# Where the pointer goes for an action, in game px (Helpy's x is the office's)
AIMS: Dict[int, Tuple[float, float]] = {MACT_CAM_2: CAMS[2], MACT_CAM_5: CAMS[5], MACT_CAM_6: CAMS[6], MACT_CAM_7: CAMS[7], MACT_USE_DEATH_COIN: DEATH_COIN}


class Hook:
    """Old Man Consequences' clock from AI 30 to 49, where he comes on every tick and the time to catch him gets so short (from 50 loops to 4) that the eyes often can't say how a
    visit ended. So every state he can be in has its odds: ways off (loops to his next visit), here, or away with the monitor locked. The clock moves them on by the rules
    (#334-#342), C takes the fish when it is over the target, which the time says (constants.omc_fish_x), and the eyes and what became of an S weigh them."""

    TAKES, LATE = (0.95, 0.5, 0.001), 5  # what a C does over the target (85 of 89), at its edge, beside it; loops until the eyes show what is there
    SURE = 0.8  # the monitor counts as locked from here on: an S into a lock costs little and tells, a monitor wrongly thought to be locked is lost for 13 s

    def __init__(self, ai: int, nibble: int, over: int = 0) -> None:
        """``over``: loops of the night that are over: the level is known some loops after its start."""
        self.n, self.m, self.r = 302, nibble, 299 + 10 * ai
        self.w, self.f, self.l = np.zeros(self.n), np.zeros(nibble), np.zeros(self.r + 1)  # loops to his visit; loops he has been here; loops the lock still lasts
        self.w[301 - (over if over < 300 else 0)] = 1.0
        self.run, self.was = 0, 0

    def _even(self) -> None:
        for v in (self.w, self.f, self.l):
            v += 1e-9
        self.w[0] = self.l[0] = 0.0
        total = self.w.sum() + self.f.sum() + self.l.sum()
        for v in (self.w, self.f, self.l):
            v /= total

    def step(self, hooked: int) -> None:
        """One loop on; ``hooked``: the loop before if C was pressed in it, 0 if not."""
        if hooked:
            off = abs(omc_fish_x(hooked) - OMC_FISH[2]) - OMC_FISH[3]
            takes = self.TAKES[0 if off < -8 else 1 if off < 5 else 2]
            self.w[300] += takes * self.f.sum()
            self.f *= 1.0 - takes
        come, lost, free = self.w[1], self.f[-1], self.l[1]
        self.w[:-1], self.f[1:], self.l[:-1] = self.w[1:].copy(), self.f[:-1].copy(), self.l[1:].copy()
        self.w[-1], self.f[0], self.l[-1] = 0.0, come, lost
        self.w[299] += free
        self.w[0] = self.l[0] = 0.0

    def look(self, seen: bool, clear: bool) -> None:
        self.run = self.run + 1 if seen else 0
        self.was = 12 if seen else max(0, self.was - 1)
        if not seen and not clear:
            return
        # (a single sight may be a mistake, and one in ten is still seen for half a second after the catch; but whoever is seen on and on is there)
        there, not_ = (1.0, 0.1 if self.run <= 3 else 0.7) if seen else (0.6 if self.was else 0.95, 1.0)
        k = self.LATE
        self.f[:k] *= not_ if not self.was else 1.0
        self.f[k:] *= there
        self.w[:300 - k] *= not_
        self.w[300 - k:301] *= there if self.was else 1.0
        self.l[:self.r - k] *= not_
        self.l[self.r - k:] *= there if self.was else 1.0
        if self.run == 2 and len(self.f) > k:  # nobody expected him yet: a catch is dated to a few loops only, and he may be here before his time
            early = 0.1 * self.w[2:60]
            self.w[2:60] -= early
            self.f[k] += early.sum()
        self._even()

    def tried(self, taken: bool, ago: int) -> None:
        """An S of ``ago`` loops before was taken or refused."""
        k = max(1, self.r - ago)
        self.l[:k] *= 5e-5 if taken else 1.0  # (no lock lets the screen come up)
        if not taken:  # (now and then a press just gets lost)
            self.l[k:] *= 0.05
            self.w *= 0.05
            self.f *= 0.05
        self._even()


class Body:
    """One game loop per ``step``. ``ai``: the highest level on the character screen, which the player chose himself."""

    def __init__(self, ai: int = 20) -> None:
        self.ai = ai
        self.reset()

    def reset(self) -> None:
        self.loop, self.office = 0, 0
        self.doors = {k: [OPEN, 0] for k in DOORS}
        self.fan, self.tool, self.tool_wait, self.light = True, 6, 0, False
        self.screen, self.flip, self.was_up, self.put_down = DOWN, 0, False, False
        self.cam, self.system, self.next_cam, self.static = 1, 1, 0, 255
        self.mask, self.mask_t, self.on_bar, self.on_flip = OPEN, 0, False, False
        self.x, self.y = 960.0, 540.0
        self.pan, self.air, self.temp = 0.0, 500.0, 60.0
        self.sign_at, self.sign_x = -99, 0.0  # loop and column of the last click on the wet floor sign
        # Withered Chica stuck in the front vent, for the rest of the night: 0 no, 1 the game didn't take W, 2 seen. She keeps it open (#43, #47)
        self.jam, self.jam_seen = 0, 0
        self.screen_fixed = -999  # loop in which a picture put the screen right: for a second the usage says nothing about the doors then
        self.sign_there = 0  # pictures in a row that have shown it by the right door since then; four settle it
        self.lure, self.duct = (), 1  # where the lure lies in the ducts, nowhere at first; which end is open: 1 left, 2 right
        self.coin, self.wet = 0, 0  # the Death Coin: 0 none, 1 owned, 2 used; side of the wet floor sign
        self.bought = [False, False, False]
        self.scared = -999  # loop of Phantom BB's last scare
        self.no_light_until, self.no_doors_until = 0, 0  # BB and JJ in the room
        self.dark = False  # the power is out
        self.raised_at, self.lowered_at, self.reset_at = -999, -999, 0
        self.spent = -999  # loop of the last click that may have cost coins without being booked: in the shop, or on Rockstar Freddy's button
        self.coins, self.up_at = 0, -999  # ... and the loop in which the screen came up last
        self.helpy = False  # he sits on the desk (above AI 40 after every raise)
        self.laid = False  # Nightmare BB was lit since the last raise
        self.pressed: Dict[str, int] = {}  # loop in which each switch was used last
        self.past: Deque[tuple] = collections.deque(maxlen=45)  # (loop, screen, mask, usage, noise, pan, warning)
        self.visit, self.sure, self.wait, self.lock = -1, False, -1, (-1, -1)  # Old Man Consequences: the loop he came in, whether he did; his clock
        self.last = -9999  # loop of his last visit
        self.scare_on = 0
        self.fish_was = False
        self.hook = Hook(self.ai, self.nibble) if 30 <= self.ai < 50 else None
        self.tested = -999  # the raise that has already said something about the lock
        self.fish_on, self.fish_off, self.caught_at = 0, 0, -999  # steps for which the eyes have seen the fish, or no longer
        self.hooks: Deque[int] = collections.deque(maxlen=12)  # loops in which C was pressed
        self.wrong: Dict[str, int] = {}  # pictures in a row that contradict something
        self.him = Whereabouts()
        self.phone = PhoneButton()
        self.there: Tuple[str, ...] = ()  # who can be clicked in the office, as the eyes and ears have it
        self.done: Dict[str, int] = {}  # loop in which one of them was
        self.was_at = (640.0, 360.0)  # the pointer in the last loop, in a 1280x720 picture
        self.off: Deque[float] = collections.deque(maxlen=400)  # how far the seen pan was from this one
        self.offs: Deque[tuple] = collections.deque(maxlen=3)  # ... and the measured one (perception/pan.py)
        self.metered_at = -999  # loop of the last measurement
        self.air_was = (0, 500.0)  # when Reset Ventilation was last clicked, and the air before that
        self.air_looks: Deque[int] = collections.deque()  # loops whose pictures warn of bad air, while there is plenty by the reckoning
        self.dim = (-1, -1, 0)  # dark pictures in a row: loops of the first and the last one, how many
        self.box_out = False  # the music box is empty: the air goes six times as fast (#363)
        self.turned: Deque[tuple] = collections.deque(maxlen=24)  # (time in loops, how far the measured pan was from this one for each of PAN_LAGS)

    # ---- rules of the clock ------------------------------------------------------------------------------------------------------------------
    def locked(self, loop: int) -> bool:
        """Old Man Consequences' lock: from AI 50 on nobody can catch him, and it follows from the time (#334-#335; 20 of 20 on each of 2 nights)."""
        if self.ai < 50:
            return self.lock[0] <= loop < self.lock[1]
        return loop >= 301 and (loop - 301) % (599 + 10 * self.ai) < 299 + 10 * self.ai

    # Below AI 50 his fish is there for a while and can be caught. His clock runs while he is neither there nor the monitor locked, and at every 300th loop he
    # comes, for certain from AI 30 on (#334-#342; 548 of 569 visits to the loop, 24 nights at AI 20)
    FISH_LATE, FISH_GONE = 4, 5  # loops until the eyes see that the fish is there; that it is gone

    @property
    def nibble(self) -> int:
        """Loops from his coming until the monitor is locked, if nobody catches the fish."""
        return max(1, min(250, 250 - 5 * self.ai) - 1)

    def _come(self, loop: int, seen: bool) -> None:
        self.visit, self.sure = loop, seen or self.ai >= 30
        self.last = loop
        if not seen:  # (what the eyes said of the last visit says nothing about this one: behind a lock he was thought to be caught three loops after he had come)
            self.fish_off, self.fish_was = 0, self.fish_on > 0
        self.lock = (loop + self.nibble, loop + self.nibble + 299 + 10 * self.ai) if self.sure else (-1, -1)

    def _omc(self) -> None:
        """His clock, one loop on."""
        if self.ai >= 50 or self.ai <= 0:
            return
        if self.ai >= 30:
            if self.hook is None or self.hook.r != 299 + 10 * self.ai:
                self.hook = Hook(self.ai, self.nibble, self.loop - 1)
            self.hook.step(self.loop - 1 if self.hooks and self.hooks[-1] == self.loop - 1 else 0)
            self._weigh()
            return
        if self.visit < 0 and self.loop >= self.lock[1]:
            self.wait += 1
            if self.wait >= 300:
                self.wait = 0
                self._come(self.loop, False)
        elif self.visit >= 0 and self.loop >= self.visit + self.nibble:
            if self.sure:  # it was there to the end
                self.visit, self.wait = -1, 0
            elif self.loop >= self.visit + max(self.nibble, 25):  # nobody has seen it: he didn't come, and the clock has gone on
                self.wait, self.visit = self.loop - self.visit, -1

    def _weigh(self) -> None:
        """What his odds say now, in the terms of the rest."""
        h = self.hook
        self.visit, self.lock = -1, (-1, -1)
        if h.l.sum() > h.SURE:
            left = int(h.l.argmax())
            self.lock = (self.loop + left - h.r, self.loop + left)
        elif h.f.sum() > 0.5:
            self.visit = self.loop - int(h.f.argmax())

    def startled(self, seen: bool) -> None:
        """The eyes see Phantom BB's scare. From AI 50 on he comes with every raise, and ``step`` knows it; below that he may take his time, or not come,
        and his scare takes the screen down (#734-#739)."""
        self.scare_on = self.scare_on + 1 if seen else 0
        if self.ai < 50 and self.scare_on == 2 and self.loop - self.scared > SCARED + 13:
            self.scared = self.loop - 6
            if self.screen in (UP, RISING):
                self._lower()
                self.flip = MON_FLIP_FRAMES - 5

    def chica(self, seen: bool, clear: bool) -> None:
        """``seen``: the eyes see Withered Chica in the front vent, ``clear``: the open desk shows. They say so wrongly for up to 34 loops at a time (60 nights), rightly for 100 and
        more. Without this every W behind her shut a vent that stayed open, the usage then put switch after switch "right", and the night was lost (90 s at 20, session 108)."""
        if clear and self.jam < 2:
            self.jam_seen = self.jam_seen + 1 if seen else 0
            if self.jam_seen >= 50:
                self.jam, self.doors["W"] = 2, [OPEN, 0]

    def fishing(self, seen: bool, clear: bool) -> None:
        """``seen``: the eyes see the fish in this loop; ``clear``: nothing would hide it."""
        if self.ai >= 50:
            return
        if self.hook is not None:
            self.hook.look(seen, clear)
            self._weigh()
            return
        self.fish_on = self.fish_on + 1 if seen else 0
        if seen:
            self.fish_off, self.fish_was = 0, True
            came = self.loop - self.FISH_LATE - self.fish_on + 1
            if self.visit >= 0:
                if self.fish_on == 2 and not self.sure or self.fish_on == 2 and 2 < abs(came - self.visit) < 25:
                    self._come(came if abs(came - self.visit) > 2 else self.visit, True)
            elif self.fish_on >= 3 and self.loop - self.caught_at > 40 and not (self.lock[0] <= self.loop < self.lock[0] + 20):
                self._come(came, True)  # nobody expected him: the clock was wrong, and whatever was thought to be locked isn't
        elif self.visit >= 0 or self.lock[0] <= self.loop < self.lock[0] + 12:
            self.fish_off += int(clear)
            if clear and self.fish_off >= 2 and self.fish_was:
                gone = self.loop - self.FISH_GONE - self.fish_off + 1
                start = self.visit if self.visit >= 0 else self.lock[0] - self.nibble
                # Before its time: caught, with a C of just then. Without one something may only hide it for a moment (one in ten is still seen for half a
                # second after the catch, and some are lost from sight some loops before the monitor is locked)
                hooks = [c for c in self.hooks if start <= c <= gone + 2]
                early = gone < start + self.nibble - 1
                if early and (any(c >= gone - 7 for c in hooks) or (self.fish_off >= 12 and gone < start + self.nibble - 14)):
                    self.fish_was = False
                    self.caught_at = max(hooks, default=max(start, gone))
                    self.visit, self.lock, self.wait = -1, (-1, -1), self.loop - self.caught_at

    # ---- inputs, in the loop that reads them ---------------------------------------------------------------------------------------------------
    def key(self, name: str, down: bool) -> None:
        if name == "Z":
            self.light = down
            return
        if not down or self.dark:
            return
        if name == "W" and self.jam == 2:
            return
        if name in DOORS:
            d, (_, shut, open_) = self.doors[name], DOORS[name]
            if name == "W" and self.jam:
                pass
            elif d[0] == OPEN and self.loop >= self.no_doors_until:
                d[0], d[1] = CLOSING, shut
            elif d[0] == CLOSED:
                d[0], d[1] = OPENING, open_
        elif name == "SPACE":
            self.fan = not self.fan
        elif name in TOOL_KEYS:
            if self.tool_wait == 0:
                self.tool, self.tool_wait = (6 if self.tool == TOOL_KEYS[name] else TOOL_KEYS[name]), 10
                if self.tool == 3:
                    self.fan = False
        elif name in ("6", "X"):
            self.tool = 6
        elif name == "C":
            self.hooks.append(self.loop)
        if name in DOORS or name == "SPACE" or name in TOOL_KEYS or name in ("6", "X"):
            self.pressed["tool" if name in TOOL_KEYS or name in ("6", "X") else name] = self.loop
        if name == "S":
            self._flip()

    def _flip(self) -> None:
        if self.screen == DOWN and not self.locked(self.loop - 1) and self.mask == OPEN and self.air > 0:
            self.screen, self.flip, self.raised_at = RISING, MON_FLIP_FRAMES, self.loop
        elif self.screen == UP and self.air > 0:
            self._lower()

    def _lower(self) -> None:
        self.screen, self.flip, self.lowered_at = FALLING, MON_FLIP_FRAMES, self.loop

    def move(self, x: float, y: float) -> None:
        self.x, self.y = x, y

    def click(self) -> Optional[str]:
        """The left button where the pointer is -> what it did, if that is something of the player's own."""
        hx, hy = HELPY[self.office]
        self.phone.click(self.loop, self.x, self.y)
        if not self.was_up and not self.dark and self.helpy and abs(self.x - (hx - self.pan)) <= 57 and abs(self.y - (hy - 3)) <= 75:
            self.helpy, self.coins = False, self.coins + 1  # #171
            return "helpy"
        if not self.was_up and not self.dark:
            if 1615 <= self.x + self.pan <= 1780 and 410 <= self.y <= 470:
                self.spent = self.loop
            if "freddy" in self.there and self.coins >= 5 and 1615 <= self.x + self.pan <= 1780 and 410 <= self.y <= 470:
                self.coins, self.done["freddy"], self.spent = self.coins - 5, self.loop, -999
                return "paid"
            if "baby" in self.there and abs(self.x - (953 - 0.8 * self.pan)) <= 70 and abs(self.y - 822) <= 60:
                self.done["baby"] = self.loop
                return "shocked"
            sx, sy = SIGN[self.wet]
            # A double click moves it to the other door (#694, #695), and it counts where the first of the two falls: the view turns 40 px a loop between them
            if self.loop - self.sign_at <= 30 and abs(self.x - self.sign_x) <= 6:
                self.wet, self.sign_at, self.sign_there = 1 - self.wet, -99, 0
                return "sign"
            if abs(self.x + self.pan - sx) <= 62 and abs(self.y - sy) <= 90:
                self.sign_at, self.sign_x = self.loop, self.x
        if not self.was_up or self.dark:
            return None
        near = lambda c, a, b: abs(self.x - c[0]) <= a and abs(self.y - c[1]) <= b  # noqa: E731
        if RESET[0] <= self.x <= RESET[2] and RESET[1] <= self.y <= RESET[3]:
            self.air_was = (self.loop, self.air)
            self.air, self.reset_at = 500.0, self.loop
            self.air_looks.clear()
            return "reset"
        for k, c in TABS.items():
            if near(c, 95, 38):
                self.system = k
                return "tab"
        if self.system == 3:
            for c in LURES:
                if near(c, 40, 40):
                    self.lure = c
                    return "lure"
            for k, c in DUCT_ENDS.items():
                if near(c, 80, 30):
                    self.duct = k
                    return "duct"
        if self.system != 1:
            return None
        for k, c in CAMS.items():
            if near(c, 40, 26):
                self.next_cam, self.static = k, 50
                return "camera"
        if near(DEATH_COIN, 52, 52) and self.coin == 1 and self.cam in COIN_CAMS:
            self.coin = 2
            return "used"
        if self.cam == 7:
            self.spent = self.loop
        at = 1202.0 - (self.pan if self.loop - self.up_at <= 1 else cam_pan(self.loop))
        if self.cam == 7 and self.coin == 0 and abs(self.y - 744) <= 24 and abs(self.x - at) <= 64:
            self.pressed["buy"] = self.loop
            if self.coins >= 10:
                self.coin, self.coins, self.spent = 1, self.coins - 10, -999
                return "bought"
        return None

    # ---- one loop ------------------------------------------------------------------------------------------------------------------------------
    def step(self, events: List[tuple] = ()) -> List[str]:
        """The next game loop with the inputs it reads: ("key", name, down), ("move", x, y), ("click",)."""
        self.loop += 1
        self._omc()
        self.phone.step(self.loop)
        did = []
        # animations that end now count before the keys (#32-#54, #104, #107, #610, #613)
        for d in self.doors.values():
            if d[1] > 0:
                d[1] -= 1
                if d[1] == 0:
                    d[0] = CLOSED if d[0] == CLOSING else OPEN
        if self.flip > 0:
            self.flip -= 1
            if self.flip == 0:
                self.screen = UP if self.screen == RISING else DOWN
        if self.mask_t > 0:
            self.mask_t -= 1
            if self.mask_t == 0:
                self.mask = CLOSED if self.mask == CLOSING else OPEN
        for e in events:
            if e[0] == "key":
                self.key(e[1], e[2])
            elif e[0] == "move":
                self.move(e[1], e[2])
            else:
                got = self.click()
                if got:
                    did.append(got)
        # the monitor's bar is hovered, once per visit, like the mask's (#92, #96, #101)
        on = MONITOR_BAR[0] <= self.x <= MONITOR_BAR[2] and MONITOR_BAR[1] <= self.y <= MONITOR_BAR[3]
        if on and not self.on_flip and not self.dark:
            self._flip()
        self.on_flip = on
        self.tool_wait = max(0, self.tool_wait - 1)
        # the view (#5-#10): still by the last loop's screen
        if not self.was_up and self.loop > FADED_IN:
            for at, v in VIEW_LEFT:
                self.pan = max(0.0, self.pan - v) if self.x < at else self.pan
            for at, v in VIEW_RIGHT:
                self.pan = min(SCROLL_MAX, self.pan + v) if self.x > at else self.pan
        if self.screen == UP and (self.put_down or self.locked(self.loop)):
            self._lower()
        self.put_down = False
        if self.next_cam:
            self.cam, self.next_cam = self.next_cam, 0
        up = self.screen == UP
        if up and not self.was_up:
            self.static, self.laid, self.up_at = 50, False, self.loop
            self.helpy = self.helpy or self.ai > 40
            if self.ai >= 50 and self.system == 1 and self.loop - self.scared >= 153:  # Phantom BB takes it down again at once (#733-#739)
                self.scared, self.put_down = self.loop, True
        self.static = min(220, self.static + 10) if up else 260
        self.was_up = up
        # the mask bar is hovered, once per visit (#609-#612)
        on = MASK_BAR[0] <= self.x <= MASK_BAR[2] and MASK_BAR[1] <= self.y <= MASK_BAR[3]
        if on and not self.on_bar and self.screen == DOWN and self.air > 0 and not self.dark and self.mask in (OPEN, CLOSED):
            self.mask, self.mask_t, self.on_bar = (CLOSING if self.mask == OPEN else OPENING), MASK_LOOPS, True
        elif not on:
            self.on_bar = False
        if self.loop % 6 == 1:
            less = 2 if self.temp >= 119.5 else 1
            self.air = max(0.0, self.air - less)
        if self.box_out:
            self.air = max(0.0, self.air - 1.0)
        if self.mask == CLOSED and self.air <= 0:
            self.mask, self.mask_t = OPENING, MASK_LOOPS
        # (up to AI 40 he often doesn't stand at all: light that finds nobody lays nobody down, and the next one may still hit him where he lies)
        if self.lit and (self.ai > 40 or "nbb" in self.there) and self.pan >= NBB_HIT_STAND + PAN_OFF and (self.screen == DOWN or (self.screen == FALLING and self.flip <= MON_FLIP_FRAMES - 3)):
            self.laid = True
        on = maybe = [False] * 4
        if not self.was_up:
            px, py = self.x * GAME_TO_BASE, self.y * GAME_TO_BASE
            on = [bool(on_nightmarionne(z, px, py, self.pan * GAME_TO_BASE)) for z in (1, 2, 3, 4)]
            u, v = np.array([px, (px + self.was_at[0]) / 2, self.was_at[0]]), np.array([py, (py + self.was_at[1]) / 2, self.was_at[1]])
            maybe = [bool(on_nightmarionne(z, u, v, self.pan * GAME_TO_BASE).any()) for z in (1, 2, 3, 4)]
            self.was_at = (px, py)
        self.him.step(on, self.ai // 5 + 1, maybe)
        self.past.append((self.loop, self.screen, self.mask, self.usage, self.noise(), self.pan, self.air < 200))
        return did

    def deadly(self) -> Tuple[bool, List[int]]:
        """(Helpy, monitor buttons) that the pointer must not go to now: Nightmarionne may stand at a place that covers them, and the pointer has lain on that
        place for so long already that the way there, a click and the way back would be his last loops."""
        add, him, pan = self.ai // 5 + 1, self.him, self.pan * GAME_TO_BASE
        near = lambda loops: [z for z in range(1, 5) if (him.least[z] + him.most[z]) / 2 > 255.0 - loops * add and him.odds[z] > 0.01]  # noqa: E731
        bad = near(5)
        on = lambda x, y: any(bool(on_nightmarionne(z, x * GAME_TO_BASE, y * GAME_TO_BASE, pan)) for z in bad)  # noqa: E731
        # (the way to Helpy and back leads over his fourth place, the way to most buttons over his third; so does the one to Reset Ventilation, which the network
        # clicks when it may do nothing else: only for air then)
        off = [a for a, (x, y) in {**AIMS, MACT_BUY_DEATH_COIN: (1192.0 - self.pan, 744.0)}.items() if on(x, y) or 3 in near(4) and a != MACT_USE_DEATH_COIN]
        if 3 in near(4) and self.air > 120.0:
            off.append(MACT_RESET_VENT)
        hx, hy = HELPY[self.office]
        return 4 in near(4) or on(hx - self.pan, hy - 3.0), off

    # ---- what the picture says about it ----------------------------------------------------------------------------------------------------------
    def look(self, loop: int, seen: Dict[str, Tuple[float, float]], clear: bool) -> List[str]:
        """``seen``: the network's answers for the picture of this loop, name -> (answer, how sure) (perception/body.py). Something that several pictures
        in a row contradict is put right: a press that the game didn't take, a view that has drifted. -> what was changed."""
        was = {p[0]: p for p in self.past if abs(p[0] - loop) <= 2}
        if loop not in was or not clear or loop - self.scared < SCARED:
            return []
        now, near, fixes = was[loop], list(was.values()), []

        def again(what: str, contradicts: bool, pictures: int) -> bool:
            self.wrong[what] = self.wrong.get(what, 0) + 1 if contradicts else 0
            if self.wrong[what] < pictures:
                return False
            self.wrong[what] = 0
            return True

        # (one picture of a screen that moves doesn't say which way it goes: a fall taken for a rise cost two nights, 2026-12-27. And a screen that stands isn't moving because the
        # pictures say so: it would be up or down 13 loops later, and then they say that. Plushtrap in the dark under XOR's banner looked like a falling screen for ten loops, the
        # player turned his back on him, and from then on door after door was "put right": 71.5 s at 20, session 107)
        k, sure = seen["screen"]
        kind = lambda q: 1 if q in (RISING, FALLING) else q  # noqa: E731
        stands = k in (RISING, FALLING) and all(p[1] in (DOWN, UP) for p in near)
        if sure > 0.9 and not stands and again("screen", all(kind(p[1]) != kind(k) for p in near), 4) and self.flip == 0:
            fixes.append(f"screen {self.screen} -> {int(k)}")
            until = self.last + self.nibble + 299 + 10 * self.ai
            if k == DOWN and self.hook is not None and 30 <= self.ai < 50:  # the S was refused, or the lock has taken the screen down
                self.hook.tried(False, min(self.loop - self.raised_at, 17))
                self._weigh()
            elif k == DOWN and self.ai < 50 and self.loop - self.raised_at < 45 and self.lock[1] < self.loop < until and self.sure:  # the S was refused: he wasn't caught
                self.lock, self.visit = (self.last + self.nibble, until), -1
                fixes.append(f"locked until {until}")
            self.screen, self.screen_fixed = int(k), self.loop
        if k == UP and sure > 0.9 and self.hook is not None and self.tested != self.raised_at and all(p[1] == UP for p in near):  # it was taken
            self.tested = self.raised_at
            self.hook.tried(True, self.loop - self.raised_at)
            self._weigh()
        steady = all(p[1] == DOWN for p in near)
        k, sure = seen["mask"]
        if sure > 0.95 and steady and all(p[2] in (OPEN, CLOSED) for p in near) and again("mask", (k == 1) != (now[2] == CLOSED), 6) and self.mask_t == 0:
            fixes.append(f"mask -> {int(k)}")
            self.mask = CLOSED if k else OPEN
            if k == 0 and self.air < 60.0:  # without air the game takes no mask (#606): eleven tries led the pointer over Nightmarionne eleven times (269.9 s at 60, session 115)
                self.air = 0.0
        u, sure = seen["usage"]
        n, sure_n = seen["noise"]
        # (the raised screen counts as one thing that is on, and it may come down by itself: then the usage is off because of it. A door was "put right" for that,
        # and from then on every key did the opposite: 64 s at AI 10, 2026-12-28)
        settled = steady or all(p[1] == UP for p in near) and seen["screen"][0] == UP and seen["screen"][1] > 0.8
        if sure > 0.9 and settled and self.loop - self.screen_fixed > 60 and again("usage", all(p[3] != u for p in near), 7 if abs(u - now[3]) == 1 else 20):  # (one switch at a time goes astray)
            got = self._toggle(1 if u > now[3] else -1, None if sure_n < 0.9 else int(n) - now[4])
            if got:
                fixes.append(f"usage {now[3]} but {int(u)} seen: {got}")
        # The view follows from the pointer to the pixel, and the network misreads it on one picture in ten, for a second at a time: only a long and steady
        # disagreement counts. (With seven pictures it was "put right" wrongly every few seconds, and the pointer rested 80 px beside its safe spot)
        x, sure = seen["pan"]
        if sure > 0.8 and steady and self.air >= DIM_AIR and self.loop - self.metered_at > 300 and now[2] == OPEN and max(p[5] for p in near) - min(p[5] for p in near) < 5:  # (through the mask it misreads it for seconds)
            self.off.append(x - now[5] if min(x, now[5]) < 540.0 else 0.0)  # (at the right end the network reads up to 20 px too little)
            off = sorted(self.off)[len(self.off) // 2]
            if len(self.off) == self.off.maxlen and abs(off) > 30.0 and max(self.off) - min(self.off) < 25.0:
                fixes.append(f"pan {self.pan:.0f} {off:+.0f}")
                self.pan = min(SCROLL_MAX, max(0.0, self.pan + off))
                self.past = collections.deque(((*p[:5], p[5] + off, p[6]) for p in self.past), maxlen=self.past.maxlen)
                self.off.clear()
        k, sure = seen["warn"]
        if sure > 0.95 and steady and k == 1 and self._air_wrong(loop):
            fixes.append(self._no_reset(195.0))
        return fixes

    def _no_reset(self, most: float) -> str:
        """A click on Reset Ventilation that was counted can have missed: the air is what it would be without it, and not above ``most`` in any case. -> what was changed."""
        at, left = self.air_was
        left -= (self.loop - at) / 6.0
        before, self.air = self.air, min(left if left > 0.0 else most, most)
        return f"air {before:.0f} -> {self.air:.0f}"

    def dark_air(self, loop: int, bright: float) -> str:
        """``bright``: of the power digits in the picture of this loop (perception/sign.py), whatever lies over it. Scares and Springtrap darken them too, but never for so long: under 25 for 160
        loops at the desk was so 13 times on 44 nights (sessions 111 to 115), and there were 51 of air left at most. The one reset that had missed and was believed would have been known 170
        loops later, 150 before the air was gone (170.0 s at 77, session 113): there the triangles were never to be seen. -> what was changed."""
        if self.screen != DOWN or bright > 25.0 or self.air < 120.0:
            self.dim = (-1, -1, 0)
            return ""
        first, last, count = self.dim
        self.dim = (loop, loop, 1) if first < 0 or loop - last > 30 else (first, loop, count + 1)
        if self.dim[1] - self.dim[0] < 160 or self.dim[2] < 12:
            return ""
        self.dim = (-1, -1, 0)
        return self._no_reset(40.0)

    def _air_wrong(self, loop: int) -> bool:
        """The red triangles are in the picture of this loop (perception/sign.py), and by the reckoning there is plenty of air: three such pictures from two blinks settle it, the first ones behind a
        reset don't count. (Before, the network's word for it had to last for 200 loops. It was right six times with body_v2's eyes, sessions 101 to 111, and wrong three times of three with
        fused_v1's, session 115: 279, 322 and 392 of air taken for 167.) No triangles say nothing: whoever renews air that he still had has lost a raise, the other way round it is the night."""
        if self.air < 215.0 or loop - self.reset_at < 20:
            self.air_looks.clear()
            return False
        self.air_looks.append(loop)
        while self.air_looks[0] <= loop - 90:
            self.air_looks.popleft()
        if len(self.air_looks) < 3 or loop - self.air_looks[0] < 12:
            return False
        self.air_looks.clear()
        return True

    @property
    def black(self) -> bool:
        """So little air is left that the picture shows nothing, and the eyes invent things."""
        return self.air < BLACK_AIR

    def measured(self, at: float, pan: float, margin: float) -> str:
        """The pan as measured in the picture of this moment, in loops (perception/pan.py), puts the view right. -> what was changed."""
        if self.air < DIM_AIR:
            return ""
        off = self._off_at_rest(int(round(at)), pan, margin) or self._off_in_turns(at, pan, margin)
        if not off:
            return ""
        before = self.pan
        off = 5.0 * round((before + off) / 5.0) - before  # (the view only ever moves by 10, 25 and 40 px)
        if not off:
            return ""
        self.pan = min(SCROLL_MAX, max(0.0, before + off))
        self.past = collections.deque(((*p[:5], min(SCROLL_MAX, max(0.0, p[5] + off)), p[6]) for p in self.past), maxlen=self.past.maxlen)
        for d in (self.offs, self.off, self.turned):
            d.clear()
        return f"pan {before:.0f} -> {self.pan:.0f}"

    def _off_at_rest(self, loop: int, pan: float, margin: float) -> float:
        """Three measurements in a row that agree, or two that are very sure, while the view stands still."""
        was = [p for p in self.past if loop - 3 <= p[0] <= loop + 1]
        if margin < PAN_MARGIN or len(was) < 3 or any(p[1] != DOWN for p in was):
            return 0.0
        # While the view turns, 10 to 40 px a loop, a picture that is booked one loop off says the same wrong thing three times. With the true colour recorder beside him
        # (Windows then shows every picture up to a quarter of a loop later) that "corrected" a right pan 24 to 35 times a minute instead of 4 (sessions 101 and 102)
        if max(p[5] for p in was) - min(p[5] for p in was) > 0.5:
            self.offs.clear()
            return 0.0
        self.metered_at = self.loop
        off = pan - min(was, key=lambda p: abs(p[0] - loop + 1))[5]  # (the game shows the view of a loop in the next one)
        if self.offs and abs(off - self.offs[-1][0]) > 8.0:
            self.offs.clear()
        self.offs.append((off, margin))
        off = sorted(o for o, _ in self.offs)[len(self.offs) // 2]
        if len(self.offs) < (2 if min(m for _, m in self.offs) > 1.5 * PAN_MARGIN else 3) or abs(off) < 3.0:
            return 0.0
        return off

    def _off_in_turns(self, at: float, pan: float, margin: float) -> float:
        """Up to AI 40 the view may turn for seconds without standing still, and every turn costs 10 or 15 px: 90 at the end of a night at 20 (70.9 s, session 104). So the last
        second of measurements is laid over the reckoned view, for every lag that the pictures may have: a turn one way can't tell the lag from a view that is off, a turn there
        and back can. Three sessions replayed with it: off by 2.8, 4.8 and 3.0 px instead of 3.6, 7.1 and 3.5, by more than 40 px half as often."""
        was = {p[0]: p for p in self.past if at - 4 <= p[0] <= at + 2}
        if margin < PAN_LOOSE or any(p[1] != DOWN for p in was.values()):
            return 0.0
        own = []
        for t in at - PAN_LAGS:
            a = int(math.floor(t))
            if a not in was or a + 1 not in was:
                return 0.0
            own.append(was[a][5] + (was[a + 1][5] - was[a][5]) * (t - a))
        while self.turned and at - self.turned[0][0] > 60:
            self.turned.popleft()
        self.turned.append((at, pan - np.array(own)))
        if len(self.turned) < 5:
            return 0.0
        by_lag = np.stack([o for _, o in self.turned])
        off = np.median(by_lag, axis=0)
        spread = np.median(np.abs(by_lag - off), axis=0)
        off = off[spread <= max(6.0, 1.5 * spread.min())]  # the lags that explain it about as well as the best one
        if spread.min() > 6.0 or np.abs(off).min() < 8.0 or off.min() * off.max() < 0:
            return 0.0
        return float(off[np.abs(off).argmin()])

    def sign_seen(self, loop: int, there: int) -> str:
        """``there``: the wet floor sign is by the right door in the picture of this loop, 1 or -1, 0 if it can't be said (perception/sign.py). Six pictures of a view that stands
        still against the reckoning: that double click did nothing, or did more than was thought. Once it was seen there nobody but he himself takes it away: then something dark
        lies over it (Nightmare Chica's jaws, 52.8 s at 20, and Funtime Chica, 175 s at 70, session 107). -> what was changed."""
        was = [p for p in self.past if loop - 3 <= p[0] <= loop + 1]
        if not there or len(was) < 3 or any(p[1] != DOWN or p[2] != OPEN for p in was) or max(p[5] for p in was) - min(p[5] for p in was) > 0.5:
            return ""
        if self.sign_there >= 4:
            return ""
        right = (there > 0) == (self.wet == 1)
        self.sign_there = self.sign_there + 1 if right and self.wet else 0
        self.wrong["sign"] = 0 if right else self.wrong.get("sign", 0) + 1
        if self.wrong["sign"] < 6:
            return ""
        self.wrong["sign"], self.wet, self.sign_there = 0, 1 - self.wet, 4 * (there > 0)
        return f"sign by the {'right' if self.wet else 'left'} door"

    def _toggle(self, way: int, noise: Optional[int]) -> str:
        """Something is on (``way`` 1) or off (-1) against the model: the switch that was used last and explains it. ``noise``: what the other bar is off by."""
        on = {k: self.shut(k) for k in DOORS}
        on.update({"SPACE": self.fan, "tool": self.tool not in (1, 6)})
        could = [k for k, v in on.items() if v == (way < 0)]
        if noise == way and "SPACE" in could:
            could = ["SPACE"]
        elif noise == 0 and "SPACE" in could and len(could) > 1:
            could.remove("SPACE")
        if not could:
            return ""
        k = max(could, key=lambda c: self.pressed.get(c, -1))
        if k == "SPACE":
            self.fan = not self.fan
        elif k == "tool":
            self.tool = 5 if way > 0 else 6
        else:
            self.doors[k] = [CLOSED if way > 0 else OPEN, 0]
            if k == "W":  # (behind the mask nobody sees her)
                self.jam = int(way < 0)
        return k

    # ---- what follows from it -------------------------------------------------------------------------------------------------------------------
    @property
    def lit(self) -> bool:
        return self.light and self.loop >= self.no_light_until and not self.dark

    def shut(self, key: str) -> bool:
        return self.doors[key][0] in (CLOSING, CLOSED)

    @property
    def usage(self) -> int:
        return min(6, sum(self.shut(k) for k in DOORS) + (self.tool not in (1, 6)) + self.fan + (self.screen == UP) + self.lit)

    def noise(self, others: int = 0) -> int:
        """``others``: what makes noise beside the player's own fan and tool (a call, Mangle, Lolbit)."""
        return min(6, int(self.fan) + TOOL_NOISE.get(self.tool, 0) + others)

    def snapshot(self, now: Optional[float] = None, power: float = 100.0, box: float = 100.0, others: int = 0, face: Tuple[int, float] = (0, 0.0),
                 nbb: bool = False, ghost: bool = False, flash: bool = False, there: Tuple[str, ...] = (), button: Optional[Tuple[float, float]] = None) -> UCNSnapshot:
        """This, written like a reading of the game's memory. ``face``: Nightmarionne's place (1-4) and how far he has faded in; ``nbb``: Nightmare BB
        stands; ``ghost``, ``flash``: Phantom Freddy's scare, Funtime Chica's flash; ``there``: who was seen or heard and can be clicked;
        ``button``: where the MUTE CALL button was seen, in game px on the screen."""
        tenths = max(0, self.loop - 1) // 6
        hour = min(6, (self.loop - 1) // 2700)
        c = {"viewing cam": self.cam, "viewing system": self.system, "real power left": int(power * 100), "minutes": tenths // 600, "tens": tenths // 100 % 6,
             "seconds": tenths // 10 % 10, "tenths": tenths % 10, "time": 12 if hour == 0 else hour, "screen up?": int(self.was_up), "useage": self.usage,
             "noise": self.noise(others), "F coin": self.coins, "fan on/off": int(self.fan), "special selected": self.tool, "power down": int(self.dark),
             "music box timer": box, "power left 3": self.temp, "flashlight on?": int(self.lit), "wet floor side": self.wet, "duct open": self.duct}
        c.update({name: int(self.shut(k)) for k, (name, _, _) in DOORS.items()})
        pan = cam_pan(self.loop) if self.was_up and self.system == 1 else self.pan
        obj = lambda name, *v, x=960.0, y=540.0: ActiveObj(name, int(x), int(y), 4, tuple(v) + (0,) * (12 - len(v)), w=100, h=100, sprite=SPRITE_VISIBLE)  # noqa: E731
        level = lambda name: obj(name, 0, 0, 0, self.ai)  # noqa: E731
        a = [obj("pass out", self.air), obj("mask", self.mask), obj("Active 15", self.screen), obj("Active 2", x=960 + self.pan), obj("static", self.static),
             obj("Active 28", 0, 0, int(nbb), 0, 0, int(not self.laid)), obj("Active 25", 0, int(self.locked(self.loop))), obj("Dcoin", self.coin),
             obj("Active 20", 255 - int(255 * face[1]), face[0] or 5), obj("BB in vent", 0, 0, max(0, self.no_light_until - self.loop)),
             obj("JJ in vent", 0, 0, max(0, self.no_doors_until - self.loop)), obj("skip", x=960 + pan, y=881), obj("PhantomFscare", 100 if ghost else 255),
             obj("PhantomFscare 2", min(255, 2 * (self.loop - self.scared) - 50)), obj("Active 35", 100 if flash else 255), obj("wet floor 2", x=SIGN[0][0], y=SIGN[0][1]),
             obj("wet floor", x=SIGN[1][0], y=SIGN[1][1]), obj("buy 4", x=1195, y=730),
             level("cschar 47"), level("cschar 13"), level("cschar 18")]
        if self.lure:
            a.append(obj("lure", x=self.lure[0] + pan, y=self.lure[1]))
        a += [obj(n, int(b)) for n, b in zip(("buy bonnie", "buy Mangle", "buy Baby"), self.bought)]
        s = UCNSnapshot(t_wall=time.time(), frame_key=1, scroll_x=int(pan), counters=c, loop=self.loop, t_read=time.perf_counter() if now is None else now)
        if "helpy" in there:
            a.append(obj("Active 22", x=HELPY[self.office][0], y=HELPY[self.office][1]))
        if "baby" in there:
            a += [obj("SBaby", 1), obj("shock panel", x=953 + 0.2 * self.pan, y=822)]
        if "bonnet" in there:  # nobody clicked him without this: he ended 3 of 8 nights at 50/20 (session 101)
            a += [obj("Active 45", 0), obj("nose", x=bonnet_x(self.loop) + BONNET[4], y=BONNET[5])]
        if "freddy" in there:
            a += [obj("RFreddy", 2), obj("pay 5", x=1625, y=420)]
        if button is not None:
            a += [obj("cschar 40", 0, 0, 0, self.ai, 1), obj("mute call", x=button[0] + pan, y=button[1])]
        for o in a:
            s.actives.setdefault(o.name, []).append(o)
        return s


def differences(game: UCNSnapshot, mine: UCNSnapshot) -> Dict[str, tuple]:
    """Where the player's own reckoning is not what the game's memory says: name -> (game, own). For tests (play_mod --own-shadow)."""
    pairs = {name: (int(game.c(name)), int(mine.c(name))) for name in ("left door status", "right door status", "upper door staus", "side door status", "fan on/off",
                                                                       "special selected", "flashlight on?", "viewing cam", "viewing system")}
    pairs.update({label: (int(game.alt(name, i, d)), int(mine.alt(name, i, d))) for label, name, i, d in (
        ("screen", "Active 15", 0, 0), ("mask", "mask", 0, 0), ("coin", "Dcoin", 0, 0))})
    out = {k: v for k, v in pairs.items() if v[0] != v[1]}
    if abs(game.scroll_x - mine.scroll_x) > 30:
        out["pan"] = (game.scroll_x, mine.scroll_x)
    air = int(game.alt("pass out", 0)), int(mine.alt("pass out", 0))
    if abs(air[0] - air[1]) > 12:
        out["air"] = air
    return out


class Shadow:
    """The player's own reckoning beside the game's memory, on a night that is played with the memory: how often they differ, and since when."""

    def __init__(self, own: "OwnReader") -> None:
        self.own = own
        self.reset()

    def reset(self) -> None:
        self.loops, self.apart = 0, collections.Counter()
        self.wrong, self.since, self.for_long = collections.Counter(), collections.Counter(), collections.Counter()

    def step(self, game: UCNSnapshot) -> None:
        mine = self.own.snapshot()
        if not mine.in_night or not game.in_night:
            return
        self.apart[mine.loop - game.loop] += 1
        if mine.loop != game.loop or game.loop < 14 or game.c("jumpscare") != 0:
            return
        self.loops += 1
        now = differences(game, mine)
        for k in list(self.since):
            if k not in now:
                if self.since[k] >= 8:
                    print(f"\n[OWN] loop {game.loop}: {k} right again after {self.since[k]} loops", flush=True)
                del self.since[k]
        for k, v in now.items():
            self.wrong[k] += 1
            self.since[k] += 1
            if self.since[k] == 8:
                self.for_long[k] += 1
                print(f"\n[OWN] loop {game.loop - 7}: {k} is {v[0]}, own {v[1]}", flush=True)

    def report(self) -> str:
        n = max(1, self.loops)
        return f"{self.loops} loops, clock apart by {dict(self.apart)}; wrong: " + (", ".join(f"{k} {c / n:.2%} ({self.for_long[k]}x)" for k, c in self.wrong.most_common()) or "nothing")


class OwnReader:
    """Stands where ``ucn_memory.UCNMemoryReader`` does in ``play_mod``, for a player that reads no game memory: the time comes from the clock on the
    screen (``Eyes.night``), everything of his own from ``Body``, corrected by the pictures."""

    attach_info = "no game memory: the clock on the screen, the player's own inputs, eyes and ears"

    def __init__(self, eyes, ai: int, rect: Callable[[], Tuple[int, int, int, int]]) -> None:
        self.eyes, self.body, self.rect = eyes, Body(ai), rect
        self.box, self.power, self.others, self.there, self.face, self.ghost, self.flash = 100.0, 100.0, 0, (), (0, 0.0), False, False
        self._lock = threading.RLock()
        self._inputs: Deque[tuple] = collections.deque(maxlen=20000)  # the night's, so that it can be gone through again if its beginning was misread
        self._next = 0  # the first one the model hasn't seen
        self._level: Dict[str, bool] = {}
        self._rh, self._begin, self._picture = 0, None, -1.0
        self._panned = -1.0  # the time of the last picture whose pan was measured
        # The one network that sees everything (perception/fused.py) reads the view itself: from 450 px on it is within 2 px and sure on nine pictures of ten, behind the mask as well, where the
        # pan meter seldom is (4,400 pictures of session 111). Farther to the left it has seen little and is 10 to 40 off
        self.over: Optional[Callable[[], bool]] = None  # says that the night is over (collect.OVER)
        self.sharp = False
        self.fixes: List[Tuple[int, str]] = []
        self.did: List[str] = []
        self._spot, self._button = None, 0  # where the eyes saw the MUTE CALL button last, and in how many steps in a row
        self._raw, self._odd = -1, 0  # coins as the picture has them; since which loop it says so
        self._read, self._paid = 0, -99  # coins as last read; loop of the last click that changed them

    # ---- what the controller sends ---------------------------------------------------------------------------------------------------------------
    def sent(self, kind: str, a=0, b=0) -> None:
        """("key", name, down), ("move", x, y) in pixels of the desktop, ("click",): called right behind each input."""
        with self._lock:
            if len(self._inputs) == self._inputs.maxlen:
                self._next = max(0, self._next - 1)
            self._inputs.append((time.perf_counter(), kind, a, b))

    def steady(self, key: str = "") -> None:
        """An input that goes out just when the game reads its inputs is read in this loop or in the next, and nobody could say in which: a loop of light more
        or less puts Phantom Freddy's next scare 15 loops off (1 of 3 nights, 2026-12-27). So it waits until that moment is over, 7 ms at most."""
        t0 = self._night()
        if t0 is None:
            return
        since = ((time.perf_counter() - t0) * FPS + READS) % 1.0  # the loop's fraction since the game last read
        if since > 0.84 or since < 0.28:
            time.sleep(((0.28 - since) % 1.0) / FPS)
        # On half of the nights Old Man Consequences' lock ends one loop before its time (his timer goes by the milliseconds). An S for that very loop was taken
        # by the game and not by the reckoning, which then knew nothing of the raise: one loop later it counts for both
        b, reads = self.body, int(math.floor((time.perf_counter() - t0) * FPS + READS)) + 1
        if key != "S":
            return
        if b.screen == DOWN and b.locked(reads - 1) and not b.locked(reads):
            time.sleep(1.0 / FPS)
            reads += 1
        # Toy Freddy, Chica at the door and Lefty kill on a half second, Withered Bonnie and others on ticks that fall on one, whoever has the screen up in that very loop. It is up 13 loops
        # behind the S (858 of 858 recorded raises), so this one waits for the next loop. The network means to miss them, but here an S counts one loop later than it can count on, and the wait
        # above made it worse: at 65 it put every night's raise at 83 s on one (6 of 6 nights). 9 of 858 raises came up so, and 3 of the 9 were the death (sessions 115 to 121)
        # But not when Golden Freddy may be on the desk and the wait would take the S past his last loop: he comes with the raise and kills in the last of 80 - AI loops of lowered screen. At 77
        # that is the third one, every S goes out for the second, and the wait killed twice (25.3 and 27.2 s, session 123)
        lies = reads - (b.lowered_at + RISES)  # loops since the screen came down
        down = b.screen == DOWN or (b.screen == FALLING and b.flip <= reads - b.loop)
        if down and b.ai > 40 and reads > 600 and (reads + RISES - 1) % 30 == 0 and not b.locked(reads) and not 77 - b.ai <= lies + 1 <= 80 - b.ai:
            time.sleep(1.0 / FPS)

    # ---- the clock -------------------------------------------------------------------------------------------------------------------------------
    def attach(self, scan_fallback: bool = True) -> bool:
        return True

    def close(self) -> None:
        pass

    def _night(self) -> Optional[float]:
        """perf_counter time at which the night began, None outside a night."""
        begin, marks, seen = self.eyes.night
        # Once it is known for sure it runs on by itself: El Chip's ad covers the clock for 5 s, and with a scare before it a night of 212 s was taken for over
        # and begun anew in the middle of a raise (2026-12-27). Whoever is dead presses a few keys more
        since = time.perf_counter() - seen
        patience = 0.8 if marks < 20 else 7.5
        return begin if marks >= 2 and since < patience else None

    UNSEEN = 2.2  # seconds: in 60 recorded minutes the clock was out of sight for 2.0 at most but for ads, which come on the 10 s ticks and last 5, and for
    # Funtime Chica's flash on the 35 s ticks: with something dark before it that made 2.3 to 2.8, 3 times in 29 minutes, and he was alive

    def quiet(self) -> bool:
        """Nothing is pressed any more: the clock is gone, and no ad can be the reason, so he is dead. He used to play on for up to 7.5 s, into the next night: that began with
        raises at loop 6, 19 or 22 which nobody knew of (4 of 17 nights, sessions 101 and 102). Whoever starts the nights knows it at once (``over``): dead at 38.5 s, where a flash of
        Funtime Chica could have hidden the clock, his Enter against an ad began the next night while its levels were being set (session 114)."""
        if self.over is not None and self.over():
            return True
        begin, marks, seen = self.eyes.night
        now = time.perf_counter()
        loop = (now - begin) * FPS
        return marks >= 20 and now - seen > self.UNSEEN and (loop < 600 or loop % 600 > 340) and (loop < 2100 or loop % 2100 > FTC_BLIND_FRAMES + 40)

    def loop_count(self) -> Optional[int]:
        t0 = self._night()
        return None if t0 is None else int(math.floor((time.perf_counter() - t0) * FPS + 0.1))

    def _advance(self, t0: float) -> None:
        """Steps the model up to the present loop, every loop with the inputs that it read."""
        with self._lock:
            b = self.body
            if self._begin is None or abs(t0 - self._begin) > 0.5:  # another night
                b.reset()
                self._begin, self._rh, self.fixes, self.did, self._read, self._paid = t0, self._rh + 1, [], [], 0, -99
                while self._inputs and self._inputs[0][0] < t0 - 30.0:
                    self._inputs.popleft()
                self._next, self._level = sum(e[0] < t0 for e in self._inputs), {}
                if not any(e[1] == "move" and e[0] >= t0 for e in self._inputs):  # his hand is where it was
                    from ucnrl.bridge.controller import get_cursor_pos

                    (x, y), (x0, y0, w, h) = get_cursor_pos(), self.rect()
                    b.move((x - x0) * 1920.0 / max(1, w), (y - y0) * 1080.0 / max(1, h))
                print(f"\n[OWN] a night began {time.perf_counter() - t0:.2f} s ago", flush=True)
            now = int(math.floor((time.perf_counter() - t0) * FPS + 0.1))
            x0, y0, w, h = self.rect()
            while b.loop < now:
                upto, ev, level = t0 + (b.loop + 1 - READS) / FPS, [], dict(self._level)
                while self._next < len(self._inputs):
                    t, kind, p, q = self._inputs[self._next]
                    if t >= upto + (READS - POINTS) / FPS * (kind == "move"):
                        break
                    self._next += 1
                    if kind == "key":
                        level[p] = bool(q)
                    elif kind == "move":
                        ev.append(("move", (p - x0) * 1920.0 / max(1, w), (q - y0) * 1080.0 / max(1, h)))
                    else:
                        ev.append(("click",))
                ev += [("key", k, v) for k, v in level.items() if v != self._level.get(k, False)]  # as the game sees it: once per loop
                self._level = level
                self.did += b.step(ev)

    _zero = 0  # loop in which the screen last showed some power

    def _coins(self, raw: int) -> int:
        """Coins only go when they are spent: all 324 falls in sessions 103 to 117 had a purchase or a payment right before. So a number of one digit that falls without it has lost its first
        one: 24 was read as 4 and then told for 2,500 loops, and Rockstar Freddy, who asked all the while, was not paid (246.3 s at 45, session 117). Over the counts as they were told in those
        nights 24,900 loops were off by three and more, with this 6,500, and none newly wrong."""
        b = self.body
        if raw != self._raw:
            self._raw, self._odd = raw, b.loop
        if b.coins < 10 or raw >= b.coins - 1:
            return raw
        due = (b.coins, b.coins - 5, b.coins - 10) if 0 <= b.loop - b.spent <= 120 else (b.coins,)
        fits = lambda x: any(0 <= x - e <= 3 for e in due)  # noqa: E731
        if fits(raw):
            b.spent = -999
        elif raw < 10:
            return next((raw + k for k in (40, 30, 20, 10) if fits(raw + k)), raw)
        elif b.loop - self._odd < 600:  # both digits are there, and one of them is wrong (19 read as 10)
            return b.coins
        return raw

    def know(self, numbers, fresh: bool) -> None:
        """Power, coins and temperature as they are known from the screen. ``fresh``: the newest picture shows the coins, so that is what there is."""
        b = self.body
        self.power, b.temp = float(numbers[0]), float(numbers[2])
        # When the screen shows 0 the lights go out half a second later (#1125). Whoever took the 0 for the end let go of all his doors under a rising screen, with Rockstar
        # Chica behind the left one (259.5 s at 20, session 109)
        self._zero = b.loop if numbers[0] > 0 or b.loop < self._zero else self._zero
        b.dark = numbers[0] <= 0 and b.loop - self._zero >= 28
        read = self._coins(int(numbers[1]))
        if b.coin == 0 and read <= b.coins - 8 and b.loop - b.pressed.get("buy", -9999) < 600:  # ten coins are gone, and he had aimed at the Death Coin
            b.coin = 1
        if read != self._read or fresh and b.loop - self._paid > 25:
            if b.loop - self._paid > 12 or read >= b.coins:
                b.coins = read
        self._read = read

    def notice(self, seen, heard, helpy: bool, ghost: int, box: float) -> UCNSnapshot:
        """The eyes' and ears' cues of this moment (observation slots): who is there to be clicked, where Nightmarionne is, what covers the screen.
        ``helpy``: he is known to sit there; ``ghost``: loops left of Phantom Freddy's scare; ``box``: the music box as counted. -> the reading with that."""
        there = [name for name, on in (("helpy", helpy or seen[89] > 0.5), ("baby", seen[99] > 0.5), ("freddy", seen[90] > 0.5),
                                       ("call", seen[101] > 0.5), ("nbb", seen[87] > 0.5), ("bonnet", heard[108] > 0.5 or seen[108] > 0.5)) if on]  # (Bonnet: seen though nobody heard him, perception/bonnet.py)
        if "call" in there:
            self.body.phone.rings(self.body.loop, self.body.ai)
        if self.eyes.button is None:
            self._button = 0
        else:
            self._button = self._button + 1 if self._spot is not None and max(abs(p - q) for p, q in zip(self._spot, self.eyes.button)) < 20 else 0
            if self._button >= 3:  # (the same place in some pictures: a flash can look like it in one)
                self.body.phone.seen(*self.eyes.button)
        self._spot = self.eyes.button
        # Funtime Chica comes on the 35 s ticks (from AI 30 on every time) and her flash covers the screen for FTC_BLIND_FRAMES; she herself stays for 200-500 loops,
        # and that was taken for the flash: blind for 14 % of every night, calls that rang behind it were never muted (2026-12-27)
        self.ghost, self.box = ghost > 20, box
        self.body.box_out = box <= 0.0  # (public memory counts it: to the loop on 10 of the 11 nights on which it ran out, 28 late on the other, sessions 112 to 115)
        self.flash = (seen[97] > 0.5 or self.body.ai >= 30) and self.body.loop >= 2100 and 1 <= self.body.loop % 2100 <= FTC_BLIND_FRAMES
        # Whoever has just been paid or shocked is gone before the eyes notice it. (Rockstar Freddy was paid at once and then clicked for a second more; each
        # of those ways led over Nightmarionne, who ended the night at 90 s, 2026-12-27.) If he is still there after that, the click did nothing
        b = self.body
        b.there = self.there = tuple(k for k in there if b.loop - b.done.get(k, -9999) > AGAIN)
        # (he shows through the mask and through a scare that fades, too; only that he isn't seen says nothing then)
        b.startled(bool(seen[83] > 0.5))
        since = b.loop - b.scared
        covered = b.mask != OPEN or since <= SCARED or self.ghost or self.flash
        b.chica(bool(seen[78] > 0.5), b.screen == DOWN and not covered and b.loop - b.lowered_at > MON_FLIP_FRAMES + 8)
        b.fishing(bool(seen[88] > 0.5), not (seen[96] > 0.5 or since <= SCARED or self.ghost or self.flash))
        # The eyes are a few loops late: right behind a raise they still show the screen, and he was thought to have faded while the pointer went over him in
        # every raise of the coin chain (killed at 24.7 s, 2026-12-27)
        if b.screen == DOWN and since > 40 and b.loop - b.lowered_at > MON_FLIP_FRAMES + 8 and not b.black:  # (in a black picture he can't be seen, which doesn't mean that he isn't there)
            b.him.see(float(seen[86]), covered)
        place = b.him.place
        self.face = (place, max(float(seen[86]), 0.1 if place else 0.0))  # (a scare hides him, but not from who remembers)
        if any(k in self.did for k in ("reset", "bought", "helpy", "paid")):
            self._paid = b.loop
        self.did.clear()
        self.others = int(heard[102] > 0.5 or seen[101] > 0.5) + int(seen[81] > 0.5) + 3 * int(seen[110] > 0.5)  # a call, Phantom Mangle, Lolbit
        return self.snapshot(step=False)

    def _look(self) -> None:
        present, answers, clear = self.eyes.own
        if present <= self._picture or self._begin is None:
            return
        self._picture, self.body.office = present, self.eyes.office
        loop = int(round((present - self._begin) * FPS))
        for f in self.body.look(loop, answers, clear and not self.ghost and not self.flash):
            self.fixes.append((self.body.loop, f))
            print(f"\n[OWN] loop {self.body.loop}: {f}", flush=True)
        at, pan, margin = self.eyes.pan
        said = [self.body.dark_air(loop, self.eyes.digits)]
        if self.sharp:
            (x, sure), when = answers["pan"], (present - self._begin) * FPS
            fits = clear and sure > 0.97 and x > 450.0
            said.append(self.body.measured(when, x, 2.0 * PAN_MARGIN) if fits else "")
        if at > self._panned:
            self._panned = at
            at = (at - self._begin) * FPS
            said += [self.body.measured(at, pan, margin), self.body.sign_seen(int(round(at)), self.eyes.sign if clear and not self.ghost and not self.flash else 0)]  # (Funtime Chica's yellow skirt lies
            # over its place by the right door: taken for the sign at 2116 and 10518, 77 and 70, session 113, for the rest of both nights)
            if self.eyes.face and self.body.screen == DOWN and self.body.loop - self.body.lowered_at > MON_FLIP_FRAMES + 8:
                self.body.him.shown(self.eyes.face)
        for f in filter(None, said):
            self.fixes.append((self.body.loop, f))
            print(f"\n[OWN] loop {self.body.loop}: {f}", flush=True)

    def snapshot(self, step: bool = True) -> UCNSnapshot:
        t = time.perf_counter()
        t0 = self._night()
        if t0 is None:
            self._begin = None
            return UCNSnapshot(t_wall=time.time(), frame_key=0, scroll_x=0, t_read=t)
        with self._lock:
            if step:
                self._advance(t0)
                self._look()
            b = self.body
            stands = b.raised_at > 0 and not b.laid if b.ai > 40 else "nbb" in self.there
            s = b.snapshot(t, self.power, self.box, self.others, self.face, stands, self.ghost, self.flash, self.there, None if "call" not in self.there else snap(*self.eyes.button) if self.eyes.button is not None else b.phone.at())
        s.read_ms = (time.perf_counter() - t) * 1000.0
        return s

    # ---- quick looks from other threads ----------------------------------------------------------------------------------------------------------
    def value_address(self, name: str, idx: int) -> Optional[str]:
        return name

    def quick_value(self, name: str) -> Optional[Tuple[int, float]]:
        t0 = self._night()
        if t0 is None:
            return None
        with self._lock:
            self._advance(t0)
            if name != "Active 15":
                return self.body.loop, float(self.body.air)
            # For the S that has to be read in one certain loop: a loop counts here only when the game has surely read its inputs for it
            loop = int(math.floor((time.perf_counter() - t0) * FPS - 0.05))
            return loop, float(next((p[1] for p in reversed(self.body.past) if p[0] <= loop), 0))

    def scroll_x(self) -> Optional[int]:
        t0 = self._night()
        if t0 is None:
            return None
        with self._lock:
            self._advance(t0)
            return int(self.body.pan)
