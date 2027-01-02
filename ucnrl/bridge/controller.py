"""Win32 SendInput controller with smooth curved Bezier mouse movement and instant 60 Hz keyboard reflexes.

Safety:
  - Default `dry_run=True` logs actions without sending any OS events.
  - Hardware kill-switch: pressing `F8` (or moving cursor to top-left corner `(0..6, 0..6)`)
    immediately releases all held keys/buttons and halts control.
"""

from __future__ import annotations

import collections
import ctypes
import heapq
import math
import threading
import time
from ctypes import wintypes
from typing import Callable, Dict, List, Optional, Tuple

import numpy as np

from ucnrl.bridge.coords import GAME_TO_BASE, OFFICE_WORLD_POINTS, game_to_screen, on_nightmarionne, parking_spot
from ucnrl.bridge.own import CAMS, MONITOR_BAR, RESET
from ucnrl.sim.constants import (
    DOOR_CLOSE_FRAMES,
    DOOR_OPEN_FRAMES,
    FPS,
    TOOL_KEY_COOLDOWN,
    MACT_SYS_CAMS,
    MACT_BUY_DEATH_COIN,
    MACT_BUY_PLUSH_BABY,
    MACT_BUY_PLUSH_NBONNIE,
    MACT_BUY_PLUSH_NMANGLE,
    MACT_CAM_1,
    MACT_CAM_8,
    MACT_CHANGE_MUSIC,
    MACT_CLICK_GUITAR,
    MACT_COLLECT_COINS,
    MACT_DUCT_CLOSE_L,
    MACT_DUCT_CLOSE_R,
    MACT_DUCT_LURE_L,
    MACT_DUCT_LURE_R,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_SYS_DUCTS,
    MACT_SYS_VENTS,
    MACT_TF_DOOR_0,
    MACT_TF_DOOR_2,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_VENT_SNARE_0,
    MACT_VENT_SNARE_2,
    MACT_WIND_MUSIC_BOX,
    MACT_ZERO_FLIP,
    MACT_CAM_2,
    MACT_CAM_5,
    MACT_CAM_6,
    MACT_CAM_7,
    NBB_HIT_LIE,
    NM_AWAY_FRAMES,
    NM_RIGHT_ABOVE,
    OPENING_LOOPS,
    SAFE_PAN,
    SAFE_WORLD,
    PAN_SPEED,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_CLICK_PARROT,
    OFF_DISMISS_EL_CHIP,
    OFF_LOOK_LEFT,
    OFF_LOOK_RIGHT,
    OFF_MUTE_PHONE,
    OFF_NOOP,
    OFF_OMC_CATCH,
    OFF_PAY_ROCKSTAR_FREDDY,
    OFF_SHOCK_SCRAP_BABY,
    OFF_TOGGLE_WET_FLOOR,
    OFF_TYPE_LOL,
)

DOUBLE_CLICK_S = 0.6  # (Windows: 0.5)
# Where on a button a click counts for sure: left, top, right, bottom in 1280x720
BUTTONS: Dict[str, Tuple[float, float, float, float]] = {f"CAM_{k}": ((x - 30) / 1.5, (y - 18) / 1.5, (x + 30) / 1.5, (y + 18) / 1.5) for k, (x, y) in CAMS.items()}
FLIP = ((MONITOR_BAR[0] - 15) / 1.5, (MONITOR_BAR[1] - 12) / 1.5, (MONITOR_BAR[2] + 15) / 1.5)  # the monitor's bar with some room: left, top, right; it goes down to the edge
LIGHT_S = 1.0 / 60.0  # the light stays on for one look of the game at least: eight of 65 that were on for one step fell between two of them (AI 20, session 101). Not for two: the
# view turns 40 px in each, and the second one found a slumped Nightmare BB (32, 40 s, session 102)
BUTTONS["RESET_VENT"] = ((RESET[0] + 14) / 1.5, (RESET[1] + 8) / 1.5, (RESET[2] - 14) / 1.5, (RESET[3] - 8) / 1.5)

SHOP_TARGETS: Dict[int, str] = {
    MACT_BUY_PLUSH_NBONNIE: "BUY_PL_NBONNIE",
    MACT_BUY_PLUSH_BABY: "BUY_PL_BABY",
    MACT_BUY_PLUSH_NMANGLE: "BUY_PL_NMANGLE",
}

user32 = ctypes.windll.user32

INPUT_MOUSE = 0
INPUT_KEYBOARD = 1

MOUSEEVENTF_MOVE = 0x0001
MOUSEEVENTF_LEFTDOWN = 0x0002
MOUSEEVENTF_LEFTUP = 0x0004
MOUSEEVENTF_ABSOLUTE = 0x8000
MOUSEEVENTF_VIRTUALDESK = 0x4000

KEYEVENTF_KEYUP = 0x0002
KEYEVENTF_SCANCODE = 0x0008

SM_XVIRTUALSCREEN = 76
SM_YVIRTUALSCREEN = 77
SM_CXVIRTUALSCREEN = 78
SM_CYVIRTUALSCREEN = 79

VK_F6 = 0x75
VK_F7 = 0x76
VK_F8 = 0x77
VK_ESCAPE = 0x1B

# DirectInput / hardware scan codes (Clickteam Fusion 2.5 reads hardware scan codes reliably)
SCANCODES: Dict[str, int] = {
    "1": 0x02,
    "2": 0x03,
    "3": 0x04,
    "4": 0x05,
    "5": 0x06,
    "6": 0x07,
    "W": 0x11,
    "O": 0x18,
    "ENTER": 0x1C,
    "A": 0x1E,
    "S": 0x1F,
    "D": 0x20,
    "F": 0x21,
    "L": 0x26,
    "Z": 0x2C,
    "X": 0x2D,
    "C": 0x2E,
    "SPACE": 0x39,
}


KEY_NAMES: Dict[int, str] = {v: k for k, v in SCANCODES.items()}


class MOUSEINPUT(ctypes.Structure):
    _fields_ = [
        ("dx", wintypes.LONG),
        ("dy", wintypes.LONG),
        ("mouseData", wintypes.DWORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class KEYBDINPUT(ctypes.Structure):
    _fields_ = [
        ("wVk", wintypes.WORD),
        ("wScan", wintypes.WORD),
        ("dwFlags", wintypes.DWORD),
        ("time", wintypes.DWORD),
        ("dwExtraInfo", ctypes.POINTER(ctypes.c_ulong)),
    ]


class HARDWAREINPUT(ctypes.Structure):
    _fields_ = [
        ("uMsg", wintypes.DWORD),
        ("wParamL", wintypes.WORD),
        ("wParamH", wintypes.WORD),
    ]


class _INPUTUNION(ctypes.Union):
    _fields_ = [("mi", MOUSEINPUT), ("ki", KEYBDINPUT), ("hi", HARDWAREINPUT)]


class INPUT(ctypes.Structure):
    _fields_ = [("type", wintypes.DWORD), ("union", _INPUTUNION)]


class POINT(ctypes.Structure):
    _fields_ = [("x", wintypes.LONG), ("y", wintypes.LONG)]


def is_vk_pressed(vk: int) -> bool:
    return bool(user32.GetAsyncKeyState(vk) & 0x8000)


def get_cursor_pos() -> Tuple[int, int]:
    pt = POINT()
    user32.GetCursorPos(ctypes.byref(pt))
    return int(pt.x), int(pt.y)


# Window that must be in front for input to go out (0 = no check). Without it, an unattended run whose game loses focus
# would type the policy's keys into whatever window came to the front.
_focus_hwnd = 0


def set_focus_guard(hwnd: int) -> None:
    """Send keys, clicks and pointer moves only while ``hwnd`` is the foreground window; releases always go out."""
    global _focus_hwnd
    _focus_hwnd = int(hwnd)


QUIET: Optional[Callable[[], bool]] = None  # says that nothing may be pressed now (own.OwnReader.quiet): the night is over, and the next one would take the key


def _input_allowed() -> bool:
    return (not _focus_hwnd or user32.GetForegroundWindow() == _focus_hwnd) and not (QUIET is not None and QUIET())


STEADY: Optional[Callable[[str], None]] = None  # called with the key right before it or a button goes down or up: waits until it is clear which game loop will read it
TAP: Optional[Callable] = None  # told of every input that goes out (own.OwnReader.sent): a player without game memory follows his own switches by them


def _send_key_scan(scancode: int, down: bool) -> None:
    if down and not _input_allowed():
        return
    if STEADY is not None:
        STEADY(KEY_NAMES.get(scancode, "") if down else "")
    if TAP is not None:
        TAP("key", KEY_NAMES.get(scancode, ""), down)
    flags = KEYEVENTF_SCANCODE | (0 if down else KEYEVENTF_KEYUP)
    inp = INPUT(type=INPUT_KEYBOARD)
    inp.union.ki = KEYBDINPUT(wVk=0, wScan=scancode, dwFlags=flags, time=0, dwExtraInfo=None)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


KEY_HOLD_S = 0.025  # > one 60 FPS frame, so the game's per-frame key poll always sees the press
S_AFTER_CLICK_S = 0.018  # an S in the same game loop as an early click took the screen away under it (14 of 105 resets lost)
CLICK_DUE_S, CLICK_FIRST_S = 0.035, 0.014  # a click chosen so long ago is due; S waits so long for it at most
LEAVE_AFTER_S_S = 0.160  # the screen is there 0.225 s after S, and the way to a button takes 0.045
FLIP_LOOPS = 13  # from the first game loop of the flip-up to the one in which it ends (830 of 867 recorded, 45 of 45 timed)
RESET_SEEN_S = 0.034  # two game loops: a click on Reset Ventilation has worked by then, or never will
LOWERED_S = 0.15  # after an S sent with a click: the screen is on its way down, another S would do nothing (12 frames)
MASK_DWELL_S = 0.035  # two game frames on the mask bar: the hover is seen at least once
MASK_LOCK_S = 0.158  # from reaching the bar: its animation (9 frames) must end before the next visit sets out
LOCK_MARGIN_FRAMES = 2  # the game starts its lock one frame after the press; one more so the next press isn't ignored


class _KeyTapper:
    """Presses each key on its own timeline, so no press ever waits for another key.

    The key goes down inside ``tap`` itself; a helper thread lets it go after the hold. (Pressing in batches made the monitor
    key wait up to 45 ms behind a door key.) Only a second press of the *same* key waits, until the first was released for
    ``release_gap_s``, so two toggles never merge into one.
    """

    def __init__(self, release_gap_s: float = 0.02) -> None:
        self.release_gap_s = release_gap_s
        self._events: List[Tuple[float, int, int, bool]] = []  # (time, order, scancode, down)
        self._free: Dict[int, float] = {}
        self._n = 0
        self._cv = threading.Condition()
        threading.Thread(target=self._run, daemon=True, name="key-tapper").start()

    def _push(self, t: float, scancode: int, down: bool) -> None:
        self._n += 1
        heapq.heappush(self._events, (t, self._n, scancode, down))

    def tap(self, scancode: int, hold_s: float, not_before: float = 0.0) -> None:
        with self._cv:
            now = time.perf_counter()
            start = max(now, not_before, self._free.get(scancode, 0.0))
            if start <= now:
                _send_key_scan(scancode, down=True)
            else:
                self._push(start, scancode, True)
            self._push(start + hold_s, scancode, False)
            self._free[scancode] = start + hold_s + self.release_gap_s
            self._cv.notify()

    def release_later(self, scancode: int, hold_s: float) -> None:
        """For a key that was pressed elsewhere (``_send_click_and_key``)."""
        with self._cv:
            end = time.perf_counter() + hold_s
            self._push(end, scancode, False)
            self._free[scancode] = end + self.release_gap_s
            self._cv.notify()

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._events:
                    self._cv.wait()
                now = time.perf_counter()
                while self._events and self._events[0][0] <= now:
                    _, _, scancode, down = heapq.heappop(self._events)
                    _send_key_scan(scancode, down=down)
                wait = self._events[0][0] - now if self._events else 0.0
            if wait > 0:
                time.sleep(min(wait, 0.004))  # short naps: a key tapped meanwhile may be due earlier


def _send_mouse_abs(sx: int, sy: int, extra_flags: int = 0) -> None:
    if not _input_allowed():
        if extra_flags & MOUSEEVENTF_LEFTUP:  # let go of the button without moving the pointer
            inp = INPUT(type=INPUT_MOUSE)
            inp.union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTUP, time=0, dwExtraInfo=None)
            user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))
        return
    if STEADY is not None and extra_flags & MOUSEEVENTF_LEFTDOWN:
        STEADY("")
    if TAP is not None:
        TAP("move", sx, sy)
        if extra_flags & MOUSEEVENTF_LEFTDOWN:
            TAP("click")
    vx = user32.GetSystemMetrics(SM_XVIRTUALSCREEN)
    vy = user32.GetSystemMetrics(SM_YVIRTUALSCREEN)
    vw = max(1, user32.GetSystemMetrics(SM_CXVIRTUALSCREEN) - 1)
    vh = max(1, user32.GetSystemMetrics(SM_CYVIRTUALSCREEN) - 1)
    ax = int(round((sx - vx) * 65535.0 / vw))
    ay = int(round((sy - vy) * 65535.0 / vh))
    ax = max(0, min(65535, ax))
    ay = max(0, min(65535, ay))
    flags = MOUSEEVENTF_MOVE | MOUSEEVENTF_ABSOLUTE | MOUSEEVENTF_VIRTUALDESK | extra_flags
    inp = INPUT(type=INPUT_MOUSE)
    inp.union.mi = MOUSEINPUT(dx=ax, dy=ay, mouseData=0, dwFlags=flags, time=0, dwExtraInfo=None)
    user32.SendInput(1, ctypes.byref(inp), ctypes.sizeof(INPUT))


def _send_click_and_key(scancode: int) -> None:
    """Button down where the pointer is, then a key, in one call: nothing gets between them. The game takes the click at once and
    the key in its next loop, so the screen is up for one loop and the click still counts (44 of 44 live, 2026-12-23)."""
    if not _input_allowed():
        return
    if STEADY is not None:
        STEADY("")
    if TAP is not None:
        TAP("click")
        TAP("key", KEY_NAMES.get(scancode, ""), True)
    two = (INPUT * 2)()
    two[0].type = INPUT_MOUSE
    two[0].union.mi = MOUSEINPUT(dx=0, dy=0, mouseData=0, dwFlags=MOUSEEVENTF_LEFTDOWN, time=0, dwExtraInfo=None)
    two[1].type = INPUT_KEYBOARD
    two[1].union.ki = KEYBDINPUT(wVk=0, wScan=scancode, dwFlags=KEYEVENTF_SCANCODE, time=0, dwExtraInfo=None)
    user32.SendInput(2, two, ctypes.sizeof(INPUT))


class FlipTimer(threading.Thread):
    """Sends the S that the game reads in the very loop in which the flip-up ends (SimConfig.early_clicks 3): the screen turns
    around without ever counting as up. A press takes effect in the next loop, so it has to go out one loop earlier; 36 of 36
    did on 2026-12-24. The control loop is too slow for that, so a thread watches the game's loop counter during every raise.

    ``read``: () -> (game loop, "Active 15".A) or None; ``click_waits``: a click is waiting for the screen and takes S with it.
    """

    def __init__(self, read: Callable[[], Optional[Tuple[int, float]]], send: Callable[[], None],
                 click_waits: Callable[[], bool] = lambda: False) -> None:
        super().__init__(daemon=True, name="ucn-flip")
        self.read, self.send, self.click_waits = read, send, click_waits
        self.armed, self.after = False, False
        self.ahead: Optional[Callable[[], None]] = None  # an S that waits for the lowered screen
        self.sent: collections.deque = collections.deque(maxlen=64)  # loops after the flip began, for the log
        self._go = threading.Event()

    def raised(self) -> None:
        """S was just sent to raise the screen."""
        self.armed = False
        self._go.set()

    def lower(self, after: bool = False) -> None:
        """``after``: in the first loop of the raised screen, so that it was up for one; else as the flip-up ends."""
        self.armed, self.after = True, after

    def raise_ahead(self, send: Callable[[], None]) -> None:
        """The screen goes down and the next S is given already (SimConfig.fall_acts): it goes out in the first loop of the lowered screen, so that
        the game reads it in the second, the first one in which it sends Golden Freddy away."""
        if self.ahead is None:
            self.ahead, self.armed = send, False
            self._go.set()

    def _raise(self) -> None:
        end = time.perf_counter() + 0.4
        while time.perf_counter() < end and self.ahead is not None:
            now = self.read()
            if now is None:
                time.sleep(0.0005)
                continue
            if now[1] in (1, 2):
                break
            if now[1] == 0:
                self.ahead()
                break
            time.sleep(0.0003)
        self.ahead = None

    def run(self) -> None:
        while True:
            self._go.wait()
            self._go.clear()
            try:
                if self.ahead is not None:
                    self._raise()
                self._watch()
            except Exception as e:  # noqa: BLE001 (the game may close in the middle of a read)
                print(f"\n[FLIP] {e}")

    def _watch(self) -> None:
        begin, seen, end = None, None, time.perf_counter() + 0.6
        while time.perf_counter() < end and not self._go.is_set():
            now = self.read()
            if now is None:  # (the game is just changing its objects)
                time.sleep(0.0005)
                continue
            loop, a = now
            if a == 1 and begin is None:
                # (if this thread slept through a loop, the flip began in that one: S had been out for long. 1 of 60 came a loop late, which is death at 50/70)
                begin = loop if seen is None else min(loop, seen + 1)
            elif a == 3 or (a == 0 and begin is not None) or (begin is None and time.perf_counter() > end - 0.4):
                return
            seen = loop
            if self.armed and begin is not None and not self.click_waits() and (a == 2 or (not self.after and loop - begin == FLIP_LOOPS - 1)):
                self.send()  # with a == 2: a raise of one loop, or it was chosen too late
                self.sent.append(loop - begin)
                return
            time.sleep(0.0003)


# Desk clicks on something that comes and goes -> its click target
SIGHT_CLICKS: Dict[int, str] = {OFF_CLICK_HELPY: "HELPY", OFF_SHOCK_SCRAP_BABY: "SHOCK_BTN", OFF_CLICK_BONNET: "BONNET_CENTER",
                                OFF_PAY_ROCKSTAR_FREDDY: "PAY_RF", OFF_MUTE_PHONE: "MUTE_CALL"}


def view_speed(u: float) -> float:
    """How far the view turns in a loop with the pointer at this column of a 1280x720 picture."""
    return (10.0 * (u > 723.3) + 15.0 * (u > 990.0) + 15.0 * (u > 1130.0)) - (10.0 * (u < 554.0) + 15.0 * (u < 302.7) + 15.0 * (u < 156.0))


# Where the pointer can rest without turning the view (#5-#10), above the mask's bar and the monitor's: columns and rows of the 1920x1080 picture
STAY = (2.0, 0.01)  # it stays where it is up to so many times the risk of the best spot, and so much on top (with 1.3 four times as many trips; with 3 it stays on him)
REST_GRID = np.array([(x, y) for y in range(40, 951, 26) for x in range(848, 1073, 32)], float)
VIEW_NEAR = 14.0  # px
VIEW_LEFT_U, VIEW_RIGHT_U = (430.0, 230.0, 60.0), (856.0, 1060.0, 1220.0)  # in the zones that turn the view by 10, 25 and 40 px a loop (#5-#10)
VIEW_V = (40.0, 130.0, 220.0, 310.0, 400.0, 490.0, 580.0)


class SmoothSendInputController:
    """Translates 10-head UCNRL policy actions into real UCN keyboard + smooth Bezier mouse input."""

    def __init__(
        self,
        points: Dict[str, Tuple[int, int]],
        content_rect: Tuple[int, int, int, int],
        dry_run: bool = True,
        glide_ms: float = 40.0,
        trust_mask: bool = False,
        rest_near_mask: bool = False,
    ) -> None:
        # True: the mask follows the policy alone. False: it is also taken off after 3.2 s without a visible reason, a
        # crutch for policies trained where wearing it cost nothing
        self.trust_mask = trust_mask
        self.rest_near_mask = rest_near_mask  # the pointer waits just above the mask bar (SimConfig.mask_pointer == 2)
        self._nm_there_ts = 0.0  # last time Nightmarionne was visible
        self.nm_risk: Optional[Callable[[], Dict[int, float]]] = None  # own.Whereabouts.risk, for a player without game memory
        self.level = 0  # the highest AI level of the night, set by the player
        self.loop = 10 ** 6  # game loop of the night, set by the player (constants.OPENING_LOOPS)
        self.points = points
        self.content_rect = content_rect
        self.dry_run = dry_run
        self._mon_key_ts = 0.0  # last S sent by the control loop (apply_monitor_key)
        self._early_click_ts = 0.0  # last click that waited for the screen to arrive
        self._click_ts = 0.0  # last click of any kind
        self._click_at = (-99.0, -99.0)  # and where
        self.reset_failed = False  # the last click on Reset Ventilation brought no air
        self._flying: Optional[float] = None  # when the click was chosen whose pointer is on its way over the desk
        self.lower_behind_click = False  # the waiting click takes the screen down again (SimConfig.early_clicks 2)
        self._lowered_ts = -1.0  # when that last happened
        self._raised_ts = -1.0  # last S that ``FlipTimer`` sent for the lowered screen
        self.fall_acts = False  # SimConfig.fall_acts: a click on Helpy counts while the screen moves, and the Death Coin can be aimed at early
        self.air: Optional[Callable[[], Optional[float]]] = None  # reads the ventilation, 0-500; set by the player
        self.air_out = False  # it is at 0: the game ignores S and the mask bar (#93, #97, #606, #609) until it is reset
        self.flips: Optional[FlipTimer] = None  # set by the player for policies trained with early_clicks 3
        self._click_guard: Optional[Callable[[], bool]] = None
        # monitor-button clicks actually sent (guard passed) on a raised screen: controller state for public memory v4
        self._cur_mon_click: Optional[int] = None
        self._wait_up: Optional[Callable[[], str]] = None
        self.landed_clicks: collections.deque = collections.deque(maxlen=16)
        self.glide_sec = max(0.015, glide_ms / 1000.0)

        # Tracked game toggle state so we only fire diffs (never spam toggle keys!)
        self.left_door = False
        self.right_door = False
        self.front_vent = False
        self.side_vent = False
        self.fan = True
        self.tool = 0
        self.mask = False
        self.flashlight = False
        self._views: collections.deque = collections.deque(maxlen=4)  # the view in the last loops on the desk
        self.mon_up = False
        self.wet_side = 0

        # Smooth cursor state (game 1280x720 coords)
        self.scroll_px = 0.0  # office pan in game px, as of the last action
        self.nm_face = 0  # where Nightmarionne is visible right now (1-4, 0 = nowhere)
        self.cur_u, self.cur_v = self._park("rest")
        self.last_action_desc = "IDLE"
        self._lock = threading.Lock()
        self._moving = False
        self._killed = False
        self._holding_lmb = False

        # Non-blocking natural office pan state machine (centers desk + glances right for BB/JJ side vent)
        self._pan_mode = "CENTER"
        self._pan_mode_since = 0.0
        self._last_glance_ts = 0.0
        self._last_mouse_act_ts = 0.0
        self._prev_mon_up = False
        self._glance_hold_until = 0.0
        self._mask_lock_until = 0.0
        self.mask_moving = False  # the pointer is on its way to the mask bar or back
        self._mask_on_since = 0.0
        self._last_skip_ts = 0.0
        self._tapper: Optional[_KeyTapper] = None
        self._key_ready: Dict[str, float] = {}  # toggle -> when the game accepts its key again
        self._c_down = False
        self._light_ts = 0.0  # when Z last went down
        self.view_goal: Optional[float] = None  # pan (game px) to which the view is to be turned (``_turn_view``), set by the player up to AI 40
        self.aimless: collections.Counter = collections.Counter()  # clicks that were chosen while nobody knew where to: target -> steps

    def reset_state(self) -> None:
        self.release_all()
        if not self.dry_run:  # a player that was killed in the middle of a night leaves keys down, and their next press does nothing (2026-12-26)
            for sc in set(SCANCODES.values()):
                _send_key_scan(sc, down=False)
        self.left_door = False
        self.right_door = False
        self.front_vent = False
        self.side_vent = False
        self.fan = True
        self.tool = 0
        self.mask = False
        self.flashlight = False
        self.mon_up = False
        self.wet_side = 0
        self._killed = False
        now = time.perf_counter()
        self._pan_mode = "CENTER"
        self._pan_mode_since = now
        self._last_glance_ts = now
        self._last_mouse_act_ts = 0.0
        self._prev_mon_up = False
        self._glance_hold_until = 0.0
        self._mask_lock_until = 0.0
        self._mask_on_since = 0.0
        self._last_skip_ts = 0.0
        self._key_ready = {}
        self._c_down = False

    def check_kill_switch(self) -> bool:
        if is_vk_pressed(VK_F8):
            self._killed = True
            self.release_all()
            return True
        if not self.dry_run:
            cx, cy = get_cursor_pos()
            if cx <= 5 and cy <= 5:
                self._killed = True
                self.release_all()
                return True
        return self._killed

    def release_all(self) -> None:
        if not self.dry_run:
            if self.flashlight:
                _send_key_scan(SCANCODES["Z"], down=False)
            if self._c_down:
                _send_key_scan(SCANCODES["C"], down=False)
            if self._holding_lmb:
                sx, sy = game_to_screen(self.cur_u, self.cur_v, self.content_rect)
                _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTUP)
        self.flashlight = self._c_down = False
        self._holding_lmb = False

    def _tap_key(self, key: str, hold_s: float = 0.014) -> None:
        if self.dry_run or self._killed:
            return
        sc = SCANCODES[key]
        _send_key_scan(sc, down=True)
        time.sleep(hold_s)
        _send_key_scan(sc, down=False)

    def _tap_key_async(self, key: str, hold_s: float = KEY_HOLD_S, not_before: float = 0.0) -> None:
        if self.dry_run or self._killed:
            return
        if self._tapper is None:
            self._tapper = _KeyTapper()
        self._tapper.tap(SCANCODES[key], hold_s, not_before)

    def _apply_key_toggles(self, act: List[int], tap: Callable[[str], None]) -> List[str]:
        """Send the keys whose toggle differs from the policy's wish. While the game ignores a key (door animations, tool
        cooldown) nothing is sent and the wish is looked at again next tick, as in the sims; pressing anyway would lose the
        press and leave the door wrong until the 0.3 s resync."""
        notes: List[str] = []
        now = time.perf_counter()
        for head, field, key, label in ((0, "left_door", "A", "LD"), (1, "right_door", "D", "RD"),
                                        (2, "front_vent", "W", "FV"), (3, "side_vent", "F", "SV"),
                                        (4, "fan", "SPACE", "FAN")):
            want = bool(act[head])
            if want != getattr(self, field) and now >= self._key_ready.get(field, 0.0):
                tap(key)
                setattr(self, field, want)
                lock = (DOOR_CLOSE_FRAMES if want else DOOR_OPEN_FRAMES)[head] if head < 4 else 1
                self._key_ready[field] = time.perf_counter() + (lock + LOCK_MARGIN_FRAMES) / FPS  # (from when it went out, not from when it was chosen: see the tools)
                notes.append(f"{label}={'1' if want else '0'}")
        want_tool = int(act[5])
        if want_tool != self.tool and now >= self._key_ready.get("tool", 0.0):
            tap("X" if want_tool == 0 else str(want_tool))
            self.tool = want_tool
            # A stall of 20 loops between choice and press, once in 14,500 presses: the next tool came 3 loops behind it, the game ignored that, and the music box ran out (session 125)
            self._key_ready["tool"] = time.perf_counter() + (TOOL_KEY_COOLDOWN + LOCK_MARGIN_FRAMES) / FPS
            notes.append(f"TOOL={want_tool}")
        return notes

    def apply_monitor_key(self, act: List[int], hold_s: float = KEY_HOLD_S, rising: bool = False, falling: bool = False) -> List[str]:
        """The monitor toggle (S) sent at once from the control loop, like the doors: S is a keyboard key in the game,
        so it must not queue behind a mouse glide on the input thread (the sims apply it instantly). A click whose glide
        is still running when S goes out is skipped (see ``_click_guard``), as the sims ignore a click that lands
        after the screen state changed. ``rising``: the screen is still on its way up, so S goes out with the click that waits for
        it (the sims' ``early_clicks`` 2), without one as soon as the screen is there (``fall_acts``) or, as MACT_ZERO_FLIP, when the flip-up ends (3)."""
        if self.check_kill_switch() or int(act[9]) not in (MACT_TOGGLE_MON, MACT_ZERO_FLIP):
            return []
        if rising:
            self.lower_behind_click = True
            if self.flips is not None:
                self.flips.lower(after=int(act[9]) == MACT_TOGGLE_MON)
            return ["MON[S at the top]"]
        if int(act[9]) == MACT_ZERO_FLIP:
            return []
        if falling:
            if self.flips is not None:
                self.flips.raise_ahead(self.raise_now)
            return ["MON[S ahead]"]
        if time.perf_counter() - self._lowered_ts < LOWERED_S or time.perf_counter() - self._raised_ts < 0.1:
            return []
        self.lower_behind_click = False
        # A click that is due this frame goes first, as in the sims, where it lands three frames after the choice. Here it takes a little longer, and an S
        # chosen in that frame cancelled it: a network that pressed S one frame before the script lost most of Helpy's coins (2026-12-26)
        t_end = time.perf_counter() + CLICK_FIRST_S
        while self._flying is not None and time.perf_counter() - self._flying > CLICK_DUE_S and time.perf_counter() < t_end:
            time.sleep(0.0005)
        self._hold_flashlight(False)  # Z also counts while the screen is up, and can light Nightmare BB there
        self._mon_key_ts = time.perf_counter()
        self._tap_key_async("S", hold_s, not_before=max(self._early_click_ts, self._click_ts) + S_AFTER_CLICK_S)
        return ["MON[S]"]

    def raise_now(self) -> None:
        """S this instant, for ``FlipTimer``."""
        if self.air_out or self.dry_run or self._killed:
            return
        self.lower_behind_click = False
        self._hold_flashlight(False)
        self._raised_ts = self._mon_key_ts = time.perf_counter()
        _send_key_scan(SCANCODES["S"], down=True)
        if self._tapper is None:
            self._tapper = _KeyTapper()
        self._tapper.release_later(SCANCODES["S"], KEY_HOLD_S)

    def lower_now(self) -> None:
        """S this instant, for ``FlipTimer``."""
        if self.air_out:
            return
        self._lowered_ts = self._mon_key_ts = time.perf_counter()
        if self.dry_run or self._killed:
            return
        _send_key_scan(SCANCODES["S"], down=True)
        if self._tapper is None:
            self._tapper = _KeyTapper()
        self._tapper.release_later(SCANCODES["S"], KEY_HOLD_S)

    def _hold_flashlight(self, on: bool) -> bool:
        if on == self.flashlight:
            return False
        if not self.dry_run and not self._killed:
            _send_key_scan(SCANCODES["Z"], down=on)
        self.flashlight = on
        if on:
            self._light_ts = time.perf_counter()
        return True

    def apply_flashlight(self, act: List[int], desk: bool, nbb_safe: bool, scroll_px: float) -> List[str]:
        """Hold or release Z right away. The light works with the mask on (#157), and what it hits depends on the office pan
        alone: the "light target" is fixed on the screen (#407, #411), Freddles and Phantom Freddy react at any pan. One wish
        is not followed: lighting a slumped Nightmare BB, which is death (#411) unless he has been laid down since the last raise
        (``nbb_safe``: that, or he stands). ``desk``: the screen is fully down (or going down, for a policy that knows); ``scroll_px``: the pan in game pixels, with room for a frame of turning at each side."""
        # (While the view still turns to where the light is meant for, it waits: the network is told where the view will come to rest, and at 380 on the way to 300 it met a
        # slumped Nightmare BB of whom the eyes had said for two loops that he stood: 227 s at 20, session 106)
        comes = self.view_goal is not None and abs(self.view_goal - scroll_px) > 25.0
        # (Up to AI 40 he may lie there whatever the eyes say, and the game goes by the view of the loop before: no light from 337 on, as public memory has it. All three nights
        # that ended so were lit at 340: 227, 217 and 53 s at 20, sessions 106 and 107)
        lies = 0 < self.level <= 40 and scroll_px > NBB_HIT_LIE[0][0] - 8.0
        # (And while the pointer turns the view towards him, it is up to 50 px further than reckoned: 269 for 345, with the light in the last loop of the turn, 119.2 s at 20, session 110.
        # Of 59 lights from 337 on in sessions 101 to 110 this stops half)
        turns = view_speed(self.cur_u) > 0.0
        # (Away from him the reckoning is a loop ahead, 40 px, and the game goes by the loop before: 295 for 370, 11.5 s at 20, session 111. So the farthest view of the last loops counts)
        if desk:
            self._views.append(scroll_px)
        else:
            self._views.clear()
        near_him = comes or lies or not nbb_safe and max(scroll_px + 32.0 * turns, *self._views, 0.0) > NBB_HIT_LIE[0][0] - PAN_SPEED
        want = bool(act[7]) and desk and int(act[9]) != MACT_TOGGLE_MON and not near_him
        if self.flashlight and not want and desk and not near_him and int(act[9]) != MACT_TOGGLE_MON:
            time.sleep(min(LIGHT_S, max(0.0, LIGHT_S - (time.perf_counter() - self._light_ts))))
        return [f"FL={'1' if want else '0'}"] if self._hold_flashlight(want) else []

    @staticmethod
    def _is_early_target(a_mon: int) -> bool:
        """The monitor buttons that can be aimed at during the flip-up: Reset Ventilation, and for the routine in sim/reflex.py (the
        action mask offers them to nobody else) CAM 02, CAM 05, CAM 06 and CAM 07. Sent with S, a camera changes only when the screen no longer
        counts as up (76 of 76 live, 2026-12-24)."""
        return a_mon in (MACT_RESET_VENT, MACT_CAM_2, MACT_CAM_5, MACT_CAM_6, MACT_CAM_7, MACT_BUY_DEATH_COIN, MACT_USE_DEATH_COIN)

    def drain_landed(self) -> List[int]:
        """Monitor-button actions whose click was actually sent since the last call (oldest first)."""
        out = []
        while self.landed_clicks:
            out.append(self.landed_clicks.popleft())
        return out

    def apply_keys(self, act: List[int]) -> List[str]:
        """Doors, vents, fan and tool toggles without blocking (presses run on a helper thread).

        Pair with ``apply_action(..., keys=False)`` (e.g. via :class:`AsyncInputRunner`) so the control
        loop keeps its 60 Hz rate while mouse glides run elsewhere.
        """
        if self.check_kill_switch():
            return ["KILLED (F8)"]
        return self._apply_key_toggles(act, self._tap_key_async) + self._catch(act)

    def _catch(self, act: List[int]) -> List[str]:
        """C for Old Man Consequences' fish: down in one game loop, up in the next. The control loop decides once per game loop, so the game reads the key once
        in each state and every second loop is a new press. Taps of 14 ms one behind the other left the key up for 4 ms: the game never saw it go up, and
        3 of 59 presses that came like that with the fish over the target caught him, against 85 of 89 after a pause (sessions 95 to 97)."""
        down = int(act[8]) == OFF_OMC_CATCH and not self._c_down
        if down == self._c_down or self._killed:
            return []
        self._c_down = down
        if not self.dry_run:
            _send_key_scan(SCANCODES["C"], down=down)
        return ["OMC[C]"] if down else []

    def _park(self, spot: str) -> Tuple[float, float]:
        """Where the pointer can stay at the current pan without lying on one of Nightmarionne's faces."""
        if spot == "rest":
            if self.fall_acts and self.level > max(40, NM_RIGHT_ABOVE) and (self.loop < OPENING_LOOPS or self.scroll_px < SAFE_PAN):
                # None of his places covers it, and it turns the view to where there is another such spot. (Up to AI 40 the view goes where the network asks for it, and only there:
                # in the simulator it has 8 frames of still view for its light on Nightmare BB, and with the pointer going back to the right edge by itself it had two: the light fell
                # at pan 235 instead of 284, and he ended 7 of 18 nights at 20, 2026-12-31)
                spot = "right"
            elif self.fall_acts and self.scroll_px >= SAFE_PAN:
                return (SAFE_WORLD[0] - self.scroll_px) * GAME_TO_BASE, SAFE_WORLD[1] * GAME_TO_BASE
            elif self.nm_risk is not None:
                return self._safest()
            elif self._near_mask():
                spot = "near"
        return parking_spot(spot, self.scroll_px, self.nm_face)

    def _safest(self) -> Tuple[float, float]:
        """For a player who only knows how likely Nightmarionne stands at each of his places: the resting spot he is least likely to stand at, near the mask
        bar if it makes no difference, and the present one if another is hardly better. Up to pan 400 there is none that is off all four places. With only the first five to choose
        from the pointer went to and fro between his places 1 and 4 for 140 loops: both filled up alike, nobody could tell which it was, and he killed (23.3 s at 20, session 107)."""
        pan, risk = self.scroll_px, self.nm_risk()
        first = np.array([(850, 950), (850, 40), (1066, 40), (1066, 592), (min(1080.0, max(836.0, 1512.0 - pan)), 240)], float)
        spots = np.concatenate([first, REST_GRID]) * GAME_TO_BASE
        u, v = spots[:, 0], spots[:, 1]
        cost = sum(w * np.mean([on_nightmarionne(z, u + d, v, pan * GAME_TO_BASE) for d in (-8.0, 0.0, 8.0)], axis=0) for z, w in risk.items())
        cost = cost + np.where(np.arange(len(spots)) < 5, 0.001, 0.003) * (np.arange(len(spots)) > 0)
        best = int(np.argmin(cost))
        far = np.hypot(u - self.cur_u, v - self.cur_v)
        here = int(np.argmin(far))
        k = here if far[here] < 40.0 and cost[here] <= STAY[0] * cost[best] + STAY[1] else best
        return float(u[k]), float(v[k])

    def _turn_view(self) -> bool:
        """One trip towards ``view_goal``; False if it is near enough. The view turns by 10, 25 or 40 px a loop, the farther out the pointer is, and it turns on the
        way there and back as well: a trip to the edge for 80 px made 180. So the pointer comes in zone by zone as the goal gets nearer."""
        if self.view_goal is None:
            return False
        off = self.view_goal - (self.scroll_px + 1.5 * view_speed(self.cur_u))  # where it will be when the pointer has left
        if abs(off) < VIEW_NEAR:
            return False
        k = 2 if abs(off) > 90.0 else 1 if abs(off) > 35.0 else 0  # (with a hand one or two loops late it is within 10 px of the goal 4 loops behind the last command)
        u = (VIEW_LEFT_U if off < 0 else VIEW_RIGHT_U)[k]
        risk, pan = self._him(), self.scroll_px * GAME_TO_BASE
        cost = [sum(w * float(on_nightmarionne(z, u, v, pan)) for z, w in risk.items()) + 0.0001 * abs(v - self.cur_v) for v in VIEW_V]
        v = VIEW_V[int(np.argmin(cost))]
        if math.hypot(self.cur_u - u, self.cur_v - v) > 12.0:
            self._leave_edge(u, v)
        return True

    def _leave_edge(self, u: float, v: float) -> None:
        """A glide, but one within the game loop when the view is to turn slower or to stand: on a slow way back it goes on turning."""
        usual = self.glide_sec
        if abs(view_speed(u)) < abs(view_speed(self.cur_u)):
            self.glide_sec = min(usual, 0.012)
        try:
            self._glide_uv(u, v)
        finally:
            self.glide_sec = usual

    def _near_mask(self) -> bool:
        """The pointer may wait above the mask bar: he hasn't been seen for a second (he may have moved on by then)."""
        return self.rest_near_mask and time.perf_counter() - self._nm_there_ts > NM_AWAY_FRAMES / 60.0

    def _resolve_target(
        self,
        target_key: str,
        office_scroll_x: int = 198,
        dynamic_targets: Optional[Dict[str, Tuple[int, int]]] = None,
        scroll_reader: Optional[Callable[[], int]] = None,
    ) -> Tuple[int, int]:
        """Resolve exact live 1280x720 target pixel, with closed-loop auto-pan if off-screen."""
        if dynamic_targets:
            if target_key in ("WET_FLOOR_L", "WET_FLOOR_R") and "WET_FLOOR_LIVE" in dynamic_targets:
                return dynamic_targets["WET_FLOOR_LIVE"]
            if target_key in dynamic_targets:
                return dynamic_targets[target_key]
        if target_key in OFFICE_WORLD_POINTS:
            wu, wv = OFFICE_WORLD_POINTS[target_key]
            cur_scroll = int(office_scroll_x)
            su = wu - cur_scroll
            # Closed-loop pan until target comes comfortably on-screen [95..1185] (max 0.38s)
            if not self.dry_run and (su < 95 or su > 1185):
                pan_key = "PAN_LEFT" if su < 95 else "PAN_RIGHT"
                pu, pv = self.points[pan_key]
                self._glide_uv(pu, pv, click=False)
                t_end = time.perf_counter() + 0.38
                while time.perf_counter() < t_end and not self.check_kill_switch():
                    time.sleep(0.016)
                    if scroll_reader is not None:
                        cur_scroll = int(scroll_reader())
                        su = wu - cur_scroll
                        if 110 <= su <= 1170:
                            break
                    elif time.perf_counter() >= t_end - 0.24:  # no reader: a short pan in the dark
                        break
            return max(25, min(1255, su)), wv
        return self.points[target_key]

    def _him(self) -> Dict[int, float]:
        """Nightmarionne's places to keep away from, the worst one with weight 1."""
        if self.nm_risk is None:
            return {self.nm_face: 1.0} if self.nm_face else {}
        risk = self.nm_risk()
        worst = max(risk.values())
        return {z: w / worst for z, w in risk.items() if w > 0.2 * worst}

    def _bend(self, su: float, sv: float, tu: float, tv: float, dist: float) -> Tuple[float, float]:
        """The point that a flick's curve is drawn towards. While Nightmarionne is to be seen, the curve that lies on him for the shortest time: at AI 76
        two frames on every trip add up to a death within four seconds (2026-12-27)."""
        nx, ny = -(tv - sv) / (dist + 1e-6), (tu - su) / (dist + 1e-6)
        usual = min(65.0, dist * 0.18)
        at = lambda arc: (max(12.0, min(1268.0, (su + tu) * 0.5 + nx * arc)), max(12.0, min(708.0, (sv + tv) * 0.5 + ny * arc)))  # noqa: E731
        him = self._him()
        if not him and max(sv, tv) + usual < FLIP[1]:
            return at(usual)
        t = np.linspace(0.0, 1.0, 25)
        t = t * t * (3.0 - 2.0 * t)
        best, cost = at(usual), 1e9
        for arc in (usual, -usual, 0.0, 130.0, -130.0, 220.0, -220.0, 340.0, -340.0, 480.0, -480.0):
            cu, cv = at(arc)
            u = (1 - t) ** 2 * su + 2 * (1 - t) * t * cu + t * t * tu
            v = (1 - t) ** 2 * sv + 2 * (1 - t) * t * cv + t * t * tv
            bar = (u > 232) & (u < 650) & (v > 654)  # over the mask bar only if that is where it starts or ends
            # ... and never over the monitor's, which works like S: on the way from the right edge to the mask it raised the screen under a standing Nightmare BB (42 s, session 101)
            flip = (u > FLIP[0]) & (u < FLIP[2]) & (v > FLIP[1])
            c = sum(w * float(on_nightmarionne(z, u, v, self.scroll_px * GAME_TO_BASE).sum()) for z, w in him.items()) + 50.0 * bool(bar[4:-4].any() and not (bar[0] or bar[-1])) + 100.0 * bool(flip.any()) + 0.002 * abs(arc - (0.0 if him else usual))
            if c < cost - 1e-9:
                best, cost = (cu, cv), c
        return best

    def _off_him(self, key: str, u: float, v: float) -> Tuple[float, float]:
        """Another part of the button if Nightmarionne covers its middle."""
        box = BUTTONS.get(key)
        him = self._him()
        covers = lambda x, y: sum(w * on_nightmarionne(z, x, y, self.scroll_px * GAME_TO_BASE) for z, w in him.items())  # noqa: E731
        if box is None or not him or covers(u, v) < 0.3:
            return u, v
        a, b, c, d = box
        gu, gv = (g.ravel() for g in np.meshgrid(np.linspace(a, c, 13), np.linspace(b, d, 5)))
        his = covers(gu, gv)
        his = his > his.min() + 1e-6
        if his.all() or covers(gu, gv).min() > covers(u, v) - 0.2:
            return u, v
        far = np.hypot(gu[~his][:, None] - gu[his][None], gv[~his][:, None] - gv[his][None]).min(1) if his.any() else np.zeros(len(gu))
        k = int(far.argmax())
        return float(gu[~his][k]), float(gv[~his][k])

    def _glide_uv(
        self,
        tu: float,
        tv: float,
        click: bool = False,
        double_click: bool = False,
        hold_lmb: bool = False,
    ) -> None:
        # Windows makes a double click of two clicks on the same spot within half a second, and the game doesn't count that as a click: every second one on
        # Helpy, 28 loops apart, brought no coin (2026-12-27)
        if (click or double_click) and time.perf_counter() - self._click_ts < DOUBLE_CLICK_S and math.hypot(tu - self._click_at[0], tv - self._click_at[1]) < 8.0:
            tu += 14.0 if tu <= self._click_at[0] else -14.0
        if click or double_click:
            self._click_at = (float(tu), float(tv))
        su, sv = self.cur_u, self.cur_v
        dist = math.hypot(tu - su, tv - sv)

        guard = self._click_guard
        if self.dry_run:
            self.cur_u, self.cur_v = float(tu), float(tv)
            if (click or double_click) and (guard is None or guard()) and self._cur_mon_click is not None:
                self.landed_clicks.append(self._cur_mon_click)
            return

        if self._killed:
            return

        # A button that waits for the rising screen: the pointer needn't be there before the screen is. It used to lie on Nightmarionne's third place for three
        # loops too long at every camera, and the coin chain clicks five of them (2026-12-27)
        clicks = click or double_click
        if clicks and self._wait_up is not None:
            leave = self._mon_key_ts + LEAVE_AFTER_S_S
            while time.perf_counter() < leave and not self._killed:
                time.sleep(0.001)
        # Slow only at the end where nothing waits: the way to a click is fastest in front of it, and the way back at its beginning
        off_click = time.perf_counter() - self._click_ts < 0.05
        ease = (lambda t: t ** 1.6) if clicks else (lambda t: 1.0 - (1.0 - t) ** 1.6) if off_click else (lambda t: t * t * (3.0 - 2.0 * t))
        # Smooth quadratic Bezier arc (240 Hz micro-steps over ~35-50ms)
        if dist > 4.0:
            steps = max(4, int(round(self.glide_sec * 240.0)))
            dt = self.glide_sec / float(steps)
            cu, cv = self._bend(su, sv, tu, tv, dist)
            for i in range(1, steps + 1):
                if self.check_kill_switch():
                    return
                t = ease(i / float(steps))
                inv = 1.0 - t
                gu = inv * inv * su + 2.0 * inv * t * cu + t * t * tu
                gv = inv * inv * sv + 2.0 * inv * t * cv + t * t * tv
                sx, sy = game_to_screen(gu, gv, self.content_rect)
                _send_mouse_abs(sx, sy)
                self.cur_u, self.cur_v = gu, gv
                time.sleep(dt)
        else:
            sx, sy = game_to_screen(tu, tv, self.content_rect)
            _send_mouse_abs(sx, sy)
            self.cur_u, self.cur_v = float(tu), float(tv)

        sx, sy = game_to_screen(tu, tv, self.content_rect)
        if (click or double_click) and self._wait_up is not None:
            t_end = time.perf_counter() + 0.4  # a flip-up takes 13 frames (~217 ms)
            state = self._wait_up()
            while state == "rising" and time.perf_counter() < t_end:
                time.sleep(0.001)
                state = self._wait_up()
            if state == "up":
                self._early_click_ts = time.perf_counter()
            else:
                return  # the screen didn't arrive (went down, or timed out): no click, as in the sims
        if (click or double_click) and guard is not None and not guard():
            return  # the screen state changed during the glide (S went out): the click would land on the wrong view
        if (click or double_click) and self._cur_mon_click is not None:
            self.landed_clicks.append(self._cur_mon_click)
        if double_click:
            for _ in range(2):
                _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTDOWN)
                time.sleep(0.012)
                _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTUP)
                time.sleep(0.015)
        elif click:
            if self.lower_behind_click and self._wait_up is not None:
                self._lowered_ts = self._mon_key_ts = time.perf_counter()
                _send_click_and_key(SCANCODES["S"])
                if self._tapper is None:
                    self._tapper = _KeyTapper()
                self._tapper.release_later(SCANCODES["S"], KEY_HOLD_S)
            else:
                _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTDOWN)
            self._click_ts, self._flying = time.perf_counter(), None
            time.sleep(0.014)
            _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTUP)
            if self._wait_up is not None and self._cur_mon_click == MACT_RESET_VENT:
                self._stay_until_reset(sx, sy)
        elif hold_lmb and not self._holding_lmb:
            _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTDOWN)
            self._holding_lmb = True

    def _stay_until_reset(self, sx: int, sy: int) -> None:
        """After an early click on Reset Ventilation: the pointer stays there until the air is back, and clicks again if it isn't.

        The first raised loop often takes the game twice as long. It looks where the pointer is when it gets to the click, and by then the
        pointer had left: 9 of 29 resets failed when that loop was late, 12 of 209 when it wasn't, and without air the screen can't go down again
        (2026-12-25)."""
        screen, self._wait_up = self._wait_up, None  # nothing waits for the screen any more
        for tries_left in (2, 1, 0):
            t_end = time.perf_counter() + RESET_SEEN_S
            while time.perf_counter() < t_end:
                air = self.air() if self.air is not None else None
                if air is None or air > 450.0:
                    return
                time.sleep(0.001)
            if not tries_left or screen() != "up" or self.check_kill_switch():
                self.reset_failed = True  # (S went out in the same loop and came first, about once in ten: the player has to try again)
                return
            self._lowered_ts, self._early_click_ts = -1.0, time.perf_counter()  # the S that went with the first click did nothing either
            self.landed_clicks.append(MACT_RESET_VENT)
            _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTDOWN)
            time.sleep(0.014)
            _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTUP)

    def _glide_to(
        self,
        target_key: str,
        click: bool = False,
        double_click: bool = False,
        hold_lmb: bool = False,
        office_scroll_x: int = 198,
        dynamic_targets: Optional[Dict[str, Tuple[int, int]]] = None,
        scroll_reader: Optional[Callable[[], int]] = None,
    ) -> None:
        tu, tv = self._resolve_target(
            target_key,
            office_scroll_x=office_scroll_x,
            dynamic_targets=dynamic_targets,
            scroll_reader=scroll_reader,
        )
        self._glide_uv(*self._off_him(target_key, tu, tv), click=click, double_click=double_click, hold_lmb=hold_lmb)

    def _jump_uv(self, u: float, v: float) -> None:
        """A flick over a few dozen pixels: there within the frame."""
        if not self.dry_run:
            if self.check_kill_switch():
                return
            _send_mouse_abs(*game_to_screen(u, v, self.content_rect))
        self.cur_u, self.cur_v = float(u), float(v)

    def _toggle_mask_hover(self) -> None:
        """In real UCN, hovering the red bottom-left bar toggles Freddy Mask on/off, once per visit (#606-#609)."""
        self.mask_moving = True
        try:
            u, v = self._park("mask")
            if self._near_mask() and math.hypot(self.cur_u - u, self.cur_v - v) < 90.0:
                self._jump_uv(u, v)
            else:
                self._glide_uv(u, v)
            self._mask_lock_until = time.perf_counter() + MASK_LOCK_S
            if not self.dry_run:
                time.sleep(MASK_DWELL_S)
            u, v = self._park("rest")
            if math.hypot(self.cur_u - u, self.cur_v - v) < 90.0:
                self._jump_uv(u, v)
            else:
                self._glide_uv(u, v)
        finally:
            self.mask_moving = False

    def update_office_pan(
        self,
        observed_mon_up: bool,
        office_scroll_x: int,
        elchip_vis: bool = False,
        glance_interval_s: float = 3.0,
    ) -> str:
        """Non-blocking 60 Hz office pan helper: keeps desk centered (~205) and periodically glances right for BB/JJ."""
        now = time.perf_counter()
        if observed_mon_up:
            self._prev_mon_up = True
            return ""

        # Trigger a quick right-vent glance immediately after closing the monitor!
        if self._prev_mon_up:
            self._prev_mon_up = False
            self._pan_mode = "GLANCE_RIGHT"
            self._pan_mode_since = now
            self._glance_hold_until = 0.0

        # Do not interfere while mask is on (Toy Bonnie/Chica look controls), during El Chip, or right after a click
        if self.mask or elchip_vis or self._holding_lmb or (now - self._last_mouse_act_ts) < 0.22:
            return ""

        # Periodic right side-vent glance every ~3s when settled at center
        if self._pan_mode == "IDLE" and (now - self._last_glance_ts) >= glance_interval_s:
            self._pan_mode = "GLANCE_RIGHT"
            self._pan_mode_since = now
            self._glance_hold_until = 0.0
        elif self._pan_mode == "IDLE" and (office_scroll_x < 145 or office_scroll_x > 265):
            self._pan_mode = "CENTER"
            self._pan_mode_since = now

        if self._pan_mode == "GLANCE_RIGHT":
            pu, pv = self.points["PAN_RIGHT"]
            if office_scroll_x >= 360:
                if self._glance_hold_until == 0.0:
                    self._glance_hold_until = now + 0.14  # Hold 140ms (~8 frames) so BB/JJ side vent registers cleanly
                if now >= self._glance_hold_until:
                    self._pan_mode = "CENTER"
                    self._pan_mode_since = now
                    self._last_glance_ts = now
                    return "PAN->CTR"
                # Park at neutral while peeking so it doesn't jitter at the right stop
                su, sv = self._park("rest")
                if math.hypot(self.cur_u - su, self.cur_v - sv) > 20.0:
                    self._glide_uv(su, sv, click=False)
                return "PEEK_R"
            if (now - self._pan_mode_since) > 0.70:
                self._pan_mode = "CENTER"
                self._pan_mode_since = now
                self._last_glance_ts = now
                return ""
            if math.hypot(self.cur_u - pu, self.cur_v - pv) > 24.0:
                self._glide_uv(pu, pv, click=False)
            return "PAN->R"

        if self._pan_mode == "CENTER":
            if office_scroll_x < 170:
                pu, pv = self.points["PAN_RIGHT"]
                if (now - self._pan_mode_since) > 0.70:
                    self._pan_mode = "IDLE"
                    return ""
                if math.hypot(self.cur_u - pu, self.cur_v - pv) > 24.0:
                    self._glide_uv(pu, pv, click=False)
                return "PAN->CTR"
            elif office_scroll_x > 240:
                pu, pv = self.points["PAN_LEFT"]
                if (now - self._pan_mode_since) > 0.70:
                    self._pan_mode = "IDLE"
                    return ""
                if math.hypot(self.cur_u - pu, self.cur_v - pv) > 24.0:
                    self._glide_uv(pu, pv, click=False)
                return "PAN->CTR"
            else:
                su, sv = self._park("rest")
                if math.hypot(self.cur_u - su, self.cur_v - sv) > 24.0:
                    self._glide_uv(su, sv, click=False)
                self._pan_mode = "IDLE"
                return ""

        return ""

    def apply_action(
        self,
        act: List[int],
        observed_mon_up: bool,
        office_scroll_x: int = 198,
        dynamic_targets: Optional[Dict[str, Tuple[int, int]]] = None,
        scroll_reader: Optional[Callable[[], int]] = None,
        auto_pan: bool = True,
        elchip_vis: bool = False,
        mask_threat_vis: bool = False,
        keys: bool = True,
        decided_at: Optional[float] = None,
        rising: bool = False,
        screen_reader: Optional[Callable[[], str]] = None,
        nm_face: int = 0,
    ) -> str:
        """Apply one 10-head policy action cleanly to the live UCN window.

        ``keys=False`` skips the door/vent/fan/tool toggles (the caller sent them with ``apply_keys``).
        """
        if self.check_kill_switch():
            return "KILLED (F8)"

        now = time.perf_counter()
        self._cur_mon_click = None  # set below for this action's monitor-button click, if any
        self._wait_up = None  # set below for an early click only
        # clicks of this action are dropped if the control loop sent S after the policy chose them (apply_monitor_key):
        # the sims ignore a click that lands after the screen state changed. ``decided_at`` = decision time (default now)
        t_dec = now if decided_at is None else float(decided_at)
        self._click_guard = (lambda: True) if self.fall_acts and int(act[8]) == OFF_CLICK_HELPY else (lambda t0=t_dec: self._mon_key_ts <= t0)
        self._flying = t_dec if int(act[8]) in SIGHT_CLICKS and not observed_mon_up else None
        self.mon_up = observed_mon_up
        self.scroll_px, self.nm_face = office_scroll_x / GAME_TO_BASE, nm_face
        if nm_face:
            self._nm_there_ts = now
        # In real UCN, flipping the monitor up automatically strips off Freddy's Mask!
        if observed_mon_up and self.mask:
            self.mask = False
        notes: List[str] = []
        used_mouse = False

        # 1-2. Keyboard toggles: doors, vents, fan, mutually exclusive tools (1..5, X=off)
        if keys:
            notes.extend(self._apply_key_toggles(act, self._tap_key) + self._catch(act))

        # 3. Freddy Mask (hover red bar in real UCN, with 320ms animation lock so Clickteam never drops/inverts!)
        want_mask = bool(act[6]) and (not observed_mon_up)
        # Anti-trap: if mask has been held >3.2s with zero visual mask threat remaining, force mask off cleanly
        if not self.trust_mask and self.mask and (not mask_threat_vis) and (now - self._mask_on_since) > 3.2:
            want_mask = False
        if want_mask != self.mask and now >= self._mask_lock_until and not self.air_out:  # without air the bar is dead: no trips for nothing
            self._toggle_mask_hover()
            self.mask = want_mask
            if want_mask:
                self._mask_on_since = now
            used_mouse = True
            notes.append(f"MASK={'1' if want_mask else '0'}")

        # 4. Office action (head 8). Behind the mask the policy may click things it can't see (as in the sims); with nothing
        #    there the pointer stays parked, instead of crossing Nightmarionne's faces for a click that does nothing
        a_off = int(act[8])
        if self.trust_mask and a_off in SIGHT_CLICKS and SIGHT_CLICKS[a_off] not in (dynamic_targets or {}):
            what = SIGHT_CLICKS[a_off]
            self.aimless[what] += 1  # (Bonnet was chosen for 420 steps in session 101, and nothing said that nobody clicked him)
            if self.aimless[what] % 60 == 1:
                print(f"\n[HAND] {what} chosen without a target, step {self.aimless[what]}", flush=True)
            a_off = OFF_NOOP
        if a_off == OFF_DISMISS_EL_CHIP:
            # Enter held across a whole 60 FPS frame (a 14 ms tap can fall between the game's key polls). It ended 546 of 547 ads by itself.
            # The click on SKIP is only for a second try: when the ad was gone already it hit Scrap Baby's shock panel behind the button and
            # cost 1 % of power (19 times in 48 nights, 2026-12-25)
            since = now - self._last_skip_ts
            if since >= 0.25:
                self._tap_key("ENTER", hold_s=0.034)
                if since < 0.6:
                    self._glide_to("SKIP_AD", click=True, dynamic_targets=dynamic_targets)
                    used_mouse = True
                self._last_skip_ts = now
            notes.append("ELCHIP[ENT]")
        elif a_off == OFF_TYPE_LOL:
            for ch in ("L", "O", "L"):
                self._tap_key(ch)
            notes.append("LOLBIT[LOL]")
        elif a_off == OFF_MUTE_PHONE:
            self._glide_to("MUTE_CALL", click=True, dynamic_targets=dynamic_targets)
            used_mouse = True
            notes.append("MUTE")
        elif not observed_mon_up:
            kw = {
                "office_scroll_x": office_scroll_x,
                "dynamic_targets": dynamic_targets,
                "scroll_reader": scroll_reader,
            }
            if a_off == OFF_CLICK_HELPY:
                self._glide_to("HELPY", click=True, **kw)
                used_mouse = True
                notes.append("CLICK_HELPY")
            elif a_off == OFF_TOGGLE_WET_FLOOR:
                key = "WET_FLOOR_L" if self.wet_side == 0 else "WET_FLOOR_R"
                sign = (dynamic_targets or {}).get("WET_FLOOR_AT")
                if sign is None or scroll_reader is None or self.dry_run:
                    self._glide_to(key, double_click=True, **kw)
                else:
                    # The pointer turns the view all the way there, by up to 200 px, and the game goes by where the first of the two clicks falls (62 px to either side of the
                    # sign's middle; 40 of them, sessions 103 to 106: aimed at where the sign had been, 22 did nothing). So it is aimed at again once the pointer is there
                    self._glide_to(key, **kw)
                    for _ in range(2):
                        u = (sign[0] - scroll_reader() / GAME_TO_BASE - 1.2 * view_speed(self.cur_u)) * GAME_TO_BASE
                        self._jump_uv(max(8.0, min(1272.0, u)), sign[1] * GAME_TO_BASE + (20.0 if not 8.0 <= u <= 1272.0 else 0.0))
                    self._glide_uv(self.cur_u, self.cur_v, double_click=True)
                self.wet_side = 1 - self.wet_side
                used_mouse = True
                notes.append("WET_FLOOR")
            elif a_off == OFF_SHOCK_SCRAP_BABY:
                self._glide_to("SHOCK_BTN", click=True, **kw)
                used_mouse = True
                notes.append("SHOCK")
            elif a_off == OFF_CLICK_BONNET:
                self._glide_to("BONNET_CENTER", click=True, **kw)
                used_mouse = True
                notes.append("BONNET")
            elif a_off == OFF_PAY_ROCKSTAR_FREDDY:
                self._glide_to("PAY_RF", click=True, **kw)
                used_mouse = True
                notes.append("PAY_RF")
            elif a_off == OFF_CLICK_PARROT:
                self._glide_to("PARROT", click=True, **kw)
                used_mouse = True
                notes.append("PARROT")
            elif a_off in (OFF_LOOK_LEFT, OFF_LOOK_RIGHT) and self.view_goal is not None:
                pass  # (below)
            elif a_off == OFF_LOOK_LEFT:
                # without auto_pan the policy turns the view itself, as in the sims; with it, only behind the mask
                if self.mask or not auto_pan:
                    self._glide_uv(*self._park("left"))
                    used_mouse = True
            elif a_off == OFF_LOOK_RIGHT:
                if self.mask or not auto_pan:
                    self._glide_uv(*self._park("right"))
                    used_mouse = True

        # 6. Monitor / Camera action (head 9)
        a_mon = int(act[9])
        # early click (sims' early_clicks): a fixed monitor button aimed at while the screen rises glides now and clicks
        # when memory reads the screen up (``screen_reader`` -> "up" / "rising" / "down")
        early = (not observed_mon_up) and rising and screen_reader is not None and self._is_early_target(a_mon)
        self._wait_up = screen_reader if early else None
        self._cur_mon_click = a_mon if ((observed_mon_up or early) and a_mon >= MACT_RESET_VENT) else None
        if self._holding_lmb and a_mon != MACT_WIND_MUSIC_BOX:
            if not self.dry_run:
                sx, sy = game_to_screen(self.cur_u, self.cur_v, self.content_rect)
                _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTUP)
            self._holding_lmb = False

        if a_mon == MACT_TOGGLE_MON:
            # Always release Z BEFORE toggling monitor (prevents UCN's monitor+flashlight Nightmare BB bug!)
            if self.flashlight:
                if not self.dry_run:
                    _send_key_scan(SCANCODES["Z"], down=False)
                    time.sleep(0.015)
                self.flashlight = False
            self._tap_key("S")
            notes.append("MON[S]")
        elif observed_mon_up or early:
            if MACT_CAM_1 <= a_mon <= MACT_CAM_8:
                cid = a_mon - MACT_CAM_1 + 1
                self._glide_to(f"CAM_{cid}", click=True)
                notes.append(f"CAM0{cid}")
            elif a_mon == MACT_RESET_VENT:
                self._glide_to("RESET_VENT", click=True)
                notes.append("RST_VENT")
            elif a_mon == MACT_SYS_VENTS:
                self._glide_to("SYS_VENTS", click=True)
                notes.append("VENTS")
            elif a_mon == MACT_SYS_DUCTS:
                self._glide_to("SYS_DUCTS", click=True)
                notes.append("DUCTS")
            elif a_mon == MACT_SYS_CAMS:  # cameras tab (#374)
                self._glide_to("SYS_CAMS", click=True)
                notes.append("CAMS")
            elif MACT_VENT_SNARE_0 <= a_mon <= MACT_VENT_SNARE_2:
                self._glide_to(f"VENT_SNARE_{a_mon - MACT_VENT_SNARE_0}", click=True)
                notes.append(f"SNARE{a_mon - MACT_VENT_SNARE_0}")
            elif a_mon == MACT_DUCT_LURE_L:
                self._glide_to("DUCT_LURE_L", click=True)
                notes.append("LURE_L")
            elif a_mon == MACT_DUCT_LURE_R:
                self._glide_to("DUCT_LURE_R", click=True)
                notes.append("LURE_R")
            elif a_mon == MACT_DUCT_CLOSE_L:  # the game's buttons open an end, which closes the other one (#455-#458)
                self._glide_to("DUCT_OPEN_R", click=True)
                notes.append("DCLOSE_L")
            elif a_mon == MACT_DUCT_CLOSE_R:
                self._glide_to("DUCT_OPEN_L", click=True)
                notes.append("DCLOSE_R")
            elif a_mon == MACT_WIND_MUSIC_BOX:
                self._glide_to("WIND_BOX", hold_lmb=True)
                notes.append("WIND")
            elif a_mon == MACT_CHANGE_MUSIC:
                self._glide_to("CHANGE_MUSIC", click=True)
                notes.append("CHGMUS")
            elif MACT_TF_DOOR_0 <= a_mon <= MACT_TF_DOOR_2:
                self._glide_to(f"TF_DOOR_{a_mon - MACT_TF_DOOR_0}", click=True, dynamic_targets=dynamic_targets)
                notes.append(f"TF_D{a_mon - MACT_TF_DOOR_0}")
            elif a_mon == MACT_COLLECT_COINS:
                self._glide_to("CAM_COIN_CENTER", click=True, dynamic_targets=dynamic_targets)
                notes.append("COINS")
            elif a_mon == MACT_BUY_DEATH_COIN:
                self._glide_to("BUY_DC", click=True, dynamic_targets=dynamic_targets)
                notes.append("BUY_DC")
            elif a_mon == MACT_USE_DEATH_COIN:
                self._glide_to("USE_DC", click=True)
                notes.append("USE_DC")
            elif a_mon == MACT_CLICK_GUITAR:
                self._glide_to("GUITAR_CENTER", click=True, dynamic_targets=dynamic_targets)
                notes.append("GUITAR")
            elif a_mon in SHOP_TARGETS:  # plushie shop buttons buy 1/2/3 (#976-#978)
                self._glide_to(SHOP_TARGETS[a_mon], click=True, dynamic_targets=dynamic_targets)
                used_mouse = True
                notes.append(SHOP_TARGETS[a_mon])

        if used_mouse:
            self._last_mouse_act_ts = time.perf_counter()
        elif auto_pan:
            pan_note = self.update_office_pan(
                observed_mon_up=observed_mon_up,
                office_scroll_x=office_scroll_x,
                elchip_vis=elchip_vis,
            )
            if pan_note:
                notes.append(pan_note)
        elif not observed_mon_up and not self._holding_lmb and self._turn_view():
            notes.append("VIEW")
        elif not observed_mon_up and not self._holding_lmb and (a_off not in (OFF_LOOK_LEFT, OFF_LOOK_RIGHT) or self.view_goal is not None):
            su, sv = self._park("rest")  # nothing to do: leave the edge, or the view keeps turning
            if math.hypot(self.cur_u - su, self.cur_v - sv) > 8.0:
                (self._leave_edge if 0 < self.level <= 40 and self.fall_acts else self._glide_uv)(su, sv)

        self.last_action_desc = " ".join(notes) if notes else "HOLD"
        return self.last_action_desc


class AsyncInputRunner:
    """Run the controller's mouse work on its own thread so the policy can decide every 60 Hz frame.

    The control loop sends the keyboard toggles itself (``ctrl.apply_keys``, ``ctrl.apply_monitor_key``) and calls
    ``submit`` every tick.  The worker runs ``apply_action(keys=False)`` with the newest submission.  One-shot office or
    monitor actions chosen while it was busy are queued (newest three per head) so a click or monitor
    toggle is never lost, and choosing the action that is already executing again counts as the same
    click, matching the sim's mouse-travel rule (``mouse_travel_frames``).
    """

    IDLE = {8: (OFF_NOOP, OFF_LOOK_LEFT, OFF_LOOK_RIGHT), 9: (MACT_NOOP,)}

    def __init__(self, ctrl: SmoothSendInputController,
                 pre: Optional[Callable[[SmoothSendInputController, object], None]] = None,
                 post: Optional[Callable[[SmoothSendInputController], None]] = None) -> None:
        self.ctrl, self.pre, self.post = ctrl, pre, post
        self._cv = threading.Condition()
        self._latest: Optional[Tuple[List[int], dict, object]] = None
        self._last: Optional[Tuple[List[int], dict, object]] = None
        self._pending: Dict[int, collections.deque] = {8: collections.deque(maxlen=3), 9: collections.deque(maxlen=3)}
        self._running: Optional[List[int]] = None
        self._run_ts = 0.0  # when that began
        self._halt = False
        self.last_desc = "-"
        self._thread = threading.Thread(target=self._run, daemon=True, name="ucn-input")
        self._thread.start()

    @property
    def busy(self) -> bool:
        return self._running is not None

    # Click actions as the sims define them (office-pan glides don't make the pointer busy)
    OFFICE_CLICKS = (OFF_CLICK_HELPY, OFF_TOGGLE_WET_FLOOR, OFF_SHOCK_SCRAP_BABY, OFF_CLICK_BONNET,
                     OFF_PAY_ROCKSTAR_FREDDY, OFF_MUTE_PHONE, OFF_CLICK_PARROT)

    @classmethod
    def _is_click(cls, head: int, a: int) -> bool:
        return (head == 9 and a >= MACT_RESET_VENT) or (head == 8 and a in cls.OFFICE_CLICKS)

    @property
    def click_pending(self) -> bool:
        """A click is running or still queued, or the mask is being flipped: the sims' mouse_cd > 0 right after the choice."""
        if self.ctrl.mask_moving:
            return True
        with self._cv:
            run = self._running
            if run is not None and (self._is_click(8, int(run[8])) or self._is_click(9, int(run[9]))):
                return True
            return any(self._is_click(h, a) for h, q in self._pending.items() for a, _ in q)

    @property
    def early_click_waiting(self) -> bool:
        """A click is waiting for the rising screen."""
        return self._running is not None and self.ctrl._wait_up is not None

    @property
    def running_action(self) -> Optional[List[int]]:
        run = self._running
        return list(run) if run is not None else None

    @property
    def aimed_action(self) -> Optional[List[int]]:
        """Like ``running_action``, with the click that was chosen last where one is queued: in the sims that is the pointer's target."""
        with self._cv:
            act = list(self._running) if self._running is not None else None
            for head, queue in self._pending.items():
                if queue:
                    act = act or [0] * 10
                    act[head] = queue[-1][0]
            return act

    def click_out(self, screen_up: bool) -> bool:
        """The click has gone out (or, if it waited for the screen, does so now), nothing is queued behind it, and only the button is still held or the
        pointer stays where it is. The next one can be chosen: in the sims it can in the frame in which a click lands. A policy for the unlocked game that is not
        offered what it wants there lowers the screen instead; live that cost every Death Coin (2026-12-26)."""
        with self._cv:
            run, began = self._running, self._run_ts
            queued = any(self._is_click(h, a) for h, q in self._pending.items() for a, _ in q)
        if run is None or queued or self.ctrl.mask_moving:
            return False
        return self.ctrl._click_ts >= began or (screen_up and self.ctrl._wait_up is not None and self.ctrl._is_early_target(int(run[9])))

    def submit(self, act: List[int], kwargs: dict, payload: object = None) -> None:
        """``kwargs['decided_at']`` (perf_counter time of the decision) travels with each queued click."""
        with self._cv:
            self._latest = (list(act), dict(kwargs), payload)
            running = self._running
            ts = kwargs.get("decided_at", time.perf_counter())
            for head, queue in self._pending.items():
                a = int(act[head])
                if a in self.IDLE[head] or (running is not None and running[head] == a) or (queue and queue[-1][0] == a):
                    continue
                queue.append((a, ts))
            self._cv.notify()

    def reset(self) -> None:
        with self._cv:
            self._latest = self._last = None
            for queue in self._pending.values():
                queue.clear()

    def stop(self, timeout: float = 1.0) -> None:
        with self._cv:
            self._halt = True
            self._cv.notify()
        self._thread.join(timeout)

    def _run(self) -> None:
        while True:
            with self._cv:
                while not self._halt and self._latest is None and not (self._last and any(self._pending.values())):
                    self._cv.wait()
                if self._halt:
                    return
                act, kwargs, payload = self._latest or self._last
                self._last, self._latest = (act, kwargs, payload), None
                eff = list(act)
                kwargs = dict(kwargs)
                for head, queue in self._pending.items():
                    if queue:
                        a, ts = queue.popleft()
                        eff[head] = a
                        if "decided_at" in kwargs:  # a queued click keeps the time it was chosen
                            kwargs["decided_at"] = min(kwargs["decided_at"], ts)
                    else:
                        eff[head] = act[head] if act[head] in self.IDLE[head] else self.IDLE[head][0]
                self._running, self._run_ts = eff, time.perf_counter()
            try:
                if self.pre is not None:
                    self.pre(self.ctrl, payload)
                self.last_desc = self.ctrl.apply_action(eff, keys=False, **kwargs)
                self.ctrl._flying = None
                if self.post is not None:
                    self.post(self.ctrl)
            except Exception as exc:  # never let one bad action kill the input thread
                self.last_desc = f"ERROR {exc!r}"
            finally:
                with self._cv:
                    self._running = None
