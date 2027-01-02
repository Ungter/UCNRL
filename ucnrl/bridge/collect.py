"""Play and record live UCN nights unattended: open the game, pick a roster, let the policy play, save every night.

    python -m ucnrl.bridge.collect --nights 6 --ai 5,10,20 --ckpt checkpoints/v17_early_p150/latest.pt

Takes over the mouse and keyboard while it runs. It stops by itself when another window comes to the front, and F8 (or the
pointer in the top-left corner) stops it at any time; it never pulls the focus back from you (to start, it puts the game in
front only if nobody has touched the computer for five minutes). The nights don't need to be
won: they are training material for the vision / audio network and a measurement of the live input delay.
"""

from __future__ import annotations

import argparse
import ctypes
import json
import os
import random
import subprocess
import sys
import threading
import time
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

from ucnrl.bridge import recorder
from ucnrl.bridge.capture import WindowInfo, find_ucn_window
from ucnrl.bridge.controller import (
    MOUSEEVENTF_LEFTDOWN,
    MOUSEEVENTF_LEFTUP,
    SCANCODES,
    VK_F8,
    _send_key_scan,
    _send_mouse_abs,
    is_vk_pressed,
    set_focus_guard,
)
from ucnrl.bridge.ucn_memory import UNLOCKED_EXE, UCNMemoryReader, UCNSnapshot, find_game, find_game_pid
from ucnrl.bridge.volume import game_volume, set_game_volume

STEAM_URL = "steam://rungameid/871720"
UNLOCKED = Path(__file__).resolve().parents[2] / "unlocked" / UNLOCKED_EXE  # for more than AI 20 (docs/UNLOCKED_GAME.md)
# Menu buttons in 960x540 screen fractions (checked on build 1.033): AI level -> button. The mod's say 20, 50 and 60
SET_ALL = {False: {0: (887, 31), 5: (887, 106), 10: (887, 143), 20: (887, 181)}, True: {0: (887, 31), 20: (887, 106), 50: (887, 143), 60: (887, 181)}}
ADD_ALL_1 = (887, 68)
GO_MENU, GO_CONTROLS, SKIP = (887, 485), (870, 457), (480, 270)
# A character's card is 150x200 game px; hovering it brings its level arrows, which add or take 1 every 0.05 s while held
ARROW = {+1: (33, 147), -1: (33, 179)}
CARD_NAMES = tuple(f"cschar {i}" for i in range(1, 51))
# The game's own numbering of the characters ("cschar 1" ...), with the sims' names
CARD_ORDER = (
    "Freddy Fazbear", "Bonnie", "Chica", "Foxy", "Toy Freddy", "Toy Bonnie", "Toy Chica", "Mangle", "BB", "JJ", "Springtrap",
    "Nightmare Freddy", "Nightmare Mangle", "Jack-O-Chica", "Nightmare Fredbear", "Nightmare", "Withered Bonnie", "Circus Baby",
    "Ballora", "Ennard", "Rockstar Freddy", "Rockstar Bonnie", "Rockstar Chica", "Rockstar Foxy", "Trash and the Gang",
    "Nightmarionne", "Molten Freddy", "Happy Frog", "Mr. Hippo", "Pigpatch", "Withered Chica", "Afton", "Scrap Baby", "Music Man",
    "El Chip", "Funtime Chica", "Golden Freddy", "Marionette", "Lefty", "Phone Guy", "Phantom Mangle", "Nightmare BB", "Helpy",
    "Phantom Freddy", "Orville Elephant", "Phantom BB", "Nightmare Bonnie", "Nedd Bear", "Funtime Foxy", "OMC",
)
VOLUME = 0.05  # of the game in Windows' mixer: what every session up to 41 was played and the ears were tuned at (see volume.py)
ROOT = Path(__file__).resolve().parents[2]
# The bot at its best so far, as in the win rate tests of 2026-12-25: 19 of 58 nights on 50/20 (docs/EXPERIMENT_LOG.md)
BEST = dict(ckpt=str(ROOT / "checkpoints/live/v58_100.pt"), state="senses", hear=True, eyes=str(ROOT / "checkpoints/live/eyes_v5.pt"), width=1280,
            extra=["--hud", str(ROOT / "checkpoints/perception/hud_v1/latest.pt"), "--coins", str(ROOT / "checkpoints/perception/coins_v1/latest.pt")])
# ... and in UCN Unlocked with everybody at any one level from 1 to 77: one network of 3.2 million weights, a copy of agents/windows.py, with nothing read from the game's memory
# (32 of 78 over all levels until 2027-01-02, 5 of 7 at 20, 17 of 32 from 50 to 70, 8 of 36 at 77; in the simulator 76 % over ten levels, 20 70 %, 77 54 %). One network sees everything (perception/fused.py); the older ones are still
# named in ``extra`` because the player asks for them, but not loaded
BEST_ALL = dict(BEST, ckpt=str(ROOT / "checkpoints/live/u44.pt"), stochastic=False, eyes=str(ROOT / "checkpoints/live/fused_v1.pt"), extra=BEST["extra"] + ["--no-memory"])
LEVEL = ROOT / ".cache" / "level.txt"  # the highest AI level of the night that is being started
OVER = LEVEL.with_suffix(".over")  # exists from the end of a night until the next one is set up: the player keeps his hands off (own.OwnReader.quiet)
BEFORE = ROOT / ".cache" / "game_before_bot.json"  # the game's volume and width before the bot changed them, until they are put back
READY = "[UCN MOD] ready"  # the player prints this when it can play
AWAY_S = 300.0  # untouched for this long = nobody is using the computer
SCAN_ENTER = 0x1C
SCAN_F2 = 0x3C  # in the modded game: to the character screen, from anywhere
SCAN_ESC = 0x01  # held for a few seconds: back to the menu


# The GO button lies where Nightmarionne stands on one night in six, and at AI 70 he kills in 17 loops, before anybody has moved (2 of 3 nights, 2026-12-27)
ASIDE = (951.0, 30.0)


class Stopped(RuntimeError):
    """The user took over (F8, corner, or another window in front) or the game went away."""


def screen_of(s: Optional[UCNSnapshot]) -> str:
    """Which screen the game shows, from the counters that exist on it."""
    if s is None:
        return "loading"
    if s.in_night:
        return "night"
    k = s.counters
    if "equip powerup" in k and "challenge" in k:
        return "menu"
    if "death talk" in k:
        return "game over"
    return "controls" if set(k) == {"seen controls"} else "other"


def idle_seconds() -> float:
    """Time since the last key press or mouse move of any kind."""
    class LastInput(ctypes.Structure):
        _fields_ = [("cbSize", ctypes.c_uint), ("dwTime", ctypes.c_uint)]

    li = LastInput(ctypes.sizeof(LastInput), 0)
    ctypes.windll.user32.GetLastInputInfo(ctypes.byref(li))
    return ((ctypes.windll.kernel32.GetTickCount() - li.dwTime) & 0xFFFFFFFF) / 1000.0


def bring_to_front(hwnd: int, away_s: float = AWAY_S) -> bool:
    """Put the game in front. Windows refuses that to a background program; it is only insisted on when nobody has touched
    the computer for ``away_s`` seconds."""
    user32, kernel32 = ctypes.windll.user32, ctypes.windll.kernel32
    if user32.GetForegroundWindow() == hwnd:
        return True
    user32.SetForegroundWindow(hwnd)
    time.sleep(0.5)
    if user32.GetForegroundWindow() != hwnd and idle_seconds() >= away_s:
        me, front = kernel32.GetCurrentThreadId(), user32.GetWindowThreadProcessId(user32.GetForegroundWindow(), None)
        user32.AttachThreadInput(me, front, True)
        user32.ShowWindow(hwnd, 9)  # restore if minimized
        user32.BringWindowToTop(hwnd)
        user32.SetForegroundWindow(hwnd)
        user32.AttachThreadInput(me, front, False)
        time.sleep(0.8)
    return user32.GetForegroundWindow() == hwnd


class Driver:
    def __init__(self, halt: Optional[threading.Event] = None, unlocked: bool = False) -> None:
        self.halt = halt  # set from outside: stop
        self.unlocked = unlocked  # the modded game (AI above 20) instead of Steam's
        self.show_s = 0.0  # so long the character screen stands still once the roster is set, for a film
        self.reader = UCNMemoryReader(active_names=())
        self.cards = UCNMemoryReader(active_names=CARD_NAMES)
        self.win: Optional[WindowInfo] = None

    def open_game(self, wait_s: float = 90.0, away_s: float = AWAY_S) -> None:
        running = find_game()[1]
        if running is None:
            if self.unlocked:
                subprocess.Popen([str(UNLOCKED)], cwd=str(UNLOCKED.parent))
            else:
                os.startfile(STEAM_URL)  # noqa: S606 (Steam starts the game)
        elif (running == UNLOCKED_EXE) != self.unlocked:
            raise Stopped(f"the other game is running ({running}); close it first")
        end = time.time() + wait_s
        while time.time() < end:
            if self.halt is not None and self.halt.is_set():
                raise Stopped("asked to")
            self.win = find_ucn_window()
            if self.win is not None and self.reader.attach(scan_fallback=False) and self.reader.snapshot() is not None:
                break
            time.sleep(1.0)
        else:
            raise Stopped("the game did not open")
        if not bring_to_front(self.win.hwnd, away_s):
            raise Stopped("the game is running but not in front; click it once and start again")
        set_focus_guard(self.win.hwnd)

    def resize(self, width: int) -> int:
        """Make the game's picture this wide (16:9, top left corner) -> the width it had. At 2560 the game alone keeps the graphics card
        two thirds busy; with the eyes beside it the pictures of a night's opening came 4 loops late, at 1280 about 3 (2026-12-25)."""
        had = self.win.content_rect[2]
        ctypes.windll.user32.SetWindowPos(self.win.hwnd, 0, 0, 0, width, width * 9 // 16, 0x0004 | 0x0010)  # NOZORDER | NOACTIVATE
        time.sleep(1.5)
        if self.unlocked:  # its newer runtime draws in the wrong size until the next screen, and takes the window's size over then
            self.tap(SCAN_F2)
            time.sleep(2.5)
            now = find_ucn_window()
            if now is not None and now.content_rect[2] != width:
                ctypes.windll.user32.SetWindowPos(self.win.hwnd, 0, 0, 0, width, width * 9 // 16, 0x0004 | 0x0010)
                time.sleep(0.5)
                self.tap(SCAN_F2)
                time.sleep(2.5)
        self.win = find_ucn_window() or self.win
        return had

    @staticmethod
    def tap(scan: int) -> None:
        _send_key_scan(scan, down=True)
        time.sleep(0.06)
        _send_key_scan(scan, down=False)

    def guard(self) -> None:
        if self.halt is not None and self.halt.is_set():
            raise Stopped("asked to")
        if is_vk_pressed(VK_F8):
            raise Stopped("F8")
        if ctypes.windll.user32.GetForegroundWindow() != self.win.hwnd:
            time.sleep(1.0)  # a screen change can drop the focus for a moment
            if ctypes.windll.user32.GetForegroundWindow() != self.win.hwnd:
                raise Stopped("another window came to the front")

    def click(self, uv, settle_s: float = 0.35, then: Optional[Tuple[float, float]] = None) -> None:
        """``then``: where the pointer goes afterwards."""
        self.guard()
        x0, y0, w, h = self.win.content_rect
        sx, sy = int(x0 + uv[0] / 960.0 * w), int(y0 + uv[1] / 540.0 * h)
        _send_mouse_abs(sx, sy)
        time.sleep(0.08)
        _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTDOWN)
        time.sleep(0.05)
        _send_mouse_abs(sx, sy, MOUSEEVENTF_LEFTUP)
        if then is not None:
            time.sleep(0.1)
            _send_mouse_abs(int(x0 + then[0] / 960.0 * w), int(y0 + then[1] / 540.0 * h))
        time.sleep(settle_s)

    def _level(self, cid: int) -> Optional[int]:
        for _ in range(50):  # (now and then the game is just changing its objects: the next reading has them)
            s = self.cards.snapshot()
            if s is not None:
                return int(s.alt(f"cschar {cid}", 3, -1))
            time.sleep(0.01)
        return None

    def set_level(self, cid: int, level: int) -> None:
        """Bring one character to ``level`` with its arrows, reading the level back from the game."""
        x0, y0, w, h = self.win.content_rect
        at = lambda x, y: (int(x0 + x / 1920.0 * w), int(y0 + y / 1080.0 * h))  # noqa: E731
        for _ in range(6):
            self.guard()
            s = self.cards.snapshot()
            card = None if s is None else s.active(f"cschar {cid}")
            if card is None or int(card.val(3)) == level:
                break
            up = +1 if card.val(3) < level else -1
            _send_mouse_abs(*at(card.x + 100, card.y + 60))  # on the card first: the arrows jump to the card under the pointer
            time.sleep(0.10)
            pos = at(card.x + ARROW[up][0], card.y + ARROW[up][1])
            _send_mouse_abs(*pos)
            time.sleep(0.05)
            _send_mouse_abs(*pos, MOUSEEVENTF_LEFTDOWN)
            end = time.time() + 5.0
            now = self._level(cid)
            while time.time() < end and now is not None and (now - level) * up < 0:
                time.sleep(0.003)
                now = self._level(cid)
            _send_mouse_abs(*pos, MOUSEEVENTF_LEFTUP)
            time.sleep(0.06)
        if self._level(cid) != level:
            raise Stopped(f"could not set character {cid} to AI {level} (it is at {self._level(cid)})")

    def set_roster(self, roster: Dict[int, int]) -> None:
        """Levels for all 50: those not named are off. Starts from the button that leaves the least to do."""
        if not self.cards.attach(scan_fallback=False):
            raise Stopped("could not read the character cards")
        want = {i: int(roster.get(i, 0)) for i in range(1, 51)}
        buttons = SET_ALL[self.unlocked]
        common = max(set(want.values()), key=list(want.values()).count)
        base = max((b for b in buttons if b <= common), default=0)
        if common - base > 25:  # quicker with the arrows of the few
            base = common = 0
        self.click(buttons[base])
        for _ in range(common - base):
            self.click(ADD_ALL_1, settle_s=0.12)
        for again in range(4):  # (the last night's player can still click: once one character stood at 21 when the night began, and XOR stayed away, 2026-12-31)
            off = [(cid, level) for cid, level in want.items() if level != self._level(cid)]
            if again and not off:
                break
            for cid, level in off:
                self.set_level(cid, level)
            time.sleep(0.4)

    def leave_night(self) -> None:
        """Abandon a night that is already running (it has some other roster and no recorded start)."""
        if screen_of(self.reader.snapshot()) != "night":
            return
        self.guard()
        if self.unlocked:
            self.tap(SCAN_F2)
            time.sleep(2.5)
            return
        _send_key_scan(SCAN_ESC, down=True)
        end = time.time() + 6.0
        while time.time() < end and screen_of(self.reader.snapshot()) == "night":
            time.sleep(0.1)
        _send_key_scan(SCAN_ESC, down=False)
        time.sleep(2.0)

    def start_night(self, roster: Dict[int, int], wait_s: float = 300.0) -> None:
        """From any screen outside a night to the first frame of a night with this roster (character number -> AI level)."""
        end, set_done = time.time() + wait_s, False
        while time.time() < end:
            self.guard()
            scr = screen_of(self.reader.snapshot())
            if scr == "night" and self.unlocked and not set_done:
                # The player doesn't know yet that he is dead, and his Enter against El Chip's ad begins the night anew in the modded game: with the pointer
                # where he left it, on Nightmarionne, dead at 0.2 s (2026-12-27). That one is nobody's: back to the character screen
                self.tap(SCAN_F2)
                time.sleep(2.5)
                continue
            if scr == "night":
                return
            if scr == "menu":
                self.set_roster(roster)
                set_done = True
                time.sleep(self.show_s)
                OVER.unlink(missing_ok=True)
                self.click(GO_MENU, settle_s=2.5, then=ASIDE)
            elif scr == "controls" and set_done:
                self.click(GO_CONTROLS, settle_s=3.0, then=ASIDE)
            elif scr == "game over":
                self.click(SKIP, settle_s=2.0)
            elif scr == "other" and self.unlocked:
                self.tap(SCAN_F2)  # (a new best score counts up for minutes, and Enter does nothing until it is done)
                time.sleep(2.5)
            elif scr == "other":
                _send_key_scan(SCAN_ENTER, down=True)  # the 6 AM screen, the item won, an episode
                time.sleep(0.05)
                _send_key_scan(SCAN_ENTER, down=False)
                time.sleep(1.5)
            else:
                time.sleep(0.5)
        raise Stopped(f"could not start a night (screen: {screen_of(self.reader.snapshot())})")

    def wait_night_end(self, player: Optional[subprocess.Popen], limit_s: float = 330.0) -> None:
        end = time.time() + limit_s
        while time.time() < end:
            self.guard()
            if player is not None and player.poll() is not None:
                raise Stopped("the player stopped")
            if screen_of(self.reader.snapshot()) not in ("night", "loading"):
                return
            time.sleep(0.25)
        raise Stopped("the night did not end")


def parse_roster(spec: str, seed: Optional[int] = None, unlocked: bool = False) -> Dict[int, int]:
    """"20" = everyone at AI 20; "S1" = stage 1 of the training curriculum; "r15@10" = 15 random characters at AI 10; "20:41,50:70" = these
    two of the game's numbers at these levels (separated by + where commas separate nights)."""
    spec = spec.strip()
    if spec[:1] in "Ss":
        from ucnrl.sim.constants import CHAR_NAMES
        from ucnrl.train.curriculum import CURRICULUM_STAGES

        st = CURRICULUM_STAGES[int(spec[1:])]
        return {CARD_ORDER.index(CHAR_NAMES[c]) + 1: st.ai_level for c in st.chars}
    if spec[:1] in "Rr":
        n, level = spec[1:].split("@")
        return {c: int(level) for c in random.Random(seed).sample(range(1, 51), int(n))}
    if ":" in spec:
        return {int(c): int(v) for c, v in (x.split(":") for x in spec.replace("+", ",").split(","))}
    level = int(spec)
    if not 0 <= level <= (77 if unlocked else 20):
        raise ValueError(f"AI {level}: the menu goes from 0 to 20" + (", and 78 can't be survived" if unlocked else " (more with --unlocked)"))
    return {c: level for c in range(1, 51)}


def best_for(rosters: List[str], unlocked: bool = False) -> dict:
    """The bot that is best at these rosters (arguments of ``collect``)."""
    whole = [r for r in (parse_roster(x, unlocked=unlocked) for x in rosters) if len(r) == 50 and min(r.values()) == max(r.values())]
    return BEST_ALL if unlocked and len(whole) == len(rosters) else BEST


def put_back() -> None:
    """The volume and the width the game had before a bot that was killed (its console window was closed) changed them."""
    if not BEFORE.exists():
        return
    was, win, pid = json.loads(BEFORE.read_text()), find_ucn_window(), find_game_pid()
    if win is None or pid is None or ("volume" in was and not set_game_volume(pid, was["volume"])):
        return  # the game isn't there, or has made no sound yet: later
    if was.get("width"):
        ctypes.windll.user32.SetWindowPos(win.hwnd, 0, 0, 0, was["width"], was["width"] * 9 // 16, 0x0002 | 0x0004 | 0x0010)  # NOMOVE | NOZORDER | NOACTIVATE
    BEFORE.unlink()


def collect(nights: int, rosters: List[str], ckpt: str, out: Path, stochastic: bool = True, label: str = "",
            state: str = "cues", hear: bool = False, eyes: str = "", width: int = 0, extra: Sequence[str] = (), minutes: float = 0.0,
            record: bool = True, insist: bool = False, ready: Optional[threading.Event] = None, halt: Optional[threading.Event] = None,
            unlocked: bool = False) -> List[Path]:
    """``record``: save the nights for training (``recorder``). ``insist``: somebody at the computer asked for this, so the game may be put in front of
    what they were doing. ``ready`` is set when the player is loaded and the first night is about to be started; setting ``halt`` stops everything.
    ``unlocked``: in the modded game, for AI levels above 20."""
    drv = Driver(halt, unlocked)
    drv.open_game(away_s=0.0 if insist else AWAY_S)
    began, had, loud = time.time(), 0, None
    before = json.loads(BEFORE.read_text()) if BEFORE.exists() else {}  # left by a bot that was killed: what the game has now is that bot's
    player = log = None
    stop, saved = threading.Event(), []
    rec = threading.Thread(target=lambda: saved.extend(recorder.record(out, stop=stop, label=label or f"policy {ckpt or 'auto'}")),
                           daemon=True, name="recorder")
    try:
        had = drv.resize(width) if width else 0
        had = before.get("width", had)
        loud = before.get("volume", game_volume(find_game_pid() or 0)) if hear else None
        BEFORE.parent.mkdir(parents=True, exist_ok=True)
        BEFORE.write_text(json.dumps({k: v for k, v in (("width", had), ("volume", loud)) if v}))
        if loud is not None and loud > VOLUME:
            set_game_volume(find_game_pid() or 0, VOLUME)  # and back at the end
            print(f"[COLLECT] the game's volume in the mixer: {loud:.2f} -> {VOLUME} while playing", flush=True)
        drv.leave_night()
        OVER.unlink(missing_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        args = [sys.executable, "-m", "ucnrl.bridge.play_mod", "--live", "--no-preview"]
        if record:
            args += ["--record-obs", "--record", str(out / f"player_{time.strftime('%Y%m%d_%H%M%S')}.jsonl")]
        args += ["--state", state] + (["--hear"] if hear else []) + (["--eyes", eyes] if eyes else [])
        args += extra
        if "--level" not in args:  # what was set on the character screen; without game memory (--no-memory) the player has to be told
            args += ["--level", str(max(max(parse_roster(x, unlocked=unlocked).values(), default=20) for x in rosters)), "--level-file", str(LEVEL)]
        if ckpt:
            args += ["--ckpt", ckpt]
        if stochastic:
            args.append("--stochastic")
        log_path = out / "player.log"
        log = log_path.open("a", encoding="utf-8", errors="replace")
        log_from = log_path.stat().st_size
        env = dict(os.environ, PYTHONIOENCODING="utf-8")
        player = subprocess.Popen(args, stdout=log, stderr=subprocess.STDOUT, env=env, creationflags=subprocess.CREATE_NO_WINDOW)
        if record:
            rec.start()
            time.sleep(3.0)  # the recorder loads its encoder
        end = time.time() + 90.0
        while READY not in log_path.read_text(encoding="utf-8", errors="replace")[log_from:] and time.time() < end and player.poll() is None:
            drv.guard()
            time.sleep(0.5)  # the player its checkpoint, the eyes and ears start
        if ready is not None:
            drv.show_s = 2.5
            ready.set()
        for key in SCANCODES.values():  # a bot that was killed may have left one pressed, and a flashlight that nobody knows of changes the night
            _send_key_scan(key, down=False)
        for k in range(nights):
            if minutes and time.time() - began > 60.0 * minutes:
                print("[COLLECT] time is up", flush=True)
                break
            spec = rosters[k % len(rosters)]
            print(f"[COLLECT] night {k + 1}/{nights}: {spec}", flush=True)
            roster = parse_roster(spec, unlocked=unlocked)
            LEVEL.write_text(str(max(roster.values(), default=20)))
            drv.start_night(roster)
            drv.wait_night_end(player)
            OVER.touch()
            time.sleep(1.5)
    except Stopped as e:
        print(f"[COLLECT] stopped: {e}", flush=True)
    finally:
        if player is not None:
            player.terminate()
        if loud is not None and loud > VOLUME:
            set_game_volume(find_game_pid() or 0, loud)
        if had:
            drv.resize(had)
        BEFORE.unlink(missing_ok=True)
        OVER.unlink(missing_ok=True)
        stop.set()
        if rec.is_alive():
            rec.join(timeout=60.0)
        if log is not None:
            log.close()
    return saved


def main() -> None:
    p = argparse.ArgumentParser(description="Play and record live UCN nights unattended (takes over mouse and keyboard)")
    p.add_argument("--nights", type=int, default=3)
    p.add_argument("--ai", type=str, default="5,10,20", help="Rosters to cycle through: 20 = everyone at AI 20, S1 = "
                   "curriculum stage 1, r15@10 = 15 random characters at AI 10")
    p.add_argument("--ckpt", type=str, default="", help="Policy checkpoint (play_mod's own choice if omitted)")
    p.add_argument("--out", type=str, default=str(recorder.DEFAULT_OUT))
    p.add_argument("--greedy", action="store_true", help="Argmax actions instead of sampled ones")
    p.add_argument("--eyes", type=str, default="", help="Vision network for --state senses")
    p.add_argument("--state", choices=("cues", "hybrid", "memory", "senses"), default="cues",
                   help="What the player knows: cues = everything from memory, for long nights; hybrid = what it can detect")
    p.add_argument("--hear", action="store_true", help="Take what can only be heard from the game's sound instead of its memory")
    p.add_argument("--width", type=int, default=0, help="Width of the game's window while playing (0: as it is)")
    p.add_argument("--minutes", type=float, default=0.0, help="Start no night after so many minutes (0: no limit)")
    p.add_argument("--extra", type=str, default="", help="More options for the player, e.g. \"--hud PATH\"")
    p.add_argument("--label", type=str, default="")
    p.add_argument("--unlocked", action="store_true", help="UCN Unlocked instead of the Steam game: AI levels up to 77")
    p.add_argument("--insist", action="store_true", help="Put the game in front even if somebody has just used the computer")
    a = p.parse_args()
    rosters = [x for x in a.ai.split(",") if x.strip()]
    for x in rosters:
        parse_roster(x, unlocked=a.unlocked)  # a typo should not surface after the game has opened
    saved = collect(a.nights, rosters, a.ckpt, Path(a.out), stochastic=not a.greedy, label=a.label, state=a.state, hear=a.hear, eyes=a.eyes, width=a.width, extra=a.extra.split(), minutes=a.minutes, unlocked=a.unlocked, insist=a.insist)
    print(f"[COLLECT] {len(saved)} nights saved in {a.out}")


if __name__ == "__main__":
    main()
