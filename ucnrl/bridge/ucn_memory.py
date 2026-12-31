"""Read-only live game-state reader for Steam Ultimate Custom Night (Clickteam Fusion 2.5 runtime).

UCN keeps its whole night state in named Clickteam objects: counters such as ``left door status``,
``viewing cam`` or ``real power left``, and actives whose alterable values carry timers (``pass out``
alterable A is the 500 -> 0 ventilation meter, ``mask`` A is the Freddy-mask state, ...).  This module
attaches to the game process with ``ReadProcessMemory`` only (it never writes game memory), walks the
Clickteam run-header object list every tick and returns a :class:`UCNSnapshot` keyed by object name.

Layout notes (verified on Steam build 1.033, 32-bit runtime):
  * ``[exe + 0xB49CC]`` -> CRunApp, ``app + 0x1D8`` -> CRunFrame, ``frame + 0x7C`` -> RunHeader,
    and ``RunHeader + 0x18`` points back to the app (used to validate the chain).
  * RunHeader: ``+0x3C`` live object count, ``+0x40`` max objects, ``+0x54`` OI count (short),
    ``+0x58`` objInfoList array (stride 0x92, UTF-16 name at +0x5A), ``+0xB0`` office scroll X
    (window X offset, 0..580 game px), ``+0x1278`` object list (8-byte ``{headerObject*, routine}`` slots).
  * headerObject: ``+12`` self pointer, ``+18`` OI, ``+24`` type (2 active, 7 counter),
    ``+76/+84`` X/Y, ``+124`` flags, ``+128`` offset to the alterable-values block.
  * Alterable values: ``{CValue* values, int count}`` at ``obj + offset``; CValue is 16 bytes,
    type at +0 (2 = double, else int), value at +8 (stored as-is).
  * RunHeader timing: ``+0xC0`` game-loop count (one per frame, 60/s, restarts with each frame) and ``+0xD4`` the
    frame's own millisecond timer (what the event sheet's "Every" conditions run on).
  * Actives also carry what is drawn: hotspot ``+0x58/+0x5C``, drawn size ``+0x60/+0x64``, layer ``+0x84``, image handle
    ``+0xDC`` (changes with the animation frame), ink effect ``+0x236`` and its parameter ``+0x23A`` (alpha in the top byte),
    sprite flags ``+0x23E`` (0x20 = visible, 0x01 = hidden). Read only with ``detail=True``.
  * Counters: CValue at ``obj + 0x202``; the int value is stored bitwise-inverted (``~v``).
  * UCN Unlocked v1.1.4 has a newer runtime (build 295): the same layout but for the two places in ``BUILDS`` (2026-12-25).
If the static pointer moves (another game build), a slower heap scan for self-referencing
headerObjects finds the run-header instead.
"""

from __future__ import annotations

import argparse
import array
import collections
import ctypes
import json
import struct
import sys
import time
from ctypes import wintypes
from dataclasses import dataclass, field
from typing import Dict, Iterable, List, Optional, Sequence, Tuple, Union

Number = Union[int, float]

GAME_EXE, UNLOCKED_EXE = "Ultimate Custom Night.exe", "Ultimate_Custom_Night_Unlocked_v114.exe"
# exe -> (where the pointer to the CRunApp is, where a counter keeps its value). Everything else is the same in both runtimes
BUILDS = {GAME_EXE: (0xB49CC, 0x202), UNLOCKED_EXE: (0xA35D4, 0x2B0)}
APP_PTR_RVA = BUILDS[GAME_EXE][0]
APP_FRAME_OFF = 0x1D8
FRAME_RH_OFF = 0x7C
RH_APP_OFF = 0x18
RH_NOBJECTS_OFF = 0x3C
RH_MAXOBJECTS_OFF = 0x40
RH_NOI_OFF = 0x54
RH_OILIST_OFF = 0x58
RH_SCROLL_X_OFF = 0xB0
RH_LOOP_OFF = 0xC0
RH_TIMER_MS_OFF = 0xD4
RH_OBJLIST_OFF = 0x1278
OIL_STRIDE = 0x92
OIL_NAME_OFF = 0x5A
OIL_NAME_CHARS = 24
HO_SIZE = 0xB8
HO_SELF_OFF = 12
HO_OI_OFF = 18
HO_TYPE_OFF = 24
HO_X_OFF = 76
HO_Y_OFF = 84
HO_FLAGS_OFF = 124
HO_OFFSET_VALUE_OFF = 128
HO_DETAIL_SIZE = 0x24A  # through the pointer to the alterable values (and the counter value in the Steam build)
SPRITE_VISIBLE = 0x20
COUNTER_CVALUE_OFF = BUILDS[GAME_EXE][1]
CVALUE_SIZE = 16
CVALUE_TYPE_DOUBLE = 2
OBJ_ACTIVE = 2
OBJ_COUNTER = 7
OFFICE_MAX_SCROLL_GAME = 580
GAME_W = 1920
GAME_H = 1080

PROCESS_VM_READ = 0x0010
PROCESS_QUERY_INFORMATION = 0x0400
MEM_COMMIT = 0x1000
MEM_IMAGE = 0x1000000
PAGE_GUARD = 0x100
PAGE_READABLE = 0x02 | 0x04 | 0x08 | 0x20 | 0x40 | 0x80


def decode_counter(raw: bytes) -> Number:
    """Decode a counter's 16-byte CValue (type @0, value @8). Ints are stored bitwise-inverted."""
    ctype = struct.unpack_from("<I", raw, 0)[0]
    if ctype == CVALUE_TYPE_DOUBLE:
        return struct.unpack_from("<d", raw, 8)[0]
    return ~struct.unpack_from("<i", raw, 8)[0]


def decode_cvalues(raw: bytes) -> Tuple[Number, ...]:
    """Decode a packed array of 16-byte alterable-value CValues (stored as-is)."""
    out: List[Number] = []
    for k in range(len(raw) // CVALUE_SIZE):
        base = k * CVALUE_SIZE
        if struct.unpack_from("<I", raw, base)[0] == CVALUE_TYPE_DOUBLE:
            out.append(struct.unpack_from("<d", raw, base + 8)[0])
        else:
            out.append(struct.unpack_from("<i", raw, base + 8)[0])
    return tuple(out)


def decode_utf16(raw: bytes) -> str:
    end = 0
    while end + 2 <= len(raw) and raw[end:end + 2] != b"\0\0":
        end += 2
    return raw[:end].decode("utf-16-le", "replace")


@dataclass(frozen=True)
class ActiveObj:
    """One live Clickteam active: frame-space position, flags and alterable values A..Z."""

    name: str
    x: int
    y: int
    flags: int
    values: Tuple[Number, ...]
    # drawn state, filled only by a reader with ``detail=True``
    w: int = 0
    h: int = 0
    hot_x: int = 0
    hot_y: int = 0
    layer: int = 0
    image: int = -1
    sprite: int = 0
    effect: int = 0
    effect_param: int = 0

    @property
    def visible(self) -> bool:
        return bool(self.sprite & SPRITE_VISIBLE)

    def val(self, idx: int, default: Number = 0) -> Number:
        return self.values[idx] if 0 <= idx < len(self.values) else default


@dataclass
class UCNSnapshot:
    """Named view of one Clickteam frame tick."""

    t_wall: float
    frame_key: int
    scroll_x: int
    counters: Dict[str, Number] = field(default_factory=dict)
    actives: Dict[str, List[ActiveObj]] = field(default_factory=dict)
    read_ms: float = 0.0
    loop: int = 0        # game-loop count when the read began
    timer_ms: int = 0    # the frame's millisecond timer
    t_read: float = 0.0  # perf_counter when the read began
    torn: bool = False   # the game stepped during the read, so objects may come from two frames

    @property
    def in_night(self) -> bool:
        return "viewing cam" in self.counters and "real power left" in self.counters

    @property
    def clock_sec(self) -> float:
        c = self.counters
        return (c.get("minutes", 0) * 60.0 + c.get("tens", 0) * 10.0 + c.get("seconds", 0)
                + c.get("tenths", 0) / 10.0)

    def c(self, name: str, default: Number = 0) -> Number:
        return self.counters.get(name, default)

    def active(self, name: str, inst: int = 0) -> Optional[ActiveObj]:
        lst = self.actives.get(name)
        return lst[inst] if lst and inst < len(lst) else None

    def alt(self, name: str, idx: int, default: Number = 0, inst: int = 0) -> Number:
        a = self.active(name, inst)
        return a.val(idx, default) if a is not None else default

    def to_json(self, with_actives: bool = True) -> dict:
        d = {"t": round(self.t_wall, 4), "frame_key": self.frame_key, "scroll_x": self.scroll_x,
             "counters": self.counters}
        if with_actives:
            d["actives"] = {n: [[a.x, a.y, a.flags, list(a.values)] for a in lst] for n, lst in self.actives.items()}
        return d


class _MBI(ctypes.Structure):
    _fields_ = [("BaseAddress", ctypes.c_uint64), ("AllocationBase", ctypes.c_uint64),
                ("AllocationProtect", wintypes.DWORD), ("_a", wintypes.DWORD), ("RegionSize", ctypes.c_uint64),
                ("State", wintypes.DWORD), ("Protect", wintypes.DWORD), ("Type", wintypes.DWORD), ("_b", wintypes.DWORD)]


class ProcessMemory:
    """Minimal read-only Win32 process memory access."""

    def __init__(self, pid: int) -> None:
        self.pid = pid
        self._k32 = ctypes.WinDLL("kernel32", use_last_error=True)
        self._k32.OpenProcess.restype = wintypes.HANDLE
        self._k32.ReadProcessMemory.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.c_void_p,
                                                ctypes.c_size_t, ctypes.POINTER(ctypes.c_size_t)]
        self._k32.VirtualQueryEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p, ctypes.POINTER(_MBI), ctypes.c_size_t]
        self.handle = self._k32.OpenProcess(PROCESS_VM_READ | PROCESS_QUERY_INFORMATION, False, pid)
        if not self.handle:
            raise OSError(f"OpenProcess({pid}) failed: WinError {ctypes.get_last_error()}")

    def read(self, addr: int, size: int) -> Optional[bytes]:
        if addr <= 0 or size <= 0:
            return None
        buf = ctypes.create_string_buffer(size)
        got = ctypes.c_size_t()  # per call: the input thread reads the scroll while the control loop reads the state
        if not self._k32.ReadProcessMemory(self.handle, ctypes.c_void_p(addr), buf, size, ctypes.byref(got)):
            return None
        return buf.raw if got.value == size else None

    def u32(self, addr: int) -> Optional[int]:
        d = self.read(addr, 4)
        return struct.unpack("<I", d)[0] if d else None

    def i32(self, addr: int) -> Optional[int]:
        d = self.read(addr, 4)
        return struct.unpack("<i", d)[0] if d else None

    def alive(self) -> bool:
        code = wintypes.DWORD()
        self._k32.GetExitCodeProcess(self.handle, ctypes.byref(code))
        return code.value == 259  # STILL_ACTIVE

    def module_base(self, name: str) -> Optional[int]:
        psapi = ctypes.WinDLL("psapi")
        psapi.EnumProcessModulesEx.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.DWORD,
                                               ctypes.POINTER(wintypes.DWORD), wintypes.DWORD]
        psapi.GetModuleBaseNameW.argtypes = [wintypes.HANDLE, ctypes.c_void_p, wintypes.LPWSTR, wintypes.DWORD]
        mods = (ctypes.c_void_p * 1024)()
        need = wintypes.DWORD()
        if not psapi.EnumProcessModulesEx(self.handle, mods, ctypes.sizeof(mods), ctypes.byref(need), 0x03):
            return None
        buf = ctypes.create_unicode_buffer(260)
        for i in range(min(1024, need.value // ctypes.sizeof(ctypes.c_void_p))):
            if mods[i] and psapi.GetModuleBaseNameW(self.handle, mods[i], buf, 260) and buf.value.lower() == name.lower():
                return int(mods[i])
        return None

    def regions(self, max_size: int = 256 << 20) -> List[Tuple[int, int]]:
        out: List[Tuple[int, int]] = []
        addr, mbi = 0, _MBI()
        while addr < 0x7FFF0000 and self._k32.VirtualQueryEx(self.handle, ctypes.c_void_p(addr), ctypes.byref(mbi), ctypes.sizeof(mbi)):
            if (mbi.State == MEM_COMMIT and (mbi.Protect & PAGE_READABLE) and not (mbi.Protect & PAGE_GUARD)
                    and mbi.Type != MEM_IMAGE and mbi.RegionSize <= max_size):
                out.append((int(mbi.BaseAddress), int(mbi.RegionSize)))
            addr = int(mbi.BaseAddress) + int(mbi.RegionSize)
        return out

    def close(self) -> None:
        if self.handle:
            self._k32.CloseHandle(self.handle)
            self.handle = None


class _PageCache:
    """Reads every page the last snapshot used in one quick sweep, then serves reads from that copy.

    A detailed snapshot needs ~1,500 small reads (~15 ms), so the game steps halfway through it. The sweep takes well under a
    millisecond, which freezes one game step; pages not seen before are read directly and join the next sweep.
    """

    def __init__(self, mem: ProcessMemory) -> None:
        self.mem = mem
        self.want: set = set()
        self.misses = 0
        self._map: Dict[int, Tuple[bytes, int]] = {}

    def sweep(self) -> None:
        pages, self.want, self._map, self.misses = sorted(self.want), set(), {}, 0
        i = 0
        while i < len(pages):
            j = i
            while j + 1 < len(pages) and pages[j + 1] == pages[j] + 1:
                j += 1
            data = self.mem.read(pages[i] << 12, (j - i + 1) << 12)
            if data:
                for pg in pages[i:j + 1]:
                    self._map[pg] = (data, pages[i] << 12)
            i = j + 1

    def read(self, addr: int, size: int) -> Optional[bytes]:
        pg = addr >> 12
        self.want.add(pg)
        last = (addr + size - 1) >> 12
        if last != pg:
            self.want.update(range(pg + 1, last + 1))
        hit = self._map.get(pg)
        if hit is not None:
            at = addr - hit[1]
            if at + size <= len(hit[0]):
                return hit[0][at:at + size]
        self.misses += 1
        return self.mem.read(addr, size)

    def u32(self, addr: int) -> Optional[int]:
        d = self.read(addr, 4)
        return struct.unpack("<I", d)[0] if d else None

    def i32(self, addr: int) -> Optional[int]:
        d = self.read(addr, 4)
        return struct.unpack("<i", d)[0] if d else None


class _PowerThrottling(ctypes.Structure):
    _fields_ = [("version", ctypes.c_ulong), ("control", ctypes.c_ulong), ("state", ctypes.c_ulong)]


def raise_priority(high: bool = True) -> None:
    """Keep up with 60 game frames a second beside other work on the machine (simulations took the loop from 11 to 40 ms).

    Windows runs a program without a window in front on the processor's efficiency cores, whatever its priority: everything took
    twice as long there (2026-12-24). Opting out of "execution speed" throttling brings it to the fast ones."""
    k32 = ctypes.WinDLL("kernel32", use_last_error=True)
    k32.GetCurrentProcess.restype = ctypes.c_void_p
    me = ctypes.c_void_p(k32.GetCurrentProcess())
    k32.SetPriorityClass(me, 0x80 if high else 0x8000)  # HIGH / ABOVE_NORMAL
    fast = _PowerThrottling(1, 1, 0)  # ProcessPowerThrottling = 4: control EXECUTION_SPEED, state off
    k32.SetProcessInformation(me, 4, ctypes.byref(fast), ctypes.sizeof(fast))


def find_game(exe_name: Optional[str] = None) -> Tuple[Optional[int], Optional[str]]:
    """(process id, exe) of the running game: this one, or any build we can read."""
    import psutil

    names = {n.lower(): n for n in ([exe_name] if exe_name else BUILDS)}
    for p in psutil.process_iter(["name"]):
        n = names.get((p.info.get("name") or "").lower())
        if n is not None:
            return int(p.pid), n
    return None, None


def find_game_pid(exe_name: Optional[str] = None) -> Optional[int]:
    return find_game(exe_name)[0]


class UCNMemoryReader:
    """Attach to Steam UCN and snapshot every named counter/active once per call (read-only)."""

    def __init__(self, exe_name: Optional[str] = None, app_ptr_rva: Optional[int] = None,
                 active_names: Optional[Iterable[str]] = None, detail: bool = False,
                 detail_names: Iterable[str] = ()) -> None:
        self.want_exe, self.want_rva = exe_name, app_ptr_rva  # None: whichever build is running
        self.exe_name = exe_name or GAME_EXE
        self.app_ptr_rva, self.counter_off = BUILDS.get(self.exe_name, BUILDS[GAME_EXE])
        self.active_names = set(active_names) if active_names is not None else None
        self.detail = detail  # also read size, image and visibility of every active (for recordings)
        self.detail_names = frozenset(detail_names)  # or only of these (the live player needs a few)
        self._pages: Optional[_PageCache] = None
        self._objects: Dict[int, Tuple[bytes, bytes, ActiveObj]] = {}  # detail: address -> raw bytes and what they decode to
        self.mem: Optional[ProcessMemory] = None
        self.app: Optional[int] = None
        self._app_ptr: Optional[int] = None
        self._rh: Optional[int] = None
        self._names: Dict[int, str] = {}
        self._names_key: Optional[Tuple[int, int, int]] = None
        self._names_t = 0.0
        self._names_dirty = False
        self.names_retry_s = 0.25    # re-read the OI name table this soon after seeing an unnamed object
        self.names_refresh_s = 2.0   # and at least this often (cheap: ~50 KB)
        self.attach_info = ""

    # ---------- attach / discovery ----------
    def attach(self, scan_fallback: bool = True) -> bool:
        if self.mem is not None and self.mem.alive():
            return True
        self.close()
        pid, exe = find_game(self.want_exe)
        if pid is None:
            self.attach_info = f"{self.want_exe or ' / '.join(BUILDS)} not running"
            return False
        self.exe_name = exe
        self.app_ptr_rva, self.counter_off = BUILDS.get(exe, BUILDS[GAME_EXE])
        if self.want_rva is not None:
            self.app_ptr_rva = self.want_rva
        self.mem = ProcessMemory(pid)
        base = self.mem.module_base(self.exe_name)
        if base is not None:
            self._app_ptr = base + self.app_ptr_rva
            app = self.mem.u32(self._app_ptr)
            if app and self._rh_from_app(app):
                self.app = app
                self.attach_info = f"pid={pid} exe=0x{base:x} app=0x{app:x} (static pointer)"
                return True
        if scan_fallback:
            rh = self.scan_for_runheader()
            if rh:
                self.app = self.mem.u32(rh + RH_APP_OFF)
                self._app_ptr = None
                self.attach_info = f"pid={pid} app=0x{self.app:x} (heap scan)"
                return True
        self.attach_info = f"pid={pid}: Clickteam run-header not found"
        return bool(self.mem)

    def _rh_from_app(self, app: int) -> Optional[int]:
        assert self.mem is not None
        frame = self.mem.u32(app + APP_FRAME_OFF)
        rh = self.mem.u32(frame + FRAME_RH_OFF) if frame else None
        if rh and self.mem.u32(rh + RH_APP_OFF) == app:
            return rh
        return None

    def scan_for_runheader(self) -> Optional[int]:
        """Slow path: vote on run-headers referenced by self-pointing headerObjects across the heap."""
        assert self.mem is not None
        votes: collections.Counter = collections.Counter()
        for base, size in self.mem.regions():
            data = self.mem.read(base, size)
            if not data or len(data) < 16:
                continue
            words = array.array("I")
            words.frombytes(data[: len(data) // 4 * 4])
            for i in range(3, len(words)):
                if words[i] == base + (i - 3) * 4 and 0x80 < words[i - 2] < 0x2000:
                    votes[words[i - 1]] += 1
        for rh, _ in votes.most_common(8):
            if self._valid_rh(rh):
                return rh
        return None

    def _valid_rh(self, rh: int) -> bool:
        assert self.mem is not None
        lst = self.mem.u32(rh + RH_OBJLIST_OFF)
        if not lst:
            return False
        raw = self.mem.read(lst, 64 * 8) or b""
        ok = 0
        for i in range(len(raw) // 8):
            o = struct.unpack_from("<I", raw, i * 8)[0]
            if o and self.mem.u32(o + HO_SELF_OFF) == o and self.mem.u32(o + 8) == rh:
                ok += 1
        return ok >= 3

    def runheader(self) -> Optional[int]:
        if self.mem is None:
            return None
        if self._app_ptr is None and self.app is None:  # attached while the game was still starting: its module was not listed yet
            base = self.mem.module_base(self.exe_name)
            self._app_ptr = None if base is None else base + self.app_ptr_rva
        if self._app_ptr is not None:
            self.app = self.mem.u32(self._app_ptr) or self.app
        return self._rh_from_app(self.app) if self.app else None

    def scroll_x(self) -> Optional[int]:
        """Cheap single read of the current office scroll (game px, 0..580)."""
        if self.mem is None or self._rh is None:
            return None
        return self.mem.i32(self._rh + RH_SCROLL_X_OFF)

    def loop_count(self) -> Optional[int]:
        """Cheap single read of the game-loop counter (+1 per game frame)."""
        if self.mem is None or self._rh is None:
            return None
        return self.mem.u32(self._rh + RH_LOOP_OFF)

    # ---------- per-tick read ----------
    def _load_names(self, oil0: int, noi: int) -> Dict[int, str]:
        assert self.mem is not None
        names: Dict[int, str] = {}
        if not oil0 or not (0 < noi < 5000):
            return names
        blob = self.mem.read(oil0, noi * OIL_STRIDE) or b""
        for i in range(len(blob) // OIL_STRIDE):
            b = i * OIL_STRIDE
            oi = struct.unpack_from("<h", blob, b)[0]
            name = decode_utf16(blob[b + OIL_NAME_OFF: b + OIL_NAME_OFF + OIL_NAME_CHARS * 2])
            if name:
                names[oi] = name
        return names

    def _refresh_names(self, rh: int, now: float) -> None:
        """Reload the OI name table when the frame changes, after unnamed objects, or periodically.

        A new frame's run-header becomes reachable before Clickteam has filled its name table, so a
        table read during the frame transition can be empty; it must not stick for the whole night.
        """
        assert self.mem is not None
        raw_n = self.mem.read(rh + RH_NOI_OFF, 2)
        noi = struct.unpack("<h", raw_n)[0] if raw_n else 0
        key = (rh, self.mem.u32(rh + RH_OILIST_OFF) or 0, noi)
        age = now - self._names_t
        if key != self._names_key or (self._names_dirty and age >= self.names_retry_s) or age >= self.names_refresh_s:
            self._names = self._load_names(key[1], noi)
            self._names_key, self._names_t, self._names_dirty = key, now, False

    def snapshot(self) -> Optional[UCNSnapshot]:
        """Read every live counter (and actives, filtered by ``active_names``) of the current frame."""
        if self.mem is None and not self.attach():
            return None
        assert self.mem is not None
        t0 = time.perf_counter()
        rh = self.runheader()
        if rh is None:
            if not self.mem.alive():
                self.close()
            return None
        self._rh = rh
        self._refresh_names(rh, t0)
        mem = self.mem
        loop, t0 = mem.u32(rh + RH_LOOP_OFF) or 0, time.perf_counter()
        torn = False
        if self.detail:
            if self._pages is None or self._pages.mem is not mem:
                self._pages, self._objects = _PageCache(mem), {}
            self._pages.sweep()
            torn = (mem.u32(rh + RH_LOOP_OFF) or 0) != loop
            mem = self._pages
        max_obj = mem.u32(rh + RH_MAXOBJECTS_OFF) or 0
        lst = mem.u32(rh + RH_OBJLIST_OFF)
        scroll = mem.i32(rh + RH_SCROLL_X_OFF) or 0
        if not lst or not (0 < max_obj <= 20000):
            return None
        slots = mem.read(lst, max_obj * 8)
        if not slots:
            return None
        snap = UCNSnapshot(t_wall=time.time(), frame_key=rh, scroll_x=int(scroll), loop=loop,
                           timer_ms=mem.u32(rh + RH_TIMER_MS_OFF) or 0, t_read=t0)
        want = self.active_names
        objects: Dict[int, Tuple[bytes, bytes, ActiveObj]] = {}
        for i in range(max_obj):
            o = struct.unpack_from("<I", slots, i * 8)[0]
            if not o:
                continue
            body = (mem.read(o, HO_DETAIL_SIZE) if self.detail else None) or b""
            hdr = body or mem.read(o, HO_SIZE)
            if not hdr or struct.unpack_from("<I", hdr, HO_SELF_OFF)[0] != o:
                continue
            oi = struct.unpack_from("<h", hdr, HO_OI_OFF)[0]
            otype = struct.unpack_from("<h", hdr, HO_TYPE_OFF)[0]
            name = self._names.get(oi)
            if name is None:
                name = f"oi{oi}"
                self._names_dirty = True
            if otype == OBJ_COUNTER:
                raw = body[self.counter_off:self.counter_off + CVALUE_SIZE] if self.counter_off + CVALUE_SIZE <= len(body) else mem.read(o + self.counter_off, CVALUE_SIZE)
                if raw:
                    snap.counters[name] = decode_counter(raw)
            elif otype == OBJ_ACTIVE and (want is None or name in want):
                if not body and name in self.detail_names:
                    body = mem.read(o, HO_DETAIL_SIZE) or b""
                raw_values = b""
                offv = struct.unpack_from("<i", hdr, HO_OFFSET_VALUE_OFF)[0]
                if 0 < offv < 0x4000:
                    rv = body[offv:offv + 8] if offv + 8 <= len(body) else mem.read(o + offv, 8)
                    if rv:
                        pv, nv = struct.unpack("<II", rv)
                        if pv and 0 < nv <= 64:
                            raw_values = mem.read(pv, nv * CVALUE_SIZE) or b""
                old = self._objects.get(o) if body else None
                if old is not None and old[0] == body and old[1] == raw_values and old[2].name == name:
                    act = old[2]  # most objects stand still: decoding only what changed keeps up with 60 loops a second
                else:
                    act = self._decode_active(name, hdr, body, raw_values)
                if body:
                    objects[o] = (body, raw_values, act)
                snap.actives.setdefault(name, []).append(act)
        self._objects = objects
        if not self.detail or self._pages.misses:
            torn = torn or (self.mem.u32(rh + RH_LOOP_OFF) or 0) != loop
        snap.torn = torn
        snap.read_ms = (time.perf_counter() - t0) * 1000.0
        return snap

    def value_address(self, name: str, idx: int) -> Optional[int]:
        """Where an active object keeps one of its alterable values, for ``quick_value``. Good for as long as the object lives."""
        mem = self.mem
        if mem is None or self._rh is None:
            return None
        lst, n = mem.u32(self._rh + RH_OBJLIST_OFF), mem.u32(self._rh + RH_MAXOBJECTS_OFF) or 0
        slots = mem.read(lst, n * 8) if lst and n <= 20000 else None
        for i in range(n if slots else 0):
            o = struct.unpack_from("<I", slots, i * 8)[0]
            hdr = mem.read(o, HO_SIZE) if o else None
            if not hdr or struct.unpack_from("<I", hdr, HO_SELF_OFF)[0] != o or self._names.get(struct.unpack_from("<h", hdr, HO_OI_OFF)[0]) != name:
                continue
            offv = struct.unpack_from("<i", hdr, HO_OFFSET_VALUE_OFF)[0]
            rv = mem.read(o + offv, 8) if 0 < offv < 0x4000 else None
            pv, nv = struct.unpack("<II", rv) if rv else (0, 0)
            return pv + idx * CVALUE_SIZE if pv and idx < nv <= 64 else None
        return None

    def quick_value(self, addr: int) -> Tuple[int, Number]:
        """(game loop, value) in some twenty microseconds: a snapshot takes a third of a game loop, too long to hit a certain one."""
        while True:
            loop = self.loop_count() or 0
            v = decode_cvalues(self.mem.read(addr, CVALUE_SIZE) or bytes(CVALUE_SIZE))[0]
            if (self.loop_count() or 0) == loop:
                return loop, v

    @staticmethod
    def _decode_active(name: str, hdr: bytes, body: bytes, raw_values: bytes) -> ActiveObj:
        drawn = {}
        if body:
            hot_x, hot_y, w, h = struct.unpack_from("<4i", body, 0x58)
            effect, param, sprite = struct.unpack_from("<IIH", body, 0x236)
            drawn = dict(hot_x=hot_x, hot_y=hot_y, w=w, h=h, layer=struct.unpack_from("<i", body, 0x84)[0],
                         image=struct.unpack_from("<i", body, 0xDC)[0], sprite=sprite, effect=effect, effect_param=param)
        return ActiveObj(name=name, x=struct.unpack_from("<i", hdr, HO_X_OFF)[0], y=struct.unpack_from("<i", hdr, HO_Y_OFF)[0],
                         flags=struct.unpack_from("<H", hdr, HO_FLAGS_OFF)[0], values=decode_cvalues(raw_values), **drawn)

    def close(self) -> None:
        if self.mem is not None:
            self.mem.close()
        self.mem = None
        self._pages, self._objects = None, {}
        self.app = None
        self._rh = None
        self._names = {}
        self._names_key = None


# ---------------- CLI: attach, dump, watch ----------------
_NOISY_COUNTERS = {"minutes", "tens", "seconds", "tenths", "real power left", "power left 2", "power left 3", "test 4", "odds"}


def _fmt_counters(c: Dict[str, Number], keys: Sequence[str]) -> str:
    return " | ".join(f"{k}={c[k]:g}" if isinstance(c[k], float) else f"{k}={c[k]}" for k in keys)


def main(argv: Optional[Sequence[str]] = None) -> None:
    p = argparse.ArgumentParser(description="Read Steam Ultimate Custom Night's live game state (read-only).")
    p.add_argument("--dump", type=str, default="", help="Write one full snapshot (counters + actives) as JSON to this path")
    p.add_argument("--watch", action="store_true", help="Print every counter change live (Ctrl+C to stop)")
    p.add_argument("--hz", type=float, default=30.0, help="Watch poll rate")
    args = p.parse_args(argv)

    reader = UCNMemoryReader()
    while not reader.attach():
        print(f"[ucn-memory] waiting: {reader.attach_info}")
        time.sleep(1.0)
    print(f"[ucn-memory] attached {reader.attach_info}")
    snap = reader.snapshot()
    if snap is None:
        print("[ucn-memory] no frame yet")
        return
    n_act = sum(len(v) for v in snap.actives.values())
    print(f"[ucn-memory] frame=0x{snap.frame_key:x} night={snap.in_night} counters={len(snap.counters)} "
          f"actives={n_act} scroll={snap.scroll_x} read={snap.read_ms:.2f}ms")
    print(_fmt_counters(snap.counters, sorted(snap.counters)))
    if args.dump:
        with open(args.dump, "w", encoding="utf-8") as fh:
            json.dump(snap.to_json(), fh)
        print(f"[ucn-memory] wrote {args.dump}")
    if not args.watch:
        return
    prev = snap.counters
    try:
        while True:
            time.sleep(1.0 / args.hz)
            s = reader.snapshot()
            if s is None:
                continue
            changed = [k for k in sorted(s.counters) if k not in _NOISY_COUNTERS and s.counters[k] != prev.get(k)]
            if changed:
                tag = f"{s.clock_sec:6.1f}s" if s.in_night else " menu "
                print(f"[{tag}] " + " | ".join(f"{k}: {prev.get(k)} -> {s.counters[k]}" for k in changed), flush=True)
            prev = s.counters
    except KeyboardInterrupt:
        pass
    finally:
        reader.close()


if __name__ == "__main__":
    main(sys.argv[1:])
