"""Fast Win32 window locator and 60 FPS BitBlt screen capture for Steam Ultimate Custom Night."""

from __future__ import annotations

import ctypes
import time
from ctypes import wintypes
from dataclasses import dataclass
from typing import Optional, Tuple

import cv2
import numpy as np
import win32gui

from ucnrl.bridge.coords import BASE_H, BASE_W

# Enable DPI awareness so GetClientRect & SendInput use exact physical screen pixels
try:
    ctypes.windll.shcore.SetProcessDpiAwareness(2)  # PROCESS_PER_MONITOR_DPI_AWARE
except Exception:
    try:
        ctypes.windll.user32.SetProcessDPIAware()
    except Exception:
        pass

user32 = ctypes.windll.user32
gdi32 = ctypes.windll.gdi32

_f = ctypes.c_longlong()
ctypes.windll.kernel32.QueryPerformanceFrequency(ctypes.byref(_f))
_QPC_HZ = float(_f.value)  # time.perf_counter() reads the same counter

SRCCOPY = 0x00CC0020
BI_RGB = 0
DIB_RGB_COLORS = 0


class BITMAPINFOHEADER(ctypes.Structure):
    _fields_ = [
        ("biSize", wintypes.DWORD),
        ("biWidth", wintypes.LONG),
        ("biHeight", wintypes.LONG),
        ("biPlanes", wintypes.WORD),
        ("biBitCount", wintypes.WORD),
        ("biCompression", wintypes.DWORD),
        ("biSizeImage", wintypes.DWORD),
        ("biXPelsPerMeter", wintypes.LONG),
        ("biYPelsPerMeter", wintypes.LONG),
        ("biClrUsed", wintypes.DWORD),
        ("biClrImportant", wintypes.DWORD),
    ]


class BITMAPINFO(ctypes.Structure):
    _fields_ = [
        ("bmiHeader", BITMAPINFOHEADER),
        ("bmiColors", wintypes.DWORD * 3),
    ]


@dataclass
class WindowInfo:
    hwnd: int
    title: str
    client_rect: Tuple[int, int, int, int]   # (x, y, w, h) desktop pixels
    content_rect: Tuple[int, int, int, int]  # exact 16:9 game area inside client_rect


def find_ucn_window(title_substr: str = "Ultimate Custom Night") -> Optional[WindowInfo]:
    """Locate the running Steam Ultimate Custom Night window and compute its exact 16:9 content rect."""
    matches = []

    def _cb(hwnd, _):
        if not win32gui.IsWindowVisible(hwnd):
            return True
        title = win32gui.GetWindowText(hwnd) or ""
        if title_substr.lower() in title.lower():
            matches.append((hwnd, title))
        return True

    win32gui.EnumWindows(_cb, None)
    if not matches:
        return None

    return window_info(*matches[0])


def window_info(hwnd: int, title: str = "") -> Optional[WindowInfo]:
    """Where a window's picture is right now (None: minimized or gone)."""
    try:
        left, top, right, bottom = win32gui.GetClientRect(hwnd)
    except Exception:
        return None
    cw, ch = right - left, bottom - top
    if cw <= 0 or ch <= 0:
        return None
    sx, sy = win32gui.ClientToScreen(hwnd, (left, top))

    # Fit exact 16:9 (1280x720) Clickteam viewport inside client rect (handles ultrawide/16:10 letterbox)
    target_ar = BASE_W / float(BASE_H)
    cur_ar = cw / float(ch)
    if cur_ar > target_ar + 1e-3:
        gw = int(round(ch * target_ar))
        gh = ch
        gx = sx + (cw - gw) // 2
        gy = sy
    elif cur_ar < target_ar - 1e-3:
        gw = cw
        gh = int(round(cw / target_ar))
        gx = sx
        gy = sy + (ch - gh) // 2
    else:
        gx, gy, gw, gh = sx, sy, cw, ch

    return WindowInfo(
        hwnd=hwnd,
        title=title,
        client_rect=(sx, sy, cw, ch),
        content_rect=(gx, gy, gw, gh),
    )


def to_base_size(img: np.ndarray, size: Tuple[int, int] = (BASE_W, BASE_H)) -> np.ndarray:
    """Resize a captured frame to 1280x720 (or ``size``). An exact 2x reduction uses INTER_LINEAR, which samples
    midway between source pixels and so equals INTER_AREA's 2x2 box average at ~10x the speed."""
    h, w = img.shape[:2]
    if (w, h) == size:
        return np.ascontiguousarray(img)
    exact_half = (w, h) == (2 * size[0], 2 * size[1])
    return cv2.resize(img, size, interpolation=cv2.INTER_LINEAR if exact_half or w < size[0] else cv2.INTER_AREA)


class DXGIScreenCapturer:
    """DXGI Desktop Duplication capture (~2 ms for 2560x1440 vs ~25 ms for GDI BitBlt).

    Same ``grab_1280x720(content_rect)`` API as :class:`Win32ScreenCapturer`. The duplication camera is
    created lazily on the first grab so it lives on the thread that uses it.  ``grab`` waits up to
    ``wait_new_s`` for the next desktop frame, which paces a capture loop to the game's own 60 FPS.

    Duplication returns brighter, more saturated pixels than GDI on some display setups (HDR / SDR
    brightness), and every detector threshold and template was calibrated on GDI frames.  With
    ``match_gdi`` the first grabs pair DXGI and GDI frames of the same screen, fit a 256-entry tone
    curve DXGI -> GDI (mean abs error ~2 levels), and apply it with ``cv2.LUT`` (<1 ms).  Until that
    fit succeeds, GDI frames are returned, so colors are never off.

    On an HDR desktop the 8-bit duplicate has lost everything above mid grey, and the curve only makes that darker: good
    enough for the eyes, which were trained on it, but not to look at. ``true_colors`` (the film) duplicates the desktop's half
    floats instead (hdr.py) and needs no curve; the eyes must not use it before they are trained on such pictures.
    """

    backend = "dxgi"

    def __init__(self, wait_new_s: float = 0.02, match_gdi: bool = True, size: Tuple[int, int] = (BASE_W, BASE_H),
                 true_colors: bool = False) -> None:
        import dxcam  # optional dependency: pip install dxcam

        self._dxcam = dxcam
        self.size = size  # of the pictures; only the film (film.py) wants another one than 1280x720
        self.wait_new_s = wait_new_s
        self.true_colors = true_colors
        self.match_gdi = match_gdi and not true_colors
        self._looked = 0.0
        self._lut: Optional[np.ndarray] = None
        self._gdi: Optional["Win32ScreenCapturer"] = None
        self._next_fit = 0.0
        self._cam = None
        self._cam_key: Optional[Tuple[int, int]] = None
        self._origin = (0, 0)
        self._size = (0, 0)
        self._last: Optional[np.ndarray] = None
        self.fresh = False  # the last grab returned a new picture (not a repeat after a timeout or a pointer move)
        self.present_t = 0.0  # perf_counter time Windows presented it (0 = unknown, e.g. GDI)
        self._fallback: Optional["Win32ScreenCapturer"] = None

    def _output_for(self, cx: int, cy: int) -> Tuple[int, int, Tuple[int, int], Tuple[int, int]]:
        factory = getattr(self._dxcam, "__factory", None)
        if factory is not None:
            for didx, outputs in enumerate(factory.outputs):
                for oidx, out in enumerate(outputs):
                    out.update_desc()
                    r = out.desc.DesktopCoordinates
                    if r.left <= cx < r.right and r.top <= cy < r.bottom:
                        return didx, oidx, (r.left, r.top), (r.right - r.left, r.bottom - r.top)
        cam = self._dxcam.create(output_color="BGR")  # primary output fallback
        return 0, -1, (0, 0), (cam.width, cam.height)

    def _ensure_camera(self, content_rect: Tuple[int, int, int, int]) -> None:
        x, y, w, h = content_rect
        didx, oidx, origin, size = self._output_for(x + w // 2, y + h // 2)
        if self._cam is not None and self._cam_key == (didx, oidx):
            if self.true_colors and time.perf_counter() - self._looked > 5.0:
                self._looked = time.perf_counter()
                self._cam.look_again()
            return
        self.close()
        if self.true_colors:
            from ucnrl.bridge.hdr import TrueColorCamera

            factory = getattr(self._dxcam, "__factory")
            self._cam = TrueColorCamera(factory.outputs[didx][max(oidx, 0)], factory.devices[didx], None, "BGR")
            time.sleep(0.1)  # as dxcam.create does: the first picture takes a moment
            self.backend = "dxgi (HDR)" if self._cam.white is not None else "dxgi"
        else:
            self._cam = self._dxcam.create(device_idx=didx, output_idx=None if oidx < 0 else oidx, output_color="BGR")
        self._cam_key, self._origin, self._size = (didx, oidx), origin, size

    def grab_1280x720(self, content_rect: Tuple[int, int, int, int]) -> np.ndarray:
        if self._fallback is not None:
            return self._fallback.grab_1280x720(content_rect)
        try:
            frame = self._grab_dxgi(content_rect)
            if not self.match_gdi:
                return frame
            if self._lut is None:
                now = time.perf_counter()
                if now >= self._next_fit:
                    self._next_fit = now + 2.0
                    self._lut = self._fit_gdi_lut(content_rect)
                    if self._lut is not None:
                        self.backend = "dxgi (GDI-matched colors)"
                if self._lut is None:
                    return self._gdi_capturer().grab_1280x720(content_rect)
            return cv2.LUT(frame, self._lut)
        except Exception as exc:  # duplication unavailable (exclusive fullscreen, RDP, driver): use GDI
            print(f"[capture] DXGI duplication failed ({exc!r}); falling back to GDI BitBlt")
            self.close()
            self._fallback = Win32ScreenCapturer(self.size)
            self.backend = "gdi (dxgi failed)"
            return self._fallback.grab_1280x720(content_rect)

    def _gdi_capturer(self) -> "Win32ScreenCapturer":
        if self._gdi is None:
            self._gdi = Win32ScreenCapturer(self.size)
        return self._gdi

    def _fit_gdi_lut(self, content_rect: Tuple[int, int, int, int], rounds: int = 3) -> Optional[np.ndarray]:
        """Fit a DXGI -> GDI tone curve from pixels that stayed still across a DXGI/GDI/DXGI grab."""
        gdi = self._gdi_capturer()
        xs, ys = [], []
        for _ in range(rounds):
            a = self._grab_dxgi(content_rect).copy()
            b = gdi.grab_1280x720(content_rect)
            a2 = self._grab_dxgi(content_rect)
            still = np.abs(a.astype(np.int16) - a2.astype(np.int16)).sum(axis=2) < 6
            xs.append(a[still].ravel())
            ys.append(b[still].ravel())
        x = np.concatenate(xs).astype(np.int64)
        y = np.concatenate(ys).astype(np.float64)
        n = np.bincount(x, minlength=256)
        mean = np.bincount(x, weights=y, minlength=256) / np.maximum(n, 1)
        keep = np.abs(y - mean[x]) <= 12.0  # drop pairs broken by animation between the grabs
        n = np.bincount(x[keep], minlength=256)
        mean = np.bincount(x[keep], weights=y[keep], minlength=256) / np.maximum(n, 1)
        ok = n >= 50
        if ok.sum() < 40 or np.flatnonzero(ok).max() < 150:
            return None  # screen too dark/flat to fit (e.g. loading); retry later
        v = np.flatnonzero(ok)
        lut = np.interp(np.arange(256), v, mean[ok])
        if v[-1] < 255 and len(v) >= 8:  # extend the top linearly instead of clamping
            slope = (mean[v[-1]] - mean[v[-8]]) / max(1, v[-1] - v[-8])
            top = np.arange(v[-1] + 1, 256)
            lut[top] = mean[v[-1]] + slope * (top - v[-1])
        lut = np.maximum.accumulate(np.clip(lut, 0, 255))
        return np.round(lut).astype(np.uint8)

    def _grab_dxgi(self, content_rect: Tuple[int, int, int, int]) -> np.ndarray:
        self._ensure_camera(content_rect)
        x, y, w, h = content_rect
        ox, oy = self._origin
        ow, oh = self._size
        left, top = max(0, x - ox), max(0, y - oy)
        region = (left, top, min(ow, left + w), min(oh, top + h))
        frame = self._cam.grab(region=region, new_frame_only=True)
        t_end = time.perf_counter() + self.wait_new_s
        while frame is None and time.perf_counter() < t_end:
            time.sleep(0.001)
            frame = self._cam.grab(region=region, new_frame_only=True)
        dup = getattr(self._cam, "_duplicator", None)
        # Windows also reports pointer moves over an unchanged picture; those accumulate no frames
        self.fresh = frame is not None and getattr(dup, "accumulated_frames", 1) != 0
        if frame is None:
            if self._last is not None:
                return self._last
            frame = self._cam.grab(region=region, new_frame_only=False)
            if frame is None:
                raise RuntimeError("DXGI duplication returned no frame")
        self.present_t = (getattr(dup, "latest_frame_ticks", 0) or 0) / _QPC_HZ
        self._last = to_base_size(frame, self.size)
        return self._last

    def close(self) -> None:
        if self._cam is not None:
            try:
                self._cam.release()
            except Exception:
                pass
            self._cam = None
            self._cam_key = None
        if self._fallback is not None:
            self._fallback.close()
        if self._gdi is not None:
            self._gdi.close()
            self._gdi = None


def create_capturer(prefer: str = "auto", size: Tuple[int, int] = (BASE_W, BASE_H), true_colors: bool = False):
    """DXGI duplication when ``dxcam`` is installed and works, GDI BitBlt otherwise. ``true_colors``: for people to look at, see DXGIScreenCapturer."""
    if prefer in ("auto", "dxgi"):
        try:
            return DXGIScreenCapturer(size=size, true_colors=true_colors)
        except Exception:
            if prefer == "dxgi":
                raise
    return Win32ScreenCapturer(size)


class Win32ScreenCapturer:
    """Zero-dependency 60 FPS desktop region capturer via Win32 GDI BitBlt."""

    def __init__(self, size: Tuple[int, int] = (BASE_W, BASE_H)) -> None:
        self.size = size
        self._hdc_src = user32.GetDC(0)
        self._hdc_mem = gdi32.CreateCompatibleDC(self._hdc_src)
        self._hbmp = None
        self._w = 0
        self._h = 0
        self._buf = None
        self._bmi = BITMAPINFO()

    def _ensure_bitmap(self, w: int, h: int) -> None:
        if self._hbmp is not None and self._w == w and self._h == h:
            return
        if self._hbmp is not None:
            gdi32.DeleteObject(self._hbmp)
        self._hbmp = gdi32.CreateCompatibleBitmap(self._hdc_src, w, h)
        gdi32.SelectObject(self._hdc_mem, self._hbmp)
        self._w, self._h = w, h
        self._buf = (ctypes.c_ubyte * (w * h * 4))()
        hdr = self._bmi.bmiHeader
        hdr.biSize = ctypes.sizeof(BITMAPINFOHEADER)
        hdr.biWidth = w
        hdr.biHeight = -h  # top-down DIB
        hdr.biPlanes = 1
        hdr.biBitCount = 32
        hdr.biCompression = BI_RGB
        hdr.biSizeImage = w * h * 4

    backend = "gdi"

    def grab_1280x720(self, content_rect: Tuple[int, int, int, int]) -> np.ndarray:
        """Capture `content_rect` and return contiguous `(720, 1280, 3)` uint8 BGR image."""
        x, y, w, h = content_rect
        self._ensure_bitmap(w, h)
        gdi32.BitBlt(self._hdc_mem, 0, 0, w, h, self._hdc_src, x, y, SRCCOPY)
        gdi32.GetDIBits(self._hdc_mem, self._hbmp, 0, h, self._buf, ctypes.byref(self._bmi), DIB_RGB_COLORS)
        bgra = np.frombuffer(self._buf, dtype=np.uint8).reshape((h, w, 4))
        return cv2.cvtColor(to_base_size(bgra, self.size), cv2.COLOR_BGRA2BGR)

    def close(self) -> None:
        if self._hbmp is not None:
            gdi32.DeleteObject(self._hbmp)
            self._hbmp = None
        if self._hdc_mem:
            gdi32.DeleteDC(self._hdc_mem)
            self._hdc_mem = None
        if self._hdc_src:
            user32.ReleaseDC(0, self._hdc_src)
            self._hdc_src = None
