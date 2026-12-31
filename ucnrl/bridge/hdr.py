"""Pictures of an HDR desktop with the colours the game drew.

With HDR on, Windows keeps the desktop as light: half floats, 1.0 = 80 nits. Ordinary (SDR) white lies where the "SDR content brightness" slider puts
it, at 284 nits for instance, i.e. at 3.55. Whoever asks for a duplicate in 8 bits gets everything above 1.0 cut off: of the greys 0 to 255
those from about 145 on are all white, each colour channel for itself, and what is cut off no tone curve brings back. So this camera asks for the half floats,
divides them by the light of white and turns them back into the 8 bits they came from.

Needs ``dxcam``; ``capture.DXGIScreenCapturer`` with ``true_colors`` uses it. On a screen without HDR it is an ordinary dxcam camera.
"""

from __future__ import annotations

import ctypes
import struct
from typing import Any, Optional

import cv2
import numpy as np
from dxcam._libs.dxgi import DXGI_MAPPED_RECT, DXGI_OUTDUPL_FLAG_NONE, IDXGIOutput5
from dxcam.core.dxgi_duplicator import DXGIDuplicator
from dxcam.core.stagesurf import StageSurface
from dxcam.dxcam import DXCamera

R16G16B16A16_FLOAT = 10


def sdr_white(device: str) -> Optional[float]:
    r"""What ordinary white is in the half floats of this screen (``\\.\DISPLAY1``); None: HDR is off, or this isn't Windows 10 or later."""
    user32 = ctypes.windll.user32
    n_paths, n_modes = ctypes.c_uint(), ctypes.c_uint()
    if user32.GetDisplayConfigBufferSizes(2, ctypes.byref(n_paths), ctypes.byref(n_modes)):  # 2: the screens in use
        return None
    paths, modes = ctypes.create_string_buffer(72 * n_paths.value), ctypes.create_string_buffer(64 * n_modes.value)
    if user32.QueryDisplayConfig(2, ctypes.byref(n_paths), paths, ctypes.byref(n_modes), modes, None):
        return None

    def ask(kind: int, size: int, who: bytes) -> Optional[bytes]:
        """DisplayConfigGetDeviceInfo; who: adapter (8 bytes) and id (4) of a source or a target."""
        buf = ctypes.create_string_buffer(struct.pack("<II", kind, size) + who, size)
        return None if user32.DisplayConfigGetDeviceInfo(buf) else buf.raw

    for k in range(n_paths.value):
        path = paths.raw[72 * k: 72 * (k + 1)]
        source, target = path[:12], path[20:32]
        name = ask(1, 84, source)
        if name is None or name[20:].decode("utf-16-le", "replace").split("\0")[0] != device:
            continue
        colour, white = ask(9, 32, target), ask(11, 24, target)
        if colour is None or not struct.unpack_from("<I", colour, 20)[0] & 2:
            return None
        if white is None:  # (with a guess the picture would be the clipped one again)
            raise OSError(f"HDR is on for {device}, but Windows doesn't say how bright white is")
        return struct.unpack_from("<I", white, 20)[0] / 1000.0
    return None


def to_srgb(white: float) -> np.ndarray:
    """Table from the bits of a half float (as uint16) to the 8 bits of an ordinary picture."""
    light = np.arange(65536, dtype=np.uint16).view(np.float16).astype(np.float64)
    x = np.clip(np.nan_to_num(light, nan=0.0) / white, 0.0, 1.0)
    return np.round(255.0 * np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)).astype(np.uint8)


class FloatDuplicator(DXGIDuplicator):
    """Gets the desktop as half floats, or raises: the 8 bits that dxcam would fall back to are the wrong colours."""

    def _duplicate_output(self, output: Any, device: Any) -> None:
        formats = (ctypes.c_uint * 1)(R16G16B16A16_FLOAT)
        output.output.QueryInterface(IDXGIOutput5).DuplicateOutput1(
            ctypes.cast(device.device, ctypes.c_void_p), DXGI_OUTDUPL_FLAG_NONE, 1, formats, ctypes.byref(self.duplicator))


class FloatSurface(StageSurface):
    """Takes half floats and hands out the 8-bit BGRA picture that the rest of dxcam expects."""

    table: np.ndarray
    _bgra: Optional[np.ndarray] = None

    def map(self) -> DXGI_MAPPED_RECT:
        rect = super().map()
        try:
            bits = np.ctypeslib.as_array(rect.pBits, shape=(self.height, rect.Pitch)).view(np.uint16)
            rgba = cv2.LUT(bits.reshape(self.height, -1, 4)[:, :self.width], self.table)
        finally:
            super().unmap()
        self._bgra = cv2.cvtColor(rgba, cv2.COLOR_RGBA2BGRA)
        return DXGI_MAPPED_RECT(self.width * 4, self._bgra.ctypes.data_as(ctypes.POINTER(ctypes.c_ubyte)))

    def unmap(self) -> None:
        pass  # done in ``map``


class TrueColorCamera(DXCamera):
    """dxcam's camera, but with the right colours when HDR is on."""

    white: Optional[float] = None

    def _create_duplicator(self) -> Any:  # also called when HDR is switched on or off
        self.white = sdr_white(self._output.devicename)
        self._stagesurf.release()
        if self.white is None:
            self._stagesurf = StageSurface(output=self._output, device=self._device)
            return super()._create_duplicator()
        self._stagesurf = FloatSurface(dxgi_format=R16G16B16A16_FLOAT, output=self._output, device=self._device)
        self._stagesurf.table = to_srgb(self.white)
        return FloatDuplicator(output=self._output, device=self._device)

    def look_again(self) -> None:
        """The brightness slider may have been moved."""
        try:
            white = sdr_white(self._output.devicename)
        except OSError:
            return
        if self.white is not None and white is not None and white != self.white:
            self.white, self._stagesurf.table = white, to_srgb(white)
