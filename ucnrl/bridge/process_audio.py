"""Record one process's own stereo sound (Windows process loopback), with sample-accurate timestamps.

The desktop loopback in ``audio.py`` hears everything the PC plays: Discord, music, another game. A recording used to
teach the model what UCN sounds like must contain UCN only, so this captures the audio of the game's process tree
(``ActivateAudioInterfaceAsync`` with ``AUDIOCLIENT_ACTIVATION_TYPE_PROCESS_LOOPBACK``, Windows 10 build 20348 or later).
Every packet carries the performance-counter time of its first sample, the same clock ``time.perf_counter()`` reads, so
sound, video and game state line up without guessing.
"""

from __future__ import annotations

import ctypes
import threading
import time
from ctypes import wintypes
from typing import Callable, Optional

import comtypes
import numpy as np
from comtypes import COMMETHOD, GUID, HRESULT, COMObject, IUnknown

RATE, CHANNELS = 48000, 2
_LOOPBACK, _EVENT = 0x00020000, 0x00040000  # AUDCLNT_STREAMFLAGS_*
_FLAG_DISCONTINUITY, _FLAG_SILENT = 0x1, 0x2  # AUDCLNT_BUFFERFLAGS_*
_DEVICE = "VAD\\Process_Loopback"


class _IAgileObject(IUnknown):
    _iid_ = GUID("{94EA2B94-E9CC-49E0-C0FF-EE64CA8F5B90}")
    _methods_ = []


class _IAsyncOperation(IUnknown):
    _iid_ = GUID("{72A22D78-CDE4-431D-B8CC-843A71199B6D}")
    _methods_ = [COMMETHOD([], HRESULT, "GetActivateResult", (["in"], ctypes.POINTER(ctypes.c_long), "hr"),
                           (["in"], ctypes.POINTER(ctypes.POINTER(IUnknown)), "iface"))]


class _ICompletionHandler(IUnknown):
    _iid_ = GUID("{41D949AB-9862-444A-80F6-C261334DA5EB}")
    _methods_ = [COMMETHOD([], HRESULT, "ActivateCompleted", (["in"], ctypes.POINTER(_IAsyncOperation), "op"))]


class _WAVEFORMATEX(ctypes.Structure):
    _pack_ = 1
    _fields_ = [("wFormatTag", wintypes.WORD), ("nChannels", wintypes.WORD), ("nSamplesPerSec", wintypes.DWORD),
                ("nAvgBytesPerSec", wintypes.DWORD), ("nBlockAlign", wintypes.WORD), ("wBitsPerSample", wintypes.WORD),
                ("cbSize", wintypes.WORD)]


class _IAudioClient(IUnknown):
    _iid_ = GUID("{1CB9AD4C-DBFA-4C32-B178-C2F568A703B2}")
    _methods_ = [
        COMMETHOD([], HRESULT, "Initialize", (["in"], wintypes.DWORD, "mode"), (["in"], wintypes.DWORD, "flags"),
                  (["in"], ctypes.c_longlong, "dur"), (["in"], ctypes.c_longlong, "period"),
                  (["in"], ctypes.POINTER(_WAVEFORMATEX), "fmt"), (["in"], ctypes.c_void_p, "session")),
        COMMETHOD([], HRESULT, "GetBufferSize", (["out"], ctypes.POINTER(ctypes.c_uint32), "n")),
        COMMETHOD([], HRESULT, "GetStreamLatency", (["out"], ctypes.POINTER(ctypes.c_longlong), "t")),
        COMMETHOD([], HRESULT, "GetCurrentPadding", (["out"], ctypes.POINTER(ctypes.c_uint32), "n")),
        COMMETHOD([], HRESULT, "IsFormatSupported", (["in"], wintypes.DWORD, "mode"),
                  (["in"], ctypes.POINTER(_WAVEFORMATEX), "fmt"), (["in"], ctypes.c_void_p, "closest")),
        COMMETHOD([], HRESULT, "GetMixFormat", (["in"], ctypes.c_void_p, "fmt")),
        COMMETHOD([], HRESULT, "GetDevicePeriod", (["in"], ctypes.c_void_p, "d"), (["in"], ctypes.c_void_p, "m")),
        COMMETHOD([], HRESULT, "Start"),
        COMMETHOD([], HRESULT, "Stop"),
        COMMETHOD([], HRESULT, "Reset"),
        COMMETHOD([], HRESULT, "SetEventHandle", (["in"], wintypes.HANDLE, "h")),
        COMMETHOD([], HRESULT, "GetService", (["in"], ctypes.POINTER(GUID), "iid"),
                  (["in"], ctypes.POINTER(ctypes.c_void_p), "out")),
    ]


class _IAudioCaptureClient(IUnknown):
    _iid_ = GUID("{C8ADBD64-E71E-48A0-A4DE-185C395CD317}")
    _methods_ = [
        COMMETHOD([], HRESULT, "GetBuffer", (["in"], ctypes.POINTER(ctypes.c_void_p), "data"),
                  (["in"], ctypes.POINTER(ctypes.c_uint32), "frames"), (["in"], ctypes.POINTER(wintypes.DWORD), "flags"),
                  (["in"], ctypes.POINTER(ctypes.c_uint64), "devpos"), (["in"], ctypes.POINTER(ctypes.c_uint64), "qpc")),
        COMMETHOD([], HRESULT, "ReleaseBuffer", (["in"], ctypes.c_uint32, "frames")),
        COMMETHOD([], HRESULT, "GetNextPacketSize", (["in"], ctypes.POINTER(ctypes.c_uint32), "frames")),
    ]


class _ActivationParams(ctypes.Structure):  # AUDIOCLIENT_ACTIVATION_PARAMS, process loopback, target + its children
    _fields_ = [("type", ctypes.c_int), ("pid", wintypes.DWORD), ("mode", ctypes.c_int)]


class _PropVariantBlob(ctypes.Structure):
    _fields_ = [("vt", ctypes.c_ushort), ("r1", ctypes.c_ushort), ("r2", ctypes.c_ushort), ("r3", ctypes.c_ushort),
                ("size", wintypes.ULONG), ("data", ctypes.c_void_p)]


class _Handler(COMObject):
    _com_interfaces_ = [_ICompletionHandler, _IAgileObject]

    def __init__(self) -> None:
        super().__init__()
        self.done = threading.Event()

    def ActivateCompleted(self, op):  # noqa: N802 (COM name)
        self.done.set()
        return 0


def _activate(pid: int) -> "ctypes.POINTER(_IAudioClient)":
    params = _ActivationParams(1, pid, 0)
    pv = _PropVariantBlob(vt=65, size=ctypes.sizeof(params), data=ctypes.cast(ctypes.pointer(params), ctypes.c_void_p))
    handler, op = _Handler(), ctypes.POINTER(_IAsyncOperation)()
    fn = ctypes.WinDLL("Mmdevapi.dll").ActivateAudioInterfaceAsync
    fn.restype = ctypes.HRESULT
    fn(ctypes.c_wchar_p(_DEVICE), ctypes.byref(_IAudioClient._iid_), ctypes.byref(pv),
       handler.QueryInterface(_ICompletionHandler), ctypes.byref(op))
    if not handler.done.wait(5.0):
        raise RuntimeError("process loopback activation timed out")
    hr, unk = ctypes.c_long(0), ctypes.POINTER(IUnknown)()
    op.GetActivateResult(ctypes.byref(hr), ctypes.byref(unk))
    if hr.value != 0:
        raise OSError(f"process loopback activation failed (0x{hr.value & 0xFFFFFFFF:08x})")
    return unk.QueryInterface(_IAudioClient)


class ProcessAudioCapture(threading.Thread):
    """Calls ``sink(pcm, t, gap)`` for every packet: float32 [n, 2] at 48 kHz, the ``perf_counter`` time of its first
    sample, and whether Windows reported a break before it. ``error`` holds the reason if capture never started."""

    def __init__(self, pid: int, sink: Callable[[np.ndarray, float, bool], None]) -> None:
        super().__init__(daemon=True, name="process-audio")
        self.pid, self.sink = int(pid), sink
        self.error: Optional[str] = None
        self.packets = 0
        self.ready = threading.Event()
        self._halt = threading.Event()

    def stop(self) -> None:
        self._halt.set()
        self.join(timeout=2.0)

    def run(self) -> None:
        k32 = ctypes.WinDLL("kernel32")
        k32.CreateEventW.restype = wintypes.HANDLE
        k32.WaitForSingleObject.argtypes = [wintypes.HANDLE, wintypes.DWORD]
        client = None
        try:
            comtypes.CoInitializeEx(comtypes.COINIT_MULTITHREADED)
            client = _activate(self.pid)
            block = CHANNELS * 4
            fmt = _WAVEFORMATEX(3, CHANNELS, RATE, RATE * block, block, 32, 0)  # 32-bit float
            client.Initialize(0, _LOOPBACK | _EVENT, 2_000_000, 0, ctypes.byref(fmt), None)
            ev = k32.CreateEventW(None, False, False, None)
            client.SetEventHandle(ev)
            raw = ctypes.c_void_p()
            client.GetService(ctypes.byref(_IAudioCaptureClient._iid_), ctypes.byref(raw))
            cap = ctypes.cast(raw, ctypes.POINTER(_IAudioCaptureClient))
            client.Start()
        except Exception as exc:
            self.error = repr(exc)
            self.ready.set()
            return
        self.ready.set()
        data, n, flags = ctypes.c_void_p(), ctypes.c_uint32(), wintypes.DWORD()
        dev, qpc, size = ctypes.c_uint64(), ctypes.c_uint64(), ctypes.c_uint32()
        try:
            while not self._halt.is_set():
                k32.WaitForSingleObject(ev, 50)
                cap.GetNextPacketSize(ctypes.byref(size))
                while size.value:
                    cap.GetBuffer(ctypes.byref(data), ctypes.byref(n), ctypes.byref(flags), ctypes.byref(dev), ctypes.byref(qpc))
                    count = n.value
                    if flags.value & _FLAG_SILENT or not data.value:
                        pcm = np.zeros((count, CHANNELS), dtype=np.float32)
                    else:
                        pcm = np.ctypeslib.as_array(ctypes.cast(data, ctypes.POINTER(ctypes.c_float)), (count, CHANNELS)).copy()
                    cap.ReleaseBuffer(count)
                    self.packets += 1
                    self.sink(pcm, qpc.value / 1e7, bool(flags.value & _FLAG_DISCONTINUITY))
                    cap.GetNextPacketSize(ctypes.byref(size))
        except Exception as exc:  # the game closed, or the audio service restarted
            self.error = repr(exc)
        finally:
            try:
                client.Stop()
            except Exception:
                pass


def main() -> None:
    from ucnrl.bridge.ucn_memory import find_game_pid

    pid = find_game_pid()
    if pid is None:
        raise SystemExit("UCN is not running")
    got = []
    cap = ProcessAudioCapture(pid, lambda pcm, t, gap: got.append((len(pcm), t, gap, float(np.abs(pcm).max(initial=0.0)))))
    cap.start()
    cap.ready.wait(6.0)
    time.sleep(5.0)
    now = time.perf_counter()
    cap.stop()
    if cap.error or not got:
        raise SystemExit(f"no audio: {cap.error}")
    n = sum(g[0] for g in got)
    print(f"{len(got)} packets, {n / RATE:.2f} s of sound over {got[-1][1] - got[0][1]:.2f} s, gaps {sum(g[2] for g in got)}, "
          f"peak {max(g[3] for g in got):.3f}, last packet {1000 * (now - got[-1][1]):.0f} ms before now")


if __name__ == "__main__":
    main()
