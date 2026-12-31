"""The game's own volume in Windows' mixer (nothing else on the computer is touched).

The ears judge a sound by its loudness, measured against the monitor's two sounds, so any volume will do as long as Windows doesn't have to limit
it. At full volume it does: loud sounds are squeezed, and Nightmare Fredbear's laugh was noticed on 5 of 9 visits instead of 17 of 18.
"""

from __future__ import annotations

from ctypes import HRESULT, POINTER, c_float, c_int, c_void_p, c_wchar_p
from ctypes.wintypes import BOOL, DWORD
from typing import Optional

import comtypes
from comtypes import COMMETHOD, GUID, IUnknown


class _SimpleVolume(IUnknown):
    _iid_ = GUID("{87CE5498-68D6-44E5-9215-6DA47EF883D8}")
    _methods_ = [COMMETHOD([], HRESULT, "SetMasterVolume", (["in"], c_float, "level"), (["in"], c_void_p, "ctx")),
                 COMMETHOD([], HRESULT, "GetMasterVolume", (["out"], POINTER(c_float), "level")),
                 COMMETHOD([], HRESULT, "SetMute", (["in"], BOOL, "mute"), (["in"], c_void_p, "ctx")),
                 COMMETHOD([], HRESULT, "GetMute", (["out"], POINTER(BOOL), "mute"))]


class _Control(IUnknown):  # IAudioSessionControl2; only the process id is used
    _iid_ = GUID("{BFB7FF88-7239-4FC9-8FA2-07C950BE9C6D}")
    _methods_ = [COMMETHOD([], HRESULT, "GetState", (["out"], POINTER(c_int), "state")),
                 COMMETHOD([], HRESULT, "GetDisplayName", (["out"], POINTER(c_wchar_p), "name")),
                 COMMETHOD([], HRESULT, "SetDisplayName", (["in"], c_wchar_p, "name"), (["in"], c_void_p, "ctx")),
                 COMMETHOD([], HRESULT, "GetIconPath", (["out"], POINTER(c_wchar_p), "path")),
                 COMMETHOD([], HRESULT, "SetIconPath", (["in"], c_wchar_p, "path"), (["in"], c_void_p, "ctx")),
                 COMMETHOD([], HRESULT, "GetGroupingParam", (["out"], POINTER(GUID), "group")),
                 COMMETHOD([], HRESULT, "SetGroupingParam", (["in"], c_void_p, "group"), (["in"], c_void_p, "ctx")),
                 COMMETHOD([], HRESULT, "RegisterAudioSessionNotification", (["in"], c_void_p, "events")),
                 COMMETHOD([], HRESULT, "UnregisterAudioSessionNotification", (["in"], c_void_p, "events")),
                 COMMETHOD([], HRESULT, "GetSessionIdentifier", (["out"], POINTER(c_wchar_p), "id")),
                 COMMETHOD([], HRESULT, "GetSessionInstanceIdentifier", (["out"], POINTER(c_wchar_p), "id")),
                 COMMETHOD([], HRESULT, "GetProcessId", (["out"], POINTER(DWORD), "pid"))]


class _Enumerator(IUnknown):
    _iid_ = GUID("{E2F5BB11-0570-40CA-ACDD-3AA01277DEE8}")
    _methods_ = [COMMETHOD([], HRESULT, "GetCount", (["out"], POINTER(c_int), "n")),
                 COMMETHOD([], HRESULT, "GetSession", (["in"], c_int, "i"), (["out"], POINTER(POINTER(IUnknown)), "session"))]


class _Manager(IUnknown):  # IAudioSessionManager2
    _iid_ = GUID("{77AA99A0-1BD6-484F-8BC7-2C654C9A9B6F}")
    _methods_ = [COMMETHOD([], HRESULT, "GetAudioSessionControl", (["in"], c_void_p, "id"), (["in"], DWORD, "flags"), (["out"], POINTER(c_void_p), "c")),
                 COMMETHOD([], HRESULT, "GetSimpleAudioVolume", (["in"], c_void_p, "id"), (["in"], DWORD, "flags"), (["out"], POINTER(c_void_p), "v")),
                 COMMETHOD([], HRESULT, "GetSessionEnumerator", (["out"], POINTER(POINTER(_Enumerator)), "e"))]


class _Device(IUnknown):
    _iid_ = GUID("{D666063F-1587-4E43-81F1-B948E807363F}")
    _methods_ = [COMMETHOD([], HRESULT, "Activate", (["in"], POINTER(GUID), "iid"), (["in"], DWORD, "clsctx"), (["in"], c_void_p, "params"),
                           (["out"], POINTER(POINTER(IUnknown)), "out"))]


class _Devices(IUnknown):  # IMMDeviceEnumerator
    _iid_ = GUID("{A95664D2-9614-4F35-A746-DE8DB63617E6}")
    _methods_ = [COMMETHOD([], HRESULT, "EnumAudioEndpoints", (["in"], c_int, "flow"), (["in"], DWORD, "mask"), (["out"], POINTER(c_void_p), "d")),
                 COMMETHOD([], HRESULT, "GetDefaultAudioEndpoint", (["in"], c_int, "flow"), (["in"], c_int, "role"),
                           (["out"], POINTER(POINTER(_Device)), "d"))]


def _session(pid: int):
    comtypes.CoInitialize()
    devices = comtypes.CoCreateInstance(GUID("{BCDE0395-E52F-467C-8E3D-C4579291692E}"), interface=_Devices, clsctx=comtypes.CLSCTX_ALL)
    manager = devices.GetDefaultAudioEndpoint(0, 0).Activate(_Manager._iid_, comtypes.CLSCTX_ALL, None).QueryInterface(_Manager)
    sessions = manager.GetSessionEnumerator()
    for i in range(sessions.GetCount()):
        s = sessions.GetSession(i)
        if s.QueryInterface(_Control).GetProcessId() == pid:
            return s.QueryInterface(_SimpleVolume)
    return None


def game_volume(pid: int) -> Optional[float]:
    """0-1 as in the mixer; None while the game has no sound session."""
    s = _session(pid)
    return None if s is None else float(s.GetMasterVolume())


def set_game_volume(pid: int, level: float) -> bool:
    s = _session(pid)
    if s is None:
        return False
    s.SetMasterVolume(float(level), None)
    return True


if __name__ == "__main__":
    from ucnrl.bridge.ucn_memory import find_game_pid

    print("game volume in the mixer:", game_volume(find_game_pid() or 0))
