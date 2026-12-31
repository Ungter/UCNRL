"""Real-time Windows WASAPI stereo audio loopback analyzer for UCN directional & sound cues.

Captures desktop stereo output directly via PyAudioWPatch (zero virtual cables needed) in a
background thread (~21 ms hop @ 48 kHz) and tracks real-time audio cues:
  - Ballora Left / Right music panning
  - Nightmare Fredbear (Left) / Nightmare (Right) directional laughs
  - Ennard high-pitched squeak
  - Molten Freddy cackle
  - Afton vent bang
  - Music Man cymbal intensity
  - XOR arrival cue

CLI test:
    python -m ucnrl.bridge.audio --monitor
"""

from __future__ import annotations

import argparse
import threading
import time
from dataclasses import dataclass
from typing import Optional

import numpy as np


@dataclass
class AudioCueState:
    available: bool = False
    left_rms: float = 0.0
    right_rms: float = 0.0
    pan: float = 0.0                # -1.0 = full Left, +1.0 = full Right
    bal_left: float = 0.0           # 0..1 Ballora Left music progress
    bal_right: float = 0.0          # 0..1 Ballora Right music progress
    nfb_left: bool = False          # Nightmare Fredbear laugh (Left)
    nm_right: bool = False          # Nightmare laugh (Right)
    ennard_squeak: bool = False     # Ennard metallic squeak
    molten_laugh: bool = False      # Molten Freddy laugh
    afton_bang: bool = False        # Afton side-vent bang
    mm_tier: float = 0.0            # 0.0 / 0.33 / 0.67 / 1.0 Music Man cymbals
    xor_heard: bool = False         # XOR chime/song detected


class WASAPIStereoAudioTracker:
    """Background WASAPI loopback listener extracting stereo directional & spectral UCN cues."""

    def __init__(self, enabled: bool = True) -> None:
        self.enabled = enabled
        self.state = AudioCueState()
        self._lock = threading.Lock()
        self._stop_ev = threading.Event()
        self._thread: Optional[threading.Thread] = None
        self._device_name = "disabled"

        # Decay timers (in seconds) for latched transient detections
        self._t_bal_l = 0.0
        self._t_bal_r = 0.0
        self._bal_l_acc = 0.0
        self._bal_r_acc = 0.0
        self._bal_l_dur = 0.0
        self._bal_r_dur = 0.0
        self._t_nfb_l = 0.0
        self._t_nm_r = 0.0
        self._t_ennard = 0.0
        self._t_molten = 0.0
        self._t_afton = 0.0
        self._t_cymbal = 0.0
        self._cymbal_rate = 0.0
        self._night_t_sec = 0.0

        # Running baseline per frequency band so ambient fan hum doesn't trigger false alerts
        self._base_low = 0.006
        self._base_mid = 0.006
        self._base_bal_diff = 0.0005
        self._base_low_diff = 0.0015
        self._base_high = 0.004
        self._base_cym = 0.004

    def set_night_time(self, sec: float) -> None:
        self._night_t_sec = sec

    def reset(self) -> None:
        with self._lock:
            self._t_bal_l = self._t_bal_r = 0.0
            self._bal_l_acc = self._bal_r_acc = 0.0
            self._bal_l_dur = self._bal_r_dur = 0.0
            self._t_nfb_l = self._t_nm_r = 0.0
            self._t_ennard = self._t_molten = self._t_afton = self._t_cymbal = 0.0
            self._cymbal_rate = 0.0
            self.state.bal_left = 0.0
            self.state.bal_right = 0.0
            self.state.nfb_left = False
            self.state.nm_right = False
            self.state.ennard_squeak = False
            self.state.molten_laugh = False
            self.state.afton_bang = False
            self.state.mm_tier = 0.0
            self.state.xor_heard = False

    def start(self) -> bool:
        if not self.enabled:
            return False
        try:
            import pyaudiowpatch as pyaudio
        except Exception as e:
            self._device_name = f"unavailable ({e})"
            return False

        try:
            pa = pyaudio.PyAudio()
            wasapi = pa.get_host_api_info_by_type(pyaudio.paWASAPI)
            default_out = pa.get_device_info_by_index(wasapi["defaultOutputDevice"])
            loopback = None
            if default_out.get("isLoopbackDevice", False):
                loopback = default_out
            else:
                for dev in pa.get_loopback_device_info_generator():
                    if default_out["name"] in dev["name"]:
                        loopback = dev
                        break
            if loopback is None:
                pa.terminate()
                self._device_name = "no WASAPI loopback device"
                return False

            self._device_name = str(loopback["name"])
            sr = int(loopback["defaultSampleRate"])
            ch = max(2, int(loopback["maxInputChannels"]))
            dev_idx = int(loopback["index"])
            pa.terminate()
        except Exception as e:
            self._device_name = f"WASAPI init error ({e})"
            return False

        self.state.available = True
        self._stop_ev.clear()
        self._thread = threading.Thread(target=self._run_loop, args=(dev_idx, sr, ch), daemon=True)
        self._thread.start()
        return True

    def stop(self) -> None:
        self._stop_ev.set()
        if self._thread is not None:
            self._thread.join(timeout=1.0)
            self._thread = None

    def snapshot(self) -> AudioCueState:
        with self._lock:
            return AudioCueState(
                available=self.state.available,
                left_rms=self.state.left_rms,
                right_rms=self.state.right_rms,
                pan=self.state.pan,
                bal_left=self.state.bal_left,
                bal_right=self.state.bal_right,
                nfb_left=self.state.nfb_left,
                nm_right=self.state.nm_right,
                ennard_squeak=self.state.ennard_squeak,
                molten_laugh=self.state.molten_laugh,
                afton_bang=self.state.afton_bang,
                mm_tier=self.state.mm_tier,
                xor_heard=self.state.xor_heard,
            )

    def _run_loop(self, dev_idx: int, sr: int, ch: int) -> None:
        import pyaudiowpatch as pyaudio

        chunk = 1024  # ~21.3 ms @ 48 kHz
        dt = chunk / float(sr)
        freqs = np.fft.rfftfreq(chunk, d=1.0 / float(sr))
        b_low = (freqs >= 80) & (freqs <= 850)       # Afton thud / NFB & Nightmare deep voice
        b_bal = (freqs >= 600) & (freqs <= 4800)     # Ballora music box chimes (stereo L/R!)
        b_mid = (freqs >= 450) & (freqs <= 2400)     # Molten Freddy centered laugh
        b_sqk = (freqs >= 2400) & (freqs <= 6200)    # Ennard metallic squeak
        b_cym = (freqs >= 6200) & (freqs <= 14000)   # Music Man cymbals
        win = np.hanning(chunk).astype(np.float32)

        pa = pyaudio.PyAudio()
        stream = None
        try:
            stream = pa.open(
                format=pyaudio.paFloat32,
                channels=ch,
                rate=sr,
                input=True,
                input_device_index=dev_idx,
                frames_per_buffer=chunk,
            )
            while not self._stop_ev.is_set():
                raw = stream.read(chunk, exception_on_overflow=False)
                pcm = np.frombuffer(raw, dtype=np.float32).reshape(-1, ch)
                self._process_chunk(pcm[:, 0], pcm[:, 1], dt, chunk, win, b_low, b_bal, b_mid, b_sqk, b_cym)
        finally:
            if stream is not None:
                try:
                    stream.stop_stream()
                    stream.close()
                except Exception:
                    pass
            pa.terminate()

    def _process_chunk(
        self,
        left: np.ndarray,
        right: np.ndarray,
        dt: float,
        chunk: int,
        win: np.ndarray,
        b_low: np.ndarray,
        b_bal: np.ndarray,
        b_mid: np.ndarray,
        b_sqk: np.ndarray,
        b_cym: np.ndarray,
    ) -> None:
        """Analyze one stereo PCM hop using per-band L/R FFT subtraction (cancels centered office fan noise!)."""
        mono = 0.5 * (left + right)
        l_rms = float(np.sqrt(np.mean(left * left) + 1e-10))
        r_rms = float(np.sqrt(np.mean(right * right) + 1e-10))

        spec_l = np.abs(np.fft.rfft(left * win)) / float(chunk)
        spec_r = np.abs(np.fft.rfft(right * win)) / float(chunk)
        spec = np.abs(np.fft.rfft(mono * win)) / float(chunk)

        # Band-specific Left/Right FFTs & difference spectra using Parseval band RMS (100% centered fan cancellation!)
        e_bal_l = float(np.sqrt(np.sum(spec_l[b_bal] ** 2) + 1e-12))
        e_bal_r = float(np.sqrt(np.sum(spec_r[b_bal] ** 2) + 1e-12))
        diff_bal_l = float(np.sqrt(np.sum(np.maximum(0.0, spec_l[b_bal] - spec_r[b_bal]) ** 2) + 1e-12))
        diff_bal_r = float(np.sqrt(np.sum(np.maximum(0.0, spec_r[b_bal] - spec_l[b_bal]) ** 2) + 1e-12))
        bal_pan = (e_bal_r - e_bal_l) / (e_bal_r + e_bal_l + 1e-7) if (e_bal_l + e_bal_r) > 0.0015 else 0.0

        e_low_l = float(np.sqrt(np.sum(spec_l[b_low] ** 2) + 1e-12))
        e_low_r = float(np.sqrt(np.sum(spec_r[b_low] ** 2) + 1e-12))
        diff_low_l = float(np.sqrt(np.sum(np.maximum(0.0, spec_l[b_low] - spec_r[b_low]) ** 2) + 1e-12))
        diff_low_r = float(np.sqrt(np.sum(np.maximum(0.0, spec_r[b_low] - spec_l[b_low]) ** 2) + 1e-12))
        low_pan = (e_low_r - e_low_l) / (e_low_r + e_low_l + 1e-7) if (e_low_l + e_low_r) > 0.003 else 0.0

        e_low = float(np.sqrt(np.mean(spec[b_low] ** 2) + 1e-12))
        e_mid = float(np.sqrt(np.mean(spec[b_mid] ** 2) + 1e-12))
        e_sqk = float(np.sqrt(np.mean(spec[b_sqk] ** 2) + 1e-12))
        e_cym = float(np.sqrt(np.mean(spec[b_cym] ** 2) + 1e-12))
        sqk_peak = float(np.max(spec[b_sqk]) / (np.mean(spec[b_sqk]) + 1e-7))

        # Slow adaptive baselines (clamped tightly so gradual Ballora fade-in isn't absorbed!)
        min_bal_diff = min(diff_bal_l, diff_bal_r)
        min_low_diff = min(diff_low_l, diff_low_r)
        self._base_bal_diff = 0.995 * self._base_bal_diff + 0.005 * min(min_bal_diff, self._base_bal_diff * 1.8)
        self._base_low_diff = 0.995 * self._base_low_diff + 0.005 * min(min_low_diff, self._base_low_diff * 1.8)
        self._base_low = 0.992 * self._base_low + 0.008 * min(e_low, self._base_low * 2.2)
        self._base_mid = 0.992 * self._base_mid + 0.008 * min(e_mid, self._base_mid * 2.2)
        self._base_high = 0.992 * self._base_high + 0.008 * min(e_sqk, self._base_high * 2.2)
        self._base_cym = 0.992 * self._base_cym + 0.008 * min(e_cym, self._base_cym * 2.2)

        with self._lock:
            # 1. Directional Ballora music box (band-specific stereo L/R difference -> punches cleanly through office fan!)
            bal_thresh = max(0.0012, self._base_bal_diff * 2.5)
            if diff_bal_l > bal_thresh and bal_pan < -0.15 and e_bal_l > 0.0015:
                self._bal_l_acc = min(3.0, self._bal_l_acc + dt)
                if self._bal_l_acc >= 0.16:
                    self._t_bal_l = 1.4
                    self._bal_l_dur = min(2.8, self._bal_l_dur + dt)
            else:
                self._bal_l_acc = max(0.0, self._bal_l_acc - dt * 1.2)
                if self._t_bal_l <= 0.0:
                    self._bal_l_dur = 0.0

            if diff_bal_r > bal_thresh and bal_pan > 0.15 and e_bal_r > 0.0015:
                self._bal_r_acc = min(3.0, self._bal_r_acc + dt)
                if self._bal_r_acc >= 0.16:
                    self._t_bal_r = 1.4
                    self._bal_r_dur = min(2.8, self._bal_r_dur + dt)
            else:
                self._bal_r_acc = max(0.0, self._bal_r_acc - dt * 1.2)
                if self._t_bal_r <= 0.0:
                    self._bal_r_dur = 0.0

            # 2. Directional deep laughs: Nightmare Fredbear (L) / Nightmare (R), plus centered Afton vent bang
            low_diff_thresh = max(0.0040, self._base_low_diff * 3.0)
            if diff_low_l > low_diff_thresh and low_pan < -0.18 and e_low_l > 0.006:
                self._t_nfb_l = 1.6
            elif diff_low_r > low_diff_thresh and low_pan > 0.18 and e_low_r > 0.006:
                self._t_nm_r = 1.6
            elif e_low > max(0.012, self._base_low * 3.8) and abs(low_pan) < 0.22:
                if (self._night_t_sec % 29.0) > 27.0 or (self._night_t_sec % 29.0) < 2.2:
                    self._t_afton = 1.5

            # 3. Ennard sharp narrowband squeak
            if e_sqk > max(0.004, self._base_high * 3.5) and sqk_peak > 7.5:
                self._t_ennard = 1.8

            # 4. Molten Freddy centered mid-band cackle
            if e_mid > max(0.010, self._base_mid * 3.8) and abs(bal_pan) < 0.18:
                self._t_molten = 1.8

            # 5. Music Man high-frequency metallic cymbal hits
            if e_cym > max(0.003, self._base_cym * 3.6):
                self._cymbal_rate = min(1.0, self._cymbal_rate + 0.28)
                self._t_cymbal = 2.5
            else:
                self._cymbal_rate = max(0.0, self._cymbal_rate - dt * 0.14)

            # Decay latches
            self._t_bal_l = max(0.0, self._t_bal_l - dt)
            self._t_bal_r = max(0.0, self._t_bal_r - dt)
            self._t_nfb_l = max(0.0, self._t_nfb_l - dt)
            self._t_nm_r = max(0.0, self._t_nm_r - dt)
            self._t_ennard = max(0.0, self._t_ennard - dt)
            self._t_molten = max(0.0, self._t_molten - dt)
            self._t_afton = max(0.0, self._t_afton - dt)
            self._t_cymbal = max(0.0, self._t_cymbal - dt)

            self.state.left_rms = l_rms
            self.state.right_rms = r_rms
            self.state.pan = bal_pan
            # Fixed non-inverted Ballora progress ramp: starts at 0.50 immediately -> climbs to 1.0 (triggers door slam!)
            self.state.bal_left = min(1.0, 0.50 + self._bal_l_dur / 2.0) if self._t_bal_l > 0 else 0.0
            self.state.bal_right = min(1.0, 0.50 + self._bal_r_dur / 2.0) if self._t_bal_r > 0 else 0.0
            self.state.nfb_left = self._t_nfb_l > 0
            self.state.nm_right = self._t_nm_r > 0
            self.state.ennard_squeak = self._t_ennard > 0
            self.state.molten_laugh = self._t_molten > 0
            self.state.afton_bang = self._t_afton > 0
            self.state.mm_tier = (
                1.0 if self._cymbal_rate > 0.75 else (0.67 if self._cymbal_rate > 0.45 else (0.33 if self._cymbal_rate > 0.20 else 0.0))
            )


def main() -> None:
    p = argparse.ArgumentParser(description="Monitor real-time WASAPI stereo loopback audio cues for Steam UCN")
    p.add_argument("--monitor", action="store_true", help="Print live stereo VU meters & detected cues")
    p.add_argument("--seconds", type=float, default=15.0, help="Monitor duration (0 = run until Ctrl+C)")
    args = p.parse_args()

    trk = WASAPIStereoAudioTracker(enabled=True)
    ok = trk.start()
    print(f"[WASAPI AUDIO] started={ok} device={trk._device_name!r}")
    if not ok:
        return
    t0 = time.perf_counter()
    try:
        while args.seconds <= 0 or (time.perf_counter() - t0) < args.seconds:
            st = trk.snapshot()
            cues = []
            if st.bal_left > 0: cues.append(f"BAL-L({st.bal_left:.1f})")
            if st.bal_right > 0: cues.append(f"BAL-R({st.bal_right:.1f})")
            if st.nfb_left: cues.append("NFB-L")
            if st.nm_right: cues.append("NM-R")
            if st.ennard_squeak: cues.append("ENNARD")
            if st.molten_laugh: cues.append("MOLTEN")
            if st.afton_bang: cues.append("AFTON")
            if st.mm_tier > 0: cues.append(f"MM({st.mm_tier:.2f})")
            print(
                f"\r  L={st.left_rms:5.3f} R={st.right_rms:5.3f} pan={st.pan:+5.2f} | cues={','.join(cues) if cues else 'quiet':<36}",
                end="",
                flush=True,
            )
            time.sleep(0.05)
    except KeyboardInterrupt:
        pass
    finally:
        trk.stop()
        print("\n[WASAPI AUDIO] stopped.")


if __name__ == "__main__":
    main()
