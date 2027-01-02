"""Instant F9 hotkey screenshot snapper for Steam Ultimate Custom Night.

Saves raw 1280x720 16:9 PNG screenshots to calibration_frames/ in <10ms
with a short confirmation beep so you never have to Alt-Tab while capturing frames.

Hotkeys:
  F9  -> Save instant screenshot of Ultimate Custom Night window
  F10 -> Exit cleanly
"""

from __future__ import annotations

import argparse
import time
import winsound
from pathlib import Path

import cv2

from ucnrl.bridge.capture import Win32ScreenCapturer, find_ucn_window
from ucnrl.bridge.controller import is_vk_pressed
from ucnrl.paths import ROOT

VK_F9 = 0x78
VK_F10 = 0x79


def main() -> None:
    p = argparse.ArgumentParser(description="Instant F9 screenshot tool for Steam Ultimate Custom Night")
    p.add_argument("--out-dir", type=str, default=str(ROOT / "calibration_frames"), help="Output folder for PNG captures")
    p.add_argument("--prefix", type=str, default="snap", help="Filename prefix")
    p.add_argument("--window-title", type=str, default="Ultimate Custom Night", help="Window title substring")
    p.add_argument("--no-beep", action="store_true", help="Disable audio beep confirmation")
    args = p.parse_args()

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    cap = Win32ScreenCapturer()

    print("=" * 68)
    print("[UCNRL INSTANT SCREENSHOT TOOL]")
    print(f"  Output folder : {out_dir}")
    print("  Hotkeys       : [F9] Capture instant 1280x720 PNG | [F10] Quit")
    print("=" * 68)

    count = 0
    f9_prev = False
    try:
        while True:
            if is_vk_pressed(VK_F10):
                print(f"\n[DONE] Saved {count} screenshots to {out_dir}")
                break

            f9 = is_vk_pressed(VK_F9)
            if f9 and not f9_prev:
                t0 = time.perf_counter()
                win = find_ucn_window(args.window_title)
                if win is None:
                    print("[WARN] Ultimate Custom Night window not found — launch the game first.")
                    if not args.no_beep:
                        winsound.Beep(320, 120)
                else:
                    frame = cap.grab_1280x720(win.content_rect)
                    ts = time.strftime("%Y%m%d_%H%M%S")
                    ms = int((time.time() % 1.0) * 1000)
                    out_path = out_dir / f"{args.prefix}_{ts}_{ms:03d}.png"
                    cv2.imwrite(str(out_path), frame)
                    dt_ms = (time.perf_counter() - t0) * 1000.0
                    count += 1
                    print(f"  [{count:02d}] Saved {out_path.name} ({dt_ms:.1f} ms)")
                    if not args.no_beep:
                        winsound.Beep(960, 55)
            f9_prev = f9
            time.sleep(0.01)
    except KeyboardInterrupt:
        print(f"\n[DONE] Saved {count} screenshots to {out_dir}")
    finally:
        cap.close()


if __name__ == "__main__":
    main()
