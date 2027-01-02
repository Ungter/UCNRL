"""Real-time runner that attaches to Steam's Ultimate Custom Night and plays with smooth SendInput mouse.

Safety Controls:
  - By default runs in safe dry-run mode (shows live Tkinter preview of detected state + smooth cursor
    WITHOUT touching your mouse or keyboard).
  - Pass --live to let the AI actually play Steam UCN!
  - Hotkeys while running:
      F6  -> Start / Arm AI (press right when the night begins!)
      F7  -> Pause / Resume AI
      F8  -> INSTANT EMERGENCY KILL SWITCH (releases all keys & exits immediately!)
      Top-left corner (0,0) -> Mouse failsafe kill switch

Calibration:
  - Pass --calibrate to save a live 1280x720 screenshot of your Steam UCN window into
    calibration_frames/ with coordinate grid overlays so we can verify/tune every button!
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import cv2
import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims
from ucnrl.bridge.audio import WASAPIStereoAudioTracker
from ucnrl.bridge.capture import Win32ScreenCapturer, create_capturer, find_ucn_window
from ucnrl.bridge.controller import SmoothSendInputController, VK_F6, VK_F7, VK_F8, is_vk_pressed
from ucnrl.bridge.coords import DEFAULT_CALIB_PATH, load_points
from ucnrl.bridge.perception import SteamUCNPerception
from ucnrl.bridge.ucn_state import GAME_TO_BASE
from ucnrl.paths import ROOT
from ucnrl.sim.constants import ACTION_HEAD_DIMS, FPS, MACT_RESET_VENT, NUM_ACTION_HEADS
from ucnrl.viz.live_viewer import discover_checkpoints


class TkPreviewWindow:
    """Zero-OpenCV-GUI Tkinter + Pillow preview window (works with headless opencv-python)."""

    def __init__(self, title: str = "UCNRL Steam Bridge Preview (Press F8 to Stop)") -> None:
        import tkinter as tk
        from PIL import Image, ImageTk

        self._Image = Image
        self._ImageTk = ImageTk
        self.closed = False
        self.root = tk.Tk()
        self.root.title(title)
        self.root.configure(bg="#0b0f17")
        self.root.geometry("660x390")
        self.root.resizable(False, False)
        self.root.protocol("WM_DELETE_WINDOW", self._on_close)
        self.lbl = tk.Label(self.root, bg="#0b0f17")
        self.lbl.pack(fill=tk.BOTH, expand=True)
        self._photo = None

    def _on_close(self) -> None:
        self.closed = True

    def show_bgr(self, bgr_640x360) -> None:
        if self.closed:
            return
        rgb = cv2.cvtColor(bgr_640x360, cv2.COLOR_BGR2RGB)
        img = self._Image.fromarray(rgb)
        self._photo = self._ImageTk.PhotoImage(image=img)
        self.lbl.configure(image=self._photo)
        try:
            self.root.update_idletasks()
            self.root.update()
        except Exception:
            self.closed = True

    def close(self) -> None:
        try:
            self.root.destroy()
        except Exception:
            pass


def run_calibration_snapshot(out_dir: Path, title: str) -> None:
    win = find_ucn_window(title)
    if win is None:
        print(f"[ERROR] Window containing {title!r} not found! Launch Ultimate Custom Night from Steam first.")
        return
    cap = Win32ScreenCapturer()
    try:
        frame = cap.grab_1280x720(win.content_rect)
        pts = load_points(DEFAULT_CALIB_PATH)
        out_dir.mkdir(parents=True, exist_ok=True)
        ts = time.strftime("%Y%m%d_%H%M%S")
        raw_p = out_dir / f"ucn_raw_{ts}.png"
        ov_p = out_dir / f"ucn_grid_{ts}.png"
        cv2.imwrite(str(raw_p), frame)
        vis = frame.copy()
        for name, (u, v) in pts.items():
            cv2.circle(vis, (u, v), 5, (0, 255, 255), -1)
            cv2.putText(vis, name, (u + 6, v + 4), cv2.FONT_HERSHEY_SIMPLEX, 0.38, (0, 255, 255), 1, cv2.LINE_AA)
        cv2.imwrite(str(ov_p), vis)
        print(f"[CALIBRATION] Window: {win.title!r} client={win.client_rect} content16x9={win.content_rect}")
        print(f"  Saved raw screenshot : {raw_p}")
        print(f"  Saved coordinate grid: {ov_p}")
    finally:
        cap.close()


def _vent_status(icon: bool, obs: torch.Tensor, mask: torch.Tensor, last_request_frame: int | None) -> str:
    reset_slot = sum(ACTION_HEAD_DIMS[:-1]) + MACT_RESET_VENT
    last = "never" if last_request_frame is None else f"{last_request_frame / FPS:.1f}s"
    return (f"VENT icon={int(icon)} warn={int(obs[0, 18].item())} "
            f"reset_allowed={int(mask[0, reset_slot].item())} last_request={last}")


def main() -> None:
    p = argparse.ArgumentParser(description="Play Steam Ultimate Custom Night live with a trained UCNRL agent")
    p.add_argument("--ckpt", type=str, default="", help="Policy .pt checkpoint (auto-detects best if omitted)")
    p.add_argument("--live", action="store_true", help="Actually send smooth mouse & keyboard inputs to Steam UCN (default: safe dry-run)")
    p.add_argument("--window-title", type=str, default="Ultimate Custom Night", help="Window title substring to attach to")
    p.add_argument("--glide-ms", type=float, default=40.0, help="Smooth Bezier mouse glide duration in ms (default: 40ms)")
    p.add_argument("--deterministic", action="store_true", default=True, help="Deterministic argmax policy")
    p.add_argument("--stochastic", action="store_true", help="Stochastic sampling policy")
    p.add_argument("--device", type=str, default="cpu", choices=["cpu", "cuda"], help="Inference device (cpu avoids GPU contention)")
    p.add_argument("--no-preview", action="store_true", help="Disable Tkinter debug preview window (console HUD only)")
    p.add_argument("--no-audio", action="store_true", help="Disable Windows WASAPI stereo loopback audio cues")
    p.add_argument("--no-auto-pan", action="store_true", help="Disable automatic office centering & side-vent glance panning")
    p.add_argument("--calibrate", action="store_true", help="Capture labeled 1280x720 screenshot of Steam UCN for ROI calibration and exit")
    args = p.parse_args()

    if args.calibrate:
        run_calibration_snapshot(ROOT / "calibration_frames", args.window_title)
        return

    ckpts = discover_checkpoints()
    ckpt_path = args.ckpt or (ckpts[0] if ckpts else "")
    if not ckpt_path or not Path(ckpt_path).exists():
        raise FileNotFoundError(f"Checkpoint not found: {ckpt_path!r}")

    device = torch.device(args.device if (args.device == "cpu" or torch.cuda.is_available()) else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    policy = AsymmetricRecurrentActorCritic().to(device).eval()
    policy.load_state_dict(adapt_input_dims(ckpt["policy"], policy))  # older checkpoints: pre-pan obs / 31 monitor actions
    det = not args.stochastic

    print("=" * 72)
    print(f"[UCNRL STEAM BRIDGE] Mode: {'LIVE INPUT (SendInput)' if args.live else 'SAFE DRY-RUN (NO INPUT SENT)'}")
    print(f"  Checkpoint : {ckpt_path} (upd={ckpt.get('update')}, stg={ckpt.get('stage_idx')})")
    print(f"  Hotkeys    : F6 = Start/Reset Night | F7 = Pause/Resume | F8 = EMERGENCY STOP")
    print("=" * 72)

    print(f"Waiting for window containing {args.window_title!r}...")
    win = None
    while win is None:
        if is_vk_pressed(VK_F8):
            print("[ABORTED] F8 pressed.")
            return
        win = find_ucn_window(args.window_title)
        if win is None:
            time.sleep(0.5)

    print(f"[ATTACHED] {win.title!r} | client={win.client_rect} | 16:9={win.content_rect}")
    print("Start your night in Steam UCN, then press [F6] to let the AI take over! (Press [F8] anytime to stop.)")

    points = load_points(DEFAULT_CALIB_PATH)
    cap = create_capturer()
    print(f"[SCREEN CAPTURE] {cap.backend}")
    perc = SteamUCNPerception(points, device)
    audio = WASAPIStereoAudioTracker(enabled=(not args.no_audio))
    audio_ok = audio.start()
    print(f"[WASAPI AUDIO] {'ACTIVE: ' + audio._device_name if audio_ok else 'OFF (' + audio._device_name + ')'}")
    print(f"[HUD OCR]      {'ACTIVE (exact Power/Clock/Coins/Temp)' if perc.ocr.ready else 'OFF (missing hud_digits.npz)'}")
    ctrl = SmoothSendInputController(points, win.content_rect, dry_run=(not args.live), glide_ms=args.glide_ms)
    preview = None if args.no_preview else TkPreviewWindow()

    h_a, _ = policy.init_hidden(1, device)
    prev_act = torch.zeros((1, NUM_ACTION_HEADS), dtype=torch.int64, device=device)
    prev_done = torch.ones(1, dtype=torch.bool, device=device)

    armed = False
    paused = False
    f6_prev = False
    f7_prev = False
    frame_dt = 1.0 / float(FPS)
    tick_i = 0
    last_vent_request_frame: int | None = None

    try:
        while True:
            t0 = time.perf_counter()
            if ctrl.check_kill_switch():
                print("\n[EMERGENCY STOP] F8 or corner failsafe triggered. All keys released cleanly.")
                break
            if preview is not None and preview.closed:
                print("\n[CLOSED] Preview window closed. Releasing all keys.")
                break

            # Refresh window position if user moved/resized it
            if tick_i % 30 == 0:
                w_now = find_ucn_window(args.window_title)
                if w_now is not None:
                    ctrl.content_rect = w_now.content_rect

            # Edge-triggered F6 (arm/reset) and F7 (pause)
            f6 = is_vk_pressed(VK_F6)
            if f6 and not f6_prev:
                armed = True
                paused = False
                perc.reset()
                last_vent_request_frame = None
                audio.reset()
                ctrl.reset_state()
                h_a, _ = policy.init_hidden(1, device)
                prev_act.zero_()
                prev_done.fill_(True)
                print(f"\n[ARMED] AI active ({'LIVE' if args.live else 'DRY-RUN'}) — timer reset to 12:00 AM!")
            f6_prev = f6

            f7 = is_vk_pressed(VK_F7)
            if f7 and not f7_prev and armed:
                paused = not paused
                if paused:
                    ctrl.release_all()
                print(f"\n[{'PAUSED' if paused else 'RESUMED'}]")
            f7_prev = f7

            frame = cap.grab_1280x720(ctrl.content_rect)
            audio.set_night_time(perc.frame / float(FPS))
            audio_st = audio.snapshot() if audio_ok else None
            obs, mask = perc.extract(frame, audio=audio_st)

            act_desc = "STANDBY (Press F6)"
            if armed and not paused:
                with torch.no_grad():
                    acts, h_a = policy.act_only(obs[:, :policy.obs_dim], mask, prev_act, h_a, prev_done, deterministic=det)
                act_list = acts[0].tolist()
                if act_list[9] == MACT_RESET_VENT:
                    last_vent_request_frame = perc.frame
                def _read_live_scroll() -> int:
                    return perc.measure_scroll_x(cap.grab_1280x720(ctrl.content_rect))

                ctrl.apply_flashlight(act_list, not perc.mon_up, perc.nbb_vis, perc.office_scroll_x / GAME_TO_BASE)
                act_desc = ctrl.apply_action(
                    act_list,
                    observed_mon_up=perc.mon_up,
                    office_scroll_x=perc.office_scroll_x,
                    dynamic_targets=perc.dynamic_targets,
                    scroll_reader=_read_live_scroll,
                    auto_pan=(not args.no_auto_pan),
                    elchip_vis=perc.elchip_vis,
                    mask_threat_vis=(perc.tb_vis or perc.tc_vis or perc.wb_vis or perc.gf_vis),
                )
                perc.update_from_action(act_list)
                # Keep perception's mask & flashlight strictly synced with controller's real-game safety guards!
                perc.mask = ctrl.mask
                perc.flashlight = ctrl.flashlight
                prev_act = acts
                prev_done.zero_()

            # Update preview at ~20 Hz (saves CPU so control loop stays rock-solid 60 Hz!)
            if preview is not None and (tick_i % 3 == 0):
                small = cv2.resize(frame, (640, 360))
                cx, cy = int(ctrl.cur_u * 0.5), int(ctrl.cur_v * 0.5)
                cv2.circle(small, (cx, cy), 7, (0, 255, 255), 2)
                for dname, (du, dv) in perc.dynamic_targets.items():
                    cv2.circle(small, (int(du * 0.5), int(dv * 0.5)), 6, (0, 255, 0), 2)
                if perc.nightmarionne_bbox is not None:
                    ax0, ay0, ax1, ay1 = perc.nightmarionne_bbox
                    cv2.rectangle(small, (int(ax0 * 0.5), int(ay0 * 0.5)), (int(ax1 * 0.5), int(ay1 * 0.5)), (0, 0, 255), 2)
                st = "LIVE" if (armed and not paused and args.live) else ("DRY-RUN" if (armed and not paused) else ("PAUSED" if paused else "WAIT F6"))
                sys_lbl = ("CAMS" if perc.sys_view == 0 else ("VENTS" if perc.sys_view == 1 else "DUCTS"))
                cv2.rectangle(small, (0, 0), (640, 66), (15, 20, 30), -1)
                cv2.putText(
                    small,
                    f"[{st}] t={perc.frame/60.0:5.1f}s PWR={int(perc.power):3d}% C={perc.faz_coins:2d} {'MON/'+sys_lbl if perc.mon_up else f'OFF(s={perc.office_scroll_x})'} {act_desc[:16]}",
                    (8, 20),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.46,
                    (80, 255, 140) if st == "LIVE" else (0, 220, 255),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(
                    small,
                    f"ALERTS: {' '.join(perc.active_alerts) if perc.active_alerts else 'none'} | [F6] Start [F7] Pause [F8] STOP",
                    (8, 40),
                    cv2.FONT_HERSHEY_SIMPLEX,
                    0.42,
                    (255, 220, 80) if perc.active_alerts else (200, 210, 225),
                    1,
                    cv2.LINE_AA,
                )
                cv2.putText(small, _vent_status(perc.vent_warn, obs, mask, last_vent_request_frame),
                            (8, 59), cv2.FONT_HERSHEY_SIMPLEX, 0.44, (180, 220, 255), 1, cv2.LINE_AA)
                preview.show_bgr(small)
            elif tick_i % 30 == 0:
                print(f"\r  t={perc.frame/60.0:5.1f}s MON={'UP' if perc.mon_up else 'DN'} CAM0{perc.cam_id+1} ACT={act_desc[:32]:<32} "
                      f"{_vent_status(perc.vent_warn, obs, mask, last_vent_request_frame)}    ", end="", flush=True)

            tick_i += 1
            elapsed = time.perf_counter() - t0
            if elapsed < frame_dt:
                time.sleep(frame_dt - elapsed)
    finally:
        ctrl.release_all()
        audio.stop()
        cap.close()
        if preview is not None:
            preview.close()


if __name__ == "__main__":
    main()
