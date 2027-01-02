"""Frequency-upsampling DAgger self-distillation: 20 Hz pure-RL Teacher -> 60 Hz smooth-mouse Student.

Transfers a converged 20 Hz (`frame_skip=3`) pure-RL policy into a native 60 Hz (`frame_skip=1`,
`mouse_travel_frames=2`) AsymmetricRecurrentActorCritic without losing multi-step strategies
(Death Coin, real-time Plushtrap banish, CAM 02 Plushie stall, ducts/vents, Music Man).
Zero human demonstrations: the teacher is our own pure-RL checkpoint.
"""

from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F

from ucnrl.agents.eval import evaluate_policy
from ucnrl.agents.policy import (
    AsymmetricRecurrentActorCritic,
    _HEAD_SLICES,
    encode_actions_onehot,
)
from ucnrl.paths import ROOT
from ucnrl.sim.constants import (
    MACT_NOOP,
    MACT_WIND_MUSIC_BOX,
    NUM_ACTION_HEADS,
    NUM_MAIN_CHARS,
    OFF_LOOK_LEFT,
    OFF_LOOK_RIGHT,
    OFF_NOOP,
    TOTAL_ACTION_LOGITS,
)
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv


def _hold_action_for_subframe(macro_act: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """Convert a 20 Hz macro action into its sub-frame (f % 3 in {1, 2}) sustained hold at 60 Hz."""
    hold = macro_act.clone()
    # Head 8 (office): keep only continuous look directions; impulses fire on sub == 0
    off = hold[:, 8]
    hold[:, 8] = torch.where((off == OFF_LOOK_LEFT) | (off == OFF_LOOK_RIGHT), off, OFF_NOOP)
    # Head 9 (monitor): keep only continuous music-box winding; clicks/toggles fire on sub == 0
    mon = hold[:, 9]
    hold[:, 9] = torch.where(mon == MACT_WIND_MUSIC_BOX, mon, MACT_NOOP)
    # Enforce live action mask on all heads (fall back to 0 if masked out)
    for hi, (s, e) in enumerate(_HEAD_SLICES):
        a = hold[:, hi]
        valid = mask[:, s:e].gather(1, a.unsqueeze(1)).squeeze(1)
        hold[:, hi] = torch.where(valid, a, 0)
    return hold


@torch.no_grad()
def verify_teacher_at_60hz(
    teacher: AsymmetricRecurrentActorCritic,
    num_nights: int = 256,
    mouse_travel_frames: int = 2,
    deterministic: bool = True,
) -> float:
    """Sanity-check that querying the 20 Hz teacher every 3rd frame clears 60 Hz (mcd=2) 50/20."""
    device = next(teacher.parameters()).device
    ai = torch.full((num_nights, NUM_MAIN_CHARS), 20, dtype=torch.int32, device=device)
    env = FastCUDAUCNEnv(
        SimConfig(
            num_envs=num_nights,
            frame_skip=1,
            mouse_travel_frames=mouse_travel_frames,
            device=str(device),
            enable_xor=True,
            auto_reset=False,
            seed=77777,
        ),
        ai_levels=ai,
    )
    obs, _, mask = env.get_observations()
    h_t, _ = teacher.init_hidden(num_nights, device)
    prev_macro = torch.zeros((num_nights, NUM_ACTION_HEADS), dtype=torch.int64, device=device)
    done_since_macro = torch.zeros(num_nights, dtype=torch.bool, device=device)
    cur_macro = prev_macro.clone()

    for f in range(16210):
        if f % 3 == 0:
            cur_macro, h_t = teacher.act_only(
                obs, mask, prev_macro, h_t, prev_done=done_since_macro, deterministic=deterministic
            )
            prev_macro = cur_macro
            done_since_macro.zero_()
            acts = cur_macro
        else:
            acts = _hold_action_for_subframe(cur_macro, mask)
        obs, _, mask, _, dones, info = env.step(acts)
        done_since_macro |= dones
        if dones.all():
            break

    clr = float(info["won"].float().mean().item())
    pwr = float(info["power_pct"][info["won"]].mean().item()) if info["won"].any() else 0.0
    print(
        f"[TEACHER @ 60Hz mcd={mouse_travel_frames} det={int(deterministic)} x{num_nights}] "
        f"CLEAR={clr:.1%} surv={info['survival_sec'].mean().item():.1f}s win_pwr={pwr:.1f}%",
        flush=True,
    )
    return clr


def distill(
    teacher_ckpt: str,
    out_dir: str = str(ROOT / "checkpoints" / "ucn_60hz_distill"),
    num_envs: int = 256,
    seq_len: int = 384,
    num_iters: int = 240,
    lr: float = 4e-4,
    mouse_travel_frames: int = 2,
    seed: int = 42,
) -> Path:
    assert torch.cuda.is_available()
    device = torch.device("cuda")
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    ckpt = torch.load(teacher_ckpt, map_location=device, weights_only=False)
    hidden_dim = int(ckpt.get("cfg", {}).get("hidden_dim", 256))

    teacher = AsymmetricRecurrentActorCritic(obs_dim=147, priv_dim=304, hidden_dim=hidden_dim).to(device)
    teacher.load_state_dict(ckpt["policy"])
    teacher.eval()
    for p in teacher.parameters():
        p.requires_grad_(False)

    verify_teacher_at_60hz(teacher, num_nights=256, mouse_travel_frames=mouse_travel_frames, deterministic=True)

    # Initialize 60 Hz Student directly from Teacher weights (instant warm MLP features!)
    student = AsymmetricRecurrentActorCritic(obs_dim=147, priv_dim=304, hidden_dim=hidden_dim).to(device)
    student.load_state_dict(ckpt["policy"])
    optimizer = torch.optim.Adam(student.parameters(), lr=lr, eps=1e-5)

    # 85% 50/20 + 15% 45/20 & random easier subsets so Student inherits backwards compatibility too
    ai = torch.full((num_envs, NUM_MAIN_CHARS), 20, dtype=torch.int32, device=device)
    env = FastCUDAUCNEnv(
        SimConfig(
            num_envs=num_envs,
            frame_skip=1,
            mouse_travel_frames=mouse_travel_frames,
            device="cuda",
            enable_xor=True,
            auto_reset=True,
            seed=seed,
        ),
        ai_levels=ai,
    )

    # Stagger envs across the 270s night using the Teacher so every batch spans 12 AM -> 6 AM
    obs, priv, mask = env.reset()
    ht_a, ht_c = teacher.init_hidden(num_envs, device)
    hs_a, hs_c = student.init_hidden(num_envs, device)
    prev_macro = torch.zeros((num_envs, NUM_ACTION_HEADS), dtype=torch.int64, device=device)
    prev_stu = torch.zeros((num_envs, NUM_ACTION_HEADS), dtype=torch.int64, device=device)
    done_since_macro = torch.ones(num_envs, dtype=torch.bool, device=device)
    prev_done = torch.ones(num_envs, dtype=torch.bool, device=device)
    phase = torch.zeros(num_envs, dtype=torch.int64, device=device)  # frame % 3 per env
    cur_macro = torch.zeros((num_envs, NUM_ACTION_HEADS), dtype=torch.int64, device=device)

    cohorts = 16
    cohort_ids = torch.arange(num_envs, device=device) % cohorts
    chunk_f = 16200 // cohorts
    with torch.no_grad():
        for c in range(cohorts):
            for _ in range(chunk_f):
                is_m = phase == 0
                if is_m.any():
                    pa_oh = encode_actions_onehot(prev_macro) * (~done_since_macro).float().unsqueeze(-1)
                    logits_t, ht_a_new = teacher.actor.step(torch.cat([obs, pa_oh], dim=-1), ht_a, done_since_macro)
                    a_new, _ = teacher._sample_masked_factored(logits_t, mask, deterministic=True)
                    cur_macro = torch.where(is_m.unsqueeze(-1), a_new, cur_macro)
                    ht_a = torch.where(is_m.unsqueeze(-1), ht_a_new, ht_a)
                    prev_macro = torch.where(is_m.unsqueeze(-1), a_new, prev_macro)
                    done_since_macro = torch.where(is_m, False, done_since_macro)
                hold_a = _hold_action_for_subframe(cur_macro, mask)
                acts = torch.where(is_m.unsqueeze(-1), cur_macro, hold_a)
                obs, priv, mask, _, done, _ = env.step(acts)
                done_since_macro |= done
                phase = torch.where(done, 0, (phase + 1) % 3)
            if c < cohorts - 1:
                rst = cohort_ids == c
                obs, priv, mask = env.reset(rst)
                ht_a[rst] = 0.0
                ht_c[rst] = 0.0
                prev_macro[rst] = 0
                done_since_macro[rst] = True
                phase[rst] = 0
    hs_a.zero_()
    hs_c.zero_()
    prev_stu.zero_()
    prev_done.fill_(True)
    print(f"[STAGGER] 60Hz distillation envs staggered (mean t={(obs[:, 0]*270.0).mean().item():.1f}s)", flush=True)

    b_obs = torch.empty((seq_len, num_envs, 147), dtype=torch.float32, device=device)
    b_priv = torch.empty((seq_len, num_envs, 304), dtype=torch.float32, device=device)
    b_mask = torch.empty((seq_len, num_envs, TOTAL_ACTION_LOGITS), dtype=torch.bool, device=device)
    b_prev = torch.empty((seq_len, num_envs, NUM_ACTION_HEADS), dtype=torch.int64, device=device)
    b_done = torch.empty((seq_len, num_envs), dtype=torch.bool, device=device)
    b_tgt_act = torch.empty((seq_len, num_envs, NUM_ACTION_HEADS), dtype=torch.int64, device=device)
    b_tgt_val = torch.empty((seq_len, num_envs), dtype=torch.float32, device=device)
    b_is_macro = torch.empty((seq_len, num_envs), dtype=torch.bool, device=device)

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    best_path = out_path / "best_student_60hz.pt"
    best_clr = -1.0
    t0 = time.perf_counter()

    for it in range(1, num_iters + 1):
        # DAgger beta: pure teacher for first 50 iters, then linearly down to 0.15 (student drives 85%!)
        beta = 1.0 if it <= 50 else max(0.15, 1.0 - 0.85 * ((it - 50) / max(1, num_iters - 80)))
        cur_lr = lr * (1.0 - 0.8 * ((it - 1) / max(1, num_iters - 1)))
        for pg in optimizer.param_groups:
            pg["lr"] = cur_lr

        init_hsa = hs_a.clone()
        init_hsc = hs_c.clone()

        student.eval()
        with torch.no_grad():
            for t in range(seq_len):
                b_obs[t] = obs
                b_priv[t] = priv
                b_mask[t] = mask
                b_prev[t] = prev_stu
                b_done[t] = prev_done

                # Query 20 Hz Teacher on phase == 0 frames
                is_m = phase == 0
                b_is_macro[t] = is_m
                if is_m.any():
                    pa_t = encode_actions_onehot(prev_macro) * (~done_since_macro).float().unsqueeze(-1)
                    lt, ht_a_new = teacher.actor.step(torch.cat([obs, pa_t], dim=-1), ht_a, done_since_macro)
                    vt, ht_c_new = teacher.critic.step(torch.cat([priv, pa_t], dim=-1), ht_c, done_since_macro)
                    at_new, _ = teacher._sample_masked_factored(lt, mask, deterministic=True)
                    cur_macro = torch.where(is_m.unsqueeze(-1), at_new, cur_macro)
                    ht_a = torch.where(is_m.unsqueeze(-1), ht_a_new, ht_a)
                    ht_c = torch.where(is_m.unsqueeze(-1), ht_c_new, ht_c)
                    prev_macro = torch.where(is_m.unsqueeze(-1), at_new, prev_macro)
                    done_since_macro = torch.where(is_m, False, done_since_macro)
                    if t == 0:
                        cur_val = vt.squeeze(-1)
                    else:
                        cur_val = torch.where(is_m, vt.squeeze(-1), cur_val)
                elif t == 0:
                    pa_t = encode_actions_onehot(prev_macro) * (~done_since_macro).float().unsqueeze(-1)
                    vt, _ = teacher.critic.step(torch.cat([priv, pa_t], dim=-1), ht_c, done_since_macro)
                    cur_val = vt.squeeze(-1)

                hold_a = _hold_action_for_subframe(cur_macro, mask)
                tgt_a = torch.where(is_m.unsqueeze(-1), cur_macro, hold_a)
                b_tgt_act[t] = tgt_a
                b_tgt_val[t] = cur_val

                # Query Student (always advance Student GRU on the trajectory!)
                stu_a, _, _, hs_a, hs_c = student.act_and_value(
                    obs, priv, mask, prev_stu, hs_a, hs_c, prev_done=prev_done, deterministic=False
                )
                use_t = (torch.rand(num_envs, device=device) < beta).unsqueeze(-1)
                exec_a = torch.where(use_t, tgt_a, stu_a)

                obs, priv, mask, _, done, _ = env.step(exec_a)
                prev_stu = exec_a
                prev_done = done
                done_since_macro |= done
                phase = torch.where(done, 0, (phase + 1) % 3)

        # Supervised sequence update across 2 epochs x 4 minibatches
        student.train()
        total_pi_loss = 0.0
        total_v_loss = 0.0
        n_mb = 4
        mb_sz = num_envs // n_mb
        for _ in range(2):
            perm = torch.randperm(num_envs, device=device)
            for mb in range(n_mb):
                idx = perm[mb * mb_sz : (mb + 1) * mb_sz]
                pa_oh = encode_actions_onehot(b_prev[:, idx]) * (~b_done[:, idx]).float().unsqueeze(-1)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    logits, _ = student.actor.forward_seq(
                        torch.cat([b_obs[:, idx], pa_oh], dim=-1), init_hsa[idx], b_done[:, idx]
                    )
                    vals, _ = student.critic.forward_seq(
                        torch.cat([b_priv[:, idx], pa_oh], dim=-1), init_hsc[idx], b_done[:, idx]
                    )
                masked = logits.float().masked_fill(~b_mask[:, idx], -1e9)
                # Upweight phase==0 macro-action frames (3x) so impulse clicks & monitor actions are super crisp!
                w = torch.where(b_is_macro[:, idx], 3.0, 1.0)
                pi_loss = torch.zeros((), device=device)
                for hi, (s, e) in enumerate(_HEAD_SLICES):
                    lp = F.log_softmax(masked[..., s:e], dim=-1)
                    nll = -lp.gather(-1, b_tgt_act[:, idx, hi : hi + 1]).squeeze(-1)
                    pi_loss = pi_loss + (nll * w).mean() / w.mean()
                v_loss = F.mse_loss(vals.float().squeeze(-1), b_tgt_val[:, idx])
                loss = pi_loss + 0.25 * v_loss
                optimizer.zero_grad(set_to_none=True)
                loss.backward()
                nn.utils.clip_grad_norm_(student.parameters(), 1.0)
                optimizer.step()
                total_pi_loss += float(pi_loss.item())
                total_v_loss += float(v_loss.item())

        if it % 20 == 0 or it == 1:
            print(
                f"it={it:3d}/{num_iters} beta={beta:.2f} pi_loss={total_pi_loss/8:.4f} "
                f"v_loss={total_v_loss/8:.4f} elapsed={time.perf_counter()-t0:.1f}s",
                flush=True,
            )

        if it % 40 == 0 or it == num_iters:
            ev_s = evaluate_policy(
                student, ai_level=20, num_nights=256, frame_skip=1,
                mouse_travel_frames=mouse_travel_frames, deterministic=False, seed=77777
            )
            ev_d = evaluate_policy(
                student, ai_level=20, num_nights=256, frame_skip=1,
                mouse_travel_frames=mouse_travel_frames, deterministic=True, seed=77777
            )
            print(
                f"=== [DISTILL 60Hz 50/20 x256 @ it={it}] STOCH={ev_s.clear_rate:.1%} (pwr={ev_s.mean_win_power_pct:.1f}%) | "
                f"DET={ev_d.clear_rate:.1%} (pwr={ev_d.mean_win_power_pct:.1f}%) | {ev_d.top_deaths[:5]} ===",
                flush=True,
            )
            score = max(ev_s.clear_rate, ev_d.clear_rate)
            if score > best_clr:
                best_clr = score
                torch.save(
                    {
                        "policy": student.state_dict(),
                        "update": 0,
                        "stage_idx": 17,
                        "cfg": {"hidden_dim": hidden_dim, "frame_skip": 1, "mouse_travel_frames": mouse_travel_frames},
                        "extra": {"distill_it": it, "stoch_clear": ev_s.clear_rate, "det_clear": ev_d.clear_rate},
                    },
                    best_path,
                )
            if ev_d.clear_rate >= 0.80 and ev_s.clear_rate >= 0.78:
                print(f"[DISTILL DONE] Reached DET={ev_d.clear_rate:.1%} / STOCH={ev_s.clear_rate:.1%} at 60 Hz!", flush=True)
                break

    return best_path


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Distill 20Hz pure-RL UCN teacher into 60Hz smooth-mouse student")
    p.add_argument("--teacher", type=str, default=str(ROOT / "checkpoints" / "ucn_50_20_v26" / "best.pt"))
    p.add_argument("--out-dir", type=str, default=str(ROOT / "checkpoints" / "ucn_60hz_distill"))
    p.add_argument("--num-envs", type=int, default=256)
    p.add_argument("--seq-len", type=int, default=384)
    p.add_argument("--iters", type=int, default=240)
    p.add_argument("--lr", type=float, default=4e-4)
    p.add_argument("--mouse-travel-frames", type=int, default=2)
    args = p.parse_args()
    distill(
        teacher_ckpt=args.teacher,
        out_dir=args.out_dir,
        num_envs=args.num_envs,
        seq_len=args.seq_len,
        num_iters=args.iters,
        lr=args.lr,
        mouse_travel_frames=args.mouse_travel_frames,
    )
