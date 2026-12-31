"""Held-out evaluation harness: measures clear rate, survival time, power remaining, and death-cause histogram."""

from __future__ import annotations

import argparse
from collections import Counter
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import torch

from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, check_mem_version, policy_from_state_dict
from ucnrl.sim.constants import CHAR_NAMES, NIGHT_FRAMES, NUM_ACTION_HEADS, NUM_MAIN_CHARS, STAGE_2_CHARS
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv
from ucnrl.train.step_graph import StepGraph, actor_steps, can_record, step_owners


# What a checkpoint's ``cfg`` says about the player it was trained as
AS_TRAINED = ("action_delay_frames", "action_delay_max", "early_clicks", "mask_blind", "cam_static", "flip_light", "fall_acts", "mask_pointer", "pt_reflex", "late_pause",
              "foxy_look", "fetch_coin", "foxy_glimpse", "foxy_flips", "hear_model", "see_model")


@dataclass
class EvalResult:
    label: str
    ai_level: int
    num_active_chars: int
    frame_skip: int
    num_nights: int
    clear_rate: float
    mean_survival_sec: float
    median_survival_sec: float
    mean_win_power_pct: float
    top_deaths: List[Tuple[str, int]]
    by_level: Optional[Dict[int, float]] = None  # win rate at each of several levels


def _build_eval_roster(
    num_nights: int,
    ai_level: int,
    num_active_chars: int,
    device: torch.device,
    seed: int,
    fixed_chars: Optional[Tuple[int, ...]] = None,
) -> torch.Tensor:
    if num_active_chars >= NUM_MAIN_CHARS:
        return torch.full((num_nights, NUM_MAIN_CHARS), ai_level, dtype=torch.int32, device=device)
    ai = torch.zeros((num_nights, NUM_MAIN_CHARS), dtype=torch.int32, device=device)
    if fixed_chars is not None:
        idx = torch.tensor(fixed_chars, dtype=torch.long, device=device)
        ai[:, idx] = ai_level
        return ai
    gen = torch.Generator(device="cpu").manual_seed(seed + 1337)
    for r in range(num_nights):
        perm = torch.randperm(NUM_MAIN_CHARS, generator=gen)[:num_active_chars]
        ai[r, perm.to(device)] = ai_level
    return ai


@torch.no_grad()
def evaluate_policy(
    policy: AsymmetricRecurrentActorCritic,
    ai_level: int = 20,
    num_nights: int = 1000,
    frame_skip: int = 3,
    enable_xor: bool = True,
    high_ai_mode: str = "unlocked_mod",
    deterministic: bool = False,
    seed: int = 99999,
    num_active_chars: int = NUM_MAIN_CHARS,
    fixed_chars: Optional[Tuple[int, ...]] = None,
    mouse_travel_frames: int = 0,
    label: Optional[str] = None,
    action_delay_frames: int = 0,
    action_delay_max: int = -1,
    early_clicks: int = 0,
    mask_blind: int = 0,
    cam_static: bool = False,
    flip_light: bool = False,
    fall_acts: bool = False,
    mask_pointer: int = 0,
    pt_reflex: bool = False,
    late_pause: bool = False,
    foxy_look: bool = False,
    fetch_coin: int = 0,
    foxy_glimpse: bool = False,
    foxy_flips: bool = False,
    hear_model: bool = False,
    see_model: bool = False,
    foxy_soft: bool = False,
    levels: Optional[Tuple[int, ...]] = None,
) -> EvalResult:
    """``levels``: the nights are shared out evenly among these, instead of ``ai_level``. Evaluate a strictly fair-play Actor (`act_only`) over `num_nights` fixed held-out seeded nights. ``foxy_soft``: the expected win rate, with
    Foxy's luck counted instead of rolled (about a third of the noise)."""
    policy.eval()
    device = next(policy.parameters()).device
    ai = _build_eval_roster(num_nights, ai_level, num_active_chars, device, seed, fixed_chars=fixed_chars)
    if levels:
        ai = torch.tensor(levels, dtype=ai.dtype, device=device)[torch.arange(num_nights, device=device) % len(levels)].unsqueeze(1).expand_as(ai).contiguous()
    env = FastCUDAUCNEnv(
        SimConfig(
            num_envs=num_nights,
            frame_skip=frame_skip,
            device=str(device),
            high_ai_mode=high_ai_mode,
            enable_xor=enable_xor,
            auto_reset=False,
            mouse_travel_frames=mouse_travel_frames,
            action_delay_frames=action_delay_frames,
            action_delay_max=action_delay_max,
            seed=seed,
            public_memory=getattr(policy, "mem_version", 0) > 0,
            mem_version=getattr(policy, "mem_version", 0),
            action_hold=getattr(policy, "action_hold", False),
            early_clicks=early_clicks,
            mask_blind=mask_blind,
            cam_static=cam_static,
            flip_light=flip_light,
            fall_acts=fall_acts,
            mask_pointer=mask_pointer,
            pt_reflex=pt_reflex,
            late_pause=late_pause,
            foxy_look=foxy_look,
            fetch_coin=fetch_coin,
            foxy_glimpse=foxy_glimpse,
            foxy_flips=foxy_flips,
            hear_model=hear_model,
            see_model=see_model,
            foxy_soft=foxy_soft,
        ),
        ai_levels=ai,
    )
    obs, _, mask = env.get_observations()
    flat = lambda dt: torch.zeros(num_nights, dtype=dt, device=device)  # noqa: E731
    st = {"obs": obs, "mask": mask, "h": policy.init_hidden(num_nights, device)[0],
          "prev": torch.zeros((num_nights, getattr(policy, "num_heads", NUM_ACTION_HEADS)), dtype=torch.int64, device=device),
          "done": ~flat(torch.bool), "won": flat(torch.bool), "death": flat(torch.int32), "surv": flat(torch.float32),
          "pwr": flat(torch.float32)}
    if foxy_soft:
        st["odds"] = 1.0 + flat(torch.float32)
    steps = 30  # nights that are over stand still, so checking for the end now and then is enough
    body = actor_steps(policy, env, steps, deterministic=deterministic)
    graph = StepGraph(body, st, *step_owners(env)) if can_record(env) else None
    for _ in range((NIGHT_FRAMES // frame_skip + 10) // steps + 1):
        st = graph.run() if graph is not None else body(st)
        if st["done"].all():
            break

    won, surv, pwr = st["won"], st["surv"], st["pwr"]
    deaths = st["death"].cpu().tolist()

    clear_rate = float((won * st.get("odds", 1.0)).float().mean().item())
    mean_surv = float(surv.mean().item())
    med_surv = float(surv.median().item())
    win_pwr = float(pwr[won].mean().item()) if won.any() else 0.0
    counts = Counter(CHAR_NAMES[c] if c >= 0 else "CLEARED" for c in deaths)
    if foxy_soft:
        counts["Foxy"] = round(float((1.0 - st["odds"]).sum()))
        counts["CLEARED"] = round(clear_rate * num_nights)
    top_deaths = counts.most_common(10)

    return EvalResult(
        label=label or f"{num_active_chars}/{ai_level}",
        ai_level=ai_level,
        num_active_chars=num_active_chars,
        frame_skip=frame_skip,
        num_nights=num_nights,
        clear_rate=clear_rate,
        mean_survival_sec=mean_surv,
        median_survival_sec=med_surv,
        mean_win_power_pct=win_pwr,
        top_deaths=top_deaths,
        by_level={lv: round(float((won * st.get("odds", 1.0)).float()[ai[:, 0] == lv].mean()), 3) for lv in levels} if levels else None,
    )


def evaluate_suite(
    ckpt_path: str,
    suite: str = "standard",
    num_nights: int = 1000,
    frame_skip: Optional[int] = None,
    mouse_travel_frames: int = 0,
    deterministic: bool = False,
    seed: int = 99999,
    levels: Tuple[int, ...] = (),
    foxy_soft: bool = False,
) -> List[EvalResult]:
    """Evaluate a checkpoint across backwards-compatible easier modes + target 50/20..50/77, or with everybody at each of ``levels``. It sees, hears
    and moves as it was trained to."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(ckpt_path, map_location=device, weights_only=False)
    cfg_dict = ckpt.get("cfg", {})
    hidden_dim = int(cfg_dict.get("hidden_dim", 256))
    fskip = int(frame_skip if frame_skip is not None else cfg_dict.get("frame_skip", 3))
    check_mem_version(ckpt)
    policy = policy_from_state_dict(ckpt["policy"], device, hidden_dim=hidden_dim)
    policy.eval()

    modes: List[Tuple[str, int, int, Optional[Tuple[int, ...]]]] = [
        ("10/5 (random)", 5, 10, None),
        ("25/10 (random)", 10, 25, None),
        ("45/20", 20, 45, tuple(STAGE_2_CHARS)),
        ("50/20", 20, 50, None),
    ]
    if suite == "full":
        modes.extend(
            [
                ("50/50", 50, 50, None),
                ("50/60", 60, 50, None),
                ("50/70", 70, 50, None),
                ("50/75", 75, 50, None),
                ("50/77", 77, 50, None),
            ]
        )

    if levels:
        modes = [(f"50/{k}", k, NUM_MAIN_CHARS, None) for k in levels]
    as_trained = {k: cfg_dict[k] for k in AS_TRAINED if k in cfg_dict}
    travel = mouse_travel_frames or int(cfg_dict.get("mouse_travel_frames", 0))

    results: List[EvalResult] = []
    for name, ai_lv, n_ch, fchars in modes:
        ev = evaluate_policy(
            policy,
            ai_level=ai_lv,
            num_nights=num_nights,
            frame_skip=fskip,
            enable_xor=True,
            deterministic=deterministic,
            seed=seed,
            num_active_chars=n_ch,
            fixed_chars=fchars,
            mouse_travel_frames=travel,
            label=name,
            foxy_soft=foxy_soft,
            **as_trained,
        )
        results.append(ev)
        print(
            f"[EVAL {name:<14s} fskip={fskip} mcd={travel} det={int(deterministic)} x{num_nights}] "
            f"CLEAR={ev.clear_rate:6.1%} surv={ev.mean_survival_sec:5.1f}s (med {ev.median_survival_sec:5.1f}s) "
            f"win_pwr={ev.mean_win_power_pct:4.1f}% | {ev.top_deaths[:5]}",
            flush=True,
        )
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description="Multi-difficulty held-out UCN policy evaluator")
    p.add_argument("--ckpt", type=str, required=True)
    p.add_argument("--suite", type=str, default="standard", choices=["standard", "full"])
    p.add_argument("--nights", type=int, default=1000)
    p.add_argument("--frame-skip", type=int, default=None)
    p.add_argument("--mouse-travel-frames", type=int, default=0)
    p.add_argument("--deterministic", action="store_true")
    p.add_argument("--seed", type=int, default=99999)
    p.add_argument("--levels", type=int, nargs="*", default=[], help="everybody at each of these AI levels, instead of the suite")
    p.add_argument("--expected", action="store_true", help="expected win rate: Foxy's luck is counted, not rolled")
    args = p.parse_args()
    evaluate_suite(
        ckpt_path=args.ckpt,
        suite=args.suite,
        num_nights=args.nights,
        frame_skip=args.frame_skip,
        mouse_travel_frames=args.mouse_travel_frames,
        deterministic=args.deterministic,
        seed=args.seed,
        levels=tuple(args.levels),
        foxy_soft=args.expected,
    )
