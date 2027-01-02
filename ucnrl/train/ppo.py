"""GPU-native CleanRL-style Asymmetric Recurrent PPO trainer for Ultimate Custom Night.

Runs FastCUDAUCNEnv (N=1024..2048 parallel envs on RTX 3080 Ti) + MLP+GRU Actor
(strictly observable) + privileged MLP+GRU Critic with automatic curriculum promotion,
death-cause attribution, held-out 1,000-night evaluation, and checkpointing.
"""

from __future__ import annotations

import argparse
import copy
import dataclasses
import json
import os
import time
from collections import Counter
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Dict, Optional

import torch

from ucnrl.agents.eval import evaluate_policy
from ucnrl.agents.policy import _HEAD_SLICES, AsymmetricRecurrentActorCritic, check_mem_version, load_weights, policy_from_state_dict
from ucnrl.agents.windows import WindowTeacher
from ucnrl.agents.teacher import Cam5CheckTeacher, MonitorTeacher, PolicyTeacher
from ucnrl.paths import ROOT
from ucnrl.sim.constants import CHAR_NAMES, FOXY_RISK, FOXY_STAY
from ucnrl.sim.cohort_env import CohortEnv
from ucnrl.sim.public_memory import MEM_VERSION
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv
from ucnrl.train.bank import StateBank
from ucnrl.train.curriculum import CURRICULUM_STAGES, AiLadder, AiMix, CurriculumManager
from ucnrl.train.step_graph import StepGraph, actor_steps, can_record, step_owners
from ucnrl.train.update import STATS, PPOUpdate, load_optimizer, make_optimizer


@dataclass
class PPOConfig:
    run_name: str = "ucn_50_20"
    seed: int = 42
    num_envs: int = 1024
    rollout_steps: int = 128
    ai_ladder: str = ""  # "20:25:70:0.25": all 50 characters, AI rising from 25 to 70 whenever a quarter of the nights is won (curriculum.AiLadder)
    night_bank: float = 0.0  # share of the nights just begun that are given up for one from the middle, put aside before (train/bank.py)
    frame_skip: int = 3  # 3=20Hz (50/20), 1=60Hz (50/50 -> 50/70+)
    high_ai_mode: str = "unlocked_mod"

    start_stage: int = 0
    max_stage: int = 17  # 17 = S9_50x20_PURE; 23 = S15_50x70
    eval_window: int = 256
    total_updates: int = 1500
    eval_every: int = 100
    eval_nights: int = 500
    eval_ai_level: int = 20

    bptt: int = 0  # > 0: the gradient reaches back so many steps, a part of the rollout (train/update.py); short windows are fast where nights are short
    hidden_dim: int = 256
    by_level: bool = False       # every AI level has its own gains and shifts in the network (policy.RecurrentHeadNet)
    notes_coef: float = 0.0      # > 0: with --teacher windows (bc_coef above 0) the network also learns to say what the script keeps in mind, from its own memory
    bc_care: float = 0.0         # > 0: imitation counts up to so many times more right before the player died: what is left are rare slips, a hundred kinds of them, and most cost nothing
    bc_heads: str = ""           # with bc_norm heads: how much imitation counts on each action head, "left,right,front,side,fan,tool,mask,light,office,monitor"; "" = all alike
    critic_until: int = 0        # > 0: up to this update only the critic learns, and the player stays as he is; then his learning rate rises over 20 updates
    critic_lr: float = 0.0       # > 0: the critic's own learning rate; what teaches it would wreck the player
    anchor: float = 0.0          # > 0: weight of the KL per step from the player of the checkpoint ``anchor_from`` (sharpened alike), fading to a tenth over anchor_updates
    anchor_from: str = ""
    anchor_updates: int = 1000
    sharpen: float = 1.0         # on resume from another run: the player's odds to this power, so that he errs less when his actions are drawn
    lr: float = 6e-4
    min_lr: float = 1e-4
    gamma: float = 0.9985
    gae_lambda: float = 0.95
    reward_scale: float = 0.05
    ppo_epochs: int = 4
    num_minibatches: int = 8
    clip_coef: float = 0.2
    vf_coef: float = 0.5
    ent_coef_start: float = 0.004
    ent_coef_end: float = 0.0004
    mon_ent_mult: float = 1.0  # extra entropy weight on MON_UP monitor_action head
    mon_temp: float = 1.0  # exact on-policy softmax temperature on post-XOR MON_UP head 9 (strictly 1.0 on 50/20+!)
    soften_mon_head: float = 1.0  # scale actor monitor-head weights on resume to unlock newly relevant cams
    max_grad_norm: float = 0.5
    target_kl: float = 0.04

    obs_noise_std: float = 0.0
    obs_dropout_prob: float = 0.0
    action_delay_frames: int = 0
    action_delay_max: int = -1  # > action_delay_frames: input latency drawn per night (frames)
    foxy_s4_penalty: float = 20.0
    bc_coef: float = 0.0          # auxiliary imitation of a scripted teacher (ucnrl/agents/teacher.py)
    teacher: str = "cam5"         # cam5 = one CAM 05 look after a policy raise (FOXY_REVIEW); monitor = MonitorTeacher; none
    bc_decay_updates: int = 1000  # linear decay of bc_coef to 0 over this many updates
    pg_from: int = 0              # > 0: only imitation (and the critic) up to this update, then the policy gradient fades in over 100
    guide: float = 0.0            # --teacher windows: share of the rows that do as the teacher says, until update guide_full ...
    guide_full: int = 0
    guide_updates: int = 0        # ... and none any more from this one on
    bc_norm: str = "label"        # label = mean over labelled steps; all = sum over every step (see evaluate_sequences)
    mon_down_ent_mult: float = 1.0  # extra entropy weight on the monitor head while the monitor is down (raise or not)
    time_phases: bool = False  # print rollout vs update time (adds two syncs per update)
    reset_optimizer: bool = False  # resume with a fresh Adam even when the checkpoint's layout matches
    stagger: bool = True       # desynchronize envs across the night at start (skip only for benchmarks)
    public_memory: bool = False  # actor-only causal memory inputs (ucnrl/sim/public_memory.py)
    action_hold: bool = False    # policy-level hold heads for the monitor and fan (ucnrl/sim/action_hold.py)
    early_clicks: int = 0        # Reset Ventilation (1) and S behind it (2) can be chosen during the flip-up (SimConfig.early_clicks)
    mask_blind: int = 0          # Freddy's mask hides what its eyeholes don't show (SimConfig.mask_blind)
    fall_acts: bool = False      # Helpy and S while the screen goes down (SimConfig.fall_acts)
    stir: float = 0.0            # disturbances the player didn't cause, for a network that has to play the real game (SimConfig.stir)
    flip_light: bool = False     # the flashlight works while the screen goes down (SimConfig.flip_light)
    cam_static: bool = False     # camera views can't be read until their static has cleared (SimConfig.cam_static)
    mask_pointer: int = 0        # mask and pan need the pointer and so take time (SimConfig.mask_pointer)
    pt_reflex: bool = False      # Plushtrap is watched by a fixed routine through the action mask (ucnrl/sim/reflex.py)
    hear_model: bool = False     # the actor hears what can only be heard late and sometimes not at all (SimConfig.hear_model)
    see_model: bool = False      # ... and what can only be seen as the eyes report it, late, with gaps, sometimes wrong (SimConfig.see_model)
    late_pause: bool = False     # ... and sat out when he comes too late to be watched (SimConfig.late_pause)
    foxy_look: bool = False      # ... and Foxy is looked at once before 65 s (SimConfig.foxy_look)
    fetch_coin: int = 0          # ... and a Death Coin is fetched after a poor opening (SimConfig.fetch_coin)
    foxy_glimpse: bool = False   # ... raises under Foxy's figurine go by CAM 05 (SimConfig.foxy_glimpse)
    foxy_flips: bool = False     # ... and zero-loop raises bring Bonnie's figurine back (SimConfig.foxy_flips)
    power_potential: float = 0.0  # reward per percent of power short of a finish with 6 % left, as a potential (SimConfig)
    lure_share: float = 0.0      # training aid: share of the nights that start with the duct lure placed (SimConfig.lure_share)
    avg_decay: float = 0.0       # > 0: also test (and save when it is best) the running average of the weights, this much kept per update
    plush_share: float = 0.0     # training aid: share of the nights that start with plushies bought (SimConfig.plush_share)
    view_mix: str = ""           # "0.25,0.25,0.25": shares of rows with none / static / static + pointer of these three options
    mem_version: int = 0         # public_memory.MEM_VERSION the run was trained with (0 = none)
    foxy_soft: bool = False      # Foxy's luck from stage 9 on is counted, not rolled (SimConfig.foxy_soft); the win rate in the log is the expected one
    foxy_cost: float = 0.0       # > 0: expected-threshold Foxy cost c (FOXY_PLATEAU §3); use with --foxy-s4-penalty 0
    input_mix: str = ""        # "2:1-2:0.3,3:1-2:0.3,4:1-2:0.3,5:3-3:0.1": mouse travel : delay range : share of rows
    late_mix: str = ""         # "15:0.35,14:0.10": from stage late_from, these shares of rows always play those stages
    late_from: int = 16
    late_replay: float = 0.05  # random easier-subset replay share in the late block (no peek, no Foxy drill there)
    stage_bars: str = ""       # "15:0.0": promotion bar overrides per stage index
    mouse_travel_frames: int = 0  # Smooth-mouse travel cooldown (e.g. 2 at 60 Hz / frame_skip=1)
    shaping_override: float = -1.0  # >=0 overrides stage shaping weight

    resume: str = ""
    out_dir: str = str(ROOT)
    use_bf16: bool = True
    stop_at_eval_clear: float = 0.93  # Early-stop when held-out eval passes target!


def _parse_input_mix(spec: str) -> list:
    """"2:1-2:0.3,5:3-3:0.1" -> [(mouse_travel, delay_min, delay_max, share), ...] (shares normalized)."""
    out = []
    for part in filter(None, (s.strip() for s in spec.split(","))):
        mouse, delay, share = part.split(":")
        lo, hi = (delay.split("-") + [delay])[:2]
        out.append((int(mouse), int(lo), int(hi), float(share)))
    total = sum(s for *_, s in out)
    if out and (total <= 0 or any(s < 0 for *_, s in out)):
        raise ValueError(f"bad --input-mix {spec!r}")
    return [(m, lo, hi, s / total) for m, lo, hi, s in out]


def _with_input_mix(cohorts: list, spec: str) -> list:
    """Split every curriculum block into sub-blocks with their own input timing (mouse travel frames and a per-night
    input delay drawn in [lo, hi]), so each scenario is trained at every timing; row ranges and order are unchanged."""
    mix = _parse_input_mix(spec)
    if not mix:
        return cohorts
    out = []
    for a, b, over in cohorts:
        n, start = b - a, a
        for k, (mouse, lo, hi, share) in enumerate(mix):
            end = b if k == len(mix) - 1 else min(b, start + int(round(n * share)))
            if end > start:
                out.append((start, end, dict(over, mouse_travel_frames=mouse, action_delay_frames=lo,
                                             action_delay_max=hi)))
            start = end
    return out


def _parse_stage_map(spec: str) -> dict:
    """"15:0.35,14:0.1" -> {15: 0.35, 14: 0.1}"""
    out = {}
    for part in filter(None, (s.strip() for s in spec.split(","))):
        k, v = part.split(":")
        out[int(k)] = float(v)
    return out


def save_checkpoint(
    path: Path,
    policy: AsymmetricRecurrentActorCritic,
    optimizer: torch.optim.Optimizer,
    update: int,
    stage_idx: int,
    cfg: PPOConfig,
    extra: Optional[Dict] = None,
    avg: Optional[AsymmetricRecurrentActorCritic] = None,
    play_avg: bool = False,
) -> None:
    """``avg``: the running average of the weights, kept beside them under 'avg' so that the run can go on. ``play_avg``: nobody trains on from this file, so the average is its
    'policy', the one that everybody plays and measures, and the last weights, which jump from one update to the next (7 points at 45, 2027-01-01), are under 'last'."""
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        "policy": policy.state_dict(),
        "optimizer": optimizer.state_dict(),
        "update": update,
        "stage_idx": stage_idx,
        "cfg": asdict(cfg),
        "extra": extra or {},
    }
    if avg is not None:
        payload.update({"policy": avg.state_dict(), "last": policy.state_dict()} if play_avg else {"avg": avg.state_dict()})
    tmp = path.with_name(path.name + ".tmp")
    torch.save(payload, tmp)
    os.replace(tmp, path)  # readers (check_runs --eval) never see a half-written latest.pt


def starting_weights(ckpt: dict, own: bool) -> Tuple[dict, Optional[dict]]:
    """-> (weights to go on from, their running average if the file has one). Only an interrupted run (``own``) goes on from its last weights; whoever starts something new from
    another run's checkpoint gets the average, whether the file calls it 'avg' (latest.pt) or 'policy' (final.pt)."""
    last, avg = (ckpt["last"], ckpt["policy"]) if "last" in ckpt else (ckpt["policy"], ckpt.get("avg"))
    return (last if own or avg is None else avg), avg


def _stagger_envs(
    env: FastCUDAUCNEnv,
    policy: AsymmetricRecurrentActorCritic,
    device: torch.device,
    amp_dtype: Optional[torch.dtype],
    cohorts: int = 24,
) -> Dict[str, torch.Tensor]:
    """Desynchronize N parallel envs evenly across the full 270s night so every PPO batch
    samples all 6 hours (12 AM - 6 AM) uniformly instead of oscillating in lockstep."""
    st = _first_state(env, policy, device)
    chunk = max(1, 16200 // env.frame_skip // cohorts)
    steps = next(k for k in range(min(chunk, 32), 0, -1) if chunk % k == 0)
    cohort_ids = torch.arange(env.N, device=device) % cohorts
    policy.eval()
    h_c = st.pop("h_c")  # actor only: the critic's hidden state rebuilds within the first rollout (halves stagger cost)
    body = actor_steps(policy, env, steps, amp_dtype=amp_dtype)
    owners, gens = step_owners(env)
    graph = StepGraph(body, st, owners, gens) if can_record(env) else None
    with torch.no_grad():
        for c in range(cohorts):
            # Step active cohorts forward by `chunk` steps, then reset cohort `c` cleanly
            for _ in range(chunk // steps):
                st = graph.run() if graph is not None else body(st)
            if c < cohorts - 1:
                st = _reset_rows(env, st, cohort_ids == c)
                if graph is not None:
                    graph.load(**st)
                    st = graph.state
    return {k: v.clone() for k, v in st.items()} | {"h_c": h_c}


def _first_state(env, policy: AsymmetricRecurrentActorCritic, device: torch.device) -> Dict[str, torch.Tensor]:
    """What a decision step carries over to the next one, at the start of fresh nights."""
    obs, priv, mask = env.reset()
    h_a, h_c = policy.init_hidden(env.N, device)
    return {"obs": obs, "priv": priv, "mask": mask, "h": h_a, "h_c": h_c,
            "prev": torch.zeros((env.N, env.num_heads), dtype=torch.int64, device=device),
            "done": torch.ones(env.N, dtype=torch.bool, device=device)}


def _reset_rows(env, st: Dict[str, torch.Tensor], rows: torch.Tensor) -> Dict[str, torch.Tensor]:
    obs, priv, mask = env.reset(rows)
    keep = ~rows
    out = dict(st, obs=obs, priv=priv, mask=mask, prev=st["prev"] * keep.unsqueeze(1), done=st["done"] | rows)
    out.update({k: st[k] * keep.unsqueeze(1) for k in ("h", "h_c") if k in st})
    return out


def _rollout_steps(policy: AsymmetricRecurrentActorCritic, env, buf: Dict[str, torch.Tensor], steps: int, reward_scale: float,
                   amp_dtype: Optional[torch.dtype], mon_temp: float, teacher=None, greedy: bool = False, anchor=None):
    """Body for ``StepGraph``: play ``steps`` decisions and store them in ``buf`` from row ``state["t"]`` on."""
    policy.prepare()
    if anchor is not None:
        anchor.prepare()

    def body(s: Dict[str, torch.Tensor]) -> Dict[str, torch.Tensor]:
        def put(name: str, x: torch.Tensor) -> None:
            buf[name].index_copy_(0, s["t"], x.to(buf[name].dtype).unsqueeze(0))

        with torch.no_grad(), torch.amp.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
            for _ in range(steps):
                guided = getattr(teacher, "force", None)
                if guided is not None:  # some rows do as the teacher says: the mask leaves them no choice, so there is nothing to blame them for either
                    label = teacher.act(s["obs"], s["true"], s["mask"], s["prev"])
                    s["mask"] = guided(s["mask"], label)
                    put("teach", label)
                    if "notes" in buf:
                        put("notes", teacher.notes())
                for name in ("obs", "priv", "mask", "prev", "done"):
                    put(name, s[name])
                act, logp, val, s["h"], s["h_c"] = policy.act_and_value(
                    s["obs"], s["priv"], s["mask"], s["prev"], s["h"], s["h_c"], prev_done=s["done"], deterministic=greedy, mon_temp=mon_temp)
                if anchor is not None:
                    ref, s["h_ref"] = anchor.odds(s["obs"], s["prev"], s["h_ref"], s["done"])
                    put("ref", ref)
                put("act", act)
                put("logp", logp)
                put("val", val)
                whole = getattr(teacher, "sees_all", False)
                if whole and guided is None:
                    put("teach", teacher.act(s["obs"], s["true"], s["mask"], s["prev"]))
                elif whole:
                    pass
                elif teacher is not None:  # labels see the policy's own sampled action (on-policy; auxiliary loss only)
                    put("teach", teacher.act(s["obs"], s["priv"], s["mask"], act))
                obs, priv, mask, rew, done, info = env.step(act)
                put("rew", rew * reward_scale)
                put("term", done)
                for name, key in (("won", "won"), ("death", "death_cause"), ("surv", "survival_sec"), ("pwr", "power_pct")):
                    put(name, info[key])
                if "odds" in s:  # share of these nights that Foxy would have left alive (SimConfig.foxy_soft)
                    s["odds"] = torch.where(info["death_cause"] == FOXY_RISK, s["odds"] * FOXY_STAY, s["odds"])
                    put("odds", s["odds"])
                    s["odds"] = torch.where(done, 1.0, s["odds"])
                s.update(obs=obs, priv=priv, mask=mask, prev=act, done=done, t=s["t"] + 1)
                if whole:
                    s["true"] = env.true.to(s["true"].dtype)
                    teacher.observe(s["true"], act, info, done)
                elif teacher is not None:
                    teacher.reset(done)  # auto-reset rows start a new night
        return s

    return body


DEATH_COST = 50.0  # what the simulators take away for a death


@torch.no_grad()
def gae(rew: torch.Tensor, val: torch.Tensor, term: torch.Tensor, next_val: torch.Tensor, gamma: float, lam: float,
        stay: Optional[torch.Tensor] = None) -> torch.Tensor:
    """[T, N] generalized advantage estimates. ``stay``: chance to live on behind each step, where the simulator didn't roll for it."""
    go_on = (~term).float()
    if stay is not None:
        go_on = go_on * stay
    delta = rew + gamma * torch.cat([val[1:], next_val.unsqueeze(0)]) * go_on - val
    decay = gamma * lam * go_on
    adv = torch.empty_like(delta)
    adv[-1] = delta[-1]
    for t in range(len(delta) - 2, -1, -1):
        torch.addcmul(delta[t], decay[t], adv[t + 1], out=adv[t])
    return adv


class Foresight:
    """What the critic said in the middle of a night against what the rest of that night brought. (Its own targets say nothing about it: they contain what it said.)"""

    RANGES = ((1, 20), (21, 49), (50, 77))

    def __init__(self) -> None:
        self.said: Optional[torch.Tensor] = None

    @torch.no_grad()
    def add(self, buf: Dict[str, torch.Tensor], stay: Optional[torch.Tensor], gamma: float, levels: torch.Tensor) -> Optional[dict]:
        """After every rollout; once nearly all the nights are over: {range: share of the spread foreseen}."""
        T = len(buf["rew"])
        if self.said is None:
            self.said, self.levels = buf["val"][0].clone(), levels.clone()
            self.got, self.worth = torch.zeros_like(self.said), torch.ones_like(self.said)
            self.open = self.some = buf["obs"][0, :, 0].float() * 16200.0 > T  # (a night that has just begun may be given up for one from the bank)
        go_on = gamma * (~buf["term"]).float() * (1.0 if stay is None else stay)
        worth = torch.cat([torch.ones_like(go_on[:1]), torch.cumprod(go_on, 0)])
        self.got += self.worth * (worth[:-1] * buf["rew"]).sum(0) * self.open
        self.worth *= worth[-1]
        self.open = self.open & ~buf["term"].any(0)
        if float(self.open.float().sum()) > 0.02 * float(self.some.float().sum()):
            return None
        out = {}
        for a, b in self.RANGES:
            r = self.some & ~self.open & (self.levels >= a) & (self.levels <= b)
            if int(r.sum()) > 30:
                out[f"{a}-{b}"] = round(float(1.0 - (self.got - self.said)[r].var() / self.got[r].var().clamp(min=1e-8)), 3)
        self.said = None
        return out


@torch.no_grad()
def care(term: torch.Tensor, won: torch.Tensor, most: float, frames: float = 120.0) -> torch.Tensor:
    """[T, N] weights: 1, and up to 1 + ``most`` in the seconds before a night was lost."""
    out, c, keep = torch.empty(term.shape, device=term.device), torch.zeros(term.shape[1], device=term.device), 2.718281828 ** (-1.0 / frames)
    lost, on = (term & ~won).float(), keep * (~term).float()
    for t in range(len(term) - 1, -1, -1):
        c = lost[t] + on[t] * c
        out[t] = c
    return 1.0 + most * out


@torch.no_grad()
def slips(buf: Dict[str, torch.Tensor], every: int = 16) -> Dict[str, float]:
    """How often a minute he does something else than what the player of ``--anchor`` thinks likeliest."""
    names, out = ("left", "right", "front", "side", "fan", "tool", "mask", "light", "office", "monitor"), {}
    ref = buf["ref"][:, ::every].float().masked_fill(~buf["mask"][:, ::every], -1e9)
    for k, (s, e) in enumerate(_HEAD_SLICES[: len(names)]):
        out[names[k]] = round(3600.0 * float((ref[..., s:e].argmax(-1) != buf["act"][:, ::every, k]).float().mean()), 2)
    return out


def train(cfg: PPOConfig) -> Path:
    assert torch.cuda.is_available(), "Training requires CUDA GPU (RTX 3080 Ti)"
    device = torch.device("cuda")
    torch.manual_seed(cfg.seed)
    torch.cuda.manual_seed_all(cfg.seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True

    run_dir = Path(cfg.out_dir) / "runs" / cfg.run_name
    ckpt_dir = Path(cfg.out_dir) / "checkpoints" / cfg.run_name
    run_dir.mkdir(parents=True, exist_ok=True)
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    metrics_path = run_dir / "metrics.jsonl"

    if cfg.public_memory and not cfg.mem_version:  # checkpoints record the tracker revision they trained on
        cfg = dataclasses.replace(cfg, mem_version=MEM_VERSION)
    if cfg.teacher == "windows":
        cfg = dataclasses.replace(cfg, bc_norm="heads")
    own = bool(cfg.resume) and Path(cfg.resume).resolve().parent == ckpt_dir.resolve()  # an interrupted run goes on (train/keep.py)
    if own:
        cfg = dataclasses.replace(cfg, start_stage=torch.load(cfg.resume, map_location="cpu", weights_only=False)["stage_idx"])
    if cfg.mask_blind and cfg.public_memory and cfg.mem_version < 5:
        raise ValueError("--mask-blind needs memory v5: older trackers read the desk hidden by the mask as Bonnie's figurine")
    N = cfg.num_envs
    T = cfg.rollout_steps
    assert N % cfg.num_minibatches == 0, "num_envs must be divisible by num_minibatches"
    L = cfg.bptt or T
    assert T % L == 0, "rollout_steps must be a multiple of bptt"
    windows = T // L
    mb_envs = windows * N // cfg.num_minibatches

    curr = CurriculumManager(
        num_envs=N,
        device=device,
        start_stage=cfg.start_stage,
        max_stage=cfg.max_stage,
        eval_window=cfg.eval_window,
        late_mix=_parse_stage_map(cfg.late_mix),
        late_from=cfg.late_from,
        late_replay=cfg.late_replay,
        stage_bars=_parse_stage_map(cfg.stage_bars),
    ) if not cfg.ai_ladder else AiMix(N, device, cfg.ai_ladder, max(1024, cfg.eval_window)) if "=" in cfg.ai_ladder else AiLadder(N, device, cfg.ai_ladder, max(1024, cfg.eval_window), start=cfg.start_stage if own else None)
    ai_roster, en_xor, force_xor = curr.build_roster()
    shaping_w = cfg.shaping_override if cfg.shaping_override >= 0.0 else curr.current.shaping_weight

    sim_cfg = SimConfig(
        num_envs=N,
        frame_skip=cfg.frame_skip,
        device="cuda",
        high_ai_mode=cfg.high_ai_mode,
        enable_xor=en_xor,
        force_xor=force_xor,
        auto_reset=True,
        init_coins=curr.current.init_coins,
        init_has_dc=curr.current.init_has_dc,
        pt_spawn_delay=curr.current.pt_spawn_delay,
        pt_watch_req=curr.current.pt_watch_req,
        pt_auto_cam6=curr.current.pt_auto_cam6,
        plush_min_hour=curr.current.plush_min_hour,
        mouse_travel_frames=cfg.mouse_travel_frames,
        shaping_weight=shaping_w,
        obs_noise_std=cfg.obs_noise_std,
        obs_dropout_prob=cfg.obs_dropout_prob,
        action_delay_frames=cfg.action_delay_frames,
        action_delay_max=cfg.action_delay_max,
        foxy_s4_penalty=cfg.foxy_s4_penalty,
        foxy_cost=cfg.foxy_cost, foxy_soft=cfg.foxy_soft,
        seed=cfg.seed,
        public_memory=cfg.public_memory,
        mem_version=cfg.mem_version,
        action_hold=cfg.action_hold,
        early_clicks=cfg.early_clicks,
        mask_blind=cfg.mask_blind,
        cam_static=cfg.cam_static,
        flip_light=cfg.flip_light, stir=cfg.stir, fall_acts=cfg.fall_acts,
        mask_pointer=cfg.mask_pointer,
        pt_reflex=cfg.pt_reflex,
        late_pause=cfg.late_pause, foxy_look=cfg.foxy_look, fetch_coin=cfg.fetch_coin, foxy_glimpse=cfg.foxy_glimpse, foxy_flips=cfg.foxy_flips, hear_model=cfg.hear_model, see_model=cfg.see_model,
        power_potential=cfg.power_potential,
        lure_share=cfg.lure_share,
        plush_share=cfg.plush_share,
        view_mix=tuple(float(x) for x in cfg.view_mix.split(",") if x.strip()),
    )
    env = CohortEnv(sim_cfg, _with_input_mix(curr.cohort_overrides(), cfg.input_mix), ai_roster)  # per-block scenario settings (target/replay/peek/drill)

    policy = AsymmetricRecurrentActorCritic(
        obs_dim=env.obs_dim,
        priv_dim=env.priv_dim,
        hidden_dim=cfg.hidden_dim,
        mem_dim=env.mem_dim + env.hold_obs_dim,
        mem_version=cfg.mem_version if cfg.public_memory else 0,
        action_hold=cfg.action_hold,
        by_level=cfg.by_level,
        notes=WindowTeacher.NOTES if cfg.notes_coef > 0.0 else 0,
    ).to(device)
    optimizer = make_optimizer(policy, cfg.lr)

    start_update = 1
    if cfg.resume:
        ckpt = torch.load(cfg.resume, map_location=device, weights_only=False)
        check_mem_version(ckpt)
        start, start_avg = starting_weights(ckpt, own)
        load_weights(policy, start)
        if cfg.sharpen != 1.0 and not own:
            with torch.no_grad():
                policy.actor.out.weight.mul_(cfg.sharpen)
                policy.actor.out.bias.mul_(cfg.sharpen)
        if cfg.view_mix and not (ckpt.get("cfg") or {}).get("view_mix"):  # inputs 92 / 93 were always 0 before: their weights are untrained noise
            with torch.no_grad():
                for net in (policy.actor, policy.critic):
                    net.enc[0].weight[:, 92:94] = 0.0
        if cfg.soften_mon_head != 1.0:
            with torch.no_grad():
                m0 = 33  # monitor head = last head: logits 33..end (31 or 34 monitor actions)
                policy.actor.out.weight[m0:].mul_(cfg.soften_mon_head)
                policy.actor.out.bias[m0:].mul_(cfg.soften_mon_head)
        prev_fskip = ckpt.get("cfg", {}).get("frame_skip", cfg.frame_skip)
        if (
            "optimizer" in ckpt
            and not cfg.reset_optimizer
            and cfg.start_stage == ckpt.get("stage_idx", cfg.start_stage)
            and cfg.soften_mon_head == 1.0
            and cfg.frame_skip == prev_fskip
            and all(k in start and (start[k].shape == v.shape or k.endswith("enc.0.weight") and own) for k, v in policy.state_dict().items())  # same layout, but for new inputs
            and (own or cfg.sharpen == 1.0)
        ):
            try:
                load_optimizer(optimizer, ckpt["optimizer"], policy)
            except Exception as err:  # noqa: BLE001
                print(f"[RESUME] a fresh optimizer: {err}", flush=True)
        if own:
            start_update = ckpt["update"] + 1
        print(
            f"[RESUME] Loaded {cfg.resume}{'' if start_avg is None else ', its last weights' if own else ', its averaged weights'} (prev_upd={ckpt.get('update')}, prev_stage={ckpt.get('stage_idx')}) "
            f"-> starting at stage {curr.stage_idx} ({curr.current.name}) fskip={cfg.frame_skip} soften_mon={cfg.soften_mon_head}",
            flush=True,
        )

    print(
        f"[INIT] run={cfg.run_name} device={torch.cuda.get_device_name(0)} "
        f"N={N} T={T} fskip={cfg.frame_skip} stage={curr.stage_idx}:{curr.current.name} "
        f"actor_params={policy.actor_param_count():,} total_params={policy.total_param_count():,}",
        flush=True,
    )

    # Pre-allocated GPU rollout buffers
    # bf16 storage halves the two largest buffers (the network reads them under bf16 autocast anyway), so longer
    # rollouts / BPTT windows fit; obs cues are 0/1 flags or bounded fractions
    buf_dtype = torch.bfloat16 if cfg.use_bf16 else torch.float32
    shapes = {
        "obs": ((env.obs_dim,), buf_dtype), "priv": ((env.priv_dim,), buf_dtype), "mask": ((env.mask_dim,), torch.bool),
        "prev": ((env.num_heads,), torch.uint8), "act": ((env.num_heads,), torch.uint8), "logp": ((), torch.float32),
        "val": ((), torch.float32), "rew": ((), torch.float32),
        "done": ((), torch.bool),  # done BEFORE step t (episode start!)
        "term": ((), torch.bool),  # done AFTER step t (terminal!)
        "won": ((), torch.bool), "death": ((), torch.int32), "surv": ((), torch.float32), "pwr": ((), torch.float32),
    }
    if cfg.bc_coef > 0.0 and cfg.teacher != "none":
        # teacher labels: monitor head, mask head; or every head of a whole policy
        shapes["teach"] = ((2 if cfg.teacher in ("cam5", "monitor") else env.num_heads,), torch.int8)
        if cfg.notes_coef > 0.0:
            assert cfg.teacher == "windows", "--notes: what --teacher windows keeps in mind"
            shapes["notes"] = ((WindowTeacher.NOTES,), torch.bfloat16)
        if cfg.bc_care > 0.0:
            assert cfg.bc_norm == "heads", "--bc-care goes with --bc-norm heads"
            shapes["care"] = ((), torch.float32)
        assert not cfg.bc_heads or cfg.bc_norm == "heads", "--bc-heads goes with --bc-norm heads"
    anchor = None
    if cfg.anchor > 0.0:
        anchor = policy_from_state_dict(starting_weights(torch.load(cfg.anchor_from, map_location=device, weights_only=False), False)[0], device).eval()
        with torch.no_grad():
            anchor.actor.out.weight.mul_(cfg.sharpen)
            anchor.actor.out.bias.mul_(cfg.sharpen)
        shapes["ref"] = ((env.mask_dim,), torch.float16)
    if cfg.foxy_soft:
        shapes["odds"] = ((), torch.float32)
    shapes.update(adv=((), torch.float32), ret=((), torch.float32))
    buf = {k: torch.empty((T, N, *shape), dtype=dt, device=device) for k, (shape, dt) in shapes.items()}
    buf.update({k: torch.empty((windows * N, cfg.hidden_dim), device=device) for k in ("h0_a", "h0_c")})  # recurrent states at its start

    def make_teacher():
        if cfg.bc_coef <= 0.0 or cfg.teacher == "none":
            return None
        if cfg.teacher in ("cam5", "monitor"):
            return Cam5CheckTeacher(N, device) if cfg.teacher == "cam5" else MonitorTeacher(N, device)
        if cfg.teacher == "windows":
            assert cfg.public_memory and cfg.mem_version >= 8 and cfg.flip_light and cfg.early_clicks >= 3, "--teacher windows needs --mem-version 8, --flip-light, --early-clicks 3"
            return WindowTeacher(env.mem, device, fast=cfg.fall_acts)
        return PolicyTeacher(cfg.teacher, N, device, script=not cfg.pt_reflex, flip_light=cfg.flip_light)

    teacher = make_teacher()

    amp_dtype = (torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16) if cfg.use_bf16 else None
    if cfg.num_envs >= 256 and cfg.stagger:
        st = _stagger_envs(env, policy, device, amp_dtype, cohorts=24)
        print(f"[STAGGER] Desynchronized {N} envs across 24 night phases (mean t={(st['obs'][:, 0]*270.0).mean().item():.1f}s)", flush=True)
    else:
        st = _first_state(env, policy, device)
    st["t"] = torch.zeros(1, dtype=torch.long, device=device)
    if cfg.foxy_soft:
        st["odds"] = torch.ones(N, device=device)
    st["true"] = torch.zeros((N, 148), device=device)  # a PolicyTeacher speaks from a row's first whole night on
    if anchor is not None:
        st["h_ref"] = st["h"].clone() if anchor.hidden_dim == policy.hidden_dim else anchor.init_hidden(N, device)[0]
    rec = next(k for k in range(min(L, 32), 0, -1) if L % k == 0)  # decisions per recording
    update = PPOUpdate(policy, optimizer, buf, cfg, amp_dtype)
    avg = None
    if cfg.avg_decay > 0.0:
        avg = copy.deepcopy(policy)
        if own and start_avg is not None:
            load_weights(avg, start_avg)
    graph: Optional[StepGraph] = None
    graph_temp = None
    windows_teacher = teacher if isinstance(teacher, WindowTeacher) else None
    order = (torch.arange(N, device=device) * 0.61803398875 + 0.5) % 1.0  # rows are given back to the learner in this order
    bank = StateBank(env, st, owners=teacher.owners if windows_teacher is not None else ()) if cfg.night_bank > 0.0 else None
    assert bank is None or (cfg.ai_ladder and (teacher is None or windows_teacher is not None) and cfg.frame_skip == 1), "--night-bank: for --ai-ladder at 60 Hz"

    best_eval_clear = -1.0
    best_by_ai: Dict[int, float] = {}
    best_ckpt = ckpt_dir / "latest.pt"
    if own:  # don't let the first test after a restart overwrite a better checkpoint
        for f in [*ckpt_dir.glob("best_50x*.pt"), *ckpt_dir.glob("best_mix.pt")]:
            ev = torch.load(f, map_location="cpu", weights_only=False)["extra"]
            best_by_ai[int(f.stem[8:]) if f.stem != "best_mix" else curr.current.ai_level] = max(t["clear_rate"] for t in ev.values())
        if cfg.eval_ai_level in best_by_ai and (ckpt_dir / "best.pt").exists():
            best_eval_clear, best_ckpt = best_by_ai[cfg.eval_ai_level], ckpt_dir / "best.pt"
    t_start = time.perf_counter()
    total_env_steps = (start_update - 1) * T * N

    recent_surv = []
    recent_pwr = []
    recent_deaths: Counter = Counter()
    # the player learns from here on. (After a restart the critic's memory is empty in the middle of the nights, and it takes 32 updates until all have ended)
    joins = max(cfg.critic_until, start_update + 32 if own and cfg.critic_until > 0 else 0)
    foresight = Foresight() if cfg.critic_until > 0 else None

    for upd in range(start_update, cfg.total_updates + 1):
        u_t0 = time.perf_counter()
        frac = (upd - 1) / max(1, cfg.total_updates - 1)
        cur_lr = cfg.lr + (cfg.min_lr - cfg.lr) * frac
        if cfg.critic_until > 0:  # Adam's first steps are full size in every weight, whatever the gradient
            cur_lr *= min(1.0, max(1, upd - joins + 1) / 20.0)
        ent_coef = cfg.ent_coef_start + (cfg.ent_coef_end - cfg.ent_coef_start) * frac

        # Per-stage on-policy post-XOR softmax temperature (strictly 1.0 on S8_50x20, S9_50x20_PURE, and all high-AI!)
        cur_mon_temp = max(cfg.mon_temp, curr.current.mon_temp) if env.cfg.shaping_weight >= 0.20 else 1.0

        # ---- 1. Rollout Collection (100% async GPU — ZERO per-step CPU syncs!) ----
        policy.eval()
        if windows_teacher is not None:
            windows_teacher.guide.copy_(order < cfg.guide * max(0.0, 1.0 - max(0, upd - cfg.guide_full) / max(1, cfg.guide_updates - cfg.guide_full)))
        copying = cfg.pg_from > 0 and upd < cfg.pg_from - 50  # imitation only: he plays what he thinks likeliest, as he will be judged
        body = _rollout_steps(policy, env, buf, rec, cfg.reward_scale, amp_dtype, cur_mon_temp, teacher, greedy=copying, anchor=anchor)
        if (teacher is None or getattr(teacher, "sees_all", False)) and can_record(env) and (graph is None or graph_temp != (cur_mon_temp, copying)):
            owners, gens = step_owners(env)
            graph, graph_temp = StepGraph(body, st, owners + (teacher.owners if teacher is not None else []), gens), (cur_mon_temp, copying)
            st = graph.state
        st["t"].zero_()
        for w in range(windows):
            buf["h0_a"][w * N:(w + 1) * N].copy_(st["h"])  # the recurrent states each window starts with
            buf["h0_c"][w * N:(w + 1) * N].copy_(st["h_c"])
            for _ in range(L // rec):
                st = graph.run() if graph is not None else body(st)

        total_env_steps += T * N
        cur_bc = cfg.bc_coef * max(0.0, 1.0 - (upd - 1) / max(1, cfg.bc_decay_updates)) if teacher is not None else 0.0

        # Batch-record completed episodes ONCE per rollout (1 sync instead of T syncs!)
        promoted_this_iter = False
        promoted_clear = 0.0
        whole = buf["term"] if bank is None else bank.ended(buf["term"])  # nights played from their start
        if windows_teacher is not None:
            whole = whole & ~windows_teacher.guide.unsqueeze(0)
        target_terms = whole & curr.is_target_env.unsqueeze(0)
        if target_terms.any():
            wins_flat = buf["won"][target_terms] if not cfg.foxy_soft else (buf["won"] * buf["odds"])[target_terms]
            promoted_this_iter, promoted_clear = curr.record_target_wins(wins_flat)
            recent_surv.extend(buf["surv"][target_terms].cpu().tolist())
            win_mask = target_terms & buf["won"]
            if win_mask.any():
                recent_pwr.extend(buf["pwr"][win_mask].cpu().tolist())
            for dc in buf["death"][target_terms].cpu().tolist():
                recent_deaths[CHAR_NAMES[dc] if dc >= 0 else "CLEARED"] += 1
            if len(recent_surv) > 512:
                recent_surv = recent_surv[-512:]
            if len(recent_pwr) > 256:
                recent_pwr = recent_pwr[-256:]

        if cfg.time_phases:
            torch.cuda.synchronize()
        t_roll = time.perf_counter() - u_t0

        # ---- 2. GAE Advantage & Return Computation ----
        with torch.no_grad():
            with torch.amp.autocast("cuda", dtype=amp_dtype or torch.bfloat16, enabled=amp_dtype is not None):
                next_val = policy.act_and_value(
                    st["obs"], st["priv"], st["mask"], st["prev"], st["h"], st["h_c"], prev_done=st["done"]
                )[2].float()
            stay = None
            if cfg.foxy_soft:
                stay = torch.where(buf["death"] == FOXY_RISK, FOXY_STAY, 1.0)
                buf["rew"].sub_((1.0 - stay) * DEATH_COST * cfg.reward_scale)
            foreseen = foresight.add(buf, stay, cfg.gamma, curr.levels()) if foresight is not None else None
            # (alone, the critic hears of an end from the whole rollout before it, not only from its last second)
            buf["adv"].copy_(gae(buf["rew"], buf["val"], buf["term"], next_val, cfg.gamma, cfg.gae_lambda if upd >= joins else 1.0, stay))
            torch.add(buf["adv"], buf["val"], out=buf["ret"])
            std = buf["adv"].std()
            update.adv_std.copy_(torch.where(update.adv_std > 0.0, 0.95 * update.adv_std + 0.05 * std, std))
            update.anchor.fill_(cfg.anchor * max(0.1, 1.0 - max(0, upd - joins) / max(1, cfg.anchor_updates)))

            if "care" in buf:
                buf["care"].copy_(care(buf["term"], buf["won"], cfg.bc_care))

        # ---- 3. Sequence-Based Recurrent PPO Update ----
        policy.train()
        cur_pg = min(1.0, max(0.0, (upd - cfg.pg_from) / 100.0)) if cfg.pg_from > 0 else 1.0
        steps = lambda player: update.set(cur_lr, ent_coef, cur_mon_temp, cur_bc, cur_pg, critic=not copying, actor=player, critic_lr=cfg.critic_lr)  # noqa: E731
        steps(upd >= joins)  # (copying, nobody needs the critic yet: the time goes into twice as many steps)
        stats, far = [], 0
        for idx in (i for _ in range(cfg.ppo_epochs * (2 if copying else 1)) for i in torch.randperm(windows * N, device=device).split(mb_envs)):
            stats.append(dict(zip(STATS, update(idx))))
            if update.actor and stats[-1]["kl"] > cfg.target_kl * 1.5 and cur_pg > 0.0:
                if cfg.critic_lr <= 0.0:
                    break
                far = len(stats)  # far enough for the player, but the critic goes on
                steps(False)

        if avg is not None:
            with torch.no_grad():
                torch._foreach_lerp_(list(avg.parameters()), list(policy.parameters()), 1.0 - cfg.avg_decay)

        if cfg.time_phases:
            torch.cuda.synchronize()
        u_dt = time.perf_counter() - u_t0
        sps = (T * N) / max(u_dt, 1e-6)
        if cfg.time_phases and (upd % 10 == 0 or upd <= 3):
            print(f"[TIME] upd={upd} rollout={t_roll:.2f}s update={u_dt - t_roll:.2f}s gpu_mem={torch.cuda.max_memory_reserved() / 2**30:.1f}GB", flush=True)

        # ---- 4. Periodic Logging & Checkpointing ----
        if foreseen is not None:
            print(f"[CRITIC] upd={upd} foresaw {foreseen} of how the nights went on", flush=True)
        if upd % 10 == 0 or upd == 1 or 0 <= upd - joins < 40 and cfg.critic_until > 0:
            _, roll_clr = curr.record_target_wins(torch.empty(0, dtype=torch.bool, device=device))
            m_surv = (sum(recent_surv) / len(recent_surv)) if recent_surv else 0.0
            m_pwr = (sum(recent_pwr) / len(recent_pwr)) if recent_pwr else 0.0
            top3 = recent_deaths.most_common(4)
            mean = {k: sum(x[k] for x in stats) / len(stats) for k in STATS}
            slip = slips(buf) if anchor is not None else {}
            if slip:
                print(f"[PLAYER] adv_std={float(update.adv_std):.4f} away={mean['away']:.5f} steps={far or len(stats)} slips a minute {slip}", flush=True)
            print(
                f"upd={upd:4d}/{cfg.total_updates} steps={total_env_steps/1e6:6.2f}M sps={sps/1e3:6.1f}k "
                f"stg={curr.stage_idx}:{curr.current.name:<14s} clr={roll_clr:5.1%} surv={m_surv:5.1f}s "
                f"pwr={m_pwr:4.1f}% vf={mean['vf']:.3f} ent={mean['ent']:.2f} kl={mean['kl']:.4f} bc={mean['bc']:.4f} notes={mean['notes']:.3f} | {top3}",
                flush=True,
            )
            with metrics_path.open("a", encoding="utf-8") as mf:
                mf.write(
                    json.dumps(
                        {
                            "update": upd,
                            "steps": total_env_steps,
                            "sps": round(sps, 1),
                            "stage_idx": curr.stage_idx,
                            "stage": curr.current.name,
                            "roll_clear": round(roll_clr, 4),
                            "mean_surv_sec": round(m_surv, 2),
                            "mean_win_pwr": round(m_pwr, 2),
                            "pg_loss": round(mean["pg"], 5),
                            "vf_loss": round(mean["vf"], 5),
                            "entropy": round(mean["ent"], 4),
                            "kl": round(mean["kl"], 5),
                            "bc_coef": round(cur_bc, 4),
                            "bc_nll": round(mean["bc"], 4),
                            "notes": round(mean["notes"], 4), "away": round(mean["away"], 6), "slips": slip, "grad_steps": far or len(stats),
                            "teach_frac": round(float((buf["teach"][..., 0] >= 0).float().mean()), 6) if teacher is not None else 0.0,
                            "teach_jobs": int(getattr(teacher, "started_count", 0)) if teacher is not None else 0,
                            "top_deaths": top3,
                            "elapsed_s": round(time.perf_counter() - t_start, 1),
                        }
                    )
                    + "\n"
                )
            recent_deaths.clear()

        if upd % 25 == 0:
            save_checkpoint(ckpt_dir / "latest.pt", policy, optimizer, upd, curr.stage_idx, cfg, avg=avg)

        # Apply curriculum stage transition cleanly BETWEEN rollouts (zero stale buffer frames!)
        if promoted_this_iter:
            prev_name = CURRICULUM_STAGES[curr.stage_idx - 1].name
            print(
                f"\n>>> [PROMOTED!] {prev_name} (clear={promoted_clear:.1%}) -> {curr.current.name} at upd={upd}! <<<\n",
                flush=True,
            )
            save_checkpoint(ckpt_dir / f"stage_{prev_name}.pt", policy, optimizer, upd, curr.stage_idx - 1, cfg)
            ai_roster, en_xor, force_xor = curr.build_roster()
            new_w = cfg.shaping_override if cfg.shaping_override >= 0.0 else curr.current.shaping_weight
            sim_cfg = dataclasses.replace(sim_cfg, shaping_weight=new_w)
            graph = None  # recorded for the old env
            del env
            env = CohortEnv(sim_cfg, _with_input_mix(curr.cohort_overrides(), cfg.input_mix), ai_roster)
            teacher = make_teacher()
            if cfg.num_envs >= 256:
                st = _stagger_envs(env, policy, device, amp_dtype, cohorts=24)
            else:
                st = _first_state(env, policy, device)
            st["t"] = torch.zeros(1, dtype=torch.long, device=device)
            if cfg.foxy_soft:
                st["odds"] = torch.ones(N, device=device)
            st["true"] = torch.zeros((N, 148), device=device)
            recent_surv.clear()
            recent_pwr.clear()
            recent_deaths.clear()

        if getattr(curr, "moved", False):  # the level changes in the middle of the night, by one
            curr.moved = False
            print(f">>> [LADDER] AI {curr.stage_idx} at upd={upd} ({(time.perf_counter() - t_start) / 60:.0f} min)", flush=True)
            ai_roster = curr.build_roster()[0]
            env.set_ai_levels(ai_roster)
            if graph is not None:
                graph.load(**st)
                st = graph.state

        if bank is not None:
            lv = curr.levels()
            bank.put(st, lv)
            bank.take(st, lv, cfg.night_bank, T)

        # Periodically rotate backwards-compatible random easier subsets in the non-target replay envs!
        if (not promoted_this_iter) and curr.current.backwards_compat_mix and (upd % 50 == 0):
            replay_mask = curr.is_replay_env.clone()  # only the random-subset block: target, peek, mix and drill rows keep their nights
            if replay_mask.any():
                new_roster, _, _ = curr.build_roster()
                env.set_ai_levels(new_roster, env_mask=replay_mask)
                st = _reset_rows(env, st, replay_mask)
                if teacher is not None:
                    teacher.reset(replay_mask)
                if graph is not None:
                    graph.load(**st)
                    st = graph.state

        # ---- 5. Held-out Evaluation on Current Pure Stage AI Level (both stochastic & deterministic!) ----
        if upd % cfg.eval_every == 0 or upd == cfg.total_updates:
            if curr.stage_idx >= 17 or curr.stage_idx >= cfg.max_stage - 1:
                eval_ai = curr.current.ai_level if curr.stage_idx >= 17 else cfg.eval_ai_level
                with torch.random.fork_rng(devices=[device]):  # held-out eval must not shift the training RNG
                    test = lambda pol, det: evaluate_policy(  # noqa: E731
                        pol,
                        ai_level=eval_ai,
                        num_nights=cfg.eval_nights,
                        frame_skip=cfg.frame_skip,
                        enable_xor=True,
                        high_ai_mode=cfg.high_ai_mode,
                        deterministic=det,
                        mouse_travel_frames=cfg.mouse_travel_frames,
                        action_delay_frames=cfg.action_delay_frames,
                        action_delay_max=cfg.action_delay_max,
                        early_clicks=cfg.early_clicks,
                        mask_blind=cfg.mask_blind,
                        cam_static=cfg.cam_static,
                        flip_light=cfg.flip_light, fall_acts=cfg.fall_acts,
                        mask_pointer=cfg.mask_pointer,
                        pt_reflex=cfg.pt_reflex,
                        late_pause=cfg.late_pause, foxy_look=cfg.foxy_look, fetch_coin=cfg.fetch_coin, foxy_glimpse=cfg.foxy_glimpse, foxy_flips=cfg.foxy_flips, hear_model=cfg.hear_model, see_model=cfg.see_model,
                        foxy_soft=cfg.foxy_soft,
                        levels=getattr(curr, "test_levels", None),
                        seed=77777,
                    )
                    likeliest = cfg.teacher == "windows"  # 16,200 decisions a night: a policy that has only been shown what to do errs too often when it is sampled
                    ev = test(policy, likeliest)
                    second = "DET" if avg is None else "AVG"  # the policy's likeliest actions, or the averaged weights' ones
                    ev2 = test(policy, True) if avg is None else test(avg, likeliest)
                print(
                    f"\n=== [EVAL {curr.current.name if ev.by_level else f'50/{eval_ai}'} x{cfg.eval_nights} @ upd={upd}] "
                    f"STOCH={ev.clear_rate:.1%} (pwr={ev.mean_win_power_pct:.1f}%) | "
                    f"{second}={ev2.clear_rate:.1%} (pwr={ev2.mean_win_power_pct:.1f}%, surv={ev2.mean_survival_sec:.1f}s) "
                    f"| {second.lower()}_deaths={ev2.top_deaths[:6]} ==="
                    + (f"\n    by level: STOCH {ev.by_level}\n    by level: {second} {ev2.by_level}\n" if ev.by_level else "\n"),
                    flush=True,
                )
                score = max(ev.clear_rate, ev2.clear_rate)
                winner = avg if avg is not None and ev2.clear_rate > ev.clear_rate else policy
                tests = {"eval_stoch": asdict(ev), f"eval_{second.lower()}": asdict(ev2)}
                if score > best_by_ai.get(eval_ai, -1.0):
                    best_by_ai[eval_ai] = score
                    ai_ckpt = ckpt_dir / (f"best_50x{eval_ai}.pt" if not ev.by_level else "best_mix.pt")
                    save_checkpoint(
                        ai_ckpt,
                        winner,
                        optimizer,
                        upd,
                        curr.stage_idx,
                        cfg,
                        extra=tests,
                    )
                if eval_ai == cfg.eval_ai_level and score > best_eval_clear:
                    best_eval_clear = score
                    best_ckpt = ckpt_dir / "best.pt"
                    save_checkpoint(
                        best_ckpt,
                        winner,
                        optimizer,
                        upd,
                        curr.stage_idx,
                        cfg,
                        extra=tests,
                    )
                if (
                    curr.stage_idx >= cfg.max_stage
                    and eval_ai == cfg.eval_ai_level
                    and ev2.clear_rate >= cfg.stop_at_eval_clear
                    and ev.clear_rate >= cfg.stop_at_eval_clear - 0.02
                ):
                    print(
                        f"[EARLY STOP] Reached {second}={ev2.clear_rate:.1%} / STOCH={ev.clear_rate:.1%} "
                        f">= {cfg.stop_at_eval_clear:.1%} on 50/{eval_ai}!",
                        flush=True,
                    )
                    break

    save_checkpoint(ckpt_dir / "final.pt", policy, optimizer, upd, curr.stage_idx, cfg, avg=avg, play_avg=True)
    return best_ckpt if best_ckpt.exists() else (ckpt_dir / "final.pt")


def parse_args() -> PPOConfig:
    p = argparse.ArgumentParser(description="Train Asymmetric Recurrent PPO agent on UCN")
    p.add_argument("--run-name", type=str, default="ucn_50_20")
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--num-envs", type=int, default=1024)
    p.add_argument("--rollout-steps", type=int, default=128)
    p.add_argument("--ai-ladder", type=str, default="", help="lowest:start:highest:bar, e.g. 20:25:70:0.25 (instead of the stages); or shares of level ranges, e.g. 1-20=0.3,21-49=0.35,50-77=0.35 (AiMix)")
    p.add_argument("--bptt", type=int, default=0, help="steps the gradient reaches back; 0 = the whole rollout")
    p.add_argument("--guide", type=str, default="", help="share:full:end, with --teacher windows: rows that do as the teacher says")
    p.add_argument("--pg-from", type=int, default=0, help="imitation only up to this update")
    p.add_argument("--night-bank", type=float, default=0.0, help="share of the nights just begun that are given up for one from the middle")
    p.add_argument("--frame-skip", type=int, default=3)
    p.add_argument("--start-stage", type=int, default=0)
    p.add_argument("--max-stage", type=int, default=17)
    p.add_argument("--total-updates", type=int, default=1500)
    p.add_argument("--eval-every", type=int, default=100)
    p.add_argument("--eval-nights", type=int, default=500)
    p.add_argument("--eval-ai-level", type=int, default=20)
    p.add_argument("--hidden-dim", type=int, default=256)
    p.add_argument("--by-level", action="store_true", help="gains and shifts of its own for every AI level, and one more layer")
    p.add_argument("--notes", type=float, default=0.0, help="weight of saying what the script keeps in mind (with --teacher windows)")
    p.add_argument("--critic-until", type=int, default=0, help="only the critic learns up to this update")
    p.add_argument("--bc-care", type=float, default=0.0, help="imitation counts up to so many times more in the two seconds before the player died")
    p.add_argument("--bc-heads", type=str, default="", help="with --teacher windows: weight of the imitation on each head (left, right, front, side, fan, tool, mask, light, office, monitor), e.g. 2,1,2,2,0.3,0.3,1,1,1,2")
    p.add_argument("--critic-lr", type=float, default=0.0, help="the critic's own learning rate")
    p.add_argument("--anchor", type=str, default="", help="weight:updates:checkpoint: hold the player by the KL from this one, fading to a tenth over so many updates behind --critic-until")
    p.add_argument("--sharpen", type=float, default=1.0, help="on resume from another run: multiply the player's logits")
    p.add_argument("--lr", type=float, default=6e-4)
    p.add_argument("--ppo-epochs", type=int, default=4)
    p.add_argument("--reset-optimizer", action="store_true", help="fresh Adam on resume even when the layout matches")
    p.add_argument("--min-lr", type=float, default=1e-4)
    p.add_argument("--gamma", type=float, default=0.9985)
    p.add_argument("--gae-lambda", type=float, default=0.95)
    p.add_argument("--ent-start", type=float, default=0.004)
    p.add_argument("--ent-end", type=float, default=0.0004)
    p.add_argument("--mon-ent-mult", type=float, default=1.0)
    p.add_argument("--mon-temp", type=float, default=1.0)
    p.add_argument("--soften-mon-head", type=float, default=1.0)
    p.add_argument("--num-minibatches", type=int, default=8)
    p.add_argument("--shaping-override", type=float, default=-1.0)
    p.add_argument("--obs-noise", type=float, default=0.0)
    p.add_argument("--obs-dropout", type=float, default=0.0)
    p.add_argument("--action-delay", type=int, default=0)
    p.add_argument("--action-delay-max", type=int, default=-1)
    p.add_argument("--out-dir", type=str, default=str(ROOT))
    p.add_argument("--foxy-s4-penalty", type=float, default=20.0)
    p.add_argument("--bc-coef", type=float, default=0.0)
    p.add_argument("--clip-coef", type=float, default=PPOConfig.clip_coef)
    p.add_argument("--target-kl", type=float, default=PPOConfig.target_kl)
    p.add_argument("--teacher", default="cam5", help="cam5, monitor, windows (agents/windows.py), none, or the checkpoint of a policy that sees and hears everything (all heads)")
    p.add_argument("--bc-norm", choices=["label", "all", "heads"], default="label")
    p.add_argument("--bc-decay-updates", type=int, default=1000)
    p.add_argument("--mon-down-ent-mult", type=float, default=1.0)
    p.add_argument("--time-phases", action="store_true")
    p.add_argument("--no-stagger", action="store_true")
    p.add_argument("--late-mix", default="")
    p.add_argument("--input-mix", default="", help="per-block input timing, e.g. 2:1-2:0.3,3:1-2:0.3,4:1-2:0.3,5:3-3:0.1")
    p.add_argument("--public-memory", action="store_true")
    p.add_argument("--action-hold", action="store_true")
    p.add_argument("--early-clicks", type=int, nargs="?", const=1, default=0)
    p.add_argument("--mask-blind", type=int, nargs="?", const=1, default=0,
                   help="hide what Freddy's mask covers, as in the game; 2: the figurine and Foxy's parts stay as last seen")
    p.add_argument("--pt-reflex", action="store_true", help="watch Plushtrap by a fixed routine through the action mask")
    p.add_argument("--late-pause", action="store_true", help="... and sit him out when XOR comes at 61 s or later (needs --early-clicks 3, memory v6)")
    p.add_argument("--foxy-glimpse", action="store_true", help="... raises under Foxy's figurine go by CAM 05")
    p.add_argument("--foxy-flips", action="store_true", help="... and zero-loop raises bring Bonnie's figurine back")
    p.add_argument("--fetch-coin", type=int, default=0, choices=(0, 1, 2), help="... and fetch a Death Coin after a poor opening; 2: also raise for missing coins")
    p.add_argument("--foxy-look", action="store_true", help="... and look at Foxy once before 65 s (needs --early-clicks 3, memory v6)")
    p.add_argument("--power-potential", type=float, default=0.0, help="reward per percent of power short of a finish with 6 %% left")
    p.add_argument("--avg-decay", type=float, default=0.0, help="test the running average of the weights too (0.98 = about 50 updates)")
    p.add_argument("--hear-model", action="store_true", help="the actor gets sounds the way the ears deliver them (sim/hearing.py)")
    p.add_argument("--see-model", action="store_true", help="... and sights the way the eyes report them (sim/seeing.py)")
    p.add_argument("--plush-share", type=float, default=0.0, help="share of the training nights that start with the first one or two threats' plushies bought")
    p.add_argument("--lure-share", type=float, default=0.0, help="share of the training nights that start with the duct lure placed")
    p.add_argument("--view-mix", type=str, default="", help="shares of rows with none, static, static + pointer of the real view")
    p.add_argument("--mask-pointer", type=int, nargs="?", const=1, default=0,
                   help="mask and office pan need the pointer, which takes time; 2: it rests just above the mask bar")
    p.add_argument("--flip-light", action="store_true", help="the flashlight works while the screen goes down")
    p.add_argument("--fall-acts", action="store_true", help="Helpy can be clicked and S given in advance while the screen goes down")
    p.add_argument("--stir", type=float, default=0.0, help="chance per frame of a disturbance the player didn't cause (SimConfig.stir)")
    p.add_argument("--cam-static", action="store_true", help="camera views read only once their static has cleared")
    p.add_argument("--mem-version", type=int, default=0, help="public-memory revision (0 = current)")
    p.add_argument("--foxy-cost", type=float, default=0.0)
    p.add_argument("--foxy-soft", action="store_true", help="Foxy's 1 in 10 from stage 9 on makes the rest of the night count 0.9 instead of ending it")
    p.add_argument("--late-from", type=int, default=16)
    p.add_argument("--late-replay", type=float, default=0.05)
    p.add_argument("--stage-bars", default="")
    p.add_argument("--mouse-travel-frames", type=int, default=0)
    p.add_argument("--resume", type=str, default="")
    p.add_argument("--stop-at-eval-clear", type=float, default=0.93)
    a = p.parse_args()
    return PPOConfig(
        run_name=a.run_name,
        seed=a.seed,
        num_envs=a.num_envs,
        rollout_steps=a.rollout_steps,
        ai_ladder=a.ai_ladder,
        night_bank=a.night_bank,
        pg_from=a.pg_from,
        bptt=a.bptt,
        frame_skip=a.frame_skip,
        start_stage=a.start_stage,
        max_stage=a.max_stage,
        total_updates=a.total_updates,
        eval_every=a.eval_every,
        eval_nights=a.eval_nights,
        eval_ai_level=a.eval_ai_level,
        hidden_dim=a.hidden_dim,
        by_level=a.by_level, notes_coef=a.notes, bc_care=a.bc_care, bc_heads=a.bc_heads, critic_until=a.critic_until, critic_lr=a.critic_lr, sharpen=a.sharpen,
        **(dict(zip(("anchor", "anchor_updates", "anchor_from"), (float(a.anchor.split(":")[0]), int(a.anchor.split(":")[1]), a.anchor.split(":", 2)[2]))) if a.anchor else {}),
        lr=a.lr,
        min_lr=a.min_lr,
        gamma=a.gamma,
        gae_lambda=a.gae_lambda,
        ent_coef_start=a.ent_start,
        ent_coef_end=a.ent_end,
        mon_ent_mult=a.mon_ent_mult,
        ppo_epochs=a.ppo_epochs,
        reset_optimizer=a.reset_optimizer,
        mon_temp=a.mon_temp,
        soften_mon_head=a.soften_mon_head,
        num_minibatches=a.num_minibatches,
        shaping_override=a.shaping_override,
        obs_noise_std=a.obs_noise,
        obs_dropout_prob=a.obs_dropout,
        action_delay_frames=a.action_delay,
        action_delay_max=a.action_delay_max,
        out_dir=a.out_dir,
        foxy_s4_penalty=a.foxy_s4_penalty,
        bc_coef=a.bc_coef,
        clip_coef=a.clip_coef, target_kl=a.target_kl,
        teacher=a.teacher,
        bc_decay_updates=a.bc_decay_updates,
        **(dict(zip(("guide", "guide_full", "guide_updates"), (float(a.guide.split(":")[0]), *map(int, a.guide.split(":")[1:])))) if a.guide else {}),
        bc_norm=a.bc_norm,
        mon_down_ent_mult=a.mon_down_ent_mult,
        time_phases=a.time_phases,
        stagger=not a.no_stagger,
        late_mix=a.late_mix,
        input_mix=a.input_mix,
        public_memory=a.public_memory,
        action_hold=a.action_hold,
        early_clicks=a.early_clicks,
        mask_blind=a.mask_blind,
        cam_static=a.cam_static,
        flip_light=a.flip_light, stir=a.stir, fall_acts=a.fall_acts,
        mask_pointer=a.mask_pointer,
        pt_reflex=a.pt_reflex,
        late_pause=a.late_pause,
        foxy_look=a.foxy_look,
        fetch_coin=a.fetch_coin,
        foxy_glimpse=a.foxy_glimpse,
        foxy_flips=a.foxy_flips,
        hear_model=a.hear_model,
        see_model=a.see_model,
        power_potential=a.power_potential,
        lure_share=a.lure_share,
        plush_share=a.plush_share,
        avg_decay=a.avg_decay,
        view_mix=a.view_mix,
        mem_version=(a.mem_version or MEM_VERSION) if a.public_memory else 0,
        foxy_cost=a.foxy_cost, foxy_soft=a.foxy_soft,
        late_from=a.late_from,
        late_replay=a.late_replay,
        stage_bars=a.stage_bars,
        mouse_travel_frames=a.mouse_travel_frames,
        resume=a.resume,
        stop_at_eval_clear=a.stop_at_eval_clear,
    )


if __name__ == "__main__":
    train(parse_args())
