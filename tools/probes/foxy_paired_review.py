"""Local-only replay of the matched CAM 05 experiment in docs/FOXY_REVIEW.md.

python -m tools.probes.foxy_paired_review CHECKPOINT [--panel screen|replicate]
The intervention is a timed request sequence, not a live controller or a policy score.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch

from ucnrl.agents.policy import check_mem_version, encode_actions_onehot, policy_from_state_dict
from ucnrl.sim import constants as K
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv


PANELS = {
    "screen": (384025, 113998, ("agent", "early", "early_control", "late", "natural")),
    "replicate": (354039, 155944, ("agent", "natural", "natural_control", "natural_early", "any")),
}
MON = sum(K.ACTION_HEAD_DIMS[:-1])


def paired(won: torch.Tensor, reference: torch.Tensor) -> dict:
    delta = won.float() - reference.float()
    return {
        "lost": int((delta < 0).sum()),
        "gained": int((delta > 0).sum()),
        "delta_pp": round(float(delta.mean()) * 100, 3),
        "approx_95_half_width_pp": round(float(delta.std()) * 196 / delta.numel() ** 0.5, 3),
    }


def paired_actions(logits: torch.Tensor, head_dims: tuple[int, ...], hold_rng: torch.Generator | None,
                   *, per_head: bool = False) -> torch.Tensor:
    """Share Gumbel draws across arms, keeping the original ten heads' stream even on hold checkpoints."""
    _, nights, width = logits.shape
    if per_head:  # timing panel matches the checker’s head-by-head draw order for the ten simulator heads
        u = torch.cat([torch.rand((nights, k), device=logits.device) for k in K.ACTION_HEAD_DIMS], dim=-1)
    else:
        u = torch.rand((nights, K.TOTAL_ACTION_LOGITS), device=logits.device)
    if hold_rng is not None:
        extra = torch.rand((nights, width - K.TOTAL_ACTION_LOGITS), device=logits.device, generator=hold_rng)
        u = torch.cat((u, extra), dim=-1)
    scores = logits - torch.log(-torch.log(u.clamp_(1e-7, 1 - 1e-7)))
    return torch.stack([s.argmax(-1) for s in scores.split(head_dims, -1)], -1)


@torch.inference_mode()
def run(checkpoint: Path, panel: str, nights: int) -> None:
    raw = checkpoint.read_bytes()
    ck = torch.load(io.BytesIO(raw), map_location="cpu", weights_only=True)
    check_mem_version(ck)
    policy = policy_from_state_dict(ck["policy"], "cuda").eval()
    mem_version = policy.mem_version
    env_seed, action_seed, arms = PANELS[panel]
    print(json.dumps({"panel": panel, "nights_per_arm": nights, "update": ck.get("update"),
                      "mem_version": mem_version, "action_hold": policy.action_hold,
                      "sha256": hashlib.sha256(raw).hexdigest(), "seeds": [env_seed, action_seed]}))
    torch.manual_seed(action_seed)
    hold_rng = torch.Generator(device="cuda").manual_seed(action_seed + 7919) if policy.action_hold else None
    labels = [(level, arm) for level in (20, 15) for arm in arms]
    envs = [FastCUDAUCNEnv(
        SimConfig(num_envs=nights, frame_skip=1, device="cuda", enable_xor=True, force_xor=level == 15,
                  auto_reset=False, mouse_travel_frames=2, action_delay_frames=1, shaping_weight=0, seed=env_seed,
                  public_memory=mem_version > 0, mem_version=mem_version, action_hold=policy.action_hold),
        torch.full((nights, K.NUM_MAIN_CHARS), level, dtype=torch.int32, device="cuda"),
    ) for level, _ in labels]
    size = (len(envs), nights)
    batch = len(envs) * nights
    hidden, _ = policy.init_hidden(batch, torch.device("cuda"))
    prev = torch.zeros((batch, policy.n_logits), device="cuda")
    started = torch.zeros(size, device="cuda", dtype=torch.bool)
    banish_seen = torch.zeros_like(started)
    visited = torch.zeros_like(started)
    age = torch.zeros(size, device="cuda", dtype=torch.long)
    raises = torch.zeros_like(age)
    exposed = torch.zeros_like(age)
    alive = ~started
    arm_id = torch.arange(len(envs), device="cuda")[:, None] % len(arms)
    states = [env.get_observations() for env in envs]
    for t in range(K.NIGHT_FRAMES):
        obs = torch.stack([s[0] for s in states])
        mask = torch.stack([s[2] for s in states])
        logits, hidden = policy.actor.step(torch.cat([obs.flatten(0, 1), prev], dim=-1), hidden)
        logits = logits.view(*size, -1).masked_fill(~mask, -1e9)
        actions = paired_actions(logits, policy.head_dims, hold_rng)
        up = obs[..., 43] > 0.5
        banish_seen |= obs[..., 120] > 0.5
        if 2280 <= t < 3650:
            mon = actions[..., 9]
            natural = mon == K.MACT_TOGGLE_MON
            primary = ((arm_id == 1) | (arm_id == 2))
            if panel == "screen":
                window = ((primary & (t <= 2640)) | ((arm_id == 3) & (2760 <= t <= 3480))
                          | ((arm_id == 4) & natural & (t <= 3480)))
            else:
                window = ((primary & natural & (t <= 3480)) | ((arm_id == 3) & natural & (t <= 2640))
                          | ((arm_id == 4) & (t <= 3480)))
            down = obs[..., 41] > 0.5
            clear = obs[..., [61, 63, 65, 66, 87, 96, 34]].sum(-1) == 0
            start = (alive & ~started & window & clear & banish_seen & down & mask[..., MON + K.MACT_TOGGLE_MON]
                     & (obs[..., 59] > 0.5) & (obs[..., 16] > 0.5) & (actions[..., 6] == 0)
                     & (obs[..., 45] > 0.5) & (obs[..., 50] < 0.5) & (obs[..., 52] < 0.5))
            if policy.action_hold:
                # Never start through a newly sampled hold, or override one that begins during a detour.
                start &= actions[..., K.NUM_ACTION_HEADS] == 0
                age = torch.where((actions[..., K.NUM_ACTION_HEADS] > 0) | (obs[..., -2] > 0), 0, age)
            started |= start
            age = torch.where(start, 1, torch.where((age > 0) & (age < 25), age + 1, 0))
            actions[..., 6] = torch.where((age > 0) & down, 0, actions[..., 6])
            mon[:] = torch.where(age > 0, K.MACT_NOOP, mon)
            mon[:] = torch.where((age == 1) | (age == 20), K.MACT_TOGGLE_MON, mon)
            target = torch.where(arm_id == 2, K.MACT_CAM_3, K.MACT_CAM_5)
            mon[:] = torch.where(age == 16, target, mon)
            mon[:] = torch.where(age == 18, K.MACT_CAM_2, mon)
        prev = encode_actions_onehot(actions.reshape(batch, policy.num_heads))
        states = [env.step(a) for env, a in zip(envs, actions.unbind())]
        now = torch.stack([s[0] for s in states])
        now_up = now[..., 43] > 0.5
        raises += alive & ~up & now_up
        # Hidden state is read only for post-step diagnostics, never to trigger an intervention.
        stage9 = torch.stack([s[1][:, 282] for s in states]) >= 0.89
        exposed += alive & now_up & stage9
        visited |= alive & (age > 0) & now_up & (now[..., 45] > 0.5) & (now[..., 52] > 0.5)
        alive = ~torch.stack([s[4] for s in states])

    for j, (level, arm) in enumerate(labels):
        info = states[j][5]
        won, deaths = info["won"], info["death_cause"]
        base = j - j % len(arms)
        row = {"stage": "50/20" if level == 20 else "S7d", "arm": arm, "wins": int(won.sum()),
               "triggered": int(started[j].sum()), "visited_05_in_job": int(visited[j].sum()),
               "foxy_deaths": int((deaths == K.CHAR_FOXY).sum()),
               "plushtrap_deaths": int((deaths == K.CHAR_PLUSHTRAP).sum()),
               "raises_mean": float(raises[j].float().mean()), "g9_up_frames_mean": float(exposed[j].float().mean()),
               "vs_agent": paired(won, states[base][5]["won"])}
        if j == base + 1:
            assert torch.equal(started[j], started[j + 1])
            row["vs_control"] = paired(won, states[j + 1][5]["won"])
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("checkpoint", type=Path)
    ap.add_argument("--panel", choices=PANELS, default="replicate")
    ap.add_argument("--nights", type=int, default=2048)
    args = ap.parse_args()
    if args.nights < 2:
        ap.error("--nights must be at least 2")
    run(args.checkpoint, args.panel, args.nights)
