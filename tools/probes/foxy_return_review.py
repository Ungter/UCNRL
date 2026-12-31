"""Local paired monitor diagnostic. No remote access or checkpoint writes.

python -m tools.probes.foxy_return_review CHECKPOINT [--panel return|watch|timing] [--nights 1024]
    [--mouse 2] [--delay 1] [--delay-max D] [--early-clicks]
Use timing for an unassisted S7d / 50/20 panel split by actual Plushtrap spawn time.
Input timing defaults (mouse 2, delay 1, no early clicks) reproduce the logged panels; the mouse model is
constants.MOUSE_MODEL (2 = glide, then click) and is printed in the header line.

All arms use matched action noise and initial simulator streams, not identical
future events. Only the baseline is an unassisted policy score. Counts use the
post-transition camera on terminal rows, not the camera before the action.
"""

import argparse
import hashlib
import io
import json
from pathlib import Path

import torch

from tools.probes.foxy_paired_review import paired, paired_actions
from ucnrl.agents.policy import check_mem_version, encode_actions_onehot, policy_from_state_dict
from ucnrl.sim import constants as K
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv


RETURN_ARMS = ((15, 'agent'), (15, 'leave6'), (15, 'late_park'), (15, 'first_return'),
               (15, 'no5'), (15, 'no_shop'), (20, 'agent'), (20, 'leave6'), (20, 'late_park'))
WATCH_ARMS = ((15, 'agent'), (15, 'hold'), (15, 'hold_phantoms'), (15, 'no_close'), (15, 'no5_during'),
              (15, 'hold_return'), (15, 'full'), (20, 'agent'), (20, 'hold'), (20, 'full'))
PANELS = {'return': RETURN_ARMS, 'watch': WATCH_ARMS, 'timing': ((15, 'agent'), (20, 'agent'))}
SEEDS = {'return': (464739, 582531), 'watch': (601337, 721837), 'timing': (92425, 48921)}
MON = sum(K.ACTION_HEAD_DIMS[:-1])


def timing_summary(spawn, ticks, sight, banished, parked, won, death, raised_on_02,
                   banished_before65, trio_while_active):
    """Privileged post-hoc split, never used to choose an action. The simulator currently spawns at XOR+14s."""
    tail = (spawn > 50 * K.FPS)
    pt_death = death == K.CHAR_PLUSHTRAP
    groups = {
        'not_observed_active': spawn < 0,
        'up_to_50s': (spawn >= 0) & ~tail,
        '50_to_60s': tail & (spawn <= 60 * K.FPS),
        'after_60s': spawn > 60 * K.FPS,
    }
    fields = {'active_cam6': ticks > 0, 'saw119': sight, 'banished': banished, 'parked': parked,
              'banished_alive_before65': banished_before65, 'trio_while_active': trio_while_active,
              'wins': won, 'pt_deaths': pt_death, 'pt_no_watch': pt_death & (ticks == 0),
              'pt_no_watch_raised02': pt_death & (ticks == 0) & raised_on_02}
    return {name: {'n': int(rows.sum()), **{key: int((rows & flag).sum()) for key, flag in fields.items()}}
            for name, rows in groups.items()}


@torch.inference_mode()
def run(path: Path, nights: int, panel: str, env_seed: int, action_seed: int, mouse: int = 2, delay: int = 1,
        delay_max: int = -1, early_clicks: bool = False) -> None:
    arms = PANELS[panel]
    raw = path.read_bytes()
    ck = torch.load(io.BytesIO(raw), map_location='cpu', weights_only=True)
    check_mem_version(ck)
    policy = policy_from_state_dict(ck['policy'], 'cuda').eval()
    mem_version = policy.mem_version
    print(json.dumps(dict(update=ck.get('update'), sha=hashlib.sha256(raw).hexdigest(),
                          panel=panel, nights=nights, env_seed=env_seed, action_seed=action_seed,
                          mem_version=mem_version, action_hold=policy.action_hold, mouse_model=K.MOUSE_MODEL,
                          mouse=mouse, delay=delay, delay_max=delay_max, early_clicks=early_clicks)), flush=True)
    torch.manual_seed(action_seed)
    hold_rng = torch.Generator(device='cuda').manual_seed(action_seed + 7919) if policy.action_hold else None
    envs = [FastCUDAUCNEnv(
        SimConfig(num_envs=nights, frame_skip=1, device='cuda', enable_xor=True, force_xor=level == 15,
                  auto_reset=False, mouse_travel_frames=mouse, action_delay_frames=delay, action_delay_max=delay_max,
                  early_clicks=early_clicks, shaping_weight=0, seed=env_seed,
                  public_memory=mem_version > 0, mem_version=mem_version, action_hold=policy.action_hold),
        torch.full((nights, K.NUM_MAIN_CHARS), level, dtype=torch.int32, device='cuda'),
    ) for level, _ in arms]
    shape = (len(arms), nights)
    batch = len(arms) * nights
    hidden, _ = policy.init_hidden(batch, torch.device('cuda'))
    prev = torch.zeros((batch, policy.n_logits), device='cuda')
    alive = torch.ones(shape, device='cuda', dtype=torch.bool)
    seen, parked, back6, changed = (torch.zeros_like(alive) for _ in range(4))
    died6, died_raising, died_after_banish = (torch.zeros_like(alive) for _ in range(3))
    watch, died_active = torch.zeros_like(alive), torch.zeros_like(alive)
    previous_mon = torch.zeros(shape, device='cuda', dtype=torch.long)
    spawn = torch.full_like(previous_mon, -1)
    banished_before65 = torch.zeros_like(alive)
    banished, raised_on_02 = torch.zeros_like(alive), torch.zeros_like(alive)
    counts = torch.zeros((*shape, 12), device='cuda')
    arm = {name: torch.tensor([label == name for _, label in arms], device='cuda')[:, None]
           for _, name in RETURN_ARMS + WATCH_ARMS}
    states = [env.get_observations() for env in envs]
    for t in range(K.NIGHT_FRAMES):
        obs = torch.stack([s[0] for s in states])
        # Capture diagnostics before FastCUDAUCNEnv.step overwrites the tensors in place.
        active_before = torch.stack([s[1][:, K.PRIV_PT_IDX] > 0 for s in states])
        mask = torch.stack([s[2] for s in states])
        mask[..., MON + K.MACT_CAM_5] &= ~arm['no5']
        for action in K.BUY_PLUSH_ACTIONS:
            mask[..., MON + action] &= ~arm['no_shop']
        logits, hidden = policy.actor.step(torch.cat((obs.flatten(0, 1), prev), -1), hidden)
        logits = logits.view(*shape, -1).masked_fill(~mask, -1e9)
        actions = paired_actions(logits, policy.head_dims, hold_rng, per_head=panel == 'timing')
        mon = actions[..., 9]
        up = obs[..., 43] > .5
        cams = obs[..., 45] > .5
        c2 = cams & (obs[..., 49] > .5)
        c6 = cams & (obs[..., 53] > .5)
        seen |= alive & (obs[..., 120] > .5)
        parked |= alive & seen & up & c2
        back6 |= alive & parked & up & c6
        watch |= alive & (obs[..., 119] > .5)
        original = mon.clone()
        can_return = up & mask[..., MON + K.MACT_CAM_2]
        if panel == 'return':
            late = arm['late_park'] & seen & (obs[..., 16] > .5) & alive & (t >= 3420)
            redirect = can_return & ((arm['leave6'] & seen & c6) | (arm['first_return'] & seen & ~parked)
                                     | (late & ~c2))
            suppress = late & up & c2 & (mon >= K.MACT_CAM_1) & (mon <= K.MACT_SYS_DUCTS)
            mon[:] = torch.where(redirect, K.MACT_CAM_2, mon)
            mon[:] = torch.where(suppress, K.MACT_NOOP, mon)
        elif panel == 'watch':
            # Preserve all non-monitor choices. Do not initiate a raise or force acquisition.
            active = watch & ~seen & up & c6
            close = mon == K.MACT_TOGGLE_MON
            leave = close | ((mon >= K.MACT_CAM_1) & (mon <= K.MACT_SYS_DUCTS) & (mon != K.MACT_CAM_6))
            defend = arm['hold_phantoms'] | arm['full']
            hold = arm['hold'] | arm['hold_return'] | defend
            suppress = active & ((hold & leave) | (arm['no_close'] & close)
                                 | (arm['no5_during'] & (mon == K.MACT_CAM_5)))
            mon[:] = torch.where(suppress, K.MACT_NOOP, mon)
            tab = active & defend & (obs[..., 80] > .5) & mask[..., MON + K.MACT_SYS_CAMS]
            reclick = active & defend & (obs[..., 82] > .5) & mask[..., MON + K.MACT_CAM_6]
            mon[:] = torch.where(tab, K.MACT_SYS_CAMS, mon)
            mon[:] = torch.where(reclick, K.MACT_CAM_6, mon)
            redirect = can_return & seen & ~parked & (arm['hold_return'] | arm['full'])
            mon[:] = torch.where(redirect, K.MACT_CAM_2, mon)
        changed |= alive & (mon != original)
        prev = encode_actions_onehot(actions.reshape(batch, policy.num_heads))
        states = [e.step(a) for e, a in zip(envs, actions.unbind())]
        now = torch.stack([s[0] for s in states])
        private = torch.stack([s[1] for s in states])  # diagnostics only
        done = torch.stack([s[4] for s in states])
        newly_done = alive & done
        up_now = now[..., 43] > .5
        raising = ~up & up_now
        on6 = (now[..., 45] > .5) & (now[..., 53] > .5)
        if panel == 'timing':
            spawn = torch.where(alive & active_before & (spawn < 0), t, spawn)
            banished |= alive & (private[..., K.PRIV_PT_IDX] < 0)
            # Count only completions with a subsequent decision possible before the first 65s danger window.
            if t + 1 < 65 * K.FPS:
                banished_before65 |= banished & ~done
            raised_on_02 |= newly_done & raising & (now[..., 45] > .5) & (now[..., 49] > .5)
        died6 |= newly_done & on6
        died_raising |= newly_done & raising
        died_after_banish |= newly_done & (private[..., K.PRIV_PT_IDX] < 0)
        died_active |= newly_done & (private[..., K.PRIV_PT_IDX] > 0)
        on5 = up & cams & (obs[..., 52] > .5)
        watching = active_before & c6 & up
        counts += alive.unsqueeze(-1) * torch.stack((raising, raising & on6, up_now & (private[..., 282] >= .89),
                  on5 & (t < 3900), on5 & (t >= 3900), raising & on6 & parked,
                  up & ~up_now & seen & on6, up_now, watching, watching & ~up_now,
                  watching & ~up_now & (previous_mon == K.MACT_TOGGLE_MON), watching & (t < 3899)), -1)
        previous_mon = mon.clone()
        alive = ~done

    plush_ids = torch.tensor(K.PLUSH_CHARS, device='cuda')
    for j, (level, label) in enumerate(arms):
        info = states[j][5]
        won, death = info['won'], info['death_cause']
        plush = (death[:, None] == plush_ids).any(-1)
        baseline = arms.index((level, 'agent'))
        row = dict(level=level, arm=label, wins=int(won.sum()), vs_agent=paired(won, states[baseline][5]['won']),
                   foxy=int((death == K.CHAR_FOXY).sum()), plushtrap=int((death == K.CHAR_PLUSHTRAP).sum()),
                   plush=int(plush.sum()), plush_on6=int((plush & died6[j]).sum()),
                   plush_on_raise=int((plush & died_raising[j]).sum()), watched=int(watch[j].sum()),
                   plush_while_active=int((plush & died_active[j]).sum()),
                   plush_median_watch_ticks=float(counts[j, plush, 8].median()) if plush.any() else None,
                   plush_after_banish=int((plush & died_after_banish[j]).sum()),
                   plush_after_seen=int((plush & seen[j]).sum()), plush_after_park=int((plush & parked[j]).sum()),
                   plush_after_revisit=int((plush & back6[j]).sum()), seen=int(seen[j].sum()),
                   parked=int(parked[j].sum()), back6=int(back6[j].sum()), changed=int(changed[j].sum()))
        row['means'] = dict(zip(('raises', 'raises6', 'up_g9', 'cam5_early', 'cam5_late', 'raises6_after_park',
                                  'drops6_after_seen', 'up_frames', 'active_watch_ticks', 'watch_drops',
                                  'watch_drops_after_toggle', 'watch_ticks_before65'), counts[j].mean(0).tolist()))
        if panel == 'timing':
            row['by_spawn'] = timing_summary(spawn[j], counts[j, :, 8], watch[j], banished[j], parked[j],
                                           won, death, raised_on_02[j], banished_before65[j], plush & died_active[j])
        print(json.dumps(row), flush=True)


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('checkpoint', type=Path)
    parser.add_argument('--nights', type=int, default=1024)
    parser.add_argument('--panel', choices=tuple(PANELS), default='return')
    parser.add_argument('--env-seed', type=int)
    parser.add_argument('--action-seed', type=int)
    parser.add_argument('--mouse', type=int, default=2, help='mouse_travel_frames (glide length)')
    parser.add_argument('--delay', type=int, default=1, help='input delay in frames (per-night minimum)')
    parser.add_argument('--delay-max', type=int, default=-1, help='> --delay: delay drawn per night in [delay, max]')
    parser.add_argument('--early-clicks', action='store_true', help='Reset Ventilation can be aimed at during flip-up')
    args = parser.parse_args()
    if args.nights < 2:
        parser.error('--nights must be at least 2')
    seeds = SEEDS[args.panel]
    run(args.checkpoint, args.nights, args.panel,
        seeds[0] if args.env_seed is None else args.env_seed,
        seeds[1] if args.action_seed is None else args.action_seed,
        args.mouse, args.delay, args.delay_max, args.early_clicks)
