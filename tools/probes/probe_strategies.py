"""Scripted strategies for the Foxy / plushie / Funtime Foxy conflict at AI 15, 60 Hz, 1-frame input delay, 2-frame
mouse cooldown, in the CUDA sim (the training sim). They read the critic state for timing (plushie grace, Foxy
progress), so they are feasibility upper bounds, not deployable players."""
import json, sys, time
from collections import Counter
import torch
from ucnrl.sim.constants import *
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv

ROSTER = sys.argv[1] if len(sys.argv) > 1 else "conflict"   # conflict | full
N, dev = 1024, "cuda"
P_PLACT, P_PLGRACE, P_FOXSTAGE, P_FOXPROG, P_DEL = 273, 276, 282, 283, 198
PLUSH_IDX = (CHAR_NIGHTMARE_BONNIE, CHAR_NIGHTMARE_MANGLE, CHAR_CIRCUS_BABY)


def make(init_coins, has_dc, seed=21):
    ai = torch.zeros((N, NUM_MAIN_CHARS), dtype=torch.int32)
    if ROSTER == "full":
        ai[:] = 15
    else:
        for c in (CHAR_BONNIE, CHAR_FOXY, CHAR_FUNTIME_FOXY) + PLUSH_IDX:
            ai[:, c] = 15
    return FastCUDAUCNEnv(SimConfig(num_envs=N, frame_skip=1, device=dev, enable_xor=False, auto_reset=False,
                                    mouse_travel_frames=2, action_delay_frames=1, init_coins=init_coins,
                                    init_has_dc=has_dc, seed=seed), ai_levels=ai.to(dev))


def run(name, dc_target=None, buy=False, checks=False, flips=False, watch_ftf=False, init_coins=45, has_dc=True):
    env = make(init_coins, has_dc)
    obs, priv, mask = env.get_observations()
    alive = torch.ones(N, dtype=torch.bool, device=dev)
    last_flip = torch.full((N,), -10000, device=dev)
    fig_seen = torch.zeros(N, dtype=torch.bool, device=dev)
    ftf_hour = torch.full((N,), -1.0, device=dev)  # read off CAM 06 when visited
    bought = torch.zeros((N, 3), dtype=torch.bool, device=dev)
    pending_buy = torch.full((N,), -1, dtype=torch.long, device=dev)
    pend_coins = torch.zeros(N, device=dev)
    pend_t = torch.zeros(N, device=dev)
    deaths = torch.full((N,), -2, dtype=torch.long, device=dev)
    won = torch.zeros(N, dtype=torch.bool, device=dev)
    surv = torch.zeros(N, device=dev)
    t0 = time.time()
    for t in range(NIGHT_FRAMES + 5):
        f = float(t)
        mon_up, mon_down = obs[:, 43] > 0.5, obs[:, 41] > 0.5
        on_c = mon_up & (obs[:, 45] > 0.5)
        cam = obs[:, 48:56].argmax(1)
        m = mask[:, 33:]
        coins = (obs[:, 14] * 50).round()
        has_dc = obs[:, 15] > 0.5
        fox_on = priv[:, P_DEL + CHAR_FOXY] < 0.5
        ftf_on = priv[:, P_DEL + CHAR_FUNTIME_FOXY] < 0.5
        fig_seen = torch.where(mon_down, obs[:, 59] > 0.5, fig_seen)  # the figurine is only visible with the monitor down
        fig_fox = fig_seen
        unsafe = ((priv[:, P_PLACT:P_PLACT + 3] > 0.5) & (priv[:, P_PLGRACE:P_PLGRACE + 3] <= 0.0)).any(1)
        stage = (priv[:, P_FOXSTAGE] * 10).round()
        prog = priv[:, P_FOXPROG] * 1000
        ftf_hour = torch.where(on_c & (cam == 5) & ftf_on, (obs[:, 118] * 6).round(), ftf_hour)
        want = torch.full((N,), -1, dtype=torch.long, device=dev)
        tgt_cam = 5 if dc_target == "ftf" else 4
        if dc_target is not None:
            tgt_on = ftf_on if dc_target == "ftf" else fox_on
            want = torch.where(has_dc & tgt_on & (~unsafe), tgt_cam, want)
        if buy:
            can = (~bought) & (coins.unsqueeze(1) >= 15)
            want = torch.where((want < 0) & can.any(1) & (~unsafe), 6, want)
        if watch_ftf:
            known = ftf_hour > 0
            want = torch.where((want < 0) & ftf_on & (~known) & (~unsafe), 5, want)  # look once to learn the hour
            to_go = ftf_hour * HOUR_FRAMES - f
            near = ftf_on & known & (to_go <= 45) & (to_go >= -3)
            want = torch.where(near, 5, want)
        if checks:
            need = fox_on & fig_fox & (stage < 4) & (prog > 500) & (~unsafe)
            want = torch.where((want < 0) & need, 4, want)
        flip = flips & fox_on & fig_fox & ((f - last_flip) > 90) & (want < 0)
        vent_low = obs[:, 18] > 0.5  # ventilation below 150: raise and reset it (0 forces the monitor up and locks it)
        act = torch.full((N,), MACT_NOOP, dtype=torch.long, device=dev)
        act = torch.where(mon_down & ((want >= 0) | flip | vent_low) & m[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, act)
        last_flip = torch.where(mon_down & flip, f, last_flip)
        at_want = on_c & (want >= 0) & (cam == want)
        need_cam = mon_up & (want >= 0) & (cam != want)
        cam_act = MACT_CAM_1 + want.clamp(min=0)
        act = torch.where(need_cam & torch.gather(m, 1, cam_act.unsqueeze(1)).squeeze(1), cam_act, act)
        if dc_target is not None:
            act = torch.where(at_want & (want == tgt_cam) & has_dc & m[:, MACT_USE_DEATH_COIN], MACT_USE_DEATH_COIN, act)
        if buy:
            # one click at a time, confirmed by the coin count dropping by the price (input delay + mouse cooldown)
            age = f - pend_t
            ok = (pending_buy >= 0) & (coins <= pend_coins - 15)
            for k in range(3):
                bought[:, k] |= ok & (pending_buy == k)
            pending_buy = torch.where(ok | (age > 6), -1, pending_buy)
            for k, a_id in enumerate(BUY_PLUSH_ACTIONS):
                b = at_want & (want == 6) & m[:, a_id] & (act == MACT_NOOP) & (~bought[:, k]) & (pending_buy < 0)
                act = torch.where(b, a_id, act)
                pend_coins = torch.where(b, coins, pend_coins)
                pend_t = torch.where(b, torch.full_like(pend_t, f), pend_t)
                pending_buy = torch.where(b, k, pending_buy)
        act = torch.where(mon_up & vent_low & m[:, MACT_RESET_VENT], MACT_RESET_VENT, act)
        idle_up = mon_up & (want < 0) & (~vent_low)
        act = torch.where(idle_up & (cam != 1) & m[:, MACT_CAM_2], MACT_CAM_2, act)
        act = torch.where(idle_up & (cam == 1) & m[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, act)
        a = torch.zeros((N, NUM_ACTION_HEADS), dtype=torch.long, device=dev)
        a[:, 9] = act
        obs, priv, mask, _, dn, info = env.step(a)
        newly = dn & alive
        deaths = torch.where(newly, info["death_cause"].long(), deaths)
        won |= newly & info["won"]
        surv = torch.where(newly, info["survival_sec"], surv)
        alive &= ~dn
        if not alive.any():
            break
    names = list(CHAR_NAMES) + ["POWER_OUT"]
    d = Counter(names[x] if x >= 0 else "CLEARED" for x in deaths.cpu().tolist())
    return {"strategy": name, "won": round(float(won.float().mean()), 3), "surv": round(float(surv.mean()), 1),
            "deaths": d.most_common(5), "secs": round(time.time() - t0)}


tests = [
    ("idle (monitor down)", {}),
    ("DC on Funtime Foxy only", dict(dc_target="ftf")),
    ("DC Funtime + figurine flips on CAM 02", dict(dc_target="ftf", flips=True)),
    ("DC Funtime + buy plushies + CAM 05 checks", dict(dc_target="ftf", buy=True, checks=True)),
    ("DC Funtime + buy + checks + flips", dict(dc_target="ftf", buy=True, checks=True, flips=True)),
    ("DC Foxy + buy plushies + CAM 06 at showtime", dict(dc_target="fox", buy=True, watch_ftf=True)),
    ("DC Funtime + CAM 05 checks, 0 coins", dict(dc_target="ftf", checks=True, init_coins=0)),
    ("DC Funtime + flips, 0 coins", dict(dc_target="ftf", flips=True, init_coins=0)),
]
for name, kw in tests:
    print(json.dumps(run(name, **kw)), flush=True)
