"""How the trained agent handles Foxy vs the expert players' routine, and whether adding the expert routine on top of
the agent helps. Expert routine (Steam/fandom/TrueAchievements 50/20 guides):
  1. look at CAM 05 once just before the first plushie (~0:40), when Foxy's figurine is on the desk;
  2. figurine switching: when Foxy's figurine has been on the desk for ~7 s, flip the monitor up and straight down
     (on CAM 02) - a primed figurine swaps to Bonnie on the flip-down (#1080-#1083), which stops Foxy before stage 4.
The overlay drives only the monitor head (+ mask off for the raise); the agent does everything else."""
import json, sys
from collections import Counter
import torch
from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims
from ucnrl.sim.constants import *
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv
from ucnrl.train.curriculum import CURRICULUM_STAGES

ck_path, stages = sys.argv[1], [int(s) for s in sys.argv[2].split(",")]
N, dev = int(sys.argv[3]) if len(sys.argv) > 3 else 512, torch.device("cuda")
MODES = sys.argv[4].split(",") if len(sys.argv) > 4 else ["agent", "early", "switch", "both"]
ck = torch.load(ck_path, map_location=dev, weights_only=False)
pol = AsymmetricRecurrentActorCritic().to(dev)
pol.load_state_dict(adapt_input_dims(ck["policy"], pol)); pol.eval()
names = list(CHAR_NAMES) + ["POWER_OUT"]
P_PLACT, P_PLGRACE, P_FOXSTAGE = 273, 276, 282

for si in stages:
    st = CURRICULUM_STAGES[si]
    for mode in MODES:
        ai = torch.zeros((N, NUM_MAIN_CHARS), dtype=torch.int32, device=dev); ai[:, list(st.chars)] = st.ai_level
        env = FastCUDAUCNEnv(SimConfig(num_envs=N, frame_skip=1, device="cuda", enable_xor=(st.xor_mode != "off"),
                                       force_xor=(st.xor_mode == "force"), auto_reset=False, mouse_travel_frames=2,
                                       init_coins=st.init_coins, init_has_dc=st.init_has_dc, pt_spawn_delay=st.pt_spawn_delay,
                                       pt_watch_req=st.pt_watch_req, pt_auto_cam6=st.pt_auto_cam6,
                                       plush_min_hour=st.plush_min_hour, action_delay_frames=1, seed=911), ai_levels=ai)
        torch.manual_seed(911)
        obs, priv, mask = env.get_observations()
        h, _ = pol.init_hidden(N, dev)
        prev = torch.zeros((N, NUM_ACTION_HEADS), dtype=torch.int64, device=dev)
        pd = torch.ones(N, dtype=torch.bool, device=dev)
        fig = torch.zeros(N, dtype=torch.bool, device=dev)          # last figurine seen with the monitor down: Foxy?
        fox_t = torch.zeros(N, device=dev)                            # frames Foxy's figurine has been on the desk
        early_done = torch.zeros(N, dtype=torch.bool, device=dev)
        job = torch.zeros(N, dtype=torch.long, device=dev)            # 0 none, 1 early CAM 05 check, 2 figurine flip
        seen5 = torch.zeros(N, dtype=torch.bool, device=dev)
        st_c = Counter(); live_frames = 0.0; first4 = torch.full((N,), -1.0, device=dev)
        prev_up = torch.zeros(N, dtype=torch.bool, device=dev)
        with torch.no_grad():
            for t in range(NIGHT_FRAMES + 10):
                a, h = pol.act_only(obs, mask, prev, h, pd, deterministic=False)
                live = ~pd if t > 0 else torch.ones(N, dtype=torch.bool, device=dev)
                m = mask[:, 33:]
                mon_up, mon_down = obs[:, 43] > 0.5, obs[:, 41] > 0.5
                on_c = mon_up & (obs[:, 45] > 0.5)
                cam = obs[:, 48:56].argmax(1)
                fig = torch.where(mon_down, obs[:, 59] > 0.5, fig)
                fox_t = torch.where(fig & mon_down, fox_t + 1, torch.where(fig, fox_t, torch.zeros_like(fox_t)))
                unsafe = ((priv[:, P_PLACT:P_PLACT + 3] > 0.5) & (priv[:, P_PLGRACE:P_PLGRACE + 3] <= 0.0)).any(1)
                threat = (obs[:, 87] > 0.5) | (obs[:, 61] > 0.5) | (obs[:, 63] > 0.5) | (obs[:, 65] > 0.5) | (obs[:, 66] > 0.5)
                stage = (priv[:, P_FOXSTAGE] * 10).round()
                first4 = torch.where((first4 < 0) & (stage >= 4) & live, torch.full_like(first4, t / 60.0), first4)
                # agent stats: raises and whether Foxy's figurine was on the desk at the raise
                raise_now = mon_up & ~prev_up & live
                st_c["raises"] += float(raise_now.sum()); st_c["raises_fox"] += float((raise_now & fig).sum())
                st_c["fox_desk"] += float((fig & live).sum()); live_frames += float(live.sum())
                prev_up = mon_up
                if mode in ("limit", "limit_early"):
                    # expert flip discipline: no raise while Bonnie's figurine is on the desk and ventilation is fine
                    # (vent >= 200: a primed figurine would swap back to Foxy on the flip-down), unless Golden Freddy
                    # is out (a raise dispels him) or Plushtrap is out
                    block = mon_down & (~fig) & (obs[:, 17] <= 0.0) & (obs[:, 66] < 0.5) & (priv[:, 300] <= 0.0)
                    a = a.clone()
                    a[:, 9] = torch.where(block & (a[:, 9] == MACT_TOGGLE_MON), MACT_NOOP, a[:, 9])
                if mode in ("early", "switch", "both", "limit_early"):
                    can_start = mon_down & (job == 0) & (~threat) & m[:, MACT_TOGGLE_MON] & live
                    if mode in ("early", "both", "limit_early"):
                        pt_out = priv[:, 300] > 0.0  # leave Plushtrap's CAM 06 watch alone
                        s1 = can_start & (~early_done) & fig & (t >= 2280) & (t <= 2640) & (~pt_out)
                        job = torch.where(s1, 1, job); early_done |= s1
                    if mode in ("switch", "both"):
                        safe_cam = (~unsafe) | (cam == 1)
                        s2 = can_start & (job == 0) & fig & (fox_t >= 420) & (stage < 4) & safe_cam & (priv[:, 300] <= 0.0)
                        job = torch.where(s2, 2, job)
                    over = torch.full((N,), -1, dtype=torch.long, device=dev)
                    over = torch.where((job > 0) & mon_down & m[:, MACT_TOGGLE_MON], MACT_TOGGLE_MON, over)
                    # job 1: CAM 05 for a frame, back to CAM 02, down
                    need_tab = (job == 1) & mon_up & (obs[:, 45] < 0.5)
                    over = torch.where(need_tab & m[:, MACT_SYS_CAMS], MACT_SYS_CAMS, over)
                    seen5 |= (job == 1) & on_c & (cam == 4)
                    go5 = (job == 1) & on_c & (~seen5) & (cam != 4)
                    over = torch.where(go5 & m[:, MACT_CAM_5], MACT_CAM_5, over)
                    back2 = (job == 1) & on_c & seen5 & (cam != 1)
                    over = torch.where(back2 & m[:, MACT_CAM_2], MACT_CAM_2, over)
                    done1 = (job == 1) & on_c & seen5 & (cam == 1)
                    # job 2: straight back down
                    done2 = (job == 2) & mon_up
                    down = (done1 | done2) & m[:, MACT_TOGGLE_MON]
                    over = torch.where(down, MACT_TOGGLE_MON, over)
                    fin = down
                    job = torch.where(fin, 0, job); seen5 &= ~fin
                    fox_t = torch.where(fin, torch.zeros_like(fox_t), fox_t)
                    a = a.clone()
                    a[:, 9] = torch.where(over >= 0, over, a[:, 9])
                    a[:, 6] = torch.where((job > 0) & mon_down, 0, a[:, 6])
                obs, priv, mask, _, dn, info = env.step(a)
                prev, pd = a, dn
                if dn.all():
                    break
        d = Counter(names[x] if x >= 0 else "CLEARED" for x in info["death_cause"].cpu().tolist())
        print(json.dumps({"stage": st.name, "mode": mode, "won": round(float(info["won"].float().mean()), 3),
                          "surv": round(float(info["survival_sec"].mean()), 1), "deaths": d.most_common(5),
                          "raises_per_night": round(st_c["raises"] / N, 1),
                          "raises_with_foxy_figurine": round(st_c["raises_fox"] / max(1, st_c["raises"]), 3),
                          "foxy_figurine_frac": round(st_c["fox_desk"] / live_frames, 3),
                          "foxy_stage4_nights": round(float((first4 >= 0).float().mean()), 3)}), flush=True)
        del env
