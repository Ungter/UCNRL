"""What the agent does with its monitor raises, and how Foxy kills it (50/20)."""
import json, sys
from collections import Counter
import torch
from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims
from ucnrl.sim.constants import *
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv
from ucnrl.train.curriculum import CURRICULUM_STAGES

ck_path, si, N = sys.argv[1], int(sys.argv[2]), int(sys.argv[3])
dev = torch.device("cuda")
st = CURRICULUM_STAGES[si]
ck = torch.load(ck_path, map_location=dev, weights_only=False)
pol = AsymmetricRecurrentActorCritic().to(dev)
pol.load_state_dict(adapt_input_dims(ck["policy"], pol)); pol.eval()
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
up_len = torch.zeros(N, device=dev); did = torch.zeros((N, 6), dtype=torch.bool, device=dev)
purpose = Counter(); lens = Counter(); vent_at_raise = []
t9 = torch.full((N,), -1.0, device=dev); raises_after9 = torch.zeros(N, device=dev); prev_up = torch.zeros(N, dtype=torch.bool, device=dev)
fig_at_raise = Counter()
with torch.no_grad():
    for t in range(NIGHT_FRAMES + 10):
        a, h = pol.act_only(obs, mask, prev, h, pd, deterministic=False)
        live = ~pd if t > 0 else torch.ones(N, dtype=torch.bool, device=dev)
        up = obs[:, 43] > 0.5
        stage = (priv[:, 282] * 10).round()
        t9 = torch.where((t9 < 0) & (stage >= 9) & live, torch.full_like(t9, t / 60.0), t9)
        new_up = up & ~prev_up & live
        raises_after9 += (new_up & (stage >= 9)).float()
        for v in (obs[new_up, 17]).tolist():
            vent_at_raise.append(round(v, 1))
        m9 = a[:, 9]
        did[:, 0] |= up & (m9 == MACT_RESET_VENT)
        did[:, 1] |= up & (m9 >= MACT_CAM_1) & (m9 <= MACT_CAM_8)
        did[:, 2] |= up & ((m9 == MACT_COLLECT_COINS) | (m9 == MACT_BUY_DEATH_COIN) | ((m9 >= 30) & (m9 <= 32)))
        did[:, 3] |= up & ((m9 == MACT_USE_DEATH_COIN) | (m9 == MACT_CLICK_GUITAR) | ((m9 >= MACT_TF_DOOR_0) & (m9 <= MACT_TF_DOOR_2)))
        did[:, 4] |= up & ((m9 == MACT_SYS_VENTS) | (m9 == MACT_SYS_DUCTS) | ((m9 >= MACT_VENT_SNARE_0) & (m9 <= MACT_DUCT_CLOSE_R)))
        did[:, 5] |= up & ((m9 == MACT_WIND_MUSIC_BOX) | (m9 == MACT_CHANGE_MUSIC))
        up_len = torch.where(up & live, up_len + 1, up_len)
        ended = prev_up & ~up & live
        for i in ended.nonzero().flatten().tolist():
            d = did[i].tolist(); key = "+".join(n for n, f in zip(("vent", "cam", "shop", "dc/guitar/tf", "vents/ducts", "musicbox"), d) if f) or "nothing"
            purpose[key] += 1; L = int(up_len[i]); lens["1-2" if L <= 2 else ("3-10" if L <= 10 else ("11-60" if L <= 60 else ">60"))] += 1
        up_len = torch.where(ended, torch.zeros_like(up_len), up_len); did &= ~ended.unsqueeze(1)
        fig = obs[:, 59] > 0.5
        prev_up = up
        obs, priv, mask, _, dn, info = env.step(a)
        prev, pd = a, dn
        if dn.all():
            break
deaths = info["death_cause"].cpu()
fox = deaths == CHAR_FOXY
print(json.dumps({"stage": st.name, "won": round(float(info["won"].float().mean()), 3), "raises_per_night": round(sum(purpose.values()) / N, 1),
                  "raise_purposes_per_night": {k: round(v / N, 1) for k, v in purpose.most_common(8)},
                  "up_length_frames": {k: round(v / N, 1) for k, v in lens.items()},
                  "foxy_deaths": int(fox.sum()), "nights_reaching_stage9": round(float((t9 >= 0).float().mean()), 3),
                  "stage9_time_s_median": round(float(t9[t9 >= 0].median()), 1) if (t9 >= 0).any() else None,
                  "raises_after_stage9_mean_foxy_deaths": round(float(raises_after9[fox.to(dev)].mean()), 2) if fox.any() else None,
                  "vent_dark_at_raise_hist": Counter(vent_at_raise).most_common(6)}))
