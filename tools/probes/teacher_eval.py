"""Policy alone vs policy with the scripted teacher overriding the monitor head (where it has an opinion)."""
import json, sys
from collections import Counter
import torch
from ucnrl.agents.policy import AsymmetricRecurrentActorCritic, adapt_input_dims
from ucnrl.agents.teacher import MonitorTeacher
from ucnrl.sim.constants import CHAR_NAMES, NIGHT_FRAMES, NUM_ACTION_HEADS, NUM_MAIN_CHARS
from ucnrl.sim.env import SimConfig
from ucnrl.sim.fast_env import FastCUDAUCNEnv
from ucnrl.train.curriculum import CURRICULUM_STAGES

ck_path = sys.argv[1]
stages = [int(s) for s in sys.argv[2].split(",")]
N, dev = int(sys.argv[3]) if len(sys.argv) > 3 else 512, torch.device("cuda")
ck = torch.load(ck_path, map_location=dev, weights_only=False)
pol = AsymmetricRecurrentActorCritic().to(dev)
pol.load_state_dict(adapt_input_dims(ck["policy"], pol)); pol.eval()
names = list(CHAR_NAMES) + ["POWER_OUT"]
for si in stages:
    st = CURRICULUM_STAGES[si]
    for use_teacher in (False, True):
        ai = torch.zeros((N, NUM_MAIN_CHARS), dtype=torch.int32, device=dev); ai[:, list(st.chars)] = st.ai_level
        env = FastCUDAUCNEnv(SimConfig(num_envs=N, frame_skip=1, device="cuda", enable_xor=(st.xor_mode != "off"),
                                       force_xor=(st.xor_mode == "force"), auto_reset=False, mouse_travel_frames=2,
                                       init_coins=st.init_coins, init_has_dc=st.init_has_dc, pt_spawn_delay=st.pt_spawn_delay,
                                       pt_watch_req=st.pt_watch_req, pt_auto_cam6=st.pt_auto_cam6,
                                       plush_min_hour=st.plush_min_hour, action_delay_frames=1, seed=911), ai_levels=ai)
        teacher = MonitorTeacher(N, dev)
        torch.manual_seed(911)
        obs, priv, mask = env.get_observations()
        h, _ = pol.init_hidden(N, dev)
        prev = torch.zeros((N, NUM_ACTION_HEADS), dtype=torch.int64, device=dev)
        pd = torch.ones(N, dtype=torch.bool, device=dev)
        labelled = 0.0
        with torch.no_grad():
            for _ in range(NIGHT_FRAMES + 10):
                a, h = pol.act_only(obs, mask, prev, h, pd, deterministic=False)
                if use_teacher:
                    t = teacher.act(obs, priv, mask)
                    labelled += float(((t[:, 0] >= 0) & ~pd).float().sum())
                    a = a.clone()
                    a[:, 9] = torch.where(t[:, 0] >= 0, t[:, 0], a[:, 9])
                    a[:, 6] = torch.where(t[:, 1] >= 0, t[:, 1], a[:, 6])
                obs, priv, mask, _, dn, info = env.step(a)
                prev, pd = a, dn
                if dn.all():
                    break
        d = Counter(names[x] if x >= 0 else "CLEARED" for x in info["death_cause"].cpu().tolist())
        print(json.dumps({"stage": st.name, "teacher": use_teacher, "won": round(float(info["won"].float().mean()), 3),
                          "surv": round(float(info["survival_sec"].mean()), 1), "deaths": d.most_common(5),
                          "labelled_per_night": round(labelled / N, 1)}), flush=True)
        del env
