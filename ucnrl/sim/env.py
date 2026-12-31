"""GPU/CPU-vectorized 60 FPS Ultimate Custom Night simulator in pure PyTorch.

Implements all 50 selectable animatronics + XOR + 6 secret animatronics with
decompiled Clickteam Fusion 2.5 timing/formulas, supporting uncapped AI levels
(0..77+) via `high_ai_mode="unlocked_mod"` (Nephryte UCN Unlocked v1.1.4) or
`"vanilla_clickteam"`.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, Optional, Tuple

import torch

from ucnrl.sim.action_delay import ActionDelay
from ucnrl.sim.constants import (
    AHEAD_FRAMES,
    ALONE_FRAMES,
    BUY_PLUSH_ACTIONS,
    CLOCK_TICK_FRAMES,
    COIN_ROLL,
    COIN_SPOTS,
    MACT_BUY_PLUSH_NBONNIE,
    MACT_BUY_PLUSH_NMANGLE,
    MACT_SYS_CAMS,
    XOR_CUE_FRAMES,
    BONNET_BODY,
    BONNET_KILL_FRAMES,
    BONNET_NOSE,
    BONNET_X,
    FOXY_PART_RANGES,
    FREDDLE_X0,
    LOOK_TARGET_SCREEN,
    MASK_FREDDLE_SCROLL,
    MASK_HIDDEN_OBS,
    MASK_JAWS_MIN,
    MASK_VIS_SCROLL,
    STATIC_CLEAR,
    STATIC_CURSE_FRAME,
    STATIC_FREDDY,
    STATIC_FREDDY_BLOCK,
    STATIC_HIDDEN_OBS,
    STATIC_MAP,
    STATIC_RBONNIE,
    STATIC_STEP,
    STATIC_TAB,
    STATIC_THREAT,
    NBB_HIT_LIE,
    EVERY_EVENTS,
    NM_AWAY_FRAMES,
    NM_SEEN_FRAMES,
    NM_RIGHT_ABOVE,
    OPENING_LOOPS,
    SAFE_PAN,
    OMC_FISH,
    omc_fish_x,
    NM_BAR_PANS,
    NM_COVERS,
    NM_CROSSES,
    NM_NEAR_PANS,
    NBB_HIT_STAND,
    OBS_PAN_IDX,
    OFFICE_CLICK_RANGES,
    OFFICE_VIS_RANGES,
    OFFV_MIN_FRAC,
    PAN_CENTRE_RANGE,
    PAN_LOCK_FRAMES,
    PAN_SPEED,
    SCROLL_MAX,
    TOY_BONNIE_BODY,
    TOY_BONNIE_LOOK,
    TOY_BONNIE_X,
    TOY_CHICA_BODY,
    TOY_CHICA_LOOK,
    TOY_CHICA_X,
    TOY_K,
    VIEW_W,
    WET_SIGN_RANGES,
    ACTION_HEAD_DIMS,
    CAM_01_LEFT_HALL,
    CAM_02_RIGHT_HALL,
    CAM_03_LEFTY,
    CAM_04_KITCHEN,
    CAM_05_PIRATE_COVE,
    CAM_06_FUNTIME_COVE,
    CAM_07_PRIZE_CORNER,
    CAM_08_TOY_FREDDY,
    CHAR_AFTON,
    CHAR_BALLORA,
    CHAR_BB,
    CHAR_BONNET,
    CHAR_BONNIE,
    CHAR_CHICA,
    CHAR_CIRCUS_BABY,
    CHAR_EL_CHIP,
    CHAR_ENNARD,
    CHAR_FOXY,
    CHAR_FREDDY,
    CHAR_FUNTIME_CHICA,
    CHAR_FUNTIME_FOXY,
    CHAR_GOLDEN_FREDDY,
    CHAR_HAPPY_FROG,
    CHAR_HELPY,
    CHAR_JACK_O_CHICA,
    CHAR_JJ,
    CHAR_LEFTY,
    CHAR_LOLBIT,
    CHAR_MANGLE,
    CHAR_MARIONETTE,
    CHAR_MINIREENAS,
    CHAR_MOLTEN_FREDDY,
    CHAR_MR_HIPPO,
    CHAR_MUSIC_MAN,
    CHAR_NEDD_BEAR,
    CHAR_NIGHTMARE,
    CHAR_NIGHTMARE_BB,
    CHAR_NIGHTMARE_BONNIE,
    CHAR_NIGHTMARE_CHICA,
    CHAR_NIGHTMARE_FREDBEAR,
    CHAR_NIGHTMARE_FREDDY,
    CHAR_NIGHTMARE_MANGLE,
    CHAR_NIGHTMARIONNE,
    CHAR_OMC,
    CHAR_ORVILLE,
    CHAR_PHANTOM_BB,
    CHAR_PHANTOM_FREDDY,
    CHAR_PHANTOM_MANGLE,
    CHAR_PHONE_GUY,
    CHAR_PIGPATCH,
    CHAR_PLUSHTRAP,
    CHAR_ROCKSTAR_BONNIE,
    CHAR_ROCKSTAR_CHICA,
    CHAR_ROCKSTAR_FOXY,
    CHAR_ROCKSTAR_FREDDY,
    CHAR_RXQ,
    CHAR_SCRAP_BABY,
    CHAR_SPRINGTRAP,
    CHAR_TOY_BONNIE,
    CHAR_TOY_CHICA,
    CHAR_TOY_FREDDY,
    CHAR_TRASH_GANG,
    CHAR_WITHERED_BONNIE,
    CHAR_WITHERED_CHICA,
    DEATH_NONE,
    FOXY_RISK,
    DEEDEE_CHARS,
    DEEDEE_INTERVAL_FRAMES,
    DEEDEE_SLOTS,
    DOOR_CLOSE_FRAMES,
    DOOR_OPEN_FRAMES,
    DUCT_ADJ,
    DUCT_CHARS,
    DUCT_EXIT_L,
    DUCT_EXIT_R,
    DUCT_INTERVAL_FRAMES,
    DUCT_LANE,
    DUCT_LURE_L,
    DUCT_LURE_OK,
    DUCT_LURE_PCT,
    DUCT_LURE_R,
    DUCT_OFF,
    DUCT_PROG,
    DUCT_RETURN,
    DUCT_SHOW_FRAMES,
    DUCT_START_L,
    DUCT_START_NODES,
    DUCT_START_R,
    EL_CHIP_AD_BLIND_OBS,
    EL_CHIP_AD_OFFICE_ACTIONS,
    FPS,
    GUITAR_CAMS,
    FTC_BLIND_FRAMES,
    HELPY_HORN_FRAMES,
    HOUR_FRAMES,
    MASK_ANIM_FRAMES,
    MON_FLIP_FRAMES,
    PBB_HIDE_FRAMES,
    PBB_SCARE_FRAMES,
    PF_FORCE_OFFSET,
    PF_SCARE_FRAMES,
    TOOL_KEY_COOLDOWN,
    VENT_DEFAULT_PATHS,
    VENT_NSEG,
    VENT_SEG_ENDS,
    MACT_BUY_DEATH_COIN,
    MACT_BUY_PLUSHIE,
    MACT_CAM_1,
    MACT_CAM_2,
    MACT_CAM_3,
    MACT_CAM_4,
    MACT_CAM_5,
    MACT_CAM_6,
    MACT_CAM_7,
    MACT_CAM_8,
    MACT_CHANGE_MUSIC,
    MACT_CLICK_GUITAR,
    MACT_COLLECT_COINS,
    MACT_DUCT_CLOSE_L,
    MACT_DUCT_CLOSE_R,
    MACT_DUCT_LURE_L,
    MACT_DUCT_LURE_R,
    MACT_NOOP,
    MACT_RESET_VENT,
    MACT_SYS_DUCTS,
    MACT_SYS_VENTS,
    MACT_TF_DOOR_0,
    MACT_TF_DOOR_1,
    MACT_TF_DOOR_2,
    MACT_TOGGLE_MON,
    MACT_USE_DEATH_COIN,
    MACT_VENT_SNARE_0,
    MACT_VENT_SNARE_1,
    MACT_VENT_SNARE_2,
    MACT_WIND_MUSIC_BOX,
    MACT_ZERO_FLIP,
    MON_DOWN,
    MON_FLIP_DOWN,
    MON_FLIP_UP,
    MON_UP,
    NIGHT_FRAMES,
    NUM_CAMS,
    NUM_MAIN_CHARS,
    NUM_MONITOR_ACTIONS,
    NUM_OFFICE_ACTIONS,
    NUM_TOOLS,
    OBS_CAM_GATED_START,
    OFF_CLICK_BONNET,
    OFF_CLICK_HELPY,
    OFF_CLICK_PARROT,
    OFF_DISMISS_EL_CHIP,
    OFF_LOOK_LEFT,
    OFF_LOOK_RIGHT,
    OFF_MUTE_PHONE,
    OFF_NOOP,
    OFF_OMC_CATCH,
    OFF_PAY_ROCKSTAR_FREDDY,
    OFF_SHOCK_SCRAP_BABY,
    OFF_TOGGLE_WET_FLOOR,
    OFF_TYPE_LOL,
    PLUSH_CHARS,
    SYS_CAMS,
    SYS_DUCTS,
    SYS_VENTS,
    TOOL_GMB,
    TOOL_HEATER,
    TOOL_NONE,
    TOOL_POWER_AC,
    TOOL_POWER_GEN,
    TOOL_SILENT_VENT,
    TOTAL_ACTION_LOGITS,
    VENT_CHARS,
    VENT_CORNER_RESET_SPEEDS,
    VENT_PATH_LENGTHS,
    VENT_SNARE_AFFECTED,
    VENT_START_SPEEDS,
)


@dataclass
class SimConfig:
    num_envs: int = 1024
    frame_skip: int = 3  # 3 = 20 Hz, 2 = 30 Hz, 1 = 60 Hz frame-perfect
    device: str = "cuda"
    high_ai_mode: str = "unlocked_mod"  # "unlocked_mod" or "vanilla_clickteam"
    enable_xor: bool = True  # XOR comes on nights worth exactly 10,000 points: 50/20, and no harder one
    force_xor: bool = False  # XOR whatever the points
    auto_reset: bool = True
    init_coins: int = 0  # Reverse-curriculum only (0 on all evaluation & real-rule stages!)
    init_has_dc: bool = False  # Reverse-curriculum only (False on all evaluation & real-rule stages!)
    pt_spawn_delay: int = 840  # Plushtrap spawn delay after XOR in frames (840 = real UCN 14s)
    pt_watch_req: int = 100  # Plushtrap CAM 06 watch frames to banish (100 = real UCN 1.67s)
    pt_auto_cam6: bool = False  # Reverse-curriculum only: open monitor on CAM 06 when Plushtrap is active (False on real stages!)
    plush_min_hour: int = 1  # Plushie spawn hours: 1 = real UCN {1,3,5} AM; 3 = curriculum {3,4,5} AM (prevents stalling CAM 06!)
    mouse_travel_frames: int = 0  # Smooth-mouse travel cooldown between distinct UI clicks (0=off, 2=33ms@60Hz)
    shaping_weight: float = 0.0  # Annealable counter-event shaping
    obs_noise_std: float = 0.0  # Domain randomization: Gaussian noise on continuous obs
    obs_dropout_prob: float = 0.0  # Domain randomization: cue dropout probability
    action_delay_frames: int = 0  # Domain randomization: input latency in 60 FPS frames
    foxy_s4_penalty: float = 20.0  # training-aid shaping when Foxy reaches stage 4 (raw, before shaping_weight)
    action_delay_max: int = -1  # > action_delay_frames: latency drawn per night in [action_delay_frames, action_delay_max]
    seed: int = 42
    public_memory: bool = False  # FastCUDAUCNEnv: append the causal actor memory (ucnrl/sim/public_memory.py) to obs
    mem_version: int = 0  # public-memory revision (0 = current public_memory.MEM_VERSION)
    xor_min_frame: int = 0  # training slice only: XOR can't arrive before this frame (0 = the game's rule)
    action_hold: bool = False  # FastCUDAUCNEnv / CohortEnv: two policy-level hold heads (ucnrl/sim/action_hold.py)
    # 1: Reset Ventilation can be aimed at during the flip-up; the click lands on the first fully-up frame. 2: also S behind that
    # click: chosen while the screen still rises, it takes the screen down on the next frame whatever the input delay (the flip
    # always takes the same time, so the player times both). From Foxy's stage 9 on every raised frame kills with 1/10.
    # 3: also S without such a click (MACT_ZERO_FLIP during the flip-up). It goes out so that the game reads it in the loop in which
    # the flip-up ends: the flip-down starts at once and "screen up?" is never 1. Nobody rolls, spawns or kills on such a raise; it
    # swaps a primed figurine (#1082) and sends Golden Freddy away (#167). An action of its own, because older policies never had
    # it legal and so start by hardly ever choosing it; as MACT_TOGGLE_MON it cut off the raises they needed (v38_zero).
    # 3 also takes CAM 02, CAM 05 and CAM 06 as early clicks, with S behind them, for the routines in reflex.py only: the action mask
    # never offers them. The marker on the map moves at the click (#661) but the camera follows in the next loop (#664-#671). With S behind the click the
    # screen is on its way down by then (#97): no plushie (#997-#1002) sees the new camera on a raised screen. Without it the first raised frame still shows
    # the old one, and a plushie kills in it (until 2026-12-31 the new camera saved whoever aimed at CAM 02 during the rise; live that was death).
    early_clicks: int = 0
    # 1: Freddy's mask hides what its eyeholes don't show (constants.MASK_HIDDEN_OBS), as in the game. 2: the same, but the
    # figurine and Foxy's parts (obs 59, 60) keep showing what was last seen on the open desk: memory, not sight
    mask_blind: int = 0
    # one pointer for everything: the mask is flipped by gliding to its bar and the view turns only once the pointer is at the
    # edge, neither while it is busy with a click (needs mouse_travel_frames > 0)
    # 2: at the desk it rests just above that bar, so the mask costs one frame of travel instead of the whole way, except
    # while Nightmarionne shows up there
    mask_pointer: int = 0
    # CUDA sim only, training: shares of the rows with (no part, the static, static + pointer) of the three options above; the
    # rest has all of them. Empty: every row as the options say. Obs 92 (mask hides nothing) and 93 (0.5 no static, + 0.5 no
    # pointer cost), otherwise always 0, tell the rows apart; with the whole real view both are 0, as on the bridge.
    view_mix: Tuple[float, ...] = ()
    # CUDA sim only, training: share of the nights that start with the duct lure on the left crossing. Without a lure watching
    # Plushtrap is death, and without watching him the lure is worth little: neither is found from the other's absence.
    lure_share: float = 0.0
    # CUDA sim only, training: share of the nights on which the plushie of the first threat (or of the first two, half of them) is
    # already bought, as the public memory's latches say. Only then may the cameras be used all night, so only then can looks at
    # Foxy after 65 s pay, and only with the looks is a plushie worth its 20 coins: neither is found from the other's absence.
    plush_share: float = 0.0
    # FastCUDAUCNEnv / CohortEnv: the actor gets what can only be heard the way the ears deliver it (ucnrl/sim/hearing.py): late,
    # sometimes not at all. The critic keeps the truth
    hear_model: bool = False
    # ... and what can only be seen the way the eyes report it (ucnrl/sim/seeing.py): a few frames late, with gaps, sometimes wrong
    see_model: bool = False
    # FastCUDAUCNEnv / CohortEnv: Plushtrap is watched by a fixed routine through the action mask (ucnrl/sim/reflex.py)
    pt_reflex: bool = False
    # ... and sat out when he comes too late to be watched before the next plushie threat (XOR at 61 s or later). Needs pt_reflex,
    # memory v6 and early_clicks 3
    late_pause: bool = False
    # ... and Foxy is looked at once under his figurine between 50 and 64.4 s, before any of his parts is in the office (#1093). Needs
    # pt_reflex, memory v6 and early_clicks 3
    foxy_look: bool = False
    # ... and a routine that buys a Death Coin for Funtime Foxy after an opening that ended with too few coins (reflex.py);
    # 2: it also raises the screen for the coins that are missing
    fetch_coin: int = 0
    # ... every raise under Foxy's figurine before 63 s goes by CAM 05; zero-loop raises bring Bonnie's figurine back after it
    foxy_glimpse: bool = False
    foxy_flips: bool = False
    # CUDA sim only, training: reward per percent of power below the line that reaches 6 AM with 6 % left, as a potential (paid back
    # when the shortage shrinks or the night is lost)
    power_potential: float = 0.0
    # As in the game, for policies from 2026-12-25 on: the flashlight works and the view turns while the screen goes down, and CAM 02, 05, 06 and
    # 07 can be aimed at while it rises, like Reset Ventilation (early_clicks 3)
    flip_light: bool = False
    # What the game allows while the screen moves: Helpy can be clicked ("screen up?" = 0, #171), and S can be given in advance while it goes down. The
    # player's timer then presses it so that the game reads it in the second loop of the lowered screen, the first in which it sends Golden Freddy
    # away (#168-#170); at AI 76 he kills two loops later. For new policies only
    fall_acts: bool = False
    # CUDA sim only, training: chance per frame that the view jumps or Nightmarionne fades in without the player's doing, and the eyes report more
    # things that aren't there. The pointer's ways differ from the game's in more places than can be copied, and a network that has never seen the
    # results does nothing sensible with them (2026-12-26: 1 % wrong monitor steps here, 4.5 % in the real game)
    stir: float = 0.0
    cam_static: bool = False  # camera, vent and duct views can't be read until their static has cleared (constants.STATIC_*)
    foxy_cost: float = 0.0  # > 0: expected-threshold Foxy cost c (raw) replacing the -1/stage, dense and CAM 05 terms
    # Training: from stage 9 on Foxy kills on 1 raised frame in 10. That luck ends a third of the nights at 50/70 and tells the learner nothing. With this he
    # doesn't roll: the frame is reported (info death_cause -2) and the trainer counts everything behind it as 0.9 (train/ppo.py)
    foxy_soft: bool = False


class VectorizedUCNEnv:
    """Batched 60 FPS Ultimate Custom Night simulator on GPU or CPU.

    State is stored as contiguous `(N, ...)` tensors on `self.device`.
    Every `step(actions)` executes `frame_skip` exact 60 FPS Clickteam ticks,
    returning strictly observable `obs`, privileged critic state `priv_state`,
    invalid-action mask `action_mask`, `rewards`, `dones`, and episode `info`.
    """

    MON_FLIP_FRAMES: int = MON_FLIP_FRAMES  # 12-frame "Active 15" flip animations
    MASK_ANIM_FRAMES: int = MASK_ANIM_FRAMES

    def __init__(self, config: SimConfig, ai_levels: Optional[torch.Tensor] = None) -> None:
        self.cfg = config
        self.N = int(config.num_envs)
        self.device = torch.device(
            config.device if (config.device == "cpu" or torch.cuda.is_available()) else "cpu"
        )
        self.frame_skip = int(config.frame_skip)
        assert self.frame_skip >= 1, "frame_skip must be >= 1"

        self.rng = torch.Generator(device=self.device)
        self.rng.manual_seed(int(config.seed))

        # Per-env AI roster (N, 50) int32
        self.ai = torch.zeros((self.N, NUM_MAIN_CHARS), dtype=torch.int32, device=self.device)  # tonight's levels (Dee Dee can raise them)
        self.ai_base = torch.zeros((self.N, NUM_MAIN_CHARS), dtype=torch.int32, device=self.device)  # roster; every reset starts from it
        if ai_levels is not None:
            self.set_ai_levels(ai_levels)

        # Pre-allocated constant tensors on device
        self._vent_path_lens = torch.tensor(VENT_PATH_LENGTHS, dtype=torch.float32, device=self.device)
        self._vent_start_spd = torch.tensor(VENT_START_SPEEDS, dtype=torch.float32, device=self.device)
        self._vent_corner_spd = torch.tensor(VENT_CORNER_RESET_SPEEDS, dtype=torch.float32, device=self.device)
        self._vent_snare_aff = torch.tensor(VENT_SNARE_AFFECTED, dtype=torch.bool, device=self.device)
        self._vent_char_ids = torch.tensor(VENT_CHARS, dtype=torch.int64, device=self.device)

        self._duct_char_ids = torch.tensor(DUCT_CHARS, dtype=torch.int64, device=self.device)
        self._duct_intervals = torch.tensor(DUCT_INTERVAL_FRAMES, dtype=torch.int32, device=self.device)
        self._duct_lure_pct = torch.tensor(DUCT_LURE_PCT, dtype=torch.int32, device=self.device)
        self._duct_heater_frame = torch.tensor([False, False, False, True, True], dtype=torch.bool, device=self.device)
        self._duct_heater_100ms = torch.tensor([False, True, True, False, False], dtype=torch.bool, device=self.device)
        self._duct_off = torch.tensor(DUCT_OFF, dtype=torch.int64, device=self.device)
        self._duct_adj = torch.tensor(DUCT_ADJ, dtype=torch.int64, device=self.device)
        self._duct_lure_ok = torch.tensor(DUCT_LURE_OK, dtype=torch.bool, device=self.device)
        self._duct_prog = torch.tensor(DUCT_PROG, dtype=torch.float32, device=self.device)
        self._duct_lane = torch.tensor(DUCT_LANE, dtype=torch.int64, device=self.device)
        self._duct_show = torch.tensor(DUCT_SHOW_FRAMES, dtype=torch.int32, device=self.device)
        self._duct_start = torch.tensor(DUCT_START_NODES, dtype=torch.int64, device=self.device)
        self._vent_seg_end = torch.tensor(VENT_SEG_ENDS, dtype=torch.float32, device=self.device)
        self._vent_nseg = torch.tensor(VENT_NSEG, dtype=torch.int32, device=self.device)
        self._vent_def_path = torch.tensor(VENT_DEFAULT_PATHS, dtype=torch.int32, device=self.device)
        self._door_close_f = torch.tensor(DOOR_CLOSE_FRAMES, dtype=torch.int32, device=self.device)
        self._door_open_f = torch.tensor(DOOR_OPEN_FRAMES, dtype=torch.int32, device=self.device)
        self._deedee_chars = DEEDEE_CHARS

        self._plush_char_ids = torch.tensor(PLUSH_CHARS, dtype=torch.int64, device=self.device)
        self._guitar_cams = torch.tensor(GUITAR_CAMS, dtype=torch.int32, device=self.device)

        # Action head offsets for mask slicing
        self.action_head_dims = ACTION_HEAD_DIMS
        self.total_action_logits = TOTAL_ACTION_LOGITS
        self._head_offsets = []
        off = 0
        for d in ACTION_HEAD_DIMS:
            self._head_offsets.append((off, off + d))
            off += d

        # Allocate all state tensors and perform initial reset
        self._alloc_state()
        self.reset()

        # Infer exact observation and privileged state dims once
        obs0, priv0, mask0 = self.get_observations()
        self.obs_dim: int = int(obs0.shape[1])
        self.priv_dim: int = int(priv0.shape[1])
        self.mask_dim: int = int(mask0.shape[1])

    def set_ai_levels(self, ai_levels: torch.Tensor, env_mask: Optional[torch.Tensor] = None) -> None:
        """Set per-environment or broadcast (50,) AI levels (int 0..77+)."""
        t = torch.as_tensor(ai_levels, dtype=torch.int32, device=self.device)
        if t.ndim == 1:
            assert t.shape[0] == NUM_MAIN_CHARS
            if env_mask is None:
                self.ai[:] = t.unsqueeze(0)
            else:
                self.ai[env_mask] = t.unsqueeze(0)
        else:
            assert t.shape == (self.N, NUM_MAIN_CHARS)
            if env_mask is None:
                self.ai[:] = t
            else:
                self.ai[env_mask] = t[env_mask]
        if env_mask is None:
            self.ai_base[:] = self.ai
        else:
            self.ai_base[env_mask] = self.ai[env_mask]

    def _alloc_state(self) -> None:
        N, dev = self.N, self.device
        f32, i32, b = torch.float32, torch.int32, torch.bool

        # Core universal state
        self.frame = torch.zeros(N, dtype=i32, device=dev)
        self.done = torch.zeros(N, dtype=b, device=dev)
        self.won = torch.zeros(N, dtype=b, device=dev)
        self.death_cause = torch.full((N,), DEATH_NONE, dtype=i32, device=dev)

        self.power = torch.full((N,), 10100.0, dtype=f32, device=dev)
        self.power_acc = torch.zeros(N, dtype=f32, device=dev)  # 0.12s = 7.2 frames accumulator
        self.power_out = torch.zeros(N, dtype=b, device=dev)
        self.power_out_timer = torch.zeros(N, dtype=i32, device=dev)
        self.pout_lowered = torch.zeros(N, dtype=b, device=dev)  # power out lowered the monitor once (#1121)

        self.temp = torch.full((N,), 60.0, dtype=f32, device=dev)
        self.temp_acc = torch.zeros(N, dtype=f32, device=dev)
        self.heater_acc = torch.zeros(N, dtype=f32, device=dev)

        self.vent = torch.full((N,), 500.0, dtype=f32, device=dev)
        self.vent_force_timer = torch.zeros(N, dtype=i32, device=dev)
        self.vent_retry_timer = torch.zeros(N, dtype=i32, device=dev)

        self.noise = torch.zeros(N, dtype=i32, device=dev)
        self.usage = torch.zeros(N, dtype=i32, device=dev)

        # Office & monitor controls
        self.left_door = torch.zeros(N, dtype=b, device=dev)
        self.right_door = torch.zeros(N, dtype=b, device=dev)
        self.front_vent = torch.zeros(N, dtype=b, device=dev)
        self.side_vent = torch.zeros(N, dtype=b, device=dev)
        self.fan = torch.ones(N, dtype=b, device=dev)  # Fan starts ON in UCN!
        # Door / vent toggle state machines (#31-#67): 0 open, 1 closing, 2 closed, 3 opening; "closed" = 1 or 2
        self.door_st = torch.zeros((N, 4), dtype=i32, device=dev)
        self.door_t = torch.zeros((N, 4), dtype=i32, device=dev)
        self.tool = torch.zeros(N, dtype=i32, device=dev)
        self.tool_cd = torch.zeros(N, dtype=i32, device=dev)
        self.mask_target = torch.zeros(N, dtype=b, device=dev)
        self.mask_anim = torch.zeros(N, dtype=i32, device=dev)  # 0..MASK_ANIM_FRAMES
        self.mask_go = torch.zeros(N, dtype=i32, device=dev)  # frames until the pointer reaches the mask bar
        # where the pointer is between the rest position (0) and the left (-) / right (+) edge, in frames of travel
        self.look_pos = torch.zeros(N, dtype=i32, device=dev)
        self.flashlight = torch.zeros(N, dtype=b, device=dev)
        self.put_down = torch.zeros(N, dtype=b, device=dev)  # something lowers the screen in the next loop (#101)
        self.look_dir = torch.zeros(N, dtype=i32, device=dev)  # 0=center, 1=left, 2=right
        self.scroll = torch.zeros(N, dtype=f32, device=dev)  # office pan, game px 0..580
        self.pan_lock_t = torch.full((N,), PAN_LOCK_FRAMES, dtype=i32, device=dev)  # fade-in lock (#24/#25)
        vr = torch.tensor([r[1:] for r in OFFICE_VIS_RANGES], dtype=f32, device=dev)
        self._offv_x0, self._offv_x1, self._offv_k = vr[:, 0], vr[:, 1], vr[:, 2]
        offv_slot = [r[0] for r in OFFICE_VIS_RANGES]
        self._offv_slots = sorted(set(offv_slot))
        self._offv_group = torch.zeros((len(offv_slot), len(self._offv_slots)), dtype=f32, device=dev)
        for j, sl in enumerate(offv_slot):
            self._offv_group[j, self._offv_slots.index(sl)] = 1.0
        self._wet_x0 = torch.tensor([r[0] for r in WET_SIGN_RANGES], dtype=f32, device=dev)
        self._wet_x1 = torch.tensor([r[1] for r in WET_SIGN_RANGES], dtype=f32, device=dev)
        fp = torch.tensor(FOXY_PART_RANGES, dtype=f32, device=dev)
        self._foxy_part_x0, self._foxy_part_x1, self._foxy_part_k = fp[:, 0], fp[:, 1], fp[:, 2]
        self._freddle_x0 = torch.tensor(FREDDLE_X0, dtype=f32, device=dev)
        self._mask_fr = torch.tensor(MASK_FREDDLE_SCROLL, dtype=f32, device=dev)
        cr = torch.tensor(OFFICE_CLICK_RANGES, dtype=f32, device=dev)
        self._offc_x0, self._offc_x1, self._offc_k = cr[:, 0], cr[:, 1], cr[:, 2]
        self.cursor_zone = torch.full((N,), 5, dtype=i32, device=dev)  # 5=safe left-mid zone
        self._nm_covers = torch.zeros((400, 4), dtype=torch.long, device=dev)  # by last_mouse_target
        for target, bits in NM_COVERS.items():
            self._nm_covers[target] = torch.tensor(bits, device=dev)
        self.mouse_cd = torch.zeros(N, dtype=i32, device=dev)
        self.last_mouse_target = torch.full((N,), -1, dtype=i32, device=dev)
        self.mouse_pend = torch.full((N,), -1, dtype=i32, device=dev)  # click that lands when the glide ends
        self.mouse_pend_view = torch.full((N,), -1, dtype=i32, device=dev)  # system view when that glide started
        self._landed = torch.full((N,), -1, dtype=i32, device=dev)  # monitor click that took effect this step

        self.mon_state = torch.zeros(N, dtype=i32, device=dev)
        self.mon_timer = torch.zeros(N, dtype=i32, device=dev)
        self.lower_next = torch.zeros(N, dtype=b, device=dev)
        self.lower_early = torch.zeros(N, dtype=b, device=dev)  # with lower_next: S goes out as the flip-up ends
        self.raise_next = torch.zeros(N, dtype=b, device=dev)  # S given while the screen goes down (SimConfig.fall_acts)
        self.cam_next = torch.full((N,), -1, dtype=i32, device=dev)  # camera clicked with S right behind it: selected as the screen falls
        self.fd_hook = torch.zeros(N, dtype=b, device=dev)  # a flip-down started -> run its hooks this tick
        self.sys_view = torch.zeros(N, dtype=i32, device=dev)
        self.cam_id = torch.zeros(N, dtype=i32, device=dev)  # Starts on CAM 01

        self.wet_floor_side = torch.zeros(N, dtype=i32, device=dev)  # 0=left, 1=right
        self.vent_snare = torch.full((N,), -1, dtype=i32, device=dev)  # 0,1,2 path, -1 = none set yet (#576-#584)
        self.duct_lure_side = torch.zeros(N, dtype=i32, device=dev)  # 0=L, 1=R
        self.duct_lure_placed = torch.zeros(N, dtype=b, device=dev)
        self.duct_closed_side = torch.ones(N, dtype=i32, device=dev)  # default right closed (0=L,1=R)

        # Economy & Death Coin
        self.faz_coins = torch.zeros(N, dtype=i32, device=dev)
        self.cam_coins = torch.zeros(N, dtype=i32, device=dev)
        self.has_death_coin = torch.zeros(N, dtype=b, device=dev)
        self.death_coin_used = torch.zeros(N, dtype=b, device=dev)
        # Per-character permanently deleted flag (Death Coin)
        self.deleted = torch.zeros((N, NUM_MAIN_CHARS), dtype=b, device=dev)

        # ---- Per-character state tensors ----
        # 0: Freddy Fazbear
        self.freddy_prog = torch.zeros(N, dtype=f32, device=dev)
        self.freddy_door_t = torch.zeros(N, dtype=i32, device=dev)

        # 1 & 3: Bonnie & Foxy
        self.figurine_foxy = torch.zeros(N, dtype=b, device=dev)  # starts Bonnie (or Foxy)
        self.figurine_primed = torch.zeros(N, dtype=b, device=dev)
        self.bonnie_scramble_t = torch.zeros(N, dtype=i32, device=dev)
        self.foxy_prog = torch.zeros(N, dtype=f32, device=dev)
        self.foxy_stage = torch.zeros(N, dtype=i32, device=dev)  # 0..10 (10 = kill)
        self.foxy_parts = torch.zeros(N, dtype=i32, device=dev)  # office parts revealed (#1103-#1107)
        self.foxy_h = torch.zeros(N, dtype=i32, device=dev)  # 0..3

        # 2: Chica
        self.chica_stage = torch.zeros(N, dtype=i32, device=dev)  # 0=happy, 1=silent, 2=angry

        # 4: Toy Freddy
        self.tf_mrhugs_door = torch.full((N,), -1, dtype=i32, device=dev)  # -1 (unset), 0, 1, 2
        self.tf_closed_door = torch.full((N,), -1, dtype=i32, device=dev)  # -1 (unset), 0, 1, 2
        self.tf_open_t = torch.zeros(N, dtype=i32, device=dev)
        self.tf_gameover = torch.zeros(N, dtype=b, device=dev)

        # 5 & 6: Toy Bonnie (0) & Toy Chica (1)
        self.tbc_active = torch.zeros((N, 2), dtype=b, device=dev)
        self.tbc_timer = torch.zeros((N, 2), dtype=i32, device=dev)
        self.tbc_leave = torch.zeros((N, 2), dtype=i32, device=dev)

        # 7, 10, 14, 30, 45: Vent Crawlers (N, 5)
        self.vent_pos = torch.zeros((N, 5), dtype=f32, device=dev)
        self.vent_speed = torch.zeros((N, 5), dtype=f32, device=dev)
        self.vent_path = torch.zeros((N, 5), dtype=i32, device=dev)  # 0=short, 1=mid, 2=long, 3=Ennard/Molten
        self.vent_seg = torch.zeros((N, 5), dtype=i32, device=dev)  # current path segment (node index)
        self.vent_wait = torch.zeros((N, 5), dtype=i32, device=dev)
        self.vent_snare_t = torch.zeros((N, 5), dtype=i32, device=dev)
        self.vent_door_t = torch.zeros((N, 5), dtype=i32, device=dev)
        self.mangle_in_office = torch.zeros(N, dtype=b, device=dev)
        self.wchica_jammed = torch.zeros(N, dtype=b, device=dev)
        self.ennard_vis_t = torch.zeros(N, dtype=i32, device=dev)
        self.ennard_squeak = torch.zeros(N, dtype=b, device=dev)
        self.molten_laugh = torch.zeros(N, dtype=b, device=dev)

        # 8 & 9: BB (0) & JJ (1)
        self.bbjj_active = torch.zeros((N, 2), dtype=b, device=dev)
        self.bbjj_timer = torch.zeros((N, 2), dtype=i32, device=dev)
        self.bbjj_door_t = torch.zeros((N, 2), dtype=i32, device=dev)
        self.bb_disable_t = torch.zeros(N, dtype=i32, device=dev)
        self.jj_disable_t = torch.zeros(N, dtype=i32, device=dev)

        # 11: Withered Bonnie
        self.wbonnie_active = torch.zeros(N, dtype=b, device=dev)
        self.wbonnie_timer = torch.zeros(N, dtype=i32, device=dev)
        self.wbonnie_mask_t = torch.zeros(N, dtype=i32, device=dev)

        # 12: Marionette (Puppet)
        self.music_box = torch.full((N,), 100.0, dtype=f32, device=dev)
        self.puppet_out = torch.zeros(N, dtype=b, device=dev)
        self.puppet_cam_t = torch.zeros(N, dtype=i32, device=dev)

        # 13: Golden Freddy
        self.gf_active = torch.zeros(N, dtype=b, device=dev)
        self.gf_timer = torch.zeros(N, dtype=i32, device=dev)  # counts DOWN; kills at 1 (#168)
        self.gf_f = torch.zeros(N, dtype=b, device=dev)  # "F": set while counting down, enables the dispel (#162-#168)

        # 15, 16, 17: Phantoms
        self.pmangle_cam = torch.zeros(N, dtype=b, device=dev)
        self.pmangle_stare_t = torch.zeros(N, dtype=i32, device=dev)
        self.pmangle_office_t = torch.zeros(N, dtype=i32, device=dev)

        self.pfreddy_val = torch.full((N,), 255.0, dtype=f32, device=dev)
        self.pfreddy_js_t = torch.zeros(N, dtype=i32, device=dev)

        self.pbb_cam = torch.zeros(N, dtype=b, device=dev)
        self.pbb_stare_t = torch.zeros(N, dtype=i32, device=dev)
        self.pbb_js_t = torch.zeros(N, dtype=i32, device=dev)  # blind blackout frames!
        self.pbb_hide_t = torch.zeros(N, dtype=i32, device=dev)  # he can't come while his scare fades (#736)

        # 18: Nightmare Freddy
        self.freddles = torch.zeros(N, dtype=i32, device=dev)
        self.nfreddy_cam_acc = torch.zeros(N, dtype=i32, device=dev)

        # 19, 23, 27: Plushie Trio (N, 3)
        self.plush_bought = torch.zeros((N, 3), dtype=b, device=dev)
        self.plush_spawn_hour = torch.zeros((N, 3), dtype=i32, device=dev)  # perm of {1, 3, 5}
        self.plush_active = torch.zeros((N, 3), dtype=b, device=dev)
        self.plush_grace = torch.zeros((N, 3), dtype=i32, device=dev)  # 1200 frames = 20s
        # "current threat" shown on CAM 02 (#681-#684): 0 none, 1 N. Bonnie, 2 Circus Baby, 3 N. Mangle
        self.plush_current = torch.zeros(N, dtype=i32, device=dev)
        self._plush_game_id = torch.tensor([1, 3, 2], dtype=i32, device=dev)  # per plushie index

        # 20 & 21: Nightmare Fredbear (0=left) & Nightmare (1=right)
        self.nfbnm_active = torch.zeros((N, 2), dtype=b, device=dev)
        self.nfbnm_timer = torch.zeros((N, 2), dtype=i32, device=dev)
        self.nfbnm_door_t = torch.zeros((N, 2), dtype=i32, device=dev)

        # 22: Jack-O-Chica
        self.joc_prog = torch.zeros(N, dtype=f32, device=dev)

        # 24: Nightmarionne
        self.nm_zone = torch.full((N,), 6, dtype=i32, device=dev)  # 1..6
        self.nm_vis = torch.full((N,), 255.0, dtype=f32, device=dev)  # 255=invisible, 0=kill
        self.desk_seen = torch.zeros((N, 2), dtype=f32, device=dev)  # mask_blind 2: obs 59 / 60 as last seen on the open desk
        # frames left on every countdown of the game's "Every" events (constants.EVERY_EVENTS)
        self.ev = {name: torch.full((N, k) if k > 1 else (N,), frames, dtype=i32, device=dev) for name, (frames, k) in EVERY_EVENTS.items()}
        self.nm_away_t = torch.zeros(N, dtype=i32, device=dev)  # frames until the pointer returns above the mask bar

        # 25: Nightmare BB
        self.nbb_standing = torch.zeros(N, dtype=b, device=dev)
        self.nbb_f = torch.zeros(N, dtype=b, device=dev)  # set on every raise, cleared by laying him down (#412)

        # 26: Old Man Consequences (OMC)
        self.omc_active = torch.zeros(N, dtype=b, device=dev)
        self.omc_timer = torch.zeros(N, dtype=i32, device=dev)
        self.omc_lock_t = torch.zeros(N, dtype=i32, device=dev)

        # 28: Ballora
        self.st_c1 = torch.zeros(N, dtype=i32, device=dev)  # what CAM 01 / 03 last burst into static for (0 = not on it)
        self.st_c3 = torch.zeros(N, dtype=i32, device=dev)
        self.static_a = torch.full((N,), 255, dtype=i32, device=dev)  # camera static's alpha: 0 opaque .. 255 clear
        self.ballora_active = torch.zeros(N, dtype=b, device=dev)
        self.ballora_side = torch.zeros(N, dtype=i32, device=dev)  # 0=left, 1=right
        self.ballora_timer = torch.zeros(N, dtype=i32, device=dev)  # 0..170

        # 29: Funtime Foxy
        self.ftfoxy_show_hour = torch.ones(N, dtype=i32, device=dev)  # 1..6
        self.ftfoxy_missed = torch.zeros(N, dtype=b, device=dev)

        # 31: Trash and the Gang
        self.cando_cam = torch.full((N,), -1, dtype=i32, device=dev)
        self.crate_active = torch.zeros(N, dtype=b, device=dev)
        self.crate_js_t = torch.zeros(N, dtype=i32, device=dev)

        # 32: Helpy
        self.helpy_active = torch.zeros(N, dtype=b, device=dev)
        self.helpy_timer = torch.zeros(N, dtype=i32, device=dev)
        self.helpy_horn_t = torch.zeros(N, dtype=i32, device=dev)

        # 33..37: Ducts (Mediocre Melodies) (N, 5): node in the 40-node duct graph (constants.DUCT_*)
        self.duct_node = torch.zeros((N, 5), dtype=torch.int64, device=dev)
        self.duct_b = torch.zeros((N, 5), dtype=i32, device=dev)  # viewing frames the icon stays drawn after a move
        self.duct_shown = torch.zeros((N, 5), dtype=b, device=dev)
        self.duct_step_acc = torch.zeros((N, 5), dtype=i32, device=dev)

        # 38: Rockstar Freddy
        self.rf_armed = torch.zeros(N, dtype=b, device=dev)
        self.rf_active = torch.zeros(N, dtype=b, device=dev)
        self.rf_timer = torch.zeros(N, dtype=i32, device=dev)
        self.rf_heater_t = torch.zeros(N, dtype=i32, device=dev)

        # 39: Rockstar Bonnie
        self.rb_active = torch.zeros(N, dtype=b, device=dev)
        self.rb_guitar_cam = torch.zeros(N, dtype=i32, device=dev)
        self.rb_timer = torch.zeros(N, dtype=i32, device=dev)

        # 40: Rockstar Chica
        self.rc_cam_down_t = torch.zeros(N, dtype=i32, device=dev)
        self.rc_active = torch.zeros(N, dtype=b, device=dev)
        self.rc_side = torch.zeros(N, dtype=i32, device=dev)  # 0=L, 1=R
        self.rc_timer = torch.zeros(N, dtype=i32, device=dev)

        # 41: Rockstar Foxy
        self.rfoxy_parrot = torch.zeros(N, dtype=b, device=dev)
        self.rfoxy_parrot_t = torch.zeros(N, dtype=i32, device=dev)

        # 42: Music Man
        self.mm_irrit = torch.zeros(N, dtype=f32, device=dev)
        self.mm_20ms_acc = torch.zeros(N, dtype=f32, device=dev)

        # 43: El Chip
        self.elchip_timer = torch.zeros(N, dtype=i32, device=dev)

        # 44: Funtime Chica
        self.ftchica_timer = torch.zeros(N, dtype=i32, device=dev)
        self.ftc_blind_t = torch.zeros(N, dtype=i32, device=dev)  # camera-flash overlay >50% opaque (#810-#834)

        # 46: Scrap Baby
        self.sbaby_stage = torch.zeros(N, dtype=i32, device=dev)  # game states 0..4 (#1008-#1017)
        self.sbaby_seen = torch.zeros(N, dtype=b, device=dev)    # unused (kept for API compatibility)
        self.sbaby_done = torch.zeros(N, dtype=b, device=dev)    # shocked away for the night (#1019)

        # 47: Afton (Scraptrap) — attacks AT MOST ONCE per night!
        self.afton_used = torch.zeros(N, dtype=b, device=dev)
        self.afton_active = torch.zeros(N, dtype=b, device=dev)
        self.afton_timer = torch.zeros(N, dtype=i32, device=dev)  # counts down to 1!

        # 48: Lefty
        self.lefty_irrit = torch.zeros(N, dtype=f32, device=dev)

        # 49: Phone Guy
        self.phone_mute_t = torch.zeros(N, dtype=i32, device=dev)
        self.phone_calling = torch.zeros(N, dtype=b, device=dev)
        self.phone_call_t = torch.zeros(N, dtype=i32, device=dev)
        self.phone_total_t = torch.zeros(N, dtype=i32, device=dev)

        # 50..55: XOR & Secret Characters
        self.xor_primed = torch.zeros(N, dtype=b, device=dev)
        self.xor_spawned = torch.zeros(N, dtype=b, device=dev)
        self.xor_spawn_frame = torch.full((N,), -1, dtype=i32, device=dev)
        self.xor_cue_t = torch.zeros(N, dtype=i32, device=dev)

        self.rxq_primed = torch.zeros(N, dtype=b, device=dev)
        self.rxq_used = torch.zeros(N, dtype=b, device=dev)
        self.rxq_dark_t = torch.zeros(N, dtype=i32, device=dev)
        self.rxq_wait_t = torch.zeros(N, dtype=i32, device=dev)
        self.dd_visits = torch.zeros(N, dtype=i32, device=dev)  # Dee Dee visits left tonight

        self.plushtrap_active = torch.zeros(N, dtype=b, device=dev)
        self.plushtrap_banished = torch.zeros(N, dtype=b, device=dev)
        self.plushtrap_limit = torch.full((N,), 950, dtype=i32, device=dev)
        self.pt_c6_seen = torch.zeros(N, dtype=b, device=dev)       # training-aid milestones (cuda_sim.cu parity)
        self.plush_c2_seen = torch.zeros(N, dtype=b, device=dev)
        self.coins_shaped = torch.zeros(N, dtype=i32, device=dev)
        self.dc_c7_seen = torch.zeros(N, dtype=b, device=dev)
        self.dc_c6_seen = torch.zeros(N, dtype=b, device=dev)
        self.plushtrap_prog = torch.zeros(N, dtype=i32, device=dev)
        self.plushtrap_watched = torch.zeros(N, dtype=i32, device=dev)
        self.plushtrap_rand_f = torch.zeros(N, dtype=i32, device=dev)

        self.nchica_active = torch.zeros(N, dtype=b, device=dev)
        self.nchica_banished = torch.zeros(N, dtype=b, device=dev)
        self.nchica_beak = torch.full((N,), -710.0, dtype=f32, device=dev)

        self.bonnet_enabled = torch.zeros(N, dtype=b, device=dev)
        self.bonnet_active = torch.zeros(N, dtype=b, device=dev)
        self.bonnet_timer = torch.zeros(N, dtype=i32, device=dev)
        self.bonnet_cd = torch.zeros(N, dtype=i32, device=dev)

        self.minireena_primed = torch.zeros(N, dtype=b, device=dev)
        self.minireena_active = torch.zeros(N, dtype=b, device=dev)
        self.minireena_done = torch.zeros(N, dtype=b, device=dev)
        self.minireena_timer = torch.zeros(N, dtype=i32, device=dev)

        self.lolbit_enabled = torch.zeros(N, dtype=b, device=dev)
        self.lolbit_active = torch.zeros(N, dtype=b, device=dev)
        self.lolbit_timer = torch.zeros(N, dtype=i32, device=dev)
        self.lolbit_done = torch.zeros(N, dtype=b, device=dev)

        # Input latency (fixed or drawn per night)
        self._delay: Optional[ActionDelay] = None
        if max(self.cfg.action_delay_frames, self.cfg.action_delay_max) > 0:
            self._delay = ActionDelay(
                N, len(ACTION_HEAD_DIMS), self.cfg.action_delay_frames, self.cfg.action_delay_max, dev, self.cfg.seed
            )

        # Shaping accumulator per step
        self._step_shaping = torch.zeros(N, dtype=f32, device=dev)

    def _rand_int(self, high: int, shape: Tuple[int, ...]) -> torch.Tensor:
        return torch.randint(0, high, shape, generator=self.rng, device=self.device, dtype=torch.int32)

    def _rand_float(self, shape: Tuple[int, ...]) -> torch.Tensor:
        return torch.rand(shape, generator=self.rng, device=self.device, dtype=torch.float32)

    @torch.no_grad()
    def reset(self, env_mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Reset all environments (or subset selected by boolean `env_mask`)."""
        if env_mask is None:
            idx = slice(None)
            n = self.N
        else:
            if not env_mask.any():
                return self.get_observations()
            idx = env_mask
            n = int(env_mask.sum().item())

        dev = self.device
        self.ai[idx] = self.ai_base[idx]  # undo last night's Dee Dee boosts
        self.frame[idx] = 0
        self.done[idx] = False
        self.won[idx] = False
        self.death_cause[idx] = DEATH_NONE

        self.power[idx] = 10100.0
        self.power_acc[idx] = 0.0
        self.power_out[idx] = False
        self.power_out_timer[idx] = 0
        self.pout_lowered[idx] = False

        self.temp[idx] = 60.0
        self.temp_acc[idx] = 0.0
        self.heater_acc[idx] = 0.0

        self.vent[idx] = 500.0
        self.vent_force_timer[idx] = 0
        self.vent_retry_timer[idx] = 0

        self.noise[idx] = 1
        self.usage[idx] = 1

        self.left_door[idx] = False
        self.right_door[idx] = False
        self.front_vent[idx] = False
        self.side_vent[idx] = False
        self.fan[idx] = True
        self.door_st[idx] = 0
        self.door_t[idx] = 0
        self.tool[idx] = TOOL_NONE
        self.tool_cd[idx] = 0
        self.mask_target[idx] = False
        self.mask_anim[idx] = 0
        self.mask_go[idx] = 0
        self.look_pos[idx] = 0
        self.flashlight[idx] = False
        self.put_down[idx] = False
        self.look_dir[idx] = 0
        self.scroll[idx] = 0.0  # nights start fully left ("Active 2".X = 960)
        self.pan_lock_t[idx] = PAN_LOCK_FRAMES
        self.cursor_zone[idx] = 5
        self.mouse_cd[idx] = 0
        self.last_mouse_target[idx] = -1
        self.mouse_pend[idx] = -1
        self.mouse_pend_view[idx] = -1

        self.mon_state[idx] = MON_DOWN
        self.mon_timer[idx] = 0
        self.lower_next[idx] = self.raise_next[idx] = False
        self.cam_next[idx] = -1
        self.fd_hook[idx] = False
        self.sys_view[idx] = SYS_CAMS
        self.cam_id[idx] = CAM_01_LEFT_HALL

        self.wet_floor_side[idx] = 0
        self.vent_snare[idx] = -1
        self.duct_lure_side[idx] = 0
        self.duct_lure_placed[idx] = False
        self.duct_closed_side[idx] = 1

        self.faz_coins[idx] = int(self.cfg.init_coins)
        self.cam_coins[idx] = 0
        self.has_death_coin[idx] = bool(self.cfg.init_has_dc)
        self.death_coin_used[idx] = False
        self.deleted[idx] = False

        # Freddy
        self.freddy_prog[idx] = 0.0
        self.freddy_door_t[idx] = 0

        # Bonnie / Foxy — Foxy owns the figurine if only Foxy is active, random owner when both are (#1086/#1087)
        ai_sub = self.ai[idx]
        fig_coin = self._rand_int(2, (n,)) == 1
        self.figurine_foxy[idx] = (ai_sub[:, CHAR_FOXY] > 0) & ((ai_sub[:, CHAR_BONNIE] == 0) | fig_coin)
        self.figurine_primed[idx] = False
        self.bonnie_scramble_t[idx] = 0
        self.foxy_prog[idx] = 0.0
        self.foxy_stage[idx] = 0
        self.foxy_parts[idx] = 0
        self.foxy_h[idx] = 0

        # Chica
        self.chica_stage[idx] = 0

        # Toy Freddy (#855): Mr. Hugs stands somewhere and no door is closed, so his time runs from the first frame
        self.tf_mrhugs_door[idx] = self._rand_int(3, (n,)).to(self.tf_mrhugs_door.dtype)
        self.tf_closed_door[idx] = -1
        self.tf_open_t[idx] = 0
        self.tf_gameover[idx] = False

        # Toy Bonnie & Toy Chica
        self.tbc_active[idx] = False
        self.tbc_timer[idx] = 0
        self.tbc_leave[idx] = 0

        # Vents (Mangle, W.Chica, Springtrap, Ennard, Molten Freddy)
        self.vent_pos[idx] = 0.0
        self.vent_speed[idx] = self._vent_start_spd.unsqueeze(0).expand(n, 5)
        vp = self._vent_def_path.unsqueeze(0).repeat(n, 1)  # W.Chica/Springtrap path 2, Ennard/Molten path 3
        vp[:, 0] = self._rand_int(3, (n,))  # Mangle random path
        self.vent_path[idx] = vp
        self.vent_seg[idx] = 0
        self.vent_wait[idx] = 0
        self.vent_snare_t[idx] = 0
        self.vent_door_t[idx] = 0
        self.mangle_in_office[idx] = False
        self.wchica_jammed[idx] = False
        self.ennard_vis_t[idx] = 0
        self.ennard_squeak[idx] = False
        self.molten_laugh[idx] = False

        # BB & JJ
        self.bbjj_active[idx] = False
        self.bbjj_timer[idx] = 0
        self.bbjj_door_t[idx] = 0
        self.bb_disable_t[idx] = 0
        self.jj_disable_t[idx] = 0

        # Withered Bonnie
        self.wbonnie_active[idx] = False
        self.wbonnie_timer[idx] = 0
        self.wbonnie_mask_t[idx] = 0

        # Marionette
        self.music_box[idx] = 100.0
        self.puppet_out[idx] = False
        self.puppet_cam_t[idx] = 0

        # Golden Freddy
        self.gf_active[idx] = False
        self.gf_timer[idx] = 0
        self.gf_f[idx] = False

        # Phantoms
        self.pmangle_cam[idx] = False
        self.pmangle_stare_t[idx] = 0
        self.pmangle_office_t[idx] = 0
        self.pfreddy_val[idx] = 255.0
        self.pfreddy_js_t[idx] = 0
        self.pbb_cam[idx] = False
        self.pbb_stare_t[idx] = 0
        self.pbb_js_t[idx] = 0
        self.pbb_hide_t[idx] = 0

        # Nightmare Freddy
        self.freddles[idx] = 0
        self.nfreddy_cam_acc[idx] = 0

        # Plushie Trio — random permutation of hours {1, 3, 5} (or {3, 4, 5} on curriculum bridge stages)
        if int(self.cfg.plush_min_hour) >= 3:
            perms = torch.tensor(
                [[3, 4, 5], [3, 5, 4], [4, 3, 5], [4, 5, 3], [5, 3, 4], [5, 4, 3]],
                dtype=torch.int32,
                device=dev,
            )
        else:
            perms = torch.tensor(
                [[1, 3, 5], [1, 5, 3], [3, 1, 5], [3, 5, 1], [5, 1, 3], [5, 3, 1]],
                dtype=torch.int32,
                device=dev,
            )
        pidx = self._rand_int(6, (n,))
        self.plush_bought[idx] = False
        self.plush_spawn_hour[idx] = perms[pidx]
        self.plush_active[idx] = False
        self.plush_grace[idx] = 0
        self.plush_current[idx] = 0

        # NFB & Nightmare
        self.nfbnm_active[idx] = False
        self.nfbnm_timer[idx] = 0
        self.nfbnm_door_t[idx] = 0

        # Jack-O-Chica
        self.joc_prog[idx] = 0.0

        # Nightmarionne
        self.nm_zone[idx] = self._rand_int(6, (n,)) + 1
        self.nm_vis[idx] = 255.0
        self.nm_away_t[idx] = 0
        for name, (frames, _) in EVERY_EVENTS.items():
            self.ev[name][idx] = frames
        self.desk_seen[idx] = 0.0

        # Nightmare BB
        self.nbb_standing[idx] = False
        self.nbb_f[idx] = False

        # OMC
        self.omc_active[idx] = False
        self.omc_timer[idx] = 0
        self.omc_lock_t[idx] = 0

        # Ballora
        self.static_a[idx] = 255
        self.st_c1[idx] = 0
        self.st_c3[idx] = 0
        self.ballora_active[idx] = False
        self.ballora_side[idx] = 0
        self.ballora_timer[idx] = 0

        # Funtime Foxy — initial showtime randomized 1..3 AM
        self.ftfoxy_show_hour[idx] = self._rand_int(3, (n,)) + 1
        self.ftfoxy_missed[idx] = False

        # Trash Gang
        self.cando_cam[idx] = -1
        self.crate_active[idx] = False
        self.crate_js_t[idx] = 0

        # Helpy
        self.helpy_active[idx] = False
        self.helpy_timer[idx] = 0
        self.helpy_horn_t[idx] = 0

        # Ducts: Frog/Pigpatch start top-left, Hippo/Nedd/Orville top-right
        self.duct_node[idx] = self._duct_start.unsqueeze(0).expand(n, 5)
        self.duct_b[idx] = 0
        self.duct_shown[idx] = False
        self.duct_step_acc[idx] = 0

        # Rockstars
        self.rf_armed[idx] = False
        self.rf_active[idx] = False
        self.rf_timer[idx] = 0
        self.rf_heater_t[idx] = 0

        self.rb_active[idx] = False
        self.rb_guitar_cam[idx] = 0
        self.rb_timer[idx] = 0

        self.rc_cam_down_t[idx] = 0
        self.rc_active[idx] = False
        self.rc_side[idx] = 0
        self.rc_timer[idx] = 0

        self.rfoxy_parrot[idx] = False
        self.rfoxy_parrot_t[idx] = 0

        # Music Man, El Chip, Funtime Chica, Scrap Baby, Afton, Lefty, Phone Guy
        self.mm_irrit[idx] = 0.0
        self.mm_20ms_acc[idx] = 0.0
        self.elchip_timer[idx] = 0
        self.ftchica_timer[idx] = 0
        self.ftc_blind_t[idx] = 0
        self.sbaby_stage[idx] = 0
        self.sbaby_seen[idx] = False
        self.sbaby_done[idx] = False
        self.afton_used[idx] = False
        self.afton_active[idx] = False
        self.afton_timer[idx] = 0
        self.lefty_irrit[idx] = 0.0
        self.phone_mute_t[idx] = 0
        self.phone_calling[idx] = False
        self.phone_call_t[idx] = 0
        self.phone_total_t[idx] = 0

        # XOR: guaranteed (primed) at exactly 10,000 points (#1316 of the unlocked game, #1306 of the Steam one), so never above 50/20
        total_points = ai_sub.sum(dim=1) * 10
        xor_on = (total_points == 10000) if self.cfg.enable_xor else torch.zeros(n, dtype=torch.bool, device=dev)
        if self.cfg.force_xor:
            xor_on = torch.ones(n, dtype=torch.bool, device=dev)
        self.xor_primed[idx] = xor_on
        self.xor_spawned[idx] = False
        self.xor_spawn_frame[idx] = -1
        self.xor_cue_t[idx] = 0

        self.rxq_primed[idx] = False
        self.rxq_used[idx] = False
        self.rxq_dark_t[idx] = 0
        self.rxq_wait_t[idx] = 0
        # Dee Dee: Binomial(4, 1/10) visits (#1280); off on XOR nights (#1308)
        dd = (self._rand_int(10, (n, 4)) == 9).sum(dim=1).to(torch.int32)
        self.dd_visits[idx] = torch.where(xor_on, 0, dd)

        self.plushtrap_active[idx] = False
        self.plushtrap_banished[idx] = False
        self.plushtrap_limit[idx] = 700 + self._rand_int(500, (n,))
        self.pt_c6_seen[idx] = False
        self.plush_c2_seen[idx] = False
        self.coins_shaped[idx] = int(self.cfg.init_coins)
        self.dc_c7_seen[idx] = False
        self.dc_c6_seen[idx] = False
        self.plushtrap_prog[idx] = 0
        self.plushtrap_watched[idx] = 0
        self.plushtrap_rand_f[idx] = 0

        self.nchica_active[idx] = False
        self.nchica_banished[idx] = False
        self.nchica_beak[idx] = -710.0

        self.bonnet_enabled[idx] = False
        self.bonnet_active[idx] = False
        self.bonnet_timer[idx] = 0
        self.bonnet_cd[idx] = 0

        self.minireena_primed[idx] = False
        self.minireena_active[idx] = False
        self.minireena_done[idx] = False
        self.minireena_timer[idx] = 0

        self.lolbit_enabled[idx] = False
        self.lolbit_active[idx] = False
        self.lolbit_timer[idx] = 0
        self.lolbit_done[idx] = False

        if self._delay is not None:
            self._delay.reset_rows(idx)

        return self.get_observations()

    def _effective_ai(self, char_id: int) -> torch.Tensor:
        """Return AI level (0 if deleted by Death Coin)."""
        return torch.where(self.deleted[:, char_id], 0, self.ai[:, char_id])

    def _kill(self, mask: torch.Tensor, cause: int) -> None:
        """Apply lethal kill to alive environments matching `mask`."""
        newly_dead = mask & (~self.done)
        if newly_dead.any():
            self.done |= newly_dead
            self.won &= ~newly_dead
            self.death_cause = torch.where(newly_dead, cause, self.death_cause)

    def _on_screen(self, x0: torch.Tensor, x1: torch.Tensor, k: torch.Tensor, scroll: torch.Tensor) -> torch.Tensor:
        """Visible share >= OFFV_MIN_FRAC of a layer x-range [x0, x1) with parallax k at this scroll (x0 < -9000: always)."""
        ov = torch.minimum(x1 - k * scroll, torch.full_like(scroll, VIEW_W)) - torch.maximum(x0 - k * scroll, torch.zeros_like(scroll))
        return (ov >= OFFV_MIN_FRAC * (x1 - x0).clamp(min=1.0)) | (x0 < -9000.0)

    def _click_visible(self, a_off: torch.Tensor) -> torch.Tensor:
        vis = self._on_screen(self._offc_x0[a_off], self._offc_x1[a_off], self._offc_k[a_off], self.scroll)
        ws = self.wet_floor_side.long()  # the wet-floor click goes on the current sign
        wet_vis = self._on_screen(self._wet_x0[ws], self._wet_x1[ws], torch.ones_like(self.scroll), self.scroll)
        bnx = self._bonnet_x()
        nose_vis = self._on_screen(bnx + BONNET_NOSE[0], bnx + BONNET_NOSE[1], torch.full_like(self.scroll, TOY_K), self.scroll)
        vis = torch.where(a_off == OFF_TOGGLE_WET_FLOOR, wet_vis, vis)
        return torch.where((a_off == OFF_CLICK_BONNET) & self.bonnet_active, nose_vis, vis)

    def _overlap(self, x0: torch.Tensor, x1: torch.Tensor, k: float, s0: float, s1: float) -> torch.Tensor:
        """Screen overlap (px) of a layer x-range with parallax k and the screen interval [s0, s1)."""
        return torch.clamp(x1 - k * self.scroll, max=s1) - torch.clamp(x0 - k * self.scroll, min=s0)

    def _toy_x(self, i: int) -> torch.Tensor:
        """Layer-2 x of Toy Bonnie (0) / Toy Chica (1) tbc_timer frames after arrival (#621/#622)."""
        t = self.tbc_timer[:, i].float()
        if i == 0:
            return (TOY_BONNIE_X[0] - TOY_BONNIE_X[2] * t).clamp(min=TOY_BONNIE_X[1])
        return (TOY_CHICA_X[0] + TOY_CHICA_X[2] * t).clamp(max=TOY_CHICA_X[1])

    def _bonnet_x(self) -> torch.Tensor:
        return BONNET_X[0] - BONNET_X[1] * self.bonnet_timer.float()

    def _blinded(self) -> torch.Tensor:
        """A full-screen overlay hides the screen: El Chip's ad, the Phantom Freddy / BB scares, Helpy's horn, Funtime Chica."""
        return (
            (self.elchip_timer > 0) | (self.pfreddy_js_t > 0) | (self.pbb_js_t > 0) | (self.helpy_horn_t > 0)
            | (self.ftc_blind_t > 0)
        )

    def _add_shaping(self, mask: torch.Tensor, value: float) -> None:
        if self.cfg.shaping_weight != 0.0:
            self._step_shaping += mask.float() * value

    def _start_flip_down(self, mask: torch.Tensor) -> torch.Tensor:
        """"Put down" (#99/#172): only a fully raised monitor is lowered (through its 12-frame animation)."""
        m = mask & (self.mon_state == MON_UP)
        if m.any():
            self.mon_state = torch.where(m, MON_FLIP_DOWN, self.mon_state)
            self.mon_timer = torch.where(m, self.MON_FLIP_FRAMES, self.mon_timer)
            self.lower_next &= ~m
            self.raise_next &= ~m
            self.fd_hook |= m
        return m

    @property
    def duct_pos(self) -> torch.Tensor:
        """Legacy 0..4 duct progress (derived from the duct-graph node) for viewers."""
        return (self._duct_prog[self.duct_node] * 4.0).round().to(torch.int32)

    @property
    def duct_lane(self) -> torch.Tensor:
        """Legacy 0=L / 1=R duct lane (derived from the duct-graph node) for viewers."""
        return self._duct_lane[self.duct_node].to(torch.int32)

    @torch.no_grad()
    def step(
        self, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, Dict[str, torch.Tensor]]:
        """Advance all `N` environments by `frame_skip` 60 FPS frames.

        Args:
            actions: `int64[N, 10]` factored discrete actions matching `ACTION_HEAD_DIMS`.

        Returns:
            obs, priv_state, action_mask, rewards, dones, info
        """
        actions = actions.to(device=self.device, dtype=torch.int64)
        if self._delay is not None:
            actions = self._delay(actions)

        self._step_shaping.zero_()
        self.death_cause = torch.where(self.death_cause == FOXY_RISK, DEATH_NONE, self.death_cause)
        self._landed = torch.full((self.N,), -1, dtype=torch.int32, device=self.device)  # controller state, see info
        prev_frame = self.frame.clone()
        prev_power = self.power.clone()

        for sub in range(self.frame_skip):
            # Discrete impulse actions (clicks/toggles/flips) trigger on sub==0 only;
            # sustained controls (doors, fan, tool, mask, flashlight, look, wind) hold across all sub-frames.
            self._tick_frame(actions, is_first_sub=(sub == 0))

        # Compute step rewards
        survived_frames = (self.frame - prev_frame).float()
        pwr_used_pct = ((prev_power - self.power) / 100.0).clamp(min=0.0)
        rewards = survived_frames / float(FPS) - 0.18 * pwr_used_pct

        died_now = self.done & (~self.won)
        won_now = self.done & self.won
        rewards = rewards - died_now.float() * 50.0
        rewards = rewards + won_now.float() * (100.0 + 0.5 * (self.power / 100.0))
        if self.cfg.shaping_weight != 0.0:
            rewards = rewards + self.cfg.shaping_weight * self._step_shaping

        dones_out = self.done.clone()
        info = {
            "won": won_now.clone(),
            "death_cause": self.death_cause.clone(),
            "survival_sec": self.frame.float() / float(FPS),
            "power_pct": (self.power / 100.0).clamp(0.0, 100.0),
            # controller state (what the bridge knows about its own inputs): the monitor click that took effect this
            # step (200 + action, -1 = none) and whether the pointer is still gliding
            "landed_click": self._landed.clone(),
            "mouse_busy": ((self.mouse_cd > 0) | (self.mouse_pend >= 0)).clone(),
        }

        if self.cfg.auto_reset and dones_out.any():
            self.reset(dones_out)

        obs, priv, mask = self.get_observations()
        return obs, priv, mask, rewards, dones_out, info

    def _click_waits(self) -> torch.Tensor:
        """An early click is on its way or waits for the screen (SimConfig.early_clicks)."""
        cam = (self.mouse_pend == 200 + MACT_CAM_2) | ((self.mouse_pend >= 200 + MACT_CAM_5) & (self.mouse_pend <= 200 + MACT_CAM_7))
        coin = (self.mouse_pend == 200 + MACT_BUY_DEATH_COIN) | (self.mouse_pend == 200 + MACT_USE_DEATH_COIN)
        return (self.mouse_pend == 200 + MACT_RESET_VENT) | (cam & (self.cfg.early_clicks >= 3)) | (coin & bool(self.cfg.fall_acts))

    def _coin_aims(self) -> Tuple[torch.Tensor, torch.Tensor]:
        """fall_acts: rows that can aim at the Death Coin's button in the shop, and at its icon, while the screen rises (see coin_aim in cuda_sim.cu)."""
        cams = (self.sys_view == SYS_CAMS) & bool(self.cfg.fall_acts)
        buy = cams & (self.cam_id == CAM_07_PRIZE_CORNER) & (~self.has_death_coin) & (~self.death_coin_used) & (self.faz_coins >= 10)
        on = ((self.cam_id >= CAM_03_LEFTY) & (self.cam_id <= CAM_06_FUNTIME_COVE)) | (self.cam_id == CAM_08_TOY_FREDDY)
        return buy, cams & self.has_death_coin & on

    def _nm_reaches(self, pans: Dict[int, Tuple[float, float]]) -> torch.Tensor:
        """Nightmarionne's place reaches the spot these pans belong to (constants.NM_*_PANS) in the current view."""
        over = torch.zeros(self.N, dtype=torch.bool, device=self.device)
        for z, (lo, hi) in pans.items():
            over |= (self.nm_zone == z) & (self.scroll >= lo) & (self.scroll <= hi)
        return over

    def _every(self, name: str, cond: torch.Tensor) -> torch.Tensor:
        """One frame of an "Every" event (constants.EVERY_EVENTS) whose conditions above it are ``cond``: where it fires."""
        left = self.ev[name] - cond.to(torch.int32)
        fire = cond & (left <= 0)
        self.ev[name] = torch.where(fire, left + EVERY_EVENTS[name][0], left)
        return fire

    def _tick_frame(self, actions: torch.Tensor, is_first_sub: bool) -> None:
        """Execute ONE exact 60 FPS Clickteam Fusion tick across all alive environments."""
        alive = ~self.done
        if not alive.any():
            return

        N, dev = self.N, self.device
        unlocked = self.cfg.high_ai_mode == "unlocked_mod"
        st_fr, st_rb, st_pl = (self.freddy_prog / 100.0).to(torch.int32), self.rb_active.clone(), self.plush_current.clone()
        self.static_a = torch.where(alive, (self.static_a + STATIC_STEP).clamp(max=255), self.static_a)

        # ------------------------------------------------------------------
        # 1. Apply player controls & impulse actions
        # ------------------------------------------------------------------
        a_ld = actions[:, 0] == 1
        a_rd = actions[:, 1] == 1
        a_fv = actions[:, 2] == 1
        a_sv = actions[:, 3] == 1
        a_fan = actions[:, 4] == 1
        a_tool = actions[:, 5].to(torch.int32)
        a_mask = actions[:, 6] == 1
        a_flash = actions[:, 7] == 1
        a_off = actions[:, 8].to(torch.int32)
        a_mon = actions[:, 9].to(torch.int32)

        # Doors & vents are key toggles with animation locks (#31-#67): pressing to close counts as closed at once and
        # must finish its close animation before an open press is accepted (and vice versa). Power out (#1129-#1133)
        # and W.Chica's jam (#47) force them open; JJ in the room blocks closing only (#31/#37/#43/#50).
        alive2 = alive.unsqueeze(1)
        want = torch.stack([a_ld, a_rd, a_fv, a_sv], dim=1)
        dec = alive2 & (self.door_t > 0)
        self.door_t = torch.where(dec, self.door_t - 1, self.door_t)
        fin = dec & (self.door_t == 0)
        self.door_st = torch.where(fin, torch.where(self.door_st == 1, 2, 0), self.door_st)
        pout2 = self.power_out.unsqueeze(1)
        force_open = pout2.expand(N, 4).clone()
        force_open[:, 2] |= self.wchica_jammed
        f_go = alive2 & force_open & ((self.door_st == 2) | ((self.door_st == 1) & pout2))
        free = alive2 & (~force_open)
        close_go = free & want & (self.door_st == 0) & (self.jj_disable_t == 0).unsqueeze(1)
        open_go = free & (~want) & (self.door_st == 2)
        to_open = f_go | open_go
        self.door_st = torch.where(to_open, 3, torch.where(close_go, 1, self.door_st))
        self.door_t = torch.where(
            to_open,
            self._door_open_f.unsqueeze(0),
            torch.where(close_go, self._door_close_f.unsqueeze(0), self.door_t),
        )
        d_closed = (self.door_st == 1) | (self.door_st == 2)
        self.left_door = d_closed[:, 0].clone()
        self.right_door = d_closed[:, 1].clone()
        self.front_vent = d_closed[:, 2].clone()
        self.side_vent = d_closed[:, 3].clone()

        tools_ok = alive & (~self.power_out)
        self.fan = torch.where(tools_ok, a_fan, False)
        # Tool keys: 10-frame cooldown between switches ("RFreddy".AltVal[H], #119-#132)
        prev_tool = self.tool.clone()
        self.tool_cd = torch.where(alive & (self.tool_cd > 0), self.tool_cd - 1, self.tool_cd)
        tool_sw = tools_ok & (a_tool != self.tool) & (self.tool_cd == 0)
        self.tool = torch.where(alive & self.power_out, TOOL_NONE, torch.where(tool_sw, a_tool, self.tool))
        self.tool_cd = torch.where(tool_sw, TOOL_KEY_COOLDOWN, self.tool_cd)
        heat_newly = (self.tool == TOOL_HEATER) & (prev_tool != TOOL_HEATER)
        self.flashlight = torch.where(
            tools_ok & (self.bb_disable_t == 0), a_flash, False
        )

        # Look direction & cursor zone (honest Nightmarionne cursor model!)
        in_office = self.mon_state == MON_DOWN
        self.look_dir = torch.where(
            a_off == OFF_LOOK_LEFT, 1,
            torch.where(a_off == OFF_LOOK_RIGHT, 2, 0),
        )
        # At rest and at the edges the bridge parks the pointer where none of Nightmarionne's faces reach (zone 5, see
        # coords.PARKING); clicking desk objects places it in office zones 1..4
        clicking_desk = in_office & (
            (a_off == OFF_CLICK_HELPY)
            | (a_off == OFF_TOGGLE_WET_FLOOR)
            | (a_off == OFF_SHOCK_SCRAP_BABY)
            | (a_off == OFF_CLICK_BONNET)
            | (a_off == OFF_MUTE_PHONE)
            | (a_off == OFF_CLICK_PARROT)
        )
        # The wet floor sign lies on his place 1 (left) and 3 (right): 511 recorded drains out of 511 frames
        on_sign = torch.where(self.wet_floor_side > 0, 3, 1)
        self.cursor_zone = torch.where(
            clicking_desk,
            torch.where(a_off == OFF_TOGGLE_WET_FLOOR, on_sign, self._rand_int(4, (N,)) + 1),
            5,
        )
        # ... but the mask bar lies on three of his places at some pans, and a pointer on its way between the bar, an edge and
        # its rest crosses him on three frames in ten: flipping the mask back and forth while he stands there kills
        if self.cfg.mask_pointer:
            flipping = (self.last_mouse_target == 300) & (self.nm_zone <= 4)
            on_bar = flipping & (self.mouse_cd >= 2) & (self.mouse_cd <= 5)
            turning = (self.look_pos != 0) & (self.look_pos.abs() <= self.cfg.mouse_travel_frames) & (self.nm_zone <= 4)
            crossing = ((flipping & (self.mouse_cd >= 6)) | turning) & (~on_bar) & (self._rand_int(10, (N,)) < 3)
            self.cursor_zone = torch.where((on_bar & self._nm_reaches(NM_BAR_PANS)) | crossing, self.nm_zone, self.cursor_zone)
        ptr_near = torch.zeros(N, dtype=torch.bool, device=dev)
        if int(self.cfg.mask_pointer) == 2:  # rests above the mask bar; see cuda_sim.cu
            over = self._nm_reaches(NM_NEAR_PANS)
            # (it takes the player's eyes some frames to find him: so long the pointer lies on him)
            shows = NM_SEEN_FRAMES * (torch.div(self._effective_ai(CHAR_NIGHTMARIONNE), 5, rounding_mode="floor") + 1) * int(self.cfg.fall_acts)
            found = (self.nm_vis < 255.0) & ((self.nm_away_t > 0) | (self.nm_vis <= 255.0 - shows))
            self.nm_away_t = torch.where(found, NM_AWAY_FRAMES, (self.nm_away_t - 1).clamp(min=0))
            at_desk_click = (self.last_mouse_target >= 100) & (self.last_mouse_target < 200)
            ptr_near = (self.nm_away_t == 0) & (self.look_pos.abs() <= 1) & (~at_desk_click)
            ptr_near &= ~(bool(self.cfg.fall_acts) & (((self.frame < OPENING_LOOPS) & (self._effective_ai(CHAR_NIGHTMARIONNE) > NM_RIGHT_ABOVE)) | (self.scroll >= SAFE_PAN)))
            on_him = ptr_near & (~clicking_desk) & (self.mon_state != MON_UP) & over
            self.cursor_zone = torch.where(on_him, self.nm_zone, self.cursor_zone)
        # Office pan (#5-#10): edge-zone cursor moves the view while "screen up?" = 0, after the fade-in lock
        locked = self.pan_lock_t > 0
        self.pan_lock_t = torch.where(locked, self.pan_lock_t - 1, self.pan_lock_t)
        mask_ptr = bool(self.cfg.mask_pointer) and self.cfg.mouse_travel_frames > 0
        ptr_free = (self.mouse_cd == 0) & (self.mouse_pend < 0) & (self.mask_go == 0)
        # (in the opening it rests at the right edge: that is a look to the right, on the rising screen too)
        rests_right = (self.frame < OPENING_LOOPS) & (self._effective_ai(CHAR_NIGHTMARIONNE) > NM_RIGHT_ABOVE) & (self.look_dir != 1) & (self.mon_state != MON_UP) & bool(self.cfg.fall_acts and int(self.cfg.mask_pointer) == 2)
        self.look_dir = torch.where(rests_right, 2, self.look_dir)
        look = (self.look_dir == 2).to(torch.int32) - (self.look_dir == 1).to(torch.int32)
        edge = self.cfg.mouse_travel_frames + 1
        moved = torch.where(look != 0, (self.look_pos + look).clamp(-edge, edge), self.look_pos - self.look_pos.sign())
        self.look_pos = torch.where(ptr_free, moved, 0).to(torch.int32)
        at_edge = (self.look_pos * look >= edge) if mask_ptr else torch.ones_like(locked)
        can_pan = (~locked) & at_edge & ((self.mon_state == MON_DOWN) | (self.mon_state == MON_FLIP_DOWN) | rests_right)
        self.scroll = torch.where(can_pan & (self.look_dir == 1), (self.scroll - PAN_SPEED).clamp(min=0.0), self.scroll)
        self.scroll = torch.where(can_pan & (self.look_dir == 2), (self.scroll + PAN_SPEED).clamp(max=SCROLL_MAX), self.scroll)
        if self.cfg.flip_light:
            # On its way to a click the pointer turns the view too, whatever it was sent for, until the screen is up (#5-#10: 10 a frame outside
            # 831..1085, 25 outside 454..1485, 40 outside 234..1695). Aiming at Reset Ventilation during the flip-up ends far right (live, 2026-12-26)
            to, hx = self.last_mouse_target, 1026.0 - self.scroll
            v = torch.where(to == 200 + MACT_RESET_VENT, 40.0, torch.where((to >= 200 + MACT_CAM_1) & (to <= 200 + MACT_CAM_8), 10.0, 0.0))
            left = torch.where(hx < 234.0, -40.0, torch.where(hx < 454.0, -25.0, torch.where(hx < 831.0, -10.0, 0.0)))
            v = torch.where(to == 100 + OFF_CLICK_HELPY, left, v)
            goes = (self.pan_lock_t == 0) & (self.mon_state != MON_UP) & ((self.mouse_cd > 0) | (self.mouse_pend >= 0))
            self.scroll = torch.where(goes, (self.scroll + v).clamp(0.0, SCROLL_MAX), self.scroll)
            # ... and there, or on the way, it can lie on Nightmarionne
            bit = (self.scroll / 20.0).long().clamp(max=29)
            covers = (self._nm_covers[to.clamp(min=0).long(), (self.nm_zone - 1).clamp(0, 3).long()] >> bit) & 1
            crosses = (self.nm_zone >= 2) & (self._rand_int(10, (N,)) < NM_CROSSES)
            on_him = goes & (self.nm_zone <= 4) & torch.where(self.mouse_cd > 0, crosses, covers == 1)
            self.cursor_zone = torch.where(on_him, self.nm_zone, self.cursor_zone)
        # A click on something outside the view does nothing
        a_off = torch.where(self._click_visible(a_off.long()), a_off, OFF_NOOP)

        # Monitor state transitions
        just_flipped_up = torch.zeros(N, dtype=torch.bool, device=dev)
        just_flipped_down = torch.zeros(N, dtype=torch.bool, device=dev)

        # Monitor ("Active 15"): 13-frame flip animations. Presses mid-flip are ignored (#93/#97 need A = 0 or 2): no
        # queued close and no zero-flip macro. No manual flips while the mask is on or animating, or at 0 ventilation.
        vent_ok = self.vent > 0.0
        mask_busy = self.mask_target if mask_ptr else a_mask
        can_open_mon = alive & (~self.power_out) & (self.omc_lock_t == 0) & (~mask_busy) & (self.mask_anim == 0) & vent_ok
        # "put down" (#101) and the OMC lockout (#102) lower a raised monitor before any key press is read
        auto_down = alive & (self.mon_state == MON_UP) & (self.put_down | (self.omc_lock_t > 0)) & (~self.power_out)
        self.put_down = torch.zeros_like(self.put_down)
        flip_down_start = self._start_flip_down(auto_down)
        flip_up_start = torch.zeros(N, dtype=torch.bool, device=dev)
        if is_first_sub:
            nd = alive & (~auto_down)
            ahead = self.raise_next & (self.mon_state == MON_DOWN)
            self.raise_next = (self.raise_next & ~ahead) | (nd & (a_mon == MACT_TOGGLE_MON) & (self.mon_state == MON_FLIP_DOWN) & (self.mon_timer <= AHEAD_FRAMES) & bool(self.cfg.fall_acts))
            req_open = nd & ((a_mon == MACT_TOGGLE_MON) | ahead) & (self.mon_state == MON_DOWN) & can_open_mon
            press = (a_mon == MACT_TOGGLE_MON) | (self.lower_next & (self.mouse_pend < 0))
            req_close = nd & press & (self.mon_state == MON_UP) & (self.vent_force_timer == 0) & vent_ok & (~self.power_out)
            if self.cfg.early_clicks >= 2:  # S goes out later: the frame after the click, or as the flip-up ends
                rising = nd & (self.mon_state == MON_FLIP_UP)
                alone = bool(self.cfg.fall_acts) & (~self.lower_next) & (self.mon_timer <= self.MON_FLIP_FRAMES - ALONE_FRAMES)
                behind = rising & (a_mon == MACT_TOGGLE_MON) & (self._click_waits() | alone)
                at_top = rising & (a_mon == MACT_ZERO_FLIP) & (self.cfg.early_clicks >= 3)
                self.lower_early = torch.where(behind | at_top, at_top & (self.mon_timer >= 2), self.lower_early)
                self.lower_next = self.lower_next | behind | at_top

            flip_up_start = req_open  # no timer decrement on the start frame
            self.mon_state = torch.where(req_open, MON_FLIP_UP, self.mon_state)
            self.mon_timer = torch.where(req_open, self.MON_FLIP_FRAMES, self.mon_timer)
            self.lower_next = torch.where(req_open, False, self.lower_next)
            flip_down_start = flip_down_start | self._start_flip_down(req_close)
            self.cam_id = torch.where(self.cam_next >= 0, self.cam_next, self.cam_id)
            self.cam_next = torch.full_like(self.cam_next, -1)

        # Advance monitor flip animation timers (not on the frame a flip started)
        in_flip_up = alive & (self.mon_state == MON_FLIP_UP) & (~flip_up_start)
        in_flip_down = alive & (self.mon_state == MON_FLIP_DOWN) & (~flip_down_start)
        self.mon_timer = torch.where(in_flip_up | in_flip_down, self.mon_timer - 1, self.mon_timer)

        up_done = in_flip_up & (self.mon_timer <= 0)
        # #97 reads S in the very loop in which the animation ended, before #108 could set "screen up?" (live, 2026-12-24)
        never_up = (up_done & self.lower_next & self.lower_early & (~self._click_waits())
                    & (self.vent_force_timer == 0) & vent_ok & (~self.power_out))
        never_up |= up_done & (self.omc_lock_t > 0) & (~self.power_out)  # the lock closes it in the same loop (#104 comes first)
        self.mon_state = torch.where(never_up, MON_FLIP_DOWN, self.mon_state)
        self.mon_timer = torch.where(never_up, self.MON_FLIP_FRAMES, self.mon_timer)
        self.lower_next = self.lower_next & ~never_up
        self.fd_hook |= never_up
        up_done = up_done & ~never_up
        self.mon_state = torch.where(up_done, MON_UP, self.mon_state)
        just_flipped_up |= up_done
        if self.cfg.pt_auto_cam6:
            auto_c6 = up_done & self.plushtrap_active & (~self.plushtrap_banished)
            self.sys_view = torch.where(auto_c6, SYS_CAMS, self.sys_view)
            self.cam_id = torch.where(auto_c6, CAM_06_FUNTIME_COVE, self.cam_id)

        down_done = in_flip_down & (self.mon_timer <= 0)
        self.mon_state = torch.where(down_done, MON_DOWN, self.mon_state)
        just_flipped_down |= down_done

        mon_up = alive & (self.mon_state == MON_UP)
        mon_down = alive & (self.mon_state == MON_DOWN)

        # Smooth mouse (the bridge glides, then clicks): a new UI target starts a glide of mouse_travel_frames; the
        # click lands when the glide ends and other targets wait. A click where the pointer already rests is
        # immediate. Keyboard reflexes (A/D/W/F, Space, 1-5, Z, S, C, Enter, L-O-L) are never delayed.
        fire_tgt = torch.full((N,), -1, dtype=torch.int32, device=dev)
        mask_ok = mon_down & (~self.power_out) & vent_ok
        mask_flip = torch.zeros(N, dtype=torch.bool, device=dev)
        if self.cfg.mouse_travel_frames > 0:
            self.mouse_cd = (self.mouse_cd - 1).clamp(min=0)
            ready = alive & (self.mouse_cd == 0) & (self.mouse_pend >= 0)
            mon_tgt = self.mouse_pend >= 200
            same_view = self.sys_view == self.mouse_pend_view
            # early click: wait for the first fully-up frame while the screen still rises on the same view
            wait = ready & mon_tgt & (~mon_up) & (self.mon_state == MON_FLIP_UP) & same_view
            drop = ready & mon_tgt & (((~mon_up) & (~wait)) | (mon_up & (~same_view)))
            land = ready & (~wait) & (~drop)
            fire_tgt = torch.where(land, self.mouse_pend, fire_tgt)
            self.mouse_pend = torch.where(land | drop, -1, self.mouse_pend)
            # The mask bar is hovered, not a key (#606 / #609): the pointer glides there, the mask flips when it arrives,
            # and it must finish its animation before the next flip. Other clicks wait for the pointer.
            if mask_ptr:
                self.mask_go = torch.where(alive & (~mask_ok), 0, self.mask_go)
                going = alive & (self.mask_go > 0)
                self.mask_go = torch.where(going, self.mask_go - 1, self.mask_go)
                mask_flip = going & (self.mask_go == 0)
                if is_first_sub:
                    settled = self.mask_anim == torch.where(self.mask_target, self.MASK_ANIM_FRAMES, 0)
                    go = (alive & mask_ok & (~going) & (a_mask != self.mask_target) & settled
                          & (self.mouse_cd == 0) & (self.mouse_pend < 0) & (fire_tgt < 0))
                    way = torch.where(ptr_near, 1, int(self.cfg.mouse_travel_frames)).to(torch.int32)
                    self.mask_go = torch.where(go, way, self.mask_go)
                    # there, two frames on the bar and back off it: the bar works once per visit (#608)
                    self.mouse_cd = torch.where(go, 2 * way + 1, self.mouse_cd)
                    self.last_mouse_target = torch.where(go, 300, self.last_mouse_target)
            # Reset Ventilation (or the routine's camera) aimed at while the screen rises (see the action mask)
            flipping = (self.mon_state == MON_FLIP_UP) & (~self.power_out) & bool(self.cfg.early_clicks)
            aim_cam = ((a_mon == MACT_CAM_2) | ((a_mon >= MACT_CAM_5) & (a_mon <= MACT_CAM_7))) & (self.sys_view == SYS_CAMS) & (self.cfg.early_clicks >= 3)
            buys, uses = self._coin_aims()
            flip_early = alive & flipping & ((a_mon == MACT_RESET_VENT) | aim_cam | (buys & (a_mon == MACT_BUY_DEATH_COIN)) | (uses & (a_mon == MACT_USE_DEATH_COIN)))
            mon_is_click = (mon_up & (a_mon >= MACT_RESET_VENT)) | flip_early | (mon_down & (a_mon == MACT_USE_DEATH_COIN))
            off_is_click = ((a_off == OFF_CLICK_HELPY) & (self.mon_state == MON_FLIP_DOWN) & bool(self.cfg.fall_acts)) | mon_down & (
                (a_off == OFF_CLICK_HELPY)
                | (a_off == OFF_TOGGLE_WET_FLOOR)
                | (a_off == OFF_SHOCK_SCRAP_BABY)
                | (a_off == OFF_CLICK_BONNET)
                | (a_off == OFF_PAY_ROCKSTAR_FREDDY)
                | (a_off == OFF_MUTE_PHONE)
                | (a_off == OFF_CLICK_PARROT)
            )
            tgt = torch.where(
                mon_is_click,
                200 + a_mon,
                torch.where(off_is_click, 100 + a_off, -1),
            )
            if mask_ptr:  # at the desk an idle pointer goes back to its parking spot (or an edge): the next click is a new glide
                idle = alive & mon_down & (tgt < 0) & (self.mouse_cd == 0) & (self.mouse_pend < 0)
                self.last_mouse_target = torch.where(idle, -1, self.last_mouse_target)
            # each coin sits at its own spot: every pickup attempt is a new move (fixed refractory, hit or miss)
            coin_try = mon_is_click & (a_mon == MACT_COLLECT_COINS)
            fresh = alive & (tgt >= 0) & ((tgt != self.last_mouse_target) | coin_try)
            if is_first_sub:
                started = (fresh | (flip_early & (tgt >= 0))) & (self.mouse_cd == 0) & (self.mouse_pend < 0) & (fire_tgt < 0)
                glide = started & fresh  # an early click on the button the pointer rests on waits without a glide
                self.last_mouse_target = torch.where(glide, tgt, self.last_mouse_target)
                self.mouse_cd = torch.where(glide, int(self.cfg.mouse_travel_frames), self.mouse_cd)
                self.mouse_pend = torch.where(started, tgt, self.mouse_pend)
                self.mouse_pend_view = torch.where(started, self.sys_view, self.mouse_pend_view)
            # reached by a glide, waiting for the screen, or the pointer is still busy
            held = (tgt >= 0) & (fresh | flip_early | (self.mouse_cd > 0) | (self.mouse_pend >= 0) | (fire_tgt >= 0))
            a_mon = torch.where(held & mon_is_click, MACT_NOOP, a_mon)
            a_off = torch.where(held & off_is_click, OFF_NOOP, a_off)
            f_mon, f_off = fire_tgt >= 200, (fire_tgt >= 100) & (fire_tgt < 200)
            takes = (a_mon != MACT_TOGGLE_MON) | (just_flipped_up & bool(self.cfg.fall_acts))  # (that S is already on its way: both go out together)
            a_mon = torch.where(f_mon & takes, fire_tgt - 200, a_mon)
            a_off = torch.where(f_off, fire_tgt - 100, a_off)
            if not is_first_sub:  # a click landing on a later sub-frame is the only impulse there
                a_mon = torch.where(f_mon, a_mon, MACT_NOOP)
                a_off = torch.where(f_off, a_off, OFF_NOOP)

        # Freddy Mask: 9-frame put-on and take-off animations; unusable (and dropped) at 0 ventilation or power out
        # (#606-#610, #1116, #1123). Only "fully on" counts against Toy Bonnie/Chica, W.Bonnie and Golden Freddy.
        self.mask_target = mask_ok & ((self.mask_target ^ mask_flip) if mask_ptr else a_mask)
        self.mask_anim = torch.where(
            self.mask_target,
            (self.mask_anim + 1).clamp(max=self.MASK_ANIM_FRAMES),
            torch.where(alive & (self.mask_anim > 0), self.mask_anim - 1, self.mask_anim),
        )
        mask_on = self.mask_target & (self.mask_anim >= self.MASK_ANIM_FRAMES)

        # Monitor sub-actions (when MON_UP). tab_clk: a system-tab click, even on the current tab (#374-#376 hide
        # Phantom Mangle); map_clk: a camera-map click, even on the current camera (#661 hides Phantom BB).
        tab_clk = torch.zeros(N, dtype=torch.bool, device=dev)
        map_clk = torch.zeros(N, dtype=torch.bool, device=dev)
        guitar_clk = torch.zeros(N, dtype=torch.bool, device=dev)
        blind_now = self._blinded()
        # #1143: with no plushie and no Rockstar Freddy in the night, the coins are destroyed once a Death Coin is owned
        pl_ai_g = torch.where(self.deleted[:, self._plush_char_ids], 0, self.ai[:, self._plush_char_ids])
        coins_gone = (pl_ai_g == 0).all(dim=1) & (self._effective_ai(CHAR_ROCKSTAR_FREDDY) == 0) & (
            self.has_death_coin | self.death_coin_used
        )
        self.cam_coins = torch.where(coins_gone, 0, self.cam_coins)
        mon_pwr = mon_up & (~self.power_out)  # monitor buttons below check "power down" = 0 (Death Coin use excepted)
        if is_first_sub or bool((fire_tgt >= 0).any()):  # a glide can land its click on any sub-frame
            took = alive & (self._landed < 0) & mon_pwr & (a_mon >= MACT_RESET_VENT)
            self._landed = torch.where(took, 200 + a_mon, self._landed)
            # Reset ventilation (#366)
            do_reset_vent = mon_pwr & (a_mon == MACT_RESET_VENT)
            if do_reset_vent.any():
                self.vent = torch.where(do_reset_vent, 500.0, self.vent)
                self.vent_force_timer = torch.where(do_reset_vent, 0, self.vent_force_timer)
                self.vent_retry_timer = torch.where(do_reset_vent, 0, self.vent_retry_timer)

            # Camera selection: map buttons exist only on the camera system (#661)
            on_cam_sys = mon_pwr & (self.sys_view == SYS_CAMS)
            is_cam_sel = on_cam_sys & (a_mon >= MACT_CAM_1) & (a_mon <= MACT_CAM_8)
            if is_cam_sel.any():
                new_cam = a_mon - MACT_CAM_1
                changed = is_cam_sel & (self.cam_id != new_cam) & (~coins_gone)
                later = self.lower_next | up_done  # the first frame of the raised screen still shows the old camera, see cuda_sim.cu
                self.cam_next = torch.where(is_cam_sel & later, new_cam, self.cam_next)
                self.cam_id = torch.where(is_cam_sel & (~later), new_cam, self.cam_id)
                map_clk |= is_cam_sel
                # #660: a click on a different camera re-rolls all 11 coin spots, Random(20); a coin shows at 1 (#973)
                if changed.any():
                    rolls = (self._rand_int(COIN_ROLL, (N, COIN_SPOTS)) == 1).sum(dim=1).to(torch.int32)
                    self.cam_coins = torch.where(changed, rolls, self.cam_coins)

            # System tabs: Cameras / Vents / Ducts (always shown; clicking the current one is still a click)
            to_cams = mon_pwr & (a_mon == MACT_SYS_CAMS)
            to_vents = mon_pwr & (a_mon == MACT_SYS_VENTS)
            to_ducts = mon_pwr & (a_mon == MACT_SYS_DUCTS)
            self.sys_view = torch.where(to_cams, SYS_CAMS, self.sys_view)
            self.sys_view = torch.where(to_vents, SYS_VENTS, self.sys_view)
            self.sys_view = torch.where(to_ducts, SYS_DUCTS, self.sys_view)
            tab_clk |= to_cams | to_vents | to_ducts

            # Vent snares: buttons on the vent system only (#494-#495, #582-#584)
            is_snare = mon_pwr & (self.sys_view == SYS_VENTS) & (a_mon >= MACT_VENT_SNARE_0) & (a_mon <= MACT_VENT_SNARE_2)
            self.vent_snare = torch.where(is_snare, a_mon - MACT_VENT_SNARE_0, self.vent_snare)

            # Duct lure & closed duct door: buttons on the duct system only (#377-#378, #455-#456, #465)
            on_duct_sys = mon_pwr & (self.sys_view == SYS_DUCTS)
            lure_l = on_duct_sys & (a_mon == MACT_DUCT_LURE_L)
            lure_r = on_duct_sys & (a_mon == MACT_DUCT_LURE_R)
            dclose_l = on_duct_sys & (a_mon == MACT_DUCT_CLOSE_L)
            dclose_r = on_duct_sys & (a_mon == MACT_DUCT_CLOSE_R)
            held = self.duct_lure_placed & (self.duct_lure_side != self.duct_closed_side)
            self.duct_lure_side = torch.where(lure_l, 0, torch.where(lure_r, 1, self.duct_lure_side))
            self.duct_lure_placed = torch.where(lure_l | lure_r, True, self.duct_lure_placed)
            self.duct_closed_side = torch.where(dclose_l, 0, torch.where(dclose_r, 1, self.duct_closed_side))
            # potential of a lure on the open end's side, as in cuda_sim.cu
            holds = self.duct_lure_placed & (self.duct_lure_side != self.duct_closed_side)
            self._add_shaping(holds & (~held), 6.0)
            self._add_shaping(held & (~holds), -6.0)

            # Change kitchen music (CAM 04)
            on_cam4 = mon_pwr & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_04_KITCHEN)
            do_change_music = on_cam4 & (a_mon == MACT_CHANGE_MUSIC)
            if do_change_music.any():
                # #773/#775: kitchen (0) -> straight to the door (2); wandering (1) -> back to the kitchen (0)
                angered = do_change_music & (self.chica_stage == 0) & (self._effective_ai(CHAR_CHICA) > 0)
                calmed = do_change_music & (self.chica_stage == 1)
                self.chica_stage = torch.where(angered, 2, torch.where(calmed, 0, self.chica_stage))
                self._add_shaping(angered, -0.5)
                self._add_shaping(calmed, 0.5)

            # Toy Freddy doors (CAM 08)
            on_cam8 = mon_pwr & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_08_TOY_FREDDY)
            is_tf_door = on_cam8 & (a_mon >= MACT_TF_DOOR_0) & (a_mon <= MACT_TF_DOOR_2)
            self.tf_closed_door = torch.where(is_tf_door, a_mon - MACT_TF_DOOR_0, self.tf_closed_door)

            # Collect Faz-Coins on current camera
            do_collect = (
                mon_pwr & (self.sys_view == SYS_CAMS) & (a_mon == MACT_COLLECT_COINS) & (self.cam_coins > 0) & (~blind_now)
            )
            if do_collect.any():
                self.faz_coins = torch.where(do_collect, self.faz_coins + 1, self.faz_coins)
                self.cam_coins = torch.where(do_collect, self.cam_coins - 1, self.cam_coins)
                # Training aid: coins matter while a plushie is still unbought (pre-buying frees the cameras)
                pl_ai_c = torch.where(self.deleted[:, self._plush_char_ids], 0, self.ai[:, self._plush_char_ids])
                self._add_shaping(do_collect & ((pl_ai_c > 0) & (~self.plush_bought)).any(dim=1), 0.3)

            # Buy Death Coin (CAM 07, 10 Faz-Coins)
            on_cam7 = mon_pwr & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_07_PRIZE_CORNER)
            do_buy_dc = (
                on_cam7
                & (a_mon == MACT_BUY_DEATH_COIN)
                & (~self.has_death_coin)
                & (~self.death_coin_used)
                & (self.faz_coins >= 10)
                & (~blind_now | bool(self.cfg.fall_acts))
            )
            if do_buy_dc.any():
                self.faz_coins = torch.where(do_buy_dc, self.faz_coins - 10, self.faz_coins)
                self.has_death_coin |= do_buy_dc
                self._add_shaping(do_buy_dc, 8.0)  # same as cuda_sim.cu

            # #1139 -> #1143: a purchase in this pass destroys the coins at once when nothing else needs them
            gone_now = (pl_ai_g == 0).all(dim=1) & (self._effective_ai(CHAR_ROCKSTAR_FREDDY) == 0) & (
                self.has_death_coin | self.death_coin_used
            )
            self.cam_coins = torch.where(gone_now, 0, self.cam_coins)

            # Use Death Coin on valid target
            do_use_dc = alive & self.has_death_coin & (a_mon == MACT_USE_DEATH_COIN)
            if do_use_dc.any():
                # Check camera targets (while MON_UP on SYS_CAMS) or Rockstar Bonnie (in office)
                on_cams = mon_up & (self.sys_view == SYS_CAMS)
                dc_ftf = do_use_dc & on_cams & (self.cam_id == CAM_06_FUNTIME_COVE) & (self._effective_ai(CHAR_FUNTIME_FOXY) > 0)
                dc_tf = do_use_dc & on_cams & (self.cam_id == CAM_08_TOY_FREDDY) & (self._effective_ai(CHAR_TOY_FREDDY) > 0)
                dc_pup = do_use_dc & on_cams & (self.cam_id == CAM_04_KITCHEN) & (self._effective_ai(CHAR_MARIONETTE) > 0)
                dc_lefty = do_use_dc & on_cams & (self.cam_id == CAM_03_LEFTY) & (self._effective_ai(CHAR_LEFTY) > 0)
                dc_bon = do_use_dc & on_cams & (self.cam_id == CAM_05_PIRATE_COVE) & (
                    (self._effective_ai(CHAR_BONNIE) > 0) | (self._effective_ai(CHAR_FOXY) > 0)
                )
                dc_rb = do_use_dc & mon_down & self.rb_active

                self.deleted[:, CHAR_FUNTIME_FOXY] |= dc_ftf
                self.ftfoxy_missed &= ~dc_ftf
                self.deleted[:, CHAR_TOY_FREDDY] |= dc_tf
                self.tf_gameover &= ~dc_tf
                self.deleted[:, CHAR_MARIONETTE] |= dc_pup
                self.puppet_out &= ~dc_pup
                self.deleted[:, CHAR_LEFTY] |= dc_lefty
                self.lefty_irrit = torch.where(dc_lefty, 0.0, self.lefty_irrit)
                dc_bon_fox = dc_bon & (self._effective_ai(CHAR_FOXY) > 0)
                self.deleted[:, CHAR_BONNIE] |= dc_bon
                self.deleted[:, CHAR_FOXY] |= dc_bon  # #1155/#1156: removes both
                self.deleted[:, CHAR_ROCKSTAR_BONNIE] |= dc_rb
                self.rb_active &= ~dc_rb

                any_dc_hit = dc_ftf | dc_tf | dc_pup | dc_lefty | dc_bon | dc_rb
                self.has_death_coin &= ~any_dc_hit
                self.death_coin_used |= any_dc_hit
                # Same shaping as cuda_sim.cu: Funtime Foxy or Foxy hit 25, other targets 0.5
                big_hit = dc_ftf | dc_bon_fox
                self._add_shaping(big_hit, 25.0)
                self._add_shaping(any_dc_hit & (~big_hit), 0.5)

            # Click Rockstar Bonnie guitar on current camera
            do_guitar = (
                mon_pwr
                & (self.sys_view == SYS_CAMS)
                & (a_mon == MACT_CLICK_GUITAR)
                & self.rb_active
                & (self.cam_id == self.rb_guitar_cam)
                & (~blind_now)
            )
            guitar_clk |= do_guitar
            if do_guitar.any():
                self.rb_active &= ~do_guitar
                self.rb_timer = torch.where(do_guitar, 0, self.rb_timer)

            # Buy a plushie on CAM 07: one shop button per plushie (#976-#978); without enough coins nothing happens
            do_buy_plush = on_cam7 & (a_mon >= MACT_BUY_PLUSH_NBONNIE) & (a_mon <= MACT_BUY_PLUSH_NMANGLE) & (~blind_now)
            if do_buy_plush.any():
                pl_eff = [self._effective_ai(int(PLUSH_CHARS[k])) for k in range(3)]
                pl_price = [(pl_eff[k] // 10) * 5 + 10 for k in range(3)]
                pick = torch.full((N,), -1, dtype=torch.int32, device=dev)
                for k in range(3):
                    ok = (
                        do_buy_plush
                        & (a_mon == BUY_PLUSH_ACTIONS[k])
                        & (pl_eff[k] > 0)
                        & (~self.plush_bought[:, k])
                        & (self.faz_coins >= pl_price[k])
                    )
                    pick = torch.where(ok, k, pick)
                for k in range(3):
                    sel = pick == k
                    if sel.any():
                        self.faz_coins = torch.where(sel, self.faz_coins - pl_price[k], self.faz_coins)
                        self._add_shaping(sel, 3.0)  # a bought plushie can never stall the cameras again
                        self._add_shaping(sel & self.plush_active[:, k], 0.8)
                        self.plush_bought[:, k] |= sel
                        self.plush_active[:, k] &= ~sel

            # Office impulse actions (while MON_DOWN)
            # Helpy
            do_helpy = (mon_down | ((self.mon_state != MON_UP) & bool(self.cfg.fall_acts))) & alive & (a_off == OFF_CLICK_HELPY) & self.helpy_active & (~self.power_out)
            if do_helpy.any():
                self.helpy_active &= ~do_helpy
                self.helpy_timer = torch.where(do_helpy, 0, self.helpy_timer)
                self.faz_coins = torch.where(do_helpy, self.faz_coins + 1, self.faz_coins)  # #169

            # Wet Floor Sign toggle
            do_wet = mon_down & (a_off == OFF_TOGGLE_WET_FLOOR)
            if do_wet.any():
                self.wet_floor_side = torch.where(do_wet, 1 - self.wet_floor_side, self.wet_floor_side)
                # Immediately despawn Rockstar Chica if moved to her side!
                rc_clear = do_wet & self.rc_active & (self.rc_side == self.wet_floor_side)
                self.rc_active &= ~rc_clear
                self.rc_timer = torch.where(rc_clear, 0, self.rc_timer)
                self._add_shaping(rc_clear, 0.5)

            # Scrap Baby shock (-1% = -100 power)
            do_shock = mon_down & (a_off == OFF_SHOCK_SCRAP_BABY) & (~self.power_out) & (self.elchip_timer == 0)
            if do_shock.any():
                self.power = torch.where(do_shock, (self.power - 100.0).clamp(min=0.0), self.power)
                hit_sb = do_shock & (self.sbaby_stage >= 3)
                wasted_sb = do_shock & (self.sbaby_stage < 3)
                self.sbaby_stage = torch.where(hit_sb, 0, self.sbaby_stage)
                self.sbaby_done |= hit_sb  # #1019: gone for the night
                self._add_shaping(hit_sb, 0.7)
                self._add_shaping(wasted_sb, -0.15)

            # OMC catch fish (C key — works anytime OMC minigame active!)
            # #336-#338 need power, and the fish has to be over the target
            do_omc = alive & (a_off == OFF_OMC_CATCH) & self.omc_active & (~self.power_out) & ((omc_fish_x(self.frame + 1) - OMC_FISH[2]).abs() < OMC_FISH[3])
            if do_omc.any():
                self.omc_active &= ~do_omc
                self.omc_timer = torch.where(do_omc, 0, self.omc_timer)
                self._add_shaping(do_omc, 0.4)

            # Dismiss El Chip ad (Enter)
            do_elchip = alive & (a_off == OFF_DISMISS_EL_CHIP) & (self.elchip_timer > 0)
            if do_elchip.any():
                self.elchip_timer = torch.where(do_elchip, 0, self.elchip_timer)

            # Type LOL for Lolbit
            do_lol = alive & (a_off == OFF_TYPE_LOL) & self.lolbit_active
            if do_lol.any():
                self.lolbit_active &= ~do_lol
                self.lolbit_timer = torch.where(do_lol, 0, self.lolbit_timer)
                self.lolbit_done |= do_lol
                self._add_shaping(do_lol, 0.5)

            # Click Bonnet's nose
            do_bonnet = mon_down & (a_off == OFF_CLICK_BONNET) & self.bonnet_active
            if do_bonnet.any():
                self.bonnet_active &= ~do_bonnet
                self.bonnet_cd = torch.where(do_bonnet, (3600 - self.bonnet_timer).clamp(min=1), self.bonnet_cd)  # #1339
                self.bonnet_timer = torch.where(do_bonnet, 0, self.bonnet_timer)
                self._add_shaping(do_bonnet, 0.6)

            # Pay Rockstar Freddy 5 coins
            do_pay_rf = mon_down & (a_off == OFF_PAY_ROCKSTAR_FREDDY) & self.rf_active & (self.faz_coins >= 5)
            if do_pay_rf.any():
                self.faz_coins = torch.where(do_pay_rf, self.faz_coins - 5, self.faz_coins)
                self.rf_active &= ~do_pay_rf
                self.rf_timer = torch.where(do_pay_rf, 0, self.rf_timer)
                self._add_shaping(do_pay_rf, 0.5)

            # Mute Phone Guy
            do_mute = alive & (a_off == OFF_MUTE_PHONE) & (self.phone_mute_t > 0)
            if do_mute.any():
                self.phone_mute_t = torch.where(do_mute, 0, self.phone_mute_t)
                self.phone_calling &= ~do_mute
                self._add_shaping(do_mute, 0.4)

            # Click Rockstar Foxy's parrot
            do_parrot = mon_down & (a_off == OFF_CLICK_PARROT) & self.rfoxy_parrot
            if do_parrot.any():
                self.rfoxy_parrot &= ~do_parrot
                rf_ai = self._effective_ai(CHAR_ROCKSTAR_FOXY)
                roll = self._rand_int(62, (N,)) + 1 + rf_ai * 2
                # #931-#960: roll > 60 kills; otherwise four help buttons appear. The action space has no button
                # pick (the bridge never clicks one), so no help is granted.
                self._kill(do_parrot & (roll > 60), CHAR_ROCKSTAR_FOXY)

        # ------------------------------------------------------------------
        # 2. Universal Systems: Usage, Noise, Power, Temperature, Ventilation
        # ------------------------------------------------------------------
        non_gen_tool = (self.tool != TOOL_NONE) & (self.tool != TOOL_POWER_GEN)
        gen_on = self.tool == TOOL_POWER_GEN
        sv_on = self.tool == TOOL_SILENT_VENT
        heater_on = self.tool == TOOL_HEATER
        ac_on = self.tool == TOOL_POWER_AC
        gmb_on = self.tool == TOOL_GMB

        usage_raw = (
            self.left_door.to(torch.int32)
            + self.right_door.to(torch.int32)
            + self.front_vent.to(torch.int32)
            + self.side_vent.to(torch.int32)
            + self.fan.to(torch.int32)
            + non_gen_tool.to(torch.int32)
            + mon_up.to(torch.int32)
            + self.flashlight.to(torch.int32)
        )
        self.usage = usage_raw.clamp(max=6)

        noise_raw = (
            self.fan.to(torch.int32)
            + gen_on.to(torch.int32) * 2
            + heater_on.to(torch.int32)
            + ac_on.to(torch.int32)
            + (self.pmangle_office_t > 0).to(torch.int32)
            + self.mangle_in_office.to(torch.int32)
            + self.phone_calling.to(torch.int32)
            + self.lolbit_active.to(torch.int32) * 3
        )
        self.noise = noise_raw.clamp(max=6)

        # Power drain every 0.12s (7.2 frames): -[(usage + 1) - gen]^2
        self.power_acc = torch.where(alive & (~self.power_out), self.power_acc + 1.0, self.power_acc)
        p_tick = alive & (~self.power_out) & (self.power_acc >= 7.2)
        if p_tick.any():
            self.power_acc = torch.where(p_tick, self.power_acc - 7.2, self.power_acc)
            eff_u = (self.usage + 1 - gen_on.to(torch.int32)).clamp(min=0).float()
            drain = eff_u * eff_u
            self.power = torch.where(p_tick, (self.power - drain).clamp(min=0.0), self.power)

        # #58/#1124/#1125: power out once half a second below 1 %. No timed death (#1125-#1134):
        # power out only kills the fan/tools, opens the doors and drains ventilation.
        was_out = alive & self.power_out
        newly_pout = self._every("power", alive & (~self.power_out) & (self.power < 100.0))
        if newly_pout.any():
            self.power_out |= newly_pout
            self.power = torch.where(newly_pout, 0.0, self.power)
        self.power_out_timer = torch.where(was_out, self.power_out_timer + 1, self.power_out_timer)
        self.lower_next &= ~(was_out & (self.power_out_timer == 1))
        self.raise_next &= ~self.power_out
        pout_lower = alive & self.power_out & (~self.pout_lowered) & (self.mon_state == MON_UP)
        if pout_lower.any():  # #1121 (Once)
            self._start_flip_down(pout_lower)
            self.pout_lowered |= pout_lower
            mon_up = alive & (self.mon_state == MON_UP)

        # Temperature (#80-#83, #133, #134): fan cools (-1/0.4s with SV, else -1/0.5s); fan off warms (+1/2s with SV,
        # +1/s unless SV or A/C); heater +1/0.25s only below 110F; A/C -1/0.25s and stacks with the fan.
        base_rate = torch.where(
            self.fan,
            torch.where(sv_on, -1.0 / 24.0, -1.0 / 30.0),
            torch.where(sv_on, 1.0 / 120.0, torch.where(ac_on, 0.0, 1.0 / 60.0)),
        )
        temp_delta = base_rate + torch.where(heater_on & (self.temp < 110.0), 1.0 / 15.0, 0.0)
        temp_delta = temp_delta - torch.where(ac_on, 1.0 / 15.0, 0.0)
        self.temp = torch.where(alive, (self.temp + temp_delta).clamp(60.0, 120.0), self.temp)

        # Ventilation (500 -> 0): -1/6 frames (<120F), -2/6 frames (>=120F), -1/frame if Puppet out or power out
        is_max_temp = self.temp >= 120.0
        v_tick = (self.frame % 6) == 0
        v_drain = torch.where(v_tick, torch.where(is_max_temp, 2.0, 1.0), 0.0)
        v_drain = v_drain + (self.puppet_out | self.power_out).float()
        self.vent = torch.where(alive, (self.vent - v_drain).clamp(0.0, 500.0), self.vent)

        # #367/#368/#1114: a second at 0 ventilation flips a lowered monitor up and locks it for 200 frames; a second after
        # the lock ends it goes down again (no manual flips meanwhile).
        self.vent_force_timer = torch.where(alive & (self.vent_force_timer > 0), self.vent_force_timer - 1, self.vent_force_timer)
        no_air = alive & (self.vent <= 0.0) & (self.vent_force_timer == 0)
        if no_air.any():
            go_down = self._every("vent_down", no_air & (self.mon_state == MON_UP))
            go_up = self._every("vent_up", no_air & (self.mon_state == MON_DOWN))
            self.mon_state = torch.where(go_up, MON_FLIP_UP, self.mon_state)
            self.mon_timer = torch.where(go_up, self.MON_FLIP_FRAMES, self.mon_timer)
            self.lower_next &= ~go_up
            self.vent_force_timer = torch.where(go_up, 200, self.vent_force_timer)
            self.put_down |= go_down
            mon_up = alive & (self.mon_state == MON_UP)
            mon_down = alive & (self.mon_state == MON_DOWN)

        # Advance global clock (0..16200)
        self.frame = torch.where(alive, self.frame + 1, self.frame)
        f = self.frame
        tick_1s = (f % 60) == 0
        tick_05s = (f % 30) == 0
        tick_5s = (f % 300) == 0
        tick_6s = (f % 360) == 0
        tick_10s = (f % 600) == 0
        tick_13s = (f % 780) == 0
        tick_14s = (f % 840) == 0
        tick_15s = (f % 900) == 0
        tick_20s = (f % 1200) == 0
        tick_29s = (f % 1740) == 0
        tick_30s = (f % 1800) == 0
        tick_35s = (f % 2100) == 0
        tick_60s = (f % 3600) == 0

        cur_hour = f // HOUR_FRAMES  # 0..6
        hour_just_changed = alive & ((f % HOUR_FRAMES) == 0) & (f > 0)

        # ------------------------------------------------------------------
        # 3. Monitor Flip-Up & Flip-Down Hooks
        # ------------------------------------------------------------------
        # 3a. Flip-down started ("screen up?" -> 0, "Active 15" A=3): figurine swap (#1082) + RXQ (#1241-#1243)
        fd_now = alive & self.fd_hook
        self.fd_hook &= ~fd_now
        if fd_now.any():
            do_swap = fd_now & self.figurine_primed
            self.figurine_foxy = torch.where(do_swap, ~self.figurine_foxy, self.figurine_foxy)
            self.figurine_primed &= ~do_swap
            # Darkness starts a second with the screen down and another second later, and lasts 20 s
            rxq_trigger = fd_now & (~never_up) & self.rxq_primed & (~self.rxq_used)
            self.rxq_wait_t = torch.where(rxq_trigger, 120, self.rxq_wait_t)
            self.rxq_used |= rxq_trigger
            self.rxq_primed &= ~rxq_trigger

        # 3b. Flip-Up hooks
        if just_flipped_up.any():
            # Nightmare BB kills if standing when flipping camera up again!
            nbb_ai = self._effective_ai(CHAR_NIGHTMARE_BB)
            self._kill(just_flipped_up & (nbb_ai > 0) & self.nbb_standing, CHAR_NIGHTMARE_BB)
            # Otherwise rolls chance to stand up: Rand(1..40) < AI (equivalent to Rand(40) < AI-1 or Rand(40) < AI)
            nbb_roll = (self._rand_int(40, (N,)) + 1) < nbb_ai
            self.nbb_standing = torch.where(
                just_flipped_up & (nbb_ai > 0) & (~self.nbb_standing) & nbb_roll,
                True,
                self.nbb_standing,
            )
            self.nbb_f |= just_flipped_up  # #412

            # BB & JJ spawn in side vent on flip-up (BB has priority over JJ!)
            bb_ai = self._effective_ai(CHAR_BB)
            jj_ai = self._effective_ai(CHAR_JJ)
            bb_spawn = just_flipped_up & (bb_ai > 0) & (~self.side_vent) & (~self.bbjj_active[:, 0]) & (self.bb_disable_t == 0) & (
                (self._rand_int(30, (N,)) + 1) < bb_ai
            )
            bb_rt = (300 - bb_ai * 5).clamp(min=1)
            self.bbjj_active[:, 0] |= bb_spawn
            self.bbjj_timer[:, 0] = torch.where(bb_spawn, bb_rt, self.bbjj_timer[:, 0])
            self.bbjj_door_t[:, 0] = torch.where(bb_spawn, 0, self.bbjj_door_t[:, 0])

            jj_spawn = (
                just_flipped_up
                & (jj_ai > 0)
                & (~self.side_vent)  # #184
                & (~self.bbjj_active[:, 0])
                & (~self.bbjj_active[:, 1])
                & (self.jj_disable_t == 0)
                & ((self._rand_int(30, (N,)) + 1) < jj_ai)
            )
            jj_rt = (300 - jj_ai * 5).clamp(min=1)
            self.bbjj_active[:, 1] |= jj_spawn
            self.bbjj_timer[:, 1] = torch.where(jj_spawn, jj_rt, self.bbjj_timer[:, 1])
            self.bbjj_door_t[:, 1] = torch.where(jj_spawn, 0, self.bbjj_door_t[:, 1])

            # Golden Freddy spawn on flip-up (if not already in office): Rand(1..40) < AI + 1
            gf_ai = self._effective_ai(CHAR_GOLDEN_FREDDY)
            gf_spawn = just_flipped_up & (gf_ai > 0) & (~self.gf_active) & (~self.gf_f) & (
                (self._rand_int(40, (N,)) + 1) < (gf_ai + 1)
            )
            # EXACT Golden Freddy timer: 80 - AI frames! (10 at AI 70, 3 at AI 77!)
            gf_rt = (80 - gf_ai).clamp(min=2)
            self.gf_active |= gf_spawn
            self.gf_timer = torch.where(gf_spawn, gf_rt, self.gf_timer)

            # Phantom Mangle spawn: Rand(0..59) < AI
            pm_ai = self._effective_ai(CHAR_PHANTOM_MANGLE)
            pm_spawn = just_flipped_up & (pm_ai > 0) & (self.pmangle_office_t == 0) & (
                self._rand_int(60, (N,)) < pm_ai
            )
            self.pmangle_cam |= pm_spawn
            self.pmangle_stare_t = torch.where(pm_spawn, 0, self.pmangle_stare_t)

            # Phantom BB spawn (only if viewing SYS_CAMS!): Rand(0..49) < AI
            pbb_ai = self._effective_ai(CHAR_PHANTOM_BB)
            pbb_spawn = just_flipped_up & (pbb_ai > 0) & (self.sys_view == SYS_CAMS) & (self.pbb_hide_t == 0) & (
                self._rand_int(50, (N,)) < pbb_ai
            )
            self.pbb_cam |= pbb_spawn
            self.pbb_stare_t = torch.where(pbb_spawn, 0, self.pbb_stare_t)

            # Helpy spawn: Rand(1..40) < AI
            h_ai = self._effective_ai(CHAR_HELPY)
            h_spawn = just_flipped_up & (h_ai > 0) & (~self.helpy_active) & (self.helpy_horn_t == 0) & (
                (self._rand_int(40, (N,)) + 1) < h_ai
            )
            self.helpy_active |= h_spawn
            self.helpy_timer = torch.where(h_spawn, 0, self.helpy_timer)

            # Trash Gang No. 1 Crate spawn: Random(30 - AI) = 1, which can't happen from AI 29 on (Random of 1, 0 or less)
            tg_ai = self._effective_ai(CHAR_TRASH_GANG)
            tg_range = (30 - tg_ai).clamp(min=1)
            crate_spawn = just_flipped_up & (tg_ai > 0) & (tg_ai <= 28) & (~self.crate_active) & (
                (self._rand_float((N,)) * tg_range.float()).to(torch.int32) == 0
            )
            self.crate_active |= crate_spawn

            # Rockstar Freddy activates if armed
            rf_go = just_flipped_up & self.rf_armed & (~self.rf_active)
            self.rf_active |= rf_go
            self.rf_armed &= ~rf_go
            self.rf_timer = torch.where(rf_go, 0, self.rf_timer)
            self.rf_heater_t = torch.where(rf_go, 0, self.rf_heater_t)

            # Minireenas 2: spawn on cam up when primed; disappear on cam up after 2000 frames!
            mr_spawn = just_flipped_up & self.minireena_primed & (~self.minireena_active) & (~self.minireena_done)
            self.minireena_active |= mr_spawn
            self.minireena_primed &= ~mr_spawn
            self.minireena_timer = torch.where(mr_spawn, 0, self.minireena_timer)
            mr_leave = just_flipped_up & self.minireena_active & (self.minireena_timer >= 2000)
            self.minireena_active &= ~mr_leave
            self.minireena_done |= mr_leave

            # Funtime Foxy missed Showtime kills upon bringing camera up if stalled!
            self._kill(just_flipped_up & self.ftfoxy_missed, CHAR_FUNTIME_FOXY)

        # ------------------------------------------------------------------
        # 4. Individual & Grouped Animatronic Updates (All 50 + 6!)
        # ------------------------------------------------------------------
        # ---- [0] Freddy Fazbear ----
        fr_ai = self._effective_ai(CHAR_FREDDY)
        fr_on = alive & (fr_ai > 0)
        if fr_on.any():
            fr_add = (self._rand_float((N,)) * fr_ai.float()).floor() + ((self.temp - 60.0) / 5.0).floor()
            self.freddy_prog = torch.where(fr_on & tick_1s, self.freddy_prog + fr_add, self.freddy_prog)
            # #725: a second of closed left door at stage >= 4 sends him back
            blocked = self._every("freddy", fr_on & (self.freddy_prog >= 400.0) & self.left_door)
            if blocked.any():
                self.freddy_prog = torch.where(blocked, 0.0, self.freddy_prog)
                self.faz_coins = torch.where(blocked, self.faz_coins + 1, self.faz_coins)
                self._add_shaping(blocked, 0.5)
            self._kill(fr_on & (self.freddy_prog >= 500.0) & mon_up & (~self.left_door), CHAR_FREDDY)

        # ---- [1] Bonnie & [3] Foxy ----
        bon_ai = self._effective_ai(CHAR_BONNIE)
        fox_ai = self._effective_ai(CHAR_FOXY)
        # Figurine owner rules: only Foxy -> Foxy (#1086), only Bonnie -> Bonnie (#1087)
        self.figurine_foxy = torch.where(alive & (fox_ai > 0) & (bon_ai == 0), True, self.figurine_foxy)
        self.figurine_foxy = torch.where(alive & (bon_ai > 0) & (fox_ai == 0), False, self.figurine_foxy)
        both_gone = alive & (bon_ai == 0) & (fox_ai == 0)  # #1079: figurine hidden
        self.figurine_foxy &= ~both_gone
        self.figurine_primed &= ~both_gone
        bf_both = alive & (bon_ai > 0) & (fox_ai > 0)
        if bf_both.any():
            open_ = bf_both & (~self.figurine_primed)  # one clock for the raised, one for the lowered screen
            can_prime = self._every("fig_up", open_ & mon_up) | self._every("fig_down", open_ & mon_down)
            prime_hit = can_prime & (self._rand_int(3, (N,)) == 0)
            self.figurine_primed |= prime_hit

        viewing_cove = mon_up & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_05_PIRATE_COVE)
        # #1088 sets the scramble only when it is 0 (not refilled while Bonnie is watched); #1091 counts it down the same tick
        newly_scr = viewing_cove & (bon_ai > 0) & (~self.figurine_foxy) & (self.bonnie_scramble_t == 0)
        if newly_scr.any():
            self.bonnie_scramble_t = torch.where(newly_scr, 300 + bon_ai * 20, self.bonnie_scramble_t)
            self._add_shaping(newly_scr, -0.05)  # the 10 s camera scramble is already a real cost
        self.bonnie_scramble_t = (self.bonnie_scramble_t - 1).clamp(min=0)

        fox_on = alive & (fox_ai > 0)
        if fox_on.any():
            # #1093: watching resets only before stage 4; #1094/#1101: Bonnie-owned figurine still advances from stage 4
            watching_foxy = viewing_cove & self.figurine_foxy & (self.foxy_stage < 4) & (self.bonnie_scramble_t == 0)
            fx_cost = float(self.cfg.foxy_cost) > 0.0  # expected-threshold cost replaces the three old Foxy terms
            f_before, g_before = self.foxy_prog.clone(), self.foxy_stage.clone()
            attempt = torch.zeros_like(fox_on)
            if self.cfg.shaping_weight != 0.0 and not fx_cost:  # training aid: a timely Pirate Cove check pays for the progress it erases
                self._step_shaping += (fox_on & watching_foxy).float() * 0.001 * self.foxy_prog
            self.foxy_prog = torch.where(watching_foxy, 0.0, self.foxy_prog)
            self.foxy_h = torch.where(watching_foxy, 0, self.foxy_h)

            fox_act = fox_on & (self.foxy_stage < 10)
            # #1094: Foxy's figurine adds 1 + H (also right after a #1093 reset)
            self.foxy_prog = torch.where(fox_act & self.figurine_foxy, self.foxy_prog + (1 + self.foxy_h).float(), self.foxy_prog)
            fox_thresh = (1000 - fox_ai * 10).clamp(min=50).float()
            ready_adv = fox_on & (self.foxy_stage < 10) & (self.foxy_prog > fox_thresh)
            attempt = ready_adv
            if ready_adv.any():
                self.foxy_prog = torch.where(ready_adv, 0.0, self.foxy_prog)
                adv_hit = ready_adv & (self._rand_int(3, (N,)) < 2)
                self.foxy_stage = torch.where(adv_hit, (self.foxy_stage + 1).clamp(max=10), self.foxy_stage)
                self.foxy_h = torch.where(adv_hit, (self.foxy_h + 1).clamp(max=3), self.foxy_h)  # #1095, clamped by #1102
                if not fx_cost:
                    self._add_shaping(adv_hit, -1.0)  # training aid: each missed Pirate Cove check costs now
                # Stage 4 is the point of no return (#1093); its kill lands ~100 s later, out of gamma's reach
                self._add_shaping(adv_hit & (self.foxy_stage == 4), -float(self.cfg.foxy_s4_penalty))
            # #1101 (Bonnie's figurine, stage >= 4) runs after the #1095/#1096 threshold test
            self.foxy_prog = torch.where(fox_act & (~self.figurine_foxy) & (self.foxy_stage >= 4), self.foxy_prog + 1.0, self.foxy_prog)
            if self.cfg.shaping_weight != 0.0 and fx_cost:  # expected stage progress, docs/FOXY_PLATEAU.md §3
                d_ = fox_thresh + 1.0
                self._step_shaping -= (fox_on & (g_before < 9)).float() * float(self.cfg.foxy_cost) * (2.0 / 3.0) * (
                    attempt.float() + (self.foxy_prog - f_before) / d_)
            elif self.cfg.shaping_weight != 0.0:  # dense danger shaping (zero on pure stages)
                self._step_shaping -= fox_on.float() * 0.01 * self.foxy_stage.clamp(max=9).float() / 9.0
        # #1103-#1107: with the screen up, each part for a reached stage is shown (and stays)
        pp = (self.foxy_stage - 3).clamp(0, 5)
        self.foxy_parts = torch.where(alive & mon_up, torch.maximum(self.foxy_parts, pp), self.foxy_parts)
        # Stage >= 9 (#1100) checks only the stage: 1/10 per fully-up frame, even after a Death Coin
        exposed = alive & (self.foxy_stage >= 9) & mon_up
        if self.cfg.foxy_soft:
            self.death_cause = torch.where(exposed & (self.death_cause < 0), FOXY_RISK, self.death_cause)
        else:
            self._kill(exposed & (self._rand_int(10, (N,)) == 0), CHAR_FOXY)

        # ---- [2] Chica ----
        ch_ai = self._effective_ai(CHAR_CHICA)
        ch_on = alive & (ch_ai > 0)
        if ch_on.any():
            ch_check = ch_on & tick_15s & (self.chica_stage < 2)
            if ch_check.any():
                # #786: GMB on blocks the advance roll
                unhappy = ch_check & (~gmb_on) & (self._rand_int(40, (N,)) < ch_ai)
                self.chica_stage = torch.where(unhappy, self.chica_stage + 1, self.chica_stage)
            self._kill(ch_on & (self.chica_stage >= 2) & mon_up & tick_05s & (self._rand_int(5, (N,)) == 0), CHAR_CHICA)

        # ---- [4] Toy Freddy ----
        tf_ai = self._effective_ai(CHAR_TOY_FREDDY)
        tf_on = alive & (tf_ai > 0)
        if tf_on.any():
            viewing_tf = mon_up & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_08_TOY_FREDDY)
            blocked_hugs = self.tf_mrhugs_door == self.tf_closed_door
            # Every 10s (Mr. Hugs blocked): Rand(30) < AI picks a new door (0..2); frozen while the monitor is up with
            # "viewing cam" = 8 on any system (#864/#865)
            tf_frozen = mon_up & (self.cam_id == CAM_08_TOY_FREDDY)
            tf_move = tf_on & (~self.tf_gameover) & tick_10s & (~tf_frozen) & blocked_hugs & (self._rand_int(30, (N,)) < tf_ai)
            if tf_move.any():
                self.tf_mrhugs_door = torch.where(tf_move, self._rand_int(3, (N,)), self.tf_mrhugs_door)
            # Count unblocked frames
            self.tf_open_t = torch.where(
                tf_on & (~self.tf_gameover),
                torch.where(blocked_hugs, 0, self.tf_open_t + 1),
                self.tf_open_t,
            )
            tf_limit = (1000 - tf_ai * 5).clamp(min=60)
            self.tf_gameover |= tf_on & (~viewing_tf) & (self.tf_open_t > tf_limit)
            self._kill(tf_on & self.tf_gameover & mon_up & tick_05s & (self._rand_int(10, (N,)) == 0), CHAR_TOY_FREDDY)

        # ---- [5, 6] Toy Bonnie & Toy Chica ----
        tb_ai = self._effective_ai(CHAR_TOY_BONNIE)
        tc_ai = self._effective_ai(CHAR_TOY_CHICA)
        tb_sp = alive & (tb_ai > 0) & tick_15s & (~self.tbc_active[:, 0]) & (self._rand_int(60, (N,)) < tb_ai)
        tc_sp = alive & (tc_ai > 0) & tick_14s & (~self.tbc_active[:, 1]) & (self._rand_int(60, (N,)) < tc_ai)
        if tb_sp.any():
            self.tbc_active[:, 0] |= tb_sp
            self.tbc_timer[:, 0] = torch.where(tb_sp, 0, self.tbc_timer[:, 0])
            self.tbc_leave[:, 0] = torch.where(tb_sp, self._rand_int(100, (N,)), self.tbc_leave[:, 0])
        if tc_sp.any():
            self.tbc_active[:, 1] |= tc_sp
            self.tbc_timer[:, 1] = torch.where(tc_sp, 0, self.tbc_timer[:, 1])
            self.tbc_leave[:, 1] = torch.where(tc_sp, self._rand_int(100, (N,)), self.tbc_leave[:, 1])

        tbc_act = alive.unsqueeze(1) & self.tbc_active
        if tbc_act.any():
            self.tbc_timer = torch.where(tbc_act, self.tbc_timer + 1, 0)
            # Wearing mask: +1/frame (+2 looking right for TB, +3 looking left for TC)
            # #623-#626: +1 per frame, plus 1 (TB) / 2 (TC) while the screen-fixed look target overlaps the Toy at this pan
            tbx, tcx = self._toy_x(0), self._toy_x(1)
            lk_tb = self._overlap(tbx + TOY_BONNIE_LOOK[0], tbx + TOY_BONNIE_LOOK[1], TOY_K, *LOOK_TARGET_SCREEN) > 0.0
            lk_tc = self._overlap(tcx + TOY_CHICA_LOOK[0], tcx + TOY_CHICA_LOOK[1], TOY_K, *LOOK_TARGET_SCREEN) > 0.0
            inc_tb = torch.where(mask_on, torch.where(lk_tb, 2, 1), 0)
            inc_tc = torch.where(mask_on, torch.where(lk_tc, 3, 1), 0)
            inc = torch.stack([inc_tb, inc_tc], dim=1)
            self.tbc_leave = torch.where(tbc_act, self.tbc_leave + inc, 0)
            left = tbc_act & (self.tbc_leave > 200)
            if left.any():
                self.tbc_active &= ~left
                self.tbc_timer = torch.where(left, 0, self.tbc_timer)
                self._add_shaping(left.any(dim=1), 0.5)
            self._kill(self.tbc_active[:, 0] & (self.tbc_timer[:, 0] > 300), CHAR_TOY_BONNIE)
            self._kill(self.tbc_active[:, 1] & (self.tbc_timer[:, 1] > 300), CHAR_TOY_CHICA)

        # ---- [7, 10, 14, 30, 45] Vent Crawlers (Batched (N, 5)) ----
        # Decompiled #500-#554, #585-#604: path movements with a speed reset at every node, 6 s speed rolls, door/snare
        # blocks on a free-running 0.5 s tick, end-of-vent counter (counts even with the door shut, #527-#531).
        v_ai = torch.where(self.deleted[:, self._vent_char_ids], 0, self.ai[:, self._vent_char_ids])
        v_on = alive.unsqueeze(1) & (v_ai > 0)
        # Don't advance Mangle if already in office, or W.Chica if already jammed
        v_crawling = v_on.clone()
        v_crawling[:, 0] &= ~self.mangle_in_office
        v_crawling[:, 1] &= ~self.wchica_jammed
        pf_force = self.pfreddy_js_t == (PF_SCARE_FRAMES - PF_FORCE_OFFSET)  # alpha == 40 (#533/#537/#539/#541/#594)
        self.ennard_squeak = torch.where(alive, False, self.ennard_squeak)
        self.molten_laugh = torch.where(alive, False, self.molten_laugh)
        self.ennard_vis_t = torch.where(alive, (self.ennard_vis_t - 1).clamp(min=0), self.ennard_vis_t)
        if v_crawling.any():
            if tick_6s.any():
                half_ai = (v_ai // 2).clamp(min=1).float()
                base_add = torch.tensor([1.0, 1.0, 1.0, 1.0, 2.0], device=dev).unsqueeze(0)
                new_spd = (self._rand_float((N, 5)) * half_ai).floor() + base_add
                upd = v_crawling & tick_6s.unsqueeze(1)
                self.vent_speed = torch.where(upd, new_spd, self.vent_speed)

            vpath = self.vent_path.long()
            path_len = self._vent_path_lens[vpath]  # (N, 5)
            moving = v_crawling & (self.vent_pos < path_len)
            old_pos = self.vent_pos
            self.vent_pos = torch.where(moving, (self.vent_pos + self.vent_speed / float(FPS)).clamp(max=path_len), self.vent_pos)
            enn_moved = moving[:, 3] & (self.vent_pos[:, 3].floor() > old_pos[:, 3].floor())
            self.ennard_vis_t = torch.where(enn_moved, 20, self.ennard_vis_t)

            # Every node resets the speed to the node speed
            nseg = self._vent_nseg[vpath]
            node_spd = self._vent_corner_spd.unsqueeze(0).expand(N, 5)
            for _ in range(int(max(VENT_NSEG)) - 1):
                seg_end = self._vent_seg_end[vpath, self.vent_seg.long().clamp(max=5)]
                adv = moving & (self.vent_seg < nseg - 1) & (self.vent_pos >= seg_end)
                if not adv.any():
                    break
                self.vent_seg = torch.where(adv, self.vent_seg + 1, self.vent_seg)
                self.vent_speed = torch.where(adv, node_spd, self.vent_speed)

            # Vent snare (72%..84% of the selected path, Mangle & W.Chica only): half a second on it
            on_snare = (
                moving
                & self._vent_snare_aff.unsqueeze(0)
                & (self.vent_path == self.vent_snare.unsqueeze(1))
                & (self.vent_pos >= 0.72 * path_len)
                & (self.vent_pos <= 0.84 * path_len)
            )
            snare_rst = torch.zeros_like(on_snare)
            mangle_on = on_snare[:, :1] & (self.vent_path[:, :1] == torch.arange(3, device=dev))
            snare_rst[:, 0] = self._every("snare", mangle_on).any(dim=1)
            snare_rst[:, 1] = self._every("snare_wc", on_snare[:, 1])
            at_end = v_crawling & (~snare_rst) & (self.vent_pos >= path_len)
            self.ennard_squeak = torch.where(alive, at_end[:, 3], self.ennard_squeak)
            self.molten_laugh = torch.where(alive, at_end[:, 4], self.molten_laugh)
            self.vent_wait = torch.where(at_end, self.vent_wait + 1, self.vent_wait)
            fv_closed = self.front_vent.unsqueeze(1)
            door_rst = torch.zeros_like(at_end)  # #542-#545: Mangle has no door block, he waits at the end
            door_rst[:, 1:] = self._every("vent_door", (at_end & fv_closed)[:, 1:])
            open_end = at_end & (~fv_closed)
            self.mangle_in_office |= open_end[:, 0] & (mon_up | pf_force)
            jammed = self.wchica_jammed.clone()
            self.wchica_jammed |= open_end[:, 1] & (mon_up | pf_force)
            for idx_v, cid in ((3, CHAR_ENNARD), (2, CHAR_SPRINGTRAP), (4, CHAR_MOLTEN_FREDDY)):
                # #535-#544 only ask how long he has waited, not where he is, and nobody clamps 400 - 10 x AI: from AI 41 on even a wait of 0 is
                # longer than that, and any raise with the front vent open is death
                wait_lim = 400 - v_ai[:, idx_v] * 10
                anywhere = (v_ai[:, idx_v] > 40) & (~self.front_vent) & (~jammed)
                trig = mon_up | (pf_force & ((~mon_up) if idx_v == 3 else torch.ones_like(mon_up)))
                k_cond = ((open_end[:, idx_v] & (~self.wchica_jammed) & (self.vent_wait[:, idx_v] > wait_lim)) | anywhere) & trig
                self._kill(k_cond, cid)

            v_reset = snare_rst | door_rst
            if v_reset.any():
                self.vent_pos = torch.where(v_reset, 0.0, self.vent_pos)
                self.vent_seg = torch.where(v_reset, 0, self.vent_seg)
                self.vent_wait = torch.where(v_reset, 0, self.vent_wait)
                self.vent_snare_t = torch.where(v_reset, 0, self.vent_snare_t)
                self.vent_door_t = torch.where(v_reset, 0, self.vent_door_t)
                self.vent_speed = torch.where(v_reset, node_spd, self.vent_speed)
                self.vent_path[:, 0] = torch.where(v_reset[:, 0], self._rand_int(3, (N,)), self.vent_path[:, 0])
                self.faz_coins += v_reset.sum(dim=1).to(torch.int32)
                self._add_shaping(snare_rst.sum(dim=1).float() > 0, 0.4)
                self._add_shaping(door_rst.sum(dim=1).float() > 0, 0.5)

        # Mangle in office (1/30 per 1s on MON_UP) & W.Chica jammed (1/15 per 1s on MON_UP)
        self._kill(self._every("mangle", alive & self.mangle_in_office & mon_up) & (self._rand_int(30, (N,)) == 0), CHAR_MANGLE)
        self._kill(self._every("wchica", alive & self.wchica_jammed & mon_up) & (self._rand_int(15, (N,)) == 0), CHAR_WITHERED_CHICA)

        # ---- [8, 9] BB & JJ ----
        self.bb_disable_t = (self.bb_disable_t - 1).clamp(min=0)
        self.jj_disable_t = (self.jj_disable_t - 1).clamp(min=0)
        bbjj_act = alive.unsqueeze(1) & self.bbjj_active
        if bbjj_act.any():
            sv_c = self.side_vent.unsqueeze(1)
            bonk = self._every("bbjj", bbjj_act & sv_c)  # #193/#194: half a second of closed side vent
            if bonk.any():
                self.bbjj_active &= ~bonk
                self.bbjj_timer = torch.where(bonk, 0, self.bbjj_timer)
                self.bbjj_door_t = torch.where(bonk, 0, self.bbjj_door_t)
                c_gain = bonk.sum(dim=1).to(torch.int32)
                self.faz_coins += c_gain
                self._add_shaping(c_gain > 0, 0.35)

            still = alive.unsqueeze(1) & self.bbjj_active & (~sv_c)
            self.bbjj_timer = torch.where(still, (self.bbjj_timer - 1).clamp(min=0), self.bbjj_timer)
            bb_enter = still[:, 0] & (self.bbjj_timer[:, 0] <= 0) & mon_up
            if bb_enter.any():
                self.bbjj_active[:, 0] &= ~bb_enter
                self.bbjj_active[:, 1] &= ~bb_enter  # BB deletes JJ!
                self.bb_disable_t = torch.where(bb_enter, 600, self.bb_disable_t)
            jj_enter = still[:, 1] & (~bb_enter) & (self.bbjj_timer[:, 1] <= 0) & mon_up
            if jj_enter.any():
                self.bbjj_active[:, 1] &= ~jj_enter
                self.jj_disable_t = torch.where(jj_enter, 500, self.jj_disable_t)

        # ---- [11] Withered Bonnie ----
        wb_ai = self._effective_ai(CHAR_WITHERED_BONNIE)
        wb_on = alive & (wb_ai > 0)
        if wb_on.any():
            wb_sp = wb_on & tick_13s & mon_up & (~self.wbonnie_active) & (self._rand_int(30, (N,)) < wb_ai)
            self.wbonnie_active |= wb_sp
            self.wbonnie_timer = torch.where(wb_sp, 0, self.wbonnie_timer)
            self.wbonnie_mask_t = torch.where(wb_sp, 0, self.wbonnie_mask_t)

            wb_act = wb_on & self.wbonnie_active
            if wb_act.any():
                self.wbonnie_timer = torch.where(wb_act, self.wbonnie_timer + 1, 0)
                self.wbonnie_mask_t = torch.where(wb_act & mask_on, self.wbonnie_mask_t + 1, self.wbonnie_mask_t)
                leave1 = wb_act & mask_on & (self._rand_int(30, (N,)) == 0)
                leave2 = wb_act & (self.wbonnie_mask_t >= 60) & (self._rand_int(30, (N,)) == 0)
                wb_left = leave1 | leave2
                if wb_left.any():
                    self.wbonnie_active &= ~wb_left
                    self.wbonnie_timer = torch.where(wb_left, 0, self.wbonnie_timer)
                    self.wbonnie_mask_t = torch.where(wb_left, 0, self.wbonnie_mask_t)
                    self._add_shaping(wb_left, 0.5)
                wb_lim = (250 - wb_ai * 4).clamp(min=0)
                self._kill(wb_on & self.wbonnie_active & (self.wbonnie_timer > wb_lim), CHAR_WITHERED_BONNIE)

        # ---- [12] Marionette (Puppet) ----
        pup_ai = self._effective_ai(CHAR_MARIONETTE)
        pup_on = alive & (pup_ai > 0)
        if pup_on.any():
            # Manual winding on CAM 04: +10 every 0.3s (18 frames)
            winding_manual = (
                pup_on
                & (~self.puppet_out)
                & mon_up
                & (~self.power_out)  # #348-#349 need power
                & (self.sys_view == SYS_CAMS)
                & (self.cam_id == CAM_04_KITCHEN)
                & (a_mon == MACT_WIND_MUSIC_BOX)
            )
            man_tick = self._every("wind", winding_manual)
            self.music_box = torch.where(man_tick, (self.music_box + 10.0).clamp(max=100.0), self.music_box)

            # GMB winds +5 every 1s (and stops drain!)
            gmb_wind = self._every("gmb", pup_on & (~self.puppet_out) & gmb_on & (self.music_box < 100.0))
            self.music_box = torch.where(gmb_wind, (self.music_box + 5.0).clamp(max=100.0), self.music_box)

            # Drain every 0.5s when NOT manually wound and NOT GMB: -(AI // 10 + 1)
            draining = self._every("box", pup_on & (~self.puppet_out) & (~winding_manual) & (~gmb_on))
            if draining.any():
                drain_amt = ((pup_ai // 10) + 1).float()
                self.music_box = torch.where(draining, (self.music_box - drain_amt).clamp(min=0.0), self.music_box)
            self.puppet_out |= pup_on & (self.music_box <= 0.0)

            # #280: escaped -> 1/3 kill per second of raised monitor
            self._kill(self._every("puppet", pup_on & self.puppet_out & mon_up) & (self._rand_int(3, (N,)) == 0), CHAR_MARIONETTE)

        # ---- [13] Golden Freddy (#162-#168, #966) ----
        # Rolls on a raise while F = 0; counts down (setting F) only while the monitor is fully down; F = 1 lets a raise,
        # a flip-down start or the mask dispel her (the raise keeps F until the next flip-down/mask clears it).
        gf_act = alive & self.gf_active
        gf_clear = fd_now | mask_on
        gf_despawn = gf_act & self.gf_f & (just_flipped_up | gf_clear)
        if gf_despawn.any():
            self.gf_active &= ~gf_despawn
            self.gf_timer = torch.where(gf_despawn, 0, self.gf_timer)
            self._add_shaping(gf_despawn, 0.5)
        gf_tick = gf_act & (~gf_despawn) & mon_down
        self.gf_timer = torch.where(gf_tick, self.gf_timer - 1, self.gf_timer)
        self._kill(gf_tick & (self.gf_timer <= 1), CHAR_GOLDEN_FREDDY)  # #168: E reaches 1
        self.gf_f = torch.where(gf_tick, True, self.gf_f)
        self.gf_f = torch.where((gf_despawn | (alive & (~gf_act) & self.gf_f)) & gf_clear, False, self.gf_f)

        # ---- [15, 16, 17] Phantoms ----
        # Phantom Mangle
        self.pmangle_office_t = (self.pmangle_office_t - 1).clamp(min=0)
        if self.pmangle_cam.any():
            pm_desp = self.pmangle_cam & (tab_clk | (~mon_up))  # #374-#376
            self.pmangle_cam &= ~pm_desp
            self.pmangle_stare_t = torch.where(self.pmangle_cam & mon_up, self.pmangle_stare_t + 1, 0)
            pm_trig = self.pmangle_cam & (self.pmangle_stare_t > 51)
            if pm_trig.any():
                pm_ai = self._effective_ai(CHAR_PHANTOM_MANGLE)
                self.pmangle_cam &= ~pm_trig
                self.pmangle_stare_t = torch.where(pm_trig, 0, self.pmangle_stare_t)
                self.pmangle_office_t = torch.where(pm_trig, 400 + pm_ai * 10, self.pmangle_office_t)
                self.put_down |= pm_trig

        # None of the light's events asks for the screen (#326, #410, #414, #771); the bridge lets go of it as soon as the screen rises
        lit = self.flashlight & ((self.mon_state == MON_DOWN) | ((self.mon_state == MON_FLIP_DOWN) & bool(self.cfg.flip_light)))
        # Phantom Freddy
        pf_ai = self._effective_ai(CHAR_PHANTOM_FREDDY)
        pf_on = alive & (pf_ai > 0)
        if pf_on.any():
            self.pfreddy_js_t = torch.where(self.pfreddy_js_t > 0, self.pfreddy_js_t - 1, 0)
            pf_flash = pf_on & lit
            # (#326: after a scare, at 1000, light only stops his clock)
            self.pfreddy_val = torch.where(pf_flash & (self.pfreddy_val < 400.0), self.pfreddy_val + 5.0, self.pfreddy_val)
            pf_drain_250 = self._every("pf", pf_on & (~pf_flash))
            self.pfreddy_val = torch.where(pf_drain_250, self.pfreddy_val - ((pf_ai // 5) + 1).float(), self.pfreddy_val)
            pf_drain_heat = self._every("pf_hot", pf_on & (~pf_flash) & is_max_temp)
            self.pfreddy_val = torch.where(pf_drain_heat, self.pfreddy_val - 1.0, self.pfreddy_val)
            pf_js = pf_on & (self.pfreddy_val <= 0.0)
            if pf_js.any():
                self.pfreddy_val = torch.where(pf_js, 1000.0, self.pfreddy_val)
                self.pfreddy_js_t = torch.where(pf_js, PF_SCARE_FRAMES, self.pfreddy_js_t)

        # Phantom BB
        self.pbb_js_t = (self.pbb_js_t - 1).clamp(min=0)
        self.pbb_hide_t = (self.pbb_hide_t - 1).clamp(min=0)
        pbb_check = self.pbb_cam.clone()  # from AI 50 on he scares in the very loop of the raise, before any click on the map (#733-#739)
        if pbb_check.any():
            pbb_desp = pbb_check & (~just_flipped_up) & (map_clk | (~mon_up) | (self.sys_view != SYS_CAMS))  # #661
            self.pbb_cam &= ~pbb_desp
            pbb_active_now = pbb_check & self.pbb_cam
            self.pbb_stare_t = torch.where(pbb_active_now & mon_up, self.pbb_stare_t + 1, torch.where(pbb_desp, 0, self.pbb_stare_t))
            pbb_ai = self._effective_ai(CHAR_PHANTOM_BB)
            pbb_lim = (100 - pbb_ai * 2).clamp(min=0)
            pbb_trig = pbb_active_now & (self.pbb_stare_t > pbb_lim)
            if pbb_trig.any():
                self.pbb_cam &= ~pbb_trig
                self.pbb_stare_t = torch.where(pbb_trig, 0, self.pbb_stare_t)
                self.pbb_js_t = torch.where(pbb_trig, PBB_SCARE_FRAMES, self.pbb_js_t)
                self.pbb_hide_t = torch.where(pbb_trig, PBB_HIDE_FRAMES, self.pbb_hide_t)
                self.put_down |= pbb_trig

        # ---- [18] Nightmare Freddy ----
        nf_ai = self._effective_ai(CHAR_NIGHTMARE_FREDDY)
        nf_on = alive & (nf_ai > 0)
        if nf_on.any():
            add_f = nf_on & mon_up & tick_1s & (self._rand_int(30, (N,)) < nf_ai)  # #764: free-running 1 s tick while up
            self.freddles = torch.where(add_f, self.freddles + 1, self.freddles)
            # Flashlight clears Freddles: 1/20 (1-2), 1/10 (3+)
            fl_nf = nf_on & lit & (self.freddles > 0)
            if fl_nf.any():
                prob = torch.where(self.freddles >= 3, 0.1, 0.05)
                clr = fl_nf & (self._rand_float((N,)) < prob)
                self.freddles = torch.where(clr, (self.freddles - 1).clamp(min=0), self.freddles)
            self._kill(nf_on & (self.freddles >= 7) & mon_up, CHAR_NIGHTMARE_FREDDY)  # #772

        # ---- [19, 23, 27] Plushie Trio (N, 3) ----
        pl_ai = torch.where(self.deleted[:, self._plush_char_ids], 0, self.ai[:, self._plush_char_ids])
        pl_on = alive.unsqueeze(1) & (pl_ai > 0) & (~self.plush_bought)
        if hour_just_changed.any():
            # Each scheduled hour replaces the current threat, even if the new one is bought or absent (#986-#992)
            for k in range(3):
                hr_k = hour_just_changed & (self.plush_spawn_hour[:, k] == cur_hour)
                if hr_k.any():
                    self.plush_current = torch.where(hr_k, self._plush_game_id[k], self.plush_current)
                    self.plush_active &= ~hr_k.unsqueeze(1)
                    sp_k = hr_k & pl_on[:, k]
                    self.plush_active[:, k] |= sp_k
                    self.plush_grace[:, k] = torch.where(sp_k, 1200, self.plush_grace[:, k])  # 20s grace
        self.plush_active &= ~(alive.unsqueeze(1) & (~pl_on))
        if self.plush_active.any():
            on_c2 = (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_02_RIGHT_HALL)
            for k in range(3):
                act_k = pl_on[:, k] & self.plush_active[:, k]
                self.plush_grace[:, k] = torch.where(act_k & (self.plush_grace[:, k] > 0), self.plush_grace[:, k] - 1, self.plush_grace[:, k])
                # #997-#1002: kills after the grace with the monitor up unless viewing CAM 02
                self._kill(act_k & (self.plush_grace[:, k] <= 0) & mon_up & (~on_c2), int(PLUSH_CHARS[k]))

        # ---- [20, 21] Nightmare Fredbear (left) & Nightmare (right) ----
        nfb_ai = torch.stack([self._effective_ai(CHAR_NIGHTMARE_FREDBEAR), self._effective_ai(CHAR_NIGHTMARE)], dim=1)
        nfb_on = alive.unsqueeze(1) & (nfb_ai > 0)
        if nfb_on.any():
            sp = nfb_on & tick_5s.unsqueeze(1) & mon_up.unsqueeze(1) & (~self.nfbnm_active) & (
                (self._rand_int(40, (N, 2)) + 1) < nfb_ai
            )
            if sp.any():
                rt = (300 - nfb_ai * 5).clamp(min=1)
                self.nfbnm_active |= sp
                self.nfbnm_timer = torch.where(sp, rt, self.nfbnm_timer)
                self.nfbnm_door_t = torch.where(sp, 0, self.nfbnm_door_t)
            act = nfb_on & self.nfbnm_active
            if act.any():
                # #271-#279: the eyes timer runs regardless of the door; half a second of closed door clears them
                doors_lr = torch.stack([self.left_door, self.right_door], dim=1)
                self.nfbnm_timer = torch.where(act & (self.nfbnm_timer > 0), self.nfbnm_timer - 1, self.nfbnm_timer)
                bonk = self._every("nfb", act & doors_lr)
                if bonk.any():
                    self.nfbnm_active &= ~bonk
                    self.nfbnm_timer = torch.where(bonk, 0, self.nfbnm_timer)
                    self.nfbnm_door_t = torch.where(bonk, 0, self.nfbnm_door_t)
                    c_g = bonk.sum(dim=1).to(torch.int32)
                    self.faz_coins += c_g
                    self._add_shaping(c_g > 0, 0.5)
                still = act & (~bonk)
                self._kill(still[:, 0] & (self.nfbnm_timer[:, 0] <= 0) & mon_up, CHAR_NIGHTMARE_FREDBEAR)
                self._kill(still[:, 1] & (self.nfbnm_timer[:, 1] <= 0) & mon_up, CHAR_NIGHTMARE)

        # ---- [22] Jack-O-Chica ----
        joc_ai = self._effective_ai(CHAR_JACK_O_CHICA)
        joc_on = alive & (joc_ai > 0)
        if joc_on.any():
            hot = self._every("joc", joc_on & (self.temp > 90.0))
            add_j = (self._rand_float((N,)) * joc_ai.float()).floor() * 2.0
            self.joc_prog = torch.where(hot, self.joc_prog + add_j, self.joc_prog)
            cool_block = joc_on & self.left_door & self.right_door & (self.temp < 100.0)
            self.joc_prog = torch.where(cool_block, (self.joc_prog - 10.0).clamp(min=-50.0), self.joc_prog)
            self._kill(joc_on & (self.joc_prog > 500.0), CHAR_JACK_O_CHICA)
            if self.cfg.shaping_weight != 0.0:  # dense danger shaping (zero on pure stages)
                self._step_shaping -= joc_on.float() * (
                    0.01 * (self.joc_prog / 500.0).clamp(0.0, 1.0) + (self.temp > 90.0).float() * 0.003
                )

        # ---- [24] Nightmarionne ----
        nm_ai = self._effective_ai(CHAR_NIGHTMARIONNE)
        nm_on = alive & (nm_ai > 0)
        if nm_on.any():
            re_loc = self._every("nm", nm_on & (self.nm_vis >= 255.0))
            self.nm_zone = torch.where(re_loc, self._rand_int(6, (N,)) + 1, self.nm_zone)
            overlap = nm_on & (self.cursor_zone == self.nm_zone) & (self.nm_zone <= 4)
            # Cannot gain visibility while in cameras, won't fade if cursor overlapping
            dec_vis = overlap & (~mon_up)
            inc_vis = nm_on & (~overlap)
            self.nm_vis = torch.where(
                dec_vis,
                (self.nm_vis - ((nm_ai // 5) + 1).float()).clamp(min=0.0),
                torch.where(inc_vis, (self.nm_vis + 1.0).clamp(max=255.0), self.nm_vis),
            )
            self._kill(nm_on & (self.nm_vis <= 0.0), CHAR_NIGHTMARIONNE)

        # ---- [25] Nightmare BB ----
        nbb_ai = self._effective_ai(CHAR_NIGHTMARE_BB)
        nbb_on = alive & (nbb_ai > 0)
        if nbb_on.any():
            # #407/#411/#412: the screen-fixed light target must overlap his current pose at this pan (standing scroll
            # >= 254, slumped 337-372 or >= 385). Laying him down clears F until the next raise; a lit slumped NBB with F = 1 kills.
            # (in the first two frames of the flip-down the office's view isn't back yet and the light misses him)
            fl_nbb = nbb_on & lit & ~((self.mon_state == MON_FLIP_DOWN) & (self.mon_timer > self.MON_FLIP_FRAMES - 2))
            sc = self.scroll
            lie_lit = ((sc >= NBB_HIT_LIE[0][0]) & (sc <= NBB_HIT_LIE[0][1])) | (sc >= NBB_HIT_LIE[1][0])
            nbb_stand_flash = fl_nbb & self.nbb_standing & (sc >= NBB_HIT_STAND)
            nbb_kill = fl_nbb & (~self.nbb_standing) & self.nbb_f & lie_lit
            if nbb_stand_flash.any():
                self.nbb_standing &= ~nbb_stand_flash
                self.nbb_f &= ~nbb_stand_flash
                self._add_shaping(nbb_stand_flash, 0.4)
            self._kill(nbb_kill, CHAR_NIGHTMARE_BB)

        # ---- [26] Old Man Consequences (OMC) ----
        omc_ai = self._effective_ai(CHAR_OMC)
        omc_on = alive & (omc_ai > 0)
        self.omc_lock_t = (self.omc_lock_t - 1).clamp(min=0)
        if omc_on.any():
            sp = self._every("omc", omc_on & (~self.omc_active) & (self.omc_lock_t == 0)) & (self._rand_int(30, (N,)) < omc_ai)
            if sp.any():
                raw_t = 250 - omc_ai * 5
                if unlocked:
                    omc_t = raw_t.clamp(min=1)  # #334: from AI 50 on he is gone, and the monitor locked, in the loop in which he came
                    self.omc_active |= sp
                    self.omc_timer = torch.where(sp, omc_t, self.omc_timer)
                else:
                    # Vanilla Clickteam: if raw_t <= 0, never hits 1
                    valid = sp & (raw_t > 0)
                    self.omc_active |= valid
                    self.omc_timer = torch.where(valid, raw_t, self.omc_timer)
            act = omc_on & self.omc_active
            if act.any():
                self.omc_timer = torch.where(act, self.omc_timer - 1, 0)
                fail = act & (self.omc_timer <= 0)
                if fail.any():
                    self.omc_active &= ~fail
                    self.omc_lock_t = torch.where(fail, 300 + omc_ai * 10, self.omc_lock_t)

        # ---- [28] Ballora ----
        bal_ai = self._effective_ai(CHAR_BALLORA)
        bal_on = alive & (bal_ai > 0)
        if bal_on.any():
            # #891 spawn (needs volume 0) runs before #893 decay
            sp = bal_on & tick_14s & (~self.ballora_active) & (self.ballora_timer == 0) & (self._rand_int(40, (N,)) < bal_ai)
            self.ballora_timer = torch.where(
                bal_on & (~sp) & (~self.ballora_active) & (self.ballora_timer > 0), self.ballora_timer - 1, self.ballora_timer
            )
            if sp.any():
                self.ballora_active |= sp
                self.ballora_side = torch.where(sp, self._rand_int(2, (N,)), self.ballora_side)
                self.ballora_timer = torch.where(sp, 0, self.ballora_timer)
            act = bal_on & self.ballora_active
            if act.any():
                # #893-#900: volume climbs to 170; half a second of closed door sends her away; open at 170 kills
                self.ballora_timer = torch.where(act & (self.ballora_timer < 170), self.ballora_timer + 1, self.ballora_timer)
                blk = torch.where(self.ballora_side == 0, self.left_door, self.right_door)
                self._add_shaping(act & blk & (self.ballora_timer >= 100), 0.004)
                sides = self.ballora_side.unsqueeze(1) == torch.arange(2, device=dev)
                gone = self._every("ballora", (act & blk).unsqueeze(1) & sides).any(dim=1)
                if gone.any():
                    self.ballora_active &= ~gone
                    self.faz_coins = torch.where(gone, self.faz_coins + 1, self.faz_coins)
                    self._add_shaping(gone, 0.6)
                self._kill(act & (~blk) & (self.ballora_timer >= 170), CHAR_BALLORA)

        # ---- [29] Funtime Foxy ----
        ftf_ai = self._effective_ai(CHAR_FUNTIME_FOXY)
        ftf_on = alive & (ftf_ai > 0)
        if ftf_on.any() and hour_just_changed.any():
            show_now = ftf_on & hour_just_changed & (cur_hour == self.ftfoxy_show_hour)
            if show_now.any():
                watching_c6 = mon_up & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_06_FUNTIME_COVE)
                stalled_c6 = (~mon_up) & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_06_FUNTIME_COVE)  # #884-#886
                ok = show_now & watching_c6
                stalled = show_now & stalled_c6
                dead = show_now & (~watching_c6) & (~stalled_c6)
                # Delay next showtime by 1..3 hours
                self.ftfoxy_show_hour = torch.where(ok, self.ftfoxy_show_hour + self._rand_int(3, (N,)) + 1, self.ftfoxy_show_hour)
                self._add_shaping(ok, 1.0)
                self.ftfoxy_missed |= stalled
                self._kill(dead, CHAR_FUNTIME_FOXY)

        # ---- [31] Trash and the Gang ----
        tg_ai = self._effective_ai(CHAR_TRASH_GANG)
        tg_on = alive & (tg_ai > 0)
        if tg_on.any():
            # Mr. Can-Do blocks cam when cameras are down (rolled on flip-down / start)
            if fd_now.any():  # #1053: rolled when "screen up?" drops to 0
                r_c = (29 - tg_ai).clamp(min=1)
                roll = (self._rand_float((N,)) * r_c.float()).to(torch.int32)
                self.cando_cam = torch.where(tg_on & fd_now & (~never_up), torch.where((roll >= 1) & (roll <= 8), roll - 1, -1), self.cando_cam)
            # No. 1 Crate jumpscare distractor (non-lethal 50 frames)
            self.crate_js_t = (self.crate_js_t - 1).clamp(min=0)
            c_trig = self._every("crate", tg_on & self.crate_active) & (self._rand_int(2, (N,)) == 0)
            self.crate_active &= ~c_trig
            self.crate_js_t = torch.where(c_trig, 50, self.crate_js_t)

        # ---- [32] Helpy ----
        horn_end = alive & (self.helpy_horn_t == 1)
        self.helpy_horn_t = torch.where(alive & (self.helpy_horn_t > 0), self.helpy_horn_t - 1, self.helpy_horn_t)  # #178
        h_ai = self._effective_ai(CHAR_HELPY)
        # #174 is NotAlways on (monitor up AND airhorn hidden): it also rolls when the horn ends with the monitor up
        h_re = horn_end & (self.mon_state == MON_UP) & (h_ai > 0) & (~self.helpy_active)
        if h_re.any():
            h_re &= (self._rand_int(40, (N,)) + 1) < h_ai
            self.helpy_active |= h_re
            self.helpy_timer = torch.where(h_re, 0, self.helpy_timer)
        h_act = alive & (h_ai > 0) & self.helpy_active
        if h_act.any():
            self.helpy_timer = torch.where(h_act, self.helpy_timer + 1, 0)
            h_lim = (500 - h_ai * 5).clamp(min=30)
            h_js = h_act & (self.helpy_timer > h_lim)
            if h_js.any():
                self.helpy_active &= ~h_js
                self.helpy_timer = torch.where(h_js, 0, self.helpy_timer)
                self.put_down |= h_js
                self.mm_irrit = torch.where(h_js, self.mm_irrit + 2500.0, self.mm_irrit)
                # #173 airhorn
                self.helpy_horn_t = torch.where(h_js, HELPY_HORN_FRAMES, self.helpy_horn_t)

        # ---- [33..37] Duct System (Mediocre Melodies, Batched (N, 5)) ----
        d_ai = torch.where(self.deleted[:, self._duct_char_ids], 0, self.ai[:, self._duct_char_ids])
        d_on = alive.unsqueeze(1) & (d_ai > 0)
        # #413-#489: a successful roll moves the icon to the lure (if its range reaches it) or to a random overlapping
        # node; the open exit kills on a free-running 0.5 s tick with the monitor up; the closed exit sends it back to
        # the top-centre node on a 30 s tick (1/3); the heater teleports Hippo/Pigpatch (per 0.1 s) and Nedd/Orville
        # (per frame) to a top node with 1/50 odds. Icons show only after moving (B = 50/30 viewing frames), at the
        # exit, or while the heater is on.
        self.duct_shown &= ~(alive.unsqueeze(1) & (~d_on))
        if d_on.any():
            exit_open = torch.where(self.duct_closed_side == 0, DUCT_EXIT_R, DUCT_EXIT_L).unsqueeze(1)
            exit_closed = torch.where(self.duct_closed_side == 0, DUCT_EXIT_L, DUCT_EXIT_R).unsqueeze(1)
            self.duct_step_acc = torch.where(d_on, self.duct_step_acc + 1, 0)
            d_tick = d_on & (self.duct_step_acc >= self._duct_intervals.unsqueeze(0))
            self.duct_step_acc = torch.where(d_tick, 0, self.duct_step_acc)
            node = self.duct_node
            d_move = d_tick & (node != exit_open) & (self._rand_int(30, (N, 5)) < d_ai)
            if d_move.any():
                lure_side = self.duct_lure_side.long().unsqueeze(1).expand(N, 5)
                lure_ok = self._duct_lure_ok[lure_side, node]
                lured = (
                    self.duct_lure_placed.unsqueeze(1)
                    & lure_ok
                    & (self._rand_int(100, (N, 5)) < self._duct_lure_pct.unsqueeze(0))
                )
                lure_node = torch.where(self.duct_lure_side == 1, DUCT_LURE_R, DUCT_LURE_L).unsqueeze(1).to(torch.int64)
                off = self._duct_off[node]
                cnt = self._duct_off[node + 1] - off
                pick = torch.minimum((self._rand_float((N, 5)) * cnt.float()).long(), cnt - 1)
                nxt = self._duct_adj[off + pick]
                node = torch.where(d_move, torch.where(lured, lure_node, nxt), node)
                self.duct_b = torch.where(d_move, self._duct_show.unsqueeze(0), self.duct_b)

            # Heater teleport: Hippo/Pigpatch 1/50 per 0.1s; Nedd/Orville 1/50 per frame
            if heater_on.any():
                heat_roll = self._every("duct_heat", alive & heater_on)
                push_check = d_on & heater_on.unsqueeze(1) & (
                    self._duct_heater_frame.unsqueeze(0)
                    | (self._duct_heater_100ms.unsqueeze(0) & heat_roll.unsqueeze(1))
                )
                pushed = push_check & (self._rand_int(50, (N, 5)) == 0)
                if pushed.any():
                    top = torch.where(self._rand_int(2, (N, 5)) == 0, DUCT_START_L, DUCT_START_R).to(torch.int64)
                    node = torch.where(pushed, top, node)

            # Closed exit: back to the top-centre node every 30 s there (1/3)
            ret = self._every("duct_return", d_on & (node == exit_closed)) & (self._rand_int(3, (N, 5)) == 0)
            node = torch.where(ret, DUCT_RETURN, node)
            self.duct_node = node

            # Open exit: every 0.5 s of raised monitor, however short the raises, kills with odds of 1/2
            at_end = d_on & (node == exit_open)
            mon_up2 = mon_up.unsqueeze(1)
            d_kills = self._every("duct_kill", at_end & mon_up2) & (self._rand_int(2, (N, 5)) == 0)
            for k in range(5):
                self._kill(d_kills[:, k], int(DUCT_CHARS[k]))

            # Icon visibility on the duct view
            on_ducts_now = (mon_up & (self.sys_view == SYS_DUCTS)).unsqueeze(1)
            view_d = d_on & on_ducts_now
            b_show = view_d & (self.duct_b > 0)
            self.duct_b = torch.where(b_show, self.duct_b - 1, self.duct_b)
            self.duct_shown = torch.where(
                d_on,
                torch.where(on_ducts_now, self.duct_shown | b_show | at_end | heater_on.unsqueeze(1), False),
                self.duct_shown,
            )

        # ---- [38] Rockstar Freddy ----
        rf_ai = self._effective_ai(CHAR_ROCKSTAR_FREDDY)
        rf_on = alive & (rf_ai > 0)
        if rf_on.any():
            arm = rf_on & tick_30s & (~self.rf_armed) & (~self.rf_active) & (self._rand_int(30, (N,)) < rf_ai)
            self.rf_armed |= arm
            act = rf_on & self.rf_active
            if act.any():
                self.rf_timer = torch.where(act, self.rf_timer + 1, 0)
                self.rf_heater_t = torch.where(act & heat_newly, 0, self.rf_heater_t)  # #1045: re-selecting resets
                self.rf_heater_t = torch.where(act & heater_on, self.rf_heater_t + 1, self.rf_heater_t)
                glitch = act & (self.rf_heater_t > 50) & tick_1s & (self._rand_int(2, (N,)) == 0)
                if glitch.any():
                    self.rf_active &= ~glitch
                    self.rf_timer = torch.where(glitch, 0, self.rf_timer)
                    self.rf_heater_t = torch.where(glitch, 0, self.rf_heater_t)
                    self._add_shaping(glitch, 0.5)
                self._kill(rf_on & self.rf_active & (self.rf_timer >= 1620), CHAR_ROCKSTAR_FREDDY)

        # ---- [39] Rockstar Bonnie ----
        rb_ai = self._effective_ai(CHAR_ROCKSTAR_BONNIE)
        rb_on = alive & (rb_ai > 0)
        if rb_on.any():
            sp = rb_on & tick_13s & mon_up & (~self.rb_active) & (self._rand_int(30, (N,)) < rb_ai)
            if sp.any():
                self.rb_active |= sp
                self.rb_timer = torch.where(sp, 0, self.rb_timer)
                self.rb_guitar_cam = torch.where(sp, self._guitar_cams[self._rand_int(4, (N,))], self.rb_guitar_cam)
            act = rb_on & self.rb_active
            self.rb_timer = torch.where(act, self.rb_timer + 1, 0)
            self._kill(act & (self.rb_timer >= 1000), CHAR_ROCKSTAR_BONNIE)

        # ---- [40] Rockstar Chica ----
        rc_ai = self._effective_ai(CHAR_ROCKSTAR_CHICA)
        rc_on = alive & (rc_ai > 0)
        if rc_on.any():
            # #703: every 10 s with the monitor not up; spawning on the wet-floor side leaves at once (#712)
            rc_sp = self._every("rchica", rc_on & (~mon_up)) & (~self.rc_active) & (self._rand_int(30, (N,)) < rc_ai)
            if rc_sp.any():
                side = self._rand_int(2, (N,))
                # Wet floor sign on chosen side immediately despawns her!
                stays = rc_sp & (side != self.wet_floor_side)
                self.rc_active |= stays
                self.rc_side = torch.where(stays, side, self.rc_side)
                self.rc_timer = torch.where(stays, 0, self.rc_timer)
            act = rc_on & self.rc_active
            if act.any():
                self.rc_timer = torch.where(act, self.rc_timer + 1, 0)
                door_open = torch.where(self.rc_side == 0, ~self.left_door, ~self.right_door)
                # #710/#711: "viewing cam" only (the selected camera, regardless of the monitor system)
                viewing_hall = self.cam_id == torch.where(self.rc_side == 0, CAM_01_LEFT_HALL, CAM_02_RIGHT_HALL)
                self._kill(act & (self.rc_timer > 900) & mon_up & door_open & (~viewing_hall), CHAR_ROCKSTAR_CHICA)

        # ---- [41] Rockstar Foxy ----
        rfoxy_ai = self._effective_ai(CHAR_ROCKSTAR_FOXY)
        rfoxy_on = alive & (rfoxy_ai > 0)
        if rfoxy_on.any():
            sp = rfoxy_on & tick_60s & (self._rand_int(40, (N,)) > (rfoxy_ai + 10))
            self.rfoxy_parrot |= sp
            self.rfoxy_parrot_t = torch.where(sp, 300, (self.rfoxy_parrot_t - 1).clamp(min=0))
            self.rfoxy_parrot &= self.rfoxy_parrot_t > 0

        # ---- [42] Music Man ----
        mm_ai = self._effective_ai(CHAR_MUSIC_MAN)
        mm_on = alive & (mm_ai > 0)
        if mm_on.any():
            inc_val = (1 + (mm_ai // 5)).float()
            # Noise==2: +inc_val per 0.02s (1.2 frames)
            self.mm_20ms_acc = torch.where(mm_on & (self.noise == 2), self.mm_20ms_acc + 1.0, 0.0)
            mm_20_tick = mm_on & (self.noise == 2) & (self.mm_20ms_acc >= 1.2)
            self.mm_20ms_acc = torch.where(mm_20_tick, self.mm_20ms_acc - 1.2, self.mm_20ms_acc)
            mm_delta = torch.where(
                self.noise >= 3,
                inc_val,
                torch.where(
                    mm_20_tick,
                    inc_val,
                    torch.where(self.noise == 1, -1.0, torch.where(self.noise == 0, -5.0, 0.0)),
                ),
            )
            self.mm_irrit = torch.where(mm_on, (self.mm_irrit + mm_delta).clamp(min=0.0), 0.0)
            self._kill(mm_on & (self.mm_irrit >= 10000.0) & (self.helpy_horn_t == 0), CHAR_MUSIC_MAN)  # #398
            if self.cfg.shaping_weight != 0.0:  # dense danger shaping (zero on pure stages)
                self._step_shaping -= mm_on.float() * 0.01 * (self.mm_irrit / 10000.0).clamp(max=1.0)

        # ---- [43] El Chip & [44] Funtime Chica ----
        self.elchip_timer = (self.elchip_timer - 1).clamp(min=0)
        ec_ai = self._effective_ai(CHAR_EL_CHIP)
        ec_sp = alive & (ec_ai > 0) & tick_10s & (f < 260 * FPS) & (~self.phone_calling) & (self.elchip_timer == 0) & (self._rand_int(30, (N,)) < ec_ai)
        self.elchip_timer = torch.where(ec_sp, 300, self.elchip_timer)

        self.ftchica_timer = (self.ftchica_timer - 1).clamp(min=0)
        fc_ai = self._effective_ai(CHAR_FUNTIME_CHICA)
        self.ftc_blind_t = torch.where(alive & (self.ftc_blind_t > 0), self.ftc_blind_t - 1, self.ftc_blind_t)
        # #810-#834: each visit throws her opaque full-screen pose on the top layer (>50% opaque for 43 frames)
        fc_sp = alive & (fc_ai > 0) & tick_35s & (self.ftchica_timer == 0) & (self._rand_int(30, (N,)) < fc_ai)
        self.ftchica_timer = torch.where(fc_sp, 200 + self._rand_int(300, (N,)), self.ftchica_timer)
        self.ftc_blind_t = torch.where(fc_sp, FTC_BLIND_FRAMES, self.ftc_blind_t)

        # ---- [46] Scrap Baby ----
        sb_ai = self._effective_ai(CHAR_SCRAP_BABY)
        sb_on = alive & (sb_ai > 0) & (~self.sbaby_done)
        if sb_on.any():
            # #1008-#1017, game states 0..4, every transition "Once": roll(up) -> drop -> roll(up) -> drop -> AI% per frame up
            st = self.sbaby_stage
            sb_roll = sb_on & ((st == 0) | (st == 2)) & tick_5s & mon_up & (self._rand_int(30, (N,)) < sb_ai)
            sb_drop = sb_on & ((st == 1) | (st == 3)) & (~mon_up)
            sb_kill = sb_on & (st == 4) & mon_up & (self._rand_int(100, (N,)) < sb_ai)
            self.sbaby_stage = torch.where(sb_roll | sb_drop, st + 1, st)
            self._kill(sb_kill, CHAR_SCRAP_BABY)

        # ---- [47] Afton (Scraptrap) — once per night! ----
        af_ai = self._effective_ai(CHAR_AFTON)
        af_on = alive & (af_ai > 0)
        if af_on.any():
            af_sp = af_on & tick_29s & (~self.afton_used) & (~self.afton_active) & (self._rand_int(4, (N,)) == 0)
            if af_sp.any():
                raw_t = 130 - af_ai * 3
                if unlocked:
                    af_t = raw_t.clamp(min=1)
                    self.afton_used |= af_sp
                    self.afton_active |= af_sp
                    self.afton_timer = torch.where(af_sp, af_t, self.afton_timer)
                else:
                    self.afton_used |= af_sp
                    valid = af_sp & (raw_t >= 1)
                    self.afton_active |= valid
                    self.afton_timer = torch.where(valid, raw_t, self.afton_timer)
            act = af_on & self.afton_active
            if act.any():
                hit_1 = act & (self.afton_timer <= 1)
                self.afton_timer = torch.where(act & (~hit_1), self.afton_timer - 1, 0)
                if hit_1.any():
                    self.afton_active &= ~hit_1
                    blocked = hit_1 & self.side_vent
                    self.faz_coins = torch.where(blocked, self.faz_coins + 1, self.faz_coins)
                    self._add_shaping(blocked, 0.7)
                    self._kill(hit_1 & (~blocked), CHAR_AFTON)

        # ---- [48] Lefty ----
        lf_ai = self._effective_ai(CHAR_LEFTY)
        lf_on = alive & (lf_ai > 0)
        if lf_on.any():
            add_noise = torch.where((self.noise > 1) & (self._rand_int(100, (N,)) < lf_ai), self.noise.float(), 0.0)
            add_t80 = torch.where((self.temp > 80.0) & (self._rand_int(100, (N,)) < lf_ai), 1.0, 0.0)
            add_t100 = torch.where((self.temp > 100.0) & (self._rand_int(100, (N,)) < lf_ai), 1.0, 0.0)
            lf_delta = torch.where(gmb_on, -1.0, add_noise + add_t80 + add_t100)
            self.lefty_irrit = torch.where(lf_on, (self.lefty_irrit + lf_delta).clamp(min=0.0), 0.0)
            viewing_c3 = (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_03_LEFTY)
            self._kill(lf_on & (self.lefty_irrit >= 1800.0) & mon_up & tick_1s & (~viewing_c3), CHAR_LEFTY)

        # ---- [49] Phone Guy ----
        pg_ai = self._effective_ai(CHAR_PHONE_GUY)
        pg_on = alive & (pg_ai > 0)
        if pg_on.any():
            pg_sp = pg_on & tick_20s & (~self.phone_calling) & (self.phone_mute_t == 0) & (self.xor_cue_t == 0) & (self._rand_int(30, (N,)) < pg_ai)
            if pg_sp.any():
                mute_w = (300 - pg_ai * 2).clamp(min=30)
                self.phone_mute_t = torch.where(pg_sp, mute_w, self.phone_mute_t)
                self.phone_calling |= pg_sp
                self.phone_call_t = torch.where(pg_sp, 0, self.phone_call_t)
            self.phone_mute_t = (self.phone_mute_t - 1).clamp(min=0)
            calling = pg_on & self.phone_calling
            self.phone_call_t = torch.where(calling, self.phone_call_t + 1, 0)
            self.phone_total_t = torch.where(calling, self.phone_total_t + 1, self.phone_total_t)
            # 1 min total -> 50% hang up early; max call ~90s
            hang_early = calling & (self.phone_total_t == 3600) & (self._rand_int(2, (N,)) == 0)
            hang_end = calling & (self.phone_call_t >= 5400)
            self.phone_calling &= ~(hang_early | hang_end)

        # ------------------------------------------------------------------
        # 5. XOR & 6 Secret Animatronics (50/20+ nights!)
        # ------------------------------------------------------------------
        self.xor_cue_t = (self.xor_cue_t - 1).clamp(min=0)
        xor_wait = alive & self.xor_primed & (~self.xor_spawned)
        if xor_wait.any():
            # #1305-#1307: primed at 1 s; then a 50% roll every 10 s (first at 11 s) while the night timer < 180 s
            xor_tick = self._every("xor", xor_wait & (f > 60) & (f < 180 * FPS)) & (f >= int(self.cfg.xor_min_frame))
            xor_go = xor_tick & (self._rand_int(2, (N,)) == 0)
            if xor_go.any():
                self.xor_spawned |= xor_go
                self.xor_spawn_frame = torch.where(xor_go, f, self.xor_spawn_frame)
                self.xor_cue_t = torch.where(xor_go, 120, self.xor_cue_t)
                # XOR cancels Phone Guy!
                self.phone_calling &= ~xor_go
                self.phone_mute_t = torch.where(xor_go, 0, self.phone_mute_t)

        pt_delay = int(self.cfg.pt_spawn_delay)
        pt_req = max(1, int(self.cfg.pt_watch_req))
        if pt_delay < 0:
            span = -pt_delay
            draw = alive & self.xor_primed & (f == 1)
            if draw.any():
                rf = torch.ones(N, dtype=torch.int32, device=dev) if span <= 1 else (self._rand_int(span, (N,)) + 1)
                self.plushtrap_rand_f = torch.where(draw, rf, self.plushtrap_rand_f)
            self.plushtrap_active |= alive & self.xor_primed & (f == self.plushtrap_rand_f) & (~self.plushtrap_banished)

        xor_act = alive & self.xor_spawned
        if xor_act.any():
            elapsed = f - self.xor_spawn_frame
            # +7s (420f): RXQ
            self.rxq_primed |= xor_act & (elapsed == 420) & (~self.rxq_used)
            # +14s (840f default): Plushtrap spawn
            if pt_delay >= 0:
                pt_sp = xor_act & (elapsed == pt_delay) & (~self.plushtrap_banished)
                self.plushtrap_active |= pt_sp
            # +21s (1260f): Nightmare Chica
            nc_sp = xor_act & (elapsed == 1260) & (~self.nchica_banished) & (~self.nchica_active)
            self.nchica_active |= nc_sp
            self.nchica_beak = torch.where(nc_sp, -710.0, self.nchica_beak)
            # +28s (1680f): Bonnet; +35s (2100f): Minireenas 2; +42s (2520f): Lolbit
            self.bonnet_enabled |= xor_act & (elapsed == 1680)
            self.minireena_primed |= xor_act & (elapsed == 2100) & (~self.minireena_done)
            self.lolbit_enabled |= xor_act & (elapsed == 2520)

        # Dee Dee (#1228, #1195-#1223): every 45 s while visits remain, one random slot: a roster character below AI 5
        # jumps to 5..10, or a secret character spawns. (Mirrors cuda_sim.cu: the AI change lives in the roster.)
        dd_go = alive & (self.dd_visits > 0) & ((f % DEEDEE_INTERVAL_FRAMES) == 0)
        if dd_go.any():
            self.dd_visits = torch.where(dd_go, self.dd_visits - 1, self.dd_visits)
            slot = self._rand_int(DEEDEE_SLOTS, (N,)) + 1
            pts = 5 + self._rand_int(6, (N,))
            for s_i, cid in enumerate(self._deedee_chars):
                m = dd_go & (slot == s_i + 1) & (self._effective_ai(cid) < 5)
                if m.any():
                    self.ai[:, cid] = torch.where(m, pts, self.ai[:, cid])
                    self.deleted[:, cid] &= ~m
            n_r = len(self._deedee_chars)
            self.rxq_primed |= dd_go & (slot == n_r + 1) & (~self.rxq_used)
            self.plushtrap_active |= dd_go & (slot == n_r + 2) & (~self.plushtrap_banished)
            dd_nc = dd_go & (slot == n_r + 3) & (~self.nchica_banished) & (~self.nchica_active)
            self.nchica_active |= dd_nc
            self.nchica_beak = torch.where(dd_nc, -710.0, self.nchica_beak)
            self.bonnet_enabled |= dd_go & (slot == n_r + 4)
            self.minireena_primed |= dd_go & (slot == n_r + 5) & (~self.minireena_done)
            self.lolbit_enabled |= dd_go & (slot == n_r + 6)

        # Secret characters (spawned by XOR or Dee Dee)
        rxq_dec = alive & (self.rxq_wait_t > 0) & ~((self.rxq_wait_t > 60) & mon_up)  # #1241 counts only while the screen isn't up
        self.rxq_wait_t = torch.where(rxq_dec, self.rxq_wait_t - 1, self.rxq_wait_t)
        rxq_start = rxq_dec & (self.rxq_wait_t == 0)
        self.rxq_dark_t = torch.where(
            rxq_start,
            1200,  # #1243
            torch.where(alive & (self.rxq_dark_t > 0), self.rxq_dark_t - 1, self.rxq_dark_t),
        )
        nc_on = alive & self.nchica_active
        if nc_on.any():
            self._add_shaping(nc_on & ac_on, 0.04)
            delta_beak = torch.where(ac_on, -4.0, 1.0)
            self.nchica_beak = torch.where(nc_on, self.nchica_beak + delta_beak, self.nchica_beak)
            nc_clear = nc_on & (self.nchica_beak < -710.0)
            if nc_clear.any():
                self.nchica_active &= ~nc_clear
                self.nchica_banished |= nc_clear
                self._add_shaping(nc_clear, 10.0)
            self._kill(nc_on & (~nc_clear) & (self.nchica_beak >= 0.0), CHAR_NIGHTMARE_CHICA)
        self.bonnet_cd = torch.where(alive & (self.bonnet_cd > 0), self.bonnet_cd - 1, self.bonnet_cd)
        bn_sp = self._every("bonnet", alive & self.bonnet_enabled & (~self.bonnet_active) & (self.bonnet_cd == 0)) & (self._rand_int(2, (N,)) == 0)
        self.bonnet_active |= bn_sp
        self.bonnet_timer = torch.where(bn_sp, 0, self.bonnet_timer)
        bn_act = alive & self.bonnet_active
        self.bonnet_timer = torch.where(bn_act, self.bonnet_timer + 1, self.bonnet_timer)
        self._kill(bn_act & (self.bonnet_timer >= BONNET_KILL_FRAMES), CHAR_BONNET)  # #1316: reaches the trigger at x < 51
        self.minireena_timer = torch.where(alive & self.minireena_active, self.minireena_timer + 1, self.minireena_timer)
        # Lolbit: one appearance per night ("Once", #1330)
        lb_sp = self._every("lolbit", alive & self.lolbit_enabled & (~self.lolbit_active) & (~self.lolbit_done)) & (self._rand_int(2, (N,)) == 0)
        self.lolbit_active |= lb_sp
        self.lolbit_timer = torch.where(lb_sp, 0, self.lolbit_timer)
        lb_act = alive & self.lolbit_active
        self.lolbit_timer = torch.where(lb_act, self.lolbit_timer + 1, self.lolbit_timer)
        lb_end = lb_act & (self.lolbit_timer >= 1000)
        self.lolbit_active &= ~lb_end
        self.lolbit_done |= lb_end

        pt_on = alive & self.plushtrap_active
        if pt_on.any():
            self.plushtrap_prog = torch.where(pt_on, self.plushtrap_prog + 1, 0)
            watch_pt = pt_on & mon_up & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_06_FUNTIME_COVE)
            self._add_shaping(watch_pt & (~self.pt_c6_seen), 6.0)  # same training aids as cuda_sim.cu
            self.pt_c6_seen |= watch_pt
            self._add_shaping(watch_pt, 0.12)
            self.plushtrap_watched = torch.where(watch_pt, self.plushtrap_watched + 1, self.plushtrap_watched)
            pt_done = pt_on & (self.plushtrap_watched > pt_req)  # #1262: A > 100
            if pt_done.any():
                self.plushtrap_active &= ~pt_done
                self.plushtrap_banished |= pt_done
                self._add_shaping(pt_done, 20.0)
            # #1266/#1267: kills past the limit with the monitor up unless the camera system shows CAM 06
            on_c6 = (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_06_FUNTIME_COVE)
            pt_dead = pt_on & (~pt_done) & (self.plushtrap_prog > self.plushtrap_limit) & mon_up & (~on_c6)
            self._kill(pt_dead, CHAR_PLUSHTRAP)

        # Training-aid milestones (zero when shaping_weight == 0), as in cuda_sim.cu: return to CAM 02 after banishing
        # Plushtrap while a plushie is in the night; the Death Coin chain while Funtime Foxy is active
        if self.cfg.shaping_weight != 0.0:
            up_now = alive & (self.mon_state == MON_UP) & (self.sys_view == SYS_CAMS)
            pl_ai_m = torch.where(self.deleted[:, self._plush_char_ids], 0, self.ai[:, self._plush_char_ids])
            c2_ret = self.plushtrap_banished & (~self.plush_c2_seen) & up_now & (self.cam_id == CAM_02_RIGHT_HALL) & (pl_ai_m > 0).any(dim=1)
            self._add_shaping(c2_ret, 25.0)
            self.plush_c2_seen |= c2_ret
            chain = alive & (self._effective_ai(CHAR_FUNTIME_FOXY) > 0) & (~self.death_coin_used)
            grow = chain & (~self.has_death_coin) & (self.faz_coins > self.coins_shaped) & (self.coins_shaped < 10)
            gained = torch.where(grow, self.faz_coins.clamp(max=10) - self.coins_shaped, 0)
            self.coins_shaped = self.coins_shaped + gained
            self._step_shaping += 1.5 * gained.float()
            c7 = chain & (~self.has_death_coin) & (self.faz_coins >= 10) & (~self.dc_c7_seen) & up_now & (self.cam_id == CAM_07_PRIZE_CORNER)
            self._add_shaping(c7, 4.0)
            self.dc_c7_seen |= c7
            c6 = chain & self.has_death_coin & (~self.dc_c6_seen) & up_now & (self.cam_id == CAM_06_FUNTIME_COVE)
            self._add_shaping(c6, 5.0)
            self.dc_c6_seen |= c6

        # ------------------------------------------------------------------
        # 6. 6 AM Victory Check
        # ------------------------------------------------------------------
        # ---- Camera static (#102-#111, #374-#376, #661, #721-#725, #801-#806, #902, #903, #908, #989-#992, #1092) ----
        sa = torch.where(alive & tab_clk, STATIC_TAB, self.static_a)
        sa = torch.where(alive & (just_flipped_up | map_clk), STATIC_MAP, sa)
        fr_now = (self.freddy_prog / 100.0).to(torch.int32)
        # Freddy on CAM 01 and Lefty on CAM 03 burst whenever their picture comes up or changes (Lefty's in any system)
        up_s = self.mon_state == MON_UP
        on_c1 = up_s & (self.sys_view == SYS_CAMS) & (self.cam_id == CAM_01_LEFT_HALL) & (fr_now >= 1) & (fr_now <= 4)
        c1 = torch.where(on_c1, fr_now, 0)
        c3 = torch.where(up_s & (self.cam_id == CAM_03_LEFTY), (self.lefty_irrit / 300.0).to(torch.int32).clamp(max=6) + 1, 0)
        sa = torch.where(alive & (c1 > 0) & (c1 != self.st_c1), STATIC_FREDDY, sa)
        sa = torch.where(alive & (st_fr >= 4) & (fr_now == 0), STATIC_FREDDY_BLOCK, sa)
        sa = torch.where(alive & (c3 > 0) & (c3 <= 6) & (c3 != self.st_c3), STATIC_FREDDY, sa)
        self.st_c1 = torch.where(alive, c1, self.st_c1).to(torch.int32)
        self.st_c3 = torch.where(alive, c3, self.st_c3).to(torch.int32)
        sa = torch.where(alive & (self.ballora_timer > 0), 0, sa)
        sa = torch.where(alive & ((self.rb_active & (~st_rb)) | guitar_clk), STATIC_RBONNIE, sa)
        sa = torch.where(alive & (self.plush_current != st_pl), STATIC_THREAT, sa)
        cursed_for = 300 + self._effective_ai(CHAR_BONNIE) * 20 - self.bonnie_scramble_t
        sa = torch.where(alive & (self.bonnie_scramble_t > 0) & (cursed_for > STATIC_CURSE_FRAME), STATIC_THREAT, sa)
        self.static_a = torch.where(alive & (self.mon_state != MON_UP), 255, sa).to(torch.int32)

        still_alive = ~self.done
        reached_6am = still_alive & (self.frame >= NIGHT_FRAMES)
        if reached_6am.any():
            self.done |= reached_6am
            self.won |= reached_6am

    @torch.no_grad()
    def get_observations(self) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Build (obs, priv_state, action_mask).

        `obs` contains ONLY fair-play screen + audio observables.
        `priv_state` appends hidden ground-truth simulator internals for the Critic ONLY.
        `action_mask` depends ONLY on observable UI availability.
        """
        N, dev = self.N, self.device
        # Night time and timer phases as a player reads them off the HUD clock (tenths of a second)
        f = torch.div(self.frame, CLOCK_TICK_FRAMES, rounding_mode="floor").float() * CLOCK_TICK_FRAMES
        mon_up = self.mon_state == MON_UP
        mon_down = self.mon_state == MON_DOWN
        on_cams = mon_up & (self.sys_view == SYS_CAMS)
        unscrambled = self.bonnie_scramble_t == 0

        # ---- 1. Global HUD & Clock Phase Features (19) ----
        hud = torch.stack(
            [
                f / float(NIGHT_FRAMES),
                (f % HOUR_FRAMES) / float(HOUR_FRAMES),
                (f % 30.0) / 30.0,       # 0.5s phase (Toy Freddy / Chica)
                (f % 300.0) / 300.0,     # 5s phase (NFB/NM/Scrap Baby/OMC)
                (f % 600.0) / 600.0,     # 10s phase (Toy Freddy / XOR)
                (f % 780.0) / 780.0,     # 13s phase (W.Bonnie / R.Bonnie)
                (f % 840.0) / 840.0,     # 14s phase (Toy Chica / Ballora)
                (f % 900.0) / 900.0,     # 15s phase (Chica / Toy Bonnie)
                (f % 1740.0) / 1740.0,   # 29s phase (Afton!)
                (self.power // 100.0) / 100.0,
                self.power_out.float(),
                (self.temp - 60.0) / 60.0,
                self.noise.float() / 6.0,
                self.usage.float() / 6.0,
                self.faz_coins.float().clamp(max=50.0) / 50.0,
                self.has_death_coin.float(),
                self.death_coin_used.float(),
                ((200.0 - self.vent) / 200.0).clamp(0.0, 1.0),  # visible screen dimming
                (self.vent < 200.0).float(),                    # #370: down-screen warning below 200
            ],
            dim=1,
        )

        # ---- 2. Office & Monitor Controls State (33) ----
        tool_oh = torch.nn.functional.one_hot(self.tool.long(), NUM_TOOLS).float()
        mon_oh = torch.nn.functional.one_hot(self.mon_state.long(), 4).float()
        sys_oh = torch.nn.functional.one_hot(self.sys_view.long(), 3).float()
        cam_oh = torch.nn.functional.one_hot(self.cam_id.long(), NUM_CAMS).float()
        snare_oh = (self.vent_snare.unsqueeze(1) == torch.arange(3, device=dev)).float()
        ctrl = torch.cat(
            [
                torch.stack(
                    [
                        self.left_door.float(),
                        self.right_door.float(),
                        self.front_vent.float(),
                        self.side_vent.float(),
                        self.fan.float(),
                        self.mask_target.float(),
                        (self.mask_anim >= self.MASK_ANIM_FRAMES).float(),
                        self.flashlight.float(),
                        self.wet_floor_side.float(),
                        self.duct_lure_side.float(),
                        self.duct_lure_placed.float(),
                        self.duct_closed_side.float(),
                        (self.bb_disable_t > 0).float(),
                        (self.jj_disable_t > 0).float(),
                        (self.omc_lock_t > 0).float(),
                        (self.bonnie_scramble_t > 0).float(),
                    ],
                    dim=1,
                ),
                tool_oh,
                mon_oh,
                sys_oh,
                cam_oh,
                snare_oh,
            ],
            dim=1,
        )

        # ---- 3. Observable Office Threats & Audio/Visual Cues (45) ----
        # Mask office visual cues when monitor is fully up (audio cues remain audible!)
        vis_ok = mon_down & (self.pbb_js_t == 0)
        mm_tier = torch.where(
            self.mm_irrit >= 8000.0,
            1.0,
            torch.where(self.mm_irrit >= 6500.0, 0.67, torch.where(self.mm_irrit >= 5000.0, 0.33, 0.0)),
        )
        # Springtrap face visible in front vent opening
        st_at_vent = (self.vent_pos[:, 2] >= self._vent_path_lens[self.vent_path[:, 2]]) & (self._effective_ai(CHAR_SPRINGTRAP) > 0)
        threats = torch.stack(
            [
                (self.figurine_foxy & vis_ok).float(),
                ((self.foxy_stage - 4).clamp(0, 5).float() / 5.0) * vis_ok.float(),
                (self.tbc_active[:, 0]).float(),  # audible blackout cue + visual on right
                (self.tbc_active[:, 0] & (self.tbc_timer[:, 0] > 250)).float(),
                (self.tbc_active[:, 1]).float(),  # audible blackout cue + visual on left
                (self.tbc_active[:, 1] & (self.tbc_timer[:, 1] > 250)).float(),
                (self.wbonnie_active).float(),    # audible blackout cue + visual center
                (self.gf_active & vis_ok).float(),  # strictly visual (blind during Phantom BB!)
                (self.bbjj_active[:, 0] & vis_ok).float(),
                (self.bbjj_active[:, 1] & vis_ok).float(),
                self.nfbnm_active[:, 0].float(),  # directional laugh + eyes
                self.nfbnm_active[:, 1].float(),
                (self.ballora_active & (self.ballora_side == 0)).float() * (self.ballora_timer.float() / 170.0),
                (self.ballora_active & (self.ballora_side == 1)).float() * (self.ballora_timer.float() / 170.0),
                self.afton_active.float(),  # loud metallic vent bang + flickering!
                (st_at_vent & vis_ok).float(),
                self.ennard_squeak.float(),
                self.molten_laugh.float(),
                self.mangle_in_office.float(),
                self.wchica_jammed.float(),
                (((255.0 - self.pfreddy_val) / 255.0).clamp(0.0, 1.0)) * vis_ok.float(),
                (self.pmangle_cam & mon_up).float(),
                (self.pmangle_office_t > 0).float(),
                (self.pbb_cam & on_cams).float(),
                (self.pbb_js_t > 0).float(),
                (self.freddles.clamp(0, 5).float() / 5.0) * vis_ok.float(),
                (self.joc_prog / 500.0).clamp(0.0, 1.0) * vis_ok.float(),
                (((255.0 - self.nm_vis) / 255.0).clamp(0.0, 1.0)) * vis_ok.float(),
                (self.nbb_standing & vis_ok).float(),
                self.omc_active.float(),
                (self.helpy_active & vis_ok).float(),
                self.rf_active.float(),  # voice line "Please deposit five coins!"
                (self.rb_active & vis_ok).float(),
                (self.rc_active & (self.rc_side == 0) & vis_ok).float(),
                (self.rc_active & (self.rc_side == 1) & vis_ok).float(),
                (self.rfoxy_parrot & vis_ok).float(),
                mm_tier,
                (self.elchip_timer > 0).float(),
                (self.ftchica_timer > 0).float(),
                (self.crate_js_t > 0).float(),
                ((self.sbaby_stage >= 1) & vis_ok).float(),
                ((self.sbaby_stage >= 3) & vis_ok).float(),
                (self.phone_mute_t > 0).float(),
                self.phone_calling.float(),
                ((self.chica_stage == 0) & (self._effective_ai(CHAR_CHICA) > 0)).float(),  # pots & pans audible!
                self.puppet_out.float(),
                (self.xor_spawned & (self.frame - self.xor_spawn_frame < XOR_CUE_FRAMES)).float(),  # XOR onset: sprite + sound
                (self.rxq_dark_t > 0).float(),
                (((710.0 + self.nchica_beak) / 710.0).clamp(0.0, 1.0) * self.nchica_active.float()),
                (self.bonnet_active & vis_ok).float(),
                self.minireena_active.float(),
                self.lolbit_active.float(),
            ],
            dim=1,
        )

        # ---- 4. Camera-Gated Observations (only visible when viewing that exact cam/system!) (31) ----
        c_clear = on_cams & unscrambled
        v_c1 = c_clear & (self.cam_id == CAM_01_LEFT_HALL)
        v_c2 = c_clear & (self.cam_id == CAM_02_RIGHT_HALL)
        v_c3 = c_clear & (self.cam_id == CAM_03_LEFTY)
        v_c4 = on_cams & (self.cam_id == CAM_04_KITCHEN)
        v_c5 = c_clear & (self.cam_id == CAM_05_PIRATE_COVE)
        v_c6 = on_cams & (self.cam_id == CAM_06_FUNTIME_COVE)
        v_c7 = on_cams & (self.cam_id == CAM_07_PRIZE_CORNER)
        v_c8 = c_clear & (self.cam_id == CAM_08_TOY_FREDDY)

        # Toy Freddy cam 08 observables
        three = torch.arange(3, device=dev, dtype=torch.int32).unsqueeze(0)
        tf_hugs_oh = (self.tf_mrhugs_door.unsqueeze(1) == three).float() * v_c8.float().unsqueeze(1)  # -1 = unset
        tf_door_oh = (self.tf_closed_door.unsqueeze(1) == three).float() * v_c8.float().unsqueeze(1)

        # Vent radar (only when viewing SYS_VENTS; Ennard masked unless vis_t > 0)
        on_vents = (mon_up & (self.sys_view == SYS_VENTS)).float().unsqueeze(1)
        v_norm = (self.vent_pos / self._vent_path_lens[self.vent_path]).clamp(0.0, 1.0) * on_vents
        v_norm[:, 3] *= (self.ennard_vis_t > 0).float()

        # Duct icons are only drawn if they moved since the last duct-view visit, sit at the exit, or the heater is on
        # (#434-#444)
        d_vis = ((mon_up & (self.sys_view == SYS_DUCTS)).unsqueeze(1) & self.duct_shown).float()
        d_pos_obs = self._duct_prog[self.duct_node] * d_vis
        d_lane_obs = self._duct_lane[self.duct_node].float() * d_vis

        cam_obs = torch.cat(
            [
                torch.stack(
                    [
                        (self.freddy_prog / 500.0).clamp(0.0, 1.0) * v_c1.float(),
                        (self.rc_active & (self.rc_side == 0)).float() * v_c1.float(),
                        (self.rc_active & (self.rc_side == 1)).float() * v_c2.float(),
                        # CAM 02 shows the current threat (#681-#684), also once bought / absent; /3 in game numbering
                        (self.plush_current.float() / 3.0) * v_c2.float(),
                        (self.lefty_irrit / 1800.0).clamp(0.0, 1.0) * v_c3.float(),
                        (self.music_box / 100.0) * v_c4.float(),
                        # CAM 05 shows Foxy's stage only on his figurine (#676-#680), one pose for every stage from 4 on
                (self.foxy_stage.clamp(max=4).float() / 10.0) * (v_c5 & self.figurine_foxy).float(),
                        (self.ftfoxy_show_hour.float() / 6.0) * (v_c6 & (self._effective_ai(CHAR_FUNTIME_FOXY) > 0)).float(),
                        self.plushtrap_active.float() * v_c6.float(),
                        (self.plushtrap_banished & v_c6).float(),  # retreat pose once scared off (#1262-#1264); watch time is memory
                        (self.cam_coins.float() / 11.0) * on_cams.float(),
                        (self.rb_active & on_cams & (self.cam_id == self.rb_guitar_cam)).float(),
                        (self.tf_gameover & v_c8).float(),
                        (on_cams & (self.cando_cam == self.cam_id)).float(),
                        v_c7.float(),
                    ],
                    dim=1,
                ),
                tf_hugs_oh,
                tf_door_oh,
                v_norm,
                d_pos_obs,
                d_lane_obs,
            ],
            dim=1,
        )

        obs = torch.cat([hud, ctrl, threats, cam_obs, (self.scroll / SCROLL_MAX).unsqueeze(1)], dim=1)  # 147: pan
        # Office pan: cues with less than OFFV_MIN_FRAC of their sprite width on screen are not seen
        s_ = self.scroll.unsqueeze(1)
        vis_e = self._on_screen(self._offv_x0.unsqueeze(0), self._offv_x1.unsqueeze(0), self._offv_k.unsqueeze(0), s_)
        vis_slot = (vis_e.float() @ self._offv_group) > 0.0
        obs[:, self._offv_slots] = torch.where(vis_slot, obs[:, self._offv_slots], 0.0)
        # Moving / multi-part office cues (docs/pan_audit)
        vf_ = vis_ok.float()
        shown = self.foxy_parts.unsqueeze(1)  # 60: parts revealed on raises (#1103-#1107); read the highest visible one
        part_vis = self._on_screen(self._foxy_part_x0.unsqueeze(0), self._foxy_part_x1.unsqueeze(0), self._foxy_part_k.unsqueeze(0), s_)
        order = torch.arange(1, 6, device=dev).unsqueeze(0)
        lb = torch.where(part_vis & (order <= shown), order, 0).amax(dim=1)
        obs[:, 60] = (lb.float() / 5.0) * vf_
        k_toy = torch.full_like(self.scroll, TOY_K)
        tbx, tcx = self._toy_x(0), self._toy_x(1)  # 61-64: the Toys slide in on layer 2 (#621/#622)
        tb_vis = self._on_screen(tbx + TOY_BONNIE_BODY[0], tbx + TOY_BONNIE_BODY[1], k_toy, self.scroll)
        tc_vis = self._on_screen(tcx + TOY_CHICA_BODY[0], tcx + TOY_CHICA_BODY[1], k_toy, self.scroll)
        for col in (61, 62):
            obs[:, col] = torch.where(tb_vis, obs[:, col], 0.0)
        for col in (63, 64):
            obs[:, col] = torch.where(tc_vis, obs[:, col], 0.0)
        fx0 = self._freddle_x0.unsqueeze(0)  # 84: only Freddles whose spot is on screen can be counted
        fr_vis = self._on_screen(fx0, fx0 + 200.0, torch.ones_like(fx0), s_) & (order <= self.freddles.clamp(0, 5).unsqueeze(1))
        obs[:, 84] = (fr_vis.sum(dim=1).float() / 5.0) * vf_
        # 85 / 92 / 93: Jack-O-Chica and Rockstar Chica are drawn on CAM 01 / 02, not in the office (112/113 carry RC)
        obs[:, 85] = (self.joc_prog / 500.0).clamp(0.0, 1.0) * (v_c1 | v_c2).float()
        obs[:, 92] = 0.0
        obs[:, 93] = 0.0
        bnx = self._bonnet_x()  # 108: Bonnet walks in from the right on layer 2 (#1309-#1311)
        bn_vis = self._on_screen(bnx + BONNET_BODY[0], bnx + BONNET_BODY[1], k_toy, self.scroll)
        obs[:, 108] = torch.where(bn_vis, obs[:, 108], 0.0)

        # Full-screen overlays hide every visual cue: El Chip's ad (#748-#757) and the Phantom Freddy / Phantom BB
        # scares while their overlay is still >50% opaque (#327-#331, #731-#734). Audio + HUD slots stay.
        ad_up = self.elchip_timer > 0
        blinded = (
            ad_up | (self.pfreddy_js_t > 0) | (self.pbb_js_t > 0) | (self.helpy_horn_t > 0) | (self.ftc_blind_t > 0)
        )
        if blinded.any():
            blind = torch.zeros(obs.shape[1], dtype=torch.bool, device=dev)
            blind[list(EL_CHIP_AD_BLIND_OBS)] = True
            blind[OBS_CAM_GATED_START:OBS_PAN_IDX] = True
            obs = torch.where(blinded.unsqueeze(1) & blind.unsqueeze(0), 0.0, obs)
        # Minireenas (#1317-#1325, layer 6): the dolls cover 62% of the screen but the background is see-through; only
        # small cues drop below 20% visible depending on the pan (look_dir 0 centre, 1 left, 2 right).
        mr_on = self.minireena_active & (~mon_up)
        if mr_on.any():
            centre = (self.scroll >= PAN_CENTRE_RANGE[0]) & (self.scroll <= PAN_CENTRE_RANGE[1])
            obs[:, 59] = torch.where(mr_on, 0.0, obs[:, 59])  # figurine: 0-19% visible
            for col in (68, 89):  # JJ 16%, Helpy 17% at centre
                obs[:, col] = torch.where(mr_on & centre, 0.0, obs[:, col])
            obs[:, 74] = torch.where(mr_on & (~centre), 0.0, obs[:, 74])  # Springtrap's face 11-14% when panned

        # Freddy's mask: only what shows through its eyeholes is seen
        priv_obs = obs.clone()  # the critic sees past the mask and the static
        # from the first frame it moves until it is fully off
        behind_mask = (self.mask_target | (self.mask_anim > 0)) & bool(self.cfg.mask_blind)
        if self.cfg.mask_blind:
            obs[:, 107] = torch.where((~mon_down) | (behind_mask & (obs[:, 107] < MASK_JAWS_MIN)), 0.0, obs[:, 107])
        clear = mon_down & (~behind_mask) & (obs[:, [83, 96, 97, 109]] == 0.0).all(dim=1)  # a clear look at the desk
        self.desk_seen = torch.where(clear.unsqueeze(1), obs[:, 59:61], self.desk_seen)
        if behind_mask.any():
            for col in MASK_HIDDEN_OBS:
                obs[:, col] = torch.where(behind_mask, 0.0, obs[:, col])
            if int(self.cfg.mask_blind) == 2:
                obs[:, 59:61] = torch.where(behind_mask.unsqueeze(1), self.desk_seen, obs[:, 59:61])
            for col, lo, hi in MASK_VIS_SCROLL:
                obs[:, col] = torch.where(behind_mask & ((self.scroll < lo) | (self.scroll > hi)), 0.0, obs[:, col])
            mf = self._mask_fr
            fr_show = ((s_ >= mf[:, 0]) & (s_ <= mf[:, 1])) | ((s_ >= mf[:, 2]) & (s_ <= mf[:, 3]))
            fr_show &= order <= self.freddles.clamp(0, 5).unsqueeze(1)
            obs[:, 84] = torch.where(behind_mask, torch.minimum(obs[:, 84], fr_show.sum(dim=1).float() / 5.0), obs[:, 84])

        # Camera static covers every camera, vent and duct view (constants.STATIC_HIDDEN_OBS)
        in_static = mon_up & (self.static_a < STATIC_CLEAR) & bool(self.cfg.cam_static)
        if in_static.any():
            obs[:, list(STATIC_HIDDEN_OBS)] = torch.where(in_static.unsqueeze(1), 0.0, obs[:, list(STATIC_HIDDEN_OBS)])

        # Optional domain randomization on obs (sim-to-real robustness)
        if self.cfg.obs_noise_std > 0.0:
            obs = obs + torch.randn(obs.shape, generator=self.rng, device=dev) * self.cfg.obs_noise_std
        if self.cfg.obs_dropout_prob > 0.0:
            drop = self._rand_float(obs.shape) < self.cfg.obs_dropout_prob
            obs = torch.where(drop, 0.0, obs)

        # ---- 5. Privileged Critic State (hidden simulator ground truth, NEVER given to Actor!) ----
        hidden = torch.cat(
            [
                self.ai.float() / 77.0,
                self.deleted.float(),
                self.vent_pos / self._vent_path_lens[self.vent_path],
                self.vent_wait.float() / 400.0,
                self._duct_prog[self.duct_node],
                self._duct_lane[self.duct_node].float(),
                1.0 - self.ev["duct_kill"].float() / 30.0,  # raised-screen time used up at the open end
                self.plush_active.float(),
                torch.where(self.plush_bought, -1.0, self.plush_grace.float() / 1200.0),
                torch.stack(
                    [
                        self.power / 10100.0,
                        self.vent / 500.0,
                        self.freddy_prog / 500.0,
                        self.foxy_stage.float() / 10.0,
                        self.foxy_prog / 1000.0,
                        self.chica_stage.float() / 2.0,
                        self.tf_open_t.float() / 1000.0,
                        self.tf_gameover.float(),
                        self.music_box / 100.0,
                        self.gf_timer.float() / 80.0,
                        self.pfreddy_val / 400.0,
                        self.freddles.float() / 7.0,
                        self.joc_prog / 500.0,
                        self.nm_vis / 255.0,
                        self.mm_irrit / 10000.0,
                        self.lefty_irrit / 1800.0,
                        self.rf_timer.float() / 1620.0,
                        self.rb_timer.float() / 1000.0,
                        self.rc_timer.float() / 900.0,
                        self.wbonnie_timer.float() / 250.0,
                        self.afton_timer.float() / 130.0,
                        torch.where(
                            self.plushtrap_banished,
                            -1.0,
                            torch.where(self.plushtrap_active, 0.1 + 0.9 * (self.plushtrap_prog.float() / 1200.0), 0.0),
                        ),
                        self.nchica_beak / 710.0,
                        self.bonnet_timer.float() / 180.0,
                        self.xor_spawned.float(),
                        self.ftfoxy_missed.float(),
                        self.figurine_foxy.float(),           # 305: whose figurine is on the desk (even when covered)
                        self.figurine_primed.float(),         # 306: a flip-down would swap it (#1080-#1083)
                        self.foxy_h.float() / 3.0,            # 307: Foxy's speed-up H (#1094/#1102)
                    ],
                    dim=1,
                ),
            ],
            dim=1,
        )
        priv_state = torch.cat([priv_obs, hidden], dim=1)

        # ---- 6. Strictly Observable Invalid-Action Mask ----
        action_mask = torch.ones((N, TOTAL_ACTION_LOGITS), dtype=torch.bool, device=dev)

        # Head 0..3 (doors/vents): cannot close if power_out or JJ disabled (or W.Chica jammed front vent)
        no_doors = self.power_out | (self.jj_disable_t > 0)
        action_mask[:, self._head_offsets[0][0] + 1] = ~no_doors
        action_mask[:, self._head_offsets[1][0] + 1] = ~no_doors
        action_mask[:, self._head_offsets[2][0] + 1] = ~(no_doors | (self.wchica_jammed & ~behind_mask))  # the jam itself is hidden behind the mask
        action_mask[:, self._head_offsets[3][0] + 1] = ~no_doors

        # Head 4 (fan) & Head 5 (tool): off only if power_out
        action_mask[:, self._head_offsets[4][0] + 1] = ~self.power_out
        t0, t1 = self._head_offsets[5]
        action_mask[:, t0 + 1 : t1] = (~self.power_out).unsqueeze(1)

        # Head 6 (mask): only when MON_DOWN and not power_out
        action_mask[:, self._head_offsets[6][0] + 1] = mon_down & (~self.power_out) & (self.vent > 0.0)

        # Head 7 (flashlight): only when not power_out and BB didn't disable
        action_mask[:, self._head_offsets[7][0] + 1] = (~self.power_out) & (self.bb_disable_t == 0)

        # Head 8 (office_action): strictly observable UI buttons!
        o0, _ = self._head_offsets[8]
        can_look = mon_down | ((self.mon_state == MON_FLIP_DOWN) & bool(self.cfg.flip_light))  # #5-#10 only ask for "screen up?" = 0
        action_mask[:, o0 + OFF_LOOK_LEFT] = can_look
        action_mask[:, o0 + OFF_LOOK_RIGHT] = can_look
        helpy_open = mon_down | ((self.mon_state == MON_FLIP_DOWN) & (self.mon_timer < self.MON_FLIP_FRAMES) & bool(self.cfg.fall_acts))
        action_mask[:, o0 + OFF_CLICK_HELPY] = helpy_open & self.helpy_active & (~self.power_out)
        action_mask[:, o0 + OFF_TOGGLE_WET_FLOOR] = mon_down
        action_mask[:, o0 + OFF_SHOCK_SCRAP_BABY] = mon_down & (~self.power_out) & (self.sbaby_stage >= 1)
        action_mask[:, o0 + OFF_OMC_CATCH] = self.omc_active & (~self.power_out)
        action_mask[:, o0 + OFF_DISMISS_EL_CHIP] = self.elchip_timer > 0
        action_mask[:, o0 + OFF_TYPE_LOL] = self.lolbit_active
        action_mask[:, o0 + OFF_CLICK_BONNET] = mon_down & self.bonnet_active
        action_mask[:, o0 + OFF_PAY_ROCKSTAR_FREDDY] = mon_down & self.rf_active & (self.faz_coins >= 5)
        action_mask[:, o0 + OFF_MUTE_PHONE] = self.phone_mute_t > 0
        action_mask[:, o0 + OFF_CLICK_PARROT] = mon_down & self.rfoxy_parrot
        # While the screen is covered (or Minireenas hide Helpy) the clicks stay legal but must not reveal hidden state
        vis_blind = (self.pfreddy_js_t > 0) | (self.pbb_js_t > 0) | (self.helpy_horn_t > 0) | (self.ftc_blind_t > 0)
        if vis_blind.any():
            vb = vis_blind
            action_mask[:, o0 + OFF_CLICK_HELPY] = torch.where(vb, helpy_open & (~self.power_out), action_mask[:, o0 + OFF_CLICK_HELPY])
            action_mask[:, o0 + OFF_SHOCK_SCRAP_BABY] = torch.where(vb, mon_down & (~self.power_out), action_mask[:, o0 + OFF_SHOCK_SCRAP_BABY])
            action_mask[:, o0 + OFF_OMC_CATCH] |= vb & (~self.power_out)
            action_mask[:, o0 + OFF_TYPE_LOL] |= vb
            action_mask[:, o0 + OFF_CLICK_BONNET] = torch.where(vb, mon_down, action_mask[:, o0 + OFF_CLICK_BONNET])
            action_mask[:, o0 + OFF_PAY_ROCKSTAR_FREDDY] = torch.where(
                vb, mon_down & (self.faz_coins >= 5), action_mask[:, o0 + OFF_PAY_ROCKSTAR_FREDDY]
            )
            action_mask[:, o0 + OFF_CLICK_PARROT] = torch.where(vb, mon_down, action_mask[:, o0 + OFF_CLICK_PARROT])
        # Rockstar Foxy's parrot is pure risk (his help menu cannot be clicked): masked out for the policy
        action_mask[:, o0 + OFF_CLICK_PARROT] = False
        pan_centre = (self.scroll >= PAN_CENTRE_RANGE[0]) & (self.scroll <= PAN_CENTRE_RANGE[1])
        mr_helpy = (~vis_blind) & self.minireena_active & mon_down & pan_centre
        if mr_helpy.any():
            action_mask[:, o0 + OFF_CLICK_HELPY] = torch.where(mr_helpy, ~self.power_out, action_mask[:, o0 + OFF_CLICK_HELPY])
        hid = behind_mask & (~vis_blind)  # what the mask hides can't be aimed at
        action_mask[:, o0 + OFF_CLICK_HELPY] &= ~(hid & (self.scroll < 100.0))
        action_mask[:, o0 + OFF_SHOCK_SCRAP_BABY] &= ~hid
        for a_id in (OFF_CLICK_HELPY, OFF_TOGGLE_WET_FLOOR, OFF_SHOCK_SCRAP_BABY, OFF_PAY_ROCKSTAR_FREDDY):  # off-view targets
            action_mask[:, o0 + a_id] &= self._click_visible(torch.full_like(self.look_dir, a_id).long())
        if int(self.cfg.mask_pointer) == 2:  # the player doesn't send the pointer onto Nightmarionne while he sees him there
            on_him = (~vis_blind) & (self.nm_vis < 240.0) & (self.nm_zone == torch.where(self.wet_floor_side > 0, 3, 1))
            action_mask[:, o0 + OFF_TOGGLE_WET_FLOOR] &= ~on_him
        bn_hidden = self.bonnet_active & (~vis_blind) & (~self._click_visible(torch.full_like(self.look_dir, OFF_CLICK_BONNET).long()))
        action_mask[:, o0 + OFF_CLICK_BONNET] &= ~bn_hidden
        if ad_up.any():
            for a_id in range(NUM_OFFICE_ACTIONS):
                if a_id not in EL_CHIP_AD_OFFICE_ACTIONS:
                    action_mask[:, o0 + a_id] &= ~ad_up

        # Head 9 (monitor_action): strictly observable monitor & camera controls!
        m0, m1 = self._head_offsets[9]
        vent_ok = self.vent > 0.0
        can_open = mon_down & (~self.power_out) & (self.omc_lock_t == 0) & (self.mask_anim == 0) & vent_ok
        can_close = mon_up & (self.vent_force_timer == 0) & vent_ok & (~self.power_out)
        # Presses during a flip are ignored (#93/#97). Behind an early click the player's S waits for the click, then goes out
        s_waits = (self.mon_state == MON_FLIP_UP) & (~self.power_out) & (~self.lower_next)
        click_waits = self._click_waits()
        alone = bool(self.cfg.fall_acts) & (self.mon_timer <= self.MON_FLIP_FRAMES - ALONE_FRAMES)
        falls = (self.mon_state == MON_FLIP_DOWN) & (self.mon_timer <= AHEAD_FRAMES) & (~self.power_out) & (~self.raise_next) & (self.omc_lock_t <= self.mon_timer) & bool(self.cfg.fall_acts)
        action_mask[:, m0 + MACT_TOGGLE_MON] = can_open | can_close | (s_waits & (click_waits | alone) & (self.cfg.early_clicks >= 2)) | falls
        action_mask[:, m0 + MACT_ZERO_FLIP] = s_waits & ~click_waits & (self.cfg.early_clicks >= 3)
        # All camera/system clicks require MON_UP; powered buttons also need power (#366, #374-#376, #660/#661,
        # #494-#495/#582-#584, #377-#378/#455-#456/#465, #867-#869, #975-#978, #1139); each button needs its system's UI
        # on screen, while the three tabs are always shown (clicking the current one hides Phantom Mangle)
        pwr_up = mon_up & (~self.power_out)
        pwr_cams = on_cams & (~self.power_out)
        action_mask[:, m0 + MACT_RESET_VENT : m1] = mon_up.unsqueeze(1)
        action_mask[:, m0 + MACT_RESET_VENT] = pwr_up
        action_mask[:, m0 + MACT_CAM_1 : m0 + MACT_CAM_8 + 1] = pwr_cams.unsqueeze(1)
        action_mask[:, m0 + MACT_SYS_VENTS] = pwr_up
        action_mask[:, m0 + MACT_SYS_DUCTS] = pwr_up
        action_mask[:, m0 + MACT_SYS_CAMS] = pwr_up
        action_mask[:, m0 + MACT_VENT_SNARE_0 : m0 + MACT_VENT_SNARE_2 + 1] = (pwr_up & (self.sys_view == SYS_VENTS)).unsqueeze(1)
        action_mask[:, m0 + MACT_DUCT_LURE_L : m0 + MACT_DUCT_CLOSE_R + 1] = (pwr_up & (self.sys_view == SYS_DUCTS)).unsqueeze(1)
        action_mask[:, m0 + MACT_WIND_MUSIC_BOX] = pwr_cams & (self.cam_id == CAM_04_KITCHEN)  # #348-#349 need power
        action_mask[:, m0 + MACT_CHANGE_MUSIC] = pwr_cams & (self.cam_id == CAM_04_KITCHEN)
        action_mask[:, m0 + MACT_TF_DOOR_0 : m0 + MACT_TF_DOOR_2 + 1] = (pwr_cams & (self.cam_id == CAM_08_TOY_FREDDY)).unsqueeze(1)
        # Early clicks: while the screen rises, Reset Ventilation can be aimed at; the glide starts at once and the click
        # lands on the first fully-up frame (map buttons / tabs stay closed: their rising-state logits are untrained)
        rising = (self.mon_state == MON_FLIP_UP) & (~self.power_out) & bool(self.cfg.early_clicks)
        action_mask[:, m0 + MACT_RESET_VENT] |= rising
        if self.cfg.flip_light and self.cfg.early_clicks >= 3:  # policies for the unlocked game learn from a teacher who also aims at these
            for a in (MACT_CAM_2, MACT_CAM_5, MACT_CAM_5 + 1, MACT_CAM_7):
                action_mask[:, m0 + a] |= rising & (self.sys_view == SYS_CAMS)
        # Coins, the guitar and the shop are clicked by sight: hidden under a full-screen overlay (which is itself
        # visible), so they are unavailable then and can't reveal what is behind it
        cam_blind = ad_up | vis_blind
        see_cams = pwr_cams & (~cam_blind)
        action_mask[:, m0 + MACT_COLLECT_COINS] = see_cams & (self.cam_coins > 0)
        action_mask[:, m0 + MACT_BUY_DEATH_COIN] = (
            see_cams & (self.cam_id == CAM_07_PRIZE_CORNER) & (~self.has_death_coin) & (~self.death_coin_used) & (self.faz_coins >= 10)
        )
        # Death Coin usable on valid camera or Rockstar Bonnie in office
        dc_valid_cam = on_cams & (
            (self.cam_id == CAM_03_LEFTY)
            | (self.cam_id == CAM_04_KITCHEN)
            | (self.cam_id == CAM_05_PIRATE_COVE)
            | (self.cam_id == CAM_06_FUNTIME_COVE)
            | (self.cam_id == CAM_08_TOY_FREDDY)
        )
        action_mask[:, m0 + MACT_USE_DEATH_COIN] = self.has_death_coin & (
            dc_valid_cam | (mon_down & (~ad_up) & (self.rb_active | vis_blind))
        )
        buys, uses = self._coin_aims()
        action_mask[:, m0 + MACT_BUY_DEATH_COIN] |= rising & buys
        action_mask[:, m0 + MACT_USE_DEATH_COIN] |= rising & uses
        action_mask[:, m0 + MACT_CLICK_GUITAR] = see_cams & (~in_static) & self.rb_active & (self.cam_id == self.rb_guitar_cam)
        # Shop (#967-#969, #976-#978): one button per plushie in the roster not bought yet, priced on its card
        pl_eff = torch.where(self.deleted[:, self._plush_char_ids], 0, self.ai[:, self._plush_char_ids])
        pl_price = (pl_eff // 10) * 5 + 10
        on_shop = see_cams & (self.cam_id == CAM_07_PRIZE_CORNER)
        for k in range(3):
            action_mask[:, m0 + BUY_PLUSH_ACTIONS[k]] = (
                on_shop & (pl_eff[:, k] > 0) & (~self.plush_bought[:, k]) & (self.faz_coins >= pl_price[:, k])
            )

        # Smooth-mouse travel masking: while the pointer glides (its click lands when the glide ends), other targets
        # wait, so the Actor sees cursor availability without phantom dropped clicks (keyboard stays instant)
        if self.cfg.mouse_travel_frames > 0:
            gliding = (self.mouse_cd > 0) | (self.mouse_pend >= 0)
            if gliding.any():
                for a_off_id in (
                    OFF_CLICK_HELPY,
                    OFF_TOGGLE_WET_FLOOR,
                    OFF_SHOCK_SCRAP_BABY,
                    OFF_CLICK_BONNET,
                    OFF_PAY_ROCKSTAR_FREDDY,
                    OFF_MUTE_PHONE,
                    OFF_CLICK_PARROT,
                ):
                    blk = gliding & (self.last_mouse_target != (100 + a_off_id))
                    action_mask[:, o0 + a_off_id] &= ~blk
                for a_mon_id in range(MACT_RESET_VENT, NUM_MONITOR_ACTIONS):
                    # every coin pickup is a fresh move, hit or miss, so it always waits for the glide
                    blk = gliding if a_mon_id == MACT_COLLECT_COINS else gliding & (self.last_mouse_target != (200 + a_mon_id))
                    action_mask[:, m0 + a_mon_id] &= ~blk

        return obs, priv_state, action_mask
