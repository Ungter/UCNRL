// Native sm_86 CUDA 60 FPS Ultimate Custom Night Simulator
// 1 CUDA thread = 1 independent UCN environment, zero CPU-GPU sync, writing directly
// into PyTorch CUDA tensors on the active CUDA stream.
// Matches ucnrl/sim/env.py (VectorizedUCNEnv) index-for-index (OBS=148, PRIV=305, MASK=64).

#include <cuda_runtime.h>
#include <stdint.h>
#include <math.h>

#ifdef _WIN32
#define API extern "C" __declspec(dllexport)
#else
#define API extern "C"
#endif

static constexpr int FPS = 60;
static constexpr int HOUR_FRAMES = 2700;
static constexpr int NIGHT_FRAMES = 16200;
static constexpr int NUM_MAIN_CHARS = 50;
static constexpr int OBS_DIM = 148;  // 147 = office pan
static constexpr int PRIV_DIM = 308;
// plushie index (N. Bonnie, N. Mangle, Circus Baby) -> the game's "current threat" number (#986-#988, #997-#1002)
__device__ __constant__ int PL_GAME_ID[3] = {1, 3, 2};  // + figurine owner, primed, Foxy H (critic only)
static constexpr int MASK_DIM = 67;
static constexpr int MON_FLIP_FRAMES = 13;   // "Active 15" anims 12/13: 11 frames @ speed 90 -> ceil(12.2) (#93-#109)
static constexpr int MASK_ANIM_FRAMES = 10;  // "mask" anims 14/12 (#606-#610): off or on for 9 loops in 95 % of 2,929 live flips
static constexpr int TOOL_KEY_COOLDOWN = 10; // "RFreddy".AltVal[H] = 10 on every tool key (#119-#132, #1052)

// Character IDs
enum CharID {
    C_FREDDY = 0, C_BONNIE = 1, C_CHICA = 2, C_FOXY = 3, C_TOY_FREDDY = 4,
    C_TOY_BONNIE = 5, C_TOY_CHICA = 6, C_MANGLE = 7, C_BB = 8, C_JJ = 9,
    C_WCHICA = 10, C_WBONNIE = 11, C_MARIONETTE = 12, C_GF = 13, C_SPRINGTRAP = 14,
    C_PMANGLE = 15, C_PFREDDY = 16, C_PBB = 17, C_NFREDDY = 18, C_NBONNIE = 19,
    C_NFB = 20, C_NIGHTMARE = 21, C_JOC = 22, C_NMANGLE = 23, C_NIGHTMARIONNE = 24,
    C_NBB = 25, C_OMC = 26, C_BABY = 27, C_BALLORA = 28, C_FTFOXY = 29,
    C_ENNARD = 30, C_TRASH = 31, C_HELPY = 32, C_HFROG = 33, C_HIPPO = 34,
    C_PIGPATCH = 35, C_NEDD = 36, C_ORVILLE = 37, C_RFREDDY = 38, C_RBONNIE = 39,
    C_RCHICA = 40, C_RFOXY = 41, C_MMAN = 42, C_ELCHIP = 43, C_FTCHICA = 44,
    C_MOLTEN = 45, C_SBABY = 46, C_AFTON = 47, C_LEFTY = 48, C_PHONE = 49,
    C_RXQ = 50, C_PLUSHTRAP = 51, C_NCHICA = 52, C_BONNET = 53, C_MINIREENAS = 54,
    C_LOLBIT = 55, C_POWER_OUT = 56
};

// Monitor / System / Tool / Action enums
static constexpr int MON_DOWN = 0, MON_FLIP_UP = 1, MON_UP = 2, MON_FLIP_DOWN = 3;
static constexpr int SYS_CAMS = 0, SYS_VENTS = 1, SYS_DUCTS = 2;
static constexpr int CAM_1 = 0, CAM_2 = 1, CAM_3 = 2, CAM_4 = 3, CAM_5 = 4, CAM_6 = 5, CAM_7 = 6, CAM_8 = 7;
static constexpr int TOOL_NONE = 0, TOOL_GEN = 1, TOOL_SV = 2, TOOL_HEATER = 3, TOOL_AC = 4, TOOL_GMB = 5;

static constexpr int OFF_NOOP = 0, OFF_LOOK_L = 1, OFF_LOOK_R = 2, OFF_HELPY = 3, OFF_WET = 4,
    OFF_SHOCK = 5, OFF_OMC = 6, OFF_ELCHIP = 7, OFF_LOL = 8, OFF_BONNET = 9,
    OFF_PAY_RF = 10, OFF_MUTE = 11, OFF_PARROT = 12;
static constexpr int NUM_OFFICE_ACTIONS = 13;

// ---- Office pan (#2-#10, #24/#25) ----
// The 2500-px office is seen through a 1920-px window; scroll = "Active 2".X - 960 in [0, 580]. The cursor in the
// screen-edge zones moves it 10 / 25 / 40 px per frame; the look actions hold the cursor in the outermost zone.
// Panning waits for the night's fade-in and stops while the screen is up. Mirrored in env.py / constants.py.
static constexpr float SCROLL_MAX = 580.0f, VIEW_W = 1920.0f, PAN_SPEED = 40.0f, OFFV_MIN_FRAC = 0.2f;
static constexpr int PAN_LOCK_FRAMES = 52, OBS_PAN_IDX = 147;
// Layers scroll with parallax (XCoeff L0 1, L1 0.6, L2 0.8; "ScrollingIndependant" objects 0): an object at layer
// x-range [x0, x1) sits at screen [x0 - k*scroll, x1 - k*scroll) on the 1920-px screen.
// Office cues tied to a place: obs slot + layer x-range + k (several ranges per slot = any visible). Sorted by slot.
// constants.OFFICE_VIS_RANGES is the reference copy.
static constexpr int OFFV_N = 4;
__device__ __constant__ int OFFV_SLOT[OFFV_N] = {67, 68, 69, 70};
__device__ __constant__ float OFFV_X0[OFFV_N] = {2295.0f, 2294.0f, 245.0f, 2100.0f};
__device__ __constant__ float OFFV_X1[OFFV_N] = {2570.0f, 2640.0f, 365.0f, 2220.0f};
__device__ __constant__ float OFFV_K[OFFV_N] = {1.0f, 1.0f, 1.0f, 1.0f};
// Office click targets (layer x-range + k; x0 < -9000 = not tied to the pan). constants.OFFICE_CLICK_RANGES.
__device__ __constant__ float OFFC_X0[NUM_OFFICE_ACTIONS] = {-10000.0f, -10000.0f, -10000.0f, 962.0f, -10000.0f, 890.0f, -10000.0f, -10000.0f, -10000.0f, -10000.0f, 1625.0f, -10000.0f, -10000.0f};
__device__ __constant__ float OFFC_X1[NUM_OFFICE_ACTIONS] = {-10000.0f, -10000.0f, -10000.0f, 1076.0f, -10000.0f, 1017.0f, -10000.0f, -10000.0f, -10000.0f, -10000.0f, 1769.0f, -10000.0f, -10000.0f};
__device__ __constant__ float OFFC_K[NUM_OFFICE_ACTIONS] = {0, 0, 0, 1.0f, 0, 0.8f, 0, 0, 0, 0, 1.0f, 0, 0};

// Moving / multi-part cues (constants.FOXY_PART_RANGES ... WET_SIGN_RANGES)
__device__ __constant__ float FOXY_PART_X0[5] = {275.0f, 190.0f, 1980.0f, 2030.0f, 965.0f};
__device__ __constant__ float FOXY_PART_X1[5] = {675.0f, 519.0f, 2235.0f, 2317.0f, 1399.0f};
__device__ __constant__ float FOXY_PART_K[5] = {1.0f, 1.0f, 1.0f, 1.0f, 0.8f};
__device__ __constant__ float FREDDLE_X0[5] = {1050.0f, 1420.0f, 830.0f, 370.0f, 1905.0f};
// What Freddy's mask hides (constants.MASK_HIDDEN_OBS / MASK_VIS_SCROLL / MASK_FREDDLE_SCROLL)
static constexpr int MASK_HID_N = 6, MASK_VIS_N = 3;
static constexpr float MASK_JAWS_MIN = 0.45f;
static constexpr int NM_AWAY_FRAMES = 60;
static constexpr int NM_SEEN_FRAMES = 8;
static constexpr int OPENING_LOOPS = 310, NM_RIGHT_ABOVE = 0;  // constants.NM_RIGHT_ABOVE
static constexpr float SAFE_PAN = 430.0f;
static constexpr float OMC_LO = 106.0f, OMC_HI = 358.0f, OMC_TARGET = 244.0f, OMC_REACH = 39.0f, OMC_TURN = 100.7655f;  // constants.OMC_FISH
static constexpr int STATIC_CURSE_FRAME = 50;
static constexpr int STATIC_CLEAR = 128;  // constants.STATIC_*: a view reads once its static is at most half opaque
__device__ __constant__ int MASK_HID[MASK_HID_N] = {59, 60, 67, 68, 74, 78};
__device__ __constant__ int MASK_VIS_SLOT[MASK_VIS_N] = {66, 87, 89};
__device__ __constant__ float MASK_VIS_LO[MASK_VIS_N] = {0.0f, 40.0f, 100.0f};
__device__ __constant__ float MASK_VIS_HI[MASK_VIS_N] = {460.0f, 580.0f, 580.0f};
__device__ __constant__ float MASK_FR[5][4] = {{0.0f, 140.0f, 230.0f, 580.0f}, {0.0f, 510.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 1.0f, 0.0f},
                                               {1.0f, 0.0f, 1.0f, 0.0f}, {1.0f, 0.0f, 1.0f, 0.0f}};
static constexpr float TOY_K = 0.8f, LOOK_S0 = 782.0f, LOOK_S1 = 1142.0f;
static constexpr float TB_X0 = 2500.0f, TB_STOP = 1100.0f, TC_X0 = 0.0f, TC_STOP = 1400.0f, TOY_STEP = 7.0f;
static constexpr float TB_BODY0 = 54.0f, TB_BODY1 = 800.0f, TB_LOOK0 = 124.0f, TB_LOOK1 = 560.0f;
static constexpr float TC_BODY0 = -902.0f, TC_BODY1 = -64.0f, TC_LOOK0 = -762.0f, TC_LOOK1 = -134.0f;
static constexpr float NBB_HIT_STAND = 254.0f, BONNET_X0 = 2694.0f, BONNET_STEP = 10.0f;
static constexpr int BONNET_KILL_FRAMES = 265;
__device__ __constant__ float WET_X0[2] = {475.0f, 1850.0f};
__device__ __constant__ float WET_X1[2] = {601.0f, 1975.0f};

__device__ __forceinline__ float screen_overlap(float x0, float x1, float k, float scroll, float s0, float s1) {
    return fminf(x1 - k * scroll, s1) - fmaxf(x0 - k * scroll, s0);
}
__device__ __forceinline__ bool office_visible(float x0, float x1, float k, float scroll) {
    if (x0 < -9000.0f) return true;
    return screen_overlap(x0, x1, k, scroll, 0.0f, VIEW_W) >= OFFV_MIN_FRAC * fmaxf(x1 - x0, 1.0f);
}
__device__ __forceinline__ float toy_x(int i, int t) {  // layer-2 x of Toy Bonnie (0) / Toy Chica (1) t frames after arrival
    return (i == 0) ? fmaxf(TB_X0 - TOY_STEP * (float)t, TB_STOP) : fminf(TC_X0 + TOY_STEP * (float)t, TC_STOP);
}
__device__ __forceinline__ float omc_fish_x(int loop) {  // constants.omc_fish_x
    return OMC_LO + (OMC_HI - OMC_LO) * 2.0f / OMC_TURN * fabsf(fmodf((float)loop, OMC_TURN) - 0.5f * OMC_TURN);
}
__device__ __forceinline__ bool nbb_lit(bool standing, float sc) {
    return standing ? (sc >= NBB_HIT_STAND) : ((sc >= 337.0f && sc <= 372.0f) || sc >= 385.0f);
}

// ---- Decompiled geometry (tools/ucn_decomp; see docs/DECOMP_SIM_AUDIT.md) ----
// Vent path movements: path length / 7.5 px per speed-unit-second. Every node resets the speed to the node speed.
static constexpr int NUM_VENT_PATHS = 4;   // 0..2 = Mangle's three paths (2 also W.Chica & Springtrap), 3 = Ennard & Molten
__device__ __constant__ float VENT_LENS[NUM_VENT_PATHS] = {127.2f, 227.7333f, 277.3333f, 225.2f};
__device__ __constant__ int VENT_NSEG[NUM_VENT_PATHS] = {4, 6, 6, 6};
__device__ __constant__ float VENT_SEG_END[NUM_VENT_PATHS][6] = {
    {44.1333f, 87.3333f, 112.1333f, 127.2f, 127.2f, 127.2f},
    {32.4f, 56.0f, 119.8667f, 146.4f, 172.8f, 227.7333f},
    {32.5333f, 56.5333f, 144.8f, 211.3333f, 262.9333f, 277.3333f},
    {32.4f, 56.0f, 119.2f, 145.0667f, 171.3333f, 225.2f},
};
// Duct map: 40 "move node" objects. A roll moves the icon to a random node overlapping its 100x130 range box
// (own node included). CSR adjacency; exits are the two bottom nodes; lure L/R sit on the middle-row side
// intersections (the usual expert placement: the lure holds whatever its 200x200 box reaches).
static constexpr int DUCT_N = 40, DUCT_EXIT_L = 38, DUCT_EXIT_R = 39, DUCT_START_L = 0, DUCT_START_R = 1;
static constexpr int DUCT_RETURN = 8, DUCT_LURE_L = 19, DUCT_LURE_R = 24;
__device__ __constant__ int DUCT_OFF[DUCT_N + 1] = {0,3,5,10,15,18,22,27,32,37,42,45,50,54,61,67,73,77,82,87,91,95,99,102,108,113,118,121,124,130,136,140,144,147,152,155,158,161,166,169,172};
__device__ __constant__ int DUCT_ADJ[172] = {0,2,4,1,3,0,2,4,6,7,1,3,9,10,11,4,6,7,5,6,14,16,4,5,6,14,16,4,7,8,13,17,7,8,9,13,17,8,9,10,13,17,9,10,11,10,11,12,15,18,11,12,15,18,7,8,9,13,17,20,21,5,6,14,16,19,25,11,12,15,18,23,24,14,16,19,25,13,17,20,21,27,15,18,23,24,28,19,25,29,31,17,20,21,27,17,20,21,22,21,22,23,18,22,23,24,28,30,18,23,24,28,30,19,25,26,29,31,25,26,27,20,26,27,23,24,28,30,35,37,19,25,29,31,32,33,28,30,35,37,29,31,32,33,31,32,33,31,32,33,34,38,33,34,38,30,35,37,36,37,39,30,35,36,37,39,33,34,38,36,37,39};
__device__ __constant__ uint8_t DUCT_LURE_OK[2][DUCT_N] = {
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,1,0,0,1,0,0,0,0,0,1,1,0,0,1,0,0,0,0,0,0,0,0,0,0},
    {0,0,0,0,0,0,0,0,0,0,0,0,0,0,0,1,0,0,1,0,0,0,1,1,1,0,0,0,1,0,0,0,0,0,0,0,0,0,0,0},
};
__device__ __constant__ float DUCT_PROG[DUCT_N] = {0.0f,0.0f,0.1077f,0.1077f,0.2308f,0.2385f,0.2385f,0.2385f,0.2385f,0.2385f,0.2385f,0.2385f,0.2385f,0.3385f,0.3462f,0.3462f,0.4462f,0.4538f,0.4615f,0.5692f,0.5692f,0.5692f,0.5692f,0.5692f,0.5692f,0.5769f,0.5769f,0.5769f,0.6769f,0.6846f,0.7846f,0.7923f,0.8769f,0.8769f,0.8769f,0.8769f,0.8846f,0.8846f,0.9923f,1.0f};
__device__ __constant__ uint8_t DUCT_LANE[DUCT_N] = {0,1,0,1,0,0,0,0,0,1,1,1,1,0,0,1,0,0,1,0,0,1,1,1,1,0,0,0,1,0,1,0,0,0,0,1,1,1,0,1};
// Dee Dee's 22 roster slots (night-frame events #1196-#1217), then 23..28 = RXQ, Plushtrap, N.Chica, Bonnet, Minireenas, Lolbit
__device__ __constant__ int DEEDEE_CHARS[22] = {0, 3, 4, 5, 6, 7, 8, 9, 18, 22, 20, 11, 28, 39, 31, 24, 37, 47, 13, 42, 41, 12};
static constexpr int PF_SCARE_FRAMES = 64;   // PhantomFscare alpha 0 -> 128 at +2/frame
static constexpr int PBB_SCARE_FRAMES = 89;  // PhantomFscare 2 alpha -50 -> 128 at +2/frame
static constexpr int PBB_HIDE_FRAMES = 152;  // ... and back at 255 (#736)

// El Chip ad blinding (mirror of constants.EL_CHIP_AD_BLIND_OBS / OBS_CAM_GATED_START)
static constexpr int OBS_CAM_GATED_START = 111;
static constexpr int AD_BLIND_N = 33;
__device__ __constant__ int AD_BLIND_IDX[AD_BLIND_N] = {
    59, 60, 61, 62, 63, 64, 65, 66, 67, 68, 74, 79, 80, 81, 82, 84, 85, 86, 87, 88,
    89, 90, 91, 92, 93, 94, 99, 100, 101, 106, 107, 108, 110,
};

static constexpr int MACT_NOOP = 0, MACT_TOGGLE = 1, MACT_ZERO_FLIP = 2, MACT_RESET_VENT = 3,
    MACT_CAM_1 = 4, MACT_CAM_2 = 5, MACT_CAM_5 = 8, MACT_CAM_7 = 10, MACT_CAM_8 = 11, MACT_SYS_VENTS = 12, MACT_SYS_DUCTS = 13,
    MACT_SNARE_0 = 14, MACT_SNARE_2 = 16, MACT_LURE_L = 17, MACT_LURE_R = 18,
    MACT_DCLOSE_L = 19, MACT_DCLOSE_R = 20, MACT_WIND = 21, MACT_CHGMUS = 22,
    MACT_TF_0 = 23, MACT_TF_2 = 25, MACT_COINS = 26, MACT_BUY_DC = 27,
    MACT_USE_DC = 28, MACT_GUITAR = 29, MACT_BUY_PL_NBONNIE = 30, MACT_BUY_PL_BABY = 31, MACT_BUY_PL_NMANGLE = 32,
    MACT_SYS_CAMS = 33, NUM_MON_ACTIONS = 34;
// Shop button per plushie index (pcids order: N.Bonnie, N.Mangle, Circus Baby)
__device__ __constant__ int BUY_PL_ACT[3] = {30, 32, 31};
static constexpr int COIN_SPOTS = 11, COIN_ROLL = 20, XOR_CUE_FRAMES = 400, CLOCK_TICK_FRAMES = 6;

// Fast PCG32 per-thread RNG
struct PCG32 {
    uint64_t state;
    uint64_t inc;

    __device__ __forceinline__ void seed(uint64_t s, uint64_t seq) {
        state = 0ULL;
        inc = (seq << 1u) | 1ULL;
        next_u32();
        state += s;
        next_u32();
    }
    __device__ __forceinline__ uint32_t next_u32() {
        uint64_t old = state;
        state = old * 6364136223846793005ULL + inc;
        uint32_t xorshifted = (uint32_t)(((old >> 18u) ^ old) >> 27u);
        uint32_t rot = (uint32_t)(old >> 59u);
        return (xorshifted >> rot) | (xorshifted << ((-rot) & 31));
    }
    __device__ __forceinline__ int rand_int(int high) {
        if (high <= 1) return 0;
        return (int)(next_u32() % (uint32_t)high);
    }
    __device__ __forceinline__ float rand_f() {
        return (next_u32() >> 8) * (1.0f / 16777216.0f);
    }
    __device__ __forceinline__ float rand_norm() {
        float u1 = fmaxf(rand_f(), 1e-7f);
        float u2 = rand_f();
        return sqrtf(-2.0f * logf(u1)) * cosf(6.2831853f * u2);
    }
};

// Clickteam's "Every N seconds" is a countdown that only runs while the conditions listed above it in its event hold; otherwise it
// waits, and it is never restarted (docs/EXPERIMENT_LOG.md, 2026-12-23). Events that start with "Every" keep a common clock (the
// t.. ticks in tick_one_frame); each of these has its own. Frames per event, in this order:
enum EveryEvent {
    EV_VENT_UP, EV_VENT_DOWN,  // #367, #368: ventilation at 0 moves the screen
    EV_POWER,                  // #1125
    EV_FREDDY,                 // #725: his last stage with the left door closed
    EV_FIG_UP, EV_FIG_DOWN,    // #1080, #1081: figurine swap primed with the screen fully up / down
    EV_SNARE,                  // 3x, #585-#587: Mangle on the snare of her path
    EV_SNARE_WC = EV_SNARE + 3,  // #604
    EV_VENT_DOOR,              // 4x, #542-#545: Withered Chica, Springtrap, Ennard, Molten Freddy at the closed front vent
    EV_MANGLE = EV_VENT_DOOR + 4, EV_WCHICA,  // #534, #535: in the office / the vent, screen up
    EV_BBJJ,                   // 2x, #193, #194: closed side vent
    EV_BOX = EV_BBJJ + 2, EV_GMB, EV_WIND, EV_PUPPET,  // #353, #356, #349, #280
    EV_PF, EV_PF_HOT,          // #323, #1281
    EV_NFB,                    // 2x, #273, #274: closed door
    EV_JOC = EV_NFB + 2,       // #698: above 90 degrees
    EV_NM,                     // #383: unseen
    EV_OMC,                    // #332: not fishing, not locked
    EV_BAL,                    // 2x, #897, #898: closed door
    EV_CRATE = EV_BAL + 2,     // #1069
    EV_DUCT_HEAT,              // #466, #467
    EV_DUCT_RETURN,            // 5x, #460-#464: at the closed end
    EV_DUCT_KILL = EV_DUCT_RETURN + 5,  // 5x, #479-#483: at the open end, screen up
    EV_RCHICA = EV_DUCT_KILL + 5,  // #703: screen not up
    EV_XOR, EV_BONNET, EV_LOLBIT,  // #1307, #1309, #1330
    EV_COUNT
};
__device__ __constant__ int16_t EV_N[EV_COUNT] = {
    60, 60, 30, 60, 120, 120, 30, 30, 30, 30, 30, 30, 30, 30, 60, 60, 30, 30, 30, 60, 18, 60, 15, 3, 30, 30, 60, 60, 300, 30, 30, 180,
    6, 1800, 1800, 1800, 1800, 1800, 30, 30, 30, 30, 30, 600, 600, 300, 300};

struct EnvState {
    int16_t ev[EV_COUNT];  // frames left on each of them
    PCG32 rng;
    int32_t ai[NUM_MAIN_CHARS];       // tonight's levels (Dee Dee can raise them)
    int32_t ai_base[NUM_MAIN_CHARS];  // roster from set_ai; every reset starts from it
    uint8_t deleted[NUM_MAIN_CHARS];

    int32_t frame;
    uint8_t done, won;
    int32_t death_cause;

    float power, power_acc;
    uint8_t power_out, pout_lowered;
    int32_t power_out_t;

    float temp;
    float vent;
    int32_t vent_force_t, vent_retry_t;
    int32_t noise, usage;

    uint8_t left_door, right_door, front_vent, side_vent, fan;
    uint8_t door_st[4];   // 0 open, 1 closing, 2 closed, 3 opening (#31-#67); status "closed" = 1 or 2
    int32_t door_t[4];
    int32_t tool, tool_cd;
    uint8_t mask_target, flashlight, put_down;  // put_down: something lowers the screen in the next loop (#101)
    int32_t mask_anim, look_dir, cursor_zone;
    float scroll;        // office pan, game px 0..580
    float foxy_s4_pen;   // training-aid shaping when Foxy reaches stage 4 (raw; set per handle, kept across resets)
    int foxy_soft;       // training: Foxy's 1 in 10 at the raised screen is reported (death_cause -2), not rolled (SimConfig.foxy_soft)
    float foxy_cost;     // > 0: expected-threshold Foxy cost c (raw) replacing the old Foxy terms (set per handle)
    int32_t xor_min_f;   // training slice: XOR can't arrive before this frame (0 = game rule; set per handle)
    int32_t early_clicks;  // 1: fixed monitor buttons can be aimed at during the flip-up (set per handle)
    int32_t mask_blind;    // 1: Freddy's mask hides what its eyeholes don't show; 2: but the desk is remembered (set per handle)
    float desk_fig, desk_foxy;  // mask_blind 2: figurine and Foxy's parts (obs 59, 60) as last seen on the open desk
    float power_k;         // training aid: size of the potential for power below the line that lasts to 6 AM (set per handle)
    float lure_share;      // training aid: nights that start with the lure on the left crossing (set per handle)
    float plush_share;     // training aid: nights that start with the first one or two threats' plushies bought (set per handle)
    int32_t view_tag;      // 1: obs 92 / 93 say which parts of the real view this row lacks (training mixes; both 0 with all of it)
    int32_t mask_pointer;  // 1: the mask and the office pan need the pointer, as in the game; 2: it rests just above the mask bar
    int32_t look_pos;      // where the pointer is between the rest position (0) and the left (-) / right (+) edge, in frames of travel
    int32_t mask_go;       // frames until the pointer reaches the mask bar (0 = not on its way)
    int32_t st_c1, st_c3;  // what CAM 01 / 03 last burst into static for: Freddy's stage, Lefty's stage + 1 (0 = not on it)
    int32_t flip_light;    // 1: the flashlight works while the screen goes down, too (set per handle)
    int32_t fall_acts;     // 1: Helpy can be clicked while the screen moves, and S can be given in advance while it goes down (set per handle)
    float stir;            // training: chance per frame that the view jumps or Nightmarionne has been touched, whatever the player did (set per handle)
    int32_t cam_static;    // 1: camera views stay unreadable until their static has cleared (set per handle)
    int32_t static_a;      // the static's alpha coefficient: 0 opaque .. 255 clear
    int32_t pan_lock_t;  // fade-in lock (#24/#25)

    int32_t mon_state, mon_timer;
    uint8_t lower_next;  // S pressed during the flip-up: 1 takes the screen down the frame after it is up, 2 as the flip-up ends
    uint8_t fd_hook;     // a flip-down started ("Active 15" A=3) -> run its hooks; 2: from the flip-up, "screen up?" was never 1
    int32_t cam_next;    // camera clicked in the first frame of the raised screen, or with S right behind it: selected one frame later, see SimConfig.early_clicks (-1 = none)
    int32_t sys_view, cam_id;
    int32_t wet_floor_side, vent_snare, duct_lure_side, duct_closed_side;
    uint8_t duct_lure_placed;

    int32_t faz_coins, cam_coins;
    uint8_t has_dc, dc_used, dc_c7_seen, dc_c6_seen;
    int32_t coins_shaped;

    // 0: Freddy
    float freddy_prog;
    int32_t freddy_door_t;
    // 1 & 3: Bonnie & Foxy
    uint8_t fig_foxy, fig_primed;
    int32_t bonnie_scr_t, foxy_stage, foxy_h;
    int32_t foxy_parts;  // office parts revealed so far: a part shows on the first raise after its stage (#1103-#1107)
    float foxy_prog;
    // 2: Chica
    int32_t chica_stage;
    // 4: Toy Freddy
    int32_t tf_hugs_door, tf_closed_door, tf_open_t;
    uint8_t tf_gameover;
    // 5 & 6: Toy Bonnie / Toy Chica
    uint8_t tbc_act[2];
    int32_t tbc_t[2], tbc_leave[2];
    // Vents (5): Mangle, W.Chica, Springtrap, Ennard, Molten
    float vent_pos[5], vent_spd[5];
    int32_t vent_path[5], vent_wait[5], vent_snare_t[5], vent_door_t[5];
    uint8_t vent_seg[5], mangle_office, wchica_jammed, ennard_squeak, molten_laugh;
    int32_t ennard_vis_t;
    // 8 & 9: BB & JJ
    uint8_t bbjj_act[2];
    int32_t bbjj_t[2], bbjj_door_t[2], bb_dis_t, jj_dis_t;
    // 11: Withered Bonnie
    uint8_t wb_act;
    int32_t wb_t, wb_mask_t;
    // 12: Marionette
    float music_box;
    uint8_t puppet_out;
    int32_t puppet_cam_t;
    // 13: Golden Freddy
    uint8_t gf_act, gf_f;
    int32_t gf_t;
    // 15,16,17: Phantoms
    uint8_t pm_cam, pbb_cam;
    int32_t pm_stare_t, pm_off_t, pf_js_t, pbb_stare_t, pbb_js_t, pbb_hide_t;
    float pf_val;
    // 18: Nightmare Freddy
    int32_t freddles, nf_cam_acc;
    // 19,23,27: Plushies (3)
    uint8_t pl_bought[3], pl_act[3];
    int32_t pl_hour[3], pl_grace[3];
    int32_t pl_cur;      // "current threat" shown on CAM 02 (#681-#684, #986-#988): 0 none, 1 N. Bonnie, 2 Baby, 3 N. Mangle
    // 20,21: NFB & Nightmare
    uint8_t nfb_act[2];
    int32_t nfb_t[2], nfb_door_t[2];
    // 22: Jack-O-Chica
    float joc_prog;
    // 24: Nightmarionne
    int32_t nm_zone, nm_away_t;  // nm_away_t: frames until the pointer returns to its place above the mask bar
    float nm_vis;
    // 25: Nightmare BB
    uint8_t nbb_stand, nbb_f;
    // 26: OMC
    uint8_t omc_act;
    int32_t omc_t, omc_lock_t;
    // 28: Ballora
    uint8_t bal_act;
    int32_t bal_side, bal_t;
    // 29: Funtime Foxy
    int32_t ftf_hour;
    uint8_t ftf_missed;
    // 31: Trash Gang
    int32_t cando_cam, crate_js_t;
    uint8_t crate_act;
    // 32: Helpy
    uint8_t helpy_act;
    int32_t helpy_t, helpy_horn_t;
    // 33..37: Ducts (5)
    int32_t duct_node[5], duct_b[5], duct_acc[5];
    uint8_t duct_shown[5];
    // 38..41: Rockstars
    uint8_t rf_armed, rf_act, rb_act, rc_act, rfoxy_parrot;
    int32_t rf_t, rf_ht, rb_cam, rb_t, rc_cd_t, rc_side, rc_t, rfoxy_t;
    // 42..49: MM, ElChip, FtChica, ScrapBaby, Afton, Lefty, Phone
    float mm_irrit, mm_20_acc, lefty_irrit;
    int32_t elchip_t, ftchica_t, ftc_blind_t, sb_stage, afton_t, phone_mute_t, phone_call_t, phone_tot_t;
    uint8_t sb_seen, sb_done, afton_used, afton_act, phone_calling;
    // XOR & 6 secret chars
    uint8_t xor_primed, xor_spawned, rxq_primed, rxq_used;
    int32_t xor_frame, xor_cue_t, rxq_dark_t, rxq_wait_t, dd_visits;
    uint8_t pt_act, pt_banished, pt_c6_seen, plush_c2_seen, nc_act, nc_banished;
    int32_t pt_lim, pt_prog, pt_watch, pt_rand_f;
    float pt_phi;
    float nc_beak;
    uint8_t bn_en, bn_act, mr_primed, mr_act, mr_done, lb_en, lb_act, lb_done;
    int32_t bn_t, bn_cd, mr_t, lb_t;
    // Smooth-interpolated mouse travel cooldown state
    int32_t mouse_cd, last_mouse_target, mouse_pend;  // glide frames left, pointer target, click landing at glide end
    int32_t mouse_pend_view;  // system view when the pending click's glide started (an early click needs it unchanged)
    int32_t landed;      // controller state for this step: first monitor click that took effect (200 + action), else -1
};

struct SimHandle {
    int N;
    EnvState* d_states;
};

__device__ __forceinline__ int eff_ai(const EnvState& s, int cid) {
    return s.deleted[cid] ? 0 : s.ai[cid];
}

// An early click is on its way or waits for the screen: Reset Ventilation, or CAM 02 / 05 / 06 for the routines in reflex.py
__device__ __forceinline__ bool early_click_waits(const EnvState& s) {
    return s.mouse_pend == 200 + MACT_RESET_VENT ||
           (s.early_clicks >= 3 && (s.mouse_pend == 200 + MACT_CAM_2 || (s.mouse_pend >= 200 + MACT_CAM_5 && s.mouse_pend <= 200 + MACT_CAM_7))) ||
           (s.fall_acts && (s.mouse_pend == 200 + MACT_BUY_DC || s.mouse_pend == 200 + MACT_USE_DC));
}

// fall_acts: the Death Coin can be aimed at while the screen rises, too: its button in the shop and its icon are where they are, whatever covers the
// screen, and #1148 and #1164 take the click at the start of the loop after the first raised one
__device__ __forceinline__ bool coin_aim(const EnvState& s, int a_mon) {
    if (!s.fall_acts || s.sys_view != SYS_CAMS) return false;
    if (a_mon == MACT_BUY_DC) return s.cam_id == CAM_7 && !s.has_dc && !s.dc_used && s.faz_coins >= 10;
    return a_mon == MACT_USE_DC && s.has_dc && (s.cam_id == CAM_3 || s.cam_id == CAM_4 || s.cam_id == CAM_5 || s.cam_id == CAM_6 || s.cam_id == CAM_8);
}

// "put down" (#99/#172): only a fully raised monitor is lowered (through its 12-frame animation)
static constexpr int ALONE_FRAMES = 3;  // of the flip-up, until S can be given for its end without a click (constants.py)
static constexpr int AHEAD_FRAMES = 8;  // of the flip-down in which the next S can be given (an S that was meant for the raised screen comes up to two frames late)
__device__ __forceinline__ void start_flip_down(EnvState& s) {
    if (s.mon_state == MON_UP) {
        s.mon_state = MON_FLIP_DOWN; s.mon_timer = MON_FLIP_FRAMES; s.lower_next = 0; s.fd_hook = 1;
    }
}

__device__ __forceinline__ void do_kill(EnvState& s, int cause) {
    if (!s.done) {
        s.done = 1;
        s.won = 0;
        s.death_cause = cause;
    }
}

__device__ void reset_one(EnvState& s, int enable_xor, int force_xor, int init_coins, int init_has_dc, int plush_min_hour) {
    for (int c = 0; c < NUM_MAIN_CHARS; ++c) s.ai[c] = s.ai_base[c];  // undo last night's Dee Dee boosts
    s.frame = 0;
    s.done = 0; s.won = 0; s.death_cause = -1;
    s.power = 10100.0f; s.power_acc = 0.0f; s.power_out = 0; s.pout_lowered = 0; s.power_out_t = 0;
    s.static_a = 255; s.mask_go = 0; s.look_pos = 0; s.st_c1 = 0; s.st_c3 = 0;
    s.temp = 60.0f; s.vent = 500.0f; s.vent_force_t = 0; s.vent_retry_t = 0;
    s.noise = 1; s.usage = 1;
    s.left_door = 0; s.right_door = 0; s.front_vent = 0; s.side_vent = 0;
    for (int d = 0; d < 4; ++d) { s.door_st[d] = 0; s.door_t[d] = 0; }
    s.fan = 1; s.tool = TOOL_NONE; s.tool_cd = 0; s.mask_target = 0; s.mask_anim = 0;
    s.flashlight = 0; s.put_down = 0; s.look_dir = 0; s.cursor_zone = 5;
    s.scroll = 0.0f; s.pan_lock_t = PAN_LOCK_FRAMES;  // nights start fully left ("Active 2".X = 960)
    s.mon_state = MON_DOWN; s.mon_timer = 0; s.lower_next = 0; s.cam_next = -1; s.fd_hook = 0;
    s.sys_view = SYS_CAMS; s.cam_id = CAM_1;
    s.wet_floor_side = 0; s.vent_snare = -1;  /* none set yet (#576-#584) */ s.duct_lure_side = 0;
    s.duct_lure_placed = s.lure_share > 0.0f && s.rng.rand_f() < s.lure_share; s.duct_closed_side = 1;
    s.faz_coins = init_coins; s.cam_coins = 0; s.has_dc = (uint8_t)(init_has_dc ? 1 : 0); s.dc_used = 0;
    s.dc_c7_seen = 0; s.dc_c6_seen = 0; s.coins_shaped = init_coins;
    for (int i = 0; i < NUM_MAIN_CHARS; ++i) s.deleted[i] = 0;

    s.freddy_prog = 0.0f; s.freddy_door_t = 0;
    s.fig_foxy = (s.ai[C_FOXY] > 0) ? ((s.ai[C_BONNIE] > 0) ? (uint8_t)s.rng.rand_int(2) : 1) : 0;
    s.fig_primed = 0; s.bonnie_scr_t = 0; s.foxy_prog = 0.0f; s.foxy_stage = 0; s.foxy_h = 0; s.foxy_parts = 0;
    s.chica_stage = 0;
    s.tf_hugs_door = s.rng.rand_int(3); s.tf_closed_door = -1; s.tf_open_t = 0; s.tf_gameover = 0;  // #855: Mr. Hugs stands somewhere and no door is closed: his time runs
    for (int i = 0; i < 2; ++i) { s.tbc_act[i] = 0; s.tbc_t[i] = 0; s.tbc_leave[i] = 0; }

    const float vspd[5] = {3.0f, 6.0f, 5.0f, 1.0f, 8.0f};
    const int vpath_def[5] = {0, 2, 2, 3, 3};
    for (int i = 0; i < 5; ++i) {
        s.vent_pos[i] = 0.0f;
        s.vent_spd[i] = vspd[i];
        s.vent_path[i] = (i == 0) ? s.rng.rand_int(3) : vpath_def[i];
        s.vent_seg[i] = 0; s.vent_wait[i] = 0; s.vent_snare_t[i] = 0; s.vent_door_t[i] = 0;
    }
    s.mangle_office = 0; s.wchica_jammed = 0; s.ennard_vis_t = 0; s.ennard_squeak = 0; s.molten_laugh = 0;

    for (int i = 0; i < 2; ++i) { s.bbjj_act[i] = 0; s.bbjj_t[i] = 0; s.bbjj_door_t[i] = 0; }
    s.bb_dis_t = 0; s.jj_dis_t = 0;
    s.wb_act = 0; s.wb_t = 0; s.wb_mask_t = 0;
    s.music_box = 100.0f; s.puppet_out = 0; s.puppet_cam_t = 0;
    s.gf_act = 0; s.gf_f = 0; s.gf_t = 0;
    s.pm_cam = 0; s.pm_stare_t = 0; s.pm_off_t = 0;
    s.pf_val = 255.0f; s.pf_js_t = 0;
    s.pbb_cam = 0; s.pbb_stare_t = 0; s.pbb_js_t = 0; s.pbb_hide_t = 0;
    s.freddles = 0; s.nf_cam_acc = 0;

    static const int perms_real[6][3] = {{1,3,5},{1,5,3},{3,1,5},{3,5,1},{5,1,3},{5,3,1}};
    static const int perms_late[6][3] = {{3,4,5},{3,5,4},{4,3,5},{4,5,3},{5,3,4},{5,4,3}};
    int pi = s.rng.rand_int(6);
    for (int i = 0; i < 3; ++i) {
        s.pl_bought[i] = 0; s.pl_act[i] = 0; s.pl_grace[i] = 0; s.pl_cur = 0;
        s.pl_hour[i] = (plush_min_hour >= 3) ? perms_late[pi][i] : perms_real[pi][i];
    }
    if (s.plush_share > 0.0f && s.rng.rand_f() < s.plush_share) {
        const bool two = s.rng.rand_int(2), late = plush_min_hour >= 3;
        const int until = late ? (two ? 4 : 3) : (two ? 3 : 1);  // the hour of the last threat that is paid for
        for (int i = 0; i < 3; ++i) s.pl_bought[i] = s.pl_hour[i] <= until;
    }
    for (int i = 0; i < 2; ++i) { s.nfb_act[i] = 0; s.nfb_t[i] = 0; s.nfb_door_t[i] = 0; }
    s.joc_prog = 0.0f;
    s.nm_zone = s.rng.rand_int(6) + 1; s.nm_vis = 255.0f; s.nm_away_t = 0;
    s.desk_fig = 0.0f; s.desk_foxy = 0.0f;
    s.nbb_stand = 0; s.nbb_f = 0;
    s.omc_act = 0; s.omc_t = 0; s.omc_lock_t = 0;
    s.bal_act = 0; s.bal_side = 0; s.bal_t = 0;
    s.ftf_hour = s.rng.rand_int(3) + 1; s.ftf_missed = 0;
    s.cando_cam = -1; s.crate_act = 0; s.crate_js_t = 0;
    s.helpy_act = 0; s.helpy_t = 0; s.helpy_horn_t = 0;
    for (int i = 0; i < 5; ++i) {
        s.duct_node[i] = (i == 0 || i == 2) ? DUCT_START_L : DUCT_START_R;  // Frog/Pigpatch left, Hippo/Nedd/Orville right
        s.duct_b[i] = 0; s.duct_shown[i] = 0; s.duct_acc[i] = 0;
    }
    s.rf_armed = 0; s.rf_act = 0; s.rf_t = 0; s.rf_ht = 0;
    s.rb_act = 0; s.rb_cam = 0; s.rb_t = 0;
    s.rc_cd_t = 0; s.rc_act = 0; s.rc_side = 0; s.rc_t = 0;
    s.rfoxy_parrot = 0; s.rfoxy_t = 0;
    s.mm_irrit = 0.0f; s.mm_20_acc = 0.0f;
    s.elchip_t = 0; s.ftchica_t = 0; s.ftc_blind_t = 0;
    s.sb_stage = 0; s.sb_seen = 0; s.sb_done = 0;
    s.afton_used = 0; s.afton_act = 0; s.afton_t = 0;
    s.lefty_irrit = 0.0f;
    s.phone_mute_t = 0; s.phone_calling = 0; s.phone_call_t = 0; s.phone_tot_t = 0;

    int tot_ai = 0;
    for (int i = 0; i < NUM_MAIN_CHARS; ++i) tot_ai += s.ai[i];
    s.xor_primed = (force_xor || (enable_xor && (tot_ai * 10 == 10000))) ? 1 : 0;
    s.xor_spawned = 0; s.xor_frame = -1; s.xor_cue_t = 0;
    s.rxq_primed = 0; s.rxq_used = 0; s.rxq_dark_t = 0; s.rxq_wait_t = 0;
    // Dee Dee: Binomial(4, 1/10) visits (#1280); off on XOR nights (#1308)
    s.dd_visits = 0;
    for (int k = 0; k < 4; ++k) if (s.rng.rand_int(10) == 9) s.dd_visits++;
    if (s.xor_primed) s.dd_visits = 0;
    for (int i = 0; i < EV_COUNT; ++i) s.ev[i] = EV_N[i];
    s.pt_act = 0; s.pt_banished = 0; s.pt_c6_seen = 0; s.plush_c2_seen = 0; s.pt_lim = 700 + s.rng.rand_int(500); s.pt_prog = 0; s.pt_watch = 0; s.pt_rand_f = 0; s.pt_phi = 0.0f;
    s.nc_act = 0; s.nc_banished = 0; s.nc_beak = -710.0f;
    s.bn_en = 0; s.bn_act = 0; s.bn_t = 0; s.bn_cd = 0;
    s.mr_primed = 0; s.mr_act = 0; s.mr_done = 0; s.mr_t = 0;
    s.lb_en = 0; s.lb_act = 0; s.lb_t = 0; s.lb_done = 0;
    s.mouse_cd = 0; s.last_mouse_target = -1; s.mouse_pend = -1; s.mouse_pend_view = -1;
}

// Training aid: a lure on the open end's side holds Happy Frog, Mr. Hippo and Pigpatch for good (the end moved away: paid back)
__device__ __forceinline__ float lure_potential(const EnvState& s) {
    return (s.duct_lure_placed && s.duct_lure_side != s.duct_closed_side) ? 6.0f : 0.0f;
}

// One frame of an "Every" event whose conditions above it are ``cond``: true when it fires
__device__ __forceinline__ bool every(EnvState& s, int e, bool cond) {
    if (!cond || --s.ev[e] > 0) return false;
    s.ev[e] += EV_N[e];
    return true;
}

// Nightmarionne at this place covers the target of a click (constants.NM_COVERS)
static constexpr int NM_CROSSES = 3;
__device__ __forceinline__ bool nm_covers(int to, int zone, float scroll) {
    uint32_t c[4] = {0u, 0u, 0u, 0u};
    if (to == 200 + MACT_RESET_VENT) c[2] = 0x7FFu;
    else if (to == 200 + MACT_CAM_2) { c[1] = 0xFu; c[2] = 0x3FFFFFFFu; c[3] = 0x3C0u; }
    else if (to == 200 + MACT_CAM_5) { c[1] = 0x1FFu; c[2] = 0x3C000000u; c[3] = 0x3FFFFF80u; }
    else if (to == 200 + MACT_CAM_5 + 1) { c[2] = 0x3FFFC00u; c[3] = 0x1FFFu; }
    else if (to == 200 + MACT_CAM_7) { c[1] = 0x1u; c[2] = 0x3FFF8000u; c[3] = 0x3FFFFu; }
    else if (to == 200 + MACT_BUY_DC) { c[1] = 0x1FFFFu; c[2] = 0x20000000u; c[3] = 0x3FFFC000u; }
    else if (to == 200 + MACT_USE_DC) c[0] = 0x3FC00000u;
    else if (to == 100 + OFF_HELPY) c[1] = 0x3FFFFFFFu;
    return (c[zone - 1] >> min(29, (int)(scroll / 20.0f))) & 1u;
}

// Nightmarionne's place reaches the mask bar at this pan (constants.NM_BAR_PANS)
__device__ __forceinline__ bool nm_over_bar(const EnvState& s) {
    return (s.nm_zone == 1 && s.scroll <= 130.0f) || (s.nm_zone == 2 && s.scroll >= 100.0f) || (s.nm_zone == 3 && s.scroll >= 360.0f);
}

// Nightmarionne's place reaches over the pointer's rest above the mask bar at this pan (coords.PARKING "near")
__device__ __forceinline__ bool nm_over_rest(const EnvState& s) {
    return (s.nm_zone == 1 && s.scroll <= 180.0f) || (s.nm_zone == 2 && s.scroll >= 150.0f) || (s.nm_zone == 3 && s.scroll >= 435.0f);
}

__device__ void write_obs_priv_mask(
    EnvState& s, int pt_watch_req, float obs_noise_std, float obs_dropout_prob,
    float* obs, float* priv, uint8_t* mask
) {
    const float f = (float)s.frame;
    const bool mon_up = (s.mon_state == MON_UP);
    const bool mon_down = (s.mon_state == MON_DOWN);
    const bool on_cams = mon_up && (s.sys_view == SYS_CAMS);
    const bool unscr = (s.bonnie_scr_t == 0);

    int k = 0;
    // 1. HUD (19: 0..18)
    // Night time and timer phases as a player can read them off the HUD clock (tenths of a second), not the game tick
    const float fq = (float)((s.frame / CLOCK_TICK_FRAMES) * CLOCK_TICK_FRAMES);
    obs[k++] = fq / (float)NIGHT_FRAMES;
    obs[k++] = fmodf(fq, (float)HOUR_FRAMES) / (float)HOUR_FRAMES;
    obs[k++] = fmodf(fq, 30.0f) / 30.0f;
    obs[k++] = fmodf(fq, 300.0f) / 300.0f;
    obs[k++] = fmodf(fq, 600.0f) / 600.0f;
    obs[k++] = fmodf(fq, 780.0f) / 780.0f;
    obs[k++] = fmodf(fq, 840.0f) / 840.0f;
    obs[k++] = fmodf(fq, 900.0f) / 900.0f;
    obs[k++] = fmodf(fq, 1740.0f) / 1740.0f;
    obs[k++] = floorf(s.power / 100.0f) / 100.0f;
    obs[k++] = (float)s.power_out;
    obs[k++] = (s.temp - 60.0f) / 60.0f;
    obs[k++] = (float)s.noise / 6.0f;
    obs[k++] = (float)s.usage / 6.0f;
    obs[k++] = fminf((float)s.faz_coins, 50.0f) / 50.0f;
    obs[k++] = (float)s.has_dc;
    obs[k++] = (float)s.dc_used;
    obs[k++] = fminf(fmaxf((200.0f - s.vent) / 200.0f, 0.0f), 1.0f);
    obs[k++] = (s.vent < 200.0f) ? 1.0f : 0.0f;  // #370: the down-screen ventilation warning shows below 200

    // 2. Controls (40: 19..58)
    obs[k++] = (float)s.left_door;
    obs[k++] = (float)s.right_door;
    obs[k++] = (float)s.front_vent;
    obs[k++] = (float)s.side_vent;
    obs[k++] = (float)s.fan;
    obs[k++] = (float)s.mask_target;
    obs[k++] = (s.mask_anim >= MASK_ANIM_FRAMES) ? 1.0f : 0.0f;
    obs[k++] = (float)s.flashlight;
    obs[k++] = (float)s.wet_floor_side;
    obs[k++] = (float)s.duct_lure_side;
    obs[k++] = (float)s.duct_lure_placed;
    obs[k++] = (float)s.duct_closed_side;
    obs[k++] = (s.bb_dis_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (s.jj_dis_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (s.omc_lock_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (s.bonnie_scr_t > 0) ? 1.0f : 0.0f;
    for (int i = 0; i < 6; ++i) obs[k++] = (s.tool == i) ? 1.0f : 0.0f;
    for (int i = 0; i < 4; ++i) obs[k++] = (s.mon_state == i) ? 1.0f : 0.0f;
    for (int i = 0; i < 3; ++i) obs[k++] = (s.sys_view == i) ? 1.0f : 0.0f;
    for (int i = 0; i < 8; ++i) obs[k++] = (s.cam_id == i) ? 1.0f : 0.0f;
    for (int i = 0; i < 3; ++i) obs[k++] = (s.vent_snare == i) ? 1.0f : 0.0f;

    // 3. Threats (52: 59..110)
    const bool vis_ok = mon_down && (s.pbb_js_t == 0);
    const float vf = vis_ok ? 1.0f : 0.0f;
    float mm_tier = (s.mm_irrit >= 8000.0f) ? 1.0f : ((s.mm_irrit >= 6500.0f) ? 0.67f : ((s.mm_irrit >= 5000.0f) ? 0.33f : 0.0f));
    bool st_vent = (s.vent_pos[2] >= VENT_LENS[s.vent_path[2]]) && (eff_ai(s, C_SPRINGTRAP) > 0);
    int fp = s.foxy_stage - 4; fp = fp < 0 ? 0 : (fp > 5 ? 5 : fp);

    obs[k++] = (s.fig_foxy && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = ((float)fp / 5.0f) * vf;
    obs[k++] = s.tbc_act[0] ? 1.0f : 0.0f;
    obs[k++] = (s.tbc_act[0] && s.tbc_t[0] > 250) ? 1.0f : 0.0f;
    obs[k++] = s.tbc_act[1] ? 1.0f : 0.0f;
    obs[k++] = (s.tbc_act[1] && s.tbc_t[1] > 250) ? 1.0f : 0.0f;
    obs[k++] = s.wb_act ? 1.0f : 0.0f;
    obs[k++] = (s.gf_act && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (s.bbjj_act[0] && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (s.bbjj_act[1] && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (float)s.nfb_act[0];
    obs[k++] = (float)s.nfb_act[1];
    obs[k++] = (s.bal_act && s.bal_side == 0) ? ((float)s.bal_t / 170.0f) : 0.0f;
    obs[k++] = (s.bal_act && s.bal_side == 1) ? ((float)s.bal_t / 170.0f) : 0.0f;
    obs[k++] = (float)s.afton_act;
    obs[k++] = (st_vent && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (float)s.ennard_squeak;
    obs[k++] = (float)s.molten_laugh;
    obs[k++] = (float)s.mangle_office;
    obs[k++] = (float)s.wchica_jammed;
    obs[k++] = fminf(fmaxf((255.0f - s.pf_val) / 255.0f, 0.0f), 1.0f) * vf;
    obs[k++] = (s.pm_cam && mon_up) ? 1.0f : 0.0f;
    obs[k++] = (s.pm_off_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (s.pbb_cam && on_cams) ? 1.0f : 0.0f;
    obs[k++] = (s.pbb_js_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (fminf((float)s.freddles, 5.0f) / 5.0f) * vf;
    obs[k++] = fminf(fmaxf(s.joc_prog / 500.0f, 0.0f), 1.0f) * vf;
    obs[k++] = fminf(fmaxf((255.0f - s.nm_vis) / 255.0f, 0.0f), 1.0f) * vf;
    obs[k++] = (s.nbb_stand && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (float)s.omc_act;
    obs[k++] = (s.helpy_act && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (float)s.rf_act;
    obs[k++] = (s.rb_act && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (s.rc_act && s.rc_side == 0 && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (s.rc_act && s.rc_side == 1 && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (s.rfoxy_parrot && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = mm_tier;
    obs[k++] = (s.elchip_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (s.ftchica_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (s.crate_js_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (s.sb_stage >= 1 && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (s.sb_stage >= 3 && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (s.phone_mute_t > 0) ? 1.0f : 0.0f;
    obs[k++] = (float)s.phone_calling;
    obs[k++] = (s.chica_stage == 0 && eff_ai(s, C_CHICA) > 0) ? 1.0f : 0.0f;
    obs[k++] = (float)s.puppet_out;
    obs[k++] = (s.xor_spawned && s.frame - s.xor_frame < XOR_CUE_FRAMES) ? 1.0f : 0.0f;  // XOR onset: sprite + sound
    obs[k++] = (s.rxq_dark_t > 0) ? 1.0f : 0.0f;
    obs[k++] = s.nc_act ? fminf(fmaxf((710.0f + s.nc_beak) / 710.0f, 0.0f), 1.0f) : 0.0f;
    obs[k++] = (s.bn_act && vis_ok) ? 1.0f : 0.0f;
    obs[k++] = (float)s.mr_act;
    obs[k++] = (float)s.lb_act;

    // 4. Camera-gated obs (36: 111..146)
    const bool cc = on_cams && unscr;
    const bool vc1 = cc && (s.cam_id == CAM_1);
    const bool vc2 = cc && (s.cam_id == CAM_2);
    const bool vc3 = cc && (s.cam_id == CAM_3);
    const bool vc4 = on_cams && (s.cam_id == CAM_4);
    const bool vc5 = cc && (s.cam_id == CAM_5);
    const bool vc6 = on_cams && (s.cam_id == CAM_6);
    const bool vc7 = on_cams && (s.cam_id == CAM_7);
    const bool vc8 = cc && (s.cam_id == CAM_8);

    obs[k++] = vc1 ? fminf(s.freddy_prog / 500.0f, 1.0f) : 0.0f;
    obs[k++] = (vc1 && s.rc_act && s.rc_side == 0) ? 1.0f : 0.0f;
    obs[k++] = (vc2 && s.rc_act && s.rc_side == 1) ? 1.0f : 0.0f;
    // CAM 02 shows which plushie is the current threat (#681-#684): /3 in the game's numbering (1 N. Bonnie, 2 Circus Baby,
    // 3 N. Mangle), also once it is bought or absent (#682 checks only "current threat"); 0 before 1 AM
    obs[k++] = vc2 ? ((float)s.pl_cur / 3.0f) : 0.0f;
    obs[k++] = vc3 ? fminf(s.lefty_irrit / 1800.0f, 1.0f) : 0.0f;
    obs[k++] = vc4 ? (s.music_box / 100.0f) : 0.0f;
    // CAM 05 shows Foxy's stage only on his figurine (#676-#680) and one pose for every stage from 4 on
    obs[k++] = (vc5 && s.fig_foxy) ? ((float)min(s.foxy_stage, 4) / 10.0f) : 0.0f;
    obs[k++] = (vc6 && eff_ai(s, C_FTFOXY) > 0) ? ((float)s.ftf_hour / 6.0f) : 0.0f;
    obs[k++] = (vc6 && s.pt_act) ? 1.0f : 0.0f;
    obs[k++] = (vc6 && s.pt_banished) ? 1.0f : 0.0f;  // his retreat pose once scared off (#1262-#1264); watch time is memory
    obs[k++] = on_cams ? ((float)s.cam_coins / 11.0f) : 0.0f;
    obs[k++] = (s.rb_act && on_cams && s.cam_id == s.rb_cam) ? 1.0f : 0.0f;
    obs[k++] = (vc8 && s.tf_gameover) ? 1.0f : 0.0f;
    obs[k++] = (on_cams && s.cando_cam == s.cam_id) ? 1.0f : 0.0f;
    obs[k++] = vc7 ? 1.0f : 0.0f;
    for (int i = 0; i < 3; ++i) obs[k++] = (vc8 && s.tf_hugs_door == i) ? 1.0f : 0.0f;
    for (int i = 0; i < 3; ++i) obs[k++] = (vc8 && s.tf_closed_door == i) ? 1.0f : 0.0f;
    const bool on_vents = mon_up && (s.sys_view == SYS_VENTS);
    for (int i = 0; i < 5; ++i) {
        float vp = on_vents ? fminf(s.vent_pos[i] / VENT_LENS[s.vent_path[i]], 1.0f) : 0.0f;
        if (i == 3 && s.ennard_vis_t <= 0) vp = 0.0f;
        obs[k++] = vp;
    }
    const bool on_ducts = mon_up && (s.sys_view == SYS_DUCTS);
    // Duct icons are only drawn if they moved since the last duct-view visit, sit at the exit, or the heater is on (#434-#444)
    for (int i = 0; i < 5; ++i) obs[k++] = (on_ducts && s.duct_shown[i]) ? DUCT_PROG[s.duct_node[i]] : 0.0f;
    for (int i = 0; i < 5; ++i) obs[k++] = (on_ducts && s.duct_shown[i]) ? (float)DUCT_LANE[s.duct_node[i]] : 0.0f;
    obs[k++] = s.scroll / SCROLL_MAX;  // 147: the player always knows where the office view is turned

    // Office pan: a cue with less than OFFV_MIN_FRAC of its sprite width inside [scroll, scroll + 1920] is not seen
    for (int e = 0; e < OFFV_N;) {
        const int slot = OFFV_SLOT[e];
        bool vis = false;
        for (; e < OFFV_N && OFFV_SLOT[e] == slot; ++e) vis = vis || office_visible(OFFV_X0[e], OFFV_X1[e], OFFV_K[e], s.scroll);
        if (!vis) obs[slot] = 0.0f;
    }
    // Moving / multi-part office cues (docs/pan_audit)
    {
        const float sc = s.scroll;
        // 60: Foxy's office parts appear one per stage from 4 to 8; only the highest visible part can be read
        int shown = s.foxy_parts;  // parts appear on the raise after each stage (#1103-#1107), not at the stage itself
        int lb = 0;
        for (int i = 0; i < shown; ++i) if (office_visible(FOXY_PART_X0[i], FOXY_PART_X1[i], FOXY_PART_K[i], sc)) lb = i + 1;
        obs[60] = ((float)lb / 5.0f) * vf;
        // 61-64: the Toys slide in on layer 2 from the office edges (#621/#622)
        const float tbx = toy_x(0, s.tbc_t[0]), tcx = toy_x(1, s.tbc_t[1]);
        if (!office_visible(tbx + TB_BODY0, tbx + TB_BODY1, TOY_K, sc)) { obs[61] = 0.0f; obs[62] = 0.0f; }
        if (!office_visible(tcx + TC_BODY0, tcx + TC_BODY1, TOY_K, sc)) { obs[63] = 0.0f; obs[64] = 0.0f; }
        // 84: only the Freddles whose spot is on screen can be counted
        int nf = s.freddles < 5 ? s.freddles : 5, seen = 0;
        for (int i = 0; i < nf; ++i) if (office_visible(FREDDLE_X0[i], FREDDLE_X0[i] + 200.0f, 1.0f, sc)) ++seen;
        obs[84] = ((float)seen / 5.0f) * vf;
        // 85 / 92 / 93: Jack-O-Chica and Rockstar Chica are drawn on CAM 01 / 02, not in the office (112/113 carry RC)
        obs[85] = (vc1 || vc2) ? fminf(fmaxf(s.joc_prog / 500.0f, 0.0f), 1.0f) : 0.0f;
        obs[92] = 0.0f;
        obs[93] = 0.0f;
        // 108: Bonnet walks in from the right on layer 2 (#1309-#1311)
        const float bnx = BONNET_X0 - BONNET_STEP * (float)s.bn_t;
        if (!office_visible(bnx - 250.0f, bnx + 450.0f, TOY_K, sc)) obs[108] = 0.0f;
    }

    // Full-screen overlays hide every visual cue: El Chip's ad (#748-#757), Helpy's airhorn scare ("Active 24", 100
    // frames, #173/#178), Funtime Chica's flash (#810-#834) and the Phantom Freddy / Phantom BB scares while their
    // overlay is still >50% opaque (#327-#331, #731-#734). Audio + HUD slots stay.
    const bool ad_up = (s.elchip_t > 0);
    if (ad_up || s.pf_js_t > 0 || s.pbb_js_t > 0 || s.helpy_horn_t > 0 || s.ftc_blind_t > 0) {
        for (int i = 0; i < AD_BLIND_N; ++i) obs[AD_BLIND_IDX[i]] = 0.0f;
        for (int i = OBS_CAM_GATED_START; i < OBS_PAN_IDX; ++i) obs[i] = 0.0f;
    }

    // Minireenas (#1317-#1325, layer 6): the dolls cover 62% of the screen but the background is see-through. Big office
    // threats keep 27-43% of their sprite visible at every pan (Toy Bonnie/Chica, W.Bonnie, Golden Freddy, Scrap Baby,
    // Nightmare BB, Phantom Freddy, Rockstars, Freddles, Bonnet), so they stay readable; small cues drop below 20%
    // visible depending on the pan (look_dir 0 centre, 1 left, 2 right). Measured from the sprite masks and positions.
    // Pan bins as measured: centre = scroll 145..435, otherwise panned left/right.
    const bool pan_centre = (s.scroll >= 145.0f) && (s.scroll <= 435.0f);
    if (s.mr_act && !mon_up) {
        obs[59] = 0.0f;                                    // figurine: 0-19% visible
        if (pan_centre) { obs[68] = 0.0f; obs[89] = 0.0f; }  // JJ 16%, Helpy 17% at centre
        else obs[74] = 0.0f;                               // Springtrap's face 11-14% when panned
    }

    if (s.view_tag) {
        obs[92] = s.mask_blind ? 0.0f : 1.0f;
        obs[93] = (s.cam_static ? 0.0f : 0.5f) + (s.mask_pointer ? 0.0f : 0.5f);
    }
    for (int i = 0; i < OBS_DIM; ++i) priv[i] = obs[i];  // the critic sees past the mask and the static

    // Freddy's mask: only what shows through its eyeholes is seen, from the first frame it moves until it is fully off
    const bool behind_mask = s.mask_blind && (s.mask_target || s.mask_anim > 0);
    if (s.mask_blind && (!mon_down || (behind_mask && obs[107] < MASK_JAWS_MIN))) obs[107] = 0.0f;
    if (behind_mask) {
        for (int i = 0; i < MASK_HID_N; ++i) obs[MASK_HID[i]] = 0.0f;
        if (s.mask_blind == 2) { obs[59] = s.desk_fig; obs[60] = s.desk_foxy; }  // neither owner nor swap changes behind it (#1082)
        for (int i = 0; i < MASK_VIS_N; ++i)
            if (s.scroll < MASK_VIS_LO[i] || s.scroll > MASK_VIS_HI[i]) obs[MASK_VIS_SLOT[i]] = 0.0f;
        const int nf = s.freddles < 5 ? s.freddles : 5;
        int seen = 0;
        for (int i = 0; i < nf; ++i)
            if ((s.scroll >= MASK_FR[i][0] && s.scroll <= MASK_FR[i][1]) || (s.scroll >= MASK_FR[i][2] && s.scroll <= MASK_FR[i][3])) ++seen;
        obs[84] = fminf(obs[84], (float)seen / 5.0f);
    } else if (mon_down && obs[83] == 0.0f && obs[96] == 0.0f && obs[97] == 0.0f && obs[109] == 0.0f) {  // a clear look at the desk
        s.desk_fig = obs[59]; s.desk_foxy = obs[60];
    }

    // Camera static covers every camera, vent and duct view (constants.STATIC_HIDDEN_OBS)
    const bool in_static = s.cam_static && mon_up && s.static_a < STATIC_CLEAR;
    if (in_static) {
        obs[85] = 0.0f;
        for (int i = OBS_CAM_GATED_START; i < OBS_PAN_IDX; ++i) if (i != 116 && i != 121 && i != 125) obs[i] = 0.0f;
    }

    // Optional domain randomization on obs
    if (obs_noise_std > 0.0f || obs_dropout_prob > 0.0f) {
        for (int i = 0; i < OBS_DIM; ++i) {
            if (obs_noise_std > 0.0f) obs[i] += s.rng.rand_norm() * obs_noise_std;
            if (obs_dropout_prob > 0.0f && s.rng.rand_f() < obs_dropout_prob) obs[i] = 0.0f;
        }
    }

    // 5. Privileged critic state (304 = 147 obs + 157 hidden)
    int p = OBS_DIM;  // the first part was copied from obs above
    for (int i = 0; i < NUM_MAIN_CHARS; ++i) priv[p++] = (float)s.ai[i] / 77.0f;
    for (int i = 0; i < NUM_MAIN_CHARS; ++i) priv[p++] = (float)s.deleted[i];
    for (int i = 0; i < 5; ++i) priv[p++] = s.vent_pos[i] / VENT_LENS[s.vent_path[i]];
    for (int i = 0; i < 5; ++i) priv[p++] = (float)s.vent_wait[i] / 400.0f;
    for (int i = 0; i < 5; ++i) priv[p++] = DUCT_PROG[s.duct_node[i]];
    for (int i = 0; i < 5; ++i) priv[p++] = (float)DUCT_LANE[s.duct_node[i]];
    for (int i = 0; i < 5; ++i) priv[p++] = 1.0f - (float)s.ev[EV_DUCT_KILL + i] / 30.0f;  // raised-screen time used up at the open end
    for (int i = 0; i < 3; ++i) priv[p++] = (float)s.pl_act[i];
    for (int i = 0; i < 3; ++i) priv[p++] = s.pl_bought[i] ? -1.0f : (float)s.pl_grace[i] / 1200.0f;  // PRIV_PLUSH_IDX
    priv[p++] = s.power / 10100.0f;
    priv[p++] = s.vent / 500.0f;
    priv[p++] = s.freddy_prog / 500.0f;
    priv[p++] = (float)s.foxy_stage / 10.0f;
    priv[p++] = s.foxy_prog / 1000.0f;
    priv[p++] = (float)s.chica_stage / 2.0f;
    priv[p++] = (float)s.tf_open_t / 1000.0f;
    priv[p++] = (float)s.tf_gameover;
    priv[p++] = s.music_box / 100.0f;
    priv[p++] = (float)s.gf_t / 80.0f;
    priv[p++] = s.pf_val / 400.0f;
    priv[p++] = (float)s.freddles / 7.0f;
    priv[p++] = s.joc_prog / 500.0f;
    priv[p++] = s.nm_vis / 255.0f;
    priv[p++] = s.mm_irrit / 10000.0f;
    priv[p++] = s.lefty_irrit / 1800.0f;
    priv[p++] = (float)s.rf_t / 1620.0f;
    priv[p++] = (float)s.rb_t / 1000.0f;
    priv[p++] = (float)s.rc_t / 900.0f;
    priv[p++] = (float)s.wb_t / 250.0f;
    priv[p++] = (float)s.afton_t / 130.0f;
    priv[p++] = s.pt_banished ? -1.0f : (s.pt_act ? (0.1f + 0.9f * ((float)s.pt_prog / 1200.0f)) : 0.0f);
    priv[p++] = s.nc_beak / 710.0f;
    priv[p++] = (float)s.bn_t / 180.0f;
    priv[p++] = (float)s.xor_spawned;
    priv[p++] = (float)s.ftf_missed;
    priv[p++] = (float)s.fig_foxy;          // 305: whose figurine is on the desk (even when covered)
    priv[p++] = (float)s.fig_primed;        // 306: a flip-down would swap it (#1080-#1083)
    priv[p++] = (float)s.foxy_h / 3.0f;     // 307: Foxy's speed-up H (#1094/#1102)

    // 6. Strictly observable action mask (64)
    for (int i = 0; i < MASK_DIM; ++i) mask[i] = 1;
    bool no_doors = s.power_out || (s.jj_dis_t > 0);
    mask[1] = !no_doors;
    mask[3] = !no_doors;
    mask[5] = !(no_doors || (s.wchica_jammed && !behind_mask));  // the jam itself is hidden behind the mask
    mask[7] = !no_doors;
    mask[9] = !s.power_out;
    for (int i = 1; i < 6; ++i) mask[10 + i] = !s.power_out;
    mask[17] = mon_down && !s.power_out && (s.vent > 0.0f);
    mask[19] = !s.power_out && (s.bb_dis_t == 0);

    // Office actions (offset 20)
    const bool can_look = mon_down || (s.flip_light && s.mon_state == MON_FLIP_DOWN);  // #5-#10 only ask for "screen up?" = 0
    mask[20 + OFF_LOOK_L] = can_look;
    mask[20 + OFF_LOOK_R] = can_look;
    // #171 only asks for "screen up?" = 0: Helpy can be clicked as soon as the office is back in the picture
    const bool helpy_open = mon_down || (s.fall_acts && s.mon_state == MON_FLIP_DOWN && s.mon_timer < MON_FLIP_FRAMES);
    mask[20 + OFF_HELPY] = helpy_open && s.helpy_act && !s.power_out;
    mask[20 + OFF_WET] = mon_down;
    mask[20 + OFF_SHOCK] = mon_down && !s.power_out && (s.sb_stage >= 1);
    mask[20 + OFF_OMC] = s.omc_act && !s.power_out;  // #336-#338 need power
    mask[20 + OFF_ELCHIP] = (s.elchip_t > 0);
    mask[20 + OFF_LOL] = s.lb_act;
    mask[20 + OFF_BONNET] = mon_down && s.bn_act;
    mask[20 + OFF_PAY_RF] = mon_down && s.rf_act && (s.faz_coins >= 5);
    mask[20 + OFF_MUTE] = (s.phone_mute_t > 0);
    mask[20 + OFF_PARROT] = mon_down && s.rfoxy_parrot;
    // While the screen is covered (or Minireenas hide Helpy) the clicks stay legal but must not reveal hidden state.
    const bool vis_blind = (s.pf_js_t > 0) || (s.pbb_js_t > 0) || (s.helpy_horn_t > 0) || (s.ftc_blind_t > 0);
    if (vis_blind) {
        mask[20 + OFF_HELPY] = helpy_open && !s.power_out;
        mask[20 + OFF_SHOCK] = mon_down && !s.power_out;
        mask[20 + OFF_OMC] = !s.power_out;
        mask[20 + OFF_LOL] = 1;
        mask[20 + OFF_BONNET] = mon_down;
        mask[20 + OFF_PAY_RF] = mon_down && (s.faz_coins >= 5);
        mask[20 + OFF_PARROT] = mon_down;
    } else if (s.mr_act && mon_down && pan_centre) {
        mask[20 + OFF_HELPY] = !s.power_out;
    }
    if (behind_mask && !vis_blind) {  // what the mask hides can't be aimed at. (Always legal instead: the policy took the blind
        if (s.scroll < 100.0f) mask[20 + OFF_HELPY] = 0;  // Bonnet click on 59 % of the frames and never raised the screen)
        mask[20 + OFF_SHOCK] = 0;
    }
    for (int a = 0; a < NUM_OFFICE_ACTIONS; ++a)  // targets outside the view cannot be clicked
        if (!office_visible(OFFC_X0[a], OFFC_X1[a], OFFC_K[a], s.scroll)) mask[20 + a] = 0;
    {
        const int ws = s.wet_floor_side ? 1 : 0;  // the click goes on the current sign
        if (!office_visible(WET_X0[ws], WET_X1[ws], 1.0f, s.scroll)) mask[20 + OFF_WET] = 0;
        // the player doesn't send the pointer onto Nightmarionne while he sees him there
        if (s.mask_pointer == 2 && !vis_blind && s.nm_vis < 240.0f && s.nm_zone == (ws ? 3 : 1)) mask[20 + OFF_WET] = 0;
        const float bnx = BONNET_X0 - BONNET_STEP * (float)s.bn_t;
        if (s.bn_act && !vis_blind && !office_visible(bnx - 28.0f, bnx + 136.0f, TOY_K, s.scroll)) mask[20 + OFF_BONNET] = 0;
    }
    // Rockstar Foxy's parrot is pure risk here: a success only opens his help menu, which neither the sim nor the
    // bridge can click, so the parrot is never worth clicking (#931-#960). Masked out for the policy.
    mask[20 + OFF_PARROT] = 0;
    if (ad_up) {
        for (int a = 0; a < NUM_OFFICE_ACTIONS; ++a)
            if (a != OFF_NOOP && a != OFF_LOOK_L && a != OFF_LOOK_R && a != OFF_ELCHIP) mask[20 + a] = 0;
    }

    // Monitor actions (offset 33)
    bool can_open = mon_down && !s.power_out && (s.omc_lock_t == 0) && (s.mask_anim == 0) && (s.vent > 0.0f);
    bool can_close = mon_up && (s.vent_force_t == 0) && (s.vent > 0.0f) && !s.power_out;
    // Presses during a flip are ignored (#93/#97). Behind an early click the player's S waits for the click, then goes out
    const bool s_waits = s.mon_state == MON_FLIP_UP && !s.power_out && !s.lower_next;
    const bool click_waits = early_click_waits(s);
    mask[33 + MACT_TOGGLE] = can_open || can_close || (s_waits && (click_waits || (s.fall_acts && s.mon_timer <= MON_FLIP_FRAMES - ALONE_FRAMES)) && s.early_clicks >= 2)
                             || (s.fall_acts && s.mon_state == MON_FLIP_DOWN && s.mon_timer <= AHEAD_FRAMES && !s.power_out && !s.lower_next && s.omc_lock_t <= s.mon_timer);
    mask[33 + MACT_ZERO_FLIP] = s_waits && !click_waits && s.early_clicks >= 3;  // its own action: it starts out rare, see SimConfig
    for (int i = MACT_RESET_VENT; i < NUM_MON_ACTIONS; ++i) mask[33 + i] = mon_up;
    // Powered monitor buttons (#366 reset, #374-#376 tabs, #660/#661 map, #494-#495/#582-#584 snares,
    // #377-#378/#455-#456/#465 ducts, #975-#978 coins/shop, #1139 Death Coin) do nothing during a power outage
    const bool pwr_up = mon_up && !s.power_out;
    mask[33 + MACT_RESET_VENT] = pwr_up;
    // Each button needs its system's UI on screen: map buttons on cameras, snares on vents, duct buttons on ducts.
    // The three system tabs are always shown (clicking the current one is a real click: it hides Phantom Mangle).
    const bool pwr_cams = on_cams && !s.power_out;
    for (int i = MACT_CAM_1; i <= MACT_CAM_8; ++i) mask[33 + i] = pwr_cams;
    mask[33 + MACT_SYS_VENTS] = pwr_up;
    mask[33 + MACT_SYS_DUCTS] = pwr_up;
    mask[33 + MACT_SYS_CAMS] = pwr_up;
    for (int i = MACT_SNARE_0; i <= MACT_SNARE_2; ++i) mask[33 + i] = pwr_up && (s.sys_view == SYS_VENTS);
    for (int i = MACT_LURE_L; i <= MACT_DCLOSE_R; ++i) mask[33 + i] = pwr_up && (s.sys_view == SYS_DUCTS);
    mask[33 + MACT_WIND] = pwr_cams && (s.cam_id == CAM_4);  // #348-#349 need power
    mask[33 + MACT_CHGMUS] = pwr_cams && (s.cam_id == CAM_4);
    for (int i = MACT_TF_0; i <= MACT_TF_2; ++i) mask[33 + i] = pwr_cams && (s.cam_id == CAM_8);  // #867-#869
    // Early clicks: while the screen rises, Reset Ventilation can be aimed at; the glide starts at once and the click
    // lands on the first fully-up frame. (Map buttons / tabs were also offered at first: their rising-state logits are
    // untrained and the frozen policy fell to 0 %; re-open them only with a near-zero starting probability.) Policies for the unlocked
    // game (flip_light) learn from a teacher who also uses CAM 02, 05, 06 and 07 that way.
    if (s.early_clicks && s.mon_state == MON_FLIP_UP && !s.power_out) {
        mask[33 + MACT_RESET_VENT] = 1;
        if (s.flip_light && s.early_clicks >= 3 && s.sys_view == SYS_CAMS)
            mask[33 + MACT_CAM_2] = mask[33 + MACT_CAM_5] = mask[33 + MACT_CAM_5 + 1] = mask[33 + MACT_CAM_7] = 1;
    }
    // Coins, the guitar and the shop are things you click by sight: hidden under a full-screen overlay (the overlay
    // itself is visible), so they are unavailable then and their masks can't reveal what is behind it
    const bool cam_blind = ad_up || vis_blind;
    const bool see_cams = pwr_cams && !cam_blind;
    mask[33 + MACT_COINS] = see_cams && (s.cam_coins > 0);
    mask[33 + MACT_BUY_DC] = see_cams && (s.cam_id == CAM_7) && !s.has_dc && !s.dc_used && (s.faz_coins >= 10);
    bool dc_cam = on_cams && (s.cam_id == CAM_3 || s.cam_id == CAM_4 || s.cam_id == CAM_5 || s.cam_id == CAM_6 || s.cam_id == CAM_8);
    mask[33 + MACT_USE_DC] = s.has_dc && (dc_cam || (mon_down && !ad_up && (s.rb_act || vis_blind)));
    if (s.mon_state == MON_FLIP_UP && !s.power_out && s.early_clicks) {
        if (coin_aim(s, MACT_BUY_DC)) mask[33 + MACT_BUY_DC] = 1;
        if (coin_aim(s, MACT_USE_DC)) mask[33 + MACT_USE_DC] = 1;
    }
    mask[33 + MACT_GUITAR] = see_cams && !in_static && s.rb_act && (s.cam_id == s.rb_cam);
    // Shop (#967-#969, #976-#978): one button per plushie in the roster that is not bought yet, priced on its card
    {
        const int pcids[3] = {C_NBONNIE, C_NMANGLE, C_BABY};
        for (int i = 0; i < 3; ++i) {
            const int pai = eff_ai(s, pcids[i]);
            mask[33 + BUY_PL_ACT[i]] = see_cams && (s.cam_id == CAM_7) && pai > 0 && !s.pl_bought[i] &&
                                       s.faz_coins >= (pai / 10) * 5 + 10;
        }
    }

    // Smooth-mouse travel masking: while the pointer glides or holds a pending click, other targets wait
    if (s.mouse_cd > 0 || s.mouse_pend >= 0) {
        const int off_clicks[7] = {OFF_HELPY, OFF_WET, OFF_SHOCK, OFF_BONNET, OFF_PAY_RF, OFF_MUTE, OFF_PARROT};
        for (int i = 0; i < 7; ++i) {
            int a = off_clicks[i];
            if (s.last_mouse_target != 100 + a) mask[20 + a] = 0;
        }
        for (int m = MACT_RESET_VENT; m < NUM_MON_ACTIONS; ++m) {
            // every coin pickup is a fresh move to another spot, hit or miss, so it always waits for the glide
            if (m == MACT_COINS || s.last_mouse_target != 200 + m) mask[33 + m] = 0;
        }
    }
}

__device__ float tick_one_frame(
    EnvState& s, const int64_t* a, bool first_sub, int unlocked,
    int pt_spawn_delay, int pt_watch_req, int pt_auto_cam6, int mouse_travel_frames
) {
    if (s.done) return 0.0f;
    float shaping = 0.0f;
    const int st_fr = (int)(s.freddy_prog / 100.0f), st_rb = s.rb_act, st_pl = s.pl_cur;  // for the camera static
    s.static_a = min(s.static_a + 10, 255);

    const bool a_ld = (a[0] == 1), a_rd = (a[1] == 1), a_fv = (a[2] == 1), a_sv = (a[3] == 1);
    const bool a_fan = (a[4] == 1);
    const int a_tool = (int)a[5];
    const bool a_mask = (a[6] == 1), a_flash = (a[7] == 1);
    int a_off = (int)a[8], a_mon = (int)a[9];

    // Doors & vents are key toggles with animation locks (#31-#67): pressing to close counts as closed at once and
    // must finish its close animation before an open press is accepted (and vice versa). Power out (#1129-#1133)
    // and W.Chica's jam (#47) force them open; JJ in the room blocks closing only (#31/#37/#43/#50).
    {
        const int close_f[4] = {22, 22, 14, 12}, open_f[4] = {24, 24, 14, 12};
        const bool want[4] = {a_ld, a_rd, a_fv, a_sv};
        for (int d = 0; d < 4; ++d) {
            if (s.door_t[d] > 0 && --s.door_t[d] == 0) s.door_st[d] = (s.door_st[d] == 1) ? 2 : 0;
            bool force_open = s.power_out || (d == 2 && s.wchica_jammed);
            if (force_open) {
                if (s.door_st[d] == 2 || (s.door_st[d] == 1 && s.power_out)) { s.door_st[d] = 3; s.door_t[d] = open_f[d]; }
            } else if (want[d] && s.door_st[d] == 0 && s.jj_dis_t == 0) {
                s.door_st[d] = 1; s.door_t[d] = close_f[d];
            } else if (!want[d] && s.door_st[d] == 2) {
                s.door_st[d] = 3; s.door_t[d] = open_f[d];
            }
        }
        s.left_door = (s.door_st[0] == 1 || s.door_st[0] == 2);
        s.right_door = (s.door_st[1] == 1 || s.door_st[1] == 2);
        s.front_vent = (s.door_st[2] == 1 || s.door_st[2] == 2);
        s.side_vent = (s.door_st[3] == 1 || s.door_st[3] == 2);
    }

    bool tools_ok = !s.power_out;
    s.fan = tools_ok && a_fan;
    const int prev_tool = s.tool;
    if (s.tool_cd > 0) s.tool_cd--;
    if (!tools_ok) s.tool = TOOL_NONE;
    else if (a_tool != s.tool && s.tool_cd == 0) { s.tool = a_tool; s.tool_cd = TOOL_KEY_COOLDOWN; }
    const bool heat_newly = (s.tool == TOOL_HEATER) && (prev_tool != TOOL_HEATER);
    s.flashlight = tools_ok && (s.bb_dis_t == 0) && a_flash;

    bool in_off_pre = (s.mon_state == MON_DOWN);
    s.look_dir = (a_off == OFF_LOOK_L) ? 1 : ((a_off == OFF_LOOK_R) ? 2 : 0);
    bool click_desk = in_off_pre && (a_off == OFF_HELPY || a_off == OFF_WET || a_off == OFF_SHOCK || a_off == OFF_BONNET || a_off == OFF_MUTE || a_off == OFF_PARROT);
    // At rest and at the edges the bridge parks the pointer where none of Nightmarionne's faces reach (coords.PARKING)
    // The wet floor sign lies on his place 1 (left) and 3 (right): 511 recorded drains out of 511 frames
    s.cursor_zone = 5;
    if (click_desk) { const int z = s.rng.rand_int(4) + 1; s.cursor_zone = a_off != OFF_WET ? z : (s.wet_floor_side ? 3 : 1); }
    // ... but the mask bar lies on three of his places at some pans, and a pointer on its way between the bar, an edge and its
    // rest crosses him on three frames in ten (sessions 10-17): flipping the mask back and forth while he stands there kills
    if (s.mask_pointer && s.nm_zone <= 4) {
        const bool flipping = s.last_mouse_target == 300;
        if (flipping && s.mouse_cd >= 2 && s.mouse_cd <= 5) { if (nm_over_bar(s)) s.cursor_zone = s.nm_zone; }
        else if (((flipping && s.mouse_cd >= 6) || (s.look_pos != 0 && s.look_pos > -mouse_travel_frames - 1 && s.look_pos < mouse_travel_frames + 1)) &&
                 s.rng.rand_int(10) < 3) s.cursor_zone = s.nm_zone;
    }
    // mask_pointer 2: the pointer rests just above the mask bar. When Nightmarionne shows up under it, it stays away until a
    // second after he has faded (he may take another place then), and the mask costs the whole way meanwhile
    bool ptr_near = false;
    if (s.mask_pointer == 2) {
        // (it takes the player's eyes some frames to find him: so long the pointer lies on him)
        const float shows = s.fall_acts ? (float)(NM_SEEN_FRAMES * (eff_ai(s, C_NIGHTMARIONNE) / 5 + 1)) : 0.0f;
        if (s.nm_vis < 255.0f && (s.nm_away_t > 0 || s.nm_vis <= 255.0f - shows)) s.nm_away_t = NM_AWAY_FRAMES;
        else if (s.nm_away_t > 0) s.nm_away_t--;
        ptr_near = s.nm_away_t == 0 && s.look_pos >= -1 && s.look_pos <= 1 && !(s.last_mouse_target >= 100 && s.last_mouse_target < 200);
        if (s.fall_acts && ((s.frame < OPENING_LOOPS && eff_ai(s, C_NIGHTMARIONNE) > NM_RIGHT_ABOVE) || s.scroll >= SAFE_PAN)) ptr_near = false;
        if (ptr_near && !click_desk && s.mon_state != MON_UP && nm_over_rest(s)) s.cursor_zone = s.nm_zone;
    }
    // One pointer: the view turns only once the pointer has reached the edge, and it can't while it is busy elsewhere
    const bool ptr_free = s.mouse_cd == 0 && s.mouse_pend < 0 && s.mask_go == 0;
    // (in the opening it rests at the right edge: that is a look to the right, on the rising screen too)
    const bool rests_right = s.fall_acts && eff_ai(s, C_NIGHTMARIONNE) > NM_RIGHT_ABOVE && s.mask_pointer == 2 && s.frame < OPENING_LOOPS && s.look_dir != 1 && s.mon_state != MON_UP;
    if (rests_right) s.look_dir = 2;
    const int look = (s.look_dir == 2) ? 1 : ((s.look_dir == 1) ? -1 : 0), edge = mouse_travel_frames + 1;
    if (!ptr_free) s.look_pos = 0;
    else if (look != 0) s.look_pos = max(-edge, min(edge, s.look_pos + look));
    else if (s.look_pos != 0) s.look_pos -= (s.look_pos > 0) ? 1 : -1;  // back to the rest position
    const bool at_edge = !(s.mask_pointer && mouse_travel_frames > 0) || s.look_pos * look >= edge;
    if (s.pan_lock_t > 0) s.pan_lock_t--;
    else if (at_edge && (s.mon_state == MON_DOWN || s.mon_state == MON_FLIP_DOWN || rests_right)) {  // "screen up?" = 0 (#5-#10)
        if (s.look_dir == 1) s.scroll = fmaxf(s.scroll - PAN_SPEED, 0.0f);
        else if (s.look_dir == 2) s.scroll = fminf(s.scroll + PAN_SPEED, SCROLL_MAX);
    }
    // On its way to a click the pointer turns the view too, whatever it was sent for, until the screen is up (#5-#10: 10 a frame outside
    // 831..1085, 25 outside 454..1485, 40 outside 234..1695). Aiming at Reset Ventilation during the flip-up ends far right (live, 2026-12-26)
    if (s.flip_light && s.pan_lock_t == 0 && s.mon_state != MON_UP && (s.mouse_cd > 0 || s.mouse_pend >= 0)) {
        const int to = s.last_mouse_target;
        const float hx = 1026.0f - s.scroll;
        float v = 0.0f;
        if (to == 200 + MACT_RESET_VENT) v = 40.0f;
        else if (to >= 200 + MACT_CAM_1 && to <= 200 + MACT_CAM_8) v = 10.0f;
        else if (to == 100 + OFF_HELPY) v = hx < 234.0f ? -40.0f : (hx < 454.0f ? -25.0f : (hx < 831.0f ? -10.0f : 0.0f));
        s.scroll = fminf(fmaxf(s.scroll + v, 0.0f), SCROLL_MAX);
        // ... and there, or on the way, it can lie on Nightmarionne (constants.NM_COVERS, NM_CROSSES)
        if (s.nm_zone <= 4) {
            if (s.mouse_cd > 0 ? (s.nm_zone >= 2 && s.rng.rand_int(10) < NM_CROSSES) : nm_covers(to, s.nm_zone, s.scroll)) s.cursor_zone = s.nm_zone;
        }
    }
    if (s.stir > 0.0f && s.rng.rand_f() < s.stir) {
        if (s.rng.rand_int(3) == 0) s.nm_vis = fminf(s.nm_vis, 120.0f + 130.0f * s.rng.rand_f());
        else s.scroll = fminf(fmaxf(s.scroll + 400.0f * (s.rng.rand_f() - 0.5f), 0.0f), SCROLL_MAX);
    }
    // A click on something outside the view does nothing (the target is not on screen)
    if (a_off >= 0 && a_off < NUM_OFFICE_ACTIONS && !office_visible(OFFC_X0[a_off], OFFC_X1[a_off], OFFC_K[a_off], s.scroll))
        a_off = OFF_NOOP;
    if (a_off == OFF_WET && !office_visible(WET_X0[s.wet_floor_side ? 1 : 0], WET_X1[s.wet_floor_side ? 1 : 0], 1.0f, s.scroll))
        a_off = OFF_NOOP;
    if (a_off == OFF_BONNET && s.bn_act) {
        const float bnx = BONNET_X0 - BONNET_STEP * (float)s.bn_t;
        if (!office_visible(bnx - 28.0f, bnx + 136.0f, TOY_K, s.scroll)) a_off = OFF_NOOP;
    }

    // Monitor ("Active 15"): 13-frame flip animations; no manual flips while the mask is on or animating, or while
    // ventilation is at 0 (#92-#97).
    bool just_up = false, just_down = false, flip_down_start = false, flip_up_start = false;
    const bool vent_ok = (s.vent > 0.0f);
    bool can_open = !s.power_out && (s.omc_lock_t == 0) && !((s.mask_pointer && mouse_travel_frames > 0) ? s.mask_target != 0 : a_mask) && (s.mask_anim == 0) && vent_ok;
    // Presses mid-flip are ignored (#93/#97 need "Active 15".A = 0 or 2): no queued close and no zero-flip macro; the
    // shortest raise is a press when fully down and another on the first fully-up frame.
    if (s.mon_state == MON_UP && (s.put_down || s.omc_lock_t > 0) && !s.power_out) {
        start_flip_down(s); flip_down_start = true;  // "put down" (#101), OMC lockout (#102)
    } else if (first_sub) {
        const bool ahead = s.lower_next == 3;  // S was given while the screen went down: the game reads it in the second loop of the lowered screen
        if (ahead && s.mon_state == MON_DOWN) s.lower_next = 0;
        if ((a_mon == MACT_TOGGLE || ahead) && s.mon_state == MON_DOWN && can_open) {
            s.mon_state = MON_FLIP_UP; s.mon_timer = MON_FLIP_FRAMES; s.lower_next = 0; flip_up_start = true;
        } else if (a_mon == MACT_TOGGLE && s.mon_state == MON_FLIP_UP && s.early_clicks >= 2 &&
                   (early_click_waits(s) || (s.fall_acts && !s.lower_next && s.mon_timer <= MON_FLIP_FRAMES - ALONE_FRAMES))) {
            s.lower_next = 1;  // S goes out later, see SimConfig.early_clicks
        } else if (a_mon == MACT_TOGGLE && s.mon_state == MON_FLIP_DOWN && s.fall_acts && s.mon_timer <= AHEAD_FRAMES) {
            s.lower_next = 3;
        } else if (a_mon == MACT_ZERO_FLIP && s.mon_state == MON_FLIP_UP && s.early_clicks >= 3) {
            s.lower_next = s.mon_timer >= 2 ? 2 : 1;
        } else if ((a_mon == MACT_TOGGLE || (s.lower_next && s.mouse_pend < 0)) && s.mon_state == MON_UP && s.vent_force_t == 0 && vent_ok && !s.power_out) {
            start_flip_down(s); flip_down_start = true;
        }
    }
    s.put_down = 0;
    if (first_sub && s.cam_next >= 0) { s.cam_id = s.cam_next; s.cam_next = -1; }

    if (s.mon_state == MON_FLIP_UP && !flip_up_start) {
        s.mon_timer--;
        if (s.mon_timer <= 0 && ((s.lower_next == 2 && !early_click_waits(s) && s.vent_force_t == 0 && vent_ok && !s.power_out)
                                 || (s.omc_lock_t > 0 && !s.power_out))) {  // or the lock closes it in the same loop (#104 comes first)
            // #97 reads S in the very loop in which the animation ended, before #108 could set "screen up?" (live, 2026-12-24)
            s.mon_state = MON_FLIP_DOWN; s.mon_timer = MON_FLIP_FRAMES; s.lower_next = 0; s.fd_hook = 2;
        } else if (s.mon_timer <= 0) {
            s.mon_state = MON_UP;
            just_up = true;
            if (pt_auto_cam6 && s.pt_act && !s.pt_banished) {
                s.sys_view = SYS_CAMS;
                s.cam_id = CAM_6;
            }
        }
    } else if (s.mon_state == MON_FLIP_DOWN && !flip_down_start) {
        s.mon_timer--;
        if (s.mon_timer <= 0) {
            s.mon_state = MON_DOWN;
            just_down = true;
        }
    }

    bool mon_up = (s.mon_state == MON_UP);
    bool mon_down = (s.mon_state == MON_DOWN);

    // Smooth mouse (the bridge glides, then clicks): choosing a new UI target starts a glide of mouse_travel_frames;
    // the click lands when the glide ends, and other targets wait until then. A click on the target the pointer
    // already rests on is immediate. Keyboard actions are never delayed.
    int fire_tgt = -1;
    const bool mask_ok = mon_down && !s.power_out && vent_ok;
    const bool mask_ptr = s.mask_pointer && mouse_travel_frames > 0;
    bool mask_flip = false;
    if (mouse_travel_frames > 0) {
        if (s.mouse_cd > 0) s.mouse_cd--;
        if (s.mouse_cd == 0 && s.mouse_pend >= 0) {
            if (s.mouse_pend >= 200 && !mon_up) {
                // early click: wait for the first fully-up frame while the screen still rises on the same view
                if (!(s.mon_state == MON_FLIP_UP && s.sys_view == s.mouse_pend_view)) s.mouse_pend = -1;
            } else if (s.mouse_pend >= 200 && s.sys_view != s.mouse_pend_view) {
                s.mouse_pend = -1;  // the view changed under the pointer
            } else {
                fire_tgt = s.mouse_pend; s.mouse_pend = -1;
            }
        }
        // The mask bar is hovered, not a key (#606 / #609): the pointer glides there, the mask flips when it arrives, and
        // it must finish its animation before the next flip. Other clicks wait for the pointer.
        if (mask_ptr) {
            if (!mask_ok) s.mask_go = 0;
            else if (s.mask_go > 0) mask_flip = (--s.mask_go == 0);
            else if (first_sub && a_mask != (s.mask_target != 0) && s.mask_anim == (s.mask_target ? MASK_ANIM_FRAMES : 0) &&
                     s.mouse_cd == 0 && s.mouse_pend < 0 && fire_tgt < 0) {
                // there, two frames on the bar and back off it: the bar works once per visit (#608)
                const int way = ptr_near ? 1 : mouse_travel_frames;
                s.mask_go = way; s.mouse_cd = 2 * way + 1; s.last_mouse_target = 300;
            }
        }
        // Reset Ventilation (or the routine's camera) aimed at while the screen rises (see the mask)
        const bool aim_cam = (a_mon == MACT_CAM_2 || (a_mon >= MACT_CAM_5 && a_mon <= MACT_CAM_7)) && s.sys_view == SYS_CAMS && s.early_clicks >= 3;
        const bool flip_early = s.early_clicks && (s.mon_state == MON_FLIP_UP) && !s.power_out && (a_mon == MACT_RESET_VENT || aim_cam || coin_aim(s, a_mon));
        bool mon_is_click = (mon_up && a_mon >= MACT_RESET_VENT) || flip_early || (mon_down && a_mon == MACT_USE_DC);
        bool off_is_click = (a_off == OFF_HELPY && s.fall_acts && s.mon_state == MON_FLIP_DOWN) || mon_down && (
            a_off == OFF_HELPY || a_off == OFF_WET || a_off == OFF_SHOCK ||
            a_off == OFF_BONNET || a_off == OFF_PAY_RF || a_off == OFF_MUTE || a_off == OFF_PARROT
        );
        int tgt = mon_is_click ? (200 + a_mon) : (off_is_click ? (100 + a_off) : -1);
        // at the desk an idle pointer goes back to its parking spot (or to an edge), so the next click is a new glide
        if (mask_ptr && mon_down && tgt < 0 && s.mouse_cd == 0 && s.mouse_pend < 0) s.last_mouse_target = -1;
        // each coin sits at its own spot: every pickup attempt is a new move (fixed glide, independent of a hit)
        const bool coin_try = mon_is_click && a_mon == MACT_COINS;
        if (tgt >= 0) {
            const bool fresh = (tgt != s.last_mouse_target) || coin_try;
            if ((fresh || flip_early) && s.mouse_cd == 0 && s.mouse_pend < 0 && fire_tgt < 0 && first_sub) {
                if (fresh) { s.last_mouse_target = tgt; s.mouse_cd = mouse_travel_frames; }
                s.mouse_pend = tgt; s.mouse_pend_view = s.sys_view;  // an early click waits even with the pointer there
            }
            if (fresh || flip_early || s.mouse_cd > 0 || s.mouse_pend >= 0 || fire_tgt >= 0) {  // pointer busy / pending
                if (mon_is_click) a_mon = MACT_NOOP;
                if (off_is_click) a_off = OFF_NOOP;
            }
        }
        if (fire_tgt >= 200) {
            if (a_mon != MACT_TOGGLE || (s.fall_acts && just_up)) a_mon = fire_tgt - 200;  // (that S is already on its way: both go out together)
            if (!first_sub) a_off = OFF_NOOP;
        } else if (fire_tgt >= 100) {
            a_off = fire_tgt - 100;
            if (!first_sub) a_mon = MACT_NOOP;
        }
    }

    // Freddy Mask: 9-frame put-on and take-off animations; unusable (and dropped) at 0 ventilation or power out
    // (#606-#610, #1116, #1123). Only "fully on" counts against Toy Bonnie/Chica, W.Bonnie and Golden Freddy.
    if (!mask_ptr) s.mask_target = (mask_ok && a_mask) ? 1 : 0;
    else if (!mask_ok) s.mask_target = 0;
    else if (mask_flip) s.mask_target = s.mask_target ? 0 : 1;
    if (s.mask_target) {
        if (s.mask_anim < MASK_ANIM_FRAMES) s.mask_anim++;
    } else if (s.mask_anim > 0) {
        s.mask_anim--;
    }
    bool mask_on = s.mask_target && (s.mask_anim >= MASK_ANIM_FRAMES);

    // Monitor & Office impulse actions
    // tab_clk: a system-tab click, even on the current tab (#374-#376 hide Phantom Mangle);
    // map_clk: a camera-map click, even on the current camera (#661 hides Phantom BB)
    bool tab_clk = false, map_clk = false, guitar_clk = false;
    const bool blind_now = (s.elchip_t > 0) || (s.pf_js_t > 0) || (s.pbb_js_t > 0) || (s.helpy_horn_t > 0) || (s.ftc_blind_t > 0);
    // #1143: with no plushie and no Rockstar Freddy in the night, the coins are destroyed once a Death Coin is owned
    const bool coins_gone = eff_ai(s, C_NBONNIE) == 0 && eff_ai(s, C_NMANGLE) == 0 && eff_ai(s, C_BABY) == 0 &&
                            eff_ai(s, C_RFREDDY) == 0 && (s.has_dc || s.dc_used);
    if (coins_gone) s.cam_coins = 0;
    if (first_sub || fire_tgt >= 0) {  // a glide can land its click on any sub-frame
        if (s.landed < 0 && mon_up && !s.power_out && a_mon >= MACT_RESET_VENT) s.landed = 200 + a_mon;
        if (mon_up && !s.power_out) {  // every monitor button below checks "power down" = 0
            if (a_mon == MACT_RESET_VENT) {
                s.vent = 500.0f; s.vent_force_t = 0; s.vent_retry_t = 0;
            } else if (a_mon >= MACT_CAM_1 && a_mon <= MACT_CAM_8 && s.sys_view == SYS_CAMS) {  // map buttons (#661)
                int nc = a_mon - MACT_CAM_1;
                if (s.cam_id != nc && !coins_gone) {
                    // #660: a click on a different camera re-rolls all 11 coin spots, Random(20); a coin shows at 1 (#973)
                    int cnt = 0;
                    for (int c = 0; c < COIN_SPOTS; ++c) if (s.rng.rand_int(COIN_ROLL) == 1) cnt++;
                    s.cam_coins = cnt;
                }
                map_clk = true;
                // The first loop of the raised screen still shows the old camera (648 recorded raises, the map button is only there from then on): whoever kills for the wrong one
                // does it before the click counts. The plushies did so on 3 of 5 nights, with CAM 02 selected one loop later (#1005-#1010, sessions 97, 103 and 104)
                if (s.lower_next || just_up) s.cam_next = nc; else s.cam_id = nc;
            } else if (a_mon == MACT_SYS_CAMS) {
                s.sys_view = SYS_CAMS; tab_clk = true;
            } else if (a_mon == MACT_SYS_VENTS) {
                s.sys_view = SYS_VENTS; tab_clk = true;
            } else if (a_mon == MACT_SYS_DUCTS) {
                s.sys_view = SYS_DUCTS; tab_clk = true;
            } else if (a_mon >= MACT_SNARE_0 && a_mon <= MACT_SNARE_2 && s.sys_view == SYS_VENTS) {  // #494-#495, #582-#584
                s.vent_snare = a_mon - MACT_SNARE_0;
            } else if ((a_mon == MACT_LURE_L || a_mon == MACT_LURE_R) && s.sys_view == SYS_DUCTS) {  // #465
                shaping -= lure_potential(s);
                s.duct_lure_side = (a_mon == MACT_LURE_R) ? 1 : 0;
                s.duct_lure_placed = 1;
                shaping += lure_potential(s);
            } else if ((a_mon == MACT_DCLOSE_L || a_mon == MACT_DCLOSE_R) && s.sys_view == SYS_DUCTS) {  // #377-#378, #455-#456
                shaping -= lure_potential(s);
                s.duct_closed_side = (a_mon == MACT_DCLOSE_R) ? 1 : 0;
                shaping += lure_potential(s);
            } else if (a_mon == MACT_CHGMUS && s.sys_view == SYS_CAMS && s.cam_id == CAM_4) {
                // #773/#775: kitchen (0) -> straight to the door (2); wandering (1) -> back to the kitchen (0)
                if (s.chica_stage == 0 && eff_ai(s, C_CHICA) > 0) { s.chica_stage = 2; shaping -= 0.5f; }
                else if (s.chica_stage == 1) { s.chica_stage = 0; shaping += 0.5f; }
            } else if (a_mon >= MACT_TF_0 && a_mon <= MACT_TF_2 && s.sys_view == SYS_CAMS && s.cam_id == CAM_8) {
                s.tf_closed_door = a_mon - MACT_TF_0;
            } else if (a_mon == MACT_COINS && s.sys_view == SYS_CAMS && s.cam_coins > 0 && !blind_now) {
                s.faz_coins++; s.cam_coins--;
                // Training aid: coins matter while a plushie is still unbought (pre-buying frees the cameras)
                if ((eff_ai(s, C_NBONNIE) > 0 && !s.pl_bought[0]) || (eff_ai(s, C_NMANGLE) > 0 && !s.pl_bought[1]) ||
                    (eff_ai(s, C_BABY) > 0 && !s.pl_bought[2])) shaping += 0.3f;
            } else if (a_mon == MACT_BUY_DC && s.sys_view == SYS_CAMS && s.cam_id == CAM_7 && !s.has_dc && !s.dc_used && s.faz_coins >= 10 && (!blind_now || s.fall_acts)) {
                s.faz_coins -= 10; s.has_dc = 1; shaping += 8.0f;
            } else if (a_mon == MACT_GUITAR && s.sys_view == SYS_CAMS && s.rb_act && s.cam_id == s.rb_cam && !blind_now) {
                s.rb_act = 0; s.rb_t = 0; guitar_clk = true;
            } else if (a_mon >= MACT_BUY_PL_NBONNIE && a_mon <= MACT_BUY_PL_NMANGLE && s.sys_view == SYS_CAMS && s.cam_id == CAM_7 && !blind_now) {
                // #976-#978: each plushie has its own shop button; a click without enough coins does nothing
                const int pcids[3] = {C_NBONNIE, C_NMANGLE, C_BABY};
                int pick = -1;
                for (int i = 0; i < 3; ++i) {
                    if (BUY_PL_ACT[i] != a_mon) continue;
                    if (eff_ai(s, pcids[i]) > 0 && !s.pl_bought[i] && s.faz_coins >= (eff_ai(s, pcids[i]) / 10) * 5 + 10) pick = i;
                }
                if (pick >= 0) {
                    s.faz_coins -= (eff_ai(s, pcids[pick]) / 10) * 5 + 10;
                    shaping += s.pl_act[pick] ? 3.8f : 3.0f;  // a bought plushie can never stall the cameras again
                    s.pl_bought[pick] = 1; s.pl_act[pick] = 0;
                }
            }
        }
        // #1139 -> #1143: a purchase in this pass destroys the coins at once when nothing else needs them
        if (eff_ai(s, C_NBONNIE) == 0 && eff_ai(s, C_NMANGLE) == 0 && eff_ai(s, C_BABY) == 0 && eff_ai(s, C_RFREDDY) == 0 &&
            (s.has_dc || s.dc_used)) s.cam_coins = 0;
        // Use Death Coin (valid on cam 3/4/5/6/8 or office Rockstar Bonnie)
        if (a_mon == MACT_USE_DC && s.has_dc) {
            bool hit = false;
            if (mon_up && s.sys_view == SYS_CAMS) {
                if (s.cam_id == CAM_6 && eff_ai(s, C_FTFOXY) > 0) { s.deleted[C_FTFOXY] = 1; s.ftf_missed = 0; hit = true; shaping += 25.0f; }
                else if (s.cam_id == CAM_8 && eff_ai(s, C_TOY_FREDDY) > 0) { s.deleted[C_TOY_FREDDY] = 1; s.tf_gameover = 0; hit = true; shaping += 0.5f; }
                else if (s.cam_id == CAM_4 && eff_ai(s, C_MARIONETTE) > 0) { s.deleted[C_MARIONETTE] = 1; s.puppet_out = 0; hit = true; shaping += 0.5f; }
                else if (s.cam_id == CAM_3 && eff_ai(s, C_LEFTY) > 0) { s.deleted[C_LEFTY] = 1; s.lefty_irrit = 0.0f; hit = true; shaping += 0.5f; }
                else if (s.cam_id == CAM_5 && (eff_ai(s, C_BONNIE) > 0 || eff_ai(s, C_FOXY) > 0)) {
                    // #1155/#1156; same shaping as the Funtime Foxy hit so the policy can pick either Death Coin target
                    const bool fox_on = eff_ai(s, C_FOXY) > 0;  // read before deleting (env.py order)
                    s.deleted[C_BONNIE] = 1; s.deleted[C_FOXY] = 1; hit = true; shaping += fox_on ? 25.0f : 0.5f;
                }
            } else if (mon_down && s.rb_act) {
                s.deleted[C_RBONNIE] = 1; s.rb_act = 0; hit = true; shaping += 0.5f;
            }
            if (hit) { s.has_dc = 0; s.dc_used = 1; }
        }
        // Office actions (non-farmable: Helpy/GF/BB/JJ/NBB cannot be farmed by spamming cam flips!)
        if (a_off == OFF_HELPY && (mon_down || (s.fall_acts && s.mon_state != MON_UP)) && s.helpy_act && !s.power_out) { s.helpy_act = 0; s.helpy_t = 0; s.faz_coins++; }  // #169
        else if (a_off == OFF_WET && mon_down) {
            s.wet_floor_side = 1 - s.wet_floor_side;
            if (s.rc_act && s.rc_side == s.wet_floor_side) { s.rc_act = 0; s.rc_t = 0; shaping += 0.5f; }
        } else if (a_off == OFF_SHOCK && mon_down && !s.power_out && s.elchip_t == 0) {
            s.power = fmaxf(s.power - 100.0f, 0.0f);
            if (s.sb_stage >= 3) { s.sb_stage = 0; s.sb_done = 1; shaping += 0.7f; }  // #1019: gone for the night
            else shaping -= 0.15f;
        } else if (a_off == OFF_OMC && s.omc_act && !s.power_out) {
            // #337: the fish has to be over the target; beside it C only makes a noise (254 appearances measured live)
            if (fabsf(omc_fish_x(s.frame + 1) - OMC_TARGET) < OMC_REACH) { s.omc_act = 0; s.omc_t = 0; shaping += 0.4f; }
        }
        else if (a_off == OFF_ELCHIP && s.elchip_t > 0) { s.elchip_t = 0; }
        else if (a_off == OFF_LOL && s.lb_act) { s.lb_act = 0; s.lb_t = 0; s.lb_done = 1; shaping += 0.5f; }
        else if (a_off == OFF_BONNET && mon_down && s.bn_act) { s.bn_act = 0; s.bn_cd = max(1, 3600 - s.bn_t); s.bn_t = 0; shaping += 0.6f;  /* #1339 */ }
        else if (a_off == OFF_PAY_RF && mon_down && s.rf_act && s.faz_coins >= 5) { s.faz_coins -= 5; s.rf_act = 0; s.rf_t = 0; shaping += 0.5f; }
        else if (a_off == OFF_MUTE && s.phone_mute_t > 0) { s.phone_mute_t = 0; s.phone_calling = 0; shaping += 0.4f; }
        else if (a_off == OFF_PARROT && mon_down && s.rfoxy_parrot) {
            s.rfoxy_parrot = 0;
            // #931-#960: roll > 60 kills; otherwise four help buttons appear (+1% power / 60F / silence / +10 coins).
            // The action space has no button pick (the bridge never clicks one), so no help is granted.
            int roll = s.rng.rand_int(62) + 1 + eff_ai(s, C_RFOXY) * 2;
            if (roll > 60) do_kill(s, C_RFOXY);
        }
    }

    // ---- Universal systems ----
    bool gen_on = (s.tool == TOOL_GEN), sv_on = (s.tool == TOOL_SV),
         heat_on = (s.tool == TOOL_HEATER), ac_on = (s.tool == TOOL_AC), gmb_on = (s.tool == TOOL_GMB);
    int non_gen = (s.tool != TOOL_NONE && !gen_on) ? 1 : 0;
    int u = (int)s.left_door + (int)s.right_door + (int)s.front_vent + (int)s.side_vent
          + (int)s.fan + non_gen + (int)mon_up + (int)s.flashlight;
    s.usage = (u > 6) ? 6 : u;

    int ns = (int)s.fan + (gen_on ? 2 : 0) + (heat_on ? 1 : 0) + (ac_on ? 1 : 0)
           + (s.pm_off_t > 0 ? 1 : 0) + (int)s.mangle_office + (int)s.phone_calling + (s.lb_act ? 3 : 0);
    s.noise = (ns > 6) ? 6 : ns;

    // Power
    if (!s.power_out) {
        s.power_acc += 1.0f;
        if (s.power_acc >= 7.2f) {
            s.power_acc -= 7.2f;
            int eu = s.usage + 1 - (gen_on ? 1 : 0);
            if (eu < 0) eu = 0;
            s.power = fmaxf(s.power - (float)(eu * eu), 0.0f);
        }
        if (every(s, EV_POWER, s.power < 100.0f)) { s.power_out = 1; s.power = 0.0f; }  // #58/#1124/#1125
    } else {
        s.power_out_t++;  // No timed death (#1125-#1134): power out only kills the fan and drains ventilation
        if (s.power_out_t == 1) s.lower_next = 0;
    }
    if (s.power_out && !s.pout_lowered && s.mon_state == MON_UP) { start_flip_down(s); s.pout_lowered = 1; mon_up = false; }  // #1121 (Once)

    // Temperature
    // #80-#83, #133, #134: fan cools (-1/0.4s with SV, else -1/0.5s); fan off warms (+1/2s with SV, +1/s
    // unless SV or A/C); heater +1/0.25s only below 110F; A/C -1/0.25s and stacks with the fan.
    float tr = s.fan ? (sv_on ? (-1.0f / 24.0f) : (-1.0f / 30.0f)) : (sv_on ? (1.0f / 120.0f) : (ac_on ? 0.0f : (1.0f / 60.0f)));
    if (heat_on && s.temp < 110.0f) tr += (1.0f / 15.0f);
    if (ac_on) tr -= (1.0f / 15.0f);
    s.temp = fminf(fmaxf(s.temp + tr, 60.0f), 120.0f);

    // Ventilation
    bool max_t = (s.temp >= 120.0f);
    float vd = ((s.frame % 6) == 0) ? (max_t ? 2.0f : 1.0f) : 0.0f;
    if (s.puppet_out || s.power_out) vd += 1.0f;
    s.vent = fmaxf(s.vent - vd, 0.0f);

    // #367/#368/#1114: a second at 0 ventilation flips a lowered monitor up and locks it for 200 frames ("Active 15".T); a
    // second after the lock ends it goes down again (no manual flips meanwhile).
    if (s.vent_force_t > 0) s.vent_force_t--;
    const bool suffocating = s.vent <= 0.0f && s.vent_force_t == 0;
    if (every(s, EV_VENT_UP, suffocating && s.mon_state == MON_DOWN)) {
        s.mon_state = MON_FLIP_UP; s.mon_timer = MON_FLIP_FRAMES; s.lower_next = 0; s.vent_force_t = 200;
        mon_down = false;
    } else if (every(s, EV_VENT_DOWN, suffocating && s.mon_state == MON_UP)) {
        s.put_down = 1;
    }

    // Advance clock
    s.frame++;
    const int f = s.frame;
    // events that begin with "Every" (the others: EveryEvent)
    const bool t1s = (f % 60) == 0, t05s = (f % 30) == 0,
               t5s = (f % 300) == 0, t6s = (f % 360) == 0, t10s = (f % 600) == 0,
               t13s = (f % 780) == 0, t14s = (f % 840) == 0, t15s = (f % 900) == 0,
               t20s = (f % 1200) == 0, t29s = (f % 1740) == 0, t30s = (f % 1800) == 0,
               t35s = (f % 2100) == 0, t60s = (f % 3600) == 0;
    const int cur_hr = f / HOUR_FRAMES;
    const bool hr_chg = ((f % HOUR_FRAMES) == 0) && (f > 0);

    // ---- Flip-Down & Flip-Up Hooks ----
    const bool fd_now = (s.fd_hook != 0);  // flip-down started: "screen up?" -> 0, "Active 15" A=3
    const bool was_up = (s.fd_hook == 1);  // ... and "screen up?" had been 1
    if (fd_now) {
        s.fd_hook = 0;
        if (s.fig_primed) { s.fig_foxy = 1 - s.fig_foxy; s.fig_primed = 0; }  // #1082
        // #1241-#1243: darkness starts a second with the screen down and another second later, and lasts 20 s
        if (s.rxq_primed && !s.rxq_used && was_up) { s.rxq_wait_t = 120; s.rxq_used = 1; s.rxq_primed = 0; }
    }
    if (just_up) {
        int nbb_ai = eff_ai(s, C_NBB);
        if (nbb_ai > 0) {
            if (s.nbb_stand) do_kill(s, C_NBB);
            else if ((s.rng.rand_int(40) + 1) < nbb_ai) s.nbb_stand = 1;
        }
        s.nbb_f = 1;  // #412
        int bb_ai = eff_ai(s, C_BB), jj_ai = eff_ai(s, C_JJ);
        if (bb_ai > 0 && !s.side_vent && !s.bbjj_act[0] && s.bb_dis_t == 0 && (s.rng.rand_int(30) + 1) < bb_ai) {  // #184
            s.bbjj_act[0] = 1; s.bbjj_t[0] = max(1, 300 - bb_ai * 5); s.bbjj_door_t[0] = 0;
        }
        if (jj_ai > 0 && !s.side_vent && !s.bbjj_act[0] && !s.bbjj_act[1] && s.jj_dis_t == 0 && (s.rng.rand_int(30) + 1) < jj_ai) {
            s.bbjj_act[1] = 1; s.bbjj_t[1] = max(1, 300 - jj_ai * 5); s.bbjj_door_t[1] = 0;
        }
        int gf_ai = eff_ai(s, C_GF);
        if (gf_ai > 0 && !s.gf_act && !s.gf_f && (s.rng.rand_int(40) + 1) < (gf_ai + 1)) {
            s.gf_act = 1; s.gf_t = max(2, 80 - gf_ai);
        }
        int pm_ai = eff_ai(s, C_PMANGLE);
        if (pm_ai > 0 && s.pm_off_t == 0 && s.rng.rand_int(60) < pm_ai) { s.pm_cam = 1; s.pm_stare_t = 0; }
        int pbb_ai = eff_ai(s, C_PBB);
        if (pbb_ai > 0 && s.sys_view == SYS_CAMS && s.pbb_hide_t == 0 && s.rng.rand_int(50) < pbb_ai) {  // #736: not while his scare fades
            s.pbb_cam = 1; s.pbb_stare_t = 0; }
        int h_ai = eff_ai(s, C_HELPY);
        if (h_ai > 0 && !s.helpy_act && s.helpy_horn_t == 0 && (s.rng.rand_int(40) + 1) < h_ai) { s.helpy_act = 1; s.helpy_t = 0; }
        int tg_ai = eff_ai(s, C_TRASH);
        if (tg_ai > 0 && tg_ai <= 28 && !s.crate_act && s.rng.rand_int(30 - tg_ai) == 0) s.crate_act = 1;  // Random(30 - AI) = 1: never from AI 29 on
        if (s.rf_armed && !s.rf_act) { s.rf_act = 1; s.rf_armed = 0; s.rf_t = 0; s.rf_ht = 0; }
        if (s.mr_primed && !s.mr_act && !s.mr_done) { s.mr_act = 1; s.mr_primed = 0; s.mr_t = 0; }
        else if (s.mr_act && s.mr_t >= 2000) { s.mr_act = 0; s.mr_done = 1; }
        if (s.ftf_missed) do_kill(s, C_FTFOXY);
    }

    // ---- [0] Freddy ----
    int fr_ai = eff_ai(s, C_FREDDY);
    if (fr_ai > 0) {
        if (t1s) s.freddy_prog += (float)(s.rng.rand_int(fr_ai) + ((int)(s.temp - 60.0f) / 5));
        // #725: a second of closed left door at stage >= 4 sends him back
        if (every(s, EV_FREDDY, s.freddy_prog >= 400.0f && s.left_door)) { s.freddy_prog = 0.0f; s.faz_coins++; shaping += 0.5f; }
        if (s.freddy_prog >= 500.0f && mon_up && !s.left_door) do_kill(s, C_FREDDY);
    }

    // ---- [1, 3] Bonnie & Foxy ----
    int bon_ai = eff_ai(s, C_BONNIE), fox_ai = eff_ai(s, C_FOXY);
    if (fox_ai > 0 && bon_ai == 0) s.fig_foxy = 1;        // #1086
    else if (bon_ai > 0 && fox_ai == 0) s.fig_foxy = 0;   // #1087
    else if (bon_ai == 0 && fox_ai == 0) { s.fig_foxy = 0; s.fig_primed = 0; }  // #1079: figurine hidden
    {
        const bool open = bon_ai > 0 && fox_ai > 0 && !s.fig_primed;  // one clock for the raised, one for the lowered screen
        const bool roll = every(s, EV_FIG_UP, open && mon_up) || every(s, EV_FIG_DOWN, open && mon_down);
        if (roll && s.rng.rand_int(3) == 0) s.fig_primed = 1;
    }
    bool view_c5 = mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_5;
    // #1088 sets the scramble only when it is 0 (not refilled while Bonnie is watched); #1091 counts it down the same tick
    if (view_c5 && bon_ai > 0 && !s.fig_foxy && s.bonnie_scr_t == 0) {
        s.bonnie_scr_t = 300 + bon_ai * 20;
        shaping -= 0.05f;  // the 10 s camera scramble is already a real cost
    }
    if (s.bonnie_scr_t > 0) s.bonnie_scr_t--;
    if (fox_ai > 0) {
        // foxy_cost > 0: the expected-threshold cost (docs/FOXY_PLATEAU.md §3) replaces the three old Foxy terms
        const bool fx_cost = s.foxy_cost > 0.0f;
        const float f_before = s.foxy_prog;
        const int g_before = s.foxy_stage;
        bool attempt = false;
        bool watch_fox = view_c5 && s.fig_foxy && s.foxy_stage < 4 && s.bonnie_scr_t == 0;  // #1093
        if (watch_fox) {
            if (!fx_cost) shaping += 0.001f * s.foxy_prog;  // training aid: a timely Pirate Cove check pays for the progress it erases
            s.foxy_prog = 0.0f; s.foxy_h = 0;
        }
        if (s.foxy_stage < 10) {
            if (s.fig_foxy) s.foxy_prog += (float)(1 + s.foxy_h);  // #1094 (also right after a #1093 reset)
            float thresh = (float)max(50, 1000 - fox_ai * 10);
            if (s.foxy_prog > thresh) {
                s.foxy_prog = 0.0f;
                attempt = true;
                if (s.rng.rand_int(3) < 2) {
                    if (s.foxy_stage < 10) s.foxy_stage++;
                    if (s.foxy_h < 3) s.foxy_h++;  // #1095, clamped to 3 by #1102
                    if (!fx_cost) shaping -= 1.0f;  // training aid: each missed Pirate Cove check costs now, not at the kill
                    // Stage 4 is the point of no return (#1093: watching stops helping, only a Death Coin removes him); the
                    // kill it causes lands ~100 s later, where gamma leaves ~4% of the -50, so charge it here.
                    if (s.foxy_stage == 4) shaping -= s.foxy_s4_pen;
                }
            }
            if (!s.fig_foxy && s.foxy_stage >= 4) s.foxy_prog += 1.0f;  // #1101 runs after the #1095/#1096 test
        }
        if (fx_cost) {
            // expected stage progress this tick, p = 2/3 per threshold attempt, D = threshold + 1 (strict >); a #1093
            // erase refunds the erased F; nothing once G >= 9 (a biased training aid, not invariant shaping)
            if (g_before < 9) {
                const float D = (float)max(50, 1000 - fox_ai * 10) + 1.0f;
                shaping -= s.foxy_cost * (2.0f / 3.0f) * ((attempt ? 1.0f : 0.0f) + (s.foxy_prog - f_before) / D);
            }
        } else {
            // Dense danger shaping (zero on pure stages): from stage 4 watching no longer helps (#1093)
            shaping -= 0.01f * fminf((float)s.foxy_stage, 9.0f) / 9.0f;
        }
    }
    // #1103-#1107: with the screen up, each part for a reached stage is shown (and stays)
    if (mon_up) { int pp = s.foxy_stage - 3; pp = pp < 0 ? 0 : (pp > 5 ? 5 : pp); if (pp > s.foxy_parts) s.foxy_parts = pp; }
    // #1100 checks only the stage: a Death Coin used once Foxy is at stage 9 no longer saves you
    if (s.foxy_stage >= 9 && mon_up) {
        if (s.foxy_soft) { if (s.death_cause < 0) s.death_cause = -2; }
        else if (s.rng.rand_int(10) == 0) do_kill(s, C_FOXY);
    }

    // ---- [2] Chica ----
    int ch_ai = eff_ai(s, C_CHICA);
    if (ch_ai > 0) {
        if (t15s && s.chica_stage < 2) {
            if (!gmb_on && s.rng.rand_int(40) < ch_ai) s.chica_stage++;  // #786
        }
        if (s.chica_stage >= 2 && mon_up && t05s && s.rng.rand_int(5) == 0) do_kill(s, C_CHICA);
    }

    // ---- [4] Toy Freddy ----
    int tf_ai = eff_ai(s, C_TOY_FREDDY);
    if (tf_ai > 0) {
        bool view_tf = mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_8;
        bool blk = (s.tf_hugs_door == s.tf_closed_door);
        if (!s.tf_gameover) {
            // #864/#865: relocation freezes whenever the monitor is up with "viewing cam" = 8, on any system
            if (t10s && !(mon_up && s.cam_id == CAM_8) && blk && s.rng.rand_int(30) < tf_ai) s.tf_hugs_door = s.rng.rand_int(3);
            if (!blk) s.tf_open_t++; else s.tf_open_t = 0;
            if (!view_tf && s.tf_open_t > max(60, 1000 - tf_ai * 5)) s.tf_gameover = 1;
        } else if (mon_up && t05s && s.rng.rand_int(10) == 0) do_kill(s, C_TOY_FREDDY);
    }

    // ---- [5, 6] Toy Bonnie & Toy Chica ----
    int tb_ai = eff_ai(s, C_TOY_BONNIE), tc_ai = eff_ai(s, C_TOY_CHICA);
    if (tb_ai > 0 && t15s && !s.tbc_act[0] && s.rng.rand_int(60) < tb_ai) {
        s.tbc_act[0] = 1; s.tbc_t[0] = 0; s.tbc_leave[0] = s.rng.rand_int(100);
    }
    if (tc_ai > 0 && t14s && !s.tbc_act[1] && s.rng.rand_int(60) < tc_ai) {
        s.tbc_act[1] = 1; s.tbc_t[1] = 0; s.tbc_leave[1] = s.rng.rand_int(100);
    }
    for (int i = 0; i < 2; ++i) {
        if (s.tbc_act[i]) {
            s.tbc_t[i]++;
            if (mask_on) {
                // #623-#626: +1 per frame, plus 1 (Toy Bonnie) / 2 (Toy Chica) while the screen-fixed look target
                // overlaps the Toy's sprite at the current pan
                const float tx = toy_x(i, s.tbc_t[i]);
                const bool lk = (i == 0) ? (screen_overlap(tx + TB_LOOK0, tx + TB_LOOK1, TOY_K, s.scroll, LOOK_S0, LOOK_S1) > 0.0f)
                                         : (screen_overlap(tx + TC_LOOK0, tx + TC_LOOK1, TOY_K, s.scroll, LOOK_S0, LOOK_S1) > 0.0f);
                int inc = 1 + (lk ? (i == 0 ? 1 : 2) : 0);
                s.tbc_leave[i] += inc;
                shaping += 0.010f * (float)inc;
            }
            if (s.tbc_leave[i] > 200) { s.tbc_act[i] = 0; s.tbc_t[i] = 0; shaping += 0.8f; }
            else if (s.tbc_t[i] > 300) do_kill(s, i == 0 ? C_TOY_BONNIE : C_TOY_CHICA);
        }
    }

    // ---- [7, 10, 14, 30, 45] Vent Crawlers ----
    // Decompiled #500-#554, #585-#604: path movements with a speed reset at every node, 6 s speed rolls, door/snare
    // blocks after 0.5 s there, end-of-vent counter (counts even with the door shut, #527-#531).
    const int vcids[5] = {C_MANGLE, C_WCHICA, C_SPRINGTRAP, C_ENNARD, C_MOLTEN};
    const float vnode_spd[5] = {1.0f, 1.0f, 1.0f, 5.0f, 5.0f};
    const bool pf_force = (s.pf_js_t == PF_SCARE_FRAMES - 18);  // PhantomFscare alpha == 40 (#533/#537/#539/#541/#594)
    s.ennard_squeak = 0; s.molten_laugh = 0;
    if (s.ennard_vis_t > 0) s.ennard_vis_t--;
    // #535-#544 only ask how long he has waited, not where he is, and nobody clamps 400 - 10 x AI: from AI 41 on even a wait of 0 is longer
    // than that, and any raise with the front vent open is death
    if (!s.front_vent && !s.wchica_jammed && (mon_up || pf_force)) {
        const int first[3] = {3, 2, 4};
        for (int j = 0; j < 3; ++j) if (eff_ai(s, vcids[first[j]]) > 40) { do_kill(s, vcids[first[j]]); break; }
    }
    for (int i = 0; i < 5; ++i) {
        int vai = eff_ai(s, vcids[i]);
        if (vai <= 0) continue;
        if (i == 0 && s.mangle_office) continue;
        if (i == 1 && s.wchica_jammed) continue;
        if (t6s) s.vent_spd[i] = (float)(s.rng.rand_int(max(1, vai / 2)) + (i == 4 ? 2 : 1));
        const int vp = s.vent_path[i];
        float plen = VENT_LENS[vp];
        bool reset_v = false;
        if (s.vent_pos[i] < plen) {
            float oldp = s.vent_pos[i];
            s.vent_pos[i] = fminf(s.vent_pos[i] + s.vent_spd[i] / (float)FPS, plen);
            if (i == 3 && floorf(s.vent_pos[i]) > floorf(oldp)) s.ennard_vis_t = 20;
            while ((int)s.vent_seg[i] < VENT_NSEG[vp] - 1 && s.vent_pos[i] >= VENT_SEG_END[vp][s.vent_seg[i]]) {
                s.vent_seg[i]++; s.vent_spd[i] = vnode_spd[i];
            }
            if (every(s, i == 0 ? EV_SNARE + vp : EV_SNARE_WC,
                      (i == 0 || i == 1) && vp == s.vent_snare && s.vent_pos[i] >= 0.72f * plen && s.vent_pos[i] <= 0.84f * plen)) {
                reset_v = true; shaping += 0.4f;
            }
        }
        if (!reset_v && s.vent_pos[i] >= plen) {
            if (i == 3) s.ennard_squeak = 1;
            if (i == 4) s.molten_laugh = 1;
            s.vent_wait[i]++;
            if (s.front_vent) {
                if (i != 0 && every(s, EV_VENT_DOOR + i - 1, true)) { reset_v = true; shaping += 0.5f; }  // #542-#545: not Mangle, he waits
            } else if (i == 0) {
                if (mon_up || pf_force) s.mangle_office = 1;
            } else if (i == 1) {
                if (mon_up || pf_force) s.wchica_jammed = 1;
            } else if (!s.wchica_jammed) {
                bool over = s.vent_wait[i] > 400 - vai * 10;
                if (over && (mon_up || (pf_force && (i != 3 || !mon_up)))) do_kill(s, vcids[i]);
            }
        }
        if (reset_v) {
            s.vent_pos[i] = 0.0f; s.vent_seg[i] = 0; s.vent_wait[i] = 0; s.vent_snare_t[i] = 0; s.vent_door_t[i] = 0;
            s.vent_spd[i] = vnode_spd[i];
            if (i == 0) s.vent_path[0] = s.rng.rand_int(3);
            s.faz_coins++;
        }
    }
    if (every(s, EV_MANGLE, s.mangle_office && mon_up) && s.rng.rand_int(30) == 0) do_kill(s, C_MANGLE);
    if (every(s, EV_WCHICA, s.wchica_jammed && mon_up) && s.rng.rand_int(15) == 0) do_kill(s, C_WCHICA);

    // ---- [8, 9] BB & JJ ----
    if (s.bb_dis_t > 0) s.bb_dis_t--;
    if (s.jj_dis_t > 0) s.jj_dis_t--;
    for (int i = 0; i < 2; ++i) {
        if (!s.bbjj_act[i]) continue;
        if (s.side_vent) {
            if (every(s, EV_BBJJ + i, true)) { s.bbjj_act[i] = 0; s.bbjj_t[i] = 0; s.faz_coins++; }  // #193/#194
        } else {
            if (s.bbjj_t[i] > 0) s.bbjj_t[i]--;
            if (s.bbjj_t[i] <= 0 && mon_up) {
                if (i == 0) { s.bbjj_act[0] = 0; s.bbjj_act[1] = 0; s.bb_dis_t = 600; }
                else { s.bbjj_act[1] = 0; s.jj_dis_t = 500; }
            }
        }
    }

    // ---- [11] Withered Bonnie ----
    int wb_ai = eff_ai(s, C_WBONNIE);
    if (wb_ai > 0) {
        if (t13s && mon_up && !s.wb_act && s.rng.rand_int(30) < wb_ai) { s.wb_act = 1; s.wb_t = 0; s.wb_mask_t = 0; }
        if (s.wb_act) {
            s.wb_t++;
            if (mask_on) { s.wb_mask_t++; shaping += 0.008f; }
            bool lv = (mask_on && s.rng.rand_int(30) == 0) || (s.wb_mask_t >= 60 && s.rng.rand_int(30) == 0);
            if (lv) { s.wb_act = 0; s.wb_t = 0; s.wb_mask_t = 0; }
            else if (s.wb_t > max(0, 250 - wb_ai * 4)) do_kill(s, C_WBONNIE);
        }
    }

    // ---- [12] Marionette ----
    int pup_ai = eff_ai(s, C_MARIONETTE);
    if (pup_ai > 0) {
        bool man_wind = !s.puppet_out && mon_up && !s.power_out && s.sys_view == SYS_CAMS && s.cam_id == CAM_4 && (a_mon == MACT_WIND);  // #348-#349
        if (every(s, EV_WIND, man_wind)) s.music_box = fminf(s.music_box + 10.0f, 100.0f);
        if (!s.puppet_out && gmb_on) {
            if (s.music_box < 65.0f) shaping += 0.003f;
            if (every(s, EV_GMB, s.music_box < 100.0f)) s.music_box = fminf(s.music_box + 5.0f, 100.0f);
        }
        if (every(s, EV_BOX, !s.puppet_out && !man_wind && !gmb_on)) {
            s.music_box = fmaxf(s.music_box - (float)((pup_ai / 10) + 1), 0.0f);
        }
        if (s.music_box <= 0.0f) s.puppet_out = 1;
        if (every(s, EV_PUPPET, s.puppet_out && mon_up) && s.rng.rand_int(3) == 0) do_kill(s, C_MARIONETTE);  // #280
    }

    // ---- [13] Golden Freddy (#162-#168, #966) ----
    // Rolls on a raise while F = 0; counts down (setting F) only while the monitor is fully down; F = 1 lets a raise,
    // a flip-down start or the mask dispel her (the raise keeps F until the next flip-down/mask clears it).
    if (s.gf_act) {
        if (s.gf_f && (just_up || fd_now || mask_on)) {
            s.gf_act = 0; s.gf_t = 0;
            if (fd_now || mask_on) s.gf_f = 0;
        } else if (mon_down) {
            s.gf_t--; s.gf_f = 1;
            if (s.gf_t <= 1) do_kill(s, C_GF);  // #168: E reaches 1
        }
    } else if (s.gf_f && (fd_now || mask_on)) {
        s.gf_f = 0;
    }

    // ---- [15, 16, 17] Phantoms ----
    if (s.pm_off_t > 0) s.pm_off_t--;
    if (s.pm_cam) {
        if (tab_clk || !mon_up) { s.pm_cam = 0; s.pm_stare_t = 0; }  // #374-#376
        else {
            s.pm_stare_t++;
            if (s.pm_stare_t > 51) {
                s.pm_cam = 0; s.pm_stare_t = 0;
                s.pm_off_t = 400 + eff_ai(s, C_PMANGLE) * 10;
                s.put_down = 1;
            }
        }
    }
    // None of the light's events asks for the screen (#326, #410, #414, #771). The bridge lets go of it as soon as the screen rises: light on a
    // slumped Nightmare BB in the loop after a raise is death (#414, #415)
    const bool lit = s.flashlight && (s.mon_state == MON_DOWN || (s.flip_light && s.mon_state == MON_FLIP_DOWN));
    int pf_ai = eff_ai(s, C_PFREDDY);
    if (pf_ai > 0) {
        if (s.pf_js_t > 0) s.pf_js_t--;
        if (lit) {
            if (s.pf_val < 180.0f) shaping += 0.004f;
            if (s.pf_val < 400.0f) s.pf_val += 5.0f;  // #326: after a scare (1000) light only stops his clock
        } else {
            if (every(s, EV_PF, true)) s.pf_val -= (float)((pf_ai / 5) + 1);
            if (every(s, EV_PF_HOT, max_t)) s.pf_val -= 1.0f;
        }
        if (s.pf_val <= 0.0f) { s.pf_val = 1000.0f; s.pf_js_t = PF_SCARE_FRAMES; }
    }
    if (s.pbb_js_t > 0) s.pbb_js_t--;
    if (s.pbb_hide_t > 0) s.pbb_hide_t--;
    if (s.pbb_cam) {  // from AI 50 on he scares in the very loop of the raise, before any click on the map (#733-#739)
        if (!just_up && (map_clk || !mon_up || s.sys_view != SYS_CAMS)) { s.pbb_cam = 0; s.pbb_stare_t = 0; }  // #661
        else {
            s.pbb_stare_t++;
            int lim = max(0, 100 - eff_ai(s, C_PBB) * 2);
            if (s.pbb_stare_t > lim) {
                s.pbb_cam = 0; s.pbb_stare_t = 0; s.pbb_js_t = PBB_SCARE_FRAMES; s.pbb_hide_t = PBB_HIDE_FRAMES;
                s.put_down = 1;
            }
        }
    }

    // ---- [18] Nightmare Freddy ----
    int nf_ai = eff_ai(s, C_NFREDDY);
    if (nf_ai > 0) {
        if (mon_up && t1s && s.rng.rand_int(30) < nf_ai) s.freddles++;  // #764: free-running 1 s tick while up
        if (lit && s.freddles > 0) {
            float p = (s.freddles >= 3) ? 0.1f : 0.05f;
            if (s.rng.rand_f() < p) s.freddles--;
        }
        if (s.freddles >= 7 && mon_up) do_kill(s, C_NFREDDY);  // #772
    }

    // ---- [19, 23, 27] Plushie Trio ----
    const int pcids[3] = {C_NBONNIE, C_NMANGLE, C_BABY};
    if (hr_chg) {  // each scheduled hour replaces the current threat, even if the new one is bought or absent (#986-#992)
        for (int i = 0; i < 3; ++i) if (s.pl_hour[i] == cur_hr) {
            s.pl_cur = PL_GAME_ID[i];
            for (int j = 0; j < 3; ++j) s.pl_act[j] = 0;
            if (eff_ai(s, pcids[i]) > 0 && !s.pl_bought[i]) { s.pl_act[i] = 1; s.pl_grace[i] = 1200; }
        }
    }
    for (int i = 0; i < 3; ++i) {
        if (eff_ai(s, pcids[i]) <= 0 || s.pl_bought[i]) { s.pl_act[i] = 0; continue; }
        if (s.pl_act[i]) {
            if (s.pl_grace[i] > 0) s.pl_grace[i]--;
            bool on_c2 = (s.sys_view == SYS_CAMS) && (s.cam_id == CAM_2);
            if (s.pl_grace[i] <= 0 && mon_up && !on_c2) do_kill(s, pcids[i]);  // #997-#1002
        }
    }

    // ---- [20, 21] NFB & Nightmare ----
    const int nfcids[2] = {C_NFB, C_NIGHTMARE};
    for (int i = 0; i < 2; ++i) {
        int ai_v = eff_ai(s, nfcids[i]);
        if (ai_v <= 0) continue;
        if (t5s && mon_up && !s.nfb_act[i] && (s.rng.rand_int(40) + 1) < ai_v) {
            s.nfb_act[i] = 1; s.nfb_t[i] = max(1, 300 - ai_v * 5); s.nfb_door_t[i] = 0;
        }
        if (s.nfb_act[i]) {
            // #271-#279: the eyes timer runs regardless of the door; half a second of closed door clears them
            bool dc = (i == 0) ? (bool)s.left_door : (bool)s.right_door;
            if (s.nfb_t[i] > 0) s.nfb_t[i]--;
            if (every(s, EV_NFB + i, dc)) { s.nfb_act[i] = 0; s.nfb_t[i] = 0; s.faz_coins++; }
            else if (s.nfb_t[i] <= 0 && mon_up) do_kill(s, nfcids[i]);
        }
    }

    // ---- [22] Jack-O-Chica ----
    int joc_ai = eff_ai(s, C_JOC);
    if (joc_ai > 0) {
        if (every(s, EV_JOC, s.temp > 90.0f)) s.joc_prog += (float)(s.rng.rand_int(joc_ai) * 2);
        if (s.left_door && s.right_door && s.temp < 100.0f) s.joc_prog = fmaxf(s.joc_prog - 10.0f, -50.0f);
        if (s.joc_prog > 500.0f) do_kill(s, C_JOC);
        // Dense danger shaping (training aid, zero on pure stages): overheating is the delayed cause of her kill
        shaping -= 0.01f * fminf(fmaxf(s.joc_prog / 500.0f, 0.0f), 1.0f) + (s.temp > 90.0f ? 0.003f : 0.0f);
    }

    // ---- [24] Nightmarionne ----
    int nm_ai = eff_ai(s, C_NIGHTMARIONNE);
    if (nm_ai > 0) {
        if (every(s, EV_NM, s.nm_vis >= 255.0f)) s.nm_zone = s.rng.rand_int(6) + 1;
        bool ov = (s.cursor_zone == s.nm_zone) && (s.nm_zone <= 4);
        if (ov && !mon_up) s.nm_vis = fmaxf(s.nm_vis - (float)((nm_ai / 5) + 1), 0.0f);
        else if (!ov) s.nm_vis = fminf(s.nm_vis + 1.0f, 255.0f);
        if (s.nm_vis <= 0.0f) do_kill(s, C_NIGHTMARIONNE);
    }

    // ---- [25] Nightmare BB ----
    // #407/#411/#412: the screen-fixed light target has to overlap his current pose, which depends on the pan (alpha
    // intersections: standing scroll >= 254, slumped 337-372 or >= 385). Laying him down clears F until the next raise;
    // lighting a slumped NBB while F = 1 kills.
    // In the first two frames of the flip-down the office's view isn't back yet and the light misses him (12 raises in the game, 2026-12-26)
    if (eff_ai(s, C_NBB) > 0 && lit && !(s.mon_state == MON_FLIP_DOWN && s.mon_timer > MON_FLIP_FRAMES - 2)) {
        if (s.nbb_stand) { if (nbb_lit(true, s.scroll)) { s.nbb_stand = 0; s.nbb_f = 0; } }
        else if (s.nbb_f && nbb_lit(false, s.scroll)) do_kill(s, C_NBB);
    }

    // ---- [26] OMC ----
    int omc_ai = eff_ai(s, C_OMC);
    if (s.omc_lock_t > 0) s.omc_lock_t--;
    if (omc_ai > 0) {
        if (every(s, EV_OMC, !s.omc_act && s.omc_lock_t == 0) && s.rng.rand_int(30) < omc_ai) {
            int raw = 250 - omc_ai * 5;
            if (unlocked) { s.omc_act = 1; s.omc_t = max(1, raw); }
            else if (raw > 0) { s.omc_act = 1; s.omc_t = raw; }
        }
        if (s.omc_act) {
            s.omc_t--;
            if (s.omc_t <= 0) { s.omc_act = 0; s.omc_lock_t = 300 + omc_ai * 10; }
        }
    }

    // ---- [28] Ballora ----
    int bal_ai = eff_ai(s, C_BALLORA);
    if (bal_ai > 0) {
        if (t14s && !s.bal_act && s.bal_t == 0 && s.rng.rand_int(40) < bal_ai) { s.bal_act = 1; s.bal_side = s.rng.rand_int(2); s.bal_t = 0; }  // #891
        else if (!s.bal_act && s.bal_t > 0) s.bal_t--;  // #893: volume decays after she leaves
        if (s.bal_act) {
            // #893-#900: volume climbs to 170; half a second of closed door sends her away; open at 170 kills
            if (s.bal_t < 170) s.bal_t++;
            bool blk = (s.bal_side == 0) ? (bool)s.left_door : (bool)s.right_door;
            if (blk && s.bal_t >= 100) shaping += 0.004f;
            if (every(s, EV_BAL + s.bal_side, blk)) { s.bal_act = 0; s.faz_coins++; shaping += 0.6f; }
            else if (!blk && s.bal_t >= 170) do_kill(s, C_BALLORA);
        }
    }

    // ---- [29] Funtime Foxy ----
    if (eff_ai(s, C_FTFOXY) > 0 && hr_chg && cur_hr == s.ftf_hour) {
        if (mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_6) {
            s.ftf_hour += s.rng.rand_int(3) + 1; shaping += 1.0f;
        } else if (!mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_6) {  // #886; #884/#885 kill on any other system or cam, up or down
            s.ftf_missed = 1;
        } else do_kill(s, C_FTFOXY);
    }

    // ---- [31] Trash Gang ----
    int tg_ai = eff_ai(s, C_TRASH);
    if (tg_ai > 0) {
        if (fd_now && was_up) {  // #1053: rolled when "screen up?" drops to 0
            int r = s.rng.rand_int(max(1, 29 - tg_ai));
            s.cando_cam = (r >= 1 && r <= 8) ? (r - 1) : -1;
        }
        if (s.crate_js_t > 0) s.crate_js_t--;
        if (every(s, EV_CRATE, s.crate_act) && s.rng.rand_int(2) == 0) { s.crate_act = 0; s.crate_js_t = 50; }
    }

    // ---- [32] Helpy ----
    if (s.helpy_horn_t > 0) {
        s.helpy_horn_t--;  // #178
        // #174 is NotAlways on (monitor up AND airhorn hidden): it also rolls when the horn ends with the monitor up
        if (s.helpy_horn_t == 0 && mon_up && eff_ai(s, C_HELPY) > 0 && !s.helpy_act && (s.rng.rand_int(40) + 1) < eff_ai(s, C_HELPY)) {
            s.helpy_act = 1; s.helpy_t = 0;
        }
    }
    int h_ai = eff_ai(s, C_HELPY);
    if (h_ai > 0 && s.helpy_act) {
        s.helpy_t++;
        if (s.helpy_t > max(30, 500 - h_ai * 5)) {
            s.helpy_act = 0; s.helpy_t = 0; s.put_down = 1;
            s.mm_irrit += 2500.0f; s.helpy_horn_t = 100;  // #173: airhorn
        }
    }

    // ---- [33..37] Ducts ----
    // #413-#489: a successful roll moves the icon to the lure (if its range reaches it) or to a random overlapping
    // node; at the open exit every 0.5 s of raised screen, however short the raises, kills with odds of 1/2; the closed exit
    // sends it back to the top-centre node every 30 s (1/3); the heater teleports Hippo/Pigpatch (per 0.1 s) and Nedd/Orville (per
    // frame) to a top node with 1/50 odds. Icons show only after moving (B = 50/30 viewing frames), at the exit, or
    // while the heater is on.
    const int dcids[5] = {C_HFROG, C_HIPPO, C_PIGPATCH, C_NEDD, C_ORVILLE};
    const int dints[5] = {60, 57, 54, 51, 48};
    const int dlure_pct[5] = {100, 100, 100, 50, 10};
    const int d_exit_open = (s.duct_closed_side == 0) ? DUCT_EXIT_R : DUCT_EXIT_L;
    const int d_exit_closed = (s.duct_closed_side == 0) ? DUCT_EXIT_L : DUCT_EXIT_R;
    const bool on_ducts_now = mon_up && (s.sys_view == SYS_DUCTS);
    const bool heat_roll = every(s, EV_DUCT_HEAT, heat_on);
    for (int i = 0; i < 5; ++i) {
        int dai = eff_ai(s, dcids[i]);
        if (dai <= 0) { s.duct_shown[i] = 0; continue; }
        s.duct_acc[i]++;
        if (s.duct_acc[i] >= dints[i]) {
            s.duct_acc[i] = 0;
            if (s.duct_node[i] != d_exit_open && s.rng.rand_int(30) < dai) {
                const int n = s.duct_node[i];
                if (s.duct_lure_placed && DUCT_LURE_OK[s.duct_lure_side][n] && s.rng.rand_int(100) < dlure_pct[i]) {
                    s.duct_node[i] = (s.duct_lure_side == 1) ? DUCT_LURE_R : DUCT_LURE_L;
                } else {
                    const int o = DUCT_OFF[n], c = DUCT_OFF[n + 1] - o;
                    s.duct_node[i] = DUCT_ADJ[o + s.rng.rand_int(c)];
                }
                s.duct_b[i] = (i == 3) ? 30 : 50;
            }
        }
        if (heat_on && i >= 1 && (i >= 3 || heat_roll) && s.rng.rand_int(50) == 0) {
            s.duct_node[i] = (s.rng.rand_int(2) == 0) ? DUCT_START_L : DUCT_START_R;
        }
        if (every(s, EV_DUCT_RETURN + i, s.duct_node[i] == d_exit_closed) && s.rng.rand_int(3) == 0) s.duct_node[i] = DUCT_RETURN;
        const bool at_end = (s.duct_node[i] == d_exit_open);
        if (every(s, EV_DUCT_KILL + i, at_end && mon_up) && s.rng.rand_int(2) == 0) do_kill(s, dcids[i]);
        if (on_ducts_now) {
            if (s.duct_b[i] > 0) { s.duct_shown[i] = 1; s.duct_b[i]--; }
            if (at_end || heat_on) s.duct_shown[i] = 1;
        } else {
            s.duct_shown[i] = 0;
        }
    }

    // ---- [38] Rockstar Freddy ----
    int rf_ai = eff_ai(s, C_RFREDDY);
    if (rf_ai > 0) {
        if (t30s && !s.rf_armed && !s.rf_act && s.rng.rand_int(30) < rf_ai) s.rf_armed = 1;
        if (s.rf_act) {
            s.rf_t++;
            if (heat_newly) s.rf_ht = 0;  // #1045
            if (heat_on) { s.rf_ht++; shaping += 0.008f; }
            if (s.rf_ht > 50 && t1s && s.rng.rand_int(2) == 0) { s.rf_act = 0; s.rf_t = 0; s.rf_ht = 0; shaping += 0.6f; }
            else if (s.rf_t >= 1620) do_kill(s, C_RFREDDY);
        }
    }

    // ---- [39] Rockstar Bonnie ----
    int rb_ai = eff_ai(s, C_RBONNIE);
    if (rb_ai > 0) {
        if (t13s && mon_up && !s.rb_act && s.rng.rand_int(30) < rb_ai) {
            const int gcams[4] = {CAM_1, CAM_2, CAM_6, CAM_8};
            s.rb_act = 1; s.rb_t = 0; s.rb_cam = gcams[s.rng.rand_int(4)];
        }
        if (s.rb_act) {
            s.rb_t++;
            if (s.rb_t >= 1000) do_kill(s, C_RBONNIE);
        }
    }

    // ---- [40] Rockstar Chica ----
    int rc_ai = eff_ai(s, C_RCHICA);
    if (rc_ai > 0) {
        const bool rc_roll = every(s, EV_RCHICA, !mon_up);
        if (!s.rc_act) {
            // #703: every 10 s with the monitor not up; spawning on the wet-floor side leaves at once (#712)
            if (rc_roll && s.rng.rand_int(30) < rc_ai) {
                int sd = s.rng.rand_int(2);
                if (sd != s.wet_floor_side) { s.rc_act = 1; s.rc_side = sd; s.rc_t = 0; }
            }
        } else {
            s.rc_t++;
            bool dopen = (s.rc_side == 0) ? !s.left_door : !s.right_door;
            bool vhall = (s.cam_id == (s.rc_side == 0 ? CAM_1 : CAM_2));  // #710/#711: "viewing cam" only
            if (s.rc_t > 900 && mon_up && dopen && !vhall) do_kill(s, C_RCHICA);
        }
    }

    // ---- [41] Rockstar Foxy ----
    int rfx_ai = eff_ai(s, C_RFOXY);
    if (rfx_ai > 0) {
        if (t60s && s.rng.rand_int(40) > (rfx_ai + 10)) { s.rfoxy_parrot = 1; s.rfoxy_t = 300; }
        if (s.rfoxy_t > 0) { s.rfoxy_t--; if (s.rfoxy_t == 0) s.rfoxy_parrot = 0; }
    }

    // ---- [42] Music Man ----
    int mm_ai = eff_ai(s, C_MMAN);
    if (mm_ai > 0) {
        float inc = (float)(1 + (mm_ai / 5));
        if (s.noise >= 3) { s.mm_irrit += inc; s.mm_20_acc = 0.0f; }
        else if (s.noise == 2) {
            s.mm_20_acc += 1.0f;
            if (s.mm_20_acc >= 1.2f) { s.mm_20_acc -= 1.2f; s.mm_irrit += inc; }
        } else {
            s.mm_20_acc = 0.0f;
            if (s.noise == 1) s.mm_irrit = fmaxf(s.mm_irrit - 1.0f, 0.0f);
            else s.mm_irrit = fmaxf(s.mm_irrit - 5.0f, 0.0f);
        }
        if (s.mm_irrit >= 10000.0f && s.helpy_horn_t == 0) do_kill(s, C_MMAN);  // #398
        shaping -= 0.01f * fminf(s.mm_irrit / 10000.0f, 1.0f);  // dense danger shaping (zero on pure stages)
    }

    // ---- [43, 44] El Chip & Funtime Chica ----
    if (s.elchip_t > 0) s.elchip_t--;
    int ec_ai = eff_ai(s, C_ELCHIP);
    if (ec_ai > 0 && t10s && f < 260 * FPS && !s.phone_calling && s.elchip_t == 0 && s.rng.rand_int(30) < ec_ai) s.elchip_t = 300;
    if (s.ftchica_t > 0) s.ftchica_t--;
    int fc_ai = eff_ai(s, C_FTCHICA);
    if (s.ftc_blind_t > 0) s.ftc_blind_t--;
    // #810-#834: each visit throws her opaque full-screen pose on the top layer (alpha 0 -> 255 at +3/frame: >50% opaque
    // for 43 frames) plus an additive camera-flash glare ("Active 35", ink 9) that washes the view out but does not hide it.
    if (fc_ai > 0 && t35s && s.ftchica_t == 0 && s.rng.rand_int(30) < fc_ai) { s.ftchica_t = 200 + s.rng.rand_int(300); s.ftc_blind_t = 127; }  // constants.FTC_BLIND_FRAMES

    // ---- [46] Scrap Baby ----
    int sb_ai = eff_ai(s, C_SBABY);
    if (sb_ai > 0 && !s.sb_done) {
        // #1008-#1017, game states 0..4, every transition "Once": roll(up) -> drop -> roll(up) -> drop -> AI% per frame up
        if ((s.sb_stage == 0 || s.sb_stage == 2) && t5s && mon_up && s.rng.rand_int(30) < sb_ai) s.sb_stage++;
        else if ((s.sb_stage == 1 || s.sb_stage == 3) && !mon_up) s.sb_stage++;
        else if (s.sb_stage == 4 && mon_up && s.rng.rand_int(100) < sb_ai) do_kill(s, C_SBABY);
    }

    // ---- [47] Afton ----
    int af_ai = eff_ai(s, C_AFTON);
    if (af_ai > 0) {
        if (t29s && !s.afton_used && !s.afton_act && s.rng.rand_int(4) == 0) {
            s.afton_used = 1;
            int raw = 130 - af_ai * 3;
            if (unlocked) { s.afton_act = 1; s.afton_t = max(1, raw); }
            else if (raw >= 1) { s.afton_act = 1; s.afton_t = raw; }
        }
        if (s.afton_act) {
            if (s.afton_t <= 1) {
                s.afton_act = 0; s.afton_t = 0;
                if (s.side_vent) { s.faz_coins++; shaping += 0.7f; }
                else do_kill(s, C_AFTON);
            } else s.afton_t--;
        }
    }

    // ---- [48] Lefty ----
    int lf_ai = eff_ai(s, C_LEFTY);
    if (lf_ai > 0) {
        if (gmb_on) s.lefty_irrit = fmaxf(s.lefty_irrit - 1.0f, 0.0f);
        else {
            if (s.noise > 1 && s.rng.rand_int(100) < lf_ai) s.lefty_irrit += (float)s.noise;
            if (s.temp > 80.0f && s.rng.rand_int(100) < lf_ai) s.lefty_irrit += 1.0f;
            if (s.temp > 100.0f && s.rng.rand_int(100) < lf_ai) s.lefty_irrit += 1.0f;
        }
        bool vc3 = (s.sys_view == SYS_CAMS && s.cam_id == CAM_3);
        if (s.lefty_irrit >= 1800.0f && mon_up && t1s && !vc3) do_kill(s, C_LEFTY);
    }

    // ---- [49] Phone Guy ----
    int pg_ai = eff_ai(s, C_PHONE);
    if (pg_ai > 0) {
        if (t20s && !s.phone_calling && s.phone_mute_t == 0 && s.xor_cue_t == 0 && s.rng.rand_int(30) < pg_ai) {
            s.phone_mute_t = max(30, 300 - pg_ai * 2); s.phone_calling = 1; s.phone_call_t = 0;
        }
        if (s.phone_mute_t > 0) s.phone_mute_t--;
        if (s.phone_calling) {
            s.phone_call_t++; s.phone_tot_t++;
            if ((s.phone_tot_t == 3600 && s.rng.rand_int(2) == 0) || s.phone_call_t >= 5400) s.phone_calling = 0;
        }
    }

    // ---- XOR & 6 Secret Animatronics ----
    if (s.xor_cue_t > 0) s.xor_cue_t--;
    // #1305-#1307: primed at 1 s; then a 50% roll every 10 s (first at 11 s) while the night timer < 180 s
    if (every(s, EV_XOR, s.xor_primed && !s.xor_spawned && f > 60 && f < 180 * FPS) && f >= s.xor_min_f) {
        if (s.rng.rand_int(2) == 0) {
            s.xor_spawned = 1; s.xor_frame = f; s.xor_cue_t = 120;
            s.phone_calling = 0; s.phone_mute_t = 0;
        }
    }
    if (pt_spawn_delay < 0 && s.xor_primed && !s.pt_banished && !s.pt_act) {
        if (f == 1) {
            int span = -pt_spawn_delay;
            s.pt_rand_f = (span <= 1) ? 1 : (s.rng.rand_int(span) + 1);
        }
        if (f == s.pt_rand_f) s.pt_act = 1;
    }
    if (s.xor_spawned) {
        int el = f - s.xor_frame;
        if (el == 420 && !s.rxq_used) s.rxq_primed = 1;
        if (pt_spawn_delay >= 0 && el == pt_spawn_delay && !s.pt_banished) s.pt_act = 1;
        if (el == 1260 && !s.nc_banished && !s.nc_act) { s.nc_act = 1; s.nc_beak = -710.0f; }
        if (el == 1680) s.bn_en = 1;
        if (el == 2100 && !s.mr_done) s.mr_primed = 1;
        if (el == 2520) s.lb_en = 1;
    }
    // Dee Dee (#1228, #1195-#1223): every 45 s while visits remain, one random slot: a roster character below AI 5
    // jumps to 5..10, or a secret character spawns.
    if (s.dd_visits > 0 && (f % 2700) == 0) {
        s.dd_visits--;
        int slot = s.rng.rand_int(28) + 1, pts = 5 + s.rng.rand_int(6);
        if (slot <= 22) {
            int c = DEEDEE_CHARS[slot - 1];
            if (eff_ai(s, c) < 5) { s.ai[c] = pts; s.deleted[c] = 0; }
        } else if (slot == 23) { if (!s.rxq_used) s.rxq_primed = 1; }
        else if (slot == 24) { if (!s.pt_banished) s.pt_act = 1; }
        else if (slot == 25) { if (!s.nc_banished && !s.nc_act) { s.nc_act = 1; s.nc_beak = -710.0f; } }
        else if (slot == 26) s.bn_en = 1;
        else if (slot == 27) { if (!s.mr_done) s.mr_primed = 1; }
        else s.lb_en = 1;
    }
    // Secret characters (spawned by XOR or Dee Dee)
    if (s.rxq_wait_t > 60 && mon_up) {}  // #1241 counts only while the screen isn't up
    else if (s.rxq_wait_t > 0) { if (--s.rxq_wait_t == 0) s.rxq_dark_t = 1200; }
    else if (s.rxq_dark_t > 0) s.rxq_dark_t--;
    if (s.nc_act) {
        if (ac_on) shaping += 0.04f;
        s.nc_beak += ac_on ? -4.0f : 1.0f;
        if (s.nc_beak < -710.0f) { s.nc_act = 0; s.nc_banished = 1; shaping += 10.0f; }
        else if (s.nc_beak >= 0.0f) do_kill(s, C_NCHICA);
    }
    if (s.bn_cd > 0) s.bn_cd--;
    if (every(s, EV_BONNET, s.bn_en && !s.bn_act && s.bn_cd == 0) && s.rng.rand_int(2) == 0) { s.bn_act = 1; s.bn_t = 0; }
    if (s.bn_act) { s.bn_t++; if (s.bn_t >= BONNET_KILL_FRAMES) do_kill(s, C_BONNET); }  // #1316: trigger at x < 51
    if (s.mr_act) s.mr_t++;
    // Lolbit: one appearance per night ("Once", #1330)
    if (every(s, EV_LOLBIT, s.lb_en && !s.lb_act && !s.lb_done) && s.rng.rand_int(2) == 0) { s.lb_act = 1; s.lb_t = 0; }
    if (s.lb_act) { s.lb_t++; if (s.lb_t >= 1000) { s.lb_act = 0; s.lb_done = 1; } }
    if (s.pt_act) {
        s.pt_prog++;
        if (mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_6) {
            if (!s.pt_c6_seen) { s.pt_c6_seen = 1; shaping += 6.0f; }
            s.pt_watch++;
            shaping += 0.12f;
        }
        if (s.pt_watch > max(1, pt_watch_req)) { s.pt_act = 0; s.pt_banished = 1; shaping += 20.0f; }  // #1262: A > 100
        else if (s.pt_prog > s.pt_lim && mon_up && !(s.sys_view == SYS_CAMS && s.cam_id == CAM_6)) do_kill(s, C_PLUSHTRAP);  // #1266/#1267
    }
    // Bounded once-per-night milestone: return to CAM 02 for Plushie stall after banishing Plushtrap (0 when shaping_w==0!)
    if (s.pt_banished && !s.plush_c2_seen && mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_2 &&
        (eff_ai(s, C_NBONNIE) > 0 || eff_ai(s, C_NMANGLE) > 0 || eff_ai(s, C_BABY) > 0)) {
        s.plush_c2_seen = 1;
        shaping += 25.0f;
    }

    // ---- Bounded once-per-night Death Coin chain shaping (only when Funtime Foxy active; zero when shaping_w==0!) ----
    if (eff_ai(s, C_FTFOXY) > 0 && !s.dc_used) {
        if (!s.has_dc && s.faz_coins > s.coins_shaped && s.coins_shaped < 10) {
            int gained = min(10, s.faz_coins) - s.coins_shaped;
            s.coins_shaped += gained;
            shaping += 1.5f * (float)gained;
        }
        if (!s.has_dc && s.faz_coins >= 10 && !s.dc_c7_seen && mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_7) {
            s.dc_c7_seen = 1;
            shaping += 4.0f;
        }
        if (s.has_dc && !s.dc_c6_seen && mon_up && s.sys_view == SYS_CAMS && s.cam_id == CAM_6) {
            s.dc_c6_seen = 1;
            shaping += 5.0f;
        }
    }

    // ---- Camera static (#102-#111, #374-#376, #661, #721-#725, #801-#806, #902, #903, #908, #989-#992, #1092) ----
    if (s.mon_state != MON_UP) { s.static_a = 255; s.st_c1 = 0; s.st_c3 = 0; }
    else {
        if (just_up || map_clk) s.static_a = 50;
        else if (tab_clk) s.static_a = 100;
        // Freddy on CAM 01 and Lefty on CAM 03 burst whenever their picture comes up or changes (Lefty's in any system)
        const int fr_now = (int)(s.freddy_prog / 100.0f);
        const int c1 = (s.sys_view == SYS_CAMS && s.cam_id == CAM_1 && fr_now >= 1 && fr_now <= 4) ? fr_now : 0;
        const int c3 = (s.cam_id == CAM_3) ? min((int)(s.lefty_irrit / 300.0f), 6) + 1 : 0;
        if (c1 > 0 && c1 != s.st_c1) s.static_a = -100;
        if (st_fr >= 4 && fr_now == 0) s.static_a = -200;
        if (c3 > 0 && c3 <= 6 && c3 != s.st_c3) s.static_a = -100;
        s.st_c1 = c1; s.st_c3 = c3;
        if (s.bal_t > 0) s.static_a = 0;
        if ((s.rb_act && !st_rb) || guitar_clk) s.static_a = -50;
        if (s.pl_cur != st_pl) s.static_a = -100;
        if (s.bonnie_scr_t > 0 && 300 + eff_ai(s, C_BONNIE) * 20 - s.bonnie_scr_t > STATIC_CURSE_FRAME) s.static_a = -100;
    }

    // ---- 6 AM Victory ----
    if (!s.done && s.frame >= NIGHT_FRAMES) { s.done = 1; s.won = 1; }
    return shaping;
}

// ---- CUDA Kernels ----
__global__ void k_init_rng(EnvState* states, int N, uint64_t seed) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    states[i].rng.seed(seed + (uint64_t)i * 0x9E3779B97F4A7C15ULL, (uint64_t)i + 1ULL);
    for (int c = 0; c < NUM_MAIN_CHARS; ++c) states[i].ai[c] = 0;
    states[i].foxy_s4_pen = 20.0f;
    states[i].foxy_cost = 0.0f;
    states[i].foxy_soft = 0;
    states[i].xor_min_f = 0;
    states[i].early_clicks = 0;
    states[i].mask_blind = 0;
    states[i].cam_static = 0;
    states[i].flip_light = 0;
    states[i].stir = 0.0f;
    states[i].fall_acts = 0;
    states[i].mask_pointer = 0;
    states[i].view_tag = 0;
    states[i].lure_share = 0.0f;
    states[i].plush_share = 0.0f;
    states[i].power_k = 0.0f;
}

__global__ void k_set_foxy_s4_pen(EnvState* states, int N, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].foxy_s4_pen = v;
}

__global__ void k_set_foxy_cost(EnvState* states, int N, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].foxy_cost = v;
}

__global__ void k_set_foxy_soft(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].foxy_soft = v;
}

__global__ void k_set_xor_min_f(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].xor_min_f = v;
}

__global__ void k_set_early_clicks(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].early_clicks = v;
}

__global__ void k_set_mask_blind(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].mask_blind = v;
}

__global__ void k_set_cam_static(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].cam_static = v;
}

__global__ void k_set_flip_light(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].flip_light = v;
}

__global__ void k_set_fall_acts(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].fall_acts = v;
}

__global__ void k_set_stir(EnvState* states, int N, float v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].stir = v;
}

// Training mix of views: this share of the rows sees and moves as in the old sim, the next with the camera static, the next
// also with the single pointer, the rest with everything (mask view too). Rows of every kind are spread evenly.
__global__ void k_set_view_rows(EnvState* states, int N, float none, float stat, float stat_ptr) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    const float u = fmodf(((float)i + 0.5f) * 0.61803398875f, 1.0f);
    states[i].cam_static = u >= none;
    states[i].mask_pointer = u >= none + stat ? max(1, states[i].mask_pointer) : 0;
    states[i].mask_blind = u >= none + stat + stat_ptr ? max(1, states[i].mask_blind) : 0;
    states[i].view_tag = 1;
}

__global__ void k_set_power_k(EnvState* states, int N, float k) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].power_k = k;
}

__global__ void k_set_lure_share(EnvState* states, int N, float share) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].lure_share = share;
}

__global__ void k_set_plush_share(EnvState* states, int N, float share) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].plush_share = share;
}

__global__ void k_set_mask_pointer(EnvState* states, int N, int v) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < N) states[i].mask_pointer = v;
}

__global__ void k_set_ai(EnvState* states, int N, const int32_t* ai, const uint8_t* mask) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (mask != nullptr && !mask[i]) return;
    const int32_t* row = ai + i * NUM_MAIN_CHARS;
    for (int c = 0; c < NUM_MAIN_CHARS; ++c) { states[i].ai[c] = row[c]; states[i].ai_base[c] = row[c]; }
}

__global__ void k_reset(
    EnvState* states, int N, const uint8_t* mask, int enable_xor, int force_xor,
    int init_coins, int init_has_dc, int pt_watch_req, int plush_min_hour,
    float noise_std, float drop_p, float* obs, float* priv, uint8_t* act_mask
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    if (mask == nullptr || mask[i]) reset_one(states[i], enable_xor, force_xor, init_coins, init_has_dc, plush_min_hour);
    write_obs_priv_mask(states[i], pt_watch_req, noise_std, drop_p, obs + i * OBS_DIM, priv + i * PRIV_DIM, act_mask + i * MASK_DIM);
}

__global__ void k_get_obs(
    EnvState* states, int N, int pt_watch_req, float noise_std, float drop_p,
    float* obs, float* priv, uint8_t* act_mask
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    write_obs_priv_mask(states[i], pt_watch_req, noise_std, drop_p, obs + i * OBS_DIM, priv + i * PRIV_DIM, act_mask + i * MASK_DIM);
}

// Percent of power missing (0..15) at this frame to reach 6 AM with POWER_RESERVE left at the winners' usual 0.31 % a second
static constexpr float POWER_RESERVE = 6.0f, POWER_PER_FRAME = 0.31f / 60.0f;
__device__ __forceinline__ float power_short(int frame, float power) {
    return fminf(fmaxf((float)(NIGHT_FRAMES - frame) * POWER_PER_FRAME + POWER_RESERVE - power / 100.0f, 0.0f), 15.0f);
}

__global__ void k_step(
    EnvState* states, int N, const int64_t* actions,
    int frame_skip, int unlocked, int enable_xor, int force_xor, int auto_reset,
    int init_coins, int init_has_dc, int pt_spawn_delay, int pt_watch_req, int pt_auto_cam6, int plush_min_hour, int mouse_travel_frames,
    float shaping_w, float noise_std, float drop_p,
    float* obs, float* priv, uint8_t* act_mask,
    float* rewards, uint8_t* dones, uint8_t* won_out,
    int32_t* death_out, float* surv_out, float* pwr_out, int32_t* landed_out, uint8_t* busy_out
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= N) return;
    EnvState& s = states[i];
    const int64_t* a = actions + i * 10;
    s.landed = -1;
    if (s.death_cause == -2) s.death_cause = -1;

    int prev_f = s.frame;
    float prev_pwr = s.power;
    float sh = 0.0f;
    for (int sub = 0; sub < frame_skip; ++sub) {
        sh += tick_one_frame(s, a, sub == 0, unlocked, pt_spawn_delay, pt_watch_req, pt_auto_cam6, mouse_travel_frames);
    }

    float rew = (float)(s.frame - prev_f) / (float)FPS;
    // Power efficiency term (-0.18 per 1% power spent + 0.5/pct win bonus) prevents 60 Hz door/AC power-cliff drift
    // and preserves ~40% power budget required for 50/50-50/70 GMB duty cycles (max -18 vs +370 clear!).
    float pwr_used_pct = fmaxf(0.0f, (prev_pwr - s.power) / 100.0f);
    rew -= 0.18f * pwr_used_pct;
    if (s.done) {
        if (s.won) rew += 100.0f + 0.5f * (s.power / 100.0f);
        else rew -= 50.0f;
    }
    // A potential: what it takes away it gives back when the shortage shrinks or the night is lost, so only a win on the last
    // drop really costs something. It puts the price of a percent next to the action that spent it.
    if (s.power_k > 0.0f) rew += s.power_k * (power_short(prev_f, prev_pwr) - ((s.done && !s.won) ? 0.0f : power_short(s.frame, s.power)));
    if (shaping_w != 0.0f) rew += shaping_w * sh;

    rewards[i] = rew;
    dones[i] = s.done;
    won_out[i] = s.won;
    death_out[i] = s.death_cause;
    surv_out[i] = (float)s.frame / (float)FPS;
    pwr_out[i] = fminf(fmaxf(s.power / 100.0f, 0.0f), 100.0f);
    landed_out[i] = s.landed;               // controller state, not privileged: what the bridge also knows
    busy_out[i] = (s.mouse_cd > 0 || s.mouse_pend >= 0) ? 1 : 0;

    if (auto_reset && s.done) reset_one(s, enable_xor, force_xor, init_coins, init_has_dc, plush_min_hour);
    write_obs_priv_mask(s, pt_watch_req, noise_std, drop_p, obs + i * OBS_DIM, priv + i * PRIV_DIM, act_mask + i * MASK_DIM);
}

// Whole nights put aside and taken up again (train/bank.py): row rows[j] <-> slot slots[j]. A night taken up keeps the row's own
// random numbers and AI levels: it goes on differently from here, and as hard as the row plays.
__global__ void k_bank(EnvState* states, EnvState* bank, const int64_t* rows, const int64_t* slots, int n, int load) {
    int j = blockIdx.x * blockDim.x + threadIdx.x;
    if (j >= n) return;
    EnvState& row = states[rows[j]];
    EnvState& put = bank[slots[j]];
    if (!load) { put = row; return; }
    const PCG32 rng = row.rng;
    const EnvState* from = &put;
    int32_t level[NUM_MAIN_CHARS];
    for (int c = 0; c < NUM_MAIN_CHARS; ++c) level[c] = row.ai_base[c];
    row = *from;
    row.rng = rng;
    for (int c = 0; c < NUM_MAIN_CHARS; ++c) { row.ai[c] = level[c]; row.ai_base[c] = level[c]; }
}

// ---- C Export API ----
API int ucn_state_size() { return (int)sizeof(EnvState); }

API void ucn_bank(void* ptr, void* bank, const int64_t* rows, const int64_t* slots, int n, int load, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (n + threads - 1) / threads;
    if (n > 0) k_bank<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, (EnvState*)bank, rows, slots, n, load);
}

API void* ucn_alloc(int N, uint64_t seed) {
    SimHandle* h = new SimHandle();
    h->N = N;
    cudaMalloc(&h->d_states, (size_t)N * sizeof(EnvState));
    cudaMemset(h->d_states, 0, (size_t)N * sizeof(EnvState));
    int threads = 128;
    int blocks = (N + threads - 1) / threads;
    k_init_rng<<<blocks, threads>>>(h->d_states, N, seed);
    cudaDeviceSynchronize();
    return (void*)h;
}

API void ucn_free(void* ptr) {
    if (!ptr) return;
    SimHandle* h = (SimHandle*)ptr;
    cudaFree(h->d_states);
    delete h;
}

API void ucn_set_ai(void* ptr, const int32_t* ai_gpu, const uint8_t* mask_gpu, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_ai<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, ai_gpu, mask_gpu);
}

API void ucn_set_foxy_s4_pen(void* ptr, float v, void* stream) {  // per handle: two envs in one process don't interfere
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_foxy_s4_pen<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_foxy_cost(void* ptr, float v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_foxy_cost<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_foxy_soft(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_foxy_soft<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_xor_min_frame(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_xor_min_f<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_early_clicks(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_early_clicks<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_mask_blind(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_mask_blind<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_cam_static(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_cam_static<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_flip_light(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_flip_light<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_fall_acts(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_fall_acts<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_stir(void* ptr, float v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_stir<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_set_view_rows(void* ptr, float none, float stat, float stat_ptr, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_view_rows<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, none, stat, stat_ptr);
}

API void ucn_set_power_k(void* ptr, float k, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_power_k<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, k);
}

API void ucn_set_lure_share(void* ptr, float share, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_lure_share<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, share);
}

API void ucn_set_plush_share(void* ptr, float share, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_plush_share<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, share);
}

API void ucn_set_mask_pointer(void* ptr, int v, void* stream) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_set_mask_pointer<<<blocks, threads, 0, (cudaStream_t)stream>>>(h->d_states, h->N, v);
}

API void ucn_reset(
    void* ptr, const uint8_t* mask_gpu, int enable_xor, int force_xor,
    int init_coins, int init_has_dc, int pt_watch_req, int plush_min_hour,
    float noise_std, float drop_p, float* obs, float* priv, uint8_t* act_mask, void* stream
) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_reset<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        h->d_states, h->N, mask_gpu, enable_xor, force_xor, init_coins, init_has_dc, pt_watch_req, plush_min_hour,
        noise_std, drop_p, obs, priv, act_mask
    );
}

API void ucn_get_obs(
    void* ptr, int pt_watch_req, float noise_std, float drop_p,
    float* obs, float* priv, uint8_t* act_mask, void* stream
) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_get_obs<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        h->d_states, h->N, pt_watch_req, noise_std, drop_p, obs, priv, act_mask
    );
}

API void ucn_step(
    void* ptr, const int64_t* actions, int frame_skip, int unlocked,
    int enable_xor, int force_xor, int auto_reset,
    int init_coins, int init_has_dc, int pt_spawn_delay, int pt_watch_req, int pt_auto_cam6, int plush_min_hour, int mouse_travel_frames,
    float shaping_w, float noise_std, float drop_p,
    float* obs, float* priv, uint8_t* act_mask,
    float* rewards, uint8_t* dones, uint8_t* won_out,
    int32_t* death_out, float* surv_out, float* pwr_out, int32_t* landed_out, uint8_t* busy_out, void* stream
) {
    SimHandle* h = (SimHandle*)ptr;
    int threads = 128;
    int blocks = (h->N + threads - 1) / threads;
    k_step<<<blocks, threads, 0, (cudaStream_t)stream>>>(
        h->d_states, h->N, actions, frame_skip, unlocked, enable_xor, force_xor, auto_reset,
        init_coins, init_has_dc, pt_spawn_delay, pt_watch_req, pt_auto_cam6, plush_min_hour, mouse_travel_frames,
        shaping_w, noise_std, drop_p, obs, priv, act_mask,
        rewards, dones, won_out, death_out, surv_out, pwr_out, landed_out, busy_out
    );
}
