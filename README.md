# UCNRL

A bot that learns to play *Ultimate Custom Night* with all 50 characters on, from 50/20 up to 50/77 in the *UCN Unlocked* mod. It is trained in a simulator that runs thousands of nights at once on the graphics card, and then plays the real game: it sees the screen, hears the sound, and presses keys and moves the mouse.

## Results

**Real game:** at least one night won at 50/1, 50/5, 50/10, 50/15, 50/20, 50/32, 50/40, 50/45, 50/50, 50/55, 50/60, 50/65, 50/70 and 50/77 without reading the game's state from memory. The current bot won 28 of its 68 nights: 5 of 7 at 50/20, 17 of 32 from 50/50 to 50/70, 4 of 26 at 50/77.

**Simulator,** one network for every level:

| Everyone at AI | 5 | 10 | 20 | 32 | 40 | 45 | 50 | 60 | 70 | 77 |
|---|---|---|---|---|---|---|---|---|---|---|
| Nights won | 95 % | 96 % | 70 % | 90 % | 78 % | 85 % | 66 % | 65 % | 61 % | 54 % |

50/20 is harder than its neighbours because exactly 10,000 points bring out XOR and six more characters.

## How it works

```
screen -> vision network ----+
sound  -> sample matcher ----+-> what the player knows -> policy -> keys and mouse
own keys -> state tracker ---+
```

- **Policy:** an MLP with a 512-unit GRU, 3.2 million weights, 60 decisions a second. It has separate outputs for doors, vents, fan, tools, mask, flashlight, office and monitor, and a small adjustment of its own for every AI level.
- **Training:** it first imitates a scripted player; PPO with a critic that sees the hidden state is there for learning from rewards. The policy itself only ever gets what a player could see, hear or remember. The simulator adds late and missed sights, late sounds and input delay, as in the real game.
- **Vision:** one network (`ucnrl/perception/fused.py`, a ResNet-18 trunk, 27 million weights) reads the characters, the numbers, the coins and the state of the office from a 1280x720 picture.
- **Hearing:** no network. The live sound is compared with the game's own samples, which also tells the side it came from.
- **Live play:** with `--no-memory`, which the network for all levels uses, game memory is read only to start nights, to tell when they end, and to label recordings for training.

## Layout

| Folder | Contents |
|---|---|
| `ucnrl/sim` | The simulator, in CUDA (`cuda_sim.cu`) and in PyTorch (`env.py`), and models of what is seen and heard |
| `ucnrl/agents` | The policy network, the scripted player it learns from (`windows.py`), evaluation |
| `ucnrl/train` | PPO and imitation, curriculum |
| `ucnrl/perception` | Vision and hearing, and how they are trained from recorded nights |
| `ucnrl/bridge` | The real game: capture, input, state tracking, recording, filming |
| `ucnrl/viz` | Viewer for simulated nights |
| `tools/probes` | Experiments on trained networks |
| `tests` | Unit tests |

## Setup

- Python 3.11 or later and an NVIDIA card (developed on an RTX 3080 Ti)
- `pip install -e .[dev]` in an environment with a CUDA build of PyTorch
- The CUDA simulator needs the CUDA toolkit and, on Windows, Visual Studio's compiler: `python -m ucnrl.sim.build_cuda`
- Playing, recording and filming work on Windows only and need `pip install opencv-python scipy soundfile av dxcam comtypes psutil pywin32 torchvision`

To play live you also need your own copy of the game: Steam's, or for AI above 20 *UCN Unlocked* as `unlocked/Ultimate_Custom_Night_Unlocked_v114.exe`. The `.bat` and `.ps1` files expect the Python environment in `.venv` in the project folder.

## Downloads

The trained networks, the data and the sound samples are in a [collection on Hugging Face](https://huggingface.co/collections/jungter/ucnrl-a-bot-for-ultimate-custom-night-6b3813436021dab3b68685ad):

| Repository | Contents |
|---|---|
| [ucnrl-u44](https://huggingface.co/jungter/ucnrl-u44) | The player, one network for every level |
| [ucnrl-fused-v1](https://huggingface.co/jungter/ucnrl-fused-v1) | The vision network |
| [ucnrl-sounds](https://huggingface.co/datasets/jungter/ucnrl-sounds) | The game's samples that the hearing compares with |
| [ucnrl-vision](https://huggingface.co/datasets/jungter/ucnrl-vision) | Labelled pictures for training the vision network |
| [ucnrl-recordings](https://huggingface.co/datasets/jungter/ucnrl-recordings) | 764 recorded nights: video, sound, game state, inputs |

The first three are what the bot needs to play, about 190 MB. In the project folder:

```
pip install -U huggingface_hub
hf download jungter/ucnrl-u44 u44.pt --local-dir checkpoints/live
hf download jungter/ucnrl-fused-v1 fused_v1.pt --local-dir checkpoints/live
hf download jungter/ucnrl-sounds --repo-type dataset --include "*.wav" --local-dir decomp/ucn_1033/sounds
```

## Use

Run these in the project folder.

**Film yourself:** `film_ucn.bat` records every night you play, from the character screen to the end, as one MP4 each in `recordings/my_nights`. It sends no input.

**Let the bot play:**

```
python -m ucnrl.bridge.film --bot --unlocked --ai 77 --nights 3
```

It takes over mouse and keyboard; F8 or switching to another window stops it. `--until-win` goes on until a night is won and keeps only that film.

**Test a policy in the simulator:**

```
python tools/probes/copy_eval.py checkpoints/live/NAME.pt --levels 20 45 77 --nights 1024
```

**Record nights and train the vision network on them:**

```
python -m ucnrl.bridge.collect --unlocked --ai 20 --nights 10 --ckpt checkpoints/live/NAME.pt --out recordings/session1
python -m ucnrl.perception.fused extract recordings/session1 --out recordings/fused
python -m ucnrl.perception.fused train --name NAME --data recordings/fused
```

**Run the tests:** `python -m pytest`

---

A fan project, not affiliated with Scott Cawthon or the authors of UCN Unlocked.
