# reflex_manipulation

![Reflex tiny policy picking a cube that gets moved mid-reach, simulated UR5e, 60 ms latency with RTC](docs/media/rtc_d3.gif)

*Closed-loop rollouts of the `tiny` model (step 15,000) on the simulated UR5e with 60 ms of
simulated inference latency and RTC. Left: front camera; right: wrist camera. In most episodes
the cube is moved while the arm reaches for it. Full-rate videos: [RTC](docs/media/rtc_d3.mp4),
[naive chunking](docs/media/naive_d3.mp4).*

Reflex is a small **full-duplex action model** for reactive manipulation, tested on a
UR5e. It is modeled on the "towards full-duplex action models in robotics" thread.
The model runs in **micro-turns**: every 200 ms it takes in one new observation and
emits a fresh action chunk, keeping a rolling KV cache instead of re-reading its
history. The idea is that a fast, small model like this handles reaction while a
slower VLM agent plans in the background.

This repo has:

| piece | where |
|---|---|
| model: one rolling stream (text prefix, proprio + image patch tokens, noisy action tokens), GQA + SwiGLU, physical-time RoPE, flow matching, training-time RTC | `reflex/model.py` |
| streaming inference with a rolling KV cache, provably identical to the training pass | `reflex/model.py`, `tests/test_model.py` |
| simulated UR5e (MuJoCo; same joint conventions and base frame as the real arm) with a pick task in which the cube gets moved mid-reach | `reflex/envs/` |
| real-time runtime: control loop + inference thread, RTC prefix sized from measured latency, safety filter | `reflex/runtime.py`, `reflex/robot/safety.py` |
| real UR5e driver (ur_rtde `servoJ`, Robotiq socket gripper, OpenCV cameras) + kinesthetic demo recorder | `reflex/robot/ur5e_rtde.py`, `scripts/record_ur5e.py` |
| isoFLOP scaling-law planning and fitting | `scripts/scaling.py` |

## How it works

**Token stream.** One episode is one sequence:

```
[instruction bytes] [obs_0 | act_0] [obs_1 | act_1] ... [obs_T | act_T]
obs_k = 1 proprio token + 16 patch tokens per camera     (captured at micro-turn k)
act_k = `chunk` noisy action tokens                       (actions for steps k*spt ... k*spt+chunk-1)
```

**Attention.** Text sees text. Observation tokens of turn k see text plus the
observation tokens of the last `W` turns. Action tokens of turn k see the same, plus
the other action tokens of turn k. No token sees another turn's action tokens.

An observation token's keys and values therefore depend only on what came before it.
A sliding-window mask over the whole episode in training computes exactly what a
rolling KV cache computes at inference time. There is no train/inference mismatch,
whole episodes train in one pass, and the receptive field reaches `n_layers × W`
turns back. `tests/test_model.py` checks this equivalence numerically, including
cache eviction. On CUDA you can pass `--attn flex` to use a block-sparse FlexAttention
version of the same mask.

**Positions** are physical time in control ticks: turn k's observation sits at
`k·spt`, and action token j sits at `k·spt + j`.

**Flow matching + RTC.** Action tokens are denoised in 4 steps, and each step reuses
the cached context KV. During training, a random number `d ∈ [0, max_delay]` of
leading action tokens per turn is given clean (flow time 1) and left out of the loss.
At run time those tokens hold the `d` actions the robot will execute while the model
is still thinking (`d` = measured latency, rounded up). The new chunk therefore
continues smoothly from what is already committed. This is training-time real-time
chunking: no inference-time guidance is needed.

**Defaults.** Control runs at 50 Hz with 0.2 s micro-turns (10 control steps per turn).
Chunks are 16 actions, the RTC prefix is at most 5 steps, and the window is 10 turns
(2 s). Actions are six absolute UR5e joint targets plus a gripper command.

## Results (simulated UR5e)

* **Data:** 2,000 scripted MuJoCo episodes, 1,935 kept (the expert succeeds 96.8% of the
  time). In 53% of episodes the cube is moved while the arm reaches for it. Each episode is
  6 s: 30 micro-turns and 300 actions. 1,839 episodes train, 96 are held out.
* **Training:** the `tiny` model (2.9M params) on one NVIDIA L4 (Lightning AI), batch 32,
  `--compile`, bf16, 0.2 s per step. It ran 15,000 steps (about 52 minutes). Held-out
  flow-matching loss (EMA weights) fell to its minimum of 0.0144 at step 7,250, then rose to
  0.025 by step 15,000 while the training loss kept falling to 0.007, so the model starts to
  overfit 1.9k episodes after about 7k steps. `train.py` now also saves `best.pt` by held-out
  loss. Log: [`docs/results/train_log_l4.jsonl`](docs/results/train_log_l4.jsonl).
* **Closed loop**, step 15,000, MuJoCo, RTC vs naive chunk switching under simulated inference
  latency (`scripts/eval_latency_sweep.py`, 50 episodes per row on the same seeds, about half
  disturbed). Data: [`table.md`](docs/results/table.md), [`summary.json`](docs/results/summary.json).

| latency | mode | success (95% CI) | disturbed / undisturbed | mean switch jump (rad) | worst switch jump per ep (rad) | RMS jerk (rad/s³) |
|---|---|---|---|---|---|---|
| 0 steps (0 ms) | d=0 (both) | 90% (79%–96%) | 0.87 / 1.00 | 0.0184 | 0.0600 | 1210.1 |
| 1 step (20 ms) | naive | 90% (79%–96%) | 0.87 / 1.00 | 0.0198 | 0.0766 | 1335.3 |
| 1 step (20 ms) | RTC | 88% (76%–94%) | 0.84 / 1.00 | 0.0098 | 0.0327 | 721.8 |
| 2 steps (40 ms) | naive | 88% (76%–94%) | 0.85 / 1.00 | 0.0217 | 0.0984 | 1546.0 |
| 2 steps (40 ms) | RTC | 90% (79%–96%) | 0.87 / 1.00 | 0.0089 | 0.0277 | 606.7 |
| 3 steps (60 ms) | naive | 92% (81%–97%) | 0.90 / 1.00 | 0.0234 | 0.1201 | 1750.0 |
| 3 steps (60 ms) | RTC | 86% (74%–93%) | 0.84 / 0.92 | 0.0085 | 0.0273 | 608.0 |
| 4 steps (80 ms) | naive | 90% (79%–96%) | 0.87 / 1.00 | 0.0252 | 0.1408 | 1992.8 |
| 4 steps (80 ms) | RTC | 84% (71%–92%) | 0.82 / 0.92 | 0.0086 | 0.0274 | 674.1 |
| 5 steps (100 ms) | naive | 88% (76%–94%) | 0.85 / 1.00 | 0.0271 | 0.1614 | 2224.3 |
| 5 steps (100 ms) | RTC | 78% (65%–87%) | 0.76 / 0.83 | 0.0086 | 0.0260 | 728.2 |

* **What it shows:**
  * The policy works in closed loop: 90% success with no latency, including 87% of episodes
    where the cube is moved mid-reach (the early CPU run at step 1,000 managed 5%).
  * RTC makes chunk switches about 2.5x smoother at every latency: the mean jump at a switch
    stays at 0.009 rad (a normal 20 ms step is also 0.009 rad) and the worst jump per episode
    stays near 0.027 rad. Under naive switching the worst jump grows from 0.08 to 0.16 rad and
    the jerk roughly doubles by 100 ms.
  * Smoother is not yet more successful. Naive holds 88–92% success across 0–100 ms, while
    RTC drops to 86% at 60 ms and 78% at 100 ms. At 100 ms, among paired seeds where only one
    mode succeeded, naive won 9 and RTC 4. The intervals overlap at 50 episodes, so this needs
    more episodes and a non-overfit checkpoint (`best.pt`) before drawing a conclusion.
  * A single run at 60 ms with 30 episodes ([`rtc_d3.json`](docs/results/rtc_d3.json),
    [`naive_d3.json`](docs/results/naive_d3.json)) gave RTC 80% and naive 87%; the videos at
    the top are its first four episodes.
* **Async runtime** (`run_ur5e.py --backend sim`, CPU, from the earlier run): p50 inference
  latency per micro-turn is 70 ms (observe + 4 denoising steps), well inside the 200 ms turn.

## Install

Python ≥ 3.10.

```bash
pip install -e ".[dev]"            # model + MuJoCo sim
pip install -e ".[robot]"          # + ur_rtde and OpenCV, for the real arm
pip install -e ".[dinov2]"         # + transformers, for the frozen DINOv2 image encoder
```

* **GPU box (Linux + CUDA):** install the CUDA build of PyTorch first. `--device auto`
  picks CUDA and trains in bf16. Add `--attn flex` for block-sparse attention (compiled
  FlexAttention). MuJoCo renders headless through EGL; this is set automatically when
  there is no `DISPLAY`.
* **Apple silicon Mac:** `--device auto` picks MPS and runs in fp32. MuJoCo uses the
  native macOS renderer. FlexAttention is CUDA-only, so the Mac uses the dense mask,
  which gives the same math.

## Sim pipeline

Smoke test on a new machine (about 5 minutes; it checks that rendering, training,
streaming, and the async runner all work on your device):

```bash
bash scripts/smoke_test.sh
```

```bash
python scripts/collect_sim.py --out data/sim_pick --episodes 600 --workers 4      # ~3 min on 4 CPU cores
python -m reflex.train --data data/sim_pick --out runs/sim_tiny --preset tiny --steps 2500 --batch 8
python scripts/eval_sim.py --ckpt runs/sim_tiny/last.pt --episodes 50 --delay 3 --mode rtc --video runs/rtc.mp4
python scripts/eval_sim.py --ckpt runs/sim_tiny/last.pt --episodes 50 --delay 3 --mode naive
python scripts/run_ur5e.py --ckpt runs/sim_tiny/last.pt --backend sim --episodes 5   # wall-clock async runtime
```

RTC vs naive chunk switching across simulated inference latencies (same held-out seeds
for every setting; writes `summary.json`, per-episode `episodes.json` and a Markdown
`table.md` with success rate, 95% CI, chunk-switch jump and RMS jerk):

```bash
python scripts/eval_latency_sweep.py --ckpt runs/sim_tiny/last.pt --episodes 100 \
    --delays 0 1 2 3 4 5 --workers 4 --out runs/latency_sweep
```

### Training on a GPU

On CUDA, `reflex.train` assembles batches on a background thread (`--prefetch`, default 4),
copies them from pinned memory, runs the image augmentation on the GPU, and trains in bf16
(fp32 on pre-Ampere cards such as the T4). Add `--compile` to cut step time by about 30% after a
~100 s warm-up. It keeps `last.pt` and `best.pt` (lowest held-out EMA loss). On one L4 the `tiny`
model runs at 0.2 s per step at batch 32.

[`scripts/lightning_train.sh`](scripts/lightning_train.sh) runs the whole thing in a Lightning AI
Studio (see its header for the upload, Studio and machine commands):

```bash
STEPS=8000 BATCH=32 bash scripts/lightning_train.sh
```

### Steel physics backend

The sim can also run on [Steel](https://steel.skild.ai), Skild AI's rigid-body solver.
Pick it with `--sim steel` on `collect_sim.py`, `eval_sim.py` and `run_ur5e.py --backend sim`,
or set `REFLEX_SIM=steel` (the default lives in `SimConfig` in `reflex/config.py`).
Steel runs the physics. MuJoCo still renders the front and wrist cameras and provides IK
for the scripted expert, since Steel has no renderer. Both load the same `ur5e_scene.xml`.

| machine | Steel build (`--steel-engine`) | install |
|---|---|---|
| Linux + NVIDIA GPU | `newton` (Warp, CUDA) | `pip install -e ".[steel]"` |
| Apple silicon Mac | `metal` ([steel-metal](https://github.com/skild-ai/steel-metal), Metal GPU) | build it: `git clone https://github.com/skild-ai/steel-metal && cd steel-metal && swift build -c release --product SteelC && pip install -e ./python` |
| anything else | `newton` on the CPU | `pip install -e ".[steel]"` |

`--steel-engine auto` (the default) uses `metal` when `steel_metal` is importable on an
Apple silicon Mac and `newton` otherwise. `--steel-device cpu` forces Newton onto the CPU.

```bash
python scripts/collect_sim.py --out data/sim_pick_steel --episodes 600 --workers 4 --sim steel
python scripts/eval_sim.py --ckpt runs/sim_tiny/last.pt --episodes 50 --delay 3 --sim steel
```

Neither Steel build reads MuJoCo `<general>` actuators or `gravcomp`, so
`reflex/envs/steel_sim.py` sets the joint drives from the MuJoCo actuator gains and applies
gravity compensation as a feed-forward torque. On 40 seeds the scripted expert succeeds
40/40 in MuJoCo and 38/40 on Steel, so success rates are close but not identical across backends.
Compare policies on the same backend.

Presets are in `reflex/config.py`:

| preset | size | notes |
|---|---|---|
| `tiny` | 2.9M | trains on a CPU |
| `small` | ~20M | |
| `base` | ~276M non-embedding | 24 layers, d=1024, frozen DINOv2; about the size of the model in the thread |

Override any field with, for example, `--set window_turns=20 chunk=20`.

## Testing on the real UR5e

A policy trained only in sim will not transfer to real camera images. The real-arm
path is:

1. **Collect demos.** Kinesthetic teaching in freedrive, recorded straight into the
   same episode format. Move the object during some demos and follow it, so the model
   sees reactive behavior.
   ```bash
   python scripts/record_ur5e.py --host <robot-ip> --front-cam 0 --wrist-cam 1 --gripper --out data/real_pick
   ```
   Your hands will be in the scene camera's view. If that becomes a problem, swap in
   teleoperation (SpaceMouse or a leader arm). Keep the same file format.
2. **Train** on `data/real_pick`. Use `--preset small --set vision=dinov2`, or
   `--preset base` on the GPU box.
3. **Dry run.** This reads state and cameras and runs the model, but sends no motion.
   ```bash
   python scripts/run_ur5e.py --ckpt runs/real/last.pt --backend ur5e --host <robot-ip> \
       --front-cam 0 --wrist-cam 1 --gripper --dry-run
   ```
   Check that the latency p95 is well under one micro-turn (200 ms). It should show
   `overruns: 0`.
4. **Live run.** Start with `--max-joint-vel 0.3`, set `--z-min` to your table height,
   and keep a hand on the e-stop. Every command passes through `SafetyFilter`:
   * joint limits are clamped;
   * per-step joint speed is clamped;
   * the robot holds position if forward kinematics puts the fingertip outside the
     workspace box.

   The driver refuses to stream while the robot is protective-stopped.

The sim's joint angles and world frame equal the real UR5e's joint angles and base
frame (official DH parameters, within 1.5 mm; see `tests/test_robot.py`). Joint targets
therefore mean the same thing in both. The real driver is written against the ur_rtde
and Robotiq URCap socket APIs but **has not been run on hardware yet**.

## Not covered

* **UMI-only pretraining.** The thread pretrains on about 24k hours of HiFi-UMI data.
  That needs an end-effector-pose action space and a UMI data loader, neither of which
  is here.
* **CompleteP / μP** hyperparameter transfer for the scaling grid.
* **Sequence packing** of several episodes per GPU row. The mask already carries the
  per-token metadata a `seq_id` would extend.
* **A background VLM** that conditions the stream. Today the text prefix is a fixed
  instruction.
