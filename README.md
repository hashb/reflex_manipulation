# reflex_manipulation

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

Everything below ran on a 4-core cloud CPU with no GPU, so it is early-training only.

* **Data:** 600 scripted episodes, 580 successful (the expert succeeds 96.7% of the
  time). In 51% of episodes the cube is moved while the arm reaches for it. Each
  episode is 6 s: 30 micro-turns and 300 actions.
* **Training:** the `tiny` model (2.9M params). It ran about 1,000 of a planned 2,500
  steps at batch 8 before CPU training was stopped. Held-out flow-matching loss
  (EMA weights) fell from 1.87 at step 100 to 0.040 at step 1000 and was still
  dropping.
* **Open loop**, held-out demos, step 1000, RTC prefix of 3:
  * mean joint error 0.012 rad (90th percentile 0.024 rad), about 1 cm at the fingertip;
  * mean gripper error 0.03.
* **Closed loop**, step 1000, 20 episodes, 60 ms simulated latency, RTC:
  * success 5%: 1 of 4 undisturbed episodes, 0 of 16 disturbed;
  * chunk switches are smooth: the mean joint jump at a switch (0.016 rad) matches a
    normal 20 ms step (0.015 rad).
* **Typical failure:** the arm reaches the right area, closes the gripper about 1–2 cm
  off the cube, and does not re-approach after the cube is moved.
* **Async runtime** (`run_ur5e.py --backend sim`, CPU): p50 inference latency per
  micro-turn is 70 ms (observe + 4 denoising steps). That is well inside the
  200 ms turn.

The step-1000 model fits the demos but is not yet a working closed-loop policy. Next
on a GPU: train the full 2,500+ steps (or longer, with more episodes). Then run
`scripts/eval_latency_sweep.py` (RTC and naive at delays 0–5, paired seeds) to measure how much
RTC helps under latency. That comparison has not been run yet.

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
