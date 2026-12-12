"""Closed-loop evaluation of a Reflex checkpoint on the simulated UR5e.

Inference latency is simulated: the observation for micro-turn k is taken at step
k*spt, the previous chunk keeps executing for `delay` steps, and then the new chunk
takes over. With --mode rtc those `delay` committed actions are fed to the model as
the RTC prefix; with --mode naive the model ignores them (plain async chunking).

    python scripts/eval_sim.py --ckpt runs/sim_tiny/last.pt --episodes 50 --delay 3 --mode rtc
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reflex.envs import add_sim_args, make_env, sim_config_from_args  # noqa: E402
from reflex.envs.ur5e_sim import EnvConfig, UR5eCubeEnv  # noqa: E402
from reflex.policy import ReflexPolicy  # noqa: E402
from scripts.collect_sim import INSTRUCTION, disturbance_schedule  # noqa: E402


def run(policy: ReflexPolicy, env: UR5eCubeEnv, seed: int, delay: int, mode: str, video=None) -> dict:
    rng = np.random.default_rng(10_000 + seed)  # disjoint from training seeds
    env.reset(rng)
    disturb = disturbance_schedule(rng, env.cfg.control_hz)
    spt, H = policy.steps_per_turn, policy.cfg.chunk
    policy.reset(INSTRUCTION)
    active = pending = None  # (chunk, start_step)
    switch_at = None
    jumps, steps_d = [], []
    prev_a = None
    traj = []
    first_success = None
    n_disturbed = 0
    for t in range(env.max_steps):
        if t in disturb and not env.cube_grasped():
            env.place_cube(rng, avoid=env.cube_pose()[0])
            n_disturbed += 1
        if t % spt == 0:
            images = env.render()
            if video is not None:
                video.append(np.concatenate([images[c] for c in env.cfg.cameras], axis=1))
            d = 0 if active is None else delay
            committed = None if active is None else active[0][t - active[1] : t - active[1] + d]
            chunk = policy.step(env.get_state(), images, prefix=committed if mode == "rtc" else None)
            pending, switch_at = (chunk, t), t + d
        if pending is not None and t >= switch_at:
            if active is not None and prev_a is not None:
                jumps.append(np.abs(pending[0][t - pending[1], :6] - prev_a[:6]).max())
            active, pending = pending, None
        a = active[0][min(t - active[1], H - 1)]
        if prev_a is not None and not (jumps and t == switch_at):
            steps_d.append(np.abs(a[:6] - prev_a[:6]).max())
        prev_a = a
        traj.append(a[:6])
        env.step(a)
        if first_success is None and env.success():
            first_success = t / env.cfg.control_hz
    hz = env.cfg.control_hz
    jerk = np.diff(np.asarray(traj), n=3, axis=0) * hz**3  # of the commanded joint targets
    return {"success": bool(env.success()), "disturbed": n_disturbed > 0, "time_to_success": first_success,
            "switch_jump": float(np.mean(jumps)) if jumps else 0.0,
            "switch_jump_max": float(np.max(jumps)) if jumps else 0.0,
            "step_delta": float(np.mean(steps_d)),
            "jerk_rms": float(np.sqrt(np.mean(jerk**2)))}


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=50)
    p.add_argument("--delay", type=int, default=3, help="simulated inference latency in control steps")
    p.add_argument("--mode", default="rtc", choices=["rtc", "naive"])
    p.add_argument("--device", default="auto")
    p.add_argument("--video", default=None, help="write an mp4 of the first few episodes here")
    p.add_argument("--video-episodes", type=int, default=4)
    p.add_argument("--json", default=None)
    add_sim_args(p)
    a = p.parse_args()

    policy = ReflexPolicy(a.ckpt, device=a.device)
    env = make_env(EnvConfig(image_size=policy.cfg.image_size, cameras=policy.cfg.cameras), sim_config_from_args(a))
    frames, results = [], []
    for ep in range(a.episodes):
        vid = [] if a.video and ep < a.video_episodes else None
        r = run(policy, env, ep, a.delay, a.mode, vid)
        results.append(r)
        if vid:
            frames += vid + [np.zeros_like(vid[0])] * 3
        print(f"ep {ep:3d} success={r['success']!s:5} disturbed={r['disturbed']!s:5} "
              f"t={r['time_to_success']} jump={r['switch_jump']:.4f}", flush=True)
    s = np.array([r["success"] for r in results])
    dist = np.array([r["disturbed"] for r in results])
    summary = {
        "ckpt": a.ckpt, "sim": a.sim, "mode": a.mode, "delay_steps": a.delay, "episodes": a.episodes,
        "success": float(s.mean()),
        "success_disturbed": float(s[dist].mean()) if dist.any() else None,
        "success_undisturbed": float(s[~dist].mean()) if (~dist).any() else None,
        "n_disturbed": int(dist.sum()),
        "mean_switch_jump_rad": float(np.mean([r["switch_jump"] for r in results])),
        "mean_step_delta_rad": float(np.mean([r["step_delta"] for r in results])),
        "mean_jerk_rms": float(np.mean([r["jerk_rms"] for r in results])),
    }
    print(json.dumps(summary, indent=2))
    if a.json:
        Path(a.json).parent.mkdir(parents=True, exist_ok=True)
        Path(a.json).write_text(json.dumps(summary, indent=2))
    if a.video and frames:
        import imageio.v2 as imageio

        big = [np.kron(f, np.ones((3, 3, 1), np.uint8)) for f in frames]
        imageio.mimsave(a.video, big, fps=int(1 / policy.cfg.turn_s))
        print("video ->", a.video)


if __name__ == "__main__":
    main()
