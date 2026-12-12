"""Run a Reflex checkpoint in real time on the simulated or the real UR5e.

Simulated robot, wall-clock real time (tests the full async + RTC path with real inference latency):
    python scripts/run_ur5e.py --ckpt runs/sim_tiny/last.pt --backend sim --episodes 5

Real robot. Do a dry run first: it reads state and cameras and runs the model, but sends no motion.
    python scripts/run_ur5e.py --ckpt runs/real/last.pt --backend ur5e --host 192.168.1.10 \
        --front-cam 0 --wrist-cam 1 --gripper --dry-run
then drop --dry-run, keep --max-joint-vel low, and keep a hand on the e-stop.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reflex.policy import ReflexPolicy  # noqa: E402
from reflex.robot.safety import SafetyConfig, SafetyFilter  # noqa: E402
from reflex.runtime import AsyncRunner  # noqa: E402


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--backend", default="sim", choices=["sim", "ur5e"])
    p.add_argument("--instruction", default="pick up the red cube")
    p.add_argument("--duration", type=float, default=6.0)
    p.add_argument("--episodes", type=int, default=1)
    p.add_argument("--device", default="auto")
    p.add_argument("--no-rtc", action="store_true", help="ignore committed actions (naive async chunking)")
    p.add_argument("--max-joint-vel", type=float, default=0.8, help="rad/s clamp in the safety filter")
    p.add_argument("--z-min", type=float, default=0.02, help="lowest allowed fingertip height in the base frame")
    p.add_argument("--tcp-offset", type=float, default=0.13, help="flange to fingertip distance [m]")
    # real robot
    p.add_argument("--host", default=None)
    p.add_argument("--front-cam", default=None, help="OpenCV index/URL of the scene camera")
    p.add_argument("--wrist-cam", default=None, help="OpenCV index/URL of the wrist camera")
    p.add_argument("--gripper", action="store_true", help="use a Robotiq gripper via the URCap socket")
    p.add_argument("--home", type=float, nargs=6, default=None, help="joint pose to moveJ to before starting")
    p.add_argument("--dry-run", action="store_true", help="run everything but never send motion commands")
    p.add_argument("--log", default=None, help="save commanded actions / stats to this .npz")
    from reflex.envs import add_sim_args, sim_config_from_args

    add_sim_args(p)  # physics backend for --backend sim
    a = p.parse_args()

    policy = ReflexPolicy(a.ckpt, device=a.device)
    cfg = policy.cfg
    safety = SafetyFilter(SafetyConfig(max_joint_vel=a.max_joint_vel, tcp_offset=a.tcp_offset,
                                       workspace_min=(-0.9, -0.9, a.z_min)), cfg.control_hz)

    if a.backend == "sim":
        from reflex.robot.interface import SimRobot

        robot = SimRobot(cfg.image_size, cfg.cameras, control_hz=cfg.control_hz, sim=sim_config_from_args(a))
        safety.cfg.tcp_offset = 0.125  # flange -> fingertip of the sim gripper
        safety.cfg.workspace_min = (-0.9, -0.9, 0.0)
    else:
        from reflex.robot.ur5e_rtde import OpenCVCamera, RobotiqGripper, UR5eRTDE

        assert a.host, "--host is required for the real robot"
        cams = {}
        for name, src in (("front", a.front_cam), ("wrist", a.wrist_cam)):
            if name in cfg.cameras:
                assert src is not None, f"model expects a '{name}' camera; pass --{name}-cam"
                cams[name] = OpenCVCamera(int(src) if str(src).isdigit() else src)
        gripper = RobotiqGripper(a.host) if a.gripper else None
        robot = UR5eRTDE(a.host, cams, gripper, control_hz=cfg.control_hz, dry_run=a.dry_run)
        if not a.dry_run:
            ans = input(f"About to stream joint targets to {a.host} at {cfg.control_hz:.0f} Hz "
                        f"(max {a.max_joint_vel} rad/s). E-stop in reach? Type 'yes': ")
            if ans.strip() != "yes":
                return
        if a.home is not None and not a.dry_run:
            robot.start()
            robot.move_to(np.array(a.home))

    log_actions, summaries = [], []
    for ep in range(a.episodes):
        runner = AsyncRunner(policy, robot, safety, rtc=not a.no_rtc)
        acts = []
        stats = runner.run(a.instruction, a.duration, on_step=lambda t, act: acts.append(act))
        lat = np.array(stats.latencies_ms) if stats.latencies_ms else np.zeros(1)
        summ = {
            "episode": ep, "turns": stats.turns, "overruns": stats.overruns, "skipped_denoise": stats.skipped_denoise,
            "latency_ms_p50": float(np.percentile(lat, 50)), "latency_ms_p95": float(np.percentile(lat, 95)),
            "rtc_delay_steps_mean": float(np.mean(stats.delays)), "safety_interventions": dict(safety.interventions),
        }
        if a.backend == "sim":
            summ["success"] = robot.success()
        print(json.dumps(summ), flush=True)
        summaries.append(summ)
        log_actions.append(np.array(acts))
    if a.backend == "sim" and a.episodes > 1:
        print("sim success rate:", np.mean([s["success"] for s in summaries]))
    if a.log:
        np.savez(a.log, actions=np.array(log_actions, dtype=object), summaries=json.dumps(summaries))


if __name__ == "__main__":
    main()
