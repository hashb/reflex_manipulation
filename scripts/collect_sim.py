"""Collect scripted UR5e demonstrations in sim (with object disturbances and DART noise).

    python scripts/collect_sim.py --out data/sim_pick --episodes 400 --workers 4
    python scripts/collect_sim.py --out data/sim_pick_steel --episodes 400 --workers 4 --sim steel
"""
from __future__ import annotations

import argparse
import multiprocessing as mp
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reflex.data import save_episode  # noqa: E402
from reflex.config import SimConfig  # noqa: E402
from reflex.envs import add_sim_args, make_env, sim_config_from_args  # noqa: E402
from reflex.envs.ur5e_sim import EnvConfig, ScriptedExpert, UR5eCubeEnv  # noqa: E402

INSTRUCTION = "pick up the red cube"


def disturbance_schedule(rng: np.random.Generator, hz: float) -> list[int]:
    steps = []
    if rng.random() < 0.7:
        steps.append(int(rng.uniform(0.4, 1.6) * hz))
        if rng.random() < 0.25:
            steps.append(steps[0] + int(rng.uniform(0.6, 1.2) * hz))
    return steps


def run_episode(env: UR5eCubeEnv, rng: np.random.Generator, spt: int, record: bool = True,
                noise_std: float | None = None) -> dict:
    env.reset(rng)
    expert = ScriptedExpert(env, rng)
    hz = env.cfg.control_hz
    disturb = disturbance_schedule(rng, hz)
    if noise_std is None:
        noise_std = rng.choice([0.0, 0.01, 0.02])
    ou = np.zeros(6)
    imgs = {c: [] for c in env.cfg.cameras}
    states, actions = [], []
    n_disturbed = 0
    for t in range(env.max_steps):
        if t in disturb and expert.phase in ("approach", "descend"):
            env.place_cube(rng, avoid=env.cube_pose()[0])
            n_disturbed += 1
        if t % spt == 0 and record:
            for c, im in env.render().items():
                imgs[c].append(im)
            states.append(env.get_state())
        a = expert.act()
        actions.append(a)
        ou = 0.9 * ou + np.sqrt(1 - 0.9**2) * rng.normal(0, noise_std, 6)  # DART: perturb execution, not labels
        env.step(np.concatenate([a[:6] + ou, a[6:]]))
    return {
        "images": {c: np.stack(v) for c, v in imgs.items()} if record else None,
        "state": np.stack(states) if record else None,
        "actions": np.stack(actions),
        "success": env.success(),
        "disturbed": n_disturbed,
    }


def worker(args):
    out, seeds, image_size, spt, sim = args
    env = make_env(EnvConfig(image_size=image_size), SimConfig(**sim))
    stats = []
    for seed in seeds:
        ep = run_episode(env, np.random.default_rng(seed), spt)
        stats.append((ep["success"], ep["disturbed"]))
        if ep["success"]:
            save_episode(Path(out) / f"ep_{seed:06d}.npz", ep["images"], ep["state"], ep["actions"], INSTRUCTION,
                         seed=seed, disturbed=ep["disturbed"])
    return stats


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--out", default="data/sim_pick")
    p.add_argument("--episodes", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--image-size", type=int, default=64)
    p.add_argument("--seed-offset", type=int, default=0)
    p.add_argument("--steps-per-turn", type=int, default=10)
    add_sim_args(p)
    a = p.parse_args()
    sim = vars(sim_config_from_args(a))
    seeds = list(range(a.seed_offset, a.seed_offset + a.episodes))
    jobs = [(a.out, seeds[i :: a.workers], a.image_size, a.steps_per_turn, sim) for i in range(a.workers)]
    with mp.get_context("spawn").Pool(a.workers) as pool:
        stats = [s for r in pool.map(worker, jobs) for s in r]
    succ = np.mean([s for s, _ in stats])
    dist = np.mean([d > 0 for _, d in stats])
    print(f"[{a.sim}] collected {len(stats)} episodes, expert success {succ:.1%}, disturbed {dist:.1%} -> {a.out}")


if __name__ == "__main__":
    main()
