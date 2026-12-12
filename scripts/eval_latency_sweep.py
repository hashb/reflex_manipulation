"""RTC vs naive chunk switching under simulated inference latency, swept over delays.

Runs the closed-loop sim eval from `eval_sim.py` for every (mode, delay) pair on the
same held-out episode seeds (paired comparison), in parallel worker processes, and
writes a JSON with per-episode results plus a Markdown results table.

    python scripts/eval_latency_sweep.py --ckpt runs/sim_tiny/last.pt --episodes 100 \
        --delays 0 1 2 3 4 5 6 --workers 4 --out runs/latency_sweep

Latency `d` is in 50 Hz control steps (20 ms each). At d = 0 the two modes are the
same algorithm, so it is run once and reported as the shared baseline.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from reflex.envs import add_sim_args, sim_config_from_args  # noqa: E402

_W: dict = {}


def _init(ckpt: str, device: str, threads: int, sim) -> None:
    import torch

    torch.set_num_threads(threads)
    from reflex.envs import make_env
    from reflex.envs.ur5e_sim import EnvConfig
    from reflex.policy import ReflexPolicy

    pol = ReflexPolicy(ckpt, device=device)
    _W["env"] = make_env(EnvConfig(image_size=pol.cfg.image_size, cameras=pol.cfg.cameras), sim)
    _W["policy"] = pol


def _job(args):
    mode, delay, seed = args
    from reflex.policy import ReflexPolicy
    from scripts.eval_sim import run

    # Fresh sampling noise per (seed) so both modes see identical denoising noise on the same episode.
    pol: ReflexPolicy = _W["policy"]
    import torch

    pol.gen = torch.Generator(device="cpu").manual_seed(seed)
    r = run(pol, _W["env"], seed, delay, mode)
    return {"mode": mode, "delay": delay, "seed": seed, **r}


def wilson(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = k / n
    den = 1 + z * z / n
    c = (p + z * z / (2 * n)) / den
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return (c - h, c + h)


def summarize(rows: list[dict]) -> dict:
    s = np.array([r["success"] for r in rows], bool)
    dist = np.array([r["disturbed"] for r in rows], bool)
    tts = [r["time_to_success"] for r in rows if r["time_to_success"] is not None]
    lo, hi = wilson(int(s.sum()), len(s))
    return {
        "n": len(rows),
        "success": float(s.mean()), "success_ci95": [lo, hi],
        "success_disturbed": float(s[dist].mean()) if dist.any() else None,
        "success_undisturbed": float(s[~dist].mean()) if (~dist).any() else None,
        "n_disturbed": int(dist.sum()),
        "time_to_success_s": float(np.mean(tts)) if tts else None,
        "switch_jump_rad": float(np.mean([r["switch_jump"] for r in rows])),
        "switch_jump_max_rad": float(np.mean([r["switch_jump_max"] for r in rows])),
        "step_delta_rad": float(np.mean([r["step_delta"] for r in rows])),
        "jerk_rms": float(np.mean([r["jerk_rms"] for r in rows])),
    }


def table(summary: dict, delays: list[int], turn_ms: float, step_ms: float) -> str:
    def f(x, p=3):
        return "n/a" if x is None else f"{x:.{p}f}"

    lines = [
        "| latency | mode | success (95% CI) | disturbed / undisturbed | mean switch jump (rad) | worst switch jump per ep (rad) | RMS jerk (rad/s³) |",
        "|---|---|---|---|---|---|---|",
    ]
    for d in delays:
        for mode in (["shared"] if d == 0 else ["naive", "rtc"]):
            r = summary[f"{mode}_d{d}"]
            lo, hi = r["success_ci95"]
            lines.append(
                f"| {d} steps ({d * step_ms:.0f} ms) | {'d=0 (both)' if mode == 'shared' else mode.upper() if mode == 'rtc' else 'naive'} "
                f"| {r['success']:.0%} ({lo:.0%}–{hi:.0%}) | {f(r['success_disturbed'], 2)} / {f(r['success_undisturbed'], 2)} "
                f"| {r['switch_jump_rad']:.4f} | {r['switch_jump_max_rad']:.4f} | {r['jerk_rms']:.1f} |")
    return "\n".join(lines)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--ckpt", required=True)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--delays", type=int, nargs="+", default=[0, 1, 2, 3, 4, 5])
    p.add_argument("--modes", nargs="+", default=["naive", "rtc"])
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--threads", type=int, default=1, help="torch threads per worker")
    p.add_argument("--device", default="cpu")
    p.add_argument("--out", default="runs/latency_sweep")
    add_sim_args(p)
    a = p.parse_args()

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    jobs = []
    for d in a.delays:
        for mode in (["naive"] if d == 0 else a.modes):  # d=0: naive == rtc (empty prefix)
            jobs += [(mode, d, ep) for ep in range(a.episodes)]
    t0 = time.time()
    rows = []
    with ProcessPoolExecutor(a.workers, initializer=_init, initargs=(a.ckpt, a.device, a.threads, sim_config_from_args(a))) as ex:
        for i, r in enumerate(ex.map(_job, jobs, chunksize=4)):
            rows.append(r)
            if (i + 1) % 50 == 0:
                print(f"{i + 1}/{len(jobs)} episodes, {time.time() - t0:.0f}s", flush=True)

    from reflex.config import ReflexConfig
    import torch

    cfg = ReflexConfig.from_dict(torch.load(a.ckpt, map_location="cpu", weights_only=False)["cfg"])
    summary = {"sim": a.sim}
    for d in a.delays:
        for mode in (["naive"] if d == 0 else a.modes):
            key = f"{'shared' if d == 0 else mode}_d{d}"
            summary[key] = summarize([r for r in rows if r["mode"] == mode and r["delay"] == d])
    # Paired comparison on identical seeds: how often RTC succeeds where naive fails and vice versa.
    for d in a.delays:
        if d == 0 or not {"naive", "rtc"} <= set(a.modes):
            continue
        nv = {r["seed"]: r["success"] for r in rows if r["mode"] == "naive" and r["delay"] == d}
        rt = {r["seed"]: r["success"] for r in rows if r["mode"] == "rtc" and r["delay"] == d}
        summary[f"paired_d{d}"] = {"rtc_only": sum(rt[s] and not nv[s] for s in nv),
                                   "naive_only": sum(nv[s] and not rt[s] for s in nv)}
    md = table(summary, a.delays, cfg.turn_s * 1000, 1000 / cfg.control_hz)
    (out / "episodes.json").write_text(json.dumps(rows, indent=1, default=float))
    (out / "summary.json").write_text(json.dumps({"ckpt": a.ckpt, "episodes": a.episodes, **summary}, indent=2))
    (out / "table.md").write_text(md + "\n")
    print(md)
    print(json.dumps({k: v for k, v in summary.items() if k.startswith("paired")}))
    print(f"done in {time.time() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    main()
