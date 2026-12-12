"""IsoFLOP scaling-law workflow (as in the thread / the Delphi blog post):

1. plan:  for each compute budget C, train several model sizes to exactly C FLOPs
2. (run the printed commands, e.g. on a GPU box)
3. fit:   per budget, fit a parabola of final loss vs log(params) and take its minimum;
          then fit power laws  N_opt = k * C^a  and  L_opt = E + A * C^-b  through the minima,
          and report predicted loss at larger budgets (check them with a held-out bigger run).

    python scripts/scaling.py plan --data data/sim_pick --budgets 3e14 1e15 3e15 --out runs/scaling
    python scripts/scaling.py fit --runs runs/scaling --predict 1e16 3e16
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

# (d_model, n_layers, n_heads, n_kv_heads) ladder; mlp_hidden = 8/3 * d rounded to 64
LADDER = [(128, 4, 4, 2), (192, 6, 6, 2), (256, 8, 8, 2), (384, 10, 6, 2), (512, 12, 8, 2), (640, 14, 10, 2),
          (768, 16, 12, 4), (1024, 20, 16, 4), (1024, 24, 16, 4)]


def model_params(d: int, L: int, h: int, kvh: int, cfg_kw: dict | None = None) -> int:
    from reflex.config import make_config
    from reflex.model import Reflex
    from reflex.train import flop_params

    cfg = make_config("tiny", d_model=d, n_layers=L, n_heads=h, n_kv_heads=kvh,
                      mlp_hidden=int(round(8 / 3 * d / 64)) * 64, **(cfg_kw or {}))
    return flop_params(Reflex(cfg))


def plan(a):
    sizes = [(s, model_params(*s)) for s in LADDER]
    print("# model ladder (non-embedding params):", ", ".join(f"d{d}xL{L}={n / 1e6:.1f}M" for (d, L, _, _), n in sizes))
    for C in a.budgets:
        # pick sizes whose token budget is between ~5 and ~200 tokens per parameter
        for (d, L, h, kvh), n in sizes:
            tok = C / (6 * n)
            if not (a.min_tpp <= tok / n <= a.max_tpp):
                continue
            mlp = int(round(8 / 3 * d / 64)) * 64
            out = Path(a.out) / f"C{C:.0e}_d{d}_L{L}"
            print(f"python -m reflex.train --data {a.data} --out {out} --flops {C:.3g} --batch {a.batch} "
                  f"--log-every 200 --save-every 100000 --set d_model={d} n_layers={L} n_heads={h} "
                  f"n_kv_heads={kvh} mlp_hidden={mlp} {' '.join(a.extra)}".rstrip())


def fit(a):
    runs = []
    for log in Path(a.runs).glob("*/log.jsonl"):
        recs = [json.loads(line) for line in log.read_text().splitlines() if line.strip()]
        if recs:
            last = recs[-1]
            runs.append({"name": log.parent.name, "flops": last["flops"], "params": last["params"],
                         "loss": float(np.mean([r["val_loss_ema"] for r in recs[-3:]]))})
    if not runs:
        sys.exit(f"no runs with log.jsonl under {a.runs}")
    # bucket by budget (runs stop within one step of their budget)
    buckets: dict[float, list] = {}
    for r in runs:
        key = float(f"{r['flops']:.1g}")
        buckets.setdefault(key, []).append(r)
    opt = []
    for C, rs in sorted(buckets.items()):
        if len(rs) < 3:
            print(f"C={C:.2g}: only {len(rs)} runs, need >= 3 for a parabola; skipped")
            continue
        x = np.log10([r["params"] for r in rs])
        y = np.array([r["loss"] for r in rs])
        near = np.argsort(np.abs(x - x[np.argmin(y)]))[: a.points]  # a parabola only fits near the minimum
        x, y = x[near], y[near]
        c2, c1, c0 = np.polyfit(x, y, 2)
        if c2 <= 0:
            print(f"C={C:.2g}: loss vs size is not convex (minimum outside the grid?); skipped")
            continue
        xs = -c1 / (2 * c2)
        n_opt, l_opt = 10**xs, c0 - c1**2 / (4 * c2)
        opt.append((C, n_opt, l_opt))
        print(f"C={C:.2g}: N_opt={n_opt / 1e6:.2f}M  L_opt={l_opt:.4f}  ({len(rs)} runs)")
    if len(opt) < 2:
        sys.exit("need minima for at least 2 budgets to fit power laws")
    C, N, Lo = map(np.array, zip(*opt))
    a_exp, log_k = np.polyfit(np.log(C), np.log(N), 1)
    # L = E + A C^-b : grid-search E (must be below the best observed loss), linear fit for A, b
    best = None
    for E in np.linspace(0, Lo.min() * 0.999, 400):
        b_neg, log_A = np.polyfit(np.log(C), np.log(Lo - E), 1)
        res = np.sum((E + np.exp(log_A) * C**b_neg - Lo) ** 2)
        if best is None or res < best[0]:
            best = (res, E, np.exp(log_A), -b_neg)
    _, E, A, b = best
    print(f"\nN_opt(C) = {np.exp(log_k):.3g} * C^{a_exp:.3f}")
    print(f"L_opt(C) = {E:.4f} + {A:.3g} * C^-{b:.4f}")
    for Cp in a.predict:
        print(f"predict C={Cp:.3g}: N_opt={np.exp(log_k) * Cp**a_exp / 1e6:.1f}M  L={E + A * Cp**-b:.4f}")


def main():
    p = argparse.ArgumentParser()
    sub = p.add_subparsers(dest="cmd", required=True)
    pp = sub.add_parser("plan")
    pp.add_argument("--data", required=True)
    pp.add_argument("--budgets", type=float, nargs="+", required=True)
    pp.add_argument("--out", default="runs/scaling")
    pp.add_argument("--batch", type=int, default=8)
    pp.add_argument("--min-tpp", type=float, default=5.0, help="min tokens per parameter")
    pp.add_argument("--max-tpp", type=float, default=300.0, help="max tokens per parameter")
    pp.add_argument("--extra", nargs="*", default=[], help="extra args appended to each train command")
    pf = sub.add_parser("fit")
    pf.add_argument("--runs", required=True)
    pf.add_argument("--predict", type=float, nargs="*", default=[])
    pf.add_argument("--points", type=int, default=5, help="runs nearest each budget's best run used in its parabola")
    a = p.parse_args()
    plan(a) if a.cmd == "plan" else fit(a)


if __name__ == "__main__":
    main()
