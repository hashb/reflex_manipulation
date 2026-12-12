"""Train Reflex on a directory of episodes.

    python -m reflex.train --data data/sim_pick --out runs/sim_tiny --preset tiny --steps 4000
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import time
from pathlib import Path

import numpy as np
import torch

from .config import make_config
from .data import EpisodeDataset, Normalizer
from .model import Reflex
from .utils import autocast, pick_device


def save_checkpoint(path, model, ema, cfg, norm: Normalizer, step: int, extra: dict | None = None) -> None:
    torch.save({
        "cfg": cfg.to_dict(),
        "stats": norm.state_dict(),
        "model": model.state_dict(),
        "ema": ema.state_dict() if ema is not None else None,
        "step": step,
        **(extra or {}),
    }, path)


def flop_params(model: Reflex) -> int:
    """Trainable non-embedding parameters (what the 6*N*D compute estimate counts)."""
    skip = ("text_emb", "img_pos", "act_pos", "type_emb")
    return sum(p.numel() for n, p in model.named_parameters() if p.requires_grad and not n.startswith(skip))


@torch.no_grad()
def ema_update(ema: torch.nn.Module, model: torch.nn.Module, decay: float) -> None:
    for pe, pm in zip(ema.parameters(), model.parameters()):
        pe.lerp_(pm, 1 - decay)


def main(argv=None):
    p = argparse.ArgumentParser()
    p.add_argument("--data", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--preset", default="tiny")
    p.add_argument("--steps", type=int, default=4000)
    p.add_argument("--flops", type=float, default=None,
                   help="train to this compute budget instead of --steps (6 * non-embedding params * tokens)")
    p.add_argument("--batch", type=int, default=8, help="episodes per batch")
    p.add_argument("--max-turns", type=int, default=None, help="crop long episodes to this many turns")
    p.add_argument("--lr", type=float, default=3e-4)
    p.add_argument("--wd", type=float, default=0.05)
    p.add_argument("--warmup", type=int, default=200)
    p.add_argument("--ema", type=float, default=0.999)
    p.add_argument("--val-frac", type=float, default=0.05)
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "flex"],
                   help="sdpa: dense mask (works everywhere); flex: block-sparse FlexAttention (CUDA only)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--set", nargs="*", default=[], help="config overrides, e.g. --set window_turns=8 chunk=16")
    a = p.parse_args(argv)

    if a.threads:
        torch.set_num_threads(a.threads)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)
    overrides = {}
    for kv in a.set:
        k, v = kv.split("=", 1)
        overrides[k] = json.loads(v) if v[:1] in "0123456789-[{tf" or v in ("true", "false") else v
    cfg = make_config(a.preset, **overrides)

    paths = sorted(Path(a.data).glob("*.npz"))
    assert paths, f"no episodes in {a.data}"
    perm = rng.permutation(len(paths))
    n_val = max(1, int(len(paths) * a.val_frac))
    train_ds = EpisodeDataset([paths[i] for i in perm[n_val:]], cfg)
    val_ds = EpisodeDataset([paths[i] for i in perm[:n_val]], cfg, normalizer=train_ds.norm)
    print(f"{len(train_ds)} train / {len(val_ds)} val episodes")

    dev = pick_device(a.device)
    use_cuda = dev.type == "cuda"
    use_flex = a.attn == "flex"
    assert not use_flex or use_cuda, "FlexAttention needs CUDA; use --attn sdpa"
    if use_cuda:
        torch.backends.cuda.matmul.allow_tf32 = True
    print(f"device: {dev}")
    model = Reflex(cfg).to(dev)
    ema = copy.deepcopy(model).eval().requires_grad_(False)
    print(f"Reflex params: {model.num_params() / 1e6:.2f}M trainable")
    n_flop_params = flop_params(model)
    tokens_per_step = a.batch * (cfg.max_text + cfg.tokens_per_turn * int(np.mean(
        [min(len(e["state"]), a.max_turns or 10**9) for e in train_ds.episodes])))
    if a.flops:
        a.steps = max(1, math.ceil(a.flops / (6 * n_flop_params * tokens_per_step)))
        print(f"compute budget {a.flops:.3g} FLOPs -> {a.steps} steps")
    decay, no_decay = [], []
    for n, prm in model.named_parameters():
        if prm.requires_grad:
            (decay if prm.ndim >= 2 and "emb" not in n and "pos" not in n else no_decay).append(prm)
    opt = torch.optim.AdamW([{"params": decay, "weight_decay": a.wd}, {"params": no_decay, "weight_decay": 0.0}],
                            lr=a.lr, betas=(0.9, 0.95), fused=use_cuda)
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / a.warmup) * 0.5 * (1 + math.cos(math.pi * min(1.0, s / a.steps))))

    out = Path(a.out)
    out.mkdir(parents=True, exist_ok=True)
    (out / "config.json").write_text(json.dumps(cfg.to_dict(), indent=2))
    log = open(out / "log.jsonl", "a")

    t0, losses, tokens = time.time(), [], 0
    for step in range(1, a.steps + 1):
        model.train()
        idx = rng.integers(0, len(train_ds), a.batch).tolist()
        batch = train_ds.batch(idx, rng, max_turns=a.max_turns, device=dev)
        with autocast(dev):
            loss, _ = model.loss(batch, use_flex=use_flex)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_update(ema, model, min(a.ema, (1 + step) / (10 + step)))
        losses.append(loss.item())
        tokens += batch["valid"].numel() * cfg.tokens_per_turn + a.batch * cfg.max_text

        if step % a.log_every == 0 or step == a.steps:
            ema.eval()
            with torch.no_grad(), autocast(dev):
                vb = val_ds.batch(list(range(min(len(val_ds), 16))), np.random.default_rng(0), shift=0, device=dev)
                torch.manual_seed(1234)
                vloss, _ = ema.loss(vb, use_flex=use_flex)
            rec = {"step": step, "loss": float(np.mean(losses)), "val_loss_ema": vloss.item(), "grad_norm": gn.item(),
                   "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1),
                   "tokens": tokens, "flops": 6.0 * n_flop_params * tokens, "params": n_flop_params}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            losses = []
        if step % a.save_every == 0 or step == a.steps:
            save_checkpoint(out / "last.pt", model, ema, cfg, train_ds.norm, step)
    print(f"done in {time.time() - t0:.0f}s -> {out / 'last.pt'}")


if __name__ == "__main__":
    main()
