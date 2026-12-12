"""Train Reflex on a directory of episodes.

    python -m reflex.train --data data/sim_pick --out runs/sim_tiny --preset tiny --steps 4000
"""
from __future__ import annotations

import argparse
import copy
import json
import math
import queue
import threading
import time
from pathlib import Path

import numpy as np
import torch

from .config import make_config
from .data import EpisodeDataset, Normalizer, to_device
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
    p.add_argument("--val-episodes", type=int, default=32, help="held-out episodes scored at each log step")
    p.add_argument("--log-every", type=int, default=50)
    p.add_argument("--save-every", type=int, default=1000)
    p.add_argument("--device", default="auto", help="auto | cuda | mps | cpu")
    p.add_argument("--attn", default="sdpa", choices=["sdpa", "flex"],
                   help="sdpa: dense mask (works everywhere); flex: block-sparse FlexAttention (CUDA only)")
    p.add_argument("--threads", type=int, default=None)
    p.add_argument("--prefetch", type=int, default=None,
                   help="batches built ahead in a background thread (default: 4 on CUDA, 0 elsewhere)")
    p.add_argument("--compile", action="store_true", help="torch.compile the training forward/backward (CUDA)")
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
    if use_cuda:
        print(f"device: {dev} ({torch.cuda.get_device_name(dev)})")
    else:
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

    # On CUDA, batches are assembled on a background thread (numpy releases the GIL for the heavy
    # copies), moved with pinned non-blocking transfers, and augmented on the GPU.
    n_prefetch = a.prefetch if a.prefetch is not None else (4 if use_cuda else 0)

    def make_batch(r, device=dev):
        idx = r.integers(0, len(train_ds), a.batch).tolist()
        return train_ds.batch(idx, r, max_turns=a.max_turns, device=device, shift_on_device=use_cuda, pin=use_cuda)

    if n_prefetch > 0:
        # The worker only builds pinned host batches; all CUDA work stays on the main thread.
        q: queue.Queue = queue.Queue(maxsize=n_prefetch)
        stop = threading.Event()
        loader_rng = np.random.default_rng(a.seed + 1)

        def producer():
            while not stop.is_set():
                b = make_batch(loader_rng, device=None)
                while not stop.is_set():
                    try:
                        q.put(b, timeout=0.5)
                        break
                    except queue.Full:
                        continue

        threading.Thread(target=producer, daemon=True).start()
        next_batch = lambda: to_device(q.get(), dev)
    else:
        stop = None
        next_batch = lambda: make_batch(rng)

    loss_fn = model.loss
    if a.compile:
        loss_fn = torch.compile(model.loss, dynamic=True)

    t0, losses, tokens, best_val = time.time(), [], 0, float("inf")
    for step in range(1, a.steps + 1):
        model.train()
        batch = next_batch()
        with autocast(dev):
            loss, _ = loss_fn(batch, use_flex=use_flex)
        opt.zero_grad(set_to_none=True)
        loss.backward()
        gn = torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
        opt.step()
        sched.step()
        ema_update(ema, model, min(a.ema, (1 + step) / (10 + step)))
        losses.append(loss.detach())
        tokens += batch["valid"].numel() * cfg.tokens_per_turn + a.batch * cfg.max_text

        if step % a.log_every == 0 or step == a.steps:
            ema.eval()
            with torch.no_grad(), autocast(dev):
                vb = val_ds.batch(list(range(min(len(val_ds), a.val_episodes))), np.random.default_rng(0), shift=0,
                                  device=dev)
                torch.manual_seed(1234)
                vloss, _ = ema.loss(vb, use_flex=use_flex)
            rec = {"step": step, "loss": torch.stack(losses).float().mean().item(), "val_loss_ema": vloss.item(), "grad_norm": gn.item(),
                   "lr": sched.get_last_lr()[0], "elapsed_s": round(time.time() - t0, 1),
                   "tokens": tokens, "flops": 6.0 * n_flop_params * tokens, "params": n_flop_params}
            if rec["val_loss_ema"] < best_val:
                best_val = rec["val_loss_ema"]
                save_checkpoint(out / "best.pt", model, ema, cfg, train_ds.norm, step, {"val_loss_ema": best_val})
                rec["best"] = True
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
            losses = []
        if step % a.save_every == 0 or step == a.steps:
            save_checkpoint(out / "last.pt", model, ema, cfg, train_ds.norm, step)
    if stop is not None:
        stop.set()
    print(f"done in {time.time() - t0:.0f}s -> {out / 'last.pt'} (best val_loss_ema {best_val:.4f} -> {out / 'best.pt'})")


if __name__ == "__main__":
    main()
