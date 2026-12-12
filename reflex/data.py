"""Episode storage and batching.

One episode = one .npz file:
    img_<cam>    uint8   (T, H, W, 3)   one frame per micro-turn
    state        float32 (T, S)         proprio at each micro-turn
    actions      float32 (N, A)         actions at control rate, N >= T * steps_per_turn
    instruction  str
Turn k's observation is taken at control step k * steps_per_turn; its target chunk is
actions[k*spt : k*spt + chunk] (padded by repeating the last action = "hold").
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

from .config import ReflexConfig
from .model import text_to_ids


def save_episode(path, images: dict[str, np.ndarray], state, actions, instruction: str, **meta) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    arrays = {f"img_{c}": np.asarray(v, dtype=np.uint8) for c, v in images.items()}
    np.savez_compressed(
        path,
        state=np.asarray(state, np.float32),
        actions=np.asarray(actions, np.float32),
        instruction=np.array(instruction),
        **arrays,
        **{f"meta_{k}": np.asarray(v) for k, v in meta.items()},
    )


def load_episode(path) -> dict:
    with np.load(path, allow_pickle=False) as z:
        ep = {
            "images": {k[4:]: z[k] for k in z.files if k.startswith("img_")},
            "state": z["state"],
            "actions": z["actions"],
            "instruction": str(z["instruction"]),
        }
        ep["meta"] = {k[5:]: z[k] for k in z.files if k.startswith("meta_")}
    return ep


class Normalizer:
    """Per-dimension standardization for states and actions."""

    def __init__(self, stats: dict[str, np.ndarray]):
        self.stats = {k: np.asarray(v, np.float32) for k, v in stats.items()}

    @classmethod
    def fit(cls, episodes: list[dict]) -> "Normalizer":
        s = np.concatenate([e["state"] for e in episodes])
        a = np.concatenate([e["actions"] for e in episodes])
        return cls({
            "state_mean": s.mean(0), "state_std": np.maximum(s.std(0), 1e-3),
            "action_mean": a.mean(0), "action_std": np.maximum(a.std(0), 1e-3),
        })

    def norm_state(self, x):
        return (x - self.stats["state_mean"]) / self.stats["state_std"]

    def norm_action(self, x):
        return (x - self.stats["action_mean"]) / self.stats["action_std"]

    def denorm_action(self, x):
        return x * self.stats["action_std"] + self.stats["action_mean"]

    def state_dict(self) -> dict:
        return {k: v.tolist() for k, v in self.stats.items()}


def episode_chunks(actions: np.ndarray, n_turns: int, spt: int, chunk: int) -> np.ndarray:
    """(N, A) control-rate actions -> (T, chunk, A) per-turn target chunks."""
    idx = np.arange(n_turns)[:, None] * spt + np.arange(chunk)[None, :]
    return actions[np.minimum(idx, len(actions) - 1)]


def random_shift(frames: np.ndarray, pad: int, rng: np.random.Generator) -> np.ndarray:
    """DrQ-style random translation, independently per frame. frames (N, H, W, 3)."""
    if pad <= 0:
        return frames
    N, H, W, _ = frames.shape
    padded = np.pad(frames, ((0, 0), (pad, pad), (pad, pad), (0, 0)), mode="edge")
    dx, dy = rng.integers(0, 2 * pad + 1, N), rng.integers(0, 2 * pad + 1, N)
    return np.stack([padded[i, dy[i] : dy[i] + H, dx[i] : dx[i] + W] for i in range(N)])


def random_shift_torch(frames: torch.Tensor, pad: int, gen: torch.Generator | None = None) -> torch.Tensor:
    """Same augmentation as random_shift, on the frames' device. frames (N, 3, H, W) uint8."""
    if pad <= 0 or frames.numel() == 0:
        return frames
    N, C, H, W = frames.shape
    padded = torch.nn.functional.pad(frames.float(), (pad, pad, pad, pad), mode="replicate").to(frames.dtype)
    dx = torch.randint(0, 2 * pad + 1, (N,), device="cpu", generator=gen).to(frames.device)
    dy = torch.randint(0, 2 * pad + 1, (N,), device="cpu", generator=gen).to(frames.device)
    ys = (dy[:, None] + torch.arange(H, device=frames.device))[:, :, None]   # (N, H, 1)
    xs = (dx[:, None] + torch.arange(W, device=frames.device))[:, None, :]   # (N, 1, W)
    n = torch.arange(N, device=frames.device)[:, None, None]
    return padded.permute(0, 2, 3, 1)[n, ys, xs].permute(0, 3, 1, 2).contiguous()


def _map(b: dict, fn) -> dict:
    return {k: ({c: fn(v) for c, v in x.items()} if isinstance(x, dict) else fn(x)) if k != "_shift" else x
            for k, x in b.items()}


def to_device(b: dict, device) -> dict:
    """Move a host batch to `device` (non-blocking from pinned memory) and apply any deferred
    on-device augmentation. Call it from the thread that will use the batch."""
    b = dict(b)
    shift = b.pop("_shift", None)
    out = _map(b, lambda t: t.to(device, non_blocking=t.is_pinned()))
    if shift is not None:
        pad, seed = shift
        gen = torch.Generator().manual_seed(seed)
        for c, v in out["images"].items():
            out["images"][c] = random_shift_torch(v.flatten(0, 1), pad, gen).view_as(v)
    return out


class EpisodeDataset:
    def __init__(self, paths: list[Path], cfg: ReflexConfig, normalizer: Normalizer | None = None):
        self.cfg = cfg
        self.episodes = [load_episode(p) for p in paths]
        for e in self.episodes:
            missing = set(cfg.cameras) - set(e["images"])
            assert not missing, f"episode lacks cameras {missing}"
            assert e["images"][cfg.cameras[0]].shape[1] == cfg.image_size, "image size mismatch with config"
        self.norm = normalizer or Normalizer.fit(self.episodes)

    def __len__(self) -> int:
        return len(self.episodes)

    def batch(self, idx: list[int], rng: np.random.Generator, max_turns: int | None = None,
              shift: int = 4, device="cpu", shift_on_device: bool = False, pin: bool = False) -> dict:
        """shift_on_device: skip the CPU augmentation and apply the same random shift after the
        transfer (fast on a GPU). pin: page-locked host buffers + non_blocking copies (CUDA).
        device=None returns the host batch; finish it with to_device() on the consuming thread."""
        cfg = self.cfg
        cpu_shift = 0 if shift_on_device else shift
        eps = [self.episodes[i] for i in idx]
        spans = []
        for e in eps:
            T = len(e["state"])
            L = T if max_turns is None else min(T, max_turns)
            start = 0 if L == T else int(rng.integers(0, T - L + 1))
            spans.append((start, L))
        Tm = max(L for _, L in spans)
        B = len(eps)
        state = np.zeros((B, Tm, cfg.state_dim), np.float32)
        actions = np.zeros((B, Tm, cfg.chunk, cfg.action_dim), np.float32)
        valid = np.zeros((B, Tm), bool)
        images = {c: np.zeros((B, Tm, 3, cfg.image_size, cfg.image_size), np.uint8) for c in cfg.cameras}
        text = torch.stack([text_to_ids(e["instruction"], cfg.max_text) for e in eps])
        for b, (e, (s, L)) in enumerate(zip(eps, spans)):
            T = len(e["state"])
            ch = episode_chunks(e["actions"], T, cfg.steps_per_turn, cfg.chunk)[s : s + L]
            state[b, :L] = self.norm.norm_state(e["state"][s : s + L])
            actions[b, :L] = self.norm.norm_action(ch)
            valid[b, :L] = True
            for c in cfg.cameras:
                fr = random_shift(e["images"][c][s : s + L], cpu_shift, rng)
                images[c][b, :L] = fr.transpose(0, 3, 1, 2)
        out = {"text_ids": text, "state": torch.from_numpy(state), "actions": torch.from_numpy(actions),
               "valid": torch.from_numpy(valid), "images": {c: torch.from_numpy(v) for c, v in images.items()}}
        if pin:
            out = _map(out, lambda t: t.pin_memory())
        if shift_on_device and shift > 0:
            out["_shift"] = (shift, int(rng.integers(0, 2**31)))
        return to_device(out, device) if device is not None else out
