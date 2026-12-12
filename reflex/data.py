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
              shift: int = 4, device="cpu") -> dict:
        cfg = self.cfg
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
                fr = random_shift(e["images"][c][s : s + L], shift, rng)
                images[c][b, :L] = fr.transpose(0, 3, 1, 2)
        to = lambda x: torch.from_numpy(x).to(device)
        return {
            "text_ids": text.to(device),
            "state": to(state),
            "actions": to(actions),
            "valid": to(valid),
            "images": {c: to(v) for c, v in images.items()},
        }
