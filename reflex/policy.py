"""Load a trained checkpoint and run it one micro-turn at a time with a rolling KV cache."""
from __future__ import annotations

import numpy as np
import torch

from .config import ReflexConfig
from .data import Normalizer
from .model import Reflex, text_to_ids
from .utils import pick_device


def _resize(img: np.ndarray, size: int) -> np.ndarray:
    if img.shape[0] == size and img.shape[1] == size:
        return img
    from PIL import Image

    h, w = img.shape[:2]
    s = min(h, w)  # center crop to square, then resize
    img = img[(h - s) // 2 : (h - s) // 2 + s, (w - s) // 2 : (w - s) // 2 + s]
    return np.asarray(Image.fromarray(img).resize((size, size), Image.BILINEAR))


class ReflexPolicy:
    def __init__(self, ckpt_path: str, device: str = "auto", use_ema: bool = True, denoise_steps: int | None = None,
                 seed: int = 0):
        ck = torch.load(ckpt_path, map_location="cpu", weights_only=False)
        self.cfg = ReflexConfig.from_dict(ck["cfg"])
        self.device = pick_device(device)
        self.model = Reflex(self.cfg)
        state = ck["ema"] if use_ema and ck.get("ema") is not None else ck["model"]
        self.model.load_state_dict(state)
        self.model.to(self.device).eval()
        self.norm = Normalizer(ck["stats"])
        self.denoise_steps = denoise_steps or self.cfg.denoise_steps
        self.gen = torch.Generator(device="cpu").manual_seed(seed)
        self.cache = None

    @property
    def steps_per_turn(self) -> int:
        return self.cfg.steps_per_turn

    def reset(self, instruction: str) -> None:
        ids = text_to_ids(instruction, self.cfg.max_text)[None].to(self.device)
        self.cache = self.model.stream_start(ids)

    def _obs_tensors(self, state: np.ndarray, images: dict[str, np.ndarray]):
        s = torch.from_numpy(self.norm.norm_state(np.asarray(state, np.float32)))[None].to(self.device)
        ims = {}
        for c in self.cfg.cameras:
            im = _resize(np.asarray(images[c], np.uint8), self.cfg.image_size)
            ims[c] = torch.from_numpy(np.ascontiguousarray(im.transpose(2, 0, 1)))[None].to(self.device)
        return s, ims

    @torch.no_grad()
    def observe(self, state: np.ndarray, images: dict[str, np.ndarray]) -> None:
        """Add one micro-turn observation to the stream without producing actions."""
        s, ims = self._obs_tensors(state, images)
        self.model.stream_observe(self.cache, s, ims)

    @torch.no_grad()
    def act(self, prefix: np.ndarray | None = None) -> np.ndarray:
        """Denoise a chunk for the latest observation. prefix: (d, A) raw actions already committed for the
        inference-latency window (RTC). Returns (chunk, A) raw actions; chunk[j] is for step j after the obs."""
        p = None
        if prefix is not None and len(prefix):
            p = torch.from_numpy(self.norm.norm_action(np.asarray(prefix, np.float32))).to(self.device)
        noise = torch.randn(self.cfg.chunk, self.cfg.action_dim, generator=self.gen).to(self.device)
        x = self.model.stream_act(self.cache, prefix=p, steps=self.denoise_steps, noise=noise)
        out = self.norm.denorm_action(x.float().cpu().numpy())
        if prefix is not None and len(prefix):
            out[: len(prefix)] = prefix  # exact, not round-tripped through normalization
        return out

    def step(self, state, images, prefix=None) -> np.ndarray:
        self.observe(state, images)
        return self.act(prefix)
