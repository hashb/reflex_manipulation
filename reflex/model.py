"""Reflex: a small full-duplex action model.

One rolling token stream per episode:

    [text prefix] [obs_0 | act_0] [obs_1 | act_1] ... [obs_T | act_T]

obs_k  = 1 proprio token + image patch tokens for every camera, captured at micro-turn k
act_k  = `chunk` noisy action tokens (flow matching), the actions from turn k onward

Attention rules (identical in training and in streaming inference):
  * text tokens see only text.
  * observation tokens of turn k see text + observation tokens of turns (k-W, k].
  * action tokens of turn k see text + observation tokens of turns (k-W, k] + the
    other action tokens of turn k. Nobody attends to another turn's action tokens.

Because an observation token's keys/values only depend on what came before it,
a sliding-window mask over the whole episode in training is exactly what a
rolling KV cache of W turns computes at inference time: no train/inference
mismatch, and each episode trains in one forward pass.

Positions use RoPE over physical time, measured in control ticks: observation
tokens of turn k sit at k * steps_per_turn and action token j at that plus j.

Training-time real-time chunking (RTC): for each turn a random number of leading
action tokens is given clean (flow time 1) and excluded from the loss. At
inference those tokens hold the actions already committed for the inference
latency window, so the new chunk continues smoothly from them.
"""
from __future__ import annotations

import math
from dataclasses import dataclass, field

import torch
import torch.nn as nn
import torch.nn.functional as F

from .config import ReflexConfig

TEXT, OBS, ACT = 0, 1, 2


# ----------------------------------------------------------------------------- utils
def text_to_ids(text: str, max_len: int) -> torch.Tensor:
    """Byte-level tokenizer: id = byte + 1, 0 = pad."""
    b = list(text.encode("utf-8"))[:max_len]
    return torch.tensor(b + [-1] * (max_len - len(b)), dtype=torch.long) + 1


def rope_cos_sin(pos: torch.Tensor, head_dim: int, base: float) -> tuple[torch.Tensor, torch.Tensor]:
    inv = 1.0 / (base ** (torch.arange(0, head_dim, 2, device=pos.device, dtype=torch.float32) / head_dim))
    ang = pos.float()[:, None] * inv[None, :]
    return ang.cos(), ang.sin()


def apply_rope(x: torch.Tensor, cos: torch.Tensor, sin: torch.Tensor) -> torch.Tensor:
    # x: (B, H, L, D); cos/sin: (L, D/2)
    x1, x2 = x.float().chunk(2, dim=-1)
    out = torch.cat([x1 * cos - x2 * sin, x1 * sin + x2 * cos], dim=-1)
    return out.type_as(x)


def sinusoidal(t: torch.Tensor, dim: int) -> torch.Tensor:
    half = dim // 2
    freqs = torch.exp(-math.log(1000.0) * torch.arange(half, device=t.device, dtype=torch.float32) / half)
    ang = t.float()[..., None] * freqs * 100.0
    return torch.cat([ang.sin(), ang.cos()], dim=-1)


def stream_layout(cfg: ReflexConfig, n_turns: int, device=None) -> dict[str, torch.Tensor]:
    """Per-token kind / turn index / RoPE position for a text prefix + n_turns micro-turns."""
    spt, O, H, Lt = cfg.steps_per_turn, cfg.obs_tokens, cfg.chunk, cfg.max_text
    turn_kind = torch.cat([torch.full((O,), OBS), torch.full((H,), ACT)])
    turn_off = torch.cat([torch.zeros(O), torch.arange(H, dtype=torch.float32)])
    k = torch.arange(n_turns)
    kind = torch.cat([torch.full((Lt,), TEXT), turn_kind.repeat(n_turns)])
    turn = torch.cat([torch.full((Lt,), -1), k.repeat_interleave(O + H)])
    pos = torch.cat([torch.arange(Lt, dtype=torch.float32) - Lt, (k[:, None] * spt + turn_off[None]).flatten()])
    return {"kind": kind.to(device), "turn": turn.to(device), "pos": pos.to(device)}


def stream_mask(kind: torch.Tensor, turn: torch.Tensor, window: int) -> torch.Tensor:
    """Dense boolean (L, L) mask; True = may attend."""
    qk, kk = kind[:, None], kind[None, :]
    qt, kt = turn[:, None], turn[None, :]
    obs_ok = (kk == OBS) & (kt <= qt) & (kt > qt - window)
    act_ok = (kk == ACT) & (qk == ACT) & (kt == qt)
    return (kk == TEXT) | ((qk != TEXT) & (obs_ok | act_ok))


def flex_block_mask(kind: torch.Tensor, turn: torch.Tensor, window: int):
    """Same rule as stream_mask, as a FlexAttention BlockMask (block-sparse, for GPU training)."""
    from torch.nn.attention.flex_attention import create_block_mask

    def mask_mod(b, h, q, k):
        qk, kk, qt, kt = kind[q], kind[k], turn[q], turn[k]
        obs_ok = (kk == OBS) & (kt <= qt) & (kt > qt - window)
        act_ok = (kk == ACT) & (qk == ACT) & (kt == qt)
        return (kk == TEXT) | ((qk != TEXT) & (obs_ok | act_ok))

    L = kind.shape[0]
    return create_block_mask(mask_mod, B=None, H=None, Q_LEN=L, KV_LEN=L, device=kind.device)


_FLEX = None


def _compiled_flex():
    """flex_attention is only fast when compiled (it falls back to a dense reference otherwise)."""
    global _FLEX
    if _FLEX is None:
        from torch.nn.attention.flex_attention import flex_attention

        _FLEX = torch.compile(flex_attention, dynamic=False)
    return _FLEX


# ----------------------------------------------------------------------- layers
class Attention(nn.Module):
    def __init__(self, cfg: ReflexConfig):
        super().__init__()
        self.h, self.kvh = cfg.n_heads, cfg.n_kv_heads
        self.hd = cfg.d_model // cfg.n_heads
        self.q = nn.Linear(cfg.d_model, self.h * self.hd, bias=False)
        self.kv = nn.Linear(cfg.d_model, 2 * self.kvh * self.hd, bias=False)
        self.o = nn.Linear(self.h * self.hd, cfg.d_model, bias=False)
        self.q_norm = nn.RMSNorm(self.hd)
        self.k_norm = nn.RMSNorm(self.hd)

    def forward(self, x, cos, sin, mask=None, past=None):
        B, L, _ = x.shape
        q = self.q(x).view(B, L, self.h, self.hd).transpose(1, 2)
        k, v = self.kv(x).view(B, L, 2, self.kvh, self.hd).unbind(2)
        k, v = k.transpose(1, 2), v.transpose(1, 2)
        q = apply_rope(self.q_norm(q), cos, sin)
        k = apply_rope(self.k_norm(k), cos, sin)
        new_kv = (k, v)
        if past is not None:
            k = torch.cat([past[0].expand(B, -1, -1, -1), k], dim=2)
            v = torch.cat([past[1].expand(B, -1, -1, -1), v], dim=2)
        if mask is not None and not isinstance(mask, torch.Tensor):  # FlexAttention BlockMask
            out = _compiled_flex()(q, k, v, block_mask=mask, enable_gqa=True)
        else:
            out = F.scaled_dot_product_attention(q, k, v, attn_mask=mask, enable_gqa=True)
        return self.o(out.transpose(1, 2).reshape(B, L, -1)), new_kv


class SwiGLU(nn.Module):
    def __init__(self, d: int, hidden: int):
        super().__init__()
        self.wi = nn.Linear(d, 2 * hidden, bias=False)
        self.wo = nn.Linear(hidden, d, bias=False)

    def forward(self, x):
        a, b = self.wi(x).chunk(2, dim=-1)
        return self.wo(F.silu(a) * b)


class Block(nn.Module):
    def __init__(self, cfg: ReflexConfig):
        super().__init__()
        self.n1 = nn.RMSNorm(cfg.d_model)
        self.attn = Attention(cfg)
        self.n2 = nn.RMSNorm(cfg.d_model)
        self.mlp = SwiGLU(cfg.d_model, cfg.mlp_hidden)
        self.drop = nn.Dropout(cfg.dropout)

    def forward(self, x, cos, sin, mask=None, past=None):
        a, kv = self.attn(self.n1(x), cos, sin, mask=mask, past=past)
        x = x + self.drop(a)
        x = x + self.drop(self.mlp(self.n2(x)))
        return x, kv


# ------------------------------------------------------------------------ vision
class ConvPatchEncoder(nn.Module):
    """Small CNN trained from scratch -> patch_grid x patch_grid tokens."""

    def __init__(self, cfg: ReflexConfig):
        super().__init__()
        d, g = cfg.d_model, cfg.patch_grid
        chans = [3, 32, 64, 128, d]
        layers = []
        for i in range(4):
            layers += [nn.Conv2d(chans[i], chans[i + 1], 3, stride=2, padding=1)]
            if i < 3:
                layers += [nn.GroupNorm(8, chans[i + 1]), nn.GELU()]
        self.net = nn.Sequential(*layers)
        self.pool = nn.AdaptiveAvgPool2d(g)

    def forward(self, img_u8: torch.Tensor) -> torch.Tensor:  # (N, 3, H, W) uint8
        x = img_u8.float() / 127.5 - 1.0
        x = self.pool(self.net(x))
        return x.flatten(2).transpose(1, 2)  # (N, g*g, d)


class DinoPatchEncoder(nn.Module):
    """Frozen DINOv2 ViT-S/14 (Hugging Face `facebook/dinov2-small`) patch features,
    average-pooled to patch_grid x patch_grid and projected to d_model."""

    def __init__(self, cfg: ReflexConfig, name: str = "facebook/dinov2-small", res: int = 224):
        super().__init__()
        from transformers import AutoModel

        self.backbone = AutoModel.from_pretrained(name)
        self.backbone.requires_grad_(False).eval()
        self.res = res
        self.proj = nn.Linear(self.backbone.config.hidden_size, cfg.d_model)
        self.pool = nn.AdaptiveAvgPool2d(cfg.patch_grid)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(1, 3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(1, 3, 1, 1), persistent=False)

    def train(self, mode: bool = True):
        super().train(mode)
        self.backbone.eval()
        return self

    def forward(self, img_u8: torch.Tensor) -> torch.Tensor:
        x = F.interpolate(img_u8.float() / 255.0, size=self.res, mode="bilinear", antialias=True)
        x = (x - self.mean) / self.std
        with torch.no_grad():
            p = self.backbone(pixel_values=x).last_hidden_state[:, 1:]  # drop CLS -> (N, n*n, C)
        n = int(math.isqrt(p.shape[1]))
        p = p[:, -n * n :].transpose(1, 2).reshape(p.shape[0], -1, n, n)  # (skips register tokens if any)
        return self.proj(self.pool(p.float()).flatten(2).transpose(1, 2))


# ------------------------------------------------------------------------- model
@dataclass
class StreamCache:
    """Rolling KV cache for streaming inference."""

    text_kv: list = field(default_factory=list)  # per layer (k, v)
    obs_kv: list = field(default_factory=list)  # list over turns (oldest first) of per-layer (k, v)
    turn: int = 0


class Reflex(nn.Module):
    def __init__(self, cfg: ReflexConfig):
        super().__init__()
        cfg.validate()
        self.cfg = cfg
        d = cfg.d_model
        n_img = len(cfg.cameras) * cfg.patch_grid**2
        self.text_emb = nn.Embedding(257, d)
        self.state_in = nn.Sequential(nn.Linear(cfg.state_dim, d), nn.SiLU(), nn.Linear(d, d))
        self.vision = DinoPatchEncoder(cfg) if cfg.vision == "dinov2" else ConvPatchEncoder(cfg)
        self.img_pos = nn.Parameter(torch.randn(n_img, d) * 0.02)
        self.act_in = nn.Linear(cfg.action_dim, d)
        self.act_mix = nn.Sequential(nn.Linear(2 * d, d), nn.SiLU(), nn.Linear(d, d))
        self.act_pos = nn.Parameter(torch.randn(cfg.chunk, d) * 0.02)
        self.type_emb = nn.Embedding(3, d)
        self.blocks = nn.ModuleList([Block(cfg) for _ in range(cfg.n_layers)])
        self.norm = nn.RMSNorm(d)
        self.head = nn.Linear(d, cfg.action_dim)
        self.apply(self._init)
        nn.init.zeros_(self.head.weight)
        nn.init.zeros_(self.head.bias)
        self._mask_cache: dict = {}

    @staticmethod
    def _init(m):
        if isinstance(m, nn.Linear):
            nn.init.normal_(m.weight, std=0.02)
            if m.bias is not None:
                nn.init.zeros_(m.bias)
        elif isinstance(m, nn.Embedding):
            nn.init.normal_(m.weight, std=0.02)

    def num_params(self, trainable_only: bool = True) -> int:
        return sum(p.numel() for p in self.parameters() if p.requires_grad or not trainable_only)

    # ------------------------------------------------------------- embeddings
    def embed_text(self, ids: torch.Tensor) -> torch.Tensor:  # (B, Lt)
        return self.text_emb(ids) + self.type_emb.weight[TEXT]

    def embed_obs(self, state: torch.Tensor, images: dict[str, torch.Tensor]) -> torch.Tensor:
        """state (B, T, S) normalized; images[cam] (B, T, 3, H, W) uint8 -> (B, T, obs_tokens, d)."""
        B, T, _ = state.shape
        s = self.state_in(state)[:, :, None] + self.type_emb.weight[OBS]
        patches = []
        for cam in self.cfg.cameras:
            im = images[cam]
            patches.append(self.vision(im.flatten(0, 1)).view(B, T, -1, self.cfg.d_model))
        p = torch.cat(patches, dim=2) + self.img_pos + self.type_emb.weight[OBS]
        return torch.cat([s, p], dim=2)

    def embed_actions(self, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """x (B, T, H, A) noisy normalized actions; tau (B, T, H) flow time in [0, 1]."""
        h = torch.cat([self.act_in(x), sinusoidal(tau, self.cfg.d_model)], dim=-1)
        return self.act_mix(h) + self.act_pos + self.type_emb.weight[ACT]

    # ------------------------------------------------------------- training pass
    def _mask(self, n_turns: int, device, use_flex: bool):
        key = (n_turns, str(device), use_flex)
        if key not in self._mask_cache:
            lay = stream_layout(self.cfg, n_turns, device)
            mask = (flex_block_mask if use_flex else stream_mask)(lay["kind"], lay["turn"], self.cfg.window_turns)
            cos, sin = rope_cos_sin(lay["pos"], self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_base)
            self._mask_cache = {key: (mask, cos, sin)}  # keep only the latest
        return self._mask_cache[key]

    def velocity(self, text_ids, state, images, x_t, tau, use_flex: bool = False) -> torch.Tensor:
        """Predict flow velocity for every turn's action tokens in one pass. Returns (B, T, H, A)."""
        cfg = self.cfg
        B, T = state.shape[:2]
        obs = self.embed_obs(state, images)
        act = self.embed_actions(x_t, tau)
        stream = torch.cat([obs, act], dim=2).flatten(1, 2)
        x = torch.cat([self.embed_text(text_ids), stream], dim=1)
        mask, cos, sin = self._mask(T, x.device, use_flex)
        for blk in self.blocks:
            x, _ = blk(x, cos, sin, mask=mask)
        x = x[:, cfg.max_text :].view(B, T, cfg.tokens_per_turn, -1)[:, :, cfg.obs_tokens :]
        return self.head(self.norm(x))

    def loss(self, batch: dict, use_flex: bool = False) -> tuple[torch.Tensor, dict]:
        """batch: text_ids (B, Lt), state (B, T, S), images {cam: (B, T, 3, H, W)}, actions (B, T, H, A),
        valid (B, T) bool. States and actions are already normalized."""
        cfg = self.cfg
        a = batch["actions"]
        B, T, H, _ = a.shape
        dev = a.device
        delay = torch.randint(0, cfg.max_delay + 1, (B, T), device=dev)
        prefix = torch.arange(H, device=dev)[None, None] < delay[..., None]  # (B, T, H)
        tau = torch.sigmoid(torch.randn(B, T, 1, device=dev)).expand(B, T, H)  # logit-normal flow time
        tau = torch.where(prefix, torch.ones_like(tau), tau)
        noise = torch.randn_like(a)
        x_t = tau[..., None] * a + (1 - tau[..., None]) * noise
        v = self.velocity(batch["text_ids"], batch["state"], batch["images"], x_t, tau, use_flex=use_flex)
        w = (batch["valid"][..., None] & ~prefix).float()
        err = ((v.float() - (a - noise)) ** 2).mean(-1)
        loss = (err * w).sum() / w.sum().clamp_min(1)
        return loss, {"loss": loss.detach()}

    # ------------------------------------------------------- streaming inference
    def _rope(self, pos: torch.Tensor):
        return rope_cos_sin(pos, self.cfg.d_model // self.cfg.n_heads, self.cfg.rope_base)

    @torch.no_grad()
    def stream_start(self, text_ids: torch.Tensor) -> StreamCache:
        """text_ids (1, Lt). Encodes the instruction prefix once."""
        x = self.embed_text(text_ids)
        cos, sin = self._rope(torch.arange(self.cfg.max_text, device=x.device, dtype=torch.float32) - self.cfg.max_text)
        cache = StreamCache()
        for blk in self.blocks:
            x, kv = blk(x, cos, sin)
            cache.text_kv.append(kv)
        return cache

    def _context(self, cache: StreamCache, layer: int, turns: list) -> tuple[torch.Tensor, torch.Tensor]:
        ks = [cache.text_kv[layer][0]] + [t[layer][0] for t in turns]
        vs = [cache.text_kv[layer][1]] + [t[layer][1] for t in turns]
        return torch.cat(ks, dim=2), torch.cat(vs, dim=2)

    @torch.no_grad()
    def stream_observe(self, cache: StreamCache, state: torch.Tensor, images: dict[str, torch.Tensor]) -> None:
        """Append one micro-turn observation. state (1, S) normalized, images[cam] (1, 3, H, W) uint8."""
        cfg = self.cfg
        x = self.embed_obs(state[:, None], {c: im[:, None] for c, im in images.items()})[:, 0]
        pos = torch.full((cfg.obs_tokens,), float(cache.turn * cfg.steps_per_turn), device=x.device)
        cos, sin = self._rope(pos)
        prev = cache.obs_kv[-(cfg.window_turns - 1) :] if cfg.window_turns > 1 else []
        new_turn = []
        for i, blk in enumerate(self.blocks):
            x, kv = blk(x, cos, sin, past=self._context(cache, i, prev))
            new_turn.append(kv)
        cache.obs_kv = (prev + [new_turn])[-cfg.window_turns :]
        cache.turn += 1

    def stream_context(self, cache: StreamCache):
        """Per-layer KV the current turn's action tokens attend to, plus their RoPE tables."""
        cfg = self.cfg
        dev = cache.text_kv[0][0].device
        pos = (cache.turn - 1) * cfg.steps_per_turn + torch.arange(cfg.chunk, device=dev, dtype=torch.float32)
        ctx = [self._context(cache, i, cache.obs_kv) for i in range(len(self.blocks))]
        return ctx, self._rope(pos)

    @torch.no_grad()
    def stream_velocity(self, ctx, rope, x: torch.Tensor, tau: torch.Tensor) -> torch.Tensor:
        """x (H, A), tau (H,) -> velocity (H, A) for the latest turn."""
        cos, sin = rope
        h = self.embed_actions(x[None, None], tau[None, None])[:, 0]
        for i, blk in enumerate(self.blocks):
            h, _ = blk(h, cos, sin, past=ctx[i])
        return self.head(self.norm(h))[0]

    @torch.no_grad()
    def stream_act(
        self,
        cache: StreamCache,
        prefix: torch.Tensor | None = None,
        steps: int | None = None,
        noise: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Denoise the action chunk for the latest observation, reusing the cached context KV.
        prefix: (d, A) normalized actions already committed (RTC). Returns (H, A) normalized."""
        cfg = self.cfg
        steps = steps or cfg.denoise_steps
        dev = cache.text_kv[0][0].device
        H, A = cfg.chunk, cfg.action_dim
        d = 0 if prefix is None else prefix.shape[0]
        is_pref = (torch.arange(H, device=dev) < d)[:, None]
        x = torch.randn(H, A, device=dev) if noise is None else noise.clone()
        if d:
            x[:d] = prefix
        ctx, rope = self.stream_context(cache)
        for s in range(steps):
            tau = torch.where(is_pref[:, 0], 1.0, s / steps)
            v = self.stream_velocity(ctx, rope, x, tau)
            x = torch.where(is_pref, x, x + v / steps)
        return x
