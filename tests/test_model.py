"""The streaming (rolling KV cache) path must reproduce the full-episode training pass exactly."""
import torch

from reflex.config import make_config
from reflex.model import Reflex, stream_layout, stream_mask, text_to_ids


def _inputs(cfg, B, T, seed=0):
    g = torch.Generator().manual_seed(seed)
    text = torch.stack([text_to_ids("pick up the red cube", cfg.max_text)] * B)
    state = torch.randn(B, T, cfg.state_dim, generator=g)
    images = {c: torch.randint(0, 256, (B, T, 3, cfg.image_size, cfg.image_size), generator=g, dtype=torch.uint8)
              for c in cfg.cameras}
    x_t = torch.randn(B, T, cfg.chunk, cfg.action_dim, generator=g)
    tau = torch.rand(B, T, 1, generator=g).expand(B, T, cfg.chunk).clone()
    tau[:, :, :3] = 1.0  # an RTC prefix
    return text, state, images, x_t, tau


def test_streaming_matches_training_pass():
    torch.manual_seed(0)
    cfg = make_config("tiny", window_turns=3, d_model=64, n_heads=4, n_kv_heads=2, mlp_hidden=128, n_layers=4)
    model = Reflex(cfg).eval()
    torch.nn.init.normal_(model.head.weight, std=0.1)  # head starts at zero; make the output informative
    T = 8  # > window * 2 so the rolling cache evicts and the receptive field spans more than the window
    text, state, images, x_t, tau = _inputs(cfg, 1, T)
    with torch.no_grad():
        full = model.velocity(text, state, images, x_t, tau)
    cache = model.stream_start(text)
    for k in range(T):
        model.stream_observe(cache, state[:, k], {c: im[:, k] for c, im in images.items()})
        ctx, rope = model.stream_context(cache)
        v = model.stream_velocity(ctx, rope, x_t[0, k], tau[0, k])
        torch.testing.assert_close(v, full[0, k], atol=2e-5, rtol=1e-4)


def test_mask_rules():
    cfg = make_config("tiny", window_turns=2)
    lay = stream_layout(cfg, 4)
    m = stream_mask(lay["kind"], lay["turn"], cfg.window_turns)
    Lt, tpt, O = cfg.max_text, cfg.tokens_per_turn, cfg.obs_tokens
    obs = lambda k: Lt + k * tpt  # first obs token of turn k
    act = lambda k: Lt + k * tpt + O  # first action token of turn k
    assert not m[:Lt, Lt:].any()  # text sees only text
    assert m[obs(3), obs(2)] and not m[obs(3), obs(1)]  # sliding window of 2 turns
    assert not m[obs(2), obs(3)]  # causal
    assert not m[obs(2), act(2)] and not m[act(3), act(2)]  # no one sees other turns' actions
    assert m[act(2), act(2) + 5] and m[act(2), obs(1)]


def test_loss_backward():
    cfg = make_config("tiny", d_model=64, n_heads=4, n_kv_heads=2, mlp_hidden=128, n_layers=2)
    model = Reflex(cfg)
    text, state, images, _, _ = _inputs(cfg, 2, 5)
    batch = dict(text_ids=text, state=state, images=images,
                 actions=torch.randn(2, 5, cfg.chunk, cfg.action_dim), valid=torch.ones(2, 5, dtype=torch.bool))
    loss, _ = model.loss(batch)
    loss.backward()
    assert torch.isfinite(loss)
    assert model.head.weight.grad.abs().sum() > 0


def test_random_shift_torch_matches_numpy_semantics():
    import numpy as np
    import torch
    from reflex.data import random_shift_torch

    g = torch.Generator().manual_seed(0)
    fr = torch.randint(0, 255, (5, 3, 12, 12), dtype=torch.uint8)
    out = random_shift_torch(fr, 2, g)
    assert out.shape == fr.shape and out.dtype == torch.uint8
    # each output frame is a crop of the edge-padded input
    padded = np.pad(fr.permute(0, 2, 3, 1).numpy(), ((0, 0), (2, 2), (2, 2), (0, 0)), mode="edge")
    o = out.permute(0, 2, 3, 1).numpy()
    for i in range(5):
        assert any(np.array_equal(padded[i, dy:dy + 12, dx:dx + 12], o[i]) for dy in range(5) for dx in range(5))
