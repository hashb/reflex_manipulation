from __future__ import annotations

import os
from dataclasses import asdict, dataclass, field


@dataclass
class ReflexConfig:
    # --- timing -----------------------------------------------------------
    control_hz: float = 50.0  # action rate; RoPE positions are in control ticks
    turn_s: float = 0.2  # micro-turn length: one observation every turn_s
    chunk: int = 16  # action tokens predicted per micro-turn (must be >= steps_per_turn + max_delay)
    max_delay: int = 5  # largest RTC prefix (in control steps) sampled during training
    window_turns: int = 10  # observations each token can see (= rolling KV cache length)

    # --- inputs / outputs ----------------------------------------------------
    action_dim: int = 7  # 6 UR5e joint targets + gripper
    state_dim: int = 7  # 6 joint positions + gripper opening
    cameras: tuple[str, ...] = ("front", "wrist")
    image_size: int = 64
    vision: str = "conv"  # "conv" (trained from scratch) or "dinov2" (frozen DINOv2-S/14)
    patch_grid: int = 4  # image tokens per camera = patch_grid**2
    max_text: int = 24  # byte-level instruction tokens

    # --- transformer -----------------------------------------------------------
    d_model: int = 256
    n_layers: int = 6
    n_heads: int = 8
    n_kv_heads: int = 2
    mlp_hidden: int = 704  # SwiGLU hidden (~ 8/3 * d_model, rounded)
    rope_base: float = 10000.0
    dropout: float = 0.0

    # --- flow matching --------------------------------------------------------------
    denoise_steps: int = 4

    @property
    def steps_per_turn(self) -> int:
        return int(round(self.control_hz * self.turn_s))

    @property
    def obs_tokens(self) -> int:
        return 1 + len(self.cameras) * self.patch_grid**2

    @property
    def tokens_per_turn(self) -> int:
        return self.obs_tokens + self.chunk

    def validate(self) -> None:
        assert self.chunk >= self.steps_per_turn + self.max_delay, "chunk must cover a turn plus the RTC prefix"
        assert self.d_model % self.n_heads == 0 and self.n_heads % self.n_kv_heads == 0
        assert (self.d_model // self.n_heads) % 2 == 0

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, d: dict) -> "ReflexConfig":
        d = dict(d)
        if "cameras" in d:
            d["cameras"] = tuple(d["cameras"])
        return cls(**{k: v for k, v in d.items() if k in cls.__dataclass_fields__})


PRESETS: dict[str, dict] = {
    # CPU-trainable; what the sim results in the README use.
    "tiny": dict(d_model=192, n_layers=6, n_heads=6, n_kv_heads=2, mlp_hidden=512),
    "small": dict(d_model=384, n_layers=12, n_heads=6, n_kv_heads=2, mlp_hidden=1024),
    # Roughly the shape of the 278M model in the thread (24 GQA/SwiGLU blocks).
    "base": dict(d_model=1024, n_layers=24, n_heads=16, n_kv_heads=4, mlp_hidden=2816, vision="dinov2"),
}


def make_config(preset: str = "tiny", **overrides) -> ReflexConfig:
    cfg = ReflexConfig(**{**PRESETS[preset], **overrides})
    cfg.validate()
    return cfg


SIM_BACKENDS = ("mujoco", "steel")
STEEL_ENGINES = ("auto", "newton", "metal")


@dataclass
class SimConfig:
    """Which physics engine the simulated UR5e uses (data collection, eval, sim runtime).

    backend:      "mujoco" (default) or "steel" (Skild AI's Steel solver; MuJoCo still renders the cameras).
    steel_engine: "auto" picks "metal" (steel_metal, Apple silicon GPU) on an M-series Mac when it is
                  installed, else "newton" (newton.solvers.SolverSteel: CUDA through Warp, or CPU).
    steel_device: Warp device for the newton engine: "auto" (cuda:0 if available, else cpu), "cuda:0", "cpu".
    steel_iterations: Steel solver iterations per substep.

    The environment variables REFLEX_SIM and REFLEX_STEEL_ENGINE override the defaults.
    """

    backend: str = field(default_factory=lambda: os.environ.get("REFLEX_SIM", "mujoco"))
    steel_engine: str = field(default_factory=lambda: os.environ.get("REFLEX_STEEL_ENGINE", "auto"))
    steel_device: str = "auto"
    steel_iterations: int = 12

    def validate(self) -> None:
        if self.backend not in SIM_BACKENDS:
            raise ValueError(f"sim backend must be one of {SIM_BACKENDS}, not {self.backend!r}")
        if self.steel_engine not in STEEL_ENGINES:
            raise ValueError(f"steel engine must be one of {STEEL_ENGINES}, not {self.steel_engine!r}")
