"""Simulated UR5e environments. Use ``make_env`` to get the backend chosen in ``SimConfig``."""
from __future__ import annotations

from ..config import SimConfig


def make_env(cfg=None, sim: SimConfig | None = None, render: bool = True):
    """Build the UR5e pick env on the configured physics backend (MuJoCo or Steel)."""
    sim = sim or SimConfig()
    sim.validate()
    if sim.backend == "steel":
        from .steel_sim import SteelUR5eCubeEnv

        return SteelUR5eCubeEnv(cfg, render=render, engine=sim.steel_engine, device=sim.steel_device,
                                iterations=sim.steel_iterations)
    from .ur5e_sim import UR5eCubeEnv

    return UR5eCubeEnv(cfg, render=render)


def add_sim_args(parser) -> None:
    """--sim / --steel-engine / --steel-device flags shared by the scripts."""
    d = SimConfig()
    parser.add_argument("--sim", default=d.backend, choices=["mujoco", "steel"], help="physics backend")
    parser.add_argument("--steel-engine", default=d.steel_engine, choices=["auto", "newton", "metal"],
                        help="Steel build: metal (Apple silicon), newton (CUDA or CPU), auto")
    parser.add_argument("--steel-device", default=d.steel_device, help="Warp device for the newton engine")


def sim_config_from_args(args) -> SimConfig:
    return SimConfig(backend=args.sim, steel_engine=args.steel_engine, steel_device=args.steel_device)
