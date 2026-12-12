"""Robot backends share one small interface so the same runner drives sim and hardware."""
from __future__ import annotations

import time
from abc import ABC, abstractmethod

import numpy as np


class Robot(ABC):
    control_hz: float = 50.0

    @abstractmethod
    def start(self) -> None: ...

    @abstractmethod
    def stop(self) -> None: ...

    @abstractmethod
    def get_state(self) -> np.ndarray:
        """(7,) six joint positions [rad] + gripper opening in [0, 1] (1 = open)."""

    @abstractmethod
    def get_images(self) -> dict[str, np.ndarray]:
        """Latest RGB frame per camera, uint8 (H, W, 3)."""

    @abstractmethod
    def command(self, action: np.ndarray) -> None:
        """Send one control-rate target: six joint positions + gripper command (0 open, 1 closed). Non-blocking."""

    def wait_for_next_tick(self) -> None:
        """Sleep until the next control period (wall clock)."""
        period = 1.0 / self.control_hz
        now = time.perf_counter()
        if not hasattr(self, "_next_tick") or self._next_tick < now - period:
            self._next_tick = now
        self._next_tick += period
        time.sleep(max(0.0, self._next_tick - time.perf_counter()))


class SimRobot(Robot):
    """The simulated UR5e (MuJoCo or Steel, see SimConfig), stepped in wall-clock real time, so the async
    runner can be tested without hardware."""

    def __init__(self, image_size: int = 64, cameras=("front", "wrist"), seed: int = 0, disturb: bool = True,
                 control_hz: float = 50.0, sim=None):
        from ..envs import make_env
        from ..envs.ur5e_sim import EnvConfig

        self.env = make_env(EnvConfig(image_size=image_size, cameras=tuple(cameras), control_hz=control_hz), sim)
        self.control_hz = control_hz
        self.rng = np.random.default_rng(seed)
        self.disturb = disturb
        self._disturb_at: list[int] = []
        self._target = None

    def start(self) -> None:
        from scripts.collect_sim import disturbance_schedule

        self.env.reset(self.rng)
        self._disturb_at = disturbance_schedule(self.rng, self.control_hz) if self.disturb else []
        self._target = np.concatenate([self.env.q, [0.0]])

    def stop(self) -> None:
        pass

    def get_state(self) -> np.ndarray:
        return self.env.get_state()

    def get_images(self) -> dict[str, np.ndarray]:
        return self.env.render()

    def command(self, action: np.ndarray) -> None:
        self._target = np.asarray(action, np.float64)

    def wait_for_next_tick(self) -> None:
        if self.env.t in self._disturb_at and not self.env.cube_grasped():
            self.env.place_cube(self.rng, avoid=self.env.cube_pose()[0])
        self.env.step(self._target)  # physics advances one control period...
        super().wait_for_next_tick()  # ...and we keep it in step with the wall clock

    def success(self) -> bool:
        return self.env.success()
