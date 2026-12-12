"""Command filter applied to every action before it reaches a robot."""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

from .kinematics import UR5E_Q_MAX, UR5E_Q_MIN, ur5e_fk


@dataclass
class SafetyConfig:
    max_joint_vel: float = 0.8  # rad/s per joint (UR5e max is ~3.14; keep it slow for first tests)
    # Allowed TCP box in the robot base frame (meters). Adjust to your table.
    workspace_min: tuple[float, float, float] = (-0.9, -0.9, 0.02)
    workspace_max: tuple[float, float, float] = (0.9, 0.9, 0.9)
    tcp_offset: float = 0.13  # flange -> fingertip distance along tool z (Robotiq 2F-85 ~ 0.15)
    q_min: np.ndarray = field(default_factory=lambda: UR5E_Q_MIN + 0.05)
    q_max: np.ndarray = field(default_factory=lambda: UR5E_Q_MAX - 0.05)


class SafetyFilter:
    """Clamps joint limits and per-step joint speed, and holds position if the commanded
    TCP would leave the workspace box. Counts every intervention."""

    def __init__(self, cfg: SafetyConfig, control_hz: float):
        self.cfg = cfg
        self.dt = 1.0 / control_hz
        self.last = None
        self.interventions = {"joint_limit": 0, "speed": 0, "workspace": 0}

    def reset(self, q_now: np.ndarray) -> None:
        self.last = np.asarray(q_now, np.float64).copy()

    def __call__(self, action: np.ndarray) -> np.ndarray:
        a = np.asarray(action, np.float64).copy()
        q = a[:6]
        qc = np.clip(q, self.cfg.q_min, self.cfg.q_max)
        if not np.allclose(qc, q):
            self.interventions["joint_limit"] += 1
        step = self.cfg.max_joint_vel * self.dt
        dq = qc - self.last
        if np.abs(dq).max() > step:
            self.interventions["speed"] += 1
            qc = self.last + np.clip(dq, -step, step)
        p = ur5e_fk(qc, self.cfg.tcp_offset)[:3, 3]
        if np.any(p < self.cfg.workspace_min) or np.any(p > self.cfg.workspace_max):
            self.interventions["workspace"] += 1
            qc = self.last.copy()
        self.last = qc
        a[:6] = qc
        if len(a) > 6:
            a[6] = float(np.clip(a[6], 0.0, 1.0))
        return a
