"""Analytic UR5e forward kinematics (official DH parameters), used by the safety filter."""
from __future__ import annotations

import numpy as np

# Universal Robots UR5e DH parameters (meters / radians)
UR5E_D = np.array([0.1625, 0.0, 0.0, 0.1333, 0.0997, 0.0996])
UR5E_A = np.array([0.0, -0.425, -0.3922, 0.0, 0.0, 0.0])
UR5E_ALPHA = np.array([np.pi / 2, 0.0, 0.0, np.pi / 2, -np.pi / 2, 0.0])

# Controller joint limits. Elbow is physically limited to +-pi; the rest to +-2pi.
UR5E_Q_MIN = np.array([-2 * np.pi, -2 * np.pi, -np.pi, -2 * np.pi, -2 * np.pi, -2 * np.pi])
UR5E_Q_MAX = -UR5E_Q_MIN


def _dh(a, alpha, d, theta):
    ct, st, ca, sa = np.cos(theta), np.sin(theta), np.cos(alpha), np.sin(alpha)
    return np.array([[ct, -st * ca, st * sa, a * ct], [st, ct * ca, -ct * sa, a * st], [0, sa, ca, d], [0, 0, 0, 1]])


def ur5e_fk(q: np.ndarray, tcp_offset: float = 0.0) -> np.ndarray:
    """4x4 pose of the tool flange (plus `tcp_offset` along tool z) in the robot base frame
    (the frame the UR controller reports TCP poses in)."""
    T = np.eye(4)
    for i in range(6):
        T = T @ _dh(UR5E_A[i], UR5E_ALPHA[i], UR5E_D[i], q[i])
    if tcp_offset:
        T = T @ np.array([[1, 0, 0, 0], [0, 1, 0, 0], [0, 0, 1, tcp_offset], [0, 0, 0, 1]])
    return T
