"""MuJoCo UR5e pick task with mid-episode object disturbances.

The task is to pick up a red cube. In most episodes the cube is moved to a new
place while the robot is reaching for it (standing in for a person moving the
object), so a policy only succeeds if it reacts to what it sees.

Action (7,):  six absolute joint position targets [rad] + gripper command in [0, 1]
              (0 = open, 1 = closed). Same convention as the real UR5e driver.
State  (7,):  six measured joint positions [rad] + gripper opening in [0, 1] (1 = open).
"""
from __future__ import annotations

import os
import sys
from dataclasses import dataclass
from pathlib import Path

import numpy as np

if sys.platform.startswith("linux") and not os.environ.get("DISPLAY"):
    os.environ.setdefault("MUJOCO_GL", "egl")  # headless Linux / GPU boxes; macOS uses its native backend
import mujoco  # noqa: E402

SCENE_XML = Path(__file__).with_name("ur5e_scene.xml")
ARM_JOINTS = (
    "shoulder_pan_joint",
    "shoulder_lift_joint",
    "elbow_joint",
    "wrist_1_joint",
    "wrist_2_joint",
    "wrist_3_joint",
)
FINGER_OPEN = 0.045
TABLE_Z = 0.0
CUBE_HALF = 0.02


def down_rotation(yaw: float) -> np.ndarray:
    """Tool frame pointing straight down with the given yaw about world z."""
    c, s = np.cos(yaw), np.sin(yaw)
    x = np.array([c, s, 0.0])
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def rotation_error(R: np.ndarray, R_target: np.ndarray) -> np.ndarray:
    """Axis-angle-ish orientation error (world frame), small-angle accurate."""
    return 0.5 * sum(np.cross(R[:, i], R_target[:, i]) for i in range(3))


def clip_norm(v: np.ndarray, max_norm: float) -> np.ndarray:
    n = np.linalg.norm(v)
    return v if n <= max_norm or n == 0 else v * (max_norm / n)


class Kinematics:
    """Forward kinematics / Jacobians on a scratch MjData (does not touch the sim)."""

    def __init__(self, model: mujoco.MjModel):
        self.m = model
        self.d = mujoco.MjData(model)
        self.qadr = np.array([model.joint(j).qposadr[0] for j in ARM_JOINTS])
        self.dofadr = np.array([model.joint(j).dofadr[0] for j in ARM_JOINTS])
        self.tcp = model.site("tcp").id
        self._jp = np.zeros((3, model.nv))
        self._jr = np.zeros((3, model.nv))

    def fk(self, q: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        return self.d.site_xpos[self.tcp].copy(), self.d.site_xmat[self.tcp].reshape(3, 3).copy()

    def jacobian(self, q: np.ndarray) -> np.ndarray:
        self.d.qpos[self.qadr] = q
        mujoco.mj_kinematics(self.m, self.d)
        mujoco.mj_comPos(self.m, self.d)
        mujoco.mj_jacSite(self.m, self.d, self._jp, self._jr, self.tcp)
        return np.concatenate([self._jp[:, self.dofadr], self._jr[:, self.dofadr]], axis=0)

    def diff_ik_step(self, q, target_pos, target_R, max_lin=np.inf, max_ang=np.inf, damping=0.02):
        pos, R = self.fk(q)
        err = np.concatenate([clip_norm(target_pos - pos, max_lin), clip_norm(rotation_error(R, target_R), max_ang)])
        J = self.jacobian(q)
        dq = J.T @ np.linalg.solve(J @ J.T + damping**2 * np.eye(6), err)
        return q + dq

    def ik(self, q0, target_pos, target_R, iters=300):
        q = np.array(q0, dtype=np.float64)
        for _ in range(iters):
            q = self.diff_ik_step(q, target_pos, target_R, max_lin=0.05, max_ang=0.2)
        return q


@dataclass
class EnvConfig:
    control_hz: float = 50.0
    image_size: int = 64
    cameras: tuple[str, ...] = ("front", "wrist")
    episode_s: float = 6.0
    cube_x: tuple[float, float] = (0.35, 0.65)
    cube_y: tuple[float, float] = (-0.22, 0.22)
    ready_pos: tuple[float, float, float] = (0.45, 0.0, 0.30)


class UR5eCubeEnv:
    def __init__(self, cfg: EnvConfig | None = None, render: bool = True):
        self.cfg = cfg or EnvConfig()
        self.m = mujoco.MjModel.from_xml_path(str(SCENE_XML))
        self.d = mujoco.MjData(self.m)
        self.kin = Kinematics(self.m)
        self.substeps = int(round(1.0 / (self.cfg.control_hz * self.m.opt.timestep)))
        self.qadr = self.kin.qadr
        self.dofadr = self.kin.dofadr
        self.finger_qadr = np.array([self.m.joint(j).qposadr[0] for j in ("finger_left_joint", "finger_right_joint")])
        self.cube_qadr = self.m.joint("cube_joint").qposadr[0]
        self.cube_dofadr = self.m.joint("cube_joint").dofadr[0]
        self.cube_body = self.m.body("cube").id
        self.renderer = mujoco.Renderer(self.m, self.cfg.image_size, self.cfg.image_size) if render else None
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        home = self.d.qpos[self.qadr].copy()
        self.q_ready = self.kin.ik(home, np.array(self.cfg.ready_pos), down_rotation(0.0))
        self.t = 0
        self.max_steps = int(self.cfg.episode_s * self.cfg.control_hz)

    # ------------------------------------------------------------------ state
    @property
    def q(self) -> np.ndarray:
        return self.d.qpos[self.qadr].copy()

    def gripper_opening(self) -> float:
        return float(np.clip(self.d.qpos[self.finger_qadr].mean() / FINGER_OPEN, 0.0, 1.0))

    def get_state(self) -> np.ndarray:
        return np.concatenate([self.q, [self.gripper_opening()]]).astype(np.float32)

    def cube_pose(self) -> tuple[np.ndarray, float]:
        pos = self.d.xpos[self.cube_body].copy()
        R = self.d.xmat[self.cube_body].reshape(3, 3)
        return pos, float(np.arctan2(R[1, 0], R[0, 0]))

    def tcp_pose(self) -> tuple[np.ndarray, np.ndarray]:
        s = self.kin.tcp
        return self.d.site_xpos[s].copy(), self.d.site_xmat[s].reshape(3, 3).copy()

    def render(self) -> dict[str, np.ndarray]:
        out = {}
        for cam in self.cfg.cameras:
            self.renderer.update_scene(self.d, camera=cam)
            out[cam] = self.renderer.render().copy()
        return out

    # --------------------------------------------------------------- control
    def reset(self, rng: np.random.Generator) -> None:
        mujoco.mj_resetDataKeyframe(self.m, self.d, 0)
        q0 = self.q_ready + rng.normal(0, 0.05, 6)
        self.d.qpos[self.qadr] = q0
        self.d.qpos[self.finger_qadr] = FINGER_OPEN
        self.place_cube(rng)
        self.d.ctrl[:6] = q0
        self.d.ctrl[6:8] = FINGER_OPEN
        mujoco.mj_forward(self.m, self.d)
        self.t = 0

    def place_cube(self, rng: np.random.Generator, avoid: np.ndarray | None = None, min_dist: float = 0.1) -> None:
        for _ in range(100):
            xy = np.array([rng.uniform(*self.cfg.cube_x), rng.uniform(*self.cfg.cube_y)])
            if avoid is None or np.linalg.norm(xy - avoid[:2]) >= min_dist:
                break
        yaw = rng.uniform(-np.pi / 4, np.pi / 4)
        a = self.cube_qadr
        self.d.qpos[a : a + 3] = [xy[0], xy[1], TABLE_Z + CUBE_HALF]
        self.d.qpos[a + 3 : a + 7] = [np.cos(yaw / 2), 0, 0, np.sin(yaw / 2)]
        self.d.qvel[self.cube_dofadr : self.cube_dofadr + 6] = 0
        mujoco.mj_forward(self.m, self.d)

    def step(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float64)
        self.d.ctrl[:6] = action[:6]
        self.d.ctrl[6:8] = FINGER_OPEN * (1.0 - np.clip(action[6], 0.0, 1.0))
        for _ in range(self.substeps):
            mujoco.mj_step(self.m, self.d)
        self.t += 1

    def cube_grasped(self) -> bool:
        cube, _ = self.cube_pose()
        tcp, _ = self.tcp_pose()
        return np.linalg.norm(cube - tcp) < 0.03 and self.gripper_opening() < 0.6

    def success(self) -> bool:
        cube, _ = self.cube_pose()
        return bool(cube[2] > TABLE_Z + CUBE_HALF + 0.08 and self.cube_grasped())


class ScriptedExpert:
    """Privileged, closed-loop pick controller. Replans from the true cube pose every
    control step, so it reacts when the cube is moved and regrasps after a drop."""

    def __init__(self, env: UR5eCubeEnv, rng: np.random.Generator):
        self.env = env
        self.rng = rng
        self.reset()

    def reset(self) -> None:
        self.q_cmd = self.env.q.copy()
        self.phase = "approach"
        self.grip = 0.0
        self.anchor = None
        self.phase_t = 0
        self.speed = self.rng.uniform(0.25, 0.4)  # m/s, varied per episode
        self.lift_pos = None
        self.grasp_pos = None

    def _yaw_target(self, cube_yaw: float, R: np.ndarray) -> float:
        cur = np.arctan2(R[1, 0], R[0, 0])
        cands = cube_yaw + np.pi / 2 * np.arange(-4, 5)
        return float(cands[np.argmin(np.abs(np.angle(np.exp(1j * (cands - cur)))))])

    def act(self) -> np.ndarray:
        env, kin = self.env, self.env.kin
        dt = 1.0 / env.cfg.control_hz
        cube, cube_yaw = env.cube_pose()
        _, R = kin.fk(self.q_cmd)
        tcp, R_meas = env.tcp_pose()  # transitions use the measured pose
        yaw = self._yaw_target(cube_yaw, R)
        self.phase_t += 1
        above = cube + np.array([0, 0, 0.10])

        if self.phase == "approach":
            self.grip = 0.0
            target = above
            if np.linalg.norm(tcp[:2] - cube[:2]) > 0.03 and tcp[2] < cube[2] + 0.07:
                target = np.array([tcp[0], tcp[1], cube[2] + 0.10])  # lift clear before traversing
            ang = np.linalg.norm(rotation_error(R_meas, down_rotation(yaw)))
            if np.linalg.norm(tcp - above) < 0.012 and ang < 0.05:
                self._set("descend")
                self.anchor = cube[:2].copy()
        elif self.phase == "descend":
            target = cube.copy()
            if np.linalg.norm(cube[:2] - self.anchor) > 0.015:
                self._set("approach")  # object moved: go back and re-approach
            elif np.linalg.norm(tcp - target) < 0.006:
                self._set("grasp")
                self.grasp_pos = target.copy()
        elif self.phase == "grasp":
            target = self.grasp_pos
            self.grip = 1.0
            if self.phase_t > int(0.35 * env.cfg.control_hz):
                self._set("lift")
                self.lift_pos = self.grasp_pos + np.array([0, 0, 0.18])
        else:  # lift
            target = self.lift_pos
            self.grip = 1.0
            if cube[2] < CUBE_HALF + 0.01 and tcp[2] > cube[2] + 0.05:
                self._set("approach")  # dropped it: regrasp
        self.q_cmd = kin.diff_ik_step(self.q_cmd, target, down_rotation(yaw), max_lin=self.speed * dt, max_ang=2.0 * dt)
        return np.concatenate([self.q_cmd, [self.grip]]).astype(np.float32)

    def _set(self, phase: str) -> None:
        self.phase = phase
        self.phase_t = 0
