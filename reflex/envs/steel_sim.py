"""The UR5e pick task on Skild AI's Steel rigid-body solver.

Steel runs the physics. MuJoCo is kept for what Steel does not do: camera rendering,
kinematics (IK / TCP pose for the scripted expert), and the gravity-compensation
torques of the ``gravcomp`` arm bodies. After every control step the Steel state is
copied into the MuJoCo ``MjData``, so everything that reads the env (``get_state``,
``cube_pose``, ``render``, ``success``, the expert) works unchanged.

Two Steel builds are supported, picked by ``engine``:

* ``"newton"``: ``newton.solvers.SolverSteel`` (``pip install newton``). Runs on NVIDIA
  GPUs through Warp (CUDA) and on the CPU anywhere, including a Mac.
* ``"metal"``: ``steel_metal`` (github.com/skild-ai/steel-metal), Steel ported to Metal
  for Apple silicon. Build it from source, see the README.
* ``"auto"``: ``metal`` on an Apple silicon Mac where ``steel_metal`` is importable,
  otherwise ``newton``.

Both load the same ``ur5e_scene.xml``. Neither reads MuJoCo ``<general>`` actuators or
``gravcomp``, so the joint drives are set here with the MuJoCo gains (kp, kv + joint
damping, force range) and gravity compensation is applied as a feed-forward joint torque.
"""
from __future__ import annotations

import platform
import sys

import numpy as np

from .ur5e_sim import ARM_JOINTS, FINGER_OPEN, SCENE_XML, EnvConfig, UR5eCubeEnv, mujoco

FINGER_JOINTS = ("finger_left_joint", "finger_right_joint")
DRIVEN = ARM_JOINTS + FINGER_JOINTS
CUBE_JOINT = "cube_joint"
ENGINES = ("auto", "newton", "metal")


def _short(name: str) -> str:
    """'ur5e_reflex/worldbody/.../elbow_joint' -> 'elbow_joint'."""
    return name.rsplit("/", 1)[-1]


def _drive_params(m: "mujoco.MjModel") -> dict[str, tuple[float, float, float]]:
    """(kp, kd, force limit) per driven joint, read from the MuJoCo actuators so the two
    backends use the same servo. Joint damping is folded into kd (the drive's velocity
    target is always 0, so damping * qd and kd * (0 - qd) are the same force)."""
    out = {}
    for a in range(m.nu):
        j = m.actuator_trnid[a, 0]
        name = m.joint(j).name
        kp = float(m.actuator_gainprm[a, 0])
        kv = -float(m.actuator_biasprm[a, 2])
        damping = float(m.dof_damping[m.jnt_dofadr[j]])
        flim = float(np.max(np.abs(m.actuator_forcerange[a]))) if m.actuator_forcelimited[a] else 0.0
        out[name] = (kp, kv + damping, flim)
    return out


def resolve_engine(engine: str = "auto") -> str:
    if engine not in ENGINES:
        raise ValueError(f"steel engine must be one of {ENGINES}, not {engine!r}")
    if engine != "auto":
        return engine
    if sys.platform == "darwin" and platform.machine() == "arm64":
        try:
            import steel_metal  # noqa: F401

            return "metal"
        except ImportError:
            pass
    return "newton"


# ----------------------------------------------------------------------------- engines
# An engine holds one Steel world and speaks in MuJoCo terms: joint positions by name,
# the cube pose as (pos, quat wxyz), drive targets and feed-forward torques by joint name.


class _NewtonEngine:
    name = "newton"

    def __init__(self, dt: float, drives: dict, device: str = "auto", iterations: int = 12):
        import warp as wp

        import newton

        wp.config.quiet = True
        if device == "auto":
            device = "cuda:0" if wp.is_cuda_available() else "cpu"
        self.wp, self.newton, self.device, self.dt = wp, newton, device, dt
        b = newton.ModelBuilder()
        newton.solvers.SolverSteel.register_custom_attributes(b)
        # Keeps MuJoCo's collision filtering: parent/child pairs and the scene's <exclude> pairs.
        b.add_mjcf(str(SCENE_XML), parse_cameras=False, parse_sites=False)
        names = [_short(n) for n in b.joint_label]
        self.q_start = {n: b.joint_q_start[i] for i, n in enumerate(names)}
        self.qd_start = {n: b.joint_qd_start[i] for i, n in enumerate(names)}
        for n, (kp, kd, flim) in drives.items():
            d = self.qd_start[n]
            b.joint_target_ke[d] = kp
            b.joint_target_kd[d] = kd
            b.joint_target_mode[d] = int(newton.JointTargetMode.POSITION)
            b.joint_damping[d] = 0.0
            if flim > 0:
                b.joint_effort_limit[d] = flim
        self.model = b.finalize(device=device)
        self.solver = newton.solvers.SolverSteel(self.model, iterations=iterations, enable_joint_limits=True)
        self.pipeline = newton.CollisionPipeline(self.model)
        self.contacts = self.pipeline.contacts()
        self.s0, self.s1 = self.model.state(), self.model.state()
        self.control = self.model.control()
        self._q = np.zeros(self.model.joint_coord_count, np.float32)
        self._qd = np.zeros(self.model.joint_dof_count, np.float32)
        self._target = np.zeros(self.model.joint_dof_count, np.float32)
        self._tau = np.zeros(self.model.joint_dof_count, np.float32)
        self._graph = None

    def set_state(self, q_by_joint: dict, qd_by_joint: dict, cube_pos, cube_quat_wxyz) -> None:
        for n, v in q_by_joint.items():
            self._q[self.q_start[n]] = v
        self._qd[:] = 0.0
        for n, v in qd_by_joint.items():
            self._qd[self.qd_start[n]] = v
        c = self.q_start[CUBE_JOINT]
        w, x, y, z = cube_quat_wxyz
        self._q[c : c + 7] = [*cube_pos, x, y, z, w]
        for s in (self.s0, self.s1):
            s.joint_q.assign(self._q)
            s.joint_qd.assign(self._qd)
            self.newton.eval_fk(self.model, s.joint_q, s.joint_qd, s)

    def _substep(self) -> None:
        self.s0.clear_forces()
        self.pipeline.collide(self.s0, self.contacts)
        self.solver.step(self.s0, self.s1, self.control, self.contacts, self.dt)
        self.s0, self.s1 = self.s1, self.s0

    def step(self, targets: dict, tau: dict, substeps: int) -> None:
        for n, v in targets.items():
            self._target[self.qd_start[n]] = v
        self._tau[:] = 0.0
        for n, v in tau.items():
            self._tau[self.qd_start[n]] = v
        self.control.joint_target_q.assign(self._target)
        self.control.joint_f.assign(self._tau)
        for _ in range(substeps):
            self._substep()

    def read(self) -> tuple[dict, dict, np.ndarray, np.ndarray]:
        q = self.s0.joint_q.numpy()
        qd = self.s0.joint_qd.numpy()
        jq = {n: float(q[self.q_start[n]]) for n in DRIVEN}
        jqd = {n: float(qd[self.qd_start[n]]) for n in DRIVEN}
        c = self.q_start[CUBE_JOINT]
        x, y, z, w = q[c + 3 : c + 7]
        return jq, jqd, q[c : c + 3].astype(np.float64), np.array([w, x, y, z], np.float64)


class _MetalEngine:
    name = "metal"

    def __init__(self, dt: float, drives: dict, iterations: int = 12):
        import steel_metal as sm

        self.sm = sm
        model = sm.load(str(SCENE_XML), lenient=True)  # <general> actuators / gravcomp are approximated below
        self.sim = sm.Sim(model, worlds=1, dt=dt, iterations=iterations, contacts="pipeline",
                          max_rows_per_world=128, max_contact_pairs_per_world=32)
        self.dof = {n: self.sim.dof_slice(n).start for n in DRIVEN + (CUBE_JOINT,)}
        self.coord = {n: self.sim.coord_slice(n).start for n in DRIVEN + (CUBE_JOINT,)}
        for n, (kp, kd, flim) in drives.items():
            self.sim.update_joint_dof(self.dof[n], stiffness=kp, damping=kd, effort=flim if flim > 0 else None)
        self._q = np.zeros((1, self.sim.coords_per_world), np.float32)
        self._qd = np.zeros((1, self.sim.dofs_per_world), np.float32)
        self._target = np.zeros((1, self.sim.dofs_per_world), np.float32)
        self._tau = np.zeros((1, self.sim.dofs_per_world), np.float32)

    def set_state(self, q_by_joint: dict, qd_by_joint: dict, cube_pos, cube_quat_wxyz) -> None:
        self._q[:] = self.sim.joint_q.numpy()
        for n, v in q_by_joint.items():
            self._q[0, self.coord[n]] = v
        self._qd[:] = 0.0
        for n, v in qd_by_joint.items():
            self._qd[0, self.dof[n]] = v
        c = self.coord[CUBE_JOINT]
        w, x, y, z = cube_quat_wxyz
        self._q[0, c : c + 7] = [*cube_pos, x, y, z, w]
        self.sim.set_state(self._q, self._qd, worlds=[0])

    def step(self, targets: dict, tau: dict, substeps: int) -> None:
        for n, v in targets.items():
            self._target[0, self.dof[n]] = v
        self._tau[:] = 0.0
        for n, v in tau.items():
            self._tau[0, self.dof[n]] = v
        self.sim.step(substeps, target_pos=self._target, joint_torque=self._tau)

    def read(self):
        q = self.sim.joint_q.numpy()[0]
        qd = self.sim.joint_qd.numpy()[0]
        jq = {n: float(q[self.coord[n]]) for n in DRIVEN}
        jqd = {n: float(qd[self.dof[n]]) for n in DRIVEN}
        c = self.coord[CUBE_JOINT]
        x, y, z, w = q[c + 3 : c + 7]
        return jq, jqd, q[c : c + 3].astype(np.float64), np.array([w, x, y, z], np.float64)


# ------------------------------------------------------------------------------- env


class SteelUR5eCubeEnv(UR5eCubeEnv):
    """Drop-in replacement for ``UR5eCubeEnv`` with Steel physics."""

    def __init__(self, cfg: EnvConfig | None = None, render: bool = True, engine: str = "auto",
                 device: str = "auto", iterations: int = 12):
        super().__init__(cfg, render=render)
        self.engine_name = resolve_engine(engine)
        dt = float(self.m.opt.timestep)
        drives = _drive_params(self.m)
        if self.engine_name == "metal":
            self.engine = _MetalEngine(dt, drives, iterations=iterations)
        else:
            self.engine = _NewtonEngine(dt, drives, device=device, iterations=iterations)
        self.jnt_qadr = {n: self.m.joint(n).qposadr[0] for n in DRIVEN}
        self.jnt_dofadr = {n: self.m.joint(n).dofadr[0] for n in DRIVEN}
        self._push()

    # MuJoCo -> Steel: used after reset() and place_cube() edit self.d.qpos.
    def _push(self) -> None:
        q = {n: float(self.d.qpos[a]) for n, a in self.jnt_qadr.items()}
        qd = {n: float(self.d.qvel[a]) for n, a in self.jnt_dofadr.items()}
        c = self.cube_qadr
        self.engine.set_state(q, qd, self.d.qpos[c : c + 3], self.d.qpos[c + 3 : c + 7])

    # Steel -> MuJoCo: positions for rendering / kinematics, joint velocities for the state.
    def _pull(self) -> None:
        q, qd, cube_pos, cube_quat = self.engine.read()
        for n, a in self.jnt_qadr.items():
            self.d.qpos[a] = q[n]
        for n, a in self.jnt_dofadr.items():
            self.d.qvel[a] = qd[n]
        c = self.cube_qadr
        self.d.qpos[c : c + 3] = cube_pos
        self.d.qpos[c + 3 : c + 7] = cube_quat / np.linalg.norm(cube_quat)
        self.d.qvel[self.cube_dofadr : self.cube_dofadr + 6] = 0.0  # not mirrored; nothing reads it
        mujoco.mj_forward(self.m, self.d)

    def _gravcomp(self) -> dict[str, float]:
        return {n: float(self.d.qfrc_gravcomp[a]) for n, a in self.jnt_dofadr.items()}

    def reset(self, rng: np.random.Generator) -> None:
        super().reset(rng)  # sets self.d and calls place_cube (which pushes)
        self._push()

    def place_cube(self, rng: np.random.Generator, avoid: np.ndarray | None = None, min_dist: float = 0.1) -> None:
        super().place_cube(rng, avoid=avoid, min_dist=min_dist)
        if hasattr(self, "engine"):
            self._push()

    def step(self, action: np.ndarray) -> None:
        action = np.asarray(action, dtype=np.float64)
        finger = float(FINGER_OPEN * (1.0 - np.clip(action[6], 0.0, 1.0)))
        targets = {n: float(action[i]) for i, n in enumerate(ARM_JOINTS)}
        targets.update({n: finger for n in FINGER_JOINTS})
        self.d.ctrl[:6] = action[:6]
        self.d.ctrl[6:8] = finger
        self.engine.step(targets, self._gravcomp(), self.substeps)
        self._pull()
        self.t += 1
