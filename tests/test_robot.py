import mujoco
import numpy as np

from reflex.envs.ur5e_sim import ScriptedExpert, UR5eCubeEnv
from reflex.robot.kinematics import ur5e_fk
from reflex.robot.safety import SafetyConfig, SafetyFilter


def test_sim_matches_real_ur5e_kinematics():
    """Sim joint angles mean the same thing as on the real arm: the sim flange pose equals the
    official UR5e DH forward kinematics in the controller's base frame (to link-length rounding)."""
    env = UR5eCubeEnv(render=False)
    site = env.m.site("attachment_site").id
    rng = np.random.default_rng(0)
    for _ in range(50):
        q = rng.uniform(-3, 3, 6)
        env.d.qpos[env.qadr] = q
        mujoco.mj_kinematics(env.m, env.d)
        T = ur5e_fk(q)
        assert np.linalg.norm(env.d.site_xpos[site] - T[:3, 3]) < 2e-3
        assert np.abs(env.d.site_xmat[site].reshape(3, 3) - T[:3, :3]).max() < 1e-6


def test_expert_picks_cube():
    env = UR5eCubeEnv(render=False)
    wins = 0
    for seed in range(5):
        rng = np.random.default_rng(seed)
        env.reset(rng)
        expert = ScriptedExpert(env, rng)
        for _ in range(env.max_steps):
            env.step(expert.act())
        wins += env.success()
    assert wins >= 4


def test_safety_filter_limits_speed_and_workspace():
    f = SafetyFilter(SafetyConfig(max_joint_vel=0.5, workspace_min=(-0.9, -0.9, 0.05)), control_hz=50)
    q0 = np.array([0.0, -1.57, 1.57, -1.57, -1.57, 0.0])
    f.reset(q0)
    out = f(np.concatenate([q0 + 1.0, [2.0]]))
    assert np.allclose(np.abs(out[:6] - q0), 0.01) and out[6] == 1.0  # 0.5 rad/s * 20 ms, gripper clipped
    f.reset(q0)
    low = q0.copy()
    low[1] = 0.0  # arm stretched out horizontally: flange far below the 5 cm floor? check it is held
    for _ in range(400):
        out = f(np.concatenate([low, [0.0]]))
    assert ur5e_fk(out[:6], f.cfg.tcp_offset)[2, 3] >= 0.05
    assert f.interventions["workspace"] > 0
