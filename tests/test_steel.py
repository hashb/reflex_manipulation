"""Steel backend checks. Skipped where no Steel build is installed (pip install newton, or steel_metal on a Mac)."""
import numpy as np
import pytest

from reflex.config import SimConfig
from reflex.envs import make_env
from reflex.envs.steel_sim import resolve_engine

engine = resolve_engine("auto")
pytest.importorskip("steel_metal" if engine == "metal" else "newton")


@pytest.fixture(scope="module")
def env():
    return make_env(sim=SimConfig(backend="steel", steel_engine=engine), render=False)


def test_steel_holds_pose_and_mirrors_into_mujoco(env):

    rng = np.random.default_rng(0)
    env.reset(rng)
    q0 = env.q.copy()
    cube0, _ = env.cube_pose()
    for _ in range(25):  # 0.5 s holding the reset pose, gripper open
        env.step(np.concatenate([q0, [0.0]]))
    assert np.abs(env.q - q0).max() < 0.02  # drives + gravity compensation hold the arm
    cube, _ = env.cube_pose()
    assert np.linalg.norm(cube - cube0) < 0.005  # cube rests on the table, does not fall through
    assert env.gripper_opening() > 0.9


def test_steel_expert_picks_cube(env):
    from reflex.envs.ur5e_sim import ScriptedExpert

    wins = 0
    for seed in range(3):
        rng = np.random.default_rng(seed)
        env.reset(rng)
        expert = ScriptedExpert(env, rng)
        for _ in range(env.max_steps):
            env.step(expert.act())
        wins += env.success()
    assert wins >= 2
