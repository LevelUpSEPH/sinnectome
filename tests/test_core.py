import numpy as np
import pytest

from src import data_prep as dp
from src.mushroom_body import MushroomBodyAgent
from src.q_learning import QLearningAgent
from src.tmaze_env import FORWARD, LEFT, RIGHT, TMazeEnv, run_episode


@pytest.fixture(scope="module")
def setup():
    con = dp.synthetic_connectome(seed=0)
    od = dp.synthetic_odors()
    odors = {c: dp.glomerular_to_pn(od[c], con) for c in od.columns}
    return con, odors


def test_reward_only_at_arm_end(setup):
    _, odors = setup
    env = TMazeEnv(odors, (dp.ODOR_A, dp.ODOR_B), dp.ODOR_A, corridor_len=2, arm_len=2, seed=0)
    obs = env.reset()
    for _ in range(2):
        obs, r, done, _ = env.step(FORWARD)
        assert r == 0 and not done
    assert obs.location == ("junction",) and obs.odor_left is not None
    side = env.correct_side
    obs, r, done, _ = env.step(LEFT if side == "L" else RIGHT)
    assert r == 0 and not done
    obs, r, done, _ = env.step(FORWARD)
    assert done and r == 1.0


def test_shuffled_preserves_in_degree(setup):
    con, _ = setup
    sh = dp.shuffled_connectome(con, seed=1)
    assert np.array_equal((con.W > 0).sum(1), (sh.W > 0).sum(1))
    assert np.allclose(np.sort(con.W, 1), np.sort(sh.W, 1))
    assert not np.array_equal(con.W, sh.W)


def test_kc_code_is_sparse(setup):
    con, odors = setup
    mb = MushroomBodyAgent(con, sparsity=0.05)
    kc = mb.kc_response(odors[dp.ODOR_A])
    assert (kc > 0).sum() == mb.k
    assert np.isclose(kc.sum(), 1.0)


@pytest.mark.parametrize("make", [
    lambda con: MushroomBodyAgent(con, seed=123),
    lambda con: QLearningAgent(seed=123),
])
def test_agents_learn(setup, make):
    con, odors = setup
    env = TMazeEnv(odors, (dp.ODOR_A, dp.ODOR_B), dp.ODOR_A, seed=7)
    ag = make(con)
    c = [run_episode(env, ag)["correct"] for _ in range(150)]
    assert np.mean(c[-50:]) > 0.85


def test_degree_preserving_shuffle(setup):
    con, _ = setup
    d = dp.degree_preserving_shuffle(con, seed=2)
    assert np.array_equal((con.W > 0).sum(1), (d.W > 0).sum(1))
    assert np.array_equal((con.W > 0).sum(0), (d.W > 0).sum(0))
    assert np.isclose(con.W.sum(), d.W.sum())
