"""Closed-loop smoke tests: both planners drive to a goal in an empty map.

Uses comparison_script.run_simulation (the same loop that produced the
comparison table) with a small number of samples so the test runs on CPU in
seconds. These are smoke tests, not a reproduction of the reported results.
"""

import numpy as np
import pytest

import comparison_script as cmp
from environment import Environment

SIM = {"dt": 0.1, "max_steps": 120, "goal_threshold": 0.35}


def mppi_params():
    return {
        "horizon": 15, "num_samples": 128, "temperature": 0.05, "control_dim": 2, "state_dim": 3,
        "dt": 0.1, "sigma": np.array([0.2, 0.5]),
        "u_min": np.array([-0.5, -1.0]), "u_max": np.array([0.5, 1.0]), "device": "cpu",
    }


@pytest.mark.parametrize(
    "planner, cost_params",
    [("MPPI", cmp.MPPI_COST_PARAMS), ("GP-MPPI", cmp.GPMPPI_COST_PARAMS)],
)
def test_reaches_goal_in_empty_map(planner, cost_params):
    env = Environment(10.0, 10.0)
    start = np.array([2.0, 5.0, 0.0])
    goal = np.array([4.0, 5.0, 0.0])
    stats = cmp.run_simulation(planner, env, start, goal, cmp.ROBOT_RADIUS, mppi_params(), cost_params, SIM)

    assert stats["success"], stats
    assert not stats["collision"]
    # At most 0.5 m/s: 2 m needs at least ~33 steps (goal threshold 0.35 m).
    assert 33 <= stats["steps"] < SIM["max_steps"]
    # Path is close to the 1.65 m straight line to the goal region.
    assert 1.6 <= stats["path_len"] <= 2.5
    assert stats["min_clear"] > 1.0
    if planner == "GP-MPPI":
        assert stats["avg_gp_t"] > 0 and stats["avg_sens_t"] > 0


def test_mppi_turns_around_to_reach_goal_behind():
    env = Environment(10.0, 10.0)
    start = np.array([5.0, 5.0, 0.0])
    goal = np.array([4.0, 5.0, np.pi])
    stats = cmp.run_simulation("MPPI", env, start, goal, cmp.ROBOT_RADIUS, mppi_params(), cmp.MPPI_COST_PARAMS, SIM)
    assert stats["success"] and not stats["collision"]
