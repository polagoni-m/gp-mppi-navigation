"""MPPI and GP-MPPI cost functions, checked against hand-computed values."""

import numpy as np
import pytest
import torch

import comparison_script as cmp
import main_gpmppi
import main_mppi
from environment import Environment


class ConstantGP:
    """GP stand-in that predicts the same occupancy everywhere."""

    fitted = True

    def __init__(self, p):
        self.p = p
        self.queries = None

    def predict(self, pts):
        self.queries = pts
        return np.full(len(pts), self.p), np.full(len(pts), 0.1)


def straight_rollouts(K=3, T=4, y=5.0, x0=0.0):
    """K rollouts along y = const from x = x0, ending at x0 + 1, x0 + 2, ..."""
    states = torch.zeros(K, T + 1, 3)
    for k in range(K):
        states[k, :, 0] = x0 + torch.linspace(0, k + 1, T + 1)
        states[k, :, 1] = y
    controls = torch.zeros(K, T, 2)
    return states, controls


def test_goal_term_is_weighted_squared_distance():
    states, controls = straight_rollouts()
    goal = torch.tensor([3.0, 5.0])  # 2-D goal: no orientation term
    c = main_gpmppi.gp_mppi_cost_function(states, controls, goal, None, 0.1)
    np.testing.assert_allclose(c.numpy(), 25.0 * np.array([4.0, 1.0, 0.0]))


def test_orientation_term_wraps_angles():
    states, controls = straight_rollouts(K=2)
    states[0, -1, 2] = np.pi - 0.1
    states[1, -1, 2] = -np.pi + 0.1
    goal = torch.tensor([1.0, 5.0, np.pi])
    c = main_gpmppi.gp_mppi_cost_function(states, controls, goal, None, 0.1)
    # Both headings are 0.1 rad from pi once wrapped.
    goal_part = 25.0 * np.array([0.0, 1.0])
    np.testing.assert_allclose(c.numpy() - goal_part, [0.01, 0.01], atol=1e-5)


def test_control_effort_term():
    states, controls = straight_rollouts(K=1, T=4)
    controls[0, :, 0] = 0.5
    controls[0, :, 1] = -1.0
    goal = torch.tensor([1.0, 5.0])
    c = main_gpmppi.gp_mppi_cost_function(states, controls, goal, None, 0.1)
    assert c.item() == pytest.approx(0.1 * 4 * 0.25 + 0.1 * 4 * 1.0)


def test_gp_term_sums_predicted_occupancy_along_rollout():
    states, controls = straight_rollouts(K=2, T=4)
    goal = torch.tensor([0.0, 5.0])
    gp = ConstantGP(0.2)
    with_gp = main_gpmppi.gp_mppi_cost_function(states, controls, goal, gp, 0.1, gp_collision_weight=800.0)
    without = main_gpmppi.gp_mppi_cost_function(states, controls, goal, None, 0.1)
    np.testing.assert_allclose((with_gp - without).numpy(), [800.0 * 0.2 * 5] * 2, rtol=1e-6)
    assert gp.queries.shape == (2 * 5, 2)


def test_unfitted_gp_adds_no_collision_cost():
    states, controls = straight_rollouts()
    gp = ConstantGP(0.9)
    gp.fitted = False
    goal = torch.tensor([3.0, 5.0])
    a = main_gpmppi.gp_mppi_cost_function(states, controls, goal, gp, 0.1)
    b = main_gpmppi.gp_mppi_cost_function(states, controls, goal, None, 0.1)
    assert torch.equal(a, b)


def test_mppi_collision_penalty_uses_safety_margin():
    env = Environment(10.0, 10.0)
    env.add_obstacle(5.0, 6.0, 0.5)
    # Rollouts start at x = 3 (away from the walls) and reach x = 4, 5, 6 at y = 5.
    states, controls = straight_rollouts(K=3, T=4, y=5.0, x0=3.0)
    goal = torch.tensor([3.0, 5.0])
    no_obs = main_mppi.mppi_cost_function_compatible(states, controls, goal, Environment(10.0, 10.0), 0.1)
    c = main_mppi.mppi_cost_function_compatible(states, controls, goal, env, 0.1, safety_margin=0.1)
    # Gap to obstacle surface at (5, 5) is 0.5, larger than radius + margin = 0.2: no penalty.
    torch.testing.assert_close(c, no_obs)
    c_big = main_mppi.mppi_cost_function_compatible(states, controls, goal, env, 0.1, safety_margin=0.45)
    # Effective radius 0.55 > 0.5: rollouts passing x = 5 are penalised once, the short one is not.
    np.testing.assert_allclose((c_big - no_obs).numpy(), [0.0, 1000.0, 1000.0])


def test_comparison_script_costs_match_main_scripts():
    env = Environment.create_simple_environment()
    torch.manual_seed(0)
    states = torch.rand(16, 6, 3) * 10
    controls = torch.rand(16, 5, 2) - 0.5
    goal = torch.tensor([8.0, 8.0, np.pi / 4])

    a = main_mppi.mppi_cost_function_compatible(states, controls, goal, env, 0.1, collision_weight=1500.0)
    b = cmp.mppi_cost_function_basic(states, controls, goal, env, 0.1, **cmp.MPPI_COST_PARAMS)
    torch.testing.assert_close(a, b)

    gp = ConstantGP(0.3)
    c = main_gpmppi.gp_mppi_cost_function(states, controls, goal, gp, 0.1)
    d = cmp.gp_mppi_cost_function(states, controls, goal, gp, 0.1, **cmp.GPMPPI_COST_PARAMS)
    torch.testing.assert_close(c, d)
