"""MPPI planner: noise sampling, rollouts, exponential weighting and warm start."""

import numpy as np
import pytest
import torch

from mppi_planner import MPPI

U_MIN = np.array([-0.5, -1.0])
U_MAX = np.array([0.5, 1.0])


def make_mppi(dynamics, cost=None, K=64, T=10, lam=0.05, sigma=(0.2, 0.5)):
    cost = cost or (lambda states, controls: torch.zeros(states.shape[0]))
    return MPPI(
        environment=None, dynamics_model=dynamics, cost_function=cost, horizon=T, num_samples=K,
        temperature=lam, control_dim=2, state_dim=3, dt=0.1, sigma=np.array(sigma),
        u_min=U_MIN, u_max=U_MAX, device="cpu",
    )


def test_covariance_is_diagonal_sigma_squared(dynamics):
    m = make_mppi(dynamics, sigma=(0.2, 0.5))
    np.testing.assert_allclose(m.Sigma.numpy(), np.diag([0.04, 0.25]), rtol=1e-6)
    assert m.U_nominal.shape == (10, 2) and torch.all(m.U_nominal == 0)


def test_sigma_must_match_control_dim(dynamics):
    with pytest.raises(ValueError):
        make_mppi(dynamics, sigma=(0.2, 0.5, 0.1))


def test_rollout_shapes_clamping_and_dynamics_consistency(dynamics, robot):
    m = make_mppi(dynamics, K=32, T=8, sigma=(1.0, 2.0))  # large noise so clamping is active
    x0 = torch.tensor([1.0, 2.0, 0.3])
    costs, delta_U, V = m._compute_rollout_costs(x0, torch.zeros(3))
    roll = m.get_last_rollouts()

    assert costs.shape == (32,)
    assert delta_U.shape == V.shape == (32, 8, 2)
    assert roll.shape == (32, 9, 3)
    np.testing.assert_allclose(roll[:, 0], np.tile([1.0, 2.0, 0.3], (32, 1)), rtol=1e-6)
    assert torch.all(V[..., 0].abs() <= 0.5 + 1e-6) and torch.all(V[..., 1].abs() <= 1.0 + 1e-6)
    assert (V[..., 0].abs() == 0.5).any()  # some samples hit the limit
    for k in (0, 7, 31):
        for t in range(8):
            expected = robot.dynamics(roll[k, t], V[k, t].numpy(), 0.1)
            np.testing.assert_allclose(roll[k, t + 1], expected, atol=1e-5)


def test_noise_statistics_match_sigma(dynamics):
    m = make_mppi(lambda s, u, dt: s, K=4000, T=5, sigma=(0.2, 0.5))
    _, delta_U, _ = m._compute_rollout_costs(torch.zeros(3), torch.zeros(3))
    flat = delta_U.reshape(-1, 2)
    np.testing.assert_allclose(flat.mean(0).numpy(), [0, 0], atol=0.01)
    np.testing.assert_allclose(flat.std(0).numpy(), [0.2, 0.5], rtol=0.03)
    corr = np.corrcoef(flat.numpy().T)[0, 1]
    assert abs(corr) < 0.03


def _fixed(m, costs, V):
    """Make optimize() use given costs/controls instead of random rollouts."""
    m._compute_rollout_costs = lambda x, g: (torch.tensor(costs, dtype=torch.float32), None, V)


def test_weights_hand_computed(dynamics):
    """Costs [0, lam*ln2, 1e3] give weights [2/3, 1/3, ~0]."""
    lam = 0.05
    m = make_mppi(dynamics, K=3, T=4, lam=lam)
    V = torch.zeros(3, 4, 2)
    V[0, :, 0], V[1, :, 0], V[2, :, 0] = 0.3, 0.0, -0.5
    V[0, :, 1], V[1, :, 1], V[2, :, 1] = 0.0, 0.6, 1.0
    _fixed(m, [0.0, lam * np.log(2.0), 1e3], V)

    u0 = m.optimize(np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(u0, [2 / 3 * 0.3, 1 / 3 * 0.6], atol=1e-6)


def test_weighting_is_invariant_to_cost_offset(dynamics):
    V = torch.randn(5, 3, 2) * 0.1
    costs = np.array([3.0, 1.0, 2.0, 5.0, 1.5])
    outs = []
    for offset in (0.0, 1e4):
        m = make_mppi(dynamics, K=5, T=3, lam=1.0)
        _fixed(m, costs + offset, V)
        outs.append(m.optimize(np.zeros(3), np.zeros(3)))
    np.testing.assert_allclose(outs[0], outs[1], atol=1e-6)


@pytest.mark.parametrize("lam, expect", [(1e-4, "argmin"), (1e6, "mean")])
def test_temperature_limits(dynamics, lam, expect):
    V = torch.randn(6, 3, 2) * 0.2
    costs = [4.0, 2.0, 0.5, 3.0, 9.0, 1.0]
    m = make_mppi(dynamics, K=6, T=3, lam=lam)
    _fixed(m, costs, V)
    u0 = m.optimize(np.zeros(3), np.zeros(3))
    target = V[2, 0] if expect == "argmin" else V[:, 0].mean(0)
    np.testing.assert_allclose(u0, target.numpy(), atol=1e-5)


def test_warm_start_shifts_sequence_and_zeroes_tail(dynamics):
    m = make_mppi(dynamics, K=2, T=4, lam=1.0)
    V = torch.arange(16, dtype=torch.float32).reshape(2, 4, 2) / 100
    V[1] = V[0]  # identical samples -> weighted mean is V[0]
    _fixed(m, [0.0, 0.0], V)
    u0 = m.optimize(np.zeros(3), np.zeros(3))
    np.testing.assert_allclose(u0, V[0, 0].numpy())
    np.testing.assert_allclose(m.U_nominal[:-1].numpy(), V[0, 1:].numpy())
    assert torch.all(m.U_nominal[-1] == 0)


def test_weighted_average_equals_nominal_plus_weighted_noise(dynamics):
    """Without clamping, sum_k w_k V_k == U + sum_k w_k dU_k (the usual MPPI update)."""
    m = make_mppi(dynamics, K=200, T=6, sigma=(0.01, 0.01),
                  cost=lambda s, u: torch.sum((u[:, :, 0] - 0.2) ** 2, dim=1))
    m.U_nominal[:] = torch.tensor([0.1, 0.0])
    U_before = m.U_nominal.clone()
    captured = {}
    orig = m._compute_rollout_costs

    def spy(x, g):
        out = orig(x, g)
        captured["out"] = out
        return out

    m._compute_rollout_costs = spy
    u0 = m.optimize(np.zeros(3), np.zeros(3))
    costs, dU, V = captured["out"]
    w = torch.softmax(-(costs - costs.min()) / m.lambda_, dim=0)
    expected = U_before + torch.sum(w[:, None, None] * dU, dim=0)
    np.testing.assert_allclose(u0, expected[0].numpy(), atol=1e-5)


@pytest.mark.parametrize("v_target", [0.3, -0.3])
def test_optimize_moves_toward_low_cost_controls(dynamics, v_target):
    """Cost prefers v = v_target and omega = 0: repeated optimisation moves the first control that way.

    MPPI is a sampling-based estimator, so only the direction and rough size are checked.
    """
    m = make_mppi(dynamics, K=1000, T=5, lam=0.05,
                  cost=lambda s, u: torch.sum((u[:, :, 0] - v_target) ** 2 + u[:, :, 1] ** 2, dim=1))
    for _ in range(15):
        u0 = m.optimize(np.zeros(3), np.zeros(3))
    assert np.sign(u0[0]) == np.sign(v_target)
    assert 0.1 < abs(u0[0]) < 0.45
    assert abs(u0[1]) < 0.15


def test_generate_trajectories_shapes(dynamics):
    m = make_mppi(dynamics, T=5)
    states, controls, _ = m.generate_trajectories(np.array([0.0, 0.0, 0.0]), torch.full((5, 2), 0.3))
    assert states.shape == (1, 6, 3) and controls.shape == (1, 5, 2)
    np.testing.assert_allclose(states[0, -1, 0], 5 * 0.1 * 0.3 * np.cos(0.0), atol=0.02)
    with pytest.raises(ValueError):
        m.generate_trajectories(np.zeros(3), torch.zeros(2, 7, 2))
