"""TurtleBot differential-drive (unicycle) model."""

import numpy as np
import pytest

from robot import TurtleBot


def test_straight_line(robot):
    nxt = robot.dynamics(np.array([1.0, 2.0, 0.0]), np.array([0.5, 0.0]), 0.1)
    np.testing.assert_allclose(nxt, [1.05, 2.0, 0.0])


def test_heading_projects_velocity(robot):
    nxt = robot.dynamics(np.array([0.0, 0.0, np.pi / 2]), np.array([0.4, 0.0]), 0.5)
    np.testing.assert_allclose(nxt, [0.0, 0.2, np.pi / 2], atol=1e-12)


def test_controls_are_clipped_to_limits(robot):
    nxt = robot.dynamics(np.array([0.0, 0.0, 0.0]), np.array([5.0, -9.0]), 0.1)
    np.testing.assert_allclose(nxt, [0.05, 0.0, -0.1])  # v clipped to 0.5, omega to -1.0


def test_euler_uses_heading_before_rotation(robot):
    # x/y use theta_t, not theta_{t+1} (explicit Euler).
    nxt = robot.dynamics(np.array([0.0, 0.0, 0.0]), np.array([0.5, 1.0]), 0.1)
    np.testing.assert_allclose(nxt, [0.05, 0.0, 0.1])


def test_heading_wraps_to_minus_pi_pi(robot):
    nxt = robot.dynamics(np.array([0.0, 0.0, np.pi - 0.05]), np.array([0.0, 1.0]), 0.1)
    assert nxt[2] == pytest.approx(-np.pi + 0.05)
    assert -np.pi <= nxt[2] < np.pi


def test_full_circle_returns_to_start():
    bot = TurtleBot(x=2.0, y=2.0, theta=0.0)
    dt, v, w = 0.001, 0.5, 1.0
    for _ in range(int(round(2 * np.pi / (w * dt)))):
        bot.update([v, w], dt)
    np.testing.assert_allclose(bot.get_state()[:2], [2.0, 2.0], atol=2e-3)


def test_state_accessors():
    bot = TurtleBot(x=1.0, y=2.0, theta=0.3)
    np.testing.assert_allclose(bot.get_state(), [1.0, 2.0, 0.3])
    bot.set_state(np.array([4.0, 5.0, -1.0]))
    np.testing.assert_allclose(bot.get_state(), [4.0, 5.0, -1.0])
    assert bot.radius == 0.1
