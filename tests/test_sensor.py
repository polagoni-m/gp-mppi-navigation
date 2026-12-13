"""Simulated LiDAR: ray casting and the free/occupied points fed to the GP."""

import numpy as np
import pytest

from environment import Environment
from sensor import LidarSensor


def test_beam_angles_span_symmetric_fov():
    s = LidarSensor(num_beams=5, angle_span=np.pi)
    np.testing.assert_allclose(s.angles, [-np.pi / 2, -np.pi / 4, 0, np.pi / 4, np.pi / 2])


def test_single_beam_hits_wall_at_expected_range():
    env = Environment(10.0, 10.0)
    s = LidarSensor(num_beams=1, max_range=8.0, angle_span=0.0, noise_stddev=0.0)
    pts = s.get_scan_data_for_gp(np.array([5.0, 5.0, 0.0]), env)
    occupied = [p for p in pts if p[2] == 1.0]
    free = [p for p in pts if p[2] == 0.0]
    assert len(occupied) == 1
    hx, hy, _ = occupied[0]
    # Ray marches in 0.05 m steps; the wall at x = 10 is 5 m away.
    assert hx == pytest.approx(10.0, abs=0.06)
    assert hy == pytest.approx(5.0)
    # Three free points at 1/4, 2/4, 3/4 of the measured range.
    np.testing.assert_allclose(sorted(p[0] for p in free), [5 + hx_ * (hx - 5) for hx_ in (0.25, 0.5, 0.75)])


def test_beam_without_hit_yields_only_free_points():
    env = Environment(100.0, 100.0)
    s = LidarSensor(num_beams=8, max_range=3.0, noise_stddev=0.0)
    pts = s.get_scan_data_for_gp(np.array([50.0, 50.0, 0.3]), env)
    assert len(pts) == 8 * 3
    assert all(p[2] == 0.0 for p in pts)
    dists = [np.hypot(p[0] - 50.0, p[1] - 50.0) for p in pts]
    assert max(dists) == pytest.approx(0.75 * 3.0)


def test_scan_rotates_with_robot_heading():
    env = Environment(10.0, 10.0)
    env.add_obstacle(5.0, 8.0, 0.5)
    s = LidarSensor(num_beams=1, max_range=8.0, angle_span=0.0, noise_stddev=0.0)
    (hit,) = [p for p in s.get_scan_data_for_gp(np.array([5.0, 5.0, np.pi / 2]), env) if p[2] == 1.0]
    assert hit[0] == pytest.approx(5.0, abs=1e-9)
    assert hit[1] == pytest.approx(7.5, abs=0.06)  # obstacle surface at y = 7.5


def test_obstacle_points_lie_on_obstacles():
    env = Environment.create_simple_environment()
    s = LidarSensor(num_beams=40, max_range=5.0, angle_span=1.5 * np.pi, noise_stddev=0.0)
    pts = s.get_scan_data_for_gp(np.array([2.0, 2.0, np.pi / 4]), env)
    hits = [p for p in pts if p[2] == 1.0]
    assert hits, "expected at least one return in the simple map"
    for x, y, _ in hits:
        assert env.check_collision(x, y, 0.0)
    for x, y, _ in (p for p in pts if p[2] == 0.0):
        assert not env.check_collision(x, y, 0.0)
