"""Environment: collision checks and obstacle-distance queries."""

import numpy as np
import pytest

from environment import Environment


@pytest.fixture
def empty():
    return Environment(width=10.0, height=10.0)


def test_boundaries_count_as_collisions(empty):
    assert not empty.check_collision(5.0, 5.0, 0.1)
    assert empty.check_collision(0.05, 5.0, 0.1)  # left wall within radius
    assert empty.check_collision(5.0, 9.95, 0.1)  # top wall
    assert not empty.check_collision(0.1, 0.1, 0.1)  # exactly touching is allowed
    assert empty.check_collision(-0.01, 5.0, 0.0)


def test_circle_collision_uses_sum_of_radii(empty):
    empty.add_obstacle(5.0, 5.0, 0.5)
    assert empty.check_collision(5.0 + 0.6, 5.0, 0.1)  # 0.6 <= 0.5 + 0.1
    assert not empty.check_collision(5.0 + 0.61, 5.0, 0.1)
    assert empty.check_collision(5.0, 5.0, 0.0)  # centre


def test_rectangle_collision_uses_closest_point(empty):
    empty.add_rectangular_obstacle(4.0, 4.0, 2.0, 1.0)  # x in [4,6], y in [4,5]
    assert empty.check_collision(5.0, 4.5, 0.0)  # inside
    assert empty.check_collision(6.1, 4.5, 0.1)  # 0.1 from right edge
    assert not empty.check_collision(6.2, 4.5, 0.1)
    # Diagonal from the corner (6, 5): distance sqrt(0.08^2 + 0.08^2) = 0.113
    assert not empty.check_collision(6.08, 5.08, 0.11)
    assert empty.check_collision(6.08, 5.08, 0.12)


def test_distance_to_obstacles_hand_computed(empty):
    # Only walls: nearest wall from (2, 7) is the left one at 2.0.
    assert empty.distance_to_obstacles(2.0, 7.0) == pytest.approx(2.0)
    empty.add_obstacle(5.0, 5.0, 1.0)
    assert empty.distance_to_obstacles(5.0, 7.5) == pytest.approx(1.5)
    empty.add_rectangular_obstacle(7.0, 1.0, 1.0, 1.0)
    assert empty.distance_to_obstacles(8.3, 2.4) == pytest.approx(0.5)  # 3-4-5 to corner (8, 2)
    # Inside an obstacle the distance is clamped to zero.
    assert empty.distance_to_obstacles(5.0, 5.0) == 0.0


@pytest.mark.parametrize(
    "factory, n_obstacles, start, goal",
    [
        (Environment.create_simple_environment, 4, (1.0, 1.0), (8.0, 8.0)),
        (Environment.create_moderate_environment, 9, (1.0, 1.0), (9.0, 9.0)),
        (Environment.create_complex_cluttered_environment, 20, (0.5, 0.5), (9.5, 9.5)),
    ],
)
def test_benchmark_maps_have_free_start_and_goal(factory, n_obstacles, start, goal):
    env = factory()
    assert (env.width, env.height) == (10.0, 10.0)
    assert len(env.obstacles) == n_obstacles
    for x, y in (start, goal):
        assert not env.check_collision(x, y, 0.1)


def test_distance_is_consistent_with_collision_check():
    env = Environment.create_complex_cluttered_environment()
    rng = np.random.default_rng(1)
    for x, y in rng.uniform(0.2, 9.8, size=(300, 2)):
        d = env.distance_to_obstacles(x, y)
        if d > 0.11:
            assert not env.check_collision(x, y, 0.1)
