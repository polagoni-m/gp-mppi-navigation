"""GPMapper: GP regression of occupancy from labelled points."""

import numpy as np
import pytest

from gp_mapper import GPMapper


def grid(n, lo=0.0, hi=10.0):
    xs = np.linspace(lo, hi, n)
    xx, yy = np.meshgrid(xs, xs)
    return np.column_stack([xx.ravel(), yy.ravel()])


def as_points(X, y):
    return [(px, py, float(v)) for (px, py), v in zip(X, y)]


def test_unfitted_mapper_returns_prior():
    m = GPMapper()
    mean, std = m.predict(np.array([[1.0, 2.0], [3.0, 4.0]]))
    np.testing.assert_array_equal(mean, [0.5, 0.5])
    np.testing.assert_array_equal(std, [1.0, 1.0])


def test_needs_ten_points_before_fitting():
    m = GPMapper(subsample_factor=1.0)
    m.update([(0.0, float(i), 0.0) for i in range(9)])
    assert not m.fitted
    m.update([(1.0, 0.0, 1.0)])
    assert m.fitted
    m.update([])  # empty update is a no-op
    assert len(m.train_X) == 10


def test_recovers_smooth_known_function():
    """Fit f(x, y) = 0.5 + 0.3 sin(x/2) cos(y/3) and predict at unseen points."""

    def f(X):
        return 0.5 + 0.3 * np.sin(X[:, 0] / 2) * np.cos(X[:, 1] / 3)

    X = grid(15)
    m = GPMapper(subsample_factor=1.0, max_points=1000)
    m.update(as_points(X, f(X)))
    Xq = np.random.default_rng(0).uniform(1.0, 9.0, size=(200, 2))
    mean, std = m.predict(Xq)
    assert np.max(np.abs(mean - f(Xq))) < 0.05
    assert np.all(std > 0)


def test_occupied_half_plane_classification_and_uncertainty():
    X = grid(12, 0.0, 6.0)
    y = (X[:, 0] < 3.0).astype(float)  # left half occupied
    m = GPMapper(subsample_factor=1.0)
    m.update(as_points(X, y))

    mean, std = m.predict(np.array([[1.0, 3.0], [5.0, 3.0], [30.0, 30.0]]))
    assert mean[0] > 0.8
    assert mean[1] < 0.2
    # Far from all data, uncertainty is several times larger than inside the training region.
    assert std[2] > 3 * std[0]
    assert np.all((mean >= 0.0) & (mean <= 1.0))


def test_mean_is_clipped_to_probability_range():
    X = grid(8)
    m = GPMapper(subsample_factor=1.0)
    m.update(as_points(X, np.where(X[:, 0] > 5, 1.0, 0.0)))
    mean, _ = m.predict(grid(40, -2.0, 12.0))
    assert mean.min() >= 0.0 and mean.max() <= 1.0


def test_buffer_keeps_newest_points():
    m = GPMapper(max_points=50, subsample_factor=1.0)
    m.update([(float(i), 0.0, 0.0) for i in range(40)])
    m.update([(float(i), 1.0, 1.0) for i in range(40, 80)])
    assert len(m.train_X) == 50
    assert m.train_X[0, 0] == 30.0 and m.train_X[-1, 0] == 79.0


def test_subsampling_keeps_fraction_of_each_scan():
    m = GPMapper(subsample_factor=0.2)
    m.update([(float(i), float(i % 7), 0.0) for i in range(100)])
    assert len(m.train_X) == 20
    # Small scans (<= 10 points) are kept whole.
    m2 = GPMapper(subsample_factor=0.2)
    m2.update([(float(i), 0.0, 0.0) for i in range(10)])
    assert len(m2.train_X) == 10


def test_inputs_are_standardised_before_fitting():
    X = grid(6) * 100.0  # large coordinates
    m = GPMapper(subsample_factor=1.0)
    m.update(as_points(X, np.zeros(len(X))))
    np.testing.assert_allclose(m.scaler.mean_, X.mean(axis=0))
    np.testing.assert_allclose(m.gp.X_train_.std(axis=0), [1.0, 1.0], rtol=1e-6)


def test_map_grid_for_plotting():
    m = GPMapper(subsample_factor=1.0)
    assert m.get_map_data_for_plotting((0, 1, 0, 1)) == (None, None, None)
    m.update(as_points(grid(5), np.zeros(25)))
    xx, yy, zz = m.get_map_data_for_plotting((0.0, 2.0, 0.0, 1.0), grid_res=0.25)
    assert xx.shape == yy.shape == zz.shape == (4, 8)


@pytest.mark.parametrize("bad", [np.zeros((0, 2))])
def test_empty_query(bad):
    m = GPMapper(subsample_factor=1.0)
    m.update(as_points(grid(4), np.zeros(16)))
    mean, std = m.predict(bad)
    assert mean.shape == std.shape == (0,)
