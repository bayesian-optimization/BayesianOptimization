from __future__ import annotations

import numpy as np
import pytest
from scipy.stats import norm

from bayes_opt.constraint import ConstraintModel


@pytest.mark.parametrize("bounds", [(-np.inf, np.inf), (-np.inf, 0.4), (-0.4, np.inf), (-0.4, 0.4)])
@pytest.mark.parametrize("shape", [(1,), (1, 1), (2, 1), (2, 3, 1)])
def test_constraint_probability_preserves_query_shape(bounds, shape):
    lb, ub = bounds
    model = ConstraintModel(None, lb, ub, random_state=0)
    model.model[0].optimizer = None
    model.fit(np.array([[0.0], [1.0], [2.0]]), np.array([0.0, 1.0, 4.0]))
    x = np.linspace(0.1, 1.9, num=int(np.prod(shape))).reshape(shape)
    expected_shape = shape[:-1]
    mu, sigma = model.model[0].predict(x.reshape(-1, 1), return_std=True)
    expected = (norm.cdf(ub, loc=mu, scale=sigma) - norm.cdf(lb, loc=mu, scale=sigma)).reshape(expected_shape)
    result = model.predict(x)
    assert result.shape == expected_shape
    np.testing.assert_allclose(result, expected, rtol=1e-12, atol=1e-12)


def test_unbounded_constraint_randomized():
    rng = np.random.default_rng(489)
    model = ConstraintModel(None, -np.inf, np.inf, random_state=0)
    model.model[0].optimizer = None
    model.fit(rng.normal(size=(8, 3)), rng.normal(size=8))
    for _ in range(100):
        shape = (int(rng.integers(1, 8)), int(rng.integers(1, 6)), 3)
        x = rng.normal(size=shape)
        np.testing.assert_array_equal(model.predict(x), np.ones(shape[:-1]))


def test_unbounded_component_does_not_change_bounded_component_probability():
    x_train = np.array([[0.0], [1.0], [2.0]])
    y_train = np.array([0.0, 1.0, 4.0])
    single = ConstraintModel(None, -0.4, 0.4, random_state=0)
    multi = ConstraintModel(None, np.array([-np.inf, -0.4]), np.array([np.inf, 0.4]), random_state=0)
    for gp in single.model + multi.model:
        gp.optimizer = None
    single.fit(x_train, y_train)
    multi.fit(x_train, np.column_stack([y_train**2, y_train]))
    x = np.linspace(0.0, 2.0, 20).reshape(-1, 1)
    np.testing.assert_allclose(multi.predict(x), single.predict(x))


@pytest.mark.parametrize(
    "bounds", [(0.0, 1.0), (-np.inf, 0.0), (1.0, np.inf), (-0.1, 0.1), (-np.inf, np.inf)]
)
@pytest.mark.parametrize("as_multi", [False, True])
def test_zero_variance_is_deterministic(bounds, as_multi):
    lb, ub = bounds
    model = ConstraintModel(
        None,
        np.array([lb, -np.inf]) if as_multi else lb,
        np.array([ub, np.inf]) if as_multi else ub,
        random_state=0,
    )
    for gp in model.model:
        gp.optimizer = None
        gp.alpha = 0.0
        gp.normalize_y = False
    x = np.array([[0.0], [1.0]])
    y = np.array([0.0, 1.0])
    model.fit(x, np.column_stack([y, y]) if as_multi else y)
    mu, sigma = model.model[0].predict(x, return_std=True)
    np.testing.assert_array_equal(sigma, [0.0, 0.0])
    # The posterior mean may differ from the training observation by an ulp.
    np.testing.assert_array_equal(model.predict(x), ((lb <= mu) & (mu <= ub)).astype(float))


def test_mixed_deterministic_and_uncertain_points():
    model = ConstraintModel(None, 0.0, 1.0, random_state=0)
    gp = model.model[0]
    gp.optimizer = None
    gp.alpha = 0.0
    gp.normalize_y = False
    model.fit(np.array([[0.0], [1.0]]), np.array([0.0, 1.0]))
    queries = np.array([[[0.0], [0.5]], [[1.0], [1.5]]])
    mu, sigma = gp.predict(queries.reshape(-1, 1), return_std=True)
    expected = ((mu >= 0.0) & (mu <= 1.0)).astype(float)
    uncertain = sigma != 0.0
    expected[uncertain] = norm.cdf(1.0, loc=mu[uncertain], scale=sigma[uncertain]) - norm.cdf(
        0.0, loc=mu[uncertain], scale=sigma[uncertain]
    )
    assert uncertain.any()
    assert not uncertain.all()
    np.testing.assert_allclose(model.predict(queries), expected.reshape(2, 2))


def test_single_constraint_column_shaped_training_targets():
    model = ConstraintModel(None, -0.1, 0.9, random_state=0)
    gp = model.model[0]
    gp.optimizer = None
    model.fit(np.array([[0.0], [1.0], [2.0]]), np.array([[0.0], [1.0], [4.0]]))
    q = np.array([[0.2], [0.6], [1.4]])
    mu, sigma = gp.predict(q, return_std=True)
    expected = norm.cdf(0.9, loc=mu.reshape(-1), scale=sigma.reshape(-1)) - norm.cdf(
        -0.1, loc=mu.reshape(-1), scale=sigma.reshape(-1)
    )
    np.testing.assert_allclose(model.predict(q), expected)


@pytest.mark.parametrize(("bounds", "expected"), [((0.0, 1.0), 1.0), ((1.0, 2.0), 1.0), ((1.1, np.inf), 0.0)])
def test_single_point_deterministic_boundary(bounds, expected):
    model = ConstraintModel(None, *bounds, random_state=0)
    gp = model.model[0]
    gp.optimizer = None
    gp.alpha = 0.0
    gp.normalize_y = False
    model.fit(np.array([[0.0]]), np.array([1.0]))
    mu, sigma = gp.predict(np.array([[0.0]]), return_std=True)
    np.testing.assert_array_equal(mu, [1.0])
    np.testing.assert_array_equal(sigma, [0.0])
    np.testing.assert_array_equal(model.predict(np.array([[0.0]])), [expected])


def test_legacy_column_mean_and_flat_std_shape(monkeypatch):
    model = ConstraintModel(None, -0.1, 0.9, random_state=0)
    gp = model.model[0]
    gp.optimizer = None
    model.fit(np.array([[0.0], [1.0], [2.0]]), np.array([[0.0], [1.0], [4.0]]))
    predict = gp.predict

    def legacy_shape(x, *, return_std=False):
        mean, std = predict(x, return_std=return_std)
        # scikit-learn 1.0.x kept column Y's prediction mean two-dimensional.
        return mean.reshape(-1, 1), std.reshape(-1)

    q = np.array([[0.2], [0.6], [1.4]])
    mu, sigma = predict(q, return_std=True)
    expected = norm.cdf(0.9, loc=mu.reshape(-1), scale=sigma.reshape(-1)) - norm.cdf(
        -0.1, loc=mu.reshape(-1), scale=sigma.reshape(-1)
    )
    monkeypatch.setattr(gp, "predict", legacy_shape)
    np.testing.assert_allclose(model.predict(q), expected)
