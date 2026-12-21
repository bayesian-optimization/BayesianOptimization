from __future__ import annotations

from array import array

import numpy as np
import pytest
from scipy.optimize import NonlinearConstraint
from sklearn.gaussian_process import GaussianProcessRegressor, kernels

from bayes_opt import BayesianOptimization
from bayes_opt.parameter import CategoricalParameter, FloatParameter, IntParameter, wrap_kernel
from bayes_opt.target_space import TargetSpace


def test_float_parameters():
    def target_func(**kwargs):
        # arbitrary target func
        return sum(kwargs.values())

    pbounds = {"p1": (0, 1), "p2": (1, 2)}
    space = TargetSpace(target_func, pbounds)

    assert space.dim == len(pbounds)
    assert space.empty
    assert space.keys == ["p1", "p2"]

    assert isinstance(space._params_config["p1"], FloatParameter)
    assert isinstance(space._params_config["p2"], FloatParameter)

    assert all(space.bounds[:, 0] == np.array([0, 1]))
    assert all(space.bounds[:, 1] == np.array([1, 2]))
    assert (space.bounds == space.bounds).all()

    point1 = {"p1": 0.2, "p2": 1.5}
    target1 = 1.7
    space.probe(point1)

    point2 = {"p1": 0.5, "p2": 1.0}
    target2 = 1.5
    space.probe(point2)

    assert (space.params[0] == np.fromiter(point1.values(), dtype=float)).all()
    assert (space.params[1] == np.fromiter(point2.values(), dtype=float)).all()

    assert (space.target == np.array([target1, target2])).all()

    p1 = space._params_config["p1"]
    assert p1.to_float(0.2) == 0.2
    assert p1.to_float(np.array(2.3)) == 2.3
    assert p1.to_float(3) == 3.0


def test_int_parameters():
    def target_func(**kwargs):
        assert [isinstance(kwargs[key], int) for key in kwargs]
        # arbitrary target func
        return sum(kwargs.values())

    pbounds = {"p1": (0, 5, int), "p3": (-1, 3, int)}
    space = TargetSpace(target_func, pbounds)

    assert space.dim == len(pbounds)
    assert space.empty
    assert space.keys == ["p1", "p3"]

    assert isinstance(space._params_config["p1"], IntParameter)
    assert isinstance(space._params_config["p3"], IntParameter)

    point1 = {"p1": 2, "p3": 0}
    target1 = 2
    space.probe(point1)

    point2 = {"p1": 1, "p3": -1}
    target2 = 0
    space.probe(point2)

    assert (space.params[0] == np.fromiter(point1.values(), dtype=float)).all()
    assert (space.params[1] == np.fromiter(point2.values(), dtype=float)).all()

    assert (space.target == np.array([target1, target2])).all()

    p1 = space._params_config["p1"]
    assert p1.to_float(0) == 0.0
    assert p1.to_float(np.array(2)) == 2.0
    assert p1.to_float(3) == 3.0

    assert p1.kernel_transform(0) == 0.0
    assert p1.kernel_transform(2.3) == 2.0
    assert p1.kernel_transform(np.array([1.3, 3.6, 7.2])) == pytest.approx(np.array([1, 4, 7]))


def test_categorical_kernel_transform_preserves_batch_rows():
    parameter = CategoricalParameter("x", ["a", "b", "c"])
    values = np.array([[0.2, 0.8, 0.1], [0.9, 0.1, 0.2], [0.1, 0.2, 0.7], [0.2, 0.8, 0.1]])
    expected = np.eye(3)[[1, 0, 2, 1]]
    np.testing.assert_array_equal(parameter.kernel_transform(values), expected)
    kernel = wrap_kernel(kernels.RBF(length_scale=1.0), parameter.kernel_transform)
    np.testing.assert_allclose(kernel(values), kernels.RBF(length_scale=1.0)(expected))
    np.testing.assert_allclose(
        kernel(values, values[:2]), kernels.RBF(length_scale=1.0)(expected, expected[:2])
    )
    np.testing.assert_array_equal(parameter.kernel_transform(values[:1]), expected[:1])


def test_cat_parameters():
    fruit_ratings = {"apple": 1.0, "banana": 2.0, "mango": 5.0, "honeydew melon": -10.0, "strawberry": np.pi}

    def target_func(fruit: str):
        return fruit_ratings[fruit]

    fruits = ("apple", "banana", "mango", "honeydew melon", "strawberry")
    pbounds = {"fruit": ("apple", "banana", "mango", "honeydew melon", "strawberry")}
    space = TargetSpace(target_func, pbounds)

    assert space.dim == len(fruits)
    assert space.empty
    assert space.keys == ["fruit"]

    assert isinstance(space._params_config["fruit"], CategoricalParameter)

    assert space.bounds.shape == (len(fruits), 2)
    assert (space.bounds[:, 0] == np.zeros(len(fruits))).all()
    assert (space.bounds[:, 1] == np.ones(len(fruits))).all()

    point1 = {"fruit": "banana"}
    target1 = 2.0
    space.probe(point1)

    point2 = {"fruit": "honeydew melon"}
    target2 = -10.0
    space.probe(point2)

    assert (space.params[0] == np.array([0, 1, 0, 0, 0])).all()
    assert (space.params[1] == np.array([0, 0, 0, 1, 0])).all()

    assert (space.target == np.array([target1, target2])).all()

    p1 = space._params_config["fruit"]
    for i, fruit in enumerate(fruits):
        assert (p1.to_float(fruit) == np.eye(5)[i]).all()

    assert (p1.kernel_transform(np.array([0.8, 0.2, 0.3, 0.5, 0.78])) == np.array([1, 0, 0, 0, 0])).all()
    assert (p1.kernel_transform(np.array([0.78, 0.2, 0.3, 0.5, 0.8])) == np.array([0, 0, 0, 0, 1.0])).all()


def test_stored_nan_category_round_trips():
    parameter = CategoricalParameter("x", ["other", float("nan")])
    encoded = np.array([0.0, 1.0])
    category = parameter.to_param(encoded)

    np.testing.assert_array_equal(parameter.to_float(category), encoded)


@pytest.mark.parametrize(
    ("categories", "dtype"),
    [
        (array("d", [1.0, np.nan, 2.0]), float),
        (np.array([1.0, np.nan, 2.0], dtype=np.float32), np.float32),
        (np.array([1.0, np.nan, 2.0]), np.float64),
    ],
)
def test_array_nan_category_round_trips(categories, dtype):
    space = TargetSpace(None, {"x": categories})
    encoded = np.array([0.0, 1.0, 0.0])
    params = space.array_to_params(encoded)

    assert isinstance(params["x"], dtype)
    assert np.isnan(params["x"])
    np.testing.assert_array_equal(space.params_to_array(params), encoded)


def test_probe_rejects_unknown_category_before_evaluating_target():
    def target_func(fruit):
        pytest.fail(f"Unexpected evaluation for {fruit!r}")

    space = TargetSpace(target_func, {"fruit": ("apple", "banana")})
    with pytest.raises(ValueError, match="Unknown category 'pear' for parameter 'fruit'"):
        space.probe({"fruit": "pear"})
    assert space.empty


def test_register_rejects_unknown_category_without_changing_observations():
    optimizer = BayesianOptimization(None, {"fruit": ("apple", "banana")}, verbose=0)
    optimizer.register({"fruit": "apple"}, target=1.0)

    with pytest.raises(ValueError, match="Unknown category 'pear' for parameter 'fruit'"):
        optimizer.register({"fruit": "pear"}, target=2.0)
    assert optimizer.res == [{"target": 1.0, "params": {"fruit": "apple"}}]


def test_cateogrical_valid_bounds():
    pbounds = {"fruit": ("apple", "banana", "mango", "honeydew melon", "banana", "strawberry")}
    with pytest.raises(ValueError):
        TargetSpace(None, pbounds)

    pbounds = {"fruit": ("apple",)}
    with pytest.raises(ValueError):
        TargetSpace(None, pbounds)


def test_to_string():
    pbounds = {"p1": (0, 1), "p2": (1, 2)}
    space = TargetSpace(None, pbounds)

    assert space._params_config["p1"].to_string(0.2, 5) == "0.2  "
    assert space._params_config["p2"].to_string(1.5, 5) == "1.5  "
    assert space._params_config["p1"].to_string(0.2, 3) == "0.2"
    assert space._params_config["p2"].to_string(np.pi, 5) == "3.141"
    assert space._params_config["p1"].to_string(1e-5, 6) == "1e-05 "
    assert space._params_config["p2"].to_string(-1e-5, 6) == "-1e-05"
    assert space._params_config["p1"].to_string(1e-15, 5) == "1e-15"
    assert space._params_config["p1"].to_string(-1.2e-15, 7) == "-1.2..."

    pbounds = {"p1": (0, 5, int), "p3": (-1, 3, int)}
    space = TargetSpace(None, pbounds)

    assert space._params_config["p1"].to_string(2, 5) == "2    "
    assert space._params_config["p3"].to_string(0, 5) == "0    "
    assert space._params_config["p1"].to_string(2, 3) == "2  "
    assert space._params_config["p3"].to_string(-1, 5) == "-1   "
    assert space._params_config["p1"].to_string(123456789, 6) == "123..."

    pbounds = {"fruit": ("apple", "banana", "mango", "honeydew melon", "strawberry")}
    space = TargetSpace(None, pbounds)

    assert space._params_config["fruit"].to_string("apple", 5) == "apple"
    assert space._params_config["fruit"].to_string("banana", 5) == "ba..."
    assert space._params_config["fruit"].to_string("mango", 5) == "mango"
    assert space._params_config["fruit"].to_string("honeydew melon", 10) == "honeyde..."
    assert space._params_config["fruit"].to_string("strawberry", 10) == "strawberry"


def test_preconstructed_parameter():
    pbounds = {"p1": (0, 1), "p2": (1, 2), "p3": IntParameter("p3", (-1, 3))}

    def target_func(p1, p2, p3):
        return p1 + p2 + p3

    optimizer1 = BayesianOptimization(target_func, pbounds)

    pbounds = {"p1": (0, 1), "p2": (1, 2), "p3": (-1, 3, int)}
    optimizer2 = BayesianOptimization(target_func, pbounds)

    assert optimizer1.space.keys == optimizer2.space.keys
    assert (optimizer1.space.bounds == optimizer2.space.bounds).all()
    assert optimizer1.space._params_config["p3"].to_float(2) == 2.0


def test_integration_mixed_optimization():
    fruit_ratings = {"apple": 1.0, "banana": 2.0, "mango": 5.0, "honeydew melon": -10.0, "strawberry": np.pi}

    pbounds = {
        "p1": (0, 1),
        "p2": (1, 2),
        "p3": (-1, 3, int),
        "fruit": ("apple", "banana", "mango", "honeydew melon", "strawberry"),
    }

    def target_func(p1, p2, p3, fruit):
        return p1 + p2 + p3 + fruit_ratings[fruit]

    optimizer = BayesianOptimization(target_func, pbounds)
    optimizer.maximize(init_points=2, n_iter=10)


def test_integration_mixed_optimization_with_constraints():
    fruit_ratings = {"apple": 1.0, "banana": 2.0, "mango": 5.0, "honeydew melon": -10.0, "strawberry": np.pi}

    pbounds = {
        "p1": (0, 1),
        "p2": (1, 2),
        "p3": (-1, 3, int),
        "fruit": ("apple", "banana", "mango", "honeydew melon", "strawberry"),
    }

    def target_func(p1, p2, p3, fruit):
        return p1 + p2 + p3 + fruit_ratings[fruit]

    def constraint_func(p1, p2, p3, fruit):
        return (p1 + p2 + p3 - fruit_ratings[fruit]) ** 2

    constraint = NonlinearConstraint(constraint_func, 0, 4.0)

    optimizer = BayesianOptimization(target_func, pbounds, constraint=constraint)
    init_points = [
        {"p1": 0.5, "p2": 1.5, "p3": 1, "fruit": "banana"},
        {"p1": 0.5, "p2": 1.5, "p3": 2, "fruit": "mango"},
    ]
    for p in init_points:
        optimizer.register(p, target=target_func(**p), constraint_value=constraint_func(**p))
    optimizer.maximize(init_points=0, n_iter=2)


def test_wrapped_kernel_fit():
    pbounds = {"p1": (0, 1), "p2": (1, 10, int)}
    space = TargetSpace(None, pbounds)

    space.register(space.random_sample(0), 1.0)
    space.register(space.random_sample(1), 5.0)

    kernel = wrap_kernel(kernels.Matern(nu=2.5, length_scale=1e5), space.kernel_transform)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, n_restarts_optimizer=5)

    gp.fit(space.params, space.target)

    assert gp.kernel_.length_scale != 1e5


def test_combined_wrapped_kernel_fit():
    pbounds = {"p1": (0, 1), "p2": (1, 10, int)}
    space = TargetSpace(None, pbounds)

    space.register(space.random_sample(0), 1.0)
    space.register(space.random_sample(1), 5.0)

    kernel_fct = kernels.Matern(nu=2.5, length_scale=1e5) + kernels.WhiteKernel(noise_level=1.0)
    kernel = wrap_kernel(kernel_fct, space.kernel_transform)
    gp = GaussianProcessRegressor(kernel=kernel, alpha=1e-6, n_restarts_optimizer=5)

    gp.fit(space.params, space.target)


@pytest.mark.parametrize(
    "bounds", [(5.0, -5.0), (float("nan"), 5.0), (-5.0, float("inf")), (float("-inf"), 5.0)]
)
def test_float_parameter_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError, match="parameter 'x'"):
        FloatParameter("x", bounds)


@pytest.mark.parametrize("bounds", [(5, -5), (float("nan"), 5), (-5, float("inf"))])
def test_int_parameter_rejects_invalid_bounds(bounds):
    with pytest.raises(ValueError, match="parameter 'x'"):
        IntParameter("x", bounds)


def test_inverted_pbounds_rejected_before_evaluating_objective():
    calls = []

    def target_func(x):
        calls.append(x)
        return -(x**2)

    with pytest.raises(ValueError, match="parameter 'x'"):
        BayesianOptimization(target_func, {"x": (5, -5)}, verbose=0)
    assert calls == []


def test_equal_bounds_are_allowed():
    assert FloatParameter("x", (1.0, 1.0)).bounds.tolist() == [1.0, 1.0]
    assert IntParameter("x", (1, 1)).bounds.tolist() == [1, 1]


@pytest.mark.parametrize("bounds", [(1.0,), (1.0, 2.0, 3.0)])
def test_float_parameter_rejects_bounds_that_are_not_a_pair(bounds):
    with pytest.raises(ValueError, match="must be a \\(lower, upper\\) pair"):
        FloatParameter("x", bounds)


@pytest.mark.parametrize("bounds", [(1,), (1, 2, 3)])
def test_int_parameter_rejects_bounds_that_are_not_a_pair(bounds):
    with pytest.raises(ValueError, match="must be a \\(lower, upper\\) pair"):
        IntParameter("x", bounds)


@pytest.mark.parametrize("bounds", [("bad",), ("bad", "worse"), (0.0, "bad")])
def test_float_parameter_rejects_non_numeric_bounds(bounds):
    with pytest.raises(ValueError, match="parameter 'x'"):
        FloatParameter("x", bounds)


@pytest.mark.parametrize("bounds", [("a", "b"), (0, "b")])
def test_int_parameter_rejects_non_numeric_bounds(bounds):
    with pytest.raises(ValueError, match="parameter 'x'"):
        IntParameter("x", bounds)
