from __future__ import annotations

import pytest
from scipy.optimize import NonlinearConstraint

from bayes_opt import BayesianOptimization, TerminationCriteria

NO_POINT = float("-inf")


def quadratic(x):
    return -((x - 1) ** 2)


def get_optimizer(f=quadratic, **kwargs):
    return BayesianOptimization(f=f, pbounds={"x": (-5, 5)}, random_state=1, **{"verbose": 0, **kwargs})


@pytest.mark.parametrize(
    ("kwargs", "match"),
    [
        ({}, "At least one"),
        ({"target_value": float("nan")}, "must not be NaN"),
        ({"patience": 0}, "positive integer"),
        ({"patience": 2.5}, "positive integer"),
        ({"patience": 2, "min_delta": -1}, "must not be negative"),
        ({"patience": 2, "min_delta": float("nan")}, "must not be negative"),
        ({"target_value": 1, "min_delta": 1}, "no effect"),
    ],
)
def test_invalid_criteria(kwargs, match):
    with pytest.raises(ValueError, match=match):
        TerminationCriteria(**kwargs)


@pytest.mark.parametrize(
    ("kwargs", "best_targets", "stop"),
    [
        # zero is a valid target value
        ({"target_value": 0}, [-1.0], False),
        ({"target_value": 0}, [-1.0, 0.0], True),
        ({"target_value": 0}, [NO_POINT], False),
        # the first value is from before the first iteration
        ({"patience": 2}, [1.0, 1.0], False),
        ({"patience": 2}, [1.0, 1.0, 1.0], True),
        ({"patience": 2}, [1.0, 1.0, 1.5], False),
        ({"patience": 2}, [1.0, 1.5, 1.5], False),
        ({"patience": 2}, [1.0, 1.5, 1.5, 1.5], True),
        # the improvement is measured over all `patience` iterations
        ({"patience": 2, "min_delta": 0.5}, [1.0, 1.25, 1.5], True),
        ({"patience": 2, "min_delta": 0.5}, [1.0, 1.5, 2.0], False),
        # do not give up before there is a valid point
        ({"patience": 1}, [NO_POINT, NO_POINT, NO_POINT], False),
        ({"patience": 1}, [NO_POINT, 1.0], False),
        # one criterion is enough
        ({"patience": 9, "target_value": 1}, [0.0, 1.0], True),
        ({"patience": 1, "target_value": 9}, [0.0, 0.0], True),
    ],
)
def test_get_reason(kwargs, best_targets, stop):
    reason = TerminationCriteria(**kwargs).get_reason(best_targets)
    assert (reason is not None) == stop


def test_target_value(capsys):
    optimizer = get_optimizer(verbose=2)
    optimizer.maximize(init_points=2, n_iter=30, termination_criteria=TerminationCriteria(target_value=-0.01))

    targets = optimizer.space.target
    assert 2 < len(targets) < 32
    assert targets[-1] >= -0.01
    assert max(targets[:-1]) < -0.01
    assert "reached -0.01" in optimizer.termination_reason
    assert f"Stopped early: {optimizer.termination_reason}.\n" in capsys.readouterr().out


def test_patience(capsys):
    optimizer = get_optimizer(f=lambda x: 0.0)
    criteria = TerminationCriteria(patience=3)
    optimizer.maximize(init_points=4, n_iter=30, termination_criteria=criteria)

    # the initial points do not count
    assert len(optimizer.space) == 4 + 3
    assert "over the last 3 iterations" in optimizer.termination_reason
    assert capsys.readouterr().out == ""

    # the iterations of the previous call do not count
    optimizer.maximize(init_points=0, n_iter=30, termination_criteria=criteria)
    assert len(optimizer.space) == 4 + 3 + 3


def test_queue_is_always_evaluated():
    optimizer = get_optimizer()
    criteria = TerminationCriteria(target_value=-1)
    optimizer.probe({"x": 1.0})
    optimizer.probe({"x": 2.0})
    optimizer.maximize(init_points=2, n_iter=10, termination_criteria=criteria)
    assert len(optimizer.space) == 4

    # the target value was already reached
    optimizer.maximize(init_points=0, n_iter=10, termination_criteria=criteria)
    assert len(optimizer.space) == 4
    assert optimizer.termination_reason is not None

    # the criteria only apply to the call they are passed to
    optimizer.maximize(init_points=0, n_iter=2)
    assert len(optimizer.space) == 6
    assert optimizer.termination_reason is None


def test_unmet_criteria_do_not_change_the_result():
    expected, actual = get_optimizer(), get_optimizer()
    expected.maximize(init_points=2, n_iter=5)
    actual.maximize(
        init_points=2, n_iter=5, termination_criteria=TerminationCriteria(target_value=1, patience=5)
    )
    assert actual.res == expected.res
    assert actual.termination_reason is None


def test_constraint():
    """Points that violate the constraint must not count."""
    constraint = NonlinearConstraint(lambda x: x, -5, 0)
    optimizer = get_optimizer(constraint=constraint)
    # the maximum at x=1 is not allowed, the best allowed value is -1 at x=0
    optimizer.probe({"x": 1.0})
    optimizer.maximize(init_points=2, n_iter=5, termination_criteria=TerminationCriteria(target_value=-0.5))
    assert len(optimizer.space) == 8
    assert optimizer.termination_reason is None
