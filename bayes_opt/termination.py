"""Contains the criteria to stop the optimization before `n_iter` is reached."""

from __future__ import annotations

import math
from dataclasses import dataclass
from numbers import Integral
from typing import TYPE_CHECKING

if TYPE_CHECKING:
    from collections.abc import Sequence


@dataclass(frozen=True, kw_only=True)
class TerminationCriteria:
    """Criteria to stop `BayesianOptimization.maximize` before `n_iter` is reached.

    The criteria are checked before each iteration, once the initial points and all points in the queue are
    evaluated. The optimization stops if one of them is met. At least one of `target_value` and `patience` is
    required.

    Parameters
    ----------
    target_value : float, optional(default=None)
        Stop when the best target value is at least `target_value`.

    patience : int, optional(default=None)
        Stop when the best target value did not improve by more than `min_delta` over the last `patience`
        iterations of this `maximize` call. The initial points do not count as iterations.

    min_delta : float, optional(default=0)
        The total improvement over the last `patience` iterations must be larger than this to continue.

    Warning
    -------
        A long phase without improvement does not mean that the maximum was found. The optimizer may still be
        exploring, so a small `patience` can stop the optimization at a local maximum.

    Examples
    --------
    >>> optimizer.maximize(
    ...     init_points=5, n_iter=100, termination_criteria=TerminationCriteria(patience=20, min_delta=1e-3)
    ... )
    >>> optimizer.termination_reason
    'the best target value did not improve by more than 0.001 over the last 20 iterations'
    """

    target_value: float | None = None
    patience: int | None = None
    min_delta: float = 0.0

    def __post_init__(self) -> None:
        """Validate the criteria."""
        if self.target_value is None and self.patience is None:
            msg = "At least one of `target_value` and `patience` must be given."
            raise ValueError(msg)
        if self.target_value is not None and math.isnan(self.target_value):
            msg = "`target_value` must not be NaN."
            raise ValueError(msg)
        if self.patience is not None and (not isinstance(self.patience, Integral) or self.patience < 1):
            msg = f"`patience` must be a positive integer, got {self.patience!r}."
            raise ValueError(msg)
        if not self.min_delta >= 0:
            msg = f"`min_delta` must not be negative, got {self.min_delta!r}."
            raise ValueError(msg)
        if self.min_delta > 0 and self.patience is None:
            msg = "`min_delta` has no effect without `patience`."
            raise ValueError(msg)

    def get_reason(self, best_targets: Sequence[float]) -> str | None:
        """Return why the optimization should stop.

        Parameters
        ----------
        best_targets : sequence of float
            The best target value before the first iteration, and after each iteration. It is negative
            infinity while there is no valid point.

        Returns
        -------
        str or None
            The reason to stop, or None if no criterion is met.
        """
        best = best_targets[-1]
        if self.target_value is not None and best >= self.target_value:
            return f"the best target value {best} reached {self.target_value}"

        if self.patience is not None and len(best_targets) > self.patience and best > float("-inf"):
            improvement = best - best_targets[-1 - self.patience]
            if improvement <= self.min_delta:
                return (
                    f"the best target value did not improve by more than {self.min_delta} "
                    f"over the last {self.patience} iterations"
                )

        return None
