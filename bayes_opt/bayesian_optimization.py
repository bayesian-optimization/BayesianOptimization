"""Main module.

Holds the `BayesianOptimization` class, which handles the maximization of a
function over a specific target space.
"""

from __future__ import annotations

import json
from collections import deque
from collections.abc import Iterable
from inspect import isabstract
from os import PathLike
from pathlib import Path
from typing import TYPE_CHECKING, Any

import numpy as np
from scipy.optimize import NonlinearConstraint
from sklearn.gaussian_process import GaussianProcessRegressor, kernels
from sklearn.gaussian_process.kernels import Matern

from bayes_opt import acquisition
from bayes_opt.domain_reduction import DomainTransformer
from bayes_opt.logger import ScreenLogger
from bayes_opt.parameter import wrap_kernel
from bayes_opt.target_space import TargetSpace
from bayes_opt.util import ensure_rng

if TYPE_CHECKING:
    from collections.abc import Callable

    from numpy.random import RandomState
    from numpy.typing import NDArray

    from bayes_opt.acquisition import AcquisitionFunction
    from bayes_opt.constraint import ConstraintModel
    from bayes_opt.parameter import BoundsMapping, ParamsType

    Float = np.floating[Any]


# The concrete kernel classes of scikit-learn, by name.
_SKLEARN_KERNELS: dict[str, type[kernels.Kernel]] = {
    name: obj
    for name, obj in vars(kernels).items()
    if isinstance(obj, type) and issubclass(obj, kernels.Kernel) and not isabstract(obj)
}


def _kernel_to_dict(kernel: kernels.Kernel) -> dict[str, Any]:
    """Convert a scikit-learn kernel to a JSON-serializable dictionary.

    Parameters
    ----------
    kernel : kernels.Kernel
        The kernel to convert. May be a (wrapped) kernel or a combination of kernels.

    Returns
    -------
    dict
        Dictionary with the name of the kernel class and its parameters.
    """
    # Kernels are wrapped in a subclass of their type, see `wrap_kernel`.
    kernel_type = type(kernel)
    while "_wrapped_type" in vars(kernel_type):
        kernel_type = kernel_type._wrapped_type
    if _SKLEARN_KERNELS.get(kernel_type.__name__) is not kernel_type:
        msg = (
            f"Cannot save kernel of type {kernel_type.__name__}. Only kernels from"
            " sklearn.gaussian_process.kernels are supported."
        )
        raise TypeError(msg)

    params: dict[str, Any] = {}
    for name, value in kernel.get_params(deep=False).items():
        if isinstance(value, kernels.Kernel):
            params[name] = _kernel_to_dict(value)
        elif isinstance(value, (np.ndarray, np.generic)):
            params[name] = value.tolist()
        else:
            params[name] = value
    return {"type": kernel_type.__name__, "params": params}


def _kernel_from_dict(state: dict[str, Any]) -> kernels.Kernel:
    """Construct a scikit-learn kernel from the output of `_kernel_to_dict`.

    Parameters
    ----------
    state : dict
        Dictionary with the name of the kernel class and its parameters.

    Returns
    -------
    kernels.Kernel
        The reconstructed kernel.
    """
    if "type" not in state:
        # States saved by earlier versions only hold the parameters of a Matern kernel.
        return Matern(**state)

    if state["type"] not in _SKLEARN_KERNELS:
        msg = f"Unknown kernel type {state['type']!r} in saved state."
        raise ValueError(msg)
    # Other parameters can be dictionaries as well, e.g. `pairwise_kernels_kwargs` of PairwiseKernel.
    params = {
        name: _kernel_from_dict(value)
        if isinstance(value, dict) and value.keys() == {"type", "params"}
        else value
        for name, value in state["params"].items()
    }
    return _SKLEARN_KERNELS[state["type"]](**params)


class BayesianOptimization:
    """Handle optimization of a target function over a specific target space.

    This class takes the function to optimize as well as the parameters bounds
    in order to find which values for the parameters yield the maximum value
    using bayesian optimization.

    Parameters
    ----------
    f: function or None.
        Function to be maximized.

    pbounds: dict
        Dictionary with parameters names as keys and a tuple with minimum
        and maximum values.

    acquisition_function: AcquisitionFunction, optional(default=None)
            The acquisition function to use for suggesting new points to evaluate.
            If None, defaults to UpperConfidenceBound for unconstrained problems
            and ExpectedImprovement for constrained problems.

    constraint: NonlinearConstraint.
        Note that the names of arguments of the constraint function and of
        f need to be the same.

    random_state: int or numpy.random.RandomState, optional(default=None)
        If the value is an integer, it is used as the seed for creating a
        numpy.random.RandomState. Otherwise the random state provided is used.
        When set to None, an unseeded random state is generated.

    verbose: int, optional(default=2)
        The level of verbosity.

    bounds_transformer: DomainTransformer, optional(default=None)
        If provided, the transformation is applied to the bounds.

    allow_duplicate_points: bool, optional (default=False)
        If True, the optimizer will allow duplicate points to be registered.
        This behavior may be desired in high noise situations where repeatedly probing
        the same point will give different answers. In other situations, the acquisition
        may occasionally generate a duplicate point.
    """

    def __init__(
        self,
        f: Callable[..., float] | None,
        pbounds: BoundsMapping,
        acquisition_function: AcquisitionFunction | None = None,
        constraint: NonlinearConstraint | None = None,
        random_state: int | RandomState | None = None,
        verbose: int = 2,
        bounds_transformer: DomainTransformer | None = None,
        allow_duplicate_points: bool = False,
    ):
        self._random_state = ensure_rng(random_state)
        self._allow_duplicate_points = allow_duplicate_points
        self._queue: deque[ParamsType] = deque()

        if acquisition_function is None:
            if constraint is None:
                self._acquisition_function = acquisition.UpperConfidenceBound(kappa=2.576)
            else:
                self._acquisition_function = acquisition.ExpectedImprovement(xi=0.01)
        else:
            self._acquisition_function = acquisition_function

        # Data structure containing the function to be optimized, the
        # bounds of its domain, and a record of the evaluations we have
        # done so far
        self._space = TargetSpace(
            f,
            pbounds,
            constraint=constraint,
            random_state=random_state,
            allow_duplicate_points=self._allow_duplicate_points,
        )
        if constraint is None:
            self.is_constrained = False
        else:
            self.is_constrained = True

        # Internal GP regressor
        self._gp = GaussianProcessRegressor(
            kernel=wrap_kernel(Matern(nu=2.5), transform=self._space.kernel_transform),
            alpha=1e-6,
            normalize_y=True,
            n_restarts_optimizer=5,
            random_state=self._random_state,
        )

        self._verbose = verbose
        self._bounds_transformer = bounds_transformer
        if self._bounds_transformer:
            if not isinstance(self._bounds_transformer, DomainTransformer):
                msg = "The transformer must be an instance of DomainTransformer"
                raise TypeError(msg)
            self._bounds_transformer.initialize(self._space)

        # Initialize logger
        self.logger = ScreenLogger(verbose=self._verbose, is_constrained=self.is_constrained)

    @property
    def space(self) -> TargetSpace:
        """Return the target space associated with the optimizer."""
        return self._space

    @property
    def acquisition_function(self) -> AcquisitionFunction:
        """Return the acquisition function associated with the optimizer."""
        return self._acquisition_function

    @property
    def constraint(self) -> ConstraintModel | None:
        """Return the constraint associated with the optimizer, if any."""
        if self.is_constrained:
            return self._space.constraint
        return None

    @property
    def max(self) -> dict[str, Any] | None:
        """Get maximum target value found and corresponding parameters.

        See `TargetSpace.max` for more information.
        """
        return self._space.max()

    @property
    def res(self) -> list[dict[str, Any]]:
        """Get all target values and constraint fulfillment for all parameters.

        See `TargetSpace.res` for more information.
        """
        return self._space.res()

    def predict(
        self,
        params: dict[str, Any] | Iterable[dict[str, Any]],
        return_std=False,
        return_cov=False,
        fit_gp=True,
    ) -> float | NDArray[Float] | tuple[float | NDArray[Float], float | NDArray[Float]]:
        """Predict the target function value at given parameters.

        Parameters
        ---------
        params: dict or iterable of dicts
            The parameters where the prediction is made.

        return_std: bool, optional(default=False)
            If True, the standard deviation of the prediction is returned.

        return_cov: bool, optional(default=False)
            If True, the covariance of the prediction is returned.

        fit_gp: bool, optional(default=True)
            If True, the internal Gaussian Process model is fitted before
            making the prediction.

        Returns
        -------
        mean: float or np.ndarray
            The predicted mean of the target function at the given parameters.
            When params is a dict, returns a scalar. When params is an iterable,
            returns a 1D array.

        std_or_cov: float or np.ndarray (only if return_std or return_cov is True)
            The predicted standard deviation or covariance of the target function
            at the given parameters.
        """
        # Validate param types
        if isinstance(params, dict):
            params_array = self._space.params_to_array(params).reshape(1, -1)
            single_param = True
        elif isinstance(params, Iterable) and not isinstance(params, str):
            # convert iterable of dicts to 2D array
            params_array = np.array([self._space.params_to_array(p) for p in params])
            single_param = False
        else:
            msg = f"params must be a dict or iterable of dicts, got {type(params).__name__}"
            raise TypeError(msg)

        # Validate mutual exclusivity of return_std and return_cov
        if return_std and return_cov:
            msg = "return_std and return_cov cannot both be True"
            raise ValueError(msg)

        if fit_gp:
            if len(self._space) == 0:
                msg = (
                    "The Gaussian Process model cannot be fitted with zero observations. To use predict(), "
                    "without fitting the GP, set fit_gp=False. The predictions will then be made using the "
                    "GP prior."
                )
                raise RuntimeError(msg)
            self.acquisition_function._fit_gp(self._gp, self._space)

        res = self._gp.predict(params_array, return_std=return_std, return_cov=return_cov)

        if return_std or return_cov:
            mean, std_or_cov = res
        else:
            mean = res

        # Shape semantics: dict input returns scalars, list input returns arrays
        # Ensure list input always returns arrays (convert scalar to 1D if needed)
        if not single_param and mean.ndim == 0:
            mean = np.atleast_1d(mean)
        # ruff complains when nesting conditionals, so this three-way split is necessary
        if not single_param and (return_std or return_cov) and std_or_cov.ndim == 0:
            std_or_cov = np.atleast_1d(std_or_cov)

        if single_param and mean.ndim > 0:
            mean = mean[0]
        if single_param and return_std and std_or_cov.ndim > 0:
            std_or_cov = std_or_cov[0]

        if return_std or return_cov:
            return mean, std_or_cov
        return mean

    def register(
        self, params: ParamsType, target: float, constraint_value: float | NDArray[Float] | None = None
    ) -> None:
        """Register an observation with known target.

        Parameters
        ----------
        params: dict or list
            The parameters associated with the observation.

        target: float
            Value of the target function at the observation.

        constraint_value: float or None
            Value of the constraint function at the observation, if any.
        """
        self._space.register(params, target, constraint_value)
        self.logger.log_optimization_step(
            self._space.keys, self._space.res()[-1], self._space.params_config, self.max
        )

    def probe(self, params: ParamsType, lazy: bool = True) -> None:
        """Evaluate the function at the given points.

        Useful to guide the optimizer.

        Parameters
        ----------
        params: dict or list
            The parameters where the optimizer will evaluate the function.

        lazy: bool, optional(default=True)
            If True, the optimizer will evaluate the points when calling
            maximize(). Otherwise it will evaluate it at the moment.
        """
        if lazy:
            self._queue.append(params)
        else:
            self._space.probe(params)
            self.logger.log_optimization_step(
                self._space.keys, self._space.res()[-1], self._space.params_config, self.max
            )

    def random_sample(self, n: int = 1) -> list[dict[str, float | NDArray[Float]]]:
        """Generate a random sample of parameters from the target space.

        Parameters
        ----------
        n: int, optional(default=1)
            Number of random samples to generate.

        Returns
        -------
        list of dict
            List of randomly sampled parameters.
        """
        return [
            self._space.array_to_params(self._space.random_sample(random_state=self._random_state))
            for _ in range(n)
        ]

    def suggest(self) -> dict[str, float | NDArray[Float]]:
        """Suggest a promising point to probe next."""
        if len(self._space) == 0:
            return self.random_sample(1)[0]

        # Finding argmax of the acquisition function.
        suggestion = self._acquisition_function.suggest(
            gp=self._gp, target_space=self._space, fit_gp=True, random_state=self._random_state
        )

        return self._space.array_to_params(suggestion)

    def _prime_queue(self, init_points: int) -> None:
        """Ensure the queue is not empty.

        Parameters
        ----------
        init_points: int
            Number of parameters to prime the queue with.
        """
        if not self._queue and self._space.empty:
            init_points = max(init_points, 1)

        self._queue.extend(self.random_sample(init_points))

    def maximize(self, init_points: int = 5, n_iter: int = 25) -> None:
        r"""
        Maximize the given function over the target space.

        Parameters
        ----------
        init_points : int, optional(default=5)
            Number of random points to probe before starting the optimization.

        n_iter: int, optional(default=25)
            Number of iterations where the method attempts to find the maximum
            value.

        Warning
        -------
            The maximize loop only fits the GP when suggesting a new point to
            probe based on the acquisition function. This means that the GP may
            not be fitted on all points registered to the target space when the
            method completes. If you intend to use the GP model after the
            optimization routine, make sure to call predict() with fit_gp=True.

        """
        # Log optimization start
        self.logger.log_optimization_start(self._space.keys)

        # Prime the queue with random points
        self._prime_queue(init_points)

        iteration = 0
        while self._queue or iteration < n_iter:
            try:
                x_probe = self._queue.popleft()
            except IndexError:
                x_probe = self.suggest()
                iteration += 1
            self.probe(x_probe, lazy=False)

            if self._bounds_transformer and iteration > 0:
                # The bounds transformer should only modify the bounds after
                # the init_points points (only for the true iterations)
                self.set_bounds(self._bounds_transformer.transform(self._space))

        # Log optimization end
        self.logger.log_optimization_end()

    def set_bounds(self, new_bounds: BoundsMapping) -> None:
        """Modify the bounds of the search space.

        Parameters
        ----------
        new_bounds : dict
            A dictionary with the parameter name and its new bounds
        """
        self._space.set_bounds(new_bounds)

    def set_gp_params(self, **params: Any) -> None:
        """Set parameters of the internal Gaussian Process Regressor."""
        if "kernel" in params:
            params["kernel"] = wrap_kernel(kernel=params["kernel"], transform=self._space.kernel_transform)
        self._gp.set_params(**params)

    def _state_to_dict(self) -> dict[str, Any]:
        """Convert optimizer state to a dictionary.

        Returns
        -------
        dict
            Dictionary containing the complete optimizer state.
        """
        random_state = None
        if self._random_state is not None:
            state_dict = self._random_state.get_state(legacy=False)
            random_state = {
                "bit_generator": state_dict["bit_generator"],
                "state": state_dict["state"]["key"].tolist(),
                "pos": state_dict["state"]["pos"],
                "has_gauss": state_dict["has_gauss"],
                "cached_gaussian": state_dict["gauss"],
            }

        # Get constraint values if they exist
        constraint_values = self._space._constraint_values.tolist() if self.is_constrained else None
        acquisition_params = self._acquisition_function.get_acquisition_params()
        return {
            "pbounds": {key: self._space._bounds[i].tolist() for i, key in enumerate(self._space.keys)},
            # Add current transformed bounds if using bounds transformer
            "transformed_bounds": (self._space.bounds.tolist() if self._bounds_transformer else None),
            "keys": self._space.keys,
            "params": np.array(self._space.params).tolist(),
            "target": self._space.target.tolist(),
            "constraint_values": constraint_values,
            "gp_params": {
                "kernel": _kernel_to_dict(self._gp.kernel),
                "alpha": self._gp.alpha,
                "normalize_y": self._gp.normalize_y,
                "n_restarts_optimizer": self._gp.n_restarts_optimizer,
            },
            "allow_duplicate_points": self._allow_duplicate_points,
            "verbose": self._verbose,
            "random_state": random_state,
            "acquisition_params": acquisition_params,
        }

    def _load_state_dict(self, state: dict[str, Any]) -> None:
        """Load optimizer state from a dictionary.

        Parameters
        ----------
        state : dict
            Dictionary containing the optimizer state.
        """
        if state["keys"] != self._space.keys:
            msg = "Saved state must have the same parameter keys in the same order as the optimizer."
            raise ValueError(msg)

        if self.is_constrained != (state["constraint_values"] is not None):
            msg = "Saved state and optimizer must both be constrained or both be unconstrained."
            raise ValueError(msg)

        params_array = np.asarray(state["params"], dtype=np.float64)
        target_array = np.asarray(state["target"], dtype=np.float64)
        constraint_array = (
            np.array(state["constraint_values"]) if state["constraint_values"] is not None else None
        )

        for i in range(len(params_array)):
            params = self._space.array_to_params(params_array[i])
            target = target_array[i]
            constraint = constraint_array[i] if constraint_array is not None else None
            self.register(params=params, target=target, constraint_value=constraint)

        self._acquisition_function.set_acquisition_params(state["acquisition_params"])

        if state.get("transformed_bounds") and self._bounds_transformer:
            bounds = np.asarray(state["transformed_bounds"])
            # Discrete parameters keep their typed domains; a categorical
            # parameter can occupy several rows of the encoded bounds.
            new_bounds = {
                key: bounds[mask][0]
                for key, mask in self._space.masks.items()
                if not np.array_equal(bounds[mask], self._space.bounds[mask])
            }
            self._space.set_bounds(new_bounds)
            self._bounds_transformer.initialize(self._space)

        # Construct the GP kernel
        kernel = _kernel_from_dict(state["gp_params"]["kernel"])
        # Re-construct the GP parameters
        gp_params = {k: v for k, v in state["gp_params"].items() if k != "kernel"}
        gp_params["kernel"] = kernel

        # Set the GP parameters
        self.set_gp_params(**gp_params)

        if len(self._space):
            self._gp.fit(self._space.params, self._space.target)

        if state["random_state"] is not None:
            random_state_tuple = (
                state["random_state"]["bit_generator"],
                np.array(state["random_state"]["state"], dtype=np.uint32),
                state["random_state"]["pos"],
                state["random_state"]["has_gauss"],
                state["random_state"]["cached_gaussian"],
            )
            self._random_state.set_state(random_state_tuple)

    def save_state(self, path: str | PathLike[str]) -> None:
        """Save complete state for reconstruction of the optimizer.

        Parameters
        ----------
        path : str or PathLike
            Path to save the optimization state
        """
        # Serialize first, so that a failure does not truncate an existing file.
        state = json.dumps(self._state_to_dict(), indent=2)
        with Path(path).open("w") as f:
            f.write(state)

    def load_state(self, path: str | PathLike[str]) -> None:
        """Load optimizer state from a JSON file.

        Parameters
        ----------
        path : str or PathLike
            Path to the JSON file containing the optimizer state.

        Raises
        ------
        ValueError
            If the parameter keys or their order differ, or if only one of
            the saved and current optimizers is constrained.
        """
        with Path(path).open("r") as file:
            state = json.load(file)
        self._load_state_dict(state)
