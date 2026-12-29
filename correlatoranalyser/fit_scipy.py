"""Least-squares fits with scipy.optimize.least_squares as the minimiser."""
import warnings
from collections.abc import Callable

import multiprocess as mp
import numpy as np
from scipy.optimize import OptimizeResult, least_squares

from .data import Data
from .fit_helper import _attach_gamma_response, _import_resample_fits, _scipy_failure
from .fit_helper import _compute_cov_inv, _get_abscissa, _get_p0, _get_prior_seed, _resample_priors, _validate_inputs
from .fitResult import FitResult
from .prior import Prior

_ALGORITHMS = ("lm", "trf", "dogbox")


def _build_bounds(param_names: list[str], limits: dict | None) -> tuple[np.ndarray, np.ndarray]:
    """
    Translate limits to the bounds of least_squares.

    Parameters
    ----------
    param_names : list[str]
        Fit parameters; limits of other parameters are ignored.
    limits : dict | None
        ``{name: (lower, upper)}`` with None for no limit.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Lower and upper bounds, infinite where there is no limit.
    """
    pairs = [(limits or {}).get(key) or (None, None) for key in param_names]
    lower = np.array([-np.inf if low is None else low for low, _ in pairs], dtype=float)
    upper = np.array([np.inf if up is None else up for _, up in pairs], dtype=float)
    return lower, upper


def _validate_algorithm(
    algorithm: str, start_vals: dict, bounds: tuple[np.ndarray, np.ndarray], n_residuals: int
) -> None:
    """
    Raise ValueError for settings least_squares rejects; in a resample fit its own error would only give nan.

    Parameters
    ----------
    algorithm : str
        Method of least_squares.
    start_vals : dict
        Start values of all parameters.
    bounds : tuple[np.ndarray, np.ndarray]
        Lower and upper bounds.
    n_residuals : int
        Number of data points plus priors.
    """
    if algorithm not in _ALGORITHMS:
        raise ValueError(f"algorithm must be one of {list(_ALGORITHMS)}, got {algorithm!r}")
    if algorithm == "lm":
        if np.any(np.isfinite(bounds)):
            raise ValueError("algorithm='lm' does not support limits. Use algorithm='trf' or 'dogbox'.")
        if n_residuals < len(start_vals):
            raise ValueError(
                f"algorithm='lm' needs at least as many data points and priors ({n_residuals}) as parameters "
                f"({len(start_vals)}). Use algorithm='trf' or 'dogbox'."
            )
    for (key, value), low, up in zip(start_vals.items(), *bounds):
        if not low <= value <= up:
            raise ValueError(f"The start value {key} = {value} is outside its limits ({low}, {up}).")


def _build_residuals(
    abscissa: np.ndarray,
    y_data: np.ndarray,
    whiten: np.ndarray,
    model: Callable,
    param_names: list[str],
    priors: dict[str, Prior] | None = None,
) -> tuple[Callable, Callable | str]:
    """
    Residual vector whose square is the chi2, and its Jacobian.

    Parameters
    ----------
    abscissa : np.ndarray
        Abscissa of the fit.
    y_data : np.ndarray
        Data of shape (Ny,).
    whiten : np.ndarray
        Matrix L with L^T L = W, the weight matrix of the chi2.
    model : Callable
        Model function; its attribute grad of shape (Np, Ny) is used if present.
    param_names : list[str]
        Order of the parameters.
    priors : dict[str, Prior] | None
        Priors, each appends one residual.

    Returns
    -------
    tuple[Callable, Callable | str]
        ``residuals(theta)`` of shape (Ny + Npriors,) and ``jacobian(theta)`` of shape (Ny + Npriors, Np), or
        '2-point' for a model without grad.
    """
    priors = priors or {}

    def residuals(theta: np.ndarray) -> np.ndarray:
        """Return the whitened data residuals followed by the prior residuals."""
        params = dict(zip(param_names, theta))
        data_part = whiten @ (y_data - model(abscissa, params))
        return np.append(data_part, [p.residual(params[key]) for key, p in priors.items()])

    def jacobian(theta: np.ndarray) -> np.ndarray:
        """Return the derivative of the residuals."""
        params = dict(zip(param_names, theta))
        data_part = -whiten @ np.asarray(model.grad(abscissa, params), dtype=float).reshape(len(param_names), -1).T
        prior_part = np.zeros((len(priors), len(param_names)))
        for i, (key, p) in enumerate(priors.items()):
            prior_part[i, param_names.index(key)] = p.residual_grad(params[key])
        return np.vstack([data_part, prior_part])

    return residuals, jacobian if hasattr(model, "grad") else "2-point"


def _execute_fit(nres: int | None, fit_args: dict) -> tuple[int | None, OptimizeResult | None, Exception | None]:
    """
    Run one least_squares fit.

    Parameters
    ----------
    nres : int | None
        Resample index, None for the central value.
    fit_args : dict
        Keyword arguments of least_squares.

    Returns
    -------
    tuple[int | None, OptimizeResult | None, Exception | None]
        Resample index, result and error; one of the last two is None.
    """
    try:
        return nres, least_squares(**fit_args), None
    except Exception as error:
        return nres, None, error


def fit_scipy(
    *,
    abscissa: Data | np.ndarray,
    ordinate: Data,
    central_value_fit: bool = True,
    central_value_fit_correlated: bool = False,
    resample_fit: bool = False,
    resample_fit_correlated: bool = False,
    model: Callable | None = None,
    prior: dict[str, Prior] | None = None,
    resample_prior: bool = False,
    prior_seed: int | None = None,
    p0: dict | None = None,
    limits: dict | None = None,
    svdcut: float | None = None,
    logGBF_mode: str | None = None,
    algorithm: str = "lm",
    maxiter: int = 10_000,
    tolerance: float = 1e-8,
    Nproc: int | None = None,
) -> FitResult:
    r"""
    Fit using scipy.optimize.least_squares as the minimiser.

    Parameters
    ----------
    abscissa : Data | np.ndarray
        Independent variable(s). If Data, resamples are used for resample fits.
    ordinate : Data
        Dependent variable with resample information.
    central_value_fit : bool
        Fit the central value (mean) of the ordinate. (default: True)
    central_value_fit_correlated : bool
        Use the full covariance matrix for the central value fit. (default: False)
    resample_fit : bool
        Fit every resample. (default: False)
    resample_fit_correlated : bool
        Use the full covariance matrix for resample fits. (default: False)
    model : callable
        Model function with signature ``model(abscissa, params_dict) -> np.ndarray``. If it has an attribute
        ``grad``, this replaces the finite-difference Jacobian.
    prior : dict[str, Prior] | None
        Priors keyed by parameter name; they may cover only part of the parameters.
    resample_prior : bool
        Randomise the prior centres on every resample (see ``fit_helper._resample_priors``). (default: False)
    prior_seed : int | None
        Seed of the prior-centre randomisation; None -> global ``prior.PRIOR_SEED``. (default: None)
    p0 : dict | None
        Initial parameter values. Take precedence over the prior centres.
    limits : dict | None
        Parameter bounds, e.g. ``{"E0": (0, None)}``. Not supported by ``algorithm='lm'``.
    svdcut : float | None
        Relative SVD cut applied to the covariance matrix for correlated fits.
    logGBF_mode : str | None
        Data covariance in ``FitResult.logGBF``: None (omit ln det Sigma_y), 'diag' or 'full'. (default: None)
    algorithm : str
        ``method`` of least_squares: 'lm' (Levenberg-Marquardt), 'trf' (trust region reflective) or 'dogbox'.
        (default: 'lm')
    maxiter : int
        Maximum number of residual evaluations (``max_nfev``). (default: 10 000)
    tolerance : float
        ``ftol``, ``xtol`` and ``gtol`` of least_squares; the fit stops when one of them is met. (default: 1e-8)
    Nproc : int | None
        Number of parallel processes for resample fits. Serial if None.

    Returns
    -------
    FitResult
    """
    if not (central_value_fit or resample_fit):
        raise ValueError("At least one of central_value_fit or resample_fit must be True.")

    _validate_inputs(abscissa, ordinate, model, prior, p0)

    Nres = ordinate.Nresample
    Ndata = int(np.prod(ordinate.shape))
    start_vals = _get_p0(prior, p0)
    param_names = list(start_vals)
    bounds = _build_bounds(param_names, limits)
    _validate_algorithm(algorithm, start_vals, bounds, Ndata + len(prior or {}))

    # Weight matrix W and whitening matrix L, L^T L = W, for correlated (True) and uncorrelated (False) fits
    weights = {False: (np.diag(1.0 / ordinate.serr**2), np.diag(1.0 / ordinate.serr))}
    if (central_value_fit and central_value_fit_correlated) or (resample_fit and resample_fit_correlated):
        cov_inv, LT = _compute_cov_inv(ordinate, svdcut)
        weights[True] = (cov_inv, np.linalg.cholesky(cov_inv).T if LT is None else LT)

    fit_result = FitResult(
        abscissa=abscissa,
        Nresample=Nres if resample_fit else None,
        resample_type=ordinate.resample_type if resample_fit else None,
        logGBF_mode=logGBF_mode,
    )

    def fit_args(x: np.ndarray, y: np.ndarray, correlated: bool, priors: dict[str, Prior] | None) -> dict:
        """Return the arguments of least_squares for one fit."""
        fun, jac = _build_residuals(x, y, weights[correlated][1], model, param_names, priors)
        return dict(
            fun=fun, jac=jac, x0=np.array(list(start_vals.values()), dtype=float), bounds=bounds, method=algorithm,
            x_scale="jac", ftol=tolerance, xtol=tolerance, gtol=tolerance, max_nfev=maxiter,
        )

    if central_value_fit:
        x_cv = _get_abscissa(abscissa)
        W = weights[central_value_fit_correlated][0]
        _, result, error = _execute_fit(None, fit_args(x_cv, ordinate.mean, central_value_fit_correlated, prior))
        if error is not None:
            raise error
        reason = _scipy_failure(result)
        if reason is not None:
            warnings.warn(f"The central value fit did not converge: {reason}", RuntimeWarning, stacklevel=2)
        fit_result.import_from_scipy(result, param_names, Ndata, model, cov=ordinate.cov, W=W, prior=prior)
        _attach_gamma_response(fit_result, ordinate, W, prior, model=model, abscissa=x_cv)

    if not resample_fit:
        return fit_result

    if central_value_fit:
        start_vals = {key: fit_result.params[key].mean for key in param_names}

    prior_rs = [prior] * Nres
    if resample_prior and prior is not None:
        fit_result.prior_seed = _get_prior_seed(prior_seed)
        prior_rs = _resample_priors(prior, Nres, ordinate.resample_type, fit_result.prior_seed)

    args = [
        (nres, fit_args(_get_abscissa(abscissa, nres), ordinate.rspl[nres], resample_fit_correlated, prior_rs[nres]))
        for nres in range(Nres)
    ]
    if Nproc is None:
        outcomes = [_execute_fit(*arg) for arg in args]
    else:
        with mp.Pool(processes=Nproc) as pool:
            outcomes = pool.starmap(_execute_fit, args, chunksize=-(-Nres // Nproc))

    W, cov = weights[resample_fit_correlated][0], ordinate.cov

    def import_fit(nres: int, result: OptimizeResult) -> None:
        """Store one converged resample fit."""
        fit_result.import_from_scipy(
            result, param_names, Ndata, model, cov=cov, W=W, prior=prior_rs[nres], nres=nres
        )

    _import_resample_fits(fit_result, outcomes, _scipy_failure, import_fit, param_names)

    return fit_result
