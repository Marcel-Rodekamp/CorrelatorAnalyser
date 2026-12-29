"""Reference minimum from scipy, independent of every backend, and the comparison with it."""
import functools
from dataclasses import dataclass

import numpy as np
from scipy.optimize import least_squares

from .fit_cases import CASES, make_data, make_priors


@dataclass
class Minimum:
    """Best-fit parameters, their Hessian errors and chi2; arrays over the resamples for a resample fit."""
    params: dict
    errors: dict
    chi2: float | np.ndarray


def prior_residual(prior, value):
    """Distance of a parameter from its prior in units of the prior width."""
    return ((np.log(value) if prior.dist == "log-normal" else value) - prior.mean) / prior.sdev


def solve(case, x, y, weight, priors):
    """Minimise r^T W r plus the squared prior residuals; the errors are sqrt(diag((J^T J)^-1))."""
    names = list(case.params)
    whiten = np.linalg.cholesky(weight).T

    def residuals(theta):
        params = dict(zip(names, theta))
        data_part = whiten @ (y - case.model(x, params))
        return np.append(data_part, [prior_residual(prior, params[name]) for name, prior in priors.items()])

    fit = least_squares(residuals, list(case.params.values()), x_scale="jac", xtol=1e-12, ftol=1e-12, gtol=1e-12)
    errors = np.sqrt(np.diag(np.linalg.inv(fit.jac.T @ fit.jac)))
    return Minimum(dict(zip(names, fit.x)), dict(zip(names, errors)), 2 * fit.cost)


@functools.lru_cache(maxsize=None)
def expected_minimum(case_name, sample, weighting, prior=None):
    """Reference for the central value (sample="central") or for all resamples (sample="resample")."""
    case = CASES[case_name]
    x, data = make_data(case_name)
    weight = np.linalg.inv(data.cov) if weighting == "correlated" else np.diag(1 / data.serr**2)
    priors = make_priors(prior) or {}
    if sample == "central":
        return solve(case, x, data.mean, weight, priors)
    fits = [solve(case, x, y, weight, priors) for y in data.rspl]
    return Minimum(
        params={name: np.array([fit.params[name] for fit in fits]) for name in case.params},
        errors={name: np.array([fit.errors[name] for fit in fits]) for name in case.params},
        chi2=np.array([fit.chi2 for fit in fits]),
    )


def central_minimum(fit):
    """Central-value part of a FitResult."""
    return Minimum(
        params={name: value.mean for name, value in fit.params.items()},
        errors={name: value.mean for name, value in fit.params_hessian_err.items()},
        chi2=getattr(fit.chi2, "mean", fit.chi2),
    )


def resample_minimum(fit):
    """Resample part of a FitResult."""
    return Minimum(
        params={name: value.rspl for name, value in fit.params.items()},
        errors={name: value.rspl for name, value in fit.params_hessian_err.items()},
        chi2=fit.chi2.rspl,
    )


def assert_same_minimum(actual, expected):
    """Parameters agree within 0.05 sigma and chi2 within 2e-3."""
    assert actual.params.keys() == expected.params.keys()
    for name in expected.params:
        pull = (actual.params[name] - expected.params[name]) / actual.errors[name]
        assert np.max(np.abs(pull)) < 0.05, f"{name} is off by {np.max(np.abs(pull)):.2g} sigma"
    np.testing.assert_allclose(actual.chi2, expected.chi2, atol=2e-3, err_msg="chi2")


def assert_same_errors(actual, expected):
    """Hessian errors agree within 3 %: the reference drops the second derivative of the model, minuit keeps it."""
    for name in expected.errors:
        np.testing.assert_allclose(actual.errors[name], expected.errors[name], rtol=0.03, err_msg=name)
