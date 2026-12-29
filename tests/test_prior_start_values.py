"""
Tests for start values taken from priors, for all minimising backends.

Fits without p0 for the priored parameter must reach the minimum of the explicitly written chi2, found
independently with scipy.
"""

from __future__ import annotations

import numpy as np
import pytest
from scipy.optimize import minimize

from correlatoranalyser.fit_helper import _get_p0
from correlatoranalyser.prior import Prior

from .fit_cases import BACKENDS, NO_MINUIT, make_data, single_exp


def single_exp_log(t, p):
    """Return A exp(-exp(l) t), with l the log of the energy."""
    return p["A"] * np.exp(-np.exp(p["l"]) * t)


def reference(key, prior, model, start):
    """Return the scipy minimum (A, theta) of chi2 with the prior on theta only."""
    x, y = make_data("single")

    def chi2(v):
        """Return the total chi2 at v = (A, theta)."""
        return np.sum(((y.mean - model(x, {"A": v[0], key: v[1]})) / y.serr) ** 2) + prior(v[1])

    options = {"xatol": 1e-10, "fatol": 1e-12, "maxiter": 5000}
    return minimize(chi2, [1.5, start], method="Nelder-Mead", options=options).x


def fit_kwargs(backend):
    """Return the fit function and its backend specific arguments."""
    fit, varproj = BACKENDS[backend]
    kwargs = {} if backend in NO_MINUIT else {"strategy": 1, "tolerance": 1e-6}
    if varproj:
        kwargs["linear_params"] = ["A"]
    return fit, kwargs


@pytest.mark.parametrize("backend", BACKENDS)
def test_lognormal_without_p0(backend):
    """A log-normal prior with centre below 1 needs no p0, for central value and resample fits."""
    x, y = make_data("single")
    energy = Prior(np.log(0.31), 0.02, "log-normal")
    fit, kwargs = fit_kwargs(backend)
    prior = {"A": Prior(1.5, 1e4), "E": energy}
    ref = reference("E", energy, single_exp, 0.31)
    for central in (True, False):
        fr = fit(abscissa=x, ordinate=y, model=single_exp, prior=prior, p0={"A": 1.5}, central_value_fit=central,
                 resample_fit=True, **kwargs)
        if central:
            assert fr.params["A"].mean == pytest.approx(ref[0], rel=1e-4)
            assert fr.params["E"].mean == pytest.approx(ref[1], rel=1e-4)
        assert np.all(np.abs(fr.params["E"].rspl - ref[1]) < 0.05)


@pytest.mark.parametrize("backend", [b for b in BACKENDS if b != "lsqfit"])
def test_exp_normal_without_p0(backend):
    """An exp-normal prior needs no p0."""
    x, y = make_data("single")
    energy = Prior(0.31, 0.006, "exp-normal")
    fit, kwargs = fit_kwargs(backend)
    fr = fit(abscissa=x, ordinate=y, model=single_exp_log, prior={"A": Prior(1.5, 1e4), "l": energy}, p0={"A": 1.5},
             **kwargs)
    ref = reference("l", energy, single_exp_log, np.log(0.31))
    assert fr.params["l"].mean == pytest.approx(ref[1], rel=1e-4)


@pytest.mark.parametrize("backend", BACKENDS)
@pytest.mark.parametrize("value", [0.0, -1.0])
def test_nonpositive_p0_raises(backend, value):
    """A start value outside the support of a log-normal prior is an error."""
    x, y = make_data("single")
    fit, kwargs = fit_kwargs(backend)
    prior = {"A": Prior(1.5, 1e4), "E": Prior(np.log(0.31), 0.02, "log-normal")}
    with pytest.raises(ValueError, match="log-normal"):
        fit(abscissa=x, ordinate=y, model=single_exp, prior=prior, p0={"A": 1.5, "E": value}, **kwargs)


@pytest.mark.parametrize("prior, start", [
    (Prior(-0.4, 1.0), -0.4),
    (Prior(np.log(0.3), 0.5, "log-normal"), 0.3),
    (Prior(0.3, 0.5, "exp-normal"), np.log(0.3)),
    (Prior(-0.3, 0.5, "exp-normal"), -0.3),
])
def test_start_is_prior_centre_in_parameter_space(prior, start):
    """The start is where the prior chi2 vanishes; exp-normal with mean <= 0 has no such point and keeps the mean."""
    assert _get_p0({"E": prior}, None)["E"] == pytest.approx(start)
