"""
Tests for the prior handling of the lsqfit backend.

The model is linear, y = m x + b.  Reference minima come from scipy applied to the chi2 written out
explicitly, independent of the package and of lsqfit.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest
from scipy.optimize import minimize

from correlatoranalyser import Data, FitResult
from correlatoranalyser.fit_lsqfit import fit_lsqfit
from correlatoranalyser.prior import Prior

LOG_CENTRE = np.log(2.5)
PRIORS = {"m": Prior(LOG_CENTRE, 0.1, "log-normal"), "b": Prior(0.5, 1.0)}


def model_linear(x, p):
    """Return m x + b."""
    return p["m"] * x + p["b"]


@pytest.fixture(scope="module")
def data():
    """Return the abscissa and bootstrapped data with true parameters m = 3.5, b = 0.7."""
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, 6)
    raw = 3.5 * x + 0.7 + 2.0 * rng.normal(size=(400, 6))
    return x, Data(resample_type="bst", data=raw, Nresample=20)


def test_lognormal_fit_matches_scipy(data):
    """The fit minimises the chi2 with the prior term ((log(m) - mean) / sdev)^2."""
    x, d = data

    def chi2(v):
        """Return the total chi2 at v = (log(m), b)."""
        residual = (d.mean - np.exp(v[0]) * x - v[1]) / d.serr
        return residual @ residual + ((v[0] - LOG_CENTRE) / 0.1) ** 2 + (v[1] - 0.5) ** 2

    ref = minimize(chi2, [LOG_CENTRE, 0.5], method="Nelder-Mead", options={"xatol": 1e-10, "fatol": 1e-12})
    fr = fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=PRIORS, p0={"m": 4.0})
    assert fr.params["m"].mean == pytest.approx(np.exp(ref.x[0]), rel=1e-5)
    assert fr.params["b"].mean == pytest.approx(ref.x[1], rel=1e-5)
    assert fr.chi2 == pytest.approx(ref.fun, rel=1e-8)


def test_stored_priors_equal_input(data, tmp_path):
    """FitResult.priors holds the input priors, also after an HDF5 round trip."""
    x, d = data
    fr = fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=PRIORS)
    with h5py.File(tmp_path / "f.h5", "w") as h5f:
        fr.serialize(h5f, node="fit")
    with h5py.File(tmp_path / "f.h5", "r") as h5f:
        loaded = FitResult.deserialize(h5f, node="fit")
    for stored in (fr.priors, loaded.priors):
        assert set(stored) == set(PRIORS)
        for key, prior in PRIORS.items():
            assert stored[key].dist == prior.dist
            assert stored[key].mean == pytest.approx(prior.mean, abs=1e-14)
            assert stored[key].sdev == pytest.approx(prior.sdev, abs=1e-14)


@pytest.mark.parametrize("p0, start", [({"m": 4.0}, np.log(4.0)), (None, LOG_CENTRE)])
def test_lognormal_start_value(data, p0, start):
    """lsqfit starts at log(p0) if p0 is given and at the prior centre otherwise."""
    x, d = data
    fr = fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=PRIORS, p0=p0)
    assert fr.fit_output.p0["log(m)"] == pytest.approx(start, abs=1e-14)


def test_resample_fits_start_at_central_fit(data):
    """Resample fits start at the central-value result, also for log-normal parameters."""
    x, d = data
    fr = fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=PRIORS, resample_fit=True)
    for nlf in fr.fit_output_rspl:
        assert nlf.p0["log(m)"] == pytest.approx(np.log(fr.params["m"].mean), abs=1e-14)


@pytest.mark.parametrize("value", [0.0, -1.0])
def test_nonpositive_p0_raises(data, value):
    """A start value outside the support of the log-normal prior is an error."""
    x, d = data
    with pytest.raises(ValueError, match="log-normal"):
        fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=PRIORS, p0={"m": value})


def test_exp_normal_raises(data):
    """exp-normal priors are rejected instead of being fitted as log-normal."""
    x, d = data
    prior = {"m": Prior(2.5, 0.5, "exp-normal"), "b": Prior(0.5, 1.0)}
    with pytest.raises(ValueError, match="exp-normal.*iminuit"):
        fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=prior, p0={"m": 1.0, "b": 0.5})
