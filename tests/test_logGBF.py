"""
Tests for FitResult.logGBF.

Reference values
----------------
For a model linear in the parameters with Gaussian priors the evidence is
exact (derivation in FitResult._compute_logGBF):

    logGBF = 1/2 [ -ln det A - ln det Sigma_y - ln det Sigma_p - chi2 - dof ln(2 pi) ],
    A = J^T Sigma_y^-1 J + Sigma_p^-1,   dof = Ny + Np_priors - Np.

Equivalently, y ~ N(J mu_p + const, Sigma_y + J Sigma_p J^T) integrated over the
parameters; test_closed_form checks the first form against this second one.
The lsqfit backend is compared with lsqfit.nonlinear_fit.logGBF.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from correlatoranalyser import Data, FitResult
from correlatoranalyser.fit_iminuit import fit_iminuit
from correlatoranalyser.fit_lsqfit import fit_lsqfit
from correlatoranalyser.prior import Prior

NX = 6
PRIORS = {"m": Prior(2.0, 1.5), "b": Prior(0.5, 1.0)}


def model_linear(x, p):
    return p["m"] * x + p["b"]


def model_linear_grad(x, p):
    return np.array([x, np.ones_like(x)])


model_linear.grad = model_linear_grad


def model_linear_nograd(x, p):
    return p["m"] * x + p["b"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    x = np.linspace(0.0, 1.0, NX)
    L = rng.normal(size=(NX, NX)) * 0.05 + np.eye(NX) * 0.2
    raw = 2.5 * x + 0.7 + rng.normal(size=(400, NX)) @ L.T
    return x, Data(resample_type="bst", data=raw, Nresample=100)


def reference(x, y, cov, priors, mode):
    """Closed-form logGBF for the linear model with Gaussian priors."""
    J = np.array([x, np.ones_like(x)])
    mu = np.array([priors["m"].mean, priors["b"].mean])
    sp = np.array([priors["m"].sdev, priors["b"].sdev])
    Sy = {"full": cov, "diag": np.diag(np.diag(cov)), None: None}[mode]
    Sy_w = cov if Sy is None else Sy
    W = np.linalg.inv(Sy_w) if Sy is not None else np.diag(1 / np.diag(cov))
    A = J @ W @ J.T + np.diag(1 / sp**2)
    theta = np.linalg.solve(A, J @ W @ y + mu / sp**2)
    chi2 = (y - J.T @ theta) @ W @ (y - J.T @ theta) + np.sum(((theta - mu) / sp) ** 2)
    dof = len(y) + 2 - 2
    ld_y = 0.0 if Sy is None else np.linalg.slogdet(Sy)[1]
    return 0.5 * (-np.linalg.slogdet(A)[1] - ld_y - np.sum(np.log(sp**2)) - chi2 - dof * np.log(2 * np.pi))


def test_closed_form_matches_marginal_gaussian(data):
    """The formula equals the log-density of y under N(J mu, Sy + J Sp J^T)."""
    x, d = data
    y, cov = d.mean, d.cov
    J = np.array([x, np.ones_like(x)])
    mu = np.array([2.0, 0.5])
    Sp = np.diag([1.5**2, 1.0**2])
    C = cov + J.T @ Sp @ J
    r = y - J.T @ mu
    direct = -0.5 * (r @ np.linalg.solve(C, r) + np.linalg.slogdet(C)[1] + NX * np.log(2 * np.pi))
    assert reference(x, y, cov, PRIORS, "full") == pytest.approx(direct, rel=1e-10)


@pytest.mark.parametrize("mode", [None, "diag", "full"])
@pytest.mark.parametrize("correlated", [False, True])
@pytest.mark.parametrize("grad", [True, False])
def test_iminuit_matches_closed_form(data, mode, correlated, grad):
    x, d = data
    if (mode == "full" and not correlated) or (mode == "diag" and correlated):
        pytest.skip("chi2 is taken from the fit, so mode must match the covariance used in the fit")
    model = model_linear if grad else model_linear_nograd
    fr = fit_iminuit(
        strategy=1,
        abscissa=x, ordinate=d, model=model, prior=PRIORS,
        central_value_fit_correlated=correlated, logGBF_mode=mode, tolerance=1e-6,
    )
    # reference with the W actually used in the fit when mode is None
    if mode is None and correlated:
        ref = reference(x, d.mean, d.cov, PRIORS, "full") + 0.5 * np.linalg.slogdet(d.cov)[1]
        assert np.isfinite(fr.logGBF)
        assert fr.logGBF == pytest.approx(ref, abs=1e-3)
    else:
        assert fr.logGBF == pytest.approx(reference(x, d.mean, d.cov, PRIORS, mode), abs=1e-3)


def test_mode_none_differs_by_logdet(data):
    """Uncorrelated fit: None and 'diag' differ by exactly 1/2 ln det diag(cov)."""
    x, d = data
    a = fit_iminuit(strategy=1, abscissa=x, ordinate=d, model=model_linear, prior=PRIORS, logGBF_mode=None, tolerance=1e-6)
    b = fit_iminuit(strategy=1, abscissa=x, ordinate=d, model=model_linear, prior=PRIORS, logGBF_mode="diag", tolerance=1e-6)
    assert a.logGBF - b.logGBF == pytest.approx(0.5 * np.sum(np.log(np.diag(d.cov))), abs=1e-8)


def test_lsqfit_full_matches_lsqfit_logGBF(data):
    """mode='full' with a correlated lsqfit fit reproduces nlf.logGBF."""
    x, d = data
    fr = fit_lsqfit(
        abscissa=x, ordinate=d, model=model_linear, prior=PRIORS,
        central_value_fit_correlated=True, logGBF_mode="full",
    )
    assert fr.logGBF == pytest.approx(fr.fit_output.logGBF, abs=1e-6)


def test_lsqfit_diag_matches_lsqfit_logGBF(data):
    x, d = data
    fr = fit_lsqfit(
        abscissa=x, ordinate=d, model=model_linear, prior=PRIORS,
        central_value_fit_correlated=False, logGBF_mode="diag",
    )
    assert fr.logGBF == pytest.approx(fr.fit_output.logGBF, abs=1e-6)


def test_lognormal_matches_lsqfit(data):
    x, d = data
    pri = {"m": Prior(np.log(2.5), 0.5, "log-normal"), "b": Prior(0.5, 1.0)}
    fr = fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=pri, logGBF_mode="diag")
    assert fr.logGBF == pytest.approx(fr.fit_output.logGBF, abs=1e-5)


def test_resample_store(data):
    x, d = data
    fr = fit_iminuit(strategy=1, abscissa=x, ordinate=d, model=model_linear, prior=PRIORS,
                     resample_fit=True, logGBF_mode="diag", tolerance=1e-6)
    assert isinstance(fr.logGBF, Data)
    assert fr.logGBF.rspl.shape == (100,)
    assert np.all(np.isfinite(fr.logGBF.rspl))
    # uncorrelated resample path (no W passed to the importer) works too
    fr2 = fit_lsqfit(abscissa=x, ordinate=d, model=model_linear, prior=PRIORS,
                     resample_fit=True, logGBF_mode="diag")
    assert np.all(np.isfinite(fr2.logGBF.rspl))


def test_no_prior_is_nan(data):
    x, d = data
    fr = fit_iminuit(strategy=1, abscissa=x, ordinate=d, model=model_linear, p0={"m": 1.0, "b": 0.0})
    assert np.isnan(fr.logGBF)


def test_exp_normal_warns_nan(data):
    x, d = data
    pri = {"m": Prior(2.5, 0.5, "exp-normal"), "b": Prior(0.5, 1.0)}
    with pytest.warns(RuntimeWarning, match="exp-normal"):
        fr = fit_iminuit(strategy=1, abscissa=x, ordinate=d, model=model_linear, prior=pri,
                         p0={"m": np.log(2.5), "b": 0.5})
    assert np.isnan(fr.logGBF)


def test_bad_mode_raises():
    with pytest.raises(ValueError):
        FitResult(logGBF_mode="bogus")


def test_serialization_roundtrip(data, tmp_path):
    x, d = data
    fr = fit_iminuit(strategy=1, abscissa=x, ordinate=d, model=model_linear, prior=PRIORS,
                     resample_fit=True, logGBF_mode="diag", tolerance=1e-6)
    with h5py.File(tmp_path / "f.h5", "w") as h:
        fr.serialize(h, node="fit")
    with h5py.File(tmp_path / "f.h5", "r") as h:
        out = FitResult.deserialize(h, node="fit")
    assert out.logGBF.mean == pytest.approx(fr.logGBF.mean)
    np.testing.assert_allclose(out.logGBF.rspl, fr.logGBF.rspl)
