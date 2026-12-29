"""
Tests for FitResult.TIC and FitResult.RIC.

Reference values
----------------
Without priors: RIC = TIC for W = C^-1 and W = diag(C)^-1, and RIC = TIC = AIC for W = C^-1.
With Gaussian priors and a linear model, theta = A^-1 (J W y + P mu), A = J W J^T + P, and

    RIC = r^T W r + 2 Tr[W J^T A^-1 J W C] - 2 d_K

is an unbiased estimate of <chi2 of the fit on independent data> - 2 d_K for any fixed prior centres.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

from correlatoranalyser import Data, FitResult
from correlatoranalyser.fit_adam_iminuit_hybrid import fit_adam_iminuit_hybrid
from correlatoranalyser.fit_constant import fit_constant
from correlatoranalyser.fit_helper import _resample_priors
from correlatoranalyser.fit_iminuit import fit_iminuit
from correlatoranalyser.fit_linear_regression import linear_regression
from correlatoranalyser.fit_lsqfit import fit_lsqfit
from correlatoranalyser.fit_scipy import fit_scipy
from correlatoranalyser.prior import Prior

NX = 8
NBST = 10
PRIORS = {"m": Prior(2.0, 0.05), "b": Prior(0.5, 0.02)}
X = np.linspace(0.0, 1.0, NX)
J = np.array([X, np.ones_like(X)])


def model(x, p):
    return p["m"] * x + p["b"]


@pytest.fixture(scope="module")
def data():
    rng = np.random.default_rng(7)
    cov = 0.09 * 0.7 ** np.abs(np.subtract.outer(np.arange(NX), np.arange(NX)))
    raw = 2.1 * X + 0.55 + rng.normal(size=(400, NX)) @ np.linalg.cholesky(cov).T
    return Data(resample_type="bst", data=raw, Nresample=NBST)


def weight(d, correlated):
    """Weight matrix of the fit."""
    return np.linalg.inv(d.cov) if correlated else np.diag(1.0 / d.serr**2)


def reference_ric(y, cov, W, priors):
    """Closed-form RIC of the linear model with Gaussian priors."""
    mu = np.array([priors["m"].mean, priors["b"].mean])
    P = np.diag([priors["m"].sdev ** -2, priors["b"].sdev ** -2])
    A = J @ W @ J.T + P
    r = y - J.T @ np.linalg.solve(A, J @ W @ y + P @ mu)
    return r @ W @ r + 2 * np.trace(W @ J.T @ np.linalg.solve(A, J @ W @ cov)) - 2 * NX


@pytest.mark.parametrize("fitter", [fit_iminuit, fit_lsqfit, fit_scipy])
@pytest.mark.parametrize("correlated", [False, True])
def test_no_prior_collapse(data, fitter, correlated):
    """RIC = TIC without priors, and = AIC only for the correlated fit; central value and resamples."""
    fr = fitter(
        abscissa=X, ordinate=data, model=model, p0={"m": 2.0, "b": 0.5}, resample_fit=True,
        central_value_fit_correlated=correlated, resample_fit_correlated=correlated,
        **({"strategy": 1} if fitter is fit_iminuit else {}),
    )
    for get in (lambda d: d.mean, lambda d: d.rspl):
        np.testing.assert_allclose(get(fr.RIC), get(fr.TIC), rtol=1e-8)
        if correlated:
            np.testing.assert_allclose(get(fr.TIC), get(fr.AIC), rtol=1e-8)
        else:
            assert np.all(np.abs(get(fr.TIC) - get(fr.AIC)) > 1e-2)


def test_no_prior_collapse_closed_form_backends(data):
    """The linear regression and constant fits, W = C^-1 and W = diag(C)^-1, give RIC = TIC."""
    for correlated in (False, True):
        kwargs = dict(ordinate=data, central_value_fit_correlated=correlated)
        for fr in (linear_regression(abscissa=X, **kwargs), fit_constant(abscissa=X, **kwargs)):
            assert fr.RIC == pytest.approx(fr.TIC, rel=1e-8)
            if correlated:
                assert fr.RIC == pytest.approx(fr.AIC, rel=1e-8)


def test_svdcut_offset(data):
    """With an svdcut Tr[W C] = d_K - n_cut, so RIC = TIC - 2 n_cut without priors."""
    ev = np.linalg.eigvalsh(data.cov)
    svdcut = 0.5 * (ev[1] + ev[2]) / ev[-1]
    fr = fit_iminuit(
        strategy=1,
        abscissa=X, ordinate=data, model=model, p0={"m": 2.0, "b": 0.5},
        central_value_fit_correlated=True, svdcut=svdcut,
    )
    assert fr.RIC == pytest.approx(fr.TIC - 2 * 2, abs=1e-6)


@pytest.mark.parametrize("fitter", [fit_iminuit, fit_lsqfit, fit_scipy])
@pytest.mark.parametrize("cv_correlated,rs_correlated", [(False, False), (True, True), (True, False), (False, True)])
@pytest.mark.parametrize("resample_prior", [True, False])
def test_priors_match_closed_form(data, fitter, cv_correlated, rs_correlated, resample_prior):
    """Central value and resamples, the latter with the prior centres of each resample."""
    fr = fitter(
        abscissa=X, ordinate=data, model=model, prior=PRIORS, resample_fit=True, resample_prior=resample_prior,
        central_value_fit_correlated=cv_correlated, resample_fit_correlated=rs_correlated,
        **({"strategy": 1} if fitter is fit_iminuit else {}),
    )
    assert fr.RIC.mean == pytest.approx(reference_ric(data.mean, data.cov, weight(data, cv_correlated), PRIORS), abs=1e-3)
    prior_rs = _resample_priors(PRIORS, NBST, "bst") if resample_prior else [PRIORS] * NBST
    W = weight(data, rs_correlated)
    ref = [reference_ric(data.rspl[n], data.cov, W, prior_rs[n]) for n in range(NBST)]
    np.testing.assert_allclose(fr.RIC.rspl, ref, atol=1e-3)


def test_hybrid_matches_closed_form(data):
    """The adam-iminuit hybrid passes the priors of each resample on as well."""
    fr = fit_adam_iminuit_hybrid(
        strategy=1,
        abscissa=X, ordinate=data, model=model, prior=PRIORS, resample_fit=True, resample_prior=True, tolerance=1e-6,
    )
    W = weight(data, False)
    ref = [reference_ric(data.rspl[n], data.cov, W, p) for n, p in enumerate(_resample_priors(PRIORS, NBST, "bst"))]
    np.testing.assert_allclose(fr.RIC.rspl, ref, atol=1e-2)


def test_parallel_equals_serial(data):
    """Nproc must not change the resample TIC and RIC."""
    kwargs = dict(abscissa=X, ordinate=data, model=model, prior=PRIORS, resample_fit=True, resample_prior=True)
    serial, parallel = fit_iminuit(strategy=1, **kwargs), fit_iminuit(strategy=1, **kwargs, Nproc=2)
    np.testing.assert_allclose(parallel.TIC.rspl, serial.TIC.rspl, rtol=1e-8)
    np.testing.assert_allclose(parallel.RIC.rspl, serial.RIC.rspl, rtol=1e-8)


def test_wide_and_narrow_prior_limits(data):
    """P -> 0 gives the TIC without priors, P -> infinity gives chi2_d(mu) - 2 d_K."""
    free = fit_iminuit(strategy=1, abscissa=X, ordinate=data, model=model, p0={"m": 2.0, "b": 0.5})
    W = weight(data, False)
    wide = {k: Prior(p.mean, 1e6) for k, p in PRIORS.items()}
    assert fit_lsqfit(abscissa=X, ordinate=data, model=model, prior=wide).RIC == pytest.approx(free.TIC, abs=1e-4)
    narrow = {k: Prior(p.mean, 1e-6) for k, p in PRIORS.items()}
    r = data.mean - model(X, {k: p.mean for k, p in PRIORS.items()})
    fr = fit_lsqfit(abscissa=X, ordinate=data, model=model, prior=narrow)
    assert fr.RIC == pytest.approx(r @ W @ r - 2 * NX, abs=1e-4)


@pytest.mark.parametrize("dist", ["log-normal", "exp-normal"])
def test_transformed_priors(data, dist):
    """A normal prior on h(theta) equals the same prior on the reparametrised model."""
    y, cov, W = data.mean, data.cov, weight(data, False)
    h = {"log-normal": np.log, "exp-normal": np.exp}[dist]
    dh = {"log-normal": lambda t: 1 / t, "exp-normal": np.exp}[dist]
    theta, u = 0.6, h(0.6)
    r = y - theta
    ones = np.ones((1, NX))
    chi2 = r @ W @ r + ((u - 0.1) / 0.3) ** 2
    fr = FitResult(abscissa=X)
    ric = fr._compute_RIC(chi2, 0.0, ones, cov, W, {"c": theta}, {"c": Prior(0.1, 0.3, dist)})
    Ju = ones / dh(theta)
    A = Ju @ W @ Ju.T + 0.3**-2
    assert ric == pytest.approx(r @ W @ r + 2 * np.trace(W @ Ju.T @ Ju @ W @ cov) / A[0, 0] - 2 * NX)


def test_lognormal_backends_agree(data):
    """iminuit and lsqfit agree for a log-normal prior."""
    prior = {"m": Prior(np.log(2.0), 0.05, "log-normal"), "b": Prior(0.5, 0.02)}
    kwargs = dict(abscissa=X, ordinate=data, model=model, prior=prior, resample_fit=True)
    a, b = fit_iminuit(strategy=1, **kwargs), fit_lsqfit(**kwargs)
    assert a.RIC.mean == pytest.approx(b.RIC.mean, abs=1e-3)
    np.testing.assert_allclose(a.RIC.rspl, b.RIC.rspl, atol=1e-3)


@pytest.mark.parametrize("correlated", [False, True])
def test_ric_is_unbiased(data, correlated):
    """<RIC> = <chi2 on independent data> - 2 d_K within 4 sigma, with off-centre priors."""
    nmc, cov = 4000, data.cov
    W = weight(data, correlated)
    truth = {"m": 2.1, "b": 0.55}
    rng = np.random.default_rng(11)
    L = np.linalg.cholesky(cov)
    fr = FitResult(abscissa=X)
    P = np.diag([p.sdev**-2 for p in PRIORS.values()])
    mu = np.array([p.mean for p in PRIORS.values()])
    A = J @ W @ J.T + P
    diff = np.empty(nmc)
    for i in range(nmc):
        y, z = (model(X, truth) + L @ rng.normal(size=NX) for _ in range(2))
        theta = np.linalg.solve(A, J @ W @ y + P @ mu)
        r, s = y - J.T @ theta, z - J.T @ theta
        chi2 = r @ W @ r + (theta - mu) @ P @ (theta - mu)
        diff[i] = fr._compute_RIC(chi2, 0.0, J, cov, W, dict(zip(PRIORS, theta)), PRIORS) - (s @ W @ s - 2 * NX)
    assert abs(diff.mean()) < 4 * diff.std(ddof=1) / np.sqrt(nmc)


def test_missing_input(data):
    """Without J, cov, W: RIC = TIC if there is no prior, else nan."""
    fr = FitResult(abscissa=X)
    assert fr._compute_RIC(3.0, -5.0, None, None, None, {"m": 1.0}) == -5.0
    assert np.isnan(fr._compute_RIC(3.0, -5.0, None, None, None, {"m": 1.0}, {"m": Prior(0.0, 1.0)}))


def test_normal_prior_at_zero(data):
    """theta = 0 is a regular point of a normal prior."""
    fr = FitResult(abscissa=X)
    ric = fr._compute_RIC(3.0, 0.0, np.ones((1, NX)), data.cov, weight(data, False), {"c": 0.0}, {"c": Prior(0.0, 1.0)})
    assert np.isfinite(ric)


def test_old_files_and_alias(data, tmp_path):
    """Files with 'expected_AIC' and no 'RIC' load, print and serialise; expected_AIC is TIC."""
    for resample in (False, True):
        fr = fit_iminuit(strategy=1, abscissa=X, ordinate=data, model=model, prior=PRIORS, resample_fit=resample)
        assert fr.expected_AIC is fr.TIC
        path = tmp_path / f"old_{resample}.h5"
        with h5py.File(path, "w") as h5f:
            fr.serialize(h5f, node="fit")
            h5f.move("fit/TIC", "fit/expected_AIC")
            del h5f["fit/RIC"]
        with h5py.File(path, "r") as h5f:
            out = FitResult.deserialize(h5f, node="fit")
        value = (lambda d: d.mean) if resample else float
        assert value(out.TIC) == pytest.approx(value(fr.TIC))
        assert "TIC" in repr(out) and "RIC" not in repr(out)
        with h5py.File(tmp_path / f"new_{resample}.h5", "w") as h5f:
            out.serialize(h5f, node="fit")
            assert "RIC" not in h5f["fit"]
