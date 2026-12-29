"""Resample fits that do not converge are stored as nan and reported, never raised."""
import sys

import gvar as gv
import numpy as np
import pytest

from correlatoranalyser import Data

from .fit_cases import BACKENDS, CASES, NBST, NO_MINUIT, make_data
from .fit_reference import expected_minimum

FAILED = [0, 7, 48]
QUALITY = ("chi2", "p_value", "expected_chi2", "expected_p_value", "AIC", "TIC", "RIC")


def run(backend, model=CASES["single"].model, **kwargs):
    """Uncorrelated single-exponential fit of the resamples, by default also of the central value."""
    fit, varproj = BACKENDS[backend]
    x, y = make_data("single")
    if varproj:
        kwargs["linear_params"] = ["A"]
    if backend not in NO_MINUIT:
        kwargs["strategy"] = 1
    return fit(abscissa=x, ordinate=y, model=model, p0={"A": 1.4, "E": 0.29}, resample_fit=True, **kwargs)


def raising_model(t, p):
    """Single exponential that raises on the marked abscissa and on nan parameters."""
    if np.any(t > 100) or np.any(np.isnan(gv.mean(list(p.values())))):
        raise FloatingPointError("marked resample")
    return p["A"] * np.exp(-p["E"] * t)


def mark_failed(monkeypatch, backend):
    """Pass a marked abscissa to the fits of the resamples in FAILED."""
    def get_abscissa(abscissa, nres=None):
        return np.append(1000.0, abscissa[1:]) if nres in FAILED else abscissa
    monkeypatch.setattr(sys.modules[BACKENDS[backend][0].__module__], "_get_abscissa", get_abscissa)


@pytest.mark.parametrize("backend", BACKENDS)
def test_raising_fits_become_nan(backend, monkeypatch):
    """Failures on the workers land at their own index in every quantity; the other resamples are untouched."""
    clean = run(backend, Nproc=3)
    mark_failed(monkeypatch, backend)
    with pytest.warns(RuntimeWarning, match=f"3 of {NBST} resample fits failed"):
        result = run(backend, raising_model, Nproc=3)

    assert result.failed_resamples() == FAILED
    pairs = [(getattr(result, name), getattr(clean, name)) for name in QUALITY]
    pairs += [(result.params[k], clean.params[k]) for k in clean.params]
    pairs += [(result.params_hessian_err[k], clean.params_hessian_err[k]) for k in clean.params]
    for actual, expected in pairs:
        rspl = expected.rspl.copy()
        rspl[FAILED] = np.nan
        np.testing.assert_array_equal(actual.rspl, rspl)


@pytest.mark.parametrize("backend", BACKENDS)
def test_unconverged_fits_become_nan(backend):
    """Stopped after 3 iterations the minimisers do not raise; only resamples at the scipy minimum are kept."""
    with pytest.warns(RuntimeWarning, match="resample fits failed"):
        result = run(backend, central_value_fit=False, maxiter=3)
    kept = np.setdiff1d(np.arange(NBST), result.failed_resamples())
    expected = expected_minimum("single", "resample", "uncorrelated")
    np.testing.assert_allclose(result.chi2.rspl[kept], expected.chi2[kept], atol=2e-3)
    assert set(result.params) == {"A", "E"}


def test_report_and_eval_with_failed_fits(monkeypatch):
    """repr counts the failures and quotes the error of the other resamples; eval skips the failed ones."""
    clean = run("iminuit")
    assert "failed" not in repr(clean)

    mark_failed(monkeypatch, "iminuit")
    with pytest.warns(RuntimeWarning):
        result = run("iminuit", raising_model)
    error = np.std(np.delete(clean.params["E"].rspl, FAILED), ddof=1)
    assert f"3/{NBST} resamples" in repr(result)
    assert f"E: {gv.gvar(clean.params['E'].mean, error)}" in repr(result)
    assert result.eval().nan_resamples.tolist() == FAILED


@pytest.mark.parametrize("resample_type", ["bst", "jkn"])
def test_nancov(resample_type):
    """nan written in place clears nan_free; nancov is the covariance of the other resamples, as nanserr."""
    data = Data(resample_type=resample_type, data=np.random.default_rng(4).normal(size=(40, 3)), Nresample=40)
    assert data.nan_free
    np.testing.assert_array_equal(data.nancov, data.cov)

    data.rspl[[3, 9], 1] = np.nan
    assert not data.nan_free
    kept = Data.import_resamples(resample_type, np.delete(data.rspl, [3, 9], axis=0))
    np.testing.assert_allclose(data.nancov, kept.cov, rtol=1e-12)
    np.testing.assert_allclose(data.nancov[1, 1], data.nanserr[1]**2, rtol=1e-12)
