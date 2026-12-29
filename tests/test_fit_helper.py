"""
Tests for fit_helper._resample_priors and its use in the prior-capable backends.

Scenarios covered
-----------------
1. _resample_priors unit tests
     - None prior passes through
     - shifted centres reproduce the prior width with the bst / jkn error estimator
     - sdev and dist are preserved, centres are shifted about the prior mean
     - draws are reproducible per (seed, parameter name) and independent across names
     - invalid seed / resample type / Nres raise

2. End-to-end: a parameter the data cannot constrain
     model(x, p) = A + 0 * c, with a prior on c.  The resample error of c must equal the
     prior sdev when the priors are resampled (default) and collapse to ~0 when they are not.
     The data-dominated parameter A must be unaffected.  Run for every backend that supports
     priors, for bootstrap and jackknife.

3. Seeding: resample_prior is off by default, prior_seed=None falls back to the global
   prior.PRIOR_SEED, and FitResult.prior_seed survives an HDF5 round-trip.
"""

from __future__ import annotations

import h5py
import numpy as np
import pytest

import correlatoranalyser.prior as prior_module
from correlatoranalyser.data import Data
from correlatoranalyser.fit import fit
from correlatoranalyser.fitResult import FitResult
from correlatoranalyser.prior import Prior
from correlatoranalyser.fit_helper import _resample_priors


# =============================================================================
# 1. _resample_priors unit tests
# =============================================================================

def _resample_err(values, resample_type):
    values = np.asarray(values)
    if resample_type == "jkn":
        return np.sqrt(len(values) - 1) * np.std(values)
    return np.std(values, ddof=1)


class TestResamplePriors:

    def test_none_prior_passes_through(self):
        assert _resample_priors(None, 5, "bst") == [None] * 5

    @pytest.mark.parametrize("resample_type", ["bst", "jkn"])
    def test_width_matches_resample_estimator(self, resample_type):
        prior = {"E": Prior(0.3, 0.05), "A": Prior(1.2, 0.4)}
        out   = _resample_priors(prior, 40, resample_type)

        assert len(out) == 40
        for key, p in prior.items():
            centres = [o[key].mean for o in out]
            assert np.mean(centres) == pytest.approx(p.mean, abs=1e-12)
            assert _resample_err(centres, resample_type) == pytest.approx(p.sdev, rel=1e-12)

    @pytest.mark.parametrize("dist", ["normal", "log-normal", "exp-normal"])
    def test_sdev_and_dist_preserved(self, dist):
        prior = {"E": Prior(0.3, 0.05, dist=dist)}
        for o in _resample_priors(prior, 10, "bst"):
            assert o["E"].sdev == prior["E"].sdev
            assert o["E"].dist == prior["E"].dist

    def test_does_not_mutate_input(self):
        prior = {"E": Prior(0.3, 0.05)}
        _resample_priors(prior, 10, "bst")
        assert prior["E"] == Prior(0.3, 0.05)

    def test_reproducible_per_seed_and_name(self):
        a = _resample_priors({"E": Prior(0.3, 0.05)}, 20, "bst", seed=7)
        # Same name in a different prior dict (e.g. another model in an average) → same shifts
        b = _resample_priors({"A": Prior(1.0, 1.0), "E": Prior(0.3, 0.05)}, 20, "bst", seed=7)
        assert [o["E"].mean for o in a] == [o["E"].mean for o in b]

    def test_seed_and_name_change_draws(self):
        base  = [o["E"].mean for o in _resample_priors({"E": Prior(0., 1.)}, 20, "bst", seed=0)]
        seed1 = [o["E"].mean for o in _resample_priors({"E": Prior(0., 1.)}, 20, "bst", seed=1)]
        other = [o["F"].mean for o in _resample_priors({"F": Prior(0., 1.)}, 20, "bst", seed=0)]
        assert not np.allclose(base, seed1)
        assert not np.allclose(base, other)

    @pytest.mark.parametrize("kwargs", [
        dict(seed=-1), dict(seed=1.5), dict(resample_type="gauss"), dict(Nres=1),
    ])
    def test_invalid_input_raises(self, kwargs):
        args = dict(prior={"E": Prior(0.3, 0.05)}, Nres=10, resample_type="bst", seed=0)
        args.update(kwargs)
        with pytest.raises(ValueError):
            _resample_priors(**args)


# =============================================================================
# 2. End-to-end: prior-dominated parameter
# =============================================================================

def model_const_plus_free(x, p):
    return p["A"] * np.ones_like(x) + 0.0 * p["c"]


_PRIOR_C = Prior(2.0, 0.3)

_BACKENDS = {
    "iminuit":         dict(backend="iminuit"),
    "lsqfit":          dict(backend="lsqfit"),
    "scipy":           dict(backend="scipy"),
    "iminuit_varproj": dict(backend="iminuit", linear_params=["A"]),
    "hybrid":          dict(backend="hybrid:adam+iminuit"),
}


def _make_data(resample_type):
    rng = np.random.default_rng(1234)
    x   = np.arange(6, dtype=float)
    raw = 1.5 + 0.1 * rng.standard_normal((40, x.size))
    kw  = dict(Nresample=50) if resample_type == "bst" else {}
    return x, Data(resample_type=resample_type, data=raw, **kw)


def _run(backend, resample_type, resample_prior, prior_seed=3):
    x, y  = _make_data(resample_type)
    # lsqfit needs every parameter covered by a prior; a wide one leaves A data-dominated.
    # The varproj backends drop the prior on the linear parameter A (with a warning).
    prior = {"c": _PRIOR_C, "A": Prior(1.5, 100.0)}
    if backend == "iminuit":
        prior = {"c": _PRIOR_C}
    return fit(
        **_BACKENDS[backend],
        abscissa       = x,
        ordinate       = y,
        model          = model_const_plus_free,
        prior          = prior,
        p0             = {"A": 1.0, "c": 2.0},
        resample_fit   = True,
        resample_prior = resample_prior,
        prior_seed     = prior_seed,
        **({"tolerance": 1e-6, "strategy": 1} if backend not in ("lsqfit", "scipy") else {}),
    ), y


@pytest.mark.parametrize("resample_type", ["bst", "jkn"])
@pytest.mark.parametrize("backend", list(_BACKENDS))
class TestResampledPriorsEndToEnd:

    def test_prior_dominated_error_equals_prior_width(self, backend, resample_type):
        res, _ = _run(backend, resample_type, resample_prior=True)
        c      = res.params["c"]
        assert c.mean == pytest.approx(_PRIOR_C.mean, abs=1e-4)
        assert c.serr == pytest.approx(_PRIOR_C.sdev, rel=1e-3)
        assert res.prior_seed == 3

    def test_fixed_prior_collapses_error(self, backend, resample_type):
        res, _ = _run(backend, resample_type, resample_prior=False)
        assert res.params["c"].serr < 1e-3 * _PRIOR_C.sdev
        assert res.prior_seed is None

    def test_data_dominated_parameter_unaffected(self, backend, resample_type):
        res_on,  y = _run(backend, resample_type, resample_prior=True)
        res_off, _ = _run(backend, resample_type, resample_prior=False)
        # A is the 1/serr²-weighted mean of the data on every resample, independent of the prior
        w     = 1.0 / y.serr**2
        A_rs  = y.rspl @ w / w.sum()
        assert res_on.params["A"].serr == pytest.approx(res_off.params["A"].serr, rel=1e-3)
        assert res_on.params["A"].serr == pytest.approx(_resample_err(A_rs, resample_type), rel=1e-3)


def test_lognormal_prior_resampled_in_log_space():
    x, y = _make_data("bst")
    p    = Prior(np.log(2.0), 0.2, dist="log-normal")
    res  = fit(
        strategy=1,
        backend="iminuit", abscissa=x, ordinate=y, model=model_const_plus_free,
        prior={"c": p}, p0={"A": 1.0}, resample_fit=True, resample_prior=True, tolerance=1e-6,
    )
    log_c = np.log(res.params["c"].rspl)
    assert np.std(log_c, ddof=1) == pytest.approx(p.sdev, rel=1e-3)


# =============================================================================
# 3. Seeding
# =============================================================================

def test_resample_prior_off_by_default():
    x, y = _make_data("bst")
    res  = fit(
        strategy=1,
        backend="iminuit", abscissa=x, ordinate=y, model=model_const_plus_free,
        prior={"c": _PRIOR_C}, p0={"A": 1.0}, resample_fit=True, tolerance=1e-6,
    )
    assert res.prior_seed is None
    assert res.params["c"].serr < 1e-3 * _PRIOR_C.sdev


def test_global_prior_seed_used_when_none(monkeypatch):
    monkeypatch.setattr(prior_module, "PRIOR_SEED", 11)
    res_global, _ = _run("iminuit", "bst", resample_prior=True, prior_seed=None)
    res_expl,   _ = _run("iminuit", "bst", resample_prior=True, prior_seed=11)
    assert res_global.prior_seed == 11
    np.testing.assert_allclose(res_global.params["c"].rspl, res_expl.params["c"].rspl)

    monkeypatch.setattr(prior_module, "PRIOR_SEED", 12)
    res_other, _ = _run("iminuit", "bst", resample_prior=True, prior_seed=None)
    assert res_other.prior_seed == 12
    assert not np.allclose(res_other.params["c"].rspl, res_global.params["c"].rspl)


def test_prior_seed_serialisation_roundtrip(tmp_path):
    res, _ = _run("iminuit", "bst", resample_prior=True)
    path   = tmp_path / "fit.h5"
    with h5py.File(path, "w") as f:
        res.serialize(f, node="fit")
    with h5py.File(path, "r") as f:
        loaded = FitResult.deserialize(f, node="fit")
    assert loaded.prior_seed == 3
