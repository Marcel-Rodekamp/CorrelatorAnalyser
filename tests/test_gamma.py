"""
Unit tests for the Gamma-method mode of Data (use_gamma=True), gamma.py, Wolff arXiv:hep-lat/0306017.

1. Construction and errors (exact against autocorrelation.py on the same raw data)
     - scalar and array data: serr equals integrated_autocorrelation_time(...).mean_err, tau_int matches
     - reweighting: equals derived_quantity(a w / w), mean equals the direct reweighted mean
     - NaN and replica are passed through; mean argument shifts the central value only
     - cov: diagonal serr^2, off-diagonal sigma_k rho_kl(0) sigma_l, positive semi-definite; cor; gvar()
     - mean setter, copy, repr; invalid arguments raise
     - use_gamma=False is unchanged
2. Propagation through operations (exact against derived_quantity)
     - linear combination and ratio of two Data of one ensemble, in-place operators
     - numpy ufunc, numpy function, np.mean, indexing and item assignment
     - two ensembles add in quadrature; inconsistent N in one ensemble raises
     - mixing with use_gamma=False Data warns, the latter enters with its gvar error; warning can be suppressed
3. Fits (linear response at the minimum, W fixed)
     - linear model, backends iminuit, lsqfit, linear regression, adam+iminuit: parameters equal derived_quantity of
       the WLS solution (X^T W X)^{-1} X^T W y; constant backend likewise
     - correlated fit: Hessian error equals sqrt(diag(R C R^T)) = sqrt(diag(2 H^{-1})), W = C^{-1}, linear model;
       the Gamma error of a parameter differs from it, as C carries the tau_ij = sqrt(tau_i tau_j) approximation
     - exponential model: stored response dp/dy equals finite-difference refits
     - normal prior adds (H^{-1} 2/sdev^2 * sdev)^2 in quadrature; eval() propagates the parameters
     - variable projection agrees with the plain iminuit fit
4. Serialization
     - Data round trip: mean, serr, cov, tau_int, ensemble labels; two Data of one file stay correlated (a/b)
     - FitResult round trip of a Gamma-mode fit: parameter errors and their correlation with the ordinate
"""

import warnings

import gvar as gv
import numpy as np
import pytest

from correlatoranalyser import Data, derived_quantity, integrated_autocorrelation_time
from correlatoranalyser.gamma import suppress_mixing_warning


def ar1(rho: float, n: int, n_obs: int, seed: int) -> np.ndarray:
    """
    Stationary unit-variance AR(1) chains.

    Parameters
    ----------
    rho : float
        Autoregressive coefficient.
    n : int
        Chain length.
    n_obs : int
        Number of independent chains.
    seed : int
        RNG seed.

    Returns
    -------
    np.ndarray
        Array of shape (n, n_obs).
    """
    rng = np.random.default_rng(seed)
    eta = rng.standard_normal((n, n_obs))
    a = np.empty((n, n_obs))
    a[0] = eta[0]
    for i in range(1, n):
        a[i] = rho * a[i - 1] + np.sqrt(1 - rho**2) * eta[i]
    return a


def pair(n: int = 4000, seed: int = 30) -> tuple[np.ndarray, np.ndarray]:
    """
    Two correlated autocorrelated series a = 5 + x, b = 3 + 0.6 x + 0.8 z.

    Parameters
    ----------
    n : int
        Length.
    seed : int
        RNG seed.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        a and b of shape (n,).
    """
    x, z = ar1(0.8, n, 2, seed).T
    return 5 + x, 3 + 0.6 * x + 0.8 * z


def gamma_data(values: np.ndarray, **kwargs: object) -> Data:
    """
    Gamma-mode Data of raw values.

    Parameters
    ----------
    values : np.ndarray
        Raw data, axis 0 Monte Carlo time.
    **kwargs : object
        Further arguments of Data.

    Returns
    -------
    Data
        Data(resample_type=None, use_gamma=True).
    """
    return Data(resample_type=None, data=values, use_gamma=True, **kwargs)


def test_scalar_matches_tau_int():
    a, _ = pair()
    d = gamma_data(a)
    reference = integrated_autocorrelation_time(a)
    assert d.use_gamma and d.mean == pytest.approx(a.mean(), rel=1e-14)
    assert isinstance(d.serr, float)
    assert d.serr == pytest.approx(float(reference.mean_err), rel=1e-12)
    tau = d.tau_int["default"]
    assert tau.tau_int == pytest.approx(float(reference.tau_int), rel=1e-12)
    assert tau.window == reference.window


def test_array_matches_tau_int():
    values = ar1(0.7, 3000, 6, seed=31).reshape(3000, 3, 2) + 1.0
    d = gamma_data(values)
    reference = integrated_autocorrelation_time(values)
    assert d.serr.shape == (3, 2)
    np.testing.assert_allclose(d.serr, reference.mean_err, rtol=1e-12)
    np.testing.assert_allclose(d.tau_int["default"].tau_int, reference.tau_int, rtol=1e-12)
    np.testing.assert_allclose(d.mean, values.mean(axis=0), rtol=1e-14)


def test_reweighting_matches_derived_quantity():
    a, b = pair(seed=32)
    w = 1 + 0.3 * np.random.default_rng(33).standard_normal(a.size)
    d = gamma_data(a, rwf=w)
    reference = derived_quantity(lambda u, v: u / v, a * w, w)
    assert d.mean == pytest.approx(float(Data._direct_mean(a, w)), rel=1e-13)
    assert d.serr == pytest.approx(float(reference.mean_err), rel=1e-12)


def test_nan_and_replica_passed_through():
    values = ar1(0.7, 3000, 2, seed=34)
    values[::9, 1] = np.nan
    d = gamma_data(values, replica_lengths=[1000, 2000])
    reference = integrated_autocorrelation_time(values, replica_lengths=[1000, 2000])
    np.testing.assert_allclose(d.serr, reference.mean_err, rtol=1e-12)
    np.testing.assert_allclose(d.mean, np.nanmean(values, axis=0), rtol=1e-14)


def test_mean_argument_and_setter():
    a, _ = pair(seed=35)
    d = gamma_data(a, mean=7.0)
    assert d.mean == 7.0 and d.serr == pytest.approx(gamma_data(a).serr, rel=1e-14)
    d.mean = 2.0
    assert d.mean == 2.0 and gv.mean(d._gvar) == pytest.approx(2.0)
    assert (2 * d).serr == pytest.approx(2 * gamma_data(a).serr, rel=1e-12)


def test_cov_construction():
    values = ar1(0.7, 3000, 3, seed=36) @ np.array([[1.0, 0.5, 0.2], [0.0, 1.0, 0.4], [0.0, 0.0, 1.0]])
    d = gamma_data(values)
    sigma = integrated_autocorrelation_time(values).mean_err
    rho = np.corrcoef(values, rowvar=False)
    np.testing.assert_allclose(d.cov, np.outer(sigma, sigma) * rho, rtol=1e-11)
    assert np.linalg.eigvalsh(d.cov).min() > 0
    np.testing.assert_allclose(np.diag(d.cor), 1.0, rtol=1e-14)
    np.testing.assert_allclose(gv.sdev(d.gvar()), d.serr, rtol=1e-14)
    np.testing.assert_allclose(gv.evalcov(d.gvar(correlated=True)), d.cov, rtol=1e-12)


def test_copy_repr():
    d = gamma_data(ar1(0.5, 500, 2, seed=37))
    c = d.copy()
    assert c.use_gamma and np.allclose(c.serr, d.serr, rtol=1e-14)
    assert "[gamma" in repr(d)


def test_invalid_arguments():
    values = np.ones((10, 2))
    with pytest.raises(ValueError):
        Data(resample_type="bst", data=values, Nresample=10, use_gamma=True)
    with pytest.raises(ValueError):
        gamma_data(values, blocksize=2)
    with pytest.raises(ValueError):
        gamma_data(values, replica_lengths=[3, 3])
    with pytest.raises(TypeError):
        gamma_data(values.astype(complex))
    with pytest.raises(RuntimeError):
        _ = Data(resample_type=None, data=values).tau_int


def test_plain_gvar_mode_unchanged():
    values = ar1(0.7, 1000, 2, seed=38)
    d = Data(resample_type=None, data=values)
    assert not d.use_gamma and d._gamma_blocks is None
    np.testing.assert_allclose(d.serr, values.std(axis=0, ddof=1) / np.sqrt(1000), rtol=1e-14)
    assert not (d + d).use_gamma and "[gvar" in repr(d)


def test_linear_and_ratio():
    a, b = pair(seed=39)
    da, db = gamma_data(a), gamma_data(b)
    linear = derived_quantity(lambda u, v: 2 * u - 3 * v, a, b)
    assert (2 * da - 3 * db).serr == pytest.approx(float(linear.mean_err), rel=1e-11)
    ratio = derived_quantity(lambda u, v: u / v, a, b)
    q = da / db
    assert q.mean == pytest.approx(a.mean() / b.mean(), rel=1e-14)
    assert q.serr == pytest.approx(float(ratio.mean_err), rel=1e-11)
    assert q.tau_int["default"].tau_int == pytest.approx(float(ratio.tau_int), rel=1e-11)
    inplace = gamma_data(a)
    inplace /= db
    assert inplace.serr == pytest.approx(q.serr, rel=1e-14)


def test_numpy_dispatch_and_indexing():
    values = ar1(0.7, 3000, 3, seed=40) + 4.0
    d = gamma_data(values)
    log_ref = derived_quantity(lambda u: np.array([gv.log(x) for x in u]), values)
    np.testing.assert_allclose(np.log(d).serr, log_ref.mean_err, rtol=1e-11)
    sum_ref = integrated_autocorrelation_time(values.sum(axis=1))
    assert np.sum(d).serr == pytest.approx(float(sum_ref.mean_err), rel=1e-11)
    assert np.mean(d).serr == pytest.approx(float(sum_ref.mean_err) / 3, rel=1e-11)
    assert d[1].serr == pytest.approx(float(integrated_autocorrelation_time(values[:, 1]).mean_err), rel=1e-12)
    z = Data.zeros_like(d)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        z[0:1] = 2 * d[1:2]
    assert z.use_gamma
    assert z.serr[0] == pytest.approx(2 * d[1].serr, rel=1e-12) and z.serr[1] == 0.0


def test_two_ensembles_add():
    a, _ = pair(seed=41)
    b, _ = pair(seed=42)
    da, db = gamma_data(a, ensemble="e1"), gamma_data(b, ensemble="e2")
    s = da + db
    assert set(s.tau_int) == {"e1", "e2"}
    assert s.serr**2 == pytest.approx(da.serr**2 + db.serr**2, rel=1e-12)
    with pytest.raises(ValueError):
        _ = (gamma_data(a) + gamma_data(a[:-1])).serr


def test_mixing_warns():
    a, b = pair(seed=43)
    dg, dp = gamma_data(a), Data(resample_type=None, data=b)
    with pytest.warns(UserWarning, match="use_gamma"):
        s = dg + dp
    assert s.serr**2 == pytest.approx(dg.serr**2 + dp.serr**2, rel=1e-12)
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        with suppress_mixing_warning():
            _ = dg * dp


T_FIT = np.arange(6, dtype=float)


def line(t: np.ndarray, p: dict) -> np.ndarray:
    """
    Linear model A + B t.

    Parameters
    ----------
    t : np.ndarray
        Abscissa.
    p : dict
        Parameters A, B.

    Returns
    -------
    np.ndarray
        Model values.
    """
    return p["A"] + p["B"] * t


def expo(t: np.ndarray, p: dict) -> np.ndarray:
    """
    Exponential model A exp(-E t).

    Parameters
    ----------
    t : np.ndarray
        Abscissa.
    p : dict
        Parameters A, E.

    Returns
    -------
    np.ndarray
        Model values.
    """
    return p["A"] * np.exp(-p["E"] * t)


def correlator_like(signal: np.ndarray, n: int = 4000, seed: int = 50) -> np.ndarray:
    """
    Raw data signal(t) + 0.05 signal(t) (x_i + 0.5 z_{i,t}), x and z unit AR(1) chains (rho 0.8 and 0.5).

    Parameters
    ----------
    signal : np.ndarray
        Exact mean per t.
    n : int
        Number of measurements.
    seed : int
        RNG seed.

    Returns
    -------
    np.ndarray
        Raw data of shape (n, len(signal)).
    """
    x = ar1(0.8, n, 1, seed)
    z = ar1(0.5, n, signal.size, seed + 1)
    return signal * (1 + 0.05 * (x + 0.5 * z))


def fit_kwargs(ordinate: Data, **extra: object) -> dict:
    """
    Common arguments of a correlated central-value fit.

    Parameters
    ----------
    ordinate : Data
        Fitted data.
    **extra : object
        Additional arguments.

    Returns
    -------
    dict
        Keyword arguments of correlatoranalyser.fit.
    """
    return dict(abscissa=T_FIT, ordinate=ordinate, central_value_fit=True, central_value_fit_correlated=True,
                resample_fit=False, **extra)


def wls_response(cov: np.ndarray) -> np.ndarray:
    """
    Response (X^T W X)^{-1} X^T W of the linear model A + B t, W = cov^{-1}.

    Parameters
    ----------
    cov : np.ndarray
        Data covariance.

    Returns
    -------
    np.ndarray
        Matrix of shape (2, len(T_FIT)), rows A and B.
    """
    X = np.stack([np.ones_like(T_FIT), T_FIT], axis=1)
    W = np.linalg.inv(cov)
    return np.linalg.solve(X.T @ W @ X, X.T @ W)


@pytest.mark.parametrize("backend", ["iminuit", "lsqfit", "scipy", "linear regression", "hybrid:adam+iminuit"])
def test_fit_linear_matches_derived_quantity(backend):
    from correlatoranalyser import fit

    raw = correlator_like(2.0 + 0.3 * T_FIT)
    ordinate = gamma_data(raw)
    if backend == "linear regression":
        result = fit(backend=backend, parameter_names=("B", "A"), **fit_kwargs(ordinate))
    else:
        result = fit(backend=backend, model=line, p0={"A": 1.0, "B": 0.1}, tolerance=1e-6, strategy=1,
                     **fit_kwargs(ordinate)) if backend not in ("lsqfit", "scipy") else fit(
            backend=backend, model=line, p0={"A": 1.0, "B": 0.1}, **fit_kwargs(ordinate))
    response = wls_response(ordinate.cov)
    reference = derived_quantity(lambda y: np.array([sum(r * y) for r in response]), raw)
    for i, key in enumerate(["A", "B"]):
        assert result.params[key].use_gamma
        assert result.params[key].mean == pytest.approx(float(reference.mean[i]), rel=1e-6)
        assert result.params[key].serr == pytest.approx(float(reference.mean_err[i]), rel=1e-6)
    assert result.params["B"].tau_int["default"].tau_int == pytest.approx(float(reference.tau_int[1]), rel=1e-6)


def test_fit_correlated_error_equals_hessian():
    from correlatoranalyser import fit

    ordinate = gamma_data(correlator_like(2.0 + 0.3 * T_FIT, seed=51))
    result = fit(backend="iminuit", strategy=1, model=line, p0={"A": 1.0, "B": 0.1}, tolerance=1e-6, **fit_kwargs(ordinate))
    propagated = np.sqrt(np.diag(wls_response(ordinate.cov) @ ordinate.cov @ wls_response(ordinate.cov).T))
    for i, key in enumerate(["A", "B"]):
        assert float(result.params_hessian_err[key].mean) == pytest.approx(propagated[i], rel=1e-3)


def test_fit_constant_backend():
    from correlatoranalyser import fit

    raw = correlator_like(np.full(T_FIT.size, 1.5), seed=52)
    ordinate = gamma_data(raw)
    result = fit(backend="constant", constant_name="c", **fit_kwargs(ordinate))
    W = np.linalg.inv(ordinate.cov)
    weights = W.sum(axis=0) / W.sum()
    reference = derived_quantity(lambda y: sum(weights * y), raw)
    assert result.params["c"].serr == pytest.approx(float(reference.mean_err), rel=1e-10)


def test_fit_nonlinear_response_matches_refits():
    from scipy.optimize import minimize

    from correlatoranalyser import fit

    raw = correlator_like(1.3 * np.exp(-0.4 * T_FIT), seed=53)
    ordinate = gamma_data(raw)
    result = fit(backend="iminuit", strategy=1, model=expo, p0={"A": 1.0, "E": 0.3}, tolerance=1e-8, **fit_kwargs(ordinate))
    W = np.linalg.inv(ordinate.cov)
    y_bar = np.asarray(ordinate.mean)

    def refit(y: np.ndarray) -> np.ndarray:
        """Minimiser of the chi2 with fixed W."""
        chi2 = lambda q: (y - expo(T_FIT, {"A": q[0], "E": q[1]})) @ W @ (y - expo(T_FIT, {"A": q[0], "E": q[1]}))
        return minimize(chi2, [1.3, 0.4], method="BFGS", options={"gtol": 1e-12}).x

    primaries = next(iter(ordinate._gamma_blocks.values())).primaries
    stored = np.array([gv.deriv(result.params[k]._gvar, primaries) for k in ["A", "E"]])
    for j in range(T_FIT.size):
        h = 1e-4 * y_bar[j]
        up, down = y_bar.copy(), y_bar.copy()
        up[j] += h
        down[j] -= h
        np.testing.assert_allclose(stored[:, j], (refit(up) - refit(down)) / (2 * h), rtol=1e-4, atol=1e-8)


def test_fit_prior_adds_in_quadrature():
    from correlatoranalyser import Prior, fit

    raw = correlator_like(2.0 + 0.3 * T_FIT, seed=54)
    ordinate = gamma_data(raw)
    sdev = 0.01
    result = fit(backend="iminuit", strategy=1, model=line, p0={"A": 1.0, "B": 0.1}, prior={"B": Prior(0.3, sdev)},
                 tolerance=1e-6, **fit_kwargs(ordinate))
    X = np.stack([np.ones_like(T_FIT), T_FIT], axis=1)
    W = np.linalg.inv(ordinate.cov)
    H = 2 * X.T @ W @ X + np.diag([0.0, 2 / sdev**2])
    response = np.linalg.solve(H, 2 * X.T @ W)
    prior_coef = np.linalg.solve(H, np.array([0.0, 2 / sdev**2]))
    gamma_part = derived_quantity(lambda y: np.array([sum(r * y) for r in response]), raw).mean_err
    for i, key in enumerate(["A", "B"]):
        expected = np.sqrt(gamma_part[i] ** 2 + (prior_coef[i] * sdev) ** 2)
        assert result.params[key].serr == pytest.approx(float(expected), rel=1e-6)


def test_fit_eval_propagates():
    from correlatoranalyser import fit

    raw = correlator_like(2.0 + 0.3 * T_FIT, seed=55)
    ordinate = gamma_data(raw)
    result = fit(backend="iminuit", strategy=1, model=line, p0={"A": 1.0, "B": 0.1}, tolerance=1e-6, **fit_kwargs(ordinate))
    prediction = result.eval(np.array([10.0]))
    assert prediction.use_gamma
    direct = result.params["A"] + 10.0 * result.params["B"]
    assert prediction.serr[0] == pytest.approx(direct.serr, rel=1e-12)


def test_fit_variable_projection_matches_plain():
    from correlatoranalyser import fit

    ordinate = gamma_data(correlator_like(1.3 * np.exp(-0.4 * T_FIT), seed=56))
    plain = fit(backend="iminuit", strategy=1, model=expo, p0={"A": 1.0, "E": 0.3}, tolerance=1e-8, **fit_kwargs(ordinate))
    varpro = fit(backend="iminuit", strategy=1, model=expo, linear_params=["A"], p0={"E": 0.3}, tolerance=1e-8,
                 **fit_kwargs(ordinate))
    for key in ["A", "E"]:
        assert varpro.params[key].use_gamma
        assert varpro.params[key].mean == pytest.approx(plain.params[key].mean, rel=1e-6)
        assert varpro.params[key].serr == pytest.approx(plain.params[key].serr, rel=1e-4)


def test_serialize_round_trip(tmp_path):
    import h5py

    a, b = pair(seed=60)
    w = 1 + 0.2 * np.random.default_rng(61).standard_normal(a.size)
    da = gamma_data(np.stack([a, b], axis=1), rwf=w, ensemble="e1", replica_lengths=[1000, 3000])
    db = gamma_data(b, ensemble="e1", replica_lengths=[1000, 3000])
    file = tmp_path / "gamma.h5"
    with h5py.File(file, "w") as handle:
        da.serialize(handle, "a")
        db.serialize(handle, "b")
    with h5py.File(file, "r") as handle:
        la, lb = Data.deserialize(handle, "a"), Data.deserialize(handle, "b")
    assert la.use_gamma and set(la.tau_int) == {"e1"}
    np.testing.assert_allclose(la.mean, da.mean, rtol=1e-15)
    np.testing.assert_allclose(la.serr, da.serr, rtol=1e-12)
    np.testing.assert_allclose(la.cov, da.cov, rtol=1e-12)
    np.testing.assert_allclose(la.tau_int["e1"].tau_int, da.tau_int["e1"].tau_int, rtol=1e-12)
    assert (la[0] / lb).serr == pytest.approx((da[0] / db).serr, rel=1e-12)


def test_serialize_fit_result(tmp_path):
    import h5py

    from correlatoranalyser import FitResult, fit

    ordinate = gamma_data(correlator_like(2.0 + 0.3 * T_FIT, seed=62))
    result = fit(backend="iminuit", strategy=1, model=line, p0={"A": 1.0, "B": 0.1}, tolerance=1e-6, **fit_kwargs(ordinate))
    file = tmp_path / "fit.h5"
    with h5py.File(file, "w") as handle:
        result.serialize(handle, "fit")
        ordinate.serialize(handle, "ordinate")
    with h5py.File(file, "r") as handle:
        loaded = FitResult.deserialize(handle, "fit")
        loaded_ordinate = Data.deserialize(handle, "ordinate")
    for key in ["A", "B"]:
        assert loaded.params[key].use_gamma
        assert loaded.params[key].serr == pytest.approx(result.params[key].serr, rel=1e-12)
    before = (result.params["B"] - ordinate[2]).serr
    assert (loaded.params["B"] - loaded_ordinate[2]).serr == pytest.approx(before, rel=1e-12)
