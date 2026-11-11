"""
Unit tests for autocorrelation.py, estimator of Wolff Eq. (31), arXiv:hep-lat/0306017.

1. Exact tests
     - hand example (1,-1,1,-1)
     - FFT result equals the direct double sum of Eq. (31), R = 1 and R > 1
     - Gamma(0) = np.var(ddof=0) for R = 1
     - shift invariance, quadratic scaling
     - observables are independent: slice of an (N,M,K) result equals the 1D result
     - replica: no correlation across chunk boundaries
2. NaN handling
     - equals the direct sum over pairs with both entries finite
     - all-NaN observable gives NaN and does not affect the others
3. Statistical tests against exact limits (fixed seeds)
     - white noise: E[Gamma(0)] = (N-1)/N, Gamma(t>0) consistent with 0
     - AR(1): Gamma(t) = rho^t - C/N, C = (1+rho)/(1-rho), Wolff Eq. (32)
4. Input validation
5. Integrated autocorrelation time, Wolff Sec. 3.3
     - tau_int(W) curve equals direct sum of Eqs. (35, 41), tau_int(0) = 1/2
     - Eq. (51) recovers tau_exp = -1/ln(rho) for Gamma(t) = rho^|t|, S = 1 (closed form of Eq. 50)
     - Gamma = (1,0,0,...) gives W = 1; window search equals a scalar loop over Eqs. (51, 52)
     - wiring of Eqs. (49, 42) at the chosen window
     - first zero crossing on hand examples
     - observables independent, NaN/constant observables give NaN
     - AR(1), rho = 0.9: mean consistent with exact truncated tau_int(W), spread consistent with Eq. (42), R = 1, 4
     - white noise: tau_int consistent with 1/2
6. Error of the mean, Wolff Eq. (44)
     - mean equals np.nanmean, mean_err^2 = 2 tau_int Gamma(0) / N, undefined cases
     - AR(1), rho = 0.9: mean_err consistent with exact sqrt(C/N), C = (1+rho)/(1-rho); spread of chain means too
7. Derived quantities, Wolff Eqs. (33, 37)
     - linear F = 2A + 3B equals the analysis of the series 2a + 3b
     - F = A reproduces the primary analysis
     - Gamma_F(t) equals sum_ab f_a f_b Gamma_ab(t) from the direct cross sum, F = A/B, analytic gradient
     - vector valued F: each component equals the scalar call
     - NaN in an input with zero gradient does not remove samples
     - F = A/B of correlated AR(1) chains, exact Gamma_F: value, error, tau_int, spreads; (a0, b0) = (5, 3) cancels
       the slow mode exactly (tau_F = 1.5 while tau_A = 9.5), (1, 3) keeps it (tau_F ~ 8.7)
"""

import numpy as np
import pytest

from correlatoranalyser.autocorrelation import (
    _first_zero_crossing,
    _scale_tau,
    _tau_int_curve,
    _window,
    autocorrelation_function,
    derived_quantity,
    integrated_autocorrelation_time,
)


def direct_gamma(data: np.ndarray, replica_lengths: list[int] | None = None, t_max: int | None = None) -> np.ndarray:
    """
    Direct O(N^2) evaluation of Wolff Eq. (31), restricted to pairs with both entries finite.

    Parameters
    ----------
    data : np.ndarray
        Real array of shape (N, ...).
    replica_lengths : list[int] | None
        Replica lengths, None means R = 1.
    t_max : int | None
        Largest lag, None means min(replica_lengths) // 2.

    Returns
    -------
    np.ndarray
        Gamma(t) for t = 0, ..., t_max.
    """
    n_total = data.shape[0]
    if replica_lengths is None:
        replica_lengths = [n_total]
    if t_max is None:
        t_max = min(replica_lengths) // 2
    flat = data.reshape(n_total, -1)
    out = np.full((t_max + 1, flat.shape[1]), np.nan)
    starts = np.cumsum([0] + replica_lengths[:-1])
    for k in range(flat.shape[1]):
        mean = np.nanmean(flat[:, k]) if np.isfinite(flat[:, k]).any() else np.nan
        for t in range(t_max + 1):
            total = 0.0
            pairs = 0
            for start, n_r in zip(starts, replica_lengths):
                for i in range(n_r - t):
                    x, y = flat[start + i, k], flat[start + i + t, k]
                    if np.isfinite(x) and np.isfinite(y):
                        total += (x - mean) * (y - mean)
                        pairs += 1
            if pairs > 0:
                out[t, k] = total / pairs
    return out.reshape((t_max + 1,) + data.shape[1:])


def ar1_chains(rho: float, n: int, n_chains: int, seed: int) -> np.ndarray:
    """
    Stationary AR(1) chains a_{i+1} = rho a_i + sqrt(1 - rho^2) eta_i, a_1 ~ N(0,1), exact Gamma(t) = rho^t.

    Parameters
    ----------
    rho : float
        Autoregressive coefficient, |rho| < 1.
    n : int
        Chain length.
    n_chains : int
        Number of independent chains.
    seed : int
        RNG seed.

    Returns
    -------
    np.ndarray
        Array of shape (n, n_chains).
    """
    rng = np.random.default_rng(seed)
    eta = rng.standard_normal((n, n_chains))
    a = np.empty((n, n_chains))
    a[0] = eta[0]
    scale = np.sqrt(1.0 - rho**2)
    for i in range(1, n):
        a[i] = rho * a[i - 1] + scale * eta[i]
    return a


def test_hand_example():
    out = autocorrelation_function(np.array([1.0, -1.0, 1.0, -1.0]))
    np.testing.assert_allclose(out, [1.0, -1.0, 1.0], rtol=0, atol=1e-14)


def test_output_range_default():
    assert autocorrelation_function(np.zeros(11)).shape == (6,)
    assert autocorrelation_function(np.zeros(11), replica_lengths=[4, 7]).shape == (3,)
    assert autocorrelation_function(np.zeros((10, 3, 2)), t_max=2).shape == (3, 3, 2)


@pytest.mark.parametrize("shape", [(37,), (40, 3), (25, 2, 4)])
def test_matches_direct_sum(shape):
    data = np.random.default_rng(1).standard_normal(shape) + 3.0
    np.testing.assert_allclose(autocorrelation_function(data), direct_gamma(data), rtol=1e-12, atol=1e-13)


def test_matches_direct_sum_replica():
    data = np.random.default_rng(2).standard_normal((60, 3))
    lengths = [17, 25, 18]
    np.testing.assert_allclose(
        autocorrelation_function(data, replica_lengths=lengths),
        direct_gamma(data, replica_lengths=lengths),
        rtol=1e-12,
        atol=1e-13,
    )


def test_gamma0_is_variance():
    data = np.random.default_rng(3).standard_normal((50, 4))
    np.testing.assert_allclose(autocorrelation_function(data)[0], np.var(data, axis=0), rtol=1e-12)


def test_shift_and_scale():
    data = np.random.default_rng(4).standard_normal((64, 3))
    gamma = autocorrelation_function(data)
    np.testing.assert_allclose(autocorrelation_function(data + 17.5), gamma, rtol=1e-10, atol=1e-12)
    np.testing.assert_allclose(autocorrelation_function(-2.5 * data), 6.25 * gamma, rtol=1e-12, atol=1e-13)


def test_observables_independent():
    data = np.random.default_rng(5).standard_normal((30, 3, 2))
    out = autocorrelation_function(data)
    for m in range(3):
        for k in range(2):
            np.testing.assert_allclose(out[:, m, k], autocorrelation_function(data[:, m, k]), rtol=1e-12, atol=1e-14)


def test_replica_no_cross_boundary():
    chunk = np.array([1.0, -1.0, 1.0, -1.0])
    data = np.concatenate([chunk, -chunk])
    np.testing.assert_allclose(
        autocorrelation_function(data, replica_lengths=[4, 4]), [1.0, -1.0, 1.0], rtol=0, atol=1e-14
    )
    assert not np.allclose(autocorrelation_function(data, t_max=2), [1.0, -1.0, 1.0])


def test_nan_matches_direct_sum():
    rng = np.random.default_rng(6)
    data = rng.standard_normal((45, 3))
    data[rng.random(data.shape) < 0.15] = np.nan
    lengths = [20, 25]
    np.testing.assert_allclose(
        autocorrelation_function(data, replica_lengths=lengths),
        direct_gamma(data, replica_lengths=lengths),
        rtol=1e-12,
        atol=1e-13,
    )


def test_nan_full_observable():
    data = np.random.default_rng(7).standard_normal((20, 2))
    reference = autocorrelation_function(data[:, 0])
    data[:, 1] = np.nan
    out = autocorrelation_function(data)
    assert np.all(np.isnan(out[:, 1]))
    np.testing.assert_allclose(out[:, 0], reference, rtol=1e-12)


def test_white_noise():
    n = 100_000
    data = np.random.default_rng(8).standard_normal(n)
    gamma = autocorrelation_function(data, t_max=20)
    assert abs(gamma[0] - (n - 1) / n) < 5 * np.sqrt(2 / n)
    t = np.arange(1, 21)
    assert np.all(np.abs(gamma[1:]) < 5 / np.sqrt(n - t))


def test_ar1_exact_limit():
    rho, n, n_chains, t_max = 0.5, 2000, 400, 10
    chains = ar1_chains(rho, n, n_chains, seed=9)
    gammas = autocorrelation_function(chains, t_max=t_max)
    mean = gammas.mean(axis=1)
    sem = gammas.std(axis=1, ddof=1) / np.sqrt(n_chains)
    c_exact = (1 + rho) / (1 - rho)
    expected = rho ** np.arange(t_max + 1) - c_exact / n
    assert np.all(np.abs(mean - expected) < 5 * sem)


def test_rejects_complex():
    with pytest.raises(TypeError):
        autocorrelation_function(np.ones(10, dtype=complex))


@pytest.mark.parametrize(
    "kwargs",
    [{"replica_lengths": [5, 4]}, {"replica_lengths": [10, 0]}, {"t_max": 6}, {"t_max": -1}],
)
def test_rejects_invalid_arguments(kwargs):
    with pytest.raises(ValueError):
        autocorrelation_function(np.ones(10), **kwargs)


def test_rejects_scalar():
    with pytest.raises(ValueError):
        autocorrelation_function(np.float64(1.0))


def scalar_window(curve: np.ndarray, n: int, s_tau: float) -> int:
    """
    Scalar loop over Wolff Eqs. (51, 52) as reference for the window search.

    Parameters
    ----------
    curve : np.ndarray
        tau_int(W) for W = 0, ..., t_max of a single observable.
    n : int
        Number of samples.
    s_tau : float
        Factor S.

    Returns
    -------
    int
        First W >= 1 with g(W) < 0, t_max if none.
    """
    for w in range(1, len(curve)):
        if curve[w] <= 0.5:
            tau = np.finfo(np.float64).eps
        else:
            tau = s_tau / np.log((2 * curve[w] + 1) / (2 * curve[w] - 1))
        if np.exp(-w / tau) - tau / np.sqrt(w * n) < 0:
            return w
    return len(curve) - 1


def test_tau_int_curve_direct():
    data = np.random.default_rng(12).standard_normal((40, 3))
    gamma = direct_gamma(data)
    reference = np.array([(gamma[0] + 2 * gamma[1 : w + 1].sum(axis=0)) / (2 * gamma[0]) for w in range(len(gamma))])
    curve = integrated_autocorrelation_time(data).tau_int_curve
    np.testing.assert_allclose(curve, reference, rtol=1e-12)
    np.testing.assert_allclose(curve[0], 0.5, rtol=1e-14)


@pytest.mark.parametrize("rho", [0.1, 0.5, 0.9, 0.99])
def test_scale_tau_exponential(rho):
    tau_int = (1 + rho) / (2 * (1 - rho))
    np.testing.assert_allclose(_scale_tau(np.array(tau_int), 1.0), -1 / np.log(rho), rtol=1e-12)


def test_scale_tau_below_half():
    out = _scale_tau(np.array([0.5, 0.3, -1.0, np.nan]), 1.5)
    assert np.all(out[:3] == np.finfo(np.float64).eps)
    assert np.isnan(out[3])


def test_window_white_noise_gamma():
    curve = _tau_int_curve(np.array([1.0, 0.0, 0.0, 0.0, 0.0]))
    np.testing.assert_allclose(curve, 0.5)
    window, found = _window(curve, np.array(100), 1.5)
    assert window == 1 and found


@pytest.mark.parametrize("s_tau", [1.0, 1.5, 2.0])
def test_window_matches_scalar_loop(s_tau):
    chains = ar1_chains(0.8, 4000, 6, seed=13)
    result = integrated_autocorrelation_time(chains, s_tau=s_tau)
    for k in range(chains.shape[1]):
        assert result.window[k] == scalar_window(result.tau_int_curve[:, k], 4000, s_tau)


def test_window_not_found():
    curve = np.array([0.5, 2.0, 4.0, 8.0])
    window, found = _window(curve, np.array(10**6), 1.5)
    assert window == 3 and not found


def test_bias_correction_and_error():
    data = ar1_chains(0.7, 3000, 4, seed=14)
    corrected = integrated_autocorrelation_time(data)
    plain = integrated_autocorrelation_time(data, bias_correction=False)
    w, n = corrected.window, 3000
    curve_at_w = np.take_along_axis(corrected.tau_int_curve, w[np.newaxis], axis=0)[0]
    np.testing.assert_allclose(plain.tau_int, curve_at_w, rtol=1e-14)
    np.testing.assert_allclose(corrected.tau_int, curve_at_w * (1 + (2 * w + 1) / n), rtol=1e-14)
    tau = corrected.tau_int
    np.testing.assert_allclose(corrected.tau_int_err, np.sqrt(4 / n * (w + 0.5 - tau) * tau**2), rtol=1e-14)


def test_first_zero_crossing():
    assert integrated_autocorrelation_time(np.array([1.0, -1.0, 1.0, -1.0])).first_zero_crossing == 1
    data = np.array([0.0, 0.0, 0.0, 0.0, 1.0, 1.0, 1.0, 1.0])
    assert integrated_autocorrelation_time(data).first_zero_crossing == 3
    assert _first_zero_crossing(np.array([1.0, 0.5, 0.2])) == -1
    assert _first_zero_crossing(np.array([1.0, 0.5, 0.0])) == 2


def test_tau_int_observables_independent():
    data = ar1_chains(0.6, 2000, 6, seed=15).reshape(2000, 3, 2)
    result = integrated_autocorrelation_time(data)
    assert result.tau_int.shape == (3, 2) and result.tau_int_curve.shape == (1001, 3, 2)
    for m in range(3):
        for k in range(2):
            single = integrated_autocorrelation_time(data[:, m, k])
            np.testing.assert_allclose(result.tau_int[m, k], single.tau_int, rtol=1e-12)
            assert result.window[m, k] == single.window


def test_tau_int_undefined():
    data = np.random.default_rng(16).standard_normal((50, 3))
    data[:, 1] = 2.0
    data[:, 2] = np.nan
    result = integrated_autocorrelation_time(data)
    assert np.isfinite(result.tau_int[0])
    assert np.all(np.isnan(result.tau_int[1:])) and np.all(np.isnan(result.tau_int_err[1:]))
    assert np.all(result.window[1:] == -1) and not result.window_found[1:].any()
    assert np.all(result.first_zero_crossing[1:] == -1)
    assert list(result.n_samples) == [50, 50, 0]


@pytest.mark.parametrize("replica_lengths", [None, [5000] * 4])
def test_tau_int_ar1(replica_lengths):
    rho, n, n_chains = 0.9, 20_000, 100
    result = integrated_autocorrelation_time(ar1_chains(rho, n, n_chains, seed=10), replica_lengths=replica_lengths)
    assert result.window_found.all()
    exact = 0.5 + rho * (1 - rho**result.window) / (1 - rho)
    diff = result.tau_int - exact
    assert abs(diff.mean()) < 5 * diff.std(ddof=1) / np.sqrt(n_chains)
    ratio = result.tau_int.std(ddof=1) / result.tau_int_err.mean()
    assert 0.75 < ratio < 1.25


def test_tau_int_white_noise():
    n_chains = 100
    result = integrated_autocorrelation_time(np.random.default_rng(11).standard_normal((10_000, n_chains)))
    assert abs(result.tau_int.mean() - 0.5) < 5 * result.tau_int.std(ddof=1) / np.sqrt(n_chains)


def test_mean_and_error_wiring():
    data = ar1_chains(0.7, 3000, 4, seed=17)
    data[::7, 1] = np.nan
    result = integrated_autocorrelation_time(data)
    np.testing.assert_allclose(result.mean, np.nanmean(data, axis=0), rtol=1e-13)
    expected = np.sqrt(2 * result.tau_int * result.gamma[0] / result.n_samples)
    np.testing.assert_allclose(result.mean_err, expected, rtol=1e-14)


def test_mean_undefined():
    data = np.random.default_rng(18).standard_normal((50, 3))
    data[:, 1] = 2.0
    data[:, 2] = np.nan
    result = integrated_autocorrelation_time(data)
    assert np.isfinite(result.mean_err[0])
    assert result.mean[1] == 2.0 and np.isnan(result.mean_err[1])
    assert np.isnan(result.mean[2]) and np.isnan(result.mean_err[2])


def test_mean_err_ar1():
    rho, n, n_chains = 0.9, 20_000, 100
    result = integrated_autocorrelation_time(ar1_chains(rho, n, n_chains, seed=10))
    exact = np.sqrt((1 + rho) / (1 - rho) / n)
    ratio = result.mean_err / exact
    assert abs(ratio.mean() - 1) < 5 * ratio.std(ddof=1) / np.sqrt(n_chains)
    assert 0.75 < result.mean.std(ddof=1) / exact < 1.25


def direct_cross_gamma(x: np.ndarray, y: np.ndarray, t_max: int) -> np.ndarray:
    """
    Direct evaluation of Wolff Eq. (31) for the pair (x, y), R = 1, no NaN.

    Parameters
    ----------
    x : np.ndarray
        Series of length N.
    y : np.ndarray
        Series of length N.
    t_max : int
        Largest lag.

    Returns
    -------
    np.ndarray
        Gamma_xy(t) for t = 0, ..., t_max.
    """
    n = len(x)
    dx, dy = x - x.mean(), y - y.mean()
    return np.array([np.sum(dx[: n - t] * dy[t:]) / (n - t) for t in range(t_max + 1)])


def ratio(a, b):
    """
    Ratio of two primaries.

    Parameters
    ----------
    a : gvar.GVar
        Numerator.
    b : gvar.GVar
        Denominator.

    Returns
    -------
    gvar.GVar
        a / b.
    """
    return a / b


def correlated_pair(
    n: int, n_chains: int, seed: int, offsets: tuple[float, float] = (5.0, 3.0)
) -> tuple[np.ndarray, np.ndarray]:
    """
    a = a0 + x, b = b0 + 0.6 x + 0.8 z with independent unit AR(1) chains x (rho = 0.9) and z (rho = 0.5).

    Parameters
    ----------
    n : int
        Chain length.
    n_chains : int
        Number of independent chains.
    seed : int
        RNG seed, z uses seed + 1.
    offsets : tuple[float, float]
        Exact means (a0, b0).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        a and b, each of shape (n, n_chains).
    """
    x = ar1_chains(0.9, n, n_chains, seed)
    z = ar1_chains(0.5, n, n_chains, seed + 1)
    return offsets[0] + x, offsets[1] + 0.6 * x + 0.8 * z


def ratio_exact(offsets: tuple[float, float], window: np.ndarray) -> tuple[float, np.ndarray]:
    r"""
    Exact Gamma_F(t) = k_x^2 0.9^t + k_z^2 0.5^t of F = a/b for :func:`correlated_pair`, with
    k_x = f_a + 0.6 f_b, k_z = 0.8 f_b and f = (1/b0, -a0/b0^2).

    Parameters
    ----------
    offsets : tuple[float, float]
        Exact means (a0, b0).
    window : np.ndarray
        Summation windows W.

    Returns
    -------
    tuple[float, np.ndarray]
        C_F = sum_t Gamma_F(t) and the truncated tau_int,F(W) = sum_{|t|<=W} Gamma_F(t) / (2 Gamma_F(0)).
    """
    a0, b0 = offsets
    f_a, f_b = 1 / b0, -a0 / b0**2
    weights = {0.9: (f_a + 0.6 * f_b) ** 2, 0.5: (0.8 * f_b) ** 2}
    c_f = sum(w * (1 + r) / (1 - r) for r, w in weights.items())
    truncated = sum(w * (1 + 2 * r * (1 - r**window) / (1 - r)) for r, w in weights.items())
    return c_f, truncated / (2 * sum(weights.values()))


def test_derived_linear():
    a, b = correlated_pair(3000, 3, seed=20)
    result = derived_quantity(lambda u, v: 2 * u + 3 * v, a, b)
    reference = integrated_autocorrelation_time(2 * a + 3 * b)
    for field in ["mean", "mean_err", "tau_int", "tau_int_err", "gamma"]:
        np.testing.assert_allclose(getattr(result, field), getattr(reference, field), rtol=1e-11, atol=1e-13)
    assert np.all(result.window == reference.window)


def test_derived_identity():
    data = ar1_chains(0.7, 2000, 3, seed=21)
    result = derived_quantity(lambda u: u, data)
    reference = integrated_autocorrelation_time(data)
    for field in ["mean", "mean_err", "tau_int", "tau_int_err", "gamma"]:
        np.testing.assert_allclose(getattr(result, field), getattr(reference, field), rtol=1e-12, atol=1e-14)


def test_derived_projection_equals_contraction():
    a, b = correlated_pair(400, 1, seed=22)
    a, b = a[:, 0], b[:, 0]
    result = derived_quantity(ratio, a, b)
    f = np.array([1 / b.mean(), -a.mean() / b.mean() ** 2])
    t_max = 200
    series = [a, b]
    contraction = sum(
        f[i] * f[j] * direct_cross_gamma(series[i], series[j], t_max) for i in range(2) for j in range(2)
    )
    np.testing.assert_allclose(result.gamma, contraction, rtol=1e-10, atol=1e-15)
    assert result.mean == pytest.approx(a.mean() / b.mean(), rel=1e-14)


def test_derived_vector_output():
    a, b = correlated_pair(1500, 6, seed=23)
    a, b = a.reshape(1500, 2, 3), b.reshape(1500, 2, 3)
    result = derived_quantity(ratio, a, b)
    assert result.mean.shape == (2, 3) and result.gamma.shape == (751, 2, 3)
    for m in range(2):
        for k in range(3):
            single = derived_quantity(ratio, a[:, m, k], b[:, m, k])
            np.testing.assert_allclose(result.tau_int[m, k], single.tau_int, rtol=1e-12)
            np.testing.assert_allclose(result.mean_err[m, k], single.mean_err, rtol=1e-12)


def test_derived_nan_zero_gradient():
    data = ar1_chains(0.7, 2000, 2, seed=24)
    data[::5, 1] = np.nan
    result = derived_quantity(lambda u: u[0], data)
    reference = integrated_autocorrelation_time(data[:, 0])
    assert result.n_samples == 2000
    np.testing.assert_allclose(result.mean_err, reference.mean_err, rtol=1e-12)
    both = derived_quantity(lambda u: u[0] + u[1], data)
    assert both.n_samples == 1600


@pytest.mark.parametrize("offsets", [(5.0, 3.0), (1.0, 3.0)])
def test_derived_ratio_ar1(offsets):
    n, n_chains = 20_000, 100
    a, b = correlated_pair(n, n_chains, seed=25, offsets=offsets)
    result = derived_quantity(ratio, a, b)
    c_f, tau_exact = ratio_exact(offsets, result.window)
    sigma = np.sqrt(c_f / n)
    assert result.window_found.all()
    deviation = result.mean - offsets[0] / offsets[1]
    assert abs(deviation.mean()) < 5 * deviation.std(ddof=1) / np.sqrt(n_chains)
    assert 0.75 < deviation.std(ddof=1) / sigma < 1.25
    err_ratio = result.mean_err / sigma
    assert abs(err_ratio.mean() - 1) < 5 * err_ratio.std(ddof=1) / np.sqrt(n_chains)
    tau_dev = result.tau_int - tau_exact
    assert abs(tau_dev.mean()) < 5 * tau_dev.std(ddof=1) / np.sqrt(n_chains)
    assert 0.75 < result.tau_int.std(ddof=1) / result.tau_int_err.mean() < 1.25


def test_derived_rejects_invalid():
    with pytest.raises(ValueError):
        derived_quantity(ratio)
    with pytest.raises(ValueError):
        derived_quantity(ratio, np.ones(10), np.ones(11))
    with pytest.raises(TypeError):
        derived_quantity(lambda u: u, np.ones(10, dtype=complex))
