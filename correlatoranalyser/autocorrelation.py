r"""
Autocorrelation analysis of Monte Carlo time series following
U. Wolff, "Monte Carlo errors with less errors", Comput. Phys. Commun. 156, 143 (2004), arXiv:hep-lat/0306017.
"""

from collections.abc import Callable, Sequence
from typing import Any, NamedTuple

import gvar as gv
import numpy as np
from scipy.fft import irfft, next_fast_len, rfft


def _lagged_products(x: np.ndarray, n_lags: int) -> np.ndarray:
    r"""
    Lagged sums :math:`S(t) = \sum_{i=1}^{N-t} x_i x_{i+t}` along axis 0 via a zero padded FFT.

    Parameters
    ----------
    x : np.ndarray
        Real array, axis 0 is the Monte Carlo time of length N.
    n_lags : int
        Number of lags t = 0, ..., n_lags - 1 to return, n_lags <= N.

    Returns
    -------
    np.ndarray
        Array of shape (n_lags, *x.shape[1:]).
    """
    n_fft = next_fast_len(2 * x.shape[0], real=True)
    x_hat = rfft(x, n=n_fft, axis=0)
    return irfft(x_hat.real**2 + x_hat.imag**2, n=n_fft, axis=0)[:n_lags]


def autocorrelation_function(
    data: np.ndarray, replica_lengths: Sequence[int] | None = None, t_max: int | None = None
) -> np.ndarray:
    r"""
    Estimator :math:`\bar\Gamma(t)` of the autocorrelation function, Wolff Eq. (31).

    .. math::
        \bar\Gamma(t) = \frac{1}{N - R t} \sum_{r=1}^{R} \sum_{i=1}^{N_r - t}
        (a^{i,r} - \bar{\bar a})(a^{i+t,r} - \bar{\bar a}),

    with the global mean :math:`\bar{\bar a}` over all N = sum_r N_r entries (Wolff Eqs. 7, 8). Axis 0 of
    ``data`` is the Monte Carlo time, the replica are consecutive chunks of it. All other axes are independent
    observables. NaN entries are treated as missing: the mean is taken over the finite entries, only pairs
    with both entries finite enter the sum and the normalization counts these pairs. Without NaN this is
    identical to Eq. (31). A lag without valid pairs yields NaN.

    Parameters
    ----------
    data : np.ndarray
        Real array of shape (N, ...).
    replica_lengths : Sequence[int] | None
        Lengths N_r of the R replica, sum(N_r) = N. None means R = 1.
    t_max : int | None
        Largest lag, 0 <= t_max <= min_r(N_r) // 2. None means min_r(N_r) // 2.

    Returns
    -------
    np.ndarray
        :math:`\bar\Gamma(t)` for t = 0, ..., t_max, shape (t_max + 1, ...).
    """
    data = np.asarray(data)
    if not np.isrealobj(data):
        raise TypeError("autocorrelation_function: data must be real")
    if data.ndim < 1 or data.shape[0] < 1:
        raise ValueError(f"autocorrelation_function: data needs a non empty axis 0, got shape {data.shape}")
    data = data.astype(np.float64, copy=False)
    n_total = data.shape[0]

    if replica_lengths is None:
        replica_lengths = [n_total]
    replica_lengths = [int(n) for n in replica_lengths]
    if any(n < 1 for n in replica_lengths):
        raise ValueError(f"autocorrelation_function: replica lengths must be positive, got {replica_lengths}")
    if sum(replica_lengths) != n_total:
        raise ValueError(
            f"autocorrelation_function: sum of replica lengths {sum(replica_lengths)} != N = {n_total}"
        )

    t_upper = min(replica_lengths) // 2
    if t_max is None:
        t_max = t_upper
    if not 0 <= t_max <= t_upper:
        raise ValueError(f"autocorrelation_function: t_max must be in [0, {t_upper}], got {t_max}")
    n_lags = t_max + 1

    finite = np.isfinite(data)
    has_missing = not finite.all()
    with np.errstate(invalid="ignore", divide="ignore"):
        if has_missing:
            n_finite = finite.sum(axis=0)
            mean = np.where(n_finite > 0, np.where(finite, data, 0.0).sum(axis=0) / n_finite, np.nan)
        else:
            mean = data.mean(axis=0)
        deviation = np.where(finite, data - mean, 0.0)

        numerator = np.zeros((n_lags,) + data.shape[1:])
        counts = np.zeros((n_lags,) + data.shape[1:])
        boundaries = np.cumsum([0] + replica_lengths)
        for start, stop in zip(boundaries[:-1], boundaries[1:]):
            numerator += _lagged_products(deviation[start:stop], n_lags)
            if has_missing:
                counts += np.rint(_lagged_products(finite[start:stop].astype(np.float64), n_lags))
        if not has_missing:
            t = np.arange(n_lags).reshape((n_lags,) + (1,) * (data.ndim - 1))
            counts = counts + (n_total - len(replica_lengths) * t)

        return np.where(counts > 0, numerator / counts, np.nan)


def project(flat: np.ndarray, mean: np.ndarray, gradient: np.ndarray) -> np.ndarray:
    r"""
    Projected fluctuations :math:`a_F^{i} = \sum_\alpha \bar f_{F\alpha} (a^i_\alpha - \bar{\bar a}_\alpha)`, Wolff Eq. (37).

    An entry is NaN wherever an input with nonzero gradient is not finite.

    Parameters
    ----------
    flat : np.ndarray
        Primary data of shape (N, P).
    mean : np.ndarray
        Primary means of shape (P,).
    gradient : np.ndarray
        Gradient of shape (n_out, P).

    Returns
    -------
    np.ndarray
        Projected data of shape (N, n_out).
    """
    finite = np.isfinite(flat)
    deviation = np.where(finite, flat - mean, 0.0)
    projected = deviation @ gradient.T
    missing = (~finite).astype(np.float64) @ (gradient != 0).T.astype(np.float64) > 0
    return np.where(missing, np.nan, projected)


class TauInt(NamedTuple):
    r"""
    Result of :func:`integrated_autocorrelation_time`. Shapes refer to data of shape (N, ...).

    Attributes
    ----------
    mean : np.ndarray
        Mean :math:`\bar{\bar a}` over the finite entries (Wolff Eq. 7).
    mean_err : np.ndarray
        Error of ``mean``, :math:`\bar\sigma = \sqrt{\bar C(W)/N}` (Wolff Eq. 44), with
        :math:`\bar C(W) = 2\bar\tau_\mathrm{int}\bar\Gamma(0)`; NaN where ``tau_int`` is undefined.
    tau_int : np.ndarray
        :math:`\bar\tau_\mathrm{int}` at the chosen window, Wolff Eq. (41), bias corrected by Eq. (49) if requested.
    tau_int_err : np.ndarray
        Error of ``tau_int`` from Wolff Eq. (42).
    window : np.ndarray
        Chosen summation window W, first W with g(W) < 0 (Wolff Eq. 52); t_max if none, -1 if undefined.
    window_found : np.ndarray
        True where g(W) turned negative for some W <= t_max.
    first_zero_crossing : np.ndarray
        First lag t with :math:`\bar\Gamma(t) \le 0`; -1 if none up to t_max or undefined.
    tau_int_curve : np.ndarray
        Uncorrected :math:`\bar\tau_\mathrm{int}(W)` for W = 0, ..., t_max, Wolff Eqs. (35, 41).
    tau_int_curve_err : np.ndarray
        Wolff Eq. (42) evaluated at each W of ``tau_int_curve``; values at different W are strongly correlated.
    gamma : np.ndarray
        :math:`\bar\Gamma(t)` for t = 0, ..., t_max, Wolff Eq. (31).
    n_samples : np.ndarray
        Number of finite entries N per observable.
    """

    mean: np.ndarray
    mean_err: np.ndarray
    tau_int: np.ndarray
    tau_int_err: np.ndarray
    window: np.ndarray
    window_found: np.ndarray
    first_zero_crossing: np.ndarray
    tau_int_curve: np.ndarray
    tau_int_curve_err: np.ndarray
    gamma: np.ndarray
    n_samples: np.ndarray


def _tau_int_curve(gamma: np.ndarray) -> np.ndarray:
    r"""
    Truncated sum :math:`\bar\tau_\mathrm{int}(W) = [\bar\Gamma(0) + 2\sum_{t=1}^W \bar\Gamma(t)] / (2\bar\Gamma(0))`,
    Wolff Eqs. (35, 41).

    Parameters
    ----------
    gamma : np.ndarray
        :math:`\bar\Gamma(t)`, t along axis 0.

    Returns
    -------
    np.ndarray
        :math:`\bar\tau_\mathrm{int}(W)` for W = 0, ..., gamma.shape[0] - 1; NaN where :math:`\bar\Gamma(0) \le 0`.
    """
    with np.errstate(invalid="ignore", divide="ignore"):
        curve = (2.0 * np.cumsum(gamma, axis=0) - gamma[0]) / (2.0 * gamma[0])
    return np.where(gamma[0] > 0, curve, np.nan)


def _scale_tau(tau_int: np.ndarray, s_tau: float) -> np.ndarray:
    r"""
    Scale :math:`\bar\tau = S / \ln[(2\bar\tau_\mathrm{int} + 1) / (2\bar\tau_\mathrm{int} - 1)]`, Wolff Eq. (51).

    Parameters
    ----------
    tau_int : np.ndarray
        Integrated autocorrelation time(s).
    s_tau : float
        Factor S of the hypothesis :math:`\tau = S \tau_\mathrm{int}`.

    Returns
    -------
    np.ndarray
        :math:`\bar\tau`; machine epsilon where :math:`\bar\tau_\mathrm{int} \le 1/2`, NaN where tau_int is NaN.
    """
    tau_int = np.asarray(tau_int, dtype=np.float64)
    above = tau_int > 0.5
    safe = np.where(above, tau_int, 1.0)
    tau = s_tau / np.log((2.0 * safe + 1.0) / (2.0 * safe - 1.0))
    return np.where(above, tau, np.where(np.isnan(tau_int), np.nan, np.finfo(np.float64).eps))


def _window(curve: np.ndarray, n_samples: np.ndarray, s_tau: float) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Automatic window: first W >= 1 with :math:`g(W) = e^{-W/\bar\tau(W)} - \bar\tau(W)/\sqrt{W N} < 0`, Wolff Eq. (52).

    Parameters
    ----------
    curve : np.ndarray
        Uncorrected :math:`\bar\tau_\mathrm{int}(W)` for W = 0, ..., t_max along axis 0.
    n_samples : np.ndarray
        Number of samples N per observable, broadcastable to curve.shape[1:].
    s_tau : float
        Factor S of Wolff Eq. (51).

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        Window W (t_max if g never turns negative, -1 where the curve is NaN) and a mask where g turned negative.
    """
    t_max = curve.shape[0] - 1
    obs_shape = curve.shape[1:]
    defined = np.isfinite(curve[0])
    if t_max == 0:
        return np.where(defined, 0, -1), np.zeros(obs_shape, dtype=bool)
    w = np.arange(1, t_max + 1, dtype=np.float64).reshape((t_max,) + (1,) * len(obs_shape))
    tau = _scale_tau(curve[1:], s_tau)
    with np.errstate(invalid="ignore", divide="ignore", over="ignore"):
        g = np.exp(-w / tau) - tau / np.sqrt(w * n_samples)
    negative = g < 0
    found = negative.any(axis=0)
    window = np.where(found, np.argmax(negative, axis=0) + 1, t_max)
    return np.where(defined, window, -1), found & defined


def _first_zero_crossing(gamma: np.ndarray) -> np.ndarray:
    r"""
    First lag t with :math:`\bar\Gamma(t) \le 0`.

    Parameters
    ----------
    gamma : np.ndarray
        :math:`\bar\Gamma(t)`, t along axis 0.

    Returns
    -------
    np.ndarray
        Lag t_0 per observable; -1 if there is none.
    """
    non_positive = gamma <= 0
    return np.where(non_positive.any(axis=0), np.argmax(non_positive, axis=0), -1)


def integrated_autocorrelation_time(
    data: np.ndarray, replica_lengths: Sequence[int] | None = None, s_tau: float = 1.5, bias_correction: bool = True
) -> TauInt:
    r"""
    Integrated autocorrelation time with Wolff's automatic windowing procedure (Sec. 3.3).

    :math:`\bar\Gamma(t)` from :func:`autocorrelation_function` (t <= min_r(N_r) // 2) is summed to
    :math:`\bar\tau_\mathrm{int}(W)` (Eqs. 35, 41). The window is the first W with g(W) < 0 (Eqs. 51, 52), searched on
    the uncorrected curve. At this W the bias correction :math:`(1 + (2W+1)/N)` (Eq. 49) is applied if requested and
    the error follows from Eq. (42). The error of the mean is :math:`\sqrt{2\bar\tau_\mathrm{int}\bar\Gamma(0)/N}`
    (Eq. 44). N is the number of finite entries per observable. Observables with
    :math:`\bar\Gamma(0) \le 0` or without finite data give NaN.

    Parameters
    ----------
    data : np.ndarray
        Real array of shape (N, ...), axis 0 is the Monte Carlo time.
    replica_lengths : Sequence[int] | None
        Lengths N_r of the R replica, sum(N_r) = N. None means R = 1.
    s_tau : float
        Factor S in the hypothesis :math:`\tau = S \tau_\mathrm{int}`, Wolff recommends 1 to 2.
    bias_correction : bool
        Apply Wolff Eq. (49) to the result at the chosen window.

    Returns
    -------
    TauInt
        Named tuple with the results, see :class:`TauInt`.
    """
    gamma = autocorrelation_function(data, replica_lengths=replica_lengths)
    values = np.asarray(data, dtype=np.float64)
    finite = np.isfinite(values)
    n_samples = finite.sum(axis=0)
    curve = _tau_int_curve(gamma)
    window, found = _window(curve, n_samples, s_tau)
    defined = window >= 0

    w_index = np.where(defined, window, 0)
    tau_int = np.take_along_axis(curve, w_index[np.newaxis, ...], axis=0)[0]
    tau_int = np.where(defined, tau_int, np.nan)
    with np.errstate(invalid="ignore", divide="ignore"):
        if bias_correction:
            tau_int = tau_int * (1.0 + (2.0 * window + 1.0) / n_samples)
        tau_int_err = np.sqrt(4.0 / n_samples * (window + 0.5 - tau_int) * tau_int**2)
        w_all = np.arange(curve.shape[0]).reshape((curve.shape[0],) + (1,) * (curve.ndim - 1))
        curve_err = np.sqrt(4.0 / n_samples * (w_all + 0.5 - curve) * curve**2)
        mean = np.where(finite, values, 0.0).sum(axis=0) / n_samples
        mean_err = np.sqrt(2.0 * tau_int * gamma[0] / n_samples)

    return TauInt(
        mean=np.where(n_samples > 0, mean, np.nan),
        mean_err=np.where(defined, mean_err, np.nan),
        tau_int=tau_int,
        tau_int_err=np.where(defined, tau_int_err, np.nan),
        window=window,
        window_found=found,
        first_zero_crossing=np.where(defined, _first_zero_crossing(gamma), -1),
        tau_int_curve=curve,
        tau_int_curve_err=curve_err,
        gamma=gamma,
        n_samples=n_samples,
    )


def derived_quantity(
    func: Callable[..., Any],
    *data: np.ndarray,
    replica_lengths: Sequence[int] | None = None,
    s_tau: float = 1.5,
    bias_correction: bool = True,
) -> TauInt:
    r"""
    Value, error and integrated autocorrelation time of a derived quantity F = func(A_1, A_2, ...), Wolff Sec. 3.

    The primaries are the means :math:`\bar{\bar a}_\alpha` of the arrays in ``data`` (Wolff Eq. 7), the value is
    :math:`F(\bar{\bar a})` (Eq. 15). The gradient :math:`\bar f_\alpha` at :math:`\bar{\bar a}` (Eq. 17) is
    computed exactly with ``gvar.deriv``. The data are projected,
    :math:`a_F^i = \sum_\alpha \bar f_\alpha (a^i_\alpha - \bar{\bar a}_\alpha)` (Eq. 37), and the projected
    series is analysed by :func:`integrated_autocorrelation_time`; its :math:`\bar\Gamma(t)` equals the projected
    autocorrelation :math:`\bar\Gamma_F(t)` of Eq. (33). Without NaN this is Wolff's procedure exactly. With NaN, the
    primary means use all finite entries, while :math:`a_F^i` is missing wherever an input with
    :math:`\bar f_\alpha \ne 0` is missing.

    Parameters
    ----------
    func : Callable[..., Any]
        F, called as func(A_1, A_2, ...) with A_k an array of gvar.GVar of shape data[k].shape[1:]. Must be built from
        operations gvar supports. Returns a scalar or an array.
    *data : np.ndarray
        Real arrays of shape (N, ...) sharing the Monte Carlo time axis 0.
    replica_lengths : Sequence[int] | None
        Lengths N_r of the R replica, sum(N_r) = N. None means R = 1.
    s_tau : float
        Factor S of Wolff Eq. (51).
    bias_correction : bool
        Apply Wolff Eq. (49) at the chosen window.

    Returns
    -------
    TauInt
        Results for the projected series with ``mean`` replaced by :math:`F(\bar{\bar a})`; shapes follow the
        output of func.
    """
    if len(data) == 0:
        raise ValueError("derived_quantity: at least one data array is required")
    arrays = [np.asarray(d) for d in data]
    if not all(np.isrealobj(a) for a in arrays):
        raise TypeError("derived_quantity: data must be real")
    if any(a.ndim < 1 for a in arrays) or len({a.shape[0] for a in arrays}) != 1:
        raise ValueError(f"derived_quantity: data must share axis 0, got shapes {[a.shape for a in arrays]}")
    arrays = [a.astype(np.float64, copy=False) for a in arrays]
    n_total = arrays[0].shape[0]

    flat = np.concatenate([a.reshape(n_total, -1) for a in arrays], axis=1)
    finite = np.isfinite(flat)
    n_finite = finite.sum(axis=0)
    with np.errstate(invalid="ignore", divide="ignore"):
        mean = np.where(n_finite > 0, np.where(finite, flat, 0.0).sum(axis=0) / n_finite, np.nan)

    primaries = gv.gvar(mean, np.ones_like(mean))
    sizes = np.cumsum([0] + [a[0].size for a in arrays])
    args = [primaries[i:j].reshape(a.shape[1:]) for i, j, a in zip(sizes[:-1], sizes[1:], arrays)]
    args = [arg[()] if arg.ndim == 0 else arg for arg in args]
    out = np.asarray(func(*args), dtype=object)
    value = np.asarray(gv.mean(out), dtype=np.float64)
    gradient = np.asarray(gv.deriv(out, primaries), dtype=np.float64).reshape(out.size, -1)

    projected = project(flat, mean, gradient).reshape((n_total,) + out.shape)

    result = integrated_autocorrelation_time(
        projected, replica_lengths=replica_lengths, s_tau=s_tau, bias_correction=bias_correction
    )
    return result._replace(mean=value)
