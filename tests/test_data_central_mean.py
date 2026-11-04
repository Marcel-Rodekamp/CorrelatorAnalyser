r"""
    Tests for the central value semantics of Data:

        _mean is computed once from the raw data passed to the constructor (reweighted direct average
        sum(w x) / sum(w) over all configurations, never from the resamples) and stored.
        Derived Data get f(mean_1, mean_2, ...) as mean and f(rspl_1[k], rspl_2[k], ...) as resamples.
        The getter returns the stored value, the setter replaces it.
"""

import h5py as h5
import numpy as np
import pytest

from correlatoranalyser import Data

N = 203
T = 5
NBST = 64


@pytest.fixture(scope="module")
def raw():
    rng = np.random.default_rng(12)
    x1 = 1.0 + 0.3 * rng.standard_normal((N, T))
    x2 = 2.0 + 0.3 * rng.standard_normal((N, T))
    w = np.exp(0.4 * rng.standard_normal(N))
    return x1, x2, w


def direct(x, w=None):
    if w is None:
        return np.mean(x, axis=0)
    return np.tensordot(w, x, axes=(0, 0)) / np.sum(w)


def make(rt, x, w=None, blocksize=None):
    return Data(resample_type=rt, data=x, rwf=w, Nresample=NBST, blocksize=blocksize)


MODES = [("jkn", False, None), ("jkn", True, None), ("jkn", True, 4), ("bst", False, None), ("bst", True, None),
         ("bst", True, 4), ("bst", False, 4), (None, False, None), (None, True, None), (None, True, 4)]


class TestPrimaryMean:
    @pytest.mark.parametrize("rt,use_w,bs", MODES)
    def test_mean_is_direct_estimate(self, raw, rt, use_w, bs):
        x1, _, w = raw
        d = make(rt, x1, w if use_w else None, bs)
        np.testing.assert_allclose(d.mean, direct(x1, w if use_w else None), rtol=1e-12)

    def test_jkn_unweighted_unblocked_equals_mean_of_resamples(self, raw):
        x1, _, _ = raw
        d = make("jkn", x1)
        np.testing.assert_allclose(d.mean, np.mean(d.rspl, axis=0), rtol=1e-12)

    def test_bst_mean_is_not_mean_of_resamples(self, raw):
        x1, _, _ = raw
        d = make("bst", x1)
        assert not np.allclose(d.mean, np.mean(d.rspl, axis=0), rtol=1e-12, atol=0)

    def test_gvar_blocked_reweighted_mean_is_normalised(self, raw):
        x1, _, w = raw
        d = make(None, x1, 3.0 * w, 4)
        np.testing.assert_allclose(d.mean, direct(x1, w), rtol=1e-12)

    def test_explicit_mean_is_kept(self, raw):
        x1, _, _ = raw
        m = np.full(T, 7.0)
        d = Data(resample_type="bst", data=x1, mean=m, Nresample=NBST)
        np.testing.assert_array_equal(d.mean, m)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_serr_independent_of_stored_mean(self, raw, rt):
        x1, _, w = raw
        d = make(rt, x1, w)
        err = d.serr.copy()
        d.mean = d.mean + 100.0
        np.testing.assert_array_equal(d.serr, err)


class TestGetterSetter:
    def test_getter_returns_stored_value(self, raw):
        x1, _, _ = raw
        d = make("bst", x1)
        d._mean = np.full(T, 3.0)
        np.testing.assert_array_equal(d.mean, np.full(T, 3.0))

    def test_modifying_resamples_does_not_touch_mean(self, raw):
        x1, _, _ = raw
        d = make("bst", x1)
        before = d.mean.copy()
        d.rspl[...] += 100.0
        np.testing.assert_array_equal(d.mean, before)

    def test_setter_replaces(self, raw):
        x1, _, _ = raw
        d = make("jkn", x1)
        d.mean = np.zeros(T)
        np.testing.assert_array_equal(d.mean, np.zeros(T))
        with pytest.raises(ValueError):
            d.mean = np.zeros(T + 1)

    def test_pseudobootstrap_mean_is_argument(self):
        d = Data.pseudoBootstrap(mean=2.5, sdev=0.1, Nresample=NBST)
        assert d.mean == 2.5


class TestPlugIn:
    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    @pytest.mark.parametrize("op", [lambda a, b: a + b, lambda a, b: a - b, lambda a, b: a * b,
                                    lambda a, b: a / b, lambda a, b: a ** b])
    def test_data_data(self, raw, rt, op):
        x1, x2, w = raw
        d1, d2 = make(rt, x1, w), make(rt, x2, w)
        r = op(d1, d2)
        np.testing.assert_allclose(r.mean, op(d1.mean, d2.mean), rtol=1e-12)
        np.testing.assert_allclose(r.rspl, op(d1.rspl, d2.rspl), rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    @pytest.mark.parametrize("other", [2.0, np.linspace(1.0, 2.0, T)])
    @pytest.mark.parametrize("op", [lambda a, b: a + b, lambda a, b: b + a, lambda a, b: a - b,
                                    lambda a, b: b - a, lambda a, b: a * b, lambda a, b: b * a,
                                    lambda a, b: a / b, lambda a, b: b / a, lambda a, b: a ** b])
    def test_data_other(self, raw, rt, other, op):
        x1, _, w = raw
        d = make(rt, x1, w)
        r = op(d, other)
        np.testing.assert_allclose(r.mean, op(d.mean, other), rtol=1e-12)
        np.testing.assert_allclose(r.rspl, op(d.rspl, other), rtol=1e-12)

    def test_nonlinear_bst_mean_is_function_of_mean(self, raw):
        x1, _, _ = raw
        d = make("bst", x1)
        sq = d ** 2
        np.testing.assert_allclose(sq.mean, d.mean ** 2, rtol=1e-12)
        assert not np.allclose(sq.mean, np.mean(sq.rspl, axis=0), rtol=1e-12, atol=0)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_negative(self, raw, rt):
        x1, _, _ = raw
        d = make(rt, x1)
        np.testing.assert_allclose((-d).mean, -d.mean, rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_inplace(self, raw, rt):
        x1, x2, w = raw
        for op in ("__iadd__", "__isub__", "__imul__", "__itruediv__"):
            for other in (make(rt, x2, w), 3.0, np.linspace(1.0, 2.0, T)):
                d = make(rt, x1, w)
                m0 = d.mean.copy()
                getattr(d, op)(other)
                other_mean = other.mean if isinstance(other, Data) else other
                expected = {"__iadd__": np.add, "__isub__": np.subtract, "__imul__": np.multiply,
                            "__itruediv__": np.divide}[op](m0, other_mean)
                np.testing.assert_allclose(d.mean, expected, rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    @pytest.mark.parametrize("fn", [np.exp, np.log, np.sqrt, np.sin])
    def test_unary_ufunc(self, raw, rt, fn):
        x1, _, _ = raw
        d = make(rt, x1)
        r = fn(d)
        np.testing.assert_allclose(r.mean, fn(d.mean), rtol=1e-12)
        np.testing.assert_allclose(r.rspl, fn(d.rspl), rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_binary_ufunc(self, raw, rt):
        x1, x2, w = raw
        d1, d2 = make(rt, x1, w), make(rt, x2, w)
        for fn in (np.add, np.maximum, np.arctan2):
            r = fn(d1, d2)
            np.testing.assert_allclose(r.mean, fn(d1.mean, d2.mean), rtol=1e-12)
        r = np.multiply(d1, 2.0)
        np.testing.assert_allclose(r.mean, 2.0 * d1.mean, rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_ufunc_with_resample_axis_array(self, raw, rt):
        x1, _, _ = raw
        d = make(rt, x1)
        arr = np.random.default_rng(1).standard_normal(d.rspl.shape)
        r = np.add(d, arr)
        np.testing.assert_allclose(r.rspl, d.rspl + arr, rtol=1e-12)
        np.testing.assert_allclose(r.mean, d.mean + np.mean(arr, axis=0), rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_getitem(self, raw, rt):
        x1, _, _ = raw
        d = make(rt, x1)
        np.testing.assert_array_equal(d[1:3].mean, d.mean[1:3])
        np.testing.assert_array_equal(d[2].mean, d.mean[2])

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_np_mean_axis(self, raw, rt):
        x1, _, _ = raw
        d = make(rt, x1)
        r = np.mean(d, axis=0)
        np.testing.assert_allclose(r.mean, np.mean(d.mean, axis=0), rtol=1e-12)
        np.testing.assert_allclose(r.rspl, np.mean(d.rspl, axis=1), rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_setitem(self, raw, rt):
        x1, x2, _ = raw
        d = make(rt, x1)
        d[1] = 5.0
        assert np.all(d.rspl[:, 1] == 5.0)
        assert d.mean[1] == 5.0
        e = make(rt, x2)
        d[2] = e[2]
        np.testing.assert_allclose(d.mean[2], e.mean[2], rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_real_imag_copy(self, raw, rt):
        x1, _, _ = raw
        d = make(rt, x1)
        np.testing.assert_array_equal(d.real.mean, d.mean)
        np.testing.assert_array_equal(d.copy().mean, d.mean)


class TestSerialization:
    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_roundtrip_keeps_stored_mean(self, raw, tmp_path, rt):
        x1, _, w = raw
        d = make(rt, x1, w)
        with h5.File(tmp_path / "d.h5", "w") as f:
            d.serialize(f, "d")
        with h5.File(tmp_path / "d.h5", "r") as f:
            r = Data.deserialize(f, "d")
        np.testing.assert_array_equal(r.mean, d.mean)


class TestDelayedBinning:
    def test_mu_is_stored_mean(self, raw):
        x1, _, w = raw
        d = make("jkn", x1, w)
        b = d.delayed_binning(4)
        np.testing.assert_allclose(b.mean, direct(x1, w), rtol=1e-12)


class TestNanStatistics:
    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_nan_free_agrees(self, raw, rt):
        x1, _, _ = raw
        d = make(rt, x1)
        np.testing.assert_allclose(d.nanmean, np.mean(d.rspl, axis=0), rtol=1e-12)
        np.testing.assert_allclose(d.nanserr, d.serr, rtol=1e-12)

    @pytest.mark.parametrize("rt", ["jkn", "bst"])
    def test_ignores_nan_resamples(self, raw, rt):
        x1, _, _ = raw
        d = make(rt, x1)
        d.rspl[0, 0] = np.nan
        assert np.isfinite(d.nanmean[0]) and np.isfinite(d.nanserr[0])
        np.testing.assert_allclose(d.nanmean[0], np.mean(d.rspl[1:, 0]), rtol=1e-12)
        if rt == "bst":
            np.testing.assert_allclose(d.nanserr[0], np.std(d.rspl[1:, 0], ddof=1), rtol=1e-12)
        else:
            np.testing.assert_allclose(d.nanserr[0], np.sqrt(len(d.rspl) - 2) * np.std(d.rspl[1:, 0]), rtol=1e-12)
