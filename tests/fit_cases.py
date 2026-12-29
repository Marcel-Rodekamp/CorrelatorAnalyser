"""Shared models, data and backend table for the fit tests."""
import functools
from dataclasses import dataclass
from typing import NamedTuple

import numpy as np

from correlatoranalyser import Data
from correlatoranalyser.fit_adam_iminuit_hybrid import fit_adam_iminuit_hybrid
from correlatoranalyser.fit_iminuit import fit_iminuit
from correlatoranalyser.fit_iminuit_variable_projection import fit_iminuit as fit_varproj
from correlatoranalyser.fit_lsqfit import fit_lsqfit
from correlatoranalyser.fit_scipy import fit_scipy
from correlatoranalyser.prior import Prior

NBST = 50


def linear(x, p):
    """y = m x + b."""
    return p["m"] * x + p["b"]


def single_exp(t, p):
    """C = A exp(-E t)."""
    return p["A"] * np.exp(-p["E"] * t)


def double_exp(t, p):
    """C = A1 exp(-E1 t) + A2 exp(-E2 t)."""
    return p["A1"] * np.exp(-p["E1"] * t) + p["A2"] * np.exp(-p["E2"] * t)


def jacobian(name, t, p):
    """dC/dp for one parameter of the models above."""
    if name == "m":
        return t
    if name == "b":
        return np.ones_like(t)
    state = name[1:]
    decay = np.exp(-p["E" + state] * t)
    return decay if name[0] == "A" else -p["A" + state] * t * decay


def with_grad(model, names):
    """Copy of the model with an analytic gradient for the given parameters."""
    def f(t, p):
        return model(t, p)
    f.grad = lambda t, p: np.array([jacobian(n, t, p) for n in names])
    return f


@dataclass(frozen=True)
class Case:
    """Model, abscissa, truth and noise of one synthetic problem."""
    model: callable
    x: tuple
    truth: tuple
    noise: float
    seed: int

    @property
    def params(self):
        """Truth as dict."""
        return dict(self.truth)


CASES = {
    "linear": Case(linear, tuple(np.linspace(0, 1, 8)), (("m", 2.5), ("b", 0.7)), 0.10, 1),
    "single": Case(single_exp, tuple(np.arange(1.0, 11)), (("A", 1.5), ("E", 0.3)), 0.02, 2),
    "double": Case(double_exp, tuple(np.arange(1.0, 13)), (("A1", 1.5), ("E1", 0.3), ("A2", 0.5), ("E2", 0.8)), 0.01, 3),
}

BACKENDS = {
    "lsqfit": (fit_lsqfit, False),
    "scipy": (fit_scipy, False),
    "iminuit": (fit_iminuit, False),
    "varproj": (fit_varproj, True),
    "hybrid": (fit_adam_iminuit_hybrid, False),
    "hybrid_varproj": (fit_adam_iminuit_hybrid, True),
}


NO_MINUIT = ("lsqfit", "scipy")


class Strategy(NamedTuple):
    """How the central value and the resamples are fitted: "correlated", "uncorrelated" or None for no fit."""
    central: str | None
    resample: str | None


STRATEGIES = {
    "cv_corr": Strategy("correlated", None),
    "cv_uncorr": Strategy("uncorrelated", None),
    "rs_corr": Strategy(None, "correlated"),
    "both_mixed": Strategy("correlated", "uncorrelated"),
    "both_uncorr": Strategy("uncorrelated", "uncorrelated"),
}


def make_priors(name):
    """Priors on the single exponential, 5 sigma off on E and as strong as the data; A is unconstrained."""
    if name is None:
        return None
    energy = {"normal": Prior(0.302, 0.0004), "log-normal": Prior(np.log(0.302), 0.0013, dist="log-normal")}[name]
    return {"A": Prior(1.5, 1e4), "E": energy}


@functools.lru_cache
def make_data(case_name):
    """Bootstrap data with covariance noise^2 (1 + 0.1 J)."""
    case = CASES[case_name]
    x = np.array(case.x)
    n = len(x)
    cov = case.noise**2 * (np.eye(n) + 0.1)
    raw = np.random.default_rng(case.seed).multivariate_normal(case.model(x, case.params), cov, size=600)
    return x, Data(resample_type="bst", data=raw, Nresample=NBST)


@functools.lru_cache(maxsize=None)
def run_fit(backend, case_name, strategy, grad=False, prior=None, Nproc=None):
    """Fit once per configuration and share the result between tests."""
    fit, varproj = BACKENDS[backend]
    case = CASES[case_name]
    x, y = make_data(case_name)
    names = [n for n in case.params if not (varproj and n[0] == "A")]
    central, resample = STRATEGIES[strategy]
    kwargs = {} if backend in NO_MINUIT else {"strategy": 1}
    if varproj:
        kwargs["linear_params"] = [n for n in case.params if n[0] == "A"]
    if backend not in NO_MINUIT and case_name != "linear":
        kwargs["limits"] = {n: (0.0, None) for n in case.params if n[0] == "E"}
    return fit(
        abscissa=x, ordinate=y, model=with_grad(case.model, names) if grad else case.model,
        p0={k: 0.85 * v for k, v in case.params.items()},
        central_value_fit=central is not None, central_value_fit_correlated=central == "correlated",
        resample_fit=resample is not None, resample_fit_correlated=resample == "correlated",
        prior=make_priors(prior), Nproc=Nproc, **kwargs,
    )
