"""Cost gradients and the ADAM phase, tested below the public fit functions."""
import numpy as np
import pytest

from correlatoranalyser.fit_adam_iminuit_hybrid import _run_adam
from correlatoranalyser.fit_helper import _compute_cov_inv
from correlatoranalyser.fit_iminuit import _build_correlated_cost, _build_uncorrelated_cost
from correlatoranalyser.fit_iminuit_variable_projection import _build_varproj_correlated_cost, _build_varproj_uncorrelated_cost
from correlatoranalyser.prior import Prior

from .fit_cases import CASES, make_data, with_grad

ADAM = dict(alpha=0.05, beta1=0.9, beta2=0.999, eps=1e-8)


@pytest.mark.parametrize("dist", [None, "normal", "log-normal"])
@pytest.mark.parametrize("correlated", [False, True])
@pytest.mark.parametrize("varproj", [False, True])
@pytest.mark.parametrize("case_name", ["single", "double"])
def test_gradient_matches_finite_difference(case_name, varproj, correlated, dist):
    """grad is the derivative of cost away from the minimum, for a prior that contributes as much as the data."""
    case = CASES[case_name]
    x, y = make_data(case_name)
    names = [n for n in case.params if not (varproj and n[0] == "A")]
    theta = np.array([1.02 * case.params[n] for n in names])
    model = with_grad(case.model, names)
    centre = {None: 0, "normal": lambda v: 0.9 * v, "log-normal": lambda v: np.log(0.9 * v)}[dist]
    prior = None if dist is None else {n: Prior(centre(v), 1e-3, dist=dist) for n, v in zip(names, theta)}
    weight = _compute_cov_inv(y, None)[0] if correlated else 1 / y.serr
    if varproj:
        build = _build_varproj_correlated_cost if correlated else _build_varproj_uncorrelated_cost
        cost = build(x, y.mean, weight, model, names, [n for n in case.params if n[0] == "A"], prior, True)
    else:
        build = _build_correlated_cost if correlated else _build_uncorrelated_cost
        cost = build(x, y.mean, weight, model, names, prior, True)
    steps = 1e-6 * np.diag(theta)
    numeric = [(cost(*(theta + h)) - cost(*(theta - h))) / (2 * h.sum()) for h in steps]
    np.testing.assert_allclose(cost.grad(*theta), numeric, rtol=1e-4)


def scripted_cost(values):
    """Cost that returns the given values in call order; its gradient needs no cost calls."""
    calls = iter(values)
    def cost(*_):
        return next(calls)
    cost.grad = lambda *_: np.ones(1)
    return cost


def test_handover_compares_ends_of_window():
    """Stop when chi2 falls by less than half over 10 steps: 0.9^6 > 0.5 > 0.9^7, so 4 steps after the plateau starts at 30."""
    chi2 = [0.9 ** min(step, 30) for step in range(100)]
    _, history = _run_adam(scripted_cost(chi2), np.ones(1), **ADAM, precision=0.5, length=10, limits=None, param_names=["E"])
    assert len(history) == 1 + 34


def test_adam_returns_best_point_within_limits():
    """ADAM overshoots the minimum of (E - 1)^2 and returns the lowest point; a limit above it is never crossed."""
    def cost(e):
        return (e - 1.0) ** 2
    kwargs = dict(**ADAM, precision=1e-3, length=10, param_names=["E"])
    best, history = _run_adam(cost, np.array([2.0]), limits=None, **kwargs)
    assert cost(*best) == min(history) < history[-1]
    best, _ = _run_adam(cost, np.array([2.0]), limits={"E": (1.5, None)}, **kwargs)
    assert best[0] == 1.5
