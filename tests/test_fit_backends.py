"""Contract every minimising backend must fulfil, tested once per backend."""
import numpy as np
import pytest

from .fit_cases import BACKENDS, CASES, NBST, STRATEGIES, make_data, run_fit
from .fit_reference import (
    assert_same_errors, assert_same_minimum, central_minimum, expected_minimum, resample_minimum,
)

COMBOS = [(b, c, g) for b, (_, varproj) in BACKENDS.items() for c in CASES for g in (False, True)
          if not (varproj and c == "linear") and not (b == "lsqfit" and g)]


def test_reference_matches_closed_form():
    """For the linear model the reference is the closed-form weighted least-squares solution."""
    x, data = make_data("linear")
    weight = np.linalg.inv(data.cov)
    design = np.stack([x, np.ones_like(x)], axis=1)
    cov = np.linalg.inv(design.T @ weight @ design)
    m, b = cov @ design.T @ weight @ data.mean
    expected = expected_minimum("linear", "central", "correlated")
    np.testing.assert_allclose([expected.params["m"], expected.params["b"]], [m, b], rtol=1e-6)
    np.testing.assert_allclose([expected.errors["m"], expected.errors["b"]], np.sqrt(np.diag(cov)), rtol=1e-6)


@pytest.mark.parametrize("strategy", ["cv_corr", "cv_uncorr", "rs_corr", "both_mixed"])
@pytest.mark.parametrize("backend, case_name, grad", COMBOS)
def test_minimum(backend, case_name, grad, strategy):
    """Every backend finds the reference minimum for the central value and for each resample."""
    fit = run_fit(backend, case_name, strategy, grad)
    case = CASES[case_name]
    central, resample = STRATEGIES[strategy]

    assert fit.dof == len(case.x) - len(case.params)
    if central:
        expected = expected_minimum(case_name, "central", central)
        assert_same_minimum(central_minimum(fit), expected)
        assert_same_errors(central_minimum(fit), expected)
    if resample:
        expected = expected_minimum(case_name, "resample", resample)
        assert_same_minimum(resample_minimum(fit), expected)
        assert_same_errors(resample_minimum(fit), expected)


@pytest.mark.parametrize("prior", ["normal", "log-normal"])
@pytest.mark.parametrize("backend, grad", [(b, g) for b, c, g in COMBOS if c == "single"])
def test_informative_prior(backend, grad, prior):
    """A prior as strong as the data shifts the fit by more than 1 sigma, to the reference minimum."""
    fit = run_fit(backend, "single", "both_mixed", grad, prior=prior)
    free = central_minimum(run_fit(backend, "single", "both_mixed", grad))
    central, resample = STRATEGIES["both_mixed"]

    assert abs(fit.params["E"].mean - free.params["E"]) > free.errors["E"]
    assert_same_minimum(central_minimum(fit), expected_minimum("single", "central", central, prior))
    assert_same_minimum(resample_minimum(fit), expected_minimum("single", "resample", resample, prior))


@pytest.mark.parametrize("backend", BACKENDS)
def test_parallel_equals_serial(backend):
    """Nproc changes no bit; 100 resamples on 3 workers include a remainder block."""
    assert NBST % 3
    serial, parallel = (run_fit(backend, "single", "both_uncorr", backend != "lsqfit", Nproc=n) for n in (None, 3))
    for k in serial.params:
        np.testing.assert_array_equal(serial.params[k].rspl, parallel.params[k].rspl)
    np.testing.assert_array_equal(serial.chi2.rspl, parallel.chi2.rspl)


@pytest.mark.parametrize("backend", ["iminuit", "varproj", "hybrid", "hybrid_varproj"])
def test_binding_limit(backend):
    """A lower limit above the unconstrained minimum holds the central value and every resample on the bound."""
    fit, varproj = BACKENDS[backend]
    x, y = make_data("single")
    result = fit(abscissa=x, ordinate=y, model=CASES["single"].model, p0={"A": 1.5, "E": 0.33}, limits={"E": (0.31, None)},
                 central_value_fit=True, resample_fit=True, strategy=1, **({"linear_params": ["A"]} if varproj else {}))
    np.testing.assert_allclose(np.append(result.params["E"].rspl, result.params["E"].mean), 0.31, atol=1e-4)
    assert np.all(result.params["E"].rspl >= 0.31)
