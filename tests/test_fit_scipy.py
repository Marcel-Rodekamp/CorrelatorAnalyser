"""Rules and algorithms specific to the scipy backend; the shared contract is tested in test_fit_backends."""
import numpy as np
import pytest

from correlatoranalyser import fit
from correlatoranalyser.prior import Prior

from .fit_cases import CASES, make_data, with_grad
from .fit_reference import assert_same_minimum, central_minimum, expected_minimum, resample_minimum

ENERGY = {
    "normal": Prior(0.3, 0.1),
    "log-normal": Prior(-1.2, 0.1, "log-normal"),
    "exp-normal": Prior(1.4, 0.1, "exp-normal"),
}


def run(case_name="single", grad=False, **kwargs):
    """Fit through the public entry point, by default of the central value only."""
    case = CASES[case_name]
    x, y = make_data(case_name)
    model = with_grad(case.model, list(case.params)) if grad else case.model
    p0 = {k: 0.85 * v for k, v in case.params.items()}
    return fit(backend="scipy", **{**dict(abscissa=x, ordinate=y, model=model, p0=p0), **kwargs})


@pytest.mark.parametrize("grad", [False, True])
@pytest.mark.parametrize("algorithm", ["trf", "dogbox"])
def test_other_algorithms(algorithm, grad):
    """The bounded algorithms reach the reference minimum of the correlated fits."""
    result = run("double", grad, algorithm=algorithm, resample_fit=True, central_value_fit_correlated=True,
                 resample_fit_correlated=True, limits={"E1": (0, None)})
    assert_same_minimum(central_minimum(result), expected_minimum("double", "central", "correlated"))
    assert_same_minimum(resample_minimum(result), expected_minimum("double", "resample", "correlated"))


def test_default_is_levenberg_marquardt():
    """The default gives bit for bit the result of algorithm='lm', which differs from 'trf'."""
    default, lm, trf = run(), run(algorithm="lm"), run(algorithm="trf")
    assert default.params["E"].mean == lm.params["E"].mean != trf.params["E"].mean


@pytest.mark.parametrize("algorithm", ["trf", "dogbox"])
def test_binding_limit(algorithm):
    """A lower limit above the unconstrained minimum holds the central value and every resample on the bound."""
    result = run(p0={"A": 1.5, "E": 0.33}, limits={"E": (0.31, None)}, algorithm=algorithm, resample_fit=True)
    energies = np.append(result.params["E"].rspl, result.params["E"].mean)
    np.testing.assert_allclose(energies, 0.31, atol=1e-4)
    assert np.all(energies >= 0.31)


@pytest.mark.parametrize("change, message", [
    ({"algorithm": "migrad"}, "algorithm must be one of"),
    ({"limits": {"E": (0, None)}}, "does not support limits"),
    ({"limits": {"E": (0.5, None)}, "algorithm": "trf"}, "outside its limits"),
    ({"p0": {f"p{i}": 1.0 for i in range(11)}}, "at least as many data points"),
])
def test_unusable_settings_raise(change, message):
    """Settings scipy would reject raise also in a resample-only fit instead of giving nan."""
    with pytest.raises(ValueError, match=message):
        run(**change, central_value_fit=False, resample_fit=True)


def test_limits_without_effect_accepted():
    """Limits of unknown parameters and (None, None) do not conflict with 'lm'."""
    assert run(limits={"nonexistent": (0, None), "E": (None, None)}).chi2 == run().chi2


def test_unconverged_central_value_warns():
    """A central value fit stopped by maxiter is reported."""
    with pytest.warns(RuntimeWarning, match="central value fit did not converge"):
        run(maxiter=2)


def test_svdcut():
    """With an svdcut chi2 is r^T W r with the cut W."""
    from correlatoranalyser.fit_helper import _compute_cov_inv
    x, y = make_data("single")
    eigvals = np.linalg.eigvalsh(y.cov)
    svdcut = 0.5 * (eigvals[1] + eigvals[2]) / eigvals[-1]
    result = run(central_value_fit_correlated=True, svdcut=svdcut)
    r = y.mean - CASES["single"].model(x, {k: v.mean for k, v in result.params.items()})
    assert result.chi2 == pytest.approx(r @ _compute_cov_inv(y, svdcut)[0] @ r, rel=1e-10)


@pytest.mark.parametrize("dist", ENERGY)
@pytest.mark.parametrize("theta", [0.4, -0.5, 800.0])
def test_prior_residual(dist, theta):
    """residual^2 is the prior chi2 and 2 residual residual' its gradient, also outside the support."""
    prior = ENERGY[dist]
    assert prior.residual(theta) ** 2 == pytest.approx(prior(theta), rel=1e-12)
    assert 2 * prior.residual(theta) * prior.residual_grad(theta) == pytest.approx(prior.grad(theta), rel=1e-12)
