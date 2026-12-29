"""Input rules: each rule once at its owner, plus one wiring check per backend."""
import numpy as np
import pytest

from correlatoranalyser.fit_helper import _validate_inputs

from .fit_cases import BACKENDS, linear, make_data, make_priors, single_exp

X, Y = make_data("linear")
VALID = {"abscissa": X, "ordinate": Y, "model": linear, "prior": None, "p0": {"m": 2.0, "b": 0.5}}


@pytest.mark.parametrize("change, error, message", [
    ({"ordinate": np.ones(8)}, TypeError, "must be a Data object"),
    ({"model": None}, ValueError, "model function is required"),
    ({"p0": None}, ValueError, "prior or p0"),
    ({"abscissa": X[:-1]}, ValueError, "shapes must match"),
])
def test_rules(change, error, message):
    """_validate_inputs rejects each misuse with its own message."""
    with pytest.raises(error, match=message):
        _validate_inputs(**{**VALID, **change})


@pytest.mark.parametrize("backend", BACKENDS)
def test_backend_validates(backend):
    """Each backend calls the shared validation and has its own check of the two fit flags."""
    fit, varproj = BACKENDS[backend]
    extra = {"linear_params": ["m"]} if varproj else {}
    with pytest.raises(TypeError, match="must be a Data object"):
        fit(**{**VALID, "ordinate": np.ones(8)}, **extra)
    with pytest.raises(ValueError, match="At least one of"):
        fit(**VALID, **extra, central_value_fit=False, resample_fit=False)


def test_empty_linear_params_raises():
    """The varproj backend needs a linear parameter; the hybrid falls back to a plain fit."""
    with pytest.raises(ValueError, match="at least one linear parameter"):
        BACKENDS["varproj"][0](**VALID, linear_params=[])
    BACKENDS["hybrid"][0](**VALID, linear_params=[], strategy=1)


def test_lsqfit_parallel_correlated_raises():
    """gvar correlations do not survive pickling, so lsqfit must refuse."""
    with pytest.raises(ValueError, match="not supported with parallel"):
        BACKENDS["lsqfit"][0](**VALID, resample_fit=True, resample_fit_correlated=True, Nproc=2)


@pytest.mark.parametrize("backend", ["iminuit", "hybrid"])
def test_unknown_limit_ignored(backend):
    """Limits for parameters the model does not have are skipped."""
    BACKENDS[backend][0](**VALID, limits={"nonexistent": (0.0, None)}, strategy=1)


@pytest.mark.parametrize("backend", ["varproj", "hybrid_varproj"])
def test_prior_on_linear_parameter_dropped(backend):
    """The prior on a linear parameter is not used, and the caller's dict stays as it was."""
    x, y = make_data("single")
    prior = make_priors("normal")
    fit = BACKENDS[backend][0](abscissa=x, ordinate=y, model=single_exp, linear_params=["A"], prior=prior, strategy=1)
    assert fit.priors.keys() == {"E"} and fit.params.keys() == {"A", "E"}
    assert prior.keys() == {"A", "E"}
