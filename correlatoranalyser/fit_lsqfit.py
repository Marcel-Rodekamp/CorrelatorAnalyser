from collections.abc import Callable

import numpy as np
import gvar as gv
import lsqfit
import multiprocess as mp
from dill import dumps, loads
import warnings

from .data import Data
from .prior import Prior
from .fitResult import FitResult
from .fit_helper import _attach_gamma_response, _import_resample_fits, _lsqfit_failure
from .fit_helper import _validate_inputs, _get_p0, _get_abscissa, _compute_cov_inv, _resample_priors, _get_prior_seed

# =============================================================================
# lsqfit argument builder
# =============================================================================

def _check_lsqfit_prior_coverage(prior, p0):
    """
    Raise ValueError when prior and p0 together cover different parameters.
 
    Parameters
    ----------
    prior : dict[str, Prior] | None
    p0    : dict
        The *merged* start-value dict returned by ``_get_p0(prior, user_p0)``.
        It already contains every parameter (prior-covered ones have the prior
        centre merged in); what we check is whether any key in p0 has no Prior entry.
    """
    if prior is None:
        return   # pure p0 path — always fine
 
    uncovered = [k for k in p0 if k not in prior]
    if uncovered:
        raise ValueError(
            "The lsqfit backend requires that every model parameter is covered "
            "by the prior dict when a prior is supplied.  The following "
            f"parameter(s) appear in p0 but have no prior entry: {uncovered}.\n"
            "Options:\n"
            "  • Add a Prior for each of those parameters, or\n"
            "  • Remove the prior dict and use p0 only (no regularisation), or\n"
            "  • Switch to backend='iminuit', which supports mixed "
            "prior + p0 usage."
        )


def _check_lsqfit_prior_dists(prior):
    """
    Raise ValueError if a prior distribution is not supported by the lsqfit backend.

    Parameters
    ----------
    prior : dict[str, Prior] | None
    """
    unsupported = [k for k, p in (prior or {}).items() if p.dist not in ("normal", "log-normal")]
    if unsupported:
        raise ValueError(
            "The lsqfit backend supports only normal and log-normal priors. Parameter(s) with an "
            f"exp-normal prior: {unsupported}. Use backend='iminuit' instead."
        )


def _build_lsqfit_args(abscissa, ordinate_gvar, model, prior, p0, correlated, svdcut, maxiter):
    """
    Return a kwargs dict ready to pass to lsqfit.nonlinear_fit.

    ``p0`` is given in parameter space; entries with a log-normal prior are passed as ``log(key)``,
    the variable lsqfit fits.
    """
    args = {"fcn": model, "maxit": maxiter}

    if svdcut is not None:
        args["svdcut"] = svdcut

    _check_lsqfit_prior_coverage(prior, p0)

    if prior is not None:
        args["prior"] = {
            (f"log({k})" if p.dist == "log-normal" else k): gv.gvar(p.mean, p.sdev)
            for k, p in prior.items()
        }
    if p0 is not None:
        log_keys = {k for k, p in (prior or {}).items() if p.dist == "log-normal"}
        args["p0"] = {(f"log({k})" if k in log_keys else k): (np.log(v) if k in log_keys else v) for k, v in p0.items()}

    data_key = "data" if correlated else "udata"
    args[data_key] = (abscissa, ordinate_gvar)

    return args


# =============================================================================
# Single-fit executor
# =============================================================================

def _execute_fit(fit_args, nres=None, pickle=False):
    """
    Run one or many lsqfit.nonlinear_fit calls.

    Parameters
    ----------
    fit_args : dict | array of dict
        Single args dict (central value) or array indexed by resample.
    nres : None | list[int]
        None  → single central-value fit.
        list  → resample fits for those indices.
    pickle : bool
        Serialise the nlf objects with dill (needed for multiprocessing).

    Returns
    -------
    dict with keys 'nres', 'nlf', 'error'.
    """
    def _fit_one(args):
        return lsqfit.nonlinear_fit(**args)

    if nres is None:
        out = {"nres": None, "nlf": None, "error": None}
        try:
            nlf = _fit_one(fit_args)
            out["nlf"] = dumps(nlf) if pickle else nlf
        except Exception as e:
            out["error"] = e
        return out

    n   = len(nres)
    out = {"nres": nres, "nlf": [None] * n, "error": [None] * n}
    for res_id in range(n):
        try:
            nlf = _fit_one(fit_args[res_id])
            out["nlf"][res_id] = dumps(nlf) if pickle else nlf
        except Exception as e:
            out["error"][res_id] = e
    return out


def _execute_fit_parallel(fit_args, nres, pickle=True):
    """Wrapper with pickle=True for use in mp.Pool.starmap."""
    return _execute_fit(fit_args, nres=nres, pickle=pickle)


# =============================================================================
# Public interface
# =============================================================================

def fit_lsqfit(
    *,
    abscissa: Data | np.ndarray,
    ordinate: Data,
    # Fit strategy
    central_value_fit: bool = True,
    central_value_fit_correlated: bool = False,
    resample_fit: bool = False,
    resample_fit_correlated: bool = False,
    # Model and parameters
    model: Callable | None = None,
    prior: dict[str, Prior] | None = None,
    resample_prior: bool = False,
    prior_seed: int | None = None,
    p0: dict | None = None,
    svdcut: float | None = None,
    logGBF_mode: str | None = None,
    maxiter: int = 10_000,
    # Parallelisation
    Nproc: int | None = None,
) -> FitResult:
    r"""
    Fit using lsqfit (Peter Lepage) as the backend.

    Parameters
    ----------
    abscissa : Data | np.ndarray
        Independent variable(s). If Data, resamples are used for resample fits.
    ordinate : Data
        Dependent variable with resample information.
    central_value_fit : bool
        Fit to the central value (mean) of the ordinate. (default: True)
    central_value_fit_correlated : bool
        Use the full covariance matrix for the central value fit. (default: False)
    resample_fit : bool
        Fit every resample. (default: False)
    resample_fit_correlated : bool
        Use the full covariance matrix for resample fits. (default: False)
    model : callable
        Model function with signature ``model(abscissa, params_dict) -> np.ndarray``.
        Must be compatible with gvar arithmetic.
    prior : dict[str, Prior] | None
        Gaussian or log-normal priors keyed by parameter name; exp-normal raises a ValueError.
    resample_prior : bool
        Randomise the prior centres on every resample so that the prior uncertainty
        propagates into the resample errors (see ``fit_helper._resample_priors``).
        The central-value fit always uses the unshifted prior. (default: False)
    prior_seed : int | None
        Seed of the prior-centre randomisation; None → global ``prior.PRIOR_SEED``.
        (default: None)
    p0 : dict | None
        Initial parameter values in parameter space (theta, also for log-normal priors, where they
        must be positive). Take precedence over the prior centres.
    svdcut : float | None
        SVD cut passed directly to lsqfit.
    logGBF_mode : str | None
        Data covariance in ``FitResult.logGBF``: None (omit ln det Sigma_y), 'diag' or 'full'. (default: None)
    maxiter : int
        Maximum iterations. (default: 10 000)
    Nproc : int | None
        Parallel processes for resample fits. Serial if None.

    Returns
    -------
    FitResult
    """
    if not (central_value_fit or resample_fit):
        raise ValueError("At least one of central_value_fit or resample_fit must be True.")

    _validate_inputs(abscissa, ordinate, model, prior, p0)
    _check_lsqfit_prior_dists(prior)

    if Nproc is not None and (central_value_fit_correlated or resample_fit_correlated):
        raise ValueError(
            "Correlated fits are not supported with parallel execution (Nproc is not None) "
            "in the lsqfit backend: gvar objects in the fit arguments cannot be safely "
            "pickled across process boundaries. Either set Nproc=None or use uncorrelated fits."
        )

    Nres       = ordinate.Nresample
    start_vals = _get_p0(prior, p0)

    # ------------------------------------------------------------------
    # Initialise FitResult
    # ------------------------------------------------------------------
    fit_result = FitResult(
        abscissa      = abscissa,
        Nresample     = Nres if resample_fit else None,
        resample_type = ordinate.resample_type if resample_fit else None,
        logGBF_mode   = logGBF_mode,
    )

    # ------------------------------------------------------------------
    # Central value fit
    # ------------------------------------------------------------------
    if central_value_fit:
        x_cv          = _get_abscissa(abscissa)
        ordinate_gvar = ordinate.gvar(correlated=central_value_fit_correlated)
        if central_value_fit_correlated:
            W, _ = _compute_cov_inv(ordinate, svdcut=svdcut)
        else:
            W = np.diag(1/ordinate.serr**2)

        fit_args = _build_lsqfit_args(
            x_cv, ordinate_gvar, model, prior, start_vals,
            central_value_fit_correlated, svdcut, maxiter
        )

        res = _execute_fit(fit_args)
        if res["error"] is not None:
            raise res["error"]

        fit_result.import_from_lsqfit(nlf=res["nlf"], cov=ordinate.cov, W = W)
        _attach_gamma_response(fit_result, ordinate, W, prior, model=model, abscissa=x_cv)

    if not resample_fit:
        return fit_result

    # ------------------------------------------------------------------
    # Build per-resample fit arguments
    # ------------------------------------------------------------------
    if resample_prior and prior is not None:
        prior_seed = _get_prior_seed(prior_seed)
        prior_rs   = _resample_priors(prior, Nres, ordinate.resample_type, prior_seed)
        fit_result.prior_seed = prior_seed
    else:
        prior_rs = [prior] * Nres

    args = np.empty(Nres, dtype=object)

    if central_value_fit:
        start_vals = {k: v.mean for k,v in fit_result.params.items()}

    if resample_fit_correlated:
        W, _ = _compute_cov_inv(ordinate, svdcut=svdcut)
    else:
        W = np.diag(1/ordinate.serr**2)

    for nres in range(Nres):
        x_rs = _get_abscissa(abscissa, nres)

        ordinate_gvar = gv.gvar(
            ordinate.rspl[nres],
            ordinate.cov if resample_fit_correlated else ordinate.serr,
        )
        args[nres] = _build_lsqfit_args(
            x_rs, ordinate_gvar, model, prior_rs[nres], start_vals,
            resample_fit_correlated, svdcut, maxiter
        )

    # ------------------------------------------------------------------
    # Execute resample fits (serial or parallel)
    # ------------------------------------------------------------------
    if Nproc is None:
        out = _execute_fit(args, nres=list(range(Nres)))
        outcomes = zip(out["nres"], out["nlf"], out["error"])
    else:
        blockSize = Nres // Nproc
        Nrest     = Nres % Nproc

        slices = [np.s_[b * blockSize : (b + 1) * blockSize] for b in range(Nproc)]
        if Nrest:
            slices.append(np.s_[Nproc * blockSize :])

        inputs = [
            (args[sl], np.arange(Nres)[sl].tolist(), True)
            for sl in slices
        ]

        with warnings.catch_warnings():
            # we explicitly ignore correlations otherwise 
            # an error would have been thrown earlier. 
            # Thus we can ignore the warnings here
            warnings.filterwarnings(
                "ignore",
                message="Pickling GVars.*loses correlations",
                category=UserWarning,
            )
            with mp.Pool(processes=Nproc) as pool:
                results = pool.starmap(_execute_fit_parallel, inputs)

        outcomes = [
            (nres, loads(nlf) if nlf is not None else None, error)
            for result in results
            for nres, nlf, error in zip(result["nres"], result["nlf"], result["error"])
        ]

    cov = ordinate.cov

    def import_fit(nres, nlf):
        """Store one converged resample fit."""
        fit_result.import_from_lsqfit(nlf=nlf, cov=cov, W=W, nres=nres)

    _import_resample_fits(fit_result, outcomes, _lsqfit_failure, import_fit, list(start_vals))

    return fit_result
