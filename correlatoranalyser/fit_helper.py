import warnings
import zlib

import gvar as gv
import numpy as np
from .data import Data
from . import prior as _prior
from .prior import Prior

# =============================================================================
# Validation helpers (shared with all backends)
# =============================================================================

def _validate_inputs(abscissa, ordinate, model, prior, p0):
    """Raise informative errors for common misconfigurations."""

    if not isinstance(ordinate, Data):
        raise TypeError(f"ordinate must be a Data object, got {type(ordinate)}")

    if model is None:
        raise ValueError("A model function is required: model(abscissa, params) -> array")

    if prior is None and p0 is None:
        raise ValueError("Provide at least one of: prior or p0")

    if isinstance(abscissa, Data):
        if abscissa.Nresample != ordinate.Nresample:
            raise ValueError(
                f"abscissa.Nresample ({abscissa.Nresample}) != "
                f"ordinate.Nresample ({ordinate.Nresample})"
            )

    abscissa_shape0 = abscissa.shape[0] if isinstance(abscissa, Data) else np.asarray(abscissa).shape[0]
    if ordinate.shape[0] != abscissa_shape0:
        raise ValueError(
            f"ordinate.shape[0] ({ordinate.shape[0]}) != "
            f"abscissa.shape[0] ({abscissa_shape0}): shapes must match along the data axis"
        )


def _prior_centre(p):
    """
    Return the centre of a prior in parameter space, the default start value of a fit.

    Parameters
    ----------
    p : Prior

    Returns
    -------
    float
        mean, exp(mean) or log(mean) for normal, log-normal and exp-normal. An exp-normal prior with
        mean <= 0 has no centre in parameter space; its mean is returned.
    """
    if p.dist == "log-normal":
        return float(np.exp(p.mean))
    if p.dist == "exp-normal" and p.mean > 0:
        return float(np.log(p.mean))
    return p.mean


def _get_p0(prior, p0):
    r"""
        Return a plain float dict of starting values.
 
        Merges *prior* centres and *p0* into a single dict so that **partial
        coverage** is supported.  The rules are applied in order:
 
        1. For every parameter in *prior*, start at its centre in parameter space
           (``_prior_centre``).
        2. For every parameter in *p0*, override the value from step 1 (or add
           it if the parameter has no prior at all).
 
        Resulting behaviour per parameter:
 
        ==============================  ==================  ========================
        Coverage                        Start value         Regularised?
        ==============================  ==================  ========================
        prior only                      prior centre        yes
        p0 only                         ``p0[k]``           no
        both (same key)                 ``p0[k]``           yes (prior still active)
        ==============================  ==================  ========================
 
        This means a user can supply a custom starting point that differs from
        the prior centre simply by including the key in *p0*.
 
        Parameters
        ----------
        prior : dict[str, Prior] | None
        p0    : dict | None
 
        Returns
        -------
        dict[str, float]
            Complete start-value dict covering all parameters from either source.

        Raises
        ------
        ValueError
            If *p0* is not positive for a parameter with a log-normal prior.
    """
    result: dict = {}
    if prior is not None:
        for k, v in prior.items():
            result[k] = _prior_centre(v)
    if p0 is not None:
        for k, v in p0.items():
            if prior is not None and k in prior and prior[k].dist == "log-normal" and not v > 0:
                raise ValueError(f"p0['{k}'] = {v} must be positive for a log-normal prior.")
        result.update(p0)               # p0 always wins
    return result
 


def _get_prior_seed(seed=None):
    """Return *seed*, or the global ``prior.PRIOR_SEED`` if it is None."""
    seed = _prior.PRIOR_SEED if seed is None else seed
    if not isinstance(seed, (int, np.integer)) or seed < 0:
        raise ValueError(f"prior_seed must be a non-negative integer, got {seed!r}")
    return int(seed)


def _resample_priors(prior, Nres, resample_type, seed=None):
    r"""
        Return one prior dict per resample with randomised prior centres.

        A prior is information on the same footing as the data, so its uncertainty has to
        propagate into the resample spread just like the data's.  Fitting every resample
        with the *same* prior centre pins prior-dominated parameters to that centre and the
        resample error collapses (to zero in the limit where the data carry no information).
        Instead, the centre of each prior is shifted on resample ``n`` by

            mean_n = mean + sdev * xi_n

        in the space in which the prior is Gaussian (theta, log(theta), or exp(theta) for
        'normal', 'log-normal', 'exp-normal' -- i.e. exactly the space mean/sdev live in).
        The xi_n are standard-normal draws, centred and rescaled such that the resample error
        estimator of ``Data`` returns exactly 1 for them:

            bst: std(xi, ddof=1)               = 1
            jkn: sqrt(Nres - 1) * std(xi)      = 1

        so the prior enters the resample error with exactly its width sdev (in the linear
        regime), free of Monte-Carlo noise.  The central-value fit keeps the unshifted prior.

        Each parameter draws from its own stream seeded by (seed, parameter name).  Fits that
        share a parameter name, a seed and the resample configuration therefore see identical
        shifts for it, which keeps resampled model averages consistent.

        Parameters
        ----------
        prior         : dict[str, Prior] | None
        Nres          : int
        resample_type : str             'bst' or 'jkn'
        seed          : int | None      non-negative; None → global ``prior.PRIOR_SEED``

        Returns
        -------
        list[dict[str, Prior] | None]
            Entry ``n`` is the prior dict for resample ``n``; all ``None`` if *prior* is None.
    """
    if prior is None:
        return [None] * Nres

    if resample_type not in ("bst", "jkn"):
        raise ValueError(f"resample_type must be 'bst' or 'jkn', got '{resample_type}'")
    if Nres < 2:
        raise ValueError(f"Resampling the priors requires Nres >= 2, got {Nres}")
    seed = _get_prior_seed(seed)

    centres = {}
    for key, p in prior.items():
        rng = np.random.default_rng([seed, zlib.crc32(key.encode("utf-8"))])
        xi  = rng.standard_normal(Nres)
        xi -= xi.mean()
        if resample_type == "jkn":
            xi /= np.sqrt(Nres - 1) * np.std(xi)
        else:
            xi /= np.std(xi, ddof=1)
        centres[key] = p.mean + p.sdev * xi

    return [
        {key: Prior(centres[key][n], p.sdev, p.dist) for key, p in prior.items()}
        for n in range(Nres)
    ]


def _get_abscissa(abscissa, nres=None):
    """Return abscissa as a plain array for one resample (or the central value)."""
    if isinstance(abscissa, Data):
        return abscissa.rspl[nres] if nres is not None else abscissa.mean
    return abscissa


def _compute_cov_inv(ordinate, svdcut=None):
    """Invert the ordinate covariance, optionally applying an SVD cut."""
    if svdcut is None:
        return np.linalg.inv(ordinate.cov), None

    from scipy.linalg import eigh
    eigvals, eigvecs = eigh(ordinate.cov)
    threshold = svdcut * eigvals[-1]
    keep      = eigvals > threshold
    n_cut     = int((~keep).sum())
    print(f"svdcut={svdcut}: removing {n_cut} of {len(eigvals)} modes")

    inv_sqrt = np.where(keep, 1.0 / np.sqrt(np.where(keep, eigvals, 1.0)), 0.0)
    LT       = (eigvecs * inv_sqrt).T
    cov_inv  = (eigvecs * np.where(keep, 1.0 / np.where(keep, eigvals, 1.0), 0.0)) @ eigvecs.T
    return cov_inv, LT


def _jacobian_fd(model, abscissa, params: dict, rel_step: float = 1e-5) -> np.ndarray:
    """
    Central finite-difference Jacobian of model(abscissa, params).

    Returns
    -------
    J : np.ndarray, shape (Nparams, Nx)
        J[i, j] = dmodel_j / dtheta_i
    """
    keys   = list(params.keys())
    f0     = np.asarray(model(abscissa, params), dtype=float)
    J      = np.empty((len(keys), f0.size), dtype=float)
    for i, key in enumerate(keys):
        h               = rel_step * max(abs(params[key]), 1.0)
        p_fwd           = dict(params); p_fwd[key] += h
        p_bwd           = dict(params); p_bwd[key] -= h
        J[i]            = (np.asarray(model(abscissa, p_fwd), dtype=float)
                         - np.asarray(model(abscissa, p_bwd), dtype=float)) / (2.0 * h)
    return J

# =============================================================================
# Gamma-method mode: linear response of the fit parameters
# =============================================================================

def _model_jacobian_hessian(model, abscissa, params: dict, rel_step: float = 1e-4) -> tuple[np.ndarray, np.ndarray]:
    r"""
    Jacobian and Hessian of model(abscissa, params) with respect to the parameters.

    Uses model.grad and model.hessian if present, otherwise central finite differences.

    Parameters
    ----------
    model : Callable
        Model function model(abscissa, params).
    abscissa : Any
        Abscissa of the fit.
    params : dict
        Parameter values; the order of the keys defines the parameter axis.
    rel_step : float
        Relative step of the finite difference of the Jacobian.

    Returns
    -------
    tuple[np.ndarray, np.ndarray]
        J of shape (Np, Ny) and Hm of shape (Np, Np, Ny).
    """
    keys = list(params)

    def jacobian(p: dict) -> np.ndarray:
        """Jacobian (Np, Ny) at p."""
        if hasattr(model, "grad"):
            return np.asarray(model.grad(abscissa, p), dtype=float).reshape(len(keys), -1)
        return _jacobian_fd(model, abscissa, p).reshape(len(keys), -1)

    J = jacobian(params)
    if hasattr(model, "grad") and hasattr(model, "hessian"):
        return J, np.asarray(model.hessian(abscissa, params), dtype=float).reshape(len(keys), len(keys), -1)
    Hm = np.empty((len(keys), len(keys), J.shape[1]))
    for i, key in enumerate(keys):
        h = rel_step * max(abs(params[key]), 1.0)
        p_fwd = dict(params)
        p_fwd[key] += h
        p_bwd = dict(params)
        p_bwd[key] -= h
        Hm[i] = (jacobian(p_fwd) - jacobian(p_bwd)) / (2.0 * h)
    return J, 0.5 * (Hm + Hm.transpose(1, 0, 2))


def _prior_mixed_derivative(p: Prior, theta: float) -> float:
    r"""
    Mixed derivative :math:`\partial^2 \chi^2_\mathrm{prior} / \partial\theta\,\partial\mu` of one prior term.

    Parameters
    ----------
    p : Prior
        Prior with chi2 contribution ((h(theta) - mean) / sdev)^2, h = id, log or exp.
    theta : float
        Parameter value.

    Returns
    -------
    float
        -2 h'(theta) / sdev^2.
    """
    if p.dist == "normal":
        h_prime = 1.0
    elif p.dist == "log-normal":
        h_prime = 1.0 / theta
    else:
        h_prime = float(np.exp(theta))
    return -2.0 * h_prime / p.sdev**2


def _attach_gamma_response(
    fit_result,
    ordinate: Data,
    W: np.ndarray,
    prior: dict | None = None,
    model=None,
    abscissa=None,
    jacobian: np.ndarray | None = None,
    names: list[str] | None = None,
) -> None:
    r"""
    Replace the central-fit parameters by Gamma-mode Data that depend linearly on the ordinate (use_gamma only).

    At the minimum of :math:`\chi^2 = r^T W r + \chi^2_\mathrm{prior}`, r = y - f(p), the implicit function theorem
    gives :math:`\partial p / \partial \bar y = H^{-1}\, 2 J W` and
    :math:`\partial p / \partial \mu_k = -H^{-1} \partial^2\chi^2_\mathrm{prior} / \partial p\, \partial \mu_k`, with
    the Hessian :math:`H = 2 J W J^T - 2 \sum_n \partial^2 f_n (W r)_n + \partial^2 \chi^2_\mathrm{prior}`. W is held
    fixed. The parameters become :math:`\hat p + (\partial p/\partial \bar y)(y - \bar y) + \sum_k (\partial p /
    \partial \mu_k)(\mu_k - \bar\mu_k)` with y the Gamma-mode gvars of the ordinate and :math:`\mu_k` gvars of the
    prior centres; their errors and autocorrelation times then follow from the Gamma method. No-op unless
    ordinate.use_gamma.

    Parameters
    ----------
    fit_result : FitResult
        Result of the central-value fit, params are replaced in place.
    ordinate : Data
        Fitted data.
    W : np.ndarray
        Weight matrix of the chi2, shape (Ny, Ny).
    prior : dict | None
        Priors of the fit.
    model : Callable | None
        Model function; required unless jacobian is given.
    abscissa : Any
        Abscissa of the central fit.
    jacobian : np.ndarray | None
        Jacobian (Np, Ny) of a linear model; replaces model, the model Hessian is zero.
    names : list[str] | None
        Parameter order of jacobian; default the keys of fit_result.params.
    """
    if not getattr(ordinate, "use_gamma", False):
        return
    names = list(fit_result.params) if names is None else list(names)
    p_hat = {k: float(fit_result.params[k].mean) for k in names}
    y_bar = np.asarray(ordinate.mean, dtype=float).ravel()
    W = np.asarray(W, dtype=float)

    if jacobian is None:
        J, Hm = _model_jacobian_hessian(model, abscissa, p_hat)
        r = y_bar - np.asarray(model(abscissa, p_hat), dtype=float).ravel()
        H = 2.0 * J @ W @ J.T - 2.0 * np.einsum("ijn,n->ij", Hm, W @ r)
    else:
        J = np.asarray(jacobian, dtype=float).reshape(len(names), -1)
        H = 2.0 * J @ W @ J.T

    prior_keys = [k for k in (prior or {}) if k in p_hat]
    for k in prior_keys:
        i = names.index(k)
        H[i, i] += prior[k].hess(p_hat[k])
    H_inv = np.linalg.inv(H)

    delta_y = np.asarray(ordinate._gvar, dtype=object).ravel() - y_bar
    params_gvar = np.array([p_hat[k] for k in names], dtype=object) + np.dot(H_inv @ (2.0 * J @ W), delta_y)
    for k in prior_keys:
        i = names.index(k)
        mu = gv.gvar(prior[k].mean, prior[k].sdev)
        params_gvar = params_gvar - H_inv[:, i] * _prior_mixed_derivative(prior[k], p_hat[k]) * (mu - prior[k].mean)

    for i, k in enumerate(names):
        param = Data.import_gvar(params_gvar[i], mean=p_hat[k], Ndata=ordinate.Ndata, locked_mean=True)
        fit_result.params[k] = Data._inherit_gamma(param, ordinate)


# =============================================================================
# Import of resample fits
# =============================================================================

def _minuit_failure(minuit) -> str | None:
    """
    Reason why a Minuit fit did not converge.

    Parameters
    ----------
    minuit : iminuit.Minuit
        Instance after ``migrad()``.

    Returns
    -------
    str | None
        None if Minuit reports a valid minimum with finite chi2.
    """
    fmin = minuit.fmin
    if fmin.is_valid and np.isfinite(fmin.fval):
        return None
    if fmin.has_reached_call_limit:
        return "call limit reached"
    return f"invalid minimum (EDM = {fmin.edm:.2g}, goal {fmin.edm_goal:.2g}, chi2 = {fmin.fval:.4g})"


def _lsqfit_failure(nlf) -> str | None:
    """
    Reason why an lsqfit fit did not converge.

    Parameters
    ----------
    nlf : lsqfit.nonlinear_fit
        Completed fit.

    Returns
    -------
    str | None
        None if a stopping criterion was met with finite chi2.
    """
    if nlf.error is not None:
        return str(nlf.error)
    if nlf.stopping_criterion == 0:
        return "no convergence within maxiter"
    return None if np.isfinite(nlf.chi2) else "chi2 is not finite"


def _scipy_failure(result) -> str | None:
    """
    Reason why a least_squares fit did not converge.

    Parameters
    ----------
    result : scipy.optimize.OptimizeResult
        Output of ``least_squares``.

    Returns
    -------
    str | None
        None if a stopping criterion was met with finite chi2.
    """
    if not result.success:
        return result.message
    return None if np.isfinite(result.cost) else "chi2 is not finite"


def _import_resample_fits(fit_result, outcomes, failure, import_fit, param_names) -> None:
    """
    Import all resample fits; failed ones are stored as nan and summarised in one RuntimeWarning.

    A fit fails if the minimiser raised or did not converge. Errors while importing a converged fit propagate.

    Parameters
    ----------
    fit_result : FitResult
        Result to fill.
    outcomes : iterable of (int, Any, Exception | None)
        Resample index, raw backend object and error of every fit.
    failure : callable
        ``failure(raw) -> str | None``, the reason why a fit did not converge.
    import_fit : callable
        ``import_fit(nres, raw)`` stores one converged fit.
    param_names : list[str]
        Names of all fit parameters.
    """
    failed = {}
    for nres, raw, error in outcomes:
        reason = error if error is not None else failure(raw)
        if reason is None:
            import_fit(nres, raw)
        else:
            text = f"{type(reason).__name__}: {reason}" if isinstance(reason, Exception) else reason
            failed[nres] = (raw, text)

    for nres, (raw, _) in failed.items():
        fit_result.import_failed(nres, param_names, raw)

    if failed:
        first = min(failed)
        warnings.warn(
            f"{len(failed)} of {fit_result.Nresample} resample fits failed and are stored as nan, see "
            f"FitResult.failed_resamples(). First failure at nres={first}: {failed[first][1]}",
            RuntimeWarning, stacklevel=3,
        )
