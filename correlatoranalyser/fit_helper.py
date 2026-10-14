import zlib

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


def _get_p0(prior, p0):
    r"""
        Return a plain float dict of starting values.
 
        Merges *prior* means and *p0* into a single dict so that **partial
        coverage** is supported.  The rules are applied in order:
 
        1. For every parameter in *prior*, use ``prior[k].mean`` as its start.
        2. For every parameter in *p0*, override the value from step 1 (or add
           it if the parameter has no prior at all).
 
        Resulting behaviour per parameter:
 
        ==============================  ==================  ========================
        Coverage                        Start value         Regularised?
        ==============================  ==================  ========================
        prior only                      ``prior[k].mean``   yes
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
    """
    result: dict = {}
    if prior is not None:
        for k, v in prior.items():
            result[k] = v.mean          # default start: prior centre
    if p0 is not None:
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