from __future__ import annotations

import numpy as np
import h5py as h5
from typing import Self

# Valid distribution names and their canonical form
_VALID_DISTS = {
    "normal"    : "normal",
    "log-normal": "log-normal",
    "log"       : "log-normal",
    "exp-normal": "exp-normal",
    "exp"       : "exp-normal",
}

# np.exp overflows past ~709; the 'exp-normal' branches bail out before that rather than
# returning inf, which would break the finite-difference gradients iminuit falls back on.
_EXP_ARG_MAX: float = 700.0

# Default seed of the prior-centre randomisation on resample fits (see
# fit_helper._resample_priors), analogous to data.SEED for the resampling itself.
# Read at call time, so it can be overridden globally: correlatoranalyser.prior.PRIOR_SEED = ...
PRIOR_SEED: int = 61483


def _safe_exp(theta: float) -> float | None:
    r"""exp(theta), or None when the argument is large enough to overflow."""
    if theta > _EXP_ARG_MAX:
        return None
    return float(np.exp(theta))


class Prior:
    """
    A simple Gaussian or log-normal prior for use in chi-squared fits.

    The prior contribution to chi-squared is

        normal:     ((theta - mean) / sdev)^2
        log-normal: ((log(theta) - mean) / sdev)^2
        exp-normal: ((exp(theta) - mean) / sdev)^2

    'exp-normal' is a *normal* prior on exp(theta), for models that carry a log-parametrised
    parameter -- e.g. the ratio models of lib_fit_models.py, whose fit variable is
    log(dE1(q)) while the physical quantity being priored is dE1(q) itself.  mean and sdev
    then live in the physical (exponentiated) space, not in the parameter space.

    Without p0, fits start at the prior centre in parameter space: mean, exp(mean) or log(mean)
    for normal, log-normal and exp-normal.  An exp-normal prior with mean <= 0 has no such centre
    and starts at mean; pass p0 there.

    Parameters
    ----------
    mean : float
        Central value of the prior.
        For log-normal this is the mean of log(theta), not of theta itself.
        For exp-normal this is the mean of exp(theta), not of theta itself.
    sdev : float
        Standard deviation of the prior.
    dist : str
        Distribution family: 'normal', 'log-normal'/'log', or 'exp-normal'/'exp'.
        (default: 'normal')
    """

    mean: float
    sdev: float
    dist: str

    def __init__(self, mean: float, sdev: float, dist: str = "normal") -> None:
        if dist not in _VALID_DISTS:
            raise ValueError(
                f"dist must be one of {list(_VALID_DISTS)}, got '{dist}'"
            )
        if sdev <= 0:
            raise ValueError(f"sdev must be positive, got {sdev}")

        self.mean = float(mean)
        self.sdev = float(sdev)
        self.dist = _VALID_DISTS[dist]

    # ------------------------------------------------------------------
    # Evaluation
    # ------------------------------------------------------------------

    def __call__(self, theta: float) -> float:
        """Return the prior chi-squared contribution at parameter value theta."""
        if self.dist == "normal":
            return ((theta - self.mean) / self.sdev) ** 2
        elif self.dist == "exp-normal":
            exp_theta = _safe_exp(theta)
            if exp_theta is None:
                # Same reasoning as the log-normal branch below: a large finite penalty
                # rather than inf, so finite-difference gradients survive the boundary.
                return 1e30
            return ((exp_theta - self.mean) / self.sdev) ** 2
        else:
            if theta <= 0:
                # Return a large finite penalty.
                # np.inf is avoided because it can break finite-difference
                # gradient estimates at the boundary.
                return 1e30
            return ((np.log(theta) - self.mean) / self.sdev) ** 2

    def residual(self, theta: float) -> float:
        """Return the signed square root of the prior chi-squared contribution at theta."""
        if self.dist == "normal":
            return (theta - self.mean) / self.sdev
        if self.dist == "log-normal":
            return 1e15 if theta <= 0 else (np.log(theta) - self.mean) / self.sdev
        exp_theta = _safe_exp(theta)
        return 1e15 if exp_theta is None else (exp_theta - self.mean) / self.sdev

    def residual_grad(self, theta: float) -> float:
        """Return d(residual)/d(theta), zero where the residual is the constant penalty."""
        if self.dist == "normal":
            return 1.0 / self.sdev
        if self.dist == "log-normal":
            return 0.0 if theta <= 0 else 1.0 / (self.sdev * theta)
        exp_theta = _safe_exp(theta)
        return 0.0 if exp_theta is None else exp_theta / self.sdev

    # ------------------------------------------------------------------
    # Gradient/Jacobian
    # ------------------------------------------------------------------

    def grad(self, theta: float) -> float:
        """Return d(chi²_prior)/d(theta) — the gradient of the prior contribution."""
        if self.dist == "normal":
            return 2.0 * (theta - self.mean) / self.sdev ** 2
        elif self.dist == "exp-normal":
            exp_theta = _safe_exp(theta)
            if exp_theta is None:
                # Consistent with __call__: d const / dx = 0
                return 0
            return 2.0 * (exp_theta - self.mean) * exp_theta / self.sdev ** 2
        else:
            if theta <= 0:
                # Consistent with __call__: d const / dx = 0
                return 0
            return 2.0 * (np.log(theta) - self.mean) / (self.sdev ** 2 * theta)

    # ------------------------------------------------------------------
    # Hessian
    # ------------------------------------------------------------------

    def hess(self, theta: float) -> float:
        """Return d2(prior)/d(theta)2 — the second derivative of the prior contribution."""
        if self.dist == "normal":
            return 2.0 / self.sdev ** 2
        elif self.dist == "exp-normal":
            exp_theta = _safe_exp(theta)
            if exp_theta is None:
                return 0.0
            return 2.0 * exp_theta * (2.0 * exp_theta - self.mean) / self.sdev ** 2
        else:  # log-normal
            if theta <= 0:
                return 0.0
            return 2.0 * (1.0 + self.mean - np.log(theta)) / (self.sdev ** 2 * theta ** 2)

    # ------------------------------------------------------------------
    # gvar interoperability
    # ------------------------------------------------------------------

    def gvar(self):
        """Return a gvar.GVar representation of this prior."""
        import gvar as gv

        g = gv.gvar(self.mean, self.sdev)

        # 'exp-normal' means the prior is normal in exp(theta), so mean/sdev already describe
        # a plain Gaussian -- just in the exponentiated space rather than in the parameter.
        return gv.log(g) if self.dist == "log-normal" else g

    # ------------------------------------------------------------------
    # lsqfit interoperability
    # ------------------------------------------------------------------

    @staticmethod
    def import_from_lsqfit(prior: dict) -> dict[str, Prior]:
        """
        Convert a lsqfit prior dict (values are gvar.GVar) back to Prior objects.

        lsqfit encodes log-normal priors as ``"log(key)"`` keys, whose value is already
        the Gaussian in log(theta), i.e. the space ``Prior.mean`` lives in.
        """
        import gvar as gv

        out: dict[str, Prior] = {}
        for key, value in prior.items():
            if key.startswith("log(") and key.endswith(")"):
                param_name = key[4:-1]
                out[param_name] = Prior(
                    mean = float(gv.mean(value)),
                    sdev = float(gv.sdev(value)),
                    dist = "log-normal",
                )
            else:
                out[key] = Prior(
                    mean = float(gv.mean(value)),
                    sdev = float(gv.sdev(value)),
                    dist = "normal",
                )
        return out

    # ------------------------------------------------------------------
    # HDF5 serialisation
    # ------------------------------------------------------------------

    def serialize(self, h5f: h5.Group, node: str | None = None) -> None:
        """Write this prior into an HDF5 group."""
        grp = h5f if node is None else h5f.require_group(node)
        grp.create_dataset("mean", data=self.mean)
        grp.create_dataset("sdev", data=self.sdev)
        grp.create_dataset("dist", data=self.dist)

    @staticmethod
    def deserialize(h5f: h5.Group, node: str | None = None) -> Prior:
        """Read a prior from an HDF5 group."""
        grp = h5f if node is None else h5f[node]

        dist = grp["dist"][()]
        if isinstance(dist, bytes):
            dist = dist.decode("utf-8")

        return Prior(
            mean = float(grp["mean"][()]),
            sdev = float(grp["sdev"][()]),
            dist = dist,
        )

    # ------------------------------------------------------------------
    # Representation
    # ------------------------------------------------------------------

    def __repr__(self) -> str:
        if self.dist == "normal":
            return f"N[μ={self.mean:g}, σ={self.sdev:g}]"
        elif self.dist == "exp-normal":
            return f"expN[μ={self.mean:g}, σ={self.sdev:g}]"
        else:
            return f"logN[μ={self.mean:g}, σ={self.sdev:g}]"

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, Prior):
            return NotImplemented
        return self.mean == other.mean and self.sdev == other.sdev and self.dist == other.dist
