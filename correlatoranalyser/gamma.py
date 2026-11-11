r"""
Bookkeeping of the Gamma-method mode of Data (``use_gamma=True``), following
U. Wolff, "Monte Carlo errors with less errors", Comput. Phys. Commun. 156, 143 (2004), arXiv:hep-lat/0306017.

A Gamma-mode Data represents its primaries by gvar objects with zero variance; gvar then carries the exact gradient
of every derived quantity with respect to them. The Monte Carlo part of the error is obtained by projecting the raw
primary data on this gradient (Wolff Eq. 37) and applying the automatic windowing procedure. Gvars that are not
primaries of any block (e.g. priors) enter through their own gvar covariance. The covariance of several derived
quantities is :math:`D \rho(0) D` per ensemble, with :math:`D` the Gamma-method errors and :math:`\rho(0)` the lag-0
correlation of the projected data, as in pyerrors 2.14.0 (``pyerrors.obs.covariance``); it is positive semi-definite.
"""

import contextlib
import uuid
import warnings
from collections.abc import Iterator, Sequence
from typing import Any, NamedTuple

import gvar as gv
import h5py as h5
import numpy as np

from .autocorrelation import TauInt, integrated_autocorrelation_time, project

_mixing_warning_suppressed: list[bool] = [False]
_loaded_blocks: dict[tuple[str, str], "GammaBlock"] = {}
BLOCK_GROUP = "_gamma_blocks"


class GammaBlock(NamedTuple):
    """
    Raw primary data of one Gamma-mode Data constructor call.

    Attributes
    ----------
    ensemble : str
        Ensemble label; blocks with the same label share the Monte Carlo time axis.
    raw : np.ndarray
        Primary data of shape (N, P).
    primaries : np.ndarray
        Zero-variance gvar.GVar primaries of shape (P,), means equal to the finite means of ``raw``.
    replica_lengths : tuple[int, ...]
        Replica lengths, sum equals N.
    """

    ensemble: str
    raw: np.ndarray
    primaries: np.ndarray
    replica_lengths: tuple[int, ...]


def make_block(
    data: np.ndarray, rwf: np.ndarray | None, ensemble: str, replica_lengths: Sequence[int] | None
) -> tuple[Any, dict[str, GammaBlock]]:
    r"""
    Build the primaries of raw data and the gvar representation of their (reweighted) mean.

    Without reweighting the primaries are the data components; with reweighting factors w they are
    :math:`a_\alpha w` and w, and the represented quantity is :math:`\overline{a w} / \bar w`. Means are taken over the
    finite entries of each primary.

    Parameters
    ----------
    data : np.ndarray
        Real raw data of shape (N, ...).
    rwf : np.ndarray | None
        Reweighting factors of shape (N,) or None.
    ensemble : str
        Ensemble label.
    replica_lengths : Sequence[int] | None
        Replica lengths, None means one replicum.

    Returns
    -------
    tuple[Any, dict[str, GammaBlock]]
        gvar.GVar (array of shape data.shape[1:] or scalar) and a one-entry block dictionary keyed by a UUID.
    """
    data = np.asarray(data)
    if not np.isrealobj(data):
        raise TypeError("Data(use_gamma=True): complex data is not supported")
    if data.ndim < 1 or data.shape[0] < 1:
        raise ValueError(f"Data(use_gamma=True): data needs a non empty axis 0, got shape {data.shape}")
    n_total = data.shape[0]
    lengths = (n_total,) if replica_lengths is None else tuple(int(n) for n in replica_lengths)
    if any(n < 1 for n in lengths) or sum(lengths) != n_total:
        raise ValueError(f"Data(use_gamma=True): replica lengths {lengths} must be positive and sum to N = {n_total}")

    flat = data.reshape(n_total, -1).astype(np.float64)
    if rwf is not None:
        rwf = np.asarray(rwf, dtype=np.float64)
        if rwf.shape != (n_total,):
            raise ValueError(f"Data(use_gamma=True): rwf must have shape ({n_total},), got {rwf.shape}")
        flat = np.concatenate([flat * rwf[:, np.newaxis], rwf[:, np.newaxis]], axis=1)

    finite = np.isfinite(flat)
    n_finite = finite.sum(axis=0)
    if np.any(n_finite == 0):
        raise ValueError("Data(use_gamma=True): every component needs at least one finite entry")
    mean = np.where(finite, flat, 0.0).sum(axis=0) / n_finite
    primaries = gv.gvar(mean, np.zeros_like(mean))

    represented = primaries[:-1] / primaries[-1] if rwf is not None else primaries
    represented = represented.reshape(data.shape[1:])
    if represented.ndim == 0:
        represented = represented[()]
    return represented, {uuid.uuid4().hex: GammaBlock(ensemble, flat, primaries, lengths)}


@contextlib.contextmanager
def suppress_mixing_warning() -> Iterator[None]:
    """
    Context in which combining Gamma-mode with plain gvar-mode Data does not warn (e.g. for priors).

    Yields
    ------
    None
    """
    previous = _mixing_warning_suppressed[0]
    _mixing_warning_suppressed[0] = True
    try:
        yield
    finally:
        _mixing_warning_suppressed[0] = previous


def merge_blocks(operands: Sequence[Any]) -> dict[str, GammaBlock] | None:
    """
    Merge the Gamma blocks of the gvar-mode Data among the operands; warn if Gamma and plain gvar mode are mixed.

    Parameters
    ----------
    operands : Sequence[Any]
        Operands of an operation; objects without the attribute ``use_gamma`` are ignored.

    Returns
    -------
    dict[str, GammaBlock] | None
        Union of the blocks, None if no operand is in Gamma mode.
    """
    modes = [op for op in operands if hasattr(op, "use_gamma") and getattr(op, "resample_type", "") is None]
    gamma = [op for op in modes if op.use_gamma]
    if not gamma:
        return None
    if len(gamma) != len(modes) and not _mixing_warning_suppressed[0]:
        warnings.warn(
            "Data: combining use_gamma=True with use_gamma=False Data; the latter enters with its gvar errors",
            stacklevel=3,
        )
    merged: dict[str, GammaBlock] = {}
    for op in gamma:
        merged.update(op._gamma_blocks)
    return merged


def _ensembles(blocks: dict[str, GammaBlock]) -> dict[str, list[GammaBlock]]:
    """
    Group blocks by ensemble and check that each group shares N and the replica lengths.

    Parameters
    ----------
    blocks : dict[str, GammaBlock]
        Blocks of a Gamma-mode Data.

    Returns
    -------
    dict[str, list[GammaBlock]]
        Blocks per ensemble label, in order of creation.
    """
    groups: dict[str, list[GammaBlock]] = {}
    for key in sorted(blocks):
        groups.setdefault(blocks[key].ensemble, []).append(blocks[key])
    for name, group in groups.items():
        if len({(b.raw.shape[0], b.replica_lengths) for b in group}) != 1:
            raise ValueError(f"Data(use_gamma=True): ensemble '{name}' combines data with different N or replica")
    return groups


class GammaAnalysis(NamedTuple):
    """
    Gamma-method error analysis of a Gamma-mode quantity, flattened to n components.

    Attributes
    ----------
    cov : np.ndarray
        Covariance of shape (n, n), or its diagonal of shape (n,) if only the variance was requested.
    tau : dict[str, TauInt]
        Analysis of the projected data per ensemble, component axis of length n.
    """

    cov: np.ndarray
    tau: dict[str, TauInt]


def analyse(g: Any, blocks: dict[str, GammaBlock], s_tau: float, full: bool) -> GammaAnalysis:
    r"""
    Gamma-method variance or covariance of gvar quantities depending on the primaries in ``blocks``.

    Per ensemble the gradient with respect to the primaries is projected on the raw data (Wolff Eq. 37) and analysed
    by :func:`integrated_autocorrelation_time`, giving the errors :math:`\sigma_k` (Eq. 44). Components with vanishing
    projected variance get :math:`\sigma_k = 0`. The covariance per ensemble is
    :math:`\sigma_k \rho_{kl}(0) \sigma_l`; ensembles are independent and add, the external gvar covariance is added.

    Parameters
    ----------
    g : Any
        gvar.GVar or array of gvar.GVar.
    blocks : dict[str, GammaBlock]
        Gamma blocks.
    s_tau : float
        Factor S of Wolff Eq. (51).
    full : bool
        Return the full covariance (True) or only its diagonal (False).

    Returns
    -------
    GammaAnalysis
        Covariance (or variance) and the per-ensemble analysis.
    """
    flat = np.atleast_1d(np.asarray(g, dtype=object)).ravel()
    external = gv.evalcov(flat) if full else gv.var(flat)
    total = np.array(external, dtype=np.float64)
    taus: dict[str, TauInt] = {}
    for name, group in _ensembles(blocks).items():
        raw = np.concatenate([b.raw for b in group], axis=1)
        primaries = np.concatenate([b.primaries for b in group])
        gradient = np.asarray(gv.deriv(flat, primaries), dtype=np.float64).reshape(flat.size, primaries.size)
        projected = project(raw, gv.mean(primaries), gradient)
        tau = integrated_autocorrelation_time(projected, replica_lengths=group[0].replica_lengths, s_tau=s_tau)
        sigma = np.where(tau.gamma[0] == 0, 0.0, tau.mean_err)
        taus[name] = tau
        if not full:
            total = total + sigma**2
            continue
        finite = np.isfinite(projected)
        with np.errstate(invalid="ignore", divide="ignore"):
            column_mean = np.where(finite, projected, 0.0).sum(axis=0) / finite.sum(axis=0)
            centred = np.where(finite, projected - column_mean, 0.0)
            gamma0 = (centred.T @ centred) / (finite.T.astype(np.float64) @ finite.astype(np.float64))
            scale = np.sqrt(np.diag(gamma0))
            rho = np.where(np.outer(scale, scale) > 0, gamma0 / np.outer(scale, scale), 0.0)
        np.fill_diagonal(rho, 1.0)
        total = total + np.outer(sigma, sigma) * rho
    return GammaAnalysis(total, taus)


def save(grp: h5.Group, g: Any, blocks: dict[str, GammaBlock]) -> None:
    r"""
    Write a Gamma-mode quantity: gradient with respect to the primaries and the external remainder.

    The raw blocks are written once per file to the root group ``_gamma_blocks``, keyed by their id, so that quantities
    of one file share their primaries after :func:`load`. With :math:`\delta a = a - \bar a` the zero-mean primaries,
    :math:`g = g_\mathrm{ext} + G\, \delta a` with :math:`g_\mathrm{ext}` independent of the primaries; G and
    :math:`g_\mathrm{ext}` (via gvar.dumps) are stored in ``grp``.

    Parameters
    ----------
    grp : h5.Group
        Group of the Data object.
    g : Any
        gvar.GVar or array of gvar.GVar.
    blocks : dict[str, GammaBlock]
        Gamma blocks of the quantity.
    """
    root = grp.file.require_group(BLOCK_GROUP)
    ids = sorted(blocks)
    for key in ids:
        if key in root:
            continue
        block = root.create_group(key)
        block.create_dataset("ensemble", data=blocks[key].ensemble)
        block.create_dataset("raw", data=blocks[key].raw)
        block.create_dataset("primaries_mean", data=gv.mean(blocks[key].primaries))
        block.create_dataset("replica_lengths", data=np.asarray(blocks[key].replica_lengths, dtype=np.int64))
    shape = np.shape(np.asarray(g, dtype=object))
    flat = np.atleast_1d(np.asarray(g, dtype=object)).ravel()
    primaries = np.concatenate([blocks[k].primaries for k in ids]) if ids else np.zeros(0, dtype=object)
    if ids:
        gradient = np.asarray(gv.deriv(flat, primaries), dtype=np.float64).reshape(flat.size, primaries.size)
        external = flat - np.dot(gradient, primaries - gv.mean(primaries))
    else:
        gradient = np.zeros((flat.size, 0))
        external = flat
    grp.create_dataset("gamma_block_ids", data=np.array(ids, dtype="S32"))
    grp.create_dataset("gamma_gradient", data=gradient)
    grp.create_dataset("gamma_external", data=np.bytes_(gv.dumps(external)))
    grp.create_dataset("gamma_shape", data=np.asarray(shape, dtype=np.int64))


def load(grp: h5.Group) -> tuple[Any, dict[str, GammaBlock]]:
    """
    Read a Gamma-mode quantity written by :func:`save`.

    Blocks are cached per (file name, block id), so quantities read from one file share their primaries.

    Parameters
    ----------
    grp : h5.Group
        Group of the Data object.

    Returns
    -------
    tuple[Any, dict[str, GammaBlock]]
        gvar.GVar (array or scalar) and the Gamma blocks.
    """
    root = grp.file[BLOCK_GROUP]
    ids = [key.decode("utf-8") for key in grp["gamma_block_ids"][()]]
    blocks: dict[str, GammaBlock] = {}
    for key in ids:
        cache_key = (grp.file.filename, key)
        if cache_key not in _loaded_blocks:
            block = root[key]
            ensemble = block["ensemble"][()]
            ensemble = ensemble.decode("utf-8") if isinstance(ensemble, bytes) else str(ensemble)
            mean = block["primaries_mean"][()]
            _loaded_blocks[cache_key] = GammaBlock(
                ensemble,
                block["raw"][()],
                gv.gvar(mean, np.zeros_like(mean)),
                tuple(int(n) for n in block["replica_lengths"][()]),
            )
        blocks[key] = _loaded_blocks[cache_key]
    external = np.asarray(gv.loads(bytes(grp["gamma_external"][()])), dtype=object)
    gradient = grp["gamma_gradient"][()]
    if ids:
        primaries = np.concatenate([blocks[k].primaries for k in ids])
        flat = external + np.dot(gradient, primaries - gv.mean(primaries))
    else:
        flat = external
    shape = tuple(int(n) for n in grp["gamma_shape"][()])
    g = np.asarray(flat, dtype=object).reshape(shape)
    return (g[()] if g.ndim == 0 else g), blocks
