import functools
import inspect
import numpy as np
import operator
import warnings
from numpy import _NoValue  # type: ignore

import h5py as h5
import gvar as gv

from typing import Union, Self, Any, Callable
from collections.abc import Sequence

from .autocorrelation import TauInt
from .gamma import GammaAnalysis, analyse, make_block, merge_blocks
from .gamma import load as gamma_load, save as gamma_save
Number = Union[int, float, complex, np.floating]
Real   = Union[int, float]

HANDLED_FUNCTIONS_DATA = {}


def _shift_axis(axis: int | Sequence[int] | None, ndim: int) -> int | tuple[int, ...]:
    r"""
        Translate an axis of the data to the axis of the resamples, which have the resample axis in front.

        param:
            - axis: int|Sequence[int]|None,     axis of the data; negative ones count from the end, None: all axes
            - ndim: int,                        number of data axes
    """
    if axis is None:
        return tuple(range(1, ndim + 1))
    if isinstance(axis, (tuple, list)):
        return tuple(_shift_axis(a, ndim) for a in axis)
    return axis + 1 if axis >= 0 else axis


def _reject_axis(func: Callable[..., Any], args: tuple, kwargs: dict[str, Any]) -> None:
    r"""
        Raise if a numpy function without own implementation gets an axis for resample-mode Data.

        Its axis would count the resample axis for the resamples but not for the central value.

        param:
            - func: callable,   numpy function that is not in HANDLED_FUNCTIONS_DATA
            - args: tuple,      positional arguments
            - kwargs: dict,     keyword arguments
    """
    if not any(isinstance(x, Data) and x.resample_type is not None for x in (*args, *kwargs.values())):
        return
    try:
        given = inspect.signature(func).bind(*args, **kwargs).arguments
    except (TypeError, ValueError):
        return
    for name in ("axis", "axes", "axis1", "axis2", "source", "destination"):
        if given.get(name) is not None:
            raise NotImplementedError(f"np.{func.__name__} with {name} is not implemented for Data, see _reduce in data.py")


def implements(numpy_function):
    """Register an __array_function__ implementation for Data objects."""
    def decorator(func):
        HANDLED_FUNCTIONS_DATA[numpy_function] = func
        return func
    return decorator

def is_broadcastable(*arrays: np.ndarray) -> bool:
    try:
        np.nditer(arrays)
    except ValueError:
        return False
    return True

SEED: int = 88567
np.random.seed(SEED)
rng: Callable[[], np.random.Generator] = lambda: np.random.default_rng(seed=SEED)


def _plugin_mean(func: Callable[..., Any], result_rspl: np.ndarray, *operands: Any) -> Any:
    r"""
        Central value of a derived quantity as the plug-in f(mean_1, mean_2, ...).

        Data operands enter with their stored mean. An ndarray operand that carries a resample axis (same
        ndim as the result and length Nresample along axis 0) enters with its mean over that axis, any other
        operand is passed through unchanged. If f cannot be evaluated on the means or yields a shape that
        does not match the resamples the mean over the resamples is returned and a warning is issued.

        param:
            - func: callable,            the operation, called as func(*operands)
            - result_rspl: np.ndarray,   resamples of the result f(rspl_1[k], rspl_2[k], ...)
            - operands: Data, np.ndarray, Number
    """
    n_res: int = result_rspl.shape[0]
    ndim: int = result_rspl.ndim

    def central(x: Any) -> Any:
        if isinstance(x, Data):
            return x._mean
        if isinstance(x, np.ndarray) and x.ndim == ndim and x.shape[0] == n_res:
            return np.mean(x, axis=0)
        return x

    try:
        m = func(*[central(x) for x in operands])
    except (TypeError, ValueError) as err:
        warnings.warn(f"Data: plug-in central value f(mean) failed ({err}), using the mean over the resamples")
        return np.mean(result_rspl, axis=0)

    if np.shape(m) != result_rspl.shape[1:]:
        warnings.warn(f"Data: plug-in central value has shape {np.shape(m)} but the resamples have shape "
                      f"{result_rspl.shape[1:]}, using the mean over the resamples")
        return np.mean(result_rspl, axis=0)
    return m


class Data:
    # The resample type: 'bst': bootstraps (with replacement), 'jkn': leave-1-out jackknife,
    # None: Gaussian error propagation via gvar
    resample_type: str | None

    # central value: direct (reweighted) average of the raw data passed to the constructor or the provided
    # estimate. For derived Data the plug-in f(mean_1, mean_2, ...). Never recomputed from the resamples.
    _mean: np.ndarray

    # resamples of the raw data; None when resample_type is None (gvar mode)
    _rspl: np.ndarray | None

    # gvar array for Gaussian error propagation mode; None when resample_type is set
    _gvar: gv.GVar | np.ndarray  # gvar.GVar scalar or np.ndarray of gvar.GVar objects

    # number of resamples (axis=0 length of _rspl); None in gvar mode
    Nresample: int | None

    # number of data points used to be resampled. May not be given
    Ndata: int | None = None

    # determines the size of each bin if the data is blocked before resample
    blocksize: int | None = None

    # a string tag attached to the data set
    tag: str | None = None

    # resamples of reweighting factors if provided
    _rwf_rspl: np.ndarray | None = None

    # for error of error analysis a inner bootstrap is executed using this number of samples
    Nbst_inner: int = 100

    # no effect since .mean always returns the stored ._mean, kept for backwards compatibility
    # (argument, attribute and hdf5 field)
    locked_mean: bool = False

    # Gamma-method error analysis (Wolff, hep-lat/0306017), only with resample_type=None, see gamma.py
    use_gamma: bool = False

    # raw primary data of a Gamma-mode Data, block id -> gamma.GammaBlock; None unless use_gamma
    _gamma_blocks: dict | None = None

    # factor S of the automatic windowing procedure, Wolff Eq. (51)
    s_tau: float = 1.5

    # =================================================================================================================
    # Constructor
    # =================================================================================================================

    def __init__(self, resample_type: str | None, data: np.ndarray,
                 mean: np.ndarray | Number | None = None, rwf: np.ndarray | None = None,
                 Nresample: int | None = None, blocksize: int | None = None,
                 tag: str | None = None, locked_mean: bool = False, use_gamma: bool = False,
                 ensemble: str = "default", replica_lengths: Sequence[int] | None = None, s_tau: float = 1.5):
        r"""
            param:
                - resample_type: str | None,            'bst', 'jkn', or None for Gaussian error propagation
                - data: np.ndarray,                     numpy array of the raw data which becomes resampled
                - mean: np.ndarray|Number|None,         estimate of the central value. If None it is the direct
                                                        (reweighted) average of data, sum(w x)/sum(w), over all
                                                        configurations (default: None)
                - rwf: np.ndarray|None,                 reweighting factors; not supported in gvar mode (default: None)
                - Nresample: int|None,                  Number of resamples; required if resample_type=='bst'
                - blocksize: int|None,                  Block size; in gvar mode blocks before computing mean/std
                - tag: str|None,                        A string describing the data (default: None)
                - locked_mean: bool,                    Lock mean (ignored in gvar mode) (default: False)
                - use_gamma: bool,                      Gamma-method errors (Wolff, hep-lat/0306017) in gvar mode;
                                                        requires resample_type=None, no blocksize. Supports rwf and
                                                        NaN as missing data (default: False)
                - ensemble: str,                        Ensemble label; Data of the same ensemble share the Monte
                                                        Carlo time axis, different ensembles are independent
                                                        (use_gamma only) (default: "default")
                - replica_lengths: Sequence[int]|None,  Replica lengths along axis 0 (use_gamma only) (default: None)
                - s_tau: float,                         Factor S of Wolff Eq. (51) (use_gamma only) (default: 1.5)
        """
        # check that data is numpy array
        if not isinstance(data, np.ndarray):
            raise ValueError(f"data should be np.ndarray but is: {type(data)}")

        self.tag = tag
        self.locked_mean = locked_mean
        self.Ndata = data.shape[0]
        self.blocksize = blocksize

        # ---- Gamma-method mode ----
        if use_gamma:
            if resample_type is not None:
                raise ValueError("Data: use_gamma=True requires resample_type=None")
            if blocksize is not None:
                raise ValueError("Data: use_gamma=True does not support blocksize")
            self.resample_type = None
            self._rspl = None
            self._rwf_rspl = None
            self.Nresample = None
            self.use_gamma = True
            self.s_tau = s_tau
            self._gvar, self._gamma_blocks = make_block(data, rwf, ensemble, replica_lengths)
            self._mean = gv.mean(self._gvar)
            if mean is not None:
                self._gvar = self._gvar + (np.asarray(mean, dtype=np.float64) - self._mean)
                self._mean = mean
            return

        # ---- Gaussian error propagation mode ----
        if resample_type is None:
            self.resample_type = None
            self._rspl = None
            self._gvar = None
            self._rwf_rspl = None
            self.Nresample = None

            m = Data._direct_mean(data, rwf)
            if blocksize is not None:
                blocked_data, blocked_rwf = Data.blocking(data=data, blocksize=blocksize, rwf=rwf)
                if blocked_rwf is not None:
                    blocked_data = blocked_data / np.mean(blocked_rwf)
                s = np.std(blocked_data, axis=0, ddof=1) / np.sqrt(blocked_data.shape[0])
            else:
                if rwf is not None:
                    data = data * rwf[:, *(np.newaxis,) * len(data.shape[1:])] / np.mean(rwf)
                s = np.std(data, axis=0, ddof=1) / np.sqrt(data.shape[0])

            if mean is not None:
                m = mean

            self._gvar = gv.gvar(m, s)
            self._mean = gv.mean(self._gvar)
            return

        # ---- Resample mode ----
        if (not isinstance(resample_type, str)) or (resample_type.lower() not in ['jkn', 'bst']):
            raise ValueError(f"Data resample_type must be 'jkn', 'bst', or None but is: {resample_type}")
        self.resample_type = resample_type.lower()
        self._gvar = None

        if self.resample_type == 'jkn':
            self.__jackknife(data=data, rwf=rwf, blocksize=blocksize)
        elif self.resample_type == 'bst':
            if Nresample is None:
                raise ValueError("Data with resample_type='bst' requires parameter Nresample:int")
            self.__bootstrap(data=data, rwf=rwf, Nresample=Nresample, blocksize=blocksize)
        else:
            raise RuntimeError(f"Something went wrong initializing Data with:\n"
                               f" - resample_type={resample_type}\n - data={data}")

        if mean is None:
            self._mean = Data._direct_mean(data, rwf)
        else:
            self._mean = mean

    # =================================================================================================================
    # Factories
    # =================================================================================================================

    @staticmethod
    def import_gvar(g: Any, mean: np.ndarray | Number | None = None, Ndata: int | None = None, tag: str | None = None,
                    locked_mean: bool = False) -> 'Data':
        r"""
            Import gvar objects directly into a gvar-mode Data instance.
            Correlations encoded in the gvar objects are fully preserved.

            param:
                - g: gvar.GVar or np.ndarray of gvar.GVar,  gvar object(s) to import
                - mean: np.array, Number or None,           mean value, if not provide taken from g
                - Ndata: int|None,                           Number of raw data points (default: None)
                - tag: str|None,                             A string tag (default: None)
                - locked_mean: bool,                         Has no effect in gvar mode (default: False)
        """
        new: Data = Data.__new__(Data)
        new.tag = tag
        new.resample_type = None
        new._rspl = None
        new._rwf_rspl = None
        new.Nresample = None
        new.Ndata = Ndata
        new.locked_mean = locked_mean
        new.blocksize = None

        if hasattr(g,'shape') or len(np.asarray(g)):
            new._gvar = np.asarray(g)
        else:
            new._gvar = g
        
        if mean is None:
            new._mean = gv.mean(new._gvar)
        else:
            new._mean = mean


        return new

    @staticmethod
    def import_resamples(resample_type: str, rspl: np.ndarray, mean: np.ndarray | Number | None = None,
                         rwf_rspl: np.ndarray | None = None, Ndata: int | None = None,
                         Nresample: int | None = None, tag: str | None = None,
                         locked_mean: bool = False) -> 'Data':
        r"""
            param:
                - resample_type: str,               'bst' or 'jkn' for bootstrap or jackknife respectively
                - rspl: np.ndarray,                 numpy array of the already resampled data
                - mean: np.ndarray|Number|None,     estimation of the central value. If None the arithmetic mean
                                                    over rspl is used, which is only an estimate since the raw data is
                                                    not available (default: None)
                - rwf_rspl: np.ndarray|None,        resampled reweighting factors (default: None)
                - Ndata: int|None,                  Number of raw data points used for this resample (default: None)
                - Nresample: int|None,              Number of resamples; may be deduced from rspl.shape[0] (default: None)
                - tag: str|None,                    A string describing the resample data (default: None)
        """
        new: Data = Data.__new__(Data)
        new.tag = tag
        new.resample_type = resample_type
        new.locked_mean = locked_mean
        new.blocksize = None

        # Resample mode — gvar is not set
        new._rspl = rspl
        new._rwf_rspl = rwf_rspl
        new._gvar = None

        if mean is None:
            new._mean = np.mean(rspl, axis=0)
        else:
            new._mean = mean

        if Nresample is None:
            new.Nresample = rspl.shape[0]
        else:
            new.Nresample = Nresample
            if Nresample != rspl.shape[0]:
                raise RuntimeError(
                    f"Data assumes resample axis=0 but Nresample ({Nresample}) does not match rspl.shape ({rspl.shape})")

        new.Ndata = Ndata

        return new

    @staticmethod
    def zeros(resample_type: str | None, shape: tuple[int] | None = None, Ndata: int | None = None,
              Nresample: int | None = None, tag: str | None = None, locked_mean: bool = False,
              **array_kwargs) -> 'Data':
        r"""
            param:
                - resample_type: str | None,        'bst', 'jkn', or None for gvar mode
                - shape: tuple[int] | None,         shape of the observable (default: None = scalar)
                - Ndata: int|None,                  Number of raw data points (default: None)
                - Nresample: int|None,              Number of resamples (default: None)
                - tag: str|None,                    A string tag (default: None)
        """
        if resample_type is None:
            new: Data = Data.__new__(Data)
            new.tag = tag
            new.resample_type = None
            new._rspl = None
            new._rwf_rspl = None
            new.Nresample = None
            new.Ndata = Ndata
            new.locked_mean = locked_mean
            new.blocksize = None
            if shape is None:
                new._gvar = gv.gvar(0.0, 0.0)
            else:
                new._gvar = gv.gvar(np.zeros(shape, **array_kwargs), np.zeros(shape, **array_kwargs))
            new._mean = gv.mean(new._gvar)
            return new

        # deduce the number of resamples if not provided
        if Nresample is not None:
            pass
        elif Nresample is None and Ndata is not None and resample_type == 'jkn':
            Nresample = Ndata
        else:
            raise ValueError(
                f"Couldn't deduce Nresample with: {resample_type=}, {shape=}, {Ndata=}, {Nresample=}, {tag=}")

        if Nresample is None:
            raise ValueError(
                f"Couldn't deduce Nresample with: {resample_type=}, {shape=}, {Ndata=}, {Nresample=}, {tag=}")

        if Ndata is None and resample_type == "jkn":
            Ndata = Nresample

        new: Data = Data.__new__(Data)
        new.tag = tag
        new.resample_type = resample_type
        new.Ndata = Ndata
        new.Nresample = Nresample
        new.locked_mean = locked_mean
        new._gvar = None
        new.blocksize = None

        if shape is None:
            new._rspl = np.zeros((Nresample,), **array_kwargs)
            new._mean = 0
        else:
            new._rspl = np.zeros((Nresample, *shape), **array_kwargs)
            new._mean = np.zeros((*shape,), **array_kwargs)

        return new

    @staticmethod
    def ones(resample_type: str | None, shape: tuple[int] | None = None, Ndata: int | None = None,
             Nresample: int | None = None, tag: str | None = None, locked_mean: bool = False) -> 'Data':
        r"""
            param:
                - resample_type: str | None,        'bst', 'jkn', or None for gvar mode
                - shape: tuple[int] | None,         shape of the observable (default: None = scalar)
                - Ndata: int|None,                  Number of raw data points (default: None)
                - Nresample: int|None,              Number of resamples (default: None)
                - tag: str|None,                    A string tag (default: None)
        """
        if resample_type is None:
            new: Data = Data.__new__(Data)
            new.tag = tag
            new.resample_type = None
            new._rspl = None
            new._rwf_rspl = None
            new.Nresample = None
            new.Ndata = Ndata
            new.locked_mean = locked_mean
            new.blocksize = None
            if shape is None:
                new._gvar = gv.gvar(1.0, 0.0)
            else:
                new._gvar = gv.gvar(np.ones(shape), np.zeros(shape))
            new._mean = gv.mean(new._gvar)
            return new

        if Nresample is not None:
            pass
        elif Nresample is None and Ndata is not None and resample_type == 'jkn':
            Nresample = Ndata
        else:
            raise ValueError(
                f"Couldn't deduce Nresample with: {resample_type=}, {shape=}, {Ndata=}, {Nresample=}, {tag=}")

        if Nresample is None:
            raise ValueError(
                f"Couldn't deduce Nresample with: {resample_type=}, {shape=}, {Ndata=}, {Nresample=}, {tag=}")

        if Ndata is None and resample_type == "jkn":
            Ndata = Nresample

        new: Data = Data.__new__(Data)
        new.tag = tag
        new.resample_type = resample_type
        new.Ndata = Ndata
        new.Nresample = Nresample
        new.locked_mean = locked_mean
        new._gvar = None
        new.blocksize = None

        if shape is None:
            new._rspl = np.ones((Nresample,))
            new._mean = 1
        else:
            new._rspl = np.ones((Nresample, *shape))
            new._mean = np.ones((*shape,))

        return new

    @staticmethod
    def empty(resample_type: str | None, shape: tuple[int] | None = None, Ndata: int | None = None,
              Nresample: int | None = None, tag: str | None = None, locked_mean: bool = False,
              **kwargs) -> 'Data':
        r"""
            param:
                - resample_type: str | None,        'bst', 'jkn', or None for gvar mode
                - shape: tuple[int] | None,         shape of the observable (default: None = scalar)
                - Ndata: int|None,                  Number of raw data points (default: None)
                - Nresample: int|None,              Number of resamples (default: None)
                - tag: str|None,                    A string tag (default: None)

            Note: In gvar mode this is equivalent to Data.zeros (gvar has no 'empty' notion).
        """
        if resample_type is None:
            return Data.zeros(resample_type=None, shape=shape, Ndata=Ndata, tag=tag, locked_mean=locked_mean)

        if Nresample is not None:
            pass
        elif Nresample is None and Ndata is not None and resample_type == 'jkn':
            Nresample = Ndata
        else:
            raise ValueError(
                f"Couldn't deduce Nresample with: {resample_type=}, {shape=}, {Ndata=}, {Nresample=}, {tag=}")

        if Nresample is None:
            raise ValueError(
                f"Couldn't deduce Nresample with: {resample_type=}, {shape=}, {Ndata=}, {Nresample=}, {tag=}")

        if Ndata is None and resample_type == "jkn":
            Ndata = Nresample

        new: Data = Data.__new__(Data)
        new.tag = tag
        new.resample_type = resample_type
        new.Ndata = Ndata
        new.Nresample = Nresample
        new.locked_mean = locked_mean
        new._gvar = None
        new.blocksize = None

        if shape is None:
            new._rspl = np.empty((Nresample,), **kwargs)
            new._mean = None
        else:
            new._rspl = np.empty((Nresample, *shape), **kwargs)
            new._mean = np.empty((*shape,), **kwargs)

        return new

    @staticmethod
    def zeros_like(other: 'Data', copy_rwf: bool = True, locked_mean: bool = False) -> 'Data':
        r"""
            Create a Data instance filled with zeros and all other properties deduced from other.
            param:
                - other: Data,      Source Data instance
                - copy_rwf: bool,   specify if rwf should be copied (default: True)
        """
        if not isinstance(other, Data):
            raise RuntimeError(f"Data.zeros_like requires other Data object but got {type(other)}")

        new: Data = Data.__new__(Data)
        new.tag = other.tag
        new.resample_type = other.resample_type
        new.Ndata = other.Ndata
        new.Nresample = other.Nresample
        new.locked_mean = locked_mean
        new.blocksize = None

        if other.resample_type is None:
            # gvar mode
            new._rspl = None
            new._rwf_rspl = None
            if isinstance(other._gvar, np.ndarray):
                new._gvar = gv.gvar(np.zeros_like(gv.mean(other._gvar)), np.zeros_like(gv.sdev(other._gvar)))
            else:
                new._gvar = gv.gvar(0.0, 0.0)
            new._mean = gv.mean(new._gvar)
            Data._copy_gamma_flags(other, new)
        else:
            new._gvar = None
            if other._rwf_rspl is None:
                new._rwf_rspl = None
            elif copy_rwf:
                new._rwf_rspl = other._rwf_rspl.copy()
            else:
                new._rwf_rspl = None

            new._rspl = np.zeros_like(other._rspl)
            if other._rspl.ndim > 1:
                new._mean = np.zeros_like(other._mean)
            else:
                new._mean = 0

        return new

    @staticmethod
    def empty_like(other: 'Data', copy_rwf: bool = True, locked_mean: bool = False) -> 'Data':
        r"""
            Create a Data instance with uninitialised storage and all other properties deduced from other.
            In gvar mode, equivalent to zeros_like.
            param:
                - other: Data,      Source Data instance
                - copy_rwf: bool,   specify if rwf should be copied (default: True)
        """
        if not isinstance(other, Data):
            raise RuntimeError(f"Data.empty_like requires other Data object but got {type(other)}")

        if other.resample_type is None:
            return Data.zeros_like(other, copy_rwf=copy_rwf, locked_mean=locked_mean)

        new: Data = Data.__new__(Data)
        new.tag = other.tag
        new.resample_type = other.resample_type
        new.Ndata = other.Ndata
        new.Nresample = other.Nresample
        new.locked_mean = locked_mean
        new._gvar = None
        new.blocksize = None

        if other._rwf_rspl is None:
            new._rwf_rspl = None
        elif copy_rwf:
            new._rwf_rspl = other._rwf_rspl.copy()
        else:
            new._rwf_rspl = np.empty_like(other._rwf_rspl)

        new._rspl = np.empty_like(other._rspl)
        if other._rspl.ndim > 1:
            new._mean = np.empty_like(other._mean)
        else:
            new._mean = None

        return new

    @staticmethod
    def full_like(other: 'Data', value: Number, copy_rwf: bool = True, locked_mean: bool = False) -> 'Data':
        r"""
            Create a Data instance filled with value, with all other properties deduced from other.
            param:
                - other: Data,      Source Data instance
                - value: Number,    Fill value
                - copy_rwf: bool,   specify if rwf should be copied (default: True)
        """
        if not isinstance(other, Data):
            raise RuntimeError(f"Data.full_like requires other Data object but got {type(other)}")

        new: Data = Data.__new__(Data)
        new.tag = other.tag
        new.resample_type = other.resample_type
        new.Ndata = other.Ndata
        new.Nresample = other.Nresample
        new.locked_mean = locked_mean
        new.blocksize = None

        if other.resample_type is None:
            new._rspl = None
            new._rwf_rspl = None
            if isinstance(other._gvar, np.ndarray):
                new._gvar = gv.gvar(np.full_like(gv.mean(other._gvar), value),
                                    np.zeros_like(gv.sdev(other._gvar)))
            else:
                new._gvar = gv.gvar(float(value), 0.0)
            new._mean = gv.mean(new._gvar)
            Data._copy_gamma_flags(other, new)

        else:
            new._gvar = None
            if other._rwf_rspl is None:
                new._rwf_rspl = None
            elif copy_rwf:
                new._rwf_rspl = other._rwf_rspl.copy()
            else:
                new._rwf_rspl = np.ones_like(other._rwf_rspl)

            new._rspl = np.full_like(other._rspl, value)
            if other._rspl.ndim > 1:
                new._mean = np.full_like(other._mean, value)
            else:
                new._mean = value

        return new

    def copy(self, deepcopy: bool = True) -> 'Data':
        r"""
            param:
                - deepcopy: bool,   specify if the copy should be deep (True) or shallow (False) (default = True)
        """
        new: Data = Data.__new__(Data)
        new.tag = self.tag
        new.resample_type = self.resample_type
        new.Ndata = self.Ndata
        new.Nresample = self.Nresample
        new.blocksize = self.blocksize
        new.locked_mean = self.locked_mean
        if self.use_gamma:
            new.use_gamma = True
            new._gamma_blocks = dict(self._gamma_blocks)
            new.s_tau = self.s_tau

        if self.resample_type is None:
            # gvar mode — np.copy keeps the same gvar primary variables (correlations preserved)
            new._rspl = None
            new._rwf_rspl = None
            new._gvar = np.copy(self._gvar) if isinstance(self._gvar, np.ndarray) else self._gvar
            new._mean = gv.mean(new._gvar)
        else:
            new._gvar = None
            if deepcopy:
                new._rspl = self._rspl.copy()
                new._mean = self._mean.copy() if isinstance(self._mean, np.ndarray) else self._mean
                new._rwf_rspl = self._rwf_rspl.copy() if self._rwf_rspl is not None else None
            else:
                raise NotImplementedError

        return new

    # =================================================================================================================
    # Resample techniques
    # =================================================================================================================

    @staticmethod
    def _direct_mean(data: np.ndarray, rwf: np.ndarray | None = None) -> np.ndarray | Number:
        r"""
            Direct estimate of the central value from the raw data, all configurations, no blocking:
            sum_i w_i x_i / sum_i w_i with reweighting factors, the arithmetic mean without.
        """
        if rwf is None:
            return np.mean(data, axis=0)
        return np.tensordot(rwf, data, axes=(0, 0)) / np.sum(rwf)

    @staticmethod
    def blocking(data: np.ndarray, blocksize: int, rwf: np.ndarray | None = None) -> tuple[np.ndarray, np.ndarray | None]:
        Ncfg: int = data.shape[0]
        Nblock: int = Ncfg // blocksize
        shape = data.shape[1:]
        blocked_data = np.zeros((Nblock, *shape))

        if rwf is None:
            for k in range(Nblock):
                if k < Nblock - 1:
                    blocked_data[k] = np.mean(data[k * blocksize:(k + 1) * blocksize, ...], axis=0)
                else:
                    blocked_data[k] = np.mean(data[k * blocksize:, ...], axis=0)
            return blocked_data, None
        else:
            data = data * rwf[:, *(np.newaxis,) * len(shape)]
            blocked_rwf = np.zeros((Nblock,))
            for k in range(Nblock):
                if k < Nblock - 1:
                    blocked_data[k] = np.mean(data[k * blocksize:(k + 1) * blocksize, ...], axis=0)
                    blocked_rwf[k]  = np.mean(rwf[k * blocksize:(k + 1) * blocksize], axis=0)
                else:
                    blocked_data[k] = np.mean(data[k * blocksize:, ...], axis=0)
                    blocked_rwf[k]  = np.mean(rwf[k * blocksize:], axis=0)
            return blocked_data, blocked_rwf

    @staticmethod
    def jackknife(data: np.ndarray, rwf: np.ndarray | None = None, blocksize: int | None = None) -> np.ndarray:
        r"""
            param:
                - data: np.ndarray,     numpy array of the raw data which is jackknifed
                - rwf: np.ndarray|None  reweighting factors (default: None)
                - blocksize: int|None   block size for blocking before jackknife (default: None)
            Perform a leave-one-out jackknife on the data. Data axis = 0 is assumed.
        """
        if blocksize is not None:
            data, rwf = Data.blocking(data=data, blocksize=blocksize, rwf=rwf)
        elif rwf is not None:
            data = data * rwf[:, *((np.newaxis,) * (data.ndim - 1))]

        if rwf is None:
            data_sum: np.ndarray | Number = np.sum(data, axis=0)
            return (data_sum - data) / (data.shape[0] - 1)
        else:
            data_sum: np.ndarray | Number = np.sum(data, axis=0)
            return (data_sum - data) / (np.sum(rwf, axis=0) - rwf)[:, *((np.newaxis,) * (data.ndim - 1))]

    def __jackknife(self, data: np.ndarray, rwf: np.ndarray | None = None, blocksize: int | None = None) -> None:
        self._rspl = Data.jackknife(data=data, rwf=rwf, blocksize=blocksize)
        if rwf is not None:
            self._rwf_rspl = Data.jackknife(data=rwf, blocksize=blocksize)
        self.Nresample = self._rspl.shape[0]

    @staticmethod
    def bootstrap(data: np.ndarray, Nresample: int, rwf: np.ndarray | None = None,
                  blocksize: int | None = None,
                  method: Callable[[np.ndarray], np.ndarray] | None = None) -> np.ndarray:
        r"""
            param:
                - data: np.ndarray,      numpy array of the raw data which is bootstrapped
                - Nresample: int,        number of bootstrap resamples
                - rwf: np.ndarray|None,  reweighting factors (default: None)
                - method: callable,      method applied on each bootstrap sample (default: arithmetic mean)
        """
        _rng = rng()

        if method is None:
            method = lambda x: np.mean(x, axis=0)

        if blocksize is not None:
            data, rwf = Data.blocking(data=data, blocksize=blocksize, rwf=rwf)
        elif rwf is not None:
            data = data * rwf[:, *((np.newaxis,) * (data.ndim - 1))]

        Ndata: int = data.shape[0]

        if rwf is None:
            sample_idx: np.ndarray = _rng.integers(0, Ndata, size=Ndata)
            bst_tmp: np.ndarray = method(data[sample_idx])
            bst = np.empty((Nresample, *bst_tmp.shape), dtype=bst_tmp.dtype)
            bst[0] = bst_tmp
            for k in range(1, Nresample):
                sample_idx = _rng.integers(0, Ndata, size=Ndata)
                bst[k] = method(data[sample_idx])
        else:
            sample_idx: np.ndarray = _rng.integers(0, Ndata, size=Ndata)
            bst_tmp: np.ndarray = method(data[sample_idx]) / np.mean(rwf[sample_idx], axis=0)
            bst = np.empty((Nresample, *bst_tmp.shape), dtype=bst_tmp.dtype)
            bst[0] = bst_tmp
            for k in range(1, Nresample):
                sample_idx = _rng.integers(0, Ndata, size=Ndata)
                bst[k] = method(data[sample_idx]) / np.mean(rwf[sample_idx], axis=0)

        return bst

    def __bootstrap(self, data: np.ndarray, Nresample: int, rwf: np.ndarray | None = None,
                    blocksize: int | None = None) -> None:
        self._rspl = Data.bootstrap(data=data, Nresample=Nresample, rwf=rwf, blocksize=blocksize)
        if rwf is not None:
            self._rwf_rspl = Data.bootstrap(data=rwf, Nresample=Nresample, blocksize=blocksize)
        self.Nresample = Nresample
        self.blocksize = blocksize

    @staticmethod
    def pseudoBootstrap(mean: float, sdev: float, Nresample: int, Ndata: int | None = None,
                        tag: str | None = None) -> 'Data':
        r"""
            param:
                - mean: float,      mean (location) of normal distribution
                - sdev: float,      standard deviation of normal distribution
                - Nresample: int,   Number of resamples
                - tag: str|None,    A string tag (default: None)
        """
        new: Data = Data.__new__(Data)
        new.tag = tag
        new.resample_type = "bst"
        new.Ndata = Ndata
        new.Nresample = Nresample
        new._rspl = new.get_rng().normal(mean, sdev, size=(Nresample,))
        new._mean = mean
        new._gvar = None
        new.blocksize = None

        return new

    @staticmethod
    def get_rng() -> np.random.Generator:
        return rng()

    @property
    def bootstrap_sample_ids(self) -> np.ndarray:
        if self.Ndata is None:
            raise RuntimeError(
                "Getting bootstrap sample ids requires self.Ndata which is not set.")
        _rng = rng()
        return _rng.integers(0, self.Ndata, size=(self.Nresample, self.Ndata))

    # =================================================================================================================
    # Gamma-method mode
    # =================================================================================================================

    @staticmethod
    def _inherit_gamma(new: 'Data', *operands: Any) -> 'Data':
        r"""
            Attach the merged Gamma blocks of the gvar-mode operands to new; no-op if no operand uses the Gamma method.
            param:
                - new: Data,        result of the operation (modified in place)
                - operands: Any,    operands of the operation
        """
        blocks = merge_blocks(operands)
        if blocks is not None:
            new.use_gamma = True
            new._gamma_blocks = blocks
            new.s_tau = next(op.s_tau for op in operands if isinstance(op, Data) and op.use_gamma)
        return new

    @staticmethod
    def _copy_gamma_flags(other: 'Data', new: 'Data') -> 'Data':
        r"""
            Mark new as Gamma-mode Data without primaries if other is in Gamma mode (used by the *_like factories).
            param:
                - other: Data,      source Data
                - new: Data,        created Data (modified in place)
        """
        if other.use_gamma:
            new.use_gamma = True
            new._gamma_blocks = {}
            new.s_tau = other.s_tau
        return new

    def _gamma_analysis(self, full: bool) -> GammaAnalysis:
        r"""
            Gamma-method analysis of this Data, see gamma.analyse.
            param:
                - full: bool,       full covariance (True) or variance only (False)
        """
        return analyse(self._gvar, self._gamma_blocks, self.s_tau, full)

    @property
    def tau_int(self) -> dict[str, TauInt]:
        r"""
            Gamma-method analysis per ensemble (use_gamma only): integrated autocorrelation times, windows and the
            Monte Carlo part of the error (mean_err) of every component; mean is the central value of this Data.
        """
        if not self.use_gamma:
            raise RuntimeError("Data.tau_int requires use_gamma=True")
        shape = self.shape
        out = {}
        for name, tau in self._gamma_analysis(full=False).tau.items():
            fields = {k: np.asarray(v).reshape(np.shape(v)[:-1] + shape) for k, v in tau._asdict().items()}
            fields["mean"] = np.asarray(self._mean)
            out[name] = TauInt(**fields)
        return out

    # =================================================================================================================
    # Internal checks and verification
    # =================================================================================================================

    def __check_other(self, other: 'Data | np.ndarray | Number') -> None:
        matches_flag: bool = True

        matches_flag = isinstance(other, (Data, np.ndarray, Number))
        if not matches_flag:
            raise ValueError(f"other is expected to be of type Data, np.ndarray, or Number but is: {type(other)}")

        if isinstance(other, Data):
            # Modes must match
            if self.resample_type is None and other.resample_type is not None:
                raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
            if self.resample_type is not None and other.resample_type is None:
                raise ValueError("Cannot combine resample-mode Data with gvar-mode Data")

            # For resample mode, check Nresample
            if self.resample_type is not None:
                matches_flag = self.Nresample == other.Nresample
                if not matches_flag:
                    raise ValueError(
                        f"other is expected to have same Nresample ({self.Nresample}) but has: {other.Nresample}")

        elif isinstance(other, np.ndarray):
            if self.resample_type is not None:
                matches_flag = is_broadcastable(self._rspl, other)
                if not matches_flag:
                    raise ValueError(
                        f"other is expected to have broadcastable shape ({self._rspl.shape}) but has: {other.shape}")

        elif isinstance(other, Number):
            pass

    # =================================================================================================================
    # Arithmetic overloads
    # =================================================================================================================

    def __add__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(self._gvar + other._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(self._gvar + other, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl + other._rspl,
                mean=self._mean + other._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl + other,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.add, new._rspl, *(self, other))
            return new
        raise NotImplementedError

    def __radd__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(other._gvar + self._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(other + self._gvar, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other._rspl + self._rspl,
                mean=other._mean + self._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other + self._rspl,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.add, new._rspl, *(other, self))
            return new
        raise NotImplementedError

    def __iadd__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                self._gvar = self._gvar + other._gvar
            elif isinstance(other, (np.ndarray, Number)):
                self._gvar = self._gvar + other
            else:
                raise NotImplementedError
            self._mean = gv.mean(self._gvar)
            return Data._inherit_gamma(self, self, other)

        self.__check_other(other)
        if isinstance(other, Data):
            self._rspl += other._rspl
            self._mean += other._mean
        elif isinstance(other, (np.ndarray, Number)):
            mean_before = self._mean
            self._rspl += other
            self._mean = _plugin_mean(operator.add, self._rspl, mean_before, other)
        else:
            raise NotImplementedError
        return self

    def __sub__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(self._gvar - other._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(self._gvar - other, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl - other._rspl,
                mean=self._mean - other._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl - other,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.sub, new._rspl, *(self, other))
            return new
        raise NotImplementedError

    def __rsub__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(other._gvar - self._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(other - self._gvar, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other._rspl - self._rspl,
                mean=other._mean - self._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other - self._rspl,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.sub, new._rspl, *(other, self))
            return new
        raise NotImplementedError

    def __isub__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                self._gvar = self._gvar - other._gvar
            elif isinstance(other, (np.ndarray, Number)):
                self._gvar = self._gvar - other
            else:
                raise NotImplementedError
            self._mean = gv.mean(self._gvar)
            return Data._inherit_gamma(self, self, other)

        self.__check_other(other)
        if isinstance(other, Data):
            self._rspl -= other._rspl
            self._mean -= other._mean
        elif isinstance(other, (np.ndarray, Number)):
            mean_before = self._mean
            self._rspl -= other
            self._mean = _plugin_mean(operator.sub, self._rspl, mean_before, other)
        else:
            raise NotImplementedError
        return self

    def __mul__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(self._gvar * other._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(self._gvar * other, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl * other._rspl,
                mean=self._mean * other._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl * other,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.mul, new._rspl, *(self, other))
            return new
        raise NotImplementedError

    def __rmul__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(other._gvar * self._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(other * self._gvar, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other._rspl * self._rspl,
                mean=other._mean * self._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other * self._rspl,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.mul, new._rspl, *(other, self))
            return new
        raise NotImplementedError

    def __imul__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                self._gvar = self._gvar * other._gvar
            elif isinstance(other, (np.ndarray, Number)):
                self._gvar = self._gvar * other
            else:
                raise NotImplementedError
            self._mean = gv.mean(self._gvar)
            return Data._inherit_gamma(self, self, other)

        self.__check_other(other)
        if isinstance(other, Data):
            self._rspl *= other._rspl
            self._mean *= other._mean
        elif isinstance(other, (np.ndarray, Number)):
            mean_before = self._mean
            self._rspl *= other
            self._mean = _plugin_mean(operator.mul, self._rspl, mean_before, other)
        else:
            raise NotImplementedError
        return self

    def __truediv__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(self._gvar / other._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(self._gvar / other, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl / other._rspl,
                mean=self._mean / other._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl / other,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.truediv, new._rspl, *(self, other))
            return new
        raise NotImplementedError

    def __rtruediv__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(other._gvar / self._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(other / self._gvar, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other._rspl / self._rspl,
                mean=other._mean / self._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=other / self._rspl,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.truediv, new._rspl, *(other, self))
            return new
        raise NotImplementedError

    def __itruediv__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                self._gvar = self._gvar / other._gvar
            elif isinstance(other, (np.ndarray, Number)):
                self._gvar = self._gvar / other
            else:
                raise NotImplementedError
            self._mean = gv.mean(self._gvar)
            return Data._inherit_gamma(self, self, other)

        self.__check_other(other)
        if isinstance(other, Data):
            self._rspl /= other._rspl
            self._mean /= other._mean
        elif isinstance(other, (np.ndarray, Number)):
            mean_before = self._mean
            self._rspl /= other
            self._mean = _plugin_mean(operator.truediv, self._rspl, mean_before, other)
        else:
            raise NotImplementedError
        return self

    def __pow__(self, other: 'Data | np.ndarray | Number') -> 'Data':
        if self.resample_type is None:
            if isinstance(other, Data):
                if other.resample_type is not None:
                    raise ValueError("Cannot combine gvar-mode Data with resample-mode Data")
                return Data._inherit_gamma(Data.import_gvar(self._gvar ** other._gvar, Ndata=self.Ndata), self, other)
            elif isinstance(other, (np.ndarray, Number)):
                return Data._inherit_gamma(Data.import_gvar(self._gvar ** other, Ndata=self.Ndata), self, other)
            raise NotImplementedError

        self.__check_other(other)
        if isinstance(other, Data):
            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl ** other._rspl,
                mean=self._mean ** other._mean,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        elif isinstance(other, (np.ndarray, Number)):
            new = Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl ** other,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
            new._mean = _plugin_mean(operator.pow, new._rspl, *(self, other))
            return new
        raise NotImplementedError

    def __neg__(self) -> 'Data':
        if self.resample_type is None:
            return Data._inherit_gamma(Data.import_gvar(-self._gvar, Ndata=self.Ndata), self)

        return Data.import_resamples(
            resample_type=self.resample_type,
            rspl=-self._rspl,
            mean=-self._mean,
            rwf_rspl=self._rwf_rspl,
            Ndata=self.Ndata,
            Nresample=self.Nresample,
        )

    # =================================================================================================================
    # Comparison overloads
    # In gvar mode comparisons act on the mean value only (no distribution available).
    # =================================================================================================================

    def __lt__(self, other: 'Data | np.ndarray | Real') -> np.ndarray:
        if self.resample_type is None:
            other_val = other.mean if isinstance(other, Data) else other
            return self.mean < other_val

        self.__check_other(other)
        if isinstance(other, Data):
            return self._rspl < other._rspl
        elif isinstance(other, (np.ndarray, Real)):
            return self._rspl < other
        raise NotImplementedError

    def __le__(self, other: 'Data | np.ndarray | Real') -> np.ndarray:
        if self.resample_type is None:
            other_val = other.mean if isinstance(other, Data) else other
            return self.mean <= other_val

        self.__check_other(other)
        if isinstance(other, Data):
            return self._rspl <= other._rspl
        elif isinstance(other, (np.ndarray, Real)):
            return self._rspl <= other
        raise NotImplementedError

    def __gt__(self, other: 'Data | np.ndarray | Real') -> np.ndarray:
        if self.resample_type is None:
            other_val = other.mean if isinstance(other, Data) else other
            return self.mean > other_val

        self.__check_other(other)
        if isinstance(other, Data):
            return self._rspl > other._rspl
        elif isinstance(other, (np.ndarray, Real)):
            return self._rspl > other
        raise NotImplementedError

    def __ge__(self, other: 'Data | np.ndarray | Real') -> np.ndarray:
        if self.resample_type is None:
            other_val = other.mean if isinstance(other, Data) else other
            return self.mean >= other_val

        self.__check_other(other)
        if isinstance(other, Data):
            return self._rspl >= other._rspl
        elif isinstance(other, (np.ndarray, Real)):
            return self._rspl >= other
        raise NotImplementedError

    # =================================================================================================================
    # Complex Numbers
    # =================================================================================================================

    @property
    def real(self) -> 'Data':
        if self.resample_type is None:
            raise RuntimeError("Complex Data without resmaple not implemented")

        return Data.import_resamples(
            resample_type=self.resample_type,
            rspl=np.real(self._rspl),
            mean=np.real(self._mean),
            rwf_rspl=self._rwf_rspl,
            Ndata=self.Ndata,
            Nresample=self.Nresample,
            locked_mean = self.locked_mean
        )

    @property
    def imag(self) -> 'Data':
        if self.resample_type is None:
            raise RuntimeError("Complex Data without resmaple not implemented")

        return Data.import_resamples(
            resample_type=self.resample_type,
            rspl=np.imag(self._rspl),
            mean=np.imag(self._mean),
            rwf_rspl=self._rwf_rspl,
            Ndata=self.Ndata,
            Nresample=self.Nresample,
            locked_mean = self.locked_mean

        )

    # =================================================================================================================
    # Statistics
    # =================================================================================================================

    @property
    def rspl(self) -> np.ndarray:
        if self.resample_type is None:
            raise RuntimeError(
                "Data in gvar mode (resample_type=None) has no resamples. "
                "Access the underlying gvar objects via .gvar() instead.")
        if hasattr(self, "_rspl") and self._rspl is not None:
            return self._rspl
        raise RuntimeError("Data._rspl is not set.")

    @property
    def mean(self) -> np.ndarray | Number:
        return self._mean

    @mean.setter
    def mean(self, value: np.ndarray | Number) -> None:
        if hasattr(self, "_mean"):
            if isinstance(self._mean, np.ndarray) and isinstance(value, np.ndarray):
                if self._mean.shape != value.shape:
                    raise ValueError("Replacing mean with array requires same shape")
                self._mean = value
            elif isinstance(self._mean, type(None)) and isinstance(value, np.ndarray):
                self._mean = value
            elif isinstance(self._mean, np.ndarray) and isinstance(value, Number):
                raise ValueError("Replacing mean (array) with value (number) is prohibited")
            elif isinstance(value, np.ndarray) and isinstance(self._mean, Number):
                raise ValueError("Replacing mean (number) with value (array) is prohibited")
            elif isinstance(self._mean, (Number, type(None))) and isinstance(value, Number):
                self._mean = value
            else:
                raise ValueError(f"Replacing mean ({type(self._mean)}) with value ({type(value)}) is prohibited")
        else:
            if isinstance(value, np.ndarray):
                if self._rspl.shape[1:] != value.shape:
                    raise ValueError("Setting mean with array requires matching shape with resamples")
                self._mean = value
            elif isinstance(value, Number):
                if self._rspl.ndim != 1:
                    raise ValueError("Setting mean with array requires matching shape with resamples")
                self._mean = value
            else:
                raise ValueError(f"Setting mean with value ({type(value)}) is prohibited")

        if self.use_gamma:
            self._gvar = self._gvar + (np.asarray(self._mean, dtype=np.float64) - gv.mean(self._gvar))
        elif self.resample_type is None:
            self._gvar = gv.gvar(self._mean, self.serr)

    @property
    def nan_resamples(self) -> np.ndarray:
        r"""
            Indices of the resamples with at least one nan (e.g. failed resample fits); empty in gvar mode.
        """
        if self.resample_type is None:
            return np.empty(0, dtype=int)
        return np.flatnonzero(np.isnan(self._rspl).reshape(self._rspl.shape[0], -1).any(axis=1))

    @property
    def nan_free(self) -> bool:
        r"""
            False if at least one nan is stored in the central value or the resamples. Evaluated on access since the
            resamples can be modified in place through .rspl.
        """
        if self._mean is not None and np.any(np.isnan(self._mean)):
            return False
        return self.nan_resamples.size == 0

    @property
    def nanmean(self) -> np.ndarray | Number:
        return np.nanmean(self._rspl, axis=0)

    @property
    def serr(self) -> np.ndarray | Number:
        if self.use_gamma:
            serr = np.sqrt(self._gamma_analysis(full=False).cov).reshape(self.shape)
            return float(serr) if serr.ndim == 0 else serr
        if self.resample_type is None:
            return gv.sdev(self._gvar)

        if self.resample_type == 'jkn':
            self._serr = np.sqrt(self.Nresample - 1) * np.std(self._rspl, axis=0)
        elif self.resample_type == 'bst':
            self._serr = np.std(self._rspl, axis=0, ddof=1)
        else:
            raise NotImplementedError(f"serr not implemented for resample_type={self.resample_type}")
        return self._serr

    @property
    def nanserr(self) -> np.ndarray | Number:
        if self.resample_type == 'jkn':
            n = np.count_nonzero(~np.isnan(self._rspl), axis=0)
            return np.sqrt(n - 1) * np.nanstd(self._rspl, axis=0)
        elif self.resample_type == 'bst':
            return np.nanstd(self._rspl, axis=0, ddof=1)
        else:
            raise NotImplementedError(f"serr not implemented for resample_type={self.resample_type}")

    @property
    def cov(self) -> np.ndarray:
        if self.resample_type is None:
            if not isinstance(self._gvar, np.ndarray) or self._gvar.ndim != 1:
                raise RuntimeError(
                    "Covariance requires a 1D array of gvar objects, "
                    f"but _gvar has type {type(self._gvar)} / shape {getattr(self._gvar, 'shape', '(scalar)')}.")
            if self.use_gamma:
                return self._gamma_analysis(full=True).cov
            cov_mat = gv.evalcov(self._gvar)
            # Check for actual cross-covariance (off-diagonal entries)
            # off_diag = cov_mat - np.diag(np.diag(cov_mat))
            # if not np.any(off_diag):
            #     raise RuntimeError(
            #         "gvar objects carry no cross-covariance information (all off-diagonal elements are zero). "
            #         "Operations that build correlations (e.g. combining correlated Data) will populate the "
            #         "off-diagonal. Use .serr for individual standard deviations.")
            return cov_mat

        if len(self._rspl.shape) != 2:
            raise RuntimeError(
                f"Covariance estimation is only implemented for Data of shape (N, Nobs), "
                f"with N being the number of resamples, but is: {self._rspl.shape}")

        if self.resample_type == 'jkn':
            self._cov = (self.Nresample - 1) * np.cov(self._rspl, rowvar=False, bias=True)
        elif self.resample_type == 'bst':
            self._cov = np.cov(self._rspl, rowvar=False, bias=False)
        else:
            raise NotImplementedError
        return self._cov

    @property
    def nancov(self) -> np.ndarray:
        r"""
            Covariance from the resamples without any nan; identical to cov if there are none or in gvar mode.
        """
        bad = self.nan_resamples
        if bad.size == 0:
            return self.cov
        return Data.import_resamples(self.resample_type, np.delete(self._rspl, bad, axis=0), mean=self._mean).cov

    def cov_uncertainty(self) -> np.ndarray:
        if self.resample_type is None:
            raise NotImplementedError("cov_uncertainty is not implemented for gvar mode.")
        if len(self._rspl.shape) != 2:
            raise RuntimeError(
                f"Correlation estimation is only implemented for Data of shape (N, Nobs), "
                f"but is: {self._rspl.shape}")
        cov_per_bst: np.ndarray = Data.bootstrap(
            self._rspl, Nresample=self.Nbst_inner, method=lambda x: np.cov(x, rowvar=False)
        )
        return np.std(cov_per_bst, axis=0, ddof=1)

    @property
    def cor(self) -> np.ndarray:
        if self.resample_type is None:
            if not isinstance(self._gvar, np.ndarray) or self._gvar.ndim != 1:
                raise RuntimeError(
                    "Correlation requires a 1D array of gvar objects.")
            if self.use_gamma:
                cov_mat = self.cov
                with np.errstate(invalid="ignore", divide="ignore"):
                    return cov_mat / np.outer(np.sqrt(np.diag(cov_mat)), np.sqrt(np.diag(cov_mat)))
            cov_mat = gv.evalcov(self._gvar)
            off_diag = cov_mat - np.diag(np.diag(cov_mat))
            if not np.any(off_diag):
                raise RuntimeError(
                    "gvar objects carry no cross-covariance information; correlation matrix is trivially diagonal.")
            sdev = gv.sdev(self._gvar)
            outer = np.outer(sdev, sdev)
            return cov_mat / outer

        if len(self._rspl.shape) != 2:
            raise RuntimeError(
                f"Correlation estimation is only implemented for Data of shape (N, Nobs), "
                f"but is: {self._rspl.shape}")
        self._cor = np.corrcoef(self._rspl, rowvar=False)
        return self._cor

    def cor_uncertainty(self) -> np.ndarray:
        if self.resample_type is None:
            raise NotImplementedError("cor_uncertainty is not implemented for gvar mode.")
        if len(self._rspl.shape) != 2:
            raise RuntimeError(
                f"Correlation estimation is only implemented for Data of shape (N, Nobs), "
                f"but is: {self._rspl.shape}")
        cor_per_bst: np.ndarray = Data.bootstrap(
            self._rspl, Nresample=self.Nbst_inner, method=lambda x: np.corrcoef(x, rowvar=False)
        )
        return np.std(cor_per_bst, axis=0, ddof=1)

    @property
    def resample_serr(self) -> np.ndarray | Number:
        return self.serr

    @property
    def resample_cov(self) -> np.ndarray | Number:
        return self.cov

    @property
    def StN(self) -> np.ndarray | Number:
        mean_val = self.mean
        serr_val = self.serr

        if isinstance(mean_val, Number) or isinstance(serr_val, Number):
            if serr_val == 0:
                self._StN: np.ndarray | Number = np.inf
            else:
                self._StN = np.abs(mean_val) / serr_val
        else:
            if np.any(serr_val == 0):
                self._StN = np.full_like(mean_val, np.inf)
                mask = serr_val != 0
                self._StN[mask] = np.abs(mean_val[mask]) / serr_val[mask]
            else:
                self._StN = np.abs(mean_val) / serr_val

        return self._StN

    @property
    def serr_normal_approx(self):
        if self.resample_type is None:
            raise NotImplementedError("serr_normal_approx is not implemented for gvar mode.")
        median_data: np.ndarray = np.median(self._rspl, axis=0)
        abs_dev: np.ndarray = np.abs(self._rspl - median_data)
        median_abs_dev: np.ndarray = np.median(abs_dev, axis=0)
        if self.resample_type == "jkn":
            serr: np.ndarray = (median_abs_dev * 1.48260221850560186054) * np.sqrt(self.Nresample - 1)
        else:
            serr: np.ndarray = (median_abs_dev * 1.48260221850560186054)
        return serr

    def get_dist_data(self) -> np.ndarray:
        if self.resample_type is None:
            raise NotImplementedError(
                "get_dist_data is not implemented for gvar mode. "
                "Use .gvar() to obtain the gvar objects.")
        if self.resample_type == "bst":
            return self._rspl
        elif self.resample_type == "jkn":
            return (self._rspl - self.mean) * np.sqrt(self.Ndata - 1) + self.mean
        raise NotImplementedError

    def delayed_binning(self, binsize:int) -> "Data":
        r"""
           Execute delayed binning on jackknifed data

            let i = 0,1,..., N/bin_size be the leave-m-out jackknifes (bins B_i = [i*bin_size, (i+1)*bin_size))
            that will be reconstructed from the single-elimination jackknifes x[k], k = 0,1,...,N-1.
            Then the reconstructed jackknifes are

            x_del[i] = mu + \sum_{k \in B_i} c_k^{(B_i)} ( x[k] - mu ),

            c_k^{(B)} = (W - w_k) / (W - W_B),

            with reweighting factors w_k, W = \sum_k w_k and W_B = \sum_{k\in B} w_k. This is exact for primary
            observables and holds up to O(1/((N-1)(N-m))) for derived quantities (Spiegel, PhD thesis, App. A.4,
            generalised to reweighting). The coefficients are computed from the jackknifed reweighting factors
            w^{(k)} = (W - w_k)/(N-1) stored in _rwf_rspl. Without reweighting (w_k = 1) they reduce to
            c_k = (N-1)/(N-bin_size).

            mu is the full-sample estimate, the stored mean (the reweighted direct average for primary
            observables). Data deserialized from files written before the mean was stored as the direct
            average carry the mean over the resamples instead, which differs from it by O(1/N^2) with
            reweighting.

            Configurations beyond the last full bin (N % bin_size) are dropped. If reweighting factors are
            present, the binned jackknife of the reweighting factors, (W - W_B)/(N - bin_size), is attached.

            Parameters
            ----------

            binsize: int
                Target bin size that will be reconstructed from the data

        """
        if self.resample_type != "jkn":
            raise RuntimeError(f"Delayed binning only possible with jackknife but data is {self}")

        N: int = self.Nresample
        Nbin: int = N // binsize

        delayed_data: Data = Data.zeros(
            resample_type = "jkn",
            shape         = self.shape if len(self.shape) > 0 else None,
            Ndata         = self.Ndata,
            Nresample     = Nbin,
            tag           = self.tag,
            locked_mean   = self.locked_mean
        )

        rwf_rspl: np.ndarray = self._rwf_rspl if self._rwf_rspl is not None else np.ones(N)

        mu = self.mean

        W_minus_w: np.ndarray = (N - 1) * rwf_rspl    # W - w_k
        W: float = N * np.mean(rwf_rspl)

        W_minus_WB: np.ndarray = np.zeros(Nbin)
        for i in range(Nbin):
            B = slice(i * binsize, (i + 1) * binsize)
            W_minus_WB[i] = np.sum(W_minus_w[B]) - (binsize - 1) * W
            coeff = W_minus_w[B] / W_minus_WB[i]
            delayed_data.rspl[i, ...] = mu + np.tensordot(coeff, self.rspl[B, ...] - mu, axes=(0, 0))
        delayed_data.mean = mu

        if self._rwf_rspl is not None:
            delayed_data._rwf_rspl = W_minus_WB / (N - binsize)

        return delayed_data

    # =================================================================================================================
    # Representations
    # =================================================================================================================

    def __repr__(self):
        s: str = "Data"

        if self.tag is not None:
            s += f"({self.tag})"

        if self.use_gamma:
            s += "[gamma"
        elif self.resample_type is None:
            s += "[gvar"
        else:
            s += f"[{self.resample_type}"

        if self.locked_mean:
            s += "-locked mean"

        if self.resample_type is None:
            # gvar mode: _rspl is intentionally None, not "unset"
            g = self._gvar
            if g is None:
                s += ", unset"
            elif isinstance(g, np.ndarray):
                s += f", shape={g.shape}"
            else:
                s += ", scalar"
        else:
            if self._rspl is None or self.Nresample is None:
                s += ", unset"
            else:
                s += f", Nresample={self.Nresample}"
                if self.shape:
                    s += f", shape={self.shape}"

        s += "]"
        return s

    def gvar(self, correlated: bool = False) -> Any:
        """
        Return the underlying gvar objects.

        In gvar mode returns self._gvar directly (correlations intact).
        In resample mode constructs gvar objects from the estimated mean and error/covariance.

        param:
            - correlated: bool,  if True (resample mode only) include the full covariance matrix (default: False)
        """
        if self.use_gamma:
            if correlated and self.ndim == 1:
                return gv.gvar(self.mean, self.cov)
            return gv.gvar(self.mean, self.serr)

        if self.resample_type is None:
            return self._gvar

        if correlated:
            return gv.gvar(self.mean, self.cov)
        else:
            return gv.gvar(self.mean, self.serr)

    def to_dict(self) -> dict[str, np.ndarray | Number]:
        return {
            "est": self.mean,
            "err": self.serr,
            "res": None if self.resample_type is None else self.rspl,
        }

    # =================================================================================================================
    # hdf5 (de-)serialization
    # =================================================================================================================

    def serialize(self, h5f: h5.Group, node: str | None = None) -> None:
        if node is None:
            grp = h5f
        else:
            grp = h5f.create_group(node)

        if self.use_gamma:
            grp.create_dataset("mode", data="gamma")
            grp.create_dataset("mean", data=self._mean)
            grp.create_dataset("s_tau", data=self.s_tau)
            gamma_save(grp, self._gvar, self._gamma_blocks)
        elif self.resample_type is None:
            # gvar mode: use gv.dumps to preserve all correlations
            grp.create_dataset("mode", data="gvar")
            grp.create_dataset("mean", data=self._mean)
            grp.create_dataset("gvar", data=np.bytes_(gv.dumps(self._gvar)))
        else:
            grp.create_dataset("mode", data="resample")
            grp.create_dataset("resample_type", data=self.resample_type)
            grp.create_dataset("mean", data=self._mean)
            grp.create_dataset("resamples", data=self._rspl)
            grp.create_dataset("Nresample", data=self.Nresample)
            if self._rwf_rspl is not None:
                grp.create_dataset("rwf_resamples", data=self._rwf_rspl)

        if self.Ndata is not None:
            grp.create_dataset("Ndata", data=self.Ndata)
        if self.blocksize is not None:
            grp.create_dataset("blocksize", data=self.blocksize)
        if self.tag is not None:
            grp.create_dataset("tag", data=self.tag)
        if self.Nbst_inner != Data.Nbst_inner:
            grp.create_dataset("Nbst_inner", data=self.Nbst_inner)


        grp.create_dataset("locked_mean", data = self.locked_mean)

    @staticmethod
    def deserialize(h5f: h5.Group, node: str | None = None) -> 'Data':
        if node is None:
            grp = h5f
        else:
            grp = h5f[node]

        new: Data = Data.__new__(Data)

        if "blocksize" in grp:
            new.blocksize = grp["blocksize"][()]
        else:
            new.blocksize = None

        if "locked_mean" in grp:
            new.locked_mean = grp["locked_mean"][()]
        else:
            new.locked_mean = False

        # allow backwards compatibility:
        if "mode" in grp:
            mode = grp["mode"][()].decode('utf-8') if isinstance(grp["mode"][()], bytes) else grp["mode"][()]
        else:
            mode = "resample"

        if mode == "gamma":
            new.resample_type = None
            new._rspl = None
            new._rwf_rspl = None
            new.Nresample = None
            new.use_gamma = True
            new.s_tau = float(grp["s_tau"][()])
            new._gvar, new._gamma_blocks = gamma_load(grp)
            new._mean = grp["mean"][()]
        elif mode == "gvar":
            new.resample_type = None
            new._rspl = None
            new._rwf_rspl = None
            new.Nresample = None
            new._mean = grp["mean"][()]
            gvar_bytes = grp["gvar"][()]
            new._gvar = gv.loads(bytes(gvar_bytes))
            new._mean = gv.mean(new._gvar)
        else:
            new.resample_type = grp["resample_type"][()].decode('utf-8')
            new._mean = grp["mean"][()]
            new._rspl = grp["resamples"][()]
            new.Nresample = grp["Nresample"][()]
            new._gvar = None
            if "rwf_resamples" in grp:
                new._rwf_rspl = grp["rwf_resamples"][()]
            else:
                new._rwf_rspl = None

        new.Ndata = grp["Ndata"][()] if "Ndata" in grp else None
        new.tag = grp["tag"][()].decode('utf-8') if "tag" in grp else None
        new.Nbst_inner = grp["Nbst_inner"][()] if "Nbst_inner" in grp else Data.Nbst_inner

        return new

    # =================================================================================================================
    # Interoperability with numpy
    # =================================================================================================================

    def __getitem__(self, idx: Any) -> 'Data | np.ndarray | Number':
        if self.resample_type is None:
            # Index into the gvar array
            if isinstance(self._gvar, np.ndarray):
                if isinstance(idx, tuple):
                    result_gvar = self._gvar[*idx]
                else:
                    result_gvar = self._gvar[idx]
            else:
                raise IndexError("Cannot index scalar gvar Data")
            return Data._inherit_gamma(Data.import_gvar(result_gvar, Ndata=self.Ndata), self)

        if isinstance(idx, tuple):
            if (any((item is None) for item in idx)) and not isinstance(self._mean, np.ndarray) and hasattr(self,
                                                                                                             "_mean"):
                mean_tmp = np.asarray(self._mean)[*idx]
            elif hasattr(self, "_mean"):
                mean_tmp = self._mean[*idx]
            else:
                mean_tmp = None

            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl[:, *idx],
                mean=mean_tmp,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )
        else:
            if (idx is None or np.newaxis == idx) and not isinstance(self._mean, np.ndarray) and hasattr(self, "_mean"):
                mean_tmp = np.asarray([self._mean])
            elif hasattr(self, "_mean"):
                mean_tmp = self._mean[idx]
            else:
                mean_tmp = None

            return Data.import_resamples(
                resample_type=self.resample_type,
                rspl=self._rspl[:, idx],
                mean=mean_tmp,
                rwf_rspl=self._rwf_rspl,
                Ndata=self.Ndata,
                Nresample=self.Nresample,
            )

    def __setitem__(self, idx: Any, value: 'Data | np.ndarray | Number') -> None:
        if self.resample_type is None:
            if not isinstance(self._gvar, np.ndarray):
                raise ValueError("Cannot set items on scalar gvar Data")
            if isinstance(value, Data):
                if value.resample_type is not None:
                    raise ValueError("Cannot mix gvar mode with resample mode")
                if isinstance(idx, tuple):
                    self._gvar[*idx] = value._gvar
                else:
                    self._gvar[idx] = value._gvar
            elif isinstance(value, (np.ndarray, Number)):
                # Assign as exact values (zero uncertainty)
                if isinstance(idx, tuple):
                    self._gvar[*idx] = gv.gvar(value, np.zeros_like(np.asarray(value, dtype=float)))
                else:
                    self._gvar[idx] = gv.gvar(value, np.zeros_like(np.asarray(value, dtype=float)))
            else:
                raise ValueError(f"Setting requires Data, np.ndarray, or Number but is: {type(value)}")

            self._mean = gv.mean(self._gvar)
            Data._inherit_gamma(self, self, value)
            return

        if isinstance(value, Data):
            if self.Nresample != value.Nresample:
                raise ValueError(
                    f"Setting requires Data with same Nresample: {self.Nresample=} != {value.Nresample=}")
            if self.resample_type != value.resample_type:
                raise ValueError(
                    f"Setting requires same resample type: self({self.resample_type}) != value({value.resample_type})")

            if isinstance(idx, tuple):
                self._rspl[:, *idx] = value._rspl
                self._mean[*idx] = value.mean
            else:
                self._rspl[:, idx] = value._rspl
                self._mean[idx] = value.mean

        elif isinstance(value, (np.ndarray, Number)):
            if isinstance(idx, tuple):
                self._rspl[:, *idx] = value
                sub = self._rspl[:, *idx]
            else:
                self._rspl[:, idx] = value
                sub = self._rspl[:, idx]

            if not isinstance(self._mean, np.ndarray):
                self._mean = np.mean(self._rspl, axis=0)
            else:
                value_arr = np.asarray(value)
                has_resample_axis = value_arr.ndim == sub.ndim and value_arr.shape[0] == self.Nresample
                central = np.mean(value_arr, axis=0) if has_resample_axis else value
                if isinstance(idx, tuple):
                    self._mean[*idx] = central
                else:
                    self._mean[idx] = central
        else:
            raise ValueError(f"Setting requires Data, np.ndarray, or Number but is: {type(value)}")

    def reshape(self, shape, *args, **kwargs):
        if self.resample_type is None:
            if isinstance(self._gvar, np.ndarray):
                self._gvar = self._gvar.reshape(shape, *args, **kwargs)
            else:
                raise ValueError("Cannot reshape scalar Data")
            self._mean = gv.mean(self._gvar)
            return

        self._rspl = self._rspl.reshape((self.Nresample, *shape), *args, **kwargs)
        self._mean = self._mean.reshape((*shape,), *args, **kwargs)

    @property
    def shape(self) -> tuple[int, ...]:
        if self.resample_type is None:
            if isinstance(self._gvar, np.ndarray):
                return self._gvar.shape
            return tuple()

        if isinstance(self.mean, np.ndarray):
            return self.mean.shape
        return tuple()

    @property
    def ndim(self) -> int:
        if self.resample_type is None:
            if isinstance(self._gvar, np.ndarray):
                return self._gvar.ndim
            return 0
        return self.mean.ndim

    def __array__(self, copy=None, dtype=None):
        if self.resample_type is None:
            # Return an object array of gvar elements; numpy ufuncs will dispatch to gvar's own __array_ufunc__
            arr = np.asarray(self._gvar)
            if dtype is not None:
                return arr.astype(dtype)
            if copy:
                return arr.copy()
            return arr

        if dtype or copy:
            return np.asarray(self._rspl, copy=copy, dtype=dtype)
        return self._rspl

    def __array_ufunc__(self, ufunc, method, *inputs: tuple['Data | np.ndarray'], **kwargs: dict[str, Any]) -> Any:
        # Handle numpy ufuncs to preserve Data type
        if method != '__call__':
            raise NotImplementedError

        data_inputs = [inp for inp in inputs if isinstance(inp, Data)]

        # ---- gvar mode ----
        if any(inp.resample_type is None for inp in data_inputs):
            if not all(inp.resample_type is None for inp in data_inputs):
                raise RuntimeError("Cannot mix gvar-mode and resample-mode Data in a ufunc")

            # Extract _gvar arrays; gvar handles error propagation natively via its own __array_ufunc__
            args = [inp._gvar if isinstance(inp, Data) else inp for inp in inputs]
            result = ufunc(*args, **kwargs)

            ndata = next((inp.Ndata for inp in data_inputs if inp.Ndata is not None), None)
            if isinstance(result, np.ndarray) or hasattr(result, 'sdev'):
                return Data._inherit_gamma(Data.import_gvar(result, Ndata=ndata), *data_inputs)
            return result

        # ---- resample mode ----
        resample_types: np.ndarray = np.unique([inp.resample_type for inp in data_inputs])
        Nresamples: np.ndarray = np.unique([inp.Nresample for inp in data_inputs])
        Ndatas: np.ndarray = np.unique([inp.Ndata for inp in data_inputs if inp.Ndata is not None])
        rwf_candidates = [inp._rwf_rspl for inp in data_inputs if inp._rwf_rspl is not None]

        if len(resample_types) != 1:
            raise RuntimeError(f"All resample_types must be the same, but found: {resample_types}")
        resample_type: str = resample_types[0]

        if len(Nresamples) != 1:
            raise RuntimeError(f"All Nresamples must be the same, but found: {Nresamples}")
        Nresample: int = Nresamples[0]

        if len(Ndatas) != 0:
            if len(Ndatas) != 1:
                raise RuntimeError(f"All Ndatas must be the same, but found: {Ndatas}")
            Ndata: int = Ndatas[0]
        else:
            Ndata = None

        if len(rwf_candidates) == 0:
            rwf_rspl = None
        else:
            # all must be identical — check pairwise against the first
            for rwf in rwf_candidates[1:]:
                if not np.array_equal(rwf, rwf_candidates[0]):
                    raise RuntimeError(
                        "Cannot combine Data objects with different rwf_rspl arrays in a ufunc")
            rwf_rspl = rwf_candidates[0]

        args = [inp._rspl if isinstance(inp, Data) else inp for inp in inputs]
        result: np.ndarray = ufunc(*args, **kwargs)

        if isinstance(result, np.ndarray):
            kwargs_mean = {k: v for k, v in kwargs.items() if k != 'out'}
            return Data.import_resamples(
                resample_type=resample_type,
                rspl=result,
                mean=_plugin_mean(lambda *a: ufunc(*a, **kwargs_mean), result, *inputs),
                # No information on _rwf_rspl provided,
                rwf_rspl=rwf_rspl,
                Ndata=Ndata,
                Nresample=Nresample,
            )
        elif isinstance(result, Data):
            return result
        raise NotImplementedError(
            f"Dispatch of numpy ufunc not successful: result is not np.ndarray but: {type(result)}")

    def __array_function__(self, func, types, args: tuple[Any, ...], kwargs: dict[str, Any]) -> 'Data | np.ndarray | Number':
        """
        Implements interoperability with a greater numpy ecosystem.
        https://numpy.org/neps/nep-0018-array-function-protocol.html
        """
        if func in HANDLED_FUNCTIONS_DATA:
            return HANDLED_FUNCTIONS_DATA[func](*args, **kwargs)
        _reject_axis(func, args, kwargs)

        if not all(issubclass(t, (np.ndarray, Data)) for t in types):
            raise NotImplementedError

        # Collect metadata while unwrapping
        resample_types: list = []
        Nresamples: list = []
        Ndatas: list = []
        gvar_modes: list = []
        gvar_data: list = []

        def unwrap(x: Any) -> Any:
            if isinstance(x, Data):
                gvar_modes.append(x.resample_type is None)
                if x.resample_type is None:
                    gvar_data.append(x)
                    return x._gvar
                else:
                    resample_types.append(x.resample_type)
                    Nresamples.append(x.Nresample)
                    Ndatas.append(x.Ndata)
                    return x._rspl
            elif isinstance(x, (tuple, list)):
                return type(x)(unwrap(i) for i in x)
            elif isinstance(x, dict):
                return {k: unwrap(v) for k, v in x.items()}
            return x

        unwrapped_args = unwrap(args)
        unwrapped_kwargs = unwrap(kwargs)

        def unwrap_mean(x: Any) -> Any:
            if isinstance(x, Data):
                return x._mean
            elif isinstance(x, (tuple, list)):
                return type(x)(unwrap_mean(i) for i in x)
            elif isinstance(x, dict):
                return {k: unwrap_mean(v) for k, v in x.items()}
            return x

        # ---- gvar mode ----
        if gvar_modes and all(gvar_modes):
            ndata = next((a.Ndata for a in args if isinstance(a, Data) and a.Ndata is not None), None)
            result = func(*unwrapped_args, **unwrapped_kwargs)
            if isinstance(result, np.ndarray) or hasattr(result, 'sdev'):
                return Data._inherit_gamma(Data.import_gvar(result, Ndata=ndata), *gvar_data)
            return result

        if len(gvar_modes) > 1 and not all(gvar_modes):
            print(gvar_modes)
            raise RuntimeError("Cannot mix gvar-mode and resample-mode Data in a numpy function")

        # ---- resample mode ----
        resample_types = list(np.unique(resample_types))
        Nresamples = list(np.unique(Nresamples))

        if len(resample_types) != 1:
            raise RuntimeError(f"All resample_types must be the same, but found: {resample_types}")
        resample_type: str = resample_types[0]

        if len(Nresamples) != 1:
            raise RuntimeError(f"All Nresamples must be the same, but found: {Nresamples}")
        Nresample: int = Nresamples[0]

        result: np.ndarray = func(*unwrapped_args, **unwrapped_kwargs)

        if isinstance(result, np.ndarray):
            return Data.import_resamples(
                resample_type=resample_type,
                rspl=result,
                mean=_plugin_mean(lambda: func(*unwrap_mean(args), **unwrap_mean(kwargs)), result),
                Nresample=Nresample,
            )
        if isinstance(result, Number):
            return result
        raise NotImplementedError(
            f"Dispatch of numpy function not successful: result is not np.ndarray but: {type(result)}")


# =====================================================================================================================
# Numpy exceptions
# These functions have a specialised behaviour.
# =====================================================================================================================

@implements(np.mean)
def mean(a: Data, axis=None, dtype=None, out=None, keepdims=_NoValue, *, where=_NoValue) -> 'Data':
    if not isinstance(a, Data):
        raise ValueError(f"a is expected to be of type Data but is: {type(a)}")

    if a.resample_type is None:
        # gvar mode: apply mean to gvar array; gvar propagates errors through np.mean
        if isinstance(a._gvar, np.ndarray):
            result = np.mean(a._gvar, axis=axis)
        else:
            result = a._gvar  # scalar

        # If we averaged away all axes the result is a gvar scalar — still wrap it
        if isinstance(result, np.ndarray) or hasattr(result, 'sdev'):
            return Data._inherit_gamma(Data.import_gvar(result, Ndata=a.Ndata), a)
        return result

    if axis is not None and not isinstance(axis, (int, tuple, list)):
        raise AttributeError(f"Couldn't hanlde axis of type {type(axis)} ({axis=}). Expecting type: int,tuple,list or None ")
    axis_rspl = _shift_axis(axis, a._rspl.ndim - 1)

    rspl_: np.ndarray = np.mean(
        a.rspl, 
        # _rspl always has the axis shifted by one due to the resample axis
        # being stored in axis=0. 
        # Here we don't want to average over resamples but rather average 
        # one of the observable axis 
        axis=axis_rspl, 
        dtype=dtype, 
        out=out,
        keepdims=keepdims, 
        where=where
    )

    mean_: np.ndarray = np.mean(
        a.mean, 
        # _rspl always has the axis shifted by one due to the resample axis
        # being stored in axis=0. 
        # Here we don't want to average over resamples but rather average 
        # one of the observable axis 
        axis=axis, 
        dtype=dtype, 
        out=out,
        keepdims=keepdims, 
        where=where       
    )

    return Data.import_resamples(
            resample_type = a.resample_type,
            rspl          = rspl_,
            mean          = mean_,
            rwf_rspl      = a._rwf_rspl,
            Ndata         = a.Ndata,
            Nresample     = a.Nresample,
            locked_mean   = a.locked_mean,
        )


def _reduce(func: Callable[..., Any], a: Data, axis: int | Sequence[int] | None = None, **kwargs: Any) -> Any:
    r"""
        Reduce data axes with a numpy function; axis refers to the shape of the data, not to the resample axis.

        param:
            - func: callable,                   numpy function with the signature func(a, axis=None, ...)
            - a: Data,                          data to reduce
            - axis: int|Sequence[int]|None,     axis of the data, None: all axes (default: None)
            - kwargs: dict,                     further arguments of func
    """
    if a.resample_type is None:
        result = func(a._gvar, axis=axis, **kwargs)
        if isinstance(result, np.ndarray) or hasattr(result, 'sdev'):
            return Data._inherit_gamma(Data.import_gvar(result, Ndata=a.Ndata), a)
        return result
    return Data.import_resamples(
        resample_type=a.resample_type,
        mean=func(a._mean, axis=axis, **kwargs),
        rspl=func(a._rspl, axis=_shift_axis(axis, a._rspl.ndim - 1), **kwargs),
        rwf_rspl=a._rwf_rspl,
        Ndata=a.Ndata,
    )


for _func in (np.sum, np.prod, np.max, np.min, np.std, np.var, np.median):
    HANDLED_FUNCTIONS_DATA[_func] = functools.partial(_reduce, _func)


def _join(func: Callable[..., Any], arrays: Sequence[Data], axis: int = 0) -> Data:
    r"""
        np.concatenate or np.stack for a sequence of Data; axis refers to the shape of the data.

        param:
            - func: callable,           np.concatenate or np.stack
            - arrays: Sequence[Data],   Data of the same mode and number of resamples
            - axis: int,                axis of the data (default: 0)
    """
    if not all(isinstance(a, Data) for a in arrays):
        raise TypeError(f"np.{func.__name__} needs Data objects only")
    first = arrays[0]
    if any((a.resample_type, a.Nresample) != (first.resample_type, first.Nresample) for a in arrays):
        raise ValueError(f"np.{func.__name__} needs Data with the same resample_type and Nresample")
    if first.resample_type is None:
        joined = Data.import_gvar(func([a._gvar for a in arrays], axis=axis), Ndata=first.Ndata)
        return Data._inherit_gamma(joined, *arrays)
    return Data.import_resamples(
        resample_type=first.resample_type,
        mean=func([a._mean for a in arrays], axis=axis),
        rspl=func([a._rspl for a in arrays], axis=_shift_axis(axis, first._rspl.ndim - 1)),
        rwf_rspl=first._rwf_rspl,
        Ndata=first.Ndata,
    )


for _func in (np.concatenate, np.stack):
    HANDLED_FUNCTIONS_DATA[_func] = functools.partial(_join, _func)
