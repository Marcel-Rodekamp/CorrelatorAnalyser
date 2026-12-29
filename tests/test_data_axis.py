"""
The axis arguments of numpy functions count the data axes of a Data, never the resample axis.

Reference: the function applied to every single resample and to the central value.
"""

from __future__ import annotations

from collections.abc import Callable

import numpy as np
import pytest

from correlatoranalyser import Data

NBST = 4
CALLS: dict[str, Callable] = {
    "sum 0": lambda d: np.sum(d, axis=0),
    "sum 1": lambda d: np.sum(d, axis=1),
    "sum positional": lambda d: np.sum(d, 1),
    "sum last": lambda d: np.sum(d, axis=-1),
    "sum first from the end": lambda d: np.sum(d, axis=-3),
    "sum two axes": lambda d: np.sum(d, axis=(0, -1)),
    "sum all": lambda d: np.sum(d),
    "sum keepdims": lambda d: np.sum(d, axis=1, keepdims=True),
    "mean 0": lambda d: np.mean(d, axis=0),
    "mean last": lambda d: np.mean(d, axis=-1),
    "mean two axes": lambda d: np.mean(d, axis=(0, -1)),
    "mean all": lambda d: np.mean(d),
    "max 0": lambda d: np.max(d, axis=0),
    "std all": lambda d: np.std(d),
    "concatenate default": lambda d: np.concatenate([d, d]),
    "concatenate last": lambda d: np.concatenate([d, d], axis=-1),
    "stack default": lambda d: np.stack([d, d]),
    "stack last": lambda d: np.stack([d, d], axis=-1),
}


@pytest.fixture
def raw() -> np.ndarray:
    """20 configurations of a (4, 4, 4) array; NBST = 4 too, so a wrong axis does not change any shape."""
    return 2.0 + np.random.default_rng(5).standard_normal((20, 4, 4, 4))


@pytest.mark.parametrize("name", CALLS)
@pytest.mark.parametrize("mode", ["bst", "jkn"])
def test_axis_counts_the_data_axes(raw: np.ndarray, name: str, mode: str) -> None:
    func = CALLS[name]
    data = Data(mode, raw, Nresample=NBST)
    result = func(data)
    np.testing.assert_allclose(result.rspl, np.array([func(r) for r in data.rspl]), rtol=1e-13)
    np.testing.assert_allclose(result.mean, func(data.mean), rtol=1e-13)


def test_other_functions_reject_an_axis(raw: np.ndarray) -> None:
    data = Data("jkn", raw)
    for call in (lambda: np.cumsum(data, axis=1), lambda: np.cumsum(data, 1), lambda: np.swapaxes(data, 0, 1)):
        with pytest.raises(NotImplementedError, match="not implemented for Data"):
            call()


def test_axis_outside_the_data_raises(raw: np.ndarray) -> None:
    for axis in (3, -4):
        for func in (np.sum, np.mean):
            with pytest.raises(np.exceptions.AxisError):
                func(Data("jkn", raw), axis=axis)
