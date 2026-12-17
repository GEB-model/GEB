"""Tests for numba_stack_array stack-allocation utilities."""

import numpy as np
import pytest
from numba import njit

from geb.workflows.numba_stack_array import stack_empty

# Array size used throughout (small, representative of typical hot-loop usage)
ARRAY_SIZE = 6
N_WARMUP = 1
N_BENCHMARK = 100_000_000


# Numba kernels must be module-level so they are compiled once and reused.
@njit(inline="never")
def _fill_and_sum_stack_1d() -> np.float64:
    """Fill a 1D stack-allocated array and return the element sum.

    Returns:
        The sum of the array elements.
    """
    arr = stack_empty(ARRAY_SIZE, np.float64)
    for i in range(ARRAY_SIZE):
        arr[i] = np.float64(i)
    total = np.float64(0.0)
    for i in range(ARRAY_SIZE):
        total += arr[i]
    return total


EXPECTED_SUM = float(sum(range(ARRAY_SIZE)))  # 0+1+2+3+4+5 = 15.0


def test_1d_sum() -> None:
    """Stack-allocated 1D array gives correct element sum."""
    assert _fill_and_sum_stack_1d() == pytest.approx(EXPECTED_SUM)


@njit(inline="never")
def _two_sizes_same_dtype(x: np.ndarray, out: np.ndarray) -> None:
    """Copy x through a 9-element and a 2-element stack array of the same dtype.

    Args:
        x: Input of at least 9 values.
        out: Output of 11 values: the 9 values, then the first two again.
    """
    large: np.ndarray = stack_empty(9, np.float32)
    small: np.ndarray = stack_empty(2, np.float32)
    for i in range(9):
        large[i] = x[i]
    small[0] = x[0]
    small[1] = x[1]
    for i in range(9):
        out[i] = large[i]
    out[9] = small[0]
    out[10] = small[1]


def test_sizes_do_not_share_one_allocation() -> None:
    """Each call keeps its own size, also when a smaller one of the same dtype follows.

    Before the fix, every stack_empty of one dtype got the size typed last, so the
    9-element array here got 2 elements and was overwritten.
    """
    x = np.arange(1, 10, dtype=np.float32)
    out = np.zeros(11, dtype=np.float32)
    _two_sizes_same_dtype(x, out)
    np.testing.assert_array_equal(out[:9], x)
    np.testing.assert_array_equal(out[9:], x[:2])
