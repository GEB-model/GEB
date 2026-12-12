"""Tests for the thread-team barrier and atomics in geb.numba_team."""

import numba
import numpy as np
import pytest
from numba import njit, prange

from geb.numba_team import (
    TEAM_PAD,
    atomic_add_int64,
    atomic_load_int64,
    atomic_store_int64,
    barrier_wait,
    check_team_size,
    new_barrier,
    raise_if_aborted,
    team_range,
)


@njit(parallel=True)
def _count_concurrently(n_threads: int, n_adds: int) -> int:
    """Every thread adds 1 n_adds times to one counter.

    Returns:
        The final count.
    """
    counter = np.zeros(1, dtype=np.int64)
    for _thread_id in prange(n_threads):
        for _add in range(n_adds):
            atomic_add_int64(counter, 0, 1)
    return atomic_load_int64(counter, 0)


@njit(parallel=True)
def _phases(n_threads: int, n_phases: int, barrier: np.ndarray) -> np.ndarray:
    """In each phase every thread writes its slot, then reads all slots of the phase.

    Without a working barrier a thread would read slots of another phase.

    Returns:
        Number of wrong reads per thread (at thread_id * TEAM_PAD).
    """
    slots = np.zeros(n_threads * TEAM_PAD, dtype=np.int64)
    errors = np.zeros(n_threads * TEAM_PAD, dtype=np.int64)
    for thread_id in prange(n_threads):
        for phase in range(n_phases):
            slots[thread_id * TEAM_PAD] = phase
            if not barrier_wait(barrier, n_threads):
                break
            for other in range(n_threads):
                if slots[other * TEAM_PAD] != phase:
                    errors[thread_id * TEAM_PAD] += 1
            if not barrier_wait(barrier, n_threads):
                break
    return errors


@njit
def _load_store() -> tuple[int, int, int]:
    array = np.zeros(4, dtype=np.int64)
    atomic_store_int64(array, 2, 7)
    previous = atomic_add_int64(array, 2, 5)
    return previous, atomic_load_int64(array, 2), atomic_load_int64(array, 1)


def test_atomics_single_thread() -> None:
    """Store, add (returns the previous value) and load."""
    assert _load_store() == (7, 12, 0)


@pytest.mark.parametrize("n_threads", [1, 2, 4])
def test_atomic_add_is_atomic(n_threads: int) -> None:
    """Concurrent atomic adds lose no increment."""
    if n_threads > numba.config.NUMBA_NUM_THREADS:  # ty: ignore[missing-attribute]
        pytest.skip(f"numba has fewer than {n_threads} threads")
    original: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        assert _count_concurrently(n_threads, 100_000) == n_threads * 100_000
    finally:
        numba.set_num_threads(original)


@pytest.mark.parametrize("n_threads", [1, 2, 4])
def test_barrier_separates_phases(n_threads: int) -> None:
    """No thread passes a barrier before all threads arrived."""
    if n_threads > numba.config.NUMBA_NUM_THREADS:  # ty: ignore[missing-attribute]
        pytest.skip(f"numba has fewer than {n_threads} threads")
    original: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        barrier = new_barrier()
        errors = _phases(n_threads, 2000, barrier)
        raise_if_aborted(barrier)
        assert errors.sum() == 0
    finally:
        numba.set_num_threads(original)


def test_raise_if_aborted() -> None:
    """An aborted barrier raises."""
    barrier = new_barrier()
    raise_if_aborted(barrier)
    barrier[2 * TEAM_PAD] = 1
    with pytest.raises(RuntimeError, match="did not reach the barrier"):
        raise_if_aborted(barrier)


@njit
def _range(n: int, thread_id: int, n_threads: int) -> tuple[int, int]:
    return team_range(n, thread_id, n_threads)


def test_team_range_covers_all_items() -> None:
    """The ranges of the threads cover range(n) without overlap."""
    for n in (0, 1, 5, 17):
        for n_threads in (1, 3, 8):
            ranges = [_range(n, t, n_threads) for t in range(n_threads)]
            assert ranges[0][0] == 0 and ranges[-1][1] == n
            for (_, end), (start, _) in zip(ranges[:-1], ranges[1:]):
                assert end == start


def test_check_team_size() -> None:
    """Team sizes that numba cannot run concurrently are refused."""
    check_team_size(1)
    check_team_size(numba.get_num_threads())
    with pytest.raises(ValueError):
        check_team_size(0)
    with pytest.raises(ValueError, match="numba.get_num_threads"):
        check_team_size(numba.get_num_threads() + 1)
