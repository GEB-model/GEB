"""Tests for the thread-team barrier, atomics and pinning in geb.workflows.numba_thread_team."""

import os

import numba
import numpy as np
import pytest
from numba import njit, prange

from geb.geb_types import ArrayInt64
from geb.workflows.numba_thread_team import (
    _CAN_PIN,
    TEAM_PAD,
    TeamPinning,
    _core_masks,
    _get_thread_affinity,
    atomic_add_int64,
    atomic_load_int64,
    atomic_store_int64,
    barrier_wait,
    check_team_size,
    new_barrier,
    pin_team_thread,
    raise_if_aborted,
    restore_team_affinity,
    team_pinning,
    team_range,
    unpin_team_thread,
)


@njit(parallel=True)
def _count_concurrently(n_threads: int, n_adds: int) -> int:
    """Every thread adds 1 n_adds times to one counter.

    Returns:
        The final count.
    """
    counter: ArrayInt64 = np.zeros(1, dtype=np.int64)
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
    slots: ArrayInt64 = np.zeros(n_threads * TEAM_PAD, dtype=np.int64)
    errors: ArrayInt64 = np.zeros(n_threads * TEAM_PAD, dtype=np.int64)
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
    array: ArrayInt64 = np.zeros(4, dtype=np.int64)
    atomic_store_int64(array, 2, 7)
    previous: int = atomic_add_int64(array, 2, 5)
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
        barrier: ArrayInt64 = new_barrier()
        errors: ArrayInt64 = _phases(n_threads, 2000, barrier)
        raise_if_aborted(barrier)
        assert errors.sum() == 0
    finally:
        numba.set_num_threads(original)


def test_raise_if_aborted() -> None:
    """An aborted barrier raises."""
    barrier: ArrayInt64 = new_barrier()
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
            ranges: list[tuple[int, int]] = [
                _range(n, t, n_threads) for t in range(n_threads)
            ]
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


@njit(parallel=True)
def _pinned_phases(
    n_threads: int,
    pinning: TeamPinning,
    barrier: np.ndarray,
    unpin: bool,
    during: np.ndarray,
    after: np.ndarray,
) -> None:
    """Pins a team, lets every thread read its CPU mask, and unpins (or not).

    Args:
        n_threads: Number of threads of the team.
        pinning: Pinning of the call.
        barrier: Barrier state.
        unpin: Whether the threads restore their mask (False: as after an error).
        during: Receives the CPU mask of each thread while pinned.
        after: Receives the CPU mask of each thread at the end.
    """
    masks: ArrayInt64 = pinning.masks
    saved_masks: ArrayInt64 = pinning.saved_masks
    state: ArrayInt64 = pinning.state
    mask_words: int = pinning.mask_words
    for thread_id in prange(n_threads):
        pin_team_thread(masks, saved_masks, state, mask_words, thread_id)
        # all threads are in the loop at the same time: each on its own thread
        barrier_wait(barrier, n_threads)
        _get_thread_affinity(during, thread_id * mask_words, 8 * mask_words)  # ty:ignore[missing-argument, invalid-argument-type]
        if unpin:
            unpin_team_thread(masks, saved_masks, state, mask_words, thread_id)
        _get_thread_affinity(after, thread_id * mask_words, 8 * mask_words)


def _cpus(mask: np.ndarray) -> set[int]:
    """CPUs of a mask of int64 words.

    Args:
        mask: The words of the mask.

    Returns:
        The CPU numbers.
    """
    return {
        64 * word + bit
        for word, bits in enumerate(mask.view(np.uint64).tolist())
        for bit in range(64)
        if bits >> bit & 1
    }


def _pinning_or_skip(n_threads: int) -> TeamPinning:
    """Returns a pinning with masks, or skips the test where threads are not pinned.

    Args:
        n_threads: Number of threads of the team.

    Returns:
        The pinning.
    """
    if n_threads > numba.config.NUMBA_NUM_THREADS:  # ty: ignore[missing-attribute]
        pytest.skip(f"numba has fewer than {n_threads} threads")
    pinning: TeamPinning = team_pinning(n_threads)
    if pinning.masks.size == 0:
        pytest.skip(f"threads are not pinned here ({n_threads} threads)")
    return pinning


@pytest.mark.parametrize("n_threads", [2, 4])
def test_pinning_gives_each_thread_a_core_and_restores(n_threads: int) -> None:
    """In the kernel each thread has its own core; afterwards its old CPU mask."""
    pinning: TeamPinning = _pinning_or_skip(n_threads)
    main_before: set[int] = os.sched_getaffinity(0)
    during: ArrayInt64 = np.zeros_like(pinning.masks)
    after: ArrayInt64 = np.zeros_like(pinning.masks)
    original_threads: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        _pinned_phases(n_threads, pinning, new_barrier(), True, during, after)
    finally:
        numba.set_num_threads(original_threads)
        restore_team_affinity(pinning)
    assert not pinning.state.any()
    words: int = pinning.mask_words
    cores: list[set[int]] = []
    for thread_id in range(n_threads):
        row: slice = slice(thread_id * words, (thread_id + 1) * words)
        assert np.array_equal(during[row], pinning.masks[row])
        assert np.array_equal(after[row], pinning.saved_masks[row])
        assert _cpus(after[row]) >= _cpus(during[row])
        cores.append(_cpus(during[row]))
        # the CPUs of one core: the same core id for all of them
        core_ids: set[str] = {
            open(f"/sys/devices/system/cpu/cpu{cpu}/topology/core_id").read()
            for cpu in cores[-1]
        }
        assert len(core_ids) == 1
    assert all(not (cores[i] & cores[j]) for i in range(n_threads) for j in range(i)), (
        "two threads share a core"
    )
    assert os.sched_getaffinity(0) == main_before


def test_restore_team_affinity_after_a_kernel_that_did_not_unpin() -> None:
    """Threads that left the kernel pinned get their CPU mask back from Python."""
    n_threads: int = 2
    pinning: TeamPinning = _pinning_or_skip(n_threads)
    main_before: set[int] = os.sched_getaffinity(0)
    during: ArrayInt64 = np.zeros_like(pinning.masks)
    after: ArrayInt64 = np.zeros_like(pinning.masks)
    original_threads: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        _pinned_phases(n_threads, pinning, new_barrier(), False, during, after)
        thread_ids: list[int] = pinning.state[0::2].tolist()
        assert all(thread_ids) and len(set(thread_ids)) == n_threads
        words: int = pinning.mask_words
        for thread_id, os_thread in enumerate(thread_ids):
            row: slice = slice(thread_id * words, (thread_id + 1) * words)
            assert os.sched_getaffinity(os_thread) == _cpus(pinning.masks[row])
    finally:
        numba.set_num_threads(original_threads)
        restore_team_affinity(pinning)
    assert not pinning.state.any()
    for thread_id, os_thread in enumerate(thread_ids):
        row = slice(thread_id * words, (thread_id + 1) * words)
        assert os.sched_getaffinity(os_thread) == _cpus(pinning.saved_masks[row])
    assert os.sched_getaffinity(0) == main_before


def test_restore_team_affinity_warns_about_recorded_errors() -> None:
    """A failed affinity call in the kernel is reported as a warning, not swallowed."""
    pinning: TeamPinning = team_pinning(3)
    restore_team_affinity(pinning)  # nothing recorded: nothing happens
    pinning.state[2 * 1 + 1] = 2
    pinning.state[2 * 2 + 1] = 4
    with pytest.warns(RuntimeWarning, match=r"binding to a core \(threads \[1\]\)"):
        restore_team_affinity(pinning)
    assert not pinning.state.any()


def test_restore_team_affinity_tries_every_thread() -> None:
    """A thread that cannot get its mask back does not stop the others."""
    n_threads: int = 2
    pinning: TeamPinning = _pinning_or_skip(n_threads)
    original_threads: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    during: ArrayInt64 = np.zeros_like(pinning.masks)
    try:
        _pinned_phases(n_threads, pinning, new_barrier(), False, during, during.copy())
    finally:
        numba.set_num_threads(original_threads)
    thread_ids: list[int] = pinning.state[0::2].tolist()
    words: int = pinning.mask_words
    saved_second: set[int] = _cpus(pinning.saved_masks[words:])
    pinning.saved_masks[:words] = 0  # an empty mask cannot be set
    try:
        with pytest.warns(RuntimeWarning, match="left bound to their core"):
            restore_team_affinity(pinning)
        assert os.sched_getaffinity(thread_ids[1]) == saved_second
        assert not pinning.state.any()
    finally:
        os.sched_setaffinity(thread_ids[0], saved_second)


def test_no_pinning_for_a_team_of_one() -> None:
    """A team of one thread is not pinned."""
    assert team_pinning(1).masks.size == 0


@pytest.mark.skipif(not _CAN_PIN, reason="threads are pinned on Linux only")
def test_no_pinning_with_fewer_cores_than_threads() -> None:
    """Threads are pinned only when the process may use a core for each of them."""
    cpus_per_core: dict[str, list[int]] = {}
    for cpu in sorted(os.sched_getaffinity(0)):
        topology: str = f"/sys/devices/system/cpu/cpu{cpu}/topology/"
        try:
            core: str = (
                open(topology + "physical_package_id").read()
                + open(topology + "core_id").read()
            )
        except FileNotFoundError:
            pytest.skip("the core layout is not known here")
        cpus_per_core.setdefault(core, []).append(cpu)
    cores: list[list[int]] = list(cpus_per_core.values())
    if len(cores) < 2:
        pytest.skip("needs two cores")
    allowed: frozenset[int] = frozenset(cores[0] + cores[1])
    # two cores (with all their hardware threads) cannot separate three threads
    masks: ArrayInt64
    words: int
    masks, words = _core_masks(len(allowed) + 1, allowed)
    assert masks.size == 0 and words == 0
    masks, words = _core_masks(3, allowed)
    assert masks.size == 0
    # two threads get one core each, with all allowed hardware threads of the core
    masks, words = _core_masks(2, allowed)
    assert masks.size == 2 * words
    # with more cores than threads the team gets one block of whole cores
    if len(cores) >= 4:
        block: ArrayInt64
        block, _ = _core_masks(2, frozenset(sum(cores[:4], [])))
        first: int = (os.getpid() % 2) * 2
        assert _cpus(block[:words]) == set(cores[first])
        assert _cpus(block[words:]) == set(cores[first + 1])
    assert _cpus(masks[:words]) == set(cores[0])
    assert _cpus(masks[words:]) == set(cores[1])
    # the set of CPUs of the process decides, also for team_pinning
    main_before: set[int] = os.sched_getaffinity(0)
    try:
        os.sched_setaffinity(0, allowed)
        assert team_pinning(3).masks.size == 0
        assert team_pinning(2).masks.size == 2 * words
    finally:
        os.sched_setaffinity(0, main_before)
