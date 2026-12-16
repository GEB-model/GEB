"""Thread teams for numba kernels: a spin barrier built from CPU atomics.

A numba ``prange`` loop starts and joins its worker threads on every call. A kernel
that runs many short phases one after the other (such as the substeps of the local
inertial routing) loses most of its time there. Such a kernel can instead give each
thread one iteration of ``prange(n_threads)`` that runs the whole loop (a thread
team) and let the threads wait for each other between the phases with
:func:`barrier_wait`.

Numba has no CPU atomics, so they are written here as LLVM intrinsics. All atomic
operations are sequentially consistent: everything a thread wrote before a barrier
is visible to all threads after it.

A team kernel needs every ``prange`` iteration on its own thread at the same time:
the number of numba threads must equal the team size, and the parallel chunk size
must be 0 (check both with :func:`check_team_size` before the call). If a member
never arrives at a barrier (an exception in one thread, or iterations that run one
after the other on one thread), the other threads stop waiting after
``MAX_WAIT_ITERATIONS``: :func:`barrier_wait` then returns False, the kernel must
leave its loop, and the caller raises with :func:`raise_if_aborted`.

Work that differs in cost between items can be shared by ranges that follow the
measured cost: each thread times its range with :func:`cycle_counter`, and one thread
moves the range bounds with :func:`rebalance_ranges` at a moment when no thread
reads the row of bounds that it writes.

The operating system may place two threads of a team on the two hardware threads of
one processor core, where each runs at about half speed while every phase waits for
the slowest thread. A kernel can give each thread its own core for the duration of
a call: :func:`team_pinning` picks the cores, each thread calls
:func:`pin_team_thread` at the start and :func:`unpin_team_thread` at the end of its
``prange`` iteration, and the caller calls :func:`restore_team_affinity` when the
kernel has returned (in a ``finally``). A thread is bound to all hardware threads of
its core that the process may use, so two teams that pick the same cores still have
a hardware thread each. When the process may use several times more cores than the
team has threads, the process id decides which block of cores is used, so that
processes started together mostly get different cores; processes that do pick the
same cores share them, where the operating system would have moved them apart.
Threads are pinned only on Linux with a C
library that has ``gettid``, when the core layout is known and when the process may
use at least as many cores as the team has threads (a Slurm job with 32 CPUs that
are 16 cores with 2 hardware threads each cannot separate 32 threads); in all other
cases :func:`team_pinning` returns no masks and nothing is changed.
"""

import ctypes
import errno
import os
import platform
from pathlib import Path
from typing import Any, NamedTuple

import numba
import numpy as np
from llvmlite import binding, ir
from numba import njit, types
from numba.core import cgutils, errors, typing as numba_typing
from numba.core.base import BaseContext
from numba.extending import intrinsic

from geb.geb_types import ArrayFloat64, ArrayInt64, TwoDArrayInt64
from geb.numba_config import NUMBA_CACHE

__all__ = [
    "TEAM_PAD",
    "TeamPinning",
    "atomic_add_int64",
    "atomic_load_int64",
    "atomic_store_int64",
    "barrier_wait",
    "check_team_size",
    "cycle_counter",
    "new_barrier",
    "new_ranges",
    "pin_team_thread",
    "raise_if_aborted",
    "rebalance_ranges",
    "restore_team_affinity",
    "team_pinning",
    "team_range",
    "unpin_team_thread",
]

# Distance in int64/float slots between values written by different threads, so that
# they do not share a cache line (16 x 8 bytes = 128 bytes, two cache lines).
TEAM_PAD: int = 16

# Slots in the barrier array.
_BARRIER_COUNT: int = 0
_BARRIER_GENERATION: int = TEAM_PAD
_BARRIER_ABORT: int = 2 * TEAM_PAD

# A waiting thread first spins with a CPU pause hint, then gives its core to other
# threads between checks, and gives up after MAX_WAIT_ITERATIONS checks (minutes).
SPIN_ITERATIONS_BEFORE_YIELD: int = 4096
MAX_WAIT_ITERATIONS: int = 1 << 28

# The yield call is resolved by name when the compiled code is loaded (also from the
# numba cache), so register the symbol before any kernel is compiled or loaded.
if platform.system() == "Windows":
    _yield_function = ctypes.windll.kernel32.SwitchToThread  # ty: ignore[missing-attribute]
else:
    _yield_function = ctypes.CDLL(None).sched_yield
binding.add_symbol(
    "geb_team_thread_yield", ctypes.cast(_yield_function, ctypes.c_void_p).value
)

_IS_X86: bool = platform.machine().lower() in ("x86_64", "amd64", "i386", "i686")

# Pinning needs the Linux calls that read and set the CPUs of one thread and that
# give the id of a thread (gettid: glibc 2.30 or later). Like the yield call they are
# resolved by name when compiled code is loaded.
_LIBC: Any = ctypes.CDLL(None, use_errno=True) if platform.system() == "Linux" else None
_CAN_PIN: bool = _LIBC is not None and all(
    hasattr(_LIBC, name)
    for name in ("sched_getaffinity", "sched_setaffinity", "gettid")
)
if _CAN_PIN:
    for _name in ("sched_getaffinity", "sched_setaffinity", "gettid"):
        binding.add_symbol(
            f"geb_team_{_name}",
            ctypes.cast(getattr(_LIBC, _name), ctypes.c_void_p).value,
        )

# Slots per thread in TeamPinning.state, and the bits of the error slot.
_PIN_STATE_SLOTS: int = 2
_PIN_STATE_THREAD: int = 0
_PIN_STATE_ERROR: int = 1
_PIN_ERROR_READ: int = 1
_PIN_ERROR_PIN: int = 2
_PIN_ERROR_RESTORE: int = 4


def _item_pointer(
    context: BaseContext, builder: Any, array_type: types.Array, array: Any, index: Any
) -> Any:
    """Returns an LLVM pointer to array[index].

    Args:
        context: Numba target context.
        builder: LLVM IR builder.
        array_type: Numba type of the array.
        array: LLVM value of the array.
        index: LLVM value of the index.

    Returns:
        Pointer to the element.
    """
    array_struct = context.make_array(array_type)(context, builder, array)
    return cgutils.get_item_pointer(context, builder, array_type, array_struct, [index])


def _check_int64_array(array: types.Type) -> None:
    """Checks that a numba type is a 1D int64 array.

    Args:
        array: Numba type of the argument.

    Raises:
        errors.TypingError: If it is not.
    """
    if not (
        isinstance(array, types.Array)
        and array.dtype == types.int64
        and array.ndim == 1
    ):
        raise errors.TypingError(f"Expected a 1D int64 array, got {array}.")


@intrinsic
def _atomic_add(
    typingctx: numba_typing.Context,
    array: types.Type,
    index: types.Type,
    value: types.Type,
) -> tuple[Any, Any]:
    """Intrinsic of :func:`atomic_add_int64`.

    Args:
        typingctx: Numba typing context (automatically passed by numba).
        array: Type of the 1D int64 array.
        index: Type of the index.
        value: Type of the value to add.

    Returns:
        The signature and code generator of the intrinsic.
    """
    _check_int64_array(array)
    signature = types.int64(array, index, value)

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        pointer = _item_pointer(context, builder, signature.args[0], args[0], args[1])
        increment = context.cast(builder, args[2], signature.args[2], types.int64)
        return builder.atomic_rmw("add", pointer, increment, "seq_cst")

    return signature, codegen


@intrinsic
def _atomic_load(
    typingctx: numba_typing.Context, array: types.Type, index: types.Type
) -> tuple[Any, Any]:
    """Intrinsic of :func:`atomic_load_int64`.

    Args:
        typingctx: Numba typing context (automatically passed by numba).
        array: Type of the 1D int64 array.
        index: Type of the index.

    Returns:
        The signature and code generator of the intrinsic.
    """
    _check_int64_array(array)
    signature = types.int64(array, index)

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        pointer = _item_pointer(context, builder, signature.args[0], args[0], args[1])
        return builder.load_atomic(pointer, "seq_cst", 8)

    return signature, codegen


@intrinsic
def _atomic_store(
    typingctx: numba_typing.Context,
    array: types.Type,
    index: types.Type,
    value: types.Type,
) -> tuple[Any, Any]:
    """Intrinsic of :func:`atomic_store_int64`.

    Args:
        typingctx: Numba typing context (automatically passed by numba).
        array: Type of the 1D int64 array.
        index: Type of the index.
        value: Type of the value to store.

    Returns:
        The signature and code generator of the intrinsic.
    """
    _check_int64_array(array)
    signature = types.void(array, index, value)

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        pointer = _item_pointer(context, builder, signature.args[0], args[0], args[1])
        stored = context.cast(builder, args[2], signature.args[2], types.int64)
        builder.store_atomic(stored, pointer, "seq_cst", 8)
        return context.get_dummy_value()

    return signature, codegen


@intrinsic
def _cpu_relax(typingctx: numba_typing.Context) -> tuple[Any, Any]:
    """Intrinsic that tells the CPU this thread is spinning (x86 pause; nothing elsewhere).

    Args:
        typingctx: Numba typing context (automatically passed by numba).

    Returns:
        The signature and code generator of the intrinsic.
    """
    signature = types.void()

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        if _IS_X86:
            function = cgutils.get_or_insert_function(
                builder.module,
                ir.FunctionType(ir.VoidType(), []),
                "llvm.x86.sse2.pause",
            )
            builder.call(function, [])
        return context.get_dummy_value()

    return signature, codegen


@intrinsic
def _thread_yield(typingctx: numba_typing.Context) -> tuple[Any, Any]:
    """Intrinsic that lets the operating system run another thread on this core.

    Args:
        typingctx: Numba typing context (automatically passed by numba).

    Returns:
        The signature and code generator of the intrinsic.
    """
    signature = types.void()

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        function = cgutils.get_or_insert_function(
            builder.module,
            ir.FunctionType(ir.IntType(32), []),
            "geb_team_thread_yield",
        )
        builder.call(function, [])
        return context.get_dummy_value()

    return signature, codegen


@intrinsic
def _cycle_counter(typingctx: numba_typing.Context) -> tuple[Any, Any]:
    """Intrinsic of :func:`cycle_counter`.

    Args:
        typingctx: Numba typing context (automatically passed by numba).

    Returns:
        The signature and code generator of the intrinsic.
    """
    signature = types.int64()

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        if _IS_X86:
            function = cgutils.get_or_insert_function(
                builder.module,
                ir.FunctionType(ir.IntType(64), []),
                "llvm.readcyclecounter",
            )
            return builder.call(function, [])
        return ir.Constant(ir.IntType(64), 0)

    return signature, codegen


def _affinity_call(
    symbol: str, context: BaseContext, builder: Any, signature: Any, args: Any
) -> Any:
    """Generates the call symbol(0, n_bytes, &array[index]) for the calling thread.

    Args:
        symbol: Registered name of sched_getaffinity or sched_setaffinity.
        context: Numba target context.
        builder: LLVM IR builder.
        signature: Numba signature of the intrinsic.
        args: LLVM values of the array, the index and the number of bytes.

    Returns:
        LLVM value of the int32 result (0 on success); 0 where threads cannot be
        pinned (the call is then never reached, see team_pinning).
    """
    if not _CAN_PIN:
        return ir.Constant(ir.IntType(32), 0)
    pointer = _item_pointer(context, builder, signature.args[0], args[0], args[1])
    function = cgutils.get_or_insert_function(
        builder.module,
        ir.FunctionType(
            ir.IntType(32),
            [ir.IntType(32), ir.IntType(64), ir.IntType(64).as_pointer()],
        ),
        symbol,
    )
    return builder.call(function, [ir.Constant(ir.IntType(32), 0), args[2], pointer])


def _check_affinity_arguments(
    array: types.Type, index: types.Type, n_bytes: types.Type
) -> None:
    """Checks the numba types of the arguments of the affinity intrinsics.

    Args:
        array: Type of the mask array.
        index: Type of the index.
        n_bytes: Type of the number of bytes.

    Raises:
        errors.TypingError: If the array is not a C-contiguous 1D int64 array or
            the other arguments are not int64.
    """
    if not (
        isinstance(array, types.Array)
        and array.dtype == types.int64
        and array.ndim == 1
        and array.layout == "C"
        and index == types.int64
        and n_bytes == types.int64
    ):
        raise errors.TypingError(
            "Expected a C-contiguous 1D int64 array and two int64, got "
            f"{array}, {index}, {n_bytes}."
        )


@intrinsic
def _get_thread_affinity(
    typingctx: numba_typing.Context,
    array: types.Type,
    index: types.Type,
    n_bytes: types.Type,
) -> tuple[Any, Any]:
    """Intrinsic that reads the CPU mask of the calling thread into array[index:].

    Args:
        typingctx: Numba typing context (automatically passed by numba).
        array: Type of the 1D int64 array that receives the mask.
        index: Type of the index of the first word of the mask.
        n_bytes: Type of the size of the mask in bytes.

    Returns:
        The signature and code generator of the intrinsic (0 on success).
    """
    _check_affinity_arguments(array, index, n_bytes)
    signature = types.int32(array, index, n_bytes)

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        return _affinity_call(
            "geb_team_sched_getaffinity", context, builder, signature, args
        )

    return signature, codegen


@intrinsic
def _set_thread_affinity(
    typingctx: numba_typing.Context,
    array: types.Type,
    index: types.Type,
    n_bytes: types.Type,
) -> tuple[Any, Any]:
    """Intrinsic that binds the calling thread to the CPUs of the mask at array[index:].

    Args:
        typingctx: Numba typing context (automatically passed by numba).
        array: Type of the 1D int64 array that holds the mask.
        index: Type of the index of the first word of the mask.
        n_bytes: Type of the size of the mask in bytes.

    Returns:
        The signature and code generator of the intrinsic (0 on success).
    """
    _check_affinity_arguments(array, index, n_bytes)
    signature = types.int32(array, index, n_bytes)

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        return _affinity_call(
            "geb_team_sched_setaffinity", context, builder, signature, args
        )

    return signature, codegen


@intrinsic
def _thread_id(typingctx: numba_typing.Context) -> tuple[Any, Any]:
    """Intrinsic that returns the operating system id of the calling thread.

    Args:
        typingctx: Numba typing context (automatically passed by numba).

    Returns:
        The signature and code generator of the intrinsic (0 where threads cannot
        be pinned).
    """
    signature = types.int64()

    def codegen(context: BaseContext, builder: Any, signature: Any, args: Any) -> Any:
        if not _CAN_PIN:
            return ir.Constant(ir.IntType(64), 0)
        function = cgutils.get_or_insert_function(
            builder.module, ir.FunctionType(ir.IntType(32), []), "geb_team_gettid"
        )
        return builder.sext(builder.call(function, []), ir.IntType(64))

    return signature, codegen


@njit(inline="always", cache=NUMBA_CACHE)
def atomic_add_int64(array: ArrayInt64, index: int, value: int) -> int:
    """Atomically adds value to array[index].

    Args:
        array: 1D int64 array.
        index: Index of the element.
        value: Value to add.

    Returns:
        The value before the addition.
    """
    return _atomic_add(array, index, value)  # ty:ignore[missing-argument, invalid-argument-type]


@njit(inline="always", cache=NUMBA_CACHE)
def atomic_load_int64(array: ArrayInt64, index: int) -> int:
    """Atomically loads array[index].

    Args:
        array: 1D int64 array.
        index: Index of the element.

    Returns:
        The value.
    """
    return _atomic_load(array, index)  # ty:ignore[missing-argument, invalid-argument-type]


@njit(inline="always", cache=NUMBA_CACHE)
def atomic_store_int64(array: ArrayInt64, index: int, value: int) -> None:
    """Atomically stores value in array[index].

    Args:
        array: 1D int64 array.
        index: Index of the element.
        value: Value to store.
    """
    _atomic_store(array, index, value)  # ty:ignore[missing-argument, invalid-argument-type]


@njit(inline="always", cache=NUMBA_CACHE)
def cycle_counter() -> int:
    """Returns the CPU time stamp counter on x86, 0 on other processors.

    Only differences between two calls on one thread are meaningful. Elsewhere the
    counter is not readable from user space on every system, so it returns 0 and
    rebalanced ranges stay equal.

    Returns:
        Counter value.
    """
    return _cycle_counter()  # ty:ignore[missing-argument]


def new_barrier() -> ArrayInt64:
    """Creates the state of a barrier: arrival count, generation and abort flag.

    Returns:
        Zeroed int64 array, one per kernel call.
    """
    return np.zeros(3 * TEAM_PAD, dtype=np.int64)


@njit(inline="always", cache=NUMBA_CACHE)
def barrier_wait(barrier: ArrayInt64, n_threads: int) -> bool:
    """Waits until all n_threads threads of the team have arrived.

    Args:
        barrier: Barrier state from :func:`new_barrier`, shared by the team.
        n_threads: Number of threads in the team.

    Returns:
        True when all threads arrived; False when the team was aborted because a
        thread did not arrive in time. The kernel must then stop.
    """
    if atomic_load_int64(barrier, _BARRIER_ABORT) != 0:
        return False
    generation: int = atomic_load_int64(barrier, _BARRIER_GENERATION)
    if atomic_add_int64(barrier, _BARRIER_COUNT, 1) == n_threads - 1:
        # Last to arrive: reset the count, then release the others.
        atomic_store_int64(barrier, _BARRIER_COUNT, 0)
        atomic_add_int64(barrier, _BARRIER_GENERATION, 1)
        return True
    iteration: int = 0
    while atomic_load_int64(barrier, _BARRIER_GENERATION) == generation:
        if iteration < SPIN_ITERATIONS_BEFORE_YIELD:
            _cpu_relax()  # ty:ignore[missing-argument]
        else:
            if atomic_load_int64(barrier, _BARRIER_ABORT) != 0:
                return False
            if iteration >= MAX_WAIT_ITERATIONS:
                atomic_store_int64(barrier, _BARRIER_ABORT, 1)
                return False
            _thread_yield()  # ty:ignore[missing-argument]
        iteration += 1
    return True


@njit(inline="always", cache=NUMBA_CACHE)
def team_range(n: int, thread_id: int, n_threads: int) -> tuple[int, int]:
    """Returns the contiguous part [start, end) of range(n) of one team thread.

    Args:
        n: Number of items.
        thread_id: Index of the thread in the team.
        n_threads: Number of threads in the team.

    Returns:
        Start and end (exclusive) of the items of this thread.
    """
    return n * thread_id // n_threads, n * (thread_id + 1) // n_threads


def new_ranges(n: int, n_threads: int) -> TwoDArrayInt64:
    """Creates double-buffered range bounds, both set to equal ranges.

    Args:
        n: Number of items.
        n_threads: Number of threads in the team.

    Returns:
        Array (2, n_threads + 1): row p holds the bounds of parity p; thread t
        handles items bounds[p, t] to bounds[p, t + 1].
    """
    bounds: TwoDArrayInt64 = np.empty((2, n_threads + 1), dtype=np.int64)
    for parity in range(2):
        bounds[parity] = np.arange(n_threads + 1, dtype=np.int64) * n // n_threads
    return bounds


@njit(inline="always", cache=NUMBA_CACHE)
def rebalance_ranges(
    bounds: TwoDArrayInt64,
    busy: ArrayFloat64,
    parity: int,
    n_threads: int,
    n: int,
) -> None:
    """Moves the range bounds of parity to 1 - parity so that the busy time evens out.

    The cost of an item is taken as uniform within the range of a thread (its busy
    time over its items). The new bounds split the total cost in equal parts; each
    bound moves halfway to that target to damp the response to noise. Called by
    one thread while no thread reads bounds[1 - parity].

    Args:
        bounds: Range bounds from :func:`new_ranges`.
        busy: Busy time of each thread at busy[thread_id * TEAM_PAD] (any unit).
        parity: Row of the bounds that were used.
        n_threads: Number of threads in the team.
        n: Number of items.
    """
    total: float = 0.0
    for thread_id in range(n_threads):
        total += busy[thread_id * TEAM_PAD] + 1.0
    j: int = 0
    cost_before_j: float = 0.0
    cost_through_j: float = busy[0] + 1.0
    previous_bound: int = 0
    bounds[1 - parity, 0] = 0
    for thread_id in range(1, n_threads):
        target: float = total * thread_id / n_threads
        while cost_through_j < target and j < n_threads - 1:
            j += 1
            cost_before_j = cost_through_j
            cost_through_j = cost_before_j + busy[j * TEAM_PAD] + 1.0
        fraction: float = (target - cost_before_j) / (cost_through_j - cost_before_j)
        position: float = bounds[parity, j] + fraction * (
            bounds[parity, j + 1] - bounds[parity, j]
        )
        new_bound: int = int((bounds[parity, thread_id] + position) * 0.5)
        new_bound = min(max(new_bound, previous_bound), n)
        bounds[1 - parity, thread_id] = new_bound
        previous_bound = new_bound
    bounds[1 - parity, n_threads] = n


def check_team_size(n_threads: int) -> None:
    """Checks that numba runs a team of n_threads threads concurrently.

    Args:
        n_threads: Number of threads in the team.

    Raises:
        ValueError: If n_threads is below 1, if numba does not have exactly
            n_threads threads, or if a parallel chunk size is set (which would put
            several team members on one thread).
    """
    if n_threads < 1:
        raise ValueError(f"A thread team needs at least 1 thread, got {n_threads}.")
    if n_threads == 1:
        return
    if numba.get_num_threads() != n_threads:
        raise ValueError(
            f"A team of {n_threads} threads needs numba.get_num_threads() == "
            f"{n_threads}, but numba has {numba.get_num_threads()} threads: set "
            "numba.set_num_threads before the call."
        )
    if numba.get_parallel_chunksize() > 1:
        raise ValueError(
            "A thread team needs one prange iteration per thread, but the numba "
            f"parallel chunk size is {numba.get_parallel_chunksize()}."
        )


def raise_if_aborted(barrier: ArrayInt64) -> None:
    """Raises if the team of a kernel stopped because a thread did not arrive.

    Args:
        barrier: Barrier state used by the kernel.

    Raises:
        RuntimeError: If the barrier was aborted.
    """
    if barrier[_BARRIER_ABORT] != 0:
        raise RuntimeError(
            "A thread of the team did not reach the barrier (an error in one thread, "
            "or numba ran several team members on one thread); the results of this "
            "call are invalid."
        )


class TeamPinning(NamedTuple):
    """Cores of the threads of a team during one kernel call, from team_pinning.

    Attributes:
        masks: CPU mask of each thread (mask_words int64 per thread): the hardware
            threads of its core. Empty when the threads are not pinned.
        saved_masks: The CPU mask each thread had before it was pinned.
        state: Per thread, the operating system id of the thread while it is pinned
            (0 otherwise) and its error bits.
        mask_words: Number of int64 words of a CPU mask.
    """

    masks: ArrayInt64
    saved_masks: ArrayInt64
    state: ArrayInt64
    mask_words: int


def _affinity_mask_words() -> int:
    """Finds the size of the CPU mask that the Linux kernel works with.

    Returns:
        Number of 64-bit words that sched_getaffinity accepts (at least 16).

    Raises:
        OSError: If sched_getaffinity fails for another reason than a mask that is
            too small.
    """
    words: int = 16
    while True:
        mask = (ctypes.c_uint64 * words)()
        if _LIBC.sched_getaffinity(0, 8 * words, mask) == 0:
            return words
        error: int = ctypes.get_errno()
        if error != errno.EINVAL or words >= 1 << 16:
            raise OSError(error, f"sched_getaffinity failed: {os.strerror(error)}")
        words *= 2


def _core_masks(n_threads: int, allowed_cpus: frozenset[int]) -> tuple[ArrayInt64, int]:
    """Builds the CPU masks that give each of n_threads threads its own core.

    Args:
        n_threads: Number of threads in the team.
        allowed_cpus: CPUs (hardware threads) the process may use.

    Returns:
        The masks of the threads one after the other, and the number of int64 words
        per mask. The mask of a thread holds the allowed hardware threads of one
        core. The cores, in the order of their lowest CPU number, are taken in
        blocks of n_threads, and the process id picks the block. No masks (an empty
        array) when the process may use fewer cores than there are threads, or when
        the kernel does not publish the core of a CPU (no topology in /sys).
    """
    no_masks: ArrayInt64 = np.zeros(0, dtype=np.int64)
    cpus_per_core: dict[tuple[str, str], list[int]] = {}
    for cpu in sorted(allowed_cpus):
        topology: Path = Path(f"/sys/devices/system/cpu/cpu{cpu}/topology")
        try:
            core: tuple[str, str] = (
                (topology / "physical_package_id").read_text().strip(),
                (topology / "core_id").read_text().strip(),
            )
        except FileNotFoundError:
            return no_masks, 0
        cpus_per_core.setdefault(core, []).append(cpu)
    if len(cpus_per_core) < n_threads:
        return no_masks, 0
    words: int = _affinity_mask_words()
    masks = np.zeros((n_threads, words), dtype=np.uint64)
    first_core: int = (os.getpid() % (len(cpus_per_core) // n_threads)) * n_threads
    cores: list[list[int]] = list(cpus_per_core.values())
    for thread_id, cpus in enumerate(cores[first_core : first_core + n_threads]):
        for cpu in cpus:
            masks[thread_id, cpu // 64] |= np.uint64(1) << np.uint64(cpu % 64)
    return masks.view(np.int64).ravel(), words


# Masks per team size and set of allowed CPUs (the set can change during a run).
_CORE_MASKS: dict[tuple[int, frozenset[int]], tuple[ArrayInt64, int]] = {}


def team_pinning(n_threads: int) -> TeamPinning:
    """Picks a core for each thread of a team, for one kernel call.

    Pass the result to the kernel, whose threads call pin_team_thread and
    unpin_team_thread, and call restore_team_affinity after the kernel (in a
    finally). The kernel must take the arrays out of the pinning before its prange
    loop: numba loses what a prange loop writes to an array that it takes from a
    tuple inside the loop.

    Args:
        n_threads: Number of threads in the team.

    Returns:
        The pinning. Its masks are empty, and the threads stay where the operating
        system puts them, for a team of one thread, on systems other than Linux or
        without gettid in the C library, when the process may use fewer cores than
        the team has threads, and when the core layout is unknown (see _core_masks).
    """
    masks: ArrayInt64 = np.zeros(0, dtype=np.int64)
    words: int = 0
    if _CAN_PIN and n_threads > 1:
        key = (n_threads, frozenset(os.sched_getaffinity(0)))
        if key not in _CORE_MASKS:
            _CORE_MASKS[key] = _core_masks(*key)
        masks, words = _CORE_MASKS[key]
    return TeamPinning(
        masks=masks,
        saved_masks=np.zeros_like(masks),
        state=np.zeros(_PIN_STATE_SLOTS * n_threads, dtype=np.int64),
        mask_words=words,
    )


@njit(inline="always", cache=NUMBA_CACHE)
def pin_team_thread(
    masks: ArrayInt64,
    saved_masks: ArrayInt64,
    state: ArrayInt64,
    mask_words: int,
    thread_id: int,
) -> None:
    """Binds the calling thread to the core of thread_id, after saving its CPU mask.

    Does nothing when there are no masks. A failure is recorded in the state and
    raised by restore_team_affinity. The arguments are the fields of a TeamPinning,
    taken out of it before the prange loop.

    Args:
        masks: CPU mask of each thread (TeamPinning.masks).
        saved_masks: Receives the CPU mask the thread had (TeamPinning.saved_masks).
        state: State of the pinning (TeamPinning.state).
        mask_words: Number of int64 words of a CPU mask (TeamPinning.mask_words).
        thread_id: Index of the thread in the team.
    """
    if masks.size > 0:
        first_word: int = thread_id * mask_words
        n_bytes: int = 8 * mask_words
        slot: int = thread_id * _PIN_STATE_SLOTS
        if _get_thread_affinity(saved_masks, first_word, n_bytes) != 0:  # ty:ignore[missing-argument, invalid-argument-type]
            state[slot + _PIN_STATE_ERROR] |= _PIN_ERROR_READ
        elif _set_thread_affinity(masks, first_word, n_bytes) != 0:
            state[slot + _PIN_STATE_ERROR] |= _PIN_ERROR_PIN
        else:
            state[slot + _PIN_STATE_THREAD] = _thread_id()


@njit(inline="always", cache=NUMBA_CACHE)
def unpin_team_thread(
    masks: ArrayInt64,
    saved_masks: ArrayInt64,
    state: ArrayInt64,
    mask_words: int,
    thread_id: int,
) -> None:
    """Gives the calling thread the CPU mask it had before pin_team_thread.

    Must run on the thread that called pin_team_thread with this thread_id (the
    same prange iteration), with the same arguments.

    Args:
        masks: CPU mask of each thread (TeamPinning.masks).
        saved_masks: The CPU mask each thread had (TeamPinning.saved_masks).
        state: State of the pinning (TeamPinning.state).
        mask_words: Number of int64 words of a CPU mask (TeamPinning.mask_words).
        thread_id: Index of the thread in the team.
    """
    slot: int = thread_id * _PIN_STATE_SLOTS
    if masks.size > 0 and state[slot + _PIN_STATE_THREAD] != 0:
        if (
            _set_thread_affinity(saved_masks, thread_id * mask_words, 8 * mask_words)  # ty:ignore[missing-argument, invalid-argument-type]
            != 0
        ):
            state[slot + _PIN_STATE_ERROR] |= _PIN_ERROR_RESTORE
        else:
            state[slot + _PIN_STATE_THREAD] = 0


def restore_team_affinity(pinning: TeamPinning) -> None:
    """Finishes the pinning of a kernel call: restores what is left and reports errors.

    Call it when the kernel has returned, also after an exception (in a finally). A
    thread that is still pinned, because it left the kernel through an exception
    before unpin_team_thread or because it could not restore its mask, gets its
    saved CPU mask back from here; every such thread is tried before an error is
    raised.

    Args:
        pinning: Pinning that was passed to the kernel.

    Raises:
        RuntimeError: If a thread could not read its CPU mask, could not be pinned
            or could not restore its mask in the kernel, or could not be given its
            mask back from here.
    """
    if not pinning.state.any():
        return
    state = pinning.state.reshape(-1, _PIN_STATE_SLOTS)
    saved_masks = pinning.saved_masks.view(np.uint64).reshape(state.shape[0], -1)
    still_pinned: list[str] = []
    for thread_id in np.flatnonzero(state[:, _PIN_STATE_THREAD]):
        cpus: list[int] = [
            64 * word + bit
            for word, bits in enumerate(saved_masks[thread_id].tolist())
            for bit in range(64)
            if bits >> bit & 1
        ]
        try:
            os.sched_setaffinity(int(state[thread_id, _PIN_STATE_THREAD]), cpus)
        except OSError as error:
            still_pinned.append(f"thread {thread_id}: {error}")
        state[thread_id, _PIN_STATE_THREAD] = 0
    errors_per_thread = state[:, _PIN_STATE_ERROR].copy()
    state[:, _PIN_STATE_ERROR] = 0
    if errors_per_thread.any() or still_pinned:
        failed: list[str] = [
            f"{name} (threads {np.flatnonzero(errors_per_thread & bit).tolist()})"
            for bit, name in (
                (_PIN_ERROR_READ, "reading the CPU mask"),
                (_PIN_ERROR_PIN, "binding to a core"),
                (_PIN_ERROR_RESTORE, "restoring the CPU mask"),
            )
            if (errors_per_thread & bit).any()
        ]
        if still_pinned:
            failed.append(
                "threads left bound to their core (" + ", ".join(still_pinned) + ")"
            )
        raise RuntimeError(
            "Pinning the threads of the team to cores failed: "
            + "; ".join(failed)
            + ". The results of the call do not depend on it."
        )
