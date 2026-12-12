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
"""

import ctypes
import platform
from typing import Any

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
    "atomic_add_int64",
    "atomic_load_int64",
    "atomic_store_int64",
    "barrier_wait",
    "check_team_size",
    "cycle_counter",
    "new_barrier",
    "new_ranges",
    "raise_if_aborted",
    "rebalance_ranges",
    "team_range",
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
