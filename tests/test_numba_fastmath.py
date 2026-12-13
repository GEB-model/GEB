"""Guard against unsafe numba fast-math flags anywhere in GEB."""

import ast
from pathlib import Path

import pytest

import geb
from geb.numba_config import NUMBA_FASTMATH

# Flags that let the compiler assume there are no NaNs ("nnan"), no infinities ("ninf")
# or no signed zeros ("nsz"); "fast" and `fastmath=True` switch on all flags.
UNSAFE_FLAGS: frozenset[str] = frozenset({"nnan", "ninf", "nsz", "fast"})

EXPLANATION: str = (
    "Unsafe or uncheckable numba fast-math setting. GEB allows only `fastmath=False` "
    "and `fastmath=NUMBA_FASTMATH` (geb/numba_config.py), which must not contain the "
    f"flags {sorted(UNSAFE_FLAGS)}; `fastmath=True` contains all of them. With these the "
    "compiler assumes that no value is NaN or infinite and removes the tests on them: "
    "in the routing, full fast-math removed an `np.isnan` test, so 295 lakes released "
    "no water while the water balance still closed; in the land surface model, which "
    "uses infinity on purpose, 'ninf' gave NaN in 265 land units; 'nnan' hides NaNs "
    "made by bugs from the balance checks; 'nsz' doubled the soil enthalpy balance "
    "residual. See the comment at NUMBA_FASTMATH in geb/numba_config.py."
)


def find_unsafe_fastmath(source: str) -> list[int]:
    """Find the lines of Python source that set an unsafe numba fast-math option.

    Looks at every `fastmath=...` keyword argument. Only `False` and the name
    `NUMBA_FASTMATH` are accepted; everything else is reported, also values that cannot
    be checked without running the code (other names, expressions).

    Args:
        source: Python source code.

    Returns:
        Line numbers of the unsafe settings (empty if there are none).
    """
    lines: list[int] = []
    for node in ast.walk(ast.parse(source)):
        if isinstance(node, ast.keyword) and node.arg == "fastmath":
            value: ast.expr = node.value
            is_false: bool = isinstance(value, ast.Constant) and value.value is False
            is_constant: bool = (
                isinstance(value, ast.Name) and value.id == "NUMBA_FASTMATH"
            )
            if not (is_false or is_constant):
                lines.append(value.lineno)
    return sorted(lines)


def test_no_unsafe_fastmath_in_geb() -> None:
    """No jitted function in the GEB package uses unsafe fast-math flags."""
    package: Path = Path(geb.__file__).resolve().parent
    violations: list[str] = [
        f"{path.relative_to(package.parent)}:{line}"
        for path in sorted(package.rglob("*.py"))
        for line in find_unsafe_fastmath(path.read_text(encoding="utf-8"))
    ]
    assert not violations, f"{EXPLANATION}\nFound at: {', '.join(violations)}"


def test_numba_fastmath_constant_is_safe() -> None:
    """The fast-math flags of GEB are a set without unsafe flags."""
    assert isinstance(NUMBA_FASTMATH, set), EXPLANATION
    assert NUMBA_FASTMATH.isdisjoint(UNSAFE_FLAGS), EXPLANATION


@pytest.mark.parametrize(
    "source",
    [
        "@njit(fastmath=True)\ndef f(): pass",
        "@njit(cache=True, fastmath={'contract', 'nnan'})\ndef f(): pass",
        "@njit(fastmath={'ninf'})\ndef f(): pass",
        "@njit(fastmath={'nsz', 'arcp'})\ndef f(): pass",
        "@njit(fastmath={'fast'})\ndef f(): pass",
        "@guvectorize(['void(f8[:], f8[:])'], '(n)->(n)', fastmath=1)\ndef f(a, b): pass",
        "@njit(fastmath=MY_FLAGS)\ndef f(): pass",
        "@njit(fastmath=config.NUMBA_FASTMATH | {'nnan'})\ndef f(): pass",
        "@njit(fastmath={'contract'})\ndef f(): pass",
        "f = njit(fastmath={'nnan': True})(g)",
        "options = dict(parallel=True, fastmath=True)",
    ],
)
def test_guard_finds_unsafe_fastmath(source: str) -> None:
    """The guard reports unsafe and uncheckable fast-math settings."""
    assert find_unsafe_fastmath(source) == [1]


@pytest.mark.parametrize(
    "source",
    [
        "@njit(cache=True)\ndef f(): pass",
        "@njit(fastmath=False)\ndef f(): pass",
        "@njit(parallel=True, fastmath=NUMBA_FASTMATH)\ndef f(): pass",
    ],
)
def test_guard_accepts_safe_fastmath(source: str) -> None:
    """The guard accepts functions without fast-math and with the safe flags."""
    assert find_unsafe_fastmath(source) == []
