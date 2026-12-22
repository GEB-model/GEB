"""Tests for choosing the numba threading layer on macOS."""

import sys
import warnings

import pytest

from geb import (
    MACOS_WORKQUEUE_WARNING,
    numba_tbb_threading_layer_available,
    select_macos_threading_layer,
)


def test_select_macos_threading_layer_uses_tbb_when_available() -> None:
    """TBB is chosen without a warning when numba can load it."""
    with warnings.catch_warnings():
        warnings.simplefilter("error")
        chosen_threading_layer: str = select_macos_threading_layer(
            tbb_threading_layer_available=True
        )
    assert chosen_threading_layer == "tbb"


def test_select_macos_threading_layer_falls_back_to_workqueue_with_warning() -> None:
    """Without TBB, workqueue is chosen and the warning recommends pixi."""
    with pytest.warns(UserWarning, match="pixi") as recorded_warnings:
        chosen_threading_layer: str = select_macos_threading_layer(
            tbb_threading_layer_available=False
        )
    assert chosen_threading_layer == "workqueue"
    assert str(recorded_warnings[0].message) == MACOS_WORKQUEUE_WARNING


def test_numba_tbb_threading_layer_available_returns_bool() -> None:
    """The check runs on any platform and returns a plain boolean."""
    assert isinstance(numba_tbb_threading_layer_available(), bool)


def test_numba_tbb_threading_layer_unavailable_when_import_fails(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """A numba without (a loadable) TBB bridge module is reported as unavailable."""
    # A None entry in sys.modules makes `import` raise ImportError, as it does for the
    # PyPI numba wheels for macOS, which do not have this module.
    monkeypatch.setitem(sys.modules, "numba.np.ufunc.tbbpool", None)
    assert numba_tbb_threading_layer_available() is False
