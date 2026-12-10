"""Tests for the flood extent validation map."""

from pathlib import Path

import numpy as np
from matplotlib import font_manager

from geb.evaluate.hydrodynamics import plot_flood_validation_map


def test_plot_flood_validation_map(tmp_path: Path) -> None:
    """A figure is written, with excluded areas and river channels.

    Args:
        tmp_path: Temporary directory.
    """
    rng = np.random.default_rng(0)
    shape = (60, 80)
    observed = rng.random(shape) > 0.7
    simulated = rng.random(shape) > 0.7
    not_observed = np.zeros(shape, dtype=bool)
    not_observed[:, :10] = True
    excluded = np.zeros(shape, dtype=bool)
    excluded[:5, 20:30] = True
    output = tmp_path / "map.png"
    plot_flood_validation_map(
        output_path=output,
        hillshade=rng.random(shape),
        extent=(0.0, 800.0, 0.0, 600.0),
        hits=observed & simulated,
        misses=observed & ~simulated,
        false_alarms=simulated & ~observed,
        not_observed=not_observed,
        metrics={"csi_pct": 50.0, "hit_rate_pct": 60.0, "false_alarm_ratio_pct": 30.0},
        is_projected=True,
        excluded=excluded,
        river=np.roll(excluded, 30, axis=1),
        dpi=50,
    )
    assert output.stat().st_size > 0


def test_flood_validation_font_is_shipped() -> None:
    """The figure font (Inconsolata) is found in GEB's own font files."""
    font_path = font_manager.findfont(
        font_manager.FontProperties(family="Inconsolata"),
        fallback_to_default=False,
    )
    assert "geb/evaluate/fonts" in font_path.replace("\\", "/")
