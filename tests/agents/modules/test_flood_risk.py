"""Tests for calculate_ead in the GEB flood risk module."""

from __future__ import annotations

from types import SimpleNamespace

import numpy as np
import pytest

from geb.agents.modules.flood_risk import FloodRiskModule


class _DummyFloodRiskHarness:
    """Minimal harness exposing FloodRiskModule.calculate_ead without full model init."""

    calculate_ead = FloodRiskModule.calculate_ead

    def __init__(self, return_periods: np.ndarray) -> None:
        self.households = SimpleNamespace(return_periods=return_periods)
        self.gdl_ead_updates: list[np.ndarray] = []

    def calculate_ead_per_gdl_region(self, ead_usd_per_year: np.ndarray) -> None:
        """Record GDL-region EAD updates when update_gdl_ead=True."""
        self.gdl_ead_updates.append(ead_usd_per_year.copy())


def test_calculate_ead_trapezoid_integration_and_adaptation() -> None:
    """Verify exact trapezoid EAD across return periods for non-adapted and adapted households."""
    # Exceedance probabilities: [1/10 = 0.10, 1/50 = 0.02, 1/100 = 0.01]
    return_periods = np.array([10, 50, 100], dtype=np.int64)
    harness = _DummyFloodRiskHarness(return_periods=return_periods)

    # 2 households: hh0 non-adapted, hh1 adapted
    damages_do_not_adapt = np.array(
        [
            [100.0, 200.0],  # RP = 10  (p = 0.10)
            [500.0, 600.0],  # RP = 50  (p = 0.02)
            [1000.0, 1200.0],  # RP = 100 (p = 0.01)
        ],
        dtype=np.float64,
    )
    damages_adapt = np.array(
        [
            [50.0, 80.0],  # RP = 10  (p = 0.10)
            [250.0, 300.0],  # RP = 50  (p = 0.02)
            [500.0, 600.0],  # RP = 100 (p = 0.01)
        ],
        dtype=np.float64,
    )
    adapted = np.array([0, 1], dtype=np.int8)

    ead = harness.calculate_ead(
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        adapted=adapted,
        update_gdl_ead=True,
    )

    # Manual trapezoid calculation (sorted ascending by p: 0.01, 0.02, 0.10):
    # hh0 (non-adapted): 0.5*(1000+500)*(0.02-0.01) + 0.5*(500+100)*(0.10-0.02) = 7.5 + 24.0 = 31.5
    # hh1 (adapted):     0.5*(600+300)*(0.02-0.01)  + 0.5*(300+80)*(0.10-0.02)  = 4.5 + 15.2 = 19.7
    assert ead == pytest.approx(np.array([31.5, 19.7]))
    assert len(harness.gdl_ead_updates) == 1
    assert harness.gdl_ead_updates[0] == pytest.approx(ead)


def test_calculate_ead_with_altered_protection_standard_does_not_mutate_inputs() -> (
    None
):
    """Zero out damages below altered_flood_protection_standard without mutating input arrays."""
    return_periods = np.array([10, 50, 100], dtype=np.int64)
    harness = _DummyFloodRiskHarness(return_periods=return_periods)

    damages_do_not_adapt = np.array(
        [
            [100.0, 200.0],  # RP = 10  (< 50 -> protected / zeroed out)
            [500.0, 600.0],  # RP = 50  (>= 50 -> kept)
            [1000.0, 1200.0],  # RP = 100 (>= 50 -> kept)
        ],
        dtype=np.float64,
    )
    damages_adapt = damages_do_not_adapt * 0.5
    adapted = np.array([0, 0], dtype=np.int8)
    original_snapshot = damages_do_not_adapt.copy()

    ead = harness.calculate_ead(
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        adapted=adapted,
        altered_flood_protection_standard=50,
        update_gdl_ead=False,
    )

    # Manual trapezoid with RP=10 zeroed out (y at p=[0.01, 0.02, 0.10]):
    # hh0: 0.5*(1000+500)*(0.02-0.01) + 0.5*(500+0)*(0.10-0.02)  = 7.5 + 20.0 = 27.5
    # hh1: 0.5*(1200+600)*(0.02-0.01) + 0.5*(600+0)*(0.10-0.02) = 9.0 + 24.0 = 33.0
    assert ead == pytest.approx(np.array([27.5, 33.0]))
    # Input array must remain untouched
    np.testing.assert_array_equal(damages_do_not_adapt, original_snapshot)
    assert len(harness.gdl_ead_updates) == 0
