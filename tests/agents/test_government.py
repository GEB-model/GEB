"""Tests for _cost_benefit_adaptation in the GEB government module."""

from __future__ import annotations

import logging
from datetime import datetime
from types import SimpleNamespace
from typing import Any

import numpy as np
import pytest

from geb.agents import government as gov_module


def _reference_calculate_ead(
    self: Any,
    damages_do_not_adapt: np.ndarray,
    damages_adapt: np.ndarray,
    adapted: np.ndarray,
    altered_flood_protection_standard: int | None = None,
    update_gdl_ead: bool = True,
) -> np.ndarray:
    """Reference implementation matching FloodRiskModule.calculate_ead.

    Args:
        self: Stub flood risk module instance providing `households.return_periods`.
        damages_do_not_adapt: Damages by return period and household for non-adapted buildings.
        damages_adapt: Damages by return period and household for adapted buildings.
        adapted: Boolean or integer array indicating which households have adapted.
        altered_flood_protection_standard: Optional higher return period threshold to zero out damages below.
        update_gdl_ead: Whether to update expected annual damages per GDL region.

    Returns:
        1D array of expected annual damages (USD) for each household.
    """
    adapted_mask = adapted.astype(bool)
    if np.any(adapted_mask):
        all_damages = np.where(
            adapted_mask[None, :], damages_adapt, damages_do_not_adapt
        )
    else:
        all_damages = damages_do_not_adapt

    if altered_flood_protection_standard is not None:
        protected_mask = (
            self.households.return_periods < altered_flood_protection_standard
        )
        if np.any(protected_mask):
            if all_damages is damages_do_not_adapt:
                all_damages = damages_do_not_adapt.copy()
            all_damages[protected_mask, :] = 0.0

    probabilities = 1.0 / self.households.return_periods
    sort_idx = np.argsort(probabilities)
    return np.trapezoid(y=all_damages[sort_idx, :], x=probabilities[sort_idx], axis=0)


class _DummyFloodRiskModule:
    """Minimal flood risk module stub for testing _cost_benefit_adaptation."""

    calculate_ead = _reference_calculate_ead

    def __init__(
        self,
        households: Any,
        damages_do_not_adapt: np.ndarray,
        damages_adapt: np.ndarray,
        fps_by_subbasin: dict[int, int],
        riverine_heights: dict[int, dict[int, np.ndarray]],
        coastal_heights: dict[int, dict[int, np.ndarray]] | None = None,
    ) -> None:
        self.households = households
        self.damages_do_not_adapt = damages_do_not_adapt
        self.damages_adapt = damages_adapt
        self.flood_protection_standard_subbasins = fps_by_subbasin
        self._riverine_heights = riverine_heights
        self._coastal_heights = coastal_heights if coastal_heights is not None else {}
        self.calc_damages_calls = 0

    def calculate_building_flood_damages(self, dynamic: bool = False) -> None:
        self.calc_damages_calls += 1

    def dike_heights(
        self,
    ) -> tuple[dict[int, dict[int, np.ndarray]], dict[int, dict[int, np.ndarray]]]:
        return self._coastal_heights, self._riverine_heights


class _DummyGovernment:
    """Minimal harness exposing _cost_benefit_adaptation without full model init."""

    _cost_benefit_adaptation = gov_module.Government._cost_benefit_adaptation

    def __init__(
        self, flood_risk_module: _DummyFloodRiskModule, households: Any
    ) -> None:
        self.flood_risk_module = flood_risk_module
        self.agents = SimpleNamespace(households=households)
        self.model = SimpleNamespace(
            agents=self.agents,
            logger=logging.getLogger("test_cba"),
            current_time=datetime(2020, 1, 1),
            config={
                "agents": {
                    "households": {
                        "discount_rate": 0.03,
                        "start_simulation_year": 2020,
                    }
                }
            },
        )
        self.config: dict[str, Any] = {
            "adaptation": {
                "dike_elevation_cost_per_meter_usd": 100.0,
                "dike_maintenance_cost_per_year_usd": 1.0,
            }
        }
        self._dike_investment_costs_USD = 0.0
        self._dike_investment_costs_USD_discounted = 0.0
        self._dike_investment_costs_USD_subbasins: dict[int, float] = {}
        self._dike_investment_costs_USD_subbasins_discounted: dict[int, float] = {}
        self.flood_protection_standard_subbasins = (
            flood_risk_module.flood_protection_standard_subbasins
        )

    def _apply_cumulative_time_discounting(self, annual_value: float) -> float:
        """Apply a simple 10x cumulative discount factor for deterministic assertions.

        Args:
            annual_value: Annual monetary value in USD.

        Returns:
            The discounted cumulative value (10x `annual_value`).
        """
        return 10.0 * annual_value


def test_cost_benefit_adaptation_upgrades_positive_npv_and_skips_negative_npv() -> None:
    """Upgrade subbasins where discounted damage reduction exceeds dike costs, and mark negative-NPV subbasins."""
    return_periods = np.array([10, 50, 100], dtype=np.int64)

    households = SimpleNamespace(
        return_periods=return_periods,
        comid_of_household=np.array([101, 101, 202, 202], dtype=np.int64),
        var=SimpleNamespace(adapted=SimpleNamespace(data=np.array([0, 1, 0, 0]))),
    )

    damages_do_not_adapt = np.array(
        [
            [50_000.0, 50_000.0, 100.0, 100.0],  # RP = 10
            [80_000.0, 80_000.0, 200.0, 200.0],  # RP = 50
            [100_000.0, 100_000.0, 300.0, 300.0],  # RP = 100
        ],
        dtype=np.float64,
    )
    damages_adapt = damages_do_not_adapt * 0.5

    fps_by_subbasin = {101: 10, 202: 10}

    riverine_heights = {
        10: {101: np.array([1.0, 1.0]), 202: np.array([1.0, 1.0])},
        50: {101: np.array([2.0, 2.0]), 202: np.array([2.0, 2.0])},
        100: {101: np.array([3.0, 3.0]), 202: np.array([3.0, 3.0])},
    }

    frm = _DummyFloodRiskModule(
        households=households,
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        fps_by_subbasin=fps_by_subbasin,
        riverine_heights=riverine_heights,
    )
    gov = _DummyGovernment(flood_risk_module=frm, households=households)

    gov._cost_benefit_adaptation()

    # Subbasin 101 should be upgraded from 10 -> 50
    assert fps_by_subbasin[101] == 50
    assert gov.subbasin_status[101] == "adapted"
    assert gov.positive_npv_subbasins[101] is True
    assert gov._dike_investment_costs_USD == pytest.approx(40_000.0)

    # Subbasin 202 should NOT be upgraded and should be flagged negative NPV
    assert fps_by_subbasin[202] == 10
    assert gov.subbasin_status[202] == "not adapted"
    assert gov.positive_npv_subbasins[202] is False

    # Second year charges maintenance (400 USD) and upgrades subbasin 101 from 50 -> 100 (+40,000 USD)
    gov._cost_benefit_adaptation()
    assert fps_by_subbasin[101] == 100
    assert gov._dike_investment_costs_USD == pytest.approx(80_400.0)


def test_cost_benefit_adaptation_coastal_dike_cost_is_single_sided() -> None:
    """Verify coastal dike investment cost is single-sided (1x length, unlike double-sided river dikes)."""
    return_periods = np.array([10, 50], dtype=np.int64)

    households = SimpleNamespace(
        return_periods=return_periods,
        comid_of_household=np.array([101], dtype=np.int64),
        var=SimpleNamespace(adapted=SimpleNamespace(data=np.array([0]))),
    )

    damages_do_not_adapt = np.array(
        [
            [50_000.0],  # RP = 10
            [80_000.0],  # RP = 50
        ],
        dtype=np.float64,
    )
    damages_adapt = damages_do_not_adapt * 0.5
    fps_by_subbasin = {101: 10}

    # Zero riverine height difference; 2 coastal segments each raised by 1.0 m
    riverine_heights = {
        10: {101: np.array([1.0, 1.0])},
        50: {101: np.array([1.0, 1.0])},
    }
    coastal_heights = {
        10: {101: np.array([1.0, 1.0])},
        50: {101: np.array([2.0, 2.0])},
    }

    frm = _DummyFloodRiskModule(
        households=households,
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        fps_by_subbasin=fps_by_subbasin,
        riverine_heights=riverine_heights,
        coastal_heights=coastal_heights,
    )
    gov = _DummyGovernment(flood_risk_module=frm, households=households)

    gov._cost_benefit_adaptation()

    # 2 segments * 100 m * 1.0 m height * 100 USD/m * 1 side = 20,000 USD (NOT 40,000 USD)
    assert fps_by_subbasin[101] == 50
    assert gov._dike_investment_costs_USD == pytest.approx(20_000.0)


def test_cost_benefit_adaptation_tracks_undiscounted_and_discounted_subbasin_costs() -> (
    None
):
    """Verify cumulative undiscounted and discounted dike costs per subbasin and in total."""
    return_periods = np.array([10, 50, 100], dtype=np.int64)

    households = SimpleNamespace(
        return_periods=return_periods,
        comid_of_household=np.array([101, 101, 202], dtype=np.int64),
        var=SimpleNamespace(adapted=SimpleNamespace(data=np.array([0, 0, 0]))),
    )

    damages_do_not_adapt = np.array(
        [
            [50_000.0, 50_000.0, 100.0],  # RP = 10
            [80_000.0, 80_000.0, 200.0],  # RP = 50
            [100_000.0, 100_000.0, 300.0],  # RP = 100
        ],
        dtype=np.float64,
    )
    damages_adapt = damages_do_not_adapt * 0.5
    fps_by_subbasin = {101: 10, 202: 10}

    riverine_heights = {
        10: {101: np.array([1.0, 1.0]), 202: np.array([1.0, 1.0])},
        50: {101: np.array([2.0, 2.0]), 202: np.array([2.0, 2.0])},
        100: {101: np.array([3.0, 3.0]), 202: np.array([3.0, 3.0])},
    }

    frm = _DummyFloodRiskModule(
        households=households,
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        fps_by_subbasin=fps_by_subbasin,
        riverine_heights=riverine_heights,
    )
    gov = _DummyGovernment(flood_risk_module=frm, households=households)

    # Year 2020 (elapsed_years = 0): subbasin 101 upgrades 10 -> 50 (cost = 40,000 USD)
    gov._cost_benefit_adaptation()
    assert gov._dike_investment_costs_USD_subbasins == {101: pytest.approx(40_000.0)}
    assert gov._dike_investment_costs_USD_subbasins_discounted == {
        101: pytest.approx(40_000.0)
    }
    assert 202 not in gov._dike_investment_costs_USD_subbasins

    # Year 2025 (elapsed_years = 5): subbasin 101 incurs maintenance (400 USD) + upgrades 50 -> 100 (40,000 USD)
    gov.model.current_time = datetime(2025, 1, 1)
    gov._cost_benefit_adaptation()

    discount_2025 = 1.0 / (1.03**5)
    expected_undiscounted_101 = 40_000.0 + 40_400.0
    expected_discounted_101 = 40_000.0 + 40_400.0 * discount_2025

    assert gov._dike_investment_costs_USD == pytest.approx(expected_undiscounted_101)
    assert gov._dike_investment_costs_USD_discounted == pytest.approx(
        expected_discounted_101
    )
    assert gov._dike_investment_costs_USD_subbasins[101] == pytest.approx(
        expected_undiscounted_101
    )
    assert gov._dike_investment_costs_USD_subbasins_discounted[101] == pytest.approx(
        expected_discounted_101
    )


def test_cost_benefit_adaptation_clamps_negative_height_differences() -> None:
    """Ensure segments where altered_fps height < current_fps height do not produce negative costs."""
    return_periods = np.array([10, 50], dtype=np.int64)

    households = SimpleNamespace(
        return_periods=return_periods,
        comid_of_household=np.array([101], dtype=np.int64),
        var=SimpleNamespace(adapted=SimpleNamespace(data=np.array([0]))),
    )
    damages_do_not_adapt = np.array([[50_000.0], [10_000.0]], dtype=np.float64)
    damages_adapt = np.array([[50_000.0], [10_000.0]], dtype=np.float64)
    fps_by_subbasin = {101: 10}

    # Segment 0 increases by +1.0 m (cost = 20,000 USD), Segment 1 decreases by -5.0 m (must clamp to 0.0, NOT -100,000 USD)
    riverine_heights = {
        10: {101: np.array([1.0, 6.0])},
        50: {101: np.array([2.0, 1.0])},
    }
    coastal_heights = {
        10: {101: np.array([2.0])},
        50: {101: np.array([0.5])},  # Must clamp to 0.0
    }

    frm = _DummyFloodRiskModule(
        households=households,
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        fps_by_subbasin=fps_by_subbasin,
        riverine_heights=riverine_heights,
        coastal_heights=coastal_heights,
    )
    gov = _DummyGovernment(flood_risk_module=frm, households=households)

    gov._cost_benefit_adaptation()

    # Only Segment 0 (+1.0 m * 100 m * 100 USD/m * 2 sides = 20,000 USD) should be charged
    assert fps_by_subbasin[101] == 50
    assert gov._dike_investment_costs_USD == pytest.approx(20_000.0)
    assert gov._dike_investment_costs_USD_subbasins[101] == pytest.approx(20_000.0)
