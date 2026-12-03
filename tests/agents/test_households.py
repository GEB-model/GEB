"""Tests for Households methods in GEB."""

from __future__ import annotations

import logging
from datetime import datetime
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest

from geb.agents import households as households_module
from geb.agents.households import Households


class _DummyDynamicArray:
    """Minimal DynamicArray stand-in storing data and max_n."""

    def __init__(self, data: np.ndarray, max_n: int) -> None:
        self.data = data
        self.max_n = max_n


class _DummyHouseholdsHarness:
    """Minimal harness exposing Households methods without full model init."""

    update_risk_perceptions = Households.update_risk_perceptions
    assign_damages_to_agents = Households.assign_damages_to_agents
    assign_household_wealth_and_income = Households.assign_household_wealth_and_income

    def __init__(
        self,
        years_since_last_flood: np.ndarray,
        flooded_indices: np.ndarray,
        adapt_to_actual_floods: bool = False,
    ) -> None:
        n_hh = years_since_last_flood.size
        self.config: dict[str, Any] = {"adapt_to_actual_floods": adapt_to_actual_floods}
        self.model = SimpleNamespace(current_time=datetime(2030, 1, 1))
        self.flood_risk_module = SimpleNamespace(
            return_period_flood=lambda: flooded_indices
        )
        self.var = SimpleNamespace(
            years_since_last_flood=SimpleNamespace(data=years_since_last_flood.copy()),
            risk_perc_max=np.full(n_hh, 0.8, dtype=np.float64),
            risk_perc_min=np.full(n_hh, 0.05, dtype=np.float64),
            risk_decr=np.full(n_hh, -0.5, dtype=np.float64),
            risk_perception=SimpleNamespace(data=np.zeros(n_hh, dtype=np.float64)),
            locations=SimpleNamespace(data=np.zeros((n_hh, 2), dtype=np.float64)),
        )
        self.flood_risk_perceptions_statistics: list[dict[str, Any]] = []
        self.flood_risk_perceptions: list[Any] = []


def test_update_risk_perceptions_random_floods_updates_values_without_df_leak() -> None:
    """Update risk_perception.data for flooded/unflooded households and skip spatial df leak."""
    # 4 households: hh0 and hh2 get flooded this year; hh1 and hh3 do not
    initial_years = np.array([3, 0, 5, 1], dtype=np.int32)
    flooded_indices = np.array([0, 2], dtype=np.int64)

    harness = _DummyHouseholdsHarness(
        years_since_last_flood=initial_years,
        flooded_indices=flooded_indices,
        adapt_to_actual_floods=False,
    )

    harness.update_risk_perceptions()

    # Expected years_since_last_flood: [3+1 -> reset 0, 0+1 -> 1, 5+1 -> reset 0, 1+1 -> 2]
    expected_years = np.array([0, 1, 0, 2], dtype=np.int32)
    np.testing.assert_array_equal(
        harness.var.years_since_last_flood.data, expected_years
    )

    # Expected risk_perception = 0.8 * (1.6 ** (-0.5 * years)) + 0.05
    expected_rp = 0.8 * (1.6 ** (-0.5 * expected_years)) + 0.05
    assert harness.var.risk_perception.data == pytest.approx(expected_rp)

    # Scalar statistics recorded, while heavy spatial DataFrame list stays empty
    assert len(harness.flood_risk_perceptions_statistics) == 1
    stats = harness.flood_risk_perceptions_statistics[0]
    assert stats["time"] == datetime(2030, 1, 1)
    assert stats["max_risk"] == pytest.approx(0.85)
    assert stats["min_risk"] == pytest.approx(expected_rp.min())
    assert len(harness.flood_risk_perceptions) == 0


def test_assign_damages_to_agents_maps_flooded_and_zero_fills_unflooded() -> None:
    """Map unsorted building damages to matching households and zero-fill unflooded buildings."""
    harness = _DummyHouseholdsHarness.__new__(_DummyHouseholdsHarness)

    # 5 households:
    # - hh0 -> building 300 (flooded)
    # - hh1 -> building 999 (unflooded -> 0.0)
    # - hh2 -> building 100 (flooded)
    # - hh3 -> building 300 (second household in same flooded building)
    # - hh4 -> building 50  (unflooded -> 0.0)
    agent_df = pd.DataFrame(
        {"building_id_of_household": np.array([300, 999, 100, 300, 50], dtype=np.int64)}
    )

    # Deliberately unsorted building IDs to test argsort + searchsorted alignment
    buildings_with_damages = pd.DataFrame(
        {
            "id": np.array([300, 100, 200], dtype=np.int64),
            "damages": np.array([12_500.0, 4_000.0, 8_000.0], dtype=np.float32),
            "damages_flood_proofed": np.array(
                [6_250.0, 1_500.0, 3_000.0], dtype=np.float32
            ),
        }
    )

    damages_do_not_adapt, damages_adapt = harness.assign_damages_to_agents(
        agent_df=agent_df,
        buildings_with_damages=buildings_with_damages,
    )

    assert damages_do_not_adapt == pytest.approx(
        np.array([12_500.0, 0.0, 4_000.0, 12_500.0, 0.0], dtype=np.float32)
    )
    assert damages_adapt == pytest.approx(
        np.array([6_250.0, 0.0, 1_500.0, 6_250.0, 0.0], dtype=np.float32)
    )
    assert damages_do_not_adapt.dtype == np.float32
    assert damages_adapt.dtype == np.float32


def test_assign_household_wealth_and_income_loads_usd_income_and_computes_wealth(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Load wealth_index, income_percentile, and USD disp_income, and set wealth = 2.5 * income."""
    wealth_index_arr = np.array([1, 3, 5, 2], dtype=np.int32)
    percentile_arr = np.array([10, 50, 95, 25], dtype=np.uint16)
    disp_income_usd = np.array([2_500.0, 7_500.0, 25_000.0, 4_000.0], dtype=np.float32)

    arrays_by_path = {
        tmp_path / "wealth_index.npy": wealth_index_arr,
        tmp_path / "income_percentile.npy": percentile_arr,
        tmp_path / "disp_income.npy": disp_income_usd,
    }

    monkeypatch.setattr(households_module, "DynamicArray", _DummyDynamicArray)
    monkeypatch.setattr(
        households_module,
        "read_array",
        lambda path: arrays_by_path[Path(path)].copy(),
    )

    harness = _DummyHouseholdsHarness.__new__(_DummyHouseholdsHarness)
    harness.max_n = 10
    harness.var = SimpleNamespace()
    harness.model = SimpleNamespace(
        files={
            "array": {
                "agents/households/wealth_index": tmp_path / "wealth_index.npy",
                "agents/households/income_percentile": tmp_path
                / "income_percentile.npy",
                "agents/households/disp_income": tmp_path / "disp_income.npy",
            }
        },
        config={"agents": {"households": {}}},
    )

    harness.assign_household_wealth_and_income()

    np.testing.assert_array_equal(harness.var.wealth_index.data, wealth_index_arr)
    np.testing.assert_array_equal(harness.var.income_percentile.data, percentile_arr)
    assert harness.var.income.data == pytest.approx(disp_income_usd)
    assert harness.var.wealth.data == pytest.approx(2.5 * disp_income_usd)
    assert harness.var.income.max_n == 10
    assert harness.var.wealth.max_n == 10


def test_assign_damages_to_agents_caches_lookup_and_invalidates_on_relocation() -> None:
    """Reuse cached household-to-building match when unchanged and refresh after relocation."""
    harness = _DummyHouseholdsHarness.__new__(_DummyHouseholdsHarness)

    agent_df = pd.DataFrame(
        {"building_id_of_household": np.array([10, 20, 10], dtype=np.int64)}
    )
    buildings_rp10 = pd.DataFrame(
        {
            "id": np.array([10, 20], dtype=np.int64),
            "damages": np.array([1_000.0, 2_000.0], dtype=np.float32),
            "damages_flood_proofed": np.array([400.0, 800.0], dtype=np.float32),
        }
    )
    buildings_rp50_same_order = pd.DataFrame(
        {
            "id": np.array([10, 20], dtype=np.int64),
            "damages": np.array([3_000.0, 5_000.0], dtype=np.float32),
            "damages_flood_proofed": np.array([1_200.0, 2_000.0], dtype=np.float32),
        }
    )
    buildings_rp50_reordered = pd.DataFrame(
        {
            "id": np.array([20, 10], dtype=np.int64),
            "damages": np.array([5_000.0, 3_000.0], dtype=np.float32),
            "damages_flood_proofed": np.array([2_000.0, 1_200.0], dtype=np.float32),
        }
    )

    # First call populates _hh_b_match_cache
    dna_10, ad_10 = harness.assign_damages_to_agents(agent_df, buildings_rp10)
    cached_tuple_first = harness._hh_b_match_cache
    assert dna_10 == pytest.approx(
        np.array([1_000.0, 2_000.0, 1_000.0], dtype=np.float32)
    )
    assert ad_10 == pytest.approx(np.array([400.0, 800.0, 400.0], dtype=np.float32))

    # Second call with same building ID order reuses the exact cached tuple
    dna_50, ad_50 = harness.assign_damages_to_agents(
        agent_df, buildings_rp50_same_order
    )
    assert harness._hh_b_match_cache is cached_tuple_first
    assert dna_50 == pytest.approx(
        np.array([3_000.0, 5_000.0, 3_000.0], dtype=np.float32)
    )
    assert ad_50 == pytest.approx(
        np.array([1_200.0, 2_000.0, 1_200.0], dtype=np.float32)
    )

    # Reordered building IDs refreshes the cache and still maps accurately
    dna_50_reord, ad_50_reord = harness.assign_damages_to_agents(
        agent_df, buildings_rp50_reordered
    )
    assert harness._hh_b_match_cache is not cached_tuple_first
    assert dna_50_reord == pytest.approx(
        np.array([3_000.0, 5_000.0, 3_000.0], dtype=np.float32)
    )
    assert ad_50_reord == pytest.approx(
        np.array([1_200.0, 2_000.0, 1_200.0], dtype=np.float32)
    )

    # Simulate household 0 relocating from building 10 -> building 20
    relocated_agent_df = pd.DataFrame(
        {"building_id_of_household": np.array([20, 20, 10], dtype=np.int64)}
    )
    dna_reloc, ad_reloc = harness.assign_damages_to_agents(
        relocated_agent_df, buildings_rp50_reordered
    )
    assert dna_reloc == pytest.approx(
        np.array([5_000.0, 5_000.0, 3_000.0], dtype=np.float32)
    )
    assert ad_reloc == pytest.approx(
        np.array([2_000.0, 2_000.0, 1_200.0], dtype=np.float32)
    )

    # Empty flooded buildings dataframe returns all zeros cleanly
    empty_buildings = buildings_rp10.iloc[0:0]
    dna_empty, ad_empty = harness.assign_damages_to_agents(
        relocated_agent_df, empty_buildings
    )
    assert dna_empty == pytest.approx(np.zeros(3, dtype=np.float32))
    assert ad_empty == pytest.approx(np.zeros(3, dtype=np.float32))


def test_decide_household_strategy_charges_investment_costs_only_once() -> None:
    """Verify already-adapted households in household_adapting are never charged again."""

    class _ArrayHolder:
        def __init__(self, arr: np.ndarray) -> None:
            self.data = arr

        def __getitem__(self, key: Any) -> Any:
            return self.data[key]

        def __setitem__(self, key: Any, value: Any) -> None:
            self.data[key] = value

    eu_adapt_values = np.array([-10.0, -2.0], dtype=np.float32)

    class _StubDecisionModule:
        def calculate_migration_costs(self, **kwargs: Any) -> np.ndarray:
            return np.full(
                kwargs["distance_to_building_m"].shape, 1000.0, dtype=np.float32
            )

        def calcEU_adapt_flood(self, **kwargs: Any) -> np.ndarray:
            return eu_adapt_values.copy()

        def calcEU_do_nothing_flood(self, **kwargs: Any) -> np.ndarray:
            return np.array([-5.0, -6.0], dtype=np.float32)

        def calcEU_relocate(self, **kwargs: Any) -> tuple[np.ndarray, np.ndarray]:
            n = kwargs["n_agents"]
            return np.zeros(n, dtype=np.int64), np.full(n, -20.0, dtype=np.float32)

    class _TestHouseholds(Households):
        @property
        def household_distance_to_coastline_m(self) -> np.ndarray:
            return np.array([500.0, 1000.0])

        @property
        def household_distance_to_river_m(self) -> np.ndarray:
            return np.array([100.0, 200.0])

        @property
        def households_exposed_to_flooding(self) -> np.ndarray:
            return np.array([0, 1], dtype=np.int64)

    households = _TestHouseholds.__new__(_TestHouseholds)
    households.config = {
        "adapt": True,
        "dry_floodproofing": True,
        "relocate": True,
        "intention_behavior_gap": 0.0,
        "loan_rate": 0.065,
        "discount_rate": 0.03,
        "loan_duration": 16,
        "decision_horizon": 16,
        "start_simulation_year": 2020,
    }
    households.start_adaptation_year = 2020
    households.return_periods = np.array([10, 50], dtype=np.int64)
    households.decision_module = _StubDecisionModule()
    dna = np.array([[1000.0, 2000.0], [3000.0, 4000.0]])
    da = np.array([[200.0, 400.0], [600.0, 800.0]])
    households.flood_risk_module = SimpleNamespace(
        damages_do_not_adapt=dna,
        damages_adapt=da,
        calculate_building_flood_damages=lambda **kwargs: (dna.copy(), da.copy()),
        calculate_ead=lambda *args, **kwargs: np.zeros(2),
    )
    households.model = SimpleNamespace(
        current_time=datetime(2025, 1, 1),
        logger=logging.getLogger("test"),
        config={
            "agents": {
                "households": {
                    "adapt_to_actual_floods": False,
                    "export_building_damages": False,
                    "export_building_damages_years": [],
                }
            }
        },
    )
    households.var = SimpleNamespace(
        locations=np.zeros((2, 2)),
        factor_change=1.0,
        wealth=_ArrayHolder(np.array([10_000.0, 20_000.0])),
        income=_ArrayHolder(np.array([5_000.0, 10_000.0])),
        risk_perception=_ArrayHolder(np.array([0.5, 0.5])),
        adaptation_costs=_ArrayHolder(np.array([100.0, 200.0], dtype=np.float32)),
        time_adapted=_ArrayHolder(np.array([0, 0], dtype=np.int32)),
        adapted=_ArrayHolder(np.array([0, 0], dtype=np.int8)),
        relocated=_ArrayHolder(np.zeros(2, dtype=np.int8)),
        adaptation_cost_scaler=1.0,
        ead_usd_per_year=_ArrayHolder(np.zeros(2, dtype=np.float32)),
    )
    households.update_risk_perceptions = lambda: None
    households.sample_buildings_for_relocation = lambda **kwargs: (
        np.zeros((2, 10), dtype=np.int64),
        np.full((2, 10), 5000.0),
        np.full((2, 10), 5000.0),
        np.full((2, 10), 1000.0),
    )
    households.relocate_households = lambda *args, **kwargs: None
    households.update_building_adaptation_status = lambda *args, **kwargs: None
    households.move_households_to_new_buildings = lambda *args, **kwargs: None

    annuity_pv_factor = sum(1.0 / (1.03**k) for k in range(16))

    # Year 2025: household 1 adapts for the first time
    households.decide_household_strategy()
    expected_2025_undisc = np.array([0.0, 200.0 * 16], dtype=np.float32)
    expected_2025_disc = np.array(
        [0.0, 200.0 * annuity_pv_factor / (1.03**5)], dtype=np.float32
    )
    np.testing.assert_allclose(households.total_investment_costs, expected_2025_undisc)
    np.testing.assert_allclose(
        households.total_investment_costs_discounted, expected_2025_disc
    )

    # Year 2026: household 1 remains in household_adapting (cumulative stock), no new adopters
    households.model.current_time = datetime(2026, 1, 1)
    households.var.factor_change = 1.5
    households.decide_household_strategy()
    np.testing.assert_allclose(households.total_investment_costs, expected_2025_undisc)
    np.testing.assert_allclose(
        households.total_investment_costs_discounted, expected_2025_disc
    )

    # Year 2027: household 0 newly adapts while household 1 stays adapted
    households.model.current_time = datetime(2027, 1, 1)
    households.var.factor_change = 2.0
    eu_adapt_values[0] = -1.0
    households.decide_household_strategy()
    expected_2027_undisc = np.array([(100.0 * 2.0) * 16, 200.0 * 16], dtype=np.float32)
    expected_2027_disc = np.array(
        [
            (100.0 * 2.0) * annuity_pv_factor / (1.03**7),
            200.0 * annuity_pv_factor / (1.03**5),
        ],
        dtype=np.float32,
    )
    np.testing.assert_allclose(households.total_investment_costs, expected_2027_undisc)
    np.testing.assert_allclose(
        households.total_investment_costs_discounted, expected_2027_disc
    )
