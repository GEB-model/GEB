"""Tests for Households methods in GEB."""

from __future__ import annotations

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
