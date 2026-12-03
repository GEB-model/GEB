"""Tests for deciding which return period flood maps must be (re)generated."""

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pandas as pd
import pytest

from geb.hazards.floods import Floods
from geb.workflows.io import write_hash

RETURN_PERIODS: list[int] = [2, 10, 100]


def make_floods(output_folder: Path) -> Floods:
    """Create a Floods instance with only the attributes used by the map logic.

    Args:
        output_folder: The model output folder, in which the flood maps are written.

    Returns:
        A Floods instance without a GEB model.
    """
    floods: Floods = Floods.__new__(Floods)
    floods.model = SimpleNamespace(  # ty: ignore[invalid-assignment]
        output_folder=output_folder, logger=logging.getLogger("test")
    )
    floods.config = {
        "return_periods": RETURN_PERIODS,
        "minimum_flood_depth": 0.05,
        "p_value_threshold": 0.05,
        "selection_strategy": "first_significant",
        "fixed_shape": 0.0,
        "hydrograph_shape": {
            "method": "triangular",
            "window_days": 3.5,
            "tolerance": 0.1,
        },
        "coastal_only": False,
    }
    return floods


def write_map(floods: Floods, return_period: int, map_hash: str | None) -> None:
    """Write a dummy flood map and optionally its hash.

    Args:
        floods: The Floods instance.
        return_period: The return period of the map.
        map_hash: The hash to write next to the map. None to write no hash.
    """
    map_path: Path = floods._return_period_map_path(return_period)
    map_path.mkdir(parents=True)
    if map_hash is not None:
        write_hash(floods._return_period_map_hash_path(return_period), map_hash)


@pytest.mark.parametrize("overwrite", [True, False, "auto"])
def test_missing_maps_are_always_generated(tmp_path: Path, overwrite: Any) -> None:
    """Test that maps that do not exist are generated, whatever the overwrite mode.

    Args:
        tmp_path: Temporary output folder.
        overwrite: The overwrite mode.
    """
    floods: Floods = make_floods(tmp_path)
    assert (
        floods._get_return_periods_to_simulate(
            overwrite_flood_maps=overwrite,
            any_model_rebuilt=False,
            flood_maps_hash="abc",
        )
        == RETURN_PERIODS
    )


def test_overwrite_true_and_false(tmp_path: Path) -> None:
    """Test that True regenerates all maps and False regenerates no existing maps.

    Args:
        tmp_path: Temporary output folder.
    """
    floods: Floods = make_floods(tmp_path)
    write_map(floods, 2, "old")
    write_map(floods, 10, None)

    assert (
        floods._get_return_periods_to_simulate(
            overwrite_flood_maps=True, any_model_rebuilt=False, flood_maps_hash="abc"
        )
        == RETURN_PERIODS
    )
    assert floods._get_return_periods_to_simulate(
        overwrite_flood_maps=False, any_model_rebuilt=True, flood_maps_hash="abc"
    ) == [100]


def test_overwrite_auto(tmp_path: Path) -> None:
    """Test that 'auto' regenerates existing maps only when they are out of date.

    Args:
        tmp_path: Temporary output folder.
    """
    floods: Floods = make_floods(tmp_path)
    write_map(floods, 2, "abc")  # up to date
    write_map(floods, 10, "old")  # inputs changed
    # return period 100 has no map

    assert floods._get_return_periods_to_simulate(
        overwrite_flood_maps="auto", any_model_rebuilt=False, flood_maps_hash="abc"
    ) == [10, 100]

    # a rebuilt SFINCS model invalidates all maps
    assert (
        floods._get_return_periods_to_simulate(
            overwrite_flood_maps="auto", any_model_rebuilt=True, flood_maps_hash="abc"
        )
        == RETURN_PERIODS
    )

    # if the inputs of the maps are unknown, all maps are regenerated
    assert (
        floods._get_return_periods_to_simulate(
            overwrite_flood_maps="auto", any_model_rebuilt=False, flood_maps_hash=None
        )
        == RETURN_PERIODS
    )


def test_overwrite_auto_map_without_hash(tmp_path: Path) -> None:
    """Test that 'auto' regenerates an existing map that has no hash.

    Args:
        tmp_path: Temporary output folder.
    """
    floods: Floods = make_floods(tmp_path)
    for return_period in RETURN_PERIODS:
        write_map(floods, return_period, None if return_period == 2 else "abc")

    assert floods._get_return_periods_to_simulate(
        overwrite_flood_maps="auto", any_model_rebuilt=False, flood_maps_hash="abc"
    ) == [2]


def test_return_period_maps_hash(tmp_path: Path) -> None:
    """Test that the map hash changes with the map inputs and is None without model hashes.

    Args:
        tmp_path: Temporary output folder.
    """
    floods: Floods = make_floods(tmp_path)
    discharge: pd.DataFrame = pd.DataFrame(
        {1: [1.0, 2.0, 3.0], 2: [4.0, 5.0, 6.0]},
        index=pd.date_range("2000-01-01", periods=3),
    )
    kwargs: dict[str, Any] = {
        "model_hashes": {"inland_subbasin_1": "a", "coastal_region": "b"},
        "discharge_for_return_periods": discharge,
        "representative_year": 2020,
        "coastal_forcing_locations": None,
        "sea_level_rise": None,
    }

    reference: str | None = floods._get_return_period_maps_hash(**kwargs)
    assert reference is not None
    assert floods._get_return_period_maps_hash(**kwargs) == reference

    # a model without hash makes the map inputs unknown
    without_model_hash: dict[str, Any] = dict(kwargs)
    without_model_hash["model_hashes"] = {"inland_subbasin_1": "a", "x": None}
    assert floods._get_return_period_maps_hash(**without_model_hash) is None

    # changes in a model, the representative year, discharge or settings change the hash
    changed_inputs: list[dict[str, Any]] = [
        {"model_hashes": {"inland_subbasin_1": "c", "coastal_region": "b"}},
        {"representative_year": 2050},
        {"discharge_for_return_periods": discharge * 2},
    ]
    for changed in changed_inputs:
        assert floods._get_return_period_maps_hash(**(kwargs | changed)) != reference

    floods.config["hydrograph_shape"]["window_days"] = 5.0
    assert floods._get_return_period_maps_hash(**kwargs) != reference
