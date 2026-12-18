"""Tests for deciding which return period flood maps must be (re)generated."""

import logging
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import numpy as np
import pandas as pd
import pytest
import xarray as xr

from geb.hazards.floods import Floods
from geb.hazards.floods.sfincs import SFINCSRootModel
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
        "flood_map_resolution": "subgrid",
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

    floods.config["flood_map_resolution"] = "dem"
    dem_resolution_hash: str | None = floods._get_return_period_maps_hash(**kwargs)
    assert dem_resolution_hash != reference

    floods.config["hydrograph_shape"]["window_days"] = 5.0
    assert floods._get_return_period_maps_hash(**kwargs) not in (
        reference,
        dem_resolution_hash,
    )


@pytest.mark.parametrize("subgrid", [True, False])
def test_has_completed_simulation(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, subgrid: bool
) -> None:
    """Test that only simulations with a closed log and maximum water level output count as finished.

    Args:
        tmp_path: Temporary folder for the SFINCS root model.
        monkeypatch: Pytest fixture to set whether the model uses subgrid.
        subgrid: Whether the SFINCS model uses subgrid.
    """
    monkeypatch.setattr(SFINCSRootModel, "is_subgrid", property(lambda self: subgrid))
    root_model: SFINCSRootModel = SFINCSRootModel(
        tmp_path, "inland_subbasin_1", logger=logging.getLogger("test")
    )
    variable: str = "zsmax" if subgrid else "hmax"

    progress_log: str = (
        "---------- Starting simulation -----------\n\n"
        "   0% complete,       - s remaining ...\n"
        "  50% complete,    23.1 s remaining ...\n"
    )
    finished_log: str = progress_log + (
        " 100% complete,     0.0 s remaining ...\n\n"
        "---------- Simulation finished -----------\n\n"
        " Total time                   :     59.835\n\n"
        " Average time step (s)  :      4.556\n\n"
        "----------- Closing off SFINCS -----------\n"
    )

    def write_simulation(
        simulation_name: str, n_timemax: int, var: str, log: str | None
    ) -> None:
        folder: Path = root_model.get_simulation_path(simulation_name)
        folder.mkdir(parents=True)
        xr.Dataset(
            {var: (("timemax", "n", "m"), np.ones((n_timemax, 2, 3)))}
        ).to_netcdf(folder / "sfincs_map.nc", unlimited_dims=["timemax"])
        if log is not None:
            (folder / "sfincs.log").write_text(log)

    write_simulation("finished", 1, variable, finished_log)
    write_simulation("interrupted", 0, variable, progress_log)
    # SFINCS writes a maximum output step at the start, so an interrupted
    # simulation can have a complete looking map file
    write_simulation("interrupted_with_map", 1, variable, progress_log)
    write_simulation("no_log", 1, variable, None)
    write_simulation("empty_log", 1, variable, "")
    write_simulation("other_variable", 1, "other", finished_log)
    corrupt_folder: Path = root_model.get_simulation_path("corrupt")
    corrupt_folder.mkdir(parents=True)
    (corrupt_folder / "sfincs_map.nc").write_bytes(b"not a netcdf file")
    (corrupt_folder / "sfincs.log").write_text(finished_log)

    assert root_model.has_completed_simulation("finished")
    assert not root_model.has_completed_simulation("interrupted")
    assert not root_model.has_completed_simulation("interrupted_with_map")
    assert not root_model.has_completed_simulation("no_log")
    assert not root_model.has_completed_simulation("empty_log")
    assert not root_model.has_completed_simulation("other_variable")
    assert not root_model.has_completed_simulation("corrupt")
    assert not root_model.has_completed_simulation("missing")


def test_reuse_disabled(tmp_path: Path) -> None:
    """Test that simulations are never reused when reuse_floodmaps is false.

    Args:
        tmp_path: Temporary output folder.
    """
    floods: Floods = make_floods(tmp_path)
    floods.config["reuse_floodmaps"] = False
    tiles: list = []
    assert not floods._reuse_max_flood_depth(
        sfincs_root_model=None,  # ty: ignore[invalid-argument-type]
        simulation_name="rp_2",
        tile_path=tmp_path / "tile.zarr",
        tiles=tiles,
    )
    assert tiles == []
