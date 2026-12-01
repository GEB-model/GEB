"""Tests for the SFINCS flood model and its integration in GEB."""

import logging
import math
import os
from datetime import datetime
from pathlib import Path
from typing import Any
from unittest.mock import MagicMock

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from shapely.geometry import LineString

from geb.cli import CONFIG_DEFAULT
from geb.geb_types import TwoDArrayFloat64, TwoDArrayInt32
from geb.hazards.event import Event
from geb.hazards.floods import (
    create_river_graph,
    group_subbasins,
    sfincs as sfincs_module,
)
from geb.hazards.floods.sfincs import SFINCSRootModel
from geb.hazards.floods.workflows.initial_water_level import (
    calculate_initial_water_volume,
)
from geb.hazards.floods.workflows.utils import get_start_point
from geb.model import GEBModel
from geb.runner import parse_config, run_model_with_method
from geb.workflows.io import WorkingDirectory, read_geom, read_zarr

from ...testconfig import IN_GITHUB_ACTIONS, output_folder, tmp_folder

working_directory: Path = tmp_folder / "model"
TEST_MODEL_NAME: str = "test_model"
SFINCS_PLOT_FOLDER: Path = output_folder / "sfincs"
SFINCS_PLOT_FOLDER.mkdir(exist_ok=True, parents=True)

logger = logging.getLogger(__name__)


def plot_flood_map(flood_map: xr.DataArray, name: str) -> None:
    """Plot a flood map and save it to the SFINCS plot folder.

    Args:
        flood_map: The flood map to plot.
        name: The name of the plot file.
    """
    fig, ax = plt.subplots(figsize=(10, 6))
    flood_map.plot(ax=ax)  # ty:ignore[missing-argument]
    plt.savefig(SFINCS_PLOT_FOLDER / f"{name}.png")


@pytest.fixture
def geb_model() -> GEBModel:
    """A GEB model instance with SFINCS instance.

    Returns:
        A GEB model instance with SFINCS instance.
    """
    with WorkingDirectory(working_directory):
        config: dict[str, Any] = parse_config(CONFIG_DEFAULT)
        config["hazards"]["floods"]["simulate"] = True
        model: GEBModel = run_model_with_method(
            config=config, method=None, close_after_run=False
        )
        model.run(initialize_only=True)
        model.hydrology.routing.update_return_periods()
    return model


def create_discharge_timeseries(
    geb_model: GEBModel,
    start_time: datetime,
    end_time: datetime,
    discharge_value_m3_per_s: float,
) -> tuple[gpd.GeoDataFrame, pd.DataFrame]:
    """Create a constant discharge timeseries for all river nodes.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
        start_time: The start time of the timeseries.
        end_time: The end time of the timeseries.
        discharge_value_m3_per_s: The constant discharge value to use for all nodes (m³/s).

    Returns:
        A tuple with the nodes and the timeseries.
    """
    nodes: gpd.GeoDataFrame = geb_model.hydrology.routing.get_active_rivers().copy()
    nodes["geometry"] = nodes["geometry"].apply(get_start_point)
    nodes.index = list(np.arange(1, len(nodes) + 1))
    timeseries: pd.DataFrame = pd.DataFrame(
        {
            "time": pd.date_range(start=start_time, end=end_time, freq="h"),
            **{node_id: discharge_value_m3_per_s for node_id in nodes.index},
        }
    ).set_index("time")
    return nodes, timeseries


def build_sfincs(
    geb_model: GEBModel,
    subgrid: bool,
    subbasins: gpd.GeoDataFrame,
    name: str,
    rivers: gpd.GeoDataFrame,
    coastal: bool = False,
    **kwargs: Any,
) -> SFINCSRootModel:
    """Build a SFINCS model instance, including the static grids and configuration.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
        subgrid: Whether to use subgrid pixels in the SFINCS model.
        subbasins: A GeoDataFrame defining the subbasins to build the SFINCS model for.
        name: The name of the SFINCS model. Used for the folder name.
        rivers: A GeoDataFrame with the river network.
        coastal: Whether to include coastal cells in the SFINCS model.
        **kwargs: Additional keyword arguments to pass to the SFINCS model build method.

    Returns:
        A SFINCS model instance with static grids and configuration written.
    """
    with SFINCSRootModel(tmp_folder / "SFINCS", name, logger=logger) as sfincs_model:
        DEM_config: list[dict[str, str | Path | xr.DataArray | xr.Dataset]] = (
            geb_model.hazard_driver.floods.DEM_config.copy()
        )
        for entry in DEM_config:
            if "elevation" not in entry:
                entry["elevation"] = read_zarr(
                    geb_model.model.files["other"][entry["path"]]
                ).to_dataset(name="elevation")

        sfincs_model.build(
            subbasins=subbasins,
            DEMs=DEM_config,
            rivers=rivers,
            mannings=geb_model.hazard_driver.floods.mannings,
            grid_size_multiplier=10,
            subgrid=subgrid,
            nr_subgrid_pixels=None,
            custom_rivers_to_burn=read_geom(
                geb_model.files["geom"]["routing/custom_rivers"]
            )
            if "routing/custom_rivers" in geb_model.files["geom"]
            else None,
            coastal=coastal,
            overwrite=True,
            write_figures=True,
            **kwargs,
        )
        geb_model.close()

        assert (sfincs_model.path / "sfincs.crs").exists()
        if subgrid:
            assert (sfincs_model.path / "sfincs_subgrid.nc").exists()
        else:
            assert (sfincs_model.path / "sfincs.dep").exists()

        return sfincs_model


def create_sfincs_models(
    geb_model: GEBModel,
    subbasins: gpd.GeoDataFrame,
    rivers: gpd.GeoDataFrame,
    split: bool,
    subgrid: bool = False,
) -> list[SFINCSRootModel]:
    """Create a list of SFINCS models based on whether to split the region.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
        subbasins: The subbasins GeoDataFrame.
        rivers: The rivers GeoDataFrame.
        split: Whether to split the region into multiple models.
        subgrid: Whether to use subgrid pixels in the SFINCS models.

    Returns:
        A list of SFINCSRootModel instances.
    """
    if split:
        river_graph = create_river_graph(
            geb_model.hydrology.routing.get_active_rivers()
        )

        # 2e8 nicely splits the test area into 2 parts. If changing the test area, this value
        # may need to be adjusted.
        grouped_subbasins = group_subbasins(river_graph, max_area_m2=2e8)
        assert len(grouped_subbasins) > 1, (
            "For testing splitting, need multiple groups."
        )

        sfincs_models: list[SFINCSRootModel] = []
        for group_id, group in grouped_subbasins.items():
            group_with_downstream_basins = set(group) | set(
                rivers.loc[rivers.index.isin(group)]["downstream_ID"]
            )
            outflow_basins = group_with_downstream_basins - set(group)
            subbasins_group = subbasins[
                subbasins.index.isin(group_with_downstream_basins)
            ].copy()
            subbasins_group["is_downstream_outflow"] = False
            subbasins_group.loc[
                subbasins_group.index.isin(outflow_basins),
                "is_downstream_outflow",
            ] = True

            rivers_group = rivers.copy()
            rivers_group["is_downstream_outflow"] = False
            rivers_group["is_further_downstream_outflow"] = False
            for outflow_basin_id in outflow_basins:
                if outflow_basin_id in rivers_group.index:
                    rivers_group.loc[outflow_basin_id, "is_downstream_outflow"] = True
                    further_downstream_river = rivers_group.loc[
                        outflow_basin_id, "downstream_ID"
                    ]
                    while further_downstream_river != -1:
                        rivers_group.loc[
                            further_downstream_river, "is_further_downstream_outflow"
                        ] = True
                        further_downstream_river = rivers_group.loc[
                            further_downstream_river, "downstream_ID"
                        ]
            rivers_group.loc[
                rivers_group["is_downstream_outflow"]
                & rivers_group["is_further_downstream_outflow"],
                "is_further_downstream_outflow",
            ] = False

            sfincs_model: SFINCSRootModel = build_sfincs(
                geb_model,
                subgrid=subgrid,
                subbasins=subbasins_group,
                name=f"test_group_{group_id}",
                rivers=rivers_group,
            )
            sfincs_models.append(sfincs_model)

    else:
        sfincs_models: list[SFINCSRootModel] = [
            build_sfincs(
                geb_model,
                subgrid=subgrid,
                subbasins=subbasins,
                name=TEST_MODEL_NAME,
                rivers=rivers,
            )
        ]

    return sfincs_models


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
@pytest.mark.parametrize(
    ["split", "geographic", "subgrid"],
    [
        (False, True, False),
        (True, True, False),
        (False, False, False),
        (False, False, True),
    ],
)
def test_accumulated_runoff(
    geb_model: GEBModel, split: bool, geographic: bool, subgrid: bool
) -> None:
    """Test SFINCS with accumulated runoff forcing.

    Args:
        geb_model: A GEB model instance with SFINCS instance.
        split: Whether to split the domain into multiple SFINCS models for testing.
        geographic: Whether to use geographic coordinates (lat/lon) or projected coordinates.
        subgrid: Whether to use subgrid pixels in the SFINCS model.
    """
    with WorkingDirectory(working_directory):
        start_time: datetime = datetime(2000, 1, 1, 0)
        end_time: datetime = datetime(2000, 1, 10, 0)

        if not geographic:
            geb_model.hazard_driver.floods.DEM_config

            dem: xr.DataArray = read_zarr(
                geb_model.model.files["other"][
                    geb_model.hazard_driver.floods.DEM_config[0]["path"]
                ]
            )

            geb_model.hazard_driver.floods.DEM_config[0]["elevation"] = (
                dem.rio.reproject(
                    dst_crs=dem.rio.estimate_utm_crs(),
                ).to_dataset(name="elevation")
            )

        subbasins = read_geom(geb_model.model.files["geom"]["routing/subbasins"])
        rivers = geb_model.hydrology.routing.var.rivers
        sfincs_models: list[SFINCSRootModel] = create_sfincs_models(
            geb_model, subbasins, rivers, split
        )

        runoff_rate_mm_per_hr: float = 1.0  # mm/hr
        runoff_rate_m_per_hr: float = runoff_rate_mm_per_hr / 1000.0

        runoff_m: TwoDArrayFloat64 = geb_model.hydrology.grid.decompress(
            np.full(
                geb_model.hydrology.grid.compressed_size,
                runoff_rate_m_per_hr,
                dtype=np.float64,
            ),
            fillvalue=0.0,
        )

        runoff_m: xr.DataArray = xr.DataArray(
            runoff_m,
            dims=["y", "x"],
            coords={
                "y": geb_model.hydrology.grid.lat,
                "x": geb_model.hydrology.grid.lon,
            },
        )

        # repeat for all timesteps
        runoff_m: xr.DataArray = runoff_m.expand_dims(
            time=pd.date_range(start=start_time, end=end_time, freq="h")
        )
        runoff_m: xr.DataArray = runoff_m.rio.write_crs(4326)

        river_ids = geb_model.hydrology.grid.decompress(
            geb_model.hydrology.routing.var.river_ids, fillvalue=-1
        )
        river_ids_no_waterbodies_removed = geb_model.hydrology.grid.decompress(
            geb_model.hydrology.routing.var.river_ids_no_waterbodies_removed,
            fillvalue=-1,
        )

        basin_ids: TwoDArrayInt32 = geb_model.hydrology.grid.load2d(
            geb_model.files["grid"]["routing/basin_ids"], compress=False
        )
        upstream_area = geb_model.hydrology.grid.load2d(
            geb_model.files["grid"]["routing/upstream_area_m2"], compress=False
        )

        cell_area = geb_model.hydrology.grid.decompress(
            geb_model.hydrology.grid.var.cell_area
        )

        total_flood_volume_across_models: float = 0.0
        total_outflow_volume_across_models: float = 0.0
        total_discharge_volume_across_models: float = 0.0
        for sfincs_model in sfincs_models:
            event = Event(
                kind="flood",
                name=f"accumulated_runoff_forcing_{sfincs_model.name}",
                start_time=start_time,
                end_time=end_time,
                create_final_intensity_map=True,
            )
            with sfincs_model.create_simulation(
                event=event,
                spinup_seconds=0,
                write_figures=True,
            ) as simulation:
                simulation.set_accumulated_runoff_forcing(
                    runoff_m=runoff_m,
                    river_network=geb_model.hydrology.routing.river_network,
                    river_ids=river_ids,
                    river_ids_no_waterbodies_removed=river_ids_no_waterbodies_removed,
                    basin_ids=basin_ids,
                    upstream_area=upstream_area,
                    cell_area=cell_area,
                )

                if simulation.sfincs_root_model.has_inflow:
                    inflow_rivers: gpd.GeoDataFrame = (
                        simulation.sfincs_root_model.inflow_rivers
                    )
                    date_range = pd.date_range(
                        event.start_time,
                        event.end_time,
                        freq="h",
                        inclusive="both",
                    )

                    discharge_m3_per_s: float = 10
                    timeseries = pd.DataFrame(
                        data=np.full(
                            (len(date_range), len(inflow_rivers)),
                            discharge_m3_per_s,
                            dtype=np.float32,
                        ),
                        columns=inflow_rivers.index,
                        index=date_range,
                    )

                    simulation.set_river_inflow(timeseries)
                    discharge_m3 = (
                        (event.end_time - event.start_time).total_seconds()
                        * discharge_m3_per_s
                        * len(inflow_rivers)
                    )
                else:
                    discharge_m3 = 0.0

            assert (simulation.path / "sfincs.dis").exists()
            assert (simulation.path / "sfincs.src").exists()

            assert simulation.has_outflow_boundary()

            simulation.run(gpu=False)
            flood_depth = simulation.read_final_flood_depth(
                minimum_flood_depth=0.00, area_of_interest="all"
            )
            total_flood_volume = simulation.get_flood_volume(flood_depth)
            total_outflow_volume: float = simulation.get_outflow_volume()
            assert total_outflow_volume > 0.0

            basin_id_grid = geb_model.hydrology.grid.load2d(
                geb_model.files["grid"]["routing/basin_ids"], compress=False
            )

            active_rivers = sfincs_model.active_rivers[
                ~sfincs_model.active_rivers["is_downstream_outflow"]
            ]
            valid_cells = np.isin(basin_id_grid, active_rivers.index)

            total_runoff_volume: float = (
                runoff_rate_m_per_hr
                * np.nansum((valid_cells * cell_area))
                * ((end_time - start_time).total_seconds() / 3600.0)
            )

            # Use tracked volumes from the simulation
            total_discharge_volume_m3: float = simulation.total_discharge_volume_m3

            # compare to total discharge volume
            assert math.isclose(
                total_flood_volume + total_outflow_volume,
                total_discharge_volume_m3,
                abs_tol=0,
                rel_tol=0.01,
            )

            assert math.isclose(
                total_flood_volume + total_outflow_volume,
                total_runoff_volume + discharge_m3,
                abs_tol=0,
                rel_tol=0.02,
            )

            total_flood_volume_across_models += total_flood_volume
            total_outflow_volume_across_models += total_outflow_volume
            total_discharge_volume_across_models += discharge_m3

            simulation.cleanup()
            sfincs_model.cleanup()

        if split:
            total_runoff_volume: float = (
                runoff_rate_m_per_hr
                * np.nansum(cell_area)
                * ((end_time - start_time).total_seconds() / 3600.0)
            )

            assert math.isclose(
                total_flood_volume_across_models + total_outflow_volume_across_models,
                total_runoff_volume + total_discharge_volume_across_models,
                abs_tol=0,
                rel_tol=0.05,
            )


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
@pytest.mark.parametrize(
    "use_gpu",
    [False] + ([True] if os.getenv("GEB_TEST_GPU", "no") == "yes" else []),
)
def test_discharge_from_nodes(geb_model: GEBModel, use_gpu: bool) -> None:
    """Test SFINCS with discharge forcing from river nodes.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
        use_gpu: Whether to use the GPU for the simulation.
    """
    with WorkingDirectory(working_directory):
        start_time: datetime = datetime(2000, 1, 1, 0)
        end_time: datetime = datetime(2000, 1, 8, 0)

        subbasins = read_geom(geb_model.model.files["geom"]["routing/subbasins"])
        sfincs_model = build_sfincs(
            geb_model,
            subgrid=False,
            subbasins=subbasins,
            name=TEST_MODEL_NAME,
            rivers=geb_model.hydrology.routing.var.rivers,
        )

        event = Event(
            kind="flood",
            name="nodes_forcing_test",
            start_time=start_time,
            end_time=end_time,
            create_final_intensity_map=True,
        )
        simulation = sfincs_model.create_simulation(
            event=event,
        )

        nodes, timeseries = create_discharge_timeseries(
            geb_model, start_time, end_time, discharge_value_m3_per_s=10.0
        )

        simulation.set_discharge_forcing_from_nodes(
            nodes=nodes,
            timeseries=timeseries,
        )

        assert (simulation.path / "sfincs.dis").exists()
        assert (simulation.path / "sfincs.src").exists()

        assert simulation.has_outflow_boundary()

        simulation.run(gpu=use_gpu)
        flood_depth = simulation.read_final_flood_depth(
            minimum_flood_depth=0.00, area_of_interest="all"
        )
        total_flood_volume = simulation.get_flood_volume(flood_depth)
        total_outflow_volume: float = simulation.get_outflow_volume()
        assert total_outflow_volume > 0.0

        # compare to total discharge volume
        assert math.isclose(
            total_flood_volume + total_outflow_volume,
            simulation.total_discharge_volume_m3,
            abs_tol=0,
            rel_tol=0.01,
        )

        simulation.cleanup()
        sfincs_model.cleanup()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_setup_thin_dams(geb_model: GEBModel) -> None:
    """Test setting up thin dams in the SFINCS ModFlow groundwater model.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
    """
    with WorkingDirectory(working_directory):
        subbasins = read_geom(geb_model.model.files["geom"]["routing/subbasins"])
        sfincs_model = build_sfincs(
            geb_model,
            subgrid=False,
            subbasins=subbasins,
            name=TEST_MODEL_NAME,
            rivers=geb_model.hydrology.routing.var.rivers,
        )

        # create vertical dam, halfway along the x-axis of the region
        minx, miny, maxx, maxy = subbasins.total_bounds
        mid_x = (minx + maxx) / 2
        vertical_line = gpd.GeoSeries([LineString([(mid_x, miny), (mid_x, maxy)])])
        vertical_dam = gpd.GeoDataFrame(geometry=vertical_line, crs=subbasins.crs)

        # create another dam, horizontal this time
        mid_y = (miny + maxy) / 2
        horizontal_line = gpd.GeoSeries([LineString([(minx, mid_y), (maxx, mid_y)])])
        horizontal_dam = gpd.GeoDataFrame(geometry=horizontal_line, crs=subbasins.crs)

        # combine both dams into one GeoDataFrame
        multiple_dams: gpd.GeoDataFrame = pd.concat(
            [vertical_dam, horizontal_dam], ignore_index=True
        )  # ty:ignore[invalid-assignment]

        start_time: datetime = datetime(2000, 1, 1, 0)
        end_time: datetime = datetime(2000, 1, 10, 0)

        nodes, timeseries = create_discharge_timeseries(
            geb_model, start_time, end_time, discharge_value_m3_per_s=10.0
        )

        # simulation without dam
        event_no_dam = Event(
            kind="flood",
            name="thin_dams_test_no_dam",
            start_time=start_time,
            end_time=end_time,
            create_final_intensity_map=True,
        )
        simulation_without_dam = sfincs_model.create_simulation(
            event=event_no_dam,
        )

        simulation_without_dam.set_discharge_forcing_from_nodes(
            nodes=nodes,
            timeseries=timeseries,
        )

        assert not (simulation_without_dam.path / "sfincs.thd").exists()

        simulation_without_dam.run(gpu=False)
        flood_depth_without_dam = simulation_without_dam.read_final_flood_depth(
            minimum_flood_depth=0.00, area_of_interest="all"
        )

        plot_flood_map(flood_depth_without_dam, "flood_depth_no_dam")

        # simulation with dam
        event_dam = Event(
            kind="flood",
            name="thin_dams_test",
            start_time=start_time,
            end_time=end_time,
            create_final_intensity_map=True,
        )
        simulation_with_dam = sfincs_model.create_simulation(
            event=event_dam,
        )
        simulation_with_dam.setup_thin_dams(vertical_dam)

        simulation_with_dam.set_discharge_forcing_from_nodes(
            nodes=nodes,
            timeseries=timeseries,
        )

        assert (simulation_with_dam.path / "sfincs.thd").exists()

        simulation_with_dam.run(gpu=False)
        flood_depth_with_dam = simulation_with_dam.read_final_flood_depth(
            minimum_flood_depth=0.00, area_of_interest="all"
        )

        plot_flood_map(flood_depth_with_dam, "flood_depth_with_dam")

        # simulation with multiple dams
        event_multiple_dams = Event(
            kind="flood",
            name="thin_dams_test_multiple_dams",
            start_time=start_time,
            end_time=end_time,
            create_final_intensity_map=True,
        )
        simulation_with_multiple_dams = sfincs_model.create_simulation(
            event=event_multiple_dams,
        )

        simulation_with_multiple_dams.setup_thin_dams(multiple_dams)
        simulation_with_multiple_dams.set_discharge_forcing_from_nodes(
            nodes=nodes,
            timeseries=timeseries,
        )

        assert (simulation_with_multiple_dams.path / "sfincs.thd").exists()

        simulation_with_multiple_dams.run(gpu=False)
        flood_depth_with_multiple_dams = (
            simulation_with_multiple_dams.read_final_flood_depth(
                minimum_flood_depth=0.00, area_of_interest="all"
            )
        )

        plot_flood_map(flood_depth_with_multiple_dams, "flood_depth_with_multiple_dams")

        # check that flood depths are different in all comparisons
        assert not flood_depth_with_dam.equals(flood_depth_without_dam)
        assert not flood_depth_with_multiple_dams.equals(flood_depth_without_dam)
        assert not flood_depth_with_multiple_dams.equals(flood_depth_with_dam)

        sfincs_model.cleanup()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_read(geb_model: GEBModel) -> None:
    """Test reading SFINCS output files.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
    """
    with WorkingDirectory(working_directory):
        subbasins = read_geom(geb_model.model.files["geom"]["routing/subbasins"])
        sfincs_model_build = build_sfincs(
            geb_model,
            subgrid=False,
            subbasins=subbasins,
            name=TEST_MODEL_NAME,
            rivers=geb_model.hydrology.routing.var.rivers,
        )

        sfincs_model_read: SFINCSRootModel = SFINCSRootModel(
            tmp_folder / "SFINCS", name=TEST_MODEL_NAME, logger=logger
        ).read()

        # assert that both models have the same attributes
        assert sfincs_model_build.path == sfincs_model_read.path
        assert sfincs_model_build.name == sfincs_model_read.name
        if sfincs_model_build.is_geographic:
            xr.testing.assert_equal(
                sfincs_model_build.cell_area_m2,
                sfincs_model_read.cell_area_m2,
            )
        else:
            assert isinstance(sfincs_model_read.cell_area_m2, xr.DataArray)
            assert isinstance(sfincs_model_build.cell_area_m2, xr.DataArray)
            assert (
                sfincs_model_build.cell_area_m2 == sfincs_model_read.cell_area_m2
            ).all()
        assert sfincs_model_build.path == sfincs_model_read.path
        for col in sfincs_model_build.rivers.columns:
            assert sfincs_model_build.rivers[col].equals(sfincs_model_read.rivers[col])
        assert sfincs_model_build.rivers.equals(sfincs_model_read.rivers)
        assert sfincs_model_build.subbasins.equals(sfincs_model_read.subbasins)
        assert sfincs_model_build.sfincs_model.cross_sections.data.geom_equals_exact(
            sfincs_model_read.sfincs_model.cross_sections.data, tolerance=1e-5
        ).all()

        for key, value in sfincs_model_build.sfincs_model.config.data:
            assert getattr(sfincs_model_build.sfincs_model.config.data, key) == value

        sfincs_model_read.cleanup()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
# without subgrid, burn_rivers on this branch does not derive initial water levels
@pytest.mark.parametrize("subgrid", [True])
def test_initial_water_level(geb_model: GEBModel, subgrid: bool) -> None:
    """Test setting initial water levels in river cells for both subgrid and non-subgrid modes.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
        subgrid: Whether to use subgrid in SFINCS.
    """
    with WorkingDirectory(working_directory):
        subbasins = read_geom(geb_model.model.files["geom"]["routing/subbasins"])
        rivers = geb_model.hydrology.routing.var.rivers
        sfincs_model: SFINCSRootModel = build_sfincs(
            geb_model,
            subgrid=subgrid,
            subbasins=subbasins,
            name=f"test_ini_subgrid_{subgrid}",
            rivers=rivers,
        )

        assert sfincs_model.is_subgrid is subgrid
        assert (sfincs_model.path / "river_initial_water_level.zarr").exists()

        ini: xr.DataArray = sfincs_model.river_initial_water_level
        ini_from_disk: xr.DataArray = read_zarr(
            sfincs_model.path / "river_initial_water_level.zarr"
        )
        xr.testing.assert_equal(ini, ini_from_disk)

        filled_mask: np.ndarray = ini.notnull().values
        filled_cells: int = int(filled_mask.sum())
        assert filled_cells > 0, (
            "Expected burned river cells to have initial water levels"
        )
        # All cells with initial water level must be active cells (mask == 1) and above bed elevation
        assert np.all(sfincs_model.mask.values[filled_mask] == 1)
        assert np.all(
            ini.values[filled_mask] > sfincs_model.bed_elevation.values[filled_mask]
        )

        start_time: datetime = datetime(2000, 1, 1, 0)
        end_time: datetime = datetime(2000, 1, 2, 0)
        event = Event(
            kind="flood",
            name=f"test_ini_{subgrid}",
            start_time=start_time,
            end_time=end_time,
            create_final_intensity_map=True,
        )

        with sfincs_model.create_simulation(event=event) as simulation:
            assert simulation.is_subgrid is subgrid
            ini_set = simulation.set_river_initial_water_level()
            xr.testing.assert_equal(ini_set, ini)
            assert (simulation.path / "sfincs.ini").exists()
            assert simulation.total_initial_water_volume_m3 > 0.0
            assert (
                simulation.total_discharge_volume_m3
                >= simulation.total_initial_water_volume_m3
            )

            calculated_volume: float = simulation.get_initial_water_volume(
                initial_level=ini,
            )
            assert math.isclose(
                calculated_volume,
                simulation.total_initial_water_volume_m3,
                rel_tol=1e-5,
            )

            if not simulation.is_subgrid:
                calculated_volume_workflow: float = calculate_initial_water_volume(
                    initial_level=ini,
                    cell_area_coarse=simulation.sfincs_root_model.cell_area_m2,
                    bed_elevation=simulation.bed_elevation,
                )
                assert math.isclose(
                    calculated_volume_workflow,
                    simulation.total_initial_water_volume_m3,
                    rel_tol=1e-5,
                )

        sfincs_model.cleanup()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_coastal_waterlevel_forcing(geb_model: GEBModel) -> None:
    """Test SFINCS with coastal water level forcing.

    Args:
        geb_model: A GEB model instance with SFINCS configured.
    """
    with WorkingDirectory(working_directory):
        start_time: datetime = datetime(2000, 1, 1, 0)
        end_time: datetime = datetime(2000, 1, 2, 0)

        subbasins = read_geom(geb_model.model.files["geom"]["routing/subbasins"])
        sfincs_model = build_sfincs(
            geb_model,
            subgrid=False,
            subbasins=subbasins,
            name=TEST_MODEL_NAME,
            rivers=geb_model.hydrology.routing.var.rivers,
            coastal=True,
            coastal_boundary_exclude_mask=None,
            low_elevation_coastal_zone_mask=gpd.GeoDataFrame(
                columns=["geometry"],
                geometry=[
                    read_geom(
                        geb_model.model.files["geom"]["routing/subbasins"]
                    ).union_all()
                ],
                crs=subbasins.crs,
            ),
            maximum_elevation_for_coastal_boundary_cells_m=10_000,
        )

        event = Event(
            kind="flood",
            name="coastal_forcing_test",
            start_time=start_time,
            end_time=end_time,
            create_final_intensity_map=True,
        )
        simulation = sfincs_model.create_simulation(
            event=event,
        )

        rivers = sfincs_model.rivers.copy().reset_index()
        downstream_outflow = rivers[rivers["is_downstream_outflow"]].iloc[:1].copy()
        downstream_outflow["geometry"] = downstream_outflow["geometry"].apply(
            get_start_point
        )

        # SFINCS needs locations in its own CRS for the manual elevation check
        downstream_outflow = downstream_outflow.to_crs(sfincs_model.sfincs_model.crs)

        # Get elevation at these points
        elevation = sfincs_model.elevation.sel(
            x=xr.DataArray(downstream_outflow.geometry.x, dims="points"),
            y=xr.DataArray(downstream_outflow.geometry.y, dims="points"),
            method="nearest",
        ).values

        water_level_m = np.nanmax(elevation) + 5.0

        timeseries = pd.DataFrame(
            {
                "time": pd.date_range(start=start_time, end=end_time, freq="h"),
                **{i: water_level_m for i in downstream_outflow.index},
            }
        ).set_index("time")

        simulation.set_coastal_waterlevel_forcing(
            locations=downstream_outflow,
            timeseries=timeseries,
        )

        assert (simulation.path / "sfincs.bnd").exists()
        assert (simulation.path / "sfincs.bzs").exists()

        simulation.run(gpu=False)
        flood_depth = simulation.read_final_flood_depth(
            minimum_flood_depth=0.00, area_of_interest="all"
        )

        total_flood_volume = simulation.get_flood_volume(flood_depth)
        total_outflow_volume: float = simulation.get_outflow_volume()
        assert total_flood_volume > 0, "No flooding occurred"
        assert total_outflow_volume < 0, (
            "Expected net coastal inflow (negative outflow)"
        )
        assert math.isclose(
            total_flood_volume,
            -total_outflow_volume,
            abs_tol=0,
            rel_tol=0.02,
        )

        plot_flood_map(flood_depth, "flood_depth_coastal_test")

        simulation.cleanup()
        sfincs_model.cleanup()


@pytest.mark.parametrize("write_figures", [False, True])
def test_return_period_outputs_use_run_output_root(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, write_figures: bool
) -> None:
    """Keep return-period artifacts out of a shared SFINCS root model.

    Args:
        tmp_path: Temporary directory used for shared and run-specific outputs.
        monkeypatch: Pytest fixture for replacing file and plotting operations.
        write_figures: Whether diagnostic figures should be generated.

    """
    shared_root: Path = tmp_path / "shared"
    run_output_root: Path = tmp_path / "run" / "SFINCS" / "inland"
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {"is_downstream_outflow": [False]},
        geometry=[LineString([(0, 0), (1, 1)])],
        index=[1],
        crs="EPSG:4326",
    )
    root_model: SFINCSRootModel = SFINCSRootModel(shared_root, "inland", logger=logger)
    root_model._rivers = rivers.copy()
    root_model._subbasins = gpd.GeoDataFrame(
        geometry=[LineString([(0, 0), (1, 1)])],
        index=rivers.index,
        crs=rivers.crs,
    )
    return_period_rivers: gpd.GeoDataFrame = rivers.copy()
    return_period_rivers["Q_2"] = 10.0
    assign_return_periods_mock: MagicMock = MagicMock(return_value=return_period_rivers)
    hydrograph_mock: MagicMock = MagicMock(
        return_value=pd.DataFrame(
            {"discharge": [10.0]},
            index=pd.DatetimeIndex([pd.Timestamp("2024-01-01")]),
        )
    )
    export_rivers_mock: MagicMock = MagicMock()

    monkeypatch.setattr(root_model, "assign_return_periods", assign_return_periods_mock)
    monkeypatch.setattr(
        sfincs_module, "create_hydrograph_from_discharge_shape", hydrograph_mock
    )
    monkeypatch.setattr(sfincs_module, "export_rivers", export_rivers_mock)

    root_model.estimate_discharge_for_return_periods(
        discharge_by_river=pd.DataFrame(
            {1: [1.0]}, index=pd.DatetimeIndex([pd.Timestamp("2024-01-01")])
        ),
        return_periods=[2],
        write_figures=write_figures,
        hydrograph_shape="direct",
        output_root=run_output_root,
    )

    if write_figures:
        assert assign_return_periods_mock.call_args.kwargs["output_directory"] == (
            run_output_root / "figures" / "return_periods"
        )
        assert hydrograph_mock.call_args.kwargs["output_path"] == (
            run_output_root / "figures" / "hydrograph_shapes"
        )
    else:
        assert assign_return_periods_mock.call_args.kwargs["output_directory"] is None
        assert hydrograph_mock.call_args.kwargs["output_path"] is None
        assert not (run_output_root / "figures").exists()
    assert export_rivers_mock.call_args.args[0] == run_output_root
    assert run_output_root.exists()
    assert not (shared_root / "inland" / "rivers_return_periods.geoparquet").exists()
    assert not (shared_root / "inland" / "figures").exists()
