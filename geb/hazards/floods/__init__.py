"""Class to setup, run, and post-process the SFINCS hydrodynamic model."""

import gc
import tempfile
from collections import deque
from copy import deepcopy
from datetime import timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Iterable, Literal

import geopandas as gpd
import matplotlib.pyplot as plt
import networkx as nx
import numpy as np
import pandas as pd
import xarray as xr
from matplotlib.colors import LinearSegmentedColormap
from shapely.geometry.point import Point

from geb.geb_types import (
    TwoDArrayFloat32,
)
from geb.hazards.event import Event
from geb.hazards.floods.workflows.utils import (
    SpilledRaster,
    get_start_point,
    is_sfincs_simulation_finished,
    merge_spilled_rasters_max,
    read_flood_depth,
)
from geb.hydrology.routing import (
    get_discharge_per_river,
)
from geb.module import Module
from geb.store import Bucket
from geb.workflows.io import read_geom, read_table

from ...hydrology.landcovers import OPEN_WATER as OPEN_WATER, SEALED as SEALED
from ...workflows.io import (
    read_params,
    read_zarr,
    write_zarr,
)
from ...workflows.raster import reclassify
from .sfincs import (
    SFINCSRootModel,
    SFINCSSimulation,
)

if TYPE_CHECKING:
    from geb.model import GEBModel, Hydrology


def create_river_graph(rivers: gpd.GeoDataFrame) -> nx.DiGraph:
    """Creates a directed graph representation of the river network.

    Args:
        rivers: A GeoDataFrame containing the river network with downstream IDs.

    Returns:
        A directed graph (networkx DiGraph) representing the river network.
    """
    rivers_without_outflow_basin = rivers[~rivers["is_downstream_outflow"]]

    river_graph: nx.DiGraph = nx.DiGraph()
    rivers_in_network = set(rivers_without_outflow_basin.index)
    for river_id, row in rivers_without_outflow_basin.iterrows():
        river_graph.add_node(river_id, uparea_m2=row["uparea_m2"])
        downstream_id = row["downstream_ID"]

        # only add edge if downstream river is in the network and not -1 (ocean)
        if downstream_id != -1 and downstream_id in rivers_in_network:
            river_graph.add_edge(river_id, downstream_id)

    return river_graph


def group_subbasins(
    river_graph: nx.DiGraph, max_area_m2: float | int
) -> dict[int, list[int]]:
    """Groups subbasins in the river graph aiming while keeping the area of each group below max_area_m2.

    Args:
        river_graph: The river network as a directed graph (networkx DiGraph).
        max_area_m2: The maximum upstream area (in m²) allowed for each group.

    Returns:
        A dictionary mapping group IDs to lists of subbasin node IDs.
    """
    river_graph = river_graph.copy()
    # add attribute for merged nodes
    nx.set_node_attributes(
        river_graph, {node: [node] for node in river_graph.nodes}, "merged_nodes"
    )

    # for each node, derive the area of the node by excluding the area of the upstream nodes
    for node in river_graph.nodes:
        upstream_nodes = list(river_graph.predecessors(node))
        upstream_area = sum(
            river_graph.nodes[up_node]["uparea_m2"] for up_node in upstream_nodes
        )
        assert upstream_area >= 0
        river_graph.nodes[node]["area_m2"] = (
            river_graph.nodes[node]["uparea_m2"] - upstream_area
        )

    groups: dict[int, list[int]] = {}
    group_id: int = 0

    while len(river_graph.nodes) > 1:
        # get all nodes without predecessors (i.e., headwater nodes)
        headwater_nodes_to_merge = [
            (n, river_graph.nodes[n]["area_m2"])
            for n, d in river_graph.in_degree()
            if d == 0
        ]
        if not headwater_nodes_to_merge:
            break

        # sort headwater nodes by area descending
        headwater_nodes_to_merge.sort(key=lambda x: x[1], reverse=True)

        for potential_node_to_merge, _ in headwater_nodes_to_merge:
            downstream_node = list(river_graph.successors(potential_node_to_merge))
            assert len(downstream_node) == 1
            downstream_node = downstream_node[0]

            new_area_after_merge = (
                river_graph.nodes[downstream_node]["area_m2"]
                + river_graph.nodes[potential_node_to_merge]["area_m2"]
            )

            if new_area_after_merge > max_area_m2:
                groups[group_id] = river_graph.nodes[potential_node_to_merge][
                    "merged_nodes"
                ]
                river_graph.remove_node(potential_node_to_merge)
                group_id += 1
                continue

            river_graph.nodes[downstream_node]["merged_nodes"].extend(
                river_graph.nodes[potential_node_to_merge]["merged_nodes"]
            )
            river_graph.nodes[downstream_node]["area_m2"] = new_area_after_merge
            # remove node
            river_graph.remove_node(potential_node_to_merge)
            break

    # add remaining nodes as groups
    for node in river_graph.nodes:
        groups[group_id] = river_graph.nodes[node]["merged_nodes"]

    return groups


class FloodVariables(Bucket):
    """Class to hold variables for the Floods module."""

    discharge_per_timestep: deque[TwoDArrayFloat32]
    runoff_m_per_timestep: deque[TwoDArrayFloat32]


class Floods(Module):
    """The class that implements all methods to setup, run, and post-process hydrodynamic flood models.

    Args:
        model: The GEB model instance.
        n_timesteps: The number of timesteps to keep in memory for discharge calculations (default is 10).
    """

    var: FloodVariables

    def __init__(self, model: GEBModel, longest_flood_event_in_days: int = 10) -> None:
        """Initializes the Floods class.

        Args:
            model: The GEB model instance.
            longest_flood_event_in_days: The number of timesteps to keep in memory for discharge calculations (default is 10).
        """
        super().__init__(model)

        self.model: GEBModel = model
        self.config: dict[str, Any] = (
            self.model.config["hazards"]["floods"]
            if "floods" in self.model.config["hazards"]
            else {}
        )

        self.DEM_config: list[dict[str, Any]] = read_params(
            self.model.files["dict"]["hydrodynamics/DEM_config"]
        )
        for entry in self.DEM_config:
            entry["elevation"] = read_zarr(
                self.model.files["other"][entry["path"]]
            ).to_dataset(name="elevation")

        self.HRU = model.hydrology.HRU

        if self.model.simulate_hydrology:
            self.hydrology: Hydrology = model.hydrology
            self.longest_flood_event_in_days: int = longest_flood_event_in_days

            self.var.discharge_per_timestep = deque(
                maxlen=self.longest_flood_event_in_days
            )
            self.var.runoff_m_per_timestep = deque(
                maxlen=self.longest_flood_event_in_days
            )

    @property
    def name(self) -> str:
        """The name of the module."""
        return "hazard_driver.floods"

    def spinup(self) -> None:
        """Spinup method for the Floods module.

        Currently, this method does nothing as flood simulations do not require spinup.
        """
        pass

    def step(self) -> None:
        """Steps the Floods module.

        Currently, this method does nothing as flood simulations are handled in the HazardDriver.
        """
        pass

    def get_utm_zone(self, region_file: Path | str) -> str:
        """Determine the UTM zone based on the centroid of the region geometry.

        Args:
            region_file: Path to the region geometry file.

        Returns:
            The EPSG code for the UTM zone of the centroid of the region.
        """
        region: gpd.GeoDataFrame = read_geom(region_file)

        # Calculate the central longitude of the dataset
        centroid: Point = region.union_all().centroid

        # Determine the UTM zone based on the longitude
        utm_zone: int = int((centroid.x + 180) // 6) + 1

        # Determine if the data is in the Northern or Southern Hemisphere
        # The EPSG code for UTM in the northern hemisphere is EPSG:326xx (xx = zone)
        # The EPSG code for UTM in the southern hemisphere is EPSG:327xx (xx = zone)
        if centroid.y > 0:
            utm_crs: str = f"EPSG:326{utm_zone}"  # Northern hemisphere
        else:
            utm_crs: str = f"EPSG:327{utm_zone}"  # Southern hemisphere
        return utm_crs

    @property
    def base_model_path(self) -> Path | None:
        """Gets the folder from which existing SFINCS root models are read, if configured.

        Returns:
            The configured `base_model_path`, or None if root models should be built
            in (or read from) the simulation root of this model.
        """
        base_model_path: str | Path | None = self.config.get("base_model_path")
        return Path(base_model_path) if base_model_path else None

    def get_simulations_root(self, sfincs_root_model: SFINCSRootModel) -> Path:
        """Gets the folder in which simulations of a root model are stored.

        Simulations are always stored in the simulation root of the current model, also
        when the root model itself is read from `base_model_path`.

        Args:
            sfincs_root_model: The root model for which simulations are created.

        Returns:
            Path to the folder that will contain the simulation folders.
        """
        folder: Path = self.simulation_root / sfincs_root_model.name / "simulations"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def build(
        self,
        name: str,
        all_rivers: gpd.GeoDataFrame,
        subbasins: gpd.GeoDataFrame,
        coastal: bool = False,
        low_elevation_coastal_zone_mask: gpd.GeoDataFrame | None = None,
        coastal_boundary_exclude_mask: gpd.GeoDataFrame | None = None,
        initial_water_level: float | None = 0.0,
        base_model_path: Path | None = None,
    ) -> SFINCSRootModel:
        """Builds or reads a SFINCS model without any forcing.

        Before using this model, forcing must be set.

        When the model already exists and force_overwrite is False, the existing model is read.

        Args:
            name: Name of the SFINCS model (used for the model root directory).
            subbasins: The subbasins to build the SFINCS model for. The model domain is defined based on the subbasins.
            all_rivers: All rivers in the area. In contrast to the subbasins, these rivers are not used to define the model domain,
                but are only used to get the river geometries and attributes for the rivers that are included in the model domain based on the subbasins variable.
            coastal: Whether to only include coastal areas in the model.
            low_elevation_coastal_zone_mask: A GeoDataFrame defining the low elevation coastal zone to set as active cells.
            coastal_boundary_exclude_mask: GeoDataFrame defining the areas to exclude from the coastal model boundary cells.
            initial_water_level: The initial water level to initiate the model. SFINCS fills all cells below this level with water.
            base_model_path: Optional folder containing an existing SFINCS root model named `name`.
                If set, the root model is read from this folder instead of being built, and nothing is
                written to it.

        Returns:
            The built or read SFINCSRootModel instance.

        """
        if base_model_path is not None:
            # The base model is shared and must never be rebuilt or overwritten from
            # here, so it is only read. Simulations are still written to this model's
            # own simulation root (see `get_simulations_root`).
            self.model.logger.info(
                f"Reading SFINCS model '{name}' from {base_model_path}"
            )
            return SFINCSRootModel(
                base_model_path, name, logger=self.model.logger
            ).read()

        sfincs_model: SFINCSRootModel = SFINCSRootModel(
            self.simulation_root, name, logger=self.model.logger
        )

        sfincs_model.build(
            subbasins=subbasins,
            DEMs=self.DEM_config,
            rivers=all_rivers,
            mannings=self.mannings,
            grid_size_multiplier=self.config["grid_size_multiplier"],
            subgrid=self.config["subgrid"],
            nr_subgrid_pixels=self.config["subgrid_pixels"],
            low_elevation_coastal_zone_mask=low_elevation_coastal_zone_mask,
            coastal_boundary_exclude_mask=coastal_boundary_exclude_mask,
            coastal=coastal,
            initial_water_level=initial_water_level,
            custom_rivers_to_burn=read_geom(
                self.model.files["geom"]["routing/custom_rivers"]
            )
            if "routing/custom_rivers" in self.model.files["geom"]
            else None,
            overwrite=self.config["overwrite"],
            write_figures=self.config["write_figures"],
        )

        return sfincs_model

    def set_forcing(
        self,
        sfincs_model: SFINCSRootModel,
        event: Event,
        active_basins: Iterable[int],
        discharge_by_river: pd.DataFrame,
    ) -> SFINCSSimulation:
        """Sets the forcing for a SFINCS simulation.

        Depending on the forcing method in the config, either headwater point discharge
        or precipitation is used as forcing.

        Args:
            sfincs_model: The SFINCSRootModel instance to create the simulation from.
            event: An Event object containing the flood event details, including 'start_time' and 'end_time'.
            active_basins: An iterator of the active basin IDs to include in the forcing.
            discharge_by_river: A DataFrame containing the discharge data for each river.
        Returns:
            The created SFINCSSimulation instance with the forcing set.

        Raises:
            ValueError: If the forcing method is unknown.
            ValueError: If subgrid is off, as the burned rivers are detected in the subgrid DEM.
        """
        # Save the flood depth to a zarr file
        simulation: SFINCSSimulation = sfincs_model.create_simulation(
            event=event,
            simulation_root=self.get_simulations_root(sfincs_model),
            write_figures=self.config["write_figures"],
            flood_map_output_interval_seconds=self.config[
                "flood_map_output_interval_seconds"
            ],
        )

        routing_substeps: int = self.var.discharge_per_timestep[0].shape[0]
        if self.config["forcing_method"] == "headwater_points":
            forcing_grid = self.hydrology.grid.decompress(
                np.vstack(
                    list(self.var.discharge_per_timestep)
                    + [
                        self.var.discharge_per_timestep[-1][-1]
                    ]  # add last timestep again (ensuring stable forcing during last hour)
                )
            )
        elif self.config["forcing_method"] == "accumulated_runoff":
            forcing_grid = self.hydrology.grid.decompress(
                np.vstack(
                    list(self.var.runoff_m_per_timestep)
                    + [self.var.runoff_m_per_timestep[-1][-1]]
                )  # add last timestep again (ensuring stable forcing during last hour)
            )
        else:
            raise ValueError(
                f"Unknown forcing method {self.config['forcing_method']}. Supported are 'headwater_points' and 'accumulated_runoff'."
            )

        substep_size: timedelta = self.model.timestep_length / routing_substeps

        # convert the forcing grid to an xarray DataArray
        forcing_grid: xr.DataArray = xr.DataArray(
            data=forcing_grid,
            coords={
                "time": pd.date_range(
                    end=self.model.current_time
                    + self.model.timestep_length,  # end of the current timestep
                    periods=len(self.var.discharge_per_timestep) * routing_substeps + 1,
                    freq=substep_size,
                ),
                "y": self.hydrology.grid.lat,
                "x": self.hydrology.grid.lon,
            },
            dims=["time", "y", "x"],
            name="forcing",
        )

        # ensure that we have forcing data for the entire event period
        assert (
            pd.to_datetime(forcing_grid.time.values[-1]).to_pydatetime()
            >= event.end_time
        )
        assert (
            pd.to_datetime(forcing_grid.time.values[0]).to_pydatetime()
            <= event.start_time
        )

        forcing_grid: xr.DataArray = forcing_grid.rio.write_crs(self.model.crs)

        if self.config["forcing_method"] == "headwater_points":
            simulation.set_headwater_forcing_from_grid(  # ty:ignore[unresolved-attribute]
                discharge_grid=forcing_grid,
            )

        elif self.config["forcing_method"] == "accumulated_runoff":
            basin_ids = self.model.hydrology.routing.basin_ids.copy()
            basin_ids[
                ~np.isin(basin_ids, list(active_basins))
            ] = -1  # set non-active basins to -1, so that they are not included in the forcing
            simulation.set_accumulated_runoff_forcing(
                runoff_m=forcing_grid,
                river_network=self.model.hydrology.routing.river_network,
                river_ids=self.model.hydrology.grid.decompress(
                    self.model.hydrology.routing.var.river_ids, fillvalue=-1
                ),
                river_ids_no_waterbodies_removed=self.model.hydrology.grid.decompress(
                    self.model.hydrology.routing.var.river_ids_no_waterbodies_removed,
                    fillvalue=-1,
                ),
                basin_ids=basin_ids,
                upstream_area=self.model.hydrology.grid.decompress(
                    self.model.hydrology.grid.var.upstream_area
                ),
                cell_area=self.model.hydrology.grid.decompress(
                    self.model.hydrology.grid.var.cell_area
                ),
            )
        else:
            raise ValueError(
                f"Unknown forcing method {self.config['forcing_method']}. Supported are 'headwater_points' and 'accumulated_runoff'."
            )

        if simulation.sfincs_root_model.has_inflow:
            simulation.set_river_inflow(discharge_by_river=discharge_by_river)

        simulation.set_river_initial_water_level()

        return simulation

    def flood_map_path(self, event: Event) -> Path:
        """Path of the output flood map of an event.

        Args:
            event: The flood event.

        Returns:
            Path to the zarr file of the flood map in the model output folder.

        Raises:
            ValueError: If neither 'export_max_intensity' nor 'export_final_intensity'
                is True in the event.
        """
        if event.export_max_intensity:
            postfix = "_max"
        elif event.export_final_intensity:
            postfix = "_final"
        else:
            raise ValueError(
                "Either 'export_max_intensity' or 'export_final_intensity' must be True."
            )
        return (
            self.model.output_folder / "flood_maps" / (event.name + postfix + ".zarr")
        )

    def run_single_event(
        self,
        event: Event,
    ) -> None:
        """Runs a single flood event using the SFINCS model.

        Also updates the flood status of households in the model based on the flood depth results.

        Args:
            event: An Event object containing the flood event details, including 'start_time' and 'end_time'.

        Raises:
            ValueError: If neither 'export_max_intensity' nor 'export_final_intensity' is True in the event.
            ValueError: If both 'export_max_intensity' and 'export_final_intensity' are True in the event.
        """
        assert event.kind == "flood", (
            f"Expected event type 'flood', but got '{event.kind}'"
        )
        subbasins: gpd.GeoDataFrame = read_geom(
            self.model.files["geom"]["routing/subbasins"]
        )

        # first select only active rivers
        active_rivers: gpd.GeoDataFrame = (
            self.model.hydrology.routing.get_active_rivers()
        )

        # but also include downstream outflows
        rivers: gpd.GeoDataFrame = self.model.hydrology.routing.var.rivers.copy()
        simulation_rivers: gpd.GeoDataFrame = pd.concat(
            [active_rivers, rivers[rivers["is_downstream_outflow"]]]
        )
        discharge_by_river_run = self.discharge_by_river()

        subbasins_of_interest: Literal["all"] | Literal["auto"] | list[int] = deepcopy(
            self.config["subbasins"]
        )
        if isinstance(subbasins_of_interest, list) or subbasins_of_interest == "auto":
            if isinstance(subbasins_of_interest, list) and not all(
                subbasin_id in subbasins.index for subbasin_id in subbasins_of_interest
            ):
                raise ValueError(
                    f"Invalid subbasin IDs in config: {self.config['subbasins']}. Not all IDs available in config."
                )
            if subbasins_of_interest == "auto":
                max_discharge_per_river_during_event = discharge_by_river_run.loc[
                    event.start_time : event.end_time
                ].max()

                # find all basins where the discharge exceeds bankfull discharge during the event
                subbasins_where_bankful_is_exceeded = (
                    max_discharge_per_river_during_event.loc[active_rivers.index]
                    > active_rivers["return_period_2_years_daily_m3_per_s"]
                )

                # select those basins and their downstream basins for simulation
                river_graph = create_river_graph(simulation_rivers)
                subbasins_of_interest: set[int] = {
                    node_or_desc
                    for node in subbasins_where_bankful_is_exceeded[
                        subbasins_where_bankful_is_exceeded
                    ].index
                    for node_or_desc in (node, *nx.descendants(river_graph, node))
                }
            else:
                subbasins_of_interest: set[int] = set(subbasins_of_interest)

            # get the subbasins that are included in the simulation (i.e., those that are part of the subbasins of interest)
            included_subbasins: gpd.GeoDataFrame = subbasins[
                subbasins.index.isin(subbasins_of_interest)
            ]

            # get downstream subbasins of the included subbasins (but not already part of the basins themselves)
            downstream_subbasins: gpd.GeoDataFrame = subbasins[
                (
                    subbasins.index.isin(
                        rivers.loc[included_subbasins.index]["downstream_ID"]
                    )
                    & (~subbasins.index.isin(included_subbasins.index))
                )
            ]

            # reset rivers downstream outflow column
            # these values are set correctly for the normal case, but when we select
            # only part of the subbasins only the required ones must be selected
            rivers["is_downstream_outflow"] = False
            rivers["is_further_downstream_outflow"] = False

            # set downstream outflow for the downstream subbasins
            for downstream_subbasin_id in downstream_subbasins.index:
                rivers.loc[downstream_subbasin_id, "is_downstream_outflow"] = True

                further_downstream_river = rivers.loc[
                    downstream_subbasin_id, "downstream_ID"
                ]
                while further_downstream_river != -1:
                    rivers.loc[
                        further_downstream_river, "is_further_downstream_outflow"
                    ] = True
                    further_downstream_river = rivers.loc[
                        further_downstream_river, "downstream_ID"
                    ]

            # remove is_further_downstream_outflow if also is_downstream_outflow
            rivers.loc[
                rivers["is_downstream_outflow"]
                & rivers["is_further_downstream_outflow"],
                "is_further_downstream_outflow",
            ] = False

            grouped_subbasins = {0: list(included_subbasins.index)}
        elif subbasins_of_interest == "all":
            river_graph = create_river_graph(simulation_rivers)
            grouped_subbasins = group_subbasins(
                river_graph=river_graph,
                max_area_m2=1e20,  # very large to force single group only
            )
        else:
            raise ValueError(
                f"Invalid config for floods subbasins: {self.config['subbasins']}. Expected 'all' or a list of subbasin ids."
            )

        assert len(grouped_subbasins) == 1, "currently only single group supported"
        for group_id, group in grouped_subbasins.items():
            group = set(group) | set(
                simulation_rivers.loc[simulation_rivers.index.isin(group)][
                    "downstream_ID"
                ]
            )
            subbasins_group = subbasins[subbasins.index.isin(group)]

            if not subbasins_group.empty:
                sfincs_root_model: SFINCSRootModel = self.build(
                    f"group_{group_id}",
                    all_rivers=rivers,
                    subbasins=subbasins_group,
                )  # build or read the model
                sfincs_simulation: SFINCSSimulation = (
                    self.set_forcing(  # set the forcing
                        sfincs_root_model,
                        event,
                        active_basins=group,
                        discharge_by_river=discharge_by_river_run,
                    )
                )
                self.model.logger.info(
                    f"Running SFINCS for {self.model.current_time}..."
                )  # log the start of the simulation

                sfincs_simulation.run(
                    gpu=self.config.get("SFINCS", {}).get("gpu", "auto"),
                )  # run the simulation

                if event.export_max_intensity and event.export_final_intensity:
                    raise ValueError(
                        "Only one of 'export_max_intensity' or 'export_final_intensity' can be True."
                    )
                # the flood depth is written directly to the output file
                if event.export_max_intensity:
                    flood_depth: xr.DataArray = sfincs_simulation.read_max_flood_depth(
                        self.config["minimum_flood_depth"],
                        output_path=self.flood_map_path(event),
                    )
                elif event.export_final_intensity:
                    flood_depth: xr.DataArray = (
                        sfincs_simulation.read_final_flood_depth(
                            self.config["minimum_flood_depth"],
                            output_path=self.flood_map_path(event),
                        )
                    )
                else:
                    raise ValueError(
                        "Either 'export_max_intensity' or 'export_final_intensity' must be True."
                    )
            else:
                self.model.logger.warning(
                    "No subbasins exceeded bankfull thresholds. Creating dummy empty flood map."
                )
                dummy_sfincs_model = SFINCSRootModel(
                    self.simulation_root, "dummy", logger=self.model.logger
                )
                dummy_mask = dummy_sfincs_model.create_mask(
                    self.DEM_config,
                    subbasins[~subbasins["is_downstream_outflow"]],
                    self.config["grid_size_multiplier"],
                )

                flood_depth = dummy_mask.astype(np.float32)
                flood_depth[:] = 0
                flood_depth.attrs["_FillValue"] = np.nan
                flood_depth = write_zarr(
                    da=flood_depth,
                    path=self.flood_map_path(event),
                    crs=flood_depth.rio.crs,
                )

        # This check is done to compute damages (using ERA5) only after multiverse is finished
        if self.model.multiverse_name is None:
            if self.model.config["general"]["forecasts"]["use"]:
                print("Multiverse no longer active, now compute flood damages...")
            # Check if damage simulation is enabled before calculating damages
            if self.model.config["hazards"]["damage"]["simulate"]:
                self.model.agents.households.flood_risk_module.flood(
                    flood_depth=flood_depth
                )

    def get_return_period_maps(
        self,
        run_name: str,
        overwrite_flood_maps: bool = False,
        build_only: bool = False,
    ) -> None:
        """Generates flood maps for specified return periods using the SFINCS model.

        Args:
            run_name: The name of the run to use for estimating return periods (e.g., "spinup").
            overwrite_flood_maps: Whether to overwrite existing flood maps if they already exist (default is False).
            build_only: If True, only build the SFINCS models without running the simulations (default is False).

        Raises:
            ValueError: If the specified run_name does not exist in the model's output folder.
            ValueError: If no hydrograph is found for a node and return period.
        """
        # load model settings
        coastal_only = self.config["coastal_only"]

        # load the subbasin geometry for the model domain
        subbasins = read_geom(self.model.files["geom"]["routing/subbasins"])
        if isinstance(self.config["subbasins"], list):
            subbasins = subbasins[subbasins.index.isin(self.config["subbasins"])]
            if subbasins.empty:
                raise ValueError("No subbasins found for the specified IDs.")
        coastal = subbasins["is_coastal"].any()

        rivers = self.model.hydrology.routing.var.rivers
        # if coastal load files
        if coastal:
            # Load mask of lower elevation coastal zones to activate cells for the different sfincs model regions
            low_elevation_coastal_zone_mask = read_geom(
                self.model.files["geom"]["coastal/low_elevation_coastal_zone_mask"]
            )
            low_elevation_coastal_zone_mask = low_elevation_coastal_zone_mask[
                ["initial_water_level", "geometry"]
            ]

            # use COMID as index and set unique index name for coastal region
            low_elevation_coastal_zone_mask.index = pd.Index([-1], name="COMID")

            # get initial_water_level for model domain
            initial_water_level = low_elevation_coastal_zone_mask[
                "initial_water_level"
            ].min()

            # # buffer lower elevation coastal zone mask to ensure proper inclusion of coastline
            low_elevation_coastal_zone_mask["geometry"] = (
                low_elevation_coastal_zone_mask.buffer(0.00833333)
            )

            # load osm land polygons to exclude from coastal boundary cells
            coastal_boundary_exclude_mask = read_geom(
                self.model.files["geom"]["coastal/land_polygons"],
            )

            coastal_subbasins = subbasins[subbasins["is_coastal"]].copy()

            # remove coastal subbasin from low elevation coastal zone mask
            low_elevation_coastal_zone_mask = gpd.overlay(
                low_elevation_coastal_zone_mask,
                coastal_subbasins,
                how="difference",
            )
            low_elevation_coastal_zone_mask["is_downstream_outflow"] = False
            low_elevation_coastal_zone_mask["COMID"] = 0  # 0 is not used. -1 is nan
            coastal_subbasins = pd.concat(
                [coastal_subbasins, low_elevation_coastal_zone_mask],
                ignore_index=False,
            )
            coastal_subbasins.to_file(
                "temp_coastal_subbasins.geojson", driver="GeoJSON"
            )

            model_name = "coastal_region"

            # load location and offset for coastal water level forcing
            coastal_forcing_locations: gpd.GeoDataFrame = read_geom(
                self.model.files["geom"]["water_levels/stations_coast_rp"]
            )

            coastal_offset = xr.open_dataarray(
                self.model.files["other"][
                    "coastal/global_ocean_mean_dynamic_topography"
                ]
            ).rio.write_crs("EPSG:4326")

            # load sea level rise data
            sea_level_rise: pd.DataFrame = read_table(
                self.model.files["table"]["water_levels/sea_level_rise"]
            )

            sfincs_coastal_root_model: SFINCSRootModel = self.build(
                name=model_name,
                subbasins=coastal_subbasins,
                coastal=True,
                all_rivers=rivers[rivers.intersects(coastal_subbasins.union_all())],
                coastal_boundary_exclude_mask=coastal_boundary_exclude_mask,
                low_elevation_coastal_zone_mask=low_elevation_coastal_zone_mask,
                initial_water_level=initial_water_level,
                base_model_path=self.base_model_path,
            )

            if coastal_only:
                # subset subbasins to those touching the low elevation coastal zone mask
                subbasins = subbasins[
                    subbasins.intersects(low_elevation_coastal_zone_mask.union_all())
                ].copy()

        return_periods_to_simulate: list[int] = []
        if not build_only:
            for return_period in self.config["return_periods"]:
                flood_map_path: Path = (
                    self.model.output_folder / "flood_maps" / f"{return_period}.zarr"
                )
                if not overwrite_flood_maps and flood_map_path.exists():
                    self.model.logger.info(
                        f"Flood map for return period {return_period} already exists at {flood_map_path}. Skipping."
                    )
                    continue
                return_periods_to_simulate.append(return_period)

        representative_year = self.config["representative_year"]
        if representative_year is None:
            representative_year = self.model.current_time.year

        # SFINCS root models are processed one at a time: each model is built (or read),
        # all return periods are simulated, and the resulting maximum flood depth maps
        # are spilled to disk before the model is released from memory. The spilled
        # maps are merged per return period at the end. This keeps memory use
        # independent of the number of subbasins.
        with tempfile.TemporaryDirectory(
            dir=self.simulation_root, prefix="return_period_flood_depth_"
        ) as tmp_dir:
            tile_dir: Path = Path(tmp_dir)
            tiles_by_return_period: dict[int, list[SpilledRaster]] = {
                return_period: [] for return_period in return_periods_to_simulate
            }

            if coastal:
                for return_period in return_periods_to_simulate:
                    coastal_tile_path: Path = (
                        tile_dir
                        / f"{sfincs_coastal_root_model.name}_rp{return_period}.npy"
                    )
                    finished_coastal_simulation_path: Path | None = (
                        self._get_finished_simulation_path(
                            sfincs_coastal_root_model, f"rp_{return_period}_coastal"
                        )
                    )
                    if finished_coastal_simulation_path is not None:
                        self._spill_finished_max_flood_depth(
                            sfincs_coastal_root_model,
                            finished_coastal_simulation_path,
                            coastal_tile_path,
                            tiles_by_return_period[return_period],
                        )
                        continue

                    sfincs_coastal_simulation: SFINCSSimulation = sfincs_coastal_root_model.create_coastal_return_period_simulation(
                        self.model.output_folder,
                        return_period,
                        coastal_forcing_locations,
                        offset=coastal_offset,
                        sea_level_rise=sea_level_rise,
                        year=representative_year,
                        simulation_root=self.get_simulations_root(
                            sfincs_coastal_root_model
                        ),
                    )
                    self._run_and_spill_max_flood_depth(
                        sfincs_coastal_simulation,
                        coastal_tile_path,
                        tiles_by_return_period[return_period],
                    )
                    del sfincs_coastal_simulation
                sfincs_coastal_root_model.close()
                del sfincs_coastal_root_model

            # for each subbasin, build a separate sfincs model with its downstream basin
            # when there is no downstream basin (ocean), only build for the subbasin itself

            # Subset subbasins to only subbasins that are either represented in the grid,
            # or have upstream rivers that are.
            riverine_active_subbasin: gpd.GeoDataFrame = subbasins[
                subbasins.index.isin(
                    self.model.hydrology.routing.get_active_rivers().index
                )
            ]

            # Location (root, name) of the first inland root model, used for figures.
            figure_root_model_location: tuple[Path, str] | None = None
            discharge_for_return_periods: pd.DataFrame | None = None

            for subbasin_id, subbasin in riverine_active_subbasin.iterrows():
                downstream_basin = rivers.loc[subbasin_id]["downstream_ID"]
                assert downstream_basin != None
                if not (downstream_basin in subbasins.index or downstream_basin == -1):
                    all_subbasins = read_geom(
                        self.model.files["geom"]["routing/subbasins"]
                    )
                    region_subbasins = all_subbasins[
                        all_subbasins.index.isin([subbasin_id, downstream_basin])
                    ].copy()
                    if not downstream_basin in all_subbasins.index:
                        downstream_basin = (
                            -1
                        )  # set to -1 if downstream basin is not in the subbasins file
                        self.model.logger.warning(
                            f"Downstream basin {downstream_basin} for subbasin {subbasin_id} is not in the subbasins file. Setting downstream basin to -1 (assuming coastal outflow). This may lead to incorrect results if the downstream basin is actually a river basin."
                        )
                else:
                    region_subbasins = subbasins[
                        subbasins.index.isin([subbasin_id, downstream_basin])
                    ].copy()

                # if there is no downstream basin, no inland model is built
                if downstream_basin == -1:
                    continue

                region_rivers = rivers.copy()

                # mark the downstream basin as downstream outflow subbasin
                region_subbasins.at[downstream_basin, "is_downstream_outflow"] = True
                region_rivers.at[downstream_basin, "is_downstream_outflow"] = True
                assert not region_subbasins["geometry"].isnull().any(), (
                    f"Subbasins {region_subbasins.index.tolist()} have a missing geometry. Cannot build SFINCS model."
                )

                sfincs_inland_root_model: SFINCSRootModel = self.build(
                    name=f"inland_subbasin_{subbasin_id}",
                    subbasins=region_subbasins,
                    all_rivers=region_rivers,
                    coastal=False,
                    base_model_path=self.base_model_path,
                )
                del region_rivers, region_subbasins

                # simulations of a previous (interrupted) run that finished can be
                # re-used instead of being run again
                finished_simulation_paths: dict[int, Path] = {}
                for return_period in return_periods_to_simulate:
                    finished_simulation_path: Path | None = (
                        self._get_finished_simulation_path(
                            sfincs_inland_root_model, f"rp_{return_period}"
                        )
                    )
                    if finished_simulation_path is not None:
                        finished_simulation_paths[return_period] = (
                            finished_simulation_path
                        )
                all_simulations_finished: bool = bool(return_periods_to_simulate) and (
                    len(finished_simulation_paths) == len(return_periods_to_simulate)
                )

                # the discharge for the return periods is only needed to force new
                # simulations
                if not all_simulations_finished:
                    if discharge_for_return_periods is None:
                        discharge_for_return_periods = (
                            self._load_discharge_for_return_periods(run_name)
                        )

                    _shape_config = self.config.get("hydrograph_shape", {})
                    sfincs_inland_root_model.estimate_discharge_for_return_periods(
                        discharge_by_river=discharge_for_return_periods,
                        return_periods=self.config["return_periods"],
                        p_value_threshold=self.config["p_value_threshold"],
                        selection_strategy=self.config["selection_strategy"],
                        fixed_shape=self.config["fixed_shape"],
                        write_figures=self.config["write_figures"],
                        hydrograph_shape=_shape_config.get("method", "triangular"),
                        shape_window_days=_shape_config.get("window_days", 3.5),
                        shape_tolerance=_shape_config.get("tolerance", 0.1),
                        output_root=self.simulation_root
                        / sfincs_inland_root_model.name,
                    )

                if figure_root_model_location is None:
                    figure_root_model_location = (
                        sfincs_inland_root_model.root,
                        sfincs_inland_root_model.name,
                    )

                if all_simulations_finished:
                    for return_period in return_periods_to_simulate:
                        self._spill_finished_max_flood_depth(
                            sfincs_inland_root_model,
                            finished_simulation_paths[return_period],
                            tile_dir
                            / f"{sfincs_inland_root_model.name}_rp{return_period}.npy",
                            tiles_by_return_period[return_period],
                        )
                elif return_periods_to_simulate:
                    assert discharge_for_return_periods is not None
                    inflow_nodes: gpd.GeoDataFrame = (
                        sfincs_inland_root_model.active_rivers.copy()
                    )
                    inflow_nodes["geometry"] = inflow_nodes["geometry"].apply(
                        get_start_point
                    )

                    for return_period in return_periods_to_simulate:
                        inland_tile_path: Path = (
                            tile_dir
                            / f"{sfincs_inland_root_model.name}_rp{return_period}.npy"
                        )
                        if return_period in finished_simulation_paths:
                            self._spill_finished_max_flood_depth(
                                sfincs_inland_root_model,
                                finished_simulation_paths[return_period],
                                inland_tile_path,
                                tiles_by_return_period[return_period],
                            )
                            continue

                        sfincs_inland_simulation: SFINCSSimulation = self._create_inland_return_period_simulation(
                            sfincs_inland_root_model=sfincs_inland_root_model,
                            return_period=return_period,
                            inflow_nodes=inflow_nodes,
                            rivers=rivers,
                            discharge_for_return_periods=discharge_for_return_periods,
                        )
                        self._run_and_spill_max_flood_depth(
                            sfincs_inland_simulation,
                            inland_tile_path,
                            tiles_by_return_period[return_period],
                        )
                        del sfincs_inland_simulation
                    del inflow_nodes

                # release the root model (including its grid and subgrid data) before
                # moving on to the next subbasin
                sfincs_inland_root_model.close()
                del sfincs_inland_root_model
                gc.collect()

            if build_only:
                self.model.logger.info(
                    "Build only is True. Skipping flood map generation and simulation."
                )
                return

            for return_period in return_periods_to_simulate:
                self._write_return_period_map(
                    return_period=return_period,
                    tiles=tiles_by_return_period.pop(return_period),
                    subbasins=subbasins,
                    coastal_boundary_exclude_mask=coastal_boundary_exclude_mask
                    if coastal
                    else None,
                    figure_root_model_location=figure_root_model_location,
                )

    def _load_discharge_for_return_periods(self, run_name: str) -> pd.DataFrame:
        """Loads the discharge used to estimate the return period hydrographs.

        Uses both the spinup and run discharge when available, otherwise only one of them.

        Args:
            run_name: The name of the run to use for estimating return periods.

        Returns:
            DataFrame with the discharge per river.
        """
        spinup_name = self.model.config["general"]["spinup_name"]
        output_root = self.model.report_folder.parent.parent
        spinup_folder = output_root / spinup_name / "report" / "hydrology.routing"
        run_folder = output_root / run_name / "report" / "hydrology.routing"
        spinup_available = spinup_folder.exists()
        run_available = run_folder.exists() and run_name != spinup_name

        if spinup_available and run_available:
            return self.discharge_by_river_spinup_and_run(run_name)
        elif spinup_available:
            print(
                "Only spinup discharge available; using spinup discharge for return period estimation."
            )
            return self.discharge_by_river(spinup_name)
        else:
            print(
                f"Only {run_name!r} run discharge available; using run discharge for return period estimation."
            )
            return self.discharge_by_river(run_name)

    def _create_inland_return_period_simulation(
        self,
        sfincs_inland_root_model: SFINCSRootModel,
        return_period: int,
        inflow_nodes: gpd.GeoDataFrame,
        rivers: gpd.GeoDataFrame,
        discharge_for_return_periods: pd.DataFrame,
    ) -> SFINCSSimulation:
        """Creates an inland SFINCS simulation forced with the hydrographs of a return period.

        Args:
            sfincs_inland_root_model: The inland root model, with estimated hydrographs.
            return_period: The return period to simulate.
            inflow_nodes: The active rivers of the root model, with the start point
                of each river as geometry.
            rivers: All rivers in the model domain.
            discharge_for_return_periods: Discharge per river, used to set a constant
                inflow for downstream outflow nodes.

        Returns:
            The SFINCS simulation with discharge forcing set.

        Raises:
            ValueError: If no hydrograph is found for a node and return period.
        """
        # Build list of hydrograph DataFrames using the original node indices as column names
        Q: list[pd.Series] = []
        for node_idx, row in inflow_nodes[
            ~inflow_nodes["is_downstream_outflow"]
        ].iterrows():
            hydro = row[f"hydrograph_{return_period}"]
            if hydro is None:
                raise ValueError(
                    f"No hydrograph found for node {node_idx} and return period {return_period}."
                )
            # hydro is expected to be dict-like {iso_timestamp: Q} — convert to DataFrame with column named node_idx
            Q.append(pd.Series(hydro, name=node_idx))

        for node_idx in inflow_nodes[inflow_nodes["is_downstream_outflow"]].index:
            upstream_rivers = rivers[
                (rivers["downstream_ID"] == node_idx)
                & (~rivers.index.isin(inflow_nodes.index))
            ]
            _Q = []
            for river_idx in upstream_rivers.index:
                if river_idx in discharge_for_return_periods:
                    _Q.append(discharge_for_return_periods[river_idx])
                else:
                    self.model.logger.warning(
                        f"No hydrograph found for upstream river {river_idx} and return period {return_period}. Setting inflow to 0."
                    )
                    _Q.append(
                        pd.Series([0] * len(Q[0]), index=Q[0].index, name=node_idx)
                    )  # fill with zeros if no hydrograph is found

            Q.append(
                pd.Series(
                    pd.concat(_Q, axis=1).mean(axis=0).sum(axis=0) if _Q else 0.0,
                    index=Q[0].index,
                    name=node_idx,
                )
            )

        # Concatenate the per-node series into a single DataFrame; index -> timestamps
        Q_df: pd.DataFrame = pd.concat(Q, axis=1)
        Q_df.index = pd.to_datetime(Q_df.index)

        event = Event(
            kind="flood",
            name=f"rp_{return_period}",
            start_time=Q_df.index[0].to_pydatetime(),
            end_time=Q_df.index[-1].to_pydatetime(),
            create_max_intensity_map=True,
        )

        sfincs_inland_simulation: SFINCSSimulation = (
            sfincs_inland_root_model.create_simulation(
                event=event,
                simulation_root=self.get_simulations_root(sfincs_inland_root_model),
            )
        )

        sfincs_inland_simulation.set_discharge_forcing_from_nodes(
            nodes=inflow_nodes.to_crs(sfincs_inland_root_model.crs),
            timeseries=Q_df,
        )
        sfincs_inland_simulation.inflow_was_set = True
        return sfincs_inland_simulation

    def _run_and_spill_max_flood_depth(
        self,
        simulation: SFINCSSimulation,
        tile_path: Path,
        tiles: list[SpilledRaster],
    ) -> None:
        """Runs a simulation, spills its maximum flood depth to disk and releases it.

        Args:
            simulation: The SFINCS simulation to run.
            tile_path: Path of the .npy file to spill the maximum flood depth to.
            tiles: List to which the spilled maximum flood depth is appended.
        """
        simulation.run(gpu=self.config.get("SFINCS", {}).get("gpu", "auto"))
        max_flood_depth: xr.DataArray = simulation.read_max_flood_depth(
            self.config["minimum_flood_depth"]
        )
        tiles.append(SpilledRaster.spill(max_flood_depth, tile_path))
        # DataArrays with a cached .rio accessor form a reference cycle, so
        # they are only freed by the cyclic garbage collector.
        del max_flood_depth
        simulation.sfincs_root_model.close()
        gc.collect()

    def _get_finished_simulation_path(
        self, sfincs_root_model: SFINCSRootModel, simulation_name: str
    ) -> Path | None:
        """Gets the folder of a finished simulation that can be re-used.

        Simulations are only re-used when `reuse_finished_simulations` is enabled in
        the flood configuration. This allows continuing an interrupted run (e.g., a job
        that hit its time limit) without running the finished simulations again.

        Args:
            sfincs_root_model: The root model of the simulation.
            simulation_name: The name of the simulation (i.e., the name of its folder).

        Returns:
            The path of the simulation folder if the simulation finished and may be
            re-used, None otherwise.
        """
        if not self.config.get("reuse_finished_simulations", False):
            return None
        simulation_path: Path = (
            self.get_simulations_root(sfincs_root_model) / simulation_name
        )
        if is_sfincs_simulation_finished(simulation_path):
            return simulation_path
        return None

    def _spill_finished_max_flood_depth(
        self,
        sfincs_root_model: SFINCSRootModel,
        simulation_path: Path,
        tile_path: Path,
        tiles: list[SpilledRaster],
    ) -> None:
        """Reads the maximum flood depth of a finished simulation and spills it to disk.

        Args:
            sfincs_root_model: The root model of the simulation.
            simulation_path: Path of the folder of the finished simulation.
            tile_path: Path of the .npy file to spill the maximum flood depth to.
            tiles: List to which the spilled maximum flood depth is appended.
        """
        self.model.logger.info(
            f"Re-using finished SFINCS simulation at {simulation_path}"
        )
        max_flood_depth: xr.DataArray = read_flood_depth(
            model_root=sfincs_root_model.path,
            simulation_root=simulation_path,
            method="max",
            minimum_flood_depth=self.config["minimum_flood_depth"],
            logger=self.model.logger,
            mask=sfincs_root_model.area_of_interest,
        )
        tiles.append(SpilledRaster.spill(max_flood_depth, tile_path))
        # DataArrays with a cached .rio accessor form a reference cycle, so
        # they are only freed by the cyclic garbage collector.
        del max_flood_depth
        gc.collect()

    def _write_return_period_map(
        self,
        return_period: int,
        tiles: list[SpilledRaster],
        subbasins: gpd.GeoDataFrame,
        coastal_boundary_exclude_mask: gpd.GeoDataFrame | None,
        figure_root_model_location: tuple[Path, str] | None,
    ) -> None:
        """Merges the spilled flood depth maps of a return period and writes the result.

        Args:
            return_period: The return period of the flood maps.
            tiles: The spilled maximum flood depth maps of all simulations for this return period.
            subbasins: The subbasins of the model domain, used to create an empty map
                when there are no simulations.
            coastal_boundary_exclude_mask: Land polygons used to remove inundation in the sea.
                None if there is no coastal model.
            figure_root_model_location: Root folder and name of the SFINCS root model used
                as basemap for the figures. None if there are no inland models.
        """
        if len(tiles) == 1:
            flood_depth_return_period: xr.DataArray = tiles[0].to_dataarray()
        elif tiles:
            flood_depth_return_period = merge_spilled_rasters_max(tiles)
        else:
            self.model.logger.warning(
                "No rivers found that are represented in grid and/or are not fully inside waterbodies. Creating dummy empty flood map."
            )
            dummy_sfincs_model = SFINCSRootModel(
                self.simulation_root, "dummy", logger=self.model.logger
            )
            dummy_mask = dummy_sfincs_model.create_mask(
                self.DEM_config,
                subbasins[~subbasins["is_downstream_outflow"]],
                self.config["grid_size_multiplier"],
            )

            flood_depth_return_period = dummy_mask.astype(np.float32)
            flood_depth_return_period[:] = 0
            flood_depth_return_period.attrs["_FillValue"] = np.nan
        assert flood_depth_return_period.rio.crs is not None

        # the spilled maps are no longer needed, so remove them to free disk space
        for tile in tiles:
            tile.path.unlink(missing_ok=True)

        # mask floodplain with land polygons to remove inundation in the sea
        if coastal_boundary_exclude_mask is not None:
            flood_depth_return_period = flood_depth_return_period.rio.clip(
                coastal_boundary_exclude_mask.geometry,
                coastal_boundary_exclude_mask.crs,
                invert=False,
            )

        write_zarr(
            flood_depth_return_period,
            self.model.output_folder / "flood_maps" / f"{return_period}.zarr",
            crs=flood_depth_return_period.rio.crs,
        )

        if figure_root_model_location is not None and self.config["write_figures"]:
            depth_colors = [
                "#87CEFA",
                "#00BFFF",
                "#1E90FF",
                "#0000FF",
                "#FFD700",
                "#FF8C00",
                "#FF0000",
                "#8B0000",
            ]
            flood_cmap = LinearSegmentedColormap.from_list("flood_depth", depth_colors)

            figure_root, figure_model_name = figure_root_model_location
            with SFINCSRootModel(
                figure_root, figure_model_name, logger=self.model.logger
            ).read() as figure_root_model:
                fig, ax = figure_root_model.sfincs_model.plot_basemap(
                    fn_out=None,  # ty: ignore[invalid-argument-type]
                    variable="",
                    plot_geoms=False,
                    zoomlevel=12,
                    figsize=(11, 7),  # ty: ignore[invalid-argument-type]
                )
            flood_depth_return_period.plot(  # ty: ignore[missing-argument]
                x="x",
                y="y",
                ax=ax,
                vmin=0,
                vmax=float(flood_depth_return_period.max().values),
                cmap=flood_cmap,
                cbar_kwargs={"shrink": 0.6, "anchor": (0, 0)},
            )
            # Expand axes to the full catchment extent, not just the first subbasin
            ax.set_xlim(
                float(flood_depth_return_period.x.min()),
                float(flood_depth_return_period.x.max()),
            )
            ax.set_ylim(
                float(flood_depth_return_period.y.min()),
                float(flood_depth_return_period.y.max()),
            )
            ax.set_title(f"Maximum Flood Depth — {return_period}-year Return Period")
            figures_dir: Path = self.simulation_root / figure_model_name / "figures"
            figures_dir.mkdir(parents=True, exist_ok=True)
            fig.savefig(
                figures_dir / f"flood_depth_rp{return_period}.png",
                dpi=300,
                bbox_inches="tight",
            )
            plt.close(fig)

    def save_discharge(self, discharge_m3_s_per_substep: TwoDArrayFloat32) -> None:
        """Saves the current discharge for the current timestep.

        SFINCS is run at the end of an event rather than at the beginning. Therefore,
        we need to trace back the conditions at the beginning of the event. This function
        saves the current discharge at the beginning of each timestep,
        so it can be used later when setting up the SFINCS model.
        """
        self.var.discharge_per_timestep.append(
            discharge_m3_s_per_substep
        )  # this is a deque, so it will automatically remove the oldest discharge

    def save_runoff_m(self, runoff_m: TwoDArrayFloat32) -> None:
        """Saves the runoff of the current timestep, for accumulated runoff forcing.

        Args:
            runoff_m: Water entering the rivers per hourly substep and grid cell (m):
                overland runoff, interflow and groundwater drainage (baseflow), as the
                river routing receives it.
        """
        # a deque of fixed length, so the oldest runoff is dropped automatically
        self.var.runoff_m_per_timestep.append(runoff_m)

    def discharge_by_river(self, run_name: str | None = None) -> pd.DataFrame:
        """Open the discharge datasets from the model output folder.

        Args:
            run_name: The name of the run to use for estimating discharge (e.g., "spinup").
                If None (default), the current run is used.

        Returns:
            A pandas DataFrame containing the discharge time series for each river, indexed by timestamp.
        """
        rivers: gpd.GeoDataFrame = self.model.hydrology.routing.get_active_rivers()
        all_rivers = self.model.hydrology.routing.var.rivers

        # if spinup is requested, at least discard the first 10 years of data.
        if run_name == self.model.config["general"]["spinup_name"]:
            assert run_name is not None
            discharge = get_discharge_per_river(
                folder=self.model.report_folder.parent.parent
                / run_name
                / "report"
                / "hydrology.routing",
                rivers=rivers,
                all_rivers=all_rivers,
            )
            start_time = discharge.index[0] + pd.DateOffset(years=10)
        else:
            discharge = get_discharge_per_river(
                rivers=rivers,
                all_rivers=all_rivers,
                source="memory",
                variables_to_report=self.hydrology.routing.variables_to_report,
            )
            start_time = discharge.index[0]

        discharge = discharge.loc[start_time:]

        # set the frequency of the index
        discharge.index.freq = pd.infer_freq(discharge.index)

        return discharge

    def discharge_by_river_spinup_and_run(self, run_name: str) -> pd.DataFrame:
        """Open and concatenate spinup and run discharge per river as a DataFrame.

        Reads spinup discharge (discarding the first 10 years as warm-up), then
        appends run discharge if available. Using the combined series gives
        GPD-POT more data, which is especially useful for rare return periods.

        Args:
            run_name: The name of the run to concatenate after the spinup (e.g., "default").

        Returns:
            A pandas DataFrame containing discharge time series for each river,
            indexed by timestamp, covering spinup (minus warm-up) and run periods.

        Raises:
            ValueError: If there is not enough data available for reliable spinup.
        """
        rivers: gpd.GeoDataFrame = (
            self.model.hydrology.routing.get_active_and_downstream_outflow_rivers()
        )
        all_rivers = self.model.hydrology.routing.var.rivers

        spinup_name = self.model.config["general"]["spinup_name"]
        output_root = self.model.report_folder.parent.parent
        spinup_discharge = get_discharge_per_river(
            folder=output_root / spinup_name / "report" / "hydrology.routing",
            rivers=rivers,
            all_rivers=all_rivers,
        )

        start_time = spinup_discharge.index[0] + pd.DateOffset(years=10)
        spinup_discharge = spinup_discharge.loc[start_time:]
        spinup_discharge.index.freq = pd.infer_freq(spinup_discharge.index)

        if (spinup_discharge.index[-1].year - spinup_discharge.index[0].year) < 20:
            raise ValueError(
                """Not enough data available for reliable spinup, should be at least 20 years of data left.
                Please run the model for at least 30 years (10 years of data is discarded)."""
            )

        run_folder = output_root / run_name / "report" / "hydrology.routing"
        if run_folder.exists():
            run_discharge = get_discharge_per_river(
                folder=run_folder,
                rivers=rivers,
                all_rivers=all_rivers,
            )
            discharge = pd.concat([spinup_discharge, run_discharge])
            discharge.index.freq = pd.infer_freq(discharge.index)
            spinup_years = (
                spinup_discharge.index[-1].year - spinup_discharge.index[0].year
            )
            run_years = run_discharge.index[-1].year - run_discharge.index[0].year
            print(
                f"Using spinup + run discharge for GPD-POT: "
                f"{spinup_years} spinup years + {run_years} run years."
            )
        else:
            discharge = spinup_discharge
            spinup_years = (
                spinup_discharge.index[-1].year - spinup_discharge.index[0].year
            )
            print(
                f"Run discharge not found, using spinup only for GPD-POT: "
                f"{spinup_years} years."
            )

        return discharge

    @property
    def discharge_spinup_and_run_ds(self) -> xr.DataArray:
        """Open and concatenate spinup and run discharge datasets.

        Reads the spinup hourly discharge (discarding the first 10 years as
        warm-up), then appends the run discharge if available.  Using the
        combined series gives GPD-POT more data, which is especially useful
        for rare return periods.

        Returns:
            Concatenated discharge DataArray covering spinup (minus warm-up)
            and run periods.

        Raises:
            ValueError: If there is not enough data available for reliable spinup.
        """
        spinup_da: xr.DataArray = read_zarr(
            self.model.output_folder
            / "report"
            / "spinup"
            / "hydrology.routing"
            / "discharge_hourly.zarr"
        )
        start_time = pd.to_datetime(spinup_da.time[0].item()) + pd.DateOffset(years=10)
        spinup_da = spinup_da.sel(time=slice(start_time, spinup_da.time[-1]))

        if (
            len(spinup_da.time) == 0
            or len(spinup_da.time.groupby(spinup_da.time.dt.year).groups) < 20
        ):
            raise ValueError(
                """Not enough data available for reliable spinup, should be at least 20 years of data left.
                Please run the model for at least 30 years (10 years of data is discarded)."""
            )

        run_zarr_path = (
            self.model.output_folder
            / "report"
            / "default"
            / "hydrology.routing"
            / "discharge_hourly.zarr"
        )
        if run_zarr_path.exists():
            run_da: xr.DataArray = read_zarr(run_zarr_path)
            da: xr.DataArray = xr.concat([spinup_da, run_da], dim="time")
            da = da.sortby("time")
            da = da.isel(time=~da.indexes["time"].duplicated())
            print(
                f"Using spinup + run discharge for GPD-POT: "
                f"{len(spinup_da.time.groupby(spinup_da.time.dt.year).groups)} spinup years + "
                f"{len(run_da.time.groupby(run_da.time.dt.year).groups)} run years."
            )
        else:
            da = spinup_da
            print(
                "Run discharge not found, using spinup only for GPD-POT: "
                f"{len(spinup_da.time.groupby(spinup_da.time.dt.year).groups)} years."
            )

        return da

    @property
    def mannings(self) -> xr.DataArray:
        """Get the Manning's n values for the land cover types."""
        mannings = reclassify(
            self.land_cover,
            self.land_cover_mannings_rougness_classification.set_index(
                "esa_worldcover"
            )["N"].to_dict(),
            method="lookup",
        )
        return mannings

    @property
    def land_cover(self) -> xr.DataArray:
        """Get the land cover classification for the model.

        Returns:
            An xarray DataArray containing the land cover classification.
        """
        return read_zarr(self.model.files["other"]["landcover/classification"])

    @property
    def land_cover_mannings_rougness_classification(self) -> pd.DataFrame:
        """Get the land cover classification table for Manning's roughness.

        Returns:
            A DataFrame containing the land cover classification for Manning's roughness.
        """
        return pd.DataFrame(
            data=[
                [10, "Tree cover", 10, 0.12],
                [20, "Shrubland", 20, 0.05],
                [30, "Grasland", 30, 0.034],
                [40, "Cropland", 40, 0.037],
                [50, "Built-up", 50, 0.1],
                [60, "Bare / sparse vegetation", 60, 0.023],
                [70, "Snow and Ice", 70, 0.01],
                [80, "Permanent water bodies", 80, 0.02],
                [90, "Herbaceous wetland", 90, 0.035],
                [95, "Mangroves", 95, 0.07],
                [100, "Moss and lichen", 100, 0.025],
                [0, "No data", 0, 0.1],
            ],
            columns=np.array(
                ["esa_worldcover", "description", "landuse", "N"], dtype=str
            ),
        )

    @property
    def crs(self) -> str:
        """Get the coordinate reference system (CRS) for the model.

        When the CRS is set in the configuration, it will return that value.
        If the CRS is set to "auto", it will determine the UTM zone based on the routing subbasins geometry.

        Returns:
             The CRS string, either "auto" or the determined UTM zone.
        """
        crs: str = self.config["crs"]
        if crs == "auto":
            crs: str = self.get_utm_zone(self.model.files["geom"]["routing/subbasins"])
        return crs

    @property
    def simulation_root(self) -> Path:
        """Get the root directory for the SFINCS simulations."""
        folder = self.model.simulation_root / "SFINCS"
        folder.mkdir(exist_ok=True)
        return folder
