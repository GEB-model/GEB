"""Class to setup, run, and post-process the SFINCS hydrodynamic model."""

import gc
import shutil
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
from geb.hazards.floods.workflows.domain import (
    follow_main_river,
    get_coastline,
    get_shared_borders,
    select_domain_subbasin_ids,
)
from geb.hazards.floods.workflows.utils import (
    LARGE_FLOOD_MAP_PIXELS,
    ZarrRaster,
    get_start_point,
    merge_rasters_max_to_zarr,
)
from geb.hydrology.routing import (
    get_discharge_per_river,
)
from geb.module import Module
from geb.store import Bucket
from geb.workflows.io import read_geom, read_table

from ...hydrology.landcovers import OPEN_WATER as OPEN_WATER, SEALED as SEALED
from ...workflows.io import (
    create_hash_from_parameters,
    read_hash,
    read_params,
    read_zarr,
    write_hash,
    write_zarr,
)
from ...workflows.raster import reclassify
from ...workflows.roughness import get_land_cover_mannings_roughness_table
from .sfincs import (
    SFINCSRootModel,
    SFINCSSimulation,
    get_return_period_simulation_name,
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
        self.config: dict[str, Any] = self.model.config["hazards"]["floods"]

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

    def build(
        self,
        name: str,
        all_rivers: gpd.GeoDataFrame,
        subbasins: gpd.GeoDataFrame,
        domain: gpd.GeoDataFrame | None = None,
        coastline: gpd.GeoDataFrame | None = None,
        open_borders: gpd.GeoDataFrame | None = None,
        coastal: bool = False,
        low_elevation_coastal_zone_mask: gpd.GeoDataFrame | None = None,
        coastal_boundary_exclude_mask: gpd.GeoDataFrame | None = None,
        initial_water_level: float | None = 0.0,
    ) -> SFINCSRootModel:
        """Builds or reads a SFINCS model without any forcing.

        Before using this model, forcing must be set.

        When the model already exists and force_overwrite is False, the existing model is read.

        Args:
            name: Name of the SFINCS model (used for the model root directory).
            subbasins: The subbasins to build the SFINCS model for. Only the rivers of these subbasins are forced.
            all_rivers: All rivers in the area. In contrast to the subbasins, these rivers are not used to define the model domain,
                but are only used to get the river geometries and attributes for the rivers that are included in the model domain based on the subbasins variable.
            domain: The subbasins that span the model domain, e.g., the subbasins and their adjacent subbasins.
                The subbasins are always part of the domain. If None, the model domain is the subbasins.
            coastline: The coastline of the subbasins in the domain that are adjacent to
                the sea, as lines indexed by subbasin ID. The active cells on the outer
                edge of the domain along the coastline are outflow boundary cells. If None, the domain has no outflow boundary cells.
            open_borders: The borders of the subbasins in the domain with low subbasins
                that are left out because they are too far away, as lines indexed by
                subbasin ID. The active cells on the outer edge of the domain along these
                borders are outflow boundary cells. If None, these borders are closed.
            coastal: Whether to only include coastal areas in the model.
            low_elevation_coastal_zone_mask: A GeoDataFrame defining the low elevation coastal zone to set as active cells.
            coastal_boundary_exclude_mask: GeoDataFrame defining the areas to exclude from the coastal model boundary cells.
            initial_water_level: The initial water level to initiate the model. SFINCS fills all cells below this level with water.

        Returns:
            The built or read SFINCSRootModel instance.
        """
        sfincs_model = SFINCSRootModel(
            self.simulation_root, name, logger=self.model.logger
        )

        sfincs_model.build(
            subbasins=subbasins,
            domain=domain,
            coastline=coastline,
            open_borders=open_borders,
            DEMs=self.DEM_config,
            rivers=all_rivers,
            mannings=self.mannings,
            grid_size_multiplier=self.config["grid_size_multiplier"],
            subgrid=self.config["subgrid"],
            nr_subgrid_pixels=self.config["subgrid_pixels"],
            outflow_boundary_width_m=self.config["outflow_boundary_width_m"],
            lowland_outflow_boundary_width_m=self.config[
                "lowland_outflow_boundary_width_m"
            ],
            lowland_maximum_elevation_m=self.config["lowland_maximum_elevation_m"],
            low_elevation_coastal_zone_mask=low_elevation_coastal_zone_mask,
            coastal_boundary_exclude_mask=coastal_boundary_exclude_mask,
            coastal=coastal,
            initial_water_level=initial_water_level,
            river_surface_profiles=read_geom(
                self.model.files["geom"]["routing/river_surface_profiles"]
            ),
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
        """
        # Save the flood depth to a zarr file
        simulation: SFINCSSimulation = sfincs_model.create_simulation(
            event=event,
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
            simulation.set_headwater_forcing_from_grid(  # ty:ignore[missing-attribute]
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

    @property
    def flood_map_pixels_per_cell(self) -> int | None:
        """Number of pixels per SFINCS grid cell along each axis of the flood maps.

        Only applies to subgrid models; see `hazards.floods.flood_map_resolution`.

        Returns:
            grid_size_multiplier when the flood maps have the resolution of the DEM,
            or None when they have the resolution of the subgrid.
        """
        if self.config["flood_map_resolution"] == "dem":
            return self.config["grid_size_multiplier"]
        return None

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
                    > active_rivers["bankfull_daily_m3_per_s"]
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
                    gpu=self.config["SFINCS"]["gpu"],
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
                        output_pixels_per_cell=self.flood_map_pixels_per_cell,
                    )
                elif event.export_final_intensity:
                    flood_depth: xr.DataArray = (
                        sfincs_simulation.read_final_flood_depth(
                            self.config["minimum_flood_depth"],
                            output_path=self.flood_map_path(event),
                            output_pixels_per_cell=self.flood_map_pixels_per_cell,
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
            if self.model.config["forecasts"]["use"]:
                print("Multiverse no longer active, now compute flood damages...")
            # Check if damage simulation is enabled before calculating damages
            if self.model.config["hazards"]["damage"]["simulate"]:
                self.model.agents.households.flood_risk_module.flood(
                    flood_depth=flood_depth
                )

    def get_return_period_maps(
        self, run_name: str, overwrite_flood_maps: bool | Literal["auto"] = False
    ) -> None:
        """Generates flood maps for specified return periods using the SFINCS model.

        The maps are generated in two passes. First, all SFINCS root models (the
        coastal model and one per inland subbasin) are built or read, without
        simulating. Each return period map is a mosaic of all root models, so only
        once all models are known can it be decided which maps must be (re)generated.
        Then, the root models are read one at a time and the return periods that need
        it are simulated.

        Next to each map, a hash is written of everything the map depends on: the
        hashes of the SFINCS root models (see `SFINCSRootModel.build`), the discharge,
        the settings for the hydrographs and, for coastal models, the coastal forcing
        and representative year. The hash is only written when all root models have a
        hash, i.e., when they were built with overwrite='auto'.

        If `reuse_floodmaps` is set in the config, SFINCS simulations that already
        finished (e.g., in an earlier, interrupted run) are not run again; their
        maximum flood depth is read from their `sfincs_map.nc`. As the inputs of such
        simulations cannot be verified, no hash is written for maps that use them.

        Args:
            run_name: The name of the run to use for estimating return periods (e.g., "spinup").
            overwrite_flood_maps: Whether to overwrite existing flood maps for the specified
                return periods. True: always regenerate all maps. False: only generate
                maps that do not exist yet. 'auto': also regenerate existing maps when any
                SFINCS root model was rebuilt, or when the hash of the map inputs differs
                from the hash written with the map. Defaults to False.

        """
        # load model settings
        coastal_only = self.config["coastal_only"]

        # load the subbasin geometry for the model domain. All subbasins are kept, as
        # the downstream and adjacent subbasins of a simulated subbasin may not be
        # part of the selected subbasins.
        all_subbasins: gpd.GeoDataFrame = read_geom(
            self.model.files["geom"]["routing/subbasins"]
        )
        subbasins: gpd.GeoDataFrame = all_subbasins
        subbasins_of_interest: Literal["all"] | Literal["auto"] | list[int] = deepcopy(
            self.config["subbasins"]
        )
        if isinstance(subbasins_of_interest, list) and subbasins_of_interest != "auto":
            # filter subbasins to only those in the list
            subbasins = subbasins[subbasins.index.isin(subbasins_of_interest)].copy()

        coastal = subbasins["is_coastal"].any()

        rivers = self.model.hydrology.routing.var.rivers

        # hash of each SFINCS root model, by model name, and whether any was rebuilt
        model_hashes: dict[str, str | None] = {}
        any_model_rebuilt: bool = False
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
            )
            any_model_rebuilt |= sfincs_coastal_root_model.is_build_from_scratch
            model_hashes[model_name] = sfincs_coastal_root_model.model_hash
            sfincs_coastal_root_model.close()
            del sfincs_coastal_root_model
            gc.collect()

            if coastal_only:
                # subset subbasins to those touching the low elevation coastal zone mask
                subbasins = subbasins[
                    subbasins.intersects(low_elevation_coastal_zone_mask.union_all())
                ].copy()

        # Pass 1: build (or read) the inland SFINCS root models without simulating.
        # For each subbasin, a separate SFINCS model is built with its downstream basin.
        # When there is no downstream basin (ocean), no inland model is built.

        # Subset subbasins to only subbasins that are either represented in the grid,
        # or have upstream rivers that are.
        riverine_active_subbasin: gpd.GeoDataFrame = subbasins[
            subbasins.index.isin(self.model.hydrology.routing.get_active_rivers().index)
        ]

        # Inputs to select the domain of each inland model, in the CRS of the first
        # (main) DEM: the elevation of the borders between subbasins is compared with
        # the bankfull water level of the simulated rivers.
        domain_elevation: xr.DataArray = self.DEM_config[0]["elevation"]["elevation"]
        domain_subbasins: gpd.GeoDataFrame = all_subbasins.to_crs(
            domain_elevation.rio.crs
        )
        river_water_levels: gpd.GeoDataFrame = (
            read_geom(self.model.files["geom"]["routing/river_surface_profiles"])
            .rename(columns={"water_surface_elevation_m": "water_level_m"})[
                ["river_id", "water_level_m", "geometry"]
            ]
            .to_crs(domain_elevation.rio.crs)
        )
        # distance within which borders of subbasins are considered shared
        border_tolerance: float = (
            0.3 / 111_320.0 if domain_subbasins.crs.is_geographic else 0.3
        )

        # the coastline of the sea (empty for models without coastal subbasins)
        sea_coastline: gpd.GeoDataFrame = read_geom(
            self.model.files["geom"]["coastal/coastlines"]
        )

        inland_model_names: list[str] = []
        for subbasin_id, subbasin in riverine_active_subbasin.iterrows():
            downstream_basin = rivers.at[subbasin_id, "downstream_ID"]
            if downstream_basin != -1 and downstream_basin not in all_subbasins.index:
                self.model.logger.warning(
                    f"Downstream basin {downstream_basin} for subbasin {subbasin_id} is not in the subbasins file. Setting downstream basin to -1 (assuming coastal outflow). This may lead to incorrect results if the downstream basin is actually a river basin."
                )
                downstream_basin = -1

            # if there is no downstream basin, no inland model is built
            if downstream_basin == -1:
                continue

            # Extend the model domain with the surrounding subbasins into which water
            # can spill: subbasins whose border with the domain is at most
            # domain_maximum_height_above_river_m above the bankfull water level of
            # the subbasin and its downstream basin, within domain_maximum_distance_m
            # of them, repeated until no subbasin is added. This way, the flood plain
            # is not cut off at the subbasin border on flat land, while the domain
            # stops at higher ground. Subbasins in the upstream catchment of the
            # subbasin are added too (on flat land the river floods them), but like
            # all added subbasins their rivers are not forced: they only store the
            # water that spills into them, and that flooding is part of the flood map.
            # The borders with low subbasins beyond the distance limit (outside the
            # upstream catchment) are opened, so that water does not pile up there.
            domain_subbasin_ids: list[int]
            distance_cut_subbasin_ids: list[int]
            (
                domain_subbasin_ids,
                distance_cut_subbasin_ids,
            ) = select_domain_subbasin_ids(
                subbasin_id=int(subbasin_id),  # ty:ignore[invalid-argument-type]
                simulated_subbasin_ids=[int(subbasin_id), int(downstream_basin)],  # ty:ignore[invalid-argument-type]
                subbasins=domain_subbasins,
                downstream_id_by_subbasin=rivers["downstream_ID"],
                elevation=domain_elevation,
                river_water_levels=river_water_levels[
                    river_water_levels["river_id"].isin([subbasin_id, downstream_basin])
                ],
                maximum_height_above_river_m=self.config[
                    "domain_maximum_height_above_river_m"
                ],
                maximum_distance_m=self.config["domain_maximum_distance_m"],
            )

            # Follow the main river from the downstream basin through the domain.
            # The river outflow boundary is placed in the first subbasin on the main
            # river downstream of the domain (the outflow subbasin), which is added to
            # the domain; only its flood map is not used. When the main river flows
            # into the sea within the domain, the outflow is at the river mouth.
            main_river_ids, outflow_subbasin_id = follow_main_river(
                downstream_subbasin_id=int(downstream_basin),
                domain_subbasin_ids=domain_subbasin_ids,
                downstream_id_by_subbasin=rivers["downstream_ID"],
                available_subbasin_ids=all_subbasins.index,
            )
            domain_subbasin_ids.extend(
                main_river_id
                for main_river_id in main_river_ids
                if main_river_id not in domain_subbasin_ids
            )

            # The simulated subbasins: the subbasin and the subbasins on the main
            # river. The main river subbasins are marked as downstream outflow
            # subbasins: they are not forced with a return period hydrograph, but
            # with a constant inflow of their other tributaries.
            region_subbasins = all_subbasins.loc[
                [int(subbasin_id)] + main_river_ids  # ty:ignore[invalid-argument-type]
            ].copy()
            region_rivers = rivers.copy()
            region_subbasins["is_downstream_outflow"] = region_subbasins.index.isin(
                main_river_ids
            )
            region_rivers.loc[main_river_ids, "is_downstream_outflow"] = True
            region_rivers["is_outflow_subbasin"] = (
                region_rivers.index == outflow_subbasin_id
            )

            domain: gpd.GeoDataFrame = all_subbasins.loc[domain_subbasin_ids]
            # Water that reaches the coast of a subbasin in the domain flows into the
            # sea: the coastlines of all subbasins without another subbasin between
            # them and the sea are outflow boundaries.
            coastline: gpd.GeoDataFrame = get_coastline(
                domain_subbasins=domain_subbasins.loc[domain_subbasin_ids],
                subbasins=domain_subbasins,
                tolerance=border_tolerance,
                sea_coastline=sea_coastline,
            )
            # the outflow subbasin on the main river may be beyond the distance limit,
            # but it is part of the domain, so its border is not opened
            distance_cut_subbasin_ids = [
                cut_id
                for cut_id in distance_cut_subbasin_ids
                if cut_id not in domain_subbasin_ids
            ]
            open_borders: gpd.GeoDataFrame = get_shared_borders(
                domain_subbasins=domain_subbasins.loc[domain_subbasin_ids],
                neighbours=domain_subbasins.loc[distance_cut_subbasin_ids],
                tolerance=border_tolerance,
            )
            self.model.logger.info(
                f"Domain of the inland model of subbasin {subbasin_id}: "
                f"{len(domain_subbasin_ids)} subbasins ({len(coastline)} with a "
                f"coastline: {coastline.index.tolist()}), open borders with the "
                f"subbasins beyond the distance limit {distance_cut_subbasin_ids}, "
                f"main river {main_river_ids}, outflow subbasin "
                f"{outflow_subbasin_id if outflow_subbasin_id is not None else 'none (river mouth in the domain)'}."
            )

            sfincs_inland_root_model: SFINCSRootModel = self.build(
                name=f"inland_subbasin_{subbasin_id}",
                subbasins=region_subbasins,
                domain=domain,
                coastline=coastline,
                open_borders=open_borders,
                all_rivers=region_rivers,
                coastal=False,
            )
            del region_rivers, region_subbasins, domain, coastline, open_borders

            any_model_rebuilt |= sfincs_inland_root_model.is_build_from_scratch
            model_hashes[sfincs_inland_root_model.name] = (
                sfincs_inland_root_model.model_hash
            )
            inland_model_names.append(sfincs_inland_root_model.name)

            # release the root model (including its grid and subgrid data) before
            # moving on to the next subbasin
            sfincs_inland_root_model.close()
            del sfincs_inland_root_model
            gc.collect()

        discharge_for_return_periods: pd.DataFrame | None = None
        if inland_model_names:
            discharge_for_return_periods = self._load_discharge_for_return_periods(
                run_name
            )

        representative_year = self.config["representative_year"]
        if representative_year is None:
            representative_year = self.model.current_time.year

        flood_maps_hash: str | None = self._get_return_period_maps_hash(
            model_hashes=model_hashes,
            discharge_for_return_periods=discharge_for_return_periods,
            representative_year=representative_year if coastal else None,
            coastal_forcing_locations=coastal_forcing_locations if coastal else None,
            sea_level_rise=sea_level_rise if coastal else None,
        )

        return_periods_to_simulate: list[int] = self._get_return_periods_to_simulate(
            overwrite_flood_maps=overwrite_flood_maps,
            any_model_rebuilt=any_model_rebuilt,
            flood_maps_hash=flood_maps_hash,
        )
        if not return_periods_to_simulate:
            self.model.logger.info(
                "All return period flood maps are up to date. Nothing to simulate."
            )
            return

        # Remove the hashes of the maps that are regenerated, so that a map that is
        # only partially written (e.g., when the run crashes) is never seen as up to date.
        for return_period in return_periods_to_simulate:
            self._return_period_map_hash_path(return_period).unlink(missing_ok=True)

        # Pass 2: the SFINCS root models are read one at a time, all return periods
        # are simulated, and the resulting maximum flood depth maps are written to
        # (sparse) zarr files on disk before the model is released from memory. These
        # maps are merged per return period at the end, chunk by chunk. This keeps
        # memory use independent of both the number of subbasins and the size of
        # the (subgrid-resolution) maps.
        with tempfile.TemporaryDirectory(
            dir=self.simulation_root, prefix="return_period_flood_depth_"
        ) as tmp_dir:
            tile_dir: Path = Path(tmp_dir)
            tiles_by_return_period: dict[int, list[ZarrRaster]] = {
                return_period: [] for return_period in return_periods_to_simulate
            }
            # return periods for which at least one simulation was reused
            reused_return_periods: set[int] = set()

            if coastal:
                sfincs_coastal_root_model = SFINCSRootModel(
                    self.simulation_root, model_name, logger=self.model.logger
                ).read()
                for return_period in return_periods_to_simulate:
                    if self._reuse_max_flood_depth(
                        sfincs_coastal_root_model,
                        get_return_period_simulation_name(return_period, coastal=True),
                        tile_dir
                        / f"{sfincs_coastal_root_model.name}_rp{return_period}.zarr",
                        tiles_by_return_period[return_period],
                    ):
                        reused_return_periods.add(return_period)
                        continue
                    sfincs_coastal_simulation: SFINCSSimulation = sfincs_coastal_root_model.create_coastal_return_period_simulation(
                        self.model.output_folder,
                        return_period,
                        coastal_forcing_locations,
                        offset=coastal_offset,
                        sea_level_rise=sea_level_rise,
                        year=representative_year,
                    )
                    self._run_and_store_max_flood_depth(
                        sfincs_coastal_simulation,
                        tile_dir
                        / f"{sfincs_coastal_root_model.name}_rp{return_period}.zarr",
                        tiles_by_return_period[return_period],
                    )
                    del sfincs_coastal_simulation
                sfincs_coastal_root_model.close()
                del sfincs_coastal_root_model

            # Location (root, name) of the first inland root model, used for figures.
            figure_root_model_location: tuple[Path, str] | None = None

            for inland_model_name in inland_model_names:
                assert discharge_for_return_periods is not None
                sfincs_inland_root_model = SFINCSRootModel(
                    self.simulation_root, inland_model_name, logger=self.model.logger
                ).read()

                if figure_root_model_location is None:
                    figure_root_model_location = (
                        sfincs_inland_root_model.root,
                        sfincs_inland_root_model.name,
                    )

                # Reuse finished simulations first, so that the (costly) estimation
                # of the hydrographs is skipped when all simulations can be reused.
                return_periods_to_run: list[int] = []
                for return_period in return_periods_to_simulate:
                    if self._reuse_max_flood_depth(
                        sfincs_inland_root_model,
                        get_return_period_simulation_name(return_period, coastal=False),
                        tile_dir
                        / f"{sfincs_inland_root_model.name}_rp{return_period}.zarr",
                        tiles_by_return_period[return_period],
                    ):
                        reused_return_periods.add(return_period)
                    else:
                        return_periods_to_run.append(return_period)

                if return_periods_to_run:
                    sfincs_inland_root_model.estimate_discharge_for_return_periods(
                        discharge_by_river=discharge_for_return_periods,
                        return_periods=self.config["return_periods"],
                        p_value_threshold=self.config["p_value_threshold"],
                        selection_strategy=self.config["selection_strategy"],
                        fixed_shape=self.config["fixed_shape"],
                        write_figures=self.config["write_figures"],
                        hydrograph_shape=self.config["hydrograph_shape"]["method"],
                        shape_window_days=self.config["hydrograph_shape"][
                            "window_days"
                        ],
                        shape_tolerance=self.config["hydrograph_shape"]["tolerance"],
                    )

                    inflow_nodes: gpd.GeoDataFrame = (
                        sfincs_inland_root_model.active_rivers.copy()
                    )
                    inflow_nodes["geometry"] = inflow_nodes["geometry"].apply(
                        get_start_point
                    )

                    for return_period in return_periods_to_run:
                        sfincs_inland_simulation: SFINCSSimulation = self._create_inland_return_period_simulation(
                            sfincs_inland_root_model=sfincs_inland_root_model,
                            return_period=return_period,
                            inflow_nodes=inflow_nodes,
                            rivers=rivers,
                            discharge_for_return_periods=discharge_for_return_periods,
                        )
                        self._run_and_store_max_flood_depth(
                            sfincs_inland_simulation,
                            tile_dir
                            / f"{sfincs_inland_root_model.name}_rp{return_period}.zarr",
                            tiles_by_return_period[return_period],
                        )
                        del sfincs_inland_simulation
                    del inflow_nodes

                # release the root model (including its grid and subgrid data) before
                # moving on to the next subbasin
                sfincs_inland_root_model.close()
                del sfincs_inland_root_model
                gc.collect()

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
                # the hash is written only after the map is completely written, and
                # only when all simulations of the map were run with the current inputs
                if return_period in reused_return_periods:
                    self.model.logger.info(
                        f"Flood map for return period {return_period} uses reused "
                        "SFINCS simulations, whose inputs cannot be verified. "
                        "Not writing a hash for this map."
                    )
                elif flood_maps_hash is not None:
                    write_hash(
                        self._return_period_map_hash_path(return_period),
                        flood_maps_hash,
                    )
                gc.collect()

    def _return_period_map_path(self, return_period: int) -> Path:
        """Gets the path of the flood map for a return period.

        Args:
            return_period: The return period of the flood map.

        Returns:
            The path of the flood map.
        """
        return self.model.output_folder / "flood_maps" / f"{return_period}.zarr"

    def _return_period_map_hash_path(self, return_period: int) -> Path:
        """Gets the path of the hash of the inputs of the flood map for a return period.

        Args:
            return_period: The return period of the flood map.

        Returns:
            The path of the hash file.
        """
        return self.model.output_folder / "flood_maps" / f"{return_period}.hash"

    def _get_return_period_maps_hash(
        self,
        model_hashes: dict[str, str | None],
        discharge_for_return_periods: pd.DataFrame | None,
        representative_year: int | None,
        coastal_forcing_locations: gpd.GeoDataFrame | None,
        sea_level_rise: pd.DataFrame | None,
    ) -> str | None:
        """Creates a hash of all inputs of the return period flood maps.

        The return periods themselves are not part of the hash: whether a map exists
        is checked per return period.

        Args:
            model_hashes: The hash of each SFINCS root model, by model name. None for
                models that were not built with overwrite='auto'.
            discharge_for_return_periods: Discharge per river used to estimate the
                hydrographs. None if there are no inland models.
            representative_year: Year used for sea level rise of the coastal forcing.
                None if there is no coastal model.
            coastal_forcing_locations: Locations and water levels of the coastal
                forcing. None if there is no coastal model.
            sea_level_rise: Sea level rise per station and year. None if there is no
                coastal model.

        Returns:
            The hash, or None if any SFINCS root model has no hash, in which case it
            cannot be determined whether the maps are up to date.
        """
        if not model_hashes or any(
            model_hash is None for model_hash in model_hashes.values()
        ):
            return None

        parameters: dict[str, Any] = {
            "model_hashes": model_hashes,
            "discharge_for_return_periods": discharge_for_return_periods,
            "representative_year": representative_year,
            "coastal_forcing_locations": coastal_forcing_locations,
            "sea_level_rise": sea_level_rise,
            "minimum_flood_depth": self.config["minimum_flood_depth"],
            "flood_map_resolution": self.config["flood_map_resolution"],
            "p_value_threshold": self.config["p_value_threshold"],
            "selection_strategy": self.config["selection_strategy"],
            "fixed_shape": self.config["fixed_shape"],
            "hydrograph_shape": self.config["hydrograph_shape"],
            "coastal_only": self.config["coastal_only"],
        }
        return create_hash_from_parameters(parameters, code_path=Path(__file__).parent)

    def _get_return_periods_to_simulate(
        self,
        overwrite_flood_maps: bool | Literal["auto"],
        any_model_rebuilt: bool,
        flood_maps_hash: str | None,
    ) -> list[int]:
        """Determines for which return periods the flood map must be (re)generated.

        Args:
            overwrite_flood_maps: True: all maps. False: only maps that do not exist.
                'auto': also existing maps when a SFINCS root model was rebuilt or the
                inputs of the map changed.
            any_model_rebuilt: Whether any SFINCS root model was (re)built in this run.
            flood_maps_hash: The hash of the current inputs of the maps, or None if it
                is unknown.

        Returns:
            The return periods to simulate.
        """
        return_periods_to_simulate: list[int] = []
        for return_period in self.config["return_periods"]:
            flood_map_path: Path = self._return_period_map_path(return_period)
            if overwrite_flood_maps is True:
                reason: str | None = "overwrite is True"
            elif not flood_map_path.exists():
                reason = "map does not exist"
            elif overwrite_flood_maps is False:
                reason = None
            elif any_model_rebuilt:
                reason = "a SFINCS model was rebuilt"
            elif flood_maps_hash is None:
                reason = "not all SFINCS models have a hash, so map inputs are unknown"
            else:
                hash_path: Path = self._return_period_map_hash_path(return_period)
                if not hash_path.exists():
                    reason = "map has no hash"
                elif read_hash(hash_path) != flood_maps_hash:
                    reason = "map inputs changed"
                else:
                    reason = None

            if reason is None:
                self.model.logger.info(
                    f"Flood map for return period {return_period} is up to date at {flood_map_path}. Skipping."
                )
            else:
                self.model.logger.info(
                    f"Generating flood map for return period {return_period} ({reason})."
                )
                return_periods_to_simulate.append(return_period)
        return return_periods_to_simulate

    def _load_discharge_for_return_periods(self, run_name: str) -> pd.DataFrame:
        """Loads the discharge used to estimate the return period hydrographs.

        Uses both the spinup and run discharge when available, otherwise only one of them.

        Args:
            run_name: The name of the run to use for estimating return periods.

        Returns:
            DataFrame with the discharge per river.
        """
        spinup_name = self.model.config["spinup_name"]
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
            name=get_return_period_simulation_name(return_period, coastal=False),
            start_time=Q_df.index[0].to_pydatetime(),
            end_time=Q_df.index[-1].to_pydatetime(),
            create_max_intensity_map=True,
        )

        sfincs_inland_simulation: SFINCSSimulation = (
            sfincs_inland_root_model.create_simulation(
                event=event,
            )
        )

        sfincs_inland_simulation.set_discharge_forcing_from_nodes(
            nodes=inflow_nodes.to_crs(sfincs_inland_root_model.crs),
            timeseries=Q_df,
        )
        sfincs_inland_simulation.inflow_was_set = True
        return sfincs_inland_simulation

    def _reuse_max_flood_depth(
        self,
        sfincs_root_model: SFINCSRootModel,
        simulation_name: str,
        tile_path: Path,
        tiles: list[ZarrRaster],
    ) -> bool:
        """Reuses the maximum flood depth of an earlier, finished simulation, if allowed.

        Only when `reuse_floodmaps` is set in the config and the simulation has
        finished (see `SFINCSRootModel.has_completed_simulation`), its maximum flood
        depth is read from its `sfincs_map.nc` and written to a zarr file.

        Args:
            sfincs_root_model: The (read) root model of the simulation.
            simulation_name: The name of the simulation.
            tile_path: Path of the zarr file to write the maximum flood depth to.
            tiles: List to which the written maximum flood depth is appended.

        Returns:
            True if the simulation was reused, False if it must be run.
        """
        if not self.config["reuse_floodmaps"]:
            return False
        simulation_path: Path = sfincs_root_model.get_simulation_path(simulation_name)
        if not sfincs_root_model.has_completed_simulation(simulation_name):
            self.model.logger.info(
                f"No finished SFINCS simulation found in {simulation_path}. Running it."
            )
            return False

        self.model.logger.info(
            f"Reusing finished SFINCS simulation in {simulation_path}."
        )
        max_flood_depth: xr.DataArray = (
            sfincs_root_model.read_max_flood_depth_of_simulation(
                simulation_name,
                self.config["minimum_flood_depth"],
                output_path=tile_path,
                output_pixels_per_cell=self.flood_map_pixels_per_cell,
            )
        )
        # DataArrays with a cached .rio accessor form a reference cycle, so
        # they are only freed by the cyclic garbage collector.
        del max_flood_depth
        tiles.append(ZarrRaster(tile_path))
        gc.collect()
        return True

    def _run_and_store_max_flood_depth(
        self,
        simulation: SFINCSSimulation,
        tile_path: Path,
        tiles: list[ZarrRaster],
    ) -> None:
        """Runs a simulation, writes its maximum flood depth to a zarr file and releases it.

        The (subgrid-resolution) flood depth is written to disk chunk by chunk and is
        never loaded into memory as a whole.

        Args:
            simulation: The SFINCS simulation to run.
            tile_path: Path of the zarr file to write the maximum flood depth to.
            tiles: List to which the written maximum flood depth is appended.
        """
        simulation.run(gpu=self.config["SFINCS"]["gpu"])
        max_flood_depth: xr.DataArray = simulation.read_max_flood_depth(
            self.config["minimum_flood_depth"],
            output_path=tile_path,
            output_pixels_per_cell=self.flood_map_pixels_per_cell,
        )
        # DataArrays with a cached .rio accessor form a reference cycle, so
        # they are only freed by the cyclic garbage collector.
        del max_flood_depth
        tiles.append(ZarrRaster(tile_path))
        simulation.sfincs_root_model.close()
        gc.collect()

    def _write_return_period_map(
        self,
        return_period: int,
        tiles: list[ZarrRaster],
        subbasins: gpd.GeoDataFrame,
        coastal_boundary_exclude_mask: gpd.GeoDataFrame | None,
        figure_root_model_location: tuple[Path, str] | None,
    ) -> None:
        """Merges the maximum flood depth maps of a return period and writes the result.

        Args:
            return_period: The return period of the flood maps.
            tiles: The maximum flood depth maps of all simulations for this return period.
            subbasins: The subbasins of the model domain, used to create an empty map
                when there are no simulations.
            coastal_boundary_exclude_mask: Land polygons used to remove inundation in the sea.
                None if there is no coastal model.
            figure_root_model_location: Root folder and name of the SFINCS root model used
                as basemap for the figures. None if there are no inland models.
        """
        flood_map_path: Path = self._return_period_map_path(return_period)
        if tiles:
            flood_depth_return_period: xr.DataArray = merge_rasters_max_to_zarr(
                tiles,
                flood_map_path,
                logger=self.model.logger,
                clip_geometries=coastal_boundary_exclude_mask.geometry
                if coastal_boundary_exclude_mask is not None
                else None,
            )
            # the maps of the simulations are no longer needed, so remove them to
            # free disk space
            for tile in tiles:
                shutil.rmtree(tile.path, ignore_errors=True)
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

            # mask floodplain with land polygons to remove inundation in the sea
            if coastal_boundary_exclude_mask is not None:
                # a list, as rio.clip does not reproject a GeoSeries
                flood_depth_return_period = flood_depth_return_period.rio.clip(
                    list(coastal_boundary_exclude_mask.geometry),
                    coastal_boundary_exclude_mask.crs,
                    invert=False,
                )

            flood_depth_return_period = write_zarr(
                flood_depth_return_period,
                flood_map_path,
                crs=flood_depth_return_period.rio.crs,
            )

        if (
            figure_root_model_location is not None
            and self.config["write_figures"]
            and flood_depth_return_period.size > LARGE_FLOOD_MAP_PIXELS
        ):
            self.model.logger.info(
                f"Flood map for return period {return_period} has "
                f"{flood_depth_return_period.size} pixels, which is too large for a "
                "figure. Skipping the figure."
            )
            figure_root_model_location = None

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
                flood_depth_return_period.plot(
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
                ax.set_title(
                    f"Maximum Flood Depth — {return_period}-year Return Period"
                )
                fig.savefig(
                    figure_root / f"flood_depth_rp{return_period}.png",
                    dpi=300,
                    bbox_inches="tight",
                )
                plt.close(fig)

            # simulation.cleanup()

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
        if run_name == self.model.config["spinup_name"]:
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
        assert isinstance(discharge.index, pd.DatetimeIndex)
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

        spinup_name = self.model.config["spinup_name"]
        output_root = self.model.report_folder.parent.parent
        spinup_discharge = get_discharge_per_river(
            folder=output_root / spinup_name / "report" / "hydrology.routing",
            rivers=rivers,
            all_rivers=all_rivers,
        )

        start_time = spinup_discharge.index[0] + pd.DateOffset(years=10)
        spinup_discharge = spinup_discharge.loc[start_time:]
        assert isinstance(spinup_discharge.index, pd.DatetimeIndex)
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
            assert isinstance(discharge.index, pd.DatetimeIndex)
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
            get_land_cover_mannings_roughness_table()
            .set_index("esa_worldcover")["N"]
            .to_dict(),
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
