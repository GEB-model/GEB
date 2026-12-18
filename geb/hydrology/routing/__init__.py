"""Routing algorithms for river networks."""

import warnings
from collections import defaultdict
from functools import cached_property
from pathlib import Path
from time import time
from typing import TYPE_CHECKING, Any, Literal

import geopandas as gpd
import numpy as np
import pandas as pd
import pyflwdir
from affine import Affine
from numba import njit, prange
from tqdm import tqdm

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    ArrayInt64 as ArrayInt64,
    ArrayUint8,
    TwoDArrayBool,
    TwoDArrayFloat32,
    TwoDArrayInt32,
    TwoDArrayUint8,
)
from geb.hydrology.groundwater import (
    add_river_seepage_to_aquifer,
    exchange_groundwater_with_rivers,
)
from geb.hydrology.waterbodies import OFF, RESERVOIR
from geb.module import Module
from geb.numba_config import NUMBA_CACHE
from geb.store import Bucket
from geb.workflows import TimingModule, balance_check
from geb.workflows.extreme_value_analysis import (
    ReturnPeriodModel,
    gpd_return_level as gpd_return_level,
)
from geb.workflows.flood_protection import (
    read_flood_protection,
)
from geb.workflows.io import read_geom, read_table
from geb.workflows.river_network import (
    propagate_downstream as propagate_downstream,
    propagate_upstream as propagate_upstream,
)
from geb.workflows.roughness import get_floodplain_mannings_n

from .channels import Channels
from .geometry import (
    FLOODPLAIN_PROFILE_DEPTHS as FLOODPLAIN_PROFILE_DEPTHS,
    NUM_FLOODPLAIN_LEVELS as NUM_FLOODPLAIN_LEVELS,
    bankfull_mean_depth_for_roughness as bankfull_mean_depth_for_roughness,
    bankfull_width_from_upstream_area as bankfull_width_from_upstream_area,
    channel_mannings_n,
    compute_hydraulic_geometry_width,
    compute_top_width_from_depth,
    estimate_outflow_height,
    get_lake_factor,
    get_lake_outlet_width,
    normal_channel_depth_m as normal_channel_depth_m,
)
from .kinematic import update_node_kinematic as update_node_kinematic
from .local_inertial import LocalInertial as LocalInertial
from .river_surface import (
    MINIMUM_KINEMATIC_SLOPE_M_PER_M,
    MINIMUM_RESOLVED_CHANNEL_WIDTH_M,
    MINIMUM_WATER_SURFACE_SLOPE_M_PER_M as MINIMUM_WATER_SURFACE_SLOPE_M_PER_M,
    get_bank_height_m,
    get_meander_roughness_factor as get_meander_roughness_factor,
    get_reach_sinuosity as get_reach_sinuosity,
    place_channels_below_bank_top,
)

if TYPE_CHECKING:
    from geb.model import GEBModel, Hydrology


def get_discharge_per_river(
    rivers: gpd.GeoDataFrame,
    all_rivers: pd.DataFrame | None = None,
    source: Literal["file", "memory"] = "file",
    folder: Path | None = None,
    variables_to_report: dict[str, Any] | None = None,
) -> pd.DataFrame:
    """Read discharge for each river, adding its recorded branches.

    GEB records discharge at locations selected at the start of the run.
    A river has one report or several upstream branch reports, whose flows are
    added.

    Args:
        rivers: Rivers to read, indexed by integer river ID.
        all_rivers: River metadata accepted for compatibility with existing callers.
        source: Whether to read files or in-memory report buffers.
        folder: Report directory.
        variables_to_report: In-memory discharge report buffers (m³/s).

    Returns:
        Discharge (m³/s) indexed by time, with one column per river ID.

    Raises:
        ValueError: If the source or its required arguments are invalid.
        KeyError: If a requested river has no recorded discharge.
    """
    del all_rivers
    outflow_table: pd.DataFrame
    if source == "file":
        if folder is None:
            raise ValueError("folder must be provided if source is 'file'")
        outflow_table = read_table(folder / "river_outflow_hourly_m3_per_s.parquet")
    elif source == "memory":
        if variables_to_report is None:
            raise ValueError(
                "variables_to_report must be provided if source is 'memory'"
            )
        prefix: str = "river_outflow_hourly_m3_per_s_"
        outflow_table = pd.DataFrame(
            {
                key.removeprefix(prefix): pd.Series(
                    val["_data_array"][: val["_var_index"]],
                    index=val["_time_array"][: val["_var_index"]].astype(
                        "datetime64[s]"
                    ),
                )
                for key, val in variables_to_report.items()
                if key.startswith(prefix)
            }
        )
    else:
        raise ValueError(f"Unsupported source '{source}': expected 'file' or 'memory'")

    outflow_table.columns = outflow_table.columns.astype(str)

    # Saved names do not change when reservoir construction removes river cells.
    reports_by_river: dict[str, list[str]] = {}
    report_name: str
    for report_name in outflow_table.columns:
        reports_by_river.setdefault(report_name.split("_", 1)[0], []).append(
            report_name
        )

    discharge_data: dict[int, pd.Series] = {}
    river_id: int
    for river_id in rivers.index:
        river_name: str = str(river_id)
        if river_name not in reports_by_river:
            raise KeyError(f"No recorded discharge for river {river_id}")
        if river_name in outflow_table.columns:
            discharge_data[river_id] = outflow_table[river_name]
        else:
            # Add upstream branches at each timestamp, keeping missing values missing.
            discharge_data[river_id] = outflow_table[reports_by_river[river_name]].sum(
                axis=1, skipna=False
            )

    if not discharge_data:
        return pd.DataFrame()

    return pd.DataFrame(discharge_data)


def get_river_representative_xys(
    river_id: int, all_rivers: pd.DataFrame
) -> list[tuple[int, int]]:
    """Recursively find the nearest represented upstream rivers.

    Args:
        river_id: The ID of the river to find the upstream represented rivers for.
        all_rivers: A DataFrame containing all rivers in the model, with columns "represented_in_grid", "hydrography_xy", and "downstream_ID".

    Returns:
        A list of tuples containing the grid pixel coordinates of the nearest represented upstream rivers.
    """
    river = all_rivers.loc[river_id]
    if river["represented_in_grid"]:
        return [river["hydrography_xy"][-1]]

    upstream_rivers = all_rivers[all_rivers["downstream_ID"] == river_id]
    xys = []
    for idx, _ in upstream_rivers.iterrows():
        xys.extend(get_river_representative_xys(idx, all_rivers))
    return xys


@njit(parallel=True, cache=NUMBA_CACHE)
def calculate_wetted_channel_area(
    use_kinematic: ArrayBool,
    water_stage_m: ArrayFloat32,
    bed_elevation_m: ArrayFloat32,
    bankfull_width_m: ArrayFloat32,
    bankfull_depth_m: ArrayFloat32,
    shape_exponent: ArrayFloat32,
    floodplain_profile_widths_m: TwoDArrayFloat32,
    floodplain_side_slope_m_per_m: ArrayFloat32,
    river_width_alpha: ArrayFloat32,
    river_width_beta: ArrayFloat32,
    discharge_m3_s: ArrayFloat32,
    river_length_m: ArrayFloat32,
    cell_area_m2: ArrayFloat32,
    is_waterbody: ArrayBool,
    levee_depth_m: ArrayFloat32,
    wetted_channel_area_m2: ArrayFloat32,
) -> None:
    """Calculates wetted channel area for all river reaches across the grid in parallel without allocations.

    Differentiates between local inertial and kinematic routing reaches:
    - Local Inertial: Top width is determined from simulated water surface elevation relative
      to channel bed and cross-sectional geometry (in-bank power-law profile and overbank multi-level
      floodplain profile widths via compute_top_width_from_depth).
    - Kinematic: Top width is determined from instantaneous discharge using the hydraulic
      geometry power law w = alpha * |Q|^beta via compute_hydraulic_geometry_width.

    Args:
        use_kinematic: Boolean mask identifying kinematic wave reaches (True) vs local inertial reaches (False).
        water_stage_m: River water surface elevation array (meters).
        bed_elevation_m: Channel bed elevation array (meters).
        bankfull_width_m: Main channel bankfull width array (meters).
        bankfull_depth_m: Bankfull channel depth before floodplain spilling occurs (meters).
        shape_exponent: Power-law cross-sectional shape exponent array (dimensionless).
        floodplain_profile_widths_m: 2D array of 10-point cross-sectional top widths at fixed depth levels (meters).
        floodplain_side_slope_m_per_m: Valley side-slope ratio z (m/m horizontal:vertical).
        river_width_alpha: Channel width coefficient array for hydraulic geometry power law.
        river_width_beta: Channel width exponent array for hydraulic geometry power law.
        discharge_m3_s: Instantaneous discharge array (m³/s).
        river_length_m: Channel length per grid cell (meters).
        cell_area_m2: Planform area per grid cell (m²).
        is_waterbody: Boolean mask identifying lake/waterbody cells.
        levee_depth_m: Levee crest depth above the channel bed (meters); equals bankfull depth
            where there are no levees. Top width stays at bankfull width until the crest is overtopped.
        wetted_channel_area_m2: Pre-allocated output array receiving wetted channel area (m²).
    """
    n: int = use_kinematic.shape[0]
    for i in prange(n):
        if is_waterbody[i] or river_length_m[i] <= np.float32(0.0):
            wetted_channel_area_m2[i] = np.float32(0.0)
            continue

        if use_kinematic[i]:
            # Kinematic wave reaches derive channel width from instantaneous discharge
            top_width_m: np.float32 = compute_hydraulic_geometry_width(
                discharge_m3_s=discharge_m3_s[i],
                alpha=river_width_alpha[i],
                beta=river_width_beta[i],
            )
        else:
            # Local inertial reaches derive channel width from simulated depth and cross section geometry
            water_depth_m: np.float32 = water_stage_m[i] - bed_elevation_m[i]
            top_width_m = compute_top_width_from_depth(
                water_depth_m=water_depth_m,
                bankfull_depth_m=bankfull_depth_m[i],
                bankfull_width_m=bankfull_width_m[i],
                shape_exponent=shape_exponent[i],
                floodplain_widths=floodplain_profile_widths_m,
                row=i,
                side_slope_z=floodplain_side_slope_m_per_m[i],
                levee_depth_m=levee_depth_m[i],
            )

        wetted_channel_area_m2[i] = min(
            cell_area_m2[i], top_width_m * river_length_m[i]
        )


@njit(parallel=True, cache=NUMBA_CACHE)
def update_max_depth_above_bank(
    water_stage_m: ArrayFloat32,
    bed_elevation_m: ArrayFloat32,
    bankfull_depth_m: ArrayFloat32,
    is_river_channel: ArrayBool,
    max_depth_above_bank_m: ArrayFloat32,
) -> None:
    """Raises the running maximum of the water depth above the bank top in place.

    The depth above the bank top is the water stage minus the bank top (channel bed
    plus bankfull depth); it is negative while the water stays within the banks.
    The bank top is not the levee crest: on a river with levees a positive value means
    the water stands above the banks between the levees, not that the floodplain
    behind them is flooded. Cells that are not river channels are left unchanged.

    Args:
        water_stage_m: Water surface elevation per cell (m).
        bed_elevation_m: Channel bed elevation per cell (m).
        bankfull_depth_m: Bankfull channel depth per cell (m).
        is_river_channel: Whether a cell is a river channel of the local inertial routing.
        max_depth_above_bank_m: Running maximum per cell (m), updated in place.
    """
    for i in prange(water_stage_m.size):
        if is_river_channel[i]:
            depth_above_bank_m = water_stage_m[i] - (
                bed_elevation_m[i] + bankfull_depth_m[i]
            )
            if depth_above_bank_m > max_depth_above_bank_m[i]:
                max_depth_above_bank_m[i] = depth_above_bank_m


@njit(parallel=True, cache=NUMBA_CACHE)
def calculate_potential_river_evaporation(
    potential_evaporation_m: ArrayFloat32,
    wetted_channel_area_m2: ArrayFloat32,
    potential_evaporation_m3: ArrayFloat32,
) -> None:
    """Calculates potential river evaporation from wetted channel surface area in parallel without allocations.

    Args:
        potential_evaporation_m: Potential evaporation of open water per cell in the time step (m).
        wetted_channel_area_m2: Planform wetted channel surface area array (m²).
        potential_evaporation_m3: Pre-allocated output array receiving potential evaporation volume (m³).
    """
    n: int = wetted_channel_area_m2.shape[0]
    for i in prange(n):
        potential_evaporation_m3[i] = (
            potential_evaporation_m[i] * wetted_channel_area_m2[i]
        )


@njit(parallel=True, cache=NUMBA_CACHE)
def calculate_river_seepage_conductance(
    wetted_channel_area_m2: ArrayFloat32,
    riverbed_hydraulic_conductivity_m_s: ArrayFloat32,
    bed_elevation_m: ArrayFloat32,
    water_stage_m: ArrayFloat32,
    aquifer_conductance_m2_per_hour: ArrayFloat64,
    timestep_s: np.float32,
    seepage_conductance_m2: ArrayFloat64,
    maximum_seepage_m3: ArrayFloat64,
) -> None:
    """Calculates the conductance for river water that seeps into the aquifer.

    River water seeps through the riverbed and then flows through the aquifer to the
    rest of the cell (whose head is the cell mean), two resistances in series:

    1. Riverbed: Darcy seepage through the riverbed, with the head difference between the
       river stage and the water table below the river over the water depth:
       C_bed = k_bed * A_channel / max(water_stage - bed_elevation, 0.01) (m2 per step).
    2. Aquifer: the lateral flow between the river and the mean head of the cell
       (``C_aquifer``, ``GroundWater.get_river_seepage_conductance``): the drain formula
       of the aquifer, with the one river of the cell as the drain and half the cell width
       across the river as the flow length.

    Connected reach: V = C_bed * C_aquifer / (C_bed + C_aquifer) * (water_stage - head).
    At most the rate of a disconnected reach (unit gradient): V <= k_bed * A_channel * dt.
    The seepage itself follows from the groundwater head during the step
    (``exchange_groundwater_with_rivers``): none where the head is at or above the river
    stage (groundwater drainage handles gaining reaches). The routing solver limits the
    loss to the water in the river.

    Args:
        wetted_channel_area_m2: Planform wetted channel surface area array (m²).
        riverbed_hydraulic_conductivity_m_s: Riverbed hydraulic conductivity array (m/s).
        bed_elevation_m: Channel bed elevation array (meters).
        water_stage_m: River water stage elevation array (meters).
        aquifer_conductance_m2_per_hour: Conductance of the aquifer between the river and
            the mean head of the cell (m²/hour).
        timestep_s: Routing step duration (seconds).
        seepage_conductance_m2: Pre-allocated output array receiving the conductance of
            the riverbed and the aquifer in series (m² per step), 0 where no river water
            can seep into the aquifer.
        maximum_seepage_m3: Pre-allocated output array receiving the seepage of a
            disconnected reach (m³ per step).
    """
    n: int = wetted_channel_area_m2.shape[0]
    for i in prange(n):
        wetted_area: np.float32 = wetted_channel_area_m2[i]
        hydraulic_conductivity: np.float32 = riverbed_hydraulic_conductivity_m_s[i]
        aquifer_conductance_m2: np.float64 = aquifer_conductance_m2_per_hour[i] * (
            np.float64(timestep_s) / 3600.0
        )
        # not (x > 0) also leaves out NaN
        if (
            not wetted_area > np.float32(0.0)
            or not hydraulic_conductivity > np.float32(0.0)
            or not aquifer_conductance_m2 > 0.0
        ):
            seepage_conductance_m2[i] = 0.0
            maximum_seepage_m3[i] = 0.0
            continue

        water_depth_m: np.float32 = max(
            water_stage_m[i] - bed_elevation_m[i], np.float32(0.01)
        )
        riverbed_conductance_m2: np.float64 = (
            np.float64(hydraulic_conductivity)
            * np.float64(wetted_area)
            * np.float64(timestep_s)
            / np.float64(water_depth_m)
        )
        seepage_conductance_m2[i] = (
            riverbed_conductance_m2
            * aquifer_conductance_m2
            / (riverbed_conductance_m2 + aquifer_conductance_m2)
        )
        maximum_seepage_m3[i] = (
            np.float64(hydraulic_conductivity)
            * np.float64(wetted_area)
            * np.float64(timestep_s)
        )


@njit(cache=NUMBA_CACHE)
def _accumulate_waterbody_runoff_and_evaporation(
    active_wb_cells: ArrayInt32,
    wb_cell_indices: ArrayInt32,
    side_flow: ArrayFloat32,
    potential_evaporation_m: ArrayFloat32,
    wb_cell_counts: ArrayInt32,
    lake_area: ArrayFloat32,
    wb_storage: ArrayFloat64,
    return_flow_m3_to_wb: ArrayFloat32,
    wb_potential_river_evaporation_buffer_m3: ArrayFloat32,
    wb_act_evap_buf: ArrayFloat32,
) -> None:
    """Accumulates lateral runoff and computes evaporation for waterbodies in-place without allocations.

    Args:
        active_wb_cells: Waterbody ID for each waterbody grid cell.
        wb_cell_indices: Linear grid cell indices corresponding to waterbodies.
        side_flow: Lateral sideflow array in m³ per grid cell (modified in-place).
        potential_evaporation_m: Potential evaporation of open water per cell in the time step (m).
        wb_cell_counts: Total number of active grid cells per waterbody.
        lake_area: Surface area per waterbody (m²).
        wb_storage: Waterbody storage array in m³ (modified in-place).
        return_flow_m3_to_wb: Prescribed return flow volume per waterbody (m³).
        wb_potential_river_evaporation_buffer_m3: Reusable buffer for intermediate potential evaporation (m³).
        wb_act_evap_buf: Reusable buffer for output actual evaporation (m³).
    """
    n_active: int = active_wb_cells.shape[0]
    n_wb: int = wb_storage.shape[0]

    for w in range(n_wb):
        if w < return_flow_m3_to_wb.shape[0]:
            wb_storage[w] += return_flow_m3_to_wb[w]
        wb_potential_river_evaporation_buffer_m3[w] = np.float32(0.0)

    for k in range(n_active):
        w_id: int = active_wb_cells[k]
        c_idx: int = wb_cell_indices[k]
        wb_storage[w_id] += side_flow[c_idx]
        side_flow[c_idx] = np.float32(0.0)
        wb_potential_river_evaporation_buffer_m3[w_id] += potential_evaporation_m[c_idx]

    for w in range(n_wb):
        if wb_cell_counts[w] > 0:
            pot_evap: np.float64 = (
                np.float64(wb_potential_river_evaporation_buffer_m3[w])
                / np.float64(wb_cell_counts[w])
            ) * np.float64(lake_area[w])
            act_evap: np.float64 = min(pot_evap, wb_storage[w])
            wb_storage[w] -= act_evap
            wb_act_evap_buf[w] = np.float32(act_evap)
        else:
            wb_act_evap_buf[w] = np.float32(0.0)


@njit(cache=NUMBA_CACHE)
def _compute_retention_basin_evaporation(
    retention_cell_indices: ArrayInt32,
    retention_cell_basin_ids: ArrayInt32,
    retention_basin_cell_counts: ArrayInt32,
    retention_basin_area: ArrayFloat32,
    potential_evaporation_m: ArrayFloat32,
    retention_storage: ArrayFloat32,
    pot_evap_buf: ArrayFloat32,
    act_evap_buf: ArrayFloat32,
) -> None:
    """Computes retention basin evaporation in-place without array allocations.

    Potential evaporation of a basin is the mean reference evaporation over the
    basin's cells times the basin's water surface area.

    Args:
        retention_cell_indices: Linear grid cell indices for retention basin nodes.
        retention_cell_basin_ids: Retention basin ID for each retention node.
        retention_basin_cell_counts: Number of grid cells per retention basin.
        retention_basin_area: Nominal water surface area per retention basin (m²).
        potential_evaporation_m: Potential evaporation of open water per cell in the time step (m).
        retention_storage: Retention basin storage array in m³ (modified in-place).
        pot_evap_buf: Reusable buffer for intermediate potential evaporation (m³).
        act_evap_buf: Reusable buffer for output actual evaporation (m³).
    """
    n_basins: int = retention_storage.shape[0]
    for b in range(n_basins):
        pot_evap_buf[b] = np.float32(0.0)

    n_cells: int = retention_cell_indices.shape[0]
    for k in range(n_cells):
        b_id: int = retention_cell_basin_ids[k]
        c_idx: int = retention_cell_indices[k]
        pot_evap_buf[b_id] += potential_evaporation_m[c_idx]

    for b in range(n_basins):
        if retention_basin_cell_counts[b] > 0:
            pot_evap_buf[b] = (
                pot_evap_buf[b]
                / np.float32(retention_basin_cell_counts[b])
                * retention_basin_area[b]
            )
        act_evap: np.float32 = min(pot_evap_buf[b], retention_storage[b])
        retention_storage[b] -= act_evap
        act_evap_buf[b] = act_evap


def create_river_network(
    ldd_uncompressed: TwoDArrayUint8, mask: TwoDArrayBool, transform: Affine
) -> pyflwdir.FlwdirRaster:
    """Create a river network from a local drain direction (LDD) array.

    Args:
        ldd_uncompressed: A 2D array with the local drain direction (LDD) values.
        mask: A 2D boolean array with the same shape as the LDD array, where True indicates
            that the cell is part of the river network.
        transform: The affine transformation for the river network.

    Returns:
        A FlwdirRaster object representing the river network.
    """
    return pyflwdir.from_array(
        ldd_uncompressed,
        ftype="ldd",
        latlon=True,
        mask=mask,
        transform=transform,
    )


@njit(cache=NUMBA_CACHE)
def fill_discharge_in_waterbodies(
    discharge_m3_s: ArrayFloat32,
    upstream_matrix_from_up_to_downstream: TwoDArrayInt32,
    idxs_up_to_downstream: ArrayInt32,
) -> ArrayFloat32:
    """Fill the discharge in waterbodies based on the discharge in upstream cells.

    Args:
        discharge_m3_s: A 1D array with the discharge in m3/s for
            each cell in the river network. Discharge in waterbodies is NaN.
        upstream_matrix_from_up_to_downstream: Upstream matrix from the river network, which is
            a 2D array. For each cell (first dimension) in the river network, it contains the indices of the upstream cells (second dimension).
            -1 indicates no upstream cell.
        idxs_up_to_downstream: Indices of the cells in the river network, associated with the upstream_matrix_from_up_to_downstream.

    Returns:
        A 1D array with the discharge in m3/s for each cell in the river network, where the discharge in waterbodies is filled based on the discharge in upstream cells.
    """
    for i in range(upstream_matrix_from_up_to_downstream.shape[0]):
        node: np.int32 = idxs_up_to_downstream[i]
        if np.isnan(discharge_m3_s[node]):
            upstream_nodes: ArrayInt32 = upstream_matrix_from_up_to_downstream[i]

            discharge_m3_s_node: np.float32 = np.float32(0.0)

            for upstream_node in upstream_nodes:
                if upstream_node == -1:
                    break

                upstream_discharge_m3_s: np.float32 = discharge_m3_s[upstream_node]
                if not np.isnan(upstream_discharge_m3_s):
                    discharge_m3_s_node += discharge_m3_s[upstream_node]

            discharge_m3_s[node] = discharge_m3_s_node

    return discharge_m3_s


class RoutingVariables(Bucket):
    """Routing variables."""

    discharge_step_count: int
    sum_of_all_discharge_steps: ArrayFloat64
    annual_peak_discharge_m3_s: ArrayFloat32
    water_surface_slope_at_annual_peak_m_per_m: ArrayFloat32
    sum_of_log_flood_slope: ArrayFloat64
    flood_slope_years: ArrayInt32
    closed_flood_slope_years: int
    rivers: gpd.GeoDataFrame
    river_ids: ArrayInt32
    river_ids_no_waterbodies_removed: ArrayInt32
    active_rivers: gpd.GeoDataFrame
    observed_average_river_width: ArrayFloat32
    river_width: ArrayFloat32
    river_storage_m3: ArrayFloat64
    water_stage_m: ArrayFloat32
    discharge_in_rivers_m3_s_substep: ArrayFloat32
    discharge_m3_s_per_substep: TwoDArrayFloat32
    retention_basin_storage_m3: ArrayFloat32
    retention_basin_storage_m3_per_substep: TwoDArrayFloat32
    discharge_m3_s: ArrayFloat32
    retention_inflow_m3_daily: ArrayFloat32
    retention_outflow_m3_daily: ArrayFloat32
    river_storage_alpha: ArrayFloat32
    river_storage_beta: ArrayFloat32
    river_width_alpha: ArrayFloat32
    river_width_beta: ArrayFloat32
    river_transmission_loss_m3: ArrayFloat32
    levee_depth_m: ArrayFloat32


def select_active_rivers(
    rivers: gpd.GeoDataFrame,
    include_rivers_not_represented_in_grid: bool = False,
) -> gpd.GeoDataFrame:
    """Select river segments simulated inside the model domain.

    Downstream outflow segments are excluded. A segment absent from the routing
    grid is retained only when it connects to an upstream segment in that grid,
    unless include_rivers_not_represented_in_grid is True.

    Args:
        rivers: Built river network indexed by river ID.
        include_rivers_not_represented_in_grid: Whether to include river segments
            that are not represented in the routing grid.

    Returns:
        Active river geometries and their original attributes.
    """
    active_rivers: gpd.GeoDataFrame = rivers[
        (~rivers["is_downstream_outflow"]) & (~rivers["is_further_downstream_outflow"])
    ]

    if include_rivers_not_represented_in_grid:
        return active_rivers.copy()

    to_remove: set[int] = set()
    river_id: int
    for river_id in active_rivers.index[~active_rivers["represented_in_grid"]]:
        to_search: set[int] = {river_id}
        upstream_rivers: set[int] = set()
        while to_search:
            current_id: int = to_search.pop()
            upstream_segments: pd.DataFrame = rivers[
                rivers["downstream_ID"] == current_id
            ]
            represented: pd.Series = upstream_segments["represented_in_grid"]
            upstream_rivers.update(upstream_segments.index[represented])
            to_search.update(upstream_segments.index[~represented])
        # If no connected upstream segments are represented on the grid, exclude this reach
        if not upstream_rivers:
            to_remove.add(river_id)

    active_rivers = active_rivers[~active_rivers.index.isin(to_remove)]

    return active_rivers.copy()


def prune_starved_river_cells(
    waterbody_id: TwoDArrayInt32,
    waterbody_outflows: TwoDArrayInt32,
    river_ids: TwoDArrayInt32,
    flow_raster: pyflwdir.FlwdirRaster,
) -> TwoDArrayInt32:
    """Prune river cells downstream of non-outflow waterbody cells that receive no river inflow.

    When waterbodies are resolved with a single designated outflow point, non-outflow
    lake cells do not release discharge into downstream channels. Any river channels
    originating from non-outflow lake cells that receive no other upstream inflows
    (from active rivers or designated outflows) are starved abandoned channels.
    This function modifies river_ids in-place to set starved channel cells to -1.

    Args:
        waterbody_id: 2D array of water body IDs (-1 for non-waterbody).
        waterbody_outflows: 2D array containing waterbody IDs at outflow points and -1 elsewhere.
        river_ids: 2D array of river reach IDs (-1 for non-river).
        flow_raster: FlwdirRaster flow direction object.

    Returns:
        Updated 2D array of river IDs with starved channels set to -1.
    """
    flat_river_ids: ArrayInt32 = river_ids.ravel()
    flat_wb_id: ArrayInt32 = waterbody_id.ravel()
    flat_outflows: ArrayInt32 = waterbody_outflows.ravel()
    idxs_ds: ArrayInt64 = flow_raster.idxs_ds

    non_outflow_mask: ArrayBool = (flat_wb_id != -1) & (flat_outflows == -1)
    non_outflow_idxs: ArrayInt64 = np.where(non_outflow_mask)[0]
    if non_outflow_idxs.size == 0:
        return river_ids

    downstream_idxs: ArrayInt64 = idxs_ds[non_outflow_idxs]
    valid_candidates: ArrayBool = (
        (downstream_idxs != -1)
        & (downstream_idxs != non_outflow_idxs)
        & (flat_river_ids[downstream_idxs] != -1)
        & (flat_wb_id[downstream_idxs] == -1)
    )
    if not np.any(valid_candidates):
        return river_ids

    # Upstream mapping tracking cells that drain into each node
    up_map: defaultdict[int, list[int]] = defaultdict(list)
    for u, d in enumerate(idxs_ds):
        if d != -1 and d != u:
            up_map[int(d)].append(int(u))

    def has_valid_river_inflow(cell: int) -> bool:
        for u in up_map.get(cell, ()):
            # Active lake outflow or active river outside waterbodies
            if flat_outflows[u] != -1 or (
                flat_wb_id[u] == -1 and flat_river_ids[u] != -1
            ):
                return True
        return False

    queue: list[int] = [int(idx) for idx in set(downstream_idxs[valid_candidates])]
    visited: set[int] = set()

    while queue:
        curr: int = queue.pop()
        if curr in visited or flat_wb_id[curr] != -1 or flat_river_ids[curr] == -1:
            continue
        visited.add(curr)

        if not has_valid_river_inflow(curr):
            flat_river_ids[curr] = -1
            ds: int = int(idxs_ds[curr])
            if (
                ds != -1
                and ds != curr
                and flat_wb_id[ds] == -1
                and flat_river_ids[ds] != -1
            ):
                queue.append(ds)

    return river_ids


class Routing(Module):
    """Routing module of the hydrological model.

    Args:
        model: The GEB model instance.
        hydrology: The hydrology submodel instance.
    """

    var: RoutingVariables
    inflow: dict[tuple[int, int], ArrayFloat32]
    floodplain_profile_widths_m: TwoDArrayFloat32
    floodplain_dead_storage_areas_m2: TwoDArrayFloat32
    floodplain_side_slope_m_per_m: ArrayFloat32
    # per-river-cell stream geometry, set in channels.py
    _stream_width_m: ArrayFloat32
    _stream_bankfull_depth_m: ArrayFloat32
    _stream_floodplain_width_m: ArrayFloat32
    _stream_floodplain_conveyance: ArrayFloat32
    use_kinematic: ArrayBool
    shape_exponent: ArrayFloat32
    daily_max_depth_above_bank_m: ArrayFloat32

    def __init__(self, model: GEBModel, hydrology: Hydrology) -> None:
        """Initialize the Routing module.

        Args:
            model: The GEB model instance.
            hydrology: The hydrology submodel instance.

        Raises:
            ValueError: If inflow is configured on a waterbody cell.
        """
        super().__init__(model)

        self.config = model.config["hydrology"]["routing"]
        self.fix_river_geometry_after_spinup: bool = bool(
            self.config["fix_river_geometry_after_spinup"]
        )

        self.default_missing_channel_width: float = 0.5  # 0.5 is based on assumption here, but could be improved: https://pubs.usgs.gov/publication/wri854004
        self.default_minimum_discharge_m3_per_s: float = 0.01

        self.hydrology = hydrology

        self.HRU = hydrology.HRU
        self.grid = hydrology.grid

        self.ldd: ArrayUint8 = self.grid.load2d(
            self.model.files["grid"]["routing/ldd"],
        )

        mask: TwoDArrayBool = ~self.grid.mask

        ldd_uncompressed: TwoDArrayUint8 = np.full_like(mask, 255, dtype=self.ldd.dtype)
        ldd_uncompressed[mask] = self.ldd.ravel()

        self.river_network: pyflwdir.FlwdirRaster = create_river_network(
            ldd_uncompressed=ldd_uncompressed, mask=mask, transform=self.grid.transform
        )
        self.river_network.order_cells(method="walk")
        mapper: ArrayInt32 = np.full(self.river_network.size + 1, -1, dtype=np.int32)
        indices_init: ArrayInt64 = np.arange(self.river_network.size, dtype=np.int32)[
            self.river_network.mask
        ]
        mapper[indices_init] = np.arange(indices_init.size, dtype=np.int32)
        self._compressed_routing_seq: ArrayInt32 = mapper[self.river_network.idxs_seq]
        unmasked_ds: ArrayInt32 = self.river_network.idxs_ds[indices_init]
        self._compressed_ds: ArrayInt32 = mapper[unmasked_ds]

        self.basin_ids: TwoDArrayInt32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["routing/basin_ids"], compress=False
        )

        self.retention_basin_ids: ArrayInt32 = self.grid.load2d(
            self.model.files["grid"]["routing/retention_basin_ids"],
        )
        self.retention_basin_data: pd.DataFrame = read_geom(
            self.model.files["geom"]["routing/retention_basins"]
        ).set_index("ID")
        # ensure retention basin data is continuous and starts from 0
        assert (
            self.retention_basin_data.empty  # allow empty retention basin data
            or (
                (self.retention_basin_data.index.min() == 0)
                and (
                    self.retention_basin_data.index.max()
                    == len(self.retention_basin_data) - 1
                )
            )
        ), "Retention basin data index must be continuous and start from 0"

        # initialize static retention arrays
        self.retention_max_storage_m3 = self.retention_basin_data[
            "retention_max_storage_m3"
        ].to_numpy(dtype=np.float32, copy=True)
        if np.isnan(self.retention_max_storage_m3).any():
            self.model.logger.warning(
                "Retention basin data contains NaN values in 'retention_max_storage_m3'. "
                "These will be treated as 0.0 m3. Please check your input data."
            )
            self.retention_max_storage_m3[np.isnan(self.retention_max_storage_m3)] = 0.0

        self.controlled_retention = self.retention_basin_data[
            "controlled_retention"
        ].to_numpy(dtype=bool, copy=True)

        self.retention_activation_threshold_m3_s = np.full(
            len(self.retention_basin_data), np.inf, dtype=np.float32
        )
        self.retention_basin_is_active = self.retention_basin_data["active"]

        if not self.retention_basin_data.empty:
            self._retention_basin_area: ArrayFloat32 = (
                self.retention_max_storage_m3 / np.float32(3.0)
            ).astype(np.float32)
            self._retention_cell_mask: ArrayBool = self.retention_basin_ids != -1
            self._retention_cell_indices: ArrayInt32 = np.where(
                self._retention_cell_mask
            )[0].astype(np.int32)
            self._retention_cell_basin_ids: ArrayInt32 = self.retention_basin_ids[
                self._retention_cell_indices
            ]
            self._retention_basin_cell_counts: ArrayInt32 = np.bincount(
                self._retention_cell_basin_ids,
                minlength=len(self.retention_basin_data),
            ).astype(np.int32)
        else:
            self._retention_basin_area = np.zeros(0, dtype=np.float32)
            self._retention_cell_mask = np.zeros(0, dtype=bool)
            self._retention_cell_indices = np.zeros(0, dtype=np.int32)
            self._retention_cell_basin_ids = np.zeros(0, dtype=np.int32)
            self._retention_basin_cell_counts = np.zeros(0, dtype=np.int32)

        # Initialize reusable buffers to avoid heap allocations in hourly step()
        self._potential_river_evaporation_buffer_m3: ArrayFloat32 = (
            self.grid.full_compressed(0, dtype=np.float32)
        )
        self._side_flow_buffer_m3: ArrayFloat32 = self.grid.full_compressed(
            0, dtype=np.float32
        )
        self._over_abstraction_daily: ArrayFloat32 = self.grid.full_compressed(
            0, dtype=np.float32
        )
        self._evaporation_in_rivers_m3: ArrayFloat32 = self.grid.full_compressed(
            0, dtype=np.float32
        )
        self._potential_transmission_loss_buffer_m3: ArrayFloat32 = (
            self.grid.full_compressed(0, dtype=np.float32)
        )
        # float64 like MODFLOW: the hourly drainage must match its storage to the m3
        self._river_seepage_conductance_m2_per_hour: ArrayFloat64 = (
            self.grid.full_compressed(0.0, dtype=np.float64)
        )
        # riverbed and aquifer in series, and the seepage of a disconnected reach
        self._seepage_conductance_buffer_m2_per_hour: ArrayFloat64 = (
            self.grid.full_compressed(0.0, dtype=np.float64)
        )
        self._maximum_seepage_buffer_m3_per_hour: ArrayFloat64 = (
            self.grid.full_compressed(0.0, dtype=np.float64)
        )
        self._groundwater_head_top_layer_m: ArrayFloat64 = self.grid.full_compressed(
            0, dtype=np.float64
        )
        self._wetted_channel_area_buffer_m2: ArrayFloat32 = self.grid.full_compressed(
            0, dtype=np.float32
        )
        self._riverbed_hydraulic_conductivity_m_per_s: ArrayFloat32 = (
            self.grid.full_compressed(0, dtype=np.float32)
        )
        self.var.river_transmission_loss_m3 = self.grid.full_compressed(
            0, dtype=np.float32
        )
        self.groundwater_drainage_m3: ArrayFloat64 = self.grid.full_compressed(
            0, dtype=np.float64
        )
        self._groundwater_drainage_buffer_m3: ArrayFloat64 = self.grid.full_compressed(
            0, dtype=np.float64
        )
        # the hourly groundwater drainage of the current day, for the flood model
        self.groundwater_drainage_m3_per_hour: TwoDArrayFloat32 = np.zeros(
            (24, self.grid.compressed_size), dtype=np.float32
        )
        self._remaining_groundwater_storage_m3: ArrayFloat64 = (
            self.grid.full_compressed(0, dtype=np.float64)
        )
        self._pot_evap_ret_buf: ArrayFloat32 = np.zeros(
            len(self.retention_basin_data), dtype=np.float32
        )
        self._retention_act_evap_buf: ArrayFloat32 = np.zeros(
            len(self.retention_basin_data), dtype=np.float32
        )
        self._wb_cell_mask: ArrayBool = np.zeros(0, dtype=bool)
        self._not_wb_cell_mask: ArrayBool = np.zeros(0, dtype=bool)
        self._wb_cell_indices: ArrayInt32 = np.zeros(0, dtype=np.int32)
        self._active_wb_cells: ArrayInt32 = np.zeros(0, dtype=np.int32)
        self._wb_cell_counts: ArrayInt32 = np.zeros(0, dtype=np.int32)
        self._wb_potential_river_evaporation_buffer_m3: ArrayFloat32 = np.zeros(
            0, dtype=np.float32
        )
        self._wb_act_evap_buf: ArrayFloat32 = np.zeros(0, dtype=np.float32)
        self._wb_outflow_rate_buf: ArrayFloat32 = np.zeros(0, dtype=np.float32)
        self._reservoir_indices: ArrayInt32 = np.zeros(0, dtype=np.int32)
        self._river_cell_indices: ArrayInt32 = np.zeros(0, dtype=np.int32)
        self.var.discharge_m3_s = self.grid.full_compressed(0, dtype=np.float32)

        self._inflow_list: list[tuple[int, ArrayFloat32]] = []
        self.inflow_idx: int = -1  # index for the current time step in the inflow data
        if "routing/inflow_m3_per_s" in self.model.files["table"]:
            inflow_per_location: pd.DataFrame = read_table(
                self.model.files["table"]["routing/inflow_m3_per_s"]
            )
            # select the right time steps from the inflow data
            expected_time_steps = pd.date_range(
                start=self.model.simulation_start,
                end=self.model.simulation_end + self.model.timestep_length,
                freq="H",
            )
            inflow_per_location = inflow_per_location.loc[expected_time_steps]

            inflow_locations: gpd.GeoDataFrame = read_geom(
                self.model.files["geom"]["routing/inflow_locations"]
            ).set_index("ID")  # ty:ignore[invalid-assignment]
            for inflow_id, inflow in inflow_per_location.items():
                location: pd.Series = inflow_locations.loc[inflow_id]
                y: int = location["y"]
                x: int = location["x"]
                cell_idx: int = self.grid.linear_mapping[y, x]
                if self.grid.var.waterbody_ids[cell_idx] != -1:
                    raise ValueError("Inflow cannot be added to waterbody cells.")
                inflow_arr = inflow.to_numpy(dtype=np.float32)
                self._inflow_list.append((cell_idx, inflow_arr))

            assert self.model.current_time == inflow_per_location.index[0]

        self.var.retention_basin_storage_m3_per_substep = np.full(
            (24, mask.size),
            0,
            dtype=np.float32,
        )

        if self.model.in_spinup:
            self.spinup()

    @cached_property
    def channels(self) -> Channels:
        """Channel sizing: bankfull discharge, width, depth and levees (see Channels)."""
        return Channels(self)

    def load_rivers(
        self,
        active_waterbody_ids: ArrayInt32 | None = None,
    ) -> tuple[gpd.GeoDataFrame, ArrayInt32, ArrayInt32]:
        """Load river geometries, excluding active waterbody cells.

        Args:
            active_waterbody_ids: IDs of waterbodies active in the model. Before
                waterbodies are loaded, use their construction years instead.

        Returns:
            River geometries, river IDs excluding active waterbodies, and
            the original river IDs.
        """
        waterbody_ids_grid: TwoDArrayInt32 = self.grid.load2d(
            self.model.files["grid"]["waterbodies/waterbody_id"], compress=False
        )
        if active_waterbody_ids is None:
            waterbody_data_path: Path = self.model.files["geom"][
                "waterbodies/waterbody_data"
            ]
            waterbody_data: pd.DataFrame = read_geom(waterbody_data_path).set_index(
                "waterbody_id"
            )
            # Lakes and reservoirs with unknown dates are active from the start.
            construction_years: pd.Series = waterbody_data.get(
                "gdw_construction_year", pd.Series(0, index=waterbody_data.index)
            ).fillna(0)
            is_enabled: pd.Series = waterbody_data["waterbody_type"] != OFF
            is_built: pd.Series = pd.Series(True, index=waterbody_data.index)
            dated_reservoirs: pd.Series = waterbody_data["waterbody_type"].eq(
                RESERVOIR
            ) & construction_years.gt(0)
            if dated_reservoirs.any():
                is_built.loc[dated_reservoirs] = (
                    construction_years.loc[dated_reservoirs]
                    <= self.model.current_time.year
                )
            active_mask: ArrayBool = (is_enabled & is_built).to_numpy()
            active_waterbody_ids = waterbody_data.index.to_numpy(dtype=np.int32)[
                active_mask
            ]
        is_waterbody: TwoDArrayBool = np.isin(waterbody_ids_grid, active_waterbody_ids)

        rivers: gpd.GeoDataFrame = read_geom(self.model.files["geom"]["routing/rivers"])
        rivers["width_is_observed"] = rivers["width"].notnull()
        rivers["levee_depth"] = np.nan

        river_ids: TwoDArrayInt32 = self.grid.load2d(
            self.model.files["grid"]["routing/river_ids"], compress=False
        )
        # Reports also need the original river IDs.
        river_ids_no_waterbodies_removed: ArrayInt32 = self.grid.compress(river_ids)
        river_ids[is_waterbody] = -1

        waterbody_outlet_ids_grid: TwoDArrayInt32 = self.grid.load2d(
            self.model.files["grid"]["waterbodies/waterbody_outflow_points"],
            compress=False,
        )
        is_active_outflow: TwoDArrayBool = np.isin(
            waterbody_outlet_ids_grid, active_waterbody_ids
        )
        active_waterbody_outlets: TwoDArrayInt32 = np.where(
            is_active_outflow, waterbody_outlet_ids_grid, -1
        ).astype(np.int32)
        active_waterbody_ids_grid: TwoDArrayInt32 = np.where(
            is_waterbody, waterbody_ids_grid, -1
        ).astype(np.int32)

        # Prune river cells downstream of non-outflow waterbody cells that receive no river inflow
        n_river_cells_before: int = int(np.sum(river_ids != -1))
        river_ids = prune_starved_river_cells(
            waterbody_id=active_waterbody_ids_grid,
            waterbody_outflows=active_waterbody_outlets,
            river_ids=river_ids,
            flow_raster=self.river_network,
        )
        self.model.logger.debug(
            f"Pruned {n_river_cells_before - int(np.sum(river_ids != -1))} starved river cells."
        )
        river_ids_compressed: ArrayInt32 = self.grid.compress(river_ids)

        # select only hydrography_xy that are still active river cells
        # and store the mask to filter other columns as well
        valid_river_cell_mask: TwoDArrayBool = river_ids != -1
        active_cell_mask: pd.Series = rivers["hydrography_xy"].apply(
            lambda xys: [valid_river_cell_mask[xy[1], xy[0]] for xy in xys]
        )
        rivers["hydrography_xy_no_waterbodies_removed"] = rivers["hydrography_xy"]

        rivers["hydrography_xy"] = [
            [(int(xy[0]), int(xy[1])) for xy, m in zip(xys, mask) if m]
            for xys, mask in zip(rivers["hydrography_xy"], active_cell_mask)
        ]

        rivers["hydrography_upstream_area_m2_no_waterbodies_removed"] = rivers[
            "hydrography_upstream_area_m2"
        ]
        rivers["hydrography_upstream_area_m2"] = [
            np.array([ua for ua, m in zip(uas, mask) if m])
            for uas, mask in zip(
                rivers["hydrography_upstream_area_m2"], active_cell_mask
            )
        ]

        # update represented_in_grid based on whether there are any hydrography_xy left after removing waterbodies and starved channels
        rivers["represented_in_grid"] = rivers["hydrography_xy"].apply(
            lambda xys: len(xys) > 0
        )
        return rivers, river_ids_compressed, river_ids_no_waterbodies_removed

    def update_river_cells(self) -> None:
        """Update river cells when reservoirs become active.

        Keep saved discharge statistics and water storage.
        """
        active_waterbody_ids: ArrayInt32 = (
            self.hydrology.waterbodies.var.waterbodies.index.to_numpy(dtype=np.int32)[
                self.hydrology.waterbodies.is_active
            ]
        )
        rivers: gpd.GeoDataFrame
        rivers, self.var.river_ids, self.var.river_ids_no_waterbodies_removed = (
            self.load_rivers(active_waterbody_ids)
        )
        # Only replace cell locations. Keep the other river properties.
        column: str
        for column in (
            "hydrography_xy",
            "hydrography_xy_no_waterbodies_removed",
            "hydrography_upstream_area_m2",
            "hydrography_upstream_area_m2_no_waterbodies_removed",
            "represented_in_grid",
        ):
            self.var.rivers[column] = rivers[column]
        self.var.active_rivers = self.get_active_rivers()

    def _assign_flood_protection_standards(self, rivers: gpd.GeoDataFrame) -> None:
        """Assign flood protection standards (years) and flags to the rivers in place.

        The standards (``flood_protection_standard``) and whether a reach is protected
        (``has_flood_protection``) follow from the reach data of the build and the flood
        protection configuration (see ``geb.workflows.flood_protection``), with the
        standards capped at 100 years. Assigned at every model start (set_router), so a
        run uses the current configuration.

        Every river reach represented in the routing grid must have a protection standard
        in whole years in the table, because protected reaches are designed for the
        simulated discharge of that return period, which is fitted in whole years.
        Reaches not represented in the grid (e.g. downstream of the model domain) are not
        simulated and receive NaN if absent from the table.

        Args:
            rivers: River network GeoDataFrame indexed by COMID, with a final
                "represented_in_grid" column.

        Raises:
            ValueError: If any represented river reach is missing from the table or has
                a protection standard that is not a whole number of years.
        """
        table_key: str = "flood_protection_standards/flood_protection_standards"
        protection_standards: pd.Series
        protected_reaches: pd.Series
        protection_standards, protected_reaches = read_flood_protection(
            table_path=self.model.files["table"][table_key],
            flood_protection_config=self.config["flood_protection"],
        )

        # Cap protection standard to 100 years to match maximum estimated levee return period
        protection_standards = protection_standards.clip(upper=100.0)

        represented: pd.Index = rivers.index[rivers["represented_in_grid"]]
        represented_standards: pd.Series = protection_standards.reindex(represented)
        missing_comids: pd.Index = represented[represented_standards.isna().values]
        if len(missing_comids) > 0:
            raise ValueError(
                f"{len(missing_comids)} river reaches represented in the grid have no "
                f"protection standard in table '{table_key}' "
                f"(e.g. COMIDs {list(missing_comids[:10])}). "
                "Rebuild the flood protection standards table."
            )
        non_integer_comids: pd.Index = represented[
            (represented_standards != np.round(represented_standards)).values
        ]
        if len(non_integer_comids) > 0:
            raise ValueError(
                f"{len(non_integer_comids)} river reaches have a protection standard that "
                f"is not a whole number of years in table '{table_key}' "
                f"(e.g. COMIDs {list(non_integer_comids[:10])}). "
                "Rebuild the flood protection standards table."
            )
        rivers["flood_protection_standard"] = (
            rivers.index.to_series().map(protection_standards).values.astype(np.float32)
        )
        # Kept apart from the standard: a protected reach with a FLOPROS standard of 2
        # years has the same standard as a natural reach (see get_protected_rivers).
        rivers["has_flood_protection"] = (
            rivers.index.to_series()
            .map(protected_reaches)
            .fillna(False)
            .to_numpy(dtype=bool)
        )

    @cached_property
    def river_surface_m(self) -> ArrayFloat32:
        """Water surface of the rivers in the elevation model (read once, static).

        The stream level of the whole model (routing, groundwater, lakes), made in the
        build (setup_river_surface_profiles). It keeps the steps of the rivers
        (barrages, weirs); the floodplain profiles are measured from it.

        Returns:
            Water surface elevation per grid cell (m).
        """
        return self.grid.load2d(
            self.model.files["grid"]["routing/river_surface_elevation_m"]
        ).astype(np.float32)

    @cached_property
    def _build_river_slope_m_per_m(self) -> ArrayFloat32:
        """Slope of the rivers from the build (read once, static).

        The river surface is flat in the pool above a barrage or weir and drops at it,
        so its fall per cell is not the slope on which a channel can be sized for
        uniform flow. The build therefore takes the slope of the rivers from the
        surface with its steps spread out (routing/river_slope_m_per_m, see
        setup_river_surface_profiles).

        Returns:
            River slope per grid cell (m/m); NaN outside the river cells of the build.
        """
        return self.grid.load2d(
            self.model.files["grid"]["routing/river_slope_m_per_m"]
        ).astype(np.float32)

    def _with_river_slope(
        self, slope_m_per_m: ArrayFloat32, is_river_cell: ArrayBool
    ) -> ArrayFloat32:
        """Give the river cells the river slope of the build.

        Args:
            slope_m_per_m: Slope per grid cell (m/m), kept outside the river cells.
            is_river_cell: Cells with a river channel (not in a lake or reservoir).

        Returns:
            Slope per grid cell (m/m).

        Raises:
            ValueError: If a river cell has no positive river slope in the build.
        """
        river_slope_m_per_m: ArrayFloat32 = self._build_river_slope_m_per_m
        # not (slope > 0) also finds missing values
        is_invalid: ArrayBool = is_river_cell & ~(river_slope_m_per_m > 0)
        if is_invalid.any():
            raise ValueError(
                f"{int(is_invalid.sum())} river cells have no positive river slope in "
                "routing/river_slope_m_per_m. Rerun the build method "
                "setup_river_surface_profiles."
            )
        return np.where(is_river_cell, river_slope_m_per_m, slope_m_per_m).astype(
            np.float32
        )

    def _load_floodplain_profiles(
        self,
    ) -> tuple[TwoDArrayFloat32, TwoDArrayFloat32, ArrayFloat32]:
        """Floodplain profiles of the build, measured from the elevation model's water surface.

        The build gives every river cell a profile. Cells without a river have none
        (NaN), which the routing does not use there: they get no floodplain width or
        storage, and a side slope of 2.

        Returns:
            The floodplain widths per cell and level (cells, levels; m), the storage
            per metre of river at the same levels (the integral of the widths plus the
            dead storage of depressions behind sills; m2 per m), and the valley side
            slope above the highest level per cell (m/m).
        """
        has_river: ArrayBool = self.var.river_ids != -1
        raw_profile_widths: TwoDArrayFloat32 = self.grid.load3d(
            self.model.files["grid"]["routing/floodplain_profile_widths_m"],
            compress=True,
        ).astype(np.float32)
        raw_storage_areas: TwoDArrayFloat32 = self.grid.load3d(
            self.model.files["grid"]["routing/floodplain_storage_areas_m2_per_m"],
            compress=True,
        ).astype(np.float32)
        raw_side_slope: ArrayFloat32 = self.grid.load2d(
            self.model.files["grid"]["routing/floodplain_side_slope_m_per_m"]
        ).astype(np.float32)
        assert bool(
            np.isfinite(raw_profile_widths[:, has_river]).all()
            and np.isfinite(raw_storage_areas[:, has_river]).all()
            and np.isfinite(raw_side_slope[has_river]).all()
        ), "River cells without a floodplain profile: rerun setup_floodplains."
        return (
            np.nan_to_num(raw_profile_widths, nan=0.0).T,
            np.nan_to_num(raw_storage_areas, nan=0.0).T,
            np.nan_to_num(raw_side_slope, nan=2.0),
        )

    def _get_resolved_channels(
        self, profile_widths_m: TwoDArrayFloat32, is_river_cell: ArrayBool
    ) -> ArrayBool:
        """River cells whose channel is resolved by the elevation model.

        Rivers at least MINIMUM_RESOLVED_CHANNEL_WIDTH_M wide at about the mean flow
        (get_mean_flow_water_width_m), the flow at which the elevation model saw them,
        whose floodplain profile has a bank top (get_bank_height_m; a river in a
        narrow valley has none). Narrower streams, whose profile shows the pixel width
        and not their banks, are not resolved.

        The set is chosen from the placeholder widths of calculate_bankfull_width (the
        observed width, or the width from the upstream area), not from the simulated
        discharge, so the spinup and every run started from it get the same set.

        Args:
            profile_widths_m: Floodplain widths per cell (cells, levels) above the
                water surface of the elevation model (m).
            is_river_cell: Cells with a river channel (not in a lake or reservoir).

        Returns:
            Whether the channel of each cell is resolved.
        """
        placeholder_width_m: ArrayFloat32 = self.channels.calculate_bankfull_width(
            use_simulated_bankfull_q=False
        )
        is_wide: ArrayBool = is_river_cell & (
            self.channels.get_mean_flow_water_width_m(
                bankfull_top_width_m=placeholder_width_m,
                use_simulated_bankfull_q=False,
            )
            >= np.float32(MINIMUM_RESOLVED_CHANNEL_WIDTH_M)
        )
        return is_wide & np.isfinite(
            get_bank_height_m(
                profile_widths_m=profile_widths_m,
                channel_width_m=placeholder_width_m,
                is_channel=is_wide,
            )
        )

    def set_router(self, initialize_storage: bool = True) -> None:
        """Initialize the local inertial routing algorithm with derived river geometry.

        Derives cross-sectional channel geometry (bankfull width, bankfull depth as the
        Manning normal depth of the design discharge, shape exponent, levees and
        floodplain profile) and instantiates the LocalInertial solver with waterbody and retention basin boundary conditions. Then seeds
        or synchronizes the solver's internal stage and storage states.

        Args:
            initialize_storage: Initialize storage at the start of spinup. Use False
                when a reservoir activates or a checkpoint is restored.

        Notes:
            Called during model setup after checkpoint loading (self.store.load)
            and waterbody initialization, but before simulation stepping begins. This ensures
            that waterbody footprints are flattened and state variables (either synthesized during
            spinup or restored from checkpoint storage) are available before deriving
            setting up the local inertial routing solver.

        Returns:
            None.

        Raises:
            ValueError: If the routing geometry or waterbody parameters are invalid.
        """  # noqa: DOC202, DOC502
        self.channels.reset_cell_cache()
        is_waterbody_outflow: ArrayBool = self.grid.var.waterbody_outflow_points != -1
        retention_basin_release_threshold_factor: float = self.config[
            "retention_basins"
        ]["release_threshold_factor"]

        # All cells with a valid river ID (river_ids != -1) use local inertial routing, even if steep;
        # non-river overland cells (river_ids == -1) use kinematic wave routing:
        self.use_kinematic = self.var.river_ids == -1
        use_kinematic: ArrayBool = self.use_kinematic
        self._river_cell_indices = np.flatnonzero(~use_kinematic).astype(np.int32)

        # Floodplain profiles of the build, measured from the river surface
        (
            raw_profile_widths_m,
            floodplain_storage_areas_m2_per_m,
            self.floodplain_side_slope_m_per_m,
        ) = self._load_floodplain_profiles()

        # Bankfull channel width (m): from the simulated bankfull discharge once it has
        # been estimated; in the first spinup year from the placeholders of
        # calculate_bankfull_width
        use_simulated_bankfull_q: bool = self.channels.has_simulated_bankfull_q
        bankfull_top_width_m: ArrayFloat32 = self.channels.calculate_bankfull_width(
            use_simulated_bankfull_q=use_simulated_bankfull_q
        )
        self.var.river_width = bankfull_top_width_m

        # The channel and its bank top lie at the river surface (the stream level of
        # the whole model); the channel is sized on the slope of the river, which
        # leaves out the steps of that surface. Set here as well as in the spinup, so
        # a run that starts from an older spinup uses the slope of the current build.
        is_river_cell: ArrayBool = (self.var.river_ids != -1) & (
            self.grid.var.waterbody_ids == -1
        )
        self.grid.var.river_slope_m_per_m = self._with_river_slope(
            slope_m_per_m=self.grid.var.river_slope_m_per_m,
            is_river_cell=is_river_cell,
        )

        # Rivers resolved by the elevation model get their channel below the bank top
        # of the profile, the other channels below the river surface. Below the river
        # surface, a resolved channel carries the median flow and another channel the
        # bankfull discharge (calculate_bankfull_depth).
        (
            self._is_resolved_channel,
            self._bank_height_m,
            self.floodplain_profile_widths_m,
            self.floodplain_dead_storage_areas_m2,
        ) = place_channels_below_bank_top(
            profile_widths_m=raw_profile_widths_m,
            storage_areas_m2_per_m=floodplain_storage_areas_m2_per_m,
            side_slope_m_per_m=self.floodplain_side_slope_m_per_m,
            channel_width_m=bankfull_top_width_m,
            is_resolved_channel=self._get_resolved_channels(
                profile_widths_m=raw_profile_widths_m, is_river_cell=is_river_cell
            ),
        )

        # Continuous power-law channel shape exponent r (dimensionless):
        # Local inertial routing assumes a parabolic cross-section (r = 0.5), where
        # W(y) = W_bf * sqrt(y / h_bf), yielding bankfull area A_bf = (2/3) * W_bf * h_bf
        # and centerline depth h_bf = 1.5 * h_mean (Dingman, 2009).
        shape_exponent_value: np.float32 = np.float32(
            self.config["river_depth"]["shape_exponent"]
        )
        self.shape_exponent = np.full(
            self.var.river_ids.shape, shape_exponent_value, dtype=np.float32
        )
        shape_exponent: ArrayFloat32 = self.shape_exponent

        bankfull_depth_m: ArrayFloat32 = self.channels.calculate_bankfull_depth(
            bankfull_top_width_m=bankfull_top_width_m,
            use_simulated_bankfull_q=use_simulated_bankfull_q,
        )
        self._assign_flood_protection_standards(self.var.rivers)
        levee_depth_m: ArrayFloat32 = self.channels.calculate_levee_depth(
            bankfull_top_width_m=bankfull_top_width_m,
            bankfull_depth_m=bankfull_depth_m,
            use_simulated_bankfull_q=use_simulated_bankfull_q,
        )
        self.var.levee_depth_m = levee_depth_m

        # Small streams (the cells that are not routed rivers) get the width and the
        # roughness of their own channel for the kinematic wave routing
        self.channels.set_small_stream_geometry(
            bankfull_top_width_m=bankfull_top_width_m,
            use_simulated_bankfull_q=use_simulated_bankfull_q,
        )

        # Update derived bankfull width, depth, and floodplain geometry to self.var.rivers
        self.channels._update_rivers_geometry(
            width_grid=bankfull_top_width_m,
            depth_grid=bankfull_depth_m,
            manning_grid=self.grid.var.river_mannings,
            floodplain_profile_widths_grid_m=self.floodplain_profile_widths_m,
            floodplain_side_slope_grid_m_per_m=self.floodplain_side_slope_m_per_m,
            levee_depth_grid=levee_depth_m,
            shape_exponent_grid=self.shape_exponent,
        )

        bankfull_river_elev: ArrayFloat32 = self.river_surface_m + self._bank_height_m
        if self.hydrology.waterbodies.n > 0:
            self._wb_cell_mask: ArrayBool = self.grid.var.waterbody_ids != -1
            self._wb_cell_indices: ArrayInt32 = np.where(self._wb_cell_mask)[0].astype(
                np.int32
            )
            self._active_wb_cells: ArrayInt32 = self.grid.var.waterbody_ids[
                self._wb_cell_indices
            ]
            self._wb_cell_counts: ArrayInt32 = np.bincount(
                self._active_wb_cells, minlength=self.hydrology.waterbodies.n
            ).astype(np.int32)
            bankfull_river_elev = (
                self.hydrology.waterbodies.flatten_waterbody_elevations(
                    bankfull_river_elev
                )
            )
            waterbody_outflow_linear: ArrayInt32 = (
                self.hydrology.waterbodies.var.waterbody_outflow_linear_mapping
            )
            waterbody_outflow_bed_elev: ArrayFloat32 = bankfull_river_elev[
                waterbody_outflow_linear
            ].astype(np.float32)

            lake_a_factor: np.float32 = np.float32(
                self.model.config["hydrology"]["routing"]["lake_outflow_multiplier"]
            )
            average_discharge: ArrayFloat32 = np.maximum(
                self.hydrology.waterbodies.var.average_discharge_m3_per_s,
                np.float32(0.1),
            )
            # The outflow cell is a waterbody cell without a channel of its own, so
            # the weir takes the width of the river channel downstream of it.
            outflow_river_width: ArrayFloat32 = get_lake_outlet_width(
                outflow_cell=waterbody_outflow_linear,
                downstream_cell=self._compressed_ds,
                is_river_cell=(self.var.river_ids != -1)
                & (self.grid.var.waterbody_ids == -1),
                river_top_width_m=bankfull_top_width_m,
                average_discharge_m3_s=average_discharge,
                width_alpha=self.config["river_width"]["default_alpha"],
                width_beta=self.config["river_width"]["beta"],
            )
            waterbody_lake_factor: ArrayFloat32 = get_lake_factor(
                river_width=outflow_river_width,
                lake_a_factor=lake_a_factor,
            )
            waterbody_outflow_height: ArrayFloat32 = estimate_outflow_height(
                lake_capacity=self.hydrology.waterbodies.var.capacity,
                lake_factor=waterbody_lake_factor,
                lake_area=self.hydrology.waterbodies.var.lake_area,
                avg_outflow=average_discharge,
            )
            self.hydrology.waterbodies.var.outflow_height = waterbody_outflow_height
            # Lakes start at their sill level at the start of the spinup only; runs keep
            # the lake storage of the checkpoint.
            if self.model.in_spinup and initialize_storage:
                self.hydrology.waterbodies.lake_storage = waterbody_outflow_height[
                    self.hydrology.waterbodies.is_lake
                ].astype(np.float64) * self.hydrology.waterbodies.var.lake_area[
                    self.hydrology.waterbodies.is_lake
                ].astype(np.float64)
        else:
            self._wb_cell_mask = np.zeros_like(self.var.river_ids, dtype=bool)
            self._wb_cell_indices = np.zeros(0, dtype=np.int32)
            self._active_wb_cells = np.zeros(0, dtype=np.int32)
            self._wb_cell_counts = np.zeros(0, dtype=np.int32)
            waterbody_outflow_bed_elev = np.zeros(0, dtype=np.float32)
            waterbody_lake_factor = np.zeros(0, dtype=np.float32)
            waterbody_outflow_height = np.zeros(0, dtype=np.float32)

        self._not_wb_cell_mask: ArrayBool = ~self._wb_cell_mask
        self._wb_potential_river_evaporation_buffer_m3 = np.zeros(
            self.hydrology.waterbodies.n, dtype=np.float32
        )
        self._wb_act_evap_buf = np.zeros(self.hydrology.waterbodies.n, dtype=np.float32)
        self._wb_outflow_rate_buf = np.zeros(
            self.hydrology.waterbodies.n, dtype=np.float32
        )
        if self.hydrology.waterbodies.n > 0:
            self._reservoir_indices = np.where(self.hydrology.waterbodies.is_reservoir)[
                0
            ].astype(np.int32)
        else:
            self._reservoir_indices = np.zeros(0, dtype=np.int32)

        # The solver needs consecutive IDs; future reservoirs retain stable model IDs.
        self._routing_waterbody_indices: ArrayInt32 = np.unique(self._active_wb_cells)
        routing_waterbody_ids: ArrayInt32 = self.grid.var.waterbody_ids.copy()
        routing_waterbody_ids[self._wb_cell_mask] = np.searchsorted(
            self._routing_waterbody_indices, self._active_wb_cells
        ).astype(np.int32)

        self.router = LocalInertial(
            dt=3600,
            river_network=self.river_network,
            river_length=self.grid.var.river_length,
            river_width=bankfull_top_width_m,
            waterbody_ids=routing_waterbody_ids,
            river_ids=self.var.river_ids,
            is_waterbody_outflow=is_waterbody_outflow,
            retention_max_storage_m3=self.retention_max_storage_m3,
            retention_node_id=self.retention_basin_ids,
            controlled_retention=self.controlled_retention,
            retention_basin_release_threshold_factor=retention_basin_release_threshold_factor,
            bankfull_river_elevation_m=bankfull_river_elev,
            manning_n=self.grid.var.river_mannings,
            floodplain_manning_n=self.get_floodplain_manning_n(),
            use_kinematic=use_kinematic,
            rivers_gdf=self.var.rivers,
            shape_exponent=shape_exponent,
            bankfull_depth_m=bankfull_depth_m,
            levee_depth_m=levee_depth_m,
            floodplain_side_slope_m_per_m=self.floodplain_side_slope_m_per_m,
            waterbody_lake_area=self.hydrology.waterbodies.var.lake_area[
                self._routing_waterbody_indices
            ],
            waterbody_lake_factor=waterbody_lake_factor[
                self._routing_waterbody_indices
            ],
            waterbody_outflow_height=waterbody_outflow_height[
                self._routing_waterbody_indices
            ],
            waterbody_outflow_bed_elev=waterbody_outflow_bed_elev[
                self._routing_waterbody_indices
            ],
            river_storage_alpha=self.var.river_storage_alpha,
            river_storage_beta=self.var.river_storage_beta,
            stream_width_m=self._stream_width_m,
            stream_bankfull_depth_m=self._stream_bankfull_depth_m,
            stream_floodplain_width_m=self._stream_floodplain_width_m,
            stream_floodplain_conveyance=self._stream_floodplain_conveyance,
            in_spinup=self.model.in_spinup,
            floodplain_profile_widths_m=self.floodplain_profile_widths_m,
            floodplain_dead_storage_areas_m2=self.floodplain_dead_storage_areas_m2,
            max_threads=self.config["max_threads"],
        )

        # Highest water depth above the bank top (bed plus bankfull depth, not the
        # levee crest) of each river channel during the current day (m; negative while
        # the water stays in the channel, NaN outside the river channels). Only for
        # reporting, as hydrology.routing variable daily_max_depth_above_bank_m: reset
        # at the start of every day and updated every routing hour, so the simulation
        # does not use it and it is not saved with the model state.
        self._is_inertial_river_channel: ArrayBool = (
            ~self.use_kinematic & ~self._wb_cell_mask
        )
        self.daily_max_depth_above_bank_m = np.full(
            self.var.river_ids.shape, np.nan, dtype=np.float32
        )

        if self.model.in_spinup and initialize_storage:
            # Power-law bankfull storage V_bf = length * (W_bf * h_bf / (r + 1)) (m³)
            bankfull_volume: ArrayFloat64 = self.grid.var.river_length.astype(
                np.float64
            ) * (
                (
                    bankfull_top_width_m.astype(np.float64)
                    * bankfull_depth_m.astype(np.float64)
                )
                / (shape_exponent.astype(np.float64) + 1.0)
            )
            # Power-law storage for 1 cm (0.01 m) water depth: V = V_bf * (0.01 / h_bf) ** (r + 1)
            depth_ratio: ArrayFloat64 = np.minimum(
                np.float64(0.01) / bankfull_depth_m.astype(np.float64),
                np.float64(1.0),
            )
            initial_storage: ArrayFloat64 = bankfull_volume * (
                depth_ratio ** (shape_exponent.astype(np.float64) + 1.0)
            )
            initial_storage[self.grid.var.waterbody_ids != -1] = 0.0

            self.var.river_storage_m3 = initial_storage
            self.var.discharge_in_rivers_m3_s_substep = (
                self.router.calculate_discharge_from_river_storage(
                    river_storage=self.var.river_storage_m3,
                    river_storage_alpha=self.var.river_storage_alpha,
                    river_storage_beta=self.var.river_storage_beta,
                    river_length=self.grid.var.river_length,
                    waterbody_id=self.grid.var.waterbody_ids,
                )
            )
            # Initial water stage: 1 cm (0.01 m) above bed elevation in rivers, 0 in waterbodies
            self.var.water_stage_m = np.where(
                self.grid.var.waterbody_ids == -1,
                self.router.bed_elevation + np.float32(0.01),
                bankfull_river_elev,
            ).astype(np.float32)

        self.router.initialize_stage(
            water_stage_m=self.var.water_stage_m,
            river_storage_m3=self.var.river_storage_m3,
            waterbody_storage_m3=self.hydrology.waterbodies.var.storage[
                self._routing_waterbody_indices
            ],
            in_spinup=self.model.in_spinup and initialize_storage,
        )

        riverbed_conductivity_multiplier: np.float32 = np.float32(
            self.config["riverbed_hydraulic_conductivity_multiplier"]
        )
        groundwater_conductivity_m_per_s: np.ndarray = (
            self.hydrology.groundwater.hydraulic_conductivity_m_per_day[0]
            / np.float32(86400.0)
        )
        self._riverbed_hydraulic_conductivity_m_per_s[:] = (
            groundwater_conductivity_m_per_s * riverbed_conductivity_multiplier
        ).astype(np.float32)

        # Retention basins use the return periods of the spinup from the first day of a run.
        self._set_retention_activation_thresholds()

    def spinup(self) -> None:
        """Initialize routing variables during model spinup.

        Steps:
        1. Load the rivers, upstream area, river length and observed river width.
        2. Compute the slope from the drop of the river surface (river cells: the
           river slope of the build) and a first estimate of Manning's n (before the
           channels are sized).
        3. Compute the kinematic wave storage parameters.
        4. Initialize the discharge, flood-slope and retention basin variables.
        """
        (
            self.var.rivers,
            self.var.river_ids,
            self.var.river_ids_no_waterbodies_removed,
        ) = self.load_rivers()
        self.var.active_rivers = self.get_active_rivers()
        self._river_cell_indices = np.flatnonzero(self.var.river_ids != -1).astype(
            np.int32
        )

        self.grid.var.upstream_area = self.grid.load2d(
            self.model.files["grid"]["routing/upstream_area_m2"]
        )
        self.grid.var.upstream_area_n_cells = self.grid.load2d(
            self.model.files["grid"]["routing/upstream_area_n_cells"]
        )
        self.var.rivers["bankfull_daily_m3_per_s"] = np.nan
        self.var.rivers["bankfull_return_period_years"] = (
            self.channels.get_bankfull_return_period_per_river()
        )

        # Channel length [meters]
        self.grid.var.river_length = self.grid.load2d(
            self.model.files["grid"]["routing/river_length_m"]
        )

        assert (self.grid.var.river_length > 0).all(), (
            "Channel length must be greater than 0 for all cells"
        )

        # Channel bottom width [meters]
        self.var.observed_average_river_width = self.grid.load2d(
            self.model.files["grid"]["routing/river_width_m"]
        )

        # for a river, the wetted perimeter can be approximated by the channel width
        river_wetted_perimeter = np.where(
            ~np.isnan(self.var.observed_average_river_width),
            self.var.observed_average_river_width,
            self.default_missing_channel_width,  # Default value for missing values
        )

        # Channel gradient (fraction, dy/dx) from the drop of the river surface
        bankfull_river_elev: ArrayFloat32 = self.river_surface_m

        mapper: ArrayInt32 = np.full(self.river_network.size + 1, -1, dtype=np.int32)
        indices_init: ArrayInt64 = np.arange(self.river_network.size, dtype=np.int32)[
            self.river_network.mask
        ]
        mapper[indices_init] = np.arange(indices_init.size, dtype=np.int32)
        unmasked_ds: ArrayInt32 = self.river_network.idxs_ds[indices_init]
        ds_node: ArrayInt32 = mapper[unmasked_ds]

        has_ds: ArrayBool = ds_node != -1
        bed_drop: ArrayFloat32 = np.zeros_like(bankfull_river_elev, dtype=np.float32)
        bed_drop[has_ds] = (
            bankfull_river_elev[has_ds] - bankfull_river_elev[ds_node[has_ds]]
        )

        assert np.all(bed_drop[has_ds] >= np.float32(0.0)), (
            "Channel bed elevations must strictly decrease or be flat downstream along the river network."
        )

        slope: ArrayFloat32 = np.where(
            has_ds,
            bed_drop / self.grid.var.river_length,
            MINIMUM_KINEMATIC_SLOPE_M_PER_M,
        )
        # River cells (river_ids leaves out the lakes and reservoirs) take the slope
        # of the river from the build instead: the river surface has steps.
        self.grid.var.river_slope_m_per_m = self._with_river_slope(
            slope_m_per_m=np.maximum(slope, MINIMUM_KINEMATIC_SLOPE_M_PER_M).astype(
                np.float32
            ),
            is_river_cell=self.var.river_ids != -1,
        )
        assert np.all(self.grid.var.river_slope_m_per_m > np.float32(0.0)), (
            "All river slopes must be strictly positive."
        )

        # First estimate, before the channels are sized: a mean depth of 0.5 m and the
        # observed (or default) width. River cells get the depth and width of their own
        # channel in calculate_bankfull_depth.
        raw_mannings: ArrayFloat32 = channel_mannings_n(
            slope_m_per_m=self.grid.var.river_slope_m_per_m,
            mean_depth_m=np.float32(0.5),
            width_m=river_wetted_perimeter.astype(np.float32),
        )
        self.grid.var.river_mannings = (
            raw_mannings
            * np.float32(
                self.model.config["hydrology"]["routing"]["mannings_n_multiplier"]
            )
        ).astype(np.float32)
        assert (self.grid.var.river_mannings > 0).all()

        # river_storage_alpha for kinematic wave storage calculation
        # source: https://gmd.copernicus.org/articles/13/3267/2020/ eq. 21
        # It's based on Manning's n, wetted perimeter, and slope.
        # wetted perimeter is approximated by width for rivers.
        # We use a constant beta of 0.6 for Broad Sheet Flow / Manning's equation.
        river_storage_beta_constant = np.float32(0.6)
        self.var.river_storage_beta = self.grid.full_compressed(
            river_storage_beta_constant, dtype=np.float32
        )
        self.var.river_storage_alpha = (
            self.grid.var.river_mannings
            * river_wetted_perimeter ** (2 / 3)
            / np.sqrt(self.grid.var.river_slope_m_per_m)
        ) ** self.var.river_storage_beta

        # For dynamic river width, we need the average discharge. Therefore,
        # we track the sum of all discharge steps and the number of discharge steps,
        # which can be used to calculate the average discharge at each time step.
        self.var.discharge_step_count = 0
        self.var.sum_of_all_discharge_steps = self.grid.full_compressed(
            0, dtype=np.float64
        )
        # Water-surface slope at the annual floods, for sizing the channels (see
        # track_flood_slope and bankfull_water_surface_slope_m_per_m)
        self.var.annual_peak_discharge_m3_s = self.grid.full_compressed(
            0, dtype=np.float32
        )
        self.var.water_surface_slope_at_annual_peak_m_per_m = self.grid.full_compressed(
            np.nan, dtype=np.float32
        )
        self.var.sum_of_log_flood_slope = self.grid.full_compressed(0, dtype=np.float64)
        self.var.flood_slope_years = self.grid.full_compressed(0, dtype=np.int32)
        self.var.closed_flood_slope_years = 0
        (
            self.var.river_width_alpha,
            self.var.river_width_beta,
        ) = self.channels.get_river_width_alpha_and_beta(
            default_alpha=self.config["river_width"]["default_alpha"],
            beta=self.config["river_width"]["beta"],
        )

        # Initialize discharge with zero
        self.var.discharge_in_rivers_m3_s_substep = self.grid.full_compressed(
            1e-30, dtype=np.float32
        )
        n_cells: int = self.var.discharge_in_rivers_m3_s_substep.size
        self.var.discharge_m3_s_per_substep = np.full(
            (24, n_cells),
            0,
            dtype=np.float32,
        )
        self.var.retention_basin_storage_m3_per_substep = np.full(
            (24, n_cells),
            0,
            dtype=np.float32,
        )

        # initialize retention basin storage with zero
        self.var.retention_basin_storage_m3 = np.zeros(
            len(self.retention_basin_data), dtype=np.float32
        )

        # initialize daily total retention basin water fluxes for tracking and output
        self.var.retention_inflow_m3_daily = np.zeros(
            len(self.retention_basin_data), dtype=np.float32
        )
        self.var.retention_outflow_m3_daily = np.zeros(
            len(self.retention_basin_data), dtype=np.float32
        )

        self.var.river_transmission_loss_m3 = self.grid.full_compressed(
            0, dtype=np.float32
        )

    def step(
        self,
        quickflow_m: TwoDArrayFloat32,
        channel_abstraction_m3: ArrayFloat32,
        return_flow: ArrayFloat32,
        potential_open_water_evaporation_m: TwoDArrayFloat32,
    ) -> tuple[
        np.float64,
        np.float64,
        np.float64,
    ]:
        """Perform a daily routing step with multiple substeps.

        Args:
            quickflow_m: Overland runoff and interflow reaching the river network, per
                grid cell and hour (m), after runoff concentration. Groundwater
                drainage (baseflow) is not included; it is computed in this step.
                Shape is (24, n_cells).
            channel_abstraction_m3: Channel abstraction in m3 for each grid cell over the whole day.
            return_flow: Return flow in meters for each grid cell over the whole day.
            potential_open_water_evaporation_m: Potential evaporation of open water per grid cell and hour (m).

        Returns:
            Total prescribed inflow, routing loss (outflow at pits and open-water
            evaporation), and unmet abstraction, all in m³ per day.

        Raises:
            ValueError: If inflow is added to waterbody cells.
        """
        timer: TimingModule = TimingModule("Routing")
        if __debug__:
            pre_waterbody_storage: np.ndarray = (
                self.hydrology.waterbodies.var.storage.copy()
            )
            pre_river_storage_m3: ArrayFloat64 = self.var.river_storage_m3.copy()
            pre_retention_storage_m3: ArrayFloat32 = (
                self.var.retention_basin_storage_m3.copy()
            )

        channel_abstraction_m3_per_hour: ArrayFloat32 = (
            channel_abstraction_m3 / 24
        ).astype(np.float32)
        if __debug__:
            assert (channel_abstraction_m3_per_hour[self._wb_cell_mask] == 0.0).all(), (
                "Channel abstraction must be zero for water bodies, "
                "but found non-zero value."
            )

        return_flow_m3_per_hour: ArrayFloat32 = (
            return_flow * self.grid.var.cell_area / 24
        ).astype(np.float32)

        # add return flow to the water bodies
        if len(self._active_wb_cells) > 0:
            return_flow_m3_to_waterbodies_per_hour: np.ndarray = np.bincount(
                self._active_wb_cells,
                weights=return_flow_m3_per_hour[self._wb_cell_indices],
                minlength=self.hydrology.waterbodies.n,
            )
            return_flow_m3_per_hour[self._wb_cell_mask] = 0.0
        else:
            return_flow_m3_to_waterbodies_per_hour = np.zeros(0, dtype=np.float32)

        net_base_sideflow_per_hour: ArrayFloat32 = (
            return_flow_m3_per_hour - channel_abstraction_m3_per_hour
        )

        self.var.discharge_m3_s_per_substep.fill(np.nan)
        self.var.retention_basin_storage_m3_per_substep.fill(np.nan)

        # the sums of all routing steps, for the balance check and the reports
        evaporation_in_rivers_m3: ArrayFloat32 = self._evaporation_in_rivers_m3
        evaporation_in_rivers_m3.fill(0.0)
        waterbody_evaporation_m3: ArrayFloat32 = np.zeros(
            self.hydrology.waterbodies.n, dtype=np.float32
        )
        outflow_at_pits_m3: np.float32 = np.float32(0)
        # becomes an array per waterbody with the first routing step
        command_area_release_m3: np.float32 | np.ndarray = np.float32(0)
        total_inflow_m3: np.float64 = np.float64(0)

        retention_evaporation_m3: ArrayFloat32 = np.zeros_like(
            self.var.retention_basin_storage_m3, dtype=np.float32
        )

        # retention flows are accumulated over the day
        retention_inflow_m3: ArrayFloat32 = np.zeros_like(
            self.var.retention_basin_storage_m3, dtype=np.float32
        )
        retention_outflow_m3: ArrayFloat32 = np.zeros_like(
            self.var.retention_basin_storage_m3, dtype=np.float32
        )
        over_abstraction_m3: ArrayFloat32 = self._over_abstraction_daily
        over_abstraction_m3.fill(0.0)
        self.var.river_transmission_loss_m3.fill(0.0)
        self.groundwater_drainage_m3.fill(0.0)

        # Head of the top layer at the start of the day (MODFLOW), updated every hour
        # with groundwater drainage and riverbed seepage. Where it lies above the aquifer
        # top the aquifer is full and holds only the little water of its confined storage
        # above the top (see exchange_groundwater_with_rivers).
        self._groundwater_head_top_layer_m[:] = self.grid.var.heads[0]
        groundwater = self.hydrology.groundwater
        # Conductance of the aquifer around the river for river water that seeps into it,
        # from the water table at the start of the day
        self._river_seepage_conductance_m2_per_hour[:] = (
            groundwater.get_river_seepage_conductance(
                head_m=self._groundwater_head_top_layer_m,
                river_length_m=self.grid.var.river_length,
                river_width_m=self.var.river_width,
            )
            / 24.0
        )
        # Groundwater that the drains can take today: what MODFLOW holds at the start of
        # the day, reduced every hour by the drainage.
        self._remaining_groundwater_storage_m3[:] = (
            groundwater.modflow.available_groundwater_m3
        )

        # Update alpha and beta of the wetted-width relation (wetted channel area of the
        # kinematic reaches, geometry of rivers outside the grid) once per day during
        # spinup or if river geometry is not fixed
        if self.model.in_spinup or not self.fix_river_geometry_after_spinup:
            (
                self.var.river_width_alpha,
                self.var.river_width_beta,
            ) = self.channels.get_river_width_alpha_and_beta(
                default_alpha=self.config["river_width"]["default_alpha"],
                beta=self.config["river_width"]["beta"],
            )
            # The channel geometry itself changes only when the return periods are
            # refitted (update_return_periods, every 1 January).

        timer.finish_split("Setup & geometry")

        record_timing: bool = self.model.timing
        t_lateral_retention: float = 0.0
        t_channel_losses: float = 0.0
        t_hydraulic_solver: float = 0.0
        t_waterbodies_mapping: float = 0.0

        self.daily_max_depth_above_bank_m[self._is_inertial_river_channel] = -np.inf

        for hour in range(24):
            lateral_retention_start_s: float = time() if record_timing else 0.0
            # increment inflow index for next hour
            self.inflow_idx += 1

            np.multiply(
                quickflow_m[hour, :],
                self.grid.var.cell_area,
                out=self._side_flow_buffer_m3,
            )

            # Exchange between the aquifer and the river network at the current water
            # level: groundwater drainage (baseflow, and the water that seeps out at the
            # land surface) and riverbed seepage, solved together over the hour.
            calculate_wetted_channel_area(
                use_kinematic=self.use_kinematic,
                water_stage_m=self.var.water_stage_m,
                bed_elevation_m=self.router.bed_elevation,
                bankfull_width_m=self.router.river_width,
                bankfull_depth_m=self.router.bankfull_depth,
                shape_exponent=self.shape_exponent,
                floodplain_profile_widths_m=self.floodplain_profile_widths_m,
                floodplain_side_slope_m_per_m=self.floodplain_side_slope_m_per_m,
                river_width_alpha=self.var.river_width_alpha,
                river_width_beta=self.var.river_width_beta,
                discharge_m3_s=self.var.discharge_in_rivers_m3_s_substep,
                river_length_m=self.grid.var.river_length,
                cell_area_m2=self.grid.var.cell_area,
                is_waterbody=self._wb_cell_mask,
                wetted_channel_area_m2=self._wetted_channel_area_buffer_m2,
                levee_depth_m=self.var.levee_depth_m,
            )
            calculate_river_seepage_conductance(
                wetted_channel_area_m2=self._wetted_channel_area_buffer_m2,
                riverbed_hydraulic_conductivity_m_s=self._riverbed_hydraulic_conductivity_m_per_s,
                bed_elevation_m=self.router.bed_elevation,
                water_stage_m=self.var.water_stage_m,
                aquifer_conductance_m2_per_hour=self._river_seepage_conductance_m2_per_hour,
                timestep_s=np.float32(3600),
                seepage_conductance_m2=self._seepage_conductance_buffer_m2_per_hour,
                maximum_seepage_m3=self._maximum_seepage_buffer_m3_per_hour,
            )
            exchange_groundwater_with_rivers(
                head_m=self._groundwater_head_top_layer_m,
                drain_elevation_m=groundwater.get_drain_elevation(
                    water_stage_m=self.var.water_stage_m
                ),
                drain_conductance_m2_per_hour=groundwater.drain_conductance_m2_per_hour,
                river_stage_m=self.var.water_stage_m,
                seepage_conductance_m2_per_hour=self._seepage_conductance_buffer_m2_per_hour,
                maximum_seepage_m3_per_hour=self._maximum_seepage_buffer_m3_per_hour,
                aquifer_top_m=groundwater.aquifer_top_m,
                storage_coefficient_m2=groundwater.drain_storage_coefficient_m2,
                confined_storage_coefficient_m2=groundwater.drain_confined_storage_coefficient_m2,
                drainage_m3=self._groundwater_drainage_buffer_m3,
                potential_seepage_m3=self._potential_transmission_loss_buffer_m3,
                remaining_storage_m3=self._remaining_groundwater_storage_m3,
            )
            self._side_flow_buffer_m3 += self._groundwater_drainage_buffer_m3.astype(
                np.float32
            )
            self.groundwater_drainage_m3 += self._groundwater_drainage_buffer_m3
            self.groundwater_drainage_m3_per_hour[hour] = (
                self._groundwater_drainage_buffer_m3
            )

            # then split the runoff into runoff directly to water bodies,
            # calculate waterbody evaporation, and route remaining runoff to channel network
            if len(self._active_wb_cells) > 0:
                _accumulate_waterbody_runoff_and_evaporation(
                    active_wb_cells=self._active_wb_cells,
                    wb_cell_indices=self._wb_cell_indices,
                    side_flow=self._side_flow_buffer_m3,
                    potential_evaporation_m=potential_open_water_evaporation_m[hour],
                    wb_cell_counts=self._wb_cell_counts,
                    lake_area=self.hydrology.waterbodies.var.lake_area,
                    wb_storage=self.hydrology.waterbodies.var.storage,
                    return_flow_m3_to_wb=return_flow_m3_to_waterbodies_per_hour,
                    wb_potential_river_evaporation_buffer_m3=self._wb_potential_river_evaporation_buffer_m3,
                    wb_act_evap_buf=self._wb_act_evap_buf,
                )

            # Calculate potential evaporation for retention basins
            if not self.retention_basin_data.empty:
                _compute_retention_basin_evaporation(
                    retention_cell_indices=self._retention_cell_indices,
                    retention_cell_basin_ids=self._retention_cell_basin_ids,
                    retention_basin_cell_counts=self._retention_basin_cell_counts,
                    retention_basin_area=self._retention_basin_area,
                    potential_evaporation_m=potential_open_water_evaporation_m[hour],
                    retention_storage=self.var.retention_basin_storage_m3,
                    pot_evap_buf=self._pot_evap_ret_buf,
                    act_evap_buf=self._retention_act_evap_buf,
                )
                retention_evaporation_m3 += self._retention_act_evap_buf

            outflow_per_waterbody_m3, command_area_release_m3_routing_step = (
                self.hydrology.waterbodies.substep(
                    current_substep=hour,
                    n_routing_substeps=24,
                    routing_step_length_seconds=3600,
                )
            )

            self.hydrology.waterbodies.var.storage -= (
                command_area_release_m3_routing_step
            )

            if __debug__:
                valid_prescribed_outflow = ~np.isnan(outflow_per_waterbody_m3)
                if valid_prescribed_outflow.any():
                    assert (
                        outflow_per_waterbody_m3[valid_prescribed_outflow]
                        <= self.hydrology.waterbodies.var.storage[
                            valid_prescribed_outflow
                        ].astype(np.float32)
                    ).all(), (
                        "Prescribed reservoir outflow cannot be greater than storage"
                    )

            self._side_flow_buffer_m3 += net_base_sideflow_per_hour
            if __debug__:
                assert (self._side_flow_buffer_m3[self._wb_cell_mask] == 0).all()

            for cell_index, inflow in self._inflow_list:
                inflow_m3 = inflow[self.inflow_idx] * np.float32(3600)
                self._side_flow_buffer_m3[cell_index] += inflow_m3
                total_inflow_m3 += inflow_m3

            if __debug__:
                assert not np.isnan(
                    self.var.discharge_in_rivers_m3_s_substep[self._not_wb_cell_mask]
                ).all()

            if record_timing:
                t_lateral_retention += time() - lateral_retention_start_s
            channel_losses_start_s: float = time() if record_timing else 0.0

            calculate_potential_river_evaporation(
                potential_evaporation_m=potential_open_water_evaporation_m[hour],
                wetted_channel_area_m2=self._wetted_channel_area_buffer_m2,
                potential_evaporation_m3=self._potential_river_evaporation_buffer_m3,
            )

            if record_timing:
                t_channel_losses += time() - channel_losses_start_s
            hydraulic_solver_start_s: float = time() if record_timing else 0.0

            # Route only active waterbodies, then scatter results to stable model IDs.
            routed_outflow_m3: ArrayFloat32 = outflow_per_waterbody_m3[
                self._routing_waterbody_indices
            ]
            routed_waterbody_storage_m3: ArrayFloat64
            routed_waterbody_inflow_m3: ArrayFloat32
            routed_waterbody_outflow_m3: ArrayFloat32
            (
                discharge_mean_m3_s_hour,
                self.var.river_storage_m3,
                actual_evaporation_in_rivers_m3_per_hour,
                actual_transmission_loss_m3_per_hour,
                over_abstraction_m3_routing_step,
                routed_waterbody_storage_m3,
                routed_waterbody_inflow_m3,
                outflow_at_pits_m3_routing_step,
                self.var.retention_basin_storage_m3,
                retention_inflow_m3_hour,
                retention_outflow_m3_hour,
                routed_waterbody_outflow_m3,
                self.var.discharge_in_rivers_m3_s_substep,
            ) = self.router.step(
                Q_prev_m3_s=self.var.discharge_in_rivers_m3_s_substep,
                river_storage_m3=self.var.river_storage_m3,
                sideflow_m3=self._side_flow_buffer_m3,
                evaporation_m3=self._potential_river_evaporation_buffer_m3,
                transmission_loss_m3=self._potential_transmission_loss_buffer_m3,
                waterbody_storage_m3=self.hydrology.waterbodies.var.storage[
                    self._routing_waterbody_indices
                ],
                outflow_per_waterbody_m3=routed_outflow_m3,
                retention_storage_m3=self.var.retention_basin_storage_m3,
                retention_activation_threshold_m3_s=self.retention_activation_threshold_m3_s,
            )
            self.hydrology.waterbodies.var.storage[self._routing_waterbody_indices] = (
                routed_waterbody_storage_m3
            )
            waterbody_inflow_m3: ArrayFloat32 = np.zeros(
                self.hydrology.waterbodies.n, dtype=np.float32
            )
            waterbody_inflow_m3[self._routing_waterbody_indices] = (
                routed_waterbody_inflow_m3
            )
            self.var.water_stage_m = self.router.get_water_stage(
                out=self.var.water_stage_m
            )
            update_max_depth_above_bank(
                water_stage_m=self.var.water_stage_m,
                bed_elevation_m=self.router.bed_elevation,
                bankfull_depth_m=self.router.bankfull_depth,
                is_river_channel=self._is_inertial_river_channel,
                max_depth_above_bank_m=self.daily_max_depth_above_bank_m,
            )

            self.var.river_transmission_loss_m3 += actual_transmission_loss_m3_per_hour
            # riverbed seepage raises the head for the next hour and can be drained again
            add_river_seepage_to_aquifer(
                head_m=self._groundwater_head_top_layer_m,
                seepage_m3=actual_transmission_loss_m3_per_hour,
                aquifer_top_m=groundwater.aquifer_top_m,
                storage_coefficient_m2=groundwater.drain_storage_coefficient_m2,
                confined_storage_coefficient_m2=groundwater.drain_confined_storage_coefficient_m2,
                remaining_storage_m3=self._remaining_groundwater_storage_m3,
            )

            if record_timing:
                t_hydraulic_solver += time() - hydraulic_solver_start_s
            waterbodies_mapping_start_s: float = time() if record_timing else 0.0

            if __debug__:
                if not (actual_evaporation_in_rivers_m3_per_hour >= 0.0).all():
                    raise ValueError(
                        f"Negative evaporation detected, min evaporation: {actual_evaporation_in_rivers_m3_per_hour.min()}, min discharge: {self.var.discharge_in_rivers_m3_s_substep.min()}. "
                    )
                assert (actual_evaporation_in_rivers_m3_per_hour >= 0.0).all()

            # Future reservoirs need river-flow history before their first release.
            future_reservoirs: ArrayBool = ~self.hydrology.waterbodies.is_active
            waterbody_inflow_m3[future_reservoirs] = discharge_mean_m3_s_hour[
                self.hydrology.waterbodies.var.waterbody_outflow_linear_mapping[
                    future_reservoirs
                ]
            ] * np.float32(3600)
            # the reservoir operators need to track the inflow to the reservoirs
            if len(self._reservoir_indices) > 0:
                self.model.agents.reservoir_operators.track_inflow(
                    waterbody_inflow_m3[self._reservoir_indices]
                )

            if __debug__:
                # ensure that discharge is nan for water bodies
                assert np.isnan(
                    self.var.discharge_in_rivers_m3_s_substep[self._wb_cell_mask]
                ).all()

                # ensure that discharge is not nan for river cells
                assert not np.isnan(
                    self.var.discharge_in_rivers_m3_s_substep[self._not_wb_cell_mask]
                ).any()

            discharge_row: ArrayFloat32 = self.var.discharge_m3_s_per_substep[hour, :]
            # Report the hourly mean discharge; the end-of-hour discharge in
            # discharge_in_rivers_m3_s_substep is the momentum state of the router.
            discharge_row[:] = discharge_mean_m3_s_hour

            # check if discharge is not higher than the highest discharge ever recorded
            if np.nanmax(discharge_row) > 400_000:
                raise ValueError(
                    f"Discharge is higher than the highest discharge ever recorded. Max discharge: {np.nanmax(discharge_row)}"
                )

            # set waterbody outflow points to the volume actually released by the
            # waterbody in this hour and fill waterbody reaches
            if self._routing_waterbody_indices.size > 0:
                self._wb_outflow_rate_buf[self._routing_waterbody_indices] = (
                    routed_waterbody_outflow_m3 / np.float32(3600)
                )
                self.hydrology.waterbodies.map_to_grid_outflow(
                    self._wb_outflow_rate_buf, out=discharge_row
                )
                fill_discharge_in_waterbodies(
                    discharge_m3_s=discharge_row,
                    upstream_matrix_from_up_to_downstream=self.router.upstream_matrix_from_up_to_downstream,
                    idxs_up_to_downstream=self.router.idxs_up_to_downstream,
                )

            if __debug__:
                # after filling the gaps, we should not have any nans in the river cells
                assert not np.isnan(discharge_row[self._river_cell_indices]).any()

            ret_row: ArrayFloat32 = self.var.retention_basin_storage_m3_per_substep[
                hour, :
            ]
            ret_row.fill(0.0)
            if not self.retention_basin_data.empty:
                ret_row[self._retention_cell_indices] = (
                    self.var.retention_basin_storage_m3[self._retention_cell_basin_ids]
                )

            if self.model.in_spinup:
                self.var.sum_of_all_discharge_steps += discharge_row
                self.var.discharge_step_count += 1
                self.channels.track_flood_slope(discharge_m3_s=discharge_row)

            if __debug__:
                assert (self.var.river_storage_m3 >= 0.0).all()
            # Discharge at outlets and lakes and reservoirs
            outflow_at_pits_m3 += outflow_at_pits_m3_routing_step
            waterbody_evaporation_m3 += self._wb_act_evap_buf
            evaporation_in_rivers_m3 += actual_evaporation_in_rivers_m3_per_hour
            command_area_release_m3 += command_area_release_m3_routing_step

            over_abstraction_m3 += over_abstraction_m3_routing_step
            retention_inflow_m3 += retention_inflow_m3_hour
            retention_outflow_m3 += retention_outflow_m3_hour

            if record_timing:
                t_waterbodies_mapping += time() - waterbodies_mapping_start_s

        if record_timing:
            timer.add_split_duration("Lateral flows & retention", t_lateral_retention)
            timer.add_split_duration("Channel geometry & losses", t_channel_losses)
            timer.add_split_duration("Hydraulic solver", t_hydraulic_solver)
            timer.add_split_duration(
                "Waterbodies & discharge mapping", t_waterbodies_mapping
            )
        else:
            timer.finish_split("Hourly routing")

        np.mean(
            self.var.discharge_m3_s_per_substep,
            axis=0,
            out=self.var.discharge_m3_s,
        )

        # Update return periods on January 1st of each year, with the exception when the first
        # day of the year is the start of the spinup period. In that case, we don't have any
        # data to fit with yet.
        if self.model.current_day_of_year == 1 and (
            not self.model.in_spinup
            or self.model.current_timestep > 0
            or self._has_recorded_discharge()
        ):
            self.update_return_periods()
        elif (
            self.model.in_spinup
            and self.model.current_timestep == self.model.n_timesteps - 1
        ):
            # The channels of the run are sized from the whole spinup, its last year included.
            self.update_return_periods()

        timer.finish_split("Daily aggregation & return periods")

        if __debug__:
            balance_check(
                how="sum",
                influxes=[
                    quickflow_m.sum(axis=0) * self.grid.var.cell_area,
                    return_flow * self.grid.var.cell_area,
                    over_abstraction_m3,
                    total_inflow_m3,
                    self.groundwater_drainage_m3,
                ],
                outfluxes=[
                    channel_abstraction_m3,
                    outflow_at_pits_m3,
                    evaporation_in_rivers_m3,
                    waterbody_evaporation_m3,
                    retention_evaporation_m3,
                    command_area_release_m3,
                    self.var.river_transmission_loss_m3,
                ],
                prestorages=[
                    pre_waterbody_storage,
                    pre_river_storage_m3,
                    pre_retention_storage_m3,
                ],
                poststorages=[
                    self.hydrology.waterbodies.var.storage,
                    self.var.river_storage_m3,
                    self.var.retention_basin_storage_m3,
                ],
                name="routing_1",
                tolerance=self.var.river_storage_m3.size * 0.01,
            )

        # the totals are reported (water balance), so they are also computed when the
        # checks are off
        total_evaporation_in_rivers_m3: np.float64 = evaporation_in_rivers_m3.astype(
            np.float64
        ).sum()
        total_waterbody_evaporation_m3: np.float64 = waterbody_evaporation_m3.astype(
            np.float64
        ).sum()
        total_outflow_at_pits_m3: np.float64 = outflow_at_pits_m3.astype(
            np.float64
        ).sum()
        total_retention_evaporation_m3: np.float64 = retention_evaporation_m3.astype(
            np.float64
        ).sum()

        assert total_evaporation_in_rivers_m3 >= 0
        assert total_waterbody_evaporation_m3 >= 0
        assert total_outflow_at_pits_m3 >= 0
        assert total_retention_evaporation_m3 >= 0

        routing_loss: np.float64 = (
            total_evaporation_in_rivers_m3
            + total_waterbody_evaporation_m3
            + total_outflow_at_pits_m3
            + total_retention_evaporation_m3
        )

        assert routing_loss >= 0, "Routing loss cannot be negative"

        # store daily retention basin flows
        self.var.retention_inflow_m3_daily = retention_inflow_m3
        self.var.retention_outflow_m3_daily = retention_outflow_m3

        timer.finish_split("Balance check")

        self.report(locals())
        timer.finish_split("Reporting")

        if record_timing:
            self.model.logger.debug(timer)

        total_over_abstraction_m3: np.float64 = over_abstraction_m3.astype(
            np.float64
        ).sum()
        if total_over_abstraction_m3 > self.var.river_storage_m3.size * 0.01:
            self.model.logger.warning(
                f"Total over-abstraction in routing step is {total_over_abstraction_m3:.2f} m³"
            )

        return total_inflow_m3, routing_loss, total_over_abstraction_m3

    @property
    def name(self) -> str:
        """Name of the module."""
        return "hydrology.routing"

    @property
    def outflow_rivers(self) -> gpd.GeoDataFrame:
        """Get the outflow rivers.

        Returns:
            A GeoDataFrame containing the outflow rivers.
        """
        rivers: gpd.GeoDataFrame = self.var.rivers
        rivers = rivers[~rivers["is_downstream_outflow"]]
        rivers = rivers[~rivers["is_further_downstream_outflow"]]
        outflow_rivers: gpd.GeoDataFrame = rivers[
            ~rivers["downstream_ID"].isin(rivers.index)
        ]
        return outflow_rivers

    def get_active_rivers(
        self, include_rivers_not_represented_in_grid: bool = False
    ) -> gpd.GeoDataFrame:
        """Get the rivers that are simulated (i.e., not downstream of the model region).

        Args:
            include_rivers_not_represented_in_grid: Whether to include rivers that are
                not represented in the grid (e.g., for reporting river geometry).

        Returns:
            A GeoDataFrame containing the active rivers.
        """
        return select_active_rivers(
            self.var.rivers,
            include_rivers_not_represented_in_grid=include_rivers_not_represented_in_grid,
        )

    def get_active_and_downstream_outflow_rivers(self) -> gpd.GeoDataFrame:
        """Get the rivers that are simulated (i.e., not downstream of the model region) and the downstream outflow rivers.

        Returns:
            A GeoDataFrame containing the active rivers and the downstream outflow rivers.
        """
        rivers: gpd.GeoDataFrame = self.var.rivers
        active_and_downstream_outflow_rivers = rivers[
            ~rivers["is_further_downstream_outflow"]
        ]
        return active_and_downstream_outflow_rivers.copy()

    def _set_retention_activation_thresholds(self) -> None:
        """Set the discharge above which each active retention basin starts to fill.

        The threshold is the simulated discharge of the activation return period of the
        river the basin lies on. It is set at every model start (from the return periods
        stored in the rivers, so a run uses its spinup) and after every refit; while no
        return period has been fitted yet (first spinup year) basins stay inactive.

        Raises:
            ValueError: If a retention basin has no grid cells.
        """
        if self.retention_basin_data.empty:
            return
        activation_threshold_return_period_years = self.config["retention_basins"][
            "activation_threshold_return_period_years"
        ]
        return_period_col = f"return_period_{activation_threshold_return_period_years}_years_daily_m3_per_s"
        if return_period_col not in self.var.rivers.columns:
            return
        for basin_id in range(len(self.retention_basin_data)):
            basin_cells = np.where(self.retention_basin_ids == basin_id)[0]
            if len(basin_cells) == 0:
                raise ValueError(
                    f"Retention basin {basin_id} has no associated grid cells."
                )
            river_id = self.var.river_ids[basin_cells[0]]
            if river_id == -1:
                warnings.warn(
                    f"Retention basin {basin_id} is not associated with any river."
                )
                self.retention_activation_threshold_m3_s[basin_id] = np.inf
            else:
                if not self.retention_basin_is_active[basin_id]:
                    self.retention_activation_threshold_m3_s[basin_id] = np.inf
                else:
                    self.retention_activation_threshold_m3_s[basin_id] = max(
                        float(self.var.rivers.loc[river_id, return_period_col]),
                        self.default_minimum_discharge_m3_per_s,
                    )

    def get_floodplain_manning_n(self) -> ArrayFloat32:
        """Manning roughness coefficient of the floodplain of each grid cell.

        The composite roughness of Arcement and Schneider (1989) per land use
        (geb.workflows.roughness.get_floodplain_mannings_n): the roughness of the land
        cover that the flood model uses as well, plus the surface irregularity and the
        obstructions that a one-dimensional model does not resolve. The cell value is
        the area-weighted arithmetic mean of n, a compromise between the two limits of
        patches of cover in a valley: strips side by side carry flow in parallel
        (their conveyances add up: the harmonic mean, the mean of 1 / n, dominated by
        the smoothest cover), and patches one after the other along the flow act in
        series (their friction losses add up: the square root of the mean of n^2,
        weighted towards the roughest cover). The arithmetic mean lies between the two.

        Returns:
            Manning roughness coefficient of the floodplain per grid cell (s/m^(1/3)).
        """
        manning_n: ArrayFloat32 = get_floodplain_mannings_n(
            land_use_type=self.HRU.var.land_use_type,
            is_cultivated=self.HRU.var.land_owners != -1,
        )
        return self.hydrology.to_grid(HRU_data=manning_n).astype(np.float32)

    def _has_recorded_discharge(self) -> bool:
        """Check for river discharge samples, including restored report history.

        Returns:
            Whether the reporter has any river discharge samples.
        """
        return self.variables_to_report is not None and any(
            name.startswith("river_outflow_hourly_m3_per_s_")
            and report.get("_var_index", 0) > 0
            for name, report in self.variables_to_report.items()
        )

    def update_return_periods(self) -> None:
        """Update flood return periods and hydraulic geometry for the routing module.

        Estimates the bankfull discharge (at the bankfull return period of each river),
        the median and mean daily discharge, the design discharges of the levees (at
        the protection standards of the protected rivers) and the retention basin
        activation threshold discharge for each active river segment using extreme
        value analysis on daily simulated river outflow. If the model is in spinup or
        if fix_river_geometry_after_spinup is False, dynamically updates bankfull
        channel width, bankfull depth, and the local inertial router geometry.
        """
        if self.model.in_spinup:
            self.channels.close_flood_slope_year()
        activation_threshold_return_period_years: float = self.config[
            "retention_basins"
        ]["activation_threshold_return_period_years"]

        active_rivers: gpd.GeoDataFrame = self.get_active_rivers()
        discharge_by_river: pd.DataFrame
        if self.model.in_spinup:
            discharge_by_river = get_discharge_per_river(
                rivers=active_rivers,
                source="memory",
                variables_to_report=self.variables_to_report,
            )
        else:
            folder: Path = (
                self.model.report_folder.parent.parent
                / self.model.config["spinup_name"]
                / "report"
                / "hydrology.routing"
            )
            discharge_by_river = get_discharge_per_river(
                rivers=active_rivers,
                source="file",
                folder=folder,
            )

            if self._has_recorded_discharge():
                discharge_by_river_run: pd.DataFrame = get_discharge_per_river(
                    rivers=active_rivers,
                    source="memory",
                    variables_to_report=self.variables_to_report,
                )
                discharge_by_river = pd.concat(
                    [discharge_by_river, discharge_by_river_run], axis=0
                )
        discharge_by_river_daily: pd.DataFrame = discharge_by_river.resample(
            "D", label="left"
        ).mean()

        assert isinstance(discharge_by_river_daily.index, pd.DatetimeIndex)
        # The first year ran with channels sized from their width only, a placeholder
        # that is far too small; its flood peaks are cut. Leave it out once a later
        # year is available.
        second_year_start: pd.Timestamp = discharge_by_river_daily.index[
            0
        ] + pd.DateOffset(years=1)
        if discharge_by_river_daily.index[-1] >= second_year_start + pd.DateOffset(
            months=11
        ):
            discharge_by_river_daily = discharge_by_river_daily.loc[second_year_start:]
        assert isinstance(discharge_by_river_daily.index, pd.DatetimeIndex)
        discharge_by_river_daily.index.freq = pd.infer_freq(
            discharge_by_river_daily.index
        )
        return_periods_to_fit: list[int | float] = [
            activation_threshold_return_period_years
        ]
        if self.model.in_spinup or not self.fix_river_geometry_after_spinup:
            # Design discharges for levees at the (whole-year) protection standards
            # of the protected rivers (get_protected_rivers)
            for protection_standard in self.var.rivers.loc[
                self.channels.get_protected_rivers(), "flood_protection_standard"
            ].unique():
                return_period: int = int(protection_standard)
                if return_period not in return_periods_to_fit:
                    return_periods_to_fit.append(return_period)
        for idx in tqdm(
            active_rivers.index,
            total=len(active_rivers),
            desc="Return period estimation",
        ):
            # Ideally we want to do "full estimation" of the extreme value distribution,
            # which includes selection of the ideal threshold. However, this requires
            # computationally expensive bootstrapping. For the bankful discharge, however,
            # this is not needed as its return period (1-3.2 years) is low, and a good estimate
            # can be obtained by fixing the quantile and the shape.
            # For 95th quantile, see for example: https://doi.org/10.1002/wrcr.20381
            # For mathematical stability, only 1 exceedance is required because the shape
            # is fixed. However, in practice when a normal spinup is used (>= 10 years)
            # there should be more exceedances and a reliable fit for the low RPs used here.
            model: ReturnPeriodModel = ReturnPeriodModel(
                series=discharge_by_river_daily[idx],
                return_periods=return_periods_to_fit,
                fixed_quantile=0.95,  # use a fixed quantile
                min_exceed=1,
                fixed_shape=0.0,
                fixed_scale=None,
            )

            # bankfull discharge: the flow at the return period of bankfull flow in the
            # climate of the river (get_bankfull_return_period_per_river). It sizes
            # the channels, so it is fitted only while they may
            # change. A river without exceedances (e.g. always dry) has no flood: zero,
            # as the other return levels of the fit.
            if self.model.in_spinup or not self.fix_river_geometry_after_spinup:
                self.var.rivers.loc[idx, "bankfull_daily_m3_per_s"] = max(
                    self.channels.get_bankfull_discharge_m3_s(
                        model=model,
                        return_period_years=float(
                            self.var.rivers.loc[idx, "bankfull_return_period_years"]
                        ),
                    ),
                    self.default_minimum_discharge_m3_per_s,
                )
            # median daily discharge: the flow at the median water level of the river
            self.var.rivers.loc[idx, "median_daily_m3_per_s"] = max(
                float(discharge_by_river_daily[idx].median()),
                self.default_minimum_discharge_m3_per_s,
            )
            # mean daily discharge: the flow at which the observed widths were measured
            self.var.rivers.loc[idx, "mean_daily_m3_per_s"] = max(
                float(discharge_by_river_daily[idx].mean()),
                self.default_minimum_discharge_m3_per_s,
            )
            for return_period, return_water_level in model.rl_table.set_index(
                "T_years"
            )["GPD_POT_RL"].items():
                self.var.rivers.loc[
                    idx, f"return_period_{return_period}_years_daily_m3_per_s"
                ] = max(
                    float(return_water_level),
                    self.default_minimum_discharge_m3_per_s,
                )

        # Update river geometry only during spinup or if fix_river_geometry_after_spinup is False
        if self.model.in_spinup or not self.fix_river_geometry_after_spinup:
            # For channels without observed width, estimate bankfull width from the newly
            # fitted bankfull discharge using downstream hydraulic geometry W = alpha * Q_bf^beta:
            self.var.river_width = self.channels.calculate_bankfull_width(
                use_simulated_bankfull_q=True
            )

            # Dynamically update the local inertial router's bankfull depth in place
            # using the newly fitted bankfull discharges:
            updated_bankfull_depth: ArrayFloat32 = (
                self.channels.calculate_bankfull_depth(
                    bankfull_top_width_m=self.var.river_width,
                    use_simulated_bankfull_q=True,
                )
            )
            updated_levee_depth: ArrayFloat32 = self.channels.calculate_levee_depth(
                bankfull_top_width_m=self.var.river_width,
                bankfull_depth_m=updated_bankfull_depth,
                use_simulated_bankfull_q=True,
            )
            self.var.levee_depth_m = updated_levee_depth
            self.router.update_channel_geometry(
                river_width=self.var.river_width,
                bankfull_depth_m=updated_bankfull_depth,
                levee_depth_m=updated_levee_depth,
                manning_n=self.grid.var.river_mannings,
            )
            self.channels._update_rivers_geometry(
                width_grid=self.var.river_width,
                depth_grid=updated_bankfull_depth,
                manning_grid=self.grid.var.river_mannings,
                floodplain_profile_widths_grid_m=self.floodplain_profile_widths_m,
                floodplain_side_slope_grid_m_per_m=self.floodplain_side_slope_m_per_m,
                levee_depth_grid=updated_levee_depth,
                shape_exponent_grid=self.shape_exponent,
            )

        self._set_retention_activation_thresholds()

        return None
