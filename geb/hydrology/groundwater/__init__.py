# --------------------------------------------------------------------------------
# This file contains code that has been adapted from an original source available
# in a public repository under the GNU General Public License. The original code
# has been modified to fit the specific needs of this project.
#
# Original source repository: https://github.com/iiasa/CWatM
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
# --------------------------------------------------------------------------------

"""
Groundwater submodule for hydrology in GEB.

Provides groundwater simulation and ModFlow integration utilities.
"""

from pathlib import Path
from typing import TYPE_CHECKING

import numpy as np
import numpy.typing as npt
from numba import njit, prange
from scipy.ndimage import distance_transform_edt

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64 as ArrayFloat64,
    ThreeDArrayFloat64,
    TwoDArrayBool,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
)
from geb.module import Module
from geb.numba_config import NUMBA_CACHE
from geb.workflows import TimingModule, balance_check
from geb.workflows.io import read_grid, read_zarr

from .model import ModFlowSimulation

# Wetted perimeter of the streams that drain the aquifer (m), for the radial flow
# resistance near the stream. The resistance depends on it only logarithmically.
STREAM_WETTED_PERIMETER_M: float = 3.0
# Thinnest saturated aquifer that carries river seepage away (m). Where the head lies
# at or below the bottom of the top layer, the water that seeps from the river still
# enters the layer and spreads in a thin saturated zone on its bottom; without a
# minimum thickness a dry layer would take no water at all.
MIN_SEEPAGE_SATURATED_THICKNESS_M: float = 0.1

# Shortest distance from the divide to the active drainage network (m): the saturated
# fraction comes from subgrid pixels of 1.5 arc-seconds (about 45 m), so the edge of the
# saturated zone is not resolved more finely than that; 30 m is a choice below one pixel.
MIN_ACTIVE_DRAINAGE_LENGTH_M: float = 30.0

if TYPE_CHECKING:
    from geb.model import GEBModel, Hydrology

DEPTH_OF_CONSTANT_CONDUCTIVITY_M: float = 1.5

# Depth below the stream level of a cell to which the aquifer reaches at least (m). A
# choice, not from a source: it equals the minimum aquifer thickness of the GLOBGM
# build code (50 m, the lower clip of setup_groundwater), but measured from the stream
# level instead of the land surface. The GLOBGM papers give no minimum thickness:
# sediment basins get a terrain-based thickness with a basin mean of 50-500 m, and
# mountain ranges a low bedrock permeability instead of a thickness floor (de Graaf et
# al., 2015, 2017; Verkaik et al., 2024).
MINIMUM_AQUIFER_DEPTH_BELOW_STREAM_M: float = 50.0
# Thinnest aquifer in hard rock, between the land surface of the cell and the
# weathering front (m). A choice without a source: it keeps the aquifer bottom below
# its top where the weathering front lies above the land surface of the cell.
MINIMUM_HARD_ROCK_AQUIFER_THICKNESS_M: float = 1.0
# Storage coefficient of a full aquifer (-): water taken up per metre of head rise
# above the aquifer top, by compression. Without it, water flowing into a full cell
# during the daily MODFLOW step has no volume and the hourly routing cannot release
# it at the surface (see exchange_groundwater_with_rivers). GLOBGM has no map of it;
# 0.001 is the value of its global model for confined aquifers (de Graaf et al.,
# 2017, section 2.3.3; Heath, 1983, gives 1e-5 to 1e-3).
CONFINED_STORAGE_COEFFICIENT: float = 0.001


def get_specific_storage_per_m(
    layer_boundary_elevation_m: TwoDArrayFloat32,
) -> TwoDArrayFloat32:
    """Specific storage of every layer (1/m).

    CONFINED_STORAGE_COEFFICIENT is the storage coefficient of the whole aquifer
    column (the specific storage times the thickness of all layers together), so the
    specific storage is that coefficient divided by the total thickness, the same in
    every layer of a cell. A two-layer model then stores as much per metre of head
    rise in a full column as a one-layer model.

    Args:
        layer_boundary_elevation_m: Elevation of the top and bottom of every layer,
            from the surface downwards, shape (number of layers + 1, cells) (m).

    Returns:
        Specific storage per layer and cell, shape (number of layers, cells) (1/m).

    Raises:
        ValueError: If a layer has no positive thickness.
    """
    thickness_m: TwoDArrayFloat32 = (
        layer_boundary_elevation_m[:-1] - layer_boundary_elevation_m[1:]
    )
    if not (thickness_m > 0.0).all():
        raise ValueError("every groundwater layer must have a positive thickness")
    total_thickness_m: ArrayFloat32 = (
        layer_boundary_elevation_m[0] - layer_boundary_elevation_m[-1]
    )
    return np.broadcast_to(
        np.float32(CONFINED_STORAGE_COEFFICIENT) / total_thickness_m, thickness_m.shape
    ).astype(np.float32)


def get_aquifer_bottom_elevation(
    layer_boundary_elevation_m: TwoDArrayFloat32,
    stream_level_m: ArrayFloat32,
    weathering_depth_below_stream_m: ArrayFloat32,
) -> ArrayFloat32:
    """Elevation of the bottom of the aquifer (the bottom of the lowest layer).

    The aquifer reaches at least MINIMUM_AQUIFER_DEPTH_BELOW_STREAM_M below the stream
    level of the cell (hang the aquifer from the drainage base, as GLOBGM/PCR-GLOBWB),
    so that the groundwater can drain to the stream.

    In hard rock (no sedimentary aquifer, no karst; cells with a finite weathering
    depth) the aquifer is the weathered and fractured top of the rock that GLOBGM's
    conductivity describes; below the weathering front the fresh rock hardly conducts.
    There the aquifer ends at the weathering front, the weathering depth below the
    stream level, and at least MINIMUM_HARD_ROCK_AQUIFER_THICKNESS_M below the aquifer
    top.

    Args:
        layer_boundary_elevation_m: Elevation of the top and bottom of every layer,
            from the surface downwards, shape (number of layers + 1, cells) (m).
        stream_level_m: Stream level of every cell (m).
        weathering_depth_below_stream_m: Depth of the weathering front below the stream
            level (m), NaN outside hard rock.

    Returns:
        Elevation of the aquifer bottom per cell (m).
    """
    bottom_m = np.minimum(
        layer_boundary_elevation_m[-1],
        stream_level_m - np.float32(MINIMUM_AQUIFER_DEPTH_BELOW_STREAM_M),
    )
    return np.where(
        np.isfinite(weathering_depth_below_stream_m),
        np.minimum(
            stream_level_m - weathering_depth_below_stream_m,
            layer_boundary_elevation_m[0]
            - np.float32(MINIMUM_HARD_ROCK_AQUIFER_THICKNESS_M),
        ),
        bottom_m,
    ).astype(np.float32)


def get_zone_position_along_hillslope(
    zone_fraction: TwoDArrayFloat32,
) -> TwoDArrayFloat32:
    """Position of each elevation zone along the hillslope, from the stream (0) to the divide (1).

    Zones are ordered from the stream to the divide; a zone lies at the middle of its
    share of the land of the cell.

    Args:
        zone_fraction: Fraction of the cell in each elevation zone, shape (zones,
            cells), 0 where a cell has no such zone (-).

    Returns:
        Position of each zone as a fraction of the hillslope length, shape (zones,
        cells) (-).
    """
    assert np.isfinite(zone_fraction).all() and (zone_fraction >= 0.0).all(), (
        "elevation zone fractions must be finite and non-negative"
    )
    total = zone_fraction.sum(axis=0)
    assert (total > 0.0).all(), "every cell must have land in an elevation zone"
    share = zone_fraction / total
    # the clip only removes rounding outside [0, 1]
    return np.clip(np.cumsum(share, axis=0) - 0.5 * share, 0.0, 1.0).astype(np.float32)


def get_water_table_depth_per_zone(
    head_above_stream_m: ArrayFloat32,
    zone_height_above_stream_m: ArrayFloat32,
    zone_position: ArrayFloat32,
) -> ArrayFloat32:
    """Depth of the water table below the land of an elevation zone (m).

    The water table between stream and divide is a Dupuit-Hooghoudt ellipse, highest
    under the divide; the cell head is its mean (pi/4 of the maximum), so at a
    position x along the hillslope (0 at the stream, 1 at the divide) the water table
    lies (4 / pi) sqrt(1 - (1 - x)^2) times the head above the stream. A head below the
    stream gives a flat water table at the head: the stream then loses water to the
    aquifer (riverbed seepage in routing), but does not hold the water table up under
    the land, so the soil of the valley bottom is not fed from an aquifer that lies far
    below it.

    Args:
        head_above_stream_m: Height of the cell head above the stream level of the cell (m).
        zone_height_above_stream_m: Height of the land of the zone above that stream level (m).
        zone_position: Position of the zone along the hillslope (0-1).

    Returns:
        Depth to the water table, at least 0 (m).
    """
    shape = np.float32(4.0 / np.pi) * np.sqrt(
        np.clip(np.float32(1.0) - (np.float32(1.0) - zone_position) ** 2, 0.0, 1.0)
    )
    water_table_above_stream_m = np.where(
        head_above_stream_m > np.float32(0.0),
        head_above_stream_m * shape,
        head_above_stream_m,
    )
    return np.maximum(
        zone_height_above_stream_m - water_table_above_stream_m, np.float32(0.0)
    ).astype(np.float32)


def get_conductivity_depth_decay_factor(
    layer_boundary_elevation_m: npt.NDArray[np.floating],
    slope_m_per_m: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Mean reduction of the hydraulic conductivity of each layer by its decay with depth.

    The hydraulic conductivity of the aquifer data is that of the rock near the surface.
    Below the soil it decreases exponentially with depth, faster in steep terrain where
    the weathered layer is thin (Fan et al., 2013, Science 339, 940-943):

        K(z) = K0 * exp(-(z - 1.5) / f),  f = 120 / (1 + 150 * slope) m,

    with z the depth below the surface (constant conductivity in the upper 1.5 m) and
    f = 5 m on slopes steeper than 0.16. The factor is the mean of K(z) / K0 over the
    layer, so that the conductivity times the factor times the layer thickness is the
    transmissivity of the layer.

    Args:
        layer_boundary_elevation_m: Elevation of the top and bottom of every layer,
            from the surface downwards, shape (number of layers + 1, ...) (m).
        slope_m_per_m: Terrain slope, shape (...) (m/m).

    Returns:
        Reduction factor per layer, shape (number of layers, ...) (-).
    """
    e_folding_depth_m = np.where(
        slope_m_per_m <= 0.16, 120.0 / (1.0 + 150.0 * slope_m_per_m), 5.0
    )

    def integral_to_depth(depth_m: npt.NDArray[np.floating]) -> npt.NDArray[np.float64]:
        return np.minimum(depth_m, DEPTH_OF_CONSTANT_CONDUCTIVITY_M) + (
            e_folding_depth_m
            * (
                1.0
                - np.exp(
                    -np.maximum(depth_m - DEPTH_OF_CONSTANT_CONDUCTIVITY_M, 0.0)
                    / e_folding_depth_m
                )
            )
        )

    depth_m = (layer_boundary_elevation_m[0] - layer_boundary_elevation_m).astype(
        np.float64
    )
    thickness_m = np.maximum(depth_m[1:] - depth_m[:-1], 1e-6)
    return (integral_to_depth(depth_m[1:]) - integral_to_depth(depth_m[:-1])) / (
        thickness_m
    )


def get_saturated_fraction(
    head_above_stream_m: ArrayFloat32, land_height_percentiles_m: TwoDArrayFloat32
) -> ArrayFloat32:
    """Fraction of a cell where the water table reaches the land surface.

    The land of a cell lies at the heights above its stream level given by its
    hypsometry (at 0, 10, ..., 100 % of the land, linear in between). Where the land lies
    below the head, the water table reaches the surface: the valley bottom is saturated
    and seepage faces and channels there drain the groundwater.

    Args:
        head_above_stream_m: Groundwater head above the stream level of each cell (m).
        land_height_percentiles_m: Height of the land above the stream level at evenly
            spaced fractions of the land of each cell, from 0 to 100 % (m); shape
            (number of fractions, number of cells).

    Returns:
        Saturated fraction of each cell (-).
    """
    heights = land_height_percentiles_m.astype(np.float64)
    head = head_above_stream_m.astype(np.float64)
    number_of_intervals: int = heights.shape[0] - 1
    saturated = np.zeros(head.shape, dtype=np.float64)
    for k in range(number_of_intervals):
        low = heights[k]
        span = heights[k + 1] - low
        with np.errstate(divide="ignore", invalid="ignore"):
            share = np.where(
                span > 0.0, (head - low) / span, (head >= low).astype(np.float64)
            )
        saturated += np.clip(share, 0.0, 1.0) / number_of_intervals
    return np.clip(saturated, 0.0, 1.0).astype(np.float32)


def get_active_drainage_length_m(
    hillslope_length_m: ArrayFloat32, saturated_fraction: ArrayFloat32
) -> ArrayFloat32:
    """Distance from the divide to the active drainage network (m).

    Groundwater drains to the streams and to the saturated valley bottom next to them,
    where the water table reaches the surface. As the valley bottom wets up, the active
    drainage network extends up the hillslope and the distance the groundwater flows to
    it shrinks; in dry spells it contracts again (expanding and contracting stream
    networks: Godsey and Kirchner, 2014; recession from the active network: Biswal and
    Marani, 2010).

    Args:
        hillslope_length_m: Distance from the divide to the stream (m).
        saturated_fraction: Fraction of the cell where the water table reaches the
            surface (-).

    Returns:
        Distance from the divide to the edge of the saturated zone (m), at least
        MIN_ACTIVE_DRAINAGE_LENGTH_M.
    """
    return np.maximum(
        hillslope_length_m * (np.float32(1.0) - saturated_fraction),
        np.float32(MIN_ACTIVE_DRAINAGE_LENGTH_M),
    ).astype(np.float32)


def get_zone_height_above_cell_stream_m(
    subgrid_elevation_m: np.ndarray,
    subgrid_zones: np.ndarray,
    stream_elevation_m: np.ndarray,
    n_zones: int,
) -> np.ndarray:
    """Mean height of each elevation zone of a cell above the stream level of the cell.

    The head of a cell is the height of the water table above the stream level of the
    cell (its lowest point or river), so the land of an elevation zone is measured from
    the same level, not from the nearest stream (which can be a small channel high on
    the slope). A zone
    whose land lies on average below the stream level of the cell (a floodplain below
    the river surface) gets a negative height, and so a water table at its surface
    (get_water_table_depth_per_zone).

    Args:
        subgrid_elevation_m: Subgrid elevation (rows, cols), NaN outside the domain (m).
        subgrid_zones: Elevation zone of every subgrid pixel (rows, cols), -1 outside.
        stream_elevation_m: Stream level of every grid cell (grid rows, grid cols) (m).
        n_zones: Number of elevation zones.

    Returns:
        Mean height of each zone above the stream level of its cell (zone, grid rows,
        grid cols), NaN where a cell has no such zone (m).
    """
    n_rows, n_cols = stream_elevation_m.shape
    factor: int = subgrid_elevation_m.shape[0] // n_rows
    elevation = subgrid_elevation_m[: n_rows * factor, : n_cols * factor].reshape(
        n_rows, factor, n_cols, factor
    )
    zones = subgrid_zones[: n_rows * factor, : n_cols * factor].reshape(
        n_rows, factor, n_cols, factor
    )
    height = np.full((n_zones, n_rows, n_cols), np.nan, dtype=np.float32)
    for zone in range(n_zones):
        in_zone = (zones == zone) & np.isfinite(elevation)
        count = in_zone.sum(axis=(1, 3))
        total = np.where(in_zone, elevation, 0.0).sum(axis=(1, 3))
        mean_elevation = np.where(count > 0, total / np.maximum(count, 1), np.nan)
        height[zone] = (mean_elevation - stream_elevation_m).astype(np.float32)
    return height


def get_aquifer_drain_conductance(
    hydraulic_conductivity_m_per_day: ArrayFloat32,
    thickness_below_stream_m: ArrayFloat32,
    height_above_stream_m: ArrayFloat32,
    hillslope_length_m: ArrayFloat32,
    cell_area_m2: ArrayFloat32,
    stream_wetted_perimeter_m: ArrayFloat32 | float = STREAM_WETTED_PERIMETER_M,
) -> ArrayFloat32:
    """Drain conductance of an aquifer that drains to parallel streams.

    Horizontal flow and radial flow into the stream, as resistances in series:

        c_horizontal = 4 L^2 / (pi^2 K (D + 2 h / pi))
        c_radial     = 2 L / (pi K) ln(min(D, 2 L) / u),  >= 0
        C            = A / (c_horizontal + c_radial)

    with L the hillslope length, K the conductivity, D the aquifer thickness below the
    stream, h the mean height of the water table above the stream (the cell head), u
    the wetted perimeter of the stream and A the cell area. The drainage time is
    Sy * (c_horizontal + c_radial).

    Sources: Kraijenhoff van de Leur (1958, De Ingenieur 70(19), B87-B94, eq. 3) for
    c_horizontal; Van der Molen and Wesseling (1991, Agric. Water Manage. 19, 1-16) for
    the flow above the stream (Hooghoudt's term in their eq. 1: half the midway head
    m0, with m0 = 4 h / pi for the elliptical water table) and for c_radial (eqs. 2, 8
    and 16; within 10 % of their exact solution).

    Args:
        hydraulic_conductivity_m_per_day: Hydraulic conductivity of the aquifer (m/day).
        thickness_below_stream_m: Thickness of the aquifer below the stream level (m).
        height_above_stream_m: Height of the water table above the stream level (m), >= 0.
        hillslope_length_m: Distance from the divide to the stream (m), > 0.
        cell_area_m2: Cell area (m2).
        stream_wetted_perimeter_m: Wetted perimeter of the streams (m).

    Returns:
        Drain conductance per cell (m2/day).
    """
    horizontal_days = (
        4.0
        * hillslope_length_m**2
        / (
            np.pi**2
            * hydraulic_conductivity_m_per_day
            * (thickness_below_stream_m + (2.0 / np.pi) * height_above_stream_m)
        )
    )
    # flow converges from at most the stream spacing deep; no radial resistance where
    # the aquifer is thinner than the wetted perimeter
    convergence_depth_m = np.minimum(thickness_below_stream_m, 2.0 * hillslope_length_m)
    radial_days = (
        2.0
        * hillslope_length_m
        / (np.pi * hydraulic_conductivity_m_per_day)
        * np.maximum(np.log(convergence_depth_m / stream_wetted_perimeter_m), 0.0)
    )
    return (cell_area_m2 / (horizontal_days + radial_days)).astype(np.float32)


@njit(cache=NUMBA_CACHE, inline="always")
def get_head_after_storage_change(
    head_m: float,
    volume_m3: float,
    aquifer_top_m: float,
    storage_coefficient_m2: float,
    confined_storage_coefficient_m2: float,
) -> float:
    """Head of a cell after water is added to or taken from its top layer.

    Below the aquifer top the water table rises and falls with the specific yield.
    Above it the layer is full and the head changes with the confined storage
    coefficient, which is far smaller: water is taken first from above the top, and
    added there only once the pores below the top are full.

    Args:
        head_m: Head before the change (m).
        volume_m3: Water added (positive) or taken (negative) (m3).
        aquifer_top_m: Top of the top layer (m).
        storage_coefficient_m2: Specific yield of the top layer times the cell area (m2).
        confined_storage_coefficient_m2: Storage coefficient of the full top layer
            times the cell area (m2).

    Returns:
        Head after the change (m).
    """
    if volume_m3 >= 0.0:
        if head_m >= aquifer_top_m:
            return head_m + volume_m3 / confined_storage_coefficient_m2
        room_m3: float = (aquifer_top_m - head_m) * storage_coefficient_m2
        if volume_m3 <= room_m3:
            return head_m + volume_m3 / storage_coefficient_m2
        return aquifer_top_m + (volume_m3 - room_m3) / confined_storage_coefficient_m2
    taken_m3: float = -volume_m3
    if head_m > aquifer_top_m:
        confined_water_m3: float = (
            head_m - aquifer_top_m
        ) * confined_storage_coefficient_m2
        if taken_m3 <= confined_water_m3:
            return head_m - taken_m3 / confined_storage_coefficient_m2
        return aquifer_top_m - (taken_m3 - confined_water_m3) / storage_coefficient_m2
    return head_m - taken_m3 / storage_coefficient_m2


# Most pieces an hour of the exchange can need. A single store whose net inflow
# depends only on its own head moves in one direction and never passes its
# equilibrium, so the head crosses each of the four levels at which a flow or the
# storage changes (drain level, river level, disconnected head, aquifer top) at most
# once, and then ends the hour in a last piece. One more is a margin for rounding.
MAX_EXCHANGE_PIECES_PER_HOUR: int = 6


@njit(cache=NUMBA_CACHE, inline="always")
def _get_next_level_m(
    head_m: float,
    rising: bool,
    drain_level_m: float,
    river_stage_m: float,
    disconnected_head_m: float,
    aquifer_top_m: float,
) -> float:
    """Nearest level, in the direction the head moves, at which a flow or the storage changes.

    Args:
        head_m: Current head (m).
        rising: Whether the head rises (True) or falls (False).
        drain_level_m: Level above which the cell drains (m).
        river_stage_m: Level below which river water seeps into the aquifer (m).
        disconnected_head_m: Head below which the seepage is that of a disconnected
            reach (m), -inf where there is no seepage.
        aquifer_top_m: Level above which the aquifer is full (m).

    Returns:
        The next level (m): +inf (rising) or -inf (falling) if there is none.
    """
    next_level_m: float = np.inf if rising else -np.inf
    for level_m in (drain_level_m, river_stage_m, disconnected_head_m, aquifer_top_m):
        if rising:
            if head_m < level_m < next_level_m:
                next_level_m = level_m
        elif next_level_m < level_m < head_m:
            next_level_m = level_m
    return next_level_m


@njit(cache=NUMBA_CACHE, inline="always")
def _get_time_to_reach_level_hours(
    head_m: float,
    level_m: float,
    equilibrium_head_m: float,
    slope_m2_per_hour: float,
    storage_m2: float,
) -> float:
    """Time for a head that relaxes exponentially to its equilibrium to reach a level.

    Solves S dh/dt = slope (h_eq - h) for the time at which h equals the level; the
    level must lie between the head and its equilibrium.

    Args:
        head_m: Head at the start (m).
        level_m: Level to reach (m).
        equilibrium_head_m: Head the solution relaxes to (m).
        slope_m2_per_hour: Total conductance of the active flows (m2/hour), > 0.
        storage_m2: Storage coefficient times cell area (m2), > 0.

    Returns:
        Time to reach the level (hours).
    """
    return (
        storage_m2
        / slope_m2_per_hour
        * np.log((head_m - equilibrium_head_m) / (level_m - equilibrium_head_m))
    )


@njit(cache=NUMBA_CACHE, inline="always")
def _integrate_linear_piece(
    head_m: float,
    equilibrium_head_m: float,
    slope_m2_per_hour: float,
    storage_m2: float,
    duration_hours: float,
) -> tuple[float, float]:
    """Exact solution of S dh/dt = slope (h_eq - h) over a time step.

    Notes:
        The second return value is the time integral of the head minus its
        equilibrium. The volume of each flow over the piece follows from it without
        subtracting large heads from each other, e.g. for drainage
        C_d ((h_eq - z) duration + excess integral).

    Args:
        head_m: Head at the start of the piece (m).
        equilibrium_head_m: Head the solution relaxes to (m).
        slope_m2_per_hour: Total conductance of the active flows (m2/hour), > 0.
        storage_m2: Storage coefficient times cell area (m2), > 0.
        duration_hours: Length of the piece (hours).

    Returns:
        The head at the end of the piece (m), and the integral over the piece of the
        head above its equilibrium (m hours).
    """
    faded: float = -np.expm1(-slope_m2_per_hour * duration_hours / storage_m2)
    new_head_m: float = head_m - (head_m - equilibrium_head_m) * faded
    excess_integral_m_hours: float = (
        (head_m - equilibrium_head_m) * storage_m2 / slope_m2_per_hour * faded
    )
    return new_head_m, excess_integral_m_hours


@njit(cache=NUMBA_CACHE, parallel=True)
def exchange_groundwater_with_rivers(
    head_m: ArrayFloat64,
    drain_elevation_m: ArrayFloat64,
    drain_conductance_m2_per_hour: ArrayFloat64,
    river_stage_m: ArrayFloat32,
    seepage_conductance_m2_per_hour: ArrayFloat64,
    maximum_seepage_m3_per_hour: ArrayFloat64,
    aquifer_top_m: ArrayFloat64,
    storage_coefficient_m2: ArrayFloat64,
    confined_storage_coefficient_m2: ArrayFloat64,
    drainage_m3: ArrayFloat64,
    potential_seepage_m3: ArrayFloat32,
    remaining_storage_m3: ArrayFloat64,
) -> None:
    """Exchanges water between the aquifer and the river network for one hour.

    The head h of the top layer of a cell is one store with two flows:

        S(h) dh/dt = seepage(h) - drainage(h)

        drainage(h) = C_d (h - z)                      where h > z
        seepage(h)  = min(C_s (stage - h), Q_max)      where h < stage
        S(h)        = specific yield x cell area       where h <= aquifer top
                      confined storage x cell area     where h > aquifer top (full)

    Drainage is baseflow plus the groundwater that seeps out at the land surface;
    seepage (transmission loss) is river water that infiltrates through the riverbed.
    z is the drain level, C_d the drain conductance, C_s the conductance of the
    riverbed and the aquifer around it and Q_max the seepage of a disconnected reach
    (unit gradient through the riverbed), reached below the disconnected head
    stage - Q_max / C_s.

    The drain level is the river level kept inside the top layer
    (GroundWater.get_drain_elevation), which gives two cases:

        normal: stage <= aquifer top          embanked: stage > aquifer top

        h above stage:  drainage              h above stage:   drainage
        --- stage = drain level z ---         --- stage ----------------------
        h below stage:  seepage               h in between:    seepage + drainage
                                              --- aquifer top = drain level z
                                              h below top:     seepage

    In the normal case a cell either drains or takes river water. In the embanked case
    (a river above low land) river water seeps in and leaves through the drains of the
    land at the same time. Solved together, the head goes to
    (C_s stage + C_d z) / (C_s + C_d) and C_s C_d / (C_s + C_d) (stage - z) flows
    through the aquifer; solved one after the other, the head would jump between the
    two levels every hour. (Where the river lies below the aquifer bottom + 0.1 m, the
    drain level lies above the river and neither flow acts between the two.)

    Method: between the levels above, both flows are linear in h, so on each piece
    S dh/dt = slope (h_eq - h), which relaxes exponentially to h_eq. The hour is
    solved exactly piece by piece: the head either reaches the next level (and the
    next piece starts there) or the hour ends. This is stable for any conductance and
    storage, including the small confined storage of a full aquifer.

    What is written back: the loop follows a trajectory head that the full potential
    seepage raises, because the drainage in the hour depends on it (in the embanked
    case most of the drainage is river water flowing through). That trajectory head is
    not written back. The river may hold less water than the potential seepage, so the
    routing decides the actual seepage, and add_river_seepage_to_aquifer adds it to
    the head after the routing step. Here the head is lowered by the drainage only,
    and the drainage is at most the groundwater the cell can still give
    (remaining_storage_m3); where the river supplies less than the potential seepage,
    that limit is what keeps the drainage within the water the cell holds.

    Args:
        head_m: Head of the top layer per cell (m), lowered in place by the drainage.
        drain_elevation_m: Drain level per cell (m).
        drain_conductance_m2_per_hour: Drain conductance per cell (m2/hour), finite
            and not negative.
        river_stage_m: River water level per cell (m).
        seepage_conductance_m2_per_hour: Conductance of the riverbed and the aquifer
            between the river and the mean head of the cell (m2/hour), finite and not
            negative, 0 where no river water can seep into the aquifer.
        maximum_seepage_m3_per_hour: Seepage of a disconnected reach (unit gradient
            through the riverbed) (m3/hour).
        aquifer_top_m: Top of the top layer per cell (m).
        storage_coefficient_m2: Specific yield of the top layer times the cell area (m2).
        confined_storage_coefficient_m2: Storage coefficient of the full top layer
            (specific storage times thickness) times the cell area (m2), positive.
        drainage_m3: Output: groundwater drained in this hour per cell (m3).
        potential_seepage_m3: Output: river water that seeps into the aquifer in this
            hour if the river holds enough water (m3).
        remaining_storage_m3: Groundwater that can still be taken from the cell (m3),
            updated in place.
    """
    for i in prange(head_m.size):
        initial_head_m: float = head_m[i]
        drain_level_m: float = drain_elevation_m[i]
        drain_conductance: float = drain_conductance_m2_per_hour[i]
        stage_m: float = np.float64(river_stage_m[i])
        seepage_conductance: float = seepage_conductance_m2_per_hour[i]
        maximum_seepage: float = maximum_seepage_m3_per_hour[i]
        if maximum_seepage <= 0.0:
            seepage_conductance = 0.0
        top_m: float = aquifer_top_m[i]
        disconnected_head_m: float = -np.inf
        if seepage_conductance > 0.0:
            disconnected_head_m = stage_m - maximum_seepage / seepage_conductance

        drained_m3: float = 0.0
        seeped_m3: float = 0.0
        # head as if all potential seepage reached the aquifer; only used to compute
        # the flows, not written back (see the docstring)
        trajectory_head_m: float = initial_head_m
        time_left_hours: float = 1.0
        for _ in range(MAX_EXCHANGE_PIECES_PER_HOUR):
            if time_left_hours <= 0.0:
                break

            # direction of the head from the flows at its current value
            drainage_rate: float = 0.0
            if trajectory_head_m > drain_level_m:
                drainage_rate = drain_conductance * (trajectory_head_m - drain_level_m)
            seepage_rate: float = 0.0
            if seepage_conductance > 0.0 and trajectory_head_m < stage_m:
                seepage_rate = min(
                    seepage_conductance * (stage_m - trajectory_head_m),
                    maximum_seepage,
                )
            if seepage_rate == drainage_rate:
                # at equilibrium, or no flow acts
                break
            rising: bool = seepage_rate > drainage_rate

            next_level_m: float = _get_next_level_m(
                trajectory_head_m,
                rising,
                drain_level_m,
                stage_m,
                disconnected_head_m,
                top_m,
            )

            # Which flows act, and which storage, between the head and the next level.
            # Tested at a point inside that interval, so a head that sits exactly on a
            # level is not ambiguous.
            probe_m: float
            if np.isfinite(next_level_m):
                probe_m = 0.5 * (trajectory_head_m + next_level_m)
            elif rising:
                probe_m = trajectory_head_m + 1.0
            else:
                probe_m = trajectory_head_m - 1.0
            storage_m2: float = (
                confined_storage_coefficient_m2[i]
                if probe_m > top_m
                else storage_coefficient_m2[i]
            )
            drains: bool = drain_conductance > 0.0 and probe_m > drain_level_m
            seeps_connected: bool = bool(
                seepage_conductance > 0.0 and disconnected_head_m < probe_m < stage_m
            )
            seeps_disconnected: bool = (
                seepage_conductance > 0.0 and probe_m <= disconnected_head_m
            )

            # net inflow on this piece = constant - slope * head
            slope_m2_per_hour: float = 0.0
            constant_m3_per_hour: float = 0.0
            if drains:
                slope_m2_per_hour += drain_conductance
                constant_m3_per_hour += drain_conductance * drain_level_m
            if seeps_connected:
                slope_m2_per_hour += seepage_conductance
                constant_m3_per_hour += seepage_conductance * stage_m
            elif seeps_disconnected:
                constant_m3_per_hour += maximum_seepage

            duration_hours: float = time_left_hours
            reaches_level: bool = False
            new_head_m: float
            if slope_m2_per_hour > 0.0:
                # exponential relaxation to the equilibrium head of this piece
                equilibrium_head_m: float = constant_m3_per_hour / slope_m2_per_hour
                if np.isfinite(next_level_m) and (
                    (rising and next_level_m < equilibrium_head_m)
                    or (not rising and next_level_m > equilibrium_head_m)
                ):
                    time_to_level_hours: float = _get_time_to_reach_level_hours(
                        trajectory_head_m,
                        next_level_m,
                        equilibrium_head_m,
                        slope_m2_per_hour,
                        storage_m2,
                    )
                    if time_to_level_hours <= time_left_hours:
                        duration_hours = time_to_level_hours
                        reaches_level = True
                excess_integral_m_hours: float
                new_head_m, excess_integral_m_hours = _integrate_linear_piece(
                    trajectory_head_m,
                    equilibrium_head_m,
                    slope_m2_per_hour,
                    storage_m2,
                    duration_hours,
                )
                if drains:
                    drained_m3 += drain_conductance * (
                        (equilibrium_head_m - drain_level_m) * duration_hours
                        + excess_integral_m_hours
                    )
                if seeps_connected:
                    seeped_m3 += seepage_conductance * (
                        (stage_m - equilibrium_head_m) * duration_hours
                        - excess_integral_m_hours
                    )
                elif seeps_disconnected:
                    seeped_m3 += maximum_seepage * duration_hours
            else:
                # only the seepage of a disconnected reach: the head rises linearly
                rise_m_per_hour: float = constant_m3_per_hour / storage_m2
                if np.isfinite(next_level_m):
                    time_to_level_hours = (
                        next_level_m - trajectory_head_m
                    ) / rise_m_per_hour
                    if time_to_level_hours <= time_left_hours:
                        duration_hours = time_to_level_hours
                        reaches_level = True
                new_head_m = trajectory_head_m + rise_m_per_hour * duration_hours
                seeped_m3 += maximum_seepage * duration_hours
            # snap to the level so the next piece starts exactly on it
            trajectory_head_m = next_level_m if reaches_level else new_head_m
            time_left_hours -= duration_hours

        # the maxima with 0 only remove rounding below zero
        drained_m3 = min(max(drained_m3, 0.0), max(remaining_storage_m3[i], 0.0))
        drainage_m3[i] = drained_m3
        remaining_storage_m3[i] -= drained_m3
        potential_seepage_m3[i] = np.float32(max(seeped_m3, 0.0))
        # the trajectory head is discarded: the head changes by the drainage only, and
        # the actual seepage is added after routing (add_river_seepage_to_aquifer)
        head_m[i] = get_head_after_storage_change(
            initial_head_m,
            -drained_m3,
            top_m,
            storage_coefficient_m2[i],
            confined_storage_coefficient_m2[i],
        )


@njit(cache=NUMBA_CACHE, parallel=True)
def add_river_seepage_to_aquifer(
    head_m: ArrayFloat64,
    seepage_m3: ArrayFloat32,
    aquifer_top_m: ArrayFloat64,
    storage_coefficient_m2: ArrayFloat64,
    confined_storage_coefficient_m2: ArrayFloat64,
    remaining_storage_m3: ArrayFloat64,
) -> None:
    """Raises the head of the top layer with the river water that seeped into it.

    The water also adds to the groundwater that the cell can still drain today: where
    river water flows through a full aquifer to the land surface, the drainage of a day
    can be more than the groundwater the cell held at its start.

    Args:
        head_m: Head of the top layer per cell (m), updated in place.
        seepage_m3: River water that seeped into the aquifer in this hour (m3).
        aquifer_top_m: Top of the top layer per cell (m).
        storage_coefficient_m2: Specific yield of the top layer times the cell area (m2).
        confined_storage_coefficient_m2: Storage coefficient of the full top layer
            times the cell area (m2).
        remaining_storage_m3: Groundwater that can still be taken from the cell (m3),
            updated in place.
    """
    for i in prange(head_m.size):
        if seepage_m3[i] > 0.0:
            head_m[i] = get_head_after_storage_change(
                head_m[i],
                np.float64(seepage_m3[i]),
                aquifer_top_m[i],
                storage_coefficient_m2[i],
                confined_storage_coefficient_m2[i],
            )
            remaining_storage_m3[i] += np.float64(seepage_m3[i])


class GroundWater(Module):
    """Implements groundwater hydrology submodel, responsible for flow, abstraction, outflow, and percolation.

    This model communicates with the ModFlow simulation to manage groundwater flow and storage.
    """

    def __init__(self, model: GEBModel, hydrology: Hydrology) -> None:
        """Initialize the groundwater model.

        Args:
            model: The GEB model instance.
            hydrology: The hydrology submodel instance.

        """
        super().__init__(model)
        self.hydrology = hydrology

        self.HRU = hydrology.HRU
        self.grid = hydrology.grid

        if self.model.in_spinup:
            self.spinup()

    @property
    def name(self) -> str:
        """Name of the module."""
        return "hydrology.groundwater"

    def spinup(self) -> None:
        """Initialize groundwater model parameters and state variables."""
        # The conductivity is stored without the multiplier; the multiplier is applied
        # at every model start (hydraulic_conductivity_m_per_day), so a run uses the
        # multiplier of its own configuration everywhere.
        boundary_hydraulic_conductivity: ThreeDArrayFloat64 = read_zarr(
            self.model.files["other"]["groundwater/boundary_hydraulic_conductivity"]
        ).values.astype(np.float64)
        boundary_layer_boundary_elevation: ThreeDArrayFloat64 = read_zarr(
            self.model.files["other"]["groundwater/boundary_layer_boundary_elevation"]
        ).values.astype(np.float64)
        boundary_heads: ThreeDArrayFloat64 = read_zarr(
            self.model.files["other"]["groundwater/boundary_heads"]
        ).values.astype(np.float64)

        # load hydraulic conductivity (md-1)
        self.grid.var.groundwater_hydraulic_conductivity_m_per_day = self.grid.compress(
            boundary_hydraulic_conductivity[:, 1:-1, 1:-1].astype(np.float32)
        )
        assert bool(
            np.all(self.grid.var.groundwater_hydraulic_conductivity_m_per_day > 0)
        ), "the hydraulic conductivity of every groundwater cell must be positive"

        self.grid.var.specific_yield = self.hydrology.grid.load3d(
            self.model.files["grid"]["groundwater/specific_yield"],
        )
        assert bool(np.all(self.grid.var.specific_yield > 0)), (
            "the specific yield of every groundwater cell must be positive"
        )

        self.grid.var.layer_boundary_elevation = self.grid.compress(
            boundary_layer_boundary_elevation[:, 1:-1, 1:-1].astype(np.float32)
        )
        # The aquifer reaches at least MINIMUM_AQUIFER_DEPTH_BELOW_STREAM_M below the
        # stream level, and in hard rock ends at the weathering front (see
        # get_aquifer_bottom_elevation; the weathering depth is NaN outside hard rock).
        stream_level_m = self.hydrology.grid.load2d(
            self.model.files["grid"]["routing/river_surface_elevation_m"]
        ).astype(np.float32)
        weathering_depth_m: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["groundwater/weathering_depth_below_stream_m"]
        ).astype(np.float32)
        is_hard_rock: ArrayBool = np.isfinite(weathering_depth_m)
        self.grid.var.layer_boundary_elevation[-1] = get_aquifer_bottom_elevation(
            layer_boundary_elevation_m=self.grid.var.layer_boundary_elevation,
            stream_level_m=stream_level_m,
            weathering_depth_below_stream_m=weathering_depth_m,
        )
        # Only the bottom of the lowest layer moves; in a two-layer model it must stay
        # below the bottom of the top layer.
        assert (
            self.grid.var.layer_boundary_elevation[:-1]
            > self.grid.var.layer_boundary_elevation[1:]
        ).all(), "every groundwater layer must have a positive thickness"
        self.model.logger.info(
            f"Aquifer bottom at the weathering front in {float(is_hard_rock.mean()):.2f} of cells "
            f"(median {float(np.nanmedian(weathering_depth_m)):.1f} m below the stream)"
        )
        self.model.logger.debug(
            "Aquifer bottom lowered below the stream in "
            f"{float(np.mean(self.grid.var.layer_boundary_elevation[-1] < self.grid.compress(boundary_layer_boundary_elevation[-1, 1:-1, 1:-1]) - 1e-3)):.2f} of cells"
        )

        self.grid.var.elevation = self.hydrology.grid.load2d(
            self.model.files["grid"]["landsurface/elevation_m"]
        )

        assert (
            self.grid.var.groundwater_hydraulic_conductivity_m_per_day.shape
            == self.grid.var.specific_yield.shape
        )

        def get_initial_head() -> npt.NDArray[np.float64]:
            heads = self.grid.compress(boundary_heads[:, 1:-1, 1:-1])
            heads = np.where(
                ~np.isnan(heads),
                heads,
                self.grid.var.layer_boundary_elevation[1:] + 0.1,
            )
            heads = np.where(
                heads > self.grid.var.layer_boundary_elevation[1:],
                heads,
                self.grid.var.layer_boundary_elevation[1:] + 0.1,
            )
            return heads

        self.grid.var.heads = get_initial_head()

        self.grid.var.capillar = self.grid.full_compressed(0, dtype=np.float32)

    def heads_update_callback(self, heads: TwoDArrayFloat64) -> None:
        """Callback function to update groundwater heads after ModFlow simulation step.

        This is done to ensure the value is always in sync with ModFlow.

        Args:
            heads: Updated groundwater heads from ModFlow (m).
        """
        self.hydrology.grid.var.heads = heads

    @property
    def available_groundwater_m3(self) -> ArrayFloat64:
        """Groundwater that wells and capillary rise can still take (m3).

        The MODFLOW available storage minus the groundwater already drained to the rivers
        in routing (net of riverbed seepage), which MODFLOW removes in its next step.

        Returns:
            Available groundwater per cell (m3).
        """
        net_drainage_m3 = np.maximum(
            self.hydrology.grid.var.pending_groundwater_drainage_m3
            - self.hydrology.grid.var.pending_river_transmission_loss_m3,
            0.0,
        )
        return np.maximum(self.modflow.available_groundwater_m3 - net_drainage_m3, 0.0)

    def get_drain_elevation(self, water_stage_m: ArrayFloat32) -> ArrayFloat64:
        """Level to which groundwater drains in this routing hour.

        Groundwater drains to the river water level, so groundwater drainage and riverbed
        seepage use the same level: a cell drains where the head is above it and river
        water seeps into the aquifer where the head is below it. The level is kept inside
        the top layer: never above the aquifer top and 0.1 m above its bottom. Where the
        river stands above the land of the cell (the aquifer top; embanked rivers above
        polders), the ditches and drains of that land take the groundwater that reaches
        the surface, so the drain level is the aquifer top there.

        Args:
            water_stage_m: River (or lake) water level per cell (m).

        Returns:
            Drain level per cell (m).
        """
        top_m = self.grid.var.layer_boundary_elevation[0].astype(np.float64)
        bottom_m = self.grid.var.layer_boundary_elevation[1].astype(np.float64)
        return np.clip(water_stage_m.astype(np.float64), bottom_m + 0.1, top_m)

    def set_drain_geometry(self) -> None:
        """Set the parts of the drain conductance that do not change in time.

        The streams of a cell are parallel drains at the stream level (the river surface
        elevation, routing/river_surface_elevation_m, kept inside the top layer), two
        hillslope lengths apart. The karst part
        of a cell also drains to the karst conduits (see get_drainage_conductance).
        """
        # get_drain_elevation returns float64 for the hourly routing
        self._drain_stream_level_m: ArrayFloat32 = self.get_drain_elevation(
            self._stream_elevation_m
        ).astype(np.float32)
        self._drain_thickness_below_stream_m: ArrayFloat32 = (
            self._drain_stream_level_m - self.grid.var.layer_boundary_elevation[1]
        )
        assert (self._drain_thickness_below_stream_m > 0).all(), (
            "the aquifer must extend below the drain level in every cell"
        )
        # half the spacing of the streams that drain the aquifer: the hillslope length
        # of the DEM stream network (channel heads at 0.2 km2), the same streams as the
        # elevation zones; the valley bottom that saturates extends it (see
        # get_drainage_conductance)
        self._drain_hillslope_length_m: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["drainage/hillslope_length_m"]
        )
        assert (
            np.isfinite(self._drain_hillslope_length_m).all()
            and (self._drain_hillslope_length_m > 0).all()
        ), "every cell needs a positive hillslope length"
        # hypsometry of each cell (build: setup_elevation_zones) above its stream level,
        # the reference of the head, for the saturated fraction
        self._land_height_percentiles_m: TwoDArrayFloat32 = (
            self.hydrology.grid.load3d(
                self.model.files["grid"]["landsurface/elevation_percentiles_m"]
            )
            - self._stream_elevation_m[np.newaxis]
        ).astype(np.float32)
        assert np.isfinite(self._land_height_percentiles_m).all(), (
            "every cell needs a hypsometry (landsurface/elevation_percentiles_m)"
        )

    def get_drainage_conductance(self, head_m: ArrayFloat64) -> ArrayFloat32:
        """Get the conductance of the groundwater drain to the river network.

        The rock matrix drains to the streams as an aquifer between parallel streams,
        through horizontal flow and a radial resistance near the stream
        (``get_aquifer_drain_conductance``). It drains to the active drainage network:
        the flow length is the hillslope length minus the part of the cell where the
        water table reaches the surface (``get_saturated_fraction``,
        ``get_active_drainage_length_m``), so wet cells drain faster than dry ones. The
        horizontal flow passes below and above
        the stream level, so the conductance grows with the height of the water table
        above the stream and is updated every day. The conductivity is that of the
        aquifer data, without the decay with depth that the lateral flow uses. In the
        karst part of a cell the matrix also drains to the karst conduits, with the same
        formula and half the conduit spacing as the flow length.

        Args:
            head_m: Groundwater head of the top layer (m).

        Returns:
            Drain conductance per grid cell (m2/day).
        """
        # the saturated rock above the stream: none when the head is below the stream,
        # at most up to the top of the layer
        height_above_stream_m: ArrayFloat32 = (
            np.clip(
                head_m.astype(np.float32),
                self._drain_stream_level_m,
                self.grid.var.layer_boundary_elevation[0],
            )
            - self._drain_stream_level_m
        )
        # The groundwater drains to the active drainage network: the streams and the
        # valley bottom where the water table reaches the surface, which extends up
        # the hillslope as the head rises
        saturated_fraction: ArrayFloat32 = get_saturated_fraction(
            head_above_stream_m=(
                head_m.astype(np.float32) - self._stream_elevation_m
            ).astype(np.float32),
            land_height_percentiles_m=self._land_height_percentiles_m,
        )
        matrix_conductance_m2_per_day: ArrayFloat32 = get_aquifer_drain_conductance(
            hydraulic_conductivity_m_per_day=self.hydraulic_conductivity_m_per_day[0],
            thickness_below_stream_m=self._drain_thickness_below_stream_m,
            height_above_stream_m=height_above_stream_m,
            hillslope_length_m=get_active_drainage_length_m(
                self._drain_hillslope_length_m, saturated_fraction
            ),
            cell_area_m2=self.grid.var.cell_area,
        )
        # The karst part of a cell also drains to the karst conduits, which lie at the
        # stream level (the springs) between matrix blocks of the conduit spacing (Kovacs
        # et al., 2005, matrix-restrained flow). The conduits form near the water table
        # and do not cut through the whole aquifer, so the matrix drains to them as to
        # the streams: horizontal flow plus the radial resistance near the drain, with
        # half the conduit spacing as the flow length. The matrix drains to the streams
        # and the conduits in parallel.
        conduit_spacing_m: float = self.model.config["hydrology"]["karst"][
            "conduit_spacing_m"
        ]
        conduit_conductance_m2_per_day: ArrayFloat32 = get_aquifer_drain_conductance(
            hydraulic_conductivity_m_per_day=self.hydraulic_conductivity_m_per_day[0],
            thickness_below_stream_m=self._drain_thickness_below_stream_m,
            height_above_stream_m=height_above_stream_m,
            hillslope_length_m=np.full_like(
                self._drain_hillslope_length_m, conduit_spacing_m / 2.0
            ),
            cell_area_m2=self.grid.var.cell_area,
        )
        return (
            matrix_conductance_m2_per_day
            + self.hydrology.karst.karst_fraction * conduit_conductance_m2_per_day
        ).astype(np.float32)

    def get_river_seepage_conductance(
        self,
        head_m: ArrayFloat64,
        river_length_m: ArrayFloat32,
        river_width_m: ArrayFloat32,
    ) -> ArrayFloat64:
        """Get the conductance of the aquifer for river water that seeps into it.

        River water that seeps through the bed of the routed river of a cell must flow
        sideways through the aquifer to the rest of the cell, where the mean head of the
        cell is. This is one river in the cell, not the parallel streams of the drain
        conductance: the cell is a strip on both sides of the river, with half the cell
        width across the river (cell area / (2 river length)) as the flow length
        (``get_aquifer_drain_conductance``), the bankfull width of the river as its wetted
        perimeter and the saturated aquifer below the river as the thickness that carries
        the water away (the head can be far below the river). The karst conduits are left
        out: they drain the matrix at the stream level and do not take river water.

        Args:
            head_m: Mean groundwater head of the top layer per cell (m).
            river_length_m: Length of the routed river in the cell (m).
            river_width_m: Bankfull width of the river (m).

        Returns:
            Conductance per cell (m2/day).
        """
        flow_length_m: ArrayFloat32 = (
            self.grid.var.cell_area / (2.0 * river_length_m)
        ).astype(np.float32)
        saturated_thickness_m: ArrayFloat32 = np.minimum(
            self._drain_thickness_below_stream_m,
            np.maximum(
                head_m - self.grid.var.layer_boundary_elevation[1],
                MIN_SEEPAGE_SATURATED_THICKNESS_M,
            ).astype(np.float32),
        )
        # lake and reservoir cells have no river width (NaN): they take the minimum
        # wetted perimeter
        conductance_m2_per_day = get_aquifer_drain_conductance(
            hydraulic_conductivity_m_per_day=self.hydraulic_conductivity_m_per_day[0],
            thickness_below_stream_m=saturated_thickness_m,
            height_above_stream_m=np.zeros_like(saturated_thickness_m),
            hillslope_length_m=flow_length_m,
            cell_area_m2=self.grid.var.cell_area,
            stream_wetted_perimeter_m=np.maximum(
                np.nan_to_num(river_width_m, nan=0.0), STREAM_WETTED_PERIMETER_M
            ).astype(np.float32),
        ).astype(np.float64)
        return conductance_m2_per_day

    def update_drain_conductance(self, head_m: ArrayFloat64) -> None:
        """Update the hourly drain conductance used in routing from the current head.

        Args:
            head_m: Groundwater head of the top layer (m).

        Raises:
            ValueError: If the conductance of a cell is not finite or negative.
        """
        self.drain_conductance_m2_per_hour: ArrayFloat64 = (
            self.get_drainage_conductance(head_m).astype(np.float64) / 24.0
        )
        # checked here: the hourly exchange kernel runs in parallel and cannot raise
        if not (
            np.isfinite(self.drain_conductance_m2_per_hour).all()
            and (self.drain_conductance_m2_per_hour >= 0.0).all()
        ):
            raise ValueError(
                "the groundwater drain conductance must be finite and not negative in "
                "every cell"
            )

    def initalize_modflow_model(self) -> None:
        """Initialize the ModFlow groundwater simulation model."""
        boundary_heads: ThreeDArrayFloat64 = read_zarr(
            self.model.files["other"]["groundwater/boundary_heads"]
        ).values.astype(np.float64)
        boundary_mask: TwoDArrayBool = read_zarr(
            self.model.files["other"]["groundwater/boundary_mask"]
        ).values.astype(bool)
        boundary_layer_boundary_elevation: ThreeDArrayFloat64 = read_zarr(
            self.model.files["other"]["groundwater/boundary_layer_boundary_elevation"]
        ).values.astype(np.float64)
        # same multiplier as the interior conductivity, so flow across the model
        # boundary is consistent with the flow inside
        boundary_hydraulic_conductivity: ThreeDArrayFloat64 = read_zarr(
            self.model.files["other"]["groundwater/boundary_hydraulic_conductivity"]
        ).values.astype(np.float64) * np.float64(self.hydraulic_conductivity_multiplier)
        # Lateral flow through the aquifer: conductivity decreasing with depth. The
        # drains and the riverbed are at the surface and keep the full conductivity.
        slope_m_per_m: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["landsurface/slope_m_per_m"]
        )
        lateral_hydraulic_conductivity_m_per_day = (
            self.hydraulic_conductivity_m_per_day
            * get_conductivity_depth_decay_factor(
                self.grid.var.layer_boundary_elevation, slope_m_per_m
            )
        ).astype(np.float32)
        # the cells around the model take the slope of the nearest cell of the model
        slope_2d = np.pad(
            self.hydrology.grid.decompress(slope_m_per_m, fillvalue=np.nan),
            1,
            constant_values=np.nan,
        )
        nearest_row, nearest_column = distance_transform_edt(
            np.isnan(slope_2d), return_distances=False, return_indices=True
        )
        boundary_slope_m_per_m = slope_2d[nearest_row, nearest_column]
        boundary_hydraulic_conductivity = (
            boundary_hydraulic_conductivity
            * get_conductivity_depth_decay_factor(
                boundary_layer_boundary_elevation, boundary_slope_m_per_m
            )
        )
        # The stream level of the cell, from which the head is measured.
        self._stream_elevation_m: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["routing/river_surface_elevation_m"]
        ).astype(np.float32)
        zone_fraction: TwoDArrayFloat32 = self.hydrology.grid.load3d(
            self.model.files["grid"]["landsurface/elevation_zone_fraction"]
        ).astype(np.float32)
        # The head is measured from the stream level of the cell, so the land of each
        # zone is too: its mean height above that level (see
        # get_zone_height_above_cell_stream_m), not above its nearest stream.
        self._zone_height_above_stream_m: TwoDArrayFloat32 = (
            self.hydrology.grid.compress(
                get_zone_height_above_cell_stream_m(
                    subgrid_elevation_m=read_grid(
                        self.model.files["subgrid"]["landsurface/elevation"], ndim=2
                    ).astype(np.float64),
                    subgrid_zones=read_grid(
                        self.model.files["subgrid"]["landsurface/elevation_zones"],
                        ndim=2,
                    ).astype(np.int16),
                    stream_elevation_m=self.hydrology.grid.decompress(
                        self._stream_elevation_m
                    ).astype(np.float64),
                    n_zones=zone_fraction.shape[0],
                )
            )
        ).astype(np.float32)
        # Position of each zone along the hillslope (zones ordered from the stream
        # to the divide), as a fraction of the hillslope length
        self._zone_position: TwoDArrayFloat32 = get_zone_position_along_hillslope(
            zone_fraction
        )
        self.set_drain_geometry()
        self.update_drain_conductance(self.grid.var.heads[0])
        # A full layer (head above its top) stores water only by compression of the
        # water and the rock.
        specific_storage_per_m: TwoDArrayFloat32 = get_specific_storage_per_m(
            self.grid.var.layer_boundary_elevation
        )
        self.modflow = ModFlowSimulation(
            # One MODFLOW directory per spinup/run, so parallel runs in one model folder do
            # not overwrite each other's MODFLOW input files.
            working_directory=Path(self.model.config["simulation_root"])
            / self.model.run_name
            / "modflow_model",
            modflow_bin_folder=self.model.bin_folder / "modflow",
            topography=self.grid.var.elevation,
            gt=self.model.hydrology.grid.gt,
            specific_storage=specific_storage_per_m,
            specific_yield=self.grid.var.specific_yield,
            layer_boundary_elevation=self.grid.var.layer_boundary_elevation,
            basin_mask=self.model.hydrology.grid.mask,
            hydraulic_conductivity=lateral_hydraulic_conductivity_m_per_day,
            heads=self.grid.var.heads,
            heads_update_callback=self.heads_update_callback,
            logger=self.model.logger,
            boundary_heads=boundary_heads,
            boundary_mask=boundary_mask,
            boundary_layer_boundary_elevation=boundary_layer_boundary_elevation,
            boundary_hydraulic_conductivity=boundary_hydraulic_conductivity,
            # drainage to rivers is computed hourly in routing, not by MODFLOW
            # (exchange_groundwater_with_rivers)
            verbose=False,
        )
        # MODFLOW's own cell area, so the hourly drainage matches its storage exactly
        self.drain_storage_coefficient_m2: ArrayFloat64 = self.grid.var.specific_yield[
            0
        ].astype(np.float64) * self.modflow.area.astype(np.float64)
        # the same for the full aquifer (head above its top)
        self.drain_confined_storage_coefficient_m2: ArrayFloat64 = np.float64(
            CONFINED_STORAGE_COEFFICIENT
        ) * self.modflow.area.astype(np.float64)
        self.aquifer_top_m: ArrayFloat64 = self.grid.var.layer_boundary_elevation[
            0
        ].astype(np.float64)

    def step(
        self,
        groundwater_recharge_m: ArrayFloat32,
        groundwater_abstraction_m3: ArrayFloat32,
        capillary_rise_m: ArrayFloat32,
        river_seepage_m3: ArrayFloat64,
        river_drainage_m3: ArrayFloat64,
    ) -> None:
        """Perform a groundwater model step.

        Args:
            groundwater_recharge_m: Recharge to the groundwater (m/step).
            groundwater_abstraction_m3: Groundwater abstraction (m3/step).
            capillary_rise_m: Capillary rise drawn from groundwater (m/step).
            river_seepage_m3: Riverbed seepage into the aquifer during the previous day's
                routing (m3/step).
            river_drainage_m3: Groundwater drained to the rivers during the previous day's
                routing (hourly, see exchange_groundwater_with_rivers) (m3/step). Seepage and
                drainage are netted per cell: a surplus is recharge, a deficit is taken from
                the aquifer, never more than what the hourly head drained above the drain
                level.

        Raises:
            AssertionError: If total groundwater abstraction exceeds available groundwater storage by more than numerical tolerance.
        """
        timer: TimingModule = TimingModule("Groundwater")
        assert (groundwater_abstraction_m3 + 1e-7 >= 0).all()
        groundwater_abstraction_m3[groundwater_abstraction_m3 < 0] = 0
        assert (groundwater_recharge_m >= 0).all()
        assert (capillary_rise_m >= 0).all()

        # Net recharge after accounting for capillary rise
        net_recharge_m: ArrayFloat32 = np.maximum(
            np.float32(0.0), groundwater_recharge_m - capillary_rise_m
        )
        excess_capillary_rise_m: ArrayFloat32 = np.maximum(
            np.float32(0.0), capillary_rise_m - groundwater_recharge_m
        )
        excess_capillary_rise_m3: ArrayFloat64 = excess_capillary_rise_m.astype(
            np.float64
        ) * self.grid.var.cell_area.astype(np.float64)

        net_river_exchange_m3: ArrayFloat64 = river_seepage_m3 - river_drainage_m3
        net_recharge_m = net_recharge_m + (
            np.maximum(net_river_exchange_m3, 0.0) / self.grid.var.cell_area
        ).astype(np.float32)

        total_groundwater_abstraction_m3: ArrayFloat64 = (
            groundwater_abstraction_m3.astype(np.float64)
            + excess_capillary_rise_m3
            + np.maximum(-net_river_exchange_m3, 0.0)
        )

        available_groundwater_m3: ArrayFloat64 = self.modflow.available_groundwater_m3
        excess_storage_m3: ArrayFloat64 = (
            total_groundwater_abstraction_m3 - available_groundwater_m3
        )
        epsilon_m3: ArrayFloat64 = (
            np.float64(1e-4) + np.float64(1e-5) * available_groundwater_m3
        )
        if (excess_storage_m3 > epsilon_m3).any():
            worst_cell: int = int((excess_storage_m3 - epsilon_m3).argmax())
            raise AssertionError(
                "Total groundwater abstraction exceeds available groundwater storage by "
                f"more than numerical tolerance ({excess_storage_m3[worst_cell]} m3 > "
                f"tolerance) in cell {worst_cell}: storage "
                f"{available_groundwater_m3[worst_cell]} m3, wells "
                f"{groundwater_abstraction_m3[worst_cell]} m3, capillary rise above "
                f"recharge {excess_capillary_rise_m3[worst_cell]} m3, net river drainage "
                f"{max(-net_river_exchange_m3[worst_cell], 0.0)} m3."
            )

        # Only correct minor floating-point inaccuracies within epsilon tolerance
        epsilon_mask: ArrayBool = excess_storage_m3 > 0
        if epsilon_mask.any():
            total_groundwater_abstraction_m3[epsilon_mask] = available_groundwater_m3[
                epsilon_mask
            ]

        timer.finish_split("Recharge & abstraction")

        if __debug__:
            groundwater_storage_pre = self.modflow.groundwater_content_m3

        self.modflow.set_recharge_m3(
            (net_recharge_m * self.grid.var.cell_area).astype(np.float32)
        )
        self.modflow.set_groundwater_abstraction_m3(total_groundwater_abstraction_m3)
        timer.finish_split("Set MODFLOW forcing")

        self.modflow.step()
        timer.finish_split("MODFLOW solve")

        # the water table above the stream level conducts water to the stream as well, so
        # the drain conductance for the next day follows the new head
        self.update_drain_conductance(self.modflow.heads[0])

        if __debug__:
            influxes: list[npt.NDArray[np.float64] | np.float64] = [
                net_recharge_m.astype(np.float64) * self.grid.var.cell_area,
                self.boundary_inflow_m3,
            ]
            outfluxes: list[npt.NDArray[np.float64] | np.float64] = [
                total_groundwater_abstraction_m3,
                self.boundary_outflow_m3,
            ]

            balance_check(
                name="groundwater",
                how="sum",
                influxes=influxes,
                outfluxes=outfluxes,
                prestorages=[groundwater_storage_pre.astype(np.float64)],
                poststorages=[self.modflow.groundwater_content_m3.astype(np.float64)],
                tolerance=groundwater_recharge_m.size,  # maximum of 1m3 per cell
            )

        timer.finish_split("Balance check")

        # head of the top layer (m above sea level), e.g. for observation wells
        groundwater_head_top_layer_m: ArrayFloat64 = self.modflow.heads[0]

        self.report(locals())
        timer.finish_split("Reporting")

        if self.model.timing:
            self.model.logger.debug(timer)

    @property
    def hydraulic_conductivity_multiplier(self) -> float:
        """Multiplier on the aquifer hydraulic conductivity from the configuration (-)."""
        return float(
            self.model.config["hydrology"]["groundwater"][
                "hydraulic_conductivity_multiplier"
            ]
        )

    @property
    def hydraulic_conductivity_m_per_day(self) -> npt.NDArray[np.float32]:
        """Aquifer hydraulic conductivity per layer and cell, including the configured multiplier (m/day).

        The grid variable stores the conductivity without the multiplier.
        """
        return (
            self.grid.var.groundwater_hydraulic_conductivity_m_per_day
            * np.float32(self.hydraulic_conductivity_multiplier)
        ).astype(np.float32)

    @property
    def groundwater_content_m3(self) -> npt.NDArray[np.float64]:
        """Groundwater content in cubic meters.

        Kept in float64: storage is large relative to daily fluxes, so a float32 copy
        would lose the balance precision.

        Returns:
            Groundwater content in cubic meters in active grid cells.
        """
        return self.modflow.groundwater_content_m3

    @property
    def boundary_inflow_m3(self) -> np.float64:
        """Total inflow from groundwater boundary cells (m3/step).

        Returns:
            The total volume of groundwater entering the model domain from boundary cells (m3).
        """
        return np.float64(self.modflow.boundary_inflow_m3.sum())

    @property
    def boundary_outflow_m3(self) -> np.float64:
        """Total outflow to groundwater boundary cells (m3/step).

        Returns:
            The total volume of groundwater leaving the model domain to boundary cells (m3).
        """
        return np.float64(self.modflow.boundary_outflow_m3.sum())

    @property
    def boundary_flow_m3(self) -> np.float64:
        """Net groundwater flow across boundary cells (m3/step).

        Positive values represent net flow into the model domain,
        and negative values represent net flow out of the model domain.

        Returns:
            The net volume of groundwater flow across boundary cells (m3).
        """
        return np.float64(self.modflow.boundary_flow_m3.sum())

    @property
    def groundwater_depth(self) -> npt.NDArray[np.float32]:
        """Groundwater depth in meters.

        Returns:
            Groundwater depth in active grid cells.
        """
        return self.modflow.groundwater_depth.astype(np.float32)

    def get_groundwater_depth_per_zone(
        self, HRU_to_grid: npt.NDArray[np.int32], elevation_zone: npt.NDArray[np.int32]
    ) -> ArrayFloat32:
        """Depth of the water table below the land surface of each HRU (m).

        A grid cell has one groundwater head, but its land lies at different heights
        above the streams: the valley bottom close to the water table, the slopes and
        plateaus far above it. The groundwater of the whole cell is connected, with the
        water table at the height of the head above the stream level of the cell. The
        depth to the water table of an HRU is therefore the height of its elevation zone
        above the stream level of the cell minus the height of the water table above
        that level at the position of the zone on the hillslope.

        Args:
            HRU_to_grid: Grid cell of each HRU.
            elevation_zone: Elevation zone of each HRU, counted from the stream upwards.

        Returns:
            Depth to the water table per HRU (m).
        """
        head_above_stream_m = (
            self.modflow.heads[0].astype(np.float32) - self._stream_elevation_m
        )
        zone_height_m = self._zone_height_above_stream_m[elevation_zone, HRU_to_grid]
        assert not np.isnan(zone_height_m).any()
        return get_water_table_depth_per_zone(
            head_above_stream_m=head_above_stream_m[HRU_to_grid],
            zone_height_above_stream_m=zone_height_m,
            zone_position=self._zone_position[elevation_zone, HRU_to_grid],
        )

    def decompress(self, data: npt.NDArray[np.float32]) -> npt.NDArray[np.float32]:
        """Decompress data from compressed grid format to full grid format.

        Args:
            data: Data in compressed grid format.

        Returns:
            Data in full grid format.
        """
        return self.hydrology.grid.decompress(data)
