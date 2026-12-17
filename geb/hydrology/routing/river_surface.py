"""River surface, sinuosity and floodplain profile helpers of the routing."""

import numpy as np
import numpy.typing as npt
from numba import njit

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayInt32,
    TwoDArrayFloat32,
)
from geb.numba_config import NUMBA_CACHE

from .geometry import FLOODPLAIN_PROFILE_DEPTHS

# Smallest slope in the kinematic routing and of the river channels (get_river_slope).
MINIMUM_KINEMATIC_SLOPE_M_PER_M: np.float32 = np.float32(1e-4)


def get_meander_roughness_factor(
    sinuosity: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Factor on the channel roughness for meandering, from the sinuosity.

    Arcement and Schneider (1989, Table 2) give 1.0 for minor (sinuosity 1.0-1.2),
    1.15 for appreciable (1.2-1.5) and 1.3 for severe meandering (1.5 and more).
    Instead of these steps the factor rises linearly from 1.0 at a sinuosity of 1.2 to
    1.3 at 1.5, which gives 1.15 in the middle of the appreciable class.

    Args:
        sinuosity: Sinuosity of each river (-).

    Returns:
        Roughness factor of each river (-).
    """
    return np.interp(sinuosity, [1.2, 1.5], [1.0, 1.3])


def get_reach_sinuosity(lon_lat: npt.NDArray[np.floating]) -> float:
    """Sinuosity of a river reach after removing the D8 staircase of its line.

    The reach line runs through the pixel centres of the flow-direction grid (MERIT,
    3 arc-seconds), so a straight river at an angle to the grid follows a staircase
    that is longer than the river: up to 8 % for a regular mix of straight and
    diagonal steps (one of each: 2.41 / 2.24 pixels), and up to 41 % (sqrt(2)) where
    the path zigzags between two diagonals, as on flat valley floors.
    The line is therefore smoothed first by a moving average over three vertices
    (each inner vertex replaced by the mean of itself and its two neighbours; the
    ends stay in place), a window of two pixel steps, about 180 m: this removes most
    of the pixel steps (a regular staircase falls to about 1.01, a diagonal zigzag to
    about 1.05) and keeps bends longer than a few pixels. The sinuosity is the length
    of the smoothed line over the distance between its ends, in metres on a local
    equirectangular projection.

    Args:
        lon_lat: Vertices of the reach line, shape (n, 2), in degrees (lon, lat).

    Returns:
        Sinuosity (-), at least 1.
    """
    coords = np.asarray(lon_lat, dtype=np.float64)
    assert coords.ndim == 2 and coords.shape[0] >= 2, "a reach needs a line geometry"
    latitude_rad = np.deg2rad(coords[:, 1].mean())
    xy = coords * np.array([np.cos(latitude_rad), 1.0])
    if xy.shape[0] >= 3:
        smoothed = xy.copy()
        smoothed[1:-1] = (xy[:-2] + xy[1:-1] + xy[2:]) / 3.0
        xy = smoothed
    length = float(np.sum(np.hypot(*np.diff(xy, axis=0).T)))
    straight = float(np.hypot(*(xy[-1] - xy[0])))
    return length / max(straight, 1e-9)


# Pixel size of the floodplain elevation model (arc-seconds) and the length of one
# arc-second north-south (m).
FLOODPLAIN_PROFILE_DEM_PIXEL_ARC_SECONDS: float = 1.0
METRES_PER_ARC_SECOND_NORTH_SOUTH: float = 6_371_000.0 * np.pi / (180.0 * 3600.0)
# Narrowest river whose banks the floodplain profile resolves: two pixels wide (m).
MINIMUM_RESOLVED_CHANNEL_WIDTH_M: float = (
    2.0 * FLOODPLAIN_PROFILE_DEM_PIXEL_ARC_SECONDS * METRES_PER_ARC_SECOND_NORTH_SOUTH
)
# The bank top lies where the floodplain profile is this many times the channel
# width. A choice.
VALLEY_TO_CHANNEL_WIDTH_RATIO: float = 2.0


# The water surface of a river has steps (barrages, weirs, rapids). For the slope of the
# river the surface is smoothed over the distance in which the river falls this much
# (m), at most the maximum distance (m). The level of the river is not smoothed.
RIVER_SURFACE_STEP_HEIGHT_M: float = 5.0
RIVER_SURFACE_MAX_DISTANCE_M: float = 50_000.0
# The first estimate of the slope is taken over this fall (m), at most the maximum
# distance (m).
RIVER_SURFACE_SLOPE_FALL_M: float = 50.0
RIVER_SURFACE_SLOPE_MAX_DISTANCE_M: float = 100_000.0
# Lowest water-surface slope of a river (m/m).
MINIMUM_WATER_SURFACE_SLOPE_M_PER_M: float = 5e-6


@njit(cache=NUMBA_CACHE)
def get_water_surface_slope_over_fall(
    compressed_ds: ArrayInt32,
    water_surface_m: ArrayFloat32,
    reach_length_m: ArrayFloat32,
    fall_m: np.float32,
    max_distance_m: np.float32,
    minimum_slope_m_per_m: np.float32,
) -> ArrayFloat32:
    """Slope of the water surface over the distance downstream in which it falls a height.

    From each cell the river is followed downstream until the surface has fallen by at
    least the given height (at least one cell), or the maximum distance or an outlet is
    reached. With a fall of several steps of the elevation model the stretch includes
    whole flat stretches and drops, so the slope is that of the river; on steep rivers
    the stretch is short.

    Args:
        compressed_ds: Downstream cell of each cell (-1 or itself at an outlet).
        water_surface_m: Water-surface elevation per cell (m).
        reach_length_m: Length of the river in each cell (m).
        fall_m: Fall over which the slope is taken (m).
        max_distance_m: Longest distance over which the slope is taken (m).
        minimum_slope_m_per_m: Lowest slope returned (m/m).

    Returns:
        Water-surface slope per cell (m/m).
    """
    n_cells: int = water_surface_m.size
    slope: ArrayFloat32 = np.empty(n_cells, dtype=np.float32)
    for start in range(n_cells):
        # walk downstream until the water surface has dropped by fall_m
        cell: int = start
        distance_m: np.float32 = np.float32(0.0)
        while True:
            downstream: int = compressed_ds[cell]
            if downstream < 0 or downstream == cell:
                break  # outlet
            distance_m += reach_length_m[cell]
            cell = downstream
            drop_m = water_surface_m[start] - water_surface_m[cell]
            if drop_m >= fall_m or distance_m >= max_distance_m:
                break

        if distance_m <= np.float32(0.0):
            # the start cell is an outlet: no downstream cell to compare with
            slope[start] = minimum_slope_m_per_m
        else:
            drop_m = water_surface_m[start] - water_surface_m[cell]
            slope[start] = max(drop_m / distance_m, minimum_slope_m_per_m)
    return slope


@njit(cache=NUMBA_CACHE)
def get_smoothed_river_surface(
    compressed_seq: ArrayInt32,
    compressed_ds: ArrayInt32,
    water_surface_m: ArrayFloat32,
    slope_m_per_m: ArrayFloat32,
    reach_length_m: ArrayFloat32,
    upstream_area_m2: ArrayFloat32,
    is_river: ArrayBool,
    step_height_m: np.float32,
    max_distance_m: np.float32,
    minimum_slope_m_per_m: np.float32,
) -> ArrayFloat32:
    """Water surface along the rivers with its steps spread out, for the river slope.

    Each river cell is predicted from its neighbour (its slope times its length) and
    pulled towards the elevation model with a weight: its length over the distance
    in which the river falls by the step height. So steep rivers follow the elevation
    model and flat rivers lose its steps. This runs once upstream from the outlets and
    once downstream from the headwaters (along the main stems); the result is the
    average of the two, which cancels the lag of each pass.

    The surface falls at least the minimum slope in every cell and keeps the level of
    the elevation model where a river ends (outlet, lake). Other cells keep the
    elevation model.

    Notes:
        The result is not a water level: spreading a step (a barrage) puts the surface
        metres too high below it and too low above it. Only its slope is used
        (get_river_slope).

    Args:
        compressed_seq: Cells ordered from downstream (outlets) to upstream.
        compressed_ds: Downstream cell of each cell (-1 or itself at an outlet).
        water_surface_m: Water surface of the elevation model per cell (m); it does
            not rise downstream.
        slope_m_per_m: First estimate of the water-surface slope per cell (m/m).
        reach_length_m: Length of the river in each cell (m).
        upstream_area_m2: Upstream area per cell (m2), for the main stem.
        is_river: River cells (not in lakes or reservoirs).
        step_height_m: Height of the steps of the water surface that are spread out
            (barrages, weirs, the terraces of the elevation model) (m).
        max_distance_m: Longest relaxation distance (m).
        minimum_slope_m_per_m: Lowest slope between a cell and its downstream cell (m/m).

    Returns:
        Smoothed water surface per cell (m); between river cells it does not rise
        downstream.
    """
    n_cells: int = water_surface_m.size

    # weight of the elevation model in each river cell, whether its downstream cell is
    # a river, and its main upstream cell (largest upstream area)
    weight: ArrayFloat32 = np.ones(n_cells, dtype=np.float32)
    has_river_downstream: ArrayBool = np.zeros(n_cells, dtype=np.bool_)
    main_upstream: ArrayInt32 = np.full(n_cells, -1, dtype=np.int32)
    for cell in range(n_cells):
        if not is_river[cell]:
            continue
        relaxation_distance_m: np.float32 = min(
            max(step_height_m / slope_m_per_m[cell], reach_length_m[cell]),
            max_distance_m,
        )
        weight[cell] = min(
            reach_length_m[cell] / relaxation_distance_m, np.float32(1.0)
        )
        downstream: int = compressed_ds[cell]
        if downstream >= 0 and downstream != cell and is_river[downstream]:
            has_river_downstream[cell] = True
            current: int = main_upstream[downstream]
            if current < 0 or upstream_area_m2[cell] > upstream_area_m2[current]:
                main_upstream[downstream] = cell

    # pass 1: from the outlets upstream
    upward: ArrayFloat32 = water_surface_m.copy()
    for cell in compressed_seq:
        if not has_river_downstream[cell]:
            continue
        downstream = compressed_ds[cell]
        predicted_m: np.float32 = (
            upward[downstream] + slope_m_per_m[cell] * reach_length_m[cell]
        )
        upward[cell] = max(
            predicted_m + (water_surface_m[cell] - predicted_m) * weight[cell],
            upward[downstream] + minimum_slope_m_per_m * reach_length_m[cell],
        )

    # pass 2: from the headwaters downstream, along the main stems
    downward: ArrayFloat32 = water_surface_m.copy()
    for cell in compressed_seq[::-1]:
        if not is_river[cell]:
            continue
        upstream: int = main_upstream[cell]
        if upstream < 0:
            continue
        predicted_m = (
            downward[upstream] - slope_m_per_m[upstream] * reach_length_m[upstream]
        )
        downward[cell] = min(
            predicted_m + (water_surface_m[cell] - predicted_m) * weight[upstream],
            downward[upstream] - minimum_slope_m_per_m * reach_length_m[upstream],
        )

    # average of both passes; where a river ends it keeps the elevation model, and
    # each cell lies at least the minimum slope above its downstream cell
    surface: ArrayFloat32 = water_surface_m.copy()
    for cell in compressed_seq:
        if not is_river[cell] or not has_river_downstream[cell]:
            continue
        downstream = compressed_ds[cell]
        surface[cell] = max(
            np.float32(0.5) * (upward[cell] + downward[cell]),
            surface[downstream] + minimum_slope_m_per_m * reach_length_m[cell],
        )
    return surface


def get_bank_height_m(
    profile_widths_m: TwoDArrayFloat32,
    channel_width_m: ArrayFloat32,
    is_channel: ArrayBool,
) -> ArrayFloat32:
    """Height of the bank top above the water surface of the elevation model.

    The floodplain profile is first as wide as the channel and widens where the water
    leaves the channel onto the valley floor. The bank top is where the profile first
    reaches VALLEY_TO_CHANNEL_WIDTH_RATIO times the channel width, interpolated
    between the profile levels. In a narrow valley the profile never gets that wide:
    there is no bank top (NaN).

    Args:
        profile_widths_m: Profile widths per cell (cells, levels) at
            FLOODPLAIN_PROFILE_DEPTHS above the water surface (m).
        channel_width_m: Channel top width per cell (m).
        is_channel: Cells with a river channel; other cells get zero.

    Returns:
        Bank height above the water surface per cell (m); NaN for channels without a
        bank top, zero for other cells.
    """
    depths_m: np.ndarray = np.asarray(FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float32)
    n_levels: int = depths_m.size
    valley_width_m: np.ndarray = (
        np.float32(VALLEY_TO_CHANNEL_WIDTH_RATIO) * channel_width_m
    ).astype(np.float32)
    # first profile level at which the valley is reached (n_levels if never)
    is_valley: np.ndarray = profile_widths_m >= valley_width_m[:, None]
    first_valley_level: np.ndarray = np.where(
        is_valley.any(axis=1), is_valley.argmax(axis=1), n_levels
    )

    bank_height_m: np.ndarray = np.full(channel_width_m.shape, np.nan, np.float32)
    for cell in np.flatnonzero(is_channel & (first_valley_level < n_levels)):
        level: int = int(first_valley_level[cell])
        if level == 0:
            bank_height_m[cell] = 0.0  # already a valley at the water surface
            continue
        # interpolate between the level below and the first valley level
        width_below_m: float = float(profile_widths_m[cell, level - 1])
        width_at_m: float = float(profile_widths_m[cell, level])
        fraction: float = (float(valley_width_m[cell]) - width_below_m) / max(
            width_at_m - width_below_m, 1e-6
        )
        bank_height_m[cell] = depths_m[level - 1] + fraction * (
            depths_m[level] - depths_m[level - 1]
        )
    return np.where(is_channel, bank_height_m, np.float32(0.0)).astype(np.float32)


def shift_floodplain_profile(
    profile_widths_m: TwoDArrayFloat32,
    side_slope_m_per_m: ArrayFloat32,
    shift_m: ArrayFloat32,
) -> TwoDArrayFloat32:
    """Floodplain profile measured from the bank top instead of the water surface.

    The width at each profile level above the bank top is read from the profile at
    that level plus the shift, interpolated linearly between the levels; above
    the highest level the valley sides continue at their side slope z (the width grows
    by 2 z per metre).

    Args:
        profile_widths_m: Profile widths per cell (cells, levels) above the water
            surface of the elevation model (m).
        side_slope_m_per_m: Valley side slope above the highest level per cell (m/m).
        shift_m: Height of the bank top above the water surface of the elevation
            model per cell (m).

    Returns:
        Profile widths per cell (cells, levels) above the bank top (m).

    Raises:
        ValueError: If a shift is negative or NaN.
    """
    if not (shift_m >= 0).all():
        raise ValueError("The bank top must not lie below the water surface.")
    depths: np.ndarray = np.asarray(FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float32)
    shifted: np.ndarray = profile_widths_m.copy()
    for i in np.flatnonzero(shift_m != 0):
        heights: np.ndarray = depths + shift_m[i]
        widths: np.ndarray = np.interp(heights, depths, profile_widths_m[i])
        above: np.ndarray = heights > depths[-1]
        widths[above] = profile_widths_m[i, -1] + 2.0 * side_slope_m_per_m[i] * (
            heights[above] - depths[-1]
        )
        shifted[i] = widths
    return shifted.astype(np.float32)


def width_profile_areas_m2(profile_widths_m: TwoDArrayFloat32) -> TwoDArrayFloat32:
    """Cumulative area under a floodplain width profile at its depth levels.

    The trapezoid integral of the widths over depth, from zero width at depth zero;
    the build uses the same rule (calculate_dem_floodplain_geometry), so the storage
    table minus this integral is the dead storage.

    Args:
        profile_widths_m: Profile widths per cell (cells, levels) (m).

    Returns:
        Area per cell and level (m2 per m of river).
    """
    depths: np.ndarray = np.asarray(FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float64)
    widths: np.ndarray = profile_widths_m.astype(np.float64)
    steps: np.ndarray = np.diff(depths, prepend=0.0)
    lower: np.ndarray = np.concatenate(
        [np.zeros((widths.shape[0], 1)), widths[:, :-1]], axis=1
    )
    return np.cumsum(0.5 * (lower + widths) * steps, axis=1).astype(np.float32)


def shift_floodplain_dead_storage(
    storage_areas_m2_per_m: TwoDArrayFloat32,
    profile_widths_m: TwoDArrayFloat32,
    shift_m: ArrayFloat32,
) -> TwoDArrayFloat32:
    """Dead floodplain storage above the bank top at the profile levels.

    The dead storage is the storage table minus the integral of the width profile
    (width_profile_areas_m2): the water in depressions behind sills, which the build
    adds at the level of each sill. It is interpolated linearly between the levels
    (zero at depth zero, constant above the highest level, where the storage grows
    with the widths only). Measured from the bank top, the dead storage at depth y
    above the bank top is D(shift + y) - D(shift): the water held below the bank top
    is part of the channel, not of the floodplain, as for the widths
    (shift_floodplain_profile).

    Args:
        storage_areas_m2_per_m: Storage table per cell (cells, levels) above the water
            surface of the elevation model (m2 per m of river).
        profile_widths_m: Profile widths per cell (cells, levels) above the water
            surface of the elevation model (m).
        shift_m: Height of the bank top above the water surface of the elevation
            model per cell (m).

    Returns:
        Cumulative dead storage per cell and level above the bank top (m2 per m of
        river), non-negative and non-decreasing with depth.

    Raises:
        ValueError: If a shift is negative or NaN, or if the storage table is
            smaller than the integral of the widths by more than rounding.
    """
    if not (shift_m >= 0).all():
        raise ValueError("The bank top must not lie below the water surface.")
    dead: np.ndarray = storage_areas_m2_per_m.astype(
        np.float64
    ) - width_profile_areas_m2(profile_widths_m)
    tolerance: np.ndarray = 1e-3 * np.maximum(storage_areas_m2_per_m, 1.0)
    if np.any(dead < -tolerance):
        raise ValueError(
            "The floodplain storage table is smaller than the integral of the widths."
        )
    dead = np.maximum.accumulate(np.maximum(dead, 0.0), axis=1)
    depths: np.ndarray = np.concatenate(
        [[0.0], np.asarray(FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float64)]
    )
    shifted: np.ndarray = np.zeros(dead.shape, dtype=np.float64)
    for i in np.flatnonzero(dead[:, -1] > 0):
        points: np.ndarray = np.concatenate([[0.0], dead[i]])
        base: float = float(np.interp(shift_m[i], depths, points))
        shifted[i] = np.interp(depths[1:] + shift_m[i], depths, points) - base
    return np.maximum.accumulate(np.maximum(shifted, 0.0), axis=1).astype(np.float32)


def get_river_slope(
    compressed_seq: ArrayInt32,
    compressed_ds: ArrayInt32,
    water_surface_m: ArrayFloat32,
    river_length_m: ArrayFloat32,
    upstream_area_m2: ArrayFloat32,
    is_river_cell: ArrayBool,
) -> ArrayFloat32:
    """Slope of the rivers, without the steps of their water surface.

    The water surface of a river is not a uniform slope: it is flat in the pool above
    a barrage or weir and drops at it, and the elevation model stores it in steps. The
    channels are sized for uniform flow, which needs the slope of the river over a
    longer stretch. That is the fall per cell of the water surface with its steps
    spread out (get_smoothed_river_surface), at least
    MINIMUM_KINEMATIC_SLOPE_M_PER_M. The level of the river is not changed.

    Args:
        compressed_seq: Cells ordered from downstream (outlets) to upstream.
        compressed_ds: Downstream cell of each cell (-1 or itself at an outlet).
        water_surface_m: Water surface of the elevation model per cell (m); it does
            not rise downstream.
        river_length_m: Length of the river in each cell (m).
        upstream_area_m2: Upstream area per cell (m2), for the main stem.
        is_river_cell: Cells with a river channel (not in a lake or reservoir).

    Notes:
        The last river cell above a lake, or above a stream that is not a river,
        takes the fall to the level of the elevation model in that cell, so a step
        of the water surface just there is not spread out.

    Returns:
        River slope per cell (m/m); NaN outside the river cells. Outlets, pits and
        cells without a river length get the minimum slope.

    Raises:
        ValueError: If the water surface of a river cell is not finite or rises
            towards the cell downstream.
    """
    has_downstream: ArrayBool = (
        is_river_cell
        & (compressed_ds >= 0)
        & (compressed_ds != np.arange(compressed_ds.size))
    )
    if not np.isfinite(water_surface_m[is_river_cell]).all():
        raise ValueError("The water surface of some river cells is not finite.")
    # not (a >= b) also finds a downstream cell without a level
    if not (
        water_surface_m[has_downstream]
        >= water_surface_m[compressed_ds[has_downstream]]
    ).all():
        raise ValueError(
            "The water surface of a river rises towards its downstream cell, or "
            "that cell has no level."
        )

    first_slope_m_per_m: ArrayFloat32 = get_water_surface_slope_over_fall(
        compressed_ds=compressed_ds,
        water_surface_m=water_surface_m,
        reach_length_m=river_length_m,
        fall_m=np.float32(RIVER_SURFACE_SLOPE_FALL_M),
        max_distance_m=np.float32(RIVER_SURFACE_SLOPE_MAX_DISTANCE_M),
        minimum_slope_m_per_m=np.float32(MINIMUM_WATER_SURFACE_SLOPE_M_PER_M),
    )
    smoothed_surface_m: ArrayFloat32 = get_smoothed_river_surface(
        compressed_seq=compressed_seq,
        compressed_ds=compressed_ds,
        water_surface_m=water_surface_m,
        slope_m_per_m=first_slope_m_per_m,
        reach_length_m=river_length_m,
        upstream_area_m2=upstream_area_m2,
        is_river=is_river_cell,
        step_height_m=np.float32(RIVER_SURFACE_STEP_HEIGHT_M),
        max_distance_m=np.float32(RIVER_SURFACE_MAX_DISTANCE_M),
        minimum_slope_m_per_m=np.float32(MINIMUM_WATER_SURFACE_SLOPE_M_PER_M),
    )
    has_downstream &= river_length_m > 0
    slope_m_per_m: ArrayFloat32 = np.full(
        water_surface_m.shape, MINIMUM_KINEMATIC_SLOPE_M_PER_M, dtype=np.float32
    )
    # towards a lake or a stream that is not a river, the downstream cell has the
    # level of the elevation model
    slope_m_per_m[has_downstream] = (
        smoothed_surface_m[has_downstream]
        - smoothed_surface_m[compressed_ds[has_downstream]]
    ) / river_length_m[has_downstream]
    slope_m_per_m = np.maximum(slope_m_per_m, MINIMUM_KINEMATIC_SLOPE_M_PER_M)
    return np.where(is_river_cell, slope_m_per_m, np.float32(np.nan)).astype(np.float32)


def place_channels_below_bank_top(
    profile_widths_m: TwoDArrayFloat32,
    storage_areas_m2_per_m: TwoDArrayFloat32,
    side_slope_m_per_m: ArrayFloat32,
    channel_width_m: ArrayFloat32,
    is_resolved_channel: ArrayBool,
) -> tuple[ArrayBool, ArrayFloat32, TwoDArrayFloat32, TwoDArrayFloat32]:
    """Bank top of the resolved channels and the floodplain above it.

    The banks of a river resolved by the elevation model lie above its water surface:
    the bank top is where the floodplain profile widens from the channel onto the
    valley floor (get_bank_height_m). The channel lies below the bank top and the
    floodplain starts there, so the part of the channel above the water surface is not
    counted twice (once as channel, once as floodplain). Other cells have their bank
    top at the river surface.

    The profiles and the river surface are both the water surface of the elevation
    model, so the bank top of the profile is the bank top of the river. The floodplain
    widths and dead storage are shifted up to the bank top.

    Args:
        profile_widths_m: Floodplain widths per cell (cells, levels) at
            FLOODPLAIN_PROFILE_DEPTHS above the river surface (m).
        storage_areas_m2_per_m: Floodplain storage per cell (cells, levels) at the
            same levels, dead storage included (m2 per m of river).
        side_slope_m_per_m: Valley side slope above the highest level per cell (m/m).
        channel_width_m: Bankfull top width of the channel per cell (m).
        is_resolved_channel: Cells whose channel the elevation model resolves.

    Returns:
        The resolved channels with a bank top at this channel width (a river in a
        narrow valley has none and is sized like a narrow stream), the bank height
        above the river surface per cell (m), and the floodplain widths (m) and dead
        storage (m2 per m of river) per cell and level above the bank top.
    """
    profile_bank_height_m: ArrayFloat32 = get_bank_height_m(
        profile_widths_m=profile_widths_m,
        channel_width_m=channel_width_m,
        is_channel=is_resolved_channel,
    )
    is_resolved_channel = is_resolved_channel & np.isfinite(profile_bank_height_m)
    bank_height_m: ArrayFloat32 = np.where(
        is_resolved_channel, profile_bank_height_m, np.float32(0.0)
    ).astype(np.float32)
    # the dead storage uses the profile widths before they are shifted
    dead_storage_areas_m2: TwoDArrayFloat32 = shift_floodplain_dead_storage(
        storage_areas_m2_per_m=storage_areas_m2_per_m,
        profile_widths_m=profile_widths_m,
        shift_m=bank_height_m,
    )
    shifted_widths_m: TwoDArrayFloat32 = shift_floodplain_profile(
        profile_widths_m=profile_widths_m,
        side_slope_m_per_m=side_slope_m_per_m,
        shift_m=bank_height_m,
    )
    return is_resolved_channel, bank_height_m, shifted_widths_m, dead_storage_areas_m2
