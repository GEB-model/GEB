"""Cross-sectional geometry calculations for 1D river reaches."""

from typing import NamedTuple

import numpy as np
from numba import njit

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    TwoDArrayFloat32,
)
from geb.numba_config import NUMBA_CACHE

__all__: list[str] = [
    "GEOM_CFL_CONSTANT",
    "GEOM_CFL_MANNING_COEFFICIENT",
    "GEOM_CFL_NUM_COLS",
    "GEOM_IN_BANKFULL_AREA",
    "GEOM_IN_BANKFULL_DEPTH",
    "GEOM_IN_BANKFULL_PERIMETER",
    "GEOM_IN_LEVEE_DEPTH",
    "GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M",
    "GEOM_IN_BANKFULL_VOLUME",
    "GEOM_IN_BED_ELEVATION",
    "GEOM_IN_INTERFACE_BED_ELEVATION_MAX",
    "GEOM_IN_INVERSE_INTERFACE_LENGTH",
    "GEOM_IN_INVERSE_LENGTH",
    "GEOM_IN_INVERSE_SHAPE_EXPONENT_PLUS_ONE",
    "GEOM_IN_FLOODPLAIN_ROUGHNESS_RATIO",
    "GEOM_IN_MANNING_N_SQUARED",
    "GEOM_IN_NUM_COLS",
    "GEOM_IN_RIVER_WIDTH",
    "GEOM_IN_SHAPE_EXPONENT",
    "GEOM_IN_STAGE_VOLUME_COEFFICIENT",
    "GEOM_IN_WIDTH_OVER_SQRT_BANKFULL_DEPTH",
    "InertialGeometry",
    "FLOODPLAIN_PROFILE_DEPTHS",
    "FLOODPLAIN_PROFILE_DEPTHS_ARR",
    "NUM_FLOODPLAIN_LEVELS",
    "bankfull_mean_depth_for_roughness",
    "bankfull_width_from_upstream_area",
    "build_inertial_geometry",
    "channel_mannings_n",
    "compute_cross_section_from_depth",
    "compute_floodplain_flow_section",
    "compute_hydraulic_geometry_width",
    "compute_overbank_area_from_depth",
    "compute_overbank_depth_and_top_width",
    "compute_top_width_from_depth",
    "compute_top_width_from_overbank_depth",
    "compute_static_geometry",
    "estimate_outflow_height",
    "get_lake_factor",
    "get_lake_outlet_width",
    "normal_channel_depth_m",
]

# Column indices for in-bank channel geometry (geom_inbank)
GEOM_IN_INVERSE_LENGTH: int = 0
GEOM_IN_BED_ELEVATION: int = 1
GEOM_IN_BANKFULL_DEPTH: int = 2
GEOM_IN_INVERSE_SHAPE_EXPONENT_PLUS_ONE: int = 3
GEOM_IN_BANKFULL_VOLUME: int = 4
GEOM_IN_STAGE_VOLUME_COEFFICIENT: int = 5
GEOM_IN_INTERFACE_BED_ELEVATION_MAX: int = 6
GEOM_IN_WIDTH_OVER_SQRT_BANKFULL_DEPTH: int = 7
GEOM_IN_MANNING_N_SQUARED: int = 8
GEOM_IN_INVERSE_INTERFACE_LENGTH: int = 9
GEOM_IN_BANKFULL_AREA: int = 10
GEOM_IN_SHAPE_EXPONENT: int = 11
GEOM_IN_RIVER_WIDTH: int = 12
GEOM_IN_BANKFULL_PERIMETER: int = 13
GEOM_IN_LEVEE_DEPTH: int = 14
GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M: int = 15
# Manning n of the channel divided by that of the floodplain (-)
GEOM_IN_FLOODPLAIN_ROUGHNESS_RATIO: int = 16
GEOM_IN_NUM_COLS: int = 17

# Column indices for CFL stability parameters (geom_cfl)
GEOM_CFL_MANNING_COEFFICIENT: int = 0
GEOM_CFL_CONSTANT: int = 1
GEOM_CFL_NUM_COLS: int = 2

# Fixed depth levels above bankfull (meters) for multi-point floodplain cross sections
FLOODPLAIN_PROFILE_DEPTHS: tuple[float, ...] = (
    0.1,
    0.25,
    0.5,
    1.0,
    1.5,
    2.0,
    3.0,
    5.0,
    7.5,
    10.0,
)
NUM_FLOODPLAIN_LEVELS: int = len(FLOODPLAIN_PROFILE_DEPTHS)
FLOODPLAIN_PROFILE_DEPTHS_ARR: ArrayFloat32 = np.array(
    FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float32
)


class InertialGeometry(NamedTuple):
    """Encapsulates static geometric and roughness lookup tables for inertial reaches.

    Attributes:
        geom_inbank: Compact 2D array of in-bank channel geometry attributes (meters, dimensionless).
        geom_cfl: 2D array of CFL stability condition parameters per reach.
        pit_slope_inertial: Baseline bed slope assigned to terminal pit/boundary reaches (m/m).
        geom_floodplain_areas: Cumulative storage cross-sectional areas at the 10 fixed
            depth levels (m²): the integral of the top widths plus the dead storage of
            depressions behind sills; for volume and stage.
        geom_floodplain_widths: Precomputed total top widths at the 10 fixed depth levels (meters).
        geom_floodplain_flow_areas: Cumulative cross-sectional areas of the width
            profile alone (trapezoid integral of the top widths) at the 10 depth levels
            (m²); for the flow section of the floodplain.
    """

    geom_inbank: TwoDArrayFloat32
    geom_cfl: TwoDArrayFloat32
    pit_slope_inertial: ArrayFloat32
    geom_floodplain_areas: TwoDArrayFloat32
    geom_floodplain_widths: TwoDArrayFloat32
    geom_floodplain_flow_areas: TwoDArrayFloat32


def compute_static_geometry(
    river_length: ArrayFloat32,
    river_width: ArrayFloat32,
    shape_exponent: ArrayFloat32,
    bankfull_depth: ArrayFloat32,
) -> tuple[
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
]:
    """Precomputes reach-static cross-sectional geometric constants.

    Args:
        river_length: Channel length of each reach (meters). Must be positive.
        river_width: Bankfull top width of the main channel (meters). Must be positive.
        shape_exponent: Power-law cross-sectional shape exponent r (dimensionless). Must be positive.
        bankfull_depth: Bankfull channel depth before floodplain spilling (meters). Must be positive.

    Returns:
        A tuple containing 1D float32 arrays:
            - inverse_reach_length: Inverse channel length 1 / L (1/meters).
            - inverse_shape_exponent_plus_one: Inverse shape exponent term 1 / (r + 1) (dimensionless).
            - bankfull_area: Bankfull cross-sectional area (m²).
            - bankfull_volume: Bankfull channel storage volume (m³).
            - bankfull_perimeter: Bankfull wetted perimeter (meters).
            - width_over_sqrt_bankfull_depth: Precalculated factor W_bf / sqrt(h_bf) for r=0.5 (m^(1/2)).

    Raises:
        ValueError: If input arrays have mismatched shapes or contain non-finite (NaN, inf)
            or non-positive values.
    """
    if not (
        river_length.shape
        == river_width.shape
        == shape_exponent.shape
        == bankfull_depth.shape
    ):
        raise ValueError("All input arrays must have the same shape.")

    if not np.all(np.isfinite(river_length)) or np.any(river_length <= 0):
        raise ValueError("river_length must contain positive, finite numbers.")
    if not np.all(np.isfinite(river_width)) or np.any(river_width <= 0):
        raise ValueError("river_width must contain positive, finite numbers.")
    if not np.all(np.isfinite(shape_exponent)) or np.any(shape_exponent <= 0):
        raise ValueError("shape_exponent must contain positive, finite numbers.")
    if not np.all(np.isfinite(bankfull_depth)) or np.any(bankfull_depth <= 0):
        raise ValueError("bankfull_depth must contain positive, finite numbers.")

    inverse_reach_length: ArrayFloat32 = np.float32(1.0) / river_length
    inverse_shape_exponent_plus_one: ArrayFloat32 = np.float32(1.0) / (
        shape_exponent + np.float32(1.0)
    )
    # Cross-sectional area for a power-law channel: A = W * h / (r + 1)
    bankfull_area: ArrayFloat32 = (
        river_width * bankfull_depth * inverse_shape_exponent_plus_one
    )
    bankfull_volume: ArrayFloat32 = river_length * bankfull_area
    # Parabolic approximation for wetted perimeter
    bankfull_perimeter: ArrayFloat32 = (
        river_width
        + np.float32(8.0 / 3.0) * (bankfull_depth * bankfull_depth) / river_width
    )
    # Fast shortcut for standard parabolic channels (r = 0.5)
    width_over_sqrt_bankfull_depth: ArrayFloat32 = river_width / np.sqrt(bankfull_depth)

    return (
        inverse_reach_length,
        inverse_shape_exponent_plus_one,
        bankfull_area,
        bankfull_volume,
        bankfull_perimeter,
        width_over_sqrt_bankfull_depth,
    )


def _profile_widths_and_areas(
    profile_widths: TwoDArrayFloat32,
    river_width: ArrayFloat32,
) -> tuple[TwoDArrayFloat32, TwoDArrayFloat32]:
    """Top widths and cumulative areas of a floodplain profile above the bank top.

    The widths are floored at the channel width (the column of water above the
    channel is always part of the section); the areas integrate the widths over the
    depth levels with the trapezoid rule, from the channel width at the bank top.

    Args:
        profile_widths: Profile widths at the depth levels (reaches, levels) (meters).
        river_width: Bankfull top width of the main channel (meters).

    Returns:
        Top widths and cumulative cross-sectional areas at the depth levels.
    """
    widths: TwoDArrayFloat32 = np.maximum(
        profile_widths.astype(np.float32), river_width[:, np.newaxis]
    ).astype(np.float32)
    areas: TwoDArrayFloat32 = np.empty_like(widths)
    areas[:, 0] = (
        np.float32(0.5)
        * (river_width + widths[:, 0])
        * FLOODPLAIN_PROFILE_DEPTHS_ARR[0]
    )
    for k in range(1, NUM_FLOODPLAIN_LEVELS):
        dh_step: np.float32 = (
            FLOODPLAIN_PROFILE_DEPTHS_ARR[k] - FLOODPLAIN_PROFILE_DEPTHS_ARR[k - 1]
        )
        areas[:, k] = (
            areas[:, k - 1]
            + np.float32(0.5) * (widths[:, k - 1] + widths[:, k]) * dh_step
        )
    return widths, areas


def build_inertial_geometry(
    river_length: ArrayFloat32,
    river_width: ArrayFloat32,
    shape_exponent: ArrayFloat32,
    bankfull_depth: ArrayFloat32,
    bed_elevation: ArrayFloat32,
    ds_bed_elevation: ArrayFloat32,
    interface_bed_elevation_max: ArrayFloat32,
    manning_n_sq: ArrayFloat32,
    floodplain_manning_n: ArrayFloat32,
    inv_dx_interface: ArrayFloat32,
    pit_slope: ArrayFloat32,
    floodplain_side_slope_m_per_m: ArrayFloat32,
    floodplain_profile_widths: TwoDArrayFloat32,
    floodplain_dead_storage_areas: TwoDArrayFloat32,
    levee_depth: ArrayFloat32,
) -> InertialGeometry:
    """Precomputes reach-static channel cross-sections, thresholds, and CFL parameters.

    Constructs dense 2D matrices containing in-bank geometry, embanked levee heights,
    overbank floodplain properties, and CFL stability scaling terms to optimize CPU
    cache line utilization during local inertial substepping.

    Args:
        river_length: Channel length of each reach (meters).
        river_width: Bankfull top width of the main channel (meters).
        shape_exponent: Power-law cross-sectional shape exponent r (dimensionless).
        bankfull_depth: Bankfull channel depth before floodplain spilling (meters).
        bed_elevation: Bed elevation of each reach (meters).
        ds_bed_elevation: Downstream bed elevation for slope calculation (meters).
        interface_bed_elevation_max: Max upstream interface bed elevation (meters).
        manning_n_sq: Square of Manning roughness coefficient n^2 (s^2 / m^(2/3)).
        floodplain_manning_n: Manning roughness coefficient of the floodplain (s / m^(1/3)).
        inv_dx_interface: Inverse spatial step at reach boundaries (1/meters).
        pit_slope: Default channel slope for boundary pit reaches (dimensionless).
        floodplain_side_slope_m_per_m: Valley side-slope ratio z (m/m horizontal:vertical).
        floodplain_profile_widths: 10-point cross-sectional top widths at fixed depth levels (meters):
            the water surface of the valley, for the top width and the flow section.
        floodplain_dead_storage_areas: Cumulative dead storage at the 10 depth levels
            (m² of cross-section): the water in depressions behind sills (backswamps)
            that the width profile does not hold, added to the storage areas.
            Non-negative and non-decreasing with depth.
        levee_depth: Depth from channel bed to levee crest (meters); equals bankfull_depth
            where there are no levees.

    Returns:
        Structured InertialGeometry containing the packed 2D geometric matrices.

    Raises:
        ValueError: If a floodplain profile has an invalid shape or is not finite, or if
            levee_depth is not finite or lies below bankfull_depth.
    """
    if not np.all(np.isfinite(levee_depth)) or np.any(levee_depth < bankfull_depth):
        raise ValueError(
            "levee_depth must be finite and at least bankfull_depth for every reach."
        )

    (
        inv_reach_length,
        inv_shape_exponent_plus_one,
        _bankfull_area,
        bankfull_volume,
        bankfull_perimeter,
        width_over_sqrt_bankfull_depth,
    ) = compute_static_geometry(
        river_length=river_length,
        river_width=river_width,
        shape_exponent=shape_exponent,
        bankfull_depth=bankfull_depth,
    )

    # Precompute coefficient so calculating depth from volume in the loop is just coeff * V^(1 / (r + 1))
    stage_vol_coeff: ArrayFloat32 = (
        bankfull_depth / (bankfull_volume**inv_shape_exponent_plus_one)
    ).astype(np.float32)

    n_inertial: int = river_length.shape[0]

    # Precompute in-bank channel geometry
    geom_inbank: TwoDArrayFloat32 = np.zeros(
        (n_inertial, GEOM_IN_NUM_COLS), dtype=np.float32
    )
    geom_inbank[:, GEOM_IN_INVERSE_LENGTH] = inv_reach_length
    geom_inbank[:, GEOM_IN_BED_ELEVATION] = bed_elevation
    geom_inbank[:, GEOM_IN_BANKFULL_DEPTH] = bankfull_depth
    geom_inbank[:, GEOM_IN_INVERSE_SHAPE_EXPONENT_PLUS_ONE] = (
        inv_shape_exponent_plus_one
    )
    geom_inbank[:, GEOM_IN_BANKFULL_VOLUME] = bankfull_volume
    geom_inbank[:, GEOM_IN_STAGE_VOLUME_COEFFICIENT] = stage_vol_coeff
    geom_inbank[:, GEOM_IN_INTERFACE_BED_ELEVATION_MAX] = interface_bed_elevation_max
    geom_inbank[:, GEOM_IN_WIDTH_OVER_SQRT_BANKFULL_DEPTH] = (
        width_over_sqrt_bankfull_depth
    )
    geom_inbank[:, GEOM_IN_MANNING_N_SQUARED] = manning_n_sq
    geom_inbank[:, GEOM_IN_INVERSE_INTERFACE_LENGTH] = inv_dx_interface
    geom_inbank[:, GEOM_IN_BANKFULL_AREA] = bankfull_volume * inv_reach_length
    geom_inbank[:, GEOM_IN_SHAPE_EXPONENT] = np.where(
        inv_shape_exponent_plus_one == np.float32(1.0 / 1.5),
        np.float32(0.5),
        (np.float32(1.0) / inv_shape_exponent_plus_one) - np.float32(1.0),
    ).astype(np.float32)
    geom_inbank[:, GEOM_IN_RIVER_WIDTH] = river_width
    geom_inbank[:, GEOM_IN_BANKFULL_PERIMETER] = bankfull_perimeter
    geom_inbank[:, GEOM_IN_LEVEE_DEPTH] = levee_depth
    geom_inbank[:, GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M] = (
        floodplain_side_slope_m_per_m
    )
    if not np.all(np.isfinite(floodplain_manning_n)) or np.any(
        floodplain_manning_n <= 0
    ):
        raise ValueError("floodplain_manning_n must contain positive, finite numbers.")
    geom_inbank[:, GEOM_IN_FLOODPLAIN_ROUGHNESS_RATIO] = (
        np.sqrt(manning_n_sq) / floodplain_manning_n
    )

    # Precompute CFL stability parameters
    geom_cfl: TwoDArrayFloat32 = np.empty(
        (n_inertial, GEOM_CFL_NUM_COLS), dtype=np.float32
    )
    bed_drop: ArrayFloat32 = np.maximum(
        bed_elevation - ds_bed_elevation,
        np.float32(0.0),
    )
    # Minimum slope floor keeps Manning's equation stable in flat or backwater reaches
    eff_slope: ArrayFloat32 = np.maximum(bed_drop * inv_reach_length, np.float32(1e-4))
    manning_n: ArrayFloat32 = np.sqrt(manning_n_sq)
    # Normal depth factor: (n / (W * sqrt(S)))^0.6
    geom_cfl[:, GEOM_CFL_MANNING_COEFFICIENT] = (
        (manning_n / (river_width * np.sqrt(eff_slope))) ** np.float32(0.6)
    ).astype(np.float32)
    # CFL time-step limit: dt <= safety_factor * dx / sqrt(g * h)
    cfl_safety_factor: np.float32 = np.float32(0.85)
    sqrt_g: np.float32 = np.sqrt(np.float32(9.80665))
    cfl_dx: ArrayFloat32 = river_length
    geom_cfl[:, GEOM_CFL_CONSTANT] = (cfl_safety_factor * cfl_dx / sqrt_g).astype(
        np.float32
    )

    # Precompute 10-point floodplain profile widths and cumulative cross-sectional areas:
    # of the width profile (flow section) and with the dead storage (volume and stage)
    for name, profile in (
        ("floodplain_profile_widths", floodplain_profile_widths),
        ("floodplain_dead_storage_areas", floodplain_dead_storage_areas),
    ):
        if profile.shape != (n_inertial, NUM_FLOODPLAIN_LEVELS):
            raise ValueError(
                f"{name} must have shape ({n_inertial}, {NUM_FLOODPLAIN_LEVELS}), "
                f"got {profile.shape}."
            )
        if not np.all(np.isfinite(profile)):
            raise ValueError(f"{name} must be finite.")
    if np.any(floodplain_dead_storage_areas < 0) or np.any(
        np.diff(floodplain_dead_storage_areas, axis=1) < 0
    ):
        raise ValueError(
            "floodplain_dead_storage_areas must be non-negative and non-decreasing."
        )
    geom_floodplain_widths, geom_floodplain_flow_areas = _profile_widths_and_areas(
        floodplain_profile_widths, river_width
    )
    geom_floodplain_areas: TwoDArrayFloat32 = (
        geom_floodplain_flow_areas + floodplain_dead_storage_areas
    ).astype(np.float32)

    return InertialGeometry(
        geom_inbank=geom_inbank,
        geom_cfl=geom_cfl,
        pit_slope_inertial=pit_slope,
        geom_floodplain_areas=geom_floodplain_areas,
        geom_floodplain_widths=geom_floodplain_widths,
        geom_floodplain_flow_areas=geom_floodplain_flow_areas,
    )


@njit(inline="always", cache=NUMBA_CACHE)
def compute_overbank_depth_and_top_width(
    overbank_area: np.float32,
    bankfull_width_m: np.float32,
    floodplain_areas: TwoDArrayFloat32,
    floodplain_widths: TwoDArrayFloat32,
    row: int | np.uintp,
    floodplain_side_slope_m_per_m: np.float32,
) -> tuple[np.float32, np.float32]:
    """Calculates overbank inundation depth and free-surface top width from overbank area.

    Uses a 10-point profile at the depth levels FLOODPLAIN_PROFILE_DEPTHS above
    bankfull: the top width is piecewise linear between the levels and the area is
    its integral plus a part that grows linearly within each interval, so that the area
    matches floodplain_areas at every level. That linear part is the dead storage of
    depressions behind sills (zero when the areas are the integral of the widths), so
    the dead storage is interpolated linearly between the levels. Beyond the deepest
    level, quadratic extrapolation using valley side slope z is applied.

    Args:
        overbank_area: Overbank cross-sectional storage area (m²).
        bankfull_width_m: Bankfull channel width at datum level (meters).
        floodplain_areas: Table (reach, level) of cumulative cross-sectional areas at the 10 depth levels (m²).
        floodplain_widths: Table (reach, level) of top widths at the 10 depth levels (meters).
        row: Row of the reach in the floodplain tables.
        floodplain_side_slope_m_per_m: Valley side-slope ratio z (m/m horizontal:vertical).

    Returns:
        A tuple of (floodplain_depth, top_width) in meters.
    """
    if overbank_area <= np.float32(0.0):
        return np.float32(0.0), bankfull_width_m

    # interval k between level k - 1 (the bank top for k = 0) and level k
    k: int = 0
    while k < NUM_FLOODPLAIN_LEVELS and overbank_area >= floodplain_areas[row, k]:
        k += 1

    if k < NUM_FLOODPLAIN_LEVELS:
        if k == 0:
            a_prev: np.float32 = np.float32(0.0)
            h_prev: np.float32 = np.float32(0.0)
            w_bot: np.float32 = bankfull_width_m
        else:
            a_prev = floodplain_areas[row, k - 1]
            h_prev = FLOODPLAIN_PROFILE_DEPTHS_ARR[k - 1]
            w_bot = floodplain_widths[row, k - 1]
        w_top: np.float32 = floodplain_widths[row, k]
        dh_k: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[k] - h_prev
        s: np.float32 = (w_top - w_bot) / (np.float32(2.0) * dh_k)
        # rate of the dead storage within the interval (m² per m of depth)
        dead_rate: np.float32 = max(
            (floodplain_areas[row, k] - a_prev) / dh_k
            - np.float32(0.5) * (w_bot + w_top),
            np.float32(0.0),
        )
        da: np.float32 = overbank_area - a_prev
        b: np.float32 = w_bot + dead_rate
        disc: np.float32 = b * b + np.float32(4.0) * s * da
        delta_h: np.float32 = (
            np.float32(2.0) * da / (b + np.sqrt(max(disc, np.float32(0.0))))
        )
        delta_h = min(max(delta_h, np.float32(0.0)), dh_k)
        return h_prev + delta_h, w_bot + np.float32(2.0) * s * delta_h

    # Extreme flood exceeding the deepest level
    a_9: np.float32 = floodplain_areas[row, NUM_FLOODPLAIN_LEVELS - 1]
    da = overbank_area - a_9
    w_9: np.float32 = floodplain_widths[row, NUM_FLOODPLAIN_LEVELS - 1]
    z: np.float32 = max(floodplain_side_slope_m_per_m, np.float32(0.0))
    disc = w_9 * w_9 + np.float32(4.0) * z * da
    delta_h = np.float32(2.0) * da / (w_9 + np.sqrt(max(disc, np.float32(0.0))))
    h: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[NUM_FLOODPLAIN_LEVELS - 1] + delta_h
    top_w: np.float32 = w_9 + np.float32(2.0) * z * delta_h
    return h, top_w


@njit(inline="always", cache=NUMBA_CACHE)
def compute_top_width_from_overbank_depth(
    overbank_depth_m: np.float32,
    bankfull_width_m: np.float32,
    floodplain_widths: TwoDArrayFloat32,
    row: int | np.uintp,
    side_slope_z: np.float32,
) -> np.float32:
    """Calculates channel top width at a given inundation depth above bankfull.

    Args:
        overbank_depth_m: Inundation depth above bankfull elevation (meters).
        bankfull_width_m: Bankfull channel width (meters).
        floodplain_widths: Table (reach, level) of 10-point cross-sectional widths at fixed depth levels (meters).
        row: Row of the reach in the floodplain tables.
        side_slope_z: Valley side-slope ratio z (m/m horizontal:vertical).

    Returns:
        Total top width across channel and floodplain (meters).
    """
    if overbank_depth_m <= np.float32(0.0):
        return bankfull_width_m

    first_profile_depth_m: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[0]
    if overbank_depth_m <= first_profile_depth_m:
        frac: np.float32 = overbank_depth_m / first_profile_depth_m
        return bankfull_width_m + frac * (floodplain_widths[row, 0] - bankfull_width_m)

    for k in range(1, NUM_FLOODPLAIN_LEVELS):
        d_k: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[k]
        if overbank_depth_m <= d_k:
            previous_profile_depth_m: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[k - 1]
            frac = (overbank_depth_m - previous_profile_depth_m) / (
                d_k - previous_profile_depth_m
            )
            return floodplain_widths[row, k - 1] + frac * (
                floodplain_widths[row, k] - floodplain_widths[row, k - 1]
            )

    deepest_profile_depth_m: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[
        NUM_FLOODPLAIN_LEVELS - 1
    ]
    extra_h: np.float32 = overbank_depth_m - deepest_profile_depth_m
    z: np.float32 = max(side_slope_z, np.float32(0.0))
    return (
        floodplain_widths[row, NUM_FLOODPLAIN_LEVELS - 1]
        + np.float32(2.0) * z * extra_h
    )


@njit(inline="always", cache=NUMBA_CACHE)
def compute_overbank_area_from_depth(
    overbank_depth_m: np.float32,
    bankfull_width_m: np.float32,
    floodplain_areas: TwoDArrayFloat32,
    floodplain_widths: TwoDArrayFloat32,
    row: int | np.uintp,
    side_slope_z: np.float32,
) -> np.float32:
    """Calculates cross-sectional area above bankfull level at a given depth above bankfull.

    Inverse of compute_overbank_depth_and_top_width: integrates the piecewise linear
    10-point floodplain profile (including the water column above the channel) from
    bankfull level up to overbank_depth_m, plus the part of the areas that the widths
    do not hold (dead storage, interpolated linearly within each interval), with
    side-slope extrapolation beyond the deepest profile level.

    Args:
        overbank_depth_m: Water depth above bankfull level (meters).
        bankfull_width_m: Bankfull channel width (meters).
        floodplain_areas: Table (reach, level) of cumulative cross-sectional areas at the 10 depth levels (m²).
        floodplain_widths: Table (reach, level) of top widths at the 10 depth levels (meters).
        row: Row of the reach in the floodplain tables.
        side_slope_z: Valley side-slope ratio z (m/m horizontal:vertical).

    Returns:
        Cross-sectional area above bankfull level (m²).
    """
    if overbank_depth_m <= np.float32(0.0):
        return np.float32(0.0)

    top_width: np.float32 = compute_top_width_from_overbank_depth(
        overbank_depth_m=overbank_depth_m,
        bankfull_width_m=bankfull_width_m,
        floodplain_widths=floodplain_widths,
        row=row,
        side_slope_z=side_slope_z,
    )

    for k in range(NUM_FLOODPLAIN_LEVELS):
        if overbank_depth_m <= FLOODPLAIN_PROFILE_DEPTHS_ARR[k]:
            if k == 0:
                a_prev: np.float32 = np.float32(0.0)
                h_prev: np.float32 = np.float32(0.0)
                w_bot: np.float32 = bankfull_width_m
            else:
                a_prev = floodplain_areas[row, k - 1]
                h_prev = FLOODPLAIN_PROFILE_DEPTHS_ARR[k - 1]
                w_bot = floodplain_widths[row, k - 1]
            dh_k: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[k] - h_prev
            dead_rate: np.float32 = max(
                (floodplain_areas[row, k] - a_prev) / dh_k
                - np.float32(0.5) * (w_bot + floodplain_widths[row, k]),
                np.float32(0.0),
            )
            delta_h: np.float32 = overbank_depth_m - h_prev
            return (
                a_prev
                + np.float32(0.5) * (w_bot + top_width) * delta_h
                + dead_rate * delta_h
            )

    deepest_profile_depth_m: np.float32 = FLOODPLAIN_PROFILE_DEPTHS_ARR[
        NUM_FLOODPLAIN_LEVELS - 1
    ]
    return floodplain_areas[row, NUM_FLOODPLAIN_LEVELS - 1] + np.float32(0.5) * (
        floodplain_widths[row, NUM_FLOODPLAIN_LEVELS - 1] + top_width
    ) * (overbank_depth_m - deepest_profile_depth_m)


@njit(inline="always", cache=NUMBA_CACHE)
def compute_floodplain_flow_section(
    effective_depth_m: np.float32,
    bankfull_depth_m: np.float32,
    levee_depth_m: np.float32,
    bankfull_width_m: np.float32,
    floodplain_areas: TwoDArrayFloat32,
    floodplain_widths: TwoDArrayFloat32,
    row: int | np.uintp,
    side_slope_z: np.float32,
) -> tuple[np.float32, np.float32]:
    """Calculates the flow area and wetted perimeter of the floodplain part of a section.

    The floodplain carries flow next to the channel once the water stands above the
    banks, or above the levee crest where there are levees: water behind a levee below
    its crest is ponded and does not flow. The flow area is the part of the valley
    profile between the crest level and the water level, without the column above the
    channel. The floodplain is wide and shallow, so its wetted perimeter is its width.
    Pass the areas of the width profile alone (geom_floodplain_flow_areas): the dead
    storage of depressions behind sills stores water but does not carry the flow.

    Args:
        effective_depth_m: Water depth above the channel bed (meters).
        bankfull_depth_m: Channel depth when full to the top of its banks (meters).
        levee_depth_m: Depth from channel bed to levee crest (meters); equals bankfull_depth_m without levees.
        bankfull_width_m: Bankfull channel width (meters).
        floodplain_areas: Table (reach, level) of cumulative cross-sectional areas of the width profile at the
            10 depth levels (m²), without dead storage.
        floodplain_widths: Table (reach, level) of top widths at the 10 depth levels (meters).
        row: Row of the reach in the floodplain tables.
        side_slope_z: Valley side-slope ratio z (m/m horizontal:vertical).

    Returns:
        A tuple containing:
            - area: Flow area of the floodplain (m²), zero at or below the crest.
            - wetted_perimeter: Wetted perimeter of the floodplain (meters).
    """
    if effective_depth_m <= levee_depth_m or bankfull_depth_m <= np.float32(0.0):
        return np.float32(0.0), np.float32(0.0)
    depth_above_bankfull: np.float32 = effective_depth_m - bankfull_depth_m
    crest_above_bankfull: np.float32 = levee_depth_m - bankfull_depth_m
    section_above_crest: np.float32 = compute_overbank_area_from_depth(
        overbank_depth_m=depth_above_bankfull,
        bankfull_width_m=bankfull_width_m,
        floodplain_areas=floodplain_areas,
        floodplain_widths=floodplain_widths,
        row=row,
        side_slope_z=side_slope_z,
    ) - compute_overbank_area_from_depth(
        overbank_depth_m=crest_above_bankfull,
        bankfull_width_m=bankfull_width_m,
        floodplain_areas=floodplain_areas,
        floodplain_widths=floodplain_widths,
        row=row,
        side_slope_z=side_slope_z,
    )
    area: np.float32 = max(
        section_above_crest
        - bankfull_width_m * (depth_above_bankfull - crest_above_bankfull),
        np.float32(0.0),
    )
    wetted_perimeter: np.float32 = max(
        compute_top_width_from_overbank_depth(
            overbank_depth_m=depth_above_bankfull,
            bankfull_width_m=bankfull_width_m,
            floodplain_widths=floodplain_widths,
            row=row,
            side_slope_z=side_slope_z,
        )
        - bankfull_width_m,
        np.float32(0.0),
    )
    if wetted_perimeter <= np.float32(1e-3):
        return np.float32(0.0), np.float32(0.0)
    return area, wetted_perimeter


@njit(inline="always", cache=NUMBA_CACHE)
def compute_hydraulic_geometry_width(
    discharge_m3_s: np.float32,
    alpha: np.float32,
    beta: np.float32,
) -> np.float32:
    """Calculates channel top width using hydraulic geometry power law w = alpha * |Q|^beta.

    Args:
        discharge_m3_s: River discharge rate (m³/s).
        alpha: Hydraulic geometry width coefficient (m / (m³/s)^beta).
        beta: Hydraulic geometry width exponent (dimensionless).

    Returns:
        Calculated river channel width (meters).
    """
    flow_rate_m3_s: np.float32 = np.abs(discharge_m3_s)
    if flow_rate_m3_s <= np.float32(1e-12):
        return np.float32(0.0)
    return alpha * (flow_rate_m3_s**beta)


@njit(inline="always", cache=NUMBA_CACHE)
def compute_top_width_from_depth(
    water_depth_m: np.float32,
    bankfull_depth_m: np.float32,
    bankfull_width_m: np.float32,
    shape_exponent: np.float32,
    floodplain_widths: TwoDArrayFloat32,
    row: int | np.uintp,
    side_slope_z: np.float32,
    levee_depth_m: np.float32,
) -> np.float32:
    """Calculates channel top width across in-bank, embanked, and overbank regimes from water depth.

    For water depths at or below bankfull depth, top width follows the in-bank power-law
    profile w = w_bf * (h / h_bf)^r. Between bankfull depth and levee depth, flow is confined
    within the embanked channel/levees (top width = w_bf). For depths above levee depth,
    the protected floodplain behind the levees is inundated, so top width is derived from the
    10-point cross-sectional floodplain profile at the depth above natural ground (bankfull
    level), with piecewise linear interpolation and side-slope extrapolation.

    Args:
        water_depth_m: Water depth relative to channel bed (meters).
        bankfull_depth_m: Bankfull channel depth before floodplain spilling occurs (meters).
        bankfull_width_m: Main channel bankfull width (meters).
        shape_exponent: Channel cross-sectional shape exponent (dimensionless).
        floodplain_widths: Table (reach, level) of 10-point cross-sectional top widths at fixed depth levels (meters).
        row: Row of the reach in the floodplain tables.
        side_slope_z: Valley side-slope ratio z (m/m horizontal:vertical).
        levee_depth_m: Depth from channel bed to levee crest (meters); equals bankfull_depth_m without levees.

    Returns:
        Total top width across channel and floodplain (meters).
    """
    if water_depth_m <= np.float32(0.0):
        return np.float32(0.0)

    if water_depth_m <= bankfull_depth_m or bankfull_depth_m <= np.float32(0.0):
        # In-bank flow regime: width increases smoothly from bed to bankfull following channel shape
        depth_ratio: np.float32 = water_depth_m / max(
            bankfull_depth_m, np.float32(1e-4)
        )
        return bankfull_width_m * (depth_ratio**shape_exponent)

    if water_depth_m <= levee_depth_m:
        # Embanked flow regime: confined between levees
        return bankfull_width_m

    # Overbank regime: floodplain behind the levees lies at natural ground (bankfull level)
    return compute_top_width_from_overbank_depth(
        overbank_depth_m=water_depth_m - bankfull_depth_m,
        bankfull_width_m=bankfull_width_m,
        floodplain_widths=floodplain_widths,
        row=row,
        side_slope_z=side_slope_z,
    )


@njit(inline="always", cache=NUMBA_CACHE)
def compute_cross_section_from_depth(
    effective_depth_m: np.float32,
    bankfull_width_m: np.float32,
    shape_exponent: np.float32,
    bankfull_depth_m: np.float32,
    inverse_shape_exponent_plus_one: np.float32,
    bankfull_area_m2: np.float32,
    bankfull_perimeter_m: np.float32,
    width_over_sqrt_bankfull_depth: np.float32,
    levee_depth_m: np.float32,
) -> tuple[np.float32, np.float32, np.float32]:
    """Calculates cross-sectional area, top width, and wetted perimeter from effective interface depth.

    The river channel has curved sides (a bowl or parabola shape). When water
    rises above the river banks, it can either stay confined within embanked levees
    (between bankfull depth and levee crest) or spill onto the floodplain beyond the levees.

    This function returns the section of the channel only. Between bankfull depth and
    levee crest the water is embanked and the hydraulic radius grows with the walls. Above
    the levee crest the channel part is the leveed channel plus the column of water above
    it; that column has no walls, so the wetted perimeter stays that of the crest and the
    velocity in the channel keeps rising with depth. The flow over the floodplain is a
    separate part of the section (divided channel method, see solve_inertial_momentum).

    Args:
        effective_depth_m: Water depth at the boundary between two river reaches (meters).
        bankfull_width_m: River channel width when full to the top of its banks (meters).
        shape_exponent: Channel shape factor: how curved the river bed is, where 0.5 is a parabola (dimensionless).
        bankfull_depth_m: Channel depth when full to the top of its banks (meters).
        inverse_shape_exponent_plus_one: Precomputed value of 1 / (shape_exponent + 1) (dimensionless).
        bankfull_area_m2: Water area when the channel is full to the banks (m²).
        bankfull_perimeter_m: Channel bed length touching water when full to the banks (meters).
        width_over_sqrt_bankfull_depth: Precomputed shortcut for parabola channels (r=0.5) (m^(1/2)).
        levee_depth_m: Depth from channel bed to levee crest (meters); equals bankfull_depth_m without levees.

    Returns:
        A tuple containing:
            - area: Cross-sectional flow area of the channel part (m²).
            - top_width: Free surface top width of the channel part (meters).
            - wetted_perimeter: Wetted perimeter of the channel part (meters).
    """
    if effective_depth_m <= bankfull_depth_m or bankfull_depth_m <= np.float32(0.0):
        # Water stays inside the river banks.
        water_depth: np.float32 = max(effective_depth_m, np.float32(0.0))
        if shape_exponent == np.float32(0.5):
            # Fast shortcut for a standard bowl / parabola shape.
            top_width: np.float32 = max(
                np.sqrt(water_depth) * width_over_sqrt_bankfull_depth,
                np.float32(1e-3),
            )
        else:
            # General curved shape: the channel gets wider as the water gets deeper.
            depth_ratio: np.float32 = max(water_depth, np.float32(0.0)) / max(
                bankfull_depth_m, np.float32(1e-4)
            )
            top_width = max(
                bankfull_width_m * (depth_ratio**shape_exponent),
                np.float32(1e-3),
            )
        # Flow area under the curved channel bed.
        area: np.float32 = top_width * water_depth * inverse_shape_exponent_plus_one
        # Length of the river bed touching water (wetted perimeter).
        wetted_perimeter: np.float32 = (
            top_width + np.float32(8.0 / 3.0) * (water_depth * water_depth) / top_width
        )
    elif effective_depth_m <= levee_depth_m:
        # Water is above bankfull but confined between levees.
        # Top width remains bankfull width; wetted perimeter increases along levee walls,
        # allowing hydraulic radius R = A / P to grow smoothly and conveyance to increase.
        embanked_depth: np.float32 = effective_depth_m - bankfull_depth_m
        area = bankfull_area_m2 + bankfull_width_m * embanked_depth
        top_width = bankfull_width_m
        wetted_perimeter = bankfull_perimeter_m + np.float32(2.0) * embanked_depth
    else:
        # Water has risen above the levee crest and spilled onto the floodplain.
        delta_h_levee: np.float32 = levee_depth_m - bankfull_depth_m
        levee_area: np.float32 = bankfull_area_m2 + bankfull_width_m * delta_h_levee
        levee_perimeter: np.float32 = (
            bankfull_perimeter_m + np.float32(2.0) * delta_h_levee
        )
        floodplain_depth: np.float32 = max(
            effective_depth_m - levee_depth_m, np.float32(0.0)
        )

        # The channel part is the leveed river channel plus the column of water
        # flowing directly above it. The column has no walls: its sides are water.
        area = levee_area + bankfull_width_m * floodplain_depth
        top_width = bankfull_width_m
        wetted_perimeter = levee_perimeter

    return area, top_width, wetted_perimeter


# Bankfull width from the upstream area, W = a A^b (W in m, A in km2): the nationwide
# regression for the United States, drainage areas of 0.2 to 155,000 km2 (Bieger et
# al., 2015, doi:10.1111/jawr.12282).
BANKFULL_WIDTH_FROM_AREA_COEFFICIENT: np.float32 = np.float32(2.70)
BANKFULL_WIDTH_FROM_AREA_EXPONENT: np.float32 = np.float32(0.352)


def bankfull_width_from_upstream_area(upstream_area_km2: ArrayFloat32) -> ArrayFloat32:
    """First estimate of the bankfull channel width from the upstream area.

    W = 2.70 A^0.352 (Bieger et al., 2015, nationwide curve for the United States).
    The upstream area is a weak predictor of the width: widths scatter by a factor of
    about 1.7, and regional curves give 0.55-3.0 times this width for 100-10,000 km2.
    The bankfull discharge predicts the width better (Bieger et al., 2015). The model
    therefore uses this relation only in the first spinup year, before a bankfull
    discharge has been simulated, after which the width follows from the discharge;
    and only where no width was observed.

    Args:
        upstream_area_km2: Upstream area (km2).

    Returns:
        Bankfull channel width (m).
    """
    return (
        BANKFULL_WIDTH_FROM_AREA_COEFFICIENT
        * np.maximum(upstream_area_km2, np.float32(0.0))
        ** BANKFULL_WIDTH_FROM_AREA_EXPONENT
    ).astype(np.float32)


# Discharge regression of measured rivers (Bjerklie et al., 2003, eq. 17):
# Q = 7.22 W^1.02 Y^1.74 S^0.35, with Q in m3/s, top width W and mean depth Y in m and
# slope S in m/m. Fitted on in-bank flows in mostly straight single-thread reaches, for
# slopes 7e-7 to 0.04, widths 2.9 to 2,290 m and mean depths 0.18 to 48 m.
BJERKLIE_DISCHARGE_COEFFICIENT: float = 7.22
BJERKLIE_WIDTH_EXPONENT: float = 1.02
BJERKLIE_DEPTH_EXPONENT: float = 1.74
BJERKLIE_SLOPE_EXPONENT: float = 0.35


def channel_mannings_n(
    slope_m_per_m: ArrayFloat32,
    mean_depth_m: ArrayFloat32 | np.float32,
    width_m: ArrayFloat32,
) -> ArrayFloat32:
    """Channel Manning's n from the slope, mean depth and width of the channel.

    From the discharge relation of Bjerklie et al. (2003),
    Q = 7.22 W^1.02 Y^1.74 S^0.35, written as Manning's n for a wide channel:

        n = W^(1 - 1.02) Y^(5/3 - 1.74) S^(1/2 - 0.35) / 7.22.

    Args:
        slope_m_per_m: Slope of the channel or its water surface (m/m), positive.
        mean_depth_m: Mean depth of the flow (m), positive; the bankfull mean depth
            for the roughness of a channel.
        width_m: Top width of the flow (m), positive.

    Returns:
        Channel Manning's n (s/m^(1/3)).
    """
    return (
        np.asarray(width_m, dtype=np.float32)
        ** np.float32(1.0 - BJERKLIE_WIDTH_EXPONENT)
        * np.asarray(mean_depth_m, dtype=np.float32)
        ** np.float32(5.0 / 3.0 - BJERKLIE_DEPTH_EXPONENT)
        * np.asarray(slope_m_per_m, dtype=np.float32)
        ** np.float32(0.5 - BJERKLIE_SLOPE_EXPONENT)
        / np.float32(BJERKLIE_DISCHARGE_COEFFICIENT)
    ).astype(np.float32)


def normal_channel_depth_m(
    discharge_m3_s: ArrayFloat32,
    width_m: ArrayFloat32,
    slope_m_per_m: ArrayFloat32,
    manning_n: ArrayFloat32,
    shape_exponent: np.float32,
    min_depth_m: np.float32,
) -> ArrayFloat32:
    """Centre depth of a channel that carries a discharge in uniform flow.

    The channel is sized below a known water level (the bank top for the bankfull
    discharge, the river surface for the median discharge), so the water-surface slope
    is the slope of that level and the friction slope equals it: Manning for a wide
    channel gives the mean depth h_mean = (n Q / (W sqrt(S)))^0.6. For a power-law
    cross-section W(y) = W_bf (y / h)^r the centre depth is (r + 1) h_mean.

    Args:
        discharge_m3_s: Discharge the channel carries (m3/s).
        width_m: Channel top width (m).
        slope_m_per_m: Slope of the water surface (m/m), strictly positive.
        manning_n: Manning roughness (s/m^(1/3)).
        shape_exponent: Cross-section shape exponent r (0.5 for a parabola).
        min_depth_m: Smallest channel depth (m).

    Returns:
        Channel centre depth (m).
    """
    mean_depth_m: ArrayFloat32 = (
        manning_n
        * np.maximum(discharge_m3_s, np.float32(0.0))
        / (width_m * np.sqrt(slope_m_per_m))
    ) ** np.float32(0.6)
    return np.maximum(
        (shape_exponent + np.float32(1.0)) * mean_depth_m, min_depth_m
    ).astype(np.float32)


def bankfull_mean_depth_for_roughness(
    slope_m_per_m: ArrayFloat32,
    discharge_m3_s: ArrayFloat32,
    river_width_m: ArrayFloat32,
) -> ArrayFloat32:
    """Mean depth of a channel that carries a discharge, from the roughness regression.

    Solves the regression of Bjerklie et al. (2003) behind channel_mannings_n,
    Q = 7.22 W^1.02 Y^1.74 S^0.35, for the mean depth:
    Y = (Q / (7.22 W^1.02 S^0.35))^(1 / 1.74). The roughness of a channel follows from
    this depth (channel_mannings_n); with that roughness Manning gives the same depth.

    Args:
        slope_m_per_m: Slope of the channel or its water surface (m/m), positive.
        discharge_m3_s: Discharge that fills the channel to the banks (m3/s).
        river_width_m: Bankfull channel width (m), positive.

    Returns:
        Mean flow depth (m).
    """
    return (
        (
            np.maximum(discharge_m3_s, np.float32(0.0))
            / (
                np.float32(BJERKLIE_DISCHARGE_COEFFICIENT)
                * river_width_m ** np.float32(BJERKLIE_WIDTH_EXPONENT)
                * slope_m_per_m ** np.float32(BJERKLIE_SLOPE_EXPONENT)
            )
        )
        ** np.float32(1.0 / BJERKLIE_DEPTH_EXPONENT)
    ).astype(np.float32)


def get_lake_outlet_width(
    outflow_cell: ArrayInt32,
    downstream_cell: ArrayInt32,
    is_river_cell: ArrayBool,
    river_top_width_m: ArrayFloat32,
    average_discharge_m3_s: ArrayFloat32,
    width_alpha: float,
    width_beta: float,
) -> ArrayFloat32:
    """Width of the channel that controls a lake outlet.

    The outflow cell of a lake is itself a waterbody cell and has no channel of its
    own. The outlet weir is therefore given the width of the river channel directly
    downstream of the outflow cell. Where there is no such river cell (outlet at the
    domain boundary or draining into another waterbody or onto land), the width
    follows from the lake's average discharge with the downstream hydraulic geometry
    relation W = alpha * Q^beta that is also used for unobserved river widths.

    Args:
        outflow_cell: Grid cell index of the outflow cell per waterbody.
        downstream_cell: Grid cell index downstream of each grid cell (-1 or the
            cell itself for pits).
        is_river_cell: Whether a grid cell is a river channel cell outside waterbodies.
        river_top_width_m: Bankfull top width of the river channel per grid cell (m).
        average_discharge_m3_s: Long-term average outflow per waterbody (m3/s).
        width_alpha: Coefficient of the width-discharge power law.
        width_beta: Exponent of the width-discharge power law.

    Returns:
        Outlet width per waterbody (m).
    """
    downstream: ArrayInt32 = downstream_cell[outflow_cell]
    has_downstream_river: ArrayBool = (
        (downstream >= 0)
        & (downstream != outflow_cell)
        & is_river_cell[np.maximum(downstream, 0)]
    )
    width_from_discharge: ArrayFloat32 = np.float32(width_alpha) * np.maximum(
        average_discharge_m3_s, np.float32(0.0)
    ).astype(np.float32) ** np.float32(width_beta)
    return np.where(
        has_downstream_river,
        river_top_width_m[np.maximum(downstream, 0)],
        width_from_discharge,
    ).astype(np.float32)


def get_lake_factor(
    river_width: ArrayFloat32,
    overflow_coefficient_mu: np.float32 = np.float32(0.612),
    lake_a_factor: np.float32 = np.float32(1.0),
    reference_depth_m: np.float32 = np.float32(1.0),
) -> ArrayFloat32:
    """Calculates the parabolic weir rating discharge multiplier for lake outlets.

    For a parabolic weir notch with equation z = c * x^2, the notch curvature is
    c = 4 * h_ref / b_w^2, where b_w is the outlet river width at reference depth h_ref.
    The discharge formula is Q = mu * sqrt(g / c) * h^2 = lake_factor * h^2.

    References:
        http://rcswww.urz.tu-dresden.de/~daigner/pdf/ueberf.pdf

    Args:
        river_width: Width of the outlet river (meters).
        overflow_coefficient_mu: Weir discharge coefficient (dimensionless, 0.612 for parabola).
        lake_a_factor: Calibration multiplier factor for lake outflow (dimensionless).
        reference_depth_m: Reference flow depth for parabolic notch curvature (meters).

    Returns:
        A lake-specific constant factor used in the parabolic lake outflow equations (m/s).
    """
    gravity: np.float32 = np.float32(9.80665)
    # Parabolic weir rating: Q = mu * (W / 2) * sqrt(g / h_ref) * h^2
    return (
        lake_a_factor
        * overflow_coefficient_mu
        * (river_width * np.float32(0.5))
        * np.sqrt(gravity / reference_depth_m)
    )


def estimate_outflow_height(
    lake_capacity: ArrayFloat64,
    lake_factor: ArrayFloat32,
    lake_area: ArrayFloat32,
    avg_outflow: ArrayFloat32,
) -> ArrayFloat32:
    """Estimates the weir sill height of a lake above bottom from capacity, area, and average outflow.

    Args:
        lake_capacity: Capacity of the lake (m3).
        lake_factor: Parabolic weir discharge rating factor (m/s).
        lake_area: Surface area of the lake (m2).
        avg_outflow: Long-term average outflow discharge (m3/s).

    Returns:
        Weir sill outflow height above the lake bottom (meters).
    """
    # Head above the weir needed to pass average outflow: Q = factor * h^2
    height_above_outflow: ArrayFloat32 = np.sqrt(avg_outflow / lake_factor).astype(
        np.float32
    )
    lake_height_when_full: ArrayFloat32 = (lake_capacity / lake_area).astype(np.float32)

    # Place weir crest so lake sits at average capacity under average flow
    outflow_height: ArrayFloat32 = np.maximum(
        lake_height_when_full - height_above_outflow, np.float32(0.0)
    )
    return outflow_height
