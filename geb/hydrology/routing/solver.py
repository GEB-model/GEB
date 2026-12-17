"""Local inertial momentum solver for 1D shallow water channel routing.

Solves the 1D de Saint-Venant momentum equation simplified by neglecting the advective
acceleration term (Bates et al. 2010).
"""

import numpy as np
from numba import njit

from geb.geb_types import (
    ArrayFloat32,
    ArrayFloat64,
    TwoDArrayFloat32,
)
from geb.hydrology.routing.geometry import (
    GEOM_IN_BANKFULL_AREA,
    GEOM_IN_BANKFULL_DEPTH,
    GEOM_IN_BANKFULL_PERIMETER,
    GEOM_IN_FLOODPLAIN_ROUGHNESS_RATIO,
    GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M,
    GEOM_IN_INVERSE_SHAPE_EXPONENT_PLUS_ONE,
    GEOM_IN_LEVEE_DEPTH,
    GEOM_IN_MANNING_N_SQUARED,
    GEOM_IN_RIVER_WIDTH,
    GEOM_IN_SHAPE_EXPONENT,
    GEOM_IN_WIDTH_OVER_SQRT_BANKFULL_DEPTH,
    compute_cross_section_from_depth,
    compute_floodplain_flow_section,
)
from geb.numba_config import NUMBA_CACHE

__all__ = [
    "Q_POW_0_6_UPPER_BY_EXPONENT",
    "as_unsigned_index",
    "evaluate_discharge_pow_0_6",
    "float32_exponent_bits",
    "evaluate_hydraulic_radius_pow_4_3",
    "solve_inertial_momentum",
]

R_LUT_SIZE: int = 1024
R_LUT_MAX: np.float32 = np.float32(30.0)
_U_MAX: np.float32 = np.float32(np.sqrt(30.0))
_INV_DU: np.float32 = np.float32((R_LUT_SIZE - 1) / _U_MAX)

# Precomputed global lookup table for Rh^(4/3) using u = sqrt(Rh).
# Table size is 1024 float32 entries = exactly 4 KB, fitting entirely in CPU L1 data cache.
_U_GRID: ArrayFloat32 = np.linspace(0.0, _U_MAX, R_LUT_SIZE, dtype=np.float32)
R_POW_4_3_TABLE: ArrayFloat32 = (_U_GRID ** np.float32(8.0 / 3.0)).astype(np.float32)

# Precomputed global lookup table for Q^(0.6) using fourth-root scaling u = sqrt(sqrt(Q)).
# Table size is 1024 float32 entries = exactly 4 KB, fitting entirely in CPU L1 data cache.
# Fourth-root scaling provides < 0.38% relative error across 0.001 to 100,000 m³/s.
Q_LUT_SIZE: int = 1024
Q_LUT_MAX: np.float32 = np.float32(100_000.0)
_U_Q_MAX: np.float32 = np.float32(100_000.0**0.25)
_INV_DU_Q: np.float32 = np.float32((Q_LUT_SIZE - 1) / _U_Q_MAX)
_U_GRID_Q: ArrayFloat32 = np.linspace(0.0, _U_Q_MAX, Q_LUT_SIZE, dtype=np.float32)
Q_POW_0_6_TABLE: ArrayFloat32 = (_U_GRID_Q ** np.float32(2.4)).astype(np.float32)


@njit(inline="always", cache=NUMBA_CACHE)
def as_unsigned_index(index: int) -> np.uintp:
    """Returns an index that is known to be zero or positive as an unsigned integer.

    numba adds code for negative (wraparound) indexing to every subscript with a signed
    integer; with an unsigned index it leaves it out. In the hot routing loops that saves
    a few percent of the substep loop. Use it only for subscripts: arithmetic that mixes
    unsigned and signed integers gives float64 in numba.

    Args:
        index: Array index (>= 0).

    Returns:
        The same index as an unsigned integer.
    """
    return np.uintp(index)


@njit(inline="always", cache=NUMBA_CACHE)
def evaluate_discharge_pow_0_6(discharge: np.float32) -> np.float32:
    """Evaluates Q^(0.6) via fourth-root scaled lookup table with linear interpolation.

    Uses substitution u = sqrt(sqrt(Q)) and Q^(0.6) = u^(2.4). The table spans [0, 100000.0] m³/s
    with 1024 entries (4 KB), fitting entirely inside the CPU L1 data cache.

    Args:
        discharge: Flow rate or discharge magnitude (m³/s).

    Returns:
        Approximation of discharge^(0.6) ((m³/s)^0.6).
    """
    if discharge <= np.float32(0.0):
        return np.float32(0.0)
    u: np.float32 = np.sqrt(np.sqrt(discharge))
    scaled: np.float32 = min(u * _INV_DU_Q, np.float32(Q_LUT_SIZE - 1))
    idx: int = min(int(scaled), Q_LUT_SIZE - 2)
    frac: np.float32 = scaled - np.float32(idx)
    return Q_POW_0_6_TABLE[idx] + frac * (
        Q_POW_0_6_TABLE[idx + 1] - Q_POW_0_6_TABLE[idx]
    )


@njit(inline="always", cache=NUMBA_CACHE)
def float32_exponent_bits(value: np.float32) -> int:
    """Returns the exponent field of a float32 (0 to 255).

    A positive finite value v with field e lies in [2^(e - 127), 2^(e - 126));
    subnormal values have field 0, infinity and NaN have field 255.

    Args:
        value: The float32 value.

    Returns:
        The eight exponent bits as an integer.
    """
    return int((np.float32(value).view(np.int32) >> 23) & 255)


def _discharge_pow_0_6_upper_by_exponent() -> ArrayFloat32:
    """Builds an upper bound of evaluate_discharge_pow_0_6 per float32 exponent field.

    The table lookup does not decrease with the discharge (up to one rounding step
    where the interpolation changes segment), so its value at the next power of two,
    2^(e - 126), bounds it for all discharges with exponent field e. The factor
    1.00001 covers the rounding. Fields whose next power of two is not finite get
    infinity.

    Returns:
        Upper bound of discharge^0.6 for each of the 256 exponent fields.
    """
    upper: ArrayFloat32 = np.full(256, np.inf, dtype=np.float32)
    for exponent_bits in range(254):
        next_power_of_two: np.float32 = np.ldexp(np.float32(1.0), exponent_bits - 126)
        table_value: np.float32 = evaluate_discharge_pow_0_6.py_func(next_power_of_two)  # ty:ignore[invalid-argument-type, too-many-positional-arguments]
        upper[exponent_bits] = table_value * np.float32(1.00001)
    return upper


# Upper bound of evaluate_discharge_pow_0_6 by the exponent field of the discharge
# (float32_exponent_bits): decides without the table lookup and its two square roots
# that a reach cannot limit the time step (see _reach_cfl_dt_if_below).
Q_POW_0_6_UPPER_BY_EXPONENT: ArrayFloat32 = _discharge_pow_0_6_upper_by_exponent()


@njit(inline="always", cache=NUMBA_CACHE)
def evaluate_hydraulic_radius_pow_4_3(hydraulic_radius: np.float32) -> np.float32:
    """Evaluates Rh^(4/3) via square-root scaled lookup table with linear interpolation.

    Uses substitution u = sqrt(Rh) and Rh^(4/3) = u^(8/3). The table spans [0, 30.0] meters
    with 1024 entries (4 KB), fitting entirely inside the CPU L1 data cache.

    Args:
        hydraulic_radius: Hydraulic radius of the river reach (meters).

    Returns:
        Approximation of hydraulic_radius^(4/3) (m^(4/3)).
    """
    u: np.float32 = np.sqrt(hydraulic_radius)
    scaled: np.float32 = min(u * _INV_DU, np.float32(R_LUT_SIZE - 1))
    idx: int = min(int(scaled), R_LUT_SIZE - 2)
    frac: np.float32 = scaled - np.float32(idx)
    return R_POW_4_3_TABLE[idx] + frac * (
        R_POW_4_3_TABLE[idx + 1] - R_POW_4_3_TABLE[idx]
    )


@njit(inline="always", cache=NUMBA_CACHE)
def solve_inertial_momentum(
    reach_idx: int,
    effective_depth: np.float32,
    water_slope: np.float32,
    curr_discharge: np.float32,
    min_wet_depth_m: np.float32,
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
    g_dt_substep: np.float32,
    sqrt_gravity: np.float32,
    can_reverse: bool,
    river_storage_m3_inertial: ArrayFloat64,
    inv_dt_substep: np.float32,
) -> np.float32:
    """Evaluates the 1D local inertial momentum equation for a single reach interface.

    Solves the momentum equation neglecting advective acceleration:

        dQ/dt + g * A * dz/dx + (g * n^2 * |Q| * Q) / (R^(4/3) * A) = 0

    Discretized semi-implicitly in friction (Bates et al. 2010):

        Q^{t+dt} = (Q^t - g * dt * A * dz/dx) / (1 + g * dt * n^2 * |Q^t| / (A * R^(4/3)))

    Above the banks (or the levee crest) the section is divided in the channel and the
    floodplain, each with its own area, hydraulic radius and roughness (divided channel
    method; Chow, 1959). The conveyances add up, K = A_c R_c^(2/3) / n_c + A_f R_f^(2/3) / n_f,
    and the friction term becomes g * A * |Q| * Q / K^2 with A = A_c + A_f. The floodplain
    part is that of the width profile: the dead storage of depressions behind sills is
    in the storage and the stage but does not carry the flow.

    Args:
        reach_idx: Reach index within local inertial domain.
        effective_depth: Flow depth at the interface between reaches (meters).
        water_slope: Longitudinal water surface slope dz/dx = (z_ds - z_us) / dx (dimensionless).
        curr_discharge: Instantaneous discharge at start of substep Q^t (m³/s).
        min_wet_depth_m: Minimum depth threshold below which reach is treated as dry (meters).
        geom_inbank: Compact 2D in-bank reach geometry table (meters, dimensionless).
        geom_floodplain_areas: Cumulative cross-sectional areas of the width profile at
            the 10 depth levels (m²), without dead storage (geom_floodplain_flow_areas).
        geom_floodplain_widths: Total top widths at the 10 profile depth levels (meters).
        g_dt_substep: Gravitational acceleration times substep dt: g * dt (m/s).
        sqrt_gravity: Square root of gravitational acceleration sqrt(g) (m^(1/2)/s).
        can_reverse: Whether adverse-slope reverse flow is permitted.
        river_storage_m3_inertial: Upstream reach storage volume array (m³).
        inv_dt_substep: Reciprocal of substep timestep duration 1 / dt (1/s).

    Returns:
        Discharge Q^{t+dt} at end of substep (m³/s).
    """
    r: np.uintp = as_unsigned_index(reach_idx)
    if effective_depth < min_wet_depth_m:
        return np.float32(0.0)

    bankfull_depth_m: np.float32 = geom_inbank[r, GEOM_IN_BANKFULL_DEPTH]
    levee_depth_m: np.float32 = geom_inbank[r, GEOM_IN_LEVEE_DEPTH]
    inv_shape_exponent_plus_one: np.float32 = geom_inbank[
        r, GEOM_IN_INVERSE_SHAPE_EXPONENT_PLUS_ONE
    ]
    shape_exponent: np.float32 = geom_inbank[r, GEOM_IN_SHAPE_EXPONENT]
    bankfull_area: np.float32 = geom_inbank[r, GEOM_IN_BANKFULL_AREA]
    bankfull_width_m: np.float32 = geom_inbank[r, GEOM_IN_RIVER_WIDTH]
    bankfull_perimeter_m: np.float32 = geom_inbank[r, GEOM_IN_BANKFULL_PERIMETER]

    (
        cross_sectional_area,
        interface_top_width,
        interface_p_wetted,
    ) = compute_cross_section_from_depth(
        effective_depth_m=effective_depth,
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        bankfull_depth_m=bankfull_depth_m,
        inverse_shape_exponent_plus_one=inv_shape_exponent_plus_one,
        bankfull_area_m2=bankfull_area,
        bankfull_perimeter_m=bankfull_perimeter_m,
        width_over_sqrt_bankfull_depth=geom_inbank[
            r, GEOM_IN_WIDTH_OVER_SQRT_BANKFULL_DEPTH
        ],
        levee_depth_m=levee_depth_m,
    )

    # Semi-implicit Manning friction term: A * R^(4/3) = A * (A / P)^(4/3)
    hydraulic_radius: np.float32 = cross_sectional_area / max(
        interface_p_wetted, np.float32(1e-6)
    )
    rh_pow_4_3: np.float32 = evaluate_hydraulic_radius_pow_4_3(hydraulic_radius)
    friction_denom_term: np.float32 = max(
        cross_sectional_area * rh_pow_4_3,
        np.float32(1e-12),
    )
    # Critical discharge of the channel part: sqrt(g) * A * sqrt(A / W)
    critical_discharge: np.float32 = (
        sqrt_gravity
        * cross_sectional_area
        * np.sqrt(cross_sectional_area / max(interface_top_width, np.float32(1e-3)))
    )

    # Flow over the floodplain, next to the channel (divided channel method)
    floodplain_area, floodplain_perimeter = compute_floodplain_flow_section(
        effective_depth_m=effective_depth,
        bankfull_depth_m=bankfull_depth_m,
        levee_depth_m=levee_depth_m,
        bankfull_width_m=bankfull_width_m,
        floodplain_areas=geom_floodplain_areas,
        floodplain_widths=geom_floodplain_widths,
        row=r,
        side_slope_z=geom_inbank[r, GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M],
    )
    if floodplain_area > np.float32(0.0):
        floodplain_radius: np.float32 = floodplain_area / floodplain_perimeter
        # conveyance times the Manning n of the channel: A_c R_c^(2/3) + (n_c / n_f) A_f R_f^(2/3)
        conveyance: np.float32 = cross_sectional_area * np.sqrt(
            rh_pow_4_3
        ) + geom_inbank[
            r, GEOM_IN_FLOODPLAIN_ROUGHNESS_RATIO
        ] * floodplain_area * np.sqrt(
            evaluate_hydraulic_radius_pow_4_3(floodplain_radius)
        )
        critical_discharge += (
            sqrt_gravity * floodplain_area * np.sqrt(floodplain_radius)
        )
        cross_sectional_area += floodplain_area
        friction_denom_term = max(
            conveyance * conveyance / cross_sectional_area, np.float32(1e-12)
        )
    gravity_dt_manning_n_sq: np.float32 = (
        g_dt_substep * geom_inbank[r, GEOM_IN_MANNING_N_SQUARED]
    )
    friction_factor: np.float32 = np.float32(1.0) + (
        gravity_dt_manning_n_sq * abs(curr_discharge) / friction_denom_term
    )
    computed_discharge: np.float32 = (
        curr_discharge - g_dt_substep * cross_sectional_area * water_slope
    ) / friction_factor

    # Critical flow limiter (Froude <= 1, for the channel and the floodplain each)
    # prevents supercritical runaway over steep drops

    # downward flow
    if computed_discharge >= np.float32(0.0):
        # Cap outflow to 95% of available upstream volume to prevent over-draining in one substep
        available_storage_m3: float = max(river_storage_m3_inertial[r], 0.0)
        max_drain_rate: np.float32 = (
            np.float32(0.95) * np.float32(available_storage_m3) * inv_dt_substep
        )
        return min(computed_discharge, critical_discharge, max_drain_rate)

    else:  # upward flow
        # if flow cannot reverse, flow is 0 when there is upward flow
        if not can_reverse:
            return np.float32(0.0)

        # otherwise limit by critical discharge, which is now negative (as flow is upward)
        return max(computed_discharge, -critical_discharge)
