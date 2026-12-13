"""Substepping kernel for 1D local inertial dynamic river routing.

Solves the de Saint-Venant momentum and continuity equations using an adaptive
substepping scheme with analytical cross-sectional channel and floodplain geometry.
"""

from typing import NamedTuple

import numpy as np
from numba import njit, prange

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    ArrayInt64,
    TwoDArrayFloat32,
    TwoDArrayInt32,
)
from geb.numba_config import NUMBA_CACHE
from geb.numba_team import (
    TEAM_PAD,
    TeamPinning,
    barrier_wait,
    check_team_size,
    cycle_counter,
    new_barrier,
    pin_team_thread,
    raise_if_aborted,
    rebalance_ranges,
    restore_team_affinity,
    team_pinning,
    team_range,
    unpin_team_thread,
)

from .geometry import (
    GEOM_CFL_CONSTANT,
    GEOM_CFL_MANNING_COEFFICIENT,
    GEOM_IN_BANKFULL_DEPTH,
    GEOM_IN_BANKFULL_VOLUME,
    GEOM_IN_BED_ELEVATION,
    GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M,
    GEOM_IN_INTERFACE_BED_ELEVATION_MAX,
    GEOM_IN_INVERSE_INTERFACE_LENGTH,
    GEOM_IN_INVERSE_LENGTH,
    GEOM_IN_INVERSE_SHAPE_EXPONENT_PLUS_ONE,
    GEOM_IN_LEVEE_DEPTH,
    GEOM_IN_RIVER_WIDTH,
    GEOM_IN_SHAPE_EXPONENT,
    GEOM_IN_STAGE_VOLUME_COEFFICIENT,
    InertialGeometry,
    compute_overbank_area_from_depth,
    compute_overbank_depth_and_top_width,
    compute_top_width_from_depth,
    compute_top_width_from_overbank_depth,
)
from .solver import (
    Q_POW_0_6_UPPER_BY_EXPONENT,
    as_unsigned_index,
    evaluate_discharge_pow_0_6,
    float32_exponent_bits,
    solve_inertial_momentum,
)
from .topology import (
    BOUNDARY_INTERNAL,
    BOUNDARY_LAKE,
    BOUNDARY_OCEAN,
    BOUNDARY_PIT,
    InertialTopology,
    KinematicTopology,
    RetentionCoupling,
    TeamRanges,
    TeamSchedule,
    WaterbodyCoupling,
    compute_retention_routing,
)

__all__ = [
    "INERTIAL_PARALLEL_THRESHOLD",
    "RoutingStepDiagnostics",
    "SubstepBuffers",
    "_compute_reach_stage_and_cfl_depth",
    "_compute_reach_stage_from_vol",
    "_compute_stage_from_storage_inertial",
    "_evaluate_reach_cfl_dt",
    "_evaluate_reach_cfl_dt_from_depth",
    "_gather_inputs",
    "_reach_cfl_dt_if_below",
    "_compute_inertial_substeps_cfl_parallel",
    "_compute_inertial_substeps_cfl_serial",
    "_scatter_outputs",
    "compute_inertial_substeps_cfl",
    "run_inertial_substeps",
]

# Number of reaches from which the CFL estimate runs in parallel and the substeps on
# a team of LocalInertial._n_threads threads (below: serial CFL, a team of one thread)
INERTIAL_PARALLEL_THRESHOLD: int = 1250


class RoutingStepDiagnostics(NamedTuple):
    """Encapsulates numerical stability and CFL limiting diagnostics from a routing step.

    Attributes:
        num_inertial_substeps: Total number of sub-timesteps executed.
        limiting_reach_idx: Reach index requiring the smallest stable timestep (-1 if none).
        min_stable_timestep_s: Minimum stable timestep duration across all reaches (seconds).
        h_vol: Hydraulic depth from stored channel volume in limiting reach (meters).
        h_flow: Hydraulic depth estimated from oncoming flow in limiting reach (meters).
        h_gov: Governing hydraulic depth in limiting reach (meters).
        celerity: Shallow-water wave celerity in limiting reach (m/s).
        limiting_flow: Characteristic peak flow rate through limiting reach (m³/s).
        limiting_storage: Stored volume in limiting reach (m³).
    """

    num_inertial_substeps: int
    limiting_reach_idx: int
    min_stable_timestep_s: np.float32
    h_vol: np.float32
    h_flow: np.float32
    h_gov: np.float32
    celerity: np.float32
    limiting_flow: np.float32
    limiting_storage: np.float32


class SubstepBuffers(NamedTuple):
    """Encapsulates pre-allocated scratch workspace arrays for adaptive inertial substepping.

    Attributes:
        stage_buf: Unified water surface elevation buffer for reaches and lakes (meters).
        min_dt_buf: Scratch buffer for adaptive CFL timestep duration per reach (seconds).
        flow_magnitude_buf: Scratch of the continuity phase of a substep: flow of the CFL
            condition per reach (m³/s).
        hydraulic_depth_buf: Scratch of the continuity phase of a substep: hydraulic
            depth of the CFL condition per reach (meters).
        wb_release_volume_substep: Buffer for substep waterbody release volume per reach (m³).
        total_flow_rate_buf: Workspace buffer storing peak flow rate magnitude per reach (m³/s).
        discharge_vol_sum_inertial: Accumulator buffer integrating reach volumetric outflow (m³).
        retention_inflow_limit_sub_buf: Substep maximum intake diversion capacity buffer (m³).
        retention_max_outflow_limit_sub_buf: Substep maximum release capacity buffer (m³).
        wb_outflow_avail_buf: Buffer holding available outflow volume per waterbody (m³).
        wb_extra_lateral_accum_m3: Accumulator tracking total waterbody release volume transferred (m³).
        terminal_wb_outflow_accum_m3: Single-element accumulator for domain boundary lake outflows (m³).
        substep_discharge_inertial: Dynamic substep discharge state vector (m³/s).
        kinematic_inflow_rate_inertial: Workspace storing upstream kinematic inflow rates (m³/s).
    """

    stage_buf: ArrayFloat32
    min_dt_buf: ArrayFloat32
    flow_magnitude_buf: ArrayFloat32
    hydraulic_depth_buf: ArrayFloat32
    wb_release_volume_substep: ArrayFloat32
    total_flow_rate_buf: ArrayFloat32
    discharge_vol_sum_inertial: ArrayFloat32
    retention_inflow_limit_sub_buf: ArrayFloat64
    retention_max_outflow_limit_sub_buf: ArrayFloat64
    wb_outflow_avail_buf: ArrayFloat64
    wb_extra_lateral_accum_m3: ArrayFloat64
    terminal_wb_outflow_accum_m3: ArrayFloat32
    substep_discharge_inertial: ArrayFloat32 = np.empty(0, dtype=np.float32)
    kinematic_inflow_rate_inertial: ArrayFloat32 = np.empty(0, dtype=np.float32)


@njit(parallel=True, cache=NUMBA_CACHE)
def _gather_inputs(
    sorted_idxs: ArrayInt32,
    q_in: ArrayFloat32,
    storage_in: ArrayFloat64,
    sideflow_in: ArrayFloat32,
    evap_in: ArrayFloat32,
    trans_in: ArrayFloat32,
    q_out: ArrayFloat32,
    storage_out: ArrayFloat64,
    sideflow_out: ArrayFloat32,
    evap_out: ArrayFloat32,
    trans_out: ArrayFloat32,
) -> None:
    """Gathers and permutes multiple routing input arrays into topological order.

    Notes:
        Inverse of `_scatter_outputs`.

    Args:
        sorted_idxs: Precomputed 1D permutation index array.
        q_in: Input discharge array (m³/s).
        storage_in: Input river storage volume array (m³).
        sideflow_in: Input lateral sideflow volume array (m³).
        evap_in: Input potential evaporation volume array (m³).
        trans_in: Input potential transmission loss volume array (m³).
        q_out: Target pre-allocated discharge array (m³/s).
        storage_out: Target pre-allocated river storage array (m³).
        sideflow_out: Target pre-allocated sideflow array (m³).
        evap_out: Target pre-allocated evaporation array (m³).
        trans_out: Target pre-allocated transmission loss array (m³).
    """
    n: int = len(sorted_idxs)
    for i in prange(n):
        idx: int = sorted_idxs[i]
        q_out[i] = q_in[idx]
        storage_out[i] = storage_in[idx]
        sideflow_out[i] = sideflow_in[idx]
        evap_out[i] = evap_in[idx]
        trans_out[i] = trans_in[idx]


@njit(parallel=True, cache=NUMBA_CACHE)
def _scatter_outputs(
    sorted_idxs: ArrayInt32,
    q_perm: ArrayFloat32,
    evap_perm: ArrayFloat32,
    trans_perm: ArrayFloat32,
    over_abs_perm: ArrayFloat32,
    storage_perm: ArrayFloat64,
    q_end_inertial: ArrayFloat32,
    kin_to_inertial: ArrayInt32,
    q_end_kin_to_inertial: ArrayFloat32,
    n_kinematic: int,
    n_inertial: int,
    q_out: ArrayFloat32,
    evap_out: ArrayFloat32,
    trans_out: ArrayFloat32,
    over_abs_out: ArrayFloat32,
    storage_out: ArrayFloat64,
    q_state_out: ArrayFloat32,
) -> None:
    """Scatters permuted routing output arrays back to original geographic order.

    Also writes the momentum state, the discharge at the end of the timestep: for
    inertial reaches the discharge after the last substep, for kinematic reaches that
    drain into an inertial reach their discharge before time-centring, and for all
    other reaches the discharge in q_perm.

    Notes:
        Inverse of `_gather_inputs`.

    Args:
        sorted_idxs: Precomputed 1D permutation index array.
        q_perm: Permuted channel discharge array (m³/s).
        evap_perm: Permuted actual evaporation volume array (m³).
        trans_perm: Permuted actual transmission loss volume array (m³).
        over_abs_perm: Permuted over-abstraction deficit array (m³).
        storage_perm: Permuted river storage volume array (m³).
        q_end_inertial: Discharge of the inertial reaches after the last substep (m³/s).
        kin_to_inertial: Kinematic reaches that drain into an inertial reach (each once).
        q_end_kin_to_inertial: End-of-timestep discharge of those reaches (m³/s).
        n_kinematic: Number of kinematic reaches.
        n_inertial: Number of inertial reaches.
        q_out: Target original-order discharge array (m³/s).
        evap_out: Target original-order actual evaporation array (m³).
        trans_out: Target original-order actual transmission loss array (m³).
        over_abs_out: Target original-order over-abstraction array (m³).
        storage_out: Target original-order river storage array (m³).
        q_state_out: Target original-order end-of-timestep discharge array (m³/s).
    """
    n: int = len(sorted_idxs)
    inertial_start: int = n_kinematic
    inertial_end: int = n_kinematic + n_inertial
    for i in prange(n):
        idx: int = sorted_idxs[i]
        q_out[idx] = q_perm[i]
        evap_out[idx] = evap_perm[i]
        trans_out[idx] = trans_perm[i]
        over_abs_out[idx] = over_abs_perm[i]
        storage_out[idx] = storage_perm[i]
        if inertial_start <= i < inertial_end:
            q_state_out[idx] = q_end_inertial[i - inertial_start]
        else:
            q_state_out[idx] = q_perm[i]
    # q_perm holds the time-centred outflow of these reaches; after the loop above,
    # so that the two writes to an element do not race.
    for j in range(kin_to_inertial.size):
        q_state_out[sorted_idxs[kin_to_inertial[j]]] = q_end_kin_to_inertial[j]


@njit(inline="always", cache=NUMBA_CACHE)
def _compute_reach_stage_and_cfl_depth(
    reach_idx: int,
    volume_m3: np.float32,
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
) -> tuple[np.float32, np.float32]:
    """Computes reach water surface elevation and CFL hydraulic depth in a unified single pass.

    For in-bank power-law channels, hydraulic depth is analytically:
        h_vol = channel_depth_m * (1 / (shape_exponent + 1))
    which eliminates redundant power-law and top-width calculations. For overbank flows,
    the 10-point cross-sectional floodplain profile is evaluated.

    Args:
        reach_idx: Reach index within local inertial domain.
        volume_m3: Reach storage volume (m³).
        geom_inbank: Compact 2D in-bank reach geometry array (meters, dimensionless).
        geom_floodplain_areas: Storage areas at the 10 profile depth levels (m²): the
            integral of the top widths plus the dead storage of depressions behind sills
            (not the flow areas, geom_floodplain_flow_areas).
        geom_floodplain_widths: Precomputed total top widths at 10 fixed profile depth levels (meters).

    Returns:
        A tuple of (water_stage_m, h_volume_m) in meters.
    """
    r = as_unsigned_index(reach_idx)
    bankfull_volume_m3: np.float32 = geom_inbank[r, GEOM_IN_BANKFULL_VOLUME]
    bankfull_depth_m: np.float32 = geom_inbank[r, GEOM_IN_BANKFULL_DEPTH]
    levee_depth_m: np.float32 = geom_inbank[r, GEOM_IN_LEVEE_DEPTH]
    inv_shape_exp_plus_one: np.float32 = geom_inbank[
        r, GEOM_IN_INVERSE_SHAPE_EXPONENT_PLUS_ONE
    ]
    bed_elevation: np.float32 = geom_inbank[r, GEOM_IN_BED_ELEVATION]
    inv_reach_len: np.float32 = geom_inbank[r, GEOM_IN_INVERSE_LENGTH]
    bf_width: np.float32 = geom_inbank[r, GEOM_IN_RIVER_WIDTH]

    delta_h_levee: np.float32 = levee_depth_m - bankfull_depth_m
    levee_volume_m3: np.float32 = bankfull_volume_m3 + (delta_h_levee * bf_width) / max(
        inv_reach_len, np.float32(1e-12)
    )

    if volume_m3 <= bankfull_volume_m3 or bankfull_depth_m <= np.float32(0.0):
        if volume_m3 <= np.float32(0.0):
            return bed_elevation, np.float32(0.0)

        stage_vol_coeff: np.float32 = geom_inbank[r, GEOM_IN_STAGE_VOLUME_COEFFICIENT]
        if stage_vol_coeff == np.float32(0.0) and bankfull_volume_m3 > np.float32(0.0):
            stage_vol_coeff = bankfull_depth_m / (
                bankfull_volume_m3**inv_shape_exp_plus_one
            )
        channel_depth_m: np.float32 = stage_vol_coeff * (
            volume_m3**inv_shape_exp_plus_one
        )
        stage: np.float32 = bed_elevation + channel_depth_m
        h_vol: np.float32 = channel_depth_m * inv_shape_exp_plus_one
        return stage, h_vol

    elif volume_m3 <= levee_volume_m3:
        # Water is above bankfull but confined between levees
        extra_volume: np.float32 = volume_m3 - bankfull_volume_m3
        embanked_depth: np.float32 = (extra_volume * inv_reach_len) / max(
            bf_width, np.float32(1e-3)
        )
        stage = bed_elevation + bankfull_depth_m + embanked_depth
        h_vol = (volume_m3 * inv_reach_len) / max(bf_width, np.float32(1e-3))
        return stage, h_vol

    else:
        # Water exceeds levee crest. The protected floodplain behind the levees lies at
        # natural ground (bankfull level): it first fills up to crest level while the stage
        # stays at the crest, after which river and floodplain rise together.
        fp_slope_m_per_m: np.float32 = geom_inbank[
            r, GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M
        ]
        overbank_area: np.float32 = (volume_m3 - bankfull_volume_m3) * inv_reach_len
        crest_fill_area: np.float32 = compute_overbank_area_from_depth(
            overbank_depth_m=delta_h_levee,
            bankfull_width_m=bf_width,
            floodplain_areas=geom_floodplain_areas,
            floodplain_widths=geom_floodplain_widths,
            row=r,
            side_slope_z=fp_slope_m_per_m,
        )
        if overbank_area <= crest_fill_area:
            stage = bed_elevation + levee_depth_m
            top_width: np.float32 = compute_top_width_from_overbank_depth(
                overbank_depth_m=delta_h_levee,
                bankfull_width_m=bf_width,
                floodplain_widths=geom_floodplain_widths,
                row=r,
                side_slope_z=fp_slope_m_per_m,
            )
        else:
            floodplain_depth, top_width = compute_overbank_depth_and_top_width(
                overbank_area=overbank_area,
                bankfull_width_m=bf_width,
                floodplain_areas=geom_floodplain_areas,
                floodplain_widths=geom_floodplain_widths,
                row=r,
                floodplain_side_slope_m_per_m=fp_slope_m_per_m,
            )
            stage = bed_elevation + bankfull_depth_m + floodplain_depth
        h_vol = (volume_m3 * inv_reach_len) / max(top_width, np.float32(1e-3))
        return stage, h_vol


@njit(inline="always", cache=NUMBA_CACHE)
def _compute_reach_stage_from_vol(
    reach_idx: int,
    volume_m3: np.float32,
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
) -> np.float32:
    """Computes reach water surface elevation from storage volume.

    Args:
        reach_idx: Reach index within local inertial domain.
        volume_m3: Reach storage volume (m³).
        geom_inbank: Compact 2D in-bank reach geometry array (meters, dimensionless).
        geom_floodplain_areas: Storage areas at the 10 profile depth levels (m²): the
            integral of the top widths plus the dead storage of depressions behind sills
            (not the flow areas, geom_floodplain_flow_areas).
        geom_floodplain_widths: Precomputed total top widths at 10 fixed profile depth levels (meters).

    Returns:
        Water surface elevation (meters).
    """
    stage, _ = _compute_reach_stage_and_cfl_depth(
        reach_idx=reach_idx,
        volume_m3=volume_m3,
        geom_inbank=geom_inbank,
        geom_floodplain_areas=geom_floodplain_areas,
        geom_floodplain_widths=geom_floodplain_widths,
    )
    return stage


@njit(cache=NUMBA_CACHE)
def _compute_stage_from_storage_inertial(
    n_inertial: int,
    river_storage_m3_inertial: ArrayFloat64,
    geom_inbank: TwoDArrayFloat32,
    stage_buf: ArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
) -> None:
    """Computes reach water surface elevation directly from storage volumes.

    Args:
        n_inertial: Number of local inertial reaches.
        river_storage_m3_inertial: Storage volume array for inertial reaches (m³).
        geom_inbank: Precomputed in-bank geometry lookup table.
        stage_buf: Target stage buffer storing reach water surface elevations (meters).
        geom_floodplain_areas: Storage areas at the 10 profile depth levels (m²): the
            integral of the top widths plus the dead storage of depressions behind sills
            (not the flow areas, geom_floodplain_flow_areas).
        geom_floodplain_widths: Precomputed total top widths at 10 fixed profile depth levels (meters).
    """
    for reach_idx in prange(n_inertial):
        reach_volume_m3: np.float32 = max(
            np.float32(river_storage_m3_inertial[reach_idx]), np.float32(0.0)
        )
        stage_buf[reach_idx] = _compute_reach_stage_from_vol(
            reach_idx,
            reach_volume_m3,
            geom_inbank,
            geom_floodplain_areas,
            geom_floodplain_widths,
        )


@njit(inline="always", cache=NUMBA_CACHE)
def _compute_reach_cfl_depths(
    reach_idx: int,
    total_flow_rate: np.float32,
    current_volume_m3: float,
    geom_inbank: TwoDArrayFloat32,
    geom_cfl: TwoDArrayFloat32,
    gravity_acceleration: np.float32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
) -> tuple[np.float32, np.float32, np.float32, np.float32]:
    """Calculates hydraulic depth components and wave celerity for CFL stability evaluation.

    Args:
        reach_idx: Local inertial reach index.
        total_flow_rate: Peak flow rate through reach (m³/s).
        current_volume_m3: Current river storage volume (m³).
        geom_inbank: In-bank geometry lookup array.
        geom_cfl: CFL parameter matrix.
        gravity_acceleration: Gravitational acceleration (m/s²).
        geom_floodplain_areas: Storage areas at the 10 profile depth levels (m²): the
            integral of the top widths plus the dead storage of depressions behind sills
            (not the flow areas, geom_floodplain_flow_areas).
        geom_floodplain_widths: Precomputed total top widths at 10 fixed profile depth levels (meters).

    Returns:
        A tuple of (h_volume, h_flow, h_governing, wave_celerity) in meters and m/s.
    """
    h_vol: np.float32 = np.float32(0.0)
    if current_volume_m3 > 0.0:
        _, h_vol = _compute_reach_stage_and_cfl_depth(
            reach_idx=reach_idx,
            volume_m3=np.float32(current_volume_m3),
            geom_inbank=geom_inbank,
            geom_floodplain_areas=geom_floodplain_areas,
            geom_floodplain_widths=geom_floodplain_widths,
        )

    h_flow: np.float32 = np.float32(0.0)
    if total_flow_rate > np.float32(0.0):
        raw_depth_from_flow: np.float32 = geom_cfl[
            reach_idx, GEOM_CFL_MANNING_COEFFICIENT
        ] * (total_flow_rate ** np.float32(0.6))
        bankfull_depth_m: np.float32 = geom_inbank[reach_idx, GEOM_IN_BANKFULL_DEPTH]
        levee_depth_m: np.float32 = geom_inbank[reach_idx, GEOM_IN_LEVEE_DEPTH]
        if raw_depth_from_flow > levee_depth_m and levee_depth_m > np.float32(0.0):
            extra_depth: np.float32 = raw_depth_from_flow - levee_depth_m
            bf_width: np.float32 = geom_inbank[reach_idx, GEOM_IN_RIVER_WIDTH]
            fp_slope_m_per_m: np.float32 = geom_inbank[
                reach_idx, GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M
            ]
            # Floodplain behind the levees lies at natural ground (bankfull level)
            top_width_flow: np.float32 = compute_top_width_from_overbank_depth(
                overbank_depth_m=raw_depth_from_flow - bankfull_depth_m,
                bankfull_width_m=bf_width,
                floodplain_widths=geom_floodplain_widths,
                row=reach_idx,
                side_slope_z=fp_slope_m_per_m,
            )
            width_ratio: np.float32 = bf_width / max(top_width_flow, bf_width)
            h_flow = levee_depth_m + (extra_depth * width_ratio)
        else:
            h_flow = raw_depth_from_flow

    h_gov: np.float32 = max(h_vol, h_flow)
    celerity: np.float32 = np.sqrt(gravity_acceleration * h_gov)
    return h_vol, h_flow, h_gov, celerity


@njit(inline="always", cache=NUMBA_CACHE)
def _evaluate_reach_cfl_dt_from_depth(
    reach_idx: int,
    total_flow_rate: np.float32,
    h_vol: np.float32,
    geom_inbank: TwoDArrayFloat32,
    geom_cfl: TwoDArrayFloat32,
    dt_f32: np.float32,
    geom_floodplain_widths: TwoDArrayFloat32,
) -> np.float32:
    """Calculates Courant-Friedrichs-Lewy (CFL) stable timestep from precomputed volume depth.

    Args:
        reach_idx: Local inertial reach index.
        total_flow_rate: Characteristic incoming or conveyance flow rate (m³/s).
        h_vol: Precomputed hydraulic depth from storage volume (meters).
        geom_inbank: Compact in-bank geometry table.
        geom_cfl: Precomputed CFL stability parameters table.
        dt_f32: Routing macro-timestep duration (seconds).
        geom_floodplain_widths: Precomputed total top widths at 10 fixed profile depth levels (meters).

    Returns:
        Maximum CFL-stable timestep duration for this reach (seconds).
    """
    r = as_unsigned_index(reach_idx)
    if h_vol <= np.float32(0.0) and total_flow_rate <= np.float32(0.0):
        return dt_f32

    h_flow: np.float32 = np.float32(0.0)
    if total_flow_rate > np.float32(0.0):
        raw_depth_from_flow: np.float32 = geom_cfl[
            r, GEOM_CFL_MANNING_COEFFICIENT
        ] * evaluate_discharge_pow_0_6(total_flow_rate)
        bankfull_depth_m: np.float32 = geom_inbank[r, GEOM_IN_BANKFULL_DEPTH]
        levee_depth_m: np.float32 = geom_inbank[r, GEOM_IN_LEVEE_DEPTH]
        if raw_depth_from_flow > levee_depth_m and levee_depth_m > np.float32(0.0):
            extra_depth: np.float32 = raw_depth_from_flow - levee_depth_m
            bf_width: np.float32 = geom_inbank[r, GEOM_IN_RIVER_WIDTH]
            fp_slope_m_per_m: np.float32 = geom_inbank[
                r, GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M
            ]
            # Floodplain behind the levees lies at natural ground (bankfull level)
            top_width_flow: np.float32 = compute_top_width_from_overbank_depth(
                overbank_depth_m=raw_depth_from_flow - bankfull_depth_m,
                bankfull_width_m=bf_width,
                floodplain_widths=geom_floodplain_widths,
                row=r,
                side_slope_z=fp_slope_m_per_m,
            )
            width_ratio: np.float32 = bf_width / max(top_width_flow, bf_width)
            h_flow = levee_depth_m + (extra_depth * width_ratio)
        else:
            h_flow = raw_depth_from_flow

    h_gov: np.float32 = max(h_vol, h_flow)
    if h_gov <= np.float32(0.0):
        return dt_f32

    # Algebraic simplification: (C_cfl * sqrt(g)) / sqrt(g * h_gov) = C_cfl / sqrt(h_gov).
    # Minimum celerity clamp of 1e-3 m/s corresponds to sqrt(h_gov) >= 1e-3 / sqrt(g) = 3.193394e-4 m^(1/2).
    sqrt_h: np.float32 = max(np.sqrt(h_gov), np.float32(3.193394e-4))
    dt_cfl: np.float32 = geom_cfl[r, GEOM_CFL_CONSTANT] / sqrt_h
    return min(dt_cfl, dt_f32)


@njit(inline="always", cache=NUMBA_CACHE)
def _reach_cfl_dt_if_below(
    reach_idx: int,
    total_flow_rate: np.float32,
    h_vol: np.float32,
    geom_inbank: TwoDArrayFloat32,
    geom_cfl: TwoDArrayFloat32,
    dt_f32: np.float32,
    geom_floodplain_widths: TwoDArrayFloat32,
    bound: np.float32,
) -> np.float32:
    """CFL timestep of a reach for a running minimum over the reaches.

    Only the minimum over the reaches is used, and nearly all reaches are far above
    it. This returns bound without the square root, division and table lookup of
    _evaluate_reach_cfl_dt_from_depth when the timestep of the reach is certainly not
    below bound, and the exact timestep otherwise, so a minimum taken with it equals
    the minimum of the exact timesteps.

    The timestep is C / max(sqrt(h), 3.193394e-4), with h the larger of the depth from
    volume and the depth from flow. It is at least bound when
    C² > bound² max(h, 1.02e-7). The depth from flow is at most the Manning
    coefficient times the upper bound of the discharge^0.6 table for the exponent of
    the flow (Q_POW_0_6_UPPER_BY_EXPONENT); the levee correction only lowers it. The
    factor 1.00002 is far above the rounding of both sides (about 3e-7). Values for
    which the comparison says nothing (NaN, a non-positive constant or coefficient, a
    bound near zero) take the exact path.

    Args:
        reach_idx: Local inertial reach index.
        total_flow_rate: Characteristic incoming or conveyance flow rate (m³/s).
        h_vol: Precomputed hydraulic depth from storage volume (meters).
        geom_inbank: Compact in-bank geometry table.
        geom_cfl: Precomputed CFL stability parameters table.
        dt_f32: Routing macro-timestep duration (seconds).
        geom_floodplain_widths: Precomputed total top widths at 10 fixed profile depth levels (meters).
        bound: Running minimum of the timestep (seconds), at most dt_f32.

    Returns:
        bound when the CFL-stable timestep of the reach is not below it, otherwise
        that timestep (seconds).
    """
    r = as_unsigned_index(reach_idx)
    cfl_constant: np.float32 = geom_cfl[r, GEOM_CFL_CONSTANT]
    if cfl_constant > np.float32(0.0) and bound > np.float32(1e-3):
        h_upper: np.float32 = h_vol
        if total_flow_rate > np.float32(0.0):
            manning_coefficient: np.float32 = geom_cfl[r, GEOM_CFL_MANNING_COEFFICIENT]
            if manning_coefficient >= np.float32(0.0):
                h_flow_upper: np.float32 = (
                    manning_coefficient
                    * Q_POW_0_6_UPPER_BY_EXPONENT[
                        float32_exponent_bits(total_flow_rate)
                    ]
                )
                if not h_flow_upper <= h_upper:
                    h_upper = h_flow_upper
            else:
                h_upper = np.float32(np.inf)
        if cfl_constant * cfl_constant > (bound * bound) * (
            max(h_upper, np.float32(1.02e-7)) * np.float32(1.00002)
        ):
            return bound
    return _evaluate_reach_cfl_dt_from_depth(
        reach_idx=reach_idx,
        total_flow_rate=total_flow_rate,
        h_vol=h_vol,
        geom_inbank=geom_inbank,
        geom_cfl=geom_cfl,
        dt_f32=dt_f32,
        geom_floodplain_widths=geom_floodplain_widths,
    )


@njit(inline="always", cache=NUMBA_CACHE)
def _evaluate_reach_cfl_dt(
    reach_idx: int,
    total_flow_rate: np.float32,
    current_volume_m3: float,
    geom_inbank: TwoDArrayFloat32,
    geom_cfl: TwoDArrayFloat32,
    dt_f32: np.float32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
) -> np.float32:
    """Calculates Courant-Friedrichs-Lewy (CFL) stable timestep for a single reach.

    Numerical stability is dictated by shallow-water wave celerity (Bates et al. 2010):
        dt_stable <= CFL * dx / wave_celerity
    where:
        - wave_celerity c = sqrt(g * hydraulic_depth)

    Args:
        reach_idx: Local inertial reach index.
        total_flow_rate: Characteristic incoming or conveyance flow rate (m³/s).
        current_volume_m3: Current river reach storage volume (m³).
        geom_inbank: Compact in-bank geometry table.
        geom_cfl: Precomputed CFL stability parameters table.
        dt_f32: Routing macro-timestep duration (seconds).
        geom_floodplain_areas: Storage areas at the 10 profile depth levels (m²): the
            integral of the top widths plus the dead storage of depressions behind sills
            (not the flow areas, geom_floodplain_flow_areas).
        geom_floodplain_widths: Precomputed total top widths at 10 fixed profile depth levels (meters).

    Returns:
        Maximum CFL-stable timestep duration for this reach (seconds).
    """
    if current_volume_m3 <= 0.0 and total_flow_rate <= np.float32(0.0):
        return dt_f32

    _, h_vol = _compute_reach_stage_and_cfl_depth(
        reach_idx=reach_idx,
        volume_m3=np.float32(current_volume_m3),
        geom_inbank=geom_inbank,
        geom_floodplain_areas=geom_floodplain_areas,
        geom_floodplain_widths=geom_floodplain_widths,
    )
    return _evaluate_reach_cfl_dt_from_depth(
        reach_idx=reach_idx,
        total_flow_rate=total_flow_rate,
        h_vol=h_vol,
        geom_inbank=geom_inbank,
        geom_cfl=geom_cfl,
        dt_f32=dt_f32,
        geom_floodplain_widths=geom_floodplain_widths,
    )


def _compute_inertial_substeps_cfl(
    dt_f32: np.float32,
    inv_dt_f32: np.float32,
    n_inertial: int,
    kin: KinematicTopology,
    previous_discharge_m3_s_inertial: ArrayFloat32,
    updated_discharge_m3_s: ArrayFloat32,
    river_storage_m3_inertial: ArrayFloat64,
    sideflow_m3_inertial: ArrayFloat32,
    kinematic_inflow_rate_inertial: ArrayFloat32,
    geom: InertialGeometry,
    topo: InertialTopology,
    wb: WaterbodyCoupling,
    buffers: SubstepBuffers,
) -> RoutingStepDiagnostics:
    """Computes upstream kinematic inflow accumulations and adaptive CFL substepping stability constraint.

    Operates in parallel across available CPU threads without lock contention.

    Args:
        dt_f32: Macro routing timestep duration (seconds).
        inv_dt_f32: Reciprocal of macro routing timestep (1/seconds).
        n_inertial: Number of reaches routed with local inertial equations.
        kin: Kinematic topology parameters and upstream index maps.
        previous_discharge_m3_s_inertial: Inertial reach discharge from previous timestep (m³/s).
        updated_discharge_m3_s: Discharge array updated from kinematic reaches (m³/s).
        river_storage_m3_inertial: Inertial reach water storage volume array (m³).
        sideflow_m3_inertial: Inertial reach lateral sideflow volume array (m³).
        kinematic_inflow_rate_inertial: Output array populated with upstream kinematic inflow rates (m³/s).
        geom: Static channel and floodplain geometry lookup tables.
        topo: Network connectivity and topological ordering structure.
        wb: Waterbody coupling parameters and storage state arrays.
        buffers: Pre-allocated workspace scratch buffers.

    Returns:
        Encapsulated routing step stability diagnostics.
    """
    # Unpack container fields before entering the parallel loop to prevent Numba's
    # parfor compiler pass from creating untyped intermediate load_attr variables.
    inertial_up_kin_offsets: ArrayInt32 = kin.inertial_up_kin_offsets
    inertial_up_kin_indices: ArrayInt32 = kin.inertial_up_kin_indices
    inertial_up_kin_reach_idx: ArrayInt32 = kin.inertial_up_kin_reach_idx

    inertial_up_reach_idx: ArrayInt32 = topo.inertial_up_reach_idx
    inertial_up_offsets: ArrayInt32 = topo.inertial_up_offsets
    inertial_up_indices: ArrayInt32 = topo.inertial_up_indices

    geom_inbank: TwoDArrayFloat32 = geom.geom_inbank
    geom_cfl: TwoDArrayFloat32 = geom.geom_cfl
    geom_floodplain_areas: TwoDArrayFloat32 = geom.geom_floodplain_areas
    geom_floodplain_widths: TwoDArrayFloat32 = geom.geom_floodplain_widths

    stage_buf: ArrayFloat32 = buffers.stage_buf
    min_dt_buf: ArrayFloat32 = buffers.min_dt_buf
    total_flow_rate_buf: ArrayFloat32 = buffers.total_flow_rate_buf

    kinematic_inflow_rate_inertial.fill(np.float32(0.0))
    total_flow_rate_buf.fill(np.float32(0.0))

    wb_inflow_rate: ArrayFloat32 = buffers.wb_release_volume_substep
    wb_inflow_rate.fill(np.float32(0.0))
    n_lake_links: int = len(wb.lake_outflow_target_k)
    if n_lake_links > 0:
        for link_idx in range(n_lake_links):
            wb_id: int = wb.lake_outflow_wb_id[link_idx]
            target_reach: int = wb.lake_outflow_target_k[link_idx]
            target_outflow: float = float(wb.prescribed_outflow_m3[wb_id])

            # when waterbody outflow is determined outside the routing,
            # such as by reservoir operations
            if not np.isnan(target_outflow):
                wb_inflow_rate[target_reach] += np.float32(target_outflow) * inv_dt_f32
            else:
                lake_area: np.float32 = wb.lake_area[wb_id]
                depth_from_bottom: np.float32 = (
                    np.float32(wb.storage_m3[wb_id]) / lake_area
                )
                head_above_sill: np.float32 = max(
                    depth_from_bottom - wb.outflow_height[wb_id],
                    np.float32(0.0),
                )
                if head_above_sill > np.float32(1e-5):
                    lake_factor: np.float32 = wb.lake_factor[wb_id]
                    wb_inflow_rate[target_reach] += lake_factor * (
                        head_above_sill * head_above_sill
                    )

    gravity_acceleration: np.float32 = np.float32(9.80665)

    for reach_idx in prange(n_inertial):
        # Accumulate inflow from upstream kinematic reaches.
        upstream_kinematic_inflow: np.float32 = np.float32(0.0)
        upstream_kinematic_reach: int = inertial_up_kin_reach_idx[reach_idx]
        if upstream_kinematic_reach >= 0:
            upstream_kinematic_inflow = updated_discharge_m3_s[upstream_kinematic_reach]
        elif upstream_kinematic_reach < -1:
            start_kinematic_idx: int = -upstream_kinematic_reach - 2
            end_kinematic_idx: int = inertial_up_kin_offsets[reach_idx + 1]
            for idx in range(start_kinematic_idx, end_kinematic_idx):
                upstream_kinematic_node: int = inertial_up_kin_indices[idx]
                upstream_kinematic_inflow += updated_discharge_m3_s[
                    upstream_kinematic_node
                ]

        upstream_inertial_inflow: np.float32 = np.float32(0.0)
        rev_outflow_upstream: np.float32 = np.float32(0.0)
        upstream_inertial_reach: int = inertial_up_reach_idx[reach_idx]
        if upstream_inertial_reach >= 0:
            q_up_prev: np.float32 = previous_discharge_m3_s_inertial[
                upstream_inertial_reach
            ]
            if q_up_prev >= np.float32(0.0):
                upstream_inertial_inflow += q_up_prev
            else:
                rev_outflow_upstream += -q_up_prev
        elif upstream_inertial_reach < -1:
            start_inertial_idx: int = -upstream_inertial_reach - 2
            end_inertial_idx: int = inertial_up_offsets[reach_idx + 1]
            for idx in range(start_inertial_idx, end_inertial_idx):
                upstream_junction_reach: int = inertial_up_indices[idx]
                q_up_prev = previous_discharge_m3_s_inertial[upstream_junction_reach]
                if q_up_prev >= np.float32(0.0):
                    upstream_inertial_inflow += q_up_prev
                else:
                    rev_outflow_upstream += -q_up_prev

        kinematic_inflow_rate_inertial[reach_idx] = upstream_kinematic_inflow

        # Lateral inflow rate from land-surface runoff / interflow (or extraction if negative)
        sideflow_sub: np.float32 = sideflow_m3_inertial[reach_idx] * inv_dt_f32
        if sideflow_sub >= np.float32(0.0):
            sideflow_in: np.float32 = sideflow_sub
            sideflow_out: np.float32 = np.float32(0.0)
        else:
            sideflow_in: np.float32 = np.float32(0.0)
            sideflow_out: np.float32 = -sideflow_sub

        # Downstream reach interface flux: positive is normal forward outflow,
        # negative indicates reverse backwater flow entering from downstream.
        q_ds_prev: np.float32 = previous_discharge_m3_s_inertial[reach_idx]
        if q_ds_prev >= np.float32(0.0):
            outflow_downstream: np.float32 = q_ds_prev
            incoming_downstream_rev: np.float32 = np.float32(0.0)
        else:
            outflow_downstream: np.float32 = np.float32(0.0)
            incoming_downstream_rev: np.float32 = -q_ds_prev

        # Sum all water entering and leaving this reach control volume
        total_incoming_rate: np.float32 = (
            upstream_inertial_inflow
            + upstream_kinematic_inflow
            + incoming_downstream_rev
            + sideflow_in
            + wb_inflow_rate[reach_idx]
        )
        total_outgoing_rate: np.float32 = (
            outflow_downstream + rev_outflow_upstream + sideflow_out
        )
        # Peak flow rate through the reach, used as characteristic Q for wave speed / normal depth
        total_flow_rate: np.float32 = max(total_incoming_rate, total_outgoing_rate)
        total_flow_rate_buf[reach_idx] = total_flow_rate
        current_volume_m3: float = river_storage_m3_inertial[reach_idx]

        # Calculate initial water stage and CFL hydraulic depth in a single pass
        reach_vol_m3: np.float32 = max(np.float32(current_volume_m3), np.float32(0.0))
        stage, h_vol = _compute_reach_stage_and_cfl_depth(
            reach_idx=reach_idx,
            volume_m3=reach_vol_m3,
            geom_inbank=geom_inbank,
            geom_floodplain_areas=geom_floodplain_areas,
            geom_floodplain_widths=geom_floodplain_widths,
        )
        stage_buf[reach_idx] = stage

        # Calculate the maximum CFL-stable timestep duration for this specific reach
        min_dt_buf[reach_idx] = _evaluate_reach_cfl_dt_from_depth(
            reach_idx=reach_idx,
            total_flow_rate=total_flow_rate,
            h_vol=h_vol,
            geom_inbank=geom_inbank,
            geom_cfl=geom_cfl,
            dt_f32=dt_f32,
            geom_floodplain_widths=geom_floodplain_widths,
        )

    # Find the most restrictive reach in the entire domain and compute the required sub-steps
    limiting_reach_idx: int = int(np.argmin(min_dt_buf))
    min_stable_timestep_s: np.float32 = min_dt_buf[limiting_reach_idx]
    raw_substeps: int = int(np.ceil(dt_f32 / min_stable_timestep_s))
    num_inertial_substeps: int = max(1, raw_substeps)

    h_vol, h_flow, h_gov, celerity = _compute_reach_cfl_depths(
        reach_idx=limiting_reach_idx,
        total_flow_rate=total_flow_rate_buf[limiting_reach_idx],
        current_volume_m3=river_storage_m3_inertial[limiting_reach_idx],
        geom_inbank=geom_inbank,
        geom_cfl=geom_cfl,
        gravity_acceleration=gravity_acceleration,
        geom_floodplain_areas=geom_floodplain_areas,
        geom_floodplain_widths=geom_floodplain_widths,
    )
    limiting_flow: np.float32 = total_flow_rate_buf[limiting_reach_idx]
    limiting_storage: np.float32 = np.float32(
        river_storage_m3_inertial[limiting_reach_idx]
    )

    return RoutingStepDiagnostics(
        num_inertial_substeps=num_inertial_substeps,
        limiting_reach_idx=limiting_reach_idx,
        min_stable_timestep_s=min_stable_timestep_s,
        h_vol=h_vol,
        h_flow=h_flow,
        h_gov=h_gov,
        celerity=celerity,
        limiting_flow=limiting_flow,
        limiting_storage=limiting_storage,
    )


_compute_inertial_substeps_cfl_serial = njit(parallel=False)(
    _compute_inertial_substeps_cfl
)
_compute_inertial_substeps_cfl_parallel = njit(parallel=True)(
    _compute_inertial_substeps_cfl
)
compute_inertial_substeps_cfl = _compute_inertial_substeps_cfl_parallel


@njit(inline="always", cache=NUMBA_CACHE)
def _add_waterbody_inflow(
    wb_id: int,
    dt_substep: np.float32,
    substep_discharge_m3_s: ArrayFloat32,
    waterbody_inflow_offsets: ArrayInt32,
    waterbody_inflow_reach_k: ArrayInt32,
    wb_inflow_m3: ArrayFloat32,
    wb_storage_m3: ArrayFloat64,
) -> None:
    """Adds the outflow of the reaches that end in a waterbody during one substep.

    Args:
        wb_id: Waterbody index.
        dt_substep: Duration of the substep (seconds).
        substep_discharge_m3_s: Reach discharge of the substep (m³/s).
        waterbody_inflow_offsets: Offsets per waterbody in waterbody_inflow_reach_k.
        waterbody_inflow_reach_k: Reaches flowing into each waterbody, in link order.
        wb_inflow_m3: Inflow accumulator per waterbody, updated in place (m³).
        wb_storage_m3: Storage per waterbody, updated in place (m³).
    """
    for i in range(
        waterbody_inflow_offsets[wb_id], waterbody_inflow_offsets[wb_id + 1]
    ):
        q_wb: np.float32 = substep_discharge_m3_s[waterbody_inflow_reach_k[i]]
        if q_wb > np.float32(0.0):
            inflow_vol: float = float(q_wb * dt_substep)
            wb_inflow_m3[wb_id] += np.float32(inflow_vol)
            wb_storage_m3[wb_id] += inflow_vol


@njit(inline="always", cache=NUMBA_CACHE)
def _waterbody_stage(
    wb_id: int,
    wb_storage_m3: ArrayFloat64,
    wb_lake_area: ArrayFloat32,
    wb_outflow_height: ArrayFloat32,
    wb_outflow_bed_elev: ArrayFloat32,
) -> np.float32:
    """Water level of a waterbody from its storage.

    Args:
        wb_id: Waterbody index.
        wb_storage_m3: Storage per waterbody (m³).
        wb_lake_area: Lake area per waterbody (m²).
        wb_outflow_height: Sill height above the lake bottom (m).
        wb_outflow_bed_elev: Bed elevation at the outlet (m).

    Returns:
        Water level (m).
    """
    depth_from_bottom: np.float32 = (
        np.float32(wb_storage_m3[wb_id]) / wb_lake_area[wb_id]
    )
    bottom_elevation: np.float32 = wb_outflow_bed_elev[wb_id] - wb_outflow_height[wb_id]
    return bottom_elevation + depth_from_bottom


@njit(inline="always", cache=NUMBA_CACHE)
def _release_waterbody_substep(
    wb_id: int,
    target_reach: int,
    substep_fraction_f64: float,
    dt_substep: np.float32,
    wb_storage_m3: ArrayFloat64,
    wb_prescribed_outflow_m3: ArrayFloat32,
    wb_outflow_m3: ArrayFloat32,
    wb_lake_area: ArrayFloat32,
    wb_lake_factor: ArrayFloat32,
    wb_outflow_height: ArrayFloat32,
    wb_outflow_avail_buf: ArrayFloat64,
    wb_release_volume_substep: ArrayFloat32,
    wb_extra_lateral_accum_m3: ArrayFloat64,
) -> None:
    """Computes the release of a waterbody in a substep and adds it to its outflow reach.

    Waterbodies draining elsewhere (other waterbodies, kinematic reaches, out of the
    domain) are released once per routing timestep in _transfer_waterbody_outflows,
    which sets their prescribed outflow to 0.

    Args:
        wb_id: Waterbody index.
        target_reach: Inertial reach receiving the release (-1 if none).
        substep_fraction_f64: Fraction of the routing timestep in this substep.
        dt_substep: Duration of the substep (seconds).
        wb_storage_m3: Storage per waterbody, updated in place (m³).
        wb_prescribed_outflow_m3: Prescribed outflow per routing timestep, NaN for
            the weir rating curve (m³).
        wb_outflow_m3: Released volume accumulator per waterbody (m³).
        wb_lake_area: Lake area per waterbody (m²).
        wb_lake_factor: Weir rating curve factor per waterbody.
        wb_outflow_height: Sill height above the lake bottom (m).
        wb_outflow_avail_buf: Available outflow volume per waterbody (m³).
        wb_release_volume_substep: Release volume per reach in this substep (m³).
        wb_extra_lateral_accum_m3: Release volume per reach in this routing step (m³).
    """
    lake_area: np.float32 = wb_lake_area[wb_id]
    depth_from_bottom: np.float32 = np.float32(wb_storage_m3[wb_id]) / lake_area

    target_outflow: float = (
        float(wb_prescribed_outflow_m3[wb_id]) * substep_fraction_f64
    )
    # For waterbodies without pre-defined outflow, evaluate weir rating curve
    if np.isnan(target_outflow):
        head_above_sill: np.float32 = max(
            depth_from_bottom - wb_outflow_height[wb_id], np.float32(0.0)
        )
        if head_above_sill > np.float32(1e-5):
            lake_factor: np.float32 = wb_lake_factor[wb_id]
            outflow_rate_m3_s: np.float32 = lake_factor * (
                head_above_sill * head_above_sill
            )
            lake_outflow_vol: float = min(
                float(outflow_rate_m3_s * dt_substep),
                float(head_above_sill * lake_area),
            )
            wb_outflow_avail_buf[wb_id] = lake_outflow_vol
        else:
            wb_outflow_avail_buf[wb_id] = 0.0
    else:
        # For waterbodies with predefined outflow (e.g. controlled reservoirs)
        wb_outflow_avail_buf[wb_id] = (
            min(target_outflow, float(wb_storage_m3[wb_id]))
            if wb_storage_m3[wb_id] > 0.0
            else 0.0
        )

    # The release enters the reach as a continuous boundary flux
    if target_reach >= 0:
        release: float = wb_outflow_avail_buf[wb_id]
        if release > 0.0:
            wb_release_volume_substep[target_reach] += np.float32(release)
            wb_extra_lateral_accum_m3[target_reach] += release
            wb_outflow_avail_buf[wb_id] = 0.0
            wb_storage_m3[wb_id] -= release
            wb_outflow_m3[wb_id] += np.float32(release)


@njit(inline="always", cache=NUMBA_CACHE)
def _solve_reach_momentum(
    reach_idx: int,
    n_inertial: int,
    substep_discharge_m3_s: ArrayFloat32,
    river_storage_m3_inertial: ArrayFloat64,
    ds_boundary_type: ArrayInt32,
    ds_stage_idx: ArrayInt32,
    inertial_up_reach_idx: ArrayInt32,
    inertial_up_offsets: ArrayInt32,
    inertial_up_indices: ArrayInt32,
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_flow_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
    pit_slope_inertial: ArrayFloat32,
    stage_buf: ArrayFloat32,
    lake_outflow_target_k: ArrayInt32,
    lake_outflow_wb_id: ArrayInt32,
    g_dt_substep: np.float32,
    inv_dt_substep: np.float32,
    sqrt_gravity: np.float32,
    min_wet_depth_m: np.float32,
) -> np.float32:
    """Evaluates the 1D local inertial momentum equation for one reach.

    Args:
        reach_idx: Reach index within the local inertial domain.
        n_inertial: Number of reaches in local inertial domain.
        substep_discharge_m3_s: Reach discharge of the previous substep (m³/s).
        river_storage_m3_inertial: Reach water storage volume array (m³).
        ds_boundary_type: Downstream boundary type per reach.
        ds_stage_idx: Index of the downstream stage in stage_buf per reach.
        inertial_up_reach_idx: Single upstream reach, or -(offset + 2) for several.
        inertial_up_offsets: CSR offsets of the upstream reaches.
        inertial_up_indices: CSR upstream reach indices.
        geom_inbank: Compact 2D in-bank reach geometry table.
        geom_floodplain_flow_areas: Floodplain flow areas (without dead storage) at
            the profile depth levels (m²).
        geom_floodplain_widths: Total top widths at the profile depth levels (m).
        pit_slope_inertial: Outlet bed slope of pit and ocean reaches.
        stage_buf: Stages of reaches and waterbodies (m).
        lake_outflow_target_k: Reach receiving each waterbody outflow link.
        lake_outflow_wb_id: Waterbody of each outflow link.
        g_dt_substep: Product of gravitational acceleration and substep duration (m/s).
        inv_dt_substep: Reciprocal of substep duration (1/s).
        sqrt_gravity: Square root of gravitational acceleration (m^(1/2)/s).
        min_wet_depth_m: Depth below which the flow is zero (m).

    Returns:
        Discharge at the end of the substep (m³/s).
    """
    r = as_unsigned_index(reach_idx)
    boundary_type: int = ds_boundary_type[r]
    water_stage_node: np.float32 = stage_buf[r]
    inv_interface_len: np.float32 = geom_inbank[r, GEOM_IN_INVERSE_INTERFACE_LENGTH]

    effective_depth: np.float32 = np.float32(0.0)
    water_slope: np.float32 = np.float32(0.0)

    if boundary_type == BOUNDARY_INTERNAL or boundary_type == BOUNDARY_LAKE:
        # Internal reach or lake boundary
        ds_idx = as_unsigned_index(ds_stage_idx[r])
        water_stage_ds: np.float32 = stage_buf[ds_idx]
        max_bed: np.float32 = geom_inbank[r, GEOM_IN_INTERFACE_BED_ELEVATION_MAX]
        max_stage: np.float32 = max(water_stage_node, water_stage_ds)
        effective_depth = max(max_stage - max_bed, np.float32(0.0))
        water_slope = (water_stage_ds - water_stage_node) * inv_interface_len
    elif boundary_type == BOUNDARY_PIT or boundary_type == BOUNDARY_OCEAN:
        # Open boundary reaches (no downstream water level available):
        #   - BOUNDARY_PIT: inland outlet / domain edge (pit)
        #   - BOUNDARY_OCEAN: coastal outlet to the sea (ocean pit)
        bed_elev_node: np.float32 = geom_inbank[r, GEOM_IN_BED_ELEVATION]
        effective_depth = max(water_stage_node - bed_elev_node, np.float32(0.0))

        # (a) Incoming surface slope from upstream reaches
        max_upstream_slope: np.float32 = np.float32(0.0)
        upstream_reach_k: int = inertial_up_reach_idx[r]
        if upstream_reach_k >= 0:
            up_k = as_unsigned_index(upstream_reach_k)
            upstream_stage: np.float32 = stage_buf[up_k]
            inv_up_dx: np.float32 = geom_inbank[up_k, GEOM_IN_INVERSE_INTERFACE_LENGTH]
            s_up: np.float32 = (upstream_stage - water_stage_node) * inv_up_dx
            if s_up > np.float32(0.0):
                max_upstream_slope = s_up
        elif upstream_reach_k < -1:
            for up_i in range(
                -upstream_reach_k - 2, inertial_up_offsets[reach_idx + 1]
            ):
                u_k = as_unsigned_index(inertial_up_indices[up_i])
                upstream_stage = stage_buf[u_k]
                inv_up_dx = geom_inbank[u_k, GEOM_IN_INVERSE_INTERFACE_LENGTH]
                s_up = (upstream_stage - water_stage_node) * inv_up_dx
                if s_up > max_upstream_slope:
                    max_upstream_slope = s_up

        # Also check incoming surface slope from upstream lakes/reservoirs:
        for link_i in range(lake_outflow_target_k.size):
            if lake_outflow_target_k[link_i] == reach_idx:
                wb_stage: np.float32 = stage_buf[
                    n_inertial + lake_outflow_wb_id[link_i]
                ]
                s_wb: np.float32 = (wb_stage - water_stage_node) * inv_interface_len
                if s_wb > max_upstream_slope:
                    max_upstream_slope = s_wb

        # (b) Normal-depth boundary: the friction slope at the outlet equals the
        # outlet bed slope, or the incoming water-surface slope when that is
        # steeper. A free drawdown (h / dx) is not used, as it forces
        # near-critical flow and drains the outlet reach too fast.
        base_slope: np.float32 = pit_slope_inertial[r]
        outflow_slope: np.float32 = max(max_upstream_slope, base_slope)
        if boundary_type == BOUNDARY_OCEAN:
            # (c) Ocean outlet: drop to sea level
            sea_stage: np.float32 = np.float32(0.0)
            if water_stage_node > sea_stage:
                sea_drop_slope: np.float32 = (
                    water_stage_node - sea_stage
                ) * inv_interface_len
                outflow_slope = max(outflow_slope, sea_drop_slope)
        water_slope = -outflow_slope

    return solve_inertial_momentum(
        reach_idx=reach_idx,
        effective_depth=effective_depth,
        water_slope=water_slope,
        curr_discharge=substep_discharge_m3_s[r],
        min_wet_depth_m=min_wet_depth_m,
        geom_inbank=geom_inbank,
        geom_floodplain_areas=geom_floodplain_flow_areas,
        geom_floodplain_widths=geom_floodplain_widths,
        g_dt_substep=g_dt_substep,
        sqrt_gravity=sqrt_gravity,
        can_reverse=False,
        river_storage_m3_inertial=river_storage_m3_inertial,
        inv_dt_substep=inv_dt_substep,
    )


@njit(inline="always", cache=NUMBA_CACHE)
def _reach_room_for_stage_rise_m3(
    reach_idx: int,
    depth_m: np.float32,
    delta_z_m: np.float32,
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
) -> np.float32:
    """Volume that raises the water of a reach by delta_z_m from depth_m.

    Above the levee crest (the bank top without levees) the volume is the change of the
    floodplain storage areas, which include the dead storage of depressions behind
    sills: L (A_s(d + dz) - A_s(d)), with d the depth above the bank top. Below it, and
    as a lower bound, the top width times the rise.

    Args:
        reach_idx: Reach index within local inertial domain.
        depth_m: Water depth above the channel bed (m).
        delta_z_m: Rise of the water level (m), non-negative.
        geom_inbank: Compact 2D in-bank reach geometry table.
        geom_floodplain_areas: Storage areas (with dead storage) at the 10 depth levels (m²).
        geom_floodplain_widths: Total top widths at the 10 depth levels (meters).

    Returns:
        Volume (m³).
    """
    r = as_unsigned_index(reach_idx)
    bankfull_depth: np.float32 = geom_inbank[r, GEOM_IN_BANKFULL_DEPTH]
    levee_depth: np.float32 = geom_inbank[r, GEOM_IN_LEVEE_DEPTH]
    bf_width: np.float32 = geom_inbank[r, GEOM_IN_RIVER_WIDTH]
    side_slope: np.float32 = geom_inbank[r, GEOM_IN_FLOODPLAIN_SIDE_SLOPE_M_PER_M]
    reach_length: np.float32 = np.float32(1.0) / geom_inbank[r, GEOM_IN_INVERSE_LENGTH]
    top_width: np.float32 = max(
        compute_top_width_from_depth(
            water_depth_m=depth_m,
            bankfull_depth_m=bankfull_depth,
            bankfull_width_m=bf_width,
            shape_exponent=geom_inbank[r, GEOM_IN_SHAPE_EXPONENT],
            floodplain_widths=geom_floodplain_widths,
            row=r,
            side_slope_z=side_slope,
            levee_depth_m=levee_depth,
        ),
        bf_width * np.float32(0.1),
    )
    room_m3: np.float32 = top_width * reach_length * delta_z_m
    if depth_m > levee_depth and bankfull_depth > np.float32(0.0):
        storage_room_m3: np.float32 = reach_length * (
            compute_overbank_area_from_depth(
                overbank_depth_m=depth_m + delta_z_m - bankfull_depth,
                bankfull_width_m=bf_width,
                floodplain_areas=geom_floodplain_areas,
                floodplain_widths=geom_floodplain_widths,
                row=r,
                side_slope_z=side_slope,
            )
            - compute_overbank_area_from_depth(
                overbank_depth_m=depth_m - bankfull_depth,
                bankfull_width_m=bf_width,
                floodplain_areas=geom_floodplain_areas,
                floodplain_widths=geom_floodplain_widths,
                row=r,
                side_slope_z=side_slope,
            )
        )
        room_m3 = max(room_m3, storage_room_m3)
    return room_m3


@njit(inline="always", cache=NUMBA_CACHE)
def _confluence_inflow_scale(
    reach_idx: int,
    own_outflow_m3_s: np.float32,
    substep_discharge_m3_s: ArrayFloat32,
    stage_buf: ArrayFloat32,
    inertial_up_reach_idx: ArrayInt32,
    inertial_up_offsets: ArrayInt32,
    inertial_up_indices: ArrayInt32,
    kinematic_inflow_rate: ArrayFloat32,
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
    dt_substep_f32: np.float32,
) -> np.float32:
    """Scale of the forward inflows of a confluence that prevents a stage overshoot.

    At river junctions where multiple reaches converge, simultaneously evaluating
    unconstrained momentum updates from all incoming tributaries can dump more volume
    than the confluence reach can accommodate in a single substep, causing non-physical
    stage overshoots and high-frequency numerical oscillations.

    The absorption capacity of the confluence reach is bounded by the stage of the
    approaching tributaries. When the total forward inflow exceeds it, the inflows are
    scaled down proportionally; unrouted water remains in the upstream reaches, so
    mass is conserved.

    Args:
        reach_idx: Confluence reach index.
        own_outflow_m3_s: Outflow of the confluence reach (m³/s), after the limiter
            of its downstream confluence when that comes earlier in the order.
        substep_discharge_m3_s: Reach discharge after the momentum equation (m³/s).
        stage_buf: Stages of reaches and waterbodies (m).
        inertial_up_reach_idx: Single upstream reach, or -(offset + 2) for several.
        inertial_up_offsets: CSR offsets of the upstream reaches.
        inertial_up_indices: CSR upstream reach indices.
        kinematic_inflow_rate: Inflow from upstream kinematic reaches (m³/s).
        geom_inbank: Compact 2D in-bank reach geometry table.
        geom_floodplain_areas: Storage areas (with the dead storage of depressions
            behind sills) at the 10 profile depth levels (m²).
        geom_floodplain_widths: Total top widths at the 10 profile depth levels (m).
        dt_substep_f32: Duration of the substep (seconds).

    Returns:
        Scale of the forward inflows, or -1 when they are not limited.
    """
    r = as_unsigned_index(reach_idx)
    upstream_reach_k: int = inertial_up_reach_idx[r]
    has_multiple_inertial: bool = upstream_reach_k < -1
    has_inertial_and_kinematic: bool = upstream_reach_k >= 0 and kinematic_inflow_rate[
        r
    ] > np.float32(0.0)
    if not (has_multiple_inertial or has_inertial_and_kinematic):
        return np.float32(-1.0)

    tot_inertial_inflow: np.float32 = np.float32(0.0)
    max_up_stage: np.float32 = np.float32(-1e9)
    if has_multiple_inertial:
        for up_i in range(-upstream_reach_k - 2, inertial_up_offsets[reach_idx + 1]):
            u_k = as_unsigned_index(inertial_up_indices[up_i])
            q_up: np.float32 = substep_discharge_m3_s[u_k]
            if q_up > np.float32(0.0):
                tot_inertial_inflow += q_up
                u_stage: np.float32 = stage_buf[u_k]
                if u_stage > max_up_stage:
                    max_up_stage = u_stage
    else:
        # a single inertial upstream reach (has_inertial_and_kinematic)
        up_k = as_unsigned_index(upstream_reach_k)
        q_up_single: np.float32 = substep_discharge_m3_s[up_k]
        if q_up_single > np.float32(0.0):
            tot_inertial_inflow = q_up_single
            max_up_stage = stage_buf[up_k]

    if tot_inertial_inflow <= np.float32(0.0):
        return np.float32(-1.0)

    stage_c: np.float32 = stage_buf[r]
    bed_c: np.float32 = geom_inbank[r, GEOM_IN_BED_ELEVATION]
    depth_c: np.float32 = max(stage_c - bed_c, np.float32(0.0))

    # Water cannot flow into the confluence reach to raise its stage above the
    # feeding tributaries.
    delta_z_max: np.float32 = max(max_up_stage - stage_c, np.float32(0.0))
    outflow_vol_c: np.float32 = (
        own_outflow_m3_s * dt_substep_f32
        if own_outflow_m3_s > np.float32(0.0)
        else np.float32(0.0)
    )
    kin_inflow_vol: np.float32 = kinematic_inflow_rate[r] * dt_substep_f32
    v_in_proposed: np.float32 = tot_inertial_inflow * dt_substep_f32

    # Nearly always the inflow fits, and the room need not be known exactly to see
    # that. The top width in _reach_room_for_stage_rise_m3 is at least a tenth of the
    # bankfull width, so the room is at least room_min. Rounded multiplication and
    # addition do not decrease with their arguments, so the available volume below is
    # at least available_min, and the limit cannot bind when the inflow fits in that.
    room_min: np.float32 = (
        (geom_inbank[r, GEOM_IN_RIVER_WIDTH] * np.float32(0.1))
        * (np.float32(1.0) / geom_inbank[r, GEOM_IN_INVERSE_LENGTH])
        * delta_z_max
    )
    available_min: np.float32 = max(
        room_min + outflow_vol_c - kin_inflow_vol, np.float32(0.0)
    )
    if v_in_proposed <= available_min:
        return np.float32(-1.0)

    delta_v_cap: np.float32 = _reach_room_for_stage_rise_m3(
        reach_idx=reach_idx,
        depth_m=depth_c,
        delta_z_m=delta_z_max,
        geom_inbank=geom_inbank,
        geom_floodplain_areas=geom_floodplain_areas,
        geom_floodplain_widths=geom_floodplain_widths,
    )
    v_in_avail: np.float32 = max(
        delta_v_cap + outflow_vol_c - kin_inflow_vol, np.float32(0.0)
    )
    if v_in_proposed > v_in_avail:
        return v_in_avail / v_in_proposed
    return np.float32(-1.0)


@njit(inline="always", cache=NUMBA_CACHE)
def _limited_confluence_inflow_scale(
    reach_idx: int,
    chain: ArrayInt32,
    substep_discharge_m3_s: ArrayFloat32,
    confluence_chain_ds_k: ArrayInt32,
    stage_buf: ArrayFloat32,
    inertial_up_reach_idx: ArrayInt32,
    inertial_up_offsets: ArrayInt32,
    inertial_up_indices: ArrayInt32,
    kinematic_inflow_rate: ArrayFloat32,
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
    dt_substep_f32: np.float32,
) -> np.float32:
    """Inflow scale of a confluence as in a serial loop over the confluences.

    In the serial confluence order, a confluence whose downstream confluence comes
    earlier sees its own outflow already scaled by that downstream limiter, which may
    in turn depend on its own downstream confluence. This follows that chain down to
    its end and evaluates the limiters back up, so the result equals the serial loop.

    Args:
        reach_idx: Confluence reach index.
        chain: Scratch array of at least the longest chain length.
        substep_discharge_m3_s: Reach discharge after the momentum equation (m³/s).
        confluence_chain_ds_k: Downstream confluence that limits the outflow of a
            confluence earlier in the order, or -1 (TeamSchedule).
        stage_buf: Stages of reaches and waterbodies (m).
        inertial_up_reach_idx: Single upstream reach, or -(offset + 2) for several.
        inertial_up_offsets: CSR offsets of the upstream reaches.
        inertial_up_indices: CSR upstream reach indices.
        kinematic_inflow_rate: Inflow from upstream kinematic reaches (m³/s).
        geom_inbank: Compact 2D in-bank reach geometry table.
        geom_floodplain_areas: Storage areas at the profile depth levels (m²).
        geom_floodplain_widths: Total top widths at the profile depth levels (m).
        dt_substep_f32: Duration of the substep (seconds).

    Returns:
        Scale of the forward inflows, or -1 when they are not limited.
    """
    r = as_unsigned_index(reach_idx)
    # Walk down while the outflow is positive (only a positive outflow is scaled).
    chain_length: int = 0
    current_k: int = reach_idx
    while confluence_chain_ds_k[current_k] >= 0 and substep_discharge_m3_s[
        current_k
    ] > np.float32(0.0):
        current_k = confluence_chain_ds_k[current_k]
        chain[chain_length] = current_k
        chain_length += 1

    # Evaluate the limiters from the end of the chain back up to this confluence.
    scale: np.float32 = np.float32(-1.0)
    for i in range(chain_length - 1, -1, -1):
        chain_k: int = chain[i]
        own_outflow: np.float32 = substep_discharge_m3_s[chain_k]
        if scale >= np.float32(0.0) and own_outflow > np.float32(0.0):
            own_outflow = own_outflow * scale
        scale = _confluence_inflow_scale(
            chain_k,
            own_outflow,
            substep_discharge_m3_s,
            stage_buf,
            inertial_up_reach_idx,
            inertial_up_offsets,
            inertial_up_indices,
            kinematic_inflow_rate,
            geom_inbank,
            geom_floodplain_areas,
            geom_floodplain_widths,
            dt_substep_f32,
        )
    own_outflow = substep_discharge_m3_s[r]
    if scale >= np.float32(0.0) and own_outflow > np.float32(0.0):
        own_outflow = own_outflow * scale
    return _confluence_inflow_scale(
        reach_idx,
        own_outflow,
        substep_discharge_m3_s,
        stage_buf,
        inertial_up_reach_idx,
        inertial_up_offsets,
        inertial_up_indices,
        kinematic_inflow_rate,
        geom_inbank,
        geom_floodplain_areas,
        geom_floodplain_widths,
        dt_substep_f32,
    )


@njit(inline="always", cache=NUMBA_CACHE)
def _apply_confluence_inflow_scale(
    reach_idx: int,
    scale: np.float32,
    substep_discharge_m3_s: ArrayFloat32,
    inertial_up_reach_idx: ArrayInt32,
    inertial_up_offsets: ArrayInt32,
    inertial_up_indices: ArrayInt32,
    skip_reach: ArrayBool,
) -> None:
    """Scales the forward inflows of a confluence (nothing when scale is negative).

    Args:
        reach_idx: Confluence reach index.
        scale: Scale from _limited_confluence_inflow_scale.
        substep_discharge_m3_s: Reach discharge, updated in place (m³/s).
        inertial_up_reach_idx: Single upstream reach, or -(offset + 2) for several.
        inertial_up_offsets: CSR offsets of the upstream reaches.
        inertial_up_indices: CSR upstream reach indices.
        skip_reach: Per reach, whether its discharge is left alone (neither read nor
            written): the team scales the reaches of retention links with
            _scale_retention_link_outflow instead.
    """
    r = as_unsigned_index(reach_idx)
    if scale < np.float32(0.0):
        return
    upstream_reach_k: int = inertial_up_reach_idx[r]
    if upstream_reach_k < -1:
        for up_i in range(-upstream_reach_k - 2, inertial_up_offsets[reach_idx + 1]):
            u_k = as_unsigned_index(inertial_up_indices[up_i])
            if not skip_reach[u_k]:
                q_cand: np.float32 = substep_discharge_m3_s[u_k]
                if q_cand > np.float32(0.0):
                    substep_discharge_m3_s[u_k] = q_cand * scale
    elif not skip_reach[upstream_reach_k]:
        q_cand_s: np.float32 = substep_discharge_m3_s[upstream_reach_k]
        if q_cand_s > np.float32(0.0):
            substep_discharge_m3_s[upstream_reach_k] = q_cand_s * scale


@njit(inline="always", cache=NUMBA_CACHE)
def _scale_retention_link_outflow(
    link_idx: int,
    reach_idx: int,
    confluence_scale: ArrayFloat32,
    retention_link_confluence: ArrayInt32,
    substep_discharge_m3_s: ArrayFloat32,
) -> None:
    """Applies the inflow limit of the downstream confluence to the reach of a retention link.

    Does for this reach what _apply_confluence_inflow_scale does for the other
    upstream reaches of the confluence.

    Args:
        link_idx: Retention link.
        reach_idx: Inertial reach of the link.
        confluence_scale: Inflow scale per confluence, negative when not limited.
        retention_link_confluence: Confluence whose limit this link applies to its
            reach, or -1 (TeamSchedule).
        substep_discharge_m3_s: Reach discharge, updated in place (m³/s).
    """
    confluence_idx: int = retention_link_confluence[link_idx]
    if confluence_idx >= 0:
        scale: np.float32 = confluence_scale[confluence_idx]
        if scale >= np.float32(0.0):
            q_link: np.float32 = substep_discharge_m3_s[reach_idx]
            if q_link > np.float32(0.0):
                substep_discharge_m3_s[reach_idx] = q_link * scale


@njit(inline="always", cache=NUMBA_CACHE)
def _route_retention_link(
    reach_idx: int,
    retention_id: int,
    substep_discharge_m3_s: ArrayFloat32,
    previous_discharge_m3_s_inertial: ArrayFloat32,
    sideflow_m3_inertial: ArrayFloat32,
    river_storage_m3_inertial: ArrayFloat64,
    ret_storage_m3: ArrayFloat32,
    ret_inflow_m3: ArrayFloat32,
    ret_outflow_m3: ArrayFloat32,
    ret_max_storage_m3: ArrayFloat32,
    ret_controlled: ArrayBool,
    ret_activation_threshold_m3_s: ArrayFloat32,
    release_threshold_factor: np.float32,
    retention_inflow_limit_sub_buf: ArrayFloat64,
    retention_max_outflow_limit_sub_buf: ArrayFloat64,
    substep_fraction_f32: np.float32,
    inv_dt_substep: np.float32,
    dt_substep: np.float32,
) -> None:
    """Routes the intake diversion and release of a retention basin at one reach.

    Args:
        reach_idx: Inertial reach of the link.
        retention_id: Retention basin of the link.
        substep_discharge_m3_s: Reach discharge, updated in place (m³/s).
        previous_discharge_m3_s_inertial: Reach discharge of the previous routing
            timestep (m³/s).
        sideflow_m3_inertial: Lateral inflow per routing timestep (m³).
        river_storage_m3_inertial: Reach storage, updated in place (m³).
        ret_storage_m3: Storage per basin, updated in place (m³).
        ret_inflow_m3: Diverted volume accumulator per basin (m³).
        ret_outflow_m3: Released volume accumulator per basin (m³).
        ret_max_storage_m3: Capacity per basin (m³).
        ret_controlled: Whether each basin is controlled.
        ret_activation_threshold_m3_s: Discharge above which a basin takes water (m³/s).
        release_threshold_factor: Fraction of the activation threshold below which a
            basin releases water.
        retention_inflow_limit_sub_buf: Intake limit per basin in this substep (m³).
        retention_max_outflow_limit_sub_buf: Release limit per basin in this substep (m³).
        substep_fraction_f32: Fraction of the routing timestep in this substep.
        inv_dt_substep: Reciprocal of substep duration (1/s).
        dt_substep: Duration of the substep (seconds).
    """
    r = as_unsigned_index(reach_idx)
    discharge_positive: np.float32 = max(substep_discharge_m3_s[r], np.float32(0.0))
    sideflow_sub: np.float32 = sideflow_m3_inertial[r] * substep_fraction_f32
    avail_flow_rate: np.float32 = (sideflow_sub * inv_dt_substep) + discharge_positive
    inflow_limit: float = retention_inflow_limit_sub_buf[retention_id]
    max_outflow_limit: float = retention_max_outflow_limit_sub_buf[retention_id]
    # The intake can at most take the water in the reach: the flow passing
    # in this substep, limited by the stored volume it is drawn from.
    river_volume_substep: np.float32 = min(
        avail_flow_rate * dt_substep,
        np.float32(max(river_storage_m3_inertial[r], 0.0)),
    )
    previous_discharge: np.float32 = max(
        previous_discharge_m3_s_inertial[r], np.float32(0.0)
    )
    is_rising_limb: bool = bool(avail_flow_rate > previous_discharge)

    (
        diverted_vol,
        released_vol,
        ret_storage_m3[retention_id],
        river_volume_substep,
    ) = compute_retention_routing(
        dt=dt_substep,
        river_volume_m3=river_volume_substep,
        discharge_before_diversion_m3_s=avail_flow_rate,
        is_rising_limb=is_rising_limb,
        retention_storage_m3=ret_storage_m3[retention_id],
        retention_max_storage_m3=ret_max_storage_m3[retention_id],
        controlled_retention=ret_controlled[retention_id],
        activation_threshold_m3_s=ret_activation_threshold_m3_s[retention_id],
        release_threshold_factor=release_threshold_factor,
        inflow_limit_m3=np.float32(inflow_limit),
        max_outflow_limit_m3=np.float32(max_outflow_limit),
    )

    ret_inflow_m3[retention_id] += diverted_vol
    ret_outflow_m3[retention_id] += released_vol

    # The diverted water is taken from the reach: it intercepts the flow
    # leaving the reach, so the outflow is reduced by the diverted volume
    # (as far as the outflow allows) and the diverted volume leaves the
    # reach storage. The diversion is bounded by the stored volume and the
    # outflow by what remains, so no water is created.
    outflow_vol: np.float32 = discharge_positive * dt_substep
    diverted_from_outflow: np.float32 = min(diverted_vol, outflow_vol)
    if diverted_from_outflow > np.float32(0.0):
        substep_discharge_m3_s[r] = (
            discharge_positive - diverted_from_outflow * inv_dt_substep
        )
    river_storage_m3_inertial[r] += float(released_vol - diverted_vol)


@njit(inline="always", cache=NUMBA_CACHE)
def _update_reach_storage(
    reach_idx: int,
    substep_discharge_m3_s: ArrayFloat32,
    kinematic_inflow_rate: ArrayFloat32,
    sideflow_m3_inertial: ArrayFloat32,
    evaporation_m3_inertial: ArrayFloat32,
    transmission_loss_m3_inertial: ArrayFloat32,
    river_storage_m3_inertial: ArrayFloat64,
    over_abstraction_m3_inertial: ArrayFloat32,
    actual_evaporation_m3_inertial: ArrayFloat32,
    actual_transmission_loss_m3_inertial: ArrayFloat32,
    inertial_up_reach_idx: ArrayInt32,
    inertial_up_offsets: ArrayInt32,
    inertial_up_indices: ArrayInt32,
    wb_release_volume_substep: ArrayFloat32,
    discharge_vol_sum_inertial: ArrayFloat32,
    dt_substep: np.float32,
    inv_dt_substep: np.float32,
    inv_dt_macro: np.float32,
) -> np.float32:
    """Updates storage, abstraction and losses of a reach and returns its flow magnitude.

    The stage and the CFL timestep of the reach follow from the new storage and the
    returned flow magnitude (_compute_reach_stage_and_cfl_depth, _reach_cfl_dt_if_below).
    The team kernel does these three steps in separate loops over the reaches of a
    thread: without the power function of the stage in the loop, the storage update
    needs no values saved around a call.

    Args:
        reach_idx: Reach index within the local inertial domain.
        substep_discharge_m3_s: Reach discharge of the substep (m³/s).
        kinematic_inflow_rate: Inflow from upstream kinematic reaches (m³/s).
        sideflow_m3_inertial: Lateral flow per routing timestep (m³).
        evaporation_m3_inertial: Potential channel evaporation per routing timestep (m³).
        transmission_loss_m3_inertial: Potential transmission loss per routing timestep (m³).
        river_storage_m3_inertial: Reach storage, updated in place (m³).
        over_abstraction_m3_inertial: Unmet abstraction accumulator (m³).
        actual_evaporation_m3_inertial: Actual evaporation accumulator (m³).
        actual_transmission_loss_m3_inertial: Actual transmission loss accumulator (m³).
        inertial_up_reach_idx: Single upstream reach, or -(offset + 2) for several.
        inertial_up_offsets: CSR offsets of the upstream reaches.
        inertial_up_indices: CSR upstream reach indices.
        wb_release_volume_substep: Waterbody release into each reach in this substep (m³).
        discharge_vol_sum_inertial: Outflow volume accumulator per reach (m³).
        dt_substep: Duration of the substep (seconds).
        inv_dt_substep: Reciprocal of substep duration (1/s).
        inv_dt_macro: Reciprocal of the routing timestep (1/s).

    Returns:
        The larger of the total inflow and the total outflow of the reach in this
        substep (m³/s), the flow of the CFL condition.
    """
    r = as_unsigned_index(reach_idx)
    upstream_reach_idx: int = inertial_up_reach_idx[r]
    incoming_upstream_inertial: np.float32 = np.float32(0.0)
    rev_outflow_upstream: np.float32 = np.float32(0.0)

    if upstream_reach_idx >= 0:
        q_up: np.float32 = substep_discharge_m3_s[as_unsigned_index(upstream_reach_idx)]
        if q_up >= np.float32(0.0):
            incoming_upstream_inertial += q_up
        else:
            rev_outflow_upstream += -q_up
    elif upstream_reach_idx < -1:
        for idx in range(-upstream_reach_idx - 2, inertial_up_offsets[reach_idx + 1]):
            q_up = substep_discharge_m3_s[as_unsigned_index(inertial_up_indices[idx])]
            if q_up >= np.float32(0.0):
                incoming_upstream_inertial += q_up
            else:
                rev_outflow_upstream += -q_up

    outflow_rate: np.float32 = substep_discharge_m3_s[r]
    if outflow_rate >= np.float32(0.0):
        outflow_downstream: np.float32 = outflow_rate
        incoming_downstream_rev: np.float32 = np.float32(0.0)
    else:
        outflow_downstream = np.float32(0.0)
        incoming_downstream_rev = -outflow_rate

    incoming_kinematic: np.float32 = kinematic_inflow_rate[r]
    wb_inflow_rate: np.float32 = wb_release_volume_substep[r] * inv_dt_substep

    sideflow_rate: np.float32 = sideflow_m3_inertial[r] * inv_dt_macro
    if sideflow_rate >= np.float32(0.0):
        sideflow_in: np.float32 = sideflow_rate
        sideflow_out: np.float32 = np.float32(0.0)
    else:
        sideflow_in = np.float32(0.0)
        sideflow_out = -sideflow_rate

    inflow_rate: np.float32 = (
        incoming_kinematic + incoming_upstream_inertial - rev_outflow_upstream
    )
    net_flow_volume: np.float32 = (
        inflow_rate - outflow_rate
    ) * dt_substep + wb_release_volume_substep[r]
    sideflow_volume: np.float32 = sideflow_rate * dt_substep
    current_storage: float = river_storage_m3_inertial[r]

    if sideflow_volume < np.float32(0.0):
        abstraction_demand: np.float32 = -sideflow_volume
        available_for_abstraction: np.float32 = max(
            np.float32(current_storage) + net_flow_volume, np.float32(0.0)
        )
        if abstraction_demand > available_for_abstraction:
            over_abstraction_m3_inertial[r] += (
                abstraction_demand - available_for_abstraction
            )
            sideflow_volume = -available_for_abstraction

    new_storage: float = max(
        current_storage + float(net_flow_volume + sideflow_volume), 0.0
    )

    evaporation_volume: np.float32 = (
        evaporation_m3_inertial[r] * inv_dt_macro
    ) * dt_substep
    actual_evaporation: np.float32 = min(evaporation_volume, np.float32(new_storage))
    actual_evaporation_m3_inertial[r] += actual_evaporation
    new_storage = max(new_storage - float(actual_evaporation), 0.0)

    trans_loss_volume: np.float32 = (
        transmission_loss_m3_inertial[r] * inv_dt_macro
    ) * dt_substep
    actual_trans_loss: np.float32 = min(trans_loss_volume, np.float32(new_storage))
    actual_transmission_loss_m3_inertial[r] += actual_trans_loss
    new_storage = max(new_storage - float(actual_trans_loss), 0.0)

    river_storage_m3_inertial[r] = new_storage
    discharge_vol_sum_inertial[r] += outflow_rate * dt_substep

    total_incoming_rate: np.float32 = (
        incoming_kinematic
        + incoming_upstream_inertial
        + incoming_downstream_rev
        + wb_inflow_rate
        + sideflow_in
    )
    total_outgoing_rate: np.float32 = (
        outflow_downstream + rev_outflow_upstream + sideflow_out
    )
    return max(total_incoming_rate, total_outgoing_rate)


@njit(parallel=True, cache=NUMBA_CACHE)
def _run_inertial_substeps_team(
    n_threads: int,
    pinning: TeamPinning,
    barrier: ArrayInt64,
    ranges: TeamRanges,
    substep_count_out: ArrayInt64,
    num_inertial_substeps: int,
    dt_f32: np.float32,
    n_inertial: int,
    substep_discharge_m3_s: ArrayFloat32,
    previous_discharge_m3_s_inertial: ArrayFloat32,
    river_storage_m3_inertial: ArrayFloat64,
    sideflow_m3_inertial: ArrayFloat32,
    evaporation_m3_inertial: ArrayFloat32,
    transmission_loss_m3_inertial: ArrayFloat32,
    over_abstraction_m3_inertial: ArrayFloat32,
    actual_evaporation_m3_inertial: ArrayFloat32,
    actual_transmission_loss_m3_inertial: ArrayFloat32,
    updated_discharge_m3_s_inertial: ArrayFloat32,
    kinematic_inflow_rate: ArrayFloat32,
    geom: InertialGeometry,
    topo: InertialTopology,
    wb: WaterbodyCoupling,
    ret: RetentionCoupling,
    buffers: SubstepBuffers,
    schedule: TeamSchedule,
) -> None:
    """Substep loop of the local inertial routing, run by a team of threads.

    Each thread of the team runs the whole substep loop on its own share of the
    reaches, confluences, waterbodies and retention links, and the threads wait for
    each other at a barrier after each of the four phases of a substep:

    1. Retention limits; release of the waterbodies into their outflow reach;
       momentum equation of every reach. The release needs the new timestep, and
       the momentum equation reads only the level of a waterbody, which was set
       before the release.
    2. Inflow scale of every confluence.
    3. Scaling of the inflows of every confluence, and retention basin intake and
       release. The reach of a retention link is scaled by the thread that routes
       the link, just before the link, and skipped by the confluences
       (TeamSchedule.retention_link_confluence), so that no thread reads or writes
       the discharge of a reach of another thread.
    4. Continuity, stage and CFL timestep of every reach; inflow of this substep
       into the waterbodies (the discharge is final) and their level for the next
       substep. Every thread then takes the minimum timestep over the threads.

    One barrier before the first substep follows the first waterbody levels.

    Every value is computed with the same operations in the same order as in a
    serial loop (see TeamSchedule), so the result does not depend on the number of
    threads or on how the work is divided. Each phase has its own division of the
    work (ranges), which follows the measured busy time of each thread: the bounds
    of a phase are moved by one thread in the phase after it (rebalance_ranges
    from the row of this substep to the row of the next; those of the continuity
    phase in the first phase of the next substep), when the busy times are complete
    and no thread reads the row that is written. The waterbodies follow the reaches
    (TeamSchedule.waterbody_group_reach_offsets).

    Each thread is bound to its own processor core for the duration of the call when
    pinning has masks (team_pinning); the caller calls restore_team_affinity after it.

    ret holds the basin arrays in the order of schedule.retention_basin_order, and
    buffers the two retention limit buffers in that order. See
    run_inertial_substeps for the other arguments; results are written in place,
    the number of substeps to substep_count_out[0].
    """
    gravity_acceleration: np.float32 = np.float32(9.80665)
    sqrt_gravity: np.float32 = np.sqrt(gravity_acceleration)
    min_wet_depth_m: np.float32 = np.float32(1e-4)
    inv_dt_macro: np.float32 = np.float32(1.0) / dt_f32

    # Unpack the containers before the parallel loop.
    geom_inbank = geom.geom_inbank
    geom_cfl = geom.geom_cfl
    geom_floodplain_areas = geom.geom_floodplain_areas
    # flow section: the width profile without the dead storage
    geom_floodplain_flow_areas = geom.geom_floodplain_flow_areas
    geom_floodplain_widths = geom.geom_floodplain_widths
    pit_slope_inertial = geom.pit_slope_inertial

    ds_boundary_type = topo.ds_boundary_type
    ds_stage_idx = topo.ds_stage_idx
    inertial_up_reach_idx = topo.inertial_up_reach_idx
    inertial_up_offsets = topo.inertial_up_offsets
    inertial_up_indices = topo.inertial_up_indices
    confluence_reach_k = topo.confluence_reach_k

    wb_storage_m3 = wb.storage_m3
    wb_prescribed_outflow_m3 = wb.prescribed_outflow_m3
    wb_inflow_m3 = wb.inflow_m3
    wb_outflow_m3 = wb.outflow_m3
    wb_lake_area = wb.lake_area
    wb_lake_factor = wb.lake_factor
    wb_outflow_height = wb.outflow_height
    wb_outflow_bed_elev = wb.outflow_bed_elev
    lake_outflow_target_k = wb.lake_outflow_target_k
    lake_outflow_wb_id = wb.lake_outflow_wb_id

    ret_storage_m3 = ret.storage_m3
    ret_inflow_m3 = ret.inflow_m3
    ret_outflow_m3 = ret.outflow_m3
    ret_max_storage_m3 = ret.max_storage_m3
    inertial_retention_k = ret.inertial_retention_k
    ret_controlled = ret.controlled_retention
    ret_activation_threshold_m3_s = ret.activation_threshold_m3_s
    release_threshold_factor = ret.release_threshold_factor

    stage_buf = buffers.stage_buf
    flow_magnitude_buf = buffers.flow_magnitude_buf
    hydraulic_depth_buf = buffers.hydraulic_depth_buf
    wb_release_volume_substep = buffers.wb_release_volume_substep
    discharge_vol_sum_inertial = buffers.discharge_vol_sum_inertial
    retention_inflow_limit_sub_buf = buffers.retention_inflow_limit_sub_buf
    retention_max_outflow_limit_sub_buf = buffers.retention_max_outflow_limit_sub_buf
    wb_outflow_avail_buf = buffers.wb_outflow_avail_buf
    wb_extra_lateral_accum_m3 = buffers.wb_extra_lateral_accum_m3

    confluence_chain_ds_k = schedule.confluence_chain_ds_k
    waterbody_group_offsets = schedule.waterbody_group_offsets
    waterbody_group_wb_id = schedule.waterbody_group_wb_id
    waterbody_group_target_k = schedule.waterbody_group_target_k
    waterbody_group_reach_offsets = schedule.waterbody_group_reach_offsets
    waterbody_inflow_offsets = schedule.waterbody_inflow_offsets
    waterbody_inflow_reach_k = schedule.waterbody_inflow_reach_k
    retention_group_offsets = schedule.retention_group_offsets
    retention_group_link_idx = schedule.retention_group_link_idx
    retention_link_confluence = schedule.retention_link_confluence
    retention_link_basin = schedule.retention_link_basin
    is_retention_reach = schedule.is_retention_reach

    pin_masks = pinning.masks
    pin_saved_masks = pinning.saved_masks
    pin_state = pinning.state
    pin_mask_words = pinning.mask_words

    momentum_bounds = ranges.momentum
    confluence_bounds = ranges.confluence
    retention_bounds = ranges.retention
    continuity_bounds = ranges.continuity

    n_confluences: int = confluence_reach_k.size
    n_retention_basins: int = ret_max_storage_m3.size
    n_retention_groups: int = retention_group_offsets.size - 1

    discharge_vol_sum_inertial.fill(0.0)
    wb_extra_lateral_accum_m3.fill(0.0)
    wb_release_volume_substep.fill(0.0)

    # Per-thread scratch, TEAM_PAD apart so threads do not share cache lines.
    thread_min_dt: ArrayFloat32 = np.empty(n_threads * TEAM_PAD, dtype=np.float32)
    busy_momentum: ArrayFloat64 = np.zeros(n_threads * TEAM_PAD, dtype=np.float64)
    busy_confluence: ArrayFloat64 = np.zeros(n_threads * TEAM_PAD, dtype=np.float64)
    busy_retention: ArrayFloat64 = np.zeros(n_threads * TEAM_PAD, dtype=np.float64)
    busy_continuity: ArrayFloat64 = np.zeros(n_threads * TEAM_PAD, dtype=np.float64)
    confluence_scale: ArrayFloat32 = np.empty(n_confluences, dtype=np.float32)
    chains: TwoDArrayInt32 = np.empty(
        (n_threads, schedule.max_confluence_chain_length + TEAM_PAD), dtype=np.int32
    )

    # Whether the loop below runs at least one substep.
    has_substeps: bool = bool(dt_f32 > np.float32(1e-4))

    for thread_id in prange(n_threads):
        pin_team_thread(
            pin_masks, pin_saved_masks, pin_state, pin_mask_words, thread_id
        )
        basin_start, basin_end = team_range(n_retention_basins, thread_id, n_threads)
        chain = chains[thread_id]

        dt_substep: np.float32 = dt_f32 / np.float32(num_inertial_substeps)
        t_elapsed: np.float32 = np.float32(0.0)
        substep_count: int = 0
        parity: int = 0
        completed: bool = True

        # Water levels of the waterbodies for the first substep
        if has_substeps:
            for group in range(
                waterbody_group_reach_offsets[continuity_bounds[0, thread_id]],
                waterbody_group_reach_offsets[continuity_bounds[0, thread_id + 1]],
            ):
                for i in range(
                    waterbody_group_offsets[group], waterbody_group_offsets[group + 1]
                ):
                    first_wb_id: int = waterbody_group_wb_id[i]
                    stage_buf[n_inertial + first_wb_id] = _waterbody_stage(
                        first_wb_id,
                        wb_storage_m3,
                        wb_lake_area,
                        wb_outflow_height,
                        wb_outflow_bed_elev,
                    )
            completed = barrier_wait(barrier, n_threads)

        while completed and t_elapsed < dt_f32:
            time_remaining: np.float32 = dt_f32 - t_elapsed
            if time_remaining <= np.float32(1e-4):
                break

            if dt_substep >= time_remaining or (
                time_remaining - dt_substep <= np.float32(1e-3)
            ):
                dt_substep = time_remaining

            inv_dt_substep: np.float32 = np.float32(1.0) / dt_substep
            g_dt_substep: np.float32 = gravity_acceleration * dt_substep
            substep_fraction_f32: np.float32 = dt_substep / dt_f32
            # float() of a float32 stays a float32 in numba
            substep_fraction_f64: float = float(substep_fraction_f32)

            # The bounds of this substep. Those of the continuity phase are read
            # in that phase: they are moved in phase 1.
            momentum_start: int = momentum_bounds[parity, thread_id]
            momentum_end: int = momentum_bounds[parity, thread_id + 1]
            confluence_start: int = confluence_bounds[parity, thread_id]
            confluence_end: int = confluence_bounds[parity, thread_id + 1]
            retention_start: int = retention_bounds[parity, thread_id]
            retention_end: int = retention_bounds[parity, thread_id + 1]

            # 1. Retention limits, waterbody releases and the momentum equation
            start_time: int = cycle_counter()
            if substep_count > 0 and thread_id == 3 % n_threads:
                rebalance_ranges(
                    continuity_bounds,
                    busy_continuity,
                    1 - parity,
                    n_threads,
                    n_inertial,
                )
            for i in range(basin_start, basin_end):
                ret_in_lim: np.float32 = np.float32(0.20) * ret_max_storage_m3[i]
                ret_out_lim: np.float32 = np.float32(0.05) * ret_max_storage_m3[i]
                retention_inflow_limit_sub_buf[i] = (
                    np.float64(ret_in_lim) * substep_fraction_f64
                )
                retention_max_outflow_limit_sub_buf[i] = (
                    np.float64(ret_out_lim) * substep_fraction_f64
                )
            for group in range(
                waterbody_group_reach_offsets[momentum_start],
                waterbody_group_reach_offsets[momentum_end],
            ):
                target_reach: int = waterbody_group_target_k[group]
                if target_reach >= 0:
                    wb_release_volume_substep[target_reach] = np.float32(0.0)
                for i in range(
                    waterbody_group_offsets[group], waterbody_group_offsets[group + 1]
                ):
                    _release_waterbody_substep(
                        waterbody_group_wb_id[i],
                        target_reach,
                        substep_fraction_f64,
                        dt_substep,
                        wb_storage_m3,
                        wb_prescribed_outflow_m3,
                        wb_outflow_m3,
                        wb_lake_area,
                        wb_lake_factor,
                        wb_outflow_height,
                        wb_outflow_avail_buf,
                        wb_release_volume_substep,
                        wb_extra_lateral_accum_m3,
                    )
            for reach_idx in range(momentum_start, momentum_end):
                substep_discharge_m3_s[reach_idx] = _solve_reach_momentum(
                    reach_idx,
                    n_inertial,
                    substep_discharge_m3_s,
                    river_storage_m3_inertial,
                    ds_boundary_type,
                    ds_stage_idx,
                    inertial_up_reach_idx,
                    inertial_up_offsets,
                    inertial_up_indices,
                    geom_inbank,
                    geom_floodplain_flow_areas,
                    geom_floodplain_widths,
                    pit_slope_inertial,
                    stage_buf,
                    lake_outflow_target_k,
                    lake_outflow_wb_id,
                    g_dt_substep,
                    inv_dt_substep,
                    sqrt_gravity,
                    min_wet_depth_m,
                )
            busy_momentum[thread_id * TEAM_PAD] = float(cycle_counter() - start_time)
            if not barrier_wait(barrier, n_threads):
                completed = False
                break

            # 2. Inflow limits at confluences, computed before any is applied
            start_time = cycle_counter()
            if thread_id == 0:
                rebalance_ranges(
                    momentum_bounds, busy_momentum, parity, n_threads, n_inertial
                )
            for conf_i in range(confluence_start, confluence_end):
                confluence_scale[conf_i] = _limited_confluence_inflow_scale(
                    confluence_reach_k[conf_i],
                    chain,
                    substep_discharge_m3_s,
                    confluence_chain_ds_k,
                    stage_buf,
                    inertial_up_reach_idx,
                    inertial_up_offsets,
                    inertial_up_indices,
                    kinematic_inflow_rate,
                    geom_inbank,
                    geom_floodplain_areas,
                    geom_floodplain_widths,
                    dt_substep,
                )
            busy_confluence[thread_id * TEAM_PAD] = float(cycle_counter() - start_time)
            if not barrier_wait(barrier, n_threads):
                completed = False
                break

            # 3. Apply the confluence limits; retention basin diversions and releases
            if thread_id == 1 % n_threads:
                rebalance_ranges(
                    confluence_bounds, busy_confluence, parity, n_threads, n_confluences
                )
            for conf_i in range(confluence_start, confluence_end):
                _apply_confluence_inflow_scale(
                    confluence_reach_k[conf_i],
                    confluence_scale[conf_i],
                    substep_discharge_m3_s,
                    inertial_up_reach_idx,
                    inertial_up_offsets,
                    inertial_up_indices,
                    is_retention_reach,
                )
            start_time = cycle_counter()
            for group in range(retention_start, retention_end):
                for i in range(
                    retention_group_offsets[group], retention_group_offsets[group + 1]
                ):
                    link_idx: int = retention_group_link_idx[i]
                    link_reach: int = inertial_retention_k[link_idx]
                    _scale_retention_link_outflow(
                        link_idx,
                        link_reach,
                        confluence_scale,
                        retention_link_confluence,
                        substep_discharge_m3_s,
                    )
                    _route_retention_link(
                        link_reach,
                        retention_link_basin[link_idx],
                        substep_discharge_m3_s,
                        previous_discharge_m3_s_inertial,
                        sideflow_m3_inertial,
                        river_storage_m3_inertial,
                        ret_storage_m3,
                        ret_inflow_m3,
                        ret_outflow_m3,
                        ret_max_storage_m3,
                        ret_controlled,
                        ret_activation_threshold_m3_s,
                        release_threshold_factor,
                        retention_inflow_limit_sub_buf,
                        retention_max_outflow_limit_sub_buf,
                        substep_fraction_f32,
                        inv_dt_substep,
                        dt_substep,
                    )
            busy_retention[thread_id * TEAM_PAD] = float(cycle_counter() - start_time)
            if not barrier_wait(barrier, n_threads):
                completed = False
                break

            # 4. Continuity, stage and CFL timestep; inflow into the waterbodies
            continuity_start: int = continuity_bounds[parity, thread_id]
            continuity_end: int = continuity_bounds[parity, thread_id + 1]
            start_time = cycle_counter()
            if thread_id == 2 % n_threads:
                rebalance_ranges(
                    retention_bounds,
                    busy_retention,
                    parity,
                    n_threads,
                    n_retention_groups,
                )
            # Three loops over the reaches of the thread: storage, stage, CFL. A
            # reach reads only its own storage and the discharges, which no thread
            # writes in this phase, so the result is that of one loop.
            for reach_idx in range(continuity_start, continuity_end):
                flow_magnitude_buf[reach_idx] = _update_reach_storage(
                    reach_idx,
                    substep_discharge_m3_s,
                    kinematic_inflow_rate,
                    sideflow_m3_inertial,
                    evaporation_m3_inertial,
                    transmission_loss_m3_inertial,
                    river_storage_m3_inertial,
                    over_abstraction_m3_inertial,
                    actual_evaporation_m3_inertial,
                    actual_transmission_loss_m3_inertial,
                    inertial_up_reach_idx,
                    inertial_up_offsets,
                    inertial_up_indices,
                    wb_release_volume_substep,
                    discharge_vol_sum_inertial,
                    dt_substep,
                    inv_dt_substep,
                    inv_dt_macro,
                )
            for reach_idx in range(continuity_start, continuity_end):
                reach_stage, reach_hydraulic_depth = _compute_reach_stage_and_cfl_depth(
                    reach_idx,
                    np.float32(river_storage_m3_inertial[reach_idx]),
                    geom_inbank,
                    geom_floodplain_areas,
                    geom_floodplain_widths,
                )
                stage_buf[reach_idx] = reach_stage
                hydraulic_depth_buf[reach_idx] = reach_hydraulic_depth
            min_dt: np.float32 = dt_f32
            for reach_idx in range(continuity_start, continuity_end):
                reach_dt: np.float32 = _reach_cfl_dt_if_below(
                    reach_idx=reach_idx,
                    total_flow_rate=flow_magnitude_buf[reach_idx],
                    h_vol=hydraulic_depth_buf[reach_idx],
                    geom_inbank=geom_inbank,
                    geom_cfl=geom_cfl,
                    dt_f32=dt_f32,
                    geom_floodplain_widths=geom_floodplain_widths,
                    bound=min_dt,
                )
                if reach_dt < min_dt:
                    min_dt = reach_dt
            # The level is only needed when another substep follows (the same test
            # as at the start of the loop).
            t_next: np.float32 = t_elapsed + dt_substep
            another_substep: bool = bool(
                t_next < dt_f32 and not (dt_f32 - t_next <= np.float32(1e-4))
            )
            for group in range(
                waterbody_group_reach_offsets[continuity_start],
                waterbody_group_reach_offsets[continuity_end],
            ):
                for i in range(
                    waterbody_group_offsets[group], waterbody_group_offsets[group + 1]
                ):
                    wb_id: int = waterbody_group_wb_id[i]
                    _add_waterbody_inflow(
                        wb_id,
                        dt_substep,
                        substep_discharge_m3_s,
                        waterbody_inflow_offsets,
                        waterbody_inflow_reach_k,
                        wb_inflow_m3,
                        wb_storage_m3,
                    )
                    if another_substep:
                        stage_buf[n_inertial + wb_id] = _waterbody_stage(
                            wb_id,
                            wb_storage_m3,
                            wb_lake_area,
                            wb_outflow_height,
                            wb_outflow_bed_elev,
                        )
            thread_min_dt[thread_id * TEAM_PAD] = min_dt
            busy_continuity[thread_id * TEAM_PAD] = float(cycle_counter() - start_time)
            if not barrier_wait(barrier, n_threads):
                completed = False
                break

            parity = 1 - parity

            min_dt_next: np.float32 = dt_f32
            for other_thread in range(n_threads):
                if thread_min_dt[other_thread * TEAM_PAD] < min_dt_next:
                    min_dt_next = thread_min_dt[other_thread * TEAM_PAD]

            t_elapsed += dt_substep
            substep_count += 1

            if t_elapsed < dt_f32:
                dt_substep = min_dt_next

        if completed:
            # Average discharge over the routing timestep
            reach_start, reach_end = team_range(n_inertial, thread_id, n_threads)
            for reach_idx in range(reach_start, reach_end):
                updated_discharge_m3_s_inertial[reach_idx] = (
                    discharge_vol_sum_inertial[reach_idx] * inv_dt_macro
                )
            if thread_id == 0:
                substep_count_out[0] = substep_count
                # Leave the latest bounds in row 0 for the next call (no thread uses
                # the bounds after the last barrier). After the last substep the
                # row of `parity` is the latest of the first three phases, the
                # other row that of the continuity phase.
                if parity == 1:
                    for k in range(n_threads + 1):
                        momentum_bounds[0, k] = momentum_bounds[1, k]
                        confluence_bounds[0, k] = confluence_bounds[1, k]
                        retention_bounds[0, k] = retention_bounds[1, k]
                elif substep_count > 0:
                    for k in range(n_threads + 1):
                        continuity_bounds[0, k] = continuity_bounds[1, k]
        unpin_team_thread(
            pin_masks, pin_saved_masks, pin_state, pin_mask_words, thread_id
        )


def run_inertial_substeps(
    num_inertial_substeps: int,
    dt_f32: np.float32,
    n_inertial: int,
    substep_discharge_m3_s: ArrayFloat32,
    previous_discharge_m3_s_inertial: ArrayFloat32,
    river_storage_m3_inertial: ArrayFloat64,
    sideflow_m3_inertial: ArrayFloat32,
    evaporation_m3_inertial: ArrayFloat32,
    transmission_loss_m3_inertial: ArrayFloat32,
    over_abstraction_m3_inertial: ArrayFloat32,
    actual_evaporation_m3_inertial: ArrayFloat32,
    actual_transmission_loss_m3_inertial: ArrayFloat32,
    updated_discharge_m3_s_inertial: ArrayFloat32,
    kinematic_inflow_rate: ArrayFloat32,
    geom: InertialGeometry,
    topo: InertialTopology,
    wb: WaterbodyCoupling,
    ret: RetentionCoupling,
    buffers: SubstepBuffers,
    schedule: TeamSchedule,
    ranges: TeamRanges,
    initialize_stages: bool = True,
) -> int:
    """Advances local inertial routing over one routing timestep in adaptive substeps.

    Per substep: waterbody levels and releases, the momentum equation, the forward
    inflow limiter at confluences, retention basin diversions and releases, and
    continuity, stage and the CFL timestep of the next substep; the inflow into
    downstream waterbodies is added after each substep. The substeps run on a team
    of threads (see _run_inertial_substeps_team), one for each share in ranges; the
    result does not depend on the number of threads.

    Args:
        num_inertial_substeps: Initial number of sub-timesteps predicted by macro CFL.
        dt_f32: Macro routing timestep duration (seconds).
        n_inertial: Number of reaches routed with local inertial equations.
        substep_discharge_m3_s: Primary discharge array (m³/s).
        previous_discharge_m3_s_inertial: Reach discharge from previous macro timestep (m³/s).
        river_storage_m3_inertial: Primary reach water storage volume array (m³).
        sideflow_m3_inertial: Macro-timestep lateral sideflow volume (m³).
        evaporation_m3_inertial: Macro-timestep potential channel evaporation volume (m³).
        transmission_loss_m3_inertial: Macro-timestep potential river transmission loss volume (m³).
        over_abstraction_m3_inertial: Accumulator tracking unfulfilled abstraction deficit volume (m³).
        actual_evaporation_m3_inertial: Accumulator tracking actual volume evaporated from channel (m³).
        actual_transmission_loss_m3_inertial: Accumulator tracking actual volume lost to groundwater (m³).
        updated_discharge_m3_s_inertial: Output array storing timestep-averaged reach discharge (m³/s).
        kinematic_inflow_rate: Upstream inflow rates from kinematic domain (m³/s).
        geom: Static channel and floodplain geometry lookup tables.
        topo: Network connectivity and topological ordering structure.
        wb: Waterbody coupling parameters, links, and storage state arrays.
        ret: Flood retention basin state arrays, capacities, and control parameters.
        buffers: Pre-allocated workspace scratch buffers.
        schedule: Work tables of the thread team, from build_team_schedule.
        ranges: Shares of the threads of the team, from new_team_ranges and kept
            between calls (updated in place). Its number of threads is the size of
            the team; numba must have exactly this many threads when it is above 1.
        initialize_stages: Whether to calculate reach stages from storage initially
            (set False if already computed in macro CFL).

    Returns:
        Total number of internal adaptive substeps executed. A thread that did not
        reach a barrier, or that could not be bound to its core or released from it,
        raises a RuntimeError (raise_if_aborted, restore_team_affinity).

    Raises:
        ValueError: If the schedule was built for another number of retention basins,
            or the ranges for another network.
    """
    n_threads: int = ranges.momentum.shape[1] - 1
    check_team_size(n_threads)
    basin_order: ArrayInt32 = schedule.retention_basin_order
    if basin_order.size != ret.max_storage_m3.size:
        raise ValueError(
            f"The team schedule was built for {basin_order.size} retention basins, "
            f"but there are {ret.max_storage_m3.size}."
        )
    sizes: tuple[int, int, int, int] = (
        n_inertial,
        topo.confluence_reach_k.size,
        schedule.retention_group_offsets.size - 1,
        n_inertial,
    )
    for name, bounds, size in zip(ranges._fields, ranges, sizes):
        if bounds.shape != (2, n_threads + 1) or bounds[0, -1] != size:
            raise ValueError(
                f"The {name} ranges of the team were not made for this network and "
                f"{n_threads} threads ({size} items): use new_team_ranges."
            )
    if initialize_stages:
        _compute_stage_from_storage_inertial(
            n_inertial,
            river_storage_m3_inertial,
            geom.geom_inbank,
            buffers.stage_buf,
            geom.geom_floodplain_areas,
            geom.geom_floodplain_widths,
        )
    # The team gets the retention basins in the order in which its threads use them
    # (copies of these small arrays), so that threads do not write to basins that
    # share a cache line.
    team_ret: RetentionCoupling = ret._replace(
        storage_m3=ret.storage_m3[basin_order],
        inflow_m3=ret.inflow_m3[basin_order],
        outflow_m3=ret.outflow_m3[basin_order],
        max_storage_m3=ret.max_storage_m3[basin_order],
        controlled_retention=ret.controlled_retention[basin_order],
        activation_threshold_m3_s=ret.activation_threshold_m3_s[basin_order],
    )
    team_buffers: SubstepBuffers = buffers._replace(
        retention_inflow_limit_sub_buf=buffers.retention_inflow_limit_sub_buf[
            basin_order
        ],
        retention_max_outflow_limit_sub_buf=buffers.retention_max_outflow_limit_sub_buf[
            basin_order
        ],
    )
    barrier: ArrayInt64 = new_barrier()
    substep_count: ArrayInt64 = np.zeros(1, dtype=np.int64)
    # Each thread on its own processor core during the call, where that is possible.
    pinning: TeamPinning = team_pinning(n_threads)
    try:
        _run_inertial_substeps_team(
            n_threads,
            pinning,
            barrier,
            ranges,
            substep_count,
            num_inertial_substeps,
            dt_f32,
            n_inertial,
            substep_discharge_m3_s,
            previous_discharge_m3_s_inertial,
            river_storage_m3_inertial,
            sideflow_m3_inertial,
            evaporation_m3_inertial,
            transmission_loss_m3_inertial,
            over_abstraction_m3_inertial,
            actual_evaporation_m3_inertial,
            actual_transmission_loss_m3_inertial,
            updated_discharge_m3_s_inertial,
            kinematic_inflow_rate,
            geom,
            topo,
            wb,
            team_ret,
            team_buffers,
            schedule,
        )
        raise_if_aborted(barrier)
        ret.storage_m3[basin_order] = team_ret.storage_m3
        ret.inflow_m3[basin_order] = team_ret.inflow_m3
        ret.outflow_m3[basin_order] = team_ret.outflow_m3
        buffers.retention_inflow_limit_sub_buf[basin_order] = (
            team_buffers.retention_inflow_limit_sub_buf
        )
        buffers.retention_max_outflow_limit_sub_buf[basin_order] = (
            team_buffers.retention_max_outflow_limit_sub_buf
        )
    finally:
        # after the results are complete: an error of the pinning does not affect them
        restore_team_affinity(pinning)
    return int(substep_count[0])
