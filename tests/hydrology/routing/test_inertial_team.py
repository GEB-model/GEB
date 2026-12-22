"""Tests for the thread-team local inertial substep kernel.

The team kernel shares the serial loops of a substep (confluences, waterbodies,
retention links) over threads with the tables of build_team_schedule. These tests
compare it, at several thread counts, with a serial loop over the same per-item
functions in the original order, on a network that has every case the tables
handle: chains of confluences that limit each other, a confluence with kinematic
inflow, several reaches flowing into a lake, a lake with two outflow links, two lakes
releasing into one reach, a waterbody without outflow link, and retention links that
are not in the order of their reach.

The two exact shortcuts of the kernel (the confluence limit that is decided from a
lower bound of the room, the CFL timestep that is skipped when it cannot lower the
running minimum) are compared with the full computation on random and edge inputs.
"""

import copy
import os

import numba
import numpy as np
import pytest
from numba import njit

from geb.geb_types import ArrayFloat32, ArrayFloat64, ArrayInt32, TwoDArrayFloat32
from geb.hydrology.routing.geometry import (
    FLOODPLAIN_PROFILE_DEPTHS,
    GEOM_CFL_CONSTANT,
    GEOM_CFL_MANNING_COEFFICIENT,
    GEOM_IN_BED_ELEVATION,
    InertialGeometry,
    build_inertial_geometry,
)
from geb.hydrology.routing.inertial_kernel import (
    SubstepBuffers,
    _apply_confluence_inflow_scale,
    _compute_reach_stage_and_cfl_depth,
    _compute_stage_from_storage_inertial,
    _confluence_inflow_scale,
    _evaluate_reach_cfl_dt_from_depth,
    _reach_cfl_dt_if_below,
    _reach_room_for_stage_rise_m3,
    _release_waterbody_substep,
    _route_retention_link,
    _solve_reach_momentum,
    _waterbody_stage,
    run_inertial_substeps,
)
from geb.hydrology.routing.solver import (
    Q_POW_0_6_UPPER_BY_EXPONENT,
    as_unsigned_index,
    evaluate_discharge_pow_0_6,
    float32_exponent_bits,
)
from geb.hydrology.routing.topology import (
    BOUNDARY_INTERNAL,
    BOUNDARY_LAKE,
    BOUNDARY_OCEAN,
    BOUNDARY_PIT,
    InertialTopology,
    RetentionCoupling,
    RetentionLinks,
    TeamRanges,
    TeamSchedule,
    WaterbodyCoupling,
    WaterbodyLinks,
    build_team_schedule,
    new_team_ranges,
)

# Downstream reach of each reach (-1: outlet or lake) and the boundary types.
# Reach indices are chosen so that downstream confluences come first in the
# confluence order: 5 -> 3 -> 1 -> 0 and 9 -> 2 -> 0 are chains of confluences.
DOWNSTREAM: list[int] = [-1, 0, 0, 1, 1, 3, 3, 5, 5, 2, 9, 2, -1, -1, -1]
BOUNDARY: list[int] = [BOUNDARY_PIT] + [BOUNDARY_INTERNAL] * 11 + [BOUNDARY_LAKE] * 2
BOUNDARY += [BOUNDARY_OCEAN]
LAKE_OF_REACH: dict[int, int] = {12: 0, 13: 0}
N_REACHES: int = len(DOWNSTREAM)
N_WATERBODIES: int = 3
N_RETENTION_BASINS: int = 4


def _build_topology() -> InertialTopology:
    """Builds the inertial topology of the test network.

    Returns:
        The topology.
    """
    upstream: list[list[int]] = [[] for _ in range(N_REACHES)]
    for reach, downstream in enumerate(DOWNSTREAM):
        if downstream >= 0:
            upstream[downstream].append(reach)
    offsets: list[int] = [0]
    indices: list[int] = []
    up_reach_idx: ArrayInt32 = np.full(N_REACHES, -1, dtype=np.int32)
    for reach in range(N_REACHES):
        start: int = len(indices)
        indices.extend(upstream[reach])
        if len(upstream[reach]) == 1:
            up_reach_idx[reach] = upstream[reach][0]
        elif len(upstream[reach]) > 1:
            up_reach_idx[reach] = -(start + 2)
        offsets.append(len(indices))
    ds_stage_idx: ArrayInt32 = np.full(N_REACHES, -1, dtype=np.int32)
    for reach, downstream in enumerate(DOWNSTREAM):
        if downstream >= 0:
            ds_stage_idx[reach] = downstream
        elif reach in LAKE_OF_REACH:
            ds_stage_idx[reach] = N_REACHES + LAKE_OF_REACH[reach]
    # Confluences: several inertial upstream reaches, or reach 9 with kinematic inflow.
    confluences: ArrayInt32 = np.array(
        [r for r in range(N_REACHES) if len(upstream[r]) > 1 or r == 9],
        dtype=np.int32,
    )
    return InertialTopology(
        inertial_up_offsets=np.array(offsets, dtype=np.int32),
        inertial_up_indices=np.array(indices, dtype=np.int32),
        inertial_up_reach_idx=up_reach_idx,
        ds_boundary_type=np.array(BOUNDARY, dtype=np.int32),
        ds_inertial_k=np.array(DOWNSTREAM, dtype=np.int32),
        ds_stage_idx=ds_stage_idx,
        ds_bed_elevation=np.zeros(N_REACHES, dtype=np.float32),
        confluence_reach_k=confluences,
    )


def _build_geometry() -> InertialGeometry:
    """Builds the channel geometry of the test network: bed falls downstream.

    Returns:
        The geometry.
    """
    depth_to_outlet: list[int] = []
    for reach in range(N_REACHES):
        steps: int = 0
        current: int = reach
        while DOWNSTREAM[current] >= 0:
            current = DOWNSTREAM[current]
            steps += 1
        depth_to_outlet.append(steps)
    bed: ArrayFloat32 = np.array(depth_to_outlet, dtype=np.float32) * np.float32(0.5)
    bed += np.float32(1.0)
    bed[[12, 13]] = 6.0  # above the level of lake 0, which they flow into
    ds_bed: ArrayFloat32 = np.array(
        [bed[d] if d >= 0 else bed[r] - 0.5 for r, d in enumerate(DOWNSTREAM)],
        dtype=np.float32,
    )
    length: ArrayFloat32 = np.full(N_REACHES, 1000.0, dtype=np.float32)
    width: ArrayFloat32 = np.linspace(20.0, 5.0, N_REACHES).astype(np.float32)
    bankfull_depth: ArrayFloat32 = np.full(N_REACHES, 1.5, dtype=np.float32)
    profile: np.ndarray = np.zeros((N_REACHES, 10), dtype=np.float32)
    for k, depth in enumerate(FLOODPLAIN_PROFILE_DEPTHS):
        profile[:, k] = width + np.float32(200.0) + np.float32(20.0 * depth)
    return build_inertial_geometry(
        river_length=length,
        river_width=width,
        shape_exponent=np.full(N_REACHES, 0.5, dtype=np.float32),
        bankfull_depth=bankfull_depth,
        bed_elevation=bed,
        ds_bed_elevation=ds_bed,
        interface_bed_elevation_max=np.maximum(bed, ds_bed),
        manning_n_sq=np.full(N_REACHES, 0.03**2, dtype=np.float32),
        floodplain_manning_n=np.full(N_REACHES, 0.06, dtype=np.float32),
        inv_dx_interface=np.full(N_REACHES, 1.0 / 1000.0, dtype=np.float32),
        pit_slope=np.full(N_REACHES, 5e-4, dtype=np.float32),
        floodplain_side_slope_m_per_m=np.full(N_REACHES, 10.0, dtype=np.float32),
        floodplain_profile_widths=profile,
        floodplain_dead_storage_areas=np.zeros_like(profile),
        levee_depth=bankfull_depth,
    )


WATERBODY_LINKS: WaterbodyLinks = WaterbodyLinks(
    inertial_wb_ds_k=np.array([12, 13], dtype=np.int32),
    inertial_wb_ds_id=np.array([0, 0], dtype=np.int32),
    # lake 0 has two outflow links (7 and 8); lakes 0 and 1 both release into 8
    lake_outflow_target_k=np.array([8, 7, 8], dtype=np.int32),
    lake_outflow_wb_id=np.array([0, 0, 1], dtype=np.int32),
    wb_to_wb_src_wb=np.zeros(0, dtype=np.int32),
    wb_to_wb_tgt_wb=np.zeros(0, dtype=np.int32),
    wb_terminal_wb_ids=np.zeros(0, dtype=np.int32),
)
# basins 0, 1 and 2 at reaches 4, 10 and 6 (not in reach order); basin 3 has no link
RETENTION_LINKS: RetentionLinks = RetentionLinks(
    inertial_retention_k=np.array([4, 10, 6], dtype=np.int32),
    inertial_retention_id=np.array([0, 1, 2], dtype=np.int32),
)


def _build_state() -> dict:
    """Builds the arguments of run_inertial_substeps (without schedule and threads).

    Returns:
        Keyword arguments.
    """
    rng: np.random.Generator = np.random.default_rng(42)
    n: int = N_REACHES
    sideflow: ArrayFloat32 = rng.uniform(0.0, 3000.0, n).astype(np.float32)
    sideflow[[3, 11]] = -5000.0  # abstraction
    # Kinematic inflow into the confluences leaves little room for the inertial
    # tributaries, so the confluence limiter acts (also along the chains).
    kinematic: ArrayFloat32 = np.zeros(n, dtype=np.float32)
    kinematic[[0, 1, 2, 3, 5, 9]] = 60.0
    kinematic[7] = 1.0
    wb: WaterbodyCoupling = WaterbodyCoupling(
        storage_m3=np.array([2.2e6, 1.0e6, 5.0e5], dtype=np.float64),
        prescribed_outflow_m3=np.array([np.nan, 4000.0, np.nan], dtype=np.float32),
        inflow_m3=np.zeros(N_WATERBODIES, dtype=np.float32),
        outflow_m3=np.zeros(N_WATERBODIES, dtype=np.float32),
        lake_area=np.array([1e6, 5e5, 2e5], dtype=np.float32),
        lake_factor=np.array([5.0, 3.0, 2.0], dtype=np.float32),
        outflow_height=np.array([2.0, 1.0, 1.0], dtype=np.float32),
        outflow_bed_elev=np.array([3.0, 3.0, 2.0], dtype=np.float32),
        **WATERBODY_LINKS._asdict(),
    )
    ret: RetentionCoupling = RetentionCoupling(
        storage_m3=np.array([0.0, 100.0, 50.0, 25.0], dtype=np.float32),
        inflow_m3=np.zeros(N_RETENTION_BASINS, dtype=np.float32),
        outflow_m3=np.zeros(N_RETENTION_BASINS, dtype=np.float32),
        max_storage_m3=np.array([5e4, 2e4, 1e4, 3e4], dtype=np.float32),
        inertial_retention_k=RETENTION_LINKS.inertial_retention_k,
        inertial_retention_id=RETENTION_LINKS.inertial_retention_id,
        controlled_retention=np.array([False, True, False, True]),
        activation_threshold_m3_s=np.array([0.5, 0.5, 0.2, 0.3], dtype=np.float32),
        release_threshold_factor=np.float32(0.5),
    )
    buffers: SubstepBuffers = SubstepBuffers(
        stage_buf=np.zeros(n + N_WATERBODIES, dtype=np.float32),
        min_dt_buf=np.zeros(n, dtype=np.float32),
        flow_magnitude_buf=np.zeros(n, dtype=np.float32),
        hydraulic_depth_buf=np.zeros(n, dtype=np.float32),
        wb_release_volume_substep=np.zeros(n, dtype=np.float32),
        total_flow_rate_buf=np.zeros(n, dtype=np.float32),
        discharge_vol_sum_inertial=np.zeros(n, dtype=np.float32),
        retention_inflow_limit_sub_buf=np.zeros(N_RETENTION_BASINS, dtype=np.float64),
        retention_max_outflow_limit_sub_buf=np.zeros(
            N_RETENTION_BASINS, dtype=np.float64
        ),
        wb_outflow_avail_buf=np.zeros(N_WATERBODIES, dtype=np.float64),
        wb_extra_lateral_accum_m3=np.zeros(n, dtype=np.float64),
        terminal_wb_outflow_accum_m3=np.zeros(1, dtype=np.float32),
        substep_discharge_inertial=np.zeros(n, dtype=np.float32),
        kinematic_inflow_rate_inertial=kinematic,
    )
    discharge: ArrayFloat32 = rng.uniform(1.0, 30.0, n).astype(np.float32)
    # high flows from the headwaters into the confluences, which then limit them
    discharge[[7, 8, 6, 4, 10, 11]] = 60.0
    return {
        "num_inertial_substeps": 20,
        "dt_f32": np.float32(3600.0),
        "n_inertial": n,
        "substep_discharge_m3_s": discharge,
        "previous_discharge_m3_s_inertial": discharge * np.float32(0.8),
        "river_storage_m3_inertial": rng.uniform(1e3, 4e4, n).astype(np.float64),
        "sideflow_m3_inertial": sideflow,
        "evaporation_m3_inertial": np.full(n, 50.0, dtype=np.float32),
        "transmission_loss_m3_inertial": np.full(n, 100.0, dtype=np.float32),
        "over_abstraction_m3_inertial": np.zeros(n, dtype=np.float32),
        "actual_evaporation_m3_inertial": np.zeros(n, dtype=np.float32),
        "actual_transmission_loss_m3_inertial": np.zeros(n, dtype=np.float32),
        "updated_discharge_m3_s_inertial": np.zeros(n, dtype=np.float32),
        "kinematic_inflow_rate": kinematic,
        "geom": _build_geometry(),
        "topo": _build_topology(),
        "wb": wb,
        "ret": ret,
        "buffers": buffers,
    }


@njit
def _update_reach_continuity_and_cfl_in_one_loop(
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
    geom_inbank: TwoDArrayFloat32,
    geom_floodplain_areas: TwoDArrayFloat32,
    geom_floodplain_widths: TwoDArrayFloat32,
    geom_cfl: TwoDArrayFloat32,
    wb_release_volume_substep: ArrayFloat32,
    discharge_vol_sum_inertial: ArrayFloat32,
    stage_buf: ArrayFloat32,
    dt_substep: np.float32,
    dt_f32: np.float32,
    inv_dt_substep: np.float32,
    inv_dt_macro: np.float32,
    cfl_bound: np.float32,
) -> np.float32:
    """Storage, stage and CFL timestep of one reach in one go.

    The continuity update as it was before the team kernel split it into three loops
    over the reaches (storage, stage, CFL timestep); kept here as the reference.

    Returns:
        The CFL timestep of the reach, or the bound if it cannot be below it (s).
    """
    r: np.uintp = as_unsigned_index(reach_idx)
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

    reach_volume: np.float32 = np.float32(new_storage)
    stage: np.float32
    h_vol: np.float32
    stage, h_vol = _compute_reach_stage_and_cfl_depth(
        reach_idx,
        reach_volume,
        geom_inbank,
        geom_floodplain_areas,
        geom_floodplain_widths,
    )
    stage_buf[r] = stage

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
    flow_mag: np.float32 = max(total_incoming_rate, total_outgoing_rate)
    return _reach_cfl_dt_if_below(
        reach_idx=reach_idx,
        total_flow_rate=flow_mag,
        h_vol=h_vol,
        geom_inbank=geom_inbank,
        geom_cfl=geom_cfl,
        dt_f32=dt_f32,
        geom_floodplain_widths=geom_floodplain_widths,
        bound=cfl_bound,
    )


@njit
def _serial_reference(
    num_inertial_substeps: int,
    dt_f32: np.float32,
    n_inertial: int,
    substep_discharge_m3_s: np.ndarray,
    previous_discharge_m3_s_inertial: np.ndarray,
    river_storage_m3_inertial: np.ndarray,
    sideflow_m3_inertial: np.ndarray,
    evaporation_m3_inertial: np.ndarray,
    transmission_loss_m3_inertial: np.ndarray,
    over_abstraction_m3_inertial: np.ndarray,
    actual_evaporation_m3_inertial: np.ndarray,
    actual_transmission_loss_m3_inertial: np.ndarray,
    updated_discharge_m3_s_inertial: np.ndarray,
    kinematic_inflow_rate: np.ndarray,
    geom: InertialGeometry,
    topo: InertialTopology,
    wb: WaterbodyCoupling,
    ret: RetentionCoupling,
    buffers: SubstepBuffers,
    counts: np.ndarray,
) -> int:
    """Substep loop in the original serial order, from the same per-item functions.

    Waterbody levels for all waterbodies, then releases in link order; confluences in
    order, each limit applied at once; retention links in link order; inflow into
    waterbodies after each substep in link order.

    counts[0] counts the limited confluences; counts[1] those whose own outflow was
    limited earlier in the same substep (the chains the team recomputes); counts[2]
    the limited inflows from a reach with a retention link (which the team scales
    with the link).

    Returns:
        Number of substeps.
    """
    gravity: np.float32 = np.float32(9.80665)
    sqrt_gravity: np.float32 = np.sqrt(gravity)
    inv_dt_macro: np.float32 = np.float32(1.0) / dt_f32
    buffers.discharge_vol_sum_inertial.fill(0.0)
    buffers.wb_extra_lateral_accum_m3.fill(0.0)
    buffers.wb_release_volume_substep.fill(0.0)
    limited: np.ndarray = np.zeros(n_inertial, dtype=np.bool_)
    skip_no_reach: np.ndarray = np.zeros(n_inertial, dtype=np.bool_)
    has_retention_link: np.ndarray = np.zeros(n_inertial, dtype=np.bool_)
    has_retention_link[ret.inertial_retention_k] = True
    dt_substep: np.float32 = dt_f32 / np.float32(num_inertial_substeps)
    t_elapsed: np.float32 = np.float32(0.0)
    substep_count: int = 0
    while t_elapsed < dt_f32:
        time_remaining: np.float32 = dt_f32 - t_elapsed
        if time_remaining <= np.float32(1e-4):
            break
        if dt_substep >= time_remaining or (
            time_remaining - dt_substep <= np.float32(1e-3)
        ):
            dt_substep = time_remaining
        inv_dt_substep: np.float32 = np.float32(1.0) / dt_substep
        substep_fraction_f32: np.float32 = dt_substep / dt_f32
        substep_fraction_f64: float = float(substep_fraction_f32)
        for i in range(ret.max_storage_m3.size):
            buffers.retention_inflow_limit_sub_buf[i] = (
                np.float64(np.float32(0.20) * ret.max_storage_m3[i])
                * substep_fraction_f64
            )
            buffers.retention_max_outflow_limit_sub_buf[i] = (
                np.float64(np.float32(0.05) * ret.max_storage_m3[i])
                * substep_fraction_f64
            )
        buffers.wb_release_volume_substep.fill(0.0)
        for wb_id in range(wb.storage_m3.size):
            buffers.stage_buf[n_inertial + wb_id] = _waterbody_stage(
                wb_id,
                wb.storage_m3,
                wb.lake_area,
                wb.outflow_height,
                wb.outflow_bed_elev,
            )
            _release_waterbody_substep(
                wb_id,
                -1,
                substep_fraction_f64,
                dt_substep,
                wb.storage_m3,
                wb.prescribed_outflow_m3,
                wb.outflow_m3,
                wb.lake_area,
                wb.lake_factor,
                wb.outflow_height,
                buffers.wb_outflow_avail_buf,
                buffers.wb_release_volume_substep,
                buffers.wb_extra_lateral_accum_m3,
            )
        for link in range(wb.lake_outflow_wb_id.size):
            wb_id: int = wb.lake_outflow_wb_id[link]
            release: float = buffers.wb_outflow_avail_buf[wb_id]
            if release > 0.0:
                target: int = wb.lake_outflow_target_k[link]
                buffers.wb_release_volume_substep[target] += np.float32(release)
                buffers.wb_extra_lateral_accum_m3[target] += release
                buffers.wb_outflow_avail_buf[wb_id] = 0.0
                wb.storage_m3[wb_id] -= release
                wb.outflow_m3[wb_id] += np.float32(release)
        for reach in range(n_inertial):
            substep_discharge_m3_s[reach] = _solve_reach_momentum(
                reach,
                n_inertial,
                substep_discharge_m3_s,
                river_storage_m3_inertial,
                topo.ds_boundary_type,
                topo.ds_stage_idx,
                topo.inertial_up_reach_idx,
                topo.inertial_up_offsets,
                topo.inertial_up_indices,
                geom.geom_inbank,
                geom.geom_floodplain_flow_areas,
                geom.geom_floodplain_widths,
                geom.pit_slope_inertial,
                buffers.stage_buf,
                wb.lake_outflow_target_k,
                wb.lake_outflow_wb_id,
                gravity * dt_substep,
                inv_dt_substep,
                sqrt_gravity,
                np.float32(1e-4),
            )
        limited[:] = False
        for conf_i in range(topo.confluence_reach_k.size):
            reach: int = topo.confluence_reach_k[conf_i]
            scale: np.float32 = _confluence_inflow_scale(
                reach,
                substep_discharge_m3_s[reach],
                substep_discharge_m3_s,
                buffers.stage_buf,
                topo.inertial_up_reach_idx,
                topo.inertial_up_offsets,
                topo.inertial_up_indices,
                kinematic_inflow_rate,
                geom.geom_inbank,
                geom.geom_floodplain_areas,
                geom.geom_floodplain_widths,
                dt_substep,
            )
            if scale >= np.float32(0.0):
                counts[0] += 1
                if limited[reach]:
                    counts[1] += 1
                up: int = topo.inertial_up_reach_idx[reach]
                if up >= 0:
                    limited[up] = True
                    if has_retention_link[up] and substep_discharge_m3_s[up] > 0.0:
                        counts[2] += 1
                else:
                    for i in range(-up - 2, topo.inertial_up_offsets[reach + 1]):
                        up_k: int = topo.inertial_up_indices[i]
                        limited[up_k] = True
                        if has_retention_link[up_k] and (
                            substep_discharge_m3_s[up_k] > 0.0
                        ):
                            counts[2] += 1
            _apply_confluence_inflow_scale(
                reach,
                scale,
                substep_discharge_m3_s,
                topo.inertial_up_reach_idx,
                topo.inertial_up_offsets,
                topo.inertial_up_indices,
                skip_no_reach,
            )
        for link in range(ret.inertial_retention_k.size):
            _route_retention_link(
                int(ret.inertial_retention_k[link]),
                int(ret.inertial_retention_id[link]),
                substep_discharge_m3_s,
                previous_discharge_m3_s_inertial,
                sideflow_m3_inertial,
                river_storage_m3_inertial,
                ret.storage_m3,
                ret.inflow_m3,
                ret.outflow_m3,
                ret.max_storage_m3,
                ret.controlled_retention,
                ret.activation_threshold_m3_s,
                ret.release_threshold_factor,
                buffers.retention_inflow_limit_sub_buf,
                buffers.retention_max_outflow_limit_sub_buf,
                substep_fraction_f32,
                inv_dt_substep,
                dt_substep,
            )
        min_dt: np.float32 = dt_f32
        for reach in range(n_inertial):
            # storage, stage and CFL timestep of one reach after the other (the team
            # kernel runs them as three loops over the reaches of a thread)
            reach_dt: np.float32 = _update_reach_continuity_and_cfl_in_one_loop(
                reach,
                substep_discharge_m3_s,
                kinematic_inflow_rate,
                sideflow_m3_inertial,
                evaporation_m3_inertial,
                transmission_loss_m3_inertial,
                river_storage_m3_inertial,
                over_abstraction_m3_inertial,
                actual_evaporation_m3_inertial,
                actual_transmission_loss_m3_inertial,
                topo.inertial_up_reach_idx,
                topo.inertial_up_offsets,
                topo.inertial_up_indices,
                geom.geom_inbank,
                geom.geom_floodplain_areas,
                geom.geom_floodplain_widths,
                geom.geom_cfl,
                buffers.wb_release_volume_substep,
                buffers.discharge_vol_sum_inertial,
                buffers.stage_buf,
                dt_substep,
                dt_f32,
                inv_dt_substep,
                inv_dt_macro,
                dt_f32,
            )
            if reach_dt < min_dt:
                min_dt = reach_dt
        for link in range(wb.inertial_wb_ds_k.size):
            q_wb: np.float32 = substep_discharge_m3_s[wb.inertial_wb_ds_k[link]]
            if q_wb > np.float32(0.0):
                inflow_vol: float = float(q_wb * dt_substep)
                wb.inflow_m3[wb.inertial_wb_ds_id[link]] += np.float32(inflow_vol)
                wb.storage_m3[wb.inertial_wb_ds_id[link]] += inflow_vol
        t_elapsed += dt_substep
        substep_count += 1
        if t_elapsed < dt_f32:
            dt_substep = min_dt
    updated_discharge_m3_s_inertial[:] = (
        buffers.discharge_vol_sum_inertial * inv_dt_macro
    )
    return substep_count


def _arrays(state: dict) -> dict[str, np.ndarray]:
    """Collects all arrays of a state, NamedTuples flattened.

    Returns:
        Name to array.
    """
    out: dict[str, np.ndarray] = {}
    for name, value in state.items():
        if isinstance(value, np.ndarray):
            out[name] = value
        elif hasattr(value, "_fields"):
            for field, array in value._asdict().items():
                # scratch arrays of the team kernel that the reference does not use
                if field in ("flow_magnitude_buf", "hydraulic_depth_buf"):
                    continue
                if isinstance(array, np.ndarray):
                    out[f"{name}.{field}"] = array
    return out


def test_team_schedule_tables() -> None:
    """The tables group the network as intended."""
    schedule: TeamSchedule = build_team_schedule(
        _build_topology(),
        WATERBODY_LINKS,
        RETENTION_LINKS,
        N_WATERBODIES,
        N_RETENTION_BASINS,
    )
    # 5 -> 3 -> 1 -> 0 and 9 -> 2 -> 0
    assert schedule.confluence_chain_ds_k[5] == 3
    assert schedule.confluence_chain_ds_k[3] == 1
    assert schedule.confluence_chain_ds_k[1] == 0
    assert schedule.confluence_chain_ds_k[9] == 2
    assert schedule.confluence_chain_ds_k[2] == 0
    assert schedule.max_confluence_chain_length == 3
    # lakes 0 and 1 release into reach 8 (lake 0 through its first link only);
    # lake 2 has no outflow link
    groups: list[list[int]] = [
        schedule.waterbody_group_wb_id[a:b].tolist()
        for a, b in zip(
            schedule.waterbody_group_offsets[:-1], schedule.waterbody_group_offsets[1:]
        )
    ]
    # in the order of the home reach: lake 2 at reach 0, lakes 0 and 1 at reach 8
    assert groups == [[2], [0, 1]]
    assert schedule.waterbody_group_target_k.tolist() == [-1, 8]
    assert schedule.waterbody_group_reach_offsets.tolist() == [0] + [1] * 8 + [2] * 7
    assert schedule.waterbody_inflow_offsets.tolist() == [0, 2, 2, 2]
    assert schedule.waterbody_inflow_reach_k.tolist() == [12, 13]
    # the links in the order of their reach: 4 (link 0), 6 (link 2), 10 (link 1)
    assert schedule.retention_link_order.tolist() == [0, 2, 1]
    # reaches 4, 10 and 6 flow into the confluences 1, 9 and 3
    confluences: list[int] = _build_topology().confluence_reach_k.tolist()
    assert schedule.retention_link_confluence.tolist() == [
        confluences.index(1),
        confluences.index(9),
        confluences.index(3),
    ]
    assert np.flatnonzero(schedule.is_retention_reach).tolist() == [4, 6, 10]


def test_team_schedule_orders_groups_by_reach() -> None:
    """Waterbody and retention groups follow the reaches, whatever the link order."""
    topology: InertialTopology = _build_topology()
    waterbody_links: WaterbodyLinks = WATERBODY_LINKS._replace(
        # lake 1 releases into reach 2, lake 0 into reach 11; lake 2 receives reach 14
        lake_outflow_target_k=np.array([11, 2], dtype=np.int32),
        lake_outflow_wb_id=np.array([0, 1], dtype=np.int32),
        inertial_wb_ds_k=np.array([12, 14, 13], dtype=np.int32),
        inertial_wb_ds_id=np.array([0, 2, 0], dtype=np.int32),
    )
    retention_links: RetentionLinks = RetentionLinks(
        inertial_retention_k=np.array([13, 7, 2], dtype=np.int32),
        inertial_retention_id=np.array([3, 1, 0], dtype=np.int32),
    )
    schedule: TeamSchedule = build_team_schedule(
        topology, waterbody_links, retention_links, N_WATERBODIES, 5
    )
    group_first: ArrayInt32 = schedule.waterbody_group_offsets[:-1]
    assert schedule.waterbody_group_wb_id[group_first].tolist() == [1, 0, 2]
    assert schedule.waterbody_group_target_k.tolist() == [2, 11, -1]
    # the groups of the reaches a to b are offsets[a] to offsets[b]
    offsets: ArrayInt32 = schedule.waterbody_group_reach_offsets
    assert offsets.size == N_REACHES + 1
    assert (offsets[2], offsets[3]) == (0, 1)
    assert (offsets[11], offsets[12]) == (1, 2)
    assert (offsets[14], offsets[15]) == (2, 3)
    # retention links by reach: link 2 (reach 2), link 1 (reach 7), link 0 (reach 13)
    assert schedule.retention_link_order.tolist() == [2, 1, 0]
    # reach 13 flows into a lake and has no confluence below it
    assert schedule.retention_link_confluence[0] == -1


def test_team_schedule_rejects_unknown_basin() -> None:
    """A retention link to a basin that does not exist is an error at setup."""
    with pytest.raises(ValueError, match="retention basin outside"):
        build_team_schedule(
            _build_topology(), WATERBODY_LINKS, RETENTION_LINKS, N_WATERBODIES, 2
        )


@pytest.mark.parametrize(
    ("reaches", "basins", "message"),
    [
        ([4, 6], [0, 0], "retention basin is linked to more than one inertial reach"),
        ([4, 4], [0, 1], "inertial reach is linked to more than one retention basin"),
    ],
)
def test_team_schedule_rejects_shared_basin_or_reach(
    reaches: list[int], basins: list[int], message: str
) -> None:
    """Retention links that share a basin or a reach are an error at setup.

    The threads route the links independently, which needs every link to have its
    own basin and its own reach.

    Args:
        reaches: Inertial reach of each link.
        basins: Retention basin of each link.
        message: Expected part of the error message.
    """
    retention_links: RetentionLinks = RetentionLinks(
        inertial_retention_k=np.array(reaches, dtype=np.int32),
        inertial_retention_id=np.array(basins, dtype=np.int32),
    )
    with pytest.raises(ValueError, match=message):
        build_team_schedule(
            _build_topology(),
            WATERBODY_LINKS,
            retention_links,
            N_WATERBODIES,
            N_RETENTION_BASINS,
        )


def test_run_rejects_schedule_of_other_links() -> None:
    """The schedule must be built for the retention links of the state."""
    state: dict = _build_state()
    schedule: TeamSchedule = build_team_schedule(
        state["topo"],
        WATERBODY_LINKS,
        RetentionLinks(
            inertial_retention_k=RETENTION_LINKS.inertial_retention_k[:2],
            inertial_retention_id=RETENTION_LINKS.inertial_retention_id[:2],
        ),
        N_WATERBODIES,
        N_RETENTION_BASINS,
    )
    ranges: TeamRanges = new_team_ranges(state["topo"], schedule, 1)
    with pytest.raises(ValueError, match="retention links"):
        run_inertial_substeps(**state, schedule=schedule, ranges=ranges)


def test_run_rejects_link_to_missing_basin() -> None:
    """A retention link to a basin outside the basin arrays of the state is refused."""
    state: dict = _build_state()
    schedule: TeamSchedule = build_team_schedule(
        state["topo"],
        WATERBODY_LINKS,
        RETENTION_LINKS,
        N_WATERBODIES,
        N_RETENTION_BASINS,
    )
    ranges: TeamRanges = new_team_ranges(state["topo"], schedule, 1)
    state["ret"] = state["ret"]._replace(
        inertial_retention_id=np.array([0, 1, N_RETENTION_BASINS], dtype=np.int32)
    )
    with pytest.raises(ValueError, match="retention basin outside"):
        run_inertial_substeps(**state, schedule=schedule, ranges=ranges)


def test_run_rejects_ranges_of_another_network() -> None:
    """Ranges that were not made for the network are refused."""
    state: dict = _build_state()
    schedule: TeamSchedule = build_team_schedule(
        state["topo"],
        WATERBODY_LINKS,
        RETENTION_LINKS,
        N_WATERBODIES,
        N_RETENTION_BASINS,
    )
    ranges: TeamRanges = new_team_ranges(state["topo"], schedule, 1)
    ranges.confluence[:, -1] += 1
    with pytest.raises(ValueError, match="confluence ranges"):
        run_inertial_substeps(**state, schedule=schedule, ranges=ranges)


def _random_bounds(rng: np.random.Generator, n: int, n_threads: int) -> np.ndarray:
    """Random shares of n items, some of them empty.

    Returns:
        Bounds of the threads, from 0 to n.
    """
    inner: np.ndarray = np.sort(rng.integers(0, n + 1, n_threads - 1))
    if rng.random() < 0.3:  # everything for one thread
        inner[:] = rng.choice([0, n])
    return np.concatenate([[0], inner, [n]]).astype(np.int64)


def test_team_result_does_not_depend_on_ranges() -> None:
    """Any division of each phase over the threads gives the serial result.

    Each phase has its own shares: a thread then handles other reaches in the
    continuity phase than in the momentum phase, and the confluences, waterbodies
    and retention links of other threads' reaches.
    """
    n_threads: int = 4
    if n_threads > numba.config.NUMBA_NUM_THREADS:  # ty: ignore[missing-attribute]
        pytest.skip(f"numba has fewer than {n_threads} threads")
    rng: np.random.Generator = np.random.default_rng(5)
    initial: dict = _build_state()
    schedule: TeamSchedule = build_team_schedule(
        initial["topo"],
        WATERBODY_LINKS,
        RETENTION_LINKS,
        N_WATERBODIES,
        N_RETENTION_BASINS,
    )
    ranges: TeamRanges = new_team_ranges(initial["topo"], schedule, n_threads)
    sizes: list[int] = [int(bounds[0, -1]) for bounds in ranges]
    assert sizes == [
        N_REACHES,
        initial["topo"].confluence_reach_k.size,
        RETENTION_LINKS.inertial_retention_k.size,
        N_REACHES,
    ]
    reference: dict = copy.deepcopy(initial)
    _compute_stage_from_storage_inertial(
        reference["n_inertial"],
        reference["river_storage_m3_inertial"],
        reference["geom"].geom_inbank,
        reference["buffers"].stage_buf,
        reference["geom"].geom_floodplain_areas,
        reference["geom"].geom_floodplain_widths,
    )
    n_reference: int = _serial_reference(
        **reference, counts=np.zeros(3, dtype=np.int64)
    )
    assert n_reference > 10
    original_threads: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        for _ in range(40):
            for bounds, n_items in zip(ranges, sizes):
                bounds[0] = _random_bounds(rng, n_items, n_threads)
                bounds[1] = _random_bounds(rng, n_items, n_threads)
            team: dict = copy.deepcopy(initial)
            n_team: int = run_inertial_substeps(
                **team, schedule=schedule, ranges=ranges
            )
            assert n_team == n_reference
            for name, expected in _arrays(reference).items():
                got: np.ndarray = _arrays(team)[name]
                assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), (
                    f"{name} differs"
                )
            # the kernel leaves valid shares for the next call, the latest in row 0
            for bounds, n_items in zip(ranges, sizes):
                assert bounds.shape == (2, n_threads + 1)
                assert np.all(bounds[:, 0] == 0) and np.all(bounds[:, -1] == n_items)
                assert np.all(np.diff(bounds, axis=1) >= 0)
    finally:
        numba.set_num_threads(original_threads)


@pytest.mark.parametrize("n_threads", [1, 2, 4])
def test_team_equals_serial_order(n_threads: int) -> None:
    """The team gives bit-for-bit the result of the serial order, at any thread count."""
    if n_threads > numba.config.NUMBA_NUM_THREADS:  # ty: ignore[missing-attribute]
        pytest.skip(f"numba has fewer than {n_threads} threads")
    reference: dict = _build_state()
    team: dict = copy.deepcopy(reference)
    schedule: TeamSchedule = build_team_schedule(
        team["topo"],
        WATERBODY_LINKS,
        RETENTION_LINKS,
        N_WATERBODIES,
        N_RETENTION_BASINS,
    )
    ranges: TeamRanges = new_team_ranges(team["topo"], schedule, n_threads)
    counts: np.ndarray = np.zeros(3, dtype=np.int64)
    # the kernel binds its threads to cores where it can; afterwards the calling
    # thread must have the CPUs it had
    has_affinity: bool = hasattr(os, "sched_getaffinity")
    cpus_before: set[int] = os.sched_getaffinity(0) if has_affinity else set()
    original_threads: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        for _ in range(3):  # several routing steps
            reference["substep_discharge_m3_s"][:] = reference[
                "previous_discharge_m3_s_inertial"
            ]
            team["substep_discharge_m3_s"][:] = team["previous_discharge_m3_s_inertial"]
            _compute_stage_from_storage_inertial(
                reference["n_inertial"],
                reference["river_storage_m3_inertial"],
                reference["geom"].geom_inbank,
                reference["buffers"].stage_buf,
                reference["geom"].geom_floodplain_areas,
                reference["geom"].geom_floodplain_widths,
            )
            n_reference: int = _serial_reference(**reference, counts=counts)
            n_team: int = run_inertial_substeps(
                **team, schedule=schedule, ranges=ranges, initialize_stages=True
            )
            assert n_team == n_reference
            if has_affinity:
                assert os.sched_getaffinity(0) == cpus_before
            for name, expected in _arrays(reference).items():
                got: np.ndarray = _arrays(team)[name]
                assert np.array_equal(got.view(np.uint8), expected.view(np.uint8)), (
                    f"{name} differs with {n_threads} threads"
                )
            for state in (reference, team):
                state["previous_discharge_m3_s_inertial"][:] = state[
                    "updated_discharge_m3_s_inertial"
                ]
    finally:
        numba.set_num_threads(original_threads)
    # the cases the team must reproduce did occur
    assert counts[0] > 0, "no confluence was limited"
    assert counts[1] > 0, "no chain of limited confluences"
    assert counts[2] > 0, "no limited inflow from a reach with a retention link"
    assert reference["wb"].outflow_m3[0] > 0.0 and reference["wb"].outflow_m3[1] > 0.0
    assert reference["wb"].inflow_m3[0] > 0.0
    assert reference["ret"].inflow_m3[0] > 0.0


def test_team_size_must_match_numba_threads() -> None:
    """A team larger than one needs exactly that many numba threads."""
    state: dict = _build_state()
    schedule: TeamSchedule = build_team_schedule(
        state["topo"],
        WATERBODY_LINKS,
        RETENTION_LINKS,
        N_WATERBODIES,
        N_RETENTION_BASINS,
    )
    ranges: TeamRanges = new_team_ranges(
        state["topo"], schedule, numba.get_num_threads() + 1
    )
    with pytest.raises(ValueError, match="numba.get_num_threads"):
        run_inertial_substeps(**state, schedule=schedule, ranges=ranges)


@njit
def _confluence_inflow_scale_full(
    reach_idx: int,
    own_outflow_m3_s: np.float32,
    substep_discharge_m3_s: np.ndarray,
    stage_buf: np.ndarray,
    inertial_up_reach_idx: np.ndarray,
    inertial_up_offsets: np.ndarray,
    inertial_up_indices: np.ndarray,
    kinematic_inflow_rate: np.ndarray,
    geom_inbank: np.ndarray,
    geom_floodplain_areas: np.ndarray,
    geom_floodplain_widths: np.ndarray,
    dt_substep_f32: np.float32,
) -> np.float32:
    """The confluence limit without the shortcut: the room is always computed.

    Returns:
        Scale of the forward inflows, or -1 when they are not limited.
    """
    upstream_reach_k: int = inertial_up_reach_idx[reach_idx]
    has_multiple_inertial: bool = upstream_reach_k < -1
    has_inertial_and_kinematic: bool = upstream_reach_k >= 0 and kinematic_inflow_rate[
        reach_idx
    ] > np.float32(0.0)
    if not (has_multiple_inertial or has_inertial_and_kinematic):
        return np.float32(-1.0)
    tot_inertial_inflow: np.float32 = np.float32(0.0)
    max_up_stage: np.float32 = np.float32(-1e9)
    if has_multiple_inertial:
        for up_i in range(-upstream_reach_k - 2, inertial_up_offsets[reach_idx + 1]):
            u_k: int = inertial_up_indices[up_i]
            q_up: np.float32 = substep_discharge_m3_s[u_k]
            if q_up > np.float32(0.0):
                tot_inertial_inflow += q_up
                u_stage: np.float32 = stage_buf[u_k]
                if u_stage > max_up_stage:
                    max_up_stage = u_stage
    else:
        q_up_single: np.float32 = substep_discharge_m3_s[upstream_reach_k]
        if q_up_single > np.float32(0.0):
            tot_inertial_inflow = q_up_single
            max_up_stage = stage_buf[upstream_reach_k]
    if tot_inertial_inflow <= np.float32(0.0):
        return np.float32(-1.0)
    stage_c: np.float32 = stage_buf[reach_idx]
    bed_c: np.float32 = geom_inbank[reach_idx, GEOM_IN_BED_ELEVATION]
    depth_c: np.float32 = max(stage_c - bed_c, np.float32(0.0))
    delta_z_max: np.float32 = max(max_up_stage - stage_c, np.float32(0.0))
    delta_v_cap: np.float32 = _reach_room_for_stage_rise_m3(
        reach_idx=reach_idx,
        depth_m=depth_c,
        delta_z_m=delta_z_max,
        geom_inbank=geom_inbank,
        geom_floodplain_areas=geom_floodplain_areas,
        geom_floodplain_widths=geom_floodplain_widths,
    )
    outflow_vol_c: np.float32 = (
        own_outflow_m3_s * dt_substep_f32
        if own_outflow_m3_s > np.float32(0.0)
        else np.float32(0.0)
    )
    kin_inflow_vol: np.float32 = kinematic_inflow_rate[reach_idx] * dt_substep_f32
    v_in_avail: np.float32 = max(
        delta_v_cap + outflow_vol_c - kin_inflow_vol, np.float32(0.0)
    )
    v_in_proposed: np.float32 = tot_inertial_inflow * dt_substep_f32
    if v_in_proposed > v_in_avail:
        return v_in_avail / v_in_proposed
    return np.float32(-1.0)


@njit
def _confluence_scales(
    full: bool,
    confluence_reach_k: np.ndarray,
    own_outflow_m3_s: np.ndarray,
    substep_discharge_m3_s: np.ndarray,
    stage_buf: np.ndarray,
    inertial_up_reach_idx: np.ndarray,
    inertial_up_offsets: np.ndarray,
    inertial_up_indices: np.ndarray,
    kinematic_inflow_rate: np.ndarray,
    geom_inbank: np.ndarray,
    geom_floodplain_areas: np.ndarray,
    geom_floodplain_widths: np.ndarray,
    dt_substep_f32: np.float32,
) -> np.ndarray:
    """Scale of every confluence, with the kernel function or the full computation.

    Returns:
        Scale per confluence.
    """
    scales: ArrayFloat32 = np.empty(confluence_reach_k.size, dtype=np.float32)
    for i in range(confluence_reach_k.size):
        reach: int = confluence_reach_k[i]
        if full:
            scales[i] = _confluence_inflow_scale_full(
                reach,
                own_outflow_m3_s[reach],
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
        else:
            scales[i] = _confluence_inflow_scale(
                reach,
                own_outflow_m3_s[reach],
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
    return scales


def test_confluence_shortcut_equals_full_computation() -> None:
    """The lower bound of the room never hides a confluence that must be limited."""
    rng: np.random.Generator = np.random.default_rng(7)
    topo: InertialTopology = _build_topology()
    geom: InertialGeometry = _build_geometry()
    bed: np.ndarray = geom.geom_inbank[:, GEOM_IN_BED_ELEVATION]
    n_limited: int = 0
    n_free: int = 0
    for trial in range(4000):
        # depths from dry to far over the banks (1.5 m), equal stages in some trials
        depth: np.ndarray = rng.choice([0.0, 0.01, 0.5, 1.4, 1.6, 3.0, 8.0], N_REACHES)
        depth = depth * rng.uniform(0.0, 1.0, N_REACHES)
        stage: ArrayFloat32 = np.zeros(N_REACHES + N_WATERBODIES, dtype=np.float32)
        stage[:N_REACHES] = bed + depth.astype(np.float32)
        if trial % 5 == 0:
            stage[:N_REACHES] = stage[:N_REACHES].max()
        discharge: ArrayFloat32 = (10.0 ** rng.uniform(-6.0, 3.0, N_REACHES)).astype(
            np.float32
        )
        discharge[rng.random(N_REACHES) < 0.15] *= np.float32(-1.0)
        discharge[rng.random(N_REACHES) < 0.05] = 0.0
        kinematic: np.ndarray = np.where(
            rng.random(N_REACHES) < 0.5, 10.0 ** rng.uniform(-6.0, 2.5, N_REACHES), 0.0
        ).astype(np.float32)
        own_outflow: np.ndarray = discharge * rng.choice(
            [0.0, 0.3, 1.0], N_REACHES
        ).astype(np.float32)
        dt: np.float32 = np.float32(10.0 ** rng.uniform(-2.0, 3.0))
        scales: list[np.ndarray] = [
            _confluence_scales(
                full,
                topo.confluence_reach_k,
                own_outflow,
                discharge,
                stage,
                topo.inertial_up_reach_idx,
                topo.inertial_up_offsets,
                topo.inertial_up_indices,
                kinematic,
                geom.geom_inbank,
                geom.geom_floodplain_areas,
                geom.geom_floodplain_widths,
                dt,
            )
            for full in (False, True)
        ]
        assert np.array_equal(scales[0].view(np.uint8), scales[1].view(np.uint8))
        n_limited += int((scales[1] >= 0.0).sum())
        n_free += int((scales[1] < 0.0).sum())
    # both outcomes are well covered
    assert n_limited > 2000 and n_free > 2000


@njit
def _pow_0_6_and_bound(discharge: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
    """The table value of discharge^0.6 and its upper bound by exponent.

    Returns:
        Value and bound per discharge.
    """
    value: ArrayFloat32 = np.empty(discharge.size, dtype=np.float32)
    bound: ArrayFloat32 = np.empty(discharge.size, dtype=np.float32)
    for i in range(discharge.size):
        value[i] = evaluate_discharge_pow_0_6(discharge[i])
        bound[i] = Q_POW_0_6_UPPER_BY_EXPONENT[float32_exponent_bits(discharge[i])]
    return value, bound


def _edge_float32() -> np.ndarray:
    """Float32 values at the edges of every exponent, and the special values.

    Returns:
        Positive values: the smallest and largest of every exponent field, subnormal
        values, infinity.
    """
    powers: ArrayFloat32 = np.ldexp(np.float32(1.0), np.arange(-149, 128)).astype(
        np.float32
    )
    return np.concatenate(
        [
            powers,
            np.nextafter(powers, np.float32(0.0)),
            np.nextafter(powers, np.float32(np.inf)),
            np.array([np.finfo(np.float32).max, np.inf], dtype=np.float32),
        ]
    )


def test_discharge_pow_upper_bound_by_exponent() -> None:
    """The bound by exponent is above the table value for every float32 discharge."""
    rng: np.random.Generator = np.random.default_rng(3)
    # all positive float32 bit patterns are equally likely: every exponent is covered
    random_bits: np.ndarray = rng.integers(1, 0x7F800000, 2_000_000, dtype=np.int64)
    discharge: np.ndarray = np.concatenate(
        [random_bits.astype(np.int32).view(np.float32), _edge_float32()]
    )
    value: np.ndarray
    bound: np.ndarray
    value, bound = _pow_0_6_and_bound(discharge)
    assert np.all(value <= bound)
    assert np.all(bound[np.isfinite(discharge) & (discharge < 1e30)] < np.inf)
    # the bound is close: at most the value at twice the discharge, plus the margin
    in_table: np.ndarray = (discharge > 1e-3) & (discharge < 4e4)
    assert np.all(bound[in_table] <= value[in_table] * 2.0**0.6 * 1.02)


@njit
def _cfl_minimum(
    with_bound: bool,
    reach: np.ndarray,
    flow: np.ndarray,
    h_vol: np.ndarray,
    bound: np.ndarray,
    geom_inbank: np.ndarray,
    geom_cfl: np.ndarray,
    dt_f32: np.float32,
    geom_floodplain_widths: np.ndarray,
) -> tuple[np.ndarray, int]:
    """The running minimum after one reach, with the shortcut or the exact timestep.

    Returns:
        The minimum per case, and the number of cases that lowered it.
    """
    out: ArrayFloat32 = np.empty(reach.size, dtype=np.float32)
    n_lower: int = 0
    for i in range(reach.size):
        if with_bound:
            reach_dt: np.float32 = _reach_cfl_dt_if_below(
                reach[i],
                flow[i],
                h_vol[i],
                geom_inbank,
                geom_cfl,
                dt_f32,
                geom_floodplain_widths,
                bound[i],
            )
        else:
            reach_dt = _evaluate_reach_cfl_dt_from_depth(
                reach[i],
                flow[i],
                h_vol[i],
                geom_inbank,
                geom_cfl,
                dt_f32,
                geom_floodplain_widths,
            )
        minimum: np.float32 = bound[i]
        if reach_dt < minimum:
            minimum = reach_dt
            n_lower += 1
        out[i] = minimum
    return out, n_lower


def test_cfl_shortcut_keeps_the_minimum() -> None:
    """A running minimum taken with the shortcut equals that of the exact timesteps."""
    rng: np.random.Generator = np.random.default_rng(11)
    geom: InertialGeometry = _build_geometry()
    # extra rows with constants for which the bound says nothing or little
    geom_cfl: np.ndarray = np.concatenate([geom.geom_cfl] * 3)
    special: np.ndarray = np.array(
        [0.0, -1.0, np.nan, np.inf, 1e-30, 1e-12, 1e-3, 1e25, 1e-45], dtype=np.float32
    )
    n_rows: int = geom_cfl.shape[0]
    geom_cfl[N_REACHES:, GEOM_CFL_CONSTANT] = rng.choice(special, n_rows - N_REACHES)
    geom_cfl[2 * N_REACHES :, GEOM_CFL_MANNING_COEFFICIENT] = rng.choice(
        special, N_REACHES
    )
    geom_cfl[N_REACHES : 2 * N_REACHES, GEOM_CFL_CONSTANT] = (
        10.0 ** rng.uniform(-3.0, 4.0, N_REACHES)
    ).astype(np.float32)
    geom_inbank: np.ndarray = np.concatenate([geom.geom_inbank] * 3)
    widths: np.ndarray = np.concatenate([geom.geom_floodplain_widths] * 3)
    dt_f32: np.float32 = np.float32(3600.0)

    n: int = 1_000_000
    edges: np.ndarray = np.concatenate(
        [_edge_float32(), np.array([0.0, -0.0, -1.0, np.nan, -np.inf], np.float32)]
    )
    reach: np.ndarray = rng.integers(0, n_rows, n).astype(np.int64)
    flow: np.ndarray = (10.0 ** rng.uniform(-8.0, 6.0, n)).astype(np.float32)
    h_vol: np.ndarray = (10.0 ** rng.uniform(-9.0, 2.0, n)).astype(np.float32)
    for values in (flow, h_vol):
        is_edge: np.ndarray = rng.random(n) < 0.2
        values[is_edge] = rng.choice(edges, int(is_edge.sum()))
    # the timestep of the reach itself for half the cases, so that the bound is near it
    exact: np.ndarray
    exact, _ = _cfl_minimum(
        False,
        reach,
        flow,
        h_vol,
        np.full(n, dt_f32),
        geom_inbank,
        geom_cfl,
        dt_f32,
        widths,
    )
    bound: np.ndarray = (dt_f32 * rng.uniform(0.0, 1.0, n) ** 4).astype(np.float32)
    near: np.ndarray = rng.random(n) < 0.5
    factor: np.ndarray = rng.choice(
        np.array([0.5, 0.99999, 0.999999, 1.0, 1.000001, 1.00001, 2.0], np.float32), n
    )
    with np.errstate(invalid="ignore", over="ignore"):
        bound[near] = np.minimum(exact[near] * factor[near], dt_f32)
    bound[np.isnan(bound)] = dt_f32
    is_special: np.ndarray = rng.random(n) < 0.02
    bound[is_special] = rng.choice(
        np.array([0.0, 1e-4, 1e-3, 1.0000001e-3, 3600.0], np.float32),
        int(is_special.sum()),
    )

    got: np.ndarray
    n_lower_got: int
    got, n_lower_got = _cfl_minimum(
        True, reach, flow, h_vol, bound, geom_inbank, geom_cfl, dt_f32, widths
    )
    expected: np.ndarray
    n_lower_expected: int
    expected, n_lower_expected = _cfl_minimum(
        False, reach, flow, h_vol, bound, geom_inbank, geom_cfl, dt_f32, widths
    )
    assert np.array_equal(got.view(np.uint8), expected.view(np.uint8))
    assert n_lower_got == n_lower_expected
    # both outcomes are well covered
    assert 0.1 * n < n_lower_expected < 0.9 * n
