"""Tests for hydrological routing."""

import math
from typing import Any

import matplotlib

matplotlib.use("Agg")
import numba
import numpy as np
import numpy.typing as npt
import pytest
from numba import njit

from geb.hydrology.routing.kinematic import (
    _solve_kinematic_reach,
    update_node_kinematic,
)


def test_update_node_kinematic_1() -> None:
    """Test the update_node_kinematic function with known inputs and outputs.

    Test adopted from PCRaster implementation.
    """
    deltaX: int = 10
    Q_new, evaporation_m3_s, actual_trans_m3_s = update_node_kinematic(
        inflow_m3_s=np.float32(0.000201343),
        previous_discharge_m3_s=np.float32(0.000115866),
        sideflow_m3_s=np.float32(-0.000290263 * deltaX),
        evaporation_m3_s=np.float32(0.0),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=np.float32(1.73684),
        river_storage_beta=np.float32(0.6),
        timestep_s=np.float32(15),
        river_length_m=np.float32(deltaX),
        epsilon=np.float32(1e-12),
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )
    Q_check = 0.000031450866300937
    assert math.isclose(Q_new, Q_check, rel_tol=1e-5)


def test_update_node_kinematic_2() -> None:
    """Test the update_node_kinematic function with negative sideflow.

    In this function, the sideflow is so strongly negative that the discharge
    should be set to the minimum value by update_node_kinematic (1e-30).
    The 1e-30 is to avoid numerical issues.

    Test adopted from PCRaster implementation.
    """
    deltaX: int = 10
    Q_new, evaporation_m3_s, actual_trans_m3_s = update_node_kinematic(
        inflow_m3_s=np.float32(0),
        previous_discharge_m3_s=np.float32(1.11659e-07),
        sideflow_m3_s=np.float32(-1.32678e-05 * deltaX),
        evaporation_m3_s=np.float32(0.0),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=np.float32(1.6808),
        river_storage_beta=np.float32(0.6),
        timestep_s=np.float32(15),
        river_length_m=np.float32(deltaX),
        epsilon=np.float32(1e-12),
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )
    assert math.isclose(Q_new, 1e-30, abs_tol=1e-12)


def test_update_node_kinematic_no_flow() -> None:
    """Test kinematic wave update with zero flow conditions.

    Verifies that when all inflows are zero, the discharge
    is set to the minimum value (1e-30) to avoid numerical issues.
    """
    Q_new, evaporation_m3_s, actual_trans_m3_s = update_node_kinematic(
        inflow_m3_s=np.float32(0),
        previous_discharge_m3_s=np.float32(0),
        sideflow_m3_s=np.float32(0),
        evaporation_m3_s=np.float32(0.0),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=np.float32(1.6808),
        river_storage_beta=np.float32(0.6),
        timestep_s=np.float32(15),
        river_length_m=np.float32(10),
        epsilon=np.float32(1e-12),
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )
    assert math.isclose(Q_new, 1e-30, abs_tol=1e-12)


def test_update_node_kinematic_evaporation_limiter() -> None:
    """Test evaporation limiter behavior in kinematic routing."""
    # Case 1: Evaporation exceeds available flow -> capped at available flow.
    # Available flow = 0.5 * (1.0 + 1.0) + 0.5 = 1.5 m3/s.
    q_new_1, actual_evap_1, actual_trans_1 = update_node_kinematic(
        inflow_m3_s=np.float32(1.0),
        previous_discharge_m3_s=np.float32(1.0),
        sideflow_m3_s=np.float32(0.5),
        evaporation_m3_s=np.float32(5.0),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=np.float32(1.7),
        river_storage_beta=np.float32(0.6),
        timestep_s=np.float32(60.0),
        river_length_m=np.float32(1000.0),
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )
    assert math.isclose(actual_evap_1, 1.5, rel_tol=1e-5)

    # Case 2: Evaporation is less than available flow -> actual evaporation equals potential evaporation.
    q_new_2, actual_evap_2, actual_trans_2 = update_node_kinematic(
        inflow_m3_s=np.float32(1.0),
        previous_discharge_m3_s=np.float32(1.0),
        sideflow_m3_s=np.float32(0.5),
        evaporation_m3_s=np.float32(0.3),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=np.float32(1.7),
        river_storage_beta=np.float32(0.6),
        timestep_s=np.float32(60.0),
        river_length_m=np.float32(1000.0),
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )
    assert math.isclose(actual_evap_2, 0.3, rel_tol=1e-5)

    # Case 3: Negative sideflow (abstraction) does not contribute to available flow for evaporation.
    # Available flow = 0.5 * (1.0 + 1.0) + max(-0.5, 0.0) = 1.0 m3/s.
    q_new_3, actual_evap_3, actual_trans_3 = update_node_kinematic(
        inflow_m3_s=np.float32(1.0),
        previous_discharge_m3_s=np.float32(1.0),
        sideflow_m3_s=np.float32(-0.5),
        evaporation_m3_s=np.float32(3.0),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=np.float32(1.7),
        river_storage_beta=np.float32(0.6),
        timestep_s=np.float32(60.0),
        river_length_m=np.float32(1000.0),
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )
    assert math.isclose(actual_evap_3, 1.0, rel_tol=1e-5)


def test_update_node_kinematic_residual() -> None:
    """Test if update_node_kinematic converges to a solution with small residual.

    This test checks if the returned Q_new actually satisfies the kinematic wave equation
    within the specified epsilon tolerance.
    """
    deltaX: float = 100.0
    deltaT: float = 3600.0
    Qin: float = 10.0
    Qold: float = 8.0
    Qside: float = 1.0
    alpha: float = 1.5
    beta: float = 0.6
    epsilon: np.float32 = np.float32(1e-6)

    Q_new, _, _ = update_node_kinematic(
        inflow_m3_s=np.float32(Qin),
        previous_discharge_m3_s=np.float32(Qold),
        sideflow_m3_s=np.float32(Qside),
        evaporation_m3_s=np.float32(0.0),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=np.float32(alpha),
        river_storage_beta=np.float32(beta),
        timestep_s=np.float32(deltaT),
        river_length_m=np.float32(deltaX),
        epsilon=epsilon,
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )

    deltaTX = np.float32(deltaT) / np.float32(deltaX)
    q = np.float32(Qside) / np.float32(deltaX)
    C = (
        deltaTX * np.float32(Qin)
        + np.float32(alpha) * np.float32(Qold) ** np.float32(beta)
        + np.float32(deltaT) * q
    )
    residual = deltaTX * Q_new + np.float32(alpha) * Q_new ** np.float32(beta) - C

    assert abs(residual) <= epsilon


@pytest.fixture
def ldd() -> npt.NDArray[np.uint8]:
    """Fixture providing a local drainage direction (ldd) array for routing tests.

    Returns:
        A 4x4 array with ldd values in PCRaster format.
    """
    return np.array(
        [
            [6, 5, 255, 2],
            [6, 8, 7, 2],
            [6, 8, 6, 5],
            [9, 8, 4, 4],
        ],
        dtype=np.uint8,
    )


@pytest.fixture
def mask() -> npt.NDArray[np.bool_]:
    """Fixture providing a mask array for routing tests.

    Returns:
        A 4x4 boolean array indicating valid cells.
    """
    return np.array(
        [
            [True, True, False, True],
            [True, True, True, True],
            [True, True, True, True],
            [True, True, True, True],
        ],
        dtype=bool,
    )


@pytest.fixture
def Q_initial() -> npt.NDArray[np.float32]:
    """Fixture providing a sample discharge array for testing.

    Returns:
        A 4x4 array with discharge values.
    """
    return np.array(
        [
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
            [1, 1, 1, 1],
        ],
        dtype=np.float32,
    )


@njit
def _run_kinematic_step_headwaters_first(
    n_headwater: int,
    dt_f32: np.float32,
    inv_dt_f32: np.float32,
    previous_discharge_m3_s: npt.NDArray[np.float32],
    river_storage_m3: npt.NDArray[np.float64],
    sideflow_m3: npt.NDArray[np.float32],
    evaporation_m3: npt.NDArray[np.float32],
    transmission_loss_m3: npt.NDArray[np.float32],
    over_abstraction_m3: npt.NDArray[np.float32],
    actual_evaporation_m3: npt.NDArray[np.float32],
    actual_transmission_loss_m3: npt.NDArray[np.float32],
    updated_discharge_m3_s: npt.NDArray[np.float32],
    kin: Any,
    wb: Any,
    ret: Any,
) -> None:
    """Serial kinematic step over all headwaters, then all other reaches in topological order.

    The reference for the step over trees of reaches: one thread, reaches not grouped
    by tree. The upstream inflow, the waterbody inflow and the retention basins are
    updated in ascending order of the reaches.
    """
    kin.kin_inflow_m3_s.fill(np.float32(0.0))
    over_abstraction_m3.fill(np.float32(0.0))
    has_wb_to_kin: bool = len(kin.wb_to_kin_target_reach) > 0
    for phase in range(2):
        start: int = 0 if phase == 0 else n_headwater
        end: int = n_headwater if phase == 0 else kin.n_kinematic
        for i in range(start, end):
            node_sideflow: np.float32 = sideflow_m3[i]
            if has_wb_to_kin:
                node_sideflow += kin.kin_wb_inflow_m3[i]
                kin.kin_wb_inflow_m3[i] = np.float32(0.0)
            discharge: np.float32 = _solve_kinematic_reach(
                reach_idx=i,
                upstream_inflow_m3_s=kin.kin_inflow_m3_s[i],
                node_sideflow=node_sideflow,
                dt_f32=dt_f32,
                inv_dt_f32=inv_dt_f32,
                previous_discharge=previous_discharge_m3_s[i],
                evaporation_vol_m3=evaporation_m3[i],
                transmission_loss_vol_m3=transmission_loss_m3[i],
                river_storage_alpha=kin.river_storage_alpha[i],
                river_storage_beta=kin.river_storage_beta[i],
                river_length=kin.river_length[i],
                stream_width_m=kin.stream_width[i],
                bankfull_depth_m=kin.bankfull_depth[i],
                floodplain_width_m=kin.floodplain_width[i],
                floodplain_conveyance=kin.floodplain_conveyance[i],
                river_storage_m3=river_storage_m3,
                updated_discharge_m3_s=updated_discharge_m3_s,
                actual_evaporation_m3=actual_evaporation_m3,
                actual_transmission_loss_m3=actual_transmission_loss_m3,
                over_abstraction_m3=over_abstraction_m3,
                ret_id=int(kin.retention_node_id[i]),
                ret_storage_m3=ret.storage_m3,
                ret_inflow_m3=ret.inflow_m3,
                ret_outflow_m3=ret.outflow_m3,
                ret_max_storage_m3=ret.max_storage_m3,
                ret_controlled=ret.controlled_retention,
                ret_activation_threshold_m3_s=ret.activation_threshold_m3_s,
                ret_release_threshold_factor=ret.release_threshold_factor,
            )
            if kin.kin_ds_reach[i] != -1:
                kin.kin_inflow_m3_s[kin.kin_ds_reach[i]] += discharge
            wb_id: int = kin.kin_ds_waterbody_id[i]
            if wb_id != -1:
                outflow_volume_m3: np.float32 = discharge * dt_f32
                wb.storage_m3[wb_id] += np.float64(outflow_volume_m3)
                if outflow_volume_m3 > np.float32(0.0):
                    wb.inflow_m3[wb_id] += outflow_volume_m3


def _synthetic_kinematic_forest(
    rng: np.random.Generator,
) -> tuple[int, npt.NDArray[np.int32], npt.NDArray[np.int32], int, int]:
    """Random trees of kinematic reaches, headwaters first, then the other reaches.

    The trees have confluences of up to four streams. Their outlets drain into one of
    three waterbodies (several trees per waterbody), into a local inertial reach or
    out of the domain (both: no downstream kinematic reach and no waterbody).

    Returns:
        Number of headwaters, downstream reach per reach (-1 at an outlet), downstream
        waterbody per reach (-1 if none), number of waterbodies and number of trees.
    """
    n_trees: int = 60
    n_waterbodies: int = 3
    downstream_of: list[int] = []  # per reach, in the order of creation
    is_headwater: list[bool] = []
    outlet_waterbody: dict[int, int] = {}

    def add_tree(depth: int) -> int:
        """Adds a reach and the streams above it; returns the reach.

        Returns:
            Creation index of the added reach.
        """
        n_upstream: int = 0 if depth == 0 else int(rng.integers(0, 5))
        upstream: list[int] = [add_tree(depth - 1) for _ in range(n_upstream)]
        reach: int = len(downstream_of)
        downstream_of.append(-1)
        is_headwater.append(n_upstream == 0)
        for up in upstream:
            downstream_of[up] = reach
        return reach

    for tree in range(n_trees):
        outlet: int = add_tree(depth=int(rng.integers(0, 4)))
        if tree % 3 == 0:
            outlet_waterbody[outlet] = int(rng.integers(0, n_waterbodies))

    # headwaters first, then the other reaches; both in the (topological) order of creation
    created: np.ndarray = np.arange(len(downstream_of))
    headwater: np.ndarray = np.array(is_headwater)
    order: np.ndarray = np.concatenate([created[headwater], created[~headwater]])
    position: npt.NDArray[np.int32] = np.empty(order.size, dtype=np.int32)
    position[order] = np.arange(order.size, dtype=np.int32)
    ds_created: np.ndarray = np.array(downstream_of)[order]
    ds_reach: np.ndarray = np.where(
        ds_created >= 0, position[np.maximum(ds_created, 0)], -1
    )
    ds_waterbody: npt.NDArray[np.int32] = np.full(order.size, -1, dtype=np.int32)
    for outlet, waterbody in outlet_waterbody.items():
        ds_waterbody[position[outlet]] = waterbody
    return (
        int(headwater.sum()),
        ds_reach.astype(np.int32),
        ds_waterbody,
        n_waterbodies,
        n_trees,
    )


def _kinematic_forest_state(
    ds_reach: npt.NDArray[np.int32],
    ds_waterbody: npt.NDArray[np.int32],
    n_waterbodies: int,
    part_offsets: npt.NDArray[np.int32],
    order: npt.NDArray[np.int32],
) -> list[Any]:
    """Arguments of the kinematic step for the synthetic forest, stored in a given order.

    All values are drawn for the reaches in their original order and then stored in
    the given order, so that two orders describe the same network and state.

    Returns:
        Positional arguments for the kinematic step kernel.
    """
    from geb.hydrology.routing.topology import (
        KinematicTopology,
        RetentionCoupling,
        WaterbodyCoupling,
    )

    rng: np.random.Generator = np.random.default_rng(7)
    n: int = ds_reach.size
    n_retention: int = 6

    def f32(low: float, high: float) -> npt.NDArray[np.float32]:
        return rng.uniform(low, high, n).astype(np.float32)[order]

    position: npt.NDArray[np.int32] = np.empty(n, dtype=np.int32)
    position[order] = np.arange(n, dtype=np.int32)
    retention_reaches: np.ndarray = rng.choice(n, n_retention, replace=False)
    retention_node_id: npt.NDArray[np.int32] = np.full(n, -1, dtype=np.int32)
    retention_node_id[retention_reaches] = np.arange(n_retention, dtype=np.int32)
    # two waterbodies release into kinematic reaches
    wb_to_kin_target: npt.NDArray[np.int32] = position[
        rng.choice(n, 2, replace=False)
    ].astype(np.int32)
    kin_wb_inflow_m3: npt.NDArray[np.float32] = np.zeros(n, dtype=np.float32)
    kin_wb_inflow_m3[wb_to_kin_target] = np.array([4000.0, 900.0], dtype=np.float32)
    ds_stored: npt.NDArray[np.int32] = ds_reach[order]
    ds_waterbody_stored: npt.NDArray[np.int32] = ds_waterbody[order]
    with_floodplain: np.ndarray = rng.random(n)[order] < 0.5
    sideflow: npt.NDArray[np.float32] = f32(0.0, 3000.0)
    # some reaches lose more water to abstraction than they hold
    sideflow[rng.random(n)[order] < 0.1] = np.float32(-5e4)

    kin: KinematicTopology = KinematicTopology(
        n_kinematic=n,
        part_offsets=part_offsets,
        reaches_to_waterbody=np.flatnonzero(ds_waterbody_stored != -1).astype(np.int32),
        kin_ds_reach=np.where(
            ds_stored >= 0, position[np.maximum(ds_stored, 0)], -1
        ).astype(np.int32),
        kin_inflow_m3_s=np.zeros(n, dtype=np.float32),
        kin_ds_waterbody_id=ds_waterbody_stored,
        wb_to_kin_target_reach=wb_to_kin_target,
        wb_to_kin_wb_id=np.array([0, 1], dtype=np.int32),
        kin_wb_inflow_m3=kin_wb_inflow_m3,
        inertial_up_kin_offsets=np.zeros(1, dtype=np.int32),
        inertial_up_kin_indices=np.zeros(0, dtype=np.int32),
        inertial_up_kin_reach_idx=np.zeros(0, dtype=np.int32),
        river_storage_alpha=f32(0.4, 0.7),
        river_storage_beta=np.full(n, 0.6, dtype=np.float32),
        stream_width=f32(1.0, 5.0),
        bankfull_depth=np.where(with_floodplain, f32(0.2, 1.0), np.inf).astype(
            np.float32
        ),
        floodplain_width=np.where(with_floodplain, f32(5.0, 50.0), 0.0).astype(
            np.float32
        ),
        floodplain_conveyance=np.where(with_floodplain, f32(1.0, 20.0), 0.0).astype(
            np.float32
        ),
        river_length=f32(800.0, 1500.0),
        retention_node_id=retention_node_id[order],
    )
    wb: WaterbodyCoupling = WaterbodyCoupling(
        storage_m3=rng.uniform(1e5, 1e6, n_waterbodies),
        prescribed_outflow_m3=np.zeros(n_waterbodies, dtype=np.float32),
        inflow_m3=np.zeros(n_waterbodies, dtype=np.float32),
        outflow_m3=np.zeros(n_waterbodies, dtype=np.float32),
        lake_area=np.ones(n_waterbodies, dtype=np.float32),
        lake_factor=np.ones(n_waterbodies, dtype=np.float32),
        outflow_height=np.zeros(n_waterbodies, dtype=np.float32),
        outflow_bed_elev=np.zeros(n_waterbodies, dtype=np.float32),
        inertial_wb_ds_k=np.zeros(0, dtype=np.int32),
        inertial_wb_ds_id=np.zeros(0, dtype=np.int32),
        lake_outflow_target_k=np.zeros(0, dtype=np.int32),
        lake_outflow_wb_id=np.zeros(0, dtype=np.int32),
        wb_to_wb_src_wb=np.zeros(0, dtype=np.int32),
        wb_to_wb_tgt_wb=np.zeros(0, dtype=np.int32),
        wb_terminal_wb_ids=np.zeros(0, dtype=np.int32),
    )
    ret: RetentionCoupling = RetentionCoupling(
        storage_m3=rng.uniform(0.0, 3000.0, n_retention).astype(np.float32),
        inflow_m3=np.zeros(n_retention, dtype=np.float32),
        outflow_m3=np.zeros(n_retention, dtype=np.float32),
        max_storage_m3=np.full(n_retention, 5000.0, dtype=np.float32),
        inertial_retention_k=np.zeros(0, dtype=np.int32),
        inertial_retention_id=np.zeros(0, dtype=np.int32),
        controlled_retention=np.arange(n_retention) % 2 == 0,
        activation_threshold_m3_s=np.full(n_retention, 0.5, dtype=np.float32),
        release_threshold_factor=np.float32(0.2),
    )
    return [
        np.float32(3600.0),
        np.float32(1.0 / 3600.0),
        f32(0.0, 6.0),  # previous discharge
        rng.uniform(0.0, 2e4, n)[order],  # river storage
        sideflow,
        f32(0.0, 60.0),  # potential evaporation
        f32(0.0, 30.0),  # potential transmission loss
        np.full(n, 99.0, dtype=np.float32),  # over-abstraction: set by the kernel
        np.zeros(n, dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        np.zeros(n, dtype=np.float32),
        kin,
        wb,
        ret,
    ]


@pytest.mark.parametrize("n_threads", [1, 2, numba.config.NUMBA_NUM_THREADS])  # ty: ignore[missing-attribute]
@pytest.mark.parametrize("n_parts", [1, 7, 256])
def test_kinematic_step_over_trees_equals_serial_step(
    n_threads: int, n_parts: int
) -> None:
    """The parallel step over trees gives bit for bit the results of the serial step.

    A network of 60 trees with confluences, outlets into shared waterbodies, into an
    inertial reach or out of the domain, retention basins and waterbody releases is
    routed (a) serially with all headwaters first and (b) tree by tree in parallel
    parts, for several numbers of parts and threads.
    """
    from geb.hydrology.routing.kinematic import _run_kinematic_step
    from geb.hydrology.routing.topology import (
        check_kinematic_tree_parts,
        order_kinematic_trees,
    )

    n_headwater: int
    ds_reach: npt.NDArray[np.int32]
    ds_waterbody: npt.NDArray[np.int32]
    n_waterbodies: int
    n_trees: int
    n_headwater, ds_reach, ds_waterbody, n_waterbodies, n_trees = (
        _synthetic_kinematic_forest(np.random.default_rng(3))
    )
    n: int = ds_reach.size
    assert n > 150 and (np.bincount(ds_reach[ds_reach >= 0]) >= 3).any()
    # several trees drain into the same waterbody
    assert (np.bincount(ds_waterbody[ds_waterbody >= 0]) > 1).all()

    identity: npt.NDArray[np.int32] = np.arange(n, dtype=np.int32)
    reference: list[Any] = _kinematic_forest_state(
        ds_reach, ds_waterbody, n_waterbodies, np.array([0, n], np.int32), identity
    )
    _run_kinematic_step_headwaters_first(n_headwater, *reference)

    order: npt.NDArray[np.int32]
    part_offsets: npt.NDArray[np.int32]
    order, part_offsets = order_kinematic_trees(ds_reach=ds_reach, n_parts=n_parts)
    assert sorted(order) == list(range(n))
    assert 1 <= part_offsets.size - 1 <= min(n_parts, n_trees)
    assert (part_offsets.size - 1 > 1) == (n_parts > 1)
    state: list[Any] = _kinematic_forest_state(
        ds_reach, ds_waterbody, n_waterbodies, part_offsets, order
    )
    kin: Any = state[11]
    check_kinematic_tree_parts(
        ds_reach=kin.kin_ds_reach,
        part_offsets=part_offsets,
        retention_basin_id=kin.retention_node_id,
    )
    # the trees are contiguous: a reach and its downstream reach are never separated
    # by a reach of another tree
    assert not order.tolist() == identity.tolist()

    threads_before: int = numba.get_num_threads()
    numba.set_num_threads(n_threads)
    try:
        n_not_finite: int = _run_kinematic_step(*state)
    finally:
        numba.set_num_threads(threads_before)
    assert n_not_finite == 0

    # per reach: over-abstraction, actual evaporation and loss, discharge, storage
    for index in (3, 7, 8, 9, 10):
        np.testing.assert_array_equal(
            state[index].view(np.uint8),
            reference[index][order].view(np.uint8),
            err_msg=f"argument {index}",
        )
    assert (state[7] > 0).any() and (state[7] == 0).any()
    np.testing.assert_array_equal(
        kin.kin_inflow_m3_s.view(np.uint8),
        reference[11].kin_inflow_m3_s[order].view(np.uint8),
    )
    assert not kin.kin_wb_inflow_m3.any()
    # waterbodies and retention basins are not reordered
    wb: Any
    ret: Any
    wb, ret = state[12], state[13]
    np.testing.assert_array_equal(wb.storage_m3, reference[12].storage_m3)
    np.testing.assert_array_equal(wb.inflow_m3, reference[12].inflow_m3)
    assert (wb.inflow_m3 > 0).all()
    np.testing.assert_array_equal(ret.storage_m3, reference[13].storage_m3)
    np.testing.assert_array_equal(ret.inflow_m3, reference[13].inflow_m3)
    np.testing.assert_array_equal(ret.outflow_m3, reference[13].outflow_m3)
    assert ret.inflow_m3.any() or ret.outflow_m3.any()


def test_order_kinematic_trees_keeps_order_within_trees_and_of_outlets() -> None:
    """Trees are contiguous, ordered by outlet, and their reaches keep their order."""
    from geb.hydrology.routing.topology import order_kinematic_trees

    # reaches 0-3 are headwaters; trees: {0, 2, 4, 6} (outlet 6), {1, 5} (outlet 5),
    # {3} (outlet 3, one reach)
    ds_reach: npt.NDArray[np.int32] = np.array([4, 5, 4, -1, 6, -1, -1], dtype=np.int32)
    order: npt.NDArray[np.int32]
    offsets: npt.NDArray[np.int32]
    order, offsets = order_kinematic_trees(ds_reach=ds_reach, n_parts=3)
    assert order.tolist() == [3, 1, 5, 0, 2, 4, 6]
    assert offsets.tolist() == [0, 3, 7]
    assert order.dtype == np.int32 and offsets.dtype == np.int32

    order, offsets = order_kinematic_trees(ds_reach=ds_reach, n_parts=1)
    assert order.tolist() == [3, 1, 5, 0, 2, 4, 6] and offsets.tolist() == [0, 7]

    # more parts than trees: one part per tree
    order, offsets = order_kinematic_trees(ds_reach=ds_reach, n_parts=256)
    assert offsets.tolist() == [0, 1, 3, 7]

    order, offsets = order_kinematic_trees(np.zeros(0, dtype=np.int32), n_parts=256)
    assert order.size == 0 and offsets.tolist() == [0]


def test_order_kinematic_trees_rejects_zero_parts() -> None:
    """A number of parts below 1 raises."""
    from geb.hydrology.routing.topology import order_kinematic_trees

    with pytest.raises(ValueError, match="n_parts"):
        order_kinematic_trees(np.array([1, -1], dtype=np.int32), n_parts=0)


def test_check_kinematic_tree_parts() -> None:
    """Parts that split a tree and basins shared by reaches are rejected."""
    from geb.hydrology.routing.topology import check_kinematic_tree_parts

    ds_reach: npt.NDArray[np.int32] = np.array([1, -1, 3, -1], dtype=np.int32)
    no_basins: npt.NDArray[np.int32] = np.full(4, -1, dtype=np.int32)
    check_kinematic_tree_parts(ds_reach, np.array([0, 2, 4], np.int32), no_basins)
    check_kinematic_tree_parts(ds_reach, np.array([0, 4], np.int32), no_basins)
    with pytest.raises(ValueError, match="whole trees"):
        check_kinematic_tree_parts(ds_reach, np.array([0, 1, 4], np.int32), no_basins)
    with pytest.raises(ValueError, match="do not cover"):
        check_kinematic_tree_parts(ds_reach, np.array([0, 2], np.int32), no_basins)
    with pytest.raises(ValueError, match="do not cover"):
        check_kinematic_tree_parts(
            ds_reach, np.array([0, 2, 2, 4], np.int32), no_basins
        )
    with pytest.raises(ValueError, match="topological order"):
        check_kinematic_tree_parts(
            np.array([-1, 0, -1, -1], np.int32), np.array([0, 4], np.int32), no_basins
        )
    # a downstream reach that does not exist
    with pytest.raises(ValueError, match="topological order"):
        check_kinematic_tree_parts(
            np.array([5, -1], np.int32), np.array([0, 2], np.int32), no_basins[:2]
        )
    with pytest.raises(ValueError, match="retention basin"):
        check_kinematic_tree_parts(
            ds_reach, np.array([0, 4], np.int32), np.array([0, -1, 0, -1], np.int32)
        )
    # no kinematic reaches
    check_kinematic_tree_parts(
        np.zeros(0, np.int32), np.zeros(1, np.int32), np.zeros(0, np.int32)
    )


def test_time_centre_kinematic_outflow_equals_array_expression() -> None:
    """The loop gives bit for bit the mean outflow of the array expression it replaced."""
    from geb.hydrology.routing.kinematic import _time_centre_kinematic_outflow

    rng: np.random.Generator = np.random.default_rng(11)
    n: int = 5000
    reaches: npt.NDArray[np.int32] = np.sort(rng.choice(n, 700, replace=False)).astype(
        np.int32
    )
    dt: float = float(np.float32(3600.0))
    previous: npt.NDArray[np.float32] = rng.uniform(0.0, 50.0, n).astype(np.float32)
    updated: npt.NDArray[np.float32] = rng.uniform(0.0, 50.0, n).astype(np.float32)
    # reaches with little or no water limit the centred outflow
    storage: np.ndarray = rng.uniform(0.0, 2e5, n) * (rng.random(n) > 0.3)
    # ties between zeros of opposite sign and missing values, where the minimum of
    # two numbers depends on how it is written
    special_cases: list[tuple[float, float, float]] = [
        (-0.0, -0.0, 0.0),
        (0.0, -0.0, -0.0),
        (0.0, 0.0, -0.0),
        (-0.0, 0.0, 0.0),
        (np.nan, 1.0, 5.0),
        (1.0, np.nan, 5.0),
        (1.0, 1.0, np.nan),
        (np.nan, np.nan, np.nan),
        (np.inf, 1.0, 5.0),
        (1.0, 2.0, np.inf),
    ]
    for reach, (q_previous, q_updated, reach_storage) in zip(reaches, special_cases):
        previous[reach] = q_previous
        updated[reach] = q_updated
        storage[reach] = reach_storage

    q_new: npt.NDArray[np.float32] = updated[reaches]
    q_new_vol: np.ndarray = q_new.astype(np.float64) * dt
    unlimited_centred_vol: np.ndarray = (
        0.5 * (previous[reaches].astype(np.float64) + q_new.astype(np.float64)) * dt
    )
    limit_vol: np.ndarray = q_new_vol + storage[reaches]
    # explicit minimum rather than np.minimum, whose result for zeros of opposite
    # sign differs between platforms: keep the centred volume where it is below the
    # limit or missing, else take the limit (also on ties)
    centred_vol: np.ndarray = np.where(
        (unlimited_centred_vol < limit_vol) | np.isnan(unlimited_centred_vol),
        unlimited_centred_vol,
        limit_vol,
    )
    assert (centred_vol == limit_vol).any()
    expected_storage: np.ndarray = storage.copy()
    expected_storage[reaches] += q_new_vol - centred_vol
    expected_discharge: npt.NDArray[np.float32] = updated.copy()
    expected_discharge[reaches] = (centred_vol / dt).astype(np.float32)

    end_of_timestep: npt.NDArray[np.float32] = np.empty(reaches.size, dtype=np.float32)
    _time_centre_kinematic_outflow(
        reaches=reaches,
        dt=dt,
        previous_discharge_m3_s=previous,
        updated_discharge_m3_s=updated,
        river_storage_m3=storage,
        end_of_timestep_discharge_m3_s=end_of_timestep,
    )
    np.testing.assert_array_equal(end_of_timestep.view(np.uint8), q_new.view(np.uint8))
    np.testing.assert_array_equal(
        updated.view(np.uint8), expected_discharge.view(np.uint8)
    )
    np.testing.assert_array_equal(
        storage.view(np.uint8), expected_storage.view(np.uint8)
    )


def _single_reach_kinematic_state(
    previous_discharge: float, storage: float, sideflow: float
) -> list[Any]:
    """Build the arguments of _run_kinematic_step for one isolated kinematic reach.

    Returns:
        Positional arguments for the kinematic step kernel.
    """
    from geb.hydrology.routing.topology import (
        KinematicTopology,
        RetentionCoupling,
        WaterbodyCoupling,
    )

    kin = KinematicTopology(
        n_kinematic=1,
        part_offsets=np.array([0, 1], dtype=np.int32),
        reaches_to_waterbody=np.zeros(0, dtype=np.int32),
        kin_ds_reach=np.array([-1], dtype=np.int32),
        kin_inflow_m3_s=np.zeros(1, dtype=np.float32),
        kin_ds_waterbody_id=np.array([-1], dtype=np.int32),
        wb_to_kin_target_reach=np.zeros(0, dtype=np.int32),
        wb_to_kin_wb_id=np.zeros(0, dtype=np.int32),
        kin_wb_inflow_m3=np.zeros(1, dtype=np.float32),
        inertial_up_kin_offsets=np.zeros(1, dtype=np.int32),
        inertial_up_kin_indices=np.zeros(0, dtype=np.int32),
        inertial_up_kin_reach_idx=np.zeros(0, dtype=np.int32),
        river_storage_alpha=np.array([0.5], dtype=np.float32),
        river_storage_beta=np.array([0.6], dtype=np.float32),
        stream_width=np.zeros_like(np.array([0.6], dtype=np.float32)),
        bankfull_depth=np.full_like(np.array([0.6], dtype=np.float32), np.inf),
        floodplain_width=np.zeros_like(np.array([0.6], dtype=np.float32)),
        floodplain_conveyance=np.zeros_like(np.array([0.6], dtype=np.float32)),
        river_length=np.array([1000.0], dtype=np.float32),
        retention_node_id=np.array([-1], dtype=np.int32),
    )
    wb = WaterbodyCoupling(
        storage_m3=np.zeros(0, dtype=np.float64),
        prescribed_outflow_m3=np.zeros(0, dtype=np.float32),
        inflow_m3=np.zeros(0, dtype=np.float32),
        outflow_m3=np.zeros(0, dtype=np.float32),
        lake_area=np.zeros(0, dtype=np.float32),
        lake_factor=np.zeros(0, dtype=np.float32),
        outflow_height=np.zeros(0, dtype=np.float32),
        outflow_bed_elev=np.zeros(0, dtype=np.float32),
        inertial_wb_ds_k=np.zeros(0, dtype=np.int32),
        inertial_wb_ds_id=np.zeros(0, dtype=np.int32),
        lake_outflow_target_k=np.zeros(0, dtype=np.int32),
        lake_outflow_wb_id=np.zeros(0, dtype=np.int32),
        wb_to_wb_src_wb=np.zeros(0, dtype=np.int32),
        wb_to_wb_tgt_wb=np.zeros(0, dtype=np.int32),
        wb_terminal_wb_ids=np.zeros(0, dtype=np.int32),
    )
    ret = RetentionCoupling(
        storage_m3=np.zeros(0, dtype=np.float32),
        inflow_m3=np.zeros(0, dtype=np.float32),
        outflow_m3=np.zeros(0, dtype=np.float32),
        max_storage_m3=np.zeros(0, dtype=np.float32),
        inertial_retention_k=np.zeros(0, dtype=np.int32),
        inertial_retention_id=np.zeros(0, dtype=np.int32),
        controlled_retention=np.zeros(0, dtype=bool),
        activation_threshold_m3_s=np.zeros(0, dtype=np.float32),
        release_threshold_factor=np.float32(0.2),
    )
    return [
        np.float32(3600.0),
        np.float32(1.0 / 3600.0),
        np.array([previous_discharge], dtype=np.float32),
        np.array([storage], dtype=np.float64),
        np.array([sideflow], dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        np.zeros(1, dtype=np.float32),
        kin,
        wb,
        ret,
    ]


def test_kinematic_outflow_limited_to_stored_water() -> None:
    """Kinematic outflow beyond the stored water is limited, not booked as over-abstraction."""
    from geb.hydrology.routing.kinematic import _run_kinematic_step

    # Storage relation says much water (Q_prev = 10 m3/s), tracked storage is 100 m3.
    state = _single_reach_kinematic_state(
        previous_discharge=10.0, storage=100.0, sideflow=0.0
    )
    _run_kinematic_step(*state)
    storage, over_abstraction, discharge = state[3], state[7], state[10]
    assert over_abstraction[0] == 0.0
    assert storage[0] >= 0.0
    # Mass balance: everything that left is the water that was there.
    np.testing.assert_allclose(discharge[0] * 3600.0 + storage[0], 100.0, rtol=1e-5)


def test_kinematic_over_abstraction_when_abstraction_exceeds_storage() -> None:
    """Abstraction (negative sideflow) beyond the stored water is over-abstraction."""
    from geb.hydrology.routing.kinematic import _run_kinematic_step

    state = _single_reach_kinematic_state(
        previous_discharge=0.0, storage=100.0, sideflow=-150.0
    )
    _run_kinematic_step(*state)
    storage, over_abstraction, discharge = state[3], state[7], state[10]
    np.testing.assert_allclose(over_abstraction[0], 50.0, rtol=1e-5)
    assert storage[0] == 0.0
    assert discharge[0] == 0.0


def test_update_node_kinematic_valley_floor() -> None:
    """Above the banks a stream with a valley floor stores more water and flows slower.

    Steady state: with a constant inflow the outflow equals the inflow, whether the
    stream has a valley floor or not. A flood wave is damped by the valley floor, and
    a stream without one behaves exactly as before.
    """
    alpha, beta = np.float32(0.6), np.float32(0.6)
    width, bankfull_depth = np.float32(2.0), np.float32(0.3)
    bankfull_discharge = float((width * bankfull_depth / alpha) ** (1 / beta))
    common = dict(
        sideflow_m3_s=np.float32(0.0),
        evaporation_m3_s=np.float32(0.0),
        transmission_loss_m3_s=np.float32(0.0),
        river_storage_alpha=alpha,
        river_storage_beta=beta,
        timestep_s=np.float32(3600.0),
        river_length_m=np.float32(700.0),
    )
    valley = dict(
        stream_width_m=width,
        bankfull_depth_m=bankfull_depth,
        floodplain_width_m=np.float32(40.0),
        floodplain_conveyance=np.float32(np.sqrt(0.01) * 40.0 / 0.06),
    )
    # a channel without a stream width, banks or valley floor
    channel_only = dict(
        stream_width_m=np.float32(0.0),
        bankfull_depth_m=np.float32(np.inf),
        floodplain_width_m=np.float32(0.0),
        floodplain_conveyance=np.float32(0.0),
    )

    def route(inflows: list[float], **kwargs: np.float32) -> list[float]:
        q = np.float32(inflows[0])
        out = []
        for inflow in inflows:
            q, _, _ = update_node_kinematic(
                inflow_m3_s=np.float32(inflow),
                previous_discharge_m3_s=q,
                **common,
                **kwargs,
            )
            out.append(float(q))
        return out

    # below the banks the valley floor plays no part
    low = [0.5 * bankfull_discharge] * 3 + [0.8 * bankfull_discharge] * 5
    np.testing.assert_allclose(
        route(low, **valley), route(low, **channel_only), rtol=1e-5
    )

    # steady flow above the banks: outflow equals inflow
    steady = route([4.0 * bankfull_discharge] * 200, **valley)
    assert steady[-1] == pytest.approx(4.0 * bankfull_discharge, rel=1e-3)

    # a flood wave: the valley floor lowers and delays the peak, and no water is lost
    wave = (
        [0.5 * bankfull_discharge] * 3
        + [6.0 * bankfull_discharge] * 2
        + [0.5 * bankfull_discharge] * 40
    )
    with_valley = route(wave, **valley)
    without = route(wave, **channel_only)
    assert max(with_valley) < max(without)
    assert int(np.argmax(with_valley)) >= int(np.argmax(without))
    assert with_valley[-1] == pytest.approx(0.5 * bankfull_discharge, rel=2e-2)
    assert all(q >= 0.0 for q in with_valley)
