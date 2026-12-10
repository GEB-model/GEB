"""Tests for hydrological routing."""

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pyflwdir
import pytest
from affine import Affine

from geb.hydrology.routing import (
    create_river_network,
)
from geb.hydrology.routing.local_inertial import LocalInertial


def _make_local_inertial(
    dt: float | int,
    river_network: pyflwdir.FlwdirRaster,
    river_length: np.ndarray,
    river_width: np.ndarray | None = None,
    waterbody_ids: np.ndarray | None = None,
    river_ids: np.ndarray | None = None,
    is_waterbody_outflow: np.ndarray | None = None,
    retention_max_storage_m3: np.ndarray | None = None,
    retention_node_id: np.ndarray | None = None,
    controlled_retention: np.ndarray | None = None,
    retention_basin_release_threshold_factor: float = 0.9,
    bankfull_river_elevation_m: np.ndarray | None = None,
    manning_n: np.ndarray | None = None,
    use_kinematic: np.ndarray | None = None,
    rivers_gdf: gpd.GeoDataFrame | None = None,
    min_slope: float = 1e-4,
    shape_exponent: np.ndarray | float = 0.5,
    bankfull_depth_m: np.ndarray | float | None = None,
    floodplain_side_slope_m_per_m: np.ndarray | float | None = None,
    waterbody_lake_area: np.ndarray | None = None,
    waterbody_lake_factor: np.ndarray | None = None,
    waterbody_outflow_height: np.ndarray | None = None,
    waterbody_outflow_bed_elev: np.ndarray | None = None,
    river_storage_alpha: np.ndarray | None = None,
    river_storage_beta: np.ndarray | None = None,
) -> LocalInertial:
    """Helper to instantiate LocalInertial for unit tests with explicit required arrays.

    Returns:
        Configured LocalInertial router instance.
    """
    n_cells = river_length.size
    if river_width is None:
        river_width = np.full(n_cells, np.nan, dtype=np.float32)
    if waterbody_ids is None:
        waterbody_ids = np.full(n_cells, -1, dtype=np.int32)
    if river_ids is None:
        river_ids = np.arange(n_cells, dtype=np.int32)
    if is_waterbody_outflow is None:
        is_waterbody_outflow = np.zeros(n_cells, dtype=bool)
    if retention_max_storage_m3 is None:
        retention_max_storage_m3 = np.zeros(0, dtype=np.float32)
    if retention_node_id is None:
        retention_node_id = np.full(n_cells, -1, dtype=np.int32)
    if controlled_retention is None:
        controlled_retention = np.zeros(0, dtype=bool)
    if bankfull_river_elevation_m is None:
        bankfull_river_elevation_m = np.zeros(n_cells, dtype=np.float32)
    if manning_n is None:
        manning_n = np.full(n_cells, 0.03, dtype=np.float32)
    if use_kinematic is None:
        use_kinematic = np.isnan(river_width)
    if rivers_gdf is None:
        rivers_gdf = gpd.GeoDataFrame(
            {
                "downstream_ID": np.full(n_cells, -1, dtype=np.int32),
                "slope": np.full(n_cells, 0.001, dtype=np.float32),
            },
            index=river_ids,
        )
    if isinstance(shape_exponent, (int, float, np.floating)):
        shape_exponent = np.full(n_cells, shape_exponent, dtype=np.float32)
    if bankfull_depth_m is None:
        bankfull_depth_m = np.clip(
            np.where(
                np.isnan(river_width),
                np.float32(0.25),
                river_width / np.float32(20.0),
            ),
            np.float32(0.5),
            np.float32(3.0),
        ).astype(np.float32)
    elif isinstance(bankfull_depth_m, (int, float, np.floating)):
        bankfull_depth_m = np.full(n_cells, bankfull_depth_m, dtype=np.float32)

    if floodplain_side_slope_m_per_m is None:
        floodplain_side_slope_m_per_m = np.full(n_cells, 2.0, dtype=np.float32)
    elif isinstance(floodplain_side_slope_m_per_m, (int, float, np.floating)):
        floodplain_side_slope_m_per_m = np.full(
            n_cells, floodplain_side_slope_m_per_m, dtype=np.float32
        )

    if river_storage_alpha is None:
        river_storage_alpha = np.full(n_cells, 1.0, dtype=np.float32)
    if river_storage_beta is None:
        river_storage_beta = np.full(n_cells, 0.6, dtype=np.float32)

    n_wb: int = int(is_waterbody_outflow.sum())
    if waterbody_lake_area is None:
        waterbody_lake_area = np.ones(n_wb, dtype=np.float32) * np.float32(1e6)
    if waterbody_lake_factor is None:
        waterbody_lake_factor = np.ones(n_wb, dtype=np.float32)
    if waterbody_outflow_height is None:
        waterbody_outflow_height = np.zeros(n_wb, dtype=np.float32)
    if waterbody_outflow_bed_elev is None:
        waterbody_outflow_bed_elev = np.zeros(n_wb, dtype=np.float32)

    router = LocalInertial(
        dt=dt,
        river_network=river_network,
        river_length=river_length,
        river_width=river_width,
        waterbody_ids=waterbody_ids,
        river_ids=river_ids,
        is_waterbody_outflow=is_waterbody_outflow,
        retention_max_storage_m3=retention_max_storage_m3,
        retention_node_id=retention_node_id,
        controlled_retention=controlled_retention,
        retention_basin_release_threshold_factor=retention_basin_release_threshold_factor,
        bankfull_river_elevation_m=bankfull_river_elevation_m,
        manning_n=manning_n,
        floodplain_manning_n=manning_n,
        use_kinematic=use_kinematic,
        rivers_gdf=rivers_gdf,
        min_slope=min_slope,
        shape_exponent=shape_exponent,
        bankfull_depth_m=bankfull_depth_m,
        levee_depth_m=bankfull_depth_m,
        floodplain_side_slope_m_per_m=floodplain_side_slope_m_per_m,
        floodplain_profile_widths_m=np.zeros((n_cells, 10), dtype=np.float32),
        floodplain_dead_storage_areas_m2=np.zeros((n_cells, 10), dtype=np.float32),
        waterbody_lake_area=waterbody_lake_area,
        waterbody_lake_factor=waterbody_lake_factor,
        waterbody_outflow_height=waterbody_outflow_height,
        waterbody_outflow_bed_elev=waterbody_outflow_bed_elev,
        river_storage_alpha=river_storage_alpha,
        river_storage_beta=river_storage_beta,
        stream_width_m=np.zeros_like(river_storage_beta),
        stream_bankfull_depth_m=np.full_like(river_storage_beta, np.inf),
        stream_floodplain_width_m=np.zeros_like(river_storage_beta),
        stream_floodplain_conveyance=np.zeros_like(river_storage_beta),
        in_spinup=True,
    )
    router.initialize_stage(
        waterbody_storage_m3=np.zeros(n_wb, dtype=np.float64) if n_wb > 0 else None
    )
    return router


def _make_two_cell_router(
    dt: int,
    activation_threshold_m3_per_s: float,
    max_storage_m3: float,
    controlled: bool,
    release_threshold_factor: float = 0.9,
) -> tuple[LocalInertial, np.ndarray, np.ndarray, np.ndarray]:
    """Build a minimal two-cell LocalInertial router with a single retention basin.

    Returns:
        Tuple of (router, mask, controlled_threshold, uncontrolled_threshold).
    """
    ldd = np.array([[2], [5]], dtype=np.uint8)
    mask = np.ones((2, 1), dtype=bool)

    river_network = create_river_network(ldd, mask, transform=Affine.identity())

    n_cells = mask.sum()
    retention_node_id = np.array([-1, 0], dtype=np.int32)
    retention_max_storage_m3 = np.array([max_storage_m3], dtype=np.float32)
    controlled_retention = np.array([controlled], dtype=bool)

    if controlled:
        threshold_controlled = np.array(
            [activation_threshold_m3_per_s], dtype=np.float32
        )
        threshold_uncontrolled = np.array([0.0], dtype=np.float32)
    else:
        threshold_controlled = np.array([0.0], dtype=np.float32)
        threshold_uncontrolled = np.array(
            [activation_threshold_m3_per_s], dtype=np.float32
        )

    router = _make_local_inertial(
        dt=dt,
        river_network=river_network,
        river_length=np.ones(n_cells, dtype=np.float32),
        waterbody_ids=np.full(n_cells, -1, dtype=np.int32),
        is_waterbody_outflow=np.zeros(n_cells, dtype=bool),
        retention_max_storage_m3=retention_max_storage_m3,
        retention_node_id=retention_node_id,
        controlled_retention=controlled_retention,
        retention_basin_release_threshold_factor=release_threshold_factor,
        use_kinematic=np.ones(n_cells, dtype=bool),
    )
    return router, mask, threshold_controlled, threshold_uncontrolled


def _run_retention_step(
    router: LocalInertial,
    mask: np.ndarray,
    upstream_discharge_m3_per_s: float,
    initial_retention_storage_m3: float = 0.0,
    retention_activation_threshold_m3_s: np.ndarray | None = None,
    previous_downstream_discharge_m3_per_s: float | None = None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run a single LocalInertial step for the two-cell retention test network.

    Args:
        router: LocalInertial router instance.
        mask: Active cell mask array.
        upstream_discharge_m3_per_s: Inflow discharge rate to upstream reach (m³/s).
        initial_retention_storage_m3: Initial storage in retention basin (m³).
        retention_activation_threshold_m3_s: Discharge threshold array activating retention intake (m³/s).
        previous_downstream_discharge_m3_per_s: Downstream reach discharge at previous step (m³/s).
            Defaults to upstream_discharge_m3_per_s * 0.99999 (rising limb) if None.

    Returns:
        Tuple of (retention_storage_out, retention_inflow, retention_outflow).
    """
    prev_ds: float = (
        upstream_discharge_m3_per_s * 0.99999
        if previous_downstream_discharge_m3_per_s is None
        else previous_downstream_discharge_m3_per_s
    )
    Q_prev: np.ndarray = np.array(
        [upstream_discharge_m3_per_s, prev_ds],
        dtype=np.float32,
    )
    sideflow: np.ndarray = np.array(
        [upstream_discharge_m3_per_s * router.dt, 0.0], dtype=np.float32
    )
    river_storage: np.ndarray = np.zeros(mask.sum(), dtype=np.float64)
    retention_storage: np.ndarray = np.array(
        [initial_retention_storage_m3], dtype=np.float32
    )
    if retention_activation_threshold_m3_s is None:
        retention_activation_threshold_m3_s = np.zeros(1, dtype=np.float32)

    (
        Q_out,
        river_storage_out,
        actual_evap,
        actual_trans_loss,
        over_abs,
        wb_storage_out,
        wb_inflow_out,
        outflow_at_pits,
        retention_storage_out,
        retention_inflow,
        retention_outflow,
        _,
        _,
    ) = router.step(
        Q_prev_m3_s=Q_prev,
        river_storage_m3=river_storage,
        sideflow_m3=sideflow,
        evaporation_m3=np.zeros_like(sideflow),
        transmission_loss_m3=np.zeros_like(sideflow),
        waterbody_storage_m3=np.zeros(0, dtype=np.float64),
        outflow_per_waterbody_m3=np.zeros(0, dtype=np.float32),
        retention_storage_m3=retention_storage,
        retention_activation_threshold_m3_s=retention_activation_threshold_m3_s,
    )
    return retention_storage_out, retention_inflow, retention_outflow


def test_retention_no_diversion_below_threshold() -> None:
    """No water is diverted when discharge is strictly below the activation threshold."""
    dt = 1
    discharge_m3_per_s = 5.0
    activation_threshold_m3_per_s = 7.0

    router, mask, threshold_controlled, threshold_uncontrolled = _make_two_cell_router(
        dt=dt,
        activation_threshold_m3_per_s=activation_threshold_m3_per_s,
        max_storage_m3=100.0,
        controlled=True,
    )
    retention_storage, retention_inflow, retention_outflow = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=discharge_m3_per_s,
        retention_activation_threshold_m3_s=threshold_controlled,
    )

    assert retention_inflow[0] == pytest.approx(0.0)
    assert retention_storage[0] == pytest.approx(0.0)
    assert retention_outflow[0] == pytest.approx(0.0)


def test_retention_no_diversion_at_threshold() -> None:
    """No water is diverted when discharge equals the activation threshold exactly."""
    dt = 1
    threshold = 7.0

    router, mask, threshold_controlled, threshold_uncontrolled = _make_two_cell_router(
        dt=dt,
        activation_threshold_m3_per_s=threshold,
        max_storage_m3=100.0,
        controlled=True,
    )
    retention_storage, retention_inflow, retention_outflow = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=threshold,
        retention_activation_threshold_m3_s=threshold_controlled,
    )

    assert retention_inflow[0] == pytest.approx(0.0)
    assert retention_storage[0] == pytest.approx(0.0)


def test_retention_inflow_limited_to_discharge_above_threshold() -> None:
    """Diverted volume is capped at (discharge − threshold) × dt."""
    dt = 1
    discharge_m3_per_s = 10.0
    activation_threshold_m3_per_s = 7.0
    expected_diversion_m3 = (discharge_m3_per_s - activation_threshold_m3_per_s) * dt

    router, mask, threshold_controlled, threshold_uncontrolled = _make_two_cell_router(
        dt=dt,
        activation_threshold_m3_per_s=activation_threshold_m3_per_s,
        max_storage_m3=100.0,
        controlled=False,
    )
    retention_storage, retention_inflow, retention_outflow = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=discharge_m3_per_s,
        retention_activation_threshold_m3_s=threshold_uncontrolled,
    )

    np.testing.assert_allclose(
        retention_inflow[0],
        expected_diversion_m3,
        rtol=1e-4,
    )
    assert retention_storage[0] > 0.0


def test_retention_inflow_limited_to_discharge_above_threshold_with_longer_dt() -> None:
    """Activation-threshold limit scales correctly with a longer time step."""
    dt = 3600
    discharge_m3_per_s = 10.0
    activation_threshold_m3_per_s = 7.0
    expected_diversion_m3 = (discharge_m3_per_s - activation_threshold_m3_per_s) * dt

    router, mask, threshold_controlled, threshold_uncontrolled = _make_two_cell_router(
        dt=dt,
        activation_threshold_m3_per_s=activation_threshold_m3_per_s,
        max_storage_m3=500_000.0,
        controlled=False,
    )
    retention_storage, retention_inflow, _ = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=discharge_m3_per_s,
        retention_activation_threshold_m3_s=threshold_uncontrolled,
    )

    np.testing.assert_allclose(
        retention_inflow[0],
        expected_diversion_m3,
        rtol=1e-4,
    )


def test_retention_controlled_uses_controlled_threshold() -> None:
    """A controlled retention basin uses the controlled activation-threshold array."""
    dt = 1
    discharge_m3_per_s = 8.0
    controlled_threshold = 6.0
    expected_diversion_m3 = (discharge_m3_per_s - controlled_threshold) * dt

    ldd = np.array([[2], [5]], dtype=np.uint8)
    mask = np.ones((2, 1), dtype=bool)
    river_network = create_river_network(ldd, mask, transform=Affine.identity())
    n_cells = mask.sum()

    threshold_controlled = np.array([controlled_threshold], dtype=np.float32)
    router = _make_local_inertial(
        dt=dt,
        river_network=river_network,
        river_length=np.ones(n_cells, dtype=np.float32),
        waterbody_ids=np.full(n_cells, -1, dtype=np.int32),
        is_waterbody_outflow=np.zeros(n_cells, dtype=bool),
        retention_max_storage_m3=np.array([100.0], dtype=np.float32),
        retention_node_id=np.array([-1, 0], dtype=np.int32),
        controlled_retention=np.array([True], dtype=bool),
        retention_basin_release_threshold_factor=0.9,
        use_kinematic=np.ones(n_cells, dtype=bool),
    )
    _, retention_inflow, _ = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=discharge_m3_per_s,
        retention_activation_threshold_m3_s=threshold_controlled,
    )

    np.testing.assert_allclose(retention_inflow[0], expected_diversion_m3, rtol=1e-4)


def test_retention_uncontrolled_uses_uncontrolled_threshold() -> None:
    """An uncontrolled retention basin uses the uncontrolled activation-threshold array."""
    dt = 1
    discharge_m3_per_s = 8.0
    uncontrolled_threshold = 6.0
    expected_diversion_m3 = (discharge_m3_per_s - uncontrolled_threshold) * dt

    ldd = np.array([[2], [5]], dtype=np.uint8)
    mask = np.ones((2, 1), dtype=bool)
    river_network = create_river_network(ldd, mask, transform=Affine.identity())
    n_cells = mask.sum()

    threshold_uncontrolled = np.array([uncontrolled_threshold], dtype=np.float32)
    router = _make_local_inertial(
        dt=dt,
        river_network=river_network,
        river_length=np.ones(n_cells, dtype=np.float32),
        waterbody_ids=np.full(n_cells, -1, dtype=np.int32),
        is_waterbody_outflow=np.zeros(n_cells, dtype=bool),
        retention_max_storage_m3=np.array([100.0], dtype=np.float32),
        retention_node_id=np.array([-1, 0], dtype=np.int32),
        controlled_retention=np.array([False], dtype=bool),
        retention_basin_release_threshold_factor=0.9,
        use_kinematic=np.ones(n_cells, dtype=bool),
    )
    _, retention_inflow, _ = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=discharge_m3_per_s,
        retention_activation_threshold_m3_s=threshold_uncontrolled,
    )

    np.testing.assert_allclose(retention_inflow[0], expected_diversion_m3, rtol=1e-4)


def test_retention_basin_evaporation_logic() -> None:
    """Test the calculation logic for retention basin evaporation."""
    retention_max_storage_m3 = np.array([300.0, 600.0], dtype=np.float32)
    retention_basin_ids = np.array([0, 0, 1, -1], dtype=np.int32)
    potential_open_water_evaporation_m_hour = np.array(
        [0.01, 0.02, 0.03, 0.04], dtype=np.float32
    )
    retention_basin_storage_m3 = np.array([100.0, 50.0], dtype=np.float32)

    retention_basin_area = retention_max_storage_m3 / 3.0
    retention_mask = retention_basin_ids != -1
    count = np.bincount(
        retention_basin_ids[retention_mask], minlength=len(retention_basin_area)
    )

    et_sum = np.bincount(
        retention_basin_ids[retention_mask],
        weights=potential_open_water_evaporation_m_hour[retention_mask],
        minlength=len(retention_basin_area),
    )

    avg_et = et_sum / np.maximum(count, 1)
    potential_evaporation_m3 = avg_et * retention_basin_area
    actual_evaporation_m3 = np.minimum(
        potential_evaporation_m3, retention_basin_storage_m3
    )

    assert np.allclose(actual_evaporation_m3, np.array([1.5, 6.0], dtype=np.float32))

    retention_basin_storage_m3 -= actual_evaporation_m3
    assert np.allclose(
        retention_basin_storage_m3, np.array([98.5, 44.0], dtype=np.float32)
    )


def test_retention_release_at_low_flow() -> None:
    """Water is released from the basin back into the river when flow is low on the falling limb."""
    dt = 1
    activation_threshold = 10.0
    initial_storage = 1000.0
    low_discharge = 2.0

    router, mask, threshold_controlled, threshold_uncontrolled = _make_two_cell_router(
        dt=dt,
        activation_threshold_m3_per_s=activation_threshold,
        max_storage_m3=2000.0,
        controlled=True,
        release_threshold_factor=0.75,
    )

    # Previous discharge is higher than current discharge (falling limb: 2.0 <= 4.0)
    storage_out, inflow, outflow = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=low_discharge,
        initial_retention_storage_m3=initial_storage,
        retention_activation_threshold_m3_s=threshold_controlled,
        previous_downstream_discharge_m3_per_s=4.0,
    )

    assert outflow[0] == pytest.approx(5.5, rel=1e-4)
    assert storage_out[0] == pytest.approx(994.5, rel=1e-4)
    assert inflow[0] == pytest.approx(0.0)


def test_retention_no_release_on_rising_limb() -> None:
    """Water is not released from the basin during low flow if on a rising limb."""
    dt = 1
    activation_threshold = 10.0
    initial_storage = 1000.0
    low_discharge = 2.0

    router, mask, threshold_controlled, threshold_uncontrolled = _make_two_cell_router(
        dt=dt,
        activation_threshold_m3_per_s=activation_threshold,
        max_storage_m3=2000.0,
        controlled=True,
        release_threshold_factor=0.75,
    )

    # Previous discharge is lower than current discharge (rising limb: 2.0 > 1.0)
    storage_out, inflow, outflow = _run_retention_step(
        router,
        mask,
        upstream_discharge_m3_per_s=low_discharge,
        initial_retention_storage_m3=initial_storage,
        retention_activation_threshold_m3_s=threshold_controlled,
        previous_downstream_discharge_m3_per_s=1.0,
    )

    assert outflow[0] == pytest.approx(0.0)
    assert storage_out[0] == pytest.approx(initial_storage)
    assert inflow[0] == pytest.approx(0.0)


def test_inertial_retention_release_falling_vs_rising_limb() -> None:
    """Local inertial routing only releases retention water on the falling limb."""
    dt: int = 15
    activation_threshold: float = 10.0
    initial_storage: float = 1000.0
    low_discharge: float = 2.0
    n_cells: int = 2

    ldd: np.ndarray = np.array([[2], [5]], dtype=np.uint8)
    mask: np.ndarray = np.ones((2, 1), dtype=bool)
    river_network: pyflwdir.FlwdirRaster = create_river_network(
        ldd, mask, transform=Affine.identity()
    )

    retention_node_id: np.ndarray = np.array([-1, 0], dtype=np.int32)
    retention_max_storage_m3: np.ndarray = np.array([2000.0], dtype=np.float32)
    controlled_retention: np.ndarray = np.array([True], dtype=bool)
    threshold_controlled: np.ndarray = np.array(
        [activation_threshold], dtype=np.float32
    )

    router: LocalInertial = _make_local_inertial(
        dt=dt,
        river_network=river_network,
        river_length=np.full(n_cells, 500.0, dtype=np.float32),
        river_width=np.full(n_cells, 20.0, dtype=np.float32),
        bankfull_river_elevation_m=np.array([10.0, 9.0], dtype=np.float32),
        waterbody_ids=np.full(n_cells, -1, dtype=np.int32),
        is_waterbody_outflow=np.zeros(n_cells, dtype=bool),
        retention_max_storage_m3=retention_max_storage_m3,
        retention_node_id=retention_node_id,
        controlled_retention=controlled_retention,
        retention_basin_release_threshold_factor=0.75,
        use_kinematic=np.zeros(n_cells, dtype=bool),
    )

    # Lateral sideflow into reach 1 gives an available flow rate of 3.0 m³/s at the basin.
    sideflow: np.ndarray = np.array([0.0, 3.0 * dt], dtype=np.float32)

    # 1. Falling limb: previous downstream discharge was higher (5.0 m³/s > 3.0 m³/s)
    res_falling = router.step(
        Q_prev_m3_s=np.array([0.0, 5.0], dtype=np.float32),
        river_storage_m3=np.zeros(2, dtype=np.float64),
        sideflow_m3=sideflow,
        evaporation_m3=np.zeros(2, dtype=np.float32),
        transmission_loss_m3=np.zeros(2, dtype=np.float32),
        waterbody_storage_m3=np.zeros(0, dtype=np.float64),
        outflow_per_waterbody_m3=np.zeros(0, dtype=np.float32),
        retention_storage_m3=np.array([initial_storage], dtype=np.float32),
        retention_activation_threshold_m3_s=threshold_controlled,
    )
    storage_falling: np.ndarray = res_falling[8]
    inflow_falling: np.ndarray = res_falling[9]
    outflow_falling: np.ndarray = res_falling[10]
    assert outflow_falling[0] > 0.0
    assert storage_falling[0] < initial_storage
    assert inflow_falling[0] == pytest.approx(0.0)

    # 2. Rising limb: previous downstream discharge was lower (1.0 m³/s < 3.0 m³/s)
    res_rising = router.step(
        Q_prev_m3_s=np.array([0.0, 1.0], dtype=np.float32),
        river_storage_m3=np.zeros(2, dtype=np.float64),
        sideflow_m3=sideflow,
        evaporation_m3=np.zeros(2, dtype=np.float32),
        transmission_loss_m3=np.zeros(2, dtype=np.float32),
        waterbody_storage_m3=np.zeros(0, dtype=np.float64),
        outflow_per_waterbody_m3=np.zeros(0, dtype=np.float32),
        retention_storage_m3=np.array([initial_storage], dtype=np.float32),
        retention_activation_threshold_m3_s=threshold_controlled,
    )
    storage_rising: np.ndarray = res_rising[8]
    inflow_rising: np.ndarray = res_rising[9]
    outflow_rising: np.ndarray = res_rising[10]
    assert outflow_rising[0] == pytest.approx(0.0)
    assert storage_rising[0] == pytest.approx(initial_storage)
    assert inflow_rising[0] == pytest.approx(0.0)


def test_retention_basin_evaporation_uses_mean_reference_et() -> None:
    """Basin evaporation is the mean cell reference ET times the basin area, not summed per cell."""
    from geb.hydrology.routing import _compute_retention_basin_evaporation

    potential_evaporation_m = np.array([0.001, 0.003, 0.002, 0.0], dtype=np.float32)
    cell_indices = np.array([0, 1, 2], dtype=np.int32)
    cell_basin_ids = np.array([0, 0, 1], dtype=np.int32)
    cell_counts = np.array([2, 1], dtype=np.int32)
    area = np.array([1000.0, 500.0], dtype=np.float32)
    storage = np.array([100.0, 0.5], dtype=np.float32)
    pot_buf = np.zeros(2, dtype=np.float32)
    act_buf = np.zeros(2, dtype=np.float32)

    _compute_retention_basin_evaporation(
        retention_cell_indices=cell_indices,
        retention_cell_basin_ids=cell_basin_ids,
        retention_basin_cell_counts=cell_counts,
        retention_basin_area=area,
        potential_evaporation_m=potential_evaporation_m,
        retention_storage=storage,
        pot_evap_buf=pot_buf,
        act_evap_buf=act_buf,
    )

    # Basin 0: mean ET 0.002 m over 1000 m² -> 2 m³.
    np.testing.assert_allclose(act_buf[0], 2.0, rtol=1e-6)
    np.testing.assert_allclose(storage[0], 98.0, rtol=1e-6)
    # Basin 1: potential 1 m³ limited by 0.5 m³ storage.
    np.testing.assert_allclose(act_buf[1], 0.5, rtol=1e-6)
    np.testing.assert_allclose(storage[1], 0.0, atol=1e-7)


def test_inertial_retention_diversion_conserves_mass() -> None:
    """Diverting into a retention basin in an inertial reach does not create water."""
    dt: int = 3600
    n_cells: int = 2

    ldd: np.ndarray = np.array([[2], [5]], dtype=np.uint8)
    mask: np.ndarray = np.ones((2, 1), dtype=bool)
    river_network: pyflwdir.FlwdirRaster = create_river_network(
        ldd, mask, transform=Affine.identity()
    )

    router: LocalInertial = _make_local_inertial(
        dt=dt,
        river_network=river_network,
        river_length=np.full(n_cells, 500.0, dtype=np.float32),
        river_width=np.full(n_cells, 20.0, dtype=np.float32),
        bankfull_river_elevation_m=np.array([10.0, 9.0], dtype=np.float32),
        waterbody_ids=np.full(n_cells, -1, dtype=np.int32),
        is_waterbody_outflow=np.zeros(n_cells, dtype=bool),
        retention_max_storage_m3=np.array([1e7], dtype=np.float32),
        retention_node_id=np.array([-1, 0], dtype=np.int32),
        controlled_retention=np.array([False], dtype=bool),
        retention_basin_release_threshold_factor=0.5,
        use_kinematic=np.zeros(n_cells, dtype=bool),
    )

    # Large lateral inflow into empty reaches on a rising limb: the intake diverts.
    sideflow: np.ndarray = np.array([20.0 * dt, 20.0 * dt], dtype=np.float32)
    initial_storage: np.ndarray = np.array([100.0, 100.0], dtype=np.float64)
    res = router.step(
        Q_prev_m3_s=np.zeros(2, dtype=np.float32),
        river_storage_m3=initial_storage.copy(),
        sideflow_m3=sideflow,
        evaporation_m3=np.zeros(2, dtype=np.float32),
        transmission_loss_m3=np.zeros(2, dtype=np.float32),
        waterbody_storage_m3=np.zeros(0, dtype=np.float64),
        outflow_per_waterbody_m3=np.zeros(0, dtype=np.float32),
        retention_storage_m3=np.zeros(1, dtype=np.float32),
        retention_activation_threshold_m3_s=np.array([1.0], dtype=np.float32),
    )
    river_storage: np.ndarray = res[1]
    outflow_at_pits: float = float(res[7])
    retention_inflow: np.ndarray = res[9]
    retention_outflow: np.ndarray = res[10]

    assert retention_inflow[0] > 0.0
    assert (river_storage >= 0.0).all()
    water_in = float(initial_storage.sum() + sideflow.sum())
    water_out = (
        float(river_storage.sum())
        + outflow_at_pits
        + float(retention_inflow[0])
        - float(retention_outflow[0])
    )
    assert water_out == pytest.approx(water_in, rel=1e-4)
