"""Check construction-year activation with the incoming routing solver."""

# Project instructions require explicit None returns and assertion documentation.
# ruff: noqa: DOC202, DOC502

from datetime import datetime
from unittest.mock import Mock

import geopandas as gpd
import numpy as np
import pytest
from affine import Affine

from geb.hydrology.routing import Routing, RoutingVariables, create_river_network
from geb.hydrology.waterbodies import LAKE, RESERVOIR, WaterBodies, WaterBodyVariables


def _make_reservoir_routing(existing_lake: bool) -> tuple[Routing, WaterBodies, Mock]:
    """Build a four-cell river with a future reservoir and optional active lake.

    Args:
        existing_lake: Whether stable waterbody ID 1 starts as an active lake.

    Returns:
        Routing, waterbody state and model with lengths in meters and storage in m³.

    Raises:
        AssertionError: If the initial active topology has unexpected waterbody IDs.
    """
    routing: Routing = Routing.__new__(Routing)
    waterbodies: WaterBodies = WaterBodies.__new__(WaterBodies)
    model: Mock = Mock(
        in_spinup=False,
        timing=False,
        current_time=datetime(1999, 1, 1),
        current_day_of_year=1,
        current_timestep=0,
    )
    model.config = {"hydrology": {"routing": {"lake_outflow_multiplier": 1.0}}}
    model.files = {
        "grid": {
            "routing/floodplain_side_slope_m_per_m": "slope",
            "routing/floodplain_profile_widths_m": "profile",
            "routing/floodplain_storage_areas_m2_per_m": "storage",
            "routing/river_slope_m_per_m": "river_slope",
            "routing/river_surface_elevation_m": "bed",
        }
    }
    routing.model = waterbodies.model = model
    routing.config = {
        "retention_basins": {"release_threshold_factor": 1.0},
        "river_depth": {"shape_exponent": 0.5},
        "river_width": {"default_alpha": 7.2, "beta": 0.5},
        "max_threads": 1,
        "riverbed_hydraulic_conductivity_multiplier": 0.1,
    }
    grid: Mock = Mock(compressed_size=4)
    grid.var.river_length = np.full(4, 1000.0, dtype=np.float32)
    grid.var.river_mannings = np.full(4, 0.03, dtype=np.float32)
    grid.var.cell_area = np.full(4, 1e6, dtype=np.float32)
    grid.var.groundwater_hydraulic_conductivity_m_per_day = np.zeros(
        (1, 4), dtype=np.float32
    )
    grid.var.heads = np.zeros((1, 4), dtype=np.float32)
    grid.var.layer_boundary_elevation = np.zeros((1, 4), dtype=np.float32)
    grid.var.river_slope_m_per_m = np.full(4, 0.01, dtype=np.float32)
    grid.load2d.side_effect = lambda path: (
        np.array([30, 20, 10, 0], dtype=np.float32)
        if path == "bed"
        else grid.var.river_slope_m_per_m.copy()
        if path == "river_slope"
        else np.full(4, 2.0, dtype=np.float32)
    )
    grid.load3d.return_value = np.zeros((10, 4), dtype=np.float32)
    routing.grid = waterbodies.grid = grid
    groundwater: Mock = Mock(
        hydraulic_conductivity_m_per_day=np.zeros((1, 4), dtype=np.float32),
        drain_conductance_m2_per_hour=np.zeros(4, dtype=np.float64),
        drain_storage_coefficient_m2=np.ones(4, dtype=np.float64),
        aquifer_top_m=np.zeros(4, dtype=np.float64),
        drain_confined_storage_coefficient_m2=np.ones(4, dtype=np.float64),
    )
    groundwater.get_river_seepage_conductance.return_value = np.zeros(
        4, dtype=np.float64
    )
    groundwater.get_drain_elevation.return_value = np.zeros(4, dtype=np.float64)
    groundwater.modflow.available_groundwater_m3 = np.zeros(4, dtype=np.float64)
    hydrology: Mock = Mock(
        routing=routing, waterbodies=waterbodies, groundwater=groundwater
    )
    routing.hydrology = waterbodies.hydrology = hydrology
    model.hydrology = hydrology
    waterbodies.var = WaterBodyVariables()
    waterbodies.var.all_waterbody_ids = np.array([0, -1, 1, -1], dtype=np.int32)
    waterbodies.var.waterbody_outflow_linear_mapping = np.array([0, 2], dtype=np.int32)
    waterbodies.var.waterbody_type = np.array(
        [RESERVOIR, LAKE if existing_lake else RESERVOIR], dtype=np.int32
    )
    waterbodies.var.construction_year = np.array(
        [2000, 0 if existing_lake else 2001], dtype=np.int32
    )
    waterbodies.var.active = np.array([False, existing_lake])
    waterbodies.var.lake_area = np.full(2, 1e6, dtype=np.float32)
    waterbodies.var.capacity = np.full(2, 1e7, dtype=np.float64)
    waterbodies.var.average_discharge_m3_per_s = np.full(2, 1.0, dtype=np.float32)
    waterbodies.var.storage = np.array([0.0, 1000.0 if existing_lake else 0.0])
    waterbodies.set_active_waterbody_maps()
    waterbodies.report = Mock()
    waterbodies.substep = Mock(
        return_value=(np.zeros(2, dtype=np.float32), np.zeros(2, dtype=np.float32))
    )

    routing.var = RoutingVariables()
    routing.var.rivers = gpd.GeoDataFrame(
        {
            "represented_in_grid": [True],
            "return_period_2_years_daily_m3_per_s": [np.nan],
            "downstream_ID": [-1],
            "slope": [0.01],
        },
        index=[10],
    )
    routing.var.river_ids = np.where(grid.var.waterbody_ids == -1, 10, -1).astype(
        np.int32
    )
    routing.var.river_storage_m3 = np.where(grid.var.waterbody_ids == -1, 100.0, 0.0)
    routing.var.water_stage_m = np.array([30, 20, 10, 0], dtype=np.float32)
    routing.var.discharge_in_rivers_m3_s_substep = np.where(
        grid.var.waterbody_ids == -1, 0.0, np.nan
    ).astype(np.float32)
    routing.var.retention_basin_storage_m3 = np.zeros(0, dtype=np.float32)
    routing.var.discharge_m3_s_per_substep = np.zeros((24, 4), dtype=np.float32)
    routing.var.retention_basin_storage_m3_per_substep = np.zeros(
        (24, 4), dtype=np.float32
    )
    routing.var.discharge_m3_s = np.zeros(4, dtype=np.float32)
    routing.var.river_width_alpha = np.ones(4, dtype=np.float32)
    routing.var.river_width_beta = np.full(4, 0.5, dtype=np.float32)
    routing.var.river_transmission_loss_m3 = np.zeros(4, dtype=np.float32)
    routing.fix_river_geometry_after_spinup = True
    routing.var.river_storage_alpha = np.ones(4, dtype=np.float32)
    routing.var.river_storage_beta = np.full(4, 0.6, dtype=np.float32)
    routing.retention_max_storage_m3 = np.zeros(0, dtype=np.float32)
    routing.retention_basin_ids = np.full(4, -1, dtype=np.int32)
    routing.controlled_retention = np.zeros(0, dtype=bool)
    routing.retention_activation_threshold_m3_s = np.zeros(0, dtype=np.float32)
    routing.retention_basin_data = gpd.GeoDataFrame()
    routing._pot_evap_ret_buf = routing._retention_act_evap_buf = np.zeros(
        0, dtype=np.float32
    )
    for name in [
        "_potential_river_evaporation_buffer_m3",
        "_side_flow_buffer_m3",
        "_potential_transmission_loss_buffer_m3",
        "_wetted_channel_area_buffer_m2",
        "_riverbed_hydraulic_conductivity_m_per_s",
        "_over_abstraction_daily",
        "_evaporation_in_rivers_m3",
    ]:
        setattr(routing, name, np.zeros(4, dtype=np.float32))
    routing._groundwater_head_top_layer_m = np.zeros(4, dtype=np.float64)
    routing._river_seepage_conductance_m2_per_hour = np.zeros(4, dtype=np.float64)
    routing._seepage_conductance_buffer_m2_per_hour = np.zeros(4, dtype=np.float64)
    routing._maximum_seepage_buffer_m3_per_hour = np.zeros(4, dtype=np.float64)
    routing.groundwater_drainage_m3 = np.zeros(4, dtype=np.float64)
    routing.groundwater_drainage_m3_per_hour = np.zeros((24, 4), dtype=np.float32)
    routing._groundwater_drainage_buffer_m3 = np.zeros(4, dtype=np.float64)
    routing._remaining_groundwater_storage_m3 = np.zeros(4, dtype=np.float64)
    routing._inflow_list = []
    routing.inflow_idx = -1
    # Configure the mock before assigning it, so the type checker sees a Mock and not
    # the bound methods of the real Channels class.
    channels: Mock = Mock(has_simulated_bankfull_q=False)
    channels.calculate_bankfull_width.return_value = np.full(4, 10.0, dtype=np.float32)
    channels.calculate_bankfull_depth.return_value = np.full(4, 2.0, dtype=np.float32)
    channels.calculate_levee_depth.return_value = np.full(4, 2.0, dtype=np.float32)
    channels.get_mean_flow_water_width_m.return_value = np.full(
        4, 10.0, dtype=np.float32
    )
    routing.channels = channels
    routing._stream_width_m = np.ones(4, dtype=np.float32)
    routing._stream_bankfull_depth_m = np.full(4, np.inf, dtype=np.float32)
    routing._stream_floodplain_width_m = np.zeros(4, dtype=np.float32)
    routing._stream_floodplain_conveyance = np.zeros(4, dtype=np.float32)
    routing._assign_flood_protection_standards = Mock()
    routing._set_retention_activation_thresholds = Mock()
    routing.get_floodplain_manning_n = Mock(
        return_value=np.full(4, 0.05, dtype=np.float32)
    )
    routing.report = routing.update_return_periods = Mock()
    # This straight river keeps the same geometry; only the reservoir mask changes.
    routing.update_river_cells = Mock(
        side_effect=lambda: setattr(
            routing.var,
            "river_ids",
            np.where(grid.var.waterbody_ids == -1, 10, -1).astype(np.int32),
        )
    )
    routing.river_network = create_river_network(
        np.array([[2], [2], [2], [5]], dtype=np.uint8),
        np.ones((4, 1), dtype=bool),
        Affine.identity(),
    )
    routing._compressed_ds = routing.river_network.idxs_ds.astype(np.int32)
    routing.set_router(initialize_storage=False)
    # The synthetic channel stores 100 m³ per river cell and starts with its
    # corresponding water stage, as it would when restored from a checkpoint.
    routing.router.initialize_stage(
        river_storage_m3=routing.var.river_storage_m3,
        waterbody_storage_m3=waterbodies.var.storage[
            routing._routing_waterbody_indices
        ],
    )
    routing.var.water_stage_m = routing.router.get_water_stage()
    assert routing.router.n_wb == int(existing_lake)
    np.testing.assert_array_equal(
        routing._routing_waterbody_indices, [1] if existing_lake else []
    )
    return routing, waterbodies, model


@pytest.mark.parametrize("existing_lake", [False, True])
def test_construction_with_incoming_solver(existing_lake: bool) -> None:
    """Keep water and stable model IDs when a future reservoir starts operating.

    Args:
        existing_lake: Start with lake ID 1 active, or with both reservoirs unbuilt.

    Returns:
        None.

    Raises:
        AssertionError: If activation changes stored water or stable waterbody IDs.
    """
    routing: Routing
    waterbodies: WaterBodies
    model: Mock
    routing, waterbodies, model = _make_reservoir_routing(existing_lake)
    zeros: np.ndarray = np.zeros((24, 4), dtype=np.float32)
    initial_storage: float = float(
        waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum()
    )
    _, loss, _ = routing.step(zeros, zeros[0], zeros[0], zeros)
    assert waterbodies.var.storage[0] == 0
    assert np.isclose(
        waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum() + loss,
        initial_storage,
        atol=0.01,
    )
    before_construction: float = float(
        waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum()
    )
    model.current_time = datetime(2000, 1, 1)
    lake_storage_before_activation: float = float(waterbodies.var.storage[1])
    waterbodies.step()
    if existing_lake:
        assert waterbodies.var.storage[1] == lake_storage_before_activation
    assert np.isclose(
        waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum(),
        before_construction,
        atol=0.01,
    )
    assert routing.router.n_wb == 1 + int(existing_lake)
    _, loss, _ = routing.step(zeros, zeros[0], zeros[0], zeros)
    assert np.isclose(
        waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum() + loss,
        before_construction,
        atol=0.01,
    )

    # A second construction year must also rebuild the topology without losing water.
    if not existing_lake:
        model.current_time = datetime(2001, 1, 1)
        before_second_construction: float = float(
            waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum()
        )
        waterbodies.step()
        assert routing.router.n_wb == 2
        np.testing.assert_array_equal(routing._routing_waterbody_indices, [0, 1])
        assert np.isclose(
            waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum(),
            before_second_construction,
            atol=0.01,
        )
        _, loss, _ = routing.step(zeros, zeros[0], zeros[0], zeros)
        assert np.isclose(
            waterbodies.var.storage.sum() + routing.var.river_storage_m3.sum() + loss,
            before_second_construction,
            atol=0.01,
        )
