"""Unit tests for river-to-groundwater transmission loss and wetted channel area calculation."""

import numpy as np
import pytest

from geb.hydrology.groundwater import exchange_groundwater_with_rivers
from geb.hydrology.routing import (
    calculate_river_seepage_conductance,
    calculate_wetted_channel_area,
)
from geb.hydrology.routing.geometry import (
    NUM_FLOODPLAIN_LEVELS,
)


def calculate_potential_river_transmission_loss(
    wetted_channel_area_m2: np.ndarray,
    riverbed_hydraulic_conductivity_m_s: np.ndarray,
    bed_elevation_m: np.ndarray,
    water_stage_m: np.ndarray,
    groundwater_head_m: np.ndarray,
    aquifer_conductance_m2_per_hour: np.ndarray,
    timestep_s: np.float32,
    potential_transmission_loss_m3: np.ndarray,
    aquifer_storage_coefficient_m2: float = 1e15,
) -> None:
    """Potential transmission loss of one step for a river that only loses water.

    The riverbed and aquifer conductance of the routing, then the exchange with the
    aquifer; with the large default storage coefficient the head does not change
    during the step. The aquifer top lies far above the head and nothing drains.
    """
    n: int = wetted_channel_area_m2.size
    seepage_conductance_m2: np.ndarray = np.zeros(n, dtype=np.float64)
    maximum_seepage_m3: np.ndarray = np.zeros(n, dtype=np.float64)
    calculate_river_seepage_conductance(
        wetted_channel_area_m2=wetted_channel_area_m2,
        riverbed_hydraulic_conductivity_m_s=riverbed_hydraulic_conductivity_m_s,
        bed_elevation_m=bed_elevation_m,
        water_stage_m=water_stage_m,
        aquifer_conductance_m2_per_hour=aquifer_conductance_m2_per_hour,
        timestep_s=timestep_s,
        seepage_conductance_m2=seepage_conductance_m2,
        maximum_seepage_m3=maximum_seepage_m3,
    )
    exchange_groundwater_with_rivers(
        head_m=groundwater_head_m.copy(),
        drain_elevation_m=water_stage_m.astype(np.float64),
        drain_conductance_m2_per_hour=np.zeros(n, dtype=np.float64),
        river_stage_m=water_stage_m,
        seepage_conductance_m2_per_hour=seepage_conductance_m2,
        maximum_seepage_m3_per_hour=maximum_seepage_m3,
        aquifer_top_m=np.full(n, 1e6, dtype=np.float64),
        storage_coefficient_m2=np.full(n, aquifer_storage_coefficient_m2),
        confined_storage_coefficient_m2=np.ones(n, dtype=np.float64),
        drainage_m3=np.zeros(n, dtype=np.float64),
        potential_seepage_m3=potential_transmission_loss_m3,
        remaining_storage_m3=np.full(n, 1e15, dtype=np.float64),
    )


def test_calculate_wetted_channel_area_kinematic() -> None:
    """Verify kinematic reaches use hydraulic geometry power-law w = alpha * |Q|^beta."""
    n: int = 1
    use_kinematic: np.ndarray = np.array([True], dtype=bool)
    water_stage_m: np.ndarray = np.array([0.0], dtype=np.float32)
    bed_elevation_m: np.ndarray = np.array([0.0], dtype=np.float32)
    bankfull_width_m: np.ndarray = np.array([20.0], dtype=np.float32)
    bankfull_depth_m: np.ndarray = np.array([2.0], dtype=np.float32)
    shape_exponent: np.ndarray = np.array([0.5], dtype=np.float32)
    floodplain_widths: np.ndarray = np.full(
        (1, NUM_FLOODPLAIN_LEVELS), 50.0, dtype=np.float32
    )
    floodplain_side_slope: np.ndarray = np.array([2.0], dtype=np.float32)
    alpha: np.ndarray = np.array([3.91], dtype=np.float32)
    beta: np.ndarray = np.array([0.62], dtype=np.float32)
    discharge: np.ndarray = np.array([10.0], dtype=np.float32)
    river_length: np.ndarray = np.array([1000.0], dtype=np.float32)
    cell_area: np.ndarray = np.array([1e6], dtype=np.float32)
    is_wb: np.ndarray = np.array([False], dtype=bool)
    wetted_area: np.ndarray = np.zeros(n, dtype=np.float32)

    calculate_wetted_channel_area(
        use_kinematic=use_kinematic,
        water_stage_m=water_stage_m,
        bed_elevation_m=bed_elevation_m,
        bankfull_width_m=bankfull_width_m,
        bankfull_depth_m=bankfull_depth_m,
        levee_depth_m=bankfull_depth_m,
        shape_exponent=shape_exponent,
        floodplain_profile_widths_m=floodplain_widths,
        floodplain_side_slope_m_per_m=floodplain_side_slope,
        river_width_alpha=alpha,
        river_width_beta=beta,
        discharge_m3_s=discharge,
        river_length_m=river_length,
        cell_area_m2=cell_area,
        is_waterbody=is_wb,
        wetted_channel_area_m2=wetted_area,
    )

    expected_width: float = float(3.91 * (10.0**0.62))
    expected_area: float = min(1e6, expected_width * 1000.0)
    assert np.isclose(wetted_area[0], expected_area, rtol=1e-4)


def test_calculate_wetted_channel_area_local_inertial_inbank() -> None:
    """Verify local inertial reaches use parabolic/power-law geometry for in-bank flow."""
    n: int = 1
    use_kinematic: np.ndarray = np.array([False], dtype=bool)
    bed_elev: np.ndarray = np.array([100.0], dtype=np.float32)
    stage: np.ndarray = np.array([100.5], dtype=np.float32)  # depth = 0.5 m (in-bank)
    bankfull_width: np.ndarray = np.array([20.0], dtype=np.float32)
    bankfull_depth: np.ndarray = np.array([2.0], dtype=np.float32)
    shape_exponent: np.ndarray = np.array([0.5], dtype=np.float32)  # parabolic
    floodplain_widths: np.ndarray = np.full(
        (1, NUM_FLOODPLAIN_LEVELS), 100.0, dtype=np.float32
    )
    floodplain_side_slope: np.ndarray = np.array([2.0], dtype=np.float32)
    alpha: np.ndarray = np.array([0.0], dtype=np.float32)
    beta: np.ndarray = np.array([0.0], dtype=np.float32)
    discharge: np.ndarray = np.array(
        [0.0], dtype=np.float32
    )  # zero flow, standing water
    river_length: np.ndarray = np.array([500.0], dtype=np.float32)
    cell_area: np.ndarray = np.array([1e6], dtype=np.float32)
    is_wb: np.ndarray = np.array([False], dtype=bool)
    wetted_area: np.ndarray = np.zeros(n, dtype=np.float32)

    calculate_wetted_channel_area(
        use_kinematic=use_kinematic,
        water_stage_m=stage,
        bed_elevation_m=bed_elev,
        bankfull_width_m=bankfull_width,
        bankfull_depth_m=bankfull_depth,
        levee_depth_m=bankfull_depth,
        shape_exponent=shape_exponent,
        floodplain_profile_widths_m=floodplain_widths,
        floodplain_side_slope_m_per_m=floodplain_side_slope,
        river_width_alpha=alpha,
        river_width_beta=beta,
        discharge_m3_s=discharge,
        river_length_m=river_length,
        cell_area_m2=cell_area,
        is_waterbody=is_wb,
        wetted_channel_area_m2=wetted_area,
    )

    # depth = 0.5 m, bankfull depth = 2.0 m -> depth ratio = 0.25 -> sqrt(0.25) = 0.5
    # top width = 20.0 * 0.5 = 10.0 m
    expected_width: float = 10.0
    expected_area: float = expected_width * 500.0
    assert np.isclose(wetted_area[0], expected_area, rtol=1e-4)


def test_calculate_wetted_channel_area_local_inertial_overbank() -> None:
    """Verify local inertial reaches use multi-level floodplain profiles during overbank flooding."""
    n: int = 1
    use_kinematic: np.ndarray = np.array([False], dtype=bool)
    bed_elev: np.ndarray = np.array([100.0], dtype=np.float32)
    stage: np.ndarray = np.array(
        [102.5], dtype=np.float32
    )  # depth = 2.5 m (0.5 m overbank)
    bankfull_width: np.ndarray = np.array([20.0], dtype=np.float32)
    bankfull_depth: np.ndarray = np.array([2.0], dtype=np.float32)
    shape_exponent: np.ndarray = np.array([0.5], dtype=np.float32)
    # Profile depths: FLOODPLAIN_PROFILE_DEPTHS (0.1, 0.25, 0.5, 1.0, ... 10.0 m)
    # Overbank depth = 0.5 matches profile level index 2 (FLOODPLAIN_PROFILE_DEPTHS[2] == 0.5)
    floodplain_widths: np.ndarray = np.zeros(
        (1, NUM_FLOODPLAIN_LEVELS), dtype=np.float32
    )
    floodplain_widths[0, 2] = 80.0  # 80 m at 0.5 m overbank
    floodplain_side_slope: np.ndarray = np.array([2.0], dtype=np.float32)
    alpha: np.ndarray = np.array([0.0], dtype=np.float32)
    beta: np.ndarray = np.array([0.0], dtype=np.float32)
    discharge: np.ndarray = np.array([100.0], dtype=np.float32)
    river_length: np.ndarray = np.array([500.0], dtype=np.float32)
    cell_area: np.ndarray = np.array([1e6], dtype=np.float32)
    is_wb: np.ndarray = np.array([False], dtype=bool)
    wetted_area: np.ndarray = np.zeros(n, dtype=np.float32)

    calculate_wetted_channel_area(
        use_kinematic=use_kinematic,
        water_stage_m=stage,
        bed_elevation_m=bed_elev,
        bankfull_width_m=bankfull_width,
        bankfull_depth_m=bankfull_depth,
        levee_depth_m=bankfull_depth,
        shape_exponent=shape_exponent,
        floodplain_profile_widths_m=floodplain_widths,
        floodplain_side_slope_m_per_m=floodplain_side_slope,
        river_width_alpha=alpha,
        river_width_beta=beta,
        discharge_m3_s=discharge,
        river_length_m=river_length,
        cell_area_m2=cell_area,
        is_waterbody=is_wb,
        wetted_channel_area_m2=wetted_area,
    )

    expected_width: float = 80.0
    expected_area: float = expected_width * 500.0
    assert np.isclose(wetted_area[0], expected_area, rtol=1e-4)


def test_potential_transmission_loss_disconnected_unit_gradient() -> None:
    """Verify Darcy bed infiltration when groundwater head is below riverbed (unit gradient)."""
    n: int = 1
    wetted_area: np.ndarray = np.array([10000.0], dtype=np.float32)
    riverbed_k: np.ndarray = np.array([1e-5], dtype=np.float32)
    bed_elev: np.ndarray = np.array([100.0], dtype=np.float32)
    stage: np.ndarray = np.array([101.5], dtype=np.float32)  # depth = 1.5 m
    gw_head: np.ndarray = np.array([95.0], dtype=np.float64)  # deep table
    dt: np.float32 = np.float32(3600.0)
    out: np.ndarray = np.zeros(n, dtype=np.float32)

    calculate_potential_river_transmission_loss(
        wetted_channel_area_m2=wetted_area,
        riverbed_hydraulic_conductivity_m_s=riverbed_k,
        bed_elevation_m=bed_elev,
        water_stage_m=stage,
        groundwater_head_m=gw_head,
        aquifer_conductance_m2_per_hour=np.array([1e12], dtype=np.float64),
        timestep_s=dt,
        potential_transmission_loss_m3=out,
    )

    expected_vol: float = 1e-5 * 1.0 * 10000.0 * 3600.0
    assert np.isclose(out[0], expected_vol, rtol=1e-4)
    assert out[0] > 0.0


def test_potential_transmission_loss_gaining_stream_zero_loss() -> None:
    """Verify transmission loss shuts down when groundwater head exceeds stream stage."""
    n: int = 1
    wetted_area: np.ndarray = np.array([10000.0], dtype=np.float32)
    riverbed_k: np.ndarray = np.array([1e-5], dtype=np.float32)
    bed_elev: np.ndarray = np.array([100.0], dtype=np.float32)
    stage: np.ndarray = np.array([101.5], dtype=np.float32)
    gw_head: np.ndarray = np.array(
        [102.0], dtype=np.float64
    )  # water table above river stage
    dt: np.float32 = np.float32(3600.0)
    out: np.ndarray = np.zeros(n, dtype=np.float32)

    calculate_potential_river_transmission_loss(
        wetted_channel_area_m2=wetted_area,
        riverbed_hydraulic_conductivity_m_s=riverbed_k,
        bed_elevation_m=bed_elev,
        water_stage_m=stage,
        groundwater_head_m=gw_head,
        aquifer_conductance_m2_per_hour=np.array([1e12], dtype=np.float64),
        timestep_s=dt,
        potential_transmission_loss_m3=out,
    )

    assert out[0] == 0.0


def test_potential_transmission_loss_partially_connected_gradient() -> None:
    """Verify reduced gradient when groundwater head is between bed and stage."""
    n: int = 1
    wetted_area: np.ndarray = np.array([10000.0], dtype=np.float32)
    riverbed_k: np.ndarray = np.array([1e-5], dtype=np.float32)
    bed_elev: np.ndarray = np.array([100.0], dtype=np.float32)
    stage: np.ndarray = np.array([102.0], dtype=np.float32)  # depth = 2.0 m
    gw_head: np.ndarray = np.array(
        [101.0], dtype=np.float64
    )  # head is halfway up depth
    dt: np.float32 = np.float32(3600.0)
    out: np.ndarray = np.zeros(n, dtype=np.float32)

    calculate_potential_river_transmission_loss(
        wetted_channel_area_m2=wetted_area,
        riverbed_hydraulic_conductivity_m_s=riverbed_k,
        bed_elevation_m=bed_elev,
        water_stage_m=stage,
        groundwater_head_m=gw_head,
        aquifer_conductance_m2_per_hour=np.array([1e12], dtype=np.float64),
        timestep_s=dt,
        potential_transmission_loss_m3=out,
    )

    # Expected gradient: (stage - gw_head) / depth = (102.0 - 101.0) / 2.0 = 0.5
    expected_vol: float = 1e-5 * 0.5 * 10000.0 * 3600.0
    assert np.isclose(out[0], expected_vol, rtol=1e-4)


@pytest.mark.parametrize(
    ("area", "k_bed"),
    [
        (0.0, 1e-5),  # dry reach (zero wetted area)
        (10000.0, 0.0),  # impermeable bed (k_bed = 0)
    ],
)
def test_potential_transmission_loss_edge_cases(area: float, k_bed: float) -> None:
    """Verify potential loss is zero for boundary edge cases."""
    out: np.ndarray = np.zeros(1, dtype=np.float32)
    calculate_potential_river_transmission_loss(
        wetted_channel_area_m2=np.array([area], dtype=np.float32),
        riverbed_hydraulic_conductivity_m_s=np.array([k_bed], dtype=np.float32),
        bed_elevation_m=np.array([100.0], dtype=np.float32),
        water_stage_m=np.array([101.0], dtype=np.float32),
        groundwater_head_m=np.array([90.0], dtype=np.float64),
        aquifer_conductance_m2_per_hour=np.array([1e12], dtype=np.float64),
        timestep_s=np.float32(3600.0),
        potential_transmission_loss_m3=out,
    )
    assert out[0] == 0.0


def test_potential_transmission_loss_limited_by_aquifer() -> None:
    """Verify that the aquifer conductance in series with the riverbed limits the seepage.

    The riverbed passes 1e-5 m/s over 1e6 m2 (10 m3/s at unit gradient), but the aquifer
    carries only 100 m2/hour per metre head difference away from the river, so a mound forms
    below the river and the aquifer sets the seepage.
    """
    out: np.ndarray = np.zeros(1, dtype=np.float32)
    calculate_potential_river_transmission_loss(
        wetted_channel_area_m2=np.array([1e6], dtype=np.float32),
        riverbed_hydraulic_conductivity_m_s=np.array([1e-5], dtype=np.float32),
        bed_elevation_m=np.array([100.0], dtype=np.float32),
        water_stage_m=np.array([102.0], dtype=np.float32),
        groundwater_head_m=np.array([95.0], dtype=np.float64),
        aquifer_conductance_m2_per_hour=np.array([100.0], dtype=np.float64),
        timestep_s=np.float32(3600.0),
        potential_transmission_loss_m3=out,
    )
    riverbed_conductance: float = 1e-5 * 1e6 * 3600.0 / 2.0
    series: float = riverbed_conductance * 100.0 / (riverbed_conductance + 100.0)
    expected: float = min(series * 7.0, 1e-5 * 1e6 * 3600.0)
    assert np.isclose(out[0], expected, rtol=1e-5)
    # far less than the riverbed alone would pass with the water table below the bed
    assert out[0] < 0.05 * 1e-5 * 1e6 * 3600.0


def test_potential_transmission_loss_no_aquifer_conductance() -> None:
    """Verify that no river water seeps where the aquifer cannot take it."""
    out: np.ndarray = np.zeros(1, dtype=np.float32)
    calculate_potential_river_transmission_loss(
        wetted_channel_area_m2=np.array([10000.0], dtype=np.float32),
        riverbed_hydraulic_conductivity_m_s=np.array([1e-5], dtype=np.float32),
        bed_elevation_m=np.array([100.0], dtype=np.float32),
        water_stage_m=np.array([102.0], dtype=np.float32),
        groundwater_head_m=np.array([95.0], dtype=np.float64),
        aquifer_conductance_m2_per_hour=np.array([0.0], dtype=np.float64),
        timestep_s=np.float32(3600.0),
        potential_transmission_loss_m3=out,
    )
    assert out[0] == 0.0


def test_potential_transmission_loss_stops_at_the_river_level() -> None:
    """Verify that seepage into a small aquifer raises its head to the river level at most.

    The head relaxes to the river level during the step, so the loss is at most the
    water that fits between the head and the river level.
    """
    out: np.ndarray = np.zeros(1, dtype=np.float32)
    calculate_potential_river_transmission_loss(
        wetted_channel_area_m2=np.array([1e6], dtype=np.float32),
        riverbed_hydraulic_conductivity_m_s=np.array([1e-5], dtype=np.float32),
        bed_elevation_m=np.array([100.0], dtype=np.float32),
        water_stage_m=np.array([102.0], dtype=np.float32),
        groundwater_head_m=np.array([101.5], dtype=np.float64),
        aquifer_conductance_m2_per_hour=np.array([1e12], dtype=np.float64),
        timestep_s=np.float32(3600.0),
        potential_transmission_loss_m3=out,
        aquifer_storage_coefficient_m2=1000.0,
    )
    riverbed_conductance: float = 1e-5 * 1e6 * 3600.0 / 2.0
    expected: float = 0.5 * 1000.0 * (1.0 - np.exp(-riverbed_conductance / 1000.0))
    assert np.isclose(out[0], expected, rtol=1e-5)
    assert out[0] <= 0.5 * 1000.0


def test_scatter_outputs_writes_end_of_timestep_discharge_state() -> None:
    """The scatter gives the outputs in grid order and the momentum state of every reach."""
    from geb.hydrology.routing.inertial_kernel import _scatter_outputs

    rng = np.random.default_rng(4)
    n_kinematic, n_inertial, n_waterbody = 700, 200, 50
    n: int = n_kinematic + n_inertial + n_waterbody
    sorted_idxs = rng.permutation(n).astype(np.int32)

    def f32() -> np.ndarray:
        return rng.uniform(0.0, 100.0, n).astype(np.float32)

    discharge, evaporation, loss, over_abstraction = f32(), f32(), f32(), f32()
    discharge[n_kinematic + n_inertial :] = np.nan  # waterbody cells
    storage = rng.uniform(0.0, 1e5, n)
    discharge_end_inertial = rng.uniform(-5.0, 100.0, n_inertial).astype(np.float32)
    kin_to_inertial = np.sort(rng.choice(n_kinematic, 90, replace=False)).astype(
        np.int32
    )
    discharge_end_kin_to_inertial = rng.uniform(0.0, 100.0, 90).astype(np.float32)

    # the array code: the state in the order of the router, then to grid order
    state_perm = discharge.copy()
    state_perm[n_kinematic : n_kinematic + n_inertial] = discharge_end_inertial
    state_perm[kin_to_inertial] = discharge_end_kin_to_inertial
    expected: dict[str, np.ndarray] = {}
    for name, values in (
        ("discharge", discharge),
        ("evaporation", evaporation),
        ("loss", loss),
        ("over_abstraction", over_abstraction),
        ("storage", storage),
        ("state", state_perm),
    ):
        expected[name] = np.empty_like(values)
        expected[name][sorted_idxs] = values

    out = {name: np.full_like(values, -1.0) for name, values in expected.items()}
    _scatter_outputs(
        sorted_idxs,
        discharge,
        evaporation,
        loss,
        over_abstraction,
        storage,
        discharge_end_inertial,
        kin_to_inertial,
        discharge_end_kin_to_inertial,
        n_kinematic,
        n_inertial,
        out["discharge"],
        out["evaporation"],
        out["loss"],
        out["over_abstraction"],
        out["storage"],
        out["state"],
    )
    for name in expected:
        np.testing.assert_array_equal(
            out[name].view(np.uint8), expected[name].view(np.uint8), err_msg=name
        )
