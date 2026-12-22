"""Tests for scalar soil water functions in GEB."""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pytest

from geb.geb_types import ArrayFloat32
from geb.hydrology.landcovers import (
    FOREST,
    GRASSLAND_LIKE,
    NON_PADDY_IRRIGATED,
    OPEN_WATER,
    PADDY_IRRIGATED,
    SEALED,
)
from geb.hydrology.landsurface.energy import (
    get_temperature_and_frozen_fraction_from_enthalpy_scalar,
)
from geb.hydrology.landsurface.water import (
    FORCING_SOURCE_SIGMA_DEFAULTS,
    add_water_to_topwater_and_evaporate_open_water,
    calculate_depression_spillover_runoff,
    calculate_hillslope_saturated_area_fraction,
    generate_rainfall_lookup_table,
    get_bubbling_pressure_m_positive,
    get_bulk_density_with_organic_matter,
    get_field_capacity_saturation,
    get_hillslope_store_filling,
    get_macropore_conductivity_jarvis,
    get_pore_size_index_brakensiek,
    get_soil_cover_fraction,
    get_soil_moisture_at_pressure,
    get_surface_crust_factor,
    infiltration,
    kv_brakensiek,
    set_specific_retention,
    thetar_brakensiek,
    thetas_toth,
)

from ...testconfig import output_folder

output_folder_water: Path = output_folder / "water"
output_folder_water.mkdir(exist_ok=True, parents=True)

DEFAULT_TEST_LUT = generate_rainfall_lookup_table(sigma=0.8)


def field_capacity_m(
    ws: ArrayFloat32,
    wres: ArrayFloat32,
    saturated_hydraulic_conductivity_m_per_s: ArrayFloat32,
    lambda_pore_size_distribution: ArrayFloat32,
) -> ArrayFloat32:
    """Water content at field capacity per layer, from the drainage flux criterion.

    As the land surface model sets it (get_field_capacity_saturation), without the
    wilting-point floor, so the tests see the same field capacity as before
    infiltration took it as an input.

    Args:
        ws: Saturated water content per layer (m).
        wres: Residual water content per layer (m).
        saturated_hydraulic_conductivity_m_per_s: Saturated conductivity per layer
            (m/s).
        lambda_pore_size_distribution: Brooks-Corey pore size index per layer (-).

    Returns:
        Water content at field capacity per layer (m).
    """
    ws = np.asarray(ws, dtype=np.float32)
    wres = np.asarray(wres, dtype=np.float32)
    saturation: ArrayFloat32 = get_field_capacity_saturation(
        saturated_hydraulic_conductivity_m_per_s=np.broadcast_to(
            np.asarray(saturated_hydraulic_conductivity_m_per_s, dtype=np.float32),
            ws.shape,
        ),
        lambda_=np.broadcast_to(
            np.asarray(lambda_pore_size_distribution, dtype=np.float32), ws.shape
        ),
    )
    return (wres + saturation * (ws - wres)).astype(np.float32)


def test_calculate_depression_spillover_runoff() -> None:
    """Test scalar depression spillover runoff partitioning."""
    # Zero topwater
    ret, run = calculate_depression_spillover_runoff(
        np.float32(0.0), np.float32(0.01), np.float32(2.0)
    )
    assert ret == 0.0
    assert run == 0.0

    # Zero depression capacity -> all runs off
    ret, run = calculate_depression_spillover_runoff(
        np.float32(0.02), np.float32(0.0), np.float32(2.0)
    )
    assert ret == 0.0
    assert abs(run - 0.02) < 1e-6

    # Below capacity (e.g. 5mm with 10mm capacity)
    s_cap = np.float32(0.01)
    s_in = np.float32(0.005)
    gamma = np.float32(2.0)
    ret, run = calculate_depression_spillover_runoff(s_in, s_cap, gamma)
    assert abs(ret + run - s_in) < 1e-7
    assert run > 0.0
    assert ret > 0.0

    # Monotonicity test
    s_vals = np.linspace(0.001, 0.03, 30, dtype=np.float32)
    runs = []
    rets = []
    for s in s_vals:
        r_t, r_o = calculate_depression_spillover_runoff(s, s_cap, gamma)
        runs.append(r_o)
        rets.append(r_t)
        assert abs(r_t + r_o - s) < 1e-6

    # Runoff should be monotonically non-decreasing
    assert np.all(np.diff(runs) >= -1e-7)
    # Retained topwater should be monotonically non-decreasing
    assert np.all(np.diff(rets) >= -1e-7)

    # Over capacity (e.g. 20mm with 10mm capacity)
    s_large = np.float32(0.02)
    ret_large, run_large = calculate_depression_spillover_runoff(s_large, s_cap, gamma)
    expected_ret = s_cap * (
        np.float32(1.0) - np.float32(1.0) / (gamma + np.float32(1.0))
    )
    assert abs(ret_large - expected_ret) < 1e-6
    assert abs(ret_large + run_large - s_large) < 1e-6


def test_add_water_to_topwater_and_evaporate_open_water() -> None:
    """Test the scalar version of add_water_to_topwater_and_evaporate_open_water."""
    # Test different land use types
    test_cases = [
        (PADDY_IRRIGATED, 0.01, 0.0, 0.025, 0.025),  # paddy with evaporation
        (NON_PADDY_IRRIGATED, 0.01, 0.0, 0.025, 0.0),  # non-paddy, no evaporation
        (SEALED, 0.01, 0.0, 0.025, 0.0),  # sealed, no evaporation in this function
        (
            OPEN_WATER,
            0.01,
            0.0,
            0.025,
            0.025,
        ),  # open water, evaporation in this function
    ]

    for (
        land_use_type,
        infiltration_val,
        irrigation,
        potential_direct_evaporation_m,
        expected_evap,
    ) in test_cases:
        topwater = np.float32(0.05)
        topwater_pre = topwater

        updated_topwater, open_water_evaporation = (
            add_water_to_topwater_and_evaporate_open_water(
                natural_available_water_infiltration_m=np.float32(infiltration_val),
                actual_irrigation_consumption_m=np.float32(irrigation),
                land_use_type=np.int32(land_use_type),
                potential_direct_evaporation_m=np.float32(
                    potential_direct_evaporation_m
                ),
                topwater_m=topwater,
            )
        )

        # Check water balance
        expected_topwater = (
            topwater_pre + infiltration_val + irrigation - open_water_evaporation
        )
        assert abs(updated_topwater - expected_topwater) < 1e-6, (
            f"Water balance failed for land_use_type {land_use_type}"
        )

        # Check evaporation
        assert open_water_evaporation >= 0.0, (
            f"Negative evaporation for land_use_type {land_use_type}"
        )
        assert updated_topwater >= 0.0, (
            f"Negative topwater for land_use_type {land_use_type}"
        )

    # Test boundary conditions
    # Zero inputs
    topwater = np.float32(0.0)
    updated_topwater, open_water_evaporation = (
        add_water_to_topwater_and_evaporate_open_water(
            natural_available_water_infiltration_m=np.float32(0.0),
            actual_irrigation_consumption_m=np.float32(0.0),
            land_use_type=np.int32(PADDY_IRRIGATED),
            potential_direct_evaporation_m=np.float32(0.0),
            topwater_m=topwater,
        )
    )
    assert updated_topwater == 0.0
    assert open_water_evaporation == 0.0

    # Large ET exceeding topwater
    topwater = np.float32(0.01)
    updated_topwater, open_water_evaporation = (
        add_water_to_topwater_and_evaporate_open_water(
            natural_available_water_infiltration_m=np.float32(0.0),
            actual_irrigation_consumption_m=np.float32(0.0),
            land_use_type=np.int32(PADDY_IRRIGATED),
            potential_direct_evaporation_m=np.float32(1.0),  # Much larger than topwater
            topwater_m=topwater,
        )
    )
    assert abs(updated_topwater - 0.0) < 1e-6  # All water evaporated
    assert abs(open_water_evaporation - 0.01) < 1e-6


def test_infiltration() -> None:
    """Test the scalar infiltration function."""
    # Test case 1: Normal infiltration
    ws = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3], dtype=np.float32)
    # Define arrays for new signature
    bub_arr = np.full_like(ws, 100.0)
    h_arr = np.full_like(ws, 0.1)
    lam_arr = np.full_like(ws, 0.5)

    w = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    saturated_hydraulic_conductivity_m_per_s = np.full_like(
        w, np.float32(0.01 / 3600.0)
    )
    land_use_type = np.int32(NON_PADDY_IRRIGATED)
    frozen_fraction_top_layer = np.float32(0.0)
    topwater = np.float32(0.005)
    initial_enthalpy = np.float32(100000.0)
    rain_temp = np.float32(10.0)

    w_pre = w.copy()
    topwater_pre = topwater

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        updated_enthalpy,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.full(len(w), initial_enthalpy, dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=rain_temp,
        new_surface_water_input_m=topwater,
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # Check that some water was infiltrated
    assert infiltration_amount > 0.0
    # Check enthalpy (rain advection)
    # Heat capacity of water ~ 4186000 J/m3/K
    # Added heat = topwater (m) * heat_cap * rain_temp
    # Note: direct_runoff carries some heat away, so updated_enthalpy will be
    # slightly less than expected_enthalpy if runoff occurs.
    expected_enthalpy = initial_enthalpy + topwater * 4186000.0 * rain_temp
    assert updated_enthalpy <= expected_enthalpy + 1.0
    assert updated_enthalpy > initial_enthalpy
    # Check groundwater recharge is 0
    assert groundwater_recharge == 0.0
    # Check water balance
    total_water_added = (
        infiltration_amount + direct_runoff + updated_topwater + groundwater_recharge
    )
    assert abs(total_water_added - topwater_pre) < 1e-6
    # Check that soil water increased
    assert np.sum(w) > np.sum(w_pre)
    # Check water content bounds (infiltration case 1)
    assert np.all(w >= 0.0)
    assert np.all(w <= ws)

    # Test case 2: Top layer frozen when (nearly) saturated, with no new liquid heat input:
    # ice fills its pores (frost table). Use an enthalpy state that freezes all water in
    # every layer, otherwise the default zero-enthalpy fallback represents unfrozen conditions.
    w = np.array([0.297, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.005)
    frozen_fraction_top_layer = np.float32(1.0)
    topwater_pre = topwater
    soil_enthalpy_top_layer_J_per_m2 = np.float32(-0.297 * 1000.0 * 334000.0 - 500000.0)
    solid_heat_capacity_top_layer_J_per_m2_K = np.float32(100000.0)

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.full(
            len(w), soil_enthalpy_top_layer_J_per_m2, dtype=np.float32
        ),
        solid_heat_capacity_J_per_m2_K=np.full(
            len(w), solid_heat_capacity_top_layer_J_per_m2_K, dtype=np.float32
        ),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # No infiltration into an ice-filled top layer without advected heat input.
    assert infiltration_amount < np.float32(1e-8)
    assert groundwater_recharge == 0.0
    # All water should go to direct runoff
    assert abs(direct_runoff + updated_topwater - topwater_pre) < 1e-6

    # Test case 3: Partially frozen soil - reduced but nonzero infiltration
    w = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.005)
    land_use_type = np.int32(NON_PADDY_IRRIGATED)
    topwater_pre = topwater
    soil_enthalpy_top_layer_J_per_m2 = np.float32(-0.5 * 0.1 * 1000.0 * 334000.0)
    solid_heat_capacity_top_layer_J_per_m2_K = np.float32(100000.0)

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.full(
            len(w), soil_enthalpy_top_layer_J_per_m2, dtype=np.float32
        ),
        solid_heat_capacity_J_per_m2_K=np.full(
            len(w), solid_heat_capacity_top_layer_J_per_m2_K, dtype=np.float32
        ),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    assert infiltration_amount > 0.0
    assert groundwater_recharge == 0.0
    assert (
        abs(infiltration_amount + direct_runoff + updated_topwater - topwater_pre)
        < 1e-6
    )
    # Check water content bounds (infiltration case 3)
    assert np.all(w >= 0.0)
    assert np.all(w <= ws)

    # Test case 4: Warm liquid input can thaw a fully frozen top layer across substeps.
    w = np.array([0.002, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.005)
    frozen_fraction_top_layer = np.float32(1.0)
    soil_enthalpy_top_layer_J_per_m2 = np.float32(-700000.0)
    solid_heat_capacity_top_layer_J_per_m2_K = np.float32(100000.0)

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        updated_soil_enthalpy_top_layer_J_per_m2,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),
        np.int32(NON_PADDY_IRRIGATED),
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.full(
            len(w), soil_enthalpy_top_layer_J_per_m2, dtype=np.float32
        ),
        solid_heat_capacity_J_per_m2_K=np.full(
            len(w), solid_heat_capacity_top_layer_J_per_m2_K, dtype=np.float32
        ),
        rain_temperature_C=np.float32(20.0),
        new_surface_water_input_m=topwater,
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    assert infiltration_amount > 0.0
    assert groundwater_recharge == 0.0
    assert updated_soil_enthalpy_top_layer_J_per_m2 > soil_enthalpy_top_layer_J_per_m2
    assert abs(infiltration_amount + direct_runoff + updated_topwater - topwater) < 1e-6

    # Test case 5: Existing ponded water should not be reheated when there is no new liquid input.
    w = np.array([0.002, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.005)
    initial_enthalpy_J_per_m2 = np.float32(-100000.0)

    (
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        _,
        updated_enthalpy_without_new_input_J_per_m2,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),
        np.int32(NON_PADDY_IRRIGATED),
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.full(
            len(w), initial_enthalpy_J_per_m2, dtype=np.float32
        ),
        solid_heat_capacity_J_per_m2_K=np.full(
            len(w), solid_heat_capacity_top_layer_J_per_m2_K, dtype=np.float32
        ),
        rain_temperature_C=np.float32(20.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    assert updated_enthalpy_without_new_input_J_per_m2 == initial_enthalpy_J_per_m2

    # Test case 6a: Open water - no infiltration
    w = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.005)
    frozen_fraction_top_layer = np.float32(0.0)
    land_use_type = np.int32(OPEN_WATER)
    topwater_pre = topwater

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.zeros(len(w), dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # No infiltration on open water; topwater becomes direct runoff.
    assert infiltration_amount == 0.0
    assert groundwater_recharge == 0.0
    assert abs(direct_runoff - topwater_pre) < 1e-6
    assert updated_topwater == 0.0

    # Test case 6b: Sealed area with compacted soil allows infiltration
    land_use_type = np.int32(SEALED)
    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.zeros(len(w), dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )
    assert infiltration_amount > 0.0

    # Test case 7: Zero topwater
    w = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.0)
    frozen_fraction_top_layer = np.float32(0.0)
    land_use_type = np.int32(NON_PADDY_IRRIGATED)

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.zeros(len(w), dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # No infiltration possible
    assert infiltration_amount == 0.0
    assert groundwater_recharge == 0.0
    assert direct_runoff == 0.0
    # Soil water unchanged
    assert np.allclose(w, np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32))

    # Test case 8: Open water - no infiltration
    w = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.005)
    frozen_fraction_top_layer = np.float32(0.0)
    land_use_type = np.int32(OPEN_WATER)
    topwater_pre = topwater

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.zeros(len(w), dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # No infiltration on open water; remaining topwater becomes direct runoff.
    assert infiltration_amount == 0.0
    assert groundwater_recharge == 0.0
    assert abs(direct_runoff - topwater_pre) < 1e-6
    assert updated_topwater == 0.0

    # Test case 9: Paddy irrigated with ponding allowance
    w = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    topwater = np.float32(0.1)  # More than ponding allowance
    frozen_fraction_top_layer = np.float32(0.0)
    land_use_type = np.int32(PADDY_IRRIGATED)

    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.zeros(len(w), dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # Should infiltrate up to capacity, then pond up to 0.05m before runoff
    assert infiltration_amount > 0.0
    assert groundwater_recharge == 0.0
    # Direct runoff should be topwater - 0.05 (ponding allowance)
    remaining_after_infil = topwater - infiltration_amount
    expected_runoff = max(0.0, remaining_after_infil - 0.05)
    assert abs(direct_runoff - expected_runoff) < 1e-6

    # Test case 10: Soil layers at different saturation levels
    ws = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3], dtype=np.float32)
    w = np.array(
        [0.3, 0.3, 0.1, 0.1, 0.1, 0.1], dtype=np.float32
    )  # Top layers saturated
    topwater = np.float32(0.005)
    frozen_fraction_top_layer = np.float32(0.0)
    land_use_type = np.int32(NON_PADDY_IRRIGATED)

    w_pre = w.copy()
    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),  # substrate_conductivity_m_per_s
        land_use_type,
        w,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.zeros(len(w), dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(0.0),
        new_surface_water_input_m=np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # Infiltration should happen into lower unsaturated layers
    assert infiltration_amount > 0.0
    assert groundwater_recharge == 0.0


def test_infiltration_groundwater_recharge_is_capped_by_groundwater_conductivity() -> (
    None
):
    """Test that infiltration( karst_bypass_fraction=np.float32(0.0)) computes groundwater recharge with a conductivity cap.

    Notes:
        This checks only the bottom-layer drainage component implemented in
        `geb.hydrology.soil_water.infiltration`.
    """
    ws = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3], dtype=np.float32)
    wres = np.zeros_like(ws)
    soil_layer_height_m = np.full_like(ws, 0.1)
    bubbling_pressure_m_positive = np.full_like(ws, 1.0)
    lambda_param = np.full_like(ws, 0.5)
    # Use very high soil conductivity so the Green-Ampt rate limit does not bind;
    # the groundwater conductivity cap should be the limiting factor.
    saturated_hydraulic_conductivity_m_per_s = np.full_like(
        ws, np.float32(10.0 / 3600.0)
    )

    # Fully saturated profile with wetting front at the bottom: no storage available,
    # so incoming topwater can only pass to groundwater (capped) or become runoff.
    w = ws.copy()
    topwater_m = np.float32(0.06)
    substrate_conductivity_m_per_s = np.float32(0.02 / 3600.0)
    total_soil_depth_m = np.float32(np.sum(soil_layer_height_m))

    very_high_topwater = topwater_m * 10
    (
        updated_topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        _,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        wres,
        field_capacity_m(
            ws, wres, saturated_hydraulic_conductivity_m_per_s * 1000, lambda_param
        ),
        saturated_hydraulic_conductivity_m_per_s * 1000,  # very high soil conductivity
        substrate_conductivity_m_per_s,
        np.int32(NON_PADDY_IRRIGATED),
        w,
        very_high_topwater,  # very high topwater
        total_soil_depth_m,
        np.float32(10.0 / 3600.0),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        bubbling_pressure_m_positive,
        soil_layer_height_m,
        lambda_param,
        np.zeros(len(ws), dtype=np.float32),
        np.full(len(ws), 100000.0, dtype=np.float32),
        np.float32(0.0),
        very_high_topwater,  # new_surface_water_input_m
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        distribute_rainfall_lognormally=False,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    assert infiltration_amount == 0.0
    assert abs(groundwater_recharge - substrate_conductivity_m_per_s * 3600) < 1e-6
    assert (
        abs(
            direct_runoff
            + updated_topwater
            - (very_high_topwater - groundwater_recharge)
        )
        < 1e-6
    )

    # Test case: Compare two different groundwater conductivities.
    # Lower groundwater conductivity should lead to lower recharge and MORE runoff.
    w_baseline = ws.copy()
    topwater_test = np.float32(0.05)

    # 1. Higher conductivity
    gw_ksat_high = np.float32(0.02 / 3600.0)
    res_high = infiltration(
        np.int64(42),
        ws,
        wres,
        field_capacity_m(
            ws, wres, saturated_hydraulic_conductivity_m_per_s, lambda_param
        ),
        saturated_hydraulic_conductivity_m_per_s,
        gw_ksat_high,
        np.int32(NON_PADDY_IRRIGATED),
        w_baseline.copy(),
        topwater_test,
        total_soil_depth_m,
        np.float32(10.0 / 3600.0),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        bubbling_pressure_m_positive,
        soil_layer_height_m,
        lambda_param,
        np.zeros(len(ws), dtype=np.float32),
        np.full(len(ws), 100000.0, dtype=np.float32),
        np.float32(0.0),
        np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        distribute_rainfall_lognormally=False,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )
    runoff_high = res_high[1]
    recharge_high = res_high[2]

    # 2. Lower conductivity
    gw_ksat_low = np.float32(0.005 / 3600.0)
    res_low = infiltration(
        np.int64(42),
        ws,
        wres,
        field_capacity_m(
            ws, wres, saturated_hydraulic_conductivity_m_per_s, lambda_param
        ),
        saturated_hydraulic_conductivity_m_per_s,
        gw_ksat_low,
        np.int32(NON_PADDY_IRRIGATED),
        w_baseline.copy(),
        topwater_test,
        total_soil_depth_m,
        np.float32(10.0 / 3600.0),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        bubbling_pressure_m_positive,
        soil_layer_height_m,
        lambda_param,
        np.zeros(len(ws), dtype=np.float32),
        np.full(len(ws), 100000.0, dtype=np.float32),
        np.float32(0.0),
        np.float32(0.0),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )
    runoff_low = res_low[1]
    recharge_low = res_low[2]

    assert recharge_low < recharge_high
    assert runoff_low > runoff_high
    # Total mass balance check for both cases
    assert abs(res_high[0] + recharge_high + runoff_high - topwater_test) < 1e-6
    assert abs(res_low[0] + recharge_low + runoff_low - topwater_test) < 1e-6


def test_get_soil_moisture_at_pressure() -> None:
    """Test get_soil_moisture_at_pressure function."""
    # Test with different soil types
    soils_data = [
        ("sand", 0.20, 0.4, 0.075, 2.5),
        ("silt", 0.40, 0.45, 0.15, 1.45),
        ("clay", 1.50, 0.50, 0.25, 1.2),
    ]

    for soil_name, bp, thetas, thetar, lambda_val in soils_data:
        # Test at a few capillary suction values
        pressure_heads_m = np.array([-0.01, -0.1, -1.0, -10.0], dtype=np.float32)
        bubbling_pressure_m_positive = np.full_like(pressure_heads_m, bp)
        thetas_arr = np.full_like(pressure_heads_m, thetas)
        thetar_arr = np.full_like(pressure_heads_m, thetar)
        lambda_arr = np.full_like(pressure_heads_m, lambda_val)

        soil_moisture = get_soil_moisture_at_pressure(
            pressure_heads_m,
            bubbling_pressure_m_positive,
            thetas_arr,
            thetar_arr,
            lambda_arr,
        )

        # Check that moisture is between residual and saturated
        assert np.all(soil_moisture >= thetar_arr), (
            f"{soil_name}: moisture should be >= residual"
        )
        assert np.all(soil_moisture <= thetas_arr), (
            f"{soil_name}: moisture should be <= saturated"
        )

        # Check that moisture decreases with increasing suction (more negative)
        for i in range(len(soil_moisture) - 1):
            assert soil_moisture[i] >= soil_moisture[i + 1], (
                f"{soil_name}: moisture should decrease with increasing suction"
            )

    # Test edge cases
    # Very low suction (close to saturation)
    pressure_head_m = np.array([-0.1], dtype=np.float32)
    bubbling_pressure_m_positive = np.array([0.20], dtype=np.float32)
    thetas_arr = np.array([0.4], dtype=np.float32)
    thetar_arr = np.array([0.075], dtype=np.float32)
    lambda_arr = np.array([2.5], dtype=np.float32)

    soil_moisture = get_soil_moisture_at_pressure(
        pressure_head_m,
        bubbling_pressure_m_positive,
        thetas_arr,
        thetar_arr,
        lambda_arr,
    )
    assert soil_moisture[0] > 0.35, "Should be close to saturated at low suction"

    # Very high suction (close to residual)
    pressure_head_m = np.array([-20.0], dtype=np.float32)
    soil_moisture = get_soil_moisture_at_pressure(
        pressure_head_m,
        bubbling_pressure_m_positive,
        thetas_arr,
        thetar_arr,
        lambda_arr,
    )
    assert soil_moisture[0] < 0.1, "Should be close to residual at high suction"


def test_infiltration_variable_runoff_integration() -> None:
    """Test infiltration with Variable Infiltration (PDM) runoff enabled."""
    # Setup inputs
    ws = np.array([100.0, 100.0, 100.0, 100.0, 100.0, 100.0], dtype=np.float32)
    w = np.array(
        [50.0, 50.0, 50.0, 50.0, 50.0, 50.0], dtype=np.float32
    )  # 50% saturation
    saturated_hydraulic_conductivity_m_per_s = np.full_like(
        w, np.float32(0.001 / 3600.0)
    )  # Low Ksat to test runoff generation
    land_use_type = np.int32(NON_PADDY_IRRIGATED)
    topwater = np.float32(0.05)  # 50mm surface water

    # Run infiltration using .py_func to use the python implementation with the updated global
    # With variable runoff (b=0.4), even if not saturated, there should be some runoff.
    # In the standard model, with Ksat=10 and topwater=10, and capacity=50,
    # potential_infiltration = min(10, 50) = 10.
    # infiltration = min(10, 10) = 10.
    # So standard model would have 0 runoff.

    w_variable = w.copy()

    # Define arrays for new signature
    bub_arr = np.full_like(ws, 100.0)
    h_arr = np.full_like(ws, 0.1)  # Assume layer height
    lam_arr = np.full_like(ws, 0.5)

    topwater_rem, runoff_variable, _, infil_variable, _, _, _, _, _, _ = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws, np.zeros_like(ws), saturated_hydraulic_conductivity_m_per_s, lam_arr
        ),
        saturated_hydraulic_conductivity_m_per_s,
        np.float32(0.0),
        land_use_type,
        w_variable,
        topwater,
        np.float32(0.0),
        np.float32(0.1),  # wetting_front_suction_head_m
        np.float32(0.1),  # wetting_front_moisture_deficit
        np.int32(0),
        np.float32(0.4),
        bub_arr,
        h_arr,
        lam_arr,
        np.zeros(len(ws), dtype=np.float32),
        np.full(len(ws), 100000.0, dtype=np.float32),
        np.float32(0.0),
        topwater,
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # Variable runoff is enabled, so runoff expected given spatial variability
    assert runoff_variable > 0.0
    assert abs(topwater_rem + runoff_variable + infil_variable - topwater) < 1e-5


def test_infiltration_variable_runoff_plot() -> None:
    """Test infiltration with Variable Infiltration (PDM) runoff for various levels."""
    # Setup inputs
    soil_layer_height = np.array([0.05, 0.1, 0.2, 0.3, 0.5, 1.0], dtype=np.float32)
    ws = np.array([0.03, 0.06, 0.10, 0.20, 0.30, 0.40], dtype=np.float32)
    w = ws * 0.5  # 50% saturation
    saturated_hydraulic_conductivity_m_per_s = np.full_like(
        w, np.float32(0.01 / 3600.0)
    )
    land_use_type = np.int32(NON_PADDY_IRRIGATED)

    # Define arrays for new signature
    bub_arr = np.full_like(ws, 0.2)
    lam_arr = np.full_like(ws, 0.5)

    fig, ax = plt.subplots()

    rainfall_amounts_m = np.linspace(0, 5.0, 20) / 1000.0
    variable_runoff_shape_beta_values = np.array([0.0, 0.5, 1.0, 2.5, 5.0])

    colors = plt.cm.viridis(np.linspace(0, 1, len(variable_runoff_shape_beta_values)))
    for idx, variable_runoff_shape_beta in enumerate(variable_runoff_shape_beta_values):
        runoff_results = []
        infiltration_results = []
        for rainfall_amount in rainfall_amounts_m:
            _, direct_runoff, _, infiltration_amount, _, _, _, _, _, _ = infiltration(
                np.int64(42),
                ws,
                np.zeros_like(ws),
                field_capacity_m(
                    ws,
                    np.zeros_like(ws),
                    saturated_hydraulic_conductivity_m_per_s,
                    lam_arr,
                ),
                saturated_hydraulic_conductivity_m_per_s,
                np.float32(0.0),
                land_use_type,
                w.copy(),
                rainfall_amount,
                np.float32(0.0),
                np.float32(0.1),  # wetting_front_suction_head_m
                np.float32(0.1),  # wetting_front_moisture_deficit
                np.int32(0),
                variable_runoff_shape_beta,
                bub_arr,
                soil_layer_height,
                lam_arr,
                np.zeros(len(ws), dtype=np.float32),
                np.full(len(ws), 100000.0, dtype=np.float32),
                np.float32(0.0),
                np.float32(rainfall_amount),
                rainfall_lookup_table=DEFAULT_TEST_LUT,
                dunne_effective_saturation=np.float32(0.0),
                surface_crust_factor=np.float32(0.2),
                macropore_infiltration_capacity_m_per_s=np.float32(0.0),
                karst_bypass_fraction=np.float32(0.0),
                macropore_contact_time_s=np.zeros(1, dtype=np.float32),
                macropore_storage_m=np.zeros(1, dtype=np.float32),
                macropore_capacity_m=np.float32(1.0),
                structural_depth_m=np.float32(2.0),
                structure_reaches_regolith=True,
            )
            runoff_results.append(direct_runoff * 1000)  # Convert to mm for plotting
            infiltration_results.append(
                infiltration_amount * 1000
            )  # Convert to mm for plotting

        ax.plot(
            rainfall_amounts_m * 1000,  # Convert back to mm for plotting
            runoff_results,
            marker="o",
            label=f"Runoff beta={variable_runoff_shape_beta:.1f}",
            linestyle="--",
            color=colors[idx],
        )
        ax.plot(
            rainfall_amounts_m * 1000,  # Convert back to mm for plotting
            infiltration_results,
            marker="s",
            label=f"Infiltration beta={variable_runoff_shape_beta:.1f}",
            color=colors[idx],
        )

    ax.set_xlabel("Rainfall Amount (mm)")
    ax.set_ylabel("Infiltration / Runoff (mm)")

    ax.legend()
    ax.set_title("Infiltration with Variable Runoff")
    fig.savefig(output_folder_water / "test_infiltration_variable_runoff_plot.png")


def test_pedotransfer_functions_consistency() -> None:
    """Test the pedotransfer functions for typical soils."""
    # Define typical soil types with their properties
    # Composition: sand, clay, silt (must sum to 100)
    # Other props: bulk_density (g/cm3), organic_carbon (%)
    soils = {
        "Sand": {
            "sand": 92.0,
            "clay": 3.0,
            "silt": 5.0,
            "bulk_density": 1.6,
            "organic_carbon": 0.5,
        },
        "Loamy Sand": {
            "sand": 82.0,
            "clay": 6.0,
            "silt": 12.0,
            "bulk_density": 1.55,
            "organic_carbon": 0.8,
        },
        "Sandy Loam": {
            "sand": 65.0,
            "clay": 10.0,
            "silt": 25.0,
            "bulk_density": 1.5,
            "organic_carbon": 1.2,
        },
        "Loam": {
            "sand": 40.0,
            "clay": 20.0,
            "silt": 40.0,
            "bulk_density": 1.4,
            "organic_carbon": 2.0,
        },
        "Silt Loam": {
            "sand": 20.0,
            "clay": 15.0,
            "silt": 65.0,
            "bulk_density": 1.35,
            "organic_carbon": 2.5,
        },
        "Silt": {
            "sand": 5.0,
            "clay": 5.0,
            "silt": 90.0,
            "bulk_density": 1.3,
            "organic_carbon": 3.0,
        },
        "Clay Loam": {
            "sand": 30.0,
            "clay": 35.0,
            "silt": 35.0,
            "bulk_density": 1.35,
            "organic_carbon": 2.0,
        },
        "Clay": {
            "sand": 20.0,
            "clay": 60.0,
            "silt": 20.0,
            "bulk_density": 1.25,
            "organic_carbon": 3.5,
        },
    }

    print()
    print(
        f"{'Soil Type':<15} | {'Kv Brakensiek':<15} | {'Thetas Toth':<15} | {'Thetar':<15} | {'Bubbling P':<15} | {'Psi Index B':<15}"
    )
    print("-" * 160)

    results = {}

    for name, props in soils.items():
        # Prepare inputs as numpy arrays (scalar-like)
        sand = np.array([props["sand"]], dtype=np.float32)
        clay = np.array([props["clay"]], dtype=np.float32)
        silt = np.array([props["silt"]], dtype=np.float32)
        bulk_density_kg_per_dm3 = np.array([props["bulk_density"]], dtype=np.float32)
        organic_carbon_percentage = np.array(
            [props["organic_carbon"]], dtype=np.float32
        )
        is_top_soil = np.array([True], dtype=bool)

        # Calculate Thetas (Saturated Water Content)
        # Using Toth as a baseline for Brakensiek input
        thetas_val_toth = thetas_toth(
            organic_carbon_percentage=organic_carbon_percentage,
            bulk_density_kg_per_dm3=bulk_density_kg_per_dm3,
            is_top_soil=is_top_soil,
            clay=clay,
            silt=silt,
        )

        # Check if Thetas values are reasonable (0 to 1)
        assert 0.3 < thetas_val_toth[0] < 0.8, (
            f"Thetas Toth out of range for {name}: {thetas_val_toth[0]}"
        )

        # Calculate Hydraulic Conductivity (Kv)
        kv_b = kv_brakensiek(thetas=thetas_val_toth, clay=clay, sand=sand)

        val_b = kv_b[0]

        # Additional parameters
        thetar = thetar_brakensiek(sand=sand, clay=clay, thetas=thetas_val_toth)
        bubbling_pressure_m_positive = get_bubbling_pressure_m_positive(
            clay=clay, sand=sand, thetas=thetas_val_toth
        )
        psi_index_b = get_pore_size_index_brakensiek(
            sand=sand, thetas=thetas_val_toth, clay=clay
        )

        print(
            f"{name:<15} | {val_b:.2e}        | {thetas_val_toth[0]:.4f}          | {thetar[0]:.4f}          | {bubbling_pressure_m_positive[0]:.2f}           | {psi_index_b[0]:.4f}"
        )

        # Store results for cross-soil comparison
        results[name] = {
            "kv_b": val_b,
            "thetar": thetar[0],
            "thetas_toth": thetas_val_toth[0],
            "bubbling_pressure": bubbling_pressure_m_positive[0],
            "psi_index_b": psi_index_b[0],
        }

        # Check if Kv values are positive
        assert val_b > 0

        # Additional checks for other parameters
        assert 0 < thetar[0] < thetas_val_toth[0], f"Thetar invalid for {name}"
        assert bubbling_pressure_m_positive[0] > 0, (
            f"Bubbling pressure invalid for {name}"
        )
        assert psi_index_b[0] > 0, f"Pore size index Brakensiek invalid for {name}"

    # Cross-soil consistency checks
    # Sand should have higher conductivity than Clay
    assert results["Sand"]["kv_b"] > results["Clay"]["kv_b"], (
        "Sand should be more conductive than Clay (Brakensiek)"
    )

    # Clay should have higher bubbling pressure (suction) than Sand
    assert (
        results["Clay"]["bubbling_pressure"] > results["Sand"]["bubbling_pressure"]
    ), "Clay should have higher bubbling pressure than Sand"

    # Sand should have higher pore size index (lambda) than Clay
    assert results["Sand"]["psi_index_b"] > results["Clay"]["psi_index_b"], (
        "Sand should have higher lambda than Clay (Brakensiek)"
    )

    # Clay should have higher residual water content than Sand
    assert results["Clay"]["thetar"] > results["Sand"]["thetar"], (
        "Clay should have higher residual water content than Sand"
    )

    # Clay should have higher saturated water content (porosity) than Sand
    # (Due to lower bulk density and structure)
    assert results["Clay"]["thetas_toth"] > results["Sand"]["thetas_toth"], (
        "Clay should have higher Thetas than Sand (Toth)"
    )


def test_generate_rainfall_lookup_table() -> None:
    """Test generating precomputed rainfall lookup table for different sigma values."""
    # Test shape and normalization
    table_mswep = generate_rainfall_lookup_table(sigma=0.8, table_size=1024, seed=42)
    assert table_mswep.shape == (1024, 6)
    assert table_mswep.dtype == np.float32
    np.testing.assert_allclose(table_mswep.sum(axis=1), 1.0, rtol=1e-5)

    table_era5 = generate_rainfall_lookup_table(sigma=1.2, table_size=1024, seed=42)
    assert table_era5.shape == (1024, 6)
    np.testing.assert_allclose(table_era5.sum(axis=1), 1.0, rtol=1e-5)

    # Test presets
    assert FORCING_SOURCE_SIGMA_DEFAULTS["MSWEP"] == 0.8
    assert FORCING_SOURCE_SIGMA_DEFAULTS["ERA5-Land"] == 1.2
    assert FORCING_SOURCE_SIGMA_DEFAULTS["ECMWF"] == 1.2

    # Higher sigma should produce higher variance across substeps
    var_mswep = np.var(table_mswep, axis=1).mean()
    var_era5 = np.var(table_era5, axis=1).mean()
    assert var_era5 > var_mswep


def test_infiltration_with_custom_lookup_table() -> None:
    """Test that infiltration runs properly with an explicitly supplied lookup table."""
    ws = np.array([0.45, 0.45, 0.45], dtype=np.float32)
    wres = np.zeros_like(ws)
    ksat = np.array([1e-5, 1e-5, 1e-5], dtype=np.float32)
    w = np.array([0.2, 0.2, 0.2], dtype=np.float32)
    bub_arr = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    h_arr = np.array([0.1, 0.1, 0.1], dtype=np.float32)
    lam_arr = np.array([0.5, 0.5, 0.5], dtype=np.float32)

    table_custom = generate_rainfall_lookup_table(sigma=0.8)

    (
        topwater,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front,
        _,
        _,
        _,
        updated_enthalpy,
        _karst_bypass_recharge_m,
    ) = infiltration(
        np.int64(42),
        ws,
        wres,
        field_capacity_m(ws, wres, ksat, lam_arr),
        ksat,
        np.float32(0.0),
        np.int32(1),
        w,
        np.float32(0.01),
        np.float32(0.0),
        np.float32(0.1),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        bub_arr,
        h_arr,
        lam_arr,
        soil_enthalpy_J_per_m2=np.full(len(w), 50000.0, dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(15.0),
        new_surface_water_input_m=np.float32(0.01),
        rainfall_lookup_table=table_custom,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    assert infiltration_amount > 0.0
    assert abs(infiltration_amount + direct_runoff + topwater - 0.01) < 1e-6


def test_infiltration_burst_storm_runoff_and_depression_storage() -> None:
    """Test that a high-intensity burst generates substep runoff and caps topwater to depression storage.

    During a heavy rainfall burst, infiltration capacity is exceeded in peak substeps.
    Water exceeding depression storage must spill over as direct runoff rather than
    remaining artificially ponded on the surface for subsequent substeps.
    """
    ws: ArrayFloat32 = np.array([0.35, 0.35, 0.35, 0.35], dtype=np.float32)
    wres: ArrayFloat32 = np.zeros_like(ws)
    layer_heights_m: ArrayFloat32 = np.array([0.05, 0.10, 0.15, 0.30], dtype=np.float32)
    bubbling_m: ArrayFloat32 = np.full_like(ws, 0.2)
    lambda_pore: ArrayFloat32 = np.full_like(ws, 0.3)
    # Low-moderate soil conductivity: 4 mm/hr
    ksat_m_per_s: ArrayFloat32 = np.full_like(ws, np.float32(0.004 / 3600.0))
    w: ArrayFloat32 = ws * np.float32(0.7)  # 70% saturated

    # 30 mm burst rain in 1 hour
    storm_rain_m: np.float32 = np.float32(0.030)
    topwater_initial_m: np.float32 = np.float32(0.0)
    total_water_input_m: np.float32 = topwater_initial_m + storm_rain_m

    table_custom = generate_rainfall_lookup_table(sigma=0.8)

    (
        topwater_rem_m,
        direct_runoff_m,
        groundwater_recharge_m,
        infiltration_m,
        wetting_front_depth_m,
        _,
        _,
        _,
        updated_enthalpy,
        _karst_bypass_recharge_m,
    ) = infiltration(
        seed=np.int64(123),
        ws=ws,
        wres=wres,
        wfc=field_capacity_m(ws, wres, ksat_m_per_s, lambda_pore),
        saturated_hydraulic_conductivity_m_per_s=ksat_m_per_s,
        substrate_conductivity_m_per_s=np.float32(0.0),
        land_use_type=np.int32(NON_PADDY_IRRIGATED),
        w=w,
        topwater_m=total_water_input_m,
        wetting_front_depth_m=np.float32(0.0),
        wetting_front_suction_head_m=np.float32(0.1),
        wetting_front_moisture_deficit=np.float32(0.1),
        green_ampt_active_layer_idx=0,
        variable_runoff_shape_beta=np.float32(0.5),
        bubbling_pressure_m_positive=bubbling_m,
        soil_layer_height_m=layer_heights_m,
        lambda_pore_size_distribution=lambda_pore,
        soil_enthalpy_J_per_m2=np.full(len(w), 100000.0, dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(18.0),
        new_surface_water_input_m=storm_rain_m,
        rainfall_lookup_table=table_custom,
        distribute_rainfall_lognormally=True,
        slope_m_per_m=np.float32(0.02),
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )

    # 1. Infiltration excess from the burst storm must generate direct runoff
    assert direct_runoff_m > np.float32(0.005)

    # 2. Retained surface water must be bounded by depression storage capacity (<= 2.5 mm on natural land)
    assert topwater_rem_m <= np.float32(0.0025)

    # 3. Exact mass conservation
    total_water_out_m: np.float32 = (
        topwater_rem_m + direct_runoff_m + groundwater_recharge_m + infiltration_m
    )
    assert abs(total_water_out_m - total_water_input_m) < 1e-6


def test_infiltration_pre_existing_puddle_dry_timestep() -> None:
    """Test that pre-existing puddle water infiltrates without being treated as new rain.

    During a dry hour (no new rainfall/irrigation, new_surface_water_input_m = 0.0),
    any pre-existing ponded water (topwater_m > 0) should infiltrate via puddle infiltration
    rather than generating artificial rain-burst Hortonian excess, Dunne saturation excess,
    or sealed impervious direct runoff.
    """
    ws = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3], dtype=np.float32)
    w = np.array([0.15, 0.15, 0.15, 0.15, 0.15, 0.15], dtype=np.float32)
    ksat = np.full_like(w, np.float32(0.01 / 3600.0))  # 10 mm/hr
    bub_arr = np.full_like(ws, 0.2)
    h_arr = np.full_like(ws, 0.1)
    lam_arr = np.full_like(ws, 0.5)

    # 1. Natural land use: 2 mm pre-existing puddle during a dry hour (0 new rain)
    topwater_puddle = np.float32(0.002)
    (
        updated_topwater,
        direct_runoff,
        gw_recharge,
        infiltration_amount,
        _,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        seed=np.int64(42),
        ws=ws,
        wres=np.zeros_like(ws),
        wfc=field_capacity_m(ws, np.zeros_like(ws), ksat, lam_arr),
        saturated_hydraulic_conductivity_m_per_s=ksat,
        substrate_conductivity_m_per_s=np.float32(0.0),
        land_use_type=np.int32(NON_PADDY_IRRIGATED),
        w=w.copy(),
        topwater_m=topwater_puddle,
        wetting_front_depth_m=np.float32(0.0),
        wetting_front_suction_head_m=np.float32(0.1),
        wetting_front_moisture_deficit=np.float32(0.1),
        green_ampt_active_layer_idx=np.int32(0),
        variable_runoff_shape_beta=np.float32(0.5),
        bubbling_pressure_m_positive=bub_arr,
        soil_layer_height_m=h_arr,
        lambda_pore_size_distribution=lam_arr,
        soil_enthalpy_J_per_m2=np.full(len(w), 100000.0, dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(15.0),
        new_surface_water_input_m=np.float32(0.0),  # Dry hour!
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )
    # The pre-existing puddle should infiltrate into the unsaturated soil
    assert infiltration_amount > np.float32(0.0)
    assert (
        abs(updated_topwater + direct_runoff + infiltration_amount - topwater_puddle)
        < 1e-6
    )

    # 2. Sealed surface: 2 mm pre-existing puddle during a dry hour
    # It must NOT produce the 35% impervious roof/gutter runoff applied to incoming rain.
    (
        updated_topwater_sealed,
        direct_runoff_sealed,
        _,
        infiltration_amount_sealed,
        _,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        seed=np.int64(42),
        ws=ws,
        wres=np.zeros_like(ws),
        wfc=field_capacity_m(ws, np.zeros_like(ws), ksat, lam_arr),
        saturated_hydraulic_conductivity_m_per_s=ksat,
        substrate_conductivity_m_per_s=np.float32(0.0),
        land_use_type=np.int32(SEALED),
        w=w.copy(),
        topwater_m=topwater_puddle,
        wetting_front_depth_m=np.float32(0.0),
        wetting_front_suction_head_m=np.float32(0.1),
        wetting_front_moisture_deficit=np.float32(0.1),
        green_ampt_active_layer_idx=np.int32(0),
        variable_runoff_shape_beta=np.float32(0.5),
        bubbling_pressure_m_positive=bub_arr,
        soil_layer_height_m=h_arr,
        lambda_pore_size_distribution=lam_arr,
        soil_enthalpy_J_per_m2=np.full(len(w), 100000.0, dtype=np.float32),
        solid_heat_capacity_J_per_m2_K=np.full(len(w), 100000.0, dtype=np.float32),
        rain_temperature_C=np.float32(15.0),
        new_surface_water_input_m=np.float32(0.0),  # Dry hour!
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )
    # Pre-existing puddle on sealed surfaces can spill or infiltrate, but impervious direct
    # runoff from incoming rain (35% = 0.7mm) must not occur.
    # Total mass balance must hold:
    assert (
        abs(
            updated_topwater_sealed
            + direct_runoff_sealed
            + infiltration_amount_sealed
            - topwater_puddle
        )
        < 1e-6
    )


def _rain_on_thawed_soil_over_frozen_subsoil(
    subsoil_saturation: float,
) -> tuple[np.float32, np.float32, np.float32, np.float32, np.float32, np.float32]:
    """30 mm of rain in an hour on a thawed top layer over a frozen subsoil (-5 C).

    Args:
        subsoil_saturation: Water (all frozen) in layers 1-3 relative to their pore volume (-).

    Returns:
        Remaining topwater, direct runoff, groundwater recharge, infiltration, wetting front
        depth and the rainfall (all m).
    """
    ws: ArrayFloat32 = np.array([0.02, 0.04, 0.08, 0.16], dtype=np.float32)
    wres: ArrayFloat32 = np.zeros_like(ws)
    layer_heights_m: ArrayFloat32 = np.array([0.05, 0.10, 0.20, 0.40], dtype=np.float32)
    ksat_m_per_s: ArrayFloat32 = np.full_like(ws, np.float32(0.05 / 3600.0))
    bub_arr: ArrayFloat32 = np.full_like(ws, 0.2)
    lam_arr: ArrayFloat32 = np.full_like(ws, 0.5)

    # Layer 0 has 10 mm moisture (capacity 20 mm -> 10 mm free space).
    w: ArrayFloat32 = ws * np.float32(subsoil_saturation)
    w[0] = np.float32(0.010)

    solid_heat_capacity_J_per_m2_K: ArrayFloat32 = np.full(
        len(ws), 100000.0, dtype=np.float32
    )
    # Layer 0 is thawed (+0.5 C); layers 1-3 are frozen solid at -5 C: all their water is
    # ice (enthalpy = -latent heat of the water - sensible heat of the solids).
    soil_enthalpy_J_per_m2: ArrayFloat32 = (
        -w * np.float32(1000.0 * 334000.0)
        - np.float32(5.0) * solid_heat_capacity_J_per_m2_K
    ).astype(np.float32)
    soil_enthalpy_J_per_m2[0] = np.float32(50000.0)

    rainfall_input_m: np.float32 = np.float32(0.030)

    (
        topwater_rem,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front_depth,
        _,
        _,
        _,
        _,
        _karst_bypass_recharge_m,
    ) = infiltration(
        seed=np.int64(42),
        ws=ws,
        wres=wres,
        wfc=field_capacity_m(ws, wres, ksat_m_per_s, lam_arr),
        saturated_hydraulic_conductivity_m_per_s=ksat_m_per_s,
        substrate_conductivity_m_per_s=np.float32(0.01 / 3600.0),
        land_use_type=np.int32(NON_PADDY_IRRIGATED),
        w=w.copy(),
        topwater_m=rainfall_input_m,
        wetting_front_depth_m=np.float32(0.0),
        wetting_front_suction_head_m=np.float32(0.1),
        wetting_front_moisture_deficit=np.float32(0.1),
        green_ampt_active_layer_idx=np.int32(0),
        variable_runoff_shape_beta=np.float32(0.0),
        bubbling_pressure_m_positive=bub_arr,
        soil_layer_height_m=layer_heights_m,
        lambda_pore_size_distribution=lam_arr,
        soil_enthalpy_J_per_m2=soil_enthalpy_J_per_m2,
        solid_heat_capacity_J_per_m2_K=solid_heat_capacity_J_per_m2_K,
        rain_temperature_C=np.float32(8.0),
        new_surface_water_input_m=rainfall_input_m,
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        distribute_rainfall_lognormally=False,
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        macropore_infiltration_capacity_m_per_s=np.float32(0.0),
        karst_bypass_fraction=np.float32(0.0),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=np.zeros(1, dtype=np.float32),
        macropore_capacity_m=np.float32(1.0),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )
    # Total mass balance must be strictly conserved
    assert (
        abs(
            topwater_rem
            + direct_runoff
            + groundwater_recharge
            + infiltration_amount
            - rainfall_input_m
        )
        < 1e-6
    )
    return (
        topwater_rem,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front_depth,
        rainfall_input_m,
    )


def test_infiltration_frozen_subsoil_blocks_percolation() -> None:
    """A subsoil whose pores are filled with ice acts as an impermeable frost table.

    When the surface layer has thawed but the subsoil froze when (nearly) saturated (e.g.
    a rain-on-snow event after a prolonged freeze), infiltration is confined to the pore
    space above the frost table; once layer 0 is full the rest runs off.
    """
    (
        _,
        direct_runoff,
        groundwater_recharge,
        infiltration_amount,
        wetting_front_depth,
        _,
    ) = _rain_on_thawed_soil_over_frozen_subsoil(subsoil_saturation=0.99)
    # Layer 0 can only take (0.020 - 0.010) = 0.010 m of water.
    assert infiltration_amount <= np.float32(0.010 + 1e-6)
    # Wetting front depth must not advance past layer 0 (0.05 m)
    assert wetting_front_depth <= np.float32(0.05 + 1e-4)
    # No recharge through the frost table
    assert groundwater_recharge == np.float32(0.0)
    # Excess rainfall (30 mm - 10 mm infil - depression storage) must become direct runoff
    assert direct_runoff > np.float32(0.015)


def test_infiltration_dry_frozen_subsoil_stays_permeable() -> None:
    """A subsoil that froze when half saturated keeps its air-filled pores open.

    Ice fills only the pores that held water, so water still enters the frozen subsoil
    (Zhao and Gray, 1999; Niu and Yang, 2006) instead of running off at its surface.
    """
    _, direct_runoff_dry, _, infiltration_dry, _, _ = (
        _rain_on_thawed_soil_over_frozen_subsoil(subsoil_saturation=0.5)
    )
    _, direct_runoff_ice, _, infiltration_ice, _, _ = (
        _rain_on_thawed_soil_over_frozen_subsoil(subsoil_saturation=0.99)
    )
    # More than the 10 mm of free space in layer 0 infiltrates.
    assert infiltration_dry > np.float32(0.010 + 1e-4)
    assert infiltration_dry > infiltration_ice
    assert direct_runoff_dry < direct_runoff_ice


def test_frozen_soil_permeable_fraction() -> None:
    """Permeable fraction of Niu and Yang (2006): 1 without ice, 0 with ice-filled pores."""
    from geb.hydrology.landsurface.water import get_frozen_soil_permeable_fraction

    pores = np.float32(0.3)
    assert get_frozen_soil_permeable_fraction(np.float32(0.0), pores) == np.float32(1.0)
    assert get_frozen_soil_permeable_fraction(pores, pores) == np.float32(0.0)
    # Half of the pores filled with ice: (exp(-1.5) - exp(-3)) / (1 - exp(-3)) impermeable.
    expected = 1.0 - (np.exp(-1.5) - np.exp(-3.0)) / (1.0 - np.exp(-3.0))
    np.testing.assert_allclose(
        get_frozen_soil_permeable_fraction(np.float32(0.15), pores), expected, rtol=1e-5
    )
    # More ice, less permeable.
    assert get_frozen_soil_permeable_fraction(
        np.float32(0.25), pores
    ) < get_frozen_soil_permeable_fraction(np.float32(0.1), pores)


def test_infiltration_macropores_bypass_matrix() -> None:
    """Macropores take ponded water that the matrix cannot take.

    The water goes to the layer below the surface layer first; water and heat are conserved.
    """

    def run(macropore_capacity_mm_per_h: float) -> tuple:
        n_layers = 6
        ws = np.full(n_layers, 0.4, dtype=np.float32) * np.float32(0.3)
        w = np.full(n_layers, 0.15, dtype=np.float32) * np.float32(0.3)
        enthalpy = np.full(n_layers, 1.0e6, dtype=np.float32)
        rain_m = np.float32(0.03)  # 30 mm in one hour, far above the matrix capacity
        result = infiltration(
            np.int64(42),
            ws,
            np.zeros_like(ws),
            field_capacity_m(
                ws,
                np.zeros_like(ws),
                np.full(n_layers, np.float32(0.001 / 3600.0)),
                np.full(n_layers, 0.5, dtype=np.float32),
            ),
            np.full(n_layers, np.float32(0.001 / 3600.0)),  # 1 mm/h matrix conductivity
            np.float32(0.0),
            np.int32(FOREST),
            w,
            rain_m,
            np.float32(0.0),
            np.float32(0.1),
            np.float32(0.1),
            np.int32(0),
            np.float32(0.1),
            np.full(n_layers, 0.1, dtype=np.float32),
            np.full(n_layers, 0.3, dtype=np.float32),
            np.full(n_layers, 0.5, dtype=np.float32),
            soil_enthalpy_J_per_m2=enthalpy,
            solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
            rain_temperature_C=np.float32(10.0),
            new_surface_water_input_m=rain_m,
            rainfall_lookup_table=DEFAULT_TEST_LUT,
            macropore_infiltration_capacity_m_per_s=np.float32(
                macropore_capacity_mm_per_h / 1000.0 / 3600.0
            ),
            dunne_effective_saturation=np.float32(0.0),
            surface_crust_factor=np.float32(0.2),
            karst_bypass_fraction=np.float32(0.0),
            macropore_contact_time_s=np.zeros(1, dtype=np.float32),
            macropore_storage_m=np.zeros(1, dtype=np.float32),
            macropore_capacity_m=np.float32(1.0),
            structural_depth_m=np.float32(2.0),
            structure_reaches_regolith=True,
        )
        topwater, direct_runoff, recharge, infiltrated = result[:4]
        # Water balance: rain = soil gain + surface water + runoff + recharge.
        soil_gain = float(np.sum(w) - 0.15 * 0.3 * n_layers)
        assert soil_gain + topwater + direct_runoff + recharge == pytest.approx(
            float(rain_m), abs=1e-6
        )
        assert infiltrated == pytest.approx(soil_gain, abs=1e-6)
        return w, direct_runoff + topwater, infiltrated, enthalpy

    w_matrix, surface_matrix, infiltrated_matrix, _ = run(0.0)
    w_macro, surface_macro, infiltrated_macro, enthalpy_macro = run(20.0)
    assert infiltrated_macro > infiltrated_matrix
    assert surface_macro < surface_matrix
    # The bypassed water ends up below the surface layer, mostly in the upper layers:
    # the walls take up less as the storm goes on, so some reaches the soil base.
    assert w_macro[1] > w_matrix[1]
    assert w_macro[-1] - w_matrix[-1] < w_macro[1] - w_matrix[1]
    # Its heat moved with it from the top layer.
    assert enthalpy_macro[1] > 1.0e6


def test_infiltration_karst_bypass_passes_the_soil() -> None:
    """On karst the macropore water passes the soil column into the rock as recharge.

    With a bypass share of 1 the macropore water leaves as recharge instead of filling
    the layers below the surface layer; water is conserved.
    """

    def run(bypass: float) -> tuple:
        n_layers = 6
        ws = np.full(n_layers, 0.4, dtype=np.float32) * np.float32(0.3)
        w = np.full(n_layers, 0.15, dtype=np.float32) * np.float32(0.3)
        enthalpy = np.full(n_layers, 1.0e6, dtype=np.float32)
        rain_m = np.float32(0.03)
        result = infiltration(
            np.int64(42),
            ws,
            np.zeros_like(ws),
            field_capacity_m(
                ws,
                np.zeros_like(ws),
                np.full(n_layers, np.float32(0.001 / 3600.0)),
                np.full(n_layers, 0.5, dtype=np.float32),
            ),
            np.full(n_layers, np.float32(0.001 / 3600.0)),
            np.float32(0.0),
            np.int32(FOREST),
            w,
            rain_m,
            np.float32(0.0),
            np.float32(0.1),
            np.float32(0.1),
            np.int32(0),
            np.float32(0.1),
            np.full(n_layers, 0.1, dtype=np.float32),
            np.full(n_layers, 0.3, dtype=np.float32),
            np.full(n_layers, 0.5, dtype=np.float32),
            soil_enthalpy_J_per_m2=enthalpy,
            solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
            rain_temperature_C=np.float32(10.0),
            new_surface_water_input_m=rain_m,
            rainfall_lookup_table=DEFAULT_TEST_LUT,
            macropore_infiltration_capacity_m_per_s=np.float32(20.0 / 1000.0 / 3600.0),
            karst_bypass_fraction=np.float32(bypass),
            macropore_contact_time_s=np.zeros(1, dtype=np.float32),
            macropore_storage_m=np.zeros(1, dtype=np.float32),
            macropore_capacity_m=np.float32(1.0),
            structural_depth_m=np.float32(2.0),
            structure_reaches_regolith=True,
            dunne_effective_saturation=np.float32(0.0),
            surface_crust_factor=np.float32(0.2),
        )
        topwater, direct_runoff, recharge, _ = result[:4]
        soil_gain = float(np.sum(w) - 0.15 * 0.3 * n_layers)
        assert soil_gain + topwater + direct_runoff + recharge == pytest.approx(
            float(rain_m), abs=1e-6
        )
        return w, recharge

    w_soil, recharge_soil = run(0.0)
    w_karst, recharge_karst = run(1.0)
    # the macropore water no longer fills the layer below the surface layer
    assert w_karst[1] < w_soil[1]
    # it leaves as recharge into the rock
    assert recharge_karst > recharge_soil + 1e-4


def test_calculate_hillslope_saturated_area_fraction() -> None:
    """The saturated wedge reaches the surface once the store is more than half full."""
    for saturation, expected in (
        (0.0, 0.0),
        (0.3, 0.0),
        (0.5, 0.0),
        (0.75, 0.5),
        (1.0, 1.0),
        (1.2, 1.0),
    ):
        assert float(
            calculate_hillslope_saturated_area_fraction(np.float32(saturation))
        ) == pytest.approx(expected, abs=1e-6)


def test_get_hillslope_store_filling() -> None:
    """Free water counts for the saturated zone only where it rests on filled layers."""
    height = np.array([0.05, 0.10, 0.15, 0.30, 0.40, 1.00, 2.00], dtype=np.float32)
    fc = (0.25 * height).astype(np.float32)
    ws = (0.45 * height).astype(np.float32)

    def filling(free_fraction: list[float], groundwater_depth: float = 100.0) -> float:
        water = (fc + np.array(free_fraction, dtype=np.float32) * (ws - fc)).astype(
            np.float32
        )
        return float(
            get_hillslope_store_filling(
                water,
                fc,
                ws,
                height,
                np.float32(groundwater_depth),
                base_perched_fraction=np.float32(1.0),
            )
        )

    # nothing above field capacity: empty store
    assert filling([0, 0, 0, 0, 0, 0, 0]) == 0.0
    # a wet topsoil over a subsoil that still takes up water: the water is on its way
    # down, only the layers that rest on a filled layer are perched
    assert filling([1, 1, 1, 0, 0, 0, 0]) == pytest.approx(
        (0.05 + 0.10) / 4.0, abs=1e-6
    )
    assert filling([1, 0, 0, 0, 0, 0, 0]) == 0.0
    # the whole soil full: the store is full
    assert filling([1, 1, 1, 1, 1, 1, 1]) == pytest.approx(1.0)
    # full to 2 m, the lowest layer still empty: the layer above it is not perched
    assert filling([1, 1, 1, 1, 1, 1, 0]) == pytest.approx(1.0 / 4.0, abs=1e-6)
    # filled from below: the lowest layer rests on the rock and counts fully, the
    # layer above it in proportion to the filling of the lowest layer
    assert filling([0, 0, 0, 0, 0, 1, 0.5]) == pytest.approx(
        (1.0 * 0.5 + 2.0 * 0.5) / 4.0, abs=1e-6
    )
    # a water table at 2 m: the layer below it is groundwater and not part of the
    # store, so the same water above it fills the store completely
    assert filling([1, 1, 1, 1, 1, 1, 1], groundwater_depth=2.0) == pytest.approx(1.0)
    assert filling([0, 0, 0, 0, 0, 1, 1], groundwater_depth=2.0) == pytest.approx(
        0.5, abs=1e-6
    )
    # a water table at the surface: no drainable pore space left, the store is full
    assert filling([1, 1, 1, 1, 1, 1, 1], groundwater_depth=0.0) == pytest.approx(1.0)


def test_get_soil_moisture_at_pressure_is_brooks_corey() -> None:
    """Value check of the Brooks-Corey curve: S = (psi_b / psi)^lambda, 1 below air entry."""
    bubbling_pressure = np.array([0.5, 0.5, 0.5], dtype=np.float32)
    thetas = np.full(3, 0.45, dtype=np.float32)
    thetar = np.full(3, 0.05, dtype=np.float32)
    lambda_ = np.full(3, 0.25, dtype=np.float32)
    theta = get_soil_moisture_at_pressure(
        np.array([-0.3, -0.5, -8.0], dtype=np.float32),
        bubbling_pressure,
        thetas,
        thetar,
        lambda_,
    )
    # below and at the bubbling pressure the soil is saturated
    assert theta[0] == pytest.approx(0.45)
    assert theta[1] == pytest.approx(0.45)
    # (0.5 / 8)^0.25 = 0.5: half of the pore space above the residual water content
    assert theta[2] == pytest.approx(0.05 + 0.5 * 0.40, abs=1e-6)


def test_get_field_capacity_saturation() -> None:
    """Field capacity from the negligible drainage flux (Twarakavi et al., 2009, eq. 1)."""
    flux_m_per_s = 1.0e-4 / 86400.0  # 0.01 cm/day
    conductivity = np.array([1.0, 0.1, 1.0, 1.0e-4, 1.0e-6], dtype=np.float32) / 86400.0
    lambda_ = np.array([0.25, 0.25, 0.5, 0.25, 0.25], dtype=np.float32)
    saturation = get_field_capacity_saturation(conductivity, lambda_)
    # (q / Ks)^(lambda / (2 + 3 lambda)): Ks = 1 m/day, lambda = 0.25: 1e-4^(1/11)
    assert saturation[0] == pytest.approx(1.0e-4 ** (1.0 / 11.0), rel=1e-4)
    # a less conductive soil holds more water at field capacity
    assert saturation[1] == pytest.approx(1.0e-3 ** (1.0 / 11.0), rel=1e-4)
    assert saturation[1] > saturation[0]
    # a wider pore size distribution (sand): lower saturation at field capacity
    assert saturation[2] == pytest.approx(1.0e-4 ** (0.5 / 3.5), rel=1e-4)
    assert saturation[2] < saturation[0]
    # the conductivity curve gives exactly the negligible flux at field capacity
    exponent = 3.0 + 2.0 / 0.25
    assert conductivity[0] * saturation[0] ** exponent == pytest.approx(
        flux_m_per_s, rel=1e-3
    )
    # a soil that conducts no more than the negligible flux: 5 % still drains
    assert saturation[3] == pytest.approx(0.95)
    assert saturation[4] == pytest.approx(0.95)


def test_set_specific_retention() -> None:
    """The specific retention is the Brooks-Corey water content at half the soil depth."""
    height = np.array([0.05, 0.10, 0.15, 0.30, 0.40, 1.00, 2.00], dtype=np.float32)
    residual = (0.05 * height).astype(np.float32)
    saturated = (0.45 * height).astype(np.float32)
    field_capacity = (0.20 * height).astype(np.float32)
    lambda_ = np.full(7, 0.25, dtype=np.float32)

    def retention(
        bubbling_pressure_m: float, layer_height: np.ndarray = height
    ) -> np.ndarray:
        out = np.zeros(7, dtype=np.float32)
        set_specific_retention(
            residual * layer_height / height,
            saturated * layer_height / height,
            field_capacity * layer_height / height,
            layer_height,
            np.full(7, bubbling_pressure_m, dtype=np.float32),
            lambda_,
            out,
        )
        return out / layer_height

    # soil of 4 m: suction 2 m; (0.5 / 2)^0.25 = 0.7071
    np.testing.assert_allclose(retention(0.5), 0.05 + 0.7071 * 0.40, atol=1e-4)
    # a thinner soil (2 m: suction 1 m) keeps more water against gravity
    np.testing.assert_allclose(
        retention(0.5, height / 2), 0.05 + 0.5**0.25 * 0.40, atol=1e-4
    )
    assert (retention(0.5, height / 2) > retention(0.5)).all()
    # bubbling pressure above the suction: 5 % of the pore space still drains
    np.testing.assert_allclose(retention(3.0), 0.05 + 0.95 * 0.40, atol=1e-5)
    # never below field capacity
    np.testing.assert_allclose(retention(1e-4), 0.20, atol=1e-6)


def test_get_bulk_density_with_organic_matter() -> None:
    """The forest topsoil gets the density of the mixing rule of Adams (1973)."""
    # 0-5, 5-15, 15-30 cm and one deeper layer; two columns with the same soil
    bulk_density = np.array([[1.2, 1.3, 1.4, 1.5]] * 2, dtype=np.float32)
    organic_matter = np.array([[14.0, 7.0, 3.5, 1.0]] * 2, dtype=np.float32)
    out = get_bulk_density_with_organic_matter(
        bulk_density, organic_matter, np.array([True, False])
    )
    # mineral density from the 15-30 cm layer: (1 - f) / (1 / BD - f / 0.223)
    mineral = (1 - 0.035) / (1 / 1.4 - 0.035 / 0.223)
    assert mineral == pytest.approx(1.731, abs=1e-3)
    for layer, fraction in ((0, 0.14), (1, 0.07)):
        expected = 1 / (fraction / 0.223 + (1 - fraction) / mineral)
        assert out[0, layer] == pytest.approx(expected, rel=1e-5)
        assert out[0, layer] < bulk_density[0, layer]
    assert out[0, 0] == pytest.approx(0.889, abs=1e-3)
    # deeper layers and land that is not forest keep the mapped density
    np.testing.assert_array_equal(out[0, 2:], bulk_density[0, 2:])
    np.testing.assert_array_equal(out[1], bulk_density[1])
    # a mapped density below that of the rule is kept
    loose = bulk_density.copy()
    loose[0, 0] = 0.7
    assert get_bulk_density_with_organic_matter(
        loose, organic_matter, np.array([True, False])
    )[0, 0] == pytest.approx(0.7)
    # the input is not changed
    assert bulk_density[0, 0] == pytest.approx(1.2)


def test_get_macropore_conductivity_jarvis() -> None:
    """Value check of Table 7 of Jarvis et al. (2013), and the effect of tillage."""
    conductivity_mm_per_h = (
        get_macropore_conductivity_jarvis(
            clay_percentage=np.array([20.0, 20.0, 40.0], dtype=np.float32),
            bulk_density_kg_per_dm3=np.array([1.3, 1.3, 1.3], dtype=np.float32),
            is_arable=np.array([False, True, False]),
            crack_open_fraction=np.ones(3, dtype=np.float32),
        )
        * 3.6e6
    )
    # 10^(3.206 + 1.736 x 0.2 - 1.100 x 1.3) = 10^2.1232
    assert conductivity_mm_per_h[0] == pytest.approx(10**2.1232, rel=1e-4)
    # arable land: 10^-0.372 = 0.42 of that
    assert conductivity_mm_per_h[1] / conductivity_mm_per_h[0] == pytest.approx(
        10**-0.372, rel=1e-4
    )
    # more clay: more of the conductivity is in the macropores
    assert conductivity_mm_per_h[2] > conductivity_mm_per_h[0]


def test_macropore_cracks_of_clay_close_when_wet() -> None:
    """Wet clay keeps only the channels of a soil without clay; dry clay its cracks."""
    from geb.hydrology.landsurface.water import get_crack_open_fraction

    def conductivity(clay: float, open_fraction: float) -> float:
        return float(
            get_macropore_conductivity_jarvis(
                clay_percentage=np.array([clay], dtype=np.float32),
                bulk_density_kg_per_dm3=np.array([1.3], dtype=np.float32),
                is_arable=np.array([False]),
                crack_open_fraction=np.array([open_fraction], dtype=np.float32),
            )[0]
        )

    # closed cracks: clay makes no difference
    assert conductivity(45.0, 0.0) == pytest.approx(conductivity(5.0, 0.0), rel=1e-5)
    assert conductivity(45.0, 0.0) == pytest.approx(conductivity(0.0, 1.0), rel=1e-5)
    # opening the cracks raises it, linearly with the open fraction
    closed, half, full = (conductivity(45.0, f) for f in (0.0, 0.5, 1.0))
    assert full > half > closed
    assert half == pytest.approx((closed + full) / 2, rel=1e-5)

    open_fraction = get_crack_open_fraction(
        water_content_m=np.array([0.12, 0.09, 0.06, 0.03, 0.15], dtype=np.float32),
        water_content_field_capacity_m=np.full(5, 0.12, dtype=np.float32),
        water_content_wilting_point_m=np.full(5, 0.06, dtype=np.float32),
    )
    np.testing.assert_allclose(open_fraction, [0.0, 0.5, 1.0, 1.0, 0.0], atol=1e-6)


def test_brakensiek_conductivity_falls_with_clay_beyond_its_range() -> None:
    """With the porosity of the clipped texture, Ks does not rise again above 60 % clay."""
    from geb.hydrology.landsurface.water import (
        clip_brakensiek,
        kv_brakensiek,
        thetas_toth,
    )

    clay = np.array([50.0, 60.0, 70.0, 80.0], dtype=np.float32)
    sand = np.full(4, 10.0, dtype=np.float32)
    silt = (100.0 - clay - sand).astype(np.float32)
    clipped_clay, clipped_sand = clip_brakensiek(clay, sand)
    thetas = thetas_toth(
        organic_carbon_percentage=np.ones(4, dtype=np.float32),
        bulk_density_kg_per_dm3=np.full(4, 1.3, dtype=np.float32),
        is_top_soil=np.zeros(4, dtype=bool),
        clay=clipped_clay,
        silt=silt + (clay - clipped_clay) + (sand - clipped_sand),
    )
    conductivity = kv_brakensiek(thetas=thetas, clay=clay, sand=sand)
    assert np.all(np.diff(conductivity) <= 0.0)


def test_get_base_perched_fraction_follows_the_substrate() -> None:
    """Free water perches on the substrate only as far as it conducts less than the soil."""
    from geb.hydrology.landsurface.water import get_base_perched_fraction

    soil_k = np.float32(1e-5)
    # water table in the soil: the base is saturated
    assert (
        get_base_perched_fraction(
            np.float32(1.0), np.float32(2.0), np.float32(1e-4), soil_k
        )
        == 1.0
    )
    # deep water table over permeable substrate: no perching
    assert (
        get_base_perched_fraction(
            np.float32(20.0), np.float32(2.0), np.float32(1e-4), soil_k
        )
        == 0.0
    )
    # tight rock: almost all perches
    assert np.isclose(
        get_base_perched_fraction(
            np.float32(20.0), np.float32(2.0), np.float32(1e-7), soil_k
        ),
        0.99,
    )
    # substrate conducting a quarter of the soil
    assert np.isclose(
        get_base_perched_fraction(
            np.float32(20.0), np.float32(2.0), np.float32(2.5e-6), soil_k
        ),
        0.75,
    )


def test_hillslope_store_lowest_layer_uses_base_perched_fraction() -> None:
    """The free water of the lowest layer counts as perched in proportion to the base fraction."""
    from geb.hydrology.landsurface.constants import N_SOIL_LAYERS

    n = N_SOIL_LAYERS
    wc = np.full(n, 0.2, dtype=np.float32)
    retention = np.full(n, 0.1, dtype=np.float32)
    saturated = np.full(n, 0.4, dtype=np.float32)
    heights = np.full(n, 0.5, dtype=np.float32)
    full = get_hillslope_store_filling(
        wc,
        retention,
        saturated,
        heights,
        np.float32(100.0),
        base_perched_fraction=np.float32(1.0),
    )
    none = get_hillslope_store_filling(
        wc, retention, saturated, heights, np.float32(100.0), np.float32(0.0)
    )
    half = get_hillslope_store_filling(
        wc, retention, saturated, heights, np.float32(100.0), np.float32(0.5)
    )
    assert full > half > none


def test_get_substrate_conductivity_regolith_or_rock() -> None:
    """Below a full regolith layer lies more regolith; below a thinner one the rock."""
    from geb.hydrology.landsurface.constants import REGOLITH_LAYER_MAX_THICKNESS_M
    from geb.hydrology.landsurface.water import get_substrate_conductivity

    regolith_k = np.float32(1e-5)
    rock_k = np.float32(1e-7)
    assert (
        get_substrate_conductivity(REGOLITH_LAYER_MAX_THICKNESS_M, regolith_k, rock_k)
        == regolith_k
    )
    assert get_substrate_conductivity(np.float32(0.5), regolith_k, rock_k) == rock_k


def test_get_weathered_rock_conductivity_m_per_s() -> None:
    """Slate/shale gives about 1e-8 m/s at 3 m; carbonate far above soil values."""
    from geb.hydrology.landsurface.water import get_weathered_rock_conductivity_m_per_s

    k = get_weathered_rock_conductivity_m_per_s(
        np.array([-16.5, -15.2, -14.1, -11.8], dtype=np.float32),
        np.full(4, 3.0, dtype=np.float32),
    )
    np.testing.assert_allclose(k[0], 3.16e-17 * 9.81e6 * (34 / 3) ** 1.5, rtol=1e-3)
    assert 5e-9 < k[0] < 3e-8
    assert 1e-7 < k[1] < 5e-7
    assert 1e-6 < k[2] < 1e-5
    assert k[3] > 1e-4


def test_macropore_wall_uptake_does_not_restart_each_substep() -> None:
    """Two hours of macropore water: the second hour takes up less than the first.

    The sorptivity term of the uptake through the macropore walls runs from the moment
    the macropores started to carry water (Philip), so it does not restart every
    substep or every hour.
    """
    n_layers = 6
    ws = np.full(n_layers, 0.45 * 0.3, dtype=np.float32)

    def hour(w: np.ndarray, contact_time: np.ndarray) -> float:
        before = float(w.sum())
        infiltration(
            np.int64(42),
            ws,
            np.zeros_like(ws),
            field_capacity_m(
                ws,
                np.zeros_like(ws),
                np.full(n_layers, np.float32(0.1 / 1000.0 / 3600.0)),
                np.full(n_layers, 0.2, dtype=np.float32),
            ),
            np.full(n_layers, np.float32(0.1 / 1000.0 / 3600.0)),
            np.float32(0.0),
            np.int32(FOREST),
            w,
            np.float32(0.05),
            np.float32(0.0),
            np.float32(0.1),
            np.float32(0.1),
            np.int32(0),
            np.float32(0.1),
            # a small suction (bubbling pressure 1 cm), so that the macropore walls
            # cannot take all the water within a substep
            np.full(n_layers, 0.01, dtype=np.float32),
            np.full(n_layers, 0.3, dtype=np.float32),
            np.full(n_layers, 0.2, dtype=np.float32),
            soil_enthalpy_J_per_m2=np.full(n_layers, 1.0e6, dtype=np.float32),
            solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
            rain_temperature_C=np.float32(10.0),
            new_surface_water_input_m=np.float32(0.05),
            rainfall_lookup_table=DEFAULT_TEST_LUT,
            macropore_infiltration_capacity_m_per_s=np.float32(100.0 / 1000.0 / 3600.0),
            dunne_effective_saturation=np.float32(0.0),
            surface_crust_factor=np.float32(1.0),
            karst_bypass_fraction=np.float32(0.0),
            macropore_contact_time_s=contact_time,
            macropore_storage_m=np.zeros(1, dtype=np.float32),
            macropore_capacity_m=np.float32(1.0),
            structural_depth_m=np.float32(2.0),
            structure_reaches_regolith=True,
        )
        return float(w.sum()) - before

    contact_time = np.zeros(1, dtype=np.float32)
    w = np.full(n_layers, 0.2 * 0.3, dtype=np.float32)
    first = hour(w, contact_time)
    after_first = float(contact_time[0])
    second = hour(w, contact_time)
    # the clock runs while the macropores hold water and does not restart each substep
    assert after_first > 600.0
    assert 0.0 < second < first


def test_macropore_storage_keeps_water_the_walls_cannot_take() -> None:
    """Water that entered the macropores stays there instead of running off, and the balance closes."""
    n_layers = 6
    ws = np.full(n_layers, 0.45 * 0.3, dtype=np.float32)

    def storm(capacity_m: float) -> tuple[float, float, float]:
        w = np.full(n_layers, 0.445 * 0.3, dtype=np.float32)  # nearly saturated soil
        storage = np.zeros(1, dtype=np.float32)
        rain = np.float32(0.03)
        result = infiltration(
            np.int64(42),
            ws,
            np.zeros_like(ws),
            field_capacity_m(
                ws,
                np.zeros_like(ws),
                np.full(n_layers, np.float32(0.5 / 1000.0 / 3600.0)),
                np.full(n_layers, 0.15, dtype=np.float32),
            ),
            np.full(n_layers, np.float32(0.5 / 1000.0 / 3600.0)),  # 0.5 mm/h matrix
            np.float32(0.0),
            np.int32(FOREST),
            w,
            rain,
            np.float32(0.0),
            np.float32(0.1),
            np.float32(0.1),
            np.int32(0),
            np.float32(0.1),
            np.full(n_layers, 0.5, dtype=np.float32),
            np.full(n_layers, 0.3, dtype=np.float32),
            np.full(n_layers, 0.15, dtype=np.float32),
            soil_enthalpy_J_per_m2=np.full(n_layers, 1.0e6, dtype=np.float32),
            solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
            rain_temperature_C=np.float32(10.0),
            new_surface_water_input_m=rain,
            rainfall_lookup_table=DEFAULT_TEST_LUT,
            macropore_infiltration_capacity_m_per_s=np.float32(50.0 / 1000.0 / 3600.0),
            dunne_effective_saturation=np.float32(0.0),
            surface_crust_factor=np.float32(1.0),
            karst_bypass_fraction=np.float32(0.0),
            macropore_contact_time_s=np.zeros(1, dtype=np.float32),
            macropore_storage_m=storage,
            macropore_capacity_m=np.float32(capacity_m),
            structural_depth_m=np.float32(2.0),
            structure_reaches_regolith=True,
        )
        topwater, direct_runoff, recharge = result[0], result[1], result[2]
        soil_gain = float(w.sum() - 0.445 * 0.3 * n_layers)
        balance = float(rain) - (
            soil_gain + float(storage[0]) + topwater + direct_runoff + recharge
        )
        assert abs(balance) < 1e-6
        return float(direct_runoff), float(storage[0]), soil_gain

    runoff_without, _, _ = storm(0.0)
    runoff_with, stored, _ = storm(0.02)
    assert stored > 0.0
    assert runoff_with < runoff_without


def _run_infiltration_with_macropore_storage(
    *,
    rain_m: float,
    rain_temperature_C: float,
    macropore_storage_m: float,
    macropore_capacity_m: float,
    karst_bypass_fraction: float = 0.0,
) -> tuple:
    """Run infiltration on a forest soil with water already held in the macropores.

    Args:
        rain_m: Rain reaching the surface this hour (m).
        rain_temperature_C: Temperature of this hour's rain (C).
        macropore_storage_m: Water in the macropores at the start (m).
        macropore_capacity_m: Volume of the macropores (m).
        karst_bypass_fraction: Share of the macropore water that bypasses the soil
            through karst fissures (-).

    Returns:
        Initial and final water content (m), initial and final enthalpy (J/m2), the
        final macropore storage (m) and the outputs of infiltration.
    """
    n_layers = 6
    ws = np.full(n_layers, 0.4, dtype=np.float32) * np.float32(0.3)
    w = np.full(n_layers, 0.15, dtype=np.float32) * np.float32(0.3)
    w_initial = w.copy()
    enthalpy = np.full(n_layers, 1.0e7, dtype=np.float32)
    enthalpy_initial = enthalpy.copy()
    storage = np.array([macropore_storage_m], dtype=np.float32)
    result = infiltration(
        np.int64(42),
        ws,
        np.zeros_like(ws),
        field_capacity_m(
            ws,
            np.zeros_like(ws),
            np.full(n_layers, np.float32(0.001 / 3600.0)),
            np.full(n_layers, 0.5, dtype=np.float32),
        ),
        np.full(n_layers, np.float32(0.001 / 3600.0)),  # 1 mm/h matrix conductivity
        np.float32(0.0),
        np.int32(FOREST),
        w,
        np.float32(rain_m),
        np.float32(0.0),
        np.float32(0.1),
        np.float32(0.1),
        np.int32(0),
        np.float32(0.1),
        np.full(n_layers, 0.1, dtype=np.float32),
        np.full(n_layers, 0.3, dtype=np.float32),
        np.full(n_layers, 0.5, dtype=np.float32),
        soil_enthalpy_J_per_m2=enthalpy,
        solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
        rain_temperature_C=np.float32(rain_temperature_C),
        new_surface_water_input_m=np.float32(rain_m),
        rainfall_lookup_table=DEFAULT_TEST_LUT,
        macropore_infiltration_capacity_m_per_s=np.float32(20.0 / 1000.0 / 3600.0),
        dunne_effective_saturation=np.float32(0.0),
        surface_crust_factor=np.float32(0.2),
        karst_bypass_fraction=np.float32(karst_bypass_fraction),
        macropore_contact_time_s=np.zeros(1, dtype=np.float32),
        macropore_storage_m=storage,
        macropore_capacity_m=np.float32(macropore_capacity_m),
        structural_depth_m=np.float32(2.0),
        structure_reaches_regolith=True,
    )
    return w_initial, w, enthalpy_initial, enthalpy, float(storage[0]), result


def test_infiltration_stored_macropore_water_moves_heat_of_top_layer() -> None:
    """Water stored in the macropores carries the heat of the top layer, not of this hour's rain.

    Without rain this hour, the water held in the macropores soaks into the layers
    below with the same heat whatever the rain temperature; the heat leaves the top
    layer and the total is conserved.
    """
    runs = [
        _run_infiltration_with_macropore_storage(
            rain_m=0.0,
            rain_temperature_C=rain_temperature_C,
            macropore_storage_m=0.005,
            macropore_capacity_m=0.02,
        )
        for rain_temperature_C in (0.0, 30.0)
    ]
    (w_initial, w, enthalpy_initial, enthalpy, _, _) = runs[0]
    # water moved from the macropores into the layers below the surface layer
    assert w[1] > w_initial[1]
    # its heat went with it, out of the top layer
    assert enthalpy[1] > enthalpy_initial[1]
    assert enthalpy[0] < enthalpy_initial[0]
    assert enthalpy.sum() == pytest.approx(enthalpy_initial.sum(), rel=1e-6)
    # it moved at the temperature of the top layer: heat gained below the surface
    # layer = water gained there x heat capacity of water x top-layer temperature
    top_layer_temperature_C, _ = (
        get_temperature_and_frozen_fraction_from_enthalpy_scalar(
            enthalpy_J_per_m2=np.float32(enthalpy_initial[0]),
            solid_heat_capacity_J_per_m2_K=np.float32(1.0e6),
            water_content_m=np.float32(w_initial[0]),
            topwater_m=np.float32(0.0),
        )
    )
    water_moved_down_m = float(np.sum(w[1:] - w_initial[1:]))
    assert float(np.sum(enthalpy[1:] - enthalpy_initial[1:])) == pytest.approx(
        water_moved_down_m * 1000.0 * 4186.0 * float(top_layer_temperature_C),
        rel=1e-2,
    )
    # the rain temperature of this hour plays no part
    np.testing.assert_array_equal(runs[0][3], runs[1][3])


def test_infiltration_karst_bypass_leaves_at_top_layer_temperature() -> None:
    """Water that bypasses the soil through karst fissures carries the heat of the top layer.

    Warm rain on a cooler soil: the rain heat enters the top layer and mixes there, so
    the bypassing water leaves cooler than the rain and warmer than the soil was. The
    heat balance closes: heat in with the rain = change of soil heat + heat out with
    the bypass (no direct runoff in this case).
    """
    rain_m = 0.002
    rain_temperature_C = 30.0
    w_initial, w, enthalpy_initial, enthalpy, _, result = (
        _run_infiltration_with_macropore_storage(
            rain_m=rain_m,
            rain_temperature_C=rain_temperature_C,
            macropore_storage_m=0.0,
            macropore_capacity_m=0.02,
            karst_bypass_fraction=1.0,
        )
    )
    direct_runoff_m, recharge_m, bypass_m = result[1], result[2], result[9]
    assert direct_runoff_m == 0.0
    assert bypass_m > 0.0
    assert recharge_m == pytest.approx(bypass_m)
    water_heat_J_per_m3_K = 1000.0 * 4186.0
    rain_heat_J_per_m2 = rain_m * water_heat_J_per_m3_K * rain_temperature_C
    bypass_heat_J_per_m2 = rain_heat_J_per_m2 - float(
        np.sum(enthalpy) - np.sum(enthalpy_initial)
    )
    bypass_temperature_C = bypass_heat_J_per_m2 / (bypass_m * water_heat_J_per_m3_K)
    initial_top_layer_temperature_C, _ = (
        get_temperature_and_frozen_fraction_from_enthalpy_scalar(
            enthalpy_J_per_m2=np.float32(enthalpy_initial[0]),
            solid_heat_capacity_J_per_m2_K=np.float32(1.0e6),
            water_content_m=np.float32(w_initial[0]),
            topwater_m=np.float32(0.0),
        )
    )
    assert float(initial_top_layer_temperature_C) < rain_temperature_C - 5.0
    assert (
        float(initial_top_layer_temperature_C)
        < bypass_temperature_C
        < rain_temperature_C - 1.0
    )


def test_infiltration_macropore_capacity_limits_storage() -> None:
    """Full macropores take no more water: more stays on the surface.

    Water is conserved with the change in macropore storage, and the storage never
    exceeds the capacity.
    """
    rain_m = 0.03
    initial_storage_m = 0.001

    def run(capacity_m: float) -> tuple[float, float]:
        w_initial, w, _, _, storage_m, result = (
            _run_infiltration_with_macropore_storage(
                rain_m=rain_m,
                rain_temperature_C=10.0,
                macropore_storage_m=initial_storage_m,
                macropore_capacity_m=capacity_m,
            )
        )
        topwater, direct_runoff, recharge = result[:3]
        soil_gain = float(np.sum(w) - np.sum(w_initial))
        assert soil_gain + topwater + direct_runoff + recharge + (
            storage_m - initial_storage_m
        ) == pytest.approx(rain_m, abs=1e-6)
        assert storage_m <= capacity_m + 1e-7
        return soil_gain + storage_m, float(topwater + direct_runoff)

    # macropores full at the start (storage equals capacity)
    taken_full, surface_full = run(initial_storage_m)
    taken_room, surface_room = run(0.05)
    assert taken_full < taken_room
    assert surface_full > surface_room


def test_regolith_coarse_fragments_weighted_by_sediment_share() -> None:
    """Rock fragments of the layer below the soil: SoilGrids over sediment, weathered rock over rock.

    A cell partly on sediment mixes the two linearly by its sediment share.
    """
    from geb.hydrology.landsurface.constants import (
        REGOLITH_MIN_ROCK_FRAGMENTS_PERCENTAGE,
    )
    from geb.hydrology.landsurface.water import (
        get_regolith_coarse_fragments_percentage,
    )

    rock = float(REGOLITH_MIN_ROCK_FRAGMENTS_PERCENTAGE)
    soilgrids = np.array([10.0, 10.0, 10.0, 90.0], dtype=np.float32)
    share = np.array([1.0, 0.0, 0.25, 0.5], dtype=np.float32)
    fragments = get_regolith_coarse_fragments_percentage(soilgrids, share)
    np.testing.assert_allclose(
        fragments, [10.0, rock, 0.25 * 10.0 + 0.75 * rock, 90.0], rtol=1e-6
    )
    assert fragments.dtype == np.float32


def test_macropore_wall_area_from_pore_geometry() -> None:
    """Wall area per ground area: 2 phi / r per unit volume, integrated over the layer.

    A thin layer at the surface has 2 MACROPOROSITY / r times its thickness; the
    layers of a column add up to the integral over the column, and deeper layers of
    the same thickness have less wall area as the macroporosity falls with depth.
    """
    from geb.hydrology.landsurface.constants import (
        MACROPORE_NUMBER_PER_M2,
        MACROPORE_RADIUS_M,
        MACROPOROSITY,
    )
    from geb.hydrology.landsurface.water import (
        get_macropore_wall_area_per_ground_area,
    )

    d = np.float32(2.0)
    per_volume = 2.0 * float(MACROPOROSITY) / float(MACROPORE_RADIUS_M)
    # N pores of radius r: wall area N 2 pi r per unit volume
    assert per_volume == pytest.approx(
        float(MACROPORE_NUMBER_PER_M2) * 2.0 * np.pi * float(MACROPORE_RADIUS_M),
        rel=1e-6,
    )
    thin = get_macropore_wall_area_per_ground_area(np.float32(0.0), np.float32(1e-3), d)
    assert float(thin) == pytest.approx(per_volume * 1e-3, rel=1e-3)
    heights = np.array([0.05, 0.1, 0.15, 0.3, 0.4, 1.0], dtype=np.float32)
    tops = np.concatenate([[0.0], np.cumsum(heights)[:-1]]).astype(np.float32)
    areas = np.array(
        [
            get_macropore_wall_area_per_ground_area(
                np.float32(top), np.float32(height), d
            )
            for top, height in zip(tops, heights)
        ]
    )
    assert areas.sum() == pytest.approx(
        per_volume * 2.0 * (1.0 - np.exp(-heights.sum() / 2.0)), rel=1e-5
    )
    deep = get_macropore_wall_area_per_ground_area(np.float32(1.0), np.float32(0.1), d)
    shallow = get_macropore_wall_area_per_ground_area(
        np.float32(0.0), np.float32(0.1), d
    )
    assert deep < shallow


def test_macropores_reach_the_regolith_layer_only_over_sediment() -> None:
    """Macropore water enters the layer below the soil only over sediment.

    Over weathered rock the macropores end at the base of the soil: the regolith layer
    (REGOLITH_LAYER_INDEX) takes no macropore water; over sediment it does. The water
    balance closes in both cases.
    """
    from geb.hydrology.landsurface.constants import REGOLITH_LAYER_INDEX

    n_layers = REGOLITH_LAYER_INDEX + 1
    heights = np.full(n_layers, 0.3, dtype=np.float32)
    heights[REGOLITH_LAYER_INDEX] = np.float32(0.5)
    ws = np.float32(0.4) * heights

    def run(structure_reaches_regolith: bool) -> float:
        # the soil above is full, the layer below the soil is dry: macropore water can
        # only go down into that layer
        w = ws.copy()
        w[REGOLITH_LAYER_INDEX] = np.float32(0.15) * heights[REGOLITH_LAYER_INDEX]
        w_initial = w.copy()
        storage = np.array([0.02], dtype=np.float32)
        result = infiltration(
            np.int64(42),
            ws,
            np.zeros_like(ws),
            field_capacity_m(
                ws,
                np.zeros_like(ws),
                np.full(n_layers, np.float32(0.001 / 3600.0)),
                np.full(n_layers, 0.5, dtype=np.float32),
            ),
            np.full(n_layers, np.float32(0.001 / 3600.0)),
            np.float32(0.0),
            np.int32(FOREST),
            w,
            np.float32(0.0),
            np.float32(0.0),
            np.float32(0.1),
            np.float32(0.1),
            np.int32(0),
            np.float32(0.1),
            np.full(n_layers, 0.1, dtype=np.float32),
            heights,
            np.full(n_layers, 0.5, dtype=np.float32),
            soil_enthalpy_J_per_m2=np.full(n_layers, 1.0e7, dtype=np.float32),
            solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
            rain_temperature_C=np.float32(10.0),
            new_surface_water_input_m=np.float32(0.0),
            rainfall_lookup_table=DEFAULT_TEST_LUT,
            macropore_infiltration_capacity_m_per_s=np.float32(20.0 / 1000.0 / 3600.0),
            dunne_effective_saturation=np.float32(0.0),
            surface_crust_factor=np.float32(1.0),
            karst_bypass_fraction=np.float32(0.0),
            macropore_contact_time_s=np.zeros(1, dtype=np.float32),
            macropore_storage_m=storage,
            macropore_capacity_m=np.float32(0.05),
            structural_depth_m=np.float32(2.0),
            structure_reaches_regolith=structure_reaches_regolith,
        )
        topwater, direct_runoff, recharge = result[0], result[1], result[2]
        gain = float(w.sum() - w_initial.sum())
        assert (
            abs(0.02 - (gain + float(storage[0]) + topwater + direct_runoff + recharge))
            < 1e-6
        )
        return float(w[REGOLITH_LAYER_INDEX] - w_initial[REGOLITH_LAYER_INDEX])

    assert run(False) == 0.0
    assert run(True) > 0.0


def test_infiltration_karst_bypass_stops_when_macropores_are_full() -> None:
    """On karst, full macropores take no water, so none passes on into the rock."""

    def run(storage_m: float) -> float:
        n_layers = 6
        ws = np.full(n_layers, 0.4, dtype=np.float32) * np.float32(0.3)
        w = np.full(n_layers, 0.15, dtype=np.float32) * np.float32(0.3)
        rain_m = np.float32(0.03)
        result = infiltration(
            np.int64(42),
            ws,
            np.zeros_like(ws),
            field_capacity_m(
                ws,
                np.zeros_like(ws),
                np.full(n_layers, np.float32(0.001 / 3600.0)),
                np.full(n_layers, 0.5, dtype=np.float32),
            ),
            np.full(n_layers, np.float32(0.001 / 3600.0)),
            np.float32(0.0),
            np.int32(FOREST),
            w,
            rain_m,
            np.float32(0.0),
            np.float32(0.1),
            np.float32(0.1),
            np.int32(0),
            np.float32(0.1),
            np.full(n_layers, 0.1, dtype=np.float32),
            np.full(n_layers, 0.3, dtype=np.float32),
            np.full(n_layers, 0.5, dtype=np.float32),
            soil_enthalpy_J_per_m2=np.full(n_layers, 1.0e6, dtype=np.float32),
            solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
            rain_temperature_C=np.float32(10.0),
            new_surface_water_input_m=rain_m,
            rainfall_lookup_table=DEFAULT_TEST_LUT,
            macropore_infiltration_capacity_m_per_s=np.float32(20.0 / 1000.0 / 3600.0),
            karst_bypass_fraction=np.float32(0.5),
            macropore_contact_time_s=np.zeros(1, dtype=np.float32),
            macropore_storage_m=np.full(1, storage_m, dtype=np.float32),
            macropore_capacity_m=np.float32(0.002),
            structural_depth_m=np.float32(2.0),
            structure_reaches_regolith=True,
            dunne_effective_saturation=np.float32(0.0),
            surface_crust_factor=np.float32(0.2),
        )
        return float(result[-1])  # karst bypass recharge

    assert run(0.0) > 0.0
    # full and with soil that cannot take the stored water quickly: little or no bypass
    assert run(0.002) < run(0.0)


def test_infiltration_full_macropores_in_saturated_soil_pass_nothing_to_karst() -> None:
    """With saturated soil the walls take nothing: full macropores admit no water at all.

    With a bypass share of 1 the macropores store nothing, so there is no room limit.
    """

    def run(bypass: float) -> float:
        n_layers = 6
        ws = np.full(n_layers, 0.4, dtype=np.float32) * np.float32(0.3)
        w = ws.copy()
        rain_m = np.float32(0.03)
        result = infiltration(
            np.int64(42),
            ws,
            np.zeros_like(ws),
            field_capacity_m(
                ws,
                np.zeros_like(ws),
                np.full(n_layers, np.float32(0.001 / 3600.0)),
                np.full(n_layers, 0.5, dtype=np.float32),
            ),
            np.full(n_layers, np.float32(0.001 / 3600.0)),
            np.float32(0.0),
            np.int32(FOREST),
            w,
            rain_m,
            np.float32(0.0),
            np.float32(0.1),
            np.float32(0.1),
            np.int32(0),
            np.float32(0.1),
            np.full(n_layers, 0.1, dtype=np.float32),
            np.full(n_layers, 0.3, dtype=np.float32),
            np.full(n_layers, 0.5, dtype=np.float32),
            soil_enthalpy_J_per_m2=np.full(n_layers, 1.0e6, dtype=np.float32),
            solid_heat_capacity_J_per_m2_K=np.full(n_layers, 1.0e6, dtype=np.float32),
            rain_temperature_C=np.float32(10.0),
            new_surface_water_input_m=rain_m,
            rainfall_lookup_table=DEFAULT_TEST_LUT,
            macropore_infiltration_capacity_m_per_s=np.float32(20.0 / 1000.0 / 3600.0),
            karst_bypass_fraction=np.float32(bypass),
            macropore_contact_time_s=np.zeros(1, dtype=np.float32),
            macropore_storage_m=np.full(1, 0.002, dtype=np.float32),
            macropore_capacity_m=np.float32(0.002),
            structural_depth_m=np.float32(2.0),
            structure_reaches_regolith=True,
            dunne_effective_saturation=np.float32(0.0),
            surface_crust_factor=np.float32(0.2),
        )
        return float(result[-1])

    assert run(0.5) == 0.0
    assert run(1.0) > 0.0


def test_bubbling_pressure_clipped_to_fitted_range() -> None:
    """Outside 5-60 % clay and 5-70 % sand the bubbling pressure is that at the edge.

    The Rawls and Brakensiek (1985) equations were fitted on that range; the
    residual water content and pore size index are clipped the same way.
    """
    thetas = np.array([0.40, 0.40], dtype=np.float32)
    very_sandy = get_bubbling_pressure_m_positive(
        clay=np.array([2.0, 5.0], dtype=np.float32),
        sand=np.array([92.0, 70.0], dtype=np.float32),
        thetas=thetas,
    )
    assert very_sandy[0] == very_sandy[1]
    very_clayey = get_bubbling_pressure_m_positive(
        clay=np.array([75.0, 60.0], dtype=np.float32),
        sand=np.array([5.0, 5.0], dtype=np.float32),
        thetas=thetas,
    )
    assert very_clayey[0] == very_clayey[1]
    # Inside the range the result is unchanged and positive
    loam = get_bubbling_pressure_m_positive(
        clay=np.array([20.0], dtype=np.float32),
        sand=np.array([40.0], dtype=np.float32),
        thetas=np.array([0.45], dtype=np.float32),
    )
    assert loam[0] > 0.0


def test_surface_crust_factor_develops_with_rain_on_exposed_soil() -> None:
    """Bare soil crusts towards c as c + (1 - c) exp(-rain / formation rain).

    Rawls form of the crusting adjustment of Risse et al. (1995, Table 5).
    """
    crust_factor = np.float32(0.2)
    formation_rain_m = np.float32(0.05)
    loose = get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), np.float32(0.0))),
        np.float32(0.0),
        crust_factor,
        formation_rain_m,
    )
    assert math.isclose(loose, 1.0, rel_tol=1e-6)
    after_formation_rain = get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), np.float32(0.0))),
        formation_rain_m,
        crust_factor,
        formation_rain_m,
    )
    assert math.isclose(after_formation_rain, 0.2 + 0.8 * math.exp(-1.0), rel_tol=1e-5)
    fully_crusted = get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), np.float32(0.0))),
        np.float32(10.0),
        crust_factor,
        formation_rain_m,
    )
    assert math.isclose(fully_crusted, 0.2, rel_tol=1e-4)


def test_surface_crust_factor_weights_cover_once() -> None:
    """Cover weights exposed and covered soil; a forest floor never crusts."""
    crust_factor = np.float32(0.2)
    formation_rain_m = np.float32(0.05)
    leaf_area_index = np.float32(1.0)
    cover = 1.0 - math.exp(-0.7 * 1.0)
    # Fully crusted exposed soil: the cell factor is the area-weighted mean
    weighted = get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), leaf_area_index)),
        np.float32(10.0),
        crust_factor,
        formation_rain_m,
    )
    assert math.isclose(weighted, 0.2 * (1.0 - cover) + 1.0 * cover, rel_tol=1e-4)
    forest = get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(FOREST), np.float32(0.0))),
        np.float32(10.0),
        crust_factor,
        formation_rain_m,
    )
    assert forest == 1.0


def test_wetted_zone_conductivity_is_harmonic_mean_of_wetted_layers() -> None:
    """Layers behind the wetting front conduct in series (depth-weighted harmonic mean)."""
    from geb.hydrology.landsurface.water import (
        WETTED_ZONE_CONDUCTIVITY_FRACTION,
        get_wetted_zone_conductivity_m_per_s,
    )

    heights = np.array([0.1, 0.2, 0.7], dtype=np.float32)
    ks = np.array([1e-5, 1e-6, 1e-7], dtype=np.float32)
    f = WETTED_ZONE_CONDUCTIVITY_FRACTION
    # no front: surface layer with the crust factor
    assert get_wetted_zone_conductivity_m_per_s(
        np.float32(0.0), heights, ks, np.float32(0.5)
    ) == pytest.approx(f * 1e-5 * 0.5, rel=1e-5)
    # front 0.2 m deep: 0.1 m of layer 0 and 0.1 m of layer 1 in series
    expected = 0.2 / (0.1 / (f * 1e-5) + 0.1 / (f * 1e-6))
    assert get_wetted_zone_conductivity_m_per_s(
        np.float32(0.2), heights, ks, np.float32(1.0)
    ) == pytest.approx(expected, rel=1e-4)
    # larger than the slowest layer it reaches, smaller than the fastest
    k = get_wetted_zone_conductivity_m_per_s(
        np.float32(0.5), heights, ks, np.float32(1.0)
    )
    assert f * 1e-7 < k < f * 1e-5
