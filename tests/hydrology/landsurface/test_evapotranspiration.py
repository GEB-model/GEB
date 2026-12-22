"""Tests for evapotranspiration functions in GEB."""

import math

import numpy as np
import pytest

from geb.hydrology.landsurface.evapotranspiration import (
    calculate_bare_soil_evaporation,
    calculate_transpiration,
    get_critical_soil_moisture_content,
    get_fraction_easily_available_soil_water,
    get_root_mass_ratios,
    get_root_ratios,
    get_soil_evaporation_reduction_coefficient,
    get_transpiration_factor,
)

# Soil layer thicknesses (m); the top two (0.15 m) form the evaporating layer.
SOIL_LAYER_HEIGHT_M = np.array(
    [0.05, 0.10, 0.15, 0.30, 0.40, 1.00, 2.00], dtype=np.float32
)


def test_get_root_ratios() -> None:
    """Test calculation of root ratios for soil layers.

    Verifies that root ratios are correctly calculated based on
    root depth and soil layer heights.
    """
    soil_layer_height_m = np.array([0.1, 0.2, 0.3], dtype=np.float32)

    root_ratios = get_root_ratios(
        root_depth_m=np.float32(0.5), soil_layer_height_m=soil_layer_height_m
    )
    np.testing.assert_almost_equal(
        root_ratios, np.array([1.0, 1.0, 2 / 3], dtype=np.float32)
    )

    root_ratios = get_root_ratios(
        root_depth_m=np.float32(0.2), soil_layer_height_m=soil_layer_height_m
    )
    np.testing.assert_almost_equal(
        root_ratios, np.array([1.0, 0.5, 0.0], dtype=np.float32)
    )

    root_ratios = get_root_ratios(
        root_depth_m=np.float32(0.1), soil_layer_height_m=soil_layer_height_m
    )
    np.testing.assert_almost_equal(
        root_ratios, np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

    root_ratios = get_root_ratios(
        root_depth_m=np.float32(0.05), soil_layer_height_m=soil_layer_height_m
    )
    np.testing.assert_almost_equal(
        root_ratios, np.array([0.5, 0.0, 0.0], dtype=np.float32)
    )


def test_get_root_mass_ratios() -> None:
    """Test calculation of root mass ratios for soil layers.

    Verifies that root mass ratios are correctly calculated
    assuming a triangular root distribution.
    """
    soil_layer_height_m = np.array([1, 1, 1], dtype=np.float32)

    root_depth_m = np.float32(0.5)
    root_ratios = get_root_ratios(
        root_depth_m=root_depth_m, soil_layer_height_m=soil_layer_height_m
    )
    root_mass_ratios = get_root_mass_ratios(
        root_depth_m=root_depth_m,
        root_ratios=root_ratios,
        soil_layer_height_m=soil_layer_height_m,
    )
    assert math.isclose(root_mass_ratios.sum(), 1.0)
    np.testing.assert_almost_equal(
        root_mass_ratios, np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

    root_depth_m = np.float32(1.0)
    root_ratios = get_root_ratios(
        root_depth_m=root_depth_m, soil_layer_height_m=soil_layer_height_m
    )
    root_mass_ratios = get_root_mass_ratios(
        root_depth_m=root_depth_m,
        root_ratios=root_ratios,
        soil_layer_height_m=soil_layer_height_m,
    )
    assert math.isclose(root_mass_ratios.sum(), 1.0)
    np.testing.assert_almost_equal(
        root_mass_ratios, np.array([1.0, 0.0, 0.0], dtype=np.float32)
    )

    root_depth_m = np.float32(2.0)
    root_ratios = get_root_ratios(
        root_depth_m=root_depth_m, soil_layer_height_m=soil_layer_height_m
    )
    root_mass_ratios = get_root_mass_ratios(
        root_depth_m=root_depth_m,
        root_ratios=root_ratios,
        soil_layer_height_m=soil_layer_height_m,
    )
    assert math.isclose(root_mass_ratios.sum(), 1.0)
    np.testing.assert_almost_equal(
        root_mass_ratios, np.array([0.75, 0.25, 0], dtype=np.float32)
    )

    soil_layer_height_m = np.array([0.5, 1, 1], dtype=np.float32)
    root_depth_m = np.float32(2.0)
    root_ratios = get_root_ratios(
        root_depth_m=root_depth_m, soil_layer_height_m=soil_layer_height_m
    )
    root_mass_ratios = get_root_mass_ratios(
        root_depth_m=root_depth_m,
        root_ratios=root_ratios,
        soil_layer_height_m=soil_layer_height_m,
    )
    assert math.isclose(root_mass_ratios.sum(), 1.0)
    np.testing.assert_almost_equal(
        root_mass_ratios, np.array([0.4375, 0.5, 0.0625], dtype=np.float32)
    )


def test_calculate_transpiration_root_weighted_distribution() -> None:
    """Test that transpiration follows the integrated root-mass weighting."""
    from geb.hydrology.landcovers import NON_PADDY_IRRIGATED

    wwp_m = np.full(6, 0.15, dtype=np.float32)
    wfc_m = np.full(6, 0.30, dtype=np.float32)
    wres_m = np.zeros(6, dtype=np.float32)
    soil_layer_height_m = np.full(6, 1.0, dtype=np.float32)
    w_m = np.full(6, 0.30, dtype=np.float32)

    transpiration_m, topwater_m = calculate_transpiration(
        soil_is_frozen=False,
        wwp_m=wwp_m,
        wfc_m=wfc_m,
        wres_m=wres_m,
        soil_layer_height_m=soil_layer_height_m,
        land_use_type=np.int32(NON_PADDY_IRRIGATED),
        root_depth_m=np.float32(2.5),
        crop_group_number=np.float32(5.0),
        potential_transpiration_m=np.float32(0.1),
        daily_reference_evapotranspiration_grass_m=np.float32(0.0),
        w_m=w_m,
        topwater_m=np.float32(0.0),
        minimum_effective_root_depth_m=np.float32(0.1),
    )

    np.testing.assert_allclose(
        np.float32(0.30) - w_m,
        np.array([0.064, 0.032, 0.004, 0.0, 0.0, 0.0], dtype=np.float32),
        atol=1e-6,
    )
    assert math.isclose(transpiration_m, 0.1, rel_tol=1e-6)
    assert topwater_m == 0.0


def test_calculate_transpiration_never_negative_below_residual_water() -> None:
    """A layer whose water content rounded just below the residual gives no water.

    It does not transpire a negative amount (which would add water to it).
    """
    from geb.hydrology.landcovers import NON_PADDY_IRRIGATED

    wwp_m = np.full(6, 0.15, dtype=np.float32)
    wfc_m = np.full(6, 0.30, dtype=np.float32)
    wres_m = np.full(6, 0.05, dtype=np.float32)
    soil_layer_height_m = np.full(6, 1.0, dtype=np.float32)
    w_m = np.full(6, 0.30, dtype=np.float32)
    w_m[0] = np.float32(0.05) - np.float32(1e-4)

    transpiration_m, _ = calculate_transpiration(
        soil_is_frozen=False,
        wwp_m=wwp_m,
        wfc_m=wfc_m,
        wres_m=wres_m,
        soil_layer_height_m=soil_layer_height_m,
        land_use_type=np.int32(NON_PADDY_IRRIGATED),
        root_depth_m=np.float32(2.5),
        crop_group_number=np.float32(5.0),
        potential_transpiration_m=np.float32(0.1),
        daily_reference_evapotranspiration_grass_m=np.float32(0.0),
        w_m=w_m,
        topwater_m=np.float32(0.0),
        minimum_effective_root_depth_m=np.float32(0.1),
    )

    # the dry top layer gives nothing (not a negative amount): all transpired water
    # comes from the wetter layers below it
    assert np.isclose(
        transpiration_m, (np.float32(0.30) - w_m[1:]).sum(), rtol=0.0, atol=1e-6
    )


def test_calculate_transpiration_water_stress_distribution() -> None:
    """Test that integrated transpiration preserves stressed-layer uptake weights."""
    from geb.hydrology.landcovers import NON_PADDY_IRRIGATED

    wwp_m = np.full(6, 0.15, dtype=np.float32)
    wfc_m = np.full(6, 0.30, dtype=np.float32)
    wres_m = np.zeros(6, dtype=np.float32)
    soil_layer_height_m = np.full(6, 1.0, dtype=np.float32)
    w_m = np.full(6, 0.16, dtype=np.float32)
    daily_reference_evapotranspiration_grass_m = np.float32(0.008266666)

    transpiration_m, _ = calculate_transpiration(
        soil_is_frozen=False,
        wwp_m=wwp_m,
        wfc_m=wfc_m,
        wres_m=wres_m,
        soil_layer_height_m=soil_layer_height_m,
        land_use_type=np.int32(NON_PADDY_IRRIGATED),
        root_depth_m=np.float32(2.5),
        crop_group_number=np.float32(5.0),
        potential_transpiration_m=np.float32(0.1),
        daily_reference_evapotranspiration_grass_m=daily_reference_evapotranspiration_grass_m,
        w_m=w_m,
        topwater_m=np.float32(0.0),
        minimum_effective_root_depth_m=np.float32(0.1),
    )

    np.testing.assert_allclose(
        np.float32(0.16) - w_m,
        np.array([0.0085333, 0.0042667, 0.0005333, 0.0, 0.0, 0.0], dtype=np.float32),
        atol=5e-5,
    )
    assert transpiration_m < np.float32(0.1)


def test_get_transpiration_factor() -> None:
    """Test calculation of transpiration factor.

    Verifies that transpiration factor is correctly calculated
    based on soil water content and critical moisture levels.
    """
    critical_soil_moisture_content = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2])
    wwp = np.array([0.15, 0.15, 0.15, 0.15, 0.15, 0.15])  # wilting point
    w = np.array([0.3, 0.2, 0.175, 0.15, 0.1, 0.0])

    transpiration_factor = np.zeros_like(w)
    for i in range(len(w)):
        transpiration_factor[i] = get_transpiration_factor(
            w[i], wwp[i], critical_soil_moisture_content[i]
        )

    np.testing.assert_almost_equal(
        transpiration_factor,
        np.array([1.0, 1.0, 0.5, 0.0, 0.0, 0.0]),
    )


def test_get_fraction_easily_available_soil_water() -> None:
    """Test calculation of fraction of easily available soil water.

    Verifies that the fraction of easily available soil water
    is correctly calculated based on crop group and evapotranspiration.
    """
    potential_evapotranspiratios = (
        np.array([0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]) / 100
    )  # cm/day to m/day
    p5s_test = np.array(
        [
            0.94339623,
            0.82644628,
            0.73529412,
            0.66225166,
            0.60240964,
            0.55248619,
            0.51020408,
            0.47393365,
            0.44247788,
        ]
    )
    p1s_test = np.array(
        [
            0.44339623,
            0.35144628,
            0.28529412,
            0.23725166,
            0.20240964,
            0.17748619,
            0.16020408,
            0.14893365,
            0.14247788,
        ]
    )
    for potential_evapotranspiration, p5_test, p1_test in zip(
        potential_evapotranspiratios, p5s_test, p1s_test, strict=True
    ):
        p5 = get_fraction_easily_available_soil_water(
            crop_group_number=5,
            reference_evapotranspiration_grass_full_day_m=potential_evapotranspiration,
        )

        assert math.isclose(p5, p5_test, rel_tol=1e-6)

        p1 = get_fraction_easily_available_soil_water(
            crop_group_number=1,
            reference_evapotranspiration_grass_full_day_m=potential_evapotranspiration,
        )

        assert math.isclose(p1, p1_test, rel_tol=1e-6)


def test_get_critical_soil_moisture_content() -> None:
    """Test calculation of critical soil moisture content.

    Verifies that critical soil moisture content is correctly
    calculated based on field capacity, wilting point, and p factor.
    """
    test_cases = [
        (0.3, 0.35, 0.15, 0.29),
        (0.7, 0.35, 0.15, 0.21),
        (1.0, 0.35, 0.15, 0.15),
        (0.0, 0.35, 0.15, 0.35),
    ]
    for p, wfc, wwp, expected in test_cases:
        res = get_critical_soil_moisture_content(p=p, wfc_m=wfc, wwp_m=wwp)
        assert np.isclose(res, expected)


def test_calculate_transpiration() -> None:
    """Test the calculate_transpiration function."""
    from geb.hydrology.landcovers import NON_PADDY_IRRIGATED

    # Test data for a single cell
    soil_is_frozen = False
    wwp_cell = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    wfc_cell = np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    wres_cell = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    soil_layer_height_cell = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    land_use_type = NON_PADDY_IRRIGATED
    root_depth = np.float32(0.3)
    crop_map = 0  # Some crop
    crop_group_forest = np.float32(3.0)
    crop_group_grassland_like = np.float32(4.0)
    potential_transpiration = np.float32(0.002)
    daily_reference_evapotranspiration_grass_m = np.float32(0.003)
    frost_index = np.float32(0.0)
    crop_group_number_per_group = np.array([3.0, 4.0, 5.0], dtype=np.float32)
    w_cell = np.array(
        [0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32
    )  # Above field capacity
    topwater = np.float32(0.0)
    minimum_effective_root_depth = np.float32(0.1)

    # Resolve crop group number (logic extracted from landsurface_model.py)
    crop_group_number = np.float32(0.0)
    if land_use_type == 1:  # FOREST
        crop_group_number = crop_group_forest
    elif land_use_type == 2:  # GRASSLAND_LIKE
        crop_group_number = crop_group_grassland_like
    elif crop_map >= 0 and crop_map < len(crop_group_number_per_group):
        crop_group_number = crop_group_number_per_group[crop_map]

    transpiration, topwater_m = calculate_transpiration(
        soil_is_frozen=soil_is_frozen,
        wwp_m=wwp_cell,
        wfc_m=wfc_cell,
        wres_m=wres_cell,
        soil_layer_height_m=soil_layer_height_cell,
        land_use_type=np.int32(land_use_type),
        root_depth_m=root_depth,
        crop_group_number=crop_group_number,
        potential_transpiration_m=potential_transpiration,
        daily_reference_evapotranspiration_grass_m=daily_reference_evapotranspiration_grass_m,
        w_m=w_cell,
        topwater_m=topwater,
        minimum_effective_root_depth_m=minimum_effective_root_depth,
    )

    # Basic checks
    assert isinstance(transpiration, (float, np.float32))
    assert transpiration >= 0
    assert transpiration <= potential_transpiration


def test_calculate_bare_soil_evaporation() -> None:
    """Test the calculate_bare_soil_evaporation function."""
    from geb.hydrology.landcovers import NON_PADDY_IRRIGATED

    # Test data for a single cell
    soil_is_frozen = False
    land_use_type = NON_PADDY_IRRIGATED
    potential_direct_evaporation = np.float32(0.001)
    open_water_evaporation = np.float32(0.0)
    w_cell = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    wres_cell = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    wfc_cell = np.array([0.3, 0.3, 0.3, 0.3, 0.3, 0.3], dtype=np.float32)
    wwp_cell = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)

    evaporation = calculate_bare_soil_evaporation(
        soil_is_frozen=soil_is_frozen,
        land_use_type=land_use_type,
        potential_direct_evaporation_m=potential_direct_evaporation,
        energy_limited_soil_evaporation_m=potential_direct_evaporation,
        open_water_evaporation_m=open_water_evaporation,
        w_m=w_cell,
        wres_m=wres_cell,
        wfc_m=wfc_cell,
        wwp_m=wwp_cell,
        soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
        ws_top_m=np.float32(0.0225),
        bubbling_pressure_top_m_positive=np.float32(0.2),
        lambda_top=np.float32(0.25),
        wind_10m_m_per_s=np.float32(3.0),
        tas_K=np.float32(288.0),
        leaf_area_index=np.float32(0.0),
    )

    # Basic checks
    assert isinstance(evaporation, (float, np.float32))
    assert evaporation >= 0
    assert evaporation <= potential_direct_evaporation

    # Test with frozen soil - should return 0
    evaporation_frozen = calculate_bare_soil_evaporation(
        soil_is_frozen=True,
        land_use_type=land_use_type,
        potential_direct_evaporation_m=potential_direct_evaporation,
        energy_limited_soil_evaporation_m=potential_direct_evaporation,
        open_water_evaporation_m=open_water_evaporation,
        w_m=w_cell,
        wres_m=wres_cell,
        wfc_m=wfc_cell,
        wwp_m=wwp_cell,
        soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
        ws_top_m=np.float32(0.0225),
        bubbling_pressure_top_m_positive=np.float32(0.2),
        lambda_top=np.float32(0.25),
        wind_10m_m_per_s=np.float32(3.0),
        tas_K=np.float32(288.0),
        leaf_area_index=np.float32(0.0),
    )
    assert evaporation_frozen == 0.0


def test_get_soil_evaporation_reduction_coefficient() -> None:
    """FAO-56 Kr: 1 in stage 1, linear in stage 2, 0 when TEW is depleted."""
    # 0.10 m layer, the reference depth of FAO-56 Table 19: REW = 0.44 TEW
    wfc, wwp, depth = 0.03, 0.01, 0.10
    tew = wfc - 0.5 * wwp  # 0.025
    rew = 0.44 * tew  # 0.011
    assert get_soil_evaporation_reduction_coefficient(0.035, wfc, wwp, depth) == 1.0
    assert (
        get_soil_evaporation_reduction_coefficient(wfc - rew + 1e-5, wfc, wwp, depth)
        == 1.0
    )
    halfway = wfc - (rew + tew) / 2
    assert get_soil_evaporation_reduction_coefficient(
        halfway, wfc, wwp, depth
    ) == pytest.approx(0.5, abs=1e-3)
    assert get_soil_evaporation_reduction_coefficient(0.5 * wwp, wfc, wwp, depth) == 0.0


def test_readily_evaporable_water_is_a_depth() -> None:
    """REW does not grow with the depth of the evaporating layer (FAO-56: 5-12 mm).

    A loam with thetaFC = 0.25 and thetaWP = 0.12 (FAO-56 Table 19 midpoints) has
    TEW = 19 mm per 0.10 m and REW = 0.44 * 19 = 8.4 mm, also for a 0.15 m layer.
    """
    theta_fc, theta_wp = 0.25, 0.12
    for depth in (0.10, 0.15):
        wfc, wwp = theta_fc * depth, theta_wp * depth
        rew = 0.44 * (theta_fc - 0.5 * theta_wp) * 0.10
        assert rew == pytest.approx(0.00836)
        assert (
            get_soil_evaporation_reduction_coefficient(
                wfc - rew + 1e-5, wfc, wwp, depth
            )
            == 1.0
        )
        assert (
            get_soil_evaporation_reduction_coefficient(
                wfc - rew - 1e-4, wfc, wwp, depth
            )
            < 1.0
        )


def test_bare_soil_evaporation_exposed_soil_limit_after_drying() -> None:
    """FAO-56 eq. 71: Ke = min(Kr (Kc_max - Kcb), few Kc_max).

    Under a canopy the exposed-soil limit few Kc_max is below Kc_max - Kcb. A drying
    surface (Kr < 1) then still evaporates at the exposed-soil limit as long as
    Kr (Kc_max - Kcb) >= few Kc_max.
    """
    from geb.hydrology.landcovers import GRASSLAND_LIKE

    wfc = np.array([0.015, 0.03, 0.045, 0.09, 0.12, 0.3, 0.6], dtype=np.float32)
    wwp = wfc / np.float32(3.0)
    wres = np.full(7, 0.002, dtype=np.float32)
    tew = (wfc[0] + wfc[1]) - 0.5 * (wwp[0] + wwp[1])
    rew = 0.44 * tew * 0.10 / 0.15
    # depletion halfway between REW and TEW: Kr = 0.5
    depletion = (rew + tew) / 2

    def evaporate(ratio: float) -> float:
        w = wfc.copy()
        w[0] -= depletion
        return float(
            calculate_bare_soil_evaporation(
                soil_is_frozen=False,
                land_use_type=GRASSLAND_LIKE,
                potential_direct_evaporation_m=np.float32(0.0002),
                energy_limited_soil_evaporation_m=np.float32(0.0002 * ratio),
                open_water_evaporation_m=np.float32(0.0),
                w_m=w,
                wres_m=wres,
                wfc_m=wfc,
                wwp_m=wwp,
                soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
                ws_top_m=np.float32(0.0225),
                bubbling_pressure_top_m_positive=np.float32(0.2),
                lambda_top=np.float32(0.25),
                wind_10m_m_per_s=np.float32(3.0),
                tas_K=np.float32(288.0),
                leaf_area_index=np.float32(0.0),
            )
        )

    # in stage 2 the dry surface layer takes the place of Kr in eq. 71
    from geb.hydrology.landsurface.evapotranspiration import (
        get_dry_surface_layer_factor,
    )

    factor = float(
        get_dry_surface_layer_factor(
            stage_two_fraction=np.float32(0.5),
            ws_top_m=np.float32(0.0225),
            wres_top_m=wres[0],
            layer_height_m=np.float32(SOIL_LAYER_HEIGHT_M[0]),
            bubbling_pressure_m_positive=np.float32(0.2),
            lambda_pore_size_distribution=np.float32(0.25),
            wind_10m_m_per_s=np.float32(3.0),
            tas_K=np.float32(288.0),
            leaf_area_index=np.float32(0.0),
        )
    )
    assert evaporate(1.0) == pytest.approx(factor * 0.0002, rel=2e-2)
    assert evaporate(3.0) == pytest.approx(min(3.0 * factor, 1.0) * 0.0002, rel=2e-2)


def test_bare_soil_evaporation_wet_soil_at_full_rate() -> None:
    """At field capacity the surface evaporates at the potential rate (stage 1)."""
    from geb.hydrology.landcovers import GRASSLAND_LIKE

    w = np.full(7, 0.3, dtype=np.float32)
    evaporation = calculate_bare_soil_evaporation(
        soil_is_frozen=False,
        land_use_type=GRASSLAND_LIKE,
        potential_direct_evaporation_m=np.float32(0.0002),
        energy_limited_soil_evaporation_m=np.float32(0.0002),
        open_water_evaporation_m=np.float32(0.0),
        w_m=w,
        wres_m=np.full(7, 0.02, dtype=np.float32),
        wfc_m=np.full(7, 0.3, dtype=np.float32),
        wwp_m=np.full(7, 0.1, dtype=np.float32),
        soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
        ws_top_m=np.float32(0.0225),
        bubbling_pressure_top_m_positive=np.float32(0.2),
        lambda_top=np.float32(0.25),
        wind_10m_m_per_s=np.float32(3.0),
        tas_K=np.float32(288.0),
        leaf_area_index=np.float32(0.0),
    )
    assert evaporation == pytest.approx(0.0002)
    assert w[0] == pytest.approx(0.3 - 0.0002)


def test_get_fraction_easily_available_soil_water_edge_cases() -> None:
    """Test edge cases for get_fraction_easily_available_soil_water."""
    # Very low ET should give high p values
    p_low = get_fraction_easily_available_soil_water(
        crop_group_number=5, reference_evapotranspiration_grass_full_day_m=0.00001
    )
    assert p_low > 0.9  # Should be close to 1

    # Very high ET should give low p values
    p_high = get_fraction_easily_available_soil_water(
        crop_group_number=5, reference_evapotranspiration_grass_full_day_m=0.1
    )
    assert p_high < 0.1  # Should be close to 0

    # Test crop group 1 and 2 special cases
    et_test = 0.001
    p1 = get_fraction_easily_available_soil_water(
        crop_group_number=1,
        reference_evapotranspiration_grass_full_day_m=et_test,
    )
    p2 = get_fraction_easily_available_soil_water(
        crop_group_number=2,
        reference_evapotranspiration_grass_full_day_m=et_test,
    )
    p3 = get_fraction_easily_available_soil_water(
        crop_group_number=3,
        reference_evapotranspiration_grass_full_day_m=et_test,
    )

    # Crop groups 1 and 2 should have different behavior due to correction
    assert p1 != p3 or p2 != p3  # At least one should be different


def test_calculate_transpiration_frozen_soil() -> None:
    """Test calculate_transpiration with frozen soil."""
    wwp = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    wfc = np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    wres = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    soil_layer_height = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)

    # Resolve crop group number
    crop_group_forest = np.float32(3.0)
    crop_group_grassland_like = np.float32(3.0)
    crop_group_number_per_group = np.array([3.0, 4.0, 5.0], dtype=np.float32)
    land_use_type = 1
    crop_map = 0
    crop_group_number = np.float32(0.0)
    if land_use_type == 1:  # FOREST
        crop_group_number = crop_group_forest
    elif land_use_type == 2:  # GRASSLAND_LIKE
        crop_group_number = crop_group_grassland_like
    elif crop_map >= 0 and crop_map < len(crop_group_number_per_group):
        crop_group_number = crop_group_number_per_group[crop_map]

    transpiration_frozen, topwater_m = calculate_transpiration(
        soil_is_frozen=True,  # Frozen soil
        wwp_m=wwp,
        wfc_m=wfc,
        wres_m=wres,
        soil_layer_height_m=soil_layer_height,
        land_use_type=np.int32(land_use_type),
        root_depth_m=np.float32(0.3),
        crop_group_number=crop_group_number,
        potential_transpiration_m=np.float32(0.002),
        daily_reference_evapotranspiration_grass_m=np.float32(0.003),
        w_m=w.copy(),
        topwater_m=np.float32(0.0),
        minimum_effective_root_depth_m=np.float32(0.1),
    )

    assert transpiration_frozen == 0.0


def test_calculate_transpiration_paddy_irrigation() -> None:
    """Test calculate_transpiration with paddy irrigation."""
    from geb.hydrology.landcovers import PADDY_IRRIGATED

    wwp = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    wfc = np.array([0.25, 0.25, 0.25, 0.25, 0.25, 0.25], dtype=np.float32)
    wres = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    soil_layer_height = np.array([0.1, 0.1, 0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)

    # Resolve crop group number
    crop_group_forest = np.float32(3.0)
    crop_group_grassland_like = np.float32(3.0)
    crop_group_number_per_group = np.array([3.0, 4.0, 5.0], dtype=np.float32)
    crop_map = 0
    crop_group_number = np.float32(0.0)
    # PADDY_IRRIGATED is a unique land_use_type, but we still need its crop group
    if PADDY_IRRIGATED == 1:  # FOREST
        crop_group_number = crop_group_forest
    elif PADDY_IRRIGATED == 2:  # GRASSLAND_LIKE
        crop_group_number = crop_group_grassland_like
    elif crop_map >= 0 and crop_map < len(crop_group_number_per_group):
        crop_group_number = crop_group_number_per_group[crop_map]

    # Test with topwater available
    transpiration_paddy, topwater_m = calculate_transpiration(
        soil_is_frozen=False,
        wwp_m=wwp,
        wfc_m=wfc,
        wres_m=wres,
        soil_layer_height_m=soil_layer_height,
        land_use_type=np.int32(PADDY_IRRIGATED),
        root_depth_m=np.float32(0.3),
        crop_group_number=crop_group_number,
        potential_transpiration_m=np.float32(0.002),
        daily_reference_evapotranspiration_grass_m=np.float32(0.003),
        w_m=w.copy(),
        topwater_m=np.float32(0.005),  # Topwater available
        minimum_effective_root_depth_m=np.float32(0.1),
    )

    # Should use topwater first
    assert transpiration_paddy > 0.0


def test_calculate_bare_soil_evaporation_paddy() -> None:
    """Test calculate_bare_soil_evaporation with paddy irrigation."""
    from geb.hydrology.landcovers import PADDY_IRRIGATED

    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    wres = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    ws = np.array([0.4, 0.4, 0.4, 0.4, 0.4, 0.4], dtype=np.float32)
    unsaturated_hydraulic_conductivity = np.float32(0.001)

    evaporation_paddy = calculate_bare_soil_evaporation(
        soil_is_frozen=False,
        land_use_type=PADDY_IRRIGATED,
        potential_direct_evaporation_m=0.001,
        energy_limited_soil_evaporation_m=0.001,
        open_water_evaporation_m=0.0,
        w_m=w,
        wres_m=wres,
        wfc_m=ws * 0.75,
        wwp_m=wres * 2.0,
        soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
        ws_top_m=np.float32(0.0225),
        bubbling_pressure_top_m_positive=np.float32(0.2),
        lambda_top=np.float32(0.25),
        wind_10m_m_per_s=np.float32(3.0),
        tas_K=np.float32(288.0),
        leaf_area_index=np.float32(0.0),
    )

    # Should be 0 for paddy irrigation
    assert evaporation_paddy == 0.0


def test_calculate_bare_soil_evaporation_open_water() -> None:
    """Test calculate_bare_soil_evaporation with open water evaporation."""
    from geb.hydrology.landcovers import NON_PADDY_IRRIGATED

    w = np.array([0.2, 0.2, 0.2, 0.2, 0.2, 0.2], dtype=np.float32)
    wres = np.array([0.05, 0.05, 0.05, 0.05, 0.05, 0.05], dtype=np.float32)
    ws = np.array([0.4, 0.4, 0.4, 0.4, 0.4, 0.4], dtype=np.float32)
    unsaturated_hydraulic_conductivity = np.float32(0.001)

    # Test with open water evaporation reducing bare soil evaporation
    evaporation_with_open_water = calculate_bare_soil_evaporation(
        soil_is_frozen=False,
        land_use_type=NON_PADDY_IRRIGATED,
        potential_direct_evaporation_m=0.001,
        energy_limited_soil_evaporation_m=0.001,
        open_water_evaporation_m=0.0005,  # Half of potential
        w_m=w,
        wres_m=wres,
        wfc_m=ws * 0.75,
        wwp_m=wres * 2.0,
        soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
        ws_top_m=ws[0],  # above the residual content of the top layer
        bubbling_pressure_top_m_positive=np.float32(0.2),
        lambda_top=np.float32(0.25),
        wind_10m_m_per_s=np.float32(3.0),
        tas_K=np.float32(288.0),
        leaf_area_index=np.float32(0.0),
    )

    evaporation_no_open_water = calculate_bare_soil_evaporation(
        soil_is_frozen=False,
        land_use_type=NON_PADDY_IRRIGATED,
        potential_direct_evaporation_m=0.001,
        energy_limited_soil_evaporation_m=0.001,
        open_water_evaporation_m=0.0,
        w_m=w,
        wres_m=wres,
        wfc_m=ws * 0.75,
        wwp_m=wres * 2.0,
        soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
        ws_top_m=ws[0],  # above the residual content of the top layer
        bubbling_pressure_top_m_positive=np.float32(0.2),
        lambda_top=np.float32(0.25),
        wind_10m_m_per_s=np.float32(3.0),
        tas_K=np.float32(288.0),
        leaf_area_index=np.float32(0.0),
    )

    # Should be less with open water evaporation
    assert evaporation_with_open_water < evaporation_no_open_water


def test_get_transpiration_factor_edge_cases() -> None:
    """Test get_transpiration_factor with edge cases."""
    # Test when denominator is zero
    factor1 = get_transpiration_factor(0.1, 0.1, 0.1)  # w = wwp = wcrit
    assert factor1 == 0.0  # No available water

    factor2 = get_transpiration_factor(0.2, 0.1, 0.1)  # w > wwp, but wwp = wcrit
    assert factor2 == 1.0  # All water available

    # Test normal cases
    factor3 = get_transpiration_factor(0.15, 0.1, 0.2)  # w between wwp and wcrit
    assert 0.0 <= factor3 <= 1.0

    # Test bounds
    factor4 = get_transpiration_factor(0.05, 0.1, 0.2)  # w < wwp
    assert factor4 == 0.0

    factor5 = get_transpiration_factor(0.25, 0.1, 0.2)  # w > wcrit
    assert factor5 == 1.0


def test_bare_soil_evaporation_uses_fao_surface_layer() -> None:
    """Stage 2 is set by the 0-15 cm surface layer; the dry layer limits but does not stop it."""
    from geb.hydrology.landcovers import GRASSLAND_LIKE

    wres = np.full(7, 0.002, dtype=np.float32)
    wfc = np.array([0.015, 0.03, 0.045, 0.09, 0.12, 0.3, 0.6], dtype=np.float32)
    wwp = wfc / np.float32(3.0)
    w = wfc.copy()
    w[0] = np.float32(0.5) * wwp[0] + np.float32(0.00005)  # top 5 cm nearly air dry
    evaporation = calculate_bare_soil_evaporation(
        soil_is_frozen=False,
        land_use_type=GRASSLAND_LIKE,
        potential_direct_evaporation_m=np.float32(0.0002),
        energy_limited_soil_evaporation_m=np.float32(0.0002),
        open_water_evaporation_m=np.float32(0.0),
        w_m=w,
        wres_m=wres,
        wfc_m=wfc,
        wwp_m=wwp,
        soil_layer_height_m=SOIL_LAYER_HEIGHT_M,
        ws_top_m=np.float32(0.0225),
        bubbling_pressure_top_m_positive=np.float32(0.2),
        lambda_top=np.float32(0.25),
        wind_10m_m_per_s=np.float32(3.0),
        tas_K=np.float32(288.0),
        leaf_area_index=np.float32(0.0),
    )
    # the 10 cm below is at field capacity: still evaporating, partly from layer 2
    # stage 2 of the 0-15 cm layer: limited by the dry surface layer, but it still
    # draws on the moist layer below the dry top
    assert np.float32(0.0) < evaporation < np.float32(0.0002)
    assert w[1] < wfc[1]
    assert w[0] >= np.float32(0.5) * wwp[0] - 1e-7


def test_dry_surface_layer_factor() -> None:
    """No reduction in stage 1; a thicker dry layer reduces more; a canopy less."""
    from geb.hydrology.landsurface.evapotranspiration import (
        get_dry_surface_layer_factor,
    )

    h = np.float32(0.05)

    def factor(stage_two: float, wind: float = 3.0, lai: float = 0.0) -> float:
        return float(
            get_dry_surface_layer_factor(
                stage_two_fraction=np.float32(stage_two),
                ws_top_m=np.float32(0.45) * h,
                wres_top_m=np.float32(0.03) * h,
                layer_height_m=h,
                bubbling_pressure_m_positive=np.float32(0.15),
                lambda_pore_size_distribution=np.float32(0.25),
                wind_10m_m_per_s=np.float32(wind),
                tas_K=np.float32(288.0),
                leaf_area_index=np.float32(lai),
            )
        )

    assert factor(0.0) == 1.0
    values = [factor(x) for x in (0.1, 0.3, 0.6, 1.0)]
    assert all(0.0 < v < 1.0 for v in values)
    assert all(b < a for a, b in zip(values, values[1:]))
    assert factor(0.3, wind=8.0) < factor(0.3, wind=2.0)
    assert factor(0.3, lai=4.0) > factor(0.3, lai=0.0)
