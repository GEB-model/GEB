"""Tests for snow model functions in GEB."""

import math

import matplotlib.pyplot as plt
import numpy as np

from geb.hydrology.landsurface.constants import (
    KELVIN_OFFSET,
    LATENT_HEAT_FUSION_J_PER_KG,
    LATENT_HEAT_SUBLIMATION_J_PER_KG,
    MAX_SNOW_DENSITY_KG_PER_M3,
    RHO_WATER_KG_PER_M3,
    SNOW_EMISSIVITY,
    SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K,
    SPECIFIC_HEAT_CAPACITY_WATER_J_PER_KG_K,
    STEFAN_BOLTZMANN_W_PER_M2_K4,
)
from geb.hydrology.landsurface.energy import (
    calculate_sensible_heat_flux,
    calculate_snow_net_radiation_flux,
    get_snow_cover_fraction,
)
from geb.hydrology.landsurface.snow_glaciers import (
    FRESH_SNOW_DENSITY_KG_PER_M3,
    MAX_TOP_LAYER_SWE_M,
    add_snowfall_to_top_layer,
    apply_precipitation_compaction_and_top_layer_transfer,
    calculate_latent_heat_flux_and_sublimation,
    calculate_runoff,
    calculate_snow_metamorphism_compaction_rate_per_s,
    calculate_snow_overburden_compaction_rate_per_s,
    compact_snow_density,
    discriminate_precipitation,
    get_snow_enthalpy_from_temperature,
    get_snow_temperature_from_enthalpy,
    handle_refreezing,
    melt_snow_from_enthalpy,
    mix_snow_properties,
    promote_snow_to_top_layer,
    split_snow_enthalpy,
    update_snow_mass_and_phase,
)
from tests.testconfig import output_folder

output_folder_snow = output_folder / "snow_glaciers"
output_folder_snow.mkdir(exist_ok=True)


def _snow_enthalpy(
    snow_water_equivalent_m: np.float64,
    snow_temperature_C: np.float32,
) -> np.float32:
    """Convert a diagnostic snow temperature to snow enthalpy.

    Args:
        snow_water_equivalent_m: Snow water equivalent (m).
        snow_temperature_C: Snow temperature (°C).

    Returns:
        Snow enthalpy (J/m²).
    """
    return get_snow_enthalpy_from_temperature(
        snow_water_equivalent_m=snow_water_equivalent_m,
        snow_temperature_C=snow_temperature_C,
    )


def test_discriminate_precipitation_threshold() -> None:
    """Snow fraction follows Jennings et al. (2018): mixed phase around 0-2 degC."""
    precipitation = np.float32(0.005)

    def snow_fraction(temperature_C: float, relative_humidity_percent: float) -> float:
        snowfall, rainfall = discriminate_precipitation(
            precipitation,
            np.float32(temperature_C),
            np.float32(relative_humidity_percent),
        )
        assert math.isclose(snowfall + rainfall, 0.005, rel_tol=1e-5)
        return float(snowfall / precipitation)

    assert snow_fraction(-5.0, 100.0) > 0.99
    assert snow_fraction(5.0, 100.0) < 0.01
    # saturated air: about three quarters snow at 0 degC, half at about 0.7 degC
    assert 0.70 < snow_fraction(0.0, 100.0) < 0.78
    assert 0.45 < snow_fraction(0.7, 100.0) < 0.55
    # drier air keeps more snow at the same temperature
    assert snow_fraction(1.0, 70.0) > snow_fraction(1.0, 100.0)
    # monotone in temperature
    fractions = [snow_fraction(t, 90.0) for t in np.arange(-3.0, 4.0, 0.5)]
    assert all(a >= b for a, b in zip(fractions, fractions[1:]))


def test_calculate_snow_metamorphism_compaction_rate_per_s() -> None:
    """Metamorphism rate should decrease with lower temperature and higher density."""
    # Base case: -5C, 100 kg/m3
    rate_cold = calculate_snow_metamorphism_compaction_rate_per_s(
        np.float32(100.0), np.float32(-5.0)
    )
    # Warmer case: -1C, 100 kg/m3 (should be higher)
    rate_warm = calculate_snow_metamorphism_compaction_rate_per_s(
        np.float32(100.0), np.float32(-1.0)
    )
    assert rate_warm > rate_cold

    # Denser case: -5C, 200 kg/m3 (should be lower)
    rate_dense = calculate_snow_metamorphism_compaction_rate_per_s(
        np.float32(200.0), np.float32(-5.0)
    )
    assert rate_dense < rate_cold


def test_calculate_snow_overburden_compaction_rate_per_s() -> None:
    """Overburden rate should increase with pressure and decrease with density/lower temp."""
    # Base case: -5C, 200 kg/m3, 1000 Pa
    rate_base = calculate_snow_overburden_compaction_rate_per_s(
        np.float32(200.0), np.float32(-5.0), np.float32(1000.0)
    )
    # Higher pressure: 2000 Pa (should be higher)
    rate_high_p = calculate_snow_overburden_compaction_rate_per_s(
        np.float32(200.0), np.float32(-5.0), np.float32(2000.0)
    )
    assert rate_high_p > rate_base

    # Denser case: 300 kg/m3 (should be lower due to higher viscosity)
    rate_dense = calculate_snow_overburden_compaction_rate_per_s(
        np.float32(300.0), np.float32(-5.0), np.float32(1000.0)
    )
    assert rate_dense < rate_base


def test_plot_snow_compaction_processes() -> None:
    """Generate plots of metamorphism and overburden compaction rates."""
    densities = np.linspace(50, 450, 50).astype(np.float32)
    temperatures = np.array([-10.0, -5.0, -1.0, 0.0], dtype=np.float32)
    pressures = np.array([500.0, 2000.0, 5000.0], dtype=np.float32)

    # Plot metamorphism.
    plt.figure(figsize=(10, 6))
    for t in temperatures:
        rates = [
            calculate_snow_metamorphism_compaction_rate_per_s(d, t) * 3600
            for d in densities
        ]
        plt.plot(densities, rates, label=f"T = {t}°C")
    plt.xlabel("Snow Density (kg/m³)")
    plt.ylabel("Compaction Rate (1/h)")
    plt.title("Snow Metamorphism Compaction Rate")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_folder_snow / "snow_metamorphism_compaction.png")
    plt.close()

    # Plot overburden.
    plt.figure(figsize=(10, 6))
    for p in pressures:
        for t in [-5.0]:  # Fix temperature to show pressure effect
            rates = [
                calculate_snow_overburden_compaction_rate_per_s(d, np.float32(t), p)
                * 3600
                for d in densities
            ]
            plt.plot(densities, rates, label=f"P = {p} Pa, T = {t}°C")
    plt.xlabel("Snow Density (kg/m³)")
    plt.ylabel("Compaction Rate (1/h)")
    plt.title("Snow Overburden Compaction Rate")
    plt.legend()
    plt.grid(True)
    plt.savefig(output_folder_snow / "snow_overburden_compaction.png")
    plt.close()


def test_snow_enthalpy_temperature_roundtrip() -> None:
    """Snow enthalpy should diagnose back to the original subfreezing temperature."""
    swe_m = np.float64(0.12)
    temperature_C = np.float32(-4.0)

    enthalpy_J_per_m2 = get_snow_enthalpy_from_temperature(swe_m, temperature_C)
    diagnosed_temperature_C = get_snow_temperature_from_enthalpy(
        swe_m, enthalpy_J_per_m2
    )

    assert math.isclose(diagnosed_temperature_C, temperature_C, abs_tol=1e-6)
    assert get_snow_enthalpy_from_temperature(np.float64(0.0), temperature_C) == 0.0
    assert get_snow_temperature_from_enthalpy(np.float64(0.0), enthalpy_J_per_m2) == 0.0


def test_add_snowfall_to_top_layer_adds_mass_and_cold_content() -> None:
    """Snowfall should add frozen mass and matching cold content."""
    initial_swe_m = np.float64(0.04)
    initial_enthalpy_J_per_m2 = _snow_enthalpy(initial_swe_m, np.float32(-2.0))

    updated_swe_m, updated_enthalpy_J_per_m2 = add_snowfall_to_top_layer(
        snow_water_equivalent_m=initial_swe_m,
        snow_enthalpy_J_per_m2=initial_enthalpy_J_per_m2,
        snowfall_m_per_hour=np.float32(0.01),
        air_temperature_C=np.float32(-5.0),
    )

    assert math.isclose(updated_swe_m, 0.05, abs_tol=1e-9)
    expected_added_enthalpy = _snow_enthalpy(np.float64(0.01), np.float32(-5.0))
    assert math.isclose(
        updated_enthalpy_J_per_m2,
        initial_enthalpy_J_per_m2 + expected_added_enthalpy,
        rel_tol=0,
        abs_tol=1e-3,
    )


def test_split_snow_enthalpy_preserves_temperature() -> None:
    """Enthalpy splitting should preserve bulk snow temperature."""
    initial_swe_m = np.float64(0.10)
    initial_enthalpy_J_per_m2 = _snow_enthalpy(initial_swe_m, np.float32(-3.0))

    remaining_enthalpy_J_per_m2, transferred_enthalpy_J_per_m2 = split_snow_enthalpy(
        snow_water_equivalent_m=initial_swe_m,
        snow_enthalpy_J_per_m2=initial_enthalpy_J_per_m2,
        transferred_snow_water_equivalent_m=np.float64(0.025),
    )
    assert math.isclose(
        remaining_enthalpy_J_per_m2 + transferred_enthalpy_J_per_m2,
        initial_enthalpy_J_per_m2,
        rel_tol=1e-7,
    )
    assert math.isclose(
        get_snow_temperature_from_enthalpy(
            np.float64(0.075), remaining_enthalpy_J_per_m2
        ),
        -3.0,
        abs_tol=1e-6,
    )
    assert math.isclose(
        get_snow_temperature_from_enthalpy(
            np.float64(0.025), transferred_enthalpy_J_per_m2
        ),
        -3.0,
        abs_tol=1e-6,
    )


def test_promote_snow_to_top_layer_promotes_bottom_layer_upward() -> None:
    """If the top layer is empty, the bottom layer should be promoted upward."""
    promoted = promote_snow_to_top_layer(
        swe_top_m=np.float64(0.0),
        liquid_water_top_m=np.float64(0.001),
        enthalpy_top_J_per_m2=np.float32(0.0),
        density_top_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        swe_bottom_m=np.float64(0.03),
        liquid_water_bottom_m=np.float64(0.002),
        enthalpy_bottom_J_per_m2=_snow_enthalpy(np.float64(0.03), np.float32(-1.0)),
        density_bottom_kg_per_m3=np.float32(250.0),
    )

    assert math.isclose(promoted[0], 0.03, abs_tol=1e-9)
    assert math.isclose(promoted[1], 0.003, abs_tol=1e-9)
    assert promoted[3] == np.float32(250.0)
    assert promoted[4] == np.float64(0.0)


def test_apply_precipitation_compaction_and_top_layer_transfer() -> None:
    """The pre-solver snow update should partition precipitation and move excess top snow down."""
    (
        rainfall_m_per_hour,
        snowfall_m_per_hour,
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    ) = apply_precipitation_compaction_and_top_layer_transfer(
        pr_kg_per_m2_per_s=np.float32(0.002),
        air_temperature_C=np.float32(-3.0),
        relative_humidity_percent=np.float32(90.0),
        swe_top_m=np.float64(0.049),
        liquid_water_top_m=np.float64(0.0),
        enthalpy_top_J_per_m2=_snow_enthalpy(np.float64(0.049), np.float32(-2.0)),
        density_top_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        swe_bottom_m=np.float64(0.02),
        liquid_water_bottom_m=np.float64(0.0),
        enthalpy_bottom_J_per_m2=_snow_enthalpy(np.float64(0.02), np.float32(-4.0)),
        density_bottom_kg_per_m3=np.float32(300.0),
    )

    # at -3 degC almost all precipitation is snow (Jennings et al., 2018)
    assert rainfall_m_per_hour < 0.005 * 0.0072
    assert math.isclose(rainfall_m_per_hour + snowfall_m_per_hour, 0.0072, rel_tol=1e-5)
    assert math.isclose(swe_top_m, float(MAX_TOP_LAYER_SWE_M), abs_tol=1e-9)
    assert swe_bottom_m > np.float64(0.02)
    assert liquid_water_top_m == np.float64(0.0)
    assert liquid_water_bottom_m == np.float64(0.0)
    assert density_top_kg_per_m3 > FRESH_SNOW_DENSITY_KG_PER_M3
    assert np.float32(200.0) < density_bottom_kg_per_m3 < np.float32(300.0)
    assert enthalpy_top_J_per_m2 < np.float32(0.0)
    assert enthalpy_bottom_J_per_m2 < np.float32(0.0)


def test_melt_snow_from_enthalpy_is_limited_by_available_snow() -> None:
    """Positive enthalpy should melt snow but never exceed available SWE."""
    enthalpy_for_2_cm_melt = np.float32(
        0.02 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG
    )
    melt_m, updated_swe_m, updated_enthalpy_J_per_m2 = melt_snow_from_enthalpy(
        snow_water_equivalent_m=np.float64(0.05),
        snow_enthalpy_J_per_m2=enthalpy_for_2_cm_melt,
    )

    assert math.isclose(melt_m, 0.02, abs_tol=1e-6)
    assert math.isclose(updated_swe_m, 0.03, abs_tol=1e-9)
    assert updated_enthalpy_J_per_m2 == np.float32(0.0)

    melt_all_m, updated_swe_all_m, _ = melt_snow_from_enthalpy(
        snow_water_equivalent_m=np.float64(0.01),
        snow_enthalpy_J_per_m2=np.float32(
            0.05 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG
        ),
    )
    assert math.isclose(melt_all_m, 0.01, abs_tol=1e-6)
    assert math.isclose(updated_swe_all_m, 0.0, abs_tol=1e-9)


def test_handle_refreezing_uses_cold_content_and_liquid_limits() -> None:
    """Refreezing should be limited by both cold content and available liquid water."""
    snow_enthalpy_J_per_m2 = _snow_enthalpy(np.float64(0.1), np.float32(-5.0))
    (
        refreezing_m_per_hour,
        updated_swe_m,
        updated_liquid_m,
        updated_enthalpy_J_per_m2,
    ) = handle_refreezing(
        snow_enthalpy_J_per_m2=snow_enthalpy_J_per_m2,
        liquid_water_in_snow_m=np.float64(0.002),
        snow_water_equivalent_m=np.float64(0.1),
        activate_layer_thickness_m=np.float32(0.2),
    )

    assert refreezing_m_per_hour > np.float32(0.0)
    assert updated_swe_m > np.float64(0.1)
    assert updated_liquid_m < np.float64(0.002)
    assert updated_enthalpy_J_per_m2 > snow_enthalpy_J_per_m2


def test_handle_refreezing_leaves_exactly_zero_enthalpy_in_wet_snow() -> None:
    """Refreezing that uses up the cold content must leave an enthalpy of exactly 0.

    Liquid water is left, so the snow is at 0 °C. The energy solver tells wet snow at
    the melting point (enthalpy 0) from dry snow below 0 °C (enthalpy < 0) by this
    sign, so a rounding residue is not allowed, whatever the cold content.
    """
    random_generator = np.random.default_rng(42)
    for _ in range(2000):
        snow_water_equivalent_m = np.float64(random_generator.uniform(1e-4, 0.2))
        snow_enthalpy_J_per_m2 = _snow_enthalpy(
            snow_water_equivalent_m, np.float32(random_generator.uniform(-3.0, -0.01))
        )
        liquid_water_m = np.float64(0.009)
        (
            refreezing_m_per_hour,
            updated_swe_m,
            updated_liquid_m,
            updated_enthalpy_J_per_m2,
        ) = handle_refreezing(
            snow_enthalpy_J_per_m2=snow_enthalpy_J_per_m2,
            liquid_water_in_snow_m=liquid_water_m,
            snow_water_equivalent_m=snow_water_equivalent_m,
            activate_layer_thickness_m=np.float32(0.2),
        )
        assert updated_liquid_m > 0.0
        assert updated_enthalpy_J_per_m2 == np.float32(0.0)
        assert math.isclose(
            refreezing_m_per_hour,
            -snow_enthalpy_J_per_m2
            / (RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG),
            rel_tol=1e-6,
        )
        assert math.isclose(
            updated_swe_m + updated_liquid_m,
            snow_water_equivalent_m + liquid_water_m,
            rel_tol=1e-12,
        )


def test_handle_refreezing_limited_by_liquid_water_rate_or_active_layer() -> None:
    """Snow stays below 0 °C when liquid water, rate limit or active layer limit refreezing."""
    latent_heat_J_per_m3 = np.float64(RHO_WATER_KG_PER_M3) * np.float64(
        LATENT_HEAT_FUSION_J_PER_KG
    )

    # all liquid water refreezes and releases its latent heat
    snow_enthalpy_J_per_m2 = _snow_enthalpy(np.float64(0.1), np.float32(-5.0))
    refreezing_m_per_hour, _, updated_liquid_m, updated_enthalpy_J_per_m2 = (
        handle_refreezing(
            snow_enthalpy_J_per_m2=snow_enthalpy_J_per_m2,
            liquid_water_in_snow_m=np.float64(0.001),
            snow_water_equivalent_m=np.float64(0.1),
            activate_layer_thickness_m=np.float32(0.2),
        )
    )
    assert updated_liquid_m == 0.0
    assert math.isclose(refreezing_m_per_hour, 0.001, rel_tol=1e-6)
    assert math.isclose(
        updated_enthalpy_J_per_m2,
        snow_enthalpy_J_per_m2 + 0.001 * latent_heat_J_per_m3,
        rel_tol=1e-6,
    )

    # no residue of liquid water is left, however thin the snow, and no mass is lost
    random_generator = np.random.default_rng(42)
    for _ in range(2000):
        snow_water_equivalent_m = np.float64(10 ** random_generator.uniform(-7, -1.5))
        liquid_water_m = np.float64(
            snow_water_equivalent_m * random_generator.uniform(0.0001, 0.005)
        )
        (
            refreezing_m_per_hour,
            updated_swe_m,
            updated_liquid_m,
            updated_enthalpy_J_per_m2,
        ) = handle_refreezing(
            snow_enthalpy_J_per_m2=_snow_enthalpy(
                snow_water_equivalent_m, np.float32(-2.0)
            ),
            liquid_water_in_snow_m=liquid_water_m,
            snow_water_equivalent_m=snow_water_equivalent_m,
            activate_layer_thickness_m=np.float32(0.2),
        )
        assert updated_liquid_m == 0.0
        assert updated_swe_m == snow_water_equivalent_m + liquid_water_m
        assert refreezing_m_per_hour == np.float32(liquid_water_m)
        assert updated_enthalpy_J_per_m2 < np.float32(0.0)

    # the hourly limit on refreezing leaves liquid water in cold snow
    cold_snow_enthalpy_J_per_m2 = _snow_enthalpy(np.float64(0.2), np.float32(-20.0))
    (
        refreezing_m_per_hour,
        updated_swe_m,
        updated_liquid_m,
        updated_enthalpy_J_per_m2,
    ) = handle_refreezing(
        snow_enthalpy_J_per_m2=cold_snow_enthalpy_J_per_m2,
        liquid_water_in_snow_m=np.float64(0.015),
        snow_water_equivalent_m=np.float64(0.2),
        activate_layer_thickness_m=np.float32(0.2),
    )
    assert refreezing_m_per_hour == np.float32(0.01)
    assert math.isclose(updated_liquid_m, 0.005, rel_tol=1e-6)
    assert math.isclose(updated_swe_m + updated_liquid_m, 0.215, rel_tol=1e-12)
    assert math.isclose(
        updated_enthalpy_J_per_m2,
        cold_snow_enthalpy_J_per_m2 + 0.01 * latent_heat_J_per_m3,
        rel_tol=1e-6,
    )

    # only the cold content of the active layer (0.2 m of 0.8 m) is used
    snow_enthalpy_J_per_m2 = _snow_enthalpy(np.float64(0.8), np.float32(-1.0))
    refreezing_m_per_hour, _, updated_liquid_m, updated_enthalpy_J_per_m2 = (
        handle_refreezing(
            snow_enthalpy_J_per_m2=snow_enthalpy_J_per_m2,
            liquid_water_in_snow_m=np.float64(0.009),
            snow_water_equivalent_m=np.float64(0.8),
            activate_layer_thickness_m=np.float32(0.2),
        )
    )
    assert updated_liquid_m > 0.0
    assert math.isclose(
        updated_enthalpy_J_per_m2, 0.75 * snow_enthalpy_J_per_m2, rel_tol=1e-6
    )
    assert math.isclose(
        refreezing_m_per_hour,
        -0.25 * snow_enthalpy_J_per_m2 / latent_heat_J_per_m3,
        rel_tol=1e-6,
    )


def test_handle_refreezing_without_cold_content_or_liquid_water() -> None:
    """Nothing refreezes without snow, without cold content or without liquid water."""
    for snow_water_equivalent_m, snow_temperature_C, liquid_water_m in (
        (0.0, 0.0, 0.002),  # liquid water without snow
        (0.1, 0.0, 0.002),  # snow at the melting point
        (0.1, -5.0, 0.0),  # dry cold snow
    ):
        snow_enthalpy_J_per_m2 = _snow_enthalpy(
            np.float64(snow_water_equivalent_m), np.float32(snow_temperature_C)
        )
        (
            refreezing_m_per_hour,
            updated_swe_m,
            updated_liquid_m,
            updated_enthalpy_J_per_m2,
        ) = handle_refreezing(
            snow_enthalpy_J_per_m2=snow_enthalpy_J_per_m2,
            liquid_water_in_snow_m=np.float64(liquid_water_m),
            snow_water_equivalent_m=np.float64(snow_water_equivalent_m),
            activate_layer_thickness_m=np.float32(0.2),
        )
        assert refreezing_m_per_hour == 0.0
        assert updated_swe_m == snow_water_equivalent_m
        assert updated_liquid_m == liquid_water_m
        assert updated_enthalpy_J_per_m2 == snow_enthalpy_J_per_m2


def test_calculate_runoff_uses_active_layer_capacity() -> None:
    """Runoff should only occur once liquid water exceeds the active-layer capacity."""
    # Water holding capacity is 0.13 * min(SWE, activate_layer_thickness)
    # Here min(0.1, 0.2) = 0.1, so capacity = 0.13 * 0.1 = 0.013
    # Liquid water = 0.02, so runoff = 0.02 - 0.013 = 0.007
    runoff_m_per_hour, updated_liquid_m = calculate_runoff(
        liquid_water_in_snow_m=np.float64(0.02),
        snow_water_equivalent_m=np.float64(0.1),
        activate_layer_thickness_m=np.float32(0.2),
    )

    assert math.isclose(runoff_m_per_hour, 0.007, abs_tol=1e-6)
    assert math.isclose(updated_liquid_m, 0.013, abs_tol=1e-6)


def test_calculate_latent_heat_flux_and_sublimation_signs() -> None:
    """Latent flux should change sign between dry sublimating and moist condensing air."""
    dry_latent_W_per_m2, dry_mass_flux_m_per_hour = (
        calculate_latent_heat_flux_and_sublimation(
            air_temperature_C=np.float32(-5.0),
            snow_surface_temperature_C=np.float32(-5.0),
            vapor_pressure_air_Pa=np.float32(200.0),
            air_pressure_Pa=np.float32(90000.0),
            wind_10m_m_per_s=np.float32(4.0),
        )
    )
    moist_latent_W_per_m2, moist_mass_flux_m_per_hour = (
        calculate_latent_heat_flux_and_sublimation(
            air_temperature_C=np.float32(-5.0),
            snow_surface_temperature_C=np.float32(-5.0),
            vapor_pressure_air_Pa=np.float32(450.0),
            air_pressure_Pa=np.float32(90000.0),
            wind_10m_m_per_s=np.float32(4.0),
        )
    )

    assert dry_latent_W_per_m2 < np.float32(0.0)
    assert dry_mass_flux_m_per_hour < np.float32(0.0)
    assert moist_latent_W_per_m2 > np.float32(0.0)
    assert moist_mass_flux_m_per_hour > np.float32(0.0)


def test_update_snow_mass_and_phase_conserves_mass_without_turbulence() -> None:
    """Finalization should conserve water mass when turbulent exchange is turned off."""
    initial_frozen_m = np.float64(0.05)
    rainfall_m_per_hour = np.float32(0.01)
    melt_enthalpy_J_per_m2 = np.float32(
        0.02 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG
    )

    (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        _density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        _density_bottom_kg_per_m3,
        snow_melt_m_per_hour,
        melt_runoff_m_per_hour,
        rainfall_runoff_m_per_hour,
        sublimation_m_per_hour,
        actual_refreezing_m_per_hour,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=rainfall_m_per_hour,
        swe_top_m=initial_frozen_m,
        liquid_water_top_m=np.float64(0.0),
        enthalpy_top_J_per_m2=melt_enthalpy_J_per_m2,
        density_top_kg_per_m3=compact_snow_density(
            FRESH_SNOW_DENSITY_KG_PER_M3,
            np.float32(0.0),
            np.float32(0.0),
        ),
        swe_bottom_m=np.float64(0.0),
        liquid_water_bottom_m=np.float64(0.0),
        enthalpy_bottom_J_per_m2=np.float32(0.0),
        density_bottom_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        air_temperature_C=np.float32(0.0),
        vapor_pressure_air_Pa=np.float32(611.15),
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(0.0),
        activate_layer_thickness_m=np.float32(0.2),
    )

    final_total_water_m = (
        swe_top_m + liquid_water_top_m + swe_bottom_m + liquid_water_bottom_m
    )
    total_runoff_m = melt_runoff_m_per_hour
    initial_total_water_m = initial_frozen_m + np.float64(rainfall_m_per_hour)

    assert math.isclose(snow_melt_m_per_hour, 0.02, abs_tol=1e-6)
    assert actual_refreezing_m_per_hour == np.float32(0.0)
    assert sublimation_m_per_hour == np.float32(0.0)
    assert enthalpy_top_J_per_m2 == np.float32(0.0)
    assert enthalpy_bottom_J_per_m2 == np.float32(0.0)
    # Water balance: initial SWE + rain = final (SWE + liquid water) + runoff.
    # In this case: 0.05 + 0.01 = 0.06
    # Final state: top_swe (0.05 - 0.02) = 0.03
    # LW content: rain (0.01) + melt (0.02) = 0.03
    # Max LW: 0.03 * 0.1 = 0.003
    # Runoff: 0.03 - 0.003 = 0.027
    # Final SWE + liquid water + runoff = 0.03 + 0.003 + 0.027 = 0.06.
    assert math.isclose(
        initial_total_water_m,
        final_total_water_m + np.float64(total_runoff_m),
        abs_tol=1e-6,
    )


def _run_single_layer_snow_hour(
    swe_top_m: float,
    liquid_water_top_m: float,
    enthalpy_top_J_per_m2: np.float32,
    air_temperature_C: float,
    vapor_pressure_air_Pa: float,
) -> tuple[np.float64, np.float64, np.float32, np.float32, np.float32]:
    """Run one hour of snow mass and phase changes for a pack with a top layer only.

    Args:
        swe_top_m: Frozen snow water equivalent of the top layer (m).
        liquid_water_top_m: Liquid water held in the top layer (m).
        enthalpy_top_J_per_m2: Enthalpy of the top layer as the energy solver left it (J/m²).
        air_temperature_C: Air temperature (°C).
        vapor_pressure_air_Pa: Vapour pressure of the air (Pa).

    Returns:
        Frozen snow water equivalent (m), liquid water (m) and enthalpy (J/m²) of the
        top layer after the hour, the sublimation (m, negative for a loss) and the
        refreezing (m).
    """
    (
        swe_top_after_m,
        liquid_water_top_after_m,
        enthalpy_top_after_J_per_m2,
        _density_top,
        swe_bottom_after_m,
        liquid_water_bottom_after_m,
        _enthalpy_bottom,
        _density_bottom,
        melt_m,
        runoff_m,
        _rain,
        sublimation_m,
        refreezing_m,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(0.0),
        swe_top_m=np.float64(swe_top_m),
        liquid_water_top_m=np.float64(liquid_water_top_m),
        enthalpy_top_J_per_m2=enthalpy_top_J_per_m2,
        density_top_kg_per_m3=np.float32(300.0),
        swe_bottom_m=np.float64(0.0),
        liquid_water_bottom_m=np.float64(0.0),
        enthalpy_bottom_J_per_m2=np.float32(0.0),
        density_bottom_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        air_temperature_C=np.float32(air_temperature_C),
        vapor_pressure_air_Pa=np.float32(vapor_pressure_air_Pa),
        air_pressure_Pa=np.float32(95000.0),
        wind_10m_m_per_s=np.float32(3.0),
        activate_layer_thickness_m=np.float32(0.2),
    )
    assert swe_bottom_after_m == 0.0
    assert liquid_water_bottom_after_m == 0.0
    assert melt_m == 0.0
    assert runoff_m == 0.0
    return (
        swe_top_after_m,
        liquid_water_top_after_m,
        enthalpy_top_after_J_per_m2,
        sublimation_m,
        refreezing_m,
    )


def _expected_sublimation_m(
    swe_m: float,
    snow_surface_temperature_C: float,
    air_temperature_C: float,
    vapor_pressure_air_Pa: float,
) -> float:
    """Sublimation of one hour from a snow surface of a given temperature.

    Args:
        swe_m: Frozen snow water equivalent, which sets the snow covered fraction (m).
        snow_surface_temperature_C: Temperature of the snow surface (°C).
        air_temperature_C: Air temperature (°C).
        vapor_pressure_air_Pa: Vapour pressure of the air (Pa).

    Returns:
        Sublimation (m, negative for a loss) over the snow covered fraction.
    """
    _, rate_m_per_hour = calculate_latent_heat_flux_and_sublimation(
        air_temperature_C=np.float32(air_temperature_C),
        snow_surface_temperature_C=np.float32(snow_surface_temperature_C),
        vapor_pressure_air_Pa=np.float32(vapor_pressure_air_Pa),
        air_pressure_Pa=np.float32(95000.0),
        wind_10m_m_per_s=np.float32(3.0),
    )
    return float(rate_m_per_hour * get_snow_cover_fraction(np.float32(swe_m)))


def test_wet_snow_at_melting_point_sublimates_in_dry_air() -> None:
    """Wet snow is at 0 °C and must lose vapour to dry air below freezing.

    The energy solver keeps snow that starts the hour at the melting point at 0 °C
    and books the heat loss as negative enthalpy. Without the liquid water this
    enthalpy would mean -4 °C, colder than the air at -2.5 °C, and no sublimation;
    with it the heat comes from refreezing and the surface stays at 0 °C.
    """
    swe_m, liquid_water_m = 0.03, 0.002
    air_temperature_C, vapor_pressure_air_Pa = -2.5, 300.0
    enthalpy_after_solver_J_per_m2 = _snow_enthalpy(np.float64(swe_m), np.float32(-4.0))

    for enthalpy_J_per_m2 in (enthalpy_after_solver_J_per_m2, np.float32(0.0)):
        (
            swe_after_m,
            liquid_water_after_m,
            enthalpy_after_J_per_m2,
            sublimation_m,
            refreezing_m,
        ) = _run_single_layer_snow_hour(
            swe_m,
            liquid_water_m,
            enthalpy_J_per_m2,
            air_temperature_C,
            vapor_pressure_air_Pa,
        )
        # the liquid water that froze first is part of the snow cover that sublimates
        frozen_before_vapour_exchange_m = float(
            -enthalpy_J_per_m2 / (RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG)
        )
        expected_sublimation_m = _expected_sublimation_m(
            swe_m + frozen_before_vapour_exchange_m,
            0.0,
            air_temperature_C,
            vapor_pressure_air_Pa,
        )
        assert expected_sublimation_m < -1e-6
        assert math.isclose(sublimation_m, expected_sublimation_m, rel_tol=1e-4)

        # liquid water is left, so the snow ends the hour at 0 °C: the heat of
        # sublimation was taken from freezing more liquid water
        assert liquid_water_after_m > 0.0
        assert enthalpy_after_J_per_m2 == np.float32(0.0)
        assert refreezing_m > frozen_before_vapour_exchange_m
        assert math.isclose(
            swe_after_m + liquid_water_after_m,
            swe_m + liquid_water_m + float(sublimation_m),
            rel_tol=1e-7,
        )


def test_cold_dry_snow_sublimates_at_its_own_temperature() -> None:
    """Dry snow below 0 °C sublimates at its own temperature and cools by it."""
    swe_m, snow_temperature_C = 0.03, -5.0
    air_temperature_C, vapor_pressure_air_Pa = -8.0, 150.0
    enthalpy_J_per_m2 = _snow_enthalpy(
        np.float64(swe_m), np.float32(snow_temperature_C)
    )

    (
        swe_after_m,
        liquid_water_after_m,
        enthalpy_after_J_per_m2,
        sublimation_m,
        refreezing_m,
    ) = _run_single_layer_snow_hour(
        swe_m, 0.0, enthalpy_J_per_m2, air_temperature_C, vapor_pressure_air_Pa
    )

    expected_sublimation_m = _expected_sublimation_m(
        swe_m, snow_temperature_C, air_temperature_C, vapor_pressure_air_Pa
    )
    assert expected_sublimation_m < -1e-6
    assert math.isclose(sublimation_m, expected_sublimation_m, rel_tol=1e-4)
    # less than from wet snow at 0 °C in the same air
    assert sublimation_m > _expected_sublimation_m(
        swe_m, 0.0, air_temperature_C, vapor_pressure_air_Pa
    )

    assert refreezing_m == 0.0
    assert liquid_water_after_m == 0.0
    assert math.isclose(swe_after_m, swe_m + float(sublimation_m), rel_tol=1e-7)
    # the snow cools, but not below the air
    temperature_after_C = get_snow_temperature_from_enthalpy(
        swe_after_m, enthalpy_after_J_per_m2
    )
    assert air_temperature_C <= temperature_after_C < snow_temperature_C


def test_cold_snow_with_little_liquid_water_stays_below_freezing() -> None:
    """Snow whose cold content exceeds its liquid water refreezes it all and stays cold."""
    swe_m, liquid_water_m = 0.03, 0.0002
    air_temperature_C, vapor_pressure_air_Pa = -8.0, 150.0
    enthalpy_J_per_m2 = _snow_enthalpy(np.float64(swe_m), np.float32(-5.0))

    (
        swe_after_m,
        liquid_water_after_m,
        enthalpy_after_J_per_m2,
        sublimation_m,
        refreezing_m,
    ) = _run_single_layer_snow_hour(
        swe_m,
        liquid_water_m,
        enthalpy_J_per_m2,
        air_temperature_C,
        vapor_pressure_air_Pa,
    )

    assert liquid_water_after_m == 0.0
    assert math.isclose(refreezing_m, liquid_water_m, rel_tol=1e-6)
    assert enthalpy_after_J_per_m2 < np.float32(0.0)
    # the latent heat of the refrozen water warmed the snow before the vapour exchange
    temperature_before_vapour_exchange_C = float(
        (
            enthalpy_J_per_m2
            + liquid_water_m * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG
        )
        / (
            (swe_m + liquid_water_m)
            * RHO_WATER_KG_PER_M3
            * SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K
        )
    )
    assert math.isclose(
        sublimation_m,
        _expected_sublimation_m(
            swe_m + liquid_water_m,
            temperature_before_vapour_exchange_C,
            air_temperature_C,
            vapor_pressure_air_Pa,
        ),
        rel_tol=1e-4,
    )
    assert math.isclose(
        swe_after_m, swe_m + liquid_water_m + float(sublimation_m), rel_tol=1e-7
    )


def test_thin_wet_snow_cools_by_refreezing_not_below_air() -> None:
    """Thin wet snow in air just below freezing sublimates at the full rate.

    The heat of sublimation freezes liquid water and the snow stays at 0 °C, warmer
    than the air, so the limit that keeps snow from cooling below the air does not
    reduce the vapour exchange. The sensible cold content between 0 °C and the air
    temperature of this thin pack is much smaller than the heat of sublimation.
    """
    swe_m, liquid_water_m = 0.001, 0.0001
    air_temperature_C, vapor_pressure_air_Pa = -0.2, 200.0

    (
        swe_after_m,
        liquid_water_after_m,
        enthalpy_after_J_per_m2,
        sublimation_m,
        refreezing_m,
    ) = _run_single_layer_snow_hour(
        swe_m, liquid_water_m, np.float32(0.0), air_temperature_C, vapor_pressure_air_Pa
    )

    expected_sublimation_m = _expected_sublimation_m(
        swe_m, 0.0, air_temperature_C, vapor_pressure_air_Pa
    )
    heat_of_sublimation_J_per_m2 = -expected_sublimation_m * (
        RHO_WATER_KG_PER_M3 * LATENT_HEAT_SUBLIMATION_J_PER_KG
    )
    sensible_cold_content_to_air_J_per_m2 = -float(
        get_snow_enthalpy_from_temperature(
            np.float64(swe_m), np.float32(air_temperature_C)
        )
    )
    assert heat_of_sublimation_J_per_m2 > 5 * sensible_cold_content_to_air_J_per_m2
    assert math.isclose(sublimation_m, expected_sublimation_m, rel_tol=1e-4)
    assert liquid_water_after_m > 0.0
    assert enthalpy_after_J_per_m2 == np.float32(0.0)
    assert math.isclose(
        refreezing_m,
        heat_of_sublimation_J_per_m2
        / (RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG),
        rel_tol=1e-4,
    )
    assert math.isclose(
        swe_after_m + liquid_water_after_m,
        swe_m + liquid_water_m + float(sublimation_m),
        rel_tol=1e-7,
    )


def test_rain_on_cold_snow_freezes_in_the_same_hour() -> None:
    """Rain on snow with enough cold content freezes within the hour.

    Liquid water left in snow below 0 °C would be read as dry cold snow by the
    energy solver in the next hour; the rain freezes and warms the snow instead.
    """
    swe_m, rain_m = 0.03, 0.0005
    enthalpy_J_per_m2 = _snow_enthalpy(np.float64(swe_m), np.float32(-5.0))
    (
        swe_after_m,
        liquid_water_after_m,
        enthalpy_after_J_per_m2,
        _density_top,
        swe_bottom_after_m,
        _liquid_bottom,
        _enthalpy_bottom,
        _density_bottom,
        melt_m,
        runoff_m,
        _rain,
        sublimation_m,
        refreezing_m,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(rain_m),
        swe_top_m=np.float64(swe_m),
        liquid_water_top_m=np.float64(0.0),
        enthalpy_top_J_per_m2=enthalpy_J_per_m2,
        density_top_kg_per_m3=np.float32(300.0),
        swe_bottom_m=np.float64(0.0),
        liquid_water_bottom_m=np.float64(0.0),
        enthalpy_bottom_J_per_m2=np.float32(0.0),
        density_bottom_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        air_temperature_C=np.float32(-0.5),
        vapor_pressure_air_Pa=np.float32(580.0),
        air_pressure_Pa=np.float32(95000.0),
        wind_10m_m_per_s=np.float32(0.0),
        activate_layer_thickness_m=np.float32(0.2),
    )
    assert swe_bottom_after_m == 0.0
    assert melt_m == 0.0
    assert runoff_m == 0.0
    assert liquid_water_after_m == 0.0
    assert math.isclose(refreezing_m, rain_m, rel_tol=1e-6)
    assert enthalpy_after_J_per_m2 < np.float32(0.0)
    assert math.isclose(
        swe_after_m, swe_m + rain_m + float(sublimation_m), rel_tol=1e-7
    )


def _initial_snow_state(
    swe_m: float,
    temperature_C: float,
) -> tuple[
    np.float64,
    np.float64,
    np.float32,
    np.float32,
    np.float64,
    np.float64,
    np.float32,
    np.float32,
]:
    """Set up initial two-layer snow state for scenario tests.

    The top layer is filled to at most MAX_TOP_LAYER_SWE_M; any surplus goes
    to the bottom layer.  Both layers share the same initial temperature.

    Args:
        swe_m: Total initial snow water equivalent (m).
        temperature_C: Initial bulk snow temperature (°C).

    Returns:
        Tuple of (swe_top, lw_top, enthalpy_top, density_top,
                  swe_bottom, lw_bottom, enthalpy_bottom, density_bottom).
    """
    swe_top: np.float64 = np.float64(min(swe_m, float(MAX_TOP_LAYER_SWE_M)))
    swe_bottom: np.float64 = np.float64(max(0.0, swe_m - float(MAX_TOP_LAYER_SWE_M)))
    enthalpy_top: np.float32 = get_snow_enthalpy_from_temperature(
        swe_top, np.float32(temperature_C)
    )
    enthalpy_bottom: np.float32 = get_snow_enthalpy_from_temperature(
        swe_bottom, np.float32(temperature_C)
    )
    return (
        swe_top,
        np.float64(0.0),
        enthalpy_top,
        FRESH_SNOW_DENSITY_KG_PER_M3,
        swe_bottom,
        np.float64(0.0),
        enthalpy_bottom,
        FRESH_SNOW_DENSITY_KG_PER_M3,
    )


def _run_snow_scenario_step(
    pr_kg_per_m2_per_s: np.float32,
    air_temperature_C: np.float32,
    shortwave_radiation_W_per_m2: np.float32,
    longwave_radiation_W_per_m2: np.float32,
    vapor_pressure_air_Pa: np.float32,
    air_pressure_Pa: np.float32,
    wind_10m_m_per_s: np.float32,
    swe_top_m: np.float64,
    liquid_water_top_m: np.float64,
    enthalpy_top_J_per_m2: np.float32,
    density_top_kg_per_m3: np.float32,
    swe_bottom_m: np.float64,
    liquid_water_bottom_m: np.float64,
    enthalpy_bottom_J_per_m2: np.float32,
    density_bottom_kg_per_m3: np.float32,
    water_holding_capacity_fraction: np.float32 = np.float32(0.1),
    activate_layer_thickness_m: np.float32 = np.float32(0.2),
) -> tuple:
    """Run one 1-hour timestep of the two-layer snow model for scenario testing.

    Replicates the sequence used in the full land-surface model:
    (1) precipitation partitioning, compaction, and layer transfer;
    (2) explicit surface energy-balance update of the top-layer enthalpy;
    (3) mass/phase update (sublimation, melt, refreezing, runoff).

    The energy step uses the simplified explicit scheme
    (enthalpy += (net_radiation + sensible) * 3600 s), which is sufficient
    for multi-hour scenario diagnostics without the coupled soil solver.

    Args:
        pr_kg_per_m2_per_s: Precipitation rate (kg/m²/s).
        air_temperature_C: Air temperature (°C).
        shortwave_radiation_W_per_m2: Incoming shortwave radiation (W/m²).
        longwave_radiation_W_per_m2: Incoming longwave radiation (W/m²).
        vapor_pressure_air_Pa: Atmospheric vapour pressure (Pa).
        air_pressure_Pa: Air pressure (Pa).
        wind_10m_m_per_s: Wind speed at 10 m (m/s).
        swe_top_m: Top-layer SWE (m).
        liquid_water_top_m: Top-layer liquid water (m).
        enthalpy_top_J_per_m2: Top-layer enthalpy (J/m²).
        density_top_kg_per_m3: Top-layer snow density (kg/m³).
        swe_bottom_m: Bottom-layer SWE (m).
        liquid_water_bottom_m: Bottom-layer liquid water (m).
        enthalpy_bottom_J_per_m2: Bottom-layer enthalpy (J/m²).
        density_bottom_kg_per_m3: Bottom-layer snow density (kg/m³).
        water_holding_capacity_fraction: Liquid holding capacity as fraction of SWE (-).
        activate_layer_thickness_m: Active thermal layer thickness (m).

    Returns:
        Tuple of updated state and diagnostic fluxes:
        (swe_top, lw_top, enthalpy_top, density_top,
         swe_bottom, lw_bottom, enthalpy_bottom, density_bottom,
         snow_melt_m_per_hour, runoff_m_per_hour,
         sublimation_m_per_hour, refreezing_m_per_hour,
         net_radiation_W_per_m2, sensible_heat_W_per_m2,
         latent_heat_W_per_m2, absorbed_sw_W_per_m2, upward_lw_W_per_m2).
    """
    # Step 1: Precipitation, compaction, and layer transfer.
    (
        rainfall_m_per_hour,
        snowfall_m_per_hour,
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    ) = apply_precipitation_compaction_and_top_layer_transfer(
        pr_kg_per_m2_per_s=pr_kg_per_m2_per_s,
        air_temperature_C=air_temperature_C,
        relative_humidity_percent=np.float32(90.0),
        swe_top_m=swe_top_m,
        liquid_water_top_m=liquid_water_top_m,
        enthalpy_top_J_per_m2=enthalpy_top_J_per_m2,
        density_top_kg_per_m3=density_top_kg_per_m3,
        swe_bottom_m=swe_bottom_m,
        liquid_water_bottom_m=liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2=enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3=density_bottom_kg_per_m3,
    )

    # Step 2: Surface energy balance — update top-layer enthalpy.
    total_swe_m = float(swe_top_m + swe_bottom_m)
    if total_swe_m > 0.0:
        snow_surface_temp_C = get_snow_temperature_from_enthalpy(
            swe_top_m, enthalpy_top_J_per_m2
        )

        net_radiation_W_per_m2, _ = calculate_snow_net_radiation_flux(
            shortwave_radiation_W_per_m2=shortwave_radiation_W_per_m2,
            longwave_radiation_W_per_m2=longwave_radiation_W_per_m2,
            snow_temperature_C=snow_surface_temp_C,
            total_snow_water_equivalent_m=np.float32(total_swe_m),
            leaf_area_index=np.float32(0.0),
            air_temperature_K=np.float32(air_temperature_C + float(KELVIN_OFFSET)),
            soil_albedo=np.float32(0.2),
            snow_albedo=np.float32(0.9),
        )
        sensible_heat_W_per_m2, _ = calculate_sensible_heat_flux(
            soil_temperature_C=snow_surface_temp_C,
            air_temperature_K=np.float32(air_temperature_C + float(KELVIN_OFFSET)),
            wind_speed_10m_m_per_s=wind_10m_m_per_s,
            surface_pressure_pa=air_pressure_Pa,
        )
        latent_heat_W_per_m2, _ = calculate_latent_heat_flux_and_sublimation(
            air_temperature_C=air_temperature_C,
            snow_surface_temperature_C=snow_surface_temp_C,
            vapor_pressure_air_Pa=vapor_pressure_air_Pa,
            air_pressure_Pa=air_pressure_Pa,
            wind_10m_m_per_s=wind_10m_m_per_s,
        )

        # Diagnostic decomposition of net radiation into SW and LW.
        snow_temp_K = np.float32(snow_surface_temp_C + float(KELVIN_OFFSET))
        upward_lw_W_per_m2 = (
            SNOW_EMISSIVITY * STEFAN_BOLTZMANN_W_PER_M2_K4 * snow_temp_K**4
        )
        # Absorbed SW = total net radiation minus the LW component.
        absorbed_sw_W_per_m2 = (
            net_radiation_W_per_m2 - longwave_radiation_W_per_m2 + upward_lw_W_per_m2
        )

        # Advance top-layer enthalpy with net radiative and sensible heat.
        # Latent heat (sublimation/deposition) is handled inside update_snow_mass_and_phase.
        enthalpy_top_J_per_m2 += (
            net_radiation_W_per_m2 + sensible_heat_W_per_m2
        ) * np.float32(3600.0)
    else:
        net_radiation_W_per_m2 = np.float32(0.0)
        sensible_heat_W_per_m2 = np.float32(0.0)
        latent_heat_W_per_m2 = np.float32(0.0)
        absorbed_sw_W_per_m2 = np.float32(0.0)
        upward_lw_W_per_m2 = np.float32(0.0)

    # Step 3: Mass and phase update (sublimation, melt, refreezing, runoff).
    (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
        snow_melt_m_per_hour,
        melt_runoff_m_per_hour,
        rainfall_runoff_m_per_hour,
        sublimation_m_per_hour,
        refreezing_m_per_hour,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=rainfall_m_per_hour,
        swe_top_m=swe_top_m,
        liquid_water_top_m=liquid_water_top_m,
        enthalpy_top_J_per_m2=enthalpy_top_J_per_m2,
        density_top_kg_per_m3=density_top_kg_per_m3,
        swe_bottom_m=swe_bottom_m,
        liquid_water_bottom_m=liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2=enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3=density_bottom_kg_per_m3,
        air_temperature_C=air_temperature_C,
        vapor_pressure_air_Pa=vapor_pressure_air_Pa,
        air_pressure_Pa=air_pressure_Pa,
        wind_10m_m_per_s=wind_10m_m_per_s,
        activate_layer_thickness_m=activate_layer_thickness_m,
    )

    return (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
        snow_melt_m_per_hour,
        melt_runoff_m_per_hour,
        rainfall_runoff_m_per_hour,
        sublimation_m_per_hour,
        refreezing_m_per_hour,
        net_radiation_W_per_m2,
        sensible_heat_W_per_m2,
        latent_heat_W_per_m2,
        absorbed_sw_W_per_m2,
        upward_lw_W_per_m2,
    )


def _run_scenario(
    n_hours: int,
    precip_kg_per_m2_per_s_series: np.ndarray,
    air_temp_series_C: np.ndarray,
    sw_rad_series_W_per_m2: np.ndarray,
    lw_rad_series_W_per_m2: np.ndarray,
    vapor_pressure_series_Pa: np.ndarray,
    air_pressure_Pa: np.float32,
    wind_10m_m_per_s: np.float32,
    initial_swe_m: float,
    initial_snow_temperature_C: float,
    activate_layer_thickness_m: np.float32 = np.float32(0.2),
) -> dict[str, np.ndarray]:
    """Run a multi-hour snow model scenario and return logged diagnostics.

    Args:
        n_hours: Number of hours to simulate.
        precip_kg_per_m2_per_s_series: Precipitation rate time series (kg/m²/s).
        air_temp_series_C: Air temperature time series (°C).
        sw_rad_series_W_per_m2: Incoming shortwave radiation time series (W/m²).
        lw_rad_series_W_per_m2: Incoming longwave radiation time series (W/m²).
        vapor_pressure_series_Pa: Vapour pressure time series (Pa).
        air_pressure_Pa: Constant air pressure (Pa).
        wind_10m_m_per_s: Constant wind speed at 10 m (m/s).
        initial_swe_m: Initial total snow water equivalent (m).
        initial_snow_temperature_C: Initial snow temperature (°C).
        activate_layer_thickness_m: Active thermal layer thickness (m).

    Returns:
        Dictionary of logged arrays (length n_hours) for: swe_log, lw_log,
        snow_temp_log, melt_log, runoff_log, precipitation_log, rain_log, sublimation_log, refreezing_log,
        net_radiation_log, sensible_log, latent_log, absorbed_sw_log,
        upward_lw_log.
    """
    swe_log = np.zeros(n_hours, dtype=np.float64)
    lw_log = np.zeros(n_hours, dtype=np.float64)
    snow_temp_log = np.zeros(n_hours, dtype=np.float32)
    melt_log = np.zeros(n_hours, dtype=np.float32)
    runoff_log = np.zeros(n_hours, dtype=np.float32)
    precipitation_log = np.zeros(n_hours, dtype=np.float32)
    rain_log = np.zeros(n_hours, dtype=np.float32)
    sublimation_log = np.zeros(n_hours, dtype=np.float32)
    refreezing_log = np.zeros(n_hours, dtype=np.float32)
    net_radiation_log = np.zeros(n_hours, dtype=np.float32)
    sensible_log = np.zeros(n_hours, dtype=np.float32)
    latent_log = np.zeros(n_hours, dtype=np.float32)
    absorbed_sw_log = np.zeros(n_hours, dtype=np.float32)
    upward_lw_log = np.zeros(n_hours, dtype=np.float32)

    (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    ) = _initial_snow_state(initial_swe_m, initial_snow_temperature_C)

    for i in range(n_hours):
        (
            swe_top_m,
            liquid_water_top_m,
            enthalpy_top_J_per_m2,
            density_top_kg_per_m3,
            swe_bottom_m,
            liquid_water_bottom_m,
            enthalpy_bottom_J_per_m2,
            density_bottom_kg_per_m3,
            snow_melt_m_per_hour,
            melt_runoff_m_per_hour,
            rainfall_runoff_m_per_hour,
            sublimation_m_per_hour,
            refreezing_m_per_hour,
            net_radiation_W_per_m2,
            sensible_heat_W_per_m2,
            latent_heat_W_per_m2,
            absorbed_sw_W_per_m2,
            upward_lw_W_per_m2,
        ) = _run_snow_scenario_step(
            pr_kg_per_m2_per_s=np.float32(precip_kg_per_m2_per_s_series[i]),
            air_temperature_C=np.float32(air_temp_series_C[i]),
            shortwave_radiation_W_per_m2=np.float32(sw_rad_series_W_per_m2[i]),
            longwave_radiation_W_per_m2=np.float32(lw_rad_series_W_per_m2[i]),
            vapor_pressure_air_Pa=np.float32(vapor_pressure_series_Pa[i]),
            air_pressure_Pa=air_pressure_Pa,
            wind_10m_m_per_s=wind_10m_m_per_s,
            swe_top_m=swe_top_m,
            liquid_water_top_m=liquid_water_top_m,
            enthalpy_top_J_per_m2=enthalpy_top_J_per_m2,
            density_top_kg_per_m3=density_top_kg_per_m3,
            swe_bottom_m=swe_bottom_m,
            liquid_water_bottom_m=liquid_water_bottom_m,
            enthalpy_bottom_J_per_m2=enthalpy_bottom_J_per_m2,
            density_bottom_kg_per_m3=density_bottom_kg_per_m3,
            activate_layer_thickness_m=activate_layer_thickness_m,
        )

        swe_log[i] = float(swe_top_m + swe_bottom_m)
        lw_log[i] = float(liquid_water_top_m + liquid_water_bottom_m)
        snow_temp_log[i] = get_snow_temperature_from_enthalpy(
            swe_top_m, enthalpy_top_J_per_m2
        )
        melt_log[i] = float(snow_melt_m_per_hour)
        runoff_log[i] = float(melt_runoff_m_per_hour)
        precipitation_log[i] = float(
            precip_kg_per_m2_per_s_series[i] * 3600.0 / RHO_WATER_KG_PER_M3
        )
        sublimation_log[i] = float(sublimation_m_per_hour)
        refreezing_log[i] = float(refreezing_m_per_hour)
        net_radiation_log[i] = float(net_radiation_W_per_m2)
        sensible_log[i] = float(sensible_heat_W_per_m2)
        latent_log[i] = float(latent_heat_W_per_m2)
        absorbed_sw_log[i] = float(absorbed_sw_W_per_m2)
        upward_lw_log[i] = float(upward_lw_W_per_m2)

    return {
        "swe_log": swe_log,
        "lw_log": lw_log,
        "snow_temp_log": snow_temp_log,
        "melt_log": melt_log,
        "runoff_log": runoff_log,
        "precipitation_log": precipitation_log,
        "sublimation_log": sublimation_log,
        "refreezing_log": refreezing_log,
        "net_radiation_log": net_radiation_log,
        "sensible_log": sensible_log,
        "latent_log": latent_log,
        "absorbed_sw_log": absorbed_sw_log,
        "upward_lw_log": upward_lw_log,
        "initial_total_water_m": np.array(initial_swe_m),
    }


def _plot_scenario_results(
    scenario_name: str,
    timesteps: np.ndarray,
    results: dict[str, np.ndarray],
    precip_mm_per_hr: np.ndarray,
    air_temp_C: np.ndarray,
    sw_rad_W_per_m2: np.ndarray,
    lw_rad_W_per_m2: np.ndarray,
) -> None:
    """Plot and save a five-panel diagnostic figure for a snow scenario.

    Args:
        scenario_name: Identifier used in the figure title and filename.
        timesteps: Array of integer hour indices.
        results: Dictionary returned by _run_scenario.
        precip_mm_per_hr: Precipitation time series (mm/hr, for the bar chart).
        air_temp_C: Air temperature time series (°C).
        sw_rad_W_per_m2: Incoming shortwave radiation time series (W/m²).
        lw_rad_W_per_m2: Incoming longwave radiation time series (W/m²).
    """
    fig, axs = plt.subplots(5, 1, figsize=(15, 20), sharex=True)
    fig.suptitle(f"Snow Model Scenario: {scenario_name}", fontsize=16)

    # Panel 1: mass balance.
    axs[0].set_title("Snowpack Mass Balance")
    axs[0].plot(timesteps, results["swe_log"], label="SWE (m)", color="blue")
    axs[0].plot(
        timesteps,
        results["lw_log"],
        label="Liquid Water (m)",
        color="cyan",
        linestyle="--",
    )
    axs[0].set_ylabel("Water Equivalent (m)")
    axs[0].legend(loc="upper left")
    axs[0].grid(True)
    ax_precip = axs[0].twinx()
    ax_precip.bar(
        timesteps,
        precip_mm_per_hr,
        label="Precip (mm/hr)",
        color="gray",
        alpha=0.5,
        width=1.0,
    )
    ax_precip.set_ylabel("Precipitation (mm/hr)")
    ax_precip.legend(loc="upper right")

    # Panel 2: water fluxes.
    axs[1].set_title("Water Fluxes")
    axs[1].plot(
        timesteps,
        results["runoff_log"] * 1000,
        label="Runoff (mm/hr)",
        color="green",
    )
    axs[1].plot(
        timesteps,
        results["sublimation_log"] * 1000,
        label="Sublimation/Deposition (mm/hr)",
        color="purple",
        linestyle=":",
    )
    axs[1].plot(
        timesteps,
        results["refreezing_log"] * 1000,
        label="Refreezing (mm/hr)",
        color="red",
        linestyle="-.",
    )
    axs[1].plot(
        timesteps,
        results["melt_log"] * 1000,
        label="Melt (mm/hr)",
        color="orange",
        linestyle="--",
    )
    axs[1].set_ylabel("Water Flux (mm/hr)")
    axs[1].legend()
    axs[1].grid(True)

    # Panel 3: temperature.
    axs[2].set_title("Temperatures")
    axs[2].plot(timesteps, air_temp_C, label="Air Temp (°C)", color="red")
    axs[2].plot(
        timesteps,
        results["snow_temp_log"],
        label="Snow Temp (°C)",
        color="blue",
        linestyle="--",
    )
    axs[2].axhline(0, color="black", linestyle="--", linewidth=0.8)
    axs[2].set_ylabel("Temperature (°C)")
    axs[2].legend()
    axs[2].grid(True)

    # Panel 4: net radiation and sensible/latent heat.
    axs[3].set_title("Energy Fluxes")
    net_lw_log = lw_rad_W_per_m2 - results["upward_lw_log"]
    axs[3].plot(
        timesteps,
        results["absorbed_sw_log"],
        label="Absorbed SW (W/m²)",
        color="orange",
    )
    axs[3].plot(timesteps, net_lw_log, label="Net LW (W/m²)", color="magenta")
    axs[3].plot(
        timesteps,
        results["sensible_log"],
        label="Sensible Heat (W/m²)",
        color="red",
        linestyle="--",
    )
    axs[3].plot(
        timesteps,
        results["latent_log"],
        label="Latent Heat (W/m²)",
        color="cyan",
        linestyle=":",
    )
    net_energy = (
        results["absorbed_sw_log"]
        + net_lw_log
        + results["sensible_log"]
        + results["latent_log"]
    )
    axs[3].plot(
        timesteps,
        net_energy,
        label="Net Energy (W/m²)",
        color="black",
        linewidth=2,
    )
    axs[3].axhline(0, color="black", linestyle="-", linewidth=0.8)
    axs[3].set_ylabel("Energy Flux (W/m²)")
    axs[3].legend()
    axs[3].grid(True)

    # Panel 5: radiation components.
    axs[4].set_title("Radiation Components")
    axs[4].plot(timesteps, sw_rad_W_per_m2, label="Incoming SW (W/m²)", color="orange")
    axs[4].plot(
        timesteps,
        lw_rad_W_per_m2,
        label="Incoming LW (W/m²)",
        color="magenta",
        linestyle="--",
    )
    axs[4].plot(
        timesteps,
        -results["upward_lw_log"],
        label="Outgoing LW (W/m²)",
        color="purple",
        linestyle=":",
    )
    axs[4].axhline(0, color="black", linestyle="-", linewidth=0.8)
    axs[4].set_ylabel("Radiation (W/m²)")
    axs[4].legend()
    axs[4].grid(True)

    axs[-1].set_xlabel("Time (hours)")
    plt.tight_layout(rect=(0.0, 0.03, 1.0, 0.95))

    plot_path = (
        output_folder_snow / f"scenario_{scenario_name.replace(' ', '_').lower()}.png"
    )
    plt.savefig(plot_path)
    plt.close(fig)
    assert plot_path.exists()


def _vapor_pressure_Pa(dewpoint_C: np.ndarray) -> np.ndarray:
    """Compute saturation vapour pressure from dewpoint (Buck's equation, Pa).

    Args:
        dewpoint_C: Dewpoint temperature time series or scalar (°C).

    Returns:
        Vapour pressure (Pa).
    """
    return 610.94 * np.exp(17.625 * dewpoint_C / (243.04 + dewpoint_C))


def _verify_scenario_mass_balance(results: dict[str, np.ndarray]) -> None:
    """Verify mass balance and check for NaN values in scenario results.

    The mass balance equation is:
    DSWE + DLW = Precipitation - Runoff + Sublimation/Deposition

    Args:
        results: Dictionary of scenario results.

    Raises:
        ValueError: If mass balance is not closed or NaNs are found.
    """
    # 1. Check for NaN values in all logged arrays
    for key, arr in results.items():
        if isinstance(arr, np.ndarray):
            if np.any(np.isnan(arr)):
                raise ValueError(f"NaN values found in {key}")

    # 2. Verify mass balance
    # Total water at start (meters)
    initial_total_water_m = results["initial_total_water_m"]

    # Total water at end (meters)
    final_total_water_m = results["swe_log"][-1] + results["lw_log"][-1]

    # Cumulative fluxes (meters)
    total_precipitation_m = np.sum(results["precipitation_log"])
    total_runoff_m = np.sum(results["runoff_log"])
    total_sublimation_m = np.sum(results["sublimation_log"])

    # Change in storage
    delta_storage_m = final_total_water_m - initial_total_water_m

    # Net flux (precipitation - runoff + sublimation).
    # Note: sublimation_log is negative for loss, positive for deposition.
    net_flux_m = total_precipitation_m - total_runoff_m + total_sublimation_m

    # We use a strict tolerance for scenario tests.
    scenario_abs_tol = 1e-6

    # Check closure with a small absolute tolerance (meters)
    if not math.isclose(delta_storage_m, net_flux_m, abs_tol=scenario_abs_tol):
        raise ValueError(
            f"Mass balance not closed. Delta storage: {delta_storage_m}, "
            f"Net flux: {net_flux_m}, Difference: {delta_storage_m - net_flux_m}"
        )


def test_snowpack_development_scenario() -> None:
    """Snowpack should accumulate, partially melt, and generate runoff over 72 h."""
    n_hours = 72
    timesteps = np.arange(n_hours)

    # Diurnal temperature cycle that crosses zero — snow events at hours 10-14 and 40-44.
    air_temp_C = (5 * np.sin(2 * np.pi * (timesteps - 6) / 24) - 3).astype(np.float32)
    air_temp_C[40:45] += 3

    pr_series = np.zeros(n_hours, dtype=np.float32)
    pr_series[10:15] = np.float32(0.002 / 3.6)  # Convert mm/hr → kg/m²/s
    pr_series[40:45] = np.float32(0.003 / 3.6)

    sw_rad = np.maximum(0, 400 * np.sin(2 * np.pi * (timesteps - 6) / 24)).astype(
        np.float32
    )
    lw_rad = (280 + 40 * np.sin(2 * np.pi * (timesteps - 6) / 24 + np.pi / 2)).astype(
        np.float32
    )
    vapor_pressure = _vapor_pressure_Pa(air_temp_C - 2).astype(np.float32)

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C,
        sw_rad_series_W_per_m2=sw_rad,
        lw_rad_series_W_per_m2=lw_rad,
        vapor_pressure_series_Pa=vapor_pressure,
        air_pressure_Pa=np.float32(95000.0),
        wind_10m_m_per_s=np.float32(2.0),
        initial_swe_m=0.02,
        initial_snow_temperature_C=-2.0,
    )

    assert np.any(results["melt_log"] > 0), "Melt should occur during warm periods."
    assert np.any(results["runoff_log"] > 0), "Runoff should be generated."
    assert results["swe_log"][-1] >= 0.0

    _verify_scenario_mass_balance(results)

    _plot_scenario_results(
        scenario_name="snowpack_development",
        timesteps=timesteps,
        results=results,
        precip_mm_per_hr=pr_series * 3600.0,
        air_temp_C=air_temp_C,
        sw_rad_W_per_m2=sw_rad,
        lw_rad_W_per_m2=lw_rad,
    )


def test_extreme_sublimation_cooling_regression() -> None:
    """Test case to reproduce extreme negative temperatures due to sublimation.

    Regression test for a bug where sublimation on very thin snow layers
    driven by high wind speeds caused unphysical cooling below the air temperature floor.
    """
    # Initial conditions from user case 1
    swe_top_m = np.float64(9.492729532212252e-06)
    liquid_water_top_m = np.float64(0.0)
    # Very cold temperature to start with
    enthalpy_top_J_per_m2 = get_snow_enthalpy_from_temperature(
        swe_top_m, np.float32(-30.0)
    )
    density_top_kg_per_m3 = np.float32(200.0)

    swe_bottom_m = np.float64(0.0)
    liquid_water_bottom_m = np.float64(0.0)
    enthalpy_bottom_J_per_m2 = np.float32(0.0)
    density_bottom_kg_per_m3 = np.float32(300.0)

    # Atmospheric conditions: Extremely cold air and high wind
    air_temperature_C = np.float32(-50.0)
    vapor_pressure_air_Pa = np.float32(0.1)
    air_pressure_Pa = np.float32(80000.0)
    wind_10m_m_per_s = np.float32(30.0)

    rainfall_m_per_hour = np.float32(0.0)
    activate_layer_thickness_m = np.float32(0.1)

    T_init = get_snow_temperature_from_enthalpy(swe_top_m, enthalpy_top_J_per_m2)

    result = update_snow_mass_and_phase(
        rainfall_m_per_hour,
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
        air_temperature_C,
        vapor_pressure_air_Pa,
        air_pressure_Pa,
        wind_10m_m_per_s,
        activate_layer_thickness_m,
    )

    updated_swe_top = result[0]
    updated_enthalpy_top = result[2]

    if updated_swe_top > 1e-14:
        final_temp = get_snow_temperature_from_enthalpy(
            updated_swe_top, updated_enthalpy_top
        )
        # The logic should prevent it from going much below air temp unless it was already colder
        assert final_temp >= min(T_init, air_temperature_C) - 0.1

    # Case 2: Extreme sublimation forcing on thin SWE
    swe_top_m = np.float64(9.817802947509335e-06)
    # Start at -10C
    enthalpy_top_J_per_m2 = get_snow_enthalpy_from_temperature(
        swe_top_m, np.float32(-10.0)
    )
    air_temperature_C = np.float32(-10.0)
    wind_10m_m_per_s = np.float32(50.0)

    result = update_snow_mass_and_phase(
        rainfall_m_per_hour,
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
        air_temperature_C,
        vapor_pressure_air_Pa,
        air_pressure_Pa,
        wind_10m_m_per_s,
        activate_layer_thickness_m,
    )

    updated_swe_top = result[0]
    updated_enthalpy_top = result[2]

    if updated_swe_top > 1e-14:
        final_temp = get_snow_temperature_from_enthalpy(
            updated_swe_top, updated_enthalpy_top
        )
        # Should stay at the air temperature floor
        assert final_temp >= air_temperature_C - 1e-5


def test_snowpack_arctic_scenario() -> None:
    """Arctic cold snowpack should not significantly melt over 72 h."""
    n_hours = 72
    timesteps = np.arange(n_hours)

    air_temp_C = (-15 + 5 * np.sin(2 * np.pi * (timesteps - 6) / 24)).astype(np.float32)
    pr_series = np.zeros(n_hours, dtype=np.float32)
    pr_series[20:25] = np.float32(0.001 / 3.6)
    pr_series[50:55] = np.float32(0.0005 / 3.6)

    sw_rad = np.maximum(0, 100 * np.sin(2 * np.pi * (timesteps - 6) / 24)).astype(
        np.float32
    )
    lw_rad = (200 + 20 * np.sin(2 * np.pi * (timesteps - 6) / 24 + np.pi / 2)).astype(
        np.float32
    )
    vapor_pressure = _vapor_pressure_Pa(air_temp_C - 5).astype(np.float32)

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C,
        sw_rad_series_W_per_m2=sw_rad,
        lw_rad_series_W_per_m2=lw_rad,
        vapor_pressure_series_Pa=vapor_pressure,
        air_pressure_Pa=np.float32(101000.0),
        wind_10m_m_per_s=np.float32(3.0),
        initial_swe_m=0.1,
        initial_snow_temperature_C=-10.0,
    )

    assert np.sum(results["melt_log"]) < 0.001, "Negligible melt in Arctic conditions."
    assert np.all(results["runoff_log"] == 0.0), (
        "No runoff expected in Arctic conditions."
    )
    # SWE should stay roughly constant or grow slightly from snowfall.
    assert results["swe_log"][-1] >= results["swe_log"][0]

    _verify_scenario_mass_balance(results)

    _plot_scenario_results(
        scenario_name="snowpack_arctic",
        timesteps=timesteps,
        results=results,
        precip_mm_per_hr=pr_series * 3600.0,
        air_temp_C=air_temp_C,
        sw_rad_W_per_m2=sw_rad,
        lw_rad_W_per_m2=lw_rad,
    )


def test_snowpack_high_altitude_scenario() -> None:
    """High-altitude snowpack with strong radiation should lose mass over 72 h.

    Air between -8 and +8 degC: with the snow-cover albedo (Douville et al., 1995) a
    deep pack reflects most of the sunlight, so a colder scenario only melts and
    refreezes in the pack.
    """
    n_hours = 72
    timesteps = np.arange(n_hours)

    air_temp_C = (0 + 8 * np.sin(2 * np.pi * (timesteps - 6) / 24)).astype(np.float32)
    pr_series = np.zeros(n_hours, dtype=np.float32)
    pr_series[15:20] = np.float32(0.002 / 3.6)
    pr_series[45:50] = np.float32(0.001 / 3.6)

    sw_rad = np.maximum(0, 800 * np.sin(2 * np.pi * (timesteps - 6) / 24)).astype(
        np.float32
    )
    lw_rad = (250 + 30 * np.sin(2 * np.pi * (timesteps - 6) / 24 + np.pi / 2)).astype(
        np.float32
    )
    vapor_pressure = _vapor_pressure_Pa(air_temp_C - 3).astype(np.float32)

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C,
        sw_rad_series_W_per_m2=sw_rad,
        lw_rad_series_W_per_m2=lw_rad,
        vapor_pressure_series_Pa=vapor_pressure,
        air_pressure_Pa=np.float32(60000.0),
        wind_10m_m_per_s=np.float32(5.0),
        initial_swe_m=0.15,
        initial_snow_temperature_C=-5.0,
    )

    assert np.any(results["melt_log"] > 0), "Melt must occur with high radiation input."
    assert np.any(results["runoff_log"] > 0), "Runoff must be generated."
    assert results["swe_log"][-1] < results["swe_log"][0], (
        "Net SWE loss expected at high altitude."
    )

    _verify_scenario_mass_balance(results)

    _plot_scenario_results(
        scenario_name="snowpack_high_altitude",
        timesteps=timesteps,
        results=results,
        precip_mm_per_hr=pr_series * 3600.0,
        air_temp_C=air_temp_C,
        sw_rad_W_per_m2=sw_rad,
        lw_rad_W_per_m2=lw_rad,
    )


def test_complete_ablation_scenario() -> None:
    """Snowpack should fully ablate under steadily warming conditions over 48 h."""
    n_hours = 48
    timesteps = np.arange(n_hours)

    air_temp_C = np.linspace(2, 10, n_hours, dtype=np.float32)
    pr_series = np.zeros(n_hours, dtype=np.float32)

    sw_rad = np.maximum(0, 600 * np.sin(2 * np.pi * (timesteps - 6) / 24)).astype(
        np.float32
    )
    lw_rad = np.linspace(300, 350, n_hours, dtype=np.float32)
    vapor_pressure = _vapor_pressure_Pa(air_temp_C - 2).astype(np.float32)

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C,
        sw_rad_series_W_per_m2=sw_rad,
        lw_rad_series_W_per_m2=lw_rad,
        vapor_pressure_series_Pa=vapor_pressure,
        air_pressure_Pa=np.float32(98000.0),
        wind_10m_m_per_s=np.float32(3.0),
        initial_swe_m=0.05,
        initial_snow_temperature_C=-1.0,
    )

    ablation_steps = np.where(results["swe_log"] <= 1e-6)[0]
    assert len(ablation_steps) > 0, "Snowpack must fully ablate."
    # Once ablated, SWE must remain zero.
    assert np.all(results["swe_log"][ablation_steps[0] :] <= 1e-6), (
        "SWE must remain zero after full ablation."
    )

    _verify_scenario_mass_balance(results)

    _plot_scenario_results(
        scenario_name="complete_ablation",
        timesteps=timesteps,
        results=results,
        precip_mm_per_hr=pr_series * 3600.0,
        air_temp_C=air_temp_C,
        sw_rad_W_per_m2=sw_rad,
        lw_rad_W_per_m2=lw_rad,
    )


def test_deposition_scenario() -> None:
    """Mass should increase from deposition under cold, moist, calm conditions."""
    n_hours = 48
    timesteps = np.arange(n_hours)

    air_temp_C = np.full(n_hours, -8.0, dtype=np.float32)
    pr_series = np.zeros(n_hours, dtype=np.float32)
    sw_rad = np.zeros(n_hours, dtype=np.float32)
    lw_rad = np.full(n_hours, 220.0, dtype=np.float32)
    # Dewpoint above air temperature → supersaturated air → deposition.
    vapor_pressure = _vapor_pressure_Pa(air_temp_C + 2).astype(np.float32)

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C,
        sw_rad_series_W_per_m2=sw_rad,
        lw_rad_series_W_per_m2=lw_rad,
        vapor_pressure_series_Pa=vapor_pressure,
        air_pressure_Pa=np.float32(100000.0),
        wind_10m_m_per_s=np.float32(2.0),
        initial_swe_m=0.02,
        initial_snow_temperature_C=-10.0,
    )

    # Sublimation array: positive values indicate deposition (mass gain).
    assert np.any(results["sublimation_log"] > 0), (
        "Deposition expected under supersaturated conditions."
    )
    assert results["swe_log"][-1] > results["swe_log"][0], (
        "SWE must grow due to deposition."
    )

    _verify_scenario_mass_balance(results)

    _plot_scenario_results(
        scenario_name="deposition",
        timesteps=timesteps,
        results=results,
        precip_mm_per_hr=pr_series * 3600.0,
        air_temp_C=air_temp_C,
        sw_rad_W_per_m2=sw_rad,
        lw_rad_W_per_m2=lw_rad,
    )


def test_intermittent_snowfall_scenario() -> None:
    """Multiple snowfall events with intervening melt periods over 96 h.

    Snowfall events are placed during cold nighttime hours (t ≈ 2–6, 26–30,
    70–74) when the diurnal cycle is below 0 °C, so precipitation is classified
    as snow.  Melt occurs during the warmer daytime intervals.
    """
    n_hours = 96
    timesteps = np.arange(n_hours)

    # Diurnal cycle: minimum ≈ -7 °C at t=0, maximum ≈ +5 °C at t=12.
    air_temp_C = (6 * np.sin(2 * np.pi * (timesteps - 6) / 24) - 1).astype(np.float32)

    # Precipitation events placed in cold nighttime windows.
    pr_series = np.zeros(n_hours, dtype=np.float32)
    pr_series[2:7] = np.float32(0.001 / 3.6)  # First snowfall: hours 2-6 (~-6 °C)
    pr_series[26:31] = np.float32(0.0015 / 3.6)  # Second snowfall: hours 26-30 (~-7 °C)
    pr_series[70:75] = np.float32(0.002 / 3.6)  # Third snowfall: hours 70-74 (~-6 °C)

    sw_rad = np.maximum(0, 500 * np.sin(2 * np.pi * (timesteps - 6) / 24)).astype(
        np.float32
    )
    lw_rad = (290 + 50 * np.sin(2 * np.pi * (timesteps - 18) / 24)).astype(np.float32)
    vapor_pressure = _vapor_pressure_Pa(air_temp_C - 3).astype(np.float32)

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C,
        sw_rad_series_W_per_m2=sw_rad,
        lw_rad_series_W_per_m2=lw_rad,
        vapor_pressure_series_Pa=vapor_pressure,
        air_pressure_Pa=np.float32(96000.0),
        wind_10m_m_per_s=np.float32(2.5),
        initial_swe_m=0.0,
        initial_snow_temperature_C=0.0,
    )

    assert results["swe_log"][7] > 0.0, "SWE must be positive after first snowfall."
    assert results["swe_log"][31] > results["swe_log"][25], (
        "Second snowfall event must increase SWE."
    )
    # At least one melt-driven reduction in SWE must occur.
    assert np.any(results["swe_log"] < np.maximum.accumulate(results["swe_log"])), (
        "Melt should cause SWE to decrease after peak."
    )
    assert results["swe_log"][-1] == 0.0, (
        "Snow should not persist at the end due to low albedo of shallow snow."
    )

    _verify_scenario_mass_balance(results)

    _plot_scenario_results(
        scenario_name="intermittent_snowfall",
        timesteps=timesteps,
        results=results,
        precip_mm_per_hr=pr_series * 3600.0,
        air_temp_C=air_temp_C,
        sw_rad_W_per_m2=sw_rad,
        lw_rad_W_per_m2=lw_rad,
    )


def test_summer_no_deposition() -> None:
    """Test that snow deposition does not occur when temperature is above freezing."""
    n_hours = 48
    timesteps = np.arange(n_hours)

    # Force summer conditions with very high humidity to promote condensation
    air_temp_C = np.full(n_hours, 15.0, dtype=np.float32)
    pr_series = np.zeros(n_hours, dtype=np.float32)
    sw_rad = np.full(n_hours, 300.0, dtype=np.float32)
    lw_rad = np.full(n_hours, 350.0, dtype=np.float32)

    # High vapor pressure (near saturation at 15 C is ~1700 Pa)
    vapor_pressure = np.full(n_hours, 1600.0, dtype=np.float32)

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C,
        sw_rad_series_W_per_m2=sw_rad,
        lw_rad_series_W_per_m2=lw_rad,
        vapor_pressure_series_Pa=vapor_pressure,
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(2.0),
        initial_swe_m=0.0,
        initial_snow_temperature_C=0.0,
    )

    assert np.all(results["sublimation_log"] <= 0.0), (
        f"Deposition occurred during summer conditions! Max rate: {np.max(results['sublimation_log'])}"
    )


def test_glacier_ice_scenario() -> None:
    """Test melt cycles over 72 hours for a deep snowpack."""
    n_hours = 72
    timesteps = np.arange(n_hours)

    pr_series = np.zeros(n_hours, dtype=np.float32)
    air_temp_C = np.zeros(n_hours, dtype=np.float32)
    sw_rad = np.zeros(n_hours, dtype=np.float32)
    lw_rad = np.zeros(n_hours, dtype=np.float32)
    vapor_pressure = np.zeros(n_hours, dtype=np.float32)

    for t in timesteps:
        hour = int(t) % 24
        if hour < 12:
            pr_series[t] = np.float32(0.0005 / 3.6)
            air_temp_C[t] = -10.0 + hour * 0.5
            sw_rad[t] = 0.0
            lw_rad[t] = 250.0
            dewpoint = -12.0
        else:
            pr_series[t] = 0.0
            air_temp_C[t] = 5.0 + (hour - 12) * 0.5
            sw_rad[t] = 200.0 + (hour - 12) * 50.0
            lw_rad[t] = 300.0
            dewpoint = 2.0
        vapor_pressure[t] = 610.94 * np.exp(17.625 * dewpoint / (243.04 + dewpoint))

    results = _run_scenario(
        n_hours=n_hours,
        precip_kg_per_m2_per_s_series=pr_series,
        air_temp_series_C=air_temp_C.astype(np.float32),
        sw_rad_series_W_per_m2=sw_rad.astype(np.float32),
        lw_rad_series_W_per_m2=lw_rad.astype(np.float32),
        vapor_pressure_series_Pa=vapor_pressure.astype(np.float32),
        air_pressure_Pa=np.float32(70000.0),
        wind_10m_m_per_s=np.float32(2.0),
        initial_swe_m=20.0,
        initial_snow_temperature_C=-15.0,
        activate_layer_thickness_m=np.float32(2.0),
    )

    assert np.sum(results["melt_log"]) > 0, "Melt must occur in glacier scenario."
    assert results["swe_log"][-1] > results["swe_log"][0], (
        "Net SWE gain expected for glacier under diurnal melt forcing due to high protective albedo."
    )

    _plot_scenario_results(
        scenario_name="glacier_ice",
        timesteps=timesteps,
        results=results,
        precip_mm_per_hr=pr_series * 3600.0,
        air_temp_C=air_temp_C.astype(np.float32),
        sw_rad_W_per_m2=sw_rad.astype(np.float32),
        lw_rad_W_per_m2=lw_rad.astype(np.float32),
    )


def test_thin_snow_pack_complete_melting() -> None:
    """Test that thin snowpacks melt completely without leaving residual trace snow."""
    thin_swe_values: list[float] = [1.0e-5, 1.0e-6, 1.0e-7]

    for thin_swe in thin_swe_values:
        initial_swe_m: np.float64 = np.float64(thin_swe)
        # Surplus positive enthalpy well exceeding the latent heat needed to melt the thin snow
        melt_enthalpy_J_per_m2: np.float32 = np.float32(
            np.float64(thin_swe)
            * np.float64(RHO_WATER_KG_PER_M3)
            * np.float64(LATENT_HEAT_FUSION_J_PER_KG)
            * 2.0
        )

        (
            swe_top_m,
            liquid_water_top_m,
            enthalpy_top_J_per_m2,
            density_top_kg_per_m3,
            swe_bottom_m,
            liquid_water_bottom_m,
            enthalpy_bottom_J_per_m2,
            density_bottom_kg_per_m3,
            snow_melt_m_per_hour,
            melt_runoff_m_per_hour,
            _rainfall_m_per_hour,
            sublimation_m_per_hour,
            _refreezing_m_per_hour,
        ) = update_snow_mass_and_phase(
            rainfall_m_per_hour=np.float32(0.0),
            swe_top_m=initial_swe_m,
            liquid_water_top_m=np.float64(0.0),
            enthalpy_top_J_per_m2=melt_enthalpy_J_per_m2,
            density_top_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
            swe_bottom_m=np.float64(0.0),
            liquid_water_bottom_m=np.float64(0.0),
            enthalpy_bottom_J_per_m2=np.float32(0.0),
            density_bottom_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
            air_temperature_C=np.float32(5.0),
            vapor_pressure_air_Pa=np.float32(800.0),
            air_pressure_Pa=np.float32(101325.0),
            wind_10m_m_per_s=np.float32(0.0),
            activate_layer_thickness_m=np.float32(0.2),
        )

        assert swe_top_m == 0.0, (
            f"Top SWE should be 0.0 for initial SWE {thin_swe}, got {swe_top_m}"
        )
        assert swe_bottom_m == 0.0
        assert liquid_water_top_m == 0.0
        assert liquid_water_bottom_m == 0.0
        assert enthalpy_top_J_per_m2 == np.float32(0.0)
        assert enthalpy_bottom_J_per_m2 == np.float32(0.0)
        assert density_top_kg_per_m3 == FRESH_SNOW_DENSITY_KG_PER_M3
        assert density_bottom_kg_per_m3 == FRESH_SNOW_DENSITY_KG_PER_M3
        assert math.isclose(
            float(melt_runoff_m_per_hour),
            thin_swe + float(sublimation_m_per_hour),
            abs_tol=1e-12,
        )


def test_thin_snow_pack_sublimation_scaled_by_snow_cover() -> None:
    """Test that a snow trace sublimates in proportion to the ground it covers."""
    initial_swe_m: np.float64 = np.float64(1.0e-5)
    enthalpy_initial: np.float32 = get_snow_enthalpy_from_temperature(
        initial_swe_m, np.float32(-5.0)
    )

    (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        _liquid_water_bottom_m,
        _enthalpy_bottom_J_per_m2,
        _density_bottom_kg_per_m3,
        _snow_melt_m_per_hour,
        _melt_runoff_m_per_hour,
        _rainfall_m_per_hour,
        applied_sublimation_m_per_hour,
        _refreezing_m_per_hour,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(0.0),
        swe_top_m=initial_swe_m,
        liquid_water_top_m=np.float64(0.0),
        enthalpy_top_J_per_m2=enthalpy_initial,
        density_top_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        swe_bottom_m=np.float64(0.0),
        liquid_water_bottom_m=np.float64(0.0),
        enthalpy_bottom_J_per_m2=np.float32(0.0),
        density_bottom_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        air_temperature_C=np.float32(-5.0),
        vapor_pressure_air_Pa=np.float32(50.0),  # Very dry air driving high sublimation
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(10.0),  # Strong wind
        activate_layer_thickness_m=np.float32(0.2),
    )

    _, full_cover_sublimation_m_per_hour = calculate_latent_heat_flux_and_sublimation(
        np.float32(-5.0),
        np.float32(-5.0),
        np.float32(50.0),
        np.float32(101325.0),
        np.float32(10.0),
    )
    # Snow at air temperature cannot be cooled further by sublimation, so at most the
    # covered fraction of the full-cover rate sublimates.
    snow_cover_fraction = float(get_snow_cover_fraction(np.float32(initial_swe_m)))
    assert (
        float(full_cover_sublimation_m_per_hour) * snow_cover_fraction
        <= float(applied_sublimation_m_per_hour)
        <= 0.0
    )
    assert 0.0 < swe_top_m <= initial_swe_m
    assert math.isclose(
        swe_top_m, initial_swe_m + applied_sublimation_m_per_hour, rel_tol=1e-6
    )
    assert swe_bottom_m == 0.0
    assert liquid_water_top_m == 0.0


def test_snow_trace_above_freezing_condenses_little() -> None:
    """Test that condensation onto a snow trace in warm humid air stays below its mass.

    Rain and snow fall together between about -1 and +3 degC, so traces of wet snow
    lie on warm ground during rain. Vapour condenses only on the covered part.
    """
    initial_swe_m: np.float64 = np.float64(1.0e-5)
    outputs = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(0.0),
        swe_top_m=initial_swe_m,
        liquid_water_top_m=np.float64(0.0),
        enthalpy_top_J_per_m2=np.float32(0.0),
        density_top_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        swe_bottom_m=np.float64(0.0),
        liquid_water_bottom_m=np.float64(0.0),
        enthalpy_bottom_J_per_m2=np.float32(0.0),
        density_bottom_kg_per_m3=FRESH_SNOW_DENSITY_KG_PER_M3,
        air_temperature_C=np.float32(3.0),
        vapor_pressure_air_Pa=np.float32(719.0),  # 95 % relative humidity
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(5.0),
        activate_layer_thickness_m=np.float32(0.2),
    )
    condensation_m_per_hour = float(outputs[11])
    assert condensation_m_per_hour > 0.0
    assert condensation_m_per_hour < 0.05 * initial_swe_m


def test_thin_snow_freeze_thaw_cycling_stability() -> None:
    """Test freeze-thaw cycling stability for a thin snowpack."""
    swe_top: np.float64 = np.float64(0.001)
    lw_top: np.float64 = np.float64(0.0)
    enthalpy_top: np.float32 = get_snow_enthalpy_from_temperature(
        swe_top, np.float32(-2.0)
    )
    density_top: np.float32 = FRESH_SNOW_DENSITY_KG_PER_M3
    swe_bottom: np.float64 = np.float64(0.0)
    lw_bottom: np.float64 = np.float64(0.0)
    enthalpy_bottom: np.float32 = np.float32(0.0)
    density_bottom: np.float32 = FRESH_SNOW_DENSITY_KG_PER_M3

    cumulative_runoff_m: np.float64 = np.float64(0.0)
    cumulative_sublimation_m: np.float64 = np.float64(0.0)
    initial_total_water: np.float64 = swe_top

    # Run 24 hourly steps alternating air temperature between -3C and +3C
    for hour in range(24):
        air_temp: np.float32 = np.float32(3.0 if (hour % 6 < 3) else -3.0)
        (
            swe_top,
            lw_top,
            enthalpy_top,
            density_top,
            swe_bottom,
            lw_bottom,
            enthalpy_bottom,
            density_bottom,
            _melt,
            runoff,
            _rain,
            sublimation,
            _refreeze,
        ) = update_snow_mass_and_phase(
            rainfall_m_per_hour=np.float32(0.0),
            swe_top_m=swe_top,
            liquid_water_top_m=lw_top,
            enthalpy_top_J_per_m2=enthalpy_top,
            density_top_kg_per_m3=density_top,
            swe_bottom_m=swe_bottom,
            liquid_water_bottom_m=lw_bottom,
            enthalpy_bottom_J_per_m2=enthalpy_bottom,
            density_bottom_kg_per_m3=density_bottom,
            air_temperature_C=air_temp,
            vapor_pressure_air_Pa=np.float32(400.0),
            air_pressure_Pa=np.float32(101325.0),
            wind_10m_m_per_s=np.float32(1.0),
            activate_layer_thickness_m=np.float32(0.2),
        )
        cumulative_runoff_m += np.float64(runoff)
        cumulative_sublimation_m += np.float64(sublimation)

        assert np.isfinite(swe_top)
        assert np.isfinite(lw_top)
        assert np.isfinite(enthalpy_top)
        assert np.isfinite(density_top)
        assert swe_top >= 0.0
        assert lw_top >= 0.0

    current_total_water: np.float64 = (
        swe_top
        + lw_top
        + swe_bottom
        + lw_bottom
        + cumulative_runoff_m
        - cumulative_sublimation_m
    )
    assert math.isclose(
        float(initial_total_water), float(current_total_water), abs_tol=1e-10
    )


def test_two_layer_to_single_layer_to_zero_transition() -> None:
    """Test transition from two layers to a single layer and complete melt."""
    swe_top: np.float64 = np.float64(0.05)
    swe_bottom: np.float64 = np.float64(0.02)
    lw_top: np.float64 = np.float64(0.002)
    lw_bottom: np.float64 = np.float64(0.001)
    enthalpy_top: np.float32 = np.float32(0.0)
    enthalpy_bottom: np.float32 = np.float32(0.0)
    density_top: np.float32 = np.float32(200.0)
    density_bottom: np.float32 = np.float32(250.0)

    initial_total_water: np.float64 = swe_top + swe_bottom + lw_top + lw_bottom
    cumulative_runoff_m: np.float64 = np.float64(0.0)

    # Step 1: Melt bottom layer partially
    enthalpy_bottom = np.float32(
        0.015 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG
    )
    (
        swe_top,
        lw_top,
        enthalpy_top,
        density_top,
        swe_bottom,
        lw_bottom,
        enthalpy_bottom,
        density_bottom,
        _melt,
        runoff,
        _rain,
        _sub,
        _refreeze,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(0.0),
        swe_top_m=swe_top,
        liquid_water_top_m=lw_top,
        enthalpy_top_J_per_m2=enthalpy_top,
        density_top_kg_per_m3=density_top,
        swe_bottom_m=swe_bottom,
        liquid_water_bottom_m=lw_bottom,
        enthalpy_bottom_J_per_m2=enthalpy_bottom,
        density_bottom_kg_per_m3=density_bottom,
        air_temperature_C=np.float32(5.0),
        vapor_pressure_air_Pa=np.float32(611.15),
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(0.0),
        activate_layer_thickness_m=np.float32(0.2),
    )
    cumulative_runoff_m += np.float64(runoff)

    # Step 2: Melt the rest of the bottom layer and thin the top layer
    enthalpy_top = np.float32(0.03 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG)
    enthalpy_bottom = np.float32(
        0.05 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG
    )
    (
        swe_top,
        lw_top,
        enthalpy_top,
        density_top,
        swe_bottom,
        lw_bottom,
        enthalpy_bottom,
        density_bottom,
        _melt,
        runoff,
        _rain,
        _sub,
        _refreeze,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(0.0),
        swe_top_m=swe_top,
        liquid_water_top_m=lw_top,
        enthalpy_top_J_per_m2=enthalpy_top,
        density_top_kg_per_m3=density_top,
        swe_bottom_m=swe_bottom,
        liquid_water_bottom_m=lw_bottom,
        enthalpy_bottom_J_per_m2=enthalpy_bottom,
        density_bottom_kg_per_m3=density_bottom,
        air_temperature_C=np.float32(5.0),
        vapor_pressure_air_Pa=np.float32(611.15),
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(0.0),
        activate_layer_thickness_m=np.float32(0.2),
    )
    cumulative_runoff_m += np.float64(runoff)
    assert swe_bottom == 0.0
    assert lw_bottom == 0.0  # Bottom layer must have completely drained

    # Step 3: Melt the remaining top layer completely
    enthalpy_top = np.float32(0.10 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG)
    (
        swe_top,
        lw_top,
        enthalpy_top,
        density_top,
        swe_bottom,
        lw_bottom,
        enthalpy_bottom,
        density_bottom,
        _melt,
        runoff,
        _rain,
        _sub,
        _refreeze,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(0.0),
        swe_top_m=swe_top,
        liquid_water_top_m=lw_top,
        enthalpy_top_J_per_m2=enthalpy_top,
        density_top_kg_per_m3=density_top,
        swe_bottom_m=swe_bottom,
        liquid_water_bottom_m=lw_bottom,
        enthalpy_bottom_J_per_m2=enthalpy_bottom,
        density_bottom_kg_per_m3=density_bottom,
        air_temperature_C=np.float32(5.0),
        vapor_pressure_air_Pa=np.float32(611.15),
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(0.0),
        activate_layer_thickness_m=np.float32(0.2),
    )
    cumulative_runoff_m += np.float64(runoff)

    assert swe_top == 0.0
    assert lw_top == 0.0
    assert swe_bottom == 0.0
    assert lw_bottom == 0.0
    assert density_top == FRESH_SNOW_DENSITY_KG_PER_M3
    assert density_bottom == FRESH_SNOW_DENSITY_KG_PER_M3
    assert math.isclose(
        float(initial_total_water), float(cumulative_runoff_m), abs_tol=1e-7
    )


def test_deep_snowpack_liquid_water_retention_and_bottom_refreezing() -> None:
    """Test liquid water retention and refreezing in the bottom snow layer."""
    swe_top: np.float64 = np.float64(0.05)
    swe_bottom: np.float64 = np.float64(0.50)  # 500 mm SWE in bottom layer
    lw_top: np.float64 = np.float64(0.0)
    lw_bottom: np.float64 = np.float64(0.0)

    # Cold bottom snow at -5C
    enthalpy_top: np.float32 = np.float32(0.0)
    enthalpy_bottom: np.float32 = get_snow_enthalpy_from_temperature(
        swe_bottom, np.float32(-5.0)
    )
    density_top: np.float32 = FRESH_SNOW_DENSITY_KG_PER_M3
    density_bottom: np.float32 = np.float32(300.0)

    # Apply 20 mm of surface melt in top layer
    enthalpy_top = np.float32(0.020 * RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG)

    (
        swe_top,
        lw_top,
        _enthalpy_top,
        _density_top,
        swe_bottom,
        lw_bottom,
        enthalpy_bottom,
        _density_bottom,
        snow_melt_m_per_hour,
        melt_runoff_m_per_hour,
        _rainfall_m_per_hour,
        _sublimation_m_per_hour,
        refreezing_m_per_hour,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=np.float32(0.0),
        swe_top_m=swe_top,
        liquid_water_top_m=lw_top,
        enthalpy_top_J_per_m2=enthalpy_top,
        density_top_kg_per_m3=density_top,
        swe_bottom_m=swe_bottom,
        liquid_water_bottom_m=lw_bottom,
        enthalpy_bottom_J_per_m2=enthalpy_bottom,
        density_bottom_kg_per_m3=density_bottom,
        air_temperature_C=np.float32(0.0),
        vapor_pressure_air_Pa=np.float32(611.15),
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(0.0),
        activate_layer_thickness_m=np.float32(0.2),
    )

    # 1. Melt occurred at surface
    assert snow_melt_m_per_hour > np.float32(0.0)
    # 2. Liquid refreezes in the cold bottom layer.
    assert refreezing_m_per_hour > np.float32(0.0)
    # 3. Liquid water is retained in the bottom layer
    assert lw_bottom > 0.0
    # 4. Bottom layer capacity is not exceeded, so runoff is zero.
    assert melt_runoff_m_per_hour == np.float32(0.0)


def test_snow_density_capped_at_ice_density() -> None:
    """Test that snow density is capped at maximum ice density (917 kg/m³)."""
    huge_overburden_Pa: np.float32 = np.float32(100_000.0)

    # Density already at or above cap must be strictly clamped
    clamped_density: np.float32 = compact_snow_density(
        np.float32(920.0), np.float32(-1.0), huge_overburden_Pa
    )
    assert clamped_density == MAX_SNOW_DENSITY_KG_PER_M3

    # Density at 917 must stay at 917
    at_cap_density: np.float32 = compact_snow_density(
        MAX_SNOW_DENSITY_KG_PER_M3, np.float32(-1.0), huge_overburden_Pa
    )
    assert at_cap_density == MAX_SNOW_DENSITY_KG_PER_M3

    # Test mix_snow_properties density cap and empty reset
    total_swe, mixed_density, _ = mix_snow_properties(
        swe_1_m=np.float64(1.0),
        density_1_kg_per_m3=np.float32(950.0),
        liquid_1_m=np.float64(0.0),
        swe_2_m=np.float64(1.0),
        density_2_kg_per_m3=np.float32(950.0),
        liquid_2_m=np.float64(0.0),
    )
    assert mixed_density <= MAX_SNOW_DENSITY_KG_PER_M3

    # Reset when total SWE is 0
    _total_swe, empty_density, _ = mix_snow_properties(
        swe_1_m=np.float64(0.0),
        density_1_kg_per_m3=np.float32(800.0),
        liquid_1_m=np.float64(0.0),
        swe_2_m=np.float64(0.0),
        density_2_kg_per_m3=np.float32(800.0),
        liquid_2_m=np.float64(0.0),
    )
    assert empty_density == FRESH_SNOW_DENSITY_KG_PER_M3


def test_rain_on_snow_thermal_advection() -> None:
    """Test that warm rain advects sensible heat into snow and induces melt."""
    swe_top: np.float64 = np.float64(0.05)
    swe_bottom: np.float64 = np.float64(0.0)
    lw_top: np.float64 = np.float64(0.0)
    lw_bottom: np.float64 = np.float64(0.0)
    enthalpy_top: np.float32 = np.float32(0.0)
    enthalpy_bottom: np.float32 = np.float32(0.0)
    density_top: np.float32 = FRESH_SNOW_DENSITY_KG_PER_M3
    density_bottom: np.float32 = FRESH_SNOW_DENSITY_KG_PER_M3

    # Warm rain at 10 °C, 10 mm/h
    rain_rate_m_hr: np.float32 = np.float32(0.01)
    air_temp_C: np.float32 = np.float32(10.0)

    (
        swe_top,
        lw_top,
        _enthalpy_top,
        _density_top,
        _swe_bottom,
        _lw_bottom,
        _enthalpy_bottom,
        _density_bottom,
        snow_melt_m_per_hour,
        _runoff,
        _rain,
        _sublimation,
        _refreezing,
    ) = update_snow_mass_and_phase(
        rainfall_m_per_hour=rain_rate_m_hr,
        swe_top_m=swe_top,
        liquid_water_top_m=lw_top,
        enthalpy_top_J_per_m2=enthalpy_top,
        density_top_kg_per_m3=density_top,
        swe_bottom_m=swe_bottom,
        liquid_water_bottom_m=lw_bottom,
        enthalpy_bottom_J_per_m2=enthalpy_bottom,
        density_bottom_kg_per_m3=density_bottom,
        air_temperature_C=air_temp_C,
        vapor_pressure_air_Pa=np.float32(611.15),
        air_pressure_Pa=np.float32(101325.0),
        wind_10m_m_per_s=np.float32(0.0),
        activate_layer_thickness_m=np.float32(0.2),
    )

    # Expected sensible heat: Q = 0.01 m * 1000 kg/m3 * 4186 J/kg/K * 10 K = 418,600 J/m2
    # Expected melt = Q / (1000 * 334,000) = 0.00125329 m (~1.25 mm)
    expected_melt_m = float(
        rain_rate_m_hr
        * RHO_WATER_KG_PER_M3
        * SPECIFIC_HEAT_CAPACITY_WATER_J_PER_KG_K
        * air_temp_C
        / (RHO_WATER_KG_PER_M3 * LATENT_HEAT_FUSION_J_PER_KG)
    )
    assert math.isclose(float(snow_melt_m_per_hour), expected_melt_m, rel_tol=1e-4)
    assert math.isclose(float(swe_top), 0.05 - expected_melt_m, rel_tol=1e-4)


def test_get_snow_cover_fraction() -> None:
    """Snow cover follows SWE / (SWE + 10 mm) (Douville et al., 1995, eq. 7)."""
    assert get_snow_cover_fraction(np.float32(0.0)) == 0.0
    assert math.isclose(get_snow_cover_fraction(np.float32(0.010)), 0.5, rel_tol=1e-6)
    assert math.isclose(get_snow_cover_fraction(np.float32(0.090)), 0.9, rel_tol=1e-6)
    # negative SWE from round-off counts as no snow
    assert get_snow_cover_fraction(np.float32(-1e-9)) == 0.0


def test_snow_albedo_blend_follows_snow_cover() -> None:
    """At 10 mm SWE the surface albedo is halfway between soil and snow."""
    soil_albedo: np.float32 = np.float32(0.2)
    snow_albedo: np.float32 = np.float32(0.8)
    shortwave_W_per_m2: np.float32 = np.float32(500.0)
    arguments: dict = {
        "longwave_radiation_W_per_m2": np.float32(300.0),
        "snow_temperature_C": np.float32(-5.0),
        "leaf_area_index": np.float32(0.0),
        "air_temperature_K": np.float32(268.15),
        "soil_albedo": soil_albedo,
        "snow_albedo": snow_albedo,
    }
    # The shortwave part of net radiation is (1 - albedo) * shortwave, so the
    # difference between two shortwave inputs isolates the albedo.
    net_with_sun, _ = calculate_snow_net_radiation_flux(
        shortwave_radiation_W_per_m2=shortwave_W_per_m2,
        total_snow_water_equivalent_m=np.float32(0.010),
        **arguments,
    )
    net_without_sun, _ = calculate_snow_net_radiation_flux(
        shortwave_radiation_W_per_m2=np.float32(0.0),
        total_snow_water_equivalent_m=np.float32(0.010),
        **arguments,
    )
    surface_albedo: float = 1.0 - float(net_with_sun - net_without_sun) / float(
        shortwave_W_per_m2
    )
    assert math.isclose(surface_albedo, 0.5, rel_tol=1e-4)


def test_snow_radiation_canopy_shading() -> None:
    """Test that canopy attenuates solar radiation and adds thermal longwave emission to snow."""
    sw_in: np.float32 = np.float32(600.0)
    lw_in: np.float32 = np.float32(300.0)
    snow_temp_C: np.float32 = np.float32(-5.0)
    swe_m: np.float32 = np.float32(0.1)

    # Open sky (LAI = 0)
    net_rad_open, _ = calculate_snow_net_radiation_flux(
        shortwave_radiation_W_per_m2=sw_in,
        longwave_radiation_W_per_m2=lw_in,
        snow_temperature_C=snow_temp_C,
        total_snow_water_equivalent_m=swe_m,
        leaf_area_index=np.float32(0.0),
        air_temperature_K=np.float32(273.15),
        soil_albedo=np.float32(0.2),
        snow_albedo=np.float32(0.9),
    )

    # Forest canopy (LAI = 4.0)
    net_rad_shaded, _ = calculate_snow_net_radiation_flux(
        shortwave_radiation_W_per_m2=sw_in,
        longwave_radiation_W_per_m2=lw_in,
        snow_temperature_C=snow_temp_C,
        total_snow_water_equivalent_m=swe_m,
        leaf_area_index=np.float32(4.0),
        air_temperature_K=np.float32(273.15),
        soil_albedo=np.float32(0.2),
        snow_albedo=np.float32(0.9),
    )

    # Shaded snow receives less net radiation during high solar periods
    assert net_rad_open > net_rad_shaded


def test_snow_temperature_clamped_below_minus_100() -> None:
    """Test that extreme negative snow enthalpy clamps to -100°C."""
    swe_m: np.float64 = np.float64(0.001)
    # Extremely negative enthalpy that would give -10,000°C
    very_negative_enthalpy: np.float32 = np.float32(-2.0e7)
    temp: np.float32 = get_snow_temperature_from_enthalpy(swe_m, very_negative_enthalpy)
    assert temp == np.float32(-100.0)


def test_sublimation_clamped_below_minus_100() -> None:
    """Test that calculate_latent_heat_flux_and_sublimation clamps when T < -100°C."""
    for test_temp in [np.float32(-101.0), np.float32(-150.0), np.float32(-5000.0)]:
        latent_flux, subl_rate = calculate_latent_heat_flux_and_sublimation(
            air_temperature_C=np.float32(-5.0),
            snow_surface_temperature_C=test_temp,
            vapor_pressure_air_Pa=np.float32(300.0),
            air_pressure_Pa=np.float32(101325.0),
            wind_10m_m_per_s=np.float32(3.0),
        )
        assert np.isfinite(latent_flux)
        assert np.isfinite(subl_rate)


def test_update_snow_albedo() -> None:
    """Test snow albedo aging (Douville et al., 1995): decay, refresh and reset."""
    from geb.hydrology.landsurface.snow_glaciers import (
        SNOW_ALBEDO_FRESH,
        SNOW_ALBEDO_MIN,
        update_snow_albedo,
    )

    day = np.float32(86400.0)
    swe = np.float32(0.1)
    # Dry snow darkens linearly by 0.008 per day.
    dry = update_snow_albedo(np.float32(0.85), np.float32(0.0), swe, False, day)
    np.testing.assert_allclose(dry, 0.842, rtol=1e-5)
    # Melting snow decays exponentially towards the minimum.
    wet = update_snow_albedo(np.float32(0.85), np.float32(0.0), swe, True, day)
    np.testing.assert_allclose(wet, 0.5 + 0.35 * np.exp(-0.24), rtol=1e-5)
    assert wet < dry
    # Ten days of melt end close to, but not below, the minimum.
    albedo = np.float32(0.85)
    for _ in range(240):
        albedo = update_snow_albedo(albedo, np.float32(0.0), swe, True, day / 24)
    assert SNOW_ALBEDO_MIN <= albedo < 0.6
    # 10 mm of fresh snow restores the fresh-snow albedo.
    refreshed = update_snow_albedo(albedo, np.float32(0.01), swe, False, day / 24)
    np.testing.assert_allclose(refreshed, SNOW_ALBEDO_FRESH, rtol=1e-5)
    # Without snow the albedo resets.
    assert (
        update_snow_albedo(
            np.float32(0.6), np.float32(0.0), np.float32(0.0), False, day
        )
        == SNOW_ALBEDO_FRESH
    )


def test_redistribute_snow_along_drainage_direction() -> None:
    """Test that snow above the holding capacity moves downslope and mass is conserved."""
    from geb.hydrology.landsurface.snow_glaciers import (
        get_snow_holding_capacity_m,
        redistribute_snow_along_drainage_direction,
    )

    # Three grid cells in a chain 0 -> 1 -> 2 (outlet); cell 1 has two HRUs.
    grid_to_HRU = np.array([1, 3, 4], dtype=np.int32)
    upstream_to_downstream = np.array([0, 1, 2], dtype=np.int32)
    downstream_cell = np.array([1, 2, 2], dtype=np.int32)
    area = np.array([100.0, 50.0, 50.0, 100.0], dtype=np.float32)
    capacity = np.array([0.1, 0.1, 0.5, 2.0], dtype=np.float32)
    swe = np.array([[0.4, 0.6], [0.0, 0.0], [0.1, 0.0], [0.0, 0.0]], dtype=np.float64)
    enthalpy = np.array(
        [[-100.0, -300.0], [0.0, 0.0], [0.0, 0.0], [0.0, 0.0]], dtype=np.float32
    )
    mass_before = (swe.sum(axis=1) * area).sum()
    enthalpy_before = (enthalpy.sum(axis=1) * area).sum()

    moved = redistribute_snow_along_drainage_direction(
        swe,
        enthalpy,
        capacity,
        area,
        grid_to_HRU,
        upstream_to_downstream,
        downstream_cell,
    )

    np.testing.assert_allclose((swe.sum(axis=1) * area).sum(), mass_before)
    np.testing.assert_allclose(
        (enthalpy.sum(axis=1) * area).sum(), enthalpy_before, rtol=1e-5
    )
    np.testing.assert_allclose(moved, 90.0)  # 0.9 m on 100 m2 left HRU 0
    np.testing.assert_allclose(swe[0].sum(), 0.1)  # trimmed to capacity
    np.testing.assert_allclose(swe[1].sum(), 0.1)  # cell 1 filled to capacity
    np.testing.assert_allclose(swe[2].sum(), 0.5)
    # 90 m3 arrives in cell 1, which has room for 5 + 20 m3; the rest reaches cell 2.
    np.testing.assert_allclose(swe[3].sum(), 0.65)
    # Steep slopes hold less snow than gentle ones, never more than the maximum.
    capacity = get_snow_holding_capacity_m(
        np.array([0.0, 0.3, 1.0], dtype=np.float32), 2.0
    )
    assert capacity[0] == 2.0 and capacity[2] < capacity[1] <= 2.0
