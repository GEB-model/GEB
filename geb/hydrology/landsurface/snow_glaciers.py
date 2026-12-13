"""Functions to calculate snow accumulation and melt."""

import numpy as np
from numba import njit

from geb.geb_types import ArrayFloat32, ArrayInt32, TwoDArrayFloat32, TwoDArrayFloat64
from geb.numba_config import NUMBA_CACHE

from .constants import (
    KELVIN_OFFSET,
    LATENT_HEAT_FUSION_J_PER_KG,
    LATENT_HEAT_SUBLIMATION_J_PER_KG,
    LATENT_HEAT_VAPORIZATION_J_PER_KG,
    MAX_SNOW_DENSITY_KG_PER_M3,
    RHO_WATER_KG_PER_M3,
    SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K,
    SPECIFIC_HEAT_CAPACITY_WATER_J_PER_KG_K,
)
from .energy import (
    calculate_aerodynamic_conductance_W_per_m2_K,
    get_snow_cover_fraction,
)

# Max top-layer SWE that can accumulate before excess flows to the bottom
MAX_TOP_LAYER_SWE_M: np.float64 = np.float64(0.05)

# Upper bound on the refreezing in a snow layer in one hour (m), which keeps a thick
# active layer from freezing all its liquid water in one time step.
MAX_REFREEZING_RATE_M_PER_HOUR: np.float32 = np.float32(0.01)

# Density of newly fallen snow (kg/m³).
FRESH_SNOW_DENSITY_KG_PER_M3: np.float32 = np.float32(100.0)

# Gravitational acceleration (m/s²).
GRAVITY_M_PER_S2: np.float32 = np.float32(9.81)

# Floating point epsilon for mass balance checks.
EPSILON_M: np.float64 = np.float64(1e-14)


@njit(cache=NUMBA_CACHE, inline="always")
def get_snow_depth_m(
    snow_water_equivalent_top_m: np.float64,
    snow_density_top_kg_per_m3: np.float32,
    snow_water_equivalent_bottom_m: np.float64,
    snow_density_bottom_kg_per_m3: np.float32,
) -> np.float32:
    """Depth of the two-layer snowpack (m).

    Args:
        snow_water_equivalent_top_m: Snow water equivalent of the top layer (m).
        snow_density_top_kg_per_m3: Density of the top layer (kg/m3).
        snow_water_equivalent_bottom_m: Snow water equivalent of the bottom layer (m).
        snow_density_bottom_kg_per_m3: Density of the bottom layer (kg/m3).

    Returns:
        Snow depth (m).
    """
    return np.float32(
        snow_water_equivalent_top_m * RHO_WATER_KG_PER_M3 / snow_density_top_kg_per_m3
        + snow_water_equivalent_bottom_m
        * RHO_WATER_KG_PER_M3
        / snow_density_bottom_kg_per_m3
    )


@njit(cache=NUMBA_CACHE, inline="always")
def get_snow_enthalpy_from_temperature(
    snow_water_equivalent_m: np.float64,
    snow_temperature_C: np.float32,
) -> np.float32:
    """Convert snow temperature to bulk snow enthalpy.

    Args:
        snow_water_equivalent_m: Snow water equivalent of the frozen snowpack (m).
        snow_temperature_C: Bulk snow temperature (°C).

    Returns:
        Bulk snow enthalpy (J/m²).
    """
    snow_mass_kg_per_m2: np.float64 = snow_water_equivalent_m * RHO_WATER_KG_PER_M3
    bounded_temperature_C: np.float32 = min(np.float32(0.0), snow_temperature_C)
    return np.float32(
        snow_mass_kg_per_m2
        * SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K
        * bounded_temperature_C
    )


@njit(cache=NUMBA_CACHE, inline="always")
def get_snow_temperature_from_enthalpy(
    snow_water_equivalent_m: np.float64,
    snow_enthalpy_J_per_m2: np.float32,
) -> np.float32:
    """Diagnose bulk snow temperature from snow enthalpy.

    Args:
        snow_water_equivalent_m: Snow water equivalent of the frozen snowpack (m).
        snow_enthalpy_J_per_m2: Bulk snow enthalpy (J/m²).

    Returns:
        Bulk snow temperature (°C).
    """
    snow_heat_capacity_J_per_m2_K: np.float64 = (
        snow_water_equivalent_m
        * np.float64(RHO_WATER_KG_PER_M3)
        * np.float64(SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K)
    )
    if snow_heat_capacity_J_per_m2_K <= np.float64(1e-10):
        return np.float32(0.0)

    temperature_C: np.float32 = np.float32(
        np.float64(snow_enthalpy_J_per_m2) / snow_heat_capacity_J_per_m2_K
    )
    if temperature_C < np.float32(-100.0):
        temperature_C = np.float32(-100.0)
    return min(np.float32(0.0), temperature_C)


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_snow_metamorphism_compaction_rate_per_s(
    density_kg_per_m3: np.float32,
    snow_temperature_C: np.float32,
) -> np.float32:
    """Calculate snow compaction rate due to thermal metamorphism.

    Args:
        density_kg_per_m3: Current snow density (kg/m³).
        snow_temperature_C: Bulk snow temperature (°C).

    Returns:
        Fractional compaction rate (1/s).
    """
    # Temperature difference from freezing point (K).
    delta_T_K: np.float32 = max(np.float32(0.0), -snow_temperature_C)

    # Thermal metamorphism term: equation 8.38 in
    # https://www.ecmwf.int/sites/default/files/elibrary/2016/17117-part-iv-physical-processes.pdf
    # a_ξ = 2.8 ×10−6 s−1
    # b_ξ = 4.2 ×10−2
    # cξ = 0.046 m3/kg (printed as 460 in the IFS document; 0.046 is the value of
    #   Anderson (1976), as in SNTHERM and CLM)
    # ρξ = 150 kg/m3
    return np.float32(2.8e-6) * np.exp(
        -np.float32(0.042) * delta_T_K
        - np.float32(0.046)
        * max(
            np.float32(0.0),
            density_kg_per_m3 - np.float32(150.0),
        )
    )


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_snow_overburden_compaction_rate_per_s(
    density_kg_per_m3: np.float32,
    snow_temperature_C: np.float32,
    overburden_pressure_Pa: np.float32,
) -> np.float32:
    """Calculate snow compaction rate due to overburden pressure.

    Args:
        density_kg_per_m3: Current snow density (kg/m³).
        snow_temperature_C: Bulk snow temperature (°C).
        overburden_pressure_Pa: Pressure from overlying snow layers (Pa).

    Returns:
        Fractional compaction rate (1/s).
    """
    # Temperature difference from freezing point (K).
    delta_T_K: np.float32 = max(np.float32(0.0), -snow_temperature_C)

    # Viscosity term: equation 8.37 in
    # https://www.ecmwf.int/sites/default/files/elibrary/2016/17117-part-iv-physical-processes.pdf
    viscosity_Pa_s: np.float32 = np.float32(3.7e7) * np.exp(
        np.float32(0.081) * delta_T_K + np.float32(0.018) * density_kg_per_m3
    )
    return overburden_pressure_Pa / viscosity_Pa_s


@njit(cache=NUMBA_CACHE, inline="always")
def compact_snow_density(
    density_kg_per_m3: np.float32,
    snow_temperature_C: np.float32,
    overburden_pressure_Pa: np.float32,
    timestep_seconds: np.float32 = np.float32(3600.0),
) -> np.float32:
    """Compact snow density due to metamorphism and overburden pressure.

    Args:
        density_kg_per_m3: Current snow density (kg/m³).
        snow_temperature_C: Bulk snow temperature (°C).
        overburden_pressure_Pa: Pressure from overlying snow layers (Pa).
        timestep_seconds: Duration over which compaction occurs (seconds).

    Returns:
        Compacted snow density after timestep_seconds (kg/m³).
    """
    metamorphism_rate_per_s: np.float32 = (
        calculate_snow_metamorphism_compaction_rate_per_s(
            density_kg_per_m3,
            snow_temperature_C,
        )
    )
    overburden_rate_per_s: np.float32 = calculate_snow_overburden_compaction_rate_per_s(
        density_kg_per_m3,
        snow_temperature_C,
        overburden_pressure_Pa,
    )

    # Total fractional compaction rate (1/s).
    total_rate_per_s: np.float32 = metamorphism_rate_per_s + overburden_rate_per_s

    # Update density for timestep_seconds, capped at maximum ice density.
    compacted_density_kg_per_m3: np.float32 = density_kg_per_m3 * (
        np.float32(1.0) + total_rate_per_s * timestep_seconds
    )
    return min(compacted_density_kg_per_m3, MAX_SNOW_DENSITY_KG_PER_M3)


# Logistic regression of snowfall probability on air temperature (degC) and relative
# humidity (%): Jennings et al. (2018, Nat. Commun. 9: 1148, eq. 3, Suppl. Table 2).
SNOW_FRACTION_LOGISTIC_INTERCEPT: np.float32 = np.float32(-10.04)
SNOW_FRACTION_LOGISTIC_TEMPERATURE_PER_C: np.float32 = np.float32(1.41)
SNOW_FRACTION_LOGISTIC_HUMIDITY_PER_PERCENT: np.float32 = np.float32(0.09)


@njit(cache=NUMBA_CACHE, inline="always")
def discriminate_precipitation(
    precipitation_m_per_hour: np.float32,
    air_temperature_C: np.float32,
    relative_humidity_percent: np.float32,
) -> tuple[np.float32, np.float32]:
    """Split precipitation into snowfall and rainfall.

    The snowfall probability of Jennings et al. (2018), a logistic function of air
    temperature and relative humidity, is used as the snow fraction. In saturated air
    it is 50 % at about 0.7 degC; drier air keeps snow up to higher temperatures
    (evaporative cooling).

    Args:
        precipitation_m_per_hour: Precipitation rate (m/hour).
        air_temperature_C: Air temperature (degC).
        relative_humidity_percent: Relative humidity of the air (%).

    Returns:
        A tuple of snowfall rate (m/hour) and rainfall rate (m/hour).
    """
    snow_fraction: np.float32 = np.float32(1.0) / (
        np.float32(1.0)
        + np.exp(
            SNOW_FRACTION_LOGISTIC_INTERCEPT
            + SNOW_FRACTION_LOGISTIC_TEMPERATURE_PER_C * air_temperature_C
            + SNOW_FRACTION_LOGISTIC_HUMIDITY_PER_PERCENT * relative_humidity_percent
        )
    )
    snowfall_m_per_hour: np.float32 = np.float32(
        precipitation_m_per_hour * snow_fraction
    )
    rainfall_m_per_hour: np.float32 = np.float32(
        precipitation_m_per_hour - snowfall_m_per_hour
    )
    return snowfall_m_per_hour, rainfall_m_per_hour


SNOW_ALBEDO_FRESH: np.float32 = np.float32(0.85)
SNOW_ALBEDO_MIN: np.float32 = np.float32(0.5)


@njit(cache=NUMBA_CACHE, inline="always")
def update_snow_albedo(
    snow_albedo: np.float32,
    snowfall_m: np.float32,
    total_snow_water_equivalent_m: np.float32,
    is_melting: bool,
    timestep_s: np.float32,
) -> np.float32:
    """Update the albedo of the snowpack as snow ages and fresh snow falls.

    Ageing follows Douville et al. (1995, eq. 18-19): dry snow darkens by 0.008 per
    day, wet snow decays towards 0.5 at 0.24 per day, within 0.50-0.85. Snowfall
    restores the albedo towards 0.85 in proportion to the new snow, fully at 10 mm
    SWE (Douville et al. use a 10 mm threshold, too abrupt for hourly steps).
    Without snow the albedo is reset to 0.85.

    Args:
        snow_albedo: Current snow albedo (-).
        snowfall_m: Snowfall during the time step (m water equivalent).
        total_snow_water_equivalent_m: Snow water equivalent of the snowpack (m).
        is_melting: Whether the snowpack is melting (wet snow).
        timestep_s: Time step length (s).

    Returns:
        Updated snow albedo (-).
    """
    if total_snow_water_equivalent_m <= np.float32(0.0):
        return SNOW_ALBEDO_FRESH
    days: np.float32 = timestep_s / np.float32(86400.0)
    if is_melting:
        albedo: np.float32 = (snow_albedo - SNOW_ALBEDO_MIN) * np.exp(
            np.float32(-0.24) * days
        ) + SNOW_ALBEDO_MIN
    else:
        albedo = snow_albedo - np.float32(0.008) * days
    refresh: np.float32 = min(
        max(snowfall_m, np.float32(0.0)) / np.float32(0.010), np.float32(1.0)
    )
    albedo = albedo + (SNOW_ALBEDO_FRESH - albedo) * refresh
    return min(max(albedo, SNOW_ALBEDO_MIN), SNOW_ALBEDO_FRESH)


@njit(cache=NUMBA_CACHE, inline="always")
def add_snowfall_to_top_layer(
    snow_water_equivalent_m: np.float64,
    snow_enthalpy_J_per_m2: np.float32,
    snowfall_m_per_hour: np.float32,
    air_temperature_C: np.float32,
) -> tuple[np.float64, np.float32]:
    """Add snowfall mass and enthalpy to the frozen snow reservoir.

    Args:
        snow_water_equivalent_m: Existing frozen snow water equivalent (m).
        snow_enthalpy_J_per_m2: Existing frozen-snow enthalpy (J/m²).
        snowfall_m_per_hour: Snowfall added during the step (m/hour).
        air_temperature_C: Air temperature of the snowfall source (°C).

    Returns:
        Tuple of updated frozen snow water equivalent (m) and enthalpy (J/m²).
    """
    # In case of no snowfall, return the original
    if snowfall_m_per_hour == np.float32(0.0):
        return snow_water_equivalent_m, snow_enthalpy_J_per_m2

    # In principle, there is only snow when the air temperature is
    # at or below freezing, but in reality snow can fall at slightly above 0°C.
    # So the min here is mostly to ensure that future updates
    # don't break this.
    snowfall_temperature_C: np.float32 = min(np.float32(0.0), air_temperature_C)
    snowfall_enthalpy_J_per_m2: np.float32 = get_snow_enthalpy_from_temperature(
        np.float64(snowfall_m_per_hour),
        snowfall_temperature_C,
    )
    return (
        snow_water_equivalent_m + np.float64(snowfall_m_per_hour),
        snow_enthalpy_J_per_m2 + snowfall_enthalpy_J_per_m2,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def split_snow_enthalpy(
    snow_water_equivalent_m: np.float64,
    snow_enthalpy_J_per_m2: np.float32,
    transferred_snow_water_equivalent_m: np.float64,
) -> tuple[np.float32, np.float32]:
    """Split snow enthalpy proportionally with transferred frozen mass.

    Frequently, snow "jumps" from one layer to the other. Of course, in reality
    this wouldn't happen, but the layers are the model's way of tracking vertical structure.
    When the snow jumps, the enthalpy must be partitioned proportionally
    to the mass transfer to maintain energy balance.

    Args:
        snow_water_equivalent_m: Total frozen snow water equivalent before transfer (m).
        snow_enthalpy_J_per_m2: Total frozen-snow enthalpy before transfer (J/m²).
        transferred_snow_water_equivalent_m: Frozen snow water equivalent transferred out (m).

    Returns:
        Tuple of remaining and transferred enthalpy (J/m²).
    """
    if transferred_snow_water_equivalent_m <= np.float64(0.0):
        return snow_enthalpy_J_per_m2, np.float32(0.0)

    if (
        transferred_snow_water_equivalent_m >= snow_water_equivalent_m
        or snow_water_equivalent_m <= EPSILON_M
    ):
        return np.float32(0.0), snow_enthalpy_J_per_m2

    transfer_fraction: np.float64 = (
        transferred_snow_water_equivalent_m / snow_water_equivalent_m
    )
    transferred_enthalpy_J_per_m2: np.float32 = np.float32(
        np.float64(snow_enthalpy_J_per_m2) * transfer_fraction
    )
    return (
        np.float32(
            np.float64(snow_enthalpy_J_per_m2)
            - np.float64(transferred_enthalpy_J_per_m2)
        ),
        transferred_enthalpy_J_per_m2,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def mix_snow_properties(
    swe_1_m: np.float64,
    density_1_kg_per_m3: np.float32,
    liquid_1_m: np.float64,
    swe_2_m: np.float64,
    density_2_kg_per_m3: np.float32,
    liquid_2_m: np.float64,
) -> tuple[np.float64, np.float32, np.float64]:
    """Mix properties of two snow masses (mass-weighted average).

    Args:
        swe_1_m: Snow water equivalent of first mass (m).
        density_1_kg_per_m3: Density of first mass (kg/m³).
        liquid_1_m: Liquid water in first mass (m).
        swe_2_m: Snow water equivalent of second mass (m).
        density_2_kg_per_m3: Density of second mass (kg/m³).
        liquid_2_m: Liquid water in second mass (m).

    Returns:
        Combined SWE (m), mass-weighted density (kg/m³), and total liquid water (m).
    """
    total_swe_m: np.float64 = swe_1_m + swe_2_m
    total_liquid_m: np.float64 = liquid_1_m + liquid_2_m

    if total_swe_m > np.float64(0.0):
        # Weighted average of densities.
        mixed_density_kg_per_m3: np.float32 = np.float32(
            (
                np.float64(density_1_kg_per_m3) * swe_1_m
                + np.float64(density_2_kg_per_m3) * swe_2_m
            )
            / total_swe_m
        )
        mixed_density_kg_per_m3 = min(
            mixed_density_kg_per_m3, MAX_SNOW_DENSITY_KG_PER_M3
        )
    else:
        mixed_density_kg_per_m3 = FRESH_SNOW_DENSITY_KG_PER_M3

    return total_swe_m, mixed_density_kg_per_m3, total_liquid_m


@njit(cache=NUMBA_CACHE, inline="always")
def promote_snow_to_top_layer(
    swe_top_m: np.float64,
    liquid_water_top_m: np.float64,
    enthalpy_top_J_per_m2: np.float32,
    density_top_kg_per_m3: np.float32,
    swe_bottom_m: np.float64,
    liquid_water_bottom_m: np.float64,
    enthalpy_bottom_J_per_m2: np.float32,
    density_bottom_kg_per_m3: np.float32,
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
    """Move snow from bottom layer to the top layer when the top layer is thinner than its target thickness.

    Notes:
        The top layer is maintained at MAX_TOP_LAYER_SWE_M by transferring
        mass from the bottom layer when available.

    Args:
        swe_top_m: Top-layer frozen snow water equivalent (m).
        liquid_water_top_m: Top-layer liquid water storage (m).
        enthalpy_top_J_per_m2: Top-layer snow enthalpy (J/m²).
        density_top_kg_per_m3: Top-layer snow density (kg/m³).
        swe_bottom_m: Bottom-layer frozen snow water equivalent (m).
        liquid_water_bottom_m: Bottom-layer liquid water storage (m).
        enthalpy_bottom_J_per_m2: Bottom-layer snow enthalpy (J/m²).
        density_bottom_kg_per_m3: Bottom-layer snow density (kg/m³).

    Returns:
        Snow state with mass replenished in the top layer if possible.
    """
    if swe_top_m < np.float64(MAX_TOP_LAYER_SWE_M) and swe_bottom_m > np.float64(0.0):
        # Calculate how much frozen mass we want to move to refill the top layer.
        transfer_m: np.float64 = min(
            np.float64(MAX_TOP_LAYER_SWE_M) - swe_top_m, swe_bottom_m
        )

        # Proportional enthalpy transfer.
        enthalpy_bottom_J_per_m2, trans_enthalpy_J_per_m2 = split_snow_enthalpy(
            swe_bottom_m, enthalpy_bottom_J_per_m2, transfer_m
        )
        enthalpy_top_J_per_m2 += trans_enthalpy_J_per_m2

        # Pull up liquid water proportionally.
        liquid_transfer_m: np.float64 = liquid_water_bottom_m * (
            transfer_m / swe_bottom_m
        )

        # Update top layer properties (mass-weighted).
        swe_top_m, density_top_kg_per_m3, liquid_water_top_m = mix_snow_properties(
            swe_top_m,
            density_top_kg_per_m3,
            liquid_water_top_m,
            transfer_m,
            density_bottom_kg_per_m3,
            liquid_transfer_m,
        )

        swe_bottom_m = max(np.float64(0.0), swe_bottom_m - transfer_m)
        liquid_water_bottom_m = max(
            np.float64(0.0), liquid_water_bottom_m - liquid_transfer_m
        )
        if swe_bottom_m <= EPSILON_M:
            swe_top_m += swe_bottom_m
            swe_bottom_m = np.float64(0.0)
            enthalpy_bottom_J_per_m2 = np.float32(0.0)
            liquid_water_top_m += liquid_water_bottom_m
            liquid_water_bottom_m = np.float64(0.0)
            density_bottom_kg_per_m3 = FRESH_SNOW_DENSITY_KG_PER_M3

    return (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def apply_precipitation_compaction_and_top_layer_transfer(
    pr_kg_per_m2_per_s: np.float32,
    air_temperature_C: np.float32,
    relative_humidity_percent: np.float32,
    swe_top_m: np.float64,
    liquid_water_top_m: np.float64,
    enthalpy_top_J_per_m2: np.float32,
    density_top_kg_per_m3: np.float32,
    swe_bottom_m: np.float64,
    liquid_water_bottom_m: np.float64,
    enthalpy_bottom_J_per_m2: np.float32,
    density_bottom_kg_per_m3: np.float32,
    compaction_timestep_s: np.float32 = np.float32(3600.0),
) -> tuple[
    np.float32,
    np.float32,
    np.float64,
    np.float64,
    np.float32,
    np.float32,
    np.float64,
    np.float64,
    np.float32,
    np.float32,
]:
    """Apply precipitation partitioning, compaction, and top-layer transfer.

    Notes:
        Partition precipitation into rain and snow, compact both snow layers,
        add snowfall to the top layer, and move
        any excess top-layer snow mass into the bottom layer.

    Args:
        pr_kg_per_m2_per_s: Precipitation rate (kg/m²/s).
        air_temperature_C: Air temperature (°C).
        relative_humidity_percent: Relative humidity of the air (%).
        swe_top_m: Top-layer frozen snow water equivalent (m).
        liquid_water_top_m: Top-layer liquid water storage (m).
        enthalpy_top_J_per_m2: Top-layer snow enthalpy (J/m²).
        density_top_kg_per_m3: Top-layer snow density (kg/m³).
        swe_bottom_m: Bottom-layer frozen snow water equivalent (m).
        liquid_water_bottom_m: Bottom-layer liquid water storage (m).
        enthalpy_bottom_J_per_m2: Bottom-layer snow enthalpy (J/m²).
        density_bottom_kg_per_m3: Bottom-layer snow density (kg/m³).
        compaction_timestep_s: Duration over which compaction occurs (seconds).
            If zero or negative, compaction is skipped.

    Returns:
        Rainfall, snowfall, and updated snow state ready for the coupled energy solve.
    """
    (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    ) = promote_snow_to_top_layer(
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    )

    # Only execute compaction when scheduled (compaction_timestep_s > 0).
    if compaction_timestep_s > np.float32(0.0) and (
        swe_top_m > np.float64(0.0) or swe_bottom_m > np.float64(0.0)
    ):
        temperature_top_C: np.float32 = get_snow_temperature_from_enthalpy(
            swe_top_m, enthalpy_top_J_per_m2
        )
        temperature_bottom_C: np.float32 = get_snow_temperature_from_enthalpy(
            swe_bottom_m, enthalpy_bottom_J_per_m2
        )

        # Calculate overburden pressure (Pa).
        # Top layer has 50% of its own weight as overburden (centered pressure).
        # Bottom layer has 100% of top layer + 50% of its own weight.
        overburden_top_Pa: np.float32 = (
            np.float32(0.5)
            * np.float32(swe_top_m)
            * RHO_WATER_KG_PER_M3
            * GRAVITY_M_PER_S2
        )
        overburden_bottom_Pa: np.float32 = (
            (np.float32(swe_top_m) + np.float32(0.5) * np.float32(swe_bottom_m))
            * RHO_WATER_KG_PER_M3
            * GRAVITY_M_PER_S2
        )

        # Apply compaction over the scheduled compaction interval.
        density_top_kg_per_m3 = compact_snow_density(
            density_top_kg_per_m3,
            temperature_top_C,
            overburden_top_Pa,
            timestep_seconds=compaction_timestep_s,
        )

        density_bottom_kg_per_m3 = compact_snow_density(
            density_bottom_kg_per_m3,
            temperature_bottom_C,
            overburden_bottom_Pa,
            timestep_seconds=compaction_timestep_s,
        )

    # Partition precipitation into rain and snow.
    precip_m_hr: np.float32 = pr_kg_per_m2_per_s * np.float32(3.6)
    snowfall_m_hr, rainfall_m_hr = discriminate_precipitation(
        precip_m_hr, air_temperature_C, relative_humidity_percent
    )

    # Add snowfall to top layer and update its density.
    if snowfall_m_hr > 0.0:
        swe_top_m, density_top_kg_per_m3, _ = mix_snow_properties(
            swe_top_m,
            density_top_kg_per_m3,
            np.float64(0.0),
            np.float64(snowfall_m_hr),
            np.float32(FRESH_SNOW_DENSITY_KG_PER_M3),
            np.float64(0.0),
        )
        swe_top_m, enthalpy_top_J_per_m2 = add_snowfall_to_top_layer(
            swe_top_m
            - np.float64(
                snowfall_m_hr
            ),  # Pass original SWE for the adder function logic
            enthalpy_top_J_per_m2,
            snowfall_m_hr,
            air_temperature_C,
        )

    # If the top layer exceeds its max SWE, transfer the excess to the bottom layer.
    if swe_top_m > np.float64(MAX_TOP_LAYER_SWE_M):
        excess_swe_m: np.float64 = swe_top_m - np.float64(MAX_TOP_LAYER_SWE_M)

        # Proportional enthalpy and liquid water transfer.
        enthalpy_top_J_per_m2, trans_enthalpy_J_per_m2 = split_snow_enthalpy(
            swe_top_m, enthalpy_top_J_per_m2, excess_swe_m
        )
        liquid_trans_m: np.float64 = liquid_water_top_m * (excess_swe_m / swe_top_m)

        # Update bottom layer properties.
        swe_bottom_m, density_bottom_kg_per_m3, liquid_water_bottom_m = (
            mix_snow_properties(
                swe_bottom_m,
                density_bottom_kg_per_m3,
                liquid_water_bottom_m,
                excess_swe_m,
                density_top_kg_per_m3,
                liquid_trans_m,
            )
        )

        swe_top_m = np.float64(MAX_TOP_LAYER_SWE_M)
        liquid_water_top_m = max(np.float64(0.0), liquid_water_top_m - liquid_trans_m)
        enthalpy_bottom_J_per_m2 += trans_enthalpy_J_per_m2

    return (
        rainfall_m_hr,
        snowfall_m_hr,
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def melt_snow_from_enthalpy(
    snow_water_equivalent_m: np.float64,
    snow_enthalpy_J_per_m2: np.float32,
) -> tuple[np.float32, np.float64, np.float32]:
    """Convert positive snow enthalpy into melt.

    0 enthalpy means the snow is at 0°C and thus any positive enthalpy
    represents energy available to melt the snow.

    Args:
        snow_water_equivalent_m: Frozen snow water equivalent (m).
        snow_enthalpy_J_per_m2: Frozen snow enthalpy (J/m²).

    Returns:
        Tuple of melt amount (m/hour equivalent for the timestep), updated SWE (m),
        and updated snow enthalpy (J/m²).
    """
    # If there is no snow, or the enthalpy is negative
    # no melt occurs and we just return
    if snow_water_equivalent_m <= np.float64(
        0.0
    ) or snow_enthalpy_J_per_m2 <= np.float32(0.0):
        # no melt, original SWE and enthalpy remain unchanged
        return (np.float32(0.0), snow_water_equivalent_m, snow_enthalpy_J_per_m2)

    # Calculate actual melt, limited by total available SWE.
    potential_melt_m: np.float64 = np.float64(snow_enthalpy_J_per_m2) / (
        np.float64(RHO_WATER_KG_PER_M3) * np.float64(LATENT_HEAT_FUSION_J_PER_KG)
    )
    actual_melt_m: np.float64 = min(potential_melt_m, snow_water_equivalent_m)
    updated_swe_m: np.float64 = snow_water_equivalent_m - actual_melt_m
    if updated_swe_m <= EPSILON_M:
        updated_swe_m = np.float64(0.0)
    actual_melt_m_float32: np.float32 = np.float32(
        snow_water_equivalent_m - updated_swe_m
    )

    # After melting, return any excess positive enthalpy if the layer melted completely.
    excess_melt_m: np.float64 = max(np.float64(0.0), potential_melt_m - actual_melt_m)
    updated_enthalpy_J_per_m2: np.float32 = np.float32(
        excess_melt_m
        * np.float64(RHO_WATER_KG_PER_M3)
        * np.float64(LATENT_HEAT_FUSION_J_PER_KG)
    )

    return (
        actual_melt_m_float32,
        updated_swe_m,
        updated_enthalpy_J_per_m2,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def update_snow_mass_and_phase(
    rainfall_m_per_hour: np.float32,
    swe_top_m: np.float64,
    liquid_water_top_m: np.float64,
    enthalpy_top_J_per_m2: np.float32,
    density_top_kg_per_m3: np.float32,
    swe_bottom_m: np.float64,
    liquid_water_bottom_m: np.float64,
    enthalpy_bottom_J_per_m2: np.float32,
    density_bottom_kg_per_m3: np.float32,
    air_temperature_C: np.float32,
    vapor_pressure_air_Pa: np.float32,
    air_pressure_Pa: np.float32,
    wind_10m_m_per_s: np.float32,
    activate_layer_thickness_m: np.float32,
) -> tuple[
    np.float64,
    np.float64,
    np.float32,
    np.float32,
    np.float64,
    np.float64,
    np.float32,
    np.float32,
    np.float32,
    np.float32,
    np.float32,
    np.float32,
    np.float32,
]:
    """Snow mass balance and phase change updates.

    This function updates the snowpack state by applying mass changes that
    result from the solved enthalpy state (melt/refreeze) and atmospheric
    exchange (sublimation/deposition).

    Args:
        rainfall_m_per_hour: Rainfall incident on the snowpack (m/hour).
        swe_top_m: Top-layer frozen snow water equivalent (m).
        liquid_water_top_m: Top-layer liquid water storage (m).
        enthalpy_top_J_per_m2: Top-layer snow enthalpy (J/m²).
        density_top_kg_per_m3: Top-layer snow density (kg/m³).
        swe_bottom_m: Bottom-layer frozen snow water equivalent (m).
        liquid_water_bottom_m: Bottom-layer liquid water storage (m).
        enthalpy_bottom_J_per_m2: Bottom-layer snow enthalpy (J/m²).
        density_bottom_kg_per_m3: Bottom-layer snow density (kg/m³).
        air_temperature_C: Air temperature (°C).
        vapor_pressure_air_Pa: Air vapour pressure (Pa).
        air_pressure_Pa: Air pressure (Pa).
        wind_10m_m_per_s: Wind speed at 10 m height (m/s).
        activate_layer_thickness_m: Active-layer thickness for refreezing/runoff (m).

    Returns:
        Updated snow state (layers 0/1) and diagnostic hourly fluxes (m/hour).
    """
    # Early return when no snowpack or liquid water exists: rainfall simply runs off directly.
    if (
        swe_top_m <= EPSILON_M
        and swe_bottom_m <= EPSILON_M
        and liquid_water_top_m <= EPSILON_M
        and liquid_water_bottom_m <= EPSILON_M
    ):
        return (
            np.float64(0.0),
            np.float64(0.0),
            np.float32(0.0),
            FRESH_SNOW_DENSITY_KG_PER_M3,
            np.float64(0.0),
            np.float64(0.0),
            np.float32(0.0),
            FRESH_SNOW_DENSITY_KG_PER_M3,
            np.float32(0.0),
            np.float32(rainfall_m_per_hour),
            rainfall_m_per_hour,
            np.float32(0.0),
            np.float32(0.0),
        )

    # Liquid water held in the top layer refreezes first, against the cold content left
    # by the energy solver. The solver keeps snow that starts the hour at the melting
    # point at 0 °C and books all heat loss as negative enthalpy; as long as liquid
    # water is left that heat comes from freezing it, and the snow really stays at
    # 0 °C. The enthalpy after refreezing therefore gives the temperature of the snow
    # surface for the vapour exchange: 0 °C for wet snow, colder only once all its
    # liquid water is frozen.
    refreezing_top_m, swe_top_m, liquid_water_top_m, enthalpy_top_J_per_m2 = (
        handle_refreezing(
            enthalpy_top_J_per_m2,
            liquid_water_top_m,
            swe_top_m,
            activate_layer_thickness_m,
        )
    )

    # Sublimation and deposition.
    snow_surface_temperature_C: np.float32 = get_snow_temperature_from_enthalpy(
        swe_top_m, enthalpy_top_J_per_m2
    )
    latent_heat_flux_W_per_m2, sublimation_rate_m_per_hour = (
        calculate_latent_heat_flux_and_sublimation(
            air_temperature_C,
            snow_surface_temperature_C,
            vapor_pressure_air_Pa,
            air_pressure_Pa,
            wind_10m_m_per_s,
        )
    )
    # Vapour is exchanged only over the snow-covered part; otherwise thin wet snow in
    # warm humid air condenses many times its own mass each hour.
    snow_cover_fraction: np.float32 = get_snow_cover_fraction(
        np.float32(swe_top_m + swe_bottom_m)
    )
    latent_heat_flux_W_per_m2 = latent_heat_flux_W_per_m2 * snow_cover_fraction
    sublimation_rate_m_per_hour = sublimation_rate_m_per_hour * snow_cover_fraction

    if air_temperature_C > np.float32(0.0) and latent_heat_flux_W_per_m2 > np.float32(
        0.0
    ):
        # Condensation above freezing: atmospheric moisture condenses as liquid water onto the snowpack,
        # releasing latent heat of vaporization (Lv) which drives snowmelt.
        condensation_liquid_m: np.float64 = np.float64(
            (
                latent_heat_flux_W_per_m2
                / (LATENT_HEAT_VAPORIZATION_J_PER_KG * RHO_WATER_KG_PER_M3)
            )
            * np.float32(3600.0)
        )
        liquid_water_top_m += condensation_liquid_m
        enthalpy_top_J_per_m2 += latent_heat_flux_W_per_m2 * np.float32(3600.0)
        applied_sublimation_m_per_hour: np.float32 = np.float32(condensation_liquid_m)
    else:
        if np.float64(-sublimation_rate_m_per_hour) >= swe_top_m - np.float64(
            1e-12
        ) and swe_top_m > np.float64(0.0):
            # Consume remaining snow if sublimation exceeds available mass.
            applied_sublimation_m_per_hour: np.float32 = np.float32(-swe_top_m)
            swe_top_m = np.float64(0.0)
            enthalpy_top_J_per_m2 = np.float32(0.0)
        else:
            applied_sublimation_m_per_hour = max(
                sublimation_rate_m_per_hour, np.float32(-swe_top_m)
            )

            # The vapour comes from or goes to the ice of the snow, so the latent heat
            # of sublimation applies, also at 0 °C, where the flux above uses the heat
            # of vaporization: water that evaporates from the liquid of wet snow is
            # replaced by refreezing, which in total is the same as subliming ice.
            potential_energy_added_J_per_m2: np.float32 = (
                sublimation_rate_m_per_hour
                * RHO_WATER_KG_PER_M3
                * LATENT_HEAT_SUBLIMATION_J_PER_KG
            )
            # Limit cooling to keep snow temperature at or above air temperature when below freezing.
            # Heat drawn from wet snow first freezes its liquid water (below) and
            # leaves the snow at 0 °C, so it does not count against this limit.
            refreezable_latent_heat_J_per_m2: np.float32 = (
                np.float32(
                    min(
                        liquid_water_top_m,
                        np.float64(
                            max(
                                np.float32(0.0),
                                MAX_REFREEZING_RATE_M_PER_HOUR - refreezing_top_m,
                            )
                        ),
                    )
                )
                * RHO_WATER_KG_PER_M3
                * LATENT_HEAT_FUSION_J_PER_KG
            )
            if potential_energy_added_J_per_m2 < np.float32(
                0.0
            ) and air_temperature_C <= np.float32(0.0):
                min_enthalpy: np.float32 = get_snow_enthalpy_from_temperature(
                    swe_top_m, air_temperature_C
                )
                max_cooling: np.float32 = (
                    max(np.float32(0.0), enthalpy_top_J_per_m2 - min_enthalpy)
                    + refreezable_latent_heat_J_per_m2
                )

                # If the potential cooling exceeds the maximum allowed cooling,
                # we need to scale back the sublimation rate accordingly.
                if -potential_energy_added_J_per_m2 > max_cooling:
                    scaling_factor: np.float32 = (
                        max_cooling / (-potential_energy_added_J_per_m2)
                        if potential_energy_added_J_per_m2 < np.float32(-1e-9)
                        else np.float32(0.0)
                    )
                    potential_energy_added_J_per_m2 = -max_cooling
                    applied_sublimation_m_per_hour *= scaling_factor

            # Apply mass and enthalpy changes.
            if applied_sublimation_m_per_hour < 0:
                # Sublimation: remove mass and proportional enthalpy.
                enthalpy_top_J_per_m2, _ = split_snow_enthalpy(
                    swe_top_m,
                    enthalpy_top_J_per_m2,
                    np.float64(-applied_sublimation_m_per_hour),
                )
            elif applied_sublimation_m_per_hour > 0:
                # Deposition: add mass and its sensible enthalpy at surface temperature.
                enthalpy_top_J_per_m2 += get_snow_enthalpy_from_temperature(
                    np.float64(applied_sublimation_m_per_hour),
                    snow_surface_temperature_C,
                )

            swe_top_m += np.float64(applied_sublimation_m_per_hour)
            if swe_top_m <= EPSILON_M:
                swe_top_m = np.float64(0.0)
                enthalpy_top_J_per_m2 = np.float32(0.0)
            elif potential_energy_added_J_per_m2 < np.float32(
                0.0
            ) and air_temperature_C <= np.float32(0.0):
                # The cooling limit above is for the mass before sublimation; on the
                # remaining mass the same energy would cool the snow below the air.
                floor_enthalpy_J_per_m2: np.float32 = (
                    min(
                        get_snow_enthalpy_from_temperature(
                            swe_top_m, air_temperature_C
                        ),
                        enthalpy_top_J_per_m2,
                    )
                    - refreezable_latent_heat_J_per_m2
                )
                enthalpy_top_J_per_m2 = max(
                    enthalpy_top_J_per_m2 + potential_energy_added_J_per_m2,
                    floor_enthalpy_J_per_m2,
                )
            else:
                enthalpy_top_J_per_m2 += potential_energy_added_J_per_m2

    # Sensible heat advected by rain on snow.
    if rainfall_m_per_hour > np.float32(0.0) and air_temperature_C > np.float32(0.0):
        rain_sensible_heat_J_per_m2: np.float32 = (
            rainfall_m_per_hour
            * RHO_WATER_KG_PER_M3
            * SPECIFIC_HEAT_CAPACITY_WATER_J_PER_KG_K
            * air_temperature_C
        )
        if swe_top_m > np.float64(0.0):
            enthalpy_top_J_per_m2 += rain_sensible_heat_J_per_m2
        elif swe_bottom_m > np.float64(0.0):
            enthalpy_bottom_J_per_m2 += rain_sensible_heat_J_per_m2

    # Rain enters the liquid water of the top layer before it refreezes, so that rain
    # on cold snow freezes in the same hour.
    liquid_water_top_m += np.float64(rainfall_m_per_hour)

    # The heat taken up by sublimation from wet snow, the water condensed on cold snow
    # and the rain freeze liquid water in the same hour (within what is left of the
    # hourly refreezing limit), so that wet snow ends the hour at 0 °C.
    (
        refreezing_after_vapour_exchange_m,
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
    ) = handle_refreezing(
        enthalpy_top_J_per_m2,
        liquid_water_top_m,
        swe_top_m,
        activate_layer_thickness_m,
        max(
            np.float32(0.0),
            MAX_REFREEZING_RATE_M_PER_HOUR - refreezing_top_m,
        ),
    )
    refreezing_top_m += refreezing_after_vapour_exchange_m

    melt_top_m, swe_top_m, enthalpy_top_J_per_m2 = melt_snow_from_enthalpy(
        swe_top_m, enthalpy_top_J_per_m2
    )
    # Excess positive enthalpy remaining after melting top snow is transferred to the bottom layer.
    if enthalpy_top_J_per_m2 > np.float32(0.0) and swe_bottom_m > np.float64(0.0):
        enthalpy_bottom_J_per_m2 += enthalpy_top_J_per_m2
        enthalpy_top_J_per_m2 = np.float32(0.0)

    liquid_water_top_m += np.float64(melt_top_m)

    # Top layer holds liquid water up to its retention capacity (13% of swe_top_m).
    # Any excess liquid water percolates downward into the bottom layer.
    max_liquid_top_m: np.float64 = swe_top_m * np.float64(0.13)
    percolation_to_bottom_m: np.float64 = max(
        np.float64(0.0), liquid_water_top_m - max_liquid_top_m
    )
    liquid_water_top_m = max(
        np.float64(0.0), liquid_water_top_m - percolation_to_bottom_m
    )

    # Add top layer percolation to bottom layer liquid water.
    liquid_water_bottom_m += percolation_to_bottom_m

    # Percolating liquid water carries its sensible heat into the bottom layer.
    if percolation_to_bottom_m > np.float64(0.0) and air_temperature_C > np.float32(
        0.0
    ):
        percolation_sensible_heat_J_per_m2: np.float32 = np.float32(
            percolation_to_bottom_m
            * np.float64(RHO_WATER_KG_PER_M3)
            * np.float64(SPECIFIC_HEAT_CAPACITY_WATER_J_PER_KG_K)
            * np.float64(air_temperature_C)
        )
        enthalpy_bottom_J_per_m2 += percolation_sensible_heat_J_per_m2

    # Refreeze and melt in bottom layer.
    (
        refreezing_bottom_m,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
    ) = handle_refreezing(
        enthalpy_bottom_J_per_m2,
        liquid_water_bottom_m,
        swe_bottom_m,
        activate_layer_thickness_m,
    )

    melt_bottom_m, swe_bottom_m, enthalpy_bottom_J_per_m2 = melt_snow_from_enthalpy(
        swe_bottom_m, enthalpy_bottom_J_per_m2
    )
    liquid_water_bottom_m += np.float64(melt_bottom_m)

    # Runoff from bottom layer.
    # Bottom layer holds water up to 13% of min(swe_bottom_m, activate_layer_thickness_m).
    max_liquid_bottom_m: np.float64 = min(
        swe_bottom_m, np.float64(activate_layer_thickness_m)
    ) * np.float64(0.13)
    runoff_from_bottom_m: np.float64 = max(
        np.float64(0.0), liquid_water_bottom_m - max_liquid_bottom_m
    )
    liquid_water_bottom_m = max(
        np.float64(0.0), liquid_water_bottom_m - runoff_from_bottom_m
    )

    # Drain remaining liquid water if bottom layer snow is depleted.
    if swe_bottom_m <= EPSILON_M:
        swe_bottom_m = np.float64(0.0)
        enthalpy_bottom_J_per_m2 = np.float32(0.0)
        runoff_from_bottom_m += max(np.float64(0.0), liquid_water_bottom_m)
        liquid_water_bottom_m = np.float64(0.0)

    # Replenish top layer if below target thickness.
    (
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    ) = promote_snow_to_top_layer(
        swe_top_m,
        liquid_water_top_m,
        enthalpy_top_J_per_m2,
        density_top_kg_per_m3,
        swe_bottom_m,
        liquid_water_bottom_m,
        enthalpy_bottom_J_per_m2,
        density_bottom_kg_per_m3,
    )

    # Reset state if entire snowpack has ablated.
    if swe_top_m <= EPSILON_M and swe_bottom_m <= EPSILON_M:
        runoff_from_bottom_m += (
            max(np.float64(0.0), swe_top_m)
            + max(np.float64(0.0), swe_bottom_m)
            + max(np.float64(0.0), liquid_water_top_m)
            + max(np.float64(0.0), liquid_water_bottom_m)
        )
        swe_top_m = np.float64(0.0)
        swe_bottom_m = np.float64(0.0)
        enthalpy_top_J_per_m2 = np.float32(0.0)
        enthalpy_bottom_J_per_m2 = np.float32(0.0)
        density_top_kg_per_m3 = FRESH_SNOW_DENSITY_KG_PER_M3
        density_bottom_kg_per_m3 = FRESH_SNOW_DENSITY_KG_PER_M3
        liquid_water_top_m = np.float64(0.0)
        liquid_water_bottom_m = np.float64(0.0)

    snow_melt_m_per_hour: np.float32 = melt_top_m + melt_bottom_m
    runoff_from_bottom_m = max(np.float64(0.0), runoff_from_bottom_m)
    melt_runoff_m_per_hour: np.float32 = max(
        np.float32(0.0), np.float32(runoff_from_bottom_m)
    )
    refreezing_m_per_hour: np.float32 = refreezing_top_m + refreezing_bottom_m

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
        rainfall_m_per_hour,
        applied_sublimation_m_per_hour,
        refreezing_m_per_hour,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_latent_heat_flux_and_sublimation(
    air_temperature_C: np.float32,
    snow_surface_temperature_C: np.float32,
    vapor_pressure_air_Pa: np.float32,
    air_pressure_Pa: np.float32,
    wind_10m_m_per_s: np.float32,
) -> tuple[np.float32, np.float32]:
    """
    Calculate latent heat flux and sublimation/deposition rate.

    Args:
        air_temperature_C: Air temperature (°C).
        snow_surface_temperature_C: Snow surface temperature (°C).
        vapor_pressure_air_Pa: Vapor pressure of the air (Pa).
        air_pressure_Pa: Air pressure (Pa).
        wind_10m_m_per_s: Wind speed (m/s).

    Returns:
        A tuple of latent heat flux (W/m²) and sublimation/deposition rate
        (m/hour, negative for sublimation).
    """
    air_temperature_K = air_temperature_C + KELVIN_OFFSET

    # Latent heat flux using bulk aerodynamic formulation.
    # Use latent heat of sublimation for snow (ice) surfaces, vaporization for liquid.
    latent_heat_J_per_kg = (
        LATENT_HEAT_VAPORIZATION_J_PER_KG
        if snow_surface_temperature_C >= np.float32(0.0)
        else LATENT_HEAT_SUBLIMATION_J_PER_KG
    )

    aerodynamic_conductance_W_per_m2_K = calculate_aerodynamic_conductance_W_per_m2_K(
        air_temperature_K, wind_10m_m_per_s, air_pressure_Pa
    )

    if snow_surface_temperature_C < np.float32(-100.0):
        snow_surface_temperature_C = np.float32(-100.0)

    # Saturation vapor pressure over ice (Buck equation).
    e_surf_denominator: np.float32 = np.float32(272.62) + snow_surface_temperature_C
    e_surf: np.float32 = np.float32(611.15) * np.exp(
        (np.float32(22.46) * snow_surface_temperature_C) / e_surf_denominator
    )

    # Specific humidity of air and surface.
    specific_humidity_air = (np.float32(0.622) * vapor_pressure_air_Pa) / (
        air_pressure_Pa - np.float32(0.378) * vapor_pressure_air_Pa
    )
    specific_humidity_surface = (np.float32(0.622) * e_surf) / (
        air_pressure_Pa - np.float32(0.378) * e_surf
    )

    SPECIFIC_HEAT_AIR_J_PER_KG_K = np.float32(1005.0)
    latent_heat_flux_W_per_m2 = (
        latent_heat_J_per_kg
        * (aerodynamic_conductance_W_per_m2_K / SPECIFIC_HEAT_AIR_J_PER_KG_K)
        * (specific_humidity_air - specific_humidity_surface)
    )

    # Sublimation or deposition rate (m/h).
    sublimation_deposition_rate_m_per_hour = (
        latent_heat_flux_W_per_m2 / (latent_heat_J_per_kg * RHO_WATER_KG_PER_M3)
    ) * np.float32(3600.0)

    return latent_heat_flux_W_per_m2, sublimation_deposition_rate_m_per_hour


@njit(cache=NUMBA_CACHE, inline="always")
def handle_refreezing(
    snow_enthalpy_J_per_m2: np.float32,
    liquid_water_in_snow_m: np.float64,
    snow_water_equivalent_m: np.float64,
    activate_layer_thickness_m: np.float32,
    max_refreezing_rate_m_per_hour: np.float32 = MAX_REFREEZING_RATE_M_PER_HOUR,
) -> tuple[np.float32, np.float64, np.float64, np.float32]:
    """
    Handle refreezing of liquid water in the snow pack based on energy balance.

    This function uses an active thermal layer to approximate refreezing dynamics in
    deep snowpacks, preventing the cold content of a deep pack from
    refreezing all surface melt in a single time step.

    Args:
        snow_enthalpy_J_per_m2: Current frozen-snow enthalpy (J/m²).
        liquid_water_in_snow_m: Current liquid water in snow (m).
        snow_water_equivalent_m: Current snow water equivalent (m).
        activate_layer_thickness_m: Thickness of the active thermal layer for refreezing (m).
        max_refreezing_rate_m_per_hour: Upper bound on refreezing per time step (m/hour) to
            avoid freezing all liquid water in a single time step when the active layer is thick.

    Returns:
        A tuple of refreezing rate (m/hour), updated snow water equivalent (m),
        updated liquid water (m), and updated snow enthalpy (J/m²). The liquid
        water is exactly 0 when all of it froze; the enthalpy of a pack thinner than
        the active layer is exactly 0 when its cold content was used up.
    """
    snow_temperature_C: np.float32 = get_snow_temperature_from_enthalpy(
        snow_water_equivalent_m=snow_water_equivalent_m,
        snow_enthalpy_J_per_m2=snow_enthalpy_J_per_m2,
    )

    # Limit the active refreezing depth in deep snowpacks. A pack thinner than the
    # active layer takes part as a whole: the fraction is then exactly 1, so that
    # refreezing can use up its cold content completely (see below).
    if snow_water_equivalent_m > np.float64(activate_layer_thickness_m):
        active_fraction: np.float32 = np.float32(
            np.float64(activate_layer_thickness_m) / snow_water_equivalent_m
        )
    elif snow_water_equivalent_m > 0.0:
        active_fraction = np.float32(1.0)
    else:
        active_fraction = np.float32(0.0)

    # Cold content is stored directly in the negative enthalpy reservoir.
    if snow_temperature_C < np.float32(0.0):
        cold_content_J_per_m2: np.float32 = max(
            np.float32(0.0), -snow_enthalpy_J_per_m2 * active_fraction
        )
    else:
        cold_content_J_per_m2 = np.float32(0.0)

    # Potential refreezing based on cold content (m/hour).
    latent_heat_per_m_J_per_m3: np.float32 = (
        LATENT_HEAT_FUSION_J_PER_KG * RHO_WATER_KG_PER_M3
    )
    potential_refreezing_m_per_hour: np.float32 = (
        cold_content_J_per_m2 / latent_heat_per_m_J_per_m3
    )

    # Refreezing is limited by the cold content, by the liquid water that is stored,
    # or by the cap on the refreezing rate per time step. The state that is used up is
    # set to exactly zero rather than left to a subtraction, because later steps
    # branch on these zeros and a rounding residue would switch them at random.
    liquid_water_available_m: np.float32 = np.float32(liquid_water_in_snow_m)
    if potential_refreezing_m_per_hour <= min(
        liquid_water_available_m, max_refreezing_rate_m_per_hour
    ):
        # The cold content is used up and liquid water is left over, so the active
        # layer is at 0 °C. The enthalpy gained is the cold content itself, not the
        # refrozen mass converted back to energy: the enthalpy of a pack thinner
        # than the active layer becomes exactly zero. With a residue just below zero
        # the energy solver would treat this wet snow as dry snow below 0 °C in the
        # next hour.
        actual_refreezing_m_per_hour: np.float32 = potential_refreezing_m_per_hour
        released_latent_heat_J_per_m2: np.float32 = cold_content_J_per_m2
        # never more than the liquid water itself, which the comparison above can
        # allow by the rounding of the liquid water to fewer digits
        refrozen_m: np.float64 = min(
            np.float64(actual_refreezing_m_per_hour), liquid_water_in_snow_m
        )
        updated_snow_water_equivalent_m: np.float64 = (
            snow_water_equivalent_m + refrozen_m
        )
        updated_liquid_water_m: np.float64 = liquid_water_in_snow_m - refrozen_m
    elif liquid_water_available_m <= max_refreezing_rate_m_per_hour:
        # All liquid water freezes and the snow stays at or below 0 °C. No liquid
        # water is left: a residue (the liquid water is stored with more digits than
        # the refreezing rate) would make dry snow age as melting snow.
        actual_refreezing_m_per_hour = liquid_water_available_m
        released_latent_heat_J_per_m2 = (
            liquid_water_available_m * latent_heat_per_m_J_per_m3
        )
        updated_snow_water_equivalent_m = (
            snow_water_equivalent_m + liquid_water_in_snow_m
        )
        updated_liquid_water_m = np.float64(0.0)
    else:
        # The cap on the refreezing rate limits: cold content and liquid water are
        # both left over.
        actual_refreezing_m_per_hour = max_refreezing_rate_m_per_hour
        released_latent_heat_J_per_m2 = (
            max_refreezing_rate_m_per_hour * latent_heat_per_m_J_per_m3
        )
        updated_snow_water_equivalent_m = snow_water_equivalent_m + np.float64(
            max_refreezing_rate_m_per_hour
        )
        updated_liquid_water_m = liquid_water_in_snow_m - np.float64(
            max_refreezing_rate_m_per_hour
        )
    updated_snow_enthalpy_J_per_m2: np.float32 = (
        snow_enthalpy_J_per_m2 + released_latent_heat_J_per_m2
    )

    return (
        actual_refreezing_m_per_hour,
        updated_snow_water_equivalent_m,
        updated_liquid_water_m,
        updated_snow_enthalpy_J_per_m2,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_runoff(
    liquid_water_in_snow_m: np.float64,
    snow_water_equivalent_m: np.float64,
    activate_layer_thickness_m: np.float32,
) -> tuple[np.float32, np.float64]:
    """
    Calculate runoff from the snow pack based on water holding capacity.

    Args:
        liquid_water_in_snow_m: Current liquid water in snow (m).
        snow_water_equivalent_m: Current snow water equivalent (m).
        activate_layer_thickness_m: Thickness of the active layer for water holding capacity (m).

    Returns:
        A tuple of runoff rate (m/hour) and updated liquid water (m).
    """
    # water holding capacity of 13% (Koren et al. 1999)
    # source: https://agupubs.onlinelibrary.wiley.com/doi/epdf/10.1029/1999JD900232
    max_water_content_m: np.float64 = min(
        snow_water_equivalent_m, np.float64(activate_layer_thickness_m)
    ) * np.float64(0.13)
    runoff_rate_m_per_hour: np.float64 = max(
        np.float64(0.0), liquid_water_in_snow_m - max_water_content_m
    )
    updated_liquid_water_m: np.float64 = max(
        np.float64(0.0), liquid_water_in_snow_m - runoff_rate_m_per_hour
    )
    runoff_rate_m_per_hour: np.float32 = max(
        np.float32(0.0), np.float32(runoff_rate_m_per_hour)
    )
    return runoff_rate_m_per_hour, updated_liquid_water_m


def get_snow_holding_capacity_m(
    slope_m_per_m: ArrayFloat32, max_snow_holding_capacity_m: float
) -> ArrayFloat32:
    """Get the snow water equivalent a slope can hold before snow moves downslope.

    A slope holds less snow the steeper it is; snow above this capacity moves
    downslope (redistribute_snow_along_drainage_direction). The capacity is the
    smaller of two limits:

    - The holding depth curve after SnowSlide (Bernhardt, M., & Schulz, K. (2010).
      SnowSlide: A simple routine for calculating gravitational snow transport.
      Geophysical Research Letters, 37, L11502, doi:10.1029/2010GL043086, Fig. 2b):
      SHD = 3178.4 * slope_deg^-1.998 (m snow depth, vertical). The paper shows the
      curve but does not print its equation. The coefficients are the defaults of
      the SnowSlide module of the Canadian Hydrological Model (CHM), which applies
      them to the vertical snow depth and to slopes above 10 degrees:
      https://github.com/Chrismarsh/CHM/blob/0bc9c4e170caec61562d650836dc12d0206b5d3e/src/modules/snow_slide.hpp#L84
      They follow the figure of the paper (8 m at 20 degrees). They are not the values of the original SnowSlide code, which
      according to a comment in that module (snow_slide.cpp) were 45538 and -2.982
      (a steeper curve: 6.0 m at 20 and 1.8 m at 30 degrees, against 8.0 and 3.6 m). The
      depth is converted to water equivalent with a density of 300 kg/m3 (an
      assumption).
    - max_snow_holding_capacity_m, a calibrated limit that also applies on flat
      terrain, so that snow on flat high terrain moves on, as glacier ice does. With
      the default of 2 m it is the smaller limit on slopes below about 22 degrees.

    Only the holding depth curve is taken from SnowSlide; this is not an
    implementation of it. SnowSlide works on a 30 m grid, moves snow only on slopes
    steeper than 25 degrees, and spreads it over all lower neighbouring pixels of the
    snow surface. Its curve was calibrated on Landsat snow cover of one mountain
    (Watzmann, Germany), and the authors note it may differ per location. Here the
    curve is used everywhere with the mean local slope of the HRU, and the snow
    follows the drainage direction between grid cells.

    Args:
        slope_m_per_m: Slope per HRU (m/m).
        max_snow_holding_capacity_m: Upper limit of the holding capacity (m water equivalent).

    Returns:
        Snow holding capacity per HRU (m water equivalent).
    """
    slope_deg = np.degrees(np.arctan(np.maximum(slope_m_per_m, 0.0)))
    holding_depth_m = 3178.4 * np.maximum(slope_deg, 1.0) ** -1.998
    return np.minimum(holding_depth_m * 0.3, max_snow_holding_capacity_m).astype(
        np.float32
    )


@njit(cache=NUMBA_CACHE)
def redistribute_snow_along_drainage_direction(
    snow_water_equivalent_m: TwoDArrayFloat64,
    snow_enthalpy_J_per_m2: TwoDArrayFloat32,
    snow_holding_capacity_m: ArrayFloat32,
    hru_area_m2: ArrayFloat32,
    grid_to_HRU: ArrayInt32,
    upstream_to_downstream: ArrayInt32,
    downstream_cell: ArrayInt32,
) -> np.float64:
    """Move snow above the holding capacity downslope along the drainage direction.

    Cells are processed from upstream to downstream. In each cell, frozen snow above
    the holding capacity of its HRUs is taken out (oldest snow first, from the bottom
    layer), together with its share of the (cold) snow enthalpy. This snow, plus the
    snow arriving from upstream, is deposited on the top snow layer of HRUs in the
    cell that have room left, in proportion to that room. What does not fit moves to
    the downstream cell. At an outlet all remaining snow is deposited, so no snow
    leaves the domain and snow mass is conserved. Liquid water in the snow stays.

    Args:
        snow_water_equivalent_m: Frozen snow water equivalent per HRU and layer (m),
            modified in place.
        snow_enthalpy_J_per_m2: Snow enthalpy per HRU and layer (J/m2), modified in place.
        snow_holding_capacity_m: Snow holding capacity per HRU (m water equivalent).
        hru_area_m2: Area of each HRU (m2).
        grid_to_HRU: Exclusive end index of each grid cell's HRUs.
        upstream_to_downstream: Grid cell indices ordered from upstream to downstream.
        downstream_cell: Downstream grid cell of each grid cell (itself or -1 at outlets).

    Returns:
        Total volume of snow moved out of the HRU where it lay (m3 water equivalent).
    """
    n_grid: int = grid_to_HRU.size
    incoming_volume_m3 = np.zeros(n_grid, dtype=np.float64)
    incoming_enthalpy_J = np.zeros(n_grid, dtype=np.float64)
    total_moved_m3: np.float64 = np.float64(0.0)

    for k in range(upstream_to_downstream.size):
        grid_cell: int = upstream_to_downstream[k]
        start: int = 0 if grid_cell == 0 else grid_to_HRU[grid_cell - 1]
        end: int = grid_to_HRU[grid_cell]

        volume_m3: np.float64 = incoming_volume_m3[grid_cell]
        enthalpy_J: np.float64 = incoming_enthalpy_J[grid_cell]

        # Take out snow above the holding capacity.
        for h in range(start, end):
            total_swe: np.float64 = (
                snow_water_equivalent_m[h, 0] + snow_water_equivalent_m[h, 1]
            )
            excess: np.float64 = total_swe - np.float64(snow_holding_capacity_m[h])
            if excess <= 0.0:
                continue
            for layer in (1, 0):
                layer_swe: np.float64 = snow_water_equivalent_m[h, layer]
                if excess <= 0.0 or layer_swe <= 0.0:
                    continue
                removed: np.float64 = min(excess, layer_swe)
                removed_enthalpy: np.float64 = (
                    np.float64(snow_enthalpy_J_per_m2[h, layer]) * removed / layer_swe
                )
                snow_water_equivalent_m[h, layer] = layer_swe - removed
                snow_enthalpy_J_per_m2[h, layer] = np.float32(
                    snow_enthalpy_J_per_m2[h, layer] - removed_enthalpy
                )
                volume_m3 += removed * hru_area_m2[h]
                enthalpy_J += removed_enthalpy * hru_area_m2[h]
                total_moved_m3 += removed * hru_area_m2[h]
                excess -= removed

        if volume_m3 <= 0.0:
            continue

        ds: int = downstream_cell[grid_cell]
        is_outlet: bool = ds < 0 or ds == grid_cell

        # Room left in this cell.
        room_m3: np.float64 = np.float64(0.0)
        for h in range(start, end):
            room: np.float64 = np.float64(snow_holding_capacity_m[h]) - (
                snow_water_equivalent_m[h, 0] + snow_water_equivalent_m[h, 1]
            )
            if room > 0.0:
                room_m3 += room * hru_area_m2[h]

        cell_area_m2: np.float64 = np.float64(0.0)
        for h in range(start, end):
            cell_area_m2 += hru_area_m2[h]

        if is_outlet:
            deposit_m3: np.float64 = volume_m3
        else:
            deposit_m3 = min(volume_m3, room_m3)

        if deposit_m3 > 0.0:
            deposit_enthalpy_J: np.float64 = enthalpy_J * deposit_m3 / volume_m3
            for h in range(start, end):
                if is_outlet and room_m3 < volume_m3:
                    # Outlet without enough room: spread the rest over the cell area.
                    share: np.float64 = hru_area_m2[h] / cell_area_m2
                else:
                    room = np.float64(snow_holding_capacity_m[h]) - (
                        snow_water_equivalent_m[h, 0] + snow_water_equivalent_m[h, 1]
                    )
                    if room <= 0.0:
                        continue
                    share = room * hru_area_m2[h] / room_m3
                hru_volume_m3: np.float64 = deposit_m3 * share
                snow_water_equivalent_m[h, 0] += hru_volume_m3 / hru_area_m2[h]
                snow_enthalpy_J_per_m2[h, 0] = np.float32(
                    snow_enthalpy_J_per_m2[h, 0]
                    + deposit_enthalpy_J * share / hru_area_m2[h]
                )
            volume_m3 -= deposit_m3
            enthalpy_J -= deposit_enthalpy_J

        if volume_m3 > 0.0 and not is_outlet:
            incoming_volume_m3[ds] += volume_m3
            incoming_enthalpy_J[ds] += enthalpy_J

    return total_moved_m3
