"""Shared physical constants for the land-surface energy/water coupling.

All constants are stored as `np.float32` to avoid implicit float64 promotion in
Numba-compiled kernels.

Notes:
    - Temperatures in the land-surface energy scheme are expressed in degrees Celsius
      (°C), but all enthalpy calculations are relative to a 0°C reference. Therefore,
      multiplying a heat capacity by a temperature in °C is consistent (it acts as a
      temperature difference to the 0°C reference).
"""

import numpy as np

KELVIN_OFFSET: np.float32 = np.float32(273.15)
SNOW_EMISSIVITY: np.float32 = np.float32(0.99)  # Emissivity of snow surface

# Densities
RHO_WATER_KG_PER_M3: np.float32 = np.float32(1000.0)  # kg/m3
MAX_SNOW_DENSITY_KG_PER_M3: np.float32 = np.float32(917.0)  # kg/m3 (pure ice density)

# Snow layers thinner than this (SWE, m) take the temperature of the top soil layer.
MIN_ACTIVE_SNOW_SWE_M: np.float64 = np.float64(0.001)

# Specific heat capacities
SPECIFIC_HEAT_CAPACITY_WATER_J_PER_KG_K: np.float32 = np.float32(4186.0)
SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K: np.float32 = np.float32(2005.0)  # around 0 °C

# Volumetric heat capacities
VOLUMETRIC_HEAT_CAPACITY_WATER_J_PER_M3_K: np.float32 = (
    RHO_WATER_KG_PER_M3 * SPECIFIC_HEAT_CAPACITY_WATER_J_PER_KG_K
)
VOLUMETRIC_HEAT_CAPACITY_ICE_J_PER_M3_K: np.float32 = (
    RHO_WATER_KG_PER_M3 * SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K
)

# Latent heats
LATENT_HEAT_FUSION_J_PER_KG: np.float32 = np.float32(334000.0)
LATENT_HEAT_VAPORIZATION_J_PER_KG: np.float32 = np.float32(2.501e6)
LATENT_HEAT_SUBLIMATION_J_PER_KG: np.float32 = np.float32(2.834e6)

# Radiation
STEFAN_BOLTZMANN_W_PER_M2_K4: np.float32 = np.float32(5.670374419e-8)

# Thermal Conductivities [W/(m K)]
# Values from Johansen (1975)
THERMAL_CONDUCTIVITY_WATER_WATT_PER_MKELVIN: np.float32 = np.float32(0.57)
THERMAL_CONDUCTIVITY_ICE_WATT_PER_MKELVIN: np.float32 = np.float32(2.2)
THERMAL_CONDUCTIVITY_QUARTZ_WATT_PER_MKELVIN: np.float32 = np.float32(7.7)
THERMAL_CONDUCTIVITY_NON_QUARTZ_WATT_PER_MKELVIN: np.float32 = np.float32(2.0)

# Soil properties
C_MINERAL_VOLUMETRIC_J_PER_M3_K: np.float32 = np.float32(2.13e6)
RHO_MINERAL_KG_PER_M3: np.float32 = np.float32(2650.0)

# Organic matter per unit of organic carbon (-), the conventional factor.
ORGANIC_MATTER_PER_ORGANIC_CARBON: np.float32 = np.float32(1.724)

# Field capacity: the water content at which drainage falls to this flux (m/s).
FIELD_CAPACITY_DRAINAGE_FLUX_M_PER_S: np.float32 = np.float32(1.0e-4 / 86400.0)
# Pressure head of the wilting point (m, pF 4.2).
WILTING_POINT_PRESSURE_HEAD_M: np.float32 = np.float32(-(10.0**2.2))
# Smallest share of the pore space above the residual water content that drains
# (only matters in heavy clay and thin soils).
MIN_DRAINABLE_SATURATION: np.float32 = np.float32(0.05)

# Bulk density of soil organic matter (kg/dm3).
ORGANIC_MATTER_BULK_DENSITY_KG_PER_DM3: np.float32 = np.float32(0.223)

# Soil profile: six SoilGrids layers down to 2 m, plus one weathered-rock (regolith)
# layer below them.
N_SOILGRIDS_LAYERS: int = 6
REGOLITH_LAYER_INDEX: int = 6
N_SOIL_LAYERS: int = 7
SOILGRIDS_PROFILE_DEPTH_M: np.float32 = np.float32(2.0)
REGOLITH_LAYER_MAX_THICKNESS_M: np.float32 = np.float32(2.0)
REGOLITH_LAYER_MIN_THICKNESS_M: np.float32 = np.float32(0.05)
# Smallest rock fragment content of the weathered-rock layer (%).
# TODO (later): could come from data.
REGOLITH_MIN_ROCK_FRAGMENTS_PERCENTAGE: np.float32 = np.float32(70.0)

# A cell with at least this share on unconsolidated sediment (GLHYMPS) counts as
# sediment: the soil structure continues below the soil, and the aquifer has no
# weathering front.
SEDIMENT_CELL_MINIMUM_SEDIMENT_FRACTION: float = 0.5

# Packed static soil property indices
SOIL_PROP_WATER_CONTENT_RESIDUAL_M: int = 0
SOIL_PROP_WATER_CONTENT_WILTING_POINT_M: int = 1
SOIL_PROP_WATER_CONTENT_FIELD_CAPACITY_M: int = 2
SOIL_PROP_WATER_CONTENT_SATURATED_M: int = 3
SOIL_PROP_SOLID_HEAT_CAPACITY_J_PER_M2_K: int = 4
SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_UNFROZEN_W_PER_M_K: int = 5
SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_FROZEN_W_PER_M_K: int = 6
SOIL_PROP_THERMAL_CONDUCTIVITY_DRY_SOIL_W_PER_M_K: int = 7
SOIL_PROP_SAND_PERCENTAGE: int = 8
SOIL_PROP_SOIL_LAYER_HEIGHT_M: int = 9
SOIL_PROP_BUBBLING_PRESSURE_M_POSITIVE: int = 10
SOIL_PROP_LAMBDA_PORE_SIZE_DISTRIBUTION: int = 11
SOIL_PROP_HORIZONTAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S: int = 12
SOIL_PROP_VERTICAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S: int = 13
N_STATIC_SOIL_PROPS: int = 14

STATIC_SOIL_PROPERTY_NAMES: tuple[str, ...] = (
    "water_content_residual_m",
    "water_content_wilting_point_m",
    "water_content_field_capacity_m",
    "water_content_saturated_m",
    "solid_heat_capacity_J_per_m2_K",
    "thermal_conductivity_saturated_unfrozen_W_per_m_K",
    "thermal_conductivity_saturated_frozen_W_per_m_K",
    "thermal_conductivity_dry_soil_W_per_m_K",
    "sand_percentage",
    "soil_layer_height",
    "bubbling_pressure_m_positive",
    "lambda_pore_size_distribution",
    "horizontal_saturated_hydraulic_conductivity_m_per_s",
    "vertical_saturated_hydraulic_conductivity_m_per_s",
)

N_SNOW_LAYERS: int = 2

# Radiative properties of the soil surface
SOIL_ALBEDO: np.float32 = np.float32(0.23)
SOIL_EMISSIVITY: np.float32 = np.float32(0.95)

# Deep soil temperature (lower boundary of the soil energy solver): exponential
# moving average of the daily mean air temperature over a 10-year period
DEEP_SOIL_AVERAGING_PERIOD_DAYS: np.float32 = np.float32(10.0 * 365.25)
DEEP_SOIL_ALPHA: np.float32 = np.float32(1.0) / DEEP_SOIL_AVERAGING_PERIOD_DAYS
DEEP_SOIL_ONE_MINUS_ALPHA: np.float32 = np.float32(1.0) - DEEP_SOIL_ALPHA

# How far below the root zone roots can take up groundwater (m): the reach of
# capillary rise.
CAPILLARY_REACH_M: np.float32 = np.float32(1.5)

# Exponent n of the drainage of free water through the soil structure,
# q = K F^n (F the filled share of the free-water space). n = 1: a linear store.
# TODO: try other values (e.g. n = 3).
FREE_WATER_DRAINAGE_EXPONENT: np.float32 = np.float32(1.0)

# Number of continuous macropores (earthworm and root channels) per m2. Together
# with their radius this sets their volume and wall area.
# TODO (later): could vary with soil and land use.
MACROPORE_NUMBER_PER_M2: np.float32 = np.float32(100.0)
# Radius of the continuous macropores (m).
MACROPORE_RADIUS_M: np.float32 = np.float32(0.0025)
# Volume share of the continuous macropores at the surface (-).
MACROPOROSITY: np.float32 = np.float32(
    MACROPORE_NUMBER_PER_M2 * np.pi * MACROPORE_RADIUS_M**2
)
