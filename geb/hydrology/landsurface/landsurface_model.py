"""Land surface module for GEB.

Computational approach
----------------------
The land surface is a set of independent vertical columns, one per hydrological
response unit (HRU). Within a time step no water or energy moves between columns;
lateral exchange is handled before or after, outside the column physics. The
problem is therefore embarrassingly parallel, and the full daily step is one
compiled kernel with a parallel loop over the columns:

- Each thread runs the whole day of one column, all processes and hours, so its
  state stays in the cache.
- Process functions are inlined into the kernel, so there is no call overhead and
  the compiler optimises one loop body.
- Single precision throughout; double precision only where small fluxes on large
  stores would be lost.
- No memory allocation inside the loop; small work arrays live on the stack.
- Memory is laid out per column, so the data of one column is contiguous.
- Stiff vertical processes are solved implicitly per column, which keeps them
  stable at the model time step without sub-stepping.
- Random elements use a stateless hash of time and column, so results do not
  depend on the number of threads.
- Water and energy balance checks run in parallel kernels in debug mode only.

This file holds the kernel and the LandSurface step. Run-on between hillslope zones
is in run_on.py, the soil properties in soil_properties.py, the soil structure,
regolith, rock and karst parameters in subsurface.py and the balance checks in
balance_checks.py.
"""

from datetime import datetime, timedelta
from typing import TYPE_CHECKING, Any, NamedTuple

import numba
import numpy as np
from numba import njit, prange

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    ArrayInt64,
    ThreeDArrayFloat32,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
)
from geb.module import Module
from geb.numba_config import NUMBA_CACHE, NUMBA_FASTMATH
from geb.store import Bucket
from geb.workflows import TimingModule
from geb.workflows.dt import map_date_to_dekad
from geb.workflows.numba_stack_array import stack_empty

from ..karst import get_karst_presence
from ..landcovers import (
    FOREST,
    GRASSLAND_LIKE,
    OPEN_WATER,
    SEALED,
)
from .balance_checks import LandSurfaceBalanceChecks
from .constants import (
    CAPILLARY_REACH_M,
    DEEP_SOIL_ALPHA,
    DEEP_SOIL_ONE_MINUS_ALPHA,
    KELVIN_OFFSET,
    N_SNOW_LAYERS,
    N_SOIL_LAYERS,
    REGOLITH_LAYER_INDEX,
    SOIL_ALBEDO,
    SOIL_EMISSIVITY,
    SOIL_PROP_BUBBLING_PRESSURE_M_POSITIVE,
    SOIL_PROP_HORIZONTAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
    SOIL_PROP_LAMBDA_PORE_SIZE_DISTRIBUTION,
    SOIL_PROP_SAND_PERCENTAGE,
    SOIL_PROP_SOIL_LAYER_HEIGHT_M,
    SOIL_PROP_SOLID_HEAT_CAPACITY_J_PER_M2_K,
    SOIL_PROP_THERMAL_CONDUCTIVITY_DRY_SOIL_W_PER_M_K,
    SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_FROZEN_W_PER_M_K,
    SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_UNFROZEN_W_PER_M_K,
    SOIL_PROP_VERTICAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
    SOIL_PROP_WATER_CONTENT_FIELD_CAPACITY_M,
    SOIL_PROP_WATER_CONTENT_RESIDUAL_M,
    SOIL_PROP_WATER_CONTENT_SATURATED_M,
    SOIL_PROP_WATER_CONTENT_WILTING_POINT_M,
)
from .energy import (
    get_evaporative_cooling_J_per_m2,
    get_frozen_fraction_from_enthalpy,
    get_soil_heat_flux_net_of_evaporation,
    get_temperature_and_frozen_fraction_from_enthalpy_scalar,
    get_temperature_from_enthalpy,
    solve_soil_enthalpy_column,
)
from .evapotranspiration import (
    accumulate_crop_evapotranspiration,
    calculate_bare_soil_evaporation,
    calculate_transpiration,
    get_dew,
    limit_evaporation_under_snow,
    remove_transpiration_heat,
    resolve_crop_group_number,
)
from .interception import (
    get_rain_canopy_cover_fraction,
    interception,
)
from .potential_evapotranspiration import (
    HourlyWeather,
    get_CO2_induced_crop_factor_adustment,
    get_crop_factors_and_root_depths_and_lai,
    get_daily_wind_and_minimum_relative_humidity,
    get_evergreen_leaf_area_index,
    get_forest_leaf_area_index_with_evergreen,
    get_forest_woody_area_index,
    get_hourly_weather,
    get_potential_transpiration_and_soil_evaporation,
    get_reference_evapotranspiration,
    get_wet_forest_canopy_evaporation,
    update_canopy_temperature_acclimation,
    update_crop_heat_units,
)
from .redistribution import (
    FIELD_DRAIN_DEPTH_M,
    distribute_soil_water_ross,
    set_redistribution_soil_constants,
)
from .run_on import get_cell_land_unit_offsets, pass_run_on_to_lower_zone
from .snow_glaciers import (
    FRESH_SNOW_DENSITY_KG_PER_M3,
    SNOW_ALBEDO_FRESH,
    apply_precipitation_compaction_and_top_layer_transfer,
    get_snow_depth_m,
    get_snow_holding_capacity_m,
    redistribute_snow_along_drainage_direction,
    update_snow_albedo,
    update_snow_mass_and_phase,
)
from .soil_properties import LandSurfaceSoilProperties
from .vegetation import (
    get_vegetation_fraction_buried_by_snow,
    get_vegetation_roughness_length_m,
)
from .water import (
    FORCING_SOURCE_SIGMA_DEFAULTS,
    add_water_to_topwater_and_evaporate_open_water,
    generate_rainfall_lookup_table,
    get_base_perched_fraction,
    get_hillslope_store_filling,
    get_soil_cover_fraction,
    get_substrate_conductivity,
    get_surface_crust_factor,
    infiltration,
    set_specific_retention,
)

if TYPE_CHECKING:
    from geb.model import GEBModel, Hydrology


class LandSurfaceFluxes(NamedTuple):
    """The daily fluxes that `land_surface_model` fills, for all land units.

    Set up once per day (allocate_land_surface_fluxes) and filled zone by zone: each
    call writes only its land units, so no outputs need merging afterwards.
    """

    capillar_rise_m: ArrayFloat32
    runoff_m: TwoDArrayFloat32
    interflow_m: TwoDArrayFloat32
    potential_open_water_evaporation_m: TwoDArrayFloat32
    evapotranspiration_m: TwoDArrayFloat32
    reference_evapotranspiration_grass_m: ArrayFloat32
    rain_m: ArrayFloat32
    snow_m: ArrayFloat32
    sublimation_m: ArrayFloat32
    interception_evaporation_m: ArrayFloat32
    dew_m: ArrayFloat32
    open_water_evaporation_m: ArrayFloat32
    bare_soil_evaporation: ArrayFloat32
    potential_transpiration_m: ArrayFloat32
    potential_evapotranspiration_m: ArrayFloat32
    transpiration_m: ArrayFloat32
    groundwater_recharge_m: ArrayFloat32
    top_soil_infiltration_m: ArrayFloat32
    top_soil_rise_from_layer_2_m: ArrayFloat32
    top_soil_percolation_to_layer_2_m: ArrayFloat32
    top_soil_transpiration_m: ArrayFloat32
    soil_boundary_enthalpy_flux_J_per_m2: ArrayFloat32
    rain_advection_enthalpy_flux_J_per_m2: ArrayFloat32
    evaporative_cooling_enthalpy_loss_J_per_m2: ArrayFloat32
    interflow_enthalpy_loss_J_per_m2: ArrayFloat32
    groundwater_recharge_enthalpy_loss_J_per_m2: ArrayFloat32
    transpiration_enthalpy_loss_J_per_m2: ArrayFloat32


# Land units per chunk of the parallel land unit loop. numba otherwise gives each thread one
# equal block of the land units, and their cost varies a lot (snow, frozen soil, crops,
# sealed land), so some threads finish long after others. Small chunks handed out to
# whichever thread is free balance the load. Results do not depend on it.
LAND_SURFACE_PARALLEL_CHUNK_SIZE: int = 128


# The fluxes of LandSurfaceFluxes with a value per hour, shape (HRU, 24)
HOURLY_LAND_SURFACE_FLUXES: tuple[str, ...] = (
    "runoff_m",
    "interflow_m",
    "potential_open_water_evaporation_m",
    "evapotranspiration_m",
)
# The other (HRU, 24) arrays of LandSurface.run_land_surface_with_run_on
RUN_ON_WORK_ARRAYS: tuple[str, ...] = (
    "run_on_m",
    "run_on_passing_through_m",
    "runoff_to_lower_zone_m",
)


def allocate_land_surface_fluxes(
    n_HRU: int, hourly_fluxes: dict[str, TwoDArrayFloat32] | None = None
) -> LandSurfaceFluxes:
    """Allocate the daily flux arrays of `land_surface_model` (uninitialised).

    Args:
        n_HRU: Number of land units.
        hourly_fluxes: Arrays of shape (n_HRU, 24) to use for the hourly fluxes
            (HOURLY_LAND_SURFACE_FLUXES) instead of new ones.

    Returns:
        The flux arrays: (n_HRU, 24) for the hourly ones, (n_HRU,) for the daily ones.
    """
    if hourly_fluxes is None:
        hourly_fluxes = {
            name: np.empty((n_HRU, 24), dtype=np.float32)
            for name in HOURLY_LAND_SURFACE_FLUXES
        }
    fluxes: dict[str, Any] = {
        name: hourly_fluxes[name]
        if name in HOURLY_LAND_SURFACE_FLUXES
        else np.empty(n_HRU, dtype=np.float32)
        for name in LandSurfaceFluxes._fields
    }
    return LandSurfaceFluxes(**fluxes)


@njit(parallel=True, cache=NUMBA_CACHE, fastmath=NUMBA_FASTMATH)
def land_surface_model(
    unix_time_seconds: np.int64,
    land_use_type: ArrayInt32,
    slope_m_per_m: ArrayFloat32,
    hillslope_length_m: ArrayFloat32,
    water_content_m: TwoDArrayFloat32,
    packed_soil_properties: ThreeDArrayFloat32,
    soil_enthalpy_J_per_m2: TwoDArrayFloat32,
    root_depth_m: ArrayFloat32,
    topwater_m: ArrayFloat32,
    variable_runoff_shape_beta: ArrayFloat32,
    snow_water_equivalent_m: TwoDArrayFloat64,
    liquid_water_in_snow_m: TwoDArrayFloat64,
    snow_enthalpy_J_per_m2: TwoDArrayFloat32,
    snow_density_kg_per_m3: TwoDArrayFloat32,
    snow_albedo: ArrayFloat32,
    interception_storage_m: ArrayFloat32,
    interception_capacity_m: ArrayFloat32,
    pr_kg_per_m2_per_s: TwoDArrayFloat32,
    tas_2m_K: TwoDArrayFloat32,
    dewpoint_tas_2m_K: TwoDArrayFloat32,
    ps_pascal: TwoDArrayFloat32,
    rlds_W_per_m2: TwoDArrayFloat32,
    rsds_W_per_m2: TwoDArrayFloat32,
    wind_u10m_m_per_s: TwoDArrayFloat32,
    wind_v10m_m_per_s: TwoDArrayFloat32,
    CO2_ppm: np.float32,
    crop_factor: ArrayFloat32,
    basal_crop_factor: ArrayFloat32,
    maximum_crop_factor: ArrayFloat32,
    actual_irrigation_consumption_m: ArrayFloat32,
    groundwater_depth_previous_day_m: ArrayFloat32,
    groundwater_depth_m: ArrayFloat32,
    rock_intake_conductivity_m_per_s: ArrayFloat32,
    wetting_front_depth_m: ArrayFloat32,
    wetting_front_suction_head_m: ArrayFloat32,
    wetting_front_moisture_deficit: ArrayFloat32,
    crust_rain_m: ArrayFloat32,
    macropore_contact_time_s: ArrayFloat32,
    macropore_storage_m: ArrayFloat32,
    macropore_capacity_m: ArrayFloat32,
    green_ampt_active_layer_idx: ArrayInt32,
    crop_group_number: ArrayFloat32,
    minimum_effective_root_depth_m: np.float32,
    interflow_structural_conductivity_m_per_s: ArrayFloat32,
    deep_soil_temperature_C: ArrayFloat32,
    leaf_area_index: ArrayFloat32,
    rainfall_lookup_table: TwoDArrayFloat32,
    daily_reference_evapotranspiration_grass_m: ArrayFloat32,
    max_capillary_rise_m: ArrayFloat32,
    HRU_to_grid: ArrayInt32,
    run_on_m: TwoDArrayFloat32,
    active_hru_indices: ArrayInt64,
    interflow_structural_depth_m: np.float32,
    macropore_infiltration_capacity_m_per_s: ArrayFloat32,
    karst_bypass_fraction: ArrayFloat32,
    structure_reaches_regolith: ArrayBool,
    drain_spacing_m: ArrayFloat32,
    bare_soil_crust_factor: np.float32,
    crust_formation_rain_m: np.float32,
    fluxes: LandSurfaceFluxes,
) -> tuple[
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
    TwoDArrayFloat64,
    ArrayFloat32,
    TwoDArrayFloat32,
    TwoDArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    TwoDArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    TwoDArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    ArrayFloat32,
    TwoDArrayFloat32,
    ArrayFloat32,
]:
    """The main land surface model of GEB.

    This function coordinates the vertical water balance for each grid cell, including:
    - Snow accumulation and melt
    - Interception
    - Infiltration (Green-Ampt with variable infiltration capacity runoff)
    - Soil moisture redistribution (Richards equation / Darcy's Law)
    - Evapotranspiration

    Args:
        unix_time_seconds: Current model time in seconds since the Unix epoch (January 1, 1970). Can be negative for dates before the epoch.
        land_use_type: Land use type of the hydrological response unit.
        slope_m_per_m: Slope of the hydrological response unit in m/m.
        hillslope_length_m: Hillslope length of the hydrological response unit in m.
        water_content_m: Soil water storage per layer (m), i.e. equivalent water depth in the layer.
        packed_soil_properties: Packed static 2D soil properties array of shape
            (num_cells, N_STATIC_SOIL_PROPS, N_SOIL_LAYERS), containing residual water content (m),
            wilting point (m), field capacity (m), saturation capacity (m), solid heat capacity (J/m2/K),
            saturated unfrozen thermal conductivity (W/m/K), saturated frozen thermal conductivity (W/m/K),
            dry soil thermal conductivity (W/m/K), sand percentage (%), soil layer height (m),
            bubbling pressure (m), pore size distribution parameter lambda (-), and horizontal and vertical
            saturated hydraulic conductivities (m/s).
        soil_enthalpy_J_per_m2: Soil enthalpy per layer (J/m2), relative to 0°C liquid water.
        root_depth_m: Root depth for the cell in meters.
        topwater_m: Topwater in meters, which is >=0 for paddy and 0 for non-paddy. Within
            this function topwater is used to add water from natural infiltration and
            irrigation and to calculate open water evaporation.
        variable_runoff_shape_beta: Variable infiltration capacity runoff model shape parameter for the cell.
        snow_water_equivalent_m: Snow water equivalent per layer in meters (shape: [n_cells, N_SNOW_LAYERS]).
        liquid_water_in_snow_m: Liquid water in snow per layer in meters (shape: [n_cells, N_SNOW_LAYERS]).
        snow_enthalpy_J_per_m2: Snow enthalpy per layer in J/m2 (shape: [n_cells, N_SNOW_LAYERS]).
        snow_density_kg_per_m3: Snow bulk density per layer in kg/m3 (shape: [n_cells, N_SNOW_LAYERS]).
        snow_albedo: Albedo of the snowpack per cell (-), updated in place as snow ages.
        interception_storage_m: Interception storage in meters.
        interception_capacity_m: Interception capacity in meters.
        pr_kg_per_m2_per_s: Precipitation rate in kg/m^2/s.
        tas_2m_K: 2m air temperature in Kelvin.
        dewpoint_tas_2m_K: 2m dewpoint temperature in Kelvin.
        ps_pascal: Surface pressure in Pascals.
        rlds_W_per_m2: Downward longwave radiation in W/m^2.
        rsds_W_per_m2: Downward shortwave radiation in W/m^2.
        wind_u10m_m_per_s: U component of 10m wind speed in m/s.
        wind_v10m_m_per_s: V component of 10m wind speed in m/s.
        CO2_ppm: Atmospheric CO2 concentration in ppm.
        crop_factor: Crop factor (FAO-56 crop coefficient for a wet soil surface) for each HRU. Dimensionless.
        basal_crop_factor: Basal crop factor (transpiration part of the crop factor) for each HRU. Dimensionless.
        maximum_crop_factor: Upper limit of the crop factor of a wet surface (FAO-56 Kc_max) for each HRU. Dimensionless.
        actual_irrigation_consumption_m: Actual irrigation consumption in meters.
        groundwater_depth_previous_day_m: Depth of the groundwater table below the surface of
            each HRU at the start of the previous day (m).
        groundwater_depth_m: Depth of the groundwater table below the surface of each HRU at
            the start of the day (m). The soil follows the water table one day behind: over
            the hours of the day the depth moves from the previous day's depth to this one,
            so the water table, and the water it releases to or takes from the soil, changes
            smoothly instead of in a step at midnight.
        rock_intake_conductivity_m_per_s: Conductivity of the rock directly below the soil column per HRU (m/s).
        wetting_front_depth_m: Wetting front depth in meters.
        wetting_front_suction_head_m: Wetting front suction head [m].
        wetting_front_moisture_deficit: Moisture deficit at the wetting front [-].
        macropore_storage_m: Water held in the macropores per HRU (m); updated in place.
        macropore_capacity_m: Volume of the macropores per unit area per HRU (m).
        macropore_contact_time_s: Time since water started to enter the macropores of
            the HRU (s), for the uptake through their walls; updated in place.
        crust_rain_m: Rain per unit area of exposed soil since the soil surface of the
            HRU was last loosened by frost or tillage (m); updated in place.
        green_ampt_active_layer_idx: Index of the active soil layer for Green-Ampt infiltration.
        crop_group_number: Crop group number per HRU, pre-resolved from land use type and crop map (see WOFOST 6.0).
        minimum_effective_root_depth_m: Minimum effective root depth in meters.
        interflow_structural_conductivity_m_per_s: Lateral conductivity of the soil structure at the surface per HRU (m/s).
        interflow_structural_depth_m: e-folding depth (m) of the structural lateral conductivity.
        macropore_infiltration_capacity_m_per_s: Macropore infiltration capacity per HRU (m/s).
        karst_bypass_fraction: Share of each HRU on karst (0-1), where macropore water passes the soil into the karst rock.
        drain_spacing_m: Spacing of field drains per HRU (m); 0 where not drained.
        structure_reaches_regolith: True per HRU where the layer below the soil
            profile is unconsolidated sediment, into which the soil structure
            continues (the cell's dominant substrate).
        bare_soil_crust_factor: Factor on the surface conductivity of bare soil with a
            fully developed crust.
        crust_formation_rain_m: Rain on exposed soil over which the crust develops (m).
        deep_soil_temperature_C: Deep soil temperature in Celsius.
        leaf_area_index: Leaf area index for the cell.
        rainfall_lookup_table: Precomputed lognormal weights lookup table of shape (table_size, 6).
        daily_reference_evapotranspiration_grass_m: Daily reference evapotranspiration for grass (meters).
        max_capillary_rise_m: Maximum available groundwater storage for capillary rise per cell in meters (grid-level, indexed via HRU_to_grid).
        HRU_to_grid: Mapping from HRU cell index to compressed grid index. If empty, forcing arrays are indexed directly by HRU index.
        run_on_m: Surface runoff from the land units higher up the hillslope that runs on to each
            land unit per hour (m/hour), shape (HRU, 24).
        active_hru_indices: Land units computed in this call (the others are left
            untouched).
        fluxes: Arrays for the daily fluxes of all land units
            (allocate_land_surface_fluxes); filled for the land units of this call and
            returned.

    Returns:
        Tuple of:
        - rain_m: Precipitation reaching the surface as rain (m).
        - snow_m: Precipitation reaching the surface as snow (m).
        - topwater_m: Updated depth of surface water (m).
        - reference_evapotranspiration_grass_m: Reference evapotranspiration for grass (m).
        - potential_open_water_evaporation_m: Potential evaporation of open water per hour (m).
        - snow_water_equivalent_m: Snow water equivalent (m).
        - liquid_water_in_snow_m: Liquid water in snow (m).
        - sublimation_m: Sublimation (m).
        - snow_enthalpy_J_per_m2: Snow enthalpy (J/m2).
        - snow_density_kg_per_m3: Snow density (kg/m3).
        - interception_storage_m: Interception storage (m).
        - interception_evaporation_m: Evaporation from interception storage, net of
            dew (m).
        - open_water_evaporation_m: Evaporation from open water (m).
        - runoff_m: Surface runoff (m).
        - groundwater_recharge_m: Groundwater recharge (m).
        - interflow_m: Lateral subsurface flow (m).
        - bare_soil_evaporation: Evaporation from bare soil (m).
        - transpiration_m: Total transpiration (m).
        - potential_transpiration_m: Potential transpiration (m).
        - potential_evapotranspiration_m: Potential evapotranspiration (m).
        - soil_boundary_enthalpy_flux_J_per_m2: Net enthalpy flux entering the soil
            from the boundary (J/m2).
        - rain_advection_enthalpy_flux_J_per_m2: Enthalpy carried into the soil by
            rain (J/m2).
        - evaporative_cooling_enthalpy_loss_J_per_m2: Enthalpy loss due to
            evaporative cooling (J/m2).
        - interflow_enthalpy_loss_J_per_m2: Enthalpy loss carried by interflow (J/m2).
        - groundwater_recharge_enthalpy_loss_J_per_m2: Enthalpy loss carried by
            groundwater recharge (J/m2).
        - transpiration_enthalpy_loss_J_per_m2: Enthalpy loss carried by
            transpiration (J/m2).
        - top_soil_infiltration_m: Infiltration into the top soil layer (m).
        - top_soil_rise_from_layer_2_m: Upward redistribution from the second soil
            layer into the top soil layer (m).
        - top_soil_percolation_to_layer_2_m: Percolation from the top soil layer to
            layer 2 (m).
        - top_soil_transpiration_m: Transpiration extracted specifically from the
            top soil layer (m).
        - evapotranspiration_m: Actual hourly evapotranspiration (m/hour).
        - dew_m: Dew condensed on the vegetation and soil (m); included as negative
            evaporation in interception_evaporation_m.
    """
    CO2_induced_crop_factor_adustment: np.float32 = np.float32(
        get_CO2_induced_crop_factor_adustment(CO2_ppm)
    )

    # convert values to substep (i.e., per hour)
    actual_irrigation_consumption_m: ArrayFloat32 = (
        actual_irrigation_consumption_m / np.float32(24.0)
    )

    # daily fluxes, filled for the land units of this call
    capillar_rise_m: ArrayFloat32 = fluxes.capillar_rise_m
    runoff_m: TwoDArrayFloat32 = fluxes.runoff_m
    interflow_m: TwoDArrayFloat32 = fluxes.interflow_m
    potential_open_water_evaporation_m: TwoDArrayFloat32 = (
        fluxes.potential_open_water_evaporation_m
    )
    evapotranspiration_m: TwoDArrayFloat32 = fluxes.evapotranspiration_m
    reference_evapotranspiration_grass_m: ArrayFloat32 = (
        fluxes.reference_evapotranspiration_grass_m
    )
    rain_m: ArrayFloat32 = fluxes.rain_m
    snow_m: ArrayFloat32 = fluxes.snow_m
    sublimation_m: ArrayFloat32 = fluxes.sublimation_m
    interception_evaporation_m: ArrayFloat32 = fluxes.interception_evaporation_m
    dew_m: ArrayFloat32 = fluxes.dew_m
    open_water_evaporation_m: ArrayFloat32 = fluxes.open_water_evaporation_m
    bare_soil_evaporation: ArrayFloat32 = fluxes.bare_soil_evaporation
    potential_transpiration_m: ArrayFloat32 = fluxes.potential_transpiration_m
    potential_evapotranspiration_m: ArrayFloat32 = fluxes.potential_evapotranspiration_m
    transpiration_m: ArrayFloat32 = fluxes.transpiration_m
    groundwater_recharge_m: ArrayFloat32 = fluxes.groundwater_recharge_m
    top_soil_infiltration_m: ArrayFloat32 = fluxes.top_soil_infiltration_m
    top_soil_rise_from_layer_2_m: ArrayFloat32 = fluxes.top_soil_rise_from_layer_2_m
    top_soil_percolation_to_layer_2_m: ArrayFloat32 = (
        fluxes.top_soil_percolation_to_layer_2_m
    )
    top_soil_transpiration_m: ArrayFloat32 = fluxes.top_soil_transpiration_m
    soil_boundary_enthalpy_flux_J_per_m2: ArrayFloat32 = (
        fluxes.soil_boundary_enthalpy_flux_J_per_m2
    )
    rain_advection_enthalpy_flux_J_per_m2: ArrayFloat32 = (
        fluxes.rain_advection_enthalpy_flux_J_per_m2
    )
    evaporative_cooling_enthalpy_loss_J_per_m2: ArrayFloat32 = (
        fluxes.evaporative_cooling_enthalpy_loss_J_per_m2
    )
    interflow_enthalpy_loss_J_per_m2: ArrayFloat32 = (
        fluxes.interflow_enthalpy_loss_J_per_m2
    )
    groundwater_recharge_enthalpy_loss_J_per_m2: ArrayFloat32 = (
        fluxes.groundwater_recharge_enthalpy_loss_J_per_m2
    )
    transpiration_enthalpy_loss_J_per_m2: ArrayFloat32 = (
        fluxes.transpiration_enthalpy_loss_J_per_m2
    )

    for active_index in prange(active_hru_indices.size):
        i: int = active_hru_indices[active_index]
        grid_i: int = HRU_to_grid[i]
        # Track remaining available groundwater storage across the 24 hourly sub-steps
        # to ensure capillary rise does not overdraw the aquifer during the daily step.
        remaining_capillary_rise_m: np.float32 = max_capillary_rise_m[grid_i]
        # Use stack-allocated arrays to avoid heap allocations in the parallel cell loop
        water_content_before_transpiration_m: ArrayFloat32 = stack_empty(
            N_SOIL_LAYERS, np.float32
        )
        snow_water_equivalent_layers_m = stack_empty(N_SNOW_LAYERS, np.float64)
        snow_enthalpy_layers_J_per_m2 = stack_empty(N_SNOW_LAYERS, np.float32)
        snow_density_layers_kg_per_m3 = stack_empty(N_SNOW_LAYERS, np.float32)

        # The soil properties of this land unit, copied to the stack for the day: the
        # compiler can then keep them in registers over the 24 hours, which it cannot
        # for views of the shared array (packed per land unit, so the 14 properties
        # of its layers are read from consecutive cache lines).
        wres: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        wilting_point_m: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        field_capacity_m: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        saturated_water_content_m: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        solid_heat_capacity: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        thermal_cond_unfrozen: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        thermal_cond_frozen: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        thermal_cond_dry: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        sand_percentage_cell: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        soil_layer_height_cell: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        bubbling_pressure_cell: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        lambda_pore_size_cell: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        horizontal_conductivity_cell: ArrayFloat32 = stack_empty(
            N_SOIL_LAYERS, np.float32
        )
        vertical_conductivity_cell: ArrayFloat32 = stack_empty(
            N_SOIL_LAYERS, np.float32
        )
        for layer in range(N_SOIL_LAYERS):
            wres[layer] = packed_soil_properties[
                i, SOIL_PROP_WATER_CONTENT_RESIDUAL_M, layer
            ]
            wilting_point_m[layer] = packed_soil_properties[
                i, SOIL_PROP_WATER_CONTENT_WILTING_POINT_M, layer
            ]
            field_capacity_m[layer] = packed_soil_properties[
                i, SOIL_PROP_WATER_CONTENT_FIELD_CAPACITY_M, layer
            ]
            saturated_water_content_m[layer] = packed_soil_properties[
                i, SOIL_PROP_WATER_CONTENT_SATURATED_M, layer
            ]
            solid_heat_capacity[layer] = packed_soil_properties[
                i, SOIL_PROP_SOLID_HEAT_CAPACITY_J_PER_M2_K, layer
            ]
            thermal_cond_unfrozen[layer] = packed_soil_properties[
                i, SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_UNFROZEN_W_PER_M_K, layer
            ]
            thermal_cond_frozen[layer] = packed_soil_properties[
                i, SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_FROZEN_W_PER_M_K, layer
            ]
            thermal_cond_dry[layer] = packed_soil_properties[
                i, SOIL_PROP_THERMAL_CONDUCTIVITY_DRY_SOIL_W_PER_M_K, layer
            ]
            sand_percentage_cell[layer] = packed_soil_properties[
                i, SOIL_PROP_SAND_PERCENTAGE, layer
            ]
            soil_layer_height_cell[layer] = packed_soil_properties[
                i, SOIL_PROP_SOIL_LAYER_HEIGHT_M, layer
            ]
            bubbling_pressure_cell[layer] = packed_soil_properties[
                i, SOIL_PROP_BUBBLING_PRESSURE_M_POSITIVE, layer
            ]
            lambda_pore_size_cell[layer] = packed_soil_properties[
                i, SOIL_PROP_LAMBDA_PORE_SIZE_DISTRIBUTION, layer
            ]
            horizontal_conductivity_cell[layer] = packed_soil_properties[
                i, SOIL_PROP_HORIZONTAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S, layer
            ]
            vertical_conductivity_cell[layer] = packed_soil_properties[
                i, SOIL_PROP_VERTICAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S, layer
            ]
        # Specific retention: the water left when a saturated zone in the soil has
        # drained; the hillslope store (interflow and saturated area) holds the water
        # above it (the specific yield).
        specific_retention_m: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        set_specific_retention(
            water_content_residual_m=wres,
            water_content_saturated_m=saturated_water_content_m,
            water_content_field_capacity_m=field_capacity_m,
            soil_layer_height_m=soil_layer_height_cell,
            bubbling_pressure_m_positive=bubbling_pressure_cell,
            lambda_=lambda_pore_size_cell,
            water_content_specific_retention_m=specific_retention_m,
        )
        # soil constants of the redistribution between the layers, the same every hour
        structure_decay_at_layer_centre: ArrayFloat32 = stack_empty(
            N_SOIL_LAYERS, np.float32
        )
        structure_decay_at_layer_bottom: ArrayFloat32 = stack_empty(
            N_SOIL_LAYERS, np.float32
        )
        pore_size_index_cell: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        inverse_lambda_cell: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        retention_saturation_cell: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        set_redistribution_soil_constants(
            soil_layer_height_m=soil_layer_height_cell,
            lambda_=lambda_pore_size_cell,
            water_content_specific_retention_m=specific_retention_m,
            water_content_residual_m=wres,
            water_content_saturated_m=saturated_water_content_m,
            interflow_structural_depth_m=interflow_structural_depth_m,
            structure_decay_at_layer_centre=structure_decay_at_layer_centre,
            structure_decay_at_layer_bottom=structure_decay_at_layer_bottom,
            pore_size_index=pore_size_index_cell,
            inverse_lambda=inverse_lambda_cell,
            retention_saturation=retention_saturation_cell,
        )

        snow_water_equivalent_top_m_cell = snow_water_equivalent_m[i, 0]
        snow_water_equivalent_bottom_m_cell = snow_water_equivalent_m[i, 1]
        liquid_water_top_m_cell = liquid_water_in_snow_m[i, 0]
        liquid_water_bottom_m_cell = liquid_water_in_snow_m[i, 1]
        snow_enthalpy_top_J_per_m2_cell = snow_enthalpy_J_per_m2[i, 0]
        snow_enthalpy_bottom_J_per_m2_cell = snow_enthalpy_J_per_m2[i, 1]
        snow_density_top_kg_per_m3_cell = snow_density_kg_per_m3[i, 0]
        snow_density_bottom_kg_per_m3_cell = snow_density_kg_per_m3[i, 1]

        topwater_m_cell: np.float32 = topwater_m[i]
        interception_storage_m_cell: np.float32 = interception_storage_m[i]
        # the leaf area is the same all day, and so is the cover it gives
        rain_canopy_cover_fraction_cell: np.float32 = get_rain_canopy_cover_fraction(
            leaf_area_index[i]
        )
        soil_cover_fraction_cell: np.float32 = get_soil_cover_fraction(
            land_use_type[i], leaf_area_index[i]
        )

        # Initialize daily outputs inside prange for NUMA first-touch placement
        capillar_rise_m[i] = np.float32(0.0)
        reference_evapotranspiration_grass_m[i] = np.float32(0.0)
        rain_m[i] = np.float32(0.0)
        snow_m[i] = np.float32(0.0)
        sublimation_m[i] = np.float32(0.0)
        interception_evaporation_m[i] = np.float32(0.0)
        dew_m[i] = np.float32(0.0)
        open_water_evaporation_m[i] = np.float32(0.0)
        bare_soil_evaporation[i] = np.float32(0.0)
        potential_transpiration_m[i] = np.float32(0.0)
        potential_evapotranspiration_m[i] = np.float32(0.0)
        transpiration_m[i] = np.float32(0.0)
        groundwater_recharge_m[i] = np.float32(0.0)
        top_soil_infiltration_m[i] = np.float32(0.0)
        top_soil_rise_from_layer_2_m[i] = np.float32(0.0)
        top_soil_percolation_to_layer_2_m[i] = np.float32(0.0)
        top_soil_transpiration_m[i] = np.float32(0.0)
        soil_boundary_enthalpy_flux_J_per_m2[i] = np.float32(0.0)
        rain_advection_enthalpy_flux_J_per_m2[i] = np.float32(0.0)
        evaporative_cooling_enthalpy_loss_J_per_m2[i] = np.float32(0.0)
        interflow_enthalpy_loss_J_per_m2[i] = np.float32(0.0)
        groundwater_recharge_enthalpy_loss_J_per_m2[i] = np.float32(0.0)
        transpiration_enthalpy_loss_J_per_m2[i] = np.float32(0.0)

        # Update deep soil temperature boundary condition using exponential moving average of 2m air temperature
        temperature_sum_K: np.float32 = np.float32(0.0)
        for h in range(24):
            temperature_sum_K += tas_2m_K[grid_i, h]
        mean_daily_temperature_C: np.float32 = (
            temperature_sum_K / np.float32(24.0)
        ) - KELVIN_OFFSET
        deep_soil_temperature_C[i] = (
            deep_soil_temperature_C[i] * DEEP_SOIL_ONE_MINUS_ALPHA
            + mean_daily_temperature_C * DEEP_SOIL_ALPHA
        )

        # Soil and ponded-water evaporation of the previous hour, whose latent heat leaves
        # the soil surface (get_evaporative_cooling_J_per_m2). Zero at midnight: no evaporation
        # in the last hour of the night, so no state is carried between days.
        soil_surface_evaporation_previous_hour_m: np.float32 = np.float32(0.0)

        # The soil layers of this land unit, copied to the stack for the day and
        # written back after the last hour. All hourly code below works on these
        # copies; water_content_m[i] and soil_enthalpy_J_per_m2[i] are stale until then.
        water_content_row_m: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
        soil_enthalpy_row_J_per_m2: ArrayFloat32 = stack_empty(
            N_SOIL_LAYERS, np.float32
        )
        for layer in range(N_SOIL_LAYERS):
            water_content_row_m[layer] = water_content_m[i, layer]
            soil_enthalpy_row_J_per_m2[layer] = soil_enthalpy_J_per_m2[i, layer]

        for hour in range(24):
            # Climate values for current hour (direct grid lookup [grid_i, hour])
            tas_2m_K_this_hour = tas_2m_K[grid_i, hour]
            ps_pascal_this_hour = ps_pascal[grid_i, hour]
            rlds_W_per_m2_this_hour = rlds_W_per_m2[grid_i, hour]
            rsds_W_per_m2_this_hour = rsds_W_per_m2[grid_i, hour]
            pr_kg_per_m2_per_s_this_hour = pr_kg_per_m2_per_s[grid_i, hour]

            tas_C: np.float32 = tas_2m_K_this_hour - KELVIN_OFFSET
            dewpoint_tas_C: np.float32 = dewpoint_tas_2m_K[grid_i, hour] - KELVIN_OFFSET

            wind_u = wind_u10m_m_per_s[grid_i, hour]
            wind_v = wind_v10m_m_per_s[grid_i, hour]
            wind_10m_m_per_s: np.float32 = np.sqrt(
                wind_u * wind_u + wind_v * wind_v
            )  # Wind speed at 10m height

            # Weather terms shared by snow and the evaporation of all surfaces
            weather: HourlyWeather = get_hourly_weather(
                tas_C=tas_C,
                dewpoint_tas_C=dewpoint_tas_C,
                ps_pa=ps_pascal_this_hour,
                rsds_W_per_m2=rsds_W_per_m2_this_hour,
                rlds_W_per_m2=rlds_W_per_m2_this_hour,
                wind_10m_m_per_s=wind_10m_m_per_s,
            )

            (
                rain_m_cell,
                snow_m_cell,
                snow_water_equivalent_top_m_cell,
                liquid_water_top_m_cell,
                snow_enthalpy_top_J_per_m2_cell,
                snow_density_top_kg_per_m3_cell,
                snow_water_equivalent_bottom_m_cell,
                liquid_water_bottom_m_cell,
                snow_enthalpy_bottom_J_per_m2_cell,
                snow_density_bottom_kg_per_m3_cell,
            ) = apply_precipitation_compaction_and_top_layer_transfer(
                pr_kg_per_m2_per_s=pr_kg_per_m2_per_s_this_hour,
                air_temperature_C=tas_C,
                relative_humidity_percent=weather.relative_humidity_percent,
                swe_top_m=snow_water_equivalent_top_m_cell,
                liquid_water_top_m=liquid_water_top_m_cell,
                enthalpy_top_J_per_m2=snow_enthalpy_top_J_per_m2_cell,
                density_top_kg_per_m3=snow_density_top_kg_per_m3_cell,
                swe_bottom_m=snow_water_equivalent_bottom_m_cell,
                liquid_water_bottom_m=liquid_water_bottom_m_cell,
                enthalpy_bottom_J_per_m2=snow_enthalpy_bottom_J_per_m2_cell,
                density_bottom_kg_per_m3=snow_density_bottom_kg_per_m3_cell,
                compaction_timestep_s=(
                    np.float32(86400.0) if hour == 0 else np.float32(0.0)
                ),
            )

            rain_m[i] += rain_m_cell
            snow_m[i] += snow_m_cell

            snow_water_equivalent_layers_m[0] = snow_water_equivalent_top_m_cell
            snow_water_equivalent_layers_m[1] = snow_water_equivalent_bottom_m_cell
            snow_enthalpy_layers_J_per_m2[0] = snow_enthalpy_top_J_per_m2_cell
            snow_enthalpy_layers_J_per_m2[1] = snow_enthalpy_bottom_J_per_m2_cell
            snow_density_layers_kg_per_m3[0] = snow_density_top_kg_per_m3_cell
            snow_density_layers_kg_per_m3[1] = snow_density_bottom_kg_per_m3_cell

            snow_albedo[i] = update_snow_albedo(
                snow_albedo=snow_albedo[i],
                snowfall_m=snow_m_cell,
                total_snow_water_equivalent_m=np.float32(
                    snow_water_equivalent_top_m_cell
                    + snow_water_equivalent_bottom_m_cell
                ),
                is_melting=bool(
                    liquid_water_top_m_cell > 0.0 or tas_C > np.float32(0.0)
                ),
                timestep_s=np.float32(3600.0),
            )
            snow_albedo_cell: np.float32 = snow_albedo[i]

            # only the leaf area above the snow intercepts radiation
            snow_depth_m: np.float32 = get_snow_depth_m(
                snow_water_equivalent_top_m_cell,
                snow_density_top_kg_per_m3_cell,
                snow_water_equivalent_bottom_m_cell,
                snow_density_bottom_kg_per_m3_cell,
            )
            leaf_area_index_above_snow: np.float32 = leaf_area_index[i] * (
                np.float32(1.0)
                - get_vegetation_fraction_buried_by_snow(
                    snow_depth_m,
                    get_vegetation_roughness_length_m(land_use_type[i]),
                )
            )

            soil_enthalpy_before_solver_J_per_m2 = np.float32(0)
            for layer in range(N_SOIL_LAYERS):
                soil_enthalpy_before_solver_J_per_m2 += soil_enthalpy_row_J_per_m2[
                    layer
                ]

            (
                soil_heat_flux_W_per_m2_cell,
                top_layer_frozen_fraction,
            ) = solve_soil_enthalpy_column(
                soil_enthalpies_J_per_m2=soil_enthalpy_row_J_per_m2,
                layer_thicknesses_m=soil_layer_height_cell,
                thermal_conductivity_dry_soil_W_per_m_K=thermal_cond_dry,
                solid_heat_capacities_J_per_m2_K=solid_heat_capacity,
                thermal_conductivity_saturated_unfrozen_W_per_m_K=thermal_cond_unfrozen,
                thermal_conductivity_saturated_frozen_W_per_m_K=thermal_cond_frozen,
                water_content_saturated_m=saturated_water_content_m,
                sand_percentage=sand_percentage_cell,
                water_content_m=water_content_row_m,
                shortwave_radiation_W_per_m2=rsds_W_per_m2_this_hour,
                longwave_radiation_W_per_m2=rlds_W_per_m2_this_hour,
                air_temperature_K=tas_2m_K_this_hour,
                wind_speed_10m_m_per_s=wind_10m_m_per_s,
                surface_pressure_pa=ps_pascal_this_hour,
                timestep_seconds=np.float32(3600.0),
                deep_soil_temperature_C=deep_soil_temperature_C[i],
                soil_emissivity=SOIL_EMISSIVITY,
                soil_albedo=SOIL_ALBEDO,
                leaf_area_index=leaf_area_index_above_snow,
                snow_water_equivalent_m=snow_water_equivalent_layers_m,
                snow_enthalpy_J_per_m2=snow_enthalpy_layers_J_per_m2,
                snow_density_kg_per_m3=snow_density_layers_kg_per_m3,
                topwater_m=topwater_m_cell,
                snow_albedo=snow_albedo_cell,
            )
            snow_enthalpy_top_J_per_m2_cell = snow_enthalpy_layers_J_per_m2[0]
            snow_enthalpy_bottom_J_per_m2_cell = snow_enthalpy_layers_J_per_m2[1]

            soil_enthalpy_J_per_m2_cell = np.float32(0.0)
            for layer in range(N_SOIL_LAYERS):
                soil_enthalpy_J_per_m2_cell += soil_enthalpy_row_J_per_m2[layer]

            soil_boundary_enthalpy_flux_J_per_m2[i] += (
                soil_enthalpy_J_per_m2_cell - soil_enthalpy_before_solver_J_per_m2
            )

            soil_heat_flux_W_per_m2_cell = get_soil_heat_flux_net_of_evaporation(
                surface_heat_flux_W_per_m2=soil_heat_flux_W_per_m2_cell,
                soil_surface_evaporation_m_per_hour=soil_surface_evaporation_previous_hour_m,
            )

            (
                reference_evapotranspiration_grass_m_hour_cell,
                wet_vegetation_evaporation_m_hour_cell,
                potential_open_water_evaporation_m_hour_cell,
            ) = get_reference_evapotranspiration(
                weather=weather,
                soil_heat_flux_W_per_m2=soil_heat_flux_W_per_m2_cell,
            )

            dew_m_cell_hour: np.float32 = get_dew(
                wet_vegetation_evaporation_m=wet_vegetation_evaporation_m_hour_cell,
                snow_water_equivalent_m=snow_water_equivalent_top_m_cell
                + snow_water_equivalent_bottom_m_cell,
            )
            reference_evapotranspiration_grass_m_hour_cell = max(
                reference_evapotranspiration_grass_m_hour_cell, np.float32(0.0)
            )
            potential_open_water_evaporation_m_hour_cell = max(
                potential_open_water_evaporation_m_hour_cell, np.float32(0.0)
            )

            reference_evapotranspiration_grass_m[i] += (
                reference_evapotranspiration_grass_m_hour_cell
            )
            potential_open_water_evaporation_m[i, hour] = (
                potential_open_water_evaporation_m_hour_cell
            )

            # FAO-56 dual crop coefficient; the CO2 adjustment reduces transpiration
            # only. The energy-limited soil evaporation is reduced later by the
            # drying of the soil surface (calculate_bare_soil_evaporation).
            potential_transpiration_m_cell_hour: np.float32
            potential_direct_evaporation_m: np.float32
            energy_limited_soil_evaporation_m: np.float32
            (
                potential_transpiration_m_cell_hour,
                potential_direct_evaporation_m,
                energy_limited_soil_evaporation_m,
            ) = get_potential_transpiration_and_soil_evaporation(
                reference_evapotranspiration_grass_m=reference_evapotranspiration_grass_m_hour_cell,
                crop_factor=crop_factor[i],
                basal_crop_factor=basal_crop_factor[i],
                maximum_crop_factor=maximum_crop_factor[i],
                CO2_induced_crop_factor_adustment=CO2_induced_crop_factor_adustment,
            )
            potential_evapotranspiration_m[i] += (
                potential_transpiration_m_cell_hour + potential_direct_evaporation_m
            )
            if land_use_type[i] == SEALED:
                # Water on the paved surface (wetted roofs and roads, puddles)
                # evaporates as from open water: a smooth wet surface without surface
                # resistance. The garden soil of the unpaved part only transpires.
                potential_direct_evaporation_m = (
                    potential_open_water_evaporation_m_hour_cell
                )

            # Water on leaves evaporates without stomatal resistance, at the rate of
            # a wet canopy, not limited by the crop-factor potential.
            if land_use_type[i] == FOREST:
                potential_interception_evaporation_m: np.float32 = (
                    get_wet_forest_canopy_evaporation(weather)
                )
            else:
                potential_interception_evaporation_m = max(
                    wet_vegetation_evaporation_m_hour_cell, np.float32(0.0)
                )
            (
                interception_storage_m_cell,
                throughfall_m,
                interception_evaporation_m_cell_hour,
                potential_transpiration_m_cell_hour,
                potential_direct_evaporation_m,
            ) = interception(
                rainfall_m=rain_m_cell,
                # dew condenses on the leaves (excess over the capacity, or all of it
                # without canopy, drips to the surface)
                storage_m=interception_storage_m_cell + dew_m_cell_hour,
                capacity_m=interception_capacity_m[i],
                potential_interception_evaporation_m=potential_interception_evaporation_m,
                potential_transpiration_m=potential_transpiration_m_cell_hour,
                potential_direct_evaporation_m=potential_direct_evaporation_m,
                canopy_cover_fraction=rain_canopy_cover_fraction_cell,
            )

            # dew is booked as negative evaporation: net latent heat flux, as measured
            # by flux towers
            interception_evaporation_m_cell_hour -= dew_m_cell_hour
            interception_evaporation_m[i] += interception_evaporation_m_cell_hour
            dew_m[i] += dew_m_cell_hour

            (
                snow_water_equivalent_top_m_cell,
                liquid_water_top_m_cell,
                snow_enthalpy_top_J_per_m2_cell,
                snow_density_top_kg_per_m3_cell,
                snow_water_equivalent_bottom_m_cell,
                liquid_water_bottom_m_cell,
                snow_enthalpy_bottom_J_per_m2_cell,
                snow_density_bottom_kg_per_m3_cell,
                _,  # snow_melt_m_per_hour
                runoff_from_melt_m,
                _,  # rainfall_that_resulted_in_runoff_if_interception_was_not_considered_m_per_hour
                sublimation_m_cell_hour,
                _,  # refreezing
            ) = update_snow_mass_and_phase(
                rainfall_m_per_hour=throughfall_m,
                swe_top_m=snow_water_equivalent_top_m_cell,
                liquid_water_top_m=liquid_water_top_m_cell,
                enthalpy_top_J_per_m2=snow_enthalpy_top_J_per_m2_cell,
                density_top_kg_per_m3=snow_density_top_kg_per_m3_cell,
                swe_bottom_m=snow_water_equivalent_bottom_m_cell,
                liquid_water_bottom_m=liquid_water_bottom_m_cell,
                enthalpy_bottom_J_per_m2=snow_enthalpy_bottom_J_per_m2_cell,
                density_bottom_kg_per_m3=snow_density_bottom_kg_per_m3_cell,
                air_temperature_C=tas_C,
                vapor_pressure_air_Pa=weather.actual_vapour_pressure_kPa
                * np.float32(1000.0),
                air_pressure_Pa=ps_pascal_this_hour,
                wind_10m_m_per_s=wind_10m_m_per_s,
                activate_layer_thickness_m=np.float32(0.2),
            )

            sublimation_m[i] += sublimation_m_cell_hour

            # rain and snowmelt, plus the surface runoff that runs on from the land
            # units higher up the hillslope
            natural_available_water_infiltration_m: np.float32 = (
                runoff_from_melt_m + run_on_m[i, hour]
            )

            potential_direct_evaporation_m, potential_transpiration_m_cell_hour = (
                limit_evaporation_under_snow(
                    land_use_type=land_use_type[i],
                    snow_water_equivalent_m=np.float32(
                        snow_water_equivalent_top_m_cell
                        + snow_water_equivalent_bottom_m_cell
                    ),
                    potential_direct_evaporation_m=potential_direct_evaporation_m,
                    potential_transpiration_m=potential_transpiration_m_cell_hour,
                )
            )

            topwater_m_cell, open_water_evaporation_m_cell_hour = (
                add_water_to_topwater_and_evaporate_open_water(
                    natural_available_water_infiltration_m=natural_available_water_infiltration_m,
                    actual_irrigation_consumption_m=actual_irrigation_consumption_m[i],
                    land_use_type=land_use_type[i],
                    potential_direct_evaporation_m=potential_direct_evaporation_m,
                    topwater_m=topwater_m_cell,
                )
            )
            open_water_evaporation_m[i] += open_water_evaporation_m_cell_hour

            # Only newly added liquid surface water should advect rain heat here.
            # Pre-existing ponded water is already part of the top-soil control
            # volume and must not be reheated every infiltration call.
            new_surface_water_input_m: np.float32 = (
                natural_available_water_infiltration_m
                + actual_irrigation_consumption_m[i]
            )

            soil_is_frozen = top_layer_frozen_fraction > np.float32(0.0)
            # Over the whole profile: macropore infiltration carries heat from the top
            # layer to deeper layers.
            top_soil_enthalpy_before_rain_advection_J_per_m2: np.float32 = (
                soil_enthalpy_row_J_per_m2.sum()
            )

            groundwater_depth_hour_m: np.float32 = groundwater_depth_previous_day_m[
                i
            ] + (
                groundwater_depth_m[i] - groundwater_depth_previous_day_m[i]
            ) * np.float32(hour + 1) / np.float32(24.0)
            # conductivity of the substrate below the soil column
            substrate_conductivity_m_per_s: np.float32 = get_substrate_conductivity(
                regolith_layer_thickness_m=soil_layer_height_cell[REGOLITH_LAYER_INDEX],
                regolith_conductivity_m_per_s=vertical_conductivity_cell[
                    REGOLITH_LAYER_INDEX
                ],
                rock_conductivity_m_per_s=rock_intake_conductivity_m_per_s[i],
            )
            # Free water of the lowest layer perches on the substrate only as far as
            # the substrate conducts less than the soil.
            base_perched_fraction: np.float32 = get_base_perched_fraction(
                groundwater_depth_m=groundwater_depth_hour_m,
                soil_depth_m=soil_layer_height_cell.sum(),
                substrate_conductivity_m_per_s=substrate_conductivity_m_per_s,
                bottom_layer_conductivity_m_per_s=vertical_conductivity_cell[-1],
            )
            # Filling of the hillslope store with perched water, for the saturated
            # area: the same store that gives the interflow.
            dunne_effective_saturation: np.float32 = get_hillslope_store_filling(
                water_content_m=water_content_row_m,
                water_content_specific_retention_m=specific_retention_m,
                water_content_saturated_m=saturated_water_content_m,
                soil_layer_height_m=soil_layer_height_cell,
                groundwater_depth_m=groundwater_depth_hour_m,
                base_perched_fraction=base_perched_fraction,
            )
            # frost breaks the crust; rain on snow-free soil builds it again
            if soil_is_frozen:
                crust_rain_m[i] = np.float32(0.0)
            elif snow_water_equivalent_top_m_cell <= np.float32(0.0):
                crust_rain_m[i] += throughfall_m
            surface_crust_factor_cell: np.float32 = get_surface_crust_factor(
                soil_cover_fraction_cell,
                crust_rain_m[i],
                bare_soil_crust_factor,
                crust_formation_rain_m,
            )
            field_drain_depth_cell_m: np.float32 = np.float32(0.0)
            if drain_spacing_m[i] > np.float32(0.0):
                field_drain_depth_cell_m = FIELD_DRAIN_DEPTH_M
            (
                topwater_m_cell,
                direct_runoff_m,
                groundwater_recharge_from_infiltraton_m,
                infiltration_amount,
                wetting_front_depth_m[i],
                wetting_front_suction_head_m[i],
                wetting_front_moisture_deficit[i],
                green_ampt_active_layer_idx[i],
                soil_enthalpy_row_J_per_m2[0],
                karst_bypass_recharge_m,
            ) = infiltration(
                seed=(unix_time_seconds + hour * np.int64(3600)) ^ np.int64(i),
                ws=saturated_water_content_m,
                wres=wres,
                wfc=field_capacity_m,
                saturated_hydraulic_conductivity_m_per_s=vertical_conductivity_cell,
                substrate_conductivity_m_per_s=substrate_conductivity_m_per_s,
                land_use_type=land_use_type[i],
                w=water_content_row_m,
                topwater_m=topwater_m_cell,
                wetting_front_depth_m=wetting_front_depth_m[i],
                wetting_front_suction_head_m=wetting_front_suction_head_m[i],
                wetting_front_moisture_deficit=wetting_front_moisture_deficit[i],
                green_ampt_active_layer_idx=green_ampt_active_layer_idx[i],
                variable_runoff_shape_beta=variable_runoff_shape_beta[i],
                surface_crust_factor=surface_crust_factor_cell,
                bubbling_pressure_m_positive=bubbling_pressure_cell,
                soil_layer_height_m=soil_layer_height_cell,
                lambda_pore_size_distribution=lambda_pore_size_cell,
                soil_enthalpy_J_per_m2=soil_enthalpy_row_J_per_m2,
                solid_heat_capacity_J_per_m2_K=solid_heat_capacity,
                rain_temperature_C=tas_C,
                new_surface_water_input_m=new_surface_water_input_m,
                rainfall_lookup_table=rainfall_lookup_table,
                slope_m_per_m=slope_m_per_m[i],
                field_drain_depth_m=field_drain_depth_cell_m,
                dunne_effective_saturation=dunne_effective_saturation,
                macropore_infiltration_capacity_m_per_s=macropore_infiltration_capacity_m_per_s[
                    i
                ],
                karst_bypass_fraction=karst_bypass_fraction[i],
                macropore_contact_time_s=macropore_contact_time_s[i : i + 1],
                macropore_storage_m=macropore_storage_m[i : i + 1],
                macropore_capacity_m=macropore_capacity_m[i],
                structural_depth_m=interflow_structural_depth_m,
                structure_reaches_regolith=structure_reaches_regolith[i],
            )

            runoff_m[i, hour] = direct_runoff_m
            groundwater_recharge_m[i] += groundwater_recharge_from_infiltraton_m
            top_soil_infiltration_m[i] += infiltration_amount

            # net heat change of the soil by the infiltration step: the heat of the
            # rain minus that leaving with direct runoff and with water that bypasses
            # the soil through karst fissures (at the top-layer temperature), so it
            # can be negative
            rain_advection_enthalpy_flux_J_per_m2[i] += (
                soil_enthalpy_row_J_per_m2.sum()
                - top_soil_enthalpy_before_rain_advection_J_per_m2
            )

            # Redistribution between soil layers, including percolation to groundwater.
            # The structure conductivity is not reduced by the crust, which only closes
            # the entrances.
            structural_vertical_conductivity_cell_m_per_s: np.float32 = (
                macropore_infiltration_capacity_m_per_s[i]
            )
            gw_ksat_m_per_s = np.float32(0.0)
            # Only recharge through a saturated soil column (wetting front at the
            # bottom) replaces the drainage of the soil; water that bypassed the soil
            # through karst fissures does not stop the soil from draining.
            if (
                groundwater_recharge_from_infiltraton_m - karst_bypass_recharge_m
                <= np.float32(0.0)
            ):
                gw_ksat_m_per_s = substrate_conductivity_m_per_s

            (
                top_soil_percolation_ross,
                top_soil_rise_ross,
                percolation_to_groundwater_ross,
                capillary_rise_ross,
                percolation_to_groundwater_enthalpy_loss_ross,
                total_lateral_outflow_ross,
                interflow_enthalpy_loss_ross,
            ) = distribute_soil_water_ross(
                timestep_length_s=np.float32(3600.0),
                water_content_m=water_content_row_m,
                water_content_residual_m=wres,
                water_content_saturated_m=saturated_water_content_m,
                water_content_specific_retention_m=specific_retention_m,
                soil_enthalpy_J_per_m2=soil_enthalpy_row_J_per_m2,
                solid_heat_capacity_J_per_m2_K=solid_heat_capacity,
                vertical_saturated_hydraulic_conductivity_m_per_s=vertical_conductivity_cell,
                horizontal_saturated_hydraulic_conductivity_m_per_s=horizontal_conductivity_cell,
                soil_layer_height=soil_layer_height_cell,
                bubbling_pressure_m_positive=bubbling_pressure_cell,
                lambda_=lambda_pore_size_cell,
                slope_m_per_m=slope_m_per_m[i],
                hillslope_length_m=hillslope_length_m[i],
                interflow_structural_conductivity_m_per_s=interflow_structural_conductivity_m_per_s[
                    i
                ],
                green_ampt_active_layer_idx=green_ampt_active_layer_idx[i],
                topwater_m=topwater_m_cell,
                gw_ksat_m_per_s=gw_ksat_m_per_s,
                groundwater_depth_m=groundwater_depth_hour_m,
                deep_soil_temperature_C=deep_soil_temperature_C[i],
                max_capillary_rise_m=remaining_capillary_rise_m,
                structure_decay_at_layer_centre=structure_decay_at_layer_centre,
                structure_decay_at_layer_bottom=structure_decay_at_layer_bottom,
                pore_size_index=pore_size_index_cell,
                inverse_lambda=inverse_lambda_cell,
                retention_saturation=retention_saturation_cell,
                base_perched_fraction=base_perched_fraction,
                drain_spacing_m=drain_spacing_m[i],
                structural_vertical_conductivity_m_per_s=structural_vertical_conductivity_cell_m_per_s,
                structure_reaches_regolith=structure_reaches_regolith[i],
            )
            top_soil_percolation_to_layer_2_m[i] += top_soil_percolation_ross
            top_soil_rise_from_layer_2_m[i] += top_soil_rise_ross
            groundwater_recharge_m[i] += percolation_to_groundwater_ross
            capillar_rise_m[i] += capillary_rise_ross
            remaining_capillary_rise_m = max(
                np.float32(0.0), remaining_capillary_rise_m - capillary_rise_ross
            )
            interflow_m[i, hour] = total_lateral_outflow_ross
            groundwater_recharge_enthalpy_loss_J_per_m2[i] += (
                percolation_to_groundwater_enthalpy_loss_ross
            )
            interflow_enthalpy_loss_J_per_m2[i] += interflow_enthalpy_loss_ross

            # In-place copy into the pre-allocated buffer (avoids a heap allocation
            # per hourly substep that .copy() would trigger).
            water_content_before_transpiration_m[:] = water_content_row_m
            topwater_before_transpiration_m: np.float32 = topwater_m_cell

            transpiration_m_cell_hour, topwater_m_cell = calculate_transpiration(
                soil_is_frozen=soil_is_frozen,
                wwp_m=wilting_point_m,
                wfc_m=field_capacity_m,
                wres_m=wres,
                soil_layer_height_m=soil_layer_height_cell,
                land_use_type=land_use_type[i],
                root_depth_m=root_depth_m[i],
                crop_group_number=crop_group_number[i],
                potential_transpiration_m=potential_transpiration_m_cell_hour,
                daily_reference_evapotranspiration_grass_m=daily_reference_evapotranspiration_grass_m[
                    i
                ],
                w_m=water_content_row_m,
                topwater_m=topwater_m_cell,
                minimum_effective_root_depth_m=minimum_effective_root_depth_m,
            )

            top_soil_transpiration_m[i] += max(
                np.float32(0.0),
                water_content_before_transpiration_m[0] - water_content_row_m[0],
            )
            transpiration_enthalpy_loss_J_per_m2[i] += remove_transpiration_heat(
                soil_enthalpy_J_per_m2=soil_enthalpy_row_J_per_m2,
                solid_heat_capacity_J_per_m2_K=solid_heat_capacity,
                water_content_before_m=water_content_before_transpiration_m,
                water_content_m=water_content_row_m,
                topwater_before_m=topwater_before_transpiration_m,
                topwater_m=topwater_m_cell,
            )

            potential_transpiration_m[i] += potential_transpiration_m_cell_hour
            transpiration_m[i] += transpiration_m_cell_hour

            # soil moisture is updated in place
            bare_soil_evaporation_m_cell_hour = calculate_bare_soil_evaporation(
                soil_is_frozen=soil_is_frozen,
                land_use_type=land_use_type[i],
                potential_direct_evaporation_m=potential_direct_evaporation_m,
                energy_limited_soil_evaporation_m=energy_limited_soil_evaporation_m,
                open_water_evaporation_m=open_water_evaporation_m_cell_hour,
                w_m=water_content_row_m,
                wres_m=wres,
                wfc_m=field_capacity_m,
                wwp_m=wilting_point_m,
                soil_layer_height_m=soil_layer_height_cell,
                ws_top_m=saturated_water_content_m[0],
                bubbling_pressure_top_m_positive=bubbling_pressure_cell[0],
                lambda_top=lambda_pore_size_cell[0],
                wind_10m_m_per_s=wind_10m_m_per_s,
                tas_K=tas_2m_K_this_hour,
                leaf_area_index=leaf_area_index[i],
            )
            bare_soil_evaporation[i] += bare_soil_evaporation_m_cell_hour
            soil_surface_evaporation_previous_hour_m = (
                bare_soil_evaporation_m_cell_hour + open_water_evaporation_m_cell_hour
            )

            actual_evapotranspiration_m_cell_hour: np.float32 = (
                interception_evaporation_m_cell_hour
                + open_water_evaporation_m_cell_hour
                + bare_soil_evaporation_m_cell_hour
                + transpiration_m_cell_hour
            )
            evapotranspiration_m[i, hour] = actual_evapotranspiration_m_cell_hour

            _, frozen_fraction_top_layer = (
                get_temperature_and_frozen_fraction_from_enthalpy_scalar(
                    enthalpy_J_per_m2=soil_enthalpy_row_J_per_m2[0],
                    solid_heat_capacity_J_per_m2_K=solid_heat_capacity[0],
                    water_content_m=water_content_row_m[0],
                    topwater_m=topwater_m_cell,
                )
            )

            evaporative_cooling_J_per_m2: np.float32 = get_evaporative_cooling_J_per_m2(
                evaporation_m=bare_soil_evaporation_m_cell_hour
                + open_water_evaporation_m_cell_hour,
                frozen_fraction_top_layer=frozen_fraction_top_layer,
            )
            soil_enthalpy_row_J_per_m2[0] -= evaporative_cooling_J_per_m2
            evaporative_cooling_enthalpy_loss_J_per_m2[i] += (
                evaporative_cooling_J_per_m2
            )

        for layer in range(N_SOIL_LAYERS):
            water_content_m[i, layer] = water_content_row_m[layer]
            soil_enthalpy_J_per_m2[i, layer] = soil_enthalpy_row_J_per_m2[layer]
        topwater_m[i] = topwater_m_cell
        interception_storage_m[i] = interception_storage_m_cell

        snow_water_equivalent_m[i, 0] = snow_water_equivalent_top_m_cell
        snow_water_equivalent_m[i, 1] = snow_water_equivalent_bottom_m_cell
        liquid_water_in_snow_m[i, 0] = liquid_water_top_m_cell
        liquid_water_in_snow_m[i, 1] = liquid_water_bottom_m_cell
        snow_enthalpy_J_per_m2[i, 0] = snow_enthalpy_top_J_per_m2_cell
        snow_enthalpy_J_per_m2[i, 1] = snow_enthalpy_bottom_J_per_m2_cell
        snow_density_kg_per_m3[i, 0] = snow_density_top_kg_per_m3_cell
        snow_density_kg_per_m3[i, 1] = snow_density_bottom_kg_per_m3_cell

    return (
        rain_m,
        snow_m,
        topwater_m,
        reference_evapotranspiration_grass_m,
        potential_open_water_evaporation_m,
        snow_water_equivalent_m,
        liquid_water_in_snow_m,
        sublimation_m,
        snow_enthalpy_J_per_m2,
        snow_density_kg_per_m3,
        interception_storage_m,
        interception_evaporation_m,
        open_water_evaporation_m,
        runoff_m,
        groundwater_recharge_m,
        capillar_rise_m,
        interflow_m,
        bare_soil_evaporation,
        transpiration_m,
        potential_transpiration_m,
        potential_evapotranspiration_m,
        soil_boundary_enthalpy_flux_J_per_m2,
        rain_advection_enthalpy_flux_J_per_m2,
        evaporative_cooling_enthalpy_loss_J_per_m2,
        interflow_enthalpy_loss_J_per_m2,
        groundwater_recharge_enthalpy_loss_J_per_m2,
        transpiration_enthalpy_loss_J_per_m2,
        top_soil_infiltration_m,
        top_soil_rise_from_layer_2_m,
        top_soil_percolation_to_layer_2_m,
        top_soil_transpiration_m,
        evapotranspiration_m,
        dew_m,
    )


class LandSurfaceOutputs(NamedTuple):
    """The outputs of `land_surface_model`, by name, in the order it returns them."""

    rain_m: np.ndarray
    snow_m: np.ndarray
    topwater_m: np.ndarray
    reference_evapotranspiration_grass_m: np.ndarray
    potential_open_water_evaporation_m: np.ndarray
    snow_water_equivalent_m: np.ndarray
    liquid_water_in_snow_m: np.ndarray
    sublimation_m: np.ndarray
    snow_enthalpy_J_per_m2: np.ndarray
    snow_density_kg_per_m3: np.ndarray
    interception_storage_m: np.ndarray
    interception_evaporation_m: np.ndarray
    open_water_evaporation_m: np.ndarray
    runoff_m: np.ndarray
    groundwater_recharge_m: np.ndarray
    capillar_rise_m: np.ndarray
    interflow_m: np.ndarray
    bare_soil_evaporation: np.ndarray
    transpiration_m: np.ndarray
    potential_transpiration_m: np.ndarray
    potential_evapotranspiration_m: np.ndarray
    soil_boundary_enthalpy_flux_J_per_m2: np.ndarray
    rain_advection_enthalpy_flux_J_per_m2: np.ndarray
    evaporative_cooling_enthalpy_loss_J_per_m2: np.ndarray
    interflow_enthalpy_loss_J_per_m2: np.ndarray
    groundwater_recharge_enthalpy_loss_J_per_m2: np.ndarray
    transpiration_enthalpy_loss_J_per_m2: np.ndarray
    top_soil_infiltration_m: np.ndarray
    top_soil_rise_from_layer_2_m: np.ndarray
    top_soil_percolation_to_layer_2_m: np.ndarray
    top_soil_transpiration_m: np.ndarray
    evapotranspiration_m: np.ndarray
    dew_m: np.ndarray


class LandSurfaceInputs(NamedTuple):
    """Container for `land_surface_model` inputs.

    This keeps the model call and debug dumps in sync by using the same
    ordered, named fields for both pathways.
    """

    unix_time_seconds: np.int64
    land_use_type: ArrayInt32
    slope_m_per_m: ArrayFloat32
    hillslope_length_m: ArrayFloat32
    water_content_m: TwoDArrayFloat32
    packed_soil_properties: ThreeDArrayFloat32
    soil_enthalpy_J_per_m2: TwoDArrayFloat32
    root_depth_m: ArrayFloat32
    topwater_m: ArrayFloat32
    variable_runoff_shape_beta: ArrayFloat32
    snow_water_equivalent_m: TwoDArrayFloat64
    liquid_water_in_snow_m: TwoDArrayFloat64
    snow_enthalpy_J_per_m2: TwoDArrayFloat32
    snow_density_kg_per_m3: TwoDArrayFloat32
    snow_albedo: ArrayFloat32
    interception_storage_m: ArrayFloat32
    interception_capacity_m: ArrayFloat32
    pr_kg_per_m2_per_s: TwoDArrayFloat32
    tas_2m_K: TwoDArrayFloat32
    dewpoint_tas_2m_K: TwoDArrayFloat32
    ps_pascal: TwoDArrayFloat32
    rlds_W_per_m2: TwoDArrayFloat32
    rsds_W_per_m2: TwoDArrayFloat32
    wind_u10m_m_per_s: TwoDArrayFloat32
    wind_v10m_m_per_s: TwoDArrayFloat32
    CO2_ppm: np.float32
    crop_factor: ArrayFloat32
    basal_crop_factor: ArrayFloat32
    maximum_crop_factor: ArrayFloat32
    actual_irrigation_consumption_m: ArrayFloat32
    groundwater_depth_previous_day_m: ArrayFloat32
    groundwater_depth_m: ArrayFloat32
    rock_intake_conductivity_m_per_s: ArrayFloat32
    wetting_front_depth_m: ArrayFloat32
    wetting_front_suction_head_m: ArrayFloat32
    wetting_front_moisture_deficit: ArrayFloat32
    crust_rain_m: ArrayFloat32
    macropore_contact_time_s: ArrayFloat32
    macropore_storage_m: ArrayFloat32
    macropore_capacity_m: ArrayFloat32
    green_ampt_active_layer_idx: ArrayInt32
    crop_group_number: ArrayFloat32
    minimum_effective_root_depth_m: np.float32
    interflow_structural_conductivity_m_per_s: ArrayFloat32
    interflow_structural_depth_m: np.float32
    macropore_infiltration_capacity_m_per_s: ArrayFloat32
    karst_bypass_fraction: ArrayFloat32
    structure_reaches_regolith: ArrayBool
    drain_spacing_m: ArrayFloat32
    bare_soil_crust_factor: np.float32
    crust_formation_rain_m: np.float32
    deep_soil_temperature_C: ArrayFloat32
    leaf_area_index: ArrayFloat32
    rainfall_lookup_table: TwoDArrayFloat32
    daily_reference_evapotranspiration_grass_m: ArrayFloat32
    max_capillary_rise_m: ArrayFloat32
    HRU_to_grid: ArrayInt32
    run_on_m: TwoDArrayFloat32
    active_hru_indices: ArrayInt64


class LandSurfaceVariables(Bucket):
    """Land surface variables for GEB."""

    topwater: ArrayFloat32
    clay_percentage: TwoDArrayFloat32
    sand_percentage: TwoDArrayFloat32
    silt_percentage: TwoDArrayFloat32
    bulk_density_kg_per_dm3: TwoDArrayFloat32
    soil_layer_height: TwoDArrayFloat32
    snow_water_equivalent_m: TwoDArrayFloat64
    liquid_water_in_snow_m: TwoDArrayFloat64
    snow_enthalpy_J_per_m2: TwoDArrayFloat32
    snow_density_kg_per_m3: TwoDArrayFloat32
    snow_albedo: ArrayFloat32
    interception_storage_m: ArrayFloat32
    variable_runoff_shape_beta: TwoDArrayFloat32
    crop_map: ArrayInt32
    minimum_effective_root_depth_m: np.float32
    green_ampt_active_layer_idx: ArrayInt32
    deep_soil_temperature_C: ArrayFloat32
    thermal_conductivity_saturated_unfrozen_W_per_m_K: TwoDArrayFloat32
    thermal_conductivity_saturated_frozen_W_per_m_K: TwoDArrayFloat32
    thermal_conductivity_dry_soil_W_per_m_K: TwoDArrayFloat32


class LandSurface(LandSurfaceSoilProperties, LandSurfaceBalanceChecks, Module):
    """Land surface module for GEB."""

    var: LandSurfaceVariables
    _crop_stage_lengths: np.ndarray
    _crop_sub_stage_lengths: np.ndarray
    _crop_factor_per_crop_stage: np.ndarray
    _crop_root_depths: np.ndarray
    _crop_base_temperature_C: ArrayFloat32
    _dekad_per_day_of_year: ArrayInt32
    _air_temperature_dekadal_mean_C: TwoDArrayFloat32
    _air_temperature_dekadal_standard_deviation_C: TwoDArrayFloat32

    def __init__(self, model: GEBModel, hydrology: Hydrology) -> None:
        """Initialize the potential evaporation module.

        Args:
            model: The GEB model instance.
            hydrology: The hydrology module.
        """
        super().__init__(model)
        self.hydrology = hydrology

        self.HRU = hydrology.HRU
        self.grid = hydrology.grid

        if self.model.in_spinup:
            self.spinup()

    @property
    def name(self) -> str:
        """Name of the module."""
        return "hydrology.landsurface"

    def _build_land_surface_inputs(
        self,
        *,
        unix_time_seconds: np.int64,
        root_depth_m: ArrayFloat32,
        interception_capacity_m: ArrayFloat32,
        pr_kg_per_m2_per_s: TwoDArrayFloat32,
        tas_2m_K: TwoDArrayFloat32,
        crop_factor: ArrayFloat32,
        basal_crop_factor: ArrayFloat32,
        maximum_crop_factor: ArrayFloat32,
        actual_irrigation_consumption_m: ArrayFloat32,
        groundwater_depth_previous_day_m: ArrayFloat32,
        groundwater_depth_m: ArrayFloat32,
        deep_soil_temperature_C: ArrayFloat32,
        leaf_area_index: ArrayFloat32,
        max_capillary_rise_m: ArrayFloat32,
        HRU_to_grid: ArrayInt32,
    ) -> LandSurfaceInputs:
        """Build the input bundle for `land_surface_model`.

        Args:
            unix_time_seconds: Current model time in unix seconds.
            root_depth_m: Root depth for each HRU (m).
            interception_capacity_m: Interception capacity per HRU (m).
            pr_kg_per_m2_per_s: Precipitation rate per hour (kg/m2/s).
            tas_2m_K: 2m air temperature per hour (K).
            crop_factor: Crop factor per HRU (-).
            basal_crop_factor: Basal crop factor (transpiration) per HRU (-).
            maximum_crop_factor: Upper limit of the crop factor of a wet surface
                (FAO-56 Kc_max) per HRU (-).
            actual_irrigation_consumption_m: Actual irrigation consumption (m).
            groundwater_depth_previous_day_m: Depth of the groundwater table below the surface
                of each HRU at the start of the previous day (m).
            groundwater_depth_m: Depth of the groundwater table below the surface of each HRU
                at the start of the day (m).
            deep_soil_temperature_C: Sub-surface boundary temperature (C).
            leaf_area_index: Leaf area index per HRU (-).
            max_capillary_rise_m: Maximum available groundwater storage for capillary rise per HRU (meters).
            HRU_to_grid: Mapping from HRU cell index to compressed grid index (-).

        Returns:
            Bundle of inputs for `land_surface_model`.
        """
        CO2_ppm: np.float32 = np.float32(self.model.forcing.load("CO2_ppm"))
        macropore_infiltration_capacity_m_per_s: ArrayFloat32 = (
            self.get_macropore_infiltration_capacity_m_per_s()
        )
        crop_group_number: ArrayFloat32 = resolve_crop_group_number(
            crop_map=self.HRU.var.crop_map,
            land_use_type=self.HRU.var.land_use_type,
            crop_group_number_forest=self.HRU.var.crop_group_number_forest,
            crop_group_number_grassland_like=self.HRU.var.crop_group_number_grassland_like,
            crop_group_number_per_group=self.model.agents.crop_farmers.var.crop_data[
                "crop_group_number"
            ].values.astype(np.float32),
            forest_land_use=FOREST,
            grassland_like_land_use=GRASSLAND_LIKE,
        )

        return LandSurfaceInputs(
            unix_time_seconds=unix_time_seconds,
            land_use_type=self.HRU.var.land_use_type,
            slope_m_per_m=self.HRU.var.slope_m_per_m,
            hillslope_length_m=self.HRU.var.hillslope_length_m,
            water_content_m=self.HRU.var.water_content_m,
            packed_soil_properties=self.HRU.var.packed_soil_properties,
            soil_enthalpy_J_per_m2=self.HRU.var.soil_enthalpy_J_per_m2,
            root_depth_m=root_depth_m,
            topwater_m=self.HRU.var.topwater_m,
            variable_runoff_shape_beta=self.HRU.var.variable_runoff_shape_beta,
            snow_water_equivalent_m=self.HRU.var.snow_water_equivalent_m,
            liquid_water_in_snow_m=self.HRU.var.liquid_water_in_snow_m,
            snow_enthalpy_J_per_m2=self.HRU.var.snow_enthalpy_J_per_m2,
            snow_density_kg_per_m3=self.HRU.var.snow_density_kg_per_m3,
            snow_albedo=self.HRU.var.snow_albedo,
            interception_storage_m=self.HRU.var.interception_storage_m,
            interception_capacity_m=interception_capacity_m,
            pr_kg_per_m2_per_s=pr_kg_per_m2_per_s,
            tas_2m_K=tas_2m_K,
            dewpoint_tas_2m_K=self.grid.dewpoint_tas_2m_K,
            ps_pascal=self.grid.ps_pascal,
            rlds_W_per_m2=self.grid.rlds_W_per_m2,
            rsds_W_per_m2=self.grid.rsds_W_per_m2,
            wind_u10m_m_per_s=self.grid.wind_u10m_m_per_s,
            wind_v10m_m_per_s=self.grid.wind_v10m_m_per_s,
            CO2_ppm=CO2_ppm,
            crop_factor=crop_factor,
            basal_crop_factor=basal_crop_factor,
            maximum_crop_factor=maximum_crop_factor,
            actual_irrigation_consumption_m=actual_irrigation_consumption_m,
            groundwater_depth_previous_day_m=groundwater_depth_previous_day_m,
            groundwater_depth_m=groundwater_depth_m,
            rock_intake_conductivity_m_per_s=self.rock_intake_conductivity_m_per_s,
            wetting_front_depth_m=self.HRU.var.wetting_front_depth_m,
            wetting_front_suction_head_m=self.HRU.var.wetting_front_suction_head_m,
            wetting_front_moisture_deficit=self.HRU.var.wetting_front_moisture_deficit,
            crust_rain_m=self.HRU.var.crust_rain_m,
            macropore_contact_time_s=self.HRU.var.macropore_contact_time_s,
            macropore_storage_m=self.HRU.var.macropore_storage_m,
            macropore_capacity_m=self.get_macropore_capacity_m(
                macropore_infiltration_capacity_m_per_s
            ),
            green_ampt_active_layer_idx=self.HRU.var.green_ampt_active_layer_idx,
            crop_group_number=crop_group_number,
            # a Python float when loaded from the saved spinup
            minimum_effective_root_depth_m=np.float32(
                self.var.minimum_effective_root_depth_m
            ),
            interflow_structural_conductivity_m_per_s=self.get_interflow_structural_conductivity_m_per_s(),
            interflow_structural_depth_m=np.float32(
                self.model.config["hydrology"]["landsurface"][
                    "interflow_structural_depth_m"
                ]
            ),
            macropore_infiltration_capacity_m_per_s=macropore_infiltration_capacity_m_per_s,
            karst_bypass_fraction=self.karst_bypass_fraction,
            structure_reaches_regolith=self.structure_reaches_regolith,
            drain_spacing_m=self.get_drain_spacing_m(),
            bare_soil_crust_factor=np.float32(
                self.model.config["hydrology"]["landsurface"]["bare_soil_crust_factor"]
            ),
            crust_formation_rain_m=np.float32(
                self.model.config["hydrology"]["landsurface"]["crust_formation_rain_mm"]
                / 1000.0
            ),
            deep_soil_temperature_C=deep_soil_temperature_C,
            leaf_area_index=leaf_area_index,
            rainfall_lookup_table=self.rainfall_lookup_table,
            daily_reference_evapotranspiration_grass_m=self.HRU.var.daily_reference_evapotranspiration_grass_m,
            max_capillary_rise_m=max_capillary_rise_m,
            HRU_to_grid=HRU_to_grid,
            # filled per hillslope zone by run_land_surface_with_run_on
            run_on_m=np.zeros((HRU_to_grid.size, 24), dtype=np.float32),
            active_hru_indices=np.arange(HRU_to_grid.size, dtype=np.int64),
        )

    def spinup(self) -> None:
        """Spinup function for the land surface module."""
        self.HRU.var.topwater_m = self.HRU.full_compressed(0.0, dtype=np.float32)
        self.HRU.var.daily_reference_evapotranspiration_grass_m = (
            self.HRU.full_compressed(0.003, dtype=np.float32)
        )

        n_cells: int = self.HRU.var.topwater_m.shape[0]
        self.HRU.var.snow_water_equivalent_m = np.zeros(
            (n_cells, N_SNOW_LAYERS), dtype=np.float64
        )
        self.HRU.var.liquid_water_in_snow_m = np.zeros(
            (n_cells, N_SNOW_LAYERS), dtype=np.float64
        )
        self.HRU.var.snow_enthalpy_J_per_m2 = np.zeros(
            (n_cells, N_SNOW_LAYERS), dtype=np.float32
        )
        # Initialise both layers with fresh-snow density; they compact over time.
        self.HRU.var.snow_density_kg_per_m3 = np.full(
            (n_cells, N_SNOW_LAYERS), FRESH_SNOW_DENSITY_KG_PER_M3, dtype=np.float32
        )
        self.HRU.var.snow_albedo = np.full(n_cells, SNOW_ALBEDO_FRESH, dtype=np.float32)
        self.HRU.var.interception_storage_m = self.HRU.full_compressed(
            0.0, dtype=np.float32
        )

        self.HRU.var.variable_runoff_shape_beta = self.HRU.full_compressed(
            np.nan,
            dtype=np.float32,
        )

        hillslope_length_m: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["drainage/hillslope_length_m"]
        )

        self.HRU.var.hillslope_length_m = self.hydrology.to_HRU(data=hillslope_length_m)

        leaf_area_index_forest = self.hydrology.grid.load3d(
            self.model.files["other"]["vegetation/leaf_area_index_forest"]
        )
        forest_evergreen_fraction: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["vegetation/forest_evergreen_fraction"]
        )
        leaf_area_index_forest = get_forest_leaf_area_index_with_evergreen(
            leaf_area_index_forest, forest_evergreen_fraction
        )
        self.HRU.var.leaf_area_index_forest = self.hydrology.to_HRU(
            data=leaf_area_index_forest
        )

        leaf_area_index_grassland_like = self.hydrology.grid.load3d(
            self.model.files["other"]["vegetation/leaf_area_index_grassland_like"],
        )
        self.HRU.var.leaf_area_index_grassland_like = self.hydrology.to_HRU(
            data=leaf_area_index_grassland_like
        )

        # Default follows AQUACROP recommendation, see reference manual for AquaCrop v7.1 – Chapter 3
        self.var.minimum_effective_root_depth_m = np.float32(0.25)

        self.setup_soil_properties()

    def _get_hourly_work_arrays(self, n_HRU: int) -> dict[str, TwoDArrayFloat32]:
        """The (HRU, 24) arrays of run_land_surface_with_run_on, kept between days.

        New arrays of this size (2 GB for 3 million land units) cost more in a day
        than the run-on itself, as the system hands out fresh memory page by page.
        They are made on the first day, and again if the number of land units changes.

        Args:
            n_HRU: Number of land units.

        Returns:
            Uninitialised float32 arrays of shape (n_HRU, 24), by name: the hourly
            fluxes (HOURLY_LAND_SURFACE_FLUXES) and the run-on arrays
            (RUN_ON_WORK_ARRAYS).
        """
        work_arrays: dict[str, TwoDArrayFloat32] | None = getattr(
            self, "_hourly_work_arrays", None
        )
        if work_arrays is None or work_arrays["run_on_m"].shape[0] != n_HRU:
            work_arrays = {
                name: np.empty((n_HRU, 24), dtype=np.float32)
                for name in HOURLY_LAND_SURFACE_FLUXES + RUN_ON_WORK_ARRAYS
            }
            self._hourly_work_arrays: dict[str, TwoDArrayFloat32] = work_arrays
        return work_arrays

    def run_land_surface_with_run_on(
        self, land_surface_inputs: LandSurfaceInputs
    ) -> LandSurfaceOutputs:
        """Run the land surface from the top of the hillslope down, with run-on between zones.

        Each hour, the surface runoff of a zone runs on to the next lower zone of the
        cell, shared over its land units by area; part infiltrates there
        (pass_run_on_to_lower_zone) and the rest leaves that zone as runoff in the same
        hour. Only the runoff of the lowest zone leaves the hillslope. The three zone
        calls share the daily flux arrays, each writing only its own land units.

        Sets ``run_on_total_m`` (all run-on per land unit and hour) and
        ``runoff_to_lower_zone_m`` (runoff that went to a lower zone), shape (HRU, 24).

        These two and the hourly fluxes in the outputs (HOURLY_LAND_SURFACE_FLUXES)
        are work arrays that the next call overwrites (_get_hourly_work_arrays): copy
        what must be kept beyond the day.

        Args:
            land_surface_inputs: Inputs for land_surface_model (run_on_m and
                active_hru_indices are filled here).

        Returns:
            The outputs of land_surface_model for all land units, with the runoff of
            every land unit, including what went to a lower zone (see
            runoff_to_lower_zone_m).

        Raises:
            ValueError: If a land unit has an elevation zone other than 0, 1 or 2, or
                no positive area.
            TypeError: If a scalar input is a Python float or np.float64.
        """
        # Checked here, not in the kernel: numba compiles the kernel for the types it
        # is given, and one float64 scalar makes all that follows from it float64
        # (slower, and other results than with float32).
        for name, value in land_surface_inputs._asdict().items():
            if isinstance(value, float):
                raise TypeError(
                    f"Land surface input {name} must be np.float32, "
                    f"got {type(value).__name__}"
                )
        zone: ArrayInt32 = self.HRU.var.elevation_zone
        HRU_to_grid: ArrayInt32 = self.HRU.var.HRU_to_grid
        area_m2: ArrayFloat32 = self.HRU.var.cell_area
        n_HRU: int = zone.size
        if zone.min() < 0 or zone.max() > 2:
            raise ValueError("Elevation zones must be 0, 1 or 2")
        # the run-on is shared over the receiving land units by area
        if not (area_m2 > 0).all():
            raise ValueError("Every land unit must have a positive area")
        n_grid: int = int(HRU_to_grid.max()) + 1
        cell_offsets: ArrayInt64 = get_cell_land_unit_offsets(HRU_to_grid, n_grid)

        work_arrays: dict[str, TwoDArrayFloat32] = self._get_hourly_work_arrays(n_HRU)
        # every land unit and hour of the hourly fluxes is written by the zone calls
        fluxes: LandSurfaceFluxes = allocate_land_surface_fluxes(n_HRU, work_arrays)
        run_on_m: TwoDArrayFloat32 = work_arrays["run_on_m"]
        run_on_passing_through_m: TwoDArrayFloat32 = work_arrays[
            "run_on_passing_through_m"
        ]
        runoff_to_lower_zone_m: TwoDArrayFloat32 = work_arrays["runoff_to_lower_zone_m"]
        for name in RUN_ON_WORK_ARRAYS:
            work_arrays[name].fill(np.float32(0.0))
        hillslope_length_m = np.zeros(n_grid, dtype=np.float64)
        hillslope_length_m[HRU_to_grid] = self.HRU.var.hillslope_length_m
        # the most the land can take up in an hour where the flow paths wet it
        infiltration_capacity_m_per_hour: ArrayFloat32 = (
            (
                self.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s[:, 0]
                + land_surface_inputs.macropore_infiltration_capacity_m_per_s
            )
            * np.float32(3600.0)
        ).astype(np.float32)

        outputs: LandSurfaceOutputs | None = None
        for current_zone in (2, 1, 0):
            # the zones partition the land units, so every flux is written once
            land_units_in_zone: ArrayInt64 = np.flatnonzero(zone == current_zone)
            if land_units_in_zone.size == 0:
                continue
            # the zone calls share the flux arrays and the state arrays, so the
            # outputs of the last call hold those of all land units
            with numba.parallel_chunksize(LAND_SURFACE_PARALLEL_CHUNK_SIZE):
                outputs = LandSurfaceOutputs(
                    *land_surface_model(
                        **land_surface_inputs._replace(
                            run_on_m=run_on_m, active_hru_indices=land_units_in_zone
                        )._asdict(),
                        fluxes=fluxes,
                    )
                )
            # run-on that passed through this zone leaves it as runoff; this zone's
            # runoff runs on to the next lower zone of each cell
            pass_run_on_to_lower_zone(
                current_zone,
                fluxes.runoff_m,
                zone,
                cell_offsets,
                area_m2,
                hillslope_length_m,
                infiltration_capacity_m_per_hour,
                run_on_m,
                run_on_passing_through_m,
                runoff_to_lower_zone_m,
            )

        # all run-on, whether it reached the soil or passed through (summed in place:
        # the run-on to the soil alone is not needed after the last zone)
        np.add(run_on_m, run_on_passing_through_m, out=run_on_m)
        self.run_on_total_m: TwoDArrayFloat32 = run_on_m
        self.runoff_to_lower_zone_m: TwoDArrayFloat32 = runoff_to_lower_zone_m
        assert outputs is not None
        return outputs

    def step(
        self,
    ) -> tuple[
        TwoDArrayFloat32,
        TwoDArrayFloat32,
        TwoDArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
        float,
        ArrayFloat32,
        ArrayFloat32,
        np.float64,
    ]:
        """Step function for the land surface module.

        Executes the daily time step for the land surface, coordinating
        vegetation state, water demand, and the land surface model.

        Returns:
            A tuple containing:
            - potential_open_water_evaporation_m: Reference evapotranspiration for
                water per hour (m).
            - interflow_m: Lateral subsurface flow per hour (m/hour).
            - runoff_m: Surface runoff per hour (m/hour).
            - groundwater_recharge_m: Groundwater recharge per day (m).
            - capillar_rise_m: Capillary rise from groundwater per day (m).
            - groundwater_abstraction_m3: Groundwater abstraction for irrigation per day (m3).
            - channel_abstraction_m3: Surface water abstraction for irrigation per day (m3).
            - return_flow_m: Return flow to surface water per day (m).
            - total_water_demand_loss_m3: Total water demand loss per day (m3).
            - actual_evapotranspiration_m: Actual evapotranspiration per day (m).
            - sublimation_or_deposition_m: Sublimation or deposition per day (m).
            - pr_total_m3: Total precipitation volume per day (m3).

        Raises:
            AssertionError: If any of the balance checks fail.
        """
        if self.model.current_timestep == 0:
            # depends on the groundwater model, so set at every model start (spinup,
            # run, and a run continued from a checkpoint)
            self.set_regolith_vertical_conductivity()
            # Evergreen part of the forest leaf area per grid cell, for the seasonal
            # activity of evergreen trees. Derived from the input data at every model
            # start, so it is not part of the saved state.
            self._leaf_area_index_forest_evergreen: ArrayFloat32 = (
                get_evergreen_leaf_area_index(
                    self.hydrology.grid.load3d(
                        self.model.files["other"]["vegetation/leaf_area_index_forest"]
                    ),
                    self.hydrology.grid.load2d(
                        self.model.files["grid"]["vegetation/forest_evergreen_fraction"]
                    ),
                )
            )
            self._leaf_area_index_forest_woody: ArrayFloat32 = (
                get_forest_woody_area_index(
                    self.hydrology.grid.load3d(
                        self.model.files["other"]["vegetation/leaf_area_index_forest"]
                    ),
                    self.hydrology.grid.load2d(
                        self.model.files["grid"]["vegetation/forest_evergreen_fraction"]
                    ),
                )
            )
            self._snow_holding_capacity_m: ArrayFloat32 = get_snow_holding_capacity_m(
                self.HRU.var.slope_m_per_m,
                self.model.config["hydrology"]["landsurface"][
                    "max_snow_holding_capacity_m"
                ],
            )
            routing = self.hydrology.routing
            sequence: ArrayInt32 = routing._compressed_routing_seq
            self._snow_upstream_to_downstream: ArrayInt32 = np.ascontiguousarray(
                sequence[sequence >= 0][::-1]
            ).astype(np.int32)
            self._snow_downstream_cell: ArrayInt32 = np.ascontiguousarray(
                routing._compressed_ds
            ).astype(np.int32)
            sigma: float = FORCING_SOURCE_SIGMA_DEFAULTS[
                self.model.forcing.forcing_loaders["pr_kg_per_m2_per_s"].source
            ]
            self.rainfall_lookup_table: TwoDArrayFloat32 = (
                generate_rainfall_lookup_table(sigma)
            )
            # Scale topographic shape parameter beta with the user-defined calibration scale factor
            variable_runoff_shape_beta_scale: np.float32 = np.float32(
                self.model.config["hydrology"]["landsurface"][
                    "variable_runoff_shape_beta_multiplier"
                ]
            )
            surface_area_ratio = self.grid.load2d(
                self.model.files["grid"]["landsurface/surface_area_ratio"]
            )
            surface_area_ratio_hru: ArrayFloat32 = self.hydrology.to_HRU(
                surface_area_ratio
            )
            beta = (
                (surface_area_ratio_hru - np.float32(1.0)) + np.float32(0.2)
            ) * np.float32(5.0)
            self.HRU.var.variable_runoff_shape_beta[:] = (
                beta * variable_runoff_shape_beta_scale
            )
            assert not np.isnan(self.HRU.var.variable_runoff_shape_beta).any()
            assert (self.HRU.var.variable_runoff_shape_beta >= 0).all()

        # Snow above the holding capacity of a slope moves downslope along the
        # drainage direction (avalanches, glacier flow) before the land surface step.
        redistribute_snow_along_drainage_direction(
            snow_water_equivalent_m=self.HRU.var.snow_water_equivalent_m,
            snow_enthalpy_J_per_m2=self.HRU.var.snow_enthalpy_J_per_m2,
            snow_holding_capacity_m=self._snow_holding_capacity_m,
            hru_area_m2=self.HRU.var.cell_area,
            grid_to_HRU=self.HRU.var.grid_to_HRU,
            upstream_to_downstream=self._snow_upstream_to_downstream,
            downstream_cell=self._snow_downstream_cell,
        )

        timer = TimingModule("Land surface model")
        if __debug__:
            snow_water_equivalent_prev: TwoDArrayFloat64 = (
                self.HRU.var.snow_water_equivalent_m.copy()
            )
            liquid_water_in_snow_prev: TwoDArrayFloat64 = (
                self.HRU.var.liquid_water_in_snow_m.copy()
            )
            interception_storage_prev: ArrayFloat32 = (
                self.HRU.var.interception_storage_m.copy()
            )
            topwater_m_prev: ArrayFloat32 = self.HRU.var.topwater_m.copy()
            macropore_storage_prev: ArrayFloat32 = (
                self.HRU.var.macropore_storage_m.copy()
            )
            macropore_contact_time_prev: ArrayFloat32 = (
                self.HRU.var.macropore_contact_time_s.copy()
            )
            snow_enthalpy_J_per_m2_prev: TwoDArrayFloat32 = (
                self.HRU.var.snow_enthalpy_J_per_m2.copy()
            )
            snow_density_kg_per_m3_prev: TwoDArrayFloat32 = (
                self.HRU.var.snow_density_kg_per_m3.copy()
            )
            soil_enthalpy_J_per_m2_prev: TwoDArrayFloat32 = (
                self.HRU.var.soil_enthalpy_J_per_m2.copy()
            )
            deep_soil_temperature_C_prev: ArrayFloat32 = (
                self.HRU.var.deep_soil_temperature_C.copy()
            )
            wetting_front_depth_prev: ArrayFloat32 = (
                self.HRU.var.wetting_front_depth_m.copy()
            )
            wetting_front_suction_head_prev: ArrayFloat32 = (
                self.HRU.var.wetting_front_suction_head_m.copy()
            )
            wetting_front_moisture_deficit_prev: ArrayFloat32 = (
                self.HRU.var.wetting_front_moisture_deficit.copy()
            )
            green_ampt_active_layer_idx_prev: ArrayInt32 = (
                self.HRU.var.green_ampt_active_layer_idx.copy()
            )
            water_content_m_prev: TwoDArrayFloat32 = self.HRU.var.water_content_m.copy()

        timer.finish_split("Preprocessing")

        if self.model.current_timestep == 0:
            # crop tables and the temperature climatology do not change during a run
            self._crop_stage_lengths = np.column_stack(
                [
                    self.model.agents.crop_farmers.var.crop_data["l_ini"],
                    self.model.agents.crop_farmers.var.crop_data["l_dev"],
                    self.model.agents.crop_farmers.var.crop_data["l_mid"],
                    self.model.agents.crop_farmers.var.crop_data["l_late"],
                ]
            )
            get_crop_sub_stage = (
                self.model.agents.crop_farmers.var.crop_data_type == "GAEZ"
            )
            if get_crop_sub_stage:
                self._crop_sub_stage_lengths = np.column_stack(
                    [
                        self.model.agents.crop_farmers.var.crop_data["d1"],
                        self.model.agents.crop_farmers.var.crop_data["d2a"],
                        self.model.agents.crop_farmers.var.crop_data["d2b"],
                        self.model.agents.crop_farmers.var.crop_data["d3a"],
                        self.model.agents.crop_farmers.var.crop_data["d3b"],
                        self.model.agents.crop_farmers.var.crop_data["d4"],
                    ]
                ).astype(np.int32)
            else:
                self._crop_sub_stage_lengths = np.full(
                    (self.model.agents.crop_farmers.var.crop_data.shape[0], 6),
                    -1,
                    dtype=np.int32,
                )

            self._crop_factor_per_crop_stage = np.column_stack(
                [
                    self.model.agents.crop_farmers.var.crop_data["kc_initial"],
                    self.model.agents.crop_farmers.var.crop_data["kc_mid"],
                    self.model.agents.crop_farmers.var.crop_data["kc_end"],
                ]
            )

            self._crop_root_depths = np.column_stack(
                [
                    self.model.agents.crop_farmers.var.crop_data["rd_rain"],
                    self.model.agents.crop_farmers.var.crop_data["rd_irr"],
                ]
            )
            self._crop_base_temperature_C = (
                self.model.agents.crop_farmers.var.crop_data[
                    "base_temperature_C"
                ].to_numpy(dtype=np.float32)
            )
            # Temperature climatology for the heat units crops expect in their season
            (
                self._air_temperature_dekadal_mean_C,
                self._air_temperature_dekadal_standard_deviation_C,
            ) = self.model.forcing["tas_2m_K"].get_dekadal_climatology_of_daily_mean_C()
            # dekad of each day of a leap year
            self._dekad_per_day_of_year = np.array(
                [
                    map_date_to_dekad(datetime(2000, 1, 1) + timedelta(days=day))
                    for day in range(366)
                ],
                dtype=np.int32,
            )

        crop_stage_lengths: np.ndarray = self._crop_stage_lengths
        crop_sub_stage_lengths: np.ndarray = self._crop_sub_stage_lengths
        crop_factor_per_crop_stage: np.ndarray = self._crop_factor_per_crop_stage
        crop_root_depths: np.ndarray = self._crop_root_depths
        get_crop_sub_stage: bool = (
            self.model.agents.crop_farmers.var.crop_data_type == "GAEZ"
        )

        dekad: int = map_date_to_dekad(self.model.current_time)
        mean_daily_air_temperature_C: ArrayFloat32 = (
            self.grid.tas_2m_K.mean(axis=1) - np.float32(273.15)
        ).astype(np.float32)[self.HRU.var.HRU_to_grid]
        evergreen_activity: ArrayFloat32 = update_canopy_temperature_acclimation(
            self.grid.var.minimum_temperature_index_record,
            (self.grid.tas_2m_K.min(axis=1) - np.float32(273.15)).astype(np.float32),
        )

        wind_2m_m_per_s, minimum_relative_humidity_percent = (
            get_daily_wind_and_minimum_relative_humidity(
                self.grid.tas_2m_K,
                self.grid.dewpoint_tas_2m_K,
                self.grid.wind_u10m_m_per_s,
                self.grid.wind_v10m_m_per_s,
            )
        )

        crop_progress: ArrayFloat32 = update_crop_heat_units(
            crop_map=self.HRU.var.crop_map,
            crop_age_days_map=self.HRU.var.crop_age_days_map,
            crop_harvest_age_days=self.HRU.var.crop_harvest_age_days,
            crop_heat_units_C_day=self.HRU.var.crop_heat_units_C_day,
            crop_heat_units_at_harvest_C_day=self.HRU.var.crop_heat_units_at_harvest_C_day,
            crop_base_temperature_C=self._crop_base_temperature_C,
            mean_daily_air_temperature_C=mean_daily_air_temperature_C,
            HRU_to_grid=self.HRU.var.HRU_to_grid,
            air_temperature_dekadal_mean_C=self._air_temperature_dekadal_mean_C,
            air_temperature_dekadal_standard_deviation_C=self._air_temperature_dekadal_standard_deviation_C,
            dekad_per_day_of_year=self._dekad_per_day_of_year,
            day_of_year=self.model.current_time.timetuple().tm_yday - 1,
        )

        (
            crop_factor,
            basal_crop_factor,
            maximum_crop_factor,
            root_depth_m,
            crop_sub_stage,
            leaf_area_index,
            interception_capacity_m,
        ) = get_crop_factors_and_root_depths_and_lai(
            land_use_map=self.HRU.var.land_use_type,
            leaf_area_index_forest=self.HRU.var.leaf_area_index_forest[dekad],
            leaf_area_index_grassland_like=self.HRU.var.leaf_area_index_grassland_like[
                dekad
            ],
            leaf_area_index_forest_evergreen=self._leaf_area_index_forest_evergreen[
                self.HRU.var.HRU_to_grid
            ],
            leaf_area_index_forest_woody=self._leaf_area_index_forest_woody[
                self.HRU.var.HRU_to_grid
            ],
            evergreen_activity=evergreen_activity[self.HRU.var.HRU_to_grid],
            wind_2m_m_per_s=wind_2m_m_per_s[self.HRU.var.HRU_to_grid],
            minimum_relative_humidity_percent=minimum_relative_humidity_percent[
                self.HRU.var.HRU_to_grid
            ],
            crop_map=self.HRU.var.crop_map,
            crop_progress=crop_progress,
            land_owners=self.HRU.var.land_owners,
            crop_stage_lengths=crop_stage_lengths,
            crop_sub_stage_lengths=crop_sub_stage_lengths,
            crop_factor_per_crop_stage=crop_factor_per_crop_stage,
            crop_root_depths=crop_root_depths,
            get_crop_sub_stage=get_crop_sub_stage,
            grassland_root_depth_m=np.float32(
                self.model.config["hydrology"]["landsurface"]["grassland_root_depth_m"]
            ),
        )

        # 1.0 is the physically based value; other values only for calibration in
        # case studies, not for development runs
        crop_factor_multiplier: float = self.model.config["hydrology"]["landsurface"][
            "crop_factor_multiplier"
        ]
        crop_factor *= crop_factor_multiplier
        basal_crop_factor *= crop_factor_multiplier
        maximum_crop_factor *= crop_factor_multiplier

        timer.finish_split("Input preparation")

        (
            groundwater_abstraction_m3,
            channel_abstraction_m3,
            return_flow_m,  # from all sources
            irrigation_loss_to_evaporation_m,
            total_water_demand_loss_m3,
            actual_irrigation_consumption_m,
        ) = self.hydrology.water_demand.step(root_depth_m)

        timer.finish_split("Water demand")

        # Depth of the water table below each HRU (m): the groundwater of a cell is
        # connected, the land of each elevation zone lies at its own height above it
        groundwater_depth_m: ArrayFloat32 = (
            self.hydrology.groundwater.get_groundwater_depth_per_zone(
                self.HRU.var.HRU_to_grid, self.HRU.var.elevation_zone
            )
        )
        # The soil follows the water table one day behind (see land_surface_model); on
        # the first day of the spinup there is no previous day yet.
        is_first_day: ArrayBool = np.isnan(
            self.HRU.var.groundwater_depth_previous_day_m
        )
        self.HRU.var.groundwater_depth_previous_day_m[is_first_day] = (
            groundwater_depth_m[is_first_day]
        )

        # Available groundwater remaining after human abstractions (m3)
        remaining_available_groundwater_m3: ArrayFloat64 = np.maximum(
            0.0,
            self.hydrology.groundwater.available_groundwater_m3
            - groundwater_abstraction_m3,
        )
        max_capillary_rise_m: ArrayFloat32 = (
            remaining_available_groundwater_m3 / self.grid.var.cell_area
        ).astype(np.float32)

        # Load temperature at 2m from grid; deep soil temperature boundary condition is
        # updated directly inside the land_surface_model physics kernel using an EMA.
        tas_2m_K: TwoDArrayFloat32 = self.grid.tas_2m_K

        pr_kg_per_m2_per_s: TwoDArrayFloat32 = self.grid.pr_kg_per_m2_per_s
        HRU_to_grid: ArrayInt32 = self.HRU.var.HRU_to_grid

        land_surface_inputs: LandSurfaceInputs = self._build_land_surface_inputs(
            unix_time_seconds=np.int64(self.model.current_time.timestamp()),
            root_depth_m=root_depth_m,
            interception_capacity_m=interception_capacity_m,
            pr_kg_per_m2_per_s=pr_kg_per_m2_per_s,
            tas_2m_K=tas_2m_K,
            crop_factor=crop_factor,
            basal_crop_factor=basal_crop_factor,
            maximum_crop_factor=maximum_crop_factor,
            actual_irrigation_consumption_m=actual_irrigation_consumption_m,
            groundwater_depth_previous_day_m=self.HRU.var.groundwater_depth_previous_day_m,
            groundwater_depth_m=groundwater_depth_m,
            deep_soil_temperature_C=self.HRU.var.deep_soil_temperature_C,
            leaf_area_index=leaf_area_index,
            max_capillary_rise_m=max_capillary_rise_m,
            HRU_to_grid=HRU_to_grid,
        )

        timer.finish_split("Prepare inputs for land surface model")

        (
            rain_m,
            snow_m,
            topwater_m,
            reference_evapotranspiration_grass_m,
            potential_open_water_evaporation_m,
            snow_water_equivalent_m,
            liquid_water_in_snow_m,
            sublimation_or_deposition_m,
            snow_enthalpy_J_per_m2,
            snow_density_kg_per_m3,
            interception_storage_m,
            interception_evaporation_m,
            open_water_evaporation_m,
            runoff_m,
            groundwater_recharge_m,
            capillar_rise_m,
            interflow_m,
            bare_soil_evaporation_m,
            transpiration_m,
            potential_transpiration_m,
            potential_evapotranspiration_m,
            soil_boundary_enthalpy_flux_J_per_m2,
            rain_advection_enthalpy_flux_J_per_m2,
            evaporative_cooling_enthalpy_loss_J_per_m2,
            interflow_enthalpy_loss_J_per_m2,
            groundwater_recharge_enthalpy_loss_J_per_m2,
            transpiration_enthalpy_loss_J_per_m2,
            top_soil_infiltration_m,
            top_soil_rise_from_layer_2_m,
            top_soil_percolation_to_layer_2_m,
            top_soil_transpiration_m,
            evapotranspiration_m,
            dew_m,
        ) = self.run_land_surface_with_run_on(land_surface_inputs)
        self.HRU.var.groundwater_depth_previous_day_m = groundwater_depth_m.copy()

        self.HRU.var.topwater_m = topwater_m
        self.HRU.var.snow_water_equivalent_m = snow_water_equivalent_m
        self.HRU.var.liquid_water_in_snow_m = liquid_water_in_snow_m
        self.HRU.var.snow_enthalpy_J_per_m2 = snow_enthalpy_J_per_m2
        self.HRU.var.snow_density_kg_per_m3 = snow_density_kg_per_m3
        self.HRU.var.interception_storage_m = interception_storage_m
        self.HRU.var.daily_reference_evapotranspiration_grass_m = (
            reference_evapotranspiration_grass_m
        )
        local_variables_to_report: list[str] = self.local_variables_to_report
        if "evapotranspiration_m" in local_variables_to_report:
            evapotranspiration_m = (
                evapotranspiration_m
                + (irrigation_loss_to_evaporation_m / np.float32(24.0))[:, np.newaxis]
            ).transpose()

        timer.finish_split("Land surface model")

        if __debug__:
            self._check_land_surface_water(
                land_surface_inputs=land_surface_inputs,
                water_content_m_prev=water_content_m_prev,
                topwater_m_prev=topwater_m_prev,
                macropore_storage_prev=macropore_storage_prev,
                macropore_contact_time_prev=macropore_contact_time_prev,
                snow_water_equivalent_prev=snow_water_equivalent_prev,
                liquid_water_in_snow_prev=liquid_water_in_snow_prev,
                snow_enthalpy_J_per_m2_prev=snow_enthalpy_J_per_m2_prev,
                snow_density_kg_per_m3_prev=snow_density_kg_per_m3_prev,
                interception_storage_prev=interception_storage_prev,
                soil_enthalpy_J_per_m2_prev=soil_enthalpy_J_per_m2_prev,
                deep_soil_temperature_C_prev=deep_soil_temperature_C_prev,
                wetting_front_depth_prev=wetting_front_depth_prev,
                wetting_front_suction_head_prev=wetting_front_suction_head_prev,
                wetting_front_moisture_deficit_prev=wetting_front_moisture_deficit_prev,
                green_ampt_active_layer_idx_prev=green_ampt_active_layer_idx_prev,
                pr_kg_per_m2_per_s=pr_kg_per_m2_per_s,
                # run-on is an extra surface water input of the receiving land units,
                # entering the check like irrigation (per land unit, m per day)
                actual_irrigation_consumption_m=actual_irrigation_consumption_m
                + self.run_on_total_m.sum(axis=1),
                capillar_rise_m=capillar_rise_m,
                sublimation_or_deposition_m=sublimation_or_deposition_m,
                interception_evaporation_m=interception_evaporation_m,
                dew_m=dew_m,
                open_water_evaporation_m=open_water_evaporation_m,
                runoff_m=runoff_m,
                interflow_m=interflow_m,
                groundwater_recharge_m=groundwater_recharge_m,
                bare_soil_evaporation_m=bare_soil_evaporation_m,
                transpiration_m=transpiration_m,
            )

            enthalpy_balance_result = self._check_soil_enthalpy_balance(
                soil_enthalpy_J_per_m2_prev=soil_enthalpy_J_per_m2_prev,
                soil_boundary_enthalpy_flux_J_per_m2=soil_boundary_enthalpy_flux_J_per_m2,
                rain_advection_enthalpy_flux_J_per_m2=rain_advection_enthalpy_flux_J_per_m2,
                evaporative_cooling_enthalpy_loss_J_per_m2=evaporative_cooling_enthalpy_loss_J_per_m2,
                interflow_enthalpy_loss_J_per_m2=interflow_enthalpy_loss_J_per_m2,
                groundwater_recharge_enthalpy_loss_J_per_m2=groundwater_recharge_enthalpy_loss_J_per_m2,
                transpiration_enthalpy_loss_J_per_m2=transpiration_enthalpy_loss_J_per_m2,
            )

            is_enthalpy_balanced, enthalpy_imbalance_index = enthalpy_balance_result

            if not is_enthalpy_balanced and enthalpy_imbalance_index is not None:
                error_inputs = self._snapshot_land_surface_inputs_for_error(
                    land_surface_inputs=land_surface_inputs,
                    water_content_m_prev=water_content_m_prev,
                    topwater_m_prev=topwater_m_prev,
                    macropore_storage_prev=macropore_storage_prev,
                    macropore_contact_time_prev=macropore_contact_time_prev,
                    snow_water_equivalent_prev=snow_water_equivalent_prev,
                    liquid_water_in_snow_prev=liquid_water_in_snow_prev,
                    snow_enthalpy_J_per_m2_prev=snow_enthalpy_J_per_m2_prev,
                    snow_density_kg_per_m3_prev=snow_density_kg_per_m3_prev,
                    interception_storage_prev=interception_storage_prev,
                    soil_enthalpy_J_per_m2_prev=soil_enthalpy_J_per_m2_prev,
                    deep_soil_temperature_C_prev=deep_soil_temperature_C_prev,
                    wetting_front_depth_prev=wetting_front_depth_prev,
                    wetting_front_suction_head_prev=wetting_front_suction_head_prev,
                    wetting_front_moisture_deficit_prev=wetting_front_moisture_deficit_prev,
                    green_ampt_active_layer_idx_prev=green_ampt_active_layer_idx_prev,
                    index=enthalpy_imbalance_index,
                )
                diag_path = (
                    self.model.diagnostics_folder
                    / f"diagnostic_enthalpy_error_cell_{enthalpy_imbalance_index}.npz"
                )
                np.savez(
                    diag_path,
                    **error_inputs._asdict(),
                )
                self.model.logger.error(
                    f"Enthalpy imbalance detected at index {enthalpy_imbalance_index}. Diagnostic data exported to {diag_path}"
                )
                raise AssertionError(
                    f"Land surface enthalpy balance check failed at HRU index {enthalpy_imbalance_index}. Land use type: {self.HRU.var.land_use_type[enthalpy_imbalance_index]}"
                )

        timer.finish_split("Water and enthalpy balance checks")

        # Transpiration from groundwater: where the water table is within reach of
        # the roots (valley floors, drained lowland), plants take the transpiration
        # demand that the soil did not meet from groundwater. Not under snow or on
        # frozen soil, as for transpiration from the soil.
        # Uptake declines linearly from full with the water table at the surface to
        # zero at the extinction depth (rooting depth plus the capillary reach), as
        # in the MODFLOW evapotranspiration package.
        groundwater_reach_fraction: ArrayFloat32 = np.clip(
            1.0 - groundwater_depth_m / (root_depth_m + CAPILLARY_REACH_M), 0.0, 1.0
        ).astype(np.float32)
        plants_are_active = (
            self.HRU.var.snow_water_equivalent_m.sum(axis=1) <= 0.001
        ) & (
            get_frozen_fraction_from_enthalpy(
                enthalpy_J_per_m2=self.HRU.var.soil_enthalpy_J_per_m2[:, 0],
                solid_heat_capacity_J_per_m2_K=self.HRU.var.solid_heat_capacity_J_per_m2_K[
                    :, 0
                ],
                water_content_m=self.HRU.var.water_content_m[:, 0],
                topwater_m=self.HRU.var.topwater_m,
            )
            <= 0.0
        )
        groundwater_transpiration_m: ArrayFloat32 = np.where(
            plants_are_active,
            np.minimum(
                groundwater_reach_fraction
                * np.maximum(potential_transpiration_m - transpiration_m, 0.0),
                # groundwater left in the cell after wells and capillary rise
                np.maximum(max_capillary_rise_m[HRU_to_grid] - capillar_rise_m, 0.0),
            ),
            0.0,
        ).astype(np.float32)
        transpiration_m = transpiration_m + groundwater_transpiration_m
        # taken from groundwater with the capillary rise
        capillar_rise_m = capillar_rise_m + groundwater_transpiration_m

        # Transpiration from the epikarst: roots in the rock fissures below the soil
        # take up the water held there. Plants whose roots reach
        # below the soil take the demand that soil and groundwater did not meet, up to
        # the epikarst store of the karst part of the cell.
        karst = self.hydrology.karst
        roots_reach_rock = root_depth_m >= self.HRU.var.soil_layer_height_m[
            :, :REGOLITH_LAYER_INDEX
        ].sum(axis=1)
        epikarst_demand_m: ArrayFloat32 = np.where(
            plants_are_active & roots_reach_rock,
            np.maximum(potential_transpiration_m - transpiration_m, 0.0)
            * get_karst_presence(
                self.hydrology.to_HRU(data=karst.karst_fraction),
                self.HRU.var.land_use_type,
            ),
            0.0,
        ).astype(np.float32)
        n_grid_cells: int = self.grid.var.cell_area.size
        epikarst_demand_m3: ArrayFloat64 = np.bincount(
            self.HRU.var.HRU_to_grid,
            weights=epikarst_demand_m.astype(np.float64) * self.HRU.var.cell_area,
            minlength=n_grid_cells,
        )
        epikarst_available_m3: ArrayFloat64 = (
            karst.epikarst_storage_m * self.grid.var.cell_area
        )
        epikarst_supplied_share: ArrayFloat64 = np.divide(
            np.minimum(epikarst_available_m3, epikarst_demand_m3),
            epikarst_demand_m3,
            out=np.zeros(n_grid_cells, dtype=np.float64),
            where=epikarst_demand_m3 > 0.0,
        )
        epikarst_transpiration_m: ArrayFloat32 = (
            epikarst_demand_m * epikarst_supplied_share[self.HRU.var.HRU_to_grid]
        ).astype(np.float32)
        epikarst_storage_m: ArrayFloat64 = karst.epikarst_storage_m  # updated in place
        epikarst_storage_m -= (
            np.bincount(
                self.HRU.var.HRU_to_grid,
                weights=epikarst_transpiration_m.astype(np.float64)
                * self.HRU.var.cell_area,
                minlength=n_grid_cells,
            )
            / self.grid.var.cell_area
        )
        # the uptake is at most the store; this only removes rounding below zero
        np.maximum(epikarst_storage_m, 0.0, out=epikarst_storage_m)
        transpiration_m = transpiration_m + epikarst_transpiration_m

        # evaporated irrigation losses (e.g. sprinkler drift) never reach the crop,
        # so they do not count towards the crop evapotranspiration used for yield
        actual_evapotranspiration_land_m: ArrayFloat32 = (
            interception_evaporation_m
            + open_water_evaporation_m
            + transpiration_m
            + bare_soil_evaporation_m
        )
        actual_evapotranspiration_m: ArrayFloat32 = (
            actual_evapotranspiration_land_m + irrigation_loss_to_evaporation_m
        )

        accumulate_crop_evapotranspiration(
            crop_map=self.HRU.var.crop_map,
            crop_sub_stage=crop_sub_stage,
            actual_evapotranspiration_m=actual_evapotranspiration_land_m,
            potential_evapotranspiration_m=potential_evapotranspiration_m,
            actual_evapotranspiration_crop_life=self.HRU.var.actual_evapotranspiration_crop_life,
            potential_evapotranspiration_crop_life=self.HRU.var.potential_evapotranspiration_crop_life,
            actual_evapotranspiration_crop_life_per_crop_stage=self.HRU.var.actual_evapotranspiration_crop_life_per_crop_stage,
            potential_evapotranspiration_crop_life_per_crop_stage=self.HRU.var.potential_evapotranspiration_crop_life_per_crop_stage,
        )

        potential_open_water_evaporation_m = self.hydrology.to_grid(
            HRU_data=potential_open_water_evaporation_m,
        )
        if __debug__:
            assert (potential_open_water_evaporation_m >= 0).all()

        self.model.agents.crop_farmers.save_pr_and_water_deficit(
            reference_evapotranspiration_grass_m, pr_kg_per_m2_per_s
        )

        timer.finish_split("Finalization")

        if "top_soil_frozen_fraction" in local_variables_to_report:
            top_soil_frozen_fraction: ArrayFloat32 = get_frozen_fraction_from_enthalpy(
                enthalpy_J_per_m2=self.HRU.var.soil_enthalpy_J_per_m2[:, 0],
                solid_heat_capacity_J_per_m2_K=self.HRU.var.solid_heat_capacity_J_per_m2_K[
                    :, 0
                ],
                water_content_m=self.HRU.var.water_content_m[:, 0],
                topwater_m=self.HRU.var.topwater_m,
            )

        if "top_soil_evaporation_m" in local_variables_to_report:
            top_soil_evaporation_m: ArrayFloat32 = (
                bare_soil_evaporation_m + open_water_evaporation_m
            )
        # the surface runoff that ran on to lower land units does not leave the hillslope
        runoff_m = runoff_m - self.runoff_to_lower_zone_m

        if "runoff_m_daily" in local_variables_to_report:
            runoff_m_daily: ArrayFloat32 = runoff_m.sum(axis=1)
        # Diagnostic output only: daily runoff, interflow and groundwater recharge of one
        # land use or elevation zone, zero for the other HRUs (e.g. runoff_sealed_m).
        land_use_diagnostics: dict[str, ArrayFloat32] = {}
        requested_diagnostics: list[tuple[str, str]] = [
            (flux_name, area_name)
            for flux_name in ("runoff", "interflow", "groundwater_recharge")
            for area_name in (
                "forest",
                "grassland",
                "farmland",
                "sealed",
                "open_water",
                "bottom_zone",
                "upper_zones",
            )
            if f"{flux_name}_{area_name}_m" in local_variables_to_report
        ]
        if requested_diagnostics:
            is_soil_land: ArrayBool = self.HRU.var.land_use_type < SEALED
            area_masks: dict[str, ArrayBool] = {
                "forest": self.HRU.var.land_use_type == FOREST,
                "grassland": (self.HRU.var.land_use_type == GRASSLAND_LIKE)
                & (self.HRU.var.land_owners == -1),
                "farmland": self.HRU.var.land_owners != -1,
                "sealed": self.HRU.var.land_use_type == SEALED,
                "open_water": self.HRU.var.land_use_type == OPEN_WATER,
                # soil-covered land in the lowest elevation zone and above it
                "bottom_zone": is_soil_land & (self.HRU.var.elevation_zone == 0),
                "upper_zones": is_soil_land & (self.HRU.var.elevation_zone > 0),
            }
            daily_fluxes_m: dict[str, ArrayFloat32] = {
                "runoff": runoff_m.sum(axis=1),
                "interflow": interflow_m.sum(axis=1),
                "groundwater_recharge": groundwater_recharge_m,
            }
            for flux_name, area_name in requested_diagnostics:
                land_use_diagnostics[f"{flux_name}_{area_name}_m"] = np.where(
                    area_masks[area_name], daily_fluxes_m[flux_name], np.float32(0.0)
                ).astype(np.float32)
        if "soil_temperature_C" in local_variables_to_report:
            # Temperature as a diagnostic output only; the kernel is enthalpy-only.
            soil_temperature_C: TwoDArrayFloat32 = np.full_like(
                self.HRU.var.soil_enthalpy_J_per_m2,
                np.float32(np.nan),
                dtype=np.float32,
            )
            soil_temperature_C[:, 0] = get_temperature_from_enthalpy(
                enthalpy_J_per_m2=self.HRU.var.soil_enthalpy_J_per_m2[:, 0],
                solid_heat_capacity_J_per_m2_K=self.HRU.var.solid_heat_capacity_J_per_m2_K[
                    :, 0
                ],
                water_content_m=self.HRU.var.water_content_m[:, 0],
                topwater_m=self.HRU.var.topwater_m,
            )
            soil_temperature_C[:, 1:] = get_temperature_from_enthalpy(
                enthalpy_J_per_m2=self.HRU.var.soil_enthalpy_J_per_m2[:, 1:],
                solid_heat_capacity_J_per_m2_K=self.HRU.var.solid_heat_capacity_J_per_m2_K[
                    :, 1:
                ],
                water_content_m=self.HRU.var.water_content_m[:, 1:],
            )

        runoff_m = runoff_m.transpose()
        interflow_m = interflow_m.transpose()

        self.report({**locals(), **land_use_diagnostics})

        timer.finish_split("Reporting")

        if self.model.timing:
            self.model.logger.debug(timer)

        if __debug__:
            pr_total_m3: np.float64 = (
                (
                    pr_kg_per_m2_per_s.astype(np.float64).mean(axis=1)
                    * self.grid.var.cell_area
                ).sum()  # kg/s
                * 0.001  # to m3/s
                * (24 * 3600.0)  # to m3/day
            )

        else:
            pr_total_m3 = np.float64(np.nan)

        return (
            potential_open_water_evaporation_m,
            interflow_m,
            runoff_m,
            groundwater_recharge_m,
            capillar_rise_m,
            groundwater_abstraction_m3,
            channel_abstraction_m3,
            return_flow_m,
            total_water_demand_loss_m3,
            actual_evapotranspiration_m,
            sublimation_or_deposition_m,
            pr_total_m3,
        )
