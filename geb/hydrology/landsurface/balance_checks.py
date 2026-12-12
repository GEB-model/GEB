"""Water and energy balance checks of the land surface model.

Parallel kernels check states and fluxes for NaN and negative values and the closure
of the daily water and soil enthalpy balances per HRU, without allocating temporary
arrays. LandSurfaceBalanceChecks (part of LandSurface) runs them and reports the
first failing HRU, with a diagnostic snapshot to reproduce it.
"""

from pathlib import Path
from typing import TYPE_CHECKING, Literal

import numpy as np
from numba import njit, prange

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt8,
    ArrayInt32,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
)
from geb.numba_config import NUMBA_CACHE

from .constants import N_SOIL_LAYERS

if TYPE_CHECKING:
    from geb.hydrology.HRUs import Grid, HRUs
    from geb.model import GEBModel, Hydrology

    from .landsurface_model import LandSurfaceInputs

# Error status codes for fast parallel water balance and state validation checks:
ERR_NONE: int = 0
ERR_NAN_TOPWATER: int = 1
ERR_NEG_TOPWATER: int = 2
ERR_NAN_RUNOFF: int = 3
ERR_NEG_RUNOFF: int = 4
ERR_NAN_WATER_CONTENT: int = 5
ERR_NEG_WATER_CONTENT: int = 6
ERR_NAN_INTERCEPTION: int = 7
ERR_NEG_INTERCEPTION: int = 8
ERR_NAN_SWE: int = 9
ERR_NEG_SWE: int = 10
ERR_NAN_LIQUID_SNOW: int = 11
ERR_NEG_LIQUID_SNOW: int = 12
ERR_NAN_INTERFLOW: int = 13
ERR_NEG_INTERFLOW: int = 14
ERR_NAN_GW_RECHARGE: int = 15
ERR_NEG_GW_RECHARGE: int = 16
ERR_NAN_EVAP_TRANS: int = 17
ERR_NEG_BARE_SOIL: int = 18
ERR_NEG_TRANSPIRATION: int = 19
ERR_NEG_INTERCEPTION_EVAP: int = 20
ERR_NEG_OPEN_WATER_EVAP: int = 21
ERR_WATER_IMBALANCE: int = 22


@njit(cache=NUMBA_CACHE)
def validate_and_check_water_balance_kernel(
    topwater_m: ArrayFloat32,
    runoff_m: TwoDArrayFloat32,
    water_content_m: TwoDArrayFloat32,
    interception_storage_m: ArrayFloat32,
    snow_water_equivalent_m: TwoDArrayFloat64,
    liquid_water_in_snow_m: TwoDArrayFloat64,
    interflow_m: TwoDArrayFloat32,
    groundwater_recharge_m: ArrayFloat32,
    bare_soil_evaporation_m: ArrayFloat32,
    transpiration_m: ArrayFloat32,
    interception_evaporation_m: ArrayFloat32,
    dew_m: ArrayFloat32,
    open_water_evaporation_m: ArrayFloat32,
    pr_kg_per_m2_per_s: TwoDArrayFloat32,
    actual_irrigation_consumption_m: ArrayFloat32,
    capillar_rise_m: ArrayFloat32,
    sublimation_or_deposition_m: ArrayFloat32,
    snow_water_equivalent_prev: TwoDArrayFloat64,
    liquid_water_in_snow_prev: TwoDArrayFloat64,
    interception_storage_prev: ArrayFloat32,
    topwater_m_prev: ArrayFloat32,
    water_content_m_prev: TwoDArrayFloat32,
    macropore_storage_m: ArrayFloat32,
    macropore_storage_prev: ArrayFloat32,
    err_flags: ArrayInt8,
    HRU_to_grid: ArrayInt32,
    tolerance: float = 1e-5,
) -> None:
    """Validate land surface water state/flux variables and cellwise water balance closure.

    Notes:
        Performs non-negativity and finite (non-NaN) checks across all hydrological state and flux
        variables and accumulates hourly and multi-layer water balances on-the-fly in registers.
        Avoids allocating intermediate boolean arrays and multi-megabyte reduction buffers in DRAM.

    Args:
        topwater_m: Surface ponding storage per HRU (m).
        runoff_m: Hourly surface runoff flux per HRU (m/hour).
        water_content_m: Updated soil layer water content (m).
        interception_storage_m: Canopy interception storage (m).
        snow_water_equivalent_m: Snowpack SWE per layer (m).
        liquid_water_in_snow_m: Liquid water in snowpack per layer (m).
        interflow_m: Hourly lateral interflow flux per HRU (m/hour).
        groundwater_recharge_m: Daily vertical groundwater recharge flux (m).
        bare_soil_evaporation_m: Daily bare soil evaporation flux (m).
        transpiration_m: Daily transpiration flux (m).
        interception_evaporation_m: Daily canopy interception evaporation flux, net of
            dew (m).
        dew_m: Daily dew (m).
        open_water_evaporation_m: Daily open water evaporation flux (m).
        pr_kg_per_m2_per_s: Hourly precipitation rate (kg/m2/s).
        actual_irrigation_consumption_m: Daily actual irrigation consumption (m).
        capillar_rise_m: Daily capillary rise from groundwater (m).
        sublimation_or_deposition_m: Daily net sublimation or deposition flux (m).
        snow_water_equivalent_prev: Pre-step snowpack SWE per layer (m).
        liquid_water_in_snow_prev: Pre-step liquid water in snow per layer (m).
        interception_storage_prev: Pre-step canopy interception storage (m).
        topwater_m_prev: Pre-step surface ponding storage (m).
        macropore_storage_m: Water held in the macropores per HRU (m).
        macropore_storage_prev: Pre-step water held in the macropores (m).
        water_content_m_prev: Pre-step soil layer water content (m).
        err_flags: Output 1D int8 array of error status codes per HRU. Modified in place.
        HRU_to_grid: Mapping from HRU cell index to compressed grid index (-).
        tolerance: Absolute closure tolerance for water budget (meters).
    """
    num_cells: int = topwater_m.size

    for i in range(num_cells):
        error_code: int = ERR_NONE

        # 1. Topwater
        topwater_cell_m: np.float32 = topwater_m[i]
        if np.isnan(topwater_cell_m):
            error_code = ERR_NAN_TOPWATER
        elif topwater_cell_m < np.float32(0.0):
            error_code = ERR_NEG_TOPWATER

        # 2. Runoff
        runoff_sum_m: np.float64 = np.float64(0.0)
        min_runoff_m: np.float32 = np.float32(0.0)
        for hour in range(24):
            runoff_hour_m: np.float32 = runoff_m[i, hour]
            if np.isnan(runoff_hour_m) and error_code == ERR_NONE:
                error_code = ERR_NAN_RUNOFF
            elif runoff_hour_m < min_runoff_m:
                min_runoff_m = runoff_hour_m
            runoff_sum_m += np.float64(runoff_hour_m)
        if min_runoff_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_RUNOFF

        # 3. Water content
        water_content_post_sum_m: np.float64 = np.float64(0.0)
        water_content_pre_sum_m: np.float64 = np.float64(0.0)
        min_water_content_m: np.float32 = np.float32(0.0)
        for layer in range(N_SOIL_LAYERS):
            water_content_post_m: np.float32 = water_content_m[i, layer]
            water_content_pre_m: np.float32 = water_content_m_prev[i, layer]
            if np.isnan(water_content_post_m) and error_code == ERR_NONE:
                error_code = ERR_NAN_WATER_CONTENT
            elif water_content_post_m < min_water_content_m:
                min_water_content_m = water_content_post_m
            water_content_post_sum_m += np.float64(water_content_post_m)
            water_content_pre_sum_m += np.float64(water_content_pre_m)
        if min_water_content_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_WATER_CONTENT

        # 4. Interception storage
        interception_storage_cell_m: np.float32 = interception_storage_m[i]
        if np.isnan(interception_storage_cell_m) and error_code == ERR_NONE:
            error_code = ERR_NAN_INTERCEPTION
        elif interception_storage_cell_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_INTERCEPTION

        # 5. Snow water equivalent and liquid water in snow
        snow_post_top_m: np.float64 = snow_water_equivalent_m[i, 0]
        snow_post_bottom_m: np.float64 = snow_water_equivalent_m[i, 1]
        if (
            np.isnan(snow_post_top_m) or np.isnan(snow_post_bottom_m)
        ) and error_code == ERR_NONE:
            error_code = ERR_NAN_SWE
        elif (
            snow_post_top_m < 0.0 or snow_post_bottom_m < 0.0
        ) and error_code == ERR_NONE:
            error_code = ERR_NEG_SWE

        liquid_snow_post_top_m: np.float64 = liquid_water_in_snow_m[i, 0]
        liquid_snow_post_bottom_m: np.float64 = liquid_water_in_snow_m[i, 1]
        if (
            np.isnan(liquid_snow_post_top_m) or np.isnan(liquid_snow_post_bottom_m)
        ) and error_code == ERR_NONE:
            error_code = ERR_NAN_LIQUID_SNOW
        elif (
            liquid_snow_post_top_m < 0.0 or liquid_snow_post_bottom_m < 0.0
        ) and error_code == ERR_NONE:
            error_code = ERR_NEG_LIQUID_SNOW

        # 6. Interflow and groundwater recharge
        interflow_sum_m: np.float64 = np.float64(0.0)
        min_interflow_m: np.float32 = np.float32(0.0)
        for hour in range(24):
            interflow_hour_m: np.float32 = interflow_m[i, hour]
            if np.isnan(interflow_hour_m) and error_code == ERR_NONE:
                error_code = ERR_NAN_INTERFLOW
            elif interflow_hour_m < min_interflow_m:
                min_interflow_m = interflow_hour_m
            interflow_sum_m += np.float64(interflow_hour_m)
        if min_interflow_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_INTERFLOW

        groundwater_recharge_cell_m: np.float32 = groundwater_recharge_m[i]
        if np.isnan(groundwater_recharge_cell_m) and error_code == ERR_NONE:
            error_code = ERR_NAN_GW_RECHARGE
        elif groundwater_recharge_cell_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_GW_RECHARGE

        # 7. Evaporation and transpiration
        bare_soil_evaporation_cell_m: np.float32 = bare_soil_evaporation_m[i]
        transpiration_cell_m: np.float32 = transpiration_m[i]
        interception_evaporation_cell_m: np.float32 = interception_evaporation_m[i]
        open_water_evaporation_cell_m: np.float32 = open_water_evaporation_m[i]
        if (
            np.isnan(bare_soil_evaporation_cell_m)
            or np.isnan(transpiration_cell_m)
            or np.isnan(interception_evaporation_cell_m)
            or np.isnan(open_water_evaporation_cell_m)
        ) and error_code == ERR_NONE:
            error_code = ERR_NAN_EVAP_TRANS
        elif bare_soil_evaporation_cell_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_BARE_SOIL
        elif transpiration_cell_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_TRANSPIRATION
        elif (
            interception_evaporation_cell_m < -dew_m[i] - np.float32(1e-7)
            and error_code == ERR_NONE
        ):
            # net of dew, interception evaporation can be negative, but never below -dew
            error_code = ERR_NEG_INTERCEPTION_EVAP
        elif open_water_evaporation_cell_m < np.float32(0.0) and error_code == ERR_NONE:
            error_code = ERR_NEG_OPEN_WATER_EVAP

        # 8. Water balance closure
        precipitation_sum_kg_per_m2_per_s: np.float64 = np.float64(0.0)
        grid_i: int = HRU_to_grid[i]
        for hour in range(24):
            precipitation_sum_kg_per_m2_per_s += np.float64(
                pr_kg_per_m2_per_s[grid_i, hour]
            )
        precipitation_m: np.float64 = precipitation_sum_kg_per_m2_per_s * 3.6

        influx_m: np.float64 = (
            precipitation_m
            + np.float64(actual_irrigation_consumption_m[i])
            + np.float64(capillar_rise_m[i])
        )
        outflux_m: np.float64 = (
            np.float64(-sublimation_or_deposition_m[i])
            + np.float64(interception_evaporation_cell_m)
            + np.float64(open_water_evaporation_cell_m)
            + runoff_sum_m
            + interflow_sum_m
            + np.float64(groundwater_recharge_cell_m)
            + np.float64(bare_soil_evaporation_cell_m)
            + np.float64(transpiration_cell_m)
        )
        snow_pre_m: np.float64 = np.float64(
            snow_water_equivalent_prev[i, 0]
        ) + np.float64(snow_water_equivalent_prev[i, 1])
        liquid_snow_pre_m: np.float64 = np.float64(
            liquid_water_in_snow_prev[i, 0]
        ) + np.float64(liquid_water_in_snow_prev[i, 1])
        snow_post_m: np.float64 = snow_post_top_m + snow_post_bottom_m
        liquid_snow_post_m: np.float64 = (
            liquid_snow_post_top_m + liquid_snow_post_bottom_m
        )

        prestorage_m: np.float64 = (
            snow_pre_m
            + liquid_snow_pre_m
            + np.float64(interception_storage_prev[i])
            + np.float64(topwater_m_prev[i])
            + np.float64(macropore_storage_prev[i])
            + water_content_pre_sum_m
        )
        poststorage_m: np.float64 = (
            snow_post_m
            + liquid_snow_post_m
            + np.float64(interception_storage_cell_m)
            + np.float64(topwater_cell_m)
            + np.float64(macropore_storage_m[i])
            + water_content_post_sum_m
        )

        balance_m: np.float64 = influx_m - outflux_m + prestorage_m - poststorage_m
        if abs(balance_m) > tolerance and error_code == ERR_NONE:
            error_code = ERR_WATER_IMBALANCE

        err_flags[i] = error_code


@njit(parallel=True, cache=NUMBA_CACHE)
def check_soil_enthalpy_balance_kernel(
    soil_enthalpy_prev: TwoDArrayFloat32,
    soil_enthalpy_post: TwoDArrayFloat32,
    soil_boundary_flux: ArrayFloat32,
    rain_advection_flux: ArrayFloat32,
    evaporative_cooling_loss: ArrayFloat32,
    interflow_loss: ArrayFloat32,
    groundwater_recharge_loss: ArrayFloat32,
    transpiration_loss: ArrayFloat32,
    imbalances: ArrayFloat32,
) -> None:
    """Check closure of the daily soil enthalpy budget in parallel.

    Notes:
        Calculates column-integrated soil enthalpy pre/post storage sums and evaluates
        flux balance in parallel without allocating temporary reduction arrays.

    Args:
        soil_enthalpy_prev: Pre-step soil enthalpy per layer (J/m2).
        soil_enthalpy_post: Post-step soil enthalpy per layer (J/m2).
        soil_boundary_flux: Net boundary enthalpy flux (J/m2).
        rain_advection_flux: Rain advection enthalpy flux (J/m2).
        evaporative_cooling_loss: Evaporative cooling enthalpy loss (J/m2).
        interflow_loss: Lateral interflow enthalpy loss (J/m2).
        groundwater_recharge_loss: Groundwater recharge enthalpy loss (J/m2).
        transpiration_loss: Transpiration sensible enthalpy loss (J/m2).
        imbalances: Output array to store per-HRU enthalpy imbalances (J/m2). Modified in place.
    """
    num_cells: int = soil_boundary_flux.size
    for i in prange(num_cells):
        enthalpy_pre_J_per_m2: np.float32 = np.float32(0.0)
        enthalpy_post_J_per_m2: np.float32 = np.float32(0.0)
        for layer in range(N_SOIL_LAYERS):
            enthalpy_pre_J_per_m2 += soil_enthalpy_prev[i, layer]
            enthalpy_post_J_per_m2 += soil_enthalpy_post[i, layer]

        influx_J_per_m2: np.float32 = soil_boundary_flux[i] + rain_advection_flux[i]
        outflux_J_per_m2: np.float32 = (
            evaporative_cooling_loss[i]
            + interflow_loss[i]
            + groundwater_recharge_loss[i]
            + transpiration_loss[i]
        )
        balance_J_per_m2: np.float32 = (
            influx_J_per_m2
            - outflux_J_per_m2
            + enthalpy_pre_J_per_m2
            - enthalpy_post_J_per_m2
        )
        imbalances[i] = balance_J_per_m2


class LandSurfaceBalanceChecks:
    """Water and energy balance checks of the land surface step (part of LandSurface)."""

    model: GEBModel
    hydrology: Hydrology
    HRU: HRUs
    grid: Grid

    def _snapshot_land_surface_inputs_for_error(
        self,
        *,
        land_surface_inputs: LandSurfaceInputs,
        water_content_m_prev: TwoDArrayFloat32,
        topwater_m_prev: ArrayFloat32,
        macropore_storage_prev: ArrayFloat32,
        macropore_contact_time_prev: ArrayFloat32,
        snow_water_equivalent_prev: TwoDArrayFloat64,
        liquid_water_in_snow_prev: TwoDArrayFloat64,
        snow_enthalpy_J_per_m2_prev: TwoDArrayFloat32,
        snow_density_kg_per_m3_prev: TwoDArrayFloat32,
        interception_storage_prev: ArrayFloat32,
        soil_enthalpy_J_per_m2_prev: TwoDArrayFloat32,
        deep_soil_temperature_C_prev: ArrayFloat32,
        wetting_front_depth_prev: ArrayFloat32,
        wetting_front_suction_head_prev: ArrayFloat32,
        wetting_front_moisture_deficit_prev: ArrayFloat32,
        green_ampt_active_layer_idx_prev: ArrayInt32,
        index: int,
    ) -> LandSurfaceInputs:
        """Build a snapshot of land surface inputs for error reproduction.

        Args:
            land_surface_inputs: Inputs used for the normal model call.
            water_content_m_prev: Pre-call soil water column (m).
            topwater_m_prev: Pre-call topwater (m).
            macropore_storage_prev: Pre-step water held in the macropores (m).
            macropore_contact_time_prev: Pre-step time since water started to enter
                the macropores (s).
            snow_water_equivalent_prev: Pre-call snow water equivalent (m).
            liquid_water_in_snow_prev: Pre-call liquid water in snow (m).
            snow_enthalpy_J_per_m2_prev: Pre-call snow enthalpy (J/m2).
            snow_density_kg_per_m3_prev: Pre-call snow density (kg/m3).
            interception_storage_prev: Pre-call interception storage (m).
            soil_enthalpy_J_per_m2_prev: Pre-call soil enthalpy (J/m2).
            deep_soil_temperature_C_prev: Pre-call deep soil temperature (C).
            wetting_front_depth_prev: Pre-call wetting front depth (m).
            wetting_front_suction_head_prev: Pre-call wetting front suction head (m).
            wetting_front_moisture_deficit_prev: Pre-call wetting front moisture deficit (-).
            green_ampt_active_layer_idx_prev: Pre-call Green-Ampt active layer index (-).
            index: Index to slice all inputs for (isolates a single cell).

        Returns:
            Snapshot of model inputs that reproduces the failure context.
        """
        # isolate the failing cell while keeping original ranks (dimensions)
        num_cells: int = land_surface_inputs.slope_m_per_m.shape[0]
        sliced_fields = {}
        for field in land_surface_inputs._fields:
            val = getattr(land_surface_inputs, field)
            if isinstance(val, np.ndarray) and val.shape[0] == num_cells:
                if val.ndim == 1:
                    sliced_fields[field] = val[index : index + 1]
                elif val.ndim == 2:
                    # Inputs are in cell-major layout [num_cells, N_LAYERS] or
                    # time-major layout [num_cells, 24]; cell axis is 0.
                    sliced_fields[field] = val[index : index + 1, :]
                else:
                    # 3-D packed properties layout [num_cells, N_PROPS, N_LAYERS]
                    sliced_fields[field] = val[index : index + 1, :, :]
            else:
                sliced_fields[field] = val

        land_surface_inputs = land_surface_inputs._replace(**sliced_fields)

        error_inputs: LandSurfaceInputs = land_surface_inputs._replace(
            # the single land unit left after slicing
            active_hru_indices=np.zeros(1, dtype=np.int64),
            water_content_m=water_content_m_prev[index : index + 1, :],
            topwater_m=topwater_m_prev[index : index + 1],
            macropore_storage_m=macropore_storage_prev[index : index + 1].copy(),
            macropore_contact_time_s=macropore_contact_time_prev[
                index : index + 1
            ].copy(),
            snow_water_equivalent_m=snow_water_equivalent_prev[index : index + 1, :],
            liquid_water_in_snow_m=liquid_water_in_snow_prev[index : index + 1, :],
            snow_enthalpy_J_per_m2=snow_enthalpy_J_per_m2_prev[index : index + 1, :],
            snow_density_kg_per_m3=snow_density_kg_per_m3_prev[index : index + 1, :],
            interception_storage_m=interception_storage_prev[index : index + 1],
            soil_enthalpy_J_per_m2=soil_enthalpy_J_per_m2_prev[index : index + 1, :],
            deep_soil_temperature_C=deep_soil_temperature_C_prev[index : index + 1],
            wetting_front_depth_m=wetting_front_depth_prev[index : index + 1],
            wetting_front_suction_head_m=wetting_front_suction_head_prev[
                index : index + 1
            ],
            wetting_front_moisture_deficit=wetting_front_moisture_deficit_prev[
                index : index + 1
            ],
            green_ampt_active_layer_idx=green_ampt_active_layer_idx_prev[
                index : index + 1
            ],
        )
        return error_inputs

    def _export_landsurface_water_error_snapshot(
        self,
        *,
        land_surface_inputs: LandSurfaceInputs,
        water_content_m_prev: TwoDArrayFloat32,
        topwater_m_prev: ArrayFloat32,
        macropore_storage_prev: ArrayFloat32,
        macropore_contact_time_prev: ArrayFloat32,
        snow_water_equivalent_prev: TwoDArrayFloat64,
        liquid_water_in_snow_prev: TwoDArrayFloat64,
        snow_enthalpy_J_per_m2_prev: TwoDArrayFloat32,
        snow_density_kg_per_m3_prev: TwoDArrayFloat32,
        interception_storage_prev: ArrayFloat32,
        soil_enthalpy_J_per_m2_prev: TwoDArrayFloat32,
        deep_soil_temperature_C_prev: ArrayFloat32,
        wetting_front_depth_prev: ArrayFloat32,
        wetting_front_suction_head_prev: ArrayFloat32,
        wetting_front_moisture_deficit_prev: ArrayFloat32,
        green_ampt_active_layer_idx_prev: ArrayInt32,
        index: int,
        error_message: str,
    ) -> None:
        """Build a snapshot of land surface inputs for error reproduction and raise.

        Notes:
            Saves the isolated cell inputs to the diagnostics folder as an NPZ file
            and re-runs the kernel on that isolated cell for reproduction before
            raising an AssertionError.

        Args:
            land_surface_inputs: Inputs used for the normal model call.
            water_content_m_prev: Pre-call soil water column (m).
            topwater_m_prev: Pre-call topwater (m).
            macropore_storage_prev: Pre-step water held in the macropores (m).
            macropore_contact_time_prev: Pre-step time since water started to enter
                the macropores (s).
            snow_water_equivalent_prev: Pre-call snow water equivalent (m).
            liquid_water_in_snow_prev: Pre-call liquid water in snow (m).
            snow_enthalpy_J_per_m2_prev: Pre-call snow enthalpy (J/m2).
            snow_density_kg_per_m3_prev: Pre-call snow density (kg/m3).
            interception_storage_prev: Pre-call interception storage (m).
            soil_enthalpy_J_per_m2_prev: Pre-call soil enthalpy (J/m2).
            deep_soil_temperature_C_prev: Pre-call deep soil temperature (C).
            wetting_front_depth_prev: Pre-call wetting front depth (m).
            wetting_front_suction_head_prev: Pre-call wetting front suction head (m).
            wetting_front_moisture_deficit_prev: Pre-call wetting front moisture deficit (-).
            green_ampt_active_layer_idx_prev: Pre-call Green-Ampt active layer index (-).
            index: HRU index of the failing cell.
            error_message: Description of the failure.

        Raises:
            AssertionError: Always raised with failure details and HRU land use type.
        """
        error_inputs: LandSurfaceInputs = self._snapshot_land_surface_inputs_for_error(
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
            index=index,
        )
        diag_path: Path = (
            self.model.diagnostics_folder
            / f"diagnostic_landsurface_water_error_cell_{index}.npz"
        )
        np.savez(diag_path, **error_inputs._asdict())
        self.model.logger.error(
            f"{error_message} at index {index}. Diagnostic data exported to {diag_path}"
        )
        # Re-run the model for the failing cell with the isolated inputs to confirm
        # that the error can be reproduced (imported here: landsurface_model imports
        # this module)
        from .landsurface_model import (
            allocate_land_surface_fluxes,
            land_surface_model,
        )

        land_surface_model(
            **error_inputs._asdict(), fluxes=allocate_land_surface_fluxes(1)
        )

        raise AssertionError(
            f"{error_message} at HRU index {index}. Land use type: {self.HRU.var.land_use_type[index]}"
        )

    def _check_land_surface_water(
        self,
        *,
        land_surface_inputs: LandSurfaceInputs,
        water_content_m_prev: TwoDArrayFloat32,
        topwater_m_prev: ArrayFloat32,
        macropore_storage_prev: ArrayFloat32,
        macropore_contact_time_prev: ArrayFloat32,
        snow_water_equivalent_prev: TwoDArrayFloat64,
        liquid_water_in_snow_prev: TwoDArrayFloat64,
        snow_enthalpy_J_per_m2_prev: TwoDArrayFloat32,
        snow_density_kg_per_m3_prev: TwoDArrayFloat32,
        interception_storage_prev: ArrayFloat32,
        soil_enthalpy_J_per_m2_prev: TwoDArrayFloat32,
        deep_soil_temperature_C_prev: ArrayFloat32,
        wetting_front_depth_prev: ArrayFloat32,
        wetting_front_suction_head_prev: ArrayFloat32,
        wetting_front_moisture_deficit_prev: ArrayFloat32,
        green_ampt_active_layer_idx_prev: ArrayInt32,
        pr_kg_per_m2_per_s: TwoDArrayFloat32,
        actual_irrigation_consumption_m: ArrayFloat32,
        capillar_rise_m: ArrayFloat32,
        sublimation_or_deposition_m: ArrayFloat32,
        interception_evaporation_m: ArrayFloat32,
        dew_m: ArrayFloat32,
        open_water_evaporation_m: ArrayFloat32,
        runoff_m: TwoDArrayFloat32,
        interflow_m: TwoDArrayFloat32,
        groundwater_recharge_m: ArrayFloat32,
        bare_soil_evaporation_m: ArrayFloat32,
        transpiration_m: ArrayFloat32,
    ) -> None:
        """Validate land surface water state and flux variables and water balance.

        Args:
            land_surface_inputs: Inputs used for the normal model call.
            water_content_m_prev: Pre-call soil water column (m).
            topwater_m_prev: Pre-call topwater (m).
            macropore_storage_prev: Pre-step water held in the macropores (m).
            macropore_contact_time_prev: Pre-step time since water started to enter
                the macropores (s).
            snow_water_equivalent_prev: Pre-call snow water equivalent (m).
            liquid_water_in_snow_prev: Pre-call liquid water in snow (m).
            snow_enthalpy_J_per_m2_prev: Pre-call snow enthalpy (J/m2).
            snow_density_kg_per_m3_prev: Pre-call snow density (kg/m3).
            interception_storage_prev: Pre-call interception storage (m).
            soil_enthalpy_J_per_m2_prev: Pre-call soil enthalpy (J/m2).
            deep_soil_temperature_C_prev: Pre-call deep soil temperature (C).
            wetting_front_depth_prev: Pre-call wetting front depth (m).
            wetting_front_suction_head_prev: Pre-call wetting front suction head (m).
            wetting_front_moisture_deficit_prev: Pre-call wetting front moisture deficit (-).
            green_ampt_active_layer_idx_prev: Pre-call Green-Ampt active layer index (-).
            pr_kg_per_m2_per_s: Hourly precipitation rate (kg/m2/s).
            actual_irrigation_consumption_m: Irrigation water consumption (m).
            capillar_rise_m: Capillary rise from groundwater (m).
            sublimation_or_deposition_m: Net sublimation or deposition (m).
            interception_evaporation_m: Interception evaporation, net of dew (m).
            dew_m: Dew (m).
            open_water_evaporation_m: Open water evaporation (m).
            runoff_m: Surface runoff per hour (m/hour).
            interflow_m: Interflow per hour (m/hour).
            groundwater_recharge_m: Groundwater recharge (m).
            bare_soil_evaporation_m: Bare soil evaporation (m).
            transpiration_m: Plant transpiration (m).

        """

        def fail(index: int, message: str) -> None:
            self._export_landsurface_water_error_snapshot(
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
                index=index,
                error_message=message,
            )

        topwater: ArrayFloat32 = self.HRU.var.topwater_m
        water_content: TwoDArrayFloat32 = self.HRU.var.water_content_m
        interception: ArrayFloat32 = self.HRU.var.interception_storage_m
        snow_water_equivalent: TwoDArrayFloat64 = self.HRU.var.snow_water_equivalent_m
        liquid_water_in_snow: TwoDArrayFloat64 = self.HRU.var.liquid_water_in_snow_m

        num_cells: int = topwater.shape[0]
        err_flags: ArrayInt8 = np.zeros(num_cells, dtype=np.int8)

        validate_and_check_water_balance_kernel(
            topwater_m=topwater,
            runoff_m=runoff_m,
            water_content_m=water_content,
            interception_storage_m=interception,
            snow_water_equivalent_m=snow_water_equivalent,
            liquid_water_in_snow_m=liquid_water_in_snow,
            interflow_m=interflow_m,
            groundwater_recharge_m=groundwater_recharge_m,
            bare_soil_evaporation_m=bare_soil_evaporation_m,
            transpiration_m=transpiration_m,
            interception_evaporation_m=interception_evaporation_m,
            dew_m=dew_m,
            open_water_evaporation_m=open_water_evaporation_m,
            pr_kg_per_m2_per_s=pr_kg_per_m2_per_s,
            actual_irrigation_consumption_m=actual_irrigation_consumption_m,
            capillar_rise_m=capillar_rise_m,
            sublimation_or_deposition_m=sublimation_or_deposition_m,
            snow_water_equivalent_prev=snow_water_equivalent_prev,
            liquid_water_in_snow_prev=liquid_water_in_snow_prev,
            interception_storage_prev=interception_storage_prev,
            topwater_m_prev=topwater_m_prev,
            water_content_m_prev=water_content_m_prev,
            macropore_storage_m=self.HRU.var.macropore_storage_m,
            macropore_storage_prev=macropore_storage_prev,
            err_flags=err_flags,
            HRU_to_grid=land_surface_inputs.HRU_to_grid,
            tolerance=1e-5,
        )

        if np.any(err_flags != ERR_NONE):
            # Scan error priority matching validation order:
            # 1. Topwater
            if np.any(err_flags == ERR_NAN_TOPWATER):
                first_failing_hru_topwater: int = int(
                    np.where(err_flags == ERR_NAN_TOPWATER)[0][0]
                )
                fail(first_failing_hru_topwater, "NaN topwater detected")
            if np.any(err_flags == ERR_NEG_TOPWATER):
                worst_hru_topwater: int = int(np.argmin(topwater))
                value_topwater: float = float(topwater[worst_hru_topwater])
                fail(
                    worst_hru_topwater,
                    f"Negative topwater detected (value: {value_topwater:.6e} m)",
                )

            # 2. Runoff
            if np.any(err_flags == ERR_NAN_RUNOFF):
                first_failing_hru_runoff: int = int(
                    np.where(np.any(np.isnan(runoff_m), axis=1))[0][0]
                )
                fail(first_failing_hru_runoff, "NaN runoff detected")
            if np.any(err_flags == ERR_NEG_RUNOFF):
                min_runoff_per_hru: ArrayFloat32 = runoff_m.min(axis=1)
                worst_hru_runoff: int = int(np.argmin(min_runoff_per_hru))
                min_value_runoff: float = float(min_runoff_per_hru[worst_hru_runoff])
                fail(
                    worst_hru_runoff,
                    f"Negative runoff detected (min value: {min_value_runoff:.6e} m)",
                )

            # 3. Soil water content
            if np.any(err_flags == ERR_NAN_WATER_CONTENT):
                first_failing_hru_water_content: int = int(
                    np.where(np.any(np.isnan(water_content), axis=1))[0][0]
                )
                fail(first_failing_hru_water_content, "NaN soil water content detected")
            if np.any(err_flags == ERR_NEG_WATER_CONTENT):
                min_water_content_per_hru: ArrayFloat32 = water_content.min(axis=1)
                worst_hru_water_content: int = int(np.argmin(min_water_content_per_hru))
                min_value_water_content: float = float(
                    min_water_content_per_hru[worst_hru_water_content]
                )
                fail(
                    worst_hru_water_content,
                    f"Negative soil water content detected (min value: {min_value_water_content:.6e} m)",
                )

            # 4. Interception
            if np.any(err_flags == ERR_NAN_INTERCEPTION):
                first_failing_hru_interception: int = int(
                    np.where(err_flags == ERR_NAN_INTERCEPTION)[0][0]
                )
                fail(
                    first_failing_hru_interception, "NaN interception storage detected"
                )
            if np.any(err_flags == ERR_NEG_INTERCEPTION):
                worst_hru_interception: int = int(np.argmin(interception))
                value_interception: float = float(interception[worst_hru_interception])
                fail(
                    worst_hru_interception,
                    f"Negative interception storage detected (value: {value_interception:.6e} m)",
                )

            # 5. Snow
            if np.any(err_flags == ERR_NAN_SWE):
                first_failing_hru_snow: int = int(
                    np.where(np.any(np.isnan(snow_water_equivalent), axis=1))[0][0]
                )
                fail(first_failing_hru_snow, "NaN snow water equivalent detected")
            if np.any(err_flags == ERR_NEG_SWE):
                min_snow_per_hru: ArrayFloat64 = snow_water_equivalent.min(axis=1)
                worst_hru_snow: int = int(np.argmin(min_snow_per_hru))
                min_value_snow: float = float(min_snow_per_hru[worst_hru_snow])
                fail(
                    worst_hru_snow,
                    f"Negative snow water equivalent detected (min value: {min_value_snow:.6e} m)",
                )

            if np.any(err_flags == ERR_NAN_LIQUID_SNOW):
                first_failing_hru_liquid_snow: int = int(
                    np.where(np.any(np.isnan(liquid_water_in_snow), axis=1))[0][0]
                )
                fail(first_failing_hru_liquid_snow, "NaN liquid water in snow detected")
            if np.any(err_flags == ERR_NEG_LIQUID_SNOW):
                min_liquid_snow_per_hru: ArrayFloat64 = liquid_water_in_snow.min(axis=1)
                worst_hru_liquid_snow: int = int(np.argmin(min_liquid_snow_per_hru))
                min_value_liquid_snow: float = float(
                    min_liquid_snow_per_hru[worst_hru_liquid_snow]
                )
                fail(
                    worst_hru_liquid_snow,
                    f"Negative liquid water in snow detected (min value: {min_value_liquid_snow:.6e} m)",
                )

            # 6. Interflow and Groundwater recharge
            if np.any(err_flags == ERR_NAN_INTERFLOW):
                first_failing_hru_interflow: int = int(
                    np.where(np.any(np.isnan(interflow_m), axis=1))[0][0]
                )
                fail(first_failing_hru_interflow, "NaN interflow detected")
            if np.any(err_flags == ERR_NEG_INTERFLOW):
                min_interflow_per_hru: ArrayFloat32 = interflow_m.min(axis=1)
                worst_hru_interflow: int = int(np.argmin(min_interflow_per_hru))
                min_value_interflow: float = float(
                    min_interflow_per_hru[worst_hru_interflow]
                )
                fail(
                    worst_hru_interflow,
                    f"Negative interflow detected (min value: {min_value_interflow:.6e} m)",
                )

            if np.any(err_flags == ERR_NAN_GW_RECHARGE):
                first_failing_hru_groundwater_recharge: int = int(
                    np.where(np.isnan(groundwater_recharge_m))[0][0]
                )
                fail(
                    first_failing_hru_groundwater_recharge,
                    "NaN groundwater recharge detected",
                )
            if np.any(err_flags == ERR_NEG_GW_RECHARGE):
                worst_hru_groundwater_recharge: int = int(
                    np.argmin(groundwater_recharge_m)
                )
                value_groundwater_recharge: float = float(
                    groundwater_recharge_m[worst_hru_groundwater_recharge]
                )
                fail(
                    worst_hru_groundwater_recharge,
                    f"Negative groundwater recharge detected (value: {value_groundwater_recharge:.6e} m)",
                )

            # 7. Evaporation and transpiration
            if np.any(err_flags == ERR_NAN_EVAP_TRANS):
                nan_evap: ArrayBool = (
                    np.isnan(bare_soil_evaporation_m)
                    | np.isnan(transpiration_m)
                    | np.isnan(interception_evaporation_m)
                    | np.isnan(open_water_evaporation_m)
                )
                first_failing_hru_evaporation: int = int(np.where(nan_evap)[0][0])
                fail(
                    first_failing_hru_evaporation,
                    "NaN evaporation/transpiration flux detected",
                )

            if np.any(err_flags == ERR_NEG_BARE_SOIL):
                worst_hru_bare_soil_evaporation: int = int(
                    np.argmin(bare_soil_evaporation_m)
                )
                value_bare_soil_evaporation: float = float(
                    bare_soil_evaporation_m[worst_hru_bare_soil_evaporation]
                )
                fail(
                    worst_hru_bare_soil_evaporation,
                    f"Negative bare soil evaporation detected (value: {value_bare_soil_evaporation:.6e} m)",
                )
            if np.any(err_flags == ERR_NEG_TRANSPIRATION):
                worst_hru_transpiration: int = int(np.argmin(transpiration_m))
                value_transpiration: float = float(
                    transpiration_m[worst_hru_transpiration]
                )
                fail(
                    worst_hru_transpiration,
                    f"Negative transpiration detected (value: {value_transpiration:.6e} m)",
                )
            if np.any(err_flags == ERR_NEG_INTERCEPTION_EVAP):
                worst_hru_interception_evaporation: int = int(
                    np.argmin(interception_evaporation_m)
                )
                value_interception_evaporation: float = float(
                    interception_evaporation_m[worst_hru_interception_evaporation]
                )
                fail(
                    worst_hru_interception_evaporation,
                    f"Negative interception evaporation detected (value: {value_interception_evaporation:.6e} m)",
                )
            if np.any(err_flags == ERR_NEG_OPEN_WATER_EVAP):
                worst_hru_open_water_evaporation: int = int(
                    np.argmin(open_water_evaporation_m)
                )
                value_open_water_evaporation: float = float(
                    open_water_evaporation_m[worst_hru_open_water_evaporation]
                )
                fail(
                    worst_hru_open_water_evaporation,
                    f"Negative open water evaporation detected (value: {value_open_water_evaporation:.6e} m)",
                )

            # 8. Water balance imbalance
            if np.any(err_flags == ERR_WATER_IMBALANCE):
                water_imbalance_index: int = int(
                    np.where(err_flags == ERR_WATER_IMBALANCE)[0][0]
                )
                fail(
                    water_imbalance_index,
                    "Land surface water balance check failed",
                )

    def _check_soil_enthalpy_balance(
        self,
        *,
        soil_enthalpy_J_per_m2_prev: TwoDArrayFloat32,
        soil_boundary_enthalpy_flux_J_per_m2: ArrayFloat32,
        rain_advection_enthalpy_flux_J_per_m2: ArrayFloat32,
        evaporative_cooling_enthalpy_loss_J_per_m2: ArrayFloat32,
        interflow_enthalpy_loss_J_per_m2: ArrayFloat32,
        groundwater_recharge_enthalpy_loss_J_per_m2: ArrayFloat32,
        transpiration_enthalpy_loss_J_per_m2: ArrayFloat32,
    ) -> tuple[Literal[False], int] | tuple[Literal[True], None]:
        """Check closure of the daily soil enthalpy budget.

        Notes:
            Evaluates enthalpy balance closure in parallel without allocating temporary
            reduction arrays. Snowpack and canopy thermal stores are excluded because
            they are not represented as prognostic enthalpy state variables in this module.

        Args:
            soil_enthalpy_J_per_m2_prev: Soil enthalpy before the daily step (J/m2).
            soil_boundary_enthalpy_flux_J_per_m2: Net enthalpy flux from the
                implicit soil energy solver (J/m2, positive into soil).
            rain_advection_enthalpy_flux_J_per_m2: Enthalpy carried by newly added
                liquid water reaching the top-soil control volume during the day
                (J/m2, signed).
            evaporative_cooling_enthalpy_loss_J_per_m2: Latent cooling losses by
                evaporation/sublimation from the top layer (J/m2, positive out).
            interflow_enthalpy_loss_J_per_m2: Enthalpy exported by interflow
                (J/m2, positive out).
            groundwater_recharge_enthalpy_loss_J_per_m2: Enthalpy exported by
                groundwater recharge (J/m2, positive out).
            transpiration_enthalpy_loss_J_per_m2: Sensible enthalpy exported by
                transpiration withdrawals from soil/topwater (J/m2, positive out).

        Returns:
            A tuple with a boolean and the index of the max imbalance.
        """
        num_cells: int = soil_boundary_enthalpy_flux_J_per_m2.size
        soil_enthalpy_post: TwoDArrayFloat32 = self.HRU.var.soil_enthalpy_J_per_m2
        imbalances: ArrayFloat32 = np.empty(num_cells, dtype=np.float32)
        check_soil_enthalpy_balance_kernel(
            soil_enthalpy_prev=soil_enthalpy_J_per_m2_prev,
            soil_enthalpy_post=soil_enthalpy_post,
            soil_boundary_flux=soil_boundary_enthalpy_flux_J_per_m2,
            rain_advection_flux=rain_advection_enthalpy_flux_J_per_m2,
            evaporative_cooling_loss=evaporative_cooling_enthalpy_loss_J_per_m2,
            interflow_loss=interflow_enthalpy_loss_J_per_m2,
            groundwater_recharge_loss=groundwater_recharge_enthalpy_loss_J_per_m2,
            transpiration_loss=transpiration_enthalpy_loss_J_per_m2,
            imbalances=imbalances,
        )
        if np.isnan(imbalances).any():
            nan_index: int = int(np.where(np.isnan(imbalances))[0][0])
            self.model.logger.error(
                f"land surface enthalpy NaN values found. First NaN at index {nan_index}."
            )
            return False, nan_index

        max_absolute_imbalance_J_per_m2: float = float(np.abs(imbalances).max())
        if max_absolute_imbalance_J_per_m2 > 1e3:
            worst_hru: int = int(np.abs(imbalances).argmax())
            self.model.logger.error(
                f"land surface enthalpy {imbalances[worst_hru]} > tolerance 1000.0, max imbalance at index {worst_hru}."
            )
            return False, worst_hru

        return True, None
