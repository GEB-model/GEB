"""Tests for the land surface model in GEB."""

from pathlib import Path
from typing import Any, cast

import numpy as np
import pytest

from geb.hydrology.landsurface.constants import (
    N_SOIL_LAYERS,
    N_STATIC_SOIL_PROPS,
    RHO_WATER_KG_PER_M3,
    SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K,
    STATIC_SOIL_PROPERTY_NAMES,
    THERMAL_CONDUCTIVITY_ICE_WATT_PER_MKELVIN,
    THERMAL_CONDUCTIVITY_WATER_WATT_PER_MKELVIN,
)
from geb.hydrology.landsurface.energy import get_soil_heat_flux_net_of_evaporation
from geb.hydrology.landsurface.evapotranspiration import (
    get_dew,
    limit_evaporation_under_snow,
)
from geb.hydrology.landsurface.landsurface_model import (
    LandSurfaceInputs,
    LandSurfaceOutputs,
    allocate_land_surface_fluxes,
    land_surface_model,
)
from geb.hydrology.landsurface.potential_evapotranspiration import (
    get_forest_leaf_area_index_with_evergreen,
)
from geb.hydrology.landsurface.water import (
    get_coarse_fragment_factors,
    get_regolith_layer_thickness_m,
    get_regolith_vertical_conductivity,
    get_slope_soil_depth_factor,
)
from geb.workflows import balance_check


def get_error_cases() -> list[Path]:
    """Returns a list of paths to error cases in the test folder."""
    error_cases_dir: Path = Path(__file__).parent / "landsurface_error_cases"
    if not error_cases_dir.exists():
        return []
    return list(error_cases_dir.glob("*.npz"))


@pytest.mark.parametrize(
    "error_case_path, asfloat64",
    [(case, False) for case in get_error_cases()]
    + [(case, True) for case in get_error_cases()],
    ids=lambda x: f"{x.name}-float64" if isinstance(x, Path) else str(x),
)
def test_land_surface_model_error_cases(error_case_path: Path, asfloat64: bool) -> None:
    """Test the land surface model with previous error cases.

    Args:
        error_case_path: Path to the error case file.
        asfloat64: Whether to cast float inputs to float64 before running.
    """
    # Load the error case data
    with np.load(error_case_path) as data:
        inputs: dict = {key: data[key] for key in data.files}

    # Old error-case files were saved in layer-major layout (N_LAYERS, num_cells) or
    # (N_HOURS, num_cells). The refactored land_surface_model expects cell-major layout
    # (num_cells, N_LAYERS) / (num_cells, N_HOURS). Detect the old format by checking
    # for shape (N, 1) with N > 1 and transpose to (1, N) accordingly.
    for key, value in inputs.items():
        if (
            isinstance(value, np.ndarray)
            and value.ndim == 2
            and value.shape[1] == 1
            and value.shape[0] > 1
        ):
            inputs[key] = np.ascontiguousarray(value.T)

    if "thermal_conductivity_saturated_unfrozen_W_per_m_K" not in inputs:
        porosity: np.ndarray = (
            inputs["water_content_saturated_m"] / inputs["soil_layer_height"]
        )
        solid_factor: np.ndarray = inputs["solid_thermal_conductivity_W_per_m_K"] ** (
            np.float32(1.0) - porosity
        )
        inputs["thermal_conductivity_saturated_unfrozen_W_per_m_K"] = solid_factor * (
            THERMAL_CONDUCTIVITY_WATER_WATT_PER_MKELVIN**porosity
        )
        inputs["thermal_conductivity_saturated_frozen_W_per_m_K"] = solid_factor * (
            THERMAL_CONDUCTIVITY_ICE_WATT_PER_MKELVIN**porosity
        )
    inputs.pop("solid_thermal_conductivity_W_per_m_K", None)
    if "daily_reference_evapotranspiration_grass_m" not in inputs:
        inputs["daily_reference_evapotranspiration_grass_m"] = np.full(
            inputs["root_depth_m"].shape, 0.003, dtype=np.float32
        )
    if "groundwater_depth_m" not in inputs:
        inputs["groundwater_depth_m"] = np.full(
            inputs["root_depth_m"].shape, 10.0, dtype=np.float32
        )
    if "groundwater_depth_previous_day_m" not in inputs:
        inputs["groundwater_depth_previous_day_m"] = inputs[
            "groundwater_depth_m"
        ].copy()
    if "max_capillary_rise_m" not in inputs:
        inputs["max_capillary_rise_m"] = np.full(
            inputs["root_depth_m"].shape, np.inf, dtype=np.float32
        )
    if "rock_intake_conductivity_m_per_s" not in inputs:
        inputs["rock_intake_conductivity_m_per_s"] = np.zeros(
            inputs["root_depth_m"].shape, dtype=np.float32
        )
    inputs.pop("capillar_rise_m", None)
    if "snow_albedo" not in inputs:
        inputs["snow_albedo"] = np.full(
            inputs["root_depth_m"].shape, 0.85, dtype=np.float32
        )
    if "HRU_to_grid" not in inputs:
        num_cells_err: int = inputs["slope_m_per_m"].shape[0]
        inputs["HRU_to_grid"] = np.arange(num_cells_err, dtype=np.int32)

    # Cast inputs if requested
    if asfloat64:
        for key, value in inputs.items():
            if isinstance(value, np.ndarray) and np.issubdtype(
                value.dtype, np.floating
            ):
                inputs[key] = value.astype(np.float64)
            elif isinstance(value, (float, np.floating)):
                inputs[key] = np.float64(value)
    else:
        # Match kernel dtype expectations
        inputs["snow_water_equivalent_m"] = inputs["snow_water_equivalent_m"].astype(
            np.float64
        )
        inputs["liquid_water_in_snow_m"] = inputs["liquid_water_in_snow_m"].astype(
            np.float64
        )

    # Convert 0-D arrays to Python/NumPy scalars so Numba typing succeeds
    for key, value in inputs.items():
        if isinstance(value, np.ndarray) and value.ndim == 0:
            inputs[key] = value.item()

    if "snow_enthalpy_J_per_m2" not in inputs and "snow_temperature_C" in inputs:
        snow_temperature_C: np.ndarray = inputs.pop("snow_temperature_C").astype(
            np.float32
        )
        inputs["snow_enthalpy_J_per_m2"] = (
            inputs["snow_water_equivalent_m"].astype(np.float32)
            * RHO_WATER_KG_PER_M3
            * SPECIFIC_HEAT_CAPACITY_ICE_J_PER_KG_K
            * np.minimum(snow_temperature_C, np.float32(0.0))
        ).astype(np.float32)

    # Extract initial storages for balance check
    pre_water_content_m: np.ndarray = inputs["water_content_m"].copy()
    pre_topwater_m: np.ndarray = inputs["topwater_m"].copy()
    pre_snow_water_equivalent_m: np.ndarray = inputs["snow_water_equivalent_m"].copy()
    pre_liquid_water_in_snow_m: np.ndarray = inputs["liquid_water_in_snow_m"].copy()
    pre_interception_storage_m: np.ndarray = inputs["interception_storage_m"].copy()
    pre_soil_enthalpy: np.ndarray = inputs["soil_enthalpy_J_per_m2"].copy()

    if "packed_soil_properties" not in inputs:
        num_cells_input: int = inputs["slope_m_per_m"].shape[0]
        n_layers_input: int = inputs["water_content_residual_m"].shape[1]
        dtype = np.float64 if asfloat64 else np.float32
        packed_soil: np.ndarray = np.empty(
            (num_cells_input, N_STATIC_SOIL_PROPS, n_layers_input), dtype=dtype
        )
        for idx, prop in enumerate(STATIC_SOIL_PROPERTY_NAMES):
            packed_soil[:, idx, :] = inputs.pop(prop)
        inputs["packed_soil_properties"] = packed_soil

    num_land_units: int = inputs["slope_m_per_m"].shape[0]
    inputs.pop("active_hru", None)
    inputs.setdefault("active_hru_indices", np.arange(num_land_units, dtype=np.int64))
    inputs.setdefault("run_on_m", np.zeros((num_land_units, 24), dtype=np.float32))
    raw_results = land_surface_model(
        **inputs, fluxes=allocate_land_surface_fluxes(num_land_units)
    )
    trimmed_results = raw_results

    (
        out_rain_m,
        out_snow_m,
        post_topwater_m,
        out_ref_et_grass_m,
        out_ref_et_water_m,
        post_snow_water_equivalent_m,
        post_liquid_water_in_snow_m,
        out_sublimation_m,
        post_snow_enthalpy_J_per_m2,
        post_snow_density_kg_per_m3,
        post_interception_storage_m,
        out_interception_evaporation_m,
        out_open_water_evaporation_m,
        out_runoff_m,  # This is the 2D runoff_m [substep, indices]
        out_groundwater_recharge_m,
        out_capillar_rise_m,
        out_interflow_m,  # This is the 2D interflow_m [substep, indices]
        out_bare_soil_evaporation,
        out_transpiration_m,
        out_potential_transpiration_m,
        out_potential_evapotranspiration_m,
        out_soil_boundary_h_flux,
        out_rain_adv_h_flux,
        out_evap_cool_h_loss,
        out_interflow_h_loss,
        out_gw_recharge_h_loss,
        out_transpiration_h_loss,
        _,
        out_top_soil_rise_from_layer_2_m,
        _,
        out_top_soil_transpiration_m,
        out_evapotranspiration_m,
        _,  # dew_m, included in out_interception_evaporation_m
    ) = trimmed_results

    assert np.all(out_top_soil_rise_from_layer_2_m >= 0.0)
    assert np.all(out_top_soil_transpiration_m >= 0.0)
    assert np.all(out_top_soil_transpiration_m <= out_transpiration_m + 1e-6)
    assert np.all(post_topwater_m >= 0.0), (
        f"Negative topwater: {np.min(post_topwater_m)}"
    )
    assert np.all(out_runoff_m >= 0.0), f"Negative runoff: {np.min(out_runoff_m)}"

    # Perform water balance check using in-place updated water content
    post_water_content_m: np.ndarray = inputs["water_content_m"]

    is_water_balanced: bool = balance_check(
        name=f"Water balance: {error_case_path.name}",
        how="cellwise",
        influxes=[
            inputs["pr_kg_per_m2_per_s"].sum(axis=1) * 3.6,
            inputs["actual_irrigation_consumption_m"],
            out_capillar_rise_m,
        ],
        outfluxes=[
            -out_sublimation_m,
            out_interception_evaporation_m,
            out_open_water_evaporation_m,
            out_runoff_m.sum(axis=1),
            out_interflow_m.sum(axis=1),
            out_groundwater_recharge_m,
            out_bare_soil_evaporation,
            out_transpiration_m,
        ],
        prestorages=[
            pre_snow_water_equivalent_m.sum(axis=1)
            if pre_snow_water_equivalent_m.ndim == 2
            else pre_snow_water_equivalent_m,
            pre_liquid_water_in_snow_m.sum(axis=1)
            if pre_liquid_water_in_snow_m.ndim == 2
            else pre_liquid_water_in_snow_m,
            pre_interception_storage_m,
            pre_topwater_m,
            pre_water_content_m.sum(axis=1),
        ],
        poststorages=[
            post_snow_water_equivalent_m.sum(axis=1)
            if post_snow_water_equivalent_m.ndim == 2
            else post_snow_water_equivalent_m,
            post_liquid_water_in_snow_m.sum(axis=1)
            if post_liquid_water_in_snow_m.ndim == 2
            else post_liquid_water_in_snow_m,
            post_interception_storage_m,
            post_topwater_m,
            post_water_content_m.sum(axis=1),
        ],
        tolerance=1e-5,
        raise_on_error=False,
    )

    # Perform enthalpy balance check using in-place updated soil enthalpy
    post_soil_enthalpy: np.ndarray = inputs["soil_enthalpy_J_per_m2"]

    is_enthalpy_balanced: bool = balance_check(
        name=f"Enthalpy balance: {error_case_path.name}",
        how="cellwise",
        influxes=[
            out_soil_boundary_h_flux,
            out_rain_adv_h_flux,
        ],
        outfluxes=[
            out_evap_cool_h_loss,
            out_interflow_h_loss,
            out_gw_recharge_h_loss,
            out_transpiration_h_loss,
        ],
        prestorages=[pre_soil_enthalpy.sum(axis=1)],
        poststorages=[post_soil_enthalpy.sum(axis=1)],
        tolerance=1e3,
        raise_on_error=False,
    )

    # The test passes if the balances are correct.
    # If they fail, we can see which one failed in the output.
    assert is_water_balanced, f"Water balance failed for {error_case_path.name}"
    assert is_enthalpy_balanced, f"Enthalpy balance failed for {error_case_path.name}"


from unittest.mock import MagicMock, patch

from geb.geb_types import TwoDArrayFloat32
from geb.hydrology.landsurface.landsurface_model import LandSurface


def _create_mock_land_surface(
    tmp_path: Path,
) -> tuple[LandSurface, LandSurfaceInputs]:
    """Create a mock LandSurface instance and minimal LandSurfaceInputs for testing.

    Args:
        tmp_path: Path to temporary directory for diagnostics output.

    Returns:
        A tuple of (mock LandSurface instance, mock LandSurfaceInputs namedtuple).
    """
    land_surface: LandSurface = object.__new__(LandSurface)
    mock_model: MagicMock = MagicMock()
    mock_model.diagnostics_folder = tmp_path
    mock_model.logger = MagicMock()
    land_surface.model = mock_model

    num_cells: int = 2
    mock_hru: MagicMock = MagicMock()
    mock_hru_var: MagicMock = MagicMock()
    mock_hru_var.land_use_type = np.array([1, 2], dtype=np.int32)
    mock_hru_var.topwater_m = np.zeros(num_cells, dtype=np.float32)
    mock_hru_var.macropore_storage_m = np.zeros(num_cells, dtype=np.float32)
    mock_hru_var.water_content_m = np.full(
        (num_cells, N_SOIL_LAYERS), 0.1, dtype=np.float32
    )
    mock_hru_var.snow_water_equivalent_m = np.zeros((num_cells, 2), dtype=np.float64)
    mock_hru_var.liquid_water_in_snow_m = np.zeros((num_cells, 2), dtype=np.float64)
    mock_hru_var.interception_storage_m = np.zeros(num_cells, dtype=np.float32)
    mock_hru.var = mock_hru_var
    land_surface.HRU = mock_hru

    inputs_dict: dict = {}
    for field in LandSurfaceInputs._fields:
        if field == "packed_soil_properties":
            inputs_dict[field] = np.zeros(
                (num_cells, N_STATIC_SOIL_PROPS, N_SOIL_LAYERS), dtype=np.float32
            )
        elif "water_content" in field or "soil_enthalpy" in field:
            inputs_dict[field] = np.zeros((num_cells, N_SOIL_LAYERS), dtype=np.float32)
        elif field in (
            "pr_kg_per_m2_per_s",
            "tas_2m_K",
            "direct_radiation_W_per_m2",
            "diffuse_radiation_W_per_m2",
        ):
            inputs_dict[field] = np.zeros((num_cells, 24), dtype=np.float32)
        elif field in ("snow_water_equivalent_m", "liquid_water_in_snow_m"):
            inputs_dict[field] = np.zeros((num_cells, 2), dtype=np.float64)
        elif field in ("snow_enthalpy_J_per_m2", "snow_density_kg_per_m3"):
            inputs_dict[field] = np.zeros((num_cells, 2), dtype=np.float32)
        elif field in (
            "land_use_type",
            "crop_map",
            "green_ampt_active_layer_idx",
            "HRU_to_grid",
        ):
            inputs_dict[field] = np.zeros(num_cells, dtype=np.int32)
        elif field == "unix_time_seconds":
            inputs_dict[field] = np.int64(0)
        else:
            inputs_dict[field] = np.zeros(num_cells, dtype=np.float32)

    mock_inputs: LandSurfaceInputs = LandSurfaceInputs(**inputs_dict)
    return land_surface, mock_inputs


def test_check_land_surface_water_valid(tmp_path: Path) -> None:
    """Test that valid, balanced water states pass without raising an error."""
    land_surface, mock_inputs = _create_mock_land_surface(tmp_path)
    num_cells: int = 2

    # All zeros and balanced
    land_surface._check_land_surface_water(
        land_surface_inputs=mock_inputs,
        water_content_m_prev=np.full((num_cells, N_SOIL_LAYERS), 0.1, dtype=np.float32),
        topwater_m_prev=np.zeros(num_cells, dtype=np.float32),
        macropore_storage_prev=np.zeros(num_cells, dtype=np.float32),
        macropore_contact_time_prev=np.zeros(num_cells, dtype=np.float32),
        snow_water_equivalent_prev=np.zeros((num_cells, 2), dtype=np.float64),
        liquid_water_in_snow_prev=np.zeros((num_cells, 2), dtype=np.float64),
        snow_enthalpy_J_per_m2_prev=np.zeros((num_cells, 2), dtype=np.float32),
        snow_density_kg_per_m3_prev=np.zeros((num_cells, 2), dtype=np.float32),
        interception_storage_prev=np.zeros(num_cells, dtype=np.float32),
        soil_enthalpy_J_per_m2_prev=np.zeros(
            (num_cells, N_SOIL_LAYERS), dtype=np.float32
        ),
        deep_soil_temperature_C_prev=np.zeros(num_cells, dtype=np.float32),
        wetting_front_depth_prev=np.zeros(num_cells, dtype=np.float32),
        wetting_front_suction_head_prev=np.zeros(num_cells, dtype=np.float32),
        wetting_front_moisture_deficit_prev=np.zeros(num_cells, dtype=np.float32),
        green_ampt_active_layer_idx_prev=np.zeros(num_cells, dtype=np.int32),
        pr_kg_per_m2_per_s=np.zeros((num_cells, 24), dtype=np.float32),
        actual_irrigation_consumption_m=np.zeros(num_cells, dtype=np.float32),
        capillar_rise_m=np.zeros(num_cells, dtype=np.float32),
        sublimation_or_deposition_m=np.zeros(num_cells, dtype=np.float32),
        interception_evaporation_m=np.zeros(num_cells, dtype=np.float32),
        dew_m=np.zeros(num_cells, dtype=np.float32),
        open_water_evaporation_m=np.zeros(num_cells, dtype=np.float32),
        runoff_m=np.zeros((num_cells, 24), dtype=np.float32),
        interflow_m=np.zeros((num_cells, 24), dtype=np.float32),
        groundwater_recharge_m=np.zeros(num_cells, dtype=np.float32),
        bare_soil_evaporation_m=np.zeros(num_cells, dtype=np.float32),
        transpiration_m=np.zeros(num_cells, dtype=np.float32),
    )


def test_check_land_surface_water_negative_topwater(tmp_path: Path) -> None:
    """Test that negative topwater triggers export of diagnostic snapshot and raises."""
    land_surface, mock_inputs = _create_mock_land_surface(tmp_path)
    num_cells: int = 2
    # Set negative topwater on cell 1
    land_surface.HRU.var.topwater_m = np.array([0.0, -0.005], dtype=np.float32)

    with patch(
        "geb.hydrology.landsurface.landsurface_model.land_surface_model"
    ) as mock_kernel:
        with pytest.raises(AssertionError, match="Negative topwater detected"):
            land_surface._check_land_surface_water(
                land_surface_inputs=mock_inputs,
                water_content_m_prev=np.full(
                    (num_cells, N_SOIL_LAYERS), 0.1, dtype=np.float32
                ),
                topwater_m_prev=np.zeros(num_cells, dtype=np.float32),
                macropore_storage_prev=np.zeros(num_cells, dtype=np.float32),
                macropore_contact_time_prev=np.zeros(num_cells, dtype=np.float32),
                snow_water_equivalent_prev=np.zeros((num_cells, 2), dtype=np.float64),
                liquid_water_in_snow_prev=np.zeros((num_cells, 2), dtype=np.float64),
                snow_enthalpy_J_per_m2_prev=np.zeros((num_cells, 2), dtype=np.float32),
                snow_density_kg_per_m3_prev=np.zeros((num_cells, 2), dtype=np.float32),
                interception_storage_prev=np.zeros(num_cells, dtype=np.float32),
                soil_enthalpy_J_per_m2_prev=np.zeros(
                    (num_cells, N_SOIL_LAYERS), dtype=np.float32
                ),
                deep_soil_temperature_C_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_depth_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_suction_head_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_moisture_deficit_prev=np.zeros(
                    num_cells, dtype=np.float32
                ),
                green_ampt_active_layer_idx_prev=np.zeros(num_cells, dtype=np.int32),
                pr_kg_per_m2_per_s=np.zeros((num_cells, 24), dtype=np.float32),
                actual_irrigation_consumption_m=np.zeros(num_cells, dtype=np.float32),
                capillar_rise_m=np.zeros(num_cells, dtype=np.float32),
                sublimation_or_deposition_m=np.zeros(num_cells, dtype=np.float32),
                interception_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                dew_m=np.zeros(num_cells, dtype=np.float32),
                open_water_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                runoff_m=np.zeros((num_cells, 24), dtype=np.float32),
                interflow_m=np.zeros((num_cells, 24), dtype=np.float32),
                groundwater_recharge_m=np.zeros(num_cells, dtype=np.float32),
                bare_soil_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                transpiration_m=np.zeros(num_cells, dtype=np.float32),
            )

        # Verify diagnostic snapshot was exported for cell 1
        diag_file: Path = tmp_path / "diagnostic_landsurface_water_error_cell_1.npz"
        assert diag_file.exists()
        mock_kernel.assert_called_once()


def test_check_land_surface_water_negative_runoff(tmp_path: Path) -> None:
    """Test that negative runoff triggers export of diagnostic snapshot and raises."""
    land_surface, mock_inputs = _create_mock_land_surface(tmp_path)
    num_cells: int = 2
    runoff_m: TwoDArrayFloat32 = np.zeros((num_cells, 24), dtype=np.float32)
    runoff_m[0, 12] = np.float32(-0.002)

    with patch(
        "geb.hydrology.landsurface.landsurface_model.land_surface_model"
    ) as mock_kernel:
        with pytest.raises(AssertionError, match="Negative runoff detected"):
            land_surface._check_land_surface_water(
                land_surface_inputs=mock_inputs,
                water_content_m_prev=np.full(
                    (num_cells, N_SOIL_LAYERS), 0.1, dtype=np.float32
                ),
                topwater_m_prev=np.zeros(num_cells, dtype=np.float32),
                macropore_storage_prev=np.zeros(num_cells, dtype=np.float32),
                macropore_contact_time_prev=np.zeros(num_cells, dtype=np.float32),
                snow_water_equivalent_prev=np.zeros((num_cells, 2), dtype=np.float64),
                liquid_water_in_snow_prev=np.zeros((num_cells, 2), dtype=np.float64),
                snow_enthalpy_J_per_m2_prev=np.zeros((num_cells, 2), dtype=np.float32),
                snow_density_kg_per_m3_prev=np.zeros((num_cells, 2), dtype=np.float32),
                interception_storage_prev=np.zeros(num_cells, dtype=np.float32),
                soil_enthalpy_J_per_m2_prev=np.zeros(
                    (num_cells, N_SOIL_LAYERS), dtype=np.float32
                ),
                deep_soil_temperature_C_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_depth_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_suction_head_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_moisture_deficit_prev=np.zeros(
                    num_cells, dtype=np.float32
                ),
                green_ampt_active_layer_idx_prev=np.zeros(num_cells, dtype=np.int32),
                pr_kg_per_m2_per_s=np.zeros((num_cells, 24), dtype=np.float32),
                actual_irrigation_consumption_m=np.zeros(num_cells, dtype=np.float32),
                capillar_rise_m=np.zeros(num_cells, dtype=np.float32),
                sublimation_or_deposition_m=np.zeros(num_cells, dtype=np.float32),
                interception_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                dew_m=np.zeros(num_cells, dtype=np.float32),
                open_water_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                runoff_m=runoff_m,
                interflow_m=np.zeros((num_cells, 24), dtype=np.float32),
                groundwater_recharge_m=np.zeros(num_cells, dtype=np.float32),
                bare_soil_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                transpiration_m=np.zeros(num_cells, dtype=np.float32),
            )

        diag_file: Path = tmp_path / "diagnostic_landsurface_water_error_cell_0.npz"
        assert diag_file.exists()
        mock_kernel.assert_called_once()


def test_check_land_surface_water_imbalance(tmp_path: Path) -> None:
    """Test that water balance imbalance triggers diagnostic export and raises."""
    land_surface, mock_inputs = _create_mock_land_surface(tmp_path)
    num_cells: int = 2

    with patch(
        "geb.hydrology.landsurface.landsurface_model.land_surface_model"
    ) as mock_kernel:
        with pytest.raises(
            AssertionError, match="Land surface water balance check failed"
        ):
            land_surface._check_land_surface_water(
                land_surface_inputs=mock_inputs,
                water_content_m_prev=np.full(
                    (num_cells, N_SOIL_LAYERS), 0.1, dtype=np.float32
                ),
                topwater_m_prev=np.zeros(num_cells, dtype=np.float32),
                macropore_storage_prev=np.zeros(num_cells, dtype=np.float32),
                macropore_contact_time_prev=np.zeros(num_cells, dtype=np.float32),
                snow_water_equivalent_prev=np.zeros((num_cells, 2), dtype=np.float64),
                liquid_water_in_snow_prev=np.zeros((num_cells, 2), dtype=np.float64),
                snow_enthalpy_J_per_m2_prev=np.zeros((num_cells, 2), dtype=np.float32),
                snow_density_kg_per_m3_prev=np.zeros((num_cells, 2), dtype=np.float32),
                interception_storage_prev=np.zeros(num_cells, dtype=np.float32),
                soil_enthalpy_J_per_m2_prev=np.zeros(
                    (num_cells, N_SOIL_LAYERS), dtype=np.float32
                ),
                deep_soil_temperature_C_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_depth_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_suction_head_prev=np.zeros(num_cells, dtype=np.float32),
                wetting_front_moisture_deficit_prev=np.zeros(
                    num_cells, dtype=np.float32
                ),
                green_ampt_active_layer_idx_prev=np.zeros(num_cells, dtype=np.int32),
                pr_kg_per_m2_per_s=np.zeros((num_cells, 24), dtype=np.float32),
                actual_irrigation_consumption_m=np.array([5.0, 0.0], dtype=np.float32),
                capillar_rise_m=np.zeros(num_cells, dtype=np.float32),
                sublimation_or_deposition_m=np.zeros(num_cells, dtype=np.float32),
                interception_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                dew_m=np.zeros(num_cells, dtype=np.float32),
                open_water_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                runoff_m=np.zeros((num_cells, 24), dtype=np.float32),
                interflow_m=np.zeros((num_cells, 24), dtype=np.float32),
                groundwater_recharge_m=np.zeros(num_cells, dtype=np.float32),
                bare_soil_evaporation_m=np.zeros(num_cells, dtype=np.float32),
                transpiration_m=np.zeros(num_cells, dtype=np.float32),
            )

        diag_file: Path = tmp_path / "diagnostic_landsurface_water_error_cell_0.npz"
        assert diag_file.exists()
        mock_kernel.assert_called_once()


def test_get_slope_soil_depth_factor() -> None:
    """Soil thins with slope down to 0.1 of its depth."""
    slope = np.array([[0.0, 0.2], [5.0, 0.0]], dtype=np.float32)
    factor = get_slope_soil_depth_factor(slope, 10.0)
    assert factor.dtype == np.float32
    np.testing.assert_allclose(factor, [[1.0, 1.0 / 3.0], [0.1, 1.0]], rtol=1e-6)


def test_get_coarse_fragment_factors() -> None:
    """Stones hold no water and lower conductivity following Peck & Watson (1979)."""
    coarse_fragments_percentage = np.array([[0.0, 30.0, 95.0]], dtype=np.float32)
    fine_earth_fraction, conductivity_factor = get_coarse_fragment_factors(
        coarse_fragments_percentage
    )
    assert fine_earth_fraction.dtype == np.float32
    assert conductivity_factor.dtype == np.float32
    # 95% is capped at 90% so a layer always keeps some fine earth.
    np.testing.assert_allclose(fine_earth_fraction, [[1.0, 0.7, 0.1]], rtol=1e-6)
    np.testing.assert_allclose(
        conductivity_factor,
        [[1.0, 2 * 0.7 / 2.3, 2 * 0.1 / 2.9]],
        rtol=1e-6,
    )
    # Conductivity drops faster than the fine-earth fraction.
    assert (conductivity_factor <= fine_earth_fraction).all()


def test_get_regolith_layer_thickness_m() -> None:
    """Regolith spans from 2 m to the depth to bedrock, at most 2 m, at least 5 cm."""
    depth_to_bedrock_m = np.array([1.0, 2.5, 3.0, 15.0], dtype=np.float32)
    thickness = get_regolith_layer_thickness_m(depth_to_bedrock_m)
    assert thickness.dtype == np.float32
    np.testing.assert_allclose(thickness, [0.05, 0.5, 1.0, 2.0], rtol=1e-6)


def test_get_regolith_vertical_conductivity() -> None:
    """Weathered rock conducts as its fine earth, but not more than its rock; epikarst as the karst rock."""
    fine_earth = np.array([1e-5, 1e-5, 1e-5, 1e-5], dtype=np.float32)
    rock = np.array([1e-7, 1e-4, 1e-7, 1e-7], dtype=np.float32)
    karst = np.array([0.0, 0.0, 1.0, 0.5], dtype=np.float32)
    karst_rock = np.full(4, 1e-4, dtype=np.float32)
    k = get_regolith_vertical_conductivity(fine_earth, rock, karst_rock, karst)
    # tight rock limits the weathered rock
    assert np.isclose(k[0], 1e-7)
    # permeable rock: the fine earth limits
    assert np.isclose(k[1], 1e-5)
    # karst drains through fissures
    assert np.isclose(k[2], 1e-4)
    # half karst: area-weighted mean
    assert np.isclose(k[3], 0.5 * 1e-4 + 0.5 * 1e-7)


def test_get_forest_leaf_area_index_with_evergreen() -> None:
    """Evergreen forest keeps its annual maximum LAI; deciduous forest is seasonal."""
    lai = np.array(
        [[1.0, 1.0, 1.0], [5.0, 5.0, 5.0]], dtype=np.float32
    )  # (time, cells)
    evergreen_fraction = np.array([0.0, 0.5, 1.0], dtype=np.float32)
    adjusted = get_forest_leaf_area_index_with_evergreen(lai, evergreen_fraction)
    assert adjusted.dtype == np.float32
    np.testing.assert_allclose(adjusted, [[1.0, 3.0, 5.0], [5.0, 5.0, 5.0]], rtol=1e-6)


def test_get_surface_crust_factor() -> None:
    """No crust under forest, crust in proportion to exposed soil elsewhere."""
    from geb.hydrology.landcovers import FOREST, GRASSLAND_LIKE, SEALED
    from geb.hydrology.landsurface.water import (
        get_soil_cover_fraction,
        get_surface_crust_factor,
    )

    lai = np.float32(2.0)
    developed = np.float32(10.0)  # m of rain on exposed soil: fully developed crust
    assert get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(FOREST), lai)),
        developed,
        bare_soil_crust_factor=np.float32(0.2),
        crust_formation_rain_m=np.float32(0.05),
    ) == np.float32(1.0)
    # sealed land: the grass of the unpaved 65 % protects its soil
    assert get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(SEALED), np.float32(0.65) * lai)),
        developed,
        bare_soil_crust_factor=np.float32(0.2),
        crust_formation_rain_m=np.float32(0.05),
    ) == pytest.approx(0.2 + 0.8 * (1 - np.exp(-1.4)), rel=1e-5)
    assert get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), np.float32(0.0))),
        developed,
        bare_soil_crust_factor=np.float32(0.2),
        crust_formation_rain_m=np.float32(0.05),
    ) == pytest.approx(0.2)
    assert get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), lai)),
        developed,
        bare_soil_crust_factor=np.float32(0.2),
        crust_formation_rain_m=np.float32(0.05),
    ) == pytest.approx(0.2 + 0.8 * (1 - np.exp(-1.4)), rel=1e-5)


def test_surface_crust_develops_with_rain_on_exposed_soil() -> None:
    """Loose bare soil has no crust; the crust develops with rain on the exposed soil."""
    from geb.hydrology.landcovers import GRASSLAND_LIKE
    from geb.hydrology.landsurface.water import (
        get_soil_cover_fraction,
        get_surface_crust_factor,
    )

    bare = np.float32(0.0)
    # freshly loosened by frost or tillage: no crust
    assert get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), bare)),
        np.float32(0.0),
        bare_soil_crust_factor=np.float32(0.2),
        crust_formation_rain_m=np.float32(0.05),
    ) == pytest.approx(1.0)
    # after the formation rain (50 mm) the crust is 63 % developed
    assert get_surface_crust_factor(
        np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), bare)),
        np.float32(0.05),
        bare_soil_crust_factor=np.float32(0.2),
        crust_formation_rain_m=np.float32(0.05),
    ) == pytest.approx(0.2 + 0.8 * np.exp(-1.0), rel=1e-5)
    # more rain, lower conductivity
    factors = [
        get_surface_crust_factor(
            np.float32(get_soil_cover_fraction(np.int32(GRASSLAND_LIKE), bare)),
            np.float32(rain),
            bare_soil_crust_factor=np.float32(0.2),
            crust_formation_rain_m=np.float32(0.05),
        )
        for rain in (0.0, 0.02, 0.05, 0.2)
    ]
    assert all(a > b for a, b in zip(factors, factors[1:], strict=False))


def test_limit_evaporation_under_snow() -> None:
    """Soil evaporation and low-vegetation transpiration only on the snow-free part.

    The snow-covered share is SWE / (SWE + 10 mm); forest crowns keep transpiring.
    """
    from geb.hydrology.landcovers import FOREST, GRASSLAND_LIKE, NON_PADDY_IRRIGATED

    evaporation, transpiration = np.float32(0.2), np.float32(0.3)
    # no snow: unchanged
    assert limit_evaporation_under_snow(
        np.int32(GRASSLAND_LIKE), np.float32(0.0), evaporation, transpiration
    ) == (evaporation, transpiration)
    # 10 mm of snow covers half the ground
    for land_use in (GRASSLAND_LIKE, NON_PADDY_IRRIGATED):
        e, t = limit_evaporation_under_snow(
            np.int32(land_use), np.float32(0.01), evaporation, transpiration
        )
        assert e == pytest.approx(0.1, rel=1e-5) and t == pytest.approx(0.15, rel=1e-5)
    # deep snow: almost nothing; forest keeps transpiring
    e, t = limit_evaporation_under_snow(
        np.int32(FOREST), np.float32(1.0), evaporation, transpiration
    )
    assert e < 0.01 and t == transpiration


def test_accumulate_crop_evapotranspiration_skips_unknown_stage() -> None:
    """Per-stage accumulators are only updated for known crop sub-stages."""
    from geb.hydrology.landsurface.evapotranspiration import (
        accumulate_crop_evapotranspiration,
    )

    crop_map = np.array([0, 0, -1], dtype=np.int32)
    crop_sub_stage = np.array([2, -1, -1], dtype=np.int8)
    actual = np.array([1.0, 2.0, 4.0], dtype=np.float32)
    potential = np.array([2.0, 3.0, 5.0], dtype=np.float32)
    actual_life = np.zeros(3, dtype=np.float32)
    potential_life = np.zeros(3, dtype=np.float32)
    actual_stage = np.zeros((6, 3), dtype=np.float32)
    potential_stage = np.zeros((6, 3), dtype=np.float32)

    accumulate_crop_evapotranspiration(
        crop_map,
        crop_sub_stage,
        actual,
        potential,
        actual_life,
        potential_life,
        actual_stage,
        potential_stage,
    )

    np.testing.assert_array_equal(actual_life, [1.0, 2.0, 0.0])
    np.testing.assert_array_equal(potential_life, [2.0, 3.0, 0.0])
    expected_actual_stage = np.zeros((6, 3), dtype=np.float32)
    expected_actual_stage[2, 0] = 1.0
    np.testing.assert_array_equal(actual_stage, expected_actual_stage)
    # stage -1 must not write into the last stage row
    assert potential_stage[5].sum() == 0
    assert potential_stage[2, 0] == 2.0


def test_resolve_crop_group_number_rainfed_crop() -> None:
    """A crop sets the crop group number, also on grassland-like (rainfed) land."""
    from geb.hydrology.landcovers import (
        FOREST,
        GRASSLAND_LIKE,
        NON_PADDY_IRRIGATED,
    )
    from geb.hydrology.landsurface.evapotranspiration import (
        resolve_crop_group_number,
    )

    crop_group_numbers = resolve_crop_group_number(
        crop_map=np.array([1, 1, -1, -1], dtype=np.int32),
        land_use_type=np.array(
            [GRASSLAND_LIKE, NON_PADDY_IRRIGATED, GRASSLAND_LIKE, FOREST],
            dtype=np.int32,
        ),
        crop_group_number_forest=np.full(4, 5.0, dtype=np.float32),
        crop_group_number_grassland_like=np.full(4, 4.0, dtype=np.float32),
        crop_group_number_per_group=np.array([1.0, 2.0], dtype=np.float32),
        forest_land_use=FOREST,
        grassland_like_land_use=GRASSLAND_LIKE,
    )
    np.testing.assert_array_equal(crop_group_numbers, [2.0, 2.0, 4.0, 5.0])


def test_get_dew_from_negative_wet_surface_evaporation() -> None:
    """Condensation (negative evaporation) is dew; none on snow or with evaporation."""
    assert get_dew(np.float32(-5e-5), np.float64(0.0)) == pytest.approx(5e-5)
    assert get_dew(np.float32(2e-4), np.float64(0.0)) == 0.0
    assert get_dew(np.float32(-5e-5), np.float64(0.01)) == 0.0


def test_clear_humid_night_gives_dew() -> None:
    """A clear, calm, humid night gives condensation at a realistic dew rate."""
    from geb.hydrology.landsurface.potential_evapotranspiration import (
        get_hourly_weather,
        get_reference_evapotranspiration,
    )

    _, wet_vegetation_m, _ = get_reference_evapotranspiration(
        get_hourly_weather(
            np.float32(10.0),
            np.float32(9.5),
            np.float32(100000.0),
            np.float32(0.0),
            np.float32(290.0),
            np.float32(1.0),
        ),
        np.float32(0.0),
    )
    dew_mm_per_hour = get_dew(wet_vegetation_m, np.float64(0.0)) * 1000
    # observed dew rates are at most about 0.05-0.07 mm/hour
    assert 0.0 < dew_mm_per_hour < 0.07


def test_get_soil_heat_flux_net_of_evaporation() -> None:
    """1 mm/hour of soil evaporation removes about 695 W/m2 of latent heat."""
    flux = get_soil_heat_flux_net_of_evaporation(np.float32(50.0), np.float32(0.0))
    assert flux == pytest.approx(50.0)
    flux = get_soil_heat_flux_net_of_evaporation(np.float32(50.0), np.float32(1e-4))
    assert flux == pytest.approx(50.0 - 69.5, abs=0.5)


def _pass_run_on(
    source_zone: int,
    runoff_m: np.ndarray,
    zone: np.ndarray,
    HRU_to_grid: np.ndarray,
    area_m2: np.ndarray,
    hillslope_length_m: np.ndarray,
    infiltration_capacity_m_per_hour: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """Run pass_run_on_to_lower_zone on fresh accumulators.

    Returns:
        Run-on to the soil, run-on passing through and runoff to the lower zone (m).
    """
    from geb.hydrology.landsurface.run_on import (
        get_cell_land_unit_offsets,
        pass_run_on_to_lower_zone,
    )

    to_soil = np.zeros(runoff_m.shape, dtype=np.float32)
    passing_through = np.zeros(runoff_m.shape, dtype=np.float32)
    to_lower_zone = np.zeros(runoff_m.shape, dtype=np.float32)
    pass_run_on_to_lower_zone(
        source_zone,
        runoff_m,
        zone,
        get_cell_land_unit_offsets(HRU_to_grid, hillslope_length_m.size),
        area_m2,
        hillslope_length_m,
        infiltration_capacity_m_per_hour,
        to_soil,
        passing_through,
        to_lower_zone,
    )
    return to_soil, passing_through, to_lower_zone


def test_run_on_conserves_runoff_and_skips_missing_zones() -> None:
    """Runoff of the upper zone runs on to the next lower zone present, by area; volume conserved."""
    # cell 0: zone 2 (100 m2) over zone 0 (two land units, 300 and 100 m2), no zone 1;
    # cell 1: only zone 2 (no lower zone, keeps its runoff)
    zone = np.array([2, 0, 0, 2], dtype=np.int32)
    HRU_to_grid = np.array([0, 0, 0, 1], dtype=np.int32)
    area_m2 = np.array([100.0, 300.0, 100.0, 50.0], dtype=np.float32)
    runoff_m = np.zeros((4, 24), dtype=np.float32)
    runoff_m[0, 5] = 0.02
    runoff_m[3, 5] = 0.01
    to_soil, passing_through, to_lower_zone = _pass_run_on(
        2,
        runoff_m,
        zone,
        HRU_to_grid,
        area_m2,
        hillslope_length_m=np.array([10.0, 10.0]),
        infiltration_capacity_m_per_hour=np.full(4, 0.01, dtype=np.float32),
    )
    # 0.02 m on 100 m2 = 2 m3, spread as a depth over 400 m2 of zone 0: part soaks in
    # (the wetted flow paths), the rest flows through
    np.testing.assert_allclose(
        to_soil[1:3, 5] + passing_through[1:3, 5], [0.005, 0.005]
    )
    assert 0.0 < to_soil[1, 5] < 0.005
    np.testing.assert_allclose(
        ((to_soil[:, 5] + passing_through[:, 5]) * area_m2).sum(),
        (to_lower_zone[:, 5] * area_m2).sum(),
    )
    np.testing.assert_allclose(to_lower_zone[0, 5], 0.02)
    # cell 1 has no lower zone: nothing goes down
    assert to_lower_zone[3].sum() == 0.0 and to_soil[3].sum() == 0.0


def _run_on_numpy_reference(
    source_zone: int,
    runoff_m: np.ndarray,
    zone: np.ndarray,
    HRU_to_grid: np.ndarray,
    area_m2: np.ndarray,
    hillslope_length_m: np.ndarray,
    infiltration_capacity_m_per_hour: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """The numpy run-on that pass_run_on_to_lower_zone replaced (GEB v1.0.0).

    Returns:
        Run-on to the soil, run-on passing through and runoff to the lower zone (m).
    """
    n_grid = hillslope_length_m.size
    zones_present = np.zeros((n_grid, 3), dtype=np.bool_)
    zones_present[HRU_to_grid, zone] = True
    lower_zone_of_cell = np.full(n_grid, -1, dtype=np.int32)
    for candidate in range(source_zone - 1, -1, -1):
        lower_zone_of_cell = np.where(
            (lower_zone_of_cell < 0) & zones_present[:, candidate],
            candidate,
            lower_zone_of_cell,
        )
    source_HRU = zone == source_zone
    to_soil = np.zeros(runoff_m.shape, dtype=np.float32)
    passing_through = np.zeros(runoff_m.shape, dtype=np.float32)
    to_lower_zone = np.zeros(runoff_m.shape, dtype=np.float32)
    has_lower_zone = source_HRU & (lower_zone_of_cell[HRU_to_grid] >= 0)
    volume_m3 = np.zeros((n_grid, runoff_m.shape[1]), dtype=np.float64)
    np.add.at(
        volume_m3,
        HRU_to_grid[has_lower_zone],
        runoff_m[has_lower_zone].astype(np.float64)
        * area_m2[has_lower_zone, np.newaxis].astype(np.float64),
    )
    to_lower_zone[has_lower_zone] = runoff_m[has_lower_zone]
    is_receiving = (
        (lower_zone_of_cell[HRU_to_grid] >= 0)
        & (zone == lower_zone_of_cell[HRU_to_grid])
        & ~source_HRU
    )
    receiving_area_m2 = np.bincount(
        HRU_to_grid[is_receiving],
        weights=area_m2[is_receiving].astype(np.float64),
        minlength=n_grid,
    )
    depth_per_cell_m = np.divide(
        volume_m3,
        receiving_area_m2[:, np.newaxis],
        out=np.zeros_like(volume_m3),
        where=receiving_area_m2[:, np.newaxis] > 0,
    )
    cell_area_m2 = np.bincount(
        HRU_to_grid, weights=area_m2.astype(np.float64), minlength=n_grid
    )
    contour_length_m = cell_area_m2[:, np.newaxis] / hillslope_length_m[:, np.newaxis]
    wetted = np.minimum(
        1.13 * np.power(volume_m3 / 3600.0 / contour_length_m * 1.0, 0.303) / 1.0, 1.0
    )
    depth_m = depth_per_cell_m[HRU_to_grid[is_receiving]]
    limit_m = wetted[HRU_to_grid[is_receiving]] * infiltration_capacity_m_per_hour[
        is_receiving, np.newaxis
    ].astype(np.float64)
    infiltrating_m = np.minimum(depth_m, limit_m)
    to_soil[is_receiving] = infiltrating_m.astype(np.float32)
    passing_through[is_receiving] = (depth_m - infiltrating_m).astype(np.float32)
    return to_soil, passing_through, to_lower_zone


@pytest.mark.parametrize("source_zone", [2, 1, 0])
def test_run_on_matches_numpy_reference(source_zone: int) -> None:
    """The per-cell numba run-on equals the earlier numpy version bit for bit."""
    rng = np.random.default_rng(source_zone)
    n_grid = 200
    land_units_per_cell = rng.integers(1, 7, n_grid)
    HRU_to_grid = np.repeat(np.arange(n_grid), land_units_per_cell).astype(np.int32)
    n_HRU = HRU_to_grid.size
    zone = rng.integers(0, 3, n_HRU).astype(np.int32)
    area_m2 = rng.uniform(10.0, 1e5, n_HRU).astype(np.float32)
    runoff_m = (
        rng.uniform(0.0, 0.01, (n_HRU, 24)) * (rng.random((n_HRU, 24)) < 0.5)
    ).astype(np.float32)
    hillslope_length_m = rng.uniform(20.0, 800.0, n_grid)
    capacity_m = rng.uniform(0.0, 0.05, n_HRU).astype(np.float32)

    expected = _run_on_numpy_reference(
        source_zone,
        runoff_m,
        zone,
        HRU_to_grid,
        area_m2,
        hillslope_length_m,
        capacity_m,
    )
    result = _pass_run_on(
        source_zone,
        runoff_m.copy(),
        zone,
        HRU_to_grid,
        area_m2,
        hillslope_length_m,
        capacity_m,
    )
    for got, want in zip(result, expected, strict=True):
        np.testing.assert_array_equal(got, want)


def test_run_on_needs_land_units_sorted_by_cell() -> None:
    """Unsorted land units are refused with a clear error."""
    from geb.hydrology.landsurface.run_on import get_cell_land_unit_offsets

    with pytest.raises(ValueError, match="sorted by grid cell"):
        get_cell_land_unit_offsets(np.array([0, 1, 0], dtype=np.int32), 2)


def test_run_on_wetted_fraction_grows_with_discharge() -> None:
    """Flow paths widen with discharge, but more slowly: the wetted share stays below 1."""
    from geb.hydrology.landsurface.run_on import get_run_on_wetted_fraction

    # 1 km2 cell, 300 m hillslopes: 1, 10 and 50 mm of run-on in an hour
    wetted = np.array(
        [
            get_run_on_wetted_fraction(volume_m3, 1e6, 300.0)
            for volume_m3 in (1e3, 1e4, 5e4)
        ]
    )
    assert (np.diff(wetted) > 0).all()
    assert (wetted < 1.0).all() and wetted[0] > 0.0
    # w = 1.13 Q^0.303 with Q = V / 3600 / (A / L) x 1 m
    q = 1e4 / 3600.0 / (1e6 / 300.0)
    np.testing.assert_allclose(wetted[1], 1.13 * q**0.303, rtol=1e-6)
    assert get_run_on_wetted_fraction(0.0, 1e6, 300.0) == 0.0


def test_land_surface_outputs_match_the_returned_names() -> None:
    """LandSurfaceOutputs names the outputs of land_surface_model in the same order."""
    import ast
    import inspect
    import textwrap

    from geb.hydrology.landsurface.landsurface_model import LandSurfaceOutputs

    tree = ast.parse(
        textwrap.dedent(inspect.getsource(cast(Any, land_surface_model).py_func))
    )
    returns = [node for node in ast.walk(tree) if isinstance(node, ast.Return)]
    returned = returns[-1].value
    assert isinstance(returned, ast.Tuple)
    names = [cast(ast.Name, element).id for element in returned.elts]
    assert list(LandSurfaceOutputs._fields) == names


def test_run_land_surface_with_run_on_passes_runoff_down_the_zones() -> None:
    """Runoff runs on from zone to zone down the hillslope; only the stream zone's leaves.

    Cell 0 has zones 2, 1 and 0; cell 1 has zones 2 and 0 (no zone 1). In the stand-in
    for the land surface every land unit makes 0.01 m of runoff in hour 0 and lets all
    run-on run off again.
    """
    land_surface: LandSurface = object.__new__(LandSurface)
    land_surface.HRU = MagicMock()
    land_surface.HRU.var.elevation_zone = np.array([2, 1, 0, 2, 0], dtype=np.int32)
    land_surface.HRU.var.HRU_to_grid = np.array([0, 0, 0, 1, 1], dtype=np.int32)
    land_surface.HRU.var.cell_area = np.array(
        [100.0, 100.0, 200.0, 50.0, 50.0], dtype=np.float32
    )
    land_surface.HRU.var.hillslope_length_m = np.full(5, 10.0, dtype=np.float32)
    land_surface.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s = np.full(
        (5, 6), 1e-6, dtype=np.float32
    )

    def fake_land_surface_model(**kwargs: Any) -> None:
        run_on_m = kwargs["run_on_m"]
        active = kwargs["active_hru_indices"]
        runoff_m = kwargs["fluxes"].runoff_m
        runoff_m[active] = 0.0
        runoff_m[active, 0] = 0.01 + run_on_m[active, 0]

    inputs = LandSurfaceInputs(
        **{field: cast(Any, None) for field in LandSurfaceInputs._fields}
    )._replace(macropore_infiltration_capacity_m_per_s=np.zeros(5, dtype=np.float32))
    with patch(
        "geb.hydrology.landsurface.landsurface_model.land_surface_model",
        side_effect=fake_land_surface_model,
    ):
        outputs = land_surface.run_land_surface_with_run_on(inputs)

    runoff_m = outputs.runoff_m[:, 0]
    # cell 0: 0.01 m on 100 m2 runs on to zone 1 (100 m2), which passes 0.02 m on to
    # zone 0 (200 m2): 0.01 m there. Cell 1: zone 2 runs on to zone 0 directly.
    np.testing.assert_allclose(runoff_m, [0.01, 0.02, 0.02, 0.01, 0.02], rtol=1e-6)
    np.testing.assert_allclose(
        land_surface.run_on_total_m[:, 0], [0.0, 0.01, 0.01, 0.0, 0.01], rtol=1e-6
    )
    np.testing.assert_allclose(
        land_surface.runoff_to_lower_zone_m[:, 0],
        [0.01, 0.02, 0.0, 0.01, 0.0],
        rtol=1e-6,
    )
    # volume sent to the lower zone equals the run-on volume
    area_m2 = land_surface.HRU.var.cell_area
    np.testing.assert_allclose(
        (land_surface.run_on_total_m[:, 0] * area_m2).sum(),
        (land_surface.runoff_to_lower_zone_m[:, 0] * area_m2).sum(),
        rtol=1e-6,
    )


def test_run_land_surface_with_run_on_computes_every_land_unit_once() -> None:
    """The zone calls together compute every land unit exactly once, top zone first."""
    land_surface: LandSurface = object.__new__(LandSurface)
    land_surface.HRU = MagicMock()
    # cell 0: zones 0 and 2; cell 1: only zone 1; cell 2: zones 2, 1 and 0
    zone = np.array([0, 2, 0, 1, 2, 1, 0, 0], dtype=np.int32)
    land_surface.HRU.var.elevation_zone = zone
    land_surface.HRU.var.HRU_to_grid = np.array(
        [0, 0, 0, 1, 2, 2, 2, 2], dtype=np.int32
    )
    land_surface.HRU.var.cell_area = np.full(8, 100.0, dtype=np.float32)
    land_surface.HRU.var.hillslope_length_m = np.full(8, 10.0, dtype=np.float32)
    land_surface.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s = np.full(
        (8, 6), 1e-6, dtype=np.float32
    )
    times_computed = np.zeros(8, dtype=np.int32)
    zones_called: list[int] = []

    def fake_land_surface_model(**kwargs: Any) -> None:
        active = kwargs["active_hru_indices"]
        assert active.dtype == np.int64
        zones_called.append(int(zone[active[0]]))
        assert (zone[active] == zones_called[-1]).all()
        times_computed[active] += 1
        for flux in kwargs["fluxes"]:
            flux[active] = 0.0

    inputs = LandSurfaceInputs(
        **{field: cast(Any, None) for field in LandSurfaceInputs._fields}
    )._replace(macropore_infiltration_capacity_m_per_s=np.zeros(8, dtype=np.float32))
    with patch(
        "geb.hydrology.landsurface.landsurface_model.land_surface_model",
        side_effect=fake_land_surface_model,
    ):
        outputs = land_surface.run_land_surface_with_run_on(inputs)
    assert zones_called == [2, 1, 0]
    np.testing.assert_array_equal(times_computed, 1)
    assert outputs.runoff_m.shape == (8, 24)


def test_run_land_surface_with_run_on_refuses_unknown_zones() -> None:
    """A zone outside 0-2 is an error, not silently skipped."""
    land_surface: LandSurface = object.__new__(LandSurface)
    land_surface.HRU = MagicMock()
    land_surface.HRU.var.elevation_zone = np.array([0, 3], dtype=np.int32)
    land_surface.HRU.var.HRU_to_grid = np.array([0, 0], dtype=np.int32)
    inputs = LandSurfaceInputs(
        **{field: cast(Any, None) for field in LandSurfaceInputs._fields}
    )
    with pytest.raises(ValueError, match="Elevation zones"):
        land_surface.run_land_surface_with_run_on(inputs)


@pytest.mark.parametrize("value", [0.25, np.float64(0.25)])
def test_run_land_surface_with_run_on_refuses_float64_scalars(value: float) -> None:
    """A float64 scalar would make the kernel compute in float64: an error."""
    land_surface: LandSurface = object.__new__(LandSurface)
    land_surface.HRU = MagicMock()
    land_surface.HRU.var.elevation_zone = np.array([0, 1], dtype=np.int32)
    land_surface.HRU.var.HRU_to_grid = np.array([0, 0], dtype=np.int32)
    inputs = LandSurfaceInputs(
        **{field: cast(Any, None) for field in LandSurfaceInputs._fields}
    )._replace(
        CO2_ppm=np.float32(400.0),
        minimum_effective_root_depth_m=cast(Any, value),
    )
    with pytest.raises(TypeError, match="minimum_effective_root_depth_m"):
        land_surface.run_land_surface_with_run_on(inputs)


def _land_surface_with_mock_hydrology(n_HRU: int) -> LandSurface:
    """A LandSurface without input files: grids map one to one onto the HRUs.

    Args:
        n_HRU: Number of HRUs.

    Returns:
        LandSurface instance with mocked model, HRUs and hydrology.
    """
    land_surface: LandSurface = object.__new__(LandSurface)
    land_surface.model = MagicMock()
    land_surface.model.files = {
        "grid": {
            "groundwater/unconsolidated_sediment_fraction": "sediment",
        },
        "subgrid": {"soil/depth_to_bedrock_m": "depth_to_bedrock"},
    }
    land_surface.HRU = MagicMock()
    land_surface.HRU.var.land_use_type = np.zeros(n_HRU, dtype=np.int32)
    land_surface.hydrology = MagicMock()
    land_surface.hydrology.to_HRU = lambda data: data
    return land_surface


def test_regolith_sediment_fraction_from_the_cell() -> None:
    """The sediment share of each HRU is that of its cell, any value in 0-1."""
    land_surface = _land_surface_with_mock_hydrology(4)
    cast(MagicMock, land_surface.hydrology).grid.load2d = lambda path: np.array(
        [0.0, 0.25, 0.5, 1.0], dtype=np.float32
    )
    fraction = land_surface.regolith_sediment_fraction
    np.testing.assert_array_equal(fraction, [0.0, 0.25, 0.5, 1.0])
    assert fraction.dtype == np.float32


def test_regolith_sediment_fraction_unknown_raises() -> None:
    """A cell without GLHYMPS data (NaN share) is an error, not taken as rock or sediment."""
    land_surface = _land_surface_with_mock_hydrology(3)
    cast(MagicMock, land_surface.hydrology).grid.load2d = lambda path: np.array(
        [0.0, np.nan, 1.0], dtype=np.float32
    )
    with pytest.raises(ValueError, match="no share of unconsolidated sediment"):
        land_surface.regolith_sediment_fraction


def test_structure_reaches_regolith_by_dominant_substrate() -> None:
    """The structure continues into the layer below the soil where the cell is mostly sediment."""
    land_surface = _land_surface_with_mock_hydrology(4)
    cast(MagicMock, land_surface.hydrology).grid.load2d = lambda path: np.array(
        [0.0, 0.25, 0.5, 1.0], dtype=np.float32
    )
    np.testing.assert_array_equal(
        land_surface.structure_reaches_regolith, [False, False, True, True]
    )


def test_karst_bypass_fraction() -> None:
    """Bypass share: karst fraction times the share with bedrock within the soil column.

    Rows of the subgrid depth to bedrock are the subgrid cells of each HRU. Sealed
    land and open water have no bypass.
    """
    from geb.hydrology.landcovers import FOREST, OPEN_WATER, SEALED

    land_surface = _land_surface_with_mock_hydrology(5)
    land_surface.HRU.var.land_use_type = np.array(
        [FOREST, FOREST, SEALED, OPEN_WATER, FOREST], dtype=np.int32
    )
    cast(MagicMock, land_surface.HRU).convert_subgrid_to_HRU = lambda data, method: (
        data.mean(axis=1)
    )
    land_surface.hydrology.karst.karst_fraction = np.array(
        [1.0, 1.0, 1.0, 1.0, 0.3], dtype=np.float32
    )
    # bedrock at 1 m lies within the soil column (at most 4 m); at 10 m it does not
    depth_to_bedrock_m = np.array(
        [[1.0, 1.0], [1.0, 10.0], [1.0, 1.0], [1.0, 1.0], [1.0, 1.0]],
        dtype=np.float32,
    )
    with patch(
        "geb.hydrology.landsurface.subsurface.read_grid",
        return_value=depth_to_bedrock_m,
    ):
        bypass = land_surface.karst_bypass_fraction
    np.testing.assert_allclose(bypass, [1.0, 0.5, 0.0, 0.0, 0.3], rtol=1e-6)
    assert bypass.dtype == np.float32


def test_get_macropore_capacity_m() -> None:
    """Macropore volume: macroporosity integrated over the structure depth in the column.

    MACROPOROSITY d (1 - exp(-D / d)) for a column of depth D and structure depth d;
    none where there are no macropores.
    """
    from geb.hydrology.landsurface.constants import MACROPOROSITY

    land_surface = _land_surface_with_mock_hydrology(3)
    structural_depth_m = 0.5
    land_surface.model.config = {
        "hydrology": {
            "landsurface": {"interflow_structural_depth_m": structural_depth_m}
        }
    }
    land_surface.HRU.var.soil_layer_height_m = np.array(
        [[0.1] * N_SOIL_LAYERS, [1.0] * N_SOIL_LAYERS, [1.0] * N_SOIL_LAYERS],
        dtype=np.float32,
    )
    capacity_m = land_surface.get_macropore_capacity_m(
        np.array([1e-5, 1e-5, 0.0], dtype=np.float32)
    )
    column_depth_m = np.array([0.1, 1.0, 1.0]) * N_SOIL_LAYERS
    expected_m = (
        float(MACROPOROSITY)
        * structural_depth_m
        * (1.0 - np.exp(-column_depth_m / structural_depth_m))
    )
    expected_m[2] = 0.0
    np.testing.assert_allclose(capacity_m, expected_m, rtol=1e-5)
    # a deep column holds at most MACROPOROSITY times the structure depth
    assert capacity_m[1] <= MACROPOROSITY * structural_depth_m


def test_share_of_run_on_soaking_in_falls_with_the_run_on() -> None:
    """The wetted flow paths take up a smaller part of a larger run-on volume."""
    zone = np.array([1, 0], dtype=np.int32)
    HRU_to_grid = np.array([0, 0], dtype=np.int32)
    area_m2 = np.array([5e5, 5e5], dtype=np.float32)
    shares = []
    for runoff_depth_m in (0.002, 0.02):
        runoff_m = np.zeros((2, 24), dtype=np.float32)
        runoff_m[0, 0] = runoff_depth_m
        to_soil, passing_through, _ = _pass_run_on(
            1,
            runoff_m,
            zone,
            HRU_to_grid,
            area_m2,
            hillslope_length_m=np.array([300.0]),
            infiltration_capacity_m_per_hour=np.full(2, 0.02, dtype=np.float32),
        )
        shares.append(to_soil[1, 0] / (to_soil[1, 0] + passing_through[1, 0]))
    assert shares[1] < shares[0]


def test_run_land_surface_with_run_on_reuses_work_arrays() -> None:
    """The (HRU, 24) arrays are kept between days and leave nothing of the day before."""
    zone = np.array([2, 1, 0, 2, 0], dtype=np.int32)

    def make_land_surface(n_HRU: int) -> LandSurface:
        land_surface: LandSurface = object.__new__(LandSurface)
        land_surface.HRU = MagicMock()
        land_surface.HRU.var.elevation_zone = zone[:n_HRU]
        land_surface.HRU.var.HRU_to_grid = np.array([0, 0, 0, 1, 1], dtype=np.int32)[
            :n_HRU
        ]
        land_surface.HRU.var.cell_area = np.array(
            [100.0, 100.0, 200.0, 50.0, 50.0], dtype=np.float32
        )[:n_HRU]
        land_surface.HRU.var.hillslope_length_m = np.full(n_HRU, 10.0, dtype=np.float32)
        land_surface.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s = (
            np.full((n_HRU, 6), 1e-6, dtype=np.float32)
        )
        return land_surface

    def run(land_surface: LandSurface, runoff_depth_m: float) -> LandSurfaceOutputs:
        n_HRU: int = land_surface.HRU.var.elevation_zone.size

        def fake_land_surface_model(**kwargs: Any) -> None:
            active = kwargs["active_hru_indices"]
            fluxes = kwargs["fluxes"]
            # as the model: every hour of the active land units is written
            fluxes.runoff_m[active] = 0.0
            fluxes.runoff_m[active, 0] = runoff_depth_m + kwargs["run_on_m"][active, 0]
            fluxes.interflow_m[active] = runoff_depth_m
            fluxes.potential_open_water_evaporation_m[active] = runoff_depth_m
            fluxes.evapotranspiration_m[active] = runoff_depth_m

        inputs = LandSurfaceInputs(
            **{field: cast(Any, None) for field in LandSurfaceInputs._fields}
        )._replace(
            macropore_infiltration_capacity_m_per_s=np.zeros(n_HRU, dtype=np.float32)
        )
        with patch(
            "geb.hydrology.landsurface.landsurface_model.land_surface_model",
            side_effect=fake_land_surface_model,
        ):
            return land_surface.run_land_surface_with_run_on(inputs)

    hourly_names = (
        "runoff_m",
        "interflow_m",
        "potential_open_water_evaporation_m",
        "evapotranspiration_m",
    )
    land_surface = make_land_surface(5)
    first_day = run(land_surface, 0.03)
    first_day_arrays = {name: getattr(first_day, name) for name in hourly_names}
    first_day_run_on = land_surface.run_on_total_m
    assert first_day_run_on[:, 0].max() > 0.0
    second_day = run(land_surface, 0.01)

    # the same memory is used on the second day
    for name in hourly_names:
        assert getattr(second_day, name) is first_day_arrays[name]
    assert land_surface.run_on_total_m is first_day_run_on

    # and the second day equals a first day with the same runoff
    fresh_land_surface = make_land_surface(5)
    fresh = run(fresh_land_surface, 0.01)
    for name in hourly_names:
        np.testing.assert_array_equal(getattr(second_day, name), getattr(fresh, name))
    np.testing.assert_array_equal(
        land_surface.run_on_total_m, fresh_land_surface.run_on_total_m
    )
    np.testing.assert_array_equal(
        land_surface.runoff_to_lower_zone_m, fresh_land_surface.runoff_to_lower_zone_m
    )

    # the daily fluxes are new arrays every day: some are kept as state for the next
    # day (the reference evapotranspiration)
    assert (
        second_day.reference_evapotranspiration_grass_m
        is not first_day.reference_evapotranspiration_grass_m
    )

    # another number of land units: new arrays of that size
    smaller = make_land_surface(3)
    smaller._hourly_work_arrays = land_surface._hourly_work_arrays
    outputs_smaller = run(smaller, 0.01)
    assert outputs_smaller.runoff_m.shape == (3, 24)
    assert land_surface.run_on_total_m.shape == (5, 24)


def test_allocate_land_surface_fluxes_refuses_wrong_hourly_arrays() -> None:
    """Hourly arrays of another size or type are an error."""
    from geb.hydrology.landsurface.landsurface_model import HOURLY_LAND_SURFACE_FLUXES

    hourly = {
        name: np.empty((4, 24), dtype=np.float32) for name in HOURLY_LAND_SURFACE_FLUXES
    }
    fluxes = allocate_land_surface_fluxes(4, hourly)
    assert fluxes.runoff_m is hourly["runoff_m"]
    assert fluxes.rain_m.shape == (4,)
    with pytest.raises(ValueError, match="shape"):
        allocate_land_surface_fluxes(5, hourly)
    wrong_type: dict[str, Any] = {
        **hourly,
        "interflow_m": np.empty((4, 24), dtype=np.float64),
    }
    with pytest.raises(ValueError, match="interflow_m"):
        allocate_land_surface_fluxes(4, wrong_type)


def _land_surface_for_macropores(n_HRU: int) -> LandSurface:
    """A LandSurface with random soil properties for the macropore capacity.

    Args:
        n_HRU: Number of HRUs.

    Returns:
        LandSurface with grassland HRUs without farmers.
    """
    from geb.hydrology.landcovers import GRASSLAND_LIKE

    rng = np.random.default_rng(42)
    land_surface = _land_surface_with_mock_hydrology(n_HRU)
    var = land_surface.HRU.var
    var.land_use_type = np.full(n_HRU, GRASSLAND_LIKE, dtype=np.int32)
    var.land_owners = np.full(n_HRU, -1, dtype=np.int32)
    var.soil_layer_height_m = np.tile(
        np.array([0.05, 0.10, 0.15, 0.30, 0.40, 1.00, 2.00], dtype=np.float32)[
            :N_SOIL_LAYERS
        ],
        (n_HRU, 1),
    )
    var.clay_percentage = rng.uniform(5.0, 60.0, (n_HRU, N_SOIL_LAYERS)).astype(
        np.float32
    )
    var.bulk_density_kg_per_dm3 = rng.uniform(1.0, 1.7, (n_HRU, N_SOIL_LAYERS)).astype(
        np.float32
    )
    var.water_content_wilting_point_m = (
        rng.uniform(0.08, 0.15, (n_HRU, N_SOIL_LAYERS)) * var.soil_layer_height_m
    ).astype(np.float32)
    var.water_content_field_capacity_m = (
        rng.uniform(0.25, 0.35, (n_HRU, N_SOIL_LAYERS)) * var.soil_layer_height_m
    ).astype(np.float32)
    var.water_content_m = (
        rng.uniform(0.08, 0.35, (n_HRU, N_SOIL_LAYERS)) * var.soil_layer_height_m
    ).astype(np.float32)
    return land_surface


def _macropore_infiltration_capacity_without_kept_values(
    land_surface: LandSurface,
) -> np.ndarray:
    """The macropore capacity of grassland computed from the soil properties directly.

    Args:
        land_surface: LandSurface from _land_surface_for_macropores.

    Returns:
        Macropore infiltration capacity per HRU (m/s).
    """
    from geb.hydrology.landsurface.water import (
        get_crack_open_fraction,
        get_macropore_conductivity_jarvis,
    )

    var = land_surface.HRU.var
    thickness_m = var.soil_layer_height_m[:, :3]
    return get_macropore_conductivity_jarvis(
        clay_percentage=(var.clay_percentage[:, :3] * thickness_m).sum(axis=1)
        / thickness_m.sum(axis=1),
        bulk_density_kg_per_dm3=(var.bulk_density_kg_per_dm3[:, :3] * thickness_m).sum(
            axis=1
        )
        / thickness_m.sum(axis=1),
        is_arable=var.land_owners != -1,
        crack_open_fraction=get_crack_open_fraction(
            water_content_m=var.water_content_m[:, :3].sum(axis=1),
            water_content_field_capacity_m=var.water_content_field_capacity_m[
                :, :3
            ].sum(axis=1),
            water_content_wilting_point_m=var.water_content_wilting_point_m[:, :3].sum(
                axis=1
            ),
        ),
    ).astype(np.float32)


def test_macropore_infiltration_capacity_keeps_static_topsoil_properties() -> None:
    """The kept topsoil properties give the same capacity, to the bit, also as the soil wets."""
    land_surface = _land_surface_for_macropores(1000)
    capacity = land_surface.get_macropore_infiltration_capacity_m_per_s()
    assert capacity.dtype == np.float32
    assert (capacity > 0.0).all()
    np.testing.assert_array_equal(
        capacity, _macropore_infiltration_capacity_without_kept_values(land_surface)
    )
    kept = land_surface._get_static_topsoil_properties()
    assert land_surface._get_static_topsoil_properties() is kept

    # the water content is not kept: wetter topsoil, closed cracks (in place, as the
    # land surface model updates it)
    land_surface.HRU.var.water_content_m[:, :3] = (
        land_surface.HRU.var.water_content_field_capacity_m[:, :3]
    )
    wet_capacity = land_surface.get_macropore_infiltration_capacity_m_per_s()
    assert land_surface._get_static_topsoil_properties() is kept
    np.testing.assert_array_equal(
        wet_capacity, _macropore_infiltration_capacity_without_kept_values(land_surface)
    )
    assert (wet_capacity <= capacity).all() and (wet_capacity < capacity).any()


@pytest.mark.parametrize(
    "name",
    [
        "soil_layer_height_m",
        "clay_percentage",
        "bulk_density_kg_per_dm3",
        "water_content_field_capacity_m",
        "water_content_wilting_point_m",
    ],
)
def test_static_topsoil_properties_follow_replaced_soil_properties(name: str) -> None:
    """A soil property array replaced by another one is used at the next call."""
    land_surface = _land_surface_for_macropores(1000)
    land_surface.get_macropore_infiltration_capacity_m_per_s()
    kept = land_surface._get_static_topsoil_properties()

    changed = getattr(land_surface.HRU.var, name).copy()
    changed[:, :3] *= np.linspace(0.9, 1.0, 3, dtype=np.float32)
    setattr(land_surface.HRU.var, name, changed)
    capacity = land_surface.get_macropore_infiltration_capacity_m_per_s()
    assert land_surface._get_static_topsoil_properties() is not kept
    np.testing.assert_array_equal(
        capacity, _macropore_infiltration_capacity_without_kept_values(land_surface)
    )


def test_static_topsoil_properties_reset_after_change_in_place() -> None:
    """After a change in place the kept values are stale until they are reset."""
    land_surface = _land_surface_for_macropores(1000)
    before = land_surface.get_macropore_infiltration_capacity_m_per_s()
    land_surface.HRU.var.clay_percentage[:, :3] *= np.float32(0.5)
    land_surface.reset_static_topsoil_properties()
    after = land_surface.get_macropore_infiltration_capacity_m_per_s()
    np.testing.assert_array_equal(
        after, _macropore_infiltration_capacity_without_kept_values(land_surface)
    )
    assert (after != before).any()
