"""Soil hydraulic and thermal properties of the land surface, set at spinup."""

from pathlib import Path

import numpy as np

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ThreeDArrayFloat32,
    TwoDArrayBool,
    TwoDArrayFloat32,
)
from geb.workflows.io import read_grid

from ..landcovers import (
    FOREST,
    OPEN_WATER,
    SEALED,
)
from .constants import (
    MIN_DRAINABLE_SATURATION,
    N_SOIL_LAYERS,
    N_SOILGRIDS_LAYERS,
    N_STATIC_SOIL_PROPS,
    ORGANIC_MATTER_PER_ORGANIC_CARBON,
    REGOLITH_LAYER_INDEX,
    REGOLITH_LAYER_MIN_THICKNESS_M,
    RHO_MINERAL_KG_PER_M3,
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
    THERMAL_CONDUCTIVITY_ICE_WATT_PER_MKELVIN,
    THERMAL_CONDUCTIVITY_WATER_WATT_PER_MKELVIN,
    WILTING_POINT_PRESSURE_HEAD_M,
)
from .energy import (
    calculate_thermal_conductivity_dry_soil_johansen_watt_per_meter_kelvin,
    calculate_thermal_conductivity_saturated_soil_johansen_watt_per_meter_kelvin,
    calculate_thermal_conductivity_solid_fraction_watt_per_meter_kelvin,
    get_heat_capacity_solid_fraction,
)
from .potential_evapotranspiration import (
    GROWING_SEASON_AVERAGING_DAYS,
)
from .subsurface import LandSurfaceSubsurface
from .water import (
    get_bubbling_pressure_m_positive,
    get_bulk_density_with_organic_matter,
    get_coarse_fragment_factors,
    get_field_capacity_saturation,
    get_pore_size_index_brakensiek,
    get_regolith_coarse_fragments_percentage,
    get_regolith_layer_thickness_m,
    get_slope_soil_depth_factor,
    get_soil_moisture_at_pressure,
    kv_brakensiek,
    thetar_brakensiek,
    thetas_toth,
)


class LandSurfaceSoilProperties(LandSurfaceSubsurface):
    """Soil hydraulic and thermal properties (part of LandSurface)."""

    def setup_soil_properties(self) -> None:
        """Setup soil properties for the land surface module.

        Water contents, saturated conductivity and the solid fraction of each layer
        account for the volumetric coarse fragment (stone) content.

        """

        def load_soil_layers_to_HRU(filepath: Path) -> TwoDArrayFloat32:
            """Memory efficient loading of soil layers directly to HRU size.

            Args:
                filepath: Path to the .zarr file.

            Returns:
                Compressed array of shape (HRUs, layers).

            Raises:
                ValueError: If NaN values are found in the soil layer data.
            """
            output: TwoDArrayFloat32 = np.full(
                (self.HRU.compressed_size, N_SOIL_LAYERS), np.nan, dtype=np.float32
            )

            layers_data = read_grid(filepath, ndim=3, load=False)
            layer_hru: ArrayFloat32 = np.empty(
                self.HRU.compressed_size, dtype=np.float32
            )
            for i in range(N_SOILGRIDS_LAYERS):
                layer_data = layers_data[i]
                assert isinstance(layer_data, np.ndarray)
                if np.isnan(layer_data[~self.HRU.mask]).any():
                    raise ValueError(
                        f"Found NaN values in soil layer data. This likely means that something went wrong with the "
                        f"chunked interpolation of nan values in the build (setup_soil). Advice is to open the submask and "
                        f"soil data file: {filepath}."
                    )
                self.HRU.convert_subgrid_to_HRU_numba(
                    layer_data,
                    self.HRU.var.linear_mapping,
                    layer_hru,
                    nodatavalue=np.nan,
                    method="mean",
                    scaling=self.HRU.scaling,
                )
                output[:, i] = layer_hru
                del layer_data  # free memory immediately after use

            # The regolith layer below the SoilGrids profile has no data of its own;
            # it takes the properties of the deepest SoilGrids layer (100-200 cm).
            output[:, REGOLITH_LAYER_INDEX] = output[:, N_SOILGRIDS_LAYERS - 1]
            return output

        self.HRU.var.soil_layer_height_m = load_soil_layers_to_HRU(
            self.model.files["subgrid"]["soil/soil_layer_height_m"]
        )
        # Regolith layer: weathered rock between the bottom of the SoilGrids profile
        # (2 m) and the depth to bedrock, at most 2 m thick.
        self.HRU.var.soil_layer_height_m[:, REGOLITH_LAYER_INDEX] = (
            get_regolith_layer_thickness_m(self.depth_to_bedrock_m)
        )
        # Thin the subsoil (layers 3 to 5) and the weathered rock below it on slopes,
        # before any quantities are derived from the layer heights: on steep slopes
        # erosion keeps both soil and weathered rock thin above the hard bedrock.
        self.HRU.var.soil_layer_height_m[:, 3:N_SOIL_LAYERS] *= (
            self.get_subsoil_depth_factor()[:, np.newaxis]
        )
        self.HRU.var.soil_layer_height_m[:, REGOLITH_LAYER_INDEX] = np.maximum(
            self.HRU.var.soil_layer_height_m[:, REGOLITH_LAYER_INDEX],
            REGOLITH_LAYER_MIN_THICKNESS_M,
        )
        organic_carbon_percentage = load_soil_layers_to_HRU(
            self.model.files["subgrid"]["soil/soil_organic_carbon_percentage"],
        )
        self.HRU.var.bulk_density_kg_per_dm3 = load_soil_layers_to_HRU(
            self.model.files["subgrid"]["soil/bulk_density_kg_per_dm3"],
        )
        self.HRU.var.silt_percentage = load_soil_layers_to_HRU(
            self.model.files["subgrid"]["soil/silt_percentage"],
        )
        self.HRU.var.clay_percentage = load_soil_layers_to_HRU(
            self.model.files["subgrid"]["soil/clay_percentage"],
        )

        # calculate sand content based on silt and clay content (together they should sum to 100%)
        self.HRU.var.sand_percentage = (
            100 - self.HRU.var.silt_percentage - self.HRU.var.clay_percentage
        )

        # Identify sealed land use
        is_sealed: ArrayBool = self.HRU.var.land_use_type == SEALED

        # The mapped bulk density of the forest topsoil is too high for the mapped
        # organic matter: lower it to what the organic matter implies (Adams, 1973).
        self.HRU.var.bulk_density_kg_per_dm3 = get_bulk_density_with_organic_matter(
            bulk_density_kg_per_dm3=self.HRU.var.bulk_density_kg_per_dm3,
            organic_matter_percentage=organic_carbon_percentage
            * ORGANIC_MATTER_PER_ORGANIC_CARBON,
            is_forest=self.HRU.var.land_use_type == FOREST,
        )

        # Prepare soil properties for pedotransfer functions, accounting for compaction in sealed areas
        # Top 30 cm is considered topsoil for unsealed areas (layers 0, 1, 2)
        is_top_soil: TwoDArrayBool = np.zeros_like(
            self.HRU.var.clay_percentage, dtype=bool
        )
        is_top_soil[:, 0:3] = True
        # For sealed surfaces, top layer lacks topsoil organic/root structure
        is_top_soil[is_sealed, :] = False

        # Compacted top layer (layer 0, 0-5 cm) for sealed surfaces: increase bulk density directly on HRU.var
        self.HRU.var.bulk_density_kg_per_dm3[is_sealed, 0] = np.minimum(
            np.float32(1.85),
            np.maximum(
                np.float32(1.75),
                self.HRU.var.bulk_density_kg_per_dm3[is_sealed, 0] * np.float32(1.3),
            ),
        )

        organic_carbon_pedotransfer: TwoDArrayFloat32 = np.copy(
            organic_carbon_percentage
        )
        # Construction/paving reduces top-layer organic matter
        organic_carbon_pedotransfer[is_sealed, 0] = np.float32(0.1)

        thetas: TwoDArrayFloat32 = thetas_toth(
            organic_carbon_percentage=organic_carbon_pedotransfer,
            bulk_density_kg_per_dm3=self.HRU.var.bulk_density_kg_per_dm3,
            is_top_soil=is_top_soil,
            clay=self.HRU.var.clay_percentage,
            silt=self.HRU.var.silt_percentage,
        )

        thetar: TwoDArrayFloat32 = thetar_brakensiek(
            sand=self.HRU.var.sand_percentage,
            clay=self.HRU.var.clay_percentage,
            thetas=thetas,
        )
        self.HRU.var.bubbling_pressure_m_positive = get_bubbling_pressure_m_positive(
            clay=self.HRU.var.clay_percentage,
            sand=self.HRU.var.sand_percentage,
            thetas=thetas,
        )
        self.HRU.var.lambda_pore_size_distribution = get_pore_size_index_brakensiek(
            sand=self.HRU.var.sand_percentage,
            thetas=thetas,
            clay=self.HRU.var.clay_percentage,
        )

        # wilting point on the retention curve of the flow solver
        thetawp: TwoDArrayFloat32 = get_soil_moisture_at_pressure(
            WILTING_POINT_PRESSURE_HEAD_M,
            self.HRU.var.bubbling_pressure_m_positive,
            thetas,
            thetar,
            self.HRU.var.lambda_pore_size_distribution,
        )

        # Stones hold no water: scale the water contents of the fine earth by the
        # fine-earth fraction. The retention curve shape (bubbling pressure, pore size
        # index) is a property of the fine earth and stays unchanged.
        coarse_fragments_percentage = load_soil_layers_to_HRU(
            self.model.files["subgrid"]["soil/coarse_fragments_percentage"],
        )
        # The layer below the soil profile: weathered rock over rock, the C horizon
        # of the same parent material over sediment, mixed by the sediment share.
        coarse_fragments_percentage[:, REGOLITH_LAYER_INDEX] = (
            get_regolith_coarse_fragments_percentage(
                soilgrids_fragments_percentage=coarse_fragments_percentage[
                    :, REGOLITH_LAYER_INDEX
                ],
                sediment_fraction=self.regolith_sediment_fraction,
            )
        )
        fine_earth_fraction, coarse_fragment_conductivity_factor = (
            get_coarse_fragment_factors(coarse_fragments_percentage)
        )
        # Saturated conductivity of the soil MATRIX (texture only), from the same authors
        # and data as the retention curve (Rawls and Brakensiek): it is the conductivity
        # that the Brooks-Corey curve implies (Kozeny-Carman), so Ks, bubbling pressure
        # and pore-size index are consistent, and the flux-criterion field capacity falls
        # near -33 kPa. Soil structure (macropores) is counted once, in the structure
        # conductivity (Jarvis et al., 2013), not in the matrix.
        self.HRU.var.horizontal_saturated_hydraulic_conductivity_m_per_s = (
            kv_brakensiek(
                thetas=thetas,
                clay=self.HRU.var.clay_percentage,
                sand=self.HRU.var.sand_percentage,
            )
        )
        self.HRU.var.horizontal_saturated_hydraulic_conductivity_m_per_s *= (
            coarse_fragment_conductivity_factor
        )

        self.HRU.var.horizontal_saturated_hydraulic_conductivity_m_per_s *= (
            self.model.config["hydrology"]["landsurface"][
                "saturated_hydraulic_conductivity_multiplier"
            ]
        )  # calibration parameter

        self.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s = (
            self.HRU.var.horizontal_saturated_hydraulic_conductivity_m_per_s
            * np.float32(
                self.model.config["hydrology"]["landsurface"][
                    "vertical_saturated_hydraulic_conductivity_multiplier"
                ]
            )
        )

        # Field capacity: the water content at which the drainage flux has become
        # negligible (Twarakavi et al., 2009)
        thetafc: TwoDArrayFloat32 = thetar + get_field_capacity_saturation(
            saturated_hydraulic_conductivity_m_per_s=self.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s,
            lambda_=self.HRU.var.lambda_pore_size_distribution,
        ) * (thetas - thetar)
        thetafc = np.maximum(
            thetafc, thetawp + MIN_DRAINABLE_SATURATION * (thetas - thetawp)
        ).astype(np.float32)

        thetas = thetas * fine_earth_fraction
        thetar = thetar * fine_earth_fraction
        thetafc = thetafc * fine_earth_fraction
        thetawp = thetawp * fine_earth_fraction

        self.HRU.var.water_content_saturated_m = (
            thetas * self.HRU.var.soil_layer_height_m
        )
        self.HRU.var.water_content_field_capacity_m = (
            thetafc * self.HRU.var.soil_layer_height_m
        )
        self.HRU.var.water_content_wilting_point_m = (
            thetawp * self.HRU.var.soil_layer_height_m
        )
        self.HRU.var.water_content_residual_m = (
            thetar * self.HRU.var.soil_layer_height_m
        )

        assert (self.HRU.var.water_content_residual_m > 0).all()
        assert (
            self.HRU.var.water_content_wilting_point_m
            > self.HRU.var.water_content_residual_m
        ).all()
        assert (
            self.HRU.var.water_content_field_capacity_m
            > self.HRU.var.water_content_wilting_point_m
        ).all()
        assert (
            self.HRU.var.water_content_saturated_m
            > self.HRU.var.water_content_field_capacity_m
        ).all()
        assert (
            self.HRU.var.water_content_saturated_m < self.HRU.var.soil_layer_height_m
        ).all()

        self.HRU.var.water_content_m = np.where(
            self.HRU.var.land_use_type[:, np.newaxis] < OPEN_WATER,
            (
                self.HRU.var.water_content_field_capacity_m
                - self.HRU.var.water_content_wilting_point_m
            )
            * np.float32(0.6)
            + self.HRU.var.water_content_wilting_point_m,
            self.HRU.var.water_content_residual_m,
        )
        # for paddy irrigation flooded paddy fields
        self.HRU.var.topwater_m = self.HRU.full_compressed(0, dtype=np.float32)
        self.HRU.var.daily_reference_evapotranspiration_grass_m = (
            self.HRU.full_compressed(0.003, dtype=np.float32)
        )

        # Conductivity of the fine earth of the weathered-rock layer; the layer itself
        # conducts at most as its rock does (see set_regolith_vertical_conductivity).
        self.HRU.var.regolith_fine_earth_vertical_conductivity_m_per_s = (
            self.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s[
                :, REGOLITH_LAYER_INDEX
            ].copy()
        )

        self.HRU.var.wetting_front_depth_m = np.full_like(self.HRU.var.topwater_m, 0.0)
        self.HRU.var.crust_rain_m = np.full_like(self.HRU.var.topwater_m, 0.0)
        self.HRU.var.macropore_storage_m = np.full_like(self.HRU.var.topwater_m, 0.0)
        self.HRU.var.macropore_contact_time_s = np.full_like(
            self.HRU.var.topwater_m, 0.0
        )
        self.HRU.var.wetting_front_moisture_deficit = np.full_like(
            self.HRU.var.topwater_m, 0.0
        )
        self.HRU.var.wetting_front_suction_head_m = np.full_like(
            self.HRU.var.topwater_m, 0.0
        )
        self.HRU.var.green_ampt_active_layer_idx = np.full_like(
            self.HRU.var.topwater_m, -1, dtype=np.int32
        )

        self.HRU.var.deep_soil_temperature_C = np.zeros(
            self.HRU.var.topwater_m.shape, dtype=np.float32
        )
        # Water table at the start of the previous day; set on the first day.
        self.HRU.var.groundwater_depth_previous_day_m = np.full(
            self.HRU.var.topwater_m.shape, np.nan, dtype=np.float32
        )
        # Daily minimum-temperature index of the last days per grid cell, for the
        # seasonal activity of trees; NaN before the start of the spinup.
        self.grid.var.minimum_temperature_index_record = np.tile(
            self.grid.full_compressed(np.nan, dtype=np.float32),
            (GROWING_SEASON_AVERAGING_DAYS, 1),
        )

        # Heat units of crops since sowing and those expected until harvest; set when
        # a field with a crop is first met (update_crop_heat_units).
        self.HRU.var.crop_heat_units_C_day = np.full(
            self.HRU.var.topwater_m.shape, np.nan, dtype=np.float32
        )
        self.HRU.var.crop_heat_units_at_harvest_C_day = np.full(
            self.HRU.var.topwater_m.shape, np.nan, dtype=np.float32
        )

        # Stones add mineral solids: bulk density of the whole layer (for heat capacity
        # and dry thermal conductivity) is the fine-earth bulk density over the
        # fine-earth volume plus mineral density over the stones.
        layer_bulk_density_kg_per_dm3: TwoDArrayFloat32 = (
            self.HRU.var.bulk_density_kg_per_dm3 * fine_earth_fraction
            + np.float32(RHO_MINERAL_KG_PER_M3 / 1000.0)
            * (np.float32(1.0) - fine_earth_fraction)
        ).astype(np.float32)
        self.HRU.var.solid_heat_capacity_J_per_m2_K = get_heat_capacity_solid_fraction(
            bulk_density_kg_per_dm3=layer_bulk_density_kg_per_dm3,
            layer_thickness_m=self.HRU.var.soil_layer_height_m,
        )

        # Enthalpy is relative to 0 °C, so by initializing it as 0
        # we are assuming that the initial soil temperature is 0 °C and that all water is liquid.
        self.HRU.var.soil_enthalpy_J_per_m2 = np.zeros_like(
            self.HRU.var.soil_layer_height_m, dtype=np.float32
        )

        self.HRU.var.solid_thermal_conductivity_W_per_m_K = (
            calculate_thermal_conductivity_solid_fraction_watt_per_meter_kelvin(
                sand_percentage=self.HRU.var.sand_percentage,
                silt_percentage=self.HRU.var.silt_percentage,
                clay_percentage=self.HRU.var.clay_percentage,
            )
        )

        # Pre-compute saturated and dry thermal conductivities.
        porosity = (
            self.HRU.var.water_content_saturated_m / self.HRU.var.soil_layer_height_m
        )
        self.HRU.var.thermal_conductivity_dry_soil_W_per_m_K = (
            calculate_thermal_conductivity_dry_soil_johansen_watt_per_meter_kelvin(
                layer_bulk_density_kg_per_dm3
            )
        )
        self.HRU.var.thermal_conductivity_saturated_unfrozen_W_per_m_K = calculate_thermal_conductivity_saturated_soil_johansen_watt_per_meter_kelvin(
            self.HRU.var.solid_thermal_conductivity_W_per_m_K,
            porosity,
            THERMAL_CONDUCTIVITY_WATER_WATT_PER_MKELVIN,
        )
        self.HRU.var.thermal_conductivity_saturated_frozen_W_per_m_K = calculate_thermal_conductivity_saturated_soil_johansen_watt_per_meter_kelvin(
            self.HRU.var.solid_thermal_conductivity_W_per_m_K,
            porosity,
            THERMAL_CONDUCTIVITY_ICE_WATT_PER_MKELVIN,
        )

        # soil water depletion fraction, Van Diepen et al., 1988: WOFOST 6.0, p.86, Doorenbos et. al 1978
        # crop groups for formular in van Diepen et al, 1988
        crop_group_forest: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["vegetation/crop_group_number_forest"]
        )
        self.HRU.var.crop_group_number_forest = self.hydrology.to_HRU(
            data=crop_group_forest
        )

        crop_group_number_grassland_like: ArrayFloat32 = self.hydrology.grid.load2d(
            self.model.files["grid"]["vegetation/crop_group_number_grassland_like"]
        )
        self.HRU.var.crop_group_number_grassland_like = self.hydrology.to_HRU(
            data=crop_group_number_grassland_like
        )

        # Pack all 14 static 2D soil properties into a contiguous 3D array
        # to maximize hardware cache locality and eliminate redundant LLVM register descriptors.
        packed_soil_properties: ThreeDArrayFloat32 = np.empty(
            (self.HRU.compressed_size, N_STATIC_SOIL_PROPS, N_SOIL_LAYERS),
            dtype=np.float32,
        )
        packed_soil_properties[:, SOIL_PROP_WATER_CONTENT_RESIDUAL_M, :] = (
            self.HRU.var.water_content_residual_m
        )
        packed_soil_properties[:, SOIL_PROP_WATER_CONTENT_WILTING_POINT_M, :] = (
            self.HRU.var.water_content_wilting_point_m
        )
        packed_soil_properties[:, SOIL_PROP_WATER_CONTENT_FIELD_CAPACITY_M, :] = (
            self.HRU.var.water_content_field_capacity_m
        )
        packed_soil_properties[:, SOIL_PROP_WATER_CONTENT_SATURATED_M, :] = (
            self.HRU.var.water_content_saturated_m
        )
        packed_soil_properties[:, SOIL_PROP_SOLID_HEAT_CAPACITY_J_PER_M2_K, :] = (
            self.HRU.var.solid_heat_capacity_J_per_m2_K
        )
        packed_soil_properties[
            :, SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_UNFROZEN_W_PER_M_K, :
        ] = self.HRU.var.thermal_conductivity_saturated_unfrozen_W_per_m_K
        packed_soil_properties[
            :, SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_FROZEN_W_PER_M_K, :
        ] = self.HRU.var.thermal_conductivity_saturated_frozen_W_per_m_K
        packed_soil_properties[
            :, SOIL_PROP_THERMAL_CONDUCTIVITY_DRY_SOIL_W_PER_M_K, :
        ] = self.HRU.var.thermal_conductivity_dry_soil_W_per_m_K
        packed_soil_properties[:, SOIL_PROP_SAND_PERCENTAGE, :] = (
            self.HRU.var.sand_percentage
        )
        packed_soil_properties[:, SOIL_PROP_SOIL_LAYER_HEIGHT_M, :] = (
            self.HRU.var.soil_layer_height_m
        )
        packed_soil_properties[:, SOIL_PROP_BUBBLING_PRESSURE_M_POSITIVE, :] = (
            self.HRU.var.bubbling_pressure_m_positive
        )
        packed_soil_properties[:, SOIL_PROP_LAMBDA_PORE_SIZE_DISTRIBUTION, :] = (
            self.HRU.var.lambda_pore_size_distribution
        )
        packed_soil_properties[
            :,
            SOIL_PROP_HORIZONTAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
            :,
        ] = self.HRU.var.horizontal_saturated_hydraulic_conductivity_m_per_s
        packed_soil_properties[
            :,
            SOIL_PROP_VERTICAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
            :,
        ] = self.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s
        # Checked here, not in the numba kernels: an assert inside the parallel cell
        # loop of land_surface_model makes numba run that loop serially.
        assert (
            self.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s > 0
        ).all()

        self.HRU.var.packed_soil_properties = packed_soil_properties

        # Point existing HRU variable attributes to slices of the packed array
        # to avoid holding duplicate arrays in memory while preserving downstream access.
        self.HRU.var.water_content_residual_m = self.HRU.var.packed_soil_properties[
            :, SOIL_PROP_WATER_CONTENT_RESIDUAL_M, :
        ]
        self.HRU.var.water_content_wilting_point_m = (
            self.HRU.var.packed_soil_properties[
                :, SOIL_PROP_WATER_CONTENT_WILTING_POINT_M, :
            ]
        )
        self.HRU.var.water_content_field_capacity_m = (
            self.HRU.var.packed_soil_properties[
                :, SOIL_PROP_WATER_CONTENT_FIELD_CAPACITY_M, :
            ]
        )
        self.HRU.var.water_content_saturated_m = self.HRU.var.packed_soil_properties[
            :, SOIL_PROP_WATER_CONTENT_SATURATED_M, :
        ]
        self.HRU.var.solid_heat_capacity_J_per_m2_K = (
            self.HRU.var.packed_soil_properties[
                :, SOIL_PROP_SOLID_HEAT_CAPACITY_J_PER_M2_K, :
            ]
        )
        self.HRU.var.thermal_conductivity_saturated_unfrozen_W_per_m_K = (
            self.HRU.var.packed_soil_properties[
                :, SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_UNFROZEN_W_PER_M_K, :
            ]
        )
        self.HRU.var.thermal_conductivity_saturated_frozen_W_per_m_K = (
            self.HRU.var.packed_soil_properties[
                :, SOIL_PROP_THERMAL_CONDUCTIVITY_SATURATED_FROZEN_W_PER_M_K, :
            ]
        )
        self.HRU.var.thermal_conductivity_dry_soil_W_per_m_K = (
            self.HRU.var.packed_soil_properties[
                :, SOIL_PROP_THERMAL_CONDUCTIVITY_DRY_SOIL_W_PER_M_K, :
            ]
        )
        self.HRU.var.sand_percentage = self.HRU.var.packed_soil_properties[
            :, SOIL_PROP_SAND_PERCENTAGE, :
        ]
        self.HRU.var.soil_layer_height_m = self.HRU.var.packed_soil_properties[
            :, SOIL_PROP_SOIL_LAYER_HEIGHT_M, :
        ]
        self.HRU.var.bubbling_pressure_m_positive = self.HRU.var.packed_soil_properties[
            :, SOIL_PROP_BUBBLING_PRESSURE_M_POSITIVE, :
        ]
        self.HRU.var.lambda_pore_size_distribution = (
            self.HRU.var.packed_soil_properties[
                :, SOIL_PROP_LAMBDA_PORE_SIZE_DISTRIBUTION, :
            ]
        )
        self.HRU.var.horizontal_saturated_hydraulic_conductivity_m_per_s = (
            self.HRU.var.packed_soil_properties[
                :,
                SOIL_PROP_HORIZONTAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
                :,
            ]
        )
        self.HRU.var.vertical_saturated_hydraulic_conductivity_m_per_s = (
            self.HRU.var.packed_soil_properties[
                :,
                SOIL_PROP_VERTICAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
                :,
            ]
        )

    def get_subsoil_depth_factor(self) -> ArrayFloat32:
        """Get the slope-dependent scaling factor for the subsoil layer thickness per HRU.

        The factor is computed from the local slope of each subgrid cell (see
        get_slope_soil_depth_factor) and averaged over the subgrid cells of each HRU,
        because the slope averaged over a grid cell smooths out the valley sides where
        soil and weathered rock are thin.

        This is applied to the soil layer heights when the soil is set up in the
        spinup, so that all derived quantities (water capacities, initial water
        content, heat capacity, enthalpy) are consistent with the scaled profile.
        Runs inherit the scaled profile from the spinup checkpoint, so changing
        ``slope_dependent_soil_depth_factor`` requires a new spinup.

        Returns:
            Scaling factor per HRU (0.1 to 1.0). All ones if the factor is <= 0.

        """
        c_slope = float(
            self.model.config["hydrology"]["landsurface"][
                "slope_dependent_soil_depth_factor"
            ]
        )
        if c_slope <= 0.0:
            return np.ones(self.HRU.var.land_use_type.size, dtype=np.float32)
        subgrid_slope_m_per_m: TwoDArrayFloat32 = read_grid(
            self.model.files["subgrid"]["landsurface/slope_m_per_m"], ndim=2
        ).astype(np.float32)
        subgrid_factor: TwoDArrayFloat32 = get_slope_soil_depth_factor(
            subgrid_slope_m_per_m, c_slope
        )
        del subgrid_slope_m_per_m
        factor: ArrayFloat32 = self.HRU.convert_subgrid_to_HRU(
            subgrid_factor, method="mean"
        ).astype(np.float32)
        return factor
