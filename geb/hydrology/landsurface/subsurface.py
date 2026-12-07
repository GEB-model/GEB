"""Soil structure, regolith, rock and karst parameters of the land surface."""

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    TwoDArrayFloat32,
)
from geb.workflows.io import read_grid

from ..karst import get_karst_presence
from ..landcovers import (
    FOREST,
    GRASSLAND_LIKE,
    NON_PADDY_IRRIGATED,
    PADDY_IRRIGATED,
    SEALED,
)
from .constants import (
    MACROPOROSITY,
    REGOLITH_LAYER_INDEX,
    REGOLITH_LAYER_MAX_THICKNESS_M,
    SEDIMENT_CELL_MINIMUM_SEDIMENT_FRACTION,
    SOIL_PROP_VERTICAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
    SOILGRIDS_PROFILE_DEPTH_M,
)
from .water import (
    get_macropore_conductivity_jarvis,
    get_regolith_vertical_conductivity,
    get_weathered_rock_conductivity_m_per_s,
)

if TYPE_CHECKING:
    from geb.hydrology.HRUs import Grid, HRUs
    from geb.model import GEBModel, Hydrology


class LandSurfaceSubsurface:
    """Soil structure, regolith, rock and karst parameters (part of LandSurface)."""

    model: GEBModel
    hydrology: Hydrology
    HRU: HRUs
    grid: Grid

    @cached_property
    def karst_fraction_hru(self) -> ArrayFloat32:
        """Karst share of the grid cell of each HRU (0-1). Computed once.

        Returns:
            Karst fraction per HRU (-).
        """
        return self.hydrology.to_HRU(data=self.hydrology.karst.karst_fraction)

    @cached_property
    def _depth_to_bedrock_per_HRU(self) -> tuple[ArrayFloat32, ArrayFloat32]:
        """Depth to bedrock per HRU, read once from the subgrid map (SoilGrids).

        Returns:
            The mean depth to bedrock (m) and the share of the subgrid cells with the
            bedrock within the soil column of the model (the SoilGrids profile plus
            the weathered-rock layer at its maximum thickness, -), per HRU.
        """
        depth_to_bedrock_m: TwoDArrayFloat32 = read_grid(
            self.model.files["subgrid"]["soil/depth_to_bedrock_m"], ndim=2
        ).astype(np.float32)
        mean_depth_m: ArrayFloat32 = self.HRU.convert_subgrid_to_HRU(
            depth_to_bedrock_m, method="mean"
        )
        rock_within_soil_column: ArrayFloat32 = self.HRU.convert_subgrid_to_HRU(
            (
                depth_to_bedrock_m
                <= SOILGRIDS_PROFILE_DEPTH_M + REGOLITH_LAYER_MAX_THICKNESS_M
            ).astype(np.float32),
            method="mean",
        )
        return mean_depth_m, rock_within_soil_column

    @property
    def depth_to_bedrock_m(self) -> ArrayFloat32:
        """Mean depth to bedrock per HRU (m, SoilGrids)."""
        return self._depth_to_bedrock_per_HRU[0]

    @cached_property
    def karst_bypass_fraction(self) -> ArrayFloat32:
        """Share of each HRU on karst where macropore water bypasses the soil into the rock.

        Macropores reach the fissured karst rock only where the rock lies within the soil
        column of the model (the SoilGrids profile plus the weathered-rock layer, at most
        SOILGRIDS_PROFILE_DEPTH_M + REGOLITH_LAYER_MAX_THICKNESS_M = 4 m). Where the depth
        to bedrock (SoilGrids) is larger, the macropores end in soil and weathered
        material and their water stays in the soil. The share is the karst fraction of
        the cell, on land that is not sealed or open water, times the share of the
        HRU's subgrid cells with bedrock within the soil column. Computed once, from
        the land use at the first step: a later change of land use is not followed.

        Returns:
            Karst bypass share per HRU (0-1).
        """
        rock_within_soil_column: ArrayFloat32 = self._depth_to_bedrock_per_HRU[1]
        karst_bypass_fraction: ArrayFloat32 = (
            get_karst_presence(self.karst_fraction_hru, self.HRU.var.land_use_type)
            * rock_within_soil_column
        ).astype(np.float32)
        karst_land = self.karst_fraction_hru > 0.5
        if karst_land.any():
            self.model.logger.info(
                "Karst bypass: mean bypass share on karst land (karst fraction > 0.5) "
                f"{float(karst_bypass_fraction[karst_land].mean()):.2f}"
            )
        return karst_bypass_fraction

    def get_macropore_capacity_m(
        self, macropore_infiltration_capacity_m_per_s: ArrayFloat32
    ) -> ArrayFloat32:
        """Volume of the macropores per unit area, per HRU (m).

        Macroporosity times the depth of the soil structure: the volume share of the
        continuous macropores at the surface (MACROPOROSITY, about 0.2 %, from their
        number and size; see constants)
        declines with depth as the structure does, exp(-z / d), integrated over the
        soil column: MACROPOROSITY d (1 - exp(-D / d)). HRUs without macropores have
        none.

        Args:
            macropore_infiltration_capacity_m_per_s: Macropore infiltration capacity
                per HRU (m/s; see get_macropore_infiltration_capacity_m_per_s), zero
                where there are no macropores.

        Returns:
            Macropore volume per unit area (m), per HRU.
        """
        structural_depth_m: np.float32 = np.float32(
            self.model.config["hydrology"]["landsurface"][
                "interflow_structural_depth_m"
            ]
        )
        column_depth_m: ArrayFloat32 = self.HRU.var.soil_layer_height_m.sum(axis=1)
        capacity_m: ArrayFloat32 = (
            np.float32(MACROPOROSITY)
            * structural_depth_m
            * (np.float32(1.0) - np.exp(-column_depth_m / structural_depth_m))
        ).astype(np.float32)
        return np.where(
            macropore_infiltration_capacity_m_per_s > np.float32(0.0),
            capacity_m,
            np.float32(0.0),
        ).astype(np.float32)

    def get_macropore_infiltration_capacity_m_per_s(self) -> ArrayFloat32:
        """Macropore infiltration capacity per HRU (m/s).

        The saturated conductivity of the macropores of the topsoil, from its clay
        content, bulk density and land use (Jarvis et al., 2013; see
        get_macropore_conductivity_jarvis), with the thickness-weighted mean clay
        content and bulk density of the top 30 cm. Tillage breaks the macropores of
        arable land, which is recognised by its owner (a farmer), also outside the
        growing season. Sealed land, paddy fields and open water have none.

        Returns:
            Macropore infiltration capacity (m/s), per HRU.
        """
        land_use_type = self.HRU.var.land_use_type
        is_cropland = self.HRU.var.land_owners != -1
        topsoil_thickness_m = self.HRU.var.soil_layer_height_m[:, :3]
        topsoil_clay_percentage = (
            self.HRU.var.clay_percentage[:, :3] * topsoil_thickness_m
        ).sum(axis=1) / topsoil_thickness_m.sum(axis=1)
        topsoil_bulk_density_kg_per_dm3 = (
            self.HRU.var.bulk_density_kg_per_dm3[:, :3] * topsoil_thickness_m
        ).sum(axis=1) / topsoil_thickness_m.sum(axis=1)
        # Every farmer-owned land unit counts as arable (LUT2 in Jarvis et al., 2013).
        # Perennial crops (orchards, vineyards) are LUT1 there, without the tillage
        # reduction; this may need to change once perennial crops are distinguished.
        capacity = get_macropore_conductivity_jarvis(
            clay_percentage=topsoil_clay_percentage,
            bulk_density_kg_per_dm3=topsoil_bulk_density_kg_per_dm3,
            is_arable=is_cropland,
        )
        has_macropores = (
            (land_use_type == FOREST)
            | (land_use_type == GRASSLAND_LIKE)
            | ((land_use_type == NON_PADDY_IRRIGATED) & is_cropland)
        )
        return np.where(has_macropores, capacity, np.float32(0.0)).astype(np.float32)

    def get_interflow_structural_conductivity_m_per_s(self) -> ArrayFloat32:
        """Lateral conductivity of the soil structure at the surface per HRU (m/s).

        Root and animal channels, pipes and loose aggregated topsoil carry most of the
        lateral flow on hillslopes; conductivities measured at the hillslope scale are
        one to three orders of magnitude above those of the soil matrix. Forest soils
        have the best developed structure, permanent grassland less, and tillage
        destroys it in cropland, which is recognised by its owner (a farmer), also
        outside the growing season. The unpaved part of sealed land is grass. Open
        water has none.

        Returns:
            Structural lateral conductivity at the surface (m/s), per HRU.
        """
        conductivity_m_per_day: dict[str, float] = self.model.config["hydrology"][
            "landsurface"
        ]["interflow_structural_conductivity_m_per_day"]
        land_use_type = self.HRU.var.land_use_type
        is_cropland = self.HRU.var.land_owners != -1
        conductivity = np.zeros(land_use_type.shape, dtype=np.float32)
        conductivity[land_use_type == FOREST] = conductivity_m_per_day["forest"]
        conductivity[
            ((land_use_type == GRASSLAND_LIKE) & ~is_cropland)
            | (land_use_type == SEALED)
        ] = conductivity_m_per_day["grassland"]
        conductivity[
            (
                (land_use_type == GRASSLAND_LIKE)
                | (land_use_type == NON_PADDY_IRRIGATED)
                | (land_use_type == PADDY_IRRIGATED)
            )
            & is_cropland
        ] = conductivity_m_per_day["cropland"]
        return conductivity / np.float32(86400.0)

    def get_aquifer_conductivity_hru_m_per_s(self) -> ArrayFloat32:
        """Conductivity of the top layer of the groundwater model per HRU (m/s).

        Returns:
            Saturated conductivity per HRU (m/s), positive.
        """
        aquifer_conductivity_m_per_s: ArrayFloat32 = self.hydrology.to_HRU(
            data=(
                self.hydrology.groundwater.hydraulic_conductivity_m_per_day[0]
                / np.float32(86400.0)
            ).astype(np.float32)
        )
        return aquifer_conductivity_m_per_s

    def get_hard_rock_weathered_conductivity_m_per_s(
        self, depth_m: ArrayFloat32
    ) -> tuple[ArrayBool, ArrayFloat32]:
        """Hard-rock HRUs and the conductivity of their weathered rock at a depth.

        In hard rock (the aquifer ends at the weathering front) the material below the
        soil is weathered rock of the local lithology. Its conductivity is that of the
        rock class (GLHYMPS: about the upper 100 m, regional scale; Gleeson et al.,
        2014) scaled to the depth with the depth dependence of rock permeability,
        log k = -1.5 log z + c (Achtziger-Zupancic et al., 2017); the GLHYMPS class
        value lies at about 34 m on that line (see
        get_weathered_rock_conductivity_m_per_s). The depth differs per use: the
        middle of the weathered-rock layer for the conductivity of that layer
        (set_regolith_vertical_conductivity), the base of the soil column for the
        rock the column drains into (rock_intake_conductivity_m_per_s).

        Args:
            depth_m: Depth below the surface per HRU (m).

        Returns:
            True per HRU in hard rock, and the weathered-rock conductivity per HRU at
            depth_m (m/s; finite in hard-rock HRUs).
        """
        is_hard_rock: ArrayBool = self.is_hard_rock
        weathered_rock_m_per_s: ArrayFloat32 = get_weathered_rock_conductivity_m_per_s(
            log10_permeability_m2=self.rock_log10_permeability_m2, depth_m=depth_m
        )
        assert np.isfinite(weathered_rock_m_per_s[is_hard_rock]).all(), (
            "GLHYMPS permeability missing in hard-rock HRUs"
        )
        return is_hard_rock, weathered_rock_m_per_s

    @cached_property
    def is_hard_rock(self) -> ArrayBool:
        """Whether the HRU lies in hard rock (the aquifer ends at the weathering front).

        Returns:
            True per HRU in hard rock, where the build gives a weathering depth.
        """
        return np.isfinite(
            self.hydrology.to_HRU(
                data=self.hydrology.grid.load2d(
                    self.model.files["grid"][
                        "groundwater/weathering_depth_below_stream_m"
                    ]
                ).astype(np.float32)
            )
        )

    @cached_property
    def rock_log10_permeability_m2(self) -> ArrayFloat32:
        """Regional rock permeability per HRU (log10 m2, GLHYMPS).

        Returns:
            log10 of the permeability per HRU (m2).
        """
        return self.hydrology.to_HRU(
            data=self.hydrology.grid.load2d(
                self.model.files["grid"]["groundwater/glhymps_log10_permeability_m2"]
            ).astype(np.float32)
        )

    @cached_property
    def rock_intake_factor(self) -> ArrayFloat32:
        """Conductivity of the rock below the soil column relative to the aquifer, per HRU.

        In hard rock the weathered-rock conductivity at the depth of the column base,
        divided by the aquifer conductivity, at most 1; elsewhere 1. Computed once, at
        the first step of a run (after the soil profile is loaded from the store).

        Returns:
            Factor per HRU (0-1).
        """
        is_hard_rock, weathered_rock_m_per_s = (
            self.get_hard_rock_weathered_conductivity_m_per_s(
                depth_m=self.HRU.var.soil_layer_height_m.sum(axis=1).astype(np.float32)
            )
        )
        return np.where(
            is_hard_rock,
            np.minimum(
                weathered_rock_m_per_s / self.get_aquifer_conductivity_hru_m_per_s(),
                np.float32(1.0),
            ),
            np.float32(1.0),
        ).astype(np.float32)

    @cached_property
    def rock_intake_conductivity_m_per_s(self) -> ArrayFloat32:
        """Conductivity of the rock directly below the soil column per HRU.

        The soil column drains into the rock below its base. In hard rock that is
        weathered rock of the local lithology at the depth of the column base: the rock
        class permeability (GLHYMPS) scaled to that depth (see
        get_hard_rock_weathered_conductivity_m_per_s; the same rule as the regolith
        layer, which takes it at the middle of that layer), at most the aquifer
        conductivity. A column thinned on a slope or by rock within it therefore
        drains into less weathered, more permeable rock near the surface. Elsewhere
        (karst, sedimentary aquifers), and in the karst part of a hard-rock HRU, the
        aquifer conductivity. Computed once, at the first step of a run: its inputs
        (the soil profile, the karst fraction and the aquifer conductivity) do not
        change during a run.

        Returns:
            Saturated conductivity per HRU (m/s).
        """
        # the karst part of the HRU drains into the karst rock (as the regolith above)
        karst_share: ArrayFloat32 = self.karst_fraction_hru
        return (
            self.get_aquifer_conductivity_hru_m_per_s()
            * (karst_share + (np.float32(1.0) - karst_share) * self.rock_intake_factor)
        ).astype(np.float32)

    @cached_property
    def regolith_sediment_fraction(self) -> ArrayFloat32:
        """Share of the layer below the soil profile that is unconsolidated sediment, per HRU.

        Where the substrate is unconsolidated (loess, sand, gravel, alluvium, till), the
        layer below the 2 m soil profile is the C horizon of the same parent material,
        not weathered rock. The share is that of the HRU's cell on the unconsolidated
        classes of GLHYMPS (Gleeson et al., 2014; build method setup_weathered_rock);
        the stone content of that layer is weighted by it (a material property of the
        mix). Loaded once.

        Returns:
            Sediment share per HRU (0-1).

        Raises:
            ValueError: If a model HRU has no known sediment share. The build keeps
                the share unknown (NaN, with a logged count) for cells without any
                GLHYMPS data; such a cell has no information on its substrate, and
                taking it as rock or as sediment would be a guess.
        """
        sediment_fraction: ArrayFloat32 = self.hydrology.to_HRU(
            data=self.hydrology.grid.load2d(
                self.model.files["grid"]["groundwater/unconsolidated_sediment_fraction"]
            ).astype(np.float32)
        )
        n_unknown: int = int((~np.isfinite(sediment_fraction)).sum())
        if n_unknown > 0:
            raise ValueError(
                f"{n_unknown} HRUs have no share of unconsolidated sediment "
                "(groundwater/unconsolidated_sediment_fraction is NaN). The land "
                "surface needs it for the layer below the soil; rerun the build step "
                "setup_weathered_rock, which gives cells without GLHYMPS data (lake or "
                "sea) the share of the nearest cell with data."
            )
        if not bool(np.all((sediment_fraction >= 0.0) & (sediment_fraction <= 1.0))):
            raise ValueError("Unconsolidated sediment fraction must lie in 0-1.")
        return sediment_fraction.astype(np.float32)

    @cached_property
    def structure_reaches_regolith(self) -> ArrayBool:
        """Whether the soil structure continues into the layer below the soil, per HRU.

        Over unconsolidated sediment the burrows, root channels and fissures continue
        into the C horizon of the same parent material; over weathered rock they end
        at the base of the soil. A land unit is one well-mixed water store: a drain
        through the structure weighted by the sediment share acts on the free water of
        the whole unit and over the hours mostly empties it, also over the rock, so
        the cell's dominant substrate decides (SEDIMENT_CELL_MINIMUM_SEDIMENT_FRACTION,
        the same sediment threshold as the hard-rock rule in the build). This keeps
        the one-store limit, all or nothing per cell.

        Returns:
            True per HRU where the cell is mostly on unconsolidated sediment.
        """
        return self.regolith_sediment_fraction >= np.float32(
            SEDIMENT_CELL_MINIMUM_SEDIMENT_FRACTION
        )

    def set_regolith_vertical_conductivity(self) -> None:
        """Set the vertical conductivity of the weathered-rock layer from its rock.

        Karst is a property of the bedrock, so it only changes the weathered-rock layer
        below the soil: the epikarst conducts as the karst rock. Elsewhere the weathered
        rock conducts as its fine earth, but not more than the rock: in hard rock the
        weathered rock of the local lithology at the middle of the layer (see
        get_hard_rock_weathered_conductivity_m_per_s; slate and shale give about 1e-8
        m/s at 3 m, as measured for weathered slate; sandstone, volcanic rock and
        carbonate do not limit the soil), otherwise the top layer of the groundwater
        model. Sealed areas and open water have no karst drainage. Called at the first
        step of every run (spinup and run), as it depends on the groundwater model.
        """
        karst_presence_hru: ArrayFloat32 = get_karst_presence(
            self.karst_fraction_hru, self.HRU.var.land_use_type
        )
        aquifer_conductivity_hru: ArrayFloat32 = (
            self.get_aquifer_conductivity_hru_m_per_s()
        )
        regolith_mid_depth_m: ArrayFloat32 = (
            self.HRU.var.soil_layer_height_m[:, :REGOLITH_LAYER_INDEX].sum(axis=1)
            + np.float32(0.5)
            * self.HRU.var.soil_layer_height_m[:, REGOLITH_LAYER_INDEX]
        ).astype(np.float32)
        is_hard_rock_hru, weathered_rock_conductivity_m_per_s = (
            self.get_hard_rock_weathered_conductivity_m_per_s(
                depth_m=regolith_mid_depth_m
            )
        )
        # The weathered rock replaces the aquifer conductivity, which describes the
        # fissured rock below.
        rock_conductivity_hru: ArrayFloat32 = np.where(
            is_hard_rock_hru,
            weathered_rock_conductivity_m_per_s,
            aquifer_conductivity_hru,
        ).astype(np.float32)
        self.HRU.var.packed_soil_properties[
            :,
            SOIL_PROP_VERTICAL_SATURATED_HYDRAULIC_CONDUCTIVITY_M_PER_S,
            REGOLITH_LAYER_INDEX,
        ] = get_regolith_vertical_conductivity(
            fine_earth_conductivity_m_per_s=self.HRU.var.regolith_fine_earth_vertical_conductivity_m_per_s,
            rock_conductivity_m_per_s=rock_conductivity_hru,
            karst_rock_conductivity_m_per_s=aquifer_conductivity_hru,
            karst_fraction=karst_presence_hru,
        )
