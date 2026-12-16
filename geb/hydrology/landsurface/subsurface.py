"""Soil structure, regolith, rock and karst parameters of the land surface."""

from functools import cached_property
from typing import TYPE_CHECKING, NamedTuple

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
    SEALED_PAVED_FRACTION,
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
    GLHYMPS_REFERENCE_DEPTH_M,
    get_crack_open_fraction,
    get_macropore_conductivity_jarvis,
    get_regolith_vertical_conductivity,
    get_weathered_rock_conductivity_m_per_s,
)

# Field drains (get_field_drain_spacing_m): cropland where at least half the soil
# is poorly or very poorly drained (HWSD v2) and the slope is at most 8 %:
# of 16000 points in fields with visible tile drains (aerial imagery, ten US
# states, mostly fallow fields; a sample, not the full distribution), 99 % lie on
# slopes up to 8.76 % (30 m SRTM; Valayamkunnath et al., 2020, Sci. Data 7, 257).
# Spacing 20 m.
DRAINED_LAND_MINIMUM_POORLY_DRAINED_SHARE: float = 0.5
DRAINED_LAND_MAXIMUM_SLOPE_M_PER_M: float = 0.08
FIELD_DRAIN_SPACING_M: float = 20.0

# GLHYMPS 1.0 (Gleeson et al., 2014, Table 1) gives fine-grained siliciclastic
# sedimentary rock (clay, mudstone, shale) log10 k = -16.5 (k in m2); the next classes
# are siliciclastic sedimentary rock not divided by grain size (-15.2) and
# crystalline rock (-14.1). Rock at or below this value counts as fine grained.
FINE_GRAINED_ROCK_MAXIMUM_LOG10_PERMEABILITY_M2: float = -16.0


def get_field_drain_spacing_m(
    is_cropland: ArrayBool,
    poorly_drained_share: ArrayFloat32,
    slope_m_per_m: ArrayFloat32,
) -> ArrayFloat32:
    """Spacing of field drains (m); 0 where the land is not drained.

    Farmers drain cropland whose soil is waterlogged for much of the year and that is
    too flat to shed the water sideways: in England and Wales most drainage is on
    arable land with clay subsoils (Robinson and Armstrong, 1988), in the US on poorly
    drained flat cropland (Valayamkunnath et al., 2020). Without a map of drained
    land, cropland where most of the soil is poorly or very poorly drained
    (DRAINED_LAND_MINIMUM_POORLY_DRAINED_SHARE) and the slope is at most
    DRAINED_LAND_MAXIMUM_SLOPE_M_PER_M (above which hardly any land is drained) is
    taken as drained, with FIELD_DRAIN_SPACING_M between the drains.

    Args:
        is_cropland: Whether the land is farmed.
        poorly_drained_share: Share of poorly or very poorly drained soil (-, 0-1).
        slope_m_per_m: Slope of the land (m/m).

    Returns:
        Drain spacing (m).
    """
    is_drained = (
        is_cropland
        & (
            poorly_drained_share
            >= np.float32(DRAINED_LAND_MINIMUM_POORLY_DRAINED_SHARE)
        )
        & (slope_m_per_m <= np.float32(DRAINED_LAND_MAXIMUM_SLOPE_M_PER_M))
    )
    return np.where(
        is_drained, np.float32(FIELD_DRAIN_SPACING_M), np.float32(0.0)
    ).astype(np.float32)


if TYPE_CHECKING:
    from geb.hydrology.HRUs import Grid, HRUs
    from geb.model import GEBModel, Hydrology


class StaticTopsoilProperties(NamedTuple):
    """Properties of the top 30 cm of the soil (three layers) that do not change, per HRU."""

    clay_percentage: ArrayFloat32  # thickness-weighted mean (%)
    bulk_density_kg_per_dm3: ArrayFloat32  # thickness-weighted mean (kg/dm3)
    water_content_field_capacity_m: ArrayFloat32  # sum of the layers (m)
    water_content_wilting_point_m: ArrayFloat32  # sum of the layers (m)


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
        none; on sealed land only the unpaved part has them.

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
        capacity_m = np.where(
            self.HRU.var.land_use_type == SEALED,
            capacity_m * np.float32(1.0 - SEALED_PAVED_FRACTION),
            capacity_m,
        )
        return np.where(
            macropore_infiltration_capacity_m_per_s > np.float32(0.0),
            capacity_m,
            np.float32(0.0),
        ).astype(np.float32)

    def _get_static_topsoil_properties(self) -> StaticTopsoilProperties:
        """Properties of the top 30 cm that do not change in time, per HRU.

        Computed when first asked for and kept. The soil properties they derive from
        are set in setup_soil_properties (spinup) or loaded from the spinup (run),
        as new arrays in both cases; the values are computed again whenever one of
        these arrays has been replaced by another. Code that changes one of them in
        place must call reset_static_topsoil_properties.

        Returns:
            The thickness-weighted mean clay content and bulk density, and the water
            content at field capacity and at wilting point, of the top three layers.
        """
        sources: tuple[TwoDArrayFloat32, ...] = (
            self.HRU.var.soil_layer_height_m,
            self.HRU.var.clay_percentage,
            self.HRU.var.bulk_density_kg_per_dm3,
            self.HRU.var.water_content_field_capacity_m,
            self.HRU.var.water_content_wilting_point_m,
        )
        cached: tuple[tuple[TwoDArrayFloat32, ...], StaticTopsoilProperties] | None = (
            getattr(self, "_static_topsoil_properties", None)
        )
        if cached is not None and all(
            current is used for current, used in zip(sources, cached[0], strict=True)
        ):
            return cached[1]
        (
            soil_layer_height_m,
            clay_percentage,
            bulk_density_kg_per_dm3,
            water_content_field_capacity_m,
            water_content_wilting_point_m,
        ) = sources
        topsoil_thickness_m = soil_layer_height_m[:, :3]
        topsoil_properties = StaticTopsoilProperties(
            clay_percentage=(clay_percentage[:, :3] * topsoil_thickness_m).sum(axis=1)
            / topsoil_thickness_m.sum(axis=1),
            bulk_density_kg_per_dm3=(
                bulk_density_kg_per_dm3[:, :3] * topsoil_thickness_m
            ).sum(axis=1)
            / topsoil_thickness_m.sum(axis=1),
            water_content_field_capacity_m=water_content_field_capacity_m[:, :3].sum(
                axis=1
            ),
            water_content_wilting_point_m=water_content_wilting_point_m[:, :3].sum(
                axis=1
            ),
        )
        self._static_topsoil_properties: (
            tuple[tuple[TwoDArrayFloat32, ...], StaticTopsoilProperties] | None
        ) = (sources, topsoil_properties)
        return topsoil_properties

    def reset_static_topsoil_properties(self) -> None:
        """Forget the kept topsoil properties, so that they are computed again."""
        self._static_topsoil_properties = None

    def get_macropore_infiltration_capacity_m_per_s(self) -> ArrayFloat32:
        """Macropore infiltration capacity per HRU (m/s).

        The saturated conductivity of the macropores of the topsoil, from its clay
        content, bulk density and land use (Jarvis et al., 2013; see
        get_macropore_conductivity_jarvis), with the thickness-weighted mean clay
        content and bulk density of the top 30 cm. Tillage breaks the macropores of
        arable land, which is recognised by its owner (a farmer), also outside the
        growing season. The shrinkage cracks of clay close as the topsoil wets up
        (see get_crack_open_fraction). On sealed land the unpaved part (gardens,
        verges, parks) has the macropores of grassland, so the capacity per unit HRU
        area is scaled by its share. Paddy fields and open water have none.

        Returns:
            Macropore infiltration capacity (m/s), per HRU.
        """
        land_use_type = self.HRU.var.land_use_type
        is_cropland = self.HRU.var.land_owners != -1
        topsoil: StaticTopsoilProperties = self._get_static_topsoil_properties()
        # Every farmer-owned land unit counts as arable (LUT2 in Jarvis et al., 2013).
        # Perennial crops (orchards, vineyards) are LUT1 there, without the tillage
        # reduction; this may need to change once perennial crops are distinguished.
        # Shrinkage cracks open as the topsoil dries (start of the day).
        water_content_m: TwoDArrayFloat32 = self.HRU.var.water_content_m
        crack_open_fraction = get_crack_open_fraction(
            # the sum of the three topsoil layers, in the order of .sum(axis=1)
            water_content_m=water_content_m[:, 0]
            + water_content_m[:, 1]
            + water_content_m[:, 2],
            water_content_field_capacity_m=topsoil.water_content_field_capacity_m,
            water_content_wilting_point_m=topsoil.water_content_wilting_point_m,
        )
        capacity = get_macropore_conductivity_jarvis(
            clay_percentage=topsoil.clay_percentage,
            bulk_density_kg_per_dm3=topsoil.bulk_density_kg_per_dm3,
            is_arable=is_cropland,
            crack_open_fraction=crack_open_fraction,
        )
        # Sealed land: the soil of its unpaved part (gardens, verges, parks) has the
        # macropores of grassland; rain on the paved part runs off before it reaches
        # them.
        has_macropores = (
            (land_use_type == FOREST)
            | (land_use_type == GRASSLAND_LIKE)
            | (land_use_type == SEALED)
            | ((land_use_type == NON_PADDY_IRRIGATED) & is_cropland)
        )
        capacity = np.where(
            land_use_type == SEALED,
            capacity * np.float32(1.0 - SEALED_PAVED_FRACTION),
            capacity,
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

    def get_rock_conductivity_below_soil_m_per_s(
        self, depth_m: ArrayFloat32
    ) -> ArrayFloat32:
        """Conductivity of the rock just below the soil at a depth, per HRU (m/s).

        Hard rock: the weathered rock of its lithology. Elsewhere the aquifer, except
        where the soil lies on consolidated rock (a shale over the aquifer passes far
        less water than the aquifer). That share of the cell takes the weathered rock
        of its GLHYMPS class, at most the aquifer; the sediment share takes the
        aquifer. The two lie side by side: area-weighted mean.

        Args:
            depth_m: Depth below the surface per HRU (m).

        Returns:
            Saturated conductivity per HRU (m/s).
        """
        aquifer_m_per_s: ArrayFloat32 = self.get_aquifer_conductivity_hru_m_per_s()
        # Conductivity of rock should fall with depth
        is_hard_rock, weathered_rock_m_per_s = (
            self.get_hard_rock_weathered_conductivity_m_per_s(depth_m=depth_m)
        )
        class_rock_m_per_s: ArrayFloat32 = get_weathered_rock_conductivity_m_per_s(
            log10_permeability_m2=self.rock_log10_permeability_m2,
            depth_m=np.full_like(depth_m, GLHYMPS_REFERENCE_DEPTH_M),
        )
        is_fine_grained: ArrayBool = self.rock_log10_permeability_m2 <= np.float32(
            FINE_GRAINED_ROCK_MAXIMUM_LOG10_PERMEABILITY_M2
        )
        rock_m_per_s: ArrayFloat32 = np.where(
            is_fine_grained, class_rock_m_per_s, weathered_rock_m_per_s
        ).astype(np.float32)
        # cells without GLHYMPS data (no rock permeability) take the aquifer
        consolidated_m_per_s: ArrayFloat32 = np.where(
            np.isfinite(rock_m_per_s),
            np.minimum(rock_m_per_s, aquifer_m_per_s),
            aquifer_m_per_s,
        ).astype(np.float32)
        sediment_share: ArrayFloat32 = self.regolith_sediment_fraction
        sedimentary_m_per_s: ArrayFloat32 = (
            sediment_share * aquifer_m_per_s
            + (np.float32(1.0) - sediment_share) * consolidated_m_per_s
        ).astype(np.float32)
        return np.where(
            is_hard_rock, weathered_rock_m_per_s, sedimentary_m_per_s
        ).astype(np.float32)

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

        The conductivity of the rock below the column base (see
        get_rock_conductivity_below_soil_m_per_s) divided by the aquifer conductivity,
        at most 1. Computed once, at the first step of a run (after the soil profile is
        loaded from the store).

        Returns:
            Factor per HRU (0-1).
        """
        rock_m_per_s: ArrayFloat32 = self.get_rock_conductivity_below_soil_m_per_s(
            depth_m=self.HRU.var.soil_layer_height_m.sum(axis=1).astype(np.float32)
        )
        return np.minimum(
            rock_m_per_s / self.get_aquifer_conductivity_hru_m_per_s(),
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
    def poorly_drained_share(self) -> ArrayFloat32:
        """Share of poorly or very poorly drained soil per HRU (-, 0-1).

        Returns:
            The mean over the subgrid cells of each HRU.
        """
        return self.HRU.convert_subgrid_to_HRU(
            read_grid(
                self.model.files["subgrid"]["soil/poorly_drained_share"], ndim=2
            ).astype(np.float32),
            method="mean",
        ).astype(np.float32)

    def get_drain_spacing_m(self) -> ArrayFloat32:
        """Spacing of field drains per HRU (m); 0 where the land is not drained.

        Evaluated each step, because land can stop being farmed during a run.

        Returns:
            Drain spacing per HRU (m).
        """
        return get_field_drain_spacing_m(
            is_cropland=self.HRU.var.land_owners != -1,
            poorly_drained_share=self.poorly_drained_share,
            slope_m_per_m=self.HRU.var.slope_m_per_m,
        )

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
        carbonate do not limit the soil); over a sedimentary aquifer the consolidated
        rock the soil lies on, at most the top layer of the groundwater model (see
        get_rock_conductivity_below_soil_m_per_s). Sealed areas and open water have no
        karst drainage. Called at the first step of every run (spinup and run), as it
        depends on the groundwater model.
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
        # The weathered rock replaces the aquifer conductivity, which describes the
        # fissured rock or the aquifer below.
        rock_conductivity_hru: ArrayFloat32 = (
            self.get_rock_conductivity_below_soil_m_per_s(depth_m=regolith_mid_depth_m)
        )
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
