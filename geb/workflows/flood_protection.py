"""Flood protection standards of river reaches, shared by routing, agents and evaluation."""

from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

# Natural reaches (rural valleys, headwaters) have no levees: they hold the bankfull
# discharge, whose return period is 1.0-3.2 years depending on the climate; 2 years
# stands for that.
NATURAL_PROTECTION_STANDARD_YEARS: float = 2.0


def get_flopros_standards_per_reach(
    rivers: gpd.GeoDataFrame,
    subbasins: gpd.GeoDataFrame,
    flopros: gpd.GeoDataFrame,
) -> pd.Series:
    """FLOPROS protection standard of every river reach, in whole years.

    A reach gets the highest standard of the FLOPROS regions that its subbasin
    intersects. Some reaches have no subbasin polygon: when two reaches drain to the
    same outlet cell of the flow direction grid (e.g. small coastal catchments), the
    subbasin of one of them covers the whole area. Those reaches get the highest
    standard of the FLOPROS regions that the river line itself intersects.

    Args:
        rivers: River reaches with line geometries, indexed by COMID.
        subbasins: Subbasin polygons, indexed by COMID. May lack some reaches.
        flopros: FLOPROS regions with a ``flood_protection_standard`` column (years).

    Returns:
        FLOPROS standard per reach (years, rounded to whole years), named
        ``flopros_standard`` and indexed like ``rivers``. Reaches that intersect no
        FLOPROS region with a standard are NaN.

    Raises:
        ValueError: If a subbasin has no river reach.
    """
    if not subbasins.index.isin(rivers.index).all():
        raise ValueError("Every subbasin must belong to a river reach.")
    if flopros.crs != rivers.crs:
        flopros = flopros.to_crs(rivers.crs)
    flopros = flopros[["flood_protection_standard", "geometry"]]

    reaches_without_subbasin: pd.Index = rivers.index.difference(subbasins.index)
    reach_geometries: gpd.GeoDataFrame = pd.concat(
        [
            subbasins[["geometry"]].to_crs(rivers.crs),
            rivers.loc[reaches_without_subbasin, ["geometry"]],
        ]
    )
    reach_geometries.index.name = "COMID"

    # Take the highest standard if a reach intersects multiple FLOPROS regions
    return (
        gpd.sjoin(reach_geometries, flopros, how="left", predicate="intersects")
        .groupby(level=0)["flood_protection_standard"]
        .max()
        .round()
        .reindex(rivers.index)
        .rename("flopros_standard")
    )


def get_protected_reaches(
    building_density_per_km2: pd.Series,
    upstream_area_km2: pd.Series,
    minimum_protected_upstream_area_km2: float,
    building_density_threshold_per_km2: float,
    continuous_protection_upstream_area_km2: float | None,
) -> pd.Series:
    """Whether each river reach is protected by the FLOPROS standard of its region.

    A reach is protected when people live in its floodplain (building density at or
    above the threshold) and it drains at least the minimum protected upstream area.
    Larger rivers can be protected along their whole length: reaches draining at least
    the continuous protection area are protected regardless of the building density
    (e.g. the dikes along the main Rhine). All other reaches are natural.

    The flag is kept apart from the standard itself because a protected reach can have
    the same standard as a natural reach (FLOPROS 2 years); it then still has levees
    where its bankfull flood is more frequent than 2 years.

    Args:
        building_density_per_km2: Buildings per km2 of floodplain per reach.
        upstream_area_km2: Upstream area per reach (km2).
        minimum_protected_upstream_area_km2: Reaches with a smaller upstream area are
            natural (km2).
        building_density_threshold_per_km2: Reaches with a lower floodplain building
            density are natural, unless continuously protected (buildings/km2).
        continuous_protection_upstream_area_km2: Reaches with at least this upstream
            area are protected regardless of the building density (km2); None for no
            continuous protection.

    Returns:
        True for protected reaches, with the index of the inputs.

    Raises:
        ValueError: If the inputs do not cover the same reaches.
    """
    if not building_density_per_km2.index.equals(upstream_area_km2.index):
        raise ValueError("All inputs must be indexed by the same river reaches.")
    is_built_up_or_large_river: pd.Series = (
        building_density_per_km2 >= building_density_threshold_per_km2
    )
    if continuous_protection_upstream_area_km2 is not None:
        is_built_up_or_large_river |= (
            upstream_area_km2 >= continuous_protection_upstream_area_km2
        )
    return (
        (upstream_area_km2 >= minimum_protected_upstream_area_km2)
        & is_built_up_or_large_river
    ).rename("is_protected")


def classify_flood_protection_standards(
    flopros_standard_years: pd.Series,
    building_density_per_km2: pd.Series,
    upstream_area_km2: pd.Series,
    minimum_protected_upstream_area_km2: float,
    building_density_threshold_per_km2: float,
    continuous_protection_upstream_area_km2: float | None,
) -> pd.Series:
    """Flood protection standard of each river reach.

    Protected reaches (see get_protected_reaches) have the FLOPROS standard of their
    region; all other reaches are natural (NATURAL_PROTECTION_STANDARD_YEARS).

    Args:
        flopros_standard_years: FLOPROS protection standard per reach (years).
        building_density_per_km2: Buildings per km2 of floodplain per reach.
        upstream_area_km2: Upstream area per reach (km2).
        minimum_protected_upstream_area_km2: Reaches with a smaller upstream area are
            natural (km2).
        building_density_threshold_per_km2: Reaches with a lower floodplain building
            density are natural, unless continuously protected (buildings/km2).
        continuous_protection_upstream_area_km2: Reaches with at least this upstream
            area are protected regardless of the building density (km2); None for no
            continuous protection.

    Returns:
        Protection standard per reach (years), with the index of the inputs.

    Raises:
        ValueError: If the inputs do not cover the same reaches or a FLOPROS standard
            is missing.
    """
    if not flopros_standard_years.index.equals(building_density_per_km2.index):
        raise ValueError("All inputs must be indexed by the same river reaches.")
    if flopros_standard_years.isna().any():
        raise ValueError("Every river reach needs a FLOPROS protection standard.")
    is_protected: pd.Series = get_protected_reaches(
        building_density_per_km2=building_density_per_km2,
        upstream_area_km2=upstream_area_km2,
        minimum_protected_upstream_area_km2=minimum_protected_upstream_area_km2,
        building_density_threshold_per_km2=building_density_threshold_per_km2,
        continuous_protection_upstream_area_km2=continuous_protection_upstream_area_km2,
    )
    return flopros_standard_years.where(
        is_protected, NATURAL_PROTECTION_STANDARD_YEARS
    ).rename("flood_protection_standard")


def read_flood_protection(
    table_path: Path, flood_protection_config: dict[str, Any]
) -> tuple[pd.Series, pd.Series]:
    """Read the reach data written by the build and classify the reaches.

    Args:
        table_path: Flood protection standards table of the build
            (``setup_flood_protection_standards``), indexed by river reach (COMID).
        flood_protection_config: The ``hydrology.routing.flood_protection`` configuration.

    Returns:
        The protection standard per reach (years) and whether each reach is protected
        (see get_protected_reaches), both indexed by COMID.
    """
    table: pd.DataFrame = pd.read_parquet(table_path)
    settings: dict[str, float | None] = {
        "minimum_protected_upstream_area_km2": flood_protection_config[
            "minimum_protected_upstream_area_km2"
        ],
        "building_density_threshold_per_km2": flood_protection_config[
            "building_density_threshold_per_km2"
        ],
        "continuous_protection_upstream_area_km2": flood_protection_config[
            "continuous_protection_upstream_area_km2"
        ],
    }
    standards: pd.Series = classify_flood_protection_standards(
        flopros_standard_years=table["flopros_standard"],
        building_density_per_km2=table["building_density_per_km2"],
        upstream_area_km2=table["upstream_area_km2"],
        **settings,
    )
    is_protected: pd.Series = get_protected_reaches(
        building_density_per_km2=table["building_density_per_km2"],
        upstream_area_km2=table["upstream_area_km2"],
        **settings,
    )
    return standards, is_protected


def read_flood_protection_standards(
    table_path: Path, flood_protection_config: dict[str, Any]
) -> pd.Series:
    """Read the reach data written by the build and classify the protection standards.

    Args:
        table_path: Flood protection standards table of the build
            (``setup_flood_protection_standards``), indexed by river reach (COMID).
        flood_protection_config: The ``hydrology.routing.flood_protection`` configuration.

    Returns:
        Protection standard per reach (years), indexed by COMID.
    """
    return read_flood_protection(table_path, flood_protection_config)[0]
