"""Tests for the flood protection standards of river reaches."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, box

from geb.workflows.flood_protection import (
    NATURAL_PROTECTION_STANDARD_YEARS,
    classify_flood_protection_standards,
    get_flopros_standards_per_reach,
    get_protected_reaches,
)


def test_get_flopros_standards_per_reach() -> None:
    """Reaches without a subbasin get the standard of the regions their river line crosses."""
    # Two FLOPROS regions: x in [0, 1] has 10 years, x in [1, 2] has 50 years
    flopros = gpd.GeoDataFrame(
        {"flood_protection_standard": [10.0, 50.4]},
        geometry=[box(0, 0, 1, 1), box(1, 0, 2, 1)],
        crs=4326,
    )
    rivers = gpd.GeoDataFrame(
        geometry=[
            LineString([(0.1, 0.5), (0.4, 0.5)]),  # 1: subbasin in region 10
            LineString([(0.6, 0.5), (1.4, 0.5)]),  # 2: subbasin spans both regions
            LineString([(1.6, 0.2), (1.8, 0.2)]),  # 3: no subbasin, line in region 50
            LineString([(5.0, 5.0), (6.0, 5.0)]),  # 4: no subbasin, outside FLOPROS
        ],
        index=pd.Index([1, 2, 3, 4], name="COMID"),
        crs=4326,
    )
    subbasins = gpd.GeoDataFrame(
        geometry=[box(0.0, 0.0, 0.5, 1.0), box(0.5, 0.0, 1.5, 1.0)],
        index=pd.Index([1, 2], name="COMID"),
        crs=4326,
    )

    standards = get_flopros_standards_per_reach(
        rivers=rivers, subbasins=subbasins, flopros=flopros
    )

    assert standards.name == "flopros_standard"
    assert standards.index.equals(rivers.index)
    np.testing.assert_array_equal(standards.values, [10.0, 50.0, 50.0, np.nan])


def test_get_flopros_standards_per_reach_rejects_subbasin_without_reach() -> None:
    """A subbasin that is not a river reach is an error."""
    flopros = gpd.GeoDataFrame(
        {"flood_protection_standard": [10.0]}, geometry=[box(0, 0, 1, 1)], crs=4326
    )
    rivers = gpd.GeoDataFrame(
        geometry=[LineString([(0.1, 0.5), (0.4, 0.5)])],
        index=pd.Index([1], name="COMID"),
        crs=4326,
    )
    subbasins = gpd.GeoDataFrame(
        geometry=[box(0, 0, 0.5, 1), box(0.5, 0, 1, 1)],
        index=pd.Index([1, 2], name="COMID"),
        crs=4326,
    )
    with pytest.raises(ValueError, match="river reach"):
        get_flopros_standards_per_reach(
            rivers=rivers, subbasins=subbasins, flopros=flopros
        )


def test_classify_flood_protection_standards() -> None:
    """Built-up reaches of large enough rivers get FLOPROS; large rivers can be protected throughout."""
    reaches = pd.Index([1, 2, 3, 4], name="COMID")
    flopros = pd.Series([100.0, 100.0, 200.0, 50.0], index=reaches)
    # 1: built up, large; 2: built up, small; 3: rural, very large; 4: rural, large
    density = pd.Series([800.0, 800.0, 10.0, 10.0], index=reaches)
    upstream_area = pd.Series([1000.0, 100.0, 40000.0, 1000.0], index=reaches)

    standards = classify_flood_protection_standards(
        flopros_standard_years=flopros,
        building_density_per_km2=density,
        upstream_area_km2=upstream_area,
        minimum_protected_upstream_area_km2=250.0,
        building_density_threshold_per_km2=500.0,
        continuous_protection_upstream_area_km2=None,
    )
    natural = NATURAL_PROTECTION_STANDARD_YEARS
    assert standards.tolist() == [100.0, natural, natural, natural]

    continuous = classify_flood_protection_standards(
        flopros_standard_years=flopros,
        building_density_per_km2=density,
        upstream_area_km2=upstream_area,
        minimum_protected_upstream_area_km2=250.0,
        building_density_threshold_per_km2=500.0,
        continuous_protection_upstream_area_km2=30000.0,
    )
    assert continuous.tolist() == [100.0, natural, 200.0, natural]


def test_classify_flood_protection_standards_rejects_missing_flopros() -> None:
    """A reach without a FLOPROS standard is an error, not a default."""
    reaches = pd.Index([1, 2])
    with pytest.raises(ValueError, match="FLOPROS"):
        classify_flood_protection_standards(
            flopros_standard_years=pd.Series([100.0, float("nan")], index=reaches),
            building_density_per_km2=pd.Series([800.0, 800.0], index=reaches),
            upstream_area_km2=pd.Series([1000.0, 1000.0], index=reaches),
            minimum_protected_upstream_area_km2=250.0,
            building_density_threshold_per_km2=500.0,
            continuous_protection_upstream_area_km2=None,
        )


def test_protected_reach_with_natural_standard_stays_protected() -> None:
    """A built-up reach with a FLOPROS standard of 2 years is flagged as protected."""
    reaches = pd.Index([1, 2], name="COMID")
    flags = get_protected_reaches(
        building_density_per_km2=pd.Series([800.0, 10.0], index=reaches),
        upstream_area_km2=pd.Series([1000.0, 1000.0], index=reaches),
        minimum_protected_upstream_area_km2=250.0,
        building_density_threshold_per_km2=500.0,
        continuous_protection_upstream_area_km2=None,
    )
    assert flags.tolist() == [True, False]
    standards = classify_flood_protection_standards(
        flopros_standard_years=pd.Series([2.0, 2.0], index=reaches),
        building_density_per_km2=pd.Series([800.0, 10.0], index=reaches),
        upstream_area_km2=pd.Series([1000.0, 1000.0], index=reaches),
        minimum_protected_upstream_area_km2=250.0,
        building_density_threshold_per_km2=500.0,
        continuous_protection_upstream_area_km2=None,
    )
    assert standards.tolist() == [2.0, NATURAL_PROTECTION_STANDARD_YEARS]
