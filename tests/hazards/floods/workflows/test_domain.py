"""Tests for the selection of the subbasins of the domain of inland flood models."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401
import shapely
import xarray as xr

from geb.hazards.floods.workflows.domain import (
    follow_main_river,
    get_coastline,
    get_shared_borders,
    get_upstream_subbasin_ids,
    sample_border_low_point,
    select_domain_subbasin_ids,
)

CRS: str = "EPSG:32615"
SUBBASIN_SIZE_M: float = 1000.0
DEM_RESOLUTION_M: float = 10.0


def make_subbasins() -> gpd.GeoDataFrame:
    """Create a 3 x 3 grid of square subbasins of 1 km.

    The IDs are, from north to south::

        1 2 3
        4 5 6
        7 8 9

    Subbasin 8 is coastal.

    Returns:
        The subbasins, indexed by ID, with an 'is_coastal' column.
    """
    geometries: list[shapely.Polygon] = []
    ids: list[int] = []
    for row in range(3):
        for col in range(3):
            x0: float = col * SUBBASIN_SIZE_M
            y0: float = (2 - row) * SUBBASIN_SIZE_M
            geometries.append(
                shapely.box(x0, y0, x0 + SUBBASIN_SIZE_M, y0 + SUBBASIN_SIZE_M)
            )
            ids.append(row * 3 + col + 1)
    return gpd.GeoDataFrame(
        {"is_coastal": [subbasin_id == 8 for subbasin_id in ids]},
        geometry=geometries,
        index=pd.Index(ids, name="COMID"),
        crs=CRS,
    )


def make_elevation(ridge_elevation_m: float) -> xr.DataArray:
    """Create a flat elevation of 1 m with a ridge on the border y = 2000 m.

    The ridge separates the northern row of subbasins (1, 2, 3) from the rest.

    Args:
        ridge_elevation_m: The elevation of the ridge (meters).

    Returns:
        The elevation (meters).
    """
    x: np.ndarray = np.arange(
        DEM_RESOLUTION_M / 2, 3 * SUBBASIN_SIZE_M, DEM_RESOLUTION_M
    )
    y: np.ndarray = np.arange(
        3 * SUBBASIN_SIZE_M - DEM_RESOLUTION_M / 2, 0, -DEM_RESOLUTION_M
    )
    values: np.ndarray = np.ones((len(y), len(x)), dtype=np.float32)
    values[np.abs(y - 2 * SUBBASIN_SIZE_M) < DEM_RESOLUTION_M, :] = ridge_elevation_m
    elevation: xr.DataArray = xr.DataArray(
        values, coords={"y": y, "x": x}, dims=("y", "x")
    )
    return elevation.rio.write_crs(CRS)


def make_river_water_levels() -> gpd.GeoDataFrame:
    """Create points along a river through subbasins 5 and 6 at a water level of 0 m.

    Returns:
        The river points with their bankfull water level (meters).
    """
    x: np.ndarray = np.arange(1000.0, 3000.0, 50.0)
    return gpd.GeoDataFrame(
        {"water_level_m": np.zeros(len(x))},
        geometry=gpd.points_from_xy(x, np.full(len(x), 1500.0)),
        crs=CRS,
    )


def make_downstream_ids() -> pd.Series:
    """Create the river network: 4 flows into 5 (upstream), 5 flows into 6.

    Subbasin 7 touches subbasin 5 only at a corner.

    Returns:
        The downstream subbasin ID of each subbasin, with -1 for the ocean.
    """
    return pd.Series({1: 2, 2: 3, 3: 6, 4: 5, 5: 6, 6: 9, 7: 8, 8: -1, 9: 8})


def test_select_domain_subbasin_ids() -> None:
    """Test that the domain grows over low borders and stops at high ones.

    Subbasins 1, 2 and 3 are behind a ridge of 20 m and stay out. Subbasin 4 is
    upstream, but borders the domain over flat land, so it is added (as storage).
    Subbasins 8 (coastal) and 9 border the domain over flat land and are added.
    Subbasin 7 is reached through 4 (the domain does not grow from the coastal
    subbasin 8, but it does from 4).
    """
    domain_ids, distance_cut_ids = select_domain_subbasin_ids(
        subbasin_id=5,
        simulated_subbasin_ids=[5, 6],
        subbasins=make_subbasins(),
        downstream_id_by_subbasin=make_downstream_ids(),
        elevation=make_elevation(ridge_elevation_m=20.0),
        river_water_levels=make_river_water_levels(),
        maximum_height_above_river_m=10.0,
    )
    assert domain_ids[:2] == [5, 6]
    assert set(domain_ids) == {4, 5, 6, 7, 8, 9}
    assert distance_cut_ids == []


def test_select_domain_subbasin_ids_low_ridge() -> None:
    """Test that a ridge lower than the maximum height does not stop the domain."""
    domain_ids, _ = select_domain_subbasin_ids(
        subbasin_id=5,
        simulated_subbasin_ids=[5, 6],
        subbasins=make_subbasins(),
        downstream_id_by_subbasin=make_downstream_ids(),
        elevation=make_elevation(ridge_elevation_m=5.0),
        river_water_levels=make_river_water_levels(),
        maximum_height_above_river_m=10.0,
    )
    # 2 and 3 border the domain directly, 1 is reached through 2 (or 4)
    assert set(domain_ids) == {1, 2, 3, 4, 5, 6, 7, 8, 9}


def test_select_domain_subbasin_ids_missing_simulated_subbasin() -> None:
    """Test that a simulated subbasin that is not in the subbasins raises an error."""
    with pytest.raises(ValueError, match="not in the subbasins"):
        select_domain_subbasin_ids(
            subbasin_id=5,
            simulated_subbasin_ids=[5, 42],
            subbasins=make_subbasins(),
            downstream_id_by_subbasin=make_downstream_ids(),
            elevation=make_elevation(ridge_elevation_m=20.0),
            river_water_levels=make_river_water_levels(),
        )


def test_sample_border_low_point() -> None:
    """Test that the low point is the percentile of the elevation along the border."""
    elevation: xr.DataArray = make_elevation(ridge_elevation_m=20.0)
    on_ridge = sample_border_low_point(
        shapely.LineString([(0, 2000), (3000, 2000)]),
        elevation,
        percentile=5.0,
        sample_spacing=30.0,
    )
    on_flat_land = sample_border_low_point(
        shapely.LineString([(1000, 0), (1000, 1990)]),
        elevation,
        percentile=5.0,
        sample_spacing=30.0,
    )
    assert on_ridge is not None and on_ridge[0] == pytest.approx(20.0)
    assert on_flat_land is not None and on_flat_land[0] == pytest.approx(1.0)
    # a point is not a border
    assert (
        sample_border_low_point(
            shapely.Point(1000, 1000), elevation, percentile=5.0, sample_spacing=30.0
        )
        is None
    )


def test_get_coastline() -> None:
    """Test that the coastline is the part of the border that is not shared."""
    subbasins: gpd.GeoDataFrame = make_subbasins()
    coastline: gpd.GeoDataFrame = get_coastline(
        domain_subbasins=subbasins.loc[[5, 6, 8, 9]],
        subbasins=subbasins,
        tolerance=0.01,
    )
    # only the southern border of the coastal subbasin 8 is not shared
    assert coastline.index.tolist() == [8]
    # the coastline is shortened by the tolerance at both ends
    assert coastline.geometry.iloc[0].length == pytest.approx(SUBBASIN_SIZE_M, abs=0.1)
    assert coastline.geometry.iloc[0].bounds == pytest.approx(
        (1000, 0, 2000, 0), abs=0.1
    )


def test_get_coastline_without_coastal_subbasins() -> None:
    """Test that a domain without coastal subbasins has no coastline."""
    subbasins: gpd.GeoDataFrame = make_subbasins()
    coastline: gpd.GeoDataFrame = get_coastline(
        domain_subbasins=subbasins.loc[[5, 6]],
        subbasins=subbasins,
        tolerance=0.01,
    )
    assert coastline.empty


def test_get_coastline_of_subbasins_adjacent_to_the_sea() -> None:
    """Test that subbasins that are not coastal get a coastline where they face the sea.

    The sea is 500 m south of the subbasins, with a strip without subbasins in
    between. Subbasins 7 and 9 are not coastal, but there are no subbasins between
    them and the sea. Subbasins 4 and 5 have subbasins between them and the sea.
    """
    subbasins: gpd.GeoDataFrame = make_subbasins()
    sea_coastline: gpd.GeoDataFrame = gpd.GeoDataFrame(
        geometry=[shapely.LineString([(-5000, -500), (8000, -500)])], crs=CRS
    )
    coastline: gpd.GeoDataFrame = get_coastline(
        domain_subbasins=subbasins.loc[[4, 5, 7, 8, 9]],
        subbasins=subbasins,
        tolerance=0.01,
        sea_coastline=sea_coastline,
    )
    assert coastline.index.tolist() == [7, 8, 9]
    # the southern border faces the sea; the outer western border of subbasin 7
    # is also unshared and can reach the sea without crossing a subbasin
    southern_border: shapely.LineString = shapely.LineString([(0, 0), (1000, 0)])
    assert (
        coastline.geometry.loc[7]
        .buffer(1)
        .covers(shapely.LineString([(1, 0), (999, 0)]))
    )
    assert coastline.geometry.loc[7].distance(southern_border) == pytest.approx(0)

    # the sea is too far away
    far_coastline: gpd.GeoDataFrame = get_coastline(
        domain_subbasins=subbasins.loc[[4, 5, 7, 8, 9]],
        subbasins=subbasins,
        tolerance=0.01,
        sea_coastline=sea_coastline,
        maximum_distance_to_sea_m=400.0,
    )
    assert far_coastline.index.tolist() == [8]


def test_get_coastline_border_behind_missing_subbasin() -> None:
    """Test that a border is closed when another subbasin is between it and the sea.

    Without subbasin 5 there is a gap in the land: the borders of the subbasins around
    the gap are not shared, but subbasin 8 is between the gap and the sea.
    """
    subbasins: gpd.GeoDataFrame = make_subbasins().drop(index=5)
    coastline: gpd.GeoDataFrame = get_coastline(
        domain_subbasins=subbasins.loc[[2]],
        subbasins=subbasins,
        tolerance=0.01,
        sea_coastline=gpd.GeoDataFrame(
            geometry=[shapely.LineString([(-5000, -500), (8000, -500)])], crs=CRS
        ),
    )
    assert coastline.empty


def test_select_domain_subbasin_ids_maximum_distance() -> None:
    """Test that subbasins further than the maximum distance are not added.

    Four subbasins of 1 km in a row on flat land: 1 flows into 2 (both simulated),
    3 touches the domain, 4 is 1 km away from it. Subbasin 4 is returned as a
    subbasin beyond the distance limit, whose border is opened, unless it is in the
    upstream catchment.
    """
    subbasins: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {"is_coastal": [False] * 4},
        geometry=[
            shapely.box(col * SUBBASIN_SIZE_M, 0, (col + 1) * SUBBASIN_SIZE_M, 1000)
            for col in range(4)
        ],
        index=pd.Index([1, 2, 3, 4], name="COMID"),
        crs=CRS,
    )
    downstream_ids: pd.Series = pd.Series({1: 2, 2: 3, 3: 4, 4: -1})
    x: np.ndarray = np.arange(5.0, 4000.0, DEM_RESOLUTION_M)
    y: np.ndarray = np.arange(995.0, 0.0, -DEM_RESOLUTION_M)
    elevation: xr.DataArray = xr.DataArray(
        np.ones((len(y), len(x)), dtype=np.float32),
        coords={"y": y, "x": x},
        dims=("y", "x"),
    ).rio.write_crs(CRS)
    river_x: np.ndarray = np.arange(0.0, 2000.0, 50.0)
    river_water_levels: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {"water_level_m": np.zeros(len(river_x))},
        geometry=gpd.points_from_xy(river_x, np.full(len(river_x), 500.0)),
        crs=CRS,
    )

    def select(
        maximum_distance_m: float | None, downstream_ids: pd.Series
    ) -> tuple[set[int], list[int]]:
        """Select the domain with a maximum distance.

        Args:
            maximum_distance_m: The maximum distance (meters), None for no limit.
            downstream_ids: The downstream subbasin of each subbasin.

        Returns:
            The IDs of the subbasins in the domain, and of the subbasins beyond the
                distance limit whose border is opened.
        """
        domain_ids, distance_cut_ids = select_domain_subbasin_ids(
            subbasin_id=1,
            simulated_subbasin_ids=[1, 2],
            subbasins=subbasins,
            downstream_id_by_subbasin=downstream_ids,
            elevation=elevation,
            river_water_levels=river_water_levels,
            maximum_height_above_river_m=3.0,
            maximum_distance_m=maximum_distance_m,
        )
        return set(domain_ids), distance_cut_ids

    assert select(None, downstream_ids) == ({1, 2, 3, 4}, [])
    assert select(500.0, downstream_ids) == ({1, 2, 3}, [4])
    # when 4 drains into the subbasin, water that spills into it flows back into
    # the model, so its border stays closed
    upstream_ids: pd.Series = pd.Series({1: 2, 2: 3, 3: -1, 4: 1})
    assert select(500.0, upstream_ids) == ({1, 2, 3}, [])


def test_follow_main_river_outflow_downstream_of_domain() -> None:
    """Test that the outflow subbasin is the first main river subbasin outside the domain."""
    downstream_ids: pd.Series = pd.Series({1: 2, 2: 3, 3: 4, 4: 5, 5: -1})
    main_river_ids, outflow_id = follow_main_river(
        downstream_subbasin_id=2,
        domain_subbasin_ids=[1, 2, 3],
        downstream_id_by_subbasin=downstream_ids,
        available_subbasin_ids=pd.Index([1, 2, 3, 4, 5]),
    )
    assert main_river_ids == [2, 3, 4]
    assert outflow_id == 4


def test_follow_main_river_into_sea() -> None:
    """Test that a main river that flows into the sea in the domain has no outflow subbasin."""
    downstream_ids: pd.Series = pd.Series({1: 2, 2: 3, 3: -1})
    main_river_ids, outflow_id = follow_main_river(
        downstream_subbasin_id=2,
        domain_subbasin_ids=[1, 2, 3],
        downstream_id_by_subbasin=downstream_ids,
        available_subbasin_ids=pd.Index([1, 2, 3]),
    )
    assert main_river_ids == [2, 3]
    assert outflow_id is None


def test_follow_main_river_downstream_not_available() -> None:
    """Test that the last main river subbasin in the domain is the outflow subbasin when the next one is not available."""
    downstream_ids: pd.Series = pd.Series({1: 2, 2: 3, 3: 99})
    main_river_ids, outflow_id = follow_main_river(
        downstream_subbasin_id=2,
        domain_subbasin_ids=[1, 2, 3],
        downstream_id_by_subbasin=downstream_ids,
        available_subbasin_ids=pd.Index([1, 2, 3]),
    )
    assert main_river_ids == [2, 3]
    assert outflow_id == 3


def test_follow_main_river_downstream_subbasin_not_in_domain() -> None:
    """Test that a downstream subbasin outside the domain raises an error."""
    with pytest.raises(ValueError, match="not in the domain"):
        follow_main_river(
            downstream_subbasin_id=7,
            domain_subbasin_ids=[1, 2],
            downstream_id_by_subbasin=pd.Series({1: 2, 2: -1}),
            available_subbasin_ids=pd.Index([1, 2, 7]),
        )


def test_get_upstream_subbasin_ids() -> None:
    """Test that the whole upstream catchment is found, but not the side branches downstream."""
    # 1 -> 3, 2 -> 3, 3 -> 5, 4 -> 5 (a side branch of 5), 5 -> 6 -> ocean
    downstream_ids: pd.Series = pd.Series({1: 3, 2: 3, 3: 5, 4: 5, 5: 6, 6: -1})
    assert get_upstream_subbasin_ids(5, downstream_ids) == {1, 2, 3, 4}
    assert get_upstream_subbasin_ids(3, downstream_ids) == {1, 2}
    assert get_upstream_subbasin_ids(1, downstream_ids) == set()


def test_select_domain_subbasin_ids_includes_upstream_catchment() -> None:
    """Test that subbasins further upstream than the direct upstream subbasins are added.

    Making 1 drain into 4, which drains into the subbasin of interest 5, puts 1 in
    the upstream catchment. With a low ridge it is reached through 2 or 4 and is
    added, as water can spill into it.
    """
    downstream_ids: pd.Series = make_downstream_ids()
    downstream_ids[1] = 4
    domain_ids, _ = select_domain_subbasin_ids(
        subbasin_id=5,
        simulated_subbasin_ids=[5, 6],
        subbasins=make_subbasins(),
        downstream_id_by_subbasin=downstream_ids,
        elevation=make_elevation(ridge_elevation_m=5.0),
        river_water_levels=make_river_water_levels(),
        maximum_height_above_river_m=10.0,
    )
    assert set(domain_ids) == {1, 2, 3, 4, 5, 6, 7, 8, 9}


def test_get_shared_borders() -> None:
    """Test that the borders with the neighbours are found, without corners."""
    subbasins: gpd.GeoDataFrame = make_subbasins()
    # domain: 5 and 6; neighbours: 3 (shares a border with 6, a corner with 5) and 8
    borders: gpd.GeoDataFrame = get_shared_borders(
        domain_subbasins=subbasins.loc[[5, 6]],
        neighbours=subbasins.loc[[3, 8]],
        tolerance=0.3,
    )
    assert set(borders.index) == {5, 6}
    # 5 shares its southern border with 8; 6 shares its northern border with 3 and
    # touches 8 only at a corner
    assert borders.at[5, "geometry"].length == pytest.approx(SUBBASIN_SIZE_M, rel=0.01)
    assert borders.at[6, "geometry"].length == pytest.approx(SUBBASIN_SIZE_M, rel=0.01)


def test_get_shared_borders_no_neighbours() -> None:
    """Test that there are no borders without neighbours."""
    subbasins: gpd.GeoDataFrame = make_subbasins()
    borders: gpd.GeoDataFrame = get_shared_borders(
        domain_subbasins=subbasins.loc[[5, 6]],
        neighbours=subbasins.loc[[]],
        tolerance=0.3,
    )
    assert borders.empty
