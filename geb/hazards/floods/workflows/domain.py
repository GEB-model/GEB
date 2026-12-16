"""Workflow to select the subbasins that span the domain of an inland flood model."""

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
import xarray as xr
from shapely.geometry.base import BaseGeometry

METERS_PER_DEGREE: float = 111_320.0


def sample_border_low_point(
    border: BaseGeometry,
    elevation: xr.DataArray,
    percentile: float,
    sample_spacing: float,
) -> tuple[float, shapely.Point] | None:
    """Find the low point of a border, where water would spill over first.

    The border is sampled at regular distances. A low percentile is used rather
    than the minimum, so that single erroneous DEM pixels do not decide the result.

    Args:
        border: The border, as a (multi)line, in the CRS of the elevation.
        elevation: The elevation (meters) with x and y coordinates.
        percentile: The percentile of the elevation along the border that is the
            low point (0-100).
        sample_spacing: Distance between the samples along the border, in the units
            of the CRS of the elevation.

    Returns:
        The elevation of the low point (meters) and its location, or None if the
            border has no length or no valid elevation.
    """
    lines: list[BaseGeometry] = [
        line
        for line in getattr(border, "geoms", [border])
        if line.geom_type in ("LineString", "LinearRing") and line.length > 0
    ]
    if not lines:
        return None

    points: list[shapely.Point] = []
    for line in lines:
        distances: np.ndarray = np.append(
            np.arange(0.0, line.length, sample_spacing), line.length
        )
        points.extend(shapely.line_interpolate_point(line, distances).tolist())

    x: np.ndarray = np.array([point.x for point in points])
    y: np.ndarray = np.array([point.y for point in points])
    x_coords: np.ndarray = elevation[elevation.rio.x_dim].values
    y_coords: np.ndarray = elevation[elevation.rio.y_dim].values
    is_inside: np.ndarray = (
        (x >= x_coords.min())
        & (x <= x_coords.max())
        & (y >= y_coords.min())
        & (y <= y_coords.max())
    )
    if not is_inside.any():
        return None

    values: np.ndarray = np.full(len(points), np.nan, dtype=np.float64)
    values[is_inside] = np.asarray(
        elevation.sel(
            {
                elevation.rio.x_dim: xr.DataArray(x[is_inside], dims="point"),
                elevation.rio.y_dim: xr.DataArray(y[is_inside], dims="point"),
            },
            method="nearest",
        ).values,
        dtype=np.float64,
    )
    if np.isnan(values).all():
        return None

    low_elevation_m: float = float(np.nanpercentile(values, percentile))
    low_index: int = int(np.nanargmin(np.abs(values - low_elevation_m)))
    return low_elevation_m, points[low_index]


def get_upstream_subbasin_ids(
    subbasin_id: int, downstream_id_by_subbasin: pd.Series
) -> set[int]:
    """Get all subbasins upstream of a subbasin: its whole upstream catchment.

    Args:
        subbasin_id: ID of the subbasin.
        downstream_id_by_subbasin: The ID of the downstream subbasin of each subbasin
            (indexed by subbasin ID), with -1 for subbasins that flow into the ocean.

    Returns:
        IDs of all subbasins that drain (directly or through other subbasins) into
            the subbasin, without the subbasin itself.
    """
    upstream_ids_by_subbasin: dict[int, list[int]] = {}
    for upstream_id, downstream_id in downstream_id_by_subbasin.items():
        upstream_ids_by_subbasin.setdefault(int(downstream_id), []).append(
            int(upstream_id)  # ty:ignore[invalid-argument-type]
        )

    upstream_ids: set[int] = set()
    to_visit: list[int] = list(upstream_ids_by_subbasin.get(int(subbasin_id), []))
    while to_visit:
        current_id: int = to_visit.pop()
        if current_id in upstream_ids or current_id == subbasin_id:
            continue
        upstream_ids.add(current_id)
        to_visit.extend(upstream_ids_by_subbasin.get(current_id, []))
    return upstream_ids


def select_domain_subbasin_ids(
    subbasin_id: int,
    simulated_subbasin_ids: list[int],
    subbasins: gpd.GeoDataFrame,
    downstream_id_by_subbasin: pd.Series,
    elevation: xr.DataArray,
    river_water_levels: gpd.GeoDataFrame,
    maximum_height_above_river_m: float = 3.0,
    maximum_distance_m: float | None = None,
    border_percentile: float = 5.0,
    sample_spacing_m: float = 30.0,
) -> list[int]:
    """Select the subbasins that span the domain of the flood model of a subbasin.

    The domain starts with the simulated subbasins (the subbasin and its downstream
    subbasin) and grows with the subbasins that touch it and whose border with the
    domain is low enough for water to spill over: the low point of the border may be
    at most `maximum_height_above_river_m` above the bankfull water level of the
    nearest point of the simulated rivers. This repeats until no subbasin is added.
    Optionally, only subbasins within `maximum_distance_m` of the simulated
    subbasins are added.

    The subbasins upstream of the subbasin (its whole upstream catchment) are never
    added, as their discharge enters the model through the inflow of the subbasin.
    Coastal subbasins
    are added, but the domain does not grow further from them: water that reaches
    them flows into the sea.

    Args:
        subbasin_id: ID of the subbasin of interest.
        simulated_subbasin_ids: IDs of the simulated subbasins, which are always part
            of the domain.
        subbasins: All subbasins that can be part of the domain, indexed by ID, with
            an 'is_coastal' column. Must be in the CRS of the elevation.
        downstream_id_by_subbasin: The ID of the downstream subbasin of each subbasin
            (indexed by subbasin ID), with -1 for subbasins that flow into the ocean.
        elevation: The elevation (meters), in the CRS of the subbasins.
        river_water_levels: Points along the simulated rivers with their bankfull
            water level (meters) in a 'water_level_m' column, in the CRS of the
            subbasins.
        maximum_height_above_river_m: The maximum height of the low point of the
            border above the bankfull water level of the river (meters).
        maximum_distance_m: The maximum distance between the simulated subbasins and
            the nearest point of an added subbasin (meters). None: no limit.
        border_percentile: The percentile of the elevation along the border that is
            its low point (0-100).
        sample_spacing_m: Distance between the elevation samples along the border
            (meters).

    Returns:
        IDs of the subbasins in the domain: the simulated subbasins first, then the
            added subbasins in the order in which they were added.

    Raises:
        ValueError: If a simulated subbasin is not in the subbasins.
    """
    missing_ids: list[int] = [
        simulated_id
        for simulated_id in simulated_subbasin_ids
        if simulated_id not in subbasins.index
    ]
    if missing_ids:
        raise ValueError(f"Simulated subbasins {missing_ids} are not in the subbasins.")

    domain_ids: list[int] = [
        int(simulated_id) for simulated_id in simulated_subbasin_ids
    ]
    if river_water_levels.empty:
        return domain_ids

    upstream_ids: set[int] = get_upstream_subbasin_ids(
        subbasin_id, downstream_id_by_subbasin
    )
    is_coastal: pd.Series = subbasins["is_coastal"].astype(bool)

    sample_spacing: float = (
        sample_spacing_m / METERS_PER_DEGREE
        if subbasins.crs is not None and subbasins.crs.is_geographic
        else sample_spacing_m
    )
    # tolerance to find the shared part of borders of adjacent polygons
    tolerance: float = sample_spacing / 100.0

    # distance of each subbasin to the simulated subbasins, in meters
    projected_subbasins: gpd.GeoDataFrame = (
        subbasins.to_crs(subbasins.estimate_utm_crs())
        if subbasins.crs is not None and subbasins.crs.is_geographic
        else subbasins
    )
    distance_to_simulated_m: pd.Series = projected_subbasins.distance(
        shapely.union_all(projected_subbasins.loc[domain_ids].geometry.values)
    )

    river_tree: shapely.STRtree = shapely.STRtree(river_water_levels.geometry.values)
    water_level_m: np.ndarray = river_water_levels["water_level_m"].to_numpy(
        dtype=np.float64
    )

    # the domain grows from the simulated subbasins and the added inland subbasins
    growing_ids: list[int] = list(domain_ids)
    while True:
        growing_area: BaseGeometry = shapely.union_all(
            subbasins.loc[growing_ids].geometry.values
        )
        growing_border: BaseGeometry = growing_area.boundary.buffer(tolerance)

        candidate_positions: np.ndarray = subbasins.sindex.query(
            growing_area, predicate="intersects"
        )
        candidate_ids: list[int] = [
            int(candidate_id)
            for candidate_id in subbasins.index[candidate_positions]
            if candidate_id not in domain_ids
            and candidate_id not in upstream_ids
            and candidate_id != subbasin_id
            and (
                maximum_distance_m is None
                or distance_to_simulated_m.loc[candidate_id] <= maximum_distance_m
            )
        ]

        added_ids: list[int] = []
        for candidate_id in candidate_ids:
            border: BaseGeometry = subbasins.at[
                candidate_id, "geometry"
            ].boundary.intersection(growing_border)
            # Subbasins that only touch the domain at a corner have a border of about
            # the tolerance: no water spills over a corner.
            if border.length < sample_spacing:
                continue
            low_point: tuple[float, shapely.Point] | None = sample_border_low_point(
                border=border,
                elevation=elevation,
                percentile=border_percentile,
                sample_spacing=sample_spacing,
            )
            if low_point is None:
                continue
            low_elevation_m, low_location = low_point
            nearest_river_point: int | None = river_tree.nearest(low_location)
            assert nearest_river_point is not None  # the tree is not empty
            height_above_river_m: float = (
                low_elevation_m - water_level_m[nearest_river_point]
            )
            if height_above_river_m <= maximum_height_above_river_m:
                added_ids.append(candidate_id)

        if not added_ids:
            return domain_ids
        domain_ids.extend(added_ids)
        growing_ids.extend(
            added_id for added_id in added_ids if not is_coastal.loc[added_id]
        )


def get_coastline(
    domain_subbasins: gpd.GeoDataFrame,
    subbasins: gpd.GeoDataFrame,
    tolerance: float,
) -> gpd.GeoDataFrame:
    """Get the coastline of the coastal subbasins in the domain.

    The coastline of a coastal subbasin is the part of its border that it does not
    share with any other subbasin.

    Args:
        domain_subbasins: The subbasins in the domain, with an 'is_coastal' column.
        subbasins: All subbasins (the land), in the CRS of the domain subbasins.
        tolerance: Distance within which borders are considered shared, in the units
            of the CRS of the subbasins.

    Returns:
        The coastline as lines, one row per coastal subbasin with a coastline,
            indexed by subbasin ID. Empty if there are no coastal subbasins.
    """
    coastal_subbasins: gpd.GeoDataFrame = domain_subbasins[
        domain_subbasins["is_coastal"].astype(bool)
    ]
    coastlines: dict[int, BaseGeometry] = {}
    coastal_id: int
    coastal_geometry: BaseGeometry
    for coastal_id, coastal_geometry in zip(
        coastal_subbasins.index.astype(int).tolist(),
        coastal_subbasins.geometry.values,
    ):
        neighbour_positions: np.ndarray = subbasins.sindex.query(
            coastal_geometry, predicate="intersects"
        )
        neighbours: gpd.GeoSeries = subbasins.geometry.iloc[neighbour_positions]
        neighbours = neighbours[neighbours.index != coastal_id]
        coastline: BaseGeometry = coastal_geometry.boundary
        if not neighbours.empty:
            coastline = coastline.difference(
                shapely.union_all(neighbours.values).buffer(tolerance)
            )
        if not coastline.is_empty and coastline.length > 0:
            coastlines[coastal_id] = coastline

    return gpd.GeoDataFrame(
        geometry=list(coastlines.values()),
        index=pd.Index(list(coastlines.keys()), name=subbasins.index.name),
        crs=subbasins.crs,
    )


def follow_main_river(
    downstream_subbasin_id: int,
    domain_subbasin_ids: list[int],
    downstream_id_by_subbasin: pd.Series,
    available_subbasin_ids: pd.Index,
) -> tuple[list[int], int | None]:
    """Follow the main river from the downstream subbasin to where it leaves the domain.

    The main river runs through the downstream subbasin of the simulated subbasin
    and the subbasins downstream of it that are in the domain. The river outflow
    boundary is placed in the outflow subbasin: the first subbasin on the main river
    downstream of the domain. Its flood map is not used, as it is affected by the
    boundary. When the main river flows into the sea within the domain, there is no
    outflow subbasin: the river outflow boundary is at the river mouth. When the
    subbasin downstream of the domain is not available, the last subbasin on the
    main river in the domain is the outflow subbasin.

    Args:
        downstream_subbasin_id: ID of the subbasin directly downstream of the
            simulated subbasin, which is in the domain.
        domain_subbasin_ids: IDs of the subbasins in the domain.
        downstream_id_by_subbasin: The ID of the downstream subbasin of each subbasin
            (indexed by subbasin ID), with -1 for subbasins that flow into the ocean.
        available_subbasin_ids: IDs of all subbasins that can be added to the model.

    Returns:
        The IDs of the subbasins on the main river, from the downstream subbasin to
            the outflow subbasin (if any), and the ID of the outflow subbasin, or None
            if the main river flows into the sea within the domain.

    Raises:
        ValueError: If the downstream subbasin is not in the domain.
    """
    if downstream_subbasin_id not in domain_subbasin_ids:
        raise ValueError(
            f"Downstream subbasin {downstream_subbasin_id} is not in the domain."
        )
    main_river_ids: list[int] = []
    current_id: int = int(downstream_subbasin_id)
    while current_id in domain_subbasin_ids and current_id not in main_river_ids:
        main_river_ids.append(current_id)
        current_id = int(downstream_id_by_subbasin.get(current_id, -1))

    if current_id == -1:
        return main_river_ids, None
    if current_id in available_subbasin_ids and current_id not in main_river_ids:
        main_river_ids.append(current_id)
        return main_river_ids, current_id
    return main_river_ids, main_river_ids[-1]
