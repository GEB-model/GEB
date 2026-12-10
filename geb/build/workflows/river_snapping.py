"""This module contains functions for snapping points to the river network and visualizing the results."""

import warnings
from pathlib import Path
from typing import NamedTuple

import cartopy.crs as ccrs
import cartopy.feature as cfeature
import geopandas as gpd
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pyproj
import shapely
import xarray as xr
from shapely.ops import nearest_points

from geb.workflows.io import get_window


class RiverSegment(NamedTuple):
    """Container for a river segment."""

    ID: int
    geometry: shapely.geometry.LineString
    hydrography_xy: list[tuple[int, int]]
    uparea_m2: float
    station_distance: float
    shreve_stream_order: int


class SnappingResults(NamedTuple):
    """Container for snapping results."""

    closest_point_coords: tuple[float, float]
    subgrid_pixel_coords: tuple[float, float]
    snapped_grid_pixel_lonlat: tuple[float, float]
    snapped_grid_pixel_xy: tuple[int, int]
    geb_uparea_subgrid: float
    geb_uparea_grid: float
    distance_degrees: float
    closest_river_segment: RiverSegment


def plot_snapping(
    point_id: int | str,
    output_folder: Path,
    rivers: gpd.GeoDataFrame,
    upstream_area: xr.DataArray,
    original_coords: tuple[float, float],
    closest_point_coords: tuple[float, float],
    closest_river_segment: RiverSegment,
    grid_pixel_xy: tuple[int, int],
    filename_prefix: str = "snapping",
    point_label: str = "Original point",
    title: str | None = None,
) -> None:
    """Create and save a map visualizing point snapping results to the river network.

    This function produces a map centered on the original point location that shows:
    - the original point location,
    - the closest point on the river centerline,
    - a square around the selected grid pixel,
    - the upstream area raster (within the map extent), and
    - the closest river segment.

    The resulting figure is saved as a SVG file inside the provided output_folder.

    Args:
        point_id: Identifier or name of the point used in the plot title and output filename.
        output_folder: Path to the directory where the SVG file will be saved.
        rivers: GeoDataFrame containing river centerlines used for plotting.
        upstream_area: xarray DataArray with upstream area values used for background plotting.
        original_coords: Tuple (lon, lat) of the original point coordinates.
        closest_point_coords: Tuple (lon, lat) of the closest point on the river centerline.
        closest_river_segment: GeoDataFrame containing the selected river segment to highlight.
        grid_pixel_xy: Tuple (x, y) indices of the snapped grid pixel.
        filename_prefix: Prefix for the output filename. Default is "snapping".
        point_label: Label for the original point in the legend. Default is "Original point".
        title: Optional custom title for the plot. If None, a default title is generated.

    """
    fig, ax = plt.subplots(
        subplot_kw={"projection": ccrs.PlateCarree()}, figsize=(15, 10)
    )
    ax.coastlines()  # ty:ignore[missing-attribute]
    ax.add_feature(cfeature.BORDERS)  # ty:ignore[missing-attribute]
    ax.add_feature(cfeature.LAND)  # ty:ignore[missing-attribute]
    ax.add_feature(cfeature.OCEAN)  # ty:ignore[missing-attribute]
    ax.add_feature(cfeature.LAKES)  # ty:ignore[missing-attribute]

    # Set the extent to zoom in around the point location
    buffer = 0.05  # Adjust this value to control the zoom level

    xmin = original_coords[0] - buffer
    xmax = original_coords[0] + buffer
    ymin = original_coords[1] - buffer
    ymax = original_coords[1] + buffer

    ax.set_extent(  # ty:ignore[missing-attribute]
        [
            xmin,
            xmax,
            ymin,
            ymax,
        ],
        crs=ccrs.PlateCarree(),
    )

    ax.scatter(
        original_coords[0],
        original_coords[1],
        color="red",
        marker="o",
        s=30,
        label=point_label,
        zorder=3,
    )
    ax.scatter(
        closest_point_coords[0],
        closest_point_coords[1],
        color="black",
        marker="o",
        s=30,
        label="Closest point to river",
        zorder=3,
    )

    # Plot the snapped grid pixel as a square
    # snapped grid pixel coordinates
    lon = upstream_area.x.isel(x=grid_pixel_xy[0]).values.item()
    lat = upstream_area.y.isel(y=grid_pixel_xy[1]).values.item()

    # Get resolution
    dx = float((upstream_area.x[1] - upstream_area.x[0]).values.item())
    dy = float((upstream_area.y[1] - upstream_area.y[0]).values.item())

    # Plot square
    rect = mpatches.Rectangle(
        (lon - dx / 2, lat - dy / 2),
        dx,
        dy,
        linewidth=2,
        edgecolor="red",
        facecolor="none",
        label="Grid pixel",
        zorder=3,
        transform=ccrs.PlateCarree(),
    )
    ax.add_patch(rect)

    # Select the upstream area within the extent of the plot
    upstream_area_within_extent = upstream_area.isel(
        get_window(
            upstream_area.x,
            upstream_area.y,
            bounds=(xmin, ymin, xmax, ymax),
            buffer=1,
            raise_on_buffer_out_of_bounds=False,
            raise_on_out_of_bounds=False,
        )
    )

    upstream_area_within_extent.plot(
        ax=ax,
        cmap="viridis",
        cbar_kwargs={"label": "Upstream area [m2]"},
        zorder=0,
        alpha=1,
    )
    rivers.plot(ax=ax, color="blue", linewidth=1)
    gpd.GeoSeries([closest_river_segment.geometry]).plot(
        ax=ax, color="green", linewidth=3, label="Closest river segment"
    )

    plot_title = (
        title
        if title is not None
        else f"Upstream area grid and snapping for {point_id}"
    )
    ax.set_title(plot_title)
    ax.set_xlabel("Longitude")
    ax.set_ylabel("Latitude")
    ax.legend()
    plt.savefig(
        output_folder / f"{filename_prefix}_{point_id}.svg",
        bbox_inches="tight",
    )
    plt.close()


def to_local_metres(
    geometries: np.ndarray | shapely.Geometry,
    origin: shapely.geometry.Point,
) -> np.ndarray | shapely.Geometry:
    """Express longitude/latitude geometries in metres around an origin.

    Uses an azimuthal equidistant projection centred on the origin (via pyproj), so
    distances from the origin are true geodesic distances on the WGS84 ellipsoid,
    also near the poles and across the antimeridian. Away from the origin, distances
    between other points are distorted only slowly, which is negligible over the few
    kilometres that matter for snapping.

    Args:
        geometries: Geometries in longitude and latitude (EPSG:4326).
        origin: The point that becomes (0, 0), in longitude and latitude.

    Returns:
        The geometries in metres relative to the origin.
    """
    local_crs = pyproj.CRS.from_proj4(
        f"+proj=aeqd +lat_0={origin.y} +lon_0={origin.x} +datum=WGS84 +units=m"
    )
    transformer = pyproj.Transformer.from_crs("EPSG:4326", local_crs, always_xy=True)
    return shapely.transform(
        geometries,
        lambda coordinates: np.column_stack(
            transformer.transform(coordinates[:, 0], coordinates[:, 1])
        ),
    )


def snap_point_to_river_network(
    point: shapely.geometry.Point,
    rivers: gpd.GeoDataFrame,
    upstream_area_grid: xr.DataArray,
    upstream_area_subgrid: xr.DataArray,
    waterbody_id_grid: xr.DataArray | None,
    upstream_area_m2: float | None = None,
    max_uparea_difference_ratio: float = 0.3,
    max_spatial_difference_degrees: float = 0.1,
    dominant_river_buffer_m: float | None = 2000.0,
) -> SnappingResults | None:
    """Snap a point to the river network grid.

    This function finds the closest river segment (optionally matching upstream area
    or prioritizing the dominant river within a spatial proximity threshold), snaps
    the point to that segment, and then finds the corresponding cell in the
    low-resolution grid that is part of the river network (excluding waterbodies).

    Args:
        point: The location to snap (shapely Point).
        rivers: GeoDataFrame of river segments. Must contain 'uparea_m2' and 'hydrography_xy'.
        upstream_area_grid: Low-resolution upstream area grid.
        upstream_area_subgrid: High-resolution upstream area subgrid.
        waterbody_id_grid: Grid of waterbody IDs used to avoid snapping inside
            lakes or reservoirs. None considers all river cells so the caller
            can reject occupied locations after snapping.
        upstream_area_m2: Optional target upstream area for matching (m2).
        max_uparea_difference_ratio: Max allowed difference ratio for upstream area.
        max_spatial_difference_degrees: Max allowed spatial distance in degrees.
        dominant_river_buffer_m: Proximity buffer in meters to consider candidate rivers for
            dominant (largest upstream area) river selection. Defaults to 2000.0 m (2 km).

    Returns:
        SnappingResults or None if no segment found.
    """
    # Calculate distances and sort from closest to furthest
    rivers = rivers.copy()
    rivers = rivers[
        rivers["represented_in_grid"]
    ]  # filter to river segments that are represented in the grid

    with warnings.catch_warnings():
        warnings.filterwarnings("ignore", category=UserWarning)
        rivers["station_distance"] = rivers.geometry.distance(point)

    # Distances in metres decide which river is nearest and which rivers lie within the
    # search radius: in degrees, a river to the east or west would seem further away
    # than one at the same distance to the north or south.
    assert rivers.crs is None or rivers.crs.equals("EPSG:4326"), (
        "rivers must be in longitude and latitude (EPSG:4326)"
    )
    origin = shapely.geometry.Point(0.0, 0.0)
    rivers["station_distance_m"] = shapely.distance(
        to_local_metres(rivers.geometry.values, point), origin
    )

    rivers_sorted = rivers.sort_values(by="station_distance_m")

    # We first need to find the best river segment to snap to, based on distance and (optionally) upstream area.
    best_river_segment = select_river_segment(
        rivers_sorted=rivers_sorted,
        max_spatial_difference_degrees=max_spatial_difference_degrees,
        upstream_area_m2=upstream_area_m2,
        max_uparea_difference_ratio=max_uparea_difference_ratio,
        dominant_river_buffer_m=dominant_river_buffer_m,
    )

    if best_river_segment is None:
        return None

    # Then along the selected river segment, we find the closest point on the river line to the original point
    # (closest in metres). The first point returned by nearest_points is the point itself, the second is the
    # closest point on the linestring; its relative position along the line is practically the same in both coordinate systems.
    river_line_m = to_local_metres(best_river_segment.geometry, point)
    assert isinstance(river_line_m, shapely.LineString)
    _, closest_point_on_riverline_m = nearest_points(origin, river_line_m)
    closest_point_on_riverline = best_river_segment.geometry.interpolate(
        river_line_m.project(closest_point_on_riverline_m, normalized=True),
        normalized=True,
    )

    # Next, we find the corresponding cell in the high-resolution subgrid that is part of the river network.
    river_cell_in_subgrid = upstream_area_subgrid.sel(
        x=closest_point_on_riverline.x,
        y=closest_point_on_riverline.y,
        method="nearest",
    ).compute()

    # then we find the river cell in the low resolution grid that is closest to the snapped
    # river point, and that is part of the same river segment.
    # hydrography_xy contains the list of (x,y) coordinates in the low-res grid that belong to the river segment.
    hydrography_xy = best_river_segment.hydrography_xy
    waterbody_values: np.ndarray | None = (
        waterbody_id_grid.to_numpy() if waterbody_id_grid is not None else None
    )
    river_points_and_xy = []
    for xy in hydrography_xy:
        if waterbody_values is not None:
            waterbody_value: float = waterbody_values[xy[1], xy[0]]
            if waterbody_value != -1 and not np.isnan(waterbody_value):
                continue
        river_points_and_xy.append(
            (
                shapely.geometry.Point(
                    upstream_area_grid.x.values[xy[0]].item(),
                    upstream_area_grid.y.values[xy[1]].item(),
                ),
                xy,
            )
        )

    if not river_points_and_xy:
        return None

    closest_river_point_and_xy = min(
        river_points_and_xy,
        key=lambda x: shapely.distance(
            to_local_metres(x[0], point), closest_point_on_riverline_m
        ),
    )

    return SnappingResults(
        closest_point_coords=(
            float(closest_point_on_riverline.x),
            float(closest_point_on_riverline.y),
        ),
        subgrid_pixel_coords=(
            river_cell_in_subgrid.x.item(),
            river_cell_in_subgrid.y.item(),
        ),
        snapped_grid_pixel_lonlat=(
            closest_river_point_and_xy[0].x,
            closest_river_point_and_xy[0].y,
        ),
        snapped_grid_pixel_xy=closest_river_point_and_xy[1],
        geb_uparea_subgrid=(river_cell_in_subgrid.item()),
        geb_uparea_grid=(
            # Grid inputs loaded from Zarr may still be Dask-backed.
            upstream_area_grid.isel(
                x=closest_river_point_and_xy[1][0], y=closest_river_point_and_xy[1][1]
            )
            .compute()
            .item()
        ),
        distance_degrees=best_river_segment.station_distance,
        closest_river_segment=best_river_segment,
    )


def select_river_segment(
    rivers_sorted: gpd.GeoDataFrame,
    max_spatial_difference_degrees: float,
    upstream_area_m2: float | None = None,
    max_uparea_difference_ratio: float = 0.3,
    dominant_river_buffer_m: float | None = 2000.0,
) -> RiverSegment | None:
    """Select the closest river segment.

    Matches optional upstream area criteria or selects the dominant river segment within
    a spatial search buffer.

    Args:
        rivers_sorted: GeoDataFrame of river segments sorted by distance. Must contain 'station_distance' (in the
            units of the coordinates), 'station_distance_m' (m) and 'uparea_m2'.
        max_spatial_difference_degrees: The maximum allowed spatial difference in degrees.
        upstream_area_m2: Optional target upstream area (m2). If provided (and not NaN), matching is performed.
        max_uparea_difference_ratio: The maximum allowed difference ratio for upstream area matching.
        dominant_river_buffer_m: Radius in meters within which to search for the dominant river (highest upstream area).

    Returns:
        The selected river segment or None if no segment meets the criteria.
    """
    if rivers_sorted.empty:
        return None

    if upstream_area_m2 is None or np.isnan(upstream_area_m2):
        if dominant_river_buffer_m is not None and dominant_river_buffer_m > 0:
            candidates = rivers_sorted[
                rivers_sorted["station_distance_m"] <= dominant_river_buffer_m
            ]
            if candidates.empty:
                closest_river_segment = rivers_sorted.head(1)
            else:
                closest_river_segment = candidates.sort_values(
                    by=["uparea_m2", "shreve_stream_order", "station_distance_m"],
                    ascending=[False, False, True],
                ).head(1)
        else:
            closest_river_segment = rivers_sorted.head(1)
    else:
        # add upstream area criteria
        upstream_area_diff = max_uparea_difference_ratio * upstream_area_m2
        closest_river_segment = rivers_sorted[
            (rivers_sorted["uparea_m2"] > (upstream_area_m2 - upstream_area_diff))
            & (rivers_sorted["uparea_m2"] < (upstream_area_m2 + upstream_area_diff))
        ].head(1)

    if closest_river_segment.empty:
        return None

    if closest_river_segment.iloc[0].station_distance > max_spatial_difference_degrees:
        return None

    return RiverSegment(
        ID=closest_river_segment.iloc[0].name.item(),
        geometry=closest_river_segment.iloc[0].geometry,
        hydrography_xy=closest_river_segment.iloc[0].hydrography_xy,
        uparea_m2=closest_river_segment.iloc[0].uparea_m2,
        station_distance=closest_river_segment.iloc[0].station_distance,
        shreve_stream_order=closest_river_segment.iloc[0].shreve_stream_order,
    )
