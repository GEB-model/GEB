"""Build workflows for the FLOPROS flood protection standards of river subbasins."""

import logging

import geopandas as gpd
import numpy as np
import pandas as pd

# FLOPROS polygons follow coarse administrative coastlines, so small coastal
# subbasins (spits, lagoon shores, islets) can fall just outside them. The
# largest gap found in the Europe V1 regions was 7.3 km; a subbasin further
# away than this has no FLOPROS data and must not silently get a standard.
MAXIMUM_FLOPROS_GAP_M: float = 10_000.0


def get_flopros_standard_per_subbasin(
    subbasins: gpd.GeoDataFrame,
    flopros: gpd.GeoDataFrame,
    logger: logging.Logger,
    maximum_gap_m: float = MAXIMUM_FLOPROS_GAP_M,
) -> pd.DataFrame:
    """Get the FLOPROS flood protection standard of each river subbasin.

    A subbasin gets the highest standard of the FLOPROS polygons it intersects.
    A subbasin that intersects no polygon with a standard (typically a small coastal
    subbasin just outside the coarse FLOPROS coastline) gets the standard of the
    nearest polygon with a standard, if that polygon lies within ``maximum_gap_m``.

    Args:
        subbasins: River subbasins indexed by COMID.
        flopros: FLOPROS polygons with a ``flood_protection_standard`` column
            (return period, years). Polygons without a standard (NaN) are ignored.
        logger: Logger used to report subbasins that took the nearest standard.
        maximum_gap_m: Largest distance between a subbasin and the nearest FLOPROS
            polygon that may supply its standard (meters).

    Returns:
        Table indexed by COMID with column ``flopros_standard`` (years, rounded to
        whole years).

    Raises:
        ValueError: If ``maximum_gap_m`` is negative, or if a subbasin is further
            than ``maximum_gap_m`` from any FLOPROS polygon with a standard.
    """
    if maximum_gap_m < 0:
        raise ValueError(f"maximum_gap_m must be non-negative, got {maximum_gap_m}")

    flopros_with_standard: gpd.GeoDataFrame = flopros[
        flopros["flood_protection_standard"].notna()
    ]
    if flopros_with_standard.crs != subbasins.crs:
        flopros_with_standard = flopros_with_standard.to_crs(subbasins.crs)

    subbasin_geometries: gpd.GeoDataFrame = subbasins[["geometry"]].rename_axis("COMID")
    # Take the highest standard if a subbasin intersects multiple FLOPROS regions.
    subbasins_with_flopros: gpd.GeoDataFrame = gpd.sjoin(
        subbasin_geometries,
        flopros_with_standard[["flood_protection_standard", "geometry"]],
        how="left",
        predicate="intersects",
    ).reset_index()
    standard_per_subbasin: pd.Series = subbasins_with_flopros.groupby("COMID")[
        "flood_protection_standard"
    ].max()

    missing_comids: pd.Index = standard_per_subbasin.index[standard_per_subbasin.isna()]
    if len(missing_comids) > 0:
        missing_subbasins: gpd.GeoDataFrame = subbasin_geometries.loc[
            missing_comids
        ].to_crs("EPSG:4326")
        # Only FLOPROS polygons around the missing subbasins can be within the
        # maximum gap. Clipping first also matters for correctness: projecting the
        # global FLOPROS polygons to one UTM zone distorts far-away polygons so much
        # that they can overlap the subbasins.
        min_lon, min_lat, max_lon, max_lat = missing_subbasins.total_bounds
        largest_abs_latitude: float = min(max(abs(min_lat), abs(max_lat)), 85.0)
        margin_degrees: float = (
            2 * maximum_gap_m / (111_000.0 * np.cos(np.radians(largest_abs_latitude)))
            + 0.01
        )
        nearby_flopros: gpd.GeoDataFrame = flopros_with_standard[
            ["flood_protection_standard", "geometry"]
        ].to_crs("EPSG:4326")
        nearby_flopros = nearby_flopros.cx[
            min_lon - margin_degrees : max_lon + margin_degrees,
            min_lat - margin_degrees : max_lat + margin_degrees,
        ]
        # Distances must be measured in meters, not degrees.
        projected_crs = missing_subbasins.estimate_utm_crs()
        nearest: gpd.GeoDataFrame = gpd.sjoin_nearest(
            missing_subbasins.to_crs(projected_crs),
            nearby_flopros.to_crs(projected_crs),
            how="left",
            distance_col="distance_m",
        )
        # Ties (equidistant polygons) give several rows; keep the highest standard,
        # consistent with the intersecting case.
        nearest_per_subbasin: pd.DataFrame = nearest.groupby(level=0).agg(
            {"flood_protection_standard": "max", "distance_m": "min"}
        )
        too_far: pd.Index = nearest_per_subbasin.index[
            ~(nearest_per_subbasin["distance_m"] <= maximum_gap_m)
        ]
        if len(too_far) > 0:
            raise ValueError(
                f"{len(too_far)} river subbasins are more than {maximum_gap_m:.0f} m "
                f"from any FLOPROS polygon with a protection standard (e.g. COMIDs "
                f"{list(too_far[:10])}). FLOPROS data is unavailable for (part of) "
                "this region."
            )
        logger.warning(
            f"{len(missing_comids)} river subbasins do not intersect a FLOPROS "
            "polygon and take the standard of the nearest one (largest gap "
            f"{nearest_per_subbasin['distance_m'].max():.0f} m)."
        )
        standard_per_subbasin.loc[missing_comids] = nearest_per_subbasin.loc[
            missing_comids, "flood_protection_standard"
        ]

    return standard_per_subbasin.round().rename("flopros_standard").to_frame()


def get_reach_geometries(
    subbasins: gpd.GeoDataFrame, rivers: gpd.GeoDataFrame
) -> gpd.GeoDataFrame:
    """Get one geometry per river reach to look up its FLOPROS standard.

    Notes:
        A few river reaches have no subbasin polygon, for example a short coastal
        outlet reach whose drainage area was assigned to its upstream reaches when
        the subbasins were delineated. They are still part of the routing network,
        and routing requires a protection standard for every reach in the grid, so
        they use their river line instead.

    Args:
        subbasins: River subbasins indexed by COMID.
        rivers: River reaches indexed by COMID, with line geometries. Every subbasin
            has a reach with the same COMID.

    Returns:
        Geometries indexed by COMID for every reach in ``rivers``: the subbasin
        polygon where it exists, otherwise the river line.
    """
    reaches_without_subbasin: pd.Index = rivers.index.difference(subbasins.index)
    river_lines: gpd.GeoDataFrame = rivers.loc[reaches_without_subbasin, ["geometry"]]
    if river_lines.crs != subbasins.crs:
        river_lines = river_lines.to_crs(subbasins.crs)
    reach_geometries: gpd.GeoDataFrame = gpd.GeoDataFrame(
        pd.concat([subbasins[["geometry"]], river_lines]), crs=subbasins.crs
    )
    return reach_geometries.loc[rivers.index].rename_axis("COMID")
