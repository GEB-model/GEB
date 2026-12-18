"""Tests for hydrography module."""

import logging
from pathlib import Path
from unittest.mock import MagicMock

import geopandas as gpd
import numpy as np
import pandas as pd
import pyflwdir
import pytest
import xarray as xr
from affine import Affine
from shapely.geometry import LineString

from geb.build.modules.hydrography import (
    SWORD_SMALLEST_MEASURED_WIDTH_M,
    Hydrography,
    _downstream_segment,
    _extract_1sec_subgrid,
    _flooded_subpixels,
    _permanent_waterbody_ids,
    _segment_network,
    _shared_flood_from_rivers,
    _upstream_segments,
    calculate_dem_floodplain_geometry,
    calculate_stream_length,
    get_SWORD_river_widths,
    hillslope_length_from_streams_length,
    match_sword_reaches,
    raise_to_downstream,
    river_cell_surface_elevation,
)
from geb.hydrology.routing.river_surface import width_profile_areas_m2
from geb.hydrology.waterbodies import LAKE, OFF, RESERVOIR


def test_permanent_waterbody_ids() -> None:
    """Keep slopes for disabled waterbodies and reservoirs before construction."""
    waterbodies: pd.DataFrame = pd.DataFrame(
        {
            "waterbody_id": [1, 2, 3, 4, 5],
            "waterbody_type": [LAKE, RESERVOIR, RESERVOIR, OFF, RESERVOIR],
            "gdw_construction_year": [1990, 1990, np.nan, 0, 0],
        }
    )
    assert _permanent_waterbody_ids(waterbodies).tolist() == [1, 3, 5]
    legacy: pd.DataFrame = waterbodies.drop(columns="gdw_construction_year")
    assert _permanent_waterbody_ids(legacy).tolist() == [1, 2, 3, 5]
    with pytest.raises(KeyError, match="waterbody_type"):
        _permanent_waterbody_ids(legacy.drop(columns="waterbody_type"))


def test_calculate_stream_length_high_res_diagonal() -> None:
    """Test calculate_stream_length_high_res with diagonal flow."""
    # Create simple grid: 1x1 degree cells
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0)

    # 2x2 grid
    # Cell 0,0: Diagonal flow (2 is SE)
    # Cell 0,1: Below threshold
    # The dimensions in calculate_width_m rely on lat/lon
    # Using lat=0 for simplicity (equator)

    ups = xr.DataArray(
        np.array([[2_000_000, 500_000], [500_000, 500_000]], dtype=float),
        coords={"y": [0.5, -0.5], "x": [0.5, 1.5]},
        dims=("y", "x"),
    )
    ups.rio.write_transform(transform, inplace=True)

    # LDD: 2 is SE (diagonal), others irrelevant
    ldd = xr.DataArray(
        np.array([[2, 0], [0, 0]], dtype=np.uint8), coords=ups.coords, dims=ups.dims
    )

    length = calculate_stream_length(ldd, ups, threshold_m2=1_000_000)

    # Check shape
    assert length.shape == ups.shape

    # Calculate expected length for cell at equator
    # 1 degree approx 111320 m
    # Diagonal length = sqrt(111320**2 + 111320**2) approx 157424
    val = length.isel(y=0, x=0).item()
    assert 150000 < val < 160000

    # Check non-stream cell is 0
    assert length.isel(y=0, x=1).item() == 0


def test_calculate_stream_length_high_res_cardinal() -> None:
    """Test calculate_stream_length_high_res with cardinal flow."""
    # Create simple grid: 1x1 degree cells
    transform = Affine(1.0, 0.0, 0.0, 0.0, -1.0, 0.0)

    ups = xr.DataArray(
        np.array([[2_000_000, 2_000_000], [0, 0]], dtype=float),
        coords={"y": [0.5, -0.5], "x": [0.5, 1.5]},
        dims=("y", "x"),
    )
    ups.rio.write_transform(transform, inplace=True)

    # LDD: 1 is East (horizontal), 4 is South (vertical)
    ldd = xr.DataArray(
        np.array([[1, 4], [0, 0]], dtype=np.uint8), coords=ups.coords, dims=ups.dims
    )

    length = calculate_stream_length(ldd, ups, threshold_m2=1_000_000)

    # Horizontal
    val_h = length.isel(y=0, x=0).item()
    # Vertical
    val_v = length.isel(y=0, x=1).item()

    # Approx 111km
    assert 110000 < val_h < 112000
    assert 110000 < val_v < 112000


def test_calculate_dem_floodplain_geometry() -> None:
    """Test calculate_dem_floodplain_geometry extracts floodplain width and side slope per reach."""
    import pyflwdir

    # 4x4 high-res grid with 2x2 coarsening factor (ldd_scale_factor=2) -> 2x2 low-res grid
    # Low valley in columns 1-2, higher hills on borders
    elev_vals = np.array(
        [
            [12.0, 5.0, 5.0, 12.0],
            [11.0, 4.0, 4.0, 11.0],
            [10.0, 3.0, 3.0, 10.0],
            [9.0, 2.0, 2.0, 9.0],
        ],
        dtype=np.float32,
    )
    ldd_vals = np.array(
        [
            [2, 2, 2, 4],
            [2, 2, 2, 4],
            [2, 2, 2, 4],
            [5, 5, 5, 5],
        ],
        dtype=np.uint8,
    )

    transform = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 0.0)
    elev_high_res = xr.DataArray(
        elev_vals,
        coords={"y": [0.0, -0.01, -0.02, -0.03], "x": [0.0, 0.01, 0.02, 0.03]},
        dims=("y", "x"),
    )
    elev_high_res.rio.write_transform(transform, inplace=True)

    flw_high_res = pyflwdir.from_array(ldd_vals, ftype="ldd", transform=transform)
    upstream_area_vals = flw_high_res.upstream_area(unit="m2").astype(np.float32)
    upstream_area_high_res = xr.DataArray(
        upstream_area_vals, coords=elev_high_res.coords, dims=elev_high_res.dims
    )
    upstream_area_high_res.rio.write_transform(transform, inplace=True)

    # Low-res coordinates
    cell_area_low_res = xr.DataArray(
        np.full((2, 2), 4_000_000.0, dtype=np.float32),
        coords={"y": [-0.005, -0.025], "x": [0.005, 0.025]},
        dims=("y", "x"),
    )
    river_length_low_res = xr.DataArray(
        np.full((2, 2), 2000.0, dtype=np.float32),
        coords=cell_area_low_res.coords,
        dims=cell_area_low_res.dims,
    )
    idxs_outflow_low_res = xr.DataArray(
        np.array([[5, 7], [13, 15]], dtype=np.int64),
        coords=cell_area_low_res.coords,
        dims=cell_area_low_res.dims,
    )
    # Right column (col 1) has river segments; left column (col 0) is non-river
    river_raster_low_res = np.array([[-1, 101], [-1, 102]], dtype=np.int32)

    # 1 arc-second DEM: 3x3 refinement of 3-arcsecond elevations
    dx1, dy1 = 0.01 / 3.0, -0.01 / 3.0
    x1 = 0.0 + (np.arange(12) - 1) * dx1
    y1 = 0.0 + (np.arange(12) - 1) * dy1
    elev_1sec = xr.DataArray(
        np.repeat(np.repeat(elev_vals, 3, axis=0), 3, axis=1),
        coords={"y": y1, "x": x1},
        dims=("y", "x"),
    )

    fp_slope_m_per_m, fp_profile_w_m, fp_storage_m2 = calculate_dem_floodplain_geometry(
        flow_raster_high_res=flw_high_res,
        elevation_high_res=elev_high_res,
        elevation_1sec=elev_1sec,
        upstream_area_high_res_m2=upstream_area_high_res,
        idxs_outflow_low_res=idxs_outflow_low_res,
        river_raster_low_res=river_raster_low_res,
        river_water_surface_low_res=xr.DataArray(
            np.array([[np.nan, 4.0], [np.nan, 2.0]], dtype=np.float32),
            coords=cell_area_low_res.coords,
            dims=cell_area_low_res.dims,
        ),
        cell_area_low_res=cell_area_low_res,
        river_length_low_res=river_length_low_res,
        ldd_scale_factor=2,
    )

    assert fp_slope_m_per_m.shape == (2, 2)
    # the storage table has the shape of the width profile, holds at least the
    # integral of the widths and grows with depth; for the small streams it is that
    # integral
    widths_integral = width_profile_areas_m2(
        fp_profile_w_m.values.reshape(10, -1).T
    ).T.reshape(fp_profile_w_m.shape)
    assert fp_storage_m2.shape == fp_profile_w_m.shape
    assert (fp_storage_m2.values >= widths_integral - 1e-3).all()
    np.testing.assert_allclose(
        fp_storage_m2.values[:, :, 0], widths_integral[:, :, 0], rtol=1e-6
    )
    assert (np.diff(fp_storage_m2.values, axis=0) >= 0).all()
    # cells that are not routed rivers carry small streams and get their own profile
    assert not np.isnan(fp_slope_m_per_m.values[0, 0])
    assert not np.isnan(fp_slope_m_per_m.values[1, 0])
    assert (fp_slope_m_per_m.values[:, 0] >= 0.0).all()
    assert not np.isnan(fp_slope_m_per_m.values[0, 1])
    assert not np.isnan(fp_slope_m_per_m.values[1, 1])
    assert (fp_slope_m_per_m.values[:, 1] >= 0.0).all()
    # Above the profile, each valley side widens as in the last profile interval
    np.testing.assert_allclose(
        fp_slope_m_per_m.values[:, 1],
        0.5 * (fp_profile_w_m.values[-1, :, 1] - fp_profile_w_m.values[-2, :, 1]) / 2.5,
    )

    # 3D 10-point profile assertions
    assert fp_profile_w_m.shape == (10, 2, 2)
    assert not np.isnan(fp_profile_w_m.values[:, 0, 0]).any()
    assert not np.isnan(fp_profile_w_m.values[:, 1, 0]).any()
    assert (fp_profile_w_m.values[:, :, 0] >= 0.0).all()
    for k in range(1, 10):
        assert (
            fp_profile_w_m.values[k, :, 0] >= fp_profile_w_m.values[k - 1, :, 0]
        ).all()
    assert not np.isnan(fp_profile_w_m.values[:, 0, 1]).any()
    assert not np.isnan(fp_profile_w_m.values[:, 1, 1]).any()
    assert (fp_profile_w_m.values[:, :, 1] >= 0.0).all()
    for k in range(1, 10):
        assert (
            fp_profile_w_m.values[k, :, 1] >= fp_profile_w_m.values[k - 1, :, 1]
        ).all()


def test_shared_flood_from_rivers_drainage_limit() -> None:
    """Every segment floods its own land: its tributaries, not the stem above it.

    Cross-section (same in every row): big river D (segment 0, surface 10 m) in
    column 1; a tributary creek C (segment 1, surface 10.3 m, joins D) in column 4 on
    D's plain; land of D's own stem upstream, U (segment 3, the main upstream segment
    of D, no river pixels here), in column 7; and the river E of a neighbouring basin
    (segment 2, surface 10 m) in column 9 behind a low divide. Column 0 drains to no
    segment of the model.

    column    0     1    2     3     4    5     6     7     8     9
    terrain   10.5  D    10.5  10.5  C    10.5  10.5  10.5  10.6  E
    drains    -     D    D     D     C    C     C     U     E     E
    """
    cross_section = np.array(
        [10.5, 10.0, 10.5, 10.5, 10.3, 10.5, 10.5, 10.5, 10.6, 10.0],
        dtype=np.float32,
    )
    drains = np.array([-1, 0, 0, 0, 1, 1, 1, 3, 2, 2], dtype=np.int32)
    n_rows, n_cols = 5, cross_section.size
    terrain = np.tile(cross_section, (n_rows, 1)).ravel()
    pixel_index = np.arange(terrain.size).reshape(n_rows, n_cols)
    river_pixels = np.concatenate(
        [pixel_index[:, 1], pixel_index[:, 4], pixel_index[:, 9]]
    ).astype(np.int64)
    river_surface = np.repeat(np.array([10.0, 10.3, 10.0], dtype=np.float32), n_rows)
    # C and U both drain into D; U carries the larger upstream area
    downstream = np.array([-1, 0, -1, 0], dtype=np.int64)
    network = _segment_network(downstream)
    upstream_start, upstream_segments = _upstream_segments(network)
    main_upstream = network.main_upstream(
        uparea=np.array([1000.0, 10.0, 50.0, 900.0, 0.0])
    )[:-1].astype(np.int64)
    np.testing.assert_array_equal(main_upstream, [3, -1, -1, -1])
    depths = np.array([0.1, 0.25, 0.5, 1.0], dtype=np.float32)
    flooded, dead = _shared_flood_from_rivers(
        terrain_m=terrain,
        subpixel_elevation_m=np.repeat(terrain[:, np.newaxis], 9, axis=1),
        pixel_area_m2=np.ones(terrain.size),
        river_pixels=river_pixels,
        river_surface_m=river_surface,
        segment_start=np.array([0, 5, 10, 15, 15], dtype=np.int64),
        drain_segment=np.tile(drains, n_rows),
        upstream_start=upstream_start,
        upstream_segments=upstream_segments,
        main_upstream_segment=main_upstream,
        n_cols=n_cols,
        depths_m=depths,
        below_river_tolerance_m=np.float32(1.0),
    )
    # D: its river, then its plain, the land of the tributary C and the land outside
    # the model; not the plain of its own stem U (U's own segments count it) and not
    # the neighbouring basin
    np.testing.assert_allclose(flooded[0], [5, 5, 35, 35])
    # the creek channel lies 0.3 m above D, reached over the 0.5 m plain: once the
    # water tops the plain it holds 0.2 m more than the width profile (5 pixels of 1 m2)
    np.testing.assert_allclose(dead[0], [0, 0, 1.0, 1.0], atol=1e-6)
    # C: its own land only (D's land drains to the segment C joins); the plain lies
    # 0.2 m above the creek
    np.testing.assert_allclose(flooded[1], [5, 15, 15, 15])
    # E: not D's, C's or U's land, although the divide is low
    np.testing.assert_allclose(flooded[2], [5, 5, 5, 10])
    # U has no river pixels here
    np.testing.assert_allclose(flooded[3], 0.0)
    np.testing.assert_allclose(dead[1:], 0.0, atol=1e-6)


def test_shared_flood_from_rivers_dead_storage() -> None:
    """A backswamp behind a levee adds no storage below the sill and its full volume above it.

    column    0      1      2      3
    terrain   river  10.5   10.2   10.8
    """
    cross_section = np.array([10.0, 10.5, 10.2, 10.8], dtype=np.float32)
    n_rows, n_cols = 2, cross_section.size
    terrain = np.tile(cross_section, (n_rows, 1)).ravel()
    subpixels = np.repeat(terrain[:, np.newaxis], 9, axis=1)
    # one subpixel of each levee pixel lies at the river surface: a hollow in the
    # levee that fills only once the water reaches the levee pixel
    subpixels[[1, 5], 0] = np.float32(10.0)
    upstream_start, upstream_segments = _upstream_segments(
        _segment_network(np.array([-1], dtype=np.int64))
    )
    flooded, dead = _shared_flood_from_rivers(
        terrain_m=terrain,
        subpixel_elevation_m=subpixels,
        pixel_area_m2=np.full(terrain.size, 9.0),
        river_pixels=np.array([0, 4], dtype=np.int64),
        river_surface_m=np.array([10.0, 10.0], dtype=np.float32),
        segment_start=np.array([0, 2], dtype=np.int64),
        drain_segment=np.full(terrain.size, -1, dtype=np.int32),
        upstream_start=upstream_start,
        upstream_segments=upstream_segments,
        main_upstream_segment=np.array([-1], dtype=np.int64),
        n_cols=n_cols,
        depths_m=np.array([0.1, 0.25, 0.5, 1.0], dtype=np.float32),
        below_river_tolerance_m=np.float32(1.0),
    )
    # water surface: the river; at 0.5 m the levee and the backswamp behind it (both
    # reached at 0.5 m); at 1 m the valley side
    np.testing.assert_allclose(flooded[0], [2 * 9, 2 * 9, 2 * 27, 2 * 36])
    # dead storage: none below the sill (0.5 m, although the backswamp lies at
    # 0.2 m), then at once the water below the sill: 0.3 m over the backswamp
    # (9 m2) and 0.5 m in the hollow (1 m2), in both rows
    np.testing.assert_allclose(dead[0], [0, 0, 2 * 3.2, 2 * 3.2], rtol=1e-5)


def test_flooded_subpixels() -> None:
    """Subpixels join the water surface over the sill; once reached, they hold their full depth."""
    subpixels = np.array(
        [100.0, 100.0, 100.0, 100.3, 100.3, 100.3, 102.0, 102.0, np.nan],
        dtype=np.float32,
    )

    def flood(height: float, depth: float) -> tuple[int, float]:
        n, dead = _flooded_subpixels(
            subpixels,
            np.float32(100.0),
            np.float32(height),
            np.float32(0.0),
            np.float32(depth),
        )
        return n, float(dead)

    # reached from the river (0 m): own heights, the missing subpixel at 0 m; no
    # dead storage
    assert [flood(0.0, d)[0] for d in (0.1, 0.5, 1.0, 2.0)] == [4, 7, 7, 9]
    assert all(flood(0.0, d)[1] == 0.0 for d in (0.1, 0.5, 1.0, 2.0))
    # behind a sill of 1.5 m: nothing before the water tops the sill
    assert flood(1.5, 1.0) == (0, 0.0)
    # at 2 m all subpixels are in the water surface, and those below the sill hold
    # the water below it: 3 x 1.5 m (at 0 m), 3 x 1.2 m (at 0.3 m), 1.5 m (missing)
    n, dead = flood(1.5, 2.0)
    assert n == 9
    assert dead == pytest.approx(3 * 1.5 + 3 * 1.2 + 1.5, rel=1e-5)
    # land below the river surface is full at the reference level: behind a sill it
    # stores only the water above the surface
    below = np.full(9, 99.0, dtype=np.float32)
    n, dead = _flooded_subpixels(
        below, np.float32(100.0), np.float32(0.5), np.float32(-1.0), np.float32(1.0)
    )
    assert n == 9
    assert float(dead) == pytest.approx(9 * 0.5, rel=1e-5)


def test_main_upstream_segment_ties() -> None:
    """The main upstream segment has the largest upstream area; ties go to the lowest index."""
    downstream = np.array([-1, 0, 0, 0, 1], dtype=np.int64)
    main = _segment_network(downstream).main_upstream(
        uparea=np.array([9.0, 5.0, 5.0, 2.0, 1.0, 0.0])
    )[:-1]
    np.testing.assert_array_equal(main, [1, 4, -1, -1, -1])


def test_downstream_and_upstream_segments() -> None:
    """Segments are linked along the flow path from each segment's outlet.

    Pixels 0 -> 1 -> 2 -> 3 -> 4 -> 5 (pit). River cells: outflow pixel 0 (segment 1),
    outflow pixels 2, 4 (segment 0) and 3 (segment 1 again: the rasterised segments
    interleave); pixel 1 is the outflow of a cell without a river, which the path
    passes through. Segment 1's outlet is pixel 3 (its largest upstream area), from
    where it drains into segment 0; segment 0 drains into no segment. Following every
    cell instead would let segment 0 (pixel 2) drain into segment 1 (pixel 3) and back.
    """
    # one row of six pixels flowing east (D8 code 1) into a pit (0)
    flow_raster = pyflwdir.from_array(
        np.array([[1, 1, 1, 1, 1, 0]], dtype=np.uint8), ftype="d8"
    )
    downstream = _downstream_segment(
        flow_raster=flow_raster,
        outflow_pixels=np.array([0, 2, 3, 4], dtype=np.int64),
        outflow_segment=np.array([1, 0, 1, 0], dtype=np.int64),
        segment_outlet_pixels=np.array([4, 3], dtype=np.int64),
    )
    np.testing.assert_array_equal(downstream, [-1, 0])
    start, segments = _upstream_segments(_segment_network(downstream))
    assert sorted(segments[start[0] : start[1]]) == [0, 1]
    assert list(segments[start[1] : start[2]]) == [1]


def test_extract_1sec_subgrid() -> None:
    """Test _extract_1sec_subgrid subgrid alignment and error handling."""
    dx3, dy3 = 3.0 / 3600.0, -3.0 / 3600.0
    dx1, dy1 = 1.0 / 3600.0, -1.0 / 3600.0

    x3 = 10.0 + (np.arange(4) + 0.5) * dx3
    y3 = 50.0 + (np.arange(4) + 0.5) * dy3
    da3 = xr.DataArray(
        np.zeros((4, 4), dtype=np.float32), coords={"y": y3, "x": x3}, dims=("y", "x")
    )

    # Larger 1-sec DEM covering a wider region
    x1 = 9.998 + (np.arange(20) + 0.5) * dx1
    y1 = 50.002 + (np.arange(20) + 0.5) * dy1
    da1 = xr.DataArray(
        np.arange(400, dtype=np.float32).reshape(20, 20),
        coords={"y": y1, "x": x1},
        dims=("y", "x"),
    )

    extracted = _extract_1sec_subgrid(da1, da3)
    assert extracted.shape == (12, 12)
    assert not np.isnan(extracted).any()

    # Missing coordinates raises ValueError
    da3_nocoords = xr.DataArray(np.zeros((4, 4), dtype=np.float32))
    da1_nocoords = xr.DataArray(np.ones((12, 12), dtype=np.float32))
    with pytest.raises(ValueError, match="missing 'x' or 'y' coordinates"):
        _extract_1sec_subgrid(da1_nocoords, da3_nocoords)

    # Non-overlapping coordinates raises ValueError
    da1_nonoverlapping = xr.DataArray(
        np.ones((20, 20), dtype=np.float32),
        coords={"y": y1 + 100.0, "x": x1 + 100.0},
        dims=("y", "x"),
    )
    with pytest.raises(ValueError, match="does not overlap"):
        _extract_1sec_subgrid(da1_nonoverlapping, da3)

    # Incompatible single-point coordinates raises ValueError
    da1_single = xr.DataArray(
        np.zeros((1, 1), dtype=np.float32),
        coords={"y": [50.0], "x": [10.0]},
        dims=("y", "x"),
    )
    with pytest.raises(ValueError, match="must have length > 1"):
        _extract_1sec_subgrid(da1_single, da3)


def test_setup_floodplains_method() -> None:
    """Test setup_floodplains build method on Hydrography class."""
    elev_vals = np.array(
        [
            [12.0, 5.0, 5.0, 12.0],
            [11.0, 4.0, 4.0, 11.0],
            [10.0, 3.0, 3.0, 10.0],
            [9.0, 2.0, 2.0, 9.0],
        ],
        dtype=np.float32,
    )
    d8_vals = np.array(
        [
            [4, 4, 4, 16],
            [4, 4, 4, 16],
            [4, 4, 4, 16],
            [0, 0, 0, 0],
        ],
        dtype=np.uint8,
    )
    transform = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 0.0)
    coords = {"y": [0.0, -0.01, -0.02, -0.03], "x": [0.0, 0.01, 0.02, 0.03]}

    elev_high_res = xr.DataArray(elev_vals, coords=coords, dims=("y", "x"))
    elev_high_res.rio.write_transform(transform, inplace=True)

    d8_da = xr.DataArray(d8_vals, coords=coords, dims=("y", "x"))
    d8_da.attrs["_FillValue"] = 255
    d8_da.rio.write_transform(transform, inplace=True)

    import pyflwdir

    flw = pyflwdir.from_array(d8_vals, ftype="d8", transform=transform)
    ups_vals = flw.upstream_area(unit="m2").astype(np.float32)
    ups_da = xr.DataArray(ups_vals, coords=coords, dims=("y", "x"))

    dx1, dy1 = 0.01 / 3.0, -0.01 / 3.0
    x1 = 0.0 + (np.arange(12) - 1) * dx1
    y1 = 0.0 + (np.arange(12) - 1) * dy1
    elev_1sec = xr.DataArray(
        np.repeat(np.repeat(elev_vals, 3, axis=0), 3, axis=1),
        coords={"y": y1, "x": x1},
        dims=("y", "x"),
    )

    cell_area = xr.DataArray(
        np.full((2, 2), 4_000_000.0, dtype=np.float32),
        coords={"y": [-0.005, -0.025], "x": [0.005, 0.025]},
        dims=("y", "x"),
    )
    river_len = xr.DataArray(
        np.full((2, 2), 2000.0, dtype=np.float32),
        coords=cell_area.coords,
        dims=cell_area.dims,
    )
    idxs_outflow = xr.DataArray(
        np.array([[5, 7], [13, 15]], dtype=np.int64),
        coords=cell_area.coords,
        dims=cell_area.dims,
    )
    river_ids = xr.DataArray(
        np.array([[-1, 101], [-1, 102]], dtype=np.int32),
        coords=cell_area.coords,
        dims=cell_area.dims,
    )

    mock_model = MagicMock()
    mock_model.logger = logging.getLogger("test")
    mock_model.ldd_scale_factor = 2
    mock_model.other = {
        "DEM/fathomdem": elev_1sec,
        "drainage/original_d8_flow_directions": d8_da,
        "drainage/original_d8_elevation": elev_high_res,
        "drainage/original_d8_upstream_area_m2": ups_da,
    }
    mock_model.grid = {
        "idxs_outflow": idxs_outflow,
        "routing/river_ids": river_ids,
        "routing/river_surface_elevation_m": xr.DataArray(
            np.array([[np.nan, 4.0], [np.nan, 2.0]], dtype=np.float32),
            coords=cell_area.coords,
            dims=cell_area.dims,
        ),
        "cell_area": cell_area,
        "routing/river_length_m": river_len,
    }

    saved_grids: dict[str, xr.DataArray] = {}
    mock_model.set_grid.side_effect = lambda da, name: saved_grids.setdefault(name, da)

    Hydrography.setup_floodplains(mock_model)

    assert "routing/floodplain_side_slope_m_per_m" in saved_grids
    assert "routing/floodplain_profile_widths_m" in saved_grids
    assert "routing/floodplain_storage_areas_m2_per_m" in saved_grids
    assert (
        saved_grids["routing/floodplain_storage_areas_m2_per_m"].shape
        == saved_grids["routing/floodplain_profile_widths_m"].shape
    )
    slope_res = saved_grids["routing/floodplain_side_slope_m_per_m"]
    profile_res = saved_grids["routing/floodplain_profile_widths_m"]
    assert slope_res.shape == (2, 2)
    assert profile_res.shape == (10, 2, 2)

    # Missing DEM raises KeyError
    del mock_model.other["DEM/fathomdem"]
    with pytest.raises(KeyError, match="DEM 'fathomdem' not found"):
        Hydrography.setup_floodplains(mock_model)


AR6_YEARS: np.ndarray = np.arange(2020, 2151, 10)
STATIONS_FILE: str = "geom/gtsm/stations.parquet"


def make_ar6_dataset(
    lon_deg: list[float],
    lat_deg: list[float],
    slope_m_per_year: list[float],
    years: np.ndarray = AR6_YEARS,
    transpose: bool = False,
) -> xr.Dataset:
    """Create a synthetic AR6 dataset with linear sea level change per location.

    The adapter already expresses sea level change in m relative to 2020, so the
    synthetic values are 0 in 2020.

    Args:
        lon_deg: Longitude of each AR6 location (degrees).
        lat_deg: Latitude of each AR6 location (degrees).
        slope_m_per_year: Sea level change rate of each location (m/year).
        years: Years in the dataset.
        transpose: Whether to store the variable as (years, locations).

    Returns:
        Dataset mimicking the structure of the AR6 data read by the data catalog.
    """
    slope: np.ndarray = np.asarray(slope_m_per_year, dtype=float)[:, None]
    values_m: np.ndarray = slope * (years[None, :] - 2020)
    dims: tuple[str, str] = ("locations", "years")
    if transpose:
        values_m = values_m.T
        dims = ("years", "locations")
    return xr.Dataset(
        data_vars={"sea_level_change": (dims, values_m)},
        coords={
            "years": years,
            "lon": ("locations", np.asarray(lon_deg, dtype=float)),
            "lat": ("locations", np.asarray(lat_deg, dtype=float)),
        },
    )


def run_setup_sea_level_projections_ar6(
    ar6: xr.Dataset,
    station_lon_deg: list[float],
    station_lat_deg: list[float],
    station_ids: list[int],
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    projection_quantile: float = 0.5,
) -> tuple[MagicMock, pd.DataFrame]:
    """Run setup_sea_level_projections on a mocked Hydrography object.

    Args:
        ar6: AR6 dataset returned by the mocked data catalog.
        station_lon_deg: Station longitudes (degrees).
        station_lat_deg: Station latitudes (degrees).
        station_ids: Station index values.
        tmp_path: Temporary directory used as working directory.
        monkeypatch: Pytest monkeypatch fixture.
        projection_quantile: Quantile passed to the method.

    Returns:
        The mocked Hydrography object and the table passed to ``set_table``,
        re-indexed by integer year.
    """
    stations_path: Path = tmp_path / "input" / STATIONS_FILE
    stations_path.parent.mkdir(parents=True)
    gpd.GeoDataFrame(
        geometry=gpd.points_from_xy(station_lon_deg, station_lat_deg),
        index=pd.Index(station_ids),
        crs="EPSG:4326",
    ).to_parquet(stations_path)
    monkeypatch.chdir(tmp_path)

    mock_hydrography: MagicMock = MagicMock()
    mock_hydrography.logger = logging.getLogger("test")
    mock_hydrography.files = {"geom": {"water_levels/stations": STATIONS_FILE}}
    mock_hydrography.ssp_rcp = 370
    mock_hydrography.data_catalog.fetch.return_value.read.return_value = ar6

    Hydrography.setup_sea_level_projections(
        mock_hydrography, projection_quantile=projection_quantile
    )

    mock_hydrography.set_table.assert_called_once()
    table: pd.DataFrame = mock_hydrography.set_table.call_args.args[0]
    assert (
        mock_hydrography.set_table.call_args.kwargs["name"]
        == "water_levels/sea_level_rise"
    )

    # Annual values on 1 January of 2000-2100; re-index by year to simplify assertions.
    pd.testing.assert_index_equal(
        table.index,
        pd.DatetimeIndex(pd.date_range("2000-01-01", "2100-01-01", freq="YS")),
        exact=False,
        check_names=False,
        check_freq=False,
    )
    assert isinstance(table.index, pd.DatetimeIndex)
    table.index = pd.Index(table.index.year)
    return mock_hydrography, table


def test_setup_sea_level_projections_ar6_nearest_location_relative_to_2020(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Each station gets the nearest AR6 location, in m relative to 2020, for 2000-2100."""
    ar6: xr.Dataset = make_ar6_dataset(
        lon_deg=[0.0, 90.0, -90.0],
        lat_deg=[0.0, 0.0, 0.0],
        slope_m_per_year=[0.01, 0.02, 0.03],
    )
    mock_hydrography, table = run_setup_sea_level_projections_ar6(
        ar6,
        station_lon_deg=[1.0, 88.0, -91.0],
        station_lat_deg=[1.0, -2.0, 0.5],
        station_ids=[7, 3, 11],
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
        projection_quantile=0.83,
    )

    mock_hydrography.data_catalog.fetch.assert_called_once_with("ar6")
    mock_hydrography.data_catalog.fetch.return_value.read.assert_called_once_with(
        370, 0.83
    )

    assert list(table.index) == list(range(2000, 2101))
    assert list(table.columns) == [7, 3, 11]
    assert not table.isna().any().any()

    # Data is linear in time, so linear interpolation and extrapolation (both before
    # 2020 and, here, within the range) must be exact.
    years: np.ndarray = table.index.to_numpy()
    for station_id, slope_m_per_year in zip([7, 3, 11], [0.01, 0.02, 0.03]):
        expected_m: np.ndarray = slope_m_per_year * (years - 2020)
        np.testing.assert_allclose(table[station_id].to_numpy(), expected_m, atol=1e-12)

    assert (table.loc[2020] == 0.0).all()


def test_setup_sea_level_projections_ar6_interpolates_nonlinear_data(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Values between AR6 time steps are linearly interpolated and 2020 is the reference."""
    years: np.ndarray = np.array([2020, 2050, 2100])
    ar6: xr.Dataset = xr.Dataset(
        {"sea_level_change": (("locations", "years"), [[0.0, 0.3, 1.3]])},
        coords={
            "years": years,
            "lon": ("locations", [10.0]),
            "lat": ("locations", [10.0]),
        },
    )
    _, table = run_setup_sea_level_projections_ar6(
        ar6, [10.0], [10.0], [0], tmp_path, monkeypatch
    )

    assert table.loc[2020, 0] == pytest.approx(0.0)
    assert table.loc[2035, 0] == pytest.approx(0.15)
    assert table.loc[2050, 0] == pytest.approx(0.3)
    assert table.loc[2075, 0] == pytest.approx(0.8)
    assert table.loc[2100, 0] == pytest.approx(1.3)
    # Linear extrapolation backwards using the first segment (300 mm / 30 years)
    assert table.loc[2000, 0] == pytest.approx(-0.2)


def test_setup_sea_level_projections_ar6_extrapolates_beyond_last_year(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Years beyond the last AR6 year are linearly extrapolated."""
    years: np.ndarray = np.array([2020, 2040, 2060])
    ar6: xr.Dataset = xr.Dataset(
        {"sea_level_change": (("locations", "years"), [[0.0, 0.1, 0.3]])},
        coords={
            "years": years,
            "lon": ("locations", [0.0]),
            "lat": ("locations", [0.0]),
        },
    )
    _, table = run_setup_sea_level_projections_ar6(
        ar6, [0.0], [0.0], [0], tmp_path, monkeypatch
    )

    # Last segment slope is 0.2 m / 20 years = 0.01 m/year
    assert table.loc[2060, 0] == pytest.approx(0.3)
    assert table.loc[2100, 0] == pytest.approx(0.7)


def test_setup_sea_level_projections_ar6_uses_great_circle_distance(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Nearest location is found across the antimeridian and near the poles."""
    ar6: xr.Dataset = make_ar6_dataset(
        # Station at 179.9 E is 0.2 degrees from -179.9 but 9.9 degrees from 170.
        lon_deg=[170.0, -179.9, 0.0, 120.0],
        lat_deg=[0.0, 0.0, 89.0, 88.0],
        slope_m_per_year=[0.001, 0.002, 0.003, 0.004],
    )
    _, table = run_setup_sea_level_projections_ar6(
        ar6,
        # Second station: near the pole, 89N/0E is on the sphere much closer than
        # 88N/120E, although 0 and 180 degrees longitude are far apart.
        station_lon_deg=[179.9, 180.0],
        station_lat_deg=[0.0, 89.5],
        station_ids=[0, 1],
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )

    assert table.loc[2030, 0] == pytest.approx(0.002 * 10)
    assert table.loc[2030, 1] == pytest.approx(0.003 * 10)


def test_setup_sea_level_projections_ar6_stations_can_share_location(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Multiple stations mapping to one AR6 location get identical series in station order."""
    ar6: xr.Dataset = make_ar6_dataset(
        lon_deg=[0.0, 50.0],
        lat_deg=[0.0, 0.0],
        slope_m_per_year=[0.005, 0.015],
    )
    _, table = run_setup_sea_level_projections_ar6(
        ar6,
        station_lon_deg=[49.0, 1.0, 51.0, 2.0],
        station_lat_deg=[0.0, 0.0, 0.0, 0.0],
        station_ids=[40, 10, 30, 20],
        tmp_path=tmp_path,
        monkeypatch=monkeypatch,
    )

    assert list(table.columns) == [40, 10, 30, 20]
    np.testing.assert_allclose(table[40], table[30])
    np.testing.assert_allclose(table[10], table[20])
    assert table.loc[2100, 40] == pytest.approx(0.015 * 80)
    assert table.loc[2100, 10] == pytest.approx(0.005 * 80)


def test_setup_sea_level_projections_ar6_handles_transposed_variable(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Variable stored as (years, locations) gives the same result as (locations, years)."""
    lon_deg: list[float] = [0.0, 40.0]
    lat_deg: list[float] = [0.0, 0.0]
    slope_m_per_year: list[float] = [0.002, 0.009]
    station_args: tuple[list[float], list[float], list[int]] = (
        [41.0, 1.0],
        [0.0, 0.0],
        [1, 2],
    )
    _, table_regular = run_setup_sea_level_projections_ar6(
        make_ar6_dataset(
            lon_deg=lon_deg, lat_deg=lat_deg, slope_m_per_year=slope_m_per_year
        ),
        *station_args,
        tmp_path / "a",
        monkeypatch,
    )
    _, table_transposed = run_setup_sea_level_projections_ar6(
        make_ar6_dataset(
            lon_deg=lon_deg,
            lat_deg=lat_deg,
            slope_m_per_year=slope_m_per_year,
            transpose=True,
        ),
        *station_args,
        tmp_path / "b",
        monkeypatch,
    )

    pd.testing.assert_frame_equal(table_regular, table_transposed)


def test_river_cell_surface_elevation() -> None:
    """Routing cells take the profile at their outflow pixel along the river line."""
    # high-resolution grid: 1 row of 9 pixels at 0.001 degree; routing grid: 1 x 3
    high_res_x = (np.arange(9) * 0.001 + 0.0005).astype(np.float64)
    high_res_y = np.array([50.0])
    line = LineString([(x, 50.0) for x in high_res_x])
    rivers = gpd.GeoDataFrame(
        {"hydrography_xy": [[(0, 0), (1, 0), (2, 0)]]},
        index=pd.Index([7], name="COMID"),
        geometry=[line],
        crs=4326,
    )
    distance = np.linspace(0.0, 8 * 0.001 * 111195 * np.cos(np.deg2rad(50.0)), 9)
    profiles = gpd.GeoDataFrame(
        {
            "river_id": 7,
            "distance_m": distance,
            "water_surface_elevation_m": 10.0 - distance / 1000.0,
        },
        geometry=gpd.points_from_xy(high_res_x, np.full(9, 50.0)),
        crs=4326,
    )
    # outflow pixels: last pixel of each routing cell
    idxs_outflow = np.array([2, 5, 8])
    surface = river_cell_surface_elevation(
        rivers, profiles, idxs_outflow, high_res_x, high_res_y, (1, 3)
    )
    expected = 10.0 - distance[[2, 5, 8]] / 1000.0
    np.testing.assert_allclose(surface[0], expected, rtol=1e-6)
    assert (np.diff(surface[0]) < 0).all()


def test_raise_to_downstream() -> None:
    """Cells below their downstream cell are raised to it, along the whole chain."""
    # chain 0 -> 1 -> 2 -> 3 (pit), plus a side cell 4 -> 1
    idxs_ds = np.array([1, 2, 3, 3, 1], dtype=np.int64)
    idxs_seq = np.array([3, 2, 1, 0, 4], dtype=np.int64)  # downstream to upstream
    elevation = np.array([5.0, 2.0, 4.0, 1.0, 3.0], dtype=np.float32)

    raised = raise_to_downstream(elevation, idxs_ds=idxs_ds, idxs_seq=idxs_seq)

    np.testing.assert_array_equal(raised, [5.0, 4.0, 4.0, 1.0, 4.0])
    # input is not modified
    np.testing.assert_array_equal(elevation, [5.0, 2.0, 4.0, 1.0, 3.0])


def test_hillslope_length_from_streams_length() -> None:
    """Hillslope length is half the stream spacing, capped at 1000 m."""
    cell_area = xr.DataArray(np.full(3, 1e6, dtype=np.float32), dims="x")
    streams_length = xr.DataArray(
        np.array([2000.0, 1000.0, 100.0], dtype=np.float32), dims="x"
    )
    hillslope_length = hillslope_length_from_streams_length(streams_length, cell_area)
    np.testing.assert_allclose(hillslope_length.values, [250.0, 500.0, 1000.0])


def test_calculate_dem_floodplain_geometry_without_rivers() -> None:
    """Without routed rivers, cells with a stream still get a floodplain profile."""
    import pyflwdir

    elev_vals = np.array(
        [
            [12.0, 5.0, 5.0, 12.0],
            [11.0, 4.0, 4.0, 11.0],
            [10.0, 3.0, 3.0, 10.0],
            [9.0, 2.0, 2.0, 9.0],
        ],
        dtype=np.float32,
    )
    ldd_vals = np.array(
        [[2, 2, 2, 4], [2, 2, 2, 4], [2, 2, 2, 4], [5, 5, 5, 5]], dtype=np.uint8
    )
    transform = Affine(0.01, 0.0, 0.0, 0.0, -0.01, 0.0)
    elev_high_res = xr.DataArray(
        elev_vals,
        coords={"y": [0.0, -0.01, -0.02, -0.03], "x": [0.0, 0.01, 0.02, 0.03]},
        dims=("y", "x"),
    )
    flw_high_res = pyflwdir.from_array(ldd_vals, ftype="ldd", transform=transform)
    upstream_area_high_res = xr.DataArray(
        flw_high_res.upstream_area(unit="m2").astype(np.float32),
        coords=elev_high_res.coords,
        dims=elev_high_res.dims,
    )
    low_res_coords = {"y": [-0.005, -0.025], "x": [0.005, 0.025]}
    cell_area_low_res = xr.DataArray(
        np.full((2, 2), 4_000_000.0, dtype=np.float32),
        coords=low_res_coords,
        dims=("y", "x"),
    )
    river_length_low_res = xr.full_like(cell_area_low_res, 2000.0)
    idxs_outflow_low_res = xr.DataArray(
        np.array([[5, 7], [13, 15]], dtype=np.int64),
        coords=low_res_coords,
        dims=("y", "x"),
    )
    dx1, dy1 = 0.01 / 3.0, -0.01 / 3.0
    elev_1sec = xr.DataArray(
        np.repeat(np.repeat(elev_vals, 3, axis=0), 3, axis=1),
        coords={"y": (np.arange(12) - 1) * dy1, "x": (np.arange(12) - 1) * dx1},
        dims=("y", "x"),
    )

    side_slope, profile_widths, storage_areas = calculate_dem_floodplain_geometry(
        flow_raster_high_res=flw_high_res,
        elevation_high_res=elev_high_res,
        elevation_1sec=elev_1sec,
        upstream_area_high_res_m2=upstream_area_high_res,
        idxs_outflow_low_res=idxs_outflow_low_res,
        river_raster_low_res=np.full((2, 2), -1, dtype=np.int32),
        river_water_surface_low_res=xr.full_like(cell_area_low_res, np.nan),
        cell_area_low_res=cell_area_low_res,
        river_length_low_res=river_length_low_res,
        ldd_scale_factor=2,
    )

    assert np.isfinite(side_slope.values).all()
    assert np.isfinite(profile_widths.values).all()
    assert (np.diff(profile_widths.values, axis=0) >= 0).all()
    np.testing.assert_allclose(
        storage_areas.values,
        width_profile_areas_m2(profile_widths.values.reshape(10, -1).T).T.reshape(
            profile_widths.shape
        ),
        rtol=1e-6,
    )


def _sword_case() -> tuple[MagicMock, gpd.GeoDataFrame]:
    """Two model rivers and five SWORD reaches near 50 N.

    - river 1 (1000 km2) along 50.000 N, river 2 (50 km2, a tributary) along 50.005 N
      (about 560 m north);
    - SWORD reach 11 (river type 1, 1100 km2) along 50.001 N, next to river 1;
    - SWORD reach 26 (type 6, a ghost reach) on river 1: not a river reach;
    - SWORD reach 41 (type 1, 1000 km2) on river 2: nearest to river 2 but the
      drainage areas differ by a factor of 20, so it is not matched;
    - SWORD reach 51 (type 1) 0.1 degree (about 11 km) south: too far away;
    - SWORD reach 61 (type 1, a canal: lakeflag 2, 55 km2) along river 2: the drainage
      areas agree, but a canal is not a river.

    Returns:
        The data catalog (entry "sword") and the model rivers.
    """
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {"uparea_m2": [1000e6, 50e6]},
        index=pd.Index([1, 2], name="COMID"),
        geometry=[
            LineString([(5.0, 50.0), (5.1, 50.0)]),
            LineString([(5.0, 50.005), (5.1, 50.005)]),
        ],
        crs="EPSG:4326",
    )
    sword: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "reach_id": [11, 26, 41, 51, 61],
            "facc": [1100.0, 1000.0, 1000.0, 1000.0, 55.0],
            "width": [120.0, 300.0, 80.0, 90.0, 45.0],
            "lakeflag": [0, 0, 0, 0, 2],
        },
        geometry=[
            LineString([(5.0, 50.001), (5.1, 50.001)]),
            LineString([(5.0, 50.0), (5.1, 50.0)]),
            LineString([(5.0, 50.005), (5.1, 50.005)]),
            LineString([(5.0, 49.9), (5.1, 49.9)]),
            LineString([(5.0, 50.0051), (5.1, 50.0051)]),
        ],
        crs="EPSG:4326",
    )
    data_catalog: MagicMock = MagicMock()
    data_catalog.fetch.return_value.read.return_value = sword
    return data_catalog, rivers


def test_match_sword_reaches() -> None:
    """SWORD river reaches match the nearest model river with a similar drainage area."""
    data_catalog, rivers = _sword_case()
    reach_ids, reach_lengths, sword = match_sword_reaches(
        data_catalog, rivers, logging.getLogger("test")
    )

    data_catalog.fetch.assert_called_once_with("sword")
    # only river reaches (type 1, no canals) are kept
    assert sorted(sword.index) == [11, 41, 51]
    assert reach_ids.shape == (1, 2)
    # river 1 gets reach 11 over its whole length (about 7.2 km at 50 N)
    assert reach_ids[0, 0] == 11
    assert 6_500.0 < reach_lengths[0, 0] < 8_000.0
    # river 2: reach 41 lies on it, but its drainage area is 20 times larger
    assert reach_ids[0, 1] == -1
    assert np.isnan(reach_lengths[0, 1])


def test_get_SWORD_river_widths_drops_the_pixel_floor() -> None:
    """Widths at or below one Landsat pixel diagonally are not measurements."""
    sword: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {"width": [120.0, 30.0 * np.sqrt(2.0), 48.0]},
        index=pd.Index([11, 21, 31], name="reach_id"),
    )
    assert 30.0 * np.sqrt(2.0) < SWORD_SMALLEST_MEASURED_WIDTH_M < 48.0
    reach_ids: np.ndarray = np.array([[11, 21, -1], [31, -1, -1]], dtype=np.int64)
    widths: np.ndarray = get_SWORD_river_widths(sword, reach_ids)
    np.testing.assert_array_equal(
        widths, [[120.0, np.nan, np.nan], [48.0, np.nan, np.nan]]
    )


def test_extract_dem_subgrid_loads_only_selected_chunks() -> None:
    """Leave DEM chunks outside the selected region unread."""
    import dask.array as da
    from dask import delayed

    def unavailable_block() -> np.ndarray:
        """Represent an out-of-region DEM chunk that must not be read.

        Raises:
            RuntimeError: If the calculation reads outside the selected window.
        """
        raise RuntimeError("Out-of-region DEM chunk was read")

    available: da.Array = da.ones((10, 10), chunks=(10, 10), dtype=np.float32)
    unavailable: da.Array = da.from_delayed(
        delayed(unavailable_block)(), shape=(10, 10), dtype=np.float32
    )
    source: xr.DataArray = xr.DataArray(
        da.block([[available, unavailable], [unavailable, unavailable]]),
        dims=("y", "x"),
        coords={"y": -np.arange(20), "x": np.arange(20)},
    )
    target: xr.DataArray = xr.DataArray(
        np.zeros((2, 2), dtype=np.float32),
        dims=("y", "x"),
        coords={"y": [-1, -4], "x": [1, 4]},
    )
    result: np.ndarray = _extract_1sec_subgrid(source, target)
    np.testing.assert_array_equal(result, np.ones((6, 6), dtype=np.float32))


def test_gdw_checks_after_grid_and_residence_filters(
    monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    """Only keep GDW additions that survive the build and have an active cell.

    Args:
        monkeypatch: Replace the external data catalog with three reservoirs.
        tmp_path: Temporary build report folder.
    """
    from shapely.geometry import box

    mask: xr.DataArray = xr.DataArray(
        [[False, True], [False, False]],
        dims=("y", "x"),
        coords={"x": [0, 1], "y": [1, 0]},
    ).rio.write_crs(4326)
    reservoirs: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "waterbody_id": [1, 2, 3],
            "waterbody_type": [RESERVOIR] * 3,
            "volume_total": [86400.0, 86400.0, 86399.0],
            "average_area": [100.0] * 3,
            "average_discharge": [1.0] * 3,
            "catchment_area_m2": [np.nan] * 3,
        },
        geometry=[
            box(-0.2, 0.8, 0.2, 1.2),
            box(0.8, 0.8, 1.2, 1.2),
            box(-0.2, -0.2, 0.2, 0.2),
        ],
        crs=4326,
    )
    checks: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "waterbody_id": pd.array([1, 2, 3], dtype="Int64"),
            "addition_reason": ["added"] * 3,
            "match_method": ["gdw_polygon"] * 3,
        },
        geometry=reservoirs.geometry,
    )
    monkeypatch.setattr(
        "geb.build.modules.hydrography.load_and_enrich_waterbodies",
        MagicMock(return_value=(reservoirs, checks)),
    )
    builder: MagicMock = MagicMock(
        report_dir=tmp_path, logger=logging.getLogger(__name__)
    )
    builder.grid = {
        "mask": mask,
        "routing/upstream_area_m2": xr.ones_like(mask, dtype=np.float32),
        "routing/river_ids": xr.ones_like(mask, dtype=np.int32),
        "routing/upstream_area_n_cells": xr.ones_like(mask, dtype=np.int32),
        "landsurface/elevation_min_m": xr.ones_like(mask, dtype=np.float32),
    }
    builder.other = {
        "drainage/original_d8_elevation": xr.ones_like(mask, dtype=np.float32)
    }
    Hydrography.setup_waterbodies(builder)
    report: pd.DataFrame = pd.read_csv(tmp_path / "waterbodies" / "gdw_checks.csv")
    assert report.addition_reason.tolist() == ["added", "filtered_out", "filtered_out"]
    assert report.waterbody_id.dropna().tolist() == [1]
    assert builder.set_geom.call_args.args[0].waterbody_id.tolist() == [1]
