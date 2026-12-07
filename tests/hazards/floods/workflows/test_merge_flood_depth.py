"""Tests for merging (subgrid-resolution) flood depth maps chunk by chunk."""

import logging
from pathlib import Path

import geopandas as gpd
import numpy as np
import pytest
import xarray as xr
from shapely.geometry import Polygon, box

from geb.hazards.floods.workflows.utils import ZarrRaster, merge_rasters_max_to_zarr
from geb.workflows.io import create_empty_raster_zarr, read_zarr

LOGGER: logging.Logger = logging.getLogger(__name__)

CRS: int = 32631
PIXEL_SIZE: float = 5.0
X_ORIGIN: float = 500000.0
Y_ORIGIN: float = 5000000.0


def axis(start_index: int, size: int, step: float, origin: float) -> np.ndarray:
    """Pixel centre coordinates of a part of a regular grid.

    Args:
        start_index: Index of the first pixel in the grid.
        size: Number of pixels.
        step: Signed pixel size.
        origin: Coordinate of the edge of pixel 0.

    Returns:
        The pixel centre coordinates.
    """
    return origin + (start_index + np.arange(size) + 0.5) * step


def write_tile(
    path: Path,
    values: np.ndarray,
    x: np.ndarray,
    y: np.ndarray,
    chunk_size: int,
) -> ZarrRaster:
    """Writes a raster as a sparse zarr: all-NaN chunks are not stored.

    Args:
        path: Path of the zarr file.
        values: The raster values in (y, x) order.
        x: The x coordinates.
        y: The y coordinates.
        chunk_size: Chunk size of the zarr.

    Returns:
        A handle to the written raster.
    """
    target = create_empty_raster_zarr(
        path=path, name=path.stem, x=x, y=y, crs=CRS, chunk_size=chunk_size
    )
    for row_start in range(0, values.shape[0], chunk_size):
        for col_start in range(0, values.shape[1], chunk_size):
            block = values[
                row_start : row_start + chunk_size, col_start : col_start + chunk_size
            ]
            if not np.isnan(block).all():
                target[
                    row_start : row_start + block.shape[0],
                    col_start : col_start + block.shape[1],
                ] = block
    return ZarrRaster(path)


def random_flood_depth(
    rng: np.random.Generator, shape: tuple[int, int], dry_fraction: float = 0.6
) -> np.ndarray:
    """Random flood depths with dry (NaN) pixels and a fully dry band.

    Args:
        rng: Random number generator.
        shape: Shape of the raster.
        dry_fraction: Fraction of pixels that is dry.

    Returns:
        The flood depths (float32).
    """
    values = rng.random(shape).astype(np.float32)
    values[rng.random(shape) < dry_fraction] = np.nan
    values[:, shape[1] // 3 : shape[1] // 2] = np.nan
    return values


def create_tiles(
    tmp_path: Path, y_step: float, chunk_size: int = 16
) -> tuple[list[ZarrRaster], list[xr.DataArray]]:
    """Creates three overlapping, aligned flood depth maps.

    Args:
        tmp_path: Directory for the zarr files.
        y_step: Signed pixel size along y (positive: south-up as SFINCS).
        chunk_size: Chunk size of the tiles.

    Returns:
        The tiles and the same rasters as in-memory DataArrays.
    """
    rng = np.random.default_rng(42)
    # (first row, first column, rows, columns) in a common grid
    layout = [(0, 0, 70, 90), (40, 55, 50, 60), (100, 5, 20, 30)]
    tiles: list[ZarrRaster] = []
    arrays: list[xr.DataArray] = []
    for i, (row, col, n_rows, n_cols) in enumerate(layout):
        values = random_flood_depth(rng, (n_rows, n_cols))
        x = axis(col, n_cols, PIXEL_SIZE, X_ORIGIN)
        y = axis(row, n_rows, y_step, Y_ORIGIN)
        tiles.append(write_tile(tmp_path / f"tile_{i}.zarr", values, x, y, chunk_size))
        arrays.append(
            xr.DataArray(values, coords={"y": y, "x": x}, dims=("y", "x"))
            .rio.write_crs(CRS)
            .rio.write_nodata(np.nan)
        )
    return tiles, arrays


def reference_merge(arrays: list[xr.DataArray], y_step: float) -> xr.DataArray:
    """Cell-wise maximum of the rasters, ignoring NaN, computed in memory.

    Args:
        arrays: The rasters.
        y_step: Signed pixel size along y.

    Returns:
        The merged raster on the union of the grids.
    """
    x_index = np.round(
        (np.concatenate([a.x.values for a in arrays]) - X_ORIGIN) / PIXEL_SIZE - 0.5
    ).astype(int)
    y_index = np.round(
        (np.concatenate([a.y.values for a in arrays]) - Y_ORIGIN) / y_step - 0.5
    ).astype(int)
    x_start, y_start = x_index.min(), y_index.min()
    n_cols = x_index.max() - x_start + 1
    n_rows = y_index.max() - y_start + 1
    output = np.full((n_rows, n_cols), np.nan, dtype=np.float32)
    for array in arrays:
        col = int(round((array.x.values[0] - X_ORIGIN) / PIXEL_SIZE - 0.5)) - x_start
        row = int(round((array.y.values[0] - Y_ORIGIN) / y_step - 0.5)) - y_start
        window = output[row : row + array.shape[0], col : col + array.shape[1]]
        np.fmax(window, array.values, out=window)
    return (
        xr.DataArray(
            output,
            coords={
                "y": axis(y_start, n_rows, y_step, Y_ORIGIN),
                "x": axis(x_start, n_cols, PIXEL_SIZE, X_ORIGIN),
            },
            dims=("y", "x"),
        )
        .rio.write_crs(CRS)
        .rio.write_nodata(np.nan)
    )


@pytest.mark.parametrize("y_step", [PIXEL_SIZE, -PIXEL_SIZE])
@pytest.mark.parametrize("chunk_size", [16, 25, 1000])
def test_merge_rasters_max_to_zarr(
    tmp_path: Path, y_step: float, chunk_size: int
) -> None:
    """The merged map is the cell-wise maximum on the union of the grids.

    Chunks of the output without data are not stored.
    """
    tiles, arrays = create_tiles(tmp_path, y_step)
    expected = reference_merge(arrays, y_step)

    output_path = tmp_path / "flood_maps" / "10.zarr"
    merged = merge_rasters_max_to_zarr(
        tiles, output_path, logger=LOGGER, chunk_size=chunk_size, n_workers=4
    )

    np.testing.assert_array_equal(merged.x.values, expected.x.values)
    np.testing.assert_array_equal(merged.y.values, expected.y.values)
    np.testing.assert_array_equal(merged.values, expected.values)
    assert merged.dtype == np.float32
    assert merged.rio.crs.to_epsg() == CRS
    assert np.isnan(merged.attrs["_FillValue"])
    # the temporary output is moved into place
    assert not (tmp_path / "flood_maps" / ".10.tmp.zarr").exists()

    reread = read_zarr(output_path)
    np.testing.assert_array_equal(reread.values, expected.values)
    if chunk_size == 16:
        # the gap between the tiles (and the dry band) has no data and is not stored
        target = ZarrRaster(output_path).open_array()
        assert 0 < target.nchunks_initialized < target.nchunks


@pytest.mark.parametrize("y_step", [PIXEL_SIZE, -PIXEL_SIZE])
@pytest.mark.parametrize("chunk_size", [16, 1000])
def test_merge_rasters_max_to_zarr_clip(
    tmp_path: Path, y_step: float, chunk_size: int
) -> None:
    """Clipping to geometries gives the same result as `rio.clip` of the merged map."""
    tiles, arrays = create_tiles(tmp_path, y_step)
    expected = reference_merge(arrays, y_step)

    x_min, x_max = float(expected.x.min()), float(expected.x.max())
    y_min, y_max = float(expected.y.min()), float(expected.y.max())
    width, height = x_max - x_min, y_max - y_min
    # a triangle and a box, partly outside the merged map, in another CRS
    geometries = gpd.GeoSeries(
        [
            Polygon(
                [
                    (x_min + 0.1 * width, y_min + 0.05 * height),
                    (x_min + 0.9 * width, y_min + 0.3 * height),
                    (x_min + 0.3 * width, y_min + 0.8 * height),
                ]
            ),
            box(
                x_min + 0.6 * width,
                y_min + 0.6 * height,
                x_max + 100.0,
                y_max - 0.1 * height,
            ),
        ],
        crs=CRS,
    ).to_crs(4326)
    expected = expected.rio.clip(list(geometries), geometries.crs, invert=False)

    merged = merge_rasters_max_to_zarr(
        tiles,
        tmp_path / "merged.zarr",
        logger=LOGGER,
        clip_geometries=geometries,
        chunk_size=chunk_size,
        n_workers=4,
    )

    # rio.clip crops to the pixels inside the geometries, the merge to the pixels
    # within the bounds of the geometries: the merged map can be larger, but only
    # by pixels without data
    assert np.isin(expected.x.values, merged.x.values).all()
    assert np.isin(expected.y.values, merged.y.values).all()
    assert merged.shape[0] - expected.shape[0] <= 2
    assert merged.shape[1] - expected.shape[1] <= 2
    np.testing.assert_array_equal(
        merged.sel(x=expected.x, y=expected.y).values, expected.values
    )
    assert int(merged.notnull().sum()) == int(expected.notnull().sum())
    assert int(merged.notnull().sum()) > 0


def test_merge_rasters_max_to_zarr_single_tile(tmp_path: Path) -> None:
    """A single map is copied as is, also when the output already exists."""
    tiles, arrays = create_tiles(tmp_path, PIXEL_SIZE)
    output_path = tmp_path / "merged.zarr"
    for _ in range(2):
        merged = merge_rasters_max_to_zarr(
            tiles[:1], output_path, logger=LOGGER, chunk_size=16
        )
        np.testing.assert_array_equal(merged.values, arrays[0].values)
        np.testing.assert_array_equal(merged.x.values, arrays[0].x.values)
        np.testing.assert_array_equal(merged.y.values, arrays[0].y.values)


def test_merge_rasters_max_to_zarr_not_aligned(tmp_path: Path) -> None:
    """Maps that are not on a common grid are merged in memory, with a warning."""
    rng = np.random.default_rng(0)
    values = [random_flood_depth(rng, (20, 30)) for _ in range(2)]
    tiles = [
        write_tile(
            tmp_path / "a.zarr",
            values[0],
            axis(0, 30, PIXEL_SIZE, X_ORIGIN),
            axis(0, 20, -PIXEL_SIZE, Y_ORIGIN),
            chunk_size=16,
        ),
        # shifted by half a pixel
        write_tile(
            tmp_path / "b.zarr",
            values[1],
            axis(0, 30, PIXEL_SIZE, X_ORIGIN + PIXEL_SIZE / 2),
            axis(0, 20, -PIXEL_SIZE, Y_ORIGIN),
            chunk_size=16,
        ),
    ]
    with pytest.warns(UserWarning, match="not on a common aligned grid"):
        merged = merge_rasters_max_to_zarr(tiles, tmp_path / "merged.zarr", LOGGER)
    assert merged.shape[0] == 20
    assert merged.shape[1] >= 30
    # same y orientation as the inputs
    assert merged.y.values[0] > merged.y.values[-1]
