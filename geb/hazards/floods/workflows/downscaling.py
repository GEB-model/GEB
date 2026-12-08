"""Fast, parallel replacement for hydromt-sfincs' file-based flood map downscaling.

hydromt-sfincs' `downscale_floodmap` (with the subgrid elevation as a file) processes
the subgrid raster block by block in one thread: it reads every block, also where
the model is dry, resamples the water level of the whole grid onto each block, and
opens, writes and closes the output file for each block. For a fine subgrid over a
large basin (e.g. 1 m pixels over the Meuse) this takes more than an hour.

`downscale_flood_depth` computes the flood depth as the water level of each pixel's
own cell minus the subgrid elevation, kept where deeper than the minimum depth. This
is the flat water level per cell that SFINCS' subgrid tables assume. (hydromt-sfincs
interpolates the water level bilinearly between cell centres, with dry cells as
no data, so that every pixel within half a cell of a dry cell stays dry: flood
edges shrink by up to half a cell and rivers one cell wide lose most of their water.
In July 2021 tests on the Meuse, the own-cell level gave a CSI 0.3-1.7 percentage
points higher.) Further:

- only blocks with wet cells are read and written; the other chunks of the output
  are not stored and read as no data;
- blocks are processed in parallel threads (rasterio, numpy and the zarr compressor
  release the GIL), each block being one chunk of the output zarr, so that the flood
  map is written once, directly in GEB's zarr format;
- optionally, the flood depth is aggregated to a coarser output resolution (e.g.,
  that of the DEM when the subgrid is finer than the DEM) before it is written.
"""

from __future__ import annotations

import logging
import os
import threading
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import rasterio
import xarray as xr
from affine import Affine
from rasterio.windows import Window

from geb.workflows.io import create_empty_raster_zarr

# blocks (and output chunks) are multiples of this size, in pixels
_BLOCK_SIZE_MULTIPLE: int = 256


def downscale_flood_depth(
    water_level: xr.DataArray,
    subgrid_elevation_path: Path,
    minimum_flood_depth: float,
    output_path: Path,
    logger: logging.Logger,
    output_pixels_per_cell: int | None = None,
    minimum_wet_fraction: float = 0.5,
    block_size_pixels: int = 4096,
    compression_level: int = 18,
    n_workers: int | None = None,
) -> None:
    """Downscales the water level of a regular SFINCS grid to a flood depth map.

    Each pixel gets the water level of its own cell. The subgrid raster must be
    aligned with the grid (an integer number of pixels per cell).

    The flood depth is computed at the resolution of the subgrid. Optionally, it is
    then aggregated to a coarser output resolution (e.g., that of the DEM, when the
    subgrid is finer than the DEM), so that the (much larger) map at subgrid
    resolution is never written. An output pixel is flooded when at least
    `minimum_wet_fraction` of its subgrid pixels with elevation data are flooded; its
    depth is then the mean depth of its flooded subgrid pixels.

    Args:
        water_level: Water level per grid cell (m), NaN in dry or inactive cells,
            with the grid's coordinates and CRS.
        subgrid_elevation_path: Path to the subgrid elevation GeoTIFF
            (dep_subgrid.tif).
        minimum_flood_depth: Subgrid pixels with a smaller depth (m) are not flooded
            (NaN).
        output_path: Path of the flood depth zarr to write (GEB's zarr format, as
            written by `geb.workflows.io.write_zarr`; the array is named after the
            file).
        logger: Logger for progress messages.
        output_pixels_per_cell: Number of output pixels per grid cell along each
            axis. Must divide the number of subgrid pixels per cell. None: the output
            has the resolution of the subgrid.
        minimum_wet_fraction: Minimum fraction (0-1] of the subgrid pixels (with
            elevation data) of an output pixel that must be flooded for the output
            pixel to be flooded. Only used when the output is coarser than the
            subgrid.
        block_size_pixels: Bounds the number of subgrid pixels processed at once per
            thread to about block_size_pixels squared. Without aggregation, it is
            also the chunk size of the output, rounded to a multiple of 256.
        compression_level: Zstandard compression level of the output.
        n_workers: Number of threads; default: the CPUs available to this process.

    Raises:
        ValueError: If the subgrid raster is not aligned with the grid, if
            output_pixels_per_cell does not divide the number of subgrid pixels per
            cell, or if minimum_wet_fraction is not in (0, 1].
    """
    if n_workers is None:
        n_workers = len(os.sched_getaffinity(0))
    if not 0.0 < minimum_wet_fraction <= 1.0:
        raise ValueError("minimum_wet_fraction must be in (0, 1]")
    start_time: float = time.perf_counter()

    level: np.ndarray = np.asarray(water_level.values, dtype=np.float32)
    n_rows, n_cols = level.shape
    grid_transform: Affine = water_level.rio.transform(recalc=True)

    with rasterio.open(subgrid_elevation_path) as src:
        height, width = src.height, src.width
        subgrid_transform: Affine = src.transform
        subgrid_crs = src.crs
        elevation_nodata = src.nodata
    pixels_per_cell: int = width // n_cols
    expected_transform: Affine = grid_transform * Affine.scale(1 / pixels_per_cell)
    if (
        width != n_cols * pixels_per_cell
        or height != n_rows * pixels_per_cell
        or not subgrid_transform.almost_equals(expected_transform, precision=1e-9)
    ):
        raise ValueError(
            "The subgrid elevation raster is not aligned with the SFINCS grid"
        )

    if output_pixels_per_cell is None:
        output_pixels_per_cell = pixels_per_cell
    if output_pixels_per_cell <= 0 or pixels_per_cell % output_pixels_per_cell != 0:
        raise ValueError(
            f"The number of output pixels per cell ({output_pixels_per_cell}) must "
            f"divide the number of subgrid pixels per cell ({pixels_per_cell})"
        )
    # subgrid pixels per output pixel, along each axis
    factor: int = pixels_per_cell // output_pixels_per_cell
    out_height: int = height // factor
    out_width: int = width // factor
    out_transform: Affine = subgrid_transform * Affine.scale(factor)

    # Output chunks are multiples of 256 output pixels. Each chunk is processed in
    # strips of rows, so that a strip has at most about block_size_pixels**2
    # subgrid pixels (as many as one block without aggregation).
    chunk_size: int = max(
        _BLOCK_SIZE_MULTIPLE,
        block_size_pixels // factor // _BLOCK_SIZE_MULTIPLE * _BLOCK_SIZE_MULTIPLE,
    )
    strip_rows: int = max(1, block_size_pixels**2 // (chunk_size * factor * factor))

    # output chunks with wet cells, in output pixels
    wet: np.ndarray = np.isfinite(level)
    blocks: list[tuple[int, int, int, int]] = []
    for row_start in range(0, out_height, chunk_size):
        row_end: int = min(row_start + chunk_size, out_height)
        cell_row_start: int = row_start // output_pixels_per_cell
        cell_row_end: int = -(-row_end // output_pixels_per_cell)
        for col_start in range(0, out_width, chunk_size):
            col_end: int = min(col_start + chunk_size, out_width)
            cell_col_start: int = col_start // output_pixels_per_cell
            cell_col_end: int = -(-col_end // output_pixels_per_cell)
            if wet[cell_row_start:cell_row_end, cell_col_start:cell_col_end].any():
                blocks.append((row_start, row_end, col_start, col_end))
    total_blocks: int = -(-out_height // chunk_size) * -(-out_width // chunk_size)
    resolution_message: str = (
        f", aggregated from {factor} x {factor} subgrid pixels per output pixel"
        if factor > 1
        else ""
    )
    logger.info(
        f"Downscaling flood depth: {len(blocks)} of {total_blocks} blocks of "
        f"{chunk_size} x {chunk_size} output pixels have wet cells"
        f"{resolution_message}, {n_workers} threads"
    )

    local = threading.local()
    # all opened datasets, closed when the blocks are done
    opened_datasets: list[rasterio.io.DatasetReader] = []

    def elevation_source() -> rasterio.io.DatasetReader:
        """Subgrid elevation dataset, one per thread (datasets are not thread-safe).

        Returns:
            The opened dataset.
        """
        dataset = getattr(local, "dataset", None)
        if dataset is None:
            dataset = rasterio.open(subgrid_elevation_path)
            local.dataset = dataset
            opened_datasets.append(dataset)
        return dataset

    def subgrid_depth(
        row_start: int, row_end: int, col_start: int, col_end: int
    ) -> tuple[np.ndarray, np.ndarray] | None:
        """Flood depth and elevation data mask of a window of subgrid pixels.

        Args:
            row_start: First subgrid pixel row.
            row_end: Subgrid pixel row after the last.
            col_start: First subgrid pixel column.
            col_end: Subgrid pixel column after the last.

        Returns:
            The flood depth (m, NaN where not flooded) and whether each pixel has
            elevation data, or None if the window has no elevation data.
        """
        window = Window.from_slices((row_start, row_end), (col_start, col_end))
        elevation: np.ndarray = (
            elevation_source().read(1, window=window).astype(np.float32)
        )
        if elevation_nodata is not None and not np.isnan(elevation_nodata):
            elevation[elevation == elevation_nodata] = np.nan
        has_elevation: np.ndarray = np.isfinite(elevation)
        if not has_elevation.any():
            return None

        # water level of each pixel's own cell
        level_on_pixels: np.ndarray = level[
            np.arange(row_start, row_end)[:, np.newaxis] // pixels_per_cell,
            np.arange(col_start, col_end)[np.newaxis, :] // pixels_per_cell,
        ]
        with np.errstate(invalid="ignore"):
            depth: np.ndarray = level_on_pixels - elevation
            depth = np.where(depth > minimum_flood_depth, depth, np.float32(np.nan))
        return depth, has_elevation

    def aggregate(depth: np.ndarray, has_elevation: np.ndarray) -> np.ndarray:
        """Aggregates subgrid flood depths to output pixels of factor x factor pixels.

        Args:
            depth: Flood depth of the subgrid pixels (m, NaN where not flooded); the
                shape is a multiple of factor.
            has_elevation: Whether each subgrid pixel has elevation data.

        Returns:
            The mean depth of the flooded subgrid pixels of each output pixel, NaN
            where less than minimum_wet_fraction of its subgrid pixels with elevation
            data are flooded.
        """
        rows: int = depth.shape[0] // factor
        cols: int = depth.shape[1] // factor
        is_flooded: np.ndarray = np.isfinite(depth)
        n_flooded: np.ndarray = is_flooded.reshape(rows, factor, cols, factor).sum(
            axis=(1, 3)
        )
        n_with_elevation: np.ndarray = has_elevation.reshape(
            rows, factor, cols, factor
        ).sum(axis=(1, 3))
        depth_sum: np.ndarray = (
            np.where(is_flooded, depth, np.float32(0))
            .reshape(rows, factor, cols, factor)
            .sum(axis=(1, 3), dtype=np.float64)
        )
        is_wet: np.ndarray = (n_flooded > 0) & (
            n_flooded >= minimum_wet_fraction * n_with_elevation
        )
        with np.errstate(invalid="ignore", divide="ignore"):
            mean_depth: np.ndarray = depth_sum / n_flooded
        return np.where(is_wet, mean_depth, np.nan).astype(np.float32)

    def process_block(block: tuple[int, int, int, int]) -> np.ndarray | None:
        """Flood depth of one output chunk.

        Args:
            block: Output pixel rows and columns (start, end, start, end) of the
                chunk.

        Returns:
            Flood depth (m, NaN where not flooded), or None if nothing is flooded.
        """
        row_start, row_end, col_start, col_end = block
        output: np.ndarray = np.full(
            (row_end - row_start, col_end - col_start), np.nan, dtype=np.float32
        )
        for strip_start in range(row_start, row_end, strip_rows):
            strip_end: int = min(strip_start + strip_rows, row_end)
            result = subgrid_depth(
                strip_start * factor,
                strip_end * factor,
                col_start * factor,
                col_end * factor,
            )
            if result is None:
                continue
            depth, has_elevation = result
            output[strip_start - row_start : strip_end - row_start] = (
                aggregate(depth, has_elevation) if factor > 1 else depth
            )
        if np.isnan(output).all():
            return None
        return output

    # empty zarr array (chunks are only stored when written)
    x: np.ndarray = out_transform.c + (np.arange(out_width) + 0.5) * out_transform.a
    y: np.ndarray = out_transform.f + (np.arange(out_height) + 0.5) * out_transform.e
    target = create_empty_raster_zarr(
        path=output_path,
        name=output_path.stem,
        x=x,
        y=y,
        crs=subgrid_crs,
        chunk_size=chunk_size,
        compression_level=compression_level,
    )

    def process_and_write(block: tuple[int, int, int, int]) -> bool:
        """Computes and writes the flood depth of one output chunk.

        Args:
            block: Output pixel rows and columns (start, end, start, end) of the
                chunk.

        Returns:
            Whether the chunk has flooding.
        """
        depth: np.ndarray | None = process_block(block)
        if depth is None:
            return False
        row_start, row_end, col_start, col_end = block
        target[row_start:row_end, col_start:col_end] = depth
        return True

    n_flooded: int = 0
    try:
        with ThreadPoolExecutor(max_workers=n_workers) as executor:
            n_done: int = 0
            next_report: int = 1
            for has_flooding in executor.map(process_and_write, blocks):
                n_flooded += int(has_flooding)
                n_done += 1
                if n_done >= next_report or n_done == len(blocks):
                    logger.info(
                        f"Downscaled blocks: {n_done}/{len(blocks)} "
                        f"({time.perf_counter() - start_time:.0f} s)"
                    )
                    next_report = n_done + max(1, len(blocks) // 20)
    finally:
        for dataset in opened_datasets:
            dataset.close()
    logger.info(
        f"Flood depth written: {n_flooded} blocks with flooding "
        f"({time.perf_counter() - start_time:.0f} s in total)"
    )
