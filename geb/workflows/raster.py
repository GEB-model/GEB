"""Some raster utility functions that are not included in major raster processing libraries but used in multiple places in GEB."""

import math
from collections.abc import Generator, Hashable, Mapping
from contextlib import contextmanager, nullcontext
from pathlib import Path
from typing import Any, Literal, Sequence, cast, overload

import dask.array as dask_array
import geopandas as gpd
import numba
import numpy as np
import numpy.typing as npt
import xarray as xr
import xarray_regrid
from affine import Affine
from numba import njit, prange
from pyresample.geometry import AreaDefinition
from pyresample.gradient import (
    block_bilinear_interpolator,
    block_nn_interpolator,
    gradient_resampler_indices_block,
)
from pyresample.resampler import resample_blocks
from rasterio.features import rasterize
from rioxarray.raster_array import RasterArray
from scipy.interpolate import griddata
from shapely.geometry import Polygon
from shapely.geometry.base import BaseGeometry
from xarray.core.coordinates import DataArrayCoordinates

from geb.geb_types import (
    ArrayWithScalar,
    ThreeDArrayWithScalar,
    TwoDArrayBool,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
    TwoDArrayWithScalar,
)
from geb.numba_config import NUMBA_CACHE
from geb.workflows.io import read_zarr, write_zarr


@overload
def decompress_with_mask(
    array: TwoDArrayWithScalar,
    mask: TwoDArrayBool,
    fillvalue: int | float | None = None,
) -> ThreeDArrayWithScalar: ...


@overload
def decompress_with_mask(
    array: ArrayWithScalar, mask: TwoDArrayBool, fillvalue: int | float | None = None
) -> TwoDArrayWithScalar: ...


def decompress_with_mask(
    array: TwoDArrayWithScalar | ArrayWithScalar,
    mask: TwoDArrayBool,
    fillvalue: int | float | None = None,
) -> ThreeDArrayWithScalar | TwoDArrayWithScalar:
    """Decompress array.

    Args:
        array: Compressed array.
        mask: Mask used for compression. True values are masked out.
        fillvalue: Value to use for masked values. If None, uses NaN for float arrays and 0 for int arrays.

    Returns:
        array: Decompressed array.

    Raises:
        ValueError: If array is not 1D or 2D.
    """
    if fillvalue is None:
        if array.dtype in (np.float32, np.float64):
            fillvalue = np.nan
        else:
            fillvalue = 0
    outmap_flat = np.full(mask.size, fillvalue, dtype=array.dtype)
    if array.ndim == 1:
        output_shape: tuple[int, int] = mask.shape
        outmap_flat[~mask.ravel()] = array
        outmap = outmap_flat.reshape(output_shape)

    elif array.ndim == 2:
        array = cast(TwoDArrayWithScalar[Any], array)
        assert array.shape[1] == mask.size - mask.sum()
        outmap_flat = np.broadcast_to(
            outmap_flat, (array.shape[0], outmap_flat.size)
        ).copy()
        output_shape: tuple[int, int, int] = (
            array.shape[0],
            mask.shape[0],
            mask.shape[1],
        )
        outmap_flat[..., ~mask.ravel()] = array
        outmap = outmap_flat.reshape(output_shape)
    else:
        raise ValueError("Array must be 1D or 2D")

    return outmap


@njit(cache=NUMBA_CACHE)
def pixel_to_coord(
    px: int | np.integer,
    py: int | np.integer,
    gt: tuple[float, float, float, float, float, float],
) -> tuple[float, float]:
    """Converts pixel (x, y) to coordinate (lon, lat) for given geotransformation.

    Uses the upper left corner of the pixel. To use the center, add 0.5 to input pixel.

    Args:
        px: The pixel x coordinate.
        py: The pixel y coordinate.
        gt: The geotransformation. Must be unrotated.

    Returns:
        array: the coordinate (lon, lat)

    Raises:
        ValueError: If the geotransformation indicates a rotated map.
    """
    if gt[2] + gt[4] == 0:
        lon = px * gt[1] + gt[0]
        lat = py * gt[5] + gt[3]
        return float(lon), float(lat)
    else:
        raise ValueError("Cannot convert rotated maps")


@njit(cache=NUMBA_CACHE, parallel=True)
def pixels_to_coords(
    pixels: np.ndarray, gt: tuple[float, float, float, float, float, float]
) -> np.ndarray:
    """Converts pixels (x, y) to coordinates (lon, lat) for given geotransformation.

    Uses the upper left corner of the pixels. To use the centers, add 0.5 to input pixels.

    Args:
        pixels: The pixels (x, y) that need to be transformed to coordinates (shape: n, 2).
        gt: The geotransformation. Must be unrotated.

    Returns:
        The coordinates (lon, lat) with shape (n, 2).

    Raises:
        ValueError: If the geotransformation indicates a rotated map.
    """
    assert pixels.shape[1] == 2
    if gt[2] + gt[4] == 0:
        coords = np.empty(pixels.shape, dtype=np.float64)
        for i in prange(coords.shape[0]):
            coords[i, 0] = pixels[i, 0] * gt[1] + gt[0]
            coords[i, 1] = pixels[i, 1] * gt[5] + gt[3]
        return coords
    else:
        raise ValueError("Cannot convert rotated maps")


@njit(parallel=False, cache=NUMBA_CACHE)
def sample_from_map(
    array: np.ndarray,
    coords: np.ndarray,
    gt: tuple[float, float, float, float, float, float],
    out_of_bounds_value: float | int | bool | None = None,
    sample_closest_valid_value: bool = False,
) -> np.ndarray:
    """Sample coordinates from a map. Can handle multiple dimensions.

    For the ssp_map, if the sampled value is nan, it will look for the closest valid value.

    Args:
        array: The map to sample from (2+n dimensions).
        coords: The coordinates used to sample (shape: m, 2).
        gt: The geotransformation. Must be unrotated.
        out_of_bounds_value: The value to return for coordinates that are out of bounds. If None, an error will be raised.
        sample_closest_valid_value: If True, fill missing values by searching for the nearest valid
            nearby cell.

    Returns:
        The values at each coordinate.

    Raises:
        IndexError: If a coordinate is out of bounds and out_of_bounds_value is None.
        ValueError: If the geotransformation indicates a rotated map.
    """
    if not (gt[2] == 0 and gt[4] == 0):
        raise ValueError("Cannot sample from rotated maps")

    size = coords.shape[0]
    rows = array.shape[-2]
    columns = array.shape[-1]
    x_offset = gt[0]
    y_offset = gt[3]
    x_step = gt[1]
    y_step = gt[5]
    values = np.empty((size,) + array.shape[:-2], dtype=array.dtype)

    for i in prange(size):  # ty: ignore[not-iterable]
        y_idx = int(np.floor((coords[i, 1] - y_offset) / y_step))
        x_idx = int(np.floor((coords[i, 0] - x_offset) / x_step))

        if not (0 <= y_idx < rows and 0 <= x_idx < columns):
            if out_of_bounds_value is None:
                raise IndexError("Coordinate is out of bounds for array")
            values[i] = out_of_bounds_value
            continue

        # Keep all layers aligned by sampling them from the same cell.
        sampled_values = array[..., y_idx, x_idx]
        values[i] = sampled_values

        if sample_closest_valid_value:
            if np.any(np.isnan(sampled_values)):
                closest_distance = rows * rows + columns * columns + 1

                # Expanding perimeter searches find nearby candidates without scanning
                # the whole raster when a valid cell is close.
                for radius in range(1, max(rows, columns)):
                    for row_offset in range(-radius, radius + 1):
                        for column_offset in range(-radius, radius + 1):
                            # Skip interior cells; they were checked on earlier rings.
                            if (
                                abs(row_offset) != radius
                                and abs(column_offset) != radius
                            ):
                                continue

                            candidate_y = y_idx + row_offset
                            candidate_x = x_idx + column_offset
                            if not (
                                0 <= candidate_y < rows and 0 <= candidate_x < columns
                            ):
                                continue

                            candidate_values = array[..., candidate_y, candidate_x]
                            if np.any(np.isnan(candidate_values)):
                                continue

                            distance = (
                                row_offset * row_offset + column_offset * column_offset
                            )
                            if distance < closest_distance:
                                closest_distance = distance
                                values[i] = candidate_values

                    # Cells beyond this ring cannot be closer than the candidate found.
                    if closest_distance <= (radius + 1) * (radius + 1):
                        break

    return values


@njit(
    parallel=True,
    cache=NUMBA_CACHE,
)
def write_to_array(
    array: np.ndarray,
    values: np.ndarray,
    coords: np.ndarray,
    gt: tuple[float, float, float, float, float, float],
    parallel: bool = False,
) -> np.ndarray:
    """Write values using coordinates to a map.

    If multiple coordinates map to a single cell, the values are added.
    Parallel processing is achieved by each thread writing to its own sub-array
    to avoid race conditions, followed by a final summation.

    Args:
        array: The 2-dimensional array to write to.
        values: The values to write (shape: n).
        coords: The coordinates of the values (shape: n, 2).
        gt: The geotransformation. Must be unrotated.
        parallel: Whether to use parallel processing. Uses more memory but can be much faster for large arrays and many coordinates.

    Returns:
        The array with the values added (operation is inplace).
    """
    assert values.size == coords.shape[0]
    assert gt[2] + gt[4] == 0
    size = values.size
    x_offset = gt[0]
    y_offset = gt[3]
    x_step = gt[1]
    y_step = gt[5]

    if parallel:
        # Get the number of threads Numba will use
        num_threads = numba.get_num_threads()
        # Create an array of sub-arrays, one for each thread
        # Shape: (num_threads, rows, cols)
        sub_arrays = np.zeros(
            (num_threads, array.shape[0], array.shape[1]), dtype=array.dtype
        )

        # Parallel loop where each thread writes to its own sub-array
        for i in prange(size):
            thread_id = numba.get_thread_id()
            y_idx = int((coords[i, 1] - y_offset) / y_step)
            x_idx = int((coords[i, 0] - x_offset) / x_step)
            sub_arrays[thread_id, y_idx, x_idx] += values[i]

        # Sum all sub-arrays into the final array
        for t in range(num_threads):
            array += sub_arrays[t]

    else:
        for i in range(size):
            y_idx = int((coords[i, 1] - y_offset) / y_step)
            x_idx = int((coords[i, 0] - x_offset) / x_step)
            array[y_idx, x_idx] += values[i]

    return array


@njit(cache=NUMBA_CACHE)
def coord_to_pixel(
    coord: tuple[float | np.floating | np.ndarray, float | np.floating | np.ndarray]
    | Sequence[Any],
    gt: tuple[float, float, float, float, float, float],
) -> tuple[int, int]:
    """Converts coordinate to pixel (x, y) for given geotransformation.

    Args:
        coord: The coordinate (lon, lat) that need to be transformed to pixel.
        gt: The geotransformation. Must be unrotated.

    Returns:
        A tuple of pixel coordinates (x, y).

    Raises:
        ValueError: If the geotransformation indicates a rotated map.
    """
    if gt[2] + gt[4] == 0:
        px = (coord[0] - gt[0]) / gt[1]
        py = (coord[1] - gt[3]) / gt[5]
        return int(px), int(py)
    else:
        raise ValueError("Cannot convert rotated maps")


@njit(parallel=True, cache=NUMBA_CACHE)
def coords_to_pixels(
    coords: np.ndarray,
    gt: tuple[float, float, float, float, float, float],
    dtype: type[np.uint32] = np.uint32,
) -> tuple[np.ndarray, np.ndarray]:
    """Converts array of coordinates to array of pixels for given geotransformation.

    Args:
        coords: The coordinates (lon, lat) that need to be transformed to pixels (shape: n, 2).
        gt: The geotransformation. Must be unrotated.
        dtype: The data type of the output pixel arrays.

    Returns:
        A tuple of two arrays: pixel x coordinates and pixel y coordinates, each of shape (n,).

    Raises:
        ValueError: If the geotransformation indicates a rotated map.
    """
    if gt[2] + gt[4] == 0:
        size = coords.shape[0]
        x_offset = gt[0]
        y_offset = gt[3]
        x_step = gt[1]
        y_step = gt[5]
        pxs = np.empty(size, dtype=dtype)
        pys = np.empty(size, dtype=dtype)
        for i in prange(size):
            pxs[i] = int((coords[i, 0] - x_offset) / x_step)
            pys[i] = int((coords[i, 1] - y_offset) / y_step)
        return pxs, pys
    else:
        raise ValueError("Cannot convert rotated maps")


@overload
def compress(
    array: ThreeDArrayWithScalar, mask: TwoDArrayBool
) -> TwoDArrayWithScalar: ...


@overload
def compress(array: TwoDArrayWithScalar, mask: TwoDArrayBool) -> ArrayWithScalar: ...


def compress(
    array: ThreeDArrayWithScalar | TwoDArrayWithScalar, mask: TwoDArrayBool
) -> TwoDArrayWithScalar | ArrayWithScalar:
    """Compress an array by applying a mask.

    Args:
        array: The array to be compressed.
        mask: The mask to apply. True values are masked out.

    Returns:
        The compressed array.
    """
    return array[..., ~mask]


def repeat_grid(data: npt.NDArray[Any], factor: int) -> npt.NDArray[Any]:
    """Repeat a 2D grid by a given factor in both dimensions.

    Args:
        data: The input 2D array to be repeated.
        factor: The number of times to repeat the array in both dimensions.

    Returns:
        The repeated 2D array.
    """
    return data.repeat(factor, axis=-2).repeat(factor, axis=-1)


@overload
def reclassify(
    data_array: xr.DataArray, remap_dict: dict, method: str = "dict"
) -> xr.DataArray: ...


@overload
def reclassify(
    data_array: np.ndarray, remap_dict: dict, method: str = "dict"
) -> np.ndarray: ...


def reclassify(
    data_array: xr.DataArray | np.ndarray, remap_dict: dict, method: str = "dict"
) -> xr.DataArray | np.ndarray:
    """Reclassify values in an xarray DataArray using a dictionary.

    Args:
        data_array: The input data array to be reclassified
        remap_dict: Dictionary mapping old values to new values
        method: The method to use for reclassification. Dict or lookup.
            If lookup, it will use a lookup array for faster performance, but
            keys must be positive integers only and be limited in size.

    Returns:
        Reclassified array with the same dimensions and coordinates

    Raises:
        ValueError: If the method is not 'dict' or 'lookup', or in the case of lookup method if keys are not positive integers
        TypeError: If the input is not an xarray.DataArray or numpy.ndarray
    """
    # create numpy array from dictionary values to get the dtype of the output
    values = np.array(list(remap_dict.values()))
    # assert that dtype is not object
    assert values.dtype != np.dtype("O")

    if method == "dict":
        # Create a vectorized function using the dictionary approach
        remap_func_dict = np.vectorize(remap_dict.get)
    elif method == "lookup":
        # Get all keys from remap_dict to create a lookup array
        keys = np.array(list(remap_dict.keys()))

        if keys.min() < 0:
            raise ValueError(
                "Keys must be positive integers for lookup method, recommend using dict method"
            )

        lookup_array = np.full(keys.max() + 1, -1, dtype=values.dtype)
        lookup_array[keys] = values
    else:
        raise ValueError("Method must be either 'dict' or 'lookup'")

    if isinstance(data_array, xr.DataArray):
        # Apply the function and keep attributes
        if method == "dict":
            # Use the dictionary method
            result = xr.apply_ufunc(
                remap_func_dict,
                data_array,
                keep_attrs=True,
                dask="parallelized",
                output_dtypes=[values.dtype],
            )
        elif method == "lookup":
            # Use the lookup method
            result = xr.apply_ufunc(
                lambda x: lookup_array[x],
                data_array,
                keep_attrs=True,
                dask="parallelized",
                output_dtypes=[values.dtype],
            )
        else:
            raise ValueError("Method must be either 'dict' or 'lookup'")

    elif isinstance(data_array, np.ndarray):
        # Apply the function and keep attributes
        if method == "dict":
            # Use the dictionary method
            # result = remap_func_dict(data_array)
            result = remap_func_dict(data_array)
        elif method == "lookup":
            result = lookup_array[data_array]
        else:
            raise ValueError("Method must be either 'dict' or 'lookup'")
    else:
        raise TypeError("Input must be either xarray.DataArray or numpy.ndarray")

    return result


def full_like(
    data: xr.DataArray,
    fill_value: int | float | bool,
    nodata: int | float | bool | None,
    attrs: None | dict = None,
    name: str | None = None,
    *args: Any,
    **kwargs: Any,
) -> xr.DataArray:
    """Create a new xarray DataArray with the same shape and coordinates as the input data.

    The new DataArray is filled with the specified fill_value and has the specified nodata value.

    Args:
        data: The input DataArray to use as a template.
        fill_value: The value to fill the new DataArray with.
        nodata: The nodata value to set in the attributes of the new DataArray.
        attrs: Optional dictionary of attributes to set in the new DataArray.
        name: Optional name for the new DataArray.
        *args: Additional positional arguments to pass to xr.full_like.
        **kwargs: Additional keyword arguments to pass to xr.full_like.

    Returns:
        A new DataArray with the same shape and coordinates as the input data,
        filled with the specified fill_value and with the specified nodata value in the attributes.

    Raises:
        ValueError: If nodata is None and fill_value is not a boolean.
    """
    assert isinstance(data, xr.DataArray)
    if nodata is None and not isinstance(fill_value, bool):
        raise ValueError("Nodata value must be set unless fill_value is a boolean. ")
    da: xr.DataArray = xr.full_like(data, fill_value, *args, **kwargs)
    if name is not None:
        da.name = name
    da.attrs = attrs or {}
    da.attrs["_FillValue"] = nodata
    return da


def rasterize_like(
    gdf: gpd.GeoDataFrame,
    raster: xr.DataArray,
    dtype: type,
    nodata: float | int | bool,
    all_touched: bool = False,
    column: str | None = None,
    burn_value: float | int | bool | None = None,
    name: str | None = "rasterized",
    **kwargs: Any,
) -> xr.DataArray:
    """Rasterize a geometry to match the spatial properties of a given raster.

    Args:
        gdf: The geodataframe containing geometries to rasterize
        raster: The reference raster DataArray to match spatial properties
        dtype: The data type of the output rasterized array
        nodata: The nodata value to use in the output array
        all_touched: If True, all pixels touched by geometries will be burned in
        column: If provided, values from this column will be used for rasterization.
            Cannot be used together with `burn_value`.
        burn_value: If provided, this value will be used for all geometries instead of values from a column.
            Cannot be used together with `column`.
        name: If provided, the name of the output DataArray. If 'column' is provided and name is not set,
            the name will be set to the column name.
        **kwargs: Additional keyword arguments to pass to rasterio.features.rasterize

    Returns:
        A new DataArray with the rasterized geometry, matching the spatial properties of the input raster.
            The name of the DataArray will be set to the provided column name.

    Raises:
        ValueError: If both `column` and `burn_value` are provided or if neither is provided.
        ValueError: If the CRS of the raster and GeoDataFrame do not match.

    """
    if (column is None and burn_value is None) or (
        column is not None and burn_value is not None
    ):
        raise ValueError("Either column or burn_value must be provided, but not both.")

    if name == "rasterized" and column is not None:
        name: str = column

    if dtype == bool:
        burn_type = np.uint8
    else:
        burn_type = dtype

    da: xr.DataArray = full_like(
        data=raster,
        fill_value=nodata,
        nodata=nodata,
        attrs=raster.attrs,
        dtype=burn_type,
        name=name,
    )

    geoms: gpd.GeoSeries = gdf.geometry

    if not da.rio.crs == gdf.crs:
        raise ValueError("CRS of raster and GeoDataFrame must match")

    if burn_value is not None:
        values = [burn_value] * len(gdf)
    else:
        values: list[Any] = gdf[column].tolist()
    shapes: list[tuple[Polygon, int | float]] = list(zip(geoms, values, strict=True))
    out = rasterize(
        shapes,
        out_shape=raster.rio.shape,
        fill=nodata,
        transform=raster.rio.transform(recalc=True),
        out=da.values,
        all_touched=all_touched,
        **kwargs,
    )
    da.values = out

    if dtype == bool:
        da = da.astype(bool)
        da.attrs["_FillValue"] = None

    return da


@overload
def convert_nodata(
    da: xr.DataArray,
    new_nodata: float | int | bool,
) -> xr.DataArray: ...


@overload
def convert_nodata(
    da: xr.Dataset,
    new_nodata: float | int | bool,
) -> xr.Dataset: ...


def convert_nodata(
    da: xr.DataArray | xr.Dataset,
    new_nodata: float | int | bool,
) -> xr.DataArray | xr.Dataset:
    """Convert the nodata value of a DataArray to a new nodata value.

    Args:
        da: The input DataArray.
        new_nodata: The new nodata value to set in the DataArray.

    Returns:
        A new DataArray with the same data, but with the nodata values converted to the new nodata value.

    Raises:
        ValueError: If the input DataArray does not have a '_FillValue' attribute.
    """
    if "_FillValue" not in da.attrs:
        raise ValueError("Input DataArray must have a '_FillValue' attribute")
    da_new = da.where(da != da.attrs["_FillValue"], new_nodata)
    da_new.attrs = da.attrs.copy()
    da_new.attrs["_FillValue"] = new_nodata
    return da_new


@overload
def snap_to_grid(
    ds: xr.DataArray,
    reference: xr.DataArray | xr.Dataset,
    relative_tolerance: float = 0.02,
    ydim: str = "y",
    xdim: str = "x",
) -> xr.DataArray: ...


@overload
def snap_to_grid(
    ds: xr.Dataset,
    reference: xr.DataArray | xr.Dataset,
    relative_tolerance: float = 0.02,
    ydim: str = "y",
    xdim: str = "x",
) -> xr.Dataset: ...


def snap_to_grid(
    ds: xr.DataArray | xr.Dataset,
    reference: xr.DataArray | xr.Dataset,
    relative_tolerance: float = 0.02,
    ydim: str = "y",
    xdim: str = "x",
) -> xr.Dataset | xr.DataArray:
    """Snaps the coordinates of a dataset to a reference dataset.

    Some datasets have a slightly different grid than the model grid, usually
    because of different rounding errors when creating the grid, and floating
    point precision issues. This method checks if the coordinates are more or
    less the same, and if so, snaps the coordinates of the dataset to the
    reference dataset.

    Args:
        ds: The dataset to snap.
        reference: The reference dataset.
        relative_tolerance: The relative tolerance for snapping.
        ydim: The name of the y dimension.
        xdim: The name of the x dimension.

    Returns:
        The snapped dataset.
    """
    # make sure all datasets have more or less the same coordinates
    assert np.isclose(
        ds.coords[ydim].values,
        reference[ydim].values,
        atol=abs(ds.rio.resolution()[1] * relative_tolerance),
        rtol=0,
    ).all()
    assert np.isclose(
        ds.coords[xdim].values,
        reference[xdim].values,
        atol=abs(ds.rio.resolution()[0] * relative_tolerance),
        rtol=0,
    ).all()
    return ds.assign_coords({ydim: reference[ydim], xdim: reference[xdim]})


@overload
def clip_with_grid(
    ds: xr.Dataset,
    mask: xr.DataArray,
) -> tuple[xr.Dataset, dict[str, slice]]: ...


@overload
def clip_with_grid(
    ds: xr.DataArray,
    mask: xr.DataArray,
) -> tuple[xr.DataArray, dict[str, slice]]: ...


def clip_with_grid(
    ds: xr.Dataset | xr.DataArray, mask: xr.DataArray
) -> tuple[xr.Dataset | xr.DataArray, dict[str, slice]]:
    """Clip a dataset to the extent of a mask.

    True values in the mask indicate valid data.

    Args:
        ds: The dataset to clip.
        mask: The mask to clip with. Must have the same x and y coordinates as the dataset.

    Returns:
        A tuple containing the clipped dataset and a dictionary with slices for x and y dimensions.

    Raises:
        ValueError: If the dataset and mask do not have the same x and y coordinates.
    """
    if ds["x"].size != mask["x"].size:
        raise ValueError("Dataset and mask must have the same x coordinates")
    if ds["y"].size != mask["y"].size:
        raise ValueError("Dataset and mask must have the same y coordinates")
    cells_along_y = mask.sum(dim="x").values.ravel()
    miny = (cells_along_y > 0).argmax().item()
    maxy = cells_along_y.size - (cells_along_y[::-1] > 0).argmax().item()

    cells_along_x = mask.sum(dim="y").values.ravel()
    minx = (cells_along_x > 0).argmax().item()
    maxx = cells_along_x.size - (cells_along_x[::-1] > 0).argmax().item()

    bounds = {"y": slice(miny, maxy), "x": slice(minx, maxx)}

    return ds.isel(bounds), bounds


def bounds_are_within(
    small_bounds: tuple[float, float, float, float],
    large_bounds: tuple[float, float, float, float],
    tolerance: int | float = 0,
) -> bool:
    """Check if one set of bounds is within another set of bounds, with an optional tolerance.

    Args:
        small_bounds: The bounds to check (minx, miny, maxx, maxy).
        large_bounds: The bounds to check against (minx, miny, maxx, maxy).
        tolerance: The tolerance to apply when checking the bounds.

    Returns:
        True if the small bounds are within the large bounds, False otherwise.
    """
    return (
        small_bounds[0] + tolerance >= large_bounds[0]
        and small_bounds[1] + tolerance >= large_bounds[1]
        and small_bounds[2] <= large_bounds[2] + tolerance
        and small_bounds[3] <= large_bounds[3] + tolerance
    )


def pad_to_grid_alignment(
    da: xr.DataArray,
    grid_size_multiplier: int,
    constant_values: float | int | bool | None = None,
) -> xr.DataArray:
    """Pad a raster so the left and bottom edges align to a coarse grid.

    The coarse grid is defined by the base resolution multiplied by
    ``grid_size_multiplier``. The function pads the input so the left and
    bottom edges align to multiples of the coarse grid size, and the padded
    width/height become multiples of ``grid_size_multiplier``.

    Args:
        da: The input DataArray to pad.
        grid_size_multiplier: The grid size multiplier for the coarse grid.
        constant_values: The value used for padding. If None, nodata will be used
            if it is set, and np.nan otherwise.

    Returns:
        The padded DataArray with updated coordinates and transform.

    Raises:
        ValueError: If ``grid_size_multiplier`` is not a positive integer.
    """
    if not isinstance(grid_size_multiplier, int) or grid_size_multiplier <= 0:
        raise ValueError("grid_size_multiplier must be a positive integer >= 1")

    array_rio = da.rio
    x_dim: str = str(array_rio.x_dim)
    y_dim: str = str(array_rio.y_dim)

    x_coord: np.ndarray = da[x_dim].values
    y_coord: np.ndarray = da[y_dim].values

    if x_coord.size == 1:
        x_step: float = array_rio.resolution()[0]
    else:
        x_step = float(x_coord[1] - x_coord[0])

    if y_coord.size == 1:
        y_step: float = array_rio.resolution()[1]
    else:
        y_step = float(y_coord[1] - y_coord[0])

    abs_x_step: float = abs(x_step)
    abs_y_step: float = abs(y_step)

    left_edge: float = float(x_coord[0] - x_step / 2)
    bottom_edge: float = float(y_coord[-1] + y_step / 2)

    coarse_x_step: float = abs_x_step * grid_size_multiplier
    coarse_y_step: float = abs_y_step * grid_size_multiplier

    left_aligned: float = math.floor(left_edge / coarse_x_step) * coarse_x_step
    bottom_aligned: float = math.floor(bottom_edge / coarse_y_step) * coarse_y_step

    pad_left: int = int(round((left_edge - left_aligned) / abs_x_step))
    pad_bottom: int = int(round((bottom_edge - bottom_aligned) / abs_y_step))

    width_cells: int = array_rio.width + pad_left
    height_cells: int = array_rio.height + pad_bottom

    pad_right: int = (-width_cells) % grid_size_multiplier
    pad_top: int = (-height_cells) % grid_size_multiplier

    return pad_cells(
        da=da,
        left=pad_left,
        right=pad_right,
        top=pad_top,
        bottom=pad_bottom,
        constant_values=constant_values,
    )


@overload
def pad_cells(
    da: xr.DataArray,
    left: int = 0,
    right: int = 0,
    top: int = 0,
    bottom: int = 0,
    constant_values: float
    | bool
    | tuple[int, int]
    | Mapping[Any, tuple[int, int]]
    | None = None,
    return_slice: Literal[False] = False,
) -> xr.DataArray: ...


@overload
def pad_cells(
    da: xr.DataArray,
    left: int = 0,
    right: int = 0,
    top: int = 0,
    bottom: int = 0,
    constant_values: float
    | bool
    | tuple[int, int]
    | Mapping[Any, tuple[int, int]]
    | None = ...,
    return_slice: Literal[True] = ...,
) -> tuple[xr.DataArray, dict[str, slice]]: ...


def pad_cells(
    da: xr.DataArray,
    left: int = 0,
    right: int = 0,
    top: int = 0,
    bottom: int = 0,
    constant_values: float
    | bool
    | tuple[int, int]
    | Mapping[Any, tuple[int, int]]
    | None = None,
    return_slice: bool = False,
) -> xr.DataArray | tuple[xr.DataArray, dict[str, slice]]:
    """Pad the array by a whole number of cells on each side, preserving existing coordinates.

    Rather than recalculating existing coordinates across the padded domain, this function
    keeps the original coordinates untouched and extends them outwards by integer multiples
    of the cell resolution. This ensures the original coordinates are preserved without
    introducing floating point imprecision.

    Notes:
        `left`, `right`, `top`, and `bottom` refer to the edges in geospatial coordinate space:
        `left` corresponds to decreasing x (west), `right` to increasing x (east),
        `top` to increasing y (north), and `bottom` to decreasing y (south).
        Original coordinates are preserved exactly in the resulting DataArray.

    Args:
        da: The DataArray to pad.
        left: Number of cells to add on the left (west) edge (cells).
        right: Number of cells to add on the right (east) edge (cells).
        top: Number of cells to add on the top (north) edge (cells).
        bottom: Number of cells to add on the bottom (south) edge (cells).
        constant_values: The value used for padding. If None, nodata will be used if set,
            and np.nan otherwise.
        return_slice: If True, returns a tuple of (padded DataArray, slice dictionary).

    Returns:
        Padded DataArray with extended coordinates and updated transform.
        If `return_slice` is True, also returns a dictionary with slices for the spatial
        dimensions that can be used to index the padded DataArray to get the original data.

    Raises:
        ValueError: If any padding count is negative.

    """
    if left < 0 or right < 0 or top < 0 or bottom < 0:
        raise ValueError(
            f"Padding cell counts must be non-negative integers, got left={left}, right={right}, top={top}, bottom={bottom}."
        )

    array_rio: RasterArray = da.rio
    x_dim: str = str(array_rio.x_dim)
    y_dim: str = str(array_rio.y_dim)
    x_coord: np.ndarray = da[x_dim].values
    y_coord: np.ndarray = da[y_dim].values

    # Use step directly from coordinates to preserve existing spacing
    x_step: float = (
        float(x_coord[1] - x_coord[0])
        if x_coord.size > 1
        else float(array_rio.resolution()[0])
    )
    y_step: float = (
        float(y_coord[1] - y_coord[0])
        if y_coord.size > 1
        else float(array_rio.resolution()[1])
    )

    # In typical rasters, y_step is negative (top row at index 0, decreasing y southward).
    # Map directional padding counts (left, right, top, bottom) to array index padding (before, after).
    x_before: int = left if x_step > 0 else right
    x_after: int = right if x_step > 0 else left
    y_before: int = top if y_step < 0 else bottom
    y_after: int = bottom if y_step < 0 else top

    # Extend coordinates preserving original coordinates exactly
    if x_before > 0:
        new_left_coords: np.ndarray = x_coord[0] + x_step * np.arange(-x_before, 0)
        x_coord = np.concatenate([new_left_coords, x_coord])

    if x_after > 0:
        new_right_coords: np.ndarray = x_coord[-1] + x_step * np.arange(1, x_after + 1)
        x_coord = np.concatenate([x_coord, new_right_coords])

    if y_before > 0:
        new_top_coords: np.ndarray = y_coord[0] + y_step * np.arange(-y_before, 0)
        y_coord = np.concatenate([new_top_coords, y_coord])

    if y_after > 0:
        new_bottom_coords: np.ndarray = y_coord[-1] + y_step * np.arange(1, y_after + 1)
        y_coord = np.concatenate([y_coord, new_bottom_coords])

    if constant_values is None:
        constant_values = np.nan if array_rio.nodata is None else array_rio.nodata

    superset: xr.DataArray = da.pad(
        pad_width={
            x_dim: (x_before, x_after),
            y_dim: (y_before, y_after),
        },
        constant_values=constant_values,
    ).rio.set_spatial_dims(x_dim=x_dim, y_dim=y_dim, inplace=True)

    superset[x_dim] = x_coord
    superset[y_dim] = y_coord
    superset.rio.write_transform(inplace=True)

    if return_slice:
        slice_dict: dict[str, slice] = {
            x_dim: slice(x_before, superset[x_dim].size - x_after),
            y_dim: slice(y_before, superset[y_dim].size - y_after),
        }
        return superset, slice_dict
    return superset


@overload
def pad_xy(
    da: xr.DataArray,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    constant_values: float
    | bool
    | tuple[int, int]
    | Mapping[Any, tuple[int, int]]
    | None = None,
    return_slice: Literal[False] = False,
) -> xr.DataArray: ...


@overload
def pad_xy(
    da: xr.DataArray,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    constant_values: float
    | bool
    | tuple[int, int]
    | Mapping[Any, tuple[int, int]]
    | None = ...,
    return_slice: Literal[True] = ...,
) -> tuple[xr.DataArray, dict[str, slice]]: ...


def pad_xy(
    da: xr.DataArray,
    minx: float,
    miny: float,
    maxx: float,
    maxy: float,
    constant_values: float
    | bool
    | tuple[int, int]
    | Mapping[Any, tuple[int, int]]
    | None = None,
    return_slice: bool = False,
) -> xr.DataArray | tuple[xr.DataArray, dict[str, slice]]:
    """Pad the array to x,y bounds, while preserving old coordinates exactly.

    Rather than re-calculating the x and y coordinates, this function
    uses the original coordinates and extends them as needed. This ensures
    that the original coordinates are preserved without introducing floating point
    imprecision.

    Args:
        da: the DataArray to pad.
        minx: Minimum bound for x coordinate (m or degrees).
        miny: Minimum bound for y coordinate (m or degrees).
        maxx: Maximum bound for x coordinate (m or degrees).
        maxy: Maximum bound for y coordinate (m or degrees).
        constant_values: scalar, tuple or mapping of hashable to tuple
            The value used for padding. If None, nodata will be used if it is
            set, and np.nan otherwise.
        return_slice: If True, returns a dictionary with slices for x and y.

    Returns:
        Padded DataArray with new x and y coordinates.

    If `return_slice` is True, also returns a dictionary with slices for x and y
    dimensions that can be used to index the padded DataArray to get the original
    data.

    """
    array_rio: RasterArray = da.rio

    left_bound: float
    bottom_bound: float
    right_bound: float
    top_bound: float
    left_bound, bottom_bound, right_bound, top_bound = array_rio._internal_bounds()
    resolution_x: float
    resolution_y: float
    resolution_x, resolution_y = array_rio.resolution()

    # Bounding box bounds (minx, miny, maxx, maxy) represent cell edges, whereas
    # coordinates represent cell centroids. We offset by half the cell resolution
    # to find the target centroid boundaries
    pad_minx: float = minx - abs(resolution_x) / 2.0
    pad_miny: float = miny - abs(resolution_y) / 2.0
    pad_maxx: float = maxx + abs(resolution_x) / 2.0
    pad_maxy: float = maxy + abs(resolution_y) / 2.0

    y_before: int = 0
    y_after: int = 0
    x_before: int = 0
    x_after: int = 0

    # Calculate required cell padding along each axis
    if top_bound - resolution_y < pad_maxy:
        y_before = len(np.arange(top_bound - resolution_y, pad_maxy, -resolution_y))
    if bottom_bound + resolution_y > pad_miny:
        y_after = len(np.arange(bottom_bound + resolution_y, pad_miny, resolution_y))
    if left_bound - resolution_x > pad_minx:
        x_before = len(np.arange(left_bound - resolution_x, pad_minx, -resolution_x))
    if right_bound + resolution_x < pad_maxx:
        x_after = len(np.arange(right_bound + resolution_x, pad_maxx, resolution_x))

    # Map array index padding (before, after) back to directional edges (left, right, top, bottom)
    left_cells: int = x_before if resolution_x > 0 else x_after
    right_cells: int = x_after if resolution_x > 0 else x_before
    top_cells: int = y_before if resolution_y < 0 else y_after
    bottom_cells: int = y_after if resolution_y < 0 else y_before

    return pad_cells(
        da=da,
        left=left_cells,
        right=right_cells,
        top=top_cells,
        bottom=bottom_cells,
        constant_values=constant_values,
        return_slice=return_slice,
    )


def interpolate_na_along_dim(
    da: xr.DataArray, mask: xr.DataArray | None = None
) -> xr.DataArray:
    """Interpolate NaN values along the time dimension of a DataArray.

    Uses nearest neighbor interpolation in the spatial dimensions for each time slice.

    Args:
        da: The input 3D DataArray with dimensions (time, y, x) and NaN values to interpolate.
        mask: Optional spatial mask with True where interpolation should be performed.
            The interpolation will only use values from cells where the mask is True.

    Returns:
        A new DataArray with NaN values interpolated along the dimension.

    Raises:
        ValueError: If '_FillValue' attribute is missing.
    """
    if "_FillValue" not in da.attrs:
        raise ValueError("DataArray must have '_FillValue' attribute")

    nodata = da.attrs["_FillValue"]

    def fillna_nearest_2d(
        arr: TwoDArrayFloat32 | TwoDArrayFloat64,
        mask: np.ndarray | None = None,
        *,
        nodata: float,
    ) -> TwoDArrayFloat32 | TwoDArrayFloat64:
        """Fill NaN values in a 2D array using nearest neighbor interpolation.

        Args:
            arr: The input 3D array (time, y, x) or 2D slice (y, x).
            mask: Optional mask with True where interpolation should be performed.
            nodata: The nodata value to treat as missing.

        Returns:
            The array with NaN values filled.
        """
        is_nodata = np.isnan(arr) if np.isnan(nodata) else arr == nodata
        if not is_nodata.any():
            return arr

        # When using apply_ufunc with dask='parallelized', the function may receive
        # a 3D array (time, y, x) if 'time' is a broadcast dimension.
        if arr.ndim == 3:
            for idx in range(arr.shape[0]):
                mask_slice = is_nodata[idx]
                dim_slice = arr[idx]

                if mask is not None:
                    # Only fill cells within the mask, using only data from within the mask
                    m_slice = mask_slice & mask
                    known_mask = (~is_nodata[idx]) & mask
                else:
                    m_slice = mask_slice
                    known_mask = ~mask_slice

                if not m_slice.any() or not known_mask.any():
                    continue

                y, x = np.indices(dim_slice.shape)
                known_x, known_y = x[known_mask], y[known_mask]
                known_v = dim_slice[known_mask]
                missing_x, missing_y = x[m_slice], y[m_slice]

                filled_values = griddata(
                    (known_x, known_y),
                    known_v,
                    (missing_x, missing_y),
                    method="nearest",
                )
                arr[idx][m_slice] = filled_values
        else:
            # 2D case (single slice)
            if mask is not None:
                m_slice = is_nodata & mask
                known_mask = (~is_nodata) & mask
            else:
                m_slice = is_nodata
                known_mask = ~is_nodata

            if m_slice.any() and known_mask.any():
                y, x = np.indices(arr.shape)
                known_x, known_y = x[known_mask], y[known_mask]
                known_v = arr[known_mask]
                missing_x, missing_y = x[m_slice], y[m_slice]

                filled_values = griddata(
                    (known_x, known_y),
                    known_v,
                    (missing_x, missing_y),
                    method="nearest",
                )
                arr[m_slice] = filled_values
        return arr

    input_core_dims = [["y", "x"]]
    input_args = [da]
    if mask is not None:
        input_args.append(mask)
        input_core_dims.append(["y", "x"])

    da = xr.apply_ufunc(
        fillna_nearest_2d,
        *input_args,
        dask="parallelized",  # Enable parallelized computation
        input_core_dims=input_core_dims,
        output_core_dims=[["y", "x"]],
        kwargs={
            "nodata": nodata,
        },  # Additional arguments for the function
        output_dtypes=[da.dtype],
        keep_attrs=True,
    )
    return da


def fillna_2d(
    arr: np.ndarray, nodata: float | int, mask: np.ndarray | None = None
) -> np.ndarray:
    """Interpolate NaN values in a 2D numpy array using nearest neighbor interpolation.

    Args:
        arr: The input 2D array with NaN values.
        nodata: The nodata value to treat as missing.
        mask: Optional mask with True where interpolation should be performed.

    Returns:
        A new 2D NumPy array with missing values interpolated.
    """
    is_nodata = np.isnan(arr) if np.isnan(nodata) else arr == nodata

    if not is_nodata.any():
        return arr
    if is_nodata.all():
        return arr

    if mask is not None:
        mask_slice = is_nodata & mask
        known_mask = (~is_nodata) & mask
    else:
        # If no mask is provided, use all non-nodata cells as sources
        mask_slice = is_nodata
        known_mask = ~is_nodata

    if not mask_slice.any() or not known_mask.any():
        return arr

    y, x = np.indices(arr.shape)
    known_x, known_y = x[known_mask], y[known_mask]
    known_v = arr[known_mask]
    missing_x, missing_y = x[mask_slice], y[mask_slice]

    filled_values = griddata(
        (known_x, known_y), known_v, (missing_x, missing_y), method="nearest"
    )
    arr_filled = arr.copy()
    arr_filled[mask_slice] = filled_values
    return arr_filled


def interpolate_na_2d(
    da: xr.DataArray,
    buffer: int | tuple[int, int] = 0,
    mask: xr.DataArray | None = None,
) -> xr.DataArray:
    """Interpolate NaN values in a 2D DataArray using nearest neighbor interpolation.

    Args:
        da: The input DataArray with dimensions ('y', 'x').
        buffer: Overlap depth in cells used when processing Dask chunks. The
            effective overlap is capped per axis to the raster extent so large
            requested buffers remain valid for small arrays. If a tuple is
            provided, it is interpreted as ``(buffer_y, buffer_x)``.
        mask: Optional spatial mask with True where interpolation should be performed.
            The interpolation will only use values from cells where the mask is True.

    Returns:
        A new DataArray with NaN values interpolated.

    Raises:
        ValueError: If '_FillValue' attribute is missing.
        ValueError: If ``buffer`` is not a non-negative integer or a tuple of
            two non-negative integers.
    """
    if "_FillValue" not in da.attrs:
        raise ValueError("DataArray must have '_FillValue' attribute")

    nodata = da.attrs["_FillValue"]

    if isinstance(buffer, int):
        if buffer < 0:
            raise ValueError("buffer must be non-negative")
        buffer_y: int = buffer
        buffer_x: int = buffer
    elif isinstance(buffer, tuple) and len(buffer) == 2:
        buffer_y, buffer_x = buffer
        if not all(isinstance(value, int) and value >= 0 for value in buffer):
            raise ValueError("buffer values must be non-negative integers")
    else:
        raise ValueError(
            "buffer must be a non-negative integer or a tuple of two non-negative integers"
        )

    if da.chunks is None:
        mask_val = mask.values if mask is not None else None
        filled_values = fillna_2d(np.asarray(da.data), nodata=nodata, mask=mask_val)
        result = da.copy(data=filled_values)
        result.attrs = da.attrs.copy()
        return result

    overlap_depth: dict[int, int] = {
        0: min(buffer_y, max(da.sizes["y"] - 1, 0)),
        1: min(buffer_x, max(da.sizes["x"] - 1, 0)),
    }

    map_overlap_kwargs = {
        "depth": overlap_depth,
        "boundary": "none",
        "trim": True,
        "dtype": da.dtype,
        "nodata": nodata,
    }

    if mask is not None:
        filled_data = dask_array.map_overlap(
            fillna_2d,
            da.data,
            mask.data,
            **map_overlap_kwargs,
        )
    else:
        filled_data = dask_array.map_overlap(
            fillna_2d,
            da.data,
            **map_overlap_kwargs,
        )

    result = da.copy(data=filled_data)
    result.attrs = da.attrs.copy()
    return result


def resample_like(
    source: xr.DataArray,
    target: xr.DataArray,
    method: Literal["bilinear", "nearest", "conservative"] = "bilinear",
) -> xr.DataArray:
    """Resample the source DataArray to match the target DataArray's grid.

    Args:
        source: the source DataArray to be resampled.
        target: the target DataArray to match.
        method: the resampling method, can be 'bilinear', 'nearest', or 'conservative'.

    Returns:
        A new DataArray that has been resampled to match the target's grid.

    Raises:
        ValueError: if the method is not 'bilinear', 'nearest', or 'conservative'.

    """
    source_spatial_ref: Any = source.spatial_ref

    # xarray-regrid does not handle integer types well
    assert not np.issubdtype(source.dtype, np.integer), (
        "Source data must not be an integer type for resampling"
    )

    source: xr.DataArray = source.drop_vars("spatial_ref")
    target: xr.DataArray = target.drop_vars("spatial_ref")  # TODO: Perhaps not needed

    # Ensure target bounds are within source bounds (required for resampling).
    target_bounds = target.rio.bounds()
    source_bounds = source.rio.bounds()
    if not bounds_are_within(target_bounds, source_bounds):
        raise ValueError(
            f"Target bounds must be within source bounds for resampling (target={target_bounds}, source={source_bounds})."
        )

    regridder = xarray_regrid.regrid.Regridder(source)

    if method == "bilinear":
        dst = regridder.linear(target)  # ty: ignore[invalid-argument-type]
    elif method == "conservative":
        # conservative regridding uses the chunks of the source it not explicitly set
        # here we use the chunks of the source as base, and overwrite it with the
        # chunks of the target where they both exist
        dst = regridder.conservative(
            target,  # ty: ignore[invalid-argument-type]
            latitude_coord="y",
            output_chunks={**source.chunksizes, **target.chunksizes},  # ty:ignore[invalid-argument-type]
        )
    elif method == "nearest":
        dst = regridder.nearest(target)  # ty: ignore[invalid-argument-type]
    else:
        raise ValueError(
            f"Unknown method: {method}, must be 'bilinear', 'nearest', or 'conservative'"
        )

    assert isinstance(dst, xr.DataArray)

    if source.dtype == np.float32:
        dst: xr.DataArray = dst.astype(np.float32)

    # Set the spatial reference back to the original
    dst: xr.DataArray = dst.assign_coords({"spatial_ref": source_spatial_ref})
    return dst


def get_area_definition(da: xr.DataArray) -> AreaDefinition:
    """Get the pyresample area definition from an xarray DataArray.

    This is a requirement for the resampling functions in pyresample.

    Args:
        da: The xarray DataArray with spatial dimensions.

    Returns:
        A pyresample AreaDefinition object.
    """
    return AreaDefinition(
        area_id="",
        description="",
        proj_id="",
        projection=da.rio.crs.to_proj4(),
        width=da.x.size,
        height=da.y.size,
        area_extent=da.rio.bounds(),
    )


def _fill_in_coords(
    target_coords: DataArrayCoordinates,
    source_coords: DataArrayCoordinates,
    data_dims: tuple[Hashable, ...],
) -> list[xr.DataArray]:
    """Fill in missing coordinates that are also dimensions from source except for 'x' and 'y' which are taken from target.

    For example useful to fill the time coordinate

    Args:
        target_coords: All coordinates from the target DataArray.
        source_coords: All coordinates from the source DataArray.
        data_dims: Dimensions to transfer coordinates for. 'x' and 'y' are skipped.

    Returns:
        A list of coordinates in the order of data_dims.
    """
    x_coord, y_coord = target_coords["x"], target_coords["y"]
    coords = []
    for key in data_dims:
        if key == "x":
            coords.append(x_coord)
        elif key == "y":
            coords.append(y_coord)
        else:
            coords.append(source_coords[key])
    return coords


def resample_chunked(
    source: xr.DataArray, target: xr.DataArray, method: str = "bilinear"
) -> xr.DataArray:
    """Resample a source DataArray to match the grid of a target DataArray using block-based resampling.

    This function uses the pyresample library to perform block-based resampling,
    which is suitable for large datasets that do not fit into memory.

    Args:
        source: DataArray to be resampled, must have spatial dimensions "y" and "x".
        target: DataArray that defines the target grid, must have spatial dimensions "y" and "x".
        method: Resampling method, must be 'bilinear' or 'nearest'. Defaults to "bilinear".

    Raises:
        ValueError: If the method is not 'bilinear' or 'nearest'.
        ValueError: If the target DataArray is not chunked.
        TypeError: If the source DataArray is not chunked.

    Returns:
        A new DataArray that has been resampled to match the target's grid.
    """
    if method == "nearest":
        interpolator = block_nn_interpolator
    elif method == "bilinear":
        interpolator = block_bilinear_interpolator
    else:
        raise ValueError(f"Unknown method: {method}, must be 'bilinear' or 'nearest'")

    assert target.dims == ("y", "x")

    source_geo: AreaDefinition = get_area_definition(source)
    target_geo: AreaDefinition = get_area_definition(target)

    if target.chunks is None:
        raise ValueError("Target DataArray must be chunked for resample_chunked")

    if source.chunks is None:
        raise TypeError(
            "Source DataArray must be chunked (backed by dask) for resample_chunked."
        )

    indices = resample_blocks(
        gradient_resampler_indices_block,
        source_geo,
        [],
        target_geo,
        chunk_size=(2, *target.chunks),
        dtype=np.float64,
    )

    resampled_data = resample_blocks(
        interpolator,
        source_geo,
        [source.data],
        target_geo,
        dst_arrays=[indices],
        chunk_size=(*source.data.shape[:-2], *target.chunks),
        dtype=source.dtype,
        fill_value=source.attrs["_FillValue"],
    )

    # Convert result back to xarray DataArray
    da: xr.DataArray = xr.DataArray(
        resampled_data,
        dims=source.dims,
        coords=_fill_in_coords(target.coords, source.coords, source.dims),
        name=source.name,
        attrs=source.attrs.copy(),
    )
    da: xr.DataArray = da.rio.write_crs(source.rio.crs)
    return da


def calculate_width_m(
    affine_transform: Affine, height: int, width: int
) -> TwoDArrayFloat32:
    """Calculate the width of each cell in a grid given its affine transform.

    Must be in a geographic coordinate system (degrees).

    Args:
        affine_transform: The affine transformation of the grid.
        height: The height of the grid (number of rows).
        width: The width of the grid (number of columns).

    Returns:
        A 2D array of cell widths in meters.
    """
    RADIUS_EARTH_EQUATOR: Literal[40075017] = 40075017  # m
    distance_1_degree_latitude: float = RADIUS_EARTH_EQUATOR / 360

    lat_idx = np.arange(0, height).repeat(width).reshape((height, width))
    lat = (lat_idx + 0.5) * affine_transform.e + affine_transform.f
    width_m = (
        distance_1_degree_latitude * np.cos(np.radians(lat)) * abs(affine_transform.a)
    )
    return width_m.astype(np.float32)


def calculate_height_m(
    affine_transform: Affine, height: int, width: int
) -> TwoDArrayFloat32:
    """Calculate the height of each cell in a grid given its affine transform.

    Must be in a geographic coordinate system (degrees).

    Args:
        affine_transform: The affine transformation of the grid.
        height: The height of the grid (number of rows).
        width: The width of the grid (number of columns).

    Returns:
        A 2D array of cell heights in meters.
    """
    RADIUS_EARTH_EQUATOR: Literal[40075017] = 40075017  # m
    distance_1_degree_latitude: float = RADIUS_EARTH_EQUATOR / 360
    height_m = distance_1_degree_latitude * abs(affine_transform.e)

    # Broadcast height_m to the full grid size (height, width)
    return np.full((height, width), height_m, dtype=np.float32)


def calculate_cell_area_m2(
    affine_transform: Affine, height: int, width: int
) -> TwoDArrayFloat32:
    """Calculate the area of each cell in a grid given its affine transform.

    Must be in a geographic coordinate system (degrees).

    Args:
        affine_transform: The affine transformation of the grid.
        height: The height of the grid (number of rows).
        width: The width of the grid (number of columns).

    Returns:
        A 2D array of cell areas in square meters.
    """
    width_m = calculate_width_m(affine_transform, height, width)
    height_m = calculate_height_m(affine_transform, height, width)
    return (width_m * height_m).astype(np.float32)


def clip_region(
    mask: xr.DataArray, *data_arrays: xr.DataArray, align: float | int | None
) -> tuple[xr.DataArray, ...]:
    """Use the given mask to clip the mask itself and the given data arrays.

    The clipping is done to the bounding box of the True values in the mask. The bounding box
    is aligned to the given align value. The align value is in the same units as the coordinates
    of the mask and data arrays.

    Args:
        mask: The mask to use for clipping. Must be a 2D boolean DataArray with x and y coordinates.
            True values indicate the area to keep.
        *data_arrays: The data arrays to clip. Must have the same x and y coordinates as the mask.
        align: Align the bounding box to a specific grid spacing. For example, when this is set to 1
            the bounding box will be aligned to whole numbers. If set to 0.5, the bounding box will
            be aligned to 0.5 intervals. If None, no alignment is done.

    Returns:
        A tuple containing the clipped mask and the clipped data arrays.

    Raises:
        ValueError: If the data arrays do not have the same shape or coordinates as the mask.
    """
    rows, cols = np.where(mask)
    mincol = cols.min()
    maxcol = cols.max()
    minrow = rows.min()
    maxrow = rows.max()

    minx = mask.x[mincol].item()
    maxx = mask.x[maxcol].item()
    miny = mask.y[minrow].item()
    maxy = mask.y[maxrow].item()

    xres, yres = mask.rio.resolution()

    if align is None:
        mincol_aligned = mincol
        maxcol_aligned = maxcol
        minrow_aligned = minrow
        maxrow_aligned = maxrow
    else:
        mincol_aligned = mincol + round(((minx // align * align) - minx) / xres)
        maxcol_aligned = maxcol + round(((maxx // align * align) + align - maxx) / xres)
        minrow_aligned = minrow + round(((miny // align * align) + align - miny) / yres)
        maxrow_aligned = maxrow + round((((maxy // align) * align) - maxy) / yres)
        if mincol_aligned < 0:
            raise ValueError(
                f"Aligned min column index is out of bounds: {mincol_aligned}"
            )
        if maxcol_aligned >= mask.x.size:
            raise ValueError(
                f"Aligned max column index is out of bounds: {maxcol_aligned}"
            )
        if minrow_aligned < 0:
            raise ValueError(
                f"Aligned min row index is out of bounds: {minrow_aligned}"
            )
        if maxrow_aligned >= mask.y.size:
            raise ValueError(
                f"Aligned max row index is out of bounds: {maxrow_aligned}"
            )

        assert math.isclose(mask.x[mincol_aligned] // align % 1, 0)
        assert math.isclose(mask.x[maxcol_aligned] // align % 1, 0)
        assert math.isclose(mask.y[minrow_aligned] // align % 1, 0)
        assert math.isclose(mask.y[maxrow_aligned] // align % 1, 0)

        assert mincol_aligned <= mincol
        assert maxcol_aligned >= maxcol
        assert minrow_aligned <= minrow
        assert maxrow_aligned >= maxrow

    clipped_mask = mask.isel(
        y=slice(minrow_aligned, maxrow_aligned),
        x=slice(mincol_aligned, maxcol_aligned),
    )
    clipped_arrays = []
    for da in data_arrays:
        if da.shape != mask.shape:
            raise ValueError("All data arrays must have the same shape as the mask.")
        if not np.array_equal(da.x, mask.x) or not np.array_equal(da.y, mask.y):
            raise ValueError(
                "All data arrays must have the same coordinates as the mask."
            )
        clipped_arrays.append(
            da.isel(
                y=slice(minrow_aligned, maxrow_aligned),
                x=slice(mincol_aligned, maxcol_aligned),
            )
        )
    return clipped_mask, *clipped_arrays


def rasterize_geometry(
    block: xr.DataArray,
    geometry: BaseGeometry,
    all_touched: bool,
) -> xr.DataArray:
    """Rasterize a geometry onto a block of a DataArray.

    Args:
        block: The block of the DataArray to rasterize onto. Must have x and y coordinates.
        geometry: The geometry to rasterize. Must be in the same CRS as the DataArray.
        all_touched: If True, all pixels touched by the geometry will be included in the mask.
            If False, only pixels whose center is within the geometry will be included.

    Returns:
        A boolean DataArray with the same shape and coordinates as the block, where True values indicate the presence of the geometry.
    """
    mask = rasterize(
        [(geometry, 1)],
        out_shape=block.shape,
        transform=block.rio.transform(recalc=True),
        nodata=False,
        all_touched=all_touched,
        dtype=np.int8,
    ).astype(bool)

    return xr.DataArray(mask, coords=block.coords, dims=block.dims, name="mask")


def clip_with_geometry(
    da: xr.DataArray,
    gdf: gpd.GeoDataFrame,
    all_touched: bool = False,
    drop: bool = False,
) -> xr.DataArray:
    """Clip a DataArray to the extent of a geometry.

    Args:
        da: The DataArray to clip. Must have x and y coordinates.
        gdf: The GeoDataFrame containing the geometry to clip with. Must be in the same CRS as the DataArray.
        all_touched: If True, all pixels touched by the geometry will be included in the mask.
            If False, only pixels whose center is within the geometry will be included.
        drop: If True, drop any empty slices from the clipped DataArray.

    Returns:
        A new DataArray clipped to the geometry.

    Raises:
        ValueError: If the DataArray does not have x and y coordinates.
        ValueError: If the geometry is not in the same CRS as the DataArray.
        ValueError: If the DataArray does not have a nodata value defined.
        ValueError: If the DataArray or GeoDataFrame are not the correct types.
    """
    if not isinstance(da, xr.DataArray):
        raise ValueError("da must be a DataArray")

    if not isinstance(gdf, gpd.GeoDataFrame):
        raise ValueError("gdf must be a GeoDataFrame")

    if "x" not in da.coords or "y" not in da.coords:
        raise ValueError(
            "DataArray must have x and y coordinates to use clip_with_geometry"
        )
    if da.rio.crs is None:
        raise ValueError("DataArray must have a CRS defined to use clip_with_geometry")

    if not da.rio.crs.equals(gdf.crs):
        raise ValueError(
            "Geometry must be in the same CRS as the DataArray to use clip_with_geometry"
        )

    if da.rio.nodata is None:
        raise ValueError(
            "DataArray must have nodata value defined to use clip_with_geometry"
        )

    if da.chunks:
        if drop is True:
            xmin, ymin, xmax, ymax = gdf.geometry.total_bounds
            da = da.rio.clip_box(xmin, ymin, xmax, ymax, crs=gdf.crs)

        rasterized = da.map_blocks(
            rasterize_geometry,
            args=[gdf.geometry.union_all(), all_touched],
            template=da.astype(bool),  # Tells dask the expected output shape/type
        )
        da_: xr.DataArray = da.where(rasterized, other=da.rio.nodata)
        assert da_.dtype == da.dtype
        da = da_
    else:
        da = da.rio.clip(gdf.geometry, all_touched=all_touched, drop=drop)
    return da


def get_linear_indices(da: xr.DataArray) -> xr.DataArray:
    """Get linear indices for each cell in a 2D DataArray.

    A linear index is a single integer that represents the position of a cell in a flattened version of the array.
    For a 2D array with shape (ny, nx), the linear index of a cell at position (row, column) is calculated as:
    `linear_index = row * nx + column`.

    Args:
        da: A 2D xarray DataArray with dimensions 'y' and 'x'.

    Returns:
        A 2D xarray DataArray of the same shape as `da`, where each cell contains its linear index.
        The linear index is calculated as `row * number_of_columns + column`.

    """
    # Get the sizes of the spatial dimensions
    ny, nx = da.sizes["y"], da.sizes["x"]

    # Create an array of sequential integers from 0 to ny*nx - 1
    grid_ids = np.arange(ny * nx).reshape(ny, nx)

    # Create a DataArray with the same coordinates and dimensions as your spatial grid
    grid_id_da: xr.DataArray = xr.DataArray(
        grid_ids,
        coords={
            "y": da.coords["y"],
            "x": da.coords["x"],
        },
        dims=["y", "x"],
    )

    return grid_id_da


def get_neighbor_cell_ids_for_linear_indices(
    cell_id: int, nx: int, ny: int, radius: int = 1
) -> list[int]:
    """Get the linear indices of the neighboring cells of a cell in a 2D grid.

    Linear indices are the indices of the cells in the flattened version of an array.
    For a 2D array with shape (ny, nx), the linear index of a cell at position (row, column)
    is calculated as:
        `linear_index = row * nx + column`.

    Args:
        cell_id: The linear index of the cell for which to find neighbors.
        nx: The number of columns in the grid.
        ny: The number of rows in the grid.
        radius: The radius around the cell to consider as neighbors. Default is 1.

    Returns:
        A list of linear indices of the neighboring cells.

    """
    row: int = cell_id // nx
    col: int = cell_id % nx

    neighbor_cell_ids: list[int] = []
    for dr in range(-radius, radius + 1):
        for dc in range(-radius, radius + 1):
            if dr == 0 and dc == 0:
                continue  # Skip the cell itself
            r: int = row + dr
            c: int = col + dc
            if 0 <= r < ny and 0 <= c < nx:
                neighbor_id: int = r * nx + c
                neighbor_cell_ids.append(neighbor_id)
    return neighbor_cell_ids


@contextmanager
def create_temp_zarr(
    da: xr.DataArray,
    name: str = "tmp",
    shards: dict[str, int] | None = None,
    **kwargs: Any,
) -> Generator[xr.DataArray, None, None]:
    """Create a DataArray to a temporary Zarr file with specified chunks.

    This context manager writes the DataArray to a temporary Zarr file and yields
    the lazily opened DataArray. The temporary file is cleaned up when the context exits.

    Args:
        da: The DataArray to create.
        name: Name suffix for the temporary file.
        shards: Optional dictionary specifying sharding for dimensions, e.g. {"time": 30}.
        **kwargs: Additional keyword arguments to pass to `write_zarr`.

    Yields:
        The created DataArray opened from the temporary Zarr file.

    Raises:
        ValueError: If the input DataArray does not have a CRS defined.
    """
    if da.rio.crs is None:
        raise ValueError("DataArray must have a CRS defined to use create_temp_zarr")

    temp_da = write_zarr(
        da,
        path=None,
        crs=da.rio.crs,
        progress=True,
        compression_level=1,
        shards=shards,
    )
    yield temp_da


def rechunk_zarr_file(
    input_path: Path | str,
    output_path: Path | str,
    how: Literal["time-optimized", "space-optimized", "balanced"],
    intermediate: bool = True,
) -> None:
    """Rechunk a Zarr file to a new Zarr file with optimized chunking.

    Args:
        input_path: Path to the input Zarr file.
        output_path: Path to the output Zarr file.
        how: How to rechunk the file. Options:
            - "time-optimized": Optimized for time series access (small x/y, large time).
            - "space-optimized": Optimized for spatial access (large x/y, small time).
            - "balanced": Balanced access (medium chunks).
        intermediate: Whether to use an intermediate rechunking step (recommended for large files).
            This may be somewhat slower but drastically reduces memory usage and can prevent out-of-memory errors.

    Raises:
        ValueError: If `how` is not one of the specified options.
    """
    input_path = Path(input_path)
    output_path = Path(output_path)

    da: xr.DataArray = read_zarr(input_path)

    # Determine chunks based on strategy
    if how == "time-optimized":
        x_chunk, y_chunk, time_chunk = 10, 10, da.sizes.get("time", 1)
        shards = None
    elif how == "space-optimized":
        x_chunk, y_chunk, time_chunk = 350, 350, 1
        shards = {"time": 30}
    elif how == "balanced":
        x_chunk, y_chunk, time_chunk = 50, 50, 50
        shards = None
    else:
        raise ValueError(
            f"Unknown rechunking strategy: {how}, must be 'time-optimized', 'space-optimized', or 'balanced'"
        )

    if intermediate:
        # Check if immediate chunking is beneficial (if strategies are very different)
        # For simplicity, we use balanced 50x50x50 as intermediate if target is not balanced
        # Or just always use balanced intermediate
        print(
            "Creating intermediate rechunked Zarr with 50x50 spatial chunks and 50 time chunks..."
        )
        ctx = create_temp_zarr(
            da.chunk({"x": 50, "y": 50, "time": 50}),
            name="intermediate",
        )
    else:
        # No intermediate step, directly rechunk from source to target
        # Null context that just yields the original DataArray
        ctx: nullcontext[xr.DataArray] = nullcontext(da)

    with ctx as source_da:
        print(
            f"Rechunking Zarr with strategy '{how}' (x_chunk={x_chunk}, y_chunk={y_chunk}, time_chunk={time_chunk}, shards={shards})..."
        )
        write_zarr(
            source_da.chunk({"x": x_chunk, "y": y_chunk, "time": time_chunk}),
            output_path,
            crs=da.rio.crs,
            shards=shards,
            progress=True,
        )
