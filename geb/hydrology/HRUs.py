"""This module contains classes and functions to handle Hydrological Response Units (HRUs) and grid cells."""

import math
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal, cast, overload

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import xarray as xr
import zarr
from affine import Affine
from numba import njit, prange
from numpy.typing import DTypeLike
from scipy.spatial import KDTree

from geb.geb_types import (
    AnyDArrayWithScalar,
    Array,
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    ArrayInt64,
    ArrayWithScalar,
    T_OneorTwoDArray,
    ThreeDArray,
    ThreeDArrayFloat32,
    ThreeDArrayWithScalar,
    TwoDArray,
    TwoDArrayBool,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
    TwoDArrayInt32,
    TwoDArrayWithScalar,
)
from geb.hydrology.landcovers import FOREST, GRASSLAND_LIKE, OPEN_WATER, SEALED
from geb.numba_config import NUMBA_CACHE
from geb.store import Bucket
from geb.workflows.io import read_grid, read_zarr
from geb.workflows.raster import (
    compress,
    decompress_with_mask,
    fillna_2d,
    interpolate_na_2d,
)

if TYPE_CHECKING:
    from geb.model import GEBModel


def determine_nearest_river_cell(
    upstream_area: TwoDArrayFloat32,
    HRU_to_grid: ArrayInt32,
    mask: TwoDArrayBool,
    threshold_m2: float | int,
) -> ArrayInt32:
    """This function finds the nearest river cell to each HRU.

    It does so by first selecting the rivers, by checking if the upstream area is
    above a certain threshold. then for each grid cell, it finds the nearest
    river cell. Finally, it maps the nearest river cell to each HRU.

    Args:
        upstream_area: 2D-array of upstream area in m².
        HRU_to_grid: Array mapping HRUs to grid cells.
        mask: Mask of the study area.
        threshold_m2: Threshold in m² to consider a cell as a river.

    Returns:
        For each HRU, the index of the nearest river cell in the valid grid cells.
    """
    valid_indices = np.argwhere(~mask)
    valid_values = upstream_area[~mask]

    grid_cells_above_threshold_mask: npt.NDArray[np.bool_] = valid_values > threshold_m2
    grid_cells_above_threshold_indices: npt.NDArray[np.int64] = valid_indices[
        grid_cells_above_threshold_mask
    ]
    grid_cells_above_threshold_indices_in_valid: npt.NDArray[np.int64] = np.flatnonzero(
        grid_cells_above_threshold_mask
    )

    tree: KDTree = KDTree(grid_cells_above_threshold_indices)
    distances, indices_in_above = tree.query(valid_indices)

    nearest_indices_in_valid: ArrayInt32 = (
        grid_cells_above_threshold_indices_in_valid[indices_in_above]
    ).astype(np.int32)

    assert nearest_indices_in_valid.max() < (~mask).sum()

    return nearest_indices_in_valid[HRU_to_grid]


def load_water_demand_xr(filepath: str | Path) -> xr.Dataset:
    """Load a water demand dataset from disk.

    Args:
        filepath: Path to the water demand dataset file.

    Returns:
        An xarray Dataset containing the water demand data.
    """
    return xr.open_dataset(
        filepath,
        engine="zarr",
        consolidated=False,
    )


@njit(cache=NUMBA_CACHE, parallel=True)
def _to_grid_1d(
    data: ArrayFloat32,
    cell_start_indices: ArrayInt32,
    grid_to_HRU: ArrayInt32,
    land_use_ratio: ArrayFloat32,
) -> ArrayFloat32:
    """Numba parallel kernel for 1D HRU → grid weighted mean.

    Fuses the element-wise multiply with the per-cell accumulation in a
    single pass, parallelised over grid cells with prange.

    Args:
        data: HRU values, shape (n_HRUs,).
        cell_start_indices: Inclusive start index of each grid cell's HRUs (size n_grid_cells).
        grid_to_HRU: Exclusive end index of each grid cell's HRUs (size n_grid_cells).
        land_use_ratio: Fractional area of each HRU within its grid cell.

    Returns:
        Weighted-mean per grid cell, shape (n_grid_cells,).
    """
    n_grid_cells: int = grid_to_HRU.size
    out: ArrayFloat32 = np.empty(n_grid_cells, dtype=np.float32)
    for i in prange(n_grid_cells):
        start: int = cell_start_indices[i]
        end: int = grid_to_HRU[i]
        s: np.float32 = np.float32(0.0)
        for j in range(start, end):
            s += data[j] * land_use_ratio[j]
        out[i] = s
    return out


@njit(cache=NUMBA_CACHE, parallel=True)
def _to_grid_2d_from_hru(
    data: TwoDArrayFloat32,
    cell_start_indices: ArrayInt32,
    grid_to_HRU: ArrayInt32,
    land_use_ratio: ArrayFloat32,
) -> TwoDArrayFloat32:
    """Numba parallel kernel for 2D HRU-major (n_HRUs, n_timesteps) → grid weighted mean.

    Parallelised over grid cells. For each grid cell, all timesteps are accumulated
    contiguously per HRU, pulling the entire cell's timesteps into cache at once
    and eliminating the need for an expensive matrix transpose.

    Args:
        data: HRU values, shape (n_HRUs, n_timesteps).
        cell_start_indices: Inclusive start index of each grid cell's HRUs (size n_grid_cells).
        grid_to_HRU: Exclusive end index of each grid cell's HRUs (size n_grid_cells).
        land_use_ratio: Fractional area of each HRU within its grid cell.

    Returns:
        Weighted-mean per grid cell, shape (n_timesteps, n_grid_cells).
    """
    n_timesteps: int = data.shape[1]
    n_grid_cells: int = grid_to_HRU.size
    out: TwoDArrayFloat32 = np.zeros((n_timesteps, n_grid_cells), dtype=np.float32)
    for i in prange(n_grid_cells):
        start: int = cell_start_indices[i]
        end: int = grid_to_HRU[i]
        for j in range(start, end):
            hru_area_ratio: np.float32 = land_use_ratio[j]
            for t in range(n_timesteps):
                out[t, i] += data[j, t] * hru_area_ratio
    return out


@njit(cache=NUMBA_CACHE, parallel=True)
def _to_grid_2d(
    data: TwoDArrayFloat32,
    cell_start_indices: ArrayInt32,
    grid_to_HRU: ArrayInt32,
    land_use_ratio: ArrayFloat32,
) -> TwoDArrayFloat32:
    """Numba parallel kernel for 2D HRU → grid weighted mean.

    Parallelised over grid cells. For each cell the inner loops over rows and
    HRUs are sequential, keeping memory access for `data` and `land_use_ratio`
    localised within each thread.

    Args:
        data: HRU values, shape (n_rows, n_HRUs).
        cell_start_indices: Inclusive start index of each grid cell's HRUs (size n_grid_cells).
        grid_to_HRU: Exclusive end index of each grid cell's HRUs (size n_grid_cells).
        land_use_ratio: Fractional area of each HRU within its grid cell.

    Returns:
        Weighted-mean per grid cell, shape (n_rows, n_grid_cells).
    """
    n_rows: int = data.shape[0]
    n_grid_cells: int = grid_to_HRU.size
    out: TwoDArrayFloat32 = np.empty((n_rows, n_grid_cells), dtype=np.float32)
    for i in prange(n_grid_cells):
        start: int = cell_start_indices[i]
        end: int = grid_to_HRU[i]
        for t in range(n_rows):
            s: np.float32 = np.float32(0.0)
            for j in range(start, end):
                s += data[t, j] * land_use_ratio[j]
            out[t, i] = s
    return out


@overload
def to_grid(
    data: ArrayFloat32,
    grid_to_HRU: ArrayInt32,
    land_use_ratio: ArrayFloat32,
) -> ArrayFloat32: ...


@overload
def to_grid(
    data: TwoDArrayFloat32,
    grid_to_HRU: ArrayInt32,
    land_use_ratio: ArrayFloat32,
) -> TwoDArrayFloat32: ...


def to_grid(
    data: ArrayFloat32 | TwoDArrayFloat32,
    grid_to_HRU: ArrayInt32,
    land_use_ratio: ArrayFloat32,
) -> ArrayFloat32 | TwoDArrayFloat32:
    """Convert HRU data to grid scale using a weighted mean.

    HRUs within each grid cell are aggregated by computing the weighted sum
    `sum(data * land_use_ratio)` per cell using numba parallel kernels
    (`prange` over grid cells). The multiply and accumulate are fused into a
    single pass, avoiding the intermediate `weighted` array that
    `np.add.reduceat` would require.

    Args:
        data: HRU values to aggregate. Shape (n_HRUs,) or (n_rows, n_HRUs).
            Must be float32.
        grid_to_HRU: Exclusive end index of each grid cell's HRUs in the sorted
            HRU array (size n_grid_cells). grid_to_HRU[i] is the start index of
            grid cell i+1.
        land_use_ratio: Fractional area of each HRU within its grid cell.
            Must sum to 1.0 per cell.

    Returns:
        Weighted-mean values per grid cell. Shape (n_grid_cells,) for 1D input,
        or (n_rows, n_grid_cells) for 2D input.

    Raises:
        NotImplementedError: If data is not a 1D or 2D array.
    """
    n_grid_cells: int = grid_to_HRU.size
    cell_start_indices: ArrayInt32 = np.empty(n_grid_cells, dtype=np.int32)
    cell_start_indices[0] = 0
    cell_start_indices[1:] = grid_to_HRU[:-1]
    if data.ndim == 1:
        return _to_grid_1d(
            cast(ArrayFloat32, data), cell_start_indices, grid_to_HRU, land_use_ratio
        )
    elif data.ndim == 2:
        if data.shape[0] == grid_to_HRU[-1]:
            return _to_grid_2d_from_hru(
                cast(TwoDArrayFloat32, data),
                cell_start_indices,
                grid_to_HRU,
                land_use_ratio,
            )
        return _to_grid_2d(
            cast(TwoDArrayFloat32, data),
            cell_start_indices,
            grid_to_HRU,
            land_use_ratio,
        )
    else:
        raise NotImplementedError("Only 1D and 2D arrays are supported")


def to_HRU(
    data: Array,
    HRU_to_grid: ArrayInt32,
) -> Array:
    """Convert grid data to HRU scale using fancy indexing.

    Each HRU receives the value of its parent grid cell, identified by HRU_to_grid.

    Args:
        data: The grid data to be converted (1D array of compressed grid values).
        HRU_to_grid: Array of size n_HRUs. Each value is the compressed grid cell index
            that the HRU belongs to.

    Returns:
        output_data: Data converted to HRUs (1D array of size n_HRUs).
    """
    return data[HRU_to_grid]


class BaseVariables:
    """This class has some basic functions that can be used for variables regardless of scale."""

    mask: TwoDArrayBool

    def __init__(self) -> None:
        """Initialize BaseVariables class."""
        pass

    @property
    def shape(self) -> tuple[int, int]:
        """Get the shape of the uncompressed variable by returning the shape of the mask.

        Returns:
            shape: Shape of the uncompressed variable.
        """
        return self.mask.shape


class GridVariables(Bucket):
    """This class contains functions to handle variables on the grid scale."""

    heads: TwoDArrayFloat64
    capillar: ArrayFloat32
    karst_storage_m: ArrayFloat64
    epikarst_storage_m: ArrayFloat64
    minimum_temperature_index_record: TwoDArrayFloat32
    pending_river_transmission_loss_m3: ArrayFloat64
    pending_groundwater_drainage_m3: ArrayFloat64
    layer_boundary_elevation: TwoDArrayFloat32
    elevation: ArrayFloat32
    specific_yield: TwoDArrayFloat32
    groundwater_hydraulic_conductivity_m_per_day: TwoDArrayFloat32
    upstream_area: ArrayFloat32
    upstream_area_n_cells: ArrayInt32
    river_mannings: ArrayFloat32
    river_length: ArrayFloat32
    river_storage_alpha: ArrayFloat32
    river_storage_beta: ArrayFloat32
    cell_area: ArrayFloat32
    waterbody_ids: ArrayInt32
    discharge_m3_s: ArrayFloat32
    discharge_in_rivers_m3_s_substep: ArrayFloat32
    waterbody_outflow_points: ArrayInt32
    discharge_m3_s_per_substep: TwoDArrayFloat32
    retention_basin_storage_m3_per_substep: TwoDArrayFloat32
    river_width_alpha: ArrayFloat32
    river_width_beta: ArrayFloat32
    overland_flow_buffer: TwoDArrayFloat32
    retention_basin_storage_m3: ArrayFloat32
    river_storage_m3: ArrayFloat64
    river_slope_m_per_m: ArrayFloat32
    water_stage_m: ArrayFloat32
    river_transmission_loss_m3: ArrayFloat32


class Grid(BaseVariables):
    """This class is to store data in the 'normal' grid cells. This class works with compressed and uncompressed arrays. On initialization of the class, the mask of the study area is read from disk. This is the shape of any uncompressed array. Many values in this array, however, fall outside the stuy area as they are masked. Therefore, the array can be compressed by saving only the non-masked values.

    On initialization, as well as geotransformation and cell size are set, and the cell area is read from disk.

    Then, the mask is compressed by removing all masked cells, resulting in a compressed array.
    """

    var: GridVariables
    transform: Affine
    cell_area_uncompressed: TwoDArrayFloat32

    def __init__(self, data: Data, model: GEBModel) -> None:
        """Initialize Grid class.

        Args:
            data: Data class for model. Contains the various types of grids used in the GEB Model.
            model: The GEB model.
        """
        self.data = data
        self.model = model
        self.var = cast(
            GridVariables, self.model.store.create_bucket("hydrology.grid.var")
        )

        self.scaling = 1
        mask, self.transform, self.crs = read_grid(
            self.model.files["grid"]["mask"], return_transform_and_crs=True, ndim=2
        )
        self.mask = mask.astype(bool)
        self.gt = self.transform.to_gdal()
        self.bounds = (
            self.transform.c,
            self.transform.f + self.transform.e * mask.shape[0],
            self.transform.c + self.transform.a * mask.shape[1],
            self.transform.f,
        )
        self.lon = np.linspace(
            self.transform.c + self.transform.a / 2,
            self.transform.c + self.transform.a * mask.shape[1] - self.transform.a / 2,
            mask.shape[1],
        )
        self.lat = np.linspace(
            self.transform.f + self.transform.e / 2,
            self.transform.f + self.transform.e * mask.shape[0] - self.transform.e / 2,
            mask.shape[0],
        )

        assert math.isclose(self.transform.a, -self.transform.e)
        self.cell_size = self.transform.a

        self.cell_area_uncompressed = read_grid(
            self.model.files["grid"]["cell_area"], ndim=2
        )

        self.mask_flat = self.mask.ravel()
        self.compressed_size = self.mask_flat.size - self.mask_flat.sum()
        self.var.cell_area = self.compress(self.cell_area_uncompressed)
        self.linear_mapping: TwoDArrayInt32 = self.create_linear_mapping(self.mask)

        BaseVariables.__init__(self)

    @property
    def lonlat(self) -> TwoDArrayFloat32:
        """Get longitude and latitude for each grid cell.

        Returns:
            lonlat: 2D array of shape (n_cells, 2) with longitude and latitude.
        """
        lonlat: TwoDArrayFloat32 = np.empty((self.compressed_size, 2), dtype=np.float32)
        lon_grid, lat_grid = np.meshgrid(self.lon, self.lat)
        lonlat[:, 0] = self.compress(lon_grid)
        lonlat[:, 1] = self.compress(lat_grid)
        return lonlat

    def create_linear_mapping(self, mask: TwoDArrayBool) -> TwoDArrayInt32:
        """Create a linear mapping from uncompressed to compressed indices.

        Returns:
            mapping: Linear mapping array.
        """
        mapping = np.full(mask.shape, -1, dtype=np.int32)
        mapping[~mask] = np.arange(self.compressed_size, dtype=np.int32)
        return mapping

    def full(self, *args: Any, **kwargs: Any) -> TwoDArrayFloat32:
        """Return a full array with size of mask. Takes any other argument normally used in np.full.

        Args:
            *args: Variable length argument list.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            array: Full array of mask size.
        """
        return np.full(self.mask.shape, *args, **kwargs)

    @overload
    def full_compressed(
        self, fill_value: Any, dtype: type[np.float64], **kwargs: Any
    ) -> ArrayFloat64: ...

    @overload
    def full_compressed(
        self, fill_value: Any, dtype: type[np.int32], **kwargs: Any
    ) -> ArrayInt32: ...

    @overload
    def full_compressed(
        self, fill_value: Any, dtype: type[np.int64] = ..., **kwargs: Any
    ) -> ArrayInt64: ...

    @overload
    def full_compressed(
        self, fill_value: Any, dtype: type[np.bool_], **kwargs: Any
    ) -> ArrayBool: ...

    @overload
    def full_compressed(
        self, fill_value: Any, dtype: type[np.float32] = ..., **kwargs: Any
    ) -> ArrayFloat32: ...

    def full_compressed(
        self, fill_value: Any, dtype: DTypeLike = np.float32, **kwargs: Any
    ) -> Array:
        """Return a full array with size of compressed array. Takes any other argument normally used in np.full.

        Args:
            fill_value: Value to fill the array with.
            dtype: Data type of the array. Defaults to np.float32.
            **kwargs: Arbitrary keyword arguments.

        Returns:
            array: Full array of compressed size.
        """
        return np.full(self.compressed_size, fill_value, dtype=dtype, **kwargs)

    @overload
    def compress(self, array: TwoDArrayWithScalar) -> ArrayWithScalar: ...

    @overload
    def compress(self, array: ThreeDArrayWithScalar) -> TwoDArrayWithScalar: ...

    def compress(
        self,
        array: TwoDArrayWithScalar | ThreeDArrayWithScalar,
    ) -> ArrayWithScalar | TwoDArrayWithScalar:
        """Compress array.

        Args:
            array: Uncompressed array.

        Returns:
            array: Compressed array.
        """
        return compress(array, self.mask)

    def decompress(
        self, array: np.ndarray, fillvalue: int | float | None = None
    ) -> np.ndarray:
        """Decompress array.

        Args:
            array: Compressed array.
            fillvalue: Value to use for masked values. If None, uses NaN for float arrays and 0 for int arrays.

        Returns:
            array: Decompressed array.
        """
        return decompress_with_mask(array, self.mask, fillvalue=fillvalue)

    def plot(self, array: np.ndarray) -> None:
        """Plot array.

        Args:
            array: Array to plot.
        """
        import matplotlib.pyplot as plt

        plt.imshow(array)
        plt.show()

    def plot_compressed(
        self, array: np.ndarray, fillvalue: int | float | None = None
    ) -> None:
        """Plot compressed array.

        Args:
            array: Compressed array to plot.
            fillvalue: Value to use for masked values. If None, uses NaN for float arrays and 0 for int arrays.
        """
        self.plot(self.decompress(array, fillvalue=fillvalue))

    @overload
    def load2d(self, filepath: Path, compress: Literal[True] = True) -> Array: ...

    @overload
    def load2d(self, filepath: Path, compress: Literal[False] = False) -> TwoDArray: ...

    def load2d(self, filepath: Path, compress: bool = True) -> Array | TwoDArray:
        """Load array from disk.

        Args:
            filepath: Filepath of map.
            compress: Whether to compress array.

        Returns:
            array: Loaded array.
        """
        data = read_grid(filepath, ndim=2, return_transform_and_crs=False)
        if compress:
            data = self.data.grid.compress(data)
        return data

    @overload
    def load3d(self, filepath: Path, compress: Literal[True] = True) -> TwoDArray: ...

    @overload
    def load3d(
        self, filepath: Path, compress: Literal[False] = False
    ) -> ThreeDArray: ...

    def load3d(self, filepath: Path, compress: bool = True) -> TwoDArray | ThreeDArray:
        """Load array from disk.

        Args:
            filepath: Filepath of map.
            compress: Whether to compress array.

        Returns:
            array: Loaded array.
        """
        data = read_grid(filepath, ndim=3, return_transform_and_crs=False)
        if compress:
            data = self.data.grid.compress(data)
        return data

    @property
    def pr_kg_per_m2_per_s(self) -> TwoDArrayFloat32:
        """Get precipitation rate for grid in kg/m²/s."""
        return self.model.forcing.load("pr_kg_per_m2_per_s")

    @property
    def ps_pascal(self) -> TwoDArrayFloat32:
        """Get surface pressure for grid in Pa."""
        return self.model.forcing.load("ps_pascal")

    @property
    def rlds_W_per_m2(self) -> TwoDArrayFloat32:
        """Get downward longwave radiation for grid in W/m²."""
        return self.model.forcing.load("rlds_W_per_m2")

    @property
    def rsds_W_per_m2(self) -> TwoDArrayFloat32:
        """Get downward shortwave radiation for grid in W/m²."""
        return self.model.forcing.load("rsds_W_per_m2")

    @property
    def tas_2m_K(self) -> TwoDArrayFloat32:
        """Get air temperature at 2m for grid in K."""
        return self.model.forcing.load("tas_2m_K")

    @property
    def dewpoint_tas_2m_K(self) -> TwoDArrayFloat32:
        """Get dewpoint temperature at 2m for grid in K."""
        return self.model.forcing.load("dewpoint_tas_2m_K")

    @property
    def wind_u10m_m_per_s(self) -> TwoDArrayFloat32:
        """Get u-component of wind at 10m for grid in m/s."""
        return self.model.forcing.load("wind_u10m_m_per_s")

    @property
    def wind_v10m_m_per_s(self) -> TwoDArrayFloat32:
        """Get v-component of wind at 10m for grid in m/s."""
        return self.model.forcing.load("wind_v10m_m_per_s")

    @property
    def spei_uncompressed(self) -> TwoDArrayFloat32:
        """Get uncompressed version of SPEI.

        We want to get the closest SPEI value, so if we are in the second
        half of the month, we want to get the first day of the next month.

        This is UNLESS we are at the end of the model run and the next
        SPEI value does not exist, in which case we want to keep using the
        last SPEI value available.
        """
        current_time: datetime = self.model.current_time

        # Determine the nearest first day of the month
        if current_time.day <= 15:
            spei_time: datetime = current_time.replace(day=1)
        else:
            # Move to the first day of the next month
            if current_time.month == 12:
                spei_time: datetime = current_time.replace(
                    year=current_time.year + 1, month=1, day=1
                )
            else:
                spei_time: datetime = current_time.replace(
                    month=current_time.month + 1, day=1
                )

            # Check if we ran out of SPEI data. If we did, revert to using the last month
            if (
                np.datetime64(spei_time, "ns")
                > self.model.forcing["SPEI"].reader.datetime_index[-1]
            ):
                spei_time: datetime = current_time.replace(day=1)

        spei_compressed: TwoDArrayFloat32 = self.model.forcing.load(
            name="SPEI", dt=spei_time
        )
        nodata = np.nan
        assert spei_compressed.ndim == 2 and spei_compressed.shape[1] == 1
        spei_decompressed = self.decompress(spei_compressed[:, 0])
        spei_decompressed_filled = fillna_2d(spei_decompressed, nodata=nodata)
        return spei_decompressed_filled

    @property
    def gev_c(self) -> xr.DataArray:
        """Get GEV (Generalized Extreme Value distribution) shape parameter of SPEI for grid."""
        gev_grid = read_zarr(self.model.files["other"]["climate/gev_c"])
        gev_grid_interpolated = interpolate_na_2d(gev_grid)
        return gev_grid_interpolated

    @property
    def gev_loc(self) -> xr.DataArray:
        """Get GEV (Generalized Extreme Value distribution) location parameter of SPEI for grid."""
        gev_grid = read_zarr(self.model.files["other"]["climate/gev_loc"])
        gev_grid_interpolated = interpolate_na_2d(gev_grid)
        return gev_grid_interpolated

    @property
    def gev_scale(self) -> xr.DataArray:
        """Get GEV (Generalized Extreme Value distribution) scale parameter of SPEI for grid."""
        gev_grid = read_zarr(self.model.files["other"]["climate/gev_scale"])
        gev_grid_interpolated = interpolate_na_2d(gev_grid)
        return gev_grid_interpolated

    @property
    def pr_gev_c(self) -> xr.DataArray:
        """Get GEV (Generalized Extreme Value distribution) shape parameter of rainfall distribution for grid."""
        gev_grid = read_zarr(self.model.files["other"]["climate/pr_gev_c"])
        gev_grid_interpolated = interpolate_na_2d(gev_grid)
        return gev_grid_interpolated

    @property
    def pr_gev_loc(self) -> xr.DataArray:
        """Get GEV (Generalized Extreme Value distribution) location parameter of rainfall distribution for grid."""
        gev_grid = read_zarr(self.model.files["other"]["climate/pr_gev_loc"])
        gev_grid_interpolated = interpolate_na_2d(gev_grid)
        return gev_grid_interpolated

    @property
    def pr_gev_scale(self) -> xr.DataArray:
        """Get GEV (Generalized Extreme Value distribution) scale parameter of rainfall distribution for grid."""
        gev_grid = read_zarr(self.model.files["other"]["climate/pr_gev_scale"])
        gev_grid_interpolated = interpolate_na_2d(gev_grid)
        return gev_grid_interpolated


class HRUVariables(Bucket):
    """This class contains functions to handle variables on the HRU scale."""

    daily_reference_evapotranspiration_grass_m: ArrayFloat32
    variable_runoff_shape_beta: ArrayFloat32
    interception_storage_m: ArrayFloat32
    snow_enthalpy_J_per_m2: TwoDArrayFloat32
    liquid_water_in_snow_m: TwoDArrayFloat64
    snow_water_equivalent_m: TwoDArrayFloat64
    snow_density_kg_per_m3: TwoDArrayFloat32
    snow_albedo: ArrayFloat32
    topwater_m: ArrayFloat32
    reservoir_command_areas: ArrayInt32
    cell_area: ArrayFloat32
    land_use_type: ArrayInt32
    land_use_ratio: ArrayFloat32
    land_owners: ArrayInt32
    elevation_zone: ArrayInt32
    HRU_to_grid: ArrayInt32
    grid_to_HRU: ArrayInt32
    nearest_river_grid_cell: ArrayInt32
    linear_mapping: TwoDArrayInt32
    crop_age_days_map: ArrayInt32
    potential_evapotranspiration_crop_life: ArrayFloat32
    actual_evapotranspiration_crop_life: ArrayFloat32
    actual_evapotranspiration_crop_life_per_crop_stage: TwoDArrayFloat32
    potential_evapotranspiration_crop_life_per_crop_stage: TwoDArrayFloat32
    crop_map: ArrayInt32
    topwater: ArrayFloat32
    packed_soil_properties: ThreeDArrayFloat32
    soil_layer_height_m: TwoDArrayFloat32
    water_content_field_capacity_m: TwoDArrayFloat32
    water_content_m: TwoDArrayFloat32
    water_content_saturated_m: TwoDArrayFloat32
    water_content_wilting_point_m: TwoDArrayFloat32
    water_content_residual_m: TwoDArrayFloat32
    crop_harvest_age_days: ArrayInt32
    crop_heat_units_C_day: ArrayFloat32
    crop_heat_units_at_harvest_C_day: ArrayFloat32
    silt_percentage: TwoDArrayFloat32
    clay_percentage: TwoDArrayFloat32
    sand_percentage: TwoDArrayFloat32
    bubbling_pressure_m_positive: TwoDArrayFloat32
    lambda_pore_size_distribution: TwoDArrayFloat32
    horizontal_saturated_hydraulic_conductivity_m_per_s: TwoDArrayFloat32
    vertical_saturated_hydraulic_conductivity_m_per_s: TwoDArrayFloat32
    regolith_fine_earth_vertical_conductivity_m_per_s: ArrayFloat32
    organic_matter_percentage: TwoDArrayFloat32
    bulk_density_kg_per_dm3: TwoDArrayFloat32
    thermal_conductivity_saturated_unfrozen_W_per_m_K: TwoDArrayFloat32
    thermal_conductivity_saturated_frozen_W_per_m_K: TwoDArrayFloat32
    thermal_conductivity_dry_soil_W_per_m_K: TwoDArrayFloat32
    crop_group_number_forest: ArrayFloat32
    crop_group_number_grassland_like: ArrayFloat32
    leaf_area_index_forest: TwoDArrayFloat32
    leaf_area_index_grassland_like: TwoDArrayFloat32
    cell_length: ArrayFloat32
    water_depth_in_field: ArrayFloat32
    slope_m_per_m: ArrayFloat32
    cover: ArrayFloat32
    plant_height: ArrayFloat32
    no_erosion: ArrayBool
    tillaged: ArrayBool
    no_vegetation: ArrayBool
    stem_diameter: ArrayFloat32
    no_elements: ArrayFloat32
    canopy_cover: ArrayFloat32
    stem_diameter_harvested: ArrayFloat32
    no_elements_harvested: ArrayFloat32
    soil_enthalpy_J_per_m2: TwoDArrayFloat32
    soil_temperature_C: TwoDArrayFloat32
    solid_heat_capacity_J_per_m2_K: TwoDArrayFloat32
    solid_thermal_conductivity_W_per_m_K: TwoDArrayFloat32
    deep_soil_temperature_C: ArrayFloat32
    groundwater_depth_previous_day_m: ArrayFloat32
    wetting_front_depth_m: ArrayFloat32
    wetting_front_suction_head_m: ArrayFloat32
    wetting_front_moisture_deficit: ArrayFloat32
    crust_rain_m: ArrayFloat32
    macropore_contact_time_s: ArrayFloat32
    macropore_storage_m: ArrayFloat32
    green_ampt_active_layer_idx: ArrayInt32
    hillslope_length_m: ArrayFloat32


class HRUs(BaseVariables):
    """This class forms the basis for the HRUs. To create the `HRUs`, each individual field owned by a farmer becomes a `HRU` first. Then, in addition, each other land use type becomes a separate HRU. `HRUs` never cross cell boundaries. This means that farmers whose fields are dispersed across multiple cells are simulated by multiple `HRUs`. Here, we assume that each `HRU`, is relatively homogeneous as it each `HRU` is operated by 1) a single farmer, or by a single other (i.e., non-farm) land-use type and 2) never crosses the boundary a hydrological model cell.

    On initalization, the mask of the study area for the cells are loaded first, and a mask on the maximum resolution of the HRUs is created. In this case, the maximum resolution of the HRUs is 20 times higher than the mask. Then the HRUs are actually created.

    Args:
        data: Data class for model.
        model: The GEB model.
    """

    var: HRUVariables

    def __init__(self, data: Data, model: GEBModel) -> None:
        """Initialize HRUs class.

        Args:
            data: Data class for model. Contains the various types of grids used in the GEB Model.
            model: The GEB model.
        """
        self.data: Data = data
        self.model: GEBModel = model

        subgrid: zarr.Group = zarr.open_group(
            self.model.files["subgrid"]["mask"], mode="r"
        )
        assert isinstance(subgrid, zarr.Group)
        y = subgrid["y"]
        x = subgrid["x"]
        assert isinstance(y, zarr.Array) and isinstance(x, zarr.Array)

        submask_height: int = y.size
        submask_width: int = x.size

        self.scaling = submask_height // self.data.grid.shape[0]
        assert submask_width // self.data.grid.shape[1] == self.scaling

        self.transform = self.data.grid.transform * Affine.scale(1 / self.scaling)
        self.crs = self.data.grid.crs

        self.gt = self.transform.to_gdal()

        self.mask = self.data.grid.mask.repeat(self.scaling, axis=0).repeat(
            self.scaling, axis=1
        )
        self.cell_size = self.data.grid.cell_size / self.scaling

        # get lats and lons for subgrid
        self.lon = np.linspace(
            self.gt[0] + self.gt[1] / 2,
            self.gt[0] + self.gt[1] * submask_width - self.gt[1] / 2,
            submask_width,
        )
        self.lat = np.linspace(
            self.gt[3] + self.gt[5] / 2,
            self.gt[3] + self.gt[5] * submask_height - self.gt[5] / 2,
            submask_height,
        )
        BaseVariables.__init__(self)

        if self.model.in_spinup:
            self.spinup()

    def spinup(self) -> None:
        """Create HRUs based on land cover and use.

        Creates the HRUs by reading the land use and farm maps and analysing them per grid cell.
        Each land use type becomes a separate HRU, and each farm field becomes a separate HRU.

        In addition, several mapping arrays are created to map between HRUs and grid cells. These are
        later used in functions to convert between HRU and grid scales.
        """
        self.var: HRUVariables = cast(
            HRUVariables,
            self.model.store.create_bucket("hydrology.HRU.var"),
        )

        (
            self.var.land_use_type,
            self.var.land_use_ratio,
            self.var.land_owners,
            self.var.HRU_to_grid,
            self.var.grid_to_HRU,
            self.var.linear_mapping,
            self.var.elevation_zone,
        ) = self.create_HRUs()

        upstream_area = read_grid(
            self.model.files["grid"]["routing/upstream_area_m2"], ndim=2
        )

        self.var.nearest_river_grid_cell = determine_nearest_river_cell(
            upstream_area,
            self.var.HRU_to_grid,
            mask=self.data.grid.mask,
            threshold_m2=25_000_000,  # 25 km² to align with MERIT-Basins defintion of a river, https://www.reachhydro.org/home/params/merit-basins
        )

    @property
    def lonlat(self) -> TwoDArrayFloat32:
        """For each HRU, get the longitude and latitude.

        Returns:
            lonlat: 2D array of shape (n_HRUs, 2) with longitude and latitude of the grid cell the HRU is located in.
        """
        grid_lonlat: TwoDArrayFloat32 = self.data.grid.lonlat
        lonlat: TwoDArrayFloat32 = grid_lonlat[self.var.HRU_to_grid]

        return lonlat

    @property
    def linear_mapping(self) -> TwoDArrayInt32:
        """Get the linear mapping from uncompressed to compressed indices.

        Returns:
            linear_mapping: Linear mapping array.
        """
        return self.var.linear_mapping

    @property
    def compressed_size(self) -> int:
        """Gets the compressed size of a full HRU array.

        Returns:
            compressed_size: Compressed size of HRU array.
        """
        return self.var.land_use_type.size

    @staticmethod
    @njit(cache=NUMBA_CACHE)
    def create_HRUs_numba(
        farms: TwoDArrayInt32,
        land_use_classes: TwoDArrayInt32,
        elevation_zones: TwoDArrayInt32,
        mask: TwoDArrayBool,
        scaling: int,
        initial_size: int,
    ) -> tuple[
        ArrayInt32,
        ArrayFloat32,
        ArrayInt32,
        ArrayInt32,
        ArrayInt32,
        TwoDArrayInt32,
        ArrayInt32,
    ]:
        """Numba helper function to create HRUs.

        A HRU is the part of a farm field, or of a land use type outside the farms, that
        lies in one elevation zone of a grid cell.

        Args:
            farms: Map of farms. Each unique integer is a unique farm. -1 is no farm.
            land_use_classes: CWatM land use class map [0-5].
            elevation_zones: Elevation zone of each subcell, counted from the stream upwards [0-2].
            mask: Mask of the normal grid cells.
            scaling: Scaling between mask and maximum resolution of HRUs.
            initial_size: Initial size for HRU arrays.

        Returns:
            land_use_array: Land use of each HRU.
            land_use_ratio: Relative size of HRU to grid.
            land_use_owner: Owner of HRU.
            HRU_to_grid: Maps HRUs to index of compressed cell index.
            var_to_HRU: Array of size of the compressed grid cells. Each value maps to the index of the first unit of the next cell.
            linear_mapping: The index of the HRU to the subcell.
            elevation_zone_array: Elevation zone of each HRU.
        """
        assert farms.size == mask.size * scaling * scaling
        assert farms.size == elevation_zones.size
        assert farms.size == land_use_classes.size
        ysize, xsize = mask.shape

        n_nonmasked_cells = mask.size - mask.sum()
        grid_to_HRU = np.full(n_nonmasked_cells, -1, dtype=np.int32)
        linear_mapping = np.full(farms.shape, -1, dtype=np.int32)

        HRU_to_grid = np.full(initial_size, -1, dtype=np.int32)
        land_use_array = np.full(initial_size, -1, dtype=np.int32)
        land_use_size = np.full(initial_size, -1, dtype=np.int32)
        land_use_owner = np.full(initial_size, -1, dtype=np.int32)
        elevation_zone_array = np.full(initial_size, -1, dtype=np.int32)

        def resize_arrays(
            hru_to_grid: ArrayInt32,
            land_use_array: ArrayInt32,
            land_use_size: ArrayInt32,
            land_use_owner: ArrayInt32,
            new_size: int,
        ) -> tuple[ArrayInt32, ArrayInt32, ArrayInt32, ArrayInt32]:
            new_hru_to_grid = np.full(new_size, -1, dtype=np.int32)
            new_land_use_array = np.full(new_size, -1, dtype=np.int32)
            new_land_use_size = np.full(new_size, -1, dtype=np.int32)
            new_land_use_owner = np.full(new_size, -1, dtype=np.int32)

            new_hru_to_grid[: hru_to_grid.size] = hru_to_grid
            new_land_use_array[: land_use_array.size] = land_use_array
            new_land_use_size[: land_use_size.size] = land_use_size
            new_land_use_owner[: land_use_owner.size] = land_use_owner

            return (
                new_hru_to_grid,
                new_land_use_array,
                new_land_use_size,
                new_land_use_owner,
            )

        HRU = 0
        var_cell_count_compressed = 0
        var_cell_count_uncompressed = 0

        for y in range(0, ysize):
            for x in range(0, xsize):
                is_masked = mask[y, x]
                if not is_masked:
                    cell_farms = farms[
                        y * scaling : (y + 1) * scaling, x * scaling : (x + 1) * scaling
                    ].ravel()  # find farms in cell
                    cell_land_use_classes = land_use_classes[
                        y * scaling : (y + 1) * scaling, x * scaling : (x + 1) * scaling
                    ].ravel()  # get land use classes for cells
                    cell_elevation_zones = elevation_zones[
                        y * scaling : (y + 1) * scaling, x * scaling : (x + 1) * scaling
                    ].ravel()  # get elevation zones for cells
                    assert (
                        (cell_elevation_zones >= 0) & (cell_elevation_zones <= 2)
                    ).all()
                    assert (
                        (cell_land_use_classes == FOREST)
                        | (cell_land_use_classes == GRASSLAND_LIKE)
                        | (cell_land_use_classes == SEALED)
                        | (cell_land_use_classes == OPEN_WATER)
                    ).all()

                    # sort by farm, and by elevation zone within a farm
                    sort_idx = np.argsort(
                        cell_farms.astype(np.int64) * 4 + cell_elevation_zones
                    )
                    cell_farms_sorted = cell_farms[sort_idx]
                    cell_land_use_classes_sorted = cell_land_use_classes[sort_idx]
                    cell_elevation_zones_sorted = cell_elevation_zones[sort_idx]

                    prev_farm = -1  # farm is never -1
                    prev_zone = -1
                    for i in range(cell_farms_sorted.size):
                        farm = cell_farms_sorted[i]
                        land_use = cell_land_use_classes_sorted[i]
                        zone = cell_elevation_zones_sorted[i]
                        if farm == -1:  # if area is not a farm
                            continue
                        if farm != prev_farm or zone != prev_zone:
                            if HRU >= HRU_to_grid.size:
                                res_res = resize_arrays(
                                    HRU_to_grid,
                                    land_use_array,
                                    land_use_size,
                                    land_use_owner,
                                    int(HRU_to_grid.size * 1.5) + 1,
                                )
                                HRU_to_grid = res_res[0]
                                land_use_array = res_res[1]
                                land_use_size = res_res[2]
                                land_use_owner = res_res[3]
                                new_elevation_zone_array = np.full(
                                    HRU_to_grid.size, -1, dtype=np.int32
                                )
                                new_elevation_zone_array[
                                    : elevation_zone_array.size
                                ] = elevation_zone_array
                                elevation_zone_array = new_elevation_zone_array

                            assert land_use_array[HRU] == -1
                            assert land_use == 1  # must be one because farm
                            land_use_array[HRU] = land_use
                            assert land_use_size[HRU] == -1
                            land_use_size[HRU] = 1
                            land_use_owner[HRU] = farm
                            elevation_zone_array[HRU] = zone

                            HRU_to_grid[HRU] = var_cell_count_compressed

                            prev_farm = farm
                            prev_zone = zone
                            HRU += 1
                        else:
                            land_use_size[HRU - 1] += 1

                        linear_mapping[
                            y * scaling + sort_idx[i] // scaling,
                            x * scaling + sort_idx[i] % scaling,
                        ] = HRU - 1

                    # sort by land use, and by elevation zone within a land use
                    sort_idx = np.argsort(
                        cell_land_use_classes.astype(np.int64) * 4
                        + cell_elevation_zones
                    )
                    cell_farms_sorted = cell_farms[sort_idx]
                    cell_land_use_classes_sorted = cell_land_use_classes[sort_idx]
                    cell_elevation_zones_sorted = cell_elevation_zones[sort_idx]

                    prev_land_use = -1
                    prev_zone = -1
                    assert prev_land_use != cell_land_use_classes[0]
                    for i in range(cell_farms_sorted.size):
                        land_use = cell_land_use_classes_sorted[i]
                        farm = cell_farms_sorted[i]
                        zone = cell_elevation_zones_sorted[i]
                        if farm != -1:
                            continue
                        if land_use != prev_land_use or zone != prev_zone:
                            if HRU >= HRU_to_grid.size:
                                res_res = resize_arrays(
                                    HRU_to_grid,
                                    land_use_array,
                                    land_use_size,
                                    land_use_owner,
                                    int(HRU_to_grid.size * 1.5) + 1,
                                )
                                HRU_to_grid = res_res[0]
                                land_use_array = res_res[1]
                                land_use_size = res_res[2]
                                land_use_owner = res_res[3]
                                new_elevation_zone_array = np.full(
                                    HRU_to_grid.size, -1, dtype=np.int32
                                )
                                new_elevation_zone_array[
                                    : elevation_zone_array.size
                                ] = elevation_zone_array
                                elevation_zone_array = new_elevation_zone_array

                            assert land_use_array[HRU] == -1
                            land_use_array[HRU] = land_use
                            assert land_use_size[HRU] == -1
                            land_use_size[HRU] = 1
                            elevation_zone_array[HRU] = zone
                            prev_land_use = land_use
                            prev_zone = zone

                            HRU_to_grid[HRU] = var_cell_count_compressed

                            HRU += 1
                        else:
                            land_use_size[HRU - 1] += 1

                        linear_mapping[
                            y * scaling + sort_idx[i] // scaling,
                            x * scaling + sort_idx[i] % scaling,
                        ] = HRU - 1

                    grid_to_HRU[var_cell_count_compressed] = HRU
                    var_cell_count_compressed += 1
                var_cell_count_uncompressed += 1

        land_use_size = land_use_size[:HRU]
        land_use_array = land_use_array[:HRU]
        land_use_owner = land_use_owner[:HRU]
        HRU_to_grid = HRU_to_grid[:HRU]
        elevation_zone_array = elevation_zone_array[:HRU]
        assert int(land_use_size.sum()) == n_nonmasked_cells * scaling * scaling

        land_use_ratio = (land_use_size / (scaling**2)).astype(np.float32)
        return (
            land_use_array,
            land_use_ratio,
            land_use_owner,
            HRU_to_grid,
            grid_to_HRU,
            linear_mapping,
            elevation_zone_array,
        )

    def create_HRUs(
        self,
    ) -> tuple[
        ArrayInt32,
        ArrayFloat32,
        ArrayInt32,
        ArrayInt32,
        ArrayInt32,
        TwoDArrayInt32,
        ArrayInt32,
    ]:
        """Function to create HRUs.

        Returns:
            land_use_array: Land use of each HRU.
            land_use_ratio: Relative size of HRU to grid.
            land_use_owner: Owner of HRU.
            HRU_to_grid: Maps HRUs to index of compressed cell index.
            grid_to_HRU: Array of size of the compressed grid cells. Each value maps to the index of the first unit of the next cell.
            linear_mapping: The index of the HRU to the subcell.
            elevation_zone: Elevation zone of each HRU, counted from the stream upwards.
        """
        land_use_classes = read_grid(
            self.model.files["subgrid"]["landsurface/land_use_classes"], ndim=2
        )
        elevation_zones = read_grid(
            self.model.files["subgrid"]["landsurface/elevation_zones"], ndim=2
        )
        elevation_zones = elevation_zones.astype(np.int32)
        initial_size = (
            np.unique(self.data.farms).size + (self.data.grid.mask == 0).sum()
        )

        res = self.create_HRUs_numba(
            self.data.farms,
            land_use_classes,
            elevation_zones,
            self.data.grid.mask,
            self.scaling,
            initial_size,
        )
        return res

    def zeros(self, size: int, dtype: type, *args: Any, **kwargs: Any) -> Array:
        """Return an array of zeros with given size. Takes any other argument normally used in np.zeros.

        Args:
            size: Size of the array to create.
            dtype: Data type of the array.
            *args: Additional arguments for np.zeros.
            **kwargs: Additional keyword arguments for np.zeros.

        Returns:
            array: Array with size of number of HRUs.
        """
        return np.zeros(size, dtype, *args, **kwargs)

    @overload
    def full_compressed(
        self,
        fill_value: int,
        dtype: type[np.int32],
        *args: Any,
        **kwargs: Any,
    ) -> ArrayInt32: ...

    @overload
    def full_compressed(
        self,
        fill_value: float,
        dtype: type[np.float64],
        *args: Any,
        **kwargs: Any,
    ) -> ArrayFloat64: ...

    @overload
    def full_compressed(
        self,
        fill_value: float,
        dtype: type[np.float32],
        *args: Any,
        **kwargs: Any,
    ) -> ArrayFloat32: ...

    @overload
    def full_compressed(
        self,
        fill_value: np.float64,
        dtype: type[np.float64],
        *args: Any,
        **kwargs: Any,
    ) -> ArrayFloat64: ...

    @overload
    def full_compressed(
        self,
        fill_value: bool,
        dtype: type[np.bool_],
        *args: Any,
        **kwargs: Any,
    ) -> ArrayBool: ...

    @overload
    def full_compressed(
        self,
        fill_value: int | float | np.integer | np.floating | bool,
        dtype: type,
        *args: Any,
        **kwargs: Any,
    ) -> Array: ...

    def full_compressed(
        self,
        fill_value: int | float | np.integer | np.floating | bool,
        dtype: type,
        *args: Any,
        **kwargs: Any,
    ) -> Array:
        """Return a full array with size of number of HRUs. Takes any other argument normally used in np.full.

        Args:
            fill_value: Value to fill the array with.
            dtype: Data type of the array.
            *args: Additional arguments for np.full.
            **kwargs: Arbitrary keyword arguments for np.full.

        Returns:
            array: Array with size of number of HRUs.
        """
        return np.full(self.compressed_size, fill_value, dtype, *args, **kwargs)

    def decompress(self, HRU_array: np.ndarray) -> np.ndarray:
        """Decompress HRU array.

        Args:
            HRU_array: HRU_array.

        Returns:
            outarray: Decompressed HRU_array.
        """
        if np.issubdtype(HRU_array.dtype, np.integer):
            nanvalue = -1
        elif np.issubdtype(HRU_array.dtype, bool):
            nanvalue = False
        else:
            nanvalue = np.nan
        outarray = HRU_array[self.var.linear_mapping]
        outarray[self.mask] = nanvalue
        return outarray

    @staticmethod
    @njit(cache=NUMBA_CACHE, parallel=True)
    def convert_subgrid_to_HRU_numba(
        array: npt.NDArray[np.generic],
        linear_mapping: npt.NDArray[np.int32],
        outarray: npt.NDArray[np.generic],
        nodatavalue: int | float | np.generic,
        method: str,
        scaling: int,
    ) -> npt.NDArray[np.generic]:
        """Numba helper function to compress subgrid array to HRU array.

        This function can be parallelized because HRUs never cross cell boundaries, so
        by parallelizing over the cells, we can ensure that there are
        no race conditions when writing to the output array.

        Args:
            array: Uncompressed array (2D).
            linear_mapping: The index of the HRU to the subcell (2D).
            outarray: Array to store the output data. Must be of size of the HRUs.
            nodatavalue: Value to use for nodata.
            method: Method to use for compression. "last" uses the last value found in the uncompressed array. "mean" uses the mean value found in the uncompressed array.
            scaling: Scaling factor between grid and subgrid.

        Returns:
            outarray: Compressed array.

        Raises:
            ValueError: If method is not implemented.
        """
        ysize: int = array.shape[0] // scaling
        xsize: int = array.shape[1] // scaling
        use_nan: bool = np.isnan(nodatavalue)

        if method == "last":
            for y in prange(ysize):
                for x in range(xsize):
                    for sy in range(scaling):
                        for sx in range(scaling):
                            abs_y = y * scaling + sy
                            abs_x = x * scaling + sx
                            val = array[abs_y, abs_x]
                            HRU = linear_mapping[abs_y, abs_x]
                            if HRU != -1:
                                if use_nan:
                                    if not np.isnan(val):
                                        outarray[HRU] = val
                                else:
                                    if val != nodatavalue:
                                        outarray[HRU] = val
        elif method == "mean":
            outarray[:] = 0.0
            counts: ArrayInt32 = np.zeros(outarray.size, dtype=np.int32)
            for y in prange(ysize):
                for x in range(xsize):
                    for sy in range(scaling):
                        for sx in range(scaling):
                            abs_y = y * scaling + sy
                            abs_x = x * scaling + sx
                            val = array[abs_y, abs_x]
                            HRU = linear_mapping[abs_y, abs_x]
                            if HRU != -1:
                                if use_nan:
                                    if not np.isnan(val):
                                        outarray[HRU] += val
                                        counts[HRU] += 1
                                else:
                                    if val != nodatavalue:
                                        outarray[HRU] += val
                                        counts[HRU] += 1
            for i in prange(outarray.size):
                if counts[i] > 0:
                    outarray[i] /= counts[i]
                else:
                    outarray[i] = nodatavalue
        else:
            raise ValueError("Method not implemented")
        return outarray

    def convert_subgrid_to_HRU(
        self, array: AnyDArrayWithScalar, method: str = "last"
    ) -> AnyDArrayWithScalar:
        """Convert subgrid array to HRU array.

        Because HRUs describe multiple subgrid cells, the data within
        those subgrid cells needs to be compressed to a single value per HRU.

        It can be done in two ways:
        - "last": use the last value found in the uncompressed array.
        - "mean": use the mean value found in the uncompressed array.

        Args:
            array: Uncompressed array.
            method: Method to use for compression.
                "last" uses the last value found in the uncompressed array.
                "mean" uses the mean value found in the uncompressed array.

        Returns:
            Compressed array.
        """
        assert method in ("last", "mean"), "Only last and mean method are implemented"
        assert self.mask.shape == array.shape[-2:], "Array must have same shape as mask"
        if np.issubdtype(array.dtype, np.integer):
            fill_value = -1
        else:
            fill_value = np.nan

        output_data = np.full(
            (*array.shape[:-2], self.var.land_use_ratio.size),
            fill_value,
            dtype=array.dtype,
        )

        if array.ndim == 2:
            self.convert_subgrid_to_HRU_numba(
                array,
                self.var.linear_mapping,
                output_data,
                nodatavalue=fill_value,
                method=method,
                scaling=self.scaling,
            )
        elif array.ndim == 3:
            for i in range(array.shape[0]):
                self.convert_subgrid_to_HRU_numba(
                    array[i],
                    self.var.linear_mapping,
                    output_data[i],
                    nodatavalue=fill_value,
                    method=method,
                    scaling=self.scaling,
                )
        else:
            raise NotImplementedError
        return output_data

    def get_slope_m_per_m(self) -> ArrayFloat32:
        """Slope per HRU for hillslope processes (interflow, depression storage, snow, erosion, runoff concentration).

        The mean local (subgrid) slope of each HRU, because the slope of the cell-averaged
        elevation smooths out the hillslopes.

        Returns:
            Slope per HRU (m/m).
        """
        return self.convert_subgrid_to_HRU(
            read_grid(
                self.model.files["subgrid"]["landsurface/slope_m_per_m"], ndim=2
            ).astype(np.float32),
            method="mean",
        ).astype(np.float32)

    def plot(
        self, HRU_array: np.ndarray, ax: plt.Axes | None = None, show: bool = True
    ) -> None:
        """Function to plot HRU data.

        Args:
            HRU_array: Data to plot. Size must be equal to number of HRUs.
            ax: Optional matplotlib axis object. If given, data will be plotted on given axes.
            show: Boolean whether to show the plot or not.
        """
        import matplotlib.pyplot as plt

        assert HRU_array.size == self.compressed_size
        if ax is None:
            fig, ax = plt.subplots()
        ax.imshow(self.decompress(HRU_array), resample=False)
        if show:
            plt.show()

    @property
    def pr_kg_per_m2_per_s(self) -> TwoDArrayFloat32:
        """Get precipitation rate for HRUs in kg/m²/s."""
        pr_kg_per_m2_per_s: TwoDArrayFloat32 = self.data.grid.pr_kg_per_m2_per_s
        return self.data.to_HRU(data=pr_kg_per_m2_per_s, how="first")

    @property
    def ps_pascal(self) -> TwoDArrayFloat32:
        """Get surface pressure for HRUs in Pa."""
        ps_pascal: TwoDArrayFloat32 = self.data.grid.ps_pascal
        return self.data.to_HRU(data=ps_pascal, how="first")

    @property
    def rlds_W_per_m2(self) -> TwoDArrayFloat32:
        """Get downward longwave radiation for HRUs in W/m²."""
        rlds_W_per_m2: TwoDArrayFloat32 = self.data.grid.rlds_W_per_m2
        return self.data.to_HRU(data=rlds_W_per_m2, how="first")

    @property
    def rsds_W_per_m2(self) -> TwoDArrayFloat32:
        """Get downward shortwave radiation for HRUs in W/m²."""
        rsds_W_per_m2: TwoDArrayFloat32 = self.data.grid.rsds_W_per_m2
        return self.data.to_HRU(data=rsds_W_per_m2, how="first")

    @property
    def tas_2m_K(self) -> TwoDArrayFloat32:
        """Get air temperature at 2m for HRUs in K."""
        tas_2m_K: TwoDArrayFloat32 = self.data.grid.tas_2m_K
        return self.data.to_HRU(data=tas_2m_K, how="first")

    @property
    def dewpoint_tas_2m_K(self) -> TwoDArrayFloat32:
        """Get dewpoint temperature at 2m for HRUs in K."""
        dewpoint_tas_2m_K: TwoDArrayFloat32 = self.data.grid.dewpoint_tas_2m_K
        return self.data.to_HRU(data=dewpoint_tas_2m_K, how="first")

    @property
    def wind_u10m_m_per_s(self) -> TwoDArrayFloat32:
        """Get u-component of wind at 10m for HRUs in m/s."""
        wind_u10m_m_per_s: TwoDArrayFloat32 = self.data.grid.wind_u10m_m_per_s
        return self.data.to_HRU(data=wind_u10m_m_per_s, how="first")

    @property
    def wind_v10m_m_per_s(self) -> TwoDArrayFloat32:
        """Get v-component of wind at 10m for HRUs in m/s."""
        wind_v10m_m_per_s: TwoDArrayFloat32 = self.data.grid.wind_v10m_m_per_s
        return self.data.to_HRU(data=wind_v10m_m_per_s, how="first")


class Data:
    """The base data class for the GEB model. This class contains the data for the normal grid, the HRUs, and has methods to convert between the grid and HRUs."""

    def __init__(self, model: GEBModel) -> None:
        """Initialize Data class.

        Contains the data for the normal grid, the HRUs, and has methods to convert between the grid and HRUs.

        Args:
            model: The GEB model.
        """
        self.model = model

        self.farms = read_grid(
            self.model.files["subgrid"]["agents/farmers/farms"], ndim=2
        )

        self.grid = Grid(self, model)
        self.HRU = HRUs(self, model)

        if self.model.in_spinup:
            self.spinup()

    def spinup(self) -> None:
        """Spinup data class.

        Computes cell area for HRUs.
        """
        self.HRU.var.cell_area = (
            self.to_HRU(data=self.grid.var.cell_area) * self.HRU.var.land_use_ratio
        )

    def to_HRU(
        self,
        data: T_OneorTwoDArray,
        how: Literal["first", "last"] = "last",
    ) -> T_OneorTwoDArray:
        """Function to convert from grid to HRU (Hydrologic Response Units).

        This method is designed to transform spatial grid data into a format suitable for HRUs, which are used in to represent distinct areas with homogeneous land use, soil type, and management conditions. Each HRU within a grid cell receives the same value as its parent grid cell.

        Args:
            data: The grid data to be converted. Data should be an array where each element corresponds to grid cell values.
            how: Whether the first or the last dimension found in the uncompressed array should be interpreted as the dimension to be converted to HRU. This is relevant when the input data has more than 2 dimensions. For example, if the input data has shape (time, grid_cells), setting `how` to "first" will convert the grid_cells dimension to HRU, resulting in an output shape of (time, HRUs). Setting `how` to "last" will convert the time dimension to HRU, resulting in an output shape of (HRUs, time).

        Returns:
            output_data: Data converted to HRUs format. The structure and the type of the output depend on the input.

        Example:
            Suppose we have an instance of a class with a grid property containing temperature data under the attribute name 'temperature'. To convert this grid-based temperature data into HRU format, we would use:

            ```python
            temperature_HRU = instance.to_HRU(data=temperature)
            ```

            This will fetch the temperature data from `instance.grid.temperature`, assigning the temperature to HRU within a grid cell. In other words, each HRU within a grid cell has the same temperature.

            Another example, where want to plant forest in all HRUs with grassland within an area specified by a boolean mask.

            ```python
            mask_HRU = instance.to_HRU(data=mask_grid)
            mask_HRU[land_use_type == grass_land_use_type] = False  # set all non-grassland HRUs to False
            ```
        """
        assert not isinstance(data, list)
        if data.ndim == 1:
            output_data = to_HRU(data, self.HRU.var.HRU_to_grid)
        elif data.ndim == 2 and how == "first":
            output_data = data[self.HRU.var.HRU_to_grid, :]
        elif data.ndim == 2 and how == "last":
            output_data = data[:, self.HRU.var.HRU_to_grid]
        else:
            raise NotImplementedError
        return cast(T_OneorTwoDArray, output_data)

    def to_grid(self, *, HRU_data: np.ndarray) -> np.ndarray:
        """Convert HRU data to grid scale using a weighted mean.

        Args:
            HRU_data: The HRU data to aggregate.

        Returns:
            Data converted to grid units.
        """
        assert not isinstance(HRU_data, list)
        assert isinstance(HRU_data, np.ndarray)
        return to_grid(HRU_data, self.HRU.var.grid_to_HRU, self.HRU.var.land_use_ratio)

    def split_HRU_data(
        self, array: AnyDArrayWithScalar, i: int, ratio: float | None = None
    ) -> AnyDArrayWithScalar:
        """Function to split HRU data.

        Args:
            array: HRU data to split.
            i: Index of HRU to split.
            ratio: Ratio of new HRU to old HRU. If None, the new HRU will have the same value as the old HRU.

        Example:
            To split HRU 5 into two HRUs, where the new HRU has 30% of the area of the old HRU, use:

            ```python
            new_HRU_data = data.split_HRU_data(old_HRU_data, 5, ratio=0.3)
            ```

            To split HRU 5 into two HRUs while keeping the original values, use:
            ```python
            new_HRU_data = data.split_HRU_data(old_HRU_data, 5)
            ```

        Returns:
            HRU data with new HRU added.
        """
        assert ratio is None or (ratio > 0 and ratio < 1)
        assert ratio is None or np.issubdtype(array.dtype, np.floating)
        assert np.issubdtype(array.dtype, (np.floating, np.integer))
        if array.ndim == 1:
            array = np.insert(array, i, array[i] * (ratio or 1), axis=0)
        elif array.ndim == 2:
            array = np.insert(array, i, array[:, i] * (ratio or 1), axis=1)
        else:
            raise NotImplementedError
        if ratio is not None:
            array[i + 1] = (1 - ratio) * array[i + 1]
        return array

    @property
    def mapping_grid_to_HRU_uncompressed(self) -> npt.NDArray[np.int32]:
        """Get uncompressed grid to HRU mapping.

        Returns:
            Uncompressed grid to HRU mapping.
        """
        return self.grid.decompress(self.HRU.var.grid_to_HRU, fillvalue=-1).ravel()

    def split(self, HRU_indices: ArrayInt32) -> int:
        """Function to split an HRU into two HRUs.

        Args:
            HRU_indices: Indices of the HRU to split. All indices must belong to the same HRU.

        Returns:
            New HRU index.

        """
        HRU = self.HRU.var.linear_mapping[HRU_indices]
        assert (
            HRU == HRU[0]
        ).all()  # assert all indices belong to same HRU - so only works for single grid cell at this moment
        HRU = HRU[0]
        assert HRU != -1

        all_HRU_indices = np.where(
            self.HRU.var.linear_mapping == HRU
        )  # this could probably be speed up
        assert (
            all_HRU_indices[0].size > HRU_indices[0].size
        )  # ensure that not all indices are split off
        ratio = HRU_indices[0].size / all_HRU_indices[0].size

        self.HRU.var.linear_mapping[self.HRU.var.linear_mapping > HRU] += 1
        self.HRU.var.linear_mapping[HRU_indices] += 1

        self.HRU.var.HRU_to_grid = self.split_HRU_data(self.HRU.var.HRU_to_grid, HRU)
        self.HRU.var.grid_to_HRU[self.HRU.var.HRU_to_grid[HRU] :] += 1

        self.HRU.var.land_owners = self.split_HRU_data(self.HRU.var.land_owners, HRU)
        self.model.agents.crop_farmers.update_field_indices()

        self.model.agents.crop_farmers.var.field_indices = self.split_HRU_data(
            self.model.agents.crop_farmers.var.field_indices, HRU
        )

        self.HRU.var.land_use_type = self.split_HRU_data(
            self.HRU.var.land_use_type, HRU
        )
        self.HRU.var.elevation_zone = self.split_HRU_data(
            self.HRU.var.elevation_zone, HRU
        )
        self.HRU.var.land_use_ratio = self.split_HRU_data(
            self.HRU.var.land_use_ratio, HRU, ratio=ratio
        )
        self.HRU.var.cell_area = self.split_HRU_data(
            self.HRU.var.cell_area, HRU, ratio=ratio
        )
        self.HRU.var.crop_map = self.split_HRU_data(self.HRU.var.crop_map, HRU)
        self.HRU.var.crop_age_days_map = self.split_HRU_data(
            self.HRU.var.crop_age_days_map, HRU
        )
        self.HRU.var.crop_harvest_age_days = self.split_HRU_data(
            self.HRU.var.crop_harvest_age_days, HRU
        )
        self.HRU.var.crop_heat_units_C_day = self.split_HRU_data(
            self.HRU.var.crop_heat_units_C_day, HRU
        )
        self.HRU.var.crop_heat_units_at_harvest_C_day = self.split_HRU_data(
            self.HRU.var.crop_heat_units_at_harvest_C_day, HRU
        )
        return HRU
