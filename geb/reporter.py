"""This module contains the Reporter class, which is used to report data to disk."""

import copy
import datetime
import json
import re
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
from dataclasses import dataclass, field
from operator import attrgetter
from pathlib import Path
from typing import TYPE_CHECKING, Any
from zipfile import ZipFile

import geopandas as gpd
import numpy as np
import pandas as pd
import zarr.storage
from dateutil.relativedelta import relativedelta
from xarray.backends.zarr import FillValueCoder
from zarr.abc.codec import ArrayArrayCodec, BytesBytesCodec
from zarr.codecs import ZstdCodec
from zarr.codecs.numcodecs import (
    BitRound,
    PackBits,
    Shuffle,
)

from geb.geb_types import (
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt64,
    TwoDArrayInt32,
)
from geb.hydrology.landcovers import FOREST, GRASSLAND_LIKE
from geb.hydrology.routing import get_river_representative_xys
from geb.module import Module
from geb.store import DynamicArray
from geb.workflows.io import fast_rmtree, read_geom, read_table, write_geom, write_table
from geb.workflows.methods import multi_level_merge
from geb.workflows.raster import coord_to_pixel

if TYPE_CHECKING:
    from geb.hydrology.routing import Routing
    from geb.model import GEBModel

WATER_CIRCLE_REPORT_CONFIG: dict[str, str | dict[str, str | dict[str, str]]] = {
    "hydrology": {
        "_current_storage": {
            "varname": ".current_storage",
            "type": "scalar",
        },
        "_routing_loss_m3": {
            "varname": ".routing_loss_m3",
            "type": "scalar",
        },
    },
    "hydrology.landsurface": {
        "_rain_m": {
            "varname": ".rain_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_snow_m": {
            "varname": ".snow_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_transpiration_m": {
            "varname": ".transpiration_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_bare_soil_evaporation_m": {
            "varname": ".bare_soil_evaporation_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_open_water_evaporation_m": {
            "varname": ".open_water_evaporation_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_interception_evaporation_m": {
            "varname": ".interception_evaporation_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_dew_m": {
            "varname": ".dew_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_sublimation_or_deposition_m": {
            "varname": ".sublimation_or_deposition_m",
            "type": "HRU",
            "function": "weightedsum",
        },
    },
    "hydrology.routing": {
        "_total_evaporation_in_rivers_m3": {
            "varname": ".total_evaporation_in_rivers_m3",
            "type": "scalar",
        },
        "_total_waterbody_evaporation_m3": {
            "varname": ".total_waterbody_evaporation_m3",
            "type": "scalar",
        },
        "_total_outflow_at_pits_m3": {
            "varname": ".total_outflow_at_pits_m3",
            "type": "scalar",
        },
    },
    "hydrology.water_demand": {
        "_domestic_water_loss_m3": {
            "varname": ".domestic_water_loss_m3",
            "type": "scalar",
        },
        "_industry_water_loss_m3": {
            "varname": ".industry_water_loss_m3",
            "type": "scalar",
        },
        "_livestock_water_loss_m3": {
            "varname": ".livestock_water_loss_m3",
            "type": "scalar",
        },
    },
}

WATER_BALANCE_REPORT_CONFIG: dict[str, dict[str, dict[str, str]]] = {
    "hydrology": {
        "_current_storage": {
            "varname": ".current_storage",
            "type": "scalar",
        },
        "_routing_loss_m3": {
            "varname": ".routing_loss_m3",
            "type": "scalar",
        },
    },
    "hydrology.landsurface": {
        "_rain_m": {
            "varname": ".rain_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_snow_m": {
            "varname": ".snow_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_transpiration_m": {
            "varname": ".transpiration_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_bare_soil_evaporation_m": {
            "varname": ".bare_soil_evaporation_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_open_water_evaporation_m": {
            "varname": ".open_water_evaporation_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_interception_evaporation_m": {
            "varname": ".interception_evaporation_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_dew_m": {
            "varname": ".dew_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_potential_evapotranspiration_m": {
            "varname": ".potential_evapotranspiration_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_sublimation_or_deposition_m": {
            "varname": ".sublimation_or_deposition_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_interflow_m": {
            "varname": ".interflow_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        # _rain_m and _snow_m above already cover top-soil precipitation and snow inputs
        "_top_soil_water_content_m": {
            "varname": "HRU.var.water_content_m[:,0]",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_runoff_m_daily": {
            "varname": ".runoff_m_daily",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_top_soil_evaporation_m": {
            "varname": ".top_soil_evaporation_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_top_soil_infiltration_m": {
            "varname": ".top_soil_infiltration_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_top_soil_rise_from_layer_2_m": {
            "varname": ".top_soil_rise_from_layer_2_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_top_soil_percolation_to_layer_2_m": {
            "varname": ".top_soil_percolation_to_layer_2_m",
            "type": "HRU",
            "function": "weightedsum",
        },
        "_top_soil_transpiration_m": {
            "varname": ".top_soil_transpiration_m",
            "type": "HRU",
            "function": "weightedsum",
        },
    },
    "hydrology.routing": {
        "_total_evaporation_in_rivers_m3": {
            "varname": ".total_evaporation_in_rivers_m3",
            "type": "scalar",
        },
        "_total_waterbody_evaporation_m3": {
            "varname": ".total_waterbody_evaporation_m3",
            "type": "scalar",
        },
        "_total_outflow_at_pits_m3": {
            "varname": ".total_outflow_at_pits_m3",
            "type": "scalar",
        },
    },
    "hydrology.water_demand": {
        "_domestic_water_loss_m3": {
            "varname": ".domestic_water_loss_m3",
            "type": "scalar",
        },
        "_industry_water_loss_m3": {
            "varname": ".industry_water_loss_m3",
            "type": "scalar",
        },
        "_livestock_water_loss_m3": {
            "varname": ".livestock_water_loss_m3",
            "type": "scalar",
        },
    },
}

WATER_STORAGE_REPORT_CONFIG: dict[str, dict[str, dict[str, str]]] = {
    "hydrology.landsurface": {
        "_soil_water_content_layer_0_m": {
            "varname": "HRU.var.water_content_m[:,0]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_water_content_layer_1_m": {
            "varname": "HRU.var.water_content_m[:,1]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_water_content_layer_2_m": {
            "varname": "HRU.var.water_content_m[:,2]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_water_content_layer_3_m": {
            "varname": "HRU.var.water_content_m[:,3]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_water_content_layer_4_m": {
            "varname": "HRU.var.water_content_m[:,4]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_water_content_layer_5_m": {
            "varname": "HRU.var.water_content_m[:,5]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_water_content_layer_6_m": {
            "varname": "HRU.var.water_content_m[:,6]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_snow_water_equivalent_m_top": {
            "varname": "HRU.var.snow_water_equivalent_m[:,0]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_snow_water_equivalent_m_bottom": {
            "varname": "HRU.var.snow_water_equivalent_m[:,1]",
            "type": "HRU",
            "function": "weightedmean",
        },
    },
}

OUTFLOW_PLOT_CONTEXT_REPORT_CONFIG: dict[str, dict[str, dict[str, str]]] = {
    "hydrology.landsurface": {
        "_top_soil_frozen_fraction": {
            "varname": ".top_soil_frozen_fraction",
            "type": "HRU",
            "function": "weightedmean",
        },
    },
}

ENERGY_BALANCE_REPORT_CONFIG: dict[str, dict[str, dict[str, str]]] = {
    "hydrology.landsurface": {
        "_soil_temperature_layer_0_C": {
            "varname": ".soil_temperature_C[:,0]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_temperature_layer_1_C": {
            "varname": ".soil_temperature_C[:,1]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_temperature_layer_2_C": {
            "varname": ".soil_temperature_C[:,2]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_temperature_layer_3_C": {
            "varname": ".soil_temperature_C[:,3]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_temperature_layer_4_C": {
            "varname": ".soil_temperature_C[:,4]",
            "type": "HRU",
            "function": "weightedmean",
        },
        "_soil_temperature_layer_5_C": {
            "varname": ".soil_temperature_C[:,5]",
            "type": "HRU",
            "function": "weightedmean",
        },
    },
}


def get_fill_value(
    data: np.ndarray[Any] | DynamicArray,
) -> tuple[int | float | None, Any]:
    """Get the fill value for a zarr array based on the data type.

    Args:
        data: The data array.

    Returns:
        A tuple containing the fill value and the encoded fill value for the zarr array.

    Raises:
        ValueError: If the data type is not recognized.
    """
    if np.issubdtype(data.dtype, np.floating):
        kind = np.dtype(data.dtype)
        fill_value: int | float = np.nan
    elif np.issubdtype(data.dtype, np.integer):
        kind = np.dtype(data.dtype)
        fill_value = -1
    elif data.dtype == bool:
        fill_value = None
    else:
        raise ValueError(f"Value dtype {data.dtype} not recognized.")

    if fill_value is not None:
        encoded_fill_value = FillValueCoder.encode(fill_value, kind)
    else:
        encoded_fill_value = None

    return fill_value, encoded_fill_value


def get_time_chunk_size(
    dtype: np.dtype, *other_dim_sizes: int, target_size_bytes: int = 100_000_000
) -> int:
    """Get the time chunk size for a zarr array.

    Args:
        dtype: The data type of the array.
        other_dim_sizes: The sizes of the other dimensions of the array.
        target_size_bytes: The target size of the chunk in bytes.

    Returns:
        time_chunk_size: The size of the time chunk.
    """
    type_size: int = np.dtype(dtype).itemsize
    other_dims_size: np.int64 = np.prod(other_dim_sizes)
    time_chunk_size: int = (target_size_bytes // (type_size * other_dims_size)).item()
    return max(1, time_chunk_size)


# Module-level cache for create_time_array results.  Keys are derived from
# all function inputs; values are read-only arrays whose views are returned.
_create_time_array_cache: dict[tuple, ArrayInt64] = {}


def create_time_array(
    start: datetime.datetime,
    end: datetime.datetime,
    timestep: datetime.timedelta | relativedelta,
    conf: dict,
    substeps: None | int = None,
) -> ArrayInt64:
    """Create a time array based on the start and end time, the timestep, and the frequency.

    Results are cached: repeated calls with identical arguments return a
    read-only view of the previously computed array, avoiding redundant work.
    The cached array itself is marked non-writeable; callers must not attempt
    to modify the returned view.

    For daily frequency with a ``timedelta`` timestep the result is computed
    with a vectorised ``np.arange`` over Unix seconds, avoiding a Python loop
    over every day. For yearly and monthly frequencies the matching calendar
    dates are enumerated directly.

    Notes:
        When substeps are requested the timestep must be evenly divisible by
        the substep count; a ``ValueError`` is raised otherwise.

    Args:
        start: The start time.
        end: The end time.
        timestep: The timestep length.
        conf: The configuration for the frequency.
        substeps: The number of substeps per timestep.

    Returns:
        time: A read-only view of the time array as Unix seconds (int64).

    Raises:
        ValueError: If the frequency is not recognized.
        ValueError: If substeps are provided for a frequency that does not support them.
        ValueError: If the timestep is not evenly divisible by substeps.
    """
    # Build a fully hashable cache key from all inputs.
    # repr(timestep) is deterministic for both timedelta and relativedelta.
    # Only the "frequency" entry of conf is used by this function.
    cache_key: tuple = (
        start,
        end,
        repr(timestep),
        json.dumps(conf["frequency"], sort_keys=True),
        substeps,
    )
    if cache_key in _create_time_array_cache:
        return _create_time_array_cache[cache_key][:]

    frequency: dict | str = conf["frequency"]

    # `time_array` is set directly by the fast vectorised daily path; all
    # other paths populate `time` (a list) and convert it below.
    time_array: ArrayInt64 | None = None

    if isinstance(frequency, dict) and "every" in frequency:
        every: str = frequency["every"]

        if every == "year":
            if substeps is not None:
                raise ValueError(
                    "Substeps not supported for yearly frequency in create_time_array."
                )
            # Enumerate matching years directly — O(n_years) instead of O(n_days).
            target_month: int = frequency["month"]
            target_day: int = frequency["day"]
            time: list[datetime.datetime] = []
            for year in range(start.year, end.year + 1):
                try:
                    dt = start.replace(year=year, month=target_month, day=target_day)
                except ValueError:
                    # Day does not exist in this year (e.g. Feb 29 in a non-leap year).
                    continue
                if start <= dt <= end:
                    time.append(dt)

        elif every == "month":
            if substeps is not None:
                raise ValueError(
                    "Substeps not supported for monthly frequency in create_time_array."
                )
            # Enumerate matching months directly — O(n_months) instead of O(n_days).
            target_day_of_month: int = frequency["day"]
            time = []
            current_year: int = start.year
            current_month: int = start.month
            while True:
                try:
                    dt = start.replace(
                        year=current_year, month=current_month, day=target_day_of_month
                    )
                except ValueError:
                    # Day does not exist in this month (e.g. the 31st of February).
                    pass
                else:
                    if dt > end:
                        break
                    if dt >= start:
                        time.append(dt)
                # Advance to next month; break early once past the end month.
                if current_month == 12:
                    current_year += 1
                    current_month = 1
                else:
                    current_month += 1
                if datetime.datetime(current_year, current_month, 1) > end:
                    break

        elif every == "day":
            if isinstance(timestep, datetime.timedelta):
                # Fully vectorised path — no Python loop at all.
                step_s: int = int(timestep.total_seconds())
                start_s: int = int(np.datetime64(start, "s").astype(np.int64))
                end_s: int = int(np.datetime64(end, "s").astype(np.int64))

                if substeps is None:
                    time_array = np.arange(start_s, end_s + 1, step_s, dtype=np.int64)
                else:
                    if step_s % substeps != 0:
                        raise ValueError(
                            f"Timestep {timestep} is not evenly divisible by substeps={substeps}."
                        )
                    substep_s: int = step_s // substeps
                    # Substeps are timestamped at the midpoint of each interval (e.g., 00:30:00 for 1-hour substeps)
                    # so that all substeps of day T fall strictly within [00:00:00, 24:00:00) without boundary ambiguity.
                    substep_offset_s: int = substep_s // 2
                    last_start_s: int = ((end_s - start_s) // step_s) * step_s + start_s
                    last_t_s: int = (
                        last_start_s + (substeps - 1) * substep_s + substep_offset_s
                    )
                    time_array = np.arange(
                        start_s + substep_offset_s,
                        last_t_s + 1,
                        substep_s,
                        dtype=np.int64,
                    )

            else:
                # relativedelta timestep: division is not supported, fall back to loop.
                time = []
                current_time = start
                while current_time <= end:
                    if substeps is None:
                        time.append(current_time)
                    else:
                        substep_delta = timestep / substeps
                        substep_offset = substep_delta / 2
                        for substep in range(substeps):
                            time.append(
                                current_time + substep * substep_delta + substep_offset
                            )
                    current_time += timestep

        else:
            raise ValueError(f"Frequency 'every: {every}' not recognized.")

    elif frequency == "initial":
        if substeps is not None:
            raise ValueError(
                "Substeps not supported for initial frequency in create_time_array."
            )
        time = [start]
    elif frequency == "final":
        if substeps is not None:
            raise ValueError(
                "Substeps not supported for final frequency in create_time_array."
            )
        time = [end]
    else:
        raise ValueError(f"Frequency {frequency} not recognized.")

    if time_array is None:
        time_array = (
            np.array(time, dtype="datetime64[ns]")
            .astype("datetime64[s]")
            .astype(np.int64)
        )

    # Mark the canonical array read-only before caching so no caller can
    # accidentally mutate shared state through any view.
    time_array.flags.writeable = False
    _create_time_array_cache[cache_key] = time_array
    return time_array[:]


def get_filters_and_compressors(
    dtype: np.dtype,
    compression_level: int,
) -> tuple[list[ArrayArrayCodec], list[BytesBytesCodec]]:
    """Select zarr filters and compressors appropriate for a given dtype.

    The chosen pipeline balances precision loss, byte-shuffle efficiency,
    and final compression ratio:
    - Floating-point types: BitRound (lossy precision reduction) followed by
      byte Shuffle (improves compressibility of mantissa bits) then ZstdCodec.
      keepbits values are chosen to retain ~0.01% relative error,
      which is negligible for most applications.
    - Boolean: PackBits to pack 8 booleans per byte, then ZstdCodec.
    - All other types (integers, etc.): only ZstdCodec; Shuffle is omitted
      because unstructured integer data rarely benefits from byte-shuffling.

    Args:
        dtype: NumPy dtype of the array to be stored.
        compression_level: Zstd compression level (1 = fast, 22 = best).

    Returns:
        filters: Array-to-array codecs applied before byte conversion.
        compressors: Bytes-to-bytes codecs applied after filters, always
            ending with ZstdCodec at the given compression level.
    """
    filters: list[ArrayArrayCodec]
    compressors: list[BytesBytesCodec]
    if dtype == bool:
        filters = [PackBits()]
        compressors = []
    elif np.issubdtype(dtype, np.float64):
        # keepbits=14 retains ~0.006% relative error; Shuffle exploits
        # the repetitive byte patterns in rounded mantissa bits
        filters = [BitRound(keepbits=14)]
        compressors = [Shuffle(elementsize=8)]
    elif np.issubdtype(dtype, np.float32):
        # keepbits=13 retains ~0.012% relative error
        filters = [BitRound(keepbits=13)]
        compressors = [Shuffle(elementsize=4)]
    elif np.issubdtype(dtype, np.float16):
        # keepbits=10 retains ~0.098% relative error
        filters = [BitRound(keepbits=10)]
        compressors = [Shuffle(elementsize=2)]
    else:
        filters = []
        compressors = []
    compressors.append(ZstdCodec(level=compression_level))
    return filters, compressors


# Daily land-surface variables (m per day) reported at meteorological (eddy covariance)
# stations with ``_meteorological_stations``. Actual evaporation is transpiration +
# bare soil evaporation + interception evaporation (net of dew, also reported as dew_m)
# - sublimation_or_deposition_m
# (sublimation_or_deposition_m is negative for sublimation).
METEOROLOGICAL_STATION_VARIABLES: tuple[str, ...] = (
    "transpiration_m",
    "bare_soil_evaporation_m",
    "interception_evaporation_m",
    "dew_m",
    "sublimation_or_deposition_m",
    "potential_evapotranspiration_m",
    "reference_evapotranspiration_grass_m",
)


# Observation wells need at least this many monthly observations within the simulation
# period to be reported (_groundwater_wells).
MIN_GROUNDWATER_WELL_MONTHS: int = 10


def prepare_gridded_group(
    name: str,
    config: dict,
    lon: ArrayFloat32 | ArrayFloat64,
    lat: ArrayFloat32 | ArrayFloat64,
    crs: str,
    example_value: np.ndarray[Any],
    time: ArrayInt64,
    time_chunk_size: int,
    compression_level: int,
) -> None:
    """Create a zarr group for gridded data.

    Args:
        name: The name of the variable.
        config: The configuration for the variable.
        lon: The longitude array.
        lat: The latitude array.
        crs: The coordinate reference system in WKT format.
        example_value: An example value to determine the data type.
        time: The time array.
        time_chunk_size: The size of the time chunk.
        compression_level: The compression level for the zarr array.
    """
    root_group = config["_root_group"]

    # Create the y coordinate array
    y_group = root_group.create_array(
        "y",
        shape=lat.shape,
        dtype=lat.dtype,
        dimension_names=["y"],
        attributes={
            "standard_name": "latitude",
            "units": "degrees_north",
        },
    )
    y_group[:] = lat

    # Create the x coordinate array
    x_group = root_group.create_array(
        "x",
        shape=lon.shape,
        dtype=lon.dtype,
        dimension_names=["x"],
        attributes={
            "standard_name": "longitude",
            "units": "degrees_east",
        },
    )
    x_group[:] = lon

    # Create the time coordinate array
    time_group = root_group.create_array(
        "time",
        shape=time.shape,
        dtype=time.dtype,
        dimension_names=["time"],
        attributes={
            "standard_name": "time",
            "units": "seconds since 1970-01-01T00:00:00",
            "calendar": "gregorian",
        },
    )
    time_group[:] = time

    fill_value, encoded_fill_value = get_fill_value(example_value)

    attributes = {
        "grid_mapping": "crs",
        "coordinates": "time y x",
        "units": "unknown",
        "long_name": name,
        "_CRS": {"wkt": crs},
    }
    if encoded_fill_value is not None:
        attributes["_FillValue"] = encoded_fill_value

    filters, compressors = get_filters_and_compressors(
        example_value.dtype, compression_level
    )

    # Create the variable array
    variable_data: zarr.Array[Any] = root_group.create_array(
        name,
        shape=(
            lat.size,
            lon.size,
            time_group.size,
        ),
        chunks=(
            lat.size,
            lon.size,
            time_chunk_size,
        ),
        dtype=example_value.dtype,
        compressors=compressors,
        filters=filters,
        fill_value=fill_value,
        dimension_names=[
            "y",
            "x",
            "time",
        ],
        attributes=attributes,
    )

    # Pre-allocate the writing buffer for the chunks
    config["_chunk_data"] = np.full(
        (lat.size, lon.size, time_chunk_size),
        fill_value,
        dtype=example_value.dtype,
    )


def prepare_agent_group(
    name: str,
    config: dict,
    time: ArrayInt64,
    example_value: np.ndarray[Any] | int | float | bool,
    chunk_target_size_bytes: int,
    compression_level: int,
) -> None:
    """Create a zarr group for agent data.

    Args:
        name: The name of the variable.
        config: The configuration for the variable.
        time: The time array.
        example_value: An example value to determine the data type.
        chunk_target_size_bytes: The target size of the chunk in bytes.
        compression_level: The compression level for the zarr array.

    Raises:
        ValueError: If the example value type is not recognized.
    """
    root_group = config["_root_group"]

    # Create the time coordinate array
    time_group = root_group.create_array(
        "time",
        shape=time.shape,
        dtype=time.dtype,
        dimension_names=["time"],
        attributes={
            "standard_name": "time",
            "units": "seconds since 1970-01-01T00:00:00",
            "calendar": "gregorian",
        },
    )
    time_group[:] = time

    # Determine chunk size and shape based on example value
    if isinstance(example_value, (float, int, bool)):
        shape = (time_group.size,)
        time_chunk_size = get_time_chunk_size(
            np.dtype(type(example_value)),
            1,
            target_size_bytes=chunk_target_size_bytes,
        )
        if isinstance(example_value, float):
            dtype_ = np.float32
            example_value = np.array(example_value, dtype=np.float32)
        elif isinstance(example_value, bool):
            dtype_ = bool
            example_value = np.array(example_value, dtype=bool)
        elif isinstance(example_value, int):
            dtype_ = np.int32
            example_value = np.array(example_value, dtype=np.int32)
        else:
            raise ValueError(
                f"Example value of type {type(example_value)} not recognized."
            )
        time_chunk_size = min(time_chunk_size, time_group.size)
        chunks = (time_chunk_size,)
        array_dimensions = ["time"]
    else:
        shape = (time_group.size, example_value.size)
        dtype_ = example_value.dtype
        time_chunk_size = get_time_chunk_size(
            np.dtype(example_value.dtype),
            example_value.size,
            target_size_bytes=chunk_target_size_bytes,
        )
        time_chunk_size = min(time_chunk_size, time_group.size)
        chunks = (time_chunk_size, example_value.size)
        array_dimensions = ["time", "agents"]

    filters, compressors = get_filters_and_compressors(
        np.dtype(dtype_), compression_level
    )

    fill_value, encoded_fill_value = get_fill_value(example_value)
    attributes = {
        "coordinates": "time",
        "units": "unknown",
        "long_name": name,
    }
    if encoded_fill_value is not None:
        attributes["_FillValue"] = encoded_fill_value

    root_group.create_array(
        name,
        shape=shape,
        chunks=chunks,
        dtype=dtype_,
        filters=filters,
        compressors=compressors,
        fill_value=fill_value,
        dimension_names=array_dimensions,
        attributes=attributes,
    )
    # Pre-allocate the writing buffer for the chunks
    if isinstance(example_value, (float, int)):
        config["_chunk_data"] = np.full((time_chunk_size,), fill_value)
    else:
        config["_chunk_data"] = np.full(
            (time_chunk_size, example_value.size), fill_value
        )


RE_SQUARE_BRACKETS = re.compile(r"\[.*?\]")


# Functions that sample one cell (grid) or one land unit (HRU) of an array.
POINT_SAMPLE_FUNCTIONS: tuple[str, ...] = (
    "sample_xy",
    "sample_lonlat",
    "sample_lonlat_landcover",
)


REPORT_TYPES: tuple[str, ...] = (
    "scalar",
    "grid",
    "HRU",
    "agents",
    "dataframe",
    "geodataframe",
)


def validate_report_entry(module_name: str, name: str, config: Any) -> None:
    """Checks a report entry and writes out its optional keys.

    Notes:
        After this, every key below is in the entry, so it is read directly:
        ``function`` (None for scalars, which have no function), ``frequency``
        (every day: every timestep), ``substeps`` (None), ``extra_attributes`` (none)
        and, for dataframes that are collected whole, ``_collected_dfs``.

    Args:
        module_name: Name of the module that reports the entry.
        name: Name of the entry.
        config: The report entry; completed in place.

    Raises:
        ValueError: If the entry is not a dictionary, has no ``varname`` or ``type``,
            has an unknown type, or has no ``function`` while it is not a scalar.
    """
    if not isinstance(config, dict):
        raise ValueError(
            f"Report entry {module_name}.{name} must be a dictionary, "
            f"but is {type(config).__name__}."
        )
    for key in ("varname", "type"):
        if key not in config:
            raise ValueError(f"Report entry {module_name}.{name} must set {key}.")
    if config["type"] not in REPORT_TYPES:
        raise ValueError(
            f"Report entry {module_name}.{name} has type {config['type']}; it must be "
            f"one of {', '.join(REPORT_TYPES)}."
        )
    if config["type"] == "scalar":
        config["function"] = None
    elif "function" not in config:
        raise ValueError(
            f"Report entry {module_name}.{name} must set function "
            "(null to report the full array)."
        )
    if "frequency" not in config:
        config["frequency"] = {"every": "day"}
    if "substeps" not in config:
        config["substeps"] = None
    if "extra_attributes" not in config:
        config["extra_attributes"] = {}
    if config["type"] in ("dataframe", "geodataframe") and config["function"] is None:
        config["_collected_dfs"] = []


@dataclass
class PointSampleBatch:
    """Report entries that sample single cells of the same variable at the same times.

    All entries are read with one indexing operation and written with one assignment
    into a shared table with a column per entry; the data array of every entry is a
    view of its column.

    Attributes:
        varname: Name of the variable as in the report configuration.
        type_: ``"grid"`` or ``"HRU"``.
        names: Names of the entries.
        configs: Report configurations of the entries.
        indices: Index of the sampled cell or land unit per entry (set on the first
            report).
        data: Reported values, time by entry (set on the first report).
        substeps: Number of substeps per timestep, None for one value per timestep.
        n_reported: Number of rows of data filled so far.
    """

    varname: str
    type_: str
    names: list[str]
    configs: list[dict[str, Any]]
    indices: ArrayInt64 | None = None
    data: np.ndarray | None = None
    substeps: int | None = None
    n_reported: int = 0


@dataclass
class ReportGroup:
    """Report entries of a module with the same reporting frequency.

    Attributes:
        frequency: The frequency of the entries.
        entries: Names and configurations of the entries that are reported one by one.
        batches: Entries that are reported together.
    """

    frequency: Any
    entries: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    batches: list[PointSampleBatch] = field(default_factory=list)


@dataclass
class ReportPlan:
    """What a module reports, worked out once from its report configuration.

    Attributes:
        groups: The entries by reporting frequency.
    """

    groups: list[ReportGroup]


class Reporter:
    """This class is used to report data to disk."""

    def __init__(self, model: GEBModel, report_folder: Path, clean: bool) -> None:
        """The constructor for the Reporter class.

        Loops over the reporter configuration and creates the necessary files and data structures,
        that are then used while the model is run to add data to.

        Runs always report river outflow discharge (m³/s), including
        exported spinup history, for annual channel geometry updates.

        For full documentation of the report configuration, see the documentation.

        There are also several pre-defined report configurations that can be activated by adding
        special keys to the report configuration. Multi-station/entity reporters export to a single consolidated parquet file:
        - _discharge_stations: if set to True, discharge at all discharge stations is reported.
        - _bankfull_depths: if set to True, bankfull depths, widths and discharges (the bankfull discharge, bankfull_daily_m3_per_s, not the 2-year flood) across rivers and at discharge stations are reported.
        - _retention_basins: if set to True, discharge and storage for all retention basins are reported as single parquet files.
        - _meteorological_stations: if set to True, daily evaporation components and potential evapotranspiration at the land unit under each meteorological (eddy covariance) station are reported, one parquet file per variable.
        - _groundwater_wells: if set to True, the daily groundwater head of the top layer (m above sea level) is reported at each observation well with at least MIN_GROUNDWATER_WELL_MONTHS monthly observations in the simulation period, in a single parquet file.
        - _water_circle: if set to True, a standard set of variables to monitor the water circle is reported.
        - _water_balance: if set to True, a standard set of variables to monitor the water balance is reported.
        - _water_storage: if set to True, a standard set of variables to monitor water storage is reported.
        - _energy_balance: if set to True, a standard set of variables to monitor the energy balance is reported.

        Args:
            model: The GEB model instance.
            report_folder: The folder where the reports will be saved.
            clean: If True, the report folder is cleaned at the start of the model run.

        Raises:
            ValueError: If the variable type is not recognized.
        """
        self.model = model
        self.config: dict[str, int] = self.model.config["report"]["_config"].copy()
        # per module: which entries to report when (see report)
        self._report_plans: dict[str, ReportPlan] = {}
        self._resumed: bool = False
        self._report_start: datetime.datetime = model.simulation_start

        self.variables_to_report = copy.deepcopy(self.model.config["report"])
        del self.variables_to_report["_config"]

        if self.model.mode == "w" and self.model.simulate_hydrology:
            routing: Routing = self.model.hydrology.routing
            rivers: gpd.GeoDataFrame = routing.get_active_rivers()
            all_rivers: gpd.GeoDataFrame = routing.var.rivers

            outflow_reporters: dict[str, dict[str, Any]] = {}

            river_ID: int
            i: int
            xy: tuple[int, int]
            for river_ID in rivers.index:
                assert isinstance(river_ID, int)
                xys: list[tuple[int, int]] = get_river_representative_xys(
                    river_ID, all_rivers
                )
                for i, xy in enumerate(xys):
                    # if there are multiple branches, we append a suffix to the name
                    suffix: str = f"_{i}" if len(xys) > 1 else ""
                    outflow_reporters[
                        f"river_outflow_hourly_m3_per_s_{river_ID}{suffix}"
                    ] = {
                        "varname": "var.discharge_m3_s_per_substep",
                        "type": "grid",
                        "function": f"sample_xy,{xy[0]},{xy[1]}",
                        "substeps": 24,
                        "_group": "river_outflow_hourly_m3_per_s",
                        "_group_key": f"{river_ID}{suffix}",
                    }
            self.variables_to_report = multi_level_merge(
                self.variables_to_report,
                {"hydrology.routing": outflow_reporters},
            )
            self.variables_to_report = multi_level_merge(
                self.variables_to_report,
                OUTFLOW_PLOT_CONTEXT_REPORT_CONFIG,
            )

        if self.model.simulate_hydrology:
            self.hydrology = model.hydrology
        self.report_folder = report_folder
        # optionally clean report model at start of run
        if clean and self.report_folder.exists():
            fast_rmtree(self.report_folder)
        self.report_folder.mkdir(parents=True, exist_ok=True)

        if self.model.mode == "w" and self.variables_to_report:
            self.is_activated = True

            to_delete: list[str] = []
            for module_name, module_values in list(self.variables_to_report.items()):
                if module_name.startswith("_"):
                    if module_name == "_discharge_stations":
                        if module_values is True:
                            stations = read_geom(
                                self.model.files["geom"][
                                    "discharge/discharge_snapped_locations"
                                ]
                            )

                            station_reporters = {}
                            for station_ID, station_info in stations.iterrows():
                                xy_grid = station_info["snapped_grid_pixel_xy"]
                                station_reporters[
                                    f"discharge_hourly_m3_per_s_{station_ID}"
                                ] = {
                                    "varname": "var.discharge_m3_s_per_substep",
                                    "type": "grid",
                                    "function": f"sample_xy,{xy_grid[0]},{xy_grid[1]}",
                                    "substeps": 24,
                                    "extra_attributes": {
                                        "station_location": {
                                            "pixel_xy": [
                                                int(value) for value in xy_grid
                                            ],
                                            "longitude_latitude": [
                                                float(value)
                                                for value in station_info[
                                                    "snapped_grid_pixel_lonlat"
                                                ]
                                            ],
                                            "upstream_area_m2": float(
                                                station_info[
                                                    "GEB_upstream_area_from_grid"
                                                ]
                                            ),
                                        }
                                    },
                                }
                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                {"hydrology.routing": station_reporters},
                            )
                    elif module_name == "_retention_basins":
                        if module_values is True:
                            retention_basins = self.model.hydrology.grid.load2d(
                                self.model.files["grid"]["routing/retention_basin_ids"],
                                compress=False,
                            )

                            retention_basin_yx = np.where(retention_basins != -1)
                            retentinion_basin_IDs = retention_basins[retention_basin_yx]

                            retention_basin_reporters: dict[str, dict[str, Any]] = {}
                            for basin_ID, yx in zip(
                                retentinion_basin_IDs, zip(*retention_basin_yx)
                            ):
                                retention_basin_reporters[
                                    f"retention_basin_discharge_m3_per_s_{basin_ID}"
                                ] = {
                                    "varname": "var.discharge_m3_s_per_substep",
                                    "type": "grid",
                                    "function": f"sample_xy,{yx[1]},{yx[0]}",
                                    "substeps": 24,
                                    "_group": "retention_basin_discharge_m3_per_s",
                                    "_group_key": str(basin_ID),
                                }
                                retention_basin_reporters[
                                    f"retention_basin_storage_m3_{basin_ID}"
                                ] = {
                                    "varname": "var.retention_basin_storage_m3_per_substep",
                                    "type": "grid",
                                    "function": f"sample_xy,{yx[1]},{yx[0]}",
                                    "substeps": 24,
                                    "_group": "retention_basin_storage_m3",
                                    "_group_key": str(basin_ID),
                                }

                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                {"hydrology.routing": retention_basin_reporters},
                            )

                    elif module_name == "_meteorological_stations":
                        if module_values is True:
                            meteorological_station_locations: gpd.GeoDataFrame = (
                                read_geom(
                                    self.model.files["geom"][
                                        "observations/meteorological_station_locations"
                                    ]
                                )
                            )
                            # Daily evaporation components and potential rates at the
                            # land unit (HRU) under each tower, one parquet file per
                            # variable with a column per station.
                            station_reporters: dict[str, dict[str, Any]] = {}
                            for (
                                station_ID,
                                station_info,
                            ) in meteorological_station_locations.iterrows():
                                for variable in METEOROLOGICAL_STATION_VARIABLES:
                                    station_reporters[
                                        f"meteorological_station_{variable}_{station_ID}"
                                    ] = {
                                        "varname": f".{variable}",
                                        "type": "HRU",
                                        # the land unit with the tower's land cover in the
                                        # tower's cell (the point itself can be a road)
                                        "function": f"sample_lonlat_landcover,{station_info['geometry'].x},{station_info['geometry'].y},{station_info['igbp']}",
                                        "_group": f"meteorological_station_{variable}",
                                        "_group_key": str(station_ID),
                                    }
                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                {"hydrology.landsurface": station_reporters},
                            )
                    elif module_name == "_groundwater_wells":
                        if module_values is True:
                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                {
                                    "hydrology.groundwater": self.get_groundwater_well_reporters()
                                },
                            )
                    elif module_name == "_water_circle":
                        if module_values is True:
                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                WATER_CIRCLE_REPORT_CONFIG,
                            )
                    elif module_name == "_water_balance":
                        if module_values is True:
                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                WATER_BALANCE_REPORT_CONFIG,
                            )
                    elif module_name == "_water_storage":
                        if module_values is True:
                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                WATER_STORAGE_REPORT_CONFIG,
                            )
                    elif module_name == "_energy_balance":
                        if module_values is True:
                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                ENERGY_BALANCE_REPORT_CONFIG,
                            )
                    elif module_name == "_bankfull_depths":
                        if module_values is True:
                            bankfull_reporters: dict[str, dict[str, Any]] = {
                                "bankfull_depths_m": {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": None,
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                }
                            }
                            # Export for river gauges (discharge stations)
                            stations: gpd.GeoDataFrame = read_geom(
                                self.model.files["geom"][
                                    "discharge/discharge_snapped_locations"
                                ]
                            )
                            for station_ID, station_info in stations.iterrows():
                                river_id_int: int = int(
                                    station_info["snapped_river_id"]
                                )
                                bankfull_reporters[
                                    f"bankfull_depth_yearly_m_{station_ID}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": f"sample_loc,{river_id_int},depth",
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": "bankfull_depth_yearly_m",
                                    "_group_key": str(station_ID),
                                }
                                bankfull_reporters[
                                    f"bankfull_discharge_yearly_m3_per_s_{station_ID}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": (
                                        f"sample_loc,{river_id_int},bankfull_daily_m3_per_s"
                                    ),
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": ("bankfull_discharge_yearly_m3_per_s"),
                                    "_group_key": str(station_ID),
                                }
                                bankfull_reporters[
                                    f"bankfull_width_yearly_m_{station_ID}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": f"sample_loc,{river_id_int},width",
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": "bankfull_width_yearly_m",
                                    "_group_key": str(station_ID),
                                }

                            # Export for each river segment
                            active_rivers: gpd.GeoDataFrame = (
                                self.model.hydrology.routing.get_active_rivers(
                                    include_rivers_not_represented_in_grid=True
                                )
                            )
                            for river_ID in active_rivers.index:
                                river_ID_int: int = int(river_ID)
                                bankfull_reporters[
                                    f"bankfull_depth_river_yearly_m_{river_ID_int}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": f"sample_loc,{river_ID_int},depth",
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": "bankfull_depth_rivers_yearly_m",
                                    "_group_key": str(river_ID_int),
                                }
                                bankfull_reporters[
                                    f"bankfull_discharge_river_yearly_m3_per_s_{river_ID_int}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": (
                                        f"sample_loc,{river_ID_int},bankfull_daily_m3_per_s"
                                    ),
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": (
                                        "bankfull_discharge_rivers_yearly_m3_per_s"
                                    ),
                                    "_group_key": str(river_ID_int),
                                }
                                bankfull_reporters[
                                    f"bankfull_width_river_yearly_m_{river_ID_int}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": f"sample_loc,{river_ID_int},width",
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": "bankfull_width_rivers_yearly_m",
                                    "_group_key": str(river_ID_int),
                                }
                                bankfull_reporters[
                                    f"levee_depth_river_yearly_m_{river_ID_int}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": (
                                        f"sample_loc,{river_ID_int},levee_depth"
                                    ),
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": "levee_depth_rivers_yearly_m",
                                    "_group_key": str(river_ID_int),
                                }
                                for k in range(10):
                                    bankfull_reporters[
                                        f"floodplain_profile_width_{k}_river_yearly_m_{river_ID_int}"
                                    ] = {
                                        "varname": "var.rivers",
                                        "type": "geodataframe",
                                        "function": (
                                            f"sample_loc,{river_ID_int},floodplain_profile_width_{k}_m"
                                        ),
                                        "frequency": {
                                            "every": "year",
                                            "month": 1,
                                            "day": 1,
                                        },
                                        "_group": f"floodplain_profile_width_{k}_rivers_yearly_m",
                                        "_group_key": str(river_ID_int),
                                    }
                                bankfull_reporters[
                                    f"floodplain_side_slope_river_yearly_m_per_m_{river_ID_int}"
                                ] = {
                                    "varname": "var.rivers",
                                    "type": "geodataframe",
                                    "function": (
                                        f"sample_loc,{river_ID_int},floodplain_side_slope_m_per_m"
                                    ),
                                    "frequency": {
                                        "every": "year",
                                        "month": 1,
                                        "day": 1,
                                    },
                                    "_group": "floodplain_side_slope_rivers_yearly_m_per_m",
                                    "_group_key": str(river_ID_int),
                                }

                            self.variables_to_report = multi_level_merge(
                                self.variables_to_report,
                                {"hydrology.routing": bankfull_reporters},
                            )
                    else:
                        raise ValueError(
                            f"Module {module_name} is not a valid module for reporting."
                        )

                    to_delete.append(module_name)

            for module_name in to_delete:
                del self.variables_to_report[module_name]

            for module_name, configs in self.variables_to_report.items():
                for name, config in configs.items():
                    validate_report_entry(module_name, name, config)
        else:
            self.is_activated = False

    def save_checkpoint(self, path: Path) -> None:
        """Save in-memory reports, including the original river sampling locations.

        Only write filled rows. A batch of hourly samples can be several GB,
        so stream it once instead of copying each column. Full grid and agent
        outputs written directly to Zarr are outside this snapshot.

        Args:
            path: Report archive inside the model checkpoint.
        """
        if any(
            "_root_group" in cfg
            for entries in self.variables_to_report.values()
            for cfg in entries.values()
        ):
            self.model.logger.warning(
                "Report checkpoints do not support full Zarr outputs."
            )
            return
        state: dict[str, dict[str, Any]] = {}
        # Written last and renamed into place: a checkpoint with reports.zip is complete.
        partial: Path = path.with_suffix(".partial")
        with ZipFile(partial, "w") as archive:
            for module, entries in self.variables_to_report.items():
                state[module] = {}
                for name, config in entries.items():
                    entry: dict[str, Any] = {
                        key: value
                        for key, value in config.items()
                        if key not in {"_data_array", "_time_array", "_collected_dfs"}
                    }
                    state[module][name] = entry
                    if "_collected_dfs" in config:
                        frames: list[pd.DataFrame] = config["_collected_dfs"]
                        entry["_collected_dfs"] = len(frames)
                        for index, frame in enumerate(frames):
                            with archive.open(
                                f"{module}/{name}/{index}", "w", force_zip64=True
                            ) as output:
                                frame.to_parquet(output)
                    if "_data_array" in config:
                        data: np.ndarray = config["_data_array"]
                        entry["_dtype"] = data.dtype.str
                if module not in self._report_plans:
                    continue
                for group in self._report_plans[module].groups:
                    for name, config in group.entries:
                        if "_data_array" in config:
                            state[module][name]["_values"] = config["_data_array"][
                                : config["_var_index"]
                            ].tolist()
                    for batch in group.batches:
                        if batch.data is not None:
                            with archive.open(
                                f"{module}/{batch.names[0]}", "w", force_zip64=True
                            ) as output:
                                output.write(
                                    memoryview(batch.data[: batch.n_reported]).cast("B")
                                )
            archive.writestr("start.txt", self._report_start.isoformat())
            archive.writestr("reports.json", json.dumps(state))
        partial.replace(path)

    def load_checkpoint(self, path: Path) -> None:
        """Restore in-memory report buffers and the original point sampling plan.

        Args:
            path: Report archive inside the model checkpoint.

        Raises:
            ValueError: If a saved sample table is incomplete.
        """
        with ZipFile(path) as archive:
            # Legacy checkpoints may have started reporting partway through the run.
            self._report_start = datetime.datetime.fromisoformat(
                archive.read("start.txt").decode()
            )
            self.variables_to_report = json.loads(archive.read("reports.json"))
            for module, entries in self.variables_to_report.items():
                plan: ReportPlan = self._make_report_plan(entries)
                self._report_plans[module] = plan
                for name, config in entries.items():
                    if "_collected_dfs" in config:
                        read_frame = (
                            gpd.read_parquet
                            if config["type"] == "geodataframe"
                            else pd.read_parquet
                        )
                        frames: list[pd.DataFrame] = []
                        for index in range(config["_collected_dfs"]):
                            with archive.open(f"{module}/{name}/{index}") as source:
                                frames.append(read_frame(source))
                        config["_collected_dfs"] = frames
                    if "_dtype" in config:
                        config["_time_array"] = create_time_array(
                            self._report_start,
                            self.model.simulation_end,
                            self.model.timestep_length,
                            config,
                            config["substeps"],
                        )
                    if "_values" in config:
                        data: np.ndarray = np.empty(
                            len(config["_time_array"]), dtype=config.pop("_dtype")
                        )
                        data[: config["_var_index"]] = config.pop("_values")
                        config["_data_array"] = data
                for group in plan.groups:
                    for batch in group.batches:
                        first: dict[str, Any] = batch.configs[0]
                        if "_dtype" not in first:
                            continue
                        batch.n_reported = first["_var_index"]
                        batch.substeps = first["substeps"]
                        batch.data = np.empty(
                            (len(first["_time_array"]), len(batch.names)),
                            dtype=first["_dtype"],
                        )
                        target: memoryview = memoryview(
                            batch.data[: batch.n_reported]
                        ).cast("B")
                        with archive.open(f"{module}/{batch.names[0]}") as source:
                            # Bound temporary memory even for a multi-year hourly table.
                            while target:
                                size: int = min(len(target), 8 * 1024**2)
                                block: bytes = source.read(size)
                                if len(block) != size:
                                    raise ValueError(
                                        f"Incomplete report batch {batch.names[0]}"
                                    )
                                target[:size] = block
                                target = target[size:]
                        for column, config in enumerate(batch.configs):
                            config.pop("_dtype")
                            config["_data_array"] = batch.data[:, column]
            self._resumed = True
            self.is_activated = self.model.mode == "w" and bool(
                self.variables_to_report
            )

    def _is_due(self, frequency: Any) -> bool:
        """Whether values with a reporting frequency are reported on the current timestep.

        Args:
            frequency: The frequency of a report configuration: ``"initial"``,
                ``"final"`` or a dictionary with ``"every"`` (``"year"`` with month and
                day, ``"month"`` with day, or ``"day"``).

        Returns:
            True if the values are reported on this timestep.

        Raises:
            ValueError: If the frequency is not recognized.
        """
        if frequency == "initial":
            return self.model.current_timestep == 0 and not self._resumed
        elif frequency == "final":
            return self.model.current_timestep == self.model.n_timesteps - 1
        elif "every" in frequency:
            every: str = frequency["every"]
            if every == "year":
                current_time: datetime.datetime = self.model.current_time
                return (
                    current_time.month == frequency["month"]
                    and current_time.day == frequency["day"]
                )
            elif every == "month":
                return self.model.current_time.day == frequency["day"]
            elif every == "day":
                return True
            else:
                raise ValueError(
                    f"Frequency every {every} not recognized (must be 'year', 'month' or 'day')."
                )
        else:
            raise ValueError(f"Frequency {frequency} not recognized.")

    def _get_value(
        self,
        module_name: str,
        module: Any,
        local_variables: dict,
        varname: str,
    ) -> Any:
        """Get the value of a variable of a report configuration.

        Args:
            module_name: Name of the module to which the value belongs.
            module: The module to report data from.
            local_variables: A dictionary of local variables from the function
                that calls the reporter.
            varname: Name of the variable: an attribute of the module, or a local
                variable when it starts with a dot; optionally followed by an index in
                square brackets.

        Returns:
            The value of the variable.

        Raises:
            KeyError: If the variable is not found in the local variables.
            AttributeError: If the attribute is not found in the module.
            TypeError: If a scalar value is not a numpy scalar.
            ValueError: If a scalar value is not finite.
        """
        fancy_index: re.Match[str] | None = RE_SQUARE_BRACKETS.search(varname)
        if fancy_index:
            fancy_index: str = fancy_index.group(0)
            varname: str = varname.replace(fancy_index, "")

        # get the variable
        if varname.startswith("."):
            varname = varname[1:]
            try:
                value = local_variables[varname]
            except KeyError:
                raise KeyError(
                    f"Variable {varname} not found in local variables of {module_name}. "
                )
        else:
            try:
                value = attrgetter(varname)(module)
            except AttributeError:
                raise AttributeError(
                    f"Attribute {varname} not found in module {module_name}. "
                )

        if fancy_index:
            value = eval(f"value{fancy_index}")

        if np.isscalar(value):
            if not isinstance(value, np.generic):
                raise TypeError(
                    f"Variable {varname} of {module_name} must be a numpy scalar, "
                    f"got {type(value).__name__}."
                )
            if not np.isfinite(value):
                raise ValueError(
                    f"Variable {varname} of {module_name} is {value}; reported scalars "
                    "must be finite."
                )
        return value

    def _write_grid_hru_to_zarr(
        self,
        module_name: str,
        name: str,
        value: np.ndarray,
        config: dict,
        type_: str,
    ) -> None:
        """Write a grid or HRU array directly to a zarr store without aggregation.

        Decompresses the compressed array and appends it to the zarr buffer,
        flushing a full chunk to disk when the buffer is full.

        Args:
            module_name: Name of the module to which the value belongs.
            name: Name of the variable being written.
            value: The compressed 1-D (or 2-D with substeps) spatial array.
            config: Reporter configuration dict for this variable (mutated in-place
                to track zarr store, index, and buffer).
            type_: Either ``"grid"`` or ``"HRU"``.
        """
        if type_ == "HRU":
            value = self.hydrology.HRU.decompress(value)
        else:
            value = self.hydrology.grid.decompress(value)

        # in the first timestep, we create the array that will hold the actual data
        if value.ndim == 3:
            substeps: int = value.shape[0]
            # move time axis to the end, so that we can write the data to zarr in chunks along the time axis
            value = np.moveaxis(value, 0, -1)
        else:
            substeps: int = 1
            value = np.expand_dims(value, axis=-1)

        if config["_index"] == 0:  # first time writing data
            if config["type"] == "HRU":
                raster = self.hydrology.HRU
            else:
                raster = self.hydrology.grid

            time: ArrayInt64 = create_time_array(
                start=self.model.current_time,
                end=self.model.simulation_end,
                timestep=self.model.timestep_length,
                conf=config,
                substeps=substeps,
            )

            time_chunk_size: int = get_time_chunk_size(
                value.dtype,
                raster.lat.size,
                raster.lon.size,
                target_size_bytes=self.config["chunk_target_size_bytes"],
            )
            time_chunk_size = min(time_chunk_size, time.size)

            # ensure chunk size is multiple of substeps
            time_chunk_size = max(time_chunk_size // substeps, 1) * substeps

            assert isinstance(raster.crs, str)
            prepare_gridded_group(
                name,
                config,
                raster.lon,
                raster.lat,
                raster.crs,
                value,
                time,
                time_chunk_size=time_chunk_size,
                compression_level=self.config["compression_level"],
            )

        root_group = config["_root_group"]

        buffer = config["_chunk_data"]
        chunk_size: int = buffer.shape[-1]

        # Calculate the index in the buffer
        start_index = config["_index"] % chunk_size
        end_index = start_index + substeps

        # Write the values to the buffer
        buffer[..., start_index:end_index] = value

        # If the buffer is full, flush it to disk
        if end_index == chunk_size:
            chunk_index = config["_index"] // chunk_size
            self._flush_chunk_data(root_group, name, buffer, chunk_index, axis=2)

        config["_index"] += substeps

    def get_groundwater_well_reporters(self) -> dict[str, dict[str, Any]]:
        """Reporters for the groundwater head at observation wells.

        Wells are reported when they lie in an active grid cell and have at least
        MIN_GROUNDWATER_WELL_MONTHS monthly observations (outliers and change points
        excluded) within the simulation period. The head of the top layer of the
        cell is reported daily, in m above sea level, one column per well.

        Returns:
            Reporter configurations for the hydrology.groundwater module.
        """
        wells: gpd.GeoDataFrame = read_geom(
            self.model.files["geom"]["observations/groundwater_well_locations"]
        )
        timeseries: pd.DataFrame = read_table(
            self.model.files["table"]["observations/groundwater_well_timeseries"]
        )
        dates = pd.to_datetime(timeseries["date"])
        in_period = (
            (dates >= pd.Timestamp(self.model.simulation_start))
            & (dates <= pd.Timestamp(self.model.simulation_end))
            & ~timeseries["outliers_change_points"].astype(bool)
            & timeseries["groundwater_depth_from_ground_elevation_m"].notna()
        )
        n_months: pd.Series = timeseries[in_period].groupby("GROW_ID").size()
        selected = n_months.index[n_months >= MIN_GROUNDWATER_WELL_MONTHS]

        grid = self.model.hydrology.grid
        reporters: dict[str, dict[str, Any]] = {}
        for well_ID in selected:
            if well_ID not in wells.index:
                continue
            geometry = wells.geometry[well_ID]
            px, py = coord_to_pixel((geometry.x, geometry.y), grid.gt)
            if not (
                0 <= py < grid.linear_mapping.shape[0]
                and 0 <= px < grid.linear_mapping.shape[1]
            ):
                continue
            if grid.linear_mapping[py, px] == -1:
                continue
            reporters[f"groundwater_well_head_m_{well_ID}"] = {
                "varname": ".groundwater_head_top_layer_m",
                "type": "grid",
                "function": f"sample_lonlat,{geometry.x},{geometry.y}",
                "_group": "groundwater_well_head_m",
                "_group_key": str(well_ID),
            }
        self.model.logger.info(
            f"Reporting groundwater head at {len(reporters)} observation wells."
        )
        return reporters

    def _hru_index_by_landcover(self, lon: float, lat: float, igbp: str) -> int:
        """Land unit (HRU) with a given IGBP land cover in the grid cell of a point.

        An eddy covariance tower measures the vegetation around it, while the subgrid
        pixel under the tower can be a road, building or water. Forest classes match
        forest HRUs, croplands match farm fields (whether or not a crop stands on
        them when the run starts), all other classes match grassland-like HRUs that
        are not farm fields. The largest matching HRU in the cell is used; when the
        cell has none, the HRU under the point.

        Args:
            lon: Longitude of the point.
            lat: Latitude of the point.
            igbp: IGBP land cover class of the tower (e.g. ``GRA``, ``CRO``, ``DBF``).

        Returns:
            Index of the HRU.

        Raises:
            IndexError: If the point lies outside the model domain.
        """
        grid = self.model.hydrology.grid
        HRU = self.hydrology.HRU
        px, py = coord_to_pixel((lon, lat), grid.gt)
        cell: int = int(grid.linear_mapping[py, px])
        if cell == -1:
            raise IndexError(f"Point ({lon}, {lat}) is outside the model domain.")
        hrus = np.where(HRU.var.HRU_to_grid == cell)[0]
        land_use = HRU.var.land_use_type[hrus]
        is_farm_field = HRU.var.land_owners[hrus] != -1
        if igbp in ("ENF", "EBF", "DNF", "DBF", "MF"):
            match = land_use == FOREST
        elif igbp == "CRO":
            match = is_farm_field
        else:
            match = (land_use == GRASSLAND_LIKE) & ~is_farm_field
        if match.any():
            candidates = hrus[match]
            return int(candidates[np.argmax(HRU.var.cell_area[candidates])])
        hru_px, hru_py = coord_to_pixel((lon, lat), HRU.gt)
        return int(HRU.linear_mapping[hru_py, hru_px])

    def _apply_grid_hru_function(
        self,
        module_name: str,
        name: str,
        value: np.ndarray,
        config: dict,
        type_: str,
    ) -> np.ndarray:
        """Apply a spatial aggregation function to a grid or HRU array.

        Args:
            module_name: Name of the module to which the value belongs.
            name: Name of the variable.
            value: The compressed spatial array.
            config: Reporter configuration dict for this variable (mutated in-place
                to record substep count when present).
            type_: Either ``"grid"`` or ``"HRU"``.

        Returns:
            The aggregated value (scalar or 1-D array of substep values).

        Raises:
            ValueError: If the function name is not recognised.
        """
        # in the first timestep, we create the array that will hold the actual data
        if value.ndim == 2:
            substeps: int = value.shape[0]
            config["substeps"] = substeps

        function, *args = config["function"].split(",")
        if function == "mean":
            return np.mean(value, axis=-1)
        elif function == "nanmean":
            return np.nanmean(value, axis=-1)
        elif function == "sum":
            return np.sum(value, axis=-1)
        elif function == "nansum":
            return np.nansum(value, axis=-1)
        elif function in POINT_SAMPLE_FUNCTIONS:
            # extract the value at the index of the cell or land unit
            return value[..., self._point_sample_index(config, type_)]
        elif function in (
            "weightedmean",
            "weightednanmean",
            "weightedsum",
            "weightednansum",
        ):
            if type_ == "HRU":
                cell_area = self.hydrology.HRU.var.cell_area
            else:
                cell_area = self.hydrology.grid.var.cell_area
            if function == "weightedmean":
                return np.average(value, weights=cell_area, axis=-1)
            elif function == "weightednanmean":
                return np.nansum(value * cell_area, axis=-1) / np.sum(cell_area)
            elif function == "weightedsum":
                return np.sum(value * cell_area, axis=-1)
            elif function == "weightednansum":
                return np.nansum(value * cell_area, axis=-1)

        raise ValueError(f"Function {function} not recognized")

    def _write_agents_to_zarr(
        self,
        module_name: str,
        name: str,
        value: np.ndarray | DynamicArray,
        config: dict,
    ) -> None:
        """Write an agent array directly to a zarr store without aggregation.

        Initialises the zarr group on the first call, then appends each
        timestep's agent values to the buffer, flushing a full chunk to disk
        when the buffer is full.

        Args:
            module_name: Name of the module to which the value belongs.
            name: Name of the variable being written.
            value: Array of per-agent values for the current timestep.
            config: Reporter configuration dict for this variable (mutated in-place
                to track zarr store, index, and buffer).
        """
        if config["_index"] == 0:
            time: ArrayInt64 = create_time_array(
                start=self.model.current_time,
                end=self.model.simulation_end,
                timestep=self.model.timestep_length,
                conf=config,
            )

            prepare_agent_group(
                name,
                config,
                time,
                value,  # ty:ignore[invalid-argument-type]
                self.config["chunk_target_size_bytes"],
                self.config["compression_level"],
            )

        root_group = config["_root_group"]
        value_store_array = root_group[name]
        assert isinstance(value_store_array, zarr.Array)

        assert isinstance(value, (np.ndarray, DynamicArray))
        if value.size < value_store_array.shape[1]:
            self.model.logger.warning(
                "Padding array with NaNs or -1 - temporary solution"
            )
            value = np.pad(
                value.data if isinstance(value, DynamicArray) else value,
                (0, value_store_array.shape[1] - value.size),
                mode="constant",
                constant_values=get_fill_value(value)[0] or False,
            )

        buffer = config["_chunk_data"]
        chunk_size: int = buffer.shape[0]

        # Calculate the index in the buffer
        index = config["_index"] % chunk_size
        buffer[index, ...] = value

        # If the buffer is full, flush it to disk
        if index + 1 == chunk_size:
            chunk_index = config["_index"] // chunk_size
            self._flush_chunk_data(root_group, name, buffer, chunk_index, axis=0)

        config["_index"] += 1

    def _point_sample_index(self, config: dict, type_: str) -> int:
        """Index of the cell or land unit that a point-sample function reads.

        Args:
            config: Reporter configuration dict with a function in
                POINT_SAMPLE_FUNCTIONS (for sample_lonlat_landcover the index is kept
                in the configuration).
            type_: Either ``"grid"`` or ``"HRU"``.

        Returns:
            Index in the compressed (1D) grid or HRU array.

        Raises:
            ValueError: If the type or the function is not recognised.
            IndexError: If a sampled coordinate lies outside the model domain.
        """
        function, *args = config["function"].split(",")
        if function == "sample_lonlat_landcover":
            if "_hru_index" not in config:
                config["_hru_index"] = self._hru_index_by_landcover(
                    float(args[0]), float(args[1]), args[2]
                )
            return config["_hru_index"]
        elif function not in ("sample_xy", "sample_lonlat"):
            raise ValueError(f"Function {function} does not sample a point.")

        # for sample_xy, args are pixel coordinates, which we
        # first need to convert to their pixel index in x and y
        if function == "sample_lonlat":
            if type_ == "grid":
                gt: tuple[float, float, float, float, float, float] = (
                    self.model.hydrology.grid.gt
                )
            elif type_ == "HRU":
                gt = self.hydrology.HRU.gt
            else:
                raise ValueError(f"Unknown varname type {config['varname']}")
            px, py = coord_to_pixel((float(args[0]), float(args[1])), gt)
        else:
            # for sample_xy, args are pixel indices
            px: int = int(args[0])
            py: int = int(args[1])

        # both for the grid and HRU, the data is stored efficiently, so that
        # all data is in a 1D array, and we need to map the pixel coordinates
        # to the index in that 1D array
        # therefore, we first get the linear mapping and use that to get the index
        if type_ == "grid":
            linear_mapping: TwoDArrayInt32 = self.hydrology.grid.linear_mapping
        elif type_ == "HRU":
            linear_mapping = self.hydrology.HRU.linear_mapping
        else:
            raise ValueError(f"Unknown varname type {config['varname']}")

        try:
            idx: int = linear_mapping[py, px]
        except IndexError:
            raise IndexError(
                f"Coordinate ({px}, {py}) is outside the model domain, which has shape {linear_mapping.shape}."
            )
        if idx == -1:
            raise IndexError(f"Coordinate ({px}, {py}) is not a valid cell.")
        return idx

    def _check_grid_hru_value(
        self, module_name: str, name: str, value: Any, type_: str
    ) -> np.ndarray:
        """Check that a value is an array over the grid cells or the land units.

        Args:
            module_name: Name of the module to which the value belongs.
            name: Name of the variable.
            value: The value to check.
            type_: Either ``"grid"`` or ``"HRU"``.

        Returns:
            The value, which is a numpy array.

        Raises:
            ValueError: If the value is not a numpy array or its last dimension does
                not have the size of the grid (or of the HRUs).
        """
        if not isinstance(value, np.ndarray):
            raise ValueError(
                f"Value for {module_name}.{name} must be a numpy ndarray, but is {type(value)}."
            )

        grid_size: int = self.hydrology.grid.compressed_size
        HRU_size: int = self.hydrology.HRU.compressed_size
        if type_ == "grid" and value.shape[-1] != grid_size:
            error: str = f"Value for {module_name}.{name} has size {value.shape[-1]}, but grid size is {grid_size}."
            if value.shape[-1] == HRU_size:
                error += f" HRU is size {HRU_size}. Did you mean to set type to 'HRU' instead of 'grid'?"
            raise ValueError(error)

        if type_ == "HRU" and value.shape[-1] != HRU_size:
            error = f"Value for {module_name}.{name} has size {value.shape[-1]}, but HRU size is {HRU_size}."
            if value.shape[-1] == grid_size:
                error += f" grid id size {grid_size}. Did you mean to set type to 'grid' instead of 'HRU'?"
            raise ValueError(error)
        return value

    def _apply_agent_function(
        self,
        module_name: str,
        name: str,
        value: np.ndarray | DynamicArray,
        config: dict,
    ) -> np.ndarray | float:
        """Apply a scalar aggregation function over all agents.

        Args:
            module_name: Name of the module to which the value belongs.
            name: Name of the variable.
            value: Array of per-agent values for the current timestep.
            config: Reporter configuration dict for this variable.

        Returns:
            A single aggregated scalar value.

        Raises:
            ValueError: If the function name is not recognised.
        """
        function, *args = config["function"].split(",")
        if function in ("mean", "nanmean") and np.size(value) == 0:
            # the mean over zero agents is undefined (e.g. no farmers in the region)
            return np.nan
        if function == "mean":
            return np.mean(value)
        elif function == "nanmean":
            return np.nanmean(value)
        elif function == "sum":
            return np.sum(value)
        elif function == "nansum":
            return np.nansum(value)
        else:
            raise ValueError(f"Function {function} not recognized")

    def _apply_dataframe_function(
        self,
        module_name: str,
        name: str,
        df: pd.DataFrame | gpd.GeoDataFrame,
        config: dict[str, Any],
    ) -> np.float64:
        """Apply an extraction or sampling function to a DataFrame or GeoDataFrame.

        Args:
            module_name: Name of the module.
            name: Name of the variable.
            df: DataFrame or GeoDataFrame to sample.
            config: Reporter configuration dict for this variable.

        Returns:
            Extracted scalar value as float64.

        Raises:
            ValueError: If the function name is unknown or arguments are invalid.
        """
        function_str: str = config["function"]
        parts: list[str] = [p.strip() for p in function_str.split(",")]
        func_name: str = parts[0]
        if func_name == "sample_loc":
            if len(parts) != 3:
                raise ValueError(
                    f"Function sample_loc for {module_name}.{name} requires 2 arguments: row_id, column_name."
                )
            row_id_raw: str = parts[1]
            col_name: str = parts[2]

            row_id: int | str
            try:
                row_id = int(row_id_raw)
            except ValueError:
                row_id = row_id_raw

            val: Any = df.loc[row_id, col_name]
            return np.float64(val)
        else:
            raise ValueError(
                f"Function {func_name} not recognized for DataFrame variable {module_name}.{name}."
            )

    def process_value(
        self,
        module_name: str,
        name: str,
        value: np.ndarray | np.generic | float | pd.DataFrame | gpd.GeoDataFrame,
        config: dict,
    ) -> None:
        """Exports an array of values to the export folder.

        Args:
            module_name: Name of the module to which the value belongs.
            name: Name of the value to be exported.
            value: The array itself.
            config: Configuration for saving the file. Contains options such a file format, and whether to export the array in this timestep at all.

        Raises:
            ValueError: If the function is not recognized,
                or if the variable type is not recognized.
        """
        type_: str = config["type"]

        if (
            type_ in ("grid", "HRU", "agents")
            and config["function"] is None
            and "path" not in config
        ):
            zarr_path: Path = self.report_folder / module_name / (name + ".zarr")
            zarr_path.parent.mkdir(parents=True, exist_ok=True)
            config["path"] = str(zarr_path)

            store = zarr.storage.LocalStore(zarr_path, read_only=False)
            config["_store"] = store

            root_group = zarr.open_group(store, mode="w")
            config["_root_group"] = root_group

            config["_index"] = 0

        if type_ in ("grid", "HRU"):
            value = self._check_grid_hru_value(module_name, name, value, type_)

            if config["function"] is None:
                self._write_grid_hru_to_zarr(module_name, name, value, config, type_)
                return
            else:
                value = self._apply_grid_hru_function(
                    module_name, name, value, config, type_
                )

        elif type_ == "agents":
            assert isinstance(value, (np.ndarray, DynamicArray))
            if config["function"] is None:
                self._write_agents_to_zarr(module_name, name, value, config)
                return
            else:
                value = self._apply_agent_function(module_name, name, value, config)

        elif type_ in ("dataframe", "geodataframe"):
            if type_ == "geodataframe" and not isinstance(value, gpd.GeoDataFrame):
                raise ValueError(
                    f"Value for {module_name}.{name} must be a GeoDataFrame, but is {type(value)}."
                )
            elif not isinstance(value, pd.DataFrame):
                raise ValueError(
                    f"Value for {module_name}.{name} must be a DataFrame, but is {type(value)}."
                )
            if config["function"] is None:
                df_copy = value.copy()
                df_copy["time"] = self.model.current_time
                config["_collected_dfs"].append(df_copy)
                return
            else:
                value = self._apply_dataframe_function(module_name, name, value, config)

        elif type_ == "scalar":
            pass  # no processing needed for scalar values

        else:
            raise ValueError(
                f"Type {type_} not recognized. Check your configuration for {module_name}.{name}."
            )

        # Initialize time and data arrays on the first write.
        if "_time_array" not in config:
            substeps: int | None = config["substeps"]
            config["_time_array"] = create_time_array(
                start=self.model.current_time,
                end=self.model.simulation_end,
                timestep=self.model.timestep_length,
                conf=config,
                substeps=substeps,
            )

        if "_data_array" not in config:
            n: int = len(config["_time_array"])
            # Use numpy value dtype
            if isinstance(value, np.ndarray):
                dtype = value.dtype
            elif isinstance(value, np.generic):
                dtype = np.dtype(value)
            elif isinstance(value, (float, int, bool)):
                dtype = np.dtype(type(value))
            else:
                raise ValueError(
                    f"Value for {module_name}.{name} has unsupported type {type(value)}. Must be a numpy array or a scalar of type int, float or bool."
                )
            config["_data_array"] = np.empty(n, dtype=dtype)
            config["_var_index"] = 0

        if config["substeps"] is not None:
            assert isinstance(value, np.ndarray)
            assert len(value) == config["substeps"], (
                f"Value for {module_name}.{name} has length {len(value)}, but {config['substeps']} substeps are expected."
            )
            n_substeps: int = config["substeps"]
            idx: int = config["_var_index"]
            config["_data_array"][idx : idx + n_substeps] = value
            config["_var_index"] = idx + n_substeps
        else:
            idx: int = config["_var_index"]
            config["_data_array"][idx] = value
            config["_var_index"] = idx + 1

    def _flush_chunk_data(
        self,
        group: zarr.Group,
        name: str,
        buffer: np.ndarray,
        chunk_index: int,
        axis: int,
    ) -> None:
        """Flush a specific chunk for grid/HRU variables.

        We write directly to the zarr blocks to avoid the overhead of zarr's
        indexing and slicing. This is possible because we are writing full chunks.

        Args:
            group: The zarr group where the variable is stored.
            name: The name of the variable.
            buffer: The buffer containing the data to flush.
            chunk_index: The index of the chunk to flush.
            axis: The time axis along which to flush the data.
        """
        zarr_array = group[name]
        assert isinstance(zarr_array, zarr.Array)
        # Create a slice tuple with Ellipsis for all dimensions except the target axis
        selection: list[slice | int] = [slice(None)] * len(zarr_array.shape)
        selection[axis] = chunk_index
        zarr_array.blocks[tuple(selection)] = buffer

    def finalize(self) -> None:
        """At the end of the model run, all previously collected data is reported to disk.

        Raises:
            KeyError: If a grouped variable is missing required '_group_key'.
            ValueError: If the variable type is not recognized, duplicate
                _group_key is found in a group, or extra_attributes are combined
                with _group.
        """
        # Limit thread pool to avoid excessive threading that could prevent disk flushes
        with ThreadPoolExecutor(max_workers=8) as executor:
            futures = []

            # Flush any remaining buffers
            for module_name, configs in self.variables_to_report.items():
                for name, config in configs.items():
                    if config["function"] is None and config["type"] in (
                        "grid",
                        "HRU",
                        "agents",
                    ):
                        if config["type"] == "agents":
                            chunk_time_size: int = config["_chunk_data"].shape[0]
                        elif config["type"] in ("grid", "HRU"):
                            chunk_time_size: int = config["_chunk_data"].shape[-1]
                        else:
                            raise ValueError(
                                f"Unknown type {config['type']} for variable {module_name}.{name}"
                            )

                        buffer_end: int = config["_index"] % chunk_time_size
                        if buffer_end == 0:
                            continue  # nothing to flush
                        if config["type"] == "agents":
                            axis = 0
                            buffer = config["_chunk_data"][:buffer_end, ...]
                        elif config["type"] in ("grid", "HRU"):
                            axis = 2
                            buffer = config["_chunk_data"][..., :buffer_end]
                        else:
                            raise ValueError(
                                f"Unknown type {config['type']} for variable {module_name}.{name}"
                            )

                        chunk_index: int = config["_index"] // chunk_time_size

                        futures.append(
                            executor.submit(
                                self._flush_chunk_data,
                                group=config["_root_group"],
                                name=name,
                                buffer=buffer,
                                chunk_index=chunk_index,
                                axis=axis,
                            )
                        )

            # Export all scalar and aggregated variables to parquet files
            # Grouped variables (single consolidated parquet file) vs individual variables
            grouped_variables: dict[tuple[str, str], dict[str, dict[str, Any]]] = (
                defaultdict(dict)
            )

            for module_name, module_configs in self.variables_to_report.items():
                for name, config in module_configs.items():
                    if "_data_array" not in config:
                        continue
                    if "_group" in config:
                        if config["extra_attributes"]:
                            raise ValueError(
                                f"Exporting grouped variables to a single parquet file does not support extra_attributes (found on variable {module_name}.{name})."
                            )
                        if "_group_key" not in config:
                            raise KeyError(
                                f"Variable {module_name}.{name} specifies '_group' but is missing required '_group_key'."
                            )
                        group_name: str = config["_group"]
                        group_key: str = str(config["_group_key"])
                        if group_key in grouped_variables[(module_name, group_name)]:
                            raise ValueError(
                                f"Duplicate _group_key '{group_key}' found in group '{group_name}' for module '{module_name}'."
                            )
                        grouped_variables[(module_name, group_name)][group_key] = config
                    else:
                        # Convert Unix timestamps (seconds) to datetime
                        time_values: pd.DatetimeIndex = pd.to_datetime(
                            config["_time_array"], unit="s"
                        )
                        df = pd.DataFrame(
                            {name: config["_data_array"]},
                            index=pd.Index(time_values, name="time"),
                        )

                        folder = self.report_folder / module_name
                        df.attrs.update(config["extra_attributes"])
                        folder.mkdir(parents=True, exist_ok=True)

                        futures.append(
                            executor.submit(
                                write_table, df, folder / (name + ".parquet")
                            )
                        )

            # Export grouped variables to single consolidated parquet files
            for (module_name, group_name), group_configs in grouped_variables.items():
                if not group_configs:
                    continue
                first_config: dict[str, Any] = next(iter(group_configs.values()))
                time_values = pd.to_datetime(first_config["_time_array"], unit="s")
                columns_data: dict[str, Any] = {
                    key: cfg["_data_array"] for key, cfg in group_configs.items()
                }
                df = pd.DataFrame(
                    columns_data,
                    index=pd.Index(time_values, name="time"),
                )

                folder = self.report_folder / module_name
                folder.mkdir(parents=True, exist_ok=True)

                futures.append(
                    executor.submit(write_table, df, folder / (group_name + ".parquet"))
                )

            # Export dataframe and geodataframe variables
            for module_name, module_configs in self.variables_to_report.items():
                for name, config in module_configs.items():
                    if (
                        config["type"] in ("dataframe", "geodataframe")
                        and config["function"] is None
                    ):
                        collected: list[pd.DataFrame] = config["_collected_dfs"]
                        if not collected:
                            continue
                        folder = self.report_folder / module_name
                        folder.mkdir(parents=True, exist_ok=True)
                        is_geo: bool = config["type"] == "geodataframe"
                        if is_geo:
                            crs = collected[0].crs
                            final_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
                                pd.concat(collected, axis=0, ignore_index=False),
                                crs=crs,
                            )
                            futures.append(
                                executor.submit(
                                    write_geom,
                                    final_gdf,
                                    folder / (name + ".geoparquet"),
                                )
                            )
                        else:
                            final_df: pd.DataFrame = pd.concat(
                                collected, axis=0, ignore_index=False
                            )
                            futures.append(
                                executor.submit(
                                    write_table,
                                    final_df,
                                    folder / (name + ".parquet"),
                                )
                            )

            # Wait for all futures to complete before exiting context manager
            for future in as_completed(futures):
                # re-raise any exception from the worker thread
                future.result()

    def _make_report_plan(self, variables_to_report: dict[str, Any]) -> ReportPlan:
        """Work out once how the entries of a module are reported.

        The entries are grouped by reporting frequency, so that on a timestep only the
        groups that are due are looked at (a model can have tens of thousands of
        yearly entries). Within a group, the entries that sample single cells of the
        same variable form a batch (e.g. the discharge at all stations).

        Args:
            variables_to_report: Report configurations of a module by name.

        Returns:
            The plan.
        """
        groups: dict[str, ReportGroup] = {}
        batches: dict[tuple[str, str, str], PointSampleBatch] = {}
        for name, config in variables_to_report.items():
            frequency_key: str = json.dumps(
                config["frequency"], sort_keys=True, default=str
            )
            if frequency_key not in groups:
                groups[frequency_key] = ReportGroup(frequency=config["frequency"])
            group: ReportGroup = groups[frequency_key]
            function: Any = config["function"]
            if (
                config["type"] in ("grid", "HRU")
                and isinstance(function, str)
                and function.split(",")[0] in POINT_SAMPLE_FUNCTIONS
            ):
                batch_key: tuple[str, str, str] = (
                    frequency_key,
                    config["varname"],
                    config["type"],
                )
                if batch_key not in batches:
                    batches[batch_key] = PointSampleBatch(
                        varname=config["varname"],
                        type_=config["type"],
                        names=[],
                        configs=[],
                    )
                    group.batches.append(batches[batch_key])
                batches[batch_key].names.append(name)
                batches[batch_key].configs.append(config)
            else:
                group.entries.append((name, config))
        return ReportPlan(groups=list(groups.values()))

    def _report_point_samples(
        self,
        module_name: str,
        module: Module,
        local_variables: dict[str, Any],
        batch: PointSampleBatch,
    ) -> None:
        """Report all entries of a batch of point samples for the current timestep.

        Gives every entry the values that _get_value and process_value give it one by
        one.

        Args:
            module_name: The name of the module.
            module: The module to report data from.
            local_variables: A dictionary of local variables from the step function of
                the module.
            batch: The entries to report.

        Raises:
            ValueError: If the value is not a grid or HRU array with one value, or one
                value per substep, per cell, or if the number of substeps differs from
                the first report.
        """
        name: str = batch.names[0]
        value: np.ndarray = self._check_grid_hru_value(
            module_name,
            name,
            self._get_value(module_name, module, local_variables, batch.varname),
            batch.type_,
        )
        if value.ndim > 2:
            raise ValueError(
                f"Value for {module_name}.{name} has {value.ndim} dimensions; point samples need one value (or one value per substep) per cell."
            )
        substeps: int | None = value.shape[0] if value.ndim == 2 else None

        if batch.indices is None:
            batch.indices = np.array(
                [
                    self._point_sample_index(config, batch.type_)
                    for config in batch.configs
                ],
                dtype=np.int64,
            )

        if batch.data is None:
            # on the first report: the arrays that hold the data
            for entry_name, config in zip(batch.names, batch.configs, strict=True):
                if substeps is not None:
                    config["substeps"] = substeps
                elif config["substeps"] is not None:
                    raise ValueError(
                        f"Value for {module_name}.{entry_name} has no substeps, but {config['substeps']} substeps are expected."
                    )
            time_array: ArrayInt64 = create_time_array(
                start=self.model.current_time,
                end=self.model.simulation_end,
                timestep=self.model.timestep_length,
                conf=batch.configs[0],
                substeps=substeps,
            )
            batch.data = np.empty(
                (len(time_array), len(batch.configs)), dtype=value.dtype
            )
            batch.substeps = substeps
            for column, config in enumerate(batch.configs):
                config["_time_array"] = time_array
                config["_data_array"] = batch.data[:, column]

        if substeps != batch.substeps:
            raise ValueError(
                f"Value for {module_name}.{name} has {substeps} substeps, but {batch.substeps} substeps are expected."
            )
        n_rows: int = 1 if substeps is None else substeps
        start: int = batch.n_reported
        if start + n_rows > batch.data.shape[0]:
            raise ValueError(
                f"Value for {module_name}.{name} is reported more often than its frequency allows for."
            )
        # one read of all sampled cells and one write of all entries
        batch.data[start : start + n_rows] = value[..., batch.indices]
        batch.n_reported = start + n_rows
        for config in batch.configs:
            config["_var_index"] = batch.n_reported

    def report(
        self,
        module: Module,
        local_variables: dict[str, Any],
        module_name: str,
        variables_to_report: dict[str, Any],
    ) -> None:
        """This method is in every step function to report data to disk.

        Which entries are reported when is worked out once per module
        (_make_report_plan), so that a timestep costs little for entries that are not
        due and for the many entries that sample cells of one variable.

        Args:
            module: The module to report data from.
            local_variables: A dictionary of local variables from the function
                that calls this one.
            module_name: The name of the module.
            variables_to_report: A dictionary of variable names to report for this module, with their configurations.
        """
        if not self.is_activated:
            return None
        if not variables_to_report:
            return None
        if module_name not in self._report_plans:
            self._report_plans[module_name] = self._make_report_plan(
                variables_to_report
            )
        plan: ReportPlan = self._report_plans[module_name]
        for group in plan.groups:
            if not self._is_due(group.frequency):
                continue
            for name, config in group.entries:
                value: Any = self._get_value(
                    module_name, module, local_variables, config["varname"]
                )
                self.process_value(module_name, name, value, config)
            for batch in group.batches:
                self._report_point_samples(module_name, module, local_variables, batch)

    @property
    def is_activated(self) -> bool:
        """Returns whether the reporter is activated.

        Returns:
            True if the reporter is activated, False otherwise.
        """
        return self._is_activated

    @is_activated.setter
    def is_activated(self, value: bool) -> None:
        self._is_activated = value
