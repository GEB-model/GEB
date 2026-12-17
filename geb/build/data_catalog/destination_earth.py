"""Data adapter for obtaining ERA5 data from the Destination Earth."""

import asyncio
import base64
import logging
import os
import time
from datetime import datetime, timedelta
from typing import Any

import aiohttp
import numpy as np
import pandas as pd
import xarray as xr
import zarr.storage
from aiohttp_retry import ExponentialRetry, RetryClient
from fsspec.asyn import AsyncFileSystem
from fsspec.implementations.http import HTTPFileSystem

from geb.workflows.raster import convert_nodata

from .base import Adapter

N_CONNECTION_ATTEMPTS = 5
RETRY_DELAY_SECONDS = 5


class DestinationEarthFileSystem(HTTPFileSystem):
    """HTTP filesystem with automatic retry logic for chunk reads.

    Network connections to Destination Earth can drop mid-stream when downloading
    large compressed chunks, causing aiohttp.ClientPayloadError or related transient
    connection errors. This filesystem retries _cat_file with exponential backoff.
    """

    def __init__(
        self,
        *args: Any,
        logger: logging.Logger,
        **kwargs: Any,
    ) -> None:
        """Initialize the DestinationEarthFileSystem.

        Args:
            *args: Positional arguments passed to HTTPFileSystem.
            logger: Logger instance to use for logging chunk retries and errors.
            **kwargs: Keyword arguments passed to HTTPFileSystem.
        """
        super().__init__(*args, **kwargs)
        self.logger: logging.Logger = logger

    async def _cat_file(
        self,
        url: str,
        start: int | None = None,
        end: int | None = None,
        **kwargs: Any,
    ) -> bytes:
        """Read the contents of a file or byte range with retries for transient errors.

        Args:
            url: The URL or path to read.
            start: Start byte index (inclusive), or None to read from beginning.
            end: End byte index (exclusive), or None to read until end.
            **kwargs: Additional keyword arguments passed to the underlying HTTP request.

        Returns:
            The requested bytes content.

        Raises:
            FileNotFoundError: If the file does not exist in the store. This is raised
                immediately, without retries, so that zarr can treat the chunk as missing.
            aiohttp.ClientError: If maximum retry attempts are exhausted due to client/protocol errors.
            asyncio.TimeoutError: If maximum retry attempts are exhausted due to timeouts.
            ConnectionResetError: If maximum retry attempts are exhausted due to connection resets.
            OSError: If maximum retry attempts are exhausted due to OS/network errors.
        """
        for attempt in range(N_CONNECTION_ATTEMPTS):
            try:
                return await super()._cat_file(url, start=start, end=end, **kwargs)
            except FileNotFoundError:
                # A chunk that is not in the store is not a transient error. Chunks
                # without any data (for example ERA5-Land chunks that are entirely
                # sea) are not written, and zarr fills them with the fill value
                # when the store reports them as missing. Retrying only costs time.
                raise
            except (
                aiohttp.ClientError,
                asyncio.TimeoutError,
                ConnectionResetError,
                OSError,
            ) as error:
                if attempt == N_CONNECTION_ATTEMPTS - 1:
                    self.logger.error(
                        "Failed reading chunk from %s (bytes %s-%s) after %d attempts: %s",
                        url,
                        start,
                        end,
                        N_CONNECTION_ATTEMPTS,
                        error,
                    )
                    raise
                retry_delay_seconds: float = RETRY_DELAY_SECONDS * (2**attempt)
                self.logger.warning(
                    "Transient error reading chunk from %s (bytes %s-%s): %s. "
                    "Retrying in %.1fs (attempt %d/%d)...",
                    url,
                    start,
                    end,
                    error,
                    retry_delay_seconds,
                    attempt + 1,
                    N_CONNECTION_ATTEMPTS,
                )
                await asyncio.sleep(retry_delay_seconds)
        return b""


async def get_retry_client(**kwargs: Any) -> RetryClient:
    """Create a RetryClient with exponential backoff for handling transient errors.

    Args:
        **kwargs: Additional keyword arguments to pass to the RetryClient constructor.

    Returns:
        An instance of RetryClient configured with exponential backoff.
    """
    retry_options = ExponentialRetry(
        attempts=100,
        start_timeout=10,
        max_timeout=3600,
        factor=2,
        retry_all_server_errors=True,
        exceptions={
            aiohttp.ClientError,
            asyncio.TimeoutError,
            ConnectionResetError,
            OSError,
        },
    )
    return RetryClient(retry_options=retry_options, **kwargs)


class DestinationEarth(Adapter):
    """Data adapter for obtaining ERA5 data from the Destination Earth."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the ERA5 data adapter."""
        super().__init__(*args, **kwargs)

    def get_authentication_header(self) -> dict[str, str]:
        """Generate the authentication header for Destination Earth access.

        Returns:
            A dictionary containing the Authorization header for HTTP requests.

        Raises:
            ValueError: If the DESTINATION_EARTH_KEY environment variable is not set.
        """
        DESTINATION_EARTH_KEY: str | None = os.getenv(key="DESTINATION_EARTH_KEY")
        if DESTINATION_EARTH_KEY is None:
            print("ERROR: DESTINATION_EARTH_KEY environment variable is not set.")
            print(
                "Please set your API KEY in your .env file or export it in your shell."
            )
            raise ValueError("DESTINATION_EARTH_KEY environment variable is not set.")

        auth_string: str = f"edh:{DESTINATION_EARTH_KEY}"
        # Base64 encode the "username:password" string (edh:<PAT>)
        encoded_auth: str = base64.b64encode(auth_string.encode("utf-8")).decode(
            "utf-8"
        )

        auth_headers: dict[str, str] = {"Authorization": f"Basic {encoded_auth}"}
        return auth_headers

    def fetch(self, url: None) -> DestinationEarth:
        """Set the URL for the Destination Earth data source.

        Args:
            url: The URL of the Destination Earth data source.
                Must be None, because there are multiple URLs that can be used to access the data, and the correct one is determined automatically.

        Returns:
            The current instance of the DestinationEarth adapter.

        Raises:
            ValueError: If the DESTINATION_EARTH_KEY environment variable is not set or has an invalid format.
        """
        assert url is None, (
            "URL must be None for Destination Earth, as it is determined automatically."
        )

        DESTINATION_EARTH_KEY: str | None = os.getenv(key="DESTINATION_EARTH_KEY")
        if DESTINATION_EARTH_KEY is None:
            print("ERROR: DESTINATION_EARTH_KEY environment variable is not set.")
            print(
                "Please set your API KEY in your .env file or export it in your shell."
            )
            raise ValueError("DESTINATION_EARTH_KEY environment variable is not set.")

        if DESTINATION_EARTH_KEY.startswith("edh_pat_"):
            self.url = "https://data.earthdatahub.destine.eu/era5/reanalysis-era5-land-no-antartica-v0.zarr"
        elif DESTINATION_EARTH_KEY.startswith("edh_key_"):
            self.url = "https://api.earthdatahub.destine.eu/era5/reanalysis-era5-land-no-antartica-v0.zarr"
        else:
            raise ValueError(
                "Invalid DESTINATION_EARTH_KEY format. It should start with 'edh_pat_' for Personal Access Tokens or 'edh_key_' for API keys."
            )

        return self

    def connect_API(
        self,
        variable: str,
        start_date: datetime,
        end_date: datetime,
        bounds: tuple[float, float, float, float],
    ) -> xr.DataArray:
        """Download ERA5 data for a specific variable and time period.

        Args:
            variable: Short name of the variable to download (e.g., "t2m"). Codes can be found here: https://codes.ecmwf.int/grib/param-db/
            start_date: start date of the time period to download
            end_date: end date of the time period to download
            bounds:  bounding box in the format (min_lon, min_lat, max_lon, max_lat)

        Returns:
            Downloaded ERA5 data as an xarray DataArray.

        Raises:
            ConnectionError: If unable to connect to the Destination Earth API after multiple attempts.
        """
        for attempt in range(N_CONNECTION_ATTEMPTS):
            try:
                fs: AsyncFileSystem = DestinationEarthFileSystem(
                    headers=self.get_authentication_header(),
                    get_client=get_retry_client,
                    asynchronous=True,
                    client_kwargs={
                        "trust_env": True,
                        "raise_for_status": False,  # Let RetryClient and fsspec handle status codes
                    },
                    timeout=600,
                    logger=self.logger,
                )
                store = zarr.storage.FsspecStore(path=self.url, fs=fs)

                ds: xr.Dataset = xr.open_dataset(
                    filename_or_obj=store,  # ty:ignore[invalid-argument-type]
                    chunks={},
                    engine="zarr",
                    zarr_format=2,
                    consolidated=True,
                )
                break

            except (aiohttp.ClientResponseError, aiohttp.ClientPayloadError) as e:
                self.logger.warning(
                    f"Error connecting to Destination Earth API: {e}. Retrying ({attempt + 1}/{N_CONNECTION_ATTEMPTS})..."
                )
                time.sleep(RETRY_DELAY_SECONDS * (2**attempt))
        else:
            raise ConnectionError(
                f"Failed to connect to Destination Earth API after {N_CONNECTION_ATTEMPTS} attempts."
            )

        da: xr.DataArray = ds[variable]
        da: xr.DataArray = da.rename(
            {"valid_time": "time", "latitude": "y", "longitude": "x"}
        ).drop_vars(["number", "surface", "depthBelowLandLayer"], errors="ignore")

        buffer: float = 0.5
        buffered_bounds: tuple[float, float, float, float] = (
            bounds[0] - buffer,
            bounds[1] - buffer,
            bounds[2] + buffer,
            bounds[3] + buffer,
        )

        # Check if region crosses the meridian (longitude=0)
        # use a slightly larger slice. The resolution is 0.1 degrees, so buffer degrees is a bit more than that (to be sure)
        if buffered_bounds[0] < 0 and buffered_bounds[2] > 0:
            # Need to handle the split across the meridian
            # Get western hemisphere part (longitude < 0)
            west_da: xr.DataArray = da.sel(
                time=slice(pd.Timestamp(start_date), pd.Timestamp(end_date)),
                y=slice(buffered_bounds[3], buffered_bounds[1]),
                x=slice(((buffered_bounds[0]) + 360) % 360, 360),
            )
            # Get eastern hemisphere part (longitude > 0)
            east_da: xr.DataArray = da.sel(
                time=slice(pd.Timestamp(start_date), pd.Timestamp(end_date)),
                y=slice(buffered_bounds[3], buffered_bounds[1]),
                x=slice(0, ((buffered_bounds[2]) + 360) % 360),
            )
            # Combine the two parts
            da: xr.DataArray = xr.concat([west_da, east_da], dim="x")
        else:
            # Regular case - doesn't cross meridian
            da: xr.DataArray = da.sel(
                time=slice(pd.Timestamp(start_date), pd.Timestamp(end_date)),
                y=slice(buffered_bounds[3], buffered_bounds[1]),
                x=slice(
                    ((buffered_bounds[0]) + 360) % 360,
                    ((buffered_bounds[2]) + 360) % 360,
                ),
            )

        da = da.chunk({"y": -1, "x": -1})

        # Reorder x to be between -180 and 180 degrees
        da: xr.DataArray = da.assign_coords(x=((da.x + 180) % 360 - 180))

        assert da.x.size > 0 and da.y.size > 0, (
            "No data found for the specified bounds."
        )

        da.attrs["_FillValue"] = da.attrs["GRIB_missingValue"]
        da: xr.DataArray = convert_nodata(da, np.nan)

        return da

    def read(
        self,
        variable: str,
        start_date: datetime,
        end_date: datetime,
        bounds: tuple[float, float, float, float],
    ) -> xr.DataArray:
        """Process ERA5 data for a given variable and time period.

        Downloads the data from the Climate Data Store (CDS) if not already available,
        processes it to ensure it is in the correct format, and applies de-accumulation
        for accumulated variables and interpolation of missing values.

        Args:
            variable: short name of the variable to process (e.g., "t2m"). Codes can be found here: https://codes.ecmwf.int/grib/param-db/
            start_date: start date of the time period to process
            end_date: end date of the time period to process
            bounds:  bounding box in the format (min_lon, min_lat, max_lon, max_lat)

        Raises:
            NotImplementedError: If the step type of the data is not "accum" or "instant".

        Returns:
            xr.DataArray: Processed ERA5 data as an xarray DataArray.
        """
        da: xr.DataArray = self.connect_API(
            variable, start_date - timedelta(hours=1), end_date, bounds
        )
        # assert that time is monotonically increasing with a constant step size
        assert (
            da.time.diff("time").astype(np.int64)
            == (da.time[1] - da.time[0]).astype(np.int64)
        ).all(), "time is not monotonically increasing with a constant step size"
        if da.attrs["GRIB_stepType"] == "accum":
            da: xr.DataArray = xr.where(
                da.isel(time=slice(1, None)).time.dt.hour == 1,
                da.isel(time=slice(1, None)),
                da.diff(dim="time", n=1),
            )

        elif da.attrs["GRIB_stepType"] == "instant":
            da = da.isel(time=slice(1, None))
        else:
            raise NotImplementedError

        assert da.time.dt.hour.min().item() == 0, "time does not start at hour 0"

        da: xr.DataArray = da.rio.write_crs(4326)

        return da
