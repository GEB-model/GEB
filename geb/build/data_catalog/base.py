"""Base class for data adapters in the GEB data catalog."""

import fcntl
import logging
import os
from collections.abc import Generator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd
import xarray as xr
import yaml

from geb.workflows.geometry import read_parquet_with_geom
from geb.workflows.io import read_zarr


class Adapter:
    """Base class for data adapters in the GEB data catalog."""

    def __init__(
        self,
        folder: Path | str | None = None,
        filename: Path | str | None = None,
        local_version: int | None = None,
        cache: str | None = None,
    ) -> None:
        """Initialize the data adapter.

        Each adapter manages a specific dataset, handling its download, processing, and storage.

        Either all or none of folder, filename, local_version, and cache must be provided.

        The cache directory is determined by the GEB_DATA_ROOT environment variable,
        or defaults to ~/.geb_cache if the variable is not set.

        Args:
            folder: The subfolder within the cache directory for this dataset.
            filename: The filename for the processed dataset.
            local_version: The local version number of the dataset.
            cache: Either 'global' or 'local'. 'global' uses the GEB_DATA_ROOT or ~/.geb_cache,
                   'local' uses a local cache directory within the model directory.

        Raises:
            ValueError: If only some of folder, filename, local_version, and cache are provided
                        instead of all or none.
        """
        if (
            folder is None or filename is None or local_version is None or cache is None
        ) and (
            folder is not None
            or filename is not None
            or local_version is not None
            or cache is not None
        ):
            raise ValueError(
                "Either all of folder, filename, local_version, and cache must be provided, or none."
            )

        self.folder = folder
        self.local_version = local_version
        self.filename = filename
        self.cache = cache

    @property
    def path(self) -> Path:
        """Local path to the processed data file.

        Returns:
            The full path to the processed data file.

        Raises:
            ValueError: If the root directory is not set.
            ValueError: If the filename is not set.
        """
        if self.root is None:
            raise ValueError("Root directory is not set; cannot determine data path.")
        if self.filename is None:
            raise ValueError("Filename is not set; cannot determine data path.")
        return self.root / self.filename

    @property
    def root_path(self) -> Path:
        """Root directory for the dataset, without creating it.

        Use the GEB_DATA_ROOT environment variable if set, otherwise defaults to ~/.geb_cache.

        Returns:
            The root directory path for the dataset.

        Raises:
            ValueError: If the root directory cannot be determined.
            ValueError: If the cache attribute is not 'global' or 'local'.
        """
        if self.folder is None or self.local_version is None or self.cache is None:
            raise ValueError("Root directory is not set; cannot determine data root.")
        if self.cache == "global":
            geb_data_root: str | None = os.getenv(key="GEB_DATA_ROOT", default=None)
            if geb_data_root:
                catalog_root: Path = Path(geb_data_root)
            else:
                catalog_root: Path = Path.home() / ".geb_cache"
            return catalog_root / self.folder / f"v{self.local_version}"
        elif self.cache == "local":
            return Path("cache") / self.folder / f"v{self.local_version}"
        else:
            raise ValueError("Cache must be either 'global' or 'local'")

    @property
    def root(self) -> Path:
        """Root directory for the dataset.

        If the directory does not exist, it will be created.

        Returns:
            The root directory path for the dataset.
        """
        root: Path = self.root_path
        root.mkdir(parents=True, exist_ok=True)
        return root

    @property
    def is_ready(self) -> bool:
        """Check if the data is already downloaded and processed.

        Returns:
            True if the data file exists, False otherwise.
        """
        is_ready = self.path.exists()
        if not is_ready:
            print(
                f"Data not found at {self.path}, downloading and/or processing may take a while..."
            )
        return is_ready

    @contextmanager
    def fetch_lock(self) -> Generator[None, None, None]:
        """Hold an exclusive lock on this dataset while it is downloaded and processed.

        Notes:
            Several builds (for example parallel Slurm jobs of different regions)
            can share one global cache. Without a lock, they download and extract
            the same archive into the same folder at the same time and read each
            other's partial files. The lock is a POSIX record lock (fcntl), which
            also holds across the nodes of a cluster file system such as GPFS.
            Callers must check again whether the data is ready after taking the
            lock, because another process may have finished it in the meantime.

        Yields:
            None, while the lock is held.
        """
        lock_path: Path = self.root / ".fetch.lock"
        with open(lock_path, "a") as lock_file:
            fcntl.lockf(lock_file, fcntl.LOCK_EX)
            try:
                yield
            finally:
                fcntl.lockf(lock_file, fcntl.LOCK_UN)

    def fetch(self, *args: Any, **kwargs: Any) -> Adapter:
        """Process the data after downloading.

        Args:
            *args: Additional positional arguments for data processing.
            **kwargs: Additional keyword arguments for data processing.

        Returns:
            The Adapter instance.
        """
        return self

    def read(self, *args: Any, **kwargs: Any) -> Any:
        """Read the processed data from storage.

        Detects the file format based on the file extension and uses the appropriate reader.

        Args:
            *args: Additional positional arguments to pass to the reader function.
            **kwargs: Additional keyword arguments to pass to the reader function.

        Returns:
            The processed data as an xarray DataArray or GeoDataFrame.

        Raises:
            ValueError: If the file format is unsupported.

        """
        if self.path.suffix == ".zarr":
            return read_zarr(self.path)
        elif self.path.suffix == ".nc":
            return xr.open_dataarray(self.path, **kwargs)
        elif self.path.suffix in (".tif", ".asc"):
            return xr.open_dataarray(self.path, **kwargs)
        elif self.path.suffix == ".yml" or self.path.suffix == ".yaml":
            with open(self.path, "r") as file:
                return yaml.safe_load(file)
        elif self.path.suffix == ".parquet":
            if "columns" in kwargs and "geometry" not in kwargs["columns"]:
                return pd.read_parquet(path=self.path, **kwargs)
            else:
                return read_parquet_with_geom(path=self.path, **kwargs)
        elif self.path.suffix == ".gpkg":
            return gpd.read_file(self.path, **kwargs)
        elif self.path.suffix == ".vrt":
            return xr.open_dataarray(self.path, **kwargs)
        elif self.path.suffix == ".csv":
            return pd.read_csv(self.path, **kwargs)
        elif self.path.suffix == ".xlsx":
            return pd.read_excel(self.path, **kwargs)
        elif self.path.suffix == ".pkl":
            return pd.read_pickle(self.path, **kwargs)
        else:
            raise ValueError("Unsupported file format for reading data.")

    @property
    def logger(self) -> logging.Logger:
        """Get the logger for the adapter.

        Returns:
            The logging.Logger instance assigned to this adapter.

        Raises:
            ValueError: If the logger has not been set on the adapter.
        """
        if not hasattr(self, "_logger") or self._logger is None:
            raise ValueError(
                f"Logger is not set on {self.__class__.__name__}. "
                "Ensure the adapter is accessed through DataCatalog or that adapter.logger has been explicitly assigned."
            )
        return self._logger

    @logger.setter
    def logger(self, logger: logging.Logger) -> None:
        """Set the logger for the adapter.

        Args:
            logger: A logging.Logger instance to be used by the adapter.

        Raises:
            TypeError: If the provided logger is not an instance of logging.Logger.
        """
        if not isinstance(logger, logging.Logger):
            raise TypeError(
                f"Expected an instance of logging.Logger, but got {type(logger).__name__}."
            )
        self._logger: logging.Logger = logger
