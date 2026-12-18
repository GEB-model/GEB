"""Data adapter for the Köppen-Geiger climate classification of Beck et al. (2018)."""

import os
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import rioxarray  # noqa: F401
import xarray as xr

from geb.workflows.io import fetch_and_save

from .base import Adapter

# Present-day (1980-2016) map at 0.0083 degrees (about 1 km)
PRESENT_MAP: str = "Beck_KG_V1_present_0p0083.tif"


class KoppenGeiger(Adapter):
    """Adapter for the present-day Köppen-Geiger map of Beck et al. (2018).

    Classes 1-30 as in the legend of the dataset: 1-3 tropical (A), 4-7 arid (B),
    8-16 temperate (C), 17-28 cold (D), 29-30 polar (E); 0 is water or no data.
    The zip file is downloaded once and the present-day map is kept.
    """

    def fetch(self, url: str) -> KoppenGeiger:
        """Download the zip file and extract the present-day map if not already present.

        Args:
            url: The URL of the zip file.

        Returns:
            The adapter instance.
        """
        if self.is_ready:
            return self
        # Parallel builds share the global cache: take turns, work in a private
        # folder and publish the map with an atomic rename.
        with self.fetch_lock():
            if self.path.exists():
                return self
            with tempfile.TemporaryDirectory(
                dir=self.root, prefix=".koppen-geiger-"
            ) as work_folder_name:
                work_folder: Path = Path(work_folder_name)
                download_path: Path = work_folder / "Beck_KG_V1.zip"
                fetch_and_save(url=url, file_path=download_path, logger=self.logger)
                with zipfile.ZipFile(file=download_path, mode="r") as zip_ref:
                    zip_ref.extract(PRESENT_MAP, work_folder)
                os.replace(work_folder / PRESENT_MAP, self.path)
        return self

    def read(
        self, bounds: tuple[float, float, float, float], **kwargs: Any
    ) -> xr.DataArray:
        """Read the classes within geographic bounds.

        Args:
            bounds: (xmin, ymin, xmax, ymax) in degrees (EPSG:4326).
            **kwargs: Unused.

        Returns:
            Köppen-Geiger class per pixel (0 = water or no data), EPSG:4326.
        """
        classes: xr.DataArray = xr.open_dataarray(self.path, engine="rasterio")
        classes = classes.squeeze("band", drop=True)
        return classes.rio.clip_box(*bounds).load()
