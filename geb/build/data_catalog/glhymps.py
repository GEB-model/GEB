"""Data adapter for GLHYMPS 1.0 (GLobal HYdrogeology MaPS of permeability and porosity)."""

import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
from shapely.geometry import box

from geb.workflows.io import fetch_and_save

from .base import Adapter

# The geodatabase stores log10 permeability (m2) as a float, not x 100 as the readme of
# the shapefile version says.
PERMEABILITY_COLUMN: str = "Permeability_no_permafrost"


class GLHYMPS(Adapter):
    """Adapter for GLHYMPS 1.0 (Gleeson et al., 2014).

    The permeability of the rock and unconsolidated sediment of the upper 100 m or so,
    mapped from the lithology of GLiM in polygons (cylindrical equal-area projection, ESRI:54034). The zip
    file is downloaded once and its geodatabase is read per model region.
    """

    def fetch(self, url: str) -> GLHYMPS:
        """Download and extract the GLHYMPS geodatabase if not already present.

        Args:
            url: The URL of the GLHYMPS zip file.

        Returns:
            The adapter instance.
        """
        if not self.is_ready:
            download_path: Path = self.root / "GLHYMPS.zip"
            fetch_and_save(url=url, file_path=download_path, logger=self.logger)
            with zipfile.ZipFile(file=download_path, mode="r") as zip_ref:
                zip_ref.extractall(self.root)
            download_path.unlink()
        return self

    @property
    def path(self) -> Path:
        """Path to the geodatabase (a folder).

        Returns:
            The path of GLHYMPS.gdb.
        """
        return self.root / "GLHYMPS" / "GLHYMPS.gdb"

    def read(
        self, bounds: tuple[float, float, float, float], **kwargs: Any
    ) -> gpd.GeoDataFrame:
        """Read the GLHYMPS polygons within geographic bounds.

        Args:
            bounds: (xmin, ymin, xmax, ymax) in degrees (EPSG:4326).
            **kwargs: Unused.

        Returns:
            Polygons in EPSG:4326 with the column log10_permeability_m2 (without
            permafrost).
        """
        native_bounds = (
            gpd.GeoSeries([box(*bounds)], crs="EPSG:4326")
            .to_crs("ESRI:54034")
            .total_bounds
        )
        polygons: gpd.GeoDataFrame = gpd.read_file(
            self.path, bbox=tuple(native_bounds), columns=[PERMEABILITY_COLUMN]
        )
        polygons = polygons.rename(
            columns={PERMEABILITY_COLUMN: "log10_permeability_m2"}
        ).to_crs("EPSG:4326")
        return polygons
