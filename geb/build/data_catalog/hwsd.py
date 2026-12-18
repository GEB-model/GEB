"""Data adapter for the Harmonized World Soil Database v2.0 (HWSD v2)."""

import os
import zipfile
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import rioxarray as rxr
import xarray as xr

from geb.workflows.io import fetch_and_save, get_window

from .base import Adapter

# Drainage classes of FAO (2006), Guidelines for soil description, as coded in HWSD v2.
POORLY_DRAINED_CLASSES: tuple[str, ...] = ("P", "VP")


def get_poorly_drained_share_per_mapping_unit(layers: pd.DataFrame) -> pd.Series:
    """Share of each soil mapping unit covered by poorly or very poorly drained soils.

    A mapping unit of HWSD v2 holds several soils (components), each with its share
    of the unit's area and a drainage class. Each component is listed once per depth
    layer; the drainage class belongs to the soil, so only the top layer (D1) is used.

    Args:
        layers: The HWSD2_LAYERS table with the columns HWSD2_SMU_ID, SHARE (%),
            DRAINAGE and LAYER.

    Returns:
        Share (0-1) of poorly drained soil, indexed by HWSD2_SMU_ID. Units without
        any component with a known drainage class are left out.
    """
    top_layer = layers[layers["LAYER"] == "D1"]
    top_layer = top_layer[top_layer["DRAINAGE"].notna()]
    top_layer = top_layer.assign(
        share=top_layer["SHARE"].astype(np.float64),
        is_poorly_drained=top_layer["DRAINAGE"]
        .astype(str)
        .str.strip()
        .isin(POORLY_DRAINED_CLASSES),
    )
    top_layer = top_layer[top_layer["share"] > 0]
    total_share = top_layer.groupby("HWSD2_SMU_ID")["share"].sum()
    poorly_drained_share = (
        top_layer[top_layer["is_poorly_drained"]].groupby("HWSD2_SMU_ID")["share"].sum()
    )
    return (
        (poorly_drained_share.reindex(total_share.index, fill_value=0.0) / total_share)
        .clip(0.0, 1.0)
        .rename("poorly_drained_share")
    )


class HWSD2(Adapter):
    """Adapter for HWSD v2.0 (FAO and IIASA, 2023).

    The raster (30 arc-seconds) gives the soil mapping unit of each cell; the database
    (MS Access) gives the soils of each unit. On the first fetch both are downloaded,
    and the share of poorly drained soil per unit is stored as a table.
    """

    def fetch(self, url: str) -> HWSD2:
        """Download HWSD v2 and derive the poorly drained share per mapping unit.

        Args:
            url: The base URL of the HWSD v2 files (ending with a slash).

        Returns:
            The adapter instance.
        """
        if self.is_ready:
            return self
        from access_parser import AccessParser

        # Parallel builds share the global cache: take turns and write the table,
        # which marks the data as ready, with an atomic rename as the last step.
        with self.fetch_lock():
            if self.path.exists():
                return self

            self.root.mkdir(parents=True, exist_ok=True)
            for archive in ("HWSD2_RASTER.zip", "HWSD2_DB.zip"):
                download_path: Path = self.root / archive
                fetch_and_save(
                    url=url + archive, file_path=download_path, logger=self.logger
                )
                with zipfile.ZipFile(file=download_path, mode="r") as zip_ref:
                    zip_ref.extractall(self.root)
                download_path.unlink()
            table = AccessParser(str(self.root / "HWSD2.mdb")).parse_table(
                "HWSD2_LAYERS"
            )
            layers = pd.DataFrame(
                {
                    column: table[column]
                    for column in ("HWSD2_SMU_ID", "SHARE", "DRAINAGE", "LAYER")
                }
            )
            temporary_path: Path = self.path.with_name(
                f".{self.path.name}.{os.getpid()}.tmp"
            )
            get_poorly_drained_share_per_mapping_unit(layers).to_frame().to_parquet(
                temporary_path
            )
            os.replace(temporary_path, self.path)
            (self.root / "HWSD2.mdb").unlink()
        return self

    @property
    def path(self) -> Path:
        """Path to the table of the poorly drained share per mapping unit.

        Returns:
            The path of the parquet file.
        """
        return self.root / "poorly_drained_share.parquet"

    def read(
        self, bounds: tuple[float, float, float, float], **kwargs: Any
    ) -> xr.DataArray:
        """Read the share of poorly drained soil within geographic bounds.

        Args:
            bounds: (xmin, ymin, xmax, ymax) in degrees (EPSG:4326).
            **kwargs: Unused.

        Returns:
            Share (0-1) of poorly or very poorly drained soil per cell (EPSG:4326,
            30 arc-seconds); NaN where HWSD v2 has no soil (water, ice, no data).
        """
        mapping_units = rxr.open_rasterio(self.root / "HWSD2.bil")
        assert isinstance(mapping_units, xr.DataArray)
        mapping_units = mapping_units.sel(band=1)
        mapping_units = mapping_units.isel(
            get_window(x=mapping_units.x, y=mapping_units.y, bounds=bounds, buffer=2)
        ).compute()
        unit_ids: np.ndarray = mapping_units.values.astype(np.int64)
        share_per_unit: pd.Series = pd.read_parquet(self.path)["poorly_drained_share"]
        known_unit_ids: np.ndarray = share_per_unit.index.to_numpy(dtype=np.int64)
        lookup = np.full(
            max(int(unit_ids.max()), int(known_unit_ids.max())) + 1,
            np.nan,
            dtype=np.float32,
        )
        lookup[known_unit_ids] = share_per_unit.to_numpy(dtype=np.float32)
        nodata = mapping_units.rio.nodata
        poorly_drained_share: np.ndarray = lookup[unit_ids]
        if nodata is not None:
            poorly_drained_share[unit_ids == int(nodata)] = np.nan
        da = xr.DataArray(
            poorly_drained_share,
            coords={"y": mapping_units.y, "x": mapping_units.x},
            dims=("y", "x"),
            name="poorly_drained_share",
        )
        da = da.rio.write_crs("EPSG:4326")
        da.attrs["_FillValue"] = np.nan
        return da
