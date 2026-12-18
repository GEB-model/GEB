"""Data adapter for SWORD data."""

import os
import sqlite3
import tempfile
import zipfile
from pathlib import Path
from typing import Any

import geopandas as gpd
import pandas as pd

from geb.workflows.io import fetch_and_save

from .base import Adapter

FILES: list[str] = []


class Sword(Adapter):
    """The SWORD adapter for downloading and processing SWORD data."""

    def __init__(self, *args: Any, version: str, **kwargs: Any) -> None:
        """Initialize the SWORD adapter.

        Args:
            *args: Positional arguments to pass to the Adapter constructor.
            version: SWORD version as it appears in the file names (e.g. "v16").
            **kwargs: Keyword arguments to pass to the Adapter constructor.
        """
        super().__init__(*args, **kwargs)
        self.version: str = version

    def fetch(self, url: str) -> Adapter:
        """Process SWORD zip file to extract and convert to a single indexed GeoPackage.

        Notes:
            Parallel builds that share the global cache take turns through a file
            lock, and all intermediate files are private to the process that holds
            it. The final file is written next to its destination and then renamed,
            so other processes never see a partially written file.

        Args:
            url: The URL to download the SWORD zip file from.

        Returns:
            The adapter instance with the processed GeoPackage file.
        """
        if self.is_ready:
            return self
        with self.fetch_lock():
            # Another process may have finished the data while we waited.
            if self.path.exists():
                return self
            with tempfile.TemporaryDirectory(
                dir=self.root, prefix=".sword-"
            ) as work_folder_name:
                work_folder: Path = Path(work_folder_name)
                download_path: Path = work_folder / url.split(sep="/")[-1]
                fetch_and_save(url=url, file_path=download_path, logger=self.logger)

                uncompressed_folder: Path = work_folder / "extracted"
                with zipfile.ZipFile(file=download_path, mode="r") as zip_ref:
                    zip_ref.extractall(uncompressed_folder)
                download_path.unlink()  # free disk space before merging

                gdfs: list[gpd.GeoDataFrame] = []
                for continent in ("sa", "na", "oc", "eu", "af", "as"):
                    reaches: Path = (
                        uncompressed_folder
                        / "gpkg"
                        / f"{continent}_sword_reaches_{self.version}.gpkg"
                    )
                    gdfs.append(gpd.read_file(reaches))

                SWORD = pd.concat(gdfs, ignore_index=True)
                # On the same file system as the destination, so the rename below is atomic.
                temporary_path: Path = work_folder / "sword.gpkg"
                SWORD.to_file(temporary_path)

                # Create an index on the reach ID for fast lookups.
                connection: sqlite3.Connection = sqlite3.connect(temporary_path)
                connection.execute(
                    "CREATE INDEX IF NOT EXISTS idx_reach_id ON sword (reach_id);"
                )
                connection.commit()
                connection.close()

                os.replace(temporary_path, self.path)

        return self
