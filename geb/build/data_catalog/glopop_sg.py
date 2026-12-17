"""Data adapter for GLOPOP-SG population data."""

import gzip
import os
import struct
import time
import zipfile
import zlib
from collections.abc import Callable
from pathlib import Path
from typing import TypeVar

import numpy as np
import pandas as pd
import rioxarray as rxr
import xarray as xr
from tqdm import tqdm

from geb.workflows.io import HTTP429Error, RemoteFile

from .base import Adapter

ReturnType = TypeVar("ReturnType")

# Fixed part of a ZIP local file header; the name and extra-field lengths are at
# bytes 26-30 (see the ZIP specification, section 4.3.7).
LOCAL_FILE_HEADER_SIGNATURE: bytes = b"PK\x03\x04"
LOCAL_FILE_HEADER_SIZE_BYTES: int = 30


class GLOPOP_SG(Adapter):
    """Adapter for GLOPOP-SG population data.

    The dataset is a single large ZIP archive on Zenodo with two files per GDL region.
    Zenodo rate-limits requests, so instead of letting `zipfile` read each member in
    many small chunks, the byte ranges of all requested members are merged into as
    few HTTP range requests as possible and decompressed locally. Extracted files are
    cached on disk, so each region is downloaded only once.
    """

    # Central-directory metadata for each URL, shared across all instances so
    # the same remote ZIP is only interrogated once per process.
    _zip_index_cache: dict[
        str, tuple[RemoteFile, dict[str, zipfile.ZipInfo], dict[str, int]]
    ] = {}
    _RETRY_429_SLEEP_S: int = 10
    _MAX_RETRY_S: int = 6 * 3600  # give up after 6 hours of 429 responses
    # Members separated by at most this many bytes are downloaded in one request;
    # downloading some unused data is cheaper than being rate-limited.
    _MAX_GAP_BYTES: int = 100 * 1024 * 1024
    # Upper limit of one request, so a failed download does not lose too much.
    _MAX_SPAN_BYTES: int = 4 * 1024 * 1024 * 1024

    def fetch(self, url: str) -> GLOPOP_SG:
        """Fetch data for a specific region.

        Args:
            url: Optional URL to override the default.

        Returns:
            The GLOPOP_SG instance.
        """
        self.url = url
        return self

    def _retry_on_429(self, operation: Callable[[], ReturnType]) -> ReturnType:
        """Run an operation, retrying while the server responds with HTTP 429.

        Args:
            operation: Function without arguments that performs the HTTP request(s).

        Returns:
            The return value of the operation.

        Raises:
            TimeoutError: If HTTP 429 retries exceed the configured time limit.
        """
        retry_start: float = time.monotonic()
        while True:
            try:
                return operation()
            except HTTP429Error:
                waited_s: float = time.monotonic() - retry_start
                if waited_s > self._MAX_RETRY_S:
                    raise TimeoutError(
                        f"HTTP 429 retries exceeded the "
                        f"{self._MAX_RETRY_S / 3600:.0f}-hour limit for {self.url}."
                    )
                # Without this message a rate-limited download looks like a hang.
                self.logger.warning(
                    f"Zenodo rate limit reached (HTTP 429), retrying in "
                    f"{self._RETRY_429_SLEEP_S} s (waiting for {waited_s / 60:.1f} "
                    f"minutes so far)."
                )
                time.sleep(self._RETRY_429_SLEEP_S)

    def _get_zip_index(
        self, url: str
    ) -> tuple[RemoteFile, dict[str, zipfile.ZipInfo], dict[str, int]]:
        """Return the remote file and central-directory info for a remote ZIP, with caching.

        The central directory is fetched at most once per URL per process; all
        subsequent calls return the in-memory cache without any HTTP requests.

        Args:
            url: URL of the remote ZIP archive.

        Returns:
            Tuple of the opened remote file, a mapping of member name to ZipInfo, and a
            mapping of member name to the byte offset where that member's record in the
            archive ends (exclusive).
        """
        if url not in self._zip_index_cache:

            def read_index() -> tuple[
                RemoteFile, dict[str, zipfile.ZipInfo], dict[str, int]
            ]:
                remote_file: RemoteFile = RemoteFile(url, logger=self.logger)
                with zipfile.ZipFile(remote_file, "r") as zip_file:
                    infos: list[zipfile.ZipInfo] = zip_file.infolist()
                    # start_dir is where the central directory begins, which is
                    # also where the record of the last member ends.
                    central_directory_offset: int = zip_file.start_dir

                # A member's record (local header, data and optional data
                # descriptor) runs until the next member's local header starts.
                # Using that boundary avoids having to guess the length of the
                # local extra field, which may differ from the central one.
                sorted_offsets: list[int] = sorted(
                    info.header_offset for info in infos
                ) + [central_directory_offset]
                next_offset: dict[int, int] = dict(
                    zip(sorted_offsets[:-1], sorted_offsets[1:])
                )
                info_by_name: dict[str, zipfile.ZipInfo] = {
                    info.filename: info for info in infos
                }
                end_offset_by_name: dict[str, int] = {
                    info.filename: next_offset[info.header_offset] for info in infos
                }
                return remote_file, info_by_name, end_offset_by_name

            self.logger.info("Reading the file list of the GLOPOP-SG archive...")
            self._zip_index_cache[url] = self._retry_on_429(read_index)
            self.logger.info(
                f"GLOPOP-SG archive contains {len(self._zip_index_cache[url][1])} files."
            )
        return self._zip_index_cache[url]

    @staticmethod
    def _decompress_member(info: zipfile.ZipInfo, record: bytes) -> bytes:
        """Decompress a ZIP member from its raw record bytes.

        Args:
            info: Central-directory info of the member.
            record: Raw bytes of the member, starting at its local file header.

        Returns:
            The uncompressed contents of the member.

        Raises:
            OSError: If the record is not a valid local file header, is truncated, or
                its CRC does not match.
            NotImplementedError: If the member uses a compression method other than
                stored or deflate.
        """
        if record[:4] != LOCAL_FILE_HEADER_SIGNATURE:
            raise OSError(f"Invalid local file header for {info.filename}.")
        name_length, extra_length = struct.unpack("<HH", record[26:30])
        data_start: int = LOCAL_FILE_HEADER_SIZE_BYTES + name_length + extra_length
        # Sizes from the central directory are used because the local header may
        # hold zeros (when a data descriptor follows) or ZIP64 placeholders.
        compressed: bytes = record[data_start : data_start + info.compress_size]
        if len(compressed) != info.compress_size:
            raise OSError(f"Truncated data for {info.filename}.")

        if info.compress_type == zipfile.ZIP_STORED:
            data: bytes = compressed
        elif info.compress_type == zipfile.ZIP_DEFLATED:
            # Negative window bits: raw deflate stream without zlib header.
            data = zlib.decompress(compressed, -zlib.MAX_WBITS)
        else:
            raise NotImplementedError(
                f"Unsupported compression method {info.compress_type} for {info.filename}."
            )

        if zlib.crc32(data) != info.CRC:
            raise OSError(f"CRC mismatch for {info.filename}.")
        return data

    @staticmethod
    def _region_filenames(region: str) -> list[str]:
        """Return the names of the archive members that belong to a GDL region.

        Args:
            region: The GDL region code.

        Returns:
            Names of the grid raster and the synthetic population file.
        """
        return [f"{region}_grid_nr.tif", f"synthpop_{region}_grid.dat.gz"]

    def download(self, regions: list[str]) -> None:
        """Download the files of several GDL regions with as few requests as possible.

        Regions that are already cached on disk are skipped. Call this before looping
        over regions with `read`, so that all regions are fetched together instead of
        with one or two requests each.

        Args:
            regions: GDL region codes.
        """
        unique_regions: list[str] = list(dict.fromkeys(regions))
        missing_filenames: list[str] = [
            filename
            for region in unique_regions
            for filename in self._region_filenames(region)
            if not (self.root / filename).exists()
        ]
        if not missing_filenames:
            self.logger.debug(
                f"All {len(unique_regions)} GLOPOP-SG regions are already cached."
            )
            return

        regions_to_download: list[str] = [
            region
            for region in unique_regions
            if any(
                filename in missing_filenames
                for filename in self._region_filenames(region)
            )
        ]
        self.logger.info(
            f"Downloading GLOPOP-SG data for {len(regions_to_download)} of "
            f"{len(unique_regions)} regions ({len(unique_regions) - len(regions_to_download)} "
            f"already cached in {self.root})."
        )
        self._download_members(missing_filenames, self.url)

    def _download_members(self, filenames: list[str], url: str) -> None:
        """Download members of the remote ZIP and save them in the cache folder.

        Members are grouped into byte spans of the archive that are each downloaded
        with one streamed HTTP range request. Members that are close together share a
        span, even if that means also downloading the unused members in between,
        because each extra request risks being rate-limited by the server.

        Args:
            filenames: Names of the members within the ZIP archive.
            url: URL of the remote ZIP archive.

        Raises:
            FileNotFoundError: If a file is not found in the remote zip.
        """
        remote_file, info_by_name, end_offset_by_name = self._get_zip_index(url)
        for filename in filenames:
            if filename not in info_by_name:
                raise FileNotFoundError(f"{filename} not found in remote zip.")

        members_by_offset: list[zipfile.ZipInfo] = sorted(
            (info_by_name[filename] for filename in set(filenames)),
            key=lambda info: info.header_offset,
        )
        spans: list[list[zipfile.ZipInfo]] = []
        for info in members_by_offset:
            if spans:
                span_start_byte: int = spans[-1][0].header_offset
                gap_bytes: int = (
                    info.header_offset - end_offset_by_name[spans[-1][-1].filename]
                )
                span_size_if_merged_bytes: int = (
                    end_offset_by_name[info.filename] - span_start_byte
                )
                if (
                    gap_bytes <= self._MAX_GAP_BYTES
                    and span_size_if_merged_bytes <= self._MAX_SPAN_BYTES
                ):
                    spans[-1].append(info)
                    continue
            spans.append([info])

        # Report how much extra data is downloaded by merging nearby files, so the
        # trade-off of the gap setting is visible.
        total_download_bytes: int = sum(
            end_offset_by_name[span[-1].filename] - span[0].header_offset
            for span in spans
        )
        needed_bytes: int = sum(
            end_offset_by_name[info.filename] - info.header_offset
            for info in members_by_offset
        )
        self.logger.info(
            f"Downloading {len(members_by_offset)} GLOPOP-SG files in "
            f"{len(spans)} request(s): {total_download_bytes / 1e6:.1f} MB in total, "
            f"of which {(total_download_bytes - needed_bytes) / 1e6:.1f} MB belongs "
            f"to other regions that lie between them in the archive."
        )
        span_path: Path = self.root / "download_span.tmp"
        try:
            for span_index, span in enumerate(spans, start=1):
                span_start: int = span[0].header_offset
                span_end: int = end_offset_by_name[span[-1].filename]
                self.logger.info(
                    f"Request {span_index}/{len(spans)}: {len(span)} files, "
                    f"{(span_end - span_start) / 1e6:.1f} MB "
                    f"({span[0].filename} ... {span[-1].filename})."
                )
                self._retry_on_429(
                    lambda: remote_file.download_range(
                        span_start,
                        span_end,
                        span_path,
                        progress_description=(
                            f"GLOPOP-SG download {span_index}/{len(spans)}"
                        ),
                    )
                )

                with open(span_path, "rb") as span_file:
                    for info in tqdm(
                        span,
                        desc=f"GLOPOP-SG extract {span_index}/{len(spans)}",
                        unit="file",
                    ):
                        span_file.seek(info.header_offset - span_start)
                        record: bytes = span_file.read(
                            end_offset_by_name[info.filename] - info.header_offset
                        )
                        data: bytes = self._decompress_member(info, record)
                        # Write to a temporary file first so an interrupted write
                        # never leaves a partial file that looks like a valid cache
                        # entry.
                        output_path: Path = self.root / info.filename
                        temporary_path: Path = output_path.with_name(
                            output_path.name + ".tmp"
                        )
                        temporary_path.write_bytes(data)
                        os.replace(temporary_path, output_path)
        finally:
            span_path.unlink(missing_ok=True)
        self.logger.info(
            f"Saved {len(members_by_offset)} GLOPOP-SG files to {self.root}."
        )

    def read(self, region: str) -> tuple[pd.DataFrame, xr.DataArray]:
        """Read GLOPOP-SG data for a region.

        Note:
            Downloads the files of the region if they are not cached on disk yet. To
            read many regions, call `download` with all of them first.

        Args:
            region: The GDL region code.

        Returns:
            Tuple of (DataFrame of population, DataArray of grid).
        """
        tif_name, gz_name = self._region_filenames(region)
        self.download([region])

        GLOPOP_grid = rxr.open_rasterio(self.root / tif_name)
        assert isinstance(GLOPOP_grid, xr.DataArray)
        GLOPOP_grid: xr.DataArray = GLOPOP_grid.load()

        with gzip.open(self.root / gz_name, "rb") as f:
            GLOPOP_s = np.frombuffer(f.read(), dtype=np.int32)

        GLOPOP_s_attribute_names: list[str] = [
            "HID",
            "RELATE_HEAD",
            "INCOME",
            "WEALTH",
            "RURAL",
            "AGE",
            "GENDER",
            "EDUC",
            "HHTYPE",
            "HHSIZE_CAT",
            "AGRI_OWNERSHIP",
            "FLOOR",
            "WALL",
            "ROOF",
            "SOURCE",
            "GRID_CELL",
        ]

        n_attr = len(GLOPOP_s_attribute_names)
        total = GLOPOP_s.size
        n_people = total // n_attr

        countries_with_17_columns = ["COD", "IRN", "KWT", "MKD", "THA"]
        # check if string of region contains any of the country codes with 17 columns (SHOULD BE FIXED BY MARIJN IN NEW GLOPOP VERSION)
        if any(code in region for code in countries_with_17_columns):  # 17 columns
            n_columns = 17
            n_people = GLOPOP_s.size // n_columns
            data_reshaped = np.reshape(GLOPOP_s, (n_columns, n_people)).transpose()
            data_reshaped = np.hstack((data_reshaped[:, :-2], data_reshaped[:, -1:]))
            print(region)
            print("17 columns")
        else:  # default to 16 columns
            # reshape data
            data_reshaped = np.reshape(GLOPOP_s, (n_attr, n_people)).transpose()

        df = pd.DataFrame(
            data_reshaped,
            columns=np.array(GLOPOP_s_attribute_names),
        )

        grid_vals = GLOPOP_grid.values
        if grid_vals.ndim == 3:
            grid_vals = grid_vals[0]

        mask = grid_vals > -1
        rows, cols = np.where(mask)
        grid_cells = grid_vals[mask]

        grid_coords = pd.DataFrame(
            {
                "GRID_Y": rows,
                "GRID_X": cols,
                "GRID_CELL": grid_cells,
            }
        )

        grid_coords["coord_Y"] = GLOPOP_grid.y.values[grid_coords["GRID_Y"].values]
        grid_coords["coord_X"] = GLOPOP_grid.x.values[grid_coords["GRID_X"].values]

        df = df.merge(grid_coords, on="GRID_CELL", how="left")

        return df, GLOPOP_grid
