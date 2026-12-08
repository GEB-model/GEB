"""Tests for the methods behind the `geb data-catalog` command."""

import logging
from pathlib import Path
from typing import Any

import pytest

from geb.build.data_catalog import DataCatalog
from geb.build.data_catalog.base import Adapter


class FileAdapter(Adapter):
    """Adapter that writes one file of 10 bytes."""

    def fetch(self, url: str | None = None) -> Adapter:
        """Write the data file.

        Args:
            url: Ignored.

        Returns:
            The Adapter instance.
        """
        self.path.write_bytes(b"0123456789")
        return self


class FolderAdapter(Adapter):
    """Adapter that writes a folder dataset (like zarr) with two files of 100 bytes."""

    def fetch(self, url: str | None = None) -> Adapter:
        """Write the data folder.

        Args:
            url: Ignored.

        Returns:
            The Adapter instance.
        """
        self.path.mkdir()
        (self.path / "a").write_bytes(b"x" * 100)
        (self.path / "b").write_bytes(b"x" * 100)
        return self


class RegionAdapter(Adapter):
    """Adapter whose fetch needs region-specific bounds."""

    def fetch(
        self, bounds: tuple[float, float, float, float], url: str | None = None
    ) -> Adapter:
        """Fail if called: these entries must be skipped by fetch_global.

        Args:
            bounds: Bounds of the region.
            url: Ignored.

        Raises:
            AssertionError: Always.
        """
        raise AssertionError("fetch_global must skip region-specific entries")


@pytest.fixture
def catalog(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> DataCatalog:
    """Create a data catalog with a file, a folder and a region-specific entry.

    Two entries share a folder to check that their data is counted once.

    Args:
        tmp_path: Temporary directory used as global cache.
        monkeypatch: Pytest monkeypatch fixture.

    Returns:
        The data catalog.
    """
    monkeypatch.setenv("GEB_DATA_ROOT", str(tmp_path))
    data_catalog = DataCatalog(logger=logging.getLogger("test"))
    entries: dict[str, Any] = {
        "file": {
            "adapter": FileAdapter(
                folder="file", local_version=1, filename="data.bin", cache="global"
            ),
            "url": None,
            "source": {"name": "File dataset", "license": "CC BY 4.0"},
        },
        "folder": {
            "adapter": FolderAdapter(
                folder="folder", local_version=1, filename="data.zarr", cache="global"
            ),
            "url": None,
            "source": {"name": "Folder dataset", "license": "CC0"},
        },
        "folder_same_source": {
            "adapter": FileAdapter(
                folder="folder", local_version=1, filename="extra.bin", cache="global"
            ),
            "url": None,
            "source": {"name": "Folder dataset", "license": "CC0"},
        },
        "region": {
            "adapter": RegionAdapter(
                folder="region", local_version=1, filename="data.bin", cache="global"
            ),
            "url": None,
            "source": {"name": "Region dataset", "license": "ODbL 1.0"},
        },
    }
    monkeypatch.setattr(data_catalog, "catalog", entries)
    return data_catalog


def test_fetch_global_and_size(
    catalog: DataCatalog, capsys: pytest.CaptureFixture[str]
) -> None:
    """Fetch skips region-specific entries, and size counts folder contents once.

    Args:
        catalog: The data catalog fixture.
        capsys: Pytest fixture to capture printed output.
    """
    assert catalog.size(format=None) == 0
    catalog.fetch_global()
    assert "Skipped entries" in capsys.readouterr().out
    # 10 (file) + 200 (folder dataset) + 10 (extra file in the shared folder)
    assert catalog.size(format=None) == 220
    assert catalog.size(name="folder", format=None) == 210
    assert catalog.size(format="KB") == f"{220 / 1024:.2f} KB"
    with pytest.raises(ValueError):
        catalog.size(format="PB")


def test_size_does_not_create_folders(catalog: DataCatalog, tmp_path: Path) -> None:
    """Size must not create empty dataset folders in the cache.

    Args:
        catalog: The data catalog fixture.
        tmp_path: Temporary directory used as global cache.
    """
    catalog.size()
    assert list(tmp_path.iterdir()) == []


def test_print_licenses(
    catalog: DataCatalog, capsys: pytest.CaptureFixture[str]
) -> None:
    """Datasets with the same name and licence are printed once.

    Args:
        catalog: The data catalog fixture.
        capsys: Pytest fixture to capture printed output.
    """
    catalog.print_licenses()
    lines = capsys.readouterr().out.splitlines()
    assert len(lines) == 2 + 3
    assert sum("Folder dataset" in line for line in lines) == 1
