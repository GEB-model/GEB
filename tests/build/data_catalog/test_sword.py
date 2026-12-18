"""Tests for the SWORD adapter and the fetch lock shared by data adapters."""

import logging
import multiprocessing
import os
import shutil
import sqlite3
import time
import zipfile
from pathlib import Path

import geopandas as gpd
import pytest
from shapely.geometry import LineString

from geb.build.data_catalog import sword as sword_module
from geb.build.data_catalog.base import Adapter
from geb.build.data_catalog.sword import Sword

CONTINENTS: tuple[str, ...] = ("sa", "na", "oc", "eu", "af", "as")
VERSION: str = "v17b"


def make_sword_zip(zip_path: Path) -> None:
    """Write a small SWORD-like zip with one reach per continent.

    Args:
        zip_path: Path of the zip file to create.
    """
    work_folder: Path = zip_path.parent / "zip_contents"
    work_folder.mkdir()
    with zipfile.ZipFile(zip_path, mode="w") as zip_ref:
        for index, continent in enumerate(CONTINENTS):
            reaches: gpd.GeoDataFrame = gpd.GeoDataFrame(
                {"reach_id": [index + 1]},
                geometry=[LineString([(index, 0), (index, 1)])],
                crs="EPSG:4326",
            )
            name: str = f"{continent}_sword_reaches_{VERSION}.gpkg"
            reaches.to_file(work_folder / name)
            zip_ref.write(work_folder / name, arcname=f"gpkg/{name}")


def make_adapter() -> Sword:
    """Create a SWORD adapter in the global cache given by GEB_DATA_ROOT.

    Returns:
        The SWORD adapter.
    """
    return Sword(
        folder="sword_test",
        local_version=1,
        filename="sword.gpkg",
        cache="global",
        version=VERSION,
    )


def fetch_with_local_zip(data_root: str, source_zip: str, download_log: str) -> None:
    """Fetch SWORD in a separate process, copying a local zip instead of downloading.

    Each simulated download is recorded in a log file, so that a test can count
    how many processes downloaded the data.

    Args:
        data_root: Value for GEB_DATA_ROOT.
        source_zip: Path of the local zip file that stands in for the download.
        download_log: Path of the file in which each download is recorded.
    """
    os.environ["GEB_DATA_ROOT"] = data_root

    def fake_fetch_and_save(url: str, file_path: Path, **kwargs: object) -> bool:
        with open(download_log, "a") as log:
            log.write("download\n")
        time.sleep(0.5)  # widen the window in which processes could overlap
        shutil.copy(source_zip, file_path)
        return True

    # setattr: the stand-in deliberately has a looser signature than the real function.
    setattr(sword_module, "fetch_and_save", fake_fetch_and_save)
    adapter: Sword = make_adapter()
    adapter.logger = logging.getLogger("test_sword")
    adapter.fetch(url="https://example.org/SWORD_v17b_gpkg.zip")
    # The published file must be complete as soon as it is visible.
    assert len(gpd.read_file(adapter.path)) == len(CONTINENTS)


def hold_lock(data_root: str, events_path: str) -> None:
    """Record entering and leaving the fetch lock of an adapter.

    Args:
        data_root: Value for GEB_DATA_ROOT.
        events_path: File in which the lock events are recorded.
    """
    os.environ["GEB_DATA_ROOT"] = data_root
    adapter: Adapter = Adapter(
        folder="lock_test", local_version=1, filename="data.txt", cache="global"
    )
    with adapter.fetch_lock():
        with open(events_path, "a") as events:
            events.write("enter\n")
        time.sleep(0.2)
        with open(events_path, "a") as events:
            events.write("leave\n")


def test_fetch_lock_is_exclusive_between_processes(tmp_path: Path) -> None:
    """Processes that hold the fetch lock never overlap."""
    events_path: Path = tmp_path / "events.txt"
    processes: list[multiprocessing.Process] = [
        multiprocessing.Process(
            target=hold_lock, args=(str(tmp_path / "data"), str(events_path))
        )
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
        assert process.exitcode == 0
    assert events_path.read_text().split() == ["enter", "leave"] * 4


def test_sword_fetch_builds_indexed_geopackage(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A single fetch merges all continents, indexes reach_id and leaves no temporary files."""
    source_zip: Path = tmp_path / "source" / "SWORD_v17b_gpkg.zip"
    source_zip.parent.mkdir()
    make_sword_zip(source_zip)
    download_log: Path = tmp_path / "downloads.txt"

    fetch_with_local_zip(str(tmp_path / "data"), str(source_zip), str(download_log))

    monkeypatch.setenv("GEB_DATA_ROOT", str(tmp_path / "data"))
    adapter: Sword = make_adapter()
    sword: gpd.GeoDataFrame = gpd.read_file(adapter.path)
    assert sorted(sword["reach_id"]) == list(range(1, len(CONTINENTS) + 1))
    connection: sqlite3.Connection = sqlite3.connect(adapter.path)
    indexes: list[tuple[str]] = connection.execute(
        "SELECT name FROM sqlite_master WHERE type = 'index' AND name = 'idx_reach_id'"
    ).fetchall()
    connection.close()
    assert indexes == [("idx_reach_id",)]
    # Only the lock file and the result stay in the cache folder.
    assert sorted(path.name for path in adapter.root.iterdir()) == [
        ".fetch.lock",
        "sword.gpkg",
    ]

    # A second fetch uses the cache and does not download again.
    fetch_with_local_zip(str(tmp_path / "data"), str(source_zip), str(download_log))
    assert download_log.read_text().split() == ["download"]


def test_sword_fetch_concurrent_processes_download_once(tmp_path: Path) -> None:
    """Parallel builds sharing a cache download SWORD once and all read a complete file."""
    source_zip: Path = tmp_path / "source" / "SWORD_v17b_gpkg.zip"
    source_zip.parent.mkdir()
    make_sword_zip(source_zip)
    download_log: Path = tmp_path / "downloads.txt"

    processes: list[multiprocessing.Process] = [
        multiprocessing.Process(
            target=fetch_with_local_zip,
            args=(str(tmp_path / "data"), str(source_zip), str(download_log)),
        )
        for _ in range(4)
    ]
    for process in processes:
        process.start()
    for process in processes:
        process.join()
        assert process.exitcode == 0
    assert download_log.read_text().split() == ["download"]
