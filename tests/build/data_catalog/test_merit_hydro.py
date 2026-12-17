"""Tests for the MERIT Hydro data catalog adapter."""

import tarfile
from pathlib import Path

import numpy as np
import pytest
import rioxarray  # noqa: F401  # registers the .rio accessor
import xarray as xr
from affine import Affine

from geb.build.data_catalog.merit_hydro import MERIT_HYDRO_DROPBOX_URL, MeritHydroDir


def test_merit_hydro_fetch_uses_cached_variable_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MERIT Hydro uses tiles from the variable cache folder."""
    monkeypatch.setenv("GEB_DATA_ROOT", str(tmp_path))
    adapter = MeritHydroDir(
        folder="merit_hydro_dir",
        local_version=1,
        filename="tiles",
        cache="global",
    )
    tile_dir: Path = adapter.root / "dir"
    tile_dir.mkdir(parents=True)
    (tile_dir / "n30w120_dir.tif").write_bytes(b"cached")

    result = adapter.fetch(
        xmin=-120.0,
        xmax=-119.0,
        ymin=30.0,
        ymax=31.0,
        url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
    )

    assert result is adapter


def test_merit_hydro_fetch_uses_cached_root_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify MERIT Hydro still accepts tiles in the dataset root folder."""
    monkeypatch.setenv("GEB_DATA_ROOT", str(tmp_path))
    adapter = MeritHydroDir(
        folder="merit_hydro_dir",
        local_version=1,
        filename="tiles",
        cache="global",
    )
    (adapter.root / "n30w120_dir.tif").write_bytes(b"cached")

    result = adapter.fetch(
        xmin=-120.0,
        xmax=-119.0,
        ymin=30.0,
        ymax=31.0,
        url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
    )

    assert result is adapter


def _make_dir_adapter(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> MeritHydroDir:
    """Create a flow direction adapter with its cache in a temporary folder.

    Args:
        tmp_path: Temporary folder used as GEB data root.
        monkeypatch: Pytest fixture to set the GEB_DATA_ROOT environment variable.

    Returns:
        The flow direction adapter.
    """
    monkeypatch.setenv("GEB_DATA_ROOT", str(tmp_path))
    return MeritHydroDir(
        folder="merit_hydro_dir",
        local_version=1,
        filename="tiles",
        cache="global",
    )


def _write_package(package_path: Path, tile_names: list[str]) -> None:
    """Write a MERIT Hydro-like tar package containing dummy tiles in a subfolder."""
    source_dir: Path = package_path.parent / "package_source"
    source_dir.mkdir(exist_ok=True)
    with tarfile.open(package_path, mode="w") as package:
        for tile_name in tile_names:
            tile_path: Path = source_dir / tile_name
            tile_path.write_bytes(tile_name.encode())
            package.add(tile_path, arcname=f"dir_n30w120/{tile_name}")


@pytest.mark.parametrize(
    ("lat_ll", "lon_ll", "expected_package"),
    [
        (30, -120, "dir_n30w120.tar"),
        (55, -95, "dir_n30w120.tar"),
        (-5, -5, "dir_s30w030.tar"),
        (-30, 0, "dir_s30e000.tar"),
        (0, 175, "dir_n00e150.tar"),
    ],
)
def test_compose_package_filename(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    lat_ll: int,
    lon_ll: int,
    expected_package: str,
) -> None:
    """Tiles map to the 30x30-degree package of their lower-left corner."""
    adapter: MeritHydroDir = _make_dir_adapter(tmp_path, monkeypatch)
    assert adapter._compose_package_filename(lat_ll, lon_ll) == expected_package


def test_merit_hydro_fetch_extracts_tiles_from_placed_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Missing tiles are extracted from a package that is already in the cache."""
    adapter: MeritHydroDir = _make_dir_adapter(tmp_path, monkeypatch)
    _write_package(
        adapter.root / "dir_n30w120.tar", ["n30w120_dir.tif", "n35w120_dir.tif"]
    )
    monkeypatch.setattr(
        "builtins.input", lambda prompt: pytest.fail("should not ask for input")
    )

    adapter.fetch(
        xmin=-120.0,
        xmax=-119.0,
        ymin=30.0,
        ymax=31.0,
        url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
    )

    extracted_tile: Path = adapter.root / "dir" / "n30w120_dir.tif"
    assert extracted_tile.read_bytes() == b"n30w120_dir.tif"
    # only the tiles needed for the region are extracted
    assert not (adapter.root / "dir" / "n35w120_dir.tif").exists()


def test_merit_hydro_fetch_accepts_package_in_variable_folder(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package placed in the variable subfolder (e.g., dir/) is also used."""
    adapter: MeritHydroDir = _make_dir_adapter(tmp_path, monkeypatch)
    (adapter.root / "dir").mkdir()
    _write_package(adapter.root / "dir" / "dir_n30w120.tar", ["n30w120_dir.tif"])
    monkeypatch.setattr(
        "builtins.input", lambda prompt: pytest.fail("should not ask for input")
    )

    adapter.fetch(
        xmin=-120.0,
        xmax=-119.0,
        ymin=30.0,
        ymax=31.0,
        url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
    )

    assert (adapter.root / "dir" / "n30w120_dir.tif").exists()


def test_merit_hydro_fetch_instructs_user_and_waits_for_package(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
) -> None:
    """Missing packages are reported with download instructions until placed."""
    adapter: MeritHydroDir = _make_dir_adapter(tmp_path, monkeypatch)
    prompts: list[str] = []

    def place_package_on_enter(prompt: str) -> str:
        prompts.append(prompt)
        _write_package(adapter.root / "dir_n30w120.tar", ["n30w120_dir.tif"])
        return ""

    monkeypatch.setattr("builtins.input", place_package_on_enter)

    adapter.fetch(
        xmin=-120.0,
        xmax=-119.0,
        ymin=30.0,
        ymax=31.0,
        url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
    )

    assert len(prompts) == 1
    message: str = capsys.readouterr().out
    assert "dir_n30w120.tar" in message
    assert "https://global-hydrodynamics.github.io/MERIT_Hydro/" in message
    assert MERIT_HYDRO_DROPBOX_URL in message
    assert str(adapter.root / "dir_n30w120.tar") in message
    assert (adapter.root / "dir" / "n30w120_dir.tif").exists()


def test_merit_hydro_fetch_skips_ocean_tiles(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Tiles that do not exist because they are fully ocean are not requested."""
    adapter: MeritHydroDir = _make_dir_adapter(tmp_path, monkeypatch)
    monkeypatch.setattr(
        "builtins.input", lambda prompt: pytest.fail("should not ask for input")
    )

    # mid-Pacific, no MERIT Hydro land tiles
    result = adapter.fetch(
        xmin=-150.0,
        xmax=-149.0,
        ymin=-40.0,
        ymax=-39.0,
        url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
    )

    assert result is adapter


def test_merit_hydro_fetch_raises_for_incomplete_package(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """A package that lacks a needed land tile raises instead of looping forever."""
    adapter: MeritHydroDir = _make_dir_adapter(tmp_path, monkeypatch)
    _write_package(adapter.root / "dir_n30w120.tar", ["n35w120_dir.tif"])

    with pytest.raises(ValueError, match="n30w120_dir.tif"):
        adapter.fetch(
            xmin=-120.0,
            xmax=-119.0,
            ymin=30.0,
            ymax=31.0,
            url="https://global-hydrodynamics.github.io/MERIT_Hydro/",
        )


def test_merged_tiles_get_identical_coordinates_across_variables(
    tmp_path: Path,
) -> None:
    """Tiles whose coordinates differ by float noise are clipped to the same pixels.

    Regression test: a bbox edge on a pixel coordinate selected a different number of rows for
    flow direction and elevation when their coordinates differed by floating-point noise.
    """
    pixel_size: float = 1 / 1200
    values: np.ndarray = np.arange(20 * 10, dtype=np.float32).reshape(20, 10)
    merged: list[xr.DataArray] = []
    for name, y_top in (("exact", 5.0), ("noisy", 5.0 + 1e-12)):
        tile: xr.DataArray = xr.DataArray(
            values,
            dims=("y", "x"),
            coords={
                "y": y_top - (np.arange(20) + 0.5) * pixel_size,
                "x": 43.0 + (np.arange(10) + 0.5) * pixel_size,
            },
        ).rio.write_crs(4326)
        tile.rio.write_transform(
            Affine(pixel_size, 0.0, 43.0, 0.0, -pixel_size, y_top), inplace=True
        )
        tile.rio.to_raster(tmp_path / f"{name}.tif")
        adapter = MeritHydroDir(
            folder="merit_hydro_dir", local_version=1, filename="tiles", cache="global"
        )
        adapter._source_nodata = -9999.0  # normally set by fetch()
        merged.append(adapter._merge_merit_tiles([tmp_path / f"{name}.tif"]))

    exact, noisy = merged
    assert np.array_equal(exact.y.values, noisy.y.values)
    assert np.array_equal(exact.x.values, noisy.x.values)
    # clipping at an edge that lies exactly on a pixel coordinate selects the same rows
    y_edge: float = float(exact.y.values[3])
    assert (
        exact.sel(y=slice(y_edge, 4.99)).shape == noisy.sel(y=slice(y_edge, 4.99)).shape
    )
    # values and dtype are unchanged
    np.testing.assert_array_equal(exact.values, values)
    assert exact.dtype == np.float32
