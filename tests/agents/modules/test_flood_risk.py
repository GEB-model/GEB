"""Tests for calculate_ead in the GEB flood risk module."""

from __future__ import annotations

from pathlib import Path
from types import SimpleNamespace

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import rioxarray  # noqa: F401
import xarray as xr
from shapely.geometry import LineString, Polygon

from geb.agents.modules.flood_risk import FloodRiskModule


class _DummyFloodRiskHarness:
    """Minimal harness exposing FloodRiskModule.calculate_ead without full model init."""

    calculate_ead = FloodRiskModule.calculate_ead
    _calculate_dike_heights = FloodRiskModule._calculate_dike_heights
    dike_heights = FloodRiskModule.dike_heights

    def __init__(
        self,
        return_periods: np.ndarray,
        flood_maps: dict[int, xr.DataArray] | None = None,
        files: dict[str, Path] | None = None,
    ) -> None:
        self.households = SimpleNamespace(
            return_periods=return_periods,
            flood_maps=flood_maps or {},
            model=SimpleNamespace(files={"geom": files or {}}),
        )
        self.gdl_ead_updates: list[np.ndarray] = []

    def calculate_ead_per_gdl_region(self, ead_usd_per_year: np.ndarray) -> None:
        """Record GDL-region EAD updates when update_gdl_ead=True."""
        self.gdl_ead_updates.append(ead_usd_per_year.copy())


def test_calculate_ead_trapezoid_integration_and_adaptation() -> None:
    """Verify exact trapezoid EAD across return periods for non-adapted and adapted households."""
    # Exceedance probabilities: [1/10 = 0.10, 1/50 = 0.02, 1/100 = 0.01]
    return_periods = np.array([10, 50, 100], dtype=np.int64)
    harness = _DummyFloodRiskHarness(return_periods=return_periods)

    # 2 households: hh0 non-adapted, hh1 adapted
    damages_do_not_adapt = np.array(
        [
            [100.0, 200.0],  # RP = 10  (p = 0.10)
            [500.0, 600.0],  # RP = 50  (p = 0.02)
            [1000.0, 1200.0],  # RP = 100 (p = 0.01)
        ],
        dtype=np.float64,
    )
    damages_adapt = np.array(
        [
            [50.0, 80.0],  # RP = 10  (p = 0.10)
            [250.0, 300.0],  # RP = 50  (p = 0.02)
            [500.0, 600.0],  # RP = 100 (p = 0.01)
        ],
        dtype=np.float64,
    )
    adapted = np.array([0, 1], dtype=np.int8)

    ead = harness.calculate_ead(
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        adapted=adapted,
        update_gdl_ead=True,
    )

    # Manual trapezoid calculation (sorted ascending by p: 0.01, 0.02, 0.10):
    # hh0 (non-adapted): 0.5*(1000+500)*(0.02-0.01) + 0.5*(500+100)*(0.10-0.02) = 7.5 + 24.0 = 31.5
    # hh1 (adapted):     0.5*(600+300)*(0.02-0.01)  + 0.5*(300+80)*(0.10-0.02)  = 4.5 + 15.2 = 19.7
    assert ead == pytest.approx(np.array([31.5, 19.7]))
    assert len(harness.gdl_ead_updates) == 1
    assert harness.gdl_ead_updates[0] == pytest.approx(ead)


def test_calculate_ead_with_altered_protection_standard_does_not_mutate_inputs() -> (
    None
):
    """Zero out damages below altered_flood_protection_standard without mutating input arrays."""
    return_periods = np.array([10, 50, 100], dtype=np.int64)
    harness = _DummyFloodRiskHarness(return_periods=return_periods)

    damages_do_not_adapt = np.array(
        [
            [100.0, 200.0],  # RP = 10  (< 50 -> protected / zeroed out)
            [500.0, 600.0],  # RP = 50  (>= 50 -> kept)
            [1000.0, 1200.0],  # RP = 100 (>= 50 -> kept)
        ],
        dtype=np.float64,
    )
    damages_adapt = damages_do_not_adapt * 0.5
    adapted = np.array([0, 0], dtype=np.int8)
    original_snapshot = damages_do_not_adapt.copy()

    ead = harness.calculate_ead(
        damages_do_not_adapt=damages_do_not_adapt,
        damages_adapt=damages_adapt,
        adapted=adapted,
        altered_flood_protection_standard=50,
        update_gdl_ead=False,
    )

    # Manual trapezoid with RP=10 zeroed out (y at p=[0.01, 0.02, 0.10]):
    # hh0: 0.5*(1000+500)*(0.02-0.01) + 0.5*(500+0)*(0.10-0.02)  = 7.5 + 20.0 = 27.5
    # hh1: 0.5*(1200+600)*(0.02-0.01) + 0.5*(600+0)*(0.10-0.02) = 9.0 + 24.0 = 33.0
    assert ead == pytest.approx(np.array([27.5, 33.0]))
    # Input array must remain untouched
    np.testing.assert_array_equal(damages_do_not_adapt, original_snapshot)
    assert len(harness.gdl_ead_updates) == 0


def _make_flood_map(depth_grid: np.ndarray) -> xr.DataArray:
    """Create a georeferenced WGS84 xarray flood depth map for testing.

    Args:
        depth_grid: 2D array of flood depths in meters (rows=y descending, cols=x ascending).

    Returns:
        A rioxarray-enabled DataArray with EPSG:4326 CRS and 0.001-degree resolution.
    """
    ny, nx = depth_grid.shape
    xs = 0.0005 + np.arange(nx) * 0.001
    ys = (ny - 0.5) * 0.001 - np.arange(ny) * 0.001
    da = xr.DataArray(
        depth_grid.astype(np.float32),
        dims=("y", "x"),
        coords={"y": ys, "x": xs},
    )
    da = da.rio.write_crs("EPSG:4326")
    return da


def test_calculate_dike_heights_samples_depths_and_replaces_nans_with_zero() -> None:
    """Sample flood depths along dike geometries across return periods and convert NaNs to 0."""
    return_periods = np.array([10, 100], dtype=np.int64)

    # 5x5 grid covering x=[0.0, 0.005], y=[0.0, 0.005]
    grid_rp10 = np.full((5, 5), 1.5, dtype=np.float32)
    grid_rp10[2, 2] = np.nan  # NaN cell should be converted to 0.0

    grid_rp100 = np.full((5, 5), 3.0, dtype=np.float32)
    grid_rp100[2, 2] = 4.25

    flood_maps = {
        10: _make_flood_map(grid_rp10),
        100: _make_flood_map(grid_rp100),
    }
    harness = _DummyFloodRiskHarness(
        return_periods=return_periods,
        flood_maps=flood_maps,
    )

    # Subbasin 101 line crosses center pixel (x=0.0025, y=0.0025 -> row 2, col 2)
    # Subbasin 999 line is outside raster bounds and should be skipped
    dikes = gpd.GeoDataFrame(
        {
            "geometry": [
                LineString([(0.0015, 0.0025), (0.0035, 0.0025)]),
                LineString([(5.0, 5.0), (5.01, 5.01)]),
            ]
        },
        index=pd.Index([101, 999], name="COMID"),
        crs="EPSG:4326",
    )

    heights = harness._calculate_dike_heights(
        dikes=dikes,
        floodmap_template=flood_maps[10],
    )

    assert 101 in heights[10]
    assert 999 not in heights[10]
    assert np.any(heights[10][101] == 0.0)
    assert heights[100][101] == pytest.approx(
        np.array([3.0, 4.25, 3.0], dtype=np.float32)
    )


def test_dike_heights_clips_coastal_and_caches_results(tmp_path: Path) -> None:
    """Clip coastline segments to subbasins, compute riverine/coastal heights, and cache them."""
    return_periods = np.array([10, 100], dtype=np.int64)
    flood_maps = {
        10: _make_flood_map(np.full((6, 6), 1.0, dtype=np.float32)),
        100: _make_flood_map(np.full((6, 6), 2.5, dtype=np.float32)),
    }

    rivers_path = tmp_path / "rivers.geoparquet"
    coast_path = tmp_path / "coastlines.geoparquet"
    subbasins_path = tmp_path / "subbasins.geoparquet"

    gpd.GeoDataFrame(
        {"geometry": [LineString([(0.001, 0.002), (0.003, 0.002)])]},
        index=pd.Index([101], name="COMID"),
        crs="EPSG:4326",
    ).to_parquet(rivers_path)

    gpd.GeoDataFrame(
        {"geometry": [LineString([(0.001, 0.004), (0.003, 0.004)])]},
        crs="EPSG:4326",
    ).to_parquet(coast_path)

    gpd.GeoDataFrame(
        {
            "COMID": [101],
            "geometry": [
                Polygon(
                    [
                        (0.0005, 0.0005),
                        (0.0045, 0.0005),
                        (0.0045, 0.0045),
                        (0.0005, 0.0045),
                    ]
                )
            ],
        },
        crs="EPSG:4326",
    ).to_parquet(subbasins_path)

    harness = _DummyFloodRiskHarness(
        return_periods=return_periods,
        flood_maps=flood_maps,
        files={
            "routing/rivers": rivers_path,
            "coastal/coastlines": coast_path,
            "routing/subbasins": subbasins_path,
        },
    )

    coastal_1, riverine_1 = harness.dike_heights()
    assert 101 in coastal_1[10]
    assert 101 in riverine_1[100]
    assert coastal_1[10][101] == pytest.approx(1.0)
    assert riverine_1[100][101] == pytest.approx(2.5)

    # Second call must return cached objects without re-reading parquet files
    rivers_path.unlink()
    coastal_2, riverine_2 = harness.dike_heights()
    assert coastal_2 is coastal_1
    assert riverine_2 is riverine_1
