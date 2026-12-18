"""Tests for hydrological routing."""

import logging
import math
from pathlib import Path
from typing import Any

import geopandas as gpd
import matplotlib

matplotlib.use("Agg")
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString

from geb.geb_types import ArrayFloat32, ArrayInt32
from geb.hydrology.routing import (
    RoutingVariables,
)
from geb.hydrology.routing.geometry import (
    FLOODPLAIN_PROFILE_DEPTHS,
    NUM_FLOODPLAIN_LEVELS,
    bankfull_width_from_upstream_area,
    build_inertial_geometry,
    compute_cross_section_from_depth,
    compute_hydraulic_geometry_width,
    compute_overbank_area_from_depth,
    compute_overbank_depth_and_top_width,
    compute_static_geometry,
    compute_top_width_from_depth,
)
from geb.hydrology.routing.inertial_kernel import _compute_reach_stage_and_cfl_depth
from geb.hydrology.routing.solver import solve_inertial_momentum


class DummyGridVar:
    """Mock grid variables for routing tests."""

    def __init__(self, n: int = 100) -> None:
        """Initialize mock grid variables.

        Args:
            n: Number of compressed grid cells.
        """
        self.n: int = n
        self.river_mannings: ArrayFloat32 = np.full(n, 0.03, dtype=np.float32)
        self.upstream_area: ArrayFloat32 = np.zeros(n, dtype=np.float32)
        self.river_length: ArrayFloat32 = np.full(n, 1000.0, dtype=np.float32)
        self.waterbody_outflow_points: np.ndarray = np.full(n, -1, dtype=np.int32)
        self.waterbody_ids: np.ndarray = np.full(n, -1, dtype=np.int32)
        self.river_slope_m_per_m: ArrayFloat32 = np.full(n, 0.001, dtype=np.float32)
        self.groundwater_hydraulic_conductivity_m_per_day: np.ndarray = np.full(
            (1, n), 10.0, dtype=np.float32
        )


class DummyGrid:
    """Mock grid for routing tests."""

    def __init__(self, n: int = 100) -> None:
        """Initialize mock grid.

        Args:
            n: Number of compressed grid cells.
        """
        self.n: int = n
        self.var = DummyGridVar(n)

    def load2d(self, *args: Any, **kwargs: Any) -> np.ndarray:
        """Mock loading 2D raster data.

        Args:
            *args: The file to load first; "dummy_slope" for the river slope.
            **kwargs: Ignored.

        Returns:
            Dummy 2D float32 array: the minimum river slope for the river slope,
            zeros for every other file.
        """
        if args and args[0] == "dummy_slope":
            return np.full(self.n, 1e-4, dtype=np.float32)
        return np.zeros(self.n, dtype=np.float32)

    def load3d(self, path: Any, *args: Any, **kwargs: Any) -> np.ndarray:
        """Mock loading 3D raster data.

        Args:
            path: File to load; "dummy_storage" for the floodplain storage table.
            *args: Ignored.
            **kwargs: Ignored.

        Returns:
            Dummy 3D float32 array: widths of 100 m, or their integral (no dead storage).
        """
        widths = np.full((10, self.n), 100.0, dtype=np.float32)
        if path == "dummy_storage":
            from geb.hydrology.routing.river_surface import width_profile_areas_m2

            return width_profile_areas_m2(widths.T).T
        return widths


def _straight_rivers(data: dict[str, Any], index: list[int]) -> gpd.GeoDataFrame:
    """River table whose reaches are straight lines.

    The sinuosity of a straight reach is 1, so the meander factor on the channel
    roughness (Channels._meander_roughness_factor) is 1.

    Args:
        data: River attributes per column.
        index: River IDs.

    Returns:
        River table with a straight line geometry per river.
    """
    return gpd.GeoDataFrame(
        data,
        index=index,
        geometry=[LineString([(5.0, 50.0), (5.01, 50.0)]) for _ in index],
        crs="EPSG:4326",
    )


def _no_closed_flood_years(routing: Any) -> None:
    """Start of the spinup: no year of flood slopes closed yet.

    The channels are then sized on the slope of the river surface
    (Channels.bankfull_water_surface_slope_m_per_m).

    Args:
        routing: Routing instance with var.river_ids set.
    """
    n: int = routing.var.river_ids.size
    routing.var.sum_of_log_flood_slope = np.zeros(n, dtype=np.float64)
    routing.var.flood_slope_years = np.zeros(n, dtype=np.int32)
    routing.var.closed_flood_slope_years = 0


def _no_resolved_channels(routing: Any) -> None:
    """No channel resolved by the elevation model (set in Routing.set_router).

    Every channel is then as deep as the Manning normal depth of its bankfull
    discharge, with no bank height above the median water level.

    Args:
        routing: Routing instance with var.river_ids set.
    """
    n: int = routing.var.river_ids.size
    routing._is_resolved_channel = np.zeros(n, dtype=bool)
    routing._bank_height_m = np.zeros(n, dtype=np.float32)


def _bjerklie_mean_depth(
    discharge_m3_s: float, width_m: float, slope_m_per_m: float
) -> float:
    """Mean depth of the discharge regression of Bjerklie et al. (2003).

    Q = 7.22 W^1.02 Y^1.74 S^0.35 solved for Y. With the channel roughness of this
    regression (channel_mannings_n), Manning's normal depth is this depth.

    Returns:
        (Q / (7.22 W^1.02 S^0.35))^(1 / 1.74) (m).
    """
    return (discharge_m3_s / (7.22 * width_m**1.02 * slope_m_per_m**0.35)) ** (
        1.0 / 1.74
    )


def _manning_discharge(
    width_m: float, mean_depth_m: float, slope_m_per_m: float
) -> float:
    """Discharge of a wide channel in uniform flow with its own (Bjerklie) roughness.

    Returns:
        W Y^(5/3) sqrt(S) / n with n = channel_mannings_n(S, Y, W) (m3/s).
    """
    from geb.hydrology.routing.geometry import channel_mannings_n

    n: float = float(
        channel_mannings_n(
            np.array([slope_m_per_m], dtype=np.float32),
            np.float32(mean_depth_m),
            np.array([width_m], dtype=np.float32),
        )[0]
    )
    return width_m * mean_depth_m ** (5.0 / 3.0) * np.sqrt(slope_m_per_m) / n


def _profile(
    bankfull_width_m: float, bench_m: float, side_slope: float
) -> tuple[np.ndarray, np.ndarray]:
    """Floodplain widths and cumulative areas at the profile depths above bankfull.

    Returns:
        Tuple of (widths, areas) at FLOODPLAIN_PROFILE_DEPTHS.
    """
    widths = np.array(
        [
            bankfull_width_m + bench_m + 2.0 * side_slope * d
            for d in FLOODPLAIN_PROFILE_DEPTHS
        ],
        dtype=np.float32,
    )
    areas = np.empty(len(FLOODPLAIN_PROFILE_DEPTHS), dtype=np.float32)
    areas[0] = 0.5 * (bankfull_width_m + widths[0]) * FLOODPLAIN_PROFILE_DEPTHS[0]
    for k in range(1, len(FLOODPLAIN_PROFILE_DEPTHS)):
        areas[k] = areas[k - 1] + 0.5 * (widths[k - 1] + widths[k]) * (
            FLOODPLAIN_PROFILE_DEPTHS[k] - FLOODPLAIN_PROFILE_DEPTHS[k - 1]
        )
    return widths, areas


def test_compute_overbank_depth_and_top_width() -> None:
    """Tests overbank depth and top width from overbank area for several valley profiles."""
    bankfull_width_m = np.float32(20.0)

    # Valley side slopes (z = 2.0) rising from the channel banks, overbank area 20 m2:
    # 2 * h^2 + 20 * h - 20 = 0
    widths, areas = _profile(20.0, 0.0, 2.0)
    expected_h = float((-20.0 + math.sqrt(20.0**2 + 4.0 * 2.0 * 20.0)) / (2.0 * 2.0))
    h, w = compute_overbank_depth_and_top_width(
        overbank_area=np.float32(20.0),
        bankfull_width_m=bankfull_width_m,
        floodplain_areas=areas[np.newaxis],
        floodplain_widths=widths[np.newaxis],
        row=0,
        floodplain_side_slope_m_per_m=np.float32(2.0),
    )
    assert np.isclose(h, expected_h, atol=1e-3)
    assert np.isclose(w, 20.0 + 4.0 * expected_h, atol=1e-2)

    # With a flat bench of 30 m: 2 * h^2 + 50 * h - 20 = 0
    widths, areas = _profile(20.0, 30.0, 2.0)
    expected_h = float((-50.0 + math.sqrt(50.0**2 + 4.0 * 2.0 * 20.0)) / (2.0 * 2.0))
    h, w = compute_overbank_depth_and_top_width(
        overbank_area=np.float32(20.0),
        bankfull_width_m=bankfull_width_m,
        floodplain_areas=areas[np.newaxis],
        floodplain_widths=widths[np.newaxis],
        row=0,
        floodplain_side_slope_m_per_m=np.float32(2.0),
    )
    assert np.isclose(w, 50.0 + 4.0 * expected_h, atol=0.2)

    # Zero overbank area -> depth is 0
    h_zero, _ = compute_overbank_depth_and_top_width(
        overbank_area=np.float32(0.0),
        bankfull_width_m=bankfull_width_m,
        floodplain_areas=areas[np.newaxis],
        floodplain_widths=widths[np.newaxis],
        row=0,
        floodplain_side_slope_m_per_m=np.float32(2.0),
    )
    assert h_zero == 0.0

    # Side slope z = 4.0: 4 * h^2 + 20 * h - 20 = 0
    widths, areas = _profile(20.0, 0.0, 4.0)
    expected_h = float((-20.0 + math.sqrt(20.0**2 + 4.0 * 4.0 * 20.0)) / (2.0 * 4.0))
    h, w = compute_overbank_depth_and_top_width(
        overbank_area=np.float32(20.0),
        bankfull_width_m=bankfull_width_m,
        floodplain_areas=areas[np.newaxis],
        floodplain_widths=widths[np.newaxis],
        row=0,
        floodplain_side_slope_m_per_m=np.float32(4.0),
    )
    assert np.isclose(h, expected_h, atol=1e-3)
    assert np.isclose(w, 20.0 + 8.0 * expected_h, atol=1e-2)


def test_compute_cross_section_from_depth() -> None:
    """Tests cross-sectional area, width, and perimeter evaluation at interface flow depths."""
    bankfull_width_m = np.float32(20.0)
    shape_exponent = np.float32(0.5)
    bankfull_depth_m = np.float32(2.0)
    floodplain_width_m = np.float32(50.0)

    (
        inverse_reach_length,
        inverse_shape_exponent_plus_one,
        bankfull_area_arr,
        bankfull_volume_arr,
        bankfull_perimeter_arr,
        width_over_sqrt_bankfull_depth_arr,
    ) = compute_static_geometry(
        river_length=np.array([1000.0], dtype=np.float32),
        river_width=np.array([bankfull_width_m], dtype=np.float32),
        shape_exponent=np.array([shape_exponent], dtype=np.float32),
        bankfull_depth=np.array([bankfull_depth_m], dtype=np.float32),
    )

    # In-bank interface depth (1.5 m)
    # Top width = 20 * (1.5 / 2.0)^0.5 = 20 * sqrt(0.75) ≈ 17.3205 m
    # Area = top_width * h / 1.5 = 17.3205 * 1.5 / 1.5 = 17.3205 m2
    area, top_width, p_wetted = compute_cross_section_from_depth(
        effective_depth_m=np.float32(1.5),
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        bankfull_depth_m=bankfull_depth_m,
        levee_depth_m=bankfull_depth_m,
        inverse_shape_exponent_plus_one=inverse_shape_exponent_plus_one[0],
        bankfull_area_m2=bankfull_area_arr[0],
        bankfull_perimeter_m=bankfull_perimeter_arr[0],
        width_over_sqrt_bankfull_depth=width_over_sqrt_bankfull_depth_arr[0],
    )
    expected_w = 20.0 * math.sqrt(0.75)
    assert np.isclose(top_width, expected_w, atol=1e-4)
    assert np.isclose(area, expected_w, atol=1e-4)

    # Overbank interface depth (2.5 m -> 0.5 m overbank)
    # CaMa-Flood style: floodplain acts as dead storage; flow is carried by the main channel column.
    # W_bf=20.0, h_bf=2.0, effective_depth=2.5 -> floodplain_depth = 0.5 m
    # Channel flow area = bankfull_area + W_bf * floodplain_depth = (40.0 / 1.5) + 20.0 * 0.5 = 36.6667 m2
    # Top width = W_bf = 20.0 m; Wetted perimeter = bankfull_perimeter + 2 * floodplain_depth
    area_ob, top_width_ob, p_wetted_ob = compute_cross_section_from_depth(
        effective_depth_m=np.float32(2.5),
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        bankfull_depth_m=bankfull_depth_m,
        levee_depth_m=bankfull_depth_m,
        inverse_shape_exponent_plus_one=inverse_shape_exponent_plus_one[0],
        bankfull_area_m2=bankfull_area_arr[0],
        bankfull_perimeter_m=bankfull_perimeter_arr[0],
        width_over_sqrt_bankfull_depth=width_over_sqrt_bankfull_depth_arr[0],
    )
    expected_area_ob = (40.0 / 1.5) + (20.0 * 0.5)
    # the column of water above the channel has no walls: the wetted perimeter of
    # the channel part stays that of the bankfull channel
    expected_p_wetted_ob = bankfull_perimeter_arr[0]
    assert np.isclose(area_ob, expected_area_ob, atol=1e-4)
    assert np.isclose(top_width_ob, 20.0, atol=1e-4)
    assert np.isclose(p_wetted_ob, expected_p_wetted_ob, atol=1e-4)


def test_free_overfall_slope_bounded_by_bed_slope() -> None:
    """Tests that free overfall slope across elevation steps is bounded by bed slope."""
    bed_elev_node: np.float32 = np.float32(100.0)
    bed_elev_ds: np.float32 = np.float32(80.0)
    inv_interface_len: np.float32 = np.float32(1.0 / 2000.0)
    effective_depth: np.float32 = np.float32(1.0)

    bed_slope: np.float32 = (
        max(bed_elev_node - bed_elev_ds, np.float32(0.0)) * inv_interface_len
    )
    water_slope: np.float32 = -max(effective_depth * inv_interface_len, bed_slope)

    assert np.isclose(float(bed_slope), 0.01, atol=1e-5)
    assert np.isclose(float(water_slope), -0.01, atol=1e-5)


def test_channel_mannings_n() -> None:
    """Manning's n of Bjerklie et al. (2003): rises with slope, slightly smoother for deeper flow, smooth everywhere."""
    from geb.hydrology.routing.geometry import (
        bankfull_mean_depth_for_roughness,
        channel_mannings_n,
    )

    slopes = np.geomspace(1e-6, 0.5, 2000).astype(np.float32)
    width = np.full_like(slopes, 50.0)
    n = channel_mannings_n(slopes, np.float32(2.0), width)
    assert np.all(np.diff(n) > 0.0)
    # No jumps and no floor or cap: neighbouring slopes give nearly equal n.
    assert np.max(np.diff(n)) < 1e-3
    # Values of the relation for a 2 m deep, 50 m wide river and a shallow steep stream.
    for slope, depth, expected in (
        (1e-4, 2.0, 0.031),
        (1e-3, 2.0, 0.043),
        (3e-3, 2.0, 0.051),
        (2e-2, 0.5, 0.075),
    ):
        got = float(
            channel_mannings_n(
                np.array([slope], dtype=np.float32),
                np.float32(depth),
                np.array([50.0], dtype=np.float32),
            )[0]
        )
        assert abs(got - expected) < 0.0015, (slope, depth, got)
    s = np.array([0.005], dtype=np.float32)
    w = np.array([40.0], dtype=np.float32)
    assert channel_mannings_n(s, np.float32(2.5), w) < channel_mannings_n(
        s, np.float32(0.5), w
    )

    # The mean depth of the regression carries the discharge with its own roughness
    # (Manning, wide channel), and the regression itself.
    discharge = np.array([150.0], dtype=np.float32)
    depth = bankfull_mean_depth_for_roughness(s, discharge, w)
    roughness = float(channel_mannings_n(s, depth, w)[0])
    np.testing.assert_allclose(
        40.0 * float(depth[0]) ** (5.0 / 3.0) * np.sqrt(0.005) / roughness,
        150.0,
        rtol=1e-4,
    )
    np.testing.assert_allclose(
        7.22 * 40.0**1.02 * float(depth[0]) ** 1.74 * 0.005**0.35, 150.0, rtol=1e-4
    )


def test_land_use_mannings_n_matches_the_flood_model_table() -> None:
    """The routing takes its floodplain roughness from the table of the flood model."""
    from geb.hydrology.landcovers import (
        FOREST,
        GRASSLAND_LIKE,
        NON_PADDY_IRRIGATED,
        OPEN_WATER,
        SEALED,
    )
    from geb.workflows.roughness import (
        get_land_cover_mannings_roughness_table,
        get_land_use_mannings_n,
    )

    table = get_land_cover_mannings_roughness_table().set_index("esa_worldcover")["N"]
    land_use = np.array(
        [
            FOREST,
            GRASSLAND_LIKE,
            GRASSLAND_LIKE,
            NON_PADDY_IRRIGATED,
            SEALED,
            OPEN_WATER,
        ]
    )
    is_cultivated = np.array([False, False, True, True, False, False])
    np.testing.assert_allclose(
        get_land_use_mannings_n(land_use, is_cultivated),
        [table[10], table[30], table[40], table[40], table[50], table[80]],
    )
    # floodplains in the river routing: composite of Arcement and Schneider (1989),
    # surface irregularity and obstructions add to the land cover roughness
    from geb.workflows.roughness import (
        FLOODPLAIN_OBSTRUCTION_MANNINGS_N,
        FLOODPLAIN_SURFACE_IRREGULARITY_MANNINGS_N,
        get_floodplain_mannings_n,
    )

    assert FLOODPLAIN_SURFACE_IRREGULARITY_MANNINGS_N == pytest.approx(0.010)
    np.testing.assert_allclose(
        get_floodplain_mannings_n(land_use, is_cultivated),
        get_land_use_mannings_n(land_use, is_cultivated)
        + FLOODPLAIN_SURFACE_IRREGULARITY_MANNINGS_N
        + FLOODPLAIN_OBSTRUCTION_MANNINGS_N,
        rtol=1e-6,
    )


def test_floodplain_manning_n_is_the_area_mean_of_n() -> None:
    """The floodplain roughness of a cell is the arithmetic area mean of n over its units."""
    from types import SimpleNamespace

    from geb.hydrology.HRUs import to_grid
    from geb.hydrology.landcovers import FOREST, GRASSLAND_LIKE
    from geb.hydrology.routing import Routing
    from geb.workflows.roughness import get_floodplain_mannings_n

    # one cell: 25 % forest, 75 % grassland
    land_use = np.array([FOREST, GRASSLAND_LIKE], dtype=np.int32)
    is_cultivated = np.array([False, False])
    ratio = np.array([0.25, 0.75], dtype=np.float32)
    grid_to_HRU = np.array([2], dtype=np.int32)
    routing = SimpleNamespace(
        HRU=SimpleNamespace(
            var=SimpleNamespace(
                land_use_type=land_use,
                land_owners=np.array([-1, -1], dtype=np.int32),
            )
        ),
        hydrology=SimpleNamespace(
            to_grid=lambda HRU_data: to_grid(HRU_data, grid_to_HRU, ratio)
        ),
    )
    n_units = get_floodplain_mannings_n(land_use, is_cultivated)
    n_cell = Routing.get_floodplain_manning_n(routing)  # ty:ignore[invalid-argument-type]
    np.testing.assert_allclose(n_cell, [0.25 * n_units[0] + 0.75 * n_units[1]])
    # rougher than the harmonic mean, which the smoothest cover dominates
    assert n_cell[0] > 1.0 / (0.25 / n_units[0] + 0.75 / n_units[1])


def test_compute_cross_section_divided_channel_conveyance_monotonicity() -> None:
    """Tests that compound cross-section conveyance increases monotonically into overbank flow."""
    bankfull_width_m: np.float32 = np.float32(300.0)
    shape_exponent: np.float32 = np.float32(0.5)
    bankfull_depth_m: np.float32 = np.float32(4.0)
    floodplain_width_m: np.float32 = np.float32(1500.0)

    (
        inverse_reach_length,
        inverse_shape_exponent_plus_one,
        bankfull_area_arr,
        bankfull_volume_arr,
        bankfull_perimeter_arr,
        width_over_sqrt_bankfull_depth_arr,
    ) = compute_static_geometry(
        river_length=np.array([5000.0], dtype=np.float32),
        river_width=np.array([bankfull_width_m], dtype=np.float32),
        shape_exponent=np.array([shape_exponent], dtype=np.float32),
        bankfull_depth=np.array([bankfull_depth_m], dtype=np.float32),
    )

    depths: list[float] = [3.0, 3.8, 4.0, 4.1, 4.5, 5.0, 6.0]
    conveyances: list[float] = []

    for d in depths:
        area, top_width, p_wetted = compute_cross_section_from_depth(
            effective_depth_m=np.float32(d),
            bankfull_width_m=bankfull_width_m,
            shape_exponent=shape_exponent,
            bankfull_depth_m=bankfull_depth_m,
            levee_depth_m=bankfull_depth_m,
            inverse_shape_exponent_plus_one=inverse_shape_exponent_plus_one[0],
            bankfull_area_m2=bankfull_area_arr[0],
            bankfull_perimeter_m=bankfull_perimeter_arr[0],
            width_over_sqrt_bankfull_depth=width_over_sqrt_bankfull_depth_arr[0],
        )
        r_eff: float = float(area / p_wetted)
        conveyance: float = float(area * (r_eff ** (2.0 / 3.0)))
        conveyances.append(conveyance)

    # Conveyance must strictly increase as water level rises through and beyond bankfull
    for i in range(len(conveyances) - 1):
        assert conveyances[i + 1] > conveyances[i], (
            f"Conveyance at depth {depths[i + 1]} ({conveyances[i + 1]}) must exceed depth {depths[i]} ({conveyances[i]})"
        )


def test_compute_static_geometry_validation() -> None:
    """Tests that compute_static_geometry raises explicit ValueErrors for invalid inputs."""
    valid_length: ArrayFloat32 = np.array([1000.0], dtype=np.float32)
    valid_width: ArrayFloat32 = np.array([20.0], dtype=np.float32)
    valid_shape: ArrayFloat32 = np.array([0.5], dtype=np.float32)
    valid_depth: ArrayFloat32 = np.array([2.0], dtype=np.float32)
    valid_fp_width: ArrayFloat32 = np.array([50.0], dtype=np.float32)

    # Happy path succeeds
    results = compute_static_geometry(
        river_length=valid_length,
        river_width=valid_width,
        shape_exponent=valid_shape,
        bankfull_depth=valid_depth,
    )
    assert len(results) == 6

    # Happy path with zero floodplain width
    zero_fp_results = compute_static_geometry(
        river_length=valid_length,
        river_width=valid_width,
        shape_exponent=valid_shape,
        bankfull_depth=valid_depth,
    )
    assert len(zero_fp_results) == 6
    assert np.isclose(zero_fp_results[0][0], np.float32(1.0 / 1000.0))

    # Mismatched shapes
    with pytest.raises(ValueError, match="All input arrays must have the same shape"):
        compute_static_geometry(
            river_length=np.array([1000.0, 500.0], dtype=np.float32),
            river_width=valid_width,
            shape_exponent=valid_shape,
            bankfull_depth=valid_depth,
        )

    # Invalid river_length (NaN, inf, <= 0)
    for bad_length in [
        np.array([np.nan], dtype=np.float32),
        np.array([np.inf], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([-10.0], dtype=np.float32),
    ]:
        with pytest.raises(
            ValueError, match="river_length must contain positive, finite numbers"
        ):
            compute_static_geometry(
                river_length=bad_length,
                river_width=valid_width,
                shape_exponent=valid_shape,
                bankfull_depth=valid_depth,
            )

    # Invalid river_width (NaN, <= 0)
    for bad_width in [
        np.array([np.nan], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([-5.0], dtype=np.float32),
    ]:
        with pytest.raises(
            ValueError, match="river_width must contain positive, finite numbers"
        ):
            compute_static_geometry(
                river_length=valid_length,
                river_width=bad_width,
                shape_exponent=valid_shape,
                bankfull_depth=valid_depth,
            )

    # Invalid shape_exponent (NaN, <= 0)
    for bad_shape in [
        np.array([np.nan], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([-0.5], dtype=np.float32),
    ]:
        with pytest.raises(
            ValueError, match="shape_exponent must contain positive, finite numbers"
        ):
            compute_static_geometry(
                river_length=valid_length,
                river_width=valid_width,
                shape_exponent=bad_shape,
                bankfull_depth=valid_depth,
            )

    # Invalid bankfull_depth (NaN, <= 0)
    for bad_depth in [
        np.array([np.nan], dtype=np.float32),
        np.array([0.0], dtype=np.float32),
        np.array([-1.0], dtype=np.float32),
    ]:
        with pytest.raises(
            ValueError, match="bankfull_depth must contain positive, finite numbers"
        ):
            compute_static_geometry(
                river_length=valid_length,
                river_width=valid_width,
                shape_exponent=valid_shape,
                bankfull_depth=bad_depth,
            )


class DummyModel:
    """Minimal mock model providing parameters config for Routing tests."""

    def __init__(self, mult: float = 1.0) -> None:
        """Initialize DummyModel.

        Args:
            mult: Bankfull discharge multiplier (dimensionless).
        """
        self.in_spinup: bool = False
        self.logger: logging.Logger = logging.getLogger(__name__)
        self.config: dict[str, Any] = {
            "hydrology": {
                "routing": {
                    "bankfull_discharge_multiplier": mult,
                    "mannings_n_multiplier": 1.0,
                    "lake_outflow_multiplier": 1.0,
                }
            }
        }
        self.files: dict[str, Any] = {
            "grid": {
                "routing/floodplain_profile_widths_m": "dummy",
                "routing/floodplain_storage_areas_m2_per_m": "dummy_storage",
                "routing/floodplain_side_slope_m_per_m": "dummy",
                "routing/river_surface_elevation_m": "dummy",
                "routing/river_slope_m_per_m": "dummy_slope",
            }
        }
        self.grid = DummyGrid()


def test_routing_calculate_bankfull_depth_integration() -> None:
    """Test Channels.calculate_bankfull_depth with simulated bankfull discharge and cold-start fallback.

    Verifies that:
    1. When self.var.rivers has 'bankfull_daily_m3_per_s', the bankfull discharge is mapped to grid.
    2. When the column is absent (cold-start spinup), empirical width inversion is used as fallback.
    3. Manning normal depth inversion operate as expected.
    """
    from geb.hydrology.routing import Routing

    routing = object.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(4)  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.arange(4, dtype=np.int32)
    routing._compressed_ds = np.full(4, -1, dtype=np.int32)

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing.config = {
        "max_threads": None,
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 10.0

    var: RoutingVariables = RoutingVariables()
    # 4 cells: cell 0 (overland, river_id -1), cell 1 (river 0), cell 2 (river 1, narrow), cell 3 (river 1, wide)
    var.river_ids = np.array([-1, 0, 1, 1], dtype=np.int32)
    var.river_width_alpha = np.full(4, 7.2, dtype=np.float32)
    var.river_width_beta = np.full(4, 0.5, dtype=np.float32)
    widths = np.array([10.0, 50.0, 100.0, 200.0], dtype=np.float32)
    var.observed_average_river_width = widths.copy()

    # Scenario 1: rivers GeoDataFrame has bankfull_daily_m3_per_s and use_simulated_bankfull_q=True
    rivers_df: gpd.GeoDataFrame = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [40.0, 200.0],
            "median_daily_m3_per_s": [4.0, 20.0],
            "represented_in_grid": [True, True],
        },
        index=[0, 1],
    )
    var.rivers = rivers_df
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)

    h_depth_simulated = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )

    # Cell 2 and Cell 3 both belong to river 1 (Q_bf = 200 m3/s).
    # Cell 2 is width 100 m, Cell 3 is width 200 m -> with the roughness of Bjerklie
    # et al. (2003) the normal depth is the regression depth, h ~ W^(-1.02 / 1.74):
    assert h_depth_simulated[2] > h_depth_simulated[3]
    assert np.isclose(
        h_depth_simulated[2] / h_depth_simulated[3], 2.0 ** (1.02 / 1.74), rtol=1e-3
    )

    # Scenario 2: Year 1 / spinup cold-start (use_simulated_bankfull_q=False)
    var.rivers = _straight_rivers({}, index=[0, 1])
    h_depth_fallback = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=False,
    )
    assert np.all(np.isfinite(h_depth_fallback))
    assert np.all(h_depth_fallback >= 0.1)

    # Scenario 3: Verify strict error handling (never silent fail if use_simulated_bankfull_q=True but Q_bf is missing or null)
    import pytest

    # 3a. Column missing entirely raises KeyError directly (columns must exist)
    with pytest.raises(KeyError):
        routing.channels.calculate_bankfull_depth(
            bankfull_top_width_m=widths,
            use_simulated_bankfull_q=True,
        )

    # 3b. Column contains null values raises ValueError
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [np.nan, 200.0],
            "median_daily_m3_per_s": [np.nan, 20.0],
            "represented_in_grid": [True, True],
        },
        index=[0, 1],
    )
    with pytest.raises(ValueError, match="contains null values"):
        routing.channels.calculate_bankfull_depth(
            bankfull_top_width_m=widths,
            use_simulated_bankfull_q=True,
        )

    # Scenario 4: Respects min_depth_m floor at the smallest discharge the spinup gives
    # (default_minimum_discharge_m3_per_s, 0.01 m3/s)
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [0.01, 0.01],
            "median_daily_m3_per_s": [0.01, 0.01],
            "represented_in_grid": [True, True],
        },
        index=[0, 1],
    )
    h_depth_minimum_q = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )
    assert np.all(h_depth_minimum_q[1:] >= 0.1)

    # Scenario 5: Unrealistic river depth exceeds 250m (deepest river in the world is Congo River at ~220-250m)
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [50000.0, 50000.0],
            "median_daily_m3_per_s": [5000.0, 5000.0],
            "represented_in_grid": [True, True],
        },
        index=[0, 1],
    )
    unrealistic_widths = np.array([0.1, 0.1, 0.1, 0.1], dtype=np.float32)
    with pytest.raises(ValueError, match="exceeds realistic bounds"):
        routing.channels.calculate_bankfull_depth(
            bankfull_top_width_m=unrealistic_widths,
            use_simulated_bankfull_q=True,
        )


def test_routing_updates_rivers_geometry() -> None:
    """Verify that _update_rivers_geometry syncs grid width, depth, and manning to self.var.rivers."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(5)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()
    routing.var.river_width_alpha = np.full(5, 7.2, dtype=np.float32)
    routing.var.river_width_beta = np.full(5, 0.5, dtype=np.float32)
    routing.var.observed_average_river_width = np.full(5, np.nan, dtype=np.float32)

    rivers = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan],
            "depth": [np.nan, np.nan],
            "manning": [np.nan, np.nan],
            "represented_in_grid": [True, True],
        },
        index=[10, 20],
    )
    routing.var.rivers = rivers

    # Grid of 5 cells: cell 0, 1 -> reach 10; cell 2, 3 -> reach 20; cell 4 -> overland (-1)
    routing.var.river_ids = np.array([10, 10, 20, 20, -1], dtype=np.int32)
    width_grid = np.array([20.0, 30.0, 100.0, 100.0, 0.5], dtype=np.float32)
    depth_grid = np.array([2.0, 4.0, 6.0, 8.0, 0.1], dtype=np.float32)
    manning_grid = np.array([0.03, 0.05, 0.02, 0.04, 0.05], dtype=np.float32)

    floodplain_profile_widths_grid_m = np.zeros((5, 10), dtype=np.float32)
    floodplain_profile_widths_grid_m[0:2, 0] = 50.0
    floodplain_profile_widths_grid_m[2:4, 0] = 80.0
    floodplain_side_slope_grid_m_per_m = np.array(
        [2.0, 2.0, 3.0, 3.0, 2.0], dtype=np.float32
    )

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=floodplain_profile_widths_grid_m,
        floodplain_side_slope_grid_m_per_m=floodplain_side_slope_grid_m_per_m,
    )

    # Reach 10: mean width (20+30)/2 = 25, mean depth (2+4)/2 = 3, mean manning (0.03+0.05)/2 = 0.04
    assert np.isclose(routing.var.rivers.loc[10, "width"], 25.0)
    assert np.isclose(routing.var.rivers.loc[10, "depth"], 3.0)
    assert np.isclose(routing.var.rivers.loc[10, "manning"], 0.04)
    assert np.isclose(routing.var.rivers.loc[10, "shape_exponent"], 0.5)
    assert np.isclose(routing.var.rivers.loc[10, "floodplain_profile_width_0_m"], 50.0)
    assert np.isclose(routing.var.rivers.loc[10, "floodplain_side_slope_m_per_m"], 2.0)

    # Reach 20: mean width 100, mean depth 7, mean manning (0.02+0.04)/2 = 0.03
    assert np.isclose(routing.var.rivers.loc[20, "width"], 100.0)
    assert np.isclose(routing.var.rivers.loc[20, "depth"], 7.0)
    assert np.isclose(routing.var.rivers.loc[20, "manning"], 0.03)
    assert np.isclose(routing.var.rivers.loc[20, "floodplain_profile_width_0_m"], 80.0)
    assert np.isclose(routing.var.rivers.loc[20, "floodplain_side_slope_m_per_m"], 3.0)


def test_routing_updates_rivers_geometry_missing_data_raises() -> None:
    """Verify that an assertion error is raised when a represented river has missing geometry data."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()
    routing.var.river_width_alpha = np.full(3, 7.2, dtype=np.float32)
    routing.var.river_width_beta = np.full(3, 0.5, dtype=np.float32)
    routing.var.observed_average_river_width = np.full(3, np.nan, dtype=np.float32)

    rivers = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan],
            "depth": [np.nan, np.nan],
            "manning": [np.nan, np.nan],
            "represented_in_grid": [True, True],
        },
        index=[10, 30],
    )
    routing.var.rivers = rivers

    # Only reach 10 is in the grid; reach 30 is missing
    routing.var.river_ids = np.array([10, 10, -1], dtype=np.int32)
    width_grid = np.array([20.0, 30.0, 0.5], dtype=np.float32)
    depth_grid = np.array([2.0, 4.0, 0.1], dtype=np.float32)
    manning_grid = np.array([0.03, 0.05, 0.05], dtype=np.float32)

    with pytest.raises(
        AssertionError,
        match="All rivers represented in the grid must have width, depth, and manning defined",
    ):
        routing.channels._update_rivers_geometry(
            width_grid=width_grid,
            depth_grid=depth_grid,
            shape_exponent_grid=np.full_like(depth_grid, 0.5),
            levee_depth_grid=depth_grid,
            manning_grid=manning_grid,
            floodplain_profile_widths_grid_m=np.zeros(
                (len(width_grid), 10), dtype=np.float32
            ),
            floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
        )


def test_routing_unobserved_channel_width_depth_estimation() -> None:
    """Verify that unobserved and observed rivers get depth via Manning normal depth."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.arange(3, dtype=np.int32)
    routing._compressed_ds = np.full(3, -1, dtype=np.int32)

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5

    var: RoutingVariables = RoutingVariables()
    # 3 cells: cell 0 (overland, -1), cell 1 (river 10, observed), cell 2 (river 20, unobserved)
    var.river_ids = np.array([-1, 10, 20], dtype=np.int32)
    var.river_width_alpha = np.full(3, 7.2, dtype=np.float32)
    var.river_width_beta = np.full(3, 0.5, dtype=np.float32)

    # River 10 has observed width 50.0m; River 20 has NaN (unobserved)
    var.observed_average_river_width = np.array(
        [np.nan, 50.0, np.nan], dtype=np.float32
    )

    # Q_bf = 100 m3/s for both rivers
    rivers_df: gpd.GeoDataFrame = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [100.0, 100.0],
            "median_daily_m3_per_s": [10.0, 10.0],
            "represented_in_grid": [True, True],
        },
        index=[10, 20],
    )
    var.rivers = rivers_df
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)
    # Flat lowland river surface (S = 1e-4); the roughness follows from the slope,
    # width and depth (Bjerklie et al. 2003, channel_mannings_n)
    routing.grid.var.river_slope_m_per_m = np.full(3, 1e-4, dtype=np.float32)

    q2_val: float = 100.0
    expected_w: float = 7.2 * (q2_val**0.5)
    s0_val: float = 1e-4
    # Centre depth of the parabolic channel (r = 0.5): 1.5 * the mean depth
    expected_h_unobs: float = 1.5 * _bjerklie_mean_depth(q2_val, expected_w, s0_val)
    expected_h_obs: float = 1.5 * _bjerklie_mean_depth(q2_val, 50.0, s0_val)

    input_widths: ArrayFloat32 = np.array([0.5, 50.0, expected_w], dtype=np.float32)

    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=input_widths,
        use_simulated_bankfull_q=True,
    )

    assert np.isclose(float(depths[1]), expected_h_obs, rtol=1e-3)
    assert np.isclose(float(depths[2]), expected_h_unobs, rtol=1e-3)
    # Both carry the bankfull discharge with their own roughness (Manning)
    for i, width in ((1, 50.0), (2, expected_w)):
        assert np.isclose(
            _manning_discharge(width, float(depths[i]) / 1.5, s0_val),
            q2_val,
            rtol=1e-3,
        )


def test_routing_set_router_estimates_width_from_simulated_q2(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify that set_router estimates width from the bankfull discharge for unobserved channels when it is present."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing = Routing.__new__(Routing)
    routing.config = {
        "max_threads": None,
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
        "flood_protection": {},
        "retention_basins": {"release_threshold_factor": 1.0},
        "riverbed_hydraulic_conductivity_multiplier": 0.1,
    }
    routing.default_missing_channel_width = 0.5
    routing.default_minimum_discharge_m3_per_s = 0.01
    routing.retention_max_storage_m3 = np.zeros(0, dtype=np.float32)
    routing.retention_basin_ids = np.full(2, -1, dtype=np.int32)
    routing.retention_basin_data = pd.DataFrame()
    routing.controlled_retention = np.zeros(0, dtype=bool)
    routing.river_network = None  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.arange(2, dtype=np.int32)
    routing._compressed_ds = np.full(2, -1, dtype=np.int32)
    routing._riverbed_hydraulic_conductivity_m_per_s = np.zeros(2, dtype=np.float32)
    monkeypatch.setattr(
        routing,
        "get_floodplain_manning_n",
        lambda: np.full(2, 0.05, dtype=np.float32),
    )

    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([10, 20], dtype=np.int32)
    var.river_width_alpha = np.full(2, 7.2, dtype=np.float32)
    var.river_width_beta = np.full(2, 0.5, dtype=np.float32)
    var.river_storage_alpha = np.ones(2, dtype=np.float32)
    var.river_storage_beta = np.full(2, 0.6, dtype=np.float32)
    var.water_stage_m = np.zeros(2, dtype=np.float32)
    var.river_storage_m3 = np.zeros(2, dtype=np.float64)
    # Cell 0 has observed width 30.0m, cell 1 is unobserved
    var.observed_average_river_width = np.array([30.0, np.nan], dtype=np.float32)

    # Both rivers have Q_bf = 64 m3/s. Expected width: 7.2 * 64^0.5 = 7.2 * 8 = 57.6 m
    rivers_df: gpd.GeoDataFrame = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [64.0, 64.0],
            "median_daily_m3_per_s": [6.4, 6.4],
            "mean_daily_m3_per_s": [64.0, 64.0],
            "represented_in_grid": [True, True],
            "width": [np.nan, np.nan],
            "depth": [np.nan, np.nan],
            "manning": [np.nan, np.nan],
            # natural reaches: no levees above bankfull, isolates the width estimate
            "flood_protection_standard": [2.0, 2.0],
            "has_flood_protection": [False, False],
            "bankfull_return_period_years": [1.4, 1.4],
        },
        index=[10, 20],
    )
    var.rivers = rivers_df
    routing.var = var
    _no_closed_flood_years(routing)

    # Mock grid objects required by set_router
    class DummyGridVar:
        waterbody_outflow_points: np.ndarray = np.array([-1, -1], dtype=np.int32)
        river_mannings: ArrayFloat32 = np.array([0.03, 0.03], dtype=np.float32)
        river_slope_m_per_m: ArrayFloat32 = np.array([0.001, 0.001], dtype=np.float32)
        river_length: ArrayFloat32 = np.array([1000.0, 1000.0], dtype=np.float32)
        waterbody_ids: np.ndarray = np.array([-1, -1], dtype=np.int32)
        upstream_area: ArrayFloat32 = np.array([1e6, 2e6], dtype=np.float32)

    class DummyGroundwater:
        hydraulic_conductivity_m_per_day: np.ndarray = np.array(
            [[10.0, 10.0]], dtype=np.float32
        )

    class DummyGrid:
        var = DummyGridVar()

        def load2d(self, *args: Any, **kwargs: Any) -> np.ndarray:
            if args and args[0] == "dummy_slope":
                return np.full(2, 1e-4, dtype=np.float32)
            return np.zeros(2, dtype=np.float32)

        def load3d(self, path: Any, *args: Any, **kwargs: Any) -> np.ndarray:
            widths = np.full((10, 2), 100.0, dtype=np.float32)
            if path == "dummy_storage":
                from geb.hydrology.routing.river_surface import width_profile_areas_m2

                return width_profile_areas_m2(widths.T).T
            return widths

    class DummyWaterbodiesVar:
        waterbody_outflow_linear_mapping = np.zeros(0, dtype=np.int32)
        lake_area = np.zeros(0, dtype=np.float32)
        lake_factor = np.zeros(0, dtype=np.float32)
        outflow_height = np.zeros(0, dtype=np.float32)
        storage = np.zeros(0, dtype=np.float32)

    class DummyWaterbodies:
        n = 0
        var = DummyWaterbodiesVar()

    class DummyHydrology:
        waterbodies = DummyWaterbodies()
        groundwater = DummyGroundwater()

    routing.grid = DummyGrid()  # ty:ignore[invalid-assignment]
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.hydrology = DummyHydrology()  # ty:ignore[invalid-assignment]

    class MockRouter:
        def initialize_stage(self, **kwargs: Any) -> None:
            pass

    monkeypatch.setattr(
        "geb.hydrology.routing.LocalInertial",
        lambda **kwargs: MockRouter(),
    )
    # The rivers already carry their protection standards; no standards table in this test.
    monkeypatch.setattr(
        Routing, "_assign_flood_protection_standards", lambda self, r: None
    )

    # The channel cache may still reflect the previous waterbody map.
    routing._compressed_ds = np.array([1, 1], dtype=np.int32)
    np.testing.assert_array_equal(routing.channels._flood_slope_cells, [0])
    routing._compressed_ds.fill(-1)
    routing.set_router()
    assert routing.channels._flood_slope_cells.size == 0

    # Unobserved cell (index 1) should have estimated width 57.6m, observed cell should keep 30.0m
    expected_unobserved_w: float = 7.2 * (64.0**0.5)
    assert np.isclose(routing.var.river_width[0], 30.0)
    assert np.isclose(routing.var.river_width[1], expected_unobserved_w, rtol=1e-3)
    assert np.isclose(routing.var.rivers.loc[10, "width"], 30.0)
    assert np.isclose(
        routing.var.rivers.loc[20, "width"], expected_unobserved_w, rtol=1e-3
    )


def test_unrepresented_river_geometry_confluence() -> None:
    """Verify that unrepresented rivers at confluences combine bankfull Q and parameters."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(4)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 10 and 20 are represented; Reach 30 is unrepresented and receives both
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [True, True, False],
            "downstream_ID": [30, 30, -1],
            "shreve_stream_order": [1, 1, 2],
            "uparea_m2": [1e6, 1e6, 2e6],
            "bankfull_daily_m3_per_s": [50.0, 100.0, np.nan],
            "width_is_observed": [False, False, False],
        },
        index=[10, 20, 30],
    )
    routing.var.rivers = rivers

    # 4 cells: cell 0, 1 -> reach 10; cell 2, 3 -> reach 20
    routing.var.river_ids = np.array([10, 10, 20, 20], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([50.0, 50.0, 74.0, 74.0], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.0, 1.0, 1.5, 1.5], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03, 0.03, 0.04, 0.04], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.0, 7.0, 7.4, 7.4], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5, 0.5, 0.5, 0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.full(4, np.nan, dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Reach 30 must have combined bankfull discharge Q = 50 + 100 = 150 m3/s
    q30: float = float(routing.var.rivers.loc[30, "bankfull_daily_m3_per_s"])
    assert np.isclose(q30, 150.0)

    # Discharge-weighted alpha: (50 * 7.0 + 100 * 7.4) / 150 = 7.2667
    alpha30: float = float(routing.var.rivers.loc[30, "river_width_alpha"])
    assert np.isclose(alpha30, 7.26667, rtol=1e-3)

    # Discharge-weighted Manning: (50 * 0.03 + 100 * 0.04) / 150 = 0.03667
    manning30: float = float(routing.var.rivers.loc[30, "manning"])
    assert np.isclose(manning30, 0.03667, rtol=1e-3)

    # Estimated width: alpha30 * 150^0.5
    w30: float = float(routing.var.rivers.loc[30, "width"])
    assert np.isclose(w30, alpha30 * (150.0**0.5), rtol=1e-3)

    # Estimated depth via Manning normal depth: 1.5 * (manning30 * 150 / (w30 * sqrt(0.001)))^0.6
    h30: float = float(routing.var.rivers.loc[30, "depth"])
    expected_h30: float = 1.5 * ((manning30 * 150.0 / (w30 * np.sqrt(0.001))) ** 0.6)
    assert np.isclose(h30, expected_h30, rtol=1e-3)


def test_unrepresented_river_geometry_iterative_cascade() -> None:
    """Verify that multi-step chains of unrepresented rivers are resolved iteratively."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(2)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 1 is represented, Reach 2 is unrepresented, Reach 3 is unrepresented (1 -> 2 -> 3)
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [True, False, False],
            "downstream_ID": [2, 3, -1],
            "shreve_stream_order": [1, 2, 3],
            "uparea_m2": [1e6, 2e6, 3e6],
            "bankfull_daily_m3_per_s": [64.0, np.nan, np.nan],
            "width_is_observed": [False, False, False],
        },
        index=[1, 2, 3],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([1, 1], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([57.6, 57.6], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.2, 1.2], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03, 0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2, 7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5, 0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.full(2, np.nan, dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Both Reach 2 and Reach 3 should be resolved
    assert np.isclose(float(routing.var.rivers.loc[2, "bankfull_daily_m3_per_s"]), 64.0)
    assert np.isclose(float(routing.var.rivers.loc[3, "bankfull_daily_m3_per_s"]), 64.0)
    assert np.isclose(float(routing.var.rivers.loc[2, "width"]), 57.6)
    assert np.isclose(float(routing.var.rivers.loc[3, "width"]), 57.6)
    expected_h2 = 1.5 * ((0.03 * 64.0 / (57.6 * np.sqrt(0.001))) ** 0.6)
    expected_h3 = 1.5 * ((0.03 * 64.0 / (57.6 * np.sqrt(1e-4))) ** 0.6)
    assert np.isclose(float(routing.var.rivers.loc[2, "depth"]), expected_h2, rtol=1e-3)
    assert np.isclose(float(routing.var.rivers.loc[3, "depth"]), expected_h3, rtol=1e-3)


def test_unrepresented_river_chain_with_equal_shreve_order() -> None:
    """A chain of reaches without confluences, listed downstream first, all Shreve order 1.

    The reaches are resolved from upstream to downstream by upstream area, so the
    downstream reach takes the bankfull discharge of the reach above it, not a fallback.
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(2)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 1 is represented, Reach 2 is unrepresented, Reach 3 is unrepresented (1 -> 2 -> 3)
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [False, False, True],
            "downstream_ID": [-1, 3, 2],
            "shreve_stream_order": [1, 1, 1],
            "uparea_m2": [3e6, 2e6, 1e6],
            "bankfull_daily_m3_per_s": [np.nan, np.nan, 64.0],
            "width_is_observed": [False, False, False],
        },
        index=[3, 2, 1],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([1, 1], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([57.6, 57.6], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.2, 1.2], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03, 0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2, 7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5, 0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.full(2, np.nan, dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
    )

    for reach in (2, 3):
        assert np.isclose(
            float(routing.var.rivers.loc[reach, "bankfull_daily_m3_per_s"]),
            64.0,
        )


def test_unrepresented_river_cascade_with_bankfull_multiplier() -> None:
    """Verify that unrepresented cascades do not compound bankfull multiplier across hops or distort weights."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    # Configure calibration multiplier to 2.0 to verify non-compounding
    routing.model = DummyModel(2.0)  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(2)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 1 is represented, Reach 2 is unrepresented, Reach 3 is unrepresented (1 -> 2 -> 3)
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [True, False, False],
            "downstream_ID": [2, 3, -1],
            "shreve_stream_order": [1, 2, 3],
            "uparea_m2": [1e6, 2e6, 3e6],
            "bankfull_daily_m3_per_s": [64.0, np.nan, np.nan],
            "width_is_observed": [False, False, False],
        },
        index=[1, 2, 3],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([1, 1], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([57.6, 57.6], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.2, 1.2], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03, 0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2, 7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5, 0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.full(2, np.nan, dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # 1. Raw summed Q (64.0 m3/s) must be propagated to both reach 2 and 3 without compounding to 128 or 256
    assert np.isclose(float(routing.var.rivers.loc[2, "bankfull_daily_m3_per_s"]), 64.0)
    assert np.isclose(float(routing.var.rivers.loc[3, "bankfull_daily_m3_per_s"]), 64.0)

    # 2. Weights must sum to 1.0 (not 0.5), so Manning roughness and alpha/beta must NOT be scaled down
    assert np.isclose(float(routing.var.rivers.loc[2, "manning"]), 0.03)
    assert np.isclose(float(routing.var.rivers.loc[3, "manning"]), 0.03)
    assert np.isclose(float(routing.var.rivers.loc[2, "river_width_alpha"]), 7.2)
    assert np.isclose(float(routing.var.rivers.loc[3, "river_width_alpha"]), 7.2)

    # 3. Geometry must apply the multiplier (2.0) exactly once: Q_bf = 64.0 * 2.0 = 128.0 m3/s
    expected_w: float = 7.2 * (128.0**0.5)
    expected_h2: float = 1.5 * ((0.03 * 128.0 / (expected_w * np.sqrt(0.001))) ** 0.6)
    expected_h3: float = 1.5 * ((0.03 * 128.0 / (expected_w * np.sqrt(1e-4))) ** 0.6)
    assert np.isclose(float(routing.var.rivers.loc[2, "width"]), expected_w)
    assert np.isclose(float(routing.var.rivers.loc[3, "width"]), expected_w)
    assert np.isclose(float(routing.var.rivers.loc[2, "depth"]), expected_h2, rtol=1e-3)
    assert np.isclose(float(routing.var.rivers.loc[3, "depth"]), expected_h3, rtol=1e-3)


def test_unrepresented_river_isolated_no_upstream_retains_nan() -> None:
    """Verify that an unrepresented river without upstream segments retains NaN."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 10 is represented; Reach 99 is unrepresented and has NO upstream rivers
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan],
            "depth": [np.nan, np.nan],
            "manning": [np.nan, np.nan],
            "represented_in_grid": [True, False],
            "downstream_ID": [-1, -1],
            "shreve_stream_order": [1, 1],
            "uparea_m2": [1e6, 1e6],
            "bankfull_daily_m3_per_s": [40.0, np.nan],
            "width_is_observed": [False, False],
        },
        index=[10, 99],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([10], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([20.0], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.5], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.full(1, np.nan, dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Reach 10 is updated; Reach 99 has no upstream segments and must remain NaN
    assert not np.isnan(float(routing.var.rivers.loc[10, "width"]))
    assert np.isnan(float(routing.var.rivers.loc[99, "width"]))
    assert np.isnan(float(routing.var.rivers.loc[99, "depth"]))
    assert np.isnan(float(routing.var.rivers.loc[99, "bankfull_daily_m3_per_s"]))


def test_unrepresented_river_confluence_with_isolated_headwater() -> None:
    """Verify that an unrepresented reach is resolved even if one upstream branch is an unrepresented headwater."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 10 is represented -> flows into 30
    # Reach 20 is unrepresented headwater (no upstream) -> flows into 30
    # Reach 30 is unrepresented confluence
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [True, False, False],
            "downstream_ID": [30, 30, -1],
            "shreve_stream_order": [1, 1, 2],
            "uparea_m2": [1e6, 1e6, 2e6],
            "bankfull_daily_m3_per_s": [49.0, np.nan, np.nan],
            "width_is_observed": [False, False, False],
        },
        index=[10, 20, 30],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([10], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([50.4], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.5], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.full(1, np.nan, dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Reach 20 retains NaN (isolated headwater)
    assert np.isnan(float(routing.var.rivers.loc[20, "width"]))
    # Reach 30 is not blocked by 20 and gets resolved from 10
    assert not np.isnan(float(routing.var.rivers.loc[30, "width"]))
    assert np.isclose(float(routing.var.rivers.loc[30, "width"]), 50.4)
    assert np.isclose(
        float(routing.var.rivers.loc[30, "bankfull_daily_m3_per_s"]), 49.0
    )


def test_unrepresented_river_inherits_single_upstream_observed_width() -> None:
    """Verify that an unrepresented river inherits its upstream observed width rather than calculating from Q."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 10 is represented with observed width; Reach 20 is unrepresented
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan],
            "depth": [np.nan, np.nan],
            "manning": [np.nan, np.nan],
            "represented_in_grid": [True, False],
            "downstream_ID": [20, -1],
            "shreve_stream_order": [1, 2],
            "uparea_m2": [1e6, 2e6],
            "bankfull_daily_m3_per_s": [36.0, np.nan],
            "width_is_observed": [True, False],
        },
        index=[10, 20],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([10], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([80.0], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.2], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.array([80.0], dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Reach 20 must inherit the exact observed width of 80.0m (instead of 7.2 * 36^0.5 = 43.2m)
    w20: float = float(routing.var.rivers.loc[20, "width"])
    assert np.isclose(w20, 80.0)
    assert bool(routing.var.rivers.loc[20, "width_is_observed"])

    # Depth uses Manning normal depth inversion: 1.5 * ((0.03 * 36.0) / (80.0 * sqrt(0.001)))^0.6
    expected_depth: float = 1.5 * (((0.03 * 36.0) / (80.0 * np.sqrt(0.001))) ** 0.6)
    h20: float = float(routing.var.rivers.loc[20, "depth"])
    assert np.isclose(h20, expected_depth, rtol=1e-3)


def test_unrepresented_river_confluence_both_observed_widths() -> None:
    """Verify that unrepresented confluence combines multiple upstream observed widths via power law."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(2)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 10 and 20 are represented with observed widths; Reach 30 is unrepresented confluence
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [True, True, False],
            "downstream_ID": [30, 30, -1],
            "shreve_stream_order": [1, 1, 2],
            "uparea_m2": [1e6, 1e6, 2e6],
            "bankfull_daily_m3_per_s": [50.0, 50.0, np.nan],
            "width_is_observed": [True, True, False],
        },
        index=[10, 20, 30],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([10, 20], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([40.0, 30.0], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.0, 1.0], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03, 0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2, 7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5, 0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.array([40.0, 30.0], dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Power law combination: sqrt(40^2 + 30^2) = sqrt(1600 + 900) = sqrt(2500) = 50.0m
    w30: float = float(routing.var.rivers.loc[30, "width"])
    assert np.isclose(w30, 50.0)
    assert bool(routing.var.rivers.loc[30, "width_is_observed"])


def test_unrepresented_river_confluence_one_observed_one_unobserved() -> None:
    """Verify that an unrepresented confluence with one observed and one unobserved river combines widths and sets width_is_observed."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(2)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 10 has observed width 40m, Reach 20 is unobserved with estimated width 30m
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [True, True, False],
            "downstream_ID": [30, 30, -1],
            "shreve_stream_order": [1, 1, 2],
            "uparea_m2": [1e6, 1e6, 2e6],
            "bankfull_daily_m3_per_s": [50.0, 50.0, np.nan],
            "width_is_observed": [True, False, False],
        },
        index=[10, 20, 30],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([10, 20], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([40.0, 30.0], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.0, 1.0], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03, 0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2, 7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5, 0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.array(
        [40.0, np.nan], dtype=np.float32
    )

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Combined width: sqrt(40^2 + 30^2) = 50.0m
    w30: float = float(routing.var.rivers.loc[30, "width"])
    assert np.isclose(w30, 50.0)
    assert bool(routing.var.rivers.loc[30, "width_is_observed"])


def test_unrepresented_river_cascade_propagates_observed_width() -> None:
    """Verify that multi-step cascading unrepresented reaches propagate the observed width."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 1 is represented (observed 60m) -> Reach 2 (unrepresented) -> Reach 3 (unrepresented)
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan, np.nan],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [np.nan, np.nan, np.nan],
            "represented_in_grid": [True, False, False],
            "downstream_ID": [2, 3, -1],
            "shreve_stream_order": [1, 2, 3],
            "uparea_m2": [1e6, 2e6, 3e6],
            "bankfull_daily_m3_per_s": [64.0, np.nan, np.nan],
            "width_is_observed": [True, False, False],
        },
        index=[1, 2, 3],
    )
    routing.var.rivers = rivers

    routing.var.river_ids = np.array([1], dtype=np.int32)
    width_grid: ArrayFloat32 = np.array([60.0], dtype=np.float32)
    depth_grid: ArrayFloat32 = np.array([1.2], dtype=np.float32)
    manning_grid: ArrayFloat32 = np.array([0.03], dtype=np.float32)
    routing.var.river_width_alpha = np.array([7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.array([60.0], dtype=np.float32)

    routing.channels._update_rivers_geometry(
        width_grid=width_grid,
        depth_grid=depth_grid,
        shape_exponent_grid=np.full_like(depth_grid, 0.5),
        levee_depth_grid=depth_grid,
        manning_grid=manning_grid,
        floodplain_profile_widths_grid_m=np.zeros(
            (len(width_grid), 10), dtype=np.float32
        ),
        floodplain_side_slope_grid_m_per_m=np.full_like(width_grid, 2.0),
    )

    # Both Reach 2 and Reach 3 should inherit the 60.0m observed width and be marked observed
    assert np.isclose(float(routing.var.rivers.loc[2, "width"]), 60.0)
    assert np.isclose(float(routing.var.rivers.loc[3, "width"]), 60.0)
    assert bool(routing.var.rivers.loc[2, "width_is_observed"])
    assert bool(routing.var.rivers.loc[3, "width_is_observed"])


def test_unrepresented_river_non_positive_width_raises_assertion() -> None:
    """Verify that non-positive upstream channel width raises an AssertionError."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    routing.var = RoutingVariables()

    # Reach 1 is represented with invalid width <= 0; Reach 2 is unrepresented
    rivers: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "width": [np.nan, np.nan],
            "depth": [np.nan, np.nan],
            "manning": [np.nan, np.nan],
            "represented_in_grid": [True, False],
            "downstream_ID": [2, -1],
            "shreve_stream_order": [1, 2],
            "uparea_m2": [1e6, 2e6],
            "bankfull_daily_m3_per_s": [36.0, np.nan],
            "width_is_observed": [False, False],
        },
        index=[1, 2],
    )
    routing.var.rivers = rivers
    routing.var.river_ids = np.array([1], dtype=np.int32)
    routing.var.river_width_alpha = np.array([7.2], dtype=np.float32)
    routing.var.river_width_beta = np.array([0.5], dtype=np.float32)
    routing.var.observed_average_river_width = np.full(1, np.nan, dtype=np.float32)

    with pytest.raises(AssertionError, match="must be strictly positive"):
        routing.channels._update_rivers_geometry(
            width_grid=np.array([0.0], dtype=np.float32),
            depth_grid=np.array([1.0], dtype=np.float32),
            shape_exponent_grid=np.full_like(np.array([1.0], dtype=np.float32), 0.5),
            levee_depth_grid=np.array([1.0], dtype=np.float32),
            manning_grid=np.array([0.03], dtype=np.float32),
            floodplain_profile_widths_grid_m=np.zeros((1, 10), dtype=np.float32),
            floodplain_side_slope_grid_m_per_m=np.array([2.0], dtype=np.float32),
        )


def test_parabolic_channel_geometry_and_mean_depth_conversion() -> None:
    """Verify that calculate_bankfull_depth scales mean channel depth to centerline depth.

    For a parabolic channel (shape_exponent r = 0.5), cross-sectional area is
    A = (2/3) * W * h_centerline. Bankfull mean depth is h_mean = A / W = (2/3) * h_centerline.
    Therefore, the maximum centerline depth must equal 1.5 * h_mean so that bankfull
    area exactly reproduces hydraulic geometry expectations.
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.array([0], dtype=np.int32)
    routing._compressed_ds = np.array([-1], dtype=np.int32)

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 10.0

    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([0], dtype=np.int32)
    var.river_width_alpha = np.array([7.2], dtype=np.float32)
    var.river_width_beta = np.array([0.5], dtype=np.float32)
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [100.0],
            "median_daily_m3_per_s": [10.0],
            "represented_in_grid": [True],
        },
        index=[0],
    )
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)
    # Flat lowland river surface (S = 1e-4); the roughness follows from the slope,
    # width and depth (Bjerklie et al. 2003, channel_mannings_n)
    routing.grid.var.river_slope_m_per_m = np.full(1, 1e-4, dtype=np.float32)

    # Bankfull Q = 100 m3/s, pit slope = 1e-4, roughness of Bjerklie et al. (2003)
    q_bf: float = 100.0
    w_expected: float = 7.2 * (q_bf**0.5)
    mean_depth_expected: float = _bjerklie_mean_depth(q_bf, w_expected, 1e-4)

    # 1. Unobserved / matching width reach: W = w_expected
    widths: ArrayFloat32 = np.array([w_expected], dtype=np.float32)
    routing.var.observed_average_river_width = widths.copy()
    var.observed_average_river_width = widths.copy()
    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )

    # Centerline depth should be 1.5 * mean_depth for r = 0.5
    expected_centerline_depth: float = 1.5 * mean_depth_expected
    assert np.isclose(float(depths[0]), expected_centerline_depth, rtol=1e-3)

    # Parabolic cross-sectional area: A_bf = (2/3) * W * h_centerline
    # This must equal W * h_mean
    parabolic_area: float = (2.0 / 3.0) * float(widths[0]) * float(depths[0])
    expected_area: float = float(widths[0]) * mean_depth_expected
    assert np.isclose(parabolic_area, expected_area, rtol=1e-3)

    # 2. Narrow constriction reach (half width): the regression depth scales as
    # W^(-1.02 / 1.74), so half the width is 2^(1.02 / 1.74) times deeper
    narrow_widths: ArrayFloat32 = np.array([0.5 * w_expected], dtype=np.float32)
    var.observed_average_river_width = narrow_widths.copy()
    narrow_depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=narrow_widths,
        use_simulated_bankfull_q=True,
    )
    assert np.isclose(
        float(narrow_depths[0]),
        2.0 ** (1.02 / 1.74) * expected_centerline_depth,
        rtol=1e-3,
    )


def test_routing_calculate_bankfull_depth_continuity_scaling_with_observed_width() -> (
    None
):
    """Verify that calculate_bankfull_depth scales depth with observed width so each reach carries the bankfull discharge.

    With the roughness of Bjerklie et al. (2003) the depth scales as W^(-1.02 / 1.74).
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(4)  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.arange(4, dtype=np.int32)
    routing._compressed_ds = np.full(4, -1, dtype=np.int32)

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 10.0

    q2_flood: float = 100.0  # m3/s
    w_expected: float = 7.2 * (q2_flood**0.5)  # 72.0 m
    expected_mean_depth: float = _bjerklie_mean_depth(q2_flood, w_expected, 1e-4)
    expected_centerline_depth: float = 1.5 * expected_mean_depth
    width_depth_exponent: float = 1.02 / 1.74

    # 4 reaches:
    # Reach 0: matching expected width (72 m)
    # Reach 1: wide reach (2 * 72 = 144 m)
    # Reach 2: narrow reach (0.5 * 72 = 36 m)
    # Reach 3: constriction (0.25 * 72 = 18 m)
    widths: ArrayFloat32 = np.array(
        [w_expected, 2.0 * w_expected, 0.5 * w_expected, 0.25 * w_expected],
        dtype=np.float32,
    )

    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([0, 1, 2, 3], dtype=np.int32)
    var.observed_average_river_width = widths.copy()
    var.river_width_alpha = np.array([120.0, 180.0, 95.0, 150.0], dtype=np.float32)
    var.river_width_beta = np.full(4, 0.5, dtype=np.float32)
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [q2_flood] * 4,
            "median_daily_m3_per_s": [0.1 * q2_flood] * 4,
            "represented_in_grid": [True] * 4,
        },
        index=[0, 1, 2, 3],
    )
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)
    # Flat lowland river surface (S = 1e-4); the roughness follows from the slope,
    # width and depth (Bjerklie et al. 2003, channel_mannings_n)
    routing.grid.var.river_slope_m_per_m = np.full(4, 1e-4, dtype=np.float32)

    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )

    # 1. Matching width reach: depth equals baseline expected centerline depth
    assert np.isclose(float(depths[0]), expected_centerline_depth, rtol=1e-3)

    # 2. Wide reach (2x width): depth scales by 0.5^(1.02 / 1.74)
    assert np.isclose(
        float(depths[1]),
        0.5**width_depth_exponent * expected_centerline_depth,
        rtol=1e-3,
    )

    # 3. Narrow reach (0.5x width): depth scales by 2^(1.02 / 1.74)
    assert np.isclose(
        float(depths[2]),
        2.0**width_depth_exponent * expected_centerline_depth,
        rtol=1e-3,
    )

    # 4. Constriction (0.25x width): depth scales by 4^(1.02 / 1.74)
    assert np.isclose(
        float(depths[3]),
        4.0**width_depth_exponent * expected_centerline_depth,
        rtol=1e-3,
    )

    # 5. Manning bankfull discharge Q = W * h_mean^(5/3) * sqrt(S) / n, with each reach's
    # own roughness n (channel_mannings_n), is the bankfull discharge in all reaches
    for i in range(4):
        h_mean_i: float = float(depths[i]) / 1.5
        q_conveyance: float = _manning_discharge(float(widths[i]), h_mean_i, 1e-4)
        assert np.isclose(q_conveyance, q2_flood, rtol=1e-3)

    # 6. Cold-start fallback (use_simulated_bankfull_q = False): operates without error and produces positive finite depths
    fallback_depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=False,
    )
    assert np.all(np.isfinite(fallback_depths))
    assert np.all(fallback_depths >= 0.1)


def test_routing_missing_config_keys_raise_key_error() -> None:
    """Verify that calculate_bankfull_depth raises KeyError if required config keys are missing."""
    from geb.hydrology.routing import Routing

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    widths: ArrayFloat32 = np.array([50.0], dtype=np.float32)

    # Missing river_width entirely raises KeyError
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
    }
    with pytest.raises(KeyError):
        routing.channels.calculate_bankfull_depth(
            widths, use_simulated_bankfull_q=False
        )


def test_routing_calculate_bankfull_width() -> None:
    """Test Channels.calculate_bankfull_width with simulated bankfull discharge and cold start."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 10.0
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([-1, 0, 1], dtype=np.int32)
    var.river_width_alpha = np.full(3, 7.2, dtype=np.float32)
    var.river_width_beta = np.full(3, 0.5, dtype=np.float32)
    var.observed_average_river_width = np.array(
        [np.nan, 50.0, np.nan], dtype=np.float32
    )
    var.rivers = gpd.GeoDataFrame(
        {
            "bankfull_daily_m3_per_s": [100.0, 100.0],
            "mean_daily_m3_per_s": [100.0, 100.0],
            "represented_in_grid": [True, True],
        },
        index=[0, 1],
    )
    import types

    grid_var = types.SimpleNamespace(
        upstream_area=np.zeros(3, dtype=np.float32),
        waterbody_ids=np.full(3, -1, dtype=np.int32),
    )
    routing.grid = types.SimpleNamespace(var=grid_var)  # ty:ignore[invalid-assignment]
    routing._compressed_ds = np.full(3, -1, dtype=np.int32)
    routing.var = var
    routing.floodplain_profile_widths_m = np.full((3, 10), 1000.0, dtype=np.float32)

    # Cold start (use_simulated_bankfull_q=False): observed width preserved, unobserved gets default_missing
    widths_cold: ArrayFloat32 = routing.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=False
    )
    assert widths_cold[0] == 10.0
    assert widths_cold[1] == 50.0
    assert widths_cold[2] == 10.0

    # Simulated bankfull discharge (use_simulated_bankfull_q=True): cell 2 estimated as 7.2 * 100^0.5 = 72.0
    widths_q2: ArrayFloat32 = routing.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=True
    )
    assert widths_q2[0] == 10.0
    assert widths_q2[1] == 50.0
    assert np.isclose(float(widths_q2[2]), 72.0)


def test_routing_unobserved_river_width_and_depth_uses_parameters() -> None:
    """Verify that unobserved rivers use alpha/beta for width and Manning normal depth for depth."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(1)  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.array([0], dtype=np.int32)
    routing._compressed_ds = np.array([-1], dtype=np.int32)

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 0.5
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([42], dtype=np.int32)
    var.river_width_alpha = np.array([7.2], dtype=np.float32)
    var.river_width_beta = np.array([0.5], dtype=np.float32)
    # River 42 has NO observed width
    var.observed_average_river_width = np.array([np.nan], dtype=np.float32)
    q2_val: float = 110.71
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [q2_val],
            "median_daily_m3_per_s": [0.1 * q2_val],
            "mean_daily_m3_per_s": [q2_val],
            "represented_in_grid": [True],
        },
        index=[42],
    )
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)
    # Flat lowland river surface (S = 1e-4); the roughness follows from the slope,
    # width and depth (Bjerklie et al. 2003, channel_mannings_n)
    routing.grid.var.river_slope_m_per_m = np.full(1, 1e-4, dtype=np.float32)
    routing.floodplain_profile_widths_m = np.full((1, 10), 1000.0, dtype=np.float32)

    # 1. Width calculation uses alpha * Q^beta = 7.2 * 110.71^0.5 = ~75.76 m
    widths: ArrayFloat32 = routing.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=True
    )
    expected_w: float = 7.2 * (q2_val**0.5)
    assert np.isclose(float(widths[0]), expected_w, rtol=1e-3)

    # For an unconstrained channel (bankfull_top_width_m == expected_w), depth is Manning normal depth:
    depths_unconstrained: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )
    expected_mean_depth: float = _bjerklie_mean_depth(q2_val, expected_w, 1e-4)
    expected_centerline_depth: float = 1.5 * expected_mean_depth
    assert np.isclose(
        float(depths_unconstrained[0]), expected_centerline_depth, rtol=1e-3
    )

    # 2. When bankfull width is constrained below expected width (e.g. by narrow floodplain),
    # depth scales as (expected_w / constrained_w)^(1.02 / 1.74) so the channel still
    # carries the bankfull discharge (regression of Bjerklie et al. 2003):
    constrained_widths: ArrayFloat32 = np.array([10.0], dtype=np.float32)
    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=constrained_widths,
        use_simulated_bankfull_q=True,
    )
    conveyance_ratio: float = (expected_w / 10.0) ** (1.02 / 1.74)
    assert np.isclose(
        float(depths[0]), expected_centerline_depth * conveyance_ratio, rtol=1e-3
    )


def test_bankfull_discharge_multiplier_scaling() -> None:
    """Verifies that bankfull_discharge_multiplier scales bankfull discharge, width, and depth."""
    from geb.hydrology.routing import Routing, RoutingVariables

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    def make_routing(mult: float) -> Routing:
        r: Routing = Routing.__new__(Routing)
        r.model = DummyModel(mult)  # ty:ignore[invalid-assignment]
        r.grid = DummyGrid(2)  # ty:ignore[invalid-assignment]
        r._compressed_routing_seq = np.arange(2, dtype=np.int32)
        r._compressed_ds = np.full(2, -1, dtype=np.int32)
        r.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
        r.config = {
            "river_width": {
                "default_alpha": 7.2,
                "beta": 0.5,
            },
            "river_depth": {
                "min_depth_m": 0.1,
                "shape_exponent": 0.5,
            },
        }
        r.default_missing_channel_width = 0.5
        var = RoutingVariables()
        var.river_ids = np.array([10, 20], dtype=np.int32)
        var.river_width_alpha = np.array([7.2, 7.2], dtype=np.float32)
        var.river_width_beta = np.array([0.5, 0.5], dtype=np.float32)
        # Reach 10 has observed width 50m; Reach 20 is unobserved (NaN)
        var.observed_average_river_width = np.array([50.0, np.nan], dtype=np.float32)
        var.rivers = _straight_rivers(
            {
                "bankfull_daily_m3_per_s": [100.0, 100.0],
                "median_daily_m3_per_s": [10.0, 10.0],
                "mean_daily_m3_per_s": [25.0, 25.0],
                "represented_in_grid": [True, True],
            },
            index=[10, 20],
        )
        r.var = var
        _no_closed_flood_years(r)
        _no_resolved_channels(r)
        r.floodplain_profile_widths_m = np.full((2, 10), 1000.0, dtype=np.float32)
        return r

    r_base: Routing = make_routing(1.0)
    w_base: ArrayFloat32 = r_base.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=True
    )
    d_base: ArrayFloat32 = r_base.channels.calculate_bankfull_depth(
        bankfull_top_width_m=w_base, use_simulated_bankfull_q=True
    )

    # Multiplier = 2.0
    r_high: Routing = make_routing(2.0)
    w_high: ArrayFloat32 = r_high.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=True
    )
    d_high: ArrayFloat32 = r_high.channels.calculate_bankfull_depth(
        bankfull_top_width_m=w_high, use_simulated_bankfull_q=True
    )

    # Multiplier = 0.5
    r_low: Routing = make_routing(0.5)
    w_low: ArrayFloat32 = r_low.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=True
    )
    d_low: ArrayFloat32 = r_low.channels.calculate_bankfull_depth(
        bankfull_top_width_m=w_low, use_simulated_bankfull_q=True
    )

    # 1. Observed width reach (index 0): the observed width is the water width at the
    # mean discharge; the bankfull width follows from it by the parabolic channel shape,
    # W_bf = W_obs * (Q_bf / Q_mean)^(r / (r + 5/3)) = W_obs * (Q_bf / Q_mean)^(3/13).
    # The multiplier scales Q_bf and therefore the bankfull width by Q_mult^(3/13).
    width_exponent: float = 0.5 / (0.5 + 5.0 / 3.0)
    assert np.isclose(w_base[0], 50.0 * (100.0 / 25.0) ** width_exponent, rtol=1e-3)
    assert np.isclose(w_high[0] / w_base[0], 2.0**width_exponent, rtol=1e-3)
    assert np.isclose(w_low[0] / w_base[0], 0.5**width_exponent, rtol=1e-3)

    # The depth of the regression of Bjerklie et al. (2003) (the Manning normal depth
    # with its roughness) scales with Q^(1 / 1.74) W^(-1.02 / 1.74)
    # = Q_mult^((1 - 1.02 * 3/13) / 1.74)
    depth_exponent: float = (1.0 - 1.02 * width_exponent) / 1.74
    assert np.isclose(d_high[0] / d_base[0], 2.0**depth_exponent, rtol=1e-3)
    assert np.isclose(d_low[0] / d_base[0], 0.5**depth_exponent, rtol=1e-3)

    # 2. Unobserved width reach (index 1): width scales with Q_mult^beta = Q_mult^0.5
    assert np.isclose(w_high[1] / w_base[1], 2.0**0.5, rtol=1e-3)
    assert np.isclose(w_low[1] / w_base[1], 0.5**0.5, rtol=1e-3)

    # For unobserved reach (W ~ Q^0.5), the depth scales with Q_mult^((1 - 1.02 * 0.5) / 1.74)
    unobserved_depth_exponent: float = (1.0 - 1.02 * 0.5) / 1.74
    assert np.isclose(d_high[1] / d_base[1], 2.0**unobserved_depth_exponent, rtol=1e-3)
    assert np.isclose(d_low[1] / d_base[1], 0.5**unobserved_depth_exponent, rtol=1e-3)


def test_load_rivers_prunes_starved_channels_and_updates_represented_in_grid(
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
) -> None:
    """Verify that load_rivers prunes starved channels downstream of non-outflow waterbody cells."""
    import pyflwdir
    from shapely.geometry import Point

    from geb.hydrology.routing import Routing
    from geb.workflows.io import read_geom, write_geom

    routing = Routing.__new__(Routing)

    # 1x4 grid:
    # (0, 0): Lake 5 (non-outflow), drains East (6)
    # (0, 1): River reach 20, drains East (6)
    # (0, 2): River reach 20 (outlet pit 5)
    # (0, 3): River reach 30 (outlet pit 5, not starved)
    wb_id_2d = np.array([[5, -1, -1, -1]], dtype=np.int32)
    wb_outflows_2d = np.array([[-1, -1, -1, -1]], dtype=np.int32)
    river_ids_2d = np.array([[-1, 20, 20, 30]], dtype=np.int32)
    ldd_2d = np.array([[6, 6, 5, 5]], dtype=np.uint8)

    routing.river_network = pyflwdir.from_array(ldd_2d, ftype="ldd")

    class MockGrid:
        def load2d(self, file_path: Any, compress: bool = False) -> np.ndarray:
            if "waterbody_id" in str(file_path):
                return wb_id_2d
            elif "waterbody_outflow_points" in str(file_path):
                return wb_outflows_2d
            elif "river_ids" in str(file_path):
                return river_ids_2d.copy()
            raise ValueError(f"Unknown file {file_path}")

        def compress(self, arr: np.ndarray) -> np.ndarray:
            return arr.ravel()

    routing.grid = MockGrid()  # ty:ignore[invalid-assignment]

    class MockModel:
        import logging

        logger = logging.getLogger("test")
        files = {
            "grid": {
                "waterbodies/waterbody_id": "waterbody_id",
                "waterbodies/waterbody_outflow_points": "waterbody_outflow_points",
                "routing/river_ids": "river_ids",
            },
            "geom": {
                "waterbodies/waterbody_data": "waterbody_data",
                "routing/rivers": "rivers",
            },
        }

    routing.model = MockModel()  # ty:ignore[invalid-assignment]

    wb_data = gpd.GeoDataFrame(
        {"waterbody_id": [5], "waterbody_type": [1]},
        geometry=[Point(0, 0)],
    )
    rivers_data = gpd.GeoDataFrame(
        {
            "width": [10.0, 15.0],
            "hydrography_xy": [[(1, 0), (2, 0)], [(3, 0)]],
            "hydrography_upstream_area_m2": [[1000.0, 2000.0], [5000.0]],
        },
        index=[20, 30],
        geometry=[Point(1, 0), Point(3, 0)],
    )

    def mock_read_geom(path: Any) -> gpd.GeoDataFrame:
        if "waterbody_data" in str(path):
            return wb_data.copy()
        elif "rivers" in str(path):
            return rivers_data.copy()
        raise ValueError(f"Unknown geom path: {path}")

    monkeypatch.setattr("geb.hydrology.routing.read_geom", mock_read_geom)

    rivers, river_ids_comp, river_ids_orig = routing.load_rivers()

    # Reach 20 is starved, so it should not be represented in the grid
    assert not rivers.loc[20, "represented_in_grid"]
    assert len(rivers.loc[20, "hydrography_xy"]) == 0
    assert len(rivers.loc[20, "hydrography_upstream_area_m2"]) == 0
    # Reach 30 is active, so it should be represented in the grid
    assert rivers.loc[30, "represented_in_grid"]
    assert rivers.loc[30, "hydrography_xy"] == [(3, 0)]
    assert (rivers.loc[30, "hydrography_upstream_area_m2"] == [5000.0]).all()
    # The river IDs grid must have had reach 20 pruned to -1, but reach 30 retained
    assert (river_ids_comp[:3] == -1).all()
    assert river_ids_comp[3] == 30

    # Ensure rivers can be saved to geoparquet and restored without PyArrow serialization errors
    saved_parquet: Path = tmp_path / "rivers.geoparquet"
    write_geom(rivers, saved_parquet)
    restored_rivers: gpd.GeoDataFrame = read_geom(saved_parquet)
    assert len(restored_rivers.loc[20, "hydrography_xy"]) == 0
    assert len(restored_rivers.loc[30, "hydrography_xy"]) == 1


def test_compute_overbank_depth_and_top_width_10_point_profile() -> None:
    """Tests 10-point floodplain profile piecewise linear lookup and quadratic extrapolation."""
    bankfull_width_m = np.float32(20.0)
    fp_widths = np.array(
        [22.0, 25.0, 30.0, 35.0, 40.0, 50.0, 60.0, 80.0, 100.0, 120.0],
        dtype=np.float32,
    )
    side_slope_z = np.float32(2.0)

    # Compute expected cumulative areas at each of the 10 depth levels
    areas = np.zeros(10, dtype=np.float32)
    depths = np.array(FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float32)
    areas[0] = np.float32(0.5) * (bankfull_width_m + fp_widths[0]) * depths[0]
    for k in range(1, 10):
        areas[k] = areas[k - 1] + np.float32(0.5) * (
            fp_widths[k - 1] + fp_widths[k]
        ) * (depths[k] - depths[k - 1])

    # Zero or negative area -> inbank
    h_zero, w_zero = compute_overbank_depth_and_top_width(
        np.float32(0.0),
        bankfull_width_m,
        areas[np.newaxis],
        fp_widths[np.newaxis],
        0,
        side_slope_z,
    )
    assert h_zero == 0.0
    assert w_zero == bankfull_width_m

    # Exactly at each depth level k, depth must be depths[k] and top width fp_widths[k]
    for k in range(10):
        h_k, w_k = compute_overbank_depth_and_top_width(
            areas[k],
            bankfull_width_m,
            areas[np.newaxis],
            fp_widths[np.newaxis],
            0,
            side_slope_z,
        )
        assert np.isclose(h_k, depths[k], rtol=1e-5)
        assert np.isclose(w_k, fp_widths[k], rtol=1e-5)

    # Shallow overbank flow between 0 and level 0 (e.g. h in (0, 0.1))
    mid_area_0 = areas[0] * np.float32(0.5)
    h_mid_0, w_mid_0 = compute_overbank_depth_and_top_width(
        mid_area_0,
        bankfull_width_m,
        areas[np.newaxis],
        fp_widths[np.newaxis],
        0,
        side_slope_z,
    )
    assert 0.0 < h_mid_0 < depths[0]
    assert bankfull_width_m < w_mid_0 < fp_widths[0]

    # Extreme flood beyond 5.0m
    extreme_area = areas[9] + np.float32(100.0)
    h_ext, w_ext = compute_overbank_depth_and_top_width(
        extreme_area,
        bankfull_width_m,
        areas[np.newaxis],
        fp_widths[np.newaxis],
        0,
        side_slope_z,
    )
    assert h_ext > 5.0
    assert w_ext > fp_widths[9]

    # Test build_inertial_geometry with 10-point profile
    n_reaches = 2
    fp_prof = np.zeros((n_reaches, 10), dtype=np.float32)
    for k, d in enumerate(FLOODPLAIN_PROFILE_DEPTHS):
        fp_prof[0, k] = 20.0 + 50.0 + 2.0 * 2.0 * d
        fp_prof[1, k] = 30.0 + 80.0 + 2.0 * 3.0 * d
    geom = build_inertial_geometry(
        river_length=np.array([1000.0, 2000.0], dtype=np.float32),
        river_width=np.array([20.0, 30.0], dtype=np.float32),
        shape_exponent=np.array([0.5, 0.5], dtype=np.float32),
        bankfull_depth=np.array([2.0, 3.0], dtype=np.float32),
        levee_depth=np.array([2.0, 3.0], dtype=np.float32),
        bed_elevation=np.array([10.0, 5.0], dtype=np.float32),
        ds_bed_elevation=np.array([5.0, 0.0], dtype=np.float32),
        interface_bed_elevation_max=np.array([10.0, 5.0], dtype=np.float32),
        manning_n_sq=np.array([0.0009, 0.0009], dtype=np.float32),
        floodplain_manning_n=np.sqrt(np.array([0.0009, 0.0009], dtype=np.float32)),
        inv_dx_interface=np.array([0.001, 0.0005], dtype=np.float32),
        pit_slope=np.array([0.001, 0.001], dtype=np.float32),
        floodplain_side_slope_m_per_m=np.array([2.0, 3.0], dtype=np.float32),
        floodplain_profile_widths=fp_prof,
        floodplain_dead_storage_areas=np.zeros_like(fp_prof),
    )
    assert geom.geom_floodplain_areas.shape == (n_reaches, 10)
    assert geom.geom_floodplain_widths.shape == (n_reaches, 10)
    for k in range(1, 10):
        assert (
            geom.geom_floodplain_areas[:, k] > geom.geom_floodplain_areas[:, k - 1]
        ).all()
        assert (
            geom.geom_floodplain_widths[:, k] >= geom.geom_floodplain_widths[:, k - 1]
        ).all()


def test_routing_calculate_bankfull_width_and_depth_not_limited_by_floodplain() -> None:
    """Verify that the estimated width is not limited by the lowest floodplain level and depth scales by Manning conveyance.

    The floodplain width 0.1 m above the river comes from a 1 arc-second elevation model
    and is about one pixel wide for rivers narrower than that, so it says nothing about
    the width of the channel.
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(5)  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.arange(5, dtype=np.int32)
    routing._compressed_ds = np.full(5, -1, dtype=np.int32)

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {
            "default_alpha": 7.2,
            "beta": 0.5,
        },
    }
    routing.default_missing_channel_width = 1.0
    var: RoutingVariables = RoutingVariables()
    # 5 cells:
    # Cell 0: overland (river_id -1)
    # Cell 1: unobserved reach where W_expected = 72.0 m, floodplain width = 40.0 m (not limited)
    # Cell 2: unobserved reach where W_expected = 72.0 m, floodplain width = 100.0 m (unconstrained)
    # Cell 3: observed reach where W_obs = 60.0 m, floodplain width = 35.0 m (observed width kept)
    # Cell 4: unobserved reach where W_expected = 72.0 m, floodplain width missing (unconstrained)
    var.river_ids = np.array([-1, 10, 20, 30, 40], dtype=np.int32)
    var.river_width_alpha = np.full(5, 7.2, dtype=np.float32)
    var.river_width_beta = np.full(5, 0.5, dtype=np.float32)
    var.observed_average_river_width = np.array(
        [np.nan, np.nan, np.nan, 60.0, np.nan], dtype=np.float32
    )
    q2_val: float = 100.0  # W_expected = 7.2 * 10 = 72.0 m
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [q2_val] * 4,
            "median_daily_m3_per_s": [0.1 * q2_val] * 4,
            "mean_daily_m3_per_s": [q2_val] * 4,
            "represented_in_grid": [True] * 4,
        },
        index=[10, 20, 30, 40],
    )
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)
    # Flat lowland river surface (S = 1e-4); the roughness follows from the slope,
    # width and depth (Bjerklie et al. 2003, channel_mannings_n)
    routing.grid.var.river_slope_m_per_m = np.full(5, 1e-4, dtype=np.float32)

    # Floodplain profile width at level 0:
    routing.floodplain_profile_widths_m = np.zeros((5, 10), dtype=np.float32)
    routing.floodplain_profile_widths_m[0, 0] = 50.0  # overland
    routing.floodplain_profile_widths_m[1, 0] = 40.0  # Cell 1: narrower than 72 m
    routing.floodplain_profile_widths_m[2, 0] = 100.0  # Cell 2: unconstrained (> 72m)
    routing.floodplain_profile_widths_m[3, 0] = 35.0  # Cell 3: observed width kept
    # Cell 4: profile width missing (0.0)

    # 1. Test width calculation:
    widths: ArrayFloat32 = routing.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=True
    )
    assert widths[0] == 1.0  # Overland cell retains default_missing_channel_width
    assert np.isclose(widths[1], 72.0)  # Not clamped to the 40.0 m of level 0
    assert np.isclose(widths[2], 72.0)  # Unconstrained at 72.0 m
    assert np.isclose(widths[3], 60.0)  # Observed width is not clamped
    assert np.isclose(widths[4], 72.0)  # No profile width: not clamped to the floor

    # 2. Test depth calculation and Manning conveyance scaling:
    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )
    expected_mean_depth: float = _bjerklie_mean_depth(q2_val, 72.0, 1e-4)
    expected_centerline_unconstrained: float = 1.5 * expected_mean_depth

    # Cell 2 is unconstrained: centerline depth is 1.5 * h_mean_expected
    assert np.isclose(depths[2], expected_centerline_unconstrained, rtol=1e-3)

    # Cell 1 has the same width as cell 2, so the same depth
    assert np.isclose(depths[1], expected_centerline_unconstrained, rtol=1e-3)

    # Cell 3 keeps its observed width: depth scales by (72.0 / 60.0)^(1.02 / 1.74)
    conveyance_ratio_3: float = (72.0 / 60.0) ** (1.02 / 1.74)
    assert np.isclose(
        depths[3], expected_centerline_unconstrained * conveyance_ratio_3, rtol=1e-3
    )

    # Manning bankfull discharge Q = W * h_mean^(5/3) * sqrt(S) / n, with each cell's own
    # roughness n (channel_mannings_n), is the bankfull discharge in Cells 1, 2, 3
    for idx in (1, 2, 3):
        h_mean_idx: float = float(depths[idx]) / 1.5
        q_conv: float = _manning_discharge(float(widths[idx]), h_mean_idx, 1e-4)
        assert np.isclose(q_conv, q2_val, rtol=1e-3)


def _make_bankfull_depth_routing(
    n: int, alpha: float, beta: float, observed_width_m: ArrayFloat32
) -> Any:
    """Routing with n single-cell rivers draining to the model edge, for channel sizing.

    Args:
        n: Number of cells (one river per cell).
        alpha: Width coefficient of W = alpha * Q^beta.
        beta: Width exponent of W = alpha * Q^beta.
        observed_width_m: Observed water width per cell (NaN where unobserved).

    Returns:
        Routing instance without closed flood years and without resolved channels.
    """
    from geb.hydrology.routing import Routing

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(n)  # ty:ignore[invalid-assignment]
    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing._compressed_routing_seq = np.arange(n, dtype=np.int32)
    routing._compressed_ds = np.full(n, -1, dtype=np.int32)
    routing.config = {
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "river_width": {"default_alpha": alpha, "beta": beta},
    }
    routing.default_missing_channel_width = 1.0
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.arange(n, dtype=np.int32)
    var.river_width_alpha = np.full(n, alpha, dtype=np.float32)
    var.river_width_beta = np.full(n, beta, dtype=np.float32)
    var.observed_average_river_width = observed_width_m.astype(np.float32)
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)
    return routing


def _manning_centre_depth(
    n: float, discharge_m3_s: float, width_m: float, slope_m_per_m: float
) -> float:
    """Centre depth of a parabolic channel (r = 0.5) in uniform flow.

    Returns:
        1.5 * (n * Q / (W * sqrt(S)))^0.6 (m).
    """
    return 1.5 * (n * discharge_m3_s / (width_m * np.sqrt(slope_m_per_m))) ** 0.6


def test_routing_calculate_bankfull_depth_slope_scaling() -> None:
    """Bankfull depth follows Manning normal depth on the slope of the water surface.

    Before any flood year is closed the slope is that of the river surface
    (grid.var.river_slope_m_per_m); afterwards it is the mean slope of the water
    surface at the annual floods. The roughness is that of Bjerklie et al. (2003,
    channel_mannings_n), which is larger on steep slopes; with it the normal depth is
    the depth of the regression, which scales as S^(-0.35 / 1.74).
    """
    q2_val: float = 100.0
    w_expected: float = 7.2 * (q2_val**0.5)  # 72.0 m

    # Cell 0: steep (S = 0.01)
    # Cell 1: flat lowland (S = 1e-4)
    # Cell 2: narrow observed width (W_obs = 36 m with Q_bf = Q_mean, S = 0.001)
    slopes: ArrayFloat32 = np.array([0.01, 1e-4, 0.001], dtype=np.float32)
    widths: ArrayFloat32 = np.array(
        [w_expected, w_expected, 0.5 * w_expected], dtype=np.float32
    )
    routing = _make_bankfull_depth_routing(
        n=3,
        alpha=7.2,
        beta=0.5,
        observed_width_m=np.array([np.nan, np.nan, 0.5 * w_expected]),
    )
    routing.grid.var.river_slope_m_per_m = slopes.copy()
    routing.var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [q2_val] * 3,
            "median_daily_m3_per_s": [0.1 * q2_val] * 3,
            "mean_daily_m3_per_s": [q2_val] * 3,
            "represented_in_grid": [True] * 3,
        },
        index=[0, 1, 2],
    )

    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )
    mannings_n: ArrayFloat32 = routing.grid.var.river_mannings.copy()

    # 1. Steep channels are rougher (Bjerklie et al. 2003): each cell has the roughness
    # of its slope, width and regression depth
    assert mannings_n[0] > mannings_n[2] > mannings_n[1]
    for i in range(3):
        mean_depth: float = _bjerklie_mean_depth(
            q2_val, float(widths[i]), float(slopes[i])
        )
        expected_n: float = (
            float(widths[i]) ** (1.0 - 1.02)
            * mean_depth ** (5.0 / 3.0 - 1.74)
            * float(slopes[i]) ** (0.5 - 0.35)
            / 7.22
        )
        assert np.isclose(float(mannings_n[i]), expected_n, rtol=1e-4)

    # 2. Each cell carries its bankfull discharge in uniform flow at the bank top
    for i in range(3):
        expected: float = _manning_centre_depth(
            float(mannings_n[i]), q2_val, float(widths[i]), float(slopes[i])
        )
        assert np.isclose(float(depths[i]), expected, rtol=1e-3)

    # 3. The depth scales with S^(-0.35 / 1.74): the flat cell is (0.01 / 1e-4)^(0.35 / 1.74)
    # times deeper than the steep cell. This is Manning's S^-0.3 with the roughness
    # that rises with the slope: (0.01 / 1e-4)^0.3 * (n_flat / n_steep)^0.6.
    expected_ratio: float = (0.01 / 1e-4) ** (0.35 / 1.74)
    assert np.isclose(float(depths[1] / depths[0]), expected_ratio, rtol=1e-3)
    manning_ratio: float = (0.01 / 1e-4) ** 0.3 * (
        float(mannings_n[1]) / float(mannings_n[0])
    ) ** 0.6
    assert np.isclose(float(depths[1] / depths[0]), manning_ratio, rtol=1e-3)

    # 4. After a closed flood year, the channel is sized on the water-surface slope at
    # the floods: a flood slope of 1e-4 in the steep cell gives the depth of the flat cell.
    routing.grid.var.river_mannings = np.full(3, 0.03, dtype=np.float32)
    routing.var.flood_slope_years[0] = 1
    routing.var.sum_of_log_flood_slope[0] = np.log(1e-4)
    depths_flood_slope: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )
    assert np.isclose(
        float(depths_flood_slope[0]),
        _manning_centre_depth(
            float(routing.grid.var.river_mannings[0]), q2_val, w_expected, 1e-4
        ),
        rtol=1e-3,
    )
    assert np.isclose(float(depths_flood_slope[1]), float(depths[1]), rtol=1e-6)


def test_channel_roughness_follows_the_flood_slope() -> None:
    """The roughness of river channels uses the slope of the water surface at the floods.

    Two equal channels, one on a steep (0.01) and one on a flat (1e-4) river surface.
    Once the flat one has a closed flood year with a water-surface slope of 0.01, its
    roughness and bankfull depth are those of the steep one: the roughness is taken
    on the same slope as the bankfull depth, not on the low-water slope.
    """
    q_m3_s: float = 100.0
    width_m: float = 7.2 * q_m3_s**0.5
    routing = _make_bankfull_depth_routing(
        n=2, alpha=7.2, beta=0.5, observed_width_m=np.full(2, np.nan)
    )
    routing.grid.var.river_slope_m_per_m = np.array([0.01, 1e-4], dtype=np.float32)
    routing.var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [q_m3_s] * 2,
            "median_daily_m3_per_s": [0.1 * q_m3_s] * 2,
            "mean_daily_m3_per_s": [0.3 * q_m3_s] * 2,
            "represented_in_grid": [True] * 2,
        },
        index=[0, 1],
    )
    widths: ArrayFloat32 = np.full(2, width_m, dtype=np.float32)
    depths_low_water: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )
    n_low_water: ArrayFloat32 = routing.grid.var.river_mannings.copy()
    assert n_low_water[0] > n_low_water[1]

    routing.var.flood_slope_years[1] = 1
    routing.var.sum_of_log_flood_slope[1] = np.log(0.01)
    depths_flood: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )
    n_flood: ArrayFloat32 = routing.grid.var.river_mannings
    assert np.isclose(float(n_flood[1]), float(n_low_water[0]), rtol=1e-5)
    assert np.isclose(float(n_flood[0]), float(n_low_water[0]), rtol=1e-6)
    assert np.isclose(float(depths_flood[1]), float(depths_low_water[0]), rtol=1e-5)


def test_routing_calculate_bankfull_width_depth_coupled_system() -> None:
    """Width (W = alpha * Q^beta) and depth (Manning normal depth) together carry Q.

    For unobserved rivers the bankfull width comes from the bankfull discharge, and the
    bankfull depth from the same discharge on that width, so the channel full to the
    banks conveys exactly the bankfull discharge.
    """
    alpha_val: float = 7.2
    beta_val: float = 0.5
    discharges: list[float] = [5.0, 50.0, 500.0]
    slopes: ArrayFloat32 = np.array([0.002, 1e-4, 1e-4], dtype=np.float32)
    routing = _make_bankfull_depth_routing(
        n=3, alpha=alpha_val, beta=beta_val, observed_width_m=np.full(3, np.nan)
    )
    routing.grid.var.river_slope_m_per_m = slopes.copy()
    routing.floodplain_profile_widths_m = np.full((3, 10), 1000.0, dtype=np.float32)
    routing.var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": discharges,
            "median_daily_m3_per_s": [0.1 * q for q in discharges],
            "mean_daily_m3_per_s": [0.3 * q for q in discharges],
            "represented_in_grid": [True] * 3,
        },
        index=[0, 1, 2],
    )

    widths: ArrayFloat32 = routing.channels.calculate_bankfull_width(
        use_simulated_bankfull_q=True
    )
    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths,
        use_simulated_bankfull_q=True,
    )
    mannings_n: ArrayFloat32 = routing.grid.var.river_mannings

    for i, q in enumerate(discharges):
        assert np.isclose(float(widths[i]), alpha_val * q**beta_val, rtol=1e-4)
        # Conveyance of the full parabolic channel: Q = (1/n) * W * h_mean^(5/3) * sqrt(S)
        h_mean: float = float(depths[i]) / 1.5
        conveyance: float = (
            float(widths[i])
            * h_mean ** (5.0 / 3.0)
            * np.sqrt(float(slopes[i]))
            / float(mannings_n[i])
        )
        assert np.isclose(conveyance, q, rtol=1e-3)

    # Larger rivers are deeper (equal slope)
    assert depths[2] > depths[1]


def test_compute_hydraulic_geometry_width() -> None:
    """Verifies hydraulic geometry power law w = alpha * |Q|^beta and zero flow handling."""
    alpha = np.float32(3.5)
    beta = np.float32(0.5)

    # Zero and near-zero flow
    assert compute_hydraulic_geometry_width(np.float32(0.0), alpha, beta) == np.float32(
        0.0
    )
    assert compute_hydraulic_geometry_width(
        np.float32(1e-15), alpha, beta
    ) == np.float32(0.0)

    # Positive flow
    q_pos = np.float32(16.0)
    w_pos: np.float32 = compute_hydraulic_geometry_width(q_pos, alpha, beta)
    assert np.isclose(float(w_pos), 3.5 * (16.0**0.5), rtol=1e-5)

    # Negative flow (uses absolute magnitude)
    q_neg = np.float32(-16.0)
    w_neg: np.float32 = compute_hydraulic_geometry_width(q_neg, alpha, beta)
    assert np.isclose(float(w_neg), float(w_pos), rtol=1e-5)


def test_compute_top_width_from_depth() -> None:
    """Verifies unified top width calculation across in-bank and overbank regimes."""
    bankfull_depth = np.float32(2.0)
    bankfull_width = np.float32(20.0)
    shape_exponent = np.float32(0.5)
    fp_widths = np.full(NUM_FLOODPLAIN_LEVELS, 40.0, dtype=np.float32)
    fp_widths[0] = 30.0  # at 0.1 m overbank
    fp_widths[1] = 40.0  # at 0.25 m overbank
    side_slope_z = np.float32(2.0)

    # Dry / negative water depth
    assert compute_top_width_from_depth(
        water_depth_m=np.float32(0.0),
        bankfull_depth_m=bankfull_depth,
        levee_depth_m=bankfull_depth,
        bankfull_width_m=bankfull_width,
        shape_exponent=shape_exponent,
        floodplain_widths=fp_widths[np.newaxis],
        row=0,
        side_slope_z=side_slope_z,
    ) == np.float32(0.0)
    assert compute_top_width_from_depth(
        water_depth_m=np.float32(-1.0),
        bankfull_depth_m=bankfull_depth,
        levee_depth_m=bankfull_depth,
        bankfull_width_m=bankfull_width,
        shape_exponent=shape_exponent,
        floodplain_widths=fp_widths[np.newaxis],
        row=0,
        side_slope_z=side_slope_z,
    ) == np.float32(0.0)

    # In-bank flow at half bankfull depth (depth = 0.5 m, bankfull = 2.0 m -> depth_ratio = 0.25)
    w_inbank: np.float32 = compute_top_width_from_depth(
        water_depth_m=np.float32(0.5),
        bankfull_depth_m=bankfull_depth,
        levee_depth_m=bankfull_depth,
        bankfull_width_m=bankfull_width,
        shape_exponent=shape_exponent,
        floodplain_widths=fp_widths[np.newaxis],
        row=0,
        side_slope_z=side_slope_z,
    )
    # 20.0 * (0.25 ** 0.5) = 10.0
    assert np.isclose(float(w_inbank), 10.0, rtol=1e-5)

    # Overbank flow at depth = 2.1 m (overbank depth = 0.1 m, matching profile level 0)
    w_overbank: np.float32 = compute_top_width_from_depth(
        water_depth_m=np.float32(2.1),
        bankfull_depth_m=bankfull_depth,
        levee_depth_m=bankfull_depth,
        bankfull_width_m=bankfull_width,
        shape_exponent=shape_exponent,
        floodplain_widths=fp_widths[np.newaxis],
        row=0,
        side_slope_z=side_slope_z,
    )
    assert np.isclose(float(w_overbank), 30.0, rtol=1e-5)


def test_normal_channel_depth_m() -> None:
    """The channel carries its discharge in uniform flow below the given water level.

    Checks Manning for a wide parabolic channel, the minimum depth, and that the
    discharge passes at that depth.
    """
    from geb.hydrology.routing.geometry import normal_channel_depth_m

    discharge = np.array([50.0, 27.0, 0.0], dtype=np.float32)
    width = np.array([30.0, 9.0, 5.0], dtype=np.float32)
    slope = np.array([0.005, 1e-4, 1e-3], dtype=np.float32)
    manning = np.full(3, 0.035, dtype=np.float32)
    depth = normal_channel_depth_m(
        discharge_m3_s=discharge,
        width_m=width,
        slope_m_per_m=slope,
        manning_n=manning,
        shape_exponent=np.float32(0.5),
        min_depth_m=np.float32(0.1),
    )
    expected = (
        1.5 * (manning[:2] * discharge[:2] / (width[:2] * np.sqrt(slope[:2]))) ** 0.6
    )
    assert np.allclose(depth[:2], expected, rtol=1e-5)
    assert depth[2] == np.float32(0.1)
    # the mean velocity at that depth carries the discharge (parabola: area 2/3 W h)
    area = 2.0 / 3.0 * width[:2] * depth[:2]
    velocity = (depth[:2] / 1.5) ** (2.0 / 3.0) * np.sqrt(slope[:2]) / manning[:2]
    assert np.allclose(area * velocity, discharge[:2], rtol=1e-3)


def test_routing_calculate_bankfull_depth_normal_depth_integration() -> None:
    """Verifies Channels.calculate_bankfull_depth with Manning normal depth on the river surface slope."""
    import pyflwdir

    from geb.hydrology.routing import Routing

    routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.default_missing_channel_width = 10.0

    class NormalDepthMockWaterbodies:
        n: int = 0

    class NormalDepthMockHydrology:
        waterbodies: NormalDepthMockWaterbodies = NormalDepthMockWaterbodies()

    routing.hydrology = NormalDepthMockHydrology()  # ty:ignore[invalid-assignment]

    # 3-cell linear river: cell 0 -> cell 1 -> cell 2 (pit)
    ldd = np.array([[6, 6, 5]], dtype=np.uint8)
    routing.river_network = pyflwdir.from_array(ldd, ftype="ldd")
    routing.river_network.order_cells(method="walk")
    mapper: ArrayInt32 = np.full(routing.river_network.size + 1, -1, dtype=np.int32)
    indices_init = np.arange(routing.river_network.size, dtype=np.int32)[
        routing.river_network.mask
    ]
    mapper[indices_init] = np.arange(indices_init.size, dtype=np.int32)
    routing._compressed_routing_seq = mapper[routing.river_network.idxs_seq]
    unmasked_ds: ArrayInt32 = routing.river_network.idxs_ds[indices_init]
    routing._compressed_ds = mapper[unmasked_ds]

    class NormalDepthMockGridVar:
        def __init__(self) -> None:
            self.river_mannings = np.full(3, 0.035, dtype=np.float32)
            self.river_length = np.full(3, 1000.0, dtype=np.float32)
            self.river_slope_m_per_m = np.array(
                [0.002, 0.001, 0.0005], dtype=np.float32
            )

    class NormalDepthMockGrid:
        def __init__(self) -> None:
            self.var = NormalDepthMockGridVar()

        def load2d(self, *args: Any, **kwargs: Any) -> np.ndarray:
            # Bed elevations: 4.0 m -> 2.0 m -> 0.0 m
            return np.array([4.0, 2.0, 0.0], dtype=np.float32)

    routing.grid = NormalDepthMockGrid()  # ty:ignore[invalid-assignment]

    var = RoutingVariables()
    var.river_ids = np.array([0, 1, 2], dtype=np.int32)
    var.river_width_alpha = np.full(3, 7.2, dtype=np.float32)
    var.river_width_beta = np.full(3, 0.5, dtype=np.float32)
    var.observed_average_river_width = np.array([20.0, 40.0, 60.0], dtype=np.float32)
    var.rivers = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [20.0, 60.0, 120.0],
            "median_daily_m3_per_s": [2.0, 6.0, 12.0],
            "represented_in_grid": [True, True, True],
        },
        index=[0, 1, 2],
    )
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)

    routing.config = {
        "river_width": {"default_alpha": 7.2, "beta": 0.5},
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
    }

    widths = var.observed_average_river_width.copy()
    depths = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )

    assert len(depths) == 3
    assert np.all(np.isfinite(depths))
    assert np.all(depths >= 0.1)
    # Headwater reach cell 0 (Q=20, W=20, S=0.002) is shallower than downstream cell 2 (Q=120, W=60, S=0.0005)
    assert depths[0] < depths[2]

    # Test kinematic reach (river_ids == -1) calculates depth via Manning inversion
    var.river_ids[0] = -1
    depths_with_kin = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )
    assert len(depths_with_kin) == 3
    assert np.all(np.isfinite(depths_with_kin))
    assert depths_with_kin[0] >= 0.1


def test_compute_cross_section_and_top_width_with_levees() -> None:
    """Verifies cross-sectional hydraulic geometry and top width under embanked levees.

    Tests the 3 geometric regimes:
    1. In-bank (y <= h_bf): Parabolic power-law profile W(y) = W_bf * sqrt(y / h_bf), A = (2/3) * W_bf * y.
    2. Embanked within levees (h_bf < y <= h_levee): Top width is strictly held at W_bf (no premature
       floodplain spilling), area expands linearly A = A_bf + W_bf * (y - h_bf), and wetted perimeter
       grows with vertical levee embankments P = P_bf + 2 * (y - h_bf), preserving high hydraulic radius.
    3. Overbank overtopping (y > h_levee): Water inundates the protected floodplain behind the
       levees, which lies at natural ground, so overbank depth is referenced to bankfull level
       h_fp = y - h_bf.
    """
    bankfull_width_m: np.float32 = np.float32(50.0)
    bankfull_depth_m: np.float32 = np.float32(4.0)
    levee_depth_m: np.float32 = np.float32(7.0)  # 3 m levee above bankfull
    shape_exponent: np.float32 = np.float32(0.5)  # Parabolic channel
    side_slope_z: np.float32 = np.float32(2.0)

    (
        _,
        inverse_shape_exponent_plus_one,
        bankfull_area_arr,
        _,
        bankfull_perimeter_arr,
        width_over_sqrt_bankfull_depth_arr,
    ) = compute_static_geometry(
        river_length=np.array([1000.0], dtype=np.float32),
        river_width=np.array([bankfull_width_m], dtype=np.float32),
        shape_exponent=np.array([shape_exponent], dtype=np.float32),
        bankfull_depth=np.array([bankfull_depth_m], dtype=np.float32),
    )

    # 10-point floodplain widths: at depth 0 m width is 100 m, expanding by 20 m per depth increment
    floodplain_widths: ArrayFloat32 = np.zeros(NUM_FLOODPLAIN_LEVELS, dtype=np.float32)
    for k, depth in enumerate(FLOODPLAIN_PROFILE_DEPTHS):
        floodplain_widths[k] = np.float32(100.0 + 20.0 * depth)

    # Regime 1: In-bank (y = 2.0 m < h_bf)
    w_inbank: np.float32 = compute_top_width_from_depth(
        water_depth_m=np.float32(2.0),
        bankfull_depth_m=bankfull_depth_m,
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        floodplain_widths=floodplain_widths[np.newaxis],
        row=0,
        side_slope_z=side_slope_z,
        levee_depth_m=levee_depth_m,
    )
    # W(2) = 50 * sqrt(2 / 4) = 50 * sqrt(0.5) ≈ 35.355 m
    assert np.isclose(float(w_inbank), 50.0 * math.sqrt(0.5), rtol=1e-4)

    area_inbank, w_sec_inbank, perim_inbank = compute_cross_section_from_depth(
        effective_depth_m=np.float32(2.0),
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        bankfull_depth_m=bankfull_depth_m,
        inverse_shape_exponent_plus_one=inverse_shape_exponent_plus_one[0],
        bankfull_area_m2=bankfull_area_arr[0],
        bankfull_perimeter_m=bankfull_perimeter_arr[0],
        width_over_sqrt_bankfull_depth=width_over_sqrt_bankfull_depth_arr[0],
        levee_depth_m=levee_depth_m,
    )
    # A_inbank = (1 / 1.5) * W(2) * 2 = (2/3) * 35.3553 * 2 ≈ 47.14 m²
    assert np.isclose(
        float(area_inbank), (2.0 / 3.0) * float(w_inbank) * 2.0, rtol=1e-3
    )
    assert np.isclose(float(w_sec_inbank), float(w_inbank), rtol=1e-3)
    assert perim_inbank > float(w_inbank)

    # Regime 2: Embanked between bankfull and levee crest (y = 5.5 m, where h_bf = 4.0 < y <= h_levee = 7.0)
    w_embanked: np.float32 = compute_top_width_from_depth(
        water_depth_m=np.float32(5.5),
        bankfull_depth_m=bankfull_depth_m,
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        floodplain_widths=floodplain_widths[np.newaxis],
        row=0,
        side_slope_z=side_slope_z,
        levee_depth_m=levee_depth_m,
    )
    # Width must remain confined to bankfull width, NOT spilling onto floodplain!
    assert np.isclose(float(w_embanked), float(bankfull_width_m), rtol=1e-5)

    area_embanked, w_sec_embanked, perim_embanked = compute_cross_section_from_depth(
        effective_depth_m=np.float32(5.5),
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        bankfull_depth_m=bankfull_depth_m,
        inverse_shape_exponent_plus_one=inverse_shape_exponent_plus_one[0],
        bankfull_area_m2=bankfull_area_arr[0],
        bankfull_perimeter_m=bankfull_perimeter_arr[0],
        width_over_sqrt_bankfull_depth=width_over_sqrt_bankfull_depth_arr[0],
        levee_depth_m=levee_depth_m,
    )
    # A_bf = (2/3) * 50 * 4 = 133.333 m²
    # Delta h = 5.5 - 4.0 = 1.5 m -> Delta A = 50 * 1.5 = 75 m² -> Total A = 208.333 m²
    expected_area_embanked: float = (2.0 / 3.0) * 50.0 * 4.0 + 50.0 * 1.5
    assert np.isclose(float(area_embanked), expected_area_embanked, rtol=1e-3)
    assert np.isclose(float(w_sec_embanked), float(bankfull_width_m), rtol=1e-5)
    # Hydraulic radius R_h = A / P expands in embanked channel
    rh_inbank: float = float(area_inbank) / float(perim_inbank)
    rh_embanked: float = float(area_embanked) / float(perim_embanked)
    assert rh_embanked > rh_inbank

    # Regime 3: Overbank overtopping (y = 8.0 m > h_levee = 7.0)
    w_overbank: np.float32 = compute_top_width_from_depth(
        water_depth_m=np.float32(8.0),
        bankfull_depth_m=bankfull_depth_m,
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        floodplain_widths=floodplain_widths[np.newaxis],
        row=0,
        side_slope_z=side_slope_z,
        levee_depth_m=levee_depth_m,
    )
    # h_fp = 8.0 - 4.0 = 4.0 m above natural ground -> W = 100 + 20 * 4 = 180 m
    assert np.isclose(float(w_overbank), 180.0, rtol=1e-5)

    area_overbank, _, perim_overbank = compute_cross_section_from_depth(
        effective_depth_m=np.float32(8.0),
        bankfull_width_m=bankfull_width_m,
        shape_exponent=shape_exponent,
        bankfull_depth_m=bankfull_depth_m,
        inverse_shape_exponent_plus_one=inverse_shape_exponent_plus_one[0],
        bankfull_area_m2=bankfull_area_arr[0],
        bankfull_perimeter_m=bankfull_perimeter_arr[0],
        width_over_sqrt_bankfull_depth=width_over_sqrt_bankfull_depth_arr[0],
        levee_depth_m=levee_depth_m,
    )
    assert float(area_overbank) > float(area_embanked)
    assert float(perim_overbank) > float(perim_embanked)


def _make_profile_geometry(levee_depth_m: float | None = None) -> Any:
    """Builds single-reach inertial geometry with a linear 10-point floodplain profile.

    The reach is 1000 m long with a 50 m wide, 4 m deep parabolic channel and floodplain
    widths of 100 + 20 * d meters at depth d above bankfull.

    Args:
        levee_depth_m: Levee crest depth above the channel bed (meters), or None for a
            reach without levees.

    Returns:
        InertialGeometry for the single reach.
    """
    return build_inertial_geometry(
        river_length=np.array([1000.0], dtype=np.float32),
        river_width=np.array([50.0], dtype=np.float32),
        shape_exponent=np.array([0.5], dtype=np.float32),
        bankfull_depth=np.array([4.0], dtype=np.float32),
        bed_elevation=np.array([0.0], dtype=np.float32),
        ds_bed_elevation=np.array([-1.0], dtype=np.float32),
        interface_bed_elevation_max=np.array([0.0], dtype=np.float32),
        manning_n_sq=np.array([0.03**2], dtype=np.float32),
        floodplain_manning_n=np.sqrt(np.array([0.03**2], dtype=np.float32)),
        inv_dx_interface=np.array([1e-3], dtype=np.float32),
        pit_slope=np.array([1e-3], dtype=np.float32),
        floodplain_side_slope_m_per_m=np.array([2.0], dtype=np.float32),
        floodplain_profile_widths=np.array(
            [[100.0 + 20.0 * d for d in FLOODPLAIN_PROFILE_DEPTHS]], dtype=np.float32
        ),
        floodplain_dead_storage_areas=np.zeros((1, 10), dtype=np.float32),
        levee_depth=np.array(
            [4.0 if levee_depth_m is None else levee_depth_m], dtype=np.float32
        ),
    )


def test_compute_overbank_area_from_depth_inverts_profile_lookup() -> None:
    """Verifies compute_overbank_area_from_depth is the inverse of compute_overbank_depth_and_top_width.

    Checks depths within the shallowest slice, between profile levels, exactly at a level
    and beyond the deepest profile level where side-slope extrapolation applies.
    """
    geom = _make_profile_geometry()
    areas: ArrayFloat32 = geom.geom_floodplain_areas[0]
    widths: ArrayFloat32 = geom.geom_floodplain_widths[0]

    assert compute_overbank_area_from_depth(
        np.float32(0.0),
        np.float32(50.0),
        areas[np.newaxis],
        widths[np.newaxis],
        0,
        np.float32(2.0),
    ) == np.float32(0.0)
    # Exactly at the 1.0 m profile level the area equals the precomputed cumulative area
    assert np.isclose(
        float(
            compute_overbank_area_from_depth(
                np.float32(1.0),
                np.float32(50.0),
                areas[np.newaxis],
                widths[np.newaxis],
                0,
                np.float32(2.0),
            )
        ),
        float(areas[FLOODPLAIN_PROFILE_DEPTHS.index(1.0)]),
        rtol=1e-5,
    )
    for depth in [0.05, 0.3, 1.7, 3.0, 4.5, 6.0, 9.0, 12.0]:
        area: np.float32 = compute_overbank_area_from_depth(
            np.float32(depth),
            np.float32(50.0),
            areas[np.newaxis],
            widths[np.newaxis],
            0,
            np.float32(2.0),
        )
        depth_back, _ = compute_overbank_depth_and_top_width(
            overbank_area=area,
            bankfull_width_m=np.float32(50.0),
            floodplain_areas=areas[np.newaxis],
            floodplain_widths=widths[np.newaxis],
            row=0,
            floodplain_side_slope_m_per_m=np.float32(2.0),
        )
        assert np.isclose(float(depth_back), depth, rtol=1e-4)


def test_build_inertial_geometry_rejects_levee_below_bankfull() -> None:
    """Verifies that a levee crest below bankfull depth is rejected instead of clamped."""
    with pytest.raises(ValueError, match="levee_depth"):
        _make_profile_geometry(levee_depth_m=3.0)


def test_levee_overtopping_fills_protected_floodplain_from_natural_ground() -> None:
    """Verifies the stage-volume relation of a leveed reach once the levee crest is overtopped.

    The protected floodplain behind the levees lies at natural ground (bankfull level), so:
    1. Stage is continuous and non-decreasing in volume across all regimes.
    2. After overtopping, stage stays at the crest while the protected floodplain fills.
    3. Once the floodplain has filled to crest level, the stage-volume relation equals that of
       the same reach without levees: overtopped levees no longer change storage.
    """
    bankfull_depth_m: float = 4.0
    levee_depth_m: float = 7.0
    reach_length_m: float = 1000.0
    leveed = _make_profile_geometry(levee_depth_m)
    natural = _make_profile_geometry()

    def stage(geom: Any, volume_m3: float) -> float:
        return float(
            _compute_reach_stage_and_cfl_depth(
                0,
                np.float32(volume_m3),
                geom.geom_inbank,
                geom.geom_floodplain_areas,
                geom.geom_floodplain_widths,
            )[0]
        )

    bankfull_area: float = (2.0 / 3.0) * 50.0 * bankfull_depth_m
    levee_volume: float = (
        bankfull_area + 50.0 * (levee_depth_m - bankfull_depth_m)
    ) * reach_length_m
    crest_fill_area: float = float(
        compute_overbank_area_from_depth(
            np.float32(levee_depth_m - bankfull_depth_m),
            np.float32(50.0),
            leveed.geom_floodplain_areas,
            leveed.geom_floodplain_widths,
            0,
            np.float32(2.0),
        )
    )
    filled_volume: float = (bankfull_area + crest_fill_area) * reach_length_m
    assert filled_volume > levee_volume

    # 1. Continuous and non-decreasing stage across in-bank, embanked, filling and overbank regimes
    volumes: np.ndarray = np.linspace(1.0, 2.0 * filled_volume, 4001)
    stages: np.ndarray = np.array([stage(leveed, v) for v in volumes])
    assert np.all(np.diff(stages) >= -1e-4)
    for boundary_volume in [levee_volume, filled_volume]:
        assert np.isclose(
            stage(leveed, 0.9999 * boundary_volume),
            stage(leveed, 1.0001 * boundary_volume),
            atol=5e-3,
        )

    # 2. Stage holds at the levee crest while the protected floodplain fills
    for frac in [0.01, 0.5, 0.99]:
        volume: float = levee_volume + frac * (filled_volume - levee_volume)
        assert np.isclose(stage(leveed, volume), levee_depth_m, atol=1e-3)

    # 3. Beyond the filled state, storage equals that of the unleveed reach at the same stage
    for volume in [1.01 * filled_volume, 1.5 * filled_volume, 3.0 * filled_volume]:
        assert stage(leveed, volume) > levee_depth_m
        assert np.isclose(stage(leveed, volume), stage(natural, volume), atol=1e-3)


def test_routing_calculate_levee_depth_integration() -> None:
    """Verifies Channels.calculate_levee_depth for different flood protection standards.

    Verifies:
    1. A natural reach (protection standard of 2 years) has levee_depth equal to bankfull_depth.
    2. When reaches have flood protection standards above their bankfull return period (e.g. 100 years for
       Rhine-like flood protection), levee_depth is strictly greater than bankfull_depth (h_levee > h_bf).
    3. Derived levee depths are properly synchronized via _update_rivers_geometry to self.var.rivers['levee_depth'].
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
    # reach order (still used by the land surface model)
    routing._compressed_routing_seq = np.array([2, 1, 0], dtype=np.int32)
    routing._compressed_ds = np.array([1, 2, -1], dtype=np.int32)

    class MockWB:
        n: int = 0

    class MockHydro:
        waterbodies: MockWB = MockWB()

    routing.hydrology = MockHydro()  # ty:ignore[invalid-assignment]
    routing.default_missing_channel_width = 10.0

    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([0, 1, 2], dtype=np.int32)
    var.river_width_alpha = np.full(3, 7.2, dtype=np.float32)
    var.river_width_beta = np.full(3, 0.5, dtype=np.float32)
    widths: ArrayFloat32 = np.array([30.0, 50.0, 100.0], dtype=np.float32)
    var.observed_average_river_width = widths.copy()

    # Reach 0: unprotected (T = 2 years)
    # Reach 1: moderate protection (T = 50 years)
    # Reach 2: major river protection (T = 250 years)
    rivers_df: gpd.GeoDataFrame = _straight_rivers(
        {
            "bankfull_daily_m3_per_s": [30.0, 100.0, 500.0],
            "median_daily_m3_per_s": [3.0, 10.0, 50.0],
            "return_period_50_years_daily_m3_per_s": [80.0, 250.0, 1200.0],
            "return_period_250_years_daily_m3_per_s": [120.0, 380.0, 1800.0],
            "flood_protection_standard": [2.0, 50.0, 250.0],
            "has_flood_protection": [False, True, True],
            "bankfull_return_period_years": [2.0, 2.0, 2.0],
            "represented_in_grid": [True, True, True],
            "width": [30.0, 50.0, 100.0],
            "depth": [np.nan, np.nan, np.nan],
            "manning": [0.03, 0.03, 0.03],
        },
        index=[0, 1, 2],
    )
    var.rivers = rivers_df
    routing.var = var
    _no_closed_flood_years(routing)
    _no_resolved_channels(routing)

    # Config with flood protection enabled
    routing.config = {
        "river_width": {"default_alpha": 7.2, "beta": 0.5},
        "river_depth": {
            "min_depth_m": 0.1,
            "shape_exponent": 0.5,
        },
        "flood_protection": {},
        "bankfull_discharge_multiplier": 1.0,
    }

    bankfull_depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )
    levee_depths: ArrayFloat32 = routing.channels.calculate_levee_depth(
        bankfull_top_width_m=widths,
        bankfull_depth_m=bankfull_depths,
        use_simulated_bankfull_q=True,
    )

    # Reach 0 (T = 2): Levee depth exactly matches bankfull depth
    assert np.isclose(float(levee_depths[0]), float(bankfull_depths[0]), rtol=1e-5)

    # Reach 1 (T = 50) and Reach 2 (T = 250): Levee crest is strictly higher than bankfull depth
    assert float(levee_depths[1]) > float(bankfull_depths[1])
    assert float(levee_depths[2]) > float(bankfull_depths[2])
    # Higher return period yields higher levee elevation above bankfull
    delta_h_reach1: float = float(levee_depths[1] - bankfull_depths[1])
    delta_h_reach2: float = float(levee_depths[2] - bankfull_depths[2])
    assert delta_h_reach1 > 0.1
    assert delta_h_reach2 > 0.1

    # Test geometry sync with levee depth
    fp_widths = np.zeros((3, NUM_FLOODPLAIN_LEVELS), dtype=np.float32)
    fp_slopes = np.full(3, 2.0, dtype=np.float32)
    routing.channels._update_rivers_geometry(
        width_grid=widths,
        depth_grid=bankfull_depths,
        shape_exponent_grid=np.full_like(bankfull_depths, 0.5),
        manning_grid=routing.grid.var.river_mannings,
        floodplain_profile_widths_grid_m=fp_widths,
        floodplain_side_slope_grid_m_per_m=fp_slopes,
        levee_depth_grid=levee_depths,
    )
    assert "levee_depth" in routing.var.rivers.columns
    assert np.isclose(
        float(routing.var.rivers.loc[0, "levee_depth"]),
        float(bankfull_depths[0]),
        rtol=1e-4,
    )
    assert float(routing.var.rivers.loc[1, "levee_depth"]) > float(bankfull_depths[1])
    assert float(routing.var.rivers.loc[2, "levee_depth"]) > float(bankfull_depths[2])

    # Missing simulated design discharges for protected reaches raise instead of
    # silently falling back to an estimate
    routing.var.rivers.loc[2, "return_period_250_years_daily_m3_per_s"] = np.nan
    with pytest.raises(ValueError, match="simulated design discharges"):
        routing.channels.calculate_levee_depth(
            bankfull_top_width_m=widths,
            bankfull_depth_m=bankfull_depths,
            use_simulated_bankfull_q=True,
        )
    routing.var.rivers = gpd.GeoDataFrame(
        routing.var.rivers.drop(columns="return_period_250_years_daily_m3_per_s")
    )
    with pytest.raises(KeyError):
        routing.channels.calculate_levee_depth(
            bankfull_top_width_m=widths,
            bankfull_depth_m=bankfull_depths,
            use_simulated_bankfull_q=True,
        )


def test_floodplain_flow_section() -> None:
    """The floodplain carries flow above the banks, and above the crest where there are levees."""
    from geb.hydrology.routing.geometry import (
        FLOODPLAIN_PROFILE_DEPTHS_ARR,
        compute_floodplain_flow_section,
    )

    bankfull_width: np.float32 = np.float32(20.0)
    # a valley floor of 220 m wide at every level: 200 m of floodplain next to the channel
    widths = np.full(10, 220.0, dtype=np.float32)
    areas = np.empty(10, dtype=np.float32)
    areas[0] = 0.5 * (bankfull_width + widths[0]) * FLOODPLAIN_PROFILE_DEPTHS_ARR[0]
    for k in range(1, 10):
        areas[k] = areas[k - 1] + widths[k] * (
            FLOODPLAIN_PROFILE_DEPTHS_ARR[k] - FLOODPLAIN_PROFILE_DEPTHS_ARR[k - 1]
        )

    def section(depth_m: float, levee_depth_m: float) -> tuple[float, float]:
        area, perimeter = compute_floodplain_flow_section(
            effective_depth_m=np.float32(depth_m),
            bankfull_depth_m=np.float32(2.0),
            levee_depth_m=np.float32(levee_depth_m),
            bankfull_width_m=bankfull_width,
            floodplain_areas=areas[np.newaxis],
            floodplain_widths=widths[np.newaxis],
            row=0,
            side_slope_z=np.float32(0.0),
        )
        return float(area), float(perimeter)

    # in bank: no floodplain flow
    assert section(1.5, 2.0) == (0.0, 0.0)
    # 1 m over bank without levees: 200 m of floodplain under (almost) 1 m of water;
    # the first 0.1 m widens from the channel to the valley floor
    area, perimeter = section(3.0, 2.0)
    assert perimeter == pytest.approx(200.0)
    assert area == pytest.approx(200.0 * 1.0 - 0.5 * 200.0 * 0.1, rel=1e-4)
    # with a levee crest 1 m above the banks: nothing flows below the crest, and
    # 0.5 m above it the floodplain carries a layer of 0.5 m
    assert section(3.0, 3.0) == (0.0, 0.0)
    area, perimeter = section(3.5, 3.0)
    assert perimeter == pytest.approx(200.0)
    assert area == pytest.approx(200.0 * 0.5, rel=1e-4)


def test_width_coefficient_filled_along_the_river_network() -> None:
    """Unobserved channels take the width relation of the observed river they connect to."""
    from geb.hydrology.routing import Routing, RoutingVariables

    # cells: 0 overland; river A: 1 -> 2 -> 3 -> 4 (outlet), observed at 2 (alpha 4);
    # tributary 5 -> 3, observed (alpha 6); river B: 6 -> 7 (outlet), no observed width;
    # reservoir cell 8 -> 4 with an observed (very wide) width
    n_cells: int = 9
    routing: Routing = Routing.__new__(Routing)
    routing.grid = DummyGrid(n_cells)  # ty:ignore[invalid-assignment]
    routing.grid.var.upstream_area = np.array(
        [0.0, 10.0, 20.0, 60.0, 90.0, 30.0, 10.0, 20.0, 5.0], dtype=np.float32
    )
    routing.grid.var.waterbody_ids[8] = 3
    routing._compressed_ds = np.array([-1, 2, 3, 4, -1, 3, 7, -1, 4], dtype=np.int32)
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([-1, 1, 1, 1, 1, 2, 3, 3, 4], dtype=np.int32)
    discharge = np.full(n_cells, 100.0, dtype=np.float32)
    width = np.full(n_cells, np.nan, dtype=np.float32)
    width[2] = 40.0
    width[5] = 60.0
    width[8] = 900.0
    var.observed_average_river_width = width
    routing.var = var

    alpha = routing.channels.get_width_coefficient_from_observed_rivers(
        observed_bankfull_width_m=width,
        bankfull_discharge_m3_s=discharge,
        default_alpha=np.float32(7.2),
        beta=np.float32(0.5),
    )
    # downstream fill: cell 3 takes the value of the larger upstream reach visited last
    # (cells are walked by upstream area: 2 fills 3 first), cell 4 follows cell 3
    assert alpha[2] == pytest.approx(4.0)
    assert alpha[5] == pytest.approx(6.0)
    assert alpha[3] == pytest.approx(4.0)
    assert alpha[4] == pytest.approx(4.0)
    # upstream fill: the headwater takes the value of the river it flows into
    assert alpha[1] == pytest.approx(4.0)
    # the reservoir cell is not a source; it takes the value of the river below it
    assert alpha[8] == pytest.approx(4.0)
    # a river system without an observed width keeps the default
    assert alpha[6] == pytest.approx(7.2)
    assert alpha[7] == pytest.approx(7.2)
    assert alpha[0] == pytest.approx(7.2)


def test_propagate_upstream_and_downstream() -> None:
    """Values fill missing cells down the network and then up it."""
    from geb.workflows.river_network import propagate_downstream, propagate_upstream

    # a chain 0 -> 1 -> 2 -> 3 with a value at cell 1 only
    idxs_ds = np.array([1, 2, 3, -1], dtype=np.int32)
    upstream_area = np.array([1.0, 2.0, 3.0, 4.0], dtype=np.float32)
    data = np.array([np.nan, 5.0, np.nan, np.nan], dtype=np.float32)
    down = propagate_downstream(data, idxs_ds, upstream_area, missing_val=np.nan)
    np.testing.assert_array_equal(down, [np.nan, 5.0, 5.0, 5.0])
    up = propagate_upstream(down, idxs_ds, upstream_area, missing_val=np.nan)
    np.testing.assert_array_equal(up, [5.0, 5.0, 5.0, 5.0])


def test_small_streams_get_their_own_width_and_roughness() -> None:
    """Small streams are routed with the width and roughness of their own channel."""
    import types

    from geb.hydrology.routing import Routing, RoutingVariables

    # cell 0: stream of 2 km2 -> cell 1: stream of 10 km2 -> cell 2: river of 100 km2 (outlet)
    routing: Routing = Routing.__new__(Routing)
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
    routing.grid.var.upstream_area = np.array([2e6, 10e6, 100e6], dtype=np.float32)
    routing.grid.var.river_slope_m_per_m = np.full(3, 0.02, dtype=np.float32)
    routing._compressed_ds = np.array([1, 2, -1], dtype=np.int32)
    routing.config = {
        "river_width": {"default_alpha": 7.2, "beta": 0.5},
        "river_depth": {"shape_exponent": 0.5},
    }
    routing.default_missing_channel_width = 0.5
    routing.default_minimum_discharge_m3_per_s = 0.01
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([-1, -1, 7], dtype=np.int32)
    var.observed_average_river_width = np.array([np.nan, np.nan, 40.0], np.float32)
    var.river_storage_beta = np.full(3, 0.6, dtype=np.float32)
    # valley floor half a metre above the stream: 30 m at the small stream, 5 m at the
    # larger one (narrower than its channel: no floodplain)
    routing.floodplain_profile_widths_m = np.zeros((3, 10), dtype=np.float32)
    routing.floodplain_profile_widths_m[0, 2:] = 30.0
    routing.floodplain_profile_widths_m[1, 2:] = 5.0
    routing.HRU = types.SimpleNamespace(  # ty:ignore[invalid-assignment]
        var=types.SimpleNamespace(
            land_use_type=np.array([1, 1, 1], dtype=np.int32),
            land_owners=np.array([-1, -1, -1], dtype=np.int32),
        )
    )
    routing.hydrology = types.SimpleNamespace(  # ty:ignore[invalid-assignment]
        to_grid=lambda HRU_data: HRU_data
    )
    var.rivers = gpd.GeoDataFrame(
        {
            "bankfull_daily_m3_per_s": [100.0],
            "mean_daily_m3_per_s": [100.0],
            "represented_in_grid": [True],
        },
        index=[7],
    )
    routing.var = var
    river_width = np.array([0.5, 0.5, 40.0], dtype=np.float32)

    # before a bankfull discharge is simulated: width from the upstream area
    routing.channels.set_small_stream_geometry(
        river_width, use_simulated_bankfull_q=False
    )
    alpha_first = routing.var.river_storage_alpha.copy()
    n = routing.grid.var.river_mannings
    np.testing.assert_allclose(
        alpha_first[:2],
        (n[:2] * (2.70 * np.array([2.0, 10.0]) ** 0.352) ** (2 / 3) / np.sqrt(0.02))
        ** 0.6,
        rtol=1e-4,
    )

    # with a simulated bankfull discharge: the river carries 1 m3/s per km2 and is
    # 40 m wide at 100 m3/s (coefficient 4), so the streams carry 2 and 10 m3/s
    # and are 4 * sqrt(2) and 4 * sqrt(10) m wide
    routing.channels.set_small_stream_geometry(
        river_width, use_simulated_bankfull_q=True
    )
    n = routing.grid.var.river_mannings
    expected_width = 4.0 * np.sqrt(np.array([2.0, 10.0]))
    np.testing.assert_allclose(
        routing.var.river_storage_alpha[:2],
        (n[:2] * expected_width ** (2 / 3) / np.sqrt(0.02)) ** 0.6,
        rtol=1e-4,
    )
    # the river cell keeps its bankfull width
    np.testing.assert_allclose(
        routing.var.river_storage_alpha[2],
        (n[2] * 40.0 ** (2 / 3) / np.sqrt(0.02)) ** 0.6,
        rtol=1e-4,
    )
    # the smaller stream is shallower and narrower and so rougher (Bjerklie et al. 2003)
    assert n[0] >= n[1]
    # a wider stream stores more water for the same flow than one of 0.5 m: slower
    old_alpha = (n[:2] * 0.5 ** (2 / 3) / np.sqrt(0.02)) ** 0.6
    assert (routing.var.river_storage_alpha[:2] > old_alpha).all()
    # valley floor: the small stream has 30 m minus its channel, the larger stream none
    np.testing.assert_allclose(
        routing._stream_floodplain_width_m[:2],
        [30.0 - expected_width[0], 0.0],
        rtol=1e-5,
    )
    assert np.isfinite(routing._stream_bankfull_depth_m[0])
    assert np.isinf(routing._stream_bankfull_depth_m[1])
    assert routing._stream_floodplain_conveyance[0] > 0.0
    assert routing._stream_floodplain_conveyance[1] == 0.0
    # the river cell is routed with the local inertial scheme: no kinematic valley floor
    assert routing._stream_floodplain_width_m[2] == 0.0


def test_bankfull_width_from_upstream_area() -> None:
    """Bieger et al. (2015): nationwide curve at 1, 10, 100 and 1,000 km2."""
    width = bankfull_width_from_upstream_area(
        np.array([1.0, 10.0, 100.0, 1000.0], dtype=np.float32)
    )
    assert width.dtype == np.float32
    np.testing.assert_allclose(width, [2.70, 6.07, 13.65, 30.70], rtol=2e-3)


def test_get_bank_height_m_finds_where_the_profile_leaves_the_channel() -> None:
    """The bank top is where the profile reaches twice the channel width."""
    from geb.hydrology.routing.river_surface import get_bank_height_m

    # levels 0.1, 0.25, 0.5, 1, 1.5, 2, 3, 5, 7.5, 10 m
    in_channel_then_valley = [100, 100, 105, 110, 110, 115, 150, 250, 1000, 1500]
    wide_at_surface = [500] * 10
    never_wide = [100, 100, 100, 110, 110, 120, 130, 140, 150, 160]
    profile = np.array(
        [in_channel_then_valley, wide_at_surface, never_wide, in_channel_then_valley],
        dtype=np.float32,
    )
    width = np.full(4, 100.0, dtype=np.float32)
    is_channel = np.array([True, True, True, False])
    h = get_bank_height_m(profile, width, is_channel)
    # 200 m lies halfway between 150 m (3 m) and 250 m (5 m): 4 m
    assert np.isclose(h[0], 4.0)
    assert h[1] == 0.0
    # a narrow valley: no bank top in the elevation model
    assert np.isnan(h[2])
    assert h[3] == 0.0


def test_shift_floodplain_profile_starts_at_the_bank_top() -> None:
    """The shifted profile is the old profile read from the bank top upward."""
    from geb.hydrology.routing.geometry import FLOODPLAIN_PROFILE_DEPTHS
    from geb.hydrology.routing.river_surface import shift_floodplain_profile

    depths = np.array(FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float32)
    profile = np.array([100.0 + 10.0 * depths, 100.0 + 10.0 * depths], dtype=np.float32)
    side_slope = np.array([5.0, 5.0], dtype=np.float32)
    bank_height = np.array([2.0, 0.0], dtype=np.float32)
    shifted = shift_floodplain_profile(profile, side_slope, bank_height)
    # below the highest level: linear profile read 2 m higher
    inside = depths + 2.0 <= depths[-1]
    assert np.allclose(shifted[0, inside], 100.0 + 10.0 * (depths[inside] + 2.0))
    # above it the valley sides widen by 2 z per metre from the top width
    assert np.isclose(shifted[0, -1], profile[0, -1] + 2.0 * 5.0 * 2.0)
    # no bank height: unchanged
    assert np.array_equal(shifted[1], profile[1])


def _smooth_chain(surface: np.ndarray, length_m: float = 1000.0) -> np.ndarray:
    from geb.hydrology.routing.river_surface import (
        get_smoothed_river_surface,
        get_water_surface_slope_over_fall,
    )

    n = surface.size
    downstream = np.arange(-1, n - 1, dtype=np.int32)  # cell i flows to i - 1
    sequence = np.arange(n, dtype=np.int32)
    length = np.full(n, length_m, dtype=np.float32)
    slope = get_water_surface_slope_over_fall(
        downstream,
        surface,
        length,
        np.float32(50.0),
        np.float32(100_000.0),
        np.float32(5e-6),
    )
    return get_smoothed_river_surface(
        sequence,
        downstream,
        surface,
        slope,
        length,
        np.arange(n, 0, -1).astype(np.float32),
        np.ones(n, dtype=np.bool_),
        np.float32(5.0),
        np.float32(50_000.0),
        np.float32(5e-6),
    )


def test_get_smoothed_river_surface_removes_steps() -> None:
    """A lowland staircase becomes a monotone slope near the true surface, without bias."""
    n = 300
    # 1e-4 on 1 km cells, flattened in stretches of 60 cells (6 m drops); the flat
    # stretches lie on the true surface in their middle
    true_surface = (np.arange(n) * 0.1 - 3.0).astype(np.float32)
    stepped = (np.floor(np.arange(n) / 60) * 6.0).astype(np.float32)
    smoothed = _smooth_chain(stepped)
    drops = np.diff(smoothed)
    assert np.all(drops > 0)
    assert drops.max() < 1.0
    inner = slice(60, 240)
    assert abs(float(np.mean(smoothed[inner] - true_surface[inner]))) < 1.5


def test_get_smoothed_river_surface_keeps_steep_rivers() -> None:
    """A steep river (1e-2) follows the elevation model."""
    surface = (np.arange(50) * 10.0).astype(np.float32)
    surface[20:25] = surface[20]  # a short flat stretch
    smoothed = _smooth_chain(surface)
    assert np.abs(smoothed - surface).max() < 3.0


def test_get_river_slope_leaves_out_steps() -> None:
    """A barrage is a step in the level, not in the slope of the river."""
    from geb.hydrology.routing.river_surface import (
        MINIMUM_KINEMATIC_SLOPE_M_PER_M,
        get_river_slope,
    )

    n = 120
    # a river falling 5e-4 on 1 km cells (cell 0 is the outlet), with a pool: flat for
    # 12 cells above a barrage of 6 m
    surface = (np.arange(n) * 0.5).astype(np.float32)
    surface[60:72] = surface[71]
    downstream = np.arange(-1, n - 1, dtype=np.int32)
    is_river = np.ones(n, dtype=np.bool_)
    is_river[-1] = False  # a headwater cell without a river
    slope = get_river_slope(
        compressed_seq=np.arange(n, dtype=np.int32),
        compressed_ds=downstream,
        water_surface_m=surface,
        river_length_m=np.full(n, 1000.0, dtype=np.float32),
        upstream_area_m2=np.arange(n, 0, -1).astype(np.float32),
        is_river_cell=is_river,
    )
    # the level falls 6 m in one cell (6e-3) and nothing in the pool; the river slope
    # stays near 5e-4 in both
    assert surface[60] - surface[59] == pytest.approx(6.0)
    assert slope[60] < 1.5e-3
    assert slope[61:72].min() > 2e-4
    np.testing.assert_allclose(slope[1:40], 5e-4, rtol=0.05)
    np.testing.assert_allclose(slope[90:-1], 5e-4, rtol=0.05)
    # the outlet has no downstream cell; cells without a river have no river slope
    assert slope[0] == MINIMUM_KINEMATIC_SLOPE_M_PER_M
    assert np.isnan(slope[-1])
    assert (slope[:-1] >= MINIMUM_KINEMATIC_SLOPE_M_PER_M).all()

    # a lake in the middle of the river: no river slope in the lake, a positive
    # slope in the river cells above and below it
    with_lake = is_river.copy()
    with_lake[50:55] = False
    lake_slope = get_river_slope(
        compressed_seq=np.arange(n, dtype=np.int32),
        compressed_ds=downstream,
        water_surface_m=surface,
        river_length_m=np.full(n, 1000.0, dtype=np.float32),
        upstream_area_m2=np.arange(n, 0, -1).astype(np.float32),
        is_river_cell=with_lake,
    )
    assert np.isnan(lake_slope[50:55]).all()
    assert (lake_slope[with_lake] >= MINIMUM_KINEMATIC_SLOPE_M_PER_M).all()

    # a surface that rises downstream, or is missing, is an error of the build
    rising = surface.copy()
    rising[30] = rising[31] + 1.0
    missing = surface.copy()
    missing[40] = np.nan
    for bad_surface, message in ((rising, "rises"), (missing, "not finite")):
        with pytest.raises(ValueError, match=message):
            get_river_slope(
                compressed_seq=np.arange(n, dtype=np.int32),
                compressed_ds=downstream,
                water_surface_m=bad_surface,
                river_length_m=np.full(n, 1000.0, dtype=np.float32),
                upstream_area_m2=np.arange(n, 0, -1).astype(np.float32),
                is_river_cell=is_river,
            )


def test_place_channels_below_bank_top_uses_profile_bank_height() -> None:
    """The bank top of a resolved channel is the bank top of its floodplain profile."""
    from geb.hydrology.routing.river_surface import (
        place_channels_below_bank_top,
        width_profile_areas_m2,
    )

    depths = np.array(FLOODPLAIN_PROFILE_DEPTHS, dtype=np.float32)
    # 100 m wide up to 2 m above the river surface, a 1000 m wide valley above;
    # the second cell is a gorge that never widens; the third is not resolved
    valley = np.where(depths <= 2.0, 100.0, 1000.0).astype(np.float32)
    gorge = np.full(depths.size, 100.0, dtype=np.float32)
    widths = np.stack([valley, gorge, valley])
    is_resolved, bank_height, shifted_widths, dead_storage = (
        place_channels_below_bank_top(
            profile_widths_m=widths,
            storage_areas_m2_per_m=width_profile_areas_m2(widths),
            side_slope_m_per_m=np.full(3, 2.0, dtype=np.float32),
            channel_width_m=np.full(3, 100.0, dtype=np.float32),
            is_resolved_channel=np.array([True, True, False]),
        )
    )
    assert is_resolved.tolist() == [True, False, False]
    # the valley (2 x 100 m) is reached between the last 100 m level and the next
    level_below = float(depths[depths <= 2.0].max())
    level_above = float(depths[depths > 2.0].min())
    assert level_below < bank_height[0] < level_above
    assert bank_height[1] == 0.0 and bank_height[2] == 0.0
    # above the bank top the floodplain is the valley; unshifted where there is none
    assert shifted_widths[0, 0] >= 200.0
    np.testing.assert_allclose(shifted_widths[1:], widths[1:])
    np.testing.assert_allclose(dead_storage, 0.0, atol=1e-2)


def test_with_river_slope_needs_the_build_slope() -> None:
    """River cells take the slope of the build; a river cell without one is an error."""
    from geb.hydrology.routing import Routing

    def routing_with_build_slope(build_slope: list[float]) -> Routing:
        routing: Routing = Routing.__new__(Routing)
        routing.model = DummyModel()  # ty:ignore[invalid-assignment]
        routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
        routing.grid.load2d = lambda _: np.array(  # ty:ignore[invalid-assignment]
            build_slope, dtype=np.float32
        )
        return routing

    fall_of_surface = np.full(3, 5e-2, dtype=np.float32)
    slope = routing_with_build_slope([np.nan, 3e-4, 2e-3])._with_river_slope(
        slope_m_per_m=fall_of_surface, is_river_cell=np.array([False, True, True])
    )
    np.testing.assert_allclose(slope, [5e-2, 3e-4, 2e-3])
    # a missing, zero or negative slope of a river cell is not a river slope
    for bad_slope in (np.nan, 0.0, -1e-4):
        with pytest.raises(
            ValueError, match="1 river cells .* setup_river_surface_profiles"
        ):
            routing_with_build_slope([5e-4, bad_slope, 2e-3])._with_river_slope(
                slope_m_per_m=fall_of_surface,
                is_river_cell=np.array([True, True, True]),
            )


def test_get_observed_bankfull_width_m() -> None:
    """The observed width (water width at the mean discharge) is converted to the bankfull top width.

    For the parabolic routing channel the water width grows as Q^(3/13): a river seen
    at 1/18 of its bankfull discharge is 18^(3/13) ~ 1.95 times wider when full.
    Unobserved cells stay NaN; the bankfull discharge never counts as below the mean.
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.config = {"river_depth": {"shape_exponent": 0.5}}
    routing.grid = DummyGrid(4)  # ty:ignore[invalid-assignment]
    routing.grid.var.waterbody_ids[3] = 7
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([1, 2, 3, -1], dtype=np.int32)
    var.observed_average_river_width = np.array(
        [40.0, np.nan, 30.0, 500.0], dtype=np.float32
    )
    var.rivers = gpd.GeoDataFrame(
        {"mean_daily_m3_per_s": [10.0, 5.0, 50.0]}, index=[1, 2, 3]
    )
    routing.var = var

    width = routing.channels.get_observed_bankfull_width_m(
        bankfull_discharge_m3_s=np.array([180.0, 90.0, 20.0, 100.0], dtype=np.float32)
    )
    assert width[0] == pytest.approx(40.0 * 18.0 ** (3.0 / 13.0), rel=1e-5)
    assert np.isnan(width[1])
    assert width[2] == pytest.approx(30.0)
    # a lake keeps its observed width
    assert width[3] == pytest.approx(500.0)


def test_get_bankfull_return_period_per_river() -> None:
    """A river takes the return period at its outlet cell; a river without cells takes that of the largest river flowing into it."""
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.grid = DummyGrid(5)  # ty:ignore[invalid-assignment]
    routing.grid.var.upstream_area = np.array(
        [10.0, 20.0, 5.0, 40.0, 0.0], dtype=np.float32
    )
    routing.grid.load2d = lambda _: np.array(  # ty:ignore[invalid-assignment]
        [3.2, 2.5, 1.0, 1.9, np.nan], dtype=np.float32
    )
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.model.files = {"grid": {"routing/bankfull_return_period_years": None}}
    var: RoutingVariables = RoutingVariables()
    # river 1: cells 0 and 1 (outlet: cell 1); river 2: cells 2 and 3 (outlet: cell 3);
    # river 3 has no cells and receives rivers 1 and 2
    var.river_ids_no_waterbodies_removed = np.array([1, 1, 2, 2, -1], dtype=np.int32)
    var.rivers = gpd.GeoDataFrame(
        {"downstream_ID": [3, 3, -1], "uparea_m2": [20.0, 40.0, 70.0]},
        index=[1, 2, 3],
    )
    var.active_rivers = var.rivers
    routing.var = var

    return_period = routing.channels.get_bankfull_return_period_per_river()
    assert return_period[1] == pytest.approx(2.5)
    assert return_period[2] == pytest.approx(1.9)
    assert return_period[3] == pytest.approx(1.9)


def test_get_bankfull_return_period_per_river_with_removed_cells() -> None:
    """A river whose cells are all removed (inside a lake or pruned as starved) keeps the return period of its build cells.

    Regression test: a short coastal river below a lake (Europe_007, river 21022906)
    had no cells left, no river flowing into it and no river downstream, so it had no
    return period and the model stopped.
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
    routing.grid.var.upstream_area = np.array([10.0, 20.0, 5.0], dtype=np.float32)
    routing.grid.load2d = lambda _: np.array(  # ty:ignore[invalid-assignment]
        [3.0, 3.2, np.nan], dtype=np.float32
    )
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.model.files = {"grid": {"routing/bankfull_return_period_years": None}}
    var: RoutingVariables = RoutingVariables()
    # both cells of the isolated river 1 were removed for the simulation
    var.river_ids = np.array([-1, -1, -1], dtype=np.int32)
    var.river_ids_no_waterbodies_removed = np.array([1, 1, -1], dtype=np.int32)
    var.rivers = gpd.GeoDataFrame(
        {"downstream_ID": [-1], "uparea_m2": [20.0]}, index=[1]
    )
    var.active_rivers = var.rivers
    routing.var = var

    return_period = routing.channels.get_bankfull_return_period_per_river()
    assert return_period[1] == pytest.approx(3.2)


def test_get_bankfull_return_period_per_river_unsimulated_river_without_cells() -> None:
    """A river that is not simulated and has no cells or connected rivers keeps NaN; a simulated one without a value raises.

    Regression test: a tiny coastal river (Europe_006, river 21007830) had no cells in
    the grid, no river flowing into it and no river downstream, so the model stopped
    although the river is never simulated.
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.grid = DummyGrid(2)  # ty:ignore[invalid-assignment]
    routing.grid.var.upstream_area = np.array([10.0, 20.0], dtype=np.float32)
    routing.grid.load2d = lambda _: np.array(  # ty:ignore[invalid-assignment]
        [3.0, 2.0], dtype=np.float32
    )
    routing.model = DummyModel()  # ty:ignore[invalid-assignment]
    routing.model.files = {"grid": {"routing/bankfull_return_period_years": None}}
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([1, 1], dtype=np.int32)
    var.river_ids_no_waterbodies_removed = np.array([1, 1], dtype=np.int32)
    # river 2 has no cells and no connected river
    var.rivers = gpd.GeoDataFrame(
        {"downstream_ID": [-1, -1], "uparea_m2": [20.0, 5.0]}, index=[1, 2]
    )
    var.active_rivers = var.rivers.loc[[1]]
    routing.var = var

    return_period = routing.channels.get_bankfull_return_period_per_river()
    assert return_period[1] == pytest.approx(2.0)
    assert np.isnan(return_period[2])

    # the same river among the simulated rivers is an error
    var.active_rivers = var.rivers
    with pytest.raises(AssertionError, match="no bankfull return period"):
        routing.channels.get_bankfull_return_period_per_river()


def test_flood_slope_is_the_slope_at_the_annual_peaks() -> None:
    """The bankfull water-surface slope is the geometric mean of the slopes at each year's highest discharge.

    The first year is left out (placeholder channels); a cell without a downstream
    cell keeps the slope of the river surface.
    """
    from geb.hydrology.routing import Routing, RoutingVariables

    routing: Routing = Routing.__new__(Routing)
    routing.grid = DummyGrid(3)  # ty:ignore[invalid-assignment]
    routing.grid.var.river_length = np.full(3, 1000.0, dtype=np.float32)
    routing.grid.var.river_slope_m_per_m = np.full(3, 2e-4, dtype=np.float32)
    routing._compressed_ds = np.array([1, 2, 2], dtype=np.int32)  # cell 2 is the outlet
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.array([1, 1, 1], dtype=np.int32)
    var.annual_peak_discharge_m3_s = np.zeros(3, dtype=np.float32)
    var.water_surface_slope_at_annual_peak_m_per_m = np.full(3, np.nan, np.float32)
    var.sum_of_log_flood_slope = np.zeros(3, dtype=np.float64)
    var.flood_slope_years = np.zeros(3, dtype=np.int32)
    var.closed_flood_slope_years = 0
    routing.var = var

    def hour(stage: list[float], discharge: list[float]) -> None:
        routing.var.water_stage_m = np.array(stage, dtype=np.float32)
        routing.channels.track_flood_slope(np.array(discharge, dtype=np.float32))

    # year 1 (left out)
    hour([10.0, 9.0, 0.0], [100.0, 100.0, 100.0])
    routing.channels.close_flood_slope_year()
    # year 2: the peak (200 m3/s) has a surface drop of 0.5 m per km; a lower flow
    # later with a steeper surface does not count
    hour([10.5, 10.0, 0.0], [200.0, 200.0, 200.0])
    hour([10.0, 8.0, 0.0], [150.0, 150.0, 150.0])
    routing.channels.close_flood_slope_year()
    # year 3: drop of 2 m per km at the peak; cell 1 is dry this year
    hour([12.0, 10.0, 0.0], [300.0, 0.0, 300.0])
    routing.channels.close_flood_slope_year()

    slope = routing.channels.bankfull_water_surface_slope_m_per_m
    assert slope[0] == pytest.approx(np.sqrt(0.5e-3 * 2e-3), rel=1e-5)
    # cell 1 only counts year 2 (10 m drop over 1 km): the dry year does not count
    assert slope[1] == pytest.approx(10.0e-3, rel=1e-5)
    assert slope[2] == pytest.approx(2e-4)


def test_close_flood_slope_year_requires_finite_peak_slopes() -> None:
    """A cell with an annual peak must have the water-surface slope of that peak."""
    from geb.hydrology.routing import Routing

    routing: Routing = Routing.__new__(Routing)
    var: RoutingVariables = RoutingVariables()
    var.annual_peak_discharge_m3_s = np.array([5.0, 0.0], dtype=np.float32)
    var.water_surface_slope_at_annual_peak_m_per_m = np.array(
        [np.nan, np.nan], dtype=np.float32
    )
    var.sum_of_log_flood_slope = np.zeros(2, dtype=np.float64)
    var.flood_slope_years = np.zeros(2, dtype=np.int32)
    var.closed_flood_slope_years = 1
    routing.var = var
    with pytest.raises(AssertionError, match="not finite"):
        routing.channels.close_flood_slope_year()

    # a cell without a peak (no flow this year) may have no slope
    var.water_surface_slope_at_annual_peak_m_per_m[0] = np.float32(2e-4)
    routing.channels.close_flood_slope_year()
    np.testing.assert_array_equal(var.flood_slope_years, [1, 0])
    assert np.isclose(var.sum_of_log_flood_slope[0], np.log(2e-4), rtol=1e-5)


def test_get_bankfull_discharge_m3_s() -> None:
    """Bankfull discharge is the return level of the fitted model at the bankfull return period."""
    from types import SimpleNamespace

    from geb.hydrology.routing.channels import Channels
    from geb.workflows.extreme_value_analysis import ReturnPeriodModel

    # exponential tail (xi = 0): Q(T) = u + sigma ln(lambda T)
    model: Any = SimpleNamespace(
        n_exc=12, u=100.0, sigma=20.0, xi=0.0, lambda_per_year=6.0
    )
    assert np.isclose(
        Channels.get_bankfull_discharge_m3_s(model=model, return_period_years=1.4),
        100.0 + 20.0 * np.log(6.0 * 1.4),
    )
    # a river without exceedances has no floods
    model.n_exc = 0
    assert (
        Channels.get_bankfull_discharge_m3_s(model=model, return_period_years=1.4)
        == 0.0
    )

    # on a fitted model it agrees with the return-level table
    rng: np.random.Generator = np.random.default_rng(0)
    series: pd.Series = pd.Series(
        rng.gamma(shape=2.0, scale=10.0, size=10 * 365),
        index=pd.date_range("2000-01-01", periods=10 * 365, freq="D"),
    )
    fitted: ReturnPeriodModel = ReturnPeriodModel(
        series=series,
        return_periods=[2],
        fixed_quantile=0.95,
        min_exceed=1,
        fixed_shape=0.0,
        fixed_scale=None,
    )
    table: pd.Series = fitted.rl_table.set_index("T_years")["GPD_POT_RL"]
    assert np.isclose(
        Channels.get_bankfull_discharge_m3_s(model=fitted, return_period_years=2.0),
        float(table[2]),
        rtol=1e-6,
    )
    assert Channels.get_bankfull_discharge_m3_s(
        model=fitted, return_period_years=1.0
    ) < Channels.get_bankfull_discharge_m3_s(model=fitted, return_period_years=3.2)


def test_reach_sinuosity_removes_the_d8_staircase() -> None:
    """A straight river drawn as a D8 staircase is straight after smoothing; a meander is not.

    The staircase alternates one straight and one diagonal step of a 3 arc-second
    grid (raw sinuosity 1.08); the smoothed line has a sinuosity near 1. A line that
    zigzags between two diagonals (raw sinuosity 1.41) drops to about 1.05, below the
    first meander class (1.2), while a meandering line with bends of many pixels
    keeps its sinuosity.
    """
    from geb.hydrology.routing.river_surface import get_reach_sinuosity

    pixel = 3.0 / 3600.0
    # straight river at about 26.6 degrees to the grid, on the equator
    steps = np.array([[1.0, 0.0], [1.0, 1.0]] * 20)
    staircase = np.vstack([[0.0, 0.0], np.cumsum(steps, axis=0)]) * pixel
    raw_length = np.sum(np.hypot(*np.diff(staircase, axis=0).T))
    raw_straight = np.hypot(*(staircase[-1] - staircase[0]))
    assert raw_length / raw_straight == pytest.approx(1.08, abs=0.01)
    assert get_reach_sinuosity(staircase) < 1.02

    zigzag_steps = np.array([[1.0, 1.0], [1.0, -1.0]] * 20)
    zigzag = np.vstack([[0.0, 0.0], np.cumsum(zigzag_steps, axis=0)]) * pixel
    assert get_reach_sinuosity(zigzag) < 1.06

    # meander of a wavelength of 40 pixels and an amplitude of 10 pixels
    x = np.arange(0, 161, dtype=np.float64)
    meander = np.column_stack([x, 10.0 * np.sin(2.0 * np.pi * x / 40.0)]) * pixel
    raw_meander = np.sum(np.hypot(*np.diff(meander, axis=0).T)) / np.hypot(
        *(meander[-1] - meander[0])
    )
    assert raw_meander > 1.4
    assert get_reach_sinuosity(meander) == pytest.approx(raw_meander, rel=0.02)

    # two-vertex reaches are not smoothed
    assert get_reach_sinuosity(np.array([[0.0, 0.0], [pixel, 0.0]])) == pytest.approx(
        1.0
    )


def test_dead_storage_adds_to_volume_not_to_flow() -> None:
    """Dead storage raises the storage areas (volume and stage), not the flow section."""
    from geb.hydrology.routing.geometry import (
        compute_floodplain_flow_section,
        compute_overbank_area_from_depth,
        compute_overbank_depth_and_top_width,
    )

    widths = np.array(
        [[100.0 + 20.0 * d for d in FLOODPLAIN_PROFILE_DEPTHS]], dtype=np.float32
    )
    # a depression behind a sill 1.5 m above the bank top holding 300 m2 of
    # cross-section below the sill: a step between the levels 1 and 1.5 m
    dead = np.where(
        np.array(FLOODPLAIN_PROFILE_DEPTHS) >= 1.5, np.float32(300.0), np.float32(0.0)
    )[np.newaxis, :].astype(np.float32)
    common = dict(
        river_length=np.array([1000.0], dtype=np.float32),
        river_width=np.array([50.0], dtype=np.float32),
        shape_exponent=np.array([0.5], dtype=np.float32),
        bankfull_depth=np.array([4.0], dtype=np.float32),
        bed_elevation=np.array([0.0], dtype=np.float32),
        ds_bed_elevation=np.array([-1.0], dtype=np.float32),
        interface_bed_elevation_max=np.array([0.0], dtype=np.float32),
        manning_n_sq=np.array([0.03**2], dtype=np.float32),
        floodplain_manning_n=np.array([0.06], dtype=np.float32),
        inv_dx_interface=np.array([1e-3], dtype=np.float32),
        pit_slope=np.array([1e-3], dtype=np.float32),
        floodplain_side_slope_m_per_m=np.array([2.0], dtype=np.float32),
        floodplain_profile_widths=widths,
        levee_depth=np.array([4.0], dtype=np.float32),
    )
    geom = build_inertial_geometry(**common, floodplain_dead_storage_areas=dead)
    plain = build_inertial_geometry(
        **common, floodplain_dead_storage_areas=np.zeros_like(dead)
    )
    with pytest.raises(ValueError, match="non-decreasing"):
        build_inertial_geometry(**common, floodplain_dead_storage_areas=dead[:, ::-1])

    # widths and the areas of the flow section are those of the width profile
    np.testing.assert_array_equal(
        geom.geom_floodplain_widths, plain.geom_floodplain_widths
    )
    np.testing.assert_array_equal(
        geom.geom_floodplain_flow_areas, plain.geom_floodplain_flow_areas
    )
    np.testing.assert_array_equal(
        plain.geom_floodplain_areas, plain.geom_floodplain_flow_areas
    )
    np.testing.assert_allclose(
        geom.geom_floodplain_areas - geom.geom_floodplain_flow_areas, dead, rtol=1e-6
    )
    # storage holds at least the integral of the widths
    assert (geom.geom_floodplain_areas >= geom.geom_floodplain_flow_areas).all()

    areas, widths_g = geom.geom_floodplain_areas[0], geom.geom_floodplain_widths[0]
    z = np.float32(2.0)

    def storage(depth: float) -> float:
        return float(
            compute_overbank_area_from_depth(
                np.float32(depth),
                np.float32(50.0),
                areas[np.newaxis],
                widths_g[np.newaxis],
                0,
                z,
            )
        )

    def storage_plain(depth: float) -> float:
        return float(
            compute_overbank_area_from_depth(
                np.float32(depth),
                np.float32(50.0),
                plain.geom_floodplain_areas[0][np.newaxis],
                widths_g[np.newaxis],
                0,
                z,
            )
        )

    # no extra storage below the level before the sill, all of it above the sill
    for depth in (0.05, 0.5, 1.0):
        assert storage(depth) == pytest.approx(storage_plain(depth), rel=1e-6)
    for depth in (1.5, 3.0, 10.0, 12.0):
        assert storage(depth) == pytest.approx(storage_plain(depth) + 300.0, rel=1e-5)
    # between the two levels the step is interpolated linearly
    assert storage(1.25) == pytest.approx(storage_plain(1.25) + 150.0, rel=1e-4)

    # volume <-> stage round trip, also across the step
    for depth in (0.05, 0.3, 1.1, 1.25, 1.45, 2.0, 6.0, 12.0):
        area = compute_overbank_area_from_depth(
            np.float32(depth),
            np.float32(50.0),
            areas[np.newaxis],
            widths_g[np.newaxis],
            0,
            z,
        )
        depth_back, top_width = compute_overbank_depth_and_top_width(
            area, np.float32(50.0), areas[np.newaxis], widths_g[np.newaxis], 0, z
        )
        assert float(depth_back) == pytest.approx(depth, rel=1e-4)
        # the top width follows the width profile
        assert float(top_width) == pytest.approx(
            float(
                compute_top_width_from_depth(
                    np.float32(4.0 + depth),
                    np.float32(4.0),
                    np.float32(50.0),
                    np.float32(0.5),
                    widths_g[np.newaxis],
                    0,
                    z,
                    np.float32(4.0),
                )
            ),
            rel=1e-4,
        )

    # the stage of a reach rises more slowly with volume where the dead storage fills
    volume_m3 = plain.geom_inbank[0, 4] + 1000.0 * storage_plain(2.0)
    stage_plain = _compute_reach_stage_and_cfl_depth(
        0,
        np.float32(volume_m3),
        plain.geom_inbank,
        plain.geom_floodplain_areas,
        plain.geom_floodplain_widths,
    )[0]
    stage_dead = _compute_reach_stage_and_cfl_depth(
        0,
        np.float32(volume_m3),
        geom.geom_inbank,
        geom.geom_floodplain_areas,
        geom.geom_floodplain_widths,
    )[0]
    assert float(stage_plain) == pytest.approx(6.0, rel=1e-4)
    assert float(stage_dead) < float(stage_plain)

    # the flow section and the discharge are those of the width profile
    def section(g: Any) -> tuple[float, float]:
        area, perimeter = compute_floodplain_flow_section(
            effective_depth_m=np.float32(6.0),
            bankfull_depth_m=np.float32(4.0),
            levee_depth_m=np.float32(4.0),
            bankfull_width_m=np.float32(50.0),
            floodplain_areas=g.geom_floodplain_flow_areas,
            floodplain_widths=g.geom_floodplain_widths,
            row=0,
            side_slope_z=z,
        )
        return float(area), float(perimeter)

    assert section(geom) == section(plain)

    def discharge(g: Any) -> float:
        return float(
            solve_inertial_momentum(
                reach_idx=0,
                effective_depth=np.float32(6.0),
                water_slope=np.float32(-1e-4),
                curr_discharge=np.float32(0.0),
                min_wet_depth_m=np.float32(0.01),
                geom_inbank=g.geom_inbank,
                geom_floodplain_areas=g.geom_floodplain_flow_areas,
                geom_floodplain_widths=g.geom_floodplain_widths,
                g_dt_substep=np.float32(9.80665 * 60.0),
                sqrt_gravity=np.float32(np.sqrt(9.80665)),
                can_reverse=True,
                river_storage_m3_inertial=np.array([1e9], dtype=np.float64),
                inv_dt_substep=np.float32(1.0 / 60.0),
            )
        )

    assert discharge(geom) == discharge(plain) > 0.0


def test_shift_floodplain_dead_storage() -> None:
    """The dead storage is measured above the bank top like the widths."""
    from geb.hydrology.routing.river_surface import (
        shift_floodplain_dead_storage,
        width_profile_areas_m2,
    )

    widths = np.array(
        [[100.0 + 20.0 * d for d in FLOODPLAIN_PROFILE_DEPTHS]] * 3, dtype=np.float32
    )
    dead = np.where(np.array(FLOODPLAIN_PROFILE_DEPTHS) >= 2.0, 300.0, 0.0)
    storage = (width_profile_areas_m2(widths) + dead).astype(np.float32)
    shifted = shift_floodplain_dead_storage(
        storage_areas_m2_per_m=storage,
        profile_widths_m=widths,
        shift_m=np.array([0.0, 1.0, 3.0], dtype=np.float32),
    )
    # no shift: the table itself
    np.testing.assert_allclose(shifted[0], dead, atol=1e-3)
    # bank top 1 m above the surface: the step (between 1.5 and 2 m above the
    # surface) lies between 0.5 and 1 m above the bank top
    depths = np.array(FLOODPLAIN_PROFILE_DEPTHS)
    np.testing.assert_allclose(shifted[1][depths <= 0.5], 0.0, atol=1e-3)
    np.testing.assert_allclose(shifted[1][depths >= 1.0], 300.0, atol=1e-2)
    # bank top above the step: the depressions lie below the bank top
    np.testing.assert_allclose(shifted[2], 0.0, atol=1e-2)
    # a storage table below the integral of the widths is an error
    with pytest.raises(ValueError, match="smaller than the integral"):
        shift_floodplain_dead_storage(
            storage_areas_m2_per_m=storage - 10.0,
            profile_widths_m=widths,
            shift_m=np.zeros(3, dtype=np.float32),
        )


@pytest.mark.parametrize("invalid_shift_m", [-0.5, np.nan])
def test_shift_floodplain_refuses_bank_top_below_water_surface(
    invalid_shift_m: float,
) -> None:
    """A bank top below the water surface (negative or missing shift) is an error."""
    from geb.hydrology.routing.river_surface import (
        shift_floodplain_dead_storage,
        shift_floodplain_profile,
        width_profile_areas_m2,
    )

    widths: np.ndarray = np.array(
        [[100.0 + 20.0 * d for d in FLOODPLAIN_PROFILE_DEPTHS]] * 2, dtype=np.float32
    )
    shift_m: np.ndarray = np.array([0.0, invalid_shift_m], dtype=np.float32)
    with pytest.raises(ValueError, match="bank top must not lie below"):
        shift_floodplain_profile(widths, np.full(2, 5.0, dtype=np.float32), shift_m)
    with pytest.raises(ValueError, match="bank top must not lie below"):
        shift_floodplain_dead_storage(
            storage_areas_m2_per_m=width_profile_areas_m2(widths).astype(np.float32),
            profile_widths_m=widths,
            shift_m=shift_m,
        )


def test_update_max_depth_above_bank() -> None:
    """The daily maximum depth above the bank top follows the highest stage of the day."""
    from geb.hydrology.routing import update_max_depth_above_bank

    bed = np.array([10.0, 20.0, 5.0], dtype=np.float32)
    bankfull_depth = np.array([2.0, 3.0, 1.0], dtype=np.float32)
    is_river_channel = np.array([True, True, False])
    max_depth = np.full(3, np.nan, dtype=np.float32)
    max_depth[is_river_channel] = -np.inf
    for stage in ([11.0, 24.0, 9.0], [12.5, 22.0, 9.0], [11.5, 21.0, 9.0]):
        update_max_depth_above_bank(
            water_stage_m=np.array(stage, dtype=np.float32),
            bed_elevation_m=bed,
            bankfull_depth_m=bankfull_depth,
            is_river_channel=is_river_channel,
            max_depth_above_bank_m=max_depth,
        )
    # cell 0: highest stage 12.5 m, bank top 12 m; cell 1: 24 m over a bank top of
    # 23 m; cell 2 is not a river channel
    np.testing.assert_allclose(max_depth[:2], [0.5, 1.0])
    assert np.isnan(max_depth[2])
    # within the banks the depth above the bank top is negative
    max_depth[:2] = -np.inf
    update_max_depth_above_bank(
        water_stage_m=np.array([11.0, 21.0, 0.0], dtype=np.float32),
        bed_elevation_m=bed,
        bankfull_depth_m=bankfull_depth,
        is_river_channel=is_river_channel,
        max_depth_above_bank_m=max_depth,
    )
    np.testing.assert_allclose(max_depth[:2], [-1.0, -2.0])


def test_confluence_room_includes_dead_storage() -> None:
    """The volume that raises a flooded reach includes the dead storage it fills."""
    from geb.hydrology.routing.inertial_kernel import _reach_room_for_stage_rise_m3

    widths = np.array(
        [[100.0 + 20.0 * d for d in FLOODPLAIN_PROFILE_DEPTHS]], dtype=np.float32
    )
    dead = np.where(
        np.array(FLOODPLAIN_PROFILE_DEPTHS) >= 1.5, np.float32(300.0), np.float32(0.0)
    )[np.newaxis, :].astype(np.float32)

    def geometry(dead_storage: np.ndarray) -> Any:
        return build_inertial_geometry(
            river_length=np.array([1000.0], dtype=np.float32),
            river_width=np.array([50.0], dtype=np.float32),
            shape_exponent=np.array([0.5], dtype=np.float32),
            bankfull_depth=np.array([4.0], dtype=np.float32),
            bed_elevation=np.array([0.0], dtype=np.float32),
            ds_bed_elevation=np.array([-1.0], dtype=np.float32),
            interface_bed_elevation_max=np.array([0.0], dtype=np.float32),
            manning_n_sq=np.array([0.03**2], dtype=np.float32),
            floodplain_manning_n=np.array([0.06], dtype=np.float32),
            inv_dx_interface=np.array([1e-3], dtype=np.float32),
            pit_slope=np.array([1e-3], dtype=np.float32),
            floodplain_side_slope_m_per_m=np.array([2.0], dtype=np.float32),
            floodplain_profile_widths=widths,
            floodplain_dead_storage_areas=dead_storage,
            levee_depth=np.array([4.0], dtype=np.float32),
        )

    def room(g: Any, depth_m: float, rise_m: float) -> float:
        return float(
            _reach_room_for_stage_rise_m3(
                0,
                np.float32(depth_m),
                np.float32(rise_m),
                g.geom_inbank,
                g.geom_floodplain_areas,
                g.geom_floodplain_widths,
            )
        )

    plain, with_dead = geometry(np.zeros_like(dead)), geometry(dead)
    # 1 m above the bank top, rising 0.5 m: the step (1 to 1.5 m) fills on the way
    assert room(with_dead, 5.0, 0.5) == pytest.approx(
        room(plain, 5.0, 0.5) + 1000.0 * 300.0, rel=1e-4
    )
    # without dead storage the room is the area between the two levels
    assert room(plain, 5.0, 0.5) == pytest.approx(
        1000.0 * 0.5 * (120.0 + 130.0) * 0.5, rel=1e-4
    )
    # in the channel the top width times the rise, as before
    assert room(with_dead, 2.0, 0.5) == room(plain, 2.0, 0.5)


def test_meander_roughness_factor_is_smooth() -> None:
    """The meander factor rises linearly from 1.0 at sinuosity 1.2 to 1.3 at 1.5."""
    from geb.hydrology.routing.river_surface import get_meander_roughness_factor

    np.testing.assert_allclose(
        get_meander_roughness_factor(np.array([1.0, 1.2, 1.35, 1.5, 2.0])),
        [1.0, 1.0, 1.15, 1.3, 1.3],
    )
