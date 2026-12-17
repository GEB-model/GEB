"""Tests to for outflow workflow."""

import geopandas as gpd
import numpy as np
import pytest
import shapely

from geb.geb_types import TwoDArrayBool
from geb.hazards.floods.workflows.outflow import (
    create_outflow_in_mask,
    find_domain_edge_cells,
    get_river_surface_elevation,
    select_outflow_boundary_width,
    select_river_exit_point,
)


@pytest.fixture
def mask() -> TwoDArrayBool:
    """Provides a simple flood mask for testing.

    Returns:
        A 2D boolean array representing a flood mask.
    """
    return np.array(
        [
            [False, False, False, False, False],
            [False, True, True, True, False],
            [False, True, True, True, False],
            [False, False, False, False, False],
        ]
    )


def test_create_outflow_in_mask_width_1(mask: TwoDArrayBool) -> None:
    """Test the create_outflow_in_mask function with a simple mask."""
    row, col = 2, 2
    width_cells = 1

    outflow_mask: TwoDArrayBool = create_outflow_in_mask(mask, row, col, width_cells)

    # Expected outflow points (this is just an example; adjust as needed)
    expected_outflow = np.array(
        [
            [False, False, False, False, False],
            [False, False, False, False, False],
            [False, False, True, False, False],
            [False, False, False, False, False],
        ]
    )

    assert np.array_equal(outflow_mask, expected_outflow)


def test_create_outflow_in_mask_width_3(mask: TwoDArrayBool) -> None:
    """Test the create_outflow_in_mask function with a simple mask and width 3."""
    row, col = 2, 2
    width_cells = 3

    outflow_mask: TwoDArrayBool = create_outflow_in_mask(mask, row, col, width_cells)

    expected_outflow = np.array(
        [
            [False, False, False, False, False],
            [False, False, False, False, False],
            [False, True, True, True, False],
            [False, False, False, False, False],
        ]
    )
    assert np.array_equal(outflow_mask, expected_outflow)


def test_create_outflow_in_mask_width_5_difficult_mask() -> None:
    """Test the create_outflow_in_mask function with a simple mask and width 3."""
    row, col = 2, 2
    width_cells = 5

    mask: TwoDArrayBool = np.array(
        [
            [False, False, False, False, False],
            [False, True, True, False, True],
            [False, True, True, True, False],
            [False, False, False, True, False],
        ]
    )

    outflow_mask: TwoDArrayBool = create_outflow_in_mask(mask, row, col, width_cells)

    expected_outflow = np.array(
        [
            [False, False, False, False, False],
            [False, True, False, False, False],
            [False, True, True, True, False],
            [False, False, False, True, False],
        ]
    )
    assert np.array_equal(outflow_mask, expected_outflow)


def test_create_outflow_in_mask_invalid_width(mask: TwoDArrayBool) -> None:
    """Test that create_outflow_in_mask raises ValueError for invalid width_cells."""
    row, col = 2, 2
    width_cells = 4  # Even number, should raise ValueError

    with pytest.raises(ValueError):
        create_outflow_in_mask(mask, row, col, width_cells)


def test_create_outflow_in_mask_too_high_width(mask: TwoDArrayBool) -> None:
    """Test that create_outflow_in_mask handles too high width_cells gracefully."""
    row, col = 2, 2
    width_cells = 101  # Wider than the mask

    outflow_mask: TwoDArrayBool = create_outflow_in_mask(mask, row, col, width_cells)

    # In this case, the entire mask should be marked as outflow
    expected_outflow = np.array(
        [
            [False, False, False, False, False],
            [False, True, True, True, False],
            [False, True, True, True, False],
            [False, False, False, False, False],
        ]
    )
    assert np.array_equal(outflow_mask, expected_outflow)


def test_create_outflow_in_mask_outside_mask(mask: TwoDArrayBool) -> None:
    """Test that create_outflow_in_mask handles starting point outside the mask."""
    row, col = 0, 0  # Outside the True area
    width_cells = 3

    with pytest.raises(ValueError):
        create_outflow_in_mask(mask, row, col, width_cells)


def test_create_outflow_in_mask_not_on_border() -> None:
    """Test that create_outflow_in_mask handles starting point not on the border."""
    mask: TwoDArrayBool = np.array(
        [
            [False, True, True, True, False],
            [False, True, True, True, False],
            [False, True, True, True, False],
            [False, False, False, False, False],
        ]
    )
    row, col = 1, 2  # Inside the True area but not on the border
    width_cells = 3

    with pytest.raises(ValueError):
        create_outflow_in_mask(mask, row, col, width_cells)


def test_find_domain_edge_cells() -> None:
    """Test that only the active cells bordering the outside of the domain are edge cells.

    The domain is the whole grid except the last column. Inactive cells inside the
    domain (a hole) do not make their neighbours edge cells, active cells outside
    the domain (an outflow bulge) are not edge cells and do not make their
    neighbours edge cells, and boundary cells (mask 2) are left unchanged.
    """
    mask: np.ndarray = np.array(
        [
            [1, 1, 1, 1, 0],
            [1, 0, 1, 1, 1],
            [1, 1, 1, 2, 0],
            [1, 1, 1, 1, 0],
        ],
        dtype=np.uint8,
    )
    in_domain: TwoDArrayBool = np.ones(mask.shape, dtype=bool)
    in_domain[:, 4] = False
    can_be_edge: TwoDArrayBool = np.ones(mask.shape, dtype=bool)

    edge: TwoDArrayBool = find_domain_edge_cells(mask, in_domain, can_be_edge)

    expected: TwoDArrayBool = np.array(
        [
            # the top row borders the edge of the grid, and (0, 3) also the outside
            [True, True, True, True, False],
            # (1, 0) borders the grid edge; (1, 2) borders only the hole; (1, 3)
            # borders the active bulge outside the domain; the bulge is not an edge
            [True, False, False, False, False],
            # the boundary cell (2, 3) is not an edge cell
            [True, False, False, False, False],
            [True, True, True, True, False],
        ]
    )
    assert np.array_equal(edge, expected)


def test_find_domain_edge_cells_closed_subbasin() -> None:
    """Test that cells that may not be edge cells (a closed subbasin) stay closed."""
    mask: np.ndarray = np.ones((3, 3), dtype=np.uint8)
    in_domain: TwoDArrayBool = np.ones(mask.shape, dtype=bool)
    can_be_edge: TwoDArrayBool = np.ones(mask.shape, dtype=bool)
    can_be_edge[:, 0] = False  # the left column is part of a closed subbasin

    edge: TwoDArrayBool = find_domain_edge_cells(mask, in_domain, can_be_edge)

    expected: TwoDArrayBool = np.array(
        [
            [False, True, True],
            [False, False, True],
            [False, True, True],
        ]
    )
    assert np.array_equal(edge, expected)


def test_find_domain_edge_cells_shape_mismatch() -> None:
    """Test that arrays of different shapes raise a ValueError."""
    mask: np.ndarray = np.ones((3, 3), dtype=np.uint8)
    with pytest.raises(ValueError, match="same shape"):
        find_domain_edge_cells(
            mask, np.ones((3, 4), dtype=bool), np.ones((3, 3), dtype=bool)
        )


def test_get_river_surface_elevation() -> None:
    """Test that the surface of the river itself nearest to the location is used."""
    profiles: gpd.GeoDataFrame = gpd.GeoDataFrame(
        {
            "river_id": [1, 1, 1, 2],
            "water_surface_elevation_m": [2.0, 0.5, np.nan, 9.0],
        },
        geometry=gpd.points_from_xy([0, 100, 200, 250], [0, 0, 0, 0]),
        crs="EPSG:32615",
    )
    # river 2 is nearer, and the nearest point of river 1 has no valid elevation
    location: shapely.Point = shapely.Point(240, 0)
    assert get_river_surface_elevation(profiles, 1, location) == 0.5
    assert get_river_surface_elevation(profiles, 3, location) is None


def test_select_river_exit_point() -> None:
    """The exit is the end of the last part of the river inside the area."""
    area = shapely.box(0, 0, 10, 10)
    # leaves the area at (10, 2), and flows through it again from (10, 6) to (5, 10)
    river = shapely.LineString([(5, 2), (12, 2), (12, 6), (5, 6), (5, 12)])
    assert select_river_exit_point(river, area, 1.0) == shapely.Point(5, 10)


def test_select_river_exit_point_ignores_touching_corner() -> None:
    """A corner that the river touches after it has left the area is not an exit."""
    area = shapely.union_all([shapely.box(0, 0, 10, 10), shapely.box(10, 12, 20, 22)])
    # leaves the area at (6, 10), and then only touches the corner at (10, 12)
    river = shapely.LineString([(6, 5), (6, 16), (12, 10)])
    assert river.intersects(shapely.Point(10, 12))
    assert select_river_exit_point(river, area, 1.0) == shapely.Point(6, 10)


def test_select_river_exit_point_river_not_in_area() -> None:
    """A river that only touches the area, or does not reach it, has no exit."""
    area = shapely.box(0, 0, 10, 10)
    touching_river = shapely.LineString([(8, 12), (12, 8)])
    distant_river = shapely.LineString([(20, 20), (30, 30)])
    assert select_river_exit_point(touching_river, area, 1.0) is None
    assert select_river_exit_point(distant_river, area, 1.0) is None


def test_select_outflow_boundary_width() -> None:
    """Low outflow cells get the lowland width, others and unknown the default width."""
    widths = {"width_m": 500.0, "lowland_width_m": 1000.0}
    assert (
        select_outflow_boundary_width(2.0, **widths, lowland_maximum_elevation_m=10.0)
        == 1000.0
    )
    assert (
        select_outflow_boundary_width(10.0, **widths, lowland_maximum_elevation_m=10.0)
        == 1000.0
    )
    assert (
        select_outflow_boundary_width(-1.0, **widths, lowland_maximum_elevation_m=10.0)
        == 1000.0
    )
    assert (
        select_outflow_boundary_width(10.5, **widths, lowland_maximum_elevation_m=10.0)
        == 500.0
    )
    assert (
        select_outflow_boundary_width(
            float("nan"), **widths, lowland_maximum_elevation_m=10.0
        )
        == 500.0
    )


def test_select_outflow_boundary_width_invalid() -> None:
    """Widths must be positive."""
    with pytest.raises(ValueError):
        select_outflow_boundary_width(2.0, 0.0, 1000.0, 10.0)
