"""Tests for lake and reservoir functions in GEB."""

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest

from geb.hydrology.waterbodies import (
    get_construction_years,
    get_lake_height_from_bottom,
    get_lake_storage_from_height_above_bottom,
)


def test_get_lake_height_from_bottom() -> None:
    """Test calculation of lake height from storage and area.

    Verifies that lake height is correctly calculated as storage divided by area,
    and that the inverse function produces consistent results.
    """
    lake_area = np.array([100]).astype(np.float32)
    lake_storage = np.linspace(0, 1000, 100).astype(np.float64)

    lake_height = get_lake_height_from_bottom(
        lake_storage=lake_storage, lake_area=lake_area
    )

    np.testing.assert_allclose(
        lake_height,
        np.linspace(0, 10, 100),
    )

    np.testing.assert_allclose(
        lake_storage,
        get_lake_storage_from_height_above_bottom(
            lake_height=lake_height, lake_area=lake_area
        ),
    )


def test_get_lake_storage_from_height_above_bottom() -> None:
    """Test calculation of lake storage from height and area.

    Verifies that lake storage is correctly calculated as height times area,
    and that the inverse function produces consistent results.
    """
    lake_area = np.array([100])
    lake_height = np.linspace(0, 10, 100).astype(np.float32)

    lake_storage = get_lake_storage_from_height_above_bottom(
        lake_height=lake_height, lake_area=lake_area
    )

    np.testing.assert_allclose(
        lake_storage,
        np.linspace(0, 1000, 100),
    )

    np.testing.assert_allclose(
        lake_height,
        get_lake_height_from_bottom(lake_storage=lake_storage, lake_area=lake_area),
    )


def test_waterbodies_depth_and_stage_calculations() -> None:
    """Test WaterBodies.water_depth_from_bottom and WaterBodies.get_water_stage_m calculations."""
    from unittest.mock import MagicMock

    from geb.hydrology.waterbodies import WaterBodies

    mock_model = MagicMock()
    mock_model.in_spinup = False
    mock_model.config = {
        "hydrology": {
            "hydrological_year_start_month": 10,
            "routing": {"lake_outflow_multiplier": np.float32(1.0)},
        },
    }
    mock_hydrology = MagicMock()

    wb = WaterBodies(model=mock_model, hydrology=mock_hydrology)
    wb.var.lake_area = np.array([200000.0], dtype=np.float32)
    wb.var.outflow_height = np.array([5.0], dtype=np.float32)
    wb.var.storage = np.array([1000000.0], dtype=np.float64)

    outflow_bed_elev = np.array([25.0], dtype=np.float32)

    # 1. Normal lake storage (storage = outflow_height * lake_area)
    wb.var.storage[0] = float(wb.var.outflow_height[0] * wb.var.lake_area[0])
    depth = wb.water_depth_from_bottom
    stage = wb.get_water_stage_m(outflow_bed_elev)
    assert np.isclose(depth[0], wb.var.outflow_height[0])
    assert np.isclose(stage[0], outflow_bed_elev[0])

    # 2. Flooded lake storage (storage increased by 200,000 m3 over 200,000 m2 area = +1.0 m)
    wb.var.storage[0] += 200000.0
    stage_flooded = wb.get_water_stage_m(outflow_bed_elev)
    assert np.isclose(stage_flooded[0], outflow_bed_elev[0] + 1.0)

    # 3. Dry lake storage (storage = 0 m3) -> stage should equal bottom elevation
    wb.var.storage[0] = 0.0
    stage_dry = wb.get_water_stage_m(outflow_bed_elev)
    bottom_elev = outflow_bed_elev[0] - wb.var.outflow_height[0]
    assert np.isclose(stage_dry[0], bottom_elev)


def test_flatten_waterbody_elevations() -> None:
    """Test that flatten_waterbody_elevations flattens all cells within a waterbody to its outlet elevation."""
    from unittest.mock import MagicMock

    from geb.hydrology.waterbodies import WaterBodies

    mock_model = MagicMock()
    mock_model.in_spinup = False
    mock_model.config = {
        "hydrology": {
            "hydrological_year_start_month": 10,
            "routing": {"lake_outflow_multiplier": np.float32(1.0)},
        },
    }
    mock_hydrology = MagicMock()
    mock_grid = MagicMock()
    mock_grid.compressed_size = 5

    wb = WaterBodies(model=mock_model, hydrology=mock_hydrology)
    wb.grid = mock_grid

    # 4 cells: cell 0 and 1 are in waterbody 0; cell 2 is in waterbody 1; cell 3 is a normal river cell (-1)
    wb.grid.var.waterbody_ids = np.array([0, 0, 1, -1], dtype=np.int32)
    # Outlet for waterbody 0 is at cell 1; outlet for waterbody 1 is at cell 2
    wb.grid.var.waterbody_outflow_points = np.array([-1, 0, 1, -1], dtype=np.int32)
    wb.var.waterbody_outflow_linear_mapping = np.array([1, 2], dtype=np.int32)

    wb.var.waterbodies = gpd.GeoDataFrame({"elevation": [15.0, 80.0]})

    # Initial bed elevations: cell 0 (lake shore) is 300 m, cell 1 (lake outlet) is 15 m
    raw_elev = np.array([300.0, 15.0, 80.0, 120.0], dtype=np.float32)

    flattened = wb.flatten_waterbody_elevations(raw_elev)

    # Cell 0 must be flattened to match outlet cell 1 (15 m)
    assert flattened[0] == 15.0
    assert flattened[1] == 15.0
    assert flattened[2] == 80.0
    assert flattened[3] == 120.0


def test_off_waterbodies_filtered_out_at_spinup() -> None:
    """Test that waterbodies with waterbody_type == 0 (OFF) are excluded during spinup."""
    from unittest.mock import MagicMock

    import geopandas as gpd
    import pandas as pd

    from geb.hydrology.waterbodies import LAKE, OFF, RESERVOIR, WaterBodies

    mock_model = MagicMock()
    mock_model.in_spinup = False
    mock_model.config = {
        "hydrology": {
            "hydrological_year_start_month": 10,
            "routing": {"lake_outflow_multiplier": np.float32(1.0)},
        },
    }
    mock_hydrology = MagicMock()
    mock_grid = MagicMock()
    mock_grid.compressed_size = 5

    # Raw grid waterbody_id has 3 waterbodies: 10, 20, 30
    # 10: LAKE (active), 20: OFF (disabled), 30: RESERVOIR (active)
    raw_wb_id = np.array([10, 10, 20, 30, -1], dtype=np.int32)
    raw_outflow_points = np.array([-1, 10, 20, 30, -1], dtype=np.int32)

    def mock_load2d(file_path: str, compress: bool = False) -> np.ndarray:
        if "waterbody_outflow_points" in file_path:
            return raw_outflow_points
        return raw_wb_id

    mock_grid.load2d.side_effect = mock_load2d
    mock_hydrology.routing.var.discharge_in_rivers_m3_s_substep = np.zeros(
        5, dtype=np.float32
    )

    upstream_area = np.array([100, 200, 50, 300, 400], dtype=np.int32)
    mock_hydrology.routing.grid.var.upstream_area_n_cells = upstream_area

    wb_data = gpd.GeoDataFrame(
        {
            "waterbody_type": [LAKE, OFF, RESERVOIR],
            "average_area": [1e6, 2e6, 3e6],
            "volume_total": [5e6, 1e7, 2e7],
            "average_discharge": [10.0, 20.0, 30.0],
        },
        index=pd.Index([10, 20, 30], name="waterbody_id"),
    )

    wb = WaterBodies(model=mock_model, hydrology=mock_hydrology)
    wb.grid = mock_grid
    wb.model.files = {
        "grid": {
            "waterbodies/waterbody_id": "dummy_grid_path",
            "waterbodies/waterbody_outflow_points": "dummy_grid_path/waterbody_outflow_points",
            "routing/river_surface_elevation_m": "dummy_grid_path",
        },
        "geom": {"waterbodies/waterbody_data": "dummy_geom_path"},
    }

    # Patch read_geom to return wb_data
    import pytest

    with pytest.MonkeyPatch.context() as mp:
        mp.setattr(
            "geb.hydrology.waterbodies.read_geom", lambda path: wb_data.reset_index()
        )
        wb.spinup()

    # Active waterbodies should only be 10 (LAKE) and 30 (RESERVOIR) -> mapped to 0 and 1
    assert len(wb.var.waterbodies) == 2
    assert set(wb.var.waterbodies.index) == {10, 30}
    # Cell 2 (originally waterbody 20 which is OFF) must now be -1
    assert wb.grid.var.waterbody_ids[2] == -1
    # Cells for waterbody 10 and 30 must have valid mapped IDs (0 and 1)
    assert wb.grid.var.waterbody_ids[0] != -1
    assert wb.grid.var.waterbody_ids[1] != -1
    assert wb.grid.var.waterbody_ids[3] != -1


def test_identify_waterbody_outflows_and_absorb_trapped_river_cells() -> None:
    """Test identifying waterbody outflows with elevation tie-breaking and absorbing trapped river cells."""
    from geb.build.modules.hydrography import (
        absorb_trapped_river_cells,
        identify_waterbody_outflows,
    )

    # 1. Test identify_waterbody_outflows with tie-breaking on minimum elevation
    # 2x3 grid:
    # Waterbody 1 covers (0, 0) and (0, 1).
    # Both have the same upstream area (100 cells), but (0, 1) has lower elevation (10 m vs 20 m).
    wb_id = np.array([[1, 1, -1], [-1, -1, -1]], dtype=np.int32)
    uparea = np.array([[100, 100, 50], [10, 10, 10]], dtype=np.int32)
    elevation = np.array([[20.0, 10.0, 30.0], [50.0, 50.0, 50.0]], dtype=np.float32)

    outflows = identify_waterbody_outflows(
        waterbody_id=wb_id,
        upstream_area_n_cells=uparea,
        elevation_min_m=elevation,
    )
    # Outflow must be at (0, 1) due to lower elevation
    assert outflows[0, 1] == 1
    assert outflows[0, 0] == -1

    # 2. Test absorb_trapped_river_cells
    # 1x5 grid:
    # (0, 0): Lake cell (wb=10), non-outflow, ldd=6 (drains EAST to 0, 1)
    # (0, 1): Trapped river cell (river_ids=99, wb=-1), ldd=6 (drains EAST to 0, 2)
    # (0, 2): Lake cell (wb=10), outflow cell, ldd=6 (drains EAST to 0, 3)
    # (0, 3): Normal downstream river cell (river_ids=99, wb=-1), ldd=6 (drains EAST to 0, 4)
    # (0, 4): River outlet (river_ids=99, wb=-1), ldd=5 (pit)
    test_wb = np.array([[10, -1, 10, -1, -1]], dtype=np.int32)
    test_outflows = np.array([[-1, -1, 10, -1, -1]], dtype=np.int32)
    test_rivers = np.array([[-1, 99, -1, 99, 99]], dtype=np.int32)
    # D8: 6 is East, 5 is pit
    test_ldd = np.array([[6, 6, 6, 6, 5]], dtype=np.uint8)
    import pyflwdir

    test_flow_raster = pyflwdir.from_array(test_ldd, ftype="ldd")

    updated_wb = absorb_trapped_river_cells(
        waterbody_id=test_wb,
        waterbody_outflows=test_outflows,
        river_ids=test_rivers,
        flow_raster=test_flow_raster,
    )

    # (0, 1) must be absorbed into upstream waterbody 10
    assert updated_wb[0, 1] == 10
    # (0, 3) and (0, 4) are downstream of the true outflow, so they must remain rivers (-1 for waterbody)
    assert updated_wb[0, 3] == -1
    assert updated_wb[0, 4] == -1

    # 3. Test edge case: river leaves the river network before reconnecting to a waterbody
    # (0, 0): Lake cell (wb=10), non-outflow
    # (0, 1): River cell (river_ids=99, wb=-1)
    # (0, 2): Non-river land cell (river_ids=-1, wb=-1)
    # (0, 3): Lake cell (wb=10, pit)
    test_wb_leaves = np.array([[10, -1, -1, 10]], dtype=np.int32)
    test_outflows_leaves = np.array([[-1, -1, -1, 10]], dtype=np.int32)
    test_rivers_leaves = np.array([[-1, 99, -1, -1]], dtype=np.int32)
    test_ldd_leaves = np.array([[6, 6, 6, 5]], dtype=np.uint8)
    flw_leaves = pyflwdir.from_array(test_ldd_leaves, ftype="ldd")

    updated_wb_leaves = absorb_trapped_river_cells(
        waterbody_id=test_wb_leaves,
        waterbody_outflows=test_outflows_leaves,
        river_ids=test_rivers_leaves,
        flow_raster=flw_leaves,
    )
    # (0, 1) must NOT be absorbed because flow left the river network before reaching a waterbody
    assert updated_wb_leaves[0, 1] == -1

    # 4. Test edge case: multi-cell trapped river path
    # (0, 0): Lake cell (wb=5), non-outflow
    # (0, 1): River cell (river_ids=1, wb=-1)
    # (0, 2): River cell (river_ids=1, wb=-1)
    # (0, 3): Lake cell (wb=5, outflow, pit)
    test_wb_multi = np.array([[5, -1, -1, 5]], dtype=np.int32)
    test_outflows_multi = np.array([[-1, -1, -1, 5]], dtype=np.int32)
    test_rivers_multi = np.array([[-1, 1, 1, -1]], dtype=np.int32)
    test_ldd_multi = np.array([[6, 6, 6, 5]], dtype=np.uint8)
    flw_multi = pyflwdir.from_array(test_ldd_multi, ftype="ldd")

    updated_wb_multi = absorb_trapped_river_cells(
        waterbody_id=test_wb_multi,
        waterbody_outflows=test_outflows_multi,
        river_ids=test_rivers_multi,
        flow_raster=flw_multi,
    )
    # Both (0, 1) and (0, 2) must be absorbed
    assert updated_wb_multi[0, 1] == 5
    assert updated_wb_multi[0, 2] == 5

    # 5. Test edge case: river connects to a DIFFERENT downstream waterbody (must NOT be absorbed)
    # (0, 0): Lake cell (wb=5), non-outflow
    # (0, 1): River cell (river_ids=1, wb=-1)
    # (0, 2): Downstream lake cell (wb=6, outflow, pit)
    test_wb_diff = np.array([[5, -1, 6]], dtype=np.int32)
    test_outflows_diff = np.array([[-1, -1, 6]], dtype=np.int32)
    test_rivers_diff = np.array([[-1, 1, -1]], dtype=np.int32)
    test_ldd_diff = np.array([[6, 6, 5]], dtype=np.uint8)
    flw_diff = pyflwdir.from_array(test_ldd_diff, ftype="ldd")

    updated_wb_diff = absorb_trapped_river_cells(
        waterbody_id=test_wb_diff,
        waterbody_outflows=test_outflows_diff,
        river_ids=test_rivers_diff,
        flow_raster=flw_diff,
    )
    # (0, 1) must NOT be absorbed because it connects to a different waterbody (6 != 5)
    assert updated_wb_diff[0, 1] == -1


def test_prune_starved_river_cells() -> None:
    """Test pruning starved river cells originating from non-outflow waterbody cells."""
    import pyflwdir

    from geb.hydrology.routing import prune_starved_river_cells

    # 1. Test parallel outflow channel (happy path):
    # 2x3 grid:
    # Row 0: Lake cell (wb=10, non-outflow), drains EAST (6) -> River cell (0, 1), drains SOUTH (2) -> Confluence (1, 1)
    # Row 1: Lake cell (wb=10, outflow), drains EAST (6) -> Confluence (1, 1), drains EAST (6) -> River outlet (1, 2, pit 5)
    #
    # Flow direction (LDD):
    # (0, 0)=6 (East),  (0, 1)=2 (South), (0, 2)=5 (Pit)
    # (1, 0)=6 (East),  (1, 1)=6 (East),  (1, 2)=5 (Pit)
    wb_grid = np.array([[10, -1, -1], [10, -1, -1]], dtype=np.int32)
    outflows_grid = np.array([[-1, -1, -1], [10, -1, -1]], dtype=np.int32)
    rivers_grid = np.array([[-1, 99, -1], [-1, 99, 99]], dtype=np.int32)
    ldd_grid = np.array([[6, 2, 5], [6, 6, 5]], dtype=np.uint8)
    flw = pyflwdir.from_array(ldd_grid, ftype="ldd")

    pruned = prune_starved_river_cells(
        waterbody_id=wb_grid,
        waterbody_outflows=outflows_grid,
        river_ids=rivers_grid,
        flow_raster=flw,
    )

    # (0, 1) is a starved parallel branch from non-outflow cell (0, 0), so it must be pruned to -1
    assert pruned[0, 1] == -1
    # (1, 1) receives the official outflow from (1, 0), so it must remain an active river
    assert pruned[1, 1] == 99
    # (1, 2) receives flow from (1, 1), so it must remain an active river
    assert pruned[1, 2] == 99

    # 2. Test multi-cell dead-end starved reach:
    # 1x4 grid:
    # (0, 0): Lake cell (wb=5, non-outflow), drains EAST (6)
    # (0, 1): River cell (river=1), drains EAST (6)
    # (0, 2): River cell (river=1), drains EAST (6)
    # (0, 3): River outlet (river=1, pit 5)
    wb_dead = np.array([[5, -1, -1, -1]], dtype=np.int32)
    outflows_dead = np.array([[-1, -1, -1, -1]], dtype=np.int32)
    rivers_dead = np.array([[-1, 1, 1, 1]], dtype=np.int32)
    ldd_dead = np.array([[6, 6, 6, 5]], dtype=np.uint8)
    flw_dead = pyflwdir.from_array(ldd_dead, ftype="ldd")

    pruned_dead = prune_starved_river_cells(
        waterbody_id=wb_dead,
        waterbody_outflows=outflows_dead,
        river_ids=rivers_dead,
        flow_raster=flw_dead,
    )
    # All river cells along the starved channel must be pruned
    assert pruned_dead[0, 1] == -1
    assert pruned_dead[0, 2] == -1
    assert pruned_dead[0, 3] == -1


def test_remove_waterbody_cells_outside_catchment() -> None:
    """A small lake next to the main river does not take over the river cell."""
    from geb.build.modules.hydrography import remove_waterbody_cells_outside_catchment

    # lake 1: gravel pit (catchment 2 km2) touching a side cell and the main river cell
    # lake 2: lake the river flows through (catchment 1000 km2)
    waterbody_id = np.array([[1, 1, -1], [2, 2, -1]], dtype=np.int32)
    upstream_area_m2 = np.array(
        [[1.5e6, 900e6, 3e6], [800e6, 1000e6, 5e6]], dtype=np.float32
    )
    updated = remove_waterbody_cells_outside_catchment(
        waterbody_id=waterbody_id,
        upstream_area_m2=upstream_area_m2,
        waterbody_ids=np.array([2, 1], dtype=np.int32),
        catchment_area_m2=np.array([1000e6, 2e6], dtype=np.float32),
    )
    np.testing.assert_array_equal(updated, [[1, -1, -1], [2, 2, -1]])
    # the input is not modified
    assert waterbody_id[0, 1] == 1


def test_is_flow_through_waterbody() -> None:
    """Gravel pits along a large river are flushed within hours; real lakes are not."""
    from geb.build.modules.hydrography import is_flow_through_waterbody

    volume_total_m3 = np.array([0.6e6, 1.8e6, 4.8e10, 25e6])
    average_discharge_m3_per_s = np.array([353.0, 0.5, 370.0, 105.0])
    # pit on the Meuse (~40 min), small lake on a brook (~40 days),
    # Lake Constance (~4 years), reservoir (~2.8 days)
    np.testing.assert_array_equal(
        is_flow_through_waterbody(volume_total_m3, average_discharge_m3_per_s),
        [True, False, False, False],
    )

    # without discharge the residence time is infinite (or undefined): kept
    np.testing.assert_array_equal(
        is_flow_through_waterbody(np.array([1e6, 0.0]), np.array([0.0, 0.0])),
        [False, False],
    )


@pytest.mark.parametrize(
    "years",
    [
        pd.Series([1990, 2005], dtype=np.int32),
        pd.Series([1990.0, np.nan], dtype=np.float64),
    ],
)
def test_construction_years_are_writable(years: pd.Series) -> None:
    """The years can be changed in place, also for an int32 column without gaps."""
    construction_years: np.ndarray = get_construction_years(
        pd.DataFrame({"gdw_construction_year": years})
    )
    construction_years[0] = 0
    assert construction_years.dtype == np.int32
    assert construction_years[1] in (2005, 0)


def test_construction_years_missing_column() -> None:
    """Without a construction year column every water body gets year 0."""
    construction_years: np.ndarray = get_construction_years(
        pd.DataFrame({"waterbody_type": [1, 2, 1]})
    )
    assert construction_years.tolist() == [0, 0, 0]
