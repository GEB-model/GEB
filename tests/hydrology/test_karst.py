"""Unit tests for karst conduit capture, release and storage conservation."""

from types import SimpleNamespace
from typing import cast
from unittest.mock import MagicMock

import numpy as np
import pytest
from affine import Affine

from geb.config_schema import KarstConfig
from geb.hydrology.karst import Karst
from geb.hydrology.landcovers import ALL_LAND_COVER_TYPES


@pytest.fixture
def karst() -> Karst:
    """Create a karst module with six land covers across two grid cells.

    Returns:
        A karst module with equal HRU areas and otherwise isolated dependencies.
    """
    model: MagicMock = MagicMock()
    model.config = {
        "hydrology": {
            "karst": {
                "capture_fraction": 1.0,
                "epikarst_release_time_days": 10.0,
            }
        }
    }
    model.files = {"grid": {"groundwater/karst_fraction": "karst.zarr"}}
    model.in_spinup = True
    hydrology: MagicMock = MagicMock()
    hydrology.grid.var = SimpleNamespace()
    hydrology.grid.load2d.return_value = np.ones(2, dtype=np.float32)
    hydrology.HRU.var.land_use_type = np.array(ALL_LAND_COVER_TYPES)
    hydrology.to_HRU.side_effect = lambda *, data: np.repeat(data, 3)
    hydrology.to_grid.side_effect = lambda *, HRU_data: HRU_data.reshape(2, 3).mean(
        axis=1
    )
    karst = Karst(model, hydrology)
    # large epikarst: no overflow to the matrix unless a test sets a small one
    karst.__dict__["epikarst_capacity_m"] = np.full(2, 10.0)
    # no leakage to the matrix unless a test sets it
    karst.__dict__["epikarst_leakage_time_days"] = np.full(2, 1e12)
    # conduit release time of 10 days in both cells unless a test sets it
    karst.__dict__["conduit_release_time_days"] = np.full(2, 10.0)
    return karst


@pytest.mark.parametrize("coverage", [0.0, 0.6, 1.0])
@pytest.mark.parametrize("capture_fraction", [0.0, 0.5, 1.0])
def test_karst_step(karst: Karst, coverage: float, capture_fraction: float) -> None:
    """Capture only eligible land flows into the conduits and conserve water.

    Args:
        karst: Isolated karst module with all six land-cover types.
        coverage: Dimensionless karst coverage (0–1).
        capture_fraction: Dimensionless runoff and interflow capture (0–1).
    """
    # Different coverage and initial storage in each cell expose swapped indices.
    karst.karst_fraction[:] = [coverage, coverage / 2]
    karst.storage_m[:] = [0.01, 0.02]
    karst.model.config["hydrology"]["karst"]["capture_fraction"] = capture_fraction
    runoff_m: np.ndarray = np.full((24, 6), 0.0005, dtype=np.float32)
    interflow_m: np.ndarray = np.full((24, 6), 0.00025, dtype=np.float32)
    previous_storage_m: np.ndarray = karst.storage_m.copy()
    # Only the karst part of a cell captures water (weighted by the karst fraction).
    # Sealed and open-water HRUs (the last two) must retain all their input flows.
    eligible_karst_fraction: np.ndarray = np.array(
        [coverage, coverage, coverage, coverage / 2, 0.0, 0.0]
    )
    expected_capture_m: np.ndarray = 0.018 * eligible_karst_fraction * capture_fraction
    expected_inflow_m: np.ndarray = np.array(
        [
            0.018 * capture_fraction * coverage,
            0.018 * capture_fraction * coverage / 2 / 3,
        ]
    )
    discharge_m: np.ndarray
    soil_m: np.ndarray = np.zeros(6, dtype=np.float32)
    flow_before_m: np.ndarray = runoff_m.sum(axis=0) + interflow_m.sum(axis=0)
    discharge_m, matrix_recharge_m = karst.step(runoff_m, interflow_m, soil_m)
    np.testing.assert_array_equal(matrix_recharge_m, np.zeros(2))
    # the captured water is what the runoff and interflow lost
    captured_m: np.ndarray = flow_before_m - (
        runoff_m.sum(axis=0) + interflow_m.sum(axis=0)
    )

    np.testing.assert_allclose(captured_m, expected_capture_m, rtol=1e-5, atol=1e-9)
    np.testing.assert_allclose(
        runoff_m,
        np.broadcast_to(
            0.0005 * (1 - eligible_karst_fraction * capture_fraction), (24, 6)
        ),
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        interflow_m,
        np.broadcast_to(
            0.00025 * (1 - eligible_karst_fraction * capture_fraction), (24, 6)
        ),
        rtol=1e-6,
    )
    # Analytical solution for a one-day step with constant inflow and K = 10 days.
    expected_storage_m: np.ndarray = previous_storage_m * np.exp(-0.1) + (
        10.0 * expected_inflow_m * (1 - np.exp(-0.1))
    )
    np.testing.assert_allclose(karst.storage_m, expected_storage_m, rtol=1e-6)
    np.testing.assert_allclose(
        discharge_m,
        previous_storage_m + expected_inflow_m - expected_storage_m,
        rtol=1e-6,
    )
    assert discharge_m.dtype == np.float64
    assert karst.storage_m.dtype == np.float64
    # Each cell represents three equal-area HRUs; all original water is accounted for.
    np.testing.assert_allclose(
        (runoff_m.sum(axis=0) + interflow_m.sum(axis=0)).reshape(2, 3).mean(axis=1)
        + discharge_m
        + karst.storage_m,
        previous_storage_m + 0.018,
        rtol=1e-6,
    )


def test_karst_dry_recession(karst: Karst) -> None:
    """Release existing storage on dry days even when capture is disabled.

    Args:
        karst: Isolated karst module.
    """
    karst.model.config["hydrology"]["karst"]["capture_fraction"] = 0.0
    karst.storage_m[:] = [0.02, 0.04]
    initial_storage_m: np.ndarray = karst.storage_m.copy()
    cumulative_discharge_m: np.ndarray = np.zeros(2)
    for day in range(1, 31):
        discharge_m: np.ndarray = karst.step(
            np.zeros((24, 6), dtype=np.float32),
            np.zeros((24, 6), dtype=np.float32),
            np.zeros(6, dtype=np.float32),
        )[0]
        cumulative_discharge_m += discharge_m
        np.testing.assert_allclose(
            karst.storage_m, initial_storage_m * np.exp(-day / 10.0)
        )
        np.testing.assert_allclose(
            karst.storage_m + cumulative_discharge_m, initial_storage_m
        )


def test_karst_preserves_loaded_storage(karst: Karst) -> None:
    """Reuse checkpoint storage when initializing outside spinup.

    Args:
        karst: Isolated karst module.
    """
    karst.storage_m[:] = [0.1, 0.2]
    karst.model.in_spinup = False
    restored: Karst = Karst(karst.model, karst.hydrology)
    assert restored.storage_m is karst.storage_m
    np.testing.assert_array_equal(restored.storage_m, [0.1, 0.2])


@pytest.mark.parametrize(
    "settings",
    [None, {}, {"epikarst_release_time_days": 20.0}],
)
def test_karst_requires_config(karst: Karst, settings: dict[str, float] | None) -> None:
    """Require explicit karst settings when calculating recharge.

    Args:
        karst: Isolated karst module.
        settings: Incomplete settings, or None to omit the section.
    """
    karst.model.config = {"hydrology": {}}
    if settings is not None:
        karst.model.config["hydrology"]["karst"] = settings
    initialized: Karst = Karst(karst.model, karst.hydrology)
    with pytest.raises(KeyError):
        initialized.step(
            np.zeros((1, 6), dtype=np.float32),
            np.zeros((1, 6), dtype=np.float32),
            np.zeros(6, dtype=np.float32),
        )


@pytest.mark.parametrize(
    "settings",
    [
        {"capture_fraction": 1.1},
        {"epikarst_release_time_days": 0.0},
        {"conduit_spacing_m": 0.0},
    ],
)
def test_karst_rejects_invalid_config(karst: Karst, settings: dict[str, float]) -> None:
    """Reject invalid karst settings through the configuration schema.

    Args:
        karst: Isolated karst module.
        settings: Invalid capture fraction (dimensionless) or release time (days).
    """
    complete_settings: dict[str, float] = {
        "capture_fraction": 1.0,
        "conduit_spacing_m": 500.0,
        "epikarst_release_time_days": 10.0,
        **settings,
    }
    with pytest.raises(ValueError):
        KarstConfig.model_validate(complete_settings)


def test_karst_runoff_capture_ceiling(karst: Karst) -> None:
    """Cap daily captured runoff and interflow at MAX_RUNOFF_CAPTURE_M_PER_DAY.

    Args:
        karst: Isolated karst module.
    """
    karst.karst_fraction[:] = [1.0, 1.0]
    karst.storage_m[:] = [0.0, 0.0]
    karst.model.config["hydrology"]["karst"]["capture_fraction"] = 1.0

    # Total inflow 24 * 0.002 = 0.048 m (48 mm), exceeding the 0.025 m (25 mm) ceiling.
    runoff_m: np.ndarray = np.full((24, 6), 0.002, dtype=np.float32)
    interflow_m: np.ndarray = np.zeros((24, 6), dtype=np.float32)
    runoff_before_m: np.ndarray = runoff_m.sum(axis=0)
    karst.step(runoff_m, interflow_m, np.zeros(6, dtype=np.float32))
    captured_m: np.ndarray = runoff_before_m - runoff_m.sum(axis=0)

    # Eligible HRUs (0, 1, 2, 3) must be capped at exactly 0.025 m.
    # Ineligible HRUs (4: sealed, 5: open water) must capture 0.
    expected_capture: np.ndarray = np.array(
        [0.025, 0.025, 0.025, 0.025, 0.0, 0.0], dtype=np.float32
    )
    np.testing.assert_allclose(captured_m, expected_capture, rtol=1e-5, atol=1e-9)

    # Remaining runoff: 0.048 - 0.025 = 0.023 m per eligible HRU, evenly across 24 hours.
    np.testing.assert_allclose(
        runoff_m[:, :4],
        np.full((24, 4), 0.023 / 24.0, dtype=np.float32),
        rtol=1e-6,
    )
    # Ineligible HRUs retain all 0.048 m.
    np.testing.assert_allclose(
        runoff_m[:, 4:], np.full((24, 2), 0.002, dtype=np.float32), rtol=1e-6
    )


def test_epikarst_passes_soil_drainage_to_the_conduits(karst: Karst) -> None:
    """Soil drainage of the karst part enters the epikarst and drains to the conduits.

    Only what the epikarst cannot hold overflows into the rock matrix; all water is
    conserved.

    Args:
        karst: Isolated karst module.
    """
    karst.karst_fraction[:] = [1.0, 0.5]
    karst.model.config["hydrology"]["karst"]["capture_fraction"] = 0.0
    karst.__dict__["epikarst_capacity_m"] = np.array([10.0, 0.001])
    soil_m: np.ndarray = np.full(6, 0.01, dtype=np.float32)
    zeros: np.ndarray = np.zeros((24, 6), dtype=np.float32)
    discharge_m, matrix_recharge_m = karst.step(zeros, zeros.copy(), soil_m)
    # karst part captured (sealed and open water, HRUs 4 and 5, keep their drainage)
    np.testing.assert_allclose(soil_m, [0.0, 0.0, 0.0, 0.005, 0.01, 0.01], rtol=1e-6)
    inflow_m = np.array([0.01, 0.005 / 3])
    # cell 0: large epikarst, no overflow; cell 1: overflow above 1 mm
    assert matrix_recharge_m[0] < 1e-12 and matrix_recharge_m[1] > 0.0
    np.testing.assert_allclose(karst.epikarst_storage_m[1], 0.001)
    np.testing.assert_allclose(
        discharge_m + matrix_recharge_m + karst.epikarst_storage_m, inflow_m, rtol=1e-6
    )
    # release time 10 days: about 5 % of a day's inflow leaves the same day
    np.testing.assert_allclose(
        discharge_m[0], 0.01 * (1 - 10.0 * -np.expm1(-0.1)), rtol=1e-6
    )


def test_epikarst_splits_between_shafts_and_leakage(karst: Karst) -> None:
    """The epikarst drains to the conduits and leaks into the matrix in proportion to the rates.

    Args:
        karst: Isolated karst module.
    """
    karst.karst_fraction[:] = [1.0, 1.0]
    karst.model.config["hydrology"]["karst"]["capture_fraction"] = 0.0
    # cell 0: leakage as fast as the shafts (10 d); cell 1: four times faster
    karst.__dict__["epikarst_leakage_time_days"] = np.array([10.0, 2.5])
    karst.epikarst_storage_m[:] = [0.1, 0.1]
    zeros: np.ndarray = np.zeros((24, 6), dtype=np.float32)
    discharge_m, matrix_recharge_m = karst.step(
        zeros, zeros.copy(), np.zeros(6, dtype=np.float32)
    )
    # equal rates: equal shares; leakage 4x faster: 4x more to the matrix
    np.testing.assert_allclose(discharge_m[0], matrix_recharge_m[0], rtol=1e-9)
    np.testing.assert_allclose(4.0 * discharge_m[1], matrix_recharge_m[1], rtol=1e-9)
    # exponential decay with the summed rate, and water conserved
    np.testing.assert_allclose(karst.epikarst_storage_m[0], 0.1 * np.exp(-0.2))
    np.testing.assert_allclose(
        discharge_m + matrix_recharge_m + karst.epikarst_storage_m, [0.1, 0.1]
    )


def test_epikarst_rock_store_constants_are_physical() -> None:
    """The fissured rock top holds a few decimetres of drainable water (Williams, 2008)."""
    from geb.hydrology.karst import (
        EPIKARST_ROCK_DRAINABLE_POROSITY,
        EPIKARST_ROCK_THICKNESS_M,
    )

    capacity = float(EPIKARST_ROCK_DRAINABLE_POROSITY * EPIKARST_ROCK_THICKNESS_M)
    assert 3.0 <= float(EPIKARST_ROCK_THICKNESS_M) <= 10.0
    assert 0.1 <= capacity <= 1.0


def test_epikarst_capacity_scales_with_the_karst_fraction(karst: Karst) -> None:
    """Only the karst part of a cell holds an epikarst; its leakage time does not depend on it.

    Both terms of the capacity, the weathered material above the bedrock and the
    fissured rock top, are weighted by the karst fraction. The leakage time is the
    capacity per unit karst area over the rock conductivity.

    Args:
        karst: Isolated karst module.
    """
    del karst.__dict__["epikarst_capacity_m"]
    del karst.__dict__["epikarst_leakage_time_days"]
    karst.karst_fraction[:] = [1.0, 0.4]
    n_hru: int = 6
    # soil column 2.5 m, of which the weathered-rock layer (index 6) is 0.5 m with a
    # drainable porosity of 0.1
    layer_height_m = np.tile(
        np.array([0.05, 0.1, 0.15, 0.3, 0.4, 1.0, 0.5], dtype=np.float32), (n_hru, 1)
    )
    karst.hydrology.HRU.var.soil_layer_height_m = layer_height_m
    karst.hydrology.HRU.var.water_content_saturated_m = 0.4 * layer_height_m
    karst.hydrology.HRU.var.water_content_field_capacity_m = 0.3 * layer_height_m
    # depth to bedrock 4.5 m: 2 m of weathered material below the soil column
    hydrology_mock: MagicMock = cast(MagicMock, karst.hydrology)
    hydrology_mock.landsurface.depth_to_bedrock_m = np.full(
        n_hru, 4.5, dtype=np.float32
    )
    hydrology_mock.groundwater.hydraulic_conductivity_m_per_day = np.full(
        (1, 2), 0.045, dtype=np.float32
    )
    per_karst_area_m: float = 0.1 * 2.0 + 0.05 * 5.0
    np.testing.assert_allclose(
        karst.epikarst_capacity_per_karst_area_m, per_karst_area_m, rtol=1e-6
    )
    np.testing.assert_allclose(
        karst.epikarst_capacity_m,
        [per_karst_area_m, 0.4 * per_karst_area_m],
        rtol=1e-6,
    )
    np.testing.assert_allclose(
        karst.epikarst_leakage_time_days, per_karst_area_m / 0.045, rtol=1e-6
    )


def test_epikarst_capacity_per_karst_area_without_weathered_material() -> None:
    """Where the rock lies within the soil column only the fissured rock top holds water."""
    from geb.hydrology.karst import get_epikarst_capacity_per_karst_area_m

    capacity_m = get_epikarst_capacity_per_karst_area_m(
        drainable_porosity=np.array([0.1, 0.1], dtype=np.float32),
        depth_to_bedrock_m=np.array([1.0, 3.0], dtype=np.float32),
        soil_column_thickness_m=np.array([2.5, 2.5], dtype=np.float32),
    )
    np.testing.assert_allclose(capacity_m, [0.25, 0.25 + 0.05], rtol=1e-6)


def test_karst_rejects_fraction_outside_unit_interval(karst: Karst) -> None:
    """A karst fraction outside [0, 1] is an input error, not something to clip.

    Args:
        karst: Isolated karst module.
    """
    cast(MagicMock, karst.hydrology).grid.load2d.return_value = np.array(
        [0.5, 1.2], dtype=np.float32
    )
    with pytest.raises(AssertionError):
        Karst(karst.model, karst.hydrology)


def test_karst_conduit_release_time_per_cell(karst: Karst) -> None:
    """A longer flow path to the spring releases the conduit water more slowly.

    Each cell drains as a linear store with its own release time, and water is
    conserved over a storm and the following dry days.

    Args:
        karst: Isolated karst module.
    """
    from geb.hydrology.karst import (
        KARST_CONDUIT_VELOCITY_M_PER_DAY,
        get_conduit_release_time_days,
    )

    # flow paths of 1.7 km and 17 km: release times of 1 and 10 days
    flow_length_m: np.ndarray = np.array([1700.0, 17000.0])
    release_time_days: np.ndarray = get_conduit_release_time_days(flow_length_m)
    np.testing.assert_allclose(
        release_time_days, flow_length_m / KARST_CONDUIT_VELOCITY_M_PER_DAY
    )
    np.testing.assert_allclose(release_time_days, [1.0, 10.0])
    karst.__dict__["conduit_release_time_days"] = release_time_days
    karst.karst_fraction[:] = [1.0, 1.0]
    karst.storage_m[:] = 0.0
    total_discharge_m: np.ndarray = np.zeros(2)
    first_day_discharge_m: np.ndarray | None = None
    total_inflow_m: np.ndarray = np.zeros(2)
    for day in range(20):
        runoff_m: np.ndarray = np.full(
            (24, 6), 0.0005 if day == 0 else 0.0, dtype=np.float32
        )
        runoff_before_m: np.ndarray = runoff_m.sum(axis=0)
        discharge_m, _ = karst.step(
            runoff_m, np.zeros((24, 6), dtype=np.float32), np.zeros(6, dtype=np.float32)
        )
        # the captured water is what the runoff lost
        captured_m: np.ndarray = runoff_before_m - runoff_m.sum(axis=0)
        total_inflow_m += captured_m.reshape(2, 3).mean(axis=1)
        total_discharge_m += discharge_m
        if first_day_discharge_m is None:
            first_day_discharge_m = discharge_m.copy()
        # mass balance of the conduit store
        np.testing.assert_allclose(
            total_discharge_m + karst.storage_m, total_inflow_m, rtol=1e-9
        )
    assert first_day_discharge_m is not None
    # per unit inflow (cell 1 also holds sealed land and open water, which capture
    # nothing), the longer path releases less on the first day and keeps more in the
    # conduits after 20 days
    first_day_share: np.ndarray = first_day_discharge_m / total_inflow_m
    remaining_share: np.ndarray = karst.storage_m / total_inflow_m
    assert first_day_share[0] > first_day_share[1]
    assert remaining_share[0] < remaining_share[1]
    # analytical store after 19 dry days following the storm day
    for cell, k_days in enumerate([1.0, 10.0]):
        storage_after_storm_m = k_days * total_inflow_m[cell] * -np.expm1(-1.0 / k_days)
        np.testing.assert_allclose(
            karst.storage_m[cell],
            storage_after_storm_m * np.exp(-19.0 / k_days),
            rtol=1e-6,
        )


@pytest.mark.parametrize("flow_length_m", [0.0, -1.0, np.nan, np.inf])
def test_conduit_release_time_rejects_invalid_flow_length(flow_length_m: float) -> None:
    """A conduit flow length that is not positive and finite is an input error.

    Args:
        flow_length_m: Invalid flow length (m).
    """
    from geb.hydrology.karst import get_conduit_release_time_days

    with pytest.raises(ValueError):
        get_conduit_release_time_days(np.array([1000.0, flow_length_m]))


def _conduit_flow_length_m(
    ldd: np.ndarray, is_outlet: np.ndarray, transform: Affine
) -> np.ndarray:
    """Conduit flow length on a test grid.

    Args:
        ldd: Local drain directions, 255 outside the domain.
        is_outlet: True for the outlet cells.
        transform: Affine transform of the grid.

    Returns:
        Flow length (m), NaN outside the domain.
    """
    from geb.hydrology.karst import get_conduit_flow_length_m
    from geb.hydrology.routing import create_river_network
    from geb.workflows.raster import calculate_height_m, calculate_width_m

    mask = ldd != 255
    cell_area_m2 = calculate_width_m(transform, *ldd.shape) * calculate_height_m(
        transform, *ldd.shape
    )
    length_m = np.full(ldd.shape, np.nan)
    length_m[mask] = get_conduit_flow_length_m(
        create_river_network(ldd, mask, transform), is_outlet, cell_area_m2[mask]
    )
    return length_m


def test_conduit_flow_length_to_outlets() -> None:
    """Flow length along the ldd to the nearest outlet, plus half a cell.

    Row 0 drains east into an outlet in column 3, row 1 north-east (diagonal steps).
    Row 2 drains east into a pit, which ends the path.
    """
    from geb.workflows.raster import calculate_height_m, calculate_width_m

    # 0.01 degree cells near 50 N
    transform = Affine(0.01, 0.0, 5.0, 0.0, -0.01, 50.03)
    ldd = np.array(
        [[6, 6, 6, 2, 255], [9, 9, 9, 2, 255], [6, 6, 6, 5, 255]], dtype=np.uint8
    )
    is_outlet = np.zeros(ldd.shape, dtype=bool)
    is_outlet[0:2, 3] = True
    length_m = _conduit_flow_length_m(ldd, is_outlet, transform)
    width_m = calculate_width_m(transform, 3, 5)
    height_m = calculate_height_m(transform, 3, 5)
    half_cell_m = 0.5 * np.sqrt(width_m * height_m)
    assert np.isnan(length_m[:, 4]).all()
    np.testing.assert_allclose(length_m[0:2, 3], half_cell_m[0:2, 3], rtol=1e-6)
    np.testing.assert_allclose(length_m[2, 3], half_cell_m[2, 3], rtol=1e-6)
    # pyflwdir measures geodesic distances: within 0.5 % of the cell sizes
    np.testing.assert_allclose(
        length_m[0, 0], 3 * width_m[0, 0] + half_cell_m[0, 0], rtol=5e-3
    )
    np.testing.assert_allclose(
        length_m[1, 2],
        np.hypot(width_m[1, 2], height_m[1, 2]) + half_cell_m[1, 2],
        rtol=5e-3,
    )
    np.testing.assert_allclose(
        length_m[2, 0], 3 * width_m[2, 0] + half_cell_m[2, 0], rtol=5e-3
    )


def test_conduit_flow_length_crosses_cells_that_are_not_outlets() -> None:
    """Only outlet cells end the path; without outlets it ends at the domain edge."""
    from geb.workflows.raster import calculate_height_m, calculate_width_m

    transform = Affine(0.01, 0.0, 5.0, 0.0, -0.01, 50.01)
    ldd = np.full((1, 5), 6, dtype=np.uint8)
    width_m = float(calculate_width_m(transform, 1, 5)[0, 0])
    half_cell_m = 0.5 * np.sqrt(
        width_m * float(calculate_height_m(transform, 1, 5)[0, 0])
    )
    for outlet_columns, expected_steps in [
        ([3], [3, 2, 1, 0, 0]),
        ([1, 3], [1, 0, 1, 0, 0]),
        ([], [4, 3, 2, 1, 0]),
    ]:
        is_outlet = np.zeros((1, 5), dtype=bool)
        is_outlet[0, outlet_columns] = True
        np.testing.assert_allclose(
            _conduit_flow_length_m(ldd, is_outlet, transform)[0],
            np.array(expected_steps) * width_m + half_cell_m,
            rtol=5e-3,
        )
