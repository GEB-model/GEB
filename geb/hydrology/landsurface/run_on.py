"""Run-on: surface runoff of the land units higher up a hillslope onto those below."""

import numpy as np
import numpy.typing as npt
from numba import njit, prange

from geb.geb_types import (
    ArrayFloat32,
    ArrayInt32,
    ArrayInt64,
    TwoDArrayFloat32,
)
from geb.numba_config import NUMBA_CACHE
from geb.workflows.numba_stack_array import stack_empty

# Run-on does not spread as a sheet over the land below: it flows in rills, tracks and
# furrows that wet only part of it. Flow paths lie about 1 m apart, and a path is
# w = 1.13 Q^0.303 wide (w in m, Q in m3/s), both from rills measured on 11 bare
# cropland soils (Gilley et al., 1990: mean rill density 1.0 rills/m, Table 4; width
# fit for all soils, Table 5, Q = 2e-5 to 1.8e-3 m3/s). The wetted share therefore
# grows with the discharge, but more slowly than the discharge:
# the run-on that can soak in (wetted share x infiltration capacity) is a smaller part
# of large run-on volumes.
RUN_ON_FLOW_PATH_SPACING_M: float = 1.0
RUN_ON_FLOW_PATH_WIDTH_COEFFICIENT: float = 1.13
RUN_ON_FLOW_PATH_WIDTH_EXPONENT: float = 0.303


@njit(cache=NUMBA_CACHE)
def get_run_on_wetted_fraction(
    volume_m3: float,
    cell_area_m2: float,
    hillslope_length_m: float,
) -> float:
    """Share of the lower zone that the run-on of one hour wets.

    The run-on crosses the zone boundary along a contour of length A / L per cell (cell
    area over hillslope length, the length of the streams and of the zone boundaries
    parallel to them). Per unit contour it carries q = V / (3600 A / L) (m2/s), and
    per flow path, RUN_ON_FLOW_PATH_SPACING_M apart, Q = q x spacing (m3/s). A path is
    w = 1.13 Q^0.303 wide, so the wetted share is w / spacing, at most 1.

    Args:
        volume_m3: Run-on volume of the cell in one hour (m3).
        cell_area_m2: Area of the cell (m2).
        hillslope_length_m: Hillslope length of the cell (m).

    Returns:
        Wetted share of the receiving zone (0-1), 0 where there is no run-on.
    """
    contour_length_m = cell_area_m2 / hillslope_length_m
    discharge_per_path_m3_s = (
        volume_m3 / 3600.0 / contour_length_m * RUN_ON_FLOW_PATH_SPACING_M
    )
    width_m = RUN_ON_FLOW_PATH_WIDTH_COEFFICIENT * np.power(
        discharge_per_path_m3_s, RUN_ON_FLOW_PATH_WIDTH_EXPONENT
    )
    wetted_fraction = width_m / RUN_ON_FLOW_PATH_SPACING_M
    # as np.minimum: NaN stays NaN
    return 1.0 if wetted_fraction > 1.0 else wetted_fraction


def get_cell_land_unit_offsets(HRU_to_grid: ArrayInt32, n_grid: int) -> ArrayInt64:
    """First land unit of every grid cell, for land units sorted by grid cell.

    Args:
        HRU_to_grid: Grid cell of each land unit, sorted (non-decreasing).
        n_grid: Number of grid cells.

    Returns:
        Offsets (n_grid + 1): the land units of cell c are offsets[c] to offsets[c + 1].

    Raises:
        ValueError: If the land units are not sorted by grid cell.
    """
    if HRU_to_grid.size > 1 and (np.diff(HRU_to_grid) < 0).any():
        raise ValueError(
            "Run-on needs the land units sorted by grid cell (HRU_to_grid non-decreasing)"
        )
    return np.searchsorted(HRU_to_grid, np.arange(n_grid + 1)).astype(np.int64)


@njit(parallel=True, cache=NUMBA_CACHE)
def pass_run_on_to_lower_zone(
    source_zone: int,
    runoff_m: TwoDArrayFloat32,
    zone: ArrayInt32,
    cell_offsets: ArrayInt64,
    area_m2: ArrayFloat32,
    hillslope_length_m: npt.NDArray[np.float64],
    infiltration_capacity_m_per_hour: ArrayFloat32,
    run_on_m: TwoDArrayFloat32,
    run_on_passing_through_m: TwoDArrayFloat32,
    runoff_to_lower_zone_m: TwoDArrayFloat32,
) -> None:
    """Pass the surface runoff of a hillslope zone on to the next lower zone of each cell.

    First, the run-on that passed through the source zone (received from higher up in
    the same hour) leaves it as runoff. Then the hourly runoff volume of the source land
    units of each cell goes to the land units of the cell's next lower zone present, in
    proportion to their area, as a depth. It flows in paths that wet only a share of
    that land (get_run_on_wetted_fraction), so at most that share times the infiltration
    capacity infiltrates; the rest passes through the zone in the same hour. Source land
    units in cells without a lower zone keep their runoff. Cells are independent, so
    they run in parallel; within a cell the sums run in land unit order.

    Args:
        source_zone: The zone just computed (0 at the stream).
        runoff_m: Surface runoff per land unit and hour (m), shape (HRU, 24); the
            run-on passing through the source zone is added to it.
        zone: Elevation zone of each land unit (0 at the stream).
        cell_offsets: Land units of each cell (get_cell_land_unit_offsets).
        area_m2: Area of each land unit (m2).
        hillslope_length_m: Hillslope length of each grid cell (m).
        infiltration_capacity_m_per_hour: Infiltration capacity of each land unit in an
            hour (m): saturated conductivity of the top layer plus the macropores.
        run_on_m: Run-on that reaches the soil per land unit and hour (m); added to.
        run_on_passing_through_m: Run-on that passes through per land unit and hour
            (m); added to.
        runoff_to_lower_zone_m: Runoff that goes to a lower zone per land unit and hour
            (m); added to.
    """
    n_hours = runoff_m.shape[1]
    for cell in prange(cell_offsets.size - 1):
        start = cell_offsets[cell]
        end = cell_offsets[cell + 1]
        has_zone_0 = False
        has_zone_1 = False
        for i in range(start, end):
            if zone[i] == source_zone:
                for hour in range(n_hours):
                    runoff_m[i, hour] += run_on_passing_through_m[i, hour]
            elif zone[i] == 0:
                has_zone_0 = True
            elif zone[i] == 1:
                has_zone_1 = True
        lower_zone = -1
        if source_zone == 2 and has_zone_1:
            lower_zone = 1
        elif source_zone >= 1 and has_zone_0:
            lower_zone = 0
        if lower_zone < 0:
            continue

        volume_m3 = stack_empty(24, np.float64)
        for hour in range(n_hours):
            volume_m3[hour] = 0.0
        cell_area_m2 = 0.0
        receiving_area_m2 = 0.0
        for i in range(start, end):
            area = np.float64(area_m2[i])
            cell_area_m2 += area
            if zone[i] == source_zone:
                for hour in range(n_hours):
                    volume_m3[hour] += np.float64(runoff_m[i, hour]) * area
                    runoff_to_lower_zone_m[i, hour] += runoff_m[i, hour]
            elif zone[i] == lower_zone:
                receiving_area_m2 += area

        for hour in range(n_hours):
            if receiving_area_m2 > 0.0:
                run_on_depth_m = volume_m3[hour] / receiving_area_m2
            else:
                run_on_depth_m = 0.0
            wetted_fraction = get_run_on_wetted_fraction(
                volume_m3[hour], cell_area_m2, hillslope_length_m[cell]
            )
            for i in range(start, end):
                if zone[i] != lower_zone:
                    continue
                infiltration_limit_m = wetted_fraction * np.float64(
                    infiltration_capacity_m_per_hour[i]
                )
                # as np.minimum: NaN stays NaN
                if np.isnan(run_on_depth_m) or run_on_depth_m < infiltration_limit_m:
                    infiltrating_m = run_on_depth_m
                else:
                    infiltrating_m = infiltration_limit_m
                run_on_m[i, hour] += np.float32(infiltrating_m)
                run_on_passing_through_m[i, hour] += np.float32(
                    run_on_depth_m - infiltrating_m
                )
