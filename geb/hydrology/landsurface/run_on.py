"""Run-on: surface runoff of the land units higher up a hillslope onto those below."""

import numpy as np
import numpy.typing as npt

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayInt32,
    TwoDArrayFloat32,
)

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


def get_run_on_wetted_fraction(
    volume_m3: npt.NDArray[np.float64],
    cell_area_m2: npt.NDArray[np.float64],
    hillslope_length_m: npt.NDArray[np.float64],
) -> npt.NDArray[np.float64]:
    """Share of the lower zone that the run-on of one hour wets.

    The run-on crosses the zone boundary along a contour of length A / L per cell (cell
    area over hillslope length, the length of the streams and of the zone boundaries
    parallel to them). Per unit contour it carries q = V / (3600 A / L) (m2/s), and
    per flow path, RUN_ON_FLOW_PATH_SPACING_M apart, Q = q x spacing (m3/s). A path is
    w = 1.13 Q^0.303 wide, so the wetted share is w / spacing, at most 1.

    Args:
        volume_m3: Run-on volume per cell in one hour (m3), any shape.
        cell_area_m2: Area of the cell (m2), broadcastable to volume_m3.
        hillslope_length_m: Hillslope length of the cell (m), broadcastable.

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
    return np.minimum(width_m / RUN_ON_FLOW_PATH_SPACING_M, 1.0)


def get_run_on_m(
    runoff_m: TwoDArrayFloat32,
    source_HRU: ArrayBool,
    zone: ArrayInt32,
    lower_zone_of_cell: ArrayInt32,
    HRU_to_grid: ArrayInt32,
    area_m2: ArrayFloat32,
    hillslope_length_m: npt.NDArray[np.float64],
    infiltration_capacity_m_per_hour: ArrayFloat32,
) -> tuple[TwoDArrayFloat32, TwoDArrayFloat32, TwoDArrayFloat32]:
    """Surface runoff of a hillslope zone that runs on to the next lower zone of its cell.

    The hourly runoff volume of the source land units of each grid cell goes to the
    land units of the cell's next lower zone (lower_zone_of_cell), in proportion to
    their area, as a depth. It flows in paths that wet only a share of that land
    (get_run_on_wetted_fraction), so at most that share times the infiltration capacity
    infiltrates; the rest passes through the zone in the same hour. Source land units
    in cells without a lower zone keep their runoff.

    Args:
        runoff_m: Surface runoff per land unit and hour (m), shape (HRU, 24).
        source_HRU: Land units whose runoff runs on (the zone just computed).
        zone: Elevation zone of each land unit (0 at the stream).
        lower_zone_of_cell: Next lower zone present in each grid cell (-1 if none).
        HRU_to_grid: Grid cell of each land unit.
        area_m2: Area of each land unit (m2).
        hillslope_length_m: Hillslope length of each grid cell (m).
        infiltration_capacity_m_per_hour: Infiltration capacity of each land unit in an
            hour (m): saturated conductivity of the top layer plus the macropores.

    Returns:
        Per land unit and hour (m), shape (HRU, 24): the run-on that reaches the soil,
        the run-on that passes through the zone, and the runoff that goes to the lower
        zone.
    """
    n_grid: int = lower_zone_of_cell.size
    run_on_to_soil_m = np.zeros(runoff_m.shape, dtype=np.float32)
    run_on_passing_through_m = np.zeros(runoff_m.shape, dtype=np.float32)
    runoff_to_lower_zone_m = np.zeros(runoff_m.shape, dtype=np.float32)
    has_lower_zone = source_HRU & (lower_zone_of_cell[HRU_to_grid] >= 0)
    if not has_lower_zone.any():
        return run_on_to_soil_m, run_on_passing_through_m, runoff_to_lower_zone_m
    volume_m3 = np.zeros((n_grid, runoff_m.shape[1]), dtype=np.float64)
    np.add.at(
        volume_m3,
        HRU_to_grid[has_lower_zone],
        runoff_m[has_lower_zone].astype(np.float64)
        * area_m2[has_lower_zone, np.newaxis].astype(np.float64),
    )
    runoff_to_lower_zone_m[has_lower_zone] = runoff_m[has_lower_zone]
    is_receiving = (
        (lower_zone_of_cell[HRU_to_grid] >= 0)
        & (zone == lower_zone_of_cell[HRU_to_grid])
        & ~source_HRU
    )
    receiving_area_m2 = np.bincount(
        HRU_to_grid[is_receiving],
        weights=area_m2[is_receiving].astype(np.float64),
        minlength=n_grid,
    )
    run_on_depth_per_cell_m = np.divide(
        volume_m3,
        receiving_area_m2[:, np.newaxis],
        out=np.zeros_like(volume_m3),
        where=receiving_area_m2[:, np.newaxis] > 0,
    )
    cell_area_m2 = np.bincount(
        HRU_to_grid, weights=area_m2.astype(np.float64), minlength=n_grid
    )
    wetted_fraction = get_run_on_wetted_fraction(
        volume_m3,
        cell_area_m2[:, np.newaxis],
        hillslope_length_m[:, np.newaxis],
    )
    run_on_depth_m = run_on_depth_per_cell_m[HRU_to_grid[is_receiving]]
    infiltration_limit_m = wetted_fraction[
        HRU_to_grid[is_receiving]
    ] * infiltration_capacity_m_per_hour[is_receiving, np.newaxis].astype(np.float64)
    infiltrating_m = np.minimum(run_on_depth_m, infiltration_limit_m)
    run_on_to_soil_m[is_receiving] = infiltrating_m.astype(np.float32)
    run_on_passing_through_m[is_receiving] = (run_on_depth_m - infiltrating_m).astype(
        np.float32
    )
    return run_on_to_soil_m, run_on_passing_through_m, runoff_to_lower_zone_m
