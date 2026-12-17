"""Workflow to detect outflow points in flood masks."""

import geopandas as gpd
import numpy as np
import shapely

from geb.geb_types import TwoDArray, TwoDArrayBool, TwoDArrayInt64


def trace_border_4_connectivity(
    mask: TwoDArrayBool,
    row: int,
    col: int,
    n_cells: int,
    counter_clockwise: bool = False,
) -> TwoDArrayInt64:
    """
    Traces the boundary N steps in the specified direction using 4-connectivity.

    This uses the Moore-Neighbor Tracing algorithm specialized for 4-connectivity,
    allowing only North, East, South, and West movements.

    Args:
        mask: 2D boolean array (True is inside).
        row: Row coordinate of the start point.
        col: Column coordinate of the start point.
        n_cells: Number of steps to trace.
        counter_clockwise: If True, traces counter-clockwise. Defaults to False.

    Returns:
        An array of (r, c) coordinates forming the traced path,
                    starting from the start_point.
    """
    rows, cols = mask.shape

    # Moore Neighborhood offsets (4-connectivity)
    if counter_clockwise:
        # Starting from North, Counter-Clockwise: (N, W, S, E)
        neighbors = np.array([(-1, 0), (0, -1), (1, 0), (0, 1)])
    else:
        # Starting from North, Clockwise: (N, E, S, W)
        neighbors = np.array([(-1, 0), (0, 1), (1, 0), (0, -1)])

    path = [(row, col)]

    # Find the initial 'backtrack' direction (the first adjacent False pixel)
    # The search will start immediately clockwise from this background direction.
    backtrack_idx = -1
    for i in range(4):
        dr, dc = neighbors[i]
        nr, nc = row + dr, col + dc

        # Check boundary and mask value (False means background/out-of-bounds)
        if not (0 <= nr < rows and 0 <= nc < cols) or not mask[nr, nc]:
            backtrack_idx = i
            break

    if backtrack_idx == -1:
        # Start point is fully surrounded by True, not a border point
        return np.array(path)

    # Tracing Loop
    curr_r, curr_c = row, col

    for step in range(n_cells):
        found_next = False

        # Start searching from the position immediately after the backtrack pixel (to hug the wall)
        for k in range(4):
            # idx is the index of the current neighbor being checked
            idx = (backtrack_idx + 1 + k) % 4

            dr, dc = neighbors[idx]
            nr, nc = curr_r + dr, curr_c + dc

            # Check if the potential next cell is valid (on map AND True in mask)
            if 0 <= nr < rows and 0 <= nc < cols and mask[nr, nc]:
                # Found the next boundary pixel!

                # Update current position and path
                curr_r, curr_c = nr, nc
                path.append((nr, nc))

                # Update the backtrack reference for the next iteration:
                # The new backtrack index is 180 degrees opposite of the move just made.
                backtrack_idx = (idx + 2) % 4

                found_next = True
                break

        if not found_next:
            # Reached a dead end
            break

    # Convert the final list of tuples to a NumPy array for clean output
    return np.array(path)


def create_outflow_in_mask(
    mask: TwoDArrayBool, row: int, col: int, width_cells: int
) -> TwoDArrayBool:
    """Create the outflow in the binary mask.

    The outflow is centered on the specified cell and extends
    outward along the border of the flood mask.

    Args:
        mask: 2D boolean array where True indicates presence of water.
        row: Row index of the cell to check for outflow.
        col: Column index of the cell to check for outflow.
        width_cells: Width of the outflow in number of cells.
            Must be an odd positive integer.

    Returns:
        A 2D boolean array indicating outflow points.

    Raises:
        ValueError: If width_cells is not an odd positive integer.
        ValueError: If the specified cell is not part of the flood mask.
        ValueError: If the specified cell is not part of the border of the flood mask.
    """
    if width_cells % 2 == 0 or width_cells < 1:
        raise ValueError("width_cells must be an odd positive integer.")

    if not mask[row, col]:
        raise ValueError("The specified cell is not part of the flood mask.")

    # Check if the cell is on the border of the flood mask
    rows, cols = mask.shape
    is_border = False
    for dr, dc in [
        (-1, 0),
        (1, 0),
        (0, -1),
        (0, 1),
        (-1, -1),
        (-1, 1),
        (1, -1),
        (1, 1),
    ]:
        nr, nc = row + dr, col + dc
        if not (0 <= nr < rows and 0 <= nc < cols) or not mask[nr, nc]:
            is_border = True
            break

    if not is_border:
        raise ValueError("The specified cell is not on the border of the flood mask.")

    outflows = np.zeros_like(mask, dtype=bool)
    if width_cells == 1:
        # Single cell width, outflow is just the cell itself
        outflows[row, col] = True
    else:
        steps = (width_cells - 1) // 2
        # Trace in both directions
        contour_cw = trace_border_4_connectivity(
            mask, row, col, steps, counter_clockwise=False
        )
        contour_ccw = trace_border_4_connectivity(
            mask, row, col, steps, counter_clockwise=True
        )
        for contour_row, contour_col in contour_cw:
            outflows[contour_row, contour_col] = True
        for contour_row, contour_col in contour_ccw:
            outflows[contour_row, contour_col] = True

    return outflows


def find_domain_edge_cells(
    mask: TwoDArray,
    in_domain: TwoDArrayBool,
    can_be_edge: TwoDArrayBool,
) -> TwoDArrayBool:
    """Find the active cells on the outer edge of the model domain.

    A cell is on the outer edge of the domain when it is an active cell (mask 1)
    that shares a cell face (4-connectivity) with a cell outside the domain, or
    with the edge of the grid. A cell outside the domain is an inactive cell
    (mask 0) that is not part of the domain. Inactive cells inside the domain
    (e.g., hills that are not part of the flood plain) do not make a cell an
    edge cell, and neither do active cells outside the domain (e.g., the
    outflow boundary that extends beyond the domain).

    Args:
        mask: SFINCS mask (0: inactive, 1: active, 2 and higher: boundary cells).
        in_domain: True for cells inside the model domain.
        can_be_edge: True for cells that may become edge cells, e.g., the cells of
            the subbasins whose border with the outside world is open.

    Returns:
        True for the active cells inside the domain that are on its outer edge and
            may be edge cells.

    Raises:
        ValueError: If the shapes of mask, in_domain and can_be_edge differ.
    """
    if mask.shape != in_domain.shape or mask.shape != can_be_edge.shape:
        raise ValueError(
            "mask, in_domain and can_be_edge must have the same shape, got "
            f"{mask.shape}, {in_domain.shape} and {can_be_edge.shape}."
        )
    is_outside_domain: TwoDArrayBool = (mask == 0) & ~in_domain
    # cells beyond the edge of the grid are outside the domain
    padded: TwoDArrayBool = np.pad(is_outside_domain, 1, constant_values=True)
    has_outside_neighbour: TwoDArrayBool = (
        padded[:-2, 1:-1]  # north
        | padded[2:, 1:-1]  # south
        | padded[1:-1, :-2]  # west
        | padded[1:-1, 2:]  # east
    )
    return (mask == 1) & in_domain & can_be_edge & has_outside_neighbour


def get_river_surface_elevation(
    profiles: gpd.GeoDataFrame, river_id: int, location: shapely.Point
) -> float | None:
    """Get the water surface elevation of a river at the profile point nearest to a location.

    Args:
        profiles: Points along the rivers with columns 'river_id' and
            'water_surface_elevation_m' (meters), in a projected CRS.
        river_id: ID of the river.
        location: The location, in the CRS of the profiles.

    Returns:
        The water surface elevation (meters), or None if the river has no profile
            points with a valid water surface elevation.
    """
    points: gpd.GeoDataFrame = profiles[
        (profiles["river_id"] == river_id)
        & profiles["water_surface_elevation_m"].notna()
    ]
    if points.empty:
        return None
    nearest: int = int(np.argmin(points.distance(location).to_numpy()))
    return float(points["water_surface_elevation_m"].iloc[nearest])


def select_river_exit_point(
    river: shapely.LineString,
    area: shapely.Polygon | shapely.MultiPolygon,
    minimum_length_inside: float,
) -> shapely.Point | None:
    """Select the point where a river leaves an area for the last time.

    A river can touch the area again after it has left it, for example at the corner
    of a grid cell. It is not inside the area there, so such a point is not an exit.

    Args:
        river: The river, oriented in the flow direction, which ends outside the area.
        area: The area, in the CRS of the river.
        minimum_length_inside: Minimum length of a part of the river inside the area
            (units of the CRS). Shorter parts only touch the area and are ignored.

    Returns:
        The downstream end of the last part of the river inside the area, or None if
            the river does not cross the area.
    """
    inside: list[shapely.LineString] = [
        part
        for part in shapely.get_parts(river.intersection(area))
        if isinstance(part, shapely.LineString) and part.length >= minimum_length_inside
    ]
    if not inside:
        return None
    ends: list[shapely.Point] = [
        shapely.Point(coordinate)
        for part in inside
        for coordinate in (part.coords[0], part.coords[-1])
    ]
    return max(ends, key=lambda end: shapely.line_locate_point(river, end))


def select_outflow_boundary_width(
    outflow_cell_elevation_m: float,
    width_m: float,
    lowland_width_m: float,
    lowland_maximum_elevation_m: float,
) -> float:
    """Select the width of a river outflow boundary from the elevation at the outflow.

    In low, flat areas (e.g., near the coast) the water spreads out over a wide area,
    so that the outflow boundary must be wider than in the valleys further inland.

    Args:
        outflow_cell_elevation_m: Elevation of the grid cell of the outflow point
            (meters above sea level). NaN if unknown.
        width_m: The default width of the outflow boundary (meters).
        lowland_width_m: The width of the outflow boundary in low areas (meters).
        lowland_maximum_elevation_m: The maximum elevation of the outflow cell for the
            lowland width (meters above sea level).

    Returns:
        The width of the outflow boundary (meters): the lowland width when the outflow
            cell is at most lowland_maximum_elevation_m high, the default width otherwise
            (also when the elevation is unknown).

    Raises:
        ValueError: If a width is not positive.
    """
    if width_m <= 0 or lowland_width_m <= 0:
        raise ValueError(
            f"Outflow boundary widths must be positive, got {width_m} and {lowland_width_m}."
        )
    if np.isfinite(outflow_cell_elevation_m) and (
        outflow_cell_elevation_m <= lowland_maximum_elevation_m
    ):
        return lowland_width_m
    return width_m
