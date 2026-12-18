"""Filling of values along a river network, shared by the build and the river routing."""

from typing import Any

import numpy as np
import numpy.typing as npt
from numba import njit
from pyflwdir import FlwdirRaster

from geb.numba_config import NUMBA_CACHE

# Value of the height above the nearest drain for cells that are not part of the
# flow network (same as pyflwdir).
HAND_NODATA: float = -9999.0


def propagate_downstream(
    data: npt.NDArray,
    idxs_ds: npt.NDArray[np.integer],
    upstream_area: npt.NDArray[np.float32],
    missing_val: Any = -1,
    mask: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray:
    """Propagates values downstream along flow paths ordered from upstream to downstream.

    Args:
        data: Input 1D or 2D array containing values to propagate.
        idxs_ds: 1D or 2D array of downstream linear indices.
        upstream_area: 1D or 2D array of upstream areas used to order traversal.
        missing_val: Sentinel value representing unassigned/missing data (e.g., -1 or np.nan).
        mask: Optional boolean mask restricting propagation cells.

    Returns:
        npt.NDArray with values propagated downstream into missing cells.
    """
    flat_data = data.ravel().copy()
    downstream_index_flat = idxs_ds.ravel()
    flat_ua = upstream_area.ravel()

    if mask is not None:
        indices = np.where(mask.ravel())[0]
    else:
        indices = np.arange(flat_data.size)

    if indices.size > 0:
        sorted_indices = indices[np.argsort(flat_ua[indices])]
        missing_is_nan = isinstance(missing_val, float) and np.isnan(missing_val)

        for idx in sorted_indices:
            downstream_index = downstream_index_flat[idx]
            if downstream_index != -1 and downstream_index < flat_data.size:
                if mask is not None and not mask.ravel()[downstream_index]:
                    continue

                value = flat_data[idx]
                downstream_value = flat_data[downstream_index]

                value_is_set = (
                    not np.isnan(value) if missing_is_nan else value != missing_val
                )
                downstream_is_missing = (
                    np.isnan(downstream_value)
                    if missing_is_nan
                    else downstream_value == missing_val
                )

                if value_is_set and downstream_is_missing:
                    flat_data[downstream_index] = value

    return flat_data.reshape(data.shape)


def propagate_upstream(
    data: npt.NDArray,
    idxs_ds: npt.NDArray[np.integer],
    upstream_area: npt.NDArray[np.float32],
    missing_val: Any = -1,
    mask: npt.NDArray[np.bool_] | None = None,
) -> npt.NDArray:
    """Propagates values upstream along flow paths ordered from downstream to upstream.

    The counterpart of propagate_downstream: a cell with a missing value takes the value
    of the cell it drains to, so tributaries and headwaters take the value of the river
    they flow into.

    Args:
        data: Input 1D or 2D array containing values to propagate.
        idxs_ds: 1D or 2D array of downstream linear indices.
        upstream_area: 1D or 2D array of upstream areas used to order traversal.
        missing_val: Sentinel value representing unassigned/missing data (e.g., -1 or np.nan).
        mask: Optional boolean mask restricting propagation cells.

    Returns:
        npt.NDArray with values propagated upstream into missing cells.
    """
    flat_data = data.ravel().copy()
    downstream_index_flat = idxs_ds.ravel()
    flat_ua = upstream_area.ravel()

    if mask is not None:
        indices = np.where(mask.ravel())[0]
    else:
        indices = np.arange(flat_data.size)

    if indices.size > 0:
        sorted_indices = indices[np.argsort(-flat_ua[indices])]
        missing_is_nan = isinstance(missing_val, float) and np.isnan(missing_val)

        for idx in sorted_indices:
            downstream_index = downstream_index_flat[idx]
            if (
                downstream_index != -1
                and downstream_index < flat_data.size
                and downstream_index != idx
            ):
                if mask is not None and not mask.ravel()[downstream_index]:
                    continue

                value = flat_data[idx]
                downstream_value = flat_data[downstream_index]

                value_is_missing = (
                    np.isnan(value) if missing_is_nan else value == missing_val
                )
                downstream_is_set = (
                    not np.isnan(downstream_value)
                    if missing_is_nan
                    else downstream_value != missing_val
                )

                if value_is_missing and downstream_is_set:
                    flat_data[idx] = downstream_value

    return flat_data.reshape(data.shape)


@njit(cache=NUMBA_CACHE)
def _height_above_nearest_drain_kernel(
    downstream_index: npt.NDArray[np.integer],
    downstream_to_upstream_order: npt.NDArray[np.integer],
    is_drain: npt.NDArray[np.bool_],
    elevation: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Computes the height above the nearest drain along an ordered flow network.

    Args:
        downstream_index: Flat index of the downstream cell of every cell.
        downstream_to_upstream_order: Flat indices of all cells in the flow network,
            ordered so that every cell comes after the cell it drains to.
        is_drain: Whether a cell is a drain (flat).
        elevation: Elevation of every cell (flat) (m).

    Returns:
        Height above the nearest drain of every cell (flat), HAND_NODATA for cells
            outside the flow network (m).
    """
    height_above_drain_m: npt.NDArray[np.float64] = np.full(
        is_drain.size, HAND_NODATA, dtype=np.float64
    )
    for cell in downstream_to_upstream_order:
        if is_drain[cell]:
            height_above_drain_m[cell] = 0.0
        else:
            downstream_cell = downstream_index[cell]
            if downstream_cell == cell:
                # a pit that is not a drain: its height is relative to itself
                height_above_drain_m[cell] = 0.0
            else:
                height_above_drain_m[cell] = height_above_drain_m[downstream_cell] + (
                    elevation[cell] - elevation[downstream_cell]
                )
    return height_above_drain_m


def height_above_nearest_drain(
    flow_raster: FlwdirRaster,
    drain: npt.NDArray[np.bool_],
    elevation: npt.NDArray[np.floating],
) -> npt.NDArray[np.float64]:
    """Computes the height above the nearest drain (HAND) of every cell.

    HAND is the elevation of a cell minus the elevation of the first drain cell it
    flows to (Nobre et al., 2016). Gives the same result as ``FlwdirRaster.hand``
    from pyflwdir, whose implementation is a plain Python loop that is very slow
    for large rasters.

    Notes:
        Cells that drain to a pit that is not a drain get their height relative to
        that pit.

        Temporary: pyflwdir PR https://github.com/Deltares/pyflwdir/pull/146
        compiles ``FlwdirRaster.hand`` with numba. Once a pyflwdir release
        includes it, raise the minimum pyflwdir version in pyproject.toml, call
        ``flow_raster.hand(drain, elevation)`` directly at the call sites and remove
        this function, ``_height_above_nearest_drain_kernel`` and their tests.

    Args:
        flow_raster: Flow direction raster that defines the flow network.
        drain: Whether a cell is a drain, with the shape of the flow raster.
        elevation: Elevation of every cell, with the shape of the flow raster (m).

    Returns:
        Height above the nearest drain with the shape of the flow raster,
            HAND_NODATA for cells outside the flow network (m).

    Raises:
        ValueError: If drain or elevation does not have the shape of the flow raster.
    """
    if drain.shape != flow_raster.shape:
        raise ValueError(f"drain has shape {drain.shape}, expected {flow_raster.shape}")
    if elevation.shape != flow_raster.shape:
        raise ValueError(
            f"elevation has shape {elevation.shape}, expected {flow_raster.shape}"
        )
    height_above_drain_m: npt.NDArray[np.float64] = _height_above_nearest_drain_kernel(
        flow_raster.idxs_ds,
        flow_raster.idxs_seq,
        np.ascontiguousarray(drain, dtype=np.bool_).ravel(),
        np.ascontiguousarray(elevation).ravel(),
    )
    return height_above_drain_m.reshape(flow_raster.shape)
