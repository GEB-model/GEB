"""Interception functions."""

# --------------------------------------------------------------------------------
# This file contains code that has been adapted from an original source available
# in a public repository under the GNU General Public License. The original code
# has been modified to fit the specific needs of this project.
#
# Original source repository: https://github.com/iiasa/CWatM
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
# --------------------------------------------------------------------------------

import numpy as np
from numba import njit

from geb.numba_config import NUMBA_CACHE

# Beer's law extinction for vertical rain through randomly placed leaves with a
# spherical leaf angle distribution (Campbell & Norman, 1998, ch. 15).
RAIN_CANOPY_EXTINCTION_COEFFICIENT: np.float32 = np.float32(0.5)


@njit(cache=NUMBA_CACHE, inline="always")
def get_rain_canopy_cover_fraction(leaf_area_index: np.float32) -> np.float32:
    """Fraction of vertically falling rain that hits the canopy, 1 - exp(-0.5 LAI).

    Equals 1 - p, with p the free throughfall fraction (Gash et al., 1995).

    Args:
        leaf_area_index: Leaf area index (m2 leaf per m2 ground).

    Returns:
        Canopy cover fraction (-), 0 without leaves.
    """
    return np.float32(1.0) - np.exp(
        -RAIN_CANOPY_EXTINCTION_COEFFICIENT * max(leaf_area_index, np.float32(0.0))
    )


@njit(cache=NUMBA_CACHE, inline="always")
def interception(
    rainfall_m: np.float32,
    storage_m: np.float32,
    capacity_m: np.float32,
    potential_interception_evaporation_m: np.float32,
    potential_transpiration_m: np.float32,
    potential_direct_evaporation_m: np.float32,
    leaf_area_index: np.float32,
) -> tuple[np.float32, np.float32, np.float32, np.float32, np.float32]:
    """Calculate interception storage, throughfall, and evaporation.

    One canopy cover c = 1 - exp(-0.5 LAI) sets both capture and evaporation, with
    free throughfall p = 1 - c (Gash et al., 1995).

    Capture: Aston (1979, eq. 7) with k = 1 - p = c, from the storage C0 at the start
    of the step (exact, independent of the time step):
        captured = (S_max - C0) * (1 - exp(-c * P / S_max))

    Evaporation (CWatM), only from the covered part (Gash et al., 1995):
        E_int = min(storage, c * E_pot_int * (storage / S_max)**(2/3))

    Notes:
        LISFLOOD's k = 0.046 LAI (Aston, 1979, Fig. 5) is not used: it was fitted
        on saplings under a 22-98 mm/h rain simulator, with splash-off counted as
        throughfall, and gives far too little capture for a stand in natural rain.

    Args:
        rainfall_m: Precipitation (rain) depth in the time step (m).
        storage_m: Current interception storage before time step (m).
        capacity_m: Maximum canopy interception storage capacity (S_max) (m).
        potential_interception_evaporation_m: Potential evaporation from a wet
            canopy, per unit area of canopy (m).
        potential_transpiration_m: Potential transpiration (m).
        potential_direct_evaporation_m: Potential direct evaporation (soil/water) (m).
        leaf_area_index: Leaf Area Index (LAI) of the cell, which sets the canopy
            cover fraction (m2 leaf per m2 ground).

    Returns:
        new_storage: Updated interception storage after evaporation (m).
        throughfall: Water reaching the ground after interception (m).
        evaporation: Evaporation from intercepted water (m).
        potential_transpiration_m: Updated potential transpiration (m).
        potential_direct_evaporation_m: Updated potential direct evaporation (m).
    """
    # Without canopy (no capacity) all rainfall and storage pass through. The
    # capacity goes to zero with the leaf area (get_interception_capacity,
    # get_forest_interception_capacity).
    if capacity_m <= np.float32(0.0):
        throughfall: np.float32 = rainfall_m + storage_m
        return (
            np.float32(0.0),
            throughfall,
            np.float32(0.0),
            potential_transpiration_m,
            potential_direct_evaporation_m,
        )

    # If initial storage exceeds current capacity (after reduced LAI), drain excess to throughfall
    excess_storage: np.float32 = max(np.float32(0.0), storage_m - capacity_m)
    current_storage: np.float32 = storage_m - excess_storage

    canopy_cover_fraction: np.float32 = get_rain_canopy_cover_fraction(leaf_area_index)
    # Aston (1979, eq. 7) from the current storage; expm1 and min guard float32
    # rounding.
    int_captured: np.float32 = min(
        rainfall_m,
        (capacity_m - current_storage)
        * -np.expm1(-canopy_cover_fraction * rainfall_m / capacity_m),
    )

    throughfall = rainfall_m - int_captured + excess_storage
    new_storage: np.float32 = current_storage + int_captured

    evaporation: np.float32 = min(
        new_storage,
        canopy_cover_fraction
        * potential_interception_evaporation_m
        * (new_storage / capacity_m) ** np.float32(2.0 / 3.0),
    )
    new_storage -= evaporation

    # Reduce potential transpiration and direct evaporation, prioritizing transpiration
    transpiration_reduction: np.float32 = min(potential_transpiration_m, evaporation)
    potential_transpiration_m -= transpiration_reduction
    remaining_evap_to_reduce: np.float32 = evaporation - transpiration_reduction
    potential_direct_evaporation_m = max(
        np.float32(0.0), potential_direct_evaporation_m - remaining_evap_to_reduce
    )

    return (
        new_storage,
        throughfall,
        evaporation,
        potential_transpiration_m,
        potential_direct_evaporation_m,
    )
