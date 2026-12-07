"""Vegetation structure per land use: height, roughness and burial by snow.

The land surface model has no map of vegetation height. The heights below are
assumptions per land use, shared by the evapotranspiration (aerodynamic resistance
and the climate adjustment of the crop coefficients) and by the snow model (burial of
the vegetation by snow). They are a first version, to be replaced by heights per crop
or from data.
"""

import numpy as np
from numba import njit

from geb.numba_config import NUMBA_CACHE

from ..landcovers import (
    FOREST,
    GRASSLAND_LIKE,
    NON_PADDY_IRRIGATED,
    PADDY_IRRIGATED,
    SEALED,
)

# Grass reference surface of FAO-56: a closed, well-watered grass of 0.12 m. Also used
# for grassland and for the grass on the unpaved part of sealed land.
GRASS_HEIGHT_M: np.float32 = np.float32(0.12)
# Height of field crops at full development, used in the climate adjustment of the
# crop coefficients (get_crop_coefficient_climate_adjustment) and for the land use
# types with crops.
# NOTE: a generic height for all crops, because the crop data have no height per crop.
# FAO-56 Table 12 gives about 1 m for cereals, 2 m for maize and 0.5-0.6 m for potato
# and sugar beet. The adjustment depends weakly on height ((h/3)^0.3: 0.76 for 0.5 m,
# 1.10 for 2 m), so the error is at most a few hundredths in Kcb and Kc_max. Replace
# with a height per crop (FAO-56 Table 12) when the crop data get one.
CROP_HEIGHT_M: np.float32 = np.float32(1.0)
# Height of a closed temperate forest canopy.
FOREST_CANOPY_HEIGHT_M: np.float32 = np.float32(20.0)

# Roughness length for momentum and zero-plane displacement height relative to the
# vegetation height, z0m = 0.123 h and d = 2/3 h (FAO-56, ch. 2, eq. 4).
ROUGHNESS_LENGTH_PER_VEGETATION_HEIGHT: np.float32 = np.float32(0.123)
DISPLACEMENT_HEIGHT_PER_VEGETATION_HEIGHT: np.float32 = np.float32(2.0 / 3.0)

# Snow depth relative to the roughness length at which half of the vegetation is
# buried, 5 z0 in Douville et al. (1995, eq. 20) after Pitman et al. (1991).
SNOW_BURIAL_DEPTH_PER_ROUGHNESS_LENGTH: np.float32 = np.float32(5.0)


@njit(cache=NUMBA_CACHE, inline="always")
def get_vegetation_height_m(land_use_type: int) -> np.float32:
    """Height of the vegetation of a land use type (m).

    Notes:
        Assumptions, the model has no vegetation height data:

        - Forest: a closed temperate forest canopy (FOREST_CANOPY_HEIGHT_M).
        - Grassland and the unpaved part of sealed land: grass (GRASS_HEIGHT_M).
          Rainfed crops are also on grassland-like land and get the grass height.
        - Irrigated land (paddy and non-paddy): field crops (CROP_HEIGHT_M), the
          height at full development, also when the crop is young or absent. A
          young or absent crop has little leaf area, so the height then matters
          little where it is multiplied with the leaf area (burial by snow).
        - Open water: no vegetation (0 m).

    Args:
        land_use_type: Land use type (see geb.hydrology.landcovers).

    Returns:
        Vegetation height (m); 0 for open water.
    """
    if land_use_type == FOREST:
        return FOREST_CANOPY_HEIGHT_M
    if land_use_type == GRASSLAND_LIKE or land_use_type == SEALED:
        return GRASS_HEIGHT_M
    if land_use_type == PADDY_IRRIGATED or land_use_type == NON_PADDY_IRRIGATED:
        return CROP_HEIGHT_M
    return np.float32(0.0)


@njit(cache=NUMBA_CACHE, inline="always")
def get_vegetation_roughness_length_m(land_use_type: int) -> np.float32:
    """Roughness length for momentum of the vegetation of a land use type (m).

    z0m = 0.123 h (FAO-56, ch. 2), with h from get_vegetation_height_m.

    Args:
        land_use_type: Land use type (see geb.hydrology.landcovers).

    Returns:
        Roughness length for momentum (m), 0 without vegetation.
    """
    return ROUGHNESS_LENGTH_PER_VEGETATION_HEIGHT * get_vegetation_height_m(
        land_use_type
    )


@njit(cache=NUMBA_CACHE, inline="always")
def get_vegetation_fraction_buried_by_snow(
    snow_depth_m: np.float32,
    roughness_length_m: np.float32,
) -> np.float32:
    """Fraction of the vegetation buried by snow (0-1).

    Douville, H., Royer, J.-F., & Mahfouf, J.-F. (1995). A new snow parameterization
    for the Météo-France climate model. Part I. Climate Dynamics, 12, 21-35, eq. 20
    (after Pitman et al., 1991): h_snow / (h_snow + 5 z0). Short vegetation is half
    buried at a few centimetres of snow (grass: about 7 cm), a forest practically
    never (about 12 m).

    Args:
        snow_depth_m: Depth of the snowpack (m).
        roughness_length_m: Roughness length for momentum of the vegetation (m).

    Returns:
        Buried fraction of the vegetation (-), 1 for a snowpack on land without
        vegetation (roughness length 0) and 0 without snow.
    """
    depth_m: np.float32 = max(snow_depth_m, np.float32(0.0))
    if depth_m <= np.float32(0.0):
        return np.float32(0.0)
    return depth_m / (
        depth_m + SNOW_BURIAL_DEPTH_PER_ROUGHNESS_LENGTH * roughness_length_m
    )
