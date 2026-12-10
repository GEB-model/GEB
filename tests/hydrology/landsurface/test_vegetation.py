"""Tests for the vegetation structure per land use."""

import math

import numpy as np

from geb.hydrology.landcovers import (
    FOREST,
    GRASSLAND_LIKE,
    NON_PADDY_IRRIGATED,
    OPEN_WATER,
    PADDY_IRRIGATED,
    SEALED,
)
from geb.hydrology.landsurface.vegetation import (
    CROP_HEIGHT_M,
    FOREST_CANOPY_HEIGHT_M,
    GRASS_HEIGHT_M,
    get_vegetation_fraction_buried_by_snow,
    get_vegetation_height_m,
    get_vegetation_roughness_length_m,
)


def test_get_vegetation_height_m() -> None:
    """Each land use type gets its assumed vegetation height."""
    assert get_vegetation_height_m(FOREST) == FOREST_CANOPY_HEIGHT_M
    assert get_vegetation_height_m(GRASSLAND_LIKE) == GRASS_HEIGHT_M
    assert get_vegetation_height_m(SEALED) == GRASS_HEIGHT_M
    assert get_vegetation_height_m(PADDY_IRRIGATED) == CROP_HEIGHT_M
    assert get_vegetation_height_m(NON_PADDY_IRRIGATED) == CROP_HEIGHT_M
    assert get_vegetation_height_m(OPEN_WATER) == 0.0


def test_get_vegetation_roughness_length_m() -> None:
    """The roughness length is 0.123 times the vegetation height (FAO-56)."""
    assert math.isclose(
        get_vegetation_roughness_length_m(GRASSLAND_LIKE),
        0.123 * float(GRASS_HEIGHT_M),
        rel_tol=1e-6,
    )
    assert get_vegetation_roughness_length_m(OPEN_WATER) == 0.0


def test_get_vegetation_fraction_buried_by_snow() -> None:
    """Half of the vegetation is buried at a snow depth of 5 z0 (Douville et al., 1995)."""
    grass_roughness_length_m: np.float32 = get_vegetation_roughness_length_m(
        GRASSLAND_LIKE
    )
    assert (
        get_vegetation_fraction_buried_by_snow(
            np.float32(0.0), grass_roughness_length_m
        )
        == 0.0
    )
    assert math.isclose(
        get_vegetation_fraction_buried_by_snow(
            np.float32(5.0) * grass_roughness_length_m, grass_roughness_length_m
        ),
        0.5,
        rel_tol=1e-6,
    )
    # 30 cm of snow buries grass almost completely, a forest hardly at all
    assert (
        get_vegetation_fraction_buried_by_snow(
            np.float32(0.3), grass_roughness_length_m
        )
        > 0.75
    )
    assert (
        get_vegetation_fraction_buried_by_snow(
            np.float32(0.3), get_vegetation_roughness_length_m(FOREST)
        )
        < 0.03
    )


def test_get_vegetation_fraction_buried_by_snow_edge_cases() -> None:
    """Negative depth counts as no snow; without vegetation any snow buries all."""
    assert (
        get_vegetation_fraction_buried_by_snow(np.float32(-0.01), np.float32(0.1))
        == 0.0
    )
    assert (
        get_vegetation_fraction_buried_by_snow(np.float32(0.05), np.float32(0.0)) == 1.0
    )
