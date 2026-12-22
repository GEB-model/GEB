"""Tests for the cut-off of the soil profile at the bedrock."""

import numpy as np

from geb.hydrology.landsurface.constants import REGOLITH_LAYER_MIN_THICKNESS_M
from geb.hydrology.landsurface.soil_properties import (
    get_soil_layer_height_above_bedrock_m,
)


def test_soil_layers_end_at_bedrock() -> None:
    """Layers below the bedrock keep only the minimal thickness; deep bedrock changes nothing."""
    soilgrids = np.array([[0.05, 0.1, 0.15, 0.3, 0.4, 1.0]] * 2, dtype=np.float32)
    thinned = soilgrids.copy()
    thinned[:, 3:] *= np.float32(0.5)  # slope thinning of the subsoil
    depth = np.array([0.5, 5.0], dtype=np.float32)
    out = get_soil_layer_height_above_bedrock_m(thinned, soilgrids, depth)
    # shallow bedrock at 0.5 m: layers 0-2 (to 0.3 m) intact, layer 3 (0.3-0.6) cut
    # to 0.2 m but slope-thinned to 0.15 m (the thinner counts), layers below minimal
    np.testing.assert_allclose(out[0, :3], soilgrids[0, :3])
    np.testing.assert_allclose(out[0, 3], 0.15, rtol=1e-6)
    np.testing.assert_allclose(out[0, 4:], REGOLITH_LAYER_MIN_THICKNESS_M)
    # deep bedrock: the (thinned) profile is unchanged
    np.testing.assert_allclose(out[1], thinned[1])
