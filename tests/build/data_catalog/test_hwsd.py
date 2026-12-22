"""Tests for the HWSD v2 adapter."""

import numpy as np
import pandas as pd

from geb.build.data_catalog.hwsd import get_poorly_drained_share_per_mapping_unit


def test_poorly_drained_share_per_mapping_unit() -> None:
    """The share counts poorly and very poorly drained soils of the top layer only."""
    layers = pd.DataFrame(
        {
            "HWSD2_SMU_ID": [1, 1, 1, 1, 2, 2, 3],
            "SHARE": [60, 60, 30, 10, 50, 50, 100],
            "DRAINAGE": ["P", "P", "MW", "VP", "W", "I", None],
            "LAYER": ["D1", "D2", "D1", "D1", "D1", "D1", "D1"],
        }
    )
    share = get_poorly_drained_share_per_mapping_unit(layers)
    # unit 1: P (60) and VP (10) of 100; the second layer of the P soil is not counted
    assert np.isclose(share.loc[1], 0.7)
    # unit 2: well and imperfectly drained soils are not poorly drained
    assert np.isclose(share.loc[2], 0.0)
    # unit 3: no drainage class, left out
    assert 3 not in share.index


def test_poorly_drained_share_normalised_by_known_shares() -> None:
    """Shares that do not add up to 100 % are normalised by their sum."""
    layers = pd.DataFrame(
        {
            "HWSD2_SMU_ID": [5, 5],
            "SHARE": [40, 40],
            "DRAINAGE": ["VP ", "MW"],
            "LAYER": ["D1", "D1"],
        }
    )
    share = get_poorly_drained_share_per_mapping_unit(layers)
    assert np.isclose(share.loc[5], 0.5)
