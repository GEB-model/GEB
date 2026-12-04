"""Tests for the channels resolved by the elevation model and their levees."""

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pytest
from shapely.geometry import LineString

from geb.geb_types import ArrayFloat32
from geb.hydrology.routing import Routing, RoutingVariables
from geb.hydrology.routing.geometry import normal_channel_depth_m

SHAPE_EXPONENT: float = 0.5
MIN_DEPTH_M: float = 0.1
DEFAULT_ALPHA: float = 7.2
BETA: float = 0.5
# Flat lowland river surface
SLOPE_M_PER_M: float = 1e-4


class _GridVar:
    """Grid variables of a row of independent river cells."""

    def __init__(self, n: int) -> None:
        """Initialize the grid variables.

        Args:
            n: Number of grid cells.
        """
        self.river_mannings: ArrayFloat32 = np.full(n, 0.03, dtype=np.float32)
        self.river_length: ArrayFloat32 = np.full(n, 1000.0, dtype=np.float32)
        self.river_slope_m_per_m: ArrayFloat32 = np.full(
            n, SLOPE_M_PER_M, dtype=np.float32
        )
        self.waterbody_ids: np.ndarray = np.full(n, -1, dtype=np.int32)


class _Grid:
    """Grid of a row of independent river cells."""

    def __init__(self, n: int) -> None:
        """Initialize the grid.

        Args:
            n: Number of grid cells.
        """
        self.var = _GridVar(n)


class _Model:
    """Model with the routing settings used by the channel sizing."""

    def __init__(self) -> None:
        """Initialize the model."""
        self.in_spinup: bool = True
        self.logger: logging.Logger = logging.getLogger(__name__)
        self.config: dict[str, Any] = {
            "hydrology": {
                "routing": {
                    "bankfull_discharge_multiplier": 1.0,
                    "mannings_n_multiplier": 1.0,
                }
            }
        }


def _make_routing(
    rivers: dict[str, list[float]],
    is_resolved: list[bool],
    bank_height_m: list[float],
    observed_width_m: list[float],
) -> Routing:
    """Routing with one river per grid cell, each draining out of the model.

    Args:
        rivers: Columns of the rivers table, one value per river (and grid cell).
        is_resolved: Whether each cell is a channel resolved by the elevation model.
        bank_height_m: Bank height above the river surface per cell (m).
        observed_width_m: Observed (SWORD) width per cell, NaN where none (m).

    Returns:
        The routing, with no flood slopes closed yet (channels sized on the slope
        of the river surface).
    """
    n: int = len(is_resolved)
    routing: Routing = Routing.__new__(Routing)
    routing.model = _Model()  # ty:ignore[invalid-assignment]
    routing.grid = _Grid(n)  # ty:ignore[invalid-assignment]
    routing.config = {
        "river_width": {"default_alpha": DEFAULT_ALPHA, "beta": BETA},
        "river_depth": {"min_depth_m": MIN_DEPTH_M, "shape_exponent": SHAPE_EXPONENT},
    }
    routing.default_missing_channel_width = 0.5
    var: RoutingVariables = RoutingVariables()
    var.river_ids = np.arange(n, dtype=np.int32)
    var.observed_average_river_width = np.array(observed_width_m, dtype=np.float32)
    var.rivers = gpd.GeoDataFrame(
        {**rivers, "represented_in_grid": [True] * n},
        index=list(range(n)),
        geometry=[LineString([(5.0, 50.0), (5.01, 50.0)]) for _ in range(n)],
        crs="EPSG:4326",
    )
    var.sum_of_log_flood_slope = np.zeros(n, dtype=np.float64)
    var.flood_slope_years = np.zeros(n, dtype=np.int32)
    var.closed_flood_slope_years = 0
    routing.var = var
    routing._is_resolved_channel = np.array(is_resolved, dtype=bool)
    routing._bank_height_m = np.array(bank_height_m, dtype=np.float32)
    return routing


def _normal_depth(routing: Routing, discharge_m3_s: float, width_m: float) -> float:
    """Normal depth of a discharge on the test slope with the routing's roughness.

    Args:
        routing: The routing (its channel roughness of cell 0 is used).
        discharge_m3_s: Discharge (m3/s).
        width_m: Water top width (m).

    Returns:
        The centre depth (m).
    """
    return float(
        normal_channel_depth_m(
            discharge_m3_s=np.array([discharge_m3_s], dtype=np.float32),
            width_m=np.array([width_m], dtype=np.float32),
            slope_m_per_m=np.array([SLOPE_M_PER_M], dtype=np.float32),
            manning_n=routing.grid.var.river_mannings[:1],
            shape_exponent=np.float32(SHAPE_EXPONENT),
            min_depth_m=np.float32(MIN_DEPTH_M),
        )[0]
    )


def test_resolved_channel_reaches_from_bank_top_to_median_depth() -> None:
    """A resolved channel is its bank height plus the normal depth of the median flow."""
    routing: Routing = _make_routing(
        rivers={
            "bankfull_daily_m3_per_s": [100.0, 100.0],
            "median_daily_m3_per_s": [10.0, 10.0],
        },
        is_resolved=[True, False],
        bank_height_m=[1.5, 0.0],
        observed_width_m=[np.nan, np.nan],
    )
    widths: ArrayFloat32 = np.array([72.0, 72.0], dtype=np.float32)
    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )
    width_exponent: float = SHAPE_EXPONENT / (SHAPE_EXPONENT + 5.0 / 3.0)
    median_width_m: float = 72.0 * 0.1**width_exponent
    assert np.isclose(
        float(depths[0]),
        1.5 + _normal_depth(routing, 10.0, median_width_m),
        rtol=1e-4,
    )
    # the channel that is not resolved carries the bankfull discharge
    assert np.isclose(float(depths[1]), _normal_depth(routing, 100.0, 72.0), rtol=1e-4)


def test_resolved_channel_first_year_places_bed_as_unresolved() -> None:
    """Without a median discharge the bed of a resolved channel lies where an unresolved bed would.

    The bank height (fixed for the run) sits on top of the channel of the placeholder
    bankfull discharge, so bank top minus depth is the river surface minus that depth.
    """
    routing: Routing = _make_routing(
        rivers={
            "bankfull_daily_m3_per_s": [np.nan, np.nan],
            "median_daily_m3_per_s": [np.nan, np.nan],
        },
        is_resolved=[True, False],
        bank_height_m=[1.5, 0.0],
        observed_width_m=[72.0, 72.0],
    )
    widths: ArrayFloat32 = np.array([72.0, 72.0], dtype=np.float32)
    depths: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=False
    )
    # placeholder discharge (W / alpha)^(1 / beta) = 100 m3/s
    assert np.isclose(float(depths[1]), _normal_depth(routing, 100.0, 72.0), rtol=1e-4)
    assert np.isclose(float(depths[0]), 1.5 + float(depths[1]), rtol=1e-5)


def test_resolved_channel_without_median_discharge_raises() -> None:
    """Once discharges are simulated, every resolved channel needs a median discharge."""
    routing: Routing = _make_routing(
        rivers={
            "bankfull_daily_m3_per_s": [100.0, 100.0],
            "median_daily_m3_per_s": [np.nan, 10.0],
        },
        is_resolved=[True, False],
        bank_height_m=[1.5, 0.0],
        observed_width_m=[np.nan, np.nan],
    )
    with pytest.raises(AssertionError, match="median daily discharge"):
        routing.channels.calculate_bankfull_depth(
            bankfull_top_width_m=np.array([72.0, 72.0], dtype=np.float32),
            use_simulated_bankfull_q=True,
        )


def test_mean_flow_water_width() -> None:
    """The resolved test uses the water width at the mean flow.

    Observed widths stay; elsewhere the bankfull width is narrowed to the mean flow
    by the channel shape once discharges are simulated, and kept before that.
    """
    routing: Routing = _make_routing(
        rivers={
            "bankfull_daily_m3_per_s": [100.0, 100.0],
            "mean_daily_m3_per_s": [20.0, 20.0],
        },
        is_resolved=[False, False],
        bank_height_m=[0.0, 0.0],
        observed_width_m=[50.0, np.nan],
    )
    bankfull_width: ArrayFloat32 = np.array([80.0, 80.0], dtype=np.float32)
    width_exponent: float = SHAPE_EXPONENT / (SHAPE_EXPONENT + 5.0 / 3.0)
    simulated: ArrayFloat32 = routing.channels.get_mean_flow_water_width_m(
        bankfull_top_width_m=bankfull_width, use_simulated_bankfull_q=True
    )
    assert np.isclose(float(simulated[0]), 50.0)
    assert np.isclose(float(simulated[1]), 80.0 * 0.2**width_exponent, rtol=1e-5)
    first_year: ArrayFloat32 = routing.channels.get_mean_flow_water_width_m(
        bankfull_top_width_m=bankfull_width, use_simulated_bankfull_q=False
    )
    np.testing.assert_allclose(first_year, [50.0, 80.0])


def _protected_rivers(
    standard: list[float],
    bankfull_rp: list[float],
    has_flood_protection: list[bool] | None = None,
) -> dict:
    """Rivers table with simulated floods for the levee tests.

    Args:
        standard: Flood protection standard per river (years).
        bankfull_rp: Bankfull return period per river (years).
        has_flood_protection: Whether each river is a protected reach; by default
            every river whose standard is not the natural 2 years.

    Returns:
        The columns of the rivers table.
    """
    n: int = len(standard)
    return {
        "bankfull_daily_m3_per_s": [100.0] * n,
        "median_daily_m3_per_s": [10.0] * n,
        "return_period_2_years_daily_m3_per_s": [110.0] * n,
        "return_period_3_years_daily_m3_per_s": [120.0] * n,
        "return_period_100_years_daily_m3_per_s": [400.0] * n,
        "flood_protection_standard": standard,
        "bankfull_return_period_years": bankfull_rp,
        "has_flood_protection": (
            [value != 2.0 for value in standard]
            if has_flood_protection is None
            else has_flood_protection
        ),
    }


def test_levees_on_resolved_rivers_rise_above_the_resolved_bank() -> None:
    """A protected resolved river keeps its levees above the bank top of the elevation model.

    The resolved bankfull depth (bank height plus median depth) is usually larger than
    the normal depth of the design discharge, so taking the larger of the two would
    remove the protection. The levee crest lies above the resolved bank top by the rise
    of the normal depth from the bankfull to the design discharge.
    """
    routing: Routing = _make_routing(
        rivers=_protected_rivers(standard=[100.0, 100.0], bankfull_rp=[1.4, 1.4]),
        is_resolved=[True, False],
        bank_height_m=[9.0, 0.0],
        observed_width_m=[np.nan, np.nan],
    )
    widths: ArrayFloat32 = np.array([72.0, 72.0], dtype=np.float32)
    bankfull_depth: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )
    # the resolved bank lies higher than the normal depth of the 100-year flood
    assert float(bankfull_depth[0]) > _normal_depth(routing, 400.0, 72.0)
    levee_depth: ArrayFloat32 = routing.channels.calculate_levee_depth(
        bankfull_top_width_m=widths,
        bankfull_depth_m=bankfull_depth,
        use_simulated_bankfull_q=True,
    )
    rise_m: float = _normal_depth(routing, 400.0, 72.0) - _normal_depth(
        routing, 100.0, 72.0
    )
    assert rise_m > 0.5
    assert np.isclose(
        float(levee_depth[0]), float(bankfull_depth[0]) + rise_m, rtol=1e-4
    )
    # an unresolved channel: the levee crest is the normal depth of the design flood
    assert np.isclose(
        float(levee_depth[1]), _normal_depth(routing, 400.0, 72.0), rtol=1e-4
    )


def test_levee_threshold_is_the_bankfull_return_period() -> None:
    """Rivers are protected only above their bankfull return period and when not natural.

    - standard 100 years: protected;
    - standard 3 years in an arid climate (bankfull 3.2 years): no levee above bankfull;
    - standard 3 years in a temperate climate (bankfull 1.4 years): protected;
    - natural reach (standard of 2 years, the natural value): no levee;
    - protected reach with a FLOPROS standard of 2 years in a temperate climate
      (bankfull 1.4 years): protected, although its standard equals the natural one.
    """
    routing: Routing = _make_routing(
        rivers=_protected_rivers(
            standard=[100.0, 3.0, 3.0, 2.0, 2.0],
            bankfull_rp=[1.4, 3.2, 1.4, 1.4, 1.4],
            has_flood_protection=[True, True, True, False, True],
        ),
        is_resolved=[False] * 5,
        bank_height_m=[0.0] * 5,
        observed_width_m=[np.nan] * 5,
    )
    np.testing.assert_array_equal(
        routing.channels.get_protected_rivers().to_numpy(),
        [True, False, True, False, True],
    )
    widths: ArrayFloat32 = np.full(5, 72.0, dtype=np.float32)
    bankfull_depth: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=True
    )
    levee_depth: ArrayFloat32 = routing.channels.calculate_levee_depth(
        bankfull_top_width_m=widths,
        bankfull_depth_m=bankfull_depth,
        use_simulated_bankfull_q=True,
    )
    assert levee_depth[0] > bankfull_depth[0]
    assert levee_depth[1] == bankfull_depth[1]
    assert np.isclose(
        float(levee_depth[2]), _normal_depth(routing, 120.0, 72.0), rtol=1e-4
    )
    assert levee_depth[3] == bankfull_depth[3]
    assert np.isclose(
        float(levee_depth[4]), _normal_depth(routing, 110.0, 72.0), rtol=1e-4
    )

    # first year: the design discharge grows from the bankfull return period
    first_year_bankfull: ArrayFloat32 = routing.channels.calculate_bankfull_depth(
        bankfull_top_width_m=widths, use_simulated_bankfull_q=False
    )
    first_year_levee: ArrayFloat32 = routing.channels.calculate_levee_depth(
        bankfull_top_width_m=widths,
        bankfull_depth_m=first_year_bankfull,
        use_simulated_bankfull_q=False,
    )
    growth: float = 1.0 + 0.25 * float(np.log(3.0 / 1.4))
    assert np.isclose(
        float(first_year_levee[2]),
        _normal_depth(routing, 100.0 * growth, 72.0),
        rtol=1e-4,
    )
    assert first_year_levee[1] == first_year_bankfull[1]


def test_minimum_resolved_channel_width_is_two_dem_pixels() -> None:
    """Two north-south pixels of the 1 arc-second elevation model: about 61.8 m."""
    from geb.hydrology.routing.river_surface import MINIMUM_RESOLVED_CHANNEL_WIDTH_M

    assert MINIMUM_RESOLVED_CHANNEL_WIDTH_M == pytest.approx(61.77, abs=0.01)
