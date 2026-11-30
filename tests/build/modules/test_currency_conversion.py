"""Tests for setup_income_distribution_parameters USD currency conversion."""

from __future__ import annotations

import logging
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import box

from geb.build.modules import agents as agents_module


class _DummyDataCatalog:
    """Mock data catalog serving canned OECD IDD, GDL regions, and FX adapters."""

    def __init__(
        self,
        oecd_df: pd.DataFrame,
        gdl_gdf: gpd.GeoDataFrame,
        fx_df: pd.DataFrame,
    ) -> None:
        self._oecd_df = oecd_df
        self._gdl_gdf = gdl_gdf
        self._fx_df = fx_df
        self.fx_calls: list[dict[str, Any]] = []

    def fetch(self, name: str) -> Any:
        catalog = self

        class _AdapterProxy:
            def read(self, **kwargs: Any) -> Any:
                if name == "oecd_idd":
                    return catalog._oecd_df
                if name == "GDL_regions_v4":
                    return catalog._gdl_gdf
                if name == "frankfurter_currencies":
                    catalog.fx_calls.append(kwargs)
                    return catalog._fx_df
                raise KeyError(f"Unexpected dataset requested: {name}")

        return _AdapterProxy()


class _DummyModel:
    """Minimal harness exposing setup_income_distribution_parameters without full model build."""

    setup_income_distribution_parameters = (
        agents_module.Agents.setup_income_distribution_parameters
    )

    def __init__(self, data_catalog: _DummyDataCatalog) -> None:
        self.data_catalog = data_catalog
        self.region = gpd.GeoDataFrame(
            geometry=[box(-10, -10, 10, 10)], crs="EPSG:4326"
        )
        self.geom = {
            "global_countries": gpd.GeoDataFrame({"ISO3": ["USA", "MEX", "GTM"]}),
            "regions": gpd.GeoDataFrame({"ISO3": ["USA", "MEX", "GTM"]}),
        }
        self.tables: dict[str, pd.DataFrame] = {}
        self.logger = logging.getLogger("test_currency_conversion")

    def set_table(self, df: pd.DataFrame, name: str) -> None:
        self.tables[name] = df


def _make_fx_table(rates: dict[str, float]) -> pd.DataFrame:
    """Build a mock DataFrame matching FRANKFURTER.read() output indexed by iso3.

    Args:
        rates: Mapping from 3-letter ISO country codes to FX rates relative to USD.

    Returns:
        A mock DataFrame indexed by 'iso3' matching FRANKFURTER.read() output.
    """
    return pd.DataFrame(
        {
            "country": list(rates.keys()),
            "currency": ["USD" if k == "USA" else "LCU" for k in rates],
            "date": ["2020-01-31"] * len(rates),
            "base": ["USD"] * len(rates),
            "rate": list(rates.values()),
        },
        index=pd.Index(list(rates.keys()), name="iso3"),
    )


def test_setup_income_distribution_converts_lcu_and_donor_incomes_to_usd(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Verify LCU incomes convert to USD using each source/donor country's January 2020 FX rate."""
    np.random.seed(42)

    # USA (2021, USD), MEX (2020, MXN), GTM missing -> uses donor MEX (2020, MXN)
    oecd_df = pd.DataFrame(
        [
            {
                "REF_AREA": "USA",
                "STATISTICAL_OPERATION": "MEAN",
                "TIME_PERIOD": 2021,
                "OBS_VALUE": 60_000.0,
            },
            {
                "REF_AREA": "USA",
                "STATISTICAL_OPERATION": "MEDIAN",
                "TIME_PERIOD": 2021,
                "OBS_VALUE": 45_000.0,
            },
            {
                "REF_AREA": "MEX",
                "STATISTICAL_OPERATION": "MEAN",
                "TIME_PERIOD": 2020,
                "OBS_VALUE": 200_000.0,
            },
            {
                "REF_AREA": "MEX",
                "STATISTICAL_OPERATION": "MEDIAN",
                "TIME_PERIOD": 2020,
                "OBS_VALUE": 140_000.0,
            },
        ]
    )
    gdl_gdf = gpd.GeoDataFrame(
        {"iso_code": ["USA", "MEX", "GTM"]},
        geometry=[box(0, 0, 1, 1)] * 3,
        crs="EPSG:4326",
    )
    fx_df = _make_fx_table({"USA": 1.0, "MEX": 20.0, "GTM": 7.7})

    monkeypatch.setattr(
        agents_module,
        "setup_donor_countries",
        lambda *args, **kwargs: {"GTM": "MEX"},
    )

    catalog = _DummyDataCatalog(oecd_df=oecd_df, gdl_gdf=gdl_gdf, fx_df=fx_df)
    model = _DummyModel(catalog)
    model.setup_income_distribution_parameters()

    params = model.tables["income/distribution_parameters"]
    dist = model.tables["income/national_distribution"]

    # USA: 1.0 USD/USD -> unchanged
    assert params.loc["MEAN", "USA"] == pytest.approx(60_000.0)
    assert params.loc["MEDIAN", "USA"] == pytest.approx(45_000.0)

    # MEX: 200,000 MXN / 20.0 = $10,000 USD; 140,000 MXN / 20.0 = $7,000 USD
    assert params.loc["MEAN", "MEX"] == pytest.approx(10_000.0)
    assert params.loc["MEDIAN", "MEX"] == pytest.approx(7_000.0)

    # GTM (donor=MEX): MUST divide by MEX's 20.0 MXN/USD rate (NOT GTM's 7.7 GTQ/USD rate!)
    assert params.loc["MEAN", "GTM"] == pytest.approx(10_000.0)
    assert params.loc["MEDIAN", "GTM"] == pytest.approx(7_000.0)

    # Synthetic distributions have 15,000 sorted int32 draws in USD
    assert dist.shape == (15_000, 3)
    assert np.median(dist["MEX"]) == pytest.approx(7_000.0, rel=0.05)
    assert np.median(dist["GTM"]) == pytest.approx(7_000.0, rel=0.05)

    # FX adapter called once with base="USD"
    assert len(catalog.fx_calls) == 1
    assert catalog.fx_calls[0] == {"base": "USD"}


def test_setup_income_distribution_raises_on_missing_fx_rate(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Raise ValueError when a source country has NaN or non-positive USD FX rate."""
    oecd_df = pd.DataFrame(
        [
            {
                "REF_AREA": "MEX",
                "STATISTICAL_OPERATION": "MEAN",
                "TIME_PERIOD": 2020,
                "OBS_VALUE": 200_000.0,
            },
            {
                "REF_AREA": "MEX",
                "STATISTICAL_OPERATION": "MEDIAN",
                "TIME_PERIOD": 2020,
                "OBS_VALUE": 140_000.0,
            },
        ]
    )
    gdl_gdf = gpd.GeoDataFrame(
        {"iso_code": ["MEX"]},
        geometry=[box(0, 0, 1, 1)],
        crs="EPSG:4326",
    )
    fx_df = _make_fx_table({"MEX": np.nan})

    monkeypatch.setattr(
        agents_module, "setup_donor_countries", lambda *args, **kwargs: {}
    )

    catalog = _DummyDataCatalog(oecd_df=oecd_df, gdl_gdf=gdl_gdf, fx_df=fx_df)
    model = _DummyModel(catalog)

    with pytest.raises(ValueError, match="USD exchange rate for MEX"):
        model.setup_income_distribution_parameters()
