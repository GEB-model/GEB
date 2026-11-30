"""Tests for the Frankfurter currency exchange rate data catalog adapter."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import pytest

from geb.build.data_catalog import frankfurter_currencies as ff_module
from geb.build.data_catalog.frankfurter_currencies import FRANKFURTER


def _adapter(path: Path) -> FRANKFURTER:
    """Create an adapter whose data path points to a temporary file.

    Args:
        path: Temporary CSV file path used as the adapter cache path.

    Returns:
        An initialized adapter configured with the supplied cache path.
    """

    class TemporaryFRANKFURTER(FRANKFURTER):
        @property
        def path(self) -> Path:
            """Return the temporary file path used by this test adapter."""
            return path

    adapter = TemporaryFRANKFURTER.__new__(TemporaryFRANKFURTER)
    FRANKFURTER.__init__(adapter)
    return adapter


def _sample_country_csv(tmp_path: Path) -> Path:
    """Write a minimal country-codes CSV fixture matching datasets/country-codes.

    Args:
        tmp_path: Temporary directory where the CSV will be created.

    Returns:
        Path to the temporary CSV file.
    """
    csv_path = tmp_path / "country-codes.csv"
    df = pd.DataFrame(
        {
            "ISO3166-1-Alpha-3": [
                "USA",
                "DEU",
                "FRA",
                "GBR",
                "JPN",
                "BTN",
                "NAM",
                "ATA",
            ],
            "CLDR display name": [
                "United States",
                "Germany",
                "France",
                "United Kingdom",
                "Japan",
                "Bhutan",
                "Namibia",
                "Antarctica",
            ],
            "ISO4217-currency_alphabetic_code": [
                "USD",
                "EUR",
                "EUR",
                "GBP",
                "JPY",
                "BTN,INR",
                "NAD",
                "",
            ],
        }
    )
    df.to_csv(csv_path, index=False)
    return csv_path


class _DummyResponse:
    """Minimal mock HTTP response object for requests.get."""

    def __init__(self, payload: list[dict[str, Any]], status_code: int = 200) -> None:
        self._payload = payload
        self.status_code = status_code
        self.url = "https://frankfurter.dev"

    @property
    def text(self) -> str:
        """Return non-empty text when payload is non-empty."""
        return "ok" if self._payload else ""

    def raise_for_status(self) -> None:
        """Raise an error if status_code indicates failure.

        Raises:
            RuntimeError: If `status_code` is 400 or greater.
        """
        if self.status_code >= 400:
            raise RuntimeError(f"HTTP {self.status_code}")

    def json(self) -> list[dict[str, Any]]:
        """Return the mocked JSON payload.

        Returns:
            The mocked JSON list of exchange rate records.
        """
        return self._payload


def test_fetch_caches_january_2020_usd_rates_and_skips_repeat_http_calls(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify fetch() writes the ISO-3 FX table to self.path and reuses cache on subsequent calls."""
    csv_path = _sample_country_csv(tmp_path)
    cache_file = tmp_path / "cache" / "frankfurter_usd_2020_01.csv"
    adapter = _adapter(cache_file)

    calls: list[dict[str, Any]] = []

    def fake_get(url: str, params: dict[str, str], timeout: int = 30) -> _DummyResponse:
        calls.append({"url": url, "params": params})
        return _DummyResponse(
            [
                {"date": "2020-01-31", "base": "USD", "quote": "EUR", "rate": 0.90559},
                {"date": "2020-01-31", "base": "USD", "quote": "GBP", "rate": 0.76358},
                {"date": "2020-01-31", "base": "USD", "quote": "JPY", "rate": 108.96},
                {"date": "2020-01-31", "base": "USD", "quote": "BTN", "rate": 71.43},
                {"date": "2020-01-31", "base": "USD", "quote": "NAD", "rate": 14.7644},
            ]
        )

    monkeypatch.setattr(ff_module.requests, "get", fake_get)

    returned = adapter.fetch(country_codes_url=str(csv_path))
    assert returned is adapter
    assert cache_file.exists()
    assert len(calls) == 1
    assert calls[0]["params"] == {"date": "2020-01-31", "base": "usd", "group": "month"}

    # Second fetch() must use the cached file on disk without making another HTTP request
    adapter.fetch(country_codes_url=str(csv_path))
    assert len(calls) == 1

    result = adapter.read(base="USD")
    assert result.index.name == "iso3"
    assert "ATA" not in result.index
    assert result.loc["USA", "rate"] == pytest.approx(1.0)
    assert result.loc["DEU", "rate"] == pytest.approx(0.90559)
    assert result.loc["BTN", "currency"] == "BTN"
    assert result.loc["BTN", "rate"] == pytest.approx(71.43)
    assert result.loc["NAM", "rate"] == pytest.approx(14.7644)


def test_read_re_bases_cached_rates_to_eur_offline(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify read(base='EUR') converts cached USD rates to EUR offline."""
    csv_path = _sample_country_csv(tmp_path)
    cache_file = tmp_path / "frankfurter_usd_2020_01.csv"
    adapter = _adapter(cache_file)

    monkeypatch.setattr(
        ff_module.requests,
        "get",
        lambda *args, **kwargs: _DummyResponse(
            [
                {"date": "2020-01-31", "base": "USD", "quote": "EUR", "rate": 0.90559},
                {"date": "2020-01-31", "base": "USD", "quote": "GBP", "rate": 0.76358},
            ]
        ),
    )

    adapter.fetch(country_codes_url=str(csv_path))

    # Block network during read() to prove offline compute-node compatibility
    monkeypatch.setattr(
        ff_module.requests,
        "get",
        lambda *args, **kwargs: (_ for _ in ()).throw(
            AssertionError("Network called in read()")
        ),
    )

    result_eur = adapter.read(base="EUR")
    assert result_eur.loc["DEU", "rate"] == pytest.approx(1.0)
    assert result_eur.loc["FRA", "rate"] == pytest.approx(1.0)
    assert result_eur.loc["USA", "rate"] == pytest.approx(1.0 / 0.90559)
    assert result_eur.loc["GBR", "rate"] == pytest.approx(0.76358 / 0.90559)
    assert np.isnan(result_eur.loc["BTN", "rate"])


def test_fetch_propagates_http_errors(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Raise when the Frankfurter endpoint returns a non-200 status."""
    csv_path = _sample_country_csv(tmp_path)
    cache_file = tmp_path / "frankfurter_usd_2020_01.csv"
    adapter = _adapter(cache_file)

    monkeypatch.setattr(
        ff_module.requests,
        "get",
        lambda *args, **kwargs: _DummyResponse([], status_code=503),
    )

    with pytest.raises(RuntimeError, match="HTTP 503"):
        adapter.fetch(country_codes_url=str(csv_path))
