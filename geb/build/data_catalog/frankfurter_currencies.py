"""Frankfurter FX rate adapter mapped to 3-letter ISO country codes."""

from __future__ import annotations

from typing import Any

import pandas as pd
import requests

from .base import Adapter


class FRANKFURTER(Adapter):
    """Adapter for Frankfurter v2 exchange rates (January 2020) mapped to 3-letter ISO country codes."""

    BASE_URL = "https://api.frankfurter.dev/v2/rates"
    COUNTRY_CODES_URL = "https://raw.githubusercontent.com/datasets/country-codes/refs/heads/main/data/country-codes.csv"
    FIXED_DATE = "2020-01-31"
    FIXED_GROUP = "month"

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        """Initialize the Frankfurter currency adapter."""
        super().__init__(*args, **kwargs)
        self.url = self.BASE_URL
        self.country_codes_url = self.COUNTRY_CODES_URL
        self.base_currency = "USD"

    def _load_country_currency_map(self) -> pd.DataFrame:
        """Load 3-letter country ISO to ISO 4217 currency mapping from datasets/country-codes.

        Returns:
            A DataFrame with columns ['iso3', 'country', 'currency'] deduplicated by 'iso3'.
        """
        df = pd.read_csv(
            self.country_codes_url,
            usecols=[
                "ISO3166-1-Alpha-3",
                "CLDR display name",
                "ISO4217-currency_alphabetic_code",
            ],
            keep_default_na=False,
        ).rename(
            columns={
                "ISO3166-1-Alpha-3": "iso3",
                "CLDR display name": "country",
                "ISO4217-currency_alphabetic_code": "currency",
            }
        )

        df["iso3"] = df["iso3"].str.strip()
        df["currency"] = df["currency"].str.split(",").str[0].str.strip()

        df = df[(df["iso3"] != "") & (df["currency"] != "")].drop_duplicates(
            subset=["iso3"]
        )
        return df

    def fetch(
        self,
        url: str = BASE_URL,
        base: str = "USD",
        country_codes_url: str = COUNTRY_CODES_URL,
    ) -> FRANKFURTER:
        """Fetch January 2020 FX rates and save the ISO-3 mapped table to `self.path`.

        Args:
            url: Base URL for the Frankfurter v2 rates endpoint.
            base: Default base currency code (e.g., "USD" or "EUR").
            country_codes_url: URL or local path to the country-codes CSV.

        Returns:
            The current instance of the FRANKFURTER adapter.

        Raises:
            ValueError: If the Frankfurter API returns an empty response.
        """
        self.url = url
        self.base_currency = base.upper()
        self.country_codes_url = country_codes_url

        if not self.is_ready:
            params = {
                "date": self.FIXED_DATE,
                "base": self.base_currency.lower(),
                "group": self.FIXED_GROUP,
            }
            resp = requests.get(self.url, params=params, timeout=30)
            resp.raise_for_status()
            if not resp.text.strip():
                raise ValueError(
                    f"Empty response from Frankfurter API ({resp.url}) — "
                    "ensure fetch() runs on a node with internet access."
                )

            df_rates = pd.DataFrame(resp.json())
            self_date = (
                df_rates["date"].max() if not df_rates.empty else self.FIXED_DATE
            )
            self_rows = pd.DataFrame(
                {
                    "date": [self_date],
                    "base": [self.base_currency],
                    "quote": [self.base_currency],
                    "rate": [1.0],
                }
            )
            df_rates = pd.concat(
                [df_rates, self_rows], ignore_index=True
            ).drop_duplicates(subset=["quote"], keep="first")

            df_countries = self._load_country_currency_map()
            df_merged = (
                df_countries.merge(
                    df_rates, left_on="currency", right_on="quote", how="left"
                )
                .drop(columns=["quote"])
                .set_index("iso3")
                .sort_index()
            )
            self.path.parent.mkdir(parents=True, exist_ok=True)
            df_merged.to_csv(self.path)

        return self

    def read(self, base: str | None = None, **kwargs: Any) -> pd.DataFrame:
        """Read the cached January 2020 ISO-3 FX rate table from `self.path`.

        Args:
            base: Target base currency code (e.g., "USD" or "EUR"). Overrides `fetch(base=...)` if provided.
            **kwargs: Additional keyword arguments (unused).

        Returns:
            A DataFrame indexed by 'iso3' with columns ['country', 'currency', 'date', 'base', 'rate'].

        Raises:
            ValueError: If the requested `base` currency is not found in the cached FX table.
        """
        df = pd.read_csv(self.path, index_col="iso3", keep_default_na=False)
        df["rate"] = pd.to_numeric(df["rate"], errors="coerce")
        if base is not None and base.upper() != self.base_currency:
            target_curr = base.upper()
            matching = df.loc[df["currency"] == target_curr, "rate"].dropna()
            if matching.empty:
                raise ValueError(
                    f"Base currency {target_curr!r} not found in cached FX table."
                )
            df["rate"] = df["rate"] / float(matching.iloc[0])
            df["base"] = target_curr
        return df
