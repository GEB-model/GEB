"""Tests for the Reporter module utilities in GEB."""

import datetime
from pathlib import Path
from typing import Any

import numpy as np
import pytest
from dateutil.relativedelta import relativedelta

from geb.reporter import create_time_array


def _to_datetimes(time_array: np.ndarray) -> list[datetime.datetime]:
    """Convert an int64 Unix-seconds array back to a list of datetime objects.

    Returns:
        List of datetime objects corresponding to each Unix-second timestamp.
    """
    return [
        datetime.datetime.fromtimestamp(int(t), tz=datetime.UTC).replace(tzinfo=None)
        for t in time_array
    ]


class TestDailyFrequency:
    """Tests for every-day reporting frequency."""

    def test_daily_no_substeps(self) -> None:
        """Verify that a 10-day range produces 10 daily entries."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 10)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        assert len(dts) == 10
        assert dts[0] == start
        assert dts[-1] == end
        # Check uniform 1-day spacing
        for i in range(1, len(dts)):
            assert dts[i] - dts[i - 1] == datetime.timedelta(days=1)

    def test_daily_single_day(self) -> None:
        """Verify that start == end yields exactly one entry."""
        start = datetime.datetime(2021, 6, 15)
        end = datetime.datetime(2021, 6, 15)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        result = create_time_array(start, end, timestep, conf)

        assert len(result) == 1
        assert _to_datetimes(result)[0] == start

    def test_daily_with_substeps(self) -> None:
        """Verify that substeps subdivide each day evenly at interval midpoints.

        With timestep=1 day and substeps=4 (6h interval), each day should contribute 4
        midpoint entries at 3h, 9h, 15h, and 21h.
        """
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 3)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}
        substeps = 4

        result = create_time_array(start, end, timestep, conf, substeps=substeps)

        dts = _to_datetimes(result)
        # 3 days × 4 substeps = 12 entries
        assert len(dts) == 12
        assert dts[0] == datetime.datetime(2020, 1, 1, 3, 0, 0)
        assert dts[1] == datetime.datetime(2020, 1, 1, 9, 0, 0)
        assert dts[2] == datetime.datetime(2020, 1, 1, 15, 0, 0)
        assert dts[3] == datetime.datetime(2020, 1, 1, 21, 0, 0)
        assert dts[4] == datetime.datetime(2020, 1, 2, 3, 0, 0)
        assert dts[-1] == datetime.datetime(2020, 1, 3, 21, 0, 0)

    def test_daily_with_hourly_substeps_midpoint(self) -> None:
        """Verify that 24 hourly substeps per day are centered at HH:30:00."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 1)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        result = create_time_array(start, end, timestep, conf, substeps=24)

        dts = _to_datetimes(result)
        assert len(dts) == 24
        assert dts[0] == datetime.datetime(2020, 1, 1, 0, 30, 0)
        assert dts[1] == datetime.datetime(2020, 1, 1, 1, 30, 0)
        assert dts[23] == datetime.datetime(2020, 1, 1, 23, 30, 0)

    def test_daily_with_relativedelta_timestep(self) -> None:
        """Verify that a relativedelta(days=1) timestep produces correct daily entries."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 5)
        timestep = relativedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        assert len(dts) == 5
        assert dts[0] == start
        assert dts[-1] == end


class TestMonthlyFrequency:
    """Tests for every-month reporting frequency."""

    def test_monthly_first_of_month(self) -> None:
        """Verify that the first of each month is captured across a 3-month span."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 3, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "month", "day": 1}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        assert len(dts) == 3
        assert dts[0] == datetime.datetime(2020, 1, 1)
        assert dts[1] == datetime.datetime(2020, 2, 1)
        assert dts[2] == datetime.datetime(2020, 3, 1)

    def test_monthly_mid_month(self) -> None:
        """Verify mid-month day is captured for each month in range."""
        start = datetime.datetime(2020, 1, 15)
        end = datetime.datetime(2020, 4, 20)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "month", "day": 15}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        assert len(dts) == 4
        expected = [
            datetime.datetime(2020, 1, 15),
            datetime.datetime(2020, 2, 15),
            datetime.datetime(2020, 3, 15),
            datetime.datetime(2020, 4, 15),
        ]
        assert dts == expected

    def test_monthly_day_31_skips_short_months(self) -> None:
        """Verify that day-31 entries are skipped for months with fewer than 31 days."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 4, 30)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "month", "day": 31}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        # Only January (31 days) and March (31 days) qualify; February and April do not
        assert len(dts) == 2
        assert dts[0] == datetime.datetime(2020, 1, 31)
        assert dts[1] == datetime.datetime(2020, 3, 31)

    def test_monthly_substeps_raises(self) -> None:
        """Verify that substeps with monthly frequency raises ValueError."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 3, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "month", "day": 1}}

        with pytest.raises(ValueError, match="Substeps not supported for monthly"):
            create_time_array(start, end, timestep, conf, substeps=4)


class TestYearlyFrequency:
    """Tests for every-year reporting frequency."""

    def test_yearly_basic(self) -> None:
        """Verify that a specific month/day is captured once per year."""
        start = datetime.datetime(2018, 1, 1)
        end = datetime.datetime(2021, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "year", "month": 6, "day": 15}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        assert len(dts) == 4
        for year, dt in zip(range(2018, 2022), dts):
            assert dt == datetime.datetime(year, 6, 15)

    def test_yearly_partial_range(self) -> None:
        """Verify that dates outside [start, end] are excluded."""
        start = datetime.datetime(2020, 7, 1)
        end = datetime.datetime(2022, 5, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "year", "month": 6, "day": 15}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        # 2020-06-15 is before start; 2022-06-15 is after end
        assert len(dts) == 1
        assert dts[0] == datetime.datetime(2021, 6, 15)

    def test_yearly_leap_day_skipped_in_non_leap_year(self) -> None:
        """Verify that Feb-29 is skipped in non-leap years."""
        start = datetime.datetime(2019, 1, 1)
        end = datetime.datetime(2024, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "year", "month": 2, "day": 29}}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        # Only 2020 and 2024 are leap years in the range
        assert len(dts) == 2
        assert dts[0] == datetime.datetime(2020, 2, 29)
        assert dts[1] == datetime.datetime(2024, 2, 29)

    def test_yearly_substeps_raises(self) -> None:
        """Verify that substeps with yearly frequency raises ValueError."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2022, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "year", "month": 6, "day": 15}}

        with pytest.raises(ValueError, match="Substeps not supported for yearly"):
            create_time_array(start, end, timestep, conf, substeps=4)


class TestInitialFinalFrequency:
    """Tests for 'initial' and 'final' reporting frequencies."""

    def test_initial_frequency(self) -> None:
        """Verify that initial frequency yields exactly the start datetime."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": "initial"}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        assert len(dts) == 1
        assert dts[0] == start

    def test_final_frequency(self) -> None:
        """Verify that final frequency yields exactly the end datetime."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": "final"}

        result = create_time_array(start, end, timestep, conf)

        dts = _to_datetimes(result)
        assert len(dts) == 1
        assert dts[0] == end

    def test_initial_substeps_raises(self) -> None:
        """Verify that substeps with initial frequency raises ValueError."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": "initial"}

        with pytest.raises(ValueError, match="Substeps not supported for initial"):
            create_time_array(start, end, timestep, conf, substeps=4)

    def test_final_substeps_raises(self) -> None:
        """Verify that substeps with final frequency raises ValueError."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": "final"}

        with pytest.raises(ValueError, match="Substeps not supported for final"):
            create_time_array(start, end, timestep, conf, substeps=4)


class TestOutputArrayProperties:
    """Tests for return value type and encoding."""

    def test_values_are_unix_seconds(self) -> None:
        """Verify that the values are Unix timestamps in seconds."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 3)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        result = create_time_array(start, end, timestep, conf)

        expected_unix = [
            int(np.datetime64("2020-01-01", "s").astype(np.int64)),
            int(np.datetime64("2020-01-02", "s").astype(np.int64)),
            int(np.datetime64("2020-01-03", "s").astype(np.int64)),
        ]
        np.testing.assert_array_equal(result, expected_unix)

    def test_invalid_frequency_raises(self) -> None:
        """Verify that an unrecognised frequency string raises ValueError."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": "weekly"}

        with pytest.raises(ValueError, match="Frequency weekly not recognized"):
            create_time_array(start, end, timestep, conf)

    def test_invalid_every_value_raises(self) -> None:
        """Verify that an unrecognised 'every' value raises ValueError."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 12, 31)
        timestep = datetime.timedelta(days=1)
        conf = {"frequency": {"every": "week"}}

        with pytest.raises(ValueError, match="not recognized"):
            create_time_array(start, end, timestep, conf)


class TestCachingAndReadOnly:
    """Tests for result caching and the read-only guarantee."""

    def test_repeated_call_returns_same_values(self) -> None:
        """Verify that two calls with identical arguments return identical arrays."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 10)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        first = create_time_array(start, end, timestep, conf)
        second = create_time_array(start, end, timestep, conf)

        np.testing.assert_array_equal(first, second)

    def test_repeated_call_returns_view_not_same_object(self) -> None:
        """Verify that each call returns a distinct view, not the cached array itself.

        If the same object were returned, a writeable flag set on it by one
        caller would affect every subsequent caller.
        """
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 5)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        first = create_time_array(start, end, timestep, conf)
        second = create_time_array(start, end, timestep, conf)

        assert first is not second

    def test_returned_array_is_readonly(self) -> None:
        """Verify that the returned array (and cached base) are not writeable."""
        start = datetime.datetime(2020, 1, 1)
        end = datetime.datetime(2020, 1, 5)
        timestep = datetime.timedelta(days=1)
        conf: dict = {"frequency": {"every": "day"}}

        result = create_time_array(start, end, timestep, conf)

        assert not result.flags.writeable


class TestSpecialExportersSingleFile:
    """Tests verifying single parquet file export for special exporters and error handling."""

    def test_discharge_stations_export_individual_files(self, tmp_path: Path) -> None:
        """Verify that discharge validation stations export as individual files with attributes preserved."""
        from unittest.mock import MagicMock

        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import Point

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "_discharge_stations": True,
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        stations_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "snapped_grid_pixel_xy": [[10, 20], [30, 40]],
                "snapped_grid_pixel_lonlat": [[5.1, 52.1], [5.2, 52.2]],
                "GEB_upstream_area_from_grid": [1000.0, 2000.0],
            },
            index=[101, 102],
            geometry=[Point(5.1, 52.1), Point(5.2, 52.2)],
        )
        stations_file: Path = tmp_path / "stations.geoparquet"
        stations_gdf.to_parquet(stations_file)
        model.files = {"geom": {"discharge/discharge_snapped_locations": stations_file}}

        reporter: Reporter = Reporter(model, report_dir, clean=True)
        routing_reporters: dict = reporter.variables_to_report["hydrology.routing"]
        assert "discharge_hourly_m3_per_s_101" in routing_reporters
        assert "_group" not in routing_reporters["discharge_hourly_m3_per_s_101"]

        time_array: np.ndarray = np.array([1609459200, 1609462800], dtype=np.int64)
        routing_reporters["discharge_hourly_m3_per_s_101"]["_time_array"] = time_array
        routing_reporters["discharge_hourly_m3_per_s_101"]["_data_array"] = np.array(
            [10.5, 11.0], dtype=np.float32
        )
        routing_reporters["discharge_hourly_m3_per_s_102"]["_time_array"] = time_array
        routing_reporters["discharge_hourly_m3_per_s_102"]["_data_array"] = np.array(
            [20.5, 21.0], dtype=np.float32
        )

        reporter.finalize()

        file_101: Path = (
            report_dir / "hydrology.routing" / "discharge_hourly_m3_per_s_101.parquet"
        )
        file_102: Path = (
            report_dir / "hydrology.routing" / "discharge_hourly_m3_per_s_102.parquet"
        )
        assert file_101.exists()
        assert file_102.exists()

        df_101: pd.DataFrame = pd.read_parquet(file_101)
        assert list(df_101.columns) == ["discharge_hourly_m3_per_s_101"]
        assert df_101.attrs["station_location"]["pixel_xy"] == [10, 20]

    def test_grouped_variables_export_single_file(self, tmp_path: Path) -> None:
        """Verify that variables with _group export into a single consolidated parquet file."""
        from unittest.mock import MagicMock

        import pandas as pd

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "hydrology.routing": {
                    "retention_basin_discharge_m3_per_s_1": {
                        "varname": "grid.var.discharge_m3_s_per_substep",
                        "type": "grid",
                        "function": "sample_xy,0,0",
                        "substeps": 24,
                        "_group": "retention_basin_discharge_m3_per_s",
                        "_group_key": "1",
                    },
                    "retention_basin_discharge_m3_per_s_2": {
                        "varname": "grid.var.discharge_m3_s_per_substep",
                        "type": "grid",
                        "function": "sample_xy,0,0",
                        "substeps": 24,
                        "_group": "retention_basin_discharge_m3_per_s",
                        "_group_key": "2",
                    },
                },
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        model.files = {}

        reporter: Reporter = Reporter(model, report_dir, clean=True)
        routing_reporters: dict = reporter.variables_to_report["hydrology.routing"]

        time_array: np.ndarray = np.array([1609459200, 1609462800], dtype=np.int64)
        routing_reporters["retention_basin_discharge_m3_per_s_1"]["_time_array"] = (
            time_array
        )
        routing_reporters["retention_basin_discharge_m3_per_s_1"]["_data_array"] = (
            np.array([1.0, 2.0], dtype=np.float32)
        )
        routing_reporters["retention_basin_discharge_m3_per_s_2"]["_time_array"] = (
            time_array
        )
        routing_reporters["retention_basin_discharge_m3_per_s_2"]["_data_array"] = (
            np.array([3.0, 4.0], dtype=np.float32)
        )

        reporter.finalize()

        output_file: Path = (
            report_dir
            / "hydrology.routing"
            / "retention_basin_discharge_m3_per_s.parquet"
        )
        assert output_file.exists()
        assert not (
            report_dir
            / "hydrology.routing"
            / "retention_basin_discharge_m3_per_s_1.parquet"
        ).exists()

        df: pd.DataFrame = pd.read_parquet(output_file)
        assert list(df.columns) == ["1", "2"]
        assert len(df) == 2

    def test_grouped_variables_with_extra_attributes_raises(
        self, tmp_path: Path
    ) -> None:
        """Verify that having extra_attributes on a grouped variable raises a clear ValueError."""
        from unittest.mock import MagicMock

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "hydrology.routing": {
                    "test_var": {
                        "varname": "var.test",
                        "type": "grid",
                        "function": "sample_xy,0,0",
                        "_group": "test_group",
                        "_group_key": "k1",
                        "extra_attributes": {"key": "value"},
                    }
                },
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        model.files = {}

        reporter: Reporter = Reporter(model, report_dir, clean=True)
        rep = reporter.variables_to_report["hydrology.routing"]["test_var"]
        rep["_time_array"] = np.array([1609459200], dtype=np.int64)
        rep["_data_array"] = np.array([1.0], dtype=np.float32)

        with pytest.raises(
            ValueError,
            match="Exporting grouped variables to a single parquet file does not support extra_attributes",
        ):
            reporter.finalize()

    def test_grouped_variables_missing_group_key_raises(self, tmp_path: Path) -> None:
        """Verify that a grouped variable without _group_key raises KeyError."""
        from unittest.mock import MagicMock

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "hydrology.routing": {
                    "test_var": {
                        "varname": "var.test",
                        "type": "grid",
                        "function": "sample_xy,0,0",
                        "_group": "test_group",
                    }
                },
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        model.files = {}

        reporter: Reporter = Reporter(model, report_dir, clean=True)
        rep = reporter.variables_to_report["hydrology.routing"]["test_var"]
        rep["_time_array"] = np.array([1609459200], dtype=np.int64)
        rep["_data_array"] = np.array([1.0], dtype=np.float32)

        with pytest.raises(
            KeyError,
            match="missing required '_group_key'",
        ):
            reporter.finalize()

    def test_geodataframe_export_whole(self, tmp_path: Path) -> None:
        """Verify that a whole GeoDataFrame variable is exported to a geoparquet file with time column."""
        import datetime
        from unittest.mock import MagicMock

        import geopandas as gpd
        from shapely.geometry import LineString

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "hydrology.routing": {
                    "bankfull_depths_m": {
                        "varname": "var.rivers",
                        "type": "geodataframe",
                        "function": None,
                        "frequency": {"every": "year", "month": 1, "day": 1},
                    }
                },
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        model.files = {}
        model.current_time = datetime.datetime(2020, 1, 1)

        reporter: Reporter = Reporter(model, report_dir, clean=True)

        rivers_gdf_y1: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {"depth": [1.5, 2.0], "width": [10.0, 15.0]},
            index=[1, 2],
            geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 2)])],
            crs="EPSG:4326",
        )
        conf = reporter.variables_to_report["hydrology.routing"]["bankfull_depths_m"]
        reporter.process_value(
            "hydrology.routing", "bankfull_depths_m", rivers_gdf_y1, conf
        )

        model.current_time = datetime.datetime(2021, 1, 1)
        rivers_gdf_y2: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {"depth": [1.6, 2.1], "width": [10.0, 15.0]},
            index=[1, 2],
            geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 2)])],
            crs="EPSG:4326",
        )
        reporter.process_value(
            "hydrology.routing", "bankfull_depths_m", rivers_gdf_y2, conf
        )

        reporter.finalize()

        output_file: Path = (
            report_dir / "hydrology.routing" / "bankfull_depths_m.geoparquet"
        )
        assert output_file.exists()
        assert not (
            report_dir / "hydrology.routing" / "bankfull_depths_m.zarr"
        ).exists()
        gdf_res: gpd.GeoDataFrame = gpd.read_parquet(output_file)
        assert len(gdf_res) == 4
        assert "time" in gdf_res.columns
        assert gdf_res.crs.to_epsg() == 4326

    def test_dataframe_export_whole(self, tmp_path: Path) -> None:
        """Verify that a whole DataFrame variable is exported to a parquet file with time column and without an empty zarr directory."""
        import datetime
        from unittest.mock import MagicMock

        import pandas as pd

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "economy": {
                    "firm_data": {
                        "varname": "var.firms",
                        "type": "dataframe",
                        "function": None,
                        "frequency": {"every": "year", "month": 1, "day": 1},
                    }
                },
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        model.files = {}
        model.current_time = datetime.datetime(2020, 1, 1)

        reporter: Reporter = Reporter(model, report_dir, clean=True)

        df_y1: pd.DataFrame = pd.DataFrame(
            {"revenue": [100.0, 200.0], "capital": [50.0, 75.0]},
            index=[1, 2],
        )
        conf: dict = reporter.variables_to_report["economy"]["firm_data"]
        reporter.process_value("economy", "firm_data", df_y1, conf)

        model.current_time = datetime.datetime(2021, 1, 1)
        df_y2: pd.DataFrame = pd.DataFrame(
            {"revenue": [110.0, 220.0], "capital": [55.0, 80.0]},
            index=[1, 2],
        )
        reporter.process_value("economy", "firm_data", df_y2, conf)

        reporter.finalize()

        output_file: Path = report_dir / "economy" / "firm_data.parquet"
        assert output_file.exists()
        assert not (report_dir / "economy" / "firm_data.zarr").exists()
        df_res: pd.DataFrame = pd.read_parquet(output_file)
        assert len(df_res) == 4
        assert "time" in df_res.columns

    def test_geodataframe_rejects_plain_dataframe(self, tmp_path: Path) -> None:
        """Verify that a report configured as geodataframe rejects a plain DataFrame.

        Args:
            tmp_path: Pytest temporary directory fixture.
        """
        import datetime
        from unittest.mock import MagicMock

        import pandas as pd
        import pytest

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "hydrology.routing": {
                    "bankfull_depths_m": {
                        "varname": "var.rivers",
                        "type": "geodataframe",
                        "function": None,
                        "frequency": {"every": "year", "month": 1, "day": 1},
                    }
                },
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        model.files = {}
        model.current_time = datetime.datetime(2020, 1, 1)

        reporter: Reporter = Reporter(model, report_dir, clean=True)
        plain_df: pd.DataFrame = pd.DataFrame(
            {"depth": [1.5, 2.0], "width": [10.0, 15.0]},
            index=[1, 2],
        )
        conf: dict = reporter.variables_to_report["hydrology.routing"][
            "bankfull_depths_m"
        ]

        with pytest.raises(ValueError, match="must be a GeoDataFrame"):
            reporter.process_value(
                "hydrology.routing", "bankfull_depths_m", plain_df, conf
            )

    def test_geodataframe_export_sample_loc(self, tmp_path: Path) -> None:
        """Verify that sample_loc extracts scalar values from a GeoDataFrame into time series."""
        import datetime
        from unittest.mock import MagicMock

        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import Point

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "hydrology.routing": {
                    "bankfull_depth_station_101": {
                        "varname": "var.rivers",
                        "type": "geodataframe",
                        "function": "sample_loc,1,depth",
                        "frequency": {"every": "year", "month": 1, "day": 1},
                    }
                },
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        model.files = {}
        model.current_time = datetime.datetime(2020, 1, 1)
        model.simulation_end = datetime.datetime(2021, 1, 1)
        model.timestep_length = datetime.timedelta(days=1)

        reporter: Reporter = Reporter(model, report_dir, clean=True)

        rivers_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {"depth": [2.5]},
            index=[1],
            geometry=[Point(0, 0)],
            crs="EPSG:4326",
        )
        conf = reporter.variables_to_report["hydrology.routing"][
            "bankfull_depth_station_101"
        ]
        reporter.process_value(
            "hydrology.routing", "bankfull_depth_station_101", rivers_gdf, conf
        )

        model.current_time = datetime.datetime(2021, 1, 1)
        rivers_gdf_y2: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {"depth": [2.8]},
            index=[1],
            geometry=[Point(0, 0)],
            crs="EPSG:4326",
        )
        reporter.process_value(
            "hydrology.routing", "bankfull_depth_station_101", rivers_gdf_y2, conf
        )

        reporter.finalize()

        output_file: Path = (
            report_dir / "hydrology.routing" / "bankfull_depth_station_101.parquet"
        )
        assert output_file.exists()
        df_res: pd.DataFrame = pd.read_parquet(output_file)
        assert len(df_res) == 2
        assert list(df_res["bankfull_depth_station_101"]) == [2.5, 2.8]

    def test_bankfull_depths_special_reporter(self, tmp_path: Path) -> None:
        """Verify that _bankfull_depths configures river and station-level reporters correctly."""
        import datetime
        from unittest.mock import MagicMock

        import geopandas as gpd
        import pandas as pd
        from shapely.geometry import LineString, Point

        from geb.reporter import Reporter

        report_dir: Path = tmp_path / "report"
        model: MagicMock = MagicMock()
        model.config = {
            "report": {
                "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
                "_bankfull_depths": True,
            }
        }
        model.mode = "w"
        model.simulate_hydrology = False
        stations_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            {
                "snapped_river_id": [10, 20],
            },
            index=[101, 102],
            geometry=[Point(5.1, 52.1), Point(5.2, 52.2)],
        )
        stations_file: Path = tmp_path / "stations.geoparquet"
        stations_gdf.to_parquet(stations_file)
        model.files = {"geom": {"discharge/discharge_snapped_locations": stations_file}}
        model.current_time = datetime.datetime(2020, 1, 1)
        model.simulation_end = datetime.datetime(2021, 1, 1)
        model.timestep_length = datetime.timedelta(days=1)

        rivers_data = {
            "depth": [1.5, 2.5],
            "width": [10.0, 20.0],
            "levee_depth": [1.5, 3.5],
            "bankfull_daily_m3_per_s": [50.0, 120.0],
            "floodplain_side_slope_m_per_m": [2.0, 2.0],
        }
        for k in range(10):
            rivers_data[f"floodplain_profile_width_{k}_m"] = [
                15.0 + k * 5.0,
                25.0 + k * 5.0,
            ]
        rivers_gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
            rivers_data,
            index=[10, 20],
            geometry=[LineString([(0, 0), (1, 1)]), LineString([(1, 1), (2, 2)])],
            crs="EPSG:4326",
        )
        model.hydrology.routing.get_active_rivers.return_value = rivers_gdf

        reporter: Reporter = Reporter(model, report_dir, clean=True)
        routing_reps = reporter.variables_to_report["hydrology.routing"]
        assert "bankfull_depths_m" in routing_reps
        # River gauges
        assert "bankfull_depth_yearly_m_101" in routing_reps
        assert "bankfull_width_yearly_m_101" in routing_reps
        assert "bankfull_discharge_yearly_m3_per_s_101" in routing_reps
        assert (
            routing_reps["bankfull_depth_yearly_m_101"]["_group"]
            == "bankfull_depth_yearly_m"
        )
        assert (
            routing_reps["bankfull_discharge_yearly_m3_per_s_101"]["_group"]
            == "bankfull_discharge_yearly_m3_per_s"
        )
        # River segments
        assert "bankfull_depth_river_yearly_m_10" in routing_reps
        assert "bankfull_width_river_yearly_m_10" in routing_reps
        assert "bankfull_discharge_river_yearly_m3_per_s_10" in routing_reps
        assert (
            routing_reps["bankfull_depth_river_yearly_m_10"]["_group"]
            == "bankfull_depth_rivers_yearly_m"
        )
        assert (
            routing_reps["bankfull_discharge_river_yearly_m3_per_s_10"]["_group"]
            == "bankfull_discharge_rivers_yearly_m3_per_s"
        )

        for name, cfg in routing_reps.items():
            reporter.process_value("hydrology.routing", name, rivers_gdf, cfg)

        reporter.finalize()

        assert (
            report_dir / "hydrology.routing" / "bankfull_depths_m.geoparquet"
        ).exists()
        assert (
            report_dir / "hydrology.routing" / "bankfull_depth_yearly_m.parquet"
        ).exists()
        assert (
            report_dir
            / "hydrology.routing"
            / "bankfull_discharge_yearly_m3_per_s.parquet"
        ).exists()
        assert (
            report_dir / "hydrology.routing" / "bankfull_depth_rivers_yearly_m.parquet"
        ).exists()
        assert (
            report_dir
            / "hydrology.routing"
            / "bankfull_discharge_rivers_yearly_m3_per_s.parquet"
        ).exists()

        df_depth = pd.read_parquet(
            report_dir / "hydrology.routing" / "bankfull_depth_yearly_m.parquet"
        )
        assert list(df_depth.columns) == ["101", "102"]
        assert float(df_depth.iloc[0]["101"]) == 1.5

        df_depth_rivers = pd.read_parquet(
            report_dir / "hydrology.routing" / "bankfull_depth_rivers_yearly_m.parquet"
        )
        assert list(df_depth_rivers.columns) == ["10", "20"]
        assert float(df_depth_rivers.iloc[0]["10"]) == 1.5

        df_q = pd.read_parquet(
            report_dir
            / "hydrology.routing"
            / "bankfull_discharge_yearly_m3_per_s.parquet"
        )
        assert list(df_q.columns) == ["101", "102"]
        assert float(df_q.iloc[0]["101"]) == 50.0

        df_q_rivers = pd.read_parquet(
            report_dir
            / "hydrology.routing"
            / "bankfull_discharge_rivers_yearly_m3_per_s.parquet"
        )
        assert list(df_q_rivers.columns) == ["10", "20"]
        assert float(df_q_rivers.iloc[0]["10"]) == 50.0


def test_get_groundwater_well_reporters(tmp_path: Path) -> None:
    """Wells are reported with enough monthly data in the period, inside the domain."""
    import datetime
    from unittest.mock import MagicMock

    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import Point

    from geb.reporter import MIN_GROUNDWATER_WELL_MONTHS, Reporter
    from geb.workflows.io import write_geom, write_table

    wells = gpd.GeoDataFrame(
        index=pd.Index(["in", "few", "outliers", "outside", "masked"], name="GROW_ID"),
        geometry=[
            Point(0.5, 0.5),
            Point(0.5, 0.5),
            Point(1.5, 0.5),
            Point(5.5, 0.5),
            Point(1.5, 1.5),
        ],
        crs="EPSG:4326",
    )
    months = pd.date_range("2010-01-01", "2010-12-01", freq="MS").strftime("%Y-%m-%d")
    rows = []
    for well, n, outlier in [
        ("in", 12, False),
        ("few", MIN_GROUNDWATER_WELL_MONTHS - 1, False),
        ("outliers", 12, True),
        ("outside", 12, False),
        ("masked", 12, False),
    ]:
        for date in months[:n]:
            rows.append((well, date, 3.0, outlier))
    # observations outside the simulation period do not count
    rows += [("few", "2008-01-01", 3.0, False)] * 5
    timeseries = pd.DataFrame(
        rows,
        columns=[
            "GROW_ID",
            "date",
            "groundwater_depth_from_ground_elevation_m",
            "outliers_change_points",
        ],
    )
    write_geom(wells, tmp_path / "wells.geoparquet")
    write_table(timeseries, tmp_path / "wells.parquet")

    model = MagicMock()
    model.files = {
        "geom": {
            "observations/groundwater_well_locations": tmp_path / "wells.geoparquet"
        },
        "table": {
            "observations/groundwater_well_timeseries": tmp_path / "wells.parquet"
        },
    }
    model.simulation_start = datetime.datetime(2010, 1, 1)
    model.simulation_end = datetime.datetime(2010, 12, 31)
    # 2 x 2 grid of 1 degree cells, north-up; the cell at row 0, column 1 is masked
    model.hydrology.grid.gt = (0.0, 1.0, 0.0, 2.0, 0.0, -1.0)
    model.hydrology.grid.linear_mapping = np.array([[0, -1], [1, 2]], dtype=np.int32)

    reporter = object.__new__(Reporter)
    reporter.model = model
    reporters = reporter.get_groundwater_well_reporters()

    assert set(reporters) == {
        "groundwater_well_head_m_in",
    }
    config = reporters["groundwater_well_head_m_in"]
    assert config["varname"] == ".groundwater_head_top_layer_m"
    assert config["type"] == "grid"
    assert config["function"] == "sample_lonlat,0.5,0.5"
    assert config["_group"] == "groundwater_well_head_m"


def _reporter_with_grid(tmp_path: Path, report_config: dict, n_days: int) -> Any:
    """Reporter of a mock model with a 4 x 5 grid (one masked cell) and 30 land units.

    Returns:
        The reporter; its model runs from 30 December 2019 for n_days days.
    """
    from types import SimpleNamespace
    from unittest.mock import MagicMock

    from geb.reporter import Reporter

    model: MagicMock = MagicMock()
    model.config = {
        "report": {
            "_config": {"compression_level": 1, "chunk_target_size_bytes": 1000000},
            **report_config,
        }
    }
    model.mode = "w"
    model.simulate_hydrology = False
    model.files = {}
    start: datetime.datetime = datetime.datetime(2019, 12, 30)
    model.simulation_start = start
    model.simulation_end = start + datetime.timedelta(days=n_days - 1)
    model.timestep_length = datetime.timedelta(days=1)
    model.n_timesteps = n_days
    reporter: Any = Reporter(model, tmp_path, clean=True)

    linear_mapping: np.ndarray = np.arange(20, dtype=np.int32).reshape(4, 5)
    linear_mapping[1, 2] = -1
    linear_mapping[linear_mapping > 7] -= 1
    hru_mapping: np.ndarray = np.arange(30, dtype=np.int32).reshape(5, 6)
    hydrology: Any = SimpleNamespace(
        grid=SimpleNamespace(
            linear_mapping=linear_mapping,
            compressed_size=19,
            gt=(0.0, 1.0, 0.0, 4.0, 0.0, -1.0),
            var=SimpleNamespace(cell_area=np.linspace(1.0, 2.0, 19, dtype=np.float32)),
        ),
        HRU=SimpleNamespace(
            linear_mapping=hru_mapping,
            compressed_size=30,
            gt=(0.0, 1.0, 0.0, 5.0, 0.0, -1.0),
            var=SimpleNamespace(cell_area=np.ones(30, dtype=np.float32)),
        ),
    )
    reporter.hydrology = hydrology
    model.hydrology = hydrology
    return reporter


def _many_values_report_config() -> dict:
    """Report configuration with batches of point samples, other entries and frequencies.

    Returns:
        Configuration of the module hydrology.routing.
    """
    entries: dict[str, dict] = {}
    cells: list[tuple[int, int]] = [
        (x, y) for y in range(4) for x in range(5) if (x, y) != (2, 1)
    ]
    for i, (x, y) in enumerate(cells):
        # hourly values at a cell, in one file (as the river outflow)
        entries[f"outflow_{i}"] = {
            "varname": "var.discharge_per_substep",
            "type": "grid",
            "function": f"sample_xy,{x},{y}",
            "substeps": 24,
            "_group": "outflow",
            "_group_key": str(i),
        }
        # hourly values at a cell, one file per entry (as the discharge stations)
        entries[f"station_{i}"] = {
            "varname": "var.discharge_per_substep",
            "type": "grid",
            "function": f"sample_xy,{x},{y}",
            "substeps": 24,
            "extra_attributes": {"station_location": {"pixel_xy": [x, y]}},
        }
        # daily values of a local variable at a point, in one file (as the wells)
        entries[f"well_{i}"] = {
            "varname": ".head_m",
            "type": "grid",
            "function": f"sample_lonlat,{x + 0.5},{3.5 - y}",
            "_group": "wells",
            "_group_key": str(i),
        }
        # yearly values at a cell
        entries[f"yearly_{i}"] = {
            "varname": "var.storage",
            "type": "grid",
            "function": f"sample_xy,{x},{y}",
            "frequency": {"every": "year", "month": 1, "day": 1},
            "_group": "yearly",
            "_group_key": str(i),
        }
    entries["monthly_layer_0_0"] = {
        "varname": "var.layers[1]",
        "type": "HRU",
        "function": "sample_xy,3,2",
        "frequency": {"every": "month", "day": 1},
    }
    entries["monthly_layer_0_1"] = {
        "varname": "var.layers[1]",
        "type": "HRU",
        "function": "sample_xy,0,4",
        "frequency": {"every": "month", "day": 1},
    }
    # a single point sample, sums, a scalar and values on the first and last day
    entries["single_sample"] = {
        "varname": "var.storage64",
        "type": "grid",
        "function": "sample_xy,4,3",
    }
    entries["total_storage"] = {
        "varname": "var.storage",
        "type": "grid",
        "function": "weightedsum",
    }
    entries["mean_discharge"] = {
        "varname": "var.discharge_per_substep",
        "type": "grid",
        "function": "mean",
    }
    entries["outflow_at_pits"] = {"varname": ".outflow_m3", "type": "scalar"}
    entries["initial_storage"] = {
        "varname": "var.storage",
        "type": "grid",
        "function": "sample_xy,0,0",
        "frequency": "initial",
    }
    entries["final_storage"] = {
        "varname": "var.storage",
        "type": "grid",
        "function": "sample_xy,0,0",
        "frequency": "final",
    }
    entries["daily_storage"] = {
        "varname": "var.storage",
        "type": "grid",
        "function": "sample_xy,1,0",
        "frequency": {"every": "day"},
    }
    return {"hydrology.routing": entries}


def _run_reporter(
    reporter: Any, n_days: int, batched: bool
) -> tuple[dict[str, dict], list[int]]:
    """Report n_days days of values, with Reporter.report or entry by entry.

    Returns:
        The report configurations of the module (with the reported data) and the
        number of values read from the module per day.
    """
    from types import SimpleNamespace

    module_name: str = "hydrology.routing"
    variables_to_report: dict = reporter.variables_to_report[module_name]
    rng: np.random.Generator = np.random.default_rng(42)
    values_read: list[int] = []
    get_value: Any = reporter._get_value

    def counting_get_value(*args: Any, **kwargs: Any) -> Any:
        values_read[-1] += 1
        return get_value(*args, **kwargs)

    reporter._get_value = counting_get_value
    for day in range(n_days):
        reporter.model.current_timestep = day
        reporter.model.current_time = reporter.model.simulation_start + (
            day * reporter.model.timestep_length
        )
        module: Any = SimpleNamespace(
            var=SimpleNamespace(
                discharge_per_substep=rng.uniform(0, 100, (24, 19)).astype(np.float32),
                storage=rng.uniform(0, 1e6, 19).astype(np.float32),
                storage64=rng.uniform(0, 1e6, 19),
                layers=rng.uniform(0, 1, (3, 30)).astype(np.float32),
            )
        )
        local_variables: dict[str, Any] = {
            "head_m": rng.uniform(-10, 300, 19),
            "outflow_m3": np.float64(rng.uniform(0, 1e5)),
        }
        values_read.append(0)
        if batched:
            reporter.report(module, local_variables, module_name, variables_to_report)
        else:
            # the one-by-one path: every entry is checked, read and processed on its
            # own, without the plan of Reporter.report
            for name, config in variables_to_report.items():
                if "frequency" in config and not reporter._is_due(config["frequency"]):
                    continue
                value: Any = reporter._get_value(
                    module_name, module, local_variables, config["varname"]
                )
                reporter.process_value(module_name, name, value, config)
    reporter._get_value = get_value
    return variables_to_report, values_read


def test_report_many_values_equals_reporting_one_by_one(tmp_path: Path) -> None:
    """Reporter.report writes the files that reporting every entry on its own writes.

    The model reports hourly, daily, monthly and yearly values, values of the first
    and the last day, point samples in batches, sums, means and a scalar. Three days
    around 1 January 2020, so that the yearly and monthly entries report once.
    """
    import pandas as pd

    from geb.reporter import PointSampleBatch, ReportPlan

    n_days: int = 3
    one_by_one: Any = _reporter_with_grid(
        tmp_path / "one_by_one", _many_values_report_config(), n_days
    )
    batched: Any = _reporter_with_grid(
        tmp_path / "batched", _many_values_report_config(), n_days
    )
    expected, n_read_one_by_one = _run_reporter(one_by_one, n_days, batched=False)
    got, n_read_batched = _run_reporter(batched, n_days, batched=True)

    # the yearly and monthly entries are due on the third day only; point samples
    # of one variable are read once
    n_entries: int = len(expected)
    assert n_entries == 4 * 19 + 9
    assert n_read_one_by_one == [
        n_entries - 19 - 2 - 1,  # without the yearly, monthly and final entries
        n_entries - 19 - 2 - 2,  # and without the initial entry
        n_entries - 1,
    ]
    assert n_read_batched == [2 + 6, 2 + 5, 2 + 5 + 1 + 1 + 1]
    plan: ReportPlan = batched._report_plans["hydrology.routing"]
    batches: list[PointSampleBatch] = [b for g in plan.groups for b in g.batches]
    # the hourly values of both kinds, the wells, the yearly and the monthly values,
    # and four single point samples
    assert sorted(len(b.names) for b in batches) == [1, 1, 1, 1, 2, 19, 19, 38]

    # the data of every entry
    assert list(got) == list(expected)
    for name, config in expected.items():
        for key in ("_data_array", "_time_array"):
            assert got[name][key].dtype == config[key].dtype, (name, key)
            np.testing.assert_array_equal(
                # the data of batched entries are columns of a table
                np.ascontiguousarray(got[name][key]).view(np.uint8),
                config[key].view(np.uint8),
                err_msg=f"{name} {key}",
            )
        assert (
            got[name]["_var_index"]
            == config["_var_index"]
            == len(config["_data_array"])
        ), name
        assert got[name].get("substeps") == config.get("substeps"), name

    # the files
    one_by_one.finalize()
    batched.finalize()
    expected_files: list[Path] = sorted(
        p.relative_to(tmp_path / "one_by_one")
        for p in (tmp_path / "one_by_one").rglob("*.parquet")
    )
    files: list[Path] = sorted(
        p.relative_to(tmp_path / "batched")
        for p in (tmp_path / "batched").rglob("*.parquet")
    )
    # three files of grouped entries, the stations and the nine other entries
    assert files == expected_files and len(files) == 3 + 19 + 9
    for file in files:
        a: pd.DataFrame = pd.read_parquet(tmp_path / "one_by_one" / file)
        b: pd.DataFrame = pd.read_parquet(tmp_path / "batched" / file)
        pd.testing.assert_frame_equal(a, b, check_exact=True)
        assert a.attrs == b.attrs
        for column in a.columns:
            np.testing.assert_array_equal(
                a[column].to_numpy().view(np.uint8), b[column].to_numpy().view(np.uint8)
            )


def test_report_skips_entries_that_are_not_due(tmp_path: Path) -> None:
    """A day on which the yearly entries are not due does not look at them."""
    from geb.reporter import ReportPlan

    config: dict = {
        "hydrology.routing": {
            f"yearly_{i}": {
                "varname": "var.rivers",
                "type": "geodataframe",
                "function": f"sample_loc,{i},depth",
                "frequency": {"every": "year", "month": 6, "day": 1},
            }
            for i in range(1000)
        }
    }
    reporter: Any = _reporter_with_grid(tmp_path, config, n_days=3)
    reporter.model.current_timestep = 0
    reporter.model.current_time = reporter.model.simulation_start
    looked_at: list[str] = []
    reporter._get_value = lambda *args, **kwargs: looked_at.append("value")
    reporter.process_value = lambda *args, **kwargs: looked_at.append("process")
    variables_to_report: dict[str, Any] = reporter.variables_to_report[
        "hydrology.routing"
    ]
    reporter.report(None, {}, "hydrology.routing", variables_to_report)
    assert looked_at == []
    plan: ReportPlan = reporter._report_plans["hydrology.routing"]
    assert len(plan.groups) == 1 and len(plan.groups[0].entries) == 1000
    # the plan is made once
    reporter.report(None, {}, "hydrology.routing", variables_to_report)
    assert reporter._report_plans["hydrology.routing"] is plan


def test_report_point_samples_reject_wrong_values(tmp_path: Path) -> None:
    """Batched point samples raise the errors of single entries for wrong input."""
    from types import SimpleNamespace

    def reporter_for(function: str, n: int = 2, **extra: Any) -> tuple[Any, dict]:
        config: dict = {
            "hydrology.routing": {
                f"sample_{i}": {
                    "varname": "var.storage",
                    "type": "grid",
                    "function": function,
                    **extra,
                }
                for i in range(n)
            }
        }
        reporter: Any = _reporter_with_grid(tmp_path, config, n_days=2)
        reporter.model.current_timestep = 0
        reporter.model.current_time = reporter.model.simulation_start
        return reporter, reporter.variables_to_report["hydrology.routing"]

    def module(storage: Any) -> Any:
        return SimpleNamespace(var=SimpleNamespace(storage=storage))

    storage: np.ndarray = np.zeros(19, dtype=np.float32)
    reporter, variables = reporter_for("sample_xy,2,1")
    with pytest.raises(IndexError, match="not a valid cell"):
        reporter.report(module(storage), {}, "hydrology.routing", variables)
    reporter, variables = reporter_for("sample_xy,7,1")
    with pytest.raises(IndexError, match="outside the model domain"):
        reporter.report(module(storage), {}, "hydrology.routing", variables)

    reporter, variables = reporter_for("sample_xy,1,1")
    with pytest.raises(ValueError, match="Did you mean to set type to 'HRU'"):
        reporter.report(
            module(np.zeros(30, dtype=np.float32)), {}, "hydrology.routing", variables
        )
    with pytest.raises(ValueError, match="must be a numpy ndarray"):
        reporter.report(module([0.0] * 19), {}, "hydrology.routing", variables)
    with pytest.raises(ValueError, match="3 dimensions"):
        reporter.report(
            module(np.zeros((2, 3, 19), dtype=np.float32)),
            {},
            "hydrology.routing",
            variables,
        )

    # substeps are expected, but the variable has one value per cell
    reporter, variables = reporter_for("sample_xy,1,1", substeps=24)
    with pytest.raises(ValueError, match="24 substeps are expected"):
        reporter.report(module(storage), {}, "hydrology.routing", variables)
    # the number of substeps changes after the first report
    reporter, variables = reporter_for("sample_xy,1,1")
    hourly: np.ndarray = np.zeros((24, 19), dtype=np.float32)
    reporter.report(module(hourly), {}, "hydrology.routing", variables)
    reporter.model.current_timestep = 1
    with pytest.raises(ValueError, match="12 substeps, but 24 substeps are expected"):
        reporter.report(module(hourly[:12]), {}, "hydrology.routing", variables)
    # more reports than timesteps
    reporter.report(module(hourly), {}, "hydrology.routing", variables)
    with pytest.raises(ValueError, match="more often"):
        reporter.report(module(hourly), {}, "hydrology.routing", variables)


def test_river_discharge_from_memory_reads_batched_values(tmp_path: Path) -> None:
    """get_discharge_per_river reads the reported outflow of the days so far."""
    from types import SimpleNamespace

    import pandas as pd

    prefix: str = "river_outflow_hourly_m3_per_s_"
    config: dict = {
        "hydrology.routing": {
            f"{prefix}{river}": {
                "varname": "var.discharge",
                "type": "grid",
                "function": f"sample_xy,{river},0",
                "substeps": 24,
                "_group": "river_outflow_hourly_m3_per_s",
                "_group_key": str(river),
            }
            for river in range(4)
        }
    }
    reporter: Any = _reporter_with_grid(tmp_path, config, n_days=5)
    variables: dict[str, Any] = reporter.variables_to_report["hydrology.routing"]
    rng: np.random.Generator = np.random.default_rng(0)
    days: list[np.ndarray] = [
        rng.uniform(0, 100, (24, 19)).astype(np.float32) for _ in range(2)
    ]
    for day, discharge in enumerate(days):
        reporter.model.current_timestep = day
        reporter.model.current_time = reporter.model.simulation_start + (
            day * reporter.model.timestep_length
        )
        module: Any = SimpleNamespace(var=SimpleNamespace(discharge=discharge))
        reporter.report(module, {}, "hydrology.routing", variables)

    # as in geb.hydrology.routing.get_discharge_per_river with source="memory"
    table: pd.DataFrame = pd.DataFrame(
        {
            key.removeprefix(prefix): pd.Series(
                val["_data_array"][: val["_var_index"]],
                index=val["_time_array"][: val["_var_index"]].astype("datetime64[s]"),
            )
            for key, val in variables.items()
        }
    )
    assert table.shape == (48, 4)
    np.testing.assert_array_equal(table.to_numpy(), np.concatenate(days)[:, :4])
    assert table.index[0] == pd.Timestamp("2019-12-30 00:30")


def _names_assigned_in_step(step: Any) -> dict[str, set[bool]]:
    """Names that a function assigns, with whether inside or outside ``if __debug__:``.

    Returns:
        Per assigned name: True if it is assigned in a branch of an
        ``if __debug__:`` block, False if it is assigned elsewhere (both can occur).
    """
    import ast
    import inspect
    import textwrap

    assigned: dict[str, set[bool]] = {}

    def names(target: ast.expr) -> list[str]:
        if isinstance(target, ast.Name):
            return [target.id]
        if isinstance(target, (ast.Tuple, ast.List)):
            return [name for element in target.elts for name in names(element)]
        if isinstance(target, ast.Starred):
            return names(target.value)
        return []

    def visit(node: ast.AST, in_debug: bool) -> None:
        if (
            isinstance(node, ast.If)
            and isinstance(node.test, ast.Name)
            and node.test.id == "__debug__"
        ):
            for child in node.body:
                visit(child, True)
            # the other branch only runs when the checks are off
            for child in node.orelse:
                visit(child, True)
            return
        targets: list[ast.expr] = []
        if isinstance(node, ast.Assign):
            targets = node.targets
        elif isinstance(node, ast.AnnAssign) and node.value is not None:
            targets = [node.target]
        elif isinstance(node, (ast.AugAssign, ast.NamedExpr, ast.For)):
            targets = [node.target]
        elif isinstance(node, ast.With):
            targets = [i.optional_vars for i in node.items if i.optional_vars]
        for target in targets:
            for name in names(target):
                assigned.setdefault(name, set()).add(in_debug)
        for child in ast.iter_child_nodes(node):
            visit(child, in_debug)

    visit(ast.parse(textwrap.dedent(inspect.getsource(step))), False)
    return assigned


def test_names_assigned_in_step_sees_debug_blocks() -> None:
    """The helper of the test below tells debug-only assignments from other ones."""

    def step() -> None:
        always = 1
        if __debug__:
            debug_only = 2
            both = 3
        else:
            in_else = 4
        (both, unpacked) = (5, 6)
        del always, debug_only, in_else, unpacked

    assert _names_assigned_in_step(step) == {
        "always": {False},
        "debug_only": {True},
        "both": {True, False},
        "in_else": {True},
        "unpacked": {False},
    }


def test_reported_local_variables_are_set_in_optimized_mode() -> None:
    """The local variables of the standard reports also exist when asserts are off.

    ``geb run --optimize`` runs Python with -O, which removes ``if __debug__:``
    blocks. A reported local variable that a step function sets only in such a block
    (as the total water storage of the water balance was) is then missing when the
    reporter asks for it, and one that gets another value in the ``else`` branch (as
    the routing losses, which were NaN) gives another report.
    """
    from geb import reporter as reporter_module
    from geb.hydrology import Hydrology
    from geb.hydrology.groundwater import GroundWater
    from geb.hydrology.landsurface.landsurface_model import LandSurface
    from geb.hydrology.routing import Routing
    from geb.hydrology.water_demand import WaterDemand

    modules: dict[str, Any] = {
        "hydrology": Hydrology,
        "hydrology.landsurface": LandSurface,
        "hydrology.routing": Routing,
        "hydrology.water_demand": WaterDemand,
        "hydrology.groundwater": GroundWater,
    }
    reported: list[tuple[str, str]] = [
        ("hydrology.landsurface", variable)
        for variable in reporter_module.METEOROLOGICAL_STATION_VARIABLES
    ] + [("hydrology.groundwater", "groundwater_head_top_layer_m")]
    presets: list[dict[str, Any]] = [
        getattr(reporter_module, name)
        for name in dir(reporter_module)
        if name.endswith("_REPORT_CONFIG")
    ]
    assert len(presets) >= 5
    for preset in presets:
        for module_name, entries in preset.items():
            for config in entries.values():
                if config["varname"].startswith("."):
                    reported.append((module_name, config["varname"][1:].split("[")[0]))
    assert ("hydrology", "current_storage") in reported

    debug_only: list[tuple[str, str]] = []
    for module_name, variable in sorted(set(reported)):
        # a new module in the standard reports must be added to modules above
        assigned: dict[str, set[bool]] = _names_assigned_in_step(
            modules[module_name].step
        )
        # a name that the scan does not see would pass unnoticed
        assert variable in assigned, (module_name, variable)
        if True in assigned[variable]:
            debug_only.append((module_name, variable))
    assert debug_only == [], f"set inside `if __debug__:` but reported: {debug_only}"


def test_validate_report_entry_writes_out_optional_keys() -> None:
    """A valid entry gets its optional keys, so the reporter can read them directly."""
    from geb.reporter import validate_report_entry

    grid_entry: dict[str, Any] = {
        "varname": "grid.var.discharge_m3_s",
        "type": "grid",
        "function": None,
    }
    validate_report_entry("hydrology.routing", "discharge", grid_entry)
    assert grid_entry["frequency"] == {"every": "day"}
    assert grid_entry["substeps"] is None
    assert grid_entry["extra_attributes"] == {}
    assert "_collected_dfs" not in grid_entry

    scalar_entry: dict[str, Any] = {
        "varname": ".storage",
        "type": "scalar",
        "frequency": "final",
    }
    validate_report_entry("hydrology", "storage", scalar_entry)
    assert scalar_entry["function"] is None
    assert scalar_entry["frequency"] == "final"

    dataframe_entry: dict[str, Any] = {
        "varname": "var.rivers",
        "type": "dataframe",
        "function": None,
    }
    validate_report_entry("hydrology.routing", "rivers", dataframe_entry)
    assert dataframe_entry["_collected_dfs"] == []


@pytest.mark.parametrize(
    ("config", "message"),
    [
        (["varname"], "must be a dictionary"),
        ({"type": "grid", "function": None}, "must set varname"),
        ({"varname": ".x", "function": None}, "must set type"),
        ({"varname": ".x", "type": "raster", "function": None}, "has type raster"),
        ({"varname": ".x", "type": "grid"}, "must set function"),
    ],
)
def test_validate_report_entry_rejects_invalid_entries(
    config: Any, message: str
) -> None:
    """Invalid entries fail at the start of the run with a clear message."""
    from geb.reporter import validate_report_entry

    with pytest.raises(ValueError, match=message):
        validate_report_entry("hydrology", "entry", config)


@pytest.mark.parametrize(
    ("value", "error"),
    [
        (np.float32(np.nan), ValueError),
        (np.float64(np.inf), ValueError),
        (1.0, TypeError),
    ],
)
def test_get_value_rejects_invalid_scalars(value: Any, error: type[Exception]) -> None:
    """A reported scalar must be a finite numpy scalar."""
    from geb.reporter import Reporter

    reporter: Reporter = object.__new__(Reporter)
    with pytest.raises(error):
        reporter._get_value("hydrology", None, {"x": value}, ".x")


def test_checkpoint_restores_report_history(tmp_path: Path) -> None:
    """Compare interrupted and continuous reports across New Year and a changed river layout.

    Args:
        tmp_path: Temporary report and checkpoint folders.
    """
    from types import SimpleNamespace

    import geopandas as gpd
    import pandas as pd
    from shapely.geometry import LineString

    entries: dict = _many_values_report_config()
    entries["hydrology.routing"]["rivers"] = {
        "varname": "var.rivers",
        "type": "geodataframe",
        "function": None,
    }
    continuous: Any = _reporter_with_grid(tmp_path / "full", entries, 4)
    restarted: Any = _reporter_with_grid(tmp_path / "part", entries, 4)
    checkpoint: Path = tmp_path / "reports.zip"
    start: datetime.datetime = continuous.model.simulation_start
    for day in range(4):
        if day in (2, 3):
            restarted.save_checkpoint(checkpoint)
            restarted = _reporter_with_grid(tmp_path / "part", {}, 4)
            restarted.model.in_spinup = False
            # Reports can begin later than run_start after a legacy checkpoint.
            restarted.model.run_start = start - datetime.timedelta(days=1)
            restarted.model.simulation_start = start + datetime.timedelta(days=day)
            restarted.load_checkpoint(checkpoint)
        values: np.ndarray = np.arange(19, dtype=np.float32) + day
        module: Any = SimpleNamespace(
            var=SimpleNamespace(
                discharge_per_substep=np.tile(values, (24, 1)),
                storage=values,
                storage64=values.astype(float),
                layers=np.ones((3, 30)),
                rivers=gpd.GeoDataFrame(
                    {"depth": [day]}, geometry=[LineString([(0, 0), (1, 1)])], crs=4326
                ),
            )
        )
        for reporter in (continuous, restarted):
            reporter.model.current_time = start + datetime.timedelta(days=day)
            reporter.model.current_timestep = (
                reporter.model.current_time - reporter.model.simulation_start
            ).days
            reporter.model.n_timesteps = (
                reporter.model.simulation_end - reporter.model.simulation_start
            ).days + 1
            reporter.report(
                module,
                {"head_m": values, "outflow_m3": np.float64(day)},
                "hydrology.routing",
                reporter.variables_to_report["hydrology.routing"],
            )
    continuous.finalize()
    restarted.finalize()
    path: Path
    for path in (tmp_path / "full").rglob("*parquet"):
        pd.testing.assert_frame_equal(
            pd.read_parquet(path),
            pd.read_parquet(tmp_path / "part" / path.relative_to(tmp_path / "full")),
        )
