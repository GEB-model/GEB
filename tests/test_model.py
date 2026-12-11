"""Tests for the main model functions of GEB, such as model initialization, building, and running.

Most of these tests are quite heavy and therefore skipped on GitHub Actions.
"""

import os
import shutil
from datetime import date, datetime, time, timedelta
from pathlib import Path
from typing import Any

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import xarray as xr
from click.testing import CliRunner
from shapely.geometry import Point

from geb.build.methods import build_method
from geb.cli import (
    BUILD_DEFAULT,
    CONFIG_DEFAULT,
    alter_fn,
    build_fn,
    cli,
    init_fn,
    run_model_with_method,
    share_fn,
    update_fn,
)
from geb.hydrology.landcovers import FOREST, GRASSLAND_LIKE
from geb.model import GEBModel, parse_overwrite_argument
from geb.runner import parse_config
from geb.workflows.io import (
    WorkingDirectory,
    read_table,
    read_zarr,
    write_zarr,
)

from .testconfig import IN_GITHUB_ACTIONS, TEST_MODEL_DIR, tmp_folder

working_directory: Path = TEST_MODEL_DIR  # shared with dependent tests (e.g. SFINCS)
working_directory_coastal: Path = tmp_folder / "model_coastal"

DEFAULT_BUILD_ARGS: dict[str, Any] = {"continue_": True}
DEFAULT_RUN_ARGS: dict[str, Any] = {}


@pytest.mark.parametrize(
    "clean_working_directory",
    [False, True],
)
def test_init(clean_working_directory: bool) -> None:
    """Test model initialization from example configuration.

    Creates a new model directory from the 'geul' example, verifies that
    all required configuration files are created, and tests error handling
    when attempting to initialize in an existing directory without overwrite.
    """
    if clean_working_directory and working_directory.exists():
        shutil.rmtree(working_directory, ignore_errors=True)
    working_directory.mkdir(parents=True, exist_ok=True)

    with WorkingDirectory(working_directory):
        args: dict[str, Any] = {
            "config": "model.yml",
            "build_config": "build.yml",
            "region": "region.yml",
            "working_directory": ".",
            "from_example": "geul",
        }
        # an existing working directory may hold an update.yml of an earlier update test
        had_update_file: bool = Path("update.yml").exists()
        init_fn(
            **args,
            overwrite=True,
        )

        assert Path("model.yml").exists()
        assert Path("build.yml").exists()
        assert Path("region.yml").exists()
        # init does not create an update file
        assert Path("update.yml").exists() == had_update_file

        # should raise an error if the folder already exists
        with pytest.raises(FileExistsError):
            init_fn(
                **args,
                overwrite=False,
            )


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
@pytest.mark.parametrize(
    "clean_working_directory",
    [False, True],
)
def test_init_coastal(clean_working_directory: bool) -> None:
    """Test model initialization of a coastal model from example configuration.

    Creates a new model directory from the 'geul' example, verifies that
    all required configuration files are created, and tests error handling
    when attempting to initialize in an existing directory without overwrite.

    Only the coastal-specific build steps are included in the build configuration.
    """
    if clean_working_directory and working_directory_coastal.exists():
        shutil.rmtree(working_directory_coastal, ignore_errors=True)
    working_directory_coastal.mkdir(parents=True, exist_ok=True)

    with WorkingDirectory(working_directory_coastal):
        args: dict[str, Any] = {
            "config": "model.yml",
            "build_config": "build.yml",
            "region": "region.yml",
            "working_directory": ".",
            "from_example": "geul",
            "basin_id": "23010758",
        }
        init_fn(
            **args,
            overwrite=True,
        )

        assert Path("model.yml").exists()
        assert Path("build.yml").exists()
        assert Path("region.yml").exists()
        assert not Path("update.yml").exists()

        # should raise an error if the folder already exists
        with pytest.raises(FileExistsError):
            init_fn(
                **args,
                overwrite=False,
            )


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
@pytest.mark.parametrize(
    "working_directory",
    [working_directory, working_directory_coastal],
)
def test_build(working_directory: Path) -> None:
    """Test the model build process with default arguments.

    Runs the build function with default build arguments to ensure
    the model can be properly built from configuration files.

    Args:
        working_directory: The working directory where the model is built.
    """
    with WorkingDirectory(working_directory):
        build_fn(**DEFAULT_BUILD_ARGS)


@pytest.mark.skipif(
    IN_GITHUB_ACTIONS or os.getenv("GEB_TEST_ALL", "no") != "yes",
    reason="Too heavy for GitHub Actions and needs GEB_TEST_ALL=yes.",
)
def test_build_dependencies() -> None:
    """Test build dependencies by running individual build methods in sequence.

    Tests that each build method can run successfully when its dependencies
    have been built first, ensuring the build dependency graph is correct.
    """
    with WorkingDirectory(working_directory):
        args = DEFAULT_BUILD_ARGS.copy()
        build_config = parse_config(args["build_config"])
        build_config = {"setup_region": build_config["setup_region"]}
        args["build_config"] = build_config
        build_fn(**args)

        shutil.copy(Path("input") / "files.json", Path("input") / "files.json.bak")

    for method in build_method.methods:
        # Skip the setup_region method as this is a special case that is handled separately.
        if method == "setup_region":
            continue

        # get all nodes which this node depends on
        dependencies = build_method.get_dependencies(method)
        with WorkingDirectory(working_directory):
            shutil.copy(Path("input") / "files.json.bak", Path("input") / "files.json")
            args: dict[str, Any] = DEFAULT_BUILD_ARGS.copy()
            build_config_original = parse_config(args["build_config"])

            if method not in build_config_original:
                continue

            build_config = {}
            for dependency in dependencies:
                build_config[dependency] = build_config_original[dependency]

            build_config[method] = build_config_original[method]

            args["build_config"] = build_config
            update_fn(**args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_update_with_file() -> None:
    """Test updating model configuration from a file.

    Verifies that model parameters can be updated by loading
    configuration from a file and that the changes are applied correctly.
    """
    with WorkingDirectory(working_directory):
        args = DEFAULT_BUILD_ARGS.copy()
        del args["continue_"]
        # update.yml is written by the user (geb init does not create one)
        Path("update.yml").write_text("setup_land_use_parameters: {}\n")
        args["build_config"] = Path("update.yml")
        update_fn(**args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_update_with_dict() -> None:
    """Test updating model configuration from a dictionary.

    Verifies that model parameters can be updated by passing
    a dictionary of configuration values and that the changes are applied correctly.
    """
    with WorkingDirectory(working_directory):
        args = DEFAULT_BUILD_ARGS.copy()
        del args["continue_"]
        update = {"setup_land_use_parameters": {}}
        args["build_config"] = update
        update_fn(**args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
@pytest.mark.parametrize(
    "method",
    [
        "setup_hydrography",
        "setup_vegetation",
        "setup_water_demand",
        "setup_discharge_observations",
        "setup_geomorphology",
        "setup_forcing",
    ],
)
def test_update_with_method(method: str) -> None:
    """Test updating model configuration using different methods.

    Args:
        method: The update method to test (e.g., 'file', 'dict').
    """
    with WorkingDirectory(working_directory):
        args: dict[str, Any] = DEFAULT_BUILD_ARGS.copy()
        del args["continue_"]

        build_config: dict[str, dict] = parse_config(BUILD_DEFAULT)

        update: dict[str, dict] = {method: build_config[method]}

        args["build_config"] = update
        update_fn(**args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_profile_model_start() -> None:
    """Test model profiling at start."""
    with WorkingDirectory(working_directory):
        args: dict[str, Any] = DEFAULT_RUN_ARGS.copy()
        args["config"] = parse_config(CONFIG_DEFAULT)
        args["config"]["hazards"]["floods"]["simulate"] = True
        args["profile_speed"] = True
        args["method_args"] = {
            "initialize_only": True,
        }
        run_model_with_method(method="spinup", **args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_spinup() -> None:
    """Test model spinup phase.

    Verifies that the model can run its spinup phase correctly,
    initializing the system to a stable state before main simulation.
    """
    with WorkingDirectory(working_directory):
        args: dict[str, Any] = DEFAULT_RUN_ARGS.copy()
        args["config"] = parse_config(CONFIG_DEFAULT)
        args["config"]["hazards"]["floods"]["simulate"] = True
        geb: GEBModel = run_model_with_method(
            method="spinup",
            **args,
            method_args={"initialize_only": True},
            close_after_run=False,
            timing=False,
        )

        RIVER_WIDTH_OUTFLOW_RIVER = 30.0

        routing = geb.hydrology.routing
        outflow_rivers = geb.hydrology.routing.outflow_rivers
        routing.var.observed_average_river_width[
            routing.var.river_ids == geb.hydrology.routing.outflow_rivers.iloc[0].name
        ] = RIVER_WIDTH_OUTFLOW_RIVER

        geb.step_to_end()
        geb.store.save()

        geb.reporter.finalize()

        routing_report_folder: Path = (
            working_directory / "output" / "spinup" / "report" / "hydrology.routing"
        )
        outflow_table: pd.DataFrame = read_table(
            routing_report_folder / "river_outflow_hourly_m3_per_s.parquet"
        )

        for ID, river in outflow_rivers.iterrows():
            outflow_data: pd.Series = outflow_table[str(ID)]

            outflow_xy = river["hydrography_xy"][-1]

            # test whether river alpha and beta are correctly calculated
            mean_discharge = np.array(outflow_data.mean(), dtype=np.float32)

            linear_index = geb.hydrology.grid.linear_mapping[
                outflow_xy[1], outflow_xy[0]
            ]
            river_width_alpha = geb.hydrology.routing.var.river_width_alpha[
                [linear_index]
            ]
            river_width_beta = geb.hydrology.routing.var.river_width_beta[
                [linear_index]
            ]

            river_width = river_width_alpha * mean_discharge**river_width_beta

            # this check only makes sense after 365 days
            if geb.n_timesteps > 365:
                assert river_width == pytest.approx(RIVER_WIDTH_OUTFLOW_RIVER, abs=0.1)

        geb.close()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_forcing() -> None:
    """Test forcing data validation and consistency.

    Verifies that forcing data is properly validated and that
    different forcing sources produce consistent data shapes.
    """
    with WorkingDirectory(working_directory):
        model: GEBModel = run_model_with_method(
            method=None,
            close_after_run=False,
            **DEFAULT_RUN_ARGS,
        )
        model.run(initialize_only=True)

        for name, loader in model.forcing._loaders.items():
            if name == "SPEI":
                continue
            t_0: datetime = datetime(2010, 1, 1, 1, 0, 0)
            forcing_0 = loader.load(t_0)

            t_1: datetime = datetime(2020, 1, 1, 1, 0, 0)
            forcing_1 = loader.load(t_1)

            if isinstance(forcing_0, (xr.DataArray, np.ndarray)) and isinstance(
                forcing_1, (xr.DataArray, np.ndarray)
            ):
                assert forcing_0.shape == forcing_1.shape, (
                    f"Shape of forcing data for {name} does not match for times {t_0} and {t_1}."
                )
                # non-precipitation forcing basically could never be equal, so we check for inequality
                if name != "pr_kg_per_m2_per_s":
                    assert not np.array_equal(forcing_0, forcing_1)
            else:
                assert forcing_0 != forcing_1


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_run() -> None:
    """Test basic model execution.

    Verifies that the model can run a complete simulation
    from initialization through execution without errors, and that the main
    hydrology plot evaluations can be created from the resulting outputs.
    """
    args = DEFAULT_RUN_ARGS.copy()

    with WorkingDirectory(working_directory):
        args["config"] = parse_config(CONFIG_DEFAULT)
        args["config"]["report"].update(
            {
                "_water_circle": True,
                "_water_balance": True,
                "_water_storage": True,
                "_energy_balance": True,
            }
        )
        args["config"]["hazards"]["floods"]["simulate"] = True
        args["config"]["hazards"]["floods"]["run_for_validation_events"] = True

        run_model_with_method(method="run", **args)

        for evaluation_method in (
            "hydrology.plot_discharge",
            "hydrology.plot_water_balance",
            "hydrology.plot_water_storage",
            "hydrology.plot_water_circle",
            "energy.plot_soil_temperature",
        ):
            evaluate_args = DEFAULT_RUN_ARGS.copy()
            evaluate_args["method_args"] = {"method": evaluation_method}
            run_model_with_method(method="evaluate", **evaluate_args)

        hydrology_eval_folder: Path = (
            Path("output") / "default" / "evaluate" / "hydrology"
        )
        assert (
            hydrology_eval_folder / "water_balance" / "water_balance_timeseries.svg"
        ).exists()
        assert (
            hydrology_eval_folder
            / "water_balance"
            / "water_balance_timeseries_yearly.svg"
        ).exists()
        assert (
            hydrology_eval_folder
            / "water_balance"
            / "water_balance_top_soil_timeseries.svg"
        ).exists()
        assert (
            hydrology_eval_folder
            / "water_balance"
            / "water_balance_top_soil_timeseries_yearly.svg"
        ).exists()
        assert (
            hydrology_eval_folder / "water_storage" / "water_storage_timeseries.svg"
        ).exists()
        assert (
            hydrology_eval_folder
            / "water_storage"
            / "water_storage_timeseries_yearly.svg"
        ).exists()

        method_args = {
            "method": "hydrology.evaluate_discharge",
            "export_yearly_timeseries_plots": False,
        }
        args["method_args"] = method_args
        result = run_model_with_method(method="evaluate", **args)

        # Verify that the result is a dictionary and contains expected keys
        assert isinstance(result, dict)

        for label in [
            "KGE_hourly",
            "NSE_hourly",
            "KGE_correlation_hourly",
            "KGE_daily",
            "NSE_daily",
            "KGE_correlation_daily",
        ]:
            assert label in result
            assert result[label] is not None

        print("Discharge evaluation results:", result)

        # Note this should be much higher.
        assert result["KGE_hourly"] > 0.214

        # method_args = {
        #     "method": "hydrodynamics.evaluate_hydrodynamics",
        # }
        # args["method_args"] = method_args
        # result = run_model_with_method(method="evaluate", **args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_alter() -> None:
    """Test model alteration functionality.

    Verifies that a model alternative can be made. A model alternative
    references the original model while overwriting specific settings
    or files. Verifies that the model can be run with altered forcing data,
    and that discharge (m3/s) remains in a plausible range to detect unit errors.
    """
    with WorkingDirectory(working_directory):
        args: dict[str, Any] = DEFAULT_BUILD_ARGS.copy()
        del args["continue_"]
        args["build_config"] = {
            "set_time_range": {
                "start_date": date(
                    1980, 1, 1
                ),  # MSWEP data is only available from 1979 onwards. One year is needed for spinup. So start from 1980.
                "end_date": date(2024, 12, 31),
            },
            "setup_forcing": {"precipitation_source": "MSWEP", "create_plots": False},
        }
        args["working_directory"] = Path("alter")

        args["from_model"] = ".."

        args["working_directory"].mkdir(parents=True, exist_ok=True)

        alter_fn(**args)

        run_args: dict[str, Any] = DEFAULT_RUN_ARGS.copy()
        run_args["working_directory"] = args["working_directory"]
        run_args["config"] = parse_config(CONFIG_DEFAULT)
        run_args["config"]["spinup_time"] = date(
            1980, 1, 1
        )  # MSWEP data is only available from 1979 onwards

        run_model_with_method(method="spinup", **run_args)

        # Compare discharge output between original and altered model runs
        routing_report_folder_original: Path = (
            working_directory / "output" / "spinup" / "report" / "hydrology.routing"
        )
        routing_report_folder_altered: Path = (
            working_directory
            / "alter"
            / "output"
            / "spinup"
            / "report"
            / "hydrology.routing"
        )

        outflow_files_orig: list[Path] = list(
            routing_report_folder_original.glob(
                "river_outflow_hourly_m3_per_s_*.parquet"
            )
        )
        assert len(outflow_files_orig) > 0, (
            "No original outflow files found to compare against."
        )

        for orig_file in outflow_files_orig:
            alt_file: Path = routing_report_folder_altered / orig_file.name
            assert alt_file.exists(), f"Altered outflow file {alt_file} not found."
            df_orig: pd.DataFrame = read_table(orig_file)
            df_alt: pd.DataFrame = read_table(alt_file)

            df_orig = df_orig.loc[df_alt.index[0] : df_alt.index[-1]]

            mean_q_orig: float = float(np.mean(df_orig.values))
            mean_q_alt: float = float(np.mean(df_alt.values))

            # Ensure discharge is within a plausible range
            assert 0.5 * mean_q_orig < mean_q_alt < 2.0 * mean_q_orig, (
                f"Altered discharge ({mean_q_alt:.3f} m3/s) deviates unreasonably from normal ({mean_q_orig:.3f} m3/s)."
            )


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_land_use_change() -> None:
    """Test land use change functionality.

    Verifies that land use changes can be applied to the model
    and that the model can continue running after the land use changes.
    """
    with WorkingDirectory(working_directory):
        args = DEFAULT_RUN_ARGS.copy()
        config = parse_config(CONFIG_DEFAULT)
        config["hazards"]["floods"]["simulate"] = False  # disable flood simulation
        config["end_time"] = config["start_time"] + timedelta(days=370)
        args["config"] = config

        geb = run_model_with_method(method=None, close_after_run=False, **args)
        geb.run(initialize_only=True)

        current_grassland = geb.hydrology.HRU.var.land_use_type == GRASSLAND_LIKE

        new_forest = np.arange(current_grassland.sum()) % 2 == 0  # every second cell

        new_forest_mask = np.zeros_like(current_grassland, dtype=bool)
        new_forest_mask[current_grassland] = new_forest

        # get the farmers corresponding to the new forest HRUs
        farmers_with_land_converted_to_forest = np.unique(
            geb.hydrology.HRU.var.land_owners[new_forest_mask]
        )
        farmers_with_land_converted_to_forest = (farmers_with_land_converted_to_forest)[
            farmers_with_land_converted_to_forest != -1
        ]

        HRUs_removed_farmers = geb.agents.crop_farmers.remove_agents(
            farmers_with_land_converted_to_forest, new_land_use_type=FOREST
        )

        new_forest_mask[HRUs_removed_farmers] = True

        geb.step_to_end()
        geb.reporter.finalize()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_custom_DEM() -> None:
    """Test model build with a custom DEM."""
    with WorkingDirectory(working_directory):
        build_args = DEFAULT_BUILD_ARGS.copy()
        del build_args["continue_"]

        build_config: dict[str, dict[str, list[dict]]] = {}
        build_config["setup_elevation"] = {
            "DEMs": [{"name": "geul_dem", "nodata": np.nan}]
        }
        build_args["build_config"] = build_config

        # Path is not set, so should raise an error
        with pytest.raises(ValueError):
            update_fn(**build_args)

        # Test with zarr
        build_config["setup_elevation"]["DEMs"][0]["path"] = str(
            Path("data") / "geul_dem.zarr"
        )

        # Test setting CRS
        build_config["setup_elevation"]["DEMs"][0]["crs"] = 28992
        update_fn(**build_args)

        # Test with tif
        build_config["setup_elevation"]["DEMs"][0]["path"] = str(
            Path("data") / "Geul_Filled_DEM_EPSG28992.tif"
        )

        update_fn(**build_args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_setup_reforestation_potential() -> None:
    """Test setup of forest restoration potential.

    Verifies that the model can run the
    ``setup_forest_restoration_potential`` build step with a basic
    configuration without raising errors.
    """
    with WorkingDirectory(working_directory):
        build_args = DEFAULT_BUILD_ARGS.copy()
        del build_args["continue_"]

        build_config: dict[str, dict[str, str | bool]] = {}
        build_config["setup_forest_restoration_potential"] = {}
        build_args["build_config"] = build_config

        update_fn(**build_args)


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_setup_inflow() -> None:
    """Test setup of inflow hydrograph.

    Verifies that the model can set up an inflow hydrograph
    from specified locations and inflow data files.
    """
    with WorkingDirectory(working_directory):
        args = DEFAULT_RUN_ARGS.copy()
        config = parse_config(CONFIG_DEFAULT)
        config["hazards"]["floods"]["simulate"] = False  # disable flood simulation
        config["end_time"] = config["start_time"] + timedelta(days=10)
        args["config"] = config

        model: GEBModel = run_model_with_method(
            method=None,
            close_after_run=False,
            **args,
        )
        model.run(initialize_only=True)
        data_folder: Path = Path("data")
        data_folder.mkdir(parents=True, exist_ok=True)

        rivers: gpd.GeoDataFrame = model.hydrology.routing.get_active_rivers().copy()

        start_time = model.spinup_start
        end_time = model.run_end + model.timestep_length

        model.close()

        rivers: gpd.GeoDataFrame = rivers[["geometry"]]
        rivers.geometry = rivers.geometry.apply(lambda geom: Point(geom.coords[0]))
        rivers.index.name = "ID"
        rivers.index = rivers.index.astype(str)
        rivers.reset_index().to_file(
            data_folder / "inflow_locations.geojson", driver="GeoJSON"
        )

        data = {
            "time": pd.date_range(start=start_time, end=end_time, freq="YS"),
        }
        for ID in rivers.index:
            data[ID] = np.round(np.random.rand(len(data["time"])) * 100, 1)

        inflow = pd.DataFrame(data)
        inflow.to_csv(data_folder / "inflow_hydrograph.csv", index=False)

        try:
            build_args = DEFAULT_BUILD_ARGS.copy()
            del build_args["continue_"]

            build_config: dict[str, dict[str, str | bool]] = {}
            build_config["setup_inflow"] = {
                "locations": str(Path("data") / "inflow_locations.geojson"),
                "inflow_m3_per_s": str(Path("data") / "inflow_hydrograph.csv"),
            }
            build_args["build_config"] = build_config
            with pytest.raises(ValueError):
                update_fn(**build_args)

            build_args["build_config"]["setup_inflow"]["interpolate"] = True
            build_args["build_config"]["setup_inflow"]["extrapolate"] = True

            # copy the original input file
            shutil.copy(Path("input") / "files.yml", Path("input") / "files.yml.bak")

            update_fn(**build_args)
            run_model_with_method(method="run", **args)

        finally:
            # remove inflow data files
            if (data_folder / "inflow_hydrograph.csv").exists():
                os.remove(data_folder / "inflow_hydrograph.csv")
            if (data_folder / "inflow_locations.geojson").exists():
                os.remove(data_folder / "inflow_locations.geojson")

            # restore original input file
            if (Path("input") / "files.yml.bak").exists():
                shutil.copy(
                    Path("input") / "files.yml.bak", Path("input") / "files.yml"
                )
                os.remove(Path("input") / "files.yml.bak")


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_setup_retention_basins() -> None:
    """Test setup of retention basins.

    Verifies that the model can set up retention basins
    from specified locations and retention basin data files.
    """
    with WorkingDirectory(working_directory):
        args = DEFAULT_RUN_ARGS.copy()
        config = parse_config(CONFIG_DEFAULT)
        config["hazards"]["floods"]["simulate"] = False  # disable flood simulation
        config["end_time"] = config["start_time"] + timedelta(days=10)
        args["config"] = config

        model: GEBModel = run_model_with_method(
            method=None,
            close_after_run=False,
            **args,
        )
        model.run(initialize_only=True)
        data_folder: Path = Path("data")
        data_folder.mkdir(parents=True, exist_ok=True)

        rivers: gpd.GeoDataFrame = model.hydrology.routing.get_active_rivers().copy()

        start_time = model.spinup_start
        end_time = model.run_end + model.timestep_length

        model.close()

        retention_basins: gpd.GeoDataFrame = rivers[["geometry"]].copy().to_crs(3857)
        retention_basins.geometry = retention_basins.geometry.centroid
        retention_basins = retention_basins.to_crs(4326)
        retention_basins["ID"] = np.arange(len(retention_basins))
        retention_basins["is_controlled"] = retention_basins.index.astype(int) % 2 == 0
        retention_basins.reset_index().to_file(
            data_folder / "retention_basins.geojson", driver="GeoJSON"
        )

        try:
            build_args = DEFAULT_BUILD_ARGS.copy()
            del build_args["continue_"]

            build_config: dict[str, dict[str, str | bool]] = {}
            build_config["setup_retention_basins"] = {
                "retention_basins": str(Path("data") / "retention_basins.geojson"),
            }
            build_args["build_config"] = build_config

            # copy the original input file
            shutil.copy(Path("input") / "files.yml", Path("input") / "files.yml.bak")

            update_fn(**build_args)
            geb_model = run_model_with_method(
                method="run", **args, close_after_run=False
            )
            assert geb_model.hydrology.routing.retention_basin_data is not None
            assert geb_model.hydrology.routing.retention_basin_ids is not None
            geb_model.close()

        finally:
            # remove retention basin data files
            if (data_folder / "retention_basins.geojson").exists():
                os.remove(data_folder / "retention_basins.geojson")

            # restore original input file
            if (Path("input") / "files.yml.bak").exists():
                shutil.copy(
                    Path("input") / "files.yml.bak", Path("input") / "files.yml"
                )
                os.remove(Path("input") / "files.yml.bak")


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_run_yearly() -> None:
    """Test yearly model execution.

    Verifies that the model can run simulations on a yearly
    time step.
    """
    with WorkingDirectory(working_directory):
        args = DEFAULT_RUN_ARGS.copy()
        config = parse_config(CONFIG_DEFAULT)
        config["end_time"] = date(2049, 12, 31)
        config["hazards"]["floods"]["simulate"] = True  # enable flood simulation

        args["config"] = config

        with pytest.raises(
            ValueError,
            match="Yearly mode is not compatible with flood simulation. Please set 'simulate' to False in the config.",
        ):
            run_model_with_method(method="run_yearly", **args)

        config["hazards"]["floods"]["simulate"] = False  # disable flood simulation

        run_model_with_method(method="run_yearly", **args)


@pytest.mark.parametrize(
    ("value", "expected"),
    [
        (True, True),
        (False, False),
        ("true", True),
        ("True", True),
        ("1", True),
        ("yes", True),
        ("false", False),
        ("FALSE", False),
        ("0", False),
        ("no", False),
        ("auto", "auto"),
        ("Auto", "auto"),
    ],
)
def test_parse_overwrite_argument(value: bool | str, expected: bool | str) -> None:
    """Test parsing of overwrite method arguments passed as strings from the CLI.

    Args:
        value: The value to parse.
        expected: The expected parsed value.
    """
    assert parse_overwrite_argument("overwrite_flood_maps", value) == expected


def test_parse_overwrite_argument_invalid() -> None:
    """Test that an invalid overwrite method argument raises a ValueError."""
    with pytest.raises(ValueError, match="overwrite_flood_maps"):
        parse_overwrite_argument("overwrite_flood_maps", "maybe")


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_estimate_return_periods() -> None:
    """Test return period estimation.

    Verifies that the model can estimate return periods for
    extreme events and flood frequencies.
    """
    with WorkingDirectory(working_directory):
        run_args = DEFAULT_RUN_ARGS.copy()
        run_args["config"] = parse_config(CONFIG_DEFAULT)
        run_args["config"]["hazards"]["floods"]["write_figures"] = True
        run_model_with_method(method="estimate_return_periods", **run_args)

    if os.getenv("GEB_TEST_GPU", "no") == "yes":
        flood_maps_CPU: Path = working_directory / "output" / "flood_maps" / "1000.zarr"

        # move the flood maps to a separate folder
        flood_maps_folder_CPU: Path = tmp_folder / "flood_maps" / "CPU"
        flood_maps_folder_CPU.mkdir(parents=True, exist_ok=True)
        flood_maps_CPU.rename(flood_maps_folder_CPU / "1000.zarr")

        with WorkingDirectory(working_directory):
            args = DEFAULT_RUN_ARGS.copy()
            args["config"] = parse_config(CONFIG_DEFAULT)
            args["config"]["hazards"]["floods"]["SFINCS"]["gpu"] = True
            run_model_with_method(method="estimate_return_periods", **args)

        flood_maps_folder_GPU: Path = tmp_folder / "flood_maps" / "GPU"
        flood_maps_folder_GPU.mkdir(parents=True, exist_ok=True)
        flood_maps_GPU: Path = working_directory / "output" / "flood_maps" / "1000.zarr"
        flood_maps_GPU.rename(flood_maps_folder_GPU / "1000.zarr")

        # compare the flood maps
        flood_map_CPU: xr.DataArray = xr.open_dataarray(
            flood_maps_folder_CPU / "1000.zarr"
        )
        flood_map_GPU: xr.DataArray = xr.open_dataarray(
            flood_maps_folder_GPU / "1000.zarr"
        )

        flood_map_CPU = flood_map_CPU.fillna(0)
        flood_map_GPU = flood_map_GPU.fillna(0)

        np.testing.assert_almost_equal(
            flood_map_CPU.values,
            flood_map_GPU.values,
            decimal=1,
            err_msg="Flood maps for the 1000-year return period do not match between CPU and GPU runs.",
        )


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_multiverse() -> None:
    """Test the multiverse functionality with flood events and forecast forcing."""
    with WorkingDirectory(working_directory):
        args = DEFAULT_RUN_ARGS.copy()

        config: dict[str, Any] = parse_config(CONFIG_DEFAULT)
        config["hazards"]["floods"]["simulate"] = True

        forecast_after_n_days: int = 3
        forecast_n_days: int = 5
        forecast_n_hours: int = 13

        forecast_issue_date: datetime = (
            datetime.combine(date=config["start_time"], time=time.min)
            + timedelta(days=forecast_after_n_days)
            + timedelta(hours=forecast_n_hours)
        )
        forecast_end_date = forecast_issue_date + timedelta(
            days=int(forecast_n_days), hours=forecast_n_hours
        )
        config["end_time"] = forecast_issue_date + timedelta(
            days=int(forecast_n_days) + 5
        )

        # inititate a forecast after three days
        config["general"]["forecasts"]["times"] = [forecast_issue_date]
        config["general"]["forecasts"]["provider"] = "test"

        # add flood event during the forecast period
        events: list = [
            {
                "start_time": forecast_issue_date + timedelta(days=1),
                "end_time": forecast_issue_date + timedelta(days=2, hours=12),
            },
            {
                "start_time": forecast_end_date - timedelta(days=1, hours=0),
                "end_time": forecast_end_date + timedelta(days=1, hours=18),
            },
        ]
        config["hazards"]["floods"]["events"] = events

        args["config"] = config

        geb: GEBModel = run_model_with_method(
            method=None, close_after_run=False, **args
        )
        geb.run(initialize_only=True)
        for i in range(forecast_after_n_days):
            geb.step()

        hashes: dict[str, dict[str, int]] = {}
        for bucket_name, bucket in geb.store.buckets.items():
            hashes[bucket_name] = {}
            for var_name, var in vars(bucket).items():
                if isinstance(var, np.ndarray):
                    hashes[bucket_name][var_name] = hash(var.tobytes())

        # setup forecast data
        for forecast_variable, loader in geb.forcing.loaders.items():
            if not loader.supports_forecast:
                continue
            da: xr.DataArray = read_zarr(
                geb.files["other"][f"climate/{forecast_variable}"]
            ).drop_encoding()
            forecast_da: xr.DataArray = da.sel(
                time=slice(
                    forecast_issue_date,
                    forecast_end_date,
                )
            ).chunk({"time": -1})

            # add member dimension
            forecast_da: xr.DataArray = forecast_da.expand_dims(
                dim={"member": [0, 1]}, axis=0
            )

            forecasts_folder: Path = (
                geb.input_folder
                / "other"
                / "forecasts"
                / config["general"]["forecasts"]["provider"]
            )
            forecasts_folder.mkdir(parents=True, exist_ok=True)

            write_zarr(
                forecast_da,
                forecasts_folder
                / (
                    forecast_variable
                    + "_"
                    + forecast_issue_date.strftime("%Y%m%dT%H%M%S.zarr")
                ),
                crs=forecast_da.rio.crs,
            )

        mean_discharge_after_forecast: dict[str | int, float] = (
            geb.multiverse_forecasts(
                return_mean_discharge=True, forecast_issue_datetime=forecast_issue_date
            )
        )

        for bucket_name, bucket in geb.store.buckets.items():
            for var_name, var in vars(bucket).items():
                if isinstance(var, np.ndarray):
                    assert hash(var.tobytes()) == hashes[bucket_name][var_name], (
                        f"Bucket {bucket_name} variable {var_name} has changed after multiverse run."
                    )

        end_date = pd.to_datetime(forecast_da.time[-1].item()).to_pydatetime().date()
        steps_in_forecast = (end_date - geb.current_time.date()).days

        for i in range(steps_in_forecast):
            geb.step()

        mean_discharge: float = geb.hydrology.routing.var.discharge_m3_s.mean().item()

        geb.step_to_end()

        for member, forecast_mean_discharge in mean_discharge_after_forecast.items():
            assert forecast_mean_discharge == mean_discharge

        geb.close()

        flood_map_folder: Path = Path("output") / "flood_maps"
        forecast_folder: Path = (
            flood_map_folder
            / f"forecast_{forecast_issue_date.strftime('%Y%m%dT%H%M%S')}"
            / "member_0"
        )

        # the first flood event in the multiverse is of equal length as in the main simulation
        # so the flood maps should be identical
        flood_map_first_event: xr.DataArray = read_zarr(
            flood_map_folder
            / f"{events[0]['start_time'].strftime('%Y%m%dT%H%M%S')} - {events[0]['end_time'].strftime('%Y%m%dT%H%M%S')}.zarr"
        )

        flood_map_first_event_multiverse: xr.DataArray = read_zarr(
            forecast_folder
            / f"{events[0]['start_time'].strftime('%Y%m%dT%H%M%S')} - {events[0]['end_time'].strftime('%Y%m%dT%H%M%S')}.zarr"
        )

        np.testing.assert_array_equal(
            actual=flood_map_first_event.values,
            desired=flood_map_first_event_multiverse.values,
            err_msg="Flood maps for the first event do not match across multiverse members.",
        )

        # the second flood event in the multiverse is shorter than in the main simulation
        # because the forecast ends before the flood event ends
        flood_map_second_event: xr.DataArray = read_zarr(
            flood_map_folder
            / f"{events[1]['start_time'].strftime('%Y%m%dT%H%M%S')} - {events[1]['end_time'].strftime('%Y%m%dT%H%M%S')}.zarr"
        )

        # the name of the file is midnight before (or on) the end time of the forecast
        flood_map_second_event_multiverse: xr.DataArray = read_zarr(
            forecast_folder
            / f"{events[1]['start_time'].strftime('%Y%m%dT%H%M%S')} - {forecast_end_date.replace(hour=0, minute=0, second=0, microsecond=0).strftime('%Y%m%dT%H%M%S')}.zarr"
        )


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_alternate_universe() -> None:
    """Test the alternate universe functionality."""
    with WorkingDirectory(working_directory):
        args = DEFAULT_RUN_ARGS.copy()
        config = parse_config(CONFIG_DEFAULT)
        config["end_time"] = config["start_time"] + timedelta(days=10)
        args["config"] = config

        geb: GEBModel = run_model_with_method(
            method=None, close_after_run=False, **args
        )
        geb.run(initialize_only=True)

        # Run for 2 days
        initial_steps = 2
        for _ in range(initial_steps):
            geb.step()

        # Capture state hashes before alternate universe to verify restoration
        hashes: dict[str, dict[str, int]] = {}
        for bucket_name, bucket in geb.store.buckets.items():
            hashes[bucket_name] = {}
            for var_name, var in vars(bucket).items():
                if isinstance(var, np.ndarray):
                    hashes[bucket_name][var_name] = hash(var.tobytes())

        # Define do_function and collect_function for the alternate universe
        def do_function() -> None:
            # Modify some state: fully saturate the soil water content in the alternate universe
            geb.hydrology.HRU.var.water_content_m[:] = (
                geb.hydrology.HRU.var.water_content_saturated_m
            )

        def collect_function() -> dict[str, Any]:
            # Collect some data from the alternate universe
            return {
                "mean_discharge": geb.hydrology.routing.var.discharge_m3_s.mean().item()
            }

        # Run alternate universe for 3 steps with elevated soil moisture
        n_steps_alt = 3
        collected_data_elevated_soil_moisture: dict[str, Any] = geb.alternate_universe(
            name="test_alt_elevated_soil_moisture",
            n_timesteps=n_steps_alt,
            do_function=do_function,
            collect_function=collect_function,
        )

        assert isinstance(collected_data_elevated_soil_moisture, dict)
        assert "mean_discharge" in collected_data_elevated_soil_moisture

        # Verify state is restored to what it was BEFORE alternate universe
        for bucket_name, bucket in geb.store.buckets.items():
            for var_name, var in vars(bucket).items():
                if isinstance(var, np.ndarray):
                    assert hash(var.tobytes()) == hashes[bucket_name][var_name], (
                        f"Bucket {bucket_name} variable {var_name} was not restored after alternate universe."
                    )
        assert geb.current_timestep == initial_steps

        collected_data_normal_soil_moisture: None = geb.alternate_universe(
            name="test_alt_normal_soil_moisture",
            n_timesteps=n_steps_alt,
        )
        assert collected_data_normal_soil_moisture is None

        # Run yet another alternate universe for 3 steps with normal soil moisture
        # Verify again that state is restored to what it was BEFORE alternate universe
        for bucket_name, bucket in geb.store.buckets.items():
            for var_name, var in vars(bucket).items():
                if isinstance(var, np.ndarray):
                    assert hash(var.tobytes()) == hashes[bucket_name][var_name], (
                        f"Bucket {bucket_name} variable {var_name} was not restored after alternate universe."
                    )
        assert geb.current_timestep == initial_steps

        # Run the model in normal mode for 3 steps
        for _ in range(n_steps_alt):
            geb.step()

        current_mean_discharge = geb.hydrology.routing.var.discharge_m3_s.mean().item()
        assert (
            collected_data_elevated_soil_moisture["mean_discharge"]
            > current_mean_discharge
        ), (
            "Mean discharge in alternate universe should be greater than in normal mode after saturating soil."
        )

        # Run the model in normal mode until the end.
        geb.step_to_end()
        geb.reporter.finalize()

        report_folder = geb.reporter.report_folder
        assert report_folder.exists(), "Report folder does not exist."

        alternate_report_folder_elevated_soil_moisture = (
            report_folder / "multiverse" / "test_alt_elevated_soil_moisture"
        )
        assert alternate_report_folder_elevated_soil_moisture.exists(), (
            "alternate universe report folder does not exist."
        )

        alternate_report_folder_normal_soil_moisture = (
            report_folder / "multiverse" / "test_alt_normal_soil_moisture"
        )
        assert alternate_report_folder_normal_soil_moisture.exists(), (
            "alternate universe report folder for normal soil moisture does not exist."
        )

        normal_run_data = read_table(
            report_folder
            / "hydrology.landsurface"
            / "bare_soil_evaporation_weighted_sum_m.parquet"
        )
        alternate_run_data_elevated_soil_moisture = read_table(
            alternate_report_folder_elevated_soil_moisture
            / "hydrology.landsurface"
            / "bare_soil_evaporation_weighted_sum_m.parquet"
        )
        alternate_run_data_normal_soil_moisture = read_table(
            alternate_report_folder_normal_soil_moisture
            / "hydrology.landsurface"
            / "bare_soil_evaporation_weighted_sum_m.parquet"
        )
        assert len(alternate_run_data_elevated_soil_moisture) == 3
        assert len(alternate_run_data_normal_soil_moisture) == 3
        assert len(normal_run_data) == 11  # initial day is also included.

        assert alternate_run_data_normal_soil_moisture.equals(
            normal_run_data.loc[alternate_run_data_normal_soil_moisture.index]
        )
        assert not alternate_run_data_elevated_soil_moisture.equals(
            normal_run_data.loc[alternate_run_data_elevated_soil_moisture.index]
        )

        geb.close()


@pytest.mark.skipif(IN_GITHUB_ACTIONS, reason="Too heavy for GitHub Actions.")
def test_share() -> None:
    """Test model sharing functionality.

    Verfifies that the zip file created by the share function
    exists and can be created without errors.
    """
    with WorkingDirectory(working_directory):
        share_fn(
            working_directory=Path("."),
            name="test",
            include_cache=False,
            include_output=False,
        )

        output_fn: Path = Path("test.zip")

        assert output_fn.exists()

        output_fn.unlink()


def test_set_and_clean(tmp_path: Path) -> None:
    """Test setting config values and cleaning a copied model folder with the CLI.

    Initializes a model in a temporary source directory, creates representative
    generated files, copies the full model folder to a second temporary
    directory, updates multiple config values in the copied model with
    ``geb set``, and runs ``geb clean`` on the copy. This verifies that the
    copied config is updated as expected, that only the generated files are
    removed from the copied model, and that the source model remains unchanged.

    Args:
        tmp_path: Temporary test directory provided by pytest.
    """
    source_model_directory: Path = tmp_path / "model_source"
    copied_model_directory: Path = tmp_path / "model_copy"
    updated_spinup_time: date = date(1980, 1, 1)
    updated_start_time: date = date(1981, 1, 1)
    updated_end_time: date = date(1981, 12, 31)

    source_model_directory.mkdir(parents=True, exist_ok=True)

    with WorkingDirectory(source_model_directory):
        init_fn(
            config="model.yml",
            build_config="build.yml",
            region="region.yml",
            working_directory=Path("."),
            from_example="geul",
            basin_id="23011134",
            overwrite=True,
        )
        # a user-written update.yml (geb init does not create one) must survive geb clean
        Path("update.yml").write_text("setup_land_use_parameters: {}\n")

        generated_paths: list[Path] = [
            Path("cache"),
            Path("input"),
            Path("output"),
            Path("logs"),
        ]
        for generated_path in generated_paths:
            generated_path.mkdir(parents=True, exist_ok=True)
            (generated_path / "placeholder.txt").write_text("generated data")

    shutil.copytree(source_model_directory, copied_model_directory)

    runner = CliRunner()
    set_result = runner.invoke(
        cli,
        [
            "set",
            "--config",
            "model.yml",
            "--working-directory",
            str(copied_model_directory),
            f"spinup_time={updated_spinup_time.isoformat()}",
            f"start_time={updated_start_time.isoformat()}",
            f"end_time={updated_end_time.isoformat()}",
            "hazards.floods.simulate=false",
            "report._discharge_stations=false",
            "report.custom_module.custom_var+=true",
        ],
    )

    assert set_result.exit_code == 0, set_result.output

    copied_config: dict[str, Any] = parse_config(copied_model_directory / "model.yml")
    assert copied_config["spinup_time"] == updated_spinup_time
    assert copied_config["start_time"] == updated_start_time
    assert copied_config["end_time"] == updated_end_time
    assert copied_config["hazards"]["floods"]["simulate"] is False
    assert copied_config["report"]["_discharge_stations"] is False
    assert copied_config["report"]["custom_module"]["custom_var"] is True

    clean_result = runner.invoke(
        cli,
        [
            "clean",
            "--yes",
            "--working-directory",
            str(copied_model_directory),
        ],
    )

    assert clean_result.exit_code == 0, clean_result.output

    expected_remaining_files: set[str] = {
        "build.yml",
        "model.yml",
        "region.yml",
        "update.yml",
    }
    remaining_files: set[str] = {
        path.name for path in copied_model_directory.iterdir() if path.exists()
    }
    assert remaining_files == expected_remaining_files

    cleaned_config: dict[str, Any] = parse_config(copied_model_directory / "model.yml")
    assert cleaned_config["spinup_time"] == updated_spinup_time
    assert cleaned_config["start_time"] == updated_start_time
    assert cleaned_config["end_time"] == updated_end_time
    assert cleaned_config["hazards"]["floods"]["simulate"] is False
    assert cleaned_config["report"]["_discharge_stations"] is False
    assert cleaned_config["report"]["custom_module"]["custom_var"] is True

    for generated_directory_name in ("cache", "input", "logs", "output"):
        assert not (copied_model_directory / generated_directory_name).exists()
        assert (source_model_directory / generated_directory_name).exists()
