"""This module contains the version updates for the GEB model. It is used to keep track of the changes that need to be made when updating the model to a new version. The VERSION_UPDATES dictionary contains the version as the key and a list of updates as the value. Each update is a string that describes the change that needs to be made. This module is imported in the build module and used to display the updates when running `geb update-version`."""

import logging
import re
import sys
from typing import TYPE_CHECKING, Any

from packaging.version import Version

from geb.version import __version__

if TYPE_CHECKING:
    from geb.build import GEBModel as GEBModelBuild

VERSION_UPDATES: dict[str, list[str]] = {
    "1.0.1": [
        "[manual] The build method setup_river_surface no longer exists (setup_river_surface_profiles now also makes the river surface and the river slope of the routing grid): remove it from custom build.yml files unless inherited from reasonable_default_build.yml, and delete the line setup_river_surface from input/progress.txt (otherwise `geb build --continue` stops at it). The file grid/routing/dem_water_surface_elevation_m.zarr is no longer used and can be deleted.",
        "[update-method;setup_river_surface_profiles]",
        "[update-method;setup_floodplains]",
        "[manual] Rerun spinup and simulation.",
    ],
    "1.0.0rc2": [
        "[update-method;setup_waterbodies]",
        "[update-method;setup_river_surface_profiles]",
        "[update-method;setup_floodplains]",
        "[update-method;setup_discharge_observations]",
        "[manual] Rerun spinup and simulation to use GDW reservoirs and their construction years.",
    ],
    "1.0.0rc1": [
        "[update-method;setup_hydrography]",
        "[update-method;setup_river_surface_profiles]",
        "[update-method;setup_elevation_zones]",
        "[update-method;setup_floodplains]",
        "[update-method;setup_bankfull_return_period]",
        "[update-method;setup_poorly_drained_soil]",
        "[update-method;setup_weathered_rock]",
    ],
    "1.0.0b39": [
        "[manual] Fully replace your model config with the new format as shown in the examples (geb/reasonable_default_config.yml lists every key). Define the study region in a separate 'region.yml' instead of 'model.yml'. The flood protection rule is now set in model.yml (hydrology.routing.flood_protection) instead of in setup_flood_protection_standards.",
        "[manual] New build methods: add them to custom build.yml files unless inherited from reasonable_default_build.yml: setup_grid_elevation (directly after setup_elevation), setup_elevation_zones (after setup_regions_and_land_use) and setup_river_surface_profiles (after setup_waterbodies).",
        "[update-method;setup_elevation]",
        "[update-method;setup_grid_elevation]",
        "[update-method;setup_floodplains]",
        "[update-method;setup_elevation_zones]",
        "[update-method;setup_geomorphology]",
        "[update-method;setup_soil]",
        "[update-method;setup_vegetation]",
        "[update-method;setup_waterbodies]",
        "[update-method;setup_river_surface_profiles]",
        "[update-method;setup_retention_basins]",
        "[update-method;setup_groundwater]",
        "[update-method;setup_crops]",
        "[update-method;setup_meteorological_stations_observations]",
        "[update-method;setup_flood_protection_standards]",
        "[manual] Rerun spinup and simulation.",
    ],
    "1.0.0b38": [
        "[update-method;setup_hydrography]",
        "[update-method;setup_floodplains]",
    ],
    "1.0.0b37": [
        "[update-method;setup_hydrography]",
        "[update-method;setup_coastal_water_levels]",
    ],
    "1.0.0b36": [
        "[update-method;setup_karst]",
        "[manual] Karst is included in every hydrology run. Add setup_karst to custom build.yml files unless inherited from reasonable_default_build.yml, then rerun spinup and simulation.",
    ],
    "1.0.0b35": [
        "[update-method;setup_elevation]",
        "[update-method;setup_coastal_sfincs_model_regions]",
    ],
    "1.0.0b34": [
        "[update-method;setup_waterbodies]",
    ],
    "1.0.0b33": [
        "[update-method;setup_groundwater]",
    ],
    "1.0.0b32": [
        "[update-method;setup_waterbodies]",
    ],
    "1.0.0b31": [
        "[update-method;set_time_range]",
        "[update-method;setup_retention_basins]",
        "[update-method;setup_hydrography]",
        "[update-method;setup_forcing]",
        "[update-method;setup_SPEI]",
        "[update-method;setup_geomorphology]",
        "[update-method;setup_waterbodies]",
        "[update-method;setup_discharge_observations]",
        "[manual] Rerun the simulation to report discharge at the rebuilt station locations, then rerun evaluation.",
    ],
    "1.0.0b30": [
        "[update-method;setup_retention_basins]",
        "[update-method;setup_elevation]",
        "[update-method;setup_hydrography]",
        "[update-method;setup_flood_protection_standards]",
    ],
    "1.0.0b29": [
        "[update-method;setup_flood_observations]",
        "[update-method;setup_farmer_crop_calendar]",
    ],
    "1.0.0b28": [
        "[update-method;setup_flood_observations]",
    ],
    "1.0.0b27": [
        "[update-method;setup_hydrography]",
    ],
    "1.0.0b26": [
        "[update-method;setup_farmer_crop_calendar]",
        "[update-method;setup_retention_basins]",
    ],
    "1.0.0b25": [
        "[update-method;setup_elevation]",
        "[update-method;setup_geomorphology]",
    ],
    "1.0.0b24": [
        "[update-method;setup_hydrography]",
        "[update-method;setup_geomorphology]",
        "[update-method;setup_discharge_observations]",
        "[update-method;setup_meteorological_stations_observations]",
        "[update-method;setup_groundwater_well_observations]",
    ],
    "1.0.0b21": [
        "[manual] Remove `setup_irrigation_sources` from your `build.yml`. Only required if you don't use the new build.yml format that inherits (see changelog.md)",
        "[update-method;setup_farmer_crop_calendar] Run `setup_farmer_crop_calendar`: `geb update -b build.yml::setup_farmer_crop_calendar`.",
        "[update-method;setup_SPEI] Run `setup_SPEI`: `geb update -b build.yml::setup_SPEI`.",
        "[update-method;setup_pr_GEV] Run `setup_pr_GEV`: `geb update -b build.yml::setup_pr_GEV`.",
        "[update-method;setup_gtsm_station_data]",
    ],
    "1.0.0b20": [
        "[update-python;3.14.4]",
        "[manual] Add `setup_subnational_income_distribution` to your `build.yml`.",
        "[manual] Run `setup_subnational_income_distribution`: `geb update -b build.yml::setup_subnational_income_distribution`.",
        "[manual] Add `setup_flood_damage_model` to your `build.yml`.",
        "[manual] Run `setup_flood_damage_model`: `geb update -b build.yml::setup_flood_damage_model`.",
    ],
    "1.0.0b19": [
        "[create-file;build_complete.txt]",
        "[update-method;setup_hydrography]",
    ],
    "1.0.0b18": [
        "[update-method;setup_forcing]",
        "[update-method;setup_SPEI]",
        "[update-method;setup_pr_GEV]",
        "[update-method;setup_buildings]",
    ],
    "1.0.0b12": [
        "[manual] Re-run `setup_hydrography`: `geb update -b build.yml::setup_hydrography`.",
        "[manual] Re-name `setup_mannings` to `setup_geomorphology` and run `setup_geomorphology`: `geb update -b build.yml::setup_geomorphology`.",
        "[manual] Re-run `setup_discharge_observations`: `geb update -b build.yml::setup_discharge_observations`.",
        "[manual] Only in case of build errors (or later in spinup/run): re-run `setup_household_characteristics`, `setup_crops`, `setup_income_distribution_parameters`, and `setup_create_farms` using `geb update -b build.yml::<method>`.",
        "[manual] Optional but recommended: Re-run `setup_forcing` and `setup_SPEI` for a significant speedup and better SPEI estimation: `geb update -b build.yml::setup_forcing` and `geb update -b build.yml::setup_SPEI`.",
    ],
    "1.0.0b11": [
        "[manual] Rename `setup_soil_parameters` to `setup_soil` in `build.yml`.",
        "[manual] Re-run `setup_soil` and `setup_household_characteristics`.",
        "[manual] Re-run `setup_coastal_sfincs_model_regions`.",
        "[manual] Remove `setup_low_elevation_coastal_zone_mask` from your `build.yml`.",
        "[manual] Add `setup_buildings` to your `build.yml`.",
        "[manual] Models for inland regions need to be rebuild if floods need to be run.",
        "[manual] Re-run `setup_gtsm_station_data` and `setup_gtsm_water_levels`.",
        "[manual] Re-run `setup_buildings`.",
        "[manual] Setup cdsapi for gtsm download (see Copernicus instructions).",
        "[manual] Rename `setup_crops_from_source` to `setup_crops` and use `source_type` rather than `type`.",
        "[manual] Add and run `setup_vegetation` to `build.yml` (e.g., after `setup_soil`).",
        "[manual] Run `uv sync` to update `damagescanner`.",
    ],
}


def get_and_maybe_do_version_updates(
    version_info: str,
    logger: logging.Logger,
    build_model: GEBModelBuild | None = None,
    methods: dict[str, Any] | None = None,
) -> list[str]:
    """Get the version updates that need to be made to update from the stored version to the current version.

    Args:
        version_info: The version string stored in the version file, e.g. "1.2.3".
        logger: The logger instance for logging messages.
        build_model: Builder used to apply automatic updates. If None, only
            describe the required changes. Run each pending method once in
            build-recipe order, then record the current version only after
            all automatic updates succeed. A failed batch leaves the input
            version unchanged and can be retried.
        methods: Arguments for each method from the build configuration.
            Required when build_model is provided.

    Returns:
        A list of strings describing the updates that need to be made to update to the current version.

    Raises:
        ValueError: If inputs are newer than the running code or a migration
            instruction has an invalid format.
        RuntimeError: If an automatic update fails or manual actions remain.
    """
    current_v = Version(__version__)
    stored_v = Version(version_info)
    if stored_v > current_v:
        raise ValueError(
            f"Input version {stored_v} is newer than GEB {current_v}. "
            "Refusing to downgrade the version marker without rebuilding inputs. "
            "Use matching code or explicitly rebuild the inputs before changing their version."
        )

    versions: list[str] = sorted(
        VERSION_UPDATES.keys(), key=Version
    )  # iterate from oldest to newest version
    updates_to_print: list[str] = []
    update_error: Exception | None = None
    methods_to_update: set[str] = set()

    try:
        for update_version in versions:
            v = Version(update_version)
            if v > stored_v and v <= current_v:
                version_updates: list[str] = VERSION_UPDATES[update_version]
                for version_update in version_updates:
                    match: re.Match[str] | None = re.search(
                        r"^\[(.*?)\]", version_update
                    )
                    if match is None:
                        raise ValueError(
                            f"Version update text should start with the update type in square brackets, e.g. [update-python], but got: {version_update}"
                        )
                    update_type, *update_type_arguments = match.group(1).split(";")
                    if update_type == "update-python":
                        if len(update_type_arguments) != 1:
                            raise ValueError(
                                f"update-python update type should have exactly one argument, the python version to update to, but got: {update_type_arguments}"
                            )
                        python_version: str = update_type_arguments[0]
                        # if current version is lower than the required python version, we need to update python
                        if Version(python_version) > Version(
                            ".".join(map(str, sys.version_info[:3]))
                        ):
                            updates_to_print.append(
                                f"Update to Python {python_version}. If you use uv, ensure your uv is updated first: `uv self update`. Then use `uv sync`."
                            )

                    elif update_type == "update-method":
                        if len(update_type_arguments) != 1:
                            raise ValueError(
                                f"update-method update type should have exactly one argument, the method to update, but got: {update_type_arguments}"
                            )
                        method_name: str = update_type_arguments[0]

                        if method_name not in methods_to_update:
                            methods_to_update.add(method_name)
                            if build_model is None:
                                updates_to_print.append(
                                    f"Re-run `{method_name}`: `geb update -b build.yml::{method_name}`."
                                )

                    elif update_type == "create-file":
                        if len(update_type_arguments) != 1:
                            raise ValueError(
                                f"create-file update type should have exactly one argument, the file to create, but got: {update_type_arguments}"
                            )
                        file_path: str = update_type_arguments[0]

                        if build_model is not None:
                            assert build_model is not None
                            logger.info(
                                msg=f"Creating file {file_path} as part of auto-update..."
                            )
                            full_file_path = build_model.root / file_path
                            full_file_path.parent.mkdir(parents=True, exist_ok=True)
                            full_file_path.touch(exist_ok=True)
                        else:
                            updates_to_print.append(
                                f"Add a new file called '{file_path}' in your input folder. In future versions this file will be made automatically."
                            )
                    elif update_type == "manual":
                        if len(update_type_arguments) != 0:
                            raise ValueError(
                                f"manual update type should have no arguments, but got: {update_type_arguments}"
                            )
                        updates_to_print.append(
                            version_update.replace(f"[{match.group(1)}]", "").strip()
                        )

                    else:
                        raise ValueError(f"Unknown update type: {update_type}")

        if build_model is not None and methods_to_update:
            if methods is None:
                raise ValueError("Build methods are required to apply version updates.")
            missing_methods: list[str] = sorted(methods_to_update.difference(methods))
            if missing_methods:
                raise ValueError(
                    f"Required update methods missing from build configuration: {', '.join(missing_methods)}"
                )
            # A method may appear in several historical migrations. Use its current
            # arguments once, in recipe order, so dependencies are rebuilt first.
            for method_name in methods:
                if method_name in methods_to_update:
                    logger.info(f"Performing auto-update for method {method_name}...")
                    build_model.update({method_name: methods[method_name]})

    except Exception as error:
        update_error = error
        if build_model is not None:
            logger.exception("An error occurred while performing version updates.")
        else:
            raise
    else:
        if build_model is not None:
            # The recipe order spans several historical versions, so only the
            # completed batch can safely advance the input version marker.
            build_model.set_current_version()

    if updates_to_print:
        if build_model is not None:
            updates_msg = "\n- ".join(updates_to_print)
            error = f"\n\nIMPORTANT: Make the following changes to update to this version:\n\n- {updates_msg}\n\nTHIS WARNING WILL ONLY BE GIVEN ONCE. If you already did this, you can ignore this.\n"
            logger.error(error)
            if update_error is not None:
                error += "\n\nIn addition, an error occurred during auto-update. Please check the error message above and fix the issue. After fixing the issue, you can re-run the update command to perform the remaining updates and update the version file."
            raise RuntimeError(error) from update_error
        else:
            logger.info(
                "Updates are required to update to the current version. Run geb update-version to perform them."
            )
    elif update_error is None:
        logger.info("Successfully auto-updated.")
    else:  # A first-method failure may not have collected any manual notices.
        error_message: str = "An error occurred during auto-update. Please check the error message above and fix the issue. After fixing the issue, you can re-run the update command to perform the remaining updates and update the version file."
        logger.error(error_message)
        raise RuntimeError(error_message) from update_error

    return updates_to_print
