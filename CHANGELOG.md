# dev
- Routing: the error "Non-finite discharge computed in N kinematic wave reaches" now describes each such reach (grid cell, previous and upstream discharge, sideflow, losses, storage, channel and valley floor parameters, releasing waterbodies and retention basin), so a failure late in a spinup can be traced. Tested in `tests/hydrology/routing/test_local_inertial.py`.
- Fix: spinup stopped with "no bankfull return period for rivers" for a river without cells in the grid and without connected rivers (e.g. a tiny coastal river, Europe_006). Such a river is never simulated and now keeps no return period; only simulated rivers must have one. Tested in `tests/hydrology/routing/test_geometry.py`.
- Fix: spinup stopped with "river reaches represented in the grid have no protection standard" for river reaches without a subbasin polygon (a few short coastal outlet reaches whose drainage area went to their upstream reaches). `setup_flood_protection_standards` now covers every river reach, using the river line for reaches without a subbasin (new `get_reach_geometries`). Affected models must rerun `setup_flood_protection_standards`. Tested in `tests/build/workflows/test_flood_protection.py`.
- Fix: spinup stopped with "no bankfull return period for rivers" when all cells of a river were removed (inside a lake or pruned as a starved channel) and no other river was connected to it (e.g. a short coastal river below a lake). The return period is now read from the river's cells before waterbodies are removed. Tested in `tests/hydrology/routing/test_geometry.py`.
- Version 1.0.3: the GDW reservoir input update (`setup_waterbodies`, `setup_river_surface_profiles`, `setup_floodplains`, `setup_discharge_observations`, and `setup_flood_protection_standards` for river reaches without a subbasin) is registered under 1.0.3 instead of 1.0.0rc2, so inputs at 1.0.0, 1.0.1 or 1.0.2 also get it with `geb update-version`.
- Fix: starting a model failed with "assignment destination is read-only" when the GDW construction years were stored as a whole-number column without gaps (pandas returned a read-only view). New `get_construction_years`, tested in `tests/hydrology/test_waterbodies.py`.
- Tests: the reservoir routing test uses float32 for the hourly groundwater drainage, as the routing now does, and configures its channel mock before assigning it.
- Build: `setup_flood_protection_standards` no longer fails on small coastal subbasins (spits, lagoon shores) that lie just outside the coarse FLOPROS coastline: they take the standard of the nearest FLOPROS polygon within 10 km. Subbasins further away still raise an error.
- Fix: Reading FLUXNET failed with a `KeyError` for sites without a `SITE_NAME` in their BIF file (e.g. ES-LJu); the station ID is now used as the site name.
- Build river slopes for dated GDW reservoirs so their cells can route water before construction.
- River surface: the river surface of the model grid is no longer smoothed. The smoothing moved river levels by metres around weirs and barrages, which put the groundwater stream level above the land in many lowland cells and placed channel beds and bank tops at the wrong level. Channels are still sized on a slope without these steps (`routing/river_slope_m_per_m`). `setup_river_surface` is merged into `setup_river_surface_profiles`. Also fixed the profiles where a tributary joins, which could raise a river by metres over many kilometres.
- Groundwater: beside embanked rivers, river water that seeps into a full aquifer now leaves it at the land surface within the hour, instead of raising heads far above the land. Groundwater drainage and riverbed seepage are solved together every hour, and a full aquifer stores water by compression. MODFLOW now converges at a head change of 1 cm (was 1 mm), which is faster.
- Snow: wet snow packs stay at 0 °C (rounding made about a fifth of them act as dry snow), rain on cold snow refreezes in the same hour, and sublimation uses the latent heat of sublimation.
- Performance (Rhine-Meuse): routing is several times faster with unchanged results, and the land surface is about 3.5x faster with results changing at rounding level (fast-math flags `contract`, `arcp`, `reassoc`). Reporting values at many points is faster.

# v1.0.1
- On Mac, use workqueue threading layer (opentbb does not work there).
- Fixed temporary zarr files never being deleted from the system temporary folder (`$TMPDIR`)
- Make Zenodo adapters more efficient by making less range requests.
- SFINCS writes far fewer files: simulation folders are removed after a successful run (keep them with the new option `hazards.floods.SFINCS.keep_simulation_files`, also needed for `hydrodynamics.animate_flood`), and `sfincs_his.nc`, the `gis/` folder and figures (unless `write_figures` is true) are no longer written.
- MERIT Hydro is now distributed through a password-protected Dropbox folder. When MERIT Hydro tiles are missing, `geb build` now explains how to get the files through Dropbox manually.
- Security: removed the workflow that auto-approved documentation-only pull requests; all pull requests now need a review.

# v1.0.0rc2
- Repair invalid karst polygons before dissolving them in the equal-area grid, including geometry from older caches.
- Reduce DEM memory use for regional floodplain builds by reading only the overlapping window.
- Fail immediately on HTTP 401/403 downloads and allow cached FathomDEM archives without a download token.
- Propagate failed automatic migrations and reject input versions newer than the running code, preventing silent version-marker downgrades.
- Add GDW reservoirs. All HydroLAKES controlled lakes are modelled as reservoirs, and natural lakes are converted to reservoirs when an intersecting GDW Dam or Lake Control Dam has a matching or missing HydroLAKES ID.
- Activate reservoirs from their GDW construction year; before then, their cells route water as rivers.

# v1.0.0
We are very happy to release GEB v1.0.0

# v1.0.0rc1
- Land surface: Macropores hold the water that enters them; it soaks into the soil through their walls and drains down to the layers where they end. Run-on from upper hillslope zones can reinfiltrate lower down. Faster crusting, snow cover, snowfall fraction and interception.
- Subsurface: New weathered-rock layer below the soil, from GLHYMPS (new build step `setup_weathered_rock`). Karst has an epikarst store, and conduit water reaches the streams after a travel time that depends on the distance to the spring. Groundwater drains over the hillslope length of the elevation model, which shortens as the water table rises.
- Routing: Smoothed river surface (new build step `setup_river_surface`), river widths from SWORD v17b, and a bankfull return period that depends on the climate (new build step `setup_bankfull_return_period`). Channel roughness from Bjerklie et al. (2003) with a meander factor. Floodplains are shared between the river segments that flood them, with storage in depressions; floodplain roughness from land cover.
- Reporting: `_bankfull_depths` reports the bankfull discharge (`bankfull_daily_m3_per_s`) instead of the 2-year flood.
- Configuration: Removed `hydrology.landsurface.regolith_vertical_conductivity_divisor`, `hydrology.karst.vertical_conductivity_multiplier`, `hydrology.karst.drainage_response_time_days`, `hydrology.karst.release_time_days` and `hydrology.routing.river_depth.use_observed_width_as_bankfull`; added `hydrology.karst.conduit_spacing_m` and `hydrology.karst.epikarst_release_time_days`.
- Floods: The default flood model is a 30 m grid with a 1 m subgrid.
- Build: New downloads: SWORD v17b and the Köppen-Geiger map. Run `geb update-version` to see which build steps to rerun, then rerun the spinup.
- Evaluation: Updated the flood extent validation plot (colour-blind safe colours, legend with scores, scale bar and north arrow, PNG and PDF output).
- Build: `setup_forcing` no longer retries ERA5-Land chunks that do not exist on Destination Earth (chunks that are entirely sea are not stored, and are read as missing values). Each such chunk was retried five times with waits adding up to 75 seconds, which made the forcing download of regions with open sea in their bounding box take hours instead of minutes. The downloaded data are unchanged.
- Documentation: Migrated from MkDocs to [Zensical](https://zensical.org) (`uv run zensical serve`). BibTeX citations are rendered with pybtex and citeproc-py, so pandoc is no longer needed. Removed the unused MkDocs plugins from the `dev` dependencies, and added IPython as a direct dependency (hydromt-sfincs imports it without declaring it).
- Land surface: Field capacity is the water content at which drainage has become negligible (a flux of 0.01 cm/day; Twarakavi et al., 2009), computed with the conductivity curve of the soil water solver; it was the water content at 10 kPa on a van Genuchten curve. The wilting point follows the Brooks-Corey retention curve of the solver. Interflow and the saturated area use the specific yield of the soil (the pore space that drains to a water table at its base), instead of the pore space above field capacity. Plant-available water is about half as large in loamy soils, so crops are stressed and irrigated earlier. Rerun spinup and simulation.

- Land surface: Soil evaporation slows as a dry layer forms at the surface (Swenson and Lawrence, 2014), in place of the FAO-56 falling-rate coefficient. The grass reference evapotranspiration includes the FAO-56 soil heat flux. Forest transpiration only counts the leaf area above the leafless winter plant area, and plants on karst take water from the epikarst. Shrinkage cracks in clay close as the soil wets. The pedotransfer functions of the topsoil use the porosity at the subsoil bulk density, as loose tillage structure is already carried by the macropores.
- Land surface: Field drains on flat cropland (up to 8 % slope) with mostly poorly drained soil, from HWSD v2 (new build step `setup_poorly_drained_soil`). Macropores empty into the drains when the soil around them is wet. On flat land, perched water also flows sideways to the streams.
- Forcing: MSWEP precipitation is corrected for wind-induced gauge undercatch (Kochendorfer et al., 2017).
- Water demand: Domestic users return their withdrawal minus a consumptive share to the rivers, and river intake is limited by the daily river flow.
- Groundwater: Riverbed seepage passes the riverbed and the aquifer in series.
- Evaluation: Daily discharge is compared over whole UTC model days.
- Data catalogue: Corrected DOIs, URLs and licences of several datasets. `size`, `license` and `fetch` of the data catalogue commands handle multi-file datasets, duplicates and region-specific entries.
- Build: Run `geb update-version` and the new build step `setup_poorly_drained_soil`, then rerun the spinup.

# v1.0.0b39
- Configuration (breaking, update custom `model.yml` files): Run settings sit at the top level, `agent_settings` is now `agents`, and the former `parameters` section is split over `hydrology` and `agents`. Unknown keys are rejected. The region moved to a separate `region.yml`. `geb run --with section.key=value` changes a setting for one run.
- Land surface: More physical soil (stones, a weathered-rock layer below 2 m, thinner soil on steep slopes), infiltration (crusting, macropores, frozen soil), saturated area and interflow, FAO-56 dual crop coefficient evapotranspiration, improved snow, and up to three elevation zones per cell. The kernel runs considerably faster.
- Land surface: Interflow and the saturated area follow from one hillslope store (Sloan and Moore, 1984). Macropore infiltration follows clay content, bulk density and land use (Jarvis et al., 2013), replacing `macropore_infiltration_capacity_mm_per_h` (remove it from custom `model.yml` files). The bulk density of the forest topsoil follows its organic matter (Adams, 1973).
- Groundwater: Groundwater drains to the river every routing hour, replacing the MODFLOW river drain. Conductivity decreases with depth, and heads are reported at observation wells.
- Routing: Floodplains and levees (FLOPROS standards), roughness that follows slope and hydraulic radius, and a riverbed from FathomDEM river surface profiles shared with SFINCS. Several water-balance fixes.
- Build: New methods `setup_grid_elevation`, `setup_river_surface_profiles` and `setup_elevation_zones`; run `geb update-version` to see which methods to rerun.
- Evaluation: The dashboard shows evapotranspiration at FLUXNET towers.
- Agents: Fixed industry and livestock water use, which happened on only one day per year. Farmer irrigation now follows depletion of available water, with yearly limits per water source.

# v1.0.0b38
- Fixed a build failure in `setup_coastal_water_levels` for small coastal models without any GTSM station inside their bounds: the nearest offshore stations are now used, with a warning in the log.
- Fixed a build failure in `setup_region` (shape mismatch between MERIT Hydro flow direction and elevation) for some regions: merged MERIT Hydro tiles now get exact 3-arcsecond grid coordinates, so all MERIT Hydro variables are clipped to the same pixels.
- Fixed spinup failing with "divide by zero encountered in log" in the crop market's price model when a crop has years without production: those years are now left out of the price regression instead of setting production to 1. With the dynamic market enabled, a crop that is grown but has no estimated price model now raises a clear error.
- `geb init` no longer creates an `update.yml`, and the example `update.yml` is removed (it was getting out of date). `geb update` still works with an `update.yml` you write yourself, or with `-b build.yml::<method>`.
- Crop prices: a crop without FAOSTAT prices in a country now gets the median price per year over all countries in its trade region (previously only countries inside the model region were considered). If no country in the trade region has prices for a crop that farmers grow, the build stops with a clear error. Countries that are not in the trade-region dataset now also raise a clear error, instead of using the prices of a "similar" country.
- Crop prices: the model crop "oil palm" now uses the FAOSTAT farm-gate price of "oil palm fruit" instead of the price of processed "palm oil", matching the oil palm yields (fresh fruit). Rebuild crop prices (`setup_crop_prices`) to update existing models.
- Updated hydromt-sfincs from 2.0.0rc3 to the official 2.0.0 release
- At the start of every run or spinup (also when continuing from a checkpoint), the GEB version is written to `geb_version.txt` in the run's output folder, and, when GEB runs from a git checkout, the commit of the GEB source to `git_commit.txt`. The discharge evaluation dashboard shows both.
- Models can now be built and run for regions without cultivated land or buildings (e.g. small dryland, desert or mountain basins). Such models get zero farmers and/or zero households instead of failing during the build.
- Fixed `geb evaluate` failing with "ufunc 'isfinite' not supported" for models without any discharge stations.
- Fixed a build failure in `setup_crop_prices` ("zip() argument 2 is longer than argument 1") for regions without any crop price data; general inflation rates are now used for those regions.
- Removed use of `inplace=True` in pandas methods where it is deprecated as of pandas 3.1 (`rename`, `drop`, `set_index`, `reset_index`, `dropna`, `Series.fillna`), which caused deprecation warnings during model building.
- Fixed a build failure in `setup_region` ("cannot align objects ... along y") for some regions, caused by tiny floating-point differences between the coordinates of the MERIT Hydro elevation and flow direction data.
- Fixed GeoDataFrame type preservation when assigning SFINCS discharge-point names.
- Added option to start SFINCS simulations with rivers filled using the stored burned-channel depth, improving the initial water levels.
- Added `cmip6_model` option to `setup_forcing` (default `gfdl_esm4`) and made it consistently available through the forcing build methods. CMIP6 cache files are now stored per model (`cmip6_combined_deltas_{model}.zarr`); previously cached CMIP6 files are no longer used and can be deleted.

# v1.0.0b37
- Estimate river channel geometry directly using the local inertial solver rather than relying on empirical power laws.
- Modularize routing architecture into topology, geometry, solver, and kernel modules, with performance optimizations (precomputed lookup tables for $h^{4/3}$, fused kernels, multithreading, and reduced memory allocations).
- Cleaned confluence forward inflow limiting to use strictly physical stage limits, removing artificial static $1/\sqrt{N}$ CFL time-step penalties.
- Include river channel transmission losses during streamflow routing to account for riverbed percolation.
- Assign retention basins to dominant rivers within a configurable search radius, and release water dynamically only on the falling limb below a 0.85 threshold factor.
- Improve runoff concentration time using the Kerby method.
- Add setup of boundary outflows for hydrodynamic flood simulations with SFINCS.
- Save model version in store metadata (checkpoint.json) and verify model version compatibility on loading, warning if spinup needs to be rerun.
- Various improvements to dashboard.
- SFINCS is now run with a native binary by default (`/scistor/ivm/GEB/sfincs/bin/sfincs`, or `sfincs-gpu` when a GPU is detected). Apptainer and Docker remain available by setting the `SFINCS_RUNTIME` environment variable to `apptainer` or `docker`.
- Now set ssp-rcp for climate change projection based on model ssp setting.
- Fixed `assign_crops` build failure when a cell's rounded rainfed (or irrigated) farmer count had no available crop fractions; those farmers are now assigned to the other group.

# v1.0.0b36
- Fixed CMIP6 download requesting historical years 2015-2016 and future years starting in 2017, which left a two-year gap and made the delta calculation fail. Historical now covers 1950-2014 and future 2015-2100; cached `cmip6_future_*.zip` files must be deleted and redownloaded.
- Add karst storage to all hydrology runs, with a default release time of 10 days. Update inputs and rerun spinup.

# v1.0.0b35
- River-outflow history is now automatically always reported (i.e.we remove the `report._outflow_points` option; old configurations containing it remain compatible, but its value is ignored.
- Use FathomDEM as default instead of FABDEM.
- Integrated interactive chart data bundles directly into the single discharge dashboard HTML file.
- Implement capillary rise in the Ross solver.
- Fixed rare floating-point precision underflow in `infiltration` during profile saturation recharge subtraction that caused slightly negative `topwater_m` and false `direct_runoff` in the land surface model.
- Fixed a build failure when a coastline is already a single `LineString` and cannot be passed to `shapely.ops.linemerge`.
- Replace the GTSM sea-level projections with IPCC AR6 projections, allowing selection of additional SSP scenarios and uncertainty quantiles.

# v1.0.0b34
- Fix for trapped waterbody cells. Only classify waterbody as trapped if they are both down- and upstream of the same waterbody.
- Pruned starved river cells originating from active non-outflow waterbody cells to avoid zero-discharge hydrodynamic river reaches.

# v1.0.0b33
- Implement groundwater fluxes at catchment boundaries. This is especially important when modelling small catchments. Previously there was essentially a wall around the catchment, while groundwater can now enter or leave the catchment based on prescribed heads based on GLOBGM (by default). Oceans have a groundwater head of 0 now,
- Fixed SFINCS subgrid build crashing with `Lengths of inputs do not match` when a subgrid tile only contains a sliver of a river for which no river bed level can be estimated; such tiles are now left unburned.

# v1.0.0b32
- Removed defaults from ParametersConfig in configuration schema so that all parameters must be explicitly set via reasonable_default_config.yml or model.yml, and added groundwater_hydraulic_conductivity_multiplier to the schema.
- Detect waterbody outflow points in model build process rather than the run.
- Added non-negativity checks for topwater, surface runoff, and other land surface water storages and fluxes in `LandSurface` validation under `__debug__`, exporting diagnostic snapshots as `diagnostic_landsurface_water_error_cell_{index}.npz` on failure.
- Added `use_observed_width_as_bankfull` configuration flag to routing river depth parameters (default `true`) allowing observed channel widths to be used directly as bankfull widths with depth scaled by hydraulic continuity, while preserving previous reach-specific alpha scaling behind the flag for easy reversion.
- Fixed bankfull depth hydraulic continuity scaling to use baseline default hydraulic geometry parameters (alpha and beta) when calculating expected channel width, correctly scaling channel depth inversely with observed widths without flow ratio cancellation or depth explosion.
- Precomputed waterbody outflow points in `setup_waterbodies` exported as `grid/waterbodies/waterbody_outflow_points`, breaking ties using minimum elevation.
- Detected and absorbed trapped river cells (cells between non-outflow waterbody cells that drain into and reconnect with waterbodies) into the upstream waterbody ID in `setup_waterbodies`, preventing stranded river cells with starved flows and depth estimation errors.
- Fixed channel shape exponent in routing to properly model parabolic channels (shape_exponent = 0.5) and scaled hydraulic geometry mean channel depth to centerline bankfull depth (h_centerline = 1.5 * h_mean), preserving bankfull flow area and channel conveyance.
- Assert realistic calculated bankfull river depth
- Removed obsolete river width and depth estimations from SFINCS root model build, directly using river widths, depths, and Manning roughness estimated by routing.
- Inherit upstream observed channel widths for unrepresented river reaches, combining multiple upstream widths at confluences via Leopold-Maddock power-law summation (W = (sum W_i^(1/beta))^beta) and scaling channel depth using hydraulic continuity.
- Maintain channel conveyance and wave celerity during overbank flood events.
- Lowered the lowland river Manning roughness floor from 0.025 to 0.020 for flat and large rivers.
- Added include_rivers_not_represented_in_grid option to get_active_rivers and select_active_rivers so bankfull discharge, width, and depth are reported for all unrepresented river segments.
- Added update_channel_geometry to LocalInertial routing solver ensuring both bankfull depth and river width are properly updated and synchronized during simulation.
- Fixed bankfull river width and depth estimation for rivers without observed width so that bankfull geometry is estimated from simulated discharge (Q_2) and geomorphic power law parameters (alpha and beta) rather than falling back to the default channel width.
- Added special reporter `_bankfull_depths` to export yearly bankfull depth across the river network as `bankfull_depths_m.geoparquet`, and yearly bankfull depth and discharge at discharge stations as consolidated parquet tables.
- Added support in reporter for exporting from (geo)dataframes.
- Added bankfull discharge reference line visualization in the discharge dashboard interactive time-series plots.
- Added interactive popup time-series plots for river segments in the discharge dashboard displaying yearly bankfull discharge, channel width, and channel depth over time.
- Dynamically scale river line widths and colors in the discharge evaluation dashboard based on simulated end-of-run channel width (linear scaling) and depth (light-to-dark blue gradient).
- Added bankfull river depth estimation via hydraulic continuity derived from simulated 2-year flood discharge (Q_2) based on Andreadis et al. 2013. For channels with too observed width, the depth is scaled inversely with width to conserve volume.
- For flood simulatons use channel depth and width from the hydrological model directly. Remove options power_law and mannings in flood simulatons.
- Improve local inertial boundary conditions.
- Fixed cascading waterbody-to-waterbody routing transfers in local inertial routing so connected natural lakes dynamically transfer releases each substep.
- Allow ReturnPeriodModel to work with zero discharge by returning zero for these special cases.

# v1.0.0b31
- Reduce size of discharge evaluation HTML dashboard. 
- Vectorized GPD bootstrap goodness-of-fit testing in extreme value analysis, speeding up threshold selection by ~80x and removing early stopping parameters.
- Use np.float64 in accumulation of soil moisture in water balance check. This caused an error if rare cases that was just an accumulation error.
- Use a fixed 95th percentile threshold for significantly faster return period estimation for bankful discharge estimation.
- Removed the MCP server (`geb server`), documentation, and the `mcp` dependency.
- Resolved all ty check errors.
- Made the MSWEP_URL environment variable optional when all required MSWEP precipitation data is already available locally.
- Implement two-layer snowpack.
- Fixed unit inconsistency in kinematic wave routing evaporation limiter where volumetric flow rates and per-length rates were mixed.
- Add retry logic for chunk downloads and limit concurrent connections in Destination Earth ERA5 adapter to prevent connection errors.
- Export multi-entity special reporters (such as retention basins, meteorological stations, and outflow points) as single consolidated Parquet files.
- Disable station time-series and return-period figure exports by default in discharge evaluation; enable them with `--export-timeseries-plots true` and `--export-return-period-plots true`.
- Major re-organization of the hydrological evaluation code. This considerably shortened `evaluate/hydrology.py`, and all of its former contents are now distributed in various workflow scripts. 
- Changed discharge skill score calculation, from package-calculated skill scores to the raw skill score formulas.
- Add `--export-timeseries-plots false` to discharge evaluation to skip static station time-series images while keeping the dashboard and skill-score plots.
- Added the calculation of seasonal discharge metrics
- Improved how GRDC stations are matched (in `build/workflows/discharge_snapping.py`) 
- Implemented a GRDC timezone correction, as GRDC data represents the local timezone. 
- Integrated GRDC-Caravan dataset to get more insight into the relationship between catchment properties and skill score. 
- The discharge dashboard is considerably improved. For example, a) it now shows stations NOT included in the hydrological evaluation, including the exclusion reason b) it visualizes the discharge station snapping procedure and c) it shows the GRDC caravan catchment attributes.
- River slope is now configurable using `minimum_river_slope_m_per_m`.
- Added an option to create a data package for scientific publication, which can be uploaded at Zenodo (includes station metadata, raw simulaton files and skill scores) 
- Implemented the `early_warning.py` module outside of `households.py`, launching the latest GEB-IbF system, including options for: area and building based warnings; warning communication weighted by socio-economic factor; time-dependent damage reduction.
- Users need to run `setup_warning_communication_weights` to enable the warning communication efficiency based on socioeconomic factors.
- Parameterization of settings in the `model.yml`. Increased overall efficiency and usability of the early warning system.
- Improved the setup for `critical_infrastructure_warning_strategy`, which now depends on asset type instead of strategy id.
- Added the option to download and process hindcasts using the MARS API. For that, `setup_forecasts` has additional arguments: forecast_product, hindcast_cycle_start, hindcast_cycle_end and n_hindcast_years.
- Added a cost-benefit analysis for governments to raise flood protection standards based on household damage reductions. Enable this by setting `agent_settings.government.adaptation.mode: cba` in the model config.
- Added `geb evaluate hydrodynamics.animate_flood` to render 2D flood-depth animations from SFINCS outputs. To enable per-timestep maps, set `hazards.floods.flood_map_output_interval_seconds` (e.g., `3600` for hourly) and rerun the model; then run `geb evaluate hydrodynamics.animate_flood --run-name default` (see `--help` for options).
- Added a cost-benefit analysis for governments to raise flood protection standards based on household damage reductions. Enable this by setting `agent_settings.government.adaptation.mode: cba` in the model config.
- Added `geb evaluate hydrodynamics.animate_flood` to render 2D flood-depth animations from SFINCS outputs. To enable per-timestep maps, set `hazards.floods.flood_map_output_interval_seconds` (e.g., `3600` for hourly) and rerun the model; then run `geb evaluate hydrodynamics.animate_flood --run-name default` (see `--help` for options).
- Added `setup_flood_protection_standards` build method to process FLOPROS flood protection standards. Subsequently these flood protection standards are used to initialize the flood protection standards for each subbasin in the model domain.

# v1.0.0b30
- Implement evaporation for retention basins using a constant area based on maximum storage and a depth of 3 meters.,
- Added optional external discharge skill-score comparisons for Google Streamflow, GloFAS, and PCR-GLOBWB/Utrecht.
- Expanded discharge metrics with original/modified KGE, KGE components, NSE, Pearson r², RMSE, and RRMSE.
- Added skill-score maps, boxplots, external KGE comparisons, upstream-area diagnostics, and dashboard summaries.
- Improved the interactive discharge evaluation dashboard, and remove the option for static dashboards. 
- Add a `--method-arg KEY=VALUE` option to `geb exec` (e.g., `geb exec estimate_return_periods --method-arg run_name=default`) and fix spinup and run discharge not being concatenated for return period estimation.
- Add hydrograph shape methods for floods. Instead of assuming a triangular shape, the shape of the hydrograph can now be derived from historical GEB discharge.
- Add a CLI option to run yearly mode multiple times (e.g., `geb run-yearly --multi --n-runs 5`) and write each run to its own output folder.
- Add new option (and implement) that you can only simulate floods in a subset of the basins in the larger region.
- Implement general method for setting up an alternative universe.
- Make it possible to report data from the alternative universe.
- Fix bug for coastal regions where due to "holes" in deltadtm for lakes and reservoirs while fabdem was not used because it was only used above 30 meters. Solved by instead always using fabdem by default and overwriting with deltadtm where available.
- Remove redundant iteration from kinematic routing.
- Add option to run and spinup "--skip-done". When turned on, we first check if the model was not already done and if so, don't run.
- Set default of writing figures for SFINCS to false in reasonable default config. For example, writing the return period figures is about 10 times as slow as the actual calculation. Of course, users can set this to true whenever needed in their own config!
- Implement custom and improved algorithm for river burning. Currently only works for the non-subgrid mode of SFINCS.
- Add a `--method-arg KEY=VALUE` option to `geb exec` (e.g., `geb exec estimate_return_periods --method-arg run_name=default`) and fix spinup and run discharge not being concatenated for return period estimation.
- Add hydrograph shape methods for floods. Instead of assuming a triangular shape, the shape of the hydrograph can now be derived from historical GEB discharge.
- Make a new option for subbasin selection for flood simulations (new default): 'auto'. This automatically selects only subbasins that have their bankful discharge exceeded and only simulates flood events for those subbasins.
- For return period maps, we simulate subbasins one by one. Each simulation includes the downstream subbasin as well. This downstream subbasin also has inflow from other rivers. In this update the downstream subbasins also receive water from sidestreams (all-year mean).

# v1.0.0b29
- Load return-period flood maps from the spinup output folder (output/{spinup_name}/flood_maps/{return_period}.zarr).
- Re-organize evaluate hydrodynamics to have all functions outside the method body.
- Make destination earth API more robust (twice).
- Use localtime rather that UTC time for logging.
- Use Event tuple rather than dictionary to track events through model.
- Refactor evaluation of hydrodynamics. There is now a new "evaluate_flood" that evaluates the flood observations set in the build process. In the future, "evaluate_hydrodynamics" should be removed entirely, but we first need to add the ability to add custom flood maps to the setup_flood_observations build method.
- Several fixes for hydromt-sfincs 2.0.
- Update to pandas 3.0. This update has been prepared for a while and tested, but there may be potential issues popping up due to different copy behaviour in pandas 3.0. See [here](https://pandas.pydata.org/docs/whatsnew/v3.0.0.html#consistent-copy-view-behaviour-with-copy-on-write) for more details.

# v1.0.0b28
- Add setup_flood_observations build method working with WorldFloodsV2
- Automatically run SFINCS for events that are set up for validation in addition to configured events.
- Fix: also set nodata in zarr default zarr.json-file for correct displaying in QGIS.
- Require MERIT Hydro dir/elv tiles to be downloaded manually and report missing tile filenames during build.
- Update MODFLOW to v6.7 ([#801](https://github.com/GEB-model/GEB/issues/801)).
- Reorganize output folder so that all output files are saved under the run name ([#852](https://github.com/GEB-model/GEB/issues/852)). This allows us to keep files from different runs nicely separated.
- Migrate to new Destination Earth API ([#846](https://github.com/GEB-model/GEB/issues/844)).
- Interactive charts option for discharge plots on evaluation dashboard. 
- Simplification and optimalization of geb init-multiple functionality, solving https://github.com/GEB-model/GEB/issues/629
- Improve flood plain delineation when flood plains are very flat. Now flood plains outside the subbasins of interest are included when they are hydrologically connected.

Important notes:
- In this version, the output folder is re-organized. For a specific run name (e.g., default or spinup) all files (i.e., reported data, evaluation data, flood maps etc.) are saved in the folder output/run_name.

# v1.0.0b27
- Fix error with zero discharge in routing, closing [#819](https://github.com/GEB-model/GEB/issues/819)
- Make model building fully deterministic ([#821](https://github.com/GEB-model/GEB/issues/821)).
- Implement retry mechanism for 429 web error GLOPOP-SG data adapter. Zenodo rate limited making too many range requests. If we get rate limited now, we now go to sleep for a bit and try again later.
- Further reduce memory use of reporter by using numpy views for identical time series data.
- In a recent change, discharges were explicitly set to nan in waterbodies (good). This led to a case where rivers had 0 river width in the hydrodynamic model, which led to raised errors. Now, we fix this by looking further downstream of waterbodies to find a valid discharge for estimating river widths. This is also better, because perviously the default alpha for river width was used.
- Do not simulate flood events for rivers that are fully in waterbodies. We do so by updating the "represented_in_grid" for water bodies.
- In a recent change, discharges were explictly set to nan in reservoirs (good). This led to a case where rivers had 0 river width in the hydrodynamic model, which led to raised errors. Now, we fix this by looking further downstream of reservoirs to find a valid discharge for estimating river widths. This is also better, because perviously the default alpha for river width was used.
- Add `geb tool merge` command to merge outputs from multiple GEB cluster sub-models into a single merged model directory that can be evaluated directly with `geb evaluate`.
- Add `plot_skill_score_maps()` to plot skill scores per station on a satellite basemap for each metric.
- Update `plot_skill_score_boxplots()` with violin + boxplot panels for KGE, NSE, R², RMSE and RRMSE, including support for overlaying external reference model (e.g. LISFLOOD) results.
- Add R², RMSE and RRMSE to discharge evaluation metrics at hourly, daily and monthly frequencies.
- Stations with fewer than 5 years of paired observations are skipped in `evaluate_discharge`.
- Lakes and reservoirs are now shown as dot markers in the interactive discharge evaluation map.
- Include height above nearest drainage (HAND) for later use.

# v1.0.0b26
- Write new model version after each version update in `geb update-version`. This way, when the model is updated multiple versions ahead, and one of the updates fails, the version updates that succeeded are still "saved".
- Recently, there have been a lot of supply chain effects, where packages contained malicious code or instructions. To avoid most of these issues, but at the same time get relatively new updates (including those with important security updates) we limit any package updates to packages that are at least 3 days old in the uv.lock file. Here we use uv's exclude-newer option.
- Move to using a two-layer snowpack instead of one.
- Update routing to include retention basins. By default no retention basins are set (all -1), however a dataset can be passed to set up retention basins. These basins can retain water during flood peaks, and slowly release water during low-flow periods. Set up using `setup_retention_basins`.
- Fix case where river discharge was 0 in waterbodies (OK), but led to division by zero error in determining alpha for river widths ([#819](https://github.com/GEB-model/GEB/issues/819)).
- Use MIRCA-OS crop calendars rather than MIRCA2000 ([#813](https://github.com/GEB-model/GEB/issues/813)).
- Pre-allocate numpy arrays in reporter for both time and data. This uses significantly less memory as compared to Python lists, and because arrays are pre-allocated they do not cause RAM issues very late in the run but immediately instead.
- Include an array tracking household expected annual damages (based on adaptation status). 
- Support exporting household attributes (such as ead) using the reporter in run_yearly.
- When multiple outflow basins were selected that are not coastal basins, it could happen that some basins were erroneously excluded. This is now fixed.
- Support new Destination Earth keys ([#844](https://github.com/GEB-model/GEB/issues/844)).

# v1.0.0b25
- Fix cases where subgrid elevation could be nan in coastal areas and DEM was not available. This ultimately leads to an error in the land surface model (propagating nans).
- Remove unused config reading in `geb update-version` that prevented using working directory update version too.
- Include a delta approach to account for changes in precipitation and temperature under climate change in creating return period maps. To adjust forcing data to future climate, add the `representative_forcing_year` argument to `setup_forcing` in the build.yml to indicate the year for which you want to fast-forward the forcing data.

# v1.0.0b24
- Add `mode="off"` option to `setup_waterbodies` to completely disable waterbodies, or `mode: "lakes_only"` or `mode: "reservoirs_only"`.
- Add `--debug-method "method_name"` to `geb build` to filter the build to only run the setup region and any other methods that are required to run that specific method. For debugging purposes only.
- Update DeltaDTM adapter to download continent ZIP files, unpack them, and then save the unpacked files on disk. This avoids issues with temporary files.
- Load GLOPOP-SG files directly in memory, rather than first writing to disk and then loading to memory.
- Improve alignment of data that goes into land surface model, reducing memory contention. And various other optimizations in land surface model.
- Fix "Inflation not set when model runs to final year of data that was created in build process" ([#808](https://github.com/GEB-model/GEB/issues/808)).
- Flood events could not and still cannot be simulated during the spinup. However, this was not clear and a funny error about missing files was raised. Now this situation is detected and a clear error is raised ([#806](https://github.com/GEB-model/GEB/issues/806)).
- Simplify and speed up reading of forcing data. Before we used chunks of only 24 hours and used complex async reading to make it fast. Now that we use much larger chunks and efficient masking, the asynchronous reading made things overly complex and error prone. Simplifying the reading (e.g., dropping the async reader) while optimizing the indexing makes the model 10-20% faster in the test region. The difference is negligible in large regions.
- Switch to Ross methodology for vertical soil water balance. This improves stability model speed.
- Switch to Côté-Konrad kappa-based method for calculating soil/water heat conductivity. This uses no power functions and is much faster to compute.
- Use titles for names in GRDC discharge plots.
- Several updates for visualization of discharge evaluation. Switch to different background, use consistent coloring, replace scatter plot with return period plot.
- Large number of optimizations in LSM making the model significantly faster again.
- Speed up sampling from subgrid to HRUs using multi-processing.
- Support 0 delay of runoff concentration.
- Set variable runoff concentration variable to 1.0 by default (needs spatial discretization).
- Improved layout of profiling txt file.
- Export less data by default.
- Combine various reporter outputs more efficiently.
- Use Zarr ScaleOffset and CastValue codecs instead of numcodecs (which are off-spec and will be deprecated at some point).
- Return median metrics for KGE, NSE etc rather than mean.
- Add FLUXNET (https://fluxnet.org) and GROW (https://zenodo.org/records/15149480) observations to build process. Not yet used in evaluation.
- Export less data by default. If you miss any files that you relied on they can be explicitly turned on in your `model.yml`. See the `reasonable_default_config.yml` for references. This makes the model ~10% faster.
- Combine various reporter outputs more efficiently reducing the amount of (duplicate) files exported. Naming conventions have changed slightly, but code in the evaluation functions was updated accordingly.
- Use Zarr ScaleOffset and CastValue codecs instead of numcodecs (which are off-spec and will be deprecated at some point). Also they are faster.
- Do not convert from grid to HRU and then back to grid for livestock water consumption.
- Abstraction from industry is now assumed to be abstracted from larger rivers only. If we let industry abstract from each grid cell that has any industry, the industrial users abstract water from very small rivers, which also leads to very high groundwater abstraction in those cells because the demand is not satisfiable from the river. This is highly unrealistic. Therefore, we define abstraction areas based on the river network. Each abstraction area is associated with a river of shreve stream order above a set threshold. All water demands from industry are essentially transferred downstream to the river of the abstraction area, and abstraction is assumed to occur from that river.
- All other configuration options that essentially tried to do some of these things above per study area (like custom abstraction) are removed now. Hopefully we can simply reduce the need for configuration options with better defaults!
- Change units that industry and livestock water demand return (now m3/day, was m/day).
- Add surface area ratio to setup_geomorphology.
- Use surface area ratio to set variable runoff.
- Improvement of variable names and unit conventions in land surface model.
- Limit infiltration to most restricted layer and set a simple surface crust to limit infiltration to 20% of saturated conductivity for top layer. Can be improved upon.
- Export evapotranspiration for locations with flux towers.
- Improve visualisation of discharge_evaluation.html. Several things to make it look better, but also make it roughly 33-40% of original size while making it faster loading.
- Report monthly discharge evaluation values too.

# v1.0.0b23
- Add documentation, repository, and issue tracker links to `pyproject.toml` ([#797](https://github.com/GEB-model/GEB/issues/797)).
- Update license specification in `pyproject.toml` to follow PEP 639.
- Re-support running with yearly timestep (fix several small bugs with variables not being available).
- Add `create_plots` to `setup_discharge_observations`. This is because the plots are quite large and take long to generate. Default is false.

# v1.0.0b22
- Remove option to auto-fix build order (now build order should be much more consistent with `reasonable_default_build.yml`) and fix associated tests.

# v1.0.0b21
- Remove `ncpus` config option from SFINCS. CPU count is now always determined automatically from the SLURM environment or system.
- Simplify assigning of crops and irrigation type in build process. Fix bug where sometimes irrigation type was not found.
- Remove setup_irrigation_sources from build process as it is not needed anymore.
- Fix basin delineation for endorheic basins.
- Fix division by zero error for reservoirs that have no long term inflow.
- Reduce RAM usage of reading GTSM data.
- Table-like data is exported as parquet rather than csv (saves lots of space on disk).
- Better compression of reported data. Most importantly, floats are now bitrounded with a maximum error of around 0.01%. In one test, the hourly discharge is now 168MB instead of 487MB.
- In reported spatial data, the time dimension is now the last dimension. This allows for better compressibility (because of spatial auto-correlation). If you make plots and read the data with xarray you likely won't notice. If you read the data in funky ways with numpy, you may need to adapt some scripts.
- Report discharge for outflow points of all rivers instead of just the outflow at the end of the basin with _outflow_points is set to true in the report.
- Use the reported time series tables instead of grid when setting up the SFINCS models and estimating return period values.
- Do not report discharge grid data by default in example (saving lots of disk space). You can re-enable this manually when you need it.
- Remove setting up SFINCS model from gridded data directly. Not needed anymore (see above).
- Fix all typing issues.
- Enable better compression for any table-like data. Mostly targets GTSM data that is now better compressed.
- All agricultural insurances premiums and insured yields are now determined by a new insurer agent named "insurers". The adaptation itself is still within crop_farmers. For index and precipitation insurance functions have been added to estimate candidate spaces for the potential contracts have been added. These estimate strike, exit and rates from the index and income/loss data. Additional insurers functionalities can be added to this agent now. 
- A hydrological year start month parameter has been added. This is a simple variable under "general" in the model.yml that indicates which month of the year the hydrological year starts. The base variable is 1 (january). Crop_farmers, livestock_farmers, market reservoir_operators, waterbodies and insurers take yearly actions at the start of the hydrological year. 
- setup_waterbodies has a new functionality where it can create reservoir command areas just based on the hydrology and reservoirs using the calculate_command_areas setting. 
- Bug fix where unify_crop_variants did not work for farmers for crop rotations with more than 1 crop. 
- self.var.adaptations is now a boolean array. Run `geb update -b build.yml::setup_farmer_crop_calendar` for it to become boolean. 
- setup_SPEI and setup_pr_GEV had issues with the grids not properly being assigned the actual GEV values. Rerun `geb update -b build.yml::setup_SPEI` and `geb update -b build.yml::setup_pr_GEV` to update
- Fix division by zero error for reservoirs that have no long term inflow.
- Fix basin delineation for endorheic basins.
- Table-like data is exported as parquet rather than csv (saves lots of space on disk).
- Better compression of reported data. Most importantly, floats are now bitrounded with a maximum error of around 0.01%. In one test, the hourly discharge is now 168MB instead of 487MB.
- In reported spatial data, the time dimension is now the last dimension. This allows for better compressibility (because of spatial auto-correlation). If you make plots and read the data with xarray you likely won't notice. If you read the data in funky ways with numpy, you may need to adapt some scripts.
- Report discharge for outflow points of all rivers instead of just the outflow at the end of the basin with _outflow_points is set to true in the report.
- Use the reported time series tables instead of grid when setting up the SFINCS models and estimating return period values.
- Do not report discharge grid data by default in example (saving lots of disk space). You can re-enable this manually when you need it.
- Remove setting up SFINCS model from gridded data directly. Not needed anymore (see above).
- Fix all typing issues.
- Reduce RAM usage of reading GTSM data.
- Enable better compression for any table-like data.
- Save GTSM data as zarr with fixedscaleoffset and delta compression. Also adapt GTSM readers in model accordingly.
- Remove all local caching during build to save disk space.
- Enable automatic delta compression of time coordinates in zarr files.
- Reduce RAM usage for models with a complex coastline.
- Fix for differently sized crop maps from MIRCA-OS that led to issues where maps in regions where some maps did not overlap.
- Several optimizations that make the model faster: faster grid-conversions, faster forcing interpolation.
- Some fixes so that the evaluation functions read parquet files rather than the old csv files.
- Fix for interpolation of MIRCA-OS crop data ([#765](https://github.com/GEB-model/GEB/issues/765))
- Make the example build.yml inherit from a new 'reasonable_default_build.yml', allowing seamless updating unless custom settings are used.
- Update pyflwdir to 0.5.11, which has caching of numba functions. Also thus allows removing of custom cached functions in routing.py.
- Fix bug where river widths could be negative in rare cases. This clearly raised an error in the model run, so it doesn't affect any model that ran normally ([#770](https://github.com/GEB-model/GEB/issues/770))
- Fix bugs in DeltaDTM: 1) tiles were not found as a buffer was not present around the coastal mask 2) for large coastal regions, the tiles were deleted, solving [[#783](https://github.com/GEB-model/GEB/issues/783)]
- Different updates to Global Exposure model (GEM), most importantly a detailed mapping of name changes between GEM and GADM 
- Fix bug where `insurance_active` tuple was always truthy; insurance check now uses `any(insurance_active)` in crop farmers (https://github.com/GEB-model/GEB/issues/790).
- Fix wrong config key in `livestock_farmers.py`: was reading from `agent_settings.town_managers` instead of `agent_settings.livestock_farmers`. Since no config was actually used, this didn't have an effect on the model run.
- Fix accounting bug in `get_current_storage()` where topwater was counted twice.
- Replace `efficiency` [0–1] with explicit `return_flow` (m/day) in industry and livestock agents. The `to_grid` conversion for industry and livestock water demand is now performed inside `update_water_demand()`, so both agents return grid-scale arrays directly.
- Speed up `to_grid` by parallelizing and simplifying because only weightedmean was used.
- Split `get_current_storage()` into five sub-methods: `get_landsurface_storage_m3`, `get_overland_flow_buffer_storage_m3`, `get_routing_storage_m3`, `get_waterbodies_storage_m3`, `get_groundwater_storage_m3` for better profiling and clarity. Also sped up some of the functions using numba.
- Cache `current_time` in `set_timestep()` to avoid recomputing date every call.
- Make saving of store and finalization of reporting multithreaded.
- Refactor `Reporter.process_value()` into helper methods (`_write_grid_hru_to_zarr`, `_apply_grid_hru_function`, `_write_agents_to_zarr`, `_apply_agent_function`) for better readability and profiling.
- Adapt `plot_discharge` in evaluate to work with timeseries instead of grid.

To support this version:
- First of all it is HIGHLY RECOMMENDED to remove your own build.yml and replace it with the one in the examples. See `geb/examples/geul/build.yml`. This build.yml inherits from a new `reasonable_default_build.yml` (see `geb/reasonable_default_build.yml`). This will drastrically reduce the number of manual updates you need to do in the future. If you made any changes to your `build.yml` relative to the example, you can only keep those methods in your `build.yml`, which will then override the default ones in the `reasonable_default_build.yml`. If you want to keep the current setup, you need to remove `setup_irrigation_sources` from build.yml.

The following should be run automatically with `geb update-version`, but if you want to do this manually:
- Re-run `setup_SPEI`: `geb update -b build.yml::setup_SPEI`.
- Re-run `setup_pr_GEV`: `geb update -b build.yml::setup_pr_GEV`.
- Re-run `setup_farmer_crop_calendar`: `geb update -b build.yml::setup_farmer_crop_calendar`.
- Re-run `setup_gtsm_station_data`: `geb update -b build.yml::setup_gtsm_station_data`.

# v1.0.0b20
- Completely removed the region_subgrid. This subgrid was very large and led to several issues, including using lots of memory during the build. By refactoring the farms setup, this could be removed completely. This doesn't affect the model run as it never used it. Only internally in the build.
- Refactored setup farms from lowder and created a test. Non-lowder datasets are not supported anymore. This will be added back later in the simplified setup when it is required for a specific purpose.
- Write a custom zarr writer that is able to write chunked data and adapt all build methods to work with this.
- Made numerous changes throughout the build to reduce memory usage. No content changes.
- Set fill depressions to False by default in build. This option uses too much memory for large areas. If needed this can be build in again at the hydrodynamics stage.
- Remove old data catalog entirely, and all references to it. Rename NewDataCatalog to DataCatalog.
- Fix reforestation water balance flux, option 1 route excess to topwater, option 2 source from topwater. This depends on how soil behaves at first time step when forests are planted.
- Add incremental reforestation: set `plant_forest.increment_fraction` (0–1) to plant a fraction of suitable HRUs per call, ranked by restoration potential. Auto-advances each call by skipping already-forested HRUs.
- Add government adaptation pathway: set `agent_settings.government.adaptation.enabled: true` to trigger annual flood, equity, and ecosystem adaptation measures on January 1st based on configurable thresholds.
- Optimize GTSM data catalog, now pre-processing to zarr files.
- Improve CLI help so `geb evaluate --help` list the available evaluation methods.
- Fix issue in the enthalpy calculations. Previously there would be 0 infiltration even when only part of the soil was frozen. In addition, rainfall that didn't infiltrate never warmed the soil (if soil is colder..) which led to situations with too much frozen soil, too much runoff and too much discharge in winters.
- Made quite a few plots and exporters for the water balance plotting. Note that not all plots show a correct balance yet. This is highly likely not due to actual balance errors (they are checked in the running model) but because we don't yet plot the right variables. To be continued..
- Remove support for include_spinup in the evalution. This option was supported sometimes and sometimes not, which led to silent ignores and general over complications. It is still possible to run the evaluate for the spinup (only) by using the run_name: `geb evaluate --run_name spinup`.
- For large scale (multiple basins) only: build stats are now written to CSV files under `build_memory_stats/<cluster>.csv`.  Individual files are made for each basin cluster. 
- New command "geb clean" to reset and delete the data for a model, except the .yml files. Also works for multiple basin clusters/models. 
- The buffer size check fuction (check_buffer_size) is removed as this caused errors but is redundant. 
- Fixes in water circle displaying.
- Update format for custom river discharge time series. See geb/examples/geul/data/discharge_observations
- Make full integration test, now checking discharge with observed discharge in the test_run.
- Fix recent regression where water demand for households was set to 0 except on January 1st.
- Include evaluation tests in the test_run for simplicity. 
- Include global Huizinga curves as alternative to local Endendijk in build and reasonable default config.
- Include setup_subnational_income_distribution to also set up initial subnational income distribution parameters for simulating migration decisions.
- Move evaluation of hydrodynamics to seperate file.
- Also calculate discharge metrics at daily frequency if only hourly data is available.
- Added auto-update for build methods.
- Improve memory usage of setup_soil (hopefully)
- Update to Python 3.14.4.
- Fix variables that were not correctly set in optimized mode.
- Assert that future sea level rise is monotonically increasing, or monotontically decreasing.
- Catch more exceptions where names for regions between several datasets do not match.

To support this version:
- Add `setup_flood_damage_model` to your `build.yml` if it is not already present, then run it: `geb update -b build.yml::setup_flood_damage_model`.
- Add `setup_subnational_income_distribution` to your `build.yml` if it is not already present, then run it: `geb update -b build.yml::setup_subnational_income_distribution`.
- Update to Python 3.14.4. Ensure that you update your uv first (`uv self update`).

# v1.0.0b19
- Add option for filling and raise out of bounds error for sample_from_map.
- Activate dynamic river widths during spinup. During the first years of spinup there may be some small balance errors, but they will resolve over time and in the run (when river width alpha and beta are stable).
- Only re-calculate household water demand every year (performance).
- Set SPEI calibration period to 1960-1990.
- Reduce memory usage during build with custom clip that works with dask.

To support this version:
- Add a new file called 'build_complete.txt' in your input folder. In future versions this file will be made automatically.
- Re-run `setup_hydrography`: `geb update -b build.yml::setup_hydrography`.

# v1.0.0b18
- Add loggers to groundwater model and SFINCS models.
- Close all open figures in SFINCS to reduce memory usage.
- Several fixes in sfincs.py to avoid futurewarnings for pandas 3.0.
- Compress forcing data to 1D. This makes the input folder significantly smaller (~50% depending on the area).
- Reduce area that elevation and land use maps are written for reducing size on disk.
- Remove self.buildings_centroid as attribute (appears not to be used).
- Load in buildings as pandas df, only load geometry data for flood damage calculations.
- Make filling of discharge gaps a lot more efficient (quite some reduction in run speed).
- Make it possible to specify the number of cores using `--cores`. Default is all cores (no change).
- Make an option to auto-fix the build order if it is incorrect.
- Simulate return period based flood events for updating risk perceptions (instead of fixed threshold).

To support this version:
- Re-run `setup_forcing`: `geb update -b build.yml::setup_forcing`.
- Re-run `setup_SPEI`: `geb update -b build.yml::setup_SPEI`.
- Re-run `setup_pr_GEV`: `geb update -b build.yml::setup_pr_GEV`.
- Re-run `setup_buildings`: `geb update -b build.yml::setup_buildings`.

# v1.0.0b17
- Synchronize start and end dates in reasonable default config and example.
- Add .zenodo.json

# v1.0.0b16
- Cleanup logging situation in model. Now each method (except init-multiple) should created their own log file in the logs directory and no additional logs *should* be created.
- Fix several warnings throughout model. And do not ignore some warnings globally.
- Add custom and improved logging in calibration snakemake workflow.
- In calibration, only run init and build if model.yml and build was not completed respectively.

# v1.0.0b15
- Switch back to Python 3.13 due to netcdf reading errors.
- Switch liquid water in snow and snow water equivalent to float64 to avoid floating point imprecision in thick snow layers.
- In case of water balance or enthalpy error export data for single cell that can be used to fix and test water balance seperately.

# v1.0.0b14
- Only create plots during forcing setup if specifically requested with new `create_plots` argument.
- Combine code in forcing.py so that it is more easy to maintain.
- Remove unused setup_land_use_parameters.
- Pre-process GRDC data to zarr with chunks for faster future reads.
- Add object size profile when speed-profile is used.
- Add version of when build was made.
- Switch to Python 3.14
- Make land surface build process more efficient and cleanup. As part of this update, only the original land cover within the SFINCS regions is saved. Therefore, this now depends on setup_coastal_sfincs_model_regions.
- Yield is now computed from actual evapotranspiration and potential evapotranspiration rather than actual transpiration and potential transpiration. This is in line with GAEZ documentation, and also fixes a divide by 0 error.
- Refactor runoff concentration, and solve very small WB bug due to order of operations.
- There is now a new check to check the data version against the model version. If there is a mismatch, an error is given and the user is suggested how to update to the new model version. This only works for fresh builds. If you want to force this behaviour on already existing builds, run `geb update-version`.

To support this version:
- Update to Python 3.14. If using uv, first ensure uv is updated `uv self update`, then run `uv sync` to update Python and packages.
- Move `setup_coastlines` and `setup_coastal_sfincs_model_regions` to above `setup_regions_and_land_use` in your build.yml.

# v1.0.0b13
- combine fabdem loading of elevation and forcing for saving some data on disk
- add memory profiler memray. Use option e.g., geb spinup --profile-memory
- renamed speed profiler to --profile-speed
- remove return statement from setup_forcing that was left behind from a debugging session

# v1.0.0b12
- Reforestation: add government forest planting policy and soil modification workflow.
- Convert suitable cropland/grassland to forest; update soils and remove farmers.
- Reorganized `geb/hydrology/` by moving land surface-related modules (`landsurface.py`, `evapotranspiration.py`, `interception.py`, `snow_glaciers.py`, `potential_evapotranspiration.py`) into a new `geb/hydrology/landsurface/` package.
- Split `soil.py` into `geb/hydrology/landsurface/water.py` (soil hydraulic processes) and `geb/hydrology/landsurface/energy.py` (soil thermal processes).
- Add Leaf Area Index (LAI) integration in soil net radiation calculation to account for canopy shielding and emission.
- Refactor discharge observations to support dual-frequency (hourly and daily) data tables.
- Rename generic `Q_obs` to `discharge_observations` across the codebase for clarity.
- Add frequency labels (hourly/daily) to extreme value analysis and validation plot titles.
- Allow model to run from 1960 onwards (raise clear error if earlier than 1960 is requested).
- Update `parse_demand` in `agents.py` to backward and forward fill water demand data if it doesn't cover the entire model time range.
- Update discharge observation processing to support hourly data and separate observations into hourly and daily tables.
- Update hydrology evaluation to support both hourly and daily observation datasets.
- Add build method to set up reforestation potential (and data catalog entry)
- Add units to all data from `setup_hydrography`
- Compute hillslope length based on drainage density
- Fix: Also set nodata type in _FillValue when using reporter. This is now also correctly loaded with zarr.
- Add geb tool rechunk to allow rechunking of dataset to space-optimized, time-optimized or balanced. Currently using some reasonable defaults, but if needed we can expand this with custom values.
- Add CWatM water demand to new data catalog (and remove from the old one).
- Add `--profiling` option to `geb build/update/alter`.
- Fix: fix for farm sizes that are all on the high end of the distribution.
- Fix: fix for regions with very large coastal areas beyond the riverine grid
- Use figures path for sfincs model to save all figures
- Switch to hourly values for extreme value statistics
- Use maximum of one flood peak per week
- In evaluate make a dataframe without missing timesteps and ensure that return periods are esimated on the same data for observed and simulated for comparison.
- Fix: fix for regions with very large coastal areas beyond the riverine grid.
- Fix: waterbody outflow is larger than waterbody storage (due to floating point imprecision).
- Fix: Added Liechtenstein to trade regions list which allows the model to be built in the Rhine basin
- Move MIRCA-OS to new data catalog.
- Move aquastat to new data catalog.
- Add OECD Income Distribution Database (IDD) to the new data catalog.
- Move Coast-RP to new data catalog.
- Add heat conductivity to deeper soil layers (still missing influence of water).
- Consider soil heat flux in pennmann-monteith.
- Turn of sensible and turbulent heat fluxes in case there is snow.
- Include evaporative cooling and advective heat transport from rainfall. 
- Add a daily soil enthalpy balance check.
- Generalize river snapping.
- Setup example preprocessing for retention basins.
- Fix: Add iso codes for GDL regions where those are missing 
- Fix: Fix error in GLOPOP due to regions with 17 columns, instead of 16
- Fix: Fix missing age (65) in age distribution for households 
- use GDL regions (instead of GADM) for the income distribution parameters 
- Fix: fix bug of farms that are smaller than the subgrid size 
- Fix: fix bug of countries that are not in trade regions (GLOBIOM) 
- Raise error when progress.txt contains duplicates 
- Speedup pr_gev calculation in build.
- Simplify report function arguments.
- Report water balance evaluation plot to evaluate folder.
- Save climate data in weekly chunks, also read in weekly chunks -> significant speedup (~15% is some tests).
- Use full penman-monteith for setup_SPEI.

To support this version:
- Re-run `setup_hydrography`: `geb update -b build.yml::setup_hydrography`
- Re-name `setup_mannings` to `setup_geomorphology` and run `setup_geomorphology`: `geb update -b build.yml::setup_geomorphology`
- Re-run `setup_discharge_observations`: `geb update -b build.yml::setup_discharge_observations`
- Only in case of build errors (or later in spinup/run):
     - re-run `setup_household_characteristics`: `geb update -b build yml::setup_household_characteristics`
     - re-run `setup_crops`: `geb update -b build.yml::setup_crops`
     - re-run `setup_income_distribution_parameters`: `geb update -b build.yml::setup_income_distribution_parameters`
     - re-run `setup_create_farms`: `geb update -b build.yml::setup_create_farms`

Recommended:
- Re-run `setup_forcing` and `setup_SPEI` for a significant speedup and better SPEI estimation: `geb update -b build.yml::setup_forcing` and `geb update -b build.yml::setup_SPEI`

# v1.0.0b11
- Fix numerical precision issues in waterbodies by clamping outflow to not exceed storage when handling float32 outflow with float64 storage.
- Fix GPU instability in SFINCS by disabling h73table parameter that was causing crashes during GPU-accelerated flood simulations.
- `setup_soil_parameters` is removed in favour of `setup_soil` for consistency.
- Add download and processing for soil thickness data.
- DeltaDTM is now also setup for the model region in setup_elevation. 
- Align SFINCS mask padding to the coarse grid so left and bottom edges snap to grid-size multiples.
- Improve inflow, outflow, flood plains and some other things to improve flood risk maps.
- Remove DeltaDTM and GEBCO for non-coastal regions.
- Re-indexing of OBM buildings and creating one household agent per building (per default).
- Support multiple inflow locations.
- (Deep) copy model config on initializing model avoiding reference issues.
- Filter clusters in geb init-multiple based on intersection with coastline if parsed as argument.
- Updated the GLOPOP version (from GLOPOP_SG_V2 to GLOPOP_SG_V3) to resolve missing data in some GDL regions
- Add option for variable runoff in infiltration  
- Simplify coastal model setup. No longer create multiple shapes of connected low elevation coastal zones.
- Moves to new data catalog
 - FAOSTAT
 - GLOPOP-SG
 - UNDP Human Development Index
 - OSM open_street_map_land_polygons
- Support custom DEMs
- Read custom reservoirs and waterbodies from files instead of old data catalog.
- Add LISFLOOD vegetation properties adapter with crop group number and leaf area index support in setup_vegetation.
- Add required = True/False to all build_methods allowing checking of build methods at build start rather than erroring when finally running the model.
- Combine setup_crops and setup_crops_from_source.
- Use LAI to set interception and compute crop factors for forest and grassland.
- Use GTSM station data to get sea level rise for creating (future) coastal flood maps.
- Add MIRCA2000 unit grid and crop calendar entries to the new data catalog and use them in crop calendar setup.
- Move superwell data to new data catalog.
- Switch MERIT Hydro dir/elv datasets to the global cache with a local fallback copy for offline access.
- Change MERIT Hydro to use local GeoTIFF tiles directly instead of intermediate Zarr files.
- Make trade regions inspired by globiom regions and load from file rather than data catalog.
- Move osm land polygons to new data catalog
- Add Global Exposure Model and GADM v2.8 to the datacatalog to assign building damages
- Assign damages categories of the Global Exposure Model to the building geodataframe.
- Calculate building damages both for structure and content using separate vulnerability curves for structure and content. 
- Check which MeritHydro files are present on the shared IVM datadrive. Ignore tiles that are not present in build as these are in the ocean.
- Adjust wind speed computation to use FAO56 specifications.
- Added a gadm_converter dictionary mapping incorrect GADM names to corrected versions in the global exposure model data adapter.
- Moved global exposure model to global cache to deal with request limits (only 60 per hour when unauthenticated, just to prevent this becoming an issue)
- Moved setup_buildings to its own function for quicker updating building attributes after changes. 
- Removed waterbodies from gadv28 for better matching with the global exposure model.
- Added a water level boundary for coastal rivers (for now set to zero).
- Included detrending of tide data in estimation of hydrograph shape. 
- Moved Global dynamic ocean topography to the new data catalog.
- Implemented a padding of cells with values in Global dynamic ocean topography to extent the data to the coastline based on extrapolation.
- Maintain origin index of the feature dataset in VectorScanner and VectorScannerMulticurve
- Update damagescanner to v1.0.0b1
- Switch MERIT Hydro dir/elv datasets to the global cache with a local fallback copy for offline access.
- Change MERIT Hydro to use local GeoTIFF tiles directly instead of intermediate Zarr files.
- Check which MeritHydro files are present on the shared IVM datadrive. Ignore tiles that are not present in build as these are in the ocean.

To support this version:

- Rename `setup_soil_parameters` to `setup_soil` in `build.yml`
- Re-run `setup_soil`: `geb update -b build.yml::setup_soil` and `setup_household_characteristics`: `geb update -b build.yml::setup_household_characteristics` 
- Re-run `setup_coastal_sfincs_model_regions`: `geb update -b build.yml::setup_coastal_sfincs_model_regions`
- Remove setup_low_elevation_coastal_zone_mask from you build.yml
- Add setup_buildings to your build.yml
- Models for inland regions need to be rebuild if floods need to be run
- Re-run `setup_gtsm_station_data`: `geb update -b build.yml::setup_gtsm_station_data` to regenerate `gtsm/sea_level_rise_rcp8p5` using the new GTSM station data.
- Re-run `setup_gtsm_water_levels`: `geb update -b build.yml::setup_gtsm_water_levels`
- Re-run `setup_buildings`: `geb update -b build.yml::setup_buildings`
- Setup cdsapi for gtsm download, see instruction here: https://cds.climate.copernicus.eu/how-to-api
- Rename `setup_crops_from_source` to `setup_crops` and use `source_type` rather than `type` (which is a reserved keyword in Python).
- Add and run `setup_vegetation` to `build.yml`. A good place is for example after `setup_soil`.

# v1.0.0b10
- Coastal inundation maps are now masked with OSM land polygons before writing to disk. 
- Add documentation for modules, variables and routing.
- Return period maps are now calculated per subbasin rather than using the whole map and making complicated calculation groups.
- Flood maps of varying spatial domains can now be merged into one return period map.
- Add llms.txt, llms-full.txt
- Add MCP server for interacting with natural language (very much in beta)
- Add a prompt to installation docs for setting up geb using llm agents
- Update and simplify installation docs
- Write documentation for spinning up and running models
- Fix rare out of bounds values in ERA5 data that led to undefined behaviour due to compression and decompression roundtrip
- Require extra_dims_names to be set in DynamicArray and update model in places where it was not set
- Fill holes in subbasin maps by deriving subbasin maps directly from rivers ourselves. This also makes the original subbasins dataset not needed anymore.
- Extend rivers to end up exactly in the ocean rather than the cell just before
- Enable return period maps for subbasins that discharge into the ocean, including several bugfixes for this.
- Allow exporting of hourly values from reporter
- Add initial soil temperature. Now still simplified but better than having no soil temperature.
- Includes soil suction into the model using an approximation of the Green-Ampt equation.
- Use Green-Ampt rather than VIC for infiltration.
- Implement interflow
- Limit drainage to groundwater to conductivity of groundwater top layer
- Fix for flood risk maps which could not be run if river was not included in grid but had upstream areas
- Fix that downstream outflow area was not included with new subbasins
- Renamed new_data_catalog to data_catalog and data_catalog to old_data_catalog

To support this version:

- The model must be rebuild from scratch

# v1.0.0b9
- Updated numba to 0.63. This version fixes an error where changes in sub-functions were not always correctly detected when using caching behaviour.
- Add a new option for flood models. We now auto-detect whether a change in the code or model input is made. If no change in the model or model input, we do not rebuild the SFINCS model. This removes the option `force_overwrite` for sfincs models.
- Fix JSON serialization error in hash file generation by properly converting NumPy scalar types (bool, int, float) to Python native types.
- Update to new SFINCS version.
- Migrated documentation to mkdocs
- Added a new option to detect floods based on actual discharge values from the hydrological model
- Added a new option so that households can adapt to actual floods in the model
- Implemented a simple version on runoff concentration so runoff is slowed down on its way to become discharge
- Updated the performance_hydrodynamics function so it uses a list of observation files and matches these to the right flood map per event from sfincs. The name of the observation file has to be the same of the flood event (i.e. startdate - enddate.zarr)
- For evaluation, the evaluation module now needs to be prefixed. So `geb evaluate --methods plot_discharge` becomes `geb evaluate --methods hydrology.plot_discharge`. Because we now have multiple evaluation files this keeps the logic clear.
- dict in the input files in now updated to params. It is recommended to change the dict entry to params manually. Otherwise, it is also possible to re-build the model. This is because dict was giving issues with the type checker, because dict is a reserved name.

To support this version:
- It is required to change the dict entry to params manually in `input/files.yml`. Otherwise, it is also possible to re-build the model.

# v1.0.0b8
- Improve model startup time
- Improve detection of outflow boundaries. Now uses intersection between river lines and geometry boundary.
- Add an option in the config to run only coastal models.
- Add tests for building a coastal model.
- Many type fixes
- Refactor reporter
- By default export discharge data for outflow points
- Use ZSTD compressor by default in write_zarr. This fixes a continuing error where forcing data was sometimes NaN
- Use ZSTD compressor in reporter. This makes exporting data much faster.
- Use a dynamically sized buffer to make writing in reporter more efficient, and reduce number of output files.
- Remove annotations from docstrings in farmers.py
- Do not use self in setup_donor_countries
- Export discharge at outflow points by default (new setting in report: _outflow_points: true/false)
- Add some tests for reporting
- Remove support for Blosc encoding because of random async issues. Requires re-run of `setup_forcing` and `setup_spei`
- Move examples to geb dir, so that they are included in the wheel

To support this version:

- Re-run `setup_forcing` and `setup_spei`
