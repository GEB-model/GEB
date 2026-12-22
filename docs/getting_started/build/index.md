# Creating a model

## GEB init

To initialize a new model, we first need to create a new folder for the model. This folder will contain all the files and data required for the model. Then in the folder, run the following command:

``` python
geb init
```

This will copy the default model configuration files from the examples folder in the GEB repository to the current folder. You can pass a custom subbasin ID or geom to the command to create a model for a specific region. See the section below for more information on how to specify the study region. If you do not specify a subbasin ID or geom, the default model configuration files will be copied.

``` python
geb init --basin-id 23011134
```

For more options, you can call the command with the `--help` flag:

``` python
geb init --help
```

### Study region

The `region.yml`-file specifies the spatial extent and location of the model domain for `geb build`. Examples are given below.

#### Subbasin

The subbasin option allows you to define your study region based on a hydrological basin. When using this option, the following parameter is required:

- `subbasin`: The subbasin ID of the model. This is the ID of the subbasin in the [MERIT-BASINS dataset](https://www.reachhydro.org/home/params/merit-basins) (version MERIT-Hydro v0.7/v1.0). This can be either a single subbasin or list of subbasins. All upstream basins are automatically included in the model, so only the most downstream subbasin of a specific catchment needs to be specified.

There is a very nice viewer to select the right basin [here](https://cw3e.ucsd.edu/hydro/merit_rivers/merit_rivers_carto.html). You will need the "COMID".

```yaml
subbasin: 23011134
```

or

```yaml
subbasin:
  - 23011134
  - 23011135
  - 23011136
```

#### geom

The name of a dataset specified in the `data_catalog.yml` (e.g., GADM_level0) or any other region or path that can be loaded in geopandas. Using the column and key parameters, a subset of data can be specified, for example:

```yaml
geom: 
  source: GADM_level0
  column: GID_0
  key: FRA
```

#### outflow

The outflow option allows you to define your study region based on a specific outflow point using lat, lon coordinates:

```yaml
outflow:
  lat: 48.8566
  lon: 2.3522
```

## GEB build

GEB has a build module to preprocess all input data for the specified region. This command creates a new folder "input" with all input files for the model.

### Obtaining the raw input data

Most of the data that the build module uses to create the input data for GEB is downloaded by the tool itself when it is run. However, some data needs to be aquired seperately. To obtain this data, please send an email to Jens de Bruijn (<jens.de.bruijn@vu.nl>).

### Configuration

Some of the data that is obtained from online sources and APIs requires keys or manual downloads. You should take the following steps:

1.  In case MERIT Hydro is not fully downloaded in the global cache, download the MERIT Hydro `dir` and `elv` packages manually. MERIT Hydro is distributed through a password-protected Dropbox folder:

    1. Register via the Google Form on the [MERIT Hydro website](https://global-hydrodynamics.github.io/MERIT_Hydro/). The download password is sent to you by email.
    2. Open the [MERIT Hydro Dropbox folder](https://www.dropbox.com/scl/fo/fw8qrf73zhzmo6p92gbxv/AIlVRfnQVEWOyXEimsK2qKk?rlkey=a0be5opyb2kpkf0ssbvau8y9q&dl=0) and enter the password (no username needed).
    3. Download the 30x30-degree packages (e.g., `dir_n30w120.tar` and `elv_n30w120.tar`) for your region. You do not need to extract them.

The packages must be placed in:

``` text
$GEB_DATA_ROOT/merit_hydro_dir/v1/
$GEB_DATA_ROOT/merit_hydro_elv/v1/
```

On Snellius, `GEB_DATA_ROOT` is set automatically to the GEB snellius project storage folder unless it is already defined.

During `geb build`, GEB checks which tiles are needed for the model region and extracts them from the packages into the `dir/` and `elv/` subfolders. If a required package is missing, GEB prints the exact package names and target folder, and waits until you have placed them. After extraction, the `.tar` files can be removed. Already extracted GeoTIFF tiles can also be placed directly in `$GEB_DATA_ROOT/merit_hydro_dir/v1/dir/` and `$GEB_DATA_ROOT/merit_hydro_elv/v1/elv/`.

2.  To set up the model with ERA5-Land forcing data using the build-method `setup_forcing_era5`, create an account on [Destination Earth](https://earthdatahub.destine.eu/). Then, create a [Standard API key](https://earthdatahub.destine.eu/account-settings) and add the content to the ".env"-file in the GEB repository:

``` text
DESTINATION_EARTH_KEY=edh_key_<remainder_of_your_API_key>
```

You can manage your Destination Earth API keys [here](https://auth.destine.eu/realms/desp/account/api-keys).

3.  To use forecasts in GEB, unflag the build-method "setup_forecasts" in the build.yml file. This will trigger the downloading and processing of ECMWF ensemble forecasts from the ECMWF archive. To access ECMWF forecasts, request access to the [ECMWF MARS archive](https://confluence.ecmwf.int/display/WEBAPI/Access+MARS). Afterwards, find your [API key](https://api.ecmwf.int/v1/key/) and add the content to the ".env"-file in the GEB repository.

4.  To set up the Global Tide and Surge Model using the build-method `setup_gtsm_station_data` you first need to create an account on [ECMF](https://earthdatahub.destine.eu/]https://accounts.ecmwf.int/auth/realms/ecmwf/protocol/openid-connect/auth?client_id=cds&scope=openid%20email&response_type=code&redirect_uri=https%3A%2F%2Fcds.climate.copernicus.eu%2Fapi%2Fauth%2Fcallback%2Fkeycloak&state=IA76J5TAf7ZAgZ3YBCPSjsC1b4LKiENc3SozoQ5hbWA&code_challenge=LZdj2TMGRZZ4Aei7DFEKlht_kLHs7EInxqL3qax9oIE&code_challenge_method=S256). Afterwards, you will find your CDS API key and further instructions [here](https://cds.climate.copernicus.eu/how-to-api). You should store the API url and key in your home folder as "$HOME/.cdsapirc". For CDS datasets, you need to manually accept the terms and conditions of datasets. Currently, this is only needed for the [future sea level rise dataset](https://cds.climate.copernicus.eu/datasets/sis-water-level-change-timeseries-cmip6?tab=download): 

5.  If using the European farmer set-up, make an account on the [WEkEO Copernicus data adapter](https://wekeo.copernicus.eu/register), create an access token and create or add to a ".env"-file in the GEB repository with the following content:

``` text
WEKEO_USERNAME=<your_username>
WEKEO_PASSWORD=<your_password>
```

### Building to model

The `build.yml`-file contains the name of functions that should be run to preprocess the data. The processed data will be stored in the "input" folder in the working directory. The data is stored in a format that is compatible with the GEB model. You can build the model using the following command, assuming you are in the working directory of the model which contains the `model.yml`-file and `build.yml`-file:

```bash
geb build
```

Optionally, you can include `--continue` to continue a previously interrupted build.

```bash
geb build --continue
```

Optionally, you can specify the path to the `build.yml`-file using the `-b/--build-config` flag, and the path to the `model.yml`-file using the `-c/--config` flag. You can find more information about this and other options by running:

```bash
geb build --help
```

### Upscaling from basin scale to a region

GEB can cover large regions by splitting them into several clustered hydrological model regions, which can run in paralel. Tgese hydrological regions can be merged hydrological basins, but can never be smaller than a hydrological basins, and hence, a hydrological region is always hydrologically connected. Each sub-model is built and run separately, so different models can run in parallel.
Their results can then be combined for regional evaluation.

There are two ways to define the area:

- **Known basin IDs:** set `general.region.subbasin` in `model.yml` to a list
  of MERIT-BASINS IDs, as shown under [Study region](#study-region). This creates
  one model containing these basins and all their upstream basins.
- **A larger region:** use `geb init-multiple` with `--geometry-bounds` or
  `--region-shapefile`. This creates several basin models automatically.
  A region shape selects basin outlets; each model includes their full upstream
  basins, so its boundary can extend beyond the supplied shape.

1. **Create the models:** `geb init-multiple` selects basin outlets within a
   bounding box or region shape and groups their upstream basins into clusters.
   `--target-area-km2` controls the target cluster size; large basins can exceed
   this target. GEB writes the configuration for each cluster.
2. **Build and run:** review the configuration files, then run `geb build`,
   `geb spinup`, and `geb run` in each cluster's `base` directory.
3. **Combine results:** `geb tool merge` combines cluster geometries and
   discharge observations, and links the report files into one directory for
   `geb evaluate`. The original cluster outputs must remain available.

For example, from a working directory containing a `models/` folder:

```bash
geb init-multiple --init-multiple-dir europe --cluster-prefix Europe \
  --geometry-bounds="-10,35,40,70" --target-area-km2 420000
```

To use a polygon file instead of a bounding box:

```bash
geb init-multiple --init-multiple-dir my_region --cluster-prefix Region \
  --region-shapefile data/region.gpkg --target-area-km2 420000
```

After building and running the clusters:

```bash
geb tool merge models/europe --cluster-prefix Europe --run-name default
```

The merged result is in `models/europe/merged/base`. It is an evaluation
collection; the simulations still run as separate basin models.

The same approach can support future global runs. Use `geb init-multiple --help` and
`geb tool merge --help` for all options.

### Updating the model

It is also possible to update an already existing model by running the following command.

```bash
geb update
```

This assumes you have a "update.yml"-file in the working directory. The `update.yml`-file contains the name of functions that should be run to update the data. The data will be updated in the "input" folder in the working directory. The data is stored in a format that is compatible with the GEB model.

For example to update the forcing data of the model, your "update.yml"-file could look like this, essentially a subset of the build.yml-file:

```yaml
setup_forcing:
```

Optionally, you can specify the path to the "update.yml"-file using the `-b/--build-config` flag, and the path to the `model.yml`-file using the `-c/--config` flag. 

You can also run update with the build.yml-file by using the following syntax, running the setup_forcing step from the build.yml (or any other) file.

```bash
geb update -b build.yml::setup_forcing
```

To do the same, and also run all subsequent methods, you can add a `+` at the end:

```bash
geb update -b build.yml::setup_forcing+
```

You can find more information about these and other options by running:

```bash
geb update --help
```

### GEB clean

Removes all generated files (input, output, cache, logs) from a model directory, keeping only `model.yml`, `build.yml`, and `update.yml`. Run from inside the model directory:

```bash
geb clean
```

Works for both single-model and multi-basin (`geb init-multiple`) file structures. You will be prompted to confirm before anything is deleted. To skip the prompt (e.g. in scripts), use `--yes` / `-y`. To clean a non-default scenario, use `--scenario` / `-s`. See `geb clean --help` for all options.

### Running alternative scenarios (geb alter)

Often you want to run alternative model scenarios, for example with other input files. However, usually, you don't need to change all inputs, just 1 or a few.

`geb alter` can help you set up an alternative model, but with only the different files where you need. To use `geb alter`, set up your model files as follows:

```text
my_awesome_model/
├── base/
│   ├── model.yml
│   └── input/
│       └── ...
└── alternative_scenario/
    └── build.yml
```

the `my_awesome_model/alternative_scenario/build.yml` should ONLY contain what you want to change. For example, when you want to change the calibration period of SPEI, it would just contain:

```yaml
setup_SPEI:
  window_months: 12
  calibration_period_start: 2010-01-01
  calibration_period_end: 2021-12-31
```

then in the folder `my_awesome_model/alternative_scenario`, run 

```sh
geb alter
```

Optional, parameters include `--from-model` to use an alternative base model (default is `../base`). Other options can be found using `geb alter --help`.

This will create a new `input` folder in the `my_awesome_model/alternative_scenario` folder. If you look into `input/files.yml` you will see that all paths refer to the original base model, except those that have been update in the alternative model.

If want to make an alternative scenario with only changes to the config, you can provide an empty `build.yml` (or no `build.yml`), in which case the model will use the same input as the base model. However, it will use the own config files.
