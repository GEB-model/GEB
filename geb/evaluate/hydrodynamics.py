"""Module implementing hydrodynamics evaluation functions for the GEB model."""

import json
import re
from dataclasses import dataclass
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

import contextily as ctx
import geopandas as gpd
import matplotlib.animation as manimation
import matplotlib.colors as mcolors
import matplotlib.lines as mlines
import matplotlib.patches as mpatches
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import xarray as xr
from hydromt_sfincs import SfincsModel
from matplotlib.colors import BoundaryNorm, LightSource, ListedColormap
from matplotlib.lines import Line2D
from pyproj import Transformer
from rasterio.enums import Resampling
from rasterio.features import geometry_mask
from rioxarray.exceptions import NoDataInBounds

from geb.hazards.floods.workflows.utils import FLOOD_DEPTH_COLORS
from geb.workflows.io import read_geom, read_zarr

if TYPE_CHECKING:
    from geb.evaluate import Evaluate
    from geb.model import GEBModel

VESDRE_CLIP_FILE: Path = Path(
    "/scistor/ivm/rpo100/GEB/output_scripts/Meuse_JCAR_CI_IBF_project/flood_extents/Clip_Vesdre_flood_extent.gpkg"
)
MEUSE_CLIP_FILE: Path = Path(
    "/scistor/ivm/rpo100/GEB/output_scripts/Meuse_JCAR_CI_IBF_project/flood_extents/Clip_Meuse_flood_extent.gpkg"
)
GEUL_CLIP_FILE: Path = Path(
    "/scistor/ivm/rpo100/GEB/output_scripts/Meuse_JCAR_CI_IBF_project/flood_extents/geul_clip_to.gpkg"
)

# Standard observation categories. Values >= 0 are used in the metrics; values < 0 are
# excluded from the metrics but kept as separate categories for the plots and areas.
FLOOD: int = 1
DRY: int = 0
NO_DATA: int = -1
CLOUD: int = -2
PERMANENT_WATER: int = -3
RIVER: int = -4
# observed and not flooded, but in built-up area where radar satellites can miss
# flooding; evaluated as dry unless exclude_built_up is used
BUILT_UP: int = -5
# traces of a flood that had already receded at the moment of the image; flooded, as
# the evaluation uses the maximum flood map
FLOOD_TRACE: int = -6
OBSERVATION_CATEGORIES: dict[int, str] = {
    FLOOD: "flood",
    DRY: "dry",
    NO_DATA: "no data",
    CLOUD: "cloud",
    PERMANENT_WATER: "permanent water",
    RIVER: "river",
    BUILT_UP: "built-up",
    FLOOD_TRACE: "flood trace",
}
# Keys of the area per observation category in the performance metrics
OBSERVATION_AREA_KEYS: dict[int, str] = {
    FLOOD: "observed_flood_km2",
    DRY: "observed_dry_km2",
    NO_DATA: "no_data_km2",
    CLOUD: "cloud_km2",
    PERMANENT_WATER: "permanent_water_km2",
    RIVER: "river_km2",
    BUILT_UP: "built_up_km2",
    FLOOD_TRACE: "flood_trace_km2",
}
# Member number of the control forecast (ECMWF convention); it is not part of the
# ensemble used for the flood probability and the ensemble spread
CONTROL_MEMBER: str = "0"
# Name of the base run (observed forcing) when it is used as the "observation" of the
# forecasts, in the output folders, the CSV and the returned summary
BASE_RUN_REGION: str = "base_run"
# Tile source of the OpenStreetMap background in the validation plots
OSM_TILE_SOURCE: str = "https://a.tile.openstreetmap.fr/hot/{z}/{x}/{y}.png"
# Colour and transparency of the excluded observation categories in the plots
EXCLUDED_CATEGORY_STYLES: dict[int, tuple[str, float]] = {
    NO_DATA: ("grey", 0.5),
    CLOUD: ("white", 1.0),
    PERMANENT_WATER: ("#08306b", 0.8),
    RIVER: ("#6baed6", 0.8),
    BUILT_UP: ("#756bb1", 0.5),
    FLOOD_TRACE: ("#8c510a", 0.8),
}


def calculate_flood_metrics(
    simulated: xr.DataArray, observed: xr.DataArray
) -> dict[str, float]:
    """Calculate the hit rate, false alarm ratio and critical success index.

    Hits, misses and false alarms are counted once and used for all three metrics.
    Input can be three values:
        -1: excluded
        0: no flood
        1: flood

    Args:
        simulated: Model flood extent (1 for flood, 0 for no flood, -1 excluded).
        observed: Observed flood extent (1 for flood, 0 for no flood, -1 excluded).

    Returns:
        Dictionary with:
            - hit_rate_pct: hits / (hits + misses); NaN when there is no observed flood.
            - false_alarm_ratio_pct: false alarms / (false alarms + hits); 0 when
              nothing is simulated as flooded.
            - csi_pct: hits / (hits + misses + false alarms); NaN when there are no
              hits, misses or false alarms.
    """
    simulated_values = np.asarray(simulated.values)
    observed_values = np.asarray(observed.values)
    assert np.isin(simulated_values, (-1, 0, 1)).all(), (
        "Simulations array contains values other than -1, 0, or 1."
    )
    assert np.isin(observed_values, (-1, 0, 1)).all(), (
        "Observations array contains values other than -1, 0, or 1."
    )

    hits = np.count_nonzero((simulated_values == 1) & (observed_values == 1))
    false_alarms = np.count_nonzero((simulated_values == 1) & (observed_values == 0))
    misses = np.count_nonzero((simulated_values == 0) & (observed_values == 1))

    hit_rate = hits / (hits + misses) if hits + misses > 0 else np.nan
    false_alarm_ratio = (
        false_alarms / (false_alarms + hits) if false_alarms + hits > 0 else 0.0
    )
    critical_success_index = (
        hits / (hits + misses + false_alarms)
        if hits + misses + false_alarms > 0
        else np.nan
    )
    return {
        "hit_rate_pct": float(hit_rate) * 100,
        "false_alarm_ratio_pct": float(false_alarm_ratio) * 100,
        "csi_pct": float(critical_success_index) * 100,
    }


def collect_flood_maps(
    flood_maps_folder: Path, event_name: str
) -> tuple[Path | None, dict[str, dict[str, Path]]]:
    """Find the flood maps of an event: the reference run and all forecast members.

    The folder layout is the one written by GEB:
        flood_maps/<event_name>.zarr                               (reference run)
        flood_maps/forecast_<init>/member_<n>/<event_name>.zarr    (forecast members)
    Fixed-depth patterns are used, so the search does not enter the zarr stores.

    Args:
        flood_maps_folder: The flood_maps folder in the model output.
        event_name: Flood map name of the event, e.g. '20210712T000000 - 20210730T000000_max'.

    Returns:
        The reference flood map (None if absent), and the forecast flood maps as
        {forecast_init: {member: path}}, sorted by forecast initialisation and member.
    """
    reference = flood_maps_folder / f"{event_name}.zarr"
    forecasts: dict[str, dict[str, Path]] = {}
    for path in flood_maps_folder.glob(f"forecast_*/member_*/{event_name}.zarr"):
        forecast_init = path.parent.parent.name.removeprefix("forecast_")
        member = path.parent.name.removeprefix("member_")
        forecasts.setdefault(forecast_init, {})[member] = path
    forecasts = {
        # sort members numerically (0, 1, 2, ..., 10) instead of as text (0, 1, 10, ...)
        forecast_init: dict(
            sorted(members.items(), key=lambda item: (len(item[0]), item[0]))
        )
        for forecast_init, members in sorted(forecasts.items())
    }
    return (reference if reference.exists() else None), forecasts


def observation_region_name(observation_file: Path) -> str:
    """Name of the observed region: the observation filename without the event period.

    For example 'Venlo_Tarun_20210712T000000 - 20210730T000000.zarr' gives 'Venlo_Tarun'.
    Files named only after the event period give 'observation'.

    Args:
        observation_file: Path to the observation file.

    Returns:
        Name of the observed region.
    """
    region = re.sub(r"_?\d{8}T\d{6} - \d{8}T\d{6}$", "", observation_file.stem)
    return region or "observation"


def observation_matches_event(observation_file: Path, event_period: str) -> bool:
    """Whether an observation belongs to an event, based on the period in its filename.

    Observation files are named <region>_<start> - <end>.zarr, e.g.
    'Geul_20210712T000000 - 20210730T000000.zarr'. Files without a period in their
    name are used for every event.

    Args:
        observation_file: Path to the observation file.
        event_period: Period of the event, e.g. '20210712T000000 - 20210730T000000'.

    Returns:
        True if the observation belongs to the event or has no period in its name.
    """
    match = re.search(r"\d{8}T\d{6} - \d{8}T\d{6}$", observation_file.stem)
    return match is None or match.group() == event_period


def read_simulated_end(sfincs_input_file: Path) -> pd.Timestamp | None:
    """Read the end time of a SFINCS simulation (tstop) from its sfincs.inp.

    For forecasts the simulation can end before the end of the event, when the
    forecast horizon is shorter than the event.

    Args:
        sfincs_input_file: Path to the sfincs.inp file of the simulation.

    Returns:
        The end time of the simulation, or None if the file or tstop is missing.
    """
    if not sfincs_input_file.exists():
        return None
    for line in sfincs_input_file.read_text().splitlines():
        key, _, value = line.partition("=")
        if key.strip() == "tstop":
            return pd.to_datetime(value.strip(), format="%Y%m%d %H%M%S")
    return None


def reproject_observation_to_epsg4326(observation: xr.DataArray) -> xr.DataArray:
    """Return the observed flood extent in EPSG:4326 (WGS84 longitude/latitude).

    Observations without a CRS are assumed to already be in longitude/latitude;
    this is checked against the coordinate ranges. Observations in another CRS
    are reprojected with nearest-neighbour resampling, because the values are
    categories (flood, dry, no data) that must not be averaged.

    Args:
        observation: Observed flood extent.

    Returns:
        The observed flood extent in EPSG:4326.

    Raises:
        ValueError: If the observation has no CRS and its coordinates are
            outside the longitude/latitude range.
    """
    if observation.rio.crs is None:
        min_x, min_y, max_x, max_y = observation.rio.bounds()
        if not (-180 <= min_x <= max_x <= 180 and -90 <= min_y <= max_y <= 90):
            raise ValueError(
                "Observation has no CRS and its coordinates are not in longitude/latitude "
                f"(bounds {observation.rio.bounds()}). Please add the CRS to the file."
            )
        return observation.rio.write_crs("EPSG:4326")

    if observation.rio.crs.to_epsg() == 4326:
        return observation

    # cells outside the original extent get the nodata value, so they are excluded later
    if observation.rio.nodata is None:
        observation = observation.astype(np.float32).rio.write_nodata(np.nan)
    return observation.rio.reproject("EPSG:4326", resampling=Resampling.nearest)


def classify_observation_category(label: str) -> int:
    """Translate an observation category label to one of the standard categories.

    Args:
        label: Category label from the observation's encoding, e.g. "permanent water".

    Returns:
        The standard category value (see OBSERVATION_CATEGORIES).

    Raises:
        ValueError: If the label is not recognised.
    """
    label = label.lower().replace("_", " ")
    if "permanent" in label:
        return PERMANENT_WATER
    if "trace" in label:  # checked before "flood", so "flood trace" is not a flood
        return FLOOD_TRACE
    if "flood" in label:  # checked before "river", so "riverine flood" is a flood
        return FLOOD
    if "river" in label:
        return RIVER
    if "cloud" in label:
        return CLOUD
    if "built" in label:
        return BUILT_UP
    if "land" in label or "dry" in label:
        return DRY
    if any(word in label for word in ("no data", "nodata", "invalid", "not analysed")):
        return NO_DATA
    raise ValueError(f"Unknown category '{label}' in the observation encoding.")


def parse_observation_encoding(encoding: str | dict[str, int]) -> dict[int, int]:
    """Map the values of an observation to the standard categories.

    Args:
        encoding: Either a dictionary {label: value} (e.g. WorldFloods) or a text
            "value label, value label, ..." (e.g. "2 flood, 1 permanent water, 0 land").

    Returns:
        Dictionary {observed value: standard category}.

    Raises:
        ValueError: If no categories can be read from the encoding.
    """
    if isinstance(encoding, dict):
        pairs = [(int(value), str(label)) for label, value in encoding.items()]
    else:
        # remove explanations in brackets first, e.g. "(outside observed flood + 200 m)",
        # so that numbers inside them are not read as categories
        encoding_without_brackets = re.sub(r"\([^)]*\)", "", encoding)
        pairs = [
            (int(value), label.strip())
            for value, label in re.findall(
                r"(-?\d+)\s+([^,]+)", encoding_without_brackets
            )
        ]
    if not pairs:
        raise ValueError(f"Could not read any categories from encoding '{encoding}'.")
    return {value: classify_observation_category(label) for value, label in pairs}


def standardise_observation(observation: xr.DataArray, name: str) -> xr.DataArray:
    """Convert an observed flood extent to the standard categories.

    Observations with an ``encoding`` attribute are converted per category.
    Observations without one must be binary: 1 is flood and 0 is no flood.
    No-data cells always become NO_DATA.

    Args:
        observation: Observed flood extent in EPSG:4326.
        name: Name of the observation, used in the printed message.

    Returns:
        Observed flood extent with the standard category values (int8), with
        NO_DATA as nodata value.

    Raises:
        ValueError: If the observation has no encoding and is not binary.
    """
    valid = observation.notnull()
    nodata = observation.rio.nodata
    if nodata is not None and not np.isnan(nodata):
        valid = valid & (observation != nodata)

    if "encoding" in observation.attrs:
        mapping = parse_observation_encoding(observation.attrs["encoding"])
        print(
            f"Observation {name}: categorical analysis using its encoding "
            + ", ".join(
                f"{value} → {OBSERVATION_CATEGORIES[category]}"
                for value, category in mapping.items()
            )
        )
        standardised = xr.full_like(observation, NO_DATA, dtype=np.int8)
        for value, category in mapping.items():
            standardised = xr.where(
                valid & (observation == value), category, standardised
            )
    else:
        values = np.unique(observation.where(valid).values)
        values = values[~np.isnan(values)]
        if not set(values.tolist()) <= {0, 1}:
            raise ValueError(
                f"Observation {name} has values {values.tolist()} but no 'encoding' attribute. "
                "Binary observations must only contain 0 (no flood) and 1 (flood); "
                "otherwise add an 'encoding' attribute describing the categories."
            )
        print(f"Observation {name}: binary analysis (1 = flood, 0 = no flood)")
        standardised = xr.where(valid, observation, NO_DATA)

    return (
        standardised.astype(np.int8)
        .rio.write_crs(observation.rio.crs)
        .rio.write_nodata(NO_DATA)
    )


def calculate_area_km2(mask: xr.DataArray) -> float:
    """Calculate the area of the cells in a mask in the local UTM zone.

    The mask is reprojected to the UTM zone estimated from its extent, where
    cells have a constant size in meters, and the selected cells are counted.

    Args:
        mask: Mask with a CRS, where 1 (or True) marks the cells to count.

    Returns:
        Area of the selected cells in km².
    """
    utm_crs = mask.rio.estimate_utm_crs()
    # binary uint8 so that nodata (255) cannot be confused with selected cells
    mask_binary = (
        (mask == 1).astype(np.uint8).rio.write_crs(mask.rio.crs).rio.write_nodata(255)
    )
    mask_utm = mask_binary.rio.reproject(utm_crs, resampling=Resampling.nearest)
    cell_width_m, cell_height_m = (abs(r) for r in mask_utm.rio.resolution())
    return float((mask_utm == 1).sum()) * cell_width_m * cell_height_m / 1_000_000


def plot_excluded_observation_categories(
    ax: plt.Axes,
    observation: xr.DataArray,
    extent: tuple[float, float, float, float],
    zorder: float,
) -> tuple[list[mpatches.Patch], list[str]]:
    """Plot the observation categories that are excluded from the metrics.

    Each excluded category (no data, cloud, permanent water, river) that occurs
    in the observation is drawn in its own colour.

    Args:
        ax: Axes to plot on.
        observation: Observed flood extent with the standard category values.
        extent: Plot extent (left, right, bottom, top) of the observation.
        zorder: Drawing order of the categories.

    Returns:
        Legend handles and labels of the plotted categories.
    """
    handles: list[mpatches.Patch] = []
    labels: list[str] = []
    for category, (color, alpha) in EXCLUDED_CATEGORY_STYLES.items():
        category_mask = (observation == category).squeeze()
        if not bool(category_mask.any()):
            continue
        ax.imshow(
            category_mask.where(category_mask),
            extent=extent,
            cmap=mcolors.ListedColormap([color]),
            alpha=alpha,
            interpolation="none",
            zorder=zorder,
        )
        handles.append(mpatches.Patch(color=color, alpha=alpha))
        labels.append(OBSERVATION_CATEGORIES[category].capitalize())
    return handles, labels


@dataclass
class PreparedObservation:
    """An observation prepared once, to evaluate many flood maps against it.

    Attributes:
        name: Name of the observation (region), used in messages.
        observation: Observation in the standard categories on the evaluation grid,
            with rivers as RIVER and everything outside the evaluated area as NO_DATA.
        evaluated_observation: The observation as used in the metrics: 1 (flood),
            0 (dry) and -1 (excluded).
        category_areas_km2: Area per observation category.
        region_border: Outline of the evaluated subbasins, for the plots.
        hillshade: Hillshade of the elevation on the evaluation grid. It is calculated
            at the first Hillshade plot and then reused.
        basemap: OpenStreetMap background (image, extent) in EPSG:4326. It is
            downloaded at the first OSM plot and then reused.
        basemap_unavailable: True if downloading the background failed, so it is
            not tried again for every plot.
    """

    name: str
    observation: xr.DataArray
    evaluated_observation: xr.DataArray
    category_areas_km2: dict[str, float]
    region_border: gpd.GeoDataFrame
    hillshade: np.ndarray | None = None
    basemap: tuple[np.ndarray, tuple[float, float, float, float]] | None = None
    basemap_unavailable: bool = False

    @property
    def extent(self) -> tuple[float, float, float, float]:
        """Plot extent of the observation (left, right, bottom, top)."""
        left, bottom, right, top = self.observation.rio.bounds()
        return left, right, bottom, top


def load_rivers_and_subbasins(
    sfincs_root: Path,
) -> tuple[gpd.GeoDataFrame, gpd.GeoDataFrame]:
    """Load the rivers and the evaluated subbasins of a SFINCS model.

    The rivers are buffered to their width in the local UTM zone, where distances
    are in true meters (in EPSG:3857 a meter is only cos(latitude) of a true meter).
    Rivers without a width are left out. The subbasins, without the downstream
    outflow subbasins, are merged into one outline.

    Args:
        sfincs_root: SFINCS model folder, e.g. <simulation_root>/<run_name>/SFINCS/group_0.

    Returns:
        The buffered rivers and the outline of the evaluated subbasins, both in EPSG:4326.
    """
    rivers: gpd.GeoDataFrame = read_geom(sfincs_root / "rivers.geoparquet")
    subbasins: gpd.GeoDataFrame = read_geom(
        sfincs_root / "subbasins.geoparquet"
    ).to_crs("EPSG:4326")
    subbasins = subbasins[
        ~subbasins.index.isin(rivers[rivers["is_downstream_outflow"]].index)
    ]
    subbasins = gpd.GeoDataFrame(geometry=[subbasins.union_all()], crs=subbasins.crs)

    rivers = rivers[~rivers["width"].isnull()]
    rivers = rivers.to_crs(rivers.estimate_utm_crs())
    rivers["geometry"] = rivers.buffer(rivers["width"] / 2)
    return rivers.to_crs("EPSG:4326"), subbasins


def prepare_observation(
    observation: xr.DataArray,
    name: str,
    rivers: gpd.GeoDataFrame,
    subbasins: gpd.GeoDataFrame,
    clip_file: Path | None = None,
    exclude_built_up: bool = False,
) -> PreparedObservation | None:
    """Prepare an observation once, to evaluate many flood maps against it.

    The observation is reprojected to EPSG:4326 and converted to the standard
    categories. River cells become RIVER, and the observation is clipped to the
    evaluated subbasins and, if given, to the clip file; cells outside become NO_DATA.

    Args:
        observation: Observed flood extent.
        name: Name of the observation (region), used in messages.
        rivers: Buffered rivers in EPSG:4326 (see load_rivers_and_subbasins).
        subbasins: Outline of the evaluated subbasins in EPSG:4326.
        clip_file: Optional vector file; the observation is clipped to its geometry.
        exclude_built_up: If True, built-up areas that were not observed as flooded
            are excluded; if False they count as dry.

    Returns:
        The prepared observation, or None if it does not overlap the evaluated area.
        The category areas are those of the observation itself, before flood traces
        and built-up areas are converted.
    """
    observation = standardise_observation(
        reproject_observation_to_epsg4326(observation), name
    )
    observation_crs = observation.rio.crs

    # remove river areas to focus on overland flooding performance; in the
    # observation they are kept as a separate category
    river_mask = ~geometry_mask(
        rivers.geometry,
        out_shape=observation.rio.shape,
        transform=observation.rio.transform(),
        all_touched=True,
        invert=False,
    )
    observation = (
        xr.where(river_mask, RIVER, observation)
        .astype(np.int8)
        .rio.write_crs(observation_crs)
        .rio.write_nodata(NO_DATA)
    )

    try:
        observation = observation.rio.clip(
            subbasins.geometry.values, subbasins.crs
        ).compute()
        if clip_file is not None:
            clip_geometry: gpd.GeoDataFrame = gpd.read_file(clip_file).to_crs(
                observation_crs
            )
            observation = observation.rio.clip(
                clip_geometry.geometry.values, clip_geometry.crs
            ).compute()
    except NoDataInBounds:
        print(
            f"No observation data found within the evaluated area for {name}. Skipping this observation."
        )
        return None

    # cells removed by clipping have no observation data
    observation = (
        observation.fillna(NO_DATA).astype(np.int8).rio.write_crs(observation_crs)
    )

    category_areas_km2 = {
        key: calculate_area_km2(observation == category)
        for category, key in OBSERVATION_AREA_KEYS.items()
    }

    # flood traces show where the water has been, so they count as flooded for the
    # maximum flood map
    observation = xr.where(observation == FLOOD_TRACE, FLOOD, observation)
    if not exclude_built_up:
        observation = xr.where(observation == BUILT_UP, DRY, observation)
    observation = observation.astype(np.int8).rio.write_crs(observation_crs)

    # Observation categories below 0 (no data, cloud, permanent water, river, and
    # depending on the options flood trace and built-up) are excluded from the
    # metrics; the metrics use 1 (flood), 0 (dry), -1 (excluded)
    evaluated_observation = xr.where(observation < 0, -1, observation).rio.write_crs(
        observation_crs
    )

    return PreparedObservation(
        name=name,
        observation=observation,
        evaluated_observation=evaluated_observation,
        category_areas_km2=category_areas_km2,
        region_border=subbasins,
    )


def download_basemap(
    bounds: tuple[float, float, float, float],
) -> tuple[np.ndarray, tuple[float, float, float, float]] | None:
    """Download the OpenStreetMap background for an area, in EPSG:4326.

    Args:
        bounds: Area (west, south, east, north) in EPSG:4326.

    Returns:
        The background image and its extent (left, right, bottom, top) in EPSG:4326,
        or None if downloading fails, e.g. on a compute node without internet.
    """
    west, south, east, north = bounds
    try:
        image, extent = ctx.bounds2img(
            west, south, east, north, ll=True, source=OSM_TILE_SOURCE
        )
        image, extent = ctx.warp_tiles(image, extent, t_crs="EPSG:4326")
    # any download or tile error: the plots are still useful without background
    except Exception as error:
        print(
            f"Warning: could not download the OpenStreetMap background ({error}). "
            "The plots are made without a background."
        )
        return None
    return image, extent


def calculate_hillshade(
    elevation_data: xr.DataArray, observation: xr.DataArray
) -> np.ndarray:
    """Calculate the hillshade of the elevation on the grid of the observation.

    Args:
        elevation_data: Elevation data.
        observation: Observation that defines the grid.

    Returns:
        Hillshade on the observation grid.
    """
    elevation_array = (
        elevation_data.rio.reproject_match(observation)
        .squeeze()
        .astype("float32")
        .compute()
        .values
    )
    return LightSource(azdeg=315, altdeg=45).hillshade(
        elevation_array, vert_exag=1, dx=1, dy=1
    )


def flood_extent_on_grid(
    simulated: xr.DataArray, prepared: PreparedObservation, minimum_flood_depth: float
) -> xr.DataArray:
    """Convert a simulated water depth to a flood extent on the evaluation grid.

    The flood map is reprojected to the evaluation grid of the observation and
    excluded wherever the observation is excluded (no data, cloud, permanent water,
    river, outside the evaluated area).

    Args:
        simulated: Simulated water depth.
        prepared: The prepared observation (see prepare_observation).
        minimum_flood_depth: Minimum water depth (in meters) to consider as flooded.

    Returns:
        Flood extent on the evaluation grid: 1 (flood), 0 (no flood), -1 (excluded).
    """
    flooded = simulated.rio.reproject_match(prepared.observation) > minimum_flood_depth
    return (
        xr.where(prepared.observation < 0, -1, flooded)
        .astype(np.int8)
        .rio.write_crs(prepared.observation.rio.crs)
        .compute()
    )


def simulated_flood_extent(
    flood_map_path: Path,
    prepared: PreparedObservation,
    minimum_flood_depth: float,
) -> xr.DataArray:
    """Flood extent of the maximum flood map of one simulation on the evaluation grid.

    Args:
        flood_map_path: Maximum flood map of the simulation (zarr written by GEB).
        prepared: The prepared observation (see prepare_observation).
        minimum_flood_depth: Minimum water depth (in meters) to consider as flooded.

    Returns:
        Flood extent: 1 (flood), 0 (no flood), -1 (excluded).
    """
    return flood_extent_on_grid(
        read_zarr(flood_map_path), prepared, minimum_flood_depth
    )


def ensemble_flood_extent(
    flooded_member_count: xr.DataArray,
    n_members: int,
    flood_probability_threshold: float,
    prepared: PreparedObservation,
) -> xr.DataArray:
    """Binary flood extent of an ensemble: flooded where enough members flood.

    A cell is flooded when at least flood_probability_threshold of the members flood
    it, e.g. with a threshold of 0.3 and 50 members at least 15 members. The number
    of members is compared instead of the fraction, so that exactly the threshold
    is not lost to rounding.

    Args:
        flooded_member_count: Number of members that flood each cell, on the
            evaluation grid.
        n_members: Number of members in the ensemble.
        flood_probability_threshold: Minimum fraction of the members (0 to 1).
        prepared: The prepared observation (see prepare_observation).

    Returns:
        Flood extent on the evaluation grid: 1 (flood), 0 (no flood), -1 (excluded).
    """
    flooded = flooded_member_count >= flood_probability_threshold * n_members - 1e-9
    return (
        xr.where(prepared.observation < 0, -1, flooded)
        .astype(np.int8)
        .rio.write_crs(prepared.observation.rio.crs)
    )


def north_up(data_array: xr.DataArray) -> xr.DataArray:
    """Return a 2D raster with a descending y axis (north at the top).

    Args:
        data_array: Raster with the dimensions y and x (and optionally a band of size 1).

    Returns:
        The raster with the dimensions (y, x) and y descending.
    """
    data_array = data_array.squeeze(drop=True).transpose("y", "x")
    if data_array.y.values[0] < data_array.y.values[-1]:
        data_array = data_array.isel(y=slice(None, None, -1))
    if data_array.rio.crs is None:
        # the flood maps and probability maps of GEB are in EPSG:4326, but not every
        # zarr store keeps its CRS
        data_array = data_array.rio.write_crs("EPSG:4326")
    return data_array


def values_on_grid(data_array: xr.DataArray, grid: xr.DataArray) -> np.ndarray:
    """Values of a raster on a (larger) grid; cells outside the raster become NaN.

    The flood maps of the forecast members are cut-outs of the grid of the base run
    (same resolution and cell edges, smaller extent). They are then placed on the
    grid by their cell offset, without interpolation. Rasters that are not aligned
    with the grid are reprojected (nearest neighbour).

    Args:
        data_array: Raster to place on the grid.
        grid: Target grid, north-up (see north_up).

    Returns:
        Values (float32) on the grid, with NaN outside the raster.
    """
    data_array = north_up(data_array)
    grid_x, grid_y = grid.x.values, grid.y.values
    resolution_x = grid_x[1] - grid_x[0]
    resolution_y = grid_y[0] - grid_y[1]
    x, y = data_array.x.values, data_array.y.values
    column_offset = (x[0] - grid_x[0]) / resolution_x
    row_offset = (grid_y[0] - y[0]) / resolution_y
    aligned = (
        np.isclose(x[1] - x[0], resolution_x, rtol=1e-6)
        and np.isclose(y[0] - y[1], resolution_y, rtol=1e-6)
        and abs(column_offset - round(column_offset)) < 1e-3
        and abs(row_offset - round(row_offset)) < 1e-3
    )
    if not aligned:
        print(
            f"Warning: raster {data_array.name} is not aligned with the evaluation grid; "
            "it is reprojected with nearest neighbour."
        )
        return (
            data_array.astype(np.float32)
            .rio.write_nodata(np.nan)
            .rio.reproject_match(grid, resampling=Resampling.nearest)
            .values
        )

    column, row = round(column_offset), round(row_offset)
    values = np.asarray(data_array.values, dtype=np.float32)
    on_grid = np.full(grid.shape, np.nan, dtype=np.float32)
    # overlapping part of the raster and the grid
    row_start, column_start = max(row, 0), max(column, 0)
    row_end = min(row + values.shape[0], grid.shape[0])
    column_end = min(column + values.shape[1], grid.shape[1])
    if row_end > row_start and column_end > column_start:
        on_grid[row_start:row_end, column_start:column_end] = values[
            row_start - row : row_end - row, column_start - column : column_end - column
        ]
    return on_grid


def prepare_base_run_truth(
    base_flood_map: Path,
    river_mask_file: Path,
    subbasins: gpd.GeoDataFrame,
    minimum_flood_depth: float,
) -> PreparedObservation:
    """Prepare the maximum flood map of the base run as the "observation" for the forecasts.

    The base run is forced with observed meteorology, so evaluating the forecasts
    against it shows the error that comes from the weather forecast only (model
    errors that the base run and the forecasts share are not visible).

    On the grid of the base run flood map:
        - FLOOD: water depth >= minimum_flood_depth.
        - DRY: lower water depth or no water (the flood maps store NaN below the
          minimum flood depth).
        - RIVER: cells of the river mask; excluded from the metrics. This must be the
          same river mask as used for the flood probability maps of the forecasts.
        - NO_DATA: outside the evaluated subbasins; excluded from the metrics.

    Args:
        base_flood_map: Maximum flood map (zarr) of the base run.
        river_mask_file: Vector file with the (buffered) river geometries to exclude,
            e.g. common_river_mask.geoparquet; rasterised with all touched cells.
        subbasins: Outline of the evaluated area (e.g. the catchment boundary or the
            subbasins of the base run).
        minimum_flood_depth: Minimum water depth (in meters) to consider as flooded.

    Returns:
        The prepared base run, to evaluate the forecasts against.
    """
    depth = north_up(read_zarr(base_flood_map))
    crs = depth.rio.crs
    shape = depth.shape
    transform = depth.rio.transform(recalc=True)

    rivers = gpd.read_parquet(river_mask_file).to_crs(crs)
    rivers = rivers[rivers.geometry.notna() & ~rivers.geometry.is_empty]
    river_cells = geometry_mask(
        rivers.geometry,
        out_shape=shape,
        transform=transform,
        all_touched=True,
        invert=True,
    )
    inside_subbasins = geometry_mask(
        subbasins.to_crs(crs).geometry,
        out_shape=shape,
        transform=transform,
        invert=True,
    )

    flooded = np.nan_to_num(np.asarray(depth.values), nan=0.0) >= minimum_flood_depth
    values = np.where(flooded, FLOOD, DRY).astype(np.int8)
    values[river_cells] = RIVER
    values[~inside_subbasins] = NO_DATA
    observation = (
        xr.DataArray(values, coords={"y": depth.y, "x": depth.x}, dims=("y", "x"))
        .rio.write_crs(crs)
        .rio.write_nodata(NO_DATA)
    )

    # only the categories that occur, because every area calculation reprojects the
    # whole catchment
    present = set(np.unique(values).tolist())
    category_areas_km2 = {
        key: calculate_area_km2(observation == category) if category in present else 0.0
        for category, key in OBSERVATION_AREA_KEYS.items()
    }
    print(
        f"Base run {base_flood_map.name}: {category_areas_km2['observed_flood_km2']:.1f} km² "
        f"flooded (>= {minimum_flood_depth} m), {category_areas_km2['river_km2']:.1f} km² "
        f"river excluded ({int(river_cells.sum()):,} cells of {river_mask_file.name})."
    )
    evaluated_observation = observation.copy(
        data=np.where(values < 0, -1, values).astype(np.int8)
    )
    return PreparedObservation(
        name=BASE_RUN_REGION,
        observation=observation,
        evaluated_observation=evaluated_observation,
        category_areas_km2=category_areas_km2,
        region_border=subbasins,
    )


def flood_extent_from_mask(
    flooded: np.ndarray, prepared: PreparedObservation
) -> xr.DataArray:
    """Flood extent on the evaluation grid from a boolean array on that grid.

    Args:
        flooded: True where flooded, on the grid of prepared.observation.
        prepared: The prepared observation (see prepare_observation or
            prepare_base_run_truth).

    Returns:
        Flood extent on the evaluation grid: 1 (flood), 0 (no flood), -1 (excluded).
    """
    observation_values = np.asarray(prepared.observation.values)
    return prepared.observation.copy(
        data=np.where(observation_values < 0, -1, flooded).astype(np.int8)
    )


def plot_flood_probability_map(
    probability: xr.DataArray,
    prepared: PreparedObservation,
    flood_probability_threshold: float,
    output_folder: Path,
    name: str,
    title: str,
    dpi: int = 300,
) -> None:
    """Plot a flood probability map, with the flooded area of the base run below it.

    The OpenStreetMap background is downloaded at the first plot and reused (stored
    in prepared.basemap). The plot is saved as <output_folder>/<name>_flood_probability_plot.png.

    Args:
        probability: Fraction of the ensemble members flooding each cell (0-1), on
            the grid of prepared.observation.
        prepared: The prepared base run (see prepare_base_run_truth).
        flood_probability_threshold: Threshold of the binary ensemble flood map,
            marked on the colour bar.
        output_folder: Folder where the plot is saved.
        name: Name used in the output filename.
        title: Title of the plot.
        dpi: Resolution of the plot in dots per inch.
    """
    extent = prepared.extent
    observation = prepared.observation
    fig, ax = plt.subplots(figsize=(10, 10))
    base_flooded = observation == FLOOD
    ax.imshow(
        base_flooded.where(base_flooded),
        extent=extent,
        cmap=ListedColormap(["black"]),
        alpha=0.3,
        interpolation="none",
        zorder=1,
    )
    image = ax.imshow(
        probability.where((probability > 0) & (observation >= 0)),
        extent=extent,
        cmap="YlGnBu",
        vmin=0,
        vmax=1,
        interpolation="none",
        zorder=2,
    )
    prepared.region_border.boundary.plot(ax=ax, color="black", linewidth=1, zorder=3)
    left, right, bottom, top = extent
    if prepared.basemap is None and not prepared.basemap_unavailable:
        prepared.basemap = download_basemap((left, bottom, right, top))
        prepared.basemap_unavailable = prepared.basemap is None
    if prepared.basemap is not None:
        basemap_image, basemap_extent = prepared.basemap
        ax.imshow(basemap_image, extent=basemap_extent, zorder=0, alpha=0.9)
    # imshow and the boundary change the axis limits, so set them again
    ax.set_xlim(left, right)
    ax.set_ylim(bottom, top)
    colorbar = fig.colorbar(image, ax=ax, shrink=0.7)
    colorbar.set_label("Flood probability (fraction of ensemble members)")
    colorbar.ax.axhline(flood_probability_threshold, color="red", linewidth=2)
    ax.legend(
        handles=[
            mpatches.Patch(color="black", alpha=0.3),
            Line2D([0], [0], color="red", linewidth=2),
        ],
        labels=[
            "Flooded in the base run",
            f"Threshold {flood_probability_threshold:.0%} (binary forecast)",
        ],
        loc="lower left",
    )
    ax.set_title(title, fontsize=12)
    ax.set_xlabel("Longitude [°]")
    ax.set_ylabel("Latitude [°]")
    ax.set_aspect("equal", adjustable="box")
    plot_path = output_folder / f"{name}_flood_probability_plot.png"
    fig.savefig(plot_path, dpi=dpi, bbox_inches="tight")
    plt.close(fig)
    print(f"Flood probability plot saved as: {plot_path}")


def evaluate_flood_extent(
    flood_extent: xr.DataArray,
    prepared: PreparedObservation,
    output_folder: Path,
    name: str,
    plot: bool = True,
    visualization_type: Literal["Hillshade", "OSM", "None"] = "Hillshade",
    elevation_data: xr.DataArray | None = None,
    dpi: int = 300,
    title: str | None = None,
) -> dict[str, float]:
    """Evaluate a flood extent on the evaluation grid against a prepared observation.

    The metrics are written to <output_folder>/<name>_performance_metrics.json.

    Args:
        flood_extent: Flood extent on the evaluation grid: 1 (flood), 0 (no flood),
            -1 (excluded), see flood_extent_on_grid.
        prepared: The prepared observation (see prepare_observation).
        output_folder: Folder where the results are saved.
        name: Name used in the output filenames.
        plot: Whether to make the validation plot.
        visualization_type: Type of validation plot: "Hillshade", "OSM" (OpenStreetMap
            background) or "None" (no background, with the outline of the evaluated
            area, e.g. for the whole catchment).
        elevation_data: Elevation data, needed for the first Hillshade plot.
        dpi: Resolution of the plot in dots per inch.
        title: Title of the plot. If None, a general title is used.

    Returns:
        Dictionary containing performance metrics:
            - hit_rate_pct: Percentage of correctly predicted flooded areas.
            - false_alarm_ratio_pct: Percentage of falsely predicted flooded areas.
            - csi_pct: Percentage of accurately predicted flood areas (CSI).
            - flooded_area_km2: Total simulated flooded area in square kilometers.
            - observed_flood_km2, observed_dry_km2, no_data_km2, cloud_km2,
              permanent_water_km2, river_km2: Area per observation category.
    """
    results: dict[str, float] = calculate_flood_metrics(
        flood_extent, prepared.evaluated_observation
    )
    results["flooded_area_km2"] = calculate_area_km2(flood_extent)
    results.update(prepared.category_areas_km2)

    if plot:
        plot_flood_map_validation(
            simulated=flood_extent,
            prepared=prepared,
            metrics=results,
            output_folder=output_folder,
            name=name,
            visualization_type=visualization_type,
            elevation_data=elevation_data,
            dpi=dpi,
            title=title,
        )

    with open(output_folder / f"{name}_performance_metrics.json", "w") as f:
        json.dump(results, f, indent=4)

    return results


def evaluate_flood_map(
    simulated: xr.DataArray,
    prepared: PreparedObservation,
    minimum_flood_depth: float,
    output_folder: Path,
    name: str,
    plot: bool = True,
    visualization_type: Literal["Hillshade", "OSM"] = "Hillshade",
    elevation_data: xr.DataArray | None = None,
    dpi: int = 300,
    title: str | None = None,
) -> dict[str, float]:
    """Evaluate one flood map against a prepared observation.

    Combination of flood_extent_on_grid and evaluate_flood_extent.

    Args:
        simulated: Simulated water depth.
        prepared: The prepared observation (see prepare_observation).
        minimum_flood_depth: Minimum water depth (in meters) to consider as flooded.
        output_folder: Folder where the results are saved.
        name: Name used in the output filenames.
        plot: Whether to make the validation plot.
        visualization_type: Type of validation plot, "Hillshade" or "OSM".
        elevation_data: Elevation data, needed for the first Hillshade plot.
        dpi: Resolution of the plot in dots per inch.
        title: Title of the plot. If None, a general title is used.

    Returns:
        Dictionary containing performance metrics (see evaluate_flood_extent).
    """
    return evaluate_flood_extent(
        flood_extent=flood_extent_on_grid(simulated, prepared, minimum_flood_depth),
        prepared=prepared,
        output_folder=output_folder,
        name=name,
        plot=plot,
        visualization_type=visualization_type,
        elevation_data=elevation_data,
        dpi=dpi,
        title=title,
    )


def calculate_performance_metrics(
    observation: xr.DataArray,
    simulated: xr.DataArray,
    output_folder: Path,
    sfincs_root: Path,
    elevation_data: xr.DataArray | None,
    minimum_flood_depth: float,
    visualization_type: Literal["Hillshade", "OSM"] = "Hillshade",
    name: str = "simulation",
    dpi: int = 300,
    clip_file: Path | None = None,
) -> dict[str, float] | None:
    """Evaluate one flood map against one observation, including the validation plot.

    Shortcut for load_rivers_and_subbasins, prepare_observation and
    evaluate_flood_map. To evaluate many flood maps against the same observation,
    use those functions directly, so the observation is only prepared once.

    Args:
        observation: Observed flood extent data as an xarray DataArray.
        simulated: Model-generated flood map data as an xarray DataArray.
        output_folder: Path to the folder where results will be saved.
        sfincs_root: SFINCS model folder with the rivers and subbasins,
            e.g. <simulation_root>/<run_name>/SFINCS/group_0.
        elevation_data: Elevation data for the Hillshade plot.
        minimum_flood_depth: Minimum water depth (in meters) to consider as flooded.
        visualization_type: Type of visualization for plotting (default is "Hillshade").
        name: Name of the simulation for filename purposes.
        dpi: Resolution of the output figure in dots per inch (default is 300).
        clip_file: Optional vector file; the observation is clipped to its geometry.

    Returns:
        Dictionary containing performance metrics (see evaluate_flood_map), or None
        if the observation does not overlap the evaluated area.
    """
    rivers, subbasins = load_rivers_and_subbasins(sfincs_root)
    prepared = prepare_observation(observation, name, rivers, subbasins, clip_file)
    if prepared is None:
        return None
    return evaluate_flood_map(
        simulated=simulated,
        prepared=prepared,
        minimum_flood_depth=minimum_flood_depth,
        output_folder=output_folder,
        name=name,
        plot=True,
        visualization_type=visualization_type,
        elevation_data=elevation_data,
        dpi=dpi,
    )


def plot_flood_map_validation(
    simulated: xr.DataArray,
    prepared: PreparedObservation,
    metrics: dict[str, float],
    output_folder: Path,
    name: str,
    visualization_type: Literal["Hillshade", "OSM", "None"],
    elevation_data: xr.DataArray | None,
    dpi: int,
    title: str | None = None,
) -> None:
    """Plot hits, misses, false alarms and excluded areas of one flood map.

    Nothing is plotted when the flood map has no flooded cells in the evaluated area.
    The plot is saved as <output_folder>/<name>_validation_floodextent_plot.png.

    Args:
        simulated: Simulated flood extent on the evaluation grid: 1 (flood),
            0 (no flood), -1 (excluded).
        prepared: The prepared observation.
        metrics: Performance metrics, shown in the legend of the OSM plot.
        output_folder: Folder where the plot is saved.
        name: Name used in the output filename.
        visualization_type: Type of plot: "Hillshade", "OSM" (OpenStreetMap
            background) or "None" (no background, with the outline of the evaluated
            area).
        elevation_data: Elevation data, needed for the first Hillshade plot.
        dpi: Resolution of the plot in dots per inch.
        title: Title of the plot. If None, a general title is used.

    Raises:
        ValueError: If visualization_type is unknown, or elevation_data is missing
            for the first Hillshade plot.
    """
    observation = prepared.observation
    subbasins = prepared.region_border
    target_crs = observation.rio.crs
    flood_extent = prepared.extent
    hit_rate_pct = metrics["hit_rate_pct"]
    false_alarm_ratio_pct = metrics["false_alarm_ratio_pct"]
    csi_pct = metrics["csi_pct"]

    if (simulated == 1).any():
        misses = (observation == 1) & (simulated == 0)
        simulation_masked = simulated.where(simulated == 1)
        hits = simulation_masked.where(observation == 1)
        misses_masked = misses.where(misses == 1)

        if visualization_type in ("OSM", "None"):
            margin = 0.02
            fig, ax = plt.subplots(figsize=(10, 10))

            # Set plot extent including margin
            ax.set_xlim(flood_extent[0] - margin, flood_extent[1] + margin)
            ax.set_ylim(flood_extent[2] - margin, flood_extent[3] + margin)

            # Excluded observation categories (no data, cloud, permanent water, river)
            excluded_handles, excluded_labels = plot_excluded_observation_categories(
                ax, observation, flood_extent, zorder=1.5
            )

            ax.imshow(
                simulation_masked,  # False alarms (where obs is 0)
                extent=flood_extent,
                # origin="lower",
                cmap="Wistia",
                vmin=0,
                vmax=1,
                interpolation="none",
                zorder=2,
            )
            ax.imshow(
                misses_masked,  # Misses
                extent=flood_extent,
                # origin="lower",
                cmap="autumn_r",
                vmin=0,
                vmax=1,
                interpolation="none",
                zorder=3,
            )

            ax.imshow(
                hits,
                extent=flood_extent,
                # origin="lower",
                cmap="brg",
                vmin=0,
                vmax=1,
                interpolation="none",
                zorder=4,
            )

            # subbasins.boundary.plot(
            #     ax=ax,
            #     color="black",
            #     linestyle="--",
            #     linewidth=1.5,
            #     zorder=5,
            #     alpha=0.5,
            # )
            # Add a base map; the tiles are downloaded once per observation and
            # reused for all flood maps evaluated against it
            if visualization_type == "None":
                subbasins.boundary.plot(ax=ax, color="black", linewidth=1, zorder=5)
            elif prepared.basemap is None and not prepared.basemap_unavailable:
                prepared.basemap = download_basemap(
                    (
                        flood_extent[0] - margin,
                        flood_extent[2] - margin,
                        flood_extent[1] + margin,
                        flood_extent[3] + margin,
                    )
                )
                prepared.basemap_unavailable = prepared.basemap is None
            if prepared.basemap is not None:
                basemap_image, basemap_extent = prepared.basemap
                ax.imshow(basemap_image, extent=basemap_extent, zorder=0, alpha=0.9)
                # imshow changes the axis limits, so set them again
                ax.set_xlim(flood_extent[0] - margin, flood_extent[1] + margin)
                ax.set_ylim(flood_extent[2] - margin, flood_extent[3] + margin)

            ax.set_title(
                title or "Validation of the Predicted Flood Areas", fontsize=14
            )
            ax.set_xlabel("Longitude [°]")
            ax.set_ylabel("Latitude [°]")
            ax.set_aspect("equal", adjustable="box")

            green_patch = mpatches.Patch(color="#94f944", label="Hits")
            orange_patch = mpatches.Patch(color="orange", label="False Alarms")
            red_patch = mpatches.Patch(color="red", label="Misses")

            catchment_patch = Line2D(
                [0],
                [0],
                color="black",
                linestyle="--",
                linewidth=1.5,
                label="Catchment Border",
            )
            handles = [
                green_patch,
                orange_patch,
                red_patch,
                *excluded_handles,
                # catchment_patch,
            ]
            labels = [
                "Hits",
                "False Alarms",
                "Misses",
                *excluded_labels,
                # "Catchment"
            ]

            import matplotlib.text as mtext

            # Add a separator and the metrics using empty patches
            text_marker = mtext.Text()
            handles.extend([text_marker] * 4)  # 1 for spacer, 3 for metrics
            labels.extend(
                [
                    "",  # Empty line separator
                    f"HR  = {hit_rate_pct:.2f} %",
                    f"FAR = {false_alarm_ratio_pct:.2f} %",
                    f"CSI = {csi_pct:.2f} %",
                ]
            )
            from matplotlib.legend_handler import HandlerBase

            class TextOnlyHandler(HandlerBase):
                def create_artists(
                    self,
                    legend,
                    orig_handle,
                    xdescent,
                    ydescent,
                    width,
                    height,
                    fontsize,
                    trans,
                ):
                    # Return an invisible artist instead of an empty list.
                    artist = mtext.Text(
                        x=0,
                        y=0,
                        text="",
                        transform=trans,
                    )
                    artist.set_visible(False)
                    return [artist]

            # Create a single legend
            ax.legend(
                handles=handles,
                labels=labels,
                # the whole catchment (base run) fills the upper right corner of its
                # bounding box, so the legend goes to the empty lower left corner
                loc="lower left"
                if visualization_type == "None" or prepared.name == BASE_RUN_REGION
                else "best",
                facecolor=(1.0, 1.0, 1.0, 0.8),
                edgecolor="grey",
                prop={"family": "monospace", "size": 10},
                handler_map={
                    text_marker: TextOnlyHandler()
                },  # Strips handle width for text rows
            )

            ax.annotate(
                target_crs.to_string(),
                xy=(0.99, 0.02),  # Bottom right corner in axes coordinates
                xycoords="axes fraction",
                fontsize=8,
                bbox=dict(
                    facecolor="white",
                    edgecolor="grey",
                    boxstyle="round,pad=0.2",
                    alpha=0.8,
                ),
                verticalalignment="bottom",
                horizontalalignment="right",
                zorder=7,
            )

            fig.savefig(
                output_folder / f"{name}_validation_floodextent_plot.png",
                dpi=dpi,
                bbox_inches="tight",
            )
            print(
                f"Figure with {visualization_type} saved as: {output_folder / f'{name}_validation_floodextent_plot.png'}"
            )
            plt.close(fig)

        elif visualization_type == "Hillshade":
            green_cmap = mcolors.ListedColormap(["green"])  # Hits
            orange_cmap = mcolors.ListedColormap(["orange"])  # False alarms
            red_cmap = mcolors.ListedColormap(["red"])  # Misses

            fig, ax = plt.subplots(figsize=(10, 10))

            # the hillshade only depends on the observation grid, so it is
            # calculated at the first plot and reused for all other flood maps
            if prepared.hillshade is None:
                if elevation_data is None:
                    raise ValueError("elevation_data is needed for the Hillshade plot.")
                prepared.hillshade = calculate_hillshade(elevation_data, observation)
            hillshade = prepared.hillshade

            ax.imshow(
                hillshade,
                cmap="gray",
                extent=flood_extent,
            )

            subbasins.boundary.plot(
                ax=ax, edgecolor="black", linewidth=2, label="Region Boundary"
            )

            # Excluded observation categories (no data, cloud, permanent water, river)
            excluded_handles, excluded_labels = plot_excluded_observation_categories(
                ax, observation, flood_extent, zorder=1.5
            )
            ax.imshow(
                simulation_masked,
                extent=flood_extent,
                cmap=orange_cmap,
                interpolation="none",
                zorder=2,
            )
            ax.imshow(
                hits,
                extent=flood_extent,
                cmap=green_cmap,
                interpolation="none",
                zorder=3,
            )
            ax.imshow(
                misses_masked,
                extent=flood_extent,
                cmap=red_cmap,
                interpolation="none",
                zorder=4,
            )

            ax.set_aspect("equal")
            ax.axis("off")
            ax.set_title(
                title or "Validation of the Predicted Flood Areas", fontsize=14
            )
            handles = [
                mpatches.Patch(color=green_cmap(0.5)),
                mpatches.Patch(color=red_cmap(0.5)),
                mpatches.Patch(color=orange_cmap(0.5)),
                *excluded_handles,
                mlines.Line2D([], [], color="black", linewidth=2),
            ]

            labels: list[str] = [
                "Hits",
                "Misses",
                "False alarms",
                *excluded_labels,
                "Region",
            ]

            plt.legend(handles=handles, labels=labels, loc="upper right", fontsize=16)

            plt.savefig(
                output_folder / f"{name}_validation_floodextent_plot.png", dpi=dpi
            )
            print(
                f"Figure with {visualization_type} saved as: {output_folder / f'{name}_validation_floodextent_plot.png'}"
            )
            plt.close(fig)

        else:
            raise ValueError(
                f"Unknown visualization type: {visualization_type}, choose 'OSM', 'Hillshade' or 'None'."
            )


# Metrics in the forecast spread plot: (column, title, y-axis limits, colour)
FORECAST_SPREAD_METRICS: list[tuple[str, str, tuple[float, float] | None, str]] = [
    ("hit_rate_pct", "Hit Rate (%)", (0, 100), "#2E86AB"),
    ("false_alarm_ratio_pct", "False Alarm Ratio (%)", (0, 100), "#A23B72"),
    ("csi_pct", "Critical Success Index (%)", (0, 100), "#F18F01"),
    ("flooded_area_km2", "Flooded Area (km²)", None, "#636EFA"),
]


def summarise_forecast_spread(performance_df: pd.DataFrame) -> pd.DataFrame:
    """Summarise the spread of the ensemble members per forecast initialisation.

    The spread is calculated over the ensemble members (member_type 'ensemble',
    members 1-50); the control forecast (member 0) and the binary ensemble flood map
    (member_type 'ensemble_probability') are added as separate columns.

    Args:
        performance_df: Performance metrics per member, with the columns
            'forecast_init', 'member_type' and the metrics of FORECAST_SPREAD_METRICS.

    Returns:
        One row per forecast initialisation with, per metric, the number of ensemble
        members, mean, standard deviation, minimum, 10th/25th/50th/75th/90th
        percentile and maximum over the ensemble members, the value of the control
        forecast (<metric>_control) and of the binary ensemble flood map
        (<metric>_ensemble_probability).
    """
    metric_columns = [metric for metric, _, _, _ in FORECAST_SPREAD_METRICS]
    member_type = performance_df["member_type"]
    spread = (
        performance_df[member_type == "ensemble"]
        .groupby("forecast_init")[metric_columns]
        .describe(percentiles=[0.1, 0.25, 0.5, 0.75, 0.9])
    )
    spread.columns = [f"{metric}_{statistic}" for metric, statistic in spread.columns]

    for selected_type, suffix in (
        ("control", "_control"),
        ("ensemble_probability", "_ensemble_probability"),
    ):
        selected = (
            performance_df[member_type == selected_type]
            .set_index("forecast_init")[metric_columns]
            .add_suffix(suffix)
        )
        spread = spread.join(selected)
    return spread.reset_index()


def create_forecast_performance_plots(
    performance_df: pd.DataFrame,
    event_name: str,
    output_folder: Path,
    reference_metrics: dict[str, float] | None = None,
    title: str | None = None,
) -> None:
    """Plot the spread of the ensemble per forecast initialisation for each metric.

    For each forecast initialisation, a boxplot shows the distribution over the
    ensemble members (members 1-50): the box spans the 25th to 75th percentile with
    the median as a line, the whiskers the 10th to 90th percentile, and dots the
    members outside that range. The ensemble mean is shown as black dots, the
    control forecast (member 0) as a red star, the binary ensemble flood map (cells
    flooded by at least the flood probability threshold of the members) as a blue
    diamond, and the reference run (observed forcing) as a grey dashed line.
    Without ensemble members in performance_df (e.g. when evaluating against the
    base run), only the control forecast and the binary ensemble flood map are shown.

    Args:
        performance_df: Performance metrics per member. Must include the columns
            'forecast_init', 'member_type' ('ensemble', 'control' or
            'ensemble_probability'), 'flood_probability_threshold',
            'hit_rate_pct', 'false_alarm_ratio_pct', 'csi_pct' and 'flooded_area_km2'.
        event_name: Name of the flood event (and region), used in the title and filename.
        output_folder: Directory to save the plot.
        reference_metrics: Optional metrics of the reference run (observed forcing),
            shown as a horizontal line in each subplot.
        title: Title of the figure. If None, a title with the event name is used.

    Raises:
        ValueError: If required columns are missing from performance_df.
    """
    required_columns = [
        "forecast_init",
        "member_type",
        "flood_probability_threshold",
    ] + [metric for metric, _, _, _ in FORECAST_SPREAD_METRICS]
    missing_columns = [
        col for col in required_columns if col not in performance_df.columns
    ]
    if missing_columns:
        raise ValueError(
            f"Missing required columns in performance_df: {missing_columns}"
        )

    member_type = performance_df["member_type"]
    # only evaluated members (e.g. not a forecast that ends before a satellite image)
    ensemble = performance_df[member_type == "ensemble"].dropna(subset=["csi_pct"])
    forecast_inits: list[str] = sorted(performance_df["forecast_init"].unique())
    positions = np.arange(len(forecast_inits))
    members_per_init = (
        ensemble.groupby("forecast_init").size().reindex(forecast_inits, fill_value=0)
    )
    has_members = not ensemble.empty
    tick_labels = []
    for forecast_init in forecast_inits:
        init_time = pd.to_datetime(forecast_init, format="%Y%m%dT%H%M%S")
        # short labels, so the dates do not overlap: the time only when it is not
        # midnight (ECMWF forecasts usually start at 00:00), each part on its own line
        label = f"{init_time:%d %b}"
        if (init_time.hour, init_time.minute) != (0, 0):
            label += f"\n{init_time:%H:%M}"
        if has_members:
            label += f"\nn={members_per_init[forecast_init]}"
        tick_labels.append(label)
    control = (
        performance_df[member_type == "control"]
        .set_index("forecast_init")
        .reindex(forecast_inits)
    )
    ensemble_probability = performance_df[member_type == "ensemble_probability"]
    thresholds = ensemble_probability["flood_probability_threshold"].dropna().unique()
    ensemble_probability = ensemble_probability.set_index("forecast_init").reindex(
        forecast_inits
    )

    fig, axes = plt.subplots(2, 2, figsize=(15, 10))
    fig.suptitle(
        title or f"Forecast Performance Metrics with Ensemble Spread - {event_name}",
        fontsize=16,
        fontweight="bold",
    )

    for ax, (metric, metric_title, y_limits, color) in zip(
        axes.flat, FORECAST_SPREAD_METRICS
    ):
        if has_members:
            member_values = [
                ensemble.loc[ensemble["forecast_init"] == forecast_init, metric]
                .dropna()
                .to_numpy()
                for forecast_init in forecast_inits
            ]
            ax.boxplot(
                member_values,
                positions=positions,
                widths=0.6,
                whis=(10, 90),
                patch_artist=True,
                boxprops={"facecolor": color, "alpha": 0.4},
                medianprops={"color": "black"},
                flierprops={"marker": ".", "markersize": 4, "alpha": 0.6},
            )
            ax.plot(
                positions,
                [values.mean() if len(values) else np.nan for values in member_values],
                "ko-",
                linewidth=1.5,
                markersize=6,
                label="Ensemble mean (members 1-50)",
            )
        ax.scatter(
            positions,
            control[metric],
            marker="*",
            s=180,
            color="red",
            edgecolor="darkred",
            zorder=5,
            label="Control forecast (member 0)",
        )
        if len(thresholds) > 0:
            ax.scatter(
                positions,
                ensemble_probability[metric],
                marker="D",
                s=70,
                color="royalblue",
                edgecolor="navy",
                zorder=5,
                label=f"Ensemble ≥ {thresholds[0]:.0%} of members",
            )
        if reference_metrics is not None:
            ax.axhline(
                reference_metrics[metric],
                color="grey",
                linestyle="--",
                linewidth=2,
                label="Reference run (observed forcing)",
            )
        if has_members:
            # legend entry for the boxes
            ax.add_patch(
                mpatches.Rectangle(
                    (np.nan, np.nan),
                    0,
                    0,
                    facecolor=color,
                    alpha=0.4,
                    edgecolor="black",
                    label="Members 1-50: box 25-75%, whiskers 10-90%",
                )
            )

        ax.set_title(metric_title, fontweight="bold")
        ax.set_ylabel(metric_title)
        if y_limits is not None:
            ax.set_ylim(*y_limits)
        ax.set_xticks(positions, tick_labels)
        ax.set_xlim(-0.5, len(forecast_inits) - 0.5)
        ax.set_xlabel("Forecast initialisation")
        ax.grid(True, axis="y", alpha=0.3)

    # one legend for all subplots, below the plots, so it does not cover any data
    handles, labels = axes.flat[0].get_legend_handles_labels()
    # the boxes have a different colour in each subplot, so show them in grey
    handles = [
        mpatches.Patch(facecolor="lightgrey", edgecolor="black", label=label)
        if isinstance(handle, mpatches.Rectangle)
        else handle
        for handle, label in zip(handles, labels)
    ]
    plt.tight_layout(rect=(0, 0.07, 1, 1))
    fig.legend(
        handles,
        labels,
        loc="lower center",
        ncol=3,
        fontsize=11,
        frameon=False,
    )

    plot_filename = f"{event_name.replace(':', '_')}_forecast_performance_spread.png"
    fig.savefig(output_folder / plot_filename, dpi=300, bbox_inches="tight")
    plt.close(fig)
    print(f"Forecast performance spread plot saved as: {output_folder / plot_filename}")


def create_flood_animation(
    simulation_dir: Path,
    output_path_stem: Path,
    minimum_flood_depth: float,
    logger: Any,
    step: int = 1,
    fps: int = 5,
    dpi: int = 100,
    background: str = "sat",
    zoom: int = 12,
    fmt: str | None = None,
    vmax: float | None = None,
) -> Path | None:
    """Create a flood depth animation from a single SFINCS simulation output.

    Reads the per-time-step water depth (``h``) from ``sfincs_map.nc`` in the
    simulation directory and renders it as a video (MP4 if ffmpeg is available,
    otherwise an animated GIF), optionally on top of a satellite or OSM
    background map.

    Args:
        simulation_dir: SFINCS simulation directory containing ``sfincs_map.nc``.
        output_path_stem: Output file path without extension; the extension is
            derived from the selected format.
        minimum_flood_depth: Water depths below this value (in m) are masked.
        logger: Logger for progress and warning messages.
        step: Animate every nth time step.
        fps: Frames per second of the video.
        dpi: Resolution of the video frames.
        background: Background map: "sat" (satellite), "osm", or "none".
        zoom: Zoom level of the background map tiles.
        fmt: Output format, "mp4" or "gif". If None, MP4 is used when ffmpeg is
            available and GIF otherwise.
        vmax: Upper limit of the color scale in m. If None, the 98th percentile
            of the wet-cell depths is used, so that a few deep (river channel)
            cells do not compress the rest of the flood into the lightest color
            bin; deeper cells saturate into the darkest bin.

    Returns:
        Path to the created animation, or None if the simulation has no
        per-time-step water depth output or no flooding above the threshold.

    Raises:
        RuntimeError: If fmt is "mp4" but no ffmpeg is available.
        ValueError: If fmt or background has an unknown value.
    """
    if fmt not in (None, "mp4", "gif"):
        raise ValueError(f"Unknown format: {fmt}. Use 'mp4' or 'gif'.")
    if background not in ("sat", "osm", "none"):
        raise ValueError(
            f"Unknown background: {background}. Use 'sat', 'osm' or 'none'."
        )

    sfincs_model = SfincsModel(str(simulation_dir), mode="r")
    sfincs_model.read()
    results = sfincs_model.output.data

    if "h" in results:
        water_depth_m = results["h"]
        assert isinstance(water_depth_m, xr.DataArray)
    elif "zs" in results and "zb" in results:
        water_surface_m, bed_elevation_m = results["zs"], results["zb"]
        assert isinstance(water_surface_m, xr.DataArray)
        assert isinstance(bed_elevation_m, xr.DataArray)
        water_depth_m = water_surface_m - bed_elevation_m
    else:
        logger.warning(
            f"No per-time-step water depth (h or zs/zb) found in {simulation_dir / 'sfincs_map.nc'}. "
            "Set hazards.floods.flood_map_output_interval_seconds in the model config "
            "(e.g. 3600 for hourly maps) and re-run the model to store intermediate flood maps."
        )
        return None

    water_depth_m = water_depth_m.where(water_depth_m > minimum_flood_depth)
    if water_depth_m.time.size <= 1:
        logger.warning(
            f"Only {water_depth_m.time.size} time step(s) found in {simulation_dir / 'sfincs_map.nc'}; "
            "cannot animate. Set hazards.floods.flood_map_output_interval_seconds in the "
            "model config (e.g. 3600 for hourly maps) and re-run the model."
        )
        return None

    max_depth_m = float(water_depth_m.max().values)
    if not np.isfinite(max_depth_m):
        logger.warning(
            f"No flooding above {minimum_flood_depth} m in {simulation_dir.name}, skipping animation."
        )
        return None

    # select the animated frames and load them into memory
    if step < 1:
        raise ValueError(f"step must be >= 1, got {step}.")
    frame_indices = np.arange(0, water_depth_m.time.size, step)
    frames: np.ndarray = water_depth_m.isel(time=frame_indices).values
    frame_times = water_depth_m.time.values[frame_indices]

    # scale the colorbar to the bulk of the wet cells rather than the absolute
    # maximum, which is typically reached only inside the river channel
    if vmax is None:
        vmax = float(np.nanquantile(frames, 0.98))
        if vmax <= minimum_flood_depth:
            vmax = max_depth_m

    # discrete flood depth colormap (color scheme shared with the flood map plots)
    cmap = ListedColormap(FLOOD_DEPTH_COLORS)
    bounds = np.linspace(minimum_flood_depth, vmax, cmap.N + 1)
    norm = BoundaryNorm(bounds, cmap.N)
    colorbar_extend = "max" if max_depth_m > vmax else "neither"

    # 2D cell-center coordinates: xc/yc for rotated grids, else regular x/y
    if "xc" in water_depth_m.coords and "yc" in water_depth_m.coords:
        x_2d = water_depth_m["xc"].values
        y_2d = water_depth_m["yc"].values
    else:
        x_2d, y_2d = np.meshgrid(water_depth_m["x"].values, water_depth_m["y"].values)

    crs = water_depth_m.rio.crs

    fig = plt.figure(figsize=(10, 8))
    ax = fig.add_subplot()
    ax.set_aspect("equal")
    mesh_kwargs: dict[str, Any] = {}
    if background != "none":
        # fetch the background tiles once as a static image (in Web Mercator)
        # instead of a cartopy tile layer, which would be re-rendered for
        # every frame of the animation
        transformer = Transformer.from_crs(crs, "EPSG:3857", always_xy=True)
        x_2d, y_2d = transformer.transform(x_2d, y_2d)
        tile_source = (
            ctx.providers.Esri.WorldImagery  # ty:ignore[unresolved-attribute]
            if background == "sat"
            else ctx.providers.OpenStreetMap.Mapnik  # ty:ignore[unresolved-attribute]
        )
        tiles, tiles_extent = ctx.bounds2img(
            x_2d.min(),
            y_2d.min(),
            x_2d.max(),
            y_2d.max(),
            zoom=zoom,
            source=tile_source,
        )
        ax.imshow(tiles, extent=tiles_extent, zorder=0)
        ax.set_xlim(x_2d.min(), x_2d.max())
        ax.set_ylim(y_2d.min(), y_2d.max())
        mesh_kwargs["alpha"] = 0.8
    ax.set_xticks([])
    ax.set_yticks([])

    mesh = ax.pcolormesh(
        x_2d,
        y_2d,
        np.ma.masked_invalid(frames[0]),
        cmap=cmap,
        norm=norm,
        shading="auto",
        zorder=1,
        **mesh_kwargs,
    )
    colorbar = fig.colorbar(
        mesh, ax=ax, shrink=0.6, format="%.2f", extend=colorbar_extend
    )
    colorbar.set_label("Water depth (m)")
    title = ax.set_title("")

    def update_frame(frame_index: int) -> list:
        mesh.set_array(np.ma.masked_invalid(frames[frame_index]).ravel())
        timestamp = np.datetime_as_string(frame_times[frame_index], unit="s")
        title.set_text(f"Water depth: {timestamp}")
        return [mesh, title]

    animation = manimation.FuncAnimation(
        fig, update_frame, frames=len(frames), blit=False
    )

    # use the ffmpeg bundled with imageio-ffmpeg, so MP4 export works without
    # a system-wide ffmpeg installation
    try:
        import imageio_ffmpeg

        plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    except ImportError:
        pass

    ffmpeg_available: bool = manimation.writers.is_available("ffmpeg")
    if fmt is None:
        fmt = "mp4" if ffmpeg_available else "gif"
    if fmt == "mp4":
        if not ffmpeg_available:
            raise RuntimeError(
                "MP4 export requires ffmpeg, which was not found. "
                "Install imageio-ffmpeg or use fmt='gif'."
            )
        # crop to even pixel dimensions, required by the yuv420p pixel format
        writer = manimation.FFMpegWriter(
            fps=fps,
            extra_args=[
                "-vf",
                "crop=trunc(iw/2)*2:trunc(ih/2)*2",
                "-pix_fmt",
                "yuv420p",
            ],
        )
    else:
        writer = manimation.PillowWriter(fps=fps)

    output_path = output_path_stem.with_suffix(f".{fmt}")
    logger.info(
        f"Rendering {len(frames)} frames "
        f"({np.datetime_as_string(frame_times[0], unit='s')} - "
        f"{np.datetime_as_string(frame_times[-1], unit='s')}) to {output_path}"
    )
    animation.save(output_path, writer=writer, dpi=dpi)
    plt.close(fig)
    return output_path


class Hydrodynamics:
    """Implements several functions to evaluate the hydrodynamics module of GEB."""

    def __init__(self, model: GEBModel, evaluator: Evaluate) -> None:
        """Initialize the Hydrodynamics evaluation module."""
        self.model = model
        self.evaluator = evaluator

    def animate_flood(
        self,
        run_name: str = "default",
        event: str | None = None,
        step: int = 1,
        fps: int = 5,
        dpi: int = 100,
        background: str = "sat",
        zoom: int = 12,
        fmt: str | None = None,
        vmax: float | None = None,
        *args: Any,
        **kwargs: Any,
    ) -> list[Path]:
        """Create videos of the flood depth over time from SFINCS simulation outputs.

        One animation is created per SFINCS model and event found in the
        simulation root of the run. The videos are written to
        `output/<run_name>/evaluate/hydrodynamics/<event>/`.

        By default GEB does not store intermediate flood maps. Set
        `hazards.floods.flood_map_output_interval_seconds` in the model config
        (e.g. 3600 for hourly maps) and re-run the model first.

        Args:
            run_name: Name of the simulation run to animate.
            event: Only animate simulations whose event name contains this
                string. If None, all events are animated.
            step: Animate every nth time step.
            fps: Frames per second of the video.
            dpi: Resolution of the video frames.
            background: Background map: "sat" (satellite), "osm", or "none".
            zoom: Zoom level of the background map tiles.
            fmt: Output format, "mp4" or "gif". If None, MP4 is used when
                ffmpeg is available and GIF otherwise.
            vmax: Upper limit of the color scale in m. If None, the 98th
                percentile of the wet-cell depths is used; deeper (river
                channel) cells saturate into the darkest bin. Set explicitly
                to compare animations of different runs on the same scale.
            *args: Additional positional arguments (ignored).
            **kwargs: Additional keyword arguments (ignored).

        Returns:
            List of paths to the created animations.

        Raises:
            FileNotFoundError: If no SFINCS simulations are found for the run.
        """
        minimum_flood_depth: float = self.model.config["hazards"]["floods"][
            "minimum_flood_depth"
        ]

        sfincs_root = (
            Path(self.model.config["general"]["simulation_root"])
            / run_name
            / "SFINCS"
            / "group_0"
        )
        if not sfincs_root.exists():
            raise FileNotFoundError(
                f"SFINCS simulation folder {sfincs_root} does not exist. "
                "Did you run the hydrodynamic model?"
            )

        animations_root = Path(self.evaluator.output_folder_evaluate) / "hydrodynamics"

        created_animations: list[Path] = []
        for model_dir in sorted(sfincs_root.iterdir()):
            simulations_folder = model_dir / "simulations"
            if not simulations_folder.is_dir():
                continue
            for simulation_dir in sorted(simulations_folder.iterdir()):
                if not (simulation_dir / "sfincs_map.nc").exists():
                    continue
                if event is not None and event not in simulation_dir.name:
                    continue

                event_folder = animations_root / simulation_dir.name
                event_folder.mkdir(parents=True, exist_ok=True)

                self.model.logger.info(
                    f"Creating flood animation for {model_dir.name} / {simulation_dir.name}"
                )
                animation_path = create_flood_animation(
                    simulation_dir=simulation_dir,
                    output_path_stem=event_folder / f"flood_animation_{model_dir.name}",
                    minimum_flood_depth=minimum_flood_depth,
                    logger=self.model.logger,
                    step=step,
                    fps=fps,
                    dpi=dpi,
                    background=background,
                    zoom=zoom,
                    fmt=fmt,
                    vmax=vmax,
                )
                if animation_path is not None:
                    self.model.logger.info(f"Saved {animation_path}")
                    created_animations.append(animation_path)

        if not created_animations:
            raise FileNotFoundError(
                f"No SFINCS simulations with per-time-step output found in {sfincs_root}"
                + (f" for event filter '{event}'" if event is not None else "")
                + ". Set hazards.floods.flood_map_output_interval_seconds in the model "
                "config (e.g. 3600 for hourly maps) and re-run the model."
            )
        return created_animations

    def evaluate_flood(
        self, run_name: str = "default", *args: Any, **kwargs: Any
    ) -> dict[str, float]:
        """Evaluate flood model performance against validation events.

        This method loads modelled flood maps and corresponding observations for
        pre-set validation events, computes spatial performance metrics (e.g.,
        hit rate, false alarm ratio, critical success index), and generates
        diagnostic visualisations and summary outputs for the specified
        simulation run.

        Args:
            run_name: Name of the simulation run to evaluate.
            *args: Additional positional arguments (ignored).
            **kwargs: Additional keyword arguments (ignored).

        Returns:
            Dictionary containing mean performance metrics across all validation events:
                - CSI_mean: Mean critical success index across events.
                - FAR_mean: Mean false alarm ratio across events.
                - HR_mean: Mean hit rate across events.

        Raises:
            FileNotFoundError: If the flood map folder or observation file does not exist.
        """
        self.config = self.model.config["hazards"]

        eval_flood_folders = (
            Path(self.evaluator.output_folder_evaluate) / "hydrodynamics" / "validation"
        )
        eval_flood_folders.mkdir(parents=True, exist_ok=True)

        flood_maps_folder = self.model.output_folder / "flood_maps"
        if not flood_maps_folder.exists():
            raise FileNotFoundError(
                "Flood map folder does not exist in the output directory. Did you run GEB correctly?"
            )

        # Read validation events
        validation_events_file = self.model.files["geom"]["observations/floods"]
        validation_events = read_geom(validation_events_file)

        if validation_events.empty:
            self.model.logger.warning(
                "No validation events found in the observation file. Skipping evaluation."
            )
            return {
                "CSI_mean": np.nan,
                "FAR_mean": np.nan,
                "HR_mean": np.nan,
            }
        else:
            performance_metrics_list: list[dict[str, float | int]] = []
            for _, event_row in validation_events.iterrows():
                event_name = event_row["name"]
                self.model.logger.info(f"Evaluating event: {event_name}")

                # Create event-specific folder
                event_folder = eval_flood_folders / event_name
                event_folder.mkdir(parents=True, exist_ok=True)

                # Find observation file from model files (setup via setup_flood_observations)
                obs_file = self.model.files["other"][
                    f"observations/floods/{event_name}"
                ]

                if not obs_file.exists():
                    raise FileNotFoundError(
                        f"Observation file for event {event_name} not found at {obs_file}. Please check the path in the config file and ensure setup_flood_observations was run correctly."
                    )

                flood_map_path = flood_maps_folder / f"{event_name}_max.zarr"

                if not flood_map_path.exists():
                    raise FileNotFoundError(
                        f"Flood map for event {event_name} not found at {flood_map_path}. Please check the path in the config file and ensure the simulation was run correctly."
                    )

                performance = calculate_performance_metrics(
                    observation=read_zarr(obs_file),
                    simulated=read_zarr(flood_map_path),
                    output_folder=event_folder,
                    sfincs_root=self._sfincs_root(run_name),
                    minimum_flood_depth=self.config["floods"]["minimum_flood_depth"],
                    elevation_data=read_zarr(
                        self.model.files["other"]["DEM/fathomdem"]
                    ),
                    visualization_type="OSM",
                    name=flood_map_path.stem,
                )
                if performance is None:
                    self.model.logger.warning(
                        f"Performance metrics calculation failed for event {event_name}. Skipping."
                    )
                    continue

                self.model.logger.info(f"Successfully evaluated: {flood_map_path.name}")
                performance_metrics_list.append(performance)

            overall_performance_df = pd.DataFrame(performance_metrics_list)
            overall_performance_df.to_csv(
                eval_flood_folders / "overall_performance_metrics.csv", index=False
            )
            self.model.logger.info("Finished evaluating validation flood events.")

            return {
                "CSI_mean": overall_performance_df["csi_pct"].mean(),
                "FAR_mean": overall_performance_df["false_alarm_ratio_pct"].mean(),
                "HR_mean": overall_performance_df["hit_rate_pct"].mean(),
            }

    def _sfincs_root(self, run_name: str) -> Path:
        """SFINCS model folder of the reference run, with its rivers and subbasins.

        Args:
            run_name: Name of the simulation run.

        Returns:
            Path to <simulation_root>/<run_name>/SFINCS/group_0.
        """
        return (
            Path(self.model.config["general"]["simulation_root"])
            / run_name
            / "SFINCS"
            / "group_0"
        )

    def _clip_file_for_observation(self, observation_file: Path) -> Path | None:
        """Clip file for an observation, chosen by the observation's filename.

        Args:
            observation_file: Path to the observation file.

        Returns:
            The clip file, or None if the observation is not clipped.

        Raises:
            FileNotFoundError: If the clip file for the observation does not exist.
        """
        clip_file: Path | None = None
        for keyword, path in (
            ("vesdre", VESDRE_CLIP_FILE),
            ("maas", MEUSE_CLIP_FILE),
            ("geul", GEUL_CLIP_FILE),
        ):
            if keyword in observation_file.name.lower():
                self.model.logger.info(
                    f"Observation file contains '{keyword}' in its name, "
                    f"clipping flood maps to {path.name}."
                )
                if not path.exists():
                    raise FileNotFoundError(f"Clip file not found at {path}.")
                clip_file = path
        return clip_file

    def _evaluate_against_base_run(
        self,
        event_period: str,
        event_folder: Path,
        base_flood_map: Path,
        forecast_maps: dict[str, dict[str, Path]],
        subbasins: gpd.GeoDataFrame,
        sfincs_root: Path,
        probability_maps_folder: Path,
        river_mask_file: Path,
        minimum_flood_depth: float,
        flood_probability_threshold: float,
        threshold_label: str,
    ) -> list[dict[str, Any]]:
        """Evaluate the forecasts of one event against the base run, over the whole catchment.

        The maximum flood map of the base run (observed forcing) is the "observation"
        (see prepare_base_run_truth). Per forecast initialisation, two forecasts are
        evaluated against it:
            - the control forecast (member 0): its maximum flood map, with a water
              depth >= minimum_flood_depth as flooded;
            - the binary ensemble flood map: the existing flood probability map of
              the ensemble (members 1-50) at <probability_maps_folder>/<init>/
              prob_exceedance_map_wl_min_<minimum_flood_depth>_strategy.zarr, flooded
              where the probability >= flood_probability_threshold.
        NaN in a forecast map (below the minimum flood depth, or outside the area that
        the forecast simulated) counts as not flooded. River cells (river_mask_file,
        the same mask as used for the probability maps) and cells outside the
        evaluated subbasins are excluded. The individual ensemble members are only
        evaluated against the observations.

        Results are written to <event_folder>/base_run/: per forecast initialisation
        the metrics (JSON) and plots, and for all initialisations performance_metrics.csv
        and a plot of the metrics per initialisation.

        Args:
            event_period: Period of the event, e.g. '20210712T000000 - 20210730T000000'.
            event_folder: Output folder of the event.
            base_flood_map: Maximum flood map (zarr) of the base run.
            forecast_maps: Forecast flood maps as {forecast_init: {member: path}}.
            subbasins: Outline of the evaluated area (the catchment boundary or the
                subbasins of the base run).
            sfincs_root: SFINCS folder of the forecast run (for the simulated end).
            probability_maps_folder: Folder with the flood probability maps per
                forecast initialisation.
            river_mask_file: Vector file with the river geometries to exclude.
            minimum_flood_depth: Minimum water depth (in meters) to consider as flooded.
            flood_probability_threshold: Minimum probability (0-1) for the binary
                ensemble flood map.
            threshold_label: Threshold in output filenames, e.g. '30pct'.

        Returns:
            One row per evaluated forecast map, with the metrics.
        """
        base_run_folder = event_folder / BASE_RUN_REGION
        base_run_folder.mkdir(parents=True, exist_ok=True)
        self.model.logger.info(
            f"Evaluating the forecasts against the base run {base_flood_map}, "
            f"probability maps: {probability_maps_folder}, river mask: {river_mask_file}"
        )
        prepared = prepare_base_run_truth(
            base_flood_map, river_mask_file, subbasins, minimum_flood_depth
        )
        grid = prepared.observation
        probability_file_name = (
            f"prob_exceedance_map_wl_min_{minimum_flood_depth}_strategy.zarr"
        )
        base_row: dict[str, Any] = {
            "region": BASE_RUN_REGION,
            "observation_file": str(base_flood_map),
            "observation_acquisitions": None,
            "acquisition_time": None,
        }

        probability_inits = {
            folder.name
            for folder in probability_maps_folder.iterdir()
            if folder.is_dir() and re.fullmatch(r"\d{8}T\d{6}", folder.name)
        }
        rows: list[dict[str, Any]] = []
        for forecast_init in sorted(set(forecast_maps) | probability_inits):
            forecast_folder = base_run_folder / forecast_init
            forecast_folder.mkdir(parents=True, exist_ok=True)
            forecast_label = f"forecast {datetime.strptime(forecast_init, '%Y%m%dT%H%M%S'):%d %b %Y %H:%M}"

            # Control forecast (member 0)
            control_map = forecast_maps.get(forecast_init, {}).get(CONTROL_MEMBER)
            if control_map is None:
                self.model.logger.warning(
                    f"Base run: no control forecast flood map for forecast {forecast_init}."
                )
            else:
                control_depth = values_on_grid(read_zarr(control_map), grid)
                control_metrics = evaluate_flood_extent(
                    flood_extent=flood_extent_from_mask(
                        np.nan_to_num(control_depth, nan=0.0) >= minimum_flood_depth,
                        prepared,
                    ),
                    prepared=prepared,
                    output_folder=forecast_folder,
                    name=f"{BASE_RUN_REGION}_control_forecast",
                    plot=True,
                    visualization_type="OSM",
                    title=f"Control forecast (member 0) vs base run - {forecast_label}",
                )
                control_simulation_dir = (
                    sfincs_root.parent
                    / f"forecast_{forecast_init}"
                    / f"member_{CONTROL_MEMBER}"
                    / "group_0"
                    / "simulations"
                    / f"forecast_{forecast_init}"
                    / f"member_{CONTROL_MEMBER}"
                    / event_period
                )
                self.model.logger.info(
                    f"Base run, forecast {forecast_init}: control forecast {control_metrics}"
                )
                rows.append(
                    {
                        **base_row,
                        "forecast_init": forecast_init,
                        "member": CONTROL_MEMBER,
                        "member_type": "control",
                        "flood_probability_threshold": None,
                        "simulated_end": read_simulated_end(
                            control_simulation_dir / "sfincs.inp"
                        ),
                        "filename": str(control_map),
                        **control_metrics,
                    }
                )

            # Binary ensemble flood map from the existing flood probability map
            probability_file = (
                probability_maps_folder / forecast_init / probability_file_name
            )
            if not probability_file.exists():
                self.model.logger.warning(
                    f"Base run: no flood probability map {probability_file}; the "
                    f"ensemble of forecast {forecast_init} is not evaluated."
                )
                continue
            probability_dataset = xr.open_zarr(probability_file)
            probability_variable = next(
                name for name in probability_dataset.data_vars if name != "spatial_ref"
            )
            # NaN: no member simulated this cell, so no flood is forecast there
            probability = np.nan_to_num(
                values_on_grid(probability_dataset[probability_variable], grid),
                nan=0.0,
            )
            # the probabilities are k / n, so the smallest positive value gives the
            # number of members
            positive = probability[probability > 0]
            n_members = int(round(1 / float(positive.min()))) if positive.size else None
            probability_metrics = evaluate_flood_extent(
                flood_extent=flood_extent_from_mask(
                    # tolerance for float32 probabilities exactly at the threshold
                    probability >= flood_probability_threshold - 1e-6,
                    prepared,
                ),
                prepared=prepared,
                output_folder=forecast_folder,
                name=f"{BASE_RUN_REGION}_ensemble_probability_{threshold_label}",
                plot=True,
                visualization_type="OSM",
                title=f"Ensemble >= {flood_probability_threshold:.0%} of members vs base run - {forecast_label}",
            )
            plot_flood_probability_map(
                probability=grid.copy(data=probability),
                prepared=prepared,
                flood_probability_threshold=flood_probability_threshold,
                output_folder=forecast_folder,
                name=f"{BASE_RUN_REGION}_ensemble",
                title=f"Flood probability (water depth >= {minimum_flood_depth * 100:g} cm, "
                f"{n_members} members) - {forecast_label}",
            )
            rows.append(
                {
                    **base_row,
                    "forecast_init": forecast_init,
                    "member": "ensemble_probability",
                    "member_type": "ensemble_probability",
                    "n_ensemble_members": n_members,
                    "flood_probability_threshold": flood_probability_threshold,
                    "simulated_end": None,
                    "filename": str(probability_file),
                    **probability_metrics,
                }
            )
            self.model.logger.info(
                f"Base run, forecast {forecast_init}: ensemble >= "
                f"{flood_probability_threshold:.0%} of {n_members} members {probability_metrics}"
            )

        performance_df = pd.DataFrame(rows)
        if performance_df.get("csi_pct", pd.Series(dtype=float)).notna().any():
            create_forecast_performance_plots(
                performance_df,
                f"{BASE_RUN_REGION} - {event_period}",
                base_run_folder,
                title=f"Forecasts evaluated against the base run (observed forcing) - {event_period}",
            )
        performance_csv = base_run_folder / "performance_metrics.csv"
        performance_df.to_csv(performance_csv, index=False)
        self.model.logger.info(
            f"Base run performance metrics saved as: {performance_csv}"
        )
        return rows

    def evaluate_hydrodynamics(
        self,
        run_name: str = "default",
        plot_members: bool = False,
        reference_flood_maps_folder: str
        | None = "/net/sys/pscst201/BETA-IVM-HPC@ada-nodes/rpo100/GEB/models/meuse_improved_routing/base/output/default/flood_maps",
        flood_probability_threshold: float = 0.2,
        reference_simulation_root: str
        | None = "/net/sys/pscst201/BETA-IVM-HPC@ada-nodes/rpo100/GEB/models/meuse_improved_routing/base/simulation_root",
        exclude_built_up: bool = False,
        validation_target: Literal["observations", "base_run", "both"] = "both",
        probability_maps_folder: str
        | None = "/net/sys/pscst201/BETA-IVM-HPC@ada-nodes/rpo100/GEB/output_scripts/Meuse_JCAR_CI_IBF_project/final_probability_maps/wwtp",
        river_mask_file: str
        | None = "/net/sys/pscst201/BETA-IVM-HPC@ada-nodes/rpo100/GEB/output_scripts/Meuse_JCAR_CI_IBF_project/CI_analysis/static/common_river_mask.geoparquet",
        catchment_boundary_file: str
        | None = "/net/sys/pscst201/BETA-IVM-HPC@ada-nodes/rpo100/GEB/output_scripts/Meuse_JCAR_CI_IBF_project/Meuse_catchment_boundary.geoparquet",
        *args: Any,
        **kwargs: Any,
    ) -> dict[str, float]:
        """Evaluate hydrodynamic model performance against flood observations.

        Every flood map of every event is compared with the observation files in
        hazards.floods.observation_files that belong to that event: files with the
        event period in their name (e.g. 'Geul_20210712T000000 - 20210730T000000.zarr'),
        or without any period in their name. Each observation is prepared once (rivers,
        clipping, category areas) and then used for all flood maps, so all flood maps
        are evaluated on exactly the same cells. Rivers and the evaluated subbasins come
        from <simulation_root>/<run_name>/SFINCS/group_0.

        In forecast mode, all forecast members are evaluated. The control forecast
        (member 0) is evaluated and plotted separately; the ensemble consists of the
        other members (1-50). Per forecast initialisation, the ensemble is also
        evaluated as one binary flood map: a cell is flooded when at least
        flood_probability_threshold of the ensemble members flood it. The reference
        run (observed forcing) is evaluated too if its flood map is found; it is shown
        as a baseline in the forecast spread plots.

        All simulations are evaluated with their maximum flood map. Results are stored
        per observed region (the observation filename without the event period), with
        one CSV per event containing all regions, forecasts and members, including the
        end of each simulation (simulated_end) and the acquisition dates/time of the
        observation (if known, for information only).

        Args:
            run_name: Name of the simulation run to evaluate.
            plot_members: If True, a validation plot is made for every ensemble member.
                By default only the forecast spread plots are made, because plotting is
                the slowest part of the evaluation. The reference run, the control
                forecast and the binary ensemble flood map are always plotted. On the
                command line: --plot-members.
            reference_flood_maps_folder: Folder with the flood map of the reference run,
                e.g. the flood_maps folder of a model run without forecasts. If None,
                the flood_maps folder of this run is used. On the command line:
                --reference-flood-maps-folder <folder>.
            flood_probability_threshold: Minimum fraction of the ensemble members
                (members 1-50) that must flood a cell for the binary ensemble flood
                map, between 0 and 1. On the command line:
                --flood-probability-threshold 0.5.
            reference_simulation_root: Simulation root of the reference run, e.g.
                ../base/simulation_root/default, when the reference run is in another
                model folder (reference_flood_maps_folder). Used for the simulated end
                of the reference run and, when evaluating against the base run without
                catchment_boundary_file, for its subbasins. On the command line:
                --reference-simulation-root <folder>.
            exclude_built_up: If True, built-up areas that were not observed as flooded
                (category built-up, e.g. in CEMS observations) are excluded from the
                metrics, because radar satellites can miss flooding between buildings.
                By default they count as dry. On the command line: --exclude-built-up.
            validation_target: What the forecasts are evaluated against (forecast mode
                only):
                - "observations": the observation files (default).
                - "base_run": the maximum flood map of the base run (observed forcing,
                  reference_flood_maps_folder) over the whole catchment. Only the
                  control forecast and the binary ensemble flood map (from the existing
                  probability maps in probability_maps_folder) are evaluated; see
                  _evaluate_against_base_run. Results in <event>/base_run/.
                - "both": both of the above.
                On the command line: --validation-target base_run.
            probability_maps_folder: Folder with the flood probability maps of the
                ensemble per forecast initialisation, as
                <init>/prob_exceedance_map_wl_min_<minimum_flood_depth>_strategy.zarr.
                Needed for validation_target "base_run" or "both". On the command
                line: --probability-maps-folder <folder>.
            river_mask_file: Vector file with the river geometries that were masked
                in the probability maps (e.g. common_river_mask.geoparquet); these
                cells are excluded when evaluating against the base run. Needed for
                validation_target "base_run" or "both". On the command line:
                --river-mask-file <file>.
            catchment_boundary_file: Optional vector file with the outline of the
                catchment, used as the evaluated area when evaluating against the
                base run (instead of the subbasins of the base run). On the command
                line: --catchment-boundary-file <file>.
            *args: Additional positional arguments (ignored).
            **kwargs: Additional keyword arguments (ignored).

        Returns:
            Dictionary with:
                - hit_rate_pct, false_alarm_ratio_pct, csi_pct, flooded_area_km2: mean
                  over the observed regions of the reference run (each region counts
                  equally). In forecast mode without a reference run, the mean over
                  all forecast members.
                - <region>_<metric>: the reference run per observed region.
                - <region>_ensemble_mean_<metric>: in forecast mode, the mean over the
                  ensemble members (1-50) and forecast initialisations per region.
                - <region>_control_<metric>: in forecast mode, the control forecast
                  (member 0), averaged over the forecast initialisations.
                - <region>_ensemble_probability_<metric>: in forecast mode, the binary
                  ensemble flood map, averaged over the forecast initialisations.
                - base_run_control_<metric> and base_run_ensemble_probability_<metric>:
                  with validation_target "base_run" or "both", the evaluation against
                  the base run, averaged over the forecast initialisations. With only
                  "base_run", the overall metrics are those of the binary ensemble
                  flood map against the base run.
            All values are NaN when no flood map could be evaluated.

        Raises:
            FileNotFoundError: If the flood map folder, a flood map or an observation
                file does not exist.
            ValueError: If a flood observation file is not in .zarr format,
                flood_probability_threshold is not between 0 and 1, or the options for
                validation_target are invalid.
        """
        if not 0 < flood_probability_threshold <= 1:
            raise ValueError(
                f"flood_probability_threshold must be between 0 and 1, got {flood_probability_threshold}."
            )
        # e.g. "30pct" in output filenames, so results of different thresholds do not overwrite each other
        threshold_label = f"{flood_probability_threshold * 100:g}pct"
        self.config = self.model.config["hazards"]
        floods_config = self.config["floods"]
        minimum_flood_depth: float = floods_config["minimum_flood_depth"]
        forecasts_used: bool = self.model.config["general"]["forecasts"]["use"]

        if validation_target not in ("observations", "base_run", "both"):
            raise ValueError(
                f"validation_target must be 'observations', 'base_run' or 'both', got {validation_target}."
            )
        validate_observations = validation_target in ("observations", "both")
        validate_base_run = validation_target in ("base_run", "both")
        if validate_base_run:
            if not forecasts_used:
                raise ValueError(
                    "validation_target 'base_run' or 'both' is only possible in forecast mode."
                )
            if probability_maps_folder is None or river_mask_file is None:
                raise ValueError(
                    "validation_target 'base_run' or 'both' needs --probability-maps-folder "
                    "and --river-mask-file."
                )
            for path in (probability_maps_folder, river_mask_file):
                if not Path(path).exists():
                    raise FileNotFoundError(f"{path} does not exist.")
            if (
                catchment_boundary_file is not None
                and not Path(catchment_boundary_file).exists()
            ):
                raise FileNotFoundError(f"{catchment_boundary_file} does not exist.")
            if reference_flood_maps_folder is None:
                self.model.logger.warning(
                    "No --reference-flood-maps-folder given: the base run flood map is "
                    "searched in the flood_maps folder of this run."
                )
        metric_keys = [
            "hit_rate_pct",
            "false_alarm_ratio_pct",
            "csi_pct",
            "flooded_area_km2",
        ]

        eval_hydrodynamics_folder = (
            Path(self.evaluator.output_folder_evaluate) / "hydrodynamics"
        )
        eval_hydrodynamics_folder.mkdir(parents=True, exist_ok=True)

        flood_maps_folder = self.model.output_folder / "flood_maps"
        if not flood_maps_folder.exists():
            raise FileNotFoundError(
                "Flood map folder does not exist in the output directory. Did you run the hydrodynamic model?"
            )
        if (
            reference_flood_maps_folder is not None
            and not Path(reference_flood_maps_folder).exists()
        ):
            raise FileNotFoundError(
                f"Reference flood map folder {reference_flood_maps_folder} does not exist."
            )

        observations_config = (
            floods_config["observation_files"] if validate_observations else []
        )
        observation_files: list[Path] = (
            [Path(observations_config)]
            if isinstance(observations_config, str)
            else [Path(p) for p in observations_config]
        )
        for observation_file in observation_files:
            if not observation_file.exists():
                raise FileNotFoundError(
                    f"Flood observation file {observation_file} is not found. Please check the path in the model.yml."
                )
            if observation_file.suffix != ".zarr":
                raise ValueError(
                    f"Flood observation file {observation_file} is not in the correct format. Please provide a .zarr file."
                )

        # The same rivers and evaluated area for every flood map, so that all
        # flood maps are evaluated on exactly the same cells
        sfincs_root = self._sfincs_root(run_name)
        rivers, subbasins = load_rivers_and_subbasins(sfincs_root)

        # metrics per observed region, for the returned summary
        reference_metrics_per_region: dict[str, list[dict[str, float]]] = {}
        member_metrics_per_region: dict[str, list[dict[str, float]]] = {}
        control_metrics_per_region: dict[str, list[dict[str, float]]] = {}
        probability_metrics_per_region: dict[str, list[dict[str, float]]] = {}

        for event in floods_config["events"]:
            event_period = f"{event['start_time'].strftime('%Y%m%dT%H%M%S')} - {event['end_time'].strftime('%Y%m%dT%H%M%S')}"
            event_name = f"{event_period}_max"
            self.model.logger.info(f"event: {event_name}")

            # only the observations of this event (or without a period in their name)
            event_observation_files = [
                observation_file
                for observation_file in observation_files
                if observation_matches_event(observation_file, event_period)
            ]
            for observation_file in observation_files:
                if observation_file not in event_observation_files:
                    self.model.logger.info(
                        f"{observation_file.name} belongs to another event, not used for {event_period}."
                    )
            if not event_observation_files and validate_observations:
                self.model.logger.warning(
                    f"No observation files for event {event_period}."
                    + ("" if validate_base_run else " Skipping this event.")
                )
                if not validate_base_run:
                    continue

            if forecasts_used:
                event_folder = eval_hydrodynamics_folder / "forecasts" / event_name
            else:
                event_folder = eval_hydrodynamics_folder / event_name
            event_folder.mkdir(parents=True, exist_ok=True)

            reference_map, forecast_maps = collect_flood_maps(
                flood_maps_folder, event_name
            )
            if reference_flood_maps_folder is not None:
                reference_map = Path(reference_flood_maps_folder) / f"{event_name}.zarr"
                if not reference_map.exists():
                    self.model.logger.warning(
                        f"No reference flood map found at {reference_map}."
                    )
                    reference_map = None
            # SFINCS folder of the reference run, for the simulated end (and the
            # subbasins when evaluating against the base run)
            reference_model_root: Path | None = None
            if reference_flood_maps_folder is None:
                reference_model_root = sfincs_root
            elif reference_simulation_root is not None:
                reference_model_root = (
                    Path(reference_simulation_root) / "SFINCS" / "group_0"
                )
            reference_simulation_dir = (
                reference_model_root / "simulations" / event_period
                if reference_model_root is not None
                else None
            )
            reference_simulated_end = (
                read_simulated_end(reference_simulation_dir / "sfincs.inp")
                if reference_simulation_dir is not None
                else None
            )

            if forecasts_used:
                if not forecast_maps:
                    raise FileNotFoundError(
                        f"No forecast flood maps found for event {event_name} in "
                        f"{flood_maps_folder}/forecast_*/member_*/. Did you run the forecasts?"
                    )
                self.model.logger.info(
                    f"Found {sum(len(members) for members in forecast_maps.values())} "
                    f"forecast flood maps in {len(forecast_maps)} forecast initialisations "
                    f"for event {event_name}, reference run: "
                    f"{reference_map if reference_map is not None else 'not found'}"
                )
            elif reference_map is None:
                raise FileNotFoundError(
                    f"No flood map found for event {event_name} at "
                    f"{flood_maps_folder / f'{event_name}.zarr'}. Did you run the hydrodynamic model?"
                )

            # Forecasts against the base run (observed forcing), over the whole catchment
            if validate_base_run:
                if reference_map is None:
                    raise FileNotFoundError(
                        f"No base run flood map found for event {event_name}; set "
                        "--reference-flood-maps-folder to the flood_maps folder of the base run."
                    )
                # the evaluated area of the base run, if its SFINCS folder is known
                # the evaluated area: the catchment boundary if given, otherwise the
                # subbasins of the base run (if its SFINCS folder is known)
                if catchment_boundary_file is not None:
                    catchment = gpd.read_parquet(catchment_boundary_file).to_crs(
                        "EPSG:4326"
                    )
                    base_run_subbasins = gpd.GeoDataFrame(
                        geometry=[catchment.union_all()], crs=catchment.crs
                    )
                    self.model.logger.info(
                        f"Base run evaluated within the catchment boundary {catchment_boundary_file}."
                    )
                elif reference_model_root is not None:
                    base_run_subbasins = load_rivers_and_subbasins(
                        reference_model_root
                    )[1]
                else:
                    base_run_subbasins = subbasins
                assert probability_maps_folder is not None
                assert river_mask_file is not None
                for row in self._evaluate_against_base_run(
                    event_period=event_period,
                    event_folder=event_folder,
                    base_flood_map=reference_map,
                    forecast_maps=forecast_maps,
                    subbasins=base_run_subbasins,
                    sfincs_root=sfincs_root,
                    probability_maps_folder=Path(probability_maps_folder),
                    river_mask_file=Path(river_mask_file),
                    minimum_flood_depth=minimum_flood_depth,
                    flood_probability_threshold=flood_probability_threshold,
                    threshold_label=threshold_label,
                ):
                    if pd.isna(row.get("csi_pct")):
                        continue
                    metrics_per_region = (
                        control_metrics_per_region
                        if row["member_type"] == "control"
                        else probability_metrics_per_region
                    )
                    metrics_per_region.setdefault(BASE_RUN_REGION, []).append(
                        {metric: row[metric] for metric in metric_keys}
                    )

            # All results of this event (all regions, forecasts and members), written
            # to one CSV after all observation files are evaluated
            event_performance_rows: list[dict[str, Any]] = []

            for observation_file in event_observation_files:
                # Results are stored per observed region, so that observation files
                # do not overwrite each other's results
                region = observation_region_name(observation_file)
                region_folder = event_folder / region
                region_folder.mkdir(parents=True, exist_ok=True)

                observation = read_zarr(observation_file)
                # acquisition dates/time of the observation, if stored in the file
                # (only for information in the CSV)
                observation_acquisitions = str(
                    observation.attrs.get("acquisitions", "")
                )
                acquisition_time_text: str | None = observation.attrs.get(
                    "acquisition_time"
                )
                prepared = prepare_observation(
                    observation=observation,
                    name=region,
                    rivers=rivers,
                    subbasins=subbasins,
                    clip_file=self._clip_file_for_observation(observation_file),
                    exclude_built_up=exclude_built_up,
                )
                if prepared is None:
                    self.model.logger.warning(
                        f"Observation {observation_file.name} does not overlap the evaluated area. Skipping."
                    )
                    continue

                base_row: dict[str, Any] = {
                    "region": region,
                    "observation_file": observation_file.name,
                    "observation_acquisitions": observation_acquisitions,
                    "acquisition_time": acquisition_time_text,
                }

                # Reference run (observed forcing): the only flood map without
                # forecasts, and the baseline for the forecasts
                reference_metrics: dict[str, float] | None = None
                if reference_map is not None:
                    reference_folder = (
                        region_folder / "reference" if forecasts_used else region_folder
                    )
                    reference_folder.mkdir(parents=True, exist_ok=True)
                    reference_metrics = evaluate_flood_extent(
                        flood_extent=simulated_flood_extent(
                            reference_map, prepared, minimum_flood_depth
                        ),
                        prepared=prepared,
                        output_folder=reference_folder,
                        name=region,
                        plot=True,
                        visualization_type="OSM",
                        title=f"{region} - reference run (observed forcing) - maximum flood"
                        if forecasts_used
                        else f"{region} - {event_period} - maximum flood",
                    )
                    self.model.logger.info(
                        f"{region}: reference run {reference_metrics}"
                    )
                    reference_metrics_per_region.setdefault(region, []).append(
                        reference_metrics
                    )
                    event_performance_rows.append(
                        {
                            **base_row,
                            "forecast_init": "reference" if forecasts_used else None,
                            "member": None,
                            "member_type": "reference",
                            "flood_probability_threshold": None,
                            "simulated_end": reference_simulated_end,
                            "filename": str(reference_map),
                            **reference_metrics,
                        }
                    )

                if not forecasts_used:
                    continue

                region_rows: list[dict[str, Any]] = []
                for forecast_init, members in forecast_maps.items():
                    forecast_folder = region_folder / forecast_init
                    forecast_folder.mkdir(parents=True, exist_ok=True)
                    # e.g. "forecast 11 Jul 2021 00:00", used in the plot titles
                    forecast_label = f"forecast {datetime.strptime(forecast_init, '%Y%m%dT%H%M%S'):%d %b %Y %H:%M}"
                    # number of ensemble members (not the control) flooding each cell
                    flooded_member_count = xr.zeros_like(
                        prepared.observation, dtype=np.int32
                    )
                    n_ensemble_members = 0
                    for member, flood_map_path in members.items():
                        is_control = member == CONTROL_MEMBER
                        member_model_root = (
                            sfincs_root.parent
                            / f"forecast_{forecast_init}"
                            / f"member_{member}"
                            / "group_0"
                        )
                        member_simulation_dir = (
                            member_model_root
                            / "simulations"
                            / f"forecast_{forecast_init}"
                            / f"member_{member}"
                            / event_period
                        )
                        member_row: dict[str, Any] = {
                            **base_row,
                            "forecast_init": forecast_init,
                            "member": member,
                            "member_type": "control" if is_control else "ensemble",
                            "flood_probability_threshold": None,
                            # end of this member's SFINCS simulation; it can be
                            # earlier than the event end when the forecast
                            # horizon is shorter
                            "simulated_end": read_simulated_end(
                                member_simulation_dir / "sfincs.inp"
                            ),
                            "filename": flood_map_path.name,
                        }
                        flood_extent = simulated_flood_extent(
                            flood_map_path, prepared, minimum_flood_depth
                        )
                        metrics = evaluate_flood_extent(
                            flood_extent=flood_extent,
                            prepared=prepared,
                            output_folder=forecast_folder,
                            # every member gets its own JSON (and plot); the
                            # control forecast is always plotted
                            name=f"{region}_control_forecast"
                            if is_control
                            else f"{region}_member_{member}",
                            plot=plot_members or is_control,
                            visualization_type="OSM",
                            title=f"{region} - control forecast (member 0) - {forecast_label}"
                            if is_control
                            else f"{region} - member {member} - {forecast_label}",
                        )
                        if is_control:
                            control_metrics_per_region.setdefault(region, []).append(
                                metrics
                            )
                        else:
                            flooded_member_count += (flood_extent == 1).astype(np.int32)
                            n_ensemble_members += 1
                            member_metrics_per_region.setdefault(region, []).append(
                                metrics
                            )
                        region_rows.append({**member_row, **metrics})

                    # the ensemble (members 1-50) as one binary flood map: flooded
                    # where at least the threshold fraction of the members floods
                    if n_ensemble_members > 0:
                        probability_metrics = evaluate_flood_extent(
                            flood_extent=ensemble_flood_extent(
                                flooded_member_count,
                                n_ensemble_members,
                                flood_probability_threshold,
                                prepared,
                            ),
                            prepared=prepared,
                            output_folder=forecast_folder,
                            name=f"{region}_ensemble_probability_{threshold_label}",
                            plot=True,
                            visualization_type="OSM",
                            title=f"{region} - ensemble >= {flood_probability_threshold:.0%} "
                            f"of {n_ensemble_members} members - {forecast_label}",
                        )
                        probability_metrics_per_region.setdefault(region, []).append(
                            probability_metrics
                        )
                        region_rows.append(
                            {
                                **base_row,
                                "forecast_init": forecast_init,
                                "member": "ensemble_probability",
                                "member_type": "ensemble_probability",
                                "n_ensemble_members": n_ensemble_members,
                                "flood_probability_threshold": flood_probability_threshold,
                                "simulated_end": None,
                                "filename": None,
                                **probability_metrics,
                            }
                        )
                    self.model.logger.info(
                        f"{region}: evaluated forecast {forecast_init}: "
                        f"{n_ensemble_members} ensemble members, control: "
                        f"{'yes' if CONTROL_MEMBER in members else 'no'}"
                    )

                # Forecast performance plot and spread summary of this observed region
                region_df = pd.DataFrame(region_rows)
                if region_df.get("csi_pct", pd.Series(dtype=float)).notna().any():
                    create_forecast_performance_plots(
                        region_df,
                        f"{region} - {event_name}",
                        region_folder,
                        reference_metrics=reference_metrics,
                    )
                    summarise_forecast_spread(region_df).to_csv(
                        region_folder / "forecast_spread_summary.csv", index=False
                    )
                else:
                    self.model.logger.warning(
                        f"{region}: no forecast member could be evaluated."
                    )
                event_performance_rows.extend(region_rows)

            # One table with the results of all regions, forecasts and members of this event
            if event_performance_rows:
                performance_csv = event_folder / "performance_metrics.csv"
                pd.DataFrame(event_performance_rows).to_csv(
                    performance_csv, index=False
                )
                self.model.logger.info(
                    f"Performance metrics saved as: {performance_csv}"
                )

        # Summary: the reference run per region and averaged over the regions (each
        # region counts equally), and in forecast mode the ensemble mean per region
        summary: dict[str, float] = {}

        if reference_metrics_per_region:
            overall_source = {
                region: pd.DataFrame(metrics)[metric_keys].mean()
                for region, metrics in reference_metrics_per_region.items()
            }
        elif member_metrics_per_region:
            self.model.logger.warning(
                "No reference run evaluated; the overall metrics are the mean over all forecast members."
            )
            overall_source = {
                region: pd.DataFrame(metrics)[metric_keys].mean()
                for region, metrics in member_metrics_per_region.items()
            }
        elif BASE_RUN_REGION in probability_metrics_per_region:
            self.model.logger.info(
                "Only evaluated against the base run; the overall metrics are those of "
                "the binary ensemble flood map, averaged over the forecast initialisations."
            )
            overall_source = {
                BASE_RUN_REGION: pd.DataFrame(
                    probability_metrics_per_region[BASE_RUN_REGION]
                )[metric_keys].mean()
            }
        else:
            self.model.logger.warning("No performance metrics available.")
            return {metric: np.nan for metric in metric_keys}

        overall = pd.DataFrame(overall_source).T.mean()
        summary.update({metric: float(overall[metric]) for metric in metric_keys})
        for region, metrics in reference_metrics_per_region.items():
            region_mean = pd.DataFrame(metrics)[metric_keys].mean()
            summary.update(
                {
                    f"{region}_{metric}": float(region_mean[metric])
                    for metric in metric_keys
                }
            )
        for prefix, metrics_per_region in (
            ("ensemble_mean", member_metrics_per_region),
            ("control", control_metrics_per_region),
            ("ensemble_probability", probability_metrics_per_region),
        ):
            for region, metrics in metrics_per_region.items():
                region_mean = pd.DataFrame(metrics)[metric_keys].mean()
                summary.update(
                    {
                        f"{region}_{prefix}_{metric}": float(region_mean[metric])
                        for metric in metric_keys
                    }
                )
        return summary
