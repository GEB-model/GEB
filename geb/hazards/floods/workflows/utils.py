"""Utility functions for flood hazard workflows."""

import logging
import os
import shutil
import subprocess
import warnings
from datetime import datetime
from os.path import isfile, join
from pathlib import Path
from typing import Any, Literal, cast

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import xarray as xr
from hydromt_sfincs import SfincsModel
from hydromt_sfincs.components.config.config_variables import SfincsConfigVariables
from matplotlib.colors import LinearSegmentedColormap
from pyproj import CRS
from rioxarray.merge import merge_arrays
from shapely import line_locate_point
from shapely.geometry import GeometryCollection, LineString, MultiPoint, Point
from shapely.geometry.base import BaseGeometry

from geb.geb_types import ArrayFloat32, ArrayInt64
from geb.hazards.floods.workflows.downscaling import downscale_flood_depth
from geb.workflows.io import read_geom, read_zarr, write_zarr

# Flood depth color scheme (shallow light blue -> deep dark red), also used for
# the flood animation in `geb evaluate hydrodynamics.animate_flood`.
FLOOD_DEPTH_COLORS: list[str] = [
    "#87CEFA",
    "#00BFFF",
    "#1E90FF",
    "#0000FF",
    "#FFD700",
    "#FF8C00",
    "#FF0000",
    "#8B0000",
]


def export_rivers(
    model_root: Path, rivers: gpd.GeoDataFrame, postfix: str = ""
) -> None:
    """Export river segments to a GeoParquet file.

    Args:
        model_root: The root path of the model directory.
        rivers: The GeoDataFrame containing the river segments.
        postfix: A postfix to add to the filename. Defaults to "".
    """
    rivers.to_parquet(model_root / f"rivers{postfix}.geoparquet")


def import_rivers(model_root: Path, postfix: str = "") -> gpd.GeoDataFrame:
    """Import river segments from a GeoParquet file.

    Args:
        model_root: The root path of the model directory.
        postfix: A postfix to add to the filename. Defaults to "".

    Returns:
        A GeoDataFrame containing the river segments.
    """
    return read_geom(model_root / f"rivers{postfix}.geoparquet")


# No statistics and figure are made of flood maps with more pixels than this.
LARGE_FLOOD_MAP_PIXELS: int = 1_000_000_000


def read_flood_depth(
    model_root: Path,
    simulation_root: Path,
    method: str,
    minimum_flood_depth: float,
    logger: logging.Logger,
    end_time: datetime | None = None,
    mask: xr.DataArray | None = None,
    output_path: Path | None = None,
) -> xr.DataArray:
    """Read the maximum flood depth from the SFINCS model results.

    If SFINCS was run with subgrid, the flood depth is downscaled to subgrid resolution
    (see `geb.hazards.floods.workflows.downscaling.downscale_flood_depth`). The flood
    depth is always written to a zarr file and returned lazily from it.

    Notes:
        If SFINCS was run as a fluvial model, a minimum flood depth of 0.15 m is applied.
        If SFINCS was run as a pluvial/coastal model, a minimum flood depth of 0.05 m is applied.
        There are some fundamental issues with the current generation of subgrid maps,
            especially in steep terrain, see conclusion here: https://doi.org/10.5194/gmd-18-843-2025
            Here, we use bilinear interpolation as a goodish solution. However, we keep our
            eyes out for better solutions.

    Args:
        model_root: The root path of the SFINCS model directory. This should contain the subgrid directory with the depth file.
        simulation_root: The root path of the SFINCS simulation directory. This should contain the simulation results files.
        minimum_flood_depth: The minimum flood depth to apply during downscaling (in meters).
        method: The method to use for calculating flood depth. Options are 'max' for maximum flood depth
            and 'final' for flood depth at the final time step.
        logger: Logger for progress messages.
        end_time: The end time of the simulation. Required when method is 'final'.
        mask: Optional xarray DataArray mask to apply to the flood depth. Defaults to None.
        output_path: Zarr file to write the flood depth to. Defaults to None: the
            flood depth is then written to `flood_depth_{method}.zarr` in the
            simulation folder.

    Returns:
        The flood depth (m), read lazily from the zarr file.

    Raises:
        ValueError: If an unknown method is provided, or if method is 'final' and no end_time is given.
        KeyError: If the specified end_time is not in the results time dimension.
    """
    if method == "final" and end_time is None:
        raise ValueError("end_time is required when method is 'final'.")

    # Read SFINCS model, config and results
    model: SfincsModel = SfincsModel(
        str(simulation_root),
        mode="r",
    )
    model.config.read()

    flood_depth_path: Path = (
        output_path
        if output_path is not None
        else simulation_root / f"flood_depth_{method}.zarr"
    )

    # to detect whether SFINCS was run with subgrid
    if model.config.data.sbgfile is not None:
        if method == "max":
            # get maximum water surface elevation (with respect to sea level)
            water_surface_elevation = model.output.data["zsmax"].max(dim="timemax")
            assert isinstance(water_surface_elevation, xr.DataArray)
        elif method == "final":
            # get water surface elevation at the final time step (with respect to sea level)
            all_water_surface_elevation = model.output.data["zs"]
            assert isinstance(all_water_surface_elevation, xr.DataArray)
            try:
                water_surface_elevation: xr.DataArray = all_water_surface_elevation.sel(
                    time=end_time
                )
            except KeyError:
                raise KeyError(
                    f"The specified end_time {end_time} is not in the results time dimension. \
                    Consider whether the reporting interval of SFINCS is expected \
                    to include the end_time."
                )
            assert isinstance(water_surface_elevation, xr.DataArray)
        else:
            raise ValueError(f"Unknown method: {method}")

        if mask is not None:
            mask = mask.compute()
            water_surface_elevation = water_surface_elevation.compute()
            water_surface_elevation = water_surface_elevation.where(mask, np.nan)
        downscale_flood_depth(
            water_level=water_surface_elevation.rio.write_crs(model.crs),
            subgrid_elevation_path=model_root / "subgrid" / "dep_subgrid.tif",
            minimum_flood_depth=minimum_flood_depth,
            output_path=flood_depth_path,
            logger=logger,
        )
        flood_depth_m: xr.DataArray = read_zarr(flood_depth_path)

    else:
        if method == "max":
            flood_depth_m: xr.Dataset | xr.DataArray = model.output.data["hmax"].max(
                dim="timemax"
            )
            assert isinstance(flood_depth_m, xr.DataArray)
        elif method == "final":
            flood_depth_m_all_steps = model.output.data["h"]
            assert isinstance(flood_depth_m_all_steps, xr.DataArray)
            try:
                flood_depth_m: xr.DataArray = flood_depth_m_all_steps.sel(time=end_time)
            except KeyError:
                raise KeyError(
                    f"The specified end_time {end_time} is not in the results time dimension. \
                    Consider whether the reporting interval of SFINCS is expected \
                    to include the end_time."
                )

        else:
            raise ValueError(f"Unknown method: {method}")

        flood_depth_m: xr.DataArray = xr.where(
            flood_depth_m >= minimum_flood_depth, flood_depth_m, np.nan, keep_attrs=True
        )
        if mask is not None:
            flood_depth_m = flood_depth_m.where(mask.values, np.nan)

        flood_depth_m.attrs["_FillValue"] = np.nan
        flood_depth_m = write_zarr(
            flood_depth_m, flood_depth_path, crs=flood_depth_m.rio.crs
        )

    if flood_depth_m.size > LARGE_FLOOD_MAP_PIXELS:
        # too large for the statistics and the figure below
        return flood_depth_m

    print(
        f"Maximum flood depth: {float(flood_depth_m.max().values):.2f} m, "
        f"Mean flood depth: {float(flood_depth_m.mean().values):.2f} m"
    )
    # Create basemap plot
    fig, ax = model.plot_basemap(
        fn_out=None,  # ty: ignore[invalid-argument-type]
        variable="",  # No variable to plot, only basemap
        plot_geoms=False,
        zoomlevel=12,
        figsize=(11, 7),  # ty: ignore[invalid-argument-type]
    )

    flood_cmap = LinearSegmentedColormap.from_list("flood_depth", FLOOD_DEPTH_COLORS)

    # Plot flood depth with colorbar
    cbar_kwargs: dict[str, float | tuple[int, int]] = {"shrink": 0.6, "anchor": (0, 0)}
    flood_depth_m.plot(
        x="x",
        y="y",
        ax=ax,
        vmin=0,
        vmax=float(flood_depth_m.max().values),
        cmap=flood_cmap,
        cbar_kwargs=cbar_kwargs,
    )  # ty:ignore[missing-argument]

    ax.set_title("Maximum Water Depth over all time steps")

    plt.savefig(
        model_root / "flood_depth_all_time_steps.png", dpi=300, bbox_inches="tight"
    )
    plt.close(fig)
    return flood_depth_m


def to_sfincs_datetime(dt: datetime) -> str:
    """Convert a datetime object to a string in the format required by SFINCS.

    Args:
        dt: datetime object to convert.

    Returns:
        String representation of the datetime in the format "YYYYMMDD HHMMSS".
    """
    return dt.strftime("%Y%m%d %H%M%S")


def make_relative_paths(
    config: SfincsConfigVariables,
    model_root: Path,
    new_root: Path,
) -> dict[str, Any]:
    """Return dict with paths to the new model new root.

    Always use POSIX format for paths, to ensure compatibility with Docker.

    Args:
        config: The configuration dictionary with paths to make relative.
        model_root: The original model root directory.
        new_root: The new model root directory.

    Returns:
        A dictionary with the updated paths relative to the new model root directory.

    Raises:
        ValueError: If model_root and new_root are on different drives.
    """
    if os.path.splitdrive(model_root)[0] != os.path.splitdrive(new_root)[0]:
        raise ValueError("model_root and new_root must be on the same drive")
    # model_root does not have to be a parent of new_root, so the path is
    # computed directly from the new root to the model root. Symlinks are resolved
    # so the relative path is valid for the real directory layout.
    relpath = Path(os.path.relpath(model_root.resolve(), new_root.resolve()))

    config_kwargs: dict[str, str] = dict()
    for key, value in config:
        if (
            isinstance(value, str)
            and isfile(join(model_root, value))
            and not isfile((join(new_root, value)))
        ):
            # Ensure paths are consistent across platforms
            path = Path(relpath) / Path(value)  # Ensure both are Path objects
            config_kwargs[key] = (
                path.as_posix()
            )  # Always use POSIX format for Docker compatibility

    return config_kwargs


def run_sfincs_subprocess(
    working_directory: Path, cmd: list[str], log_file: Path
) -> int:
    """Runs SFINCS model in a subprocess.

    Args:
        working_directory: The working directory for the subprocess.
        cmd: The command to run as a list of strings.
        log_file: The file to write the log output to.

    Returns:
        The return code of the subprocess.

    """
    print(f"Running SFINCS with: {cmd}")
    with open(file=log_file, mode="w") as log:
        with subprocess.Popen(
            args=cmd,
            cwd=working_directory,
            stdout=subprocess.PIPE,
            stderr=subprocess.PIPE,
            text=True,
        ) as process:
            stdout = process.stdout
            stderr = process.stderr
            assert stdout is not None
            assert stderr is not None

            # Continuously read lines from stdout and stderr
            for line in iter(lambda: stdout.readline() or stderr.readline(), ""):
                print(line.rstrip())
                log.write(line)
                log.flush()

            process.wait()

    return process.returncode


def get_start_point(geom: LineString) -> Point:
    """Extract the start point from a LineString geometry.

    Args:
        geom: LineString geometry.

    Returns:
        The start point as a Shapely Point object.
    """
    return Point(geom.coords[0])


def get_end_point(geom: LineString) -> Point:
    """Extract the end point from a LineString geometry.

    Args:
        geom: LineString geometry.

    Returns:
        The end point as a Shapely Point object.
    """
    return Point(geom.coords[-1])


def create_hourly_hydrograph(
    peak_discharge: float,
    rising_limb_hours: int,
    recession_limb_hours: int,
) -> pd.DataFrame:
    """Create a triangular hydrograph time series.

    Args:
        peak_discharge: The peak discharge of the hydrograph.
        rising_limb_hours: The duration of the rising limb in hours.
        recession_limb_hours: The duration of the recession limb in hours.

    Returns:
        A pandas DataFrame with the time series of the hydrograph.
    """
    total_duration_hours: int | float = rising_limb_hours + recession_limb_hours
    # Create a time array with hourly intervals
    time_hours: ArrayInt64 = np.arange(0, total_duration_hours + 1)
    # Create discharge array for triangular shape
    discharge: ArrayFloat32 = np.zeros_like(time_hours, dtype=np.float32)
    # Rising limb: linear increase to peak
    discharge[: rising_limb_hours + 1] = np.linspace(
        0, peak_discharge, rising_limb_hours + 1
    )
    # Recession limb: linear decrease from peak
    discharge[rising_limb_hours:] = np.linspace(
        peak_discharge, 0, recession_limb_hours + 1
    )
    # Create a pandas DataFrame for the time series
    time_index: pd.DatetimeIndex = pd.date_range(
        start="2024-01-01 00:00", periods=len(time_hours), freq="h"
    )
    hydrograph_df: pd.DataFrame = pd.DataFrame(
        {"time": time_index, "discharge": discharge}
    )
    hydrograph_df = hydrograph_df.set_index("time")
    return hydrograph_df


def create_hydrograph_from_discharge_shape(
    discharge_series: pd.Series,
    peak_discharge: float,
    anchor_discharge: float,
    window_hours: int = 84,
    tolerance: float = 0.1,
    min_events: int = 3,
    output_path: Path | None = None,
    river_idx: int | None = None,
    return_period: int | float | None = None,
) -> pd.DataFrame:
    """Create a hydrograph by extracting the mean shape from historical discharge events.

    Finds historical events where discharge is within ``tolerance`` of
    ``anchor_discharge``, extracts windows of ±``window_hours`` around each
    peak, averages them to obtain a normalised mean shape, then scales the
    shape so that its peak equals ``peak_discharge``.

    For the ``direct`` shape method ``anchor_discharge`` equals
    ``peak_discharge``.  For the ``anchor`` method ``anchor_discharge`` is
    the 2-year return period discharge (Q_2), which typically has enough
    historical occurrences to build a reliable mean shape even when the
    target return period is rare.

    Args:
        discharge_series: Hourly discharge time series for the river reach.
        peak_discharge: Target peak discharge (Q_RP from GPD-POT).
        anchor_discharge: Discharge value used to identify reference events.
        window_hours: Number of hours extracted before AND after the peak (total window = 2 × window_hours + 1). Default 84 (3.5 days either side → 7 days total).
        tolerance: Fractional tolerance around anchor_discharge. Default 0.1 (±10%).
        min_events: Minimum number of events required to build the shape. Default 3.
        output_path: Directory to save diagnostic figures. If None no figure is saved.
        river_idx: River index used in the figure title and filename.
        return_period: Return period used in the figure title and filename.

    Returns:
        pd.DataFrame with a DatetimeIndex and a ``discharge`` column.

    Raises:
        ValueError: If fewer than ``min_events`` events are found near
            ``anchor_discharge``.
    """
    lower = anchor_discharge * (1 - tolerance)
    upper = anchor_discharge * (1 + tolerance)

    # Find events where discharge rises above `lower`, then keep only those
    # whose TRUE event peak falls within [lower, upper].  Using `lower` (not
    # `upper`) as the entry threshold ensures we capture the full event even
    # when discharge briefly exceeds `upper` mid-event; the tolerance filter
    # on the peak value is what guarantees that every accepted event peak —
    # and therefore every extracted window peak — lies inside the yellow band.
    above_lower_mask = discharge_series >= lower

    peak_times: list[pd.Timestamp] = []
    in_event = False
    event_start: pd.Timestamp | None = None

    for time, above in above_lower_mask.items():
        if above and not in_event:
            in_event = True
            event_start = cast(pd.Timestamp, time)
        elif not above and in_event:
            in_event = False
            event_slice = discharge_series[event_start:time]
            peak_val = float(event_slice.max())
            if lower <= peak_val <= upper:
                peak_times.append(event_slice.idxmax())

    if in_event and event_start is not None:
        event_slice = discharge_series[event_start:]
        peak_val = float(event_slice.max())
        if lower <= peak_val <= upper:
            peak_times.append(event_slice.idxmax())

    # Extract fixed-length windows around each peak
    windows: list[npt.NDArray[np.float64]] = []
    for peak_time in peak_times:
        start = peak_time - pd.Timedelta(hours=window_hours)
        end = peak_time + pd.Timedelta(hours=window_hours)
        window = discharge_series[start:end]
        if len(window) == 2 * window_hours + 1:
            windows.append(window.values)

    if len(windows) < min_events:
        raise ValueError(
            f"Only {len(windows)} event(s) found near discharge "
            f"{anchor_discharge:.2f} m³/s (±{tolerance * 100:.0f}%) for river "
            f"{river_idx}, return period {return_period}. "
            f"Need at least {min_events}. "
            f"Consider using 'triangular' shape or the 'anchor' method with a lower anchor RP."
        )

    mean_shape_at_anchor = np.nanmean(windows, axis=0)

    # Scale so peak equals peak_discharge
    peak_of_mean = float(mean_shape_at_anchor.max())
    scaled_shape = (
        (mean_shape_at_anchor * (peak_discharge / peak_of_mean)).astype(np.float32)
        if peak_of_mean > 0
        else mean_shape_at_anchor.astype(np.float32)
    )

    n_steps = 2 * window_hours + 1
    time_index = pd.date_range(start="2024-01-01 00:00", periods=n_steps, freq="h")
    hydrograph_df = pd.DataFrame({"discharge": scaled_shape}, index=time_index)
    hydrograph_df.index.name = "time"

    if output_path is not None:
        output_path.mkdir(parents=True, exist_ok=True)
        time_axis = np.arange(-window_hours, window_hours + 1)

        fig, ax = plt.subplots(figsize=(12, 7))

        for w in windows:
            ax.plot(time_axis, w, color="gray", alpha=0.3)

        ax.plot(
            time_axis,
            mean_shape_at_anchor,
            color="blue",
            linewidth=2,
            linestyle="--",
            label=f"Mean shape at anchor ({anchor_discharge:.1f} m³/s)",
        )
        ax.plot(
            time_axis,
            scaled_shape,
            color="purple",
            linewidth=2,
            label=f"Scaled hydrograph (RP={return_period}, {peak_discharge:.1f} m³/s)",
        )
        ax.axhline(
            anchor_discharge,
            color="green",
            linestyle="--",
            alpha=0.7,
            label=f"Anchor discharge ({anchor_discharge:.1f} m³/s)",
        )
        ax.fill_between(
            time_axis,
            lower,
            upper,
            color="yellow",
            alpha=0.2,
            label=f"±{tolerance * 100:.0f}% anchor range",
        )
        ax.axhline(
            peak_discharge,
            color="red",
            linestyle="--",
            label=f"Q_RP={return_period} ({peak_discharge:.1f} m³/s)",
        )
        ax.axvline(0, color="black", linestyle=":", label="Peak hour")

        ax.set_title(
            f"Hydrograph shape — River {river_idx}, RP={return_period} "
            f"({len(windows)} events)"
        )
        ax.set_xlabel("Hours relative to peak")
        ax.set_ylabel("Discharge (m³/s)")
        ax.legend(loc="best")
        ax.grid(True)

        fig.savefig(
            output_path / f"river_{river_idx}_rp_{return_period}_shape.png",
            dpi=150,
            bbox_inches="tight",
        )
        plt.close(fig)

    return hydrograph_df


def check_docker_running() -> bool | None:
    """Check if Docker is installed and running.

    Returns:
        True if Docker is installed and running, False otherwise.

    """
    try:
        subprocess.run(
            ["docker", "info"],
            check=True,
            capture_output=True,
        )
        return True
    except subprocess.CalledProcessError, FileNotFoundError:
        print("Docker not installed properly or not running properly.")
        return False


DEFAULT_SFINCS_BINARY: Path = Path("/scistor/ivm/GEB/sfincs/bin/sfincs")
DEFAULT_SFINCS_BINARY_GPU: Path = Path("/scistor/ivm/GEB/sfincs/bin/sfincs-gpu")
SFINCS_RUNTIMES: tuple[str, ...] = ("native", "apptainer", "docker")


def detect_gpu() -> bool:
    """Detect whether an NVIDIA GPU is available to the current process.

    The presence of a GPU is checked using `nvidia-smi`. Inside a SLURM job, the GPU
    must additionally be allocated to the job (CUDA_VISIBLE_DEVICES is set), because on
    clusters a GPU may be physically present but not available for use.

    Returns:
        True if a usable GPU was detected, False otherwise.
    """
    if shutil.which(cmd="nvidia-smi") is None:
        return False

    result: subprocess.CompletedProcess[bytes] = subprocess.run(
        args=["nvidia-smi"], capture_output=True
    )
    if result.returncode != 0:
        return False

    if "SLURM_JOB_ID" in os.environ:
        gpu_ids: str | None = os.getenv(key="CUDA_VISIBLE_DEVICES")
        return gpu_ids is not None and len(gpu_ids) > 0
    return True


# Lines that SFINCS writes to stdout (and thus to sfincs.log) at the very end of a run.
SFINCS_FINISHED_LOG_LINES: tuple[str, ...] = (
    "Simulation finished",
    "Closing off SFINCS",
)


def is_sfincs_simulation_finished(simulation_root: Path) -> bool:
    """Check whether a SFINCS simulation in a folder ran until the end.

    A simulation is considered finished when its map output file exists and its
    log file contains the lines that SFINCS writes at the end of a run. A simulation
    that was interrupted (e.g., because a job hit its time limit) does not have
    these lines in its log.

    Args:
        simulation_root: Path to the simulation folder.

    Returns:
        True if the simulation finished, False otherwise.
    """
    map_file: Path = simulation_root / "sfincs_map.nc"
    log_file: Path = simulation_root / "sfincs.log"
    if not map_file.is_file() or not log_file.is_file():
        return False
    log: str = log_file.read_text(errors="replace")
    return all(line in log for line in SFINCS_FINISHED_LOG_LINES)


def run_sfincs_simulation(
    model_root: Path,
    simulation_root: Path,
    gpu: bool | str = "auto",
    runtime: str | None = None,
) -> int:
    """Run SFINCS simulation using a native binary (default), Apptainer or Docker.

    Notes:
        The runtime can be set with the `runtime` argument or, if that is None, with
        the `SFINCS_RUNTIME` environment variable. It defaults to `native`.

        For the native runtime, the binaries are located at
        `/scistor/ivm/GEB/sfincs/bin/sfincs` (CPU) and
        `/scistor/ivm/GEB/sfincs/bin/sfincs-gpu` (GPU). These can be overridden with
        the `SFINCS_BINARY` and `SFINCS_BINARY_GPU` environment variables.

        For the apptainer and docker runtimes, the container images are taken from the
        `SFINCS_CONTAINER` and `SFINCS_CONTAINER_GPU` environment variables.

    Args:
        model_root: Path to the model root directory.
        simulation_root: Path to the simulation root directory.
            Some paths in the configuration will be made relative to this path.
            The simulation directory does not have to be a subdirectory of the model root
            directory, but both must share a common parent directory.
        gpu: Whether to use GPU support. Can be True, False, or 'auto'. In auto mode,
            the presence of an NVIDIA GPU is checked using `nvidia-smi`. Defaults to auto.
        runtime: How to run SFINCS: 'native', 'apptainer' or 'docker'. If None, the
            `SFINCS_RUNTIME` environment variable is used, falling back to 'native'.

    Raises:
        ValueError: If gpu is not True, False, or 'auto', or if runtime is not valid.
        FileNotFoundError: If the native SFINCS binary does not exist.
        RuntimeError: If there is an error running the SFINCS simulation, or if a
            required environment variable is not set.

    Returns:
        The return code of the SFINCS simulation subprocess.
    """
    if gpu not in [True, False, "auto"]:
        raise ValueError("gpu must be True, False, or 'auto'")

    if runtime is None:
        runtime = os.getenv(key="SFINCS_RUNTIME", default="native")
    runtime = runtime.lower()
    if runtime not in SFINCS_RUNTIMES:
        raise ValueError(f"runtime must be one of {SFINCS_RUNTIMES}, got '{runtime}'")

    if gpu == "auto":
        gpu = detect_gpu()
        if gpu:
            print("GPU detected, running SFINCS with GPU support.")
        else:
            print("No GPU detected, running SFINCS without GPU support.")

    cmd: list[str]
    if runtime == "native":
        binary: Path
        if gpu:
            binary = Path(
                os.getenv("SFINCS_BINARY_GPU", str(DEFAULT_SFINCS_BINARY_GPU))
            )
        else:
            binary = Path(os.getenv("SFINCS_BINARY", str(DEFAULT_SFINCS_BINARY)))
        if not binary.exists():
            raise FileNotFoundError(f"SFINCS binary not found at {binary}")
        cmd = [str(binary.resolve())]
    else:
        # The simulation may live outside the model root (e.g., when the root model is
        # read from a different location), so we mount the closest common parent of both
        # to keep the relative paths in the SFINCS configuration valid in the container.
        mount_root: Path = Path(
            os.path.commonpath([model_root.resolve(), simulation_root.resolve()])
        )
        container_variable: str = "SFINCS_CONTAINER_GPU" if gpu else "SFINCS_CONTAINER"
        version: str | None = os.getenv(key=container_variable)
        if version is None:
            raise RuntimeError(
                f"{container_variable} environment variable is not set, which is required "
                f"for running SFINCS with runtime '{runtime}'"
            )

        if runtime == "apptainer":
            # If not a apptainer image, add docker:// prefix
            # to the version string
            if not version.endswith(".sif"):
                version = "docker://" + version

            cmd = [
                "apptainer",
                "run",
                "-B",  ## Bind mount
                f"{mount_root}:/data",
                "--pwd",  ## Set working directory inside container
                f"/data/{simulation_root.resolve().relative_to(mount_root).as_posix()}",
                "--nv",
                version,
            ]
        else:
            assert check_docker_running(), "Docker is not running"
            # in the docker image of SFINCS thet working directory is /data
            # but since we also want to load files that are from the model
            # root, we mount the common parent to /data and then change the
            # working directory within the Docker image to the simulation root
            cmd = [
                "docker",
                "run",
                "-v",
                f"{mount_root}:/data",
                "-w",
                f"/data/{simulation_root.resolve().relative_to(mount_root).as_posix()}",
                version,
            ]

    log_file: Path = simulation_root / "sfincs.log"
    return_code: int = run_sfincs_subprocess(simulation_root, cmd, log_file=log_file)
    if return_code != 0:
        raise RuntimeError(
            f"Error running SFINCS simulation: {return_code}. The used command was: {' '.join(cmd)}. The log file is located at {log_file}."
        )
    else:
        return return_code


def select_most_downstream_point(
    river: LineString, crossing: Point | MultiPoint | GeometryCollection | LineString
) -> Point:
    """Select the most downstream point from a geometry that intersects a river.

    Args:
        river: LineString of the river geometry, oriented in the flow direction.
        crossing: Intersection geometry of the river with another geometry (for example
            the region boundary). Can be a Point, or a collection of Points and LineStrings.

    Returns:
        The point with the largest distance along the river.

    Raises:
        ValueError: If the crossing geometry is empty.
        TypeError: If an unsupported geometry type is found in crossing.
    """
    if crossing.is_empty:
        raise ValueError("Cannot select a downstream point from an empty geometry.")

    geometries: list[BaseGeometry] = (
        list(crossing.geoms) if hasattr(crossing, "geoms") else [crossing]
    )
    points: list[Point] = []
    for geom in geometries:
        if isinstance(geom, Point):
            points.append(geom)
        elif isinstance(geom, LineString):
            points.extend(Point(coord) for coord in geom.coords)
        else:
            raise TypeError(f"Unsupported geometry type in crossing: {type(geom)}")

    return max(points, key=lambda point: line_locate_point(river, point))


def select_most_upstream_point(
    river: LineString, outflow_points: GeometryCollection
) -> Point:
    """Select the most upstream point from a collection of outflow points.

    Args:
        river: LineString of the river geometry.
        outflow_points: GeometryCollection of outflow points (can contain Points and LineStrings).

    Returns:
        The most upstream Point from the outflow_points.

    Raises:
        TypeError: If an unsupported geometry type is found in outflow_points.
    """
    points: list[Point] = []
    for geom in outflow_points.geoms:
        if isinstance(geom, Point):
            points.append(geom)
        elif isinstance(geom, LineString):
            for coord in geom.coords:
                points.append(Point(coord))
        else:
            raise TypeError(
                f"Unsupported geometry type in outflow_points: {type(geom)}"
            )

    most_upstream_point: Point = points[0]
    most_upstream_point_loc: float = line_locate_point(river, most_upstream_point)
    for point in points[1:]:
        loc = line_locate_point(river, point)
        if loc < most_upstream_point_loc:
            most_upstream_point = point
            most_upstream_point_loc = loc

    outflow_point: Point = most_upstream_point

    return outflow_point


class SpilledRaster:
    """A 2D (y, x) raster whose values are stored in a .npy file on disk.

    Only the (small) coordinates and metadata are kept in memory, so that many
    large rasters can be merged without holding all of them in RAM at once.
    """

    def __init__(
        self,
        path: Path,
        x: np.ndarray,
        y: np.ndarray,
        crs: CRS,
        attrs: dict[str, Any],
        name: Any,
        dtype: np.dtype,
    ) -> None:
        """Initializes a spilled raster.

        Args:
            path: Path to the .npy file with the raster values, in (y, x) order.
            x: The x coordinates of the raster.
            y: The y coordinates of the raster.
            crs: The coordinate reference system of the raster.
            attrs: The attributes of the original DataArray.
            name: The name of the original DataArray.
            dtype: The data type of the raster values.
        """
        self.path = path
        self.x = x
        self.y = y
        self.crs = crs
        self.attrs = attrs
        self.name = name
        self.dtype = dtype

    @classmethod
    def spill(cls, da: xr.DataArray, path: Path) -> SpilledRaster:
        """Writes the values of a DataArray to disk and returns a lightweight handle.

        Args:
            da: The 2D DataArray with dimensions y and x to spill to disk.
            path: The path of the .npy file to write.

        Returns:
            A SpilledRaster referring to the written file.
        """
        assert da.rio.crs is not None
        da = da.transpose("y", "x")
        np.save(path, np.asarray(da.values))
        return cls(
            path=path,
            x=np.asarray(da["x"].values).copy(),
            y=np.asarray(da["y"].values).copy(),
            crs=da.rio.crs,
            attrs=dict(da.attrs),
            name=da.name,
            dtype=da.dtype,
        )

    def load(self, mmap_mode: Literal["r"] | None = None) -> np.ndarray:
        """Loads the raster values.

        Args:
            mmap_mode: If "r", the values are memory-mapped instead of read into memory.

        Returns:
            The raster values in (y, x) order.
        """
        return np.load(self.path, mmap_mode=mmap_mode)

    def to_dataarray(self) -> xr.DataArray:
        """Loads the raster fully into memory as a DataArray.

        Returns:
            The raster as a DataArray with CRS set.
        """
        da = xr.DataArray(
            self.load(),
            coords={"y": self.y, "x": self.x},
            dims=("y", "x"),
            attrs=self.attrs,
            name=self.name,
        )
        return da.rio.write_crs(self.crs, inplace=True)


def aligned_union_axis(
    axes: list[np.ndarray],
) -> tuple[np.ndarray, list[int]] | None:
    """Computes the union of regularly spaced, mutually aligned coordinate axes.

    Args:
        axes: The coordinate axes to combine. All must have the same (signed) spacing
            and be offset from each other by an integer number of cells.

    Returns:
        A tuple of the union axis and, for each input axis, the index in the union
            axis of its first element. None if the axes are not regular and aligned.
    """
    step: float | None = None
    for axis in axes:
        if axis.size >= 2:
            step = float(axis[1] - axis[0])
            break
    if step is None or step == 0:
        return None

    tolerance: float = abs(step) * 1e-3
    reference_start: float = float(axes[0][0])
    offsets: list[int] = []
    for axis in axes:
        if axis.size >= 2 and not np.allclose(
            np.diff(axis), step, rtol=0, atol=tolerance
        ):
            return None
        offset: float = (float(axis[0]) - reference_start) / step
        rounded_offset: int = round(offset)
        if abs(offset - rounded_offset) * abs(step) > tolerance:
            return None
        offsets.append(rounded_offset)

    start: int = min(offsets)
    end: int = max(offset + axis.size for offset, axis in zip(offsets, axes))
    union_axis: np.ndarray = reference_start + (np.arange(start, end)) * step
    return union_axis, [offset - start for offset in offsets]


def merge_spilled_rasters_max(
    tiles: list[SpilledRaster], block_rows: int = 2048
) -> xr.DataArray:
    """Merges rasters by taking the cell-wise maximum, ignoring NaN.

    If all rasters share the same CRS and are on the same aligned grid (which is the
    case for SFINCS models derived from the same DEM), the output is allocated once
    and the inputs are streamed from disk in blocks of rows, so that memory use is
    roughly the size of the output. Otherwise, falls back to rioxarray's merge_arrays.

    Args:
        tiles: The rasters to merge.
        block_rows: Number of rows of an input raster to process at a time.

    Returns:
        The merged raster, with the same y orientation as the inputs.
    """
    first: SpilledRaster = tiles[0]
    crs_equal: bool = all(
        CRS.from_user_input(tile.crs) == CRS.from_user_input(first.crs)
        for tile in tiles
    )
    x_union = aligned_union_axis([tile.x for tile in tiles])
    y_union = aligned_union_axis([tile.y for tile in tiles])

    if not crs_equal or x_union is None or y_union is None:
        warnings.warn(
            "Flood depth maps are not on a common aligned grid; falling back to "
            "rioxarray merge_arrays, which requires all maps in memory.",
            stacklevel=2,
        )
        flood_depths: list[xr.DataArray] = []
        for tile in tiles:
            # merge_arrays expects the origin to be top-left, so we flip the y-axis
            flood_depths.append(tile.to_dataarray().isel(y=slice(None, None, -1)))
        merged: xr.DataArray = merge_arrays(flood_depths, method="max")
        return merged.isel(y=slice(None, None, -1))  # flip back

    x_out, x_offsets = x_union
    y_out, y_offsets = y_union

    dtype: np.dtype = np.result_type(np.float32, *[tile.dtype for tile in tiles])
    output: np.ndarray = np.full((y_out.size, x_out.size), np.nan, dtype=dtype)

    for tile, y_offset, x_offset in zip(tiles, y_offsets, x_offsets):
        values: np.ndarray = tile.load(mmap_mode="r")
        n_rows, n_cols = values.shape
        for row_start in range(0, n_rows, block_rows):
            row_end: int = min(row_start + block_rows, n_rows)
            window: np.ndarray = output[
                y_offset + row_start : y_offset + row_end,
                x_offset : x_offset + n_cols,
            ]
            np.fmax(window, values[row_start:row_end], out=window)
        del values

    attrs: dict[str, Any] = dict(first.attrs)
    attrs["_FillValue"] = dtype.type(np.nan)
    merged = xr.DataArray(
        output,
        coords={"y": y_out, "x": x_out},
        dims=("y", "x"),
        attrs=attrs,
        name=first.name,
    )
    # inplace avoids a deep copy of the (large) output array
    return merged.rio.write_crs(first.crs, inplace=True)
