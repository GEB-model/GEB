"""This module contains classes and functions to build and run SFINCS models for flood hazard assessment.

The main class is `SFINCSRootModel`, which is used to create and manage SFINCS models.
It provides methods to build the model, set up simulations with different forcing methods,
and read simulation results.

"""

import gc
import logging
import math
import shutil
import tempfile
import warnings
from pathlib import Path
from types import TracebackType
from typing import Any, Literal, cast

import geopandas as gpd
import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pandas as pd
import pyflwdir
import rasterio
import rasterio.features
import xarray as xr
from hydromt_sfincs import SfincsModel
from pyflwdir import FlwdirRaster
from pyflwdir.dem import fill_depressions
from pyproj import CRS
from scipy.ndimage import binary_dilation, value_indices
from shapely import length, line_locate_point, unary_union
from shapely.geometry import GeometryCollection, LineString, MultiPoint, Point, shape
from shapely.ops import linemerge, nearest_points
from tqdm import tqdm

from geb.geb_types import (
    ArrayInt64,
    TwoDArray,
    TwoDArrayBool,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
    TwoDArrayInt32,
)
from geb.hazards.event import Event
from geb.hazards.floods.workflows.bathymetry import burn_rivers
from geb.hazards.floods.workflows.initial_water_level import (
    calculate_initial_water_volume,
)
from geb.hazards.floods.workflows.subgrid import (
    RiverBurner,
    bank_referenced_river_bed_points,
    build_subgrid,
    read_subgrid_bed_elevation,
    subgrid_water_volume,
)
from geb.hazards.floods.workflows.utils import (
    ZarrRaster,
    get_end_point,
    merge_rasters_max_to_zarr,
)
from geb.workflows.extreme_value_analysis import ReturnPeriodModel
from geb.workflows.io import (
    create_hash_from_parameters,
    get_window,
    read_geom,
    read_hash,
    read_zarr,
    write_geom,
    write_hash,
    write_zarr,
)
from geb.workflows.methods import get_utm_zone
from geb.workflows.raster import (
    calculate_cell_area_m2,
    clip_region,
    clip_with_geometry,
    coord_to_pixel,
    pad_to_grid_alignment,
    pad_xy,
    rasterize_like,
)
from geb.workflows.river_profiles import (
    estimate_river_surface_profiles,
    river_bed_profiles,
)

from .workflows.outflow import (
    create_outflow_in_mask,
    find_domain_edge_cells,
    get_river_surface_elevation,
    select_outflow_boundary_width,
    select_river_exit_point,
)
from .workflows.utils import (
    create_hourly_hydrograph,
    create_hydrograph_from_discharge_shape,
    export_rivers,
    make_relative_paths,
    read_flood_depth,
    run_sfincs_simulation,
    select_most_downstream_point,
    select_most_upstream_point,
    to_sfincs_datetime,
)

SFINCS_WATER_LEVEL_BOUNDARY = 2
SFINCS_OUTFLOW_BOUNDARY = 3


def get_outflow_subbasin_mask(rivers: pd.DataFrame) -> pd.Series:
    """Get which rivers are in an outflow subbasin, which holds the river outflow boundary.

    Inland models mark the outflow subbasin, the subbasin on the main river where it
    leaves the model domain, in the 'is_outflow_subbasin' column. Without this column
    (e.g., in models built without an extended domain), the downstream outflow
    subbasins are the outflow subbasins.

    Args:
        rivers: The rivers, with an 'is_downstream_outflow' column and optionally an
            'is_outflow_subbasin' column.

    Returns:
        True for the rivers in an outflow subbasin.
    """
    if "is_outflow_subbasin" in rivers.columns:
        return rivers["is_outflow_subbasin"].fillna(False).astype(bool)
    return rivers["is_downstream_outflow"].astype(bool)


def get_return_period_simulation_name(return_period: int, coastal: bool) -> str:
    """Gets the name of the SFINCS simulation (and its folder) for a return period.

    Args:
        return_period: The return period of the simulation (years).
        coastal: Whether the simulation is a coastal simulation.

    Returns:
        The name of the simulation.
    """
    return f"rp_{return_period}_coastal" if coastal else f"rp_{return_period}"


# Margin around the subbasins within which the DEMs are kept for SFINCS (m).
DEM_CLIP_MARGIN_M: float = 10_000.0


class SFINCSRootModel:
    """Builds and updates SFINCS model files for flood hazard modeling."""

    sfincs_model: SfincsModel | None = None

    def __init__(self, root: Path, name: str, logger: logging.Logger) -> None:
        """Initializes the SFINCSRootModel with a GEBModel and event name.

        Sets up the constant parts of the model (grid, mask, rivers, etc.),
        and has methods to create simulations with actual forcing.

        Args:
            root: The root directory for all SFINCS models.
            name: A string representing the name of the event (e.g., "flood_event_2023").
                Also used to create the path to write the file to disk.
            logger: A logging.Logger instance for logging messages.
        """
        self._name: str = name
        self._root: Path = root
        self._was_build = None
        self.logger: logging.Logger = logger

        self.sfincs_model = None
        self.elevation_list: list[dict[str, Any]] = []
        # minimum subgrid elevation per cell (z_zmin), set when the model is built
        # or loaded
        self._bed_elevation: xr.DataArray | None = None

    @property
    def sfincs_model(self) -> SfincsModel:
        """Gets the SFINCS model instance.

        Returns:
            The SFINCS model instance if it exists, None otherwise.

        Raises:
            ValueError: if the SFINCS model has not been built yet.
        """
        if self._sfincs_model is None:
            raise ValueError("SFINCS model has not been built yet.")
        return self._sfincs_model

    @sfincs_model.setter
    def sfincs_model(self, value: SfincsModel | None) -> None:
        """Sets the SFINCS model instance.

        Args:
            value: The SFINCS model instance to set.
        """
        self._sfincs_model = value

    @property
    def name(self) -> str:
        """Gets the name of the SFINCS model.

        Returns:
            The name of the SFINCS model.
        """
        return self._name

    @property
    def path(self) -> Path:
        """Gets the root directory for the SFINCS model files.

        Returns:
            The path to the SFINCS model root directory.
        """
        folder: Path = self._root / self.name
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def hash_path(self) -> Path:
        """Gets the path of the file with the hash of the model inputs and code.

        The hash is only written when the model is built with overwrite='auto'.

        Returns:
            The path to the model hash file.
        """
        return self.path / "model.hash"

    @property
    def model_hash(self) -> str | None:
        """Gets the hash of the inputs and code the model on disk was built with.

        Returns:
            The model hash, or None if the model was not built with overwrite='auto'.
        """
        if not self.hash_path.exists():
            return None
        return read_hash(self.hash_path)

    @property
    def figures_path(self) -> Path:
        """Gets the directory for the SFINCS model diagnostic figures.

        Returns:
            The path to the SFINCS model figures directory.
        """
        folder: Path = self.path / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    def exists(self) -> bool:
        """Checks if the SFINCS model already exists in the model root directory.

        Returns:
            True if the SFINCS model exists, False otherwise.
        """
        return Path(self.path / "sfincs.inp").is_file()

    def read(self) -> SFINCSRootModel:
        """Reads an existing SFINCS model from the model root directory.

        Returns:
            The SFINCSRootModel instance with the read model.

        Raises:
            FileNotFoundError: if the SFINCS model does not exist in the specified path.
        """
        if not self.exists():
            raise FileNotFoundError(f"SFINCS model not found in {self.path}")
        self.sfincs_model = SfincsModel(root=str(self.path), mode="r")
        self.sfincs_model.config.read()
        self.sfincs_model.grid.read()

        self.is_build_from_scratch = False
        return self

    @property
    def rivers(self) -> gpd.GeoDataFrame:
        """Gets the rivers GeoDataFrame."""
        if not hasattr(self, "_rivers"):
            self._rivers = read_geom(self.path / "rivers.geoparquet")
        return self._rivers

    @rivers.setter
    def rivers(self, rivers: gpd.GeoDataFrame) -> None:
        """Sets the rivers GeoDataFrame."""
        self._rivers = rivers
        write_geom(rivers, self.path / "rivers.geoparquet")

    @property
    def subbasins(self) -> gpd.GeoDataFrame:
        """Gets the subbasins GeoDataFrame."""
        if not hasattr(self, "_subbasins"):
            self._subbasins = read_geom(self.path / "subbasins.geoparquet")
        return self._subbasins

    @subbasins.setter
    def subbasins(self, subbasins: gpd.GeoDataFrame) -> None:
        """Sets the subbasins GeoDataFrame."""
        self._subbasins = subbasins
        write_geom(subbasins, self.path / "subbasins.geoparquet")

    @property
    def domain(self) -> gpd.GeoDataFrame:
        """Gets the subbasins that span the model domain (including the subbasins)."""
        if not hasattr(self, "_domain"):
            self._domain = read_geom(self.path / "domain.geoparquet")
        return self._domain

    @domain.setter
    def domain(self, domain: gpd.GeoDataFrame) -> None:
        """Sets the subbasins that span the model domain."""
        self._domain = domain
        write_geom(domain, self.path / "domain.geoparquet")

    @property
    def area_of_interest(self) -> xr.DataArray:
        """Gets the area of interest DataArray."""
        if not hasattr(self, "_area_of_interest"):
            self._area_of_interest = read_zarr(self.path / "area_of_interest.zarr")
        return self._area_of_interest

    @area_of_interest.setter
    def area_of_interest(self, area_of_interest: xr.DataArray) -> None:
        """Sets the area of interest DataArray."""
        self._area_of_interest = area_of_interest

    @property
    def river_initial_water_level(self) -> xr.DataArray:
        """Gets the initial water level DataArray for burned river cells (meters)."""
        if not hasattr(self, "_river_initial_water_level"):
            self._river_initial_water_level = read_zarr(
                self.path / "river_initial_water_level.zarr"
            ).compute()
        return self._river_initial_water_level

    @river_initial_water_level.setter
    def river_initial_water_level(
        self, river_initial_water_level: xr.DataArray
    ) -> None:
        """Sets the initial water level DataArray for burned river cells (meters)."""
        self._river_initial_water_level = river_initial_water_level

    def build(
        self,
        DEMs: list[dict[str, str | Path | xr.DataArray | xr.Dataset]],
        subbasins: gpd.GeoDataFrame,
        rivers: gpd.GeoDataFrame,
        mannings: xr.DataArray,
        subgrid: bool,
        grid_size_multiplier: int,
        nr_subgrid_pixels: int | None,
        domain: gpd.GeoDataFrame | None = None,
        coastal: bool = False,
        low_elevation_coastal_zone_mask: gpd.GeoDataFrame | None = None,
        coastal_boundary_exclude_mask: gpd.GeoDataFrame | None = None,
        outflow_boundary_width_m: float = 500.0,
        lowland_outflow_boundary_width_m: float | None = None,
        lowland_maximum_elevation_m: float = 3.0,
        maximum_elevation_for_coastal_boundary_cells_m: float = 3.0,
        initial_water_level: float | None = 0.0,
        river_surface_profiles: gpd.GeoDataFrame | None = None,
        custom_rivers_to_burn: gpd.GeoDataFrame | None = None,
        coastline: gpd.GeoDataFrame | None = None,
        open_borders: gpd.GeoDataFrame | None = None,
        overwrite: bool | Literal["auto"] = True,
        write_figures: bool = False,
    ) -> SFINCSRootModel:
        """Build a SFINCS model.

        Args:
            DEMs: List of DEM datasets to use for the model. Should be a list of dictionaries with 'path' and 'name' keys.
            subbasins: A GeoDataFrame defining the subbasins that are simulated. Only the
                rivers of these subbasins are forced.
            rivers: A GeoDataFrame containing river segments, with the channel of each
                river from the routing: 'width', 'depth', 'manning' and 'shape_exponent'
                (power-law exponent of the cross-section, 0.5: parabolic). With subgrid,
                the rivers are burned with this shape, deepest on the center line, below
                the median bank elevation per 500 m segment (as hydromt-sfincs). Without
                subgrid, the river bed is burned below the river surface profile.
            mannings: A xarray DataArray of Manning's n values for the rivers.
            grid_size_multiplier: The number of grid cells to combine when setting up the model grid.
                if 1, no combining is done.
                if 2, every 2x2 grid cells are combined into one cell, etc.
            subgrid: Whether to set up subgrid pixels for the model.
            nr_subgrid_pixels: Number of subgrid pixels per grid cell along each axis.
                None: the subgrid has the resolution of the DEM (grid_size_multiplier
                pixels per cell). A larger number gives a subgrid finer than the DEM;
                the elevation is then interpolated (bilinear) to the subgrid.
            domain: Subbasins that span the model domain: the extent of the grid, the
                DEMs, the flood plain and the area of interest (the downstream outflow
                subbasins excepted). The subbasins are always part of the domain; other
                subbasins in the domain (e.g., adjacent subbasins) are not forced.
                If None, the domain is the subbasins.
            coastal: Whether to set up coastal boundary conditions. Defaults to False.
            low_elevation_coastal_zone_mask: A GeoDataFrame defining the low elevation coastal zone to set as active cells.
            coastal_boundary_exclude_mask: A GeoDataFrame defining areas to exclude from the coastal boundary condition cells.
            outflow_boundary_width_m: The width of the river outflow boundary (meters).
                Also the width of the buffer around the active rivers that is added to
                the flood plain. Defaults to 500 m.
            lowland_outflow_boundary_width_m: The width of the river outflow boundary
                where the grid cell of the outflow point is at most
                lowland_maximum_elevation_m above sea level (meters), e.g., in flat
                coastal areas, where the water spreads out over a wide area. If None,
                all outflow boundaries are outflow_boundary_width_m wide.
            lowland_maximum_elevation_m: The maximum elevation of the grid cell of the
                outflow point for the lowland outflow boundary width (meters above sea
                level). Defaults to 3 m.
            maximum_elevation_for_coastal_boundary_cells_m: The maximum elevation for cells to be considered as coastal boundary condition cells. Defaults to 3 m.
            initial_water_level: The initial water level to initiate the model. SFINCS fills all cells below this level with water.
            river_surface_profiles: River water-surface profiles of the model build
                (routing/river_surface_profiles); the riverbed burned into the DEM is this
                surface minus the river depth. Required when rivers are burned, unless
                custom rivers are given.
            custom_rivers_to_burn: A GeoDataFrame of custom rivers to burn into the model grid. If None, uses the provided rivers GeoDataFrame.
                dataframe must contain 'width', 'depth', 'manning', 'downstream_ID' and
                'uparea_m2' columns; their water-surface profile is estimated from the
                SFINCS elevation.
            coastline: Lines along the coast of the subbasins in the domain that are
                adjacent to the sea, indexed by subbasin ID (the parts of their border
                without other subbasins between them and the sea). Only used for
                inland models. The active cells on the outer edge of the domain along
                these lines become outflow boundary cells (SFINCS mask 3), through
                which water that reaches the coast leaves the model. Other edges,
                including those at dunes before the coast, stay closed. If None or empty, there
                are no outflow boundary cells.
            open_borders: Lines along the borders of the subbasins in the domain with
                low subbasins that are left out of the domain because they are too far
                from the simulated subbasins, indexed by subbasin ID. Only used for
                inland models. The active cells on the outer edge of the domain along
                these lines become outflow boundary cells (SFINCS mask 3), so that
                water that spills over these borders leaves the model instead of
                piling up against them. If None or empty, these borders are closed.
            overwrite: Whether to overwrite the existing model if it exists. If 'auto', the model is only rebuilt if the input parameters or code have changed.
            write_figures: Whether to generate and save diagnostic figures.

        Returns:
            The SFINCSRootModel instance with the built model.

        Raises:
            ValueError: if grid_size_multiplier is not a positive integer.
            ValueError: if resolution of DEM is not square pixels.
        """
        # if overwrite is True, always rebuild the model
        if overwrite is True:
            self.logger.info("Building new SFINCS model...")
            self.cleanup()
        # determine if we need to rebuild the model based on hash of parameters and
        # code
        elif overwrite == "auto":
            parameters: dict[str, Any] = locals()
            parameters.pop("self")
            hash_file: Path = self.hash_path
            current_hash: str = create_hash_from_parameters(
                parameters, code_path=Path(__file__).parent
            )
            if hash_file.exists() and (self.path / "sfincs.inp").exists():
                previous_hash = read_hash(hash_file)
                if previous_hash == current_hash:
                    self.logger.info(
                        "SFINCS model and code unchanged, reading existing model..."
                    )
                    return self.read()
                else:
                    self.logger.info(
                        "SFINCS model or code changed, rebuilding model..."
                    )
            else:
                self.logger.info("No existing hash file, building model...")

            self.cleanup()
            self.path.mkdir(parents=True, exist_ok=True)
            write_hash(hash_file, current_hash)

        # if overwrite is False and model exists, read existing model
        elif overwrite is False and self.exists():
            self.logger.info(
                "Overwrite is False and model exists, reading existing model..."
            )
            return self.read()

        # a model built without 'auto' has no hash of its inputs, so remove any stale
        # hash file left by an earlier (partial) build
        if overwrite != "auto":
            self.hash_path.unlink(missing_ok=True)

        if not isinstance(grid_size_multiplier, int) or grid_size_multiplier <= 0:
            raise ValueError("grid_size_multiplier must be a positive integer")
        if nr_subgrid_pixels is None:
            nr_subgrid_pixels = grid_size_multiplier
        if subgrid and nr_subgrid_pixels < 2:
            raise ValueError(
                "Cannot use subgrid when grid_size_multiplier is 1 (no aggregation), unless nr_subgrid_pixels is set"
            )
        if subgrid and nr_subgrid_pixels % 2 != 0:
            raise ValueError("The number of subgrid pixels per cell must be even")

        self.outflow_boundary_width_m = outflow_boundary_width_m
        self.lowland_outflow_boundary_width_m: float = (
            outflow_boundary_width_m
            if lowland_outflow_boundary_width_m is None
            else lowland_outflow_boundary_width_m
        )
        self.lowland_maximum_elevation_m: float = lowland_maximum_elevation_m

        # The domain always contains the subbasins. The subbasins are put last, so
        # that they take precedence over the other subbasins on shared border cells
        # when the domain is burned into the grid.
        if domain is None:
            domain = subbasins
        else:
            domain = pd.concat(
                [
                    domain[~domain.index.isin(subbasins.index)].to_crs(subbasins.crs),
                    subbasins,
                ]
            )  # ty:ignore[invalid-assignment]

        mask: xr.DataArray = self.create_mask(
            DEMs=DEMs,
            subbasins=domain,
            grid_size_multiplier=grid_size_multiplier,
        )

        subbasins: gpd.GeoDataFrame = subbasins.to_crs(mask.rio.crs)
        domain: gpd.GeoDataFrame = domain.to_crs(mask.rio.crs)
        rivers: gpd.GeoDataFrame = rivers.to_crs(mask.rio.crs)

        self.logger.info(
            f"Starting SFINCS model build for subbasins {subbasins.index.tolist()} "
            f"in domain {domain.index.tolist()}"
        )
        # build base model
        sf: SfincsModel = SfincsModel(root=str(self.path), mode="w+", write_gis=True)
        self.sfincs_model = sf

        # The area of interest is the whole domain (so flooding that spills into the
        # adjacent subbasins is part of the flood map), except the outflow subbasins,
        # whose flooding is affected by the river outflow boundary.
        subbasins_of_interest = domain[
            (~domain.index.isin(rivers.index[get_outflow_subbasin_mask(rivers)]))
        ].index.tolist()

        # The burned raster holds the ID of each subbasin in the domain. Only the
        # subbasins are kept in self.subbasins, as the active (forced) rivers are
        # derived from them.
        self.domain, subbasins_burned = self.burn_and_align_subbasins(
            subbasins=domain, mask=mask
        )
        self.subbasins = self.domain[self.domain.index.isin(subbasins.index)]
        self.subbasins.to_parquet(self.path / "subbasins_processed.geoparquet")

        # delete mask, subbasins and domain to ensure we don't accidentally use them later
        del mask
        del subbasins
        del domain

        resolution: tuple[float, float] = subbasins_burned.rio.resolution()
        if abs(abs(resolution[0]) - abs(resolution[1])) > 1e-7:
            raise ValueError("DEM resolution must be square pixels")

        geotransformation = subbasins_burned.rio.transform(recalc=True)
        crs = subbasins_burned.rio.crs
        if not crs.is_epsg_code:
            raise ValueError("CRS must be an EPSG code")

        sf.grid.create(
            x0=geotransformation.c,
            y0=geotransformation.f,
            dx=geotransformation.a,
            dy=geotransformation.e,
            mmax=subbasins_burned.rio.width,
            nmax=subbasins_burned.rio.height,
            rotation=0.0,
            epsg=crs.to_epsg(),
        )
        if crs.is_geographic:
            sf.config.update(crsgeo=1)

        self.elevation_list: list[dict[str, Any]] = self.prepare_elevation_list(DEMs)
        # The DEMs are clipped to the subbasins, so the grid has no elevation outside
        # them. These cells are never active (checked below), so nothing is filled.
        sf.elevation.create(elevation_list=self.elevation_list, interpolate_na=False)

        # Remove rivers that are not represented in the grid and have no upstream rivers
        # TODO: Make an upstream flag in preprocessing for upstream rivers that is more
        # general than the MERIT-hydro specific 'maxup' attribute
        self.rivers: gpd.GeoDataFrame = (
            rivers[
                ~(  # reverse condition to select rivers that are not both unrepresented in the grid and have no upstream rivers
                    (rivers["maxup"] == 0)  # no upstream rivers
                    & ~rivers["represented_in_grid"]  # not represented in the grid
                )
            ]
            .to_crs(self.crs)
            .copy()  # copy to remove subset in memory
        )
        del rivers

        flood_plain: gpd.GeoDataFrame = self.get_flood_plain()
        # Clip the flood plain (incl. the river buffer) to the model domain,
        # so no active cells end up on interpolated elevation outside the DEM coverage.
        domain_area = self.domain.to_crs(flood_plain.crs).union_all()
        flood_plain = flood_plain[flood_plain.intersects(domain_area)].copy()
        flood_plain["geometry"] = flood_plain.intersection(domain_area)

        # Keep only polygonal parts; grazing intersections give lines/points whose
        # union has no boundary, which breaks calculate_outflow_conditions.
        flood_plain = flood_plain.explode(index_parts=False)
        flood_plain = flood_plain[
            flood_plain.geom_type.isin(("Polygon", "MultiPolygon"))
        ]
        flood_plain = flood_plain[~flood_plain.is_empty & flood_plain.geometry.notna()]
        assert not flood_plain.empty, (
            "Flood plain is empty after clipping to the subbasins"
        )
        assert flood_plain.union_all().boundary is not None, (
            "Clipped flood plain unions to a geometry with no boundary"
        )

        # The active area is exactly the flood plain (and below the coastal and outflow
        # areas): holes are not filled (hydromt fills holes < 10 km2 by default), as they
        # lie outside the subbasins, where the DEMs have no elevation.
        sf.mask.create_active(
            include_polygon=flood_plain, reset_mask=True, fill_area=0.0
        )

        self.rivers["outflow_elevation"] = np.nan
        self.rivers["outflow_point_xy"] = None
        self.rivers["is_outflow_boundary"] = False

        if coastal:
            # set zsini based on the minimum elevation
            sf.config.update(zsini=initial_water_level)

            # activate low elevation coastal zone
            if not isinstance(low_elevation_coastal_zone_mask, gpd.GeoDataFrame):
                raise ValueError(
                    "low_elevation_coastal_zone_mask must be provided when coastal is True"
                )
            sf.mask.create_active(
                include_polygon=low_elevation_coastal_zone_mask,
                reset_mask=False,
                fill_area=0.0,
            )

            # setup the coastal boundary conditions
            sf.mask.create_boundary(
                btype="waterlevel",
                zmax=maximum_elevation_for_coastal_boundary_cells_m,  # maximum elevation for valid boundary cells
                exclude_polygon=coastal_boundary_exclude_mask,  # ty:ignore[invalid-argument-type]
                all_touched=True,
            )
        else:
            self.calculate_outflow_conditions(area=flood_plain)
            self.set_outflow_boundary_widths()
            outflow_rivers: pd.DataFrame = self.rivers[
                self.rivers["is_outflow_boundary"]
            ]
            assert len(outflow_rivers) > 0, "No outflow points found for rivers"
            outflow_points = gpd.GeoDataFrame(
                geometry=gpd.points_from_xy(
                    outflow_rivers["outflow_point_xy"].apply(lambda xy: xy[0]),
                    outflow_rivers["outflow_point_xy"].apply(lambda xy: xy[1]),
                ),
                crs=self.crs,
            )
            # activate a circle around each outflow point, so that the edge of the
            # active area is long enough for the outflow boundary
            outflow_points = outflow_points.to_crs(self.utm_zone)
            outflow_points.geometry = outflow_points.buffer(
                (outflow_rivers["outflow_boundary_width_m"].to_numpy() / 2) * 1.1
            ).to_crs(self.crs)

            sf.mask.create_active(
                include_polygon=outflow_points,
                all_touched=False,
                reset_mask=False,
                fill_area=0.0,
            )

            # create polygon from mask
            area = list(
                rasterio.features.shapes(
                    self.mask,
                    transform=self.mask.rio.transform(),
                    connectivity=8,
                    mask=self.mask,
                )
            )
            area = gpd.GeoDataFrame.from_features(
                [
                    {"geometry": geom, "properties": {"value": int(value)}}
                    for geom, value in area
                ],
                crs=self.mask.rio.crs,
            )
            if len(area) > 1:
                # remove isolated cells by keeping only the polygon touching the active rivers
                area = area[area.geometry.intersects(self.active_rivers.union_all())]
            if len(area) > 1:
                # if there are still multiple polygons, raise an error
                raise ValueError(
                    "Multiple polygons found in the model mask after creating outflow boundary. This should not happen."
                )

            self.calculate_outflow_conditions(area=area)
            self.set_outflow_boundary_widths()

            # must be performed BEFORE burning rivers.
            self.setup_river_outflow_boundary()
            if coastline is not None and not coastline.empty:
                self.setup_border_outflow_boundary(
                    subbasins_burned=subbasins_burned,
                    borders=coastline,
                    description="the coastline",
                )
            if open_borders is not None and not open_borders.empty:
                self.setup_border_outflow_boundary(
                    subbasins_burned=subbasins_burned,
                    borders=open_borders,
                    description="the borders with low subbasins beyond the distance limit",
                )
            # setup boundary observation lines for inland basins.
            self.setup_boundary_observation_lines()

        self.check_active_cells_have_elevation()

        # We are only interested in flooding within the subbasins of interest.
        # This area of interest mask is used later to filter the flood maps.
        self.area_of_interest: xr.DataArray = self.mask.astype(bool)
        self.area_of_interest.values[:] = False
        self.area_of_interest.values[
            np.isin(subbasins_burned, subbasins_of_interest)
        ] = True

        # In many cases due to the coarse subbasin resolution compared to the DEM resolution,
        # the area of interest does not align perfectly with the shape of the subbasins at the
        # DEM resolution, ultimately leading to small gaps in the flood maps. We now temporarily
        # fix this by dilating the area of interest mask. A better solution should be found.
        # TODO: Find a better solution for the area of interest alignment issue.
        self.area_of_interest.values = binary_dilation(
            self.area_of_interest.values, iterations=10
        )
        self.area_of_interest.attrs["_FillValue"] = None

        self.plot_rivers()

        # do the river burning only if there are active rivers in the model
        # or if custom rivers to burn are provided
        if not self.active_rivers.empty or (
            custom_rivers_to_burn is not None and not custom_rivers_to_burn.empty
        ):
            # resample to daily frequency because this is the frequency for the river
            # width and depth estimation formulas.
            if custom_rivers_to_burn is not None:
                rivers_to_burn = custom_rivers_to_burn.to_crs(sf.crs)
                if "width" not in rivers_to_burn.columns:
                    raise ValueError(
                        "Custom rivers to burn must have a 'width' column when using custom rivers"
                    )
                if "depth" not in rivers_to_burn.columns:
                    raise ValueError(
                        "Custom rivers to burn must have a 'depth' column when using custom rivers"
                    )
                if "manning" not in rivers_to_burn.columns:
                    raise ValueError(
                        "Custom rivers to burn must have a 'manning' column when using custom rivers"
                    )
                if "shape_exponent" not in rivers_to_burn.columns:
                    raise ValueError(
                        "Custom rivers to burn must have a 'shape_exponent' column (power-law exponent of the channel cross-section, 0.5: parabolic) when using custom rivers"
                    )
            else:
                # Burn the active rivers and the rivers of the other subbasins in the
                # domain (e.g., adjacent subbasins), so that water that spills into
                # these subbasins drains through their channels. Then iteratively
                # add all downstream rivers from self.rivers.
                to_search = set(self.active_rivers.index) | set(
                    self.adjacent_rivers.index
                )
                rivers_to_burn = to_search.copy()
                while to_search:
                    current_river = to_search.pop()
                    downstream_river = self.rivers.loc[current_river, "downstream_ID"]
                    if downstream_river == -1:
                        continue
                    if downstream_river in rivers_to_burn:
                        continue
                    to_search.add(downstream_river)
                    rivers_to_burn.add(downstream_river)
                rivers_to_burn = self.rivers.loc[list(rivers_to_burn)].copy()

                # clip rivers to region
                rivers_to_burn = gpd.clip(
                    rivers_to_burn,
                    self.sfincs_model.grid.region.to_crs(
                        rivers_to_burn.crs
                    ).union_all(),
                )
                # Clipping a river that only touches the region edge leaves a
                # point (or another zero-length geometry), which cannot be burned.
                rivers_to_burn = rivers_to_burn[
                    rivers_to_burn.geom_type.isin(["LineString", "MultiLineString"])
                    & (length(rivers_to_burn.geometry.values) > 0)
                ]

                # Only burn rivers where width and depth are defined.
                rivers_to_burn = rivers_to_burn[
                    rivers_to_burn["width"].notnull()
                    & rivers_to_burn["depth"].notnull()
                ]
                assert rivers_to_burn["manning"].notnull().all(), (
                    "River Manning's n must be defined for all rivers to burn with valid width and depth."
                )

            rivers_to_burn.to_parquet(
                self.path / "rivers_with_widths_and_depths.geoparquet"
            )

            # Because hydromt-sfincs does a lot of filling default values when data
            # is missing, we need to be extra sure that the required columns are
            # present and contain valid data.
            assert rivers_to_burn["width"].notnull().all(), "River width cannot be null"
            assert rivers_to_burn["depth"].notnull().all(), "River depth cannot be null"
            assert rivers_to_burn["manning"].notnull().all(), (
                "River Manning's n cannot be null"
            )
            assert rivers_to_burn["shape_exponent"].notnull().all(), (
                "River channel shape exponent cannot be null"
            )

            rivers_to_burn.to_parquet(self.path / "rivers_to_burn.geoparquet")

            # riverbed: water-surface profile minus the river depth
            if custom_rivers_to_burn is not None:
                profiles: gpd.GeoDataFrame = estimate_river_surface_profiles(
                    rivers=rivers_to_burn, elevation=sf.elevation.data["dep"]
                )
            else:
                if river_surface_profiles is None:
                    raise ValueError(
                        "river_surface_profiles are required to burn the model rivers."
                    )
                profiles = river_surface_profiles[
                    river_surface_profiles["river_id"].isin(rivers_to_burn.index)
                ].to_crs(sf.crs)
                profiles = profiles[
                    profiles.within(
                        self.sfincs_model.grid.region.to_crs(sf.crs).union_all()
                    )
                ]
            # subgrid models (RiverBurner) burn the bed below the median bank elevation;
            # without subgrid, burn_rivers uses the river surface profiles
            if subgrid:
                river_bed_points: gpd.GeoDataFrame = bank_referenced_river_bed_points(
                    rivers_to_burn, self.elevation_list, self.utm_zone
                )
            else:
                river_bed_points = river_bed_profiles(rivers_to_burn, profiles)
            river_bed_points.to_parquet(self.path / "river_bed_points.geoparquet")
        else:
            rivers_to_burn = gpd.GeoDataFrame(
                columns=["geometry", "width", "depth", "manning"],
                crs=self.crs,
            )
            rivers_to_burn.to_parquet(self.path / "rivers_to_burn.geoparquet")

        # if sfincs is run with subgrid, we set up the subgrid, with burned in rivers and mannings
        # roughness within the subgrid. If not, we burn the rivers directly into the main grid,
        # including mannings roughness.
        if subgrid:
            self.logger.info(
                f"Setting up SFINCS subgrid with {nr_subgrid_pixels} subgrid pixels..."
            )

            subgrid_pixel_size_m: float = (
                abs(self.mask.rio.resolution()[0])
                / nr_subgrid_pixels
                * (111111.0 if self.mask.rio.crs.is_geographic else 1.0)
            )
            river_burner: RiverBurner | None = (
                RiverBurner(
                    rivers=rivers_to_burn,
                    river_bed_points=river_bed_points,
                    grid_crs=self.mask.rio.crs,
                    utm_crs=self.utm_zone,
                    min_width_m=subgrid_pixel_size_m,
                )
                if not rivers_to_burn.empty
                else None
            )
            subgrid_result = build_subgrid(
                sfincs_model=sf,
                elevation_list=self.elevation_list,
                roughness_list=[{"manning": mannings.to_dataset(name="manning")}],
                river_burner=river_burner,
                nr_subgrid_pixels=nr_subgrid_pixels,
                nr_levels=10,
                logger=self.logger,
            )
            self._bed_elevation = subgrid_result.bed_elevation
            self.river_initial_water_level = subgrid_result.river_initial_water_level
            self.river_initial_water_level.attrs["_FillValue"] = np.nan

        else:
            self.logger.info(
                "Setting up SFINCS without subgrid - burning rivers into main grid..."
            )
            # first set up the mannings roughness with the default method
            # (we already have the DEM set up)
            sf.roughness.create(
                roughness_list=[
                    {
                        "manning": mannings.to_dataset(name="manning"),
                    }
                ]
            )

            if not rivers_to_burn.empty:
                # retrieve the elevation and mannings grids
                # burn the rivers into these grids
                # and write the burned grids back to the model
                burned_elv, burned_manning, river_initial_water_level = burn_rivers(
                    elevation_grid=sf.elevation.data["dep"],
                    manning_grid=sf.roughness.data["manning"],
                    rivers=rivers_to_burn,
                    river_bed_points=river_bed_points,
                )
                sf.grid.data["dep"] = burned_elv
                sf.grid.data["manning"] = burned_manning
                self.river_initial_water_level = river_initial_water_level.where(
                    self.mask == 1
                )
                self.river_initial_water_level.attrs["_FillValue"] = np.nan
            else:
                self.river_initial_water_level = xr.full_like(
                    self.elevation, np.nan, dtype=np.float32
                )
                self.river_initial_water_level.attrs["_FillValue"] = np.nan

        if not rivers_to_burn.empty:
            bed_elevation_grid: xr.DataArray = self.bed_elevation
            # Custom rivers are not indexed by the river IDs of the model, so in that
            # case all rivers with a depth are assumed to be burned.
            burned_river_ids: pd.Index | None = (
                rivers_to_burn.index if custom_rivers_to_burn is None else None
            )
            for river_idx, river in self.rivers[
                self.rivers["is_outflow_boundary"]
                & (self.rivers["downstream_ID"] != -1)
            ].iterrows():
                outflow_col, outflow_row = coord_to_pixel(
                    river["outflow_point_xy"],
                    self.mask.rio.transform().to_gdal(),
                )
                bed_elevation: float = bed_elevation_grid[
                    outflow_row, outflow_col
                ].item()
                is_burned: bool = pd.notna(river["depth"]) and (
                    burned_river_ids is None or river_idx in burned_river_ids
                )
                # The water level is set at the river surface. It is not derived from
                # the bed of the outflow cell, as the channel is not always burned into
                # that cell (the river can end before the outflow point, or a deeper
                # river can be burned there). A level that is too high lets water
                # flow into the model.
                river_surface_elevation: float | None = (
                    get_river_surface_elevation(
                        profiles=profiles.to_crs(self.utm_zone),
                        river_id=river_idx,
                        location=gpd.GeoSeries(
                            [Point(river["outflow_point_xy"])], crs=self.crs
                        )
                        .to_crs(self.utm_zone)
                        .iloc[0],
                    )
                    if is_burned and custom_rivers_to_burn is None
                    else None
                )
                if river_surface_elevation is not None:
                    self.rivers.at[river_idx, "outflow_elevation"] = (
                        river_surface_elevation
                    )
                elif is_burned:
                    # no river surface known (e.g., custom rivers): the bed plus the
                    # river depth
                    self.rivers.at[river_idx, "outflow_elevation"] = (
                        bed_elevation + river["depth"]
                    )
                else:
                    # Rivers without a channel (e.g., rivers of adjacent subbasins
                    # without a width and depth) are not burned, so the water level is
                    # set at the bed: water can leave, while the boundary adds no
                    # water to the model.
                    self.rivers.at[river_idx, "outflow_elevation"] = bed_elevation

        sf.write()

        write_geom(self.rivers, self.path / "rivers.geoparquet")
        write_geom(self.subbasins, self.path / "subbasins.geoparquet")
        write_geom(self.domain, self.path / "domain.geoparquet")
        write_zarr(
            self.area_of_interest,
            self.path / "area_of_interest.zarr",
            crs=self.mask.rio.crs,
        )
        write_zarr(
            self.river_initial_water_level,
            self.path / "river_initial_water_level.zarr",
            crs=self.mask.rio.crs,
        )

        if write_figures:
            fig, _ = sf.plot_basemap(
                fn_out=str((self.figures_path / "basemap.png").resolve()),
            )
            plt.close(fig)

        self.is_build_from_scratch = True

        return self

    def create_mask(
        self,
        DEMs: list[dict[str, str | Path | xr.DataArray | xr.Dataset]],
        subbasins: gpd.GeoDataFrame,
        grid_size_multiplier: int,
    ) -> xr.DataArray:
        """Creates the model mask based on the provided DEMs and subbasins.

        The mask is created by taking the first DEM dataset and setting all cells
        within the subbasins to True. If grid_size_multiplier is greater than 1,
        the mask is aggregated accordingly.

        It is automatically aligned to DEM grid, and padded in such a way that the
        grid cells the corners are multiples of grid_size_multiplier and the resolution.

        Args:
            DEMs: List of DEM datasets to use for the model. Should be a list of dictionaries with 'path' and 'name' keys.
            subbasins: A GeoDataFrame defining the subbasins of interest.
            grid_size_multiplier: The number of grid cells to combine when setting up the model grid.
                if 1, no combining is done.

        Returns:
            The created model mask as an xarray DataArray.
        """
        mask_ds = DEMs[0]["elevation"]
        assert isinstance(mask_ds, xr.Dataset)

        mask: xr.DataArray = mask_ds["elevation"].astype(bool)
        mask.attrs["_FillValue"] = None  # ensure no fill value
        mask.name = "mask"

        # for in case the first DEM does not cover the entire area, we first pad the mask to the subbasins bounds
        # added a small buffer to ensure we don't have issues with rounding errors in the bounds and the mask alignment

        with warnings.catch_warnings():
            warnings.filterwarnings("ignore", category=UserWarning)
            minx, miny, maxx, maxy = (
                subbasins.to_crs(4326).buffer(0.01).to_crs(mask.rio.crs).total_bounds
            )
        mask = pad_xy(
            mask,
            minx=minx,
            miny=miny,
            maxx=maxx,
            maxy=maxy,
            constant_values=True,
            return_slice=False,
        )

        # then, for when the DEM is (at places) larger than the subbasins, we clip to the subbasins bounds
        mask: xr.DataArray = mask.isel(
            get_window(
                mask.x,
                mask.y,
                subbasins.to_crs(mask.rio.crs).total_bounds,
                buffer=100,
                raise_on_buffer_out_of_bounds=False,
            )
        )

        # set all values to True
        mask.values[:] = True

        # if the grid size multiplier is greater than 1, we need to aggregate the mask
        # accordingly. We first pad the mask to aligning it to the grid size multiplier,
        # resolution and origin, then coarsen it by the grid size multiplier
        if grid_size_multiplier > 1:
            mask = pad_to_grid_alignment(
                mask,
                grid_size_multiplier=grid_size_multiplier,
                constant_values=False,
            )
            mask = mask.coarsen(
                x=grid_size_multiplier,
                y=grid_size_multiplier,
                boundary="exact",
                coord_func="mean",
            ).reduce(np.max)
            mask.rio.write_transform(inplace=True)  # force recalculation of transform

        return mask

    def burn_and_align_subbasins(
        self, subbasins: gpd.GeoDataFrame, mask: xr.DataArray
    ) -> tuple[gpd.GeoDataFrame, xr.DataArray]:
        """Burns the subbasins into a raster aligned with the model mask.

        To ensure alignment with the model grid, the subbasins are first
        rasterized like the model mask, then vectorized back to polygons.

        Args:
            subbasins: A GeoDataFrame defining the subbasins of interest.
            mask: The model mask as an xarray DataArray.

        Returns:
            A tuple containing:
            - The burned subbasins as a GeoDataFrame.
            - The burned subbasins raster as an xarray DataArray aligned with the model mask.
        """
        subbasins.to_parquet(self.path / "subbasins_input.geoparquet")
        subbasins: gpd.GeoDataFrame = subbasins.to_crs(mask.rio.crs)
        subbasins_burned: xr.DataArray = rasterize_like(
            gdf=subbasins.reset_index(),  # ty:ignore[invalid-argument-type]
            column="COMID",
            raster=mask,
            dtype=np.int32,
            nodata=-1,
            all_touched=True,
        )
        assert isinstance(mask, xr.DataArray)

        subbasin_shapes = list(
            rasterio.features.shapes(
                subbasins_burned.values,
                transform=mask.rio.transform(),
                connectivity=8,
                mask=(subbasins_burned.values != -1),
            )
        )

        subbasin_features: list[dict[str, Any]] = [
            {"geometry": geom, "properties": {"COMID": int(value)}}
            for geom, value in subbasin_shapes
        ]
        subbasins: gpd.GeoDataFrame = gpd.GeoDataFrame.from_features(
            subbasin_features,
            crs=mask.rio.crs,
        ).set_index("COMID")  # ty:ignore[invalid-assignment]

        # combine subbasins with the same COMID
        subbasins = subbasins.dissolve(by=subbasins.index)  # ty:ignore[invalid-argument-type]

        subbasins_burned: xr.DataArray = clip_region(subbasins_burned, align=None)[0]

        # if y axis is descending (usually for geographical grids), flip it
        if subbasins_burned.y[-1] < subbasins_burned.y[0]:
            subbasins_burned: xr.DataArray = subbasins_burned.isel(
                y=slice(None, None, -1)
            )

        return subbasins, subbasins_burned

    def plot_rivers(self) -> None:
        """Plots the rivers and model domain boundary and saves to file."""
        fig, ax = plt.subplots(figsize=(10, 10))
        self.domain.boundary.plot(ax=ax, color="black")

        # in coastal areas, there may be no active rivers
        if not self.active_rivers.empty:
            self.active_rivers.plot(ax=ax, color="blue")
        plt.savefig(self.figures_path / "rivers.png")

    def calculate_outflow_conditions(self, area: gpd.GeoDataFrame) -> None:
        """Calculates outflow elevation and coordinates for all rivers.

        Determines the outflow point for each river (intersection with subbasins boundary
        for downstream-most rivers, or downstream endpoint for internal rivers)
        and retrieves the elevation at that point from the DEM.

        Rivers of the adjacent subbasins in the domain also get an outflow point where
        they leave the area, when their downstream river is outside the domain, so
        that water that spills into these subbasins can leave the model. Adjacent
        rivers that do not cross the area, or that have no outflow point in the model
        grid, get no outflow point.

        Args:
            area: A GeoDataFrame defining the area to consider for outflow point calculation.
                Typically the subbasins or model area boundary.

        Raises:
            ValueError: if the calculated outflow point is not a single point.
            ValueError: if the calculated outflow point is outside of the model grid,
                for rivers that are not in an adjacent subbasin.
        """
        # reset the outflow points, which may have been set in an earlier call with
        # another area
        self.rivers["outflow_elevation"] = np.nan
        self.rivers["outflow_point_xy"] = None
        self.rivers["is_outflow_boundary"] = False

        def export_diagnostics(
            outflow_point: Point | MultiPoint | GeometryCollection,
        ) -> None:
            write_zarr(
                self.mask,
                self.path / "debug_outflow_mask.zarr",
                crs=self.mask.rio.crs,
            )
            write_geom(self.rivers, self.path / "debug_rivers.geoparquet")
            write_geom(self.domain, self.path / "debug_region.geoparquet")

            outflow_gdf = gpd.GeoDataFrame({"geometry": [outflow_point]}, crs=self.crs)
            write_geom(outflow_gdf, self.path / "debug_outflow_point.geoparquet")

        area_union = area.union_all()
        boundary = area_union.boundary
        # 0.000008983 degrees is approximately 1 m
        one_meter: float = 0.000008983 if self.is_geographic else 1.0

        active_outflow_rivers: gpd.GeoDataFrame = self.active_rivers[
            get_outflow_subbasin_mask(self.active_rivers)  # any outflow river
            | (
                self.active_rivers["downstream_ID"] == -1
            )  # or river that flows into ocean
        ]
        if active_outflow_rivers.empty:
            raise ValueError(
                "No outflow rivers found in the model. Please check the river geometries and subbasins boundary."
            )
        # rivers of adjacent subbasins that flow out of the domain (or into the ocean)
        adjacent_outflow_rivers: gpd.GeoDataFrame = self.adjacent_rivers[
            ~self.adjacent_rivers["downstream_ID"].isin(self.domain.index)
        ]

        for river_idx, river in pd.concat(
            [active_outflow_rivers, adjacent_outflow_rivers]
        ).iterrows():
            downstream_river_idx = river["downstream_ID"]
            is_adjacent_river: bool = river_idx in adjacent_outflow_rivers.index
            if downstream_river_idx == -1 or is_adjacent_river:
                # For rivers that flow into the ocean, and rivers of adjacent subbasins,
                # the outflow point is where the river itself leaves the area.
                river = river.geometry

                # Last point of river
                end_point = Point(river.coords[-1])

                if area_union.covers(end_point):
                    # Compute nearest points between end_point and boundary
                    _, nearest_boundary_point = nearest_points(end_point, boundary)

                    # Extend river directly to that location
                    river = LineString(
                        list(river.coords) + [nearest_boundary_point.coords[0]]
                    )
                else:
                    # The river continues beyond the boundary. Extending it to the
                    # nearest boundary point would make the line double back on
                    # itself, so that moving "upstream" would go the wrong way
                    # (out of the region). Instead use the point where the river
                    # leaves the area for the last time.
                    nearest_boundary_point = select_river_exit_point(
                        river, area_union, minimum_length_inside=one_meter
                    )
                    if nearest_boundary_point is None:
                        if is_adjacent_river:
                            # the adjacent river is not in the area, so no water can
                            # leave through it
                            continue
                        nearest_boundary_point = select_most_downstream_point(
                            river, river.intersection(boundary)
                        )

                outflow_point = nearest_boundary_point

                if not isinstance(outflow_point, Point):
                    export_diagnostics(outflow_point)
                    raise ValueError(
                        "Calculated outflow point is not a single point. Please check the river geometries and subbasins boundary."
                    )

                outflow_col, outflow_row = coord_to_pixel(
                    (outflow_point.x, outflow_point.y),
                    self.mask.rio.transform().to_gdal(),
                )

                # due to floating point precision, the intersection point
                # may be just outside the model grid. We therefore check if the
                # point is outside the grid, and if so, move it 1 m upstream along the river
                iteration_count = 0
                is_in_model_grid: bool = True
                while not self.mask.values[outflow_row, outflow_col]:
                    # move outflow point 1 m upstream
                    outflow_point: Point | MultiPoint | GeometryCollection = (
                        river.interpolate(
                            line_locate_point(river, outflow_point) - one_meter
                        )
                    )
                    if not isinstance(outflow_point, Point):
                        # if the intersection is not a single point, select the most upstream point
                        outflow_point: Point = select_most_upstream_point(
                            river, outflow_point
                        )

                    outflow_col, outflow_row = coord_to_pixel(
                        (outflow_point.x, outflow_point.y),
                        self.mask.rio.transform().to_gdal(),
                    )
                    iteration_count += 1
                    self.logger.info(
                        f"Outflow point is outside of the model grid. Moving 1 m upstream along the river. Iteration {iteration_count}."
                    )
                    if (
                        iteration_count > 5
                        and not self.mask.values[outflow_row, outflow_col]
                    ):
                        export_diagnostics(outflow_point)
                        if is_adjacent_river:
                            # the model still has the outflow of its own rivers, so
                            # it can be built without this additional outflow
                            self.logger.warning(
                                f"The outflow point of river {river_idx} in an adjacent subbasin is outside of the model grid. This river gets no outflow boundary, so water that spills into its subbasin may not be able to leave the model there."
                            )
                            is_in_model_grid = False
                            break
                        self.logger.error(
                            "Outflow point is still outside the model grid after 5 iterations. This is unexpected, please check the river geometries and subbasins boundary."
                        )
                        # export original outflow point for debugging
                        gpd.GeoDataFrame(
                            [nearest_boundary_point], columns=["geometry"]
                        ).to_file(self.path / "debug_outflow_point_original.gpkg")
                        raise ValueError(
                            "Calculated outflow point is outside of the model grid. Please check the river geometries and subbasins boundary."
                        )

                if not is_in_model_grid:
                    continue

                # sea level for rivers that flow into the ocean. For other rivers, the
                # outflow elevation is set from the bed elevation once it is known.
                if downstream_river_idx == -1:
                    self.rivers.at[river_idx, "outflow_elevation"] = 0
                self.rivers.at[river_idx, "outflow_point_xy"] = np.array(
                    [
                        outflow_point.x,
                        outflow_point.y,
                    ],
                    dtype=np.float64,
                )
                self.rivers.at[river_idx, "is_outflow_boundary"] = True

            else:
                river = river.geometry
                assert isinstance(river, LineString)
                # extend the river geometry to include all downstream segments
                # up to coastal outflow
                while downstream_river_idx != -1:
                    downstream_river = self.rivers.loc[downstream_river_idx]
                    # combine the geometries to ensure intersection is found
                    river = LineString(
                        river.coords[:] + downstream_river.geometry.coords[:]
                    )
                    assert isinstance(river, LineString)
                    downstream_river_idx = downstream_river["downstream_ID"]

                outflow_point: Point | MultiPoint | GeometryCollection = (
                    river.intersection(boundary)
                )

                # while there is no intersection point, we elongate the river geometry to ensure it intersects with the boundary. \
                # Since there is no downstream river segment, we extend the last segment of the river
                if outflow_point.is_empty and downstream_river_idx == -1:
                    # Last point of river
                    end_point = Point(river.coords[-1])

                    # Compute nearest points between end_point and boundary
                    _, nearest_boundary_point = nearest_points(end_point, boundary)

                    # Extend river directly to that location
                    river = LineString(
                        list(river.coords) + [nearest_boundary_point.coords[0]]
                    )

                    outflow_point = nearest_boundary_point

                if not isinstance(outflow_point, Point):
                    export_diagnostics(outflow_point)
                    # if the intersection is not a single point, select the most upstream point
                    outflow_point: Point = select_most_upstream_point(
                        river, outflow_point
                    )

                outflow_col, outflow_row = coord_to_pixel(
                    (outflow_point.x, outflow_point.y),
                    self.mask.rio.transform().to_gdal(),
                )

                # due to floating point precision, the intersection point
                # may be just outside the model grid. We therefore check if the
                # point is outside the grid, and if so, move it 1 m upstream along the river
                if (
                    not (
                        0 <= outflow_row < self.mask.shape[0]
                        and 0 <= outflow_col < self.mask.shape[1]
                    )
                    or not self.mask.values[outflow_row, outflow_col]
                ):
                    # move outflow point 1 m upstream
                    outflow_point: Point | MultiPoint | GeometryCollection = (
                        river.interpolate(
                            line_locate_point(river, outflow_point) - one_meter
                        )
                    )
                    if not isinstance(outflow_point, Point):
                        # if the intersection is not a single point, select the most upstream point
                        outflow_point: Point = select_most_upstream_point(
                            river, outflow_point
                        )

                    outflow_col, outflow_row = coord_to_pixel(
                        (outflow_point.x, outflow_point.y),
                        self.mask.rio.transform().to_gdal(),
                    )

                    # if still outside the grid, raise error for boundary rivers
                    if not self.mask.values[outflow_row, outflow_col]:
                        export_diagnostics(outflow_point)
                        raise ValueError(
                            "Calculated outflow point is outside of the model grid. Please check the river geometries and subbasins boundary."
                        )

                self.rivers.at[river_idx, "outflow_point_xy"] = np.array(
                    [
                        outflow_point.x,
                        outflow_point.y,
                    ],
                    dtype=np.float64,
                )
                self.rivers.at[river_idx, "is_outflow_boundary"] = True

    def set_outflow_boundary_widths(self) -> None:
        """Sets the width of the outflow boundary of each river with an outflow point.

        Where the grid cell of the outflow point is low (e.g., in flat coastal areas),
        the water spreads out over a wide area, so that a narrow outflow boundary would
        hold it back. These outflow boundaries get the lowland width, the others the
        default width. The elevation of the grid (from the DEMs, before the rivers are
        burned) is used, as the outflow water level is only known after burning.

        Must be called after calculate_outflow_conditions, as it uses the outflow points.
        """
        self.rivers["outflow_boundary_width_m"] = np.nan
        elevation: TwoDArray = self.elevation.values
        for river_idx, river in self.rivers[
            self.rivers["is_outflow_boundary"]
        ].iterrows():
            outflow_col, outflow_row = coord_to_pixel(
                river["outflow_point_xy"],
                self.mask.rio.transform().to_gdal(),
            )
            outflow_cell_elevation_m: float = float(elevation[outflow_row, outflow_col])
            width_m: float = select_outflow_boundary_width(
                outflow_cell_elevation_m=outflow_cell_elevation_m,
                width_m=self.outflow_boundary_width_m,
                lowland_width_m=self.lowland_outflow_boundary_width_m,
                lowland_maximum_elevation_m=self.lowland_maximum_elevation_m,
            )
            self.rivers.at[river_idx, "outflow_boundary_width_m"] = width_m
            self.logger.info(
                f"Outflow boundary of river {river_idx}: {width_m:.0f} m wide "
                f"(grid elevation at the outflow point {outflow_cell_elevation_m:.1f} m)."
            )

    def setup_river_outflow_boundary(
        self,
    ) -> None:
        """Sets up river outflow boundary condition for the SFINCS model.

        Uses pre-calculated outflow points to set up boundary conditions for
        downstream-most rivers. The width of each outflow boundary is set by
        set_outflow_boundary_widths.
        """
        rivers_with_outflow_boundary = self.rivers[self.rivers["is_outflow_boundary"]]

        for river_idx, river in rivers_with_outflow_boundary.iterrows():
            outflow_point_xy = river["outflow_point_xy"]

            outflow_col, outflow_row = coord_to_pixel(
                outflow_point_xy,
                self.mask.rio.transform().to_gdal(),
            )

            outflow_mask: TwoDArrayBool = create_outflow_in_mask(
                self.mask.values,
                row=outflow_row,
                col=outflow_col,
                width_cells=(
                    math.ceil(
                        (
                            (
                                river["outflow_boundary_width_m"]
                                / self.estimated_cell_size_m
                            )
                            - 1
                        )
                        / 2
                    )
                    * 2
                    + 1
                ),
            )

            assert self.sfincs_model.grid_type == "regular"
            self.mask.values[outflow_mask] = SFINCS_WATER_LEVEL_BOUNDARY

    def setup_border_outflow_boundary(
        self,
        subbasins_burned: xr.DataArray,
        borders: gpd.GeoDataFrame,
        description: str,
    ) -> None:
        """Sets outflow boundary cells (SFINCS mask 3) along borders of the domain.

        The active cells on the outer edge of the domain along the borders (e.g., the
        coastline) become outflow boundary cells, through which water leaves the
        model (e.g., into the sea) but cannot enter it. Where the active area ends
        before the border (e.g., at dunes that are not part of the flood plain), its
        edge stays closed: water must not leave the model through higher ground. The
        borders are widened by one and a half cell, so that the cells on the edge of
        the domain are found although the borders do not follow the cell edges.
        The water level boundary cells of the river outflow are not changed.

        Must be called after the river outflow boundary is set up and before the
        boundary observation lines are set up.

        Args:
            subbasins_burned: The ID of the subbasin of each grid cell, aligned with
                the model mask, with -1 outside the domain.
            borders: Lines along the borders of the subbasins in the domain, indexed by
                subbasin ID.
            description: What the borders are, for the log message.
        """
        assert self.sfincs_model.grid_type == "regular"
        cell_size: float = abs(float(self.mask.rio.resolution()[0]))
        border_area: gpd.GeoDataFrame = gpd.GeoDataFrame(
            geometry=borders.to_crs(self.mask.rio.crs).buffer(1.5 * cell_size),
            crs=self.mask.rio.crs,
        )
        is_near_border: TwoDArrayBool = (
            rasterize_like(
                gdf=border_area,
                raster=self.mask,
                dtype=np.uint8,
                nodata=0,
                burn_value=1,
                all_touched=True,
            ).values
            == 1
        )
        subbasin_ids: TwoDArray = np.asarray(subbasins_burned.values)
        edge_cells: TwoDArrayBool = find_domain_edge_cells(
            mask=self.mask.values,
            in_domain=subbasin_ids != -1,
            can_be_edge=is_near_border,
        )
        self.mask.values[edge_cells] = SFINCS_OUTFLOW_BOUNDARY
        self.logger.info(
            f"Set {int(edge_cells.sum())} outflow boundary cells on {description} of "
            "the model domain."
        )

    def setup_boundary_observation_lines(self) -> None:
        """Sets up observation lines (cross-sections) along the boundary interface.

        Creates SFINCS cross-sections along the shared edges between active cells
        and boundary cells (water level and outflow boundary cells). Lines are
        oriented with active cells on the right and boundary cells on the left so
        that outflow is positive and inflow is negative.
        """
        is_boundary_cell: TwoDArrayBool = np.isin(
            self.mask.values,
            [SFINCS_WATER_LEVEL_BOUNDARY, SFINCS_OUTFLOW_BOUNDARY],
        )
        transform = self.mask.rio.transform()
        gdal_transform: tuple[float, float, float, float, float, float] = (
            transform.to_gdal()
        )
        dx: float = abs(float(transform.a))
        dy: float = abs(float(transform.e))

        active_polygon = unary_union(
            [
                shape(geom)
                for geom, _ in rasterio.features.shapes(
                    (self.mask.values == 1).astype(np.uint8),
                    mask=(self.mask.values == 1),
                    transform=transform,
                    connectivity=4,
                )
            ]
        )
        boundary_polygon = unary_union(
            [
                shape(geom)
                for geom, _ in rasterio.features.shapes(
                    is_boundary_cell.astype(np.uint8),
                    mask=is_boundary_cell,
                    transform=transform,
                    connectivity=4,
                )
            ]
        )

        shared_boundary = active_polygon.boundary.intersection(
            boundary_polygon.boundary
        )
        if isinstance(shared_boundary, LineString):
            raw_lines: list[LineString] = [shared_boundary]
        else:
            merged_lines = linemerge(
                [geom for geom in shared_boundary.geoms if isinstance(geom, LineString)]
            )
            raw_lines = (
                [merged_lines]
                if isinstance(merged_lines, LineString)
                else list(merged_lines.geoms)
            )

        oriented_lines: list[LineString] = []
        for line in raw_lines:
            coords = list(line.coords)
            x0, y0 = coords[0]
            x1, y1 = coords[1]
            seg_dx: float = x1 - x0
            seg_dy: float = y1 - y0
            seg_len: float = math.hypot(seg_dx, seg_dy)
            ux: float = seg_dx / seg_len
            uy: float = seg_dy / seg_len

            # Step half a cell along the first edge and half a cell to its left
            # to sample the adjacent pixel center on the left side of the line.
            left_x: float = x0 + 0.5 * (ux - uy) * dx
            left_y: float = y0 + 0.5 * (uy + ux) * dy
            col_left, row_left = coord_to_pixel((left_x, left_y), gdal_transform)

            # Reverse the line when the active cell is on the left so active cells
            # are always on the right (positive discharge = outflow).
            if self.mask.values[row_left, col_left] == 1:
                line = LineString(coords[::-1])
            oriented_lines.append(line)

        observation_lines: gpd.GeoDataFrame = gpd.GeoDataFrame(
            geometry=oriented_lines,
            crs=self.crs,
            index=pd.Index([f"boundary_{i + 1}" for i in range(len(oriented_lines))]),
        )
        self.sfincs_model.cross_sections.create(
            locations=observation_lines,
            merge=False,
        )

    def get_flood_plain(
        self, maximum_height_above_nearest_drainage_m: float = 10.0
    ) -> gpd.GeoDataFrame:
        """Returns the flood plain grid of the SFINCS model.

        Uses a two-stage approach:
        1. Calculate the Height Above Nearest Drainage (HAND) using the elevation
            grid and the river network and classify all cells with HAND less than
            maximum_height_above_nearest_drainage_m as flood plain. Picking a larger value leads to a larger flood
            plain and heavier simulation. Picking a lower value risks de-selecting some cells that
            may be flooded, but makes the flood simulations more efficient.
        2. Adds a buffer of minimum distance around rivers.

        Args:
            maximum_height_above_nearest_drainage_m: The maximum Height Above Nearest Drainage (HAND) value to consider as flood plain, in meters.

        Returns:
            The flood plain as a GeoDataFrame.
        """
        subbasins_raster: xr.DataArray = rasterize_like(
            gdf=self.domain,
            raster=self.elevation,
            dtype=np.uint8,
            nodata=0,
            burn_value=1,
            all_touched=True,
        ).astype(bool)

        # get a raster of all drainage cells (i.e., 0 HAND). We do so
        # by burning the rivers into a raster
        drainage_cells = rasterize_like(
            gdf=self.active_rivers.to_crs(self.elevation.rio.crs),
            raster=self.elevation,
            dtype=np.uint8,
            nodata=0,
            burn_value=1,
            all_touched=True,
        ).astype(bool)
        drainage_cells.attrs["_FillValue"] = None

        elevation = self.elevation.values.copy()

        # Fill depressions to ensure proper flow direction calculation
        elevation, d8 = fill_depressions(elevation, nodata=np.nan)
        flow_raster = pyflwdir.from_array(
            d8,
            transform=self.elevation.rio.transform(),
            latlon=self.is_geographic,
        )

        # also add all cells with large upstream from the DEM to the drainage cells
        # but only if those cells are within the subbasin raster
        upstream_area: TwoDArrayFloat64 = flow_raster.upstream_area(unit="m2")
        upstream_area[subbasins_raster.values == 0] = 0
        drainage_cells: xr.DataArray = drainage_cells | (
            upstream_area > 25_000_000
        )  # 25 km²

        # select areas that drain to the active rivers. We need
        # this layer to filter the HAND to select only HAND values that are draining to
        # the rivers of interest
        drains_to_active_rivers = xr.full_like(self.elevation, fill_value=0, dtype=bool)
        drains_to_active_rivers.values = (
            flow_raster.basins(idxs=np.where(drainage_cells.values.ravel() == 1)[0]) > 0
        )

        height_above_nearest_drainage = xr.full_like(
            self.elevation, np.nan, dtype=np.float32
        )
        height_above_nearest_drainage.values = flow_raster.hand(
            drain=drainage_cells.values, elevtn=elevation
        )
        height_above_nearest_drainage = xr.where(
            height_above_nearest_drainage != -9999.0,  # -9999 is the NaN value for HAND
            height_above_nearest_drainage,
            np.nan,
        )
        # Remove any HAND values for areas that do not drain to the subbasins of interest
        height_above_nearest_drainage = xr.where(
            drains_to_active_rivers, height_above_nearest_drainage, np.nan
        )

        # The flood plain is then finally only the areas that are below a maximum hand.
        # i.e., no floods on top of hills
        flood_plain: xr.DataArray = (
            height_above_nearest_drainage <= maximum_height_above_nearest_drainage_m
        )

        # Convert flood plain raster to vector
        flood_plain_geom = list(
            rasterio.features.shapes(
                flood_plain.astype(np.uint8),
                mask=flood_plain,
                connectivity=8,
                transform=flood_plain.rio.transform(recalc=True),
            ),
        )
        assert len(flood_plain_geom) > 0, "No flood plain geometries found"

        flood_plain_geom = gpd.GeoDataFrame.from_features(
            [{"geometry": geom[0], "properties": {}} for geom in flood_plain_geom],
            crs=flood_plain.rio.crs,
        )

        # add buffer around rivers to ensure connectivity
        river_buffer: gpd.GeoDataFrame = self.active_rivers.to_crs(self.utm_zone)
        river_buffer.geometry = river_buffer.geometry.buffer(
            self.outflow_boundary_width_m
        )
        river_buffer = river_buffer.to_crs(flood_plain_geom.crs).dissolve()

        flood_plain_geom: gpd.GeoDataFrame = pd.concat(
            [
                flood_plain_geom,
                river_buffer,
            ],
            ignore_index=True,
        )  # ty:ignore[invalid-assignment]
        return flood_plain_geom

    @property
    def mask(self) -> xr.DataArray:
        """Returns the mask grid of the SFINCS model.

        Returns:
            The mask grid as an xarray DataArray.
        """
        return self.sfincs_model.mask.data["mask"]

    @property
    def elevation(self) -> xr.DataArray:
        """Returns the elevation grid of the SFINCS model.

        Returns:
            The elevation grid as an xarray DataArray.
        """
        return self.sfincs_model.elevation.data["dep"]

    def check_active_cells_have_elevation(self) -> None:
        """Check that every active cell of the SFINCS grid has an elevation from the DEMs.

        Raises:
            ValueError: If active cells have no elevation, with their number and
                extent. Typical sources are DEM values removed by the DEM's ``zmin``
                (e.g. land below sea level) and gaps in the DEM coverage of the active
                area (e.g. holes between the subbasins that the mask fills).
        """
        is_active_without_elevation: xr.DataArray = self.elevation.isnull() & (
            self.mask > 0
        )
        number_of_cells: int = int(is_active_without_elevation.sum())
        if number_of_cells == 0:
            return
        cells: xr.DataArray = is_active_without_elevation.where(
            is_active_without_elevation, drop=True
        )
        x_name, y_name = self.elevation.rio.x_dim, self.elevation.rio.y_dim
        raise ValueError(
            f"{number_of_cells} active SFINCS cells have no elevation from the DEMs, "
            f"within x {float(cells[x_name].min()):.4f} to {float(cells[x_name].max()):.4f} "
            f"and y {float(cells[y_name].min()):.4f} to {float(cells[y_name].max()):.4f} "
            f"({self.elevation.rio.crs}). Check the DEMs (coverage, zmin) and the "
            "active area; elevation is not filled."
        )

    @property
    def crs(self) -> rasterio.crs.CRS:
        """Returns the coordinate reference system (CRS) of the SFINCS model.

        Returns:
            The CRS of the SFINCS model.
        """
        return self.elevation.rio.crs

    @property
    def shape(self) -> tuple[int, int]:
        """Returns the shape of the SFINCS model grid.

        Returns:
            The shape of the SFINCS model grid as a tuple (nrows, ncols).
        """
        return self.sfincs_model.mask.data["mask"].shape

    @property
    def is_geographic(self) -> bool:
        """Returns whether the SFINCS model uses a geographic coordinate system.

        Returns:
            True if the SFINCS model uses a geographic coordinate system, False otherwise.

        Raises:
            ValueError: if the CRS is not defined for the SFINCS model.
        """
        if self.sfincs_model.crs is None:
            raise ValueError("CRS is not defined for the SFINCS model.")
        return self.sfincs_model.crs.is_geographic

    @property
    def is_subgrid(self) -> bool:
        """Returns whether the SFINCS model uses subgrid mode.

        Returns:
            True if the SFINCS model uses subgrid mode, False otherwise.
        """
        return self.sfincs_model.config.data.sbgfile is not None

    @property
    def subgrid_tables_path(self) -> Path:
        """Returns the path to the subgrid tables (sfincs_subgrid.nc).

        Returns:
            Path to the subgrid tables.

        Raises:
            ValueError: If the model does not use subgrid mode.
        """
        if not self.is_subgrid:
            raise ValueError("This SFINCS model does not use subgrid mode.")
        return self.path / "sfincs_subgrid.nc"

    @property
    def subgrid_dem_path(self) -> Path:
        """Returns the path to the subgrid DEM file (dep_subgrid.tif).

        Returns:
            Path to the subgrid DEM file.

        Raises:
            ValueError: If the model does not use subgrid mode.
            FileNotFoundError: If the subgrid DEM file does not exist.
        """
        if not self.is_subgrid:
            raise ValueError("This SFINCS model does not use subgrid mode.")
        dem_path: Path = self.path / "subgrid" / "dep_subgrid.tif"
        if not dem_path.is_file():
            raise FileNotFoundError(f"Subgrid DEM file not found at {dem_path}")
        return dem_path

    @property
    def bed_elevation(self) -> xr.DataArray:
        """Returns the bed elevation grid of the SFINCS model.

        In subgrid mode, this is the minimum subgrid elevation in each cell (z_zmin).
        In non-subgrid mode, this is the burned cell elevation (dep).

        Returns:
            The bed elevation grid as an xarray DataArray.
        """
        if self.is_subgrid:
            # set when the model is built; read on first use when it is loaded
            if self._bed_elevation is None:
                self._bed_elevation = read_subgrid_bed_elevation(
                    self.subgrid_tables_path, self.mask
                )
            return self._bed_elevation
        return self.elevation

    @property
    def cell_area_m2(self) -> xr.DataArray:
        """Returns the area of a single cell in the SFINCS model grid in square meters.

        Returns:
            The area of a single cell in the SFINCS model grid in m².
        """
        if self.is_geographic:
            cell_area: xr.DataArray = xr.full_like(
                self.elevation, np.nan, dtype=np.float32
            )
            height, width = self.shape
            cell_area.values = calculate_cell_area_m2(
                self.elevation.rio.transform(), height, width
            )
            return cell_area
        else:
            return xr.full_like(
                self.elevation,
                fill_value=abs(
                    math.prod(self.sfincs_model.mask.data["mask"].rio.resolution())
                ),
                dtype=np.float32,
            )

    @property
    def estimated_cell_size_m(self) -> float:
        """Returns the estimated cell size of the SFINCS model grid in meters.

        For geographic coordinate systems, this is an approximate value based on the average
        cell area. For projected coordinate systems, this is the actual cell size.

        Returns:
            The estimated cell size of the SFINCS model grid in meters.
        """
        if self.is_geographic:
            assert isinstance(self.cell_area_m2, xr.DataArray)
            avg_cell_area: float = self.cell_area_m2.mean().item()
            estimated_cell_size: float = math.sqrt(avg_cell_area)
            return estimated_cell_size
        else:
            return math.sqrt(
                self.sfincs_model.mask.data["mask"].rio.resolution()[0]
                * self.sfincs_model.mask.data["mask"].rio.resolution()[1]
            )

    def prepare_elevation_list(
        self,
        DEMs: list[dict[str, Any]],
    ) -> list[dict[str, Any]]:
        """Filter and clip DEM datasets to the model domain for SFINCS.

        Args:
            DEMs: List of DEM configurations containing an 'elevation' dataset.

        Returns:
            List of cleaned, clipped DEM configurations with 'elevation' and 'da'.

        Raises:
            ValueError: If none of the provided DEMs overlap with the model domain.
        """
        # The DEMs are clipped to the model domain with a margin, so that active cells on the
        # border of the domain (coarse cells, the outflow boundary) have elevation.
        clip_area: gpd.GeoDataFrame = gpd.GeoDataFrame(
            geometry=[
                self.domain.to_crs(self.utm_zone).union_all().buffer(DEM_CLIP_MARGIN_M)
            ],
            crs=self.utm_zone,
        ).to_crs(self.domain.crs)

        DEMs_in_area_of_interest: list[dict[str, Any]] = []
        for raw_dem in DEMs:
            DEM: dict[str, Any] = raw_dem.copy()
            assert isinstance(DEM["elevation"], xr.Dataset), (
                "DEM must contain an 'elevation' key with an xarray Dataset"
            )
            # DEM bounds in the CRS of the domain (DEMs may be in a projected CRS)
            DEM_bounds = DEM["elevation"].rio.transform_bounds(self.domain.crs)
            domain_bounds = self.domain.total_bounds

            # check if any overlap between DEM and domain
            if not (
                DEM_bounds[0] <= domain_bounds[2]
                and DEM_bounds[2] >= domain_bounds[0]
                and DEM_bounds[1] <= domain_bounds[3]
                and DEM_bounds[3] >= domain_bounds[1]
            ):
                continue

            DEM.pop("name", None)
            DEM.pop("path", None)
            DEM.pop("fill_depressions", None)
            DEM.pop("coastal_only", None)
            DEM["reproj_method"] = "bilinear"

            clipped_da: xr.DataArray = clip_with_geometry(
                DEM["elevation"]["elevation"],
                clip_area.to_crs(DEM["elevation"].rio.crs),
                all_touched=True,
                drop=True,
            )
            DEM["da"] = clipped_da
            DEM["elevation"] = clipped_da.to_dataset(name="elevation")
            DEMs_in_area_of_interest.append(DEM)

        if not DEMs_in_area_of_interest:
            raise ValueError(
                "None of the provided DEMs overlap with the area of interest"
            )

        return DEMs_in_area_of_interest

    def assign_return_periods(
        self,
        rivers: gpd.GeoDataFrame,
        discharge_by_river: pd.DataFrame,
        return_periods: list[int | float],
        prefix: str = "Q",
        min_exceed: int = 20,
        nboot: int = 2000,
        fixed_shape: float | None = None,
        fixed_scale: float | None = None,
        p_value_threshold: float = 0.05,
        selection_strategy: str = "first_significant",
        write_figures: bool = False,
        output_directory: Path | None = None,
    ) -> gpd.GeoDataFrame:
        """Assign return periods to rivers using GPD-POT analysis.

        Based on https://doi.org/10.1002/2016WR019426

        Uses Generalized Pareto Distribution Peaks-Over-Threshold method with:
            - Daily maxima resampling from input time series
            - GPD-POT exceedance model fitting above threshold
            - Anderson-Darling bootstrap p-value threshold selection
            - Return level estimation for specified return periods

        Args:
            rivers: GeoDataFrame with river IDs that must be assigned a return period.
            discharge_by_river: Time series DataFrame with datetime index containing discharge data for all rivers (m³/s).
            return_periods: List of return periods in years to compute return levels for.
            prefix: Column prefix for output return level columns. Defaults to "Q".
            min_exceed: Minimum number of exceedances required for reliable GPD fit. Defaults to 30.
            nboot: Number of bootstrap samples for Anderson-Darling threshold selection. Defaults to 2000.
            fixed_shape: Value to fix the shape parameter (xi) (dimensionless). If None, it is fitted.
                Set to 0 to force a Gumbel (Exponential) distribution.
            fixed_scale: Value to fix the scale parameter (sigma) (dimensionless). If None, it is fitted.
            p_value_threshold: Anderson-Darling p-value threshold for threshold selection. Defaults to 0.05.
            selection_strategy: Strategy for selecting the best threshold.
                'first_significant': Selects the first threshold (ordered high-to-low) with p_ad > p_value_threshold.
                'best_fit': Evaluates all thresholds and selects the one with the highest p-value.
            write_figures: Whether to generate and save diagnostic figures for each river.
            output_directory: Directory to save the generated figures.

        Returns:
            GeoDataFrame with assigned return levels for each river and specified return periods.

        Raises:
            TypeError: If discharge series does not have a DatetimeIndex.
            ValueError: If return periods contain non-positive values.
        """
        assert isinstance(return_periods, list)
        if not all((isinstance(T, (int, float)) and T > 0) for T in return_periods):
            raise ValueError("All return periods must be positive numbers (years > 0).")
        return_periods_arr = np.asarray(return_periods, float)

        if write_figures and output_directory:
            output_directory.mkdir(parents=True, exist_ok=True)

        for idx in tqdm(
            rivers.index,
            total=len(rivers),
            desc="Return period estimation",
        ):
            discharge = discharge_by_river[idx].dropna()

            # If all values are zero, assign zeros
            if (discharge < 1e-10).all():
                self.logger.info(
                    f"Discharge all zero for river {idx}, assigning zeros."
                )
                for T in return_periods:
                    rivers.loc[idx, f"{prefix}_{T}"] = 0.0
                continue

            if not isinstance(discharge.index, pd.DatetimeIndex):
                raise TypeError(
                    f"Discharge series for river {idx} must have a DatetimeIndex."
                )

            model = ReturnPeriodModel(
                series=discharge,
                return_periods=return_periods_arr,
                min_exceed=min_exceed,
                nboot=nboot,
                fixed_shape=fixed_shape,
                fixed_scale=fixed_scale,
                p_value_threshold=p_value_threshold,
                selection_strategy=selection_strategy,
                logger=self.logger,
            )

            if write_figures and output_directory:
                fig = model.plot_diagnostics()
                fig.savefig(output_directory / f"return_period_river_{idx}.svg")
                plt.close(fig)

            for return_period, return_water_level in model.rl_table.set_index(
                "T_years"
            )["GPD_POT_RL"].items():
                rivers.loc[idx, f"{prefix}_{return_period}"] = return_water_level
        return rivers

    def estimate_discharge_for_return_periods(
        self,
        discharge_by_river: pd.DataFrame,
        rising_limb_hours: int = 72,
        return_periods: list[int | float] = [2, 5, 10, 20, 50, 100, 250, 500, 1000],
        p_value_threshold: float = 0.05,
        selection_strategy: str = "first_significant",
        fixed_shape: float | None = 0.0,
        write_figures: bool = False,
        hydrograph_shape: str = "triangular",
        shape_window_days: float = 3.5,
        shape_tolerance: float = 0.1,
    ) -> None:
        """Estimate discharge for specified return periods and create hydrographs.

        Args:
            discharge_by_river: pd.DataFrame containing the discharge data for each river.
            rising_limb_hours: number of hours for the rising limb of the hydrograph.
            return_periods: list of return periods for which to estimate discharge.
            p_value_threshold: Anderson-Darling p-value threshold for threshold selection. Defaults to 0.05.
            selection_strategy: Strategy for selecting the best threshold.
                'first_significant': Selects the first threshold (ordered high-to-low) with p_ad > p_value_threshold.
                'best_fit': Evaluates all thresholds and selects the one with the highest p-value.
            fixed_shape: Value to fix the shape parameter (xi) of the GPD. Set to 0.0 to force an
                Exponential (Gumbel) tail, or null to allow it to be fitted. Defaults to 0.0.
            write_figures: Whether to generate and save diagnostic figures.
            hydrograph_shape: Method used to build the hydrograph shape.
                ``'triangular'``: symmetric linear rise and fall (default).
                ``'direct'``: mean shape extracted from historical events near Q_N.
                ``'anchor'``: mean shape extracted from historical events near Q_2
                (always computed), then scaled to Q_N.
            shape_window_days: Days extracted before AND after the peak (total window = 2 × shape_window_days).
                Only used for ``'direct'`` and ``'anchor'``. Default 3.5 (→ ±3.5 days = 7 days total).
            shape_tolerance: Fractional tolerance (±) around anchor discharge
                used to identify events. Only used for ``'direct'`` and
                ``'anchor'``. Default 0.1 (±10%).

        Raises:
            ValueError: If ``hydrograph_shape`` is not one of ``'triangular'``,
                ``'direct'``, or ``'anchor'``.
            ValueError: If fewer than 3 historical events are found near the
                anchor discharge when using ``'direct'`` or ``'anchor'``.
        """
        if hydrograph_shape not in ("triangular", "direct", "anchor"):
            raise ValueError(
                f"Unknown hydrograph_shape '{hydrograph_shape}'. "
                "Choose 'triangular', 'direct', or 'anchor'."
            )

        recession_limb_hours: int = rising_limb_hours
        shape_window_hours: int = int(shape_window_days * 24)

        # For 'anchor' mode Q_2 is always needed as the reference discharge.
        # Add it to the GPD computation even if the user did not request RP=2.
        anchor_rp: int | float = 2
        return_periods_for_gpd: list[int | float] = list(return_periods)
        if hydrograph_shape == "anchor" and anchor_rp not in return_periods_for_gpd:
            return_periods_for_gpd = [anchor_rp] + return_periods_for_gpd

        # here we only select the rivers that have an upstream forcing point
        rivers_with_return_period: gpd.GeoDataFrame = self.active_rivers[
            ~self.active_rivers["is_downstream_outflow"]
        ].copy()

        rivers_with_return_period = self.assign_return_periods(
            rivers_with_return_period,
            discharge_by_river,
            return_periods=return_periods_for_gpd,
            p_value_threshold=p_value_threshold,
            fixed_shape=fixed_shape,
            selection_strategy=selection_strategy,
            write_figures=write_figures,
            output_directory=self.figures_path / "return_periods",
        )

        for return_period in return_periods:
            self.rivers[f"hydrograph_{return_period}"] = None

        figures_path = (
            self.figures_path / "hydrograph_shapes" if write_figures else None
        )

        for river_idx in rivers_with_return_period.index:
            discharge_series: pd.Series = discharge_by_river[river_idx]

            anchor_discharge: float | None = None
            if hydrograph_shape == "anchor":
                anchor_discharge = float(
                    rivers_with_return_period.at[river_idx, f"Q_{anchor_rp}"]
                )

            for return_period in return_periods:
                Q_N: float = float(
                    rivers_with_return_period.at[river_idx, f"Q_{return_period}"]
                )

                if hydrograph_shape == "triangular":
                    hydrograph_df: pd.DataFrame = create_hourly_hydrograph(
                        Q_N,
                        rising_limb_hours,
                        recession_limb_hours,
                    )
                elif hydrograph_shape == "direct":
                    hydrograph_df = create_hydrograph_from_discharge_shape(
                        discharge_series,
                        peak_discharge=Q_N,
                        anchor_discharge=Q_N,
                        window_hours=shape_window_hours,
                        tolerance=shape_tolerance,
                        output_path=figures_path,
                        river_idx=river_idx,
                        return_period=return_period,
                    )
                elif hydrograph_shape == "anchor":
                    assert anchor_discharge is not None
                    hydrograph_df = create_hydrograph_from_discharge_shape(
                        discharge_series,
                        peak_discharge=Q_N,
                        anchor_discharge=anchor_discharge,
                        window_hours=shape_window_hours,
                        tolerance=shape_tolerance,
                        output_path=figures_path,
                        river_idx=river_idx,
                        return_period=return_period,
                    )
                else:
                    raise ValueError(
                        f"Unknown hydrograph_shape '{hydrograph_shape}'. "
                        "Choose 'triangular', 'direct', or 'anchor'."
                    )

                hydrograph_dict: dict[str, Any] = {
                    time.isoformat(): Q.item()  # ty: ignore[missing-attribute]
                    for time, Q in hydrograph_df.iterrows()
                }
                self.rivers.at[river_idx, f"hydrograph_{return_period}"] = (
                    hydrograph_dict
                )

        export_rivers(self.path, self.rivers, postfix="_return_periods")

    @property
    def root(self) -> Path:
        """Gets the root directory for all SFINCS models.

        Returns:
            The path to the SFINCS model root directory.
        """
        return self._root

    def create_simulation(
        self,
        *args: Any,
        **kwargs: Any,
    ) -> SFINCSSimulation:
        """Sets forcing for a SFINCS model based on the provided parameters.

        Creates a new simulation directory and creteas a new sfincs model
        in that folder. Variables that do not change between simulations
        (e.g., grid, mask, etc.) are retained in the original model folder
        and inherited by the new simulation using relative paths.

        Args:
            *args: Positional arguments to pass to the SFINCSSimulation constructor.
            **kwargs: Keyword arguments to pass to the SFINCSSimulation constructor.

        Returns:
            An instance of SFINCSSimulation with the configured forcing.
        """
        sim: SFINCSSimulation = SFINCSSimulation(
            sfincs_root_model_path=self.root,
            sfincs_root_model_name=self.name,
            logger=self.logger,
            **kwargs,
        )
        sim.sfincs_root_model.elevation_list = self.elevation_list
        return sim

    def create_coastal_return_period_simulation(
        self,
        output_folder: Path,
        return_period: int,
        locations: gpd.GeoDataFrame,
        offset: xr.DataArray,
        sea_level_rise: pd.DataFrame | None = None,
        year: int | None = None,
    ) -> SFINCSSimulation:
        """
        Creates a SFINCS simulation with coastal water level forcing for a specified return period.

        It reads the coastal hydrograph timeseries and locations from pre-defined files, and sets the coastal water level forcing for the simulation.

        Args:
            output_folder: The folder containing the coastal hydrograph timeseries and locations.
            return_period: The return period for which to create the coastal simulation.
            locations: A GeoDataFrame containing the locations of water level forcing stations.
            offset: The offset to apply to the coastal water level forcing based on mean sea level topography.
            sea_level_rise: A DataFrame containing sea level rise data.
            year: The year for which to apply sea level rise adjustments.
        Returns:
            An instance of SFINCSSimulation configured with coastal water level forcing.
        Raises:
            ValueError: If sea level rise data is provided but the station is not found in the data for the specified year.
        """
        # prepare coastal timeseries and locations
        timeseries = pd.read_csv(
            output_folder
            / "hydrographs"
            / f"water_levels_spring_tide_hydrograph_rp{return_period:04d}.csv",
            index_col=0,
        )

        # apply sea level rise adjustment if provided
        if sea_level_rise is not None and year is not None:
            available_years = sea_level_rise.index.year  # ty:ignore[missing-attribute]
            min_available_year = available_years.min()
            max_available_year = available_years.max()
            # Clamp to the available sea level rise year range so out-of-range requests
            # use the nearest supported year instead of failing with an empty selection.
            year = min(max(year, min_available_year), max_available_year)
            year_mask = available_years == year
            if not year_mask.any():
                raise ValueError(f"No sea level rise data found for year {year}.")
            # select the first matching row; this results in a Series indexed by station ID
            sea_level_adjustment = sea_level_rise.loc[year_mask].iloc[0]
            # add the adjustment to the timeseries
            for station_id in timeseries.columns:
                if int(station_id) in sea_level_adjustment.index:
                    adjustment_value = sea_level_adjustment.loc[int(station_id)]
                    timeseries[station_id] += adjustment_value
                else:
                    raise ValueError(
                        f"Station ID {station_id} not found in sea level rise data for year {year}."
                    )
        # convert index to int
        # make a copy to avoid overwriting the original locations
        locations_copy = locations.copy()
        locations_copy.index = locations_copy.index.astype(int)

        timeseries.index = pd.to_datetime(timeseries.index, format="%Y-%m-%d %H:%M:%S")
        # convert columns to int
        timeseries.columns = timeseries.columns.astype(int)

        # Align timeseries columns with locations index
        timeseries = timeseries.loc[:, locations_copy.index]

        # now convert to incrementing integers starting from 0
        timeseries.columns = range(len(timeseries.columns))
        locations_copy.index = range(len(locations_copy.index))

        event = Event(
            kind="flood",
            name=get_return_period_simulation_name(return_period, coastal=True),
            start_time=timeseries.index[0],
            end_time=timeseries.index[-1],
            create_max_intensity_map=True,
        )

        simulation: SFINCSSimulation = self.create_simulation(event=event)

        # set coastal forcing model
        simulation.set_coastal_waterlevel_forcing(
            timeseries=timeseries, locations=locations_copy, offset=offset
        )
        return simulation

    @property
    def active_rivers(self) -> gpd.GeoDataFrame:
        """Returns a GeoDataFrame of rivers that are associated with the included subbasins.

        Returns:
            A GeoDataFrame of active rivers.
        """
        active_subbasin_ids = self.subbasins.index.tolist()
        return self.rivers[self.rivers.index.isin(active_subbasin_ids)]

    @property
    def adjacent_rivers(self) -> gpd.GeoDataFrame:
        """Returns a GeoDataFrame of rivers of the other subbasins in the domain.

        These rivers are in the model domain (e.g., adjacent subbasins), but are not
        forced.

        Returns:
            A GeoDataFrame of adjacent rivers.
        """
        return self.rivers[
            self.rivers.index.isin(self.domain.index)
            & ~self.rivers.index.isin(self.subbasins.index)
        ]

    @property
    def active_cells(self) -> xr.DataArray:
        """Returns a boolean mask of the active cells in the SFINCS model.

        Returns:
            A boolean mask of the active cells in the SFINCS model.
        """
        return self.sfincs_model.mask.data["mask"] == 1

    @property
    def inflow_rivers(self) -> gpd.GeoDataFrame:
        """Returns a GeoDataFrame of rivers that are inflow points to the model.

        Returns:
            A GeoDataFrame of rivers that are inflow rivers.
        """
        rivers: gpd.GeoDataFrame = self.rivers
        non_outflow_rivers: gpd.GeoDataFrame = rivers[
            (~rivers["is_downstream_outflow"])
            & (~rivers["is_further_downstream_outflow"])
        ]
        non_outflow_basins: gpd.GeoDataFrame = self.subbasins[
            self.subbasins.index.isin(non_outflow_rivers.index)
        ]
        inflow_rivers: gpd.GeoDataFrame = non_outflow_rivers[
            (non_outflow_rivers["downstream_ID"].isin(non_outflow_basins.index))
            & (~non_outflow_rivers.index.isin(non_outflow_basins.index))
        ]

        return inflow_rivers

    @property
    def non_inflow_rivers(self) -> gpd.GeoDataFrame:
        """Returns a GeoDataFrame of rivers that are not inflow points to the model.

        Returns:
            A GeoDataFrame of rivers that are not inflow rivers.
        """
        inflow_rivers: gpd.GeoDataFrame = self.inflow_rivers
        return self.rivers[~self.rivers.index.isin(inflow_rivers.index)]

    @property
    def headwater_rivers(self) -> gpd.GeoDataFrame:
        """Returns a GeoDataFrame of headwater rivers in the model.

        Returns:
            A GeoDataFrame of headwater rivers.
        """
        return self.rivers[self.rivers["maxup"] == 0]

    @property
    def has_inflow(self) -> bool:
        """Checks if the model has any inflow rivers.

        Returns:
            True if the model has inflow rivers, False otherwise.
        """
        return not self.inflow_rivers.empty

    @property
    def utm_zone(self) -> CRS:
        """Returns the UTM zone of the SFINCS model.

        Returns:
            The UTM zone as an integer.
        """
        centroid = self.subbasins.to_crs("EPSG:4326").union_all().centroid
        return get_utm_zone(centroid.y, centroid.x)

    @property
    def is_build_from_scratch(self) -> bool:
        """Checks if the SFINCS model was built or read from disk.

        Returns:
            True if the SFINCS model was built, False otherwise.
        """
        return self._is_build_from_scratch

    @is_build_from_scratch.setter
    def is_build_from_scratch(self, value: bool) -> None:
        """Sets the is_build_from_scratch property of the SFINCS model.

        Args:
            value: A boolean indicating if the SFINCS model was built.
        """
        self._is_build_from_scratch = value

    def get_simulation_path(self, simulation_name: str) -> Path:
        """Gets the folder of a simulation of this root model.

        Args:
            simulation_name: The name of the simulation.

        Returns:
            The path of the simulation folder. The folder is not created.
        """
        return self.path / "simulations" / simulation_name

    def has_completed_simulation(self, simulation_name: str) -> bool:
        """Checks whether a simulation of this root model has finished successfully.

        A simulation is considered finished when its `sfincs.log` reports that the
        simulation finished and ends with the closing message of SFINCS, and its
        `sfincs_map.nc` can be opened and contains at least one maximum water level
        (`zsmax` for subgrid models, `hmax` otherwise) output step. The log is
        needed because SFINCS already writes `sfincs_map.nc` with one maximum output
        step at the start of a simulation, so the map file of an interrupted
        simulation looks complete.

        The root model must be read (see `read`).

        Args:
            simulation_name: The name of the simulation.

        Returns:
            True if the simulation has finished, False otherwise.
        """
        simulation_path: Path = self.get_simulation_path(simulation_name)
        log_path: Path = simulation_path / "sfincs.log"
        if not log_path.is_file():
            return False
        log_lines: list[str] = [
            line.strip()
            for line in log_path.read_text(errors="replace").splitlines()
            if line.strip()
        ]
        if (
            not log_lines
            or "Closing off SFINCS" not in log_lines[-1]
            or not any("Simulation finished" in line for line in log_lines)
        ):
            self.logger.info(
                f"SFINCS simulation in {simulation_path} did not finish: {log_path} does not end with the closing message of SFINCS."
            )
            return False

        map_path: Path = simulation_path / "sfincs_map.nc"
        if not map_path.is_file():
            return False
        variable: str = "zsmax" if self.is_subgrid else "hmax"
        try:
            with xr.open_dataset(map_path, decode_times=False) as ds:
                return (
                    variable in ds.variables
                    and "timemax" in ds[variable].dims
                    and ds.sizes["timemax"] > 0
                )
        except (OSError, ValueError, RuntimeError) as error:
            self.logger.warning(f"Could not open {map_path}: {error}")
            return False

    def read_max_flood_depth_of_simulation(
        self,
        simulation_name: str,
        minimum_flood_depth: float | int,
        output_path: Path | None = None,
        output_pixels_per_cell: int | None = None,
    ) -> xr.DataArray:
        """Reads the maximum flood depth of an existing (finished) simulation.

        Unlike creating a `SFINCSSimulation`, this does not remove the simulation
        folder, so the output of an earlier run can be reused.

        Args:
            simulation_name: The name of the simulation.
            minimum_flood_depth: Minimum flood depth to consider [m]. Values below this
                threshold are set to zero.
            output_path: Zarr file to write the flood depth map to, or None (see
                `read_flood_depth`).
            output_pixels_per_cell: Number of pixels per grid cell along each axis of
                the flood depth map of subgrid models, or None for the resolution of
                the subgrid (see `read_flood_depth`).

        Returns:
            An xarray DataArray containing the maximum flood depth.
        """
        return read_flood_depth(
            model_root=self.path,
            simulation_root=self.get_simulation_path(simulation_name),
            method="max",
            minimum_flood_depth=minimum_flood_depth,
            end_time=None,
            logger=self.logger,
            mask=self.area_of_interest,
            output_path=output_path,
            output_pixels_per_cell=output_pixels_per_cell,
        )

    def cleanup(self) -> None:
        """Cleans up the SFINCS model directory."""
        shutil.rmtree(self.path, ignore_errors=True)

    def close(self) -> None:
        """Closes the SFINCS model and releases its data from memory.

        Cached rivers, subbasins, domain and area of interest are also released. The model
        can be read again from disk with `read`.
        """
        if self._sfincs_model is not None:
            self._sfincs_model.close()
            self._sfincs_model = None
        for attribute in ("_rivers", "_subbasins", "_domain", "_area_of_interest"):
            self.__dict__.pop(attribute, None)

    def __enter__(self) -> SFINCSRootModel:
        """Enters the context of the SFINCS simulation.

        Returns:
            The SFINCSSimulation instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exits the context of the SFINCS simulation."""
        self.close()


class MultipleSFINCSSimulations:
    """Manages multiple SFINCS simulations as a single entity."""

    def __init__(self, simulations: list[SFINCSSimulation]) -> None:
        """Simulates running multiple SFINCS simulations as one.

        Args:
            simulations: A list of SFINCSSimulation instances to manage together.
        """
        self.simulations = simulations

    def run(
        self,
        gpu: bool | str = "auto",
    ) -> None:
        """Runs all contained SFINCS simulations.

        Args:
            gpu: Whether to use GPU acceleration for the simulations. Can be
                True, False, or 'auto' to automatically detect GPU availability.
        """
        for simulation in self.simulations:
            simulation.run(gpu=gpu)

    def read_max_flood_depth(
        self,
        minimum_flood_depth: float | int,
        output_path: Path,
        output_pixels_per_cell: int | None = None,
    ) -> xr.DataArray:
        """Reads the maximum flood depth map from the simulation output.

        Args:
            minimum_flood_depth: Minimum flood depth to consider in the output.
            output_path: Zarr file to write the (merged) maximum flood depth to.
            output_pixels_per_cell: Number of pixels per grid cell along each axis of
                the flood depth map of subgrid models, or None for the resolution of
                the subgrid (see `read_flood_depth`).

        Returns:
            An xarray DataArray containing the maximum flood depth, read lazily
                from `output_path`.

        Raises:
            ValueError: If no simulations are available to read flood depth from.
        """
        if not self.simulations:
            raise ValueError("No simulations available to read flood depth from.")

        if len(self.simulations) == 1:
            rp_map: xr.DataArray = self.simulations[0].read_max_flood_depth(
                minimum_flood_depth,
                output_path=output_path,
                output_pixels_per_cell=output_pixels_per_cell,
            )
            assert rp_map.rio.crs is not None
            return rp_map

        # The (subgrid-resolution) flood maps can be much larger than the memory.
        # Each map is therefore written to a (sparse) zarr file, after which the
        # maps are merged chunk by chunk into the output file.
        with tempfile.TemporaryDirectory(
            dir=self.simulations[0].path.parent, prefix="merge_max_flood_depth_"
        ) as tmp_dir:
            tiles: list[ZarrRaster] = []
            for i, simulation in enumerate(self.simulations):
                tile_path: Path = Path(tmp_dir) / f"{i}.zarr"
                simulation_max_flood_depth: xr.DataArray = (
                    simulation.read_max_flood_depth(
                        minimum_flood_depth,
                        output_path=tile_path,
                        output_pixels_per_cell=output_pixels_per_cell,
                    )
                )
                # DataArrays with a cached .rio accessor form a reference cycle, so
                # they are only freed by the cyclic garbage collector.
                del simulation_max_flood_depth
                gc.collect()
                tiles.append(ZarrRaster(tile_path))

            rp_map = merge_rasters_max_to_zarr(
                tiles, output_path, logger=self.simulations[0].logger
            )

        assert rp_map.rio.crs is not None

        return rp_map

    def cleanup(self) -> None:
        """Cleans up all simulation directories."""
        for simulation in self.simulations:
            simulation.cleanup()


class SFINCSSimulation:
    """A SFINCS simulation with specific forcing and configuration.

    Created fro m a SFINCSRootModel instance which already contains the constant parts of the model.
    """

    inflow_was_set: bool
    sfincs_model: SfincsModel
    sfincs_root_model: SFINCSRootModel
    total_runoff_volume_m3: float
    total_discharge_volume_m3: float
    total_initial_water_volume_m3: float

    def __init__(
        self,
        event: Event,
        sfincs_root_model_path: Path,
        sfincs_root_model_name: str,
        logger: logging.Logger,
        spinup_seconds: int = 86400,
        write_figures: bool = False,
        flood_map_output_interval_seconds: int | None = None,
    ) -> None:
        """Initializes a SFINCSSimulation with specific forcing and configuration.

        Args:
            event: The event for which to run the simulation.
            sfincs_root_model_path: Path to the root SFINCS model directory.
            sfincs_root_model_name: Name of the root SFINCS model.
            logger: A logging.Logger instance for logging messages.
            spinup_seconds: The number of seconds to use for model spin-up. Defaults to 86400 (1 day).
            write_figures: Whether to generate and save figures for the model. Defaults to False.
            flood_map_output_interval_seconds: The interval in seconds at which to output flood maps. Defaults to None (15 minutes).
                None means no output.

        Raises:
            ValueError: If flood_map_output_interval_seconds is not None when exporting final intensity.
        """
        self.logger = logger
        self.event = event
        self.write_figures = write_figures

        # Read a new independent instance of the SFINCS model to avoid shared state
        self.sfincs_root_model = SFINCSRootModel(
            root=sfincs_root_model_path, name=sfincs_root_model_name, logger=self.logger
        ).read()

        self.cleanup()

        sfincs_model = self.sfincs_root_model.sfincs_model
        if sfincs_model is None:
            raise ValueError("SFINCS model is not initialized in the root model.")

        sfincs_model.root.set(self.path, mode="w+")

        if event.export_final_intensity:
            if flood_map_output_interval_seconds is not None:
                raise ValueError(
                    "flood_map_output_interval_seconds must be None when exporting final intensity."
                )
            if (
                self.event.start_time.microsecond != 0
                or self.event.end_time.microsecond != 0
            ):
                raise ValueError(
                    "Event start and end times must be rounded to the nearest second when exporting final intensity."
                )

            # Here, we need to export the final flood map at the end of the simulation,
            # so we set the output interval to the total simulation duration.
            flood_map_output_interval_seconds = int(
                (self.event.end_time - self.event.start_time).total_seconds()
            )
        else:
            if flood_map_output_interval_seconds is None:
                flood_map_output_interval_seconds = 999999999  # Very large number to effectively disable intermediate flood map outputs

        sfincs_model.config.update(
            alpha=0.7,  # CFL-condition reduction (0.1-0.75; SFINCS default 0.5). 0.7 is stable in our tests and allows larger time steps; decrease for additional numerical stability
            # h73table=1,  # use h^(7/3) table for friction calculation. This is slightly less accurate but up to 30% faster, disabled by default. Enabling this may cause instability issues in the GPU runs, so use with caution.
            nc_deflate_level=9,  # compression level for netcdf output files (0-9)
            tspinup=spinup_seconds,  # spinup time in seconds
            dtmapout=flood_map_output_interval_seconds,  # output interval for flood maps in seconds
            dtmaxout=999999999,  # only report max flood depth at the end of the simulation
            tref=to_sfincs_datetime(
                self.event.start_time
            ),  # reference time for the simulation
            tstart=to_sfincs_datetime(self.event.start_time),  # simulation start time
            tstop=to_sfincs_datetime(self.event.end_time),  # simulation end time
            **make_relative_paths(
                sfincs_model.config.data, model_root=self.root_path, new_root=self.path
            ),
        )
        sfincs_model.config.write()

        self.sfincs_model = sfincs_model

        # Track total volumes added via forcings (for water balance debugging)
        self.total_runoff_volume_m3: float = 0.0
        self.total_discharge_volume_m3: float = 0.0
        self.total_initial_water_volume_m3: float = 0.0

        self.set_river_outflow_boundary_condition()

        self.inflow_was_set = False

    def print_forcing_volume(self) -> None:
        """Print all forcing volumes for debugging the water balance."""
        msg: str = (
            f"SFINCS Forcing volumes: runoff={int(self.total_runoff_volume_m3)} m3, "
            f"discharge={int(self.total_discharge_volume_m3)} m3, "
            f"initial_water={int(self.total_initial_water_volume_m3)} m3"
        )
        self.logger.info(msg)

    def set_coastal_waterlevel_forcing(
        self,
        locations: gpd.GeoDataFrame,
        timeseries: pd.DataFrame,
        buffer: int = 100_000,
        offset: xr.DataArray | None = None,
    ) -> None:
        """Sets up coastal water level forcing for the SFINCS model from a timeseries.

        Args:
            locations: A GeoDataFrame containing the locations of the water level forcing points.
            timeseries: A DataFrame containing the water level timeseries for each node.
                The columns should match the index of the locations GeoDataFrame.
            buffer: Buffer distance in meters to extend the model domain for coastal forcing points.
            offset: The offset of water levels based on the m
        """
        # select only locations that are in the model
        self.sfincs_model.water_level.create(
            locations=locations,
            timeseries=timeseries,
            buffer=buffer,
            offset=offset,  # ty:ignore[invalid-argument-type]
        )
        self.sfincs_model.water_level.write()
        self.sfincs_model.config.write()

        if self.write_figures:
            fig, _ = self.sfincs_model.plot_forcing(
                fn_out=str(self.figures_path / "forcing.png")
            )
            plt.close(fig)
            fig, _ = self.sfincs_model.plot_basemap(
                fn_out=str(self.figures_path / "basemap.png"),
            )
            plt.close(fig)

    def set_river_outflow_boundary_condition(self) -> None:
        """Sets up river outflow boundary condition for the SFINCS model.

        We use the pre-calculated outflow elevations from the root model
        to set constant water level boundary conditions at the river outflow points.

        Raises:
            ValueError: If the mask has no water level boundary cells.
        """
        outflow_points: gpd.GeoDataFrame = self.sfincs_root_model.rivers[
            ~self.sfincs_root_model.rivers["outflow_point_xy"].isna()
        ].copy()
        if not outflow_points.empty:
            outflow_points["geometry"] = outflow_points["outflow_point_xy"].apply(
                lambda xy: Point(xy[0], xy[1])
            )
            outflow_points.index = range(1, len(outflow_points) + 1)

            # Create DataFrame with constant water level for each outflow point
            elevation_time_series_constant: pd.DataFrame = pd.DataFrame(
                data=outflow_points["outflow_elevation"].to_dict(),
                index=pd.date_range(
                    start=self.event.start_time, end=self.event.end_time, freq="h"
                ),
            )

            if not (self.sfincs_model.grid.mask == 2).any():
                raise ValueError(
                    "No water level boundary cells (mask = 2) in the SFINCS mask."
                )
            # We call `water_level.set` directly instead of `water_level.create`.
            # `create` first drops locations more than 5 km from the boundary
            # cells (mask = 2), and to do so it converts the entire mask to
            # polygons, which takes minutes for large grids. That filter is not
            # needed here: the outflow points are on boundary cells by
            # construction, so it would never drop any. Apart from that filter,
            # `create` does the same as the `set` call and two config lines below.
            self.sfincs_model.water_level.set(
                df=elevation_time_series_constant,
                gdf=outflow_points.to_crs(self.sfincs_model.crs),
            )
            self.sfincs_model.config.set("bndfile", "sfincs.bnd")
            self.sfincs_model.config.set("bzsfile", "sfincs.bzs")
            self.sfincs_model.water_level.write()

    def set_river_inflow(self, discharge_by_river: pd.DataFrame) -> None:
        """
        Sets up river inflow boundary conditions for the SFINCS model.

        Here, we use negative indices to indicate inflow boundaries, so that they are
        separate from the runoff generated in the model domain.

        Args:
            discharge_by_river: A DataFrame containing the discharge timeseries for each inflow river.
                The columns should match the index of the inflow rivers GeoDataFrame.
        """
        nodes: gpd.GeoDataFrame = self.sfincs_root_model.inflow_rivers.copy()
        nodes["geometry"] = nodes["geometry"].apply(
            get_end_point
        )  # most downstream point of the river segment

        timeseries: pd.DataFrame = discharge_by_river[nodes.index]

        nodes.index = [-idx for idx in nodes.index]  # SFINCS negative index for inflow
        timeseries.columns = [
            -col for col in timeseries.columns
        ]  # SFINCS negative index for inflow
        self.set_discharge_forcing_from_nodes(
            nodes=nodes,
            timeseries=timeseries,
        )
        self.inflow_was_set = True

    def set_discharge_forcing_from_nodes(
        self, nodes: gpd.GeoDataFrame, timeseries: pd.DataFrame
    ) -> None:
        """Sets up discharge forcing for the SFINCS model from specified nodes (locations) and timeseries.

        Args:
            nodes: A GeoDataFrame containing the locations of the discharge forcing points.
                The index should start at 1 and be consecutive (1, 2, 3, ...).
            timeseries: A DataFrame containing the discharge timeseries for each node.
                The columns should match the index of the nodes GeoDataFrame.

        Raises:
            ValueError: If forcing locations are outside the active model area.
        """
        assert set(timeseries.columns) == set(nodes.index)

        if self.sfincs_model.discharge_points.nr_points > 0:
            assert not np.isin(
                nodes.index, self.sfincs_model.discharge_points.data.index.values
            ).any(), "This forcing would overwrite existing discharge forcing points"

        reprojected_nodes = nodes.to_crs(self.sfincs_model.crs)
        x_points: xr.DataArray = xr.DataArray(
            reprojected_nodes.geometry.x,
            dims="points",
        )
        y_points: xr.DataArray = xr.DataArray(
            reprojected_nodes.geometry.y,
            dims="points",
        )

        in_masked_area: xr.DataArray = self.sfincs_model.mask.data["mask"].sel(
            x=x_points,
            y=y_points,
            method="nearest",
        )
        if not (in_masked_area > 0).all():
            raise ValueError("Some forcing locations are outside the active model area")

        nodes.index.name = None  # SFINCS expects the index to be unnamed
        # SFINCS >= 2.5.0 splits src lines on whitespace and rejects more than 3 tokens per line,
        # so names must not contain spaces (hydromt-sfincs 2.0.0 still defaults to "Point 001").
        # TODO: remove once https://github.com/Deltares/hydromt_sfincs/pull/439 ("Point_001"
        # default names) is merged and included in the hydromt-sfincs version we pin.
        nodes = nodes.copy()
        nodes["name"] = [f"point_{node_index}" for node_index in nodes.index]
        # We call `discharge_points.set` directly instead of `discharge_points.create`.
        # `create` first drops locations outside the model region, and to get that
        # region it converts the entire mask to polygons, which is slow for large
        # grids. That filter is not needed here: the check above already ensures
        # every location lies in an active cell, so it would never drop any. Apart
        # from that filter, `create` does the same as the `set` call and two config
        # lines below.
        self.sfincs_model.discharge_points.set(
            df=timeseries.reindex(nodes.index, axis=1),
            gdf=nodes.to_crs(self.sfincs_model.crs),
            merge=True,
        )
        self.sfincs_model.config.set("srcfile", "sfincs.src")
        self.sfincs_model.config.set("disfile", "sfincs.dis")

        self.sfincs_model.discharge_points.write()
        self.sfincs_model.config.write()

        # the last timestep will not be used in SFINCS because it is the end time, which is why we
        # discard it
        self.total_discharge_volume_m3 += (
            timeseries[:-1].sum(axis=1)
            * cast(
                pd.TimedeltaIndex, timeseries.index[1:] - timeseries.index[:-1]
            ).total_seconds()
        ).sum()

        self.print_forcing_volume()

        if self.write_figures:
            fig, _ = self.sfincs_model.plot_basemap(
                fn_out=str(self.figures_path / "src_points_check.png"),
            )
            plt.close(fig)
            fig, _ = self.sfincs_model.plot_forcing(
                fn_out=str(self.figures_path / "forcing.png")
            )
            plt.close(fig)

    def set_accumulated_runoff_forcing(
        self,
        runoff_m: xr.DataArray,
        river_network: FlwdirRaster,
        river_ids: TwoDArrayInt32,
        river_ids_no_waterbodies_removed: TwoDArrayInt32,
        basin_ids: TwoDArrayInt32,
        upstream_area: TwoDArrayFloat32,
        cell_area: TwoDArrayFloat32,
    ) -> None:
        """Sets up accumulated runoff forcing for the SFINCS model.

        This function accumulates the runoff from the provided runoff grid to the river network
        and sets it as discharge forcing for the SFINCS model. For each river cell in the low-resolution
        runoff grid, the upstream area is determined and the runoff from all cells in that upstream
        area is accumulated to the river cell. The accumulated discharge is then set as forcing
        for the SFINCS model.

        In some cases, the upstream area of the most upstream low-res river point is larger than the
        upstream area of the most upstream high-res river point. This means that the runoff
        would be added further downstream. To avoid this, we check if this is the case, and if so,
        we scale the upstream area of the low-res river points to match the upstream area of the
        most upstream high-res river point.

        Args:
            runoff_m: xarray DataArray containing runoff values in m per time step.
            river_network: FlwdirRaster representing the river network flow directions.
            river_ids: 2D numpy array of river segment IDs for each cell in the grid.
            river_ids_no_waterbodies_removed: 2D numpy array of river segment IDs for each cell in the grid, without water bodies removed.
            basin_ids: 2D numpy array of basin IDs for each cell in the grid.
            upstream_area: 2D numpy array of upstream area values for each cell in the grid.
            cell_area: 2D numpy array of cell area values for each cell in the grid.
        """
        INFLOW_MULTIPLICATION_FACTOR = 100000

        # select only the time range needed
        runoff_m: xr.DataArray = runoff_m.sel(
            time=slice(self.event.start_time, self.event.end_time)
        )

        # mask out all basins that are not active in the model
        active_rivers = self.sfincs_root_model.active_rivers[
            ~self.sfincs_root_model.active_rivers["is_downstream_outflow"]
        ]
        mask: TwoDArrayBool = np.isin(basin_ids, active_rivers.index)
        runoff_m = xr.where(mask, runoff_m, 0.0)  # set runoff to 0 outside model basins
        river_ids_no_waterbodies_removed = np.where(
            mask, river_ids_no_waterbodies_removed, -1
        )  # set river IDs to -1 outside model basins

        # first, we want to create unique IDs for each river cell. To allow us to map
        # it back to the original river segment, we create IDs as follows:
        # inflow_ID = river_segment_ID * INFLOW_MULTIPLICATION_FACTOR + offset
        # where offset is a number from 0 to N-1, with N being the number of cells in the river segment
        inflow_IDs = np.full_like(river_ids_no_waterbodies_removed, -1, dtype=np.int64)
        xy_per_river_segment = value_indices(
            river_ids_no_waterbodies_removed, ignore_value=-1
        )
        for ID, (ys, xs) in xy_per_river_segment.items():
            assert len(ys) < INFLOW_MULTIPLICATION_FACTOR - 2, (
                f"River segment has more than {INFLOW_MULTIPLICATION_FACTOR - 2} cells, which is not supported. "
                "Increase the multiplication factor in the inflow ID calculation."
            )

            river_upstream_area = upstream_area[ys, xs]
            up_to_downstream_ids = np.argsort(river_upstream_area)

            ys_up_to_down: npt.NDArray[np.int64] = ys[up_to_downstream_ids]
            xs_up_to_down: npt.NDArray[np.int64] = xs[up_to_downstream_ids]

            for i in range(len(ys_up_to_down)):
                inflow_ID: np.int64 = np.int64(ID) * np.int64(
                    INFLOW_MULTIPLICATION_FACTOR
                ) + np.int64(i)
                assert inflow_ID < 9_223_372_036_854_775_807, (
                    "Inflow ID exceeds maximum int64 value."
                )
                inflow_IDs[ys_up_to_down[i], xs_up_to_down[i]] = inflow_ID

        river_cells: TwoDArrayBool = inflow_IDs != -1
        river_ids_mapping: ArrayInt64 = inflow_IDs[river_cells]

        reservoir_cells: TwoDArrayBool = (river_ids_no_waterbodies_removed != -1) & (
            ~river_cells
        )

        # starting from each river cell, create an upstream basin map for which
        # the discharge will be accumulated
        # .basins() must have river IDs starting from 1, so we use IDs from 1 to N + 1
        # then, we subtract 1 to make it zero based again
        idxs = np.where(river_cells.ravel())[0]
        subbasins: ArrayInt64 = river_network.basins(
            idxs=idxs,
            ids=np.arange(1, idxs.size + 1, step=1, dtype=np.int64),
        )[mask]
        assert not (subbasins == 0).any()
        subbasins -= (
            1  # make zero based. -1 is now used for areas without upstream river cells
        )

        timestep_size: xr.DataArray = runoff_m.time.diff(dim="time").astype(
            "timedelta64[s]"
        )
        # confirm that timestep size is constant
        assert (timestep_size == timestep_size[0]).all()
        timestep_size_seconds: int = timestep_size[0].item().seconds

        # get the generated discharge in m3/s for each cell
        generated_discharge_m3_per_s: xr.DataArray = (
            runoff_m * cell_area / timestep_size_seconds
        )

        # accumulate generated discharge for each river cell
        accumulated_generated_discharge_m3_per_s = np.apply_along_axis(
            func1d=lambda x: np.bincount(subbasins, weights=x),
            axis=1,
            arr=generated_discharge_m3_per_s.values[:, mask],
        )
        assert (
            accumulated_generated_discharge_m3_per_s.shape[1] == river_ids_mapping.size
        )
        assert accumulated_generated_discharge_m3_per_s.shape[1] == river_cells.sum()

        # Initialize an empty dictionary to collect time series columns
        timeseries: dict[int, np.ndarray] = {}

        inflow_IDs_gdf: list[int] = []
        nodes: list[Point] = []

        for mapped_idx in range(accumulated_generated_discharge_m3_per_s.shape[1]):
            inflow_idx: int = river_ids_mapping[mapped_idx]

            # find the original river segment and offset
            river_ID = inflow_idx // INFLOW_MULTIPLICATION_FACTOR
            inflow_offset = inflow_idx % INFLOW_MULTIPLICATION_FACTOR

            river: gpd.GeoSeries = self.sfincs_root_model.rivers.loc[river_ID]

            # confirm we have the correct inflow point
            xy_low_res = river["hydrography_xy_no_waterbodies_removed"][inflow_offset]
            assert inflow_IDs[xy_low_res[1], xy_low_res[0]] == inflow_idx

            # find the high-res location corresponding to the low-res inflow point
            hydrography_upstream_area_m2 = river[
                "hydrography_upstream_area_m2_no_waterbodies_removed"
            ]
            hydrography_high_res_upstream_area_m2 = river[
                "hydrography_high_res_upstream_area_m2"
            ]

            if hydrography_upstream_area_m2.size > 2:
                upstream_area_low_res_normalized = (
                    hydrography_upstream_area_m2[inflow_offset]
                    - hydrography_upstream_area_m2[0]
                ) / (hydrography_upstream_area_m2[-1] - hydrography_upstream_area_m2[0])
                hydrography_high_res_upstream_area_m2_normalized = (
                    hydrography_high_res_upstream_area_m2
                    - hydrography_high_res_upstream_area_m2[0]
                ) / (
                    hydrography_high_res_upstream_area_m2[-1]
                    - hydrography_high_res_upstream_area_m2[0]
                )

                closest_upstream_area_index: np.int64 = np.argmin(
                    np.abs(
                        hydrography_high_res_upstream_area_m2_normalized
                        - upstream_area_low_res_normalized
                    )
                )
            else:
                # When not represented in the low-res hydrology or just one cell,
                # we just use the headwater point
                closest_upstream_area_index: np.int64 = np.int64(0)

            hydrography_high_res_lons_lats = river["hydrography_high_res_lons_lats"]

            discharge_m3_per_s = accumulated_generated_discharge_m3_per_s[:, mapped_idx]

            # we want the runoff to start at the headwater of the river. However, sometimes due to
            # the low resolution hydrology, it is inherent that sometimes the inflow point is not at the headwater
            # but somewhere downstream. In that case, we need to add an additional inflow point at the headwater
            # and scale the discharge accordingly, based on the upstream area at the headwater and the upstream area.
            # We then place the normal inflow point at the closest high-res point, but with the discharge reduced accordingly.
            if (
                inflow_offset == 0  # check if this is the most upstream low-res point
                and closest_upstream_area_index
                != 0  # check if the closest high-res point is not the high-res headwater point
                and river["maxup"] == 0  # check if this river is a headwater river
            ):
                # create an additional inflow point at the headwater
                lon_headwater, lat_headwater = hydrography_high_res_lons_lats[0]
                nodes.append(Point(lon_headwater, lat_headwater))

                # for the index, we create a unique index based on the river ID. The headwater point
                # will always have offset INFLOW_MULTIPLICATION_FACTOR - 1 which will not
                # collide with any other inflow point
                headwater_idx: int = (
                    river_ID * INFLOW_MULTIPLICATION_FACTOR
                    + INFLOW_MULTIPLICATION_FACTOR
                    - 1
                )
                inflow_IDs_gdf.append(headwater_idx)

                # find the upstream areas of both the low-res downstream point
                # and the high-res headwater point
                upstream_area_downstream_point_m2: float = (
                    hydrography_high_res_upstream_area_m2[closest_upstream_area_index]
                )
                upstream_area_headwater_point_m2: float = (
                    hydrography_high_res_upstream_area_m2[0]
                )

                # scale the discharge based on the upstream areas
                headwater_discharge_m3_per_s = (
                    discharge_m3_per_s
                    * upstream_area_headwater_point_m2
                    / upstream_area_downstream_point_m2
                )

                # Store headwater discharge in dictionary
                timeseries[headwater_idx] = headwater_discharge_m3_per_s

                # reduce the discharge at the downstream point accordingly
                discharge_m3_per_s = discharge_m3_per_s - headwater_discharge_m3_per_s

            # get the lon lat of the closest high-res point
            lon, lat = hydrography_high_res_lons_lats[closest_upstream_area_index]

            # add the normal inflow point
            nodes.append(Point(lon, lat))
            inflow_IDs_gdf.append(inflow_idx)

            # Store the normal discharge in dictionary instead of df assignment
            timeseries[inflow_idx] = discharge_m3_per_s

        # Build the final DataFrame in a single operation
        timeseries: pd.DataFrame = pd.DataFrame(
            timeseries, index=generated_discharge_m3_per_s.time
        )
        timeseries.index.name = "time"

        # create and sort the final nodes and timeseries
        nodes: gpd.GeoDataFrame = gpd.GeoDataFrame(
            index=inflow_IDs_gdf, geometry=nodes, crs=4326
        )

        nodes: gpd.GeoDataFrame = nodes.sort_index()  # ty: ignore[invalid-assignment]
        timeseries: pd.DataFrame = timeseries.sort_index(axis=1)

        self.set_discharge_forcing_from_nodes(
            nodes=nodes,
            timeseries=timeseries,
        )

    def run(self, gpu: bool | str = "auto") -> None:
        """Runs the SFINCS simulation.

        Args:
            gpu: Whether to use GPU acceleration for the simulation. Can be
                True, False, or 'auto' to automatically detect GPU availability.

        Raises:
            ValueError: If gpu argument is not one of the accepted values.
            ValueError: If the model has inflow rivers but inflow boundary conditions have not been
        """
        if not gpu in [True, False, "auto"]:
            raise ValueError("gpu must be True, False, or 'auto'")

        if self.sfincs_root_model.has_inflow:
            if not self.inflow_was_set:
                raise ValueError(
                    "The model has inflow rivers, but inflow boundary conditions have not been set."
                )

        run_sfincs_simulation(
            simulation_root=self.path,
            model_root=self.root_path,
            gpu=gpu,
        )

    def read_max_flood_depth(
        self,
        minimum_flood_depth: int | float,
        output_path: Path | None = None,
        output_pixels_per_cell: int | None = None,
    ) -> xr.DataArray:
        """Reads the maximum flood depth map from the simulation output.

        Args:
            minimum_flood_depth: Minimum flood depth to consider [m]. Values below this threshold are set to zero.
            output_path: Zarr file to write the flood depth map to, or None (see
                `read_flood_depth`).
            output_pixels_per_cell: Number of pixels per grid cell along each axis of
                the flood depth map of subgrid models, or None for the resolution of
                the subgrid (see `read_flood_depth`).

        Returns:
            An xarray DataArray containing the maximum flood depth.
        """
        flood_map: xr.DataArray = read_flood_depth(
            model_root=self.root_path,
            simulation_root=self.path,
            method="max",
            minimum_flood_depth=minimum_flood_depth,
            end_time=self.event.end_time,
            logger=self.logger,
            mask=self.sfincs_root_model.area_of_interest,
            output_path=output_path,
            output_pixels_per_cell=output_pixels_per_cell,
        )
        return flood_map

    def read_final_flood_depth(
        self,
        minimum_flood_depth: float | int,
        area_of_interest: Literal[None, "all"] = None,
        output_path: Path | None = None,
        output_pixels_per_cell: int | None = None,
    ) -> xr.DataArray:
        """Reads the final flood depth map from the simulation output.

        Args:
            minimum_flood_depth: Minimum flood depth to consider [m]. Values below this threshold are set to zero.
            area_of_interest: The area of interest for the flood depth map. Can be None or "all". If None
                (default), the flood depth map will be masked to the model's area of interest.
                If "all", the full flood depth map will be returned without masking.
            output_path: Zarr file to write the flood depth map to, or None (see
                `read_flood_depth`).
            output_pixels_per_cell: Number of pixels per grid cell along each axis of
                the flood depth map of subgrid models, or None for the resolution of
                the subgrid (see `read_flood_depth`).

        Returns:
            An xarray DataArray containing the final flood depth.
        """
        flood_map: xr.DataArray = read_flood_depth(
            model_root=self.root_path,
            simulation_root=self.path,
            method="final",
            minimum_flood_depth=minimum_flood_depth,
            end_time=self.event.end_time,
            logger=self.logger,
            mask=self.sfincs_root_model.area_of_interest
            if area_of_interest is None
            else None,
            output_path=output_path,
            output_pixels_per_cell=output_pixels_per_cell,
        )
        return flood_map

    def get_flood_volume(self, flood_depth: xr.DataArray) -> float:
        """Compute the total flood volume on active cells from the flood depth map.

        Args:
            flood_depth: An xarray DataArray containing the flood depth (meters).

        Returns:
            The total flood volume on active model cells in cubic meters.

        Raises:
            ValueError: If the model CRS is not defined.
        """
        if hasattr(flood_depth, "compute"):
            flood_depth = flood_depth.compute()

        if self.sfincs_model.crs is None:
            raise ValueError("Model CRS is not defined.")

        mask: xr.DataArray = self.sfincs_model.mask.data["mask"]

        pixels_per_cell_y: int = flood_depth.shape[0] // mask.shape[0]
        pixels_per_cell_x: int = flood_depth.shape[1] // mask.shape[1]
        active_mask: np.ndarray = np.repeat(
            np.repeat(mask.values == 1, pixels_per_cell_y, axis=0),
            pixels_per_cell_x,
            axis=1,
        )
        height, width = flood_depth.shape
        if self.sfincs_model.crs.is_geographic:
            cell_area: np.ndarray = calculate_cell_area_m2(
                flood_depth.rio.transform(), height, width
            )
        else:
            cell_area = np.full(
                (height, width),
                abs(math.prod(flood_depth.rio.resolution())),
                dtype=np.float32,
            )
        depth_vals: np.ndarray = np.where(
            active_mask, np.nan_to_num(flood_depth.values, nan=0.0), 0.0
        )
        return float(np.sum(depth_vals * cell_area))

    def get_initial_water_volume(self, initial_level: xr.DataArray) -> float:
        """Calculate the initial water volume in cubic meters.

        For subgrid models, the volume is taken from the subgrid volume tables (the
        volume as SFINCS represents it); otherwise it is the depth above the bed
        elevation times the cell area.

        Args:
            initial_level: Initial water-level map (meters), with NaN where not set.

        Returns:
            Initial water volume in cubic meters (m³).
        """
        if self.is_subgrid:
            return subgrid_water_volume(
                subgrid_file=self.sfincs_root_model.subgrid_tables_path,
                mask=self.sfincs_root_model.mask,
                water_level=initial_level,
                cell_area=self.sfincs_root_model.cell_area_m2,
            )
        return calculate_initial_water_volume(
            initial_level=initial_level,
            cell_area_coarse=self.sfincs_root_model.cell_area_m2,
            bed_elevation=self.bed_elevation,
        )

    def set_river_initial_water_level(self) -> xr.DataArray:
        """Set SFINCS initial water levels in burned river cells.

        Returns:
            Initial water levels (meters), with NaN in cells without burned river pixels.
        """
        initial_level: xr.DataArray = self.sfincs_root_model.river_initial_water_level
        filled_cells: int = int(initial_level.notnull().sum().item())
        if filled_cells == 0:
            self.logger.info(
                "No burned river cells found; initial water levels were not changed."
            )
            return initial_level

        self.sfincs_model.initial_conditions.create(
            zsini=initial_level,
            reproj_method="nearest",
        )
        # this can be replaced with sfincs_model.initial_conditions.write()
        # once the write method is implemented in HydroMT-SFINCS
        self.sfincs_model.grid.write_map(
            map_fn=self.path / "sfincs.ini",
            data=self.sfincs_model.grid.data["zs"].values,
            mask=self.sfincs_model.grid.mask.values,
        )
        self.sfincs_model.config.write()

        initial_water_volume_m3: float = self.get_initial_water_volume(
            initial_level=initial_level
        )
        self.total_initial_water_volume_m3 = initial_water_volume_m3
        self.total_discharge_volume_m3 += initial_water_volume_m3

        self.print_forcing_volume()
        self.logger.info(
            f"River initial water levels set for {filled_cells} burned river cells."
        )
        return initial_level

    def get_outflow_volume(self) -> float:
        """Compute the net water volume that flowed out across the boundary observation lines.

        Returns:
            Net outflow volume across the domain boundary in cubic meters. Positive
            values indicate net outflow; negative values indicate net inflow.
        """
        his_file: Path = self.path / "sfincs_his.nc"
        with xr.open_dataset(his_file) as ds_his:
            discharge_m3_per_s: xr.DataArray = ds_his["crosssection_discharge"]
            time_seconds: npt.NDArray[np.float64] = (
                (discharge_m3_per_s.time - discharge_m3_per_s.time[0])
                .values.astype("timedelta64[s]")
                .astype(np.float64)
            )
            volume_per_cross_section_m3: npt.NDArray[np.float64] = np.trapezoid(
                discharge_m3_per_s.values.astype(np.float64),
                time_seconds,
                axis=0,
            )
            return float(np.sum(volume_per_cross_section_m3))

    def cleanup(self) -> None:
        """Cleans up the simulation directory by removing temporary files."""
        shutil.rmtree(path=self.path, ignore_errors=True)

    @property
    def root_path(self) -> Path:
        """Returns the root directory for the SFINCS model files."""
        return self.sfincs_root_model.path

    @property
    def is_subgrid(self) -> bool:
        """Returns whether the SFINCS model uses subgrid mode.

        Returns:
            True if the SFINCS model uses subgrid mode, False otherwise.
        """
        return self.sfincs_root_model.is_subgrid

    @property
    def subgrid_dem_path(self) -> Path:
        """Returns the path to the subgrid DEM file (dep_subgrid.tif).

        Returns:
            Path to the subgrid DEM file.
        """
        return self.sfincs_root_model.subgrid_dem_path

    @property
    def bed_elevation(self) -> xr.DataArray:
        """Returns the bed elevation grid of the SFINCS model.

        In subgrid mode, this is the minimum subgrid elevation in each cell (z_zmin).
        In non-subgrid mode, this is the burned cell elevation (dep).

        Returns:
            The bed elevation grid as an xarray DataArray.
        """
        return self.sfincs_root_model.bed_elevation

    @property
    def path(self) -> Path:
        """Returns the root directory for the SFINCS simulation files."""
        folder: Path = self.sfincs_root_model.get_simulation_path(self.name)
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def figures_path(self) -> Path:
        """Returns the directory for the SFINCS simulation diagnostic figures."""
        folder: Path = self.path / "figures"
        folder.mkdir(parents=True, exist_ok=True)
        return folder

    @property
    def name(self) -> str:
        """Returns the name of the simulation."""
        return self.event.name

    def has_outflow_boundary(self) -> bool:
        """Checks if the SFINCS model has an outflow boundary condition.

        Returns:
            True if the SFINCS model has an outflow boundary condition, False otherwise.
        """
        return (self.sfincs_model.mask.data["mask"] == 2).any().item()

    def setup_thin_dams(self, dam_locations: gpd.GeoDataFrame) -> None:
        """Sets up thin dams in the ModFlow groundwater model.

        Args:
            dam_locations: A GeoDataFrame containing the locations of the dams.
        """
        self.sfincs_model.thin_dams.create(dam_locations, merge=True)
        self.sfincs_model.thin_dams.write()

    def __enter__(self) -> SFINCSSimulation:
        """Enters the context of the SFINCSSimulation.

        Returns:
            The SFINCSSimulation instance.
        """
        return self

    def __exit__(
        self,
        exc_type: type[BaseException] | None,
        exc_value: BaseException | None,
        traceback: TracebackType | None,
    ) -> None:
        """Exits the context of the SFINCSSimulation and cleans up resources.

        Args:
            exc_type: The type of exception raised (if any).
            exc_value: The value of the exception raised (if any).
            traceback: The traceback of the exception raised (if any).
        """
        self.sfincs_model.close()
