"""Module for building groundwater related datasets for GEB."""

import geopandas as gpd
import numpy as np
import shapely
import xarray as xr
from affine import Affine
from scipy.ndimage import distance_transform_edt

from geb.build.methods import build_method
from geb.hydrology.landsurface.constants import SEDIMENT_CELL_MINIMUM_SEDIMENT_FRACTION
from geb.workflows.io import get_window
from geb.workflows.raster import (
    convert_nodata,
    full_like,
    interpolate_na_2d,
    pad_cells,
    rasterize_like,
    resample_like,
)

from .base import BuildModelBase

# log10 permeability (m2) of the unconsolidated-sediment classes of GLHYMPS
# (Gleeson et al., 2014, Table 1).
GLHYMPS_UNCONSOLIDATED_LOG10_PERMEABILITY_M2: tuple[float, ...] = (-14.0, -13.0, -10.9)


def get_hard_rock_mask(
    is_model_cell: np.ndarray,
    aquifer_thickness_m: np.ndarray,
    karst_fraction: np.ndarray,
    unconsolidated_sediment_fraction: np.ndarray,
    weathering_depth_m: np.ndarray,
    maximum_hard_rock_aquifer_thickness_m: float,
) -> np.ndarray:
    """Cells where the aquifer is only the weathered top of hard rock.

    Hard rock: a thin GLOBGM aquifer, no karst, mostly no unconsolidated sediment, and
    a known weathering depth. Karst cells keep the GLOBGM aquifer, because karst
    drains deep through its conduits.

    Args:
        is_model_cell: True for cells inside the model.
        aquifer_thickness_m: GLOBGM aquifer thickness (m).
        karst_fraction: Karst fraction of each cell (0-1).
        unconsolidated_sediment_fraction: Share of each cell on unconsolidated
            sediment (0-1).
        weathering_depth_m: Depth of the weathering front below the stream (m), NaN
            where unknown.
        maximum_hard_rock_aquifer_thickness_m: Largest GLOBGM aquifer thickness that
            counts as hard rock (m).

    Returns:
        True for hard-rock cells.
    """
    return (
        is_model_cell
        & (aquifer_thickness_m <= maximum_hard_rock_aquifer_thickness_m)
        & (karst_fraction == 0.0)
        & (unconsolidated_sediment_fraction < SEDIMENT_CELL_MINIMUM_SEDIMENT_FRACTION)
        & np.isfinite(weathering_depth_m)
    )


def get_lowest_third_median_regolith_thickness_m(
    height_above_stream_blocks_m: np.ndarray, regolith_blocks_m: np.ndarray
) -> np.ndarray:
    """Median regolith thickness over the lowest third of the subgrid pixels of each cell.

    Args:
        height_above_stream_blocks_m: Height above the stream of the subgrid pixels of
            every cell, shape (rows, cols, pixels per cell), NaN outside the model (m).
        regolith_blocks_m: Regolith thickness of the same pixels, NaN where unknown (m).

    Returns:
        Median over the lowest third (at least one pixel) per cell, NaN where none of
        those pixels has a regolith thickness (m).
    """
    n_pixels: int = height_above_stream_blocks_m.shape[2]
    order: np.ndarray = np.argsort(
        np.where(
            np.isfinite(height_above_stream_blocks_m),
            height_above_stream_blocks_m,
            np.inf,
        ),
        axis=2,
    )
    lowest_third: np.ndarray = np.take_along_axis(regolith_blocks_m, order, axis=2)[
        :, :, : max(1, n_pixels // 3)
    ]
    has_data: np.ndarray = np.isfinite(lowest_third).any(axis=2)
    median_m: np.ndarray = np.full(has_data.shape, np.nan, dtype=np.float32)
    median_m[has_data] = np.nanmedian(lowest_third[has_data], axis=1)
    return median_m


class GroundWater(BuildModelBase):
    """Contains all build methods for the groundwater for GEB."""

    def __init__(self) -> None:
        """Initialize the GroundWater class."""
        pass

    @build_method(required=True)
    def setup_karst(self) -> None:
        """Estimate the karst fraction of each grid cell from polygon coverage.

        Notes:
            Uses the coverage fractions supplied by the karst map adapter.
            Fills a NumPy array before assigning it to the output grid so that
            updates also persist when the input mask is Dask-backed.
            Reprojects polygons to an equal-area coordinate system, then repairs
            invalid geometry once before dissolving polygons by coverage fraction.
            Saves ``groundwater/karst_fraction`` (0–1), with NaN in inactive cells.

        Raises:
            ValueError: If active-cell coverage is nonfinite or outside 0–1.
        """
        karst_polygons: gpd.GeoDataFrame = self.data_catalog.fetch("wokam").read()
        mask: xr.DataArray = self.grid["mask"]
        transform: Affine = mask.rio.transform(recalc=True)
        mask_values: np.ndarray = mask.to_numpy()
        coverage_values: np.ndarray = np.zeros(mask.shape, dtype=np.float32)
        coverage_values[mask_values] = np.nan
        coverage: xr.DataArray = full_like(mask, 0.0, nodata=np.nan, dtype=np.float32)
        coverage.attrs["units"] = "1"
        coverage.attrs.update(karst_polygons.attrs)
        karst_polygons = karst_polygons.to_crs(mask.rio.crs)
        bounds: tuple[float, float, float, float] = mask.rio.bounds(recalc=True)
        karst_polygons = karst_polygons.cx[
            bounds[0] : bounds[2], bounds[1] : bounds[3]
        ].copy()
        if not karst_polygons.empty:
            # Repair after projection to handle both cached source defects and
            # projection-induced self-intersections before geometric operations.
            karst_polygons = karst_polygons.to_crs(6933)
            karst_polygons.geometry = karst_polygons.geometry.make_valid()
            # Merge polygons with the same fraction to avoid counting overlap twice.
            karst_polygons = karst_polygons.dissolve(by="karst_fraction")
            rows: np.ndarray
            columns: np.ndarray
            rows, columns = np.where(~mask_values)
            cell_x: np.ndarray = transform.c + columns * transform.a
            cell_y: np.ndarray = transform.f + rows * transform.e
            # Calculate areas in an equal-area projection, rather than degrees.
            cells: gpd.GeoSeries = gpd.GeoSeries(
                shapely.box(cell_x, cell_y, cell_x + transform.a, cell_y + transform.e),
                crs=mask.rio.crs,
            ).to_crs(6933)
            cell_indices: np.ndarray
            polygon_indices: np.ndarray
            cell_indices, polygon_indices = karst_polygons.sindex.query(
                cells, predicate="intersects"
            )
            polygon_karst_fraction: np.ndarray = karst_polygons.index.to_numpy(
                dtype=np.float64
            )
            overlap_area_m2: np.ndarray = shapely.area(
                shapely.intersection(
                    cells.array[cell_indices],
                    karst_polygons.geometry.array[polygon_indices],
                )
            )
            karst_area_m2: np.ndarray = np.bincount(
                cell_indices,
                weights=overlap_area_m2 * polygon_karst_fraction[polygon_indices],
                minlength=len(cells),
            )
            coverage_values[rows, columns] = np.clip(
                karst_area_m2 / cells.area.to_numpy(), 0.0, 1.0
            ).astype(np.float32)
        active_coverage: np.ndarray = coverage_values[~mask_values]
        if (
            not np.isfinite(active_coverage).all()
            or ((active_coverage < 0) | (active_coverage > 1)).any()
        ):
            raise ValueError(
                "Active karst coverage must be finite and between 0 and 1."
            )
        coverage.data = coverage_values
        self.set_grid(coverage, name="groundwater/karst_fraction")

    @build_method(
        depends_on=["setup_groundwater", "setup_karst", "setup_elevation_zones"],
        required=True,
    )
    def setup_weathered_rock(
        self,
        maximum_hard_rock_aquifer_thickness_m: float = 50.5,
        minimum_weathering_depth_m: float = 2.0,
    ) -> None:
        """Set up the rock permeability and the weathering front in hard rock.

        Saves the GLHYMPS rock permeability per cell (mean of log10 k), the share of
        each cell on unconsolidated sediment, and, in hard rock, the depth of the
        weathering front below the stream. In hard rock the aquifer ends at this front.
        Its depth is the regolith thickness of Pelletier et al. (2016) near the
        streams: the median over the lowest third of the cell's subgrid pixels.

        Args:
            maximum_hard_rock_aquifer_thickness_m: Largest GLOBGM aquifer thickness
                that counts as hard rock (m); GLOBGM's minimum is 50 m.
            minimum_weathering_depth_m: Shallowest weathering front below the stream
                (m).
        """
        mask: xr.DataArray = self.grid["mask"]
        subgrid_mask: xr.DataArray = self.subgrid["mask"]
        factor: int = self.subgrid_factor

        # rock permeability, area-weighted per grid cell
        xmin, ymin, xmax, ymax = mask.rio.bounds(recalc=True)
        polygons: gpd.GeoDataFrame = self.data_catalog.fetch("glhymps").read(
            bounds=(xmin - 0.1, ymin - 0.1, xmax + 0.1, ymax + 0.1)
        )
        log10_k_subgrid: xr.DataArray = rasterize_like(
            polygons,
            column="log10_permeability_m2",
            raster=subgrid_mask,
            dtype=np.float32,
            nodata=np.nan,
            all_touched=False,
        )
        log10_k: xr.DataArray = (
            log10_k_subgrid.where(~subgrid_mask)
            .coarsen(x=factor, y=factor, boundary="exact")
            .mean()
        )
        log10_k_grid: xr.DataArray = self.full_like(
            mask, fill_value=np.nan, nodata=np.nan, dtype=np.float32
        )
        log10_k_values: np.ndarray = log10_k.values.astype(np.float32)

        # share of each cell on unconsolidated sediment (on the subgrid, where each
        # pixel still has the value of its class)
        is_sediment_class: xr.DataArray = xr.zeros_like(log10_k_subgrid, dtype=bool)
        for class_log10_k in GLHYMPS_UNCONSOLIDATED_LOG10_PERMEABILITY_M2:
            is_sediment_class = is_sediment_class | (
                np.abs(log10_k_subgrid - np.float32(class_log10_k)) < 0.01
            )
        is_sediment_subgrid: xr.DataArray = is_sediment_class.where(
            log10_k_subgrid.notnull()
        )
        sediment_fraction: xr.DataArray = (
            is_sediment_subgrid.where(~subgrid_mask)
            .coarsen(x=factor, y=factor, boundary="exact")
            .mean()
        )
        sediment_fraction_grid: xr.DataArray = self.full_like(
            mask, fill_value=np.nan, nodata=np.nan, dtype=np.float32
        )
        sediment_fraction_values: np.ndarray = sediment_fraction.values.astype(
            np.float32
        )
        # GLHYMPS covers land only: cells on lakes or sea take the values of the
        # nearest cell with data
        without_glhymps: np.ndarray = ~mask.values & ~np.isfinite(
            sediment_fraction_values
        )
        if without_glhymps.any():
            with_glhymps: np.ndarray = ~mask.values & np.isfinite(
                sediment_fraction_values
            )
            nearest_row, nearest_col = distance_transform_edt(
                ~with_glhymps, return_distances=False, return_indices=True
            )
            nearest = (nearest_row[without_glhymps], nearest_col[without_glhymps])
            sediment_fraction_values[without_glhymps] = sediment_fraction_values[
                nearest
            ]
            log10_k_values[without_glhymps] = log10_k_values[nearest]
            self.logger.info(
                f"{int(without_glhymps.sum())} of {int((~mask.values).sum())} cells "
                "have no GLHYMPS data and take the nearest cell's values"
            )
        log10_k_grid.data = log10_k_values
        self.set_grid(log10_k_grid, name="groundwater/glhymps_log10_permeability_m2")
        sediment_fraction_grid.data = sediment_fraction_values
        self.set_grid(
            sediment_fraction_grid, name="groundwater/unconsolidated_sediment_fraction"
        )

        # weathering front below the stream in hard rock
        regolith: xr.DataArray = self.data_catalog.fetch(
            "GlobalSoilRegolithSediment"
        ).read()["upland_hill_slope_regolith_thickness"]
        height: xr.DataArray = self.subgrid["landsurface/height_above_stream_m"]
        regolith_subgrid: np.ndarray = (
            regolith.sel(
                x=slice(xmin - 0.05, xmax + 0.05), y=slice(ymax + 0.05, ymin - 0.05)
            )
            .sel(x=height.x, y=height.y, method="nearest")
            .values.astype(np.float32)
        )
        ny, nx = mask.shape
        height_blocks: np.ndarray = (
            height.values.reshape(ny, factor, nx, factor)
            .transpose(0, 2, 1, 3)
            .reshape(ny, nx, factor * factor)
        )
        regolith_blocks: np.ndarray = (
            regolith_subgrid.reshape(ny, factor, nx, factor)
            .transpose(0, 2, 1, 3)
            .reshape(ny, nx, factor * factor)
        )
        depth_m: np.ndarray = get_lowest_third_median_regolith_thickness_m(
            height_blocks, regolith_blocks
        )
        depth_m = np.maximum(depth_m, minimum_weathering_depth_m)

        layer_boundaries: np.ndarray = self.other[
            "groundwater/boundary_layer_boundary_elevation"
        ].values[:, 1:-1, 1:-1]
        aquifer_thickness_m: np.ndarray = layer_boundaries[0] - layer_boundaries[-1]
        karst_fraction: np.ndarray = self.grid["groundwater/karst_fraction"].values
        is_hard_rock: np.ndarray = get_hard_rock_mask(
            is_model_cell=~mask.values,
            aquifer_thickness_m=aquifer_thickness_m,
            karst_fraction=karst_fraction,
            unconsolidated_sediment_fraction=sediment_fraction_grid.values,
            weathering_depth_m=depth_m,
            maximum_hard_rock_aquifer_thickness_m=maximum_hard_rock_aquifer_thickness_m,
        )
        n_without_regolith: int = int(
            get_hard_rock_mask(
                is_model_cell=~mask.values,
                aquifer_thickness_m=aquifer_thickness_m,
                karst_fraction=karst_fraction,
                unconsolidated_sediment_fraction=sediment_fraction_grid.values,
                weathering_depth_m=np.zeros_like(depth_m),
                maximum_hard_rock_aquifer_thickness_m=maximum_hard_rock_aquifer_thickness_m,
            ).sum()
            - is_hard_rock.sum()
        )
        self.logger.info(
            f"{n_without_regolith} hard-rock cells have no regolith data and keep "
            "the GLOBGM aquifer"
        )
        weathering_depth: xr.DataArray = self.full_like(
            mask, fill_value=np.nan, nodata=np.nan, dtype=np.float32
        )
        weathering_depth.data = np.where(is_hard_rock, depth_m, np.nan).astype(
            np.float32
        )
        self.logger.info(
            f"Hard rock in {is_hard_rock.sum()} of {(~mask.values).sum()} cells; "
            f"weathering front below the stream median "
            f"{np.nanmedian(weathering_depth.values):.1f} m"
        )
        self.set_grid(
            weathering_depth, name="groundwater/weathering_depth_below_stream_m"
        )

    @build_method(depends_on=["setup_elevation", "setup_grid_elevation"], required=True)
    def setup_groundwater(
        self,
        minimum_thickness_confined_layer: int | float = 50,
        maximum_thickness_confined_layer: int | float = 1000,
        force_one_layer: bool = True,
    ) -> None:
        """Sets up the MODFLOW grid for GEB.

        This code is adopted from the GLOBGM model (https://github.com/UU-Hydro/GLOBGM). Also see ThirdPartyNotices.txt.

        More about GLOBGM: https://doi.org/10.5194/gmd-17-275-2024
        More about Fan: https://doi.org/10.1126/science.1229881

        Args:
            minimum_thickness_confined_layer: The minimum thickness of the confined layer in meters. Default is 50.
            maximum_thickness_confined_layer: The maximum thickness of the confined layer in meters. Default is 1000.
            force_one_layer: If True, the model will be forced to use only one layer. Default is True.
        """
        aquifer_top_elevation = convert_nodata(
            self.grid["landsurface/elevation_m"], new_nodata=np.nan
        )

        # Create an extended template grid (one cell larger in each direction)
        # to store groundwater heads and aquifer properties for all cells surrounding the model domain,
        # which are used as boundary conditions in the groundwater model.
        extended_template: xr.DataArray = pad_cells(aquifer_top_elevation, 1, 1, 1, 1)
        extended_bounds: tuple[float, float, float, float] = (
            extended_template.rio.bounds(recalc=True)
        )

        # Determine outside boundary cells surrounding the active model domain on the extended grid.
        # An inactive cell on the extended grid is an external boundary cell if any of its 4 orthogonal neighbors is active.
        is_active_model: np.ndarray = ~np.isnan(aquifer_top_elevation.values)
        extended_active: np.ndarray = np.zeros(
            (extended_template.shape[0], extended_template.shape[1]), dtype=bool
        )
        extended_active[1:-1, 1:-1] = is_active_model

        touches_active: np.ndarray = np.zeros_like(extended_active, dtype=bool)
        touches_active[:-1, :] |= extended_active[1:, :]
        touches_active[1:, :] |= extended_active[:-1, :]
        touches_active[:, :-1] |= extended_active[:, 1:]
        touches_active[:, 1:] |= extended_active[:, :-1]

        boundary_mask_data: np.ndarray = ~extended_active & touches_active
        extended_boundary_mask: xr.DataArray = xr.DataArray(
            boundary_mask_data,
            coords=extended_template.coords,
            dims=extended_template.dims,
            name="boundary_mask",
        )
        extended_boundary_mask.attrs["_FillValue"] = None
        self.set_other(extended_boundary_mask, name="groundwater/boundary_mask")

        # Load total thickness over the extended bounds
        total_thickness = self.data_catalog.fetch(
            "total_groundwater_thickness_globgm"
        ).read()
        total_thickness = total_thickness.isel(
            get_window(total_thickness.x, total_thickness.y, extended_bounds, buffer=2)
        )

        total_thickness = np.clip(
            total_thickness,
            minimum_thickness_confined_layer,
            maximum_thickness_confined_layer,
        )

        confining_layer = self.data_catalog.fetch(
            "thickness_confining_layer_globgm"
        ).read()
        confining_layer = confining_layer.isel(
            get_window(confining_layer.x, confining_layer.y, extended_bounds, buffer=2)
        )

        if not (confining_layer == 0).all() and not force_one_layer:  # two-layer-model
            two_layers = True
        else:
            two_layers = False

        if two_layers:
            # make sure that total thickness is at least 50 m thicker than confining layer
            total_thickness = np.maximum(
                total_thickness, confining_layer + minimum_thickness_confined_layer
            )
            # thickness of layer 2 is based on the predefined confiningLayerThickness
            relative_bottom_top_layer = -confining_layer
            # make sure that the minimum thickness of layer 2 is at least 0.1 m
            thickness_top_layer = np.maximum(0.1, -relative_bottom_top_layer)
            relative_bottom_top_layer = -thickness_top_layer
            # thickness of layer 1 is at least 5.0 m
            thickness_bottom_layer = np.maximum(
                5.0, total_thickness - thickness_top_layer
            )
            relative_bottom_bottom_layer = (
                relative_bottom_top_layer - thickness_bottom_layer
            )

            relative_layer_boundary_elevation = xr.concat(
                [
                    self.full_like(
                        relative_bottom_bottom_layer, fill_value=0, nodata=np.nan
                    ),
                    relative_bottom_top_layer,
                    relative_bottom_bottom_layer,
                ],
                dim=xr.Variable("boundary", np.array([0, 1, 2], dtype=np.int32)),
                compat="equals",
            )
        else:
            relative_bottom_bottom_layer = -total_thickness
            relative_layer_boundary_elevation = xr.concat(
                [
                    self.full_like(
                        relative_bottom_bottom_layer, fill_value=0, nodata=np.nan
                    ),
                    relative_bottom_bottom_layer,
                ],
                dim=xr.Variable(
                    "boundary",
                    np.array([0, 1], dtype=np.int32),
                ),
                compat="equals",
            )

        extended_relative_boundaries: xr.DataArray = resample_like(
            relative_layer_boundary_elevation,
            extended_template,
            method="bilinear",
        )

        # load hydraulic conductivity over the extended bounds
        hydraulic_conductivity = self.data_catalog.fetch(
            "hydraulic_conductivity_globgm"
        ).read()
        hydraulic_conductivity = hydraulic_conductivity.isel(
            get_window(
                hydraulic_conductivity.x,
                hydraulic_conductivity.y,
                extended_bounds,
                buffer=2,
            )
        )

        # because hydraulic conductivity is log-normally distributed, we interpolate the log values
        # after log transformation and then back-transform after interpolation
        raw_k_log: xr.DataArray = np.log(hydraulic_conductivity)
        extended_k_log: xr.DataArray = resample_like(
            raw_k_log,
            extended_template,
            method="bilinear",
        )
        extended_k: xr.DataArray = np.exp(extended_k_log)  # ty:ignore[invalid-assignment]

        if two_layers:
            extended_k = xr.concat(
                [extended_k, extended_k],
                dim=xr.Variable("layer", ["upper", "lower"]),
                compat="equals",
            )
        else:
            extended_k = extended_k.expand_dims(layer=["upper"])

        extended_k.attrs["_FillValue"] = np.nan
        self.set_other(
            extended_k,
            name="groundwater/boundary_hydraulic_conductivity",
        )

        # load specific yield
        specific_yield = self.data_catalog.fetch("specific_yield_aquifer_globgm").read()
        specific_yield = specific_yield.isel(
            get_window(specific_yield.x, specific_yield.y, self.bounds, buffer=2)
        )

        specific_yield = resample_like(
            specific_yield,
            aquifer_top_elevation,
            method="bilinear",
        )

        if two_layers:
            specific_yield = xr.concat(
                [specific_yield, specific_yield],
                dim=xr.Variable("layer", ["upper", "lower"]),
                compat="equals",
            )
        else:
            specific_yield = specific_yield.expand_dims(layer=["upper"])
        self.set_grid(specific_yield, name="groundwater/specific_yield")

        why_map: gpd.GeoDataFrame = self.data_catalog.fetch("why_map").read()
        why_map = why_map[
            why_map["HYGEO2"] != 88
        ]  # remove areas under continuous ice cover
        why_map["aquifer_classification"] = why_map["HYGEO2"] // 10

        why_map_grid: xr.DataArray = rasterize_like(
            why_map,
            column="aquifer_classification",
            raster=aquifer_top_elevation,
            dtype=np.int16,
            nodata=-1,
            all_touched=False,
        )
        why_map_grid = interpolate_na_2d(why_map_grid)
        self.set_grid(why_map_grid, name="groundwater/why_map")

        # the GLOBGM DEM has a slight offset, which we fix here before loading it
        reference_globgm_map = self.data_catalog.fetch("head_upper_layer_globgm").read()

        dem_globgm = self.data_catalog.fetch("dem_globgm").read()
        dem_globgm = dem_globgm.assign_coords(
            x=reference_globgm_map.x.values,
            y=reference_globgm_map.y.values,
        )
        dem_globgm = dem_globgm.isel(
            get_window(dem_globgm.x, dem_globgm.y, extended_bounds, buffer=2)
        )
        dem = convert_nodata(self.grid["landsurface/elevation_m"], new_nodata=np.nan)

        # heads
        head_upper_layer = self.data_catalog.fetch("head_upper_layer_globgm").read()
        head_upper_layer = head_upper_layer.isel(
            get_window(
                head_upper_layer.x, head_upper_layer.y, extended_bounds, buffer=2
            ),
        )
        head_upper_layer = convert_nodata(head_upper_layer, new_nodata=np.nan)

        # Resample raw GLOBGM heads to the extended grid so surrounding boundary cells have values
        extended_head_upper: xr.DataArray = resample_like(
            head_upper_layer,
            extended_template,
            method="bilinear",
        )
        # Ocean/offshore cells in GLOBGM are NaN; assign 0 m sea level
        extended_head_upper = xr.where(
            np.isnan(extended_head_upper), 0.0, extended_head_upper
        )

        relative_head_upper_layer = head_upper_layer - dem_globgm
        relative_head_upper_layer = resample_like(
            relative_head_upper_layer, aquifer_top_elevation, method="bilinear"
        )
        head_upper_layer_resampled = dem + relative_head_upper_layer

        head_lower_layer = self.data_catalog.fetch("head_lower_layer_globgm").read()
        head_lower_layer = head_lower_layer.isel(
            get_window(
                head_lower_layer.x, head_lower_layer.y, extended_bounds, buffer=2
            ),
        )
        head_lower_layer = convert_nodata(head_lower_layer, new_nodata=np.nan)

        extended_head_lower: xr.DataArray = resample_like(
            head_lower_layer,
            extended_template,
            method="bilinear",
        )
        extended_head_lower = xr.where(
            np.isnan(extended_head_lower), 0.0, extended_head_lower
        )

        relative_head_lower_layer = head_lower_layer - dem_globgm
        relative_head_lower_layer = resample_like(
            relative_head_lower_layer, aquifer_top_elevation, method="bilinear"
        )

        # TODO: Make sure head in lower layer is not lower than topography, but why is this needed?
        relative_layer_boundary_elevation_inner = extended_relative_boundaries.isel(
            x=slice(1, -1), y=slice(1, -1)
        )
        relative_head_lower_layer = xr.where(
            relative_head_lower_layer
            < relative_layer_boundary_elevation_inner.isel(boundary=-1),
            relative_layer_boundary_elevation_inner.isel(boundary=-1),
            relative_head_lower_layer,
        )
        head_lower_layer_resampled = dem + relative_head_lower_layer

        # Splice high-resolution DEM-corrected heads into interior of extended heads,
        # preserving the direct GLOBGM heads (and 0 m sea level boundaries) for all surrounding boundary cells.
        valid_inner_upper: np.ndarray = ~np.isnan(head_upper_layer_resampled.values)
        valid_inner_lower: np.ndarray = ~np.isnan(head_lower_layer_resampled.values)
        upper_vals: np.ndarray = extended_head_upper.values.copy()
        lower_vals: np.ndarray = extended_head_lower.values.copy()
        upper_vals[1:-1, 1:-1][valid_inner_upper] = head_upper_layer_resampled.values[
            valid_inner_upper
        ]
        lower_vals[1:-1, 1:-1][valid_inner_lower] = head_lower_layer_resampled.values[
            valid_inner_lower
        ]

        extended_head_upper = xr.DataArray(
            upper_vals.astype(np.float32),
            coords=extended_template.coords,
            dims=extended_template.dims,
        )
        extended_head_lower = xr.DataArray(
            lower_vals.astype(np.float32),
            coords=extended_template.coords,
            dims=extended_template.dims,
        )

        if two_layers:
            boundary_heads: xr.DataArray = xr.concat(
                [extended_head_upper, extended_head_lower],
                dim=xr.Variable("layer", ["upper", "lower"]),
                compat="equals",
            )
        else:
            boundary_heads = extended_head_lower.expand_dims(layer=["upper"])

        boundary_heads.attrs["_FillValue"] = np.nan
        self.set_other(boundary_heads, name="groundwater/boundary_heads")

        # Extended top elevation (DEM) and layer boundary elevations:
        # For interior cells: use aquifer_top_elevation (from high-res DEM)
        # For boundary cells: set 1.0 m above constant boundary head
        extended_top_values = np.full(
            (extended_template.shape[0], extended_template.shape[1]),
            np.nan,
            dtype=np.float32,
        )
        extended_top_values[1:-1, 1:-1] = aquifer_top_elevation.values
        extended_top_values[boundary_mask_data] = (
            boundary_heads.isel(layer=0).values[boundary_mask_data] + 1.0
        )
        extended_top = xr.DataArray(
            extended_top_values,
            coords=extended_template.coords,
            dims=extended_template.dims,
        )
        boundary_layer_boundary_elevation = extended_relative_boundaries + extended_top
        boundary_layer_boundary_elevation.attrs["_FillValue"] = np.nan
        self.set_other(
            boundary_layer_boundary_elevation,
            name="groundwater/boundary_layer_boundary_elevation",
        )
