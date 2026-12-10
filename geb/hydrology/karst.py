"""Karst conduits: capture concentrated recharge and release it to the streams."""

from functools import cached_property
from typing import TYPE_CHECKING

import numpy as np
import pyflwdir

from geb.geb_types import (
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    ArrayInt64,
    TwoDArrayBool,
    TwoDArrayFloat32,
)
from geb.module import Module

from .landcovers import OPEN_WATER, SEALED
from .landsurface.constants import REGOLITH_LAYER_INDEX

if TYPE_CHECKING:
    from geb.hydrology import Hydrology
    from geb.model import GEBModel


# Most surface runoff and interflow karst land captures per day (m/day).
MAX_RUNOFF_CAPTURE_M_PER_DAY: np.float32 = np.float32(0.025)
# Thickness and drainable porosity of the fissured top of the karst rock (epikarst).
# TODO: revisit once the groundwater recession is resolved.
EPIKARST_ROCK_THICKNESS_M: np.float32 = np.float32(5.0)
EPIKARST_ROCK_DRAINABLE_POROSITY: np.float32 = np.float32(0.05)
# Flow velocity in karst conduits (m/day), from sink-to-spring tracer tests.
KARST_CONDUIT_VELOCITY_M_PER_DAY: float = 1700.0
# Rivers with at least this upstream area take the water of karst springs (m2).
KARST_SPRING_CATCHMENT_AREA_M2: float = 1e8


def get_conduit_flow_length_m(
    flow_raster: pyflwdir.FlwdirRaster,
    is_outlet: TwoDArrayBool,
    cell_area_m2: ArrayFloat32,
) -> ArrayFloat64:
    """Flow length from each cell to the first outlet cell downstream (m).

    The path follows the flow directions and ends at an outlet, a pit or the edge of
    the domain. Half a cell is added for the path within the cell itself.

    Args:
        flow_raster: Flow directions of the grid.
        is_outlet: True for the cells where the conduit water reaches the river.
        cell_area_m2: Area of every active cell (m2), compressed.

    Returns:
        Flow length (m) of every active cell, in the order of the compressed grid.
    """
    cells: ArrayInt64 = np.flatnonzero(flow_raster.mask)
    _, length_m = flow_raster.snap(idxs=cells, mask=is_outlet, unit="m")
    return length_m.astype(np.float64) + 0.5 * np.sqrt(cell_area_m2)


def get_conduit_release_time_days(flow_length_m: ArrayFloat64) -> ArrayFloat64:
    """Release time of the conduit store (days): the travel time to the spring.

    Args:
        flow_length_m: Conduit flow-path length (m), per grid cell.

    Returns:
        Release time (days), per grid cell.

    Raises:
        ValueError: If a flow length is not positive and finite.
    """
    if not (np.isfinite(flow_length_m) & (flow_length_m > 0.0)).all():
        raise ValueError("Conduit flow lengths must be positive and finite.")
    return (
        np.asarray(flow_length_m, dtype=np.float64) / KARST_CONDUIT_VELOCITY_M_PER_DAY
    )


def get_epikarst_capacity_per_karst_area_m(
    drainable_porosity: ArrayFloat32,
    depth_to_bedrock_m: ArrayFloat32,
    soil_column_thickness_m: ArrayFloat32,
) -> ArrayFloat32:
    """Drainable water the epikarst holds per unit karst area (m).

    The weathered material between the soil column and the bedrock, with the
    drainable porosity of the weathered-rock layer, plus the fissured top of the rock.

    Args:
        drainable_porosity: Saturated minus field-capacity water content of the
            weathered-rock layer (m/m), 0-1.
        depth_to_bedrock_m: Depth to bedrock (m).
        soil_column_thickness_m: Thickness of the soil column, including the
            weathered-rock layer (m).

    Returns:
        Epikarst capacity per unit karst area (m).
    """
    weathered_material_thickness_m = np.maximum(
        depth_to_bedrock_m - soil_column_thickness_m, np.float32(0.0)
    )
    return (
        drainable_porosity * weathered_material_thickness_m
        + EPIKARST_ROCK_DRAINABLE_POROSITY * EPIKARST_ROCK_THICKNESS_M
    ).astype(np.float32)


def get_karst_presence(
    karst_fraction: ArrayFloat32, land_use_type: ArrayInt32
) -> ArrayFloat32:
    """Share of each HRU that drains as karst land (none on sealed land and water).

    Args:
        karst_fraction: Karst fraction of the grid cell of each HRU (0-1).
        land_use_type: Land use type per HRU.

    Returns:
        Karst share per HRU (0-1).
    """
    return (
        karst_fraction * ((land_use_type != SEALED) & (land_use_type != OPEN_WATER))
    ).astype(np.float32)


class Karst(Module):
    """Load karst coverage and drain the conduit store to the streams."""

    def __init__(self, model: GEBModel, hydrology: Hydrology) -> None:
        """Load coverage and initialize storage during spinup.

        Args:
            model: The GEB model instance.
            hydrology: The hydrology module sharing the grid and saved storage.
        """
        super().__init__(model, create_var=False)
        self.hydrology = hydrology
        self.grid = hydrology.grid
        self.karst_fraction: ArrayFloat32 = self.grid.load2d(
            model.files["grid"]["groundwater/karst_fraction"]
        )
        assert ((self.karst_fraction >= 0.0) & (self.karst_fraction <= 1.0)).all(), (
            "karst fraction must lie in [0, 1] in every cell"
        )
        if model.in_spinup:
            self.spinup()

    @property
    def name(self) -> str:
        """Return the module name.

        Returns:
            The name used by GEB to identify the module.
        """
        return "hydrology.karst"

    def spinup(self) -> None:
        """Start spinup with empty storage (m)."""
        self.grid.var.epikarst_storage_m = np.zeros_like(
            self.karst_fraction, dtype=np.float64
        )
        self.grid.var.karst_storage_m = np.zeros_like(
            self.karst_fraction, dtype=np.float64
        )

    @property
    def storage_m(self) -> ArrayFloat64:
        """Read saved karst storage.

        Returns:
            Stored water depth (m), per grid cell.
        """
        return self.grid.var.karst_storage_m

    @property
    def epikarst_storage_m(self) -> ArrayFloat64:
        """Water in the epikarst (m), per grid cell."""
        return self.grid.var.epikarst_storage_m

    @cached_property
    def conduit_release_time_days(self) -> ArrayFloat64:
        """Release time of the conduit store of each cell (days).

        The flow length to the nearest river large enough to take a karst spring
        (KARST_SPRING_CATCHMENT_AREA_M2), over the conduit velocity.

        Returns:
            Release time per grid cell (days).
        """
        grid = self.hydrology.grid
        files = self.model.files["grid"]
        river_ids = np.nan_to_num(
            grid.load2d(files["routing/river_ids"], compress=False), nan=-1
        )
        upstream_area_m2 = np.nan_to_num(
            grid.load2d(files["routing/upstream_area_m2"], compress=False), nan=0.0
        )
        is_outlet = (river_ids != -1) & (
            upstream_area_m2 >= KARST_SPRING_CATCHMENT_AREA_M2
        )
        flow_length_m = get_conduit_flow_length_m(
            self.hydrology.routing.river_network, is_outlet, grid.var.cell_area
        )
        release_time_days = get_conduit_release_time_days(flow_length_m)
        self.model.logger.info(
            "Karst conduit release time (days): median "
            f"{float(np.median(release_time_days)):.1f}, 90th percentile "
            f"{float(np.percentile(release_time_days, 90)):.1f}"
        )
        return release_time_days

    @cached_property
    def epikarst_capacity_per_karst_area_m(self) -> ArrayFloat64:
        """Drainable water the epikarst can hold per unit karst area (m), per grid cell.

        Returns:
            Epikarst capacity per unit karst area, per grid cell (m).
        """
        HRU = self.hydrology.HRU
        regolith_thickness_m = HRU.var.soil_layer_height_m[:, REGOLITH_LAYER_INDEX]
        drainable_porosity = (
            HRU.var.water_content_saturated_m[:, REGOLITH_LAYER_INDEX]
            - HRU.var.water_content_field_capacity_m[:, REGOLITH_LAYER_INDEX]
        ) / regolith_thickness_m
        depth_to_bedrock_m: ArrayFloat32 = self.hydrology.landsurface.depth_to_bedrock_m
        return self.hydrology.to_grid(
            HRU_data=get_epikarst_capacity_per_karst_area_m(
                drainable_porosity=drainable_porosity.astype(np.float32),
                depth_to_bedrock_m=depth_to_bedrock_m,
                soil_column_thickness_m=HRU.var.soil_layer_height_m.sum(axis=1),
            )
        ).astype(np.float64)

    @cached_property
    def epikarst_capacity_m(self) -> ArrayFloat64:
        """Drainable water the epikarst can hold (m over the whole grid cell).

        Returns:
            Epikarst capacity per grid cell (m).
        """
        capacity_m = self.epikarst_capacity_per_karst_area_m * self.karst_fraction
        self.model.logger.info(
            "Epikarst capacity p10/50/90 "
            f"{np.round(np.nanpercentile(capacity_m, [10, 50, 90]), 3)} m"
        )
        return capacity_m

    @cached_property
    def epikarst_leakage_time_days(self) -> ArrayFloat64:
        """Time in which the epikarst would empty by leakage into the rock (days).

        Leakage at the conductivity of the karst aquifer (top groundwater layer),
        under unit gradient.

        Returns:
            Leakage time per grid cell (days).
        """
        vertical_conductivity_m_per_day = (
            self.hydrology.groundwater.hydraulic_conductivity_m_per_day[0]
        ).astype(np.float64)
        leakage_time_days = (
            self.epikarst_capacity_per_karst_area_m / vertical_conductivity_m_per_day
        )
        self.model.logger.info(
            "Epikarst leakage time p10/50/90 "
            f"{np.round(np.nanpercentile(leakage_time_days, [10, 50, 90]), 2)} days, "
            "conductivity of the karst rock p10/50/90 "
            f"{np.round(np.nanpercentile(vertical_conductivity_m_per_day, [10, 50, 90]), 4)} m/day"
        )
        return leakage_time_days

    def step(
        self,
        runoff_m: TwoDArrayFloat32,
        interflow_m: TwoDArrayFloat32,
        soil_drainage_m: ArrayFloat32,
    ) -> tuple[ArrayFloat64, ArrayFloat64]:
        """Capture water on karst land and release it to the streams and the rock.

        On the karst part of the land, runoff and interflow sink into the conduits (up
        to MAX_RUNOFF_CAPTURE_M_PER_DAY), which release it to the streams as a linear
        store with the conduit release time. The soil drainage enters the epikarst,
        which drains to the conduits and leaks into the rock matrix; what it cannot
        hold overflows into the matrix. Removes the captured water from runoff_m,
        interflow_m and soil_drainage_m in place.

        Args:
            runoff_m: Hourly runoff depths (m), per HRU.
            interflow_m: Hourly interflow depths (m), per HRU.
            soil_drainage_m: Daily soil drainage (m), per HRU.

        Returns:
            Daily discharge to the streams (conduits, including the epikarst water
            that reaches them through shafts, m), per grid cell, and the recharge of
            the rock matrix from the epikarst, diffuse leakage plus overflow (m), per
            grid cell.
        """
        # Only the karst part of a cell captures water: the capture is weighted by the
        # karst fraction, the rest of the cell drains as non-karst land.
        karst_presence: ArrayFloat32 = get_karst_presence(
            self.hydrology.to_HRU(data=self.karst_fraction),
            self.hydrology.HRU.var.land_use_type,
        )
        total_surface_flow_m: ArrayFloat32 = runoff_m.sum(axis=0) + interflow_m.sum(
            axis=0
        )
        base_capture_fraction: np.float32 = np.float32(
            self.model.config["hydrology"]["karst"]["capture_fraction"]
        )
        # Swallow up to MAX_RUNOFF_CAPTURE_M_PER_DAY into karst features.
        potential_capture_m: ArrayFloat32 = (
            np.minimum(
                total_surface_flow_m * base_capture_fraction,
                MAX_RUNOFF_CAPTURE_M_PER_DAY,
            )
            * karst_presence
        )
        # Effective capture fraction scales with the swallowing capacity ceiling.
        surface_capture_fraction: ArrayFloat32 = np.divide(
            potential_capture_m,
            total_surface_flow_m,
            out=np.zeros_like(potential_capture_m),
            where=total_surface_flow_m > np.float32(0.0),
        )
        captured_runoff_m: ArrayFloat32 = (
            total_surface_flow_m * surface_capture_fraction
        )

        # Remove captured water from its original route to avoid counting it twice.
        runoff_m *= np.float32(1.0) - surface_capture_fraction
        interflow_m *= np.float32(1.0) - surface_capture_fraction
        inflow_m: ArrayFloat64 = self.hydrology.to_grid(
            HRU_data=captured_runoff_m
        ).astype(np.float64)
        storage_m: ArrayFloat64 = self.storage_m
        release_time_days: ArrayFloat64 = self.conduit_release_time_days
        # Release a fraction of the stored water each day: 1 - exp(-1 / release time).
        release_fraction: ArrayFloat64 = -np.expm1(-1.0 / release_time_days)

        # Release from existing storage and from today's inflow.
        # New water arrives evenly during the day, so it has less time to drain.
        discharge_m: ArrayFloat64 = storage_m * release_fraction + inflow_m * (
            1.0 - release_time_days * release_fraction
        )
        storage_m += inflow_m - discharge_m

        # the soil drainage of the karst part of the land enters the epikarst
        captured_soil_m: ArrayFloat32 = soil_drainage_m * karst_presence
        soil_drainage_m -= captured_soil_m
        epikarst_inflow_m: ArrayFloat64 = self.hydrology.to_grid(
            HRU_data=captured_soil_m
        ).astype(np.float64)
        # the epikarst drains to the conduits and leaks into the matrix; each day's
        # outflow is shared in proportion to the two rates
        shaft_rate_per_day: float = 1.0 / float(
            self.model.config["hydrology"]["karst"]["epikarst_release_time_days"]
        )
        leakage_rate_per_day: ArrayFloat64 = 1.0 / self.epikarst_leakage_time_days
        total_rate_per_day: ArrayFloat64 = shaft_rate_per_day + leakage_rate_per_day
        outflow_fraction: ArrayFloat64 = -np.expm1(-total_rate_per_day)
        epikarst_m: ArrayFloat64 = self.epikarst_storage_m
        epikarst_outflow_m: ArrayFloat64 = (
            epikarst_m * outflow_fraction
            + epikarst_inflow_m * (1.0 - outflow_fraction / total_rate_per_day)
        )
        epikarst_m += epikarst_inflow_m - epikarst_outflow_m
        shaft_share: ArrayFloat64 = shaft_rate_per_day / total_rate_per_day
        epikarst_discharge_m: ArrayFloat64 = epikarst_outflow_m * shaft_share
        matrix_recharge_m: ArrayFloat64 = epikarst_outflow_m * (1.0 - shaft_share)
        # what the epikarst cannot hold overflows into the matrix
        overflow_m: ArrayFloat64 = np.maximum(
            epikarst_m - self.epikarst_capacity_m, 0.0
        )
        epikarst_m -= overflow_m
        matrix_recharge_m += overflow_m
        return discharge_m + epikarst_discharge_m, matrix_recharge_m
