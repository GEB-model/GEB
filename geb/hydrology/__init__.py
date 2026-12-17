# --------------------------------------------------------------------------------
# This file contains code that has been adapted from an original source available
# in a public repository under the GNU General Public License. The original code
# has been modified to fit the specific needs of this project.
#
# Original source repository: https://github.com/iiasa/CWatM
#
# This program is free software: you can redistribute it and/or modify
# it under the terms of the GNU General Public License as published by
# the Free Software Foundation, either version 3 of the License, or
# (at your option) any later version.
#
# This program is distributed in the hope that it will be useful,
# but WITHOUT ANY WARRANTY; without even the implied warranty of
# MERCHANTABILITY or FITNESS FOR A PARTICULAR PURPOSE.  See the
# GNU General Public License for more details.
#
# You should have received a copy of the GNU General Public License
# along with this program.  If not, see <http://www.gnu.org/licenses/>.
# --------------------------------------------------------------------------------

"""Hydrology submodule for the GEB model. Holds all hydrology related submodules."""

from typing import TYPE_CHECKING

import numba
import numpy as np

from geb.geb_types import (
    ArrayFloat64,
)
from geb.hydrology.HRUs import Data
from geb.module import Module
from geb.numba_config import NUMBA_CACHE
from geb.workflows import TimingModule, balance_check

from .erosion.hillslope import HillSlopeErosion
from .groundwater import GroundWater
from .karst import Karst
from .landsurface.landsurface_model import LandSurface
from .routing import Routing
from .runoff_concentration import RunoffConcentrator
from .water_demand import WaterDemand
from .waterbodies import WaterBodies

if TYPE_CHECKING:
    from geb.model import GEBModel, Hydrology


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _sum_landsurface_storage(
    snow_water_equivalent_m: np.ndarray,
    liquid_water_in_snow_m: np.ndarray,
    interception_storage_m: np.ndarray,
    water_content_m: np.ndarray,
    topwater_m: np.ndarray,
    cell_area: np.ndarray,
) -> np.float64:
    """Fused parallel kernel summing all land-surface water stores.

    Performs a single pass over HRUs, accumulating directly in float64,
    which avoids the multiple temporary float64 arrays that numpy would
    allocate with chained arithmetic.

    Args:
        snow_water_equivalent_m: Snow water equivalent per HRU and snow layer,
            shape ``(n_hru, n_snow_layers)`` (m).
        liquid_water_in_snow_m: Liquid water held in the snowpack per HRU and
            snow layer, shape ``(n_hru, n_snow_layers)`` (m).
        interception_storage_m: Interception storage per HRU (m).
        water_content_m: Soil water content per HRU and layer, shape
            ``(n_hru, n_layers)`` (m). NaN values are ignored.
        topwater_m: Ponded topwater per HRU (m).
        cell_area: Area of each HRU (m2).

    Returns:
        Total land-surface water storage (m3).
    """
    n_hru = snow_water_equivalent_m.shape[0]
    n_snow_layers = snow_water_equivalent_m.shape[1]
    n_layers = water_content_m.shape[1]
    total = np.float64(0.0)
    for i in numba.prange(n_hru):
        snow_water = np.float64(0.0)
        liquid_snow_water = np.float64(0.0)
        for snow_layer in range(n_snow_layers):
            snow_water += np.float64(snow_water_equivalent_m[i, snow_layer])
            liquid_snow_water += np.float64(liquid_water_in_snow_m[i, snow_layer])

        soil_water = np.float64(0.0)
        for layer in range(n_layers):
            wc = water_content_m[i, layer]
            if not np.isnan(wc):
                soil_water += np.float64(wc)
        hru_storage = (
            snow_water
            + liquid_snow_water
            + np.float64(interception_storage_m[i])
            + soil_water
            + np.float64(topwater_m[i])
        ) * np.float64(cell_area[i])
        total += hru_storage
    return total


@numba.njit(cache=NUMBA_CACHE, parallel=True)
def _sum_overland_flow_buffer_storage(
    overland_flow_buffer: np.ndarray,
    cell_area: np.ndarray,
) -> np.float64:
    """Fused parallel kernel summing the overland flow buffer storage.

    Sums over substep layers and multiplies by cell area in a single pass,
    avoiding the temporary float64 copy that numpy would allocate.

    Args:
        overland_flow_buffer: Overland flow buffer, shape ``(n_substeps, n_grid)`` (m).
        cell_area: Area of each grid cell (m2).

    Returns:
        Total overland flow buffer storage (m3).
    """
    n_substeps = overland_flow_buffer.shape[0]
    n_grid = overland_flow_buffer.shape[1]
    total = np.float64(0.0)
    for i in numba.prange(n_grid):
        cell_sum = np.float64(0.0)
        for s in range(n_substeps):
            cell_sum += np.float64(overland_flow_buffer[s, i])
        total += cell_sum * np.float64(cell_area[i])
    return total


class Hydrology(Data, Module):
    """The hydrological module of the GEB model.

    This module handles all hydrological processes, including potential evapotranspiration,
    snow and frost dynamics, land cover interactions, soil processes, groundwater
    management, interception, sealed water bodies, runoff concentration, routing of water,
    lakes and reservoirs management, water demand, and hillslope erosion.

    Args:
        model: The GEB model instance.
    """

    def __init__(self, model: GEBModel) -> None:
        """Create the hydrology module."""
        Data.__init__(self, model)
        Module.__init__(self, model)

        if not self.model.simulate_hydrology:
            return

        self.dynamic_waterbodies = False
        self.karst = Karst(self.model, self)
        self.landsurface = LandSurface(self.model, self)
        self.groundwater = GroundWater(self.model, self)
        self.routing = Routing(self.model, self)
        self.waterbodies = WaterBodies(self.model, self)
        self.water_demand = WaterDemand(self.model, self)
        self.hillslope_erosion = HillSlopeErosion(self.model, self)
        self.runoff_concentrator = RunoffConcentrator(self.model, self)
        # Transmission loss is calculated during river routing at the end of the timestep,
        # after groundwater has already stepped. We hold this loss as "pending" storage
        # so it is preserved across midnight water-balance checks and added to groundwater
        # recharge at the start of the next timestep.
        # Groundwater drained to the rivers during routing (hourly) is taken from the
        # aquifer in the next groundwater step; until then it is in the rivers and still
        # in the aquifer, so it is subtracted from the storage.
        if self.model.in_spinup:
            self.grid.var.pending_river_transmission_loss_m3 = (
                self.grid.full_compressed(0, dtype=np.float64)
            )
            self.grid.var.pending_groundwater_drainage_m3 = self.grid.full_compressed(
                0, dtype=np.float64
            )

    def get_landsurface_storage_m3(self) -> np.float64:
        """Get the current water storage in the land surface components.

        Includes snow, liquid water in snow, interception, soil water content,
        topwater and the water held in the macropores. Uses float64 for accuracy.

        Returns:
            Total land surface water storage (m3).
        """
        return _sum_landsurface_storage(
            self.HRU.var.snow_water_equivalent_m,
            self.HRU.var.liquid_water_in_snow_m,
            self.HRU.var.interception_storage_m,
            self.HRU.var.water_content_m,
            self.HRU.var.topwater_m + self.HRU.var.macropore_storage_m,
            self.HRU.var.cell_area,
        )

    def get_overland_flow_buffer_storage_m3(self) -> np.float64:
        """Get the current water storage in the overland flow and interflow buffers.

        Uses float64 for accuracy.

        Returns:
            Total overland flow buffer storage (m3).
        """
        storage: np.float64 = _sum_overland_flow_buffer_storage(
            self.grid.var.overland_flow_buffer,
            self.grid.var.cell_area,
        )
        return storage

    def get_routing_storage_m3(self) -> np.float64:
        """Get the current water storage in the river routing network.

        Uses float64 for accuracy.

        Returns:
            Total river routing water storage (m3).
        """
        river_storage: np.ndarray = self.routing.var.river_storage_m3
        retention_storage: np.ndarray = self.routing.var.retention_basin_storage_m3
        return river_storage.sum(dtype=np.float64) + retention_storage.sum(
            dtype=np.float64
        )

    def get_waterbodies_storage_m3(self) -> np.float64:
        """Get the current water storage in lakes and reservoirs.

        Uses float64 for accuracy.

        Returns:
            Total water body storage (m3).
        """
        return self.waterbodies.var.storage.sum(dtype=np.float64)

    def get_groundwater_storage_m3(self) -> np.float64:
        """Get the current water storage in the groundwater system.

        Uses float64 for accuracy.

        Returns:
            Total groundwater storage (m3).
        """
        return self.groundwater.groundwater_content_m3.sum(dtype=np.float64)

    def get_karst_storage_m3(self) -> np.float64:
        """Get the current water storage in karst.

        Returns:
            Total karst water storage (m3), summed with float64 precision.
        """
        return (
            (self.karst.storage_m + self.karst.epikarst_storage_m)
            * self.grid.var.cell_area
        ).sum(dtype=np.float64)

    def get_transmission_loss_storage_m3(self) -> np.float64:
        """Get the current pending riverbed transmission loss storage awaiting groundwater recharge.

        Returns:
            Total pending transmission loss storage (m3).
        """
        return self.grid.var.pending_river_transmission_loss_m3.sum(dtype=np.float64)

    def get_current_storage(self) -> np.float64:
        """Get the current water storage in the hydrological system.

        Uses float64 to ensure that the storage is calculated accurately. If float32
        is used, the storage can be under- or overestimated due to rounding errors.

        Returns:
            Total water storage in the hydrological system (m3).
        """
        return (
            self.get_landsurface_storage_m3()
            + self.get_overland_flow_buffer_storage_m3()
            + self.get_routing_storage_m3()
            + self.get_waterbodies_storage_m3()
            + self.get_groundwater_storage_m3()
            + self.get_karst_storage_m3()
            + self.get_transmission_loss_storage_m3()
            - self.grid.var.pending_groundwater_drainage_m3.sum(dtype=np.float64)
        )

    def step(self) -> None:
        """Perform a single time step of the hydrological model.

        Calculates the water balance and updates all hydrological components.
        """
        timer: TimingModule = TimingModule("Hydrology")

        if __debug__:
            prev_storage: np.float64 = self.get_current_storage()
            influx: np.float64 = np.float64(0.0)  # initialize influx
        else:
            prev_storage: np.float64 = np.float64(np.nan)

        self.waterbodies.step()
        timer.finish_split("Waterbodies")

        (
            potential_open_water_evaporation_m,
            interflow_m,
            overland_runoff_m,
            groundwater_recharge_m,
            capillar_rise_m,
            groundwater_abstraction_m3,
            channel_abstraction_m3,
            return_flow_m,
            total_water_demand_loss_m3,
            actual_evapotranspiration_m,
            sublimation_or_deposition_m,
            pr_total_m3,
        ) = self.landsurface.step()

        if __debug__:
            influx += pr_total_m3

        karst_conduit_discharge_m: ArrayFloat64
        karst_matrix_recharge_m: ArrayFloat64
        (
            karst_conduit_discharge_m,
            karst_matrix_recharge_m,
        ) = self.karst.step(overland_runoff_m, interflow_m, groundwater_recharge_m)

        interflow_m = self.to_grid(HRU_data=interflow_m)
        overland_runoff_m = self.to_grid(HRU_data=overland_runoff_m)
        # the conduits discharge evenly over the day
        overland_runoff_m += (
            karst_conduit_discharge_m[np.newaxis, :] / np.float32(24.0)
        ).astype(np.float32)
        groundwater_recharge_m = self.to_grid(HRU_data=groundwater_recharge_m)
        # epikarst leakage plus overflow recharge the rock matrix
        groundwater_recharge_m += karst_matrix_recharge_m.astype(np.float32)
        capillar_rise_m = self.to_grid(HRU_data=capillar_rise_m)
        self.grid.var.capillar = capillar_rise_m

        if __debug__:
            outflux_m3: np.float64 = (
                actual_evapotranspiration_m.astype(np.float64) * self.HRU.var.cell_area
            ).sum() + total_water_demand_loss_m3

            outflux_m3 -= (sublimation_or_deposition_m * self.HRU.var.cell_area).sum()

            invented_water: np.float64 = (
                (
                    channel_abstraction_m3.sum()  # already applied but not yet removed from river
                    + groundwater_abstraction_m3.sum()  # already applied but not yet removed from GW
                    + (
                        capillar_rise_m.astype(np.float64) * self.grid.var.cell_area
                    ).sum()  # added to soil in land surface, not yet removed from GW
                    + self.model.agents.reservoir_operators.command_area_release_m3.sum()  # already applied but not yet removed from reservoir
                )
                - (
                    (
                        interflow_m.sum(axis=0)
                        + overland_runoff_m.sum(axis=0)
                        + return_flow_m
                        + groundwater_recharge_m
                    )
                    * self.grid.var.cell_area
                ).sum()  # already removed from sources but not yet added to sinks
            )

            balance_check(
                name="total water balance 1",
                how="sum",
                influxes=[influx, invented_water],
                outfluxes=[
                    outflux_m3,
                ],
                prestorages=[prev_storage],
                poststorages=[self.get_current_storage()],
                tolerance=self.grid.compressed_size
                / 3,  # increase tolerance for large models
            )

        timer.finish_split("Land surface")

        self.groundwater.step(
            groundwater_recharge_m=groundwater_recharge_m,
            groundwater_abstraction_m3=groundwater_abstraction_m3,
            capillary_rise_m=capillar_rise_m,
            river_seepage_m3=self.grid.var.pending_river_transmission_loss_m3,
            river_drainage_m3=self.grid.var.pending_groundwater_drainage_m3,
        )
        self.grid.var.pending_river_transmission_loss_m3.fill(0.0)
        self.grid.var.pending_groundwater_drainage_m3.fill(0.0)

        if __debug__:
            invented_water += (
                (
                    groundwater_recharge_m * self.grid.var.cell_area
                ).sum()  # now accounted for
                - (
                    capillar_rise_m.astype(np.float64) * self.grid.var.cell_area
                ).sum()  # now accounted for in GW
                - groundwater_abstraction_m3.sum()  # now accounted for
            )
            # Account for groundwater flow across model boundaries
            influx += self.groundwater.boundary_inflow_m3
            outflux_m3 += self.groundwater.boundary_outflow_m3

            balance_check(
                name="total water balance 2",
                how="sum",
                influxes=[influx, invented_water],
                outfluxes=[
                    outflux_m3,
                ],
                prestorages=[prev_storage],
                poststorages=[self.get_current_storage()],
                tolerance=self.grid.compressed_size
                / 3,  # increase tolerance for large models
            )

        timer.finish_split("GW")

        # quickflow: overland runoff and interflow, delayed by their travel time to
        # the channel; baseflow (groundwater drainage) is added in the routing
        quickflow_m = self.runoff_concentrator.step(
            interflow_m=interflow_m, runoff_m=overland_runoff_m
        ).astype(np.float32)

        if __debug__:
            invented_water += (
                (interflow_m.sum(axis=0) + overland_runoff_m.sum(axis=0))
                * self.grid.var.cell_area
            ).sum()  # added to sinks, so remove from invented water
            invented_water -= (quickflow_m * self.grid.var.cell_area).sum()

            balance_check(
                name="total water balance 3",
                how="sum",
                influxes=[influx, invented_water],
                outfluxes=[
                    outflux_m3,
                ],
                prestorages=[prev_storage],
                poststorages=[self.get_current_storage()],
                tolerance=self.grid.compressed_size
                / 3,  # increase tolerance for large models
            )

        timer.finish_split("Runoff concentration")

        total_inflow_m3, routing_loss_m3, over_abstraction_m3 = self.routing.step(
            quickflow_m,
            channel_abstraction_m3,
            return_flow_m,
            potential_open_water_evaporation_m,
        )

        self.grid.var.pending_river_transmission_loss_m3 += (
            self.routing.var.river_transmission_loss_m3.astype(np.float64)
        )
        self.grid.var.pending_groundwater_drainage_m3 += (
            self.routing.groundwater_drainage_m3.astype(np.float64)
        )

        if self.model.config["hazards"]["floods"]["simulate"]:
            # SFINCS gets all water that enters the rivers: the quickflow and the
            # hourly groundwater drainage (baseflow).
            self.model.hazard_driver.floods.save_runoff_m(
                quickflow_m
                + self.routing.groundwater_drainage_m3_per_hour
                / self.grid.var.cell_area.astype(np.float32)
            )
            self.model.hazard_driver.floods.save_discharge(
                discharge_m3_s_per_substep=self.routing.var.discharge_m3_s_per_substep
            )

        # the storage is checked in the water balance and can be reported (water balance
        # and water circle reports), also when the checks are off
        if __debug__ or "current_storage" in self.local_variables_to_report:
            current_storage: np.float64 = self.get_current_storage()
        if __debug__:
            influx += over_abstraction_m3
            influx += total_inflow_m3

            outflux_m3 += routing_loss_m3
            invented_water += (
                return_flow_m * self.grid.var.cell_area
            ).sum()  # added to sinks, so remove from invented water

            invented_water += (quickflow_m * self.grid.var.cell_area).sum()

            invented_water -= (
                channel_abstraction_m3.sum()  # now removed from river
                + self.model.agents.reservoir_operators.command_area_release_m3.sum()  # now removed from reservoir
            )

            balance_check(
                name="total water balance 4",
                how="sum",
                influxes=[influx, invented_water],
                outfluxes=[
                    outflux_m3,
                ],
                prestorages=[prev_storage],
                poststorages=[current_storage],
                tolerance=self.grid.compressed_size
                / 3,  # increase tolerance for large models
            )

        timer.finish_split("Routing")

        self.hillslope_erosion.step(overland_runoff_m.sum(axis=0))
        timer.finish_split("Hill slope erosion")

        # baseflow: the groundwater drained to the rivers, computed hourly in routing
        baseflow_m = (
            self.routing.groundwater_drainage_m3 / self.grid.var.cell_area
        ).astype(np.float32)

        if self.model.timing:
            self.model.logger.debug(timer)

        self.report(locals())

    def finalize(self) -> None:
        """Finalize the model."""
        # finalize modflow model
        if hasattr(self, "groundwater") and hasattr(self.groundwater, "modflow"):
            self.groundwater.modflow.finalize()

        if self.model.config["hydrology"]["simulate_forest"]:
            assert hasattr(self.model, "plantFATE")
            for plantFATE_model in self.model.plantFATE:
                if plantFATE_model is not None:
                    plantFATE_model.finalize()

    @property
    def name(self) -> str:
        """Name of the module."""
        return "hydrology"
