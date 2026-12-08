"""This module contains the Government agent class for GEB."""

import logging
from datetime import datetime
from pathlib import Path
from typing import TYPE_CHECKING

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from geb.hydrology.landcovers import FOREST
from geb.workflows.io import read_geom

from .general import AgentBaseClass

if TYPE_CHECKING:
    from geb.agents import Agents
    from geb.model import GEBModel

logger = logging.getLogger(__name__)


class Government(AgentBaseClass):
    """This class is used to simulate the government.

    Args:
        model: The GEB model.
        agents: The class that includes all agent types (allowing easier communication between agents).
    """

    def __init__(self, model: GEBModel, agents: Agents) -> None:
        """Initialize the Government agent.

        Args:
            model: The GEB model.
            agents: The class that includes all agent types (allowing easier communication between agents).
        """
        super().__init__(model)
        self.agents = agents
        self.config = self.model.config["agents"]["government"]
        self.ratio_farmers_to_provide_subsidies_per_year = 0.05
        self._dike_investment_costs_USD = 0.0
        self._dike_investment_costs_USD_discounted = 0.0
        self._dike_investment_costs_USD_subbasins: dict[int, float] = {}
        self._dike_investment_costs_USD_subbasins_discounted: dict[int, float] = {}

        # Year in which to start modeling adaptation behaviour
        self.start_adaptation_year = self.model.config["agents"][
            "start_adaptation_year"
        ]

    @property
    def name(self) -> str:
        """Name of the module.

        Returns:
            The name of the module.
        """
        return "agents.government"

    def spinup(self) -> None:
        """This function is called during model spinup."""
        pass

    def set_irrigation_limit(self) -> None:
        """Set the irrigation limit for crop farmers based on the configuration.

        The irrigation limit can be set per capita, per area of fields, or per command area.
        """
        if "irrigation_limit" not in self.config:
            return None
        irrigation_limit = self.config["irrigation_limit"]
        if irrigation_limit["per"] == "capita":
            self.agents.crop_farmers.var.irrigation_limit_m3[:] = (
                self.agents.crop_farmers.var.household_size * irrigation_limit["limit"]
            )
        elif irrigation_limit["per"] == "area":  # limit per m2 of field
            self.agents.crop_farmers.var.irrigation_limit_m3[:] = (
                self.agents.crop_farmers.field_size_per_farmer
                * irrigation_limit["limit"]
            )
        elif irrigation_limit["per"] == "command_area":
            farmer_command_area = self.agents.crop_farmers.command_area
            farmers_per_command_area = np.bincount(
                farmer_command_area[farmer_command_area != -1],
                minlength=self.model.hydrology.waterbodies.n,
            )

            # get yearly usable release m3. We do not use the current year, as it
            # may not be complete yet, and we only use up to the history fill index
            yearly_usable_release_m3_per_command_area = np.full(
                self.model.hydrology.waterbodies.n, np.nan, dtype=np.float32
            )
            yearly_usable_release_m3_per_command_area[
                self.model.hydrology.waterbodies.is_reservoir
            ] = (self.agents.reservoir_operators.yearly_usuable_release_m3).mean(axis=1)

            irritation_limit_per_command_area = (
                yearly_usable_release_m3_per_command_area / farmers_per_command_area
            )

            # give all farmers there unique irrigation limit
            # all farmers without a command area get no irrigation limit (nan)
            irrigation_limit_per_farmer = irritation_limit_per_command_area[
                farmer_command_area
            ]
            irrigation_limit_per_farmer[farmer_command_area == -1] = np.nan

            # make sure all farmers in a command area have an irrigation limit
            assert not np.isnan(
                irrigation_limit_per_farmer[farmer_command_area != -1]
            ).any()

            self.agents.crop_farmers.var.irrigation_limit_m3[:] = (
                irrigation_limit_per_farmer
            )
        else:
            raise NotImplementedError(
                "Only 'capita' and 'area' are implemented for irrigation limit"
            )
        if "min" in irrigation_limit:
            self.agents.crop_farmers.var.irrigation_limit_m3[
                self.agents.crop_farmers.var.irrigation_limit_m3
                < irrigation_limit["min"]
            ] = irrigation_limit["min"]

    def export_flood_protection_standards(self) -> None:
        """Export flood protection standards to a geoparquet file."""
        subbasins = read_geom(self.model.files["geom"]["routing/subbasins"])[
            ["geometry"]
        ]
        subbasins["COMID"] = subbasins.index

        standards = pd.Series(
            self.flood_protection_standard_subbasins,
            name="flood_protection_standard",
        )

        # Align on COMID index
        subbasins["flood_protection_standard"] = standards.reindex(subbasins.index)

        # export to geoparquet
        output_path = self.model.output_folder / "flood_protection_standards.parquet"
        subbasins.to_parquet(output_path, index=False)

    def step(self) -> None:
        """This function is run each timestep."""
        adaptation_enabled = self.config["adaptation"]["enabled"]
        if (
            self.model.current_timestep == 0
            and self.config["plant_forest"]
            and not adaptation_enabled
        ):
            self.prepare_modified_soil_maps_for_forest()

        self.adaptation()
        self.set_irrigation_limit()

        self.report(locals())

        end_time: datetime = datetime.combine(
            self.model.config["end_time"], datetime.min.time()
        )

        if self.model.current_time.year == end_time.year - 1 and adaptation_enabled:
            self.export_flood_protection_standards()

    def prepare_modified_soil_maps_for_forest(self) -> None:
        """Plant forest: update soil properties in memory and remove displaced farmers.

        Loads the forest restoration potential at grid scale, applies a threshold
        to identify suitable HRUs, copies mean soil property values from existing forest
        HRUs to suitable HRUs, saves a figure, and removes farmers from converted areas.
        The threshold is read from the config key ``forest_restoration_potential_threshold``
        and defaults to 0.5.

        When ``increment_fraction`` is set, the model automatically determines which
        chunk to plant based on current land use. Suitable HRUs are sorted by potential
        value (highest first); those already classified as FOREST (from previous years
        or the initial state) are skipped, and the next
        ``increment_fraction * remaining`` HRUs are planted. Calling the function again
        the following year therefore plants the next batch automatically — compatible
        with the annual adaptation pathway that calls this on every January 1st.

        Raises:
            ValueError: If ``increment_fraction`` is not in (0, 1].
        """
        hydrology = self.model.hydrology
        plant_forest_config = self.config["plant_forest"]
        if isinstance(plant_forest_config, dict):
            threshold = plant_forest_config.get(
                "forest_restoration_potential_threshold", 0.5
            )
            increment_fraction = plant_forest_config.get("increment_fraction", None)
        else:
            threshold = 0.5
            increment_fraction = None

        forest_potential = hydrology.grid.load2d(
            self.model.files["grid"]["landsurface/forest_restoration_potential_ratio"]
        )
        suitability_grid = forest_potential >= threshold
        suitability_HRU = hydrology.to_HRU(data=suitability_grid).astype(bool)

        if increment_fraction is not None:
            if not (0.0 < increment_fraction <= 1.0):
                raise ValueError(
                    f"increment_fraction must be between 0 and 1, got {increment_fraction}"
                )
            # Sort suitable HRUs by potential value descending (best areas first).
            # Skip any already classified as FOREST (planted in prior years or
            # originally forest), then take the next chunk of
            # increment_fraction * remaining HRUs.
            forest_potential_HRU = hydrology.to_HRU(data=forest_potential)
            suitable_indices = np.where(suitability_HRU)[0]
            suitable_potentials = forest_potential_HRU[suitable_indices]
            sorted_indices = suitable_indices[np.argsort(suitable_potentials)[::-1]]

            n_suitable = len(sorted_indices)
            if n_suitable == 0:
                self.model.logger.warning(
                    "Incremental reforestation: no suitable HRUs found. No planting applied."
                )
                return

            already_forest = hydrology.HRU.var.land_use_type == FOREST
            remaining = sorted_indices[~already_forest[sorted_indices]]

            if len(remaining) == 0:
                self.model.logger.warning(
                    "Incremental reforestation: all %d suitable HRUs are already "
                    "forest. No planting applied.",
                    n_suitable,
                )
                return

            # chunk is 10% of what remains, not 10% of the fixed total
            chunk_size = max(1, int(np.round(increment_fraction * len(remaining))))
            chunk_indices = remaining[:chunk_size]
            n_already = n_suitable - len(remaining)
            self.model.logger.info(
                "Incremental reforestation: planting %d HRUs (rank %d–%d of %d "
                "suitable; %d already forest, %d remaining).",
                len(chunk_indices),
                n_already,
                n_already + len(chunk_indices) - 1,
                n_suitable,
                n_already,
                len(remaining),
            )
            suitability_HRU = np.zeros(suitability_HRU.shape[0], dtype=bool)
            suitability_HRU[chunk_indices] = True
        else:
            self.model.logger.info(
                "Reforestation (all at once): planting %d suitable HRUs "
                "(threshold %.2f).",
                int(suitability_HRU.sum()),
                threshold,
            )

        land_use_type_before = hydrology.HRU.var.land_use_type.copy()

        forest_mask = hydrology.HRU.var.land_use_type == FOREST
        for prop in (
            "water_content_saturated_m",
            "water_content_field_capacity_m",
            "water_content_wilting_point_m",
            "water_content_residual_m",
            "horizontal_saturated_hydraulic_conductivity_m_per_s",
            "vertical_saturated_hydraulic_conductivity_m_per_s",
            "bubbling_pressure_m_positive",
            "lambda_pore_size_distribution",
            "solid_heat_capacity_J_per_m2_K",
        ):
            arr = getattr(hydrology.HRU.var, prop)
            forest_mean = arr[forest_mask, :].mean(axis=0)
            arr[suitability_HRU, :] = forest_mean[np.newaxis, :]

        water_sat = hydrology.HRU.var.water_content_saturated_m
        water_res = hydrology.HRU.var.water_content_residual_m
        wc = hydrology.HRU.var.water_content_m

        # Case 1: wc > new saturation — route excess to topwater (water conserved).
        excess = np.maximum(0.0, wc[suitability_HRU, :] - water_sat[suitability_HRU, :])
        wc[suitability_HRU, :] -= excess
        hydrology.HRU.var.topwater_m[suitability_HRU] += excess.sum(axis=1)

        # Case 2: wc < new residual — raise wc to residual, sourcing from topwater (water conserved).
        deficit = np.maximum(
            0.0, water_res[suitability_HRU, :] - wc[suitability_HRU, :]
        )
        wc[suitability_HRU, :] += deficit
        topwater = hydrology.HRU.var.topwater_m[suitability_HRU]
        drawn = np.minimum(deficit.sum(axis=1), topwater)
        hydrology.HRU.var.topwater_m[suitability_HRU] -= drawn

        self.remove_farmers_from_converted_forest_areas(suitability_HRU)

        # Explicitly mark all planted HRUs as FOREST so that future calls to
        # prepare_modified_soil_maps_for_forest can detect them via the
        # already_forest check and advance to the next increment.
        hydrology.HRU.var.land_use_type[suitability_HRU] = FOREST

        output_folder = self.model.output_folder / "forest_planting"
        output_folder.mkdir(parents=True, exist_ok=True)
        self._save_forest_planting_figure(
            land_use_type_before, suitability_HRU, output_folder, threshold
        )

    def _save_forest_planting_figure(
        self,
        land_use_type_before: np.ndarray,
        suitability_HRU: np.ndarray,
        output_folder: Path,
        threshold: float = 0.5,
    ) -> None:
        """Save a 4-panel reforestation scenario figure."""
        hydrology = self.model.hydrology
        catchment_gdf = read_geom(self.model.files["geom"]["mask"])

        bounds = catchment_gdf.total_bounds  # [minx, miny, maxx, maxy]
        extent = [
            bounds[0],
            bounds[2],
            bounds[1],
            bounds[3],
        ]  # [left, right, bottom, top]

        current_2d = hydrology.HRU.decompress(land_use_type_before.astype(np.float32))
        future_2d = hydrology.HRU.decompress(
            hydrology.HRU.var.land_use_type.astype(np.float32)
        )
        suitability_2d = hydrology.HRU.decompress(suitability_HRU.astype(np.float32))
        change_2d = (future_2d != current_2d).astype(np.float32)

        fig, axes = plt.subplots(2, 2, figsize=(16, 14))

        im1 = axes[0, 0].imshow(
            current_2d, cmap="tab20", interpolation="nearest", extent=extent
        )
        axes[0, 0].set_title("Current Land Cover")
        catchment_gdf.boundary.plot(
            ax=axes[0, 0], color="black", linewidth=2, alpha=0.8
        )
        fig.colorbar(im1, ax=axes[0, 0])

        im2 = axes[0, 1].imshow(
            future_2d, cmap="tab20", interpolation="nearest", extent=extent
        )
        axes[0, 1].set_title("Future Land Cover (with Reforestation)")
        catchment_gdf.boundary.plot(
            ax=axes[0, 1], color="black", linewidth=2, alpha=0.8
        )
        fig.colorbar(im2, ax=axes[0, 1])

        im3 = axes[1, 0].imshow(
            suitability_2d,
            cmap="Greens",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=extent,
        )
        axes[1, 0].set_title(f"Reforestation Suitability ({threshold:.0%} threshold)")
        catchment_gdf.boundary.plot(
            ax=axes[1, 0], color="black", linewidth=2, alpha=0.8
        )
        cbar3 = fig.colorbar(im3, ax=axes[1, 0])
        cbar3.set_ticks([0, 1])
        cbar3.set_ticklabels(["Unsuitable", "Suitable"])

        im4 = axes[1, 1].imshow(
            change_2d,
            cmap="Reds",
            vmin=0,
            vmax=1,
            interpolation="nearest",
            extent=extent,
        )
        axes[1, 1].set_title("Converted Areas")
        catchment_gdf.boundary.plot(
            ax=axes[1, 1], color="black", linewidth=2, alpha=0.8
        )
        cbar4 = fig.colorbar(im4, ax=axes[1, 1])
        cbar4.set_ticks([0, 1])
        cbar4.set_ticklabels(["No Change", "Converted"])

        plt.suptitle("Reforestation Scenario Analysis", fontsize=16, fontweight="bold")
        plt.tight_layout()
        plt.savefig(
            output_folder / "reforestation_scenario.png", dpi=150, bbox_inches="tight"
        )
        plt.close()

    def remove_farmers_from_converted_forest_areas(
        self, suitability_HRU: np.ndarray
    ) -> None:
        """Remove farmers from HRUs that are suitable for reforestation.

        Args:
            suitability_HRU: Boolean array at HRU scale (True = suitable for forest).
        """
        if not hasattr(self.agents, "crop_farmers"):
            return

        crop_farmers = self.agents.crop_farmers
        converted_HRU_indices = np.where(suitability_HRU)[0]
        if len(converted_HRU_indices) == 0:
            return

        land_owners = crop_farmers.HRU.var.land_owners[converted_HRU_indices]
        farmer_indices = land_owners[land_owners != -1]
        if len(farmer_indices) == 0:
            print("No farmers found in suitable areas, none removed")
            return

        unique_farmer_indices = np.unique(farmer_indices)
        farmers_before = crop_farmers.n
        crop_farmers.remove_agents(
            farmer_indices=unique_farmer_indices,
            new_land_use_type=FOREST,
        )
        print(
            f"Farmers removed: {len(unique_farmer_indices):,} ({farmers_before:,} → {crop_farmers.n:,})"
        )

    def adaptation(self) -> None:
        """Decide whether adaptation is needed and apply appropriate adaptation measures.

        Checks if adaptation is enabled and if it is January 1st, then calculates EAD,
        equity, and ecosystem indicators. If any thresholds are crossed, applies the corresponding
        adaptation measures (building floodproofing, subsidies, or reforestation).

        Raises:
            ValueError: If an invalid adaptation mode is specified in the configuration.
        """
        # something to specify that this should only run when adaptation is turned on in the config file
        # should this step be skipped during spinup?
        if not self.config["adaptation"]["enabled"]:
            return  # exits because adaptation is not (enabled) in the config file
        if not (
            self.model.current_time.month == 1
            and self.model.current_time.day == 1
            and self.model.current_time.year > self.start_adaptation_year
        ):
            return  # exits because it is not the first of January

        if (
            self.config["adaptation"]["mode"] == "cba"
            and self.model.current_time.year > self.start_adaptation_year
        ):
            # for easier access to the flood risk module of the households agent, we store it here as well
            self.flood_risk_module = self.agents.households.flood_risk_module
            self._cost_benefit_adaptation()
            return

        elif self.config["adaptation"]["mode"] != "threshold":
            raise ValueError(
                f"Invalid adaptation mode: {self.config['adaptation']['mode']}. "
                "Supported modes are 'cba' and 'threshold'."
            )
        # calculate the water risk, equity and ecosystem health for the current year (adaptation is enabled and it is january first)
        EAD_value = self.calculate_EAD()  # this is defined by the EAD
        equity_indicator_value = (
            self.calculate_equity_indicator()
        )  # this is defined by the exposure inequalty
        ecosystem_indicator_value = (
            self.calculate_ecosystem_indicator()
        )  # this is defined by the ecosystem indicator

        # Set the indicator value and the thresholds for the adaptation decision.
        # but they should be defined in such a way that they trigger adaptation when threshold is crossed

        thresholds = {
            # defines the threshold --> value in current situation, threshold
            "EAD": (EAD_value, self.config["adaptation"]["EAD_threshold"]),
            "equity_indicator": (
                equity_indicator_value,
                self.config["adaptation"]["equity_indicator_threshold"],
            ),
            "ecosystem_indicator": (
                ecosystem_indicator_value,
                self.config["adaptation"]["ecosystem_indicator_threshold"],
            ),
        }

        # if any of these the thresholds are crossed, we adapt the policies so a make a list of the thresholds that are crossed
        # skip indicators where the value or threshold is None (not yet implemented)
        triggered = [
            key
            for key, value in thresholds.items()
            if value[0] is not None and value[1] is not None and value[0] > value[1]
        ]

        # if one of the threshold is triggered something needs to be done
        if triggered:
            print(
                f"Adaptation needed, the following thresholds are crossed: {triggered}"
            )
            self.apply_adaptation(
                triggered
            )  # we now know what has caused the need for adaptation, so now we move on and actually implement the adaptation through another function, what caused the trigger is passed to this function
        else:
            print(
                "No adaptation needed, all thresholds are below the defined thresholds"
            )

    def _apply_cumulative_time_discounting(
        self, value_to_discount: float, discount_rate: float = 0.1, years: int = 100
    ) -> float:
        """Return the cumulative time discounted value.

        Args:
            value_to_discount: The value to be discounted.
            discount_rate: The discount rate (as a decimal).
            years: The number of years into the future.

        Returns:
            The discounted value.
        """
        # Calculate time discounted NPVs
        t_arr = np.arange(1, years + 1, dtype=np.float32)
        discounts = 1 / (1 + discount_rate) ** t_arr
        discounted_value = np.sum(discounts) * value_to_discount
        return discounted_value

    def _cost_benefit_adaptation(
        self,
        indirect_damages: float = 1.6,
        model_removal_flood_protection_standards: bool = False,
    ) -> None:
        """Evaluate flood protection standard upgrade using cost-benefit analysis.

        Compares expected annual damage (EAD) at current and next flood protection
        standard level. If damage reduction exceeds threshold, upgrades the standard.
        Args:
            indirect_damages: Multiplier for indirect damages (default: 1.6).
            model_removal_flood_protection_standards: Whether to consider model removal of flood protection standards (default: False).
        """
        if not hasattr(self, "subbasin_status"):
            self.subbasin_status = {}
            self.positive_npv_subbasins = {}

        return_periods = self.agents.households.return_periods
        self.flood_risk_module.calculate_building_flood_damages(dynamic=False)
        damages_do_not_adapt = self.flood_risk_module.damages_do_not_adapt
        damages_adapt = self.flood_risk_module.damages_adapt
        adapted = self.agents.households.var.adapted.data

        # Precompute household EAD once per return period instead of repeating per subbasin
        hh_current_ead = self.flood_risk_module.calculate_ead(
            damages_do_not_adapt,
            damages_adapt,
            adapted,
            update_gdl_ead=False,
        )
        hh_ead_by_fps = {
            int(fps): self.flood_risk_module.calculate_ead(
                damages_do_not_adapt,
                damages_adapt,
                adapted,
                int(fps),
                update_gdl_ead=False,
            )
            for fps in return_periods
        }
        hh_ead_no_fps = (
            self.flood_risk_module.calculate_ead(
                damages_do_not_adapt,
                damages_adapt,
                adapted,
                0,
                update_gdl_ead=False,
            )
            if model_removal_flood_protection_standards
            else None
        )

        # iterate over each subbasin in the model and calculate the EAD for the current and next flood protection standard
        if not hasattr(self, "_cached_dike_heights"):
            self._cached_dike_heights = self.flood_risk_module.dike_heights()
        coastal_dike_heights, riverine_dike_heights = self._cached_dike_heights

        comids = self.agents.households.comid_of_household
        order = np.argsort(comids)
        unique_comids, split_idx = np.unique(comids[order], return_index=True)
        hh_by_subbasin = dict(zip(unique_comids, np.split(order, split_idx[1:])))
        empty_hh = np.empty(0, dtype=np.int64)

        for subbasin in riverine_dike_heights[
            next(iter(riverine_dike_heights))
        ]:  # get return period of 10 years
            if (
                subbasin
                not in self.flood_risk_module.flood_protection_standard_subbasins
            ):
                continue  # Skip subbasins without a defined flood protection standard

            if subbasin not in self.subbasin_status:
                self.subbasin_status[subbasin] = "not adapted"
                self.positive_npv_subbasins[subbasin] = True

            current_fps = self.flood_risk_module.flood_protection_standard_subbasins[
                subbasin
            ]
            idx_fps = np.where(return_periods == current_fps)[0]

            if len(idx_fps) == 0 or idx_fps[0] >= len(return_periods) - 1:
                continue  # Cannot upgrade further

            altered_fps = return_periods[idx_fps[0] + 1]
            households = hh_by_subbasin.get(subbasin, empty_hh)

            # Calculate EAD at current and higher protection standard
            current_ead = float(hh_current_ead[households].sum())
            altered_ead = float(hh_ead_by_fps[int(altered_fps)][households].sum())

            # calculate the cost of raising the dike to the next flood protection standard
            riverine_dike_heights_current_fps = riverine_dike_heights[current_fps][
                subbasin
            ]
            riverine_dike_heights_altered_fps = riverine_dike_heights[altered_fps][
                subbasin
            ]
            coastal_current = coastal_dike_heights.get(current_fps, {}).get(subbasin)
            coastal_altered = coastal_dike_heights.get(altered_fps, {}).get(subbasin)

            if coastal_current is None or coastal_altered is None:
                # No coastal dike data: this cost calculation uses riverine dikes only.
                coastal_dike_heights_current_fps = np.zeros(1)
                coastal_dike_heights_altered_fps = np.zeros(1)
            else:
                coastal_dike_heights_current_fps = coastal_current
                coastal_dike_heights_altered_fps = coastal_altered
            damage_reduction = current_ead - altered_ead
            # account for indirect damages
            damage_reduction *= indirect_damages

            # get total length and height difference of the dikes that need to be raised
            riverine_height_difference = np.maximum(
                riverine_dike_heights_altered_fps - riverine_dike_heights_current_fps,
                0.0,
            )
            coastal_height_difference = np.maximum(
                coastal_dike_heights_altered_fps - coastal_dike_heights_current_fps,
                0.0,
            )
            if (
                riverine_height_difference.sum() == 0
                and coastal_height_difference.sum() == 0
            ):
                continue
            cost_per_meter = self.config["adaptation"][
                "dike_elevation_cost_per_meter_usd"
            ]
            maintenance_cost_per_m_dike = self.config["adaptation"][
                "dike_maintenance_cost_per_year_usd"
            ]
            climrisk_config = (
                self.config.get("climrisk_socioeconomic_scenarios", {}) or {}
            )
            if hasattr(
                self.model.agents.households.var, "factor_change"
            ) and climrisk_config.get("project_values", False):
                cost_per_meter *= self.model.agents.households.var.factor_change
                maintenance_cost_per_m_dike *= (
                    self.model.agents.households.var.factor_change
                )

            total_cost_riverine = (
                np.sum(riverine_height_difference * 100 * cost_per_meter) * 2
            )  # investment cost in euros; segments are roughly 100 meters long, double the cost to account for both sides of the dike

            total_cost_coastal = np.sum(
                coastal_height_difference * 100 * cost_per_meter
            )

            total_cost = total_cost_riverine + total_cost_coastal
            maintenance_cost_per_year = maintenance_cost_per_m_dike * (
                (
                    riverine_dike_heights_current_fps[
                        riverine_dike_heights_current_fps > 0
                    ].size
                    * 100
                    * 2
                )
                + (
                    coastal_dike_heights_current_fps[
                        coastal_dike_heights_current_fps > 0
                    ].size
                    * 100
                )
            )

            hh_config = self.model.config["agents"]["households"]
            discount_rate = hh_config.get("discount_rate", 0.03)
            base_year = hh_config.get("start_simulation_year", 2020)
            elapsed_years = max(self.model.current_time.year - base_year, 0)
            discount_factor = 1.0 / ((1.0 + discount_rate) ** elapsed_years)

            if self.subbasin_status.get(subbasin) == "adapted":
                self._dike_investment_costs_USD += maintenance_cost_per_year
                self._dike_investment_costs_USD_discounted += (
                    maintenance_cost_per_year * discount_factor
                )
                self._dike_investment_costs_USD_subbasins[subbasin] = (
                    self._dike_investment_costs_USD_subbasins.get(subbasin, 0.0)
                    + maintenance_cost_per_year
                )
                self._dike_investment_costs_USD_subbasins_discounted[subbasin] = (
                    self._dike_investment_costs_USD_subbasins_discounted.get(
                        subbasin, 0.0
                    )
                    + maintenance_cost_per_year * discount_factor
                )

            if not self.positive_npv_subbasins[subbasin]:
                continue

            if model_removal_flood_protection_standards:
                ead_no_flood_protection_standard = float(
                    hh_ead_no_fps[households].sum()
                )
                # also calculate the damage reduction of current fps compared to no fps
                damage_reduction_no_fps = ead_no_flood_protection_standard - current_ead
                damage_reduction_no_fps *= indirect_damages

                if maintenance_cost_per_year > damage_reduction_no_fps:
                    self.model.logger.info(
                        "Maintenance cost per year for subbasin %s exceeds damage reduction of current flood protection standard. Removing flood protection.",
                        subbasin,
                    )
                    self.flood_protection_standard_subbasins[subbasin] = 0
                    continue

            maintenance_cost_discounted = self._apply_cumulative_time_discounting(
                maintenance_cost_per_year
            )

            if (
                self._apply_cumulative_time_discounting(damage_reduction)
                > total_cost + maintenance_cost_discounted
            ):
                self.flood_protection_standard_subbasins[subbasin] = altered_fps
                self.model.logger.info(
                    "Upgraded flood protection standard for subbasin %s from %d to %d",
                    subbasin,
                    current_fps,
                    altered_fps,
                )
                self._dike_investment_costs_USD += total_cost
                self._dike_investment_costs_USD_discounted += (
                    total_cost * discount_factor
                )
                self._dike_investment_costs_USD_subbasins[subbasin] = (
                    self._dike_investment_costs_USD_subbasins.get(subbasin, 0.0)
                    + total_cost
                )
                self._dike_investment_costs_USD_subbasins_discounted[subbasin] = (
                    self._dike_investment_costs_USD_subbasins_discounted.get(
                        subbasin, 0.0
                    )
                    + total_cost * discount_factor
                )
                self.subbasin_status[subbasin] = "adapted"
            else:
                self.positive_npv_subbasins[subbasin] = False

    def calculate_EAD(self) -> None | float:
        """Calculate the expected annual damage (EAD) for the current year.

        EAD is computed by integrating total flood damage over the exceedance
        probability curve (trapezoid rule across return periods).

        Returns:
            EAD in euros, or None if adaptation is disabled, it is not January 1st,
            or flood risk functionality is not available.
        """
        # should also only be calculated if adaptation is turned on in the config file and it is the first of jan otherwise it is not needed
        if not self.config["adaptation"]["enabled"]:
            return  # exit because adaptation is not enabled in the config file
        if not (
            self.model.current_time.month == 1 and self.model.current_time.day == 1
        ):
            return

        households = self.agents.households
        if not hasattr(households, "flood_risk_module"):
            return None
        return_periods = households.return_periods

        total_damage_per_rp = np.zeros(len(return_periods), dtype=np.float64)
        for i, return_period in enumerate(return_periods):
            flood_map = households.flood_maps[return_period]
            total_damage_per_rp[i] = households.flood_risk_module.flood(flood_map)

        # sort by descending return period → ascending exceedance probability for trapezoid
        sorted_rp = np.argsort(return_periods)[::-1]
        exceedance_probabilities = 1.0 / return_periods[sorted_rp]
        sorted_damages = total_damage_per_rp[sorted_rp]

        EAD = np.trapezoid(sorted_damages, x=exceedance_probabilities)
        return EAD

    def calculate_equity_indicator(self) -> None | float:
        # should also only be calculated if adaptation is turned on in the config file otherwise it is not needed
        """Calculate the equity for the current year.

        Returns:
         the equity indicator value.
        """
        if not self.config["adaptation"]["enabled"]:
            return  # exit because adaptation is not enabled in the config file
        if not (
            self.model.current_time.month == 1 and self.model.current_time.day == 1
        ):
            return
        # this is defined by the exposure inequalty
        equity_index = 0.7  # this should become an actual calculation
        return equity_index

    def calculate_ecosystem_indicator(self) -> None | float:
        # should also only be calculated if adaptation is turned on in the config file otherwise it is not needed
        """Calculate the ecosystem health for the current year.

        Returns:
        the ecosystem indicator value.
        """
        if not self.config["adaptation"]["enabled"]:
            return  # exit because adaptation is not enabled in the config file
        if not (
            self.model.current_time.month == 1 and self.model.current_time.day == 1
        ):
            return

        # assign values per landuse type (maybe store in dictionary) (what do we base this on, tbd find literature)
        from geb.hydrology.landcovers import (
            FOREST,
            GRASSLAND_LIKE,
            NON_PADDY_IRRIGATED,
            OPEN_WATER,
            PADDY_IRRIGATED,
            SEALED,
        )

        values_per_land_use_type = {
            FOREST: 1.0,  # highest ecosystem quality
            GRASSLAND_LIKE: 0.7,
            OPEN_WATER: 0.6,
            PADDY_IRRIGATED: 0.3,
            NON_PADDY_IRRIGATED: 0.3,
            SEALED: 0.0,  # lowest ecosystem quality
        }

        # land use type per HRU and also area
        land_use_type_per_HRU = self.model.hydrology.HRU.var.land_use_type.copy()
        # farmers' fields are valued as cropland, also when rainfed or fallow
        # (grassland-like land use)
        land_use_type_per_HRU[
            (self.model.hydrology.HRU.var.land_owners != -1)
            & (land_use_type_per_HRU == GRASSLAND_LIKE)
        ] = NON_PADDY_IRRIGATED
        area_per_HRU = self.model.hydrology.HRU.var.cell_area

        # multiply the values with the area of each land use type
        # sum these
        weighted_sum = sum(
            np.sum(area_per_HRU[land_use_type_per_HRU == land_use_type]) * value
            for land_use_type, value in values_per_land_use_type.items()
        )

        # divide by total catchment area
        total_catchment_area = area_per_HRU.sum()
        ecosystem_indicator = weighted_sum / total_catchment_area

        return ecosystem_indicator

    def apply_adaptation(self, triggered: list) -> None:
        """Apply the adaptation measures decided in the adaptation function.

        Args:
            triggered: List of adaptation triggers that were activated.

        Raises:
            ValueError: If ``adaptation_fraction`` is not in [0, 1].
        """
        if not self.config["adaptation"]["enabled"]:
            return  # exit because adaptation is not enabled in the config file
        if not (
            self.model.current_time.month == 1 and self.model.current_time.day == 1
        ):
            return  # exits because it is not the first of January

        if "EAD" in triggered:
            # the government decides which measure to apply based on what triggered the need for adaptation
            # apply updating the building structure but this takes the number of households that are adapting as input so we fist need to define that
            adaptation_fraction = self.config["adaptation"]["adaptation_fraction"]
            if not (0.0 <= adaptation_fraction <= 1.0):
                raise ValueError(
                    f"adaptation_fraction must be in [0, 1], got {adaptation_fraction}"
                )
            # figure out which buildings are marked as flooded in this year
            household_agents = self.agents.households
            flooded_buildings_mask = set(
                household_agents.buildings.loc[
                    household_agents.buildings["flooded"] == True, "id"
                ].astype(int)
            )
            # figure out which households are in these flooded buildings
            households_in_flooded_buildings = np.where(
                pd.Series(household_agents.var.building_id_of_household.data).isin(
                    flooded_buildings_mask
                )
            )[0]
            # the government decides who of those are adapting, we only pick a fraction as specified in the config file
            n_to_adapt = min(
                int(len(households_in_flooded_buildings) * adaptation_fraction),
                len(households_in_flooded_buildings),
            )
            adapting_households_sample = np.random.choice(
                households_in_flooded_buildings, size=n_to_adapt, replace=False
            )
            # use the function to floodproof the buildings of the households who are selected to adapt.
            household_agents.update_building_adaptation_status(
                adapting_households_sample
            )
            print(
                f"the government adapted {n_to_adapt} of the {len(households_in_flooded_buildings)} households in the floodzone by floodproofing their buildings"
            )

        # if "equity_indicator" in triggered:
        #     # apply subsidies" --> maybe we can change who the subsidies are applied to but idk if that would make it better
        #     # this piece of code is still in Veerle's branch so can be uncommented when merged
        #     self.provide_subsidies()

        if "ecosystem_indicator" in triggered:
            # apply reforestation --> to do: but maybe a percentage of the suitable areas instead of all suitable areas
            # the threshold for the reforestation amount can be set in the config file under forest_reforestation_potential_threshold, set to 0.9 to convert only the top 10% suitable areas in the model.yml
            self.prepare_modified_soil_maps_for_forest()

    @property
    def flood_protection_standard_subbasins(self) -> dict[int, int]:
        """Get the flood protection standard for each subbasin.

        Returns:
            A dictionary mapping subbasin IDs to their flood protection standards.
        """
        return (
            self.agents.households.flood_risk_module.flood_protection_standard_subbasins
        )

    @property
    def dike_investment_costs_USD(self) -> float:
        """Get cumulative undiscounted total dike investment and maintenance costs in USD.

        Returns:
            Cumulative undiscounted total dike costs in USD.
        """
        return np.float64(self._dike_investment_costs_USD)

    @property
    def dike_investment_costs_USD_discounted(self) -> float:
        """Get cumulative discounted total dike investment and maintenance costs in USD.

        Returns:
            Cumulative discounted total dike costs in USD.
        """
        return np.float64(self._dike_investment_costs_USD_discounted)

    @property
    def dike_investment_costs_subbasins(self) -> pd.DataFrame:
        """Get cumulative undiscounted dike costs per subbasin as a DataFrame.

        Returns:
            DataFrame with columns COMID and dike_investment_costs_USD.
        """
        comids = sorted(
            set(self.flood_protection_standard_subbasins.keys())
            | set(self._dike_investment_costs_USD_subbasins.keys())
        )
        return pd.DataFrame(
            {
                "COMID": comids,
                "dike_investment_costs_USD": [
                    self._dike_investment_costs_USD_subbasins.get(c, 0.0)
                    for c in comids
                ],
            }
        )

    @property
    def dike_investment_costs_subbasins_discounted(self) -> pd.DataFrame:
        """Get cumulative discounted dike costs per subbasin as a DataFrame.

        Returns:
            DataFrame with columns COMID and dike_investment_costs_USD_discounted.
        """
        comids = sorted(
            set(self.flood_protection_standard_subbasins.keys())
            | set(self._dike_investment_costs_USD_subbasins_discounted.keys())
        )
        return pd.DataFrame(
            {
                "COMID": comids,
                "dike_investment_costs_USD_discounted": [
                    self._dike_investment_costs_USD_subbasins_discounted.get(c, 0.0)
                    for c in comids
                ],
            }
        )
