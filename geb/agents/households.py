"""This module contains the Households agent class for simulating household behavior in the GEB model."""

from datetime import datetime, timedelta
from pathlib import Path
from typing import TYPE_CHECKING, Any, Callable

import geopandas as gpd
import numpy as np
import osmnx as ox
import pandas as pd
import xarray as xr

from geb.geb_types import ArrayFloat32, TwoDArrayFloat32
from geb.workflows.io import read_geom
from geb.workflows.raster import sample_from_map

from ..store import Bucket, DynamicArray
from ..workflows.io import read_array, read_table, read_zarr, write_geom
from .decision_module import DecisionModule
from .general import AgentBaseClass
from .modules.early_warning import EarlyWarningModule
from .modules.flood_risk import FloodRiskModule

if TYPE_CHECKING:
    from geb.agents import Agents
    from geb.model import GEBModel


class HouseholdVariables(Bucket):
    """Variables for the Households agent."""

    household_points: gpd.GeoDataFrame
    actions_taken: DynamicArray
    possible_measures: list[str]
    possible_warning_triggers: list[str]
    municipal_water_demand_per_capita_m3_baseline: ArrayFloat32
    water_demand_per_household_m3: ArrayFloat32
    income: DynamicArray
    income_category: DynamicArray
    building_id_of_household: DynamicArray
    wealth: DynamicArray
    locations: DynamicArray
    years_since_last_flood: DynamicArray
    risk_perception: DynamicArray
    sizes: DynamicArray
    water_efficiency_per_household: ArrayFloat32
    municipal_water_withdrawal_m3_per_capita_per_day_multiplier: pd.DataFrame
    risk_perc_max: float
    risk_perc_min: float
    risk_decr: float
    wlranges_and_measures: dict[str, Any]
    implementation_times: Any
    rail_curve: pd.DataFrame
    warning_trigger: DynamicArray
    evacuated: DynamicArray
    warning_level: DynamicArray
    warning_reached: DynamicArray
    response_probability: DynamicArray
    adaptation_costs: DynamicArray
    recommended_measures: DynamicArray
    time_adapted: DynamicArray
    max_dam_buildings_structure: float
    forest_curve: pd.DataFrame
    agriculture_curve: pd.DataFrame
    road_curves: pd.DataFrame
    adapted: DynamicArray
    relocated: DynamicArray
    max_dam_buildings_content: float
    max_dam_rail: float
    max_dam_forest_m2: float
    max_dam_agriculture_m2: float
    region_id: DynamicArray
    water_demand_per_household_year: int
    water_demand_per_household_m3_gridded: ArrayFloat32
    households_with_postal_codes: gpd.GeoDataFrame
    education_level: DynamicArray
    income: DynamicArray
    ead_usd_per_year: DynamicArray
    action_lead_time: DynamicArray
    buildings: gpd.GeoDataFrame
    adaptation_cost_scaler: float
    factor_change: float


class Households(AgentBaseClass):
    """This class implements the household agents."""

    var: HouseholdVariables
    buildings: pd.DataFrame
    roads: gpd.GeoDataFrame
    rail: gpd.GeoDataFrame
    postal_codes: gpd.GeoDataFrame
    buildings_structure_curve: pd.DataFrame
    buildings_content_curve: pd.DataFrame
    flood_maps: dict[int, xr.DataArray]
    return_periods: np.ndarray
    config: dict

    def __init__(
        self,
        model: GEBModel,
        agents: Agents,
        reduncancy: float,
    ) -> None:
        """Initialize the Households agent module.

        Args:
            model: The GEB model.
            agents: The class that includes all agent types (allowing easier communication between agents).
            reduncancy: a lot of data is saved in pre-allocated NumPy arrays.
                While this allows much faster operation, it does mean that the number of agents cannot
                grow beyond the size of the pre-allocated arrays. This parameter allows you to specify
                how much redundancy should be used. A lower redundancy means less memory is used, but the
                model crashes if the redundancy is insufficient. The redundancy is specified as a fraction of
                the number of agents, e.g. 0.2 means 20% more space is allocated than the number of agents.
        """
        super().__init__(model)

        self.logger = model.logger
        self.agents = agents
        self.reduncancy = reduncancy

        if self.model.simulate_hydrology:
            self.HRU = model.hydrology.HRU
            self.grid = model.hydrology.grid

        self.config = self.model.config["agents"]["households"]
        # Year in which to start modeling adaptation behaviour
        self.start_adaptation_year = self.model.config["agents"][
            "start_adaptation_year"
        ]
        self.decision_module = DecisionModule(model=self.model)
        if (
            self.config["adapt"]
            or self.model.config["agents"]["households"]["warning_response"]
        ):
            self.load_objects()
            self.flood_risk_module = FloodRiskModule(model=self.model, households=self)
            if self.config["adapt"]:
                self.flood_risk_perceptions = []  # Store the flood risk perceptions in here
                self.flood_risk_perceptions_statistics = []  # Store some statistics on flood risk perceptions here
            if self.model.config["agents"]["households"]["warning_response"]:
                self.early_warning_module = EarlyWarningModule(
                    model=self.model, households=self
                )
                if self.model.config["agents"]["households"]["warning_system"][
                    "warning_target"
                ]["critical_infrastructure"]["enabled"]:
                    self.load_critical_infrastructure()

        if self.model.in_spinup:
            self.spinup()

    @property
    def name(self) -> str:
        """Return the name of the agent type."""
        return "agents.households"

    def load_objects(self) -> None:
        """Load buildings, roads, and rail geometries from model files."""
        # Load buildings
        columns_to_load = [
            "id",
            "x",
            "y",
            "COST_STRUCTURAL_USD_SQM",
            "COST_CONTENTS_USD_SQM",
            "COMID",
            "distance_to_river_m",
            "distance_to_coastline_m",
            "GDLcode",
        ]

        self.buildings = read_table(
            self.model.files["geom"]["assets/open_building_map"],
            columns=columns_to_load,
        )

        self.buildings["object_type"] = (
            "building_unprotected"  # before it was "building_structure"
        )

        # Load roads
        self.roads = read_geom(self.model.files["geom"]["assets/roads"]).rename(  # ty:ignore[invalid-assignment]
            columns={"highway": "object_type"}
        )

        # Load rail
        self.rail = read_geom(self.model.files["geom"]["assets/rails"])
        self.rail["object_type"] = "rail"

        if self.model.config["forecasts"]["use"]:
            # Load postal codes --
            # TODO: maybe move it to another function? (not really an object)
            self.postal_codes = read_geom(self.model.files["geom"]["postal_codes"])

    def assign_household_wealth_and_income(self) -> None:
        """Assign household wealth and income attributes based on GLOPOP-S and OECD data."""
        # initiate array with wealth indices
        wealth_index = read_array(
            self.model.files["array"]["agents/households/wealth_index"]
        )
        self.var.wealth_index = DynamicArray(wealth_index, max_n=self.max_n)

        income_percentiles = read_array(
            self.model.files["array"]["agents/households/income_percentile"]
        )
        self.var.income_percentile = DynamicArray(income_percentiles, max_n=self.max_n)

        # assign household disposable income based on income percentile households
        # Income is already converted to USD during build
        income = read_array(self.model.files["array"]["agents/households/disp_income"])
        self.var.income = DynamicArray(income, max_n=self.max_n)

        # assign wealth based on income (dummy data, there are ratios available in literature)
        self.var.wealth = DynamicArray(2.5 * self.var.income.data, max_n=self.max_n)

    def update_building_attributes(self, drop_not_flooded: bool = False) -> None:
        """Update building attributes based on household data.

        Args:
            drop_not_flooded: If True, drop buildings that are not flooded. This can save memory and speed up the model.
        """
        # Start by computing n occupants from the var.building_id_of_household array
        building_id_of_household_series = pd.Series(
            self.var.building_id_of_household.data
        )

        # Drop NaNs and convert to string format (matching building ID format)
        building_id_of_household_counts = (
            building_id_of_household_series.dropna().astype(int).value_counts()
        )
        # Initialize occupants column
        self.buildings["n_occupants"] = 0

        # Map the counts back to the buildings dataframe
        self.buildings["n_occupants"] = (
            self.buildings["id"]
            .map(building_id_of_household_counts)
            .fillna(self.buildings["n_occupants"])
        )

        # Initialize dry floodproofing status
        self.buildings["flood_proofed"] = False

        # check if building overlaps with the flood map
        # get highest return period
        highest_return_period = self.return_periods.max()
        flood_map = self.flood_maps[highest_return_period].copy()

        # check if building geometry overlaps with flood map
        water_levels_building = sample_from_map(
            array=flood_map.values,
            coords=np.array([self.buildings["x"], self.buildings["y"]]).T,
            gt=flood_map.rio.transform().to_gdal(),
            out_of_bounds_value=0,
        )

        # Create a mask for buildings that overlap with the flood map and mark them as flooded
        self.buildings["flooded"] = water_levels_building > 0

        # drop buildings which are not flooded
        if drop_not_flooded:
            self.buildings = self.buildings[self.buildings["flooded"]]

    def update_building_adaptation_status(self, household_adapting: np.ndarray) -> None:
        """Update the floodproofing status of buildings based on adapting households."""
        # Extract and clean OSM IDs from adapting households
        building_id_of_household = pd.DataFrame(
            np.unique(self.var.building_id_of_household.data[household_adapting])
        ).dropna()
        building_id_of_household = building_id_of_household.astype(int).astype(str)
        building_id_of_household["flood_proofed"] = True
        building_id_of_household = building_id_of_household.set_index(0)

        # Add/Update the flood_proofed status in buildings based on OSM way IDs
        self.buildings["flood_proofed"] = (
            self.buildings["id"]
            .astype(str)
            .map(building_id_of_household["flood_proofed"])
        )

        # Replace NaNs with False (i.e., buildings not in the adapting households list)
        self.buildings["flood_proofed"] = self.buildings["flood_proofed"].fillna(False)

    def assign_income_category(
        self,
        income_values: DynamicArray,
    ) -> None:
        """
        Assigns income categories to households based on their income values.

        Args:
            income_values (DynamicArray): Array of income values for each household.
        """
        # Convert Income from absolute values to categories (1-5)
        # Use percentile-based categorization that handles duplicates
        income_series = pd.Series(np.asarray(income_values))

        percentiles = income_series.rank(method="average", pct=True)

        categories = pd.cut(
            percentiles,
            bins=[0, 0.2, 0.4, 0.6, 0.8, 1.0],
            labels=[1, 2, 3, 4, 5],
            include_lowest=True,
        )

        self.var.income_category[:] = categories.astype(np.int64).to_numpy()

    def assign_household_attributes(self) -> None:
        """Household locations are already sampled from population map in GEBModel.setup_population().

        These are loaded in the spinup() method.
        Here we assign additional attributes (dummy data) to the households that are used in the decision module.
        """
        # load household locations
        locations = read_array(self.model.files["array"]["agents/households/location"])
        self.max_n = int(locations.shape[0] * (1 + self.reduncancy) + 1)
        self.var.locations = DynamicArray(
            locations, max_n=self.max_n, extra_dims_names=["lonlat"]
        )

        region_id = read_array(self.model.files["array"]["agents/households/region_id"])
        self.var.region_id = DynamicArray(region_id, max_n=self.max_n)

        # load household sizes
        sizes = read_array(self.model.files["array"]["agents/households/size"])
        self.var.sizes = DynamicArray(sizes, max_n=self.max_n)

        self.var.municipal_water_demand_per_capita_m3_baseline = read_array(
            self.model.files["array"][
                "agents/households/municipal_water_withdrawal_per_capita_m3_baseline"
            ]
        )

        # set municipal water demand efficiency to 1.0 for all households
        self.var.water_efficiency_per_household = np.full_like(
            self.var.municipal_water_demand_per_capita_m3_baseline, 1.0, np.float32
        )

        self.var.municipal_water_withdrawal_m3_per_capita_per_day_multiplier = (
            read_table(
                self.model.files["table"][
                    "municipal_water_withdrawal_m3_per_capita_per_day_multiplier"
                ]
            )
        )

        # load building id household
        building_id_of_household = read_array(
            self.model.files["array"]["agents/households/building_id_of_household"]
        )
        self.var.building_id_of_household = DynamicArray(
            building_id_of_household, max_n=self.max_n
        )

        # update building attributes based on household data
        if self.config["adapt"]:
            self.load_objects()
            self.update_building_attributes()

        # load age household head
        age_household_head = read_array(
            self.model.files["array"]["agents/households/age_household_head"]
        )
        self.var.age_household_head = DynamicArray(age_household_head, max_n=self.max_n)

        # load education level household head
        education_level = read_array(
            self.model.files["array"]["agents/households/education_level"]
        )
        self.var.education_level = DynamicArray(education_level, max_n=self.max_n)

        # initiate array for adaptation status [0=not adapted, 1=dryfloodproofing implemented]
        self.var.adapted = DynamicArray(np.zeros(self.n, np.int32), max_n=self.max_n)

        # initiate array for adaptation status [0=not relocated, 1=relocated]
        self.var.relocated = DynamicArray(np.zeros(self.n, np.int32), max_n=self.max_n)

        # initiate array for warning state [0 = not warned, 1 = warned]
        self.var.warning_reached = DynamicArray(
            np.zeros(self.n, np.int32), max_n=self.max_n
        )

        # initiate array for warning level [0 = no warning, 1 = measures, 2 = evacuate]
        self.var.warning_level = DynamicArray(
            np.zeros(self.n, np.int32), max_n=self.max_n
        )

        # initiate array for storing the trigger of the warning
        self.var.possible_warning_triggers = ["critical_infrastructure", "water_levels"]
        self.var.warning_trigger = DynamicArray(
            np.zeros((self.n, len(self.var.possible_warning_triggers)), dtype=bool),
            extra_dims_names=["trigger_type"],
            max_n=self.max_n,
        )

        # initiate array for response probability (between 0 and 1)
        # using a fixed seed for reproducibility
        rng = np.random.default_rng(42)
        self.var.response_probability = DynamicArray(
            rng.random(self.n), max_n=self.max_n
        )

        # initiate array for evacuation status [0=not evacuated, 1=evacuated]
        self.var.evacuated = DynamicArray(
            np.zeros(self.n, np.int32),
            max_n=self.max_n,
            extra_dims_names=["evacuation_status"],
        )

        # this list defines the possible measures that can be recommended to/taken by households
        # TODO make the measures not hardcoded but create them automatically based on the loaded wl_ranges_and_measures and implementation times (currently this is hardcoded in the decision module,damage calculations as well, should be made more flexible)
        self.var.possible_measures = [
            "elevate possessions",
            "sandbags",
            "evacuate",
        ]

        # initiate array for storing the recommended measures received with the warnings
        self.var.recommended_measures = DynamicArray(
            np.zeros((self.n, len(self.var.possible_measures)), dtype=bool),
            max_n=self.max_n,
            extra_dims_names=["measure_type"],
        )

        # initiate array for storing the actions taken by the household
        self.var.actions_taken = DynamicArray(
            np.zeros((self.n, len(self.var.possible_measures)), dtype=bool),
            max_n=self.max_n,
            extra_dims_names=["measure_type"],
        )
        # initiate array for storing the lead time of the households action
        self.var.action_lead_time = DynamicArray(
            np.zeros(self.n, np.float32), max_n=self.max_n
        )

        # initiate array with risk perception [dummy data for now]
        self.var.risk_perc_min = self.model.config["agents"]["households"][
            "expected_utility"
        ]["flood_risk_calculations"]["risk_perception"]["min"]
        self.var.risk_perc_max = self.model.config["agents"]["households"][
            "expected_utility"
        ]["flood_risk_calculations"]["risk_perception"]["max"]
        self.var.risk_decr = self.model.config["agents"]["households"][
            "expected_utility"
        ]["flood_risk_calculations"]["risk_perception"]["coef"]

        risk_perception = np.full(self.n, self.var.risk_perc_min)
        self.var.risk_perception = DynamicArray(risk_perception, max_n=self.max_n)

        # initiate array with risk aversion [fixed for now]
        self.var.risk_aversion = DynamicArray(np.full(self.n, 1), max_n=self.max_n)

        # initiate array with time adapted
        self.var.time_adapted = DynamicArray(
            np.zeros(self.n, np.int32), max_n=self.max_n
        )

        # initiate array with time since last flood
        self.var.years_since_last_flood = DynamicArray(
            np.full(self.n, 25, np.int32), max_n=self.max_n
        )

        # assign income and wealth attributes
        self.assign_household_wealth_and_income()

        # iniate array with income category to compute communication efficiency probability for warnings later
        self.var.income_category = DynamicArray(
            np.zeros(self.n, np.int64), max_n=self.max_n
        )

        self.assign_income_category(self.var.income)

        # Load adaptation and relocation cost scaler
        self.var.adaptation_cost_scaler = self.model.config["agents"]["households"][
            "adaptation_cost_scaler"
        ]

        # initiate array with RANDOM annual adaptation costs [dummy data for now, values are available in literature]
        adaptation_costs = np.full(
            self.n,
            10_800  # adaptation costs Europe
            * self.var.adaptation_cost_scaler,  # Scaling to local costs
            np.float32,
        )
        r_loan = self.config["loan_rate"]  # interest rate
        loan_duration = self.config["loan_duration"]  # years
        annual_adaptation_costs = adaptation_costs * (
            r_loan * (1 + r_loan) ** loan_duration / ((1 + r_loan) ** loan_duration - 1)
        )

        self.var.adaptation_costs = DynamicArray(
            annual_adaptation_costs, max_n=self.max_n
        )

        # load household points
        household_points = gpd.GeoDataFrame(
            geometry=gpd.points_from_xy(
                self.var.locations.data[:, 0], self.var.locations.data[:, 1]
            ),
            crs="EPSG:4326",
        )
        self.var.household_points = household_points
        household_points.to_parquet(
            self.model.output_folder / "household_points.geoparquet"
        )
        # initiate an array with expected annual damages (EAD) for each household
        self.var.ead_usd_per_year = DynamicArray(
            np.zeros(self.n, np.float32), max_n=self.max_n
        )

        self.model.logger.info(
            f"Household attributes assigned for {self.n} households with {self.population} people."
        )

    def assign_households_and_buildings_to_postal_codes(self) -> None:
        """This function associates the household points with their postal codes to get the correct geometry for the warning function."""
        # Associate households with their postal codes to use it later in the warning function
        postal_codes = self.postal_codes.copy()
        postal_codes["postcode"] = postal_codes["postcode"].astype(str)

        # Buildings
        buildings = self.buildings.copy()
        # Associate buildings with their postal codes to use it later in the warning function
        buildings.to_crs(
            postal_codes.crs, inplace=True
        )  # Change to the same CRS as the postal codes

        # Use representative points of the building geometries to check which postal code they are in
        # This is done to avoid issues with sliver polygons and to ensure that each building is assigned to a single postal code
        representative_points = buildings.copy()
        representative_points["building_geometry"] = representative_points.geometry
        representative_points["geometry"] = (
            representative_points.geometry.representative_point()
        )

        buildings_with_postal_codes = gpd.sjoin(
            representative_points,
            postal_codes[["postcode", "geometry"]],
            how="left",
            predicate="within",
        )

        buildings_with_postal_codes["geometry"] = buildings_with_postal_codes[
            "building_geometry"
        ]
        buildings_with_postal_codes = buildings_with_postal_codes.set_geometry(
            "geometry"
        )
        buildings_with_postal_codes = buildings_with_postal_codes.drop(
            columns=["building_geometry", "index_right"]
        )

        write_geom(
            buildings_with_postal_codes,
            filepath=self.model.output_folder / "buildings_w_postal_codes.geoparquet",
        )

        # TODO: Understand why it does not work if it is just self.buildings
        self.var.buildings = buildings_with_postal_codes

        # Households
        # Associate households with their postal codes to use it later in the warning function
        households = self.var.household_points.copy()
        households.to_crs(
            postal_codes.crs, inplace=True
        )  # Change to the same CRS as the postal codes

        households_with_postal_codes = gpd.sjoin(
            households,
            postal_codes[["postcode", "geometry"]],
            how="left",
            predicate="intersects",
        )

        # Drop columns that are not needed
        households_with_postal_codes = households_with_postal_codes.drop(
            columns=["index_right"]
        )
        households_with_postal_codes.to_parquet(
            self.model.output_folder / "household_points_w_postal_codes.geoparquet"
        )

        self.var.households_with_postal_codes = households_with_postal_codes

        self.model.logger.info(
            f"{len(households_with_postal_codes[households_with_postal_codes['postcode'].notnull()])} households assigned to {households_with_postal_codes['postcode'].nunique()} postal codes."
        )

    def update_risk_perceptions(self) -> None:
        """Update the risk perceptions of households based on the latest flood data."""
        # update timer
        self.var.years_since_last_flood.data += 1

        # Here we update flood risk perception based on actual floods that have happened and whether a household was flooded (yes/no)
        if self.config["adapt_to_actual_floods"]:
            # Find the flood event that corresponds to the current time (in the model)
            for event in self.flood_events:
                end: datetime = event["end_time"]

                if (
                    self.model.current_time == end + timedelta(days=14)
                ):  # Households won't start to immediately think about adapting after a flood occurs. For now an assumption, that after 2 weeks they will start adapting
                    # Open the flood map
                    flood_map_name: str = f"{event['start_time'].strftime('%Y%m%dT%H%M%S')} - {event['end_time'].strftime('%Y%m%dT%H%M%S')}.zarr"
                    flood_map_path: Path = (
                        self.model.output_folder / "flood_maps" / flood_map_name
                    )

                    flood_map: xr.DataArray = read_zarr(flood_map_path)

                    buildings = (
                        self.buildings.copy()
                    )  # Make copy of buildings to be safe

                    buildings_proj = buildings.to_crs(
                        flood_map.rio.crs
                    )  # Reproject buildings to flood map

                    # get building centroids
                    xs = buildings_proj.geometry.centroid.x.values
                    ys = buildings_proj.geometry.centroid.y.values

                    # Interpolate flood depths at building centroids
                    depths = flood_map.interp(x=("points", xs), y=("points", ys)).values
                    depths = np.nan_to_num(
                        depths, nan=0.0
                    )  # replace NaNs outside the raster with 0

                    # Identify flooded buildings (more than 5cm of water)
                    buildings_proj["flooded"] = depths > 0.05

                    # Find households located in flooded buildings
                    flooded_building_ids = set(
                        buildings_proj.loc[buildings_proj["flooded"], "id"]
                    )

                    flooded_households = np.isin(
                        self.var.building_id_of_household,
                        list(flooded_building_ids),
                    )

                    # Reset years_since_last_flood to 0 for flooded households
                    self.var.years_since_last_flood.data[flooded_households] = 0

                    # Some debugging print statements
                    n_buildings = len(buildings_proj)
                    n_flooded_buildings = buildings_proj["flooded"].sum()
                    n_flooded_households = flooded_households.sum()

                    self.model.logger.info(
                        f"Flooded buildings: {n_flooded_buildings}/{n_buildings}, "
                        f"Flooded households: {n_flooded_households}"
                    )

        else:
            flooded_household_indices = self.flood_risk_module.return_period_flood()
            self.var.years_since_last_flood.data[flooded_household_indices] = 0

        self.var.risk_perception.data = (
            self.var.risk_perc_max
            * 1.6 ** (self.var.risk_decr * self.var.years_since_last_flood.data)
            + self.var.risk_perc_min
        )

        stats = {
            "time": self.model.current_time,
            "min_risk": np.min(self.var.risk_perception.data),
            "max_risk": np.max(self.var.risk_perception.data),
            "mean_risk": np.mean(self.var.risk_perception.data),
        }
        self.flood_risk_perceptions_statistics.append(stats)

        # Append and save floor risk perception data spatially (only exported when adapt_to_actual_floods is enabled)
        if self.config["adapt_to_actual_floods"]:
            df = pd.DataFrame(
                {
                    "time": [self.model.current_time]
                    * self.var.locations.data.shape[0],
                    "x": self.var.locations.data[:, 0],
                    "y": self.var.locations.data[:, 1],
                    "risk_perception": self.var.risk_perception.data,
                    "years_since_last_flood": self.var.years_since_last_flood.data,
                }
            )
            self.flood_risk_perceptions.append(df)

    def load_critical_infrastructure(self) -> None:
        """Load critical infrastructure elements (vulnerable and emergency facilities, energy substations) and assign them to postal codes.

        NOTE: This function is currently disabled due to missing infrastructure data.
        """
        asset_types = self.model.config["agents"]["households"]["warning_system"][
            "warning_target"
        ]["critical_infrastructure"]["asset_type"]
        # Load postal codes
        postal_codes = self.postal_codes.copy()

        # Get critical facilities (vulnerable and emergency) and update buildings with relevant attributes
        # TODO move loading of critical facilities to build phase and save it as a file, instead of loading it from OSM every time in the spinup
        if self.model.config["agents"]["households"]["warning_system"][
            "warning_target"
        ]["critical_infrastructure"]["get_critical_facilities"]:
            self.get_critical_facilities()

        # Assign critical facilities to postal codes
        for asset_type in asset_types:
            assets = read_geom(self.model.files["geom"][f"assets/{asset_type}"])
            self.assign_critical_infrastructure_to_postal_codes(
                assets, asset_type, postal_codes
            )

    def get_critical_facilities(self) -> None:
        """Extract critical infrastructure elements (vulnerable and emergency facilities) from OSM using the catchment polygon as boundary."""
        catchment_boundary = read_geom(self.model.files["geom"]["catchment_boundary"])

        # OSM needs a shapely geometry in EPSG:4326
        catchment_boundary = catchment_boundary.to_crs(epsg=4326)
        catchment_boundary = catchment_boundary.geometry.iloc[0]

        # Define the crs for the output data
        wanted_crs = self.model.config["hazards"]["floods"]["crs"]

        # Define the queries for vulnerable and emergency facilities
        # These queries are based on OSM tags, you can modify them as needed
        # OSMnx considers an AND statement across different tag keys, so we need to split queries and then combine them later
        queries: dict[str, dict[str, bool | str | list[str]]] = {
            "vulnerable_facilities_query": {
                "amenity": [
                    "hospital",
                    "school",
                    "kindergarten",
                    "nursing_home",
                    "childcare",
                ]
            },
            "emergency_facilities_query1": {"amenity": ["fire_station", "police"]},
            "emergency_facilities_query2": {"emergency": ["ambulance_station"]},
        }

        # Extract the wanted facilities from OSM using the queries
        gdf = {}
        for key, query in queries.items():
            gdf[key] = ox.features_from_polygon(catchment_boundary, query)

        # Combine emergency facilities from all queries
        all_critical_facilities = gpd.GeoDataFrame(
            pd.concat(
                [
                    gdf["emergency_facilities_query1"],
                    gdf["emergency_facilities_query2"],
                    gdf["vulnerable_facilities_query"],
                ],
                ignore_index=True,
            )
        )

        # Reproject the facilities to the wanted CRS and save them
        all_critical_facilities.insert(0, "id", all_critical_facilities.index + 1)
        all_critical_facilities.to_crs(wanted_crs, inplace=True)

        # TODO: change this to write_geom
        save_path = (
            self.model.input_folder
            / "geom"
            / "assets"
            / "critical_facilities.geoparquet"
        )
        all_critical_facilities.to_parquet(save_path)
        self.model.logger.info(
            f"Loaded {len(all_critical_facilities)} critical facilities."
        )

        # Update buildings with critical infrastructure attributes
        buildings = self.update_buildings_w_critical_infrastructure(
            all_critical_facilities
        )

        # Save updated buildings with critical infrastructure attributes
        save_path = (
            self.model.input_folder
            / "geom"
            / "assets"
            / "buildings_with_critical_facilities.geoparquet"
        )
        buildings.to_parquet(save_path)

        # Update the buildings (global variable) for later use
        self.buildings = pd.DataFrame(buildings).drop("geometry", axis=1)
        # self.buildings = buildings

    def update_buildings_w_critical_infrastructure(
        self, critical_infrastructure: gpd.GeoDataFrame
    ) -> gpd.GeoDataFrame:
        """Update buildings layer with critical infrastructure attributes via spatial intersection.

        Args:
            critical_infrastructure: Iterable of GeoDataFrames representing different sets of
                critical infrastructure (e.g., vulnerable facilities, emergency facilities).

        Returns:
            Copy of buildings with updated attributes from critical infrastructure data where spatial intersections occurred.
        """
        buildings = gpd.GeoDataFrame(
            self.buildings,
            geometry=gpd.points_from_xy(self.buildings["x"], self.buildings["y"]),
            crs="EPSG:4326",
        )
        # TODO: check if this function is needed with the new OBM data

        # Spatial join: find which facility features intersect which buildings
        joined = gpd.sjoin(
            buildings,
            critical_infrastructure,
            how="left",
            predicate="intersects",
            lsuffix="bld",
            rsuffix="fac",
        )

        # Take only the first match for each building
        # This is to avoid duplicating buildings if they intersect with multiple facilities
        joined = joined[~joined.index.duplicated(keep="first")]

        # Identify shared columns
        common_cols = buildings.columns.intersection(critical_infrastructure.columns)
        common_cols = [
            col for col in common_cols if col not in ("geometry", "index_right")
        ]

        # Replace only where there was a match in the column name
        for col in common_cols:
            col_fac = f"{col}_fac"
            if col_fac in joined.columns:
                buildings[col] = joined[col_fac].combine_first(buildings[col])

        return buildings

    def assign_critical_infrastructure_to_postal_codes(
        self, assets: gpd.GeoDataFrame, asset_type: str, postal_codes: gpd.GeoDataFrame
    ) -> None:
        """Assign critical infrastructure assets to postal codes based on spatial proximity. Every postal code gets assigned to the nearest asset.

        Args:
            assets: GeoDataFrame of critical infrastructure assets.
            asset_type: Type of critical infrastructure assets.
            postal_codes: GeoDataFrame of postal codes.

        Raises:
            ValueError: If the asset type is not recognized.
        """
        if asset_type == "energy_substations":
            postal_codes_with_assets = gpd.sjoin_nearest(
                postal_codes,
                assets[["fid", "geometry"]],
                how="left",
                distance_col="distance",
            )
            # Rename the fid_right column for clarity
            postal_codes_with_assets = postal_codes_with_assets.rename(
                columns={"fid_right": "asset_id"}
            )

        elif asset_type == "critical_facilities":
            critical_facilities_centroid = assets.copy()
            critical_facilities_centroid["geometry"] = (
                critical_facilities_centroid.geometry.centroid
            )

            # Spatial join to assign postal codes to critical facilities based on their centroid
            critical_facilities_with_postal_codes = gpd.sjoin(
                critical_facilities_centroid[
                    ["id", "addr:city", "amenity", "name", "source", "geometry"]
                ],
                postal_codes[["postcode", "geometry"]],
                how="left",
                predicate="within",
            )
            critical_facilities_with_postal_codes = (
                critical_facilities_with_postal_codes.drop(columns=["index_right"])
            )

            # Rename the id column for clarity and drop fid so it can save to gpkg
            postal_codes_with_assets = critical_facilities_with_postal_codes.rename(
                columns={"id": "asset_id"}
            )
        else:
            raise ValueError(
                f"Invalid asset type: {asset_type}. Must be 'energy_substations' or 'critical_facilities'. Will be elaborated later to include more types of critical infrastructure assets."
            )
        # TODO: need to improve this with Thiessen polygons or similar

        # Save the postal codes with associated critical infrastructure assets to a file
        path = (
            self.model.input_folder
            / "geom"
            / "assets"
            / f"postal_codes_with_critical_infrastructure_{asset_type}.geoparquet"
        )
        postal_codes_with_assets.to_parquet(path)

    def calculate_distance_between_buildings(
        self,
        sampled_buildings_xy: np.ndarray,
        households_exposed_to_flooding: np.ndarray,
    ) -> np.ndarray:
        """Calculate distances between exposed-household buildings and sampled buildings.

        Args:
            sampled_buildings_xy: Array of sampled building coordinates (WGS84
                longitude/latitude in decimal degrees).
                Expected shape is either
                ``(n_households, n_buildings, 2)`` or ``(n_households, 2, n_buildings)``.
            households_exposed_to_flooding: Indices of households exposed to flooding.

        Returns:
            A 2D array of distances (meters) with shape
            ``(n_households, n_buildings)``.

        Raises:
            ValueError: If the sampled coordinate array has an invalid shape.
            ValueError: If the number of sampled rows does not match the number of
                exposed households.
            ValueError: If an exposed household references a building ID that is not
                present in the building table.
        """
        sampled_coords_m: np.ndarray = np.asarray(sampled_buildings_xy)
        if sampled_coords_m.ndim != 3:
            raise ValueError(
                "sampled_buildings_xy must be a 3D array with sampled coordinates."
            )

        # Accept both historical and current layouts by normalizing to
        # (n_households, n_buildings, 2).
        if sampled_coords_m.shape[1] == 2:
            sampled_coords_m = np.moveaxis(sampled_coords_m, 1, 2)
        elif sampled_coords_m.shape[2] != 2:
            raise ValueError(
                "sampled_buildings_xy must have one axis of length 2 for x/y coordinates."
            )

        n_households: int = households_exposed_to_flooding.size
        if sampled_coords_m.shape[0] != n_households:
            raise ValueError(
                "Number of sampled coordinate rows must match exposed households."
            )

        building_ids_of_households: np.ndarray = self.var.building_id_of_household.data[
            households_exposed_to_flooding
        ]

        building_coords_by_id: pd.DataFrame = self.buildings.set_index("id")[["x", "y"]]
        household_coords_df: pd.DataFrame = building_coords_by_id.reindex(
            building_ids_of_households
        )
        if household_coords_df.isna().any(axis=None):
            n_missing_ids: int = int(household_coords_df.isna().any(axis=1).sum())
            raise ValueError(
                f"Could not find coordinates for {n_missing_ids} exposed household building IDs."
            )

        household_coords_deg: np.ndarray = household_coords_df.to_numpy(
            dtype=np.float64
        )

        # Use a vectorized equirectangular approximation on lon/lat to avoid costly
        # reprojection while still returning distances in meters.
        earth_radius_m: float = 6_371_008.8
        household_lon_rad: np.ndarray = np.deg2rad(household_coords_deg[:, 0])[
            :, np.newaxis
        ]
        household_lat_rad: np.ndarray = np.deg2rad(household_coords_deg[:, 1])[
            :, np.newaxis
        ]
        sampled_lon_rad: np.ndarray = np.deg2rad(sampled_coords_m[:, :, 0])
        sampled_lat_rad: np.ndarray = np.deg2rad(sampled_coords_m[:, :, 1])

        delta_lon_rad: np.ndarray = sampled_lon_rad - household_lon_rad
        delta_lat_rad: np.ndarray = sampled_lat_rad - household_lat_rad
        mean_lat_rad: np.ndarray = (sampled_lat_rad + household_lat_rad) * 0.5

        x_component: np.ndarray = delta_lon_rad * np.cos(mean_lat_rad)
        distances_m: np.ndarray = earth_radius_m * np.sqrt(
            x_component * x_component + delta_lat_rad * delta_lat_rad
        )
        return distances_m

    def sample_buildings_for_relocation(
        self, n_buildings: int = 10, outside_floodplain: bool = True
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Sample relocation candidates for flood-exposed households.

        This implementation uses chunked vectorized sampling to keep memory usage
        bounded while remaining much faster than per-household Python loops.

        Args:
            n_buildings: Number of buildings to sample for relocation.
            outside_floodplain: If True, only sample buildings outside the floodplain.

        Returns:
            Tuple containing sampled building IDs, distances to coastline (m), and
            distances to river (m). Each array has shape
            (n_exposed_households, n_buildings).

        Raises:
            ValueError: If n_buildings is not a positive integer.
            ValueError: If the number of buildings to sample exceeds the available buildings.
        """
        if n_buildings <= 0:
            raise ValueError("n_buildings must be a positive integer.")

        # copy the households_exposed_to_flooding array to avoid modifying the original
        households_exposed_to_flooding = self.households_exposed_to_flooding.copy()

        if outside_floodplain:
            building_ids = self.buildings.loc[
                ~self.buildings["flooded"], "id"
            ].to_numpy()
            distance_to_coastline = self.buildings.loc[
                ~self.buildings["flooded"], "distance_to_coastline_m"
            ].to_numpy()
            distance_to_river = self.buildings.loc[
                ~self.buildings["flooded"], "distance_to_river_m"
            ].to_numpy()
            buildings_x = self.buildings.loc[~self.buildings["flooded"], "x"].to_numpy()
            buildings_y = self.buildings.loc[~self.buildings["flooded"], "y"].to_numpy()
        else:
            building_ids = self.buildings["id"].to_numpy()
            distance_to_coastline = self.buildings["distance_to_coastline_m"].to_numpy()
            distance_to_river = self.buildings["distance_to_river_m"].to_numpy()
            buildings_x = self.buildings["x"].to_numpy()
            buildings_y = self.buildings["y"].to_numpy()

        n_samples = households_exposed_to_flooding.size
        n_candidates: int = len(building_ids)

        if n_buildings > n_candidates:
            raise ValueError(
                f"Cannot sample {n_buildings} buildings from "
                f"{n_candidates} available buildings without replacement."
            )

        if n_samples == 0:
            empty_shape: tuple[int, int] = (0, n_buildings)
            return (
                np.empty(empty_shape, dtype=building_ids.dtype),
                np.empty(empty_shape, dtype=distance_to_coastline.dtype),
                np.empty(empty_shape, dtype=distance_to_river.dtype),
            )

        # this approach could result in the same building being sampled multiple times for different households, but it is much faster than sampling without replacement for each household individually.
        indices = np.random.randint(
            low=0, high=n_candidates, size=(n_samples, n_buildings)
        )
        sampled_building_ids = building_ids[indices]
        sampled_distance_to_coastline = distance_to_coastline[indices]
        sampled_distance_to_river = distance_to_river[indices]
        sampled_buildings_xy = np.stack(
            (buildings_x[indices], buildings_y[indices]), axis=2
        )
        # calculate distances between sampled buildings and households
        sampled_distances = self.calculate_distance_between_buildings(
            sampled_buildings_xy, households_exposed_to_flooding
        )

        return (
            sampled_building_ids,
            sampled_distance_to_coastline,
            sampled_distance_to_river,
            sampled_distances,
        )

    def decide_household_strategy(self) -> None:
        """This function calculates the utility of adapting to flood risk for each household and decides whether to adapt or not."""
        # update risk perceptions
        self.update_risk_perceptions()

        # make a copy of households exposed to flooding to use for relocation decisions
        households_exposed_to_flooding = self.households_exposed_to_flooding.copy()

        # calculate damages for adapting and not adapting households based on building footprints
        # calculate expected utilities
        damages_do_not_adapt, damages_adapt = (
            self.flood_risk_module.calculate_building_flood_damages(
                dynamic=False,
                export_building_damages=self.model.config["agents"]["households"][
                    "export_building_damages"
                ],
                export_building_damages_years=self.model.config["agents"]["households"][
                    "export_building_damages_years"
                ],
            )
        )

        # Load GDP projection
        if hasattr(self.var, "factor_change"):
            GDP_i_t = self.var.factor_change
        else:
            GDP_i_t = 1
        damages_do_not_adapt *= (
            GDP_i_t  # scaled by change in gdp from base to current year
        )
        damages_adapt *= GDP_i_t  # scaled by change in gdp from base to current year
        # calculate expected utilities
        if (
            self.config["dry_floodproofing"]
            or self.model.current_time.year <= self.start_adaptation_year
        ):
            EU_adapt = self.decision_module.calcEU_adapt_flood(
                geom_id="NoID",
                n_agents=self.n,
                wealth=self.var.wealth.data,
                income=self.var.income.data,
                expendature_cap=0.06,
                household_distance_to_coastline_m=self.household_distance_to_coastline_m,
                household_distance_to_river_m=self.household_distance_to_river_m,
                risk_perception=self.var.risk_perception.data,
                expected_damages_adapt=damages_adapt,
                adaptation_costs=self.var.adaptation_costs.data
                * GDP_i_t,  # scaled by change in gdp from base to current year
                time_adapted=self.var.time_adapted.data,
                loan_duration=self.config["loan_duration"],
                p_floods=1 / self.return_periods,
                T=self.config["decision_horizon"],
                r=self.config["discount_rate"],  # time discount rate
                sigma=1,
                GDP_i_t=GDP_i_t,  # scaled by change in gdp from base to current year
            )
        else:
            EU_adapt = np.full(self.n, -np.inf)

        EU_do_not_adapt = self.decision_module.calcEU_do_nothing_flood(
            geom_id="NoID",
            n_agents=self.n,
            wealth=self.var.wealth.data,
            income=self.var.income.data,
            household_distance_to_coastline_m=self.household_distance_to_coastline_m,
            household_distance_to_river_m=self.household_distance_to_river_m,
            risk_perception=self.var.risk_perception.data,
            expected_damages=damages_do_not_adapt,
            adapted=self.var.adapted.data,
            p_floods=1 / self.return_periods,
            T=self.config["decision_horizon"],
            r=self.config["discount_rate"],  # time discount rate
            sigma=1,
            GDP_i_t=GDP_i_t,  # scaled by change in gdp from base to current year
        )

        # fist sample building IDs to be considered for relocation
        if (
            self.config["relocate"]
            or self.model.current_time.year <= self.start_adaptation_year
        ):
            (
                sampled_building_ids,
                sampled_distance_to_coastline,
                sampled_distance_to_river,
                sampled_distances,
            ) = self.sample_buildings_for_relocation(
                n_buildings=10, outside_floodplain=True
            )

            building_idx, EU_relocate = self.decision_module.calcEU_relocate(
                geom_id="NoID",
                n_agents=households_exposed_to_flooding.size,
                wealth=self.var.wealth.data[households_exposed_to_flooding],
                income=self.var.income.data[households_exposed_to_flooding],
                distance_to_coastline_m=sampled_distance_to_coastline,
                distance_to_river_m=sampled_distance_to_river,
                distance_to_building_m=sampled_distances,
                max_migration_costs=500_000  # European relocation costs
                # Relocation costs are not affected by climate damages
                * GDP_i_t  # scaled by change in gdp from base to current year
                * self.var.adaptation_cost_scaler,  # Scaling to local costs
                T=self.config["decision_horizon"],
                r=self.config["discount_rate"],  # time discount rate
                sigma=1,
                GDP_i_t=GDP_i_t,  # scaled by change in gdp from base to current year
            )
        else:
            sampled_building_ids = np.full(
                (households_exposed_to_flooding.size, 10), -1, dtype=np.int32
            )
            EU_relocate = np.full(households_exposed_to_flooding.size, -np.inf)
            building_idx = np.full(households_exposed_to_flooding.size, 0)

        # fill array of all households with NaN values for relocation utility
        EU_relocate_full = np.full(self.n, -np.inf, dtype=np.float32)
        building_idx_full = np.full(self.n, -1, dtype=np.int32)
        building_ids_full = np.full(self.n, -1, dtype=np.int32)
        relocation_costs_full = np.zeros(self.n, dtype=np.float64)

        # fill the array with the calculated relocation utility for households exposed to flooding
        EU_relocate_full[households_exposed_to_flooding] = EU_relocate
        building_ids_full[households_exposed_to_flooding] = sampled_building_ids[
            np.arange(len(building_idx)), building_idx
        ]
        if (
            self.config["relocate"]
            or self.model.current_time.year <= self.start_adaptation_year
        ) and households_exposed_to_flooding.size > 0:
            chosen_distances = sampled_distances[
                np.arange(len(building_idx)), building_idx
            ]
            max_migration_costs = 500_000 * GDP_i_t * self.var.adaptation_cost_scaler
            relocation_costs_full[households_exposed_to_flooding] = (
                self.decision_module.calculate_migration_costs(
                    distance_to_building_m=chosen_distances,
                    max_migration_cost=max_migration_costs,
                )
            )

        # execute strategy
        households_relocating = np.where(
            np.logical_and(
                EU_relocate_full > EU_adapt, EU_relocate_full > EU_do_not_adapt
            )
        )[0]
        # account for intention-behavior gap by randomly selecting a fraction of households that will not relocate even if they have the intention to do so
        if len(households_relocating) > 0:
            n_households_relocating = len(households_relocating)
            n_households_not_relocating = int(
                n_households_relocating * (1 - self.config["intention_behavior_gap"])
            )
            households_not_relocating = np.random.choice(
                households_relocating, size=n_households_not_relocating, replace=False
            )
            households_relocating = np.setdiff1d(
                households_relocating, households_not_relocating
            )
            EU_relocate_full[households_not_relocating] = -np.inf
        household_adapting = np.where(
            np.logical_and(EU_adapt > EU_do_not_adapt, EU_adapt > EU_relocate_full)
        )[0]
        newly_adapting = household_adapting[
            self.var.adapted.data[household_adapting] == 0
        ]
        self.var.relocated[households_relocating] = 1
        self.var.adapted[household_adapting] = 1
        self.var.time_adapted[household_adapting] += 1

        # update column in buildings
        self.update_building_adaptation_status(household_adapting)
        self._update_investment_costs(newly_adapting)
        self._update_relocation_costs(
            households_relocating, relocation_costs_full[households_relocating]
        )
        # print percentage of households that adapted
        self.model.logger.info(f"N households that adapted: {len(household_adapting)}")
        self.var.ead_usd_per_year[:] = self.flood_risk_module.calculate_ead(
            damages_do_not_adapt, damages_adapt, self.var.adapted.data
        ).astype(np.float32)
        discount_rate = self.config["discount_rate"]
        base_year = self.config.get("start_simulation_year", 2020)
        elapsed_years = max(self.model.current_time.year - base_year, 0)
        discount_factor = 1.0 / ((1.0 + discount_rate) ** elapsed_years)
        if (
            not hasattr(self, "_cumulative_ead_discounted")
            or self._cumulative_ead_discounted.shape[0] != self.n
        ):
            self._cumulative_ead_discounted = np.zeros(self.n, dtype=np.float64)
        self._cumulative_ead_discounted += (
            self.var.ead_usd_per_year.data * discount_factor
        )

        # process relocation decisions
        self.move_households_to_new_buildings(
            building_ids=building_ids_full, household_relocating=households_relocating
        )
        # self.remove_households_from_model(households_relocating)

    def move_households_to_new_buildings(
        self, building_ids: np.ndarray, household_relocating: np.ndarray
    ) -> None:
        """This function moves households that are relocating to new buildings.

        Args:
            building_ids: An array of IDs for the new buildings.
            household_relocating: A boolean array indicating which households are relocating.
        """
        # ensure array is in descending order
        households_relocating = np.sort(household_relocating)[::-1]
        buildings_to_locate_to = building_ids[households_relocating]

        # for now we just update the building_id_of_household attribute for the relocating households
        self.var.building_id_of_household[households_relocating] = (
            buildings_to_locate_to
        )
        self.model.logger.info(
            f"Moved {len(households_relocating)} households to new buildings."
        )

    def remove_households_from_model(self, household_relocating: np.ndarray) -> None:
        """This function removes households from the model.

        Args:
            household_relocating: A boolean array indicating which households are relocating.
        """
        # ensure array is in descending order
        households_relocating = np.sort(household_relocating)[::-1]

        # attributes to remove for households that are relocating
        attributes_to_remove = [
            "locations",
            "region_id",
            "sizes",
            "building_id_of_household",
            "age_household_head",
            "education_level",
            "adapted",
            "warning_reached",
            "warning_level",
            "response_probability",
            "evacuated",
            "warning_trigger",
            "recommended_measures",
            "actions_taken",
            "risk_perception",
            "risk_aversion",
            "wealth",
            "income",
            "ead_usd_per_year",
            "time_adapted",
            "years_since_last_flood",
            "adaptation_costs",
        ]

        attributes_movers_to_move = {}
        # first remove households from the model
        for attribute in attributes_to_remove:
            attribute_to_process = getattr(self.var, attribute)
            attribute_movers = np.empty_like(attribute_to_process)
            for i, household in enumerate(households_relocating):
                # read the attribute value of the relocating household and store it in the movers array
                attribute_movers[i] = attribute_to_process[household]
                # move last element to the position of the relocating household.
                attribute_to_process._data[household] = attribute_to_process.data[-1]
                # now remove the last element.
                attribute_to_process.n -= 1
            # store the movers array in a dictionary for later use if needed
            attributes_movers_to_move[attribute] = attribute_movers
        # process the cached comid map if it exists
        if hasattr(self, "_comid_map"):
            comid_map = getattr(self, "_comid_map")
            for household in households_relocating:
                comid_map[household] = comid_map[
                    comid_map.size - 1
                ]  # move last element to the position of the relocating household
                comid_map = comid_map[:-1]  # now remove the last element
                # also process the cached comid map for the movers
                self._cached_mapped_comids[household] = self._cached_mapped_comids[-1]
                self._cached_mapped_comids = self._cached_mapped_comids[:-1]
            setattr(self, "_comid_map", comid_map)
        # Print the number of households that are removed
        self.model.logger.info(
            f"N households that relocated: {len(household_relocating)}"
        )

    def spinup(self) -> None:
        """This function runs the spin-up process for the household agents."""
        self.assign_household_attributes()
        if self.model.config["agents"]["households"]["warning_response"]:
            self.assign_households_and_buildings_to_postal_codes()

        self.var.water_demand_per_household_year = (
            -100_000
        )  # probably we will not simulate before the year -100k ;-)

    def assign_damages_to_agents(
        self, agent_df: pd.DataFrame, buildings_with_damages: pd.DataFrame
    ) -> tuple[np.ndarray, np.ndarray]:
        """This function assigns the building damages calculated by the vector scanner to the corresponding households.

        Args:
            agent_df: Pandas dataframe that contains the open building map building id assigned to each agent.
            buildings_with_damages: Pandas dataframe constructed by the vector scanner that contains the damages for each building.
        Returns:
            Tuple[np.ndarray, np.ndarray]: A tuple containing damage arrays for (unprotected buildings, flood-proofed buildings).
        """
        hh_building_ids = agent_df["building_id_of_household"].to_numpy()
        b_ids = buildings_with_damages["id"].to_numpy()
        b_damages = buildings_with_damages["damages"].to_numpy()
        b_damages_fp = buildings_with_damages["damages_flood_proofed"].to_numpy()

        damages_do_not_adapt = np.zeros(hh_building_ids.shape, dtype=b_damages.dtype)
        damages_adapt = np.zeros(hh_building_ids.shape, dtype=b_damages_fp.dtype)

        if hh_building_ids.size == 0 or b_ids.size == 0:
            return damages_do_not_adapt, damages_adapt

        # Cache sorted building IDs across the 6 return-period calls
        b_bytes = b_ids.tobytes()
        cache = getattr(self, "_b_ids_lookup_cache", None)
        if cache is None or cache[0] != b_bytes:
            sort_idx = np.argsort(b_ids)
            b_ids_sorted = b_ids[sort_idx]
            cache = (b_bytes, sort_idx, b_ids_sorted)
            self._b_ids_lookup_cache = cache
        else:
            _, sort_idx, b_ids_sorted = cache

        # Cache searchsorted result when both hh_building_ids and b_ids are unchanged
        hh_bytes = hh_building_ids.tobytes()
        match_cache = getattr(self, "_hh_b_match_cache", None)
        if (
            match_cache is None
            or match_cache[0] != hh_bytes
            or match_cache[1] != b_bytes
        ):
            pos = np.searchsorted(b_ids_sorted, hh_building_ids)
            valid = pos < b_ids_sorted.size
            matched = np.zeros(hh_building_ids.shape, dtype=bool)
            matched[valid] = b_ids_sorted[pos[valid]] == hh_building_ids[valid]
            matched_rows = sort_idx[pos[matched]]
            match_cache = (hh_bytes, b_bytes, matched, matched_rows)
            self._hh_b_match_cache = match_cache
        else:
            _, _, matched, matched_rows = match_cache

        damages_do_not_adapt[matched] = b_damages[matched_rows]
        damages_adapt[matched] = b_damages_fp[matched_rows]

        return damages_do_not_adapt, damages_adapt

    def update_households_geodataframe_w_warning_variables(
        self, date_time: datetime
    ) -> None:
        """This function merges the global variables related to warnings to the households geodataframe for visualization purposes.

        Args:
            date_time: The forecast date time for which to update the households geodataframe.
        """
        household_points: gpd.GeoDataFrame = (
            self.var.households_with_postal_codes.copy()
        )

        action_maps_folder: Path = self.model.output_folder / "action_maps"
        action_maps_folder.mkdir(parents=True, exist_ok=True)

        global_vars = [
            "warning_reached",
            "warning_level",
            "response_probability",
            "evacuated",
            "recommended_measures",
            "warning_trigger",
            "actions_taken",
        ]

        # make sure household points and global variables have the same length
        for global_var in global_vars:
            global_array = getattr(self.var, global_var)
            assert len(household_points) == global_array.shape[0], (
                f"The size of household points and {global_var} do not match"
            )

        # add columns in the household points geodataframe
        for name in [
            "warning_reached",
            "warning_level",
            "response_probability",
            "evacuated",
        ]:
            household_points[name] = getattr(self.var, name)

        warning_triggers = self.var.possible_warning_triggers
        for i, _ in enumerate(warning_triggers):
            if warning_triggers[i] == "water_levels":
                household_points["trig_w_levels"] = self.var.warning_trigger[:, i]
            if warning_triggers[i] == "critical_infrastructure":
                household_points["trig_crit_infra"] = self.var.warning_trigger[:, i]

        possible_measures_to_recommend = self.var.possible_measures
        for i, measure in enumerate(possible_measures_to_recommend):
            if measure == "sandbags":
                household_points["recom_sandbags"] = self.var.recommended_measures[:, i]
            if measure == "elevate possessions":
                household_points["recom_elev_possessions"] = (
                    self.var.recommended_measures[:, i]
                )
            if measure == "evacuate":
                household_points["recom_evacuate"] = self.var.recommended_measures[:, i]

        possible_actions = self.var.possible_measures
        for i, action in enumerate(possible_actions):
            if action == "sandbags":
                household_points["sandbags"] = self.var.actions_taken[:, i]
            if action == "elevate possessions":
                household_points["elevated_possessions"] = self.var.actions_taken[:, i]

        household_points.to_parquet(
            self.model.output_folder
            / "action_maps"
            / f"households_with_warning_parameters_{date_time.isoformat().replace(':', '').replace('-', '')}.geoparquet"
        )

    def water_demand(
        self,
        household_demand_to_grid_fn: Callable[
            [ArrayFloat32, TwoDArrayFloat32], ArrayFloat32
        ],
    ) -> tuple[
        ArrayFloat32,
        ArrayFloat32,
    ]:
        """Calculate the water demand per household in m3 per day.

        In the default option (see configuration), the water demand is calculated
        based on the municipal water demand per capita in the baseline year,
        the size of the household, and a water demand multiplier that varies
        by region and year.

        In the 'custom_value' option, all households are assigned the same
        water demand value specified in the configuration.

        Args:
            household_demand_to_grid_fn: A function that takes the water demand per
                household and their locations, and returns the water demand gridded to the model grid.
                This is used to convert the household-level water demand to a grid-level water demand
                that can be used in the hydrological model.

        Returns:
            Tuple containing:
                - water_demand_per_household_m3: Water demand per household in m3 per day.
                - water_efficiency_per_household: Water efficiency per household (0-1).
                    A factor of 1 means no water is wasted, while 0 means all water is wasted.
                - locations: Locations of the households (x, y coordinates).

        Raises:
            ValueError: If the water demand method in the configuration is invalid.
        """
        assert (self.var.water_efficiency_per_household == 1).all(), (
            "if not 1, code must be updated to account for water efficiency in water demand"
        )
        if self.config["water_demand"]["method"] == "default":
            current_year = self.model.current_time.year

            # the household water demand calculation is quite expensive,
            # so we only update it when the year changes
            if current_year != self.var.water_demand_per_household_year:
                # the water demand multiplier is a function of the year and region
                water_demand_multiplier_per_region = self.var.municipal_water_withdrawal_m3_per_capita_per_day_multiplier.loc[
                    current_year
                ]
                assert (
                    water_demand_multiplier_per_region.index
                    == np.arange(len(water_demand_multiplier_per_region))
                ).all()
                water_demand_multiplier_per_household = (
                    water_demand_multiplier_per_region.values[self.var.region_id]
                )

                # water demand is the per capita water demand in the household,
                # multiplied by the size of the household and the water demand multiplier
                # per region and year, relative to the baseline.
                water_demand_per_household_m3 = (
                    self.var.municipal_water_demand_per_capita_m3_baseline
                    * self.var.sizes
                    * water_demand_multiplier_per_household
                ) * self.config["adjust_demand_factor"]
                self.var.water_demand_per_household_year = current_year
                self.var.water_demand_per_household_m3_gridded = (
                    household_demand_to_grid_fn(
                        water_demand_per_household_m3.data, self.var.locations.data
                    )
                )
                self.model.logger.debug(
                    f"Calculated water demand per household for year {current_year}."
                )

        elif self.config["water_demand"]["method"] == "custom_value":
            # Function to set a custom_value for household water demand. All households have the same demand.
            custom_value = self.config["water_demand"]["custom_value"]["value"]
            water_demand_per_household_m3 = np.full(
                self.var.region_id.shape, custom_value, dtype=float
            )
            self.var.water_demand_per_household_m3_gridded = (
                household_demand_to_grid_fn(
                    water_demand_per_household_m3, self.var.locations.data
                )
            )

        else:
            raise ValueError(
                "Invalid water demand method. Configuration must be 'default' or 'custom_value'."
            )

        return (
            self.var.water_demand_per_household_m3_gridded.copy(),
            self.var.water_efficiency_per_household,
        )

    def update_monetary_variables_to_ssp(self) -> None:
        """Update monetary variables to match the specified SSP scenario.

        Raises:
            ValueError: If the damage function or warming percentile is
                invalid, or if the requested scenario map has not been built.
            TypeError: If ``country_wide`` is not a boolean.
        """
        try:
            country_wide = self.model.config["agents"]["households"][
                "climrisk_socioeconomic_scenarios"
            ]["country_wide"]
        except (KeyError, TypeError) as exc:
            raise ValueError(
                "Missing required configuration section: 'agents.households.climrisk_socioeconomic_scenarios.country_wide'."
            ) from exc
        if not isinstance(country_wide, bool):
            raise TypeError(
                f"country_wide must be an bool, got {type(country_wide).__name__}"
            )

        # We consider self.start_adaptation_year to be the base year
        base_year = self.start_adaptation_year
        if not getattr(self, "_ssp_maps_initialized", False):
            self.model.logger.info(
                "CLIMRISK: Initializing SSP socioeconomic projections"
            )
            try:
                gdp_map: xr.DataArray = xr.open_dataarray(
                    self.model.files["other"][f"ssp_maps/GDP"]
                )
            except FileNotFoundError as e:
                raise ValueError(
                    f"Requested file {self.model.files['other'][f'ssp_maps/GDP']}.zarr has not been built. "
                    + f"Please build the model again passing the "
                    + f"requested data to 'setup_climrisk'."
                ) from e
            try:
                population_map: xr.Dataset = xr.open_dataarray(
                    self.model.files["other"][f"ssp_maps/POP"]
                )
            except FileNotFoundError as e:
                raise ValueError(
                    f"Requested file {self.model.files['other'][f'ssp_maps/POP']}.zarr has not been built. "
                    + f"Please build the model again using 'setup_climrisk'."
                ) from e

            # Calculate factor change and growth rate
            # Country-wide or cell-level growth rate
            # For the growth rate of income we use GDP per capita
            if not country_wide:
                gdp_pcap = gdp_map / population_map
            else:
                gdp_pcap = gdp_map.sum(["lon", "lat"]) / population_map.sum(
                    ["lon", "lat"]
                )
            self.growth_rate = gdp_pcap.diff(dim="year") / gdp_pcap.shift({"year": 1})
            self._growth_rate_geotransform = (
                gdp_map.attrs["lon_origin"],  # x_offset = gt[0]
                gdp_map.attrs["lon_resolution"],  # x_step = gt[1]
                0,  # row rotation
                gdp_map.attrs["lat_origin"],  # y_offset = gt[3]
                0,  # column rotation
                gdp_map.attrs["lat_resolution"],  # y_step = gt[5]
            )
            # For damages and costs, we use a country-level GDP-based factor change.
            self.factor_change = gdp_map.sum(["lon", "lat"]) / gdp_map.sel(
                {"year": base_year}
            ).sum(["lon", "lat"])

            self._ssp_maps_initialized = True

        current_year: int = self.model.current_time.year
        # Contry-wide or cell-level growth rate
        if not country_wide:
            # Sample household data from map
            # sample_from_map takes a map with y, x coordinates
            growth_rate_map: np.ndarray = (
                self.growth_rate.sel({"year": current_year}).to_numpy().swapaxes(-2, -1)
            )
            growth_rate = sample_from_map(
                array=growth_rate_map,
                coords=self.var.locations.data,
                gt=self._growth_rate_geotransform,
                out_of_bounds_value=None,
                sample_closest_valid_value=True,
            )
        else:
            growth_rate = float(self.growth_rate.sel({"year": current_year}).item())
        self.var.wealth *= 1 + growth_rate
        self.var.income *= 1 + growth_rate
        self.var.factor_change = float(
            self.factor_change.sel({"year": current_year}).item()
        )

    def step(self) -> None:
        """Advance the households by one time step."""
        # adaptation decisions need at least one household (none in uninhabited regions)
        if self.config["adapt"] and self.n > 0:
            if self.config["adapt_to_actual_floods"]:
                self.flood_events: list[dict[str, datetime]] = self.model.config[
                    "hazards"
                ]["floods"]["events"]
                current_time: datetime = self.model.current_time

                # Check if a flood has recently happened by comparing the current time to the end of flood + 14 days
                # (assumption that people wait around 2 weeks before adapting)
                is_flood_triggered: bool = any(
                    current_time
                    == (
                        e["end_time"] + timedelta(days=14)
                        if isinstance(e["end_time"], datetime)
                        else datetime.strptime(e["end_time"], "%Y-%m-%d %H:%M:%S")
                        + timedelta(days=14)
                    )
                    for e in self.flood_events
                )

                # Households adapt on first day of the year or 2 weeks after flood happened
                if (
                    self.model.current_time.month == 1
                    and self.model.current_time.day == 1
                ) or is_flood_triggered:
                    if "flooded" not in self.buildings.columns:
                        self.update_building_attributes()
                    # self.model.logger.info(f"Thinking about adapting at {current_time}...")
                    self.decide_household_strategy()

                end_time: datetime = datetime.combine(
                    self.model.config["end_time"], datetime.min.time()
                )

                if self.model.current_time == end_time:
                    self.model.logger.info("end of sim reached")
                    df_all: pd.DataFrame = pd.concat(
                        self.flood_risk_perceptions, ignore_index=True
                    )

                    gdf: gpd.GeoDataFrame = gpd.GeoDataFrame(
                        df_all,
                        geometry=gpd.points_from_xy(df_all.x, df_all.y),
                        crs=self.buildings.crs,
                    )

                    out_path: Path = (
                        Path(self.model.output_folder) / "risk_perceptions.gpkg"
                    )
                    self.model.logger.info(f"saved risk perception here: {out_path}")
                    gdf.to_file(out_path, layer="perceptions", driver="GPKG")

                    df_stats: pd.DataFrame = pd.DataFrame(
                        self.flood_risk_perceptions_statistics
                    )
                    out_path: Path = (
                        Path(self.model.output_folder) / "risk_perception_stats.csv"
                    )
                    df_stats.to_csv(out_path, index=False)
                    self.model.logger.info(
                        f"Saved risk perception statistics to {out_path}"
                    )

            else:  # Household don't respond to actual floods, but make decision on the first day of the year. Decisions are based on random floods
                if (
                    self.config["adapt"]
                    and self.model.current_time.month == 1
                    and self.model.current_time.day == 1
                ):
                    climrisk_config = (
                        self.config.get("climrisk_socioeconomic_scenarios", {}) or {}
                    )
                    if self.model.current_time.year > self.start_adaptation_year and (
                        climrisk_config.get("project_values", False)
                    ):
                        self.update_monetary_variables_to_ssp()
                    if "flooded" not in self.buildings.columns:
                        self.update_building_attributes()
                    # self.model.logger.info("Thinking about adapting...")
                    self.decide_household_strategy()

        self.report(locals())

    @property
    def n(self) -> int:
        """Number of households in the agent class.

        Returns:
            Number of households.
        """
        return self.var.locations.shape[0]

    @property
    def population(self) -> int:
        """Total total number of people in all households.

        Returns:
            Total population.
        """
        return self.var.sizes.data.sum()

    @property
    def adaptation_uptake_in_floodzone(self) -> np.ndarray:
        """Extract adaptation uptake in the flood zone.

        Returns:
            A numpy array with the adaptation uptake in the flood zone.
        """
        if not hasattr(self, "households_exposed_to_flooding"):
            self.update_building_attributes()
        return self.var.adapted.data[self.households_exposed_to_flooding]

    @property
    def comid_of_household(self) -> np.ndarray:
        """Assign COMIDs to households based on their building assignment.

        Notes:
            Results are cached. Delete ``_cached_mapped_comids`` to force a
            recalculation (e.g., after relocations that change
            ``building_id_of_household``).

        Returns:
            Array of COMIDs corresponding to each household.
        """
        # Cache the indexed Series for fast vectorized lookup; avoids rebuilding on each call
        if not hasattr(self, "_comid_map"):
            self._comid_map = self.buildings.set_index("id")["COMID"]
        if hasattr(self, "_cached_mapped_comids"):
            return self._cached_mapped_comids

        mapped_comids = (
            pd.Series(self.var.building_id_of_household)
            .map(self._comid_map)
            .fillna(-1)
            .astype(int)
            .to_numpy()
        )
        self._cached_mapped_comids = mapped_comids
        return mapped_comids

    @property
    def household_distance_to_river_m(self) -> np.ndarray:
        """Get the distance to the nearest river for each household.

        Returns:
            np.ndarray: Array of distances to the nearest river for each household.
        """
        return np.take(
            np.array(self.buildings["distance_to_river_m"]),
            self.var.building_id_of_household,
        )

    @property
    def n_households_exposed_to_flooding(self) -> int:
        """Return the number of households exposed to flooding.

        Returns:
            Number of households exposed to flooding.
        """
        return np.int32(self.households_exposed_to_flooding.size)

    @property
    def household_distance_to_coastline_m(self) -> np.ndarray:
        """Get the distance to the nearest coastline for each household.

        Returns:
            np.ndarray: Array of distances to the nearest coastline for each household.
        """
        return np.take(
            np.array(self.buildings["distance_to_coastline_m"]),
            self.var.building_id_of_household,
        )

    @property
    def households_exposed_to_flooding(self) -> np.ndarray:
        """Get household indices that are located in flooded buildings.

        Returns:
            Array of household indices exposed to flooding.
        """
        # also set index to flooded households
        flooded_building_ids = self.buildings.loc[
            self.buildings["flooded"], "id"
        ].to_numpy()
        households_exposed_to_flooding = np.where(
            np.isin(self.var.building_id_of_household.data, flooded_building_ids)
        )[0]
        return households_exposed_to_flooding

    def _update_investment_costs(
        self, household_adapting: np.ndarray | None = None
    ) -> None:
        """Accumulate per-household undiscounted and discounted dry-floodproofing costs.

        Note:
            self.var.adaptation_costs stores the annualized loan payment ($/year) over
            loan_duration years (already amortized at loan_rate).
        """
        current_year = self.model.current_time.year
        if (
            not hasattr(self, "_investment_costs_per_household")
            or self._investment_costs_per_household.shape[0] != self.n
        ):
            self._investment_costs_per_household = np.zeros(self.n, dtype=np.float64)
            self._investment_costs_per_household_discounted = np.zeros(
                self.n, dtype=np.float64
            )
            self._last_investment_cost_year: int | None = None

        if self._last_investment_cost_year == current_year:
            return

        if household_adapting is None:
            household_adapting = np.where(self.var.time_adapted == 1)[0]

        if len(household_adapting) > 0:
            gdp_factor = float(getattr(self.var, "factor_change", 1.0))
            loan_duration = self.config["loan_duration"]
            discount_rate = self.config["discount_rate"]
            base_year = self.config.get("start_simulation_year", 2020)
            elapsed_years = max(current_year - base_year, 0)
            discount_factor = 1.0 / ((1.0 + discount_rate) ** elapsed_years)

            annual_payment = self.var.adaptation_costs[household_adapting] * gdp_factor
            annuity_pv_factor = sum(
                1.0 / ((1.0 + discount_rate) ** k) for k in range(loan_duration)
            )
            self._investment_costs_per_household[household_adapting] += (
                annual_payment * loan_duration
            )
            self._investment_costs_per_household_discounted[household_adapting] += (
                annual_payment * annuity_pv_factor * discount_factor
            )

        self._last_investment_cost_year = current_year

    def _update_relocation_costs(
        self,
        households_relocating: np.ndarray | None = None,
        cohort_undiscounted: np.ndarray | None = None,
    ) -> None:
        """Accumulate per-household undiscounted and discounted relocation costs."""
        current_year = self.model.current_time.year
        if (
            not hasattr(self, "_relocation_costs_per_household")
            or self._relocation_costs_per_household.shape[0] != self.n
        ):
            self._relocation_costs_per_household = np.zeros(self.n, dtype=np.float64)
            self._relocation_costs_per_household_discounted = np.zeros(
                self.n, dtype=np.float64
            )
            self._last_relocation_cost_year: int | None = None

        if self._last_relocation_cost_year == current_year:
            return

        if (
            households_relocating is not None
            and cohort_undiscounted is not None
            and len(households_relocating) > 0
        ):
            discount_rate = self.config["discount_rate"]
            base_year = self.config.get("start_simulation_year", 2020)
            elapsed_years = max(current_year - base_year, 0)
            discount_factor = 1.0 / ((1.0 + discount_rate) ** elapsed_years)

            self._relocation_costs_per_household[households_relocating] += (
                cohort_undiscounted
            )
            self._relocation_costs_per_household_discounted[households_relocating] += (
                cohort_undiscounted * discount_factor
            )

        self._last_relocation_cost_year = current_year

    @property
    def total_relocation_costs(self) -> np.ndarray:
        """Get cumulative undiscounted relocation costs per household.

        Returns:
            1D float32 array of cumulative undiscounted relocation costs (USD) per household.
        """
        self._update_relocation_costs()
        return self._relocation_costs_per_household.astype(np.float32)

    @property
    def total_relocation_costs_discounted(self) -> np.ndarray:
        """Get cumulative discounted relocation costs per household.

        Returns:
            1D float32 array of cumulative discounted relocation costs (USD, PV) per household.
        """
        self._update_relocation_costs()
        return self._relocation_costs_per_household_discounted.astype(np.float32)

    @property
    def total_investment_costs(self) -> np.ndarray:
        """Get cumulative undiscounted dry-floodproofing investment costs per household.

        Returns:
            1D array of cumulative undiscounted investment costs per household.
        """
        self._update_investment_costs()
        return self._investment_costs_per_household.astype(np.float32)

    @property
    def total_investment_costs_discounted(self) -> np.ndarray:
        """Get cumulative discounted dry-floodproofing investment costs per household.

        Returns:
            1D array of cumulative discounted investment costs per household.
        """
        self._update_investment_costs()
        return self._investment_costs_per_household_discounted.astype(np.float32)

    @property
    def ead_usd_per_year_discounted(self) -> np.ndarray:
        """Get cumulative discounted expected annual damages (PV of EAD) per household.

        Returns:
            1D array of cumulative discounted expected annual damages per household.
        """
        if not hasattr(self, "_cumulative_ead_discounted"):
            return np.zeros(self.n, dtype=np.float32)
        return self._cumulative_ead_discounted.astype(np.float32)
