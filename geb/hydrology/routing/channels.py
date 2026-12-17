"""Channel sizing of the routing: bankfull discharge, width, depth and levees."""

from functools import cached_property
from typing import TYPE_CHECKING, Any

import geopandas as gpd
import numpy as np
import pandas as pd

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    TwoDArrayFloat32,
)
from geb.workflows.extreme_value_analysis import ReturnPeriodModel, gpd_return_level
from geb.workflows.river_network import propagate_downstream, propagate_upstream

from .geometry import (
    NUM_FLOODPLAIN_LEVELS,
    bankfull_mean_depth_for_roughness,
    bankfull_width_from_upstream_area,
    channel_mannings_n,
    normal_channel_depth_m,
)
from .river_surface import (
    MINIMUM_KINEMATIC_SLOPE_M_PER_M,
    MINIMUM_WATER_SURFACE_SLOPE_M_PER_M,
    get_meander_roughness_factor,
    get_reach_sinuosity,
)

if TYPE_CHECKING:
    from . import Routing


class Channels:
    """Channel sizing of the routing: bankfull discharge, width, depth and levees.

    Shares the state of the routing (var, grid, config, model) through self.routing.
    """

    def __init__(self, routing: Routing) -> None:
        """Set up the channel sizing of a routing module.

        Args:
            routing: The routing module.
        """
        self.routing = routing

    def _update_rivers_geometry(
        self,
        width_grid: ArrayFloat32,
        depth_grid: ArrayFloat32,
        manning_grid: ArrayFloat32,
        floodplain_profile_widths_grid_m: TwoDArrayFloat32,
        floodplain_side_slope_grid_m_per_m: ArrayFloat32,
        levee_depth_grid: ArrayFloat32,
        shape_exponent_grid: ArrayFloat32,
    ) -> None:
        """Update bankfull width, depth, and Manning's n on river reaches GeoDataFrame from routing grid arrays.

        Aggregates bankfull width (meters), depth (meters), Manning roughness, and 10-point floodplain profile
        widths across all grid cells belonging to each river reach, assigning reach-average values directly
        to self.routing.var.rivers.

        Notes:
            During model execution, channel geometry is updated dynamically during the spinup period.
            When fix_river_geometry_after_spinup is True (the default), river geometry is kept
            fixed after spinup and this method is not called during the run period.

        Args:
            width_grid: Bankfull channel width per routing grid cell (meters).
            depth_grid: Bankfull channel depth per routing grid cell (meters).
            manning_grid: Channel Manning roughness per routing grid cell (s/m^(1/3)).
            floodplain_profile_widths_grid_m: 10-point cross-sectional top widths at fixed depth levels per routing grid cell (meters).
            floodplain_side_slope_grid_m_per_m: Valley side-slope ratio z per routing grid cell (m/m horizontal:vertical).
            levee_depth_grid: Levee crest channel depth per routing grid cell (meters), assigned as
                reach averages to self.routing.var.rivers['levee_depth'].
            shape_exponent_grid: Power-law cross-sectional shape exponent of the channel
                per routing grid cell (dimensionless, 0.5: parabolic), assigned as reach
                averages to self.routing.var.rivers['shape_exponent'].
        """
        valid_river_cell_mask: ArrayBool = self.routing.var.river_ids != -1
        valid_reach_ids: ArrayInt32 = self.routing.var.river_ids[valid_river_cell_mask]
        valid_widths: ArrayFloat32 = width_grid[valid_river_cell_mask]
        valid_depths: ArrayFloat32 = depth_grid[valid_river_cell_mask]
        valid_mannings: ArrayFloat32 = manning_grid[valid_river_cell_mask]

        raw_slope: ArrayFloat32 = self.routing.grid.var.river_slope_m_per_m
        assert raw_slope.shape == valid_river_cell_mask.shape, (
            f"river_slope_m_per_m shape {raw_slope.shape} does not match routing grid {valid_river_cell_mask.shape}"
        )
        grid_dict: dict[str, Any] = {
            "river_id": valid_reach_ids,
            "width": valid_widths,
            "depth": valid_depths,
            "manning": valid_mannings,
            "slope": raw_slope[valid_river_cell_mask],
            "river_width_alpha": self.routing.var.river_width_alpha[
                valid_river_cell_mask
            ],
            "river_width_beta": self.routing.var.river_width_beta[
                valid_river_cell_mask
            ],
            "levee_depth": levee_depth_grid[valid_river_cell_mask],
            "shape_exponent": shape_exponent_grid[valid_river_cell_mask],
        }
        grid_dict["floodplain_side_slope_m_per_m"] = floodplain_side_slope_grid_m_per_m[
            valid_river_cell_mask
        ]
        cols: list[str] = [
            "width",
            "depth",
            "manning",
            "slope",
            "river_width_alpha",
            "river_width_beta",
            "floodplain_side_slope_m_per_m",
            "levee_depth",
            "shape_exponent",
        ]
        for k in range(NUM_FLOODPLAIN_LEVELS):
            col_k: str = f"floodplain_profile_width_{k}_m"
            grid_dict[col_k] = floodplain_profile_widths_grid_m[
                valid_river_cell_mask, k
            ]
            cols.append(col_k)

        df_grid: pd.DataFrame = pd.DataFrame(grid_dict)
        reach_means: pd.DataFrame = df_grid.groupby("river_id").mean()
        self.routing.var.rivers.loc[reach_means.index, cols] = reach_means[cols].astype(
            np.float64
        )

        has_observed_cell: ArrayBool = ~np.isnan(
            self.routing.var.observed_average_river_width[valid_river_cell_mask]
        )
        df_grid["width_is_observed"] = has_observed_cell
        reach_obs: pd.Series | pd.DataFrame = df_grid.groupby("river_id")[
            "width_is_observed"
        ].any()
        self.routing.var.rivers.loc[reach_obs.index, "width_is_observed"] = (
            reach_obs.astype(bool)
        )

        self._estimate_unrepresented_rivers_geometry()

        represented_rivers: pd.DataFrame = self.routing.var.rivers[
            self.routing.var.rivers["represented_in_grid"]
        ]
        assert (
            represented_rivers["width"].notnull().all()
            and represented_rivers["depth"].notnull().all()
            and represented_rivers["manning"].notnull().all()
        ), (
            "All rivers represented in the grid must have width, depth, and manning defined."
        )

    def _estimate_unrepresented_rivers_geometry(self) -> None:
        """Estimate bankfull discharge and hydraulic geometry for rivers not represented in grid.

        Traverses unrepresented river reaches from upstream to downstream (by increasing
        upstream area) and calculates bankfull discharge, river width parameters (alpha, beta), and Manning
        roughness based on their upstream river network. Width is estimated using downstream
        hydraulic geometry and depth is derived via Manning normal depth inversion:
            h_bf = (r + 1) * (n * Q_bf / (W * sqrt(S)))^0.6
        Reaches without upstream rivers are not assigned geometry and retain NaN.

        Notes:
            Bankfull discharge is the sum of upstream bankfull discharges (m3/s).
            Parameters (alpha, beta, manning) are combined using discharge-weighted
            averaging across upstream segments, which ensures scaling consistency.
        """
        unrepresented_mask: pd.Series = ~self.routing.var.rivers["represented_in_grid"]
        if not unrepresented_mask.any():
            return

        depth_params: dict[str, Any] = self.routing.config["river_depth"]
        min_depth_m: float = float(depth_params["min_depth_m"])
        default_missing_width: float = float(self.routing.default_missing_channel_width)
        shape_exponent: float = float(depth_params["shape_exponent"])
        shape_factor: float = shape_exponent + 1.0

        rivers: gpd.GeoDataFrame = self.routing.var.rivers
        has_simulated_bankfull_q: bool = self.has_simulated_bankfull_q

        # Build upstream adjacency mapping: downstream reach -> list of upstream reaches
        downstream_ids: dict[int, Any] = rivers["downstream_ID"].to_dict()
        upstream_map: dict[int, list[int]] = {}
        for u_idx, ds_id in downstream_ids.items():
            if pd.notna(ds_id):
                upstream_map.setdefault(int(ds_id), []).append(int(u_idx))

        # Traverse unrepresented reaches from upstream to downstream: the upstream area
        # grows along every river, also along a chain of reaches without confluences.
        unrepresented_reaches: pd.Index = (
            rivers.loc[unrepresented_mask].sort_values("uparea_m2").index
        )

        for reach_id in unrepresented_reaches:
            upstream_reaches: list[int] = upstream_map.get(reach_id, [])
            if not upstream_reaches:
                continue

            up: pd.DataFrame = rivers.loc[upstream_reaches]
            valid_up: pd.DataFrame = up[up["width"].notnull() & up["depth"].notnull()]
            if valid_up.empty:
                continue

            assert (valid_up["width"] > 0).all(), (
                f"Upstream river widths for reach {reach_id} must be strictly positive."
            )
            assert (valid_up["river_width_alpha"] > 0).all(), (
                f"Upstream river_width_alpha for reach {reach_id} must be strictly positive."
            )
            assert (valid_up["river_width_beta"] > 0).all(), (
                f"Upstream river_width_beta for reach {reach_id} must be strictly positive."
            )

            # Upstream bankfull discharge: simulated for the rivers in the grid once
            # discharges have been simulated; in the first spinup year (no simulated
            # discharge yet) the width-inversion proxy for the rivers in the grid.
            # Rivers outside the grid upstream were estimated before in this loop.
            q_sim: pd.Series = valid_up["bankfull_daily_m3_per_s"]
            if has_simulated_bankfull_q:
                upstream_q: np.ndarray = q_sim.to_numpy(dtype=np.float64)
            else:
                q_inv: pd.Series = (
                    valid_up["width"] / valid_up["river_width_alpha"]
                ) ** (1.0 / valid_up["river_width_beta"])
                upstream_q = np.where(
                    valid_up["represented_in_grid"], q_inv, q_sim
                ).astype(np.float64)
            assert bool(np.all(np.isfinite(upstream_q) & (upstream_q > 0))), (
                f"Upstream bankfull discharge of reach {reach_id} is missing or not positive."
            )
            raw_summed_q: float = float(upstream_q.sum())
            assert raw_summed_q > 0.0, (
                f"Combined bankfull discharge for reach {reach_id} must be strictly positive."
            )

            weights: np.ndarray = upstream_q / raw_summed_q

            # Discharge-weighted average parameters
            combined_alpha: float = float(
                (weights * valid_up["river_width_alpha"]).sum()
            )
            combined_beta: float = float((weights * valid_up["river_width_beta"]).sum())
            combined_manning: float = max(
                float((weights * valid_up["manning"]).sum()), 0.01
            )

            # Calibrated bankfull discharge for deriving geometry
            bankfull_q: float = raw_summed_q * float(self.bankfull_discharge_multiplier)
            assert bankfull_q > 0.0, (
                f"Bankfull discharge for reach {reach_id} must be strictly positive."
            )

            # Width: propagate observed width or estimate from downstream hydraulic geometry
            has_observed_upstream: bool = bool(valid_up["width_is_observed"].any())
            reach_already_observed: bool = bool(
                rivers.loc[reach_id, "width_is_observed"]
            ) and bool(pd.notnull(rivers.loc[reach_id, "width"]))

            is_observed: bool = False
            estimated_width: float
            if reach_already_observed:
                estimated_width = float(rivers.loc[reach_id, "width"])
                is_observed = True
            elif has_observed_upstream:
                # Inherit and combine upstream channel widths using Leopold-Maddock power-law
                # summation W = (sum W_i^(1/beta))^beta (simplified to sqrt(sum W_i^2) for beta=0.5).
                sum_w_powers: float = float(
                    (valid_up["width"] ** (1.0 / valid_up["river_width_beta"])).sum()
                )
                estimated_width = max(
                    sum_w_powers**combined_beta,
                    default_missing_width,
                )
                is_observed = True
            else:
                estimated_width = max(
                    combined_alpha * (bankfull_q**combined_beta),
                    default_missing_width,
                )

            assert estimated_width > 0.0, (
                f"Estimated width for reach {reach_id} must be strictly positive."
            )

            reach_slope_raw: Any = rivers.loc[reach_id, "slope"]
            if pd.notnull(reach_slope_raw) and float(reach_slope_raw) > 0.0:
                slope_val: float = float(reach_slope_raw)
            elif valid_up["slope"].notnull().any():
                slope_val = float(valid_up["slope"].mean())
            else:
                slope_val = float(MINIMUM_KINEMATIC_SLOPE_M_PER_M)

            eff_slope: float = max(slope_val, float(MINIMUM_KINEMATIC_SLOPE_M_PER_M))
            mean_channel_depth: float = (
                (combined_manning * bankfull_q)
                / (estimated_width * float(np.sqrt(eff_slope)))
            ) ** 0.6
            estimated_depth: float = max(
                shape_factor * mean_channel_depth,
                min_depth_m,
            )

            alpha_to_assign: float = (
                estimated_width / (bankfull_q**combined_beta)
                if is_observed and bankfull_q > 0.0
                else combined_alpha
            )

            rivers.loc[
                reach_id,
                [
                    "width",
                    "depth",
                    "manning",
                    "river_width_alpha",
                    "river_width_beta",
                    "bankfull_daily_m3_per_s",
                    "width_is_observed",
                    "shape_exponent",
                ],
            ] = [
                float(estimated_width),
                float(estimated_depth),
                float(combined_manning),
                float(alpha_to_assign),
                float(combined_beta),
                float(raw_summed_q),
                bool(is_observed),
                shape_exponent,
            ]

            # Levee height scales with the discharge-weighted upstream levee-to-bankfull depth ratio
            levee_ratio: float = float(
                (weights * (valid_up["levee_depth"] / valid_up["depth"])).sum()
            )
            rivers.loc[reach_id, "levee_depth"] = float(estimated_depth * levee_ratio)

    @property
    def bankfull_discharge_multiplier(self) -> float:
        """Factor on the bankfull discharge (1.0, the default, is the physically based value).

        Returns:
            The bankfull discharge multiplier (dimensionless).
        """
        return self.routing.model.config["hydrology"]["routing"][
            "bankfull_discharge_multiplier"
        ]

    @staticmethod
    def get_bankfull_discharge_m3_s(
        model: ReturnPeriodModel, return_period_years: float
    ) -> float:
        """Discharge of a return period from a fitted peak-over-threshold model.

        Args:
            model: The fitted model of a river.
            return_period_years: Return period (years).

        Returns:
            The discharge (m3/s); zero for a river without exceedances (no floods).
        """
        if model.n_exc == 0:
            return 0.0
        return float(
            gpd_return_level(
                u=model.u,
                sigma=model.sigma,
                xi=model.xi,
                lambda_per_year=model.lambda_per_year,
                T=return_period_years,
            )
        )

    def track_flood_slope(self, discharge_m3_s: ArrayFloat32) -> None:
        """Keep the water-surface slope of every river cell at its highest discharge of the year.

        The slope is that of the simulated water surface towards the downstream cell,
        so it holds the steepening of the surface during floods: towards the sea
        (whose level does not rise with the river), over weirs that drown at high
        water, and on the rising limb of the flood wave.

        Args:
            discharge_m3_s: Discharge of this hour per grid cell (m3/s).
        """
        cells: ArrayInt32 = self._flood_slope_cells
        is_new_peak: ArrayBool = (
            discharge_m3_s[cells] > self.routing.var.annual_peak_discharge_m3_s[cells]
        )
        if not is_new_peak.any():
            return
        peak_cells: ArrayInt32 = cells[is_new_peak]
        self.routing.var.annual_peak_discharge_m3_s[peak_cells] = discharge_m3_s[
            peak_cells
        ]
        stage_m: ArrayFloat32 = self.routing.var.water_stage_m
        self.routing.var.water_surface_slope_at_annual_peak_m_per_m[peak_cells] = (
            stage_m[peak_cells] - stage_m[self.routing._compressed_ds[peak_cells]]
        ) / self.routing.grid.var.river_length[peak_cells]

    @cached_property
    def _flood_slope_cells(self) -> ArrayInt32:
        """River cells (not lakes) with a river cell or lake downstream.

        Returns:
            Their indices.
        """
        downstream: ArrayInt32 = self.routing._compressed_ds
        return np.flatnonzero(
            (self.routing.var.river_ids != -1)
            & (self.routing.grid.var.waterbody_ids == -1)
            & (downstream >= 0)
            & (downstream != np.arange(downstream.size))
        ).astype(np.int32)

    def close_flood_slope_year(self) -> None:
        """Add the slopes at this year's floods to the mean over the years and start a new year.

        The first year of the spinup is left out: it ran with placeholder channels.
        A year without flow in a cell (an intermittent river) does not count there.
        Slopes are averaged geometrically (they span orders of magnitude) and floored
        at MINIMUM_WATER_SURFACE_SLOPE_M_PER_M, the smallest slope of the river surface
        (a surface that rose downstream at the peak, under backwater, counts as that
        floor). Every cell with a peak has the slope
        of that peak (track_flood_slope), so its slope must be finite.
        """
        if self.routing.var.closed_flood_slope_years > 0:
            had_flood: ArrayBool = self.routing.var.annual_peak_discharge_m3_s > 0
            peak_slope_m_per_m: ArrayFloat32 = (
                self.routing.var.water_surface_slope_at_annual_peak_m_per_m[had_flood]
            )
            assert bool(np.all(np.isfinite(peak_slope_m_per_m))), (
                "Water-surface slope at the annual peak is not finite for "
                f"{int(np.sum(~np.isfinite(peak_slope_m_per_m)))} river cells."
            )
            self.routing.var.sum_of_log_flood_slope[had_flood] += np.log(
                np.maximum(
                    peak_slope_m_per_m, np.float32(MINIMUM_WATER_SURFACE_SLOPE_M_PER_M)
                )
            )
            self.routing.var.flood_slope_years[had_flood] += 1
        self.routing.var.closed_flood_slope_years += 1
        self.routing.var.annual_peak_discharge_m3_s.fill(0.0)
        self.routing.var.water_surface_slope_at_annual_peak_m_per_m.fill(np.nan)

    @property
    def bankfull_water_surface_slope_m_per_m(self) -> ArrayFloat32:
        """Slope of the water surface when the channels are full.

        The geometric mean over the spinup years of the simulated slope at each
        year's highest discharge (track_flood_slope); the river slope of the build
        (routing/river_slope_m_per_m) where no year with flow has been closed yet.

        Returns:
            Slope per grid cell (m/m).
        """
        has_years: ArrayBool = self.routing.var.flood_slope_years > 0
        flood_slope: ArrayFloat32 = self.routing.grid.var.river_slope_m_per_m.copy()
        flood_slope[has_years] = np.exp(
            self.routing.var.sum_of_log_flood_slope[has_years]
            / self.routing.var.flood_slope_years[has_years]
        )
        return flood_slope.astype(np.float32)

    def get_bankfull_return_period_per_river(self) -> pd.Series:
        """Return period of the bankfull discharge of every river (years).

        The value at the most downstream cell of the river: the area-weighted mean of
        its whole upstream catchment (build method setup_bankfull_return_period). A
        river without cells in the grid (below the model) takes the value of the
        largest river flowing into it, or else of the river it flows into. A river
        that is not simulated (not in active_rivers) and has neither keeps NaN.

        Notes:
            The river cells are taken before waterbodies and starved channels are
            removed (river_ids_no_waterbodies_removed): the build gives every river
            cell a return period, and a river whose cells are all removed (e.g. a
            short coastal river below a lake) has no other river to take it from.

        Returns:
            Return period per river ID (years).
        """
        return_period_cells: ArrayFloat32 = self.routing.grid.load2d(
            self.routing.model.files["grid"]["routing/bankfull_return_period_years"]
        )
        river_ids: ArrayInt32 = self.routing.var.river_ids_no_waterbodies_removed
        is_river: ArrayBool = river_ids != -1
        cells: pd.DataFrame = pd.DataFrame(
            {
                "river_id": river_ids[is_river],
                "upstream_area": self.routing.grid.var.upstream_area[is_river],
                "return_period": return_period_cells[is_river],
            }
        )
        outlet_cells: pd.DataFrame = cells.loc[
            cells.groupby("river_id")["upstream_area"].idxmax()
        ]
        rivers: pd.DataFrame = self.routing.var.rivers
        return_period: pd.Series = (
            outlet_cells.set_index("river_id")["return_period"]
            .reindex(rivers.index)
            .astype(np.float64)
        )
        for river_id in rivers.loc[return_period.isna()].sort_values("uparea_m2").index:
            upstream: pd.DataFrame = rivers[
                (rivers["downstream_ID"] == river_id) & return_period.notna()
            ]
            if len(upstream) > 0:
                return_period[river_id] = return_period[upstream["uparea_m2"].idxmax()]
        # a river without cells and without rivers flowing into it (e.g. inside a
        # lake) takes the value of the river it flows into
        for river_id in (
            rivers.loc[return_period.isna()]
            .sort_values("uparea_m2", ascending=False)
            .index
        ):
            downstream_id = rivers.loc[river_id, "downstream_ID"]
            if downstream_id in return_period.index:
                return_period[river_id] = return_period[downstream_id]
        # A river without cells and without a connected river that has a return
        # period (e.g. a tiny coastal river that is not on the grid) is never
        # simulated, so it may keep NaN; every simulated river needs a value.
        is_missing: pd.Series = return_period.isna() & return_period.index.isin(
            self.routing.var.active_rivers.index
        )
        assert not is_missing.any(), (
            "no bankfull return period for rivers "
            f"{list(return_period.index[is_missing][:10])}"
        )
        return return_period

    @property
    def has_simulated_bankfull_q(self) -> bool:
        """Whether simulated bankfull discharges are available for represented rivers."""
        return bool(
            self.routing.var.rivers.loc[
                self.routing.var.rivers["represented_in_grid"],
                "bankfull_daily_m3_per_s",
            ]
            .notnull()
            .any()
        )

    def calculate_bankfull_width(
        self,
        use_simulated_bankfull_q: bool,
    ) -> ArrayFloat32:
        """Calculate bankfull top channel width across the routing grid.

        Uses observed widths where available, as bankfull widths once the discharge has
        been simulated (see get_observed_bankfull_width_m). For unobserved channels,
        estimates width via downstream hydraulic geometry (W = alpha * Q_bf^beta) once
        the bankfull discharge has been simulated. The first spinup year has no
        simulated discharge, so it uses placeholders: the observed width as it is, and
        for unobserved channels the width from the upstream area
        (bankfull_width_from_upstream_area, at least default_missing_channel_width).
        The coefficient alpha comes from the rivers with an observed width, filled along
        the river network (see get_width_coefficient_from_observed_rivers).
        The estimated width is not limited by the floodplain profile: the lowest levels
        of the profile come from a 1 arc-second elevation model and are about one pixel
        wide for rivers narrower than that. The floodplain widths are instead kept at
        least as wide as the channel.

        Args:
            use_simulated_bankfull_q: Whether to estimate unobserved widths using
                the simulated bankfull discharges from self.routing.var.rivers.

        Returns:
            Bankfull top channel width per routing grid cell (meters).

        Raises:
            ValueError: If use_simulated_bankfull_q is True but
                'bankfull_daily_m3_per_s' contains null values in self.routing.var.rivers.
        """
        if use_simulated_bankfull_q:
            bankfull_col: pd.Series = self.routing.var.rivers.loc[
                self.routing.var.rivers["represented_in_grid"],
                "bankfull_daily_m3_per_s",
            ]
            if bankfull_col.isnull().any():
                raise ValueError(
                    "use_simulated_bankfull_q is True, but 'bankfull_daily_m3_per_s' contains null values in self.routing.var.rivers."
                )
            bankfull_discharge_m3_s: ArrayFloat32 = bankfull_col.reindex(
                self.routing.var.river_ids
            ).values.astype(np.float32) * np.float32(self.bankfull_discharge_multiplier)
            width_params: dict[str, Any] = self.routing.config["river_width"]
            default_alpha: np.float32 = np.float32(width_params["default_alpha"])
            default_beta: np.float32 = np.float32(width_params["beta"])
            observed_bankfull_width_m: ArrayFloat32 = (
                self.get_observed_bankfull_width_m(
                    bankfull_discharge_m3_s=bankfull_discharge_m3_s
                )
            )
            alpha: ArrayFloat32 = self.get_width_coefficient_from_observed_rivers(
                observed_bankfull_width_m=observed_bankfull_width_m,
                bankfull_discharge_m3_s=bankfull_discharge_m3_s,
                default_alpha=default_alpha,
                beta=default_beta,
            )
            estimated_width: ArrayFloat32 = np.maximum(
                alpha
                * (
                    np.maximum(bankfull_discharge_m3_s, np.float32(0.0)) ** default_beta
                ),
                np.float32(self.routing.default_missing_channel_width),
            )
            raw_width = np.where(
                np.isnan(observed_bankfull_width_m),
                np.where(
                    self.routing.var.river_ids == -1,
                    np.float32(self.routing.default_missing_channel_width),
                    estimated_width,
                ),
                observed_bankfull_width_m,
            ).astype(np.float32)
        else:
            upstream_area_km2: ArrayFloat32 = (
                self.routing.grid.var.upstream_area / np.float32(1e6)
            ).astype(np.float32)
            estimated_width_from_area: ArrayFloat32 = np.maximum(
                bankfull_width_from_upstream_area(upstream_area_km2),
                np.float32(self.routing.default_missing_channel_width),
            )
            raw_width = np.where(
                np.isnan(self.routing.var.observed_average_river_width),
                np.where(
                    self.routing.var.river_ids == -1,
                    np.float32(self.routing.default_missing_channel_width),
                    estimated_width_from_area,
                ),
                self.routing.var.observed_average_river_width,
            ).astype(np.float32)

        return raw_width

    def get_observed_bankfull_width_m(
        self, bankfull_discharge_m3_s: ArrayFloat32
    ) -> ArrayFloat32:
        """Bankfull top width of the rivers with an observed width.

        The observed widths (SWORD) are averages of the Global River Widths from Landsat
        (GRWL) centreline widths, which were mapped at mean discharge (GRWL data
        documentation; SWORD v17b attribute "width"): the water width when the channel
        is only partly filled. In the power-law channel of the routing, W(y) = W_bf (y /
        h)^r, uniform flow gives Q ~ y^(r + 5/3), so the water width grows with the
        discharge as W = W_bf (Q / Q_bf)^(r / (r + 5/3)) (3/13 for a parabola, r = 0.5).
        The bankfull width is therefore W_obs (Q_bf / Q_mean)^(r / (r + 5/3)), with both
        discharges from the simulation of the same years.

        Args:
            bankfull_discharge_m3_s: Bankfull discharge per grid cell (m3/s).

        Returns:
            Bankfull top width per grid cell (m); NaN where no width was observed.
        """
        assert "mean_daily_m3_per_s" in self.routing.var.rivers.columns, (
            "mean_daily_m3_per_s is missing: it is fitted in the spinup"
        )
        mean_discharge_m3_s: ArrayFloat32 = (
            self.routing.var.rivers["mean_daily_m3_per_s"]
            .reindex(self.routing.var.river_ids)
            .to_numpy()
            .astype(np.float32)
        )
        # the bankfull discharge is never below the mean discharge
        discharge_ratio: ArrayFloat32 = np.maximum(
            bankfull_discharge_m3_s / mean_discharge_m3_s, np.float32(1.0)
        )
        # lakes and reservoirs keep their observed width: it is not that of a channel
        return np.where(
            self.routing.grid.var.waterbody_ids == -1,
            self.routing.var.observed_average_river_width
            * discharge_ratio ** self.get_water_width_exponent(),
            self.routing.var.observed_average_river_width,
        ).astype(np.float32)

    def get_water_width_exponent(self) -> np.float32:
        """Exponent of the water width against the discharge in the routing channel.

        In the power-law channel W(y) = W_bf (y / h)^r, uniform flow gives Q ~ y^(r + 5/3),
        so the water width grows as W ~ Q^(r / (r + 5/3)) (3/13 for a parabola, r = 0.5).

        Returns:
            The exponent (-).
        """
        shape_exponent: float = float(
            self.routing.config["river_depth"]["shape_exponent"]
        )
        return np.float32(shape_exponent / (shape_exponent + 5.0 / 3.0))

    def get_mean_flow_water_width_m(
        self,
        bankfull_top_width_m: ArrayFloat32,
        use_simulated_bankfull_q: bool,
    ) -> ArrayFloat32:
        """Water width at about the mean flow, the flow at which the elevation model saw the rivers.

        The observed width where there is one (SWORD, measured at about the mean flow).
        Elsewhere the bankfull width narrowed to the mean discharge by the channel shape,
        W = W_bf (Q_mean / Q_bf)^(r / (r + 5/3)) (get_water_width_exponent), once both
        discharges have been simulated; before that (first spinup year) the bankfull
        width, as no mean discharge is known yet.

        Args:
            bankfull_top_width_m: Bankfull top channel width per cell (m).
            use_simulated_bankfull_q: Whether simulated bankfull and mean discharges
                are available in self.routing.var.rivers.

        Returns:
            Water width per grid cell (m); not meaningful outside the rivers.
        """
        width_m: ArrayFloat32 = bankfull_top_width_m.astype(np.float32)
        if use_simulated_bankfull_q:
            is_river: ArrayBool = self.routing.var.river_ids != -1
            bankfull_discharge_m3_s: ArrayFloat32 = np.ones_like(width_m)
            mean_discharge_m3_s: ArrayFloat32 = np.ones_like(width_m)
            river_ids: ArrayInt32 = self.routing.var.river_ids[is_river]
            bankfull_discharge_m3_s[is_river] = self.routing.var.rivers[
                "bankfull_daily_m3_per_s"
            ].reindex(river_ids).to_numpy(dtype=np.float32) * np.float32(
                self.bankfull_discharge_multiplier
            )
            mean_discharge_m3_s[is_river] = (
                self.routing.var.rivers["mean_daily_m3_per_s"]
                .reindex(river_ids)
                .to_numpy(dtype=np.float32)
            )
            assert bool(
                np.all(
                    np.isfinite(mean_discharge_m3_s)
                    & np.isfinite(bankfull_discharge_m3_s)
                )
            ), "River cells without a simulated mean or bankfull daily discharge."
            width_m = (
                width_m
                * np.minimum(
                    mean_discharge_m3_s / bankfull_discharge_m3_s, np.float32(1.0)
                )
                ** self.get_water_width_exponent()
            ).astype(np.float32)
        return np.where(
            np.isnan(self.routing.var.observed_average_river_width),
            width_m,
            self.routing.var.observed_average_river_width,
        ).astype(np.float32)

    def get_width_coefficient_from_observed_rivers(
        self,
        observed_bankfull_width_m: ArrayFloat32,
        bankfull_discharge_m3_s: ArrayFloat32,
        default_alpha: np.float32,
        beta: np.float32,
    ) -> ArrayFloat32:
        """Coefficient of the width relation W = alpha * Q_bf^beta, filled along the river network.

        Rivers differ in how wide they are for their discharge (incised gravel-bed rivers
        are narrow, sand-bed lowland rivers wide), and neighbouring reaches of one river
        system are alike. Where a river has an observed width, alpha = W / Q_bf^beta. This
        is filled along the river network: first downstream (a reach below an observed
        reach takes its value), then upstream (tributaries and headwaters take the value
        of the river they flow into). River systems without any observed width keep the
        default. Lakes and reservoirs are left out: their width is not that of a channel.

        Args:
            observed_bankfull_width_m: Bankfull width of the rivers with an observed
                width (NaN elsewhere), see get_observed_bankfull_width_m (m).
            bankfull_discharge_m3_s: Bankfull discharge per grid cell (m³/s).
            default_alpha: Coefficient where no observed width can be reached along the network.
            beta: Exponent of the width relation (-).

        Returns:
            The width coefficient alpha per grid cell.
        """
        observed_width: ArrayFloat32 = observed_bankfull_width_m
        is_river: ArrayBool = self.routing.var.river_ids != -1
        has_observed_width: ArrayBool = (
            is_river
            & ~np.isnan(observed_width)
            & (observed_width > 0)
            & (self.routing.grid.var.waterbody_ids == -1)
            & (bankfull_discharge_m3_s > 0)
        )
        alpha: ArrayFloat32 = np.full(observed_width.shape, np.nan, dtype=np.float32)
        alpha[has_observed_width] = (
            observed_width[has_observed_width]
            / bankfull_discharge_m3_s[has_observed_width] ** beta
        )
        for propagate in (propagate_downstream, propagate_upstream):
            alpha = propagate(
                data=alpha,
                idxs_ds=self.routing._compressed_ds,
                upstream_area=self.routing.grid.var.upstream_area,
                missing_val=np.nan,
                mask=is_river,
            )
        return np.where(np.isnan(alpha), default_alpha, alpha).astype(np.float32)

    def set_small_stream_geometry(
        self,
        bankfull_top_width_m: ArrayFloat32,
        use_simulated_bankfull_q: bool,
    ) -> None:
        """Set the channel width and roughness of the small streams for the kinematic wave.

        Cells that are not routed rivers carry the small streams (up to a few tens of
        km2). Their water is routed with a kinematic wave, Q = (A / alpha)^(1 / beta) with
        alpha = (n W^(2/3) / sqrt(S))^beta for a wide channel of width W. A stream that
        keeps a width of half a metre at every flow gets ever deeper and faster, so each
        small stream gets the width and roughness of its own channel:

        - bankfull discharge: the bankfull discharge per unit of upstream area of the
          river the stream drains into, times its own upstream area; in the first
          spinup year (no simulated discharge yet), the discharge that goes with the
          width below and default_alpha;
        - width: W = alpha * Q_bf^beta with the coefficient of the river it drains into
          (see get_width_coefficient_from_observed_rivers); in the first spinup year,
          the width from the upstream area (Bieger et al., 2015, see
          bankfull_width_from_upstream_area), as for unobserved rivers;
        - roughness: Bjerklie et al. (2003, channel_mannings_n) with the stream's own
          slope, width and bankfull depth.

        Above the banks the water of a small stream also flows over its valley floor
        (see update_node_kinematic); the valley floor comes from the floodplain profile
        of the cell.

        Sets the Manning coefficient of the cells that are not rivers, the storage
        coefficient alpha of all cells and the channel and valley floor of the streams.

        Args:
            bankfull_top_width_m: Bankfull top channel width per cell (meters).
            use_simulated_bankfull_q: Whether simulated bankfull discharges are available.
        """
        width_params: dict[str, Any] = self.routing.config["river_width"]
        default_alpha: np.float32 = np.float32(width_params["default_alpha"])
        beta: np.float32 = np.float32(width_params["beta"])
        is_river: ArrayBool = self.routing.var.river_ids != -1
        upstream_area_m2: ArrayFloat32 = np.maximum(
            self.routing.grid.var.upstream_area, np.float32(1.0)
        ).astype(np.float32)

        width_from_area: ArrayFloat32 = np.maximum(
            bankfull_width_from_upstream_area(upstream_area_m2 / np.float32(1e6)),
            np.float32(self.routing.default_missing_channel_width),
        )
        discharge_m3_s: ArrayFloat32 = (width_from_area / default_alpha) ** (
            np.float32(1.0) / beta
        )
        stream_width_m: ArrayFloat32 = width_from_area
        if use_simulated_bankfull_q:
            bankfull_flood_m3_s: ArrayFloat32 = (
                self.routing.var.rivers.loc[
                    self.routing.var.rivers["represented_in_grid"],
                    "bankfull_daily_m3_per_s",
                ]
                .reindex(self.routing.var.river_ids)
                .values.astype(np.float32)
            )
            specific_bankfull_q: ArrayFloat32 = np.where(
                is_river & (bankfull_flood_m3_s > 0),
                bankfull_flood_m3_s / upstream_area_m2,
                np.nan,
            ).astype(np.float32)
            width_coefficient: ArrayFloat32 = np.where(
                is_river,
                self.get_width_coefficient_from_observed_rivers(
                    observed_bankfull_width_m=self.get_observed_bankfull_width_m(
                        bankfull_discharge_m3_s=bankfull_flood_m3_s
                    ),
                    bankfull_discharge_m3_s=np.nan_to_num(bankfull_flood_m3_s, nan=0.0),
                    default_alpha=default_alpha,
                    beta=beta,
                ),
                np.nan,
            ).astype(np.float32)
            # a small stream takes the values of the river it drains into
            specific_bankfull_q = propagate_upstream(
                data=specific_bankfull_q,
                idxs_ds=self.routing._compressed_ds,
                upstream_area=self.routing.grid.var.upstream_area,
                missing_val=np.nan,
            )
            width_coefficient = propagate_upstream(
                data=width_coefficient,
                idxs_ds=self.routing._compressed_ds,
                upstream_area=self.routing.grid.var.upstream_area,
                missing_val=np.nan,
            )
            has_river_below: ArrayBool = ~np.isnan(specific_bankfull_q) & ~np.isnan(
                width_coefficient
            )
            discharge_m3_s = np.where(
                has_river_below,
                np.maximum(
                    specific_bankfull_q * upstream_area_m2,
                    np.float32(self.routing.default_minimum_discharge_m3_per_s),
                ),
                discharge_m3_s,
            ).astype(np.float32)
            stream_width_m = np.where(
                has_river_below,
                np.maximum(
                    width_coefficient * discharge_m3_s**beta,
                    np.float32(self.routing.default_missing_channel_width),
                ),
                width_from_area,
            ).astype(np.float32)

        stream_mannings: ArrayFloat32 = channel_mannings_n(
            slope_m_per_m=self.routing.grid.var.river_slope_m_per_m,
            mean_depth_m=bankfull_mean_depth_for_roughness(
                slope_m_per_m=self.routing.grid.var.river_slope_m_per_m,
                discharge_m3_s=discharge_m3_s,
                river_width_m=stream_width_m,
            ),
            width_m=stream_width_m,
        ) * np.float32(
            self.routing.model.config["hydrology"]["routing"]["mannings_n_multiplier"]
        )
        self.routing.grid.var.river_mannings = np.where(
            is_river, self.routing.grid.var.river_mannings, stream_mannings
        ).astype(np.float32)
        channel_width_m: ArrayFloat32 = np.where(
            is_river, bankfull_top_width_m, stream_width_m
        )
        self.routing.var.river_storage_alpha = (
            (
                self.routing.grid.var.river_mannings
                * channel_width_m ** np.float32(2.0 / 3.0)
                / np.sqrt(self.routing.grid.var.river_slope_m_per_m)
            )
            ** self.routing.var.river_storage_beta
        ).astype(np.float32)

        # Valley floor of the small streams: above the banks the water also flows over
        # the valley floor next to the channel, with the roughness of a floodplain. Its
        # width is that of the valley profile half a metre above the stream, so steep
        # streams in narrow valleys have none and streams in flat valley floors a wide one.
        valley_width_m: ArrayFloat32 = np.nan_to_num(
            self.routing.floodplain_profile_widths_m[:, 2], nan=0.0
        ).astype(np.float32)
        floodplain_width_m: ArrayFloat32 = np.where(
            is_river, np.float32(0.0), np.maximum(valley_width_m - stream_width_m, 0.0)
        ).astype(np.float32)
        self.routing._stream_width_m = channel_width_m.astype(np.float32)
        self.routing._stream_floodplain_width_m = floodplain_width_m
        self.routing._stream_floodplain_conveyance = (
            np.sqrt(self.routing.grid.var.river_slope_m_per_m)
            * floodplain_width_m
            / self.routing.get_floodplain_manning_n()
        ).astype(np.float32)
        # bankfull depth of the wide channel that carries the bankfull discharge
        self.routing._stream_bankfull_depth_m = np.where(
            floodplain_width_m > 0,
            self.routing.var.river_storage_alpha
            * discharge_m3_s**self.routing.var.river_storage_beta
            / channel_width_m,
            np.inf,
        ).astype(np.float32)

    @cached_property
    def _meander_roughness_factor(self) -> ArrayFloat32:
        """Factor on the channel roughness for meandering.

        From the sinuosity of the river, see get_meander_roughness_factor. It applies
        to the channel only.

        Returns:
            Factor per grid cell (1 outside rivers).
        """
        rivers = self.routing.var.rivers
        sinuosity = np.array(
            [get_reach_sinuosity(np.asarray(g.coords)) for g in rivers.geometry]
        )
        factor = pd.Series(get_meander_roughness_factor(sinuosity), index=rivers.index)
        out = np.ones_like(self.routing.var.river_ids, dtype=np.float32)
        is_river = self.routing.var.river_ids != -1
        river_factor = factor.reindex(self.routing.var.river_ids[is_river])
        assert river_factor.notna().all(), "meander factor missing for river cells"
        out[is_river] = river_factor.to_numpy()
        self.routing.model.logger.info(
            f"Meander factor on river cells: mean {float(out[is_river].mean()):.3f}"
        )
        return out

    def calculate_bankfull_depth(
        self,
        bankfull_top_width_m: ArrayFloat32,
        use_simulated_bankfull_q: bool,
    ) -> ArrayFloat32:
        """Calculate bankfull channel depth across the routing grid.

        At bankfull discharge the water stands at the bank top, so the channel is as deep
        as uniform flow of that discharge needs on the slope of the river (Manning
        normal depth, the same for local inertial and kinematic reaches):
            h = (r + 1) * (n * Q / (W * sqrt(S)))^0.6
        Resolved rivers instead reach from the bank top down to the median level and below
        it as deep as the median discharge needs.

        When use_simulated_bankfull_q is True, the simulated bankfull discharge (from
        self.routing.var.rivers['bankfull_daily_m3_per_s']) is mapped to grid cells.
        When False (the first spinup year, which has no simulated discharge yet), the
        placeholder Q = (W / default_alpha)^(1 / beta) from the width is used.

        Args:
            bankfull_top_width_m: Bankfull top channel width per cell (meters).
            use_simulated_bankfull_q: Whether to use the simulated bankfull discharges from
                self.routing.var.rivers. Must be False during the first year of the spinup.

        Returns:
            Bankfull centerline channel depth per cell (meters).

        Raises:
            ValueError: If use_simulated_bankfull_q is True but
                'bankfull_daily_m3_per_s' contains null values in self.routing.var.rivers,
                or if calculated bankfull depth exceeds 250 m.
        """
        width_params: dict[str, Any] = self.routing.config["river_width"]
        default_alpha: np.float32 = np.float32(width_params["default_alpha"])
        default_beta: np.float32 = np.float32(width_params["beta"])

        depth_params: dict[str, Any] = self.routing.config["river_depth"]
        min_depth_m: np.float32 = np.float32(depth_params["min_depth_m"])
        shape_exponent_value: np.float32 = np.float32(depth_params["shape_exponent"])

        discharge_multiplier: np.float32 = np.float32(
            self.bankfull_discharge_multiplier
        )
        # Downstream hydraulic geometry width inversion proxy Q_proxy = (W / alpha)^(1 / beta):
        discharge_from_width_m3_s: ArrayFloat32 = (
            bankfull_top_width_m / default_alpha
        ) ** (np.float32(1.0) / default_beta)

        if use_simulated_bankfull_q:
            bankfull_col: pd.Series = self.routing.var.rivers.loc[
                self.routing.var.rivers["represented_in_grid"],
                "bankfull_daily_m3_per_s",
            ]
            if bankfull_col.isnull().any():
                raise ValueError(
                    "use_simulated_bankfull_q is True, but 'bankfull_daily_m3_per_s' contains null values in self.routing.var.rivers."
                )
            bankfull_mapped: ArrayFloat32 = bankfull_col.reindex(
                self.routing.var.river_ids
            ).values.astype(np.float32)
            bankfull_discharge_m3_s: ArrayFloat32 = (
                np.where(
                    self.routing.var.river_ids == -1,
                    discharge_from_width_m3_s,
                    bankfull_mapped,
                ).astype(np.float32)
                * discharge_multiplier
            )
        else:
            bankfull_discharge_m3_s = discharge_from_width_m3_s * discharge_multiplier

        # Slope of the water surface when the channels are full (simulated at the
        # annual floods; the river slope of the build until a flood year is closed).
        flood_slope_m_per_m: ArrayFloat32 = self.bankfull_water_surface_slope_m_per_m

        # Roughness of river channels (Bjerklie et al., 2003; channel_mannings_n) from
        # the slope, width and mean depth at bankfull discharge, the same flow on which
        # the channel is sized below; other cells keep the first estimate. The channel
        # has one roughness: it also serves the median-flow depth of resolved channels
        # (on the low-water slope of the river surface) and the routing.
        is_river: ArrayBool = self.routing.var.river_ids != -1
        self.routing.grid.var.river_mannings = np.where(
            is_river,
            channel_mannings_n(
                slope_m_per_m=flood_slope_m_per_m,
                mean_depth_m=bankfull_mean_depth_for_roughness(
                    slope_m_per_m=flood_slope_m_per_m,
                    discharge_m3_s=bankfull_discharge_m3_s,
                    river_width_m=bankfull_top_width_m,
                ),
                width_m=bankfull_top_width_m,
            )
            * np.float32(
                self.routing.model.config["hydrology"]["routing"][
                    "mannings_n_multiplier"
                ]
            )
            * self._meander_roughness_factor,
            self.routing.grid.var.river_mannings,
        ).astype(np.float32)

        # For a power-law channel W(y) = W_bf * (y / h_bf)^r, cross-sectional area is A_bf = (1 / (r + 1)) * W_bf * h_bf.
        # Mean bankfull depth is h_mean = A_bf / W_bf = h_bf / (r + 1).
        # Hence maximum centerline depth is h_bf = (r + 1) * h_mean (factor of 1.5 for a parabolic channel r = 0.5):
        shape_factor: np.float32 = shape_exponent_value + np.float32(1.0)

        # The water stands at the bank top when the channel carries the bankfull
        # discharge, so the channel is deep enough to carry it there in uniform flow on
        # the slope of the water surface during floods (simulated in the spinup), which
        # is steeper than the low-water surface near the sea and over drowned weirs. The water
        # level downstream does not deepen the channel: a tributary is as deep as its own
        # flow needs, whatever the depth of the river it flows into.
        bankfull_depth_m: ArrayFloat32 = normal_channel_depth_m(
            discharge_m3_s=bankfull_discharge_m3_s,
            width_m=bankfull_top_width_m,
            slope_m_per_m=flood_slope_m_per_m,
            manning_n=self.routing.grid.var.river_mannings,
            shape_exponent=shape_exponent_value,
            min_depth_m=min_depth_m,
        )

        # Resolved river channels (see set_router): the bank top lies _bank_height_m above
        # the river surface; below the river surface the channel carries the median daily
        # flow. The bank height is set once with the router (set_router), so it holds
        # from the first year on.
        is_resolved: ArrayBool = self.routing._is_resolved_channel
        depth_below_river_surface_m: ArrayFloat32
        if use_simulated_bankfull_q:
            median_q_m3_s: ArrayFloat32 = (
                self.routing.var.rivers["median_daily_m3_per_s"]
                .reindex(self.routing.var.river_ids)
                .to_numpy()
                .astype(np.float32)
            )
            assert bool(np.all(np.isfinite(median_q_m3_s[is_resolved]))), (
                "Resolved river channels without a simulated median daily discharge "
                "(median_daily_m3_per_s is fitted together with the bankfull discharge)."
            )
            # The median level is the river surface: the median flow fills the channel
            # up to it, in uniform flow on its slope. The water is narrower there than
            # at the bank top, by the same channel shape (get_water_width_exponent).
            # Cells that are not resolved get the bankfull discharge only to keep the
            # arrays finite; their result is not used.
            median_discharge_m3_s: ArrayFloat32 = np.where(
                is_resolved, median_q_m3_s, bankfull_discharge_m3_s
            ).astype(np.float32)
            median_water_width_m: ArrayFloat32 = (
                bankfull_top_width_m
                * np.minimum(
                    median_discharge_m3_s / bankfull_discharge_m3_s, np.float32(1.0)
                )
                ** self.get_water_width_exponent()
            ).astype(np.float32)
            depth_below_river_surface_m = normal_channel_depth_m(
                discharge_m3_s=median_discharge_m3_s,
                width_m=median_water_width_m,
                slope_m_per_m=self.routing.grid.var.river_slope_m_per_m,
                manning_n=self.routing.grid.var.river_mannings,
                shape_exponent=shape_exponent_value,
                min_depth_m=min_depth_m,
            )
        else:
            # First year: no median discharge has been simulated yet. The channel below
            # the river surface then carries the placeholder bankfull discharge, as for
            # the channels that are not resolved, and the bank top lies above it. The
            # bank height is not left out here, because it cannot change later on in
            # the same run (the bank elevation and the floodplain profile of the router
            # are set once); the bed thus lies at the same level as that of an
            # unresolved channel of the placeholder discharge.
            depth_below_river_surface_m = bankfull_depth_m
        bankfull_depth_m = np.where(
            is_resolved,
            self.routing._bank_height_m + depth_below_river_surface_m,
            bankfull_depth_m,
        ).astype(np.float32)

        # The Congo River is the deepest river in the world, with maximum recorded depths
        # reaching ~220 m (and up to ~250 m in canyon sections). Calculated bankfull channel
        # depths exceeding 250 m indicate something is wrong.
        max_realistic_depth_m: np.float32 = np.float32(250.0)
        if not bool(np.all(bankfull_depth_m <= max_realistic_depth_m)):
            max_idx: tuple[int, ...] = tuple(
                int(i)
                for i in np.unravel_index(
                    int(np.nanargmax(bankfull_depth_m)), bankfull_depth_m.shape
                )
            )
            river_id: int = int(self.routing.var.river_ids[max_idx])
            observed_width_m: float = float(
                self.routing.var.observed_average_river_width[max_idx]
            )
            diagnostics: list[str] = [
                f"Calculated bankfull river depth exceeds realistic bounds ({max_realistic_depth_m} m; "
                f"the Congo River is the deepest river in the world at ~220-250 m).",
                f"Max depth found: {float(bankfull_depth_m[max_idx]):.2f} m.",
                "Diagnostics for river segment with highest depth:",
                f"  - River ID: {river_id}",
                f"  - Grid index: {max_idx}",
                f"  - Bankfull depth: {float(bankfull_depth_m[max_idx]):.2f} m",
                f"  - Bankfull top width (W_actual): {float(bankfull_top_width_m[max_idx]):.2f} m",
                f"  - Observed average river width: {observed_width_m}",
                f"  - Bankfull discharge (Q): {float(bankfull_discharge_m3_s[max_idx]):.2f} m3/s",
                f"  - Discharge proxy (Q_proxy): {float(discharge_from_width_m3_s[max_idx]):.2f} m3/s",
                f"  - River surface: {float(self.routing.river_surface_m[max_idx]):.2f} m",
                f"  - River slope: {float(self.routing.grid.var.river_slope_m_per_m[max_idx]):.6f} m/m",
                f"  - Reach length: {float(self.routing.grid.var.river_length[max_idx]):.2f} m",
                f"  - Manning n: {float(self.routing.grid.var.river_mannings[max_idx]):.4f}",
                f"  - Shape factor (r + 1): {float(shape_factor):.2f}",
                f"  - Default width alpha: {float(default_alpha):.2f}",
                f"  - Width beta: {float(default_beta):.2f}",
                f"  - Bankfull discharge multiplier: {float(self.bankfull_discharge_multiplier):.2f}",
                f"  - Min depth: {float(min_depth_m):.2f} m",
                f"  - Shape exponent (r): {float(shape_exponent_value):.2f}",
                f"  - use_simulated_bankfull_q: {use_simulated_bankfull_q}",
            ]
            raise ValueError("\n".join(diagnostics))

        return bankfull_depth_m

    def get_protected_rivers(self) -> pd.Series:
        """Whether each river has levees above its bankfull level.

        A river has levees when it is a protected reach (has_flood_protection: people
        live in its floodplain or it is a large river, see
        geb.workflows.flood_protection.get_protected_reaches) and its protection
        standard exceeds the return period of its bankfull discharge
        (bankfull_return_period_years, 1.0-3.2 years depending on the climate): a levee
        for a smaller flood than the bankfull flood would lie below the bank top. A
        protected reach with a FLOPROS standard of 2 years thus has levees where its
        bankfull flood is more frequent (tropical and temperate climates).

        Returns:
            Boolean per river ID.
        """
        rivers: pd.DataFrame = self.routing.var.rivers
        return (
            rivers["has_flood_protection"]
            & (
                rivers["flood_protection_standard"]
                > rivers["bankfull_return_period_years"]
            )
        ).fillna(False)

    def calculate_levee_depth(
        self,
        bankfull_top_width_m: ArrayFloat32,
        bankfull_depth_m: ArrayFloat32,
        use_simulated_bankfull_q: bool,
    ) -> ArrayFloat32:
        """Calculate levee crest depth corresponding to flood protection standards across the routing grid.

        Separates the geomorphic bankfull depth (h_bf, the bankfull discharge with the
        return period of the river's climate) from the flood protection levee depth
        (h_levee, the flood protection standard T_prot from FLOPROS or the user
        configuration). Flow between bankfull and levee crest remains confined within
        embankments with expanding hydraulic radius and full conveyance, only spilling
        onto the floodplain (the priority-flood floodplain profile of the river
        segment, see setup_floodplains) once the levee crest is overtopped.

        Rivers that are not protected (see get_protected_rivers), cells outside rivers,
        and models without flood protection have a levee depth equal to the bankfull
        depth. In protected rivers the levee crest lies as far above the bank top as the
        normal depth of the design discharge Q_prot exceeds that of the bankfull
        discharge, both in the bankfull width on the flood slope with the channel
        roughness. In channels that are not resolved the bank top is the normal depth of
        the bankfull discharge, so the levee crest is the normal depth of Q_prot. In
        resolved channels the bank top comes from the elevation model (bank height plus
        the depth of the median flow), so the same rise is added to it.
        Q_prot is the simulated discharge of return period T_prot once discharge has
        been simulated; before that, the bankfull discharge proxy is scaled from the
        bankfull return period T_bf to T_prot with the growth factor
        1 + 0.25 ln(T_prot / T_bf) of a Gumbel/exponential tail (the coefficient 0.25
        has no documented source; this only applies to the first spinup year).

        Args:
            bankfull_top_width_m: Bankfull top channel width per cell (meters).
            bankfull_depth_m: Bankfull channel depth per cell (meters).
            use_simulated_bankfull_q: Whether to use simulated flood return period discharges from
                self.routing.var.rivers. Must be False during the first year of simulation or spinup.

        Returns:
            Levee crest channel depth per cell (meters), bounded below by bankfull_depth_m.

        Raises:
            ValueError: If simulated design discharges are missing for protected reaches, or if
                calculated levee depth exceeds 250 m.
        """
        # Map flood protection standards to routing grid cells; cells outside river reaches are unprotected
        is_river_cell: ArrayBool = self.routing.var.river_ids != -1
        river_ids: ArrayInt32 = self.routing.var.river_ids[is_river_cell]
        is_protected: ArrayBool = np.zeros(self.routing.var.river_ids.shape, dtype=bool)
        is_protected[is_river_cell] = (
            self.get_protected_rivers().reindex(river_ids).to_numpy(dtype=bool)
        )

        # Without protected rivers, levee depth equals bankfull depth everywhere
        if not bool(np.any(is_protected)):
            return bankfull_depth_m.copy()

        protection_standard_grid: ArrayFloat32 = np.full(
            self.routing.var.river_ids.shape, np.nan, dtype=np.float32
        )
        protection_standard_grid[is_river_cell] = (
            self.routing.var.rivers["flood_protection_standard"]
            .reindex(river_ids)
            .to_numpy(dtype=np.float32)
        )
        bankfull_return_period_grid: ArrayFloat32 = np.full(
            self.routing.var.river_ids.shape, np.nan, dtype=np.float32
        )
        bankfull_return_period_grid[is_river_cell] = (
            self.routing.var.rivers["bankfull_return_period_years"]
            .reindex(river_ids)
            .to_numpy(dtype=np.float32)
        )

        width_params: dict[str, Any] = self.routing.config["river_width"]
        default_alpha: np.float32 = np.float32(width_params["default_alpha"])
        default_beta: np.float32 = np.float32(width_params["beta"])

        depth_params: dict[str, Any] = self.routing.config["river_depth"]
        min_depth_m: np.float32 = np.float32(depth_params["min_depth_m"])
        shape_exponent_value: np.float32 = np.float32(depth_params["shape_exponent"])

        discharge_multiplier: np.float32 = np.float32(
            self.bankfull_discharge_multiplier
        )

        # Bankfull discharge proxy from width inversion, as in calculate_bankfull_depth
        discharge_from_width_m3_s: ArrayFloat32 = (
            bankfull_top_width_m / default_alpha
        ) ** (np.float32(1.0) / default_beta)

        design_discharge_m3_s: ArrayFloat32
        bankfull_discharge_m3_s: ArrayFloat32
        if use_simulated_bankfull_q:
            # Unprotected cells carry their bankfull discharge
            bankfull_mapped: ArrayFloat32 = (
                self.routing.var.rivers.loc[
                    self.routing.var.rivers["represented_in_grid"],
                    "bankfull_daily_m3_per_s",
                ]
                .reindex(self.routing.var.river_ids)
                .values.astype(np.float32)
            )
            bankfull_discharge_m3_s = np.where(
                is_river_cell, bankfull_mapped, discharge_from_width_m3_s
            ).astype(np.float32)
            design_discharge_m3_s = bankfull_discharge_m3_s.copy()

            # Protected cells use the simulated discharge of their protection return period
            # (fitted in the spinup for every protection standard; a changed protection rule
            # needs a new spinup).
            for protection_standard in np.unique(
                protection_standard_grid[is_protected]
            ):
                column: str = (
                    f"return_period_{int(protection_standard)}_years_daily_m3_per_s"
                )
                cells: ArrayBool = is_protected & (
                    protection_standard_grid == protection_standard
                )
                design_discharge_m3_s[cells] = (
                    self.routing.var.rivers[column]
                    .reindex(self.routing.var.river_ids[cells])
                    .values.astype(np.float32)
                )
            if bool(np.any(np.isnan(design_discharge_m3_s[is_protected]))):
                raise ValueError(
                    "use_simulated_bankfull_q is True, but simulated design discharges for "
                    "the flood protection return periods are missing for protected reaches."
                )
        else:
            # Growth factor from the bankfull return period T_bf to T_prot under a
            # Gumbel/exponential tail (protected cells only; the others keep Q_bf)
            bankfull_discharge_m3_s = discharge_from_width_m3_s
            growth_factors: ArrayFloat32 = np.ones_like(discharge_from_width_m3_s)
            growth_factors[is_protected] = np.float32(1.0) + np.float32(0.25) * np.log(
                protection_standard_grid[is_protected]
                / bankfull_return_period_grid[is_protected]
            )
            design_discharge_m3_s = discharge_from_width_m3_s * growth_factors

        flood_slope_m_per_m: ArrayFloat32 = self.bankfull_water_surface_slope_m_per_m
        levee_normal_depth_m: ArrayFloat32 = normal_channel_depth_m(
            discharge_m3_s=design_discharge_m3_s * discharge_multiplier,
            width_m=bankfull_top_width_m,
            slope_m_per_m=flood_slope_m_per_m,
            manning_n=self.routing.grid.var.river_mannings,
            shape_exponent=shape_exponent_value,
            min_depth_m=min_depth_m,
        )
        # The bank top of a resolved channel comes from the elevation model; the levee
        # crest lies above it by the rise of the normal depth from the bankfull to the
        # design discharge (same width, slope and roughness).
        is_resolved: ArrayBool = self.routing._is_resolved_channel
        bankfull_normal_depth_m: ArrayFloat32 = normal_channel_depth_m(
            discharge_m3_s=bankfull_discharge_m3_s * discharge_multiplier,
            width_m=bankfull_top_width_m,
            slope_m_per_m=flood_slope_m_per_m,
            manning_n=self.routing.grid.var.river_mannings,
            shape_exponent=shape_exponent_value,
            min_depth_m=min_depth_m,
        )
        levee_depth_m: ArrayFloat32 = np.where(
            is_resolved,
            bankfull_depth_m + (levee_normal_depth_m - bankfull_normal_depth_m),
            levee_normal_depth_m,
        ).astype(np.float32)

        # Unprotected cells have no levees; levees never lie below the bankfull depth
        levee_depth_m = np.where(
            is_protected,
            np.maximum(levee_depth_m, bankfull_depth_m),
            bankfull_depth_m,
        ).astype(np.float32)

        max_realistic_depth_m: np.float32 = np.float32(250.0)
        if not bool(np.all(levee_depth_m <= max_realistic_depth_m)):
            max_levee_depth_m: float = float(np.nanmax(levee_depth_m))
            raise ValueError(
                f"Calculated levee depth exceeds realistic bounds ({max_realistic_depth_m} m). "
                f"Max depth found: {max_levee_depth_m:.2f} m."
            )

        return levee_depth_m

    def get_river_width_alpha_and_beta(
        self,
        beta: float,
        default_alpha: float,
    ) -> tuple[ArrayFloat32, ArrayFloat32]:
        """Coefficients of the water width W = alpha * Q^beta at the current discharge.

        Used for the wetted channel area of the kinematic reaches
        (calculate_wetted_channel_area) and for the geometry of rivers outside the grid
        (_estimate_unrepresented_rivers_geometry); the bankfull channels use
        get_width_coefficient_from_observed_rivers instead.

        For river widths where we have an observed average river width, we use the default
        values for the first year of simulation, and then calculate the river width
        based on the average river width and the discharge using the a power law

            river_width = alpha * discharge^beta

        Re-arranging for alpha gives:

            alpha = river_width / discharge^beta

        for rivers where we don't have an observed average river width, we use the default
        for alpha throughout the simulation.

        Args:
            beta: The beta parameter for the kinematic wave routing.
            default_alpha: The default alpha value to use for rivers without an observed average river width.

        Returns:
            A tuple containing:
            - alpha: The alpha parameter for the kinematic wave routing, which is a 1D array with the same shape as the grid.
            - beta_array: The beta parameter for the kinematic wave routing, which is a 1D array with the same shape as the grid.
        """
        # for all rivers we use the default beta value.
        beta_array: ArrayFloat32 = np.full_like(
            self.routing.var.observed_average_river_width, beta, dtype=np.float32
        )

        # for the first year of simulation, we use the default alpha value for all rivers
        if self.routing.var.discharge_step_count < 365 * 24:
            alpha: ArrayFloat32 = np.full_like(
                self.routing.var.observed_average_river_width,
                default_alpha,
                dtype=np.float32,
            )
        # after the first year, we calculate the alpha value based on the observed average river width and the discharge
        else:
            average_discharge: ArrayFloat64 = (
                self.routing.var.sum_of_all_discharge_steps
                / (self.routing.var.discharge_step_count)
            ).astype(np.float64)
            # re-arranged formula for alpha, where we use the observed average river width and the average discharge to calculate alpha
            alpha: ArrayFloat32 = np.full_like(
                self.routing.var.observed_average_river_width,
                default_alpha,
                dtype=np.float32,
            )  # default alpha everywhere
            calculate_alpha = (
                (~np.isnan(self.routing.var.observed_average_river_width))
                & (self.routing.grid.var.waterbody_ids == -1)
                & (average_discharge > 0)
            )  # decide where alpha should be calculated
            alpha[calculate_alpha] = self.routing.var.observed_average_river_width[
                calculate_alpha
            ] / (
                np.maximum(average_discharge[calculate_alpha], np.float32(1e-6))
                ** beta_array[calculate_alpha]
            )  # calculate alpha

        return alpha, beta_array
