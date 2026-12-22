"""Soil water flow functions."""

import numpy as np
import numpy.typing as npt
from numba import njit

from geb.geb_types import (
    ArrayFloat32,
    Shape,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
)
from geb.numba_config import NUMBA_CACHE
from geb.workflows.numba_stack_array import stack_empty

from ..landcovers import (
    FOREST,
    OPEN_WATER,
    PADDY_IRRIGATED,
    SEALED,
    SEALED_PAVED_FRACTION,
)
from .constants import (
    FIELD_CAPACITY_DRAINAGE_FLUX_M_PER_S,
    MACROPORE_RADIUS_M,
    MACROPOROSITY,
    MIN_DRAINABLE_SATURATION,
    N_SOIL_LAYERS,
    ORGANIC_MATTER_BULK_DENSITY_KG_PER_DM3,
    REGOLITH_LAYER_INDEX,
    REGOLITH_LAYER_MAX_THICKNESS_M,
    REGOLITH_LAYER_MIN_THICKNESS_M,
    REGOLITH_MIN_ROCK_FRAGMENTS_PERCENTAGE,
    SOILGRIDS_PROFILE_DEPTH_M,
    VOLUMETRIC_HEAT_CAPACITY_WATER_J_PER_M3_K,
)
from .energy import (
    apply_rain_heat_advection,
    get_temperature_and_frozen_fraction_from_enthalpy_scalar,
)


@njit(cache=NUMBA_CACHE, inline="always")
def add_water_to_topwater_and_evaporate_open_water(
    natural_available_water_infiltration_m: np.float32,
    actual_irrigation_consumption_m: np.float32,
    land_use_type: np.int32,
    potential_direct_evaporation_m: np.float32,
    topwater_m: np.float32,
) -> tuple[np.float32, np.float32]:
    """Add available water to topwater and calculate open water evaporation.

    Args:
        natural_available_water_infiltration_m: Natural available water (m).
        actual_irrigation_consumption_m: Actual irrigation consumption (m).
        land_use_type: Land use type (-).
        potential_direct_evaporation_m: Potential direct evaporation (soil/water) (m).
        topwater_m: Topwater storage before update (m).

    Returns:
        A tuple containing:
            - Updated topwater storage (m)
            - Actual open water evaporation (m)
    """
    # Add water to topwater
    topwater_m += (
        natural_available_water_infiltration_m + actual_irrigation_consumption_m
    )

    # Calculate open water evaporation for water-based or sealed land use types.
    # For natural areas, direct (bare soil) evaporation is handled later by
    # calculate_bare_soil_evaporation.
    if land_use_type in (OPEN_WATER, PADDY_IRRIGATED, SEALED):
        open_water_evaporation_m = min(
            max(np.float32(0.0), topwater_m),
            potential_direct_evaporation_m,
        )
    else:
        open_water_evaporation_m = np.float32(0.0)

    # Subtract evaporation from topwater
    topwater_m -= open_water_evaporation_m

    return topwater_m, open_water_evaporation_m


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_spatial_infiltration_excess(
    infiltration_capacity_mean: np.float32,
    available_water: np.float32,
    shape_parameter_beta: np.float32,
) -> tuple[np.float32, np.float32]:
    """Calculate effective infiltration and runoff using spatial variability of infiltration capacity.

    Hortonian runoff from partial areas, following the probability-distributed
    principle of Moore (1985): the local infiltration capacity within the cell varies
    around the mean Green-Ampt capacity f, and runoff forms where the local capacity
    is exceeded. Integrating the capacity distribution over the available water P
    gives the infiltration

        I = f (1 - (1 + beta P / f)^(-1 / beta)),

    for which the local capacities follow a generalized Pareto (Lomax) distribution
    with mean f and shape beta / (1 + beta). Its tail is unbounded, so some area
    keeps infiltrating however large P is, and I approaches f for large P. As beta
    approaches 0 it becomes the exponential distribution, I = f (1 - exp(-P / f));
    a larger beta gives more runoff from small amounts of water.

    Args:
        infiltration_capacity_mean: The mean infiltration capacity (Green-Ampt capacity) in the cell (m).
        available_water: The amount of water available for infiltration (e.g. precipitation) (m).
        shape_parameter_beta: Shape parameter beta of the capacity distribution (>= 0).

    Returns:
        A tuple containing:
            - infiltration: Effective infiltration amount (m).
            - runoff: Runoff amount due to infiltration excess (m).
    """
    if available_water <= np.float32(0.0):
        return np.float32(0.0), np.float32(0.0)

    if infiltration_capacity_mean <= np.float32(0.0):
        return np.float32(0.0), available_water

    # Higher beta = more early runoff, slower approach to mean
    # Limit as beta -> 0 is the Exponential Distribution: I = f_mean * (1 - exp(-P/f_mean))
    # For beta > 0, we use the Generalized Pareto / Lomax integral
    if shape_parameter_beta < np.float32(1e-4):
        infiltration: np.float32 = infiltration_capacity_mean * (
            np.float32(1.0) - np.exp(-available_water / infiltration_capacity_mean)
        )
    else:
        exponent = np.float32(-1.0) / shape_parameter_beta
        base = np.float32(1.0) + (
            shape_parameter_beta * available_water / infiltration_capacity_mean
        )
        infiltration: np.float32 = infiltration_capacity_mean * (
            np.float32(1.0) - base**exponent
        )

    # Clamp infiltration to available water to prevent precision errors
    infiltration: np.float32 = min(infiltration, available_water)

    runoff: np.float32 = available_water - infiltration
    # Prevent negative runoff due to float precision
    runoff: np.float32 = max(runoff, np.float32(0.0))

    return infiltration, runoff


@njit(cache=NUMBA_CACHE, inline="always")
def get_substrate_conductivity(
    regolith_layer_thickness_m: np.float32,
    regolith_conductivity_m_per_s: np.float32,
    rock_conductivity_m_per_s: np.float32,
) -> np.float32:
    """Saturated conductivity of the substrate directly below the soil column.

    The soil column ends at most REGOLITH_LAYER_MAX_THICKNESS_M below the SoilGrids
    profile. Where the rock lies deeper (the regolith layer has its full thickness),
    the soil rests on more of the same weathered regolith, which takes the water as
    the regolith layer does. Where the rock lies within the soil column, the soil
    rests on the rock, with the rock intake conductivity
    (LandSurface.rock_intake_conductivity_m_per_s): that of the weathered rock at
    the base of the column in hard rock, the aquifer conductivity elsewhere.

    Args:
        regolith_layer_thickness_m: Thickness of the regolith layer of the soil
            column (m).
        regolith_conductivity_m_per_s: Saturated vertical conductivity of the
            regolith layer (m/s).
        rock_conductivity_m_per_s: Rock intake conductivity: saturated conductivity
            of the rock directly below the soil column (m/s).

    Returns:
        Saturated conductivity of the substrate (m/s).
    """
    if regolith_layer_thickness_m >= REGOLITH_LAYER_MAX_THICKNESS_M - np.float32(1e-3):
        return regolith_conductivity_m_per_s
    return rock_conductivity_m_per_s


@njit(cache=NUMBA_CACHE, inline="always")
def get_base_perched_fraction(
    groundwater_depth_m: np.float32,
    soil_depth_m: np.float32,
    substrate_conductivity_m_per_s: np.float32,
    bottom_layer_conductivity_m_per_s: np.float32,
) -> np.float32:
    """Share of the free water of the lowest soil layer that perches on the substrate.

    Water perches over a layer that conducts less than the layer above it. Where the
    water table lies in the soil, the soil base is saturated and the water above it
    perches. Otherwise the substrate below the soil (rock, deeper regolith, karst)
    takes the water as far as it conducts: over tight rock the water perches, over
    permeable substrate with a deep water table it drains down and is on its way to
    the groundwater, like free water over a layer that still takes up water.

    Args:
        groundwater_depth_m: Depth of the water table below the surface (m).
        soil_depth_m: Depth of the soil base below the surface (m).
        substrate_conductivity_m_per_s: Saturated conductivity of the substrate below
            the soil column (weathered rock, karst rock or aquifer) (m/s).
        bottom_layer_conductivity_m_per_s: Saturated vertical conductivity of the
            lowest soil layer (m/s), positive (checked once when the soil properties
            are set; an assert here would stop numba from running the cell loop that
            inlines this function in parallel).

    Returns:
        Share of the free water of the lowest layer that perches (-, 0 to 1).
    """
    if groundwater_depth_m <= soil_depth_m:
        return np.float32(1.0)
    return max(
        np.float32(1.0)
        - min(
            substrate_conductivity_m_per_s / bottom_layer_conductivity_m_per_s,
            np.float32(1.0),
        ),
        np.float32(0.0),
    )


@njit(cache=NUMBA_CACHE, inline="always")
def set_hillslope_store(
    water_content_m: ArrayFloat32,
    water_content_specific_retention_m: ArrayFloat32,
    water_content_saturated_m: ArrayFloat32,
    soil_layer_height_m: ArrayFloat32,
    groundwater_depth_m: np.float32,
    perched_m: ArrayFloat32,
    free_m: ArrayFloat32,
    capacity_m: ArrayFloat32,
    base_perched_fraction: np.float32,
) -> tuple[np.float32, np.float32]:
    """Perched water and drainable pore space of the soil as one hillslope store.

    This one store gives both the lateral outflow at the foot of the hillslope
    (interflow, see set_hillslope_interflow) and the part of the hillslope that is
    saturated to the surface (see calculate_hillslope_saturated_area_fraction).

    The saturated zone of a hillslope builds up from below: free water (above the
    specific retention, see set_specific_retention) over a layer that still takes
    up water drains down, it is on its way and not part of a saturated zone. The free water of a layer counts as perched in
    proportion to the filling of the drainable pores of the layer below. Below the
    lowest layer lies the substrate (rock or deeper regolith): free water perches on
    it only as far as the substrate conducts less than the soil (base_perched_fraction,
    see get_base_perched_fraction). The part of a layer below the water table is
    groundwater and not part of the store.

    Args:
        water_content_m: Water content per layer (m).
        water_content_specific_retention_m: Specific retention per layer (m; see
            set_specific_retention).
        water_content_saturated_m: Water content at saturation per layer (m).
        soil_layer_height_m: Thickness per layer (m).
        groundwater_depth_m: Depth of the water table below the surface (m).
        perched_m: Output: perched water per layer (m).
        free_m: Output: water above the specific retention and above the water
            table per layer (m).
        capacity_m: Output: drainable pore space above the water table per layer (m).
        base_perched_fraction: Share of the free water of the lowest layer that
            perches on the substrate (-, 0 to 1).

    Returns:
        Perched water of the store (m) and drainable pore space of the store (m).
    """
    n_layers: int = water_content_m.shape[0]
    total_perched_m: np.float32 = np.float32(0.0)
    total_capacity_m: np.float32 = np.float32(0.0)
    layer_top_depth_m: np.float32 = np.float32(0.0)
    for layer in range(n_layers):
        drainable_capacity_m: np.float32 = max(
            water_content_saturated_m[layer]
            - water_content_specific_retention_m[layer],
            np.float32(0.0),
        )
        submerged_fraction: np.float32 = min(
            max(
                (layer_top_depth_m + soil_layer_height_m[layer] - groundwater_depth_m)
                / soil_layer_height_m[layer],
                np.float32(0.0),
            ),
            np.float32(1.0),
        )
        capacity_m[layer] = (
            np.float32(1.0) - submerged_fraction
        ) * drainable_capacity_m
        free_m[layer] = min(
            max(
                water_content_m[layer]
                - water_content_specific_retention_m[layer]
                - submerged_fraction * drainable_capacity_m,
                np.float32(0.0),
            ),
            capacity_m[layer],
        )
        filling_below: np.float32 = base_perched_fraction
        if layer < n_layers - 1:
            filling_below = min(
                max(
                    (
                        water_content_m[layer + 1]
                        - water_content_specific_retention_m[layer + 1]
                    )
                    / max(
                        water_content_saturated_m[layer + 1]
                        - water_content_specific_retention_m[layer + 1],
                        np.float32(1e-6),
                    ),
                    np.float32(0.0),
                ),
                np.float32(1.0),
            )
        perched_m[layer] = free_m[layer] * filling_below
        total_perched_m += perched_m[layer]
        total_capacity_m += capacity_m[layer]
        layer_top_depth_m += soil_layer_height_m[layer]
    return total_perched_m, total_capacity_m


@njit(cache=NUMBA_CACHE, inline="always")
def get_hillslope_store_filling(
    water_content_m: ArrayFloat32,
    water_content_specific_retention_m: ArrayFloat32,
    water_content_saturated_m: ArrayFloat32,
    soil_layer_height_m: ArrayFloat32,
    groundwater_depth_m: np.float32,
    base_perched_fraction: np.float32,
) -> np.float32:
    """Filling of the hillslope store with perched water, for the saturated area.

    The store is the one that gives the interflow (see set_hillslope_store). A soil
    without drainable pore space above the water table is full.

    Args:
        water_content_m: Water content per layer (m).
        water_content_specific_retention_m: Specific retention per layer (m; see
            set_specific_retention).
        water_content_saturated_m: Water content at saturation per layer (m).
        soil_layer_height_m: Thickness per layer (m).
        groundwater_depth_m: Depth of the water table below the surface (m).
        base_perched_fraction: Share of the free water of the lowest layer that
            perches on the substrate (-, 0 to 1).

    Returns:
        Perched water as a fraction of the drainable pores of the store (-, 0 to 1).
    """
    perched_m = stack_empty(N_SOIL_LAYERS, np.float32)
    free_m = stack_empty(N_SOIL_LAYERS, np.float32)
    capacity_m = stack_empty(N_SOIL_LAYERS, np.float32)
    total_perched_m, total_capacity_m = set_hillslope_store(
        water_content_m,
        water_content_specific_retention_m,
        water_content_saturated_m,
        soil_layer_height_m,
        groundwater_depth_m,
        perched_m,
        free_m,
        capacity_m,
        base_perched_fraction,
    )
    if total_capacity_m <= np.float32(1e-6):
        return np.float32(1.0)
    return min(total_perched_m / total_capacity_m, np.float32(1.0))


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_hillslope_saturated_area_fraction(
    effective_soil_saturation: np.float32,
) -> np.float32:
    """Calculate the part of a hillslope that is saturated to the surface.

    Follows from the kinematic storage model of the hillslope that also gives the
    lateral subsurface flow (Sloan and Moore, 1984): the saturated zone is a wedge
    that is thickest at the foot of the slope. While the store is less than half
    full the wedge stays below the surface. Above that the wedge reaches the surface
    over the lower part a of the slope, and the relative storage is S = (1 + a) / 2,
    so a = 2 S - 1. There is no shape parameter. The store is the same one that gives
    the lateral outflow (see set_hillslope_store): the outflow stops growing at the
    filling where the saturated area starts.

    Args:
        effective_soil_saturation: Filling of the hillslope store with perched water
            (-), between 0 and 1 (see get_hillslope_store_filling).

    Returns:
        Fraction of the area that is saturated to the surface (-).
    """
    return min(
        max(
            np.float32(2.0) * effective_soil_saturation - np.float32(1.0),
            np.float32(0.0),
        ),
        np.float32(1.0),
    )


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_green_ampt_infiltration_increment(
    cumulative_infiltration_m: np.float32,
    saturated_hydraulic_conductivity_m_per_s: np.float32,
    wetting_front_suction_head_m: np.float32,
    moisture_deficit: np.float32,
    duration_s: np.float32,
) -> np.float32:
    """Calculate the Green-Ampt infiltration capacity over a time step.

    Under ponded conditions the infiltration rate is (Heber Green and Ampt, 1911)
        f = K (1 + P / F),  with P = psi * dtheta,
    which integrates to (Chow et al., 1988; Eq. 4.3.6)
        K t = F - P ln(1 + F / P).
    Starting from the current cumulative infiltration F, the increment dF over a
    step dt therefore satisfies
        g(dF) = dF - P ln(1 + dF / (F + P)) - K dt = 0.
    This equation is solved directly for dF. Computing dF as the difference of two
    cumulative totals instead would let any error in the totals, which grow during
    an event, swamp the much smaller increment.

    g is increasing and convex in dF, so Newton iterations that start above the
    root decrease monotonically to it without overshooting. Two upper bounds are
    available: dF <= f(F) dt, because the rate only decreases during the step, and
    dF <= K dt + sqrt(2 K P dt), the increment of a dry soil (F = 0) over the same
    step, because a wetter soil infiltrates less. The lower bound is dF >= K dt.

    References:
        Heber Green, W. and Ampt, G.A. (1911) 'Studies on Soil Phyics.', The Journal of Agricultural Science, 4(1), pp. 1-24. doi:10.1017/S0021859600001441.
        Chow, V. T., Maidment, D. R., & Mays, L. W. (1988). Applied Hydrology. McGraw-Hill.

    Args:
        cumulative_infiltration_m: Cumulative infiltration at the start of the step (m).
        saturated_hydraulic_conductivity_m_per_s: Saturated hydraulic conductivity (m/s).
        wetting_front_suction_head_m: Wetting front suction head psi (m).
        moisture_deficit: Moisture deficit dtheta [-].
        duration_s: Length of the step (s).

    Returns:
        Infiltration capacity over the step (m).
    """
    if saturated_hydraulic_conductivity_m_per_s <= np.float32(
        0.0
    ) or duration_s <= np.float32(0.0):
        return np.float32(0.0)

    # Solve in float64: g is a small difference of larger terms when dF << F + P.
    conductivity_times_duration: np.float64 = np.float64(
        saturated_hydraulic_conductivity_m_per_s
    ) * np.float64(duration_s)
    suction_potential: np.float64 = np.float64(
        wetting_front_suction_head_m
    ) * np.float64(moisture_deficit)
    # Darcy limit: without capillary suction the rate is K.
    if suction_potential <= 0.0:
        return np.float32(conductivity_times_duration)

    cumulative: np.float64 = max(np.float64(cumulative_infiltration_m), np.float64(0.0))
    cumulative_plus_suction: np.float64 = cumulative + suction_potential

    increment: np.float64 = conductivity_times_duration + np.sqrt(
        2.0 * conductivity_times_duration * suction_potential
    )
    if cumulative > 0.0:
        increment = min(
            increment,
            conductivity_times_duration * (1.0 + suction_potential / cumulative),
        )

    for _ in range(50):
        residual: np.float64 = (
            increment
            - suction_potential * np.log1p(increment / cumulative_plus_suction)
            - conductivity_times_duration
        )
        derivative: np.float64 = (cumulative + increment) / (
            cumulative_plus_suction + increment
        )
        newton_step: np.float64 = residual / derivative
        increment -= newton_step
        # Newton converges quadratically: the remaining error is far below float32 precision
        if newton_step <= 1e-4 * increment:
            break

    return np.float32(max(increment, conductivity_times_duration))


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_effective_wetting_front_suction(
    bubbling_pressure_m_positive: np.float32,
    lambda_pore_size_distribution: np.float32,
    effective_saturation: np.float32 = np.float32(0.0),
) -> np.float32:
    """Calculate effective wetting front suction head for Green-Ampt infiltration.

    Computes the effective capillary drive across the wetting front (psi_f) based on
    Brooks-Corey parameters and initial moisture content ahead of the front, using the
    analytical solution of the hydraulic conductivity integral from Brakensiek (1977)
    and Rawls, Brakensiek & Miller (1983).

    Notes:
        The capillary drive across the wetting front is defined by:
            H_c = integral_0^{psi_i} K_r(psi) dpsi
        The effective wetting front suction head psi_f is H_c / 2; the factor 1/2
        converts the air-entry (drainage) pressure to the water-entry (wetting)
        pressure (Bouwer, 1966; Brakensiek, 1977; Rawls et al., 1983):
            psi_f = (psi_b / 2) * (2 + 3*lambda - S_e^((1 + 3*lambda) / lambda)) / (1 + 3*lambda)
        where psi_b is the bubbling pressure, lambda is the pore size distribution index,
        and S_e is the initial effective saturation ahead of the wetting front.

    Args:
        bubbling_pressure_m_positive: Soil bubbling pressure / air entry potential (meters).
            Must be positive.
        lambda_pore_size_distribution: Brooks-Corey pore size distribution index (-).
        effective_saturation: Effective saturation ahead of the wetting front (-),
            bounded between 0.0 (dry) and 1.0 (saturated).

    Returns:
        Effective wetting front suction head (meters).
    """
    s_e: np.float32 = min(max(effective_saturation, np.float32(0.0)), np.float32(1.0))
    lambda_safe: np.float32 = max(lambda_pore_size_distribution, np.float32(1e-4))
    bubbling_safe: np.float32 = max(bubbling_pressure_m_positive, np.float32(1e-4))

    eta: np.float32 = np.float32(2.0) + np.float32(3.0) * lambda_safe
    denominator: np.float32 = np.float32(1.0) + np.float32(3.0) * lambda_safe
    exponent: np.float32 = denominator / lambda_safe

    if s_e > np.float32(0.0):
        sat_term: np.float32 = s_e**exponent
    else:
        sat_term = np.float32(0.0)

    psi_f: np.float32 = (bubbling_safe / np.float32(2.0)) * (
        (eta - sat_term) / denominator
    )

    return max(psi_f, np.float32(1e-4))


@njit(cache=NUMBA_CACHE, inline="always")
def get_green_ampt_params(
    wetting_front_depth_m: np.float32,
    soil_layer_height_m: ArrayFloat32,
    w: ArrayFloat32,
    ws: ArrayFloat32,
    wres: ArrayFloat32,
    bubbling_pressure_m_positive: ArrayFloat32,
    lambda_pore_size_distribution: ArrayFloat32,
) -> tuple[int, np.float32, np.float32]:
    """Helper to determine active layer and Green-Ampt parameters at the wetting front depth.

    This function identifies which soil layer currently contains the wetting front and calculates
    the effective hydraulic parameters (suction head, moisture deficit) needed for the Green-Ampt
    infiltration equation. It accounts for soil layering by estimating the initial moisture content
    ahead of the front based on mass balance and "piston flow" assumptions.

    Args:
        wetting_front_depth_m: Current depth of the wetting front (meters).
        soil_layer_height_m: Thickness of each soil layer (meters).
        w: Current total water column in each soil layer (meters).
        ws: Saturated water column capacity of each soil layer (meters).
        wres: Residual water column of each soil layer (meters).
        bubbling_pressure_m_positive: Bubbling pressure parameter for each layer (meters).
        lambda_pore_size_distribution: Pore size distribution index (lambda) for each layer (-).

    Returns:
        A tuple containing:
            - idx: Index of the soil layer containing the wetting front.
            - psi: Effective wetting front suction head (meters).
            - delta_theta: Moisture deficit at the wetting front (-).

    Notes:
        - Assumes piston flow: Soil behind the wetting front is fully saturated.
        - Calculates moisture ahead of the front by subtracting the saturated water volume behind the front
          from the total layer water volume.
        - Uses effective wetting front suction head rather than matric tension to properly represent
          capillary drive under Green-Ampt theory (Brakensiek, 1977; Rawls et al., 1983).
    """
    current_depth: np.float32 = np.float32(0.0)
    n_layers: int = len(soil_layer_height_m)
    idx: int = 0
    depth_in_layer: np.float32 = np.float32(0.0)

    # Find which layer the wetting front is currently in
    for i in range(n_layers):
        h: np.float32 = soil_layer_height_m[i]
        # Use epsilon to handle boundaries
        if wetting_front_depth_m < current_depth + h - np.float32(1e-4):
            idx = i
            depth_in_layer = max(np.float32(0.0), wetting_front_depth_m - current_depth)
            break
        current_depth += h
    else:
        # Front is below the bottom layer
        idx = n_layers - 1
        depth_in_layer = soil_layer_height_m[idx]

    layer_h: np.float32 = soil_layer_height_m[idx]

    # Reconstruct initial moisture content ahead of the front.
    # w[idx] is the total water column in the layer (meters).
    # Since we assume piston flow, the part of the layer behind the front (depth_in_layer)
    # is saturated using the Green-Ampt assumption.
    theta_sat: np.float32 = ws[idx] / layer_h
    remaining_height: np.float32 = layer_h - depth_in_layer

    if remaining_height > np.float32(1e-4):
        # Mass balance: Total Water = Water_Behind + Water_Ahead
        water_behind: np.float32 = depth_in_layer * theta_sat
        water_ahead: np.float32 = max(np.float32(0.0), w[idx] - water_behind)
        theta_initial: np.float32 = water_ahead / remaining_height

        # Clamp to physical limits
        # use a small epsilon as floor
        theta_floor: np.float32 = np.float32(1e-9)

        theta_initial = max(theta_initial, theta_floor)
        theta_initial = min(theta_initial, theta_sat - np.float32(1e-9))
    else:
        # Layer fully invaded; assume near saturation (small deficit)
        theta_initial = theta_sat - np.float32(1e-3)

    delta_theta: np.float32 = max(theta_sat - theta_initial, np.float32(1e-4))

    # Calculate effective wetting front suction based on Brooks-Corey parameters and initial moisture
    theta_res: np.float32 = wres[idx] / layer_h
    delta_theta_max: np.float32 = max(theta_sat - theta_res, np.float32(1e-6))
    effective_saturation: np.float32 = min(
        max((theta_initial - theta_res) / delta_theta_max, np.float32(0.0)),
        np.float32(1.0),
    )

    psi: np.float32 = calculate_effective_wetting_front_suction(
        bubbling_pressure_m_positive=bubbling_pressure_m_positive[idx],
        lambda_pore_size_distribution=lambda_pore_size_distribution[idx],
        effective_saturation=effective_saturation,
    )
    # The capillary drive of Green-Ampt is psi * delta_theta. It vanishes when the soil
    # ahead of the front is saturated because delta_theta goes to zero; the suction
    # head itself stays finite (half the bubbling pressure, Rawls et al., 1983).

    return idx, psi, delta_theta


# Conductivity of the wetted zone behind an infiltration front as a fraction of the
# saturated conductivity. Water that infiltrates from the surface traps air in part
# of the pores, so the wetted zone does not become fully saturated. The Green-Ampt
# conductivity is taken as half the saturated conductivity (Bouwer, H. (1966). Rapid
# field measurement of air entry value and hydraulic conductivity of soil as
# significant parameters in flow system analysis. Water Resources Research, 2,
# 729-738), as in Rawls, W. J., Brakensiek, D. L., & Miller, N. (1983). Green-Ampt
# infiltration parameters from soils data. Journal of Hydraulic Engineering, 109(1),
# 62-70 (eq. 6: K = Ks / 2). It applies to infiltration from above only; water that
# is redistributed, drains or flows sideways within the soil uses the saturated
# conductivity itself.
WETTED_ZONE_CONDUCTIVITY_FRACTION: np.float32 = np.float32(0.5)

# Shape of the sub-grid distribution of ice in frozen soil (Niu and Yang, 2006; as in CLM 3.5-4).
FROZEN_SOIL_IMPERMEABLE_SHAPE: np.float32 = np.float32(3.0)


@njit(cache=NUMBA_CACHE, inline="always")
def get_frozen_soil_permeable_fraction(
    ice_m: np.float32, saturated_water_content_m: np.float32
) -> np.float32:
    """Fraction of a soil layer that still conducts water when part of its pores hold ice.

    Ice blocks the pores it fills, but the air-filled pores of a frozen soil stay open:
    a soil that froze when dry still takes up water, a soil that froze when wet hardly
    does (Zhao and Gray, 1999; Demand et al., 2019). The ice content varies within a
    cell, so the impermeable part grows with the ice saturation of the pores
    (ice volume / porosity) along the distribution of Niu and Yang (2006):

        F_imp = (exp(-a (1 - S_ice)) - exp(-a)) / (1 - exp(-a)), a = 3

    Niu, G.-Y., and Yang, Z.-L. (2006). Effects of frozen soil on snowmelt runoff and soil
    water storage at a continental scale. J. Hydrometeorol., 7, 937-952.

    Args:
        ice_m: Ice in the layer (m water equivalent).
        saturated_water_content_m: Water content of the layer at saturation, the pore volume (m).

    Returns:
        Permeable fraction of the layer (-), 1 without ice and 0 when ice fills all pores.
    """
    ice_saturation: np.float32 = min(
        max(ice_m / max(saturated_water_content_m, np.float32(1e-9)), np.float32(0.0)),
        np.float32(1.0),
    )
    exp_shape: np.float32 = np.exp(-FROZEN_SOIL_IMPERMEABLE_SHAPE)
    impermeable_fraction: np.float32 = (
        np.exp(-FROZEN_SOIL_IMPERMEABLE_SHAPE * (np.float32(1.0) - ice_saturation))
        - exp_shape
    ) / (np.float32(1.0) - exp_shape)
    return np.float32(1.0) - min(
        max(impermeable_fraction, np.float32(0.0)), np.float32(1.0)
    )


@njit(inline="always", cache=NUMBA_CACHE)
def splitmix64(x: np.uint64) -> np.uint64:
    """Deterministic stateless hash.

    Args:
        x: Input integer to hash.

    Returns:
        A hashed integer output.
    """
    x: np.uint64 = (x ^ (x >> 30)) * np.uint64(0xBF58476D1CE4E5B9)
    x: np.uint64 = (x ^ (x >> 27)) * np.uint64(0x94D049BB133111EB)
    return x ^ (x >> 31)


# Precompute lognormal weights for rainfall distribution over substeps.
# Each row of LUT corresponds to a different random distribution of rainfall across
# the 6 substeps, simulating temporal variability in infiltration capacity.
# Generate continuous log-normal noise

# Table size MUST be a power of two
TABLE_SIZE: int = 1024
assert (TABLE_SIZE & (TABLE_SIZE - 1)) == 0, "TABLE_SIZE must be a power of two"
MASK: np.uint64 = np.uint64(TABLE_SIZE - 1)

# Default sigma presets by precipitation forcing source
FORCING_SOURCE_SIGMA_DEFAULTS: dict[str, float] = {
    "ERA5-Land": 1.2,
    "MSWEP": 0.8,
    "ECMWF": 1.2,
}


def generate_rainfall_lookup_table(
    sigma: float,
    table_size: int = TABLE_SIZE,
    seed: int = 42,
) -> TwoDArrayFloat32:
    """Generate precomputed lognormal weights for rainfall distribution across substeps.

    Args:
        sigma: Lognormal standard deviation shape parameter.
        table_size: Number of table rows (must be a power of two).
        seed: Random seed for reproducible table generation.

    Returns:
        2D array of shape (table_size, 6) with normalized row weights summing to 1.0.
    """
    raw: TwoDArrayFloat64 = np.random.default_rng(seed).lognormal(
        mean=0.0,
        sigma=sigma,
        size=(table_size, 6),
    )
    table: TwoDArrayFloat32 = (raw / raw.sum(axis=1)[:, np.newaxis]).astype(np.float32)

    return table


@njit(cache=NUMBA_CACHE, inline="always")
def get_macropore_wall_area_per_ground_area(
    layer_top_m: np.float32,
    layer_height_m: np.float32,
    structural_depth_m: np.float32,
) -> np.float32:
    """Area of the macropore walls in a soil layer per unit ground area (m2/m2).

    Cylindrical pores of radius r and volume share phi (MACROPOROSITY) have a wall
    area of 2 phi / r per unit soil volume. With phi(z) = MACROPOROSITY exp(-z / d)
    this integrates over a layer to
    (2 MACROPOROSITY / r) d (exp(-z_top / d) - exp(-z_bottom / d)).

    Args:
        layer_top_m: Depth of the top of the layer (m).
        layer_height_m: Thickness of the layer (m).
        structural_depth_m: e-folding depth of the soil structure (m).

    Returns:
        Wall area per unit ground area (m2/m2).
    """
    return (
        np.float32(2.0)
        * MACROPOROSITY
        / MACROPORE_RADIUS_M
        * structural_depth_m
        * (
            np.exp(-layer_top_m / structural_depth_m)
            - np.exp(-(layer_top_m + layer_height_m) / structural_depth_m)
        )
    )


@njit(cache=NUMBA_CACHE, inline="always")
def calculate_depression_spillover_runoff(
    topwater_m: np.float32,
    depression_storage_capacity_m: np.float32 = np.float32(0.0025),
    runoff_shape_parameter: np.float32 = np.float32(1.0),
) -> tuple[np.float32, np.float32]:
    """Calculate surface runoff and retained topwater from depression storage spillover.

    Surface hollows and puddles retain ponded surface water up to the depression
    storage capacity. As topwater accumulates, water progressively connects and spills
    over into direct surface runoff.

    Args:
        topwater_m: Total surface water before runoff partitioning (meters).
        depression_storage_capacity_m: Maximum puddle/depression storage capacity (meters).
        runoff_shape_parameter: Exponent governing how quickly puddles overflow [-].
            Higher values retain more water before overflowing; lower values produce earlier runoff.

    Returns:
        A tuple containing:
            - retained_topwater_m: Water retained in surface depressions (meters).
            - direct_runoff_m: Direct surface runoff leaving the cell (meters).
    """
    if topwater_m <= np.float32(0.0):
        return np.float32(0.0), np.float32(0.0)

    if depression_storage_capacity_m <= np.float32(0.0):
        return np.float32(0.0), topwater_m

    inv_shape_plus_one: np.float32 = np.float32(1.0) / (
        runoff_shape_parameter + np.float32(1.0)
    )

    if topwater_m <= depression_storage_capacity_m:
        relative_storage: np.float32 = topwater_m / depression_storage_capacity_m
        direct_runoff_m: np.float32 = (
            topwater_m * inv_shape_plus_one * (relative_storage**runoff_shape_parameter)
        )
        retained_topwater_m: np.float32 = topwater_m - direct_runoff_m
    else:
        max_retention: np.float32 = depression_storage_capacity_m * (
            np.float32(1.0) - inv_shape_plus_one
        )
        retained_topwater_m = max_retention
        direct_runoff_m = topwater_m - retained_topwater_m

    return retained_topwater_m, direct_runoff_m


@njit(cache=NUMBA_CACHE, inline="always")
def recede_wetting_front(
    wetting_front_depth_m: np.float32,
    slope_m_per_m: np.float32,
    ws: ArrayFloat32,
    wres: ArrayFloat32,
    wfc: ArrayFloat32,
    w: ArrayFloat32,
    soil_layer_height_m: ArrayFloat32,
    saturated_hydraulic_conductivity_m_per_s: ArrayFloat32,
    bubbling_pressure_m_positive: ArrayFloat32,
    lambda_pore_size_distribution: ArrayFloat32,
) -> tuple[np.float32, np.float32, np.float32, int]:
    """Recession of the Green-Ampt wetting front over one hour without ponded water.

    Args:
        wetting_front_depth_m: Depth of the wetting front (m).
        slope_m_per_m: Slope (m/m).
        ws: Saturated water content per layer (m).
        wres: Residual water content per layer (m).
        wfc: Water content at field capacity per layer (m).
        w: Water content per layer (m).
        soil_layer_height_m: Thickness per layer (m).
        saturated_hydraulic_conductivity_m_per_s: Saturated conductivity per layer (m/s).
        bubbling_pressure_m_positive: Bubbling pressure per layer (m).
        lambda_pore_size_distribution: Pore size index per layer (-).

    Returns:
        Wetting front depth (m), suction head (m), moisture deficit (-) and the index
        of the layer that holds the front (-1 without a front).
    """
    wetting_front_suction_head_m: np.float32 = np.float32(0.0)
    wetting_front_moisture_deficit: np.float32 = np.float32(0.0)
    green_ampt_active_layer_idx: int = -1
    if wetting_front_depth_m > np.float32(0.0):
        # Continuous wetting front recession (decay) during rain hiatus (Chu, 1978;
        # Ogden and Saghafian, 1997).
        # Mobile water stored behind the front drains downward under normal gravity drainage.
        cos_alpha: np.float32 = np.float32(1.0) / np.sqrt(
            np.float32(1.0) + slope_m_per_m * slope_m_per_m
        )
        # The layer that holds the front: the wetted zone drains through it.
        front_layer: int = soil_layer_height_m.size - 1
        layer_bottom_m: np.float32 = np.float32(0.0)
        for layer in range(soil_layer_height_m.size):
            layer_bottom_m += soil_layer_height_m[layer]
            if wetting_front_depth_m <= layer_bottom_m:
                front_layer = layer
                break
        # Drainable porosity: the pore space between saturation and field capacity
        # of that layer, the water that drains under gravity (specific yield), at
        # least the minimum drainable share of the pore space (as in
        # get_field_capacity_saturation).
        delta_theta_drain: np.float32 = (
            max(
                ws[front_layer] - wfc[front_layer],
                MIN_DRAINABLE_SATURATION * (ws[front_layer] - wres[front_layer]),
            )
            / soil_layer_height_m[front_layer]
        )
        # Drainage recession depth over 1 hour (3600 seconds), at the conductivity
        # of the layer that holds the front
        q_drain: np.float32 = (
            saturated_hydraulic_conductivity_m_per_s[front_layer]
            * cos_alpha
            * np.float32(3600.0)
        )
        delta_L: np.float32 = q_drain / delta_theta_drain
        decayed_depth: np.float32 = max(
            np.float32(0.0), wetting_front_depth_m - delta_L
        )

        # Cap decayed depth by the water actually present in the soil column
        # to prevent piston flow mass inversion when drainage empties layers.
        # The wetted zone behind the front is near saturation, so the front can
        # be no deeper than the saturated-equivalent depth of the water above it,
        # accumulated from the top down to the first layer that is not full.
        max_depth_from_water: np.float32 = np.float32(0.0)
        for layer in range(soil_layer_height_m.size):
            pore_space: np.float32 = ws[layer] - wres[layer]
            if pore_space <= np.float32(0.0):
                break
            fill: np.float32 = min(
                np.float32(1.0),
                max(np.float32(0.0), (w[layer] - wres[layer]) / pore_space),
            )
            max_depth_from_water += fill * soil_layer_height_m[layer]
            if fill < np.float32(0.999) or max_depth_from_water >= decayed_depth:
                break
        wetting_front_depth_m = min(decayed_depth, max_depth_from_water)

        if wetting_front_depth_m > np.float32(1e-4):
            (
                green_ampt_active_layer_idx,
                wetting_front_suction_head_m,
                wetting_front_moisture_deficit,
            ) = get_green_ampt_params(
                wetting_front_depth_m,
                soil_layer_height_m,
                w,
                ws,
                wres,
                bubbling_pressure_m_positive,
                lambda_pore_size_distribution,
            )
        else:
            wetting_front_depth_m = np.float32(0.0)

    return (
        wetting_front_depth_m,
        wetting_front_suction_head_m,
        wetting_front_moisture_deficit,
        green_ampt_active_layer_idx,
    )


@njit(cache=NUMBA_CACHE, inline="always")
def get_wetted_zone_conductivity_m_per_s(
    wetting_front_depth_m: np.float32,
    soil_layer_height_m: ArrayFloat32,
    saturated_hydraulic_conductivity_m_per_s: ArrayFloat32,
    surface_crust_factor: np.float32,
) -> np.float32:
    """Conductivity of the wetted zone above the wetting front (m/s).

    The layers behind the front conduct in series, so the zone conducts at the
    depth-weighted harmonic mean of their conductivities (Bouwer, 1969; Childs and
    Bybordi, 1969), each at the fraction of the saturated conductivity that a soil
    wetted from above reaches (WETTED_ZONE_CONDUCTIVITY_FRACTION, trapped air); the
    surface layer has the crust factor. Without a front it is that of the surface layer.

    Args:
        wetting_front_depth_m: Depth of the wetting front (m).
        soil_layer_height_m: Thickness per layer (m).
        saturated_hydraulic_conductivity_m_per_s: Saturated conductivity per layer (m/s).
        surface_crust_factor: Factor on the conductivity of the surface layer (-).

    Returns:
        Conductivity of the wetted zone (m/s).
    """
    surface_conductivity: np.float32 = (
        WETTED_ZONE_CONDUCTIVITY_FRACTION
        * saturated_hydraulic_conductivity_m_per_s[0]
        * surface_crust_factor
    )
    if wetting_front_depth_m <= np.float32(0.0):
        return surface_conductivity
    resistance_s: np.float32 = np.float32(0.0)
    remaining_m: np.float32 = wetting_front_depth_m
    for layer_idx in range(soil_layer_height_m.size):
        if remaining_m <= np.float32(0.0):
            break
        thickness_m: np.float32 = min(soil_layer_height_m[layer_idx], remaining_m)
        conductivity: np.float32 = (
            surface_conductivity
            if layer_idx == 0
            else WETTED_ZONE_CONDUCTIVITY_FRACTION
            * saturated_hydraulic_conductivity_m_per_s[layer_idx]
        )
        resistance_s += thickness_m / conductivity
        remaining_m -= thickness_m
    return (wetting_front_depth_m - remaining_m) / resistance_s


@njit(cache=NUMBA_CACHE, inline="always")
def infiltration(
    seed: np.int64,
    ws: ArrayFloat32,
    wres: ArrayFloat32,
    wfc: ArrayFloat32,
    saturated_hydraulic_conductivity_m_per_s: ArrayFloat32,
    substrate_conductivity_m_per_s: np.float32,
    land_use_type: np.int32,
    w: ArrayFloat32,
    topwater_m: np.float32,
    wetting_front_depth_m: np.float32,
    wetting_front_suction_head_m: np.float32,
    wetting_front_moisture_deficit: np.float32,
    green_ampt_active_layer_idx: int | np.integer,
    variable_runoff_shape_beta: np.float32,
    bubbling_pressure_m_positive: ArrayFloat32,
    soil_layer_height_m: ArrayFloat32,
    lambda_pore_size_distribution: ArrayFloat32,
    soil_enthalpy_J_per_m2: ArrayFloat32,
    solid_heat_capacity_J_per_m2_K: ArrayFloat32,
    rain_temperature_C: np.float32,
    new_surface_water_input_m: np.float32,
    rainfall_lookup_table: TwoDArrayFloat32,
    dunne_effective_saturation: np.float32,
    surface_crust_factor: np.float32,
    macropore_infiltration_capacity_m_per_s: np.float32,
    karst_bypass_fraction: np.float32,
    macropore_contact_time_s: ArrayFloat32,
    macropore_storage_m: ArrayFloat32,
    macropore_capacity_m: np.float32,
    structural_depth_m: np.float32,
    structure_reaches_regolith: bool,
    distribute_rainfall_lognormally: bool = True,
    slope_m_per_m: np.float32 = np.float32(0.0),
    field_drain_depth_m: np.float32 = np.float32(0.0),
) -> tuple[
    np.float32,
    np.float32,
    np.float32,
    np.float32,
    np.float32,
    np.float32,
    np.float32,
    int | np.integer,
    np.float32,
    np.float32,
]:
    """Simulates vertical transport of water in the soil for a single cell.

    Uses the Green-Ampt infiltration capacity, solved for each substep from the exact
    implicit relation, combined with a generalized Pareto distribution of the
    infiltration capacity within the cell (calculate_spatial_infiltration_excess) and
    depression storage spillover runoff.

    The function uses `wetting_front_suction_head_m` which is a state variable
    tracking the matric suction at the sharp wetting front. This should be
    initialized at the beginning of an infiltration event based on the soil
    moisture deficit.

    Args:
        seed: A seed for random number generation.
        ws: Saturated soil water content in each layer for the cell in meters, shape (N_SOIL_LAYERS,).
        wres: Residual soil water content in each layer for the cell in meters, shape (N_SOIL_LAYERS,).
        wfc: Soil water content at field capacity in each layer for the cell in meters, shape (N_SOIL_LAYERS,).
        saturated_hydraulic_conductivity_m_per_s: Saturated hydraulic conductivity in each layer for the cell in m/s, shape (N_SOIL_LAYERS,).
        substrate_conductivity_m_per_s: Conductivity of the substrate below the soil column, limiting recharge (m/s).
        land_use_type: Land use type for the cell.
        w: Soil water content in each layer for the cell in meters, shape (N_SOIL_LAYERS,), modified in place.
        topwater_m: Topwater for the cell in meters, modified in place.
        wetting_front_depth_m: Depth of the wetting front in meters.
        wetting_front_suction_head_m: Suction head at the wetting front in meters.
        wetting_front_moisture_deficit: Moisture deficit at the wetting front [-].
        green_ampt_active_layer_idx: The index of the active soil layer for Green-Ampt.
        variable_runoff_shape_beta: Shape parameter beta of the infiltration
            capacity distribution (see calculate_spatial_infiltration_excess).
        bubbling_pressure_m_positive: Bubbling pressure for each soil layer [m], shape (N_SOIL_LAYERS,).
        soil_layer_height_m: Height of each soil layer [m], shape (N_SOIL_LAYERS,).
        lambda_pore_size_distribution: Brooks-Corey pore size distribution index lambda for each soil layer, shape (N_SOIL_LAYERS,).
        soil_enthalpy_J_per_m2: Soil enthalpy per layer relative to 0°C liquid water (J/m2), shape (N_SOIL_LAYERS,).
        solid_heat_capacity_J_per_m2_K: Areal heat capacity of the solid soil fraction per layer (J/m2/K), shape (N_SOIL_LAYERS,).
        rain_temperature_C: Temperature of liquid water entering the soil surface (C).
        new_surface_water_input_m: Newly arriving liquid water reaching the surface
            during this timestep from rain, melt, or irrigation (m).
        rainfall_lookup_table: Precomputed lognormal weights lookup table of shape (table_size, 6).
        distribute_rainfall_lognormally: Whether to distribute rainfall across substeps using a log-normal distribution to simulate temporal variability. If False, rainfall is distributed evenly.
        slope_m_per_m: Hillslope slope for modulating depression storage capacity (m/m).
        field_drain_depth_m: Depth of the field drains (m); 0 where the land is not
            drained.
        dunne_effective_saturation: Filling of the hillslope store with perched water
            (-, 0 at field capacity, 1 at saturation), which sets the saturated area.
        surface_crust_factor: Factor on the saturated conductivity of the surface layer
            for crusting by raindrop impact (1 = no crust).
        macropore_infiltration_capacity_m_per_s: Macropore conductivity (m/s): rate of
            entry (times surface_crust_factor) and of drainage down the channels;
            0 = no macropore flow.
        macropore_storage_m: Water held in the macropores, shape (1,) (m); updated in
            place.
        macropore_capacity_m: Volume of the macropores per unit area (m).
        macropore_contact_time_s: Time since the macropores started to hold water,
            shape (1,) (s), for the Philip wall uptake; updated in place.
        structural_depth_m: e-folding depth of the soil structure (m), for the
            macroporosity, wall area and macropore flow with depth.
        structure_reaches_regolith: True where the macropores reach into the layer
            below the soil (unconsolidated sediment), False over weathered rock.
        karst_bypass_fraction: Share of the water entering the macropores that goes
            through karst fissures to groundwater (-, 0 to 1).

    Returns:
        A tuple containing:
            - topwater_m: Updated topwater in meters.
            - direct_runoff: Direct runoff from the cell in meters.
            - groundwater_recharge: Recharge to groundwater from the soil column (m/timestep).
            - infiltration: Infiltration into the soil for the cell in meters.
            - wetting_front_depth_m: Updated wetting front depth in meters.
            - wetting_front_suction_head_m: Updated wetting front suction head in meters.
            - wetting_front_moisture_deficit: Updated wetting front moisture deficit [-].
            - green_ampt_active_layer_idx: Updated active soil layer index.
            - soil_enthalpy_top_layer_J_per_m2: Updated top-layer soil enthalpy (J/m2).
            - karst_bypass_recharge_m: Part of the recharge that bypassed the soil through
              karst fissures (m/timestep); included in groundwater_recharge.
    """
    no_infiltration_land_use: bool = land_use_type == OPEN_WATER
    no_topwater_available: bool = bool(topwater_m <= np.float32(0.0))
    # water held in the macropores from an earlier step keeps soaking in
    macropores_hold_water: bool = bool(macropore_storage_m[0] > np.float32(0.0))

    if no_infiltration_land_use or (
        no_topwater_available and not macropores_hold_water
    ):
        macropore_contact_time_s[0] = np.float32(0.0)

    # Early return avoids expensive Green-Ampt substeps when infiltration is impossible:
    # Open water does not allow infiltration, and if there is no topwater, there is no water to infiltrate.
    if no_infiltration_land_use:
        direct_runoff: np.float32 = max(np.float32(0.0), topwater_m)
        return (
            np.float32(0.0),  # topwater_m
            direct_runoff,  # direct_runoff
            np.float32(0.0),  # groundwater_recharge
            np.float32(0.0),  # infiltration
            np.float32(0.0),  # wetting_front_depth_m
            np.float32(0.0),  # wetting_front_suction_head_m
            np.float32(0.0),  # wetting_front_moisture_deficit
            -1,
            soil_enthalpy_J_per_m2[0],
            np.float32(0.0),
        )

    if no_topwater_available and not macropores_hold_water:
        (
            wetting_front_depth_m,
            wetting_front_suction_head_m,
            wetting_front_moisture_deficit,
            green_ampt_active_layer_idx,
        ) = recede_wetting_front(
            wetting_front_depth_m,
            slope_m_per_m,
            ws,
            wres,
            wfc,
            w,
            soil_layer_height_m,
            saturated_hydraulic_conductivity_m_per_s,
            bubbling_pressure_m_positive,
            lambda_pore_size_distribution,
        )

        return (
            np.float32(0.0),  # topwater_m
            np.float32(0.0),  # direct_runoff
            np.float32(0.0),  # groundwater_recharge
            np.float32(0.0),  # infiltration
            wetting_front_depth_m,
            wetting_front_suction_head_m,
            wetting_front_moisture_deficit,
            green_ampt_active_layer_idx,
            soil_enthalpy_J_per_m2[0],
            np.float32(0.0),
        )

    # Initialize accumulators for the timestep
    total_infiltration_amount: np.float32 = np.float32(0.0)
    groundwater_recharge_m: np.float32 = np.float32(0.0)
    karst_bypass_recharge_m: np.float32 = np.float32(0.0)
    impervious_direct_runoff_m: np.float32 = np.float32(0.0)
    total_direct_runoff: np.float32 = np.float32(0.0)

    # Clamp newly arriving water between 0 and total surface water (e.g. after open-water evaporation).
    # Any excess of topwater_m represents pre-existing depression storage from previous timesteps.
    new_surface_water_input_m = min(
        topwater_m, max(np.float32(0.0), new_surface_water_input_m)
    )
    current_topwater_m: np.float32 = topwater_m - new_surface_water_input_m

    n_substeps: int = 6
    substep_time_s: np.float32 = np.float32(3600.0) / np.float32(n_substeps)

    # If starting with a new wetting front, calculate initial parameters
    if wetting_front_depth_m == np.float32(0.0):
        (
            green_ampt_active_layer_idx,
            wetting_front_suction_head_m,
            wetting_front_moisture_deficit,
        ) = get_green_ampt_params(
            wetting_front_depth_m,
            soil_layer_height_m,
            w,
            ws,
            wres,
            bubbling_pressure_m_positive,
            lambda_pore_size_distribution,
        )

    # Calculate depth limit for current layer
    current_layer_depth_limit = np.float32(0.0)

    # Ensure active_layer_idx is within bounds
    green_ampt_active_layer_idx = max(
        0, min(green_ampt_active_layer_idx, len(soil_layer_height_m) - 1)
    )

    for i in range(green_ampt_active_layer_idx + 1):
        current_layer_depth_limit += soil_layer_height_m[i]

    # Total soil depth is invariant during infiltration; computing it here hoists the sum out of the substep loop.
    total_soil_depth: np.float32 = np.sum(soil_layer_height_m)

    # Steeper slopes hold less puddle storage before spilling over.
    # Sealed surfaces have lower storage (0.4 - 1.5 mm) than natural ground (0.8 - 2.5 mm).
    if land_use_type == PADDY_IRRIGATED:
        ponding_allowance: np.float32 = np.float32(0.05)
        depression_storage_m: np.float32 = ponding_allowance
        runoff_shape_parameter: np.float32 = np.float32(1.0)
    elif land_use_type == SEALED:
        ponding_allowance = np.float32(0.0)
        depression_storage_m = max(
            np.float32(0.0004),
            np.float32(0.0015) / (np.float32(1.0) + np.float32(10.0) * slope_m_per_m),
        )
        runoff_shape_parameter = max(
            np.float32(0.4),
            np.float32(1.0) / (np.float32(1.0) + variable_runoff_shape_beta),
        )
    else:
        ponding_allowance = np.float32(0.0)
        depression_storage_m = max(
            np.float32(0.0008),
            np.float32(0.0025) / (np.float32(1.0) + np.float32(10.0) * slope_m_per_m),
        )
        runoff_shape_parameter = max(
            np.float32(0.4),
            np.float32(1.0) / (np.float32(1.0) + variable_runoff_shape_beta),
        )

    # Saturated area (Dunne saturation excess): rain on land that is saturated to the
    # surface cannot enter the soil and runs off. The caller supplies the filling of
    # the hillslope store, the same store that gives the interflow.
    s_soil_effective: np.float32 = min(
        max(dunne_effective_saturation, np.float32(0.0)), np.float32(1.0)
    )

    if land_use_type in (SEALED, PADDY_IRRIGATED, OPEN_WATER):
        saturated_area_fraction: np.float32 = np.float32(0.0)
    else:
        saturated_area_fraction = calculate_hillslope_saturated_area_fraction(
            effective_soil_saturation=s_soil_effective,
        )
    unsaturated_area_fraction: np.float32 = np.float32(1.0) - saturated_area_fraction

    # rainfall is given per 1 hour, but in reality it is more likely to come in bursts. This
    # can lead to uneven infiltration and more runoff. To simulate this, we use a pre-generated lookup table of
    # log-normally distributed rainfall patterns across the 6 substeps. We use the seed to select a random row from the table,
    # which gives us a unique but deterministic rainfall distribution for this cell and timestep.
    # The total rainfall across the substeps is normalized to match the input rainfall for the timestep,
    # so we are not changing the total amount of water, just how it is distributed within the hour.
    idx: np.uint64 = splitmix64(np.uint64(seed))
    if distribute_rainfall_lognormally:
        rainfall_lookup_table_row: ArrayFloat32 = rainfall_lookup_table[idx & MASK]
    else:
        rainfall_lookup_table_row: ArrayFloat32 = np.full(
            n_substeps, 1.0 / n_substeps, dtype=np.float32
        )
    # Refilled every substep; on the stack, as a heap array here would be allocated and
    # freed for every land unit and hour inside the parallel cell loop.
    permeable_fractions: ArrayFloat32 = stack_empty(N_SOIL_LAYERS, np.float32)
    for substep_i in range(n_substeps):
        # Calculate the amount of water available for infiltration in this substep based on the rainfall distribution.
        rainfall_ratio_substep: np.float32 = rainfall_lookup_table_row[substep_i]
        water_input_substep_m: np.float32 = (
            new_surface_water_input_m * rainfall_ratio_substep
        )
        if land_use_type == SEALED:
            # Rain on the paved part of sealed land (roofs, roads) drains directly.
            sealed_impervious_step: np.float32 = water_input_substep_m * np.float32(
                SEALED_PAVED_FRACTION
            )
            impervious_direct_runoff_m += sealed_impervious_step
            rain_step: np.float32 = water_input_substep_m - sealed_impervious_step
        else:
            rain_step = water_input_substep_m

        # Partition incoming rain into Dunne saturation-excess on saturated riparian areas
        # and precipitation falling on the unsaturated hillslope area.
        # On the saturated area rain ponds (the soil below can still drain).
        step_sat_excess: np.float32 = rain_step * saturated_area_fraction
        p_unsat: np.float32 = rain_step * unsaturated_area_fraction

        # Add enthalpy from newly reaching rain/irrigation to the top-soil control volume.
        # This water enters at rain_temperature_C and equilibrates with the top layer.
        soil_enthalpy_J_per_m2[0] = apply_rain_heat_advection(
            soil_enthalpy_top_layer_J_per_m2=soil_enthalpy_J_per_m2[0],
            liquid_water_input_m=water_input_substep_m,
            rain_temperature_C=max(rain_temperature_C, np.float32(0.0)),
        )

        for layer_idx in range(len(w)):
            if soil_enthalpy_J_per_m2[layer_idx] >= np.float32(0.0):
                # unfrozen: without ice the layer is fully permeable (the expressions
                # below give exactly 1), so skip them
                permeable_fractions[layer_idx] = np.float32(1.0)
                continue
            topw = water_input_substep_m if layer_idx == 0 else np.float32(0.0)
            _, frozen_frac = get_temperature_and_frozen_fraction_from_enthalpy_scalar(
                enthalpy_J_per_m2=soil_enthalpy_J_per_m2[layer_idx],
                solid_heat_capacity_J_per_m2_K=solid_heat_capacity_J_per_m2_K[
                    layer_idx
                ],
                water_content_m=w[layer_idx],
                topwater_m=topw,
            )
            ice_m: np.float32 = min(
                max(frozen_frac, np.float32(0.0)), np.float32(1.0)
            ) * (w[layer_idx] + topw)
            permeable_fractions[layer_idx] = get_frozen_soil_permeable_fraction(
                ice_m, ws[layer_idx]
            )

        # Effective permeable fraction across the active wetting front layers:
        # governed by the most restrictive (most ice-filled) layer.
        transmission_permeable_fraction: np.float32 = np.float32(1.0)
        for layer_idx in range(green_ampt_active_layer_idx + 1):
            transmission_permeable_fraction = min(
                transmission_permeable_fraction, permeable_fractions[layer_idx]
            )

        # Check if the wetting front has moved into a new layer
        # and if so, update Green-Ampt parameters. Otherwise, keep existing parameters.
        # note that this assumes that the suction remains stable
        # as long as the front is within the same layer.
        if green_ampt_active_layer_idx < len(
            soil_layer_height_m
        ) - 1 and wetting_front_depth_m >= current_layer_depth_limit - np.float32(1e-4):
            (
                green_ampt_active_layer_idx,
                wetting_front_suction_head_m,
                wetting_front_moisture_deficit,
            ) = get_green_ampt_params(
                wetting_front_depth_m,
                soil_layer_height_m,
                w,
                ws,
                wres,
                bubbling_pressure_m_positive,
                lambda_pore_size_distribution,
            )
            # Update the depth limit for the new layer
            current_layer_depth_limit = np.float32(0.0)
            for i in range(green_ampt_active_layer_idx + 1):
                current_layer_depth_limit += soil_layer_height_m[i]
        # conductivity of the wetted zone: the layers above the front in series
        wetted_zone_conductivity_m_per_s: np.float32 = (
            get_wetted_zone_conductivity_m_per_s(
                wetting_front_depth_m,
                soil_layer_height_m,
                saturated_hydraulic_conductivity_m_per_s,
                surface_crust_factor,
            )
        )

        # Calculate current cumulative infiltration implied by the wetting front depth
        current_cumulative_infiltration: np.float32 = (
            wetting_front_depth_m * wetting_front_moisture_deficit
        )

        # Infiltration capacity over this substep, solved from the exact Green-Ampt
        # relation starting at the current cumulative infiltration
        infiltration_capacity_m_step: np.float32 = (
            calculate_green_ampt_infiltration_increment(
                current_cumulative_infiltration,
                wetted_zone_conductivity_m_per_s,
                wetting_front_suction_head_m,
                wetting_front_moisture_deficit,
                substep_time_s,
            )
        )
        infiltration_capacity_m_step *= transmission_permeable_fraction

        # Available infiltration capacity on the unsaturated portion of the cell
        f_unsat_step: np.float32 = (
            infiltration_capacity_m_step * unsaturated_area_fraction
        )

        # Determine how deep we can infiltrate:
        # Water cannot penetrate into or past a frozen soil layer (frost table).
        # We find the first layer with available space, bounded by the frost table.
        end_layer_idx = min(len(w), green_ampt_active_layer_idx + 1)
        for i in range(green_ampt_active_layer_idx, len(w)):
            if permeable_fractions[i] < np.float32(0.1):
                # Ice fills (nearly) all pores of layer i (frost table); stop search
                end_layer_idx = i
                break
            if ws[i] - w[i] > np.float32(1e-4):
                end_layer_idx = i + 1
                break
            end_layer_idx = i + 1

        # Calculate available space up to the target layer: the air-filled pore space, also in
        # layers that hold some ice
        space_available: np.float32 = np.float32(0.0)
        for i in range(end_layer_idx):
            space_available += max(np.float32(0.0), ws[i] - w[i])

        # Bound the wetting front depth so it cannot advance past the impermeable frost table
        frost_depth_limit: np.float32 = np.float32(0.0)
        for i in range(len(w)):
            if permeable_fractions[i] < np.float32(0.1):
                break
            frost_depth_limit += soil_layer_height_m[i]
        wetting_front_depth_m = min(wetting_front_depth_m, frost_depth_limit)

        wetting_front_at_bottom: bool = bool(
            wetting_front_depth_m >= total_soil_depth - np.float32(1e-4)
        )

        # Infiltrate rain falling on the unsaturated fraction
        if variable_runoff_shape_beta > np.float32(0.0):
            pot_infil_rain, step_horton_excess = calculate_spatial_infiltration_excess(
                infiltration_capacity_mean=f_unsat_step,
                available_water=p_unsat,
                shape_parameter_beta=variable_runoff_shape_beta,
            )
        else:
            pot_infil_rain = min(p_unsat, f_unsat_step)
            step_horton_excess = p_unsat - pot_infil_rain

        infil_from_rain: np.float32 = min(pot_infil_rain, space_available)
        step_horton_excess += pot_infil_rain - infil_from_rain

        # Pre-existing ponded surface water can infiltrate if unsaturated soil has spare infiltration capacity
        # or can transmit through saturated surface soil via gravity into lower unsaturated layers.
        saturated_transmission_step: np.float32 = (
            wetted_zone_conductivity_m_per_s
            * substep_time_s
            * transmission_permeable_fraction
        )
        spare_capacity: np.float32 = max(
            np.float32(0.0), f_unsat_step - infil_from_rain
        )
        puddle_space: np.float32 = max(
            np.float32(0.0), space_available - infil_from_rain
        )
        available_infil_capacity: np.float32 = max(
            spare_capacity,
            saturated_transmission_step
            if puddle_space > np.float32(0.0)
            else np.float32(0.0),
        )
        puddle_infil: np.float32 = min(
            current_topwater_m, min(available_infil_capacity, puddle_space)
        )
        current_topwater_m -= puddle_infil
        step_infiltration: np.float32 = infil_from_rain + puddle_infil

        # Saturation excess from soil moisture and infiltration excess add to the surface
        # pool, from which they can still infiltrate later or spill over as runoff.
        current_topwater_m += step_sat_excess + step_horton_excess

        # When the wetting front has reached the bottom of the soil column, the saturated
        # profile can transmit steady vertical drainage to groundwater. The maximum drainage
        # rate is governed by the minimum transmission capacity of the soil column and the
        # aquifer, scaled by the permeable (not ice-blocked) fraction.
        # Drainage is drawn from ponded surface water, which passes through to recharge.
        # Any surface water that cannot drain or infiltrate remains on the surface and contributes
        # to surface runoff.
        if wetting_front_at_bottom:
            drainage_ksat_m_per_s: np.float32 = (
                min(
                    wetted_zone_conductivity_m_per_s,
                    substrate_conductivity_m_per_s,
                )
                * transmission_permeable_fraction
            )
            recharge_capacity_m_step: np.float32 = (
                drainage_ksat_m_per_s * substep_time_s
            )
            step_groundwater_recharge_m: np.float32 = min(
                current_topwater_m, recharge_capacity_m_step
            )
            groundwater_recharge_m += step_groundwater_recharge_m
            current_topwater_m = max(
                np.float32(0.0), current_topwater_m - step_groundwater_recharge_m
            )

        total_infiltration_amount += step_infiltration

        # Update wetting front depth bounded by frost table
        # L_new = L_old + Infiltration / DeltaTheta
        if step_infiltration > np.float32(
            0.0
        ) and wetting_front_moisture_deficit > np.float32(1e-6):
            wetting_front_depth_m += step_infiltration / wetting_front_moisture_deficit
            wetting_front_depth_m = min(wetting_front_depth_m, frost_depth_limit)

        # Update soil layers sequentially from top to bottom
        remaining_infiltration: np.float32 = step_infiltration
        for i in range(end_layer_idx):
            if remaining_infiltration <= np.float32(1e-9):
                break

            space_in_layer: np.float32 = max(np.float32(0.0), ws[i] - w[i])
            infiltration_to_layer: np.float32 = min(
                remaining_infiltration, space_in_layer
            )

            w[i] += infiltration_to_layer
            # Ensure we don't exceed saturation due to float errors
            w[i] = min(w[i], ws[i])

            remaining_infiltration -= infiltration_to_layer

        # Macropore infiltration (Beven and Germann, 1982), after the matrix
        # infiltration so both use the space actually left. Ponded water on the
        # unsaturated area enters the macropores; on karst a share goes on into the
        # rock (Williams, 2008), the rest is stored while there is room. Stored water
        # soaks through the macropore walls into the layers above the frost table and
        # drains down the channels into the layers where they end.
        has_macropores: bool = bool(
            macropore_infiltration_capacity_m_per_s > np.float32(0.0)
            and land_use_type != PADDY_IRRIGATED
            and land_use_type != OPEN_WATER
        )
        if has_macropores and current_topwater_m > np.float32(0.0):
            into_macropores_m: np.float32 = min(
                current_topwater_m,
                macropore_infiltration_capacity_m_per_s
                * surface_crust_factor
                * substep_time_s
                * transmission_permeable_fraction
                * unsaturated_area_fraction,
            )
            # full macropores take no water, so also pass none to the karst
            room_m: np.float32 = max(
                macropore_capacity_m - macropore_storage_m[0], np.float32(0.0)
            )
            if karst_bypass_fraction < np.float32(1.0):
                into_macropores_m = min(
                    into_macropores_m,
                    room_m / (np.float32(1.0) - karst_bypass_fraction),
                )
            karst_bypass_m: np.float32 = into_macropores_m * karst_bypass_fraction
            stored_m: np.float32 = min(into_macropores_m - karst_bypass_m, room_m)
            # ponded water's heat is in the top layer: the bypass leaves at its
            # temperature, as runoff does
            if karst_bypass_m > np.float32(0.0):
                (
                    bypass_water_temperature_C,
                    _,
                ) = get_temperature_and_frozen_fraction_from_enthalpy_scalar(
                    enthalpy_J_per_m2=soil_enthalpy_J_per_m2[0],
                    solid_heat_capacity_J_per_m2_K=solid_heat_capacity_J_per_m2_K[0],
                    water_content_m=w[0],
                    topwater_m=current_topwater_m,
                )
                soil_enthalpy_J_per_m2[0] -= (
                    karst_bypass_m
                    * VOLUMETRIC_HEAT_CAPACITY_WATER_J_PER_M3_K
                    * max(bypass_water_temperature_C, np.float32(0.0))
                )
            current_topwater_m -= karst_bypass_m + stored_m
            total_infiltration_amount += stored_m
            groundwater_recharge_m += karst_bypass_m
            karst_bypass_recharge_m += karst_bypass_m
            macropore_storage_m[0] += stored_m
        if macropore_storage_m[0] > np.float32(0.0):
            macropore_water_m: np.float32 = macropore_storage_m[0]
            # Macropores end at the frost table (first layer with its pores filled with ice).
            n_unfrozen_layers: int = len(w)
            for layer_idx in range(len(w)):
                if permeable_fractions[layer_idx] < np.float32(0.1):
                    n_unfrozen_layers = layer_idx
                    break
            # Field drains. A share exp(-drain depth / d) of the channels reaches the
            # drains. The drains only carry water when the soil around them is wetter
            # than field capacity. drain_layer_free_water_fraction is how full the
            # pores above field capacity are in the layer with the drains (0-1). That
            # fraction of the channels reaching the drains empties into them; this
            # water leaves the field as direct runoff.
            drain_layer_free_water_fraction: np.float32 = np.float32(0.0)
            if field_drain_depth_m > np.float32(0.0):
                drain_layer_top_m: np.float32 = np.float32(0.0)
                for drain_layer in range(len(w)):
                    if (
                        drain_layer_top_m + soil_layer_height_m[drain_layer]
                        >= field_drain_depth_m
                    ):
                        free_capacity_m: np.float32 = ws[drain_layer] - wfc[drain_layer]
                        if free_capacity_m > np.float32(0.0):
                            drain_layer_free_water_fraction = min(
                                max(
                                    (w[drain_layer] - wfc[drain_layer])
                                    / free_capacity_m,
                                    np.float32(0.0),
                                ),
                                np.float32(1.0),
                            )
                        break
                    drain_layer_top_m += soil_layer_height_m[drain_layer]
                to_drains_m: np.float32 = min(
                    macropore_water_m,
                    macropore_infiltration_capacity_m_per_s
                    * substep_time_s
                    * np.exp(-field_drain_depth_m / structural_depth_m)
                    * drain_layer_free_water_fraction,
                )
                macropore_water_m -= to_drains_m
                total_direct_runoff += to_drains_m
            remaining_macropore_m: np.float32 = macropore_water_m
            # stored macropore water's heat is in the top layer: it moves down at the
            # temperature of that layer
            (
                macropore_water_temperature_C,
                _,
            ) = get_temperature_and_frozen_fraction_from_enthalpy_scalar(
                enthalpy_J_per_m2=soil_enthalpy_J_per_m2[0],
                solid_heat_capacity_J_per_m2_K=solid_heat_capacity_J_per_m2_K[0],
                water_content_m=w[0],
                topwater_m=current_topwater_m,
            )
            macropore_heat_J_per_m3: np.float32 = (
                VOLUMETRIC_HEAT_CAPACITY_WATER_J_PER_M3_K
                * max(macropore_water_temperature_C, np.float32(0.0))
            )
            # deepest layer the channels reach: above the frost table, and over
            # weathered rock the base of the soil
            deepest_end_layer: int = n_unfrozen_layers - 1
            if (
                deepest_end_layer == REGOLITH_LAYER_INDEX
                and not structure_reaches_regolith
            ):
                deepest_end_layer = REGOLITH_LAYER_INDEX - 1
            # water that cannot reach deeper layers (structure thins out with depth)
            # goes to the surface layer
            held_above_m: np.float32 = np.float32(0.0)
            layer_top_depth_m: np.float32 = np.float32(0.0)
            for fill_idx in range(n_unfrozen_layers):
                # Layers 1, 2, ... down to the frost table, then the surface layer.
                layer_idx: int = fill_idx + 1 if fill_idx < n_unfrozen_layers - 1 else 0
                if layer_idx == 0:
                    remaining_macropore_m += held_above_m
                    held_above_m = np.float32(0.0)
                else:
                    layer_top_depth_m += soil_layer_height_m[layer_idx - 1]
                    reaching_m: np.float32 = macropore_water_m * np.exp(
                        -layer_top_depth_m / structural_depth_m
                    )
                    if remaining_macropore_m > reaching_m:
                        held_above_m += remaining_macropore_m - reaching_m
                        remaining_macropore_m = reaching_m
                if remaining_macropore_m <= np.float32(1e-9):
                    if layer_idx == 0 or held_above_m <= np.float32(1e-9):
                        break
                    continue
                # wall uptake: horizontal absorption S sqrt(t) per unit wall area,
                # S = sqrt(2 Ks psi_f dtheta) (Philip, 1957)
                layer_top_m: np.float32 = (
                    np.float32(0.0) if layer_idx == 0 else layer_top_depth_m
                )
                wall_area_per_ground_area: np.float32 = (
                    get_macropore_wall_area_per_ground_area(
                        layer_top_m,
                        soil_layer_height_m[layer_idx],
                        structural_depth_m,
                    )
                )
                # over weathered rock the macropores end at the base of the soil
                if layer_idx == REGOLITH_LAYER_INDEX and not structure_reaches_regolith:
                    wall_area_per_ground_area = np.float32(0.0)
                free_space_m: np.float32 = max(
                    np.float32(0.0), ws[layer_idx] - w[layer_idx]
                )
                # layer heights and pore space are positive (checked when the soil
                # properties are set)
                layer_deficit: np.float32 = (
                    free_space_m / soil_layer_height_m[layer_idx]
                )
                layer_effective_saturation: np.float32 = min(
                    max(
                        (w[layer_idx] - wres[layer_idx])
                        / (ws[layer_idx] - wres[layer_idx]),
                        np.float32(0.0),
                    ),
                    np.float32(1.0),
                )
                wall_suction_m: np.float32 = calculate_effective_wetting_front_suction(
                    bubbling_pressure_m_positive[layer_idx],
                    lambda_pore_size_distribution[layer_idx],
                    layer_effective_saturation,
                )
                # The sorptivity uses the conductivity that a soil wetted from above
                # reaches (WETTED_ZONE_CONDUCTIVITY_FRACTION), as the Green-Ampt
                # infiltration of the matrix does.
                sorptivity_m_per_sqrt_s: np.float32 = np.sqrt(
                    np.float32(2.0)
                    * WETTED_ZONE_CONDUCTIVITY_FRACTION
                    * saturated_hydraulic_conductivity_m_per_s[layer_idx]
                    * wall_suction_m
                    * layer_deficit
                )
                # S sqrt(t) counted from when the macropores started to hold water,
                # so it does not restart every substep
                uptake_capacity_m: np.float32 = (
                    wall_area_per_ground_area
                    * sorptivity_m_per_sqrt_s
                    * (
                        np.sqrt(macropore_contact_time_s[0] + substep_time_s)
                        - np.sqrt(macropore_contact_time_s[0])
                    )
                )
                # Gravity drainage down the channels (as in MACRO; Jarvis et al., 2007).
                # A share exp(-z / d) of the channels reaches depth z, so a layer from
                # z_top to z_bottom holds the ends of exp(-z_top / d) - exp(-z_bottom / d)
                # of them. The deepest layer reached also takes the channels that would
                # go deeper. The surface layer gets none: the channels start below it.
                fraction_of_channels_ending_here: np.float32 = np.float32(0.0)
                if 0 < layer_idx <= deepest_end_layer:
                    fraction_of_channels_ending_here = np.exp(
                        -layer_top_m / structural_depth_m
                    )
                    if layer_idx < deepest_end_layer:
                        fraction_of_channels_ending_here -= np.exp(
                            -(layer_top_m + soil_layer_height_m[layer_idx])
                            / structural_depth_m
                        )
                    # Field drains: no channel continues below the drains. The layer
                    # with the drains (or the deepest layer reached, if higher) takes
                    # the channels ending above the drains, plus the channels reaching
                    # the drains that do not empty into them
                    # (1 - drain_layer_free_water_fraction).
                    if field_drain_depth_m > np.float32(0.0):
                        if layer_top_m >= field_drain_depth_m:
                            fraction_of_channels_ending_here = np.float32(0.0)
                        elif (
                            layer_idx == deepest_end_layer
                            or layer_top_m + soil_layer_height_m[layer_idx]
                            > field_drain_depth_m
                        ):
                            fraction_of_channels_ending_here = np.exp(
                                -layer_top_m / structural_depth_m
                            ) - drain_layer_free_water_fraction * np.exp(
                                -field_drain_depth_m / structural_depth_m
                            )
                channel_end_drainage_m: np.float32 = (
                    min(
                        macropore_water_m,
                        macropore_infiltration_capacity_m_per_s * substep_time_s,
                    )
                    * fraction_of_channels_ending_here
                    * permeable_fractions[layer_idx]
                )
                to_layer_m: np.float32 = min(
                    remaining_macropore_m,
                    free_space_m,
                    uptake_capacity_m + channel_end_drainage_m,
                )
                w[layer_idx] += to_layer_m
                remaining_macropore_m -= to_layer_m
                if layer_idx > 0:
                    # move the heat along with the water
                    soil_enthalpy_J_per_m2[0] -= to_layer_m * macropore_heat_J_per_m3
                    soil_enthalpy_J_per_m2[layer_idx] += (
                        to_layer_m * macropore_heat_J_per_m3
                    )
            # what the layers did not take stays in the macropores
            macropore_storage_m[0] = remaining_macropore_m + held_above_m
            if macropore_storage_m[0] < np.float32(1e-9):
                macropore_storage_m[0] = np.float32(0.0)
            if macropore_storage_m[0] > np.float32(0.0):
                macropore_contact_time_s[0] += substep_time_s
            else:
                macropore_contact_time_s[0] = np.float32(0.0)
        else:
            macropore_contact_time_s[0] = np.float32(0.0)

        # Partition accumulated surface pool into retained puddle storage and spillover direct runoff
        if land_use_type == PADDY_IRRIGATED:
            retained_topwater_m: np.float32 = min(current_topwater_m, ponding_allowance)
            step_direct_runoff: np.float32 = current_topwater_m - retained_topwater_m
            current_topwater_m = retained_topwater_m
        elif land_use_type == OPEN_WATER:
            step_direct_runoff = current_topwater_m
            current_topwater_m = np.float32(0.0)
        else:
            current_topwater_m, step_direct_runoff = (
                calculate_depression_spillover_runoff(
                    topwater_m=current_topwater_m,
                    depression_storage_capacity_m=depression_storage_m,
                    runoff_shape_parameter=runoff_shape_parameter,
                )
            )

        total_direct_runoff += step_direct_runoff

    topwater_m = current_topwater_m
    total_direct_runoff += impervious_direct_runoff_m

    # Update enthalpy for water leaving the top-soil control volume as direct runoff.
    if total_direct_runoff > np.float32(0.0) and land_use_type != PADDY_IRRIGATED:
        # Water content of the top-soil control volume BEFORE direct runoff leaves
        # includes both the retained topwater and the departing direct runoff.
        (
            top_layer_temp_C,
            _,
        ) = get_temperature_and_frozen_fraction_from_enthalpy_scalar(
            enthalpy_J_per_m2=soil_enthalpy_J_per_m2[0],
            solid_heat_capacity_J_per_m2_K=solid_heat_capacity_J_per_m2_K[0],
            water_content_m=w[0],
            topwater_m=topwater_m + total_direct_runoff,
        )
        # Only advect sensible heat (T > 0).
        runoff_advection_temp_C: np.float32 = max(top_layer_temp_C, np.float32(0.0))
        advected_runoff_enthalpy_J_per_m2: np.float32 = (
            total_direct_runoff
            * VOLUMETRIC_HEAT_CAPACITY_WATER_J_PER_M3_K
            * runoff_advection_temp_C
        )
        soil_enthalpy_J_per_m2[0] -= advected_runoff_enthalpy_J_per_m2

    # only water held in the macropores was active this hour: the wetting front recedes
    if no_topwater_available:
        (
            wetting_front_depth_m,
            wetting_front_suction_head_m,
            wetting_front_moisture_deficit,
            green_ampt_active_layer_idx,
        ) = recede_wetting_front(
            wetting_front_depth_m,
            slope_m_per_m,
            ws,
            wres,
            wfc,
            w,
            soil_layer_height_m,
            saturated_hydraulic_conductivity_m_per_s,
            bubbling_pressure_m_positive,
            lambda_pore_size_distribution,
        )

    return (
        topwater_m,
        total_direct_runoff,
        groundwater_recharge_m,
        total_infiltration_amount,
        wetting_front_depth_m,
        wetting_front_suction_head_m,
        wetting_front_moisture_deficit,
        green_ampt_active_layer_idx,
        soil_enthalpy_J_per_m2[0],
        karst_bypass_recharge_m,
    )


@njit(
    cache=NUMBA_CACHE,
    inline="always",
)
def get_soil_moisture_at_pressure(
    pressure_head_m: float | np.floating | np.ndarray[Shape, np.dtype[np.float32]],
    bubbling_pressure_m_positive: np.ndarray[Shape, np.dtype[np.float32]],
    thetas: np.ndarray[Shape, np.dtype[np.float32]],
    thetar: np.ndarray[Shape, np.dtype[np.float32]],
    lambda_: np.ndarray[Shape, np.dtype[np.float32]],
) -> np.ndarray[Shape, np.dtype[np.float32]]:
    """Soil moisture content at a given pressure head on the Brooks-Corey curve.

    The same retention curve as the flow solver uses (Ross, 2003; see
    distribute_soil_water_ross): the effective saturation is

        S = (psi_b / psi)^lambda    for a suction psi above the bubbling pressure psi_b,
        S = 1                       below it (the soil stays saturated up to air entry).

    Brooks, R. H., & Corey, A. T. (1964). Hydraulic properties of porous media.
    Hydrology Papers 3, Colorado State University.

    Args:
        pressure_head_m: The soil pressure head. Must be negative. (m)
        bubbling_pressure_m_positive: The bubbling pressure (m)
        thetas: The saturated soil moisture content (m³/m³)
        thetar: The residual soil moisture content (m³/m³)
        lambda_: Pore size distribution index (dimensionless)

    Returns:
        The soil moisture content at the given pressure head (m³/m³)
    """
    suction_m = -pressure_head_m
    effective_saturation = np.minimum(
        (bubbling_pressure_m_positive / suction_m) ** lambda_, np.float32(1)
    )
    return effective_saturation * (thetas - thetar) + thetar


def get_field_capacity_saturation(
    saturated_hydraulic_conductivity_m_per_s: np.ndarray[Shape, np.dtype[np.float32]],
    lambda_: np.ndarray[Shape, np.dtype[np.float32]],
) -> np.ndarray[Shape, np.dtype[np.float32]]:
    """Effective saturation at field capacity, from the negligible drainage flux.

    Field capacity is the water content at which the drainage flux of an initially
    saturated soil has fallen to a negligibly small value q_fc (Twarakavi, Sakai and
    Simunek, 2009, doi:10.1029/2009WR007944; they find 0.01 cm/day to give good
    estimates across soils). With the Brooks-Corey conductivity of the flow solver,
    K = Ks S^(3 + 2 / lambda), and drainage under gravity (unit gradient) this is
    their equation 1:

        S_fc = (q_fc / Ks)^(1 / b),    b = (2 + 3 lambda) / lambda

    Args:
        saturated_hydraulic_conductivity_m_per_s: Vertical saturated conductivity (m/s).
        lambda_: Pore size distribution index of the Brooks-Corey curve (-).

    Returns:
        Effective saturation at field capacity (-), at most 1 minus the minimum
        drainable share of the pore space.
    """
    exponent = lambda_ / (np.float32(2.0) + np.float32(3.0) * lambda_)
    saturation = (
        FIELD_CAPACITY_DRAINAGE_FLUX_M_PER_S / saturated_hydraulic_conductivity_m_per_s
    ) ** exponent
    return np.minimum(saturation, np.float32(1.0) - MIN_DRAINABLE_SATURATION).astype(
        np.float32
    )


@njit(cache=NUMBA_CACHE, inline="always")
def set_specific_retention(
    water_content_residual_m: ArrayFloat32,
    water_content_saturated_m: ArrayFloat32,
    water_content_field_capacity_m: ArrayFloat32,
    soil_layer_height_m: ArrayFloat32,
    bubbling_pressure_m_positive: ArrayFloat32,
    lambda_: ArrayFloat32,
    water_content_specific_retention_m: ArrayFloat32,
) -> None:
    """Specific retention of the soil: the water left when a saturated zone drains.

    The hillslope store (see set_hillslope_store) holds the water that a saturated
    zone in the soil can release: its specific yield, the pore space between
    saturation and the specific retention. Above a shallow water table the soil
    cannot drain fully, so the specific retention is the water content in
    equilibrium with a water table at the base of the soil. It follows from the
    retention curve of the flow solver (Brooks-Corey) at the suction of the mean
    height above the base, half the soil thickness:

        S_retention = (psi_b / (D / 2))^lambda

    There is no free parameter. A thin soil keeps more of its water against
    gravity and has a smaller specific yield, so its saturated zone rises faster.
    This is not field capacity (the water content at which drainage has become
    negligible, the upper limit of the water held for plants): water between the two
    is held under tension and leaves by slow vertical drainage and plant uptake, not
    through a saturated zone. The specific retention is never below field capacity.

    Args:
        water_content_residual_m: Residual water content per layer (m).
        water_content_saturated_m: Water content at saturation per layer (m).
        water_content_field_capacity_m: Water content at field capacity per layer (m).
        soil_layer_height_m: Thickness per layer (m).
        bubbling_pressure_m_positive: Bubbling pressure per layer (m).
        lambda_: Pore size distribution index per layer (-).
        water_content_specific_retention_m: Output: specific retention per layer (m).
    """
    n_layers: int = soil_layer_height_m.shape[0]
    soil_thickness_m: np.float32 = np.float32(0.0)
    for layer in range(n_layers):
        soil_thickness_m += soil_layer_height_m[layer]
    drainage_suction_m: np.float32 = np.float32(0.5) * soil_thickness_m
    for layer in range(n_layers):
        saturation_retained: np.float32 = min(
            (bubbling_pressure_m_positive[layer] / drainage_suction_m)
            ** lambda_[layer],
            np.float32(1.0) - MIN_DRAINABLE_SATURATION,
        )
        water_content_specific_retention_m[layer] = max(
            water_content_residual_m[layer]
            + saturation_retained
            * (water_content_saturated_m[layer] - water_content_residual_m[layer]),
            water_content_field_capacity_m[layer],
        )


def clip_brakensiek(
    clay: np.ndarray[Shape, np.dtype[np.float32]],
    sand: np.ndarray[Shape, np.dtype[np.float32]],
) -> tuple[
    np.ndarray[Shape, np.dtype[np.float32]], np.ndarray[Shape, np.dtype[np.float32]]
]:
    """Clip clay and sand percentages for Brakensiek pedotransfer functions.

    The Brakensiek functions expect clay in [5, 60] and sand in [5, 70].

    Args:
        clay: Clay percentage array [%].
        sand: Sand percentage array [%].

    Returns:
        Tuple of (clay_clipped, sand_clipped) with values clipped to the valid ranges.
    """
    clay_out = np.empty_like(clay)
    sand_out = np.empty_like(sand)

    np.clip(clay, np.float32(5), np.float32(60), out=clay_out)
    np.clip(sand, np.float32(5), np.float32(70), out=sand_out)

    return clay_out, sand_out


def thetas_toth(
    organic_carbon_percentage: np.ndarray[Shape, np.dtype[np.float32]],
    bulk_density_kg_per_dm3: np.ndarray[Shape, np.dtype[np.float32]],
    is_top_soil: np.ndarray[Shape, np.dtype[np.bool_]],
    clay: np.ndarray[Shape, np.dtype[np.float32]],
    silt: np.ndarray[Shape, np.dtype[np.float32]],
) -> np.ndarray[Shape, np.dtype[np.float32]]:
    """Determine saturated water content [m3/m3].

    Based on:
    Tóth, B., Weynants, M., Nemes, A., Makó, A., Bilas, G., and Tóth, G.:
    New generation of hydraulic pedotransfer functions for Europe, Eur. J.
    Soil Sci., 66, 226-238. doi: 10.1111/ejss.12192, 2015.

    Args:
        organic_carbon_percentage: soil organic carbon content [%].
        bulk_density_kg_per_dm3: bulk density [kg/dm3].
        clay: clay percentage [%].
        silt: silt percentage [%].
        is_top_soil: top soil flag.

    Returns:
        thetas: saturated water content [m3/m3].

    """
    return (
        np.float32(0.6819)
        - np.float32(0.06480) * (1 / (organic_carbon_percentage + 1))
        - np.float32(0.11900) * bulk_density_kg_per_dm3**2
        - np.float32(0.02668) * is_top_soil
        + np.float32(0.001489) * clay
        + np.float32(0.0008031) * silt
        + np.float32(0.02321)
        * (1 / (organic_carbon_percentage + 1))
        * bulk_density_kg_per_dm3**2
        + np.float32(0.01908) * bulk_density_kg_per_dm3**2 * is_top_soil
        - np.float32(0.0011090) * clay * is_top_soil
        - np.float32(0.00002315) * silt * clay
        - np.float32(0.0001197) * silt * bulk_density_kg_per_dm3**2
        - np.float32(0.0001068) * clay * bulk_density_kg_per_dm3**2
    )


def thetar_brakensiek(
    sand: np.ndarray[Shape, np.dtype[np.float32]],
    clay: np.ndarray[Shape, np.dtype[np.float32]],
    thetas: np.ndarray[Shape, np.dtype[np.float32]],
) -> np.ndarray[Shape, np.dtype[np.float32]]:
    """Determine residual water content [m3/m3].

    Thetas is equal to porosity (Φ) in this case.

    Based on:
    Rawls, W. J., and Brakensiek, D. L.: Prediction of soil water properties for
    hydrologic modeling, in: Jones, E. B., and Ward, T. J. (Eds.), Watershed
    Management in the Eighties, ASCE, New York, 293-299, 1985 (Table 1, p. 294).
    Also in Rawls and Brakensiek (1989).
    See https://archive.org/details/watershedmanagem0000unse_d4j9/page/294/mode/1up

    Args:
        sand: sand percentage [%].
        clay: clay percentage [%].
        thetas: saturated water content [m3/m3].

    Returns:
        residual water content [m3/m3].
    """
    # Clip clay and sand values to avoid unrealistic results and in accordance with original paper
    clay, sand = clip_brakensiek(clay, sand)
    return (
        np.float32(-0.0182482)
        + np.float32(0.00087269) * sand
        + np.float32(0.00513488) * clay
        + np.float32(0.02939286) * thetas
        - np.float32(0.00015395) * clay**2
        - np.float32(0.0010827) * sand * thetas
        - np.float32(0.00018233) * clay**2 * thetas**2
        + np.float32(0.00030703) * clay**2 * thetas
        - np.float32(0.0023584) * thetas**2 * clay
    )


def get_bubbling_pressure_m_positive(
    clay: np.ndarray[Shape, np.dtype[np.float32]],
    sand: np.ndarray[Shape, np.dtype[np.float32]],
    thetas: np.ndarray[Shape, np.dtype[np.float32]],
) -> np.ndarray[Shape, np.dtype[np.float32]]:
    """Determine bubbling pressure [m].

    Thetas is equal to porosity (Φ) in this case.

    Based on:
    Rawls and Brakensiek (1985, Table 1; also in Rawls and Brakensiek, 1989), fitted
    for clay 5-60 % and sand 5-70 %.

    Args:
        clay: clay percentage [%].
        sand: sand percentage [%].
        thetas: saturated water content [m3/m3].

    Returns:
        bubbling_pressure: bubbling pressure [m].
    """
    # Clip clay and sand to the range of the regression (Table 1), as for the pore-size
    # index and the saturated conductivity of the same soil
    clay, sand = clip_brakensiek(clay, sand)
    bubbling_pressure_m: np.ndarray[Shape, np.dtype[np.float32]] = (
        np.exp(
            5.3396738
            + 0.1845038 * clay
            - 2.48394546 * thetas
            - 0.00213853 * clay**2
            - 0.04356349 * sand * thetas
            - 0.61745089 * clay * thetas
            - 0.00001282 * sand**2 * clay
            + 0.00895359 * clay**2 * thetas
            - 0.00072472 * sand**2 * thetas
            + 0.0000054 * clay**2 * sand
            + 0.00143598 * sand**2 * thetas**2
            - 0.00855375 * clay**2 * thetas**2
            + 0.50028060 * thetas**2 * clay
        )
        / np.float32(100.0)  # convert from cm to m
    ).astype(np.float32)
    return bubbling_pressure_m


def get_pore_size_index_brakensiek(
    sand: np.ndarray[Shape, np.dtype[np.float32]],
    thetas: np.ndarray[Shape, np.dtype[np.float32]],
    clay: np.ndarray[Shape, np.dtype[np.float32]],
) -> np.ndarray[Shape, np.dtype[np.float32]]:
    """Determine Brooks-Corey pore size distribution index [-].

    Thetas is equal to porosity (Φ) in this case.

    Based on:

    Rawls and Brakensiek (1985, Table 1; also in Rawls and Brakensiek, 1989), fitted
    for clay 5-60 % and sand 5-70 %.

    Args:
        sand: sand percentage [%].
        thetas: saturated water content [m3/m3].
        clay: clay percentage [%].

    Returns:
        pore size distribution index [-].

    """
    # Clip clay and sand values to avoid unrealistic results and in accordance with original paper
    clay, sand = clip_brakensiek(clay, sand)
    poresizeindex = np.exp(
        -0.7842831
        + 0.0177544 * sand
        - 1.062498 * thetas
        - 0.00005304 * (sand**2)
        - 0.00273493 * (clay**2)
        + 1.11134946 * (thetas**2)
        - 0.03088295 * sand * thetas
        + 0.00026587 * (sand**2) * (thetas**2)
        - 0.00610522 * (clay**2) * (thetas**2)
        - 0.00000235 * (sand**2) * clay
        + 0.00798746 * (clay**2) * thetas
        - 0.00674491 * (thetas**2) * clay
    ).astype(np.float32)

    return poresizeindex


def kv_brakensiek(
    thetas: np.ndarray[Shape, np.dtype[np.float32]],
    clay: np.ndarray[Shape, np.dtype[np.float32]],
    sand: np.ndarray[Shape, np.dtype[np.float32]],
) -> np.ndarray[Shape, np.dtype[np.float32]]:
    """Determine saturated hydraulic conductivity kv [m/s].

    Based on:
      Brakensiek, D.L., Rawls, W.J.,and Stephenson, G.R.: Modifying scs hydrologic
      soil groups and curve numbers for range land soils, ASAE Paper no. PNR-84-203,
      St. Joseph, Michigan, USA, 1984; the equation as printed in Rawls and Brakensiek
      (1985, Table 1; Ks in cm/hr; clay 5-60 %, sand 5-70 %).

    Args:
        thetas: saturated water content [m3/m3].
        clay: clay percentage [%].
        sand: sand percentage [%].

    Returns:
        saturated hydraulic conductivity [m/s].
    """
    # Clip clay and sand values to avoid unrealistic results and in accordance with original paper
    clay, sand = clip_brakensiek(clay, sand)
    kv = np.exp(
        19.52348 * thetas
        - 8.96847
        - 0.028212 * clay
        + 0.00018107 * sand**2
        - 0.0094125 * clay**2
        - 8.395215 * thetas**2
        + 0.077718 * sand * thetas
        - 0.00298 * sand**2 * thetas**2
        - 0.019492 * clay**2 * thetas**2
        + 0.0000173 * sand**2 * clay
        + 0.02733 * clay**2 * thetas
        + 0.001434 * sand**2 * thetas
        - 0.0000035 * clay**2 * sand
    )  # cm / hr
    kv = kv / 100 / 3600  # convert to m/s
    return kv.astype(np.float32)


def get_bulk_density_with_organic_matter(
    bulk_density_kg_per_dm3: TwoDArrayFloat32,
    organic_matter_percentage: TwoDArrayFloat32,
    is_forest: npt.NDArray[np.bool_],
) -> TwoDArrayFloat32:
    """Lower the bulk density of the forest topsoil to what its organic matter implies.

    Adams, W. A. (1973). The effect of organic matter on the bulk and true densities
    of some uncultivated podzolic soils. Journal of Soil Science, 24(1), 10-17,
    doi:10.1111/j.1365-2389.1973.tb00737.x, eq. 1: organic and mineral matter each
    keep their own bulk density when mixed,

        BD = 100 / (x / K1 + (100 - x) / K2)

    with x the organic matter (% by weight), K1 the bulk density of organic matter
    (0.223 g/cm3: his Table 1, field condition, 0-75 % organic matter) and K2 that of
    the mineral matter (1.27 in his soils).

    The soil maps give a bulk density for the 0-5 and 5-15 cm layers that is too
    high for the organic matter they give for the same layers. Here K2 is taken per
    soil column: the mineral density that the rule gives for its 15-30 cm layer,
    where little organic matter is left. The 0-5 and 5-15 cm layers then get the
    density of the rule if that is lower than the mapped one.

    Adams derived the relation on uncultivated forest soils (stone-free, structureless
    podzolic silty clays). He notes that the effect may be restricted to soils where,
    without earthworms, organic matter is not mixed into the mineral horizons, and that
    soil structure masks it in agricultural soils. It is therefore applied to forest
    only, and organic matter is kept within the range of his fit (0-75 %). Adams
    measured organic matter as loss on ignition at 375 C; here it is organic carbon x
    ORGANIC_MATTER_PER_ORGANIC_CARBON, which is usually somewhat lower, so the lowering
    of the density is if anything slightly underestimated.

    Args:
        bulk_density_kg_per_dm3: Bulk density per soil layer (kg/dm3), shape
            (n, layers). Layers 0, 1 and 2 are 0-5, 5-15 and 15-30 cm.
        organic_matter_percentage: Organic matter per soil layer (% by weight).
        is_forest: Whether each soil column is under forest, shape (n,).

    Returns:
        Bulk density per soil layer (kg/dm3) with the lower forest topsoil density.
    """
    # within the range of Adams' fit (0-75 % organic matter; above it his data deviate
    # systematically from the relation)
    organic_matter_fraction = np.clip(
        organic_matter_percentage / np.float32(100.0),
        np.float32(0.0),
        np.float32(0.75),
    )
    # Mineral density of the column from its 15-30 cm layer (the rule solved for K2),
    # kept within the range of mineral soils so that a mapped density that is not
    # consistent with the mapped organic matter cannot give an impossible value.
    mineral_density = np.clip(
        (np.float32(1.0) - organic_matter_fraction[:, 2])
        / np.maximum(
            np.float32(1.0) / bulk_density_kg_per_dm3[:, 2]
            - organic_matter_fraction[:, 2] / ORGANIC_MATTER_BULK_DENSITY_KG_PER_DM3,
            np.float32(1e-3),
        ),
        np.float32(1.2),
        np.float32(1.9),
    )
    out = bulk_density_kg_per_dm3.copy()
    for layer in (0, 1):
        mixed_density = np.float32(1.0) / (
            organic_matter_fraction[:, layer] / ORGANIC_MATTER_BULK_DENSITY_KG_PER_DM3
            + (np.float32(1.0) - organic_matter_fraction[:, layer]) / mineral_density
        )
        out[:, layer] = np.where(
            is_forest,
            np.minimum(bulk_density_kg_per_dm3[:, layer], mixed_density),
            bulk_density_kg_per_dm3[:, layer],
        )
    return out.astype(np.float32)


def get_macropore_conductivity_jarvis(
    clay_percentage: ArrayFloat32,
    bulk_density_kg_per_dm3: ArrayFloat32,
    is_arable: npt.NDArray[np.bool_],
    crack_open_fraction: ArrayFloat32,
) -> ArrayFloat32:
    """Saturated conductivity of the macropores of the topsoil (m/s).

    Jarvis et al. (2013), doi:10.5194/hess-17-5185-2013, Table 7:

        log10 Ks(ma) = 3.206 + 1.736 f_clay - 1.100 BD - 0.372 LUT2    [mm/h]

    with f_clay the clay content (kg/kg), BD the bulk density (g/cm3) and LUT2 = 1
    on arable land. The clay term stands for shrinkage cracks, so it is scaled by
    the open fraction of the cracks; root and earthworm channels stay.

    Args:
        clay_percentage: Clay content of the topsoil (0-30 cm) (%).
        bulk_density_kg_per_dm3: Bulk density of the topsoil (0-30 cm) (kg/dm3).
        is_arable: Whether the land is arable (tilled).
        crack_open_fraction: Open fraction of the shrinkage cracks (0-1; see
            get_crack_open_fraction).

    Returns:
        Saturated conductivity of the macropores (m/s).
    """
    log10_channel_conductivity_mm_per_h = (
        np.float32(3.206)
        - np.float32(1.100) * bulk_density_kg_per_dm3
        - np.float32(0.372) * is_arable
    )
    crack_factor = np.float32(10.0) ** (
        np.float32(1.736) * clay_percentage / np.float32(100.0)
    ) - np.float32(1.0)
    return (
        np.float32(10.0) ** log10_channel_conductivity_mm_per_h
        * (np.float32(1.0) + crack_factor * crack_open_fraction)
        / np.float32(1000.0 * 3600.0)
    ).astype(np.float32)


def get_crack_open_fraction(
    water_content_m: ArrayFloat32,
    water_content_field_capacity_m: ArrayFloat32,
    water_content_wilting_point_m: ArrayFloat32,
) -> ArrayFloat32:
    """Open fraction of the shrinkage cracks of the topsoil (0-1).

    In the normal shrinkage range a clay soil loses as much volume as water, and
    the cracks take most of that volume (Bronswijk, 1988,
    doi:10.1016/0022-1694(88)90115-1), so the crack volume grows linearly with the
    water lost. The cracks are taken as closed at field capacity (the swollen
    state of a drained soil) and fully open at the wilting point.

    Args:
        water_content_m: Water content of the topsoil (m), per HRU.
        water_content_field_capacity_m: Its water content at field capacity (m).
        water_content_wilting_point_m: Its water content at the wilting point (m).

    Returns:
        Open fraction of the cracks (0-1), per HRU.
    """
    range_m = water_content_field_capacity_m - water_content_wilting_point_m
    assert (range_m > np.float32(0.0)).all()
    return np.clip(
        (water_content_field_capacity_m - water_content_m) / range_m,
        np.float32(0.0),
        np.float32(1.0),
    ).astype(np.float32)


@njit(cache=NUMBA_CACHE, inline="always")
def get_soil_cover_fraction(
    land_use_type: np.int32,
    leaf_area_index: np.float32,
) -> np.float32:
    """Fraction of the soil surface that is protected from raindrop impact.

    A forest floor is fully covered by litter. Elsewhere the canopy covers
    1 - exp(-0.7 LAI) of the soil. On sealed land only the unpaved part (gardens,
    verges) has a soil surface; its grass has the leaf area of that part alone.

    Args:
        land_use_type: Land use type of the HRU.
        leaf_area_index: Leaf area index of the HRU (-); for sealed land the mean over
            the paved and the unpaved part.

    Returns:
        Covered fraction of the soil surface (0-1).
    """
    if land_use_type == FOREST:
        return np.float32(1.0)
    if land_use_type == SEALED:
        leaf_area_index = leaf_area_index / np.float32(1.0 - SEALED_PAVED_FRACTION)
    return np.float32(1.0) - np.exp(
        np.float32(-0.7) * max(leaf_area_index, np.float32(0.0))
    )


@njit(cache=NUMBA_CACHE, inline="always")
def get_surface_crust_factor(
    soil_cover_fraction: np.float32,
    crust_rain_m: np.float32,
    bare_soil_crust_factor: np.float32,
    crust_formation_rain_m: np.float32,
) -> np.float32:
    """Factor on the surface saturated conductivity for crusting by raindrop impact.

    Crusts form where raindrops hit exposed soil (Assouline, 2004); a litter layer
    or a closed canopy protects the surface. A crust develops with the rain that has
    fallen on the exposed soil since the surface was last loosened: the conductivity
    of exposed soil falls from that of loose soil to the fully crusted value c as
    c + (1 - c) * exp(-rain / formation rain), the rainfall form of the crusting
    adjustment of Risse et al. (1995, eq. 14 and Table 5, function 2; WEPP itself
    uses rainfall kinetic energy). The factor of the HRU weights exposed and covered
    soil, so the rain is counted per unit area of exposed soil and not reduced by
    the cover a second time.

    Notes:
        c = 0.2 is at the strong-crust end of the crust factors of Rawls et al.
        (1990) listed by Risse et al. (1995, Table 4: 0.20-0.38). In Risse et al.
        tillage resets the crust; here tillage (planting and harvest, see the crop
        farmers) and frost do (freeze-thaw cycles break an established seal), so
        without either the crust of exposed soil approaches c.
        A formation rain of about 20 mm (the default) gives about 90 % of the final
        crust after 50 mm of rain, as observed for the compaction of the seal
        (Assouline, 2004, p. 576-578), and corresponds to C = 0.05 per mm in Risse et
        al. (1995, Table 5).

    Args:
        soil_cover_fraction: Fraction of the soil surface protected from raindrop
            impact (0-1; see get_soil_cover_fraction).
        crust_rain_m: Rain per unit area of exposed soil since the surface was last
            loosened (m).
        bare_soil_crust_factor: Crust factor of bare soil with a fully developed crust (-).
        crust_formation_rain_m: Rain on exposed soil over which the crust develops (m).

    Returns:
        Crust factor (bare-soil factor to 1).
    """
    exposed_soil_factor: np.float32 = bare_soil_crust_factor + (
        np.float32(1.0) - bare_soil_crust_factor
    ) * np.exp(-max(crust_rain_m, np.float32(0.0)) / crust_formation_rain_m)
    return (
        exposed_soil_factor
        + (np.float32(1.0) - exposed_soil_factor) * soil_cover_fraction
    )


def get_regolith_layer_thickness_m(depth_to_bedrock_m: ArrayFloat32) -> ArrayFloat32:
    """Thickness of the weathered-rock (regolith) layer below the SoilGrids profile.

    The layer spans from the bottom of the 2 m SoilGrids profile to the depth to
    bedrock, but is at most REGOLITH_LAYER_MAX_THICKNESS_M thick. Where bedrock is
    shallower than 2 m, a minimal thickness is kept so all layers stay valid.

    Args:
        depth_to_bedrock_m: Depth to bedrock (m).

    Returns:
        Regolith layer thickness (m).
    """
    return np.clip(
        depth_to_bedrock_m - SOILGRIDS_PROFILE_DEPTH_M,
        REGOLITH_LAYER_MIN_THICKNESS_M,
        REGOLITH_LAYER_MAX_THICKNESS_M,
    ).astype(np.float32)


def get_regolith_coarse_fragments_percentage(
    soilgrids_fragments_percentage: ArrayFloat32,
    sediment_fraction: ArrayFloat32,
) -> ArrayFloat32:
    """Coarse fragments of the layer below the soil profile, by the sediment share.

    Over rock the layer is weathered rock, mostly rock fragments: at least
    REGOLITH_MIN_ROCK_FRAGMENTS_PERCENTAGE. Over unconsolidated sediment it is the C
    horizon of the same parent material and keeps the fragments of the deepest
    SoilGrids layer. A cell partly on sediment mixes the two by its sediment share f:
    f x SoilGrids fragments + (1 - f) x weathered-rock fragments. Unlike the soil
    structure (a flow path that is either there or not, set by the dominant substrate,
    LandSurface.structure_reaches_regolith), the stones mainly set the storage, which
    adds up over the area, so the area mix gives the storage of the cell and changes
    smoothly with the sediment share.

    Args:
        soilgrids_fragments_percentage: Coarse fragments of the deepest SoilGrids
            layer, as given for the layer below the soil (% by volume).
        sediment_fraction: Share of the cell on unconsolidated sediment (0-1).

    Returns:
        Coarse fragments of the layer below the soil profile (% by volume).
    """
    weathered_rock_fragments_percentage: ArrayFloat32 = np.maximum(
        soilgrids_fragments_percentage, REGOLITH_MIN_ROCK_FRAGMENTS_PERCENTAGE
    )
    return (
        sediment_fraction * soilgrids_fragments_percentage
        + (np.float32(1.0) - sediment_fraction) * weathered_rock_fragments_percentage
    ).astype(np.float32)


def get_coarse_fragment_factors(
    coarse_fragments_percentage: TwoDArrayFloat32,
) -> tuple[TwoDArrayFloat32, TwoDArrayFloat32]:
    """Fine-earth fraction and conductivity factor of stony soil layers.

    Stones hold no water, so water contents per unit layer volume scale with the
    fine-earth fraction 1 - coarse_fragment_fraction (volumetric).
    Saturated conductivity of the bulk soil follows Peck & Watson (1979) for
    non-porous inclusions: Ks_bulk / Ks_fine = 2 (1 - coarse_fragment_fraction) / (2 + coarse_fragment_fraction).

    Args:
        coarse_fragments_percentage: Volumetric coarse fragment content (% of layer volume).

    Returns:
        Fine-earth fraction (0.1 to 1) and the saturated conductivity factor.
    """
    coarse_fragment_fraction: TwoDArrayFloat32 = np.clip(
        coarse_fragments_percentage / np.float32(100.0),
        np.float32(0.0),
        np.float32(0.9),
    ).astype(np.float32)
    fine_earth_fraction = (np.float32(1.0) - coarse_fragment_fraction).astype(
        np.float32
    )
    conductivity_factor = (
        np.float32(2.0)
        * (np.float32(1.0) - coarse_fragment_fraction)
        / (np.float32(2.0) + coarse_fragment_fraction)
    ).astype(np.float32)
    return fine_earth_fraction, conductivity_factor


def get_slope_soil_depth_factor(
    slope_m_per_m: npt.NDArray[np.float32], slope_factor: float
) -> npt.NDArray[np.float32]:
    """Thinning factor for the subsoil and weathered rock on slopes.

    On steep slopes erosion keeps soil and weathered rock thin above the hard bedrock.
    The subsoil layers (30-200 cm) and the weathered-rock layer below them are scaled by
        f = max(0.1, 1 / (1 + c * slope)),
    while the topsoil (0-30 cm) is kept for infiltration and saturation excess.

    Args:
        slope_m_per_m: Local terrain slope (m/m).
        slope_factor: c in the equation above (> 0).

    Returns:
        Thinning factor (0.1 to 1.0), same shape as the slope.
    """
    return np.maximum(
        np.float32(0.1),
        np.float32(1.0)
        / (
            np.float32(1.0)
            + np.float32(slope_factor) * slope_m_per_m.astype(np.float32)
        ),
    ).astype(np.float32)


# Depth of the regional (GLHYMPS) rock permeability on the depth trend of rock
# permeability (m): the GLHYMPS crystalline value (log k = -14.1) lies at about 34 m on
# log k = -1.5 log10(z / 1 km) - 16.3, fitted on measurements at 1-1980 m depth
# (Achtziger-Zupancic et al., 2017).
# ASSUMPTION: that trend was fitted on crystalline rock only (granite, gneiss and the
# like); the same slope and reference depth are used for every hard-rock class (also
# shale, schist and sandstone), for lack of a comparable trend for those rocks. The
# conductivity of the fine earth caps the result near the surface.
GLHYMPS_REFERENCE_DEPTH_M: float = 34.0
# Exponent of the depth dependence of rock permeability (Achtziger-Zupancic et al.,
# 2017).
ROCK_PERMEABILITY_DEPTH_EXPONENT: float = 1.5
# Conversion of intrinsic permeability (m2) to the hydraulic conductivity of water (m/s):
# rho g / mu = 1000 kg/m3 x 9.81 m/s2 / 1e-3 Pa s.
PERMEABILITY_TO_CONDUCTIVITY_PER_M_S: float = 9.81e6


def get_weathered_rock_conductivity_m_per_s(
    log10_permeability_m2: ArrayFloat32, depth_m: ArrayFloat32
) -> ArrayFloat32:
    """Conductivity of weathered rock at a depth from its regional rock permeability.

    The regional permeability of a rock class (GLHYMPS) describes about the upper 100 m.
    Towards the surface fractures open and the rock weathers, and permeability increases
    with a power of depth (log k = -1.5 log z + c; Achtziger-Zupancic et al., 2017). The
    class value is scaled from its reference depth on that trend to the given depth.
    The reference depth (GLHYMPS_REFERENCE_DEPTH_M, 34 m) is where the crystalline
    value of GLHYMPS lies on that trend; it is used for every rock class, which
    assumes that all GLHYMPS class values describe the rock at the same depth.

    Args:
        log10_permeability_m2: log10 of the regional rock permeability (m2).
        depth_m: Depth below the surface (m).

    Returns:
        Saturated hydraulic conductivity (m/s); NaN where the permeability is unknown.
    """
    depth = np.maximum(depth_m, np.float32(0.1))
    return (
        np.power(np.float32(10.0), log10_permeability_m2)
        * np.float32(PERMEABILITY_TO_CONDUCTIVITY_PER_M_S)
        * np.power(
            np.float32(GLHYMPS_REFERENCE_DEPTH_M) / depth,
            np.float32(ROCK_PERMEABILITY_DEPTH_EXPONENT),
        )
    ).astype(np.float32)


def get_regolith_vertical_conductivity(
    fine_earth_conductivity_m_per_s: ArrayFloat32,
    rock_conductivity_m_per_s: ArrayFloat32,
    karst_rock_conductivity_m_per_s: ArrayFloat32,
    karst_fraction: ArrayFloat32,
) -> ArrayFloat32:
    """Vertical saturated conductivity of the weathered-rock (regolith) layer.

    The weathered rock below the soil conducts water at most as its fine earth does,
    and not more than the rock it formed from: over tight rock (shale, schist) the
    water perches on it and leaves as interflow, over permeable rock (chalk, sandstone,
    unconsolidated sediment) it drains as the fine earth. Over karst this regolith
    layer of the soil model is the upper, weathered part of the epikarst: water passes
    it through solution-widened fissures and shafts, not through the fine earth
    between them, so it conducts as the karst rock (the regional conductivity of the
    carbonate aquifer, which includes those fissures). It is a soil layer, not the
    epikarst store of the karst module (karst.epikarst_storage_m, capacity from
    get_epikarst_capacity_per_karst_area_m), which holds the water below the soil
    column. The karst and non-karst parts of a cell drain side by side, so the
    conductivity is their area-weighted mean.

    Args:
        fine_earth_conductivity_m_per_s: Vertical saturated conductivity of the fine
            earth of the regolith layer per HRU (m/s).
        rock_conductivity_m_per_s: Saturated conductivity of the rock below the
            non-karst part per HRU (m/s).
        karst_rock_conductivity_m_per_s: Saturated conductivity of the karst rock
            (aquifer) per HRU (m/s).
        karst_fraction: Fraction of each HRU underlain by karst (0-1).

    Returns:
        Vertical saturated conductivity of the regolith layer per HRU (m/s).
    """
    return (
        karst_fraction * karst_rock_conductivity_m_per_s
        + (np.float32(1.0) - karst_fraction)
        * np.minimum(fine_earth_conductivity_m_per_s, rock_conductivity_m_per_s)
    ).astype(np.float32)
