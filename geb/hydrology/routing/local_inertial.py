"""1D local inertial river routing algorithm with kinematic routing for upstream reaches."""

import os

import geopandas as gpd
import numba
import numpy as np
import pyflwdir
import pyflwdir.core
from numba import njit, prange

from geb.geb_types import (
    ArrayBool,
    ArrayFloat32,
    ArrayFloat64,
    ArrayInt32,
    ArrayInt64,
    TwoDArrayFloat32,
    TwoDArrayInt32,
)
from geb.numba_config import NUMBA_CACHE

from .geometry import (
    InertialGeometry,
    build_inertial_geometry,
)
from .inertial_kernel import (
    INERTIAL_PARALLEL_THRESHOLD,
    RoutingStepDiagnostics,
    SubstepBuffers,
    _compute_inertial_substeps_cfl_parallel,
    _compute_inertial_substeps_cfl_serial,
    _compute_stage_from_storage_inertial,
    _gather_inputs,
    _scatter_outputs,
    run_inertial_substeps,
)
from .kinematic import (
    _run_kinematic_step,
    _time_centre_kinematic_outflow,
    _transfer_waterbody_outflows,
)
from .topology import (
    BOUNDARY_INTERNAL,
    KINEMATIC_TREE_PARTS,
    InertialTopology,
    KinematicTopology,
    RetentionCoupling,
    RetentionLinks,
    RoutingTopology,
    TeamRanges,
    TeamSchedule,
    WaterbodyCoupling,
    WaterbodyLinks,
    build_routing_topology,
    build_team_schedule,
    get_downstream_bed_elevation,
    new_team_ranges,
    order_kinematic_trees,
)

__all__: list[str] = [
    "LocalInertial",
    "determine_optimal_inertial_threads",
]


@njit(cache=NUMBA_CACHE)
def get_channel_bed_elevation(
    bank_elevation_m: ArrayFloat32,
    bankfull_depth_m: ArrayFloat32,
    is_channel: ArrayBool,
    is_waterbody: ArrayBool,
    downstream_idx: ArrayInt32,
    upstream_to_downstream: ArrayInt32,
) -> ArrayFloat32:
    """Riverbed elevation: bank elevation minus bankfull depth in the river channel.

    The river elevation of the DEM (the water surface along the river) is the bank, i.e.
    the bankfull water level, as in CaMa-Flood (Yamazaki et al. 2011) and the riverbed
    burned into SFINCS; the floodplain profile (height above nearest drainage) starts at
    this level. The channel bed lies one bankfull depth below it, so the simulated water
    level reaches the DEM river surface at bankfull discharge. Cells without a channel
    (kinematic cells, waterbodies) keep the bank elevation. Where the bankfull depth grows
    less downstream than the bank drops, the bed is lowered to stay non-increasing
    downstream of channels and waterbodies. Streams without a channel (kinematic cells)
    only pass their flow into the river and do not lower its bed.

    Args:
        bank_elevation_m: Bank (bankfull water level) elevation per cell (m).
        bankfull_depth_m: Bankfull depth per cell (m).
        is_channel: Whether a cell has a local inertial river channel.
        is_waterbody: Whether a cell is part of a lake or reservoir.
        downstream_idx: Downstream cell per cell (-1 for pits).
        upstream_to_downstream: Cells ordered from upstream to downstream.

    Returns:
        Bed elevation per cell (m).
    """
    bed: ArrayFloat32 = bank_elevation_m.copy()
    for cell in range(bed.size):
        if is_channel[cell]:
            bed[cell] = bank_elevation_m[cell] - bankfull_depth_m[cell]
    for j in range(upstream_to_downstream.size):
        cell = upstream_to_downstream[j]
        ds = downstream_idx[cell]
        if (
            ds >= 0
            and is_channel[ds]
            and (is_channel[cell] or is_waterbody[cell])
            and bed[ds] > bed[cell]
        ):
            bed[ds] = bed[cell]
    return bed


@njit(parallel=True, cache=NUMBA_CACHE)
def _scatter_water_stage(
    sorted_idxs: ArrayInt32,
    n_kinematic: int,
    n_inertial: int,
    n_wb: int,
    waterbody_ids: ArrayInt32,
    bed_elevation: ArrayFloat32,
    stage_buf: ArrayFloat32,
    stage_out: ArrayFloat32,
) -> None:
    """Scatters simulated reach and waterbody stages back to grid ordering without allocations.

    Args:
        sorted_idxs: Precomputed 1D permutation index array mapping topological to grid cells.
        n_kinematic: Number of kinematic wave cells.
        n_inertial: Number of local inertial momentum cells.
        n_wb: Number of waterbody objects.
        waterbody_ids: Array mapping grid cells to waterbody IDs (-1 if absent).
        bed_elevation: Channel bed elevation array in grid order (meters).
        stage_buf: Permuted stage buffer containing inertial and waterbody stages (meters).
        stage_out: Pre-allocated output stage array in grid order (meters).
    """
    n_cells: int = len(sorted_idxs)
    inertial_start: int = n_kinematic
    inertial_end: int = n_kinematic + n_inertial

    for i in prange(n_cells):
        node: int = sorted_idxs[i]
        if i < inertial_start:
            stage_out[node] = bed_elevation[node]
        elif i < inertial_end:
            stage_out[node] = stage_buf[i - inertial_start]
        else:
            wb_id: int = waterbody_ids[node]
            if 0 <= wb_id < n_wb:
                stage_out[node] = stage_buf[n_inertial + wb_id]
            else:
                stage_out[node] = bed_elevation[node]


@njit(cache=NUMBA_CACHE)
def _sum_indexed_discharge(discharge: ArrayFloat32, indices: ArrayInt32) -> np.float32:
    """Sums discharge values at specific indices in-place without array slicing allocations.

    Args:
        discharge: 1D discharge array (m³/s).
        indices: 1D integer index array.

    Returns:
        Summed discharge at specified indices (m³/s).
    """
    total: np.float32 = np.float32(0.0)
    for i in range(indices.shape[0]):
        total += discharge[indices[i]]
    return total


def determine_optimal_inertial_threads(
    n_inertial: int,
    max_threads: int | None = None,
) -> int:
    """Determines the optimal number of OpenMP worker threads for local inertial routing.

    Balances parallel scaling efficiency against the synchronisation cost of the thread
    team. In high-performance computing environments (e.g., Slurm),
    respects allocated CPU quotas (via SLURM_CPUS_PER_TASK and CPU affinity masks)
    while capping at physical core boundaries to prevent simultaneous multithreading (SMT)
    hyperthread L1 cache thrashing.

    Args:
        n_inertial: Number of local inertial reaches in the network.
        max_threads: Optional user-specified maximum thread limit. If provided, overrides
            the automatic grain size heuristic while respecting available system resources.

    Returns:
        Optimal number of parallel worker threads (at least 1).

    Raises:
        ValueError: If max_threads is less than 1.
    """
    slurm_cpus_str: str | None = os.environ.get("SLURM_CPUS_PER_TASK")
    slurm_cpus: int | None = (
        int(slurm_cpus_str)
        if slurm_cpus_str is not None and slurm_cpus_str.isdigit()
        else None
    )

    affinity_cpus: int | None = None
    if hasattr(os, "sched_getaffinity"):
        try:
            affinity_cpus = len(os.sched_getaffinity(0))
        except NotImplementedError, OSError:
            affinity_cpus = None

    physical_cpus: int | None = None
    try:
        import psutil

        physical_cpus = psutil.cpu_count(logical=False)
    except Exception:
        physical_cpus = None

    logical_cpus: int = os.cpu_count() or 1

    if slurm_cpus is not None and slurm_cpus > 0:
        allocated_cpus: int = slurm_cpus
    elif affinity_cpus is not None and affinity_cpus > 0:
        allocated_cpus = affinity_cpus
    else:
        allocated_cpus = logical_cpus

    allocated_cpus = max(1, allocated_cpus)

    if max_threads is not None:
        if max_threads < 1:
            raise ValueError(f"max_threads must be at least 1, got {max_threads}")
        return min(max_threads, allocated_cpus)

    if slurm_cpus is not None and slurm_cpus > 0:
        # In a Slurm environment, respect the task allocation quota explicitly assigned by the scheduler
        available_cpus: int = slurm_cpus
    elif physical_cpus is not None and physical_cpus > 0:
        available_cpus: int = min(allocated_cpus, physical_cpus)
    else:
        available_cpus = allocated_cpus
    available_cpus = max(1, available_cpus)

    # Grain size heuristic: at least ~1,000 reaches per thread to outweigh the barrier cost
    # of the thread team
    grain_threads: int = max(1, n_inertial // 1000)
    optimal_threads: int = min(grain_threads, available_cpus)
    return max(1, optimal_threads)


class LocalInertial:
    """Local inertial river network router with CaMa-Flood style dead-storage floodplain geometry.

    Combines non-linear kinematic wave routing for overland / non-river cells with a
    1D local inertial dynamic routing formulation for river network reaches,
    supporting power-law (parabolic) channels and CaMa-Flood style dead-storage floodplains
    (Yamazaki et al. 2011; Bates et al. 2010).
    """

    def __init__(
        self,
        dt: float | int,
        river_network: pyflwdir.FlwdirRaster,
        river_length: ArrayFloat32,
        river_width: ArrayFloat32,
        waterbody_ids: ArrayInt32,
        river_ids: ArrayInt32,
        is_waterbody_outflow: ArrayBool,
        retention_max_storage_m3: ArrayFloat32,
        retention_node_id: ArrayInt32,
        controlled_retention: ArrayBool,
        retention_basin_release_threshold_factor: float,
        bankfull_river_elevation_m: ArrayFloat32,
        manning_n: ArrayFloat32,
        floodplain_manning_n: ArrayFloat32,
        use_kinematic: ArrayBool,
        rivers_gdf: gpd.GeoDataFrame,
        shape_exponent: ArrayFloat32,
        bankfull_depth_m: ArrayFloat32,
        levee_depth_m: ArrayFloat32,
        floodplain_side_slope_m_per_m: ArrayFloat32,
        floodplain_profile_widths_m: TwoDArrayFloat32,
        floodplain_dead_storage_areas_m2: TwoDArrayFloat32,
        waterbody_lake_area: ArrayFloat32,
        waterbody_lake_factor: ArrayFloat32,
        waterbody_outflow_height: ArrayFloat32,
        waterbody_outflow_bed_elev: ArrayFloat32,
        river_storage_alpha: ArrayFloat32,
        river_storage_beta: ArrayFloat32,
        stream_width_m: ArrayFloat32,
        stream_bankfull_depth_m: ArrayFloat32,
        stream_floodplain_width_m: ArrayFloat32,
        stream_floodplain_conveyance: ArrayFloat32,
        in_spinup: bool,
        min_slope: float = 1e-4,
        max_threads: int | None = None,
    ) -> None:
        """Initializes the LocalInertial router object.

        Args:
            dt: Model time step duration (seconds).
            river_network: pyflwdir river network raster detailing topological connections.
            river_length: Channel length per cell (meters).
            river_width: Channel width per cell (meters).
            waterbody_ids: Map of waterbody IDs per cell (-1 if absent).
            river_ids: Map of river reach IDs corresponding to the vector network.
            is_waterbody_outflow: Boolean mask locating waterbody outlets.
            retention_max_storage_m3: Maximum storage capacity per retention basin (m³).
            retention_node_id: Identifier map linking cells to retention basins.
            controlled_retention: Flag defining controlled vs uncontrolled retention dynamics.
            retention_basin_release_threshold_factor: Release threshold factor for retention basins.
            bankfull_river_elevation_m: Bank elevation above datum (meters): the river water
                surface of the DEM, taken as the bankfull water level. The bed of local inertial
                river reaches lies one bankfull depth below it (see get_channel_bed_elevation).
            manning_n: Manning roughness coefficient per reach (s/m^(1/3)).
            floodplain_manning_n: Manning roughness coefficient of the floodplain per reach (s/m^(1/3)).
            use_kinematic: Boolean flag selecting kinematic (True) vs inertial (False) routing per cell.
            rivers_gdf: Vector GeoDataFrame containing river geometry attributes.
            shape_exponent: Power-law cross-sectional shape exponent per reach (dimensionless).
            bankfull_depth_m: Bankfull channel depth before floodplain spilling (meters).
            levee_depth_m: Levee crest depth above the channel bed per reach (meters); equals
                bankfull depth where there are no levees.
            floodplain_side_slope_m_per_m: Valley side-slope ratio z (m/m horizontal:vertical).
            waterbody_lake_area: Surface area of each waterbody (m²).
            floodplain_profile_widths_m: 10-point cross-sectional top widths at fixed depth levels (meters):
                top width and floodplain flow section.
            floodplain_dead_storage_areas_m2: Cumulative dead storage of depressions behind
                sills at the 10 depth levels (m² of cross-section), added to the storage
                of the width profile for volume and stage.
            waterbody_lake_factor: Rating curve multiplier factor for lake outflow calculation.
            waterbody_outflow_height: Sill/outflow height above channel bed for each waterbody (meters).
            waterbody_outflow_bed_elev: Channel bed elevation at each waterbody outlet (meters).
            river_storage_alpha: Kinematic wave alpha parameter per reach (s^beta / m^(3*beta - 1)).
            river_storage_beta: Kinematic wave beta parameter per reach (dimensionless).
            stream_width_m: Bankfull channel width for the kinematic wave (meters).
            stream_bankfull_depth_m: Bankfull depth for the kinematic wave (meters); infinite without a valley floor.
            stream_floodplain_width_m: Valley floor width next to the channel for the kinematic wave (meters).
            stream_floodplain_conveyance: Conveyance coefficient of the valley floor (m^(4/3)/s); zero without one.
            min_slope: Minimum allowable slope for ocean/pit boundary boundaries (dimensionless).
            in_spinup: Whether the model is in spinup mode.
            max_threads: Maximum number of parallel threads for local inertial routing (None for auto-detection).

        Raises:
            KeyError: If a local inertial pit reach has a river ID not found in rivers_gdf.
            ValueError: If input configurations or array dimensions are invalid.
        """
        if dt <= 0:
            raise ValueError("dt must be greater than 0")
        self.dt = dt
        self.in_spinup = in_spinup
        self.retention_basin_release_threshold_factor = np.float32(
            retention_basin_release_threshold_factor
        )

        mapper: ArrayInt32 = np.full(river_network.size + 1, -1, dtype=np.int32)
        indices_init: ArrayInt64 = np.arange(river_network.size, dtype=np.int32)[
            river_network.mask
        ]
        mapper[indices_init] = np.arange(indices_init.size, dtype=np.int32)

        river_network.order_cells(method="walk")
        upstream_matrix: ArrayInt32 = pyflwdir.core.upstream_matrix(
            river_network.idxs_ds,
        )

        self.idxs_up_to_downstream: ArrayInt32 = river_network.idxs_seq[::-1]
        self.upstream_matrix_from_up_to_downstream: TwoDArrayInt32 = mapper[
            upstream_matrix[self.idxs_up_to_downstream]
        ]
        self.idxs_up_to_downstream = mapper[self.idxs_up_to_downstream]

        is_pit: ArrayBool = np.zeros_like(self.idxs_up_to_downstream, dtype=bool)
        is_pit[mapper[river_network.idxs_pit]] = True

        if is_waterbody_outflow is None:
            raise ValueError(
                "is_waterbody_outflow must be provided if waterbody_id is provided"
            )
        if waterbody_ids.shape != self.idxs_up_to_downstream.shape:
            raise ValueError("waterbody_ids shape must match network size")
        self.waterbody_ids: ArrayInt32 = waterbody_ids

        if is_waterbody_outflow.shape != self.idxs_up_to_downstream.shape:
            raise ValueError("is_waterbody_outflow shape must match network size")
        if not (
            np.bincount(
                self.waterbody_ids[self.waterbody_ids != -1],
                weights=is_waterbody_outflow[self.waterbody_ids != -1],
            )
            == 1
        ).all():
            raise ValueError(
                "Each active waterbody must have exactly one outflow point"
            )

        self.river_length = river_length
        self.river_width = river_width
        self.bank_elevation: ArrayFloat32 = bankfull_river_elevation_m.astype(
            np.float32
        )
        self.retention_max_storage_m3 = retention_max_storage_m3
        self.controlled_retention = controlled_retention
        self.bankfull_depth = bankfull_depth_m
        self.levee_depth = levee_depth_m.astype(np.float32)

        n_nodes_total = is_pit.size
        is_ocean_pit_orig = np.zeros(n_nodes_total, dtype=np.bool_)
        pit_slope_orig = np.zeros(n_nodes_total, dtype=np.float32)

        for node_idx in range(n_nodes_total):
            if (
                is_pit[node_idx]
                and not use_kinematic[node_idx]
                and self.waterbody_ids[node_idx] == -1
            ):
                river_id: int = int(river_ids[node_idx])
                if river_id not in rivers_gdf.index:
                    raise KeyError(
                        f"Value with index {node_idx} has river ID {river_id}, which was not found in rivers_gdf."
                    )
                row = rivers_gdf.loc[river_id]
                ds_id: int = row["downstream_ID"]
                is_ocean_pit_orig[node_idx] = bool(ds_id == -1)
                pit_slope_orig[node_idx] = np.float32(max(row["slope"], min_slope))

        unmasked_ds: ArrayInt32 = river_network.idxs_ds[indices_init]
        ds_node_orig: ArrayInt32 = mapper[unmasked_ds]
        ds_node_orig[is_pit] = -1

        self._ds_node_orig: ArrayInt32 = ds_node_orig
        self._is_channel: ArrayBool = ~use_kinematic & (self.waterbody_ids == -1)
        if not np.isfinite(self.bankfull_depth[self._is_channel]).all():
            raise ValueError(
                "Bankfull depth must be finite in all river channel cells."
            )
        self.bed_elevation: ArrayFloat32 = get_channel_bed_elevation(
            bank_elevation_m=self.bank_elevation,
            bankfull_depth_m=self.bankfull_depth.astype(np.float32),
            is_channel=self._is_channel,
            is_waterbody=self.waterbody_ids != -1,
            downstream_idx=ds_node_orig.astype(np.int32),
            upstream_to_downstream=self.idxs_up_to_downstream.astype(np.int32),
        )

        has_ds: ArrayBool = ds_node_orig != -1
        # Channels do not rise downstream; streams without a channel only pass their
        # flow into the river (see get_channel_bed_elevation).
        is_routed_river_reach: ArrayBool = (
            has_ds
            & self._is_channel
            & (self.waterbody_ids == -1)
            & (self.waterbody_ids[ds_node_orig] == -1)
        )
        assert np.all(
            self.bed_elevation[is_routed_river_reach]
            >= self.bed_elevation[ds_node_orig[is_routed_river_reach]]
        ), "Bed elevation must decrease or be flat downstream along the river network."

        n_up_nodes: int = self.upstream_matrix_from_up_to_downstream.shape[0]
        sorted_idxs: ArrayInt32 = np.empty(n_up_nodes, dtype=np.int32)

        # Categorize all network nodes in a single topological pass:
        # kinematic headwaters, connected kinematic reaches, inertial reaches, and waterbodies.
        kin_headwaters: list[int] = []
        kin_connected: list[int] = []
        inertial_nodes_orig: list[int] = []
        waterbody_nodes: list[int] = []

        for i in range(n_up_nodes):
            node: int = int(self.idxs_up_to_downstream[i])
            if waterbody_ids[node] != -1:
                waterbody_nodes.append(node)
            elif use_kinematic[node]:
                if self.upstream_matrix_from_up_to_downstream[i, 0] == -1:
                    kin_headwaters.append(node)
                else:
                    kin_connected.append(node)
            else:
                inertial_nodes_orig.append(node)

        # The kinematic reaches are stored tree by tree, so that parts of whole trees
        # are contiguous ranges that are routed in parallel (see order_kinematic_trees).
        # Within a tree the headwaters come first, then the other reaches in topological
        # order: a reach lies before the reach it drains into. This order fixes the
        # order in which inflows are added up at confluences and in waterbodies.
        kinematic_nodes: ArrayInt32 = np.array(
            kin_headwaters + kin_connected, dtype=np.int32
        )
        n_kinematic: int = kinematic_nodes.size
        kinematic_position: ArrayInt32 = np.full(n_up_nodes, -1, dtype=np.int32)
        kinematic_position[kinematic_nodes] = np.arange(n_kinematic, dtype=np.int32)
        ds_of_kinematic: ArrayInt32 = ds_node_orig[kinematic_nodes]
        kinematic_tree_order: ArrayInt32
        kin_part_offsets: ArrayInt32
        kinematic_tree_order, kin_part_offsets = order_kinematic_trees(
            ds_reach=np.where(
                ds_of_kinematic != -1,
                kinematic_position[np.maximum(ds_of_kinematic, 0)],
                -1,
            ).astype(np.int32),
            n_parts=KINEMATIC_TREE_PARTS,
        )
        sorted_idxs[:n_kinematic] = kinematic_nodes[kinematic_tree_order]

        # Order inertial reaches along continuous downstream paths for sequential memory access
        inertial_set: set[int] = set(inertial_nodes_orig)
        in_degree: dict[int, int] = {node: 0 for node in inertial_nodes_orig}
        for node in inertial_nodes_orig:
            ds = int(ds_node_orig[node])
            if ds in in_degree:
                in_degree[ds] += 1

        visited: set[int] = set()
        chained_inertial_nodes: list[int] = []
        for node in inertial_nodes_orig:
            if in_degree[node] == 0:
                curr: int = node
                while curr in inertial_set and curr not in visited:
                    visited.add(curr)
                    chained_inertial_nodes.append(curr)
                    curr = int(ds_node_orig[curr])

        for node in inertial_nodes_orig:
            if node not in visited:
                curr = node
                while curr in inertial_set and curr not in visited:
                    visited.add(curr)
                    chained_inertial_nodes.append(curr)
                    curr = int(ds_node_orig[curr])

        n_inertial: int = len(chained_inertial_nodes)
        sorted_idxs[n_kinematic : n_kinematic + n_inertial] = chained_inertial_nodes
        sorted_idxs[n_kinematic + n_inertial :] = waterbody_nodes

        node_to_orig_i: ArrayInt32 = np.empty(n_up_nodes, dtype=np.int32)
        node_to_orig_i[self.idxs_up_to_downstream] = np.arange(
            n_up_nodes, dtype=np.int32
        )
        sorted_orig_i: ArrayInt32 = node_to_orig_i[sorted_idxs]

        inv_idxs: ArrayInt32 = np.full(n_up_nodes, -1, dtype=np.int32)
        inv_idxs[sorted_idxs] = np.arange(n_up_nodes, dtype=np.int32)

        self.sorted_idxs: ArrayInt32 = sorted_idxs
        self.inv_idxs: ArrayInt32 = inv_idxs
        self.n_kinematic: int = n_kinematic
        self.n_inertial: int = n_inertial
        self.max_threads: int | None = max_threads
        self._n_threads: int = determine_optimal_inertial_threads(
            n_inertial=self.n_inertial,
            max_threads=max_threads,
        )

        # Sliced topological parameters
        river_length_perm: ArrayFloat32 = self.river_length[sorted_idxs]
        self._river_width: ArrayFloat32 = self.river_width[sorted_idxs]
        self._bankfull_depth: ArrayFloat32 = self.bankfull_depth[sorted_idxs]
        self._levee_depth: ArrayFloat32 = self.levee_depth[sorted_idxs]
        bed_elevation_perm: ArrayFloat32 = self.bed_elevation[sorted_idxs]
        use_kinematic_perm: ArrayBool = use_kinematic[sorted_idxs]
        is_pit_perm: ArrayBool = is_pit[sorted_idxs]
        self._is_ocean_pit: ArrayBool = is_ocean_pit_orig[sorted_idxs]
        self._pit_slope: ArrayFloat32 = pit_slope_orig[sorted_idxs]
        waterbody_ids_perm: ArrayInt32 = self.waterbody_ids[sorted_idxs]
        self._river_ids: ArrayInt32 = river_ids[sorted_idxs]
        is_waterbody_outflow_perm: ArrayBool = is_waterbody_outflow[sorted_idxs]
        retention_node_id_perm: ArrayInt32 = retention_node_id[sorted_idxs]

        inertial_start: int = self.n_kinematic
        inertial_end: int = self.n_kinematic + self.n_inertial
        self._shape_exponent_inertial: ArrayFloat32 = shape_exponent[
            sorted_idxs[inertial_start:inertial_end]
        ].astype(np.float32)
        self._floodplain_side_slope_inertial_m_per_m: ArrayFloat32 = (
            floodplain_side_slope_m_per_m[
                sorted_idxs[inertial_start:inertial_end]
            ].astype(np.float32)
        )
        self._floodplain_profile_widths_inertial: TwoDArrayFloat32 = (
            floodplain_profile_widths_m[
                sorted_idxs[inertial_start:inertial_end]
            ].astype(np.float32)
        )
        if floodplain_dead_storage_areas_m2.shape != floodplain_profile_widths_m.shape:
            raise ValueError(
                "floodplain_dead_storage_areas_m2 must have the shape of "
                "floodplain_profile_widths_m."
            )
        self._floodplain_dead_storage_inertial: TwoDArrayFloat32 = (
            floodplain_dead_storage_areas_m2[
                sorted_idxs[inertial_start:inertial_end]
            ].astype(np.float32)
        )
        manning_n_inertial: ArrayFloat32 = manning_n[
            sorted_idxs[inertial_start:inertial_end]
        ].astype(np.float32)
        self._manning_n_sq_inertial: ArrayFloat32 = (
            manning_n_inertial * manning_n_inertial
        )
        self._floodplain_manning_n_inertial: ArrayFloat32 = floodplain_manning_n[
            sorted_idxs[inertial_start:inertial_end]
        ].astype(np.float32)

        ds_perm: ArrayInt32 = ds_node_orig[sorted_idxs]
        ds_node: ArrayInt32 = np.where(
            ds_perm != -1, inv_idxs[np.maximum(ds_perm, 0)], -1
        )

        up_perm: TwoDArrayInt32 = self.upstream_matrix_from_up_to_downstream[
            sorted_orig_i, :
        ]
        upstream_matrix: TwoDArrayInt32 = np.where(
            up_perm != -1, inv_idxs[np.maximum(up_perm, 0)], -1
        )

        self._pit_indices: ArrayInt32 = np.where(
            is_pit_perm[: self.n_kinematic + self.n_inertial]
        )[0].astype(np.int32)
        wb_outflow_indices: ArrayInt32 = np.where(is_waterbody_outflow_perm)[0].astype(
            np.int32
        )

        n_wb: int = int(is_waterbody_outflow.sum())
        self.n_wb: int = n_wb
        n_ret: int = retention_max_storage_m3.size
        assert controlled_retention.size == n_ret, (
            f"controlled_retention size ({controlled_retention.size}) must match "
            f"retention_max_storage_m3 size ({n_ret})."
        )

        self._river_length_inertial: ArrayFloat32 = river_length_perm[
            inertial_start:inertial_end
        ]
        self._bed_elevation_inertial: ArrayFloat32 = bed_elevation_perm[
            inertial_start:inertial_end
        ]
        self._ds_node_perm: ArrayInt32 = ds_node
        self._river_length_perm: ArrayFloat32 = river_length_perm
        self._is_pit_perm: ArrayBool = is_pit_perm
        routing_topo: RoutingTopology = build_routing_topology(
            n_kinematic=self.n_kinematic,
            n_inertial=self.n_inertial,
            kin_part_offsets=kin_part_offsets,
            upstream_matrix=upstream_matrix,
            ds_node=ds_node,
            bed_elevation_perm=bed_elevation_perm,
            river_length_perm=river_length_perm,
            is_pit_perm=is_pit_perm,
            is_ocean_pit_perm=self._is_ocean_pit,
            pit_slope_perm=self._pit_slope,
            waterbody_ids_perm=waterbody_ids_perm,
            use_kinematic_perm=use_kinematic_perm,
            is_waterbody_outflow_perm=is_waterbody_outflow_perm,
            retention_node_id_perm=retention_node_id_perm,
            wb_outflow_indices=wb_outflow_indices,
            river_storage_alpha_kin=river_storage_alpha[
                self.sorted_idxs[: self.n_kinematic]
            ].astype(np.float32),
            river_storage_beta_kin=river_storage_beta[
                self.sorted_idxs[: self.n_kinematic]
            ].astype(np.float32),
            stream_width_kin=stream_width_m[
                self.sorted_idxs[: self.n_kinematic]
            ].astype(np.float32),
            bankfull_depth_kin=stream_bankfull_depth_m[
                self.sorted_idxs[: self.n_kinematic]
            ].astype(np.float32),
            floodplain_width_kin=stream_floodplain_width_m[
                self.sorted_idxs[: self.n_kinematic]
            ].astype(np.float32),
            floodplain_conveyance_kin=stream_floodplain_conveyance[
                self.sorted_idxs[: self.n_kinematic]
            ].astype(np.float32),
        )

        self._routing_topology: RoutingTopology = routing_topo
        self._topology: InertialTopology = routing_topo.topology
        self._kinematic_topology: KinematicTopology = routing_topo.kinematic_topology
        self._inertial_boundary_outflow_k: ArrayInt32 = (
            routing_topo.inertial_boundary_outflow_k
        )
        self._wb_links: WaterbodyLinks = routing_topo.waterbody_links
        self._ret_links: RetentionLinks = routing_topo.retention_links
        self._team_schedule: TeamSchedule = build_team_schedule(
            topology=self._topology,
            waterbody_links=self._wb_links,
            retention_links=self._ret_links,
            n_waterbodies=n_wb,
            n_retention_basins=n_ret,
        )
        # Small domains run on a team of one thread.
        self._team_ranges: TeamRanges = new_team_ranges(
            topology=self._topology,
            schedule=self._team_schedule,
            n_threads=(
                self._n_threads if n_inertial >= INERTIAL_PARALLEL_THRESHOLD else 1
            ),
        )
        # Kinematic reaches draining into an inertial reach.
        self._kin_to_inertial: ArrayInt32 = np.unique(
            self._kinematic_topology.inertial_up_kin_indices
        ).astype(np.int32)
        self._kin_to_inertial_state: ArrayFloat32 = np.empty(
            self._kin_to_inertial.size, dtype=np.float32
        )

        self._compute_static_geometry()

        self._river_storage_perm: ArrayFloat64 = np.empty(n_up_nodes, dtype=np.float64)
        self._discharge_prev_perm: ArrayFloat32 = np.empty(n_up_nodes, dtype=np.float32)
        self._sideflow_perm: ArrayFloat32 = np.empty(n_up_nodes, dtype=np.float32)
        self._evaporation_perm: ArrayFloat32 = np.empty(n_up_nodes, dtype=np.float32)
        self._transmission_loss_perm: ArrayFloat32 = np.empty(
            n_up_nodes, dtype=np.float32
        )
        self._over_abstraction_perm: ArrayFloat32 = np.empty(
            n_up_nodes, dtype=np.float32
        )
        self._actual_evaporation_perm: ArrayFloat32 = np.empty(
            n_up_nodes, dtype=np.float32
        )
        self._actual_trans_loss_perm: ArrayFloat32 = np.empty(
            n_up_nodes, dtype=np.float32
        )
        self._updated_discharge_perm: ArrayFloat32 = np.empty(
            n_up_nodes, dtype=np.float32
        )
        # End-of-timestep discharge: the momentum state carried to the next timestep
        # (as opposed to the timestep-mean discharge in _updated_discharge_perm).
        self._discharge_state_perm: ArrayFloat32 = np.empty(
            n_up_nodes, dtype=np.float32
        )

        # Persistent inertial slice views avoiding per-timestep slicing overhead
        self._river_storage_inertial: ArrayFloat64 = self._river_storage_perm[
            inertial_start:inertial_end
        ]
        self._discharge_prev_inertial: ArrayFloat32 = self._discharge_prev_perm[
            inertial_start:inertial_end
        ]
        self._sideflow_inertial: ArrayFloat32 = self._sideflow_perm[
            inertial_start:inertial_end
        ]
        self._evaporation_inertial: ArrayFloat32 = self._evaporation_perm[
            inertial_start:inertial_end
        ]
        self._transmission_loss_inertial: ArrayFloat32 = self._transmission_loss_perm[
            inertial_start:inertial_end
        ]
        self._over_abs_inertial: ArrayFloat32 = self._over_abstraction_perm[
            inertial_start:inertial_end
        ]
        self._actual_evap_inertial: ArrayFloat32 = self._actual_evaporation_perm[
            inertial_start:inertial_end
        ]
        self._actual_trans_loss_inertial: ArrayFloat32 = self._actual_trans_loss_perm[
            inertial_start:inertial_end
        ]
        self._updated_discharge_inertial: ArrayFloat32 = self._updated_discharge_perm[
            inertial_start:inertial_end
        ]

        # Buffer holding both reach stages and lake stages
        self._stage_buf: ArrayFloat32 = np.empty(n_inertial + n_wb, dtype=np.float32)

        self._substep_buffers: SubstepBuffers = SubstepBuffers(
            stage_buf=self._stage_buf,
            min_dt_buf=np.empty(n_inertial, dtype=np.float32),
            flow_magnitude_buf=np.empty(n_inertial, dtype=np.float32),
            hydraulic_depth_buf=np.empty(n_inertial, dtype=np.float32),
            wb_release_volume_substep=np.empty(n_inertial, dtype=np.float32),
            total_flow_rate_buf=np.empty(n_inertial, dtype=np.float32),
            discharge_vol_sum_inertial=np.empty(n_inertial, dtype=np.float32),
            retention_inflow_limit_sub_buf=np.empty(n_ret, dtype=np.float64),
            retention_max_outflow_limit_sub_buf=np.empty(n_ret, dtype=np.float64),
            wb_outflow_avail_buf=np.empty(n_wb, dtype=np.float64),
            wb_extra_lateral_accum_m3=np.zeros(n_inertial, dtype=np.float64),
            terminal_wb_outflow_accum_m3=np.zeros(1, dtype=np.float32),
            substep_discharge_inertial=np.empty(n_inertial, dtype=np.float32),
            kinematic_inflow_rate_inertial=np.empty(n_inertial, dtype=np.float32),
        )

        self._waterbody_inflow_perm: ArrayFloat32 = np.empty(n_wb, dtype=np.float32)
        self._waterbody_outflow_m3: ArrayFloat32 = np.empty(n_wb, dtype=np.float32)
        self._prescribed_outflow_m3: ArrayFloat32 = np.empty(n_wb, dtype=np.float32)
        self._retention_inflow_perm: ArrayFloat32 = np.empty(n_ret, dtype=np.float32)
        self._retention_outflow_perm: ArrayFloat32 = np.empty(n_ret, dtype=np.float32)

        if waterbody_lake_area.size != n_wb:
            raise ValueError(
                f"waterbody_lake_area size ({waterbody_lake_area.size}) must match number of waterbodies ({n_wb})."
            )
        if waterbody_lake_factor.size != n_wb:
            raise ValueError(
                f"waterbody_lake_factor size ({waterbody_lake_factor.size}) must match number of waterbodies ({n_wb})."
            )
        if waterbody_outflow_height.size != n_wb:
            raise ValueError(
                f"waterbody_outflow_height size ({waterbody_outflow_height.size}) must match number of waterbodies ({n_wb})."
            )
        if waterbody_outflow_bed_elev.size != n_wb:
            raise ValueError(
                f"waterbody_outflow_bed_elev size ({waterbody_outflow_bed_elev.size}) must match number of waterbodies ({n_wb})."
            )

        self._wb_lake_area: ArrayFloat32 = waterbody_lake_area.astype(np.float32)
        self._wb_lake_factor: ArrayFloat32 = waterbody_lake_factor.astype(np.float32)
        self._wb_outflow_height: ArrayFloat32 = waterbody_outflow_height.astype(
            np.float32
        )
        self._wb_outflow_bed_elev: ArrayFloat32 = waterbody_outflow_bed_elev.astype(
            np.float32
        )

        self._discharge_out: ArrayFloat32 = np.empty(n_up_nodes, dtype=np.float32)
        self._discharge_state_out: ArrayFloat32 = np.empty(n_up_nodes, dtype=np.float32)
        self._actual_evap_out: ArrayFloat32 = np.empty(n_up_nodes, dtype=np.float32)
        self._actual_trans_loss_out: ArrayFloat32 = np.empty(
            n_up_nodes, dtype=np.float32
        )
        self._over_abs_out: ArrayFloat32 = np.empty(n_up_nodes, dtype=np.float32)

    def initialize_stage(
        self,
        water_stage_m: ArrayFloat32 | None = None,
        river_storage_m3: ArrayFloat64 | None = None,
        waterbody_storage_m3: ArrayFloat64 | None = None,
        already_permuted: bool = False,
        in_spinup: bool | None = None,
    ) -> None:
        """Initialize the persistent stage buffer from water stage or storage.

        Args:
            water_stage_m: Optional water surface elevation array in model grid ordering (meters).
            river_storage_m3: Optional river reach storage array (m³).
            waterbody_storage_m3: Optional waterbody storage array (m³).
            already_permuted: Whether input arrays are already in topological ordering.
            in_spinup: Optional flag indicating spinup mode; if None, defaults to self.in_spinup.

        Raises:
            ValueError: If waterbody storage is missing when waterbodies exist.
        """
        inertial_start: int = self.n_kinematic

        if river_storage_m3 is not None:
            if already_permuted:
                self._river_storage_perm[:] = river_storage_m3
            else:
                self._river_storage_perm[:] = river_storage_m3[self.sorted_idxs]
        else:
            self._river_storage_perm[:] = 0.0

        inertial_end: int = inertial_start + self.n_inertial
        if water_stage_m is not None:
            if already_permuted:
                self._stage_buf[: self.n_inertial] = water_stage_m[
                    inertial_start:inertial_end
                ]
            else:
                self._stage_buf[: self.n_inertial] = water_stage_m[
                    self.sorted_idxs[inertial_start:inertial_end]
                ]
        else:
            # Compute stage directly from storage to ensure strict numerical consistency with geometry
            _compute_stage_from_storage_inertial(
                self.n_inertial,
                self._river_storage_perm[inertial_start:inertial_end],
                self._geometry.geom_inbank,
                self._stage_buf,
                self._geometry.geom_floodplain_areas,
                self._geometry.geom_floodplain_widths,
            )

        if self.n_wb > 0:
            if waterbody_storage_m3 is None:
                raise ValueError("waterbody_storage_m3 must be provided when n_wb > 0")
            depth_from_bottom: ArrayFloat32 = (
                waterbody_storage_m3.astype(np.float32) / self._wb_lake_area
            )
            bottom_elevation: ArrayFloat32 = (
                self._wb_outflow_bed_elev - self._wb_outflow_height
            )
            self._stage_buf[self.n_inertial : self.n_inertial + self.n_wb] = (
                bottom_elevation + depth_from_bottom
            )

        check_spinup: bool = self.in_spinup if in_spinup is None else in_spinup
        if check_spinup and self.n_inertial > 0:
            internal_inertial_mask: ArrayBool = (
                self._topology.ds_boundary_type == BOUNDARY_INTERNAL
            )
            if np.any(internal_inertial_mask):
                k_up: ArrayInt32 = np.where(internal_inertial_mask)[0].astype(np.int32)
                k_ds: ArrayInt32 = self._topology.ds_inertial_k[k_up]

                stage_diff: ArrayFloat32 = self._stage_buf[k_ds] - self._stage_buf[k_up]
                adverse_mask: ArrayBool = stage_diff > np.float32(0.0)

                assert not np.any(adverse_mask), (
                    f"Found {np.sum(adverse_mask)} internal reaches where initial downstream stage exceeds upstream stage. "
                    f"Max adverse difference: {np.max(stage_diff):.2f} m. "
                    f"Worst node index: {self.sorted_idxs[inertial_start + k_up[np.argmax(stage_diff)]]}"
                )

    def get_water_stage(
        self,
        out: ArrayFloat32 | None = None,
    ) -> ArrayFloat32:
        """Returns the current water surface elevation for all grid reaches.

        Args:
            out: Optional pre-allocated output array in grid order (meters).

        Returns:
            Water surface elevation array in model grid ordering (meters).
        """
        n_cells: int = len(self.river_length)
        stage_out: ArrayFloat32 = (
            np.empty(n_cells, dtype=np.float32) if out is None else out
        )

        _scatter_water_stage(
            sorted_idxs=self.sorted_idxs,
            n_kinematic=self.n_kinematic,
            n_inertial=self.n_inertial,
            n_wb=self.n_wb,
            waterbody_ids=self.waterbody_ids,
            bed_elevation=self.bed_elevation,
            stage_buf=self._stage_buf,
            stage_out=stage_out,
        )

        return stage_out

    def _compute_static_geometry(self) -> None:
        """Precomputes reach-static channel cross-sections, thresholds, and CFL parameters."""
        inertial_start: int = self.n_kinematic
        inertial_end: int = self.n_kinematic + self.n_inertial
        river_width_inertial: ArrayFloat32 = self._river_width[
            inertial_start:inertial_end
        ]
        bankfull_depth_inertial: ArrayFloat32 = self._bankfull_depth[
            inertial_start:inertial_end
        ]
        levee_depth_inertial: ArrayFloat32 = self._levee_depth[
            inertial_start:inertial_end
        ]
        self._geometry: InertialGeometry = build_inertial_geometry(
            river_length=self._river_length_inertial,
            river_width=river_width_inertial,
            shape_exponent=self._shape_exponent_inertial,
            bankfull_depth=bankfull_depth_inertial,
            bed_elevation=self._bed_elevation_inertial,
            floodplain_side_slope_m_per_m=self._floodplain_side_slope_inertial_m_per_m,
            floodplain_profile_widths=self._floodplain_profile_widths_inertial,
            floodplain_dead_storage_areas=self._floodplain_dead_storage_inertial,
            ds_bed_elevation=self._topology.ds_bed_elevation,
            interface_bed_elevation_max=self._routing_topology.interface_bed_elev_max,
            manning_n_sq=self._manning_n_sq_inertial,
            floodplain_manning_n=self._floodplain_manning_n_inertial,
            inv_dx_interface=self._routing_topology.inv_dx_interface,
            pit_slope=self._pit_slope[inertial_start:inertial_end],
            levee_depth=levee_depth_inertial,
        )

    def _describe_non_finite_kinematic_reaches(
        self,
        waterbody_storage_m3: ArrayFloat64,
        outflow_per_waterbody_m3: ArrayFloat32,
        retention_storage_m3: ArrayFloat32,
        max_reaches: int = 10,
    ) -> str:
        """Describe the kinematic reaches whose new discharge is not finite.

        A non-finite discharge in one reach can come from its own parameters, its
        state, its upstream inflow, a waterbody that releases into it or a retention
        basin. The kinematic step does not keep these per reach, so they are collected
        here after the step, to make the error message enough to find the cause
        (several of these failures only occur after many simulated years).

        Notes:
            Called after the kinematic step: the river storage of the reach is the
            updated one, and the waterbody inflow buffer of the reach was already used.

        Args:
            waterbody_storage_m3: Storage per waterbody after the release (m³).
            outflow_per_waterbody_m3: Prescribed outflow volume per waterbody of this
                timestep, NaN for lakes that release through their weir (m³).
            retention_storage_m3: Storage per retention basin (m³).
            max_reaches: Largest number of reaches that are described.

        Returns:
            A multi-line description, starting with a newline.
        """
        kin: KinematicTopology = self._kinematic_topology
        updated_discharge_kinematic: ArrayFloat32 = self._updated_discharge_perm[
            : self.n_kinematic
        ]
        bad_reaches: np.ndarray = np.flatnonzero(
            ~np.isfinite(updated_discharge_kinematic)
        )
        lines: list[str] = []
        for reach in bad_reaches[:max_reaches]:
            reach_index: int = int(reach)
            # Waterbodies that release directly into this reach.
            source_waterbodies: np.ndarray = np.asarray(kin.wb_to_kin_wb_id)[
                np.asarray(kin.wb_to_kin_target_reach) == reach_index
            ]
            upstream_reaches: np.ndarray = np.flatnonzero(
                np.asarray(kin.kin_ds_reach) == reach_index
            )
            retention_id: int = int(kin.retention_node_id[reach_index])
            lines.append(
                f"kinematic reach {reach_index} (grid cell {int(self.sorted_idxs[reach_index])}): "
                f"new discharge {updated_discharge_kinematic[reach_index]}, "
                f"previous discharge {self._discharge_prev_perm[reach_index]} m3/s, "
                f"upstream inflow {kin.kin_inflow_m3_s[reach_index]} m3/s from {upstream_reaches.size} reaches "
                f"(previous discharge of those: {self._discharge_prev_perm[upstream_reaches[:5]].tolist()}), "
                f"sideflow {self._sideflow_perm[reach_index]} m3, "
                f"evaporation {self._evaporation_perm[reach_index]} m3, "
                f"transmission loss {self._transmission_loss_perm[reach_index]} m3, "
                f"storage after step {self._river_storage_perm[reach_index]} m3, "
                f"alpha {kin.river_storage_alpha[reach_index]}, beta {kin.river_storage_beta[reach_index]}, "
                f"length {kin.river_length[reach_index]} m, width {kin.stream_width[reach_index]} m, "
                f"bankfull depth {kin.bankfull_depth[reach_index]} m, "
                f"floodplain width {kin.floodplain_width[reach_index]} m, "
                f"floodplain conveyance {kin.floodplain_conveyance[reach_index]}, "
                f"downstream reach {int(kin.kin_ds_reach[reach_index])}, "
                f"downstream waterbody {int(kin.kin_ds_waterbody_id[reach_index])}, "
                f"releasing waterbodies {source_waterbodies.tolist()} "
                f"(storage {np.asarray(waterbody_storage_m3)[source_waterbodies].tolist()} m3, "
                f"prescribed outflow {np.asarray(outflow_per_waterbody_m3)[source_waterbodies].tolist()} m3), "
                f"retention basin {retention_id}"
                + (
                    f" (storage {retention_storage_m3[retention_id]} m3)"
                    if retention_id != -1
                    else ""
                )
            )
        return "\n" + "\n".join(lines)

    def update_channel_geometry(
        self,
        river_width: ArrayFloat32,
        bankfull_depth_m: ArrayFloat32,
        levee_depth_m: ArrayFloat32,
        manning_n: ArrayFloat32,
    ) -> None:
        """Updates channel bankfull top width, depth, levee depth and roughness dynamically during simulation.

        Args:
            river_width: Updated channel bankfull top width (meters).
            bankfull_depth_m: Updated bankfull channel depth (meters).
            levee_depth_m: Updated levee crest depth above the channel bed (meters); equals
                bankfull depth where there are no levees.
            manning_n: Updated Manning roughness coefficient of the channel (s/m^(1/3)).
        """
        manning_n_inertial: ArrayFloat32 = manning_n[
            self.sorted_idxs[self.n_kinematic : self.n_kinematic + self.n_inertial]
        ].astype(np.float32)
        self._manning_n_sq_inertial = manning_n_inertial * manning_n_inertial
        self.river_width = river_width.astype(np.float32)
        self._river_width = self.river_width[self.sorted_idxs]
        self.bankfull_depth = bankfull_depth_m.astype(np.float32)
        self._bankfull_depth = self.bankfull_depth[self.sorted_idxs]
        self.levee_depth = levee_depth_m.astype(np.float32)
        self._levee_depth = self.levee_depth[self.sorted_idxs]
        self._set_bed_elevation()
        self._compute_static_geometry()

    def _set_bed_elevation(self) -> None:
        """Sets the riverbed from the bank elevation and the current bankfull depth.

        The river storage is the state, so the stages follow the new bed at the next stage
        computation.
        """
        self.bed_elevation = get_channel_bed_elevation(
            bank_elevation_m=self.bank_elevation,
            bankfull_depth_m=self.bankfull_depth.astype(np.float32),
            is_channel=self._is_channel,
            is_waterbody=self.waterbody_ids != -1,
            downstream_idx=self._ds_node_orig.astype(np.int32),
            upstream_to_downstream=self.idxs_up_to_downstream.astype(np.int32),
        )
        bed_elevation_perm: ArrayFloat32 = self.bed_elevation[self.sorted_idxs]
        self._bed_elevation_inertial = bed_elevation_perm[
            self.n_kinematic : self.n_kinematic + self.n_inertial
        ]
        ds_bed_elevation, interface_bed_elev_max = get_downstream_bed_elevation(
            n_kinematic=self.n_kinematic,
            n_inertial=self.n_inertial,
            ds_node=self._ds_node_perm,
            bed_elevation_perm=bed_elevation_perm,
            river_length_perm=self._river_length_perm,
            is_pit_perm=self._is_pit_perm,
            is_ocean_pit_perm=self._is_ocean_pit,
            pit_slope_perm=self._pit_slope,
        )
        self._topology = self._topology._replace(ds_bed_elevation=ds_bed_elevation)
        self._routing_topology = self._routing_topology._replace(
            topology=self._topology, interface_bed_elev_max=interface_bed_elev_max
        )

    def calculate_discharge_from_river_storage(
        self,
        river_storage: ArrayFloat64,
        river_storage_alpha: ArrayFloat32,
        river_storage_beta: ArrayFloat32,
        river_length: ArrayFloat32,
        waterbody_id: ArrayInt32,
    ) -> ArrayFloat32:
        """Calculates discharge from storage for all river reaches.

        Args:
            river_storage: River storage volume array (m³).
            river_storage_alpha: Storage equation alpha parameter.
            river_storage_beta: Storage equation beta parameter.
            river_length: Channel length (meters).
            waterbody_id: Waterbody ID map (-1 indicates regular channel).

        Returns:
            River discharge array (m³/s).
        """
        discharge: ArrayFloat32 = (
            np.maximum(river_storage, 0.0) / (river_storage_alpha * river_length)
        ) ** (1 / river_storage_beta)
        discharge[waterbody_id != -1] = np.nan
        return discharge

    def _time_centre_kinematic_inflow_to_inertial(self, dt_f32: np.float32) -> None:
        """Time-centres the outflow of kinematic reaches that drain into inertial reaches.

        The inertial reaches receive the kinematic inflow as a constant rate over the
        whole timestep. The end-of-timestep kinematic discharge would deliver a rising
        limb too early and a falling limb too late, so the inflow is the mean of the
        discharge at the start and end of the timestep, (Q_prev + Q_new) / 2. The
        kinematic reach storage is corrected for the difference to Q_new * dt, which the
        kinematic step removed, so mass is conserved; the centred outflow is limited to
        what the reach holds. The end-of-timestep discharge Q_new remains the state.

        Args:
            dt_f32: Routing timestep duration (seconds).
        """
        k: ArrayInt32 = self._kin_to_inertial
        if k.size == 0:
            return
        _time_centre_kinematic_outflow(
            reaches=k,
            dt=float(dt_f32),
            previous_discharge_m3_s=self._discharge_prev_perm,
            updated_discharge_m3_s=self._updated_discharge_perm,
            river_storage_m3=self._river_storage_perm,
            end_of_timestep_discharge_m3_s=self._kin_to_inertial_state,
        )

    def step(
        self,
        Q_prev_m3_s: ArrayFloat32,
        river_storage_m3: ArrayFloat64,
        sideflow_m3: ArrayFloat32,
        evaporation_m3: ArrayFloat32,
        transmission_loss_m3: ArrayFloat32,
        waterbody_storage_m3: ArrayFloat64,
        outflow_per_waterbody_m3: ArrayFloat32,
        retention_storage_m3: ArrayFloat32,
        retention_activation_threshold_m3_s: ArrayFloat32,
        already_permuted: bool = False,
    ) -> tuple[
        ArrayFloat32,
        ArrayFloat64,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat64,
        ArrayFloat32,
        np.float32,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
        ArrayFloat32,
    ]:
        """Executes a full macro-timestep routing update.

        Args:
            Q_prev_m3_s: Channel discharge at the end of the previous timestep, the
                momentum state returned as discharge_state_m3_s (m³/s).
            river_storage_m3: Total reach storage volume (m³).
            sideflow_m3: Lateral sideflow forcing volume per reach (m³).
            evaporation_m3: Potential evaporation volume per reach (m³).
            transmission_loss_m3: Potential river transmission loss volume per reach (m³).
            waterbody_storage_m3: Current waterbody storage volume (m³).
            outflow_per_waterbody_m3: Prescribed outflow volume per waterbody (m³).
            retention_storage_m3: Current storage volume per retention basin (m³).
            retention_activation_threshold_m3_s: Activation discharge threshold per basin (m³/s).
            already_permuted: If True, indicates input arrays are already permuted into topological order,
                bypassing gather and scatter overhead.

        Returns:
            A tuple containing:
                - Q_out_m3_s: Timestep-mean channel discharge (m³/s).
                - river_storage_m3: Updated river reach storage (m³).
                - actual_evap_m3: Actual evaporation volume per reach (m³).
                - actual_trans_loss_m3: Actual river transmission loss volume per reach (m³).
                - over_abs_m3: Deficit from unfulfilled abstractions (m³).
                - waterbody_storage_m3: Updated waterbody storage (m³).
                - waterbody_inflow_m3: Inflow volume per waterbody (m³).
                - outflow_at_pits_m3: Total outflow volume exiting through domain boundaries (m³).
                - retention_storage_m3: Updated storage volume per retention basin (m³).
                - retention_inflow_m3: Diverted inflow volume per retention basin (m³).
                - retention_outflow_m3: Released outflow volume per retention basin (m³).
                - waterbody_outflow_m3: Volume released per waterbody (m³).
                - discharge_state_m3_s: Channel discharge at the end of the timestep,
                  to be passed as Q_prev_m3_s in the next timestep (m³/s).

        Raises:
            ValueError: If non-finite values are encountered in input forcing or state arrays.
        """
        if __debug__:
            if not np.all(np.isfinite(river_storage_m3)):
                raise ValueError("Non-finite river_storage encountered in inputs.")
            if not np.all(np.isfinite(sideflow_m3)):
                raise ValueError("Non-finite sideflow encountered in inputs.")
            if not np.all(np.isfinite(evaporation_m3)):
                raise ValueError("Non-finite evaporation encountered in inputs.")

        if not already_permuted:
            _gather_inputs(
                self.sorted_idxs,
                Q_prev_m3_s,
                river_storage_m3,
                sideflow_m3,
                evaporation_m3,
                transmission_loss_m3,
                self._discharge_prev_perm,
                self._river_storage_perm,
                self._sideflow_perm,
                self._evaporation_perm,
                self._transmission_loss_perm,
            )
        else:
            self._discharge_prev_perm[:] = Q_prev_m3_s
            self._river_storage_perm[:] = river_storage_m3
            self._sideflow_perm[:] = sideflow_m3
            self._evaporation_perm[:] = evaporation_m3
            self._transmission_loss_perm[:] = transmission_loss_m3

        self._substep_buffers.wb_extra_lateral_accum_m3.fill(0.0)
        self._substep_buffers.terminal_wb_outflow_accum_m3.fill(0.0)

        inertial_start: int = self.n_kinematic
        inertial_end: int = self.n_kinematic + self.n_inertial
        if __debug__:
            storage_inertial_before: float = float(
                np.sum(self._river_storage_perm[inertial_start:inertial_end])
            )
            sideflow_inertial: float = float(
                np.sum(self._sideflow_perm[inertial_start:inertial_end])
            )

        # Working copy: releases handled once per timestep zero their prescribed
        # outflow so they are not released again in the inertial substeps.
        self._prescribed_outflow_m3[:] = outflow_per_waterbody_m3
        wb_coupling: WaterbodyCoupling = WaterbodyCoupling(
            storage_m3=waterbody_storage_m3,
            prescribed_outflow_m3=self._prescribed_outflow_m3,
            inflow_m3=self._waterbody_inflow_perm,
            outflow_m3=self._waterbody_outflow_m3,
            lake_area=self._wb_lake_area,
            lake_factor=self._wb_lake_factor,
            outflow_height=self._wb_outflow_height,
            outflow_bed_elev=self._wb_outflow_bed_elev,
            inertial_wb_ds_k=self._wb_links.inertial_wb_ds_k,
            inertial_wb_ds_id=self._wb_links.inertial_wb_ds_id,
            lake_outflow_target_k=self._wb_links.lake_outflow_target_k,
            lake_outflow_wb_id=self._wb_links.lake_outflow_wb_id,
            wb_to_wb_src_wb=self._wb_links.wb_to_wb_src_wb,
            wb_to_wb_tgt_wb=self._wb_links.wb_to_wb_tgt_wb,
            wb_terminal_wb_ids=self._wb_links.wb_terminal_wb_ids,
        )
        ret_coupling: RetentionCoupling = RetentionCoupling(
            storage_m3=retention_storage_m3,
            inflow_m3=self._retention_inflow_perm,
            outflow_m3=self._retention_outflow_perm,
            max_storage_m3=self.retention_max_storage_m3,
            inertial_retention_k=self._ret_links.inertial_retention_k,
            inertial_retention_id=self._ret_links.inertial_retention_id,
            controlled_retention=self.controlled_retention,
            activation_threshold_m3_s=retention_activation_threshold_m3_s,
            release_threshold_factor=self.retention_basin_release_threshold_factor,
        )

        dt_f32: np.float32 = np.float32(self.dt)
        inv_dt_f32: np.float32 = np.float32(1.0 / dt_f32)

        # The kinematic step sets these outputs for every kinematic reach; the
        # inertial substeps add to them.
        self._over_abstraction_perm[self.n_kinematic :].fill(0.0)
        self._actual_evaporation_perm[self.n_kinematic :].fill(0.0)
        self._actual_trans_loss_perm[self.n_kinematic :].fill(0.0)
        self._waterbody_inflow_perm.fill(0.0)
        self._waterbody_outflow_m3.fill(0.0)
        self._retention_inflow_perm.fill(0.0)
        self._retention_outflow_perm.fill(0.0)
        self._updated_discharge_perm[self.n_kinematic :].fill(0.0)
        self._substep_buffers.kinematic_inflow_rate_inertial.fill(0.0)

        n_other_start: int = self.n_kinematic + self.n_inertial
        self._updated_discharge_perm[n_other_start:] = np.nan

        _transfer_waterbody_outflows(
            wb=wb_coupling,
            kin=self._kinematic_topology,
            dt_f32=dt_f32,
            terminal_wb_outflow_accum_m3=self._substep_buffers.terminal_wb_outflow_accum_m3,
        )

        if self.n_kinematic > 0:
            n_not_finite: int = _run_kinematic_step(
                dt_f32=dt_f32,
                inv_dt_f32=inv_dt_f32,
                previous_discharge_m3_s=self._discharge_prev_perm,
                river_storage_m3=self._river_storage_perm,
                sideflow_m3=self._sideflow_perm,
                evaporation_m3=self._evaporation_perm,
                transmission_loss_m3=self._transmission_loss_perm,
                over_abstraction_m3=self._over_abstraction_perm,
                actual_evaporation_m3=self._actual_evaporation_perm,
                actual_transmission_loss_m3=self._actual_trans_loss_perm,
                updated_discharge_m3_s=self._updated_discharge_perm,
                kin=self._kinematic_topology,
                wb=wb_coupling,
                ret=ret_coupling,
            )
            if n_not_finite > 0:
                raise ValueError(
                    f"Non-finite discharge computed in {n_not_finite} kinematic wave reaches."
                    + self._describe_non_finite_kinematic_reaches(
                        waterbody_storage_m3=waterbody_storage_m3,
                        outflow_per_waterbody_m3=outflow_per_waterbody_m3,
                        retention_storage_m3=retention_storage_m3,
                    )
                )
            self._time_centre_kinematic_inflow_to_inertial(dt_f32)

        if self.n_inertial > 0:
            river_storage_m3_inertial: ArrayFloat64 = self._river_storage_inertial
            previous_discharge_m3_s_inertial: ArrayFloat32 = (
                self._discharge_prev_inertial
            )
            sideflow_m3_inertial: ArrayFloat32 = self._sideflow_inertial
            evaporation_m3_inertial: ArrayFloat32 = self._evaporation_inertial
            over_abstraction_m3_inertial: ArrayFloat32 = self._over_abs_inertial
            actual_evaporation_m3_inertial: ArrayFloat32 = self._actual_evap_inertial
            updated_discharge_m3_s_inertial: ArrayFloat32 = (
                self._updated_discharge_inertial
            )
            substep_discharge_inertial: ArrayFloat32 = (
                self._substep_buffers.substep_discharge_inertial
            )
            kinematic_inflow_rate_inertial: ArrayFloat32 = (
                self._substep_buffers.kinematic_inflow_rate_inertial
            )

            is_parallel_inertial: bool = self.n_inertial >= INERTIAL_PARALLEL_THRESHOLD
            if is_parallel_inertial:
                orig_threads: int = numba.get_num_threads()
                need_restore: bool = orig_threads != self._n_threads
                if need_restore:
                    numba.set_num_threads(self._n_threads)
            else:
                need_restore = False

            compute_cfl = (
                _compute_inertial_substeps_cfl_parallel
                if is_parallel_inertial
                else _compute_inertial_substeps_cfl_serial
            )
            try:
                diagnostics: RoutingStepDiagnostics = compute_cfl(
                    dt_f32=dt_f32,
                    inv_dt_f32=inv_dt_f32,
                    n_inertial=self.n_inertial,
                    kin=self._kinematic_topology,
                    previous_discharge_m3_s_inertial=previous_discharge_m3_s_inertial,
                    updated_discharge_m3_s=self._updated_discharge_perm,
                    river_storage_m3_inertial=river_storage_m3_inertial,
                    sideflow_m3_inertial=sideflow_m3_inertial,
                    kinematic_inflow_rate_inertial=kinematic_inflow_rate_inertial,
                    geom=self._geometry,
                    topo=self._topology,
                    wb=wb_coupling,
                    buffers=self._substep_buffers,
                )

                num_inertial_substeps: int = diagnostics.num_inertial_substeps
                substep_discharge_inertial[:] = previous_discharge_m3_s_inertial[:]

                run_inertial_substeps(
                    num_inertial_substeps=num_inertial_substeps,
                    dt_f32=dt_f32,
                    n_inertial=self.n_inertial,
                    substep_discharge_m3_s=substep_discharge_inertial,
                    previous_discharge_m3_s_inertial=previous_discharge_m3_s_inertial,
                    river_storage_m3_inertial=river_storage_m3_inertial,
                    sideflow_m3_inertial=sideflow_m3_inertial,
                    evaporation_m3_inertial=evaporation_m3_inertial,
                    transmission_loss_m3_inertial=self._transmission_loss_inertial,
                    over_abstraction_m3_inertial=over_abstraction_m3_inertial,
                    actual_evaporation_m3_inertial=actual_evaporation_m3_inertial,
                    actual_transmission_loss_m3_inertial=self._actual_trans_loss_inertial,
                    updated_discharge_m3_s_inertial=updated_discharge_m3_s_inertial,
                    kinematic_inflow_rate=kinematic_inflow_rate_inertial,
                    geom=self._geometry,
                    topo=self._topology,
                    wb=wb_coupling,
                    ret=ret_coupling,
                    buffers=self._substep_buffers,
                    schedule=self._team_schedule,
                    ranges=self._team_ranges,
                    initialize_stages=False,
                )
            finally:
                if need_restore:
                    numba.set_num_threads(orig_threads)

        terminal_wb_outflow_m3: np.float32 = (
            self._substep_buffers.terminal_wb_outflow_accum_m3[0]
        )

        if __debug__:
            storage_inertial_after: float = float(
                np.sum(self._river_storage_perm[inertial_start:inertial_end])
            )
            kinematic_inflow_total: float = float(
                np.sum(self._substep_buffers.kinematic_inflow_rate_inertial) * self.dt
            )
            evap_inertial: float = float(
                np.sum(self._actual_evaporation_perm[inertial_start:inertial_end])
            )
            trans_loss_inertial: float = float(
                np.sum(self._actual_trans_loss_perm[inertial_start:inertial_end])
            )
            over_abs_inertial: float = float(
                np.sum(self._over_abstraction_perm[inertial_start:inertial_end])
            )
            wb_extra_lateral_total: float = float(
                np.sum(self._substep_buffers.wb_extra_lateral_accum_m3)
            )

            net_retention_inertial: float = (
                float(
                    np.sum(
                        self._retention_inflow_perm[
                            self._ret_links.inertial_retention_id
                        ]
                        - self._retention_outflow_perm[
                            self._ret_links.inertial_retention_id
                        ]
                    )
                )
                if len(self._ret_links.inertial_retention_id) > 0
                else 0.0
            )

            self._check_inertial_water_balance(
                storage_before=storage_inertial_before,
                storage_after=storage_inertial_after,
                sideflow_m3=sideflow_inertial,
                kinematic_inflow_m3=kinematic_inflow_total,
                evaporation_m3=evap_inertial,
                transmission_loss_m3=trans_loss_inertial,
                over_abstraction_m3=over_abs_inertial,
                wb_extra_lateral_m3=wb_extra_lateral_total,
                net_retention_m3=net_retention_inertial,
                dt_s=float(self.dt),
            )

        # Add terminal waterbody releases outside the domain to pit outflows
        # so total domain boundary loss is conserved in the overall water balance.
        outflow_at_pits_m3: np.float32 = (
            (
                _sum_indexed_discharge(self._updated_discharge_perm, self._pit_indices)
                * np.float32(self.dt)
            )
            if len(self._pit_indices) > 0
            else np.float32(0.0)
        ) + terminal_wb_outflow_m3

        if not already_permuted:
            _scatter_outputs(
                self.sorted_idxs,
                self._updated_discharge_perm,
                self._actual_evaporation_perm,
                self._actual_trans_loss_perm,
                self._over_abstraction_perm,
                self._river_storage_perm,
                self._substep_buffers.substep_discharge_inertial,
                self._kin_to_inertial,
                self._kin_to_inertial_state,
                self.n_kinematic,
                self.n_inertial,
                self._discharge_out,
                self._actual_evap_out,
                self._actual_trans_loss_out,
                self._over_abs_out,
                river_storage_m3,
                self._discharge_state_out,
            )
            out_discharge = self._discharge_out
            out_discharge_state = self._discharge_state_out
            out_storage = river_storage_m3
            out_actual_evap = self._actual_evap_out
            out_actual_trans_loss = self._actual_trans_loss_out
            out_over_abs = self._over_abs_out
        else:
            # The momentum state is the end-of-timestep discharge: for inertial reaches
            # the discharge after the last substep, for kinematic reaches the discharge
            # at the end of the timestep (as in _scatter_outputs).
            self._discharge_state_perm[:] = self._updated_discharge_perm
            if self.n_inertial > 0:
                self._discharge_state_perm[inertial_start:inertial_end] = (
                    self._substep_buffers.substep_discharge_inertial
                )
            self._discharge_state_perm[self._kin_to_inertial] = (
                self._kin_to_inertial_state
            )
            out_discharge = self._updated_discharge_perm
            out_discharge_state = self._discharge_state_perm
            out_storage = self._river_storage_perm
            out_actual_evap = self._actual_evaporation_perm
            out_actual_trans_loss = self._actual_trans_loss_perm
            out_over_abs = self._over_abstraction_perm

        return (
            out_discharge,
            out_storage,
            out_actual_evap,
            out_actual_trans_loss,
            out_over_abs,
            waterbody_storage_m3,
            self._waterbody_inflow_perm,
            outflow_at_pits_m3,
            retention_storage_m3,
            self._retention_inflow_perm,
            self._retention_outflow_perm,
            self._waterbody_outflow_m3,
            out_discharge_state,
        )

    def _check_inertial_water_balance(
        self,
        storage_before: float,
        storage_after: float,
        sideflow_m3: float,
        kinematic_inflow_m3: float,
        evaporation_m3: float,
        transmission_loss_m3: float,
        over_abstraction_m3: float,
        wb_extra_lateral_m3: float,
        net_retention_m3: float,
        dt_s: float,
    ) -> float:
        """Verifies exact conservation of volumetric water mass across the inertial river network.

        Args:
            storage_before: Total inertial reach storage before timestep (m³).
            storage_after: Total inertial reach storage after timestep (m³).
            sideflow_m3: Sum of lateral catchment sideflows (m³).
            kinematic_inflow_m3: Total volumetric inflow across kinematic boundary reaches (m³).
            evaporation_m3: Total actual evaporation volume (m³).
            transmission_loss_m3: Total actual river transmission loss volume (m³).
            over_abstraction_m3: Total volume of unfulfilled abstraction deficit (m³).
            wb_extra_lateral_m3: Cumulative extra lateral volume transferred from waterbodies (m³).
            net_retention_m3: Net volumetric diversion into retention basins (m³).
            dt_s: Timestep duration (seconds).

        Returns:
            Absolute volumetric mass balance error (m³).

        Raises:
            ValueError: If mass balance error exceeds numerical tolerance.
        """
        if len(self._inertial_boundary_outflow_k) > 0:
            updated_discharge_inertial: ArrayFloat32 = self._updated_discharge_perm[
                self.n_kinematic : self.n_kinematic + self.n_inertial
            ]
            net_inertial_outflow_m3: float = float(
                np.sum(updated_discharge_inertial[self._inertial_boundary_outflow_k])
                * dt_s
            )
        else:
            net_inertial_outflow_m3 = 0.0

        expected_delta: float = (
            sideflow_m3
            + kinematic_inflow_m3
            + wb_extra_lateral_m3
            + over_abstraction_m3
            - evaporation_m3
            - transmission_loss_m3
            - net_retention_m3
            - net_inertial_outflow_m3
        )
        actual_delta: float = storage_after - storage_before
        balance_err: float = actual_delta - expected_delta

        tolerance: float = max(
            1.0,
            1e-3
            * max(
                storage_before,
                storage_after,
                net_inertial_outflow_m3,
                kinematic_inflow_m3,
                1.0,
            ),
        )
        if abs(balance_err) > tolerance:
            raise ValueError(
                f"Inertial network mass balance violation: error={balance_err:.4e} m³, "
                f"storage_before={storage_before:.2f}, storage_after={storage_after:.2f}, "
                f"sideflow={sideflow_m3:.2f}, kin_inflow={kinematic_inflow_m3:.2f}, "
                f"wb_extra_lat={wb_extra_lateral_m3:.2f}, evap={evaporation_m3:.2f}, "
                f"net_retention={net_retention_m3:.2f}, "
                f"over_abs={over_abstraction_m3:.2f}, net_outflow={net_inertial_outflow_m3:.2f}"
            )
        return balance_err
