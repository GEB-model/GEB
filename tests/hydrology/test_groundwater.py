"""Tests for the groundwater module of GEB.

The groundwater module uses MODFLOW to simulate groundwater flow and interactions
with surface water and the unsaturated zone.
"""

import logging
import math
from copy import deepcopy
from pathlib import Path
from typing import Any, Callable, Literal, TypedDict, cast

import matplotlib.pyplot as plt
import numpy as np
import numpy.typing as npt
import pytest
from affine import Affine

from geb.geb_types import (
    ArrayFloat32,
    ArrayFloat64,
    ThreeDArrayFloat64,
    TwoDArrayBool,
    TwoDArrayFloat32,
    TwoDArrayFloat64,
)
from geb.hydrology.groundwater.model import (
    ModFlowSimulation,
    distribute_well_abstraction_m3_per_layer,
    get_groundwater_storage_m,
    get_water_table_depth,
)
from geb.workflows.raster import calculate_cell_area_m2, compress

from ..testconfig import GEB_PACKAGE_DIR, output_folder, tmp_folder

output_folder_groundwater: Path = output_folder / "groundwater"
output_folder_groundwater.mkdir(exist_ok=True, parents=True)

logger: logging.Logger = logging.getLogger(__name__)


class ModFlowParams(TypedDict):
    """Type definition for ModFlowSimulation parameters."""

    working_directory: Path
    modflow_bin_folder: Path
    topography: ArrayFloat32
    gt: tuple[float, float, float, float, float, float]
    specific_storage: TwoDArrayFloat32
    specific_yield: TwoDArrayFloat32
    layer_boundary_elevation: TwoDArrayFloat32
    basin_mask: TwoDArrayBool
    hydraulic_conductivity: TwoDArrayFloat32
    heads: TwoDArrayFloat64
    heads_update_callback: Callable[[ArrayFloat64], None]
    verbose: bool
    never_load_from_disk: bool
    logger: logging.Logger
    boundary_heads: ThreeDArrayFloat64
    boundary_mask: TwoDArrayBool
    boundary_layer_boundary_elevation: ThreeDArrayFloat64
    boundary_hydraulic_conductivity: ThreeDArrayFloat64


def decompress(
    array: npt.NDArray[Any], mask: npt.NDArray[np.bool_]
) -> npt.NDArray[Any]:
    """Decompress an array using the basin mask.

    Args:
        array: The array to decompress.
        mask: The basin mask.

    Returns:
        The decompressed array.

    Raises:
        ValueError: If the array is not 1D or 2D.
    """
    if array.ndim == 1:
        out = np.full(mask.shape, np.nan)
    elif array.ndim == 2:
        out = np.full((array.shape[0], *mask.shape), np.nan)
    else:
        raise ValueError(f"Array must be 1D or 2D, got {array.ndim}D")
    out[..., ~mask] = array
    return out


XSIZE: Literal[12] = 12
YSIZE: Literal[10] = 10
NLAY: Literal[2] = 2

# Create a topography 2D map
x = np.linspace(-5, 5, XSIZE)
y = np.linspace(-5, 5, YSIZE)
x, y = np.meshgrid(x, y)

topography = np.exp2(-(x**2) - y**2 + 5).astype(np.float32)
basin_mask = np.zeros((YSIZE, XSIZE), dtype=bool)
basin_mask[0] = True
basin_mask[-3:-1, 0:3] = True

gt: tuple[float, float, float, float, float, float] = (
    4.864242872511027,
    0.0001,
    0,
    52.33412139354429,
    0,
    -0.0001,
)

cell_area = calculate_cell_area_m2(Affine.from_gdal(*gt), YSIZE, XSIZE)


layer_boundary_elevation = np.full((NLAY + 1, YSIZE, XSIZE), np.nan, dtype=np.float32)
layer_boundary_elevation[0] = topography
for layer in range(1, NLAY + 1):
    layer_boundary_elevation[layer] = (
        layer_boundary_elevation[layer - 1] - 5
    )  # each layer is 5 m thick

heads = np.full((NLAY, YSIZE, XSIZE), 0, dtype=np.float32)
for layer in range(NLAY):
    heads[layer] = topography - 2

# Boundary conditions on 1-cell extended grid (NLAY, YSIZE + 2, XSIZE + 2)
# Outside boundary cell (row 10, col 13) directly adjacent to active domain cell (row 9, col 11)
default_boundary_mask: TwoDArrayBool = np.zeros((YSIZE + 2, XSIZE + 2), dtype=bool)
default_boundary_mask[9 + 1, 11 + 2] = True

default_boundary_heads: ThreeDArrayFloat64 = np.zeros(
    (NLAY, YSIZE + 2, XSIZE + 2), dtype=np.float64
)
for layer in range(NLAY):
    default_boundary_heads[layer, 1:-1, 1:-1] = heads[layer]
    default_boundary_heads[layer, 0, 1:-1] = heads[layer, 0, :]
    default_boundary_heads[layer, -1, 1:-1] = heads[layer, -1, :]
    default_boundary_heads[layer, 1:-1, 0] = heads[layer, :, 0]
    default_boundary_heads[layer, 1:-1, -1] = heads[layer, :, -1]

default_boundary_layer_boundary_elevation: ThreeDArrayFloat64 = np.zeros(
    (NLAY + 1, YSIZE + 2, XSIZE + 2), dtype=np.float64
)
for b_idx in range(NLAY + 1):
    default_boundary_layer_boundary_elevation[b_idx, 1:-1, 1:-1] = (
        layer_boundary_elevation[b_idx]
    )
    default_boundary_layer_boundary_elevation[b_idx, 0, 1:-1] = (
        layer_boundary_elevation[b_idx, 0, :]
    )
    default_boundary_layer_boundary_elevation[b_idx, -1, 1:-1] = (
        layer_boundary_elevation[b_idx, -1, :]
    )
    default_boundary_layer_boundary_elevation[b_idx, 1:-1, 0] = (
        layer_boundary_elevation[b_idx, :, 0]
    )
    default_boundary_layer_boundary_elevation[b_idx, 1:-1, -1] = (
        layer_boundary_elevation[b_idx, :, -1]
    )

default_boundary_hydraulic_conductivity: ThreeDArrayFloat64 = np.ones(
    (NLAY, YSIZE + 2, XSIZE + 2), dtype=np.float64
)

default_params: ModFlowParams = {
    "working_directory": tmp_folder / "modflow",
    "modflow_bin_folder": GEB_PACKAGE_DIR / "modflow" / "bin",
    "gt": gt,
    "specific_storage": compress(np.full((NLAY, YSIZE, XSIZE), 0), basin_mask),
    "specific_yield": compress(np.full((NLAY, YSIZE, XSIZE), 0.8), basin_mask),
    "topography": compress(topography, basin_mask),
    "layer_boundary_elevation": compress(layer_boundary_elevation, basin_mask),
    "basin_mask": basin_mask,
    "heads": compress(heads, basin_mask),
    "hydraulic_conductivity": compress(np.full((NLAY, YSIZE, XSIZE), 1), basin_mask),
    "boundary_heads": default_boundary_heads,
    "boundary_mask": default_boundary_mask,
    "boundary_layer_boundary_elevation": default_boundary_layer_boundary_elevation,
    "boundary_hydraulic_conductivity": default_boundary_hydraulic_conductivity,
    "verbose": True,
    "never_load_from_disk": True,
    "heads_update_callback": lambda heads: None,
    "logger": logger,
}


def test_modflow_simulation_initialization() -> None:
    """Test initialization of MODFLOW simulation.

    Verifies that the ModFlowSimulation object is correctly
    initialized with the expected number of active cells and area.
    """
    sim: ModFlowSimulation = ModFlowSimulation(**default_params)
    assert sim.n_active_cells == (~basin_mask).sum()
    # In the Netherlands, the average area of a cell with this gt is ~75.8 m2
    assert np.allclose(sim.area, 75.8, atol=0.1)


def test_modflow_bmi_pointer_stability() -> None:
    """Test that repeated BMI pointer retrieval returns the same underlying memory.

    Verifies that values are updated in place and that a pointer retrieved before
    a time step still points to the same memory location afterwards.
    """
    sim: ModFlowSimulation = ModFlowSimulation(**deepcopy(default_params))
    try:
        head_tag = sim.mf6.get_var_address("X", sim.name)
        heads_ptr_first = sim.mf6.get_value_ptr(head_tag)
        heads_ptr_second = sim.mf6.get_value_ptr(head_tag)

        assert np.shares_memory(heads_ptr_first, heads_ptr_second)
        assert (
            heads_ptr_first.__array_interface__["data"][0]
            == heads_ptr_second.__array_interface__["data"][0]
        )

        heads_first_2d = heads_ptr_first.reshape(sim.nlay, sim.n_mf_cells)
        heads_second_2d = heads_ptr_second.reshape(sim.nlay, sim.n_mf_cells)

        initial_column = heads_second_2d[:, 0].copy()
        heads_first_2d[:, 0] = initial_column - 0.25
        np.testing.assert_allclose(heads_second_2d[:, 0], initial_column - 0.25)

        pointer_address_before_step = heads_ptr_first.__array_interface__["data"][0]
        sim.step()
        heads_ptr_after_step = sim.mf6.get_value_ptr(head_tag)
        assert (
            heads_ptr_after_step.__array_interface__["data"][0]
            == pointer_address_before_step
        )
    finally:
        sim.finalize()


def test_step() -> None:
    """Test single time step execution of MODFLOW simulation.

    Verifies that the simulation step maintains water balance
    between groundwater content, recharge and boundary flow.
    """
    parameters: ModFlowParams = deepcopy(default_params)

    sim: ModFlowSimulation = ModFlowSimulation(**parameters)

    groundwater_content_prev = sim.groundwater_content_m3.sum()
    sim.step()

    groundwater_content = sim.groundwater_content_m3.sum()
    recharge_m3 = sim.recharge_m3.sum()

    balance_pre = groundwater_content_prev + recharge_m3 + sim.boundary_flow_m3.sum()
    balance_post = groundwater_content

    assert math.isclose(balance_pre, balance_post, rel_tol=1e-5)

    sim.finalize()


def test_recharge() -> None:
    """Test groundwater recharge functionality.

    Verifies that recharge water is correctly added to groundwater
    storage and maintains proper water balance.
    """
    parameters: ModFlowParams = deepcopy(default_params)
    parameters["heads"] = parameters["heads"] - 2
    parameters["boundary_heads"] = parameters["boundary_heads"] - 2

    sim = ModFlowSimulation(**parameters)

    groundwater_content_prev = sim.groundwater_content_m3.sum()
    recharge_m = np.full((YSIZE, XSIZE), 0.1)
    recharge_m[9, 11] = 0.0  # Do not recharge constant-head boundary cell
    recharge_m3 = recharge_m * cell_area
    sim.set_recharge_m3(compress(recharge_m3, sim.basin_mask))
    sim.step()

    groundwater_content = np.nansum(sim.groundwater_content_m3)

    assert np.nansum(sim.recharge_m) == np.nansum(sim.recharge_m3 / sim.area)

    recharge_m3 = np.nansum(sim.recharge_m3)
    balance_pre = groundwater_content_prev + recharge_m3 + sim.boundary_flow_m3.sum()
    balance_post = groundwater_content

    assert math.isclose(balance_pre, balance_post, abs_tol=1, rel_tol=1e-5)

    sim.finalize()


def test_wells() -> None:
    """Test groundwater well abstraction functionality.

    Verifies that well abstraction correctly removes water from
    groundwater storage and maintains water balance.
    """
    parameters: ModFlowParams = deepcopy(default_params)
    parameters["heads"][:,] = compress(
        topography - 2, basin_mask
    )  # set head below the land surface

    sim = ModFlowSimulation(**parameters)

    groundwater_content_prev = sim.groundwater_content_m3.sum()

    groundwater_abstracton = np.full((YSIZE, XSIZE), 0.10)
    groundwater_abstracton[0, 0] = 0.10
    groundwater_abstracton[1, 1] = 0.05
    groundwater_abstracton[4, 5] = 0.20
    groundwater_abstracton[9, 11] = 0.0  # Do not abstract from constant-head cell
    groundwater_abstracton[parameters["basin_mask"]] = np.nan
    groundwater_abstracton = compress(groundwater_abstracton, sim.basin_mask) * sim.area

    # setting an abstraction that is too high should raise an error
    try:
        sim.set_groundwater_abstraction_m3(groundwater_abstracton * 1e9)
        assert False
    except AssertionError:
        pass

    sim.set_groundwater_abstraction_m3(groundwater_abstracton)
    sim.step()

    groundwater_content = sim.groundwater_content_m3.sum()

    total_abstraction = groundwater_abstracton.sum()
    balance_pre = (
        groundwater_content_prev - total_abstraction + sim.boundary_flow_m3.sum()
    )
    balance_post = groundwater_content

    assert math.isclose(balance_pre, balance_post, rel_tol=1e-6)

    for _ in range(100):
        sim.set_groundwater_abstraction_m3(
            np.minimum(groundwater_abstracton, sim.available_groundwater_m3)
        )
        sim.step()

    sim.finalize()


def visualize_modflow_results(
    sim: ModFlowSimulation,
    axes: tuple[plt.Axes, plt.Axes, plt.Axes, plt.Axes, plt.Axes],
) -> None:
    """This function is used to visualize the current state of a ModFlowSimulation.

    Plots the topography, groundwater head of both layers, groundwater depth and
    recharge, on axes 1 to 5 respectively.

    Args:
        sim: The ModFlowSimulation object. This contains the current state of the simulation.
        axes: An array of matplotlib axes to plot on. Should be of shape (5,).
    """
    (ax1, ax2, ax3, ax4, ax5) = axes

    # Plot topography
    im1 = ax1.imshow(
        decompress(
            sim.topography,
            sim.basin_mask,
        ),
        cmap="terrain",
    )
    ax1.set_title("Topography")
    plt.colorbar(im1, ax=ax1, label="Elevation (m)")

    # Plot groundwater head
    im2 = ax2.imshow(decompress(sim.heads[0], sim.basin_mask), cmap="viridis")
    ax2.set_title("Groundwater Head Top layer")
    plt.colorbar(im2, ax=ax2, label="Head (m)")

    im3 = ax3.imshow(decompress(sim.heads[1], sim.basin_mask), cmap="viridis")
    ax3.set_title("Groundwater Head Bottom layer")
    plt.colorbar(im3, ax=ax3, label="Head (m)")

    # Plot groundwater depth
    im4 = ax4.imshow(decompress(sim.groundwater_depth, sim.basin_mask), cmap="RdYlBu")
    ax4.set_title("Groundwater Depth")
    plt.colorbar(im4, ax=ax4, label="Depth (m)")

    # Plot recharge
    im5 = ax5.imshow(decompress(sim.recharge_m, sim.basin_mask), cmap="Blues")
    ax5.set_title("Recharge")
    plt.colorbar(im5, ax=ax5, label="Recharge (m/day)")


def test_modflow_simulation_with_visualization() -> None:
    """Test MODFLOW simulation with visualization output.

    Runs a simulation with random recharge and abstraction,
    generating visualization plots of the results.
    """
    parameters: ModFlowParams = deepcopy(default_params)
    # below the land surface: there is no drain in MODFLOW to remove water above it
    parameters["heads"][:,] = compress(topography - 2, basin_mask)
    sim = ModFlowSimulation(**parameters)

    fig, axes = plt.subplots(5, 5, figsize=(15, 10))
    plt.tight_layout()

    # Run the simulation for a few steps
    for i in range(5):
        recharge_m = np.random.uniform(0, 0.001, size=(YSIZE, XSIZE))
        recharge_m3 = recharge_m * cell_area
        sim.set_recharge_m3(compress(recharge_m3, sim.basin_mask))

        groundwater_abstracton = np.full((YSIZE, XSIZE), 0.0)
        groundwater_abstracton[2, 2] = 1.25
        groundwater_abstracton[3, 5] = 0.20

        sim.set_groundwater_abstraction_m3(
            compress(groundwater_abstracton, sim.basin_mask) * sim.area
        )
        sim.step()

        # Visualize the results
        visualize_modflow_results(sim, axes[i])

    sim.finalize()
    plt.savefig(output_folder_groundwater / "modflow_simulation.png")


def test_modflow_simulation_with_restore() -> None:
    """Test MODFLOW simulation state restoration.

    Verifies that the simulation can be restored to a previous
    state and continue simulation correctly.
    """
    parameters: ModFlowParams = deepcopy(default_params)
    # below the land surface: there is no drain in MODFLOW to remove water above it
    parameters["heads"][:,] = compress(topography - 2, basin_mask)
    sim = ModFlowSimulation(**parameters)

    recharge_m = np.random.uniform(0, 0.001, size=(YSIZE, XSIZE))
    recharge_m3 = recharge_m * cell_area
    sim.set_recharge_m3(compress(recharge_m3, sim.basin_mask))

    groundwater_abstracton = np.full((YSIZE, XSIZE), 0.0)
    groundwater_abstracton[2, 2] = 1.25
    groundwater_abstracton[3, 5] = 0.20

    sim.set_groundwater_abstraction_m3(
        compress(groundwater_abstracton, sim.basin_mask) * sim.area
    )

    # Run the simulation for a few steps
    for i in range(2):
        sim.step()

    heads_mid = sim.heads.copy()

    for i in range(3):
        print("before restore", sim.heads.mean())
        sim.step()

    heads_end = sim.heads.copy()

    sim.restore(heads_mid)

    for i in range(3):
        print("after restore", sim.heads.mean())
        sim.step()

    np.testing.assert_allclose(sim.heads, heads_end)

    sim.finalize()


def test_get_water_table_depth() -> None:
    """Test calculation of water table depth.

    Verifies that water table depth is correctly calculated
    from layer boundaries, heads, and surface elevation.
    """
    layer_boundary_elevation = np.array(
        [
            [100, 100, 100, 100, 100, 100, 100],
            [50, 50, 50, 50, 50, 50, 50],
            [0, 0, 0, 0, 0, 0, 0],
        ]
    )
    head = np.array(
        [
            [110, 90, 45, 45, -1, 50.05, 100.01],
            [115, 60, 60, 40, -1, 50.01, 100.01],
        ]
    )
    elevation = np.array([103, 103, 103, 103, 103, 103, 103])
    water_table_depth = get_water_table_depth(
        layer_boundary_elevation, head, elevation, min_remaining_layer_storage_m=0
    )
    np.testing.assert_allclose(
        water_table_depth, np.array([3, 13, 53, 63, 103, 52.95, 3])
    )

    water_table_depth = get_water_table_depth(
        layer_boundary_elevation, head, elevation, min_remaining_layer_storage_m=0.1
    )
    np.testing.assert_allclose(water_table_depth, np.array([3, 13, 53, 63, 103, 53, 3]))


def test_get_groundwater_storage_m() -> None:
    """Test calculation of groundwater storage in meters.

    Verifies that groundwater storage is correctly calculated
    from layer boundaries, heads, and specific yield.
    """
    layer_boundary_elevation = np.array(
        [
            [100, 100, 100, 100, 100],
            [50, 50, 50, 50, 50],
            [0, 0, 0, 0, 0],
        ]
    )
    head = np.array(
        [
            [110, 90, np.nan, np.nan, np.nan],
            [115, 60, 60, 40, -1],
        ]
    )
    specific_yield = np.array(
        [
            [0.5, 0.5, 0.5, 0.5, 0.5],
            [0.25, 0.25, 0.25, 0.25, 0.25],
        ]
    )
    specific_storage = np.zeros_like(specific_yield)
    storage = get_groundwater_storage_m(
        layer_boundary_elevation, head, specific_yield, specific_storage
    )
    np.testing.assert_allclose(storage, np.array([37.5, 32.5, 12.5, 10, 0]))
    storage = get_groundwater_storage_m(
        layer_boundary_elevation,
        head,
        specific_yield,
        specific_storage,
        min_remaining_layer_storage_m=1,
    )
    np.testing.assert_allclose(storage, np.array([36.75, 31.75, 12.25, 9.75, 0.0]))


def test_distribute_well_abstraction_m3_per_layer() -> None:
    """Test distribution of well abstraction across layers.

    Verifies that well abstraction rates are correctly distributed
    across groundwater layers based on available storage.
    """
    layer_boundary_elevation = np.array(
        [
            [100, 100, 100, 100, 100, 100, 100],
            [50, 50, 50, 50, 50, 50, 50],
            [0, 0, 0, 0, 0, 0, 0],
        ],
        dtype=np.float64,
    )
    heads = np.array(
        [
            [110, 90, 0, 0, 0, 110, 110],
            [115, 60, 60, 40, -11, 115, 115],
        ],
        dtype=np.float64,
    )
    specific_yield = np.array(
        [
            [0.5, 0.5, 0.5, 0.5, 0.5, 0.5, 0.5],
            [0.25, 0.25, 0.25, 0.25, 0.25, 0.25, 0.25],
        ],
        dtype=np.float64,
    )
    area = np.array([100, 100, 100, 100, 100, 100, 100], dtype=np.float64)
    # no elastic storage here (see the confined test below)
    specific_storage = np.zeros_like(specific_yield)

    well_rate = np.array([-10, -10, -10, -10, -0, -3000, -0], dtype=np.float64)

    well_rate_per_layer = distribute_well_abstraction_m3_per_layer(
        well_rate,
        layer_boundary_elevation,
        heads,
        specific_yield,
        specific_storage,
        area,
    )

    np.testing.assert_allclose(
        well_rate_per_layer,
        np.array(
            [
                [-10, -10, 0, 0, 0, -2500, 0],
                [0, 0, -10, -10, 0, -500, 0],
            ],
            dtype=np.float64,
        ),
    )

    well_rate_per_layer = distribute_well_abstraction_m3_per_layer(
        well_rate,
        layer_boundary_elevation,
        heads,
        specific_yield,
        specific_storage,
        area,
        min_remaining_layer_storage_m=1,
    )

    np.testing.assert_allclose(
        well_rate_per_layer,
        np.array(
            [
                [-10, -10, 0, 0, 0, -2450, 0],
                [0, 0, -10, -10, 0, -550, 0],
            ],
            dtype=np.float64,
        ),
    )


def test_well_distribution_uses_the_storage_that_limits_abstraction() -> None:
    """Wells can take what get_groundwater_storage_m makes available, elastic storage included.

    In a confined layer (head above its top) the available storage includes the elastic
    storage; with a small specific yield (accelerated spinup) it is most of it.
    """
    from geb.hydrology.groundwater.model import get_groundwater_storage_m

    layer_boundary_elevation = np.array([[100.0], [0.0], [-500.0]])
    heads = np.array([[150.0], [150.0]])  # both layers confined, 50 m above the top
    specific_yield = np.array([[0.06 / 50], [0.06 / 50]])
    specific_storage = np.array([[1e-5], [1e-5]])
    area = np.array([1e6])
    available_m3 = (
        get_groundwater_storage_m(
            layer_boundary_elevation, heads, specific_yield, specific_storage
        )
        * area
    )
    well_rate = -available_m3
    well_rate_per_layer = distribute_well_abstraction_m3_per_layer(
        well_rate,
        layer_boundary_elevation,
        heads,
        specific_yield,
        specific_storage,
        area,
    )
    np.testing.assert_allclose(well_rate_per_layer.sum(axis=0), well_rate)


def test_modflow_simulation_with_groundwater_level_boundary() -> None:
    """Test MODFLOW simulation with specified groundwater level boundary condition (CHD).

    Verifies that:
    1. Boundary heads are correctly applied.
    2. Boundary heads have a physical hydrodynamic effect on interior cells of the modelled domain.
    3. Boundary heads can be dynamically updated via BMI.
    4. Custom boundary mask correctly configures specified constant-head boundary cells.
    """
    # 0. Set up outside boundary mask surrounding the active domain
    ext_active: np.ndarray = np.zeros((YSIZE + 2, XSIZE + 2), dtype=bool)
    ext_active[1:-1, 1:-1] = ~basin_mask
    touches_active: np.ndarray = np.zeros_like(ext_active, dtype=bool)
    touches_active[:-1, :] |= ext_active[1:, :]
    touches_active[1:, :] |= ext_active[:-1, :]
    touches_active[:, :-1] |= ext_active[:, 1:]
    touches_active[:, 1:] |= ext_active[:, :-1]
    bnd_mask_full: TwoDArrayBool = ~ext_active & touches_active

    # Baseline simulation with low boundary heads (10.0 m)
    p_base: ModFlowParams = deepcopy(default_params)
    p_base["working_directory"] = tmp_folder / "modflow_boundary_base"
    p_base["boundary_heads"] = np.full(
        (NLAY, YSIZE + 2, XSIZE + 2), 10.0, dtype=np.float64
    )
    p_base["boundary_mask"] = bnd_mask_full
    sim_base: ModFlowSimulation = ModFlowSimulation(**p_base)
    for _ in range(3):
        sim_base.step()
    decomp_base = decompress(sim_base.heads, sim_base.basin_mask)
    head_base_interior: float = float(decomp_base[0, 1, 5])
    sim_base.finalize()

    # 1. Test with high boundary heads (50.0 m)
    ext_boundary_heads: ThreeDArrayFloat64 = np.full(
        (NLAY, YSIZE + 2, XSIZE + 2), 50.0, dtype=np.float64
    )
    parameters: ModFlowParams = deepcopy(default_params)
    parameters["working_directory"] = tmp_folder / "modflow_boundary_test"
    parameters["boundary_heads"] = ext_boundary_heads
    parameters["boundary_mask"] = bnd_mask_full
    sim: ModFlowSimulation = ModFlowSimulation(**parameters)

    assert sim.boundary_heads is not None
    assert len(sim.boundary_heads) > 0

    for _ in range(3):
        sim.step()

    # Verify that the boundary heads have a measurable physical effect on interior active cells
    decomp_heads = decompress(sim.heads, sim.basin_mask)
    head_bnd_interior: float = float(decomp_heads[0, 1, 5])
    assert head_bnd_interior > head_base_interior + 0.1, (
        f"Expected boundary heads to raise interior cell head from {head_base_interior} "
        f"to higher than {head_base_interior + 0.1}, but got {head_bnd_interior}"
    )

    # 2. Test dynamically updating boundary heads via BMI setter
    new_boundary_heads = np.full_like(sim.boundary_heads, 60.0)
    sim.set_boundary_heads(new_boundary_heads)
    np.testing.assert_allclose(sim.boundary_heads, 60.0)
    sim.step()

    sim.finalize()

    # 3. Test with custom boundary mask for outside boundary cell adjacent to (row 9, col 11)
    custom_bnd_mask = np.zeros((YSIZE + 2, XSIZE + 2), dtype=bool)
    custom_bnd_mask[9 + 1, 11 + 2] = True
    custom_bnd_heads = np.full((NLAY, YSIZE + 2, XSIZE + 2), 45.0, dtype=np.float64)
    parameters_custom: ModFlowParams = deepcopy(default_params)
    parameters_custom["working_directory"] = tmp_folder / "modflow_boundary_custom_test"
    parameters_custom["boundary_heads"] = custom_bnd_heads
    parameters_custom["boundary_mask"] = custom_bnd_mask
    sim_custom: ModFlowSimulation = ModFlowSimulation(**parameters_custom)

    assert len(sim_custom.boundary_heads) == NLAY
    np.testing.assert_allclose(sim_custom.boundary_heads, 45.0)

    sim_custom.step()
    sim_custom.finalize()


def test_modflow_groundwater_level_boundary_edge_cases() -> None:
    """Test boundary condition error handling and edge cases.

    Verifies that invalid boundary head/mask shapes raise ValueError, and attempting
    to set boundary heads with NaN or wrong shape raises AssertionError.
    """
    # 1. Invalid boundary_heads shape raises ValueError
    params: dict[str, Any] = dict(deepcopy(default_params))
    params["working_directory"] = tmp_folder / "modflow_boundary_err_heads"
    params["boundary_heads"] = np.ones((5, 5, 5, 5))
    with pytest.raises(ValueError, match="boundary_heads must have shape"):
        ModFlowSimulation(**params)

    # 2. Invalid boundary_mask shape raises ValueError
    params_mask: dict[str, Any] = dict(deepcopy(default_params))
    params_mask["working_directory"] = tmp_folder / "modflow_boundary_err_mask"
    params_mask["boundary_mask"] = np.ones((5, 5, 5), dtype=bool)
    with pytest.raises(ValueError, match="boundary_mask must have shape"):
        ModFlowSimulation(**params_mask)

    # 3. Setting boundary heads with NaN raises ValueError
    sim = ModFlowSimulation(**default_params)
    with pytest.raises(ValueError, match="NaN"):
        sim.set_boundary_heads(np.full_like(sim.boundary_heads, np.nan))

    # 4. Setting boundary heads with incorrect shape raises ValueError
    with pytest.raises(ValueError, match="shape"):
        sim.set_boundary_heads(np.array([10.0]))

    sim.finalize()

    # 5. Boundary cell inside active domain raises ValueError
    params_inside: dict[str, Any] = dict(deepcopy(default_params))
    params_inside["working_directory"] = tmp_folder / "modflow_boundary_err_inside"
    bad_mask = np.zeros((YSIZE + 2, XSIZE + 2), dtype=bool)
    bad_mask[9 + 1, 11 + 1] = True  # inside active cell (9, 11)
    params_inside["boundary_mask"] = bad_mask
    with pytest.raises(ValueError, match="strictly outside"):
        ModFlowSimulation(**params_inside)


def test_modflow_boundary_flows_inflow_and_water_balance() -> None:
    """Test constant-head boundary inflow and water balance closure in absolute terms.

    Verifies that when boundary heads exceed interior groundwater levels:
    1. Inflow rates (m3/step) are strictly positive and outflows are zero.
    2. Simulated net boundary flow equals inflow minus outflow.
    3. Per-active-cell fluxes map exclusively to the designated boundary cells.
    4. The domain water balance is closed in absolute volumetric terms:
       storage change (m3) equals the net boundary influx within < 0.001 m3.
    """
    parameters: ModFlowParams = deepcopy(default_params)
    parameters["working_directory"] = tmp_folder / "modflow_wb_chd_inflow"
    parameters["heads"] = parameters["heads"] - 2
    parameters["boundary_heads"] = parameters["boundary_heads"] - 2

    # Prescribe boundary head 0.5 m higher than domain heads at outside boundary cell
    parameters["boundary_heads"][:, 9 + 1, 11 + 2] += 0.5

    sim: ModFlowSimulation = ModFlowSimulation(**parameters)
    initial_storage_m3: float = float(sim.groundwater_content_m3.sum())
    sim.step()
    final_storage_m3: float = float(sim.groundwater_content_m3.sum())

    boundary_flows_m3: ArrayFloat64 = sim.boundary_flow_m3
    boundary_inflows_m3: ArrayFloat64 = sim.boundary_inflow_m3
    boundary_outflows_m3: ArrayFloat64 = sim.boundary_outflow_m3

    # Verify vector dimensions match the number of active boundary conditions (NLAY)
    assert len(boundary_flows_m3) == NLAY
    assert len(boundary_inflows_m3) == NLAY
    assert len(boundary_outflows_m3) == NLAY

    # Check individual flux properties in absolute terms
    np.testing.assert_allclose(
        boundary_flows_m3, boundary_inflows_m3 - boundary_outflows_m3
    )
    assert (boundary_inflows_m3 > 0.0).all()
    assert (boundary_outflows_m3 == 0.0).all()
    np.testing.assert_allclose(boundary_flows_m3, boundary_inflows_m3)

    # Water balance closure in absolute volumetric terms (m3)
    storage_change_m3: float = final_storage_m3 - initial_storage_m3
    recharge_volume_m3: float = float(sim.recharge_m3.sum())
    total_boundary_flux_m3: float = float(boundary_flows_m3.sum())
    net_flux_m3: float = recharge_volume_m3 + total_boundary_flux_m3
    water_balance_discrepancy_m3: float = abs(storage_change_m3 - net_flux_m3)

    assert storage_change_m3 > 0.0
    assert math.isclose(storage_change_m3, net_flux_m3, rel_tol=1e-5, abs_tol=1e-3)
    assert water_balance_discrepancy_m3 < 1e-3

    sim.finalize()


def test_modflow_boundary_flows_outflow_and_water_balance() -> None:
    """Test constant-head boundary outflow and water balance closure in absolute terms.

    Verifies that when boundary heads are below interior groundwater levels:
    1. Inflow rates are zero and outflow rates (m3/step) are strictly positive.
    2. Simulated net boundary flow is negative and equals -outflow.
    3. Per-active-cell fluxes map exclusively to the designated boundary cells.
    4. Storage change is negative and matches net boundary outflow within < 0.001 m3.
    """
    parameters: ModFlowParams = deepcopy(default_params)
    parameters["working_directory"] = tmp_folder / "modflow_wb_chd_outflow"
    parameters["heads"] = parameters["heads"] - 2
    parameters["boundary_heads"] = parameters["boundary_heads"] - 2

    # Prescribe boundary head 0.5 m lower than domain heads at outside boundary cell
    parameters["boundary_heads"][:, 9 + 1, 11 + 2] -= 0.5

    sim: ModFlowSimulation = ModFlowSimulation(**parameters)
    initial_storage_m3: float = float(sim.groundwater_content_m3.sum())
    sim.step()
    final_storage_m3: float = float(sim.groundwater_content_m3.sum())

    boundary_flows_m3: ArrayFloat64 = sim.boundary_flow_m3
    boundary_inflows_m3: ArrayFloat64 = sim.boundary_inflow_m3
    boundary_outflows_m3: ArrayFloat64 = sim.boundary_outflow_m3

    assert len(boundary_flows_m3) == NLAY
    assert len(boundary_inflows_m3) == NLAY
    assert len(boundary_outflows_m3) == NLAY

    np.testing.assert_allclose(
        boundary_flows_m3, boundary_inflows_m3 - boundary_outflows_m3
    )
    assert (boundary_inflows_m3 == 0.0).all()
    assert (boundary_outflows_m3 > 0.0).all()
    assert (boundary_flows_m3 < 0.0).all()
    np.testing.assert_allclose(boundary_flows_m3, -boundary_outflows_m3)

    # Water balance closure in absolute volumetric terms (m3)
    storage_change_m3: float = final_storage_m3 - initial_storage_m3
    recharge_volume_m3: float = float(sim.recharge_m3.sum())
    total_boundary_flux_m3: float = float(boundary_flows_m3.sum())
    net_flux_m3: float = recharge_volume_m3 + total_boundary_flux_m3
    water_balance_discrepancy_m3: float = abs(storage_change_m3 - net_flux_m3)

    assert storage_change_m3 < 0.0
    assert math.isclose(storage_change_m3, net_flux_m3, rel_tol=1e-5, abs_tol=1e-3)
    assert water_balance_discrepancy_m3 < 1e-3

    sim.finalize()


def test_modflow_boundary_flows_simultaneous_inflow_outflow_water_balance() -> None:
    """Test boundary fluxes with concurrent inflow and outflow cells and closed water balance.

    Configures two constant-head cells simultaneously:
    - One cell with prescribed head higher than interior domain (inflow).
    - Another cell with prescribed head lower than interior domain (outflow).

    Verifies that:
    1. Both inflow and outflow rates (m3/step) are non-zero.
    2. Simulated net boundary flow vector equals inflow minus outflow.
    3. Active cell mapping correctly distinguishes inflow and outflow locations.
    4. Total storage change balances the combined net fluxes within < 0.001 m3.
    """
    parameters: ModFlowParams = deepcopy(default_params)
    parameters["working_directory"] = tmp_folder / "modflow_wb_chd_simultaneous"
    parameters["heads"] = parameters["heads"] - 2

    # Two boundary cells strictly outside the active domain:
    # (row 10, col 13) adjacent to active cell (9, 11) for inflow
    # (row 1, col 6) adjacent to active cell (1, 5) for outflow (row 0 in domain is inactive)
    bnd_mask: TwoDArrayBool = np.zeros((YSIZE + 2, XSIZE + 2), dtype=bool)
    bnd_mask[9 + 1, 11 + 2] = True
    bnd_mask[1, 5 + 1] = True

    decomp_heads: ThreeDArrayFloat64 = decompress(
        parameters["heads"], parameters["basin_mask"]
    )

    bnd_heads: ThreeDArrayFloat64 = np.zeros(
        (NLAY, YSIZE + 2, XSIZE + 2), dtype=np.float64
    )
    bnd_heads[:, 9 + 1, 11 + 2] = decomp_heads[:, 9, 11] + 0.5
    bnd_heads[:, 1, 5 + 1] = decomp_heads[:, 1, 5] - 0.5

    parameters["boundary_mask"] = bnd_mask
    parameters["boundary_heads"] = bnd_heads

    sim: ModFlowSimulation = ModFlowSimulation(**parameters)
    initial_storage_m3: float = float(sim.groundwater_content_m3.sum())
    sim.step()
    final_storage_m3: float = float(sim.groundwater_content_m3.sum())

    boundary_flows_m3: ArrayFloat64 = sim.boundary_flow_m3
    boundary_inflows_m3: ArrayFloat64 = sim.boundary_inflow_m3
    boundary_outflows_m3: ArrayFloat64 = sim.boundary_outflow_m3

    # 2 boundary cells * NLAY layers = 4 boundary conditions
    assert len(boundary_flows_m3) == 2 * NLAY
    assert len(boundary_inflows_m3) == 2 * NLAY
    assert len(boundary_outflows_m3) == 2 * NLAY

    np.testing.assert_allclose(
        boundary_flows_m3, boundary_inflows_m3 - boundary_outflows_m3
    )
    assert float(boundary_inflows_m3.sum()) > 0.0
    assert float(boundary_outflows_m3.sum()) > 0.0

    storage_change_m3: float = final_storage_m3 - initial_storage_m3
    recharge_volume_m3: float = float(sim.recharge_m3.sum())
    total_boundary_flux_m3: float = float(boundary_flows_m3.sum())
    net_flux_m3: float = recharge_volume_m3 + total_boundary_flux_m3
    water_balance_discrepancy_m3: float = abs(storage_change_m3 - net_flux_m3)

    assert math.isclose(storage_change_m3, net_flux_m3, rel_tol=1e-5, abs_tol=1e-3)
    assert water_balance_discrepancy_m3 < 1e-3

    sim.finalize()


def test_modflow_boundary_flows_combined_fluxes_and_dynamic_update() -> None:
    """Test boundary fluxes with concurrent recharge and dynamic boundary head update.

    Verifies that:
    1. Multi-step simulation maintains water balance when boundary flows and surface recharge coincide.
    2. Dynamic update of boundary heads via set_boundary_heads() updates boundary fluxes.
    3. Subsequent timesteps maintain water balance closure in absolute terms (< 0.001 m3).
    """
    parameters: ModFlowParams = deepcopy(default_params)
    parameters["working_directory"] = tmp_folder / "modflow_wb_chd_dynamic"
    parameters["heads"] = parameters["heads"] - 2
    parameters["boundary_heads"] = parameters["boundary_heads"] - 2

    sim: ModFlowSimulation = ModFlowSimulation(**parameters)

    # Initial time step in steady equilibrium
    sim.step()

    # Dynamically raise boundary head by 0.25 m
    updated_boundary_heads: ArrayFloat64 = sim.boundary_heads.copy() + 0.25
    sim.set_boundary_heads(updated_boundary_heads)

    for step_index in range(3):
        step_storage_pre_m3: float = float(sim.groundwater_content_m3.sum())

        # Apply recharge to interior cells
        recharge_m: TwoDArrayFloat64 = np.zeros((YSIZE, XSIZE), dtype=np.float64)
        recharge_m[3:6, 3:6] = 0.005
        recharge_m3: TwoDArrayFloat64 = recharge_m * cell_area
        sim.set_recharge_m3(compress(recharge_m3, sim.basin_mask))

        sim.step()
        step_storage_post_m3: float = float(sim.groundwater_content_m3.sum())

        boundary_flows_m3: ArrayFloat64 = sim.boundary_flow_m3
        boundary_inflows_m3: ArrayFloat64 = sim.boundary_inflow_m3
        boundary_outflows_m3: ArrayFloat64 = sim.boundary_outflow_m3

        np.testing.assert_allclose(
            boundary_flows_m3, boundary_inflows_m3 - boundary_outflows_m3
        )
        assert float(boundary_inflows_m3.sum()) > 0.0

        # Water balance must be closed at each step, including the dynamic update step
        step_balance_pre_m3: float = (
            step_storage_pre_m3
            + float(sim.recharge_m3.sum())
            + float(boundary_flows_m3.sum())
        )
        discrepancy_m3: float = abs(step_balance_pre_m3 - step_storage_post_m3)
        assert math.isclose(
            step_balance_pre_m3, step_storage_post_m3, rel_tol=1e-5, abs_tol=1e-3
        )
        assert discrepancy_m3 < 1e-3

    sim.finalize()


def test_groundwater_step_epsilon_safeguard() -> None:
    """Test that minor epsilon excesses are clamped to available storage while large excesses raise AssertionError."""
    from unittest.mock import MagicMock

    from geb.hydrology.groundwater import GroundWater

    gw: GroundWater = GroundWater.__new__(GroundWater)
    gw.grid = MagicMock()
    gw.grid.var.cell_area = np.array([1000.0, 1000.0], dtype=np.float32)
    gw.modflow = MagicMock()
    gw.update_drain_conductance = MagicMock()
    gw.modflow.available_groundwater_m3 = np.array([100.0, 200.0], dtype=np.float64)
    gw.modflow.groundwater_content_m3 = np.array([500.0, 500.0], dtype=np.float64)
    gw.modflow.boundary_inflow_m3 = np.array([0.0, 0.0], dtype=np.float64)
    gw.modflow.boundary_outflow_m3 = np.array([0.0, 0.0], dtype=np.float64)
    gw.report = MagicMock()
    gw.model = MagicMock(timing=False)

    # 1. Minor excess within epsilon (e.g. 1e-6 m3 over available_groundwater_m3)
    recharge: ArrayFloat32 = np.array([0.0, 0.0], dtype=np.float32)
    abstraction: ArrayFloat32 = np.array([100.000001, 200.0], dtype=np.float32)
    capillary: ArrayFloat32 = np.array([0.0, 0.0], dtype=np.float32)

    gw.step(
        groundwater_recharge_m=recharge,
        groundwater_abstraction_m3=abstraction,
        capillary_rise_m=capillary,
        river_seepage_m3=np.zeros(2, dtype=np.float64),
        river_drainage_m3=np.zeros(2, dtype=np.float64),
    )
    # The set_groundwater_abstraction_m3 should have received clamped value 100.0
    passed_abstraction: ArrayFloat64 = (
        gw.modflow.set_groundwater_abstraction_m3.call_args[0][0]
    )
    assert passed_abstraction[0] == 100.0
    assert passed_abstraction[1] == 200.0

    # 2. Large excess exceeding epsilon tolerance (e.g. 50 m3 over available_groundwater_m3)
    large_abstraction: ArrayFloat32 = np.array([150.0, 200.0], dtype=np.float32)
    with pytest.raises(AssertionError, match="exceeds available groundwater storage"):
        gw.step(
            groundwater_recharge_m=recharge,
            groundwater_abstraction_m3=large_abstraction,
            capillary_rise_m=capillary,
            river_seepage_m3=np.zeros(2, dtype=np.float64),
            river_drainage_m3=np.zeros(2, dtype=np.float64),
        )


def test_get_groundwater_storage_m_thin_full_layer() -> None:
    """A full layer thinner than the minimum remaining storage gives no negative storage.

    Two-layer models can have an upper layer of 0.1 m (in float32 just below 0.1),
    the same as the minimum remaining storage used for available groundwater.
    """
    layer_boundary_elevation = np.array([[100.0], [np.float32(99.9)], [50.0]])
    heads = np.array([[100.5], [100.5]])  # both layers full
    specific_yield = np.array([[0.1], [0.1]])
    specific_storage = np.zeros((2, 1))
    available = get_groundwater_storage_m(
        layer_boundary_elevation,
        heads,
        specific_yield,
        specific_storage,
        min_remaining_layer_storage_m=0.1,
    )
    lower_layer_available = (99.9 - 50.0 - 0.1) * 0.1
    assert available[0] >= 0.0
    assert available[0] == pytest.approx(lower_layer_available, abs=1e-6)


def test_hydraulic_conductivity_multiplier_applied_at_run_time() -> None:
    """The stored conductivity has no multiplier; every user gets the configured one."""
    from types import SimpleNamespace

    from geb.hydrology.groundwater import GroundWater

    groundwater = GroundWater.__new__(GroundWater)
    groundwater.model = SimpleNamespace(  # ty:ignore[invalid-assignment]
        config={
            "hydrology": {"groundwater": {"hydraulic_conductivity_multiplier": 3.0}}
        }
    )
    groundwater.grid = SimpleNamespace(  # ty:ignore[invalid-assignment]
        var=SimpleNamespace(
            groundwater_hydraulic_conductivity_m_per_day=np.array(
                [[1.0, 2.0]], dtype=np.float32
            )
        )
    )
    conductivity = groundwater.hydraulic_conductivity_m_per_day
    assert conductivity.dtype == np.float32
    np.testing.assert_allclose(conductivity, [[3.0, 6.0]])
    # the stored value is unchanged
    np.testing.assert_allclose(
        groundwater.grid.var.groundwater_hydraulic_conductivity_m_per_day, [[1.0, 2.0]]
    )


def _drain_for_an_hour(
    head: np.ndarray,
    drain: np.ndarray,
    conductance: np.ndarray,
    storage: np.ndarray,
    drainage: np.ndarray,
    remaining: np.ndarray,
    top: np.ndarray | None = None,
    confined: np.ndarray | None = None,
) -> None:
    """Drain cells without a river that loses water; the aquifer top lies far above the head unless given."""
    from geb.hydrology.groundwater import exchange_groundwater_with_rivers

    exchange_groundwater_with_rivers(
        head_m=head,
        drain_elevation_m=drain,
        drain_conductance_m2_per_hour=conductance,
        river_stage_m=drain.astype(np.float32),
        seepage_conductance_m2_per_hour=np.zeros_like(head),
        maximum_seepage_m3_per_hour=np.zeros_like(head),
        aquifer_top_m=np.full_like(head, 1e6) if top is None else top,
        storage_coefficient_m2=storage,
        confined_storage_coefficient_m2=np.ones_like(head)
        if confined is None
        else confined,
        drainage_m3=drainage,
        potential_seepage_m3=np.zeros(head.size, dtype=np.float32),
        remaining_storage_m3=remaining,
    )


def test_groundwater_drainage_exact_exponential() -> None:
    """The head above the drain level decays exponentially and never drops below it."""
    head = np.array([12.0, 9.0, 15.0], dtype=np.float64)
    drain = np.array([10.0, 10.0, 10.0], dtype=np.float64)
    # cell 0: conductance = storage coefficient -> exp(-1); cell 2: huge conductance
    conductance = np.array([1000.0, 1000.0, 1e9], dtype=np.float64)
    storage = np.array([1000.0, 1000.0, 1000.0], dtype=np.float64)
    drainage: np.ndarray = np.zeros(3, dtype=np.float64)
    remaining: np.ndarray = np.full(3, 1e9, dtype=np.float64)
    _drain_for_an_hour(head, drain, conductance, storage, drainage, remaining)
    np.testing.assert_allclose(head[0], 10.0 + 2.0 * np.exp(-1.0), rtol=1e-6)
    np.testing.assert_allclose(
        drainage[0], 2.0 * (1 - np.exp(-1.0)) * 1000.0, rtol=1e-5
    )
    # head below the drain level: no drainage (the river may seep into the aquifer)
    assert head[1] == 9.0 and drainage[1] == 0.0
    # stiff drain: head reaches the drain level, the drained volume is the excess storage
    np.testing.assert_allclose(head[2], 10.0, atol=1e-5)
    np.testing.assert_allclose(drainage[2], 5.0 * 1000.0, rtol=1e-6)
    np.testing.assert_allclose(remaining[2], 1e9 - 5.0 * 1000.0, rtol=1e-9)


def test_aquifer_drain_conductance_drains_in_the_aquifer_drainage_time() -> None:
    """The aquifer drain empties a cell in 4 Sy L^2 / (pi^2 T) (Kraijenhoff van de Leur)."""
    from geb.hydrology.groundwater import get_aquifer_drain_conductance

    specific_yield = np.float32(0.1)
    # 1 m of aquifer below the stream, thinner than its wetted perimeter: no radial
    # resistance, only horizontal flow
    conductivity = np.array([50.0, 5.0], dtype=np.float32)  # m/day
    thickness = np.ones(2, dtype=np.float32)
    transmissivity = conductivity * thickness
    hillslope_length = np.array([300.0, 300.0], dtype=np.float32)  # m
    cell_area = np.array([1e6, 1e6], dtype=np.float32)
    conductance = get_aquifer_drain_conductance(
        hydraulic_conductivity_m_per_day=conductivity,
        thickness_below_stream_m=thickness,
        height_above_stream_m=np.zeros(2, dtype=np.float32),
        hillslope_length_m=hillslope_length,
        cell_area_m2=cell_area,
    )
    drainage_time_days = (
        4.0 * specific_yield * hillslope_length**2 / (np.pi**2 * transmissivity)
    )
    # ten times less transmissive rock drains ten times more slowly
    np.testing.assert_allclose(drainage_time_days[1] / drainage_time_days[0], 10.0)

    head = np.array([12.0, 12.0], dtype=np.float64)
    drain: np.ndarray = np.full(2, 10.0, dtype=np.float64)
    storage = (specific_yield * cell_area).astype(np.float64)
    drainage: np.ndarray = np.zeros(2, dtype=np.float64)
    remaining = np.full(2, 1e12, dtype=np.float64)
    conductance_m2_per_hour = conductance.astype(np.float64) / 24.0
    for _ in range(int(round(drainage_time_days[0] * 24))):
        _drain_for_an_hour(
            head, drain, conductance_m2_per_hour, storage, drainage, remaining
        )
    # after one drainage time of the first cell its head above the drain is 1 / e
    np.testing.assert_allclose((head[0] - drain[0]) / 2.0, np.exp(-1.0), rtol=0.01)


def test_karst_conduit_drain_does_not_grow_with_aquifer_depth() -> None:
    """The karst conduits drain the matrix as streams at half the conduit spacing.

    The conduits form near the water table, so water from deep in the aquifer converges
    towards them (radial resistance): a much deeper aquifer drains barely faster, and the
    drain time stays near Sy (c_horizontal + c_radial) of the matrix blocks.
    """
    from geb.hydrology.groundwater import get_aquifer_drain_conductance

    conductivity = np.full(2, 1.34, dtype=np.float32)
    half_spacing = np.full(2, 250.0, dtype=np.float32)
    area = np.full(2, 1e6, dtype=np.float32)
    conductance = get_aquifer_drain_conductance(
        hydraulic_conductivity_m_per_day=conductivity,
        thickness_below_stream_m=np.array([100.0, 600.0], dtype=np.float32),
        height_above_stream_m=np.zeros(2, dtype=np.float32),
        hillslope_length_m=half_spacing,
        cell_area_m2=area,
    )
    # six times the thickness, but the drain time falls by less than a third
    drain_time_days = 0.06 * area / conductance
    assert drain_time_days[1] > 0.66 * drain_time_days[0]
    # a deep aquifer drains in about Sy * radial resistance: ~36 days here
    radial_days = 2 * 250.0 / (np.pi * 1.34) * np.log(500.0 / 3.0)
    np.testing.assert_allclose(drain_time_days[1], 0.06 * radial_days, rtol=0.15)


def test_groundwater_drainage_limited_by_storage() -> None:
    """A cell does not drain more than the groundwater it still holds."""
    head = np.array([15.0], dtype=np.float64)
    drain = np.array([10.0], dtype=np.float64)
    conductance = np.array([1e9], dtype=np.float64)
    storage = np.array([1000.0], dtype=np.float64)
    drainage = np.zeros(1, dtype=np.float64)
    # 5 m above the drain level would give 5000 m3, but only 2000 m3 can be taken
    remaining = np.array([2000.0], dtype=np.float64)
    _drain_for_an_hour(head, drain, conductance, storage, drainage, remaining)
    np.testing.assert_allclose(drainage[0], 2000.0, rtol=1e-9)
    np.testing.assert_allclose(head[0], 13.0, rtol=1e-9)
    assert remaining[0] == 0.0
    # nothing left: no drainage in the next hour
    _drain_for_an_hour(head, drain, conductance, storage, drainage, remaining)
    assert drainage[0] == 0.0 and head[0] == 13.0


def test_full_aquifer_drains_confined_storage_first() -> None:
    """A head above the aquifer top falls with the confined storage, then with the specific yield."""
    # cell 0: stays above the top for the whole hour; cell 1: reaches the top within
    # the hour and drains on with the specific yield; cell 2: the drain level is the
    # aquifer top (river above the land), only the water above the top leaves
    head: np.ndarray = np.array([30.0, 30.0, 30.0], dtype=np.float64)
    top: np.ndarray = np.array([20.0, 20.0, 20.0], dtype=np.float64)
    drain: np.ndarray = np.array([10.0, 10.0, 20.0], dtype=np.float64)
    conductance: np.ndarray = np.array([0.1, 10.0, 1e9], dtype=np.float64)
    unconfined: np.ndarray = np.full(3, 1000.0, dtype=np.float64)
    confined: np.ndarray = np.full(3, 1.0, dtype=np.float64)
    drainage: np.ndarray = np.zeros(3, dtype=np.float64)
    remaining: np.ndarray = np.full(3, 1e9, dtype=np.float64)
    _drain_for_an_hour(
        head, drain, conductance, unconfined, drainage, remaining, top, confined
    )
    np.testing.assert_allclose(head[0], 10.0 + 20.0 * np.exp(-0.1), rtol=1e-12)
    np.testing.assert_allclose(drainage[0], 30.0 - head[0], rtol=1e-9)

    # the head reaches the top after ln(20 / 10) / 10 hours and drains for the rest
    # of the hour from 10 m above the drain level with the specific yield
    time_left_hours: float = 1.0 - np.log(2.0) / 10.0
    drained_below_top_m: float = 10.0 * (1.0 - np.exp(-10.0 * time_left_hours / 1000.0))
    np.testing.assert_allclose(head[1], 20.0 - drained_below_top_m, rtol=1e-12)
    np.testing.assert_allclose(
        drainage[1], 10.0 * 1.0 + drained_below_top_m * 1000.0, rtol=1e-12
    )

    # all water above the land surface leaves within the hour
    np.testing.assert_allclose(head[2], 20.0, atol=1e-9)
    np.testing.assert_allclose(drainage[2], 10.0, rtol=1e-9)
    np.testing.assert_allclose(remaining, 1e9 - drainage, rtol=1e-12)


def test_full_aquifer_drainage_limited_by_storage() -> None:
    """A capped drainage of a full aquifer takes the water above the top first."""
    head: np.ndarray = np.array([30.0, 30.0], dtype=np.float64)
    top: np.ndarray = np.full(2, 20.0, dtype=np.float64)
    drain: np.ndarray = np.full(2, 10.0, dtype=np.float64)
    conductance: np.ndarray = np.full(2, 1e9, dtype=np.float64)
    unconfined: np.ndarray = np.full(2, 1000.0, dtype=np.float64)
    confined: np.ndarray = np.full(2, 1.0, dtype=np.float64)
    drainage: np.ndarray = np.zeros(2, dtype=np.float64)
    # 10 m3 above the top and 10,000 m3 between top and drain level; cell 0 can give
    # 4 m3, cell 1 510 m3
    remaining: np.ndarray = np.array([4.0, 510.0], dtype=np.float64)
    _drain_for_an_hour(
        head, drain, conductance, unconfined, drainage, remaining, top, confined
    )
    np.testing.assert_allclose(drainage, [4.0, 510.0], rtol=1e-12)
    np.testing.assert_allclose(head, [26.0, 19.5], rtol=1e-12)
    np.testing.assert_allclose(remaining, 0.0, atol=1e-12)


def test_head_after_storage_change_crosses_the_aquifer_top() -> None:
    """Water fills the pores below the top first and is taken from above the top first."""
    from geb.hydrology.groundwater import get_head_after_storage_change

    top, unconfined, confined = 20.0, 1000.0, 2.0
    # 1 m of pores below the top (1000 m3), then 3 m3 above it
    assert get_head_after_storage_change(19.0, 500.0, top, unconfined, confined) == 19.5
    assert (
        get_head_after_storage_change(19.0, 1003.0, top, unconfined, confined) == 21.5
    )
    assert get_head_after_storage_change(21.0, 3.0, top, unconfined, confined) == 22.5
    # 2 m3 above the top, then the pores below it
    assert get_head_after_storage_change(21.0, -1.0, top, unconfined, confined) == 20.5
    assert (
        get_head_after_storage_change(21.0, -502.0, top, unconfined, confined) == 19.5
    )
    assert (
        get_head_after_storage_change(19.0, -500.0, top, unconfined, confined) == 18.5
    )
    assert get_head_after_storage_change(19.0, 0.0, top, unconfined, confined) == 19.0


def test_river_above_the_land_seeps_through_a_full_aquifer() -> None:
    """River water that seeps into a full aquifer leaves it at the land surface in the same hour.

    The river stands 1.2 m above the land of the cell (an embanked river beside a
    polder). The seepage does not stop when the aquifer is full and the water does not
    pile up: the head settles between the land surface and the river level, where the
    seepage through the riverbed equals the outflow at the land surface.
    """
    from geb.hydrology.groundwater import (
        add_river_seepage_to_aquifer,
        exchange_groundwater_with_rivers,
    )

    top: np.ndarray = np.array([10.0])
    stage: np.ndarray = np.array([11.2], dtype=np.float32)
    seepage_conductance: np.ndarray = np.array([1e4])
    drain_conductance: np.ndarray = np.array([4e4])
    unconfined: np.ndarray = np.array([2e5])
    confined: np.ndarray = np.array([1e3])
    # the aquifer starts 0.5 m below its top
    head: np.ndarray = np.array([9.5])
    # the cell holds less groundwater than flows through it in the two days
    remaining: np.ndarray = np.array([2e4])
    drainage: np.ndarray = np.zeros(1)
    seepage: np.ndarray = np.zeros(1, dtype=np.float32)
    initial_storage_m3: float = 0.0
    total_seepage_m3: float = 0.0
    total_drainage_m3: float = 0.0
    for _ in range(48):
        exchange_groundwater_with_rivers(
            head_m=head,
            drain_elevation_m=top,
            drain_conductance_m2_per_hour=drain_conductance,
            river_stage_m=stage,
            seepage_conductance_m2_per_hour=seepage_conductance,
            maximum_seepage_m3_per_hour=np.array([1e9]),
            aquifer_top_m=top,
            storage_coefficient_m2=unconfined,
            confined_storage_coefficient_m2=confined,
            drainage_m3=drainage,
            potential_seepage_m3=seepage,
            remaining_storage_m3=remaining,
        )
        add_river_seepage_to_aquifer(
            head, seepage, top, unconfined, confined, remaining
        )
        total_seepage_m3 += float(seepage[0])
        total_drainage_m3 += drainage[0]
    stage_m: float = float(stage[0])
    through_flow_m3_per_hour: float = 1e4 * 4e4 / (1e4 + 4e4) * (stage_m - 10.0)
    equilibrium_head_m: float = (1e4 * stage_m + 4e4 * 10.0) / (1e4 + 4e4)
    np.testing.assert_allclose(head[0], equilibrium_head_m, rtol=1e-6)
    assert 10.0 < head[0] < stage_m
    # the last hour: what seeps in flows out
    np.testing.assert_allclose(seepage[0], through_flow_m3_per_hour, rtol=1e-5)
    np.testing.assert_allclose(drainage[0], through_flow_m3_per_hour, rtol=1e-5)
    # water balance over the two days: seepage = drainage + storage change
    final_storage_m3: float = 0.5 * 2e5 + (head[0] - 10.0) * 1e3
    np.testing.assert_allclose(
        total_seepage_m3 - total_drainage_m3,
        final_storage_m3 - initial_storage_m3,
        rtol=1e-5,
    )
    # most of the seepage of the two days left the aquifer again
    assert total_drainage_m3 > 0.5 * total_seepage_m3


def test_river_that_runs_dry_raises_the_head_with_the_actual_seepage_only() -> None:
    """The head follows the water that the river could give, and lakes without a river level exchange nothing."""
    from geb.hydrology.groundwater import (
        add_river_seepage_to_aquifer,
        exchange_groundwater_with_rivers,
    )

    # cell 0: a losing river; cell 1: no river level (NaN), head below the drain level
    head: np.ndarray = np.array([8.0, 8.0])
    top: np.ndarray = np.array([10.0, 10.0])
    unconfined: np.ndarray = np.array([1000.0, 1000.0])
    confined: np.ndarray = np.array([1.0, 1.0])
    remaining: np.ndarray = np.array([500.0, 500.0])
    drainage: np.ndarray = np.zeros(2)
    potential: np.ndarray = np.zeros(2, dtype=np.float32)
    exchange_groundwater_with_rivers(
        head_m=head,
        drain_elevation_m=np.array([9.0, 9.0]),
        drain_conductance_m2_per_hour=np.array([10.0, 10.0]),
        river_stage_m=np.array([9.0, np.nan], dtype=np.float32),
        seepage_conductance_m2_per_hour=np.array([100.0, 0.0]),
        maximum_seepage_m3_per_hour=np.array([1e9, 0.0]),
        aquifer_top_m=top,
        storage_coefficient_m2=unconfined,
        confined_storage_coefficient_m2=confined,
        drainage_m3=drainage,
        potential_seepage_m3=potential,
        remaining_storage_m3=remaining,
    )
    np.testing.assert_allclose(potential[0], 1000.0 * (1.0 - np.exp(-0.1)), rtol=1e-6)
    assert potential[1] == 0.0 and (drainage == 0.0).all()
    # the potential seepage is not yet in the head
    np.testing.assert_array_equal(head, [8.0, 8.0])
    # the river held only 20 m3
    actual: np.ndarray = np.array([20.0, 0.0], dtype=np.float32)
    add_river_seepage_to_aquifer(head, actual, top, unconfined, confined, remaining)
    np.testing.assert_allclose(head, [8.02, 8.0], rtol=1e-12)
    np.testing.assert_allclose(remaining, [520.0, 500.0], rtol=1e-12)


def test_exchange_with_rivers_matches_small_time_steps_and_conserves_water() -> None:
    """The hourly solution equals an integration in small steps and conserves water."""
    from geb.hydrology.groundwater import (
        add_river_seepage_to_aquifer,
        exchange_groundwater_with_rivers,
    )

    rng: np.random.Generator = np.random.default_rng(42)
    n: int = 400
    top: np.ndarray = np.full(n, 10.0)
    initial_head: np.ndarray = rng.uniform(5.0, 14.0, n)
    stage: np.ndarray = rng.uniform(6.0, 13.0, n).astype(np.float32)
    stage_m: np.ndarray = stage.astype(np.float64)
    drain_level: np.ndarray = np.minimum(stage_m, top)
    unconfined: np.ndarray = np.full(n, 2e5)
    confined: np.ndarray = np.full(n, 1e3)
    drain_conductance: np.ndarray = 10 ** rng.uniform(1.0, 5.0, n)
    seepage_conductance: np.ndarray = 10 ** rng.uniform(1.0, 5.0, n)
    drain_conductance[::11] = 0.0
    seepage_conductance[::7] = 0.0
    maximum_seepage: np.ndarray = 10 ** rng.uniform(2.0, 6.0, n)

    head: np.ndarray = initial_head.copy()
    remaining: np.ndarray = np.full(n, 1e15)
    drainage: np.ndarray = np.zeros(n)
    seepage: np.ndarray = np.zeros(n, dtype=np.float32)
    exchange_groundwater_with_rivers(
        head_m=head,
        drain_elevation_m=drain_level,
        drain_conductance_m2_per_hour=drain_conductance,
        river_stage_m=stage,
        seepage_conductance_m2_per_hour=seepage_conductance,
        maximum_seepage_m3_per_hour=maximum_seepage,
        aquifer_top_m=top,
        storage_coefficient_m2=unconfined,
        confined_storage_coefficient_m2=confined,
        drainage_m3=drainage,
        potential_seepage_m3=seepage,
        remaining_storage_m3=remaining,
    )
    add_river_seepage_to_aquifer(head, seepage, top, unconfined, confined, remaining)
    assert (drainage >= 0.0).all() and (seepage >= 0.0).all()

    def storage_m3(head_m: np.ndarray) -> np.ndarray:
        return (
            np.minimum(head_m, top) * unconfined
            + np.maximum(head_m - top, 0.0) * confined
        )

    # water balance: the storage change of the hour is seepage minus drainage
    np.testing.assert_allclose(
        storage_m3(head) - storage_m3(initial_head),
        seepage.astype(np.float64) - drainage,
        atol=0.5,
        rtol=1e-6,
    )

    # integration in small explicit steps
    steps: int = 100_000
    step_head: np.ndarray = initial_head.copy()
    step_drainage: np.ndarray = np.zeros(n)
    step_seepage: np.ndarray = np.zeros(n)
    for _ in range(steps):
        storage: np.ndarray = np.where(step_head > top, confined, unconfined)
        drainage_rate: np.ndarray = drain_conductance * np.maximum(
            step_head - drain_level, 0.0
        )
        seepage_rate: np.ndarray = np.where(
            seepage_conductance > 0.0,
            np.minimum(
                seepage_conductance * np.maximum(stage_m - step_head, 0.0),
                maximum_seepage,
            ),
            0.0,
        )
        step_head += (seepage_rate - drainage_rate) / steps / storage
        step_drainage += drainage_rate / steps
        step_seepage += seepage_rate / steps
    scale: np.ndarray = np.maximum(np.maximum(step_drainage, step_seepage), 1.0)
    np.testing.assert_allclose(drainage, step_drainage, atol=5.0, rtol=5e-3)
    np.testing.assert_allclose(seepage, step_seepage, atol=5.0, rtol=5e-3)
    assert (np.abs(drainage - step_drainage) < 0.01 * scale + 5.0).all()


def test_integrate_linear_piece_and_time_to_reach_level() -> None:
    """A piece relaxes exponentially, and the time to a level brings the head exactly there."""
    from geb.hydrology.groundwater import (
        _get_time_to_reach_level_hours,
        _integrate_linear_piece,
    )

    # storage / slope = 1 hour: the excess decays by exp(-1) in one hour
    new_head_m, excess_integral_m_hours = _integrate_linear_piece(
        12.0, 10.0, 1000.0, 1000.0, 1.0
    )
    np.testing.assert_allclose(new_head_m, 10.0 + 2.0 * np.exp(-1.0), rtol=1e-12)
    np.testing.assert_allclose(
        excess_integral_m_hours, 2.0 * (1.0 - np.exp(-1.0)), rtol=1e-12
    )
    time_to_level_hours: float = _get_time_to_reach_level_hours(
        12.0, 11.0, 10.0, 1000.0, 1000.0
    )
    np.testing.assert_allclose(time_to_level_hours, np.log(2.0), rtol=1e-12)
    head_at_level_m, _ = _integrate_linear_piece(
        12.0, 10.0, 1000.0, 1000.0, time_to_level_hours
    )
    np.testing.assert_allclose(head_at_level_m, 11.0, rtol=1e-12)
    # a rising head relaxes to its equilibrium from below
    rising_head_m, rising_excess_m_hours = _integrate_linear_piece(
        8.0, 10.0, 1000.0, 1000.0, 1.0
    )
    np.testing.assert_allclose(rising_head_m, 10.0 - 2.0 * np.exp(-1.0), rtol=1e-12)
    assert rising_excess_m_hours < 0.0


def test_next_level_skips_the_level_the_head_sits_on() -> None:
    """The next level lies strictly beyond the head; with none left it is infinite."""
    from geb.hydrology.groundwater import _get_next_level_m

    # drain level, river level, disconnected head, aquifer top
    assert _get_next_level_m(10.0, True, 10.0, 11.0, -np.inf, 12.0) == 11.0
    assert _get_next_level_m(10.0, False, 10.0, 11.0, 7.0, 12.0) == 7.0
    # no seepage (disconnected head -inf) and the head below all other levels
    assert _get_next_level_m(5.0, False, 10.0, 11.0, -np.inf, 12.0) == -np.inf
    assert _get_next_level_m(13.0, True, 10.0, 11.0, -np.inf, 12.0) == np.inf


def test_embanked_river_drains_its_potential_seepage_but_head_drops() -> None:
    """In one hour beside an embanked river, the drainage carries the potential seepage, the head only the drainage.

    The head starts at the aquifer top, which is the drain level: without seepage the
    cell would not drain. The drainage of the hour comes from river water that seeps in
    and flows through, but the head written back is lowered by the drainage only; the
    seepage is added after routing (add_river_seepage_to_aquifer).
    """
    from geb.hydrology.groundwater import (
        exchange_groundwater_with_rivers,
        get_head_after_storage_change,
    )

    top: np.ndarray = np.array([10.0])
    head: np.ndarray = np.array([10.0])
    unconfined: np.ndarray = np.array([2e5])
    confined: np.ndarray = np.array([1e3])
    remaining: np.ndarray = np.array([1e9])
    drainage: np.ndarray = np.zeros(1)
    potential_seepage: np.ndarray = np.zeros(1, dtype=np.float32)
    exchange_groundwater_with_rivers(
        head_m=head,
        drain_elevation_m=top,
        drain_conductance_m2_per_hour=np.array([4e4]),
        river_stage_m=np.array([11.2], dtype=np.float32),
        seepage_conductance_m2_per_hour=np.array([1e4]),
        maximum_seepage_m3_per_hour=np.array([1e9]),
        aquifer_top_m=top,
        storage_coefficient_m2=unconfined,
        confined_storage_coefficient_m2=confined,
        drainage_m3=drainage,
        potential_seepage_m3=potential_seepage,
        remaining_storage_m3=remaining,
    )
    assert 0.0 < drainage[0] <= potential_seepage[0]
    expected_head_m: float = get_head_after_storage_change(
        10.0, -drainage[0], 10.0, 2e5, 1e3
    )
    np.testing.assert_allclose(head[0], expected_head_m, rtol=1e-12)
    assert head[0] < 10.0


class ExchangeCase(TypedDict):
    """Parameters of one cell for exchange_groundwater_with_rivers (see its docstring)."""

    drain_level_m: float
    drain_conductance_m2_per_hour: float
    river_stage_m: float
    seepage_conductance_m2_per_hour: float
    maximum_seepage_m3_per_hour: float
    aquifer_top_m: float
    storage_coefficient_m2: float
    confined_storage_coefficient_m2: float


# Normal case: the river (8 m) lies below the aquifer top (10 m) and is the drain level;
# below 6 m the reach is disconnected (8 - 4e5 / 2e5).
NORMAL_EXCHANGE_CASE: ExchangeCase = {
    "drain_level_m": 8.0,
    "drain_conductance_m2_per_hour": 1e5,
    "river_stage_m": 8.0,
    "seepage_conductance_m2_per_hour": 2e5,
    "maximum_seepage_m3_per_hour": 4e5,
    "aquifer_top_m": 10.0,
    "storage_coefficient_m2": 2e5,
    "confined_storage_coefficient_m2": 2e4,
}
# Embanked case: the river (11.25 m) stands above the land (aquifer top, 10 m), which
# is then the drain level; below 7.25 m the reach is disconnected.
EMBANKED_EXCHANGE_CASE: ExchangeCase = {
    "drain_level_m": 10.0,
    "drain_conductance_m2_per_hour": 1e5,
    "river_stage_m": 11.25,
    "seepage_conductance_m2_per_hour": 1e5,
    "maximum_seepage_m3_per_hour": 4e5,
    "aquifer_top_m": 10.0,
    "storage_coefficient_m2": 2e5,
    "confined_storage_coefficient_m2": 2e4,
}


def _exchange_for_duration(
    case: ExchangeCase,
    initial_head_m: np.ndarray,
    duration_hours: np.ndarray,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Runs exchange_groundwater_with_rivers over any duration instead of one hour.

    In S dh/dt = seepage - drainage, measuring time in units of the duration multiplies
    every flow by the duration. One call with the conductances and the maximum seepage
    multiplied by the duration therefore gives the exchange over that duration, exactly.
    The groundwater the cell can give is unlimited.

    Args:
        case: Parameters of the cell.
        initial_head_m: Head at the start, per sample (m).
        duration_hours: Duration, per sample (hours).

    Returns:
        Head written back (lowered by the drainage only) (m), drainage (m3), potential
        seepage (m3) and the trajectory head, the head as if all potential seepage
        reached the aquifer (m).
    """
    from geb.hydrology.groundwater import (
        exchange_groundwater_with_rivers,
        get_head_after_storage_change,
    )

    initial_head_m, duration_hours = np.broadcast_arrays(
        np.asarray(initial_head_m, dtype=np.float64),
        np.asarray(duration_hours, dtype=np.float64),
    )
    n: int = initial_head_m.size

    def full(value: float) -> np.ndarray:
        return np.full(n, value, dtype=np.float64)

    head_m: np.ndarray = initial_head_m.copy()
    drainage_m3: np.ndarray = np.zeros(n)
    potential_seepage_m3: np.ndarray = np.zeros(n, dtype=np.float32)
    exchange_groundwater_with_rivers(
        head_m=head_m,
        drain_elevation_m=full(case["drain_level_m"]),
        drain_conductance_m2_per_hour=case["drain_conductance_m2_per_hour"]
        * duration_hours,
        river_stage_m=full(case["river_stage_m"]).astype(np.float32),
        seepage_conductance_m2_per_hour=case["seepage_conductance_m2_per_hour"]
        * duration_hours,
        maximum_seepage_m3_per_hour=case["maximum_seepage_m3_per_hour"]
        * duration_hours,
        aquifer_top_m=full(case["aquifer_top_m"]),
        storage_coefficient_m2=full(case["storage_coefficient_m2"]),
        confined_storage_coefficient_m2=full(case["confined_storage_coefficient_m2"]),
        drainage_m3=drainage_m3,
        potential_seepage_m3=potential_seepage_m3,
        remaining_storage_m3=full(1e18),
    )
    trajectory_head_m: np.ndarray = np.array(
        [
            get_head_after_storage_change(
                start_m,
                float(seeped) - drained,
                case["aquifer_top_m"],
                case["storage_coefficient_m2"],
                case["confined_storage_coefficient_m2"],
            )
            for start_m, seeped, drained in zip(
                initial_head_m, potential_seepage_m3, drainage_m3
            )
        ]
    )
    return (
        head_m,
        drainage_m3,
        potential_seepage_m3.astype(np.float64),
        trajectory_head_m,
    )


def _exchange_rates_m3_per_hour(
    case: ExchangeCase, head_m: np.ndarray
) -> tuple[np.ndarray, np.ndarray]:
    """Drainage and seepage rate at a head, from the equations in the docstring.

    Args:
        case: Parameters of the cell.
        head_m: Head (m).

    Returns:
        Drainage rate and seepage rate (m3/hour).
    """
    drainage_rate: np.ndarray = case["drain_conductance_m2_per_hour"] * np.maximum(
        head_m - case["drain_level_m"], 0.0
    )
    seepage_rate: np.ndarray = np.minimum(
        case["seepage_conductance_m2_per_hour"]
        * np.maximum(case["river_stage_m"] - head_m, 0.0),
        case["maximum_seepage_m3_per_hour"],
    )
    return drainage_rate, seepage_rate


def _exchange_explicit(
    case: ExchangeCase, initial_head_m: float, hours: float, steps: int
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Integrates the exchange in small explicit steps, as a reference.

    Args:
        case: Parameters of the cell.
        initial_head_m: Head at the start (m).
        hours: Duration (hours).
        steps: Number of steps.

    Returns:
        Time (hours), head (m), cumulative drainage (m3) and cumulative seepage (m3),
        each at the start and at the end of every step.
    """
    step_hours: float = hours / steps
    head_m: np.ndarray = np.empty(steps + 1)
    drained_m3: np.ndarray = np.zeros(steps + 1)
    seeped_m3: np.ndarray = np.zeros(steps + 1)
    head_m[0] = initial_head_m
    for step in range(steps):
        drainage_rate, seepage_rate = _exchange_rates_m3_per_hour(
            case, np.array(head_m[step])
        )
        storage_m2: float = (
            case["confined_storage_coefficient_m2"]
            if head_m[step] > case["aquifer_top_m"]
            else case["storage_coefficient_m2"]
        )
        head_m[step + 1] = (
            head_m[step] + (seepage_rate - drainage_rate) * step_hours / storage_m2
        )
        drained_m3[step + 1] = drained_m3[step] + drainage_rate * step_hours
        seeped_m3[step + 1] = seeped_m3[step] + seepage_rate * step_hours
    return np.linspace(0.0, hours, steps + 1), head_m, drained_m3, seeped_m3


def _draw_exchange_levels(ax: plt.Axes, case: ExchangeCase) -> None:
    """Draws the levels at which a flow or the storage changes as horizontal lines.

    Args:
        ax: Axes with the head on the vertical axis.
        case: Parameters of the cell.
    """
    disconnected_head_m: float = (
        case["river_stage_m"]
        - case["maximum_seepage_m3_per_hour"] / case["seepage_conductance_m2_per_hour"]
    )
    levels: list[tuple[float, str, str]] = [
        (case["river_stage_m"], "river level", "tab:blue"),
        (case["aquifer_top_m"], "aquifer top", "saddlebrown"),
        (disconnected_head_m, "disconnected head", "tab:purple"),
    ]
    if case["drain_level_m"] not in (case["river_stage_m"], case["aquifer_top_m"]):
        levels.append((case["drain_level_m"], "drain level", "tab:orange"))
    for level_m, label, color in levels:
        if case["drain_level_m"] == level_m:
            label += " = drain level"
        ax.axhline(level_m, color=color, linestyle=":", linewidth=1.2, label=label)


def test_plot_exchange_flows_against_head() -> None:
    """Plots the drainage and seepage rate of the kernel against the head, for both cases.

    Between the levels both flows are linear in the head, which is what lets the kernel
    solve the hour exactly piece by piece. The rates come from the kernel itself (a very
    short duration) and must match the equations of its docstring.
    """
    fig, axes = plt.subplots(1, 2, figsize=(12, 6), sharex=False)
    cases: list[tuple[str, ExchangeCase, np.ndarray]] = [
        (
            "Normal: river below the aquifer top",
            NORMAL_EXCHANGE_CASE,
            np.linspace(3.0, 12.0, 901),
        ),
        (
            "Embanked: river above the aquifer top",
            EMBANKED_EXCHANGE_CASE,
            np.linspace(5.0, 13.0, 801),
        ),
    ]
    short_duration_hours: float = 1e-6
    for ax, (title, case, head_m) in zip(axes, cases):
        _, drainage_m3, seepage_m3, _ = _exchange_for_duration(
            case, head_m, np.array(short_duration_hours)
        )
        drainage_rate: np.ndarray = drainage_m3 / short_duration_hours
        seepage_rate: np.ndarray = seepage_m3 / short_duration_hours
        expected_drainage, expected_seepage = _exchange_rates_m3_per_hour(case, head_m)
        np.testing.assert_allclose(
            drainage_rate, expected_drainage, rtol=1e-4, atol=1.0
        )
        np.testing.assert_allclose(seepage_rate, expected_seepage, rtol=1e-4, atol=1.0)

        net_inflow: np.ndarray = expected_seepage - expected_drainage
        ax.plot(
            expected_seepage / 1000.0,
            head_m,
            color="tab:blue",
            label="seepage (river to aquifer)",
        )
        ax.plot(
            expected_drainage / 1000.0,
            head_m,
            color="tab:orange",
            label="drainage (aquifer to river and land)",
        )
        ax.plot(
            net_inflow / 1000.0,
            head_m,
            color="black",
            linewidth=2,
            label="net inflow = seepage - drainage",
        )
        # equilibrium: net inflow zero, the head moves towards it from both sides; the
        # net inflow falls with the head, so its negative rises as np.interp needs
        equilibrium_head_m: float = float(np.interp(0.0, -net_inflow, head_m))
        ax.plot(0.0, equilibrium_head_m, "o", color="red", label="equilibrium head")
        ax.axvline(0.0, color="grey", linewidth=0.8)
        _draw_exchange_levels(ax, case)
        ax.set_title(title)
        ax.set_xlabel("Flow rate (1000 m3/hour)")
        ax.set_ylabel("Head (m)")
        ax.grid(True, alpha=0.3)
        ax.legend(fontsize=8, loc="lower right")
    fig.suptitle(
        "Groundwater-river exchange: flows are piecewise linear in the head\n"
        "(above the aquifer top the full aquifer stores 10x less water per metre)"
    )
    plt.tight_layout()
    plot_path: Path = output_folder_groundwater / "exchange_flows_against_head.png"
    plt.savefig(plot_path)
    plt.close(fig)
    assert plot_path.exists()


def test_plot_exchange_head_within_one_hour() -> None:
    """Plots the head and the flows within one hour against small explicit steps.

    Three cases: a full aquifer that drains (the head drops fast through the small
    confined storage, then slowly once below the top); a disconnected losing river (the
    head rises at a constant rate until the disconnected head, then exponentially); and
    an embanked river (the head rises to the aquifer top, then settles between the top
    and the river, where seepage flows through to the drains). The trajectory head is
    what the kernel follows; the head it writes back is lowered by the drainage only.
    """
    scenarios: list[tuple[str, ExchangeCase, float]] = [
        ("Full aquifer drains", NORMAL_EXCHANGE_CASE, 10.3),
        ("Disconnected losing river", NORMAL_EXCHANGE_CASE, 4.5),
        ("Embanked river", EMBANKED_EXCHANGE_CASE, 9.5),
    ]
    fig, axes = plt.subplots(2, 3, figsize=(16, 9), sharex=True)
    times_hours: np.ndarray = np.linspace(0.0, 1.0, 41)
    for column, (title, case, initial_head_m) in enumerate(scenarios):
        written_back_head_m, drainage_m3, seepage_m3, trajectory_head_m = (
            _exchange_for_duration(case, np.array(initial_head_m), times_hours)
        )
        explicit_time, explicit_head, explicit_drained, explicit_seeped = (
            _exchange_explicit(case, initial_head_m, hours=1.0, steps=20_000)
        )
        # the exact solution matches small explicit steps at every sampled time
        sample: np.ndarray = np.searchsorted(explicit_time, times_hours)
        np.testing.assert_allclose(trajectory_head_m, explicit_head[sample], atol=2e-3)
        np.testing.assert_allclose(
            drainage_m3, explicit_drained[sample], rtol=2e-3, atol=50.0
        )
        np.testing.assert_allclose(
            seepage_m3, explicit_seeped[sample], rtol=2e-3, atol=50.0
        )

        ax_head: plt.Axes = axes[0, column]
        ax_head.plot(
            explicit_time,
            explicit_head,
            color="grey",
            linewidth=4,
            alpha=0.5,
            label="small explicit steps",
        )
        ax_head.plot(
            times_hours,
            trajectory_head_m,
            "o",
            color="black",
            markersize=3,
            label="trajectory head (exact, kernel)",
        )
        ax_head.plot(
            times_hours,
            written_back_head_m,
            "--",
            color="tab:red",
            label="head written back (drainage only)",
        )
        _draw_exchange_levels(ax_head, case)
        ax_head.set_title(f"{title} (start {initial_head_m} m)")
        ax_head.set_ylabel("Head (m)")
        ax_head.grid(True, alpha=0.3)
        ax_head.legend(fontsize=7)

        ax_flow: plt.Axes = axes[1, column]
        ax_flow.plot(
            explicit_time, explicit_seeped, color="tab:blue", linewidth=4, alpha=0.3
        )
        ax_flow.plot(
            explicit_time, explicit_drained, color="tab:orange", linewidth=4, alpha=0.3
        )
        ax_flow.plot(
            times_hours,
            seepage_m3,
            "o",
            color="tab:blue",
            markersize=3,
            label="potential seepage (kernel)",
        )
        ax_flow.plot(
            times_hours,
            drainage_m3,
            "o",
            color="tab:orange",
            markersize=3,
            label="drainage (kernel)",
        )
        ax_flow.set_xlabel("Time within the hour (hours)")
        ax_flow.set_ylabel("Cumulative volume (m3)")
        ax_flow.grid(True, alpha=0.3)
        ax_flow.legend(fontsize=7)
    fig.suptitle(
        "Groundwater-river exchange within one hour: exact piecewise solution "
        "(dots) against small explicit steps (wide lines)"
    )
    plt.tight_layout()
    plot_path: Path = output_folder_groundwater / "exchange_head_within_one_hour.png"
    plt.savefig(plot_path)
    plt.close(fig)
    assert plot_path.exists()


def test_plot_exchange_with_a_river_that_runs_dry() -> None:
    """Plots a day of hourly exchange in which the river runs dry at noon.

    Every hour the kernel gives the potential seepage, the routing decides how much the
    river actually supplies, and add_river_seepage_to_aquifer adds that to the head.
    While the river supplies all of it, the hourly steps follow the continuous solution
    exactly; once it is dry, the head stops rising.
    """
    from geb.hydrology.groundwater import (
        add_river_seepage_to_aquifer,
        exchange_groundwater_with_rivers,
    )

    case: ExchangeCase = {
        "drain_level_m": 8.0,
        "drain_conductance_m2_per_hour": 1e5,
        "river_stage_m": 8.0,
        "seepage_conductance_m2_per_hour": 2e4,
        "maximum_seepage_m3_per_hour": 1e9,
        "aquifer_top_m": 10.0,
        "storage_coefficient_m2": 2e5,
        "confined_storage_coefficient_m2": 2e4,
    }
    initial_head_m: float = 6.0
    hours: int = 24
    hour_river_runs_dry: int = 12

    def array(value: float) -> np.ndarray:
        return np.array([value], dtype=np.float64)

    head_m: np.ndarray = array(initial_head_m)
    remaining_m3: np.ndarray = array(1e18)
    drainage_m3: np.ndarray = np.zeros(1)
    potential_seepage_m3: np.ndarray = np.zeros(1, dtype=np.float32)
    head_per_hour_m: list[float] = [initial_head_m]
    potential_per_hour_m3: list[float] = []
    actual_per_hour_m3: list[float] = []
    for hour in range(hours):
        exchange_groundwater_with_rivers(
            head_m=head_m,
            drain_elevation_m=array(case["drain_level_m"]),
            drain_conductance_m2_per_hour=array(case["drain_conductance_m2_per_hour"]),
            river_stage_m=array(case["river_stage_m"]).astype(np.float32),
            seepage_conductance_m2_per_hour=array(
                case["seepage_conductance_m2_per_hour"]
            ),
            maximum_seepage_m3_per_hour=array(case["maximum_seepage_m3_per_hour"]),
            aquifer_top_m=array(case["aquifer_top_m"]),
            storage_coefficient_m2=array(case["storage_coefficient_m2"]),
            confined_storage_coefficient_m2=array(
                case["confined_storage_coefficient_m2"]
            ),
            drainage_m3=drainage_m3,
            potential_seepage_m3=potential_seepage_m3,
            remaining_storage_m3=remaining_m3,
        )
        # the head is below the river: nothing drains, and the head is not yet raised
        assert drainage_m3[0] == 0.0
        assert head_m[0] == head_per_hour_m[-1]
        # the routing: the river supplies all potential seepage until it runs dry
        actual_seepage_m3: np.ndarray = (
            potential_seepage_m3.copy()
            if hour < hour_river_runs_dry
            else np.zeros(1, dtype=np.float32)
        )
        add_river_seepage_to_aquifer(
            head_m,
            actual_seepage_m3,
            array(case["aquifer_top_m"]),
            array(case["storage_coefficient_m2"]),
            array(case["confined_storage_coefficient_m2"]),
            remaining_m3,
        )
        head_per_hour_m.append(float(head_m[0]))
        potential_per_hour_m3.append(float(potential_seepage_m3[0]))
        actual_per_hour_m3.append(float(actual_seepage_m3[0]))

    # continuous solution while the river supplies all seepage
    timescale_hours: float = (
        case["storage_coefficient_m2"] / case["seepage_conductance_m2_per_hour"]
    )
    continuous_time_hours: np.ndarray = np.linspace(0.0, hours, 241)
    continuous_head_m: np.ndarray = case["river_stage_m"] - (
        case["river_stage_m"] - initial_head_m
    ) * np.exp(-continuous_time_hours / timescale_hours)
    hourly_time: np.ndarray = np.arange(hours + 1)
    np.testing.assert_allclose(
        head_per_hour_m[: hour_river_runs_dry + 1],
        continuous_head_m[::10][: hour_river_runs_dry + 1],
        rtol=1e-5,
    )
    # once the river is dry the head stays where it was
    np.testing.assert_array_equal(
        head_per_hour_m[hour_river_runs_dry:],
        head_per_hour_m[hour_river_runs_dry],
    )

    fig, (ax_head, ax_seepage) = plt.subplots(2, 1, figsize=(10, 8), sharex=True)
    ax_head.plot(
        continuous_time_hours,
        continuous_head_m,
        color="grey",
        linewidth=4,
        alpha=0.5,
        label="continuous solution if the river never runs dry",
    )
    ax_head.plot(
        hourly_time,
        head_per_hour_m,
        "o-",
        color="black",
        markersize=4,
        label="head after each hour (kernel + actual seepage)",
    )
    ax_head.axhline(
        case["river_stage_m"],
        color="tab:blue",
        linestyle=":",
        label="river level = drain level",
    )
    ax_head.axvline(hour_river_runs_dry, color="tab:red", linewidth=0.8)
    ax_head.set_ylabel("Head (m)")
    ax_head.grid(True, alpha=0.3)
    ax_head.legend(fontsize=8)

    bar_hours: np.ndarray = np.arange(hours) + 0.5
    ax_seepage.bar(
        bar_hours,
        potential_per_hour_m3,
        width=0.8,
        color="tab:blue",
        alpha=0.3,
        label="potential seepage (kernel)",
    )
    ax_seepage.bar(
        bar_hours,
        actual_per_hour_m3,
        width=0.4,
        color="tab:blue",
        label="actual seepage (what the river supplies)",
    )
    ax_seepage.axvline(
        hour_river_runs_dry, color="tab:red", linewidth=0.8, label="river runs dry"
    )
    ax_seepage.set_xlabel("Time (hours)")
    ax_seepage.set_ylabel("Seepage per hour (m3)")
    ax_seepage.grid(True, alpha=0.3)
    ax_seepage.legend(fontsize=8)
    fig.suptitle(
        "Hourly coupling with routing: the kernel gives the potential seepage,\n"
        "only the seepage the river supplies raises the head"
    )
    plt.tight_layout()
    plot_path: Path = output_folder_groundwater / "exchange_river_runs_dry.png"
    plt.savefig(plot_path)
    plt.close(fig)
    assert plot_path.exists()


def test_specific_storage_gives_the_confined_storage_coefficient() -> None:
    """Specific storage summed over the layers of a column is the storage coefficient.

    Every layer of a cell has the same specific storage, so a two-layer column stores
    as much per metre of head rise as a one-layer column.
    """
    from geb.hydrology.groundwater import (
        CONFINED_STORAGE_COEFFICIENT,
        get_specific_storage_per_m,
    )

    layer_boundary_elevation_m: np.ndarray = np.array(
        [[100.0, 5.0], [50.0, 4.0], [-950.0, -6.0]], dtype=np.float32
    )
    specific_storage_per_m: np.ndarray = get_specific_storage_per_m(
        layer_boundary_elevation_m
    )
    assert specific_storage_per_m.shape == (2, 2)
    np.testing.assert_allclose(
        (
            specific_storage_per_m
            * (layer_boundary_elevation_m[:-1] - layer_boundary_elevation_m[1:])
        ).sum(axis=0),
        CONFINED_STORAGE_COEFFICIENT,
        rtol=1e-6,
    )
    np.testing.assert_array_equal(specific_storage_per_m[0], specific_storage_per_m[1])
    with pytest.raises(ValueError, match="positive thickness"):
        get_specific_storage_per_m(np.array([[1.0], [1.0]], dtype=np.float32))


def test_modflow_full_cell_stores_water_in_confined_storage() -> None:
    """Water in cells that fill to above their top is stored as GEB's storage function says."""
    parameters: ModFlowParams = deepcopy(default_params)
    layer_boundary_elevation_m: np.ndarray = parameters["layer_boundary_elevation"]
    thickness_m: np.ndarray = (
        layer_boundary_elevation_m[:-1] - layer_boundary_elevation_m[1:]
    )
    storage_coefficient: float = 0.001
    parameters["specific_storage"] = (storage_coefficient / thickness_m).astype(
        np.float32
    )
    # heads 0.5 m below the top of the hill-shaped aquifer: the water flows to the
    # foot of the hill and fills the cells there to above their top
    parameters["heads"] = parameters["heads"] + 1.5
    parameters["boundary_heads"] = parameters["boundary_heads"] + 1.5
    sim: ModFlowSimulation = ModFlowSimulation(**parameters)
    storage_before_m3: float = sim.groundwater_content_m3.sum()

    recharge_m: np.ndarray = np.full((YSIZE, XSIZE), 1e-4)
    recharge_m[9, 11] = 0.0  # no recharge in the constant-head boundary cell
    sim.set_recharge_m3(compress(recharge_m * cell_area, sim.basin_mask))
    sim.step()

    assert (sim.heads[0] > layer_boundary_elevation_m[0] + 0.1).any()
    # specific yield up to the top and confined storage above it hold what came in
    assert math.isclose(
        storage_before_m3 + np.nansum(sim.recharge_m3) + sim.boundary_flow_m3.sum(),
        sim.groundwater_content_m3.sum(),
        abs_tol=0.01,
        rel_tol=0.0,
    )
    sim.finalize()


def test_get_conductivity_depth_decay_factor() -> None:
    """The conductivity of a layer decreases with its depth and with the slope."""
    from geb.hydrology.groundwater import get_conductivity_depth_decay_factor

    slope = np.array([0.0, 0.1, 0.3])
    # one layer of 100 m
    boundaries = np.array([[100.0, 100.0, 100.0], [0.0, 0.0, 0.0]])
    factor = get_conductivity_depth_decay_factor(boundaries, slope)
    assert factor.shape == (1, 3)
    # flat: e-folding depth 120 m; steep: 7.5 m; very steep: 5 m
    expected = [
        (1.5 + 120.0 * (1.0 - math.exp(-98.5 / 120.0))) / 100.0,
        (1.5 + 7.5 * (1.0 - math.exp(-98.5 / 7.5))) / 100.0,
        (1.5 + 5.0 * (1.0 - math.exp(-98.5 / 5.0))) / 100.0,
    ]
    np.testing.assert_allclose(factor[0], expected, rtol=1e-6)
    assert (np.diff(factor[0]) < 0).all()

    # a layer within the upper 1.5 m keeps its conductivity
    shallow = get_conductivity_depth_decay_factor(
        np.array([[10.0], [9.0]]), np.array([0.1])
    )
    np.testing.assert_allclose(shallow, 1.0)

    # two layers have the same transmissivity as one layer over the same depth
    two = get_conductivity_depth_decay_factor(
        np.array([[100.0], [60.0], [0.0]]), np.array([0.1])
    )
    one = get_conductivity_depth_decay_factor(
        np.array([[100.0], [0.0]]), np.array([0.1])
    )
    np.testing.assert_allclose(two[0] * 40.0 + two[1] * 60.0, one[0] * 100.0)
    assert two[1, 0] < two[0, 0]


def test_radial_resistance_matches_van_der_molen_wesseling() -> None:
    """Horizontal plus radial resistance give the exact steady state of parallel drains.

    Van der Molen and Wesseling (1991), Table 2 (exact solution, drain radius 0.05 m):
    thickness of Hooghoudt's equivalent layer d for aquifer thickness D and drain
    spacing S. In steady state the head midway is s S^2 / (8 K d), the horizontal part
    s S^2 / (8 K D) plus the radial part s c_radial.
    """
    from geb.hydrology.groundwater import get_aquifer_drain_conductance

    # (D, S, d) in m
    table = [
        (0.5, 10.0, 0.44),
        (1.0, 20.0, 0.81),
        (2.0, 20.0, 1.21),
        (2.0, 100.0, 1.77),
        (5.0, 40.0, 2.38),
        (5.0, 200.0, 4.10),
        (10.0, 25.0, 1.93),
        (10.0, 200.0, 6.54),
    ]
    for thickness, spacing, equivalent_depth in table:
        length = spacing / 2.0
        conductance = get_aquifer_drain_conductance(
            hydraulic_conductivity_m_per_day=np.array([1.0], dtype=np.float32),
            thickness_below_stream_m=np.array([thickness], dtype=np.float32),
            height_above_stream_m=np.array([0.0], dtype=np.float32),
            hillslope_length_m=np.array([length], dtype=np.float32),
            cell_area_m2=np.array([1.0], dtype=np.float32),
            stream_wetted_perimeter_m=np.pi * 0.05,
        )[0]
        radial_days = 1.0 / conductance - 4.0 * length**2 / (np.pi**2 * thickness)
        computed = spacing**2 / 8.0 / (spacing**2 / (8.0 * thickness) + radial_days)
        np.testing.assert_allclose(computed, equivalent_depth, rtol=0.02)


def test_radial_resistance_slows_thick_aquifers() -> None:
    """No radial resistance when the stream reaches the base; it grows with the thickness."""
    from geb.hydrology.groundwater import get_aquifer_drain_conductance

    thickness = np.array([0.1, 2.0, 50.0, 200.0, 2000.0], dtype=np.float32)
    length = np.full(5, 300.0, dtype=np.float32)
    conductance = get_aquifer_drain_conductance(
        hydraulic_conductivity_m_per_day=np.ones(5, dtype=np.float32),
        thickness_below_stream_m=thickness,
        height_above_stream_m=np.zeros(5, dtype=np.float32),
        hillslope_length_m=length,
        cell_area_m2=np.ones(5, dtype=np.float32),
    )
    horizontal_only = np.pi**2 * thickness / (4.0 * length**2)
    np.testing.assert_allclose(conductance[:2], horizontal_only[:2], rtol=1e-5)
    factor = conductance / horizontal_only
    assert np.all(np.diff(factor[1:]) < 0) and np.all(factor > 0)


def test_drainage_conductance_includes_flow_above_stream_level() -> None:
    """T = K (D + 2 h / pi) with h the mean head; with the stream at the layer base only h counts."""
    from types import SimpleNamespace

    from geb.hydrology.groundwater import GroundWater, get_aquifer_drain_conductance

    gw = GroundWater.__new__(GroundWater)
    gw.grid = cast(
        Any,
        SimpleNamespace(
            var=SimpleNamespace(
                cell_area=np.full(2, 1e6, dtype=np.float32),
                # top layer from 0 to 50 m in both cells
                layer_boundary_elevation=np.array(
                    [[50.0, 50.0], [0.0, 0.0], [-50.0, -50.0]], dtype=np.float32
                ),
                groundwater_hydraulic_conductivity_m_per_day=np.full(
                    (2, 2), 1.0, dtype=np.float32
                ),
            )
        ),
    )
    gw.hydrology = cast(
        Any,
        SimpleNamespace(
            karst=SimpleNamespace(karst_fraction=np.zeros(2, dtype=np.float32))
        ),
    )
    gw.model = cast(
        Any,
        SimpleNamespace(
            config={
                "hydrology": {
                    "groundwater": {"hydraulic_conductivity_multiplier": 1.0},
                    "karst": {"conduit_spacing_m": 500.0},
                }
            }
        ),
    )
    # cell 0: stream at the layer base (D ~ 0); cell 1: 30 m of aquifer below the stream
    gw._drain_stream_level_m = np.array([0.1, 30.0], dtype=np.float32)
    gw._drain_hillslope_length_m = np.full(2, 300.0, dtype=np.float32)
    gw._drain_thickness_below_stream_m = np.array([0.1, 30.0], dtype=np.float32)
    # the land lies 20-50 m above the stream: the water table stays below it, so the
    # full hillslope length drains (no active drainage network beyond the stream)
    gw._stream_elevation_m = gw._drain_stream_level_m.copy()
    gw._land_height_percentiles_m = np.repeat(
        np.linspace(20.0, 50.0, 11, dtype=np.float32)[:, np.newaxis], 2, axis=1
    )

    head = np.array([10.1, 40.0])  # 10 m above the stream in both cells
    conductance = gw.get_drainage_conductance(head)
    expected = get_aquifer_drain_conductance(
        hydraulic_conductivity_m_per_day=np.ones(2, dtype=np.float32),
        thickness_below_stream_m=gw._drain_thickness_below_stream_m,
        height_above_stream_m=np.full(2, 10.0, dtype=np.float32),
        hillslope_length_m=gw._drain_hillslope_length_m,
        cell_area_m2=gw.grid.var.cell_area,
    )
    np.testing.assert_allclose(conductance, expected, rtol=1e-6)
    # below the stream level only the aquifer below the stream conducts
    low = gw.get_drainage_conductance(np.array([0.0, 20.0]))
    assert low[0] < conductance[0] / 10 and low[1] < conductance[1]

    # karst: the matrix also drains to the conduits (half the conduit spacing as flow
    # length), in parallel with the streams
    gw.hydrology.karst.karst_fraction = np.array([0.0, 0.5], dtype=np.float32)
    with_karst = gw.get_drainage_conductance(head)
    np.testing.assert_allclose(with_karst[0], conductance[0], rtol=1e-6)
    conduit = get_aquifer_drain_conductance(
        hydraulic_conductivity_m_per_day=np.ones(1, dtype=np.float32),
        thickness_below_stream_m=np.array([30.0], dtype=np.float32),
        height_above_stream_m=np.array([10.0], dtype=np.float32),
        hillslope_length_m=np.array([250.0], dtype=np.float32),
        cell_area_m2=np.array([1e6], dtype=np.float32),
    )
    np.testing.assert_allclose(
        with_karst[1], conductance[1] + 0.5 * conduit[0], rtol=1e-5
    )


def test_zone_height_above_cell_stream_uses_the_cell_stream_level() -> None:
    """Zone heights are measured from the stream level of the cell, not the nearest stream."""
    from geb.hydrology.groundwater import get_zone_height_above_cell_stream_m

    # one grid cell of 2 x 2 subgrid pixels: zone 0 at 30 and 32 m, zone 1 at 60 and 62 m
    elevation = np.array([[30.0, 32.0], [60.0, 62.0]])
    zones = np.array([[0, 0], [1, 1]], dtype=np.int16)
    stream = np.array([[10.0]])
    height = get_zone_height_above_cell_stream_m(elevation, zones, stream, 3)
    assert np.isclose(height[0, 0, 0], 21.0)
    assert np.isclose(height[1, 0, 0], 51.0)
    assert np.isnan(height[2, 0, 0])


def test_zone_below_the_cell_stream_level_has_its_water_table_at_the_surface() -> None:
    """Only the height above the cell's stream counts, also where it is negative.

    A zone whose land lies below the stream level of the cell (a floodplain below the
    river surface) is not lifted to its height above the nearest stream: its water
    table lies at the surface.
    """
    from geb.hydrology.groundwater import (
        get_water_table_depth_per_zone,
        get_zone_height_above_cell_stream_m,
    )

    # stream level 10 m; zone 0 land at 8 and 9 m (1-2 m below it), zone 1 at 30 and 32 m
    elevation = np.array([[8.0, 9.0], [30.0, 32.0]])
    zones = np.array([[0, 0], [1, 1]], dtype=np.int16)
    height = get_zone_height_above_cell_stream_m(
        elevation, zones, np.array([[10.0]]), 2
    )
    assert np.isclose(height[0, 0, 0], -1.5)
    depth = get_water_table_depth_per_zone(
        head_above_stream_m=np.zeros(2, dtype=np.float32),
        zone_height_above_stream_m=height[:, 0, 0].astype(np.float32),
        zone_position=np.array([0.25, 0.75], dtype=np.float32),
    )
    np.testing.assert_allclose(depth, [0.0, 21.0])


def test_aquifer_bottom_at_least_50_m_below_the_stream() -> None:
    """Outside hard rock the aquifer reaches at least 50 m below the stream level."""
    from geb.hydrology.groundwater import (
        MINIMUM_AQUIFER_DEPTH_BELOW_STREAM_M,
        get_aquifer_bottom_elevation,
    )

    # cell 0: GLOBGM bottom 30 m below the stream, lowered; cell 1: 200 m below, kept
    layer_boundary_elevation_m: np.ndarray = np.array(
        [[100.0, 100.0], [60.0, -110.0]], dtype=np.float32
    )
    stream_level_m = np.array([90.0, 90.0], dtype=np.float32)
    bottom_m = get_aquifer_bottom_elevation(
        layer_boundary_elevation_m,
        stream_level_m,
        np.full(2, np.nan, dtype=np.float32),
    )
    np.testing.assert_allclose(
        bottom_m, [90.0 - MINIMUM_AQUIFER_DEPTH_BELOW_STREAM_M, -110.0]
    )
    assert bottom_m.dtype == np.float32


def test_aquifer_bottom_at_the_weathering_front_in_hard_rock() -> None:
    """In hard rock the aquifer ends at the weathering front, at least 1 m below its top."""
    from geb.hydrology.groundwater import (
        MINIMUM_HARD_ROCK_AQUIFER_THICKNESS_M,
        get_aquifer_bottom_elevation,
    )

    # cell 0: front 5 m below the stream (shallower than the 50 m floor);
    # cell 1: stream above the aquifer top, the front would lie above the top;
    # cell 2: not hard rock
    layer_boundary_elevation_m: np.ndarray = np.array(
        [[100.0, 100.0, 100.0], [50.0, 50.0, 50.0]], dtype=np.float32
    )
    stream_level_m = np.array([90.0, 103.0, 90.0], dtype=np.float32)
    weathering_depth_m = np.array([5.0, 2.0, np.nan], dtype=np.float32)
    bottom_m = get_aquifer_bottom_elevation(
        layer_boundary_elevation_m, stream_level_m, weathering_depth_m
    )
    np.testing.assert_allclose(
        bottom_m, [85.0, 100.0 - MINIMUM_HARD_ROCK_AQUIFER_THICKNESS_M, 40.0]
    )


def test_zone_position_along_hillslope() -> None:
    """Each zone lies at the middle of its share of the land, from the stream upwards."""
    from geb.hydrology.groundwater import get_zone_position_along_hillslope

    zone_fraction = np.array([[0.5, 1.0], [0.25, 0.0], [0.25, 0.0]], dtype=np.float32)
    position = get_zone_position_along_hillslope(zone_fraction)
    np.testing.assert_allclose(position[:, 0], [0.25, 0.625, 0.875])
    np.testing.assert_allclose(position[0, 1], 0.5)


def test_zone_position_rejects_missing_zone_fractions() -> None:
    """Missing zone fractions are an input error, not land without zones."""
    from geb.hydrology.groundwater import get_zone_position_along_hillslope

    with pytest.raises(AssertionError):
        get_zone_position_along_hillslope(
            np.array([[0.5, np.nan], [0.5, np.nan]], dtype=np.float32)
        )


def test_water_table_depth_follows_the_dupuit_ellipse() -> None:
    """The water table rises from the stream to the divide; its mean is the cell head."""
    from geb.hydrology.groundwater import get_water_table_depth_per_zone

    head_above_stream_m = np.float32(10.0)
    zone_height_m = np.float32(100.0)
    # at the stream the water table is at the stream level, at the divide it is 4/pi
    # times the head above the stream
    depth_m = get_water_table_depth_per_zone(
        head_above_stream_m=np.full(3, head_above_stream_m, dtype=np.float32),
        zone_height_above_stream_m=np.full(3, zone_height_m, dtype=np.float32),
        zone_position=np.array([0.0, 0.5, 1.0], dtype=np.float32),
    )
    np.testing.assert_allclose(
        depth_m,
        [
            100.0,
            100.0 - 10.0 * 4.0 / np.pi * np.sqrt(0.75),
            100.0 - 10.0 * 4.0 / np.pi,
        ],
        rtol=1e-6,
    )
    # the mean of the ellipse over the hillslope is the cell head
    x = (np.arange(100000, dtype=np.float64) + 0.5) / 100000
    mean_water_table_m = (
        100.0
        - get_water_table_depth_per_zone(
            head_above_stream_m=np.full(x.size, 10.0, dtype=np.float32),
            zone_height_above_stream_m=np.full(x.size, 100.0, dtype=np.float32),
            zone_position=x.astype(np.float32),
        )
    ).mean()
    np.testing.assert_allclose(mean_water_table_m, 10.0, rtol=1e-4)


def test_water_table_depth_head_below_stream_and_land_below_water_table() -> None:
    """A head below the stream gives a flat water table at the head; never negative."""
    from geb.hydrology.groundwater import get_water_table_depth_per_zone

    depth_m = get_water_table_depth_per_zone(
        head_above_stream_m=np.array([-5.0, 20.0], dtype=np.float32),
        zone_height_above_stream_m=np.array([3.0, 1.0], dtype=np.float32),
        zone_position=np.array([1.0, 1.0], dtype=np.float32),
    )
    np.testing.assert_allclose(depth_m, [8.0, 0.0])


def test_saturated_fraction_follows_the_head() -> None:
    """Land below the head is saturated; none below the lowest land, all above the top."""
    from geb.hydrology.groundwater import get_saturated_fraction

    # land evenly from 0 to 10 m above the stream; a flat cell at 1 m
    heights = np.stack([np.linspace(0.0, 10.0, 11), np.full(11, 1.0)], axis=1).astype(
        np.float32
    )
    for head, expected in (
        (-1.0, (0.0, 0.0)),
        (0.0, (0.0, 0.0)),
        (2.5, (0.25, 1.0)),
        (10.0, (1.0, 1.0)),
    ):
        fraction = get_saturated_fraction(
            np.array([head, head], dtype=np.float32), heights
        )
        np.testing.assert_allclose(fraction, expected, atol=1e-6)


def test_active_drainage_length_shrinks_with_the_saturated_fraction() -> None:
    """The flow length is the unsaturated part of the hillslope, at least 30 m."""
    from geb.hydrology.groundwater import (
        MIN_ACTIVE_DRAINAGE_LENGTH_M,
        get_active_drainage_length_m,
    )

    length = get_active_drainage_length_m(
        np.array([400.0, 400.0, 400.0], dtype=np.float32),
        np.array([0.0, 0.5, 1.0], dtype=np.float32),
    )
    np.testing.assert_allclose(length, [400.0, 200.0, MIN_ACTIVE_DRAINAGE_LENGTH_M])


def test_drainage_conductance_grows_as_the_valley_bottom_saturates() -> None:
    """A head that reaches the land shortens the flow length and raises the conductance."""
    from types import SimpleNamespace

    from geb.hydrology.groundwater import GroundWater

    gw = GroundWater.__new__(GroundWater)
    gw.grid = cast(
        Any,
        SimpleNamespace(
            var=SimpleNamespace(
                cell_area=np.full(1, 1e6, dtype=np.float32),
                layer_boundary_elevation=np.array(
                    [[50.0], [0.0], [-50.0]], dtype=np.float32
                ),
                groundwater_hydraulic_conductivity_m_per_day=np.full(
                    (2, 1), 1.0, dtype=np.float32
                ),
            )
        ),
    )
    gw.hydrology = cast(
        Any,
        SimpleNamespace(
            karst=SimpleNamespace(karst_fraction=np.zeros(1, dtype=np.float32))
        ),
    )
    gw.model = cast(
        Any,
        SimpleNamespace(
            config={
                "hydrology": {
                    "groundwater": {"hydraulic_conductivity_multiplier": 1.0},
                    "karst": {"conduit_spacing_m": 500.0},
                }
            }
        ),
    )
    gw._drain_stream_level_m = np.array([20.0], dtype=np.float32)
    gw._stream_elevation_m = gw._drain_stream_level_m.copy()
    gw._drain_hillslope_length_m = np.array([300.0], dtype=np.float32)
    gw._drain_thickness_below_stream_m = np.array([20.0], dtype=np.float32)
    # land evenly 0-10 m above the stream
    gw._land_height_percentiles_m = np.linspace(0.0, 10.0, 11, dtype=np.float32)[
        :, np.newaxis
    ]
    conductances = [
        float(gw.get_drainage_conductance(np.array([20.0 + h]))[0])
        for h in (0.0, 2.5, 5.0)
    ]
    assert conductances[0] < conductances[1] < conductances[2]
