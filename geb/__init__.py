"""GEB simulates the environment, the individual behaviour of people, households and organizations - including their interactions - at small and large scale."""

import faulthandler
import logging
import os
import platform
import warnings
from importlib.resources import files
from pathlib import Path
from typing import cast

import netCDF4  # noqa: F401  # Needed to solve: https://github.com/pydata/xarray/issues/7259
import numpy as np
import numpy.typing as npt
import pandas as pd
import rioxarray  # noqa: F401  # needed for rioxarray to register itself as an xarray extension
import xarray as xr
from dotenv import load_dotenv
from llvmlite import binding
from numba import config, njit, prange, threading_layer

from geb.numba_config import NUMBA_CACHE
from geb.workflows.io import fetch_and_save

# set environment variable for GEB package directory
GEB_PACKAGE_DIR = cast(Path, files("geb"))
os.environ["GEB_PACKAGE_DIR"] = str(files("geb"))

# Load environment variables from .env file
load_dotenv()


SFINCS_VERSION: str = "2.5.0"
SFINCS_RELEASE_NAME: str = "Hautacam"

# Headers for map tile requests: the OpenStreetMap tile usage policy requires a user agent
# that identifies the application (the default of contextily is blocked).
TILE_REQUEST_HEADERS: dict[str, str] = {
    "User-Agent": "GEB (https://github.com/GEB-model/GEB)"
}

# Auto-detect whether we are on the Ada HPC cluster of the Vrije Universiteit Amsterdam. If so, set some environment variables accordingly.
if Path("/research/BETA-IVM-HPC/GEB").exists():
    os.environ["GEB_DATA_ROOT"] = "/research/BETA-IVM-HPC/GEB/datacatalog/"
    # make data written to the global cache readable by all users and writable by the group
    os.environ["GEB_SHARE_GLOBAL_CACHE"] = os.getenv("GEB_SHARE_GLOBAL_CACHE", "true")
    os.environ["SFINCS_BINARY"] = os.getenv(
        "SFINCS_BINARY",
        # optimised SFINCS 2.5.0 build (branch sfincs-optimisations; same results, faster)
        "/research/BETA-IVM-HPC/GEB/sfincs/bin/sfincs-optimised",
    )
    os.environ["SFINCS_BINARY_GPU"] = os.getenv(
        "SFINCS_BINARY_GPU",
        "/research/BETA-IVM-HPC/GEB/sfincs/bin/sfincs-gpu-optimised",
    )
    os.environ["SFINCS_CONTAINER"] = os.getenv(
        "SFINCS_CONTAINER",
        f"/ada-software/containers/sfincs-cpu_v{SFINCS_VERSION}-{SFINCS_RELEASE_NAME}.sif",
    )
    os.environ["SFINCS_CONTAINER_GPU"] = os.getenv(
        "SFINCS_CONTAINER_GPU",
        "/ada-software/containers/sfincs-gpu.coldeze_combo_ccall.sif",
    )
elif Path("/gpfs/work5/0/prjs2035/GEB").exists():
    os.environ["GEB_DATA_ROOT"] = "/gpfs/work5/0/prjs2035/GEB/datacatalog/"
    os.environ["GEB_SHARE_GLOBAL_CACHE"] = os.getenv("GEB_SHARE_GLOBAL_CACHE", "true")
    os.environ["SFINCS_BINARY"] = os.getenv(
        "SFINCS_BINARY",
        f"/gpfs/work5/0/prjs2035/GEB/sfincs/bin/sfincs-{SFINCS_VERSION}",
    )
    os.environ["SFINCS_BINARY_GPU"] = os.getenv(
        "SFINCS_BINARY_GPU",
        f"/gpfs/work5/0/prjs2035/GEB/sfincs/bin/sfincs-gpu-{SFINCS_VERSION}",
    )
    os.environ["SFINCS_CONTAINER"] = os.getenv(
        "SFINCS_CONTAINER",
        f"/gpfs/work5/0/prjs2035/GEB/containers/sfincs-cpu_v{SFINCS_VERSION}-{SFINCS_RELEASE_NAME}.sif",
    )  # not implemented yet
    os.environ["SFINCS_CONTAINER_GPU"] = os.getenv(
        "SFINCS_CONTAINER_GPU",
        "/gpfs/work5/0/prjs2035/GEB/containers/sfincs-gpu.coldeze_combo_ccall.sif",
    )  # not implemented yet
else:
    os.environ["GEB_SHARE_GLOBAL_CACHE"] = os.getenv("GEB_SHARE_GLOBAL_CACHE", "false")
    os.environ["SFINCS_RUNTIME"] = os.getenv("SFINCS_RUNTIME", "docker")
    os.environ["SFINCS_CONTAINER"] = os.getenv(
        "SFINCS_CONTAINER",
        f"deltares/sfincs-cpu:sfincs-v{SFINCS_VERSION}-{SFINCS_RELEASE_NAME}",
    )
    os.environ["SFINCS_CONTAINER_GPU"] = os.getenv(
        "SFINCS_CONTAINER_GPU", "mvanormondt/sfincs-gpu:coldeze_combo_ccall"
    )

TBB_VERSION: str = "2023.1.0"


MACOS_WORKQUEUE_WARNING: str = (
    "GEB is using numba's workqueue threading layer, because this numba has no TBB "
    "threading layer (the numba wheels from PyPI for macOS do not include it). On "
    "macOS, GEB runs several times slower with workqueue than with TBB. We recommend "
    "installing GEB with pixi (run `pixi install` in the GEB repository), which "
    "installs numba with TBB from conda-forge. See "
    "https://docs.geb.sh/getting_started/installation/"
)


def load_numba_threading_layer() -> None:
    """Set up the threading layer that numba uses to run parallel functions.

    GEB uses TBB, a very efficient threading layer for parallelizing CPU-bound tasks
    in Numba-compiled functions. On Linux and Windows this downloads (if needed) and
    loads the TBB shared library. On macOS, TBB is used when numba has its TBB
    threading layer (as in the conda-forge numba that the pixi environment
    installs); otherwise GEB falls back to the slower workqueue layer and warns.

    Notes:
        The numba wheels from PyPI for macOS do not include the bridge module between
        numba and TBB (`numba.np.ufunc.tbbpool`), and PyPI has no TBB for macOS. The
        conda-forge numba for macOS includes the bridge and links to the TBB library
        of the conda environment. The workqueue layer is part of numba itself, but it
        is not thread-safe: running parallel numba functions from several Python
        threads at the same time, or nesting parallel functions, aborts the process.

    """
    if platform.system() == "Darwin":
        macos_threading_layer: str = select_macos_threading_layer(
            tbb_threading_layer_available=numba_tbb_threading_layer_available()
        )
        config.THREADING_LAYER = macos_threading_layer  # ty:ignore[missing-attribute]
        _test_numba_threading_layer(macos_threading_layer)
        return

    load_tbb_library()
    _test_numba_threading_layer("tbb")


def numba_tbb_threading_layer_available() -> bool:
    """Check whether numba can load its TBB threading layer.

    Notes:
        Importing `numba.np.ufunc.tbbpool` also loads the TBB shared library it links
        to, so this fails both when numba was built without TBB (the PyPI wheels for
        macOS) and when the TBB library itself is missing.

    Returns:
        True if numba's TBB threading layer can be loaded, otherwise False.

    """
    try:
        import numba.np.ufunc.tbbpool  # noqa: F401  # ty:ignore[import-not-found]
    except ImportError:
        return False
    return True


def select_macos_threading_layer(tbb_threading_layer_available: bool) -> str:
    """Choose the numba threading layer on macOS, and warn when TBB is unavailable.

    Args:
        tbb_threading_layer_available: Whether numba can load its TBB threading layer.

    Returns:
        "tbb" when available, otherwise "workqueue".

    """
    if tbb_threading_layer_available:
        return "tbb"
    warnings.warn(MACOS_WORKQUEUE_WARNING, UserWarning, stacklevel=2)
    return "workqueue"


def load_tbb_library() -> None:
    """Download (if needed) and load the TBB shared library, and make numba use it.

    Raises:
        RuntimeError: If the platform is not supported.

    """
    bin_path: Path = GEB_PACKAGE_DIR / "bin" / "tbb"
    tbb_uncompressed_folder: Path = Path("oneapi-tbb-" + TBB_VERSION)

    if platform.system() == "Linux":
        tbb_platform: str = "lin"
        tbb_file: Path = Path("lib") / "intel64" / "gcc4.8" / "libtbb.so.12"
        tbb_compressed_file: str = f"{tbb_platform}.tgz"
    elif platform.system() == "Windows":
        tbb_platform: str = "win"
        tbb_file: Path = Path("redist") / "intel64" / "vc14" / "tbb12.dll"
        tbb_compressed_file: str = f"{tbb_platform}.zip"
    else:
        raise RuntimeError(f"Unsupported platform for TBB: {platform.system()}")

    tbb_path: Path = bin_path / tbb_platform
    tbb_library: Path = tbb_path / tbb_uncompressed_folder / tbb_file

    if not tbb_library.exists():
        tbb_url: str = f"https://github.com/uxlfoundation/oneTBB/releases/download/v{TBB_VERSION}/oneapi-tbb-{TBB_VERSION}-{tbb_compressed_file}"

        tbb_path.mkdir(parents=True, exist_ok=True)

        # download the TBB library
        print(
            f"Downloading TBB library from {tbb_url} to {tbb_path / tbb_compressed_file}"
        )
        fetch_and_save(
            url=tbb_url,
            file_path=tbb_path / tbb_compressed_file,
            logger=logging.getLogger("geb"),
        )

        # uncompress the TBB library
        if tbb_compressed_file.endswith(".tgz"):
            import tarfile

            with tarfile.open(tbb_path / tbb_compressed_file, "r:gz") as tar:
                tar.extractall(path=tbb_path, filter="data")
        elif tbb_compressed_file.endswith(".zip"):
            import zipfile

            with zipfile.ZipFile(tbb_path / tbb_compressed_file, "r") as zip_ref:
                zip_ref.extractall(path=tbb_path)

        (
            tbb_path / tbb_compressed_file
        ).unlink()  # remove compressed file after extraction

        assert tbb_path.exists(), f"tbb shared library not found at {tbb_path}"

    binding.load_library_permanently(str(tbb_library))

    # set threading layer
    config.THREADING_LAYER = "tbb"  # ty:ignore[missing-attribute]

    # test import
    from numba.np.ufunc import tbbpool  # noqa: F401 # ty: ignore[missing-module-member]
    from numba.np.ufunc.parallel import _check_tbb_version_compatible

    _check_tbb_version_compatible()


def _test_numba_threading_layer(expected_threading_layer: str) -> None:
    """Run a small parallel numba function and check which threading layer was used.

    Numba only starts its threading layer when the first parallel function runs, so a
    misconfigured layer only shows up by running one.

    Args:
        expected_threading_layer: Name of the threading layer numba should use, for
            example "tbb" or "workqueue".

    Raises:
        RuntimeError: If numba uses a different threading layer than expected.

    """

    @njit(parallel=True, cache=NUMBA_CACHE)
    def test_threading_layer() -> npt.NDArray[np.int32]:
        """Fill an array in parallel to make numba start its threading layer.

        Returns:
            Array with the values 0 to 9.

        """
        array = np.zeros(10, dtype=np.int32)
        for i in prange(10):
            array[i] = i
        return array

    test_threading_layer()

    if threading_layer() != expected_threading_layer:
        raise RuntimeError(
            f"Expected threading layer to be '{expected_threading_layer}', but got {threading_layer()}"
        )


if __debug__:
    import numba

    # By default, instead of causing an IndexError, accessing an out-of-bound index
    # of an array in a Numba-compiled function will return invalid values or lead
    # to an access violation error (it’s reading from invalid memory locations).
    # Setting BOUNDSCHECK to 1 will enable bounds checking for all array accesses
    numba.config.BOUNDSCHECK = 1  # ty:ignore[missing-attribute]

os.environ["NUMBA_ENABLE_AVX"] = "0"  # Enable AVX instructions
# os.environ["NUMBA_PARALLEL_DIAGNOSTICS"] = "4"

load_numba_threading_layer()

# xarray uses bottleneck for some operations to speed up computations
# however, some implementations are numerically unstable, so we disable it
xr.set_options(use_bottleneck=False, keep_attrs=True)

# pandas 4 will return a BaseOffset object instead of a string from infer_freq
pd.set_option("future.infer_freq_returns_offset", True)

# raise all numpy warnings as errors, to catch potential issues early on
np.seterr(divide="raise", over="raise", under="ignore", invalid="raise")

# force solving of all warnings as errors, to catch potential issues early on
warnings.simplefilter(action="error", category=FutureWarning)

# we don't want to miss any runtime warnings, as they can indicate potential issues in the code, so we also raise them as errors
warnings.simplefilter(action="error", category=RuntimeWarning)

faulthandler.enable()
