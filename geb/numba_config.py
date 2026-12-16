"""Numba settings shared by all jitted functions in GEB."""

# Whether numba writes compiled functions to disk and reuses them in later processes,
# which skips compilation at the start of every run. Numba keys its cache on the source
# file of each jitted function only, so a change in a constant or in an inlined function
# from another file is not seen and stale compiled code runs silently: set to False
# while developing such code.
NUMBA_CACHE: bool = True

# Fast-math flags of the land surface kernel (`land_surface_model`). Every function the
# kernel calls takes the flags of the kernel: the helpers with `inline="always"`, and
# also a helper without it, whose compiled version is then reused by its other callers.
# Numba's cache does not see a change of these flags: clear the numba cache (*.nbi,
# *.nbc) after changing them. Each flag gives up bit-identical IEEE arithmetic for
# speed, so results change at rounding level:
#   contract: a multiplication followed by an addition becomes one fused multiply-add;
#   arcp: a division may become a multiplication by the reciprocal (the compiler does
#       this mostly for a divisor that is used more than once);
#   reassoc: sums and products may be reordered.
# Together they make the kernel about 9 % faster with unchanged water and enthalpy
# balance residuals. Never add the flags below, nor `fastmath=True` or "fast", which
# contain them (tests/test_numba_fastmath.py fails on them anywhere in GEB):
#   ninf: the compiler assumes no value is infinite. The land surface uses infinity on
#       purpose (an infinite radiative resistance in the reference evapotranspiration,
#       `np.isfinite` on the maximum capillary rise) and returned NaN with it;
#   nnan: the compiler assumes no value is NaN and removes `np.isnan` tests, so a NaN
#       from a bug no longer reaches the balance checks. In the routing it removed such
#       a test and lakes released no water while the water balance still closed;
#   nsz: the sign of zero is ignored; it gave no speed and doubled the soil enthalpy
#       balance residual.
# "afn" (approximate math functions) is left out because it changes nothing in the
# compiled code.
NUMBA_FASTMATH: set[str] = {"contract", "arcp", "reassoc"}
