"""Numba settings shared by all jitted functions in GEB."""

# Whether numba writes compiled functions to disk and reuses them in later processes,
# which skips compilation at the start of every run. Numba keys its cache on the source
# file of each jitted function only, so a change in a constant or in an inlined function
# from another file is not seen and stale compiled code runs silently: set to False
# while developing such code.
NUMBA_CACHE: bool = True

# Fast-math flags of the land surface kernel (`land_surface_model`), also applied to
# every function it calls. Numba's cache does not see a change of these flags: clear
# it (*.nbi, *.nbc) after changing them. Together about 9 % faster; results change at
# rounding level, with unchanged balance residuals:
#   contract: fused multiply-add; arcp: division by multiplying with the reciprocal;
#   reassoc: sums and products may be reordered.
# Never add these, nor `fastmath=True` or "fast" (tests/test_numba_fastmath.py fails):
#   ninf: the land surface uses infinity on purpose and returned NaN with it;
#   nnan: removes `np.isnan` tests, so NaNs from bugs escape the balance checks (in
#       the routing, lakes released no water while the balance still closed);
#   nsz: no speed gain and a doubled soil enthalpy balance residual.
# "afn" changes nothing in the compiled code.
NUMBA_FASTMATH: set[str] = {"contract", "arcp", "reassoc"}
