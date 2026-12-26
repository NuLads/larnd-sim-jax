"""Drift-axis correction applied to a reco polyline after the fit.

Every hit's drift coordinate comes from its timestamp. The latest hit of a
pixel, the one the recos keep, is stamped before the charge arrives, so the
fitted trajectory sits too close to the anode. Two corrections:

  "all"   the empirical constant of the prototype (reconstruct_seg_01.py):
          every vertex moves EMPIRICAL_X_ADJUST = 0.2 cm towards the cathode.
  "calib" an MC-truth calibration (reco/common/calibrate_drift_shift.py): the
          latest hit's offset from the truth charge centroid over its pixel,
              offset(c, D) = a(c) + b(c) * D        [cm, + = later than truth]
          with c = |cos(angle to drift)| of the track and D = drift distance
          from the anode, a and b interpolated linearly in c between bin
          centres. Each vertex moves by -offset in D: x -> x + offset * sign(x).
          For flat tracks a ≈ -0.21 cm (the 0.2 cm constant); it rises with c
          because on a steep track the latest hit comes from the cathode-most
          part of the pixel's stretch.
  "ends"  the 0.2 cm on the first and last vertex only (piecewise/Kalman
          files before 2026-12-24); "none" leaves the polyline as fitted.

The direction used for c is the polyline's end-to-end direction.
"""
import numpy as np

EMPIRICAL_X_ADJUST = 0.2   # cm towards the cathode
X_ANODE = 30.27            # cm, |x| of the anode planes (cathode at x = 0)
MODES = ("all", "ends", "none", "calib")


def load_drift_calib(path):
    """Return (cos_center, a_cm, b_per_cm) from a calibrate_drift_shift.py CSV."""
    c = np.loadtxt(path, delimiter=",", ndmin=2)
    return c[:, 2], c[:, 3], c[:, 4]


def calib_offset(c, D, calib):
    """Latest-hit offset (cm, + = later than truth) for |cos| c at drift distance D."""
    cc, a, b = calib
    return np.interp(c, cc, a) + np.interp(c, cc, b) * np.asarray(D)


def apply_drift_adjust(poly, mode, calib=None):
    """Apply the drift correction to `poly` (N x 3, drift along column 0) in place."""
    if mode not in MODES:
        raise ValueError(f"drift_adjust must be one of {MODES}, not {mode!r}")
    s = np.sign(poly[:, 0])
    s[s == 0] = 1.0
    if mode == "all":
        poly[:, 0] -= EMPIRICAL_X_ADJUST * s
    elif mode == "ends":
        poly[0, 0] -= EMPIRICAL_X_ADJUST * s[0]
        poly[-1, 0] -= EMPIRICAL_X_ADJUST * s[-1]
    elif mode == "calib":
        if calib is None:
            raise ValueError("drift_adjust='calib' needs a calibration (--drift_calib)")
        e = poly[-1] - poly[0]
        c = abs(e[0]) / (np.linalg.norm(e) + 1e-30)
        D = X_ANODE - np.abs(poly[:, 0])
        poly[:, 0] += calib_offset(c, D, calib) * s
    return poly
