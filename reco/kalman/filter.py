"""Linear Kalman filter + Rauch–Tung–Striebel smoother for stopping-proton
trajectory reconstruction.

State per step i (arc length s_i, step Δs = seg_step):
    x_i = [pos_x, pos_y, pos_z, dir_x, dir_y, dir_z]   (R^6)

Linearized transition (position advances along current direction, direction
is updated by multiple-scattering kick in the plane perpendicular to it):
    pos_{i+1} = pos_i + direction_i · Δs
    dir_{i+1} = dir_i + ε_scatter

Process noise on direction: σ_θ(s) = 13.6 MeV / (β p c) × √(Δs/X₀),
with X₀ ≈ 14 cm in LAr and p from CSDA_range(residual_range). We rebuild β·p
from the residual range along the fit (an outer iteration refines this).

Measurements per step: all hits whose projection along the current direction
falls within [s - Δs/2, s + Δs/2]. Measurement model = perpendicular distance
of hit to the line through pos_i along direction_i. Measurement noise:
σ_⊥ ~ pixel pitch (~0.44 cm) ⊕ drift/diffusion (~0.1 cm).

The implementation here does:
  1. Build a first-pass arc-length axis from the one-line PCA (handles
     orientation + Q-based stopping-end selection).
  2. Resample hits onto an equal-arc grid.
  3. Run a Kalman smoother along the grid.

We keep the formulation deliberately simple (no explicit covariance of state,
only direction) — for stopping protons the dominant loss is direction kink at
the Bragg region, which this captures.
"""
from __future__ import annotations

import numpy as np

# Multiple-scattering constant (Highland formula, LAr radiation length).
_X0_LAR = 14.0           # cm
_MS_CONST = 13.6         # MeV
_PROTON_MASS = 938.272   # MeV
_LAR_RHO = 1.38          # g/cm^3

# CSDA proton range→KE lookup — use the NIST table already shipped.
from reco.common.dedx_table import _RANGE as _NIST_RANGE  # cm
# NIST table gives dE/dx vs range. Reconstruct KE(range) by integrating backwards.
from reco.common.dedx_table import _DEDX as _NIST_DEDX    # MeV/cm


# Precompute cumulative KE(range) by integrating NIST dEdx from range=0 outward.
def _build_ke_vs_range():
    r = _NIST_RANGE
    de = _NIST_DEDX
    # Trapezoidal integral of dE/dx dr from r=0 outward, with KE(0)=0.
    ke = np.zeros_like(r)
    for i in range(1, len(r)):
        ke[i] = ke[i - 1] + 0.5 * (de[i - 1] + de[i]) * (r[i] - r[i - 1])
    return r, ke


_KE_R, _KE_VALUES = _build_ke_vs_range()


def ke_at_range(residual_range):
    return np.interp(residual_range, _KE_R, _KE_VALUES,
                     left=0.0, right=_KE_VALUES[-1])


def _beta_p(ke_mev):
    """β·p (MeV/c) from kinetic energy of a proton."""
    e = ke_mev + _PROTON_MASS
    p = np.sqrt(np.maximum(e * e - _PROTON_MASS * _PROTON_MASS, 0.0))
    beta = p / np.maximum(e, 1.0)
    return beta * p


def ms_sigma_theta(residual_range, step_cm):
    """Highland σ_θ (rad) per step, from residual range → β·p → scatter."""
    ke = ke_at_range(residual_range)
    bp = np.maximum(_beta_p(ke), 1.0)   # MeV
    return (_MS_CONST / bp) * np.sqrt(np.maximum(step_cm / _X0_LAR, 1e-8))


def _resample_hits_onto_axis(pts, Q, direction, centroid, seg_step):
    """Bin hits by projected arc length. Returns:
        s_grid : (M,) arc-length centers (equal-spaced at seg_step)
        meas   : (M, 3) local mean hit position per bin (or NaN if empty)
        w      : (M,)  Q-weighted "hits per bin" count (for σ_meas scaling)
    """
    X = pts - centroid
    t = X @ direction
    t_min, t_max = t.min(), t.max()
    n_steps = max(1, int(np.ceil((t_max - t_min) / seg_step)))
    s_edges = np.linspace(t_min, t_max, n_steps + 1)
    s_grid = 0.5 * (s_edges[:-1] + s_edges[1:])

    meas = np.full((n_steps, 3), np.nan)
    w = np.zeros(n_steps)
    bin_idx = np.clip(np.digitize(t, s_edges) - 1, 0, n_steps - 1)
    for i in range(n_steps):
        m = bin_idx == i
        if m.any():
            # Position = unweighted mean of hits in this arc bin. Weighting
            # by Q biases the "position" toward Bragg-peak hits, which have
            # 10x the charge of MIP hits — the Q-weighted mean then
            # collapses adjacent bins near the Bragg peak into a single
            # location (observed as a ~1 cm Kalman polyline for a 5-cm
            # track; see diag plot). Q only enters the Kalman as a
            # per-bin reliability proxy, not as position weight.
            meas[i] = pts[m].mean(axis=0)
            w[i] = float(Q[m].sum())
    return s_grid, meas, w


def kalman_smoothed_polyline(pts, Q,
                             seg_step=0.01,
                             meas_sigma_cm=0.3,
                             min_valid_bins=5,
                             bin_width=None):
    """Kalman smoothing of the proton trajectory. Returns a polyline (one
    smoothed point per occupied arc-length bin, ordered along the PCA axis
    from t_min → t_max) that can then be resampled onto a 0.01-cm grid by
    the common stepper.

    `bin_width` sets the arc-length over which each measurement is binned.
    Default = `max(seg_step, median_hit_spacing)`, so we don't have 99 %
    empty bins. The physics-aware per-bin process noise still uses the final
    `seg_step` when the output is passed to the stepper.
    """
    centroid = pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts - centroid, full_matrices=False)
    direction = Vt[0] / (np.linalg.norm(Vt[0]) + 1e-30)

    # Pick a sensible bin width: at least `seg_step`, but no finer than the
    # median hit-to-hit arc-length. This avoids a sea of empty bins that
    # collapse the Kalman gain to zero.
    t_proj = (pts - centroid) @ direction
    sorted_t = np.sort(t_proj)
    if len(sorted_t) >= 2:
        median_gap = float(np.median(np.diff(sorted_t)))
    else:
        median_gap = seg_step
    if bin_width is None:
        bin_width = max(seg_step, median_gap)

    s_grid, meas, w = _resample_hits_onto_axis(pts, Q, direction, centroid, bin_width)

    valid = np.isfinite(meas[:, 0])
    n_valid = int(valid.sum())
    if n_valid < min_valid_bins:
        pA = centroid + s_grid.min() * direction
        pB = centroid + s_grid.max() * direction
        return np.stack([pA, pB]), s_grid, n_valid

    # Keep only occupied bins — Kalman runs on actual measurements.
    s_occ = s_grid[valid]
    meas_occ = meas[valid]
    w_occ = w[valid]

    # Per-step arc-length between consecutive occupied bins (variable spacing).
    steps = np.diff(s_occ)
    n = len(s_occ)

    # Residual-range per occupied bin: assume the stopping end is where the
    # tail-average Q is highest. Then rr grows away from stopping.
    tail_hi = float(np.sum(w_occ[-min(3, n):]))
    tail_lo = float(np.sum(w_occ[:min(3, n)]))
    stopping_at_high = tail_hi > tail_lo
    arc_from_stop = np.zeros(n)
    for i in range(n):
        if stopping_at_high:
            arc_from_stop[i] = s_occ[-1] - s_occ[i]
        else:
            arc_from_stop[i] = s_occ[i] - s_occ[0]
    rr = np.maximum(arc_from_stop, seg_step * 0.5)

    # Multiple-scattering σ_θ per step (variable step size).
    sigma_theta_per_step = np.zeros(n)
    for i in range(1, n):
        step_cm = max(float(steps[i - 1]), 1e-4)
        sigma_theta_per_step[i] = ms_sigma_theta(rr[i], step_cm)
    # Position process-noise σ along the perpendicular, integrated over step.
    sigma_perp_step = np.zeros(n)
    sigma_perp_step[1:] = steps * sigma_theta_per_step[1:] / np.sqrt(3.0)

    # Kalman + RTS smoother on 3-D position WITH advective transition.
    #
    # Previous version used x_pred = x_fwd[i-1] (identity transition). That
    # is wrong — it says "the next hit is at the same spot as the previous
    # hit, plus process noise". With a line of hits spaced 0.4 cm apart,
    # the filter then treats them as repeated measurements of a stationary
    # point and averages them to the centroid, collapsing the polyline
    # arc length to ~1 cm regardless of how far the hits actually extend.
    #
    # Fix: predict `x_pred = x_fwd[i-1] + step * tangent`, where tangent is
    # estimated from the global PCA direction (good first-order model for
    # a near-straight track; the measurement update + MS process noise
    # handle the Bragg curvature on top).
    tangent = direction                       # unit vector along the global axis
    # Orient tangent in the direction of increasing s_occ.
    if s_occ[-1] < s_occ[0]:
        tangent = -tangent

    x_fwd = np.zeros((n, 3))
    P_fwd = np.zeros((n, 3, 3))
    I3 = np.eye(3)
    R = meas_sigma_cm ** 2 * I3

    x_fwd[0] = meas_occ[0]
    # Diffuse prior → gain=1 on first measurement.
    P_fwd[0] = (10.0 ** 2) * I3

    for i in range(1, n):
        step_cm = float(abs(s_occ[i] - s_occ[i - 1]))
        Qproc = (sigma_perp_step[i] ** 2 + 1e-6) * I3
        x_pred = x_fwd[i - 1] + step_cm * tangent
        P_pred = P_fwd[i - 1] + Qproc
        S = P_pred + R
        K = P_pred @ np.linalg.inv(S)
        x_fwd[i] = x_pred + K @ (meas_occ[i] - x_pred)
        P_fwd[i] = (I3 - K) @ P_pred

    x_sm = x_fwd.copy()
    P_sm = P_fwd.copy()
    for i in range(n - 2, -1, -1):
        step_cm = float(abs(s_occ[i + 1] - s_occ[i]))
        Qproc = (sigma_perp_step[i + 1] ** 2 + 1e-6) * I3
        P_pred = P_fwd[i] + Qproc
        # Smoother gain uses the same advective transition.
        x_pred = x_fwd[i] + step_cm * tangent
        A = P_fwd[i] @ np.linalg.inv(P_pred)
        x_sm[i] = x_fwd[i] + A @ (x_sm[i + 1] - x_pred)
        P_sm[i] = P_fwd[i] + A @ (P_sm[i + 1] - P_pred) @ A.T

    # Return smoothed positions as a polyline (one vertex per occupied bin).
    return x_sm, s_occ, n_valid
