"""Piecewise-linear trajectory fit with break-point search.

Model: two linear segments joined at a break point along the arc-length axis.
Upstream segment (MIP region, far from stop) is one line; downstream segment
(Bragg region, near stop) is another. Break point is found by minimizing total
perpendicular-distance² to the two lines.

Why this is better than one-line PCA for stopping protons:
    * Multiple scattering at low pβ bends the trajectory at the Bragg end.
    * A single line through all hits splits that bend across both ends,
      biasing the stopping point by ~0.5–2 mm.
    * One free break point captures the dominant mode of that bend.
"""
from __future__ import annotations

import numpy as np


def _fit_line_svd(pts):
    """Return (centroid, direction) of best-fit line through pts (unit vec)."""
    c = pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
    d = Vt[0]
    return c, d / (np.linalg.norm(d) + 1e-30)


def _line_project(pts, centroid, direction):
    """Return per-point (arc coord t, perp distance) for pts on the line."""
    X = pts - centroid
    t = X @ direction
    perp = np.linalg.norm(X - np.outer(t, direction), axis=1)
    return t, perp


def _single_line_fit(pts, Q):
    """One-line baseline for comparison. Returns polyline (2 pts) + diag."""
    c, d = _fit_line_svd(pts)
    t, _ = _line_project(pts, c, d)
    pA = c + t.min() * d
    pB = c + t.max() * d
    return np.stack([pA, pB]), float((_line_project(pts, c, d)[1]).sum())


def piecewise_two_segment_fit(pts, Q, min_hits_per_segment=5, n_breaks=25):
    """Fit two linear segments joined at a break point.

    pts : (N, 3) hit positions in drift-swapped coords (drift, y, z_lateral).
    Q   : (N,)   hit charges (used only to decide which end stops — see end_id).

    Returns dict:
        polyline      : (3, 3) — [upstream_end, break_point, stopping_end]
        residual_sum  : total perpendicular distance² (metric; smaller better)
        break_t       : arc-length coord of break point on the one-line PCA axis
        n_up, n_down  : hit counts per segment
    """
    pts = np.asarray(pts, dtype=float)
    N = pts.shape[0]
    if N < 2 * min_hits_per_segment + 1:
        # Fall back to a single-line fit.
        poly, resid = _single_line_fit(pts, Q)
        c, d = _fit_line_svd(pts)
        return dict(polyline=np.stack([poly[0], 0.5 * (poly[0] + poly[1]), poly[1]]),
                    residual_sum=resid, break_t=0.0, n_up=N, n_down=0,
                    direction_global=d)

    # 1-D parametrization: project everything onto global PCA axis.
    c_glob, d_glob = _fit_line_svd(pts)
    t_glob, _ = _line_project(pts, c_glob, d_glob)
    order = np.argsort(t_glob)
    pts_s = pts[order]
    t_s = t_glob[order]

    # Candidate break points: evenly spaced in rank order, excluding
    # min_hits_per_segment at each end.
    lo_rank = min_hits_per_segment
    hi_rank = N - min_hits_per_segment
    if hi_rank <= lo_rank + 1:
        poly, resid = _single_line_fit(pts, Q)
        return dict(polyline=np.stack([poly[0], 0.5 * (poly[0] + poly[1]), poly[1]]),
                    residual_sum=resid, break_t=0.0, n_up=N, n_down=0,
                    direction_global=d_glob)

    rank_candidates = np.linspace(lo_rank, hi_rank, min(n_breaks, hi_rank - lo_rank)).astype(int)
    rank_candidates = np.unique(rank_candidates)

    best = None
    for r in rank_candidates:
        up_pts = pts_s[:r]
        dn_pts = pts_s[r:]
        c_u, d_u = _fit_line_svd(up_pts)
        c_d, d_d = _fit_line_svd(dn_pts)
        tu, perp_u = _line_project(up_pts, c_u, d_u)
        td, perp_d = _line_project(dn_pts, c_d, d_d)
        resid = float((perp_u ** 2).sum() + (perp_d ** 2).sum())
        if best is not None and resid >= best["residual_sum"]:
            continue
        # ---------- endpoint construction (robust) ----------
        # The two sub-lines may have arbitrary direction signs. Define
        # orientation using the GLOBAL axis so the "far" end of the up-fit
        # is on one side and the far end of the down-fit is on the other.
        # Here `t_s` ordering goes global-axis increasing; up_pts = pts_s[:r]
        # correspond to small global-t, dn_pts to large global-t.
        # Orient each local direction so it increases with global-t.
        if (c_u + tu.max() * d_u) @ d_glob < (c_u + tu.min() * d_u) @ d_glob:
            d_u = -d_u; tu = -tu
        if (c_d + td.max() * d_d) @ d_glob < (c_d + td.min() * d_d) @ d_glob:
            d_d = -d_d; td = -td
        # Now "far_small" = min-projection = global-axis start side (upstream)
        # "near_big"  = max-projection = global-axis end side (near break)
        up_end_far   = c_u + tu.min() * d_u    # outermost upstream
        up_end_near  = c_u + tu.max() * d_u    # at break-point side (upstream)
        dn_end_near  = c_d + td.min() * d_d    # at break-point side (downstream)
        dn_end_far   = c_d + td.max() * d_d    # outermost downstream
        break_pt = 0.5 * (up_end_near + dn_end_near)
        # Guard: if the two sub-lines strongly disagree, the midpoint can
        # land far from the hit cloud. Clip the break to the global PCA span.
        break_t_global = (break_pt - c_glob) @ d_glob
        tg_min, tg_max = float(t_glob.min()), float(t_glob.max())
        if break_t_global < tg_min or break_t_global > tg_max:
            break_pt = c_glob + np.clip(break_t_global, tg_min, tg_max) * d_glob
        best = dict(
            polyline=np.stack([up_end_far, break_pt, dn_end_far]),
            residual_sum=resid,
            break_t=float(t_s[r]),
            n_up=int(r), n_down=int(N - r),
            direction_global=d_glob,
        )
    return best
