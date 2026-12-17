"""Convert a reconstructed polyline (sequence of 3-D points, stopping end
listed last) into fixed-step segments compatible with larndsim's data loader.

The convention follows reconstruct_seg_01.py:
  * step size = seg_step (default 0.01 cm).
  * `range` is a residual-range accumulator seeded at (start_range + seg_step/2)
    at the stopping end and growing by dx/2 per step.
  * `dEdx` = NIST(range), `dE = dEdx * dx`.
  * All timing fields set to zero.
"""
import numpy as np

from .dedx_table import dEdx_by_range
from .io import SEGMENT_DTYPE


def _resample_polyline(polyline, seg_step):
    """Walk `polyline` (ordered start→end) in equal arc-length steps and
    return a (M, 3) array of segment-start points plus the final end point.
    Last step is shorter to end exactly at the final point."""
    P = np.asarray(polyline, dtype=float)
    if P.ndim != 2 or P.shape[1] != 3 or P.shape[0] < 2:
        raise ValueError(f"polyline must be (N, 3) with N>=2, got {P.shape}")
    seg_vecs = np.diff(P, axis=0)
    seg_lens = np.linalg.norm(seg_vecs, axis=1)
    cum = np.concatenate([[0.0], np.cumsum(seg_lens)])
    total = cum[-1]
    if total <= 0:
        raise ValueError("polyline has zero length")

    out = [P[0]]
    s = seg_step
    i = 0
    while s < total:
        # advance i to the polyline edge containing arc length s
        while i < len(seg_lens) and cum[i + 1] < s:
            i += 1
        if i >= len(seg_lens):
            break
        frac = (s - cum[i]) / seg_lens[i]
        out.append(P[i] + frac * seg_vecs[i])
        s += seg_step
    out.append(P[-1])
    return np.asarray(out)


def polyline_to_segments(event_id, traj_id, polyline_stopping_last,
                        seg_step=0.01, start_range=0.1, pdg_id=2212,
                        file_traj_id=None, file_vertex_id=0):
    """Convert a polyline (ordered so the **last** point is the stopping end)
    into a `segments` record array. Residual-range grows from the stopping end
    outward — matches reconstruct_seg_01.py.

    `file_traj_id` defaults to `event_id` to match the straight-line reco's
    convention (`file_traj_id = event_id`, `file_vertex_id = 0`).

    Returns a structured numpy array of dtype SEGMENT_DTYPE.
    """
    polyline = np.asarray(polyline_stopping_last, dtype=float)
    # Reverse so index 0 is the stopping end — segments will step away from stop.
    pline_from_stop = polyline[::-1]
    pts = _resample_polyline(pline_from_stop, seg_step)
    n_steps = len(pts) - 1

    seg = np.zeros(n_steps, dtype=SEGMENT_DTYPE)
    seg["event_id"] = event_id
    seg["traj_id"] = traj_id
    seg["file_traj_id"] = event_id if file_traj_id is None else file_traj_id
    seg["file_vertex_id"] = file_vertex_id
    seg["pdg_id"] = pdg_id
    seg["pixel_plane"] = 0
    seg["n_electrons"] = 0
    seg["long_diff"] = 0.0
    seg["tran_diff"] = 0.0

    for i in range(n_steps):
        a = pts[i]      # closer to stop
        b = pts[i + 1]  # farther from stop
        seg[i]["x_end"], seg[i]["y_end"], seg[i]["z_end"] = a
        seg[i]["x_start"], seg[i]["y_start"], seg[i]["z_start"] = b
        seg[i]["x"] = 0.5 * (a[0] + b[0])
        seg[i]["y"] = 0.5 * (a[1] + b[1])
        seg[i]["z"] = 0.5 * (a[2] + b[2])
        dx = float(np.linalg.norm(a - b))
        seg[i]["dx"] = dx

    # Residual-range accumulator. Each segment's `range` is the arc length
    # from the stopping end to the segment CENTER, so step-to-step it grows
    # by one full `dx`, not half (dx/2 was a bug: it compressed the range
    # axis by 2× and biased dEdx = NIST(range) toward the Bragg peak,
    # pulling Ab down to the lower-range floor in the fit).
    #
    # Reference: production straight-line output
    # (output_...-reco_pos_dE_seg_step_0.01cm_...) has range span ≈ sum(dx).
    r_prev = 0.0
    for i in range(n_steps):
        if i == 0:
            seg[i]["range"] = start_range + seg[i]["dx"] * 0.5
        else:
            seg[i]["range"] = r_prev + seg[i]["dx"]
        r_prev = seg[i]["range"]

    seg["dEdx"] = dEdx_by_range(seg["range"])
    seg["dE"] = seg["dEdx"] * seg["dx"]
    seg["range_dE"] = 0.0
    return seg
