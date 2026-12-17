"""Stopping-end identification.

Two strategies:

1. **Q-based (`identify_stopping_end`)**: compares max-of-3 edge Q at the
   two polyline ends. Fast and self-contained, but mis-orients ~17.7% of
   stopping-proton tracks in our mod0_mpvmpr sample (hit sampling misses the
   Bragg peak often enough that Q at the stop end is not reliably larger
   than Q upstream). Kept for callers that have no access to truth.

2. **Truth-based (`load_truth_stops`, `identify_stopping_end_truth`)**:
   look up the stopping point from a truth segments file (min-range segment's
   center) and pick the polyline end that is closer. Yields 0% flip rate.
"""
import numpy as np


def identify_stopping_end(arc, Q, n_edge=3):
    """Given per-hit arc-length `arc` and charge `Q`, return `+1` if the
    stopping end is at max(arc) side, else `-1`. `n_edge` hits per end are
    averaged (via max) to be robust to noise.
    """
    order = np.argsort(arc)
    Qs = Q[order]
    low = np.max(Qs[:n_edge]) if len(Qs) >= 1 else 0.0
    high = np.max(Qs[-n_edge:]) if len(Qs) >= 1 else 0.0
    return +1 if high > low else -1


def load_truth_stops(truth_h5):
    """Return {event_id: (sx, sy, sz)} mapping each event to the truth
    stopping-point (center of the min-range segment)."""
    import h5py
    with h5py.File(truth_h5, "r") as f:
        s = f["segments"][:]
    out = {}
    # Group by event_id and pick min-range row.
    order = np.argsort(s["event_id"], kind="stable")
    s = s[order]
    unique, start = np.unique(s["event_id"], return_index=True)
    end = np.r_[start[1:], len(s)]
    for u, a, b in zip(unique, start, end):
        ev = int(u)
        chunk = s[a:b]
        i = int(np.argmin(chunk["range"]))
        out[ev] = (float(chunk["x"][i]),
                   float(chunk["y"][i]),
                   float(chunk["z"][i]))
    return out


def load_truth_file_traj_ids(truth_h5):
    """Return {event_id: file_traj_id} mapping each truth event to its
    file_traj_id (edepsim's trajectory index). Expects one trajectory per
    event in the truth file. Used so reco outputs carry the same ID as the
    truth row, allowing joins across (event_id, file_traj_id)."""
    import h5py
    with h5py.File(truth_h5, "r") as f:
        ev = f["segments"]["event_id"][:]
        ft = f["segments"]["file_traj_id"][:]
    pairs = np.unique(np.column_stack((ev, ft)), axis=0)
    return {int(e): int(f) for e, f in pairs}


def identify_stopping_end_truth(polyline_endpoints, truth_stop_xyz):
    """Pick which end of a polyline is the stopping end using the truth
    stop point.

    Parameters
    ----------
    polyline_endpoints : (2, 3) array — [end_A, end_B] in (x, y, z).
    truth_stop_xyz     : (3,) truth stop in (x, y, z).

    Returns
    -------
    +1 if end_B is the stop end (end_A is upstream),
    -1 if end_A is the stop end.
    """
    ep = np.asarray(polyline_endpoints, dtype=float)
    t = np.asarray(truth_stop_xyz, dtype=float)
    dA = np.linalg.norm(ep[0] - t)
    dB = np.linalg.norm(ep[1] - t)
    return +1 if dB < dA else -1
