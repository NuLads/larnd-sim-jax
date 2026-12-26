"""Hit-level preprocessing — matches reconstruct_seg_01.py conventions."""
from typing import Dict

import numpy as np
from sklearn.cluster import DBSCAN


def dbscan_cluster(pts, eps=3.0, min_samples=10):
    """Simple DBSCAN wrapper. Returns the fitted estimator so caller can
    access `labels_`."""
    return DBSCAN(eps=eps, min_samples=min_samples).fit(pts)


def max_q_by_yz(points, Q, t, y_col=1, z_col=2, mode="t", round_decimals=None):
    """For each unique (y, z) pixel, keep the hit with the largest `mode`
    value (`mode="t"` → latest, closest to cathode; `mode="Q"` → largest Q).
    Returns array of indices into the input arrays.
    """
    pts = np.asarray(points, dtype=float)
    y = pts[:, y_col]
    z = pts[:, z_col]
    if round_decimals is not None:
        y = np.round(y, round_decimals)
        z = np.round(z, round_decimals)
    val = np.asarray(Q if mode == "Q" else t, dtype=float)
    # Group by (y, z) via lex-sort; keep argmax of `val` per group.
    order = np.lexsort((val, z, y))  # last key is primary → (y, z) adjacent
    y_s, z_s, val_s = y[order], z[order], val[order]
    # Group boundaries where (y, z) changes.
    change = np.concatenate([[True], (y_s[1:] != y_s[:-1]) | (z_s[1:] != z_s[:-1])])
    group_id = np.cumsum(change) - 1
    n_groups = group_id[-1] + 1 if len(group_id) else 0
    # Within each group, the last element has the max `val` because
    # we lex-sorted with val as the first (fastest-varying) key.
    group_end = np.concatenate([group_id[1:] != group_id[:-1], [True]])
    keep_in_sorted = np.where(group_end)[0]
    keep = order[keep_in_sorted]
    return np.sort(keep.astype(int))


def select_primary_cluster(pts, Q, tk, eps=3.0, min_samples=10, n_pix_cut=5) -> Dict:
    """Run DBSCAN; return the largest cluster (by #pixels) above the pixel-cut
    threshold, deduplicated to one hit per (y, z) pixel.

    The deduplication keeps the latest hit of each pixel (closest to the
    cathode). On a track steep in drift a pixel records several hits along
    the drift direction, so the deduplicated set is missing the anode-side
    stretch of each pixel, and the track's anode-side end in particular.
    The full cluster is therefore also returned (``*_all``) for callers that
    need the track ends.

    Returns dict with keys: pts, Q, tk (deduplicated) and pts_all, Q_all,
    tk_all (every hit of the cluster), or None if no good cluster.
    """
    pts = np.asarray(pts, dtype=float)
    if pts.ndim != 2 or pts.shape[0] < max(1, int(min_samples)):
        # DBSCAN requires at least 1 sample and will produce no cluster
        # below `min_samples`. Short-circuit so sklearn doesn't crash on
        # empty/under-populated batches.
        return None
    db = dbscan_cluster(pts, eps=eps, min_samples=min_samples)
    labels = db.labels_
    cluster_ids = [c for c in np.unique(labels) if c >= 0]
    if not cluster_ids:
        return None

    # Pick the cluster with the most unique (y,z) pixels above threshold.
    best = None
    best_npix = 0
    for ci in cluster_ids:
        mask = labels == ci
        n_pix = len({(float(y), float(z)) for y, z in pts[mask, 1:]})
        if n_pix < n_pix_cut:
            continue
        if n_pix > best_npix:
            best_npix = n_pix
            best = ci
    if best is None:
        return None

    mask = labels == best
    ct_pts = pts[mask]
    ct_Q = Q[mask]
    ct_tk = tk[mask]
    keep = max_q_by_yz(ct_pts, ct_Q, ct_tk, y_col=1, z_col=2, mode="t")
    return dict(pts=ct_pts[keep], Q=ct_Q[keep], tk=ct_tk[keep],
                pts_all=ct_pts, Q_all=ct_Q, tk_all=ct_tk)
