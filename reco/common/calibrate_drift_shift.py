"""Calibrate the drift correction of the recos (drift_adjust="calib") from MC truth.

For every pixel of a track, the reference is the truth charge over it: the truth
segments whose (y, lateral) centre lies inside the pixel's footprint, weighted by
deposited energy dE (n_electrons is not filled in the truth files). The latest
hit of the pixel, the one the recos keep, is compared with the dE-weighted
centroid of their drift distance from the anode,

    offset = D_latest - D_truth     [cm, + = the hit says later than the truth]

and per bin of the track's truth |cos(angle to drift)| a straight line
offset = a + b * D is fitted (|offset| < 2 cm). Pixels with less than 20 % of
their track's median pixel dE are left out (edge pixels clipped by the footprint).
Only events with event_id % 2 == PARITY are used, so the other half stays free
for validation.

    python3 -m reco.common.calibrate_drift_shift --hits <larndsim hits .h5> \
        --truth <truth segments .h5> --out reco/common/drift_shift_calib.csv
"""
import argparse

import h5py
import numpy as np

from reco.common.io import iter_tracks
from reco.common.preprocess import select_primary_cluster

PITCH = 0.4434      # cm
X_ANODE = 30.27     # cm
EDGES = np.array([0.0, 0.3, 0.5, 0.6, 0.7, 0.8, 0.9, 0.966])
CLIP = 2.0          # cm


def pixel_offsets(hits_h5, truth_h5, parity=0, limit=None):
    """Per pixel: (event_id, truth |cos|, D_truth, D_latest, truth dE)."""
    with h5py.File(truth_h5, "r") as f:
        s = f["segments"]
        T = {k: s[k][:] for k in ["event_id", "x", "y", "z", "dE", "range"]}
    o = np.argsort(T["event_id"], kind="stable")
    for k in T:
        T[k] = T[k][o]
    uev, a = np.unique(T["event_id"], return_index=True)
    b = np.r_[a[1:], len(o)]
    span = {int(e): (i, j) for e, i, j in zip(uev, a, b) if int(e) % 2 == parity}
    rows = []
    for _, ev, pts, Q, tk in iter_tracks(hits_h5, limit=limit):
        if ev not in span:
            continue
        sel = select_primary_cluster(pts, Q, tk)
        if sel is None:
            continue
        A, TA = sel["pts_all"], sel["tk_all"]
        i, j = span[ev]
        tx, ty, tz = (T[k][i:j].astype(float) for k in ("x", "y", "z"))
        tw, tR = T["dE"][i:j].astype(float), T["range"][i:j]
        iu, iv = np.argmax(tR), np.argmin(tR)
        d = np.array([tx[iu] - tx[iv], ty[iu] - ty[iv], tz[iu] - tz[iv]])
        cos = abs(d[0]) / np.linalg.norm(d)
        tD = X_ANODE - np.abs(tx)
        key = np.round(A[:, 1] / PITCH * 2).astype(np.int64) * 100000 + np.round(A[:, 2] / PITCH * 2).astype(np.int64)
        _, inv = np.unique(key, return_inverse=True)
        track = []
        for p in range(inv.max() + 1):
            m = np.flatnonzero(inv == p)
            yc, zc = A[m[0], 1], A[m[0], 2]
            inside = (np.abs(ty - yc) < PITCH / 2) & (np.abs(tz - zc) < PITCH / 2)
            w = tw[inside].sum()
            if w <= 0:
                continue
            D_t = np.average(tD[inside], weights=tw[inside])
            D_l = X_ANODE - abs(A[m[np.argmax(TA[m])], 0])
            track.append((ev, cos, D_t, D_l, w))
        if track:
            track = np.array(track)
            rows.append(track[track[:, 4] >= 0.2 * np.median(track[:, 4])])
    return np.concatenate(rows)


def calibrate(P):
    """Rows (cos_lo, cos_hi, cos_center, a_cm, b_per_cm, n_pixels, mean_offset_cm)."""
    cos, D, off = P[:, 1], P[:, 2], P[:, 3] - P[:, 2]
    out = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (cos >= lo) & (cos < hi) & (np.abs(off) < CLIP)
        if k.sum() < 50:
            continue
        X = np.c_[np.ones(k.sum()), D[k]]
        (a, b), *_ = np.linalg.lstsq(X, off[k], rcond=None)
        c_mean = cos[k].mean()      # bin centre = mean |cos| of its pixels
        out.append((lo, hi, c_mean, a, b, int(k.sum()), off[k].mean()))
    return np.array(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", required=True, help="larndsim hit-level .h5")
    ap.add_argument("--truth", required=True, help="truth segments .h5 (its events are the sample)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parity", type=int, default=0)
    ap.add_argument("--limit", type=int, default=None)
    args = ap.parse_args()
    P = pixel_offsets(args.hits, args.truth, args.parity, args.limit)
    rows = calibrate(P)
    np.savetxt(args.out, rows, delimiter=",", fmt="%.6g",
               header=f"cos_lo,cos_hi,cos_center,a_cm,b_per_cm,n_pixels,mean_offset_cm  "
                      f"(offset = D_latest - D_truth = a + b*D; events with event_id % 2 == {args.parity}, "
                      f"{len(np.unique(P[:, 0]))} tracks, {len(P)} pixels; truth {args.truth.split('/')[-1]})")
    for r in rows:
        print(f"  |cos| {r[0]:.2f}-{r[1]:.3f} (mean {r[2]:.3f}): a {r[3]:+.4f} cm, b {r[4]*10:+.5f} cm per 10 cm, "
              f"n {int(r[5])}, mean offset {r[6]:+.4f} cm")


if __name__ == "__main__":
    main()
