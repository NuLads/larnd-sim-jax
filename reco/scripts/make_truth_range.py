"""Test input: a reco segment file with its residual range measured from the true stopping point.

The reco trajectory is kept as it is. Only `range` (and the NIST `dEdx`, `dE` that follow from it)
changes: per track the true stop (the truth R = 0 point, extrapolated from the truth segments
nearest the stop) is projected onto the reco direction at the stopping end, and every segment's
range is shifted by the distance from that point to the reco R = 0 point,

    R_new = R_reco + (S_reco - S_truth) · u        u: reco direction at the stop, pointing upstream

so a reco stop that sits short of the true stop gets larger R everywhere. Segments with
R_new < --min_range are dropped (reco stop beyond the true stop). Where the reco stop is short,
the missing piece is NOT added: the track carries no charge between the true stop and the reco
stop. This isolates the residual-range error of a reco from its geometry.

    python3 -m reco.scripts.make_truth_range --reco RECO.h5 --truth TRUTH.h5 --output OUT.h5
"""
import argparse

import h5py
import numpy as np

from reco.common.dedx_table import dEdx_by_range


def stop_point(P, R, n=10):
    """R = 0 point of a track: P, R sorted by R; extrapolate along the first `n` segments."""
    k = min(n, len(R) - 1)
    u = P[k] - P[0]
    u = u / max(np.linalg.norm(u), 1e-12)
    return P[0] - R[0] * u, u


def groups(seg):
    o = np.lexsort((seg["range"], seg["event_id"]))
    ev, a = np.unique(seg["event_id"][o], return_index=True)
    b = np.r_[a[1:], len(o)]
    return o, {int(e): o[i:j] for e, i, j in zip(ev, a, b)}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reco", required=True)
    ap.add_argument("--truth", required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--min_range", type=float, default=0.05)
    args = ap.parse_args()
    with h5py.File(args.reco, "r") as f:
        seg = f["segments"][:]
    with h5py.File(args.truth, "r") as f:
        tru = f["segments"][:]
    _, RG = groups(seg)
    _, TG = groups(tru)
    xyz = lambda s, i: np.c_[s["x"][i], s["y"][i], s["z"][i]].astype(float)
    keep = np.ones(len(seg), bool)
    shift = {}
    for e, i in RG.items():
        if e not in TG:
            raise SystemExit(f"event {e} has no truth segments")
        j = TG[e]
        S_t, _ = stop_point(xyz(tru, j), tru["range"][j].astype(float))
        S_r, u = stop_point(xyz(seg, i), seg["range"][i].astype(float), n=50)
        d = float((S_r - S_t) @ u)
        shift[e] = d
        seg["range"][i] = seg["range"][i] + d
        keep[i[seg["range"][i] < args.min_range]] = False
    seg["dEdx"] = dEdx_by_range(seg["range"])
    seg["dE"] = seg["dEdx"] * seg["dx"]
    out = seg[keep]
    with h5py.File(args.output, "w") as f:
        f.create_dataset("segments", data=out)
    d = np.array(list(shift.values()))
    print(f"{len(shift)} tracks; range shift [cm]: mean {d.mean():+.4f}, median {np.median(d):+.4f}, "
          f"5-95 % {np.percentile(d, 5):+.3f} … {np.percentile(d, 95):+.3f}; dropped {np.count_nonzero(~keep):,} of {len(seg):,} segments → {args.output}")


if __name__ == "__main__":
    main()
