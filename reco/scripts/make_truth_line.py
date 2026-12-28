"""Test input: a straight line per track built from MC truth (fit configs B24, B25).

The line recos (B14 … B23) all model a track as one straight line through hits.
This builds the same kind of input with no hit at all, to measure what the
straight-line approximation alone does to the fit:

  --mode chord  one straight line from the true start to the true stop.
  --mode fit    the line fitted (SVD, equal weight per 0.01 cm truth segment)
                through the true segment centres, with the true start and stop
                projected on it. This is what a line reco would give if every
                hit sat exactly on the true track.

The true stop is the R = 0 point, extrapolated from the truth segments nearest
the stop (the truth file drops R < 0.05 cm), as in make_truth_range.py; the
true start is the start point of the segment with the largest R. The line is
cut into 0.01 cm segments with the same stepper and conventions as the recos
(reco/common/stepper.py): R measured along the line from its stop end,
segments with R < --min_range dropped, NIST dE/dx (the fit replaces it with the
flow dE/dx(R) under --use_dedx_density). A chord is a little shorter than the
scattered path (0.013 cm on average on a 200-track test), so the line's start
R is that much short.

    python3 -m reco.scripts.make_truth_line --truth TRUTH.h5 --mode chord --output OUT.h5
"""
import argparse
import time

import h5py
import numpy as np

from reco.common.io import write_segments
from reco.common.stepper import polyline_to_segments

MODES = ("chord", "fit")


def true_ends(c, n=10):
    """(start, stop, centres) of one track; `c` sorted by range ascending."""
    P = np.c_[c["x"], c["y"], c["z"]].astype(float)
    R = c["range"].astype(float)
    k = min(n, len(R) - 1)
    u = P[k] - P[0]
    u = u / max(np.linalg.norm(u), 1e-12)
    stop = P[0] - R[0] * u
    start = np.array([c["x_start"][-1], c["y_start"][-1], c["z_start"][-1]], dtype=float)
    return start, stop, P


def truth_line(c, mode):
    """Return the 2-point polyline [start, stop] and the per-track diagnostics."""
    start, stop, P = true_ends(c)
    if mode == "chord":
        c0, d = stop, (start - stop) / np.linalg.norm(start - stop)
        poly = np.stack([start, stop])
    else:
        c0 = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c0, full_matrices=False)
        d = vt[0] / np.linalg.norm(vt[0])
        poly = np.stack([c0 + d * ((start - c0) @ d), c0 + d * ((stop - c0) @ d)])
    # perpendicular distance of the true centres from the line, and its drift (x) part
    rel = P - c0
    perp = rel - np.outer(rel @ d, d)
    path = float(c["range"][-1] + 0.5 * c["dx"][-1])
    diag = dict(path=path, length=float(np.linalg.norm(poly[0] - poly[1])),
                rms_perp=float(np.sqrt((perp ** 2).sum(axis=1).mean())),
                mean_dx_drift=float(perp[:, 0].mean() * np.sign(P[:, 0].mean() or 1.0)),
                stop_off=float(np.linalg.norm(poly[1] - stop)),
                start_off=float(np.linalg.norm(poly[0] - start)))
    return poly, diag


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--truth", required=True, help="truth segments .h5 (the fit target's input)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--seg_step", type=float, default=0.01)
    ap.add_argument("--min_range", type=float, default=0.05)
    ap.add_argument("--limit", type=int, default=None, help="first N tracks only")
    args = ap.parse_args()
    t0 = time.time()
    with h5py.File(args.truth, "r") as f:
        s = f["segments"][:]
    o = np.lexsort((s["range"], s["event_id"]))
    s = s[o]
    ev, a = np.unique(s["event_id"], return_index=True)
    b = np.r_[a[1:], len(s)]
    if args.limit:
        ev, a, b = ev[:args.limit], a[:args.limit], b[:args.limit]
    out, diags = [], []
    for e, i, j in zip(ev, a, b):
        c = s[i:j]
        if len(np.unique(c["file_traj_id"])) != 1:
            raise SystemExit(f"event {e}: more than one trajectory")
        poly, dg = truth_line(c, args.mode)
        seg = polyline_to_segments(event_id=int(e), traj_id=0, polyline_stopping_last=poly,
                                   seg_step=args.seg_step, start_range=0.0,
                                   file_traj_id=int(c["file_traj_id"][0]))
        seg = seg[seg["range"] >= args.min_range]
        if len(seg) == 0:
            raise SystemExit(f"event {e}: no segment left")
        out.append(seg)
        diags.append(dg)
    out = np.concatenate(out)
    write_segments(args.output, out)
    g = {k: np.array([d[k] for d in diags]) for k in diags[0]}
    pct = lambda x: f"median {np.median(x):.4f}, 95 % {np.percentile(x, 95):.4f}, max {x.max():.4f}"
    print(f"mode {args.mode}: {len(diags)} tracks, {len(out):,} segments in {time.time() - t0:.0f} s -> {args.output}")
    print(f"  line length - true path [cm]: mean {np.mean(g['length'] - g['path']):+.4f}, "
          f"5-95 % {np.percentile(g['length'] - g['path'], 5):+.4f} … {np.percentile(g['length'] - g['path'], 95):+.4f}")
    print(f"  rms distance of the true centres from the line [cm]: {pct(g['rms_perp'])}")
    print(f"  mean drift offset of the true centres from the line, towards the anode [cm]: "
          f"mean {g['mean_dx_drift'].mean():+.5f}, sd {g['mean_dx_drift'].std():.4f}")
    print(f"  line ends from the true ends [cm]: stop {pct(g['stop_off'])}; start {pct(g['start_off'])}")


if __name__ == "__main__":
    main()
