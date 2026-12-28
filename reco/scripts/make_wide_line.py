"""Test inputs: a straight-line reco with the expected multiple scattering put back (fit configs B26, B27).

A real proton scatters off the straight line a line reco fits (0.03-0.09 cm rms
on the A11 tracks, reco_line__truth_line); the simulated line has no such
spread. This adds it from the Highland formula (reco/common/highland.py), with
no per-track truth:

  --mode width    B26: an extra per-segment width `ms_width` = σ1(L, R), the
                  rms displacement per plane at residual range R on a track of
                  length L, ensemble-averaged. The simulator adds it in
                  quadrature to both diffusion widths (larndsim/drifting_jax.py).
                  This spreads every segment's charge, which is the ensemble
                  average of the scatter, not what one track looks like.
  --mode scatter  B27: one random scattered realisation per track (seeded by
                  event id): every segment end point is moved across the line
                  by the walk's displacement in two perpendicular planes. Each
                  track becomes a scattered track, like the data, but not the
                  data's own scatter.

R, dx and dE/dx are unchanged. `--truth` only prints a check of the Highland
width against the truth tracks (rms distance of the true segment centres from
their least-squares line); it is not used to build the input.

    python3 -m reco.scripts.make_wide_line --reco B14.h5 --mode width --output OUT.h5 [--truth TRUTH.h5]
"""
import argparse
import time

import h5py
import numpy as np
from numpy.lib import recfunctions as rfn

from reco.common.highland import displacement_table, sample_offsets, sigma1
from reco.common.io import write_segments

MODES = ("width", "scatter")


def groups(seg):
    o = np.lexsort((seg["range"], seg["event_id"]))
    ev, a = np.unique(seg["event_id"][o], return_index=True)
    b = np.r_[a[1:], len(o)]
    return [(int(e), o[i:j]) for e, i, j in zip(ev, a, b)]


def basis(d):
    d = d / np.linalg.norm(d)
    a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def check_truth(truth_h5, table):
    with h5py.File(truth_h5, "r") as f:
        t = f["segments"][:]
    meas, pred, Ls = [], [], []
    for _, i in groups(t):
        P = np.c_[t["x"][i], t["y"][i], t["z"][i]].astype(float)
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        r = (P - c) - np.outer((P - c) @ vt[0], vt[0])
        L = float(t["range"][i][-1] + 0.5 * t["dx"][i][-1])
        meas.append(np.sqrt((r ** 2).sum(axis=1).mean()))
        pred.append(np.sqrt(2 * np.mean(sigma1(table, L, t["range"][i].astype(float)) ** 2)))
        Ls.append(L)
    meas, pred, Ls = map(np.array, (meas, pred, Ls))
    print(f"  Highland check on {len(meas)} truth tracks, 3-D rms distance from the least-squares line [cm]:")
    print(f"    truth median {np.median(meas):.4f} (mean {meas.mean():.4f}); Highland median {np.median(pred):.4f} (mean {pred.mean():.4f}); "
          f"ratio of means {meas.mean() / pred.mean():.3f}")
    for lo, hi in ((2, 4), (4, 6), (6, 9), (9, 14), (14, 40)):
        m = (Ls >= lo) & (Ls < hi)
        if m.any():
            print(f"    L {lo:2d}-{hi:2d} cm ({m.sum():5d} tracks): truth rms-mean {np.sqrt((meas[m] ** 2).mean()):.4f}, "
                  f"Highland {np.sqrt((pred[m] ** 2).mean()):.4f}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reco", required=True, help="straight-line reco segments .h5")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--truth", default=None, help="truth segments .h5, for the Highland check only")
    args = ap.parse_args()
    t0 = time.time()
    table = displacement_table()
    print(f"Highland displacement table: {len(table[0])} lengths x {len(table[1])} positions in {time.time() - t0:.0f} s")
    if args.truth:
        check_truth(args.truth, table)
    with h5py.File(args.reco, "r") as f:
        seg = f["segments"][:]
    G = groups(seg)
    if args.mode == "width":
        w = np.zeros(len(seg), dtype=np.float32)
        for _, i in G:
            L = float(seg["range"][i][-1] + 0.5 * seg["dx"][i][-1])
            w[i] = sigma1(table, L, seg["range"][i].astype(float))
        out = rfn.append_fields(seg, "ms_width", w, dtypes="<f4", usemask=False)
        print(f"  ms_width [cm]: median {np.median(w):.4f}, 95 % {np.percentile(w, 95):.4f}, max {w.max():.4f}")
    else:
        out = seg.copy()
        shift = np.zeros(len(seg))
        for e, i in G:
            s = seg[i]
            L = float(s["range"][-1] + 0.5 * s["dx"][-1])
            a = np.c_[s["x_end"], s["y_end"], s["z_end"]].astype(float)       # stop side of each segment
            b = np.c_[s["x_start"], s["y_start"], s["z_start"]].astype(float)
            e1, e2 = basis(b[-1] - a[0])
            rng = np.random.default_rng(1_000_003 + e)
            R_a = np.maximum(s["range"] - 0.5 * s["dx"], 0.0).astype(float)
            R_b = (s["range"] + 0.5 * s["dx"]).astype(float)
            off = sample_offsets(L, np.r_[R_a, R_b], rng)
            oa, ob = off[: len(s)], off[len(s):]
            a2 = a + oa[:, :1] * e1 + oa[:, 1:] * e2
            b2 = b + ob[:, :1] * e1 + ob[:, 1:] * e2
            for k, ax in enumerate("xyz"):
                out[ax + "_end"][i] = a2[:, k]
                out[ax + "_start"][i] = b2[:, k]
                out[ax][i] = 0.5 * (a2[:, k] + b2[:, k])
            shift[i] = np.linalg.norm(0.5 * (oa + ob), axis=1)
        print(f"  displacement of the segment centres [cm]: median {np.median(shift):.4f}, 95 % {np.percentile(shift, 95):.4f}, max {shift.max():.4f}")
    write_segments(args.output, out)
    print(f"mode {args.mode}: {len(G)} tracks, {len(out):,} segments in {time.time() - t0:.0f} s -> {args.output}")


if __name__ == "__main__":
    main()
