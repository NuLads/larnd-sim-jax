"""Test input: the truth fitted line (B25) moved by part of the line-reco offset (fit configs B29, B30).

The truth fitted line B25 gives no reco bias (reco part -0.28 +- 0.28); the line reco B14 gives +4.03.
Both are straight lines, so per track their difference at the same residual range R is linear in R:

    D(R) = P_donor(R) - P_base(R),   P(R) = least-squares line of the segment centres against R.

The part of D along the base line (a range mismatch) is removed: D_perp = D - (D . u) u. Then:

  --mode sideways  base line moved by the (y, z) part of D_perp: the drift coordinate x stays true.
  --mode drift     base line moved by the x part of D_perp: the pixel-plane position stays true.

The two parts add up to D_perp. --scale multiplies the moved part (default 1; 0 gives the base line,
-1 the same offset in the opposite direction), for scans of the loss against the offset size. The moved line runs between the moved base end points and is cut into
0.01 cm segments with the same stepper as the other line samples (R from the stop end, R < --min_range
dropped). The (y, z) part has a small component along the track for tracks at an angle to the drift
axis (-D_perp,x * u_x); R comes from the moved line itself, so it stays consistent.

    python3 -m reco.scripts.make_hybrid_line --base B25.h5 --donor B14.h5 --mode sideways --output OUT.h5
"""
import argparse
import time

import h5py
import numpy as np

from reco.common.io import write_segments
from reco.common.stepper import polyline_to_segments

MODES = ("sideways", "drift")


def by_event(path):
    with h5py.File(path, "r") as f:
        s = f["segments"][:]
    s = s[np.lexsort((s["range"], s["event_id"]))]
    ev, a = np.unique(s["event_id"], return_index=True)
    b = np.r_[a[1:], len(s)]
    return s, dict(zip(ev.tolist(), zip(a.tolist(), b.tolist())))


def line_vs_range(c):
    """(P0, V): segment centres = P0 + V * R (least squares), and the full length (top R + dx/2)."""
    R = c["range"].astype(float)
    P = np.c_[c["x"], c["y"], c["z"]].astype(float)
    A = np.c_[np.ones_like(R), R]
    coef, *_ = np.linalg.lstsq(A, P, rcond=None)
    return coef[0], coef[1], float(R[-1] + 0.5 * c["dx"][-1])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", required=True, help="truth fitted line segments .h5 (B25)")
    ap.add_argument("--donor", required=True, help="line reco segments .h5 (B14)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--mode", choices=MODES, required=True)
    ap.add_argument("--seg_step", type=float, default=0.01)
    ap.add_argument("--min_range", type=float, default=0.05)
    ap.add_argument("--scale", type=float, default=1.0, help="multiplies the applied offset (default 1)")
    ap.add_argument("--limit", type=int, default=None, help="first N tracks only")
    args = ap.parse_args()
    t0 = time.time()
    sb, ib = by_event(args.base)
    sd, idn = by_event(args.donor)
    if set(ib) != set(idn):
        raise SystemExit(f"event sets differ: base {len(ib)}, donor {len(idn)}, common {len(set(ib) & set(idn))}")
    events = sorted(ib)[: args.limit] if args.limit else sorted(ib)
    out, dg = [], []
    for e in events:
        cb = sb[slice(*ib[e])]
        cd = sd[slice(*idn[e])]
        Pb, Vb, Lb = line_vs_range(cb)
        Pd, Vd, _ = line_vs_range(cd)
        u = Vb / np.linalg.norm(Vb)
        ends_R = np.array([Lb, 0.0])                       # start, stop
        base = Pb + np.outer(ends_R, Vb)
        D = (Pd - Pb) + np.outer(ends_R, Vd - Vb)
        Dp = D - np.outer(D @ u, u)
        off = Dp.copy()
        if args.mode == "sideways":
            off[:, 0] = 0.0
        else:
            off[:, 1:] = 0.0
        poly = base + args.scale * off
        seg = polyline_to_segments(event_id=int(e), traj_id=0, polyline_stopping_last=poly,
                                   seg_step=args.seg_step, start_range=0.0,
                                   file_traj_id=int(cb["file_traj_id"][0]))
        seg = seg[seg["range"] >= args.min_range]
        if len(seg) == 0:
            raise SystemExit(f"event {e}: no segment left")
        out.append(seg)
        sgn = np.sign(base[:, 0].mean()) or 1.0            # +: towards the anode (|x| grows)
        dg.append(dict(perp=np.linalg.norm(Dp, axis=1).mean(), yz=np.linalg.norm(Dp[:, 1:], axis=1).mean(),
                       xdrift=float(sgn * Dp[:, 0].mean()), along=float(np.mean(D @ u)),
                       dlen=float(np.linalg.norm(poly[0] - poly[1]) - Lb), cosx=abs(u[0])))
    out = np.concatenate(out)
    write_segments(args.output, out)
    g = {k: np.array([d[k] for d in dg]) for k in dg[0]}
    pct = lambda x: f"median {np.median(x):.4f}, mean {x.mean():.4f}, 95 % {np.percentile(x, 95):.4f}"
    print(f"mode {args.mode}, scale {args.scale:g}: {len(dg)} tracks, {len(out):,} segments in {time.time() - t0:.0f} s -> {args.output}")
    print(f"  donor - base, mean of the two ends [cm]: perpendicular {pct(g['perp'])}")
    print(f"    (y, z) part {pct(g['yz'])}")
    print(f"    x part towards the anode: mean {g['xdrift'].mean():+.4f}, median {np.median(g['xdrift']):+.4f}, sd {g['xdrift'].std():.4f}")
    print(f"    along the track (range mismatch, removed): mean {g['along'].mean():+.4f}, median {np.median(g['along']):+.4f}")
    for lo, hi in ((0, 0.3), (0.3, 0.6), (0.6, 0.8), (0.8, 1.01)):
        m = (g["cosx"] >= lo) & (g["cosx"] < hi)
        print(f"    |cos| to drift {lo:.1f}-{min(hi, 1):.1f}: {m.sum():5d} tracks, (y, z) median {np.median(g['yz'][m]):.4f}, "
              f"x mean {g['xdrift'][m].mean():+.4f}")
    print(f"  moved line length - base length [cm]: mean {g['dlen'].mean():+.5f}, |.| 95 % {np.percentile(np.abs(g['dlen']), 95):.4f}, "
          f"max {np.abs(g['dlen']).max():.4f}")


if __name__ == "__main__":
    main()
