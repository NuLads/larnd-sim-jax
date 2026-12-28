"""Driver: hit-level larndsim HDF5 → segmented 0.01-cm HDF5 using a single
straight line per track (PCA direction, ends at the outermost hit projections).

This ports the production straight-line reco (`reconstruct_seg_01.py`, the B5 /
B8 inputs) to the shared reco framework and adds a choice of which hits set the
line and its ends:

  --hits latest   (production) one hit per pixel, the latest, for both the PCA
                  direction and the end projections.
  --hits all      every hit of the cluster for both.
  --hits latest_ends_all
                  the production PCA direction, ends from every hit.

With `latest`, a track that runs steeply along the drift axis loses its
anode-side end: each pixel records several hits along drift and only the one
nearest the cathode is kept (Obsidian note reco_line__steep_track_ends). The
earlier hits of a pixel cannot simply be used instead: on every track they
come up to centimetres before the charge arrives over the pixel, so `all` and
`latest_ends_all` put the ends far too early. The fix is `--anode_end_calib`:
keep the `latest` line and extend its anode-side end along the line by a
drift distance that depends on the line's |cos(angle to drift)|, calibrated
on MC truth by reco/line/calibrate_anode_end.py.

Stopping-end orientation uses the truth stop if `--truth_h5` is given (as the
piecewise and Kalman recos do), otherwise the charge heuristic of the
production script. The drift correction (reco/common/drift_shift.py) is the
empirical 0.2 cm towards the cathode by default (`--drift_adjust all`), or the
MC-calibrated latest-hit offset by |cos| and drift distance
(`--drift_adjust calib --drift_calib reco/common/drift_shift_calib.csv`).

`--line_mode v2` (needs `--drift_calib`, uses the latest hits) builds the line
in a different way, because each pixel's latest hit pairs the pixel centre with
the time of the charge at the pixel's cathode-side edge, so the line through
the raw hits is displaced in the pixel plane and its cathode-side end falls
short there (Obsidian note sixpar_and_pixel_charge, section 5):
  1. every hit is moved in drift by the calibrated offset for the line's |cos|
     (iterated 3 times: hits -> line -> |cos| -> hits), which puts a full
     pixel's hit on the track;
  2. the line (SVD) is fitted through the calibrated hits;
  3. the anode-side end (larger |x|) is the extreme calibrated hit projected
     on the line;
  4. the cathode-side end is the extreme raw hit with only the constant 0.2 cm
     timing shift, projected on the line (the end pixel's raw hit is already
     at the true end);
  5. no drift correction afterwards (`--drift_adjust` is ignored).

`--line_mode spline` (fit config B28) keeps the standard line and its ends and
lets it bend smoothly: the sideways offsets of the latest hits from the line,
in two perpendicular planes, are fitted by a penalised least-squares curve on
nodes every SPLINE_NODE_STEP cm. The curvature penalty is the multiple-
scattering prior of a stopping proton, Var(second difference) = k(R) h^3 with
k(R) the Highland angle variance per cm at residual range R (reco/kalman/
filter.py), so the curve is stiff at high momentum and free near the stop; the
hit noise is SPLINE_HIT_SIGMA per plane (pixel pitch / sqrt(12)). The stopping
end is needed for R, so this mode needs `--truth_h5` (orientation only, as for
the other modes). The drift correction is then applied to every node.
"""
import argparse
import sys
import time

import numpy as np

from reco.common.io import SEGMENT_DTYPE, iter_tracks, write_segments
from reco.common.preprocess import select_primary_cluster
from reco.common.stepper import polyline_to_segments
from reco.common.end_id import (identify_stopping_end,
                                identify_stopping_end_truth,
                                load_truth_stops,
                                load_truth_file_traj_ids)
from reco.common.drift_shift import (EMPIRICAL_X_ADJUST, X_ANODE, MODES as DRIFT_MODES,
                                     apply_drift_adjust, calib_offset, load_drift_calib)
HIT_MODES = ("latest", "all", "latest_ends_all")
LINE_MODES = ("standard", "v2", "spline")
V2_CALIB_ITER = 3
SPLINE_NODE_STEP = 0.25      # cm
SPLINE_HIT_SIGMA = 0.13      # cm per plane, ~ pixel pitch / sqrt(12)
SPLINE_R_MIN = 0.3           # cm, the Highland rate is capped at this residual range


def fit_line(sel, hits="latest"):
    """Return (end_a, end_b, arc, Q_arc): the two ends of the fitted line and,
    for the charge-based orientation, the arc coordinate and charge of the
    deduplicated hits."""
    if hits not in HIT_MODES:
        raise ValueError(f"hits must be one of {HIT_MODES}, not {hits!r}")
    p_fit = sel["pts_all"] if hits == "all" else sel["pts"]
    p_end = sel["pts"] if hits == "latest" else sel["pts_all"]
    centroid = p_fit.mean(axis=0)
    _, _, vt = np.linalg.svd(p_fit - centroid, full_matrices=False)
    d = vt[0] / np.linalg.norm(vt[0])
    t = (p_end - centroid) @ d
    end_a = centroid + d * t.min()
    end_b = centroid + d * t.max()
    arc = (sel["pts"] - centroid) @ d
    return end_a, end_b, arc, sel["Q"]


def _svd_line(p):
    c = p.mean(axis=0)
    _, _, vt = np.linalg.svd(p - c, full_matrices=False)
    return c, vt[0] / np.linalg.norm(vt[0])


def fit_line_v2(sel, dcal):
    """v2 line (module doc): line and anode-side end from the calibrated latest
    hits, cathode-side end from the raw latest hits with the 0.2 cm shift.
    Returns (end_a, end_b, arc, Q_arc) like fit_line; the ends are final (no
    drift correction afterwards)."""
    raw = sel["pts"]
    s = np.sign(raw[:, 0])
    s[s == 0] = 1.0
    D = X_ANODE - np.abs(raw[:, 0])
    cor = raw.copy()
    for _ in range(V2_CALIB_ITER):
        c0, d = _svd_line(cor)
        t = (cor - c0) @ d
        e = d * (t.max() - t.min())
        cc = abs(e[0]) / np.linalg.norm(e)
        cor[:, 0] = raw[:, 0] + calib_offset(cc, D, dcal) * s
    c0, d = _svd_line(cor)
    t = (cor - c0) @ d
    flat = raw.copy()
    flat[:, 0] -= EMPIRICAL_X_ADJUST * s
    tf = (flat - c0) @ d
    lo, hi = c0 + d * t.min(), c0 + d * t.max()
    if abs(hi[0]) < abs(lo[0]):          # smaller |x| = further from the anode = cathode side
        hi = c0 + d * tf.max()
    else:
        lo = c0 + d * tf.min()
    arc = (raw - c0) @ d
    return lo, hi, arc, sel["Q"]


def _perp_basis(d):
    a = np.array([1.0, 0.0, 0.0]) if abs(d[0]) < 0.9 else np.array([0.0, 1.0, 0.0])
    e1 = np.cross(d, a)
    e1 /= np.linalg.norm(e1)
    return e1, np.cross(d, e1)


def smooth_polyline(pts, start, stop, h=SPLINE_NODE_STEP, sigma_m=SPLINE_HIT_SIGMA):
    """Spline mode (module doc): bend the straight line start -> stop through the hits `pts`
    with the Highland prior. Returns the (n, 3) node polyline from start to stop."""
    from reco.kalman.filter import ms_sigma_theta
    L0 = float(np.linalg.norm(stop - start))
    d = (stop - start) / L0
    e1, e2 = _perp_basis(d)
    rel = pts - start
    t = np.clip(rel @ d, 0.0, L0)
    n = max(int(np.ceil(L0 / h)), 2) + 1
    tj = np.linspace(0.0, L0, n)
    hh = tj[1] - tj[0]
    # linear interpolation matrix hits -> nodes
    j = np.clip((t / hh).astype(int), 0, n - 2)
    f = t / hh - j
    B = np.zeros((len(t), n))
    B[np.arange(len(t)), j] = 1 - f
    B[np.arange(len(t)), j + 1] = f
    D = np.zeros((n - 2, n))
    D[np.arange(n - 2), np.arange(n - 2)] = 1.0
    D[np.arange(n - 2), np.arange(1, n - 1)] = -2.0
    D[np.arange(n - 2), np.arange(2, n)] = 1.0
    R = np.maximum(L0 - tj[1:-1], SPLINE_R_MIN)
    k = ms_sigma_theta(R, 1.0) ** 2                       # rad^2 per cm
    W = 1.0 / (k * hh ** 3)
    A = B.T @ B / sigma_m ** 2 + D.T @ (W[:, None] * D) + 1e-9 * np.eye(n)
    off = np.linalg.solve(A, B.T @ np.c_[rel @ e1, rel @ e2] / sigma_m ** 2)
    return start + np.outer(tj, d) + off[:, :1] * e1 + off[:, 1:] * e2


def load_anode_end_calib(path):
    """Return (cos_center, shift_cm) from a calibrate_anode_end.py CSV."""
    c = np.loadtxt(path, delimiter=",", ndmin=2)
    return c[:, 0], c[:, 1]


def extend_anode_end(poly, calib):
    """Move the end nearer the anode (larger |x|) outward along the line by
    shift(|cos|) / |cos|, i.e. by shift(|cos|) along drift. In place."""
    cos_c, shift_c = calib
    e = poly[1] - poly[0]
    e = e / np.linalg.norm(e)
    c = abs(e[0])
    shift = float(np.interp(c, cos_c, shift_c, left=0.0, right=shift_c[-1]))
    if shift <= 0 or c < 1e-6:
        return poly
    i = 0 if abs(poly[0, 0]) > abs(poly[1, 0]) else 1      # anode-side end
    out = poly[i] - poly[1 - i]
    poly[i] = poly[i] + out / np.linalg.norm(out) * (shift / c)
    return poly


def orient_and_adjust(end_a, end_b, arc, Q, truth_stop=None, calib=None,
                      drift_adjust="all", drift_calib=None):
    """Return the 2-point polyline [start, stop] with the drift correction (and,
    if `calib` is given, the anode-side end correction) applied."""
    ends = np.stack([end_a, end_b], axis=0)
    if truth_stop is not None:
        sign = identify_stopping_end_truth(ends, truth_stop)
    else:
        sign = identify_stopping_end(arc, Q)        # +1: end_b (max arc) is the stop
    poly = ends if sign > 0 else ends[::-1]
    poly = poly.copy()
    apply_drift_adjust(poly, drift_adjust, drift_calib)
    if calib is not None:
        extend_anode_end(poly, calib)
    return poly


def run_line(input_h5, output_h5, hits="latest", limit=None, start_range=0.0,
             seg_step=0.01, n_pix_cut=5, dbscan_eps=3.0, dbscan_min_samples=10,
             min_range=0.05, verbose_every=1000, truth_h5=None, events=None,
             anode_end_calib=None, drift_adjust="all", drift_calib=None, line_mode="standard"):
    if line_mode not in LINE_MODES:
        raise ValueError(f"line_mode must be one of {LINE_MODES}, not {line_mode!r}")
    if line_mode == "v2":
        if not drift_calib or hits != "latest" or anode_end_calib:
            raise ValueError("line_mode v2 needs --drift_calib, --hits latest and no --anode_end_calib")
        drift_adjust = "none"
    if line_mode == "spline" and (not truth_h5 or hits != "latest" or anode_end_calib):
        raise ValueError("line_mode spline needs --truth_h5, --hits latest and no --anode_end_calib")
    bend = []
    calib = load_anode_end_calib(anode_end_calib) if anode_end_calib else None
    dcal = load_drift_calib(drift_calib) if drift_calib else None
    truth_stops = load_truth_stops(truth_h5) if truth_h5 else None
    truth_ftids = load_truth_file_traj_ids(truth_h5) if truth_h5 else None
    keep_events = None if events is None else set(int(e) for e in events)
    all_segs, n_proc, n_skip = [], 0, 0
    t0 = time.time()
    for i_batch, event_id, pts, Q, tk in iter_tracks(input_h5, limit=limit):
        if keep_events is not None and int(event_id) not in keep_events:
            continue
        sel = select_primary_cluster(pts, Q, tk, eps=dbscan_eps,
                                     min_samples=dbscan_min_samples,
                                     n_pix_cut=n_pix_cut)
        if sel is None or sel["pts"].shape[0] < 2:
            n_skip += 1
            continue
        try:
            if line_mode == "v2":
                end_a, end_b, arc, Qd = fit_line_v2(sel, dcal)
            else:
                end_a, end_b, arc, Qd = fit_line(sel, hits=hits)
            tstop = truth_stops.get(int(event_id)) if truth_stops is not None else None
            if truth_stops is not None and tstop is None:
                n_skip += 1
                continue
            if line_mode == "spline":
                ends = orient_and_adjust(end_a, end_b, arc, Qd, truth_stop=tstop, drift_adjust="none")
                poly = smooth_polyline(sel["pts"], ends[0], ends[1])
                lin = ends[0] + np.outer(np.linspace(0, 1, len(poly)), ends[1] - ends[0])
                bend.append((np.linalg.norm(poly - lin, axis=1).max(),
                             np.linalg.norm(np.diff(poly, axis=0), axis=1).sum() - np.linalg.norm(ends[1] - ends[0])))
                apply_drift_adjust(poly, drift_adjust, dcal)
            else:
                poly = orient_and_adjust(end_a, end_b, arc, Qd, truth_stop=tstop, calib=calib,
                                         drift_adjust=drift_adjust, drift_calib=dcal)
            ftid = truth_ftids.get(int(event_id)) if truth_ftids is not None else None
            seg = polyline_to_segments(event_id=event_id, traj_id=0,
                                       polyline_stopping_last=poly,
                                       seg_step=seg_step, start_range=start_range,
                                       file_traj_id=ftid)
            if min_range > 0:
                seg = seg[seg["range"] >= min_range]
            if len(seg) == 0:
                n_skip += 1
                continue
            all_segs.append(seg)
            n_proc += 1
        except Exception as e:  # noqa: BLE001 - keep going, report the first few
            n_skip += 1
            if n_skip < 5:
                print(f"  [line] skip batch {i_batch} ev {event_id}: {e}", file=sys.stderr)
        if verbose_every and (n_proc + n_skip) % verbose_every == 0:
            rate = (n_proc + n_skip) / max(time.time() - t0, 1e-6)
            print(f"  [line] processed {n_proc}, skipped {n_skip} ({rate:.1f} tracks/s)", flush=True)
    if bend:
        b = np.array(bend)
        print(f"  [line] spline: largest offset from the straight line [cm] median {np.median(b[:, 0]):.4f}, "
              f"95 % {np.percentile(b[:, 0], 95):.4f}; length gain [cm] median {np.median(b[:, 1]):.5f}, 95 % {np.percentile(b[:, 1], 95):.5f}")
    out = np.concatenate(all_segs) if all_segs else np.zeros(0, dtype=SEGMENT_DTYPE)
    write_segments(output_h5, out)
    print(f"  [line] mode={line_mode} hits={hits} calib={anode_end_calib} drift={drift_adjust} ({drift_calib}): wrote {len(out):,} segments from {n_proc} tracks "
          f"(skipped {n_skip}) in {time.time() - t0:.1f}s → {output_h5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="hit-level larndsim .h5")
    ap.add_argument("--output", required=True, help="output segmented .h5")
    ap.add_argument("--hits", choices=HIT_MODES, default="latest",
                    help="hits for the line direction and ends (see module doc)")
    ap.add_argument("--limit", type=int, default=None, help="first N batches only")
    ap.add_argument("--events_from", default=None,
                    help="segments .h5 whose event_ids restrict the tracks processed")
    ap.add_argument("--start_range", type=float, default=0.0)
    ap.add_argument("--min_range", type=float, default=0.05)
    ap.add_argument("--seg_step", type=float, default=0.01)
    ap.add_argument("--n_pix_cut", type=int, default=5)
    ap.add_argument("--dbscan_eps", type=float, default=3.0)
    ap.add_argument("--dbscan_min_samples", type=int, default=10)
    ap.add_argument("--truth_h5", default=None,
                    help="truth segments .h5: orient by the truth stop and copy file_traj_id")
    ap.add_argument("--anode_end_calib", default=None,
                    help="CSV from calibrate_anode_end.py: extend the anode-side end by shift(|cos|)")
    ap.add_argument("--drift_adjust", choices=DRIFT_MODES, default="all",
                    help="drift correction (reco/common/drift_shift.py): all = 0.2 cm constant, calib = MC-calibrated")
    ap.add_argument("--drift_calib", default=None,
                    help="CSV from reco/common/calibrate_drift_shift.py (for --drift_adjust calib)")
    ap.add_argument("--line_mode", choices=LINE_MODES, default="standard",
                    help="v2: line from the calibrated hits, cathode-side end from the raw end hit; spline: B14 line bent through the hits with a Highland prior (module doc)")
    args = ap.parse_args()
    events = None
    if args.events_from:
        import h5py
        with h5py.File(args.events_from, "r") as f:
            events = np.unique(f["segments"]["event_id"][:])
    run_line(args.input, args.output, hits=args.hits, limit=args.limit,
             start_range=args.start_range, seg_step=args.seg_step,
             n_pix_cut=args.n_pix_cut, dbscan_eps=args.dbscan_eps,
             dbscan_min_samples=args.dbscan_min_samples, min_range=args.min_range,
             truth_h5=args.truth_h5, events=events, anode_end_calib=args.anode_end_calib,
             drift_adjust=args.drift_adjust, drift_calib=args.drift_calib,
             line_mode=args.line_mode)


if __name__ == "__main__":
    main()
