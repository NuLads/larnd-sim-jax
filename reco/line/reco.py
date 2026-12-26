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
                                     apply_drift_adjust, load_drift_calib)
HIT_MODES = ("latest", "all", "latest_ends_all")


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
             anode_end_calib=None, drift_adjust="all", drift_calib=None):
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
            end_a, end_b, arc, Qd = fit_line(sel, hits=hits)
            tstop = truth_stops.get(int(event_id)) if truth_stops is not None else None
            if truth_stops is not None and tstop is None:
                n_skip += 1
                continue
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
    out = np.concatenate(all_segs) if all_segs else np.zeros(0, dtype=SEGMENT_DTYPE)
    write_segments(output_h5, out)
    print(f"  [line] hits={hits} calib={anode_end_calib} drift={drift_adjust} ({drift_calib}): wrote {len(out):,} segments from {n_proc} tracks "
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
             drift_adjust=args.drift_adjust, drift_calib=args.drift_calib)


if __name__ == "__main__":
    main()
