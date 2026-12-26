"""Driver: hit-level larndsim HDF5 → segmented 0.01-cm HDF5 using the
piecewise-linear reco. Output is interoperable with the fit's data loader
(same field layout as the straight-line reco output)."""
import argparse
import os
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
from reco.piecewise.fit import piecewise_two_segment_fit
from reco.common.drift_shift import (EMPIRICAL_X_ADJUST, MODES as DRIFT_MODES,
                                     apply_drift_adjust, load_drift_calib)


def _orient_polyline_stopping_last(polyline, Q, pts_arc_ref=None,
                                   truth_stop=None, drift_adjust="all", drift_calib=None):
    """Orient a (3, 3) polyline so the stopping end is listed last. If
    `truth_stop` is provided, pick the end nearer the truth stop point
    (0% flip rate); otherwise fall back to the Q-based heuristic (~17.7%
    flip rate on mod0_mpvmpr). Also applies the drift correction
    (reco/common/drift_shift.py).
    """
    poly = np.asarray(polyline, dtype=float).copy()
    assert poly.shape == (3, 3)
    if truth_stop is not None:
        sign = identify_stopping_end_truth(
            np.stack([poly[0], poly[-1]], axis=0), truth_stop)
    else:
        direction = poly[-1] - poly[0]
        direction = direction / (np.linalg.norm(direction) + 1e-30)
        arc = (pts_arc_ref - poly[0]) @ direction if pts_arc_ref is not None else np.array([0, 1])
        sign = identify_stopping_end(arc, Q)
    if sign < 0:
        poly = poly[::-1]
    _apply_drift_adjust(poly, drift_adjust, drift_calib)
    return poly


def _apply_drift_adjust(poly, mode, calib=None):
    """Drift correction in place (reco/common/drift_shift.py). "all" shifts
    every vertex 0.2 cm towards the cathode, i.e. the whole track, as the
    straight-line reco does. "ends" shifts only the first and last vertex
    (behaviour before 2026-12-24): it left the break point at the raw drift
    position, so the middle of the track sat up to 0.14 cm towards the anode.
    "calib" uses the MC-calibrated latest-hit offset by |cos| and drift."""
    apply_drift_adjust(poly, mode, calib)


def run_piecewise(input_h5, output_h5, limit=None, start_range=0.0,
                 seg_step=0.01, min_hits_per_segment=5, n_breaks=25,
                 n_pix_cut=5, dbscan_eps=3.0, dbscan_min_samples=10,
                 min_range=0.05, verbose_every=100, truth_h5=None,
                 drift_adjust="all", drift_calib=None, events=None):
    dcal = load_drift_calib(drift_calib) if drift_calib else None
    keep_events = None if events is None else set(int(e) for e in events)
    all_segs = []
    all_segs_raw = []    # pre-min_range filter — written alongside for diag
    n_proc = 0
    n_skip = 0
    truth_stops = load_truth_stops(truth_h5) if truth_h5 else None
    truth_ftids = load_truth_file_traj_ids(truth_h5) if truth_h5 else None
    if truth_stops is not None:
        print(f"  [piecewise] loaded {len(truth_stops)} truth stop points for orientation")
    if truth_ftids is not None:
        print(f"  [piecewise] loaded {len(truth_ftids)} truth file_traj_ids for joining")
    t0 = time.time()
    for i_batch, event_id, pts, Q, tk in iter_tracks(input_h5, limit=limit):
        if keep_events is not None and int(event_id) not in keep_events:
            continue
        sel = select_primary_cluster(pts, Q, tk, eps=dbscan_eps,
                                     min_samples=dbscan_min_samples,
                                     n_pix_cut=n_pix_cut)
        if sel is None or sel["pts"].shape[0] < 2 * min_hits_per_segment + 1:
            n_skip += 1
            continue
        try:
            fit = piecewise_two_segment_fit(sel["pts"], sel["Q"],
                                           min_hits_per_segment=min_hits_per_segment,
                                           n_breaks=n_breaks)
            tstop = truth_stops.get(int(event_id)) if truth_stops is not None else None
            poly = _orient_polyline_stopping_last(fit["polyline"], sel["Q"],
                                                  pts_arc_ref=sel["pts"],
                                                  truth_stop=tstop,
                                                  drift_adjust=drift_adjust,
                                                  drift_calib=dcal)
            # Project convention: each batch = one physical event = one track.
            # Use the physical event_id from the input (not the batch index),
            # so pwl/kalman outputs can be joined to truth and straight-line
            # recos by event_id directly. traj_id = 0. segment_id is left at
            # the SEGMENT_DTYPE default of 0 for every row to match the
            # production straight-line convention (`segment_id == 0` across
            # a track; the (eventID, trackID) pair is the join key).
            ftid = truth_ftids.get(int(event_id)) if truth_ftids is not None else None
            seg = polyline_to_segments(
                event_id=event_id, traj_id=0,
                polyline_stopping_last=poly,
                seg_step=seg_step, start_range=start_range,
                file_traj_id=ftid,
            )
            # Store raw (pre-filter) separately for diagnostic.
            raw = seg.copy()
            all_segs_raw.append(raw)
            # Drop stopping-end segments with range < min_range (production
            # `_range_0.05cm.h5` convention — removes the ~5 Bragg-tip
            # segments where NIST dEdx is numerically singular).
            if min_range > 0:
                seg = seg[seg["range"] >= min_range]
                if len(seg) == 0:
                    n_skip += 1
                    continue
            all_segs.append(seg)
            n_proc += 1
        except Exception as e:
            n_skip += 1
            if verbose_every and n_skip < 5:
                print(f"  [piecewise] skip batch {i_batch} ev {event_id}: {e}",
                      file=sys.stderr)
        if verbose_every and (n_proc + n_skip) % verbose_every == 0:
            rate = (n_proc + n_skip) / max(time.time() - t0, 1e-6)
            print(f"  [piecewise] processed {n_proc}, skipped {n_skip} "
                  f"({rate:.1f} tracks/s)")
    if not all_segs:
        print("  [piecewise] no segments produced; writing empty output")
        write_segments(output_h5, np.zeros(0, dtype=SEGMENT_DTYPE))
        return

    out = np.concatenate(all_segs)
    write_segments(output_h5, out)
    # Write raw (pre-min_range filter) output next to the main file, as
    # <output_h5 stem>_raw.h5. Used by event-display diagnostics.
    if all_segs_raw:
        import os as _os
        raw_path = _os.path.splitext(output_h5)[0] + "_raw.h5"
        write_segments(raw_path, np.concatenate(all_segs_raw))
        print(f"  [piecewise] also wrote raw (pre-min_range) → {raw_path}")
    dt = time.time() - t0
    print(f"  [piecewise] drift={drift_adjust} ({drift_calib}): wrote {len(out):,} segments from {n_proc} tracks "
          f"(skipped {n_skip}) in {dt:.1f}s → {output_h5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  required=True, help="hit-level larndsim .h5")
    ap.add_argument("--output", required=True, help="output segmented .h5")
    ap.add_argument("--limit",  type=int, default=None,
                    help="only process first N tracks (for testing)")
    ap.add_argument("--start_range", type=float, default=0.0,
                    help="residual-range at the stopping end (0.0 means "
                         "range[0] = dx/2 ≈ 0.005 cm). Together with "
                         "--min_range this reproduces the production convention.")
    ap.add_argument("--min_range", type=float, default=0.05,
                    help="drop segments with range < this [cm]. Production "
                         "`_range_0.05cm.h5` convention is 0.05 (removes the "
                         "~5 Bragg-tip segments where NIST dEdx is numerically "
                         "singular and reco geometry is least reliable).")
    ap.add_argument("--seg_step",    type=float, default=0.01)
    ap.add_argument("--min_hits_per_segment", type=int, default=5)
    ap.add_argument("--n_breaks", type=int, default=25)
    ap.add_argument("--n_pix_cut", type=int, default=5)
    ap.add_argument("--dbscan_eps", type=float, default=3.0)
    ap.add_argument("--dbscan_min_samples", type=int, default=10)
    ap.add_argument("--truth_h5", default=None,
                    help="truth segments HDF5. If provided, orient the "
                         "polyline using the min-range truth segment "
                         "(eliminates ~17.7%% stopping-end flip rate of "
                         "the Q-based heuristic).")
    ap.add_argument("--drift_adjust", choices=DRIFT_MODES, default="all",
                    help="drift correction: 0.2 cm on every vertex (all, default), on the two "
                         "end vertices only (ends, pre-2026-12-24 files), none, or MC-calibrated (calib).")
    ap.add_argument("--events_from", default=None,
                    help="segments .h5 whose event_ids restrict the tracks processed")
    ap.add_argument("--drift_calib", default=None,
                    help="CSV from reco/common/calibrate_drift_shift.py (for --drift_adjust calib)")
    args = ap.parse_args()
    events = None
    if args.events_from:
        import h5py
        with h5py.File(args.events_from, "r") as f:
            events = np.unique(f["segments"]["event_id"][:])
    run_piecewise(args.input, args.output, limit=args.limit,
                 start_range=args.start_range, seg_step=args.seg_step,
                 min_hits_per_segment=args.min_hits_per_segment,
                 n_breaks=args.n_breaks, n_pix_cut=args.n_pix_cut,
                 dbscan_eps=args.dbscan_eps,
                 dbscan_min_samples=args.dbscan_min_samples,
                 min_range=args.min_range,
                 truth_h5=args.truth_h5,
                 drift_adjust=args.drift_adjust, drift_calib=args.drift_calib,
                 events=events)


if __name__ == "__main__":
    main()
