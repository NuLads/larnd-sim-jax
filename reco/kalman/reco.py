"""Driver: hit-level larndsim HDF5 → segmented 0.01-cm HDF5 using the
Kalman-smoother reco."""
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
from reco.kalman.filter import kalman_smoothed_polyline
from reco.piecewise.reco import _apply_drift_adjust
from reco.common.drift_shift import (EMPIRICAL_X_ADJUST, MODES as DRIFT_MODES,
                                     load_drift_calib)


def _orient_polyline_stopping_last(polyline, Q, pts_arc_ref, truth_stop=None,
                                   drift_adjust="all", drift_calib=None):
    poly = np.asarray(polyline, dtype=float).copy()
    if truth_stop is not None:
        sign = identify_stopping_end_truth(
            np.stack([poly[0], poly[-1]], axis=0), truth_stop)
    else:
        direction = poly[-1] - poly[0]
        direction = direction / (np.linalg.norm(direction) + 1e-30)
        arc = (pts_arc_ref - poly[0]) @ direction
        sign = identify_stopping_end(arc, Q)
    if sign < 0:
        poly = poly[::-1]
    # Empirical drift adjustment. "ends" (first and last vertex only) was the
    # behaviour before 2026-12-24; it left the whole interior 0.16 cm towards
    # the anode (about 1 µs early). "all" shifts the whole track; "calib" uses
    # the MC-calibrated latest-hit offset (reco/common/drift_shift.py).
    _apply_drift_adjust(poly, drift_adjust, drift_calib)
    return poly


def run_kalman(input_h5, output_h5, limit=None, start_range=0.0,
              seg_step=0.01, meas_sigma_cm=0.3, min_valid_bins=5,
              n_pix_cut=5, dbscan_eps=3.0, dbscan_min_samples=10,
              min_range=0.05, verbose_every=100, truth_h5=None,
              drift_adjust="all", drift_calib=None, events=None):
    dcal = load_drift_calib(drift_calib) if drift_calib else None
    keep_events = None if events is None else set(int(e) for e in events)
    all_segs = []
    all_segs_raw = []   # pre-min_range filter — for diag
    n_proc, n_skip = 0, 0
    truth_stops = load_truth_stops(truth_h5) if truth_h5 else None
    truth_ftids = load_truth_file_traj_ids(truth_h5) if truth_h5 else None
    if truth_stops is not None:
        print(f"  [kalman] loaded {len(truth_stops)} truth stop points for orientation")
    if truth_ftids is not None:
        print(f"  [kalman] loaded {len(truth_ftids)} truth file_traj_ids for joining")
    t0 = time.time()
    for i_batch, event_id, pts, Q, tk in iter_tracks(input_h5, limit=limit):
        if keep_events is not None and int(event_id) not in keep_events:
            continue
        sel = select_primary_cluster(pts, Q, tk, eps=dbscan_eps,
                                     min_samples=dbscan_min_samples,
                                     n_pix_cut=n_pix_cut)
        if sel is None or sel["pts"].shape[0] < min_valid_bins + 2:
            n_skip += 1
            continue
        try:
            poly, s_grid, n_valid = kalman_smoothed_polyline(
                sel["pts"], sel["Q"],
                seg_step=seg_step,
                meas_sigma_cm=meas_sigma_cm,
                min_valid_bins=min_valid_bins,
            )
            if poly.shape[0] < 2:
                n_skip += 1
                continue
            tstop = truth_stops.get(int(event_id)) if truth_stops is not None else None
            poly = _orient_polyline_stopping_last(poly, sel["Q"],
                                                  pts_arc_ref=sel["pts"],
                                                  truth_stop=tstop,
                                                  drift_adjust=drift_adjust,
                                                  drift_calib=dcal)
            # Project convention: each batch = one physical event = one track.
            # Use the physical event_id from the input (not the batch index).
            # segment_id is left at the SEGMENT_DTYPE default of 0 for every
            # row to match the production straight-line convention.
            ftid = truth_ftids.get(int(event_id)) if truth_ftids is not None else None
            seg = polyline_to_segments(
                event_id=event_id, traj_id=0,
                polyline_stopping_last=poly,
                seg_step=seg_step, start_range=start_range,
                file_traj_id=ftid,
            )
            raw = seg.copy()
            all_segs_raw.append(raw)
            # Drop stopping-end segments with range < min_range.
            if min_range > 0:
                seg = seg[seg["range"] >= min_range]
                if len(seg) == 0:
                    n_skip += 1
                    continue
            all_segs.append(seg)
            n_proc += 1
        except Exception as e:
            n_skip += 1
            if n_skip < 5:
                print(f"  [kalman] skip batch {i_batch} ev {event_id}: {e}",
                      file=sys.stderr)
        if verbose_every and (n_proc + n_skip) % verbose_every == 0:
            rate = (n_proc + n_skip) / max(time.time() - t0, 1e-6)
            print(f"  [kalman] processed {n_proc}, skipped {n_skip} "
                  f"({rate:.1f} tracks/s)")
    if not all_segs:
        print("  [kalman] no segments produced; writing empty output")
        write_segments(output_h5, np.zeros(0, dtype=SEGMENT_DTYPE))
        return
    out = np.concatenate(all_segs)
    write_segments(output_h5, out)
    if all_segs_raw:
        import os as _os
        raw_path = _os.path.splitext(output_h5)[0] + "_raw.h5"
        write_segments(raw_path, np.concatenate(all_segs_raw))
        print(f"  [kalman] also wrote raw (pre-min_range) → {raw_path}")
    print(f"  [kalman] drift={drift_adjust} ({drift_calib}): wrote {len(out):,} segments from {n_proc} tracks "
          f"(skipped {n_skip}) in {time.time() - t0:.1f}s → {output_h5}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input",  required=True)
    ap.add_argument("--output", required=True)
    ap.add_argument("--limit",  type=int, default=None)
    ap.add_argument("--start_range",  type=float, default=0.0,
                    help="residual-range at the stopping end (0.0 means "
                         "range[0] = dx/2 ≈ 0.005 cm).")
    ap.add_argument("--min_range",    type=float, default=0.05,
                    help="drop segments with range < this [cm]. "
                         "`_range_0.05cm.h5` convention is 0.05.")
    ap.add_argument("--seg_step",     type=float, default=0.01)
    ap.add_argument("--meas_sigma_cm", type=float, default=0.3,
                    help="per-hit measurement σ (perp to track, in cm)")
    ap.add_argument("--min_valid_bins", type=int, default=5)
    ap.add_argument("--n_pix_cut", type=int, default=5)
    ap.add_argument("--dbscan_eps", type=float, default=3.0)
    ap.add_argument("--dbscan_min_samples", type=int, default=10)
    ap.add_argument("--truth_h5", default=None,
                    help="truth segments HDF5 for stopping-end orientation. "
                         "If provided, orient the polyline using the "
                         "min-range truth segment (eliminates ~17.7%% "
                         "stopping-end flip rate of the Q-based heuristic).")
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
    run_kalman(args.input, args.output, limit=args.limit,
              start_range=args.start_range, seg_step=args.seg_step,
              meas_sigma_cm=args.meas_sigma_cm,
              min_valid_bins=args.min_valid_bins,
              n_pix_cut=args.n_pix_cut,
              dbscan_eps=args.dbscan_eps,
              dbscan_min_samples=args.dbscan_min_samples,
              min_range=args.min_range,
              truth_h5=args.truth_h5,
              drift_adjust=args.drift_adjust, drift_calib=args.drift_calib,
              events=events)


if __name__ == "__main__":
    main()
