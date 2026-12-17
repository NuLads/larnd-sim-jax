"""Filter a reco output HDF5 to keep only events whose event_id is present
in a target truth file. Needed because the fit's data loader matches sim
batches to target segments by (eventID, trackID); if the sim contains an
event not in the target, the loader raises ValueError.

Usage:
    python3 -m reco.analysis.filter_to_truth \\
        --sim    .../output_*-reco_piecewise_seg_step_0.01cm_*.h5 \\
        --target .../output_*-edepsim_lbl_*_range_0.05cm.h5 \\
        --out    .../output_*-reco_piecewise_...filtered_to_truth.h5
"""
import argparse
import sys

import h5py
import numpy as np


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--sim",    required=True, help="input reco segments HDF5")
    ap.add_argument("--target", required=True, help="truth HDF5 to match event_ids against")
    ap.add_argument("--out",    required=True, help="output filtered HDF5")
    args = ap.parse_args()

    print(f"[filter] reading truth event_ids from {args.target}")
    with h5py.File(args.target, "r") as f:
        tgt_evs = np.unique(f["segments"]["event_id"][:])
    tgt_set = set(int(v) for v in tgt_evs.tolist())
    print(f"[filter] target has {len(tgt_set):,} unique event_ids")

    print(f"[filter] reading sim segments from {args.sim}")
    with h5py.File(args.sim, "r") as f:
        s = f["segments"][:]
    sim_evs = np.unique(s["event_id"])
    print(f"[filter] sim has {len(sim_evs):,} unique event_ids, {len(s):,} total segments")

    keep_mask = np.isin(s["event_id"], tgt_evs)
    kept = s[keep_mask]
    kept_evs = np.unique(kept["event_id"])
    print(f"[filter] keeping {len(kept_evs):,} events ({len(kept):,} segments)")
    print(f"[filter] dropped {len(sim_evs) - len(kept_evs):,} events "
          f"({len(s) - len(kept):,} segments)")
    if len(kept_evs) < len(sim_evs):
        missing = sorted(set(int(v) for v in sim_evs) - tgt_set)[:10]
        print(f"[filter] first few dropped event_ids: {missing}")

    print(f"[filter] writing {args.out}")
    with h5py.File(args.out, "w") as f:
        f.create_dataset("segments", data=kept, compression="gzip", compression_opts=4)
    print("[filter] done.")


if __name__ == "__main__":
    main()
