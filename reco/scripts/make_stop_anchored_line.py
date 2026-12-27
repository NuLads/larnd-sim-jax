"""Stop-anchored straight-line reco (fit config B20) from the two line inputs B14 and B15.

Keeping only the latest hit per pixel makes a track steep in drift about 0.3 cm
too short, missing its anode-side end. A drift shift moves the whole line and
cannot fix the length. It only sets which end carries the missing piece:
    B14, constant 0.2 cm shift:  cathode-side end right, anode-side end short
    B15, calibrated shift:       anode-side end right, cathode-side end short
Residual range is measured from the stopping end, so the end that matters is
the stop. Per track this takes the B15 line if its stopping end faces the
anode (smaller drift distance than the upstream end), else the B14 line.
Only the reco line and its stopping end (oriented by truth, as in B14/B15)
are used. The missing length then always sits at the upstream end.

    python3 -m reco.scripts.make_stop_anchored_line --b14 B14.h5 --b15 B15.h5 --output B20.h5
"""
import argparse

import h5py
import numpy as np

from reco.common.drift_shift import X_ANODE


def stop_faces_anode(seg):
    """Return {event_id: True if the stopping end is nearer the anode than the upstream end}."""
    o = np.lexsort((seg["range"], seg["event_id"]))
    s = seg[o]
    ev, i0 = np.unique(s["event_id"], return_index=True)
    i1 = np.r_[i0[1:], len(s)] - 1
    d_stop = X_ANODE - np.abs(s["x"][i0])
    d_up = X_ANODE - np.abs(s["x"][i1])
    return dict(zip(ev.tolist(), (d_stop < d_up).tolist()))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--b14", required=True, help="line reco with the 0.2 cm drift shift")
    ap.add_argument("--b15", required=True, help="line reco with the calibrated drift shift")
    ap.add_argument("--output", required=True)
    args = ap.parse_args()
    with h5py.File(args.b14, "r") as f:
        a = f["segments"][:]
    with h5py.File(args.b15, "r") as f:
        b = f["segments"][:]
    if set(np.unique(a["event_id"]).tolist()) != set(np.unique(b["event_id"]).tolist()):
        raise SystemExit("B14 and B15 hold different events")
    side = stop_faces_anode(a)
    anode = np.array([e for e, v in side.items() if v])
    out = np.concatenate([b[np.isin(b["event_id"], anode)], a[~np.isin(a["event_id"], anode)]])
    # keep the B14 event order (each track's rows stay in their own order)
    _, first = np.unique(a["event_id"], return_index=True)
    rank = dict(zip(a["event_id"][np.sort(first)].tolist(), range(len(first))))
    out = out[np.argsort(np.array([rank[e] for e in out["event_id"].tolist()]), kind="stable")]
    with h5py.File(args.output, "w") as f:
        f.create_dataset("segments", data=out)
    print(f"stop faces anode, from B15: {len(anode)} tracks; from B14: {len(side) - len(anode)}; "
          f"{len(out):,} segments → {args.output}")


if __name__ == "__main__":
    main()
