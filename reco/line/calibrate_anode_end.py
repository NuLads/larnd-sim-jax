"""Calibrate the anode-side end correction of the straight-line reco from MC truth.

The line reco keeps the latest hit of each pixel (earlier hits of a pixel come
up to centimetres before the charge arrives over it). On a track steep in drift
the pixel at the anode-side end also holds real track charge in its earlier
hits, so the line's anode-side end comes out late. The cathode-side end is not
affected.

For each bin of the reco line's |cos(angle to the drift axis)| this measures the
mean drift offset (reco - truth) of the anode-side end and of the cathode-side
end, and writes the asymmetry as a drift distance

    shift_cm(c) = v_drift * (<dt_anode> - <dt_cathode>),  clipped at 0,

which `reco.line.reco --anode_end_calib` adds to the anode-side end along the
line. Only events with event_id % 2 == PARITY are used, so the other half stays
free for validation.

    python3 -m reco.line.calibrate_anode_end --reco line_latest.h5 --truth truth.h5 \
        --out reco/line/anode_end_calib.csv
"""
import argparse

import h5py
import numpy as np

V_DRIFT = 0.1648       # cm/us, module0 at 0.5 kV/cm (only converts the output units)
X_ANODE = 30.27        # cm, |x| of the anode planes (cathode at x = 0)
EDGES = np.r_[0.0, 0.3, np.arange(0.4, 0.901, 0.05), 0.966]   # last bin 0.9-0.966: few tracks


def track_table(path):
    """Per event: drift-time extent of the segment centres and the end-to-end direction."""
    with h5py.File(path, "r") as f:
        s = f["segments"]
        ev, R = s["event_id"][:], s["range"][:]
        x, y, z = s["x"][:].astype(float), s["y"][:].astype(float), s["z"][:].astype(float)
    o = np.lexsort((-R, ev))
    ev, x, y, z = ev[o], x[o], y[o], z[o]
    uev, a = np.unique(ev, return_index=True)
    b = np.r_[a[1:], len(ev)] - 1
    t = (X_ANODE - np.abs(x)) / V_DRIFT
    d = np.stack([x[a] - x[b], y[a] - y[b], z[a] - z[b]], 1)
    cos = np.abs(d[:, 0]) / np.linalg.norm(d, axis=1)
    return dict(ev=uev, tmin=np.minimum.reduceat(t, a), tmax=np.maximum.reduceat(t, a), cos=cos)


def calibrate(reco_h5, truth_h5, parity=0):
    r, tr = track_table(reco_h5), track_table(truth_h5)
    ev = np.intersect1d(r["ev"], tr["ev"])
    ev = ev[ev % 2 == parity]
    i, j = np.searchsorted(r["ev"], ev), np.searchsorted(tr["ev"], ev)
    dt_an = r["tmin"][i] - tr["tmin"][j]
    dt_ca = r["tmax"][i] - tr["tmax"][j]
    c = r["cos"][i]
    rows = []
    for lo, hi in zip(EDGES[:-1], EDGES[1:]):
        k = (c >= lo) & (c < hi)
        if k.sum() < 20:
            continue
        shift = max(0.0, V_DRIFT * (dt_an[k].mean() - dt_ca[k].mean()))
        rows.append((0.5 * (lo + hi), shift, int(k.sum()), dt_an[k].mean(), dt_ca[k].mean()))
    return np.array(rows), len(ev)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--reco", required=True, help="line reco output made with --hits latest")
    ap.add_argument("--truth", required=True, help="truth segments .h5 (same events)")
    ap.add_argument("--out", required=True)
    ap.add_argument("--parity", type=int, default=0)
    a = ap.parse_args()
    rows, n = calibrate(a.reco, a.truth, a.parity)
    np.savetxt(a.out, rows, delimiter=",", fmt="%.5g",
               header=f"cos_center,shift_cm,n_tracks,dt_anode_us,dt_cathode_us  "
                      f"(events with event_id % 2 == {a.parity}, {n} tracks; reco {a.reco.split('/')[-1]})")
    for r in rows:
        print(f"  |cos| {r[0]:.3f}: shift {r[1]:.4f} cm  (n {int(r[2])}, dt anode {r[3]:+.3f}, cathode {r[4]:+.3f} us)")


if __name__ == "__main__":
    main()
