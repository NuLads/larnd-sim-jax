"""Test input: a reco line (B14) moved sideways by a random offset, uniform over one pixel pitch.

Why: the straight-line reco fits the line through the centres of the hit pixels, so for tracks that
run along a pixel axis the line snaps onto a pixel-centre line (see the Obsidian note threshold_check).
The simulation detects more charge from a line over pixel centres than between two rows, and the gap
grows with drift, which biases τ. True tracks sit uniformly across the pixel. Moving every reco line
perpendicular to itself in the pixel plane (y, z) by s ~ U(-W/2, W/2), W = --width pitches, makes its
position within the pixel uniform again; per track it adds a position error (rms W/sqrt(12) pitches).
The drift coordinate x is not touched. The shift is the same for every segment of a track (rigid
translation), and reproducible (per-event generator seeded by --seed and the event id).

    python3 -m reco.scripts.make_jitter_line --input B14.h5 --output OUT.h5 [--width 1] [--seed 1]
"""
import argparse
import time
import h5py
import numpy as np
from reco.common.io import write_segments

PITCH = 0.4434   # cm, module0 pixel pitch (140 x 280 pixels, no tile gaps)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--input", required=True, help="reco line segments .h5 (B14)")
    ap.add_argument("--output", required=True)
    ap.add_argument("--width", type=float, default=1.0, help="full width of the uniform shift, in pixel pitches")
    ap.add_argument("--pitch", type=float, default=PITCH)
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    t0 = time.time()
    with h5py.File(args.input, "r") as f:
        s = f["segments"][:]
    s = s[np.lexsort((s["range"], s["event_id"]))]
    ev, a = np.unique(s["event_id"], return_index=True)
    b = np.r_[a[1:], len(s)]
    W = args.width * args.pitch
    shifts, steep = [], 0
    for e, i0, i1 in zip(ev, a, b):
        c = s[i0:i1]
        R = c["range"].astype(float)
        P = np.c_[c["x"], c["y"], c["z"]].astype(float)
        V = np.linalg.lstsq(np.c_[np.ones_like(R), R], P, rcond=None)[0][1]
        u = V / np.linalg.norm(V)
        rng = np.random.default_rng([args.seed, int(e)])
        vy, vz = u[1], u[2]; nv = np.hypot(vy, vz)
        if nv < 1e-3:                      # along drift: any direction in the pixel plane is sideways
            ang = rng.uniform(0, 2 * np.pi); ny, nz = np.cos(ang), np.sin(ang); steep += 1
        else:
            ny, nz = -vz / nv, vy / nv
        sh = rng.uniform(-0.5 * W, 0.5 * W)
        for k in ("y", "y_start", "y_end"):
            s[k][i0:i1] += sh * ny
        for k in ("z", "z_start", "z_end"):
            s[k][i0:i1] += sh * nz
        shifts.append(sh)
    write_segments(args.output, s)
    shifts = np.array(shifts)
    print(f"{len(ev)} tracks, {len(s):,} segments in {time.time() - t0:.0f} s -> {args.output}")
    print(f"  shift width {args.width:g} pitch = {W * 10:.2f} mm; applied shift mean {shifts.mean() * 10:+.3f} mm, "
          f"rms {shifts.std() * 10:.3f} mm (uniform: {W / np.sqrt(12) * 10:.3f}); {steep} tracks along drift (random direction)")


if __name__ == "__main__":
    main()
