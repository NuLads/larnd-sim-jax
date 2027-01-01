"""Write the A13 inputs: A11 (no cathode tracks) without the tracks that run along a pixel axis.

Why: the straight-line reco snaps lines onto pixel-centre lines, and the simulation detects more
charge from a line over pixel centres. A track at an angle to the pixel axes crosses every position
within the pixel along its length and averages this out; a track along a pixel axis keeps one position
along its whole length. In the no-fit check (Obsidian note threshold_check) the 10 % of tracks within
3 deg of a pixel axis gave about 60 % of the predicted τ bias.

The direction is taken from the reco line (B14), as it would be on data: the least-squares line of the
segment centres against residual range, projected on the pixel plane (y, z). A track is removed when
that projection is within CUT_DEG of the y or z axis and at least MIN_PITCH pixel pitches long. The same
events are removed from every file. For reference, the same selection from the truth direction is printed.

    python3 optimize/scripts/make_axiscut_inputs.py
"""
import os
import h5py, numpy as np

D = "/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-"
SUF = "_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5"
SRC = {
    "tgt":  "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5",
    "B14":  "reco_line_d02" + SUF,
    "B25":  "truth_line_fit" + SUF,
    "B31":  "reco_line_d02_jit" + SUF,
}
CUT_DEG, MIN_PITCH, PITCH = 3.0, 3.0, 0.4434
TAG = "_noaxis3"
OUT = {k: v.replace("_nocathode.h5", f"_nocathode{TAG}.h5") for k, v in SRC.items()}


def directions(path):
    with h5py.File(path) as h:
        s = h["segments"][:]
    s = s[np.lexsort((s["range"], s["event_id"]))]
    ev, a = np.unique(s["event_id"], return_index=True); b = np.r_[a[1:], len(s)]
    dev, lp = np.zeros(len(ev)), np.zeros(len(ev))
    for j, (i0, i1) in enumerate(zip(a, b)):
        c = s[i0:i1]; R = c["range"].astype(float)
        V = np.linalg.lstsq(np.c_[np.ones_like(R), R], np.c_[c["x"], c["y"], c["z"]].astype(float), rcond=None)[0][1]
        L = R.max() - R.min()
        ang = np.degrees(np.arctan2(V[2], V[1]))
        dev[j] = abs(((ang + 45.0) % 90.0) - 45.0)          # 0 = along y or z, 45 = diagonal
        lp[j] = np.hypot(V[1], V[2]) / np.linalg.norm(V) * L  # pixel-plane projected length [cm]
    return ev, dev, lp


ev, dev, lp = directions(D + SRC["B14"])
axis = (dev < CUT_DEG) & (lp >= MIN_PITCH * PITCH)
keep_ev, removed = ev[~axis], ev[axis]
print(f"B14 reco direction: {len(ev):,} tracks; within {CUT_DEG:g} deg of a pixel axis and >= {MIN_PITCH:g} pitches: "
      f"{axis.sum():,} removed, {len(keep_ev):,} kept")
evt, devt, lpt = directions(D + SRC["tgt"])
assert np.array_equal(evt, ev)
axt = (devt < CUT_DEG) & (lpt >= MIN_PITCH * PITCH)
print(f"truth direction, same cut: {axt.sum():,}; both {np.sum(axis & axt):,}; reco only {np.sum(axis & ~axt):,}; truth only {np.sum(~axis & axt):,}")

for k in SRC:
    src, out = D + SRC[k], D + OUT[k]
    if not os.path.exists(src):
        print(f"{k}: {SRC[k]} not there yet, skipped"); continue
    if os.path.exists(out):
        print(f"{k}: exists, not overwritten: {OUT[k]}"); continue
    with h5py.File(src) as h:
        seg = h["segments"][:]
        traj = h["trajectories"][:] if "trajectories" in h else None
    assert np.array_equal(np.unique(seg["event_id"]), ev), f"{k}: event list differs"
    seg = seg[np.isin(seg["event_id"], keep_ev)]
    with h5py.File(out, "w") as f:
        f.create_dataset("segments", data=seg, compression="gzip", compression_opts=4)
        if traj is not None:
            f.create_dataset("trajectories", data=traj[np.isin(traj["event_id"], keep_ev)], compression="gzip", compression_opts=4)
        f.create_dataset("removed_event_id", data=removed)
        f.create_dataset("removed_axis_dev_deg", data=dev[axis].astype(np.float32))
        f.attrs["source"] = SRC[k]
        f.attrs["note"] = (f"A11 without tracks whose reco-line (B14) pixel-plane direction is within {CUT_DEG:g} deg of a "
                           f"pixel axis and >= {MIN_PITCH:g} pitches long")
    print(f"{k:4s} {len(seg):>10,} rows  {len(np.unique(seg['event_id'])):,} events -> {OUT[k]}  {os.path.getsize(out)/1e6:.0f} MB")
