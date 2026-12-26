"""Write the A12 inputs: the A11 truth target and straight-line reco (no cathode tracks)
restricted to proton tracks with |cos(angle to the drift axis)| < COS_CUT.

Why: the straight-line reco keeps one hit per pixel (the latest) before the line fit, so on
tracks that run steeply along drift it loses the anode-side end (late by +0.4 to +2.6 µs for
|cos| 0.6-0.966, track up to 0.45 cm short; see the Obsidian note reco_line__steep_track_ends).
The A12 fits test whether those tracks carry the reco-geometry part of the lifetime bias.

The angle is taken from the truth: the direction from the stopping-end segment centre to the
upstream-end segment centre, |cos| = |dx| / |d|. The same events are removed from both files.

    python3 optimize/scripts/make_anglecut_inputs.py
"""
import os
import h5py, numpy as np

D = "/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-"
SRC = {
    "tgt":  "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5",
    "line": "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5",
}
COS_CUT = 0.6
OUT = {k: v.replace("_nocathode.h5", "_nocathode_cos0p6.h5") for k, v in SRC.items()}
EXPECT = dict(n_events=8647, n_keep=7135)   # from the reco_line__steep_track_ends study

with h5py.File(D + SRC["tgt"]) as h:
    s = h["segments"][:]
ev = s["event_id"].astype(np.int64)
o = np.lexsort((-s["range"], ev))               # per event, upstream end -> stopping end
ev = ev[o]; xyz = np.stack([s["x"][o], s["y"][o], s["z"][o]], 1).astype(float)
uev, first = np.unique(ev, return_index=True)
last = np.r_[first[1:], len(ev)] - 1
assert len(uev) == EXPECT["n_events"], len(uev)
d = xyz[first] - xyz[last]
cosx = np.abs(d[:, 0]) / np.linalg.norm(d, axis=1)
keep = cosx < COS_CUT
keep_ev, removed = uev[keep], uev[~keep]
print(f"truth tracks: {len(uev):,}; |cos| < {COS_CUT}: {keep.sum():,}; removed: {len(removed):,}")
assert keep.sum() == EXPECT["n_keep"], "count differs from the study"

for k in ("tgt", "line"):
    out = D + OUT[k]
    assert not os.path.exists(out), f"{out} exists; remove it first"
    with h5py.File(D + SRC[k]) as h:
        seg = h["segments"][:]
        traj = h["trajectories"][:] if "trajectories" in h else None
    assert np.array_equal(np.unique(seg["event_id"]), uev), f"{k}: event list differs from the truth target"
    seg = seg[np.isin(seg["event_id"], keep_ev)]
    assert np.array_equal(np.unique(seg["event_id"]), keep_ev), k
    with h5py.File(out, "w") as f:
        f.create_dataset("segments", data=seg, compression="gzip", compression_opts=4)
        if traj is not None:
            f.create_dataset("trajectories", data=traj[np.isin(traj["event_id"], keep_ev)], compression="gzip", compression_opts=4)
        f.create_dataset("removed_event_id", data=removed)
        f.create_dataset("removed_cos_drift", data=cosx[~keep].astype(np.float32))
        f.attrs["source"] = SRC[k]
        f.attrs["note"] = (f"A11 (no cathode tracks) restricted to |cos(truth direction, drift axis)| < {COS_CUT}; "
                           f"the line reco loses the anode-side end of steeper tracks")
        f.attrs["cos_cut"] = COS_CUT
    print(f"{k:5s} {len(seg):>10,} rows  {len(keep_ev):,} events -> {OUT[k]}  {os.path.getsize(out)/1e6:.0f} MB")
