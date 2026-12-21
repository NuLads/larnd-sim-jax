"""Write the four input files restricted to the events common to the line (B5),
piecewise (B6) and Kalman (B7) recos: three sims + one truth target."""
import h5py, numpy as np, os
D = "/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-"
SRC = {
    "line": "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5",
    "pwl":  "reco_piecewise_seg_step_0.01cm_range_0.05cm_filtered.h5",
    "kal":  "reco_kalman_seg_step_0.01cm_range_0.05cm_filtered.h5",
    "tgt":  "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise.h5",
}
OUT = {k: v.replace(".h5", "_common9k.h5") for k, v in SRC.items()}
ev = {}
for k in ("line", "pwl", "kal", "tgt"):
    with h5py.File(D + SRC[k]) as h:
        ev[k] = np.unique(h["segments"]["event_id"][:])
common = ev["line"]
for k in ("pwl", "kal", "tgt"):
    common = np.intersect1d(common, ev[k])
print("common events:", len(common), {k: len(v) for k, v in ev.items()})
for k in SRC:
    out = D + OUT[k]
    assert not os.path.exists(out), out
    with h5py.File(D + SRC[k]) as h:
        s = h["segments"][:]
        traj = h["trajectories"][:] if "trajectories" in h else None
    keep = np.isin(s["event_id"], common)
    s = s[keep]
    assert np.array_equal(np.unique(s["event_id"]), common), k
    assert (s["traj_id"] == 0).all(), k
    with h5py.File(out, "w") as f:
        f.create_dataset("segments", data=s, compression="gzip", compression_opts=4)
        if traj is not None:
            f.create_dataset("trajectories", data=traj[np.isin(traj["event_id"], common)], compression="gzip", compression_opts=4)
        f.attrs["source"] = SRC[k]
        f.attrs["note"] = "restricted to the events common to line/piecewise/kalman recos and the matched truth target"
    print(f"{k:5s} {len(s):>10,} rows  {len(common):,} events -> {OUT[k]}  {os.path.getsize(out)/1e6:.0f} MB")
