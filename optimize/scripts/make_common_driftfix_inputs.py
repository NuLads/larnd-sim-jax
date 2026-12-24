"""Restrict the drift-fixed piecewise and Kalman reco outputs (every vertex
shifted by the empirical 0.2 cm, --drift_adjust all) to the same 9,134 events
as the A10 truth target, so A10-B11 / A10-B12 fit exactly the tracks of
A10-B8 / B9 / B10.

    python3 optimize/scripts/make_common_driftfix_inputs.py [pwl] [kal]
"""
import os, sys
import h5py, numpy as np

D = "/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-"
TGT = D + "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k.h5"
SRC = {
    "pwl": D + "reco_piecewise_driftall_seg_step_0.01cm_range_0.05cm.h5",
    "kal": D + "reco_kalman_driftall_seg_step_0.01cm_range_0.05cm.h5",
}
which = sys.argv[1:] or list(SRC)
with h5py.File(TGT) as h:
    common = np.unique(h["segments"]["event_id"][:])
print(f"A10 target: {len(common):,} events")
for k in which:
    src = SRC[k]
    out = src.replace(".h5", "_common9k.h5")
    assert not os.path.exists(out), f"{out} exists; remove it first"
    with h5py.File(src) as h:
        s = h["segments"][:]
    ev = np.unique(s["event_id"])
    keep = np.isin(s["event_id"], common)
    s = s[keep]
    got = np.unique(s["event_id"])
    missing = np.setdiff1d(common, got)
    print(f"{k}: reco has {len(ev):,} events; keeping {len(got):,} of the {len(common):,} common "
          f"({len(missing)} missing{': ' + str(missing[:10].tolist()) if len(missing) else ''})")
    assert (s["traj_id"] == 0).all(), k
    with h5py.File(out, "w") as f:
        f.create_dataset("segments", data=s, compression="gzip", compression_opts=4)
        f.attrs["source"] = os.path.basename(src)
        f.attrs["note"] = ("drift shift applied to every vertex (--drift_adjust all); "
                           "restricted to the events of the A10 common9k truth target")
        f.attrs["n_missing_common_events"] = len(missing)
    print(f"   {len(s):,} rows -> {os.path.basename(out)}  {os.path.getsize(out)/1e6:.0f} MB")
