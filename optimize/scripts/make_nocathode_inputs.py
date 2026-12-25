"""Write the A11 inputs: the A10 common-9k truth target and straight-line reco with the
proton tracks at the cathode removed. Those tracks have a residual range that is too short:

  * crossing: the track has segments on both sides of the cathode plane (x = 0). The
    truth R is summed over LAr segments only, so upstream of the ~0.6 cm cathode gap it
    leaves out the path (and energy) lost in the gap.
  * cathode stop: the stopping-end segment (smallest R) lies within STOP_CUT_CM of x = 0,
    so the proton most likely stops inside the gap and R is counted from the wrong end.

With the flow dE/dx(R) these tracks put +6 % / +2 % too much charge into the sim at the
longest drift; that is the drift slope behind the flow-model part of the lifetime bias.
See the Obsidian note flow_ne__cathode_range.

    python3 optimize/scripts/make_nocathode_inputs.py
"""
import os
import h5py, numpy as np

D = "/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-"
SRC = {
    "tgt":  "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k.h5",
    "line": "edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm_common9k.h5",
}
OUT = {k: v.replace("_common9k.h5", "_common9k_nocathode.h5") for k, v in SRC.items()}
STOP_CUT_CM = 1.0
EXPECT = dict(n_events=9134, n_cross=251, n_stop=236)   # from the flow_ne__cathode_range study

# --- classify the truth tracks (one proton track per event) ---
with h5py.File(D + SRC["tgt"]) as h:
    s = h["segments"][:]
ev = s["event_id"].astype(np.int64)
o = np.lexsort((-s["range"], ev))               # per event, start -> stopping end
ev, x = ev[o], s["x"][o].astype(float)
uev, first = np.unique(ev, return_index=True)
last = np.r_[first[1:], len(ev)] - 1
assert len(uev) == EXPECT["n_events"], len(uev)
assert all(len(np.unique(s["file_traj_id"][s["event_id"] == e])) == 1 for e in uev[:200]), "expected one track per event"
xmin = np.minimum.reduceat(x, first); xmax = np.maximum.reduceat(x, first)
cross = (xmin < 0) & (xmax > 0)
stop = ~cross & (np.abs(x[last]) < STOP_CUT_CM)
print(f"truth tracks: {len(uev):,}; crossing x = 0: {cross.sum()}; stopping within {STOP_CUT_CM} cm of x = 0: {stop.sum()}")
assert cross.sum() == EXPECT["n_cross"] and stop.sum() == EXPECT["n_stop"], "counts differ from the study"
removed = uev[cross | stop]; keep_ev = uev[~(cross | stop)]
print(f"removing {len(removed)} events, keeping {len(keep_ev):,}")

# --- write both files restricted to the kept events ---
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
        f.create_dataset("removed_reason", data=np.where(cross[np.isin(uev, removed)], 1, 2).astype(np.int8))  # 1 crossing, 2 cathode stop
        f.attrs["source"] = SRC[k]
        f.attrs["note"] = (f"A10 common9k minus proton tracks crossing the cathode plane (x = 0) or stopping within "
                           f"{STOP_CUT_CM} cm of it (truth classification); their residual range is too short")
        f.attrs["n_removed_crossing"] = int(cross.sum()); f.attrs["n_removed_cathode_stop"] = int(stop.sum())
    print(f"{k:5s} {len(seg):>10,} rows  {len(keep_ev):,} events -> {OUT[k]}  {os.path.getsize(out)/1e6:.0f} MB")
