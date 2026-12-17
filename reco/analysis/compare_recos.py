"""Per-event diagnostic: overlay the hit cloud, the truth segments, and the
reco outputs (piecewise + Kalman) on the same 2-D projections. Produces one
multi-page PDF (or a grid of PNGs) covering the first N events.

Usage:
    apptainer exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
        /sdf/group/neutrino/pgranger/larnd-sim-jax.sif \
        python3 -m reco.analysis.compare_recos \
            --hits   /sdf/data/.../output_*-larndsim_jax_lbl_*.h5 \
            --truth  /sdf/data/.../output_*-edepsim_lbl_*.h5 \
            --pwl    /tmp/pwl_eps15.h5 \
            --kalman /tmp/kal_eps15.h5 \
            --out    /tmp/reco_compare.pdf \
            --n 20
"""
import argparse
import os
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np


def load_hits_by_batch(path, max_batches=50):
    """Return a dict mapping (batch_idx, event_id) → (pts, Q, ticks).
    pts is in LArndsim drift-swapped frame: (drift=pix_z, y=pix_y, lateral=pix_x)."""
    out = {}
    with h5py.File(path, "r") as f:
        batches = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))[:max_batches]
        for b in batches:
            g = f[b]
            if "pix_x" not in g:
                continue
            ev = int(g["eventID"][0]) if g["eventID"].shape[0] else -1
            pts = np.stack([
                np.asarray(g["pix_z"][:], dtype=float),
                np.asarray(g["pix_y"][:], dtype=float),
                np.asarray(g["pix_x"][:], dtype=float),
            ], axis=1)
            Q = np.asarray(g["Q"][:], dtype=float)
            tk = np.asarray(g["ticks"][:], dtype=float)
            out[(int(b.split("_")[1]), ev)] = (pts, Q, tk)
    return out


def load_segments_by_event(path, event_ids):
    """Read `segments` dataset once, group by event_id, keep only `event_ids`."""
    with h5py.File(path, "r") as f:
        s = f["segments"][:]
    out = {}
    for ev in event_ids:
        m = s["event_id"] == ev
        if m.any():
            out[int(ev)] = s[m]
    return out


def load_reco_by_batch(path):
    """Group reco output by its `event_id` field, which (post-fix) is the
    batch index + 1 so each polyline gets a unique id."""
    with h5py.File(path, "r") as f:
        s = f["segments"][:]
    out = {}
    for ev in np.unique(s["event_id"]):
        out[int(ev)] = s[s["event_id"] == ev]
    return out


def _coords(seg):
    """Return (drift, y, lateral) triplet for a segment array.
    All segment files (truth + reco) use the convention: x=drift, z=lateral.
    The hit input file flips: pix_z=drift, pix_x=lateral — the io.iter_tracks
    reader rewrites hits into (drift, y, lateral) order already."""
    return seg["x"], seg["y"], seg["z"]


def _plot_track(ax, xa, xb, pts_hit, Q, truth_seg=None, pwl_seg=None, kal_seg=None,
                xlabel="drift x [cm]", ylabel="z [cm]"):
    """Render one 2-D projection with hits + overlays. `xa`/`xb` index the
    (drift, y, lateral) axes (0=drift, 1=y, 2=lateral)."""
    if pts_hit is not None and len(pts_hit):
        ax.scatter(pts_hit[:, xa], pts_hit[:, xb], c=Q, cmap="viridis",
                   s=10, alpha=0.8, label="hits (c=Q)")
    for seg, lbl, color, lw in [
        (truth_seg, "truth",     "black",    1.0),
        (pwl_seg,   "piecewise", "tab:red",  1.2),
        (kal_seg,   "kalman",    "tab:blue", 1.2),
    ]:
        if seg is None or not len(seg):
            continue
        coords = _coords(seg)
        ax.plot(coords[xa], coords[xb], "-", color=color, lw=lw, alpha=0.85,
                label=lbl)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", "datalim")


def _plot_dedx_vs_range(ax, truth_seg, pwl_seg, kal_seg):
    if truth_seg is not None and len(truth_seg):
        ax.plot(truth_seg["range"], truth_seg["dEdx"], "-", color="black",
                lw=1.0, alpha=0.6, label="truth")
    if pwl_seg is not None and len(pwl_seg):
        ax.plot(pwl_seg["range"], pwl_seg["dEdx"], "-", color="tab:red",
                lw=1.2, alpha=0.85, label="piecewise")
    if kal_seg is not None and len(kal_seg):
        ax.plot(kal_seg["range"], kal_seg["dEdx"], "-", color="tab:blue",
                lw=1.2, alpha=0.85, label="kalman")
    ax.set_xlabel("residual range [cm]")
    ax.set_ylabel("dE/dx [MeV/cm]")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.3)


def _header_text(i_batch, ev_id, truth_seg, pwl_seg, kal_seg, n_hits):
    def L(seg):
        if seg is None or not len(seg): return "—"
        return f"{seg['dx'].sum():.2f} cm, N={len(seg)}"
    return (f"batch {i_batch}  |  event_id {ev_id}  |  hits: {n_hits}\n"
            f"truth: {L(truth_seg)}   pwl: {L(pwl_seg)}   kalman: {L(kal_seg)}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits",   required=True)
    ap.add_argument("--truth",  required=True)
    ap.add_argument("--pwl",    required=True)
    ap.add_argument("--kalman", required=True)
    ap.add_argument("--out",    default="diagnostic/reco_compare_latest.pdf",
                    help="output PDF path. Project convention: diagnostic plots "
                         "live under diagnostic/.")
    ap.add_argument("--n",      type=int, default=20)
    ap.add_argument("--max_batches", type=int, default=60)
    args = ap.parse_args()

    hits = load_hits_by_batch(args.hits, max_batches=args.max_batches)
    if not hits:
        raise SystemExit("no hits loaded")
    # Each "page" = one batch. Use batch index to key hits + reco; use
    # the batch's physical event_id to key the truth file.
    batch_items = sorted(hits.items(), key=lambda kv: kv[0][0])[: args.n]

    print(f"[compare] overlaying {len(batch_items)} batches from {args.hits}")

    phys_evs = {ev for (_, ev) in [k for k, _ in batch_items]}
    truth_by_ev  = load_segments_by_event(args.truth,  phys_evs)
    pwl_by_batch = load_reco_by_batch(args.pwl)
    kal_by_batch = load_reco_by_batch(args.kalman)

    with PdfPages(args.out) as pdf:
        for (i_batch, ev), (pts, Q, _) in batch_items:
            # Reco output has event_id = i_batch (0-based, matches project
            # convention: 1 batch = 1 physical event = 1 track).
            pwl_seg = pwl_by_batch.get(i_batch)
            kal_seg = kal_by_batch.get(i_batch)
            truth_seg = truth_by_ev.get(int(ev))

            fig, axs = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(_header_text(i_batch, ev, truth_seg, pwl_seg, kal_seg, len(pts)),
                         fontsize=10)
            _plot_track(axs[0, 0], 0, 2, pts, Q, truth_seg, pwl_seg, kal_seg,
                        xlabel="drift x [cm]", ylabel="z (lateral) [cm]")
            axs[0, 0].legend(fontsize=7, loc="best")
            _plot_track(axs[0, 1], 0, 1, pts, Q, truth_seg, pwl_seg, kal_seg,
                        xlabel="drift x [cm]", ylabel="y [cm]")
            _plot_track(axs[1, 0], 2, 1, pts, Q, truth_seg, pwl_seg, kal_seg,
                        xlabel="z (lateral) [cm]", ylabel="y [cm]")
            _plot_dedx_vs_range(axs[1, 1], truth_seg, pwl_seg, kal_seg)
            axs[1, 1].legend(fontsize=7)
            fig.tight_layout()
            pdf.savefig(fig, dpi=120)
            plt.close(fig)
    print(f"[compare] wrote {args.out}")


if __name__ == "__main__":
    main()
