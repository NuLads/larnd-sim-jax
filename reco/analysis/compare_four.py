"""Four-way reco comparison: truth / straight-line / piecewise / Kalman.

Per-event: 2-D projections (drift x vs y, drift x vs z, y vs z) + the dE/dx
vs residual range panel. Across events: a track-length comparison summary.

Writes:
  diagnostic/compare_four_events.pdf          — 20-event grid
  diagnostic/compare_four_tracklen.pdf        — length histograms + bias
  diagnostic/compare_four_tracklen.csv        — per-event length table

Event-id convention:
  * hits input + my recos (piecewise, kalman): event_id = batch index.
  * truth + straight-line production reco: event_id = physical event id
    (e.g. 0, 2, 3, 4, …).
  * To join: for each batch i, look up its hit-file eventID = ev_phys[i];
    truth and straight-line are queried by ev_phys[i]; piecewise/kalman by i.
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


# -------- padding filter (same as reco.common.io) --------
_PAD_X = 0.222
_PAD_Y = 0.222
_PAD_TOL = 1e-3


def load_hits_by_batch(path, max_batches=200):
    """Yield (batch_idx, phys_event_id, pts[Nx3 in (drift, y, lateral) order], Q)
    for the first `max_batches` non-empty batches, with padding hits removed."""
    out = {}
    with h5py.File(path, "r") as f:
        batches = sorted(f.keys(), key=lambda s: int(s.split("_")[1]))[:max_batches]
        for b in batches:
            g = f[b]
            n_hits = g["pix_x"].shape[0]
            if n_hits == 0:
                continue
            px = np.asarray(g["pix_x"][:], dtype=float)
            py = np.asarray(g["pix_y"][:], dtype=float)
            pz = np.asarray(g["pix_z"][:], dtype=float)
            pad_mask = (np.abs(px - _PAD_X) < _PAD_TOL) & (np.abs(py - _PAD_Y) < _PAD_TOL)
            keep = ~pad_mask
            if not keep.any():
                continue
            ev_all = g["eventID"][:]
            ev_real = ev_all[keep]
            vals, counts = np.unique(ev_real, return_counts=True)
            ev = int(vals[np.argmax(counts)])
            pts = np.stack([pz[keep], py[keep], px[keep]], axis=1)
            Q = np.asarray(g["Q"][:], dtype=float)[keep]
            out[int(b.split("_")[1])] = (ev, pts, Q)
    return out


def load_segments(path, keys):
    """Read `segments` and group by event_id; return {event_id: structured array}."""
    with h5py.File(path, "r") as f:
        s = f["segments"][:]
    out = {}
    for ev in keys:
        m = s["event_id"] == ev
        if m.any():
            out[int(ev)] = s[m]
    return out


def load_all_segments(path):
    """Load every unique event_id into a dict."""
    with h5py.File(path, "r") as f:
        s = f["segments"][:]
    evs, inv = np.unique(s["event_id"], return_inverse=True)
    out = {}
    for i, ev in enumerate(evs):
        out[int(ev)] = s[inv == i]
    return out


# ------------- Plot helpers -------------
RECO_COLORS = {
    "truth":     ("black", 1.4, 1.0),
    "straight":  ("tab:green", 1.2, 0.85),
    "piecewise": ("tab:red",   1.2, 0.85),
    "kalman":    ("tab:blue",  1.2, 0.85),
}


def _plot_track(ax, xa, xb, pts_hit, Q, seg_dict,
                xlabel="drift x [cm]", ylabel="z [cm]"):
    """Draw hits + overlays. `seg_dict` maps name → segment array (any
    missing/None entry is skipped)."""
    if pts_hit is not None and len(pts_hit):
        ax.scatter(pts_hit[:, xa], pts_hit[:, xb], c=Q, cmap="viridis",
                   s=10, alpha=0.8, label="hits (c=Q)")
    for name, seg in seg_dict.items():
        if seg is None or not len(seg):
            continue
        color, lw, alpha = RECO_COLORS[name]
        coords = (seg["x"], seg["y"], seg["z"])
        ax.plot(coords[xa], coords[xb], "-", color=color, lw=lw, alpha=alpha,
                label=name)
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.set_aspect("equal", "datalim")


def _plot_dedx(ax, seg_dict):
    for name, seg in seg_dict.items():
        if seg is None or not len(seg):
            continue
        color, lw, alpha = RECO_COLORS[name]
        ax.plot(seg["range"], seg["dEdx"], "-", color=color, lw=lw,
                alpha=alpha, label=name)
    ax.set_xlabel("residual range [cm]")
    ax.set_ylabel("dE/dx [MeV/cm]")
    ax.set_yscale("log")
    ax.grid(True, which="both", ls=":", alpha=0.3)
    ax.legend(fontsize=7)


def _length(seg):
    if seg is None or not len(seg):
        return float("nan")
    return float(seg["dx"].sum())


def _header_text(i_batch, ev_id, truth, straight, pwl, kal, n_hits):
    L = _length
    return (f"batch {i_batch}  |  evID {ev_id}  |  hits: {n_hits}\n"
            f"truth: {L(truth):.2f} cm   straight: {L(straight):.2f}   "
            f"pwl: {L(pwl):.2f}   kalman: {L(kal):.2f}")


# ------------- Entrypoint -------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits",     required=True)
    ap.add_argument("--truth",    required=True)
    ap.add_argument("--straight", required=True)
    ap.add_argument("--pwl",      required=True)
    ap.add_argument("--kalman",   required=True)
    ap.add_argument("--out_events",  default="diagnostic/compare_four_events.pdf")
    ap.add_argument("--out_lens",    default="diagnostic/compare_four_tracklen.pdf")
    ap.add_argument("--out_csv",     default="diagnostic/compare_four_tracklen.csv")
    ap.add_argument("--n", type=int, default=20)
    ap.add_argument("--max_batches", type=int, default=200)
    args = ap.parse_args()
    Path(args.out_events).parent.mkdir(parents=True, exist_ok=True)

    print("[compare] loading hits...")
    hits = load_hits_by_batch(args.hits, max_batches=args.max_batches)
    batch_items = sorted(hits.items())[: args.n]
    phys_evs = {ev for _, (ev, _, _) in batch_items}

    print("[compare] loading truth, straight-line, piecewise, kalman...")
    # All four files now key by the same physical event_id.
    truth_by_ev    = load_segments(args.truth,    phys_evs)
    straight_by_ev = load_segments(args.straight, phys_evs)
    pwl_by_ev      = load_segments(args.pwl,      phys_evs)
    kal_by_ev      = load_segments(args.kalman,   phys_evs)

    # -------------- Per-event grid plot --------------
    print(f"[compare] writing per-event grid → {args.out_events}")
    with PdfPages(args.out_events) as pdf:
        for (i_batch, (ev, pts, Q)) in batch_items:
            seg_dict = dict(
                truth=    truth_by_ev.get(ev),
                straight= straight_by_ev.get(ev),
                piecewise=pwl_by_ev.get(ev),
                kalman=   kal_by_ev.get(ev),
            )
            fig, axs = plt.subplots(2, 2, figsize=(12, 10))
            fig.suptitle(_header_text(i_batch, ev,
                                      seg_dict["truth"], seg_dict["straight"],
                                      seg_dict["piecewise"], seg_dict["kalman"],
                                      len(pts)), fontsize=10)
            _plot_track(axs[0, 0], 0, 2, pts, Q, seg_dict,
                        xlabel="drift x [cm]", ylabel="z (lateral) [cm]")
            axs[0, 0].legend(fontsize=7, loc="best")
            _plot_track(axs[0, 1], 0, 1, pts, Q, seg_dict,
                        xlabel="drift x [cm]", ylabel="y [cm]")
            _plot_track(axs[1, 0], 2, 1, pts, Q, seg_dict,
                        xlabel="z (lateral) [cm]", ylabel="y [cm]")
            _plot_dedx(axs[1, 1], seg_dict)
            fig.tight_layout()
            pdf.savefig(fig, dpi=120); plt.close(fig)

    # -------------- Length comparison --------------
    # All four files now key by physical event_id → just union-join on event_id.
    print("[compare] computing track-length comparison across all events...")
    truth_lens    = _length_dict(args.truth)
    straight_lens = _length_dict(args.straight)
    pwl_lens      = _length_dict(args.pwl)
    kal_lens      = _length_dict(args.kalman)

    all_evs = sorted(set(truth_lens) | set(straight_lens)
                     | set(pwl_lens) | set(kal_lens))
    rows = []
    for ev in all_evs:
        rows.append((
            ev,
            truth_lens.get(ev, np.nan),
            straight_lens.get(ev, np.nan),
            pwl_lens.get(ev, np.nan),
            kal_lens.get(ev, np.nan),
        ))
    arr = np.array([r[1:] for r in rows])          # (N, 4)
    truth_len = arr[:, 0]; straight_len = arr[:, 1]
    pwl_len = arr[:, 2];   kal_len = arr[:, 3]

    # CSV
    with open(args.out_csv, "w") as f:
        f.write("event_id,truth_len,straight_len,pwl_len,kal_len\n")
        for r in rows:
            f.write(",".join(["" if (isinstance(v, float) and np.isnan(v))
                              else f"{v:.4g}" for v in r]) + "\n")
    print(f"[compare] CSV → {args.out_csv}")

    # -------------- Length plot --------------
    print(f"[compare] writing track-length plot → {args.out_lens}")
    with PdfPages(args.out_lens) as pdf:
        # 1) overlaid length histograms
        fig, ax = plt.subplots(figsize=(8, 5))
        bins = np.linspace(0, 15, 60)
        for name, data in [("truth", truth_len), ("straight", straight_len),
                           ("piecewise", pwl_len), ("kalman", kal_len)]:
            d = data[np.isfinite(data)]
            color, _, _ = RECO_COLORS[name]
            ax.hist(d, bins=bins, histtype="step", lw=1.5, color=color,
                    label=f"{name}  N={len(d)}, μ={d.mean():.2f}, med={np.median(d):.2f}")
        ax.set_xlabel("track length [cm]")
        ax.set_ylabel("tracks per bin")
        ax.set_title("Track-length distributions")
        ax.legend(fontsize=9)
        ax.grid(True, ls=":", alpha=0.3)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # 2) length-diff vs truth (per batch) histograms
        fig, axs = plt.subplots(1, 3, figsize=(14, 4), sharey=True)
        bins = np.linspace(-5, 5, 50)
        for ax, (name, data) in zip(axs, [("straight", straight_len),
                                          ("piecewise", pwl_len),
                                          ("kalman", kal_len)]):
            diff = data - truth_len
            m = np.isfinite(diff)
            d = diff[m]
            color, _, _ = RECO_COLORS[name]
            ax.hist(d, bins=bins, color=color, alpha=0.6)
            ax.axvline(0, color="k", lw=1.0)
            ax.set_title(f"{name} - truth\n"
                         f"N={len(d)}, μ={d.mean():+.3f}, med={np.median(d):+.3f}, "
                         f"RMS={d.std():.3f} cm", fontsize=10)
            ax.set_xlabel("length diff [cm]")
            ax.grid(True, ls=":", alpha=0.3)
        axs[0].set_ylabel("tracks per bin")
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

        # 3) scatter: reco_len vs truth_len
        fig, axs = plt.subplots(1, 3, figsize=(14, 4.5))
        for ax, (name, data) in zip(axs, [("straight", straight_len),
                                          ("piecewise", pwl_len),
                                          ("kalman", kal_len)]):
            m = np.isfinite(truth_len) & np.isfinite(data)
            color, _, _ = RECO_COLORS[name]
            ax.scatter(truth_len[m], data[m], s=4, c=color, alpha=0.3)
            lo = min(float(truth_len[m].min()), float(data[m].min()), 0)
            hi = max(float(truth_len[m].max()), float(data[m].max()), 1)
            ax.plot([lo, hi], [lo, hi], "k--", lw=1.0, alpha=0.6)
            ax.set_xlabel("truth length [cm]")
            ax.set_ylabel(f"{name} length [cm]")
            ax.set_title(f"{name} vs truth  (N={m.sum()})")
            ax.set_aspect("equal", "datalim")
            ax.grid(True, ls=":", alpha=0.3)
        fig.tight_layout(); pdf.savefig(fig); plt.close(fig)

    print("[compare] done.")


def _length_dict(path):
    """Vectorized per-event track-length sum from a `segments` HDF5."""
    with h5py.File(path, "r") as f:
        ev = f["segments"]["event_id"][:]
        dx = f["segments"]["dx"][:]
    evs, inv = np.unique(ev, return_inverse=True)
    lens = np.bincount(inv, weights=dx)
    return {int(e): float(l) for e, l in zip(evs, lens)}


if __name__ == "__main__":
    main()
