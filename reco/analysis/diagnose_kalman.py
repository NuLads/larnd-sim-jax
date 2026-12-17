"""Per-event trace of the Kalman reco pipeline so we can see where arc
length is lost. Dumps a one-row-per-event CSV + a 4-panel per-event PDF.

Expected rows: hit_pca_span → bin_assignment_span → kalman_smoothed_span
→ final_polyline_arclen. The step where span drops is the bug.
"""
import argparse
import sys
from pathlib import Path

import h5py
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.backends.backend_pdf import PdfPages
import numpy as np

from reco.common.io import iter_tracks
from reco.common.preprocess import select_primary_cluster
from reco.kalman.filter import kalman_smoothed_polyline, _resample_hits_onto_axis


def _polyline_arclen(poly):
    if len(poly) < 2:
        return 0.0
    return float(np.linalg.norm(np.diff(poly, axis=0), axis=1).sum())


def _pca_span(pts):
    c = pts.mean(axis=0)
    _, _, Vt = np.linalg.svd(pts - c, full_matrices=False)
    d = Vt[0] / (np.linalg.norm(Vt[0]) + 1e-30)
    t = (pts - c) @ d
    return float(t.max() - t.min()), c, d


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--hits", required=True)
    ap.add_argument("--out",  default="diagnostic/kalman_trace.pdf")
    ap.add_argument("--csv",  default="diagnostic/kalman_trace.csv")
    ap.add_argument("--n",    type=int, default=10)
    ap.add_argument("--meas_sigma_cm", type=float, default=0.3)
    args = ap.parse_args()

    rows = []
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    with PdfPages(args.out) as pdf:
        for i_batch, event_id, pts_raw, Q_raw, _ in iter_tracks(args.hits, limit=args.n):
            sel = select_primary_cluster(pts_raw, Q_raw, _)
            if sel is None:
                rows.append((i_batch, event_id, len(pts_raw), 0, 0, 0, 0, 0, 0,
                             "no cluster"))
                continue
            pts = sel["pts"]; Q = sel["Q"]

            # Step 1: hit cloud PCA span.
            pca_span, centroid, d_axis = _pca_span(pts)

            # Step 2: bin assignment.
            median_gap = float(np.median(np.diff(np.sort((pts - centroid) @ d_axis))))
            bin_w = max(0.01, median_gap)
            s_grid, meas, w = _resample_hits_onto_axis(pts, Q, d_axis, centroid, bin_w)
            valid = np.isfinite(meas[:, 0])
            n_valid = int(valid.sum())
            bin_span = (s_grid[valid].max() - s_grid[valid].min()) if n_valid >= 2 else 0.0

            # Step 3: Kalman smoother output.
            poly, _, nv = kalman_smoothed_polyline(pts, Q, seg_step=0.01,
                                                   meas_sigma_cm=args.meas_sigma_cm,
                                                   min_valid_bins=5)
            poly_arclen = _polyline_arclen(poly)
            poly_span_pca = float(((poly - centroid) @ d_axis).max() - ((poly - centroid) @ d_axis).min()) if len(poly) >= 2 else 0.0

            # Step 4: consecutive-vertex spacing (to see collapses).
            if len(poly) >= 2:
                diffs = np.linalg.norm(np.diff(poly, axis=0), axis=1)
                diff_mean = float(diffs.mean())
                diff_med = float(np.median(diffs))
                diff_min = float(diffs.min())
            else:
                diff_mean = diff_med = diff_min = 0.0

            rows.append((i_batch, event_id, len(pts_raw), len(pts),
                         pca_span, bin_w, n_valid, bin_span,
                         poly_arclen, poly_span_pca, diff_mean, diff_med, diff_min))

            # Per-event plot: (pca_axis vs each other dim) + hit vs smoothed
            fig, axs = plt.subplots(1, 3, figsize=(14, 4))
            t = (pts - centroid) @ d_axis
            poly_t = (poly - centroid) @ d_axis if len(poly) else np.array([])
            poly_perp0 = (poly - centroid - np.outer((poly - centroid) @ d_axis, d_axis))[:, 0] if len(poly) else np.array([])
            axs[0].scatter(t, pts[:, 1], c=Q, cmap="viridis", s=20)
            axs[0].scatter(poly_t, poly[:, 1], s=15, c="red", marker="x", label="Kalman vertices")
            axs[0].set_xlabel("PCA arc t [cm]"); axs[0].set_ylabel("y [cm]")
            axs[0].legend(fontsize=8)
            axs[0].set_title(f"batch {i_batch}  evID {event_id}  n_hit={len(pts)}")

            axs[1].scatter(t, pts[:, 2], c=Q, cmap="viridis", s=20)
            axs[1].scatter(poly_t, poly[:, 2], s=15, c="red", marker="x")
            axs[1].set_xlabel("PCA arc t [cm]"); axs[1].set_ylabel("z (lateral) [cm]")

            axs[2].axhline(0, c="k", ls=":", alpha=0.4)
            labels = ["hit PCA span", "bin span", "poly arclen", "poly span on PCA"]
            vals = [pca_span, bin_span, poly_arclen, poly_span_pca]
            axs[2].barh(labels, vals, color=["steelblue", "orange", "crimson", "purple"])
            for i, v in enumerate(vals):
                axs[2].text(v, i, f" {v:.2f}", va="center", fontsize=9)
            axs[2].set_xlabel("arc length [cm]")
            axs[2].set_title("where does arclen go?")

            fig.tight_layout()
            pdf.savefig(fig, dpi=120); plt.close(fig)

    # Write CSV
    import csv as _csv
    Path(args.csv).parent.mkdir(parents=True, exist_ok=True)
    with open(args.csv, "w") as f:
        w = _csv.writer(f)
        w.writerow(["batch", "eventID", "n_hit_raw", "n_hit_clean",
                    "pca_span", "bin_width", "n_valid_bins", "bin_span",
                    "poly_arclen", "poly_span_pca", "vertex_diff_mean",
                    "vertex_diff_median", "vertex_diff_min"])
        for r in rows:
            w.writerow(r if len(r) == 13 else list(r) + [""] * (13 - len(r)))
    print(f"[diag] trace PDF → {args.out}")
    print(f"[diag] trace CSV → {args.csv}")

    # Short summary to stdout
    print(f"\n{'batch':>5} {'ev':>5} {'nhit':>5} {'pca':>7} {'bin':>7} {'poly_arc':>9} {'poly_span':>9}")
    for r in rows:
        if len(r) < 13:
            continue
        print(f"  {r[0]:>5d} {r[1]:>5d} {r[3]:>5d} {r[4]:>7.2f} {r[7]:>7.2f} {r[8]:>9.2f} {r[9]:>9.2f}")


if __name__ == "__main__":
    main()
