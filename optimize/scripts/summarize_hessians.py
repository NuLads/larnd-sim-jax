"""Summarize all Hessian pickles produced by compute_hessian_array.sh.

Prints per-seed:
  - Averaged H over batches
  - Eigenvalues (via eigh)
  - Covariance = pinv(H) (in sigmoid-normalized param space)
  - Marginal σ for each param (sqrt diag of cov)
  - Correlation matrix

Usage (inside apptainer):
    apptainer exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
        /sdf/group/neutrino/pgranger/larnd-sim-jax.sif \
        python3 optimize/scripts/summarize_hessians.py \
            --glob 'fit_result/hess/history_batch*_<CONFIG>_hess_*.pkl'
"""
import argparse
import glob
import pickle
import re
import sys
from pathlib import Path

import numpy as np

PARAMS = ("Ab", "kb", "eField", "lifetime")
N = len(PARAMS)


def latest_batch_pickle_per_label(paths):
    """When nbatch runs sequentially, the final batch pickle overwrites each
    prior one; but if files from earlier batches linger, keep only the
    highest-batch file per LABEL."""
    best = {}
    for p in paths:
        bn = Path(p).name
        m = re.match(r"history_batch(\d+)_(.*)\.pkl$", bn)
        if not m:
            continue
        b = int(m.group(1))
        label = m.group(2)
        if label not in best or b > best[label][0]:
            best[label] = (b, p)
    return [p for _, p in best.values()]


def parse_seed_from_label(label):
    m = re.search(r"_hess_sd(\d+)_", label)
    return int(m.group(1)) if m else None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", default="fit_result/hess/history_batch*_*_hess_*.pkl")
    args = ap.parse_args()
    paths = sorted(glob.glob(args.glob))
    paths = latest_batch_pickle_per_label(paths)
    if not paths:
        print(f"[ERROR] no files matched {args.glob}", file=sys.stderr)
        sys.exit(2)

    print(f"# {'seed':>4} {'param':>8} {'σ_norm':>12} {'H_eig':>12}")
    for p in sorted(paths):
        label = re.match(r"history_batch\d+_(.*)\.pkl$", Path(p).name).group(1)
        seed = parse_seed_from_label(label)
        with open(p, "rb") as f:
            r = pickle.load(f)
        H_list = r.get("hessian", [])
        if not H_list:
            print(f"[WARN] {p}: empty hessian", file=sys.stderr)
            continue
        H_batches = np.array(H_list).reshape(len(H_list), N, N)
        H = H_batches.mean(axis=0)
        H = 0.5 * (H + H.T)                       # enforce symmetry
        evals, _ = np.linalg.eigh(H)
        try:
            cov = np.linalg.pinv(H, rcond=1e-8)
            sigma = np.sqrt(np.maximum(np.diag(cov), 0.0))
        except Exception as e:
            print(f"[WARN] {p}: pinv failed: {e}", file=sys.stderr)
            sigma = np.full(N, np.nan)

        print(f"# ---- seed={seed}  label={label[:70]}")
        print(f"# eigenvalues: {np.array2string(evals, formatter={'float':lambda x: f'{x:+.3e}'})}")
        print(f"# condition  : {evals.max()/max(abs(evals.min()), 1e-30):.3e}")
        for name, s, e in zip(PARAMS, sigma, np.diag(H)):
            print(f"  {seed:>4} {name:>8} {s:>12.4g}   {e:>+12.4g}")
        # correlation matrix (dense)
        if np.all(np.diag(cov) > 0):
            d = np.sqrt(np.diag(cov))
            corr = cov / np.outer(d, d)
            print("# corr matrix:")
            print("#       " + " ".join(f"{p:>10}" for p in PARAMS))
            for i, pi in enumerate(PARAMS):
                print(f"#   {pi:>5}  " + " ".join(f"{corr[i,j]:>+10.3f}" for j in range(N)))
        print()


if __name__ == "__main__":
    main()
