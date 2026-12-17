"""Build a per-seed (MAP, target, seed_id) table for a fit, to drive the
Hessian array job.

Usage (inside apptainer so jax imports work):
    apptainer exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
        /sdf/group/neutrino/pgranger/larnd-sim-jax.sif \
        python3 optimize/scripts/make_hessian_table.py \
            --glob 'fit_result/fit_noise/history_iter*_<LABEL_STEM>_tgtsd*.pkl' \
            --last-n 500 \
            --out optimize/scripts/hessian_table.tsv

Output file is a tab-separated table with one row per fit-pickle:
    seed_id  Ab_fit  kb_fit  eField_fit  lifetime_fit  Ab_tgt  kb_tgt  eField_tgt  lifetime_tgt

The SLURM array job (compute_hessian_array.sh) reads row $SLURM_ARRAY_TASK_ID
and launches a Hessian calculation at that MAP, with target pinned to the
seed's truth.
"""
import argparse
import glob
import pickle
import re
import sys
from pathlib import Path

import numpy as np

PARAMS = ("Ab", "kb", "eField", "lifetime")


def parse_seed(path):
    m = re.search(r"_tgtsd(\d+)\.pkl$", path)
    return int(m.group(1)) if m else None


def map_from_pickle(path, last_n):
    with open(path, "rb") as f:
        r = pickle.load(f)
    row = {"seed_id": parse_seed(path), "pkl": path}
    for p in PARAMS:
        hist = r.get(f"{p}_iter", [])
        if len(hist) == 0:
            print(f"[WARN] {path}: {p}_iter empty, using {p}_init", file=sys.stderr)
            row[f"{p}_fit"] = float(r[f"{p}_init"][0])
        else:
            tail = hist[-last_n:] if len(hist) >= last_n else hist[-max(1, len(hist)//10):]
            row[f"{p}_fit"] = float(np.mean(tail))
        tgt = r.get(f"{p}_target", [])
        if len(tgt) == 0:
            print(f"[WARN] {path}: {p}_target empty", file=sys.stderr)
            row[f"{p}_tgt"] = float("nan")
        else:
            row[f"{p}_tgt"] = float(tgt[0])
    return row


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--glob", required=True,
                    help="glob pattern for fit history pickles, "
                         "e.g. 'fit_result/fit_noise/history_iter*_<LABEL_STEM>_tgtsd*.pkl'")
    ap.add_argument("--last-n", type=int, default=500,
                    help="number of trailing iterations to average for MAP (default: 500)")
    ap.add_argument("--out", default="optimize/scripts/hessian_table.tsv",
                    help="output table path (TSV)")
    args = ap.parse_args()

    paths = sorted(glob.glob(args.glob))
    if not paths:
        print(f"[ERROR] no files matched {args.glob}", file=sys.stderr)
        sys.exit(2)

    # One pickle per seed; if multiple iter counts exist for the same seed
    # (e.g. a restart), keep the one with the largest iter.
    by_seed = {}
    for p in paths:
        s = parse_seed(p)
        if s is None:
            continue
        m = re.search(r"history_iter(\d+)_", Path(p).name)
        it = int(m.group(1)) if m else -1
        if s not in by_seed or it > by_seed[s][0]:
            by_seed[s] = (it, p)

    rows = [map_from_pickle(path, args.last_n) for _, path in sorted(by_seed.values())]
    rows = [r for r in rows if r["seed_id"] is not None]
    rows.sort(key=lambda r: r["seed_id"])

    cols = ["seed_id"] + [f"{p}_fit" for p in PARAMS] + [f"{p}_tgt" for p in PARAMS]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w") as f:
        f.write("\t".join(cols) + "\n")
        for r in rows:
            f.write("\t".join(
                str(r["seed_id"]) if c == "seed_id" else f"{r[c]:.6g}"
                for c in cols
            ) + "\n")
    print(f"[OK] wrote {len(rows)} rows → {out}")
    print(f"[OK] launch with:  sbatch --array=0-{len(rows)-1} "
          f"optimize/scripts/compute_hessian_array.sh")


if __name__ == "__main__":
    main()
