#!/usr/bin/env python3
"""Read the arms of optimize/scripts/speedtest_ABCD.sh and print the step-time comparison.

    python3 optimize/analysis_scripts/read_speedtest.py [fit_result/fit_speedtest] [--log-dir logs/speedtest]

Per arm: iterations done, first-pass time (the first visit of every batch: tracing, compiling, target simulation), median
step time over the later passes (steady state), its ratio to the base arm, the projected wall time of a 15000-iteration
fit, the peak host RSS from the job log, and the largest relative loss difference to the base arm over the first
iterations (the flags of arms 1-3 are bitwise or round-off level, but the fit runs with --non_deterministic, so a
few-ulp difference is expected; anything larger is a bug).
"""
import argparse
import glob
import os
import pickle
import re

import numpy as np


def load(path):
    with open(path, 'rb') as f:
        h = pickle.load(f)
    return {k: np.asarray(v, dtype=float) for k, v in h.items() if k in ('step_time', 'losses_iter')}


def peak_rss_gb(log_dir, label):
    for log in glob.glob(os.path.join(log_dir, '*.out')):
        txt = open(log, errors='replace').read()
        if label in txt:
            m = re.findall(r'Maximum resident set size \(kbytes\): (\d+)', txt)
            return max(int(x) for x in m) / 1024 ** 2 if m else None
    return None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument('result_dir', nargs='?', default='fit_result/fit_speedtest')
    ap.add_argument('--log-dir', default='logs/speedtest')
    ap.add_argument('--full-iters', type=int, default=15000)
    ap.add_argument('--n-loss-cmp', type=int, default=20)
    ap.add_argument('--nbatch', type=int, default=100, help='SPEED_NBATCH of the run (batches per pass)')
    a = ap.parse_args()

    names = {0: 'base', 1: 'pcache', 2: 'bucket', 3: 'lru', 4: 'lru64k'}
    arms = {}
    for p in glob.glob(os.path.join(a.result_dir, 'history_iter*_SP*.pkl')):
        m = re.search(r'history_iter(\d+)_(.*_SP(\d+))\.pkl$', os.path.basename(p))
        if not m:
            continue
        it, label, arm = int(m[1]), m[2], int(m[3])
        if arm not in arms or it > arms[arm]['it']:
            arms[arm] = dict(it=it, label=label, name=names.get(arm, '?'), nb=a.nbatch, path=p)
    if not arms:
        raise SystemExit(f'no speedtest history in {a.result_dir}')

    base = None
    print(f"{'arm':<10}{'iters':>7}{'pass1 min':>11}{'steady s/it':>13}{'vs base':>9}"
          f"{'15k-it fit h':>14}{'RSS GB':>8}{'max |dloss|/loss':>18}")
    for arm in sorted(arms):
        d = arms[arm]
        h = load(d['path'])
        st, nb = h['step_time'], d['nb']
        first = st[:nb].sum() / 60
        later = st[nb:]
        steady = float(np.median(later[len(later) // 2:])) if len(later) else float('nan')  # 2nd half of the later passes
        if arm == 0:
            base = dict(steady=steady, loss=h['losses_iter'])
        ratio = steady / base['steady'] if base else float('nan')
        proj = (st[:nb].sum() + (a.full_iters - nb) * steady) / 3600
        dl = ''
        if base is not None and arm != 0:
            n = min(a.n_loss_cmp, len(base['loss']), len(h['losses_iter']))
            dl = f"{np.max(np.abs(h['losses_iter'][:n] - base['loss'][:n]) / np.abs(base['loss'][:n])):.1e}"
        rss = peak_rss_gb(a.log_dir, d['label'])
        print(f"{str(arm) + ' ' + d['name']:<10}{len(st):>7}{first:>11.1f}{steady:>13.3f}{ratio:>8.2f}x"
              f"{proj:>14.1f}{(f'{rss:.1f}' if rss else '-'):>8}{dl:>18}")
    print('\nsteady = median step time over the second half of the iterations after the first pass '
          '(the in-memory caches need a few passes to fill).')


if __name__ == '__main__':
    main()
