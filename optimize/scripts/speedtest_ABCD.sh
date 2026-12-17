#!/bin/bash
# A/B timing test of the speed flags ported from dedx_soft_barrier (see the headers of optimize/example_run.py and
# src/larndsim/sim_jax.py). One array task per arm, same config / data / seed, short run; then
#     python3 optimize/analysis_scripts/read_speedtest.py
# Submit from the repository root (start_fit_ABCD.sh uses relative paths):
#     mkdir -p logs/speedtest && sbatch optimize/scripts/speedtest_ABCD.sh
#
# Arms (cumulative):
#   0 base    : no flag (= the loss_dQdx code path)
#   1 pcache  : + on-disk JAX compilation cache (per job)
#   2 bucket  : + static-size unique pixels, unrolled searchsorted (bitwise)
#   3 lru     : + JAX in-memory caches 32768 (and the shared MLIR context it switches on)
#   4 lru64k  : arm 3 with 65536 (the 500-batch production working set may not fit in 32768)
#
# Knobs (environment, optional): SPEED_ITERATIONS (default 600), SPEED_NBATCH (default 100), CONFIG.
# With the defaults each batch is visited 6 times, as in the soft_barrier benchmark; the in-memory caches only pay off
# from the second visit of a batch on, so keep SPEED_ITERATIONS >= 3 x SPEED_NBATCH.

#SBATCH --partition=ampere
#SBATCH --account=neutrino:dune-ml
#SBATCH --job-name=speedtest
#SBATCH --output=logs/speedtest/job-%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32g
#SBATCH --gpus-per-node=a100:1
#SBATCH --time=12:00:00
#SBATCH --array=0-4

ARM=${SLURM_ARRAY_TASK_ID:-0}
export ITERATIONS_OVERRIDE=${SPEED_ITERATIONS:-600}
export MAX_NBATCH_OVERRIDE=${SPEED_NBATCH:-100}
export TARGET_SEED_OVERRIDE=1
export TEST_NAME_OVERRIDE=fit_speedtest
# start_fit_ABCD.sh now defaults to the base tree's CONFIG (A8-B6-C2-D10); keep the speed benchmark on A2-B5.
export CONFIG=${CONFIG:-A2-B5-C2-D10}

# start from a clean flag set so that nothing inherited from the submitting shell leaks into an arm
for v in $(env | grep -o '^LARND_[A-Z0-9_]*'); do unset "$v"; done

case "$ARM" in
    0) NAME=base;;
    1) NAME=pcache
       export LARND_JAX_PERSISTENT_CACHE=job;;
    2) NAME=bucket
       export LARND_JAX_PERSISTENT_CACHE=job LARND_UNIQUE_BUCKET=1 LARND_SEARCH_UNROLLED=1;;
    3) NAME=lru
       export LARND_JAX_PERSISTENT_CACHE=job LARND_UNIQUE_BUCKET=1 LARND_SEARCH_UNROLLED=1 LARND_JAX_LRU=32768;;
    4) NAME=lru64k
       export LARND_JAX_PERSISTENT_CACHE=job LARND_UNIQUE_BUCKET=1 LARND_SEARCH_UNROLLED=1 LARND_JAX_LRU=65536;;
    *) echo "unknown arm $ARM"; exit 2;;
esac
# kept to 4 characters: the production label is already 219 characters and history_iter<N>_<label>.pkl must stay
# under the 255-character filename limit
export LABEL_SUFFIX="_SP${ARM}"

echo "speedtest arm $ARM ($NAME) on $(hostname), $(nvidia-smi --query-gpu=name --format=csv,noheader 2>/dev/null)"
# GNU time reports the peak host RSS ("Maximum resident set size"), which the large LRU arms trade for speed
if /usr/bin/time -v true >/dev/null 2>&1; then TIMER="/usr/bin/time -v"; else TIMER=""; fi
$TIMER bash optimize/scripts/start_fit_ABCD.sh 2>&1
