#!/bin/bash
#
# submit_piecewise.sh — run the piecewise-linear-break reco on a hit-level
# larndsim HDF5 and produce a segmented output in the same format as the
# existing straight-line reco (which the fit's data loader already reads).
#
# Submit:
#   sbatch reco/scripts/submit_piecewise.sh
# Override input/output:
#   RECO_INPUT=/path/to/input.h5 RECO_OUTPUT=/path/to/output.h5 \
#     sbatch reco/scripts/submit_piecewise.sh
#
#SBATCH --partition=ampere
#SBATCH --account=mli:cider-ml
#SBATCH --job-name=reco_pwl
#SBATCH --output=logs/reco/pwl-%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16g
#SBATCH --time=6:00:00

RECO_INPUT="${RECO_INPUT:-/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-larndsim_jax_lbl_trklen2cm_containment2cm_costheta0.966.h5}"
RECO_OUTPUT="${RECO_OUTPUT:-/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_piecewise_seg_step_0.01cm_range_0.05cm.h5}"
# Truth file used to orient the polyline (stopping end = min-range truth seg).
# Avoids the ~17.7% stopping-end flip rate of the Q-based end heuristic.
TRUTH_H5="${TRUTH_H5:-/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5}"
LIMIT="${LIMIT:-}"              # for a smoke test: LIMIT=50 sbatch ...
DBSCAN_EPS="${DBSCAN_EPS:-1.5}"   # pixel pitch is ~0.44 cm; 1.5 cm keeps the Bragg body intact
DBSCAN_MIN_SAMPLES="${DBSCAN_MIN_SAMPLES:-10}"
# Minimum hits per sub-segment of the two-line fit. The driver skips tracks
# with fewer than 2*MIN_HITS_PER_SEGMENT + 1 unique pixels after dedup.
# min=5 (default) → drops tracks < ~5 cm; min=3 → recovers tracks ≥ ~3 cm.
MIN_HITS_PER_SEGMENT="${MIN_HITS_PER_SEGMENT:-5}"

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
mkdir -p logs/reco "$(dirname "$RECO_OUTPUT")"

echo "==========================================================="
echo " Piecewise-linear-break reco"
echo "   input   = $RECO_INPUT"
echo "   output  = $RECO_OUTPUT"
echo "   truth   = ${TRUTH_H5:-<none>}"
echo "   limit   = ${LIMIT:-all}"
echo "   hostname= $(hostname)"
echo "==========================================================="

apptainer exec -B /sdf,/fs,/sdf/scratch,/lscratch ${SIF_FILE} /bin/bash -c "
export PYTHONPATH=$PWD:$PWD/src:${PYTHONPATH}; \
python3 -m reco.piecewise.reco \
    --input '${RECO_INPUT}' \
    --output '${RECO_OUTPUT}' \
    --dbscan_eps ${DBSCAN_EPS} \
    --dbscan_min_samples ${DBSCAN_MIN_SAMPLES} \
    --min_hits_per_segment ${MIN_HITS_PER_SEGMENT} \
    ${TRUTH_H5:+--truth_h5 '${TRUTH_H5}'} \
    ${LIMIT:+--limit ${LIMIT}}
"
