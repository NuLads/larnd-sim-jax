#!/bin/bash
#
# submit_kalman.sh — run the Kalman-smoother reco on a hit-level larndsim
# HDF5 and produce a segmented output in the same format as the existing
# straight-line reco.
#
# Submit:
#   sbatch reco/scripts/submit_kalman.sh
# Override:
#   RECO_INPUT=…  RECO_OUTPUT=…  MEAS_SIGMA_CM=0.4  LIMIT=50 \
#     sbatch reco/scripts/submit_kalman.sh
#
#SBATCH --partition=ampere
#SBATCH --account=neutrino:cider-nu
#SBATCH --job-name=reco_kalman
#SBATCH --output=logs/reco/kalman-%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=4
#SBATCH --mem-per-cpu=16g
#SBATCH --time=8:00:00

RECO_INPUT="${RECO_INPUT:-/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-larndsim_jax_lbl_trklen2cm_containment2cm_costheta0.966.h5}"
RECO_OUTPUT="${RECO_OUTPUT:-/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_kalman_seg_step_0.01cm_range_0.05cm.h5}"
# Truth file used to orient the polyline (stopping end = min-range truth seg).
# Avoids the ~17.7% stopping-end flip rate of the Q-based end heuristic.
TRUTH_H5="${TRUTH_H5:-/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5}"
MEAS_SIGMA_CM="${MEAS_SIGMA_CM:-0.3}"
LIMIT="${LIMIT:-}"
DBSCAN_EPS="${DBSCAN_EPS:-1.5}"
DBSCAN_MIN_SAMPLES="${DBSCAN_MIN_SAMPLES:-10}"

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
mkdir -p logs/reco "$(dirname "$RECO_OUTPUT")"

echo "==========================================================="
echo " Kalman-smoother reco"
echo "   input           = $RECO_INPUT"
echo "   output          = $RECO_OUTPUT"
echo "   truth_h5        = ${TRUTH_H5:-<none>}"
echo "   limit           = ${LIMIT:-all}"
echo "   meas_sigma_cm   = $MEAS_SIGMA_CM"
echo "   hostname        = $(hostname)"
echo "==========================================================="

apptainer exec -B /sdf,/fs,/sdf/scratch,/lscratch ${SIF_FILE} /bin/bash -c "
export PYTHONPATH=$PWD:$PWD/src:${PYTHONPATH}; \
python3 -m reco.kalman.reco \
    --input '${RECO_INPUT}' \
    --output '${RECO_OUTPUT}' \
    --meas_sigma_cm ${MEAS_SIGMA_CM} \
    --dbscan_eps ${DBSCAN_EPS} \
    --dbscan_min_samples ${DBSCAN_MIN_SAMPLES} \
    ${TRUTH_H5:+--truth_h5 '${TRUTH_H5}'} \
    ${LIMIT:+--limit ${LIMIT}}
"
