#!/bin/bash
# Rerun the piecewise and Kalman recos with the empirical drift shift applied
# to every vertex (--drift_adjust all; the Nov 3 files shifted only the two end
# vertices), with truth-based stopping-end orientation as before, then restrict
# both outputs to the 9,134 events of the A10 common-track target
# (optimize/scripts/make_common_driftfix_inputs.py). Fit configs: A10-B11
# (piecewise) and A10-B12 (Kalman). Run from the repo root on S3DF:
#     bash reco/scripts/run_driftfix_reco.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
mkdir -p logs/reco
SHA=$(git rev-parse --short HEAD)

pwl=$(RECO_OUTPUT=${D}reco_piecewise_driftall_seg_step_0.01cm_range_0.05cm.h5 \
      sbatch --parsable --export=ALL --account="$ACCOUNT" --job-name=reco_pwl_dfix reco/scripts/submit_piecewise.sh)
kal=$(RECO_OUTPUT=${D}reco_kalman_driftall_seg_step_0.01cm_range_0.05cm.h5 \
      sbatch --parsable --export=ALL --account="$ACCOUNT" --job-name=reco_kal_dfix reco/scripts/submit_kalman.sh)
com=$(sbatch --parsable --dependency=afterok:${pwl}:${kal} --account="$ACCOUNT" --partition=ampere \
      --job-name=reco_common_dfix --output=logs/reco/common_dfix-%j.out \
      --ntasks=1 --cpus-per-task=1 --mem-per-cpu=32g --time=1:00:00 \
      --wrap "apptainer exec -B /sdf ${SIF_FILE} python3 optimize/scripts/make_common_driftfix_inputs.py")
echo "commit $SHA: piecewise $pwl, kalman $kal, common-track files $com (after both)"
