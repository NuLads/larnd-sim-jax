#!/bin/bash
# Straight-line reco with the anode-side end correction (reco/line, --anode_end_calib),
# on the 8,647 A11 events (no cathode tracks). The production line (B8) keeps the latest
# hit of each pixel, which cuts the anode-side end of tracks steep in drift; the correction
# extends that end by a drift distance calibrated per |cos(angle to drift)| on MC truth
# (reco/line/anode_end_calib.csv, made from the even event ids by
# reco/line/calibrate_anode_end.py). Output feeds the A11-B13 fit config.
# Run from the repo root on S3DF:
#     bash reco/scripts/run_line_anodecal_reco.sh
set -euo pipefail
cd "$(git rev-parse --show-toplevel)"
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
HITS=${D}larndsim_jax_lbl_trklen2cm_containment2cm_costheta0.966.h5
TRUTH=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
EVENTS=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5
OUT=${D}reco_line_anodecal_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
[ ! -e "$OUT" ] || { echo "$OUT exists; remove it first"; exit 1; }
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
mkdir -p logs/reco
SHA=$(git rev-parse --short HEAD)
job=$(sbatch --parsable --account="$ACCOUNT" --partition=ampere --job-name=reco_line_acal \
      --output=logs/reco/line_acal-%j.out --ntasks=1 --cpus-per-task=4 --mem-per-cpu=16g --time=2:00:00 \
      --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:$PWD/src; python3 -m reco.line.reco --input ${HITS} --output ${OUT} --hits latest --truth_h5 ${TRUTH} --events_from ${EVENTS} --anode_end_calib reco/line/anode_end_calib.csv'")
echo "commit $SHA: line reco with anode-end correction, job $job -> $OUT"
