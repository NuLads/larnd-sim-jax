#!/bin/bash
# Hybrid line samples on the 8,647 A11 tracks (fit configs A11-B29, A11-B30): the truth fitted line
# (B25) moved by part of the B14 - B25 offset perpendicular to the line (reco/scripts/make_hybrid_line.py):
#     B29  sideways  (y, z) part: drift coordinate true
#     B30  drift     x part: pixel-plane position true
# Needs the B25 and B14 samples. Two CPU jobs:
#     bash reco/scripts/run_hybrid_line_reco.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
SUF=_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
BASE=${D}truth_line_fit${SUF}
DONOR=${D}reco_line_d02${SUF}
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
mkdir -p logs/reco
for mode in sideways drift; do
    OUT=${D}hybrid_line_${mode}${SUF}
    if [ -e "$OUT" ]; then echo "exists, not overwritten: $OUT" >&2; continue; fi
    job=$(sbatch --parsable --account="$ACCOUNT" --partition=milano --job-name="hline_${mode}" \
          --output="logs/reco/hybrid_line_${mode}-%j.out" --ntasks=1 --cpus-per-task=2 --mem=16G --time=2:00:00 \
          --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:\$PYTHONPATH; python3 -u -m reco.scripts.make_hybrid_line --base ${BASE} --donor ${DONOR} --mode ${mode} --output ${OUT}'")
    echo "hybrid_line_${mode}: job ${job} -> $(basename "$OUT")"
done
