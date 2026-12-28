#!/bin/bash
# Truth straight-line samples on the 8,647 A11 tracks (fit configs A11-B24, A11-B25),
# built from the truth segments with no hits (reco/scripts/make_truth_line.py):
#     B24  chord from the true start to the true stop
#     B25  line fitted through the true segment centres, true ends projected on it
# Two CPU jobs:
#     bash reco/scripts/run_truth_line_reco.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
TRUTH=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
mkdir -p logs/reco
for mode in chord fit; do
    OUT=${D}truth_line_${mode}_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
    if [ -e "$OUT" ]; then echo "exists, not overwritten: $OUT" >&2; continue; fi
    job=$(sbatch --parsable --account="$ACCOUNT" --partition=milano --job-name="tline_${mode}" \
          --output="logs/reco/truth_line_${mode}-%j.out" --ntasks=1 --cpus-per-task=2 --mem=16G --time=2:00:00 \
          --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:\$PYTHONPATH; python3 -u -m reco.scripts.make_truth_line --truth ${TRUTH} --mode ${mode} --output ${OUT}'")
    echo "truth_line_${mode}: job ${job} -> $(basename "$OUT")"
done
