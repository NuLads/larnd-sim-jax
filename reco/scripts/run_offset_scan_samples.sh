#!/bin/bash
# Samples for the sideways-offset loss scan (submit arm oscan): the truth fitted line B25 moved by
# λ × the (y, z) part of the B14 - B25 perpendicular offset (make_hybrid_line.py --scale),
# λ = -1, -0.5, 0.5, 1.5, 2 (λ = 0 is B25, λ = 1 is B29). Five CPU jobs:
#     bash reco/scripts/run_offset_scan_samples.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
SUF=_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
mkdir -p logs/reco
for lt in m1p0 m0p5 0p5 1p5 2p0; do
    sc=${lt/m/-}; sc=${sc/p/.}
    OUT=${D}hybrid_line_sideways_s${lt}${SUF}
    if [ -e "$OUT" ]; then echo "exists, not overwritten: $OUT" >&2; continue; fi
    job=$(sbatch --parsable --account="$ACCOUNT" --partition=milano --job-name="hsl_${lt}" \
          --output="logs/reco/hybrid_line_s${lt}-%j.out" --ntasks=1 --cpus-per-task=2 --mem=16G --time=2:00:00 \
          --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:\$PYTHONPATH; python3 -u -m reco.scripts.make_hybrid_line --base ${D}truth_line_fit${SUF} --donor ${D}reco_line_d02${SUF} --mode sideways --scale ${sc} --output ${OUT}'")
    echo "hybrid_line_sideways_s${lt} (scale ${sc}): job ${job}"
done
