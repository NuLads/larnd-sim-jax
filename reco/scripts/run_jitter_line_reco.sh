#!/bin/bash
# B31: the B14 line reco moved sideways by a random offset uniform over one pixel pitch
# (reco/scripts/make_jitter_line.py), on the 8,647 A11 tracks. One CPU job; then build the A13 copies
# with optimize/scripts/make_axiscut_inputs.py.
#     bash reco/scripts/run_jitter_line_reco.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
SUF=_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
IN=${D}reco_line_d02${SUF}
OUT=${D}reco_line_d02_jit${SUF}
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
mkdir -p logs/reco
if [ -e "$OUT" ]; then echo "exists, not overwritten: $OUT" >&2; exit 0; fi
job=$(sbatch --parsable --account="$ACCOUNT" --partition=milano --job-name="jit_line" \
      --output="logs/reco/jitter_line-%j.out" --ntasks=1 --cpus-per-task=2 --mem=16G --time=1:00:00 \
      --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:\$PYTHONPATH; python3 -u -m reco.scripts.make_jitter_line --input ${IN} --output ${OUT} --width 1 --seed 1'")
echo "jitter_line: job ${job} -> $(basename "$OUT")"
