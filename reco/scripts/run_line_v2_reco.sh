#!/bin/bash
# v2 line reco on the 8,647 A11 tracks (fit config A11-B23): line and anode-side
# end from the latest hits calibrated by reco/common/drift_shift_calib.csv,
# cathode-side end from the raw end hit with the 0.2 cm timing shift
# (reco/line/reco.py --line_mode v2). Truth-stop orientation, production DBSCAN
# settings, same tracks as B14/B15. One CPU job:
#     bash reco/scripts/run_line_v2_reco.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
HITS=${D}larndsim_jax_lbl_trklen2cm_containment2cm_costheta0.966.h5
TRUTH=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
EVENTS=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5
CALIB=reco/common/drift_shift_calib.csv
OUT=${D}reco_line_v2_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
mkdir -p logs/reco
[ -f "$CALIB" ] || { echo "missing $CALIB" >&2; exit 1; }
if [ -e "$OUT" ]; then echo "exists, not overwritten: $OUT" >&2; exit 0; fi
job=$(sbatch --parsable --account="$ACCOUNT" --partition=milano --job-name=reco_line_v2 \
      --output="logs/reco/line_v2-%j.out" --ntasks=1 --cpus-per-task=4 --mem=32G --time=4:00:00 \
      --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:\$PYTHONPATH; python3 -u -m reco.line.reco --input ${HITS} --output ${OUT} --truth_h5 ${TRUTH} --events_from ${EVENTS} --hits latest --line_mode v2 --drift_calib ${CALIB}'")
echo "line_v2: job ${job} → $(basename "$OUT")"
