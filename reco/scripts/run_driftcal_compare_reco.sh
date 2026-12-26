#!/bin/bash
# Six reco inputs on the 8,647 A11 tracks for the no-fit reco-vs-truth comparison:
# line, piecewise and Kalman, each with the constant 0.2 cm drift shift
# (--drift_adjust all) and with the MC-calibrated latest-hit offset by |cos| and
# drift distance (--drift_adjust calib, reco/common/drift_shift_calib.csv from
# reco/common/calibrate_drift_shift.py on the even events). Same code for all
# six, truth-stop orientation, each reco's production DBSCAN settings (line 3.0,
# piecewise and Kalman 1.5). Fit configs A11-B14 … A11-B19. One CPU job each:
#     bash reco/scripts/run_driftcal_compare_reco.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
HITS=${D}larndsim_jax_lbl_trklen2cm_containment2cm_costheta0.966.h5
TRUTH=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
EVENTS=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5
CALIB=reco/common/drift_shift_calib.csv
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
mkdir -p logs/reco
[ -f "$CALIB" ] || { echo "missing $CALIB" >&2; exit 1; }
sub() {   # sub <name> <module> <drift mode> <extra args>
    local name=$1 mod=$2 mode=$3 extra=$4
    local out=${D}reco_${name}_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
    if [ -e "$out" ]; then echo "exists, not overwritten: $out" >&2; return; fi
    local calib_arg=""; [ "$mode" = "calib" ] && calib_arg="--drift_calib $CALIB"
    local job
    job=$(sbatch --parsable --account="$ACCOUNT" --partition=milano --job-name="reco_${name}" \
          --output="logs/reco/${name}-%j.out" --ntasks=1 --cpus-per-task=4 --mem=32G --time=8:00:00 \
          --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:\$PYTHONPATH; python3 -u -m ${mod} --input ${HITS} --output ${out} --truth_h5 ${TRUTH} --events_from ${EVENTS} --drift_adjust ${mode} ${calib_arg} ${extra}'")
    echo "${name}: job ${job} → $(basename "$out")"
}
sub line_d02      reco.line.reco      all   "--hits latest"
sub line_dcal     reco.line.reco      calib "--hits latest"
sub piecewise_d02 reco.piecewise.reco all   "--dbscan_eps 1.5 --dbscan_min_samples 10 --min_hits_per_segment 5"
sub piecewise_dcal reco.piecewise.reco calib "--dbscan_eps 1.5 --dbscan_min_samples 10 --min_hits_per_segment 5"
sub kalman_d02    reco.kalman.reco    all   "--meas_sigma_cm 0.3 --dbscan_eps 1.5 --dbscan_min_samples 10"
sub kalman_dcal   reco.kalman.reco    calib "--meas_sigma_cm 0.3 --dbscan_eps 1.5 --dbscan_min_samples 10"
