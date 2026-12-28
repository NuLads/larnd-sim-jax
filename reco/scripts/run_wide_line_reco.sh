#!/bin/bash
# Multiple-scattering test inputs on the 8,647 A11 tracks, all from B14 (line, 0.2 cm shift):
#     B26  B14 + per-segment Highland width ms_width     (reco/scripts/make_wide_line.py --mode width)
#     B27  B14 + one random Highland scatter per track   (reco/scripts/make_wide_line.py --mode scatter)
#     B28  B14 line bent through its hits, Highland prior (reco/line/reco.py --line_mode spline)
# Three CPU jobs:
#     bash reco/scripts/run_wide_line_reco.sh
set -euo pipefail
cd "$(dirname "$0")/../.."
D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
HITS=${D}larndsim_jax_lbl_trklen2cm_containment2cm_costheta0.966.h5
TRUTH=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
A11=${D}edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5
B14=${D}reco_line_d02_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
ACCOUNT="${ACCOUNT:-neutrino:dune-ml}"
mkdir -p logs/reco
sub() {   # sub <name> <output> <python args>
    local name=$1 out=$2 args=$3 job
    if [ -e "$out" ]; then echo "exists, not overwritten: $out" >&2; return; fi
    job=$(sbatch --parsable --account="$ACCOUNT" --partition=milano --job-name="ms_${name}" \
          --output="logs/reco/ms_${name}-%j.out" --ntasks=1 --cpus-per-task=4 --mem=32G --time=4:00:00 \
          --wrap "apptainer exec -B /sdf ${SIF_FILE} /bin/bash -c 'export PYTHONPATH=$PWD:\$PYTHONPATH; python3 -u -m ${args} --output ${out}'")
    echo "${name}: job ${job} -> $(basename "$out")"
}
sub width   ${D}reco_line_d02_mswidth_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5   "reco.scripts.make_wide_line --reco ${B14} --mode width --truth ${A11}"
sub scatter ${D}reco_line_d02_msscatter_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5 "reco.scripts.make_wide_line --reco ${B14} --mode scatter"
sub spline  ${D}reco_line_spline_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5        "reco.line.reco --input ${HITS} --truth_h5 ${TRUTH} --events_from ${A11} --hits latest --line_mode spline --drift_adjust all"
