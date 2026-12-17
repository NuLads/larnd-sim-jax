#!/bin/bash
#
# scan_2d_lifetime_Ab_seed4.sh — same 2-D (lifetime, Ab) scan as
# scan_2d_lifetime_Ab.sh, but with the *target* pinned to seed 4's random
# draw (Ab_tgt = 0.877, lifetime_tgt = 2963) instead of nominal.
#
# Why: PreAdam still leaves a mean τ bias of ~−20 % across seeds while the
# nominal-target 2-D scan shows the loss minimum sitting essentially at
# truth. Hypothesis: for particular target draws (like seed 4's) the sampled
# loss surface actually has its minimum shifted off truth along the ΣQ
# valley — i.e., the residual bias is a per-batch mllhd estimator bias, not
# an optimizer failure. This scan measures the loss surface at seed 4's
# specific target to check.
#
# Differences from scan_2d_lifetime_Ab.sh:
#   * drops --scan_tgt_nom  (LikelihoodProfiler would otherwise force target
#     to nominal, ignoring --set_target_vals)
#   * adds --shift_no_fit Ab      (Ab now has a target even though not fit)
#   * adds --set_target_vals lifetime 2963 Ab 0.877
#   * label uses `_2DabS4_` marker so the report generator can distinguish
#     it from the nominal-target scan (add the marker to OUTER_AXIS_SPECS
#     before rendering)
#

#SBATCH --partition=ampere
##SBATCH --account=mli:nu-ml-dev
##SBATCH --account=mli:cider-ml
#SBATCH --account=neutrino:dune-ml
#SBATCH --job-name=diffsim_2d
#SBATCH --output=logs/scan/2d_lifetime_Ab_seed4-%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32g
#SBATCH --gpus-per-node=a100:1
#SBATCH --exclude=sdfampere003
#SBATCH --requeue
#SBATCH --time=4:00:00
#SBATCH --array=0-10

# ---------- 2-D grid definition ----------

# Ab outer axis — same 11-point grid as scan_2d_lifetime_Ab.sh, kept
# symmetric around nominal 0.80 so the seed-4 draw (0.877) sits at index 9
# and the neighbouring grid points bracket it well.
AB_GRID=(0.70 0.72 0.74 0.76 0.78 0.80 0.82 0.84 0.86 0.88 0.90)

# lifetime is scanned via example_run's scan machinery — 50 points along
# the range in param_list_A2-B5-C2-D10.yaml. Confirm that the yaml range
# spans the seed-4 target lifetime (2963 µs) before running.

TID=${SLURM_ARRAY_TASK_ID:-9}   # default = 0.88 (index 9) — closest to 0.877
if [ "$TID" -ge "${#AB_GRID[@]}" ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$TID exceeds grid size ${#AB_GRID[@]}"
    exit 1
fi
AB_VAL="${AB_GRID[$TID]}"

# ---------- Seed 4's target values (edit here if you want a different seed) ----------
# Re-drawn under the narrower lifetime range [200, 2500] (ranges.py).
# np.random.RandomState(4).uniform() over (Ab, eField, kb, lifetime) in order.
TGT_AB="0.877"
TGT_LIFETIME="1844"
TGT_SEED_TAG="s4"          # tag only — target is explicit, no random draw

# ---------- CONFIG (locked to A2-B5-C2-D10) ----------

CONFIG="A2-B5-C2-D10"
TARGET_SEED=$TID              # still distinct per Ab point (only affects sim noise draw)

BATCH_SIZE=200
MAX_NBATCH=50
ITERATIONS=50
MAX_CLIP_NORM_VAL=1
DATA_SEED=1
SEED_STRATEGY=same
SAMPLING_STEP=0.01
N_NEIGH=4
MODE="lut"
LR_SCHEDULER=warmup_exponential_decay_schedule
SIGNAL_LENGTH=200
DEDX_DENSITY_MODE=flow
FLOW_EXPECTATION_MODE=sample

D10_INCLUDE_Q="true"
D10_SIGMA_Q="5.0"
D10_ALPHA_MODE="per_track"
D10_ALPHA_PRIOR="0.02"
# D10_ALPHA_PRIOR="0.05"
# D10_ALPHA_PRIOR="0.2"
D10_METRIC="marginal_llhd"

# Slope penalty inert — same as scan_2d_lifetime_Ab.sh
SLOPE_PENALTY_KIND="between_track"
SLOPE_PENALTY_SIGMA_BT="3e-5"
SLOPE_PENALTY_SIGMA_PH="4e-5"
SLOPE_PENALTY_SIGMA_WT="1e-3"
case "$SLOPE_PENALTY_KIND" in
    within_track)  SLOPE_PENALTY_SIGMA="$SLOPE_PENALTY_SIGMA_WT";;
    between_track) SLOPE_PENALTY_SIGMA="$SLOPE_PENALTY_SIGMA_BT";;
    per_hit)       SLOPE_PENALTY_SIGMA="$SLOPE_PENALTY_SIGMA_PH";;
esac
SLOPE_PENALTY_WEIGHT="0.0"
SLOPE_PENALTY_DIAG="false"
SLOPE_PENALTY_TICK_MIN="200"

# ---------- A/B/C plumbing ----------

IFS='-' read -r CONF_A CONF_B CONF_C CONF_D <<< "$CONFIG"

INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
CHOP_FLAG="--no_chop"
DX_LABEL="stopp_dx0.01"

INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5
USE_DENSITY_FLAG="--use_dedx_density"
B_LABEL="reco_posdEdensity"

NORM=sigmoid
PARAMS=optimize/scripts/param_list_A2-B5-C2-D10.yaml

# ---------- D10 label + LOSS_KW ----------

if [ "$D10_INCLUDE_Q" = "true" ]; then _Q_TAG="tQ"; else _Q_TAG="t"; fi
_SQ_TAG="${D10_SIGMA_Q/./p}"
_PRIOR_TAG="${D10_ALPHA_PRIOR/./p}"
_AT_TAG="at_${D10_ALPHA_MODE}_ls${_PRIOR_TAG}"
_PRIOR_JSON="${D10_ALPHA_PRIOR}"

if [ "$D10_METRIC" = "marginal_llhd_prod" ]; then
    _METRIC_TAG="mllhdP"
else
    _METRIC_TAG="mllhd"
fi

_AB_TAG="${AB_VAL/./p}"

case "$SLOPE_PENALTY_KIND" in
    within_track)  _SP_K_TAG="wt";;
    between_track) _SP_K_TAG="bt";;
    per_hit)       _SP_K_TAG="ph";;
    *) echo "ERROR: unknown SLOPE_PENALTY_KIND=$SLOPE_PENALTY_KIND"; exit 3;;
esac
_SP_TAG=""
if awk -v w="$SLOPE_PENALTY_WEIGHT" 'BEGIN{exit !(w+0>0)}'; then
    _SP_W_TAG="${SLOPE_PENALTY_WEIGHT/./p}"
    _SP_S_TAG="${SLOPE_PENALTY_SIGMA/./p}"
    _SP_TAG="_sp${_SP_K_TAG}${_SP_W_TAG}sg${_SP_S_TAG}"
elif [ "$SLOPE_PENALTY_DIAG" = "true" ]; then
    _SP_TAG="_spD${_SP_K_TAG}"
elif [ "$SLOPE_PENALTY_KIND" != "within_track" ]; then
    _SP_TAG="_sp0${_SP_K_TAG}"
fi

PROB_FLAG="--probabilistic_sim"
D_LABEL="prob_${_METRIC_TAG}_${_Q_TAG}_sQ${_SQ_TAG}_${_AT_TAG}${_SP_TAG}_Ab${_AB_TAG}"
LOSS=dqdt_radial
LOSS_KW="{\"distance_metric\": \"${D10_METRIC}\", \"marginal_llhd_include_Q\": ${D10_INCLUDE_Q}, \"marginal_llhd_sigma_Q_ke\": ${D10_SIGMA_Q}, \"marginal_llhd_eps\": 1e-10, \"per_track_scale_mode\": \"${D10_ALPHA_MODE}\", \"per_track_scale_prior_log_sigma\": ${_PRIOR_JSON}, \"slope_penalty_weight\": ${SLOPE_PENALTY_WEIGHT}, \"slope_penalty_sigma\": ${SLOPE_PENALTY_SIGMA}, \"slope_penalty_diag\": ${SLOPE_PENALTY_DIAG}, \"slope_penalty_kind\": \"${SLOPE_PENALTY_KIND}\", \"slope_penalty_tick_min\": ${SLOPE_PENALTY_TICK_MIN}}"

# Marker `_2DabS4_` — distinct from `_2Dab_` (nominal target) so the report
# generator can route this through a seed-4-target renderer.
LABEL="${CONFIG}_2DabS4_${B_LABEL}_${D_LABEL}_bt${BATCH_SIZE}nbt${MAX_NBATCH}"

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif

echo "==========================================================="
echo " 2-D scan (lifetime × Ab)   —   target pinned to seed 4"
echo "   hostname          = $(hostname)"
echo "   nvidia-smi first line = $(nvidia-smi -L 2>&1 | head -1)"
echo "   CONFIG            = $CONFIG"
echo "   ARRAY_TASK_ID     = $TID  (of  ${#AB_GRID[@]})"
echo "   Ab_sim (init)     = $AB_VAL  (tag: $_AB_TAG)"
echo "   Ab_target         = $TGT_AB"
echo "   lifetime_target   = $TGT_LIFETIME"
echo "   lifetime axis     = 50 points along the range in $PARAMS"
echo "==========================================================="
echo "Label: $LABEL"

apptainer exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch ${SIF_FILE} /bin/bash -c "
if ! python3 -c 'import jax; assert any(d.platform==\"gpu\" for d in jax.devices()), \"no GPU\"' 2>/dev/null; then
    echo \"CUDA preflight FAILED on \$(hostname). Requesting requeue.\"
    exit 75
fi
export PYTHONPATH=$PWD:$PWD/src:${PYTHONPATH}; \
if ! python3 -c 'import larndsim' >/dev/null 2>&1; then \
    (flock -x 200; python3 -c 'import larndsim' >/dev/null 2>&1 || pip3 install .) 200> /tmp/pip_larndsim.lock; \
fi; \
python3 -m optimize.example_run \
    --data_sz -1 \
    --max_nbatch ${MAX_NBATCH} \
    --params lifetime \
    --shift_no_fit Ab \
    --set_init_params Ab ${AB_VAL} \
    --set_target_vals lifetime ${TGT_LIFETIME} Ab ${TGT_AB} \
    --input_file_sim ${INPUT_FILE_SIM} \
    --input_file_tgt ${INPUT_FILE_TGT} \
    --non_deterministic \
    --fit_type scan \
    --track_len_sel 2 \
    --max_abs_costheta_sel 0.966 \
    --min_abs_segz_sel 15. \
    --data_seed ${DATA_SEED} \
    --out_label ${LABEL} \
    --test_name scan \
    --seed ${TARGET_SEED} \
    --optimizer_fn Adam \
    --iterations ${ITERATIONS} \
    --max_batch_len ${BATCH_SIZE} \
    --track_z_bound 28 \
    --max_clip_norm_val ${MAX_CLIP_NORM_VAL} \
    --electron_sampling_resolution ${SAMPLING_STEP} \
    --number_pix_neighbors ${N_NEIGH} \
    --signal_length ${SIGNAL_LENGTH} \
    --mode ${MODE} \
    --lut_file src/larndsim/detector_properties/response_44_v2a_full_tick.npz \
    --loss_fn ${LOSS} \
    --loss_fn_kw '${LOSS_KW}' \
    --sim_seed_strategy ${SEED_STRATEGY} \
    --clip_from_range \
    --lr_scheduler ${LR_SCHEDULER} \
    --lr_kw '{\"decay_rate\" : 0.99, \"init_value\" : 0, \"warmup_steps\": 1000}' \
    --shuffle_bt \
    --normalization_scheme ${NORM} \
    --dedx_density_mode ${DEDX_DENSITY_MODE} \
    ${PROB_FLAG} \
    ${CHOP_FLAG} \
    ${USE_DENSITY_FLAG} \
    --print_input \
    --flow_expectation_mode ${FLOW_EXPECTATION_MODE} \
"
