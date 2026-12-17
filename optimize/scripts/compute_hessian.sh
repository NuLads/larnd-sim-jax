#!/bin/bash
#
# compute_hessian.sh — compute the Hessian of the loss at a user-specified
# parameter point (typically the MAP from a chain-fit). Writes
# fit_result/hess/history_batch{N}_<label>.pkl with keys:
#   'hessian': list of per-batch Hessians, flattened in Params-pytree order
#   'gradient': list of per-batch gradients, same flattening
#   'losses_iter': per-batch loss values
#   'config': the full argparse Namespace
#
# To decode a Hessian: it's `ravel_pytree(hess).tolist()` where hess has shape
# [n_param, n_param] in the order of --params (here: Ab, eField, kb, lifetime).
#
# Usage:
#   AB=0.80 KB=0.0486 EF=0.50 LT=2200 sbatch compute_hessian.sh
# Or edit the HESS_* defaults below.
#
# The post_target_simulation reused: the Hessian is reported at (AB, KB, EF, LT)
# with the target drawn by --seed (same mechanism as scan). To force a specific
# target, add `--set_target_vals` and `--shift_no_fit` for params not in --params.
#

#SBATCH --partition=ampere
#SBATCH --account=mli:cider-ml
#SBATCH --job-name=diffsim_hess
#SBATCH --output=logs/hess/hess-%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=48g
#SBATCH --gpus-per-node=a100:1
#SBATCH --exclude=sdfampere003
#SBATCH --requeue
#SBATCH --time=2:00:00
#SBATCH --array=0

# ---------- Point at which to compute the Hessian ----------
# Fill with the MAP from your fit's history_iter*.pkl (mean of last 500 iters).
HESS_AB="${AB:-0.80}"
HESS_KB="${KB:-0.0486}"
HESS_EF="${EF:-0.50}"
HESS_LT="${LT:-2200}"

# ---------- Target construction ----------
# "nominal" → draw target randomly per --seed over ranges.py (matches chain fit).
# "explicit" → pin target to (TGT_AB, TGT_KB, TGT_EF, TGT_LT) via --set_target_vals.
TARGET_MODE="${TARGET_MODE:-explicit}"
TGT_AB="${TGT_AB:-0.80}"
TGT_KB="${TGT_KB:-0.0486}"
TGT_EF="${TGT_EF:-0.50}"
TGT_LT="${TGT_LT:-2200}"
TARGET_SEED="${TARGET_SEED:-1}"

# ---------- CONFIG (locked to A2-B5-C2-D10, matches fit's loss) ----------
CONFIG="A2-B5-C2-D10"

BATCH_SIZE=200
MAX_NBATCH=20              # ~20 batches is plenty for a Hessian average
MAX_CLIP_NORM_VAL=1
DATA_SEED=1
SEED_STRATEGY=same
SAMPLING_STEP=0.01
N_NEIGH=4
MODE="lut"
SIGNAL_LENGTH=200
DEDX_DENSITY_MODE=flow
FLOW_EXPECTATION_MODE=sample

D10_INCLUDE_Q="true"
D10_SIGMA_Q="5.0"
D10_ALPHA_MODE="per_track"
D10_ALPHA_PRIOR="${D10_ALPHA_PRIOR:-0.10}"   # match whatever the fit used
D10_METRIC="marginal_llhd"

SLOPE_PENALTY_KIND="between_track"
SLOPE_PENALTY_SIGMA="3e-5"
SLOPE_PENALTY_WEIGHT="0.0"
SLOPE_PENALTY_DIAG="false"
SLOPE_PENALTY_TICK_MIN="200"

# ---------- Data files ----------
INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5
CHOP_FLAG="--no_chop"
USE_DENSITY_FLAG="--use_dedx_density"

# ---------- Label ----------
_AB_TAG="${HESS_AB/./p}"
_KB_TAG="${HESS_KB/./p}"
_LT_TAG="${HESS_LT/./p}"
_PRIOR_TAG="${D10_ALPHA_PRIOR/./p}"
LABEL="${CONFIG}_hess_${TARGET_MODE}_ls${_PRIOR_TAG}_Ab${_AB_TAG}_kb${_KB_TAG}_lt${_LT_TAG}_bt${BATCH_SIZE}nbt${MAX_NBATCH}_sd${TARGET_SEED}"

LOSS=dqdt_radial
LOSS_KW="{\"distance_metric\": \"${D10_METRIC}\", \"marginal_llhd_include_Q\": ${D10_INCLUDE_Q}, \"marginal_llhd_sigma_Q_ke\": ${D10_SIGMA_Q}, \"marginal_llhd_eps\": 1e-10, \"per_track_scale_mode\": \"${D10_ALPHA_MODE}\", \"per_track_scale_prior_log_sigma\": ${D10_ALPHA_PRIOR}, \"slope_penalty_weight\": ${SLOPE_PENALTY_WEIGHT}, \"slope_penalty_sigma\": ${SLOPE_PENALTY_SIGMA}, \"slope_penalty_diag\": ${SLOPE_PENALTY_DIAG}, \"slope_penalty_kind\": \"${SLOPE_PENALTY_KIND}\", \"slope_penalty_tick_min\": ${SLOPE_PENALTY_TICK_MIN}}"

# ---------- Target-pinning args (only if TARGET_MODE=explicit) ----------
TARGET_ARGS=""
if [ "$TARGET_MODE" = "explicit" ]; then
    # When fitting all 4, no shift_no_fit needed; set_target_vals must cover all fit params.
    TARGET_ARGS="--set_target_vals Ab ${TGT_AB} kb ${TGT_KB} eField ${TGT_EF} lifetime ${TGT_LT}"
fi

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif

mkdir -p fit_result/hess logs/hess

echo "==========================================================="
echo " Hessian calculation"
echo "   hostname      = $(hostname)"
echo "   point         = Ab=${HESS_AB}, kb=${HESS_KB}, eField=${HESS_EF}, lifetime=${HESS_LT}"
echo "   target mode   = ${TARGET_MODE}"
if [ "$TARGET_MODE" = "explicit" ]; then
    echo "   target        = Ab=${TGT_AB}, kb=${TGT_KB}, eField=${TGT_EF}, lifetime=${TGT_LT}"
fi
echo "   α prior σ     = ${D10_ALPHA_PRIOR}"
echo "   batches       = ${MAX_NBATCH} × ${BATCH_SIZE} tracks"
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
    --params Ab kb eField lifetime \
    --set_init_params Ab ${HESS_AB} kb ${HESS_KB} eField ${HESS_EF} lifetime ${HESS_LT} \
    ${TARGET_ARGS} \
    --input_file_sim ${INPUT_FILE_SIM} \
    --input_file_tgt ${INPUT_FILE_TGT} \
    --non_deterministic \
    --fit_type hess \
    --track_len_sel 2 \
    --max_abs_costheta_sel 0.966 \
    --min_abs_segz_sel 15. \
    --data_seed ${DATA_SEED} \
    --out_label ${LABEL} \
    --test_name hess \
    --seed ${TARGET_SEED} \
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
    --probabilistic_sim \
    --normalization_scheme sigmoid \
    --dedx_density_mode ${DEDX_DENSITY_MODE} \
    ${CHOP_FLAG} \
    ${USE_DENSITY_FLAG} \
    --flow_expectation_mode ${FLOW_EXPECTATION_MODE} \
"
