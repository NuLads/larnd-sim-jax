#!/bin/bash
#
# compute_hessian_array.sh — array job that reads one row from a per-seed
# (MAP, target) table and computes the Hessian at that MAP, with the target
# pinned to the seed's truth. Writes to fit_result/hess/.
#
# Prepare the table once with:
#   apptainer exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
#       /sdf/group/neutrino/pgranger/larnd-sim-jax.sif \
#       python3 optimize/scripts/make_hessian_table.py \
#           --glob 'fit_result/fit_noise/history_iter*_<LABEL_STEM>_tgtsd*.pkl' \
#           --last-n 500 \
#           --out optimize/scripts/hessian_table.tsv
#
# Launch:
#   N=$(( $(wc -l < optimize/scripts/hessian_table.tsv) - 1 ))
#   sbatch --array=0-$(($N-1)) optimize/scripts/compute_hessian_array.sh
#
# Override the table path via env var:
#   HESS_TABLE=optimize/scripts/my_table.tsv sbatch --array=0-4 compute_hessian_array.sh
#
# Hessian output pickle: fit_result/hess/history_batch{nbt-1}_<LABEL>.pkl.
# Keys: 'hessian' (list of per-batch flattened H), 'gradient', 'losses_iter', 'config'.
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
#SBATCH --time=10:00:00

# ---------- Load row from table ----------
HESS_TABLE="${HESS_TABLE:-optimize/scripts/hessian_table.tsv}"
if [ ! -f "$HESS_TABLE" ]; then
    echo "ERROR: table not found: $HESS_TABLE"
    exit 2
fi
# Row 0 of SLURM array → line 2 of the file (line 1 is the header).
LINE_NO=$((SLURM_ARRAY_TASK_ID + 2))
ROW=$(sed -n "${LINE_NO}p" "$HESS_TABLE")
if [ -z "$ROW" ]; then
    echo "ERROR: no row at line $LINE_NO in $HESS_TABLE"
    exit 3
fi
IFS=$'\t' read -r SEED_ID AB_FIT KB_FIT EF_FIT LT_FIT AB_TGT KB_TGT EF_TGT LT_TGT <<< "$ROW"

# ---------- CONFIG ----------
# Must match the fit's loss configuration. Override α prior via env if needed.
CONFIG="A2-B5-C2-D10"
BATCH_SIZE="${HESS_BATCH_SIZE:-50}"
MAX_NBATCH="${HESS_MAX_NBATCH:-500}"
DATA_SEED=1
SEED_STRATEGY=same
SAMPLING_STEP=0.01
N_NEIGH=4
MODE="lut"
SIGNAL_LENGTH=200
DEDX_DENSITY_MODE=flow
FLOW_EXPECTATION_MODE=sample
MAX_CLIP_NORM_VAL=1

D10_INCLUDE_Q="true"
D10_SIGMA_Q="${D10_SIGMA_Q:-5.0}"
D10_ALPHA_MODE="per_track"
D10_ALPHA_PRIOR="${D10_ALPHA_PRIOR:-0.10}"   # must match fit
D10_METRIC="marginal_llhd"

SLOPE_PENALTY_KIND="between_track"
SLOPE_PENALTY_SIGMA="3e-5"
SLOPE_PENALTY_WEIGHT="0.0"
SLOPE_PENALTY_DIAG="false"
SLOPE_PENALTY_TICK_MIN="200"

# ---------- Data ----------
INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5
CHOP_FLAG="--no_chop"
USE_DENSITY_FLAG="--use_dedx_density"

# ---------- Label (unique per row) ----------
_pt() { echo "${1}" | sed 's/\./p/; s/-/m/'; }
_PRIOR_TAG=$(_pt "${D10_ALPHA_PRIOR}")
_AB_TAG=$(_pt "${AB_FIT}")
_LT_TAG=$(_pt "${LT_FIT}")
LABEL="${CONFIG}_hess_sd${SEED_ID}_ls${_PRIOR_TAG}_Ab${_AB_TAG}_lt${_LT_TAG}_bt${BATCH_SIZE}nbt${MAX_NBATCH}"

LOSS=dqdt_radial
LOSS_KW="{\"distance_metric\": \"${D10_METRIC}\", \"marginal_llhd_include_Q\": ${D10_INCLUDE_Q}, \"marginal_llhd_sigma_Q_ke\": ${D10_SIGMA_Q}, \"marginal_llhd_eps\": 1e-10, \"per_track_scale_mode\": \"${D10_ALPHA_MODE}\", \"per_track_scale_prior_log_sigma\": ${D10_ALPHA_PRIOR}, \"slope_penalty_weight\": ${SLOPE_PENALTY_WEIGHT}, \"slope_penalty_sigma\": ${SLOPE_PENALTY_SIGMA}, \"slope_penalty_diag\": ${SLOPE_PENALTY_DIAG}, \"slope_penalty_kind\": \"${SLOPE_PENALTY_KIND}\", \"slope_penalty_tick_min\": ${SLOPE_PENALTY_TICK_MIN}}"

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
mkdir -p fit_result/hess logs/hess

echo "==========================================================="
echo " Hessian calculation — row ${SLURM_ARRAY_TASK_ID}"
echo "   hostname       = $(hostname)"
echo "   seed_id        = ${SEED_ID}"
echo "   MAP   (eval)   = Ab=${AB_FIT}  kb=${KB_FIT}  eField=${EF_FIT}  lt=${LT_FIT}"
echo "   target (data)  = Ab=${AB_TGT}  kb=${KB_TGT}  eField=${EF_TGT}  lt=${LT_TGT}"
echo "   α prior σ      = ${D10_ALPHA_PRIOR}"
echo "   batches        = ${MAX_NBATCH} × ${BATCH_SIZE} tracks"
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
    --set_init_params Ab ${AB_FIT} kb ${KB_FIT} eField ${EF_FIT} lifetime ${LT_FIT} \
    --set_target_vals Ab ${AB_TGT} kb ${KB_TGT} eField ${EF_TGT} lifetime ${LT_TGT} \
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
    --seed ${SEED_ID} \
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
