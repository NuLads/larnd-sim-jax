#!/bin/bash
#
# scan_2d_lifetime_Ab_tgt1500.sh — 2-D (lifetime × Ab) scan with the target
# pinned to (Ab_nom = 0.80, lifetime = 1500 µs).
#
# Why: after shrinking ranges['lifetime'] to [200, 2500], the previous seed-4
# target (τ=2963) is out of range. For the α-prior re-scan, we want a target
# that is (a) at nominal Ab, (b) at a lifetime off nominal within the new
# range so the (Ab, τ) ΣQ valley is probed. τ=1500 sits ~30% below nominal
# (2200) — matches the kind of excursion seeds 1–3 see.
#
# Usage: launch one array per D10_ALPHA_PRIOR to sweep σ at this fixed target.
#   D10_ALPHA_PRIOR=0.05 sbatch scan_2d_lifetime_Ab_tgt1500.sh
#   D10_ALPHA_PRIOR=0.10 sbatch scan_2d_lifetime_Ab_tgt1500.sh
#   D10_ALPHA_PRIOR=0.20 sbatch scan_2d_lifetime_Ab_tgt1500.sh
# (The variable below is used if D10_ALPHA_PRIOR is not set in the env.)
#
# Label marker: `_2DabN1500_`. Register this in
#   optimize/analysis_scripts/make_run_report.py :: OUTER_AXIS_SPECS
# as e.g.
#   "2DabN1500": dict(name="Ab", unit="", regex=AB_RE, truth=0.80)
#

#SBATCH --partition=ampere
##SBATCH --account=mli:nu-ml-dev
#SBATCH --account=mli:cider-ml
##SBATCH --account=neutrino:dune-ml
#SBATCH --job-name=diffsim_2d
#SBATCH --output=logs/scan/2d_lifetime_Ab_tgt1500-%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32g
#SBATCH --gpus-per-node=a100:1
#SBATCH --exclude=sdfampere003
#SBATCH --requeue
#SBATCH --time=4:00:00
#SBATCH --array=0-10

# ---------- 2-D grid definition ----------

# Ab outer axis — 11 points centred on nominal 0.80. Same grid as the other
# 2-D scans so results stack directly against prior σ-sweep columns.
AB_GRID=(0.70 0.72 0.74 0.76 0.78 0.80 0.82 0.84 0.86 0.88 0.90)

# lifetime axis is scanned via example_run's scan machinery — 50 points along
# [ranges['lifetime']['down'], ['up']] = [200, 2500] with step ~47 µs.
# Target τ=1500 sits at ~index 28 of 50; well-resolved.

TID=${SLURM_ARRAY_TASK_ID:-5}   # default = Ab = 0.80 (index 5, nominal)
if [ "$TID" -ge "${#AB_GRID[@]}" ]; then
    echo "ERROR: SLURM_ARRAY_TASK_ID=$TID exceeds grid size ${#AB_GRID[@]}"
    exit 1
fi
AB_VAL="${AB_GRID[$TID]}"

# ---------- Target values (nominal Ab, off-nominal τ) ----------
TGT_AB="0.80"
TGT_LIFETIME="1500"

# ---------- CONFIG (locked to A2-B5-C2-D10) ----------

CONFIG="A2-B5-C2-D10"
TARGET_SEED=$TID              # distinct per Ab point (only affects sim noise)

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
# α σ — override from the environment to sweep:
#   D10_ALPHA_PRIOR=0.05 sbatch …
# Default = 0.10 (fit production value).
D10_ALPHA_PRIOR="${D10_ALPHA_PRIOR:-0.20}"
D10_METRIC="marginal_llhd"

# Slope penalty inert (matches fit).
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

# Marker `_2DabN1500_` — nominal-Ab, τ=1500 target. Register in
# make_run_report.py :: OUTER_AXIS_SPECS to render as a 2-D scan.
LABEL="${CONFIG}_2DabN1500_${B_LABEL}_${D_LABEL}_bt${BATCH_SIZE}nbt${MAX_NBATCH}"

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif

echo "==========================================================="
echo " 2-D scan (lifetime × Ab)   —   target: Ab=0.80, τ=1500 µs"
echo "   hostname          = $(hostname)"
echo "   nvidia-smi first line = $(nvidia-smi -L 2>&1 | head -1)"
echo "   CONFIG            = $CONFIG"
echo "   ARRAY_TASK_ID     = $TID  (of  ${#AB_GRID[@]})"
echo "   Ab_sim (init)     = $AB_VAL  (tag: $_AB_TAG)"
echo "   Ab_target         = $TGT_AB"
echo "   lifetime_target   = $TGT_LIFETIME"
echo "   D10_ALPHA_PRIOR   = $D10_ALPHA_PRIOR"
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
