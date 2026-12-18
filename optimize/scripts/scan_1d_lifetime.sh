#!/bin/bash

#SBATCH --partition=ampere
#SBATCH --account=neutrino:dune-ml
#SBATCH --job-name=scan1d_lt
#SBATCH --output=logs/scan/job-%A_%a.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32g
#SBATCH --gpus-per-node=a100:1
#SBATCH --time=12:00:00
#SBATCH --array=1,5

# 1-D lifetime likelihood scan at the fit's own targets, with the full
# dataset (all 406 batches of 200 tracks), to measure the loss-level τ bias
# directly: is the minimum of L(τ) at 1/τ_true, or offset by ~4e-5 /µs like
# the A2-B5-C2-D10 PreAdam fits?
#
#   - Only lifetime moves. Ab, kb, eField are pinned to the seed's target
#     ("truth") in BOTH sim and target (--set_init_params + --scan_init_in_target).
#   - Grid is uniform in 1/τ, centred on 1/τ_true: ±SCAN_INV_HALFWIDTH, NSTEPS points.
#   - Loss settings are identical to start_fit_ABCD.sh (D10 sweep_best preset,
#     σ_Q 5 ke, per-track α prior 0.10, tgtflow closure, sim seed "different").
#   - Array index = target seed; truth values are those drawn by the fits
#     (read from the _basesync pickles).
#
# Output: fit_result/scan/history_lifetime_batch405_<LABEL>.pkl, holding
# losses_iter / lifetime_iter / lifetime_grad for every (batch, grid point).

export LARND_JAX_PERSISTENT_CACHE=job
export LARND_UNIQUE_BUCKET=1
export LARND_SEARCH_UNROLLED=1
export LARND_JAX_LRU=65536

SEED=${SLURM_ARRAY_TASK_ID:-1}
NSTEPS=${NSTEPS:-25}
SCAN_INV_HALFWIDTH=${SCAN_INV_HALFWIDTH:-1.2e-4}
BATCH_SIZE=200
MAX_NBATCH=5000
RUN_TAG=${RUN_TAG:-}

# Targets drawn by start_fit_ABCD.sh (A2-B5-C2-D10, tgtsd1..5).
case "$SEED" in
    1) AB=0.7800114374817345; KB=0.0490699771789552;  EF=0.4917022004702574;  LT=1856.7463349169636;;
    2) AB=0.834966247787871;  KB=0.05305967177854831; EF=0.4935994902142004;  LT=259.6303332041501;;
    3) AB=0.8090904738912944; KB=0.055324828155929894; EF=0.5050797902574575; LT=1828.739992021641;;
    4) AB=0.8772684359964884; KB=0.06144447981023095; EF=0.5467029839013677;  LT=1458.6341731041614;;
    5) AB=0.8006719155339427; KB=0.06755832723813765; EF=0.47219931710897395; LT=2202.6843042079654;;
    *) echo "ERROR: no truth values for seed $SEED"; exit 3;;
esac

INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5

D10_SIGMA_Q="${D10_SIGMA_Q_OVERRIDE:-5.0}"
D10_ALPHA_MODE="${D10_ALPHA_MODE_OVERRIDE:-per_track}"
D10_ALPHA_PRIOR="${D10_ALPHA_PRIOR_OVERRIDE:-0.10}"
D10_METRIC="${D10_METRIC_OVERRIDE:-marginal_llhd}"
SLOPE_PENALTY_WEIGHT="${SLOPE_PENALTY_WEIGHT_OVERRIDE:-0.0}"
LOSS_KW="{\"distance_metric\": \"${D10_METRIC}\", \"marginal_llhd_include_Q\": true, \"marginal_llhd_sigma_Q_ke\": ${D10_SIGMA_Q}, \"marginal_llhd_eps\": 1e-10, \"per_track_scale_mode\": \"${D10_ALPHA_MODE}\", \"per_track_scale_prior_log_sigma\": ${D10_ALPHA_PRIOR}, \"slope_penalty_weight\": ${SLOPE_PENALTY_WEIGHT}, \"slope_penalty_sigma\": 3e-5, \"slope_penalty_diag\": false, \"slope_penalty_kind\": \"between_track\", \"slope_penalty_tick_min\": 200}"

export TGT_USE_DEDX_DENSITY=1
export TGT_DEDX_DENSITY_MODE=flow

LABEL="A2-B5-C2-D10_scan1d_lt_inv${SCAN_INV_HALFWIDTH}_n${NSTEPS}_truthfix_${D10_METRIC}_sQ${D10_SIGMA_Q/./p}_${D10_ALPHA_MODE}_ls${D10_ALPHA_PRIOR/./p}_sp${SLOPE_PENALTY_WEIGHT/./p}_tgtflow_bt${BATCH_SIZE}_nbt${MAX_NBATCH}_tgtsd${SEED}${RUN_TAG}"

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif
mkdir -p fit_result/scan logs/scan

echo "Seed ${SEED}: Ab=${AB} kb=${KB} eField=${EF} lifetime=${LT}"
echo "Grid: 1/τ_true ± ${SCAN_INV_HALFWIDTH}, ${NSTEPS} points"
echo "Label: ${LABEL}"
echo "Loss kw: ${LOSS_KW}"
echo "Speed flags: $(env | grep '^LARND_' | sort | tr '\n' ' ')"

apptainer exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
    --env TGT_USE_DEDX_DENSITY=${TGT_USE_DEDX_DENSITY} \
    --env TGT_DEDX_DENSITY_MODE=${TGT_DEDX_DENSITY_MODE} \
    ${SIF_FILE} /bin/bash -c "
pip3 install .; \
python3 -m optimize.example_run \
    --data_sz -1 \
    --max_nbatch ${MAX_NBATCH} \
    --params lifetime \
    --set_target_vals lifetime ${LT} \
    --set_init_params Ab ${AB} kb ${KB} eField ${EF} \
    --scan_init_in_target \
    --scan_inv_halfwidth ${SCAN_INV_HALFWIDTH} \
    --input_file_sim ${INPUT_FILE_SIM} \
    --input_file_tgt ${INPUT_FILE_TGT} \
    --non_deterministic \
    --fit_type scan \
    --track_len_sel 2 \
    --max_abs_costheta_sel 0.966 \
    --min_abs_segz_sel 15. \
    --data_seed 1 \
    --out_label ${LABEL} \
    --test_name scan \
    --seed ${SEED} \
    --iterations ${NSTEPS} \
    --max_batch_len ${BATCH_SIZE} \
    --track_z_bound 28 \
    --electron_sampling_resolution 0.01 \
    --number_pix_neighbors 4 \
    --signal_length 200 \
    --mode lut \
    --lut_file src/larndsim/detector_properties/response_44_v2a_full_tick.npz \
    --loss_fn dqdt_radial \
    --loss_fn_kw '${LOSS_KW}' \
    --sim_seed_strategy different \
    --shuffle_bt \
    --normalization_scheme sigmoid \
    --dedx_density_mode flow \
    --probabilistic_sim \
    --no_chop \
    --use_dedx_density \
    --print_input
"
