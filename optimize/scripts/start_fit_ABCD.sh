#!/bin/bash

#SBATCH --partition=ampere

##SBATCH --account=mli:nu-ml-dev
##SBATCH --account=mli:cider-ml
#SBATCH --account=neutrino:dune-ml
##SBATCH --account=neutrino:cider-nu
##SBATCH --account=neutrino:ml-dev

#SBATCH --job-name=diffsim
#SBATCH --output=logs/fit_noise/job-%j.out
#SBATCH --ntasks=1
#SBATCH --cpus-per-task=2
#SBATCH --mem-per-cpu=32g
#SBATCH --gpus-per-node=a100:1
#SBATCH --time=24:00:00
#SBATCH --array=1,2,3,4,5
# Default submission = arm-0 (no LARND_* speed flags). The guard below checks
# whether LABEL_SUFFIX is set; setting it here via --export forces arm-0 and
# tags the output pickles with "_arm0" so they don't collide with arm-4 pkls.
#
# To submit arm-4 (full speedups) instead, override on the CLI:
#     sbatch --export=ALL optimize/scripts/start_fit_ABCD.sh
# (CLI --export replaces the directive below; without LABEL_SUFFIX in the env,
# the guard falls through and exports all four LARND_* flags.)
#SBATCH --export=ALL,LABEL_SUFFIX=_arm0

if [ -z "${LABEL_SUFFIX+x}" ]; then
    export LARND_JAX_PERSISTENT_CACHE=job
    export LARND_UNIQUE_BUCKET=1
    export LARND_SEARCH_UNROLLED=1
    export LARND_JAX_LRU=65536
fi

# --- CONFIGURATION SELECTION ---
# Example format: A1-B1-C1-D1
# Change this variable or pass it as an argument
CONFIG="${CONFIG:-A8-B6-C2-D10}"

if [ -z "$SLURM_ARRAY_TASK_ID" ]; then
    SLURM_ARRAY_TASK_ID=1
fi

# Optional overrides (used by optimize/scripts/speedtest_ABCD.sh; unset = the production values below).
TARGET_SEED=${TARGET_SEED_OVERRIDE:-$SLURM_ARRAY_TASK_ID}
BATCH_SIZE=200
MAX_NBATCH=${MAX_NBATCH_OVERRIDE:-5000}
ITERATIONS=${ITERATIONS_OVERRIDE:-10000}
# Seeds not in the label (put them in RUN_TAG): SHUFFLE_SEED_OVERRIDE = batch order within each
# epoch (default 42, as in every earlier fit); TGT_NOISE_SEED_OVERRIDE = noise realization of the
# simulated target (default 0, as in every earlier fit; others are cached as batch<i>_tns<k>_target.npz).
SHUFFLE_SEED=${SHUFFLE_SEED_OVERRIDE:-42}
TGT_NOISE_SEED=${TGT_NOISE_SEED_OVERRIDE:-0}
TEST_NAME=${TEST_NAME_OVERRIDE:-fit_noise}
LABEL_SUFFIX=${LABEL_SUFFIX:-}
# RUN_TAG: free-form tag appended to the output label to keep test campaigns apart
# (unlike LABEL_SUFFIX, setting it does not switch the LARND_* speed flags off).
RUN_TAG=${RUN_TAG:-}
MAX_CLIP_NORM_VAL=1
DATA_SEED=1
#LOSS=mse_adc 
SEED_STRATEGY=different 
SAMPLING_STEP=0.01 
N_NEIGH=4
MODE="lut"
LR_SCHEDULER=warmup_exponential_decay_schedule
# Default LR schedule (2026-12-19 bias/noise tests, _xlrd): linear warmup over
# 1000 it, flat at peak until 70 % of ITERATIONS, then per-iteration exponential
# decay to 1 % of peak at ITERATIONS. For 10k: flat to 7k, 0.10 at 8.5k, 0.01 at
# 10k. Cuts end-of-fit jitter ~40x vs the old per-epoch staircase (0.999 per
# 406-batch epoch, i.e. ~0.97 of peak after 15k).
# LR_KW_OVERRIDE: JSON for --lr_kw; old schedule =
#   '{"decay_rate" : 0.999, "init_value" : 0, "warmup_steps": 1000}'
LR_WARMUP=1000
_DECAY_START=$(( ITERATIONS * 7 / 10 ))
[ "$_DECAY_START" -lt "$LR_WARMUP" ] && _DECAY_START=$LR_WARMUP   # short runs (speedtest): never decay
_DECAY_STEPS=$(( ITERATIONS - _DECAY_START ))
[ "$_DECAY_STEPS" -lt 1 ] && _DECAY_STEPS=1
LR_KW_DEFAULT="{\"decay_rate\": 0.01, \"init_value\": 0, \"warmup_steps\": ${LR_WARMUP}, \"transition_steps\": ${_DECAY_STEPS}, \"transition_begin\": $(( _DECAY_START - LR_WARMUP )), \"staircase\": false}"
LR_KW="${LR_KW_OVERRIDE:-$LR_KW_DEFAULT}"
SIGNAL_LENGTH=200
DEDX_DENSITY_MODE=flow #flow #histogram
FLOW_EXPECTATION_MODE=sample

# --- LOGIC FOR COMBINATIONS ---

# Parse CONFIG (A, B, C, D)
IFS='-' read -r CONF_A CONF_B CONF_C CONF_D <<< "$CONFIG"

# A: DX / TGT File / Chop Logic
if [ "$CONF_A" == "A1" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/diffsim_input/true_proton_edep_2cm_range_0.1-cm.h5
    CHOP_FLAG="" # No --no_chop for A1
    DX_LABEL="stopp_dxvaried"
elif [ "$CONF_A" == "A2" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
    CHOP_FLAG="--no_chop" # Add --no_chop for A2
    DX_LABEL="stopp_dx0.01"
elif [ "$CONF_A" == "A3" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_1250070/job_25210996_0000/output_25210996_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.2cm.h5
    # CHOP_FLAG="--no_chop" # Add --no_chop for A2
    DX_LABEL="stopp_dx0.1_chopped"
elif [ "$CONF_A" == "A5" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3576201/job_23729838_0000/output_23729838_0000-edepsim_lbl_range_0.05cm.h5
    CHOP_FLAG="--no_chop" # No --no_chop for A3
    DX_LABEL="thrumu_dx0.01"
elif [ "$CONF_A" == "A6" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3407823/job_27035649_0001/output_27035649_0001-edepsim_lbl_trklen2cm_containment2cm_costheta0.966.h5
    CHOP_FLAG="--no_chop" # No --no_chop for A3
    DX_LABEL="stopmu_dx0.01"
# A8 / A9: identical to A2 EXCEPT the truth target is pre-restricted to the
# event list of the matching reco (B6 piecewise / B7 kalman). Note that A2
# already works equivalently at runtime because dataio.py filters target rows
# to sim's event list — these are mainly for cleaner output labels and a
# ~5x faster target-dataset init pass. Pair A8 with B6 and A9 with B7.
#   A8-B6: 9,135 proton tracks (piecewise survivors)
#   A9-B7: 13,394 proton tracks (kalman survivors)
elif [ "$CONF_A" == "A8" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise.h5
    CHOP_FLAG="--no_chop"
    DX_LABEL="stopp_dx0.01_pwl9k"
elif [ "$CONF_A" == "A9" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_kalman.h5
    CHOP_FLAG="--no_chop"
    DX_LABEL="stopp_dx0.01_kal13k"
# A10: truth target restricted to the 9,134 proton tracks common to the
# straight-line (B8), piecewise (B9) and Kalman (B10) recos, so all three sim
# inputs fit exactly the same (eventID, trackID) set. Built from A8 with
# optimize/scripts/make_common_reco_inputs.py. Pair A10 with B8 / B9 / B10.
elif [ "$CONF_A" == "A10" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k.h5
    CHOP_FLAG="--no_chop"
    DX_LABEL="stopp_dx0.01_com9k"
# A11: A10 minus the proton tracks at the cathode (crossing x = 0 or stopping within
# 1 cm of it; 487 of 9,134), whose truth residual range leaves out the cathode gap.
# 8,647 tracks. Built with optimize/scripts/make_nocathode_inputs.py. Pair with B1 / B8.
elif [ "$CONF_A" == "A11" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode.h5
    CHOP_FLAG="--no_chop"
    DX_LABEL="stopp_dx0.01_com9k_nocath"
# A12: A11 restricted to tracks with |cos(angle to drift)| < 0.6 (7,135 of 8,647). The
# straight-line reco loses the anode-side end of steeper tracks (one hit per pixel kept).
# Built with optimize/scripts/make_anglecut_inputs.py. Pair with B1 / B8.
elif [ "$CONF_A" == "A12" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode_cos0p6.h5
    CHOP_FLAG="--no_chop"
    DX_LABEL="stopp_dx0.01_com9k_nocath_cos0p6"
# A13: A11 without the tracks that run along a pixel axis (reco-line direction in the pixel plane
# within 3 deg of y or z, >= 3 pitches long). The line reco snaps those onto pixel-centre lines, where
# the simulation detects more charge. Built with optimize/scripts/make_axiscut_inputs.py. Pair with B1 / B14 / B25 / B31.
elif [ "$CONF_A" == "A13" ]; then
    INPUT_FILE_TGT=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm_match_piecewise_common9k_nocathode_noaxis3.h5
    CHOP_FLAG="--no_chop"
    DX_LABEL="stopp_dx0.01_com9k_nocath_noax3"
fi

# B: SIM Input File
if [ "$CONF_A" == "A1" ]; then
    if [ "$CONF_B" == "B1" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/diffsim_input/true_proton_edep_2cm_range_0.1-cm.h5
        B_LABEL="closure"
    else
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/diffsim_input/true_proton_edep_2cm_range_0.1-cm_dEdx.h5
        B_LABEL="reco_dE"
    fi
elif [ "$CONF_A" == "A2" ]; then
    if [ "$CONF_B" == "B1" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.05cm.h5
        B_LABEL="closure"
    elif [ "$CONF_B" == "B2" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_reco_dE_range_0.05cm.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="dE_density"
        # B_LABEL="reco_dE"
    elif [ "$CONF_B" == "B3" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_true_traj_start_end_reco_seg_step_0.01cm_range_0.05cm.h5
        B_LABEL="reco_traj_st_ed_pos_dE"
    elif [ "$CONF_B" == "B4" ]; then
	    INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_pos_dE_density"
    elif [ "$CONF_B" == "B5" ]; then
	    INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_pos_dE_density"
    elif [ "$CONF_B" == "B6" ]; then
        # Piecewise-linear-break reco (reco/piecewise/, MIN_HITS_PER_SEGMENT=3).
        # ~13.4k tracks (after filtering 189 events absent from truth), length bias
        # +0.05 ± 0.31 cm vs truth (essentially unbiased).
        # Filtered via reco.analysis.filter_to_truth to match target event_ids.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_piecewise_seg_step_0.01cm_range_0.05cm_filtered.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_piecewise_dEdensity"
    elif [ "$CONF_B" == "B7" ]; then
        # Kalman-smoother reco (reco/kalman/, advective RTS filter with MS process noise).
        # ~13.4k tracks (after filtering 189 events absent from truth), length bias
        # −0.34 ± 0.34 cm vs truth (systematically short by ~6%).
        # Filtered via reco.analysis.filter_to_truth to match target event_ids.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_kalman_seg_step_0.01cm_range_0.05cm_filtered.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_kalman_dEdensity"
    fi
elif [ "$CONF_A" == "A3" ]; then
    if [ "$CONF_B" == "B1" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_1250070/job_25210996_0000/output_25210996_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_range_0.2cm.h5
        B_LABEL="closure"
    elif [ "$CONF_B" == "B2" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_1250070/job_25210996_0000/output_25210996_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_reco_dE_range_0.2cm.h5
        B_LABEL="reco_dE"
    fi
elif [ "$CONF_A" == "A5" ]; then
    if [ "$CONF_B" == "B1" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3576201/job_23729838_0000/output_23729838_0000-edepsim_lbl_range_0.05cm.h5
        B_LABEL="closure"
    elif [ "$CONF_B" == "B2" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3576201/job_23729838_0000/output_23729838_0000-edepsim_lbl_range_0.05cm.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="dE_density"
    elif [ "$CONF_B" == "B3" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3576201/job_23729838_0000/output_23729838_0000-edepsim_lbl_range_0.05cm_straight_line_reco_idx0_10000.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="dE_density_reco_pos"
    elif [ "$CONF_B" == "B4" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3576201/job_23729838_0000/output_23729838_0000-edepsim_lbl_range_0.05cm_straight_line_reco_idx0_10000.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="dE_density_reco_pos_Ab_Efield_lifetime"
    elif [ "$CONF_B" == "B5" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3576201/job_23729838_0000/output_23729838_0000-edepsim_lbl_range_0.05cm_straight_line_reco_idx0_10000.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="dE_density_reco_pos_kb_Efield_lifetime"
    fi
elif [ "$CONF_A" == "A6" ]; then
    if [ "$CONF_B" == "B1" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3407823/job_27035649_0001/output_27035649_0001-edepsim_lbl_trklen2cm_containment2cm_costheta0.966.h5
        B_LABEL="closure"
    elif [ "$CONF_B" == "B2" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_3407823/job_27035649_0001/output_27035649_0001-edepsim_lbl_trklen2cm_containment2cm_costheta0.966.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="dE_density"
    fi
# A8 and A9 reuse A2's SIM-input logic (only the pre-restricted truth target differs).
elif [ "$CONF_A" == "A8" ]; then
    if [ "$CONF_B" == "B6" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_piecewise_seg_step_0.01cm_range_0.05cm_filtered.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_piecewise_dEdensity"
    fi
elif [ "$CONF_A" == "A9" ]; then
    if [ "$CONF_B" == "B7" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_kalman_seg_step_0.01cm_range_0.05cm_filtered.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_kalman_dEdensity"
    fi
# A10: the three recos restricted to the same 9,134 tracks (see A10 above).
elif [ "$CONF_A" == "A10" ]; then
    if [ "$CONF_B" == "B1" ]; then
        # Closure on the common tracks: sim input = the A10 truth segments.
        INPUT_FILE_SIM=$INPUT_FILE_TGT
        B_LABEL="closure"
    elif [ "$CONF_B" == "B8" ]; then
        # Straight-line reco (= B5 input), common subset.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm_common9k.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_dEdensity"
    elif [ "$CONF_B" == "B9" ]; then
        # Piecewise-linear reco (= B6 input), common subset.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_piecewise_seg_step_0.01cm_range_0.05cm_filtered_common9k.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_piecewise_dEdensity"
    elif [ "$CONF_B" == "B10" ]; then
        # Kalman-smoother reco (= B7 input), common subset.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_kalman_seg_step_0.01cm_range_0.05cm_filtered_common9k.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_kalman_dEdensity"
    elif [ "$CONF_B" == "B11" ]; then
        # Piecewise reco with the drift shift on every vertex (B9 shifted only
        # the ends), same 9,134 tracks. reco/scripts/run_driftfix_reco.sh.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_piecewise_driftall_seg_step_0.01cm_range_0.05cm_common9k.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_piecewise_dfix_dEdensity"
    elif [ "$CONF_B" == "B12" ]; then
        # Kalman reco with the drift shift on every vertex (B10 shifted only
        # the ends), same 9,134 tracks. reco/scripts/run_driftfix_reco.sh.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_kalman_driftall_seg_step_0.01cm_range_0.05cm_common9k.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_kalman_dfix_dEdensity"
    fi
# A11: the A10 inputs without the cathode tracks (see A11 above).
elif [ "$CONF_A" == "A11" ]; then
    if [ "$CONF_B" == "B1" ]; then
        # Closure: sim input = the A11 truth segments.
        INPUT_FILE_SIM=$INPUT_FILE_TGT
        B_LABEL="closure"
    elif [ "$CONF_B" == "B8" ]; then
        # Straight-line reco, same 8,647 tracks.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_dEdensity"
    elif [ "$CONF_B" == "B13" ]; then
        # Straight-line reco with the anode-side end correction for tracks steep in
        # drift (reco/line, reco/scripts/run_line_anodecal_reco.sh), same 8,647 tracks.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_anodecal_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_acal_dEdensity"
    # B14-B19: line, piecewise and Kalman reco from one code version on the same
    # 8,647 tracks, each with the constant 0.2 cm drift shift and with the
    # MC-calibrated latest-hit offset by |cos| and drift distance
    # (reco/common/drift_shift.py, reco/common/drift_shift_calib.csv).
    elif [ "$CONF_B" == "B14" ]; then
        # Straight line, constant 0.2 cm drift shift (reco/scripts/run_driftcal_compare_reco.sh).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_d02_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_d02_dEdensity"
    elif [ "$CONF_B" == "B15" ]; then
        # Straight line, MC-calibrated drift shift (reco/scripts/run_driftcal_compare_reco.sh).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_dcal_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_dcal_dEdensity"
    elif [ "$CONF_B" == "B16" ]; then
        # Piecewise, constant 0.2 cm drift shift (reco/scripts/run_driftcal_compare_reco.sh).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_piecewise_d02_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_pwl_d02_dEdensity"
    elif [ "$CONF_B" == "B17" ]; then
        # Piecewise, MC-calibrated drift shift (reco/scripts/run_driftcal_compare_reco.sh).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_piecewise_dcal_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_pwl_dcal_dEdensity"
    elif [ "$CONF_B" == "B18" ]; then
        # Kalman, constant 0.2 cm drift shift (reco/scripts/run_driftcal_compare_reco.sh).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_kalman_d02_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_kal_d02_dEdensity"
    elif [ "$CONF_B" == "B19" ]; then
        # Kalman, MC-calibrated drift shift (reco/scripts/run_driftcal_compare_reco.sh).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_kalman_dcal_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_kal_dcal_dEdensity"
    elif [ "$CONF_B" == "B20" ]; then
        # Stop-anchored straight line: per track B15 if the stopping end faces the anode,
        # else B14, so the stopping end is right and the missing length sits upstream
        # (reco/scripts/make_stop_anchored_line.py).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_dstop_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_dst_dEdensity"
    # B21/B22: B14/B15 with the residual range measured from the true stop (test inputs,
    # reco/scripts/make_truth_range.py): trajectory unchanged, R and NIST dE/dx shifted per track.
    elif [ "$CONF_B" == "B21" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_d02_trueR_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_t02_dEdensity"
    elif [ "$CONF_B" == "B22" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_dcal_trueR_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_tcal_dEdensity"
    elif [ "$CONF_B" == "B23" ]; then
        # v2 line reco: line and anode-side end from the calibrated latest hits, cathode-side
        # end from the raw end hit with the 0.2 cm shift (reco/scripts/run_line_v2_reco.sh).
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_v2_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_v2_dEdensity"
    # Straight lines from MC truth, no hits (reco/scripts/run_truth_line_reco.sh): what the
    # straight-line approximation alone does. B24: chord from the true start to the true stop.
    # B25: line fitted through the true segment centres, true ends projected on it.
    elif [ "$CONF_B" == "B24" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-truth_line_chord_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="tline_chord_dEdensity"
    elif [ "$CONF_B" == "B25" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-truth_line_fit_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="tline_fit_dEdensity"
    # B14 with the expected multiple scattering put back (reco/scripts/run_wide_line_reco.sh,
    # Highland, no per-track truth). B26: per-segment extra width ms_width, added in quadrature
    # to the diffusion widths by the simulator. B27: one random scattered realisation per track.
    elif [ "$CONF_B" == "B26" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_d02_mswidth_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_msw_dEdensity"
    elif [ "$CONF_B" == "B27" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_d02_msscatter_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_mss_dEdensity"
    # B28: the B14 line bent smoothly through its hits with a Highland curvature prior
    # (reco/line/reco.py --line_mode spline), same ends and 0.2 cm shift.
    elif [ "$CONF_B" == "B28" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_spline_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_spl_dEdensity"
    # The truth fitted line B25 moved by part of the B14 - B25 offset perpendicular to the line
    # (reco/scripts/run_hybrid_line_reco.sh). B29: (y, z) part, drift coordinate true.
    # B30: x (drift) part, pixel-plane position true.
    elif [ "$CONF_B" == "B29" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-hybrid_line_sideways_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="hline_side_dEdensity"
    elif [ "$CONF_B" == "B30" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-hybrid_line_drift_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="hline_drift_dEdensity"
    # B31: B14 moved sideways (pixel plane, perpendicular to the line) by a random offset uniform over one
    # pixel pitch, so its position within the pixel is uniform like the true tracks
    # (reco/scripts/make_jitter_line.py, reco/scripts/run_jitter_line_reco.sh).
    elif [ "$CONF_B" == "B31" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_d02_jit_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_jit_dEdensity"
    fi
# A12: the A11 inputs restricted to |cos| < 0.6 (see A12 above).
elif [ "$CONF_A" == "A12" ]; then
    if [ "$CONF_B" == "B1" ]; then
        # Closure: sim input = the A12 truth segments.
        INPUT_FILE_SIM=$INPUT_FILE_TGT
        B_LABEL="closure"
    elif [ "$CONF_B" == "B8" ]; then
        # Straight-line reco, same 7,135 tracks.
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-edepsim_lbl_trklen2cm_containment2cm_costheta0.966_max_evt_37815_reco_pos_dE_seg_step_0.01cm_range_0.05cm_common9k_nocathode_cos0p6.h5
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_line_dEdensity"
    fi
fi

# A13: the A11 inputs without the pixel-axis-aligned tracks (see A13 above).
if [ "$CONF_A" == "A13" ]; then
    SUF13=_seg_step_0.01cm_range_0.05cm_common9k_nocathode_noaxis3.h5
    # A13 adds "_noax3" to DX_LABEL, so the B14/B31 labels are shorter than on A11:
    # the A11 ones give history file names over the 255-character limit.
    # B14 "reco_d02_dEdensity" matches the 51911707 rerun; B31 is shorter still, so _jtss with seed >= 10 fits.
    if [ "$CONF_B" == "B1" ]; then
        INPUT_FILE_SIM=$INPUT_FILE_TGT
        B_LABEL="closure"
    elif [ "$CONF_B" == "B14" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_d02$SUF13
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="reco_d02_dEdensity"
    elif [ "$CONF_B" == "B25" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-truth_line_fit$SUF13
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="tline_fit_dEdensity"
    elif [ "$CONF_B" == "B31" ]; then
        INPUT_FILE_SIM=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-reco_line_d02_jit$SUF13
        USE_DENSITY_FLAG="--use_dedx_density"
        B_LABEL="jit_dEdensity"
    fi
fi

# USE_DENSITY_OVERRIDE=1 forces --use_dedx_density on the sim input, e.g. for
# the B1 closure config so the sim uses the same flow dE/dx pipeline as the
# tgtflow target. The label gets "_dens" so these runs stay distinguishable.
if [ "${USE_DENSITY_OVERRIDE:-0}" = "1" ]; then
    USE_DENSITY_FLAG="--use_dedx_density"
    B_LABEL="${B_LABEL}_dens"
fi


# C: Normalization / Params
if [ "$CONF_C" == "C1" ]; then
    NORM=divide
    PARAMS=optimize/scripts/param_list.yaml
    LR_LABEL="2e-3"
elif [ "$CONF_C" == "C2" ]; then
    NORM=sigmoid
    if [ "$CONF_B" == "B1" ]; then
    	PARAMS=optimize/scripts/param_list_main.yaml
	LR_LABEL="0.03"
    elif [ "$CONF_B" == "B2" ]; then
    	PARAMS=optimize/scripts/param_list_C2_B2.yaml
	LR_LABEL="0.1"
    elif [ "$CONF_B" == "B3" ]; then
    	PARAMS=optimize/scripts/param_list_main_reco.yaml
	LR_LABEL="1"
    elif [ "$CONF_B" == "B4" ]; then
    	PARAMS=optimize/scripts/param_list_main_reco.yaml
	LR_LABEL="1"
    elif [ "$CONF_B" == "B5" ]; then
    	PARAMS=optimize/scripts/param_list_main_reco.yaml
	LR_LABEL="1"
    elif [ "$CONF_B" == "B6" ]; then
    	PARAMS=optimize/scripts/param_list_main_reco.yaml
	LR_LABEL="1"
    elif [ "$CONF_B" == "B7" ] || [ "$CONF_B" == "B8" ] || [ "$CONF_B" == "B9" ] || [ "$CONF_B" == "B10" ] || [ "$CONF_B" == "B11" ] || [ "$CONF_B" == "B12" ]; then
    	PARAMS=optimize/scripts/param_list_main_reco.yaml
	LR_LABEL="1"
    fi
elif [ "$CONF_C" == "C3" ]; then
    NORM=exp_log
    PARAMS=optimize/scripts/param_list_main.yaml
    LR_LABEL="1"
fi

# D: Noise / Probabilistic Flag
# LOSS_KW is a JSON blob passed via --loss_fn_kw. Keys inside must be double-
# quoted and escaped (\") because this string is embedded in the bash -c "..."
# block later, same pattern as --lr_kw.
if [ "$CONF_D" == "D1" ]; then
    PROB_FLAG=""
    D_LABEL="stoc_noise"
    LOSS=mse_adc
    LOSS_KW="{}"
elif [ "$CONF_D" == "D2" ]; then
    PROB_FLAG="--probabilistic_sim"
    D_LABEL="prob_noise"
    LOSS=llhd
    LOSS_KW="{}"
elif [ "$CONF_D" == "D3" ]; then
    PROB_FLAG="--probabilistic_sim"
    D_LABEL="prob_noise_dqdt"
    LOSS=dqdt_radial
    LOSS_KW="{\"mask_empty\": false}"
elif [ "$CONF_D" == "D4" ]; then
    PROB_FLAG=""
    D_LABEL="stoc_noise_dqdt"
    LOSS=dqdt_radial
    LOSS_KW="{\"mask_empty\": false}"
elif [ "$CONF_D" == "D5" ]; then
    # Stochastic sim + dqdt_radial + MMD distributional comparison.
    # (Q_hit, tick_hit) 2D point-cloud MMD; retune sigmas if the loss looks
    # too flat or too spiky.
    PROB_FLAG=""
    D_LABEL="stoc_noise_dqdt_mmd"
    LOSS=dqdt_radial
    LOSS_KW="{\"distance_metric\": \"mmd\", \"mmd_sigma_Q_ke\": 5.0, \"mmd_sigma_drift_tick\": 500.0}"
elif [ "$CONF_D" == "D10" ]; then
    # Pixel-marginalized LLHD: for each target hit at (t_i, Q_i), score the
    # sim's marginal-over-pixel density there. LLHD-quality info leverage on
    # tick shape + Q, but position-insensitive because pixel identity is
    # summed out (unlike D2's full LLHD which requires pixel matching).
    #
    # Four toggles below, all reflected in the label:
    #   D10_INCLUDE_Q      "true" | "false"       — include Q axis (Gaussian
    #                                                kernel) or drop to tick-only
    #   D10_SIGMA_Q        e.g. "0.5" | "3.0"     — Q-kernel width in ke.
    #                                                Wider tolerates larger
    #                                                target-sim Q mismatch (e.g.
    #                                                B5 reco-position case) at
    #                                                the cost of Q-shape signal.
    #   D10_ALPHA_MODE     "off" | "per_track" | "per_batch"
    #                                              — closed-form per-track ΣQ
    #                                                nuisance, rescales sim
    #                                                Q_grid before the kernel
    #                                                so target-sim ΣQ align.
    #   D10_ALPHA_PRIOR    e.g. "0.5" | "null"    — log-α² Gaussian prior
    #                                                width; ignored if
    #                                                D10_ALPHA_MODE=off.
    #
    # Presets — set D10_PRESET to select one and skip editing the 4 knobs.
    #   "default"    — σ_Q=3.0, α_prior=0.5. Original balanced setting.
    #   "sweep_best" — σ_Q=5.0, α_prior=0.2. From the A2-B5 hyperparameter
    #                  sweep summary: smallest bias on Ab/kb/lifetime with
    #                  frac_underflow ≈ 0 and tight α (no ΣQ absorption).
    #                  Recommended fit-time working point on B5.
    #   "custom"     — script honors whatever you edit below.
    D10_PRESET="sweep_best"

    if [ "$D10_PRESET" = "sweep_best" ]; then
        D10_INCLUDE_Q="true"
        D10_SIGMA_Q="5.0"
        D10_ALPHA_MODE="per_track"
        # σ=0.10: cross-target compromise from the 2-D (lifetime × Ab) α scans.
        # Nominal target needs σ ≥ 0.10 (tight σ grid-pins τ ~6 bins low — α hits
        # the (0.1, 10) clip), seed-4-like off-nominal targets prefer σ ≈ 0.05
        # (bias +0.6% at σ=0.05 vs −12% at σ=0.20). σ=0.10 keeps both within
        # ~1.5 τ-bins of truth. See reports/scan2d__…_2Dab{,S4}_…ls0p{01,02,05,1,2}.
        D10_ALPHA_PRIOR="0.10"
        # D10_ALPHA_PRIOR="0.05"  # best mean τ bias (0%) but ±18% spread, fails nominal 2-D scan
        # D10_ALPHA_PRIOR="0.2"   # safe at nominal, −20% τ bias on off-nominal targets
    elif [ "$D10_PRESET" = "default" ]; then
        D10_INCLUDE_Q="true"
        D10_SIGMA_Q="3.0"
        D10_ALPHA_MODE="per_track"
        D10_ALPHA_PRIOR="0.5"
    else
        # "custom" — edit below directly.
        D10_INCLUDE_Q="true"
        D10_SIGMA_Q="3.0"
        D10_ALPHA_MODE="per_track"
        D10_ALPHA_PRIOR="0.5"
    fi

    # Per-run overrides (unset = preset values above). Used for single-knob
    # A/B tests, e.g. D10_ALPHA_MODE_OVERRIDE=per_batch, D10_SIGMA_Q_OVERRIDE=8.0.
    D10_SIGMA_Q="${D10_SIGMA_Q_OVERRIDE:-$D10_SIGMA_Q}"
    D10_ALPHA_MODE="${D10_ALPHA_MODE_OVERRIDE:-$D10_ALPHA_MODE}"
    D10_ALPHA_PRIOR="${D10_ALPHA_PRIOR_OVERRIDE:-$D10_ALPHA_PRIOR}"
    #   D10_METRIC  "marginal_llhd" (L_joint, default) | "marginal_llhd_prod" (L_prod)
    D10_METRIC="${D10_METRIC_OVERRIDE:-marginal_llhd}"
    #   "slice_sum": per-track drift-slice charge sums, D10_TBIN_OVERRIDE ticks per slice (default 20)
    D10_TBIN="${D10_TBIN_OVERRIDE:-20}"
    _TBIN_KW=""
    if [ "$D10_METRIC" = "marginal_llhd_prod" ]; then
        _METRIC_TAG="mllhdP"
    elif [ "$D10_METRIC" = "slice_sum" ]; then
        _METRIC_TAG="ss${D10_TBIN}"
        _TBIN_KW="\"t_bin_width\": ${D10_TBIN}, "
    else
        _METRIC_TAG="mllhd"
    fi

    # --- derive label suffixes from the toggles ---
    if [ "$D10_INCLUDE_Q" = "true" ]; then
        _Q_TAG="tQ"
    else
        _Q_TAG="t"
    fi
    _SQ_TAG="${D10_SIGMA_Q/./p}"   # "3.0" -> "3p0", "0.5" -> "0p5"

    if [ "$D10_ALPHA_MODE" = "off" ]; then
        _AT_TAG="atOff"
        _PRIOR_JSON="null"
    elif [ "$D10_ALPHA_PRIOR" = "null" ]; then
        _AT_TAG="at_${D10_ALPHA_MODE}_noPr"
        _PRIOR_JSON="null"
    else
        _PRIOR_TAG="${D10_ALPHA_PRIOR/./p}"
        _AT_TAG="at_${D10_ALPHA_MODE}_ls${_PRIOR_TAG}"
        _PRIOR_JSON="${D10_ALPHA_PRIOR}"
    fi

    # --- Shape penalty (per-track log(Q)-vs-drift-tick slope term) ---
    # Breaks the (Ab, τ) and (kb, τ) ΣQ-preserving valleys. See
    # scan_ABCD.sh header comment for the diag/prod/inert mode explanation.
    # Per-kind σ calibrated from the diag dry-run's batch-to-batch σ of
    # `mean_slope_sim` at truth.
    SLOPE_PENALTY_KIND="between_track"    # within_track | between_track | per_hit
    SLOPE_PENALTY_SIGMA_BT="3e-5"
    SLOPE_PENALTY_SIGMA_PH="4e-5"
    SLOPE_PENALTY_SIGMA_WT="1e-3"
    case "$SLOPE_PENALTY_KIND" in
        within_track)  SLOPE_PENALTY_SIGMA="$SLOPE_PENALTY_SIGMA_WT";;
        between_track) SLOPE_PENALTY_SIGMA="$SLOPE_PENALTY_SIGMA_BT";;
        per_hit)       SLOPE_PENALTY_SIGMA="$SLOPE_PENALTY_SIGMA_PH";;
    esac
    SLOPE_PENALTY_WEIGHT="${SLOPE_PENALTY_WEIGHT_OVERRIDE:-0.0}"
    SLOPE_PENALTY_DIAG="false"
    SLOPE_PENALTY_TICK_MIN="200"    # drop pixel-electronics ramp-up region

    # See scan_ABCD.sh for the tag encoding.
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

    # Optional charge cut in the marginal likelihood (strategies.py, marginal_llhd_q_min_ke):
    # only hits with Q >= D10_QMIN_OVERRIDE ke enter the likelihood. Unset = no cut. The cut
    # goes into the sQ tag (sQ5p0 -> sQ5q10) to keep history file names under 255 bytes.
    D10_QMIN="${D10_QMIN_OVERRIDE:-0}"
    if awk -v q="$D10_QMIN" 'BEGIN{exit !(q+0>0)}'; then _SQ_TAG="${D10_SIGMA_Q%.0}q${D10_QMIN/./p}"; fi

    PROB_FLAG="--probabilistic_sim"
    D_LABEL="prob_${_METRIC_TAG}_${_Q_TAG}_sQ${_SQ_TAG}_${_AT_TAG}${_SP_TAG}"
    LOSS=dqdt_radial
    LOSS_KW="{${_TBIN_KW}\"distance_metric\": \"${D10_METRIC}\", \"marginal_llhd_include_Q\": ${D10_INCLUDE_Q}, \"marginal_llhd_sigma_Q_ke\": ${D10_SIGMA_Q}, \"marginal_llhd_q_min_ke\": ${D10_QMIN}, \"marginal_llhd_eps\": 1e-10, \"per_track_scale_mode\": \"${D10_ALPHA_MODE}\", \"per_track_scale_prior_log_sigma\": ${_PRIOR_JSON}, \"slope_penalty_weight\": ${SLOPE_PENALTY_WEIGHT}, \"slope_penalty_sigma\": ${SLOPE_PENALTY_SIGMA}, \"slope_penalty_diag\": ${SLOPE_PENALTY_DIAG}, \"slope_penalty_kind\": \"${SLOPE_PENALTY_KIND}\", \"slope_penalty_tick_min\": ${SLOPE_PENALTY_TICK_MIN}}"
elif [ "$CONF_D" == "D11" ]; then
    # D5 (stochastic sim + 2-D MMD on (Q_hit, tick_hit)) + D7-style per-track
    # ΣQ nuisance. No probabilistic collapse — the cheapest MMD path plus α.
    # Toggle α off (D11_ALPHA_MODE="off") to recover pure D5. Prior width
    # log-α² Gaussian: D11_ALPHA_PRIOR (log-sigma). "null" disables the prior
    # and lets α float free.
    D11_ALPHA_MODE="per_track"    # "off" | "per_track" | "per_batch"
    D11_ALPHA_PRIOR="0.5"         # e.g. "0.5" or "null"

    if [ "$D11_ALPHA_MODE" = "off" ]; then
        _AT_TAG="atOff"
        _PRIOR_JSON="null"
    elif [ "$D11_ALPHA_PRIOR" = "null" ]; then
        _AT_TAG="at_${D11_ALPHA_MODE}_noPr"
        _PRIOR_JSON="null"
    else
        _PRIOR_TAG="${D11_ALPHA_PRIOR/./p}"
        _AT_TAG="at_${D11_ALPHA_MODE}_ls${_PRIOR_TAG}"
        _PRIOR_JSON="${D11_ALPHA_PRIOR}"
    fi

    PROB_FLAG=""
    D_LABEL="stoc_mmd_${_AT_TAG}"
    LOSS=dqdt_radial
    LOSS_KW="{\"distance_metric\": \"mmd\", \"mmd_sigma_Q_ke\": 5.0, \"mmd_sigma_drift_tick\": 500.0, \"per_track_scale_mode\": \"${D11_ALPHA_MODE}\", \"per_track_scale_prior_log_sigma\": ${_PRIOR_JSON}}"
fi

# INPUT_FILE_SIM_OVERRIDE: sim input file instead of the config's (with B_LABEL_OVERRIDE for the
# label), e.g. for scans over a family of samples that do not each need a B config.
if [ -n "${INPUT_FILE_SIM_OVERRIDE:-}" ]; then
    INPUT_FILE_SIM=$INPUT_FILE_SIM_OVERRIDE
    B_LABEL=${B_LABEL_OVERRIDE:?set B_LABEL_OVERRIDE with INPUT_FILE_SIM_OVERRIDE}
fi
PARAMS=${PARAMS_OVERRIDE:-optimize/scripts/param_list_${CONFIG}.yaml}
# NPAR_TAG: label slot for the fitted-parameter set (default 4par).
NPAR_TAG=${NPAR_TAG:-4par}
# EXTRA_FIT_ARGS: appended to the example_run command line, e.g.
#   "--set_params Ab 0.78 kb 0.049" to hold Ab, kb fixed in sim and target.
EXTRA_FIT_ARGS=${EXTRA_FIT_ARGS:-}

# --- Optimizer choice ---
#   "Adam"          — legacy per-parameter Adam via optax.multi_transform.
#   "SGD"           — legacy SGD (per-parameter LR schedules).
#   "PreAdam"       — full-matrix Adam. Maintains a K×K second-moment
#                     matrix and applies V^(-1/2) as a preconditioner
#                     (via GPU Newton-Schulz iteration — no cusolver dep).
#                     Absorbs the (Ab, τ) valley curvature so along-valley
#                     drift is suppressed. Uses max of per-param LR
#                     schedules as a single scalar.
#   "NatGrad"       — natural-gradient / one-step-Newton preconditioning.
#                     Same streaming state as PreAdam, but applies V^(-1)
#                     (not V^(-1/2)) via jnp.linalg.solve. Stronger
#                     Newton-like preconditioning. Same memory as Adam.
#                     Faster convergence near the optimum; potentially
#                     more aggressive far from it.
#   "DampedNewton"  — full-Hessian Levenberg-Marquardt. Solves
#                     (H + λ·I)·step = g each iteration. Fastest convergence
#                     for 6-10 physics params with strong parameter
#                     correlations. Requires with_hess=True → K× extra
#                     memory for the Hessian pass.
OPTIMIZER_FN="PreAdam"

# LR-label / tag in filename for optimizer choice — kept short so pickle
# labels stay under the OS filename limit.
case "$OPTIMIZER_FN" in
    Adam)         _OPT_TAG="adam";;
    SGD)          _OPT_TAG="sgd";;
    PreAdam)      _OPT_TAG="preadam";;      # full-matrix Adam, V^{-1/2}·m̂ via Newton-Schulz
    NatGrad)      _OPT_TAG="natgrad";;      # Fisher-preconditioned, V^{-1}·m̂ via jnp.linalg.solve
    DampedNewton) _OPT_TAG="dnewton";;
    *) echo "ERROR: unknown OPTIMIZER_FN=$OPTIMIZER_FN"; exit 3;;
esac

# ---------- Target dEdx pipeline (closure-test override) ----------
# Default: original per-segment dEdx from the input file (use_dedx_density=False,
# tag tgtorig), as real data would be. Set TGT_USE_DEDX_DENSITY=1 (+ "flow") for
# a sim-vs-sim closure test: the target then takes the flow mean E[n_e | R] from
# the truth residual range, so flow mismodelling and dE/dx fluctuations cancel.
# (The default was "1" from the 8a1a0ba tree sync until 2026-12-24.)
TGT_USE_DEDX_DENSITY="${TGT_USE_DEDX_DENSITY:-0}"      # "0" | "1"
TGT_DEDX_DENSITY_MODE="${TGT_DEDX_DENSITY_MODE:-flow}"  # "histogram" | "flow"

# Label tag — makes closure-test outputs distinguishable from production fits
# at every file level (pickle name, report dir, vault mirror).
#   production fit:   _tgtorig    (use_dedx_density=False, histogram)
#   closure fit:      _tgtflow    (use_dedx_density=True,  flow)
#   closure (hist):   _tgtdhist   (use_dedx_density=True,  histogram) — rare
if [ "$TGT_USE_DEDX_DENSITY" = "0" ]; then
    _TGT_TAG="tgtorig"
else
    case "$TGT_DEDX_DENSITY_MODE" in
        flow)      _TGT_TAG="tgtflow";;
        histogram) _TGT_TAG="tgtdhist";;
        *)         _TGT_TAG="tgt${TGT_DEDX_DENSITY_MODE}";;
    esac
fi

# Generate Label — _TGT_TAG slots in alongside the other pipeline tags so it is
# visible to `make_run_report.py` and when grepping/listing output pickles.
LABEL="${CONFIG}_${NPAR_TAG}_${B_LABEL}_${DX_LABEL}_${D_LABEL}_tgtsimsd_${SEED_STRATEGY}_${_TGT_TAG}_nneigh${N_NEIGH}_${MODE}_sigL${SIGNAL_LENGTH}_gradclip${MAX_CLIP_NORM_VAL}_bt${BATCH_SIZE}_nbt${MAX_NBATCH}_dtsd${DATA_SEED}_${_OPT_TAG}_${LOSS}_${NORM}_tgtsd${TARGET_SEED}${LABEL_SUFFIX}${RUN_TAG}"

SIF_FILE=/sdf/group/neutrino/pgranger/larnd-sim-jax.sif

# The chain fit saves fit_result/<test>/history_iter<N>_<LABEL>.pkl; a file name over
# 255 characters crashes the fit at its first save, so stop here instead.
if [ "${FIT_TYPE:-chain}" = "chain" ]; then
    _HIST_NAME="history_iter${ITERATIONS}_${LABEL}.pkl"
    if [ ${#_HIST_NAME} -gt 255 ]; then
        echo "ERROR: history file name is ${#_HIST_NAME} characters (limit 255): ${_HIST_NAME}" >&2
        echo "Shorten B_LABEL (or use B_LABEL_OVERRIDE with INPUT_FILE_SIM_OVERRIDE) or RUN_TAG." >&2
        exit 1
    fi
fi

echo "Running Configuration: $CONFIG"
echo "Target dEdx: use_dedx_density=${TGT_USE_DEDX_DENSITY}, mode=${TGT_DEDX_DENSITY_MODE}  (tag: ${_TGT_TAG})"
echo "Label: $LABEL"
echo "Speed flags: $(env | grep '^LARND_' | sort | tr '\n' ' ')"
echo "LR kw: ${LR_KW}"
echo "Params: ${PARAMS}  extra args: ${EXTRA_FIT_ARGS}"
echo "Loss kw: ${LOSS_KW}"

apptainer exec --nv -B /sdf,/fs,/sdf/scratch,/lscratch \
    --env TGT_USE_DEDX_DENSITY=${TGT_USE_DEDX_DENSITY} \
    --env TGT_DEDX_DENSITY_MODE=${TGT_DEDX_DENSITY_MODE} \
    ${SIF_FILE} /bin/bash -c "
pip3 install .; \
python3 -m optimize.example_run \
    --data_sz -1 \
    --max_nbatch ${MAX_NBATCH} \
    --params ${PARAMS} \
    --input_file_sim ${INPUT_FILE_SIM} \
    --input_file_tgt ${INPUT_FILE_TGT} \
    --non_deterministic \
    --fit_type ${FIT_TYPE:-chain} \
    --track_len_sel 2 \
    --max_abs_costheta_sel 0.966 \
    --min_abs_segz_sel 15. \
    --data_seed ${DATA_SEED} \
    --out_label ${LABEL} \
    --test_name ${TEST_NAME} \
    --seed ${TARGET_SEED} \
    --optimizer_fn ${OPTIMIZER_FN} \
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
    --lr_kw '${LR_KW}' \
    --shuffle_bt \
    --shuffle_seed ${SHUFFLE_SEED} \
    --target_noise_seed ${TGT_NOISE_SEED} \
    --normalization_scheme ${NORM} \
    --dedx_density_mode ${DEDX_DENSITY_MODE} \
    ${PROB_FLAG} \
    ${CHOP_FLAG} \
    ${USE_DENSITY_FLAG} \
    --print_input \
    ${EXTRA_FIT_ARGS}
"
