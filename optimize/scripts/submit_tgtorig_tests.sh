#!/bin/bash
# Rerun the lifetime-bias test sequence with the target built from the input
# per-segment dE/dx (tgtorig, start_fit_ABCD.sh default since 2026-12-24)
# instead of the flow mean given the truth residual range (tgtflow).
#
# Every fit uses the best tested setup: A?-B?-C2-D10, PreAdam, per-track α
# (log-prior σ 0.10), marginal_llhd with σ_Q 5 ke, sigmoid on τ, 10k
# iterations with the LR held to 7k then decayed to 1 % at 10k (_xlrd), seeds
# tgtsd1..5. Run from the repo root on S3DF in a login shell:
#     bash optimize/scripts/submit_tgtorig_tests.sh [arm ...]
# With no arguments the arms in DEFAULT_ARMS are submitted. Arms (RUN_TAG):
#   14.6k straight-line sample, A2-B5
#     lrd      4-par fit                                            (_olrd)
#     fix2p    eField + τ; Ab, kb at truth                          (_ofix)
#     fix1p    τ only; Ab, kb, eField at truth                      (_ofix1)
#     fix1pa1  τ only, per-track α off (α ≡ 1)                      (_ofix1a1)
#     chgdrift no fit: target vs sim charge per drift tick at truth (_ocd)
#   9,134 common tracks, A10
#     clos4p   closure, sim = truth segments, per-segment dE/dx: 4-par      (_oclos)
#     clos1p   same, τ only                                                 (_oclos1)
#     cdclos   same, chargedrift                                            (_ocdclos)
#     dens4p   sim = truth segments with flow dE/dx(R) (tests the flow): 4-par (_odens)
#     dens1p   same, τ only                                                 (_odens1)
#     cddens   same, chargedrift                                            (_ocddens)
#     reco4p   A10-<reco> 4-par, for each reco in RECO_SET                  (_oseg)
#     reco1p   A10-<reco> τ only                                            (_oseg1)
#     recocd   A10-<reco> chargedrift, seed 1                               (_ocd)
#     clos4pa1 / dens4pa1 / reco4pa1   the same 4-par arms with per-track α off  (_oclosa1 / _odensa1 / _osega1)
#   8,647 tracks, A11 = A10 minus the tracks at the cathode (R too short there)
#     nclos4p / nclos4pa1   exact closure, 4-par, α on / off                    (_nclos / _nclosa1)
#     ndens4p / ndens4pa1   flow on truth, 4-par, α on / off                    (_ndens / _ndensa1)
#     nseg4p  / nseg4pa1    line reco (A11-B8), 4-par, α on / off               (_nseg  / _nsega1)
#     nlac4p  / nlac4pa1    line reco with the anode-end correction (A11-B13),
#                           4-par, α on / off; needs reco/scripts/run_line_anodecal_reco.sh first (_nlac / _nlaca1)
#     ncdclos / ncddens     chargedrift (no fit, true parameters), seed 1: exact closure / flow on truth,
#                           the flow run also at 1/τ shifted by -1.9e-5 and +4e-5 µs⁻¹  (_ncdclos / _ncddens)
#     ncdreco               chargedrift, seed 1, for the six recos A11-B14 … B19 (line, piecewise,
#                           Kalman × 0.2 cm / calibrated drift shift); needs
#                           reco/scripts/run_driftcal_compare_reco.sh first            (_ncd)
#   7,135 tracks, A12 = A11 with |cos(angle to drift)| < 0.6 (line reco loses the
#   anode-side end of steeper tracks)
#     c6clos4p / c6clos4pa1 exact closure, 4-par, α on / off                    (_c6clos / _c6closa1)
#     c6dens4p / c6dens4pa1 flow on truth, 4-par, α on / off                    (_c6dens / _c6densa1)
#     c6seg4p  / c6seg4pa1  line reco (A12-B8), 4-par, α on / off               (_c6seg  / _c6sega1)
#   RECO_SET (env, default "B8") picks the reco inputs for the reco* arms:
#     B8 line; B9 / B10 piecewise / Kalman with the end-only drift shift (bug);
#     B11 / B12 piecewise / Kalman with the drift shift on every vertex, made by
#     reco/scripts/run_driftfix_reco.sh. Second stage, once those files exist:
#         RECO_SET="B11 B12" bash optimize/scripts/submit_tgtorig_tests.sh reco4p recocd
#
# chargedrift jobs are submitted first (about 20 min each); fits follow.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
SHA=$(git rev-parse --short HEAD)
RUN_DIR="remote_runs/$(date +%Y%m%d-%H%M%S)_${SHA}_tgtorig"
mkdir -p "$RUN_DIR" logs/fit_noise
DEFAULT_ARMS=(chgdrift cdclos cddens recocd lrd fix2p fix1p fix1pa1 clos4p clos1p dens4p dens1p reco4p reco1p)
ARMS=("$@")
[ ${#ARMS[@]} -gt 0 ] || ARMS=("${DEFAULT_ARMS[@]}")
read -r -a RECO_SET <<< "${RECO_SET:-B8}"

export TGT_USE_DEDX_DENSITY=0      # explicit, independent of the script default
LRD_KW='{"decay_rate": 0.01, "init_value": 0, "warmup_steps": 1000, "transition_steps": 3000, "transition_begin": 6000, "staircase": false}'
{ echo "commit: $SHA"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "date: $(date "+%Y-%m-%dT%H:%M:%S%z")";
  echo "target: tgtorig (TGT_USE_DEDX_DENSITY=0)"; echo "arms: ${ARMS[*]}"; echo "reco set: ${RECO_SET[*]}"; } > "$RUN_DIR/meta.txt"

AB_TRUTH=(x 0.7800114374817345 0.834966247787871 0.8090904738912944 0.8772684359964884 0.8006719155339427)
KB_TRUTH=(x 0.0490699771789552 0.05305967177854831 0.055324828155929894 0.06144447981023095 0.06755832723813765)
EF_TRUTH=(x 0.4917022004702574 0.4935994902142004 0.5050797902574575 0.5467029839013677 0.47219931710897395)
LT_TRUTH=(x 1856.7463349169636 259.6303332041501 1828.739992021641 1458.6341731041614 2202.6843042079654)

log() { printf '%-9s %-10s %s\n' "$1" "$2" "$3" | tee -a "$RUN_DIR/jobs.txt"; }

# 4-par fit, seeds 1-5 as one array job.   fit4 <arm> <CONFIG> [VAR=value ...]
fit4() {
    local arm=$1 cfg=$2; shift 2
    local job
    job=$(env -u LABEL_SUFFIX CONFIG="$cfg" "$@" ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" \
          sbatch --parsable --export=ALL --job-name="fo_${arm}" \
                 --output="$RUN_DIR/${arm}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    log "$arm" "$job" "$cfg seeds 1-5 $*"
}

# eField + τ, Ab, kb at truth.   fit2 <arm> <CONFIG> <seed> [VAR=value ...]
# fit4 for one target seed only (array index = seed); the arm's own settings come last and win.
fit4s() {
    local arm=$1 cfg=$2 sd=$3; shift 3
    local job
    job=$(env -u LABEL_SUFFIX CONFIG="$cfg" ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" "$@" \
          sbatch --parsable --export=ALL --array="$sd" --job-name="fo_${arm}" \
                 --output="$RUN_DIR/${arm}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    log "$arm" "$job" "$cfg seed $sd $*"
}

fit2() {
    local arm=$1 cfg=$2 sd=$3; shift 3
    local job
    job=$(env -u LABEL_SUFFIX CONFIG="$cfg" NPAR_TAG=2par "$@" \
          PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_2par_eF_lt.yaml \
          "EXTRA_FIT_ARGS=--set_params Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]}" \
          ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" \
          sbatch --parsable --export=ALL --array="$sd" --job-name="fo_${arm}" \
                 --output="$RUN_DIR/${arm}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    log "$arm" "$job" "$cfg seed $sd Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]} $*"
}

# τ only (or chargedrift with diag args), Ab, kb, eField at truth, τ target set.
#     fit1 <arm> <CONFIG> <seed> "<extra example_run args>" [VAR=value ...]
fit1() {
    local arm=$1 cfg=$2 sd=$3 diag=$4; shift 4
    local job
    job=$(env -u LABEL_SUFFIX CONFIG="$cfg" NPAR_TAG=1par "$@" \
          PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_1par_lt.yaml \
          "EXTRA_FIT_ARGS=--set_params Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]} eField ${EF_TRUTH[$sd]} --set_target_vals lifetime ${LT_TRUTH[$sd]}${diag}" \
          ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" \
          sbatch --parsable --export=ALL --array="$sd" --job-name="fo_${arm}" \
                 --output="$RUN_DIR/${arm}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    log "$arm" "$job" "$cfg seed $sd tau ${LT_TRUTH[$sd]} $*"
}
CD_DIAG=" --diag_inv_lifetime_shifts 0,-1.9e-5,4.0e-5"
# 4-par chargedrift (all four parameters at the target values) on a list of target seeds.
#     cd4 <arm> <CONFIG> <seeds> "<extra example_run args>" [VAR=value ...]
cd4() {
    local arm=$1 cfg=$2 sd=$3 diag=$4; shift 4
    local job
    job=$(env -u LABEL_SUFFIX CONFIG="$cfg" FIT_TYPE=chargedrift TEST_NAME_OVERRIDE=chargedrift "EXTRA_FIT_ARGS=${diag# }" "$@" \
          sbatch --parsable --export=ALL --array="$sd" --exclude=sdfampere031 --job-name="fo_${arm}" \
                 --output="$RUN_DIR/${arm}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    log "$arm" "$job" "$cfg seeds $sd chargedrift$diag $*"
}
LR_SHIFTS=" --diag_inv_lifetime_shifts 0,4.0e-5,-4.0e-5 --diag_param_shifts Ab:0.01,Ab:-0.01,kb:0.02,kb:-0.02,eField:0.005,eField:-0.005"
CD_ENV=(FIT_TYPE=chargedrift TEST_NAME_OVERRIDE=chargedrift)

for arm in "${ARMS[@]}"; do
    case "$arm" in
        lrd)      fit4 lrd A2-B5-C2-D10 RUN_TAG=_olrd ;;
        fix2p)    for sd in 1 2 3 4 5; do fit2 fix2p A2-B5-C2-D10 "$sd" RUN_TAG=_ofix; done ;;
        fix1p)    for sd in 1 2 3 4 5; do fit1 fix1p A2-B5-C2-D10 "$sd" "" RUN_TAG=_ofix1; done ;;
        fix1pa1)  for sd in 1 2 3 4 5; do fit1 fix1pa1 A2-B5-C2-D10 "$sd" "" RUN_TAG=_ofix1a1 D10_ALPHA_MODE_OVERRIDE=off; done ;;
        chgdrift) for sd in 1 2 3 4 5; do fit1 chgdrift A2-B5-C2-D10 "$sd" "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_ocd; done ;;
        clos4p)   fit4 clos4p A10-B1-C2-D10 RUN_TAG=_oclos ;;
        clos1p)   for sd in 1 2 3 4 5; do fit1 clos1p A10-B1-C2-D10 "$sd" "" RUN_TAG=_oclos1; done ;;
        cdclos)   for sd in 1 2 3 4 5; do fit1 cdclos A10-B1-C2-D10 "$sd" "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_ocdclos; done ;;
        dens4p)   fit4 dens4p A10-B1-C2-D10 RUN_TAG=_odens USE_DENSITY_OVERRIDE=1 ;;
        dens1p)   for sd in 1 2 3 4 5; do fit1 dens1p A10-B1-C2-D10 "$sd" "" RUN_TAG=_odens1 USE_DENSITY_OVERRIDE=1; done ;;
        cddens)   for sd in 1 2 3 4 5; do fit1 cddens A10-B1-C2-D10 "$sd" "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_ocddens USE_DENSITY_OVERRIDE=1; done ;;
        reco4p)   for b in "${RECO_SET[@]}"; do fit4 "r4p${b}" "A10-${b}-C2-D10" RUN_TAG=_oseg; done ;;
        reco1p)   for b in "${RECO_SET[@]}"; do for sd in 1 2 3 4 5; do fit1 "r1p${b}" "A10-${b}-C2-D10" "$sd" "" RUN_TAG=_oseg1; done; done ;;
        recocd)   for b in "${RECO_SET[@]}"; do fit1 "rcd${b}" "A10-${b}-C2-D10" 1 "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_ocd; done ;;
        clos4pa1)  fit4 clos4pa1 A10-B1-C2-D10 RUN_TAG=_oclosa1 D10_ALPHA_MODE_OVERRIDE=off ;;
        dens4pa1)  fit4 dens4pa1 A10-B1-C2-D10 RUN_TAG=_odensa1 USE_DENSITY_OVERRIDE=1 D10_ALPHA_MODE_OVERRIDE=off ;;
        reco4pa1)  for b in "${RECO_SET[@]}"; do fit4 "r4p${b}a1" "A10-${b}-C2-D10" RUN_TAG=_osega1 D10_ALPHA_MODE_OVERRIDE=off; done ;;
        nclos4p)   fit4 nclos4p   A11-B1-C2-D10 RUN_TAG=_nclos ;;
        nclos4pa1) fit4 nclos4pa1 A11-B1-C2-D10 RUN_TAG=_nclosa1 D10_ALPHA_MODE_OVERRIDE=off ;;
        ndens4p)   fit4 ndens4p   A11-B1-C2-D10 RUN_TAG=_ndens USE_DENSITY_OVERRIDE=1 ;;
        ndens4pa1) fit4 ndens4pa1 A11-B1-C2-D10 RUN_TAG=_ndensa1 USE_DENSITY_OVERRIDE=1 D10_ALPHA_MODE_OVERRIDE=off ;;
        nseg4p)    fit4 nseg4p    A11-B8-C2-D10 RUN_TAG=_nseg ;;
        ncdclos)   fit1 ncdclos A11-B1-C2-D10 1 "" "${CD_ENV[@]}" RUN_TAG=_ncdclos ;;
        ncddens)   fit1 ncddens A11-B1-C2-D10 1 "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_ncddens USE_DENSITY_OVERRIDE=1 ;;
        ncdreco)   for b in B14 B15 B16 B17 B18 B19; do fit1 "ncd${b}" "A11-${b}-C2-D10" 1 "" "${CD_ENV[@]}" RUN_TAG=_ncd; done ;;
        nseg4pa1)  fit4 nseg4pa1  A11-B8-C2-D10 RUN_TAG=_nsega1 D10_ALPHA_MODE_OVERRIDE=off ;;
        nlac4p)     fit4 nlac4p     A11-B13-C2-D10 RUN_TAG=_nlac ;;
        nlac4pa1)   fit4 nlac4pa1   A11-B13-C2-D10 RUN_TAG=_nlaca1 D10_ALPHA_MODE_OVERRIDE=off ;;
        # line/pwl/Kalman x (0.2 cm, calibrated drift shift). Keep RUN_TAG short: with the 24-char
        # B15/B17/B19 labels the α-on history file name is 254 bytes (limit 255).
        ndc4p)      for b in B14 B15 B16 B17 B18 B19; do fit4 "ndc4p${b}"   "A11-${b}-C2-D10" RUN_TAG=_ndc; done ;;
        ndc4pa1)    for b in B14 B15 B16 B17 B18 B19; do fit4 "ndc4pa1${b}" "A11-${b}-C2-D10" RUN_TAG=_ndca1 D10_ALPHA_MODE_OVERRIDE=off; done ;;
        # Stop-anchored line reco B20, α on, 5 seeds; chargedrift at truth with per-pixel output (seed 1).
        stop4p)     fit4 stop4p A11-B20-C2-D10 RUN_TAG=_ndc ;;
        # Line reco with R from the true stop: B21 (0.2 cm), B22 (calibrated), α on, 5 seeds each.
        trR4p)      for b in B21 B22; do fit4 "trR4p${b}" "A11-${b}-C2-D10" RUN_TAG=_ndc; done ;;
        # v2 line reco B23 (calibrated line, cathode-side end from the raw end hit), α on, 5 seeds;
        # needs reco/scripts/run_line_v2_reco.sh first.
        v2line4p)   fit4 v2line4p A11-B23-C2-D10 RUN_TAG=_ndc ;;
        # Truth straight lines B24 (chord) and B25 (line fitted through the true segments), α on,
        # 5 seeds each; needs reco/scripts/run_truth_line_reco.sh first.
        tline4p)    for b in B24 B25; do fit4 "tline4p${b}" "A11-${b}-C2-D10" RUN_TAG=_ndc; done ;;
        # B14 with Highland multiple scattering put back: B26 (extra width), B27 (scattered
        # realisation); B28 spline line reco. α on, 5 seeds each; needs reco/scripts/run_wide_line_reco.sh.
        ms4p)       for b in B26 B27 B28; do fit4 "ms4p${b}" "A11-${b}-C2-D10" RUN_TAG=_ndc; done ;;
        # Truth fitted line B25 moved by the B14 - B25 offset perpendicular to the line: B29 (y, z) part,
        # B30 x (drift) part. α on, 5 seeds each; needs reco/scripts/run_hybrid_line_reco.sh first.
        hyb4p)      for b in B29 B30; do fit4 "hyb4p${b}" "A11-${b}-C2-D10" RUN_TAG=_ndc; done ;;
        # Statistical spread at target seed 1, 4 extra runs each of exact closure α off, flow on truth
        # α on and B14 (α on). tns4p: other noise realizations of the simulated target
        # (TGT_NOISE_SEED_OVERRIDE 1-4; earlier fits are 0). shf4p: other batch orders
        # (SHUFFLE_SEED_OVERRIDE 1-4; earlier fits are 42). Tags _<c|f|b><k><n|s>.
        # Loss against the line's sideways position: 1-D 1/τ scans (9 points, ±8e-5 /µs) at target seed 1,
        # Ab/kb/eField at truth in sim and target, α on, on B25 + λ × (B14 sideways offset):
        # λ = 0 is B25, λ = 1 is B29; others from reco/scripts/run_offset_scan_samples.sh.
        oscan)      D=/sdf/data/neutrino/cyifan/dunend_train_prod/prod_mod0_mpvmpr/production_884072/job_23771825_0000/output_23771825_0000-
                    SUF=_seg_step_0.01cm_range_0.05cm_common9k_nocathode.h5
                    for lt in m1p0 m0p5 0p0 0p5 1p0 1p5 2p0; do
                        case $lt in 0p0) f=${D}truth_line_fit${SUF};; 1p0) f=${D}hybrid_line_sideways${SUF};;
                                    *) f=${D}hybrid_line_sideways_s${lt}${SUF};; esac
                        fit4s "osc${lt}" A11-B29-C2-D10 1 RUN_TAG=_os FIT_TYPE=scan TEST_NAME_OVERRIDE=scan NPAR_TAG=1par \
                            PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_1par_lt.yaml ITERATIONS_OVERRIDE=9 \
                            INPUT_FILE_SIM_OVERRIDE=$f B_LABEL_OVERRIDE=hsl_${lt} \
                            "EXTRA_FIT_ARGS=--set_target_vals lifetime ${LT_TRUTH[1]} --set_init_params Ab ${AB_TRUTH[1]} kb ${KB_TRUTH[1]} eField ${EF_TRUTH[1]} --scan_init_in_target --scan_inv_halfwidth 8e-5"
                    done ;;
        # Per-track sideways-offset nuisance (fix 1, --track_offset): a 2-D pixel-plane shift per sim
        # track, fitted with the loss gradient (per-track Adam, lr 0.01 cm, prior 0.05 cm).
        # toffval: offsets only, at fixed parameters (τ set equal in sim and target, Ab/kb/eField nominal
        # in both; 10 offset-only epochs with the step falling to 1/10, then 400 iterations: example_run
        # caps the batches at the iteration count, so fewer than ~303 would drop data), target seed 1,
        # α on. Diagnostics of what the offsets do: B29 (should move against B14's sideways offset), B25
        # (truth line), B14, B1 (true segments with flow: should stay near 0).
        toffval)    for b in B29 B25 B14 B1; do
                        dens=(); [ "$b" = B1 ] && dens=(USE_DENSITY_OVERRIDE=1)
                        fit4s "toffv${b}" "A11-${b}-C2-D10" 1 RUN_TAG=_tv TEST_NAME_OVERRIDE=toffval NPAR_TAG=1par \
                            PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_1par_lt.yaml ITERATIONS_OVERRIDE=400 "${dens[@]}" \
                            "EXTRA_FIT_ARGS=--set_target_vals lifetime ${LT_TRUTH[1]} --set_init_params lifetime ${LT_TRUTH[1]} --track_offset --track_offset_prefit_epochs 10"
                    done ;;
        # toff4p: 4-par fits, 5 seeds, with the offsets (10 offset-only epochs first, ~1 h) on B29, B14
        # and flow on truth (α on; the reco part is taken against this one).
        toff4p)     TOFF="EXTRA_FIT_ARGS=--track_offset --track_offset_prefit_epochs 10"
                    fit4 toff4pB29 A11-B29-C2-D10 RUN_TAG=_to "$TOFF"
                    fit4 toff4pB14 A11-B14-C2-D10 RUN_TAG=_to "$TOFF"
                    fit4 toff4pB1  A11-B1-C2-D10  RUN_TAG=_tof USE_DENSITY_OVERRIDE=1 "$TOFF" ;;
        # mix4p (fix 2): no position fitted; the marginal LLHD is averaged over fixed sideways shifts of
        # every track (quadrature rule MIX_RULE, Gaussian width MIX_SIGMA cm; B29 - B25 per-track shift
        # rms 0.036 cm across, 0.030 cm along the track). One simulation per copy: ~K x slower.
        # 2d4 runs ~10.5 s/it in the first pass (targets built) and ~8.5 s/it after: ~24.5 h, so 48 h limit.
        mix4p)      MIX="EXTRA_FIT_ARGS=--shift_marginal ${MIX_RULE:-2d4} --shift_marginal_sigma ${MIX_SIGMA:-0.033}"
                    fit4 mix4pB29 A11-B29-C2-D10 RUN_TAG=_mx SBATCH_TIMELIMIT=2-00:00:00 "$MIX"
                    fit4 mix4pB14 A11-B14-C2-D10 RUN_TAG=_mx SBATCH_TIMELIMIT=2-00:00:00 "$MIX"
                    fit4 mix4pB1  A11-B1-C2-D10  RUN_TAG=_mxf SBATCH_TIMELIMIT=2-00:00:00 USE_DENSITY_OVERRIDE=1 "$MIX" ;;
        # toff4pt / toffvalt: fix 1 with a tighter offset prior (TOFF_PRIOR cm, default 0.025; toff4p used 0.05).
        # Slice-sum loss (per-track 2 µs drift-slice charge sums, blind to sideways position):
        # B14, flow on truth α on, and the α-off benchmarks (exact closure, flow on truth).
        ss4p)       SS=(D10_METRIC_OVERRIDE=slice_sum D10_TBIN_OVERRIDE=${SS_TBIN:-20})
                    fit4 ss4pB14  A11-B14-C2-D10 RUN_TAG=_ss    "${SS[@]}"
                    fit4 ss4pf    A11-B1-C2-D10  RUN_TAG=_ssf   "${SS[@]}" USE_DENSITY_OVERRIDE=1
                    fit4 ss4pfa1  A11-B1-C2-D10  RUN_TAG=_ssfa1 "${SS[@]}" USE_DENSITY_OVERRIDE=1 D10_ALPHA_MODE_OVERRIDE=off
                    fit4 ss4pca1  A11-B1-C2-D10  RUN_TAG=_ssca1 "${SS[@]}" D10_ALPHA_MODE_OVERRIDE=off ;;
        toff4pt)    TOFF="EXTRA_FIT_ARGS=--track_offset --track_offset_prior ${TOFF_PRIOR:-0.025} --track_offset_prefit_epochs 10"
                    fit4 toffpB29 A11-B29-C2-D10 RUN_TAG=_tp25 "$TOFF"
                    fit4 toffpB14 A11-B14-C2-D10 RUN_TAG=_tp25 "$TOFF"
                    fit4 toffpB1  A11-B1-C2-D10  RUN_TAG=_tpf25 USE_DENSITY_OVERRIDE=1 "$TOFF" ;;
        toffvalt)   for b in B29 B25 B14 B1; do
                        dens=(); [ "$b" = B1 ] && dens=(USE_DENSITY_OVERRIDE=1)
                        fit4s "toffvp${b}" "A11-${b}-C2-D10" 1 RUN_TAG=_tv25 TEST_NAME_OVERRIDE=toffval NPAR_TAG=1par \
                            PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_1par_lt.yaml ITERATIONS_OVERRIDE=400 "${dens[@]}" \
                            "EXTRA_FIT_ARGS=--set_target_vals lifetime ${LT_TRUTH[1]} --set_init_params lifetime ${LT_TRUTH[1]} --track_offset --track_offset_prior ${TOFF_PRIOR:-0.025} --track_offset_prefit_epochs 10"
                    done ;;
        tns4p)      for k in 1 2 3 4; do
                        fit4s "tns${k}c" A11-B1-C2-D10  1 RUN_TAG=_c${k}n TGT_NOISE_SEED_OVERRIDE=$k D10_ALPHA_MODE_OVERRIDE=off
                        fit4s "tns${k}f" A11-B1-C2-D10  1 RUN_TAG=_f${k}n TGT_NOISE_SEED_OVERRIDE=$k USE_DENSITY_OVERRIDE=1
                        fit4s "tns${k}b" A11-B14-C2-D10 1 RUN_TAG=_b${k}n TGT_NOISE_SEED_OVERRIDE=$k
                    done ;;
        shf4p)      for k in 1 2 3 4; do
                        fit4s "shf${k}c" A11-B1-C2-D10  1 RUN_TAG=_c${k}s SHUFFLE_SEED_OVERRIDE=$k D10_ALPHA_MODE_OVERRIDE=off
                        fit4s "shf${k}f" A11-B1-C2-D10  1 RUN_TAG=_f${k}s SHUFFLE_SEED_OVERRIDE=$k USE_DENSITY_OVERRIDE=1
                        fit4s "shf${k}b" A11-B14-C2-D10 1 RUN_TAG=_b${k}s SHUFFLE_SEED_OVERRIDE=$k
                    done ;;
        # Loss with only hits of Q >= 10 ke (D10_QMIN_OVERRIDE): the α-off truth benchmarks, flow on
        # truth with α on (for the reco part) and B14, 5 seeds each. The cut is in the file names
        # as sQ5q10 (B14 keeps RUN_TAG _ndc: its name is 254 bytes).
        qcut4p)     fit4 qclos4pa1 A11-B1-C2-D10  RUN_TAG=_qclosa1 D10_QMIN_OVERRIDE=10 D10_ALPHA_MODE_OVERRIDE=off
                    fit4 qdens4pa1 A11-B1-C2-D10  RUN_TAG=_qdensa1 D10_QMIN_OVERRIDE=10 D10_ALPHA_MODE_OVERRIDE=off USE_DENSITY_OVERRIDE=1
                    fit4 qdens4p   A11-B1-C2-D10  RUN_TAG=_qdens   D10_QMIN_OVERRIDE=10 USE_DENSITY_OVERRIDE=1
                    fit4 qB14_4p   A11-B14-C2-D10 RUN_TAG=_ndc     D10_QMIN_OVERRIDE=10 ;;
        ncpB20)     fit1 ncpB20 A11-B20-C2-D10 1 "" "${CD_ENV[@]}" RUN_TAG=_ncp LARND_CD_PIXELS=1 ;;
        # 6-par (eField, τ, Ab, kb, tran_diff, long_diff), α on: line reco with the 0.2 cm shift and its references.
        d6line)     fit4 d6line A11-B14-C2-D10 NPAR_TAG=6par PARAMS_OVERRIDE=optimize/scripts/param_list_A11-B14-C2-D10_6par.yaml RUN_TAG=_d6 ;;
        d6clos)     fit4 d6clos A11-B1-C2-D10  NPAR_TAG=6par PARAMS_OVERRIDE=optimize/scripts/param_list_A11-B14-C2-D10_6par.yaml RUN_TAG=_d6clos ;;
        d6dens)     fit4 d6dens A11-B1-C2-D10  NPAR_TAG=6par PARAMS_OVERRIDE=optimize/scripts/param_list_A11-B14-C2-D10_6par.yaml RUN_TAG=_d6dens USE_DENSITY_OVERRIDE=1 ;;
        # chargedrift with per-pixel output (LARND_CD_PIXELS=1), seed 1, at truth: within-track reco vs flow charge.
        ncpix)      fit1 ncpclos A11-B1-C2-D10 1 "" "${CD_ENV[@]}" RUN_TAG=_ncpclos LARND_CD_PIXELS=1
                    fit1 ncpdens A11-B1-C2-D10 1 "" "${CD_ENV[@]}" RUN_TAG=_ncpdens USE_DENSITY_OVERRIDE=1 LARND_CD_PIXELS=1
                    for b in B14 B15 B16 B17 B18 B19; do fit1 "ncp${b}" "A11-${b}-C2-D10" 1 "" "${CD_ENV[@]}" RUN_TAG=_ncp LARND_CD_PIXELS=1; done ;;
        c6clos4p)   fit4 c6clos4p   A12-B1-C2-D10 RUN_TAG=_c6clos ;;
        c6clos4pa1) fit4 c6clos4pa1 A12-B1-C2-D10 RUN_TAG=_c6closa1 D10_ALPHA_MODE_OVERRIDE=off ;;
        c6dens4p)   fit4 c6dens4p   A12-B1-C2-D10 RUN_TAG=_c6dens USE_DENSITY_OVERRIDE=1 ;;
        c6dens4pa1) fit4 c6dens4pa1 A12-B1-C2-D10 RUN_TAG=_c6densa1 USE_DENSITY_OVERRIDE=1 D10_ALPHA_MODE_OVERRIDE=off ;;
        c6seg4p)    fit4 c6seg4p    A12-B8-C2-D10 RUN_TAG=_c6seg ;;
        c6seg4pa1)  fit4 c6seg4pa1  A12-B8-C2-D10 RUN_TAG=_c6sega1 D10_ALPHA_MODE_OVERRIDE=off ;;
        # ax4p: A13 = A11 without the pixel-axis-aligned tracks (no-fit check: they carry ~60 % of the
        # reco-part τ bias). B14, the α-on floor reference (flow on truth α on) and the α-off benchmarks.
        ax4p)       fit4 ax4pB14  A13-B14-C2-D10 RUN_TAG=_ax
                    fit4 ax4pf    A13-B1-C2-D10  RUN_TAG=_axf   USE_DENSITY_OVERRIDE=1
                    fit4 ax4pfa1  A13-B1-C2-D10  RUN_TAG=_axfa1 USE_DENSITY_OVERRIDE=1 D10_ALPHA_MODE_OVERRIDE=off
                    fit4 ax4pca1  A13-B1-C2-D10  RUN_TAG=_axca1 D10_ALPHA_MODE_OVERRIDE=off ;;
        # jit4p: B31 (B14 moved sideways uniformly over one pixel pitch), with the normal loss and with the
        # position-blind slice-sum loss (references: ndens4p and ss4pf).
        jit4p)      fit4 jit4pB31  A11-B31-C2-D10 RUN_TAG=_jt
                    fit4 jitss4p   A11-B31-C2-D10 RUN_TAG=_jtss D10_METRIC_OVERRIDE=slice_sum D10_TBIN_OVERRIDE=${SS_TBIN:-20} ;;
        # lrchk: no-fit linear response. B25 (truth fitted line) with ±shifts of every fitted parameter gives
        # the Jacobian of the per-track drift-slice charges; B14 and B31 at the target give the mismatch.
        # Per-track slices of 20 ticks (LARND_CD_SLICE_TICKS). LR_SEEDS: target seeds (default 1-25).
        lrchk)      cd4 lrB25 A11-B25-C2-D10 "${LR_SEEDS:-1-25}" "$LR_SHIFTS" RUN_TAG=_lr LARND_CD_SLICE_TICKS=20
                    cd4 lrB14 A11-B14-C2-D10 "${LR_SEEDS:-1-25}" " --diag_inv_lifetime_shifts 0" RUN_TAG=_lr LARND_CD_SLICE_TICKS=20
                    cd4 lrB29 A11-B29-C2-D10 "1-5" " --diag_inv_lifetime_shifts 0" RUN_TAG=_lr LARND_CD_SLICE_TICKS=20
                    cd4 lrB31 A11-B31-C2-D10 "1-5" " --diag_inv_lifetime_shifts 0" RUN_TAG=_lr LARND_CD_SLICE_TICKS=20 ;;
        # axcd: the same on A13 (seed 1), to check the cut removes the predicted part.
        axcd)       cd4 axcdB25 A13-B25-C2-D10 1 "$LR_SHIFTS" RUN_TAG=_lr LARND_CD_SLICE_TICKS=20
                    cd4 axcdB14 A13-B14-C2-D10 1 " --diag_inv_lifetime_shifts 0" RUN_TAG=_lr LARND_CD_SLICE_TICKS=20 ;;
        *) echo "unknown arm: $arm" >&2; exit 2 ;;
    esac
done
echo "run dir: $RUN_DIR"
