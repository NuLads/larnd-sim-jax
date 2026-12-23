#!/bin/bash
# Submit the lifetime-bias / fit-noise tests, one knob per arm, each against
# the _basesync baseline (A2-B5-C2-D10, PreAdam, 15k it, tgtsd1..5, speed
# flags on). Run from the repo root on S3DF in a login shell:
#     bash optimize/scripts/submit_bias_noise_tests.sh [arm ...]
# With no arguments every arm is submitted. Arms:
#     scan   1-D lifetime scan at truth, all 406 batches, seeds 1 and 5
#     pb     D10 α per batch instead of per track            (RUN_TAG _xpb)
#     sp     between-track slope penalty, weight 1.0         (RUN_TAG _xsp)
#     prod   D10 metric marginal_llhd_prod                   (RUN_TAG _xprod)
#     sq8    D10 σ_Q = 8 ke                                  (RUN_TAG _xsq8)
#     inv    sigmoid acts on 1/τ instead of τ                (RUN_TAG _xinv)
#     lrd    10k iterations; LR held at peak to it 7k, then exp decay to 1% at 10k (RUN_TAG _xlrd)
#     fix2p  (only when named) fit eField + τ only; Ab, kb held at each seed's
#            target values in sim and target; lrd schedule, 10k (RUN_TAG _xfix)
#     fix1p  (only when named) fit τ only; Ab, kb, eField held at each seed's
#            target values, τ target set explicitly; lrd schedule, 10k (RUN_TAG _xfix1)
#     fix1pa1  (only when named) as fix1p with the per-track α switched off
#            (α ≡ 1, D10_ALPHA_MODE_OVERRIDE=off)                  (RUN_TAG _xfix1a1)
#     chgdrift (only when named) no fit: target vs sim charge per drift tick at
#            the fix1p truth, sim also at 1/τ shifted by −1.9e-5 and +4.0e-5 µs⁻¹
#            (fit_type chargedrift, test_name chargedrift)           (RUN_TAG _xcd)
#     chgclos  (only when named) chgdrift with truth segments as the sim input
#            (A2-B1, flow dE/dx forced on as in the target), seeds 1-5 (RUN_TAG _xcdclos)
#     reco1p   (only when named) τ-only fit, Ab, kb, eField at truth, on each
#            common-track reco input A10-{B8,B9,B10}, seeds 1-5     (RUN_TAG _xseg1)
#     recocd   (only when named) chgdrift on A10-{B8,B9,B10}, seed 1  (RUN_TAG _xcd)
#
# Overrides go through the environment with --export=ALL (values containing
# commas, like the LR JSON, cannot go through --export=VAR=value). The CLI
# --export also replaces start_fit_ABCD.sh's own "LABEL_SUFFIX=_arm0"
# directive, so the LARND_* speed flags stay on, as in the _basesync run.
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
SHA=$(git rev-parse --short HEAD)
RUN_DIR="remote_runs/$(date +%Y%m%d-%H%M%S)_${SHA}_biasnoise"
mkdir -p "$RUN_DIR" logs/fit_noise logs/scan
ARMS=("$@")
[ ${#ARMS[@]} -gt 0 ] || ARMS=(scan pb sp prod sq8 inv lrd)

LRD_KW='{"decay_rate": 0.01, "init_value": 0, "warmup_steps": 1000, "transition_steps": 3000, "transition_begin": 6000, "staircase": false}'

submit_fit() {  # <arm> <VAR=value>...
    local arm=$1; shift
    local job
    job=$(env -u LABEL_SUFFIX CONFIG=A2-B5-C2-D10 "$@" \
          sbatch --parsable --export=ALL --job-name="fit_${arm}" \
                 --output="$RUN_DIR/${arm}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    printf '%-5s %-10s %s\n' "$arm" "$job" "$*" | tee -a "$RUN_DIR/jobs.txt"
}

{ echo "commit: $SHA"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "date: $(date "+%Y-%m-%dT%H:%M:%S%z")"; } > "$RUN_DIR/meta.txt"

# Targets drawn by the 4-par fits (tgtsd1..5). eField and τ come out the same
# in the 2-par fit because they are the first two draws in both param lists.
AB_TRUTH=(x 0.7800114374817345 0.834966247787871 0.8090904738912944 0.8772684359964884 0.8006719155339427)
KB_TRUTH=(x 0.0490699771789552 0.05305967177854831 0.055324828155929894 0.06144447981023095 0.06755832723813765)
EF_TRUTH=(x 0.4917022004702574 0.4935994902142004 0.5050797902574575 0.5467029839013677 0.47219931710897395)
LT_TRUTH=(x 1856.7463349169636 259.6303332041501 1828.739992021641 1458.6341731041614 2202.6843042079654)

# τ-only job with Ab, kb, eField held at the seed's truth in sim and target and
# the τ target set explicitly (fix1p setup); 10k iterations, lrd schedule.
#     submit_truth <arm> <CONFIG> <seed> "<extra example_run args>" [VAR=value ...]
submit_truth() {
    local arm=$1 cfg=$2 sd=$3 diag=$4; shift 4
    local job
    job=$(env -u LABEL_SUFFIX CONFIG="$cfg" NPAR_TAG=1par "$@" \
          PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_1par_lt.yaml \
          "EXTRA_FIT_ARGS=--set_params Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]} eField ${EF_TRUTH[$sd]} --set_target_vals lifetime ${LT_TRUTH[$sd]}${diag}" \
          ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" \
          sbatch --parsable --export=ALL --array="$sd" --job-name="fit_${arm}" \
                 --output="$RUN_DIR/${arm}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    printf '%-8s %-10s %s\n' "$arm" "$job" "$cfg seed $sd Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]} eField ${EF_TRUTH[$sd]} tau ${LT_TRUTH[$sd]}" | tee -a "$RUN_DIR/jobs.txt"
}
CD_DIAG=" --diag_inv_lifetime_shifts 0,-1.9e-5,4.0e-5"
CD_ENV=(FIT_TYPE=chargedrift TEST_NAME_OVERRIDE=chargedrift)

for arm in "${ARMS[@]}"; do
    case "$arm" in
        scan)
            job=$(sbatch --parsable --export=ALL --output="$RUN_DIR/scan-%A_%a.out" \
                  optimize/scripts/scan_1d_lifetime.sh </dev/null)
            printf '%-5s %-10s %s\n' scan "$job" "seeds 1,5" | tee -a "$RUN_DIR/jobs.txt" ;;
        pb)   submit_fit pb   RUN_TAG=_xpb   D10_ALPHA_MODE_OVERRIDE=per_batch ;;
        sp)   submit_fit sp   RUN_TAG=_xsp   SLOPE_PENALTY_WEIGHT_OVERRIDE=1.0 ;;
        prod) submit_fit prod RUN_TAG=_xprod D10_METRIC_OVERRIDE=marginal_llhd_prod ;;
        sq8)  submit_fit sq8  RUN_TAG=_xsq8  D10_SIGMA_Q_OVERRIDE=8.0 ;;
        inv)  submit_fit inv  RUN_TAG=_xinv  LARND_FIT_INVERSE_PARAMS=lifetime ;;
        lrd)  submit_fit lrd  RUN_TAG=_xlrd  ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" ;;
        fix2p)
            for sd in 1 2 3 4 5; do
                job=$(env -u LABEL_SUFFIX CONFIG=A2-B5-C2-D10 RUN_TAG=_xfix NPAR_TAG=2par \
                      PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_2par_eF_lt.yaml \
                      "EXTRA_FIT_ARGS=--set_params Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]}" \
                      ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" \
                      sbatch --parsable --export=ALL --array="$sd" --job-name=fit_fix2p \
                             --output="$RUN_DIR/fix2p-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
                printf '%-5s %-10s %s\n' fix2p "$job" "seed $sd Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]}" | tee -a "$RUN_DIR/jobs.txt"
            done ;;
        fix1p)
            for sd in 1 2 3 4 5; do
                job=$(env -u LABEL_SUFFIX CONFIG=A2-B5-C2-D10 RUN_TAG=_xfix1 NPAR_TAG=1par \
                      PARAMS_OVERRIDE=optimize/scripts/param_list_A2-B5-C2-D10_1par_lt.yaml \
                      "EXTRA_FIT_ARGS=--set_params Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]} eField ${EF_TRUTH[$sd]} --set_target_vals lifetime ${LT_TRUTH[$sd]}" \
                      ITERATIONS_OVERRIDE=10000 "LR_KW_OVERRIDE=$LRD_KW" \
                      sbatch --parsable --export=ALL --array="$sd" --job-name=fit_fix1p \
                             --output="$RUN_DIR/fix1p-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
                printf '%-5s %-10s %s\n' fix1p "$job" "seed $sd Ab ${AB_TRUTH[$sd]} kb ${KB_TRUTH[$sd]} eField ${EF_TRUTH[$sd]} tau ${LT_TRUTH[$sd]}" | tee -a "$RUN_DIR/jobs.txt"
            done ;;
        fix1pa1)
            for sd in 1 2 3 4 5; do submit_truth fix1pa1 A2-B5-C2-D10 "$sd" "" RUN_TAG=_xfix1a1 D10_ALPHA_MODE_OVERRIDE=off; done ;;
        chgdrift)
            for sd in 1 2 3 4 5; do submit_truth chgdrift A2-B5-C2-D10 "$sd" "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_xcd; done ;;
        chgclos)
            for sd in 1 2 3 4 5; do submit_truth chgclos A2-B1-C2-D10 "$sd" "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_xcdclos USE_DENSITY_OVERRIDE=1; done ;;
        reco1p)
            for b in B8 B9 B10; do
                for sd in 1 2 3 4 5; do submit_truth "r1p${b}" "A10-${b}-C2-D10" "$sd" "" RUN_TAG=_xseg1; done
            done ;;
        recocd)
            for b in B8 B9 B10; do submit_truth "rcd${b}" "A10-${b}-C2-D10" 1 "$CD_DIAG" "${CD_ENV[@]}" RUN_TAG=_xcd; done ;;
        *) echo "unknown arm: $arm" >&2; exit 2 ;;
    esac
done
echo "run dir: $RUN_DIR"
