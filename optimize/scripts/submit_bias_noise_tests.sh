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
        *) echo "unknown arm: $arm" >&2; exit 2 ;;
    esac
done
echo "run dir: $RUN_DIR"
