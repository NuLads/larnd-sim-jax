#!/bin/bash
# Segment-refit comparison: straight-line vs piecewise-linear vs Kalman reco
# as the sim input, all on the same 9,134 proton tracks (A10 truth target).
# Run from the repo root on S3DF in a login shell:
#     bash optimize/scripts/submit_segment_refit.sh [B8 B9 B10]
# Arms (each a 5-seed array, tgtsd1..5, A10-<B>-C2-D10, 4 par, PreAdam,
# start_fit_ABCD.sh defaults: 10k iterations, LR hold then decay to 1 % over
# 7k -> 10k, speed flags on):
#     B8   straight-line reco       (B5 input restricted to the common tracks)
#     B9   piecewise-linear reco    (B6 input restricted to the common tracks)
#     B10  Kalman-smoother reco     (B7 input restricted to the common tracks)
# Inputs are made by optimize/scripts/make_common_reco_inputs.py.
#
# --export=ALL with LABEL_SUFFIX unset keeps the LARND_* speed flags on (the
# CLI --export replaces start_fit_ABCD.sh's own "LABEL_SUFFIX=_arm0" line).
set -euo pipefail

cd "$(git rev-parse --show-toplevel)"
SHA=$(git rev-parse --short HEAD)
RUN_DIR="remote_runs/$(date +%Y%m%d-%H%M%S)_${SHA}_segrefit"
mkdir -p "$RUN_DIR" logs/fit_noise
ARMS=("$@")
[ ${#ARMS[@]} -gt 0 ] || ARMS=(B8 B9 B10)

{ echo "commit: $SHA"; echo "branch: $(git rev-parse --abbrev-ref HEAD)"; echo "date: $(date "+%Y-%m-%dT%H:%M:%S%z")"; } > "$RUN_DIR/meta.txt"

for b in "${ARMS[@]}"; do
    case "$b" in
        B8|B9|B10) ;;
        *) echo "unknown arm: $b" >&2; exit 2 ;;
    esac
    cfg="A10-${b}-C2-D10"
    job=$(env -u LABEL_SUFFIX CONFIG="$cfg" RUN_TAG=_xseg \
          sbatch --parsable --export=ALL --job-name="fit_${b}" \
                 --output="$RUN_DIR/${b}-%A_%a.out" optimize/scripts/start_fit_ABCD.sh </dev/null)
    printf '%-4s %-10s %s\n' "$b" "$job" "$cfg" | tee -a "$RUN_DIR/jobs.txt"
done
echo "run dir: $RUN_DIR"
