#!/bin/bash -l
# Coefficient-policy milestone: smoke, calibration, and frozen evaluation in
# one job on one A16 (scripts/coefficient_policy_gpu.sh).
# Submit from the Mac:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/coefficient_policy.sbatch
#SBATCH --job-name=lpserve-coefficient-policy
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --time=05:00:00
#SBATCH --no-requeue

set -eo pipefail
run_dir=${1:?Missing run directory}
expected_commit=${2:?Missing commit}
cd "$HOME/LPServe"
[[ "$(git rev-parse HEAD)" == "$expected_commit" ]] || {
    echo "Expected $expected_commit, found $(git rev-parse HEAD)" >&2; exit 1; }
out="$run_dir/study"

collect() {  # compact evidence, also after a failure
    local f d
    for f in "$out"/*.txt "$out"/*.json; do
        [[ -f "$f" ]] && cp "$f" "$run_dir/summary/"
    done
    if [[ -d "$out/runs" ]]; then
        # failed/ exists only after a failed run; naming it when absent made
        # find, and so the whole job, exit 1 (job 3536064).
        (cd "$out" && mkdir -p failed \
            && find runs failed -name summary.json -o -name per_request.json \
            | sort | tar -czf "$run_dir/summary/runs.tar.gz" -T -)
    fi
    return 0
}
trap collect EXIT

for stage in smoke calibrate evaluate; do
    # A repeat skips passed runs and redoes failed ones.
    bash scripts/coefficient_policy_gpu.sh "$stage" "$out" \
        || bash scripts/coefficient_policy_gpu.sh "$stage" "$out"
done
echo "all stages passed" | tee "$run_dir/summary/benchmark-evidence.txt"
