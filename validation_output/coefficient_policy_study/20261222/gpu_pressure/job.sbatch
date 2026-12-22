#!/bin/bash -l
# Coefficient-policy milestone: cache-pressure diagnostic (900 blocks,
# preemption allowed), all arms in one job on one A16. Kept apart from the
# ample-cache comparison. Do not run it on a node where another LPServe job
# of the same user runs: ``ray stop`` there ends this job's Ray processes too.
#   bash scripts/unity-smoke.sh submit "$revision" scripts/coefficient_policy_pressure.sbatch
#SBATCH --job-name=lpserve-coefficient-pressure
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --exclude=gpu051
#SBATCH --time=00:40:00
#SBATCH --no-requeue

set -eo pipefail
run_dir=${1:?Missing run directory}
expected_commit=${2:?Missing commit}
cd "$HOME/LPServe"
[[ "$(git rev-parse HEAD)" == "$expected_commit" ]] || {
    echo "Expected $expected_commit, found $(git rev-parse HEAD)" >&2; exit 1; }
module purge
module load uri/main Python/3.10.8-GCCcore-12.2.0 CUDA/12.1.1
source ./env/bin/activate
set -u
export RAY_ADDRESS=local PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD" WANDB_MODE=disabled
model=$HOME/.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6
out="$run_dir/runs"
mkdir -p "$out"
{ echo "commit=$expected_commit node=$(hostname) job=$SLURM_JOB_ID"
  nvidia-smi --query-gpu=name,uuid,driver_version --format=csv
} | tee "$run_dir/summary/runtime.txt"

collect() {
    (cd "$run_dir" && find runs -name summary.json -o -name per_request.json \
        | sort | tar -czf summary/runs.tar.gz -T -) || true
}
trap collect EXIT

slo='{"decode_rule":"critical","batch_estimate":"prefill","graded":false,"offset":2.5,"prefill_order":"remaining"}'
sarathi=(--policy sarathi)
slai_5_spf=(--policy slai --slai-offset 5)
lp_sarathi_like=(--policy lp --prompt-tokens-per-decode 256 --no-boost
    --age-order-step 0.0009765625 --reserve-blocks-per-resident 1)
slo_remaining=(--policy lp --slo-policy "$slo")
slo_arrival=(--policy lp --slo-policy "${slo/remaining/arrival}")
slo_remaining_reserve=("${slo_remaining[@]}" --reserve-blocks-per-resident 1)

failures=0
arms=(sarathi slai_5_spf lp_sarathi_like slo_remaining slo_arrival slo_remaining_reserve)
for seed in 201 202; do
    for arm in "${arms[@]}"; do
        declare -n options=$arm
        label="${arm}__pressure900__s$seed"
        code=0
        timeout 600 python -B scripts/fixed_load_study.py --chunk-size 256 \
            --max-num-seqs 128 --num-requests 200 --seed "$seed" \
            --prompt-range 64 768 --output-range 64 256 --rate 5.5 \
            --target-group tight:0.5:0.4:0.1 --target-group relaxed:0.5:0.4:0.5 \
            --num-gpu-blocks 900 --allow-preemption "${options[@]}" \
            --model-path "$model" --output-dir "$out/$label" \
            > "$out/$label.log" 2>&1 || code=$?
        echo "$label exit=$code" | tee -a "$run_dir/summary/exit-codes.txt"
        if (( code != 0 )); then
            failures=$((failures + 1)); tail -n 20 "$out/$label.log"
        fi
    done
done
python -B scripts/coefficient_policy_pool.py "$out" \
    --output "$run_dir/summary/pressure.json" 2>&1 | tee "$run_dir/summary/pressure.txt"
echo "failures=$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
