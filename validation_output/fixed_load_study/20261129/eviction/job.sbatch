#!/bin/bash -l
# Fixed-load study, eviction comparison (docs/plans/fixed_load_service_milestone.md,
# "Eviction study"). Frozen: chunk 256, max_num_seqs 64, 8 req/s, first-token
# target 336 ms, gap target 104 ms. The shared stop rule counts outputs across
# recomputation, so every arm does the same work. Submit from the Mac:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/fixed_load_eviction.sbatch
#
# Arms: Sarathi; tuned LP (rho = 1, boost off, penalty 1); tuned LP with the
# P07 penalty 1 + kappa * L_i, kappa = 1/256. Cache: 690 and 517 blocks (80%
# and 60% of Sarathi's seed-101 full-cache peak of 862). Seeds 101-103, with
# the arm order rotated per seed. LP runs keep every 50th problem.
#SBATCH --job-name=lpserve-fixed-load-evict
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --time=02:00:00
#SBATCH --no-requeue

set -eo pipefail
run_dir=${1:?Missing run directory}
expected_commit=${2:?Missing commit}
cd "$HOME/LPServe"

commit=$(git rev-parse HEAD)
status=$(git status --porcelain)
if [[ "$commit" != "$expected_commit" || -n "$status" ]]; then
    printf 'Expected a clean Unity checkout at %s, found %s\n' "$expected_commit" "$commit" >&2
    exit 1
fi

model=/home/atjoshi_umass_edu/.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6
[[ -f "$model/config.json" && -f "$model/model.safetensors" ]] || {
    echo "Missing TinyLlama snapshot at $model" >&2
    exit 1
}

module purge
module load uri/main Python/3.10.8-GCCcore-12.2.0 CUDA/12.1.1
source ./env/bin/activate
export RAY_ADDRESS=local PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD" WANDB_MODE=disabled

{
    printf 'job=%s\ncommit=%s\nnode=%s\nmodel=%s\n' "${SLURM_JOB_ID:?}" "$commit" "$(hostname)" "$model"
    module -t list 2>&1
    python -c "import sys, torch; print(sys.executable, torch.__version__, torch.version.cuda); assert torch.cuda.device_count() == 1 and 'A16' in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)"
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
} | tee "$run_dir/summary/runtime.txt"

frozen=(--chunk-size 256 --max-num-seqs 64 --rate 8
        --ttft-target 0.336 --tbt-target 0.104 --allow-preemption)
tuned=(--policy lp --prompt-tokens-per-decode 256 --no-boost)
failures=0

run() {  # label, then driver arguments
    local label=$1
    shift
    local out="$run_dir/runs/$label"
    mkdir -p "$run_dir/runs"
    echo "== $label: $*" | tee -a "$run_dir/summary/commands.txt"
    set +e
    timeout 1200 python -B scripts/fixed_load_study.py "$@" "${frozen[@]}" \
        --model-path "$model" --output-dir "$out" > "$run_dir/runs/$label.log" 2>&1
    local code=$?
    set -e
    ray stop > /dev/null 2>&1 || true
    printf '%s exit=%s\n' "$label" "$code" | tee -a "$run_dir/summary/exit-codes.txt"
    [[ -f "$out/summary.json" ]] && cp "$out/summary.json" "$run_dir/summary/$label.summary.json"
    [[ -f "$out/per_request.json" ]] && cp "$out/per_request.json" "$run_dir/summary/$label.per_request.json"
    if (( code != 0 )); then
        failures=$((failures + 1))
        tail -n 40 "$run_dir/runs/$label.log" > "$run_dir/summary/$label.log-tail.txt"
    fi
}

arm() {  # arm name, seed, blocks
    case $1 in
    sarathi) run "sarathi_b$3_s$2" --policy sarathi --seed "$2" --num-gpu-blocks "$3" ;;
    lp) run "lp_tuned_b$3_s$2" "${tuned[@]}" --seed "$2" --num-gpu-blocks "$3" \
        --save-problems-every 50 ;;
    lp_penalty) run "lp_penalty_b$3_s$2" "${tuned[@]}" --seed "$2" \
        --num-gpu-blocks "$3" --discard-penalty-per-token 0.00390625 \
        --save-problems-every 50 ;;
    esac
}

for blocks in 690 517; do
    for a in sarathi lp lp_penalty; do arm "$a" 101 "$blocks"; done
    for a in lp lp_penalty sarathi; do arm "$a" 102 "$blocks"; done
    for a in lp_penalty sarathi lp; do arm "$a" 103 "$blocks"; done
done

printf 'failures=%s\n' "$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
