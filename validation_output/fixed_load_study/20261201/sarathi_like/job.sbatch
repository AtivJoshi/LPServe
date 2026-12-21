#!/bin/bash -l
# Fixed-load study, steps 1-2 of the Sarathi-like LP plan
# (docs/plans/fixed_load_service_milestone.md, "Bringing LP's service close to
# Sarathi"). Frozen: chunk 256, max_num_seqs 64, 8 req/s, first-token target
# 336 ms, gap target 104 ms. Submit from the Mac:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/fixed_load_sarathi_like.sbatch
#
# Arms: Sarathi; Sarathi with a busy wait matching LP planning time (4.1 ms
# full cache, 5.3 ms at 690 blocks, 6.1 ms at 517: the means measured by the
# evaluation and eviction jobs); the tuned LP arm (rho = 1, boost off);
# tuned LP with oldest-first prompt order (eps = 1/1024); the same with the
# admission reserve r = 0.5 and r = 1 block per resident; Sarathi with r = 1.
# Cache: profiled full cache (reserve arms omitted), 690 and 517 blocks.
# Seeds 101-103, arm order rotated per seed.
#SBATCH --job-name=lpserve-fixed-load-sarathi-like
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --time=04:00:00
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
oldest=("${tuned[@]}" --age-order-step 0.0009765625)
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
    if (( code != 0 )); then
        failures=$((failures + 1))
        tail -n 40 "$run_dir/runs/$label.log" > "$run_dir/summary/$label.log-tail.txt"
    fi
}

arm() {  # arm name, seed, cache label, delay ms, then cache arguments
    local name=$1 seed=$2 cache=$3 delay=$4
    shift 4
    local tag="${cache}_s${seed}"
    case $name in
    sarathi) run "sarathi_$tag" --policy sarathi --seed "$seed" "$@" ;;
    sarathi_delay) run "sarathi_delay_$tag" --policy sarathi --seed "$seed" \
        --schedule-delay-ms "$delay" "$@" ;;
    sarathi_r1) run "sarathi_r1_$tag" --policy sarathi --seed "$seed" \
        --reserve-blocks-per-resident 1 "$@" ;;
    lp_tuned) run "lp_tuned_$tag" "${tuned[@]}" --seed "$seed" "$@" ;;
    lp_oldest) run "lp_oldest_$tag" "${oldest[@]}" --seed "$seed" "$@" ;;
    lp_oldest_r05) run "lp_oldest_r05_$tag" "${oldest[@]}" --seed "$seed" \
        --reserve-blocks-per-resident 0.5 "$@" ;;
    lp_oldest_r1) run "lp_oldest_r1_$tag" "${oldest[@]}" --seed "$seed" \
        --reserve-blocks-per-resident 1 "$@" ;;
    esac
}

rotate() {  # seed, cache label, delay ms, arm list..., then -- cache arguments
    local seed=$1 cache=$2 delay=$3
    shift 3
    local arms=()
    while [[ $1 != -- ]]; do arms+=("$1"); shift; done
    shift
    local n=${#arms[@]} start=$(( (seed - 101) * 2 ))
    for ((i = 0; i < n; i++)); do
        arm "${arms[$(( (start + i) % n ))]}" "$seed" "$cache" "$delay" "$@"
    done
}

full_arms=(sarathi sarathi_delay lp_tuned lp_oldest)
pressure_arms=(sarathi sarathi_delay sarathi_r1 lp_tuned lp_oldest
               lp_oldest_r05 lp_oldest_r1)
for seed in 101 102 103; do
    rotate "$seed" full 4.1 "${full_arms[@]}" --
done
for blocks in 690 517; do
    delay=$([[ $blocks == 690 ]] && echo 5.3 || echo 6.1)
    for seed in 101 102 103; do
        rotate "$seed" "b$blocks" "$delay" "${pressure_arms[@]}" -- \
            --num-gpu-blocks "$blocks"
    done
done

printf 'failures=%s\n' "$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
