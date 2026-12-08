#!/bin/bash -l
# Fixed-load study: GPU planning-time comparison after the planning-time
# changes of 2026-12-08 (docs/plans/fixed_load_service_milestone.md,
# "Planning-time changes"). Frozen as in job 2511057: chunk 256,
# max_num_seqs 64, 8 req/s, first-token target 336 ms, gap target 104 ms.
# Submit from the Mac:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/fixed_load_fast_planning.sbatch
#
# Arms: the final LP configuration (tuned LP, oldest-first prompt order
# eps = 1/1024, admission reserve r = 1 block per resident) on the new
# planning code; Sarathi; and Sarathi with a busy wait re-matched to the new
# LP planning time. For each cache size the three LP seeds run first; the
# busy wait is their mean scheduling time per batch (analysis
# scheduling_seconds.mean, averaged over seeds, rounded to 0.1 ms) and is
# written to summary/delays.txt. The two Sarathi arms then run with the arm
# order rotated per seed. Cache: profiled full cache, 690 and 517 blocks.
# Seeds 101-103.
#SBATCH --job-name=lpserve-fixed-load-fast-planning
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --time=03:00:00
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
    python -c "import sys, torch, scipy; print(sys.executable, torch.__version__, torch.version.cuda, scipy.__version__); assert torch.cuda.device_count() == 1 and 'A16' in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)"
    python -c "import lp_relaxation_scheduler as lrs; print('solver', lrs.SOLVER_NAME, lrs.SOLVER_METHOD, lrs.SOLVER_OPTIONS)"
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
} | tee "$run_dir/summary/runtime.txt"

frozen=(--chunk-size 256 --max-num-seqs 64 --rate 8
        --ttft-target 0.336 --tbt-target 0.104 --allow-preemption)
tuned=(--policy lp --prompt-tokens-per-decode 256 --no-boost)
final=("${tuned[@]}" --age-order-step 0.0009765625 --reserve-blocks-per-resident 1)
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

matched_delay() {  # cache label: mean LP scheduling time per batch, ms
    python - "$run_dir/summary" "$1" <<'EOF'
import json, statistics, sys
summary, cache = sys.argv[1:]
means = [json.load(open(f"{summary}/lp_final_{cache}_s{seed}.summary.json"))
         ["analysis"]["scheduling_seconds"]["mean"] for seed in (101, 102, 103)]
print(f"{statistics.fmean(means) * 1000:.1f}")
EOF
}

cache_point() {  # cache label, then cache arguments
    local cache=$1
    shift
    for seed in 101 102 103; do
        run "lp_final_${cache}_s${seed}" "${final[@]}" --seed "$seed" "$@"
    done
    local delay
    delay=$(matched_delay "$cache") || {
        echo "No LP planning time for $cache; skipping its Sarathi arms" >&2
        failures=$((failures + 1))
        return
    }
    printf '%s delay_ms=%s\n' "$cache" "$delay" | tee -a "$run_dir/summary/delays.txt"
    for seed in 101 102 103; do
        local first=sarathi second=sarathi_delay
        (( seed == 102 )) && { first=sarathi_delay; second=sarathi; }
        for name in $first $second; do
            case $name in
            sarathi) run "sarathi_${cache}_s${seed}" --policy sarathi --seed "$seed" "$@" ;;
            sarathi_delay) run "sarathi_delay_${cache}_s${seed}" --policy sarathi \
                --seed "$seed" --schedule-delay-ms "$delay" "$@" ;;
            esac
        done
    done
}

cache_point full
cache_point b690 --num-gpu-blocks 690
cache_point b517 --num-gpu-blocks 517

printf 'failures=%s\n' "$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
