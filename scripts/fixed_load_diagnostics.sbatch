#!/bin/bash -l
# Fixed-load study diagnostics (docs/plans/fixed_load_service_milestone.md,
# "Evaluation results"). Frozen: chunk 256, max_num_seqs 64, 8 req/s,
# first-token target 336 ms, gap target 104 ms. Submit from the Mac:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/fixed_load_diagnostics.sbatch
#
# A. Overhead-matched control: Sarathi with a 4.1 ms busy wait after each
#    nonempty decision (tuned LP mean 4.15 ms minus Sarathi 0.07 ms), on
#    evaluation seeds 101-103.
# B. Tight-cache diagnostic on seed 101: full-cache Sarathi and tuned LP
#    record peak cache use. Both then rerun with 60% of the larger peak,
#    preemption allowed, LP keeping every 50th problem. These runs
#    describe behavior and are not a service comparison.
#SBATCH --job-name=lpserve-fixed-load-diag
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --time=01:30:00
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
        --ttft-target 0.336 --tbt-target 0.104)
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

for seed in 101 102 103; do
    run "sarathi_delay_s$seed" --policy sarathi --schedule-delay-ms 4.1 --seed "$seed"
done

run sarathi_full_s101 --policy sarathi --seed 101
run lp_tuned_full_s101 "${tuned[@]}" --seed 101

blocks=$(python - "$run_dir/summary" <<'PYTHON'
import json, sys
from pathlib import Path
d = Path(sys.argv[1])
peaks = [json.loads((d / f"{n}.summary.json").read_text())["analysis"]
         ["memory_and_pressure"]["peak_used_blocks"]
         for n in ("sarathi_full_s101", "lp_tuned_full_s101")]
print(int(0.6 * max(peaks)))
PYTHON
) || blocks=""
if [[ -z "$blocks" ]]; then
    echo "could not read peak cache use; skipping tight-cache runs" | tee -a "$run_dir/summary/exit-codes.txt"
    failures=$((failures + 1))
else
    printf 'tight_cache_blocks=%s\n' "$blocks" | tee "$run_dir/summary/tight-cache.txt"
    run sarathi_tight_s101 --policy sarathi --seed 101 \
        --num-gpu-blocks "$blocks" --allow-preemption
    run lp_tuned_tight_s101 "${tuned[@]}" --seed 101 \
        --num-gpu-blocks "$blocks" --allow-preemption --save-problems-every 50
fi

printf 'failures=%s\n' "$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
