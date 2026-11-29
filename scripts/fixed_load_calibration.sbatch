#!/bin/bash -l
# Fixed-load study, calibration data (docs/plans/fixed_load_service_milestone.md,
# "Agreed run plan", steps 1-3). Submit from the Mac with:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/fixed_load_calibration.sbatch
#
# A. Isolated service times: one request at a time (2 s apart), median prompt
#    (416 tokens), 32 outputs, Sarathi and LP at rho = 1, chunk 256 and 512.
# B. Sarathi-only rate sweep for the load and chunk choice: seed 1, 256
#    Poisson requests, chunk 256 and 512.
# C. One LP path check under load (rho = 1, chunk 256, rate 8). Not used to
#    choose the load, chunk, or targets.
# Targets passed here are placeholders: Sarathi ignores them, and the runs
# are rescored after the targets are frozen. Evidence goes to summary/.
#SBATCH --job-name=lpserve-fixed-load-cal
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
    python - <<'PYTHON'
import sys
import torch
print(f"python={sys.executable}")
print(f"torch={torch.__version__} cuda={torch.version.cuda}")
count = torch.cuda.device_count()
if count != 1:
    raise SystemExit(f"Expected one visible GPU, found {count}")
gpu = torch.cuda.get_device_name(0)
if "A16" not in gpu:
    raise SystemExit(f"Expected an A16 GPU, found {gpu}")
print(f"gpu={gpu}")
PYTHON
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
} | tee "$run_dir/summary/runtime.txt"

placeholder=(--ttft-target 1.0 --tbt-target 0.2)
failures=0

run() {  # label, then driver arguments
    local label=$1
    shift
    local out="$run_dir/runs/$label"
    mkdir -p "$run_dir/runs"
    echo "== $label: $*" | tee -a "$run_dir/summary/commands.txt"
    set +e
    timeout 1200 python -B scripts/fixed_load_study.py "$@" "${placeholder[@]}" \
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

isolated=(--seed 1 --interval 2.0 --num-requests 8 --prompt-range 416 416
          --output-range 32 32 --warmup-requests 2 --drain-seconds 10)
for chunk in 256 512; do
    run "isolated_sarathi_c$chunk" --policy sarathi --chunk-size "$chunk" "${isolated[@]}"
    run "isolated_lp_rho1_c$chunk" --policy lp --chunk-size "$chunk" \
        --prompt-tokens-per-decode "$chunk" "${isolated[@]}"
done

for chunk in 256 512; do
    for rate in 4 8 12 16 20; do
        run "sweep_sarathi_c${chunk}_r$rate" --policy sarathi --chunk-size "$chunk" \
            --seed 1 --rate "$rate"
    done
done

run "pathcheck_lp_rho1_c256_r8" --policy lp --chunk-size 256 \
    --prompt-tokens-per-decode 256 --seed 1 --rate 8 --save-problems-every 50

printf 'failures=%s\n' "$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
