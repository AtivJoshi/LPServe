#!/bin/bash -l
# Fixed-load study, frozen evaluation on seeds 101-103
# (docs/plans/fixed_load_service_milestone.md, "Calibration data" and
# "LP tuning data"). Frozen: chunk 256, max_num_seqs 64, 8 req/s,
# first-token target 336 ms, gap target 104 ms. Arms: Sarathi, tuned LP
# (rho = 1, boost off), secondary LP (rho = 1, boost on). Each seed uses a
# different arm order (a 3 x 3 Latin square). LP runs keep every 200th LP
# problem for the offline exact-ILP and PH1 comparison. Submit from the Mac:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/fixed_load_evaluation.sbatch
#SBATCH --job-name=lpserve-fixed-load-eval
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --time=01:00:00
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

arm() {  # arm name, seed
    case $1 in
    sarathi) run "sarathi_s$2" --policy sarathi --seed "$2" ;;
    tuned) run "lp_tuned_s$2" --policy lp --prompt-tokens-per-decode 256 \
        --no-boost --seed "$2" --save-problems-every 200 ;;
    boost) run "lp_boost_s$2" --policy lp --prompt-tokens-per-decode 256 \
        --seed "$2" --save-problems-every 200 ;;
    esac
}

for a in sarathi tuned boost; do arm "$a" 101; done
for a in tuned boost sarathi; do arm "$a" 102; done
for a in boost sarathi tuned; do arm "$a" 103; done

printf 'failures=%s\n' "$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
