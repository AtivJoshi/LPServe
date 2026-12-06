#!/bin/bash -l
# Fixed-load study: load sweep at the full cache
# (docs/plans/fixed_load_service_milestone.md, "Load sweep"). Frozen: chunk
# 256, max_num_seqs 64, first-token target 336 ms, gap target 104 ms. Submit
# from the Mac:
#   bash scripts/unity-smoke.sh submit "$revision" scripts/fixed_load_rate_sweep.sbatch
#
# Rates 4, 5, 6, 7, 8 requests/s; seeds 101-103 (one seed gives the same
# requests at every rate, with arrival gaps scaled by 8 / rate). Arms:
# Sarathi; the final LP configuration (tuned LP, oldest-first prompt order
# eps = 1/1024, admission reserve r = 1, validation reuse); tuned LP (equal
# prompt rewards); Sarathi with a busy wait equal to the final LP's mean
# scheduling time per nonempty decision minus Sarathi's, measured in this job
# for the same rate and seed. Sarathi and the final LP therefore run before
# the delayed arm. Rate order is rotated per seed.
#SBATCH --job-name=lpserve-fixed-load-rate-sweep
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

frozen=(--chunk-size 256 --max-num-seqs 64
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

matched_delay_ms() {  # LP summary, Sarathi summary -> busy wait in ms
    python - "$1" "$2" <<'PY'
import json, sys
lp, native = (json.load(open(p))["analysis"]["nonempty_scheduling_seconds"]["mean"]
              for p in sys.argv[1:3])
print(f"{max(0.0, (lp - native) * 1000):.3f}")
PY
}

point() {  # rate, seed
    local rate=$1 seed=$2
    local tag="rate${rate}_s${seed}"
    run "sarathi_$tag" --policy sarathi --rate "$rate" --seed "$seed"
    run "lp_final_$tag" "${final[@]}" --rate "$rate" --seed "$seed"
    run "lp_tuned_$tag" "${tuned[@]}" --rate "$rate" --seed "$seed"
    local lp="$run_dir/summary/lp_final_$tag.summary.json"
    local native="$run_dir/summary/sarathi_$tag.summary.json"
    local delay
    if [[ -f $lp && -f $native ]] && delay=$(matched_delay_ms "$lp" "$native"); then
        printf '%s delay_ms=%s\n' "$tag" "$delay" | tee -a "$run_dir/summary/matched-delays.txt"
        run "sarathi_delay_$tag" --policy sarathi --rate "$rate" --seed "$seed" \
            --schedule-delay-ms "$delay"
    else
        printf 'sarathi_delay_%s skipped: no matched delay\n' "$tag" \
            | tee -a "$run_dir/summary/exit-codes.txt"
        failures=$((failures + 1))
    fi
}

rates=(8 7 6 5 4)
for seed in 101 102 103; do
    n=${#rates[@]}
    start=$(( (seed - 101) * 2 ))
    for ((i = 0; i < n; i++)); do
        point "${rates[$(( (start + i) % n ))]}" "$seed"
    done
done

printf 'failures=%s\n' "$failures" | tee "$run_dir/summary/benchmark-evidence.txt"
(( failures == 0 ))
