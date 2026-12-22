#!/bin/bash
# Coefficient-policy milestone: GPU runs, executed directly on an already
# allocated Unity GPU node (no srun, sbatch, or ssh).
# Plan: docs/plans/direct_scheduling_milestone_1_coefficient_policies.md
#
#   bash scripts/coefficient_policy_gpu.sh smoke     OUT_DIR
#   bash scripts/coefficient_policy_gpu.sh calibrate OUT_DIR
#   bash scripts/coefficient_policy_gpu.sh evaluate  OUT_DIR
#
# Stages run in this order and share OUT_DIR. A run that passed is skipped and
# a failed one is moved to OUT_DIR/failed and repeated, so a stage can be
# rerun after an interruption. ``calibrate`` needs a passed
# smoke, freezes the chosen arms in OUT_DIR/frozen.txt, and ``evaluate`` uses
# only those. Compare arms only within one node: every stage records the host
# and fails if OUT_DIR was started on another one.
set -euo pipefail

stage=${1:?Stage: smoke, calibrate, or evaluate}
out=${2:?Output directory}
cd "$(dirname "$0")/.."
[[ -n "${SLURM_JOB_ID:-}" ]] || { echo "Not inside a Slurm allocation." >&2; exit 1; }
[[ -z "$(git status --porcelain)" ]] || { echo "The checkout is not clean." >&2; exit 1; }
commit=$(git rev-parse HEAD)

set +u
module purge
module load uri/main Python/3.10.8-GCCcore-12.2.0 CUDA/12.1.1
source ./env/bin/activate
set -u
export RAY_ADDRESS=local PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1
export PYTHONPATH="$PWD" WANDB_MODE=disabled
model=${LPSERVE_MODEL:-$HOME/.cache/huggingface/hub/models--TinyLlama--TinyLlama-1.1B-Chat-v1.0/snapshots/fe8a4ea1ffedaf415f4da2f062534de366a451e6}
[[ -f "$model/config.json" && -f "$model/model.safetensors" ]] || {
    echo "Missing TinyLlama snapshot at $model" >&2; exit 1; }

mkdir -p "$out/runs"
identity="commit=$commit node=$(hostname)"
if [[ -f "$out/identity.txt" ]]; then
    [[ "$(cat "$out/identity.txt")" == "$identity" ]] || {
        echo "OUT_DIR was started as: $(cat "$out/identity.txt"); now: $identity" >&2
        exit 1; }
else
    echo "$identity" > "$out/identity.txt"
fi
{
    printf 'stage=%s job=%s %s model=%s date=%s\n' "$stage" "$SLURM_JOB_ID" "$identity" "$model" "$(date -u +%FT%TZ)"
    module -t list 2>&1
    python -c "import sys, torch, scipy; print(sys.executable, torch.__version__, torch.version.cuda, scipy.__version__); assert torch.cuda.device_count() == 1 and 'A16' in torch.cuda.get_device_name(0), torch.cuda.get_device_name(0)"
    nvidia-smi --query-gpu=name,uuid,driver_version,memory.total --format=csv
} | tee -a "$out/runtime.txt"

failures=0
shape=(--prompt-range 64 768 --output-range 64 256)
workload_options() {  # workload name -> driver arguments in "load"
    case $1 in
    tight_relaxed) load=(--rate 5.5 --target-group tight:0.5:0.4:0.1
        --target-group relaxed:0.5:0.4:0.5) ;;
    varied) load=(--rate 6.5 --ttft-range 0.2 1.0 --tbt-range 0.08 0.8) ;;
    decode_heavy) load=(--rate 4.5 --ttft-range 0.2 1.0 --tbt-range 0.08 0.8
        --prompt-range 128 512 --output-range 128 384) ;;
    *) echo "unknown workload $1" >&2; exit 2 ;;
    esac
}

run() {  # arm, workload, seed, then driver arguments
    local label="$1__$2__s$3" name=$2 seed=$3
    shift 3
    local dir="$out/runs/$label"
    if grep -q '"validation_passed": true' "$dir/summary.json" 2>/dev/null; then
        echo "skip $label"
        return
    fi
    if [[ -e "$dir" ]]; then  # keep the evidence of a failed attempt
        mkdir -p "$out/failed"
        mv "$dir" "$out/failed/$label.$(date -u +%Y%m%dT%H%M%SZ)"
    fi
    local load
    workload_options "$name"
    echo "$label: ${shape[*]} ${load[*]} $*" >> "$out/commands.txt"
    local code=0
    timeout 1200 python -B scripts/fixed_load_study.py --chunk-size 256 \
        --max-num-seqs 128 --num-requests "${requests:-200}" --seed "$seed" \
        "${shape[@]}" "${load[@]}" "$@" --model-path "$model" \
        --output-dir "$dir" > "$out/runs/$label.log" 2>&1 || code=$?
    ray stop > /dev/null 2>&1 || true
    echo "$label exit=$code" | tee -a "$out/exit-codes.txt"
    if (( code != 0 )); then
        failures=$((failures + 1))
        tail -n 20 "$out/runs/$label.log" >&2
    fi
}

arm() {  # arm name -> driver arguments in the array "options"
    case $1 in
    sarathi) options=(--policy sarathi) ;;
    slai_*)  # slai_OFFSET_spf|fcfs
        local offset=${1#slai_}
        options=(--policy slai --slai-offset "${offset%_*}")
        if [[ $1 == *_fcfs ]]; then options+=(--slai-fcfs); fi ;;
    lp_uniform) options=(--policy lp --prompt-tokens-per-decode 256 --no-boost) ;;
    lp_sarathi_like) options=(--policy lp --prompt-tokens-per-decode 256 --no-boost
        --age-order-step 0.0009765625 --reserve-blocks-per-resident 1) ;;
    slo_*)  # slo_OFFSET_ORDER
        local rest=${1#slo_}
        options=(--policy lp --slo-policy "{\"decode_rule\":\"critical\",\"batch_estimate\":\"prefill\",\"graded\":false,\"offset\":${rest%_*},\"prefill_order\":\"${rest#*_}\"}") ;;
    *) echo "unknown arm $1" >&2; exit 2 ;;
    esac
}

sweep() {  # workloads, seeds, arms: arm order rotates with the seed
    local -a names=($1) seeds=($2) arms=($3)
    local n=${#arms[@]} i s w shift=0
    for s in "${seeds[@]}"; do
        for w in "${names[@]}"; do
            for ((i = 0; i < n; i++)); do
                local name=${arms[$(((i + shift) % n))]}
                arm "$name"
                run "$name" "$w" "$s" "${options[@]}"
            done
            shift=$((shift + 1))
        done
    done
}

case $stage in
smoke)
    requests=16 sweep "tight_relaxed" "9" "sarathi slai_5_spf lp_uniform lp_sarathi_like slo_2.25_remaining"
    (( failures == 0 )) && touch "$out/smoke.passed" ;;
calibrate)
    [[ -f "$out/smoke.passed" ]] || { echo "Run the smoke stage first." >&2; exit 1; }
    sweep "tight_relaxed varied" "3 4" "slo_2.25_arrival slo_2.5_arrival slo_3_arrival slo_2.25_remaining slo_2.5_remaining slo_3_remaining slai_4_spf slai_5_spf slai_4_fcfs slai_5_fcfs"
    mkdir -p "$out/calibration_runs"
    for d in "$out"/runs/*__s3 "$out"/runs/*__s4; do ln -sfn "../runs/$(basename "$d")" "$out/calibration_runs/$(basename "$d")"; done
    policy=$(python -B scripts/coefficient_policy_pool.py "$out/calibration_runs" --output "$out/calibration_slo.json" --select slo_)
    slai=$(python -B scripts/coefficient_policy_pool.py "$out/calibration_runs" --output "$out/calibration_slai.json" --select slai_)
    printf '%s\n%s\n' "$policy" "$slai" | tee "$out/frozen.txt" ;;
evaluate)
    [[ -f "$out/frozen.txt" ]] || { echo "Run the calibrate stage first." >&2; exit 1; }
    { read -r policy; read -r slai; } < "$out/frozen.txt"
    offset=${policy#slo_}; offset=${offset%_*}
    other=slo_${offset}_arrival
    [[ "$policy" == "$other" ]] && other=slo_${offset}_remaining
    sweep "tight_relaxed varied decode_heavy" "201 202 203" "sarathi $slai lp_uniform lp_sarathi_like $policy $other"
    mkdir -p "$out/evaluation_runs"
    for d in "$out"/runs/*__s20[123]; do ln -sfn "../runs/$(basename "$d")" "$out/evaluation_runs/$(basename "$d")"; done
    python -B scripts/coefficient_policy_pool.py "$out/evaluation_runs" --output "$out/evaluation.json" 2>&1 | tee "$out/evaluation.txt" ;;
*) echo "unknown stage $stage" >&2; exit 2 ;;
esac
echo "stage=$stage failures=$failures" | tee -a "$out/exit-codes.txt"
(( failures == 0 ))
