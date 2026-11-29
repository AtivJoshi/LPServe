#!/bin/bash -l
#SBATCH --job-name=lpserve-a16-smoke
#SBATCH --partition=gpu-preempt
#SBATCH --gres=gpu:a16:1
#SBATCH --cpus-per-task=8
#SBATCH --mem=16G
#SBATCH --constraint=zen4|sapphirerapids|icelake
#SBATCH --time=00:15:00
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

module purge
module load uri/main Python/3.10.8-GCCcore-12.2.0 CUDA/12.1.1
source ./env/bin/activate
export BROWSER_PATH="$VIRTUAL_ENV/plotly-chrome/chrome-linux64/chrome"
export RAY_ADDRESS=local PYTHONNOUSERSITE=1 PYTHONUNBUFFERED=1

{
    printf 'job=%s\ncommit=%s\nnode=%s\n' "${SLURM_JOB_ID:?}" "$commit" "$(hostname)"
    module -t list 2>&1
    python - <<'PYTHON'
import sys
from pathlib import Path

import ray
import sarathi
import torch
from sarathi.benchmark import main

root = Path.cwd().resolve()
for module in (sarathi, main):
    path = Path(module.__file__).resolve()
    if not path.is_relative_to(root / "sarathi"):
        raise SystemExit(f"{module.__name__} resolved outside the checkout: {path}")
    print(f"{module.__name__}={path}")
print(f"python={sys.executable}")
print(f"python_version={sys.version.split()[0]}")
print(f"torch={torch.__version__}")
print(f"torch_cuda={torch.version.cuda}")
print(f"ray={ray.__version__}")
count = torch.cuda.device_count()
if count != 1:
    raise SystemExit(f"Expected one visible GPU, found {count}")
gpu = torch.cuda.get_device_name(0)
if "A16" not in gpu:
    raise SystemExit(f"Expected an A16 GPU, found {gpu}")
print(f"gpu={gpu}")
PYTHON
} | tee "$run_dir/summary/runtime.txt"

python -m sarathi.benchmark.main \
    --output_dir "$run_dir/benchmark" \
    --log_level info \
    --write_json_trace false \
    --write_chrome_trace false \
    --write_metrics true \
    --gpu_memory_utilization 0.5 \
    --time_limit 300 \
    --cluster_num_replicas 1 \
    --model_name TinyLlama/TinyLlama-1.1B-Chat-v1.0 \
    --model_tensor_parallel_degree 1 \
    --model_pipeline_parallel_degree 1 \
    --model_max_model_len 64 \
    --model_load_format dummy \
    --model_attention_backend flash_attention \
    --request_generator_provider synthetic \
    --synthetic_request_generator_length_provider fixed \
    --synthetic_request_generator_interval_provider static \
    --synthetic_request_generator_num_requests 1 \
    --fixed_request_length_generator_prefill_tokens 16 \
    --fixed_request_length_generator_decode_tokens 4 \
    --replica_scheduler_provider sarathi \
    --replica_scheduler_max_batch_size 1 \
    --sarathi_scheduler_chunk_size 16 \
    --sarathi_scheduler_fcfs true \
    --sarathi_scheduler_enable_dynamic_chunking_schedule false \
    --metrics_store_enable_request_outputs false \
    --metrics_store_keep_individual_batch_metrics true \
    2>&1 | tee "$run_dir/benchmark.log"

cp "$run_dir"/benchmark/*/benchmark_config.yml "$run_dir/summary/"
tr '\r' '\n' < "$run_dir/benchmark.log" \
    | grep -E 'Model initialized|# GPU blocks|Scheduler initialised|processed requests: 100%|exiting after processing' \
    > "$run_dir/summary/benchmark-evidence.txt"
grep -Eq 'processed requests: 100%.*1/1' "$run_dir/summary/benchmark-evidence.txt"
