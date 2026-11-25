"""Run each CPU unittest module in a fresh Python process."""

import argparse
import os
import subprocess
import sys
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
CUDA_DEPENDENT_MODULES = {
    "test_adapted_vllm_model_runner": "imports the CUDA attention and Sarathi extensions",
    "test_compare_scheduler_worker_serialization": "imports the CUDA-enabled worker",
}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("module", nargs="?", help="one test module name without .py")
    args = parser.parse_args()

    modules = sorted(path.stem for path in (REPO_ROOT / "tests").glob("test_*.py"))
    cpu_modules = [name for name in modules if name not in CUDA_DEPENDENT_MODULES]
    if args.module is None:
        for name in modules:
            if name in CUDA_DEPENDENT_MODULES:
                print(f"Skipping {name}: {CUDA_DEPENDENT_MODULES[name]}", flush=True)
    elif args.module in CUDA_DEPENDENT_MODULES:
        parser.error(f"{args.module} {CUDA_DEPENDENT_MODULES[args.module]}")
    elif args.module in cpu_modules:
        cpu_modules = [args.module]
    else:
        parser.error(f"unknown test module: {args.module}")
    if not cpu_modules:
        parser.error("no CPU test modules found")

    # The pure solver checks that Sarathi has not been imported in its process.
    env = dict(
        os.environ, CUDA_VISIBLE_DEVICES="", HF_HUB_OFFLINE="1", WANDB_MODE="disabled"
    )
    discover = [sys.executable, "-B", "-m", "unittest", "discover", "-s", "tests"]
    for name in cpu_modules:
        print(f"Running {name}", flush=True)
        result = subprocess.run(
            discover + ["-p", f"{name}.py"],
            cwd=REPO_ROOT,
            env=env,
        )
        if result.returncode < 0:
            return 128 - result.returncode
        if result.returncode > 0:
            return result.returncode
    return 0


if __name__ == "__main__":
    sys.exit(main())
