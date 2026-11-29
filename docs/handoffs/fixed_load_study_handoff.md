# Fixed-load service study handoff (2026-11-29)

This is the first fixed-load comparison of native Sarathi and the LP
scheduler (PH1) in the same LPServe engine. The
[milestone brief](../plans/fixed_load_service_milestone.md) records the agreed
plan, the frozen settings, and the observed results. This page lists the runs
and the evidence. Evidence: [`validation_output/fixed_load_study/20261129/`](../../validation_output/fixed_load_study/20261129/).

## Code

- `scripts/fixed_load_study.py` runs one policy on one seeded workload per
  process. It uses matched limits and adds each request when its arrival
  time passes. Measurement reuses the pilot's `OutputClock` and
  `latency_metrics`. It times `schedule()` for both policies and splits LP
  planning time by stage. Optional features: a busy-wait delay control, a
  fixed cache size, an LP eviction penalty `1 + kappa * L_i`, and saved LP
  problems. It fails any run in which a finished request's verified output
  count differs from `max_tokens`.
- `sarathi/core/datatypes/sequence.py` (at `8bbbecd`): the stop rule counts
  outputs across recomputation, for every scheduler, so evicted requests no
  longer overgenerate (D-22 stop count). Four tests and two reference drivers
  that expected the old overgeneration were updated. All runs before
  `8bbbecd` used the old rule.
- `scripts/fixed_load_offline_compare.py` times exact ILP and PH1 on saved
  problems through a validated plan.
- `tests/test_fixed_load_study.py`: 21 CPU tests.
- Batch jobs: `scripts/fixed_load_{calibration,tuning,evaluation,diagnostics,eviction}.sbatch`.

## Runs

All runs used TinyLlama-1.1B (snapshot `fe8a4ea1…`, real weights, FP16) on
one A16, with the existing `env/`, torch 2.3.0+cu121, and driver 595.91.07.

| Folder | Slurm job, node | Revision | Result |
| --- | --- | --- | --- |
| `calibration/` | 2393370, `gpu048` | `33c77ea` | 15/15 runs exit 0 |
| `tuning/` | 2393653, `gpu051` | `57ad5a0` | 14/18 exit 0. The 4 boost-on LP runs at `rho * K` of 1 and 0.5 failed the no-preemption check. |
| `evaluation/` | 2394221, `gpu051` | `d9c12c1` | 9/9 exit 0 |
| `diagnostics/` | 2394535, `gpu051` | `252237b` | 7/7 exit 0. The tight cache was 651 blocks. |
| `offline/` | Mac arm64, `.venv` Python 3.10.21 | `252237b` + `scripts/fixed_load_offline_compare.py` | 51/51 states comparable |
| `eviction/` | 2398531, `gpu051` | `8bbbecd` | 18/18 exit 0, zero output-count mismatches. Cache at 690 and 517 blocks. |

Each job folder keeps the batch script, commands, exit codes, runtime
record, Slurm accounting, one `summary.json` per run (configuration,
workload hash, provenance, and analysis), and `SHA256SUMS`. The per-request
results and raw traces (`per_request.json`, `run.json`) stay on Unity under
`~/LPServe/benchmark_output/unity-jobs/<run>/`.
`offline/problems.json.gz` holds the 51 saved LP problems.

## CPU checks

At `8bbbecd`, in `.venv` (uv, Python 3.10.21, `requirements-cpu.txt`),
`make test-cpu PYTHON=.venv/bin/python` passes all 16 modules (310 tests).
`test_fixed_load_study` has 21 tests.

## Not established

The acceptable service difference and the acceptable live overhead are
not established, and neither is any capacity claim. The service results
cover three seeds at one load on one GPU type. Tight-cache results before
`8bbbecd` include overgeneration (D-22). The D-22 output representation,
LP's repeated forced evictions and slow readmission (F02), and the choice of
κ remain open. The cause of the boost's worse results, and which decisions
differ between LP and delayed Sarathi, are also open.
`docs/project_status.md` was not updated.
