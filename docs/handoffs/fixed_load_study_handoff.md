# Fixed-load service study handoff (2026-11-29, updated 2026-12-05)

This is the first fixed-load comparison of native Sarathi and the LP
scheduler (PH1) in the same LPServe engine. The
[milestone brief](../plans/fixed_load_service_milestone.md) records the agreed
plan, the frozen settings, and the observed results. This page lists the runs
and the evidence. Evidence: [`validation_output/fixed_load_study/20261129/`](../../validation_output/fixed_load_study/20261129/)
and, for the Sarathi-like LP steps of 2026-12-01,
[`validation_output/fixed_load_study/20261201/`](../../validation_output/fixed_load_study/20261201/).
The load sweep of 2026-12-05 is in
[`validation_output/fixed_load_study/20261205/`](../../validation_output/fixed_load_study/20261205/).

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
- `scripts/fixed_load_study.py` (at `59a1e33`): `--age-order-step` scales
  each prompt-token reward by `1 + eps * k_i`, where `k_i` counts later
  arrivals (oldest-first order). `--reserve-blocks-per-resident` sets the
  shared admission watermark to `h + floor(r * residents)` before each
  decision, for both policies. The driver also reports TTFT p50/p90/p99,
  each stream's largest gap, and the watermark used.
- `lp_relaxation_scheduler.py` (at `f847315`): `validate_problem` reuses the
  result for the same immutable problem object (validation reuse). The
  driver's `--no-validation-reuse` turns it off for comparison.
- `scripts/fixed_load_study.py` (at `7804583`): the analysis adds the
  median TTFT for each arrival quarter and the mean scheduling time per
  nonempty decision (used to match the delayed Sarathi arm).
- `scripts/fixed_load_offline_compare.py` times exact ILP and PH1 on saved
  problems through a validated plan.
- `tests/test_fixed_load_study.py`: 31 CPU tests. At `7804583`, the
  validation-reuse test turns the boost off: the boost reads wall-clock
  time, and the test failed on 2026-12-05 at `3bf905c` for that reason.
  `tests/test_lp_relaxation_scheduler.py` adds a validation-reuse test.
- Batch jobs: `scripts/fixed_load_{calibration,tuning,evaluation,diagnostics,eviction,sarathi_like,planning_time,rate_sweep}.sbatch`.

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
| `20261201/sarathi_like/` | 2508029, `gpu052` | `59a1e33` | 53/54 exit 0. `lp_oldest_r05_b690_s102` failed at engine start (port in use, errno 98). |
| `20261201/sarathi_like_rerun/` | 2511001, `gpu048` | `59a1e33` | 1/1 exit 0 (the failed run, same flags). |
| `20261201/planning_time/` | 2511057, `gpu048` | `006cac8` | 36/36 exit 0. |
| `20261205/rate_sweep/` | 2751874, `gpu053` | `7804583` | 60/60 exit 0. Rates 4–8 requests/s, full cache. |

Each job folder keeps the batch script, commands, exit codes, runtime
record, Slurm accounting, one `summary.json` per run (configuration,
workload hash, provenance, and analysis), and `SHA256SUMS`. The per-request
results and raw traces (`per_request.json`, `run.json`) stay on Unity under
`~/LPServe/benchmark_output/unity-jobs/<run>/`.
`offline/problems.json.gz` holds the 51 saved LP problems.
In `20261201/`, `pooled.json` pools each arm over the three seeds with
`scripts/fixed_load_pool.py`, using the per-request files fetched from
Unity; the `sarathi_like` pool includes the rerun of the failed run.

## CPU checks

At `8bbbecd`, in `.venv` (uv, Python 3.10.21, `requirements-cpu.txt`),
`make test-cpu PYTHON=.venv/bin/python` passes all 16 modules (310 tests).
At `006cac8`, the same command passes all 16 modules (318 tests), with 28
tests in `test_fixed_load_study`. A CPU run of both final-LP arms
(`--cpu --cpu-blocks 300 --num-requests 80`) passed at `006cac8`.
At `7804583`, the suite passes all 16 modules (321 tests), and a CPU dry
run of one rate-sweep point (four arms with the matched delay) passed.

## Not established

The acceptable service difference and the acceptable live overhead are
not established, and neither is any capacity claim. The service results
cover three seeds at one load on one GPU type. Tight-cache results before
`8bbbecd` include overgeneration (D-22). The D-22 output representation,
LP's repeated forced evictions and slow readmission (F02), and the choice of
κ remain open. The cause of the boost's worse results, and which decisions
differ between LP and delayed Sarathi, are also open.
Steps 1–3 of 2026-12-01 bring LP within about 0.1 s (full cache) and
1 s (517 blocks) of overhead-matched Sarathi on TTFT p99, with fewer misses
under pressure, but native Sarathi stays far ahead. Open: whether planning
can overlap GPU execution, the cause of Sarathi's single all-stream stall
per run, and whether the study-only admission reserve should replace D-10
in the design. The load sweep shows the final LP and overhead-matched
Sarathi giving the same service from 4 to 8 requests/s, with planning time
costing about 8% of sustainable load against native Sarathi; no capacity
criterion has been agreed. `docs/project_status.md` was not updated.
