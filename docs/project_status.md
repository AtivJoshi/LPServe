# LP scheduler research project status

Source and evidence review on 2026-11-25 at `adf4b26` on `main`.
See the [status history](project_status_history.md) for the November 1 snapshot
at `35e0eab` and earlier acceptance and validation records. Use the
[plans index](plans/README.md) for assignments and the [handoff index](handoffs/README.md) for run records.

## Current phase

The [PH1 soft-SLO study](plans/ph1_soft_slo_milestone.md) is the active
research milestone agreed on 2026-11-03. It studies soft service-level
objectives (SLOs) for time to first token (TTFT) and time between tokens (TBT).
Primal Heuristic 1 (PH1) solves the continuous relaxation of the one-step
integer linear program (ILP) and selects whole actions. The agreed plan starts
with timing-aware coefficients and measurements, then calls for comparisons
with native LPServe baselines. The broader comparisons remain planned.

The [direct integer scheduling research milestones](plans/direct_integer_scheduling_milestones.md)
record the proposed next-stage sequence for coefficient policies, solver-free
batch construction, optional dual prices, incremental state capture, and
live evaluation (2026-12-22, `0a35c0c`).
[Milestone 1](plans/direct_scheduling_milestone_1_coefficient_policies.md#experiment-record)
has a provisional SLAI-like policy with same-state evidence and a matched GPU
evaluation on one A16 with ample cache (job 3536064, `0c739b8`). It missed
fewer first-token targets than native Sarathi and SLAI, with a similar or
longer tail and 4–7% lower output rate than Sarathi. It did poorly in a
cache-pressure diagnostic (job 3547740). The user accepted
Milestone 1 on 2026-12-22. Milestone 2 has not started.

## Implemented

- The synchronous single-stage LP scheduler connects the corrected ILP and
  PH1 to read-only state mapping and native admission, prefill, decode, and
  recomputation preemption. Request-admission checks and configuration
  migration are in place. LPServe also has an adapted vLLM v0.31.0
  reference pinned to upstream `db9527a`. [Corrected integration evidence](handoffs/lp_scheduler_integration_handoff.md#corrected-connected-cpu-framework-2026-10-13-awaiting-review) ·
  [Adapted reference evidence](handoffs/adapted_vllm_reference_handoff.md#gpu-validation-run-2026-10-18)
- The pilot (`131dea7`) adds timed and untimed coefficients, verifies new
  tokens at the engine output, and keeps the timing record through cache
  rebuild. Follow-ups preserve raw traces on analysis failure (`5d99fe4`),
  vary registration order for simultaneous arrivals (`58303fd`), and add an
  opt-in reward for finishing a prompt before its first output (`adf4b26`).
  The bonus adds a completion indicator in the experimental LP/ILP path.
  The [normative design](lp_scheduler_design.md) and
  [mathematical formulation](math/main-llm-serving.tex) still govern the
  supported scheduler.

## Observed in retained runs

All three records are from 2026-11-03. Their GPU runs used one Unity A16
with real TinyLlama weights and small fixed workloads. The revisions below
identify the tested base plus the changes retained with each run.

| Record | Observation |
| --- | --- |
| [Initial pilot](handoffs/ph1_soft_slo_pilot_handoff.md), `bcd6c93` + changes | With ample cache, the tight class had a median TTFT of about 123 ms timed versus 161 ms untimed. Under cache pressure, the timing record survived eviction and rebuild. Inherited overgeneration (five outputs for three requested) excluded that case from the latency comparison. |
| [Registration order](../validation_output/soft_slo_pilot/20261103T090031Z_registration_order/derived_tables.txt), `5d99fe4` + changes | Putting tight requests first improved the untimed GPU control. Timed tight-class median TTFT was about 120–122 ms under either order. The tight 33-token request missed its first-token target in every condition. The tight-first CPU run failed its required action-difference check. |
| [Prompt-completion bonus](../validation_output/soft_slo_pilot/20261103T092827Z_completion_bonus/derived_tables.txt), `58303fd` + changes | The bonus reduced the tight 33-token request's TTFT from about 180 to 104 ms in the original workload, still above its 100 ms target. With two already-streaming requests, it fell from about 380 to 93 ms while those streams' largest gaps rose from about 42 to 81–100 ms. |

## Acceptance and open issues

- Recorded acceptance includes the [native executor and live CPU milestone](project_status_history.md#native-executor-and-live-cpu-integration-milestone-2026-10-05),
  the [single-request dummy-weight GPU check](project_status_history.md#bounded-single-request-dummy-weight-gpu-milestone-2026-10-05),
  and the [running-order experimental policy and bounded CPU batch](project_status_history.md#running-order-coefficient-policy-accepted-2026-10-26).
  The soft-SLO plan was agreed. Acceptance of the pilot and of the full
  native plan execution phase (Phase F) has no recorded decision.
- The pilot settings are provisional. General coefficient and capacity
  policies, the preemption penalty, and recomputation output semantics remain
  open. The recorded runs leave broader SLO, fairness, generation quality,
  and performance claims unverified. General recovery and overhead criteria
  remain deferred under [Q11](LP%20Scheduler%20Research%20Context.md#q11--adapted-policy-recovery-and-overhead-evaluation-open-deferred).
  [Design decision register](lp_scheduler_design.md#171-open-decisions)
- PH1 can choose poor whole victims or waiting work, or admit a request
  and then evict it. Repeated lost work (F02) remains open. The corrected
  framework handoff leaves formal closure of F01/F03/F04 to review.
  [Corrected framework review record](handoffs/lp_scheduler_integration_handoff.md#f01f04-dispositions)
- Tensor and pipeline parallelism (TP/PP) are approved future work.
  Strict waiting order and downstream PH2 and Lagrangian scheduler work
  remain unimplemented. [Parallelism design](design/future_parallelism.md#19-approved-future-tp-and-pp-extension) ·
  [Research context](LP%20Scheduler%20Research%20Context.md#downstream-mathematical-revision)

Use the [research context](LP%20Scheduler%20Research%20Context.md#2-primary-research-goal)
for research scope and the [commit-pinned architecture audit](lpserve_scheduler_architecture.md)
for descriptive framework evidence.
