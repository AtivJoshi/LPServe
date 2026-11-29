# LPServe handoffs

See [project status](../project_status.md) for the current snapshot and
[status history](../project_status_history.md) for earlier milestones and
acceptance records. A base marked “+ changes” refers to the exact files or
diff retained with the run.

## Active plan and assignments

See [plans and assignments](../plans/README.md) for the PH1 soft-SLO study and Stella’s fixed comparisons and offline reports.

## Retained handoffs and run records

| Topic | Date and revision | Status and when to consult |
| --- | --- | --- |
| [Fixed-load service study](fixed_load_study_handoff.md) | 2026-11-29, `33c77ea`–`252237b` | Bounded GPU comparison of Sarathi and PH1 at one contended load, plus an overhead-matched control, a tight-cache diagnostic, and offline exact-ILP timing. Results are in the [brief](../plans/fixed_load_service_milestone.md). |
| [Prompt-completion bonus](../../validation_output/soft_slo_pilot/20261103T092827Z_completion_bonus/) | 2026-11-03, `58303fd` + changes | Bounded offline and CPU/GPU evidence. Compare earlier prompt completion with gaps for requests already streaming. |
| [Registration-order check](../../validation_output/soft_slo_pilot/20261103T090031Z_registration_order/) | 2026-11-03, `5d99fe4` + changes | Both GPU orders passed. The tight-first CPU run failed its action-difference check. Use for sensitivity to ordering at equal arrival times. |
| [PH1 soft-SLO pilot](ph1_soft_slo_pilot_handoff.md) | 2026-11-03, `bcd6c93` + changes | Bounded CPU/GPU evidence. Find timing inputs, output-clock checks, ample-cache results, and the rebuild witness. |
| [Scheduler comparisons](scheduler_comparison_handoff.md) | 2026-10-18–26, multiple revisions through `35e0eab` | Bounded experiments, failed attempts and corrections, and explicit acceptance of the running-order policy and CPU batch. Find same-state integer comparisons and known PH1 failure cases. |
| [Adapted vLLM reference](adapted_vllm_reference_handoff.md) | 2026-10-18, GPU at `9b9273a` | Bounded CPU/GPU evidence. Find the upstream pin and mixed-batch and preemption checks. |
| [Live scheduler integration](lp_scheduler_integration_handoff.md) | 2026-10-05 and 2026-10-13, `276e5f4` and `9a6ca3c` + changes, respectively | Bounded original CPU milestone accepted. Corrected framework and later fixes have separate review records. Find replay, ordering, enumeration, and failure checks. |
| [EngineArgs](lp_engine_args_handoff.md) | 2026-10-11, `09e0515` + changes | CPU evidence and review addenda. Find Python engine configuration and rejected options. |
| [Preemption after decode](lp_scheduler_decode_preemption_reference_handoff.md) | 2026-10-10, `025a904` + changes | Bounded CPU/GPU evidence. Find recomputation after visible output, token comparison, and overgeneration. |
| [Real-weight prefill-preemption reference](lp_scheduler_preemption_reference_handoff.md) | 2026-10-10, `a177a3e` + changes | Bounded GPU comparison. Find token agreement after preemption during prefill. |
| [Dummy-weight preemption](lp_scheduler_preemption_gpu_handoff.md) | 2026-10-10 and 2026-10-13, `04beb87` + changes and `82609eb`, respectively | Bounded GPU evidence and corrected regression. Find eviction, readmission, recomputation, and cleanup. |
| [Native preemption execution](lp_scheduler_preemption_handoff.md) | 2026-10-10, `d7e0c7d` + changes | Bounded CPU evidence for native replay and recomputation. Acceptance at `04beb87` is recorded in the [GPU follow-up](lp_scheduler_preemption_gpu_handoff.md). |
| [Text inference driver](lp_inference_handoff.md) | 2026-10-06, `82c019a` + changes | Bounded CPU/GPU evidence. Find the small text smoke run and the raw-text EOS observation. |
| [Real-weight contention reference](lp_scheduler_contention_reference_handoff.md) | 2026-10-06, `e04ba4a` + changes | Bounded GPU comparison. Find token agreement against per-request references. |
| [Real-weight single-request reference](lp_scheduler_reference_handoff.md) | 2026-10-06, `e3e5647` + changes | Bounded GPU comparison. Find token agreement between chunked LP prefill and full-prompt reference prefill. |
| [Three-request contention](lp_scheduler_contention_handoff.md) | 2026-10-06 and 2026-10-13, `c69cdde` + changes and `82609eb`, respectively | Bounded CPU/GPU evidence. Find omission, later service, and the central/worker block-ID divergence. |
| [Mixed prompt/decode GPU check](lp_scheduler_mixed_gpu_handoff.md) | 2026-10-05, `f8eec6d` + changes | Bounded GPU pass with review recommendation. Find the two prompt-first mixed steps. |
| [Single-request GPU check](lp_scheduler_gpu_handoff.md) | 2026-10-05, `a3be58a` + driver | Bounded dummy-weight GPU milestone accepted. Find actions, completion, and restored cache. |
| [Executor failure interface](lpserve_plan_execution_failure_interface_handoff.md) | 2026-10-05, `f053afd` | CPU-checked correction. Find structured failures for malformed input before mutation. |
| [Initial native executor](lpserve_plan_execution_handoff.md) | 2026-10-05, `0afba0d` | CPU-checked implementation. Find prevalidation and prompt-first native mutation. |
| [Mapper idle contract alignment](state_mapping_idle_contract_handoff.md) | 2026-10-04, `1c9141a` | CPU-checked alignment. Find why ordinary idle handling moved to the scheduler. |
| [Mapper idle result](state_mapping_idle_result_handoff.md) | 2026-10-04, `d49b305` | Superseded CPU record. Find the earlier mapper-owned idle result and its tests. |
| [Read-only state mapper](lpserve_state_mapping_handoff.md) | 2026-09-22, `a0e35d7` and later corrections | CPU implementation evidence. Find the original snapshot inputs and follow-up fixes. |
| [Zero-valued action tie](lp_relaxation_zero_tie_fix_handoff.md) | 2026-09-21, `32036f6` | CPU-checked correction. Find the no-action zero tie rule and its first regression test. |
| [Standalone LP layer](lp_relaxation_implementation_handoff.md) | 2026-09-20, `f406eea` | Initial CPU implementation evidence. Find problem construction, solver behavior, and extraction tests. |
