# LPServe Project Guide

Use [project status](docs/project_status.md) for the current milestone,
the [PH1 soft-SLO plan](docs/plans/ph1_soft_slo_milestone.md) for the agreed study,
and [Stella’s assignment](docs/plans/tasks_for_stella.md) for the fixed offline work.
Use [retained handoffs](docs/handoffs/README.md) for run records and
[dated status history](docs/project_status_history.md) for earlier milestones and explicit acceptance. Open historical records when
the question calls for them.

For a quick question, open only the named or immediately relevant source. For
substantial work, use the matching task route below. When searching ordinary
source, exclude generated run output. Open the specific artifact directory via
a handoff when investigating a selected run.

```sh
rg -g '!validation_output/**' -g '!**/validation_output/**' 'pattern'
```

## Sources by claim

| Claim | Source |
| --- | --- |
| Research goals, assumptions, and phase sequence | [Research context §2](docs/LP%20Scheduler%20Research%20Context.md#2-primary-research-goal) and [§19](docs/LP%20Scheduler%20Research%20Context.md#19-recommended-implementation-sequence). |
| Mathematical meaning | [Mathematical source](docs/math/main-llm-serving.tex). Start at `subsec:myopic_ilp` and `subsec:lp_relaxation` for the one-step integer linear program and Primal Heuristic 1 (PH1). |
| Required scheduler behavior | [Normative design](docs/lp_scheduler_design.md#table-of-contents). For gates, see [failure contracts](docs/design/execution_and_failures.md#14-failure-contracts), [acceptance checks](docs/lp_scheduler_design.md#15-testing-and-phase-acceptance-requirements), and the [decision register](docs/lp_scheduler_design.md#17-decision-register). |
| How scheduler, engine, sequence, and block management fit together | [Architecture summary](docs/lpserve_scheduler_architecture_summary.md) for orientation before the full audit. |
| Historical framework behavior | [Descriptive architecture audit](docs/lpserve_scheduler_architecture.md), pinned to `c3e014363dd50e1830d7c85c3d043eab69fdc9e5`. |
| Behavior at the checked-out revision | Inspect the affected LPServe source. When framework behavior affects implementation, compare those paths with `c3e0143`. Reinspect changes and preserve later findings with their own revision. Use this checkout for framework facts, including when inherited docs or other Sarathi, SLAI, or vLLM versions differ. |
| Chronology and observed evidence | Status and handoffs point to dated acceptance and run records. Use retained outputs and their tested revision, changes, environment, configuration, and workload for claims about a run. Runtime claims need observed results. |

For the rationale behind the corrected framework, see the historical Phase F.4
[R01–R21 decision record](docs/lp_scheduler_architecture_discussion_phase_F.4.md#decisions-and-directions-already-recorded). Read dated proposals in light of
the later decisions in that record and the [design revision boundary](docs/lp_scheduler_design.md#21-revision-boundary).

## Task routes

| Task | Start here |
| --- | --- |
| Research or math | Research goals and the relevant TeX formulation above. Check the [downstream revision warning](docs/LP%20Scheduler%20Research%20Context.md#downstream-mathematical-revision) before using later heuristics, the dual, model predictive control, or equivalence claims. |
| LP solve and integer extraction | [Design §9 interfaces](docs/lp_scheduler_design.md#9-pure-phase-d-interfaces), [§10 extraction](docs/lp_scheduler_design.md#10-whole-action-extraction), the formulation in §7, and invariants in §11. Follow `solve_and_extract` in [lp_relaxation_scheduler.py](lp_relaxation_scheduler.py) and check the matching TeX sections. |
| Read-only state mapping | [Design §12](docs/design/state_mapping.md#12-read-only-phase-e-state-mapping). Follow `map_scheduler_state` in [lpserve_state_mapping.py](lpserve_state_mapping.py). |
| Native plan execution | [Design §13](docs/design/execution_and_failures.md#13-validated-phase-f-action-execution) and [§14 failure contracts](docs/design/execution_and_failures.md#14-failure-contracts). Follow `execute_plan` in [lpserve_plan_execution.py](lpserve_plan_execution.py). |
| Live scheduler and engine integration | Follow [LPScheduler](sarathi/core/scheduler/lp_scheduler.py), [EngineArgs](sarathi/engine/arg_utils.py), and [BaseLLMEngine.step](sarathi/engine/base_llm_engine.py). Check [MVP limitations](docs/lp_scheduler_design.md#16-known-inherited-framework-limitations-in-mvp-compatibility-mode) and applicable integration gates. For tensor or pipeline parallelism, start with the [approved future design](docs/design/future_parallelism.md#19-approved-future-tp-and-pp-extension) and [research context §22.2](docs/LP%20Scheduler%20Research%20Context.md#222-approved-future-parallelism-extension-2026-10-18). |
| Experiment interpretation | Pick the run from [the handoff index](docs/handoffs/README.md) or [the controlled baseline reference](docs/experiment_reference.md). Use [research context §16](docs/LP%20Scheduler%20Research%20Context.md#16-baseline-comparison-policy) for comparison policy and the [running-order policy record](docs/research/running_order_policy.md) for its accepted coefficients and proposed strict waiting priorities. |
| Unity operation | Follow the [execution rules](AGENTS.md#execution-and-reporting) and use the Unity guide for [Mac batch jobs](docs/unity_setup.md#submit-monitor-and-collect-from-the-mac) or [working inside an existing allocation](docs/unity_setup.md#working-inside-an-existing-allocation). |
| Manuscript editing or review | Read [docs/math/AGENTS.md](docs/math/AGENTS.md), [writing guidelines](docs/math/WRITING_GUIDELINES.md), and [the current assignment](docs/math/EDITING.md). Follow active TeX dependencies only as needed. |

Use [AGENTS.md](AGENTS.md) for repository-wide rules and the [workflow reference](docs/workflow.md)
for implementation prompts, validation, authorized commits, and record updates.
