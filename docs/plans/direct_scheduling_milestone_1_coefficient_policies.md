# Milestone 1 — Preliminary coefficient policies

Planned on 2026-12-22 at `40c97a4` on `main`. This is Milestone 1 of the
[direct integer scheduling research sequence](direct_integer_scheduling_milestones.md).
Its purpose is to establish a small set of interpretable, provisional
coefficient policies for subsequent scheduling-algorithm comparisons.

## Research goal and scope

Develop an SLAI-like coefficient policy that uses the spare time available
to relaxed decode streams to progress prefills, while keeping tight-target
streams responsive and accounting for the targets of all streams. Support
arbitrary finite positive per-request soft SLOs (service-level objectives)
for time between tokens (TBT) and time to first token (TTFT). Class defaults
are convenient workload inputs. The coefficient calculation must use each
request's actual target. Start with equal request importance.

Preserve the current linear [ILP](../math/main-llm-serving.tex), its
feasibility constraints, [PH1 scheduler design](../lp_scheduler_design.md),
and physical allocation and execution contracts. Use PH1 for live LP
scheduling and the exact integer linear program (ILP) offline on selected
states. The existing Sarathi-like configuration from the
[fixed-load study](fixed_load_service_milestone.md) and a constant-coefficient
control provide comparison points. Keep the experimental prompt-completion
bonus disabled for the principal comparisons.

Seek similar service behavior to native SLAI on matched workloads. Construct
coefficients from request and resource facts independently of native SLAI's
chosen batch. Action differences are expected and should help explain the
behavior of PH1 and the exact optimization problem.

## Native SLAI reference

At the starting revision, the inherited
[SLAI scheduler](../../sarathi/core/scheduler/slai_scheduler.py) supports a
per-request TBT target and falls back to the scheduler's default target. It
maintains a running mean of observed batch durations. The last schedulable
time for a decode is derived from the end of its last batch plus its TBT
target minus an offset times that mean duration. SLAI considers a decode
critical when the current time reaches that threshold. Within the critical
and noncritical decode groups it considers earlier last schedulable times
first, with arrival time used for ties. It serves paused prefills before new
prefills and considers noncritical decodes afterward if resources permit.
Its waiting order can be first-come, first-served (FCFS) or shortest-prompt
first (SPF), with an additional optional priority rule.

These facts guide the coefficient experiments. Verify the native behavior
and configuration at the tested revision. A critical/noncritical distinction
alone captures only part of the native scheduling preference.

## Candidate coefficient policies

Start with the following decode-reward alternatives. For request $i$, let
$T_i$ be its TBT target, $l_i$ the time of its last verified visible output
token, $t$ the current decision time, $e_i=t-l_i$ the elapsed time, and
$s_i=l_i+T_i-t$ the remaining time until its next token is due. Let $\bar d$
be a cheap running estimate of observed batch duration.

| Alternative | Information used for decode urgency |
| --- | --- |
| Constant reward | Uniform positive decode reward, independent of timing |
| Normalized elapsed time | Continuous urgency increasing with $e_i/T_i$ |
| Deadline slack | Continuous urgency increasing as $s_i$ decreases |
| SLAI-inspired criticality | Higher urgency as $s_i$ reaches a threshold based on an offset times $\bar d$ |

These are starting points for the experiments. Choose simple finite,
nonnegative reward functions with positive useful-work rewards, reasonable
bounded scales, and a documented relationship between the reward for one
decode and the reward per prefill token. Explore whether continuous priority
within the critical and noncritical groups improves on two-level urgency.
Document the duration measurement and initialization, behavior before a
request's first visible token, and treatment of expired targets. Use a
coherent time base and fix all coefficients for each scheduling decision.
The native batch-end clock and the verified-output clock have different
measurement boundaries. Preserve verified output as the service clock,
including through recomputation.

Initially hold the prefill reward, preemption penalty, and other policy and
capacity inputs fixed across the decode-urgency comparisons. Then investigate
prefill-length and continuation preferences through the existing per-token
prefill reward or rank inputs, and optionally evaluate TTFT-based prefill
urgency. Keep useful work positively valued, distinguish coefficient changes
from rank or capacity changes, and record any interaction with the number of
tokens required by a prefill. All selected coefficients and settings remain
provisional experimental inputs under D-01–D-07 as applicable.

## Evaluation sequence

1. **Policy and same-state checks.** Use hand-built CPU cases and saved
   snapshots to isolate critical versus relaxed streams, ordering within a
   criticality group, different elapsed times and deadlines, several target
   values, mixed prefill/decode contention, and prefill-length or
   continuation effects. Compare PH1 and exact ILP under the same coefficients
   and constraints. Record the coefficients, selected actions, integer
   objective values, losses relative to the exact optimum, and feasibility.
   When a native SLAI or Sarathi plan can be compared from the same state,
   check its ILP legality before scoring and record any conflicting constraint.
2. **Calibration.** Start with ample cache and verify that preemptions are
   absent in the principal runs. Select targets and workloads that produce
   meaningful prefill/decode competition. Include a two-group tight/relaxed
   setting and preferably a further workload with heterogeneous per-request
   targets. Compare urgency functions and scales on calibration workloads.
   Use native SLAI, native Sarathi, the existing Sarathi-like PH1 policy and
   the constant-reward PH1 control as appropriate comparison points.
3. **Frozen evaluation.** Select a bounded, interpretable SLAI-like candidate
   using predeclared calibration criteria. Freeze the formula, scales, ranks,
   settings, and evaluation criteria before independent evaluation workloads.
   Conduct matched GPU service comparisons between the selected PH1 policy,
   its controls, and native SLAI and Sarathi. If findings motivate further
   tuning, use a fresh independent evaluation. Match the engine, model, GPU,
   arrivals, requested output work, targets, capacities where compatible, and
   measurement boundaries. Pass the actual per-request TBT through the native
   [engine request interface](../../sarathi/engine/base_llm_engine.py) and
   verify that SLAI uses it. Record scheduler-specific configuration differences
   that affect interpretation. Pressure cases can be separate diagnostics
   for eviction, recomputation, and output-clock continuity.

Use the existing [soft-SLO pilot](../../scripts/soft_slo_pilot.py),
[fixed-load harness](../../scripts/fixed_load_study.py), and
[offline exact-ILP comparison](../../scripts/fixed_load_offline_compare.py)
as starting points. Reuse the existing verified output-clock and measurement
mechanisms. Make focused experiment and policy changes and add checks for
the newly supported inputs and behavior. Complete relevant CPU checks and a
bounded GPU smoke check before the broader runs.

## Measures and interpretation

- Report TTFT and TBT from verified engine output, target miss rates and
  amounts of excess, and latency distributions and tails. Show results by
  target group and include a per-request view when targets vary continuously.
- Measure useful throughput, decode omissions, prefill progress, completion,
  unfinished work, failures, scheduler CPU time, and model execution time.
  Account for every offered request over the stated arrival cohort and drain
  boundary. In pressure diagnostics report victims, discarded work,
  recomputation, and readmission and resume behavior.
- Use the exact ILP to distinguish coefficient preferences from PH1 extraction
  effects. Explain poor outcomes that occur even at the exact optimum.
  Separate tested same-state results from service outcomes, where scheduler
  overhead and changing arrivals affect later decisions. Check the output
  counts and physical execution invariants as well as aggregate metrics.

## Execution and record

Claude may design the detailed experiments and make routine choices about
policy formulas, settings, datasets, targets, seeds, runs, recovery from
experiment failures, and selection of a provisional candidate. Record the
experiment design as it develops and append decisions and results to this
file. Retain machine-generated output and link it here. Each result must
identify the tested revision or base plus changes, hardware and allocation,
Python environment, actual commands, settings, workloads, observations and
failures. For autonomous decisions, record the reasoning, implications, and
any limitations. Follow the repository's [workflow](../workflow.md),
[source authority](../../PROJECT_GUIDE.md), and
[Unity existing-allocation procedure](../unity_setup.md#working-inside-an-existing-allocation).

## Completion boundary

Complete Milestone 1 with a provisional SLAI-like policy (including its
frozen formula and settings), the frozen Sarathi-like and uniform controls,
CPU and same-state evidence, matched GPU service results, and a recommendation
explaining the policy's observed strengths and limitations. A bounded,
interpretable policy is sufficient for the next milestone. Further SLAI
optimization can be considered separately.

State the remaining gaps if execution is blocked or evidence is inconclusive.
New normative coefficient defaults, approximation guarantees, general
fairness or completion guarantees, and recovery or overhead acceptance
criteria remain OPEN. Changes to the mathematical model, native resource
and execution contracts, and other research milestones require separate
authorization. This milestone is for preliminary coefficient-policy
development and evaluation. The direct integer constructor begins in
Milestone 2.

## Experiment record

Pending. Append the detailed choices, evidence, failures and final frozen
policy recommendation here as the milestone progresses.
