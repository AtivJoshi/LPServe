# Direct integer scheduling research milestones

Recorded on 2026-12-22 at `0a35c0c` on `main`. This is the proposed
next-stage research sequence following the PH1 service and planning-time
studies. It combines the direct-scheduling proposal and the discussion of
prefill allocation and the Lagrangian heuristic. Individual experiments and
implementation changes require their own scoped assignments and decisions.

## Goal and starting point

Construct feasible integer batches efficiently from the current one-step
objective and arbitrary supported coefficient policies. Study how much
objective value is lost by replacing PH1, and whether reducing scheduling
overhead improves service. Use the same batch constructor with different
coefficient policies and candidate-ranking methods.

The [mathematical formulation](../math/main-llm-serving.tex) and
[scheduler design](../lp_scheduler_design.md) govern the current behavior.
Begin with the corrected integer linear program (ILP), full-context
allocation, and its existing feasibility constraints. PH1, which solves the
linear relaxation and extracts whole actions, and the offline exact ILP are
the reference methods. The [fixed-load study](fixed_load_service_milestone.md)
provides the existing Sarathi-like settings, saved-state comparisons, and
planning-time measurements. The [soft-SLO study](ph1_soft_slo_milestone.md)
provides the SLAI-style mixed-target and Sarathi-style common-target goals.

## Milestone 1 — Establish preliminary coefficient policies

The [dedicated Milestone 1 plan](direct_scheduling_milestone_1_coefficient_policies.md)
sets out the SLAI-like policy investigation, comparison arms, and expected
evidence.

- Reuse the existing Sarathi-like study configuration as one provisional
  comparison point and establish a simple SLAI-like policy for requests with
  different service targets. Include a uniform-coefficient control.
- Specify the decode reward, reward per prefill token, preemption penalty,
  any timing inputs, ranks, and capacity settings. Use PH1 and same-state
  exact ILP comparisons to check whether the policies favor their intended
  service behavior. Check native plans against the ILP constraints before
  scoring them.
- Freeze each selected setting for subsequent algorithm comparisons. A
  bounded, interpretable SLAI-like policy is sufficient to start the next
  milestone. Broader policy tuning can continue separately.

Complete this milestone with documented provisional policy settings and
same-state checks.

## Milestone 2 — Construct integer batches directly

- Develop a simple CPU-testable constructor using the existing immutable
  scheduling snapshots. Rank execution candidates using coefficient values
  and use the current token, execution-count, cache, resident-count, and
  eligibility constraints to accept whole actions. Explore marginal-utility
  and full-chunk-utility rankings with the same constructor.
- Maintain running resource totals as actions are added. Preserve useful
  progress whenever a legal useful plan exists under the current model, even
  if the first execution requires a costly preemption. Validate the complete
  integer plan and use the original objective to score it. Follow the
  existing failure contracts if no legal useful plan exists.
- Compare the direct constructor with PH1 and the exact ILP on identical
  saved and synthetic states. Reuse the existing
  [offline comparison harness](../../scripts/fixed_load_offline_compare.py)
  and [exact ILP solver](../../scripts/exact_integer_plan.py). Investigate
  cheap optimality certificates, such as attaining the upper bound obtained
  by relaxing all shared resource constraints except the token budget.

Complete this milestone with a solver-free planner and same-state
feasibility, objective, and planning-time results. Live scheduling and GPU
execution are later milestones.

## Milestone 3 — Optimize prefill-token allocation during trials

- For a fixed tentative execution and victim set, reserve one token per
  execution and allocate remaining tokens to selected prefills in descending
  per-token reward, respecting their chunk limits. Under full-context
  allocation and the current linear objective, this is optimal for that
  fixed membership. A rejected prefill receives zero tokens.
- During a candidate trial, compare the best token allocation for the new
  membership with the previous batch, including the utility of displaced
  tokens and any additional eviction penalties. Continue considering
  candidates when the token budget is fully allocated if redistribution or
  a permitted replacement remains possible. Test cases with an exhausted
  execution-count limit separately.
- Start with a sorted list of selected prefills. Its redistribution work is
  at most $O(n S_{\max})$ over $n$ candidates. Consider a tree of
  cumulative token counts and rewards only if the measured cost justifies
  it. These bounds concern token allocation. Measure victim selection and
  the other planner stages as well.
- Evaluate the experimental prompt-completion bonus separately with its
  terminal reward semantics. Exact redistribution for that extension
  requires its own derivation.

Complete this milestone with controlled comparisons against the simpler
constructor showing objective changes, chunk allocations, and additional
planning time.

## Milestone 4 — Improve admissions and preemption

- Examine unnecessary small admissions under full-context allocation.
  Measure the original objective gain, the valuable work displaced, admission
  blocks, retained cache, and later effects on the requests.
- Select victims according to the actual block and resident-slot deficits,
  their recovery and eviction penalties, and any displaced execution utility.
  Compare simpler greedy choices with alternatives such as a single
  sufficient victim. Remove redundant victims where feasible and compare
  the final objective. Preserve legal useful execution when eviction is
  necessary.
- Compare victim-free and eviction-aware construction and investigate bounded
  request replacements where an earlier greedy choice blocks valuable work.
  Score the completed alternatives under the same objective.
- Study repeated evictions, recomputation, slow readmission, and starvation.
  Separate one-step planner quality from the long-term behavior of the
  coefficient policy. Test watermark changes, admission preferences, eviction
  limits, or waiting-time and eviction-history rewards as explicit experimental
  changes. Changes to the formulation, implementation contract, or hard
  constraints require approval and traceability before implementation.

Complete this milestone with evidence of the effects on batch utility,
admission behavior, victim selection, and service progress. General
completion and fairness guarantees remain open.

## Milestone 5 — Test the value of dual prices

- Obtain resource prices from existing offline LP solves first and use them
  to order candidates in the same constructor. Compare with the direct
  coefficient-based rankings for every frozen policy. Evaluate the actual
  integer utility, including displaced work and eviction penalties.
- If prices provide a useful improvement, investigate the compact dual,
  warm starts from previous decisions, and bounded iterative price updates.
  Check any proposed compact representation mathematically and against the
  reference LP objective. Measure the cost of obtaining and using the prices.
  A dual bound used to assess a batch must be evaluated for that batch's
  current snapshot.
- Choose whether to pursue live price updates based on their measured value
  and cost. The direct constructor can serve as the basis of a revised PH2
  independently of that decision. The current manuscript's PH2 requires
  consistency review before adoption.

Complete this milestone with a comparison of coefficient-based and
price-based planning and a decision on the value of further dual work.

## Milestone 6 — Reduce planning-input and state-capture overhead

- Use compact planning inputs and avoid constructing LP matrices or unused
  fractional-solution records for the direct planner. Reuse existing scheduler
  and allocator mechanisms.
- Maintain request facts at the relevant registration, admission, completion,
  and preemption boundaries. Keep the native scheduler collections and block
  manager authoritative. Compare the incremental view against the full
  mapper on every decision in focused validation runs, including eligibility,
  block demand and recovery, ordering, and resource totals.
- Evaluate the current coefficients and rank information at decision time.
  Arbitrary state-dependent policies may change a request's reward even when
  its intrinsic state is unchanged. Only reuse scores when their validity is
  established.
- Retain complete plan legality checks and current-state prevalidation before
  native mutation. Moving full audits to state-transition boundaries or
  changing snapshot and prevalidation contracts requires a recorded design
  decision. Measure work moved to registration, completion, or other lifecycle
  events as part of total scheduler CPU overhead.

Complete this milestone with equivalence and timing evidence for compact
and incremental inputs, including focused CPU state-mapping and validation
checks.

## Milestone 7 — Integrate and evaluate live scheduling

- Integrate the selected planner with the native executor and establish
  correctness of live state transitions and output on focused CPU cases.
  Keep executor changes, live integration, and GPU validation distinct.
- On Unity, start with bounded GPU correctness checks, then conduct controlled
  comparisons across cache pressure, workloads, and coefficient policies.
  Compare native Sarathi and SLAI separately under matched settings. Use
  the same engine, model, hardware, arrival traces, request work, and
  measurement boundaries within each comparison. Measure useful throughput,
  time to first token (TTFT), time between tokens (TBT), target misses,
  evictions, recomputation, completion, unfinished work, and failures.
- Report planning time by stage and end-to-end service, including lifecycle
  work moved outside the scheduler timer. Agree on comparison settings and
  acceptance criteria before the relevant evaluation.

Complete this milestone with live correctness evidence and retained GPU run
records for the selected planner. Follow the repository's
[implementation and validation workflow](../workflow.md#implementation-and-validation)
and existing [Unity allocation procedure](../unity_setup.md#working-inside-an-existing-allocation).

## Common evaluation and decision boundaries

For Milestones 1–5, compare each candidate on identical snapshots using the
same frozen coefficient policy, constraints, and numerical conventions. Use
saved states from the fixed-load and service-target studies and synthetic
difficult cases, including extreme coefficient differences, partial prefills,
full token or execution budgets, small admissions, memory pressure, and
forced and optional eviction. Record valid and invalid plans, failures,
objective value and loss against the exact ILP, differences from PH1, and
planning time. Preserve multiple-optimum and tie cases. A small observed
objective loss is evidence for the tested states. General approximation
guarantees require a proof.

The high-level sequence leaves the existing OPEN decisions and BLOCKER gates
in force, including D-01–D-04 (coefficient policies), D-23 (approximation
guarantee), F02 (repeated lost work), and Q11 (recovery and overhead criteria).
Incremental physical KV-cache allocation would change the resource model and
is a separate potential research task. Record experimental alternatives and
approved contract changes in the applicable authoritative documents. The new
milestones are proposed research and await implementation and validation.
