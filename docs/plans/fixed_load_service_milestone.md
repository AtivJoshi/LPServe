# LPServe fixed-load service study

## Research question

At one contended arrival rate, how close does LPServe come to native Sarathi
on first-token latency and streaming gaps, and how much time does LPServe
spend planning each batch?

## First comparison

Run both schedulers in the same LPServe engine with the same model, hardware,
requests, and arrival times. Use one rate at which prompt processing and token
generation compete for batch space. Use a common first-token target and a
common target for successive-token gaps. Choose provisional targets and policy
settings during calibration, then freeze them before evaluating on separate
arrivals. Give both schedulers enough cache to avoid evictions and verify that
none occurred.

Keep the current one-step formulation. Start with two proposed controls.

- A bounded urgency boost based on elapsed time relative to the target. Use
  time since arrival before the first token and time since the last verified
  output after that.
- The reward for generating one token relative to the reward for processing
  a full nominal prompt chunk. Keep request importance equal.

The batch-time forecast and prompt-completion bonus are separate follow-ups.
Primal Heuristic 1 (PH1) is the existing live path. It solves a relaxed problem
and turns its result into whole actions. Live use of the exact integer linear
program (ILP) is experimental and remains open pending timing evidence and a
decision. [Soft service-target plan](ph1_soft_slo_milestone.md)

Then repeat the workload with less cache as a diagnostic. Check whether memory
limits admission or forces eviction. Record evictions, repeated work, and
whether and when requests resume. An eviction after output begins can reset
the count used to stop generation, changing the amount of work a request
receives. Use the pressure run to describe behavior. A service comparison
through evictions requires a shared, validated output limit. [Pilot evidence](../handoffs/ph1_soft_slo_pilot_handoff.md#gpu-evidence)

## Evidence

- Measure arrival to the first verified engine output and gaps between
  successive verified output tokens. Report target misses and their size.
  Use a fixed drain limit and account for every offered request, including
  rejections, failures, and unfinished work. Count overdue missing first
  tokens and overdue open gaps as misses. Report unresolved events separately.
- Report solver time for LPServe and total scheduling time for both policies.
  LPServe's total includes state capture, reward calculation, solving,
  whole-action selection, validation, and applying the plan. Measure service
  in wall-clock time through the existing serving path.
- Compare exact ILP and PH1 offline on a few identical saved states from both
  cache settings, with the same rewards and constraints. Time both planning
  paths through a validated plan. Record solver failures or limits, action
  differences, and any loss in PH1's objective value. Keep these diagnostics
  outside the timed serving runs.

## Stopping point

Stop after reporting the fixed-load comparison, paired planning timings, and
tight-cache diagnostic. Leave the acceptable service difference versus Sarathi
and the acceptable live solver overhead open. Any later claim of matching
service or acceptable live overhead needs agreed criteria and fresh runs. A
capacity claim needs measurements across arrival rates.

Use the [project guide](../../PROJECT_GUIDE.md) for source authority. The
[manuscript](../math/main-llm-serving.tex) defines the math, the
[scheduler design](../lp_scheduler_design.md) governs implementation, the
[architecture audit](../lpserve_scheduler_architecture.md) describes the
audited framework, and [project status](../project_status.md) records progress.
Preserve the existing OPEN decisions and BLOCKERs. Set exact commands, focused
checks, and the run matrix in the Claude Code discussion. Develop and run
focused CPU checks on the Mac. Use a Unity batch job for GPU validation when
needed. On an allocated node, run directly in the existing repository Python
environment. [Unity setup](../unity_setup.md#working-inside-an-existing-allocation)
