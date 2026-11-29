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

## Agreed run plan (2026-11-28)

Provisional inputs for this study only. D-01–D-04 stay OPEN.

- **Matched limits.** Sarathi runs first-come first-served with a fixed chunk
  size. LP uses `b_max = c_max = chunk_size` and `s_max = max_num_seqs`,
  with `max_num_seqs < chunk_size` so Sarathi never exceeds the budget.
  Both use the same block manager and watermark and the full profiled cache.
- **Controls.** Use the existing timed coefficient with forecast 0, so
  `boost = 1 + clamp(elapsed / target, 0, 2)`. Decode reward is
  `rho * boost` and prompt-token reward is `boost / K`. Report `rho * K`,
  the number of prompt tokens one decode is worth. Analysis, not yet
  measured: with `rho = 1` and these limits, LP should behave like Sarathi.
- **Workload.** About 256 Poisson arrivals. Prompts are uniform in 64–768
  tokens and outputs in 16–128, with real TinyLlama weights on one A16,
  greedy decoding and `ignore_eos`. Each workload is saved and hashed.
  Calibration seeds 1 and 2, evaluation seeds 101–103. The drain limit is
  the last arrival plus 60 s.
- **Calibration.** (1) Measure single-request service times. (2) Choose
  the chunk size from {256, 512} with Sarathi only. (3) Choose the rate with a
  Sarathi-only sweep: 30–70% of batches are full and mix prompt and decode
  work, and the run drains. (4) Set the gap target to 2× a full-budget batch
  time and the first-token target to 3× the isolated first-token time of a
  median prompt. Adjust once if Sarathi's calibration miss rate is outside
  5–50%. (5) Tune LP at Sarathi's chunk size over `rho * K` in {1, 2, 0.5}
  and `rho = 1` (`rho * K = K`), with the boost on, plus the boost off at
  the chosen value. Select the
  setting with the fewest first-token misses whose gap-miss rate is no worse
  than Sarathi's. Freeze the settings before evaluation.
- **Evaluation.** Compare Sarathi with tuned LP, plus LP at `rho = 1` as a
  secondary arm. Run each policy in its own engine process with a warm-up,
  alternating which policy goes first.
- **Interpretation note.** Both schedulers inherit a discarded sample on
  the batch that finishes a prompt, so TTFT includes one extra batch
  compared with upstream Sarathi.

## Calibration data (2026-11-29)

Unity job 2393370 at `33c77ea`, one A16 on `gpu048`, 15 runs, all exit 0 with
no preemptions. Evidence is on Unity under
`benchmark_output/unity-jobs/20261129T042359Z/`. Observed, seed 1:

- Isolated 416-token prompt TTFT: Sarathi 111.9 ms (chunk 256) and
  105.3 ms (512). LP at `rho = 1` was 117.4 and 109.4 ms, scheduling
  about 1.4 ms per batch.
- Sarathi sweep: chunk 256 at 8 req/s has 43% full and mixed batches,
  stable TTFT across arrival quarters, median TTFT 275 ms, and gap p99
  57 ms. At 12 req/s and above, TTFT grows through the run for both
  chunk sizes. Chunk 512 at 8 req/s has median TTFT 382 ms and gap p99
  121 ms. The median full-budget batch at chunk 256 and 8 req/s is 52.2 ms.
- LP path check (`rho = 1`, chunk 256, 8 req/s, placeholder targets, one
  run): median TTFT 428 ms, gap p99 65 ms, scheduling 4.7 ms per batch
  median (10% of wall time). Planning outside the solver took longer than
  the solver itself (1.8 ms).

**Frozen 2026-11-29.** Chunk 256, 8 req/s, first-token target 336 ms
(3 × 111.9), and gap target 104 ms (2 × 52.2). With these targets, Sarathi
misses 37% of first tokens and 0.1% of gaps on calibration. Agreed rule
details:

- Choose the chunk size that is better on both Sarathi's median TTFT and its
  gap p99 at the chosen rate. This avoids the circularity of a target that
  depends on the chunk size.
- A qualifying rate must also show no TTFT growth across arrival quarters.
- The 5–50% band applies to first-token misses only. Sarathi keeps gaps
  near one batch, so a gap miss here roughly means a skipped decode.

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
