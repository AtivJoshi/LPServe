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
  the number of prompt tokens one decode is worth. With `rho = 1` and
  these limits, decodes always win. Prompt order is oldest-first only with
  the boost on; with the boost off it is a solver tie (see "Tie-breaking
  check").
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

## LP tuning data (2026-11-29)

Unity job 2393653 at `57ad5a0`, one A16 on `gpu051`, seeds 1 and 2
pooled, frozen calibration settings. Evidence is on Unity under
`benchmark_output/unity-jobs/20261129T045304Z/`.

| Setting (`rho * K`, boost) | First-token miss | Gap miss | Scheduling per batch |
| --- | --- | --- | --- |
| Sarathi | 44.3% | 0.09% | 0.08 ms |
| 256, on | 62.1% | 0% | 4.75 ms |
| 256, off | 49.8% | 0% | 4.54 ms |
| 2, on | 62.3% | 19.1% | 5.17 ms |
| 2, off | 52.7% | 0% | 4.49 ms |
| 1, off | 56.2% | 0% | 4.51 ms |
| 0.5, off | 71.1% | 32.7% | 6.67 ms |

- With the boost on, `rho * K` of 1 and 0.5 failed the no-preemption check
  on both seeds (179–438 preemptions). Every preemption happened with 63–64
  residents, at the `max_num_seqs = 64` limit, and almost every victim had
  already produced output. With ample cache, PH1 traded a resident for a
  waiting prompt worth more than the penalty of 1. At 0.5, only 52 and 102
  of 256 requests finished by the drain limit. This relates to open F02 and
  the preemption penalty (κ, D-01–D-04).
- Turning the boost off gave fewer first-token misses at every `rho * K`.
  The cause is not yet explained.
- Under the agreed rule, 256 with the boost on is the only boost-on setting
  that meets the gap condition. The boost-off run at that value has fewer
  first-token misses and meets the gap condition too.

**Frozen 2026-11-29.** The tuned LP arm is `rho * K = 256` (`rho = 1`) with
the boost off. The secondary arm is `rho = 1` with the boost on, so the two
LP arms differ only in the urgency boost. Settings that preempted with
ample cache are excluded from the service comparison. Interpretation: with
equal priorities, the first evaluation mainly tests whether LP can match
Sarathi, and at what scheduling cost.

## Evaluation results (2026-11-29)

Unity job 2394221 at `d9c12c1`, one A16 on `gpu051`, seeds 101–103, frozen
settings, rotating arm order. All 9 runs drained with no preemptions,
failures, unfinished requests, or unresolved events. Evidence is on Unity
under `benchmark_output/unity-jobs/20261129T053437Z/`.

| Arm | First-token miss | Mean miss size | Gap miss | Gap p99 | Scheduling per batch |
| --- | --- | --- | --- | --- | --- |
| Sarathi | 39.2% | 84 ms | 0.13% | 57–59 ms | 0.07 ms |
| LP, `rho = 1`, boost off | 47.3% | 276 ms | 0% | 63–66 ms | 4.15 ms |
| LP, `rho = 1`, boost on | 56.4% | 208 ms | 0% | 63–66 ms | 4.36 ms |

- Sarathi had fewer first-token misses than both LP arms in every seed, and
  the boost-off LP arm beat the boost-on arm in every seed.
- LP planning took about 10% of wall time. The solver accounted for 41%
  of planning (1.7 ms). Whole-action selection took 0.75 ms, precommit
  validation 0.53 ms, state capture 0.49 ms, and problem build 0.43 ms.
- LP ran fewer, fuller batches than Sarathi (for example 940 vs. 1,096 on
  seed 101). That fits queueing caused by planning time, but whether
  overhead alone explains the gap has not been tested.
- These are three seeds at one load on one GPU. The acceptable service
  difference and the acceptable live overhead remain open.

## Diagnostics (2026-11-29)

Unity job 2394535 at `252237b`, one A16 on `gpu051`, 7 runs, all exit 0.
Evidence is on Unity under `benchmark_output/unity-jobs/20261129T055503Z/`.

**Overhead-matched control.** Sarathi with a 4.1 ms busy wait after each
decision (seeds 101–103) missed 54.9% of first tokens. The tuned LP arm
missed 47.3% and undelayed Sarathi 39.2%. LP had fewer misses than delayed
Sarathi in every seed (32 vs. 38%, 50 vs. 57%, 59 vs. 70%), but a longer
slow tail on seeds 102 and 103 (90th-percentile TTFT 1,282 vs. 1,001 ms and
1,591 vs. 933 ms). So at matched overhead, LP's choices did better than
Sarathi's on first-token misses. Planning time accounts for the whole gap
to Sarathi, and more. The fixed 4.1 ms delay only approximates LP's
overhead, which varied from 3.8 to 4.6 ms per seed. Which decisions differ
is not yet known.

**Tight cache (seed 101, 651 blocks).** That is 60% of LP's full-cache
peak of 1,085 blocks (Sarathi's peak was 862). Both arms drained.

| | Preemptions (requests) | Repeated prompt tokens | Resume to next token | Overgenerated requests | TTFT p90 |
| --- | --- | --- | --- | --- | --- |
| Sarathi | 5 (5) | 1,766 | median 169 ms, max 257 ms | 5 of 5 (up to 127 for 112) | 987 ms |
| LP | 12 (6) | 9,506 | median 3.2 s, max 9.8 s | 6 of 6 (up to 264 for 92) | 5,030 ms |

Every preemption came after output began, and every preempted request
produced more tokens than requested (inherited D-22). The two arms did
different amounts of work, so these runs describe behavior and do not
compare service. Full-cache reruns reproduced the evaluation within about
2 points of first-token miss rate.

**Offline exact ILP versus PH1.** The comparison used 51 saved states (28
from full-cache evaluation runs, 23 from the tight-cache LP run, with 1–46
requests each), the same rewards and constraints, both planners timed
through a validated plan, and 5 repeats each. It ran on the Mac (arm64),
not the Unity CPU. PH1 lost no objective value on any state. 40 states had
identical actions and 11 were ties with different actions. Neither planner
failed or hit the 10 s limit. Median planning time was 1.07 ms for PH1 and
0.86 ms for the exact ILP with full cache, and 1.36 ms and 1.60 ms with
tight cache. This is timing evidence for the OPEN live-ILP decision, from
small states only.

**Tie-breaking check (offline, 2026-11-29).** The 14 saved boost-on
evaluation states were re-solved with PH1 and the boost removed. 9 plans
were unchanged. 5 gave the prompt budget to different requests, with the
same decode count. With the boost off, every prompt token has the same
reward, so the order comes from the solver vertex and extraction, not
arrival. In 2 of the 5, it finished short prompts that boost-on skipped.
Hypothesis, not yet tested on whole runs: this non-FCFS tie-breaking
explains why the boost did worse, why LP beat delayed Sarathi, and LP's
longer slow tail.

## Eviction study (approved 2026-11-29)

Question: under memory pressure that forces evictions, how do Sarathi and
LP compare on TTFT, gaps, evictions, recomputed work, and resume time, when
both do the same amount of work?

1. **Shared stop rule (implemented at `8bbbecd`).** `Sequence.check_stop`
   compared `len(output_token_ids)` with `max_tokens`, and
   `reset_for_recompute` empties that list, so evicted requests generated
   extra tokens (D-22). It now compares the cumulative
   `state.num_output_tokens`: one line in
   `sarathi/core/datatypes/sequence.py`, for every scheduler. Merged
   outputs stay in the prompt, and the D-22 output-representation question
   stays OPEN. Tests and reference drivers that encoded the old
   overgeneration were updated.
2. **LP eviction penalty (P07 family, provisional input).**
   `gamma_i = gamma_0 + kappa * L_i`. `L_i` is the computed tokens lost by
   evicting `i`: prompt tokens processed for a partial prefill, and
   `prompt_len + max(output_len - 1, 0)` for a decode. Use `gamma_0 = 1` and
   `kappa = 1/256` (the largest prompt-token reward with the boost off), so
   evicting and later rebuilding never earns net reward. This is a driver
   coefficient function, with no production change.
3. **Arms.** Sarathi, tuned LP (`gamma = 1`, `kappa = 0`), and tuned LP with
   the penalty.
4. **Runs.** Frozen settings, seeds 101–103 (nothing is tuned on them). Cache
   at 80% and 60% of Sarathi's seed-101 full-cache peak of 862 blocks, that
   is 690 and 517 blocks. 18 runs.
5. **Gates and measures.** Zero output-count mismatches, and all failures
   and unfinished work reported. Measure service, evictions after output,
   recomputed prompt tokens, time from eviction to readmission and to the
   next token, and the context size of each victim.
6. **Hypotheses.**
   - LP evicts larger contexts than Sarathi's newest-first rule does.
   - Repeated evictions come from rebuild work earning reward; `kappa`
     should remove these.
   - Slow resumption comes from LP lacking Sarathi's rule of blocking the
     queue until the evicted request fits; the penalty does not change this.
     Such a rule would be a formulation change and is out of scope.

### Eviction results (2026-11-29)

Unity job 2398531 at `8bbbecd`, one A16 on `gpu051`. All 18 runs drained
with zero output-count mismatches and no failures. Values are pooled over
seeds 101–103.

| Cache, arm | TTFT miss | Median TTFT | TTFT p90 | Evictions | Repeated prompt tokens | Victim context (median) | Eviction to readmission (median, max) |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 690, Sarathi | 71.1% | 995 ms | 1,952 ms | 17 | 7,889 | 550 | 0.1 s, 0.4 s |
| 690, LP | 62.0% | 581 ms | 5,700 ms | 35 | 26,353 | 777 | 3.2 s, 24.9 s |
| 690, LP + penalty | 63.4% | 614 ms | 4,095 ms | 32 | 22,817 | 742 | 6.0 s, 33.8 s |
| 517, Sarathi | 88.7% | 2,864 ms | 5,187 ms | 28 | 11,843 | 459 | 0.05 s, 0.3 s |
| 517, LP | 66.4% | 789 ms | 13,159 ms | 65 | 47,536 | 766 | 6.8 s, 45.4 s |
| 517, LP + penalty | 69.0% | 1,173 ms | 11,736 ms | 85 | 60,399 | 725 | 8.9 s, 41.1 s |

Gap miss rates stayed at or below 0.2% in every arm. Pooled gaps hide the
few long post-eviction gaps. LP planning took 5.2–6.3 ms per batch.

- Under pressure, LP had fewer first-token misses than Sarathi at both cache
  sizes, pooled, and in 5 of the 6 seed and cache pairs. The exception was
  seed 101 at 690 blocks (Sarathi 46.9% vs. LP 53.5%). LP's slow tail was
  much longer. Its evicted requests
  waited seconds to come back, against about 0.1 s for Sarathi.
- Hypothesis 1 holds: LP's victims were larger (725–777 tokens against
  459–550). LP also evicted 2–3 times as often and redid 3–5 times as much
  prompt work in the same memory.
- Hypothesis 2 is not supported. The penalty did not reduce evictions (32
  vs. 35 at 690, 85 vs. 65 at 517) or repeats (at most 2–3 per request in
  both). Likely reason: these evictions are forced by memory, and pricing
  large victims shifts LP toward smaller ones, so it needs more of them.
- Hypothesis 3 is consistent with the data. Sarathi's rule of blocking the
  queue until the evicted request fits brings evicted requests back fast,
  but it stalls new arrivals, so its median TTFT rises. LP lets new arrivals
  through and leaves evicted requests waiting. That is a tradeoff, not a
  uniform loss.

## Bringing LP's service close to Sarathi (approved 2026-12-01)

Goal (user, 2026-12-01): service close to Sarathi's, putting the tail ahead
of the median. The goal is not to copy Sarathi's decisions. LP keeps its
design: voluntary eviction, and priority that can outrank age. No precedence
or head-of-line rows. The user authorized the three steps below, the Unity
runs, and autonomous decisions, recorded here.

A light simulation on the Mac guided the plan. It ran the real PH1 planner
and a copy of Sarathi's rules over a model of the cache (16-token blocks,
full-context admission, the watermark, recomputation, cumulative stop rule),
with a fitted batch-time model and 4.9 ms of LP planning per batch. It
reproduced the real first-token miss rates within 3 points (for example
Sarathi 38.5%, LP 46.6%, and delayed Sarathi 54.6% at full cache). It is
guidance, not evidence. Findings:

- LP's long TTFT tail comes from its prompt order. With equal rewards, the
  solver's vertex sets the order, and under memory pressure it favors small
  prompts. Removing evictions alone left the p99 at 14–28 s.
- LP's long stream gaps and redone work come from admitting more than the
  cache can keep. In the real eviction runs, 93–100% of evictions came after
  the first token, so they stall streams, not first tokens.
- At full cache, oldest-first LP made exactly delayed Sarathi's decisions.
- Rejected: a readmission multiplier (5–10 times the evictions), a higher
  decode reward or layered rewards (more evictions, no tail gain), a low
  age-graded penalty (2–3 times the evictions), and a memory-scaled prompt
  reward for every request (evict-and-readmit loops).

Steps and decisions:

1. **Oldest-first prompt order (coefficient, D-02 provisional input).** The
   prompt-token reward becomes `(1 + eps * k_i) / K`, where `k_i` counts the
   arrived unfinished requests that arrived after `i`. An evicted request
   keeps its arrival time. Decision: arrival rank rather than time since
   arrival. Adjacent requests then differ by `eps / K` per token
   (3.8e-6 at `eps = 1/1024`), above the solver tolerance of 1e-7. The
   spread stays below 1.25 with 256 requests, so age alone never pays for an
   eviction (penalty 1). The driver fails if `eps * (n - 1) >= 1`.
   Option `--age-order-step`.
2. **Admission reserve (study setting for both arms).** Before each
   decision, the shared watermark becomes `h + floor(r * residents)`, where
   residents are counted at decision start. Sarathi's `can_allocate` and the
   LP watermark row read the same value, so the LP formulation is unchanged.
   Only `h` now depends on state. This revisits the reserve removed by D-10
   for the study only; the design document is unchanged. Decision: sweep
   `r = 0.5` and `1` for LP, and run Sarathi at `r = 1` for fairness. Option
   `--reserve-blocks-per-resident`.
3. **Planning time.** Only changes that leave every decision unchanged.
   A change to validation or the formulation would be a proposal, not done.

Unity job for steps 1–2 (`scripts/fixed_load_sarathi_like.sbatch`):
Sarathi; Sarathi with a busy wait equal to the measured mean LP planning time
(decision: 4.1 ms full cache as before, 5.3 ms at 690 blocks, and 6.1 ms at
517, from the evaluation and eviction jobs); tuned LP; oldest-first LP;
oldest-first LP with `r = 0.5` and `r = 1`; Sarathi with `r = 1`. Full cache
(no reserve arms), 690 and 517 blocks, seeds 101–103: 54 runs. The driver now
also reports TTFT p50/p90/p99 and each stream's largest gap.

### Steps 1–2 results (job 2508029, `59a1e33`)

Slurm job 2508029 on `gpu052`: 53 of 54 runs exited 0. Run
`lp_oldest_r05_b690_s102` failed before serving because the distributed
setup port was already in use (errno 98). Decision: rerun only that run at
the same commit (job 2511001, `gpu048`, exit 0). Every run passed the
driver's checks, including the output-count check. Compare arms only within
this job; the node differs from earlier jobs. TTFT percentiles below pool
all requests of the three seeds. "Late" is the share of streams with a gap
over the 104 ms target.

| Cache | Arm | TTFT miss | p50 | p90 | p99 | Evictions | Late | Planning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Sarathi | 41.1% | 0.29 s | 0.65 s | 1.03 s | 0 | 8.5% | 0.08 ms |
| full | delayed Sarathi | 58.5% | 0.40 s | 0.89 s | 1.38 s | 0 | 9.2% | 4.19 ms |
| full | tuned LP | 49.1% | 0.33 s | 1.28 s | 2.93 s | 0 | 0% | 4.56 ms |
| full | oldest-first LP | 60.2% | 0.41 s | 1.02 s | 1.65 s | 0 | 0% | 4.53 ms |
| 690 | Sarathi | 74.0% | 0.80 s | 2.49 s | 3.30 s | 14 | 14.5% | 0.07 ms |
| 690 | Sarathi, `r = 1` | 75.1% | 0.85 s | 2.59 s | 3.34 s | 0 | 12.2% | 0.07 ms |
| 690 | delayed Sarathi | 88.9% | 2.66 s | 5.70 s | 7.10 s | 18 | 15.4% | 5.38 ms |
| 690 | tuned LP | 61.3% | 0.46 s | 6.91 s | 16.18 s | 37 | 5.7% | 5.37 ms |
| 690 | oldest-first LP | 80.7% | 1.20 s | 8.69 s | 14.18 s | 64 | 7.3% | 5.76 ms |
| 690 | oldest-first LP, `r = 0.5` | 84.2% | 1.64 s | 6.34 s | 8.99 s | 2 | 1.7% | 5.50 ms |
| 690 | oldest-first LP, `r = 1` | 83.7% | 1.61 s | 6.14 s | 7.99 s | 0 | 1.4% | 5.38 ms |
| 517 | Sarathi | 88.5% | 2.87 s | 6.38 s | 7.72 s | 28 | 13.0% | 0.06 ms |
| 517 | Sarathi, `r = 1` | 89.3% | 2.87 s | 6.26 s | 7.64 s | 0 | 10.5% | 0.06 ms |
| 517 | delayed Sarathi | 92.4% | 6.08 s | 11.73 s | 13.85 s | 34 | 14.6% | 6.17 ms |
| 517 | tuned LP | 66.1% | 0.75 s | 15.64 s | 27.39 s | 62 | 7.7% | 6.36 ms |
| 517 | oldest-first LP | 82.3% | 2.02 s | 16.59 s | 27.41 s | 103 | 9.8% | 6.66 ms |
| 517 | oldest-first LP, `r = 0.5` | 88.2% | 2.79 s | 13.33 s | 19.37 s | 20 | 3.9% | 6.36 ms |
| 517 | oldest-first LP, `r = 1` | 86.8% | 3.51 s | 13.02 s | 16.50 s | 2 | 2.0% | 6.36 ms |

Findings:

- At full cache, oldest-first order cut LP's TTFT p99 from 2.93 s to 1.65 s
  and p90 from 1.28 s to 1.02 s. It is close to delayed Sarathi (p99
  1.38 s; per seed 0.86/1.72/1.40 s vs. 0.85/1.38/1.56 s). It raised the
  miss rate and median, as the simulation predicted: the tail moved ahead
  of the median.
- Under memory pressure, order alone did not help: oldest-first LP evicted
  more (64 and 103) and kept a long tail. With the reserve `r = 1`, LP
  nearly stopped evicting (0 and 2) and its p99 fell to 7.99 s at 690 blocks
  (delayed Sarathi 7.10 s) and 16.50 s at 517 (13.85 s). Its miss rate stays
  below delayed Sarathi's (83.7% vs. 88.9%, 86.8% vs. 92.4%), and its late
  streams are far fewer (1.4% vs. 15.4%, 2.0% vs. 14.6%).
- `r = 1` beat `r = 0.5` on p99 at both sizes (7.99 vs. 8.99 s; 16.50 vs.
  19.37 s) and in all three seeds at 517 blocks. **Decision: the final LP
  configuration is tuned LP with `eps = 1/1024` and `r = 1`.**
- The reserve removed Sarathi's evictions too, with no tail change (p99
  3.34 vs. 3.30 s, 7.64 vs. 7.72 s).
- LP planning still costs 0.3–0.5 ms per batch more than the busy wait in
  delayed Sarathi (for example 4.53 vs. 4.19 ms at full cache), which
  remains a source of difference.
- Sarathi's late streams at full cache come from one stall of about 0.3 s
  per run that hits 17–31 streams at once, never seen in LP runs. Under
  pressure Sarathi shows one or two such stalls per run, even with no
  evictions (`r = 1`). The cause is not investigated. LP's gap advantage at
  full cache is therefore not a scheduling result.
- Native Sarathi, without the planning delay, remains well ahead of every LP
  arm on the TTFT tail.

### Step 3: planning time (`f847315`, job 2511057 at `006cac8`)

A CPU profile (120 requests, 700 blocks) showed that each decision validates
the same immutable LP problem three times: in the mapper, in
`solve_and_extract`, and in precommit. Change: `validate_problem` returns the
earlier result when it is given the same problem object or its canonical
form. Failures are never cached, an equal but distinct problem is validated
again, and precommit still checks the live state and the plan in full. This
cut planning from 4.41 to 3.93 ms per batch in the profile. Decisions were
identical with and without the reuse in 2,707 CPU decisions over five
settings, including evictions. `--no-validation-reuse` restores the old path
for comparison.

Not done, recorded as proposals: building validation messages only on
failure (about 0.1 ms in the profile); passing a sparse matrix to the solver
or calling HiGHS directly (changes the D-11 solver adapter); overlapping
planning with GPU execution (an architecture change). The solve itself
(about 2 ms, mostly inside HiGHS) cannot shrink without changing the LP.

Unity job 2511057 (`scripts/fixed_load_planning_time.sbatch`, `gpu048`,
36/36 runs exit 0, all checks passed) ran Sarathi, delayed Sarathi (same
delays as before), the final LP configuration, and the same with
`--no-validation-reuse`, at three cache sizes and seeds 101–103.

| Cache | Arm | TTFT miss | p50 | p90 | p99 | Evictions | Late | Planning |
| --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Sarathi | 43.5% | 0.31 s | 0.69 s | 1.05 s | 0 | 8.5% | 0.08 ms |
| full | delayed Sarathi | 61.7% | 0.42 s | 0.94 s | 1.43 s | 0 | 9.5% | 4.19 ms |
| full | final LP, no reuse | 63.0% | 0.44 s | 1.03 s | 1.54 s | 0 | 0% | 4.55 ms |
| full | final LP | 61.7% | 0.42 s | 0.99 s | 1.51 s | 0 | 0% | 4.06 ms |
| 690 | Sarathi | 76.6% | 0.95 s | 2.97 s | 3.90 s | 15 | 13.5% | 0.07 ms |
| 690 | delayed Sarathi | 89.2% | 2.67 s | 5.88 s | 7.27 s | 16 | 15.1% | 5.38 ms |
| 690 | final LP, no reuse | 84.2% | 1.69 s | 5.74 s | 9.30 s | 0 | 1.7% | 5.28 ms |
| 690 | final LP | 82.9% | 1.49 s | 5.43 s | 8.01 s | 0 | 1.7% | 4.70 ms |
| 517 | Sarathi | 88.8% | 2.94 s | 6.58 s | 7.90 s | 26 | 13.3% | 0.06 ms |
| 517 | delayed Sarathi | 92.2% | 5.84 s | 11.46 s | 13.86 s | 33 | 14.3% | 6.17 ms |
| 517 | final LP, no reuse | 88.0% | 4.14 s | 12.24 s | 15.91 s | 2 | 2.2% | 6.41 ms |
| 517 | final LP | 88.2% | 3.49 s | 11.81 s | 14.80 s | 3 | 2.2% | 5.60 ms |

Findings:

- Validation reuse cut LP planning by 0.49, 0.58, and 0.81 ms per batch
  (11–13%). Whole-action selection and precommit validation shrank; the
  solve did not change. LP planning is now below delayed Sarathi's busy wait
  at every cache size.
- With the reuse, LP's TTFT p99 improved in 8 of 9 seed and cache pairs
  (pooled 1.54 → 1.51 s, 9.30 → 8.01 s, 15.91 → 14.80 s). Decisions are
  unchanged by construction; the gain comes from shorter batches.
- Final LP against delayed Sarathi: at full cache, miss 61.7% vs. 61.7%,
  p90 0.99 vs. 0.94 s, p99 1.51 vs. 1.43 s. At 690 blocks, lower miss
  (82.9% vs. 89.2%), lower p90 (5.43 vs. 5.88 s), higher p99 (8.01 vs.
  7.27 s). At 517, lower miss (88.2% vs. 92.2%), p90 11.81 vs. 11.46 s, p99
  14.80 vs. 13.86 s. LP evicted almost never (0–3 against 16–33) and had far
  fewer late streams (1.7–2.2% against 14–15%).
- Native Sarathi is still far ahead on the tail (p99 1.05, 3.90, 7.90 s),
  because it pays almost no planning time.
- Variation between jobs is about as large as some arm differences. The same
  LP configuration without reuse had p99 7.99 s at 690 blocks in job 2508029
  (`gpu052`) and 9.30 s here (`gpu048`). Compare arms within one job.
- The single all-stream stall in Sarathi runs appears again (17, 17, and 31
  streams at full cache) and never in LP runs.

## Load sweep (approved 2026-12-05)

Question: below 8 requests/s, how do LP and Sarathi compare, and at what load
do LP and overhead-matched Sarathi return to the 5–50% first-token miss band?
Correction to the 2026-12-01 report: 8 requests/s is not overloaded for
native Sarathi. Calibration found it stable (no TTFT growth across arrival
quarters) with 37–43% misses. LP and delayed Sarathi miss 58–63% there.
Growth was seen at 12 requests/s; 9–11 were not measured.

Decisions (user approved the defaults on 2026-12-05):

- Rates 4, 5, 6, 7, and 8 requests/s at the full cache only. Seeds 101–103
  with 256 requests. One seed gives the same requests at every rate; only
  the arrival gaps scale, by `8 / rate` (now covered by a CPU test).
- Targets stay at 336 ms and 104 ms, so a miss means the same at every rate.
- Arms: Sarathi; the final LP configuration (oldest-first, `r = 1`,
  validation reuse; the reserve has no effect at the full cache); tuned LP
  (equal prompt rewards), to see whether prompt order matters below
  saturation; delayed Sarathi. Boost-on LP is excluded.
- Delayed Sarathi's busy wait equals the final LP's mean scheduling time per
  nonempty decision minus native Sarathi's, measured in the same job for the
  same rate and seed. Its scheduling time per decision then matches LP's.
  Sarathi and the final LP run first for each point, so arm order is fixed
  within a point; the rate order rotates per seed.
- The driver now reports the median TTFT for each arrival quarter (the
  calibration's stability rule) and the mean scheduling time per nonempty
  decision.
- No capacity criterion is chosen. The report gives the curves and,
  provisionally, the rates at which each arm crosses 5%, 10%, and 50%
  misses.

Job: `scripts/fixed_load_rate_sweep.sbatch`, 60 runs.

### Load sweep results (job 2751874, `7804583`)

Slurm job 2751874 on `gpu053`: 60 of 60 runs exited 0 and passed every
driver check, with no evictions and no unfinished requests. Matched delays
were 1.97–2.09 ms at 4 requests/s and 3.39–4.10 ms at 8. Delayed Sarathi's
scheduling time per nonempty decision then matched the final LP's within
0.02 ms in every pair. TTFT percentiles pool the three seeds.

| Rate | Arm | TTFT miss | p50 | p90 | p99 | Late | Planning |
| --- | --- | --- | --- | --- | --- | --- | --- |
| 4 | Sarathi | 3.5% | 0.161 s | 0.265 s | 0.453 s | 3.4% | 0.03 ms |
| 4 | delayed Sarathi | 4.9% | 0.172 s | 0.282 s | 0.476 s | 3.6% | 2.05 ms |
| 4 | final LP | 5.1% | 0.172 s | 0.285 s | 0.462 s | 0% | 2.04 ms |
| 4 | tuned LP | 7.9% | 0.166 s | 0.312 s | 0.650 s | 0% | 2.05 ms |
| 5 | Sarathi | 6.8% | 0.177 s | 0.303 s | 0.508 s | 4.4% | 0.04 ms |
| 5 | delayed Sarathi | 9.5% | 0.190 s | 0.333 s | 0.575 s | 3.6% | 2.33 ms |
| 5 | final LP | 9.8% | 0.189 s | 0.332 s | 0.585 s | 0% | 2.33 ms |
| 5 | tuned LP | 12.8% | 0.179 s | 0.386 s | 0.818 s | 0% | 2.33 ms |
| 6 | Sarathi | 13.7% | 0.198 s | 0.369 s | 0.622 s | 5.7% | 0.05 ms |
| 6 | delayed Sarathi | 17.3% | 0.220 s | 0.412 s | 0.687 s | 6.2% | 2.70 ms |
| 6 | final LP | 18.4% | 0.218 s | 0.415 s | 0.710 s | 0% | 2.70 ms |
| 6 | tuned LP | 19.5% | 0.200 s | 0.478 s | 1.098 s | 0% | 2.70 ms |
| 7 | Sarathi | 24.0% | 0.229 s | 0.465 s | 0.789 s | 7.0% | 0.06 ms |
| 7 | delayed Sarathi | 31.5% | 0.264 s | 0.565 s | 0.942 s | 7.7% | 3.13 ms |
| 7 | final LP | 32.0% | 0.261 s | 0.572 s | 0.944 s | 0% | 3.13 ms |
| 7 | tuned LP | 31.2% | 0.234 s | 0.694 s | 2.066 s | 0% | 3.18 ms |
| 8 | Sarathi | 38.7% | 0.283 s | 0.624 s | 0.973 s | 10.3% | 0.07 ms |
| 8 | delayed Sarathi | 52.5% | 0.349 s | 0.796 s | 1.258 s | 8.9% | 3.77 ms |
| 8 | final LP | 53.8% | 0.356 s | 0.872 s | 1.331 s | 0% | 3.76 ms |
| 8 | tuned LP | 45.4% | 0.300 s | 1.073 s | 2.986 s | 0% | 3.81 ms |

Planning is the mean over all decisions, as in earlier tables.

Rates at which the pooled miss rate crosses each level (linear
interpolation between measured rates; provisional, not a capacity claim):

| Arm | 5% | 10% | 25% | 50% |
| --- | --- | --- | --- | --- |
| Sarathi | 4.46 | 5.47 | 7.07 | above 8 |
| delayed Sarathi | 4.01 | 5.06 | 6.54 | 7.88 |
| final LP | below 4 (5.1% at 4) | 5.03 | 6.49 | 7.83 |
| tuned LP | below 4 (7.9% at 4) | 4.43 | 6.47 | above 8 |

Findings:

- With planning time matched, the final LP and Sarathi give the same
  service at every load. Pooled miss rates differ by at most 1.3 points and
  p99 by at most 0.07 s. Per seed, misses differ by at most 3.1 points and
  p99 by 0.05 s, except at 8 requests/s (1.43 vs. 1.28 s on seed 102,
  1.23 vs. 1.34 s on seed 103).
- The whole remaining gap to native Sarathi is planning time. It costs about
  8% of sustainable load at a fixed miss level (10% misses at 5.03 vs.
  5.47 requests/s; 25% at 6.49 vs. 7.07). Planning grows with load, from
  2.0 ms at 4 requests/s to 3.8 ms at 8, because more requests are waiting.
  The solve is 1.2–1.7 ms of it.
- Oldest-first order helps at every load. Tuned LP's p99 is 1.4–2.2 times
  the final LP's (0.65 vs. 0.46 s at 4, 2.07 vs. 0.94 s at 7). Tuned LP
  misses more at 4–6 requests/s and fewer at 8 (45.4% vs. 53.8%), where it
  trades a long tail for a lower median.
- Every arm passes the calibration's stability rule at every rate. The
  third arrival quarter is slower at 7–8 requests/s in all arms, native
  Sarathi included, so it is a burst in the arrival pattern. The fourth
  quarter is back at or below the first. At 8 requests/s, LP and delayed
  Sarathi leave the 5–50% band (about 53–54% misses) without becoming
  unstable.
- LP had no late streams at any rate. Sarathi's 3–10% come from one or two
  stalls per run that hit 6–31 streams at once (0.12–0.21 s), as before,
  not from scheduling.
- Results at 8 requests/s differ from job 2511057 (final LP 53.8% vs. 61.7%
  misses, Sarathi 38.7% vs. 43.5%; this node planned faster, 3.76 vs.
  4.06 ms). Compare arms only within a job.

## Planning-time changes (approved 2026-12-08)

Goal: make each LP decision cheaper without changing the formulation.
Approved: group A (changes meant to leave decisions identical), group B
(HiGHS presolve off), and three follow-ups: an explicit free-memory variable
H with a tighter dual tolerance, rounding a chunk up when it is a solver
rounding error below a whole number, and removing the soft-SLO pilot's tie
gate. Not approved, and not done: matrix-based relaxed validation, trusted
problem validation, struct-of-arrays records, and a waiting-queue window.

Changes:

- The solver adapter calls SciPy's bundled HiGHS (1.8.0) directly through
  `scipy.optimize._highspy`, with a sparse matrix. The call returns what
  `linprog(method="highs-ds")` returns for the same LP and options. A CPU
  test compares the two on fixture problems.
- Presolve is off, and `dual_feasibility_tolerance` is 1e-9 (HiGHS default
  1e-7).
- The solver's LP has one more variable, H (free memory after preemptions
  and prefills), defined by one equality row. The memory, decode-prerequisite,
  and watermark rows use H instead of repeating its terms, so the matrix has
  O(n) nonzeros instead of about n²/2. H is dropped before relaxed
  validation, which still recomputes H independently.
- The chunk rule rounds x up when it is at most `integrality_tol` (1e-6)
  below the next whole number; otherwise it floors x as before.
- Precommit reuses the plan validation when it gets the same problem and
  plan objects.
- Whole-action selection keeps its totals in local integers and checks
  legality inline (same rules).
- Mapper and precommit checks build their messages only on failure (37
  checks; message text unchanged, verified against HEAD). The mapper builds
  each request snapshot record positionally.
- The soft-SLO pilot no longer requires a timed/untimed action difference
  (see the pilot handoff).

Design records: §7.3 (H), §9.3 (adapter, presolve, tolerance), §9.6,
§10.2 and §10.4 (chunk rounding), D-11, D-13, D-14.

Not done: removing the second `RequestUtility` built in the study reward
hook (saves about 0.6 µs per request but copies the reward formula). The
mapper's own utility copy stays because a test checks it.

Equivalence, CPU replay of HEAD against the final code (scratch scripts):

- With presolve on and before H, 2,788 problems gave identical matrices,
  bit-identical solver output, and identical results. Problems: 928
  decisions recorded at 690 blocks, 603 at 4,096 blocks, 93 with the
  completion bonus, 1,149 tight-memory variants (free blocks 0, 3, or 12;
  379 with evictions), and 15 synthetic problems with 256–1,024 requests.
- Final code: the LP objective matches HEAD on all 2,788 problems, and the
  direct HiGHS call matches `linprog` on all of them. Plan actions are
  unchanged on all 1,531 recorded decisions. 2 of 93 bonus problems change
  (LP ties; the new plans score slightly higher). 47 of 1,149 tight-memory
  variants change: the LP returns a different optimal vertex and whole-action
  selection then gives a different plan (6 equal, 19 better, 22 worse; the
  largest loss is 0.023, about 6 prompt tokens of reward).
- Presolve off alone changed 5 of 603 decisions at 4,096 blocks: HiGHS
  returned x = 97.99999999999999, the floor gave 97 tokens, and the spare
  token became a 1-token admission. The rounding rule removes all five.
- With the default dual tolerance, the explicit-H LP stopped up to about
  2e-6 short of the optimum on 40 problems. That is the size of the
  oldest-first reward differences, and on 4 recorded decisions it changed
  the plan. At 1,000+ requests it also took about 1,000 simplex iterations
  instead of 5–7. With 1e-9 both effects are gone.

Solver-side time per decision (Mac; best of repeats, median over problems;
solve, relaxed validation, selection, and both plan validations):

| Requests | HEAD | Final |
| --- | --- | --- |
| ~105 (busiest 300 at 690 blocks) | 5.07 ms | 2.02 ms |
| ~511 (synthetic) | 53.1 ms | 7.96 ms |
| ~1,021 | 161 ms | 14.9 ms |
| ~2,047 | 723 ms | 32.5 ms |

At 1,000+ requests the solve is now 7–16 ms; relaxed validation (4–9 ms)
and problem validation are the next largest parts.

Live CPU engine (690 blocks, rate 14, 40 ms added delay, seed 101, final LP
settings; one run each; mean ms per decision, 947 and 935 decisions):

| Stage | HEAD | Final |
| --- | --- | --- |
| State capture | 0.46 | 0.43 |
| Reward calculation | 0.31 | 0.20 |
| Problem build | 0.54 | 0.46 |
| Solve | 2.40 | 0.76 |
| Whole-action selection | 0.71 | 0.58 |
| Precommit validation | 0.25 | 0.13 |
| Plan application | 0.03 | 0.03 |
| Total (mean / p99) | 4.70 / 10.99 | 2.59 / 5.97 |

These are Mac timings from single runs (stage means move by about 0.1 ms
between runs). GPU-node timings are in the next subsection.

The golden `lp_uniform` row in `test_compare_scheduler_gpu` (requests A and
B, an exact tie under uniform rewards) swapped order with presolve off alone
and is back to the recorded row with the final code. The full CPU suite
(`make test-cpu`) passes.

### GPU planning time (job 2866975, `2adbe1d`)

Unity job 2866975 (`scripts/fixed_load_fast_planning.sbatch`, run
`20261208T072122Z`, `gpu048`, A16, SciPy 1.15.3, solver options presolve
off and dual feasibility tolerance 1e-9 as printed in `runtime.txt`; 27/27
runs exit 0, `failures=0`). Frozen settings as in job 2511057. Arms: the
final LP configuration, Sarathi, and Sarathi with a busy wait re-matched to
this job's LP planning time (mean over the three LP seeds: 2.6, 2.9, and
3.4 ms at full, 690, and 517 blocks). Seeds 101–103. TTFT percentiles pool
every request of the three seeds, as in the tables above. Planning is the
mean scheduling time per batch; share is that time as a fraction of wall
time (seed mean). Evidence: `validation_output/fixed_load_study/20261208/fast_planning`.

| Cache | Arm | TTFT miss | p50 | p90 | p99 | Evictions | Late | Planning | Share |
| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |
| full | Sarathi | 38.4% | 0.28 s | 0.63 s | 0.99 s | 0 | 8.5% | 0.07 ms | 0.2% |
| full | delayed Sarathi | 47.7% | 0.32 s | 0.73 s | 1.14 s | 0 | 8.6% | 2.68 ms | 6.6% |
| full | final LP | 46.5% | 0.32 s | 0.74 s | 1.15 s | 0 | 0% | 2.59 ms | 6.4% |
| 690 | Sarathi | 73.0% | 0.77 s | 2.44 s | 3.10 s | 13 | 13.8% | 0.13 ms | 0.4% |
| 690 | delayed Sarathi | 83.1% | 1.49 s | 4.01 s | 5.13 s | 16 | 15.1% | 2.97 ms | 7.6% |
| 690 | final LP | 77.0% | 0.92 s | 4.08 s | 5.77 s | 0 | 1.7% | 2.93 ms | 7.6% |
| 517 | Sarathi | 88.7% | 2.68 s | 5.90 s | 7.09 s | 28 | 13.2% | 0.06 ms | 0.2% |
| 517 | delayed Sarathi | 90.4% | 4.27 s | 8.84 s | 10.36 s | 29 | 13.5% | 3.46 ms | 9.6% |
| 517 | final LP | 86.2% | 2.95 s | 9.13 s | 11.26 s | 1 | 2.7% | 3.37 ms | 9.5% |

LP planning stages, mean ms per batch, job 2511057 (`006cac8`) → this job:

| Stage | full | 690 | 517 |
| --- | --- | --- | --- |
| State capture | 0.52 → 0.38 | 0.52 → 0.40 | 0.58 → 0.43 |
| Reward calculation | 0.22 → 0.16 | 0.31 → 0.25 | 0.30 → 0.27 |
| Problem build | 0.46 → 0.37 | 0.53 → 0.44 | 0.66 → 0.59 |
| Solve | 1.84 → 0.95 | 2.18 → 1.04 | 2.74 → 1.18 |
| Whole-action selection | 0.57 → 0.47 | 0.74 → 0.55 | 0.92 → 0.67 |
| Precommit validation | 0.34 → 0.17 | 0.32 → 0.16 | 0.32 → 0.15 |
| Plan application | 0.06 → 0.05 | 0.05 → 0.04 | 0.04 → 0.04 |
| Total planning | 4.06 → 2.59 | 4.70 → 2.93 | 5.60 → 3.37 |
| Planning p99 (seed mean) | 6.30 → 3.94 | 7.14 → 4.06 | 10.16 → 5.18 |
| Share of wall time | 8.9% → 6.4% | 11.4% → 7.6% | 14.7% → 9.5% |

Findings:

- LP planning per batch fell by 36%, 38%, and 40%. The solve roughly
  halved and is now about a third of planning. The other two thirds are
  Python stages (capture, rewards, build, selection), 1.4–2.0 ms together.
- Against job 2511057, LP's TTFT improved at every cache size: miss 61.7 →
  46.5%, 82.9 → 77.0%, 88.2 → 86.2%; p99 1.51 → 1.15 s, 8.01 → 5.77 s,
  14.80 → 11.26 s. Native Sarathi also moved between the jobs (miss 43.5 →
  38.4%, 76.6 → 73.0%, 88.8 → 88.7%; p99 1.05 → 0.99 s, 3.90 → 3.10 s,
  7.90 → 7.09 s) on the same node and settings. Part of LP's change is
  therefore job-to-job variation; only within-job comparisons are reliable.
- Within this job, the gap to native Sarathi narrowed compared with job
  2511057: miss gap 18.2 → 8.1 points at full cache and 6.3 → 4.0 at 690
  blocks; at 517 blocks LP misses less (−0.6 → −2.5 points). LP's p99 is
  now 1.16, 1.86, and 1.59 times Sarathi's (was 1.44, 2.05, and 1.87).
- Final LP against the re-matched delayed Sarathi repeats the earlier
  pattern. Full cache: a tie (miss 46.5 vs. 47.7%, p99 1.15 vs. 1.14 s).
  690 and 517 blocks: fewer misses (77.0 vs. 83.1%, 86.2 vs. 90.4%), lower
  p50, slightly higher p90, and higher p99 (5.77 vs. 5.13 s, 11.26 vs.
  10.36 s). Per seed, LP's p99 was higher in 8 of 9 pairs (by 0.01–0.02 s
  at full cache). LP evicted 0–1 times against 16–29 and had 0–2.7% late
  streams against 8.6–15.1%.
- Native Sarathi still leads on the tail at the two tight caches. Its
  planning time is 0.06–0.13 ms against LP's 2.6–3.4 ms.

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
