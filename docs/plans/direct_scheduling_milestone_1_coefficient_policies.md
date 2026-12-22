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

**Status: complete. The user accepted Milestone 1 on 2026-12-22, at `7dd9a6e`.**
Acceptance covers the provisional policy, the frozen controls, and the
evidence below. It does not settle any OPEN decision. This covers the CPU stage, GPU calibration, the matched GPU
evaluation, and a GPU cache-pressure diagnostic. The first session ran on the Mac without GPU access. The user then
authorized Unity access, and the GPU stages ran as Slurm jobs 3536064 and
3547740.
[GPU results](#gpu-calibration-and-evaluation) are the service evidence. The
replay sections before them are guidance that was used to choose candidates.

CPU-stage code: base `ac03fd7` plus the files hashed in
[provenance.txt](../../validation_output/coefficient_policy_study/20261222/provenance.txt),
Python 3.10 in `.venv`. All 17 CPU test modules pass (341 tests). The runner
excludes the two modules that need CUDA.

### Provisional policy

`K = min(b_max, c_max)` = 256. All rewards are provisional inputs (D-01 to
D-07 stay OPEN). GPU calibration moved the offset from the replay's 2.25 to
2.5. Code: [slo_coefficients.py](../../scripts/slo_coefficients.py).
For a stream with gap target `T`, last verified output `l`, and slack
`s = l + T - t`:

| Term | Value |
| --- | --- |
| Decode, critical: `s <= 2.5 * d` | `1` |
| Decode, noncritical | `0.75 / K` |
| Decode that delivers the first visible token | `1` |
| Prompt token | `(1 + rank / (16 n)) / K`, rank `n - 1` for the most preferred of `n` prefills, 0 for the least |
| Prefill order | Streams rebuilding after an eviction, then fewest prompt tokens left, then oldest |
| Preemption penalty | `2` |

`d` is the running mean duration of batches that contained prompt work,
measured over the whole engine step. Until one is seen it is the mean of all
batches. Before any batch, every stream is critical. An overdue stream stays
critical. The verified output clock is kept through recomputation. There is
no completion bonus.

Frozen controls, all with `b_max = c_max = 256` and `s_max = max_num_seqs`:

| Control | Decode | Prompt token | Penalty | Other |
| --- | --- | --- | --- | --- |
| Uniform | `1` | `1 / K` | `1` | none |
| Sarathi-like (fixed-load study) | `1` | `(1 + k_i / 1024) / K`, `k_i` later arrivals | `1` | reserve of 1 block per resident |

### Why this form

- **Only the crossing matters.** A decode costs one budget token, like a
  prompt token. With the token budget binding, a decode is deferred exactly
  when its reward is below that of the prompt token it displaces. Reward
  functions that cross that value at the same slack give the same choices.
- **Two batches of protection.** A stream skipped now is served at the
  earliest by the next decision, so its gap grows by about two batches. The
  threshold must cover two *prompt* batches (about 55 ms each). The mean over
  all batches (about 30 ms) is pulled down by decode-only batches, so
  `2 * mean` is too small. Native SLAI uses that mean.
- **Order inside a group rarely matters.** At most 128 decodes compete for
  256 tokens, so critical streams never compete with each other. Graded and
  two-level rewards gave nearly the same service. The two-level form is kept.
- **Penalty above `1 + 1/16`.** One batch of prompt work can then never pay
  for an eviction by itself. The earlier study saw such evictions at the
  resident limit with penalty 1.

### Replay and its fit

[virtual_time_replay.py](../../scripts/virtual_time_replay.py) runs the real
schedulers, PH1, engine step, output clock, and analysis on a virtual clock.
A batch lasts `16.3 ms + 0.125 ms * prompt tokens + 0.35 ms * decodes`, plus
planning time (LP 2.6 ms, native 0.1 ms). The three parameters were fitted to
retained Sarathi runs at 4 and 8 requests/s (job 2751874). Rate 6 and all LP
runs were held out ([fit](../../validation_output/coefficient_policy_study/20261222/replay_fit/fit.json)):

| Run | TTFT miss, GPU / replay | p50 | p99 |
| --- | --- | --- | --- |
| Sarathi, 6/s | 13.7% / 12.8% | 0.200 / 0.189 s | 0.572 / 0.553 s |
| LP, 4/s | 5.1% / 4.6% | 0.172 / 0.170 s | 0.442 / 0.432 s |
| LP, 6/s | 18.4% / 16.4% | 0.216 / 0.211 s | 0.641 / 0.610 s |
| LP, 8/s | 53.8% / 46.9% | 0.400 / 0.352 s | 1.164 / 1.048 s |

The replay is too kind to LP under heavy load, because real planning time
grows with the queue. It has no timing noise and ignores context length.

### Exploration (seeds 1 and 2)

Workloads: prompts of 64–768 tokens, outputs of 64–256, chunk 256, ample
cache. Two-group targets are TBT 0.1 s or 0.5 s (half each) with TTFT 0.4 s.
Varied targets are log-uniform, TTFT 0.2–1.0 s and TBT 0.08–0.8 s.
`max_num_seqs` went from 64 to 128 after the first look, because deferred
streams stay resident longer and the limit of 64 blocked admission.

Two-group targets at 6 requests/s:

| Decode reward | TTFT miss | Gap miss, tight | Gap miss, relaxed |
| --- | --- | --- | --- |
| Constant | 25.8% | 0% | 0% |
| Elapsed, `q = 1.3` to `5` | 6.0–10.0% | 16–20% | 0% |
| Slack, 0.05 and 0.08 s | 7.2–8.0% | 17–19% | 0.2–1.2% |
| Slack, 0.12 to 0.25 s | 13.0–15.0% | 0% | at most 0.01% |
| Critical, mean of all batches, offset 2 | 8.8% | 20% | 0.6% |
| Critical, mean of all batches, offset 4 | 13.5% | 0.02% | 0% |
| Critical, mean of prompt batches, offset 2.5 | 13.0% | 0% | 0% |

- Elapsed time over target cannot serve both groups with one scale. A safe
  crossing is `1 - 2d/T`, which depends on the target.
- A fixed slack threshold works when it matches two prompt batches, but it is
  a hand-set time. The duration mean adapts it.
- Fewest tokens left first lowered TTFT misses (varied, 6.5/s: 21.5% to
  16.8%) and raised p99 (0.71 to 0.98 s). Continuing started prefills changed
  nothing under oldest-first order, where they are usually the oldest.
  Earliest first-token deadline gave 19.5% with p99 0.93 s.

Tables: [exploration](../../validation_output/coefficient_policy_study/20261222/exploration).
`first_look` predates the prompt-batch mean.

### Same-state comparison

265 ample-cache and 349 tight-cache (900 blocks) states were sampled from
replays driven by Sarathi, SLAI, and LP, and solved under seven policies
([table](../../validation_output/coefficient_policy_study/20261222/same_state/table.txt)).
The LP source used the graded rule with offset 2.5 and oldest-first order.

- **Ample cache:** PH1 reached the exact optimum in every state under every
  policy. Poor choices there come from the coefficients.
- **Tight cache:** under the frozen policy PH1 lost objective in 63 of 349
  states, at most 12%, and ran more deferred decodes than the ILP (77–89%
  against 66–74% of ready decodes in contended states). In the state with the
  largest loss under the two-level rule, PH1 admitted the prompt with the larger LP fraction and
  got 110 prompt tokens. The ILP admitted another and got 181.
- Every native plan was legal in the ILP. Under the frozen policy with ample
  cache, SLAI's plans score 98.5% of the optimum on average.
- **Repeated at offset 2.5** on the same states: ample cache again had no loss
  in 265 states, and tight cache lost objective in 62 of 349, at most 12%
  ([table](../../validation_output/coefficient_policy_study/20261222/same_state_offset_2.5/table.txt)).

### Replay calibration and evaluation (offset 2.25)

Rule, set before the calibration seeds were run: gap misses at most 0.1% in
every class and workload; then the lowest mean TTFT miss rate; among arms
within 0.5 points, the lowest TTFT p99. On seeds 3–5 it chose offset 2.25 with
fewest tokens left first. The same rule chose offset 5 with shortest prompt
first for native SLAI, which had 5.9% gap misses in its worst class at
offset 3. ([calibration](../../validation_output/coefficient_policy_study/20261222/calibration/calibration.txt))

Evaluation on new seeds 201–203, 200 requests each, all drained without
evictions. "Decode-heavy" (prompts 128–512, outputs 128–384, varied targets,
4.5/s) was not used before. Late is the share of streams with any gap over
target. ([full tables](../../validation_output/coefficient_policy_study/20261222/evaluation/frozen.txt))

| Arm | Two-group, 5.5/s: miss, p99, late | Varied, 6.5/s: miss, p99, late | Decode-heavy, 4.5/s: miss, p99, late |
| --- | --- | --- | --- |
| Sarathi | 22.5%, 0.98 s, 0% | 45.8%, 2.03 s, 0% | 9.5%, 0.48 s, 0% |
| SLAI, tuned | 22.3%, 0.86 s, 0% | 31.0%, 1.45 s, 0% | 7.8%, 0.50 s, 0% |
| Uniform PH1 | 30.7%, 2.77 s, 0% | 51.2%, 6.47 s, 0% | 15.5%, 0.79 s, 0% |
| Sarathi-like PH1 | 33.0%, 1.22 s, 0% | 54.3%, 2.56 s, 0% | 14.7%, 0.58 s, 0% |
| **Proposed** | **10.2%, 0.92 s, 4.2%** | **17.5%, 1.42 s, 5.0%** | **4.5%, 0.43 s, 3.8%** |
| Proposed, oldest first | 15.8%, 0.82 s, 4.2% | 28.8%, 1.02 s, 4.2% | 4.5%, 0.35 s, 3.7% |

- The proposed policy has the fewest TTFT misses on all three workloads. The
  cost is 0.03–0.04% of gaps missed, spread over about 4–5% of streams.
- With planning time set equal, Sarathi-like PH1 gave the same pooled numbers
  as native Sarathi, which checks the replay and the control. The proposed
  policy then missed 8.0%, 14.8%, and 2.8% of first tokens
  ([table](../../validation_output/coefficient_policy_study/20261222/evaluation/frozen_equal_overhead.txt)).
- Native SLAI's relaxed streams miss more first tokens (34% against 10% for
  tight). It gives a request its gap target as slack once the prompt is done,
  so it also defers the first visible token. The proposed policy does not.
- Output rate was 2–3% below SLAI and 3–6% below Sarathi. Planning time and
  finishing relaxed streams later both contribute.

### Cache pressure in the replay (900 blocks, offset 2.25)

[Replay, seeds 201 and 202](../../validation_output/coefficient_policy_study/20261222/pressure/frozen_900_blocks.txt).
The proposed policy kept a low median TTFT (0.36 s against 3.08 s for
Sarathi) but had a p99 of 29 s and 58 evictions. Native SLAI with shortest
prompt first behaved alike (32 s, 47 evictions). The reserve cut evictions to
2 and left the long tail. Long prompts wait behind short ones, so this policy
is not recommended under cache pressure. F02 stays OPEN.

### GPU calibration and evaluation

Job 3536064 ran [coefficient_policy.sbatch](../../scripts/coefficient_policy.sbatch)
at clean commit `0c739b8` on `gpu051`: one NVIDIA A16, Python 3.10.8, PyTorch
2.3.0+cu121, TinyLlama-1.1B, profiled cache of 15,581 blocks. It waited
5 h 53 min and ran 2 h 36 min. All 99 runs passed their checks (5 smoke, 40
calibration, 54 evaluation), every request finished, and there were no
evictions. ([commands](../../validation_output/coefficient_policy_study/20261222/gpu/commands.txt), [exit codes](../../validation_output/coefficient_policy_study/20261222/gpu/exit-codes.txt),
[environment](../../validation_output/coefficient_policy_study/20261222/gpu/runtime.txt), [per-run summaries](../../validation_output/coefficient_policy_study/20261222/gpu/runs.tar.gz))

Slurm lists the job as `FAILED`. The cleanup step of the wrapper searched a
`failed/` directory that exists only after a failed run. This happened after
all stages had passed and the results were written. The wrapper is fixed.

**Calibration** (seeds 3 and 4, two workloads, same rule as the replay):

| Arm | Mean TTFT miss | Mean p99 | Worst class gap miss |
| --- | --- | --- | --- |
| Offset 2.25, fewest left | 9.9% | 0.72 s | 0.104%, rejected |
| **Offset 2.5, fewest left** | **9.6%** | 0.76 s | 0 |
| Offset 3, fewest left | 10.6% | 0.77 s | 0 |
| Offset 2.25, oldest first | 11.1% | 0.61 s | 0.112%, rejected |
| Offset 2.5, oldest first | 11.8% | 0.62 s | 0 |
| Offset 3, oldest first | 12.9% | 0.63 s | 0 |
| SLAI 4, FCFS / shortest first | 16.3% / 15.4% | 0.84 / 0.79 s | 1.3%, rejected |
| SLAI 5, FCFS | 16.5% | 0.81 s | 0.086% |
| **SLAI 5, shortest first** | **15.6%** | 0.80 s | 0.086% |

**Frozen evaluation** (seeds 201–203, 600 requests per cell). These seeds were
also used in the replay evaluation, but never to choose a setting. Each cell
is TTFT miss rate, TTFT p99, and output rate relative to Sarathi
([tables](../../validation_output/coefficient_policy_study/20261222/gpu/evaluation.txt)):

| Arm | Two-group, 5.5/s | Varied, 6.5/s | Decode-heavy, 4.5/s |
| --- | --- | --- | --- |
| Sarathi | 20.0%, 0.92 s | 43.8%, 1.86 s | 8.2%, 0.44 s |
| SLAI, tuned | 24.0%, 0.94 s, -1.1% | 32.0%, 1.35 s, -2.0% | 7.0%, 0.50 s, -0.9% |
| Uniform PH1 | 31.0%, 2.02 s, -2.5% | 52.5%, 5.89 s, -4.1% | 14.2%, 0.84 s, -2.9% |
| Sarathi-like PH1 | 34.0%, 1.37 s, -2.5% | 55.2%, 2.78 s, -4.1% | 15.2%, 0.75 s, -2.9% |
| **Proposed** | **10.7%, 1.12 s, -3.6%** | **22.3%, 1.95 s, -6.8%** | **5.7%, 0.48 s, -3.7%** |
| Proposed, oldest first | 19.8%, 0.90 s, -3.6% | 33.8%, 1.27 s, -6.9% | 5.2%, 0.37 s, -4.0% |

- The proposed policy missed fewer first tokens than Sarathi and native SLAI
  in each of the 9 workload and seed pairs. It was above the oldest-first
  variant on decode-heavy only (5.7% against 5.2%).
- Its tail is not better. TTFT p99 is above Sarathi's on all three workloads
  and above SLAI's on two, because long prompts wait behind short ones. The
  oldest-first variant has the lowest p99 on all three, but on the two-group
  load its miss rate only equals Sarathi's.
- In the two-group load, tight streams missed 12.6% of first tokens against
  9.3% under SLAI, and relaxed streams 8.7% against 38.8%. SLAI also defers
  the first visible token of relaxed streams. The proposed policy does not.
- Both PH1 controls are worse than native Sarathi. The uniform and
  Sarathi-like rewards defer no decode, so they pay for planning without
  using spare time.
- Planning took 3.2–4.2 ms per decision on average and at most 8.2 ms, with
  up to 128 residents allowed. Native schedulers took 0.1–0.2 ms.
- The replay ranked the arms well, but was optimistic for the proposed policy
  on varied targets (17.5% against 22.3%, at slightly different offsets) and
  could not show the timing noise that decided the offset.

**Late tokens need care.** The tables show late gaps for every arm, including
those that never defer a decode. Decision traces show why: some runs contain
one or two engine steps of 0.17–0.26 s where about 0.03 s is normal. Native
arms had one in the first seconds of most runs, and all arms had one near
35–45 s in the decode-heavy runs. Planning took at most 6 ms of these steps.
([per run](../../validation_output/coefficient_policy_study/20261222/gpu/stalls.jsonl), [script](../../validation_output/coefficient_policy_study/20261222/gpu/stall_attribution.py))

| Late gaps in 9 evaluation runs | During a stall | Outside |
| --- | --- | --- |
| Sarathi | 138 | 0 |
| SLAI, tuned | 152 | 0 |
| Uniform PH1 | 85 | 0 |
| Sarathi-like PH1 | 85 | 0 |
| Proposed | 98 | 4 |
| Proposed, oldest first | 92 | 3 |

So the late-token rates do not separate the policies, and the lower rate of
the LP arms on two workloads is not a policy benefit. Outside stalls only the
proposed policy was late, in 4 gaps out of about 349,000. The cause of the
stalls is not established. They recur at similar decisions, and full Python
garbage collections happen at similar points in the replay
([probe](../../validation_output/coefficient_policy_study/20261222/gpu/gc_probe.py)), so that is a plausible cause.

### GPU cache-pressure diagnostic (900 blocks)

Job 3547740 ran [coefficient_policy_pressure.sbatch](../../scripts/coefficient_policy_pressure.sbatch)
at commit `0c739b8` on `gpu052` (one A16) in 21 minutes. The cache was cut to
900 blocks and evictions were allowed. The load was the two-group one at
5.5/s, with seeds 201 and 202. All 12 runs passed and drained, every evicted
request resumed, and no output count was wrong.
([tables](../../validation_output/coefficient_policy_study/20261222/gpu_pressure/pressure.txt), [per-run summaries](../../validation_output/coefficient_policy_study/20261222/gpu_pressure/runs.tar.gz))

| Arm | TTFT miss | p50 | p99 | Evictions | Prompt tokens redone | Output tokens/s |
| --- | --- | --- | --- | --- | --- | --- |
| Sarathi | 77.2% | 2.71 s | 6.5 s | 41 | 17,145 | 708 |
| SLAI, tuned | 41.2% | 0.31 s | 27.4 s | 41 | 19,900 | 672 |
| Sarathi-like PH1 | 74.2% | 2.33 s | 9.8 s | 2 | 1,829 | 664 |
| Proposed | 51.0% | 0.43 s | 30.0 s | 66 | 50,400 | 603 |
| Proposed, oldest first | 62.3% | 0.82 s | 24.5 s | 100 | 79,163 | 577 |
| Proposed with reserve | 47.0% | 0.33 s | 34.4 s | 4 | 3,263 | 636 |

The proposed policy is not suited to this case. It evicts some requests up to
7 times (9 with oldest first), redoes the most prompt work, and has a long
tail. Tuned SLAI has fewer misses and a higher output rate, but a similar
tail. A reserve of 1 block per resident removes most evictions and lowers the
miss rate to 47.0%, and leaves the tail. This is two seeds and one load, and
no setting was tuned for it. F02 stays OPEN.

### Autonomous decisions

- Built the replay while the GPU was out of reach, and kept its results
  separate from GPU evidence.
- Kept the policy in the study driver. The production mapper, solver,
  extraction, and executor are unchanged.
- Passed each request's TBT to the engine for every scheduler. A CPU test
  checks that native SLAI's threshold uses it.
- Repeated the same-state comparison after GPU calibration changed the offset.
- Ran the pressure diagnostic as a separate short job on another node, so it
  could not disturb the matched comparison.
- Used the full token budget and resident limit for SLAI's decode limit, and
  its fixed-offset mode, so all arms share the same limits.
- Ran TTFT targets as a measure and one tested prefill order, not as an extra
  reward term, to keep the policy small.

### Recommendation and remaining gaps

Use the proposed policy above, with offset 2.5, as the provisional SLAI-like
policy for ample cache. Its
benefit is the share of requests that get their first token in time, not a
shorter tail or higher output rate. Use
oldest-first order when tail TTFT matters more than the miss rate. Keep the
Uniform and Sarathi-like settings above as the frozen controls. Do not use
the proposed policy under cache pressure. If it must run there, add the
reserve of 1 block per resident, which was only tested as a diagnostic.

Limits of this evidence: one model, one GPU type, one node, synthetic prompts
and outputs, 200 requests per run, and three seeds. The stall cause is open.
F02, Q11, and D-01 to D-07 stay OPEN.

### CPU commands

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/virtual_time_replay.py --check-fit validation_output/fixed_load_study/20261205/rate_sweep
```

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/coefficient_policy_same_state.py --output-dir OUT_DIR
```

```bash
PYTHONPATH="$PWD" .venv/bin/python -B scripts/coefficient_policy_replay.py SPEC.json --output OUT.json
```

Each retained replay result stores its complete input under `spec`.
