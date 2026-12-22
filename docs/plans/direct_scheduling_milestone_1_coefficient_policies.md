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

**Status on 2026-12-22: the CPU stage is complete. No GPU run has been made,
so Milestone 1 is still open.** The assignment said the session was on an
allocated Unity GPU node. It was on the Mac (`atmac.local`, macOS arm64, no
Slurm, no CUDA). SSH, new allocations, and job submission were ruled out, so
the GPU stages are prepared and wait for a session on a node
([commands](#gpu-stages-not-run)). Service numbers below come from a CPU
replay and are guidance, not GPU evidence.

Tested code: base `ac03fd7` plus the files hashed in
[provenance.txt](../../validation_output/coefficient_policy_study/20261222/provenance.txt),
Python 3.10 in `.venv`. All 17 CPU test modules pass (341 tests). The runner
excludes the two modules that need CUDA.

### Provisional policy

`K = min(b_max, c_max)` = 256. All rewards are provisional inputs (D-01 to
D-07 stay OPEN). Code: [slo_coefficients.py](../../scripts/slo_coefficients.py).
For a stream with gap target `T`, last verified output `l`, and slack
`s = l + T - t`:

| Term | Value |
| --- | --- |
| Decode, critical: `s <= 2.25 * d` | `1` |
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

### Calibration and frozen replay evaluation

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

### Cache pressure diagnostic (900 blocks)

[Replay, seeds 201 and 202](../../validation_output/coefficient_policy_study/20261222/pressure/frozen_900_blocks.txt).
The proposed policy kept a low median TTFT (0.36 s against 3.08 s for
Sarathi) but had a p99 of 29 s and 58 evictions. Native SLAI with shortest
prompt first behaved alike (32 s, 47 evictions). The reserve cut evictions to
2 and left the long tail. Long prompts wait behind short ones, so this policy
is not recommended under cache pressure. F02 stays OPEN.

### GPU stages, not run

[coefficient_policy_gpu.sh](../../scripts/coefficient_policy_gpu.sh) runs on an
allocated node with the existing environment and uses no `srun`, `sbatch`, or
SSH. Its stages were rehearsed on the Mac with stubbed CPU runs (99 of 99
exited 0). The rehearsal exposed two script errors, now fixed.

```bash
bash scripts/coefficient_policy_gpu.sh smoke benchmark_output/coefficient_policy
```

```bash
bash scripts/coefficient_policy_gpu.sh calibrate benchmark_output/coefficient_policy
```

```bash
bash scripts/coefficient_policy_gpu.sh evaluate benchmark_output/coefficient_policy
```

The smoke makes 5 short runs. Calibration makes 40 runs (seeds 3 and 4) and
reapplies the rule to offsets 2.25, 2.5, and 3 and to SLAI. Real timing noise
may favor a larger offset. Evaluation makes 54 runs (seeds 201–203) with the
arms chosen by calibration. At about 100 s a run, allow roughly 3 hours.

### Autonomous decisions

- Built the replay, since the GPU was out of reach, and kept its results
  separate from GPU evidence.
- Kept the policy in the study driver. The production mapper, solver,
  extraction, and executor are unchanged.
- Passed each request's TBT to the engine for every scheduler. A CPU test
  checks that native SLAI's threshold uses it.
- Used the full token budget and resident limit for SLAI's decode limit, and
  its fixed-offset mode, so all arms share the same limits.
- Ran TTFT targets as a measure and one tested prefill order, not as an extra
  reward term, to keep the policy small.

### Recommendation and remaining gaps

Use the proposed policy above as the provisional SLAI-like policy for ample
cache, with oldest-first order as the alternative when tail TTFT matters more
than the miss rate. Treat offset 2.25 as provisional until GPU calibration.

Still needed to complete the milestone: the GPU smoke, calibration, and
matched evaluation. Also unverified: scheduler time with up to 128 residents
on the GPU node, and service under real cache pressure.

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
