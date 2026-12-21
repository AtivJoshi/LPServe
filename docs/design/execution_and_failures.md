[Normative scheduler design](../lp_scheduler_design.md#table-of-contents) · [Failure contracts (§14)](#14-failure-contracts) · [Execution checks (§15.4)](../lp_scheduler_design.md#154-phase-f-execution-tests)

## 13. Validated Phase F action execution

Phase F runs only after valid Phase E, admissible solve, successful extraction
and plan validation, and a plan snapshot ID matching the current mapped problem.
Before its first mutation, it validates the whole plan: current
existence/ownership/status/eligibility; ID uniqueness and exclusion; chunk and
resident bounds; recovery, allocation, append, watermark, replay, and
commit-order feasibility; and supported pipeline/control-only state.
Prevalidation reduces risk, not non-atomicity.

| Planned action | Native representation and required prevalidation | Gate |
|---|---|---|
| Unallocated prefill | Waiting/arrived/unfinished/prompt-incomplete; full allocation and resident slot; move ownership once, allocate full logical context, emit `SequenceScheduleMetadata` with positive `prompt_chunk_len=\hat x_i`. | Admission cost is independent of chunk length. |
| Resident prefill | Verify allocation, $a_i^P=0$, positive remainder, and ownership; no new admission; emit positive `prompt_chunk_len` metadata. | Verify zero allocation in integration tests. |
| Decode | Verify prompt completion, resident allocation/status, and append feasibility; append in metadata order; emit `prompt_chunk_len=0`. | $c_i^D$ is the pre-action gap. |
| Preemption | Remove resident owner once, free central blocks, native-return to waiting, emit `preempted_seq_ids`, replay `reset_for_recompute()`/local frees. | MVP compatibility mode: use the native path without repairing its inherited limitations; reject a control-only plan before mutation. Executed since 2026-10-10 for the subset below (native preemption execution). |
| Do nothing | No request, queue, block, or batch-state mutation and no execution entry. | When no arrived unfinished request exists, the live scheduler returns an ordinary empty `SchedulerOutputs` before mapping (D-18, amended 2026-10-12; the current check reads the waiting head). The inherited scheduler iteration counter still advances. With arrived work present, a plan with no prefill or decode action fails `no_progress` before execution mutation. |

Central and workers use one replay-compatible deterministic order: validated
ignored controls, preemption/free, scheduled actions, ownership finalization,
then `SchedulerOutputs`; native replay uses ignored, preempted, then scheduled
IDs, which are disjoint. The MVP does not repair inherited mixed-batch,
sampler-association, pipeline, or control-only behavior. A plan that would
produce controls without scheduled metadata, including a preempt-only plan,
is rejected during precommit validation before mutation; the executor does not
force an unrelated scheduled action to hide that failure. After mutation
begins, D-20 supplies fail-stop behavior without rollback or recovery.

**Amended execution order and queue transitions (2026-10-12; R07, R16, D-21
amended).** Before any mutation, the executor builds the
complete declared order and prevalidates it:

1. preempt and emit the selected victims in ascending victim rank, then
   identity; all victims are freed before any execution, so this order does not
   change resource totals;
2. execute the selected prefills, then the selected decodes with $c_i^D=0$,
   then those with $c_i^D=1$, in ascending service rank, then identity, within
   each group.

Central native operations, emitted `preempted_seq_ids`, and emitted
`scheduled_seq_metadata_list` MUST follow exactly this order. Prevalidation
applies victim legality and recovery, resident capacity, each admission's
watermark check, and the free-block-before-decode check in this order, using a
temporary count of free blocks and residents. The executor keeps its
independent checks; the mathematical validator does not replace them.

Queue transitions: retained residents keep their relative `running` positions
whether served, omitted, or changing phase; physical decode grouping MUST NOT
reorder `running`. Selected admissions are removed from `waiting` and appended
to `running` in declared admission order (service rank, then identity).
Unselected waiting entries keep their order. Native front insertion of each
victim leaves the emitted victim list reversed at the front of `waiting`. For
example, with running A, B, C, waiting D, E, and the vLLM-oriented victim ranks,
victims B and C are emitted as C then B and leave waiting B, C, D, E before
admissions are removed. A victim is not re-admitted in the same decision. All
arrived candidates remain visible; a future waiting head must not hide arrived
work. The shared allocator, its `can_append_slot` check, and the allocation,
append, and preemption operations are unchanged. At `69e2180` the executor
still orders victims and each execution group by `order_key` and does not group
decodes by demand; that order is superseded.

**Approved simplification (2026-10-04):** Use native queue and block operations
and keep final runtime checks close to SLAI. Before output, check
`len(running) <= max_num_seqs`; `running` is the authoritative resident
collection, so no separate active-request ledger is introduced. Verify that
emitted scheduled request IDs and prompt-chunk lengths match the validated
plan in the selected execution order, and that emitted control IDs match its
validated controls. Derive action/token counts from the emitted entries rather
than maintaining a second counting system. This output check is needed because
the executor translates a separately constructed LP plan into native actions.

Do not perform a separate post-execution ownership or allocation audit, either
globally or for affected requests. Focused execution tests verify complete
before-and-after queue membership, allocation, no request loss or duplication,
and expected free-block changes, including unchanged unrelated requests. This
scope gives up some immediate detection of unrelated state corruption. Failure
of a native operation or final runtime check after mutation begins remains
subject to D-20: terminate the run and do not reuse the affected engine state.
When the supported MVP path exercises and claims a cross-layer replay result,
replay tests rather than output alone establish central/worker block equality.
Other action combinations remain focused follow-up coverage under §15.4.

**Clarification (2026-10-06, three-request contention milestone):** The
contention CPU case checks central/worker allocated-request sets, per-request
block counts, and free-block counts after every replay, plus independent pool
integrity in each block manager. It does not establish identical physical
block IDs: the inherited native free iterates `set(block_table)` in
identity-hash order, so after a multi-block table is freed the two allocators
can assign different IDs. Exact-ID equality is claimed only for the earlier
focused cases that observed it, and this behavior is not repaired. See
`docs/handoffs/lp_scheduler_contention_handoff.md`.

**Execution and metadata order (D-21, approved 2026-10-05):** For the supported
single-stage scope, the executor executes and emits all selected prefills
first, then all selected decodes, each group ascending by the existing
`order_key`. Central native operations and emitted
`scheduled_seq_metadata_list` entries use this same order. The order is
built as a new action list; it does not reorder the accepted mathematical plan
in place and changes neither the selected actions nor their chunk sizes. It
matches the model runner's prompt-first input packing and keeps a deterministic
order within each group. It does not repair the inherited mixed-batch and
sampler limitations in §16.4 (D-25). Focused test:
`tests/test_lpserve_plan_execution.py`,
`test_mixed_output_is_prompt_first_in_native_execution_order`.

**Initial executor supported subset (approved 2026-10-05):** *(Describes
implemented behavior at `69e2180`. Where it conflicts with the amended execution
order, D-16, D-18, D-21, or D-26–D-31, the amended requirement governs.)*
`lpserve_plan_execution.execute_plan(scheduler, snapshot, result)` is one
synchronous call that receives the live scheduler, the immutable
`StateSnapshot`, and a `SchedulingSuccess`. It does not invoke the mapper or
solver. It supports only:

- admission of an unallocated waiting request with a positive chunk, using the
  native manager's full initial allocation demand (the full logical context
  for the supported manager, regardless of chunk size), the native admission
  watermark, and the inherited `_allocate` helper; the waiting entry is removed
  once and appended to `running` once, in execution order;
- continuation of a resident partial prefill with zero logical/physical block
  gap and no new allocation;
- one decode for a prompt-complete resident with a gap of zero or one, through
  the inherited `_append_slot` helper; the native append gate requires a free
  block even at gap zero, and only the actual gap is consumed;
- any combination of these in one prompt-first output.

Before mutation it checks record identity against the current
`_iteration_id`, reuses `validate_problem` (the mapper's result, D-39) and
`validate_integer_plan`,
applies the progress gate, checks one pipeline stage and zero running batches,
and checks each selected request's current ownership, status, arrival
relative to `snapshot_time`, unfinished state, prompt progress, allocation,
chunk bound against current remainder and $C_{\max}$, resident capacity, and
overlength admission (read-only; the mutating prompt-rejection helper is not
called). Combined native memory feasibility is proved with a temporary running
count of free blocks and residents in execution order; the allocator and block
tables are not copied. A rejection returns the immutable mathematical-layer
`Failure` record (stage `precommit_validation`, or the plan validator's own
failure unchanged) with no output and no mutation. After mutation begins,
exceptions propagate under D-20. The executor does not change
`_iteration_id` or `num_running_batches`, and leaves status transitions and
prompt progress to replay and completion.

*Superseded 2026-10-10 by native preemption execution below:* the initial
subset did not execute runtime preemption and rejected execution plus any
selected preemption as `unsupported_preemption`.

Prompt-ignore controls are not executed by this executor. An all-zero or
preempt-only plan fails as `no_progress`. Selected preemptions are never
removed and no action is forced. Successful output carries an empty ignored
list. Live `LPScheduler` integration, ordinary idle handling, and D-17
exception conversion are not part of the executor.

**Native preemption execution (approved 2026-10-10):** *(Describes implemented
behavior at `69e2180`; its `order_key` victim order and references to dominant,
safety, or integral victims are superseded by the amended execution order and
§10.)* In the same
single-stage synchronous subset (one pipeline stage, zero batches in flight,
no overlapping state-changing calls), the executor runs every selected,
legally eligible resident preemption in a plan that also selects at least
one prefill or decode. It neither caps the number of victims nor requires a
victim to have generated no tokens; eligibility is the mapper's legal
preemption set (§4.4) and is not narrowed. The `unsupported_preemption`
category no longer exists.

- *Victim and control order.* All victims are gathered from the plan,
  whether extraction marked them dominant, safety, or integral. The executor
  calls the inherited `_preempt` once per victim in ascending `order_key`,
  before any scheduled action, and emits `preempted_seq_ids` in that order.
  `_preempt` inserts each victim at index 0 of `waiting`, so several victims
  end at the waiting front in reverse call order. This effect is approved;
  native insertion is not changed and no queue reordering is added.
- *Prevalidation.* Before the first mutation, each victim must be a mapped
  resident in the legal preemption set and must currently be owned by
  `running`, `PAUSED` (native executing), arrived, unfinished, allocated,
  and prompt-consistent. Its recovery is the length of its current physical
  block table, which the supported non-sharing manager frees in full. A
  table that repeats a block, or shares one with another selected victim,
  fails as `preemption_recovery`; recovery is never taken from the planning
  coefficient alone. Each victim credits its recovery to the temporary
  free-block count and removes one resident slot. Every scheduled action is
  then checked in execution order against that account: admissions consume
  their full initial allocation and a resident slot and must leave the
  native watermark; decodes need a free block even at gap zero and consume
  only the actual gap; resident prefills keep their allocation. A later
  infeasible action rejects the whole plan before even the first victim is
  freed. Rejections follow D-17 unchanged.
- *Mutation and replay.* Each victim is removed from `running` once, then
  `_preempt` frees its central blocks and inserts it into `waiting`. The
  executor does not reset the sequence. Prefills and then decodes follow
  (D-21). Central replay of the preempted ID calls `reset_for_recompute()`
  before scheduled actions; worker replay resets its separate copy and frees
  its local blocks before the scheduled allocation/append. A later mapping
  sees the victim as waiting and unallocated, so normal admission allocates
  its full current context and recomputes from prompt token zero.
- *Final checks.* Besides the resident-limit and scheduled-entry checks,
  emitted `preempted_seq_ids` must equal the validated victim order and the
  ignored list must be empty. After the first mutation, D-20 applies.
- *Evidence boundary.* Focused executor tests cover single and multiple
  victims, including a victim with generated tokens, through hand-constructed
  validated plans. The live CPU case
  (`docs/handoffs/lp_scheduler_preemption_handoff.md`) has the real solver
  select the preemption of a partial-prefill resident that has generated no
  tokens, then replays, recomputes, and completes it. Interruption after
  generation is allowed at runtime; §§16.1–16.2 apply to it unchanged.
  *Validated 2026-10-10 for one bounded case only*
  (`docs/handoffs/lp_scheduler_decode_preemption_reference_handoff.md`):
  the real solver preempts a single victim A after its first generated
  token to admit B; B finishes; A's expanded context (original prompt plus
  that token, once) is readmitted, recomputed from token zero, decodes twice,
  and finishes. It passed live on CPU and on one GPU with real TinyLlama
  weights, where A's cumulative history and B's token equaled uninterrupted
  `VLLMScheduler` references. As inherited (§16.1), LP A asked for 2 tokens
  but generated 3 cumulatively (the reference asked for 3), and A's final
  output IDs hold only the 2 post-reset tokens (§16.2). Scoped inputs were
  fixed per-request utilities (A decode 40, prefill-token 1, penalty 1;
  B decode 40, prefill-token 20, penalty 1), supplied by a validation-only
  override of the utility-building method. This case does not establish
  corrected generation caps or output/text semantics, repeated preemption,
  multiple victims, block growth during generation, arbitrary workloads,
  fairness, pipeline support, or performance.
- *Scoped inputs.* The live CPU case uses block size 4, a 4-block pool in
  central and worker managers, `max_model_len=32`, resident limit 1,
  `b_max=4`, `c_max=4`, `s_max=1`, reserve 0, `conservative_one_block_v1`,
  uniform prefill-token utility 1, decode utility 10, preemption penalty 1,
  and `lp_relaxation_mvp_v1`. These are provisional test inputs. D-03 (the
  preemption penalty policy) remains OPEN; runtime preemption runs only with
  an explicitly configured penalty.

Ordinary future-only or completely empty scheduling is decided by the
live `LPScheduler` before the mapper is invoked. It follows the inherited
single-stage scheduler convention: when `running` is empty and `waiting` is
empty or its head has `arrival_time > now`, the scheduler returns an ordinary
empty `SchedulerOutputs`. This check inherits the existing queue-order and
future-request-validity assumptions of the audited schedulers (for example,
the head-of-queue `arrival_time > now` break in `vllm_scheduler.py` and
`sarathi_scheduler.py`); it does not add a separate future-request validation
subsystem. That path invokes neither mapping, `LPProblem` construction, the
solver, extraction, precommit validation, nor execution. It does not change
waiting/running ownership, sequence status or progress, block state, or
`num_running_batches`. As in every inherited `BaseScheduler.schedule()` call,
`_iteration_id` advances before scheduler-specific logic runs, and the empty
`SchedulerOutputs.id` uses that incremented value. The mapper accepts only a
nonempty arrived, unfinished universe: if direct mapping produces an empty
universe, it returns a `MappingFailure`. The mapper may still filter future
requests out of a mixed nonempty snapshot, as before, without validating them
further.

*(amended 2026-10-12)* Under R14, ordinary idle is classified by the absence of any arrived
unfinished request in `running` or `waiting`, not by the waiting head: a
future-arrival head MUST NOT hide later arrived work. The head-based check
described above is the current behavior at `69e2180` and is superseded.

For a nonempty arrived universe, successful integer-plan validation MUST be
followed by a precommit progress gate. If the plan contains no positive prefill
and no decode action, including an all-zero or preempt-only plan, Phase F
returns a structured failure with category `no_progress` and the snapshot ID,
with zero mutation. The top-level scheduler applies D-17: it raises its
dedicated failure exception and produces no `SchedulerOutputs`. It MUST NOT
retry unchanged state, force an unrelated action, invoke another policy, or
change the accepted mathematical layer to conceal the outcome.
*(amended 2026-10-12)* Progress now comes from the useful-execution row and the constructor
(§10); `no_progress` remains a defensive rejection of an erroneous empty or
preempt-only plan.

**Live scheduler integration (approved scoped inputs, 2026-10-05):** *(Describes
implemented behavior at `69e2180`; the configuration migration, idle
classification, and admission validation below amend it.)*
`sarathi/core/scheduler/lp_scheduler.py` defines `LPScheduler(BaseScheduler)`
and `LPSchedulingError`.

- *Configuration and entry point.* `LPSchedulerConfig` in `sarathi/config.py`
  (`SchedulerType.LP = 8`) requires explicit `max_num_seqs`, `max_model_len`,
  `num_pipeline_stages`, `b_max`, `c_max`, `s_max`, `memory_reserve`,
  `decode_memory_policy_id`, `decode_utility`, `prefill_token_utility`,
  `preemption_penalty`, and `numerical_policy`, with no defaults.
  `max_num_batched_tokens` returns `b_max`; `s_max` is separate from
  `max_num_seqs`. A stage count other than one raises `ValueError` at config
  construction. The entry point is direct configuration plus
  `SchedulerRegistry`; the same type is registered with the existing
  `VLLMBlockSpaceManager` (central and worker). Benchmark configuration and
  command-line parsing are unchanged.
- *Python `EngineArgs` entry point (2026-10-11).*
  `LLMEngine.from_engine_args(scheduler_type="lp", ...)` builds
  `LPSchedulerConfig` through `EngineArgs.create_engine_configs()` and the
  existing engine factory and registries. The nine fields `lp_b_max`,
  `lp_c_max`, `lp_s_max`, `lp_memory_reserve`, `lp_decode_memory_policy_id`,
  `lp_decode_utility`, `lp_prefill_token_utility`, `lp_preemption_penalty`,
  and `lp_numerical_policy` (an `lp_relaxation_scheduler.NumericalPolicy`,
  passed unchanged) are required, with no LP defaults. The resident limit,
  model length, and stage count are the inherited shared engine settings
  `max_num_seqs`, the model configuration's resolved maximum length, and
  `pipeline_parallel_size`, with their existing defaults; they are not LP
  research choices. Missing LP fields (checked with `is None`), a
  non-`NumericalPolicy` value, `pipeline_parallel_size != 1`, and any
  supplied `max_num_batched_tokens` (use `lp_b_max`) raise before model
  metadata loading and the `config.yml` write. Value-domain checks remain in
  the mapper and mathematical layer. Validated only by mocked CPU tests; real
  engine initialization through `EngineArgs` is unverified.
- *Scoped values.* The CPU plumbing fixture uses `b_max=8`, `c_max=4`,
  `s_max=3`, resident limit 4, `max_model_len=32`, block size 4, 10 blocks,
  reserve 1, `conservative_one_block_v1`, uniform utilities
  $\alpha=\beta=\gamma=1$, and the accepted numerical policy (§§10.1, 11.2).
  These are provisional plumbing inputs only; D-01–D-07, D-09, and D-10 remain
  OPEN. A positive penalty does not prevent a selected preemption; the
  executor originally rejected it and, since 2026-10-10, executes it under
  native preemption execution above. Resident and native memory gates may
  reject a mathematically valid plan.
- *Utilities.* For a non-idle decision the scheduler builds
  `Mapping[int, RequestUtility]` with the configured uniform triple for every
  owned request with `arrival_time <= now` that is not finished. There is no
  per-request policy storage or callback. The mapper still validates IDs,
  arrival, ownership, and the exact key set. If building the mapping raises
  `AttributeError`/`TypeError`, the scheduler raises `LPSchedulingError` with
  an `lp_relaxation_scheduler.Failure` (stage `utility_construction`).
  *(Amended 2026-10-12:* coefficients and ranks are built from the single
  capture in the mapping responsibility, §12.3.)
- *Decision flow.* `schedule()` first rejects a stage count other than one or
  a nonzero `num_running_batches` by raising `LPSchedulingError` (stage
  `scheduler_entry`) *before* calling `BaseScheduler.schedule()`, so
  `_iteration_id` is unchanged and no empty output is returned. Otherwise the
  inherited method advances `_iteration_id` exactly once and calls
  `_schedule()`, which reads `time.monotonic()` once. It then returns the D-18
  idle output, or calls `map_scheduler_state`, `solve_and_extract`, and
  `execute_plan` in sequence, each only after the previous stage succeeded.
  For supported calls the single increment also applies to ordinary idle and to
  pre-mutation failures. Nothing is retained between decisions.
- *Failure conversion (D-17).* A returned `MappingFailure` or
  `lp_relaxation_scheduler.Failure` from mapping, solving/extraction, or
  executor precommit validation is raised as `LPSchedulingError`, which
  carries that frozen record unchanged (`snapshot_id`, `stage`, `category`,
  `reason`, and `solver_diagnostics` read from it). The scheduler has no broad
  exception handler: exceptions after executor mutation begins propagate
  unchanged (D-20).
- *Responsibilities.* The scheduler owns entry checks, the clock read, idle
  handling, utility construction, stage sequencing, and exception conversion.
  The executor owns precommit validation, prompt-first order (D-21), native
  mutation, and output construction; the scheduler does not reorder output.
  `BaseScheduler` owns `_iteration_id`, `num_running_batches`, and
  completion bookkeeping.

**Configuration migration (2026-10-12; D-30).** Exact
decode demand is mandatory, and $h$ is read from the shared block manager. The
`memory_reserve` and `decode_memory_policy_id` fields of `LPSchedulerConfig` and
the `lp_memory_reserve` and `lp_decode_memory_policy_id` `EngineArgs` fields are
removed from the active interface. Supplying any obsolete argument, including
an explicit zero reserve, MUST raise an explicit error that explains the
migration. Old values MUST NOT be ignored, reinterpreted, or translated into
$h$, and no compatibility mode is added. Explicit token, chunk, and action
capacities and utilities remain required, and unrelated `EngineArgs` and
direct-construction behavior is preserved. Historical scripts and records keep
their version-specific configuration and are not rewritten. The configuration
descriptions and scoped values above describe the interface at `69e2180`.

**Initial request-admission validation (approved R13; D-29).** For LP scheduling only, a new request is checked after
tokenization and `Sequence` construction (to reuse the allocator's initial-size
calculation) but before registration with the engine sequence manager, workers,
scheduler, or arrival metrics. It is rejected with an explicit request error
when its context length exceeds `max_model_len`, or when its full initial
allocation demand $A_i$ plus $h$ exceeds the total pool $T$. The error carries
the request identity where available, the reason, the required length or
blocks, and the configured limit. Current free-memory contention ($A_i>F$) is
never treated as permanent impossibility. No maximum future output is
reserved, and passing these checks does not guarantee completion. A rejected
request leaves no engine, worker, scheduler, or metric registration; an unused
sequence-ID counter value is not partial registration. An already registered or
recomputation-expanded context that violates these limits uses the existing
structured pre-mutation fail-stop path (D-17). No request cancellation, cleanup
protocol, or ignore-only output is added, and other schedulers' submission
behavior is unchanged. At `69e2180`, `BaseLLMEngine.add_request` registers with
the sequence manager, workers, scheduler, and metrics without this check.

## 14. Failure contracts

### 14.1 Layer-local behavior that is resolved

| Failure location | Required layer-local behavior |
|---|---|
| Invalid Phase D input | Return explicit failure; do not call solver |
| Solver-reported LP infeasibility (SciPy status 2) | Return the distinct non-success outcome with raw status and diagnostics; do not extract; not an exact certificate (§9.3; amended) |
| Solver unbounded, numerical error, limit, malformed output, or exception | Return explicit solver/numerical non-success; do not extract |
| Invalid relaxed solution | Return explicit non-success; do not extract |
| Constructor finds no legal useful integer work | Return the distinct exhaustive no-useful-work outcome; no plan (§10.5; amended) |
| Integer plan violates an invariant | Return explicit validation failure; do not invoke Phase F; this proves no impossibility |
| New LP request is provably inadmissible (R13) | Reject the submission before registration with an explicit request error (§13; amended); the LP path is not entered |
| Phase E inconsistent snapshot | Return explicit mapping failure; no mutation |
| Phase F problem/plan identity mismatch or failed current-state prevalidation | Return explicit precommit failure; perform zero mutations |

No layer may convert these outcomes into invented relaxed values, an all-zero plan, a baseline-policy action, or a partially accepted plan.

### 14.2 Top-level pre-mutation failure policy

For the MVP, every explicit mapping, solver, relaxed-validation, extraction,
integer-plan-validation, or fresh-prevalidation failure before mutation is
fail-stop. The responsible layer first returns its immutable structured failure
without a plan. The live LP scheduler then raises a dedicated scheduler
exception that carries that failure's snapshot/problem ID, stage, category,
reason, and available solver diagnostics. It MUST NOT retain a mutable LPServe
object in the exception.

The failing call produces no `SchedulerOutputs` and ends the current run. It
MUST NOT substitute an empty output or all-zero plan, invoke another scheduling
policy, retry automatically, patch the failed result, or begin execution.
Returning an empty output could leave unfinished requests in the engine loop
indefinitely; retrying unchanged state would generally repeat the same failure;
and an alternate policy would conceal failure of the LP path and confound its
experimental results. A later attempt requires an explicit new invocation
after the caller has intervened or supplied different state or policy inputs.

This fail-stop rule is the complete D-17 response for failures detected before
mutation. A valid plan that selects no work is governed separately by D-18.
Failure after any mutation begins is governed separately by D-20 and MUST NOT
be treated as safely covered by this pre-mutation rule.

For Sections 14.2--14.4, the execution-mutation boundary means the first
change to request ownership, sequence status or progress, block state, or
running-batch state after successful prevalidation. The inherited
`BaseScheduler.schedule()` increment of `_iteration_id` is bookkeeping before
that boundary. An idle or fail-stop call may therefore leave the iteration
counter advanced without implying that execution mutation began or that D-20
applies.

D-18 distinguishes ordinary idle from failure. Future-only or completely empty
scheduling is the normal idle case defined in Section 13: no arrived unfinished
request exists (amended 2026-10-12 from the earlier waiting-head rule). The live scheduler returns an
empty `SchedulerOutputs` for it without invoking mapping or the LP path. Once
the arrived universe is nonempty, a validated plan with no prefill or decode
action is a `no_progress` precommit failure and follows D-17. An empty output
MUST NOT be used to represent or suppress that failure.

*(amended 2026-10-12)* The required outcome distinctions are: ordinary idle (no arrived
unfinished work; no LP path is entered); initial admission impossibility (a
request error before registration); solver-reported LP infeasibility;
exhaustive absence of legal useful integer work; solver or numerical failure;
and implementation or validation failure, including failed precommit
validation. Only ordinary idle returns output. The initial request error
rejects only that submission; every other listed pre-mutation outcome follows
D-17. A failed validation never proves impossibility. A post-mutation exception
follows D-20: it terminates the run, and the affected engine is discarded.

### 14.3 Precommit physical failure

If fresh physical prevalidation fails, Phase F must perform no mutation and
return an explicit precommit failure. The live LP scheduler then applies the
D-17 fail-stop rule in Section 14.2.

### 14.4 Failure after mutation begins

The audited framework has no transaction, reservation object, undo log, or rollback spanning scheduler collections, the central allocator, engine state, and worker allocators. Allocation can also fail after partially popping blocks from its free list.

For the single-stage MVP, D-20 deliberately inherits the existing schedulers'
fail-stop behavior rather than adding a transaction or recovery subsystem.
Phase F performs complete fresh prevalidation before its first mutation. If an
exception occurs after that first mutation, it propagates and terminates the
current run. The scheduler, engine, sequence-manager, and worker state MUST be
treated as potentially divergent and MUST NOT be reused. The implementation
MUST NOT catch the exception and continue, retry the plan, invoke another
policy, return partial `SchedulerOutputs`, or claim rollback, atomicity,
recovery, or safe continuation.

Known deterministic incompatibilities are not deferred to this destructive
failure rule. In particular, any plan that would create a control-only output
with no scheduled metadata, including a preempt-only plan, MUST fail precommit
validation with zero mutation under D-17. The executor MUST NOT manufacture an
unrelated scheduled action to avoid the framework defect. Pipeline execution
remains outside the supported contract under D-24.

### 14.5 Observability

Every solver attempt SHOULD retain, without fabricating actions: normalized
outcome; phase/stage/reason; raw status, success, non-contractual message, and
vector presence/shape; solver identity/version/method/options and deliberate
absence of limits; available HiGHS, `nit`, and `crossover_nit` data; reported,
raw-recomputed, and normalized objectives; problem/snapshot ID; validator and
extraction entry/outcome; numerical policy, tolerances, projection count,
worst raw/normalized violation, and the extraction data of §10.8 (amended);
selected IDs, capacity summary, violated invariant or exhausted candidate set;
and whether mutation began. For a limit, diagnostics MUST NOT infer time versus
iteration cause from message text alone.

Trace output MAY expose LP indicator values; indicator classification is
retired (§10). Full vectors and per-coordinate projection detail MAY remain debug artifacts.
Routine diagnostics MUST retain validation stage and rejection reason.
Experiment summaries distinguish policy decisions from solver, extraction,
validation, and execution failures.
