[Normative scheduler design](../lp_scheduler_design.md#table-of-contents) · [Decision register (§17)](../lp_scheduler_design.md#17-decision-register) · [Research scope (§22.2)](../LP%20Scheduler%20Research%20Context.md#222-approved-future-parallelism-extension-2026-10-18)

## 19. Approved future TP and PP extension

### 19.1 Approval, purpose, and boundary

**Approved with the user on 2026-10-18; documentation only.** This section is
the canonical implementation-facing record of the parallelism discussion.
The local source reviewed was clean `main` at
`2c61d3e68b96fdab2947b6be4d197ec7bb36215a`. No new CPU test, GPU run, or
performance measurement was performed for this record.

Extend both `LPScheduler` and `AdaptedVLLMScheduler` to fixed tensor
parallelism (TP), overlapping pipeline parallelism (PP), and combined TP+PP.
Fixed means that the worker group and model partitioning do not change
during a run. Each scheduler selects the next microbatch; the engine handles
its passage through all pipeline stages. This does not select dynamic
parallelism, replica routing/data parallelism, expert parallelism,
prefill/decode disaggregation, or GPU placement optimization. Select exact
model, degrees, topology, and workload for each implementation/validation task;
do not imply that every model, degree, or multi-node arrangement is covered.

The research purpose remains observing coefficient policies and comparing
decision methods in the same serving framework. Keep the path from captured
inputs to LP relaxation, integer extraction, and native execution visible.
Do not construct a reference schedule first and encode its answer in weights.
No new coefficient formula, solver tuning, performance target, recovery
criterion, or approximation guarantee is selected. Q11 remains OPEN.

This is the approved future replacement for the single-stage assumptions in
D-08, D-17–D-19, D-24, and D-26 where explicitly stated below. Existing
single-stage behavior is not changed by this documentation task. Implementation
and validation of the replacement are required before removing support guards.
The mathematical source remains authoritative; §19.4 identifies the required
alignment before enabling the extension. The historical Phase C audit and
earlier test evidence are not repinned or extended.

### 19.2 Existing mechanisms to reuse and limitations to inherit

Reuse `ParallelConfig`, worker creation and model partitioning,
`PipelineParallelLLMEngine`, `PipelineParallelWorker`, native cache managers,
`SchedulerOutputs`, dispatch queues, completion processing, and native
reset-and-recompute preemption. LP already executes victims through
`BaseScheduler._preempt`; do not build another cache-release path.

At the reviewed revision, the inherited vLLM-style/Sarathi victim loops can
select a `RUNNING` resident; `_preempt` accepts native executing statuses
`RUNNING` and `PAUSED`. SLAI prefers its paused-prefill victims. These policy
preferences differ from physical execution guarantees. The new adapted
reference currently rejects TP>1 and PP>1 and requires paused residents.
Its extension requires explicit readiness/ownership changes, not just removal
of guards. Relevant sources are `sarathi/core/scheduler/{base_scheduler,
vllm_scheduler,sarathi_scheduler,slai_scheduler,adapted_vllm_scheduler}.py`,
`sarathi/engine/{arg_utils,pipeline_parallel_llm_engine}.py`, and
`sarathi/core/sequence_manager/{base_sequence_manager,
worker_sequence_manager}.py`.

Do not restrict victims to non-in-flight requests. Use scheduler ownership,
allocation, and the selected inherited native-status contract to construct
the victim set. Preserve execution/preemption exclusion within the new plan.
Eligibility is supplied to the LP; relaxed values do not establish it.

The extension must not require LP-only block reservations, cache versions,
GPU-completion checks for every victim, transactions, or rollback. Inherit and
document native recomputation/output, sampling, replay, and completion
limitations (§16), addressing a defect only if it prevents the selected path
from running. Existing worker ordering may protect reuse on each GPU even
while an old batch continues elsewhere in the pipeline. Discarding an old
token alone does not prove all old writes and bookkeeping harmless; this is
an inherited execution assumption, not a newly proved guarantee. Reusing the
same mechanisms does not guarantee identical exposure to defects when LP
chooses different action combinations.

### 19.3 Protected capture, unprotected planning, protected commit

Use brief shared controller protection around capture and around fresh
validation/commit. A common controller lock is the selected straightforward
mechanism; choose its exact placement and lock order during implementation.
All relevant writers must honor the same boundary: scheduling ownership and
allocation, engine-side scheduling replay, completion updates, outstanding
batch accounting, and registration. An LP-local lock that completion ignores
is insufficient. Apply the common controller rule to the adapted reference
as well; do not require it to use LP data types or copy the LP policy.

1. Wait for dispatch capacity when the outstanding-batch limit is reached.
   Do not predict an unfinished final-stage result to build a speculative
   ready set. A first-stage wake-up is not final completion.
2. Under capture protection, copy only the controller fields required for
   ownership, eligibility, progress, allocation, free blocks, limits, ranks,
   and coefficients into immutable records. Capture the decision time and
   problem identity. Do not read or copy GPU KV tensors or drain workers.
3. Release protection. Construct coefficients/ranks, solve, and extract from
   the private captured inputs. Do not reread live state for those steps.
   Completions may be applied and new waiting requests registered meanwhile.
4. Under commit protection, validate the original proposal and its permitted
   completion adjustments (§19.6), check fresh combined native feasibility,
   apply native actions, mark selected requests as executing through engine
   replay, and update/publish batch accounting in dispatch order. No completion
   may interleave between the relevant checks and controller mutations.
5. Release protection without waiting for GPU/model results. Use the existing
   dispatch and completion mechanisms; preserve their required ordering.

Keep one planning decision/pending plan per engine. No other scheduling
decision may allocate or dispatch a competing plan during its solve. This
does not limit already-dispatched microbatches to one. Registration may add
waiting requests but must not allocate their cache. Other state-changing
operations that would invalidate these assumptions are outside this initial
contract; do not add speculative cancellation or recovery support.

Protection pauses conflicting CPU record updates, not GPU execution. Fields
need not be copied at the same nanosecond; excluding writers during the copy
provides one coherent controller state. Arbitrarily mixed observations are
not allowed: recording A's four allocated blocks, then reading free blocks
after A completes, and also crediting A's preemption would count its memory
twice. Older coherent inputs are acceptable; inconsistent inputs are not.

Hold no controller protection during coefficient calculation, optimization,
integer extraction, or blocking worker/result calls. Preserve a consistent
lock order with existing sequence-manager locks. This is not cross-layer
atomic execution: post-mutation exceptions still terminate the run and the
affected state is not reused (D-20). Capture and commit may cost time growing
with requests/actions; measure their duration and contention rather than
claiming zero overhead or guaranteed speedup.

### 19.4 Request sets and mathematical alignment

Treat step t as one microbatch-selection opportunity, with earlier batches
possibly outstanding. Keep the existing objective, variables x, y, I^P, z,
and fixed-charge allocation model. No per-stage optimization variables are
required merely because execution is distributed.

| Set | Future mapping contract |
|---|---|
| U_t | Every arrived, unfinished, scheduler-owned request at capture |
| R_t | All allocated residents, including requests with outstanding actions |
| Q_t | Arrived waiting requests with no allocated cache |
| P_t | Requests native-ready for a positive prefill/recompute chunk at capture |
| D_t | Allocated, prompt-complete requests native-ready for one decode at capture |
| Z_t | Owned, allocated, unfinished residents accepted by the inherited preemption contract; may include in-flight residents |

Available execution candidates are P_t union D_t. An outstanding current
execution prevents selecting another execution action for that request. Its
residency and memory do not disappear, and it need not be excluded from Z_t.
Waiting requests may be recomputation returns; abandoned older attempts are
handled through inherited replay/completion semantics. Do not claim that
native status acceptance proves physical GPU cache-release safety.

Implement these meanings in mapping and executor checks, including the current
blanket `PAUSED` resident checks, not only in the scheduler entry guard. Keep
rank and utility policy inputs explicit and fixed for the captured decision.
Do not add newly ready or newly arrived execution candidates during commit.

**Required mathematical alignment before enabling PP:** amend
`docs/math/main-llm-serving.tex` (`subsec:myopic_ilp` and
`subsec:lp_relaxation`) to state this decision boundary, eligibility binding,
runtime waiting boundary, and distinction between original proposal and
effective execution after completed victims are omitted. Review the legality
and useful-progress arguments under these assumptions. In particular,
snapshot ILP infeasibility is not a claim that the whole pipeline cannot make
progress, and dropping a completed victim does not make the modified vector
feasible against the original F and R_t automatically. Keep mathematical
claims conditional on the stated bookkeeping/native model; do not extend
them into a proof of physical pipeline safety. This documentation record
selects the intended alignment but does not itself edit the TeX or extend its
existing proofs. Do not silently override that mathematical source.

### 19.5 Capacity and cache accounting

B_max counts prompt/decode tokens in the new microbatch; S_max counts its
execution actions. N_max (`max_num_seqs`) counts all retained residents across
outstanding batches. C_max remains the per-request prefill cap. Keep these
limits separate. The outstanding-batch cap comes from the native engine;
PP does not automatically divide the configured token budget, split one
scheduler output into PP outputs, or multiply capacity limits by TP/PP degree.

Reuse `BaseLLMEngine._init_cache`: profile local cache-block capacity on every
worker and use their minimum as the common block count. Local bytes per
block reflect that worker's layers/KV heads (`CacheEngine.get_cache_block_size`).
Each PP stage retains its own layers' cache for resident requests, not just
its current microbatch. Aggregate GPU bytes are not a freely pooled allocator.
Do not sum worker block counts as available logical context blocks.

Free blocks at capture already exclude centrally committed allocations for
outstanding work. Do not subtract that work again. Preserve full-context
admission, watermark, actual zero-or-one decode demand, native append gates,
and the selected execution order. No additional reserve is introduced.

### 19.6 Completion during planning and effective execution

Allow completion and registration between capture and commit. With one
allocator decision in progress, registration without allocation, and no
independent dispatch, ordinary completion does not consume new physical cache
blocks: it retains or frees allocations. Appending an output can add a logical
block; physical growth for the next action is charged at scheduling. Previously
ready execution candidates are not advanced by another current action during
this interval. Later-ready requests may be omitted, accepting lower utility
or utilization rather than recomputing merely for freshness.

At commit, first validate the original integer proposal against its original
captured problem. Build a separate effective execution description; do not
mutate the accepted mathematical result. Omit a selected victim only on
positive native completion evidence that the same request finished and its
central allocation was released. A missing ID/table alone is not that evidence.
Reuse completion results and retain only the information needed by the pending
decision; do not add an unbounded lifecycle journal or a cache-version system.

For example, F=2 plus a planned recovery of four blocks provides six blocks.
If that victim finishes, live free memory becomes six and the victim action is
omitted; it must not be credited again to produce ten. Account similarly for
resident places. Completed non-victims can only provide additional room under
the supported update contract. A victim that completes a nonfinal step may
still be preempted through the inherited current-state path.

Freshly validate effective execution against current ownership, readiness,
progress, resident capacity, free blocks, recovery, watermark, append gates,
and native mutation order, all together. Do not validate a victim-dropped
vector against unchanged original resource parameters and pretend it is the
same plan. No execution action or chunk is opportunistically added, enlarged,
or substituted. Do not replan merely because resources or candidates increased.
Any other genuine invalidity remains a visible pre-mutation failure under
§19.7, rather than an automatic retry. Unexpected interference must not be
hidden by repeated solves.

### 19.7 Dispatch, wait, idle, and failure

| Outcome | Rule for the future engine/scheduler integration |
|---|---|
| Dispatch | A successful original proposal yields a freshly validated useful effective execution; commit it |
| Wait | Pipeline capacity is full, or no execution candidate is ready while work is outstanding; commit nothing and process completion before a fresh decision |
| Wait after no useful plan | Solver-reported LP infeasibility or a validated `NoUsefulWork` outcome with outstanding work may describe a temporary state; retain that outcome and diagnostics, execute no partial plan, and reconsider after completion |
| Ordinary idle | No arrived unfinished work and no outstanding batch requiring completion; keep the existing idle meaning |
| Failure | Malformed state, other solver/numerical failure, invalid relaxed/integer result, failed fresh validation outside the permitted completion adjustment, or no useful feasible work when nothing outstanding can change the state |

Waiting after completion is a new normal scheduling opportunity, not retrying
a solver error. Preserve D-12/D-31: solver status 2 is reported infeasibility,
not an exact certificate. Do not classify every unsuccessful solve as wait.
Outstanding work must be processed even if current request ownership became
empty after preemption; do not return final idle and abandon pending results.

Keep the useful-execution row for dispatchable LP plans. A valid all-zero or
preempt-only output is not substituted for useful execution. Wait makes no
queue/block/preemption mutation and need not enter the LP when its reason is
already known. Preserve native iteration/output identity conventions and count
only actual dispatched batches, with one corresponding completion decrement.

Retain rejection/reporting of unsupported control-only outputs (§16.3),
including the adapted reference's typed unexecuted preempt-only proposal.
Do not force an unrelated action or silently repair its policy to get a model
result. Unexpected pre-mutation failure remains fail-stop; after mutation
begins, propagate the failure and discard the run's state. No automatic
retry, fallback, rollback, or general recovery subsystem is selected.

### 19.8 Reference comparison and records

Extend the adapted reference's supported runtime while preserving its FCFS
service order, tail-victim preference, waiting-admission rule, resource model,
and policy-specific proposal/execution layout from research-context §16.1.
Apply native readiness before selecting new execution actions; busy residents
still count and remain possible victims under the agreed contract. Do not
import LP-only chunk/action caps, progress constraints, coefficient logic, or
decode-demand ordering into that policy. Reinspect the pinned upstream sources
where needed to describe differences; label this a parallel LPServe adaptation,
not upstream PP equivalence. Inherited policies can supply additional comparisons.

Run both schedulers under the same common controller coordination, model,
worker topology, workload, and declared comparable resource settings. Identical
coordination does not imply identical cost: LP may spend longer planning and
make different allocation/preemption choices. Do not attribute runtime effects
automatically to coefficients or require identical physical block IDs.

Extend existing traces only as needed: captured request sets/progress/resource
counts and policy inputs, problem/proposal identity, original selected victims
and execution, completion-confirmed omissions, actual emitted output, wait or
failure reason, and dispatch/completion association. Keep planned snapshot
utility separate from effective executed utility; if the latter is reported,
use the stated captured coefficients and actual actions, not an undocumented
refresh or a claim of current optimality. Record TP/PP degrees, topology,
limits, pool/watermark, and the shared coordination rule. Separate capture,
planning, commit, and controller-wait timing where measured. Instrumentation
does not select a Q11 performance/recovery criterion.

### 19.9 Implementation sequence and acceptance boundary

Use responsibility-based implementation names and preserve the D/E/F
separation. The affected source boundaries to inspect are:

| Responsibility | Existing files/interfaces |
|---|---|
| Shared controller coordination and dispatch/completion accounting | `sarathi/engine/base_llm_engine.py`, `sarathi/engine/pipeline_parallel_llm_engine.py`, `sarathi/core/scheduler/base_scheduler.py` |
| Immutable capture, readiness, victim sets, ranks, and coefficients | `lpserve_state_mapping.py`; live coordination in `sarathi/core/scheduler/lp_scheduler.py` |
| Original-plan validation, completed-victim adjustment, fresh native checks, and mutation | `lpserve_plan_execution.py`; retain the framework-light boundary of `lp_relaxation_scheduler.py` |
| Adapted reference proposal, readiness, and native execution | `sarathi/core/scheduler/adapted_vllm_scheduler.py`; preserve research-context §16.1 policy |
| Supported configuration and real engine entry | `sarathi/config.py`, `sarathi/engine/arg_utils.py`, active inference/comparison scripts |
| Focused checks | Existing planner, mapper, executor, live-scheduler, adapted-reference, EngineArgs, and relevant driver tests under `tests/` |

1. Recheck branch, revision, working tree, affected current source, and the
   pinned audit. Read this section, research-context §16.1/§22.2, and the
   mathematical source. Complete §19.4's mathematical alignment and proof
   review before implementing the amended contract. Preserve unrelated work.
2. Implement the shared capture/commit boundary, completion evidence, native
   readiness/victim mapping, effective execution checks, waiting behavior,
   and corresponding adapted-reference extension. Remove support guards only
   when their replacement checks exist. Exact lock placement, compact record
   shapes, and test configuration are routine implementation choices; they
   must preserve this contract and require no speculative abstractions.
3. Run focused CPU checks before GPU execution: existing LP/reference
   regressions; resource/set mapping with busy residents; no duplicate current
   execution; completion during planning; coherent capture (including the
   double-count example); unchanged selected actions; completed-victim omission
   without double recovery; unknown missing-victim rejection; protected commit
   and accurate batch counts; wait/idle/failure distinctions; and solver errors
   that are never hidden by waiting. Use controlled interleavings, not only
   timing-sensitive stress tests. No claim of general inherited repair follows.
4. On an already allocated Unity GPU node, run directly in the existing
   repository Python environment. Do not invoke `srun`, obtain another
   allocation, submit jobs, SSH elsewhere, or rebuild the environment unless
   explicitly requested. Report the exact environment failure if blocked.
5. Start with bounded TP>1/PP=1, TP=1/PP>1 with actual overlap, then TP>1/PP>1
   for a combined claim. Use a compatible model and available hardware; record
   exact degrees rather than invent a universal supported matrix. Use dummy
   weights for a scoped lifecycle milestone where appropriate; they do not
   establish generation quality. Check LP and the adapted reference.
6. Inspect admission, resident partial prefill, decode/block growth, omission
   and later selection, preemption/recomputation (including inherited in-flight
   eligibility), completion, final release, and final idle. Observe overlap in
   outstanding batches/dispatch and completion records; PP configuration alone
   is not overlap evidence. Check per-worker allocation counts/conservation and
   completion association without demanding identical physical block IDs.
7. Retain tested revision or base plus exact changes/hashes, host/allocation,
   interpreter/environment, model assets, commands, outputs, and trace findings.
   State which cases passed, failed, or were unexecuted. Earlier single-worker
   tests do not validate later parallel changes. Bounded success is scoped
   support, not all-workload correctness, fairness, performance, Q11 recovery,
   or upstream equivalence.

The completion boundary separates mathematical alignment, shared-engine and
executor implementation, live integration of both schedulers, and observed
GPU validation. None substitutes for the others. This record authorizes no
implementation run, commit, push, or new experiment by itself. Exact test
degrees/environment, measured coordination overhead, and behavior outside the
selected native paths remain to be established in the future task. Unrelated
OPEN research choices and inherited limitations stay explicit.
