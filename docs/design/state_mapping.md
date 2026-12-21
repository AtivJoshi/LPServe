[Normative scheduler design](../lp_scheduler_design.md#table-of-contents) · [Mapping checks (§15.3)](../lp_scheduler_design.md#153-phase-e-mapping-tests)

## 12. Read-only Phase E state mapping

### 12.1 Phase boundary

Phase E builds one coherent, immutable Phase D snapshot and is independently
testable without a solver. It MUST NOT mutate collections, blocks, status, or
prompt progress; construct replayable output; or choose fallback behavior.
After validating the authoritative ownership boundary, it returns either a
snapshot containing a nonempty `LPProblem` or a structured mapping failure. It
accepts only a nonempty arrived, unfinished request universe; an empty arrived
universe produced by direct mapping is a mapping failure. Neither result may
retain mutable LPServe objects. Ordinary future-only or completely empty
scheduling is handled by the live scheduler before mapper invocation (D-18).

### 12.2 Snapshot consistency

The mapper coherently captures snapshot ID/time, authoritative ownership,
status/completion, prompt progress, logical/physical block lengths, free blocks,
supported in-flight state, capacities, and selected OPEN policies. It fails on
incoherent state and never combines incompatible instants.

### 12.3 Complete mathematical-to-LPServe mapping

| Mathematical object | LPServe source or normative construction | Status |
|---|---|---|
| Request ID $i$ | Decimal string of the verified non-negative integer `Sequence.seq_id`; raw integer retained in the immutable snapshot | Resolved for the single-scheduler MVP by D-16 |
| `order_key` | `(raw_seq_id,)`, using the current engine's monotone integer counter assignment; stable identity, canonical variable order, and final tie-break only | D-16, amended 2026-10-12 |
| $U_t$ | Deduplicated arrived, non-finished sequences owned by the LP scheduler's inherited `waiting` or `running` collection | Resolved for the single-stage MVP by D-08 |
| $\mathcal R_t$, $\mathcal Q_t$ | Members of $U_t$ owned by `running` and by `waiting` | Amended 2026-10-12 |
| $\pi_i^E$, $\pi_i^Z$ | Built from the same captured queue state. Initial vLLM-oriented profile: service rank is current `running` position (including partial prefills), then arrived `waiting` position; victim rank is reverse `running` position | Approved R16 |
| $\mathcal Z_t$ | Owned resident, allocated, native-status-eligible requests on the selected native preemption path | MVP compatibility mode inherits known limitations; pipeline predicate OPEN |
| $P_i^{\mathrm{rem}}$ | `get_prompt_len() - get_num_prompt_tokens_processed()` | Resolved |
| Prefill eligibility | Positive remainder plus legal ownership/status/allocation path | Exact status policy must be documented |
| Decode eligibility | Prompt complete, zero remainder, resident/allocated, legal status, not in-flight | Resolved boundary; pipeline predicate OPEN |
| $U_i$ | `min(P_i_remaining, C_max)` | Resolved |
| $B_{\max}$ | Explicit combined prompt/decode token budget | Concrete config binding OPEN |
| $C_{\max}$ | Explicit per-request prefill cap | Concrete config binding OPEN |
| $S_{\max}$ | Explicit scheduled-metadata/action-width cap | Concrete config binding OPEN |
| Resident capacity | $N_{\max}=$ `max_num_seqs` in the LP row and the precommit check; $|\mathcal R_t|=$ `len(running)`; `running` is the authoritative resident ledger | D-08; LP row amended 2026-10-12 (D-27) |
| $F=M_t^{\mathrm{free}}$ | `block_manager.get_num_free_gpu_blocks()` | Resolved |
| $h$ | `block_manager.watermark_blocks` | Amended 2026-10-12; replaces $W_t$, which is removed (D-10) |
| $a_i^P$, resident partial prefill | Zero after resident ownership and block-table allocation are verified | Resolved |
| $a_i^P$, admission/recompute | `len(seq.logical_token_blocks)` | Resolved |
| $c_i^D$ | Exact logical/physical gap in $\{0,1\}$; another gap is a mapping failure | Decided (D-09, 2026-10-12) |
| $c_i^Z$ | Current physical block-table length | Resolved for legal candidate |
| $\alpha_i,\beta_i,\gamma_i$ | Finite, nonnegative values constructed from the same captured state by the coefficient data path below, fixed for the decision | Data path amended 2026-10-12; formulas, scales, and $\kappa$ OPEN |

**Utility input interface (approved 2026-10-04).** The mapper receives
utilities as a `Mapping[int, RequestUtility]` keyed by raw integer
`Sequence.seq_id`. The key set must equal the included arrived, unfinished
request set exactly; keys follow the raw-ID integer rules (booleans rejected),
and each value is a `RequestUtility` whose three fields are finite reals.
Malformed input, missing or extra keys, or invalid values are mapping failures.
The mapper copies validated values into new immutable records and retains no
reference to the caller's mapping. Duplicate entries that the caller
overwrote while constructing the dictionary cannot be detected by the mapper.
This choice fixes only the input shape; utility formulas, scaling, and the
D-01–D-04 policy decisions remain OPEN. *(amended 2026-10-12)* The values must
also be nonnegative. This externally supplied mapping remains a validated
payload where applicable, for example for explicit fixtures, but it is not the
sole route for coefficients; state-dependent policies use the data path below.

**Coefficient and rank data path (2026-10-12; P10 step 6).** Within the existing read-only mapping responsibility, one
scheduling decision proceeds as follows:

1. *Capture once.* Read and validate the live resource, request, and queue
   facts once at the synchronous boundary: ownership and queue positions,
   arrival and completion, prompt progress, logical and physical block counts,
   free and total blocks, $h$, and resident capacity. Copy them into immutable
   captured data. Subsequent rank, coefficient, and LP-problem construction use
   this captured data without another live-state capture. The executor still
   performs the complete current-state validation required by §§12.6–13 before
   mutation; that validation neither rebuilds the mapper nor recomputes ranks or
   coefficients.
2. *Construct ranks.* Build $\pi_i^E$ and $\pi_i^Z$ from the captured queue
   positions (initial vLLM-oriented profile in the table above).
3. *Construct coefficients.* Call a small pure coefficient-construction
   function on the immutable captured data and explicit policy parameters. It
   returns one $(\alpha_i,\beta_i,\gamma_i)$ per request in $U_t$. Validate
   every value as finite and nonnegative; otherwise return a mapping failure.
   The function receives no mutable `Sequence`, scheduler, block manager,
   callback, or engine object, and it performs no solve.
4. *Construct the problem.* Build the immutable `LPProblem` from the captured
   data, ranks, and validated coefficients. *(amended 2026-12-21, D-39)*
   Validate it with the per-request field checks off: those fields come from
   the checks above, so only the problem-level, rank, and completion-bonus
   checks run.

Ranks and coefficients are fixed for the whole decision: solve, extraction,
precommit validation, and execution use the values carried in the immutable
snapshot and plan. The executor MUST NOT recompute ranks or coefficients from
live queues. Explicit uniform utilities remain a usable policy: the function
returns the configured triple for every request. A validated per-request
mapping, as above, also remains an accepted policy input. The data path adds no
second mapper build, second live snapshot, dummy solve, new ownership
structure, or persistent history ledger. It prescribes responsibilities and
sequencing, not classes or new layers.

Final formulas, scales, and the optional $\kappa$ remain OPEN (D-01–D-04). If
the optional discarded-work penalty (R18) is instantiated, its computed-token
and output-progress primitives MUST come from the same capture; allocated
block capacity is not computed work. At `69e2180`, `LPScheduler` builds the
uniform utility mapping by reading the live queues before calling the mapper.
That is harmless for uniform values but would be a second live read for a
state-dependent policy, and it is superseded by this data path.

**Physical allocation representation (approved 2026-10-04).** The immutable
snapshot retains allocation quantities, not block identities: each request
record carries `physical_block_count: int`, equal to
`len(block_manager.get_block_table(seq))` for an allocated resident and `0`
for an unallocated waiting request. The native block manager remains the sole
holder of physical block identities; the mapper copies no block table and
keeps no separate allocation ledger. The logical/physical block gap and
$c_i^Z$ above use this count unchanged. Exact block numbers are no longer
preserved in the snapshot for debugging.

### 12.4 Ownership contract

For the single-stage MVP, the LP scheduler inherits `BaseScheduler` directly,
not `SLAIScheduler`, and uses the inherited collections as its only ownership
structures:

- `waiting` is the authoritative owner of every unallocated unfinished request
  awaiting initial admission or recomputation;
- `running` is the authoritative owner and resident ledger for every allocated
  unfinished request, whether or not that request is selected for the next
  forward pass.

Every unfinished request MUST occur in exactly one of those collections.
Unselected residents remain in `running`. At the supported mapping boundary,
`waiting` requests MUST be unallocated, `running` requests MUST have central
block tables, and resident ownership MUST agree with the block manager. Missing
ownership, cross-collection duplication, contradictory objects sharing an ID,
or an ownership/allocation mismatch is a mapping failure.

The mapper observes this state at the quiescent beginning of a scheduling
decision, before queue or block mutation, with one pipeline stage and no batch
in flight. Auxiliary priority or lookup structures MAY be added later only as
non-owning indexes; they MUST NOT define or extend the request universe. The LP
scheduler does not inherit SLAI's `_active_seq_ids`, `paused_prefills`, or
`decode_queue`. Pipeline ownership remains governed by D-24; the supported
single-stage state-stability contract is defined in Section 12.6 and D-19.

Phase E deduplicates the authoritative collections by `seq_id`, excludes future
and finished requests from $U_t$, and proves that every remaining owned request
appears in $U_t$ exactly once.

### 12.5 Capacity construction

Keep $B_{\max}$ (tokens now), $C_{\max}$ (one-request prefill cap),
$S_{\max}$ (execution actions now), and `max_num_seqs` (post-plan residents,
$N_{\max}$) separate. The admission watermark $h$ is read from the shared block
manager, not configured (amended 2026-10-12). One value may bind several only
under explicit approved policy with separate names and validation.

### 12.6 State stability and precommit validation

**Scope note (2026-10-18):** This remains the existing single-stage contract.
The approved future extension replaces whole-decision state stability with
protected capture, unprotected planning, and protected commit (§19.3).

For the single-stage MVP, state stability comes from the supported execution
contract rather than a new lock or version subsystem. The same engine instance
MUST receive no overlapping state-changing public calls; mapping starts with
one pipeline stage and zero running batches; and mapping, solve, extraction,
fresh prevalidation, and execution occur synchronously within one scheduler
decision call. Pipeline execution and concurrent public engine calls are
outside this contract.

The plan carries the snapshot ID to associate it with the mapped problem and
diagnostics; the ID is not a lock, reservation, or proof of unchanged state.
Immediately before its first mutation, Phase F MUST verify that the plan belongs
to the current mapped problem and validate the complete plan against current
state as specified in Section 13. This includes current request ownership and
eligibility, action and resident bounds, supported in-flight state, and native
memory feasibility for all actions together in execution order. Any identity
mismatch or failed prevalidation is a precommit failure with zero mutation.
Under D-17 the MVP raises its top-level scheduling failure and does not
automatically retry or re-plan.

**Approved simplification (2026-10-04):** The synchronous, non-overlapping
execution contract supplies state stability. Phase F therefore does not perform
a separate field-by-field comparison with the earlier snapshot or rebuild the
mapper to compare its output. This removes a redundant comparison while
preserving complete current-state plan validation. It gives up the separate
comparison's detection of unexpected state changes that violate the execution
contract; integration must verify the supported synchronous execution path.
Pipeline execution and overlapping state-changing calls remain unsupported.
No additional lock, state-version counter, reservation, or layer-local retry
mechanism is required for this scoped MVP.
