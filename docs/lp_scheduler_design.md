# LPServe LP-Relaxation Scheduler Design

**Document role:** Normative implementation specification  
**Target repository:** [`AtivJoshi/LPServe`](https://github.com/AtivJoshi/LPServe)  
**Code baseline:** [`c3e014363dd50e1830d7c85c3d043eab69fdc9e5`](https://github.com/AtivJoshi/LPServe/commit/c3e014363dd50e1830d7c85c3d043eab69fdc9e5)  
**Design date:** 2026-09-04  
**Implementation target:** Primal Heuristic 1, LP relaxation followed by deterministic integer extraction

**Corrected-framework amendment:** 2026-10-12; implemented for the scoped single-stage path (status refreshed 2026-11-01; §2.1)

**Future parallelism extension approved:** 2026-10-18; design recorded in [§19](design/future_parallelism.md#19-approved-future-tp-and-pp-extension), implementation and validation pending. The existing single-stage contract remains in force until that extension is implemented and checked.

This file and the sections linked from its contents form one normative
implementation specification. See [§2.1](#21-revision-boundary) for revision and evidence boundaries.

## Table of contents

1. [Purpose, authority, and scope](#1-purpose-authority-and-scope)
2. [Design status and terminology](#2-design-status-and-terminology)
3. [End-to-end responsibility decomposition](#3-end-to-end-responsibility-decomposition)
4. [Scheduling universe and request eligibility](#4-scheduling-universe-and-request-eligibility)
5. [Mathematical objects and domains](#5-mathematical-objects-and-domains)
6. [Capacity model](#6-capacity-model)
7. [Normative ILP and LP relaxation](#7-normative-ilp-and-lp-relaxation)
8. [Planning-memory quantities](#8-planning-memory-quantities)
9. [Pure Phase D interfaces](#9-pure-phase-d-interfaces)
10. [Whole-action extraction](#10-whole-action-extraction)
11. [Numerical and feasibility invariants](#11-numerical-and-feasibility-invariants)
12. [Read-only Phase E state mapping](design/state_mapping.md#12-read-only-phase-e-state-mapping)
13. [Validated Phase F action execution](design/execution_and_failures.md#13-validated-phase-f-action-execution)
14. [Failure contracts](design/execution_and_failures.md#14-failure-contracts)
15. [Testing and phase acceptance requirements](#15-testing-and-phase-acceptance-requirements)
16. [Known inherited framework limitations in MVP compatibility mode](#16-known-inherited-framework-limitations-in-mvp-compatibility-mode)
17. [Decision register](#17-decision-register)
18. [Traceability and change control](#18-traceability-and-change-control)
19. [Approved future TP and PP extension](design/future_parallelism.md#19-approved-future-tp-and-pp-extension)

## 1. Purpose, authority, and scope

### 1.1 Document contract and source authority

This is the normative Phases D--F implementation contract. Its sources are:

| Source | Authority |
|---|---|
| `docs/math/main-llm-serving.tex` | Mathematical source of truth |
| `LP Scheduler Research Context.md` | Implementation principles, validation, and phase boundaries |
| `lpserve_scheduler_architecture.md` | Descriptive Phase C audit evidence at the audited revision |
| `project_status.md` | Chronological project state and handoffs |
| Current LPServe repository | Code facts absent, ambiguous, or changed since the audit |

Architecture detail and research history remain in their source documents. A
conflict MUST be recorded, not silently resolved. **MUST**, **MUST NOT**,
**SHOULD**, and **MAY** decrease in strength; **OPEN** is never an implicit
default, and **BLOCKER** prohibits the affected correctness claim.

### 1.4 In scope

The first implementation includes:

- the myopic ILP from `docs/math/main-llm-serving.tex`;
- its true continuous relaxation, including continuous $x_i$;
- explicit solver-result handling;
- the deterministic LP-guided whole-action constructor (§10), which preserves the
  amended integer constraints and useful execution;
- a framework-light Phase D mathematical layer;
- read-only Phase E construction of LP inputs from LPServe;
- validated Phase F translation of integer actions into LPServe-native operations;
- synthetic, state-mapping, integration, and tiny GPU validation.

### 1.5 Out of scope

The following are not part of this design:

- Primal Heuristic 2;
- Lagrangian or hierarchical slow-path/fast-path scheduling;
- MPC or predictive formulations;
- CPU swapping;
- production-grade solver optimization before correctness is established;
- an unproved approximation ratio;
- equivalence claims between LPServe policies and current upstream serving systems;
- pipeline-parallel execution before the approved extension in §19 is implemented and its validation gates pass.

Only decisions recorded as resolved in Section 17 are selected. The future
parallelism design is selected in §19; it does not establish implemented or
tested support. Utility functions and every remaining OPEN item have no
implicit default. The admission watermark is read from the shared block manager (§8.1).
Phase F metadata ordering is resolved for the supported
single-stage scope by D-21. The
selected pre-mutation failure response is the scoped fail-stop rule in Section
14.2 and D-17. The selected post-mutation response is the no-rollback,
fail-stop rule in Section 14.4 and D-20. No alternate-policy fallback is
selected.

## 2. Design status and terminology

### 2.1 Revision boundary

The Phase C architecture audit and this design's code baseline are pinned to commit `c3e0143`. GitHub `main` was verified to point to that commit when the design was prepared. The later committed changes through `6fbc046` were documentation-only and did not change the audited implementation paths; they do not repin the historical architecture audit. Architecture claims in this document therefore remain claims about `c3e0143`. If implementation begins from a later commit or a working tree with relevant source changes, the affected paths in the architecture reference MUST be rechecked before relying on them.

**Corrected-framework amendment (2026-10-12).** This revision aligns the design with the
mathematical correction in `docs/math/main-llm-serving.tex` (`subsec:myopic_ilp`,
committed at `b1addc8`; `subsec:lp_relaxation`, committed at `69e2180`) and with
the [R01–R21 decisions in the historical Phase F.4 discussion](lp_scheduler_architecture_discussion_phase_F.4.md#decisions-and-directions-already-recorded).
Amended passages retain their decision dates. They are normative requirements;
implementation and validation have separate evidence below. At `69e2180` the code still implemented
the superseded contracts: the conservative one-block decode charge, the planning
reserve, indicator locking with dominant and safety preemption, `order_key`-only
ordering, head-of-queue idle detection, utility validation that checks finiteness but
does not reject negative values, utility construction that reads live queues
before mapping, and
no pre-registration admission check. Evidence paragraphs that cite those contracts
(for example, scoped inputs with `memory_reserve` or `conservative_one_block_v1`)
remain revision-specific historical evidence; they do not validate the amended
requirements. Manuscript sections after `subsec:lp_relaxation` are unrevised (see
the red revision boundary there) and are not normative for this design.

**Implementation status (2026-11-01; source review at `35e0eab`).** The
corrected planner, mapper, executor, live scheduler, request-admission check,
and obsolete-argument rejection are implemented. The
[corrected CPU handoff](handoffs/lp_scheduler_integration_handoff.md#corrected-connected-cpu-framework-2026-10-13-awaiting-review)
records the §15.7 checks at `9a6ca3c` plus retained changes and later fixes.
[Project status](project_status.md) indexes subsequent GPU and policy evidence.
This refresh removes obsolete “implementation pending” tags from the corrected
single-stage requirements; it changes no requirement and grants no broader
acceptance. Earlier scoped configurations and evidence retain their original
revision boundaries. F01/F03/F04 closure was left to review in that handoff;
this refresh does not silently close them. F02 and Q11 remain OPEN.
The running-order policy and bounded CPU batch have a separate explicit
[acceptance record](handoffs/scheduler_comparison_handoff.md#acceptance-and-subsequent-analysis-2026-10-26).
TP/PP (§19) remains approved future work, unimplemented and unvalidated.

### 2.2 Terminology bridge

| Mathematical term | LPServe-facing meaning |
|---|---|
| Request (i) | A `Sequence`, identified by `seq_id` |
| Positive prefill $x_i>0$ | `SequenceScheduleMetadata(seq_id, prompt_chunk_len=x_i)` |
| Decode $y_i=1$ | `SequenceScheduleMetadata(seq_id, prompt_chunk_len=0)` |
| Preemption $z_i=1$ | Recomputation preemption: release physical KV blocks and return the sequence to `WAITING` through native replay |
| Do nothing | Omit the request from scheduled, preempted, and ignored output fields and leave its state unchanged |
| Resident | Owned by the scheduler as GPU-resident and possessing the required physical block table |
| Planning memory | Scalar KV-block accounting used by the LP; not proof of allocator feasibility |
| Physical feasibility | Exact legality under current block tables, status, ownership, admission/append gates, and mutation order |

`prompt_chunk_len` MUST never be negative. The audited constructor would treat a negative value as decode metadata rather than rejecting it, so the LP executor must validate this before constructing output.

### 2.3 Separation from the architecture reference

This document relies especially on Sections 6–8, 11–18, 20–23, and 26–28 of `lpserve_scheduler_architecture.md`. Those sections remain the authoritative detailed account of request state, ownership, scheduler output replay, block allocation, recomputation, pipeline behavior, and known defects. Their walkthroughs are not duplicated here.

### 2.4 MVP compatibility and minimalism policy

The immediate objective is a basic runnable LP scheduler. For this MVP, the LP
path reuses existing LPServe/SLAI native behavior, including recomputation
preemption, without repairing pre-existing serving-framework defects. Known or
newly discovered inherited framework issues are documented as limitations unless
they prevent the selected MVP path from running. They are not evidence that the
LP scheduler repaired them, and affected runs do not establish corrected
framework semantics.

The MVP implements the smallest path needed for that objective. It does not add
speculative abstractions, fallback policies, retries, rollback, broad
compatibility handling, or exhaustive edge-case coverage. Unsupported states or
unexpected failures fail visibly through a clear error or structured failure
result; they are not silently repaired or converted into fabricated actions.

## 3. End-to-end responsibility decomposition

The conceptual flow is `LPServe state → Phase E read-only snapshot → utility and
LP construction → Phase D solve/extraction/plan validation → Phase F fresh
physical prevalidation → native execution → SchedulerOutputs`. It does not
prescribe a class hierarchy.

| Responsibility | Owning phase/layer | Mutation allowed? |
|---|---|---:|
| Define variables, constraints, and extraction | Phase D mathematical layer | No |
| Construct utilities | Policy input to Phase D | No LPServe mutation |
| Snapshot requests and resources | Phase E state mapper | No |
| Solve and extract | Phase D | No |
| Validate mathematical plan | Phase D | No |
| Revalidate current physical state | Phase F precommit validator | No |
| Apply queue and central block changes | Phase F executor | Yes, after successful prevalidation |
| Construct `SchedulerOutputs` | Phase F executor | Yes, as part of the same ordered commit |
| Replay engine/worker changes | Existing LPServe engine and workers | Yes |

Phase D MUST NOT import or accept mutable LPServe `Sequence`, scheduler, block-manager, or engine objects. Phase E MUST NOT call allocation, append, free, preemption, status-transition, or queue-mutation methods. Phase F MUST NOT run if any preceding result is unsuccessful.

## 4. Scheduling universe and request eligibility

### 4.1 Mathematical request set

At scheduler decision epoch (t),

$$
U_t
=
\{i : i\text{ is arrived, non-finished, scheduler-owned, and relevant at }t\}.
$$

Phase E starts from the new scheduler's authoritative ownership structures,
deduplicates by `seq_id`, rejects contradictory duplicate objects or ownership,
excludes future and finished requests, and preserves every remaining owned
request exactly once. It MUST NOT assume `waiting ∪ running` is universally
complete or inherit SLAI auxiliary ownership; see the architecture reference.

*(amended 2026-10-12)* Partition $U_t$ by allocation state into the resident set
$\mathcal R_t$ (allocated, owned by `running`, including residents omitted from
the next forward pass) and the waiting set $\mathcal Q_t$ (arrived and
unallocated, owned by `waiting`, including recomputation-preempted requests).
Decode and preemption eligibility lie in $\mathcal R_t$; prefill eligibility lies
in $\mathcal R_t\cup\mathcal Q_t$. Requests that have not arrived are outside
$U_t$ and take no action.

### 4.2 Remaining prompt work

For every $i\in U_t$,

$$
P_i^{\mathrm{rem}}(t)
=
\texttt{get\_prompt\_len()}
-
\texttt{get\_num\_prompt\_tokens\_processed()}.
$$

Phase E rejects a negative remainder. Prefill requires positive remaining work
and a legal LPServe status, ownership, arrival, allocation, and execution path.

### 4.3 Decode eligibility

Decode requires an arrived, non-finished, prompt-complete request with
$P_i^{\mathrm{rem}}=0$, resident allocation, legal status/ownership, and no
in-flight blocker. Zero `prompt_chunk_len` encodes an already validated
decode; it never proves decode legality.

### 4.4 Legally preemptible set

Define

$$
\mathcal Z_t
=
\left\{
i\in U_t:
i\text{ is resident and legally preemptible at the beginning of }t
\right\}.
$$

For the MVP, membership follows the selected scheduler's native preemption
eligibility and ownership path: the request is resident, unfinished, allocated,
and has a native executing status. `RUNNING`/`PAUSED` alone remains insufficient
without the selected scheduler ownership and allocation checks. For
$i\notin\mathcal Z_t$, $z_i=0$; Phase D receives $\mathcal Z_t$ explicitly and
never infers eligibility from relaxed values or metadata. This compatibility
rule inherits the framework's known recomputation, control-only, and in-flight
limitations; it is not a proof of safe release or corrected semantics.

### 4.5 Do nothing and non-LP control actions

The canonical do-nothing action is

$$
x_i=y_i=z_i=I_i^P=0.
$$

It leaves queues, status, prompt progress, and block tables unchanged. Prompt
rejection/ignore is not an LP variable and remains separately validated control
behavior, including the Section 16 control-only-output gate.

## 5. Mathematical objects and domains

### 5.1 Per-request decision variables

For each $i\in U_t$:

| Object | Integer-domain meaning | LP-relaxation domain |
|---|---|---|
| $x_i(t)$ | Number of prefill tokens; $\mathbb Z_{\ge0}$ | $\mathbb R_{\ge0}$ |
| $y_i(t)$ | Whether one decode token is scheduled; $\{0,1\}$ | $[0,1]$ |
| $I_i^P(t)$ | Whether a positive prefill is scheduled; $\{0,1\}$ | $[0,1]$ |
| $z_i(t)$ | Legal preemption; $\{0,1\}$ for $i\in\mathcal Z_t$, otherwise fixed at zero | $[0,1]$ for $i\in\mathcal Z_t$, otherwise fixed at zero |

The continuous relaxation MUST relax $x_i$. Leaving $x_i$ integral would produce a mixed-integer program rather than the specified LP.

### 5.2 Per-request state parameters

| Object | Meaning | Required unit |
|---|---|---|
| $P_i^{\mathrm{rem}}(t)$ | Unprocessed prompt tokens | Tokens |
| $U_i(t)$ | $\min(P_i^{\mathrm{rem}}(t),C_{\max})$; the manuscript's $q_i$ | Tokens |
| $a_i^P(t)$ | Fixed block charge for any positive prefill | Physical KV blocks |
| $c_i^D(t)$ | Actual additional blocks allocated by one decode, in $\{0,1\}$ (D-09, amended) | Physical KV blocks |
| $c_i^Z(t)$ | Blocks recovered by legal preemption (whole cache) | Physical KV blocks |
| $\pi_i^E(t)$ | Immutable service rank for this decision; smaller first (amended) | Rank |
| $\pi_i^Z(t)$ | Immutable victim rank for $i\in\mathcal Z_t$; smaller first (amended) | Rank |
| $\alpha_i(t)$ | Utility of one decode | OPEN scale |
| $\beta_i(t)$ | Utility per prefill token | OPEN scale |
| $\gamma_i(t)$ | Preemption penalty coefficient | OPEN scale |

Utility coefficients MUST be supplied explicitly. *(amended 2026-10-12)* The mathematical source requires them to be finite and nonnegative on a common utility scale. They may depend on state but are fixed during each decision (R17). Their values, formulas, and normalization remain OPEN (D-01–D-04).

### 5.3 System parameters

| Object | Meaning |
|---|---|
| $B_{\max}$ | Maximum combined number of prefill and decode tokens in the next forward pass |
| $C_{\max}$ | Maximum prefill chunk offered to any one request |
| $S_{\max}$ | Maximum number of scheduled execution actions in the next forward pass |
| $F=M_t^{\mathrm{free}}$ | Free physical KV blocks at the snapshot boundary. The amended `subsec:myopic_ilp` defines the alias $M_{\mathrm{avail}}=F$ with no reserve; later manuscript sections that use $M_{\mathrm{avail}}$ remain unrevised |
| $h$ | Shared block manager's admission watermark in blocks; not a reserve (§8.1; amended) |
| $N_{\max}$ | Resident capacity, `max_num_seqs`; counts all retained residents; not $S_{\max}$ (amended) |

The independent planning reserve $W_t$ is removed (D-10, amended 2026-10-12).

## 6. Capacity model

### 6.1 Token-volume budget $B_{\max}$

The target accounting is

$$
\sum_{i\in U_t}(x_i+y_i)\le B_{\max}.
$$

Each prefill token and scheduled decode costs one unit; this is accounting, not
equal wall-clock cost. Its binding/static policy is OPEN, and the VLLM-named
admission budget is not a substitute because it excludes decode actions.

### 6.2 Per-request chunk cap $C_{\max}$

For every request,

$$
0\le x_i\le U_i,
\qquad
U_i=\min(P_i^{\mathrm{rem}},C_{\max}).
$$

$U_i$ is the manuscript's $q_i$. $C_{\max}$ is a chunk cap, not a memory
coefficient; its binding is OPEN.
LPServe prompt chunks have no universal block-alignment requirement; alignment
may be a policy choice, but it is not native legality.

### 6.3 Scheduled-action width $S_{\max}$

The action-width constraint is

$$
\sum_{i\in U_t}(I_i^P+y_i)\le S_{\max}.
$$

Preemption is excluded because $S_{\max}$ counts next-forward execution actions.
For valid output,

$$
\sum_i(\hat I_i^P+\hat y_i)
=
|\texttt{scheduled\_seq\_metadata\_list}|.
$$

Its value and binding are OPEN.

### 6.4 Separate resident capacity

LPServe's `max_num_seqs` constrains residents, not forward-pass width, and
MUST be enforced separately from $S_{\max}$.

Let $R_t$ be the authoritative resident set before the plan, $A_t$ the set of nonresident requests selected for admission, and $P_t$ the set selected for preemption. The precommit validator MUST enforce

$$
R_t'=(R_t\setminus P_t)\cup A_t,
\qquad
|R_t'|\le\texttt{max\_num\_seqs}.
$$

Resident decode/partial prefill adds no resident; legal preemption removes one;
admission consumes one regardless of chunk size.

*(amended 2026-10-12)* Under R08 the resident limit is also an LP constraint:

$$
|\mathcal R_t|-\sum_{i\in\mathcal R_t}z_i+\sum_{i\in\mathcal Q_t}I_i^P\le N_{\max},
\qquad N_{\max}=\texttt{max\_num\_seqs}.
$$

Every retained resident counts, including one omitted from the next forward
pass. The precommit check above remains required against current state. The
former instruction to keep this check outside the LP to preserve a
three-global-constraint structure is superseded (§7.3).

### 6.5 Decode caps from existing policies

SLAI's `limit_total_decodes` MUST NOT enter this LP without explicit
mathematical revision because it adds a global constraint.

## 7. Normative ILP and LP relaxation

For readability, the explicit time argument is omitted below.

### 7.1 Integer formulation

The one-step ILP is

$$
\max_{\mathbf x,\mathbf y,\mathbf z,\mathbf I^P}
\quad
\sum_{i\in U_t}
\left(\alpha_i y_i+\beta_i x_i\right)
-
\sum_{i\in\mathcal Z_t}\gamma_i z_i
$$

subject to the rows below, where

$$
H=F+\sum_{i\in\mathcal R_t}c_i^Zz_i-\sum_{i\in U_t}a_i^PI_i^P
$$

is a linear expression for the free blocks after selected preemptions and
prefills, before decodes; it is not a decision variable:

$$
\sum_{i\in U_t}(x_i+y_i)\le B_{\max},
\tag{token volume}
$$

$$
\sum_{i\in U_t}(I_i^P+y_i)\le S_{\max},
\tag{action width}
$$

$$
H-\sum_{i\in U_t}c_i^D y_i\ge0,
\tag{actual memory}
$$

$$
\sum_{i\in U_t}y_i\le S_{\max}H,
\tag{decode prerequisite}
$$

$$
H\ge h\,I_i^P
\qquad \forall i\in\mathcal Q_t,
\tag{admission watermark}
$$

$$
|\mathcal R_t|-\sum_{i\in\mathcal R_t}z_i+\sum_{i\in\mathcal Q_t}I_i^P\le N_{\max},
\tag{resident capacity}
$$

$$
\sum_{i\in U_t}(I_i^P+y_i)\ge1,
\tag{useful execution}
$$

$$
I_i^P\le x_i\le U_iI_i^P
\qquad \forall i\in U_t,
\tag{prefill linkage}
$$

$$
I_i^P\le\mathbf 1\{i\in\mathcal P_t\},
\qquad
y_i\le\mathbf 1\{i\in\mathcal D_t\}
\qquad \forall i\in U_t,
\tag{eligibility}
$$

where $\mathcal P_t$ and $\mathcal D_t$ are the prefill- and decode-eligible sets
of §§4.2–4.3 (decode eligibility includes $P_i^{\mathrm{rem}}=0$),
and

$$
I_i^P+y_i+z_i\le1
\qquad \forall i\in U_t.
\tag{mutual exclusion}
$$

The integer domains are those in Section 5. For $i\notin\mathcal Z_t$, $z_i=0$.

*(amended 2026-10-12)* This is the committed `subsec:myopic_ilp` formulation. The independent
reserve $W_t$ is removed and no final-state reserve is imposed. When $h=0$ the
watermark rows are implied by actual memory and MAY be omitted. Useful execution
applies only after input and admission validation to a nonempty arrived
universe (D-18, D-26); preemption alone does not satisfy it, and a state without
a legal useful integer plan is infeasible and reported, never given an invented
action. Under the declared execution order (victims, prefills, zero-demand
decodes, one-block decodes; §13), the rows match the shared allocator checks.
Free memory is least, equal to $H$, after the last admission, so one watermark row
per admission covers the whole admission group without charging $h$ per
admission. Because $H$ is an integer and at most $S_{\max}$ decodes are selected,
the decode prerequisite means $H\ge1$ whenever any decode is selected; this
covers the free-block-before-decode check for zero-demand decodes, and actual
memory then covers the one-block decodes. The watermark is an admission check,
not a reserve: decodes may consume the blocks it protects. $S_{\max}$ bounds
execution actions; $N_{\max}$ bounds residents. These arguments assume a coherent
synchronous non-sharing snapshot, correct fixed charges and whole-cache
recovery, independent legal preemptions, and $c_i^D\in\{0,1\}$. They do not
replace Phase F prevalidation or establish whole-engine correctness. Admission
validity does not guarantee eventual completion.

### 7.2 Continuous relaxation

The LP retains every constraint above, including useful execution, resident
capacity, actual memory, the decode prerequisite, and every watermark row, and
replaces the domains with

$$
x_i\in\mathbb R_{\ge0},
\qquad
y_i,I_i^P\in[0,1],
$$

and

$$
z_i\in[0,1]\quad(i\in\mathcal Z_t),
\qquad
z_i=0\quad(i\notin\mathcal Z_t).
$$

The relaxed solution is denoted

$$
(\tilde{\mathbf x},\tilde{\mathbf y},
  \tilde{\mathbf z},\tilde{\mathbf I}^{P}).
$$

It is never directly executable; it only guides extraction (§10).

### 7.3 Coupling structure and fractional solutions

*(amended 2026-10-12)* Token volume, action width, actual memory, the decode prerequisite,
resident capacity, useful execution, and the per-admission watermark rows couple
requests through shared totals. Eligibility, linkage, mutual exclusion, and
preemption support are request-local. The former three-global-constraint
argument and the expected at-most-three-fractional-request property are
retired: the watermark rows admit optimal vertices with arbitrarily many
fractional requests (analytical construction in `subsec:lp_relaxation`).
Extraction correctness MUST NOT depend on the number of fractional requests, on a
vertex or basic solution, or on solver basis behavior.

An explicit constraint matrix repeats $H$'s coefficients in every watermark row,
so storage can be quadratic in the worst case: up to $|\mathcal Q_t|$ added rows
with $O(|U_t|)$ nonzeros each. No auxiliary variable or multiple-solve
reformulation is approved to change this.

*(amended 2026-12-08; user decision)* The solver's LP adds one free auxiliary
variable $H$, the last column after the $4n$ request columns and any
completion columns, defined by one equality row
$H+\sum_i a_i^PI_i^P-\sum_{i\in\mathcal R_t}c_i^Zz_i=F$. The actual-memory
($\sum_ic_i^Dy_i-H\le0$), decode-prerequisite
($\sum_iy_i-S_{\max}H\le0$), and watermark ($hI_i^P-H\le0$) rows use it, so
the matrix has $O(n)$ nonzeros. The feasible request vectors and the objective
are unchanged; among tied optima the solver may return a different vertex. The
adapter drops $H$ from the vector before relaxed validation, which recomputes
$H$ from the request values (§11). Multiple-solve reformulations remain
unapproved.

## 8. Planning-memory quantities

### 8.1 Free memory and admission watermark

*(amended 2026-10-12)* $F=M_t^{\mathrm{free}}$ is the block manager's current free
physical-block count at the read-only snapshot boundary. $h$ is the shared
block manager's admission watermark, `watermark_blocks`
$=\lfloor\texttt{watermark}\cdot T\rfloor$ for total pool $T$ (default
watermark 0.01, so $h=0$ when $T<100$). The mapper reads it once; it is not an
LP configuration value.

The native admission check requires the free blocks minus the admitted request's
full demand to be at least $h$. The inherited schedulers' `can_append_slot()`
convention requires at least one free block before each decode, even at zero
gap, and applies no watermark (§8.3). The LP represents these two checks
separately: the admission watermark
($H\ge hI_i^P$) and the decode prerequisite ($\sum_iy_i\le S_{\max}H$). The
independent planning reserve $W_t$ is removed (D-10). No final-state reserve is
imposed, and neither check may be silently replaced by a reserve.

### 8.2 Fixed prefill admission charge

For a positive prefill action,

$$
a_i^P(t)
=
\begin{cases}
0,
& \text{if (i) is resident and already allocated},\\
A_i(t),
& \text{if (i) requires admission or recomputation},
\end{cases}
$$

where

$$
A_i(t)=|\texttt{logical\_token\_blocks}_i|.
$$

The charge is $a_i^P I_i^P$: admission/recomputation allocates the full current
logical context even for one prompt token, so reducing $x_i$ never reduces
$a_i^P$. Zero resident-prefill charge requires Phase E verification of residency
and allocation.

### 8.3 Decode demand

The exact next-step marginal block demand is

$$
d_i^{\mathrm{exact}}(t)
=
\max\left(
0,
|\texttt{logical\_token\_blocks}_i|
-
|\texttt{physical\_block\_table}_i|
\right),
$$

normally zero or one.

*(amended 2026-10-12)* D-09 is decided: $c_i^D$ is this exact demand and MUST be zero or one for
a decode-eligible resident. A gap outside $\{0,1\}$ is an unsupported-state
mapping error, never a clamped demand. The conservative one-block charge
(`conservative_one_block_v1`) is retired for the corrected path. The inherited
schedulers' free-block convention is represented by the decode prerequisite
(§§7.1, 8.1), not by charging every decode a block. Selected decodes with
$c_i^D=0$ execute before those with $c_i^D=1$ (§13).

**Clarification 2026-10-19 (source review at `2c61d3e`; no contract change).**
The LP follows the one-free-block-before-decode convention enforced by the
inherited [vLLM-style](../sarathi/core/scheduler/vllm_scheduler.py),
[Sarathi](../sarathi/core/scheduler/sarathi_scheduler.py),
[SLAI](../sarathi/core/scheduler/slai_scheduler.py), and
[SimpleChunking](../sarathi/core/scheduler/simple_chunking_scheduler.py)
schedulers through `can_append_slot()`. References here to the native append
gate mean this scheduler convention, not a physical allocator requirement:
[`append_slot()`](../sarathi/core/block_space_manager/base_block_space_manager.py)
allocates only for an actual block gap, and worker replay ignores the query's
return value. Zero-demand decodes can execute with no free blocks, as observed
in the [bounded comparison](handoffs/scheduler_comparison_handoff.md#addendum-2026-10-18-memory-pressure-case).
The adapted vLLM reference uses actual additional demand and does not enforce
this convention. Both implementations remain unchanged. Whether to remove the
convention from LP or add it to the adapted reference is deferred; either
requires an explicit later decision and corresponding contract updates.

### 8.4 Preemption recovery

For every $i\in\mathcal Z_t$,

$$
c_i^Z(t)
=
|\texttt{physical\_block\_table}_i|.
$$

This is the audited non-sharing manager's recovery from `free(seq)`.
*(amended 2026-10-12)* Safety repair is retired (§10). A legal victim with $c_i^Z=0$ is not
excluded, because it can release a resident place.

### 8.5 Planning feasibility is not execution feasibility

Satisfying the amended resource rows of §7.1 does not prove execution
feasibility. It omits allocator gates, legality,
in-flight safety, replay, and partial failure. Phase D proves planning
feasibility only; Phase F owns physical and operational prevalidation.

## 9. Pure Phase D interfaces

This section specifies semantic interfaces, not implementation code or mandatory class names.

### 9.1 LP request record

Each request record MUST contain only immutable, framework-independent data:

- stable request ID;
- $P_i^{\mathrm{rem}}$ and $U_i$;
- prefill-, decode-, and preemption-eligibility flags;
- resident or waiting membership ($\mathcal R_t$ or $\mathcal Q_t$) (amended);
- $a_i^P$, exact $c_i^D\in\{0,1\}$, and $c_i^Z$;
- service rank $\pi_i^E$ and, for $i\in\mathcal Z_t$, victim rank $\pi_i^Z$,
  immutable for the decision (amended);
- $\alpha_i,\beta_i,\gamma_i$, finite and nonnegative, constructed as specified in
  §12.3 (amended 2026-10-12);
- an immutable lexicographic `order_key`.

It MUST NOT contain a mutable `Sequence`, scheduler collection, block manager, callback, or engine object.

`order_key` MUST be present, unique within the snapshot, finite/comparable, and
normalized to a tuple of integers; malformed, duplicate, or unstable keys are
invalid input. For the single-scheduler MVP, the current engine's monotone
counter provides each `Sequence` with a unique non-negative integer
`seq_id`. Phase E preserves that raw integer in its immutable snapshot,
normalizes the Phase D `request_id` to its decimal string, and constructs
`order_key=(raw_seq_id,)`. Non-integer, negative, duplicate, or otherwise
unsupported live IDs are mapping failures. This scoped rule MUST be revisited
if request-ID generation changes or a scheduling universe spans independent
ID generators.

*(amended 2026-10-12)* Under D-16, `order_key` remains the stable request identity, the canonical
LP variable and vector order, and the final tie-break. It MUST NOT determine
policy preference: extraction comparisons, victim emission, and execution
order use LP values and ranks first (§§10, 13).

### 9.2 LP problem record

The problem record MUST contain:

- the ordered, unique request records defining $U_t$;
- explicit membership of $\mathcal Z_t$;
- $B_{\max},C_{\max},S_{\max},N_{\max}$, $F=M_t^{\mathrm{free}}$, $h$, and the
  current resident count $|\mathcal R_t|$ (amended 2026-10-12; $W_t$ removed);
- no decode-memory policy identifier: exact demand is mandatory (amended
  2026-10-12);
- the selected numerical-policy identifier or explicit tolerance values;
- a snapshot identifier associating the mapped problem, returned plan, and
  diagnostics; state stability and current-state validation are governed by
  Section 12.6, not by the identifier.

**Snapshot identifier (approved 2026-10-04).** The snapshot ID is
`str(scheduler._iteration_id)`, the decimal string of the inherited scheduler
iteration number already read and validated by the mapper; it is carried
unchanged as the `StateSnapshot` snapshot ID, `LPProblem.problem_id`, the
returned plan's problem ID, and diagnostics. It identifies one scheduling
decision within one scheduler instance only. It is not a content fingerprint,
proof of unchanged state, or globally unique identifier, so plans MUST NOT be
reused across scheduler instances or runs. The mathematical layer's existing
problem/plan identity check is retained. This replaces the earlier SHA-256
content fingerprint and adds no counter, UUID, timestamp, or version system.

The record MUST be validated and sorted ascending by `order_key` before solver
invocation. This canonical order is used for LP variables and solver-vector
reconstruction.

### 9.3 Solver result

The project-owned adapter for `scipy.optimize.linprog`/HiGHS MUST convert
this document's maximization objective to SciPy minimization and use a
deterministic explicit variable/request association. It returns a project-owned
structured result; raw SciPy `OptimizeResult` and other SciPy state MUST NOT
cross the Phase D interface. Diagnostics MAY retain solver/version,
method/options, raw status, success, message, and iteration fields.

The adapter MUST normalize SciPy results as follows:

| SciPy status or outcome | Project-owned category |
|---|---|
| `0` | Optimal candidate |
| `1` | Solver limit or early termination |
| `2` | Solver-reported LP infeasibility (amended) |
| `3` | Unbounded |
| `4` | Numerical or solver difficulty |
| Unknown status or structurally inconsistent result | Invalid/malformed solver output |
| Exception or interruption | Explicit exception or interruption non-success |

Only normalized SciPy `status == 0` is an optimal candidate; message text is
non-contractual. It still requires independent relaxed-solution validation:
`success != True` or no usable primal vector is invalid/malformed. Every
other category is non-success and cannot reach extraction. A rejected vector
may retain diagnostics but MUST NOT yield fabricated, silently rounded, or
all-zero actions.

*(amended 2026-10-12; user decision R21)* Status `2` is
reported as **solver-reported LP infeasibility**, a distinct non-success outcome
that retains the raw status, message, and other available diagnostics. It is a
numerical solver report, not an exact mathematical certificate. The statement
that an infeasible relaxation implies an infeasible ILP applies only to actual
mathematical infeasibility; the manuscript's `LPInfeasible` outcome is that
exact abstraction. This outcome is distinct from the constructor's exhaustive
no-useful-work outcome (§10.5) and from other solver or numerical failures. No
certificate checker or additional solve is added. Like every non-success
category, it never reaches extraction.

The required admission flow is:

```text
raw SciPy result
    ↓
D-11 normalization
    ↓
optimal candidate OR non-success
    ↓ only optimal candidate
independent relaxed-solution validation
    ↓
validated optimal relaxed solution
    ↓
integer extraction
```

The reference adapter MUST request HiGHS dual simplex (`highs-ds`) with
presolve off and omit project-level `time_limit` and `maxiter`. It MUST NOT
configure crossover or undocumented thread/parallel/random-seed controls.
Other tuning stays at documented defaults of the pinned SciPy version; its
exact selection remains D-11 work.

*(amended 2026-12-08; user decision, planning-time changes)* The adapter calls
the HiGHS library bundled with the pinned SciPy (1.15.3) directly through
SciPy's binding (`scipy.optimize._highspy`), with the constraint matrix built
in sparse column form, instead of calling `scipy.optimize.linprog` with a
dense matrix. It MUST return what `linprog(method="highs-ds", options=...)`
returns for the same LP and options: the same HiGHS options, a fresh HiGHS
instance per solve, SciPy's status codes and messages, and SciPy's final
feasibility check of the returned vector. The status table above therefore
applies unchanged. A CPU test compares the two calls on fixture problems
(status, success, message, iterations, objective, and the exact primal
vector); because the binding is private to SciPy, a SciPy version change MUST
rerun it. Presolve is off because on these LPs it costs more than the simplex
solve. Turning it off can select a different optimal vertex when the LP has
ties. *Formerly:* `linprog` with `options={"presolve": True}`.

*(amended 2026-12-08; user decision)* The adapter solves the explicit-$H$ form
of §7.3 and passes `dual_feasibility_tolerance=1e-9` (HiGHS default `1e-7`).
The oldest-first reward differences are about $4\times10^{-6}$ per token; with
the default tolerance the explicit-$H$ LP stopped up to about $2\times10^{-6}$
short of the optimum on 40 of 2,788 replayed problems and took hundreds of
extra iterations at 1,000+ requests. With `1e-9`, every replayed LP objective
matched the earlier adapter. The adapter removes the $H$ entry from the
returned vector, so later stages see the $4n$ (plus completion) layout.

The only admission path is `status 0 → independent validation → deterministic
extraction → integer-plan validation`. D-13 is PARTIAL: finite limits and method/basis/performance controls remain
OPEN (D-15 and D-17 govern numerical validation and live non-success response).
No extreme-point or fractional-count guarantee is required or available; the
amended LP admits arbitrarily many fractional requests (§7.3).

### 9.4 Integer action plan

A successful extraction returns, for every request ID in ascending `order_key`:

- integer prefill token count $\hat x_i$;
- binary decode decision $\hat y_i$;
- binary preemption decision $\hat z_i$;
- canonical prefill indicator $\hat I_i^P$.

The plan MUST also expose *(amended 2026-10-12)*:

- the declared victim order (victim rank, then identity) and execution order
  (prefills, zero-demand decodes, then one-block decodes; service rank, then
  identity, within each group) as lists separate from the per-request records;
- final local totals: token use, action count, resident count after the plan,
  $\hat H$, and total decode demand;
- the numerical policy used;
- the source problem/snapshot identifier;
- success or an explicit outcome (§10.5).

The former residual-capacity, dominant/safety-preemption, and
indicator-fractional-count fields are retired with that extraction. A
fractional count MAY still be reported as an observation (§10.8).

### 9.5 Validators

Phase D requires distinct validators for:

1. problem-input validity;
2. relaxed-solution domains and constraints;
3. extracted integer-plan domains and constraints.

Validators MUST return structured success/failure information. Assertions MAY supplement invariant checks in tests, but correctness MUST NOT rely only on assertions that can be disabled.

The relaxed-solution validator MUST preserve the raw primal vector for
diagnostics and expose only its separately normalized, validated vector to
extraction (amended 2026-10-12: the former D-14 classification handoff is
retired).

*Amended 2026-12-21 (user decision, D-39):* a problem built by the state mapper
is validated with the per-request field checks off. The mapper builds every
request record from captured values and coefficients it has already checked
(§12.3), so the problem-input validator keeps only the problem-level checks
(capacities, counts, unique IDs and order keys, resident count, the legal
preemption set), the rank checks, and the completion-bonus checks. Every other
`LPProblem` is validated in full. Later stages reuse the mapper's result for the
same immutable object.

*Amended 2026-12-21 (user decision, D-15):* the relaxed-solution validator
accepts through a vectorized path. It applies the same projection and
recomputes the same residuals from the problem's own values, not from the LP
matrix, for the raw and normalized vectors. Each sum uses `math.fsum` over the
same terms, so the accepted result is bit-identical. Any vector the
vectorized path does not accept, and every problem with completion indicators,
goes through the one-variable-at-a-time reference path, which reports the exact
failure.

### 9.6 Purity requirements

With identical ordered LP data, `highs-ds`, the configured presolve setting
(off; §9.3), no project-imposed solver limits, identical numerical and extraction policies, and
the same pinned software environment, Phase D expects stable solver status and
objective behavior. Deterministic problem construction and post-solver
processing MUST produce the same result when given the same relaxed solution.
The solver contract does not promise bitwise or cross-platform determinism, or
identical primal-vector selection among multiple optima across different
solver versions, builds, or platforms.

Phase D MUST NOT read clocks, global scheduler state, mutable queues, block
managers, or randomness unless a future design explicitly introduces and
records such inputs.

Phase names and numbers are project-management labels only. They MUST NOT
appear in Python filenames, package or module names, identifiers, comments,
docstrings, printed output, diagnostics, result stages, categories, or failure
messages. Python implementation surfaces use responsibility-based terminology.

## 10. Whole-action extraction

*(amended 2026-10-12)* This section replaces the former
indicator classification, integral/fractional partition, residual locking,
dominant preemption, safety repair, positive-support-only packing, and
fractional-count requirements. It specifies the committed `alg:lp_rounding` and
`alg:lp_extraction` of `subsec:lp_relaxation`, approved as P04/R15 with
P05/R16. There is one extraction path; no integral-LP fast path is used. The
current `extract_integer_plan` at `69e2180` implements the superseded method.

### 10.1 Inputs and ordering

Extraction receives only the D-15-validated relaxed vector and the immutable
problem. Execution candidates are all requests in
$\mathcal P_t\cup\mathcal D_t$, including those with zero LP support, ordered by
descending $e_i=\tilde I_i^P+\tilde y_i$, then ascending $\pi_i^E$, then
identity (`order_key`). Victim candidates are all of $\mathcal Z_t$, including
residents whose LP actions are integral and idle and residents with
$\tilde z_i=0$, ordered by descending $\tilde z_i$, then ascending $\pi_i^Z$,
then identity. Validated finite LP values are compared numerically and exactly,
without a tolerance-based comparator; ranks and identity break remaining ties.
Each list is sorted once per decision.

Processing is deterministic for fixed validated LP values. This does not imply
identical solver solutions across solvers, versions, builds, or platforms, or
among multiple LP optima. LP values are primary, so ranks do not guarantee
running-tail eviction or any reference policy's service order.

### 10.2 Trials and legality checks

Start with an empty local plan and no accepted victims; the empty plan is not a
schedule. Scan the execution candidates once. Skip a candidate that is already
an accepted victim, or when fewer than one token or one action slot remains.
Otherwise propose one whole action: a decode (one token) or a prefill chunk

$$
\hat x_i=\min\{U_i,\ B_{\mathrm{rem}},\ \max(1,\lfloor\tilde x_i\rceil)\},
$$

where $B_{\mathrm{rem}}$ is the token budget remaining in the local plan and
$\lfloor\tilde x_i\rceil=\lceil\tilde x_i\rceil$ if
$\lceil\tilde x_i\rceil-\tilde x_i\le\varepsilon_{\mathrm{int}}$ and
$\lfloor\tilde x_i\rfloor$ otherwise *(amended 2026-12-08, user decision;
formerly $\lfloor\tilde x_i\rfloor$)*. A solver value such as
$97.99999999999999$ therefore gives 98 tokens, not 97. If the
trial plan is not legal, add legal victims tentatively in victim order,
excluding the candidate, accepted executions, and accepted victims, until the
trial is legal or the list is exhausted. A victim with $c_i^Z=0$ is not
skipped. A failed trial is discarded completely: accepted actions and victims
are unchanged and the scan continues. No other victim subset is searched.

With exact integer arithmetic and
$\hat H=F+\sum_{i\in\mathcal R_t}c_i^Z\hat z_i-\sum_ia_i^P\hat I_i^P$, a plan is
legal when:

- token use is at most $B_{\max}$ and execution count is at most $S_{\max}$;
- $|\mathcal R_t|-\sum_{i\in\mathcal R_t}\hat z_i+\sum_{i\in\mathcal Q_t}\hat I_i^P\le N_{\max}$;
- $\hat H\ge\sum_ic_i^D\hat y_i$; $\hat H\ge h$ if any admission is selected;
  and $\hat H\ge1$ if any decode is selected;
- every action is eligible, no request both executes and is preempted, and each
  selected chunk is an integer in $[1,U_i]$, with $\hat x_i=0$ otherwise.

These are the integer forms of §7.1 except useful execution, which is required
of the completed plan rather than of each trial.

### 10.3 Acceptance and chunk extension

- Accept the first legal trial and its victims regardless of utility.
  *Accepted limitation (user decision 2026-10-12, recorded under R15):* this can
  accept negative utility even when another legal useful plan has nonnegative
  utility. The two-pass alternative is not adopted.
- After useful execution exists, accept a trial that introduces new victims
  only when its reward minus its new penalties is strictly positive. Accept a
  trial without new victims when its gain is nonnegative, which always holds
  for nonnegative coefficients. Reward is $\alpha_i$ for a decode or
  $\beta_i\hat x_i$ for the trial chunk; new penalties are $\sum\gamma_k$ over
  the trial's new victims.
- Never remove accepted execution or accepted victims.

After the scan, extend selected prefill chunks with the remaining tokens in
ascending service rank, then identity, up to $U_i$, without adding requests or
victims. Extension changes only token use. Return the plan only after complete
independent integer-plan validation (§11.3), including useful execution. If no
trial is accepted, return the no-useful-work outcome (§10.5).

### 10.4 Numerical handling

Resource counts and legality use exact integers. The chunk rule floors the
validated $\tilde x_i$, except that a value at most $\varepsilon_{\mathrm{int}}$
below the next whole number is rounded up (§10.2; amended 2026-12-08). For an optional addition with new victims, compute
reward $r$ and new penalties $p$ with stable summation and accept only if

$$
r-p>\tau,
\qquad
\tau=\texttt{objective\_abs\_tol}
+\texttt{objective\_rel\_tol}\cdot\max(|r|,|p|),
$$

using the existing objective tolerances ($10^{-9}$ each in the current
numerical policy). This conservative guard may decline tiny positive gains. It
does not apply to the first accepted action or to additions without new
victims. Nonfinite arithmetic is a numerical failure, never a profitable
action. No tolerance value is retuned and no new policy coefficient or
numerical knob is introduced. Indicator classification with
$\varepsilon_{\mathrm{int}}$ has no role in extraction (D-14).

### 10.5 Outcomes

- *Solver-reported LP infeasibility* (§9.3): no extraction.
- *No legal useful integer work:* every eligible first-action trial failed even
  with all other legal victims. Under the assumptions of §10.6 this exhaustively
  establishes that no legal useful integer plan exists, although the LP may be
  feasible.
- *Solver or numerical failure*, including failed relaxed-solution validation
  and nonfinite extraction arithmetic.
- *Implementation or validation failure:* the final plan fails §11. This proves
  no impossibility.

None counts as useful execution; each is a pre-mutation failure under D-17.

### 10.6 Analytical guarantees, assumptions, and limitations

The committed manuscript arguments assume exact arithmetic, validated inputs,
fixed additive charges (full-context admission independent of chunk size),
positive $B_{\max}$, $S_{\max}$, and $N_{\max}$, preemptions that are legal
together in any subset, a coherent synchronous non-sharing snapshot,
$c_i^D\in\{0,1\}$, and no constraints beyond §7.1 (no joint-action, retention,
or victim-count rules). Under these assumptions, every returned plan is legal
and contains useful execution, and the constructor returns useful work whenever
a legal useful integer plan exists. These are mathematical arguments, not
executed evidence; F01 closes only after implementation and the checks of
§15.7. Retention rules, victim limits, group quotas, shared caches, or
action-dependent allocation would invalidate the arguments and require
revision.

Accepted limitations: avoidable negative utility on first acceptance (§10.3);
no utility approximation guarantee (the manuscript gives a family whose ratio
tends to zero); no minimal-victim or victim-count bound, so mass preemption is
possible (discussion P04 review); each candidate is tried once; no restart,
starvation, completion, or policy-recovery guarantee; and no
solver-independent tie outcome.

### 10.7 Complexity

Assume incrementally maintained local totals and constant-time trial checks;
the manuscript's vector notation does not require copying or rescanning all
requests. With $u=|U_t|$, $n$ execution candidates, and $r=|\mathcal Z_t|$,
initialization takes $O(u)$, sorting $O(n\log n+r\log r)$, and the scan
$O(n(r+1))$. Extension, final ordering, and final validation take
$O(u+n\log n+r\log r)$. Construction plus final validation therefore takes
$O(u+nr+n\log n+r\log r)$. This excludes LP construction, the solve, and
relaxed-solution validation; explicit watermark rows can make the constraint
matrix quadratic in size (§7.3). No measured speed is claimed.

### 10.8 Observability

Record the extraction outcome, numerical policy, candidate and victim counts,
accepted actions and victims in declared order, the number of declined optional
trials, final local totals, and, for exhaustive failure, data identifying the
exhausted candidate set. The number of requests with fractional LP indicators
MAY be reported as a descriptive observation; any value is valid and carries no
structural or quality meaning.

## 11. Numerical and feasibility invariants

### 11.1 Input invariants

Before construction, IDs are unique; capacities, block counts, and utilities are
finite and in declared units; $P_i^{\mathrm{rem}}\ge0$;
$C_{\max}>0$ with $U_i=\min(P_i^{\mathrm{rem}},C_{\max})$; unavailable actions
have zero upper bounds; $c_i^Z$ is zero or absent outside $\mathcal Z_t$; and
every required OPEN policy is explicit. LPServe-derived counts cannot be
negative; the numerical policy defines other admissible lower bounds.
*(amended 2026-10-12)* Also: utility coefficients are finite and nonnegative; $c_i^D\in\{0,1\}$
for decode-eligible residents; $h\ge0$ and $N_{\max}>0$ are integers;
$\mathcal R_t$ and $\mathcal Q_t$ partition $U_t$ consistently with ownership
and allocation, with $|\mathcal R_t|\le N_{\max}$; and every required rank is
present and finite. At `69e2180` utilities are checked only for finiteness.
*(amended 2026-12-21, D-39)* For a mapper-built problem the per-request
invariants above (except ranks and completion bonuses) are established by
the mapper's construction and its own capture and coefficient checks, not
rechecked by the problem-input validator; the mapper tests check every mapped
problem against the full validator.

### 11.2 Relaxed-solution invariants

The project-owned feasibility tolerance is absolute,

$$
\varepsilon_{\mathrm{feas}}=10^{-7},
$$

in declared LP units, with no relative component and separate from
$\varepsilon_{\mathrm{int}}$. Accept $a^Tv\le b$ only when
$a^Tv-b\le\varepsilon_{\mathrm{feas}}$, and equality/fixed constraints only
when $|a^Tv-b|\le\varepsilon_{\mathrm{feas}}$.

For every D-12-admissible candidate, validate vector length, deterministic
ordering, request association, and finiteness while preserving the raw vector.
Independently recompute all bound, fixed-variable, global, and request-local
residuals from the project-owned problem; reject raw or normalized residuals
above tolerance. Solver residuals are diagnostic only. Checks include domains,
$z_i=0$ outside $\mathcal Z_t$, every shared row of §7.1 (token volume, action
width, actual memory, decode prerequisite, each watermark row, resident
capacity, and useful execution), eligibility, linkage, and mutual exclusion
(amended 2026-10-12). $H$ is evaluated once and reused for the watermark rows.
Only the normalized validated vector reaches extraction.

Projection is limited to explicit single-variable bounds within tolerance:
$x_i$ or an indicator in $[-\varepsilon_{\mathrm{feas}},0)$ becomes `0.0`;
an indicator in $(1,1+\varepsilon_{\mathrm{feas}}]$ becomes `1.0`; and a
fixed-zero variable within tolerance becomes `0.0`. Valid in-domain
near-endpoint values are not projected. Recompute every residual after
projection; post-projection revalidation is mandatory.

D-15 MUST NOT clamp interior fractional values or residuals, alter $x_i$ for a
near-endpoint $I_i^P$, repair coupled, global, or other multi-variable
constraints, causality, or mutual exclusion, or otherwise convert a materially
infeasible vector into another point.

*(removed 2026-10-12)* The former prospective-locking compatibility check is
retired with indicator locking. The remaining D-15 rules above are unchanged.

A SciPy status-0 candidate MUST include a finite reported objective. Recompute
it in SciPy minimization convention, reject a material mismatch as malformed,
and derive the project maximization value explicitly. Use a documented
scale-aware allowance distinct from both tolerances; recompute and record the
normalized objective after projection. The two tolerances MUST NOT be conflated.

### 11.3 Integer-plan algebraic invariants

Every successful plan MUST satisfy exactly *(amended 2026-10-12)*, with
$\hat H=F+\sum_{i\in\mathcal R_t}c_i^Z\hat z_i-\sum_ia_i^P\hat I_i^P$:

$$
\sum_i(\hat x_i+\hat y_i)\le B_{\max},
\qquad
\sum_i(\hat I_i^P+\hat y_i)\le S_{\max},
$$

$$
\hat H\ge\sum_ic_i^D\hat y_i,
\qquad
\hat H\ge1\ \text{if}\ \textstyle\sum_i\hat y_i>0,
\qquad
\hat H\ge h\ \text{if}\ \textstyle\sum_{i\in\mathcal Q_t}\hat I_i^P>0,
$$

$$
|\mathcal R_t|-\sum_{i\in\mathcal R_t}\hat z_i+\sum_{i\in\mathcal Q_t}\hat I_i^P\le N_{\max},
\qquad
\sum_i(\hat I_i^P+\hat y_i)\ge1,
$$

$$
\hat I_i^P=\mathbf1\{\hat x_i>0\},
\qquad
\hat I_i^P+\hat y_i+\hat z_i\le1
\qquad\forall i,
$$

and every selected action is eligible. All hatted variables must have their
integer domains. Integer plans are not accepted with numerical slack outside
their domains. The second line is the integer form of actual memory, the decode
prerequisite, and the watermark rows.

### 11.4 Semantic and output invariants

| Area | Required checks |
|---|---|
| Per-request action | Prefill is eligible with $1\le\hat x_i\le\min(P_i^{\mathrm{rem}},C_{\max})$; decode is eligible and exactly one token; preemption is in $\mathcal Z_t$; no request is both scheduled and preempted. |
| Memory and plan | Charge full unallocated-prefill cost and zero resident-prefill cost only after verified allocation; preserve accepted actions, chunks, and victims exactly through validation and execution (amended); emit one decision record per input request. |
| `SchedulerOutputs` | Scheduled, preempted, and ignored IDs are known, owned, unique, and pairwise disjoint; prefill chunks are positive/bounded, decode chunks are zero, and no chunk is negative. |
| Derived output | Token/action counts and populated counters match the validated plan; metadata order meets the execution/replay contract. |

## 12. Read-only Phase E state mapping

[Read the state mapping contract](design/state_mapping.md#12-read-only-phase-e-state-mapping)

- <a name="121-phase-boundary"></a>[12.1 Phase boundary](design/state_mapping.md#121-phase-boundary)
- <a name="122-snapshot-consistency"></a>[12.2 Snapshot consistency](design/state_mapping.md#122-snapshot-consistency)
- <a name="123-complete-mathematical-to-lpserve-mapping"></a>[12.3 Complete mathematical-to-LPServe mapping](design/state_mapping.md#123-complete-mathematical-to-lpserve-mapping)
- <a name="124-ownership-contract"></a>[12.4 Ownership contract](design/state_mapping.md#124-ownership-contract)
- <a name="125-capacity-construction"></a>[12.5 Capacity construction](design/state_mapping.md#125-capacity-construction)
- <a name="126-state-stability-and-precommit-validation"></a>[12.6 State stability and precommit validation](design/state_mapping.md#126-state-stability-and-precommit-validation)

## 13. Validated Phase F action execution

[Read the native execution contract](design/execution_and_failures.md#13-validated-phase-f-action-execution)

## 14. Failure contracts

[Read the failure contracts](design/execution_and_failures.md#14-failure-contracts)

- <a name="141-layer-local-behavior-that-is-resolved"></a>[14.1 Layer-local behavior that is resolved](design/execution_and_failures.md#141-layer-local-behavior-that-is-resolved)
- <a name="142-top-level-pre-mutation-failure-policy"></a>[14.2 Top-level pre-mutation failure policy](design/execution_and_failures.md#142-top-level-pre-mutation-failure-policy)
- <a name="143-precommit-physical-failure"></a>[14.3 Precommit physical failure](design/execution_and_failures.md#143-precommit-physical-failure)
- <a name="144-failure-after-mutation-begins"></a>[14.4 Failure after mutation begins](design/execution_and_failures.md#144-failure-after-mutation-begins)
- <a name="145-observability"></a>[14.5 Observability](design/execution_and_failures.md#145-observability)

## 15. Testing and phase acceptance requirements

No GPU experiment substitutes for mathematical or state-transition tests. Each phase must satisfy its own gate before the next mutation boundary is enabled.

*(amended 2026-10-12)* §§15.1–15.6 record the earlier milestone gates and their
test traceability at their revisions. The corrected framework additionally
requires §15.7. Earlier checks of superseded behavior (for example,
`order_key`-only extraction order, deterministic ties under the old
extraction, or prompt-first order without demand groups) are historical and
yield to §15.7 where they conflict.

### 15.1 Phase D problem and solver tests

Phase D needs focused synthetic evidence for the supported MVP path, not an
exhaustive matrix of solver or inherited-framework edge cases. The minimum set
is:

1. a hard-coded `main()` smoke case that builds, solves, extracts, and prints
   one plan, proving the module can run independently of LPServe and a GPU;
2. one feasible mixed case containing prefill, decode, preemption, capacity
   limits, and an ordering tie, proving the intended end-to-end mathematical
   path and deterministic extraction;
3. one case with a fractional prefill decision, proving $x_i$ is continuous in
   the relaxation and that extraction returns a feasible integer plan; and
4. one infeasible or unusable solver-result case, proving the layer returns a
   visible failure rather than fabricating a schedule or falling back silently.

The implementation must still honor the Phase D contracts in §§9--11: explicit
SciPy/HiGHS configuration (D-11--D-13), input/result validation, optimal-only
admission (D-12), the selected numerical tolerances (D-14--D-15), and the
canonical order key (D-16). Add a direct focused regression only when a
currently supported behavior breaks. Broader numerical-boundary, degeneracy,
diagnostic, and exhaustive model-constraint matrices are deferred until they
block the MVP or a later phase needs them.

### 15.2 Extraction tests

The mixed and fractional cases in §15.1 are the initial extraction checks. They
must show that extraction uses the documented canonical order, respects the
supplied capacities and legal preemption set, and validates the returned
integer plan. A small `main()` is a smoke check only; it does not replace these
two behavior checks.

Do not add separate tests for every tie, numerical boundary, packing variant,
or unsupported preemption edge case at this stage. Add one focused regression
when a supported extraction behavior fails; otherwise defer that expansion
until it blocks the MVP or is needed by a later phase.

### 15.3 Phase E mapping tests

When Phase E begins, use one real or faithful LPServe `Sequence` and
block-manager case to prove that the supported request data and capacity inputs
produce a coherent Phase D snapshot without mutating LPServe state. The case
must make its request-ID normalization, `order_key`, prefill/decode eligibility,
and block-charge inputs visible.

Defer exhaustive status/ownership variants, duplicate-conflict handling,
alternative decode-charge policies, stale-snapshot cases, and inherited
preemption edge cases until they block the supported MVP path or Phase F needs
them. Phase E remains read-only regardless of the size of its initial test set.

### 15.4 Phase F execution tests

The live scheduler integration check MUST verify the supported D-19 path:
mapping through execution occurs synchronously in one scheduler decision call,
with one pipeline stage and zero running batches before execution mutation.
A separate old-versus-current snapshot comparison is not required.

Before GPU validation, use one focused synthetic scheduler-state case to prove
the smallest supported native execution path: a validated plan admits and
executes work, emits scheduled/control entries matching the validated plan,
respects the resident limit, and reports action/token counts derived from the
emitted entries. In that same case, verify complete before-and-after queue
membership and allocation, no request loss or duplication, expected free-block
changes, and unchanged unrelated requests included in the fixture. These are
test assertions, not a production post-execution state-auditing subsystem.
Use one physically infeasible plan to prove rejection occurs visibly
before scheduler or block-manager mutation, raises the D-17 top-level scheduler
exception, and produces no `SchedulerOutputs`.

Use one direct-mapper future-only case to prove an empty arrived universe
returns a `MappingFailure` without constructing an `LPProblem`, calling
validation, or mutating state. The live future-only empty-output case, which
proves the scheduler returns an empty `SchedulerOutputs` without invoking
mapping, solving, extraction, or execution, belongs to the integration tests of
the live `LPScheduler` and is not part of this mapper test. That integration
test MUST also prove that waiting/running ownership, sequence status and
progress, block state, and `num_running_batches` are unchanged while the
inherited `_iteration_id` advances once and supplies the returned output ID.
Use one arrived unfinished case
with a validated all-zero plan to prove it is rejected as `no_progress` before
mutation. Use one focused control-only case to prove a preempt-only plan reaches
the same progress gate. A larger empty-plan matrix is not required. Use one
focused synthetic post-mutation failure, induced by a test double after the
first native state change and without adding a production fault-injection
mechanism, to prove the exception propagates, no later planned action or
`SchedulerOutputs` is produced, and the mutated fixture is discarded rather
than reused. This test does not require or imply rollback.

Live scheduler integration traceability: `tests/test_lp_scheduler.py` covers
registration and explicit configuration, multi-stage rejection, empty and
future-only idle, the real synchronous pipeline with real native replay
(admission → partial prefill → prompt completion → decode at gap 0 and 1 →
finish/free with matching central/worker block tables), a mixed prompt-first
decision with an unselected resident, real mapping, mathematical, physical
(resident capacity), and `no_progress` failures raised as `LPSchedulingError`,
the unsupported-entry guard, and a post-mutation failure that propagates.

Native preemption traceability (2026-10-10):
`tests/test_lpserve_plan_execution.py` covers recovery before the admission
it enables, multiple victims in ascending call/control order with reversed
waiting-front order, zero-mutation rejection of a later victim, of malformed
recovery, and of an admission that fails after full recovery, control-only
`no_progress` with no `_preempt` call, and an exception after a native
preemption. `tests/test_lp_scheduler.py`
(`LivePreemptionTest.test_solver_selected_preemption_is_recomputed_to_completion`)
covers the solver-selected live case through central/worker replay,
recomputation, completion, and idle.
`LiveDecodePreemptionTest.test_decode_preemption_recomputes_expanded_context_to_completion`
covers the same path for a victim with one generated token, including the
expanded prompt, cumulative token history, and per-epoch output lists. The
real-weight GPU comparison is
`scripts/check_lp_scheduler_decode_preemption_reference_gpu.py`, with CPU
tests in `tests/test_check_lp_scheduler_decode_preemption_reference_gpu.py`.

Add direct focused regressions only when a currently supported action breaks.
Preemption, mixed batches, decode marginal-block variants, worker
block-table equality, and ownership corner cases are not mandatory initial
coverage. Known inherited framework limitations remain documented and deferred
unless they block the supported MVP path; this section does not require their
repair before a basic implementation runs.

### 15.5 Integrated validation sequence

After the applicable focused Phase D--F checks pass:

1. run syntax, import, and static checks;
2. run the focused mathematical, mapping, and executor checks for the supported
   path;
3. run one tiny single-stage GPU smoke test with the smallest supported action
   set; and
4. inspect the resulting LP inputs, extracted decisions, queue transitions, and
   block deltas.

Native preemption exercises, tiny same-framework comparisons, additional
action combinations, and broader timing or performance experiments are useful
follow-up work once the basic path runs; they are not prerequisites for the
initial MVP. Retain correctness evidence before treating any broader experiment
as informative.

Aggregate throughput or latency cannot establish scheduler correctness.

### 15.6 Acceptance evidence

Each phase handoff must record:

- a reference to provenance-bearing run evidence (machine-generated records
  of the tested revision, working-tree state, and file hashes);
- environment and dependency changes;
- tests run and their observed output;
- behaviors actually verified;
- unresolved failures and skipped tests;
- newly selected research policies;
- next permitted phase.

The absence of a failure in a GPU run is not evidence that an unexercised invariant holds.

### 15.7 Corrected-framework CPU milestone checks

*(added 2026-10-12 from P10 step 9; status refreshed 2026-11-01.)* These
remain the required checks. The corrected CPU handoff linked in §2.1 records
executed coverage and limitations at its tested revision. This checklist is
a requirement, not independent evidence or validation of later changes.

- *Pure mathematical:* each amended row; $h=0$ and $h>0$; multiple admissions
  sharing one watermark; omitted residents; zero free blocks with a zero-demand
  decode; mixed decode demand; necessary negative-utility first work;
  zero-LP-support execution and integral-idle victims; no legal useful plan;
  the zero- and positive-coefficient mass-preemption examples; and
  strict-improvement values on both sides of $\tau$. Do not require a
  particular optimizer tie solution unless the fixture supplies the relaxed
  vector.
- *Independent enumeration on bounded synthetic states, in test code only:*
  enumerate whole actions, chunks, and victims to decide whether a legal useful
  plan exists; compare with the constructor; independently validate every
  returned plan; include LP-feasible but integer-infeasible cases and the
  many-fractional watermark construction. This is test evidence, not a runtime
  exact-ILP fallback or a proof.
- *Fixture domains:* label each fixture as either an abstract formulation
  fixture or an admission-validated runtime fixture. The manuscript's
  $F=3$, $h=2$ LP-feasible but integer-infeasible example lies outside the
  admission-validated domain: its pool of three blocks fails
  $A_i+h\le T$. It may test the abstract formulation and the constructor, but
  MUST NOT be presented as a validated runtime no-useful-work example. These
  checks do not require constructing a validated runtime state that is
  LP-feasible yet integer-infeasible; whether one exists is not established.
- *Coefficients and ranks:* state-dependent coefficients and ranks change
  between decisions as state changes and stay fixed within a decision
  through execution; explicit uniform inputs are preserved; negative or
  nonfinite coefficients are rejected; and coefficient and rank
  construction mutates no live state and makes no second capture.
- *Mapper and allocation:* full-context rounding at block boundaries; zero
  resident-prefill charge; decode gaps of zero and one, and unsupported gaps;
  exact recovery; watermark and resident limits; malformed allocation state;
  ranks, including omitted residents and arrived work behind a future head;
  and no mutation during snapshot and policy-input construction.
- *Executor and queues:* prefills followed by both decode groups; one free
  block, where A consumes it and B needs none; identical central and metadata
  order; multiple victim reinsertion; retained omitted residents; readmission
  to the running tail; and a future head followed by arrived work.
- *Admission, failure, and integration:* length and pool equality boundaries;
  a request that fits the whole pool but not current free memory; no
  registration on initial rejection; a recomputation-expanded invalid context;
  the defensive `no_progress` guard; induced pre-mutation failures with zero
  execution mutation; post-mutation stop behavior; rejection of obsolete
  configuration arguments; and the existing admission, partial-prefill, decode,
  mixed, recomputation, and `EngineArgs` paths.

Record the tested revision or exact diff and hashes, environment, commands, and
observed results, including failed, skipped, and unexecuted checks. Classify an
inherited failure and explain its effect rather than relabeling it a pass. A
GPU regression requires separate authorization after these CPU checks pass;
recovery and performance experiments remain deferred under Q11 (research
context §21).

## 16. Known inherited framework limitations in MVP compatibility mode

### 16.1 Recomputation generation-limit semantics

`reset_for_recompute()` moves existing generated token IDs into the prompt context and clears `output_token_ids`. The current length cap uses the cleared list rather than the cumulative output-token count. A preempted request can therefore generate beyond its requested `max_tokens` across restarts.

The model's causal token context is preserved, but user-visible generation semantics are not. The MVP inherits this behavior when it uses native recomputation preemption; it does not repair it or claim corrected generation semantics.

### 16.2 Recomputation `RequestOutput` semantics

After recomputation, the audited `RequestOutput` can pair:

- the original prompt string with expanded prompt token IDs; and
- cumulative output text with only post-restart output token IDs.

The MVP inherits this behavior when it uses native recomputation preemption. It does not repair the external contract or use affected results to claim corrected output semantics.

### 16.3 Control-only scheduler outputs

A preempt-only or ignore-only output has no scheduled metadata. The single-stage engine drops such an output before replay, while the pipeline path can enqueue control state and then wait for model output from a batch never sent to workers.

The former formulation could legitimately produce a preempt-only plan; the
amended formulation requires useful execution, so such a plan now indicates an
error (amended 2026-10-12). In MVP compatibility mode,
the executor does not repair this inherited behavior or force an unrelated
scheduled action merely to avoid it. It rejects any control-only plan during
precommit validation with zero mutation. Supporting control-only execution
later requires an explicit engine/replay repair and focused tests.

### 16.4 Mixed-batch and sampler association

The model runner physically packs prompts before decodes, whereas existing scheduler metadata may be decode-first or interleaved. Sampling-type grouping can also select incorrect tensor rows, and completion uses positional `zip` without checking result IDs or lengths.

The LP executor preserves its selected replay order but does not repair the
underlying framework behavior. Affected cases are documented limitations and do
not establish corrected sampler semantics.

### 16.5 Non-transactional mutation

Scheduler queues and central blocks mutate before forward execution, workers
replay later, and no cross-layer rollback exists. Prevalidation remains part
of the selected path, but the MVP adds no rollback or recovery. Under D-20, an
exception after mutation begins terminates the run and the affected engine
state is not reused. The MVP must not claim atomic commit or recoverable
failure.

### 16.6 Pipeline-parallel support — deferred from the initial MVP

**Approved future amendment (2026-10-18):** [§19](design/future_parallelism.md#19-approved-future-tp-and-pp-extension) selects the extension
contract and supersedes the former unresolved design requirements below
for that future scope. In particular, it inherits native in-flight
preemption rather than requiring a new proof of physical cache release.
The historical framework observations remain limitations, and current
single-stage code is not made pipeline-capable by this record.

Pipeline execution permits multiple microbatches in flight. The audited framework anticipates preemption of a request while an older batch is executing, but exposes no safe physical-release predicate, per-batch KV version, or exact completion association sufficient for this design.

Existing schedulers rely on the running-batch counter, lifecycle status, replay
order, and skipping some outputs for requests that have since returned to
`WAITING`; they do not provide scheduler-state locking, block reservations, or
versioned completion association. Their pipeline path also has the documented
control-only-output failure. This is best-effort inherited behavior, not a
verified concurrency contract.

The LP scheduler adds a multi-field snapshot and a solve interval during which
pipeline completion could change ownership, progress, or blocks. The former
formulation could also legitimately produce a preempt-only plan (historical
rationale; the amended formulation requires useful execution, but the inherited
control-only defect of §16.3 remains). The approved replacement contract in §19 requires coherent capture and
commit, explicit native readiness and victim sets, inherited dispatch and
completion association, continued rejection/reporting of unsupported
control-only outputs, and focused replay tests. It does not require a new
cache-version or physical-release subsystem.

The existing single-stage specification and code do not enable pipeline-parallel LP execution. The questions formerly deferred here, now addressed by §19, were:

- which in-flight requests belong to $\mathcal Z_t$;
- which actions must be frozen across outstanding batches;
- when freed blocks are safe to reuse;
- how a plan is associated with a later completion callback;
- how failure affects `num_running_batches` and worker queues.

Earlier correctness evidence is limited to its recorded single-stage scope.
§19 is the approved design amendment; its implementation, mathematical
alignment, and new architecture/GPU checks remain prerequisites to a
parallelism support claim. Changing only `num_pipeline_stages` is insufficient.

### 16.7 Incremental text conversion can include the prompt's final token

**Confirmed inherited defect (2026-10-06).** When the first generated token
is skipped as a special token, `detokenize_incrementally` can treat the
prompt's final token as newly generated text. For the raw prompt
"Explain why plants need sunlight.", both the recorded LP run and the
single-request `VLLMScheduler` reference saved a leading period from the
prompt. CPU replay of `EngineSequenceManager._decode_seq`'s native text
conversion reproduced that period exactly. The generated token IDs did not
contain a period; native text and decoding only the generated IDs differed.

Evidence: [generation diagnostic handoff](../validation_output/lp_inference_generation_debug/20261006T072447Z/HANDOFF.md)
and its retained reference summary and trace. The diagnostic ran at
`c7ebebd` and was reviewed at `0557e30`; the affected tokenizer and
engine-sequence-manager code is unchanged from audit baseline `c3e0143`.
This later observation does not repin or rewrite the historical audit.

Under D-25, the restricted MVP inherits this defect without repairing it.
Saved native text MUST NOT be presented as proof of correct conversion of
the generated token IDs.

### 16.8 EOS-first generation on raw text: cause unverified

In the same evidence, TinyLlama/TinyLlama-1.1B-Chat-v1.0, with real weights,
greedy sampling, four requested output tokens, and no chat template,
generated `[2, 29871, 13, 29966]`. The first generated token, 2, is EOS
(the end-of-sequence signal). `ignore_eos=True` deliberately continued
execution after that signal. The reference reproduced the recorded LP
result for this one prompt; the conditional LP-alone run was not needed.

Why EOS was selected first is unknown. Missing chat formatting remains an
inspection-based hypothesis, not a tested cause. Reference agreement does
not prove correct generation or exclude a defect shared by both paths.
This observation is separate from the confirmed text-conversion defect in
§16.7 and is not classified as a proven LP-scheduler defect.

Deeper EOS diagnosis and text-conversion repair are deferred while the
restricted scheduler MVP proceeds. Revisit these limitations when useful
text answers are required or an unexplained LP/reference token mismatch
appears on a supported workload. This deferral establishes no claim about
generation quality and changes no mathematical, execution, or failure contract.

## 17. Decision register

| ID | Status and selected rule | Canonical requirements |
|---|---|---|
| D-08 | **RESOLVED for the single-stage MVP** — the LP scheduler inherits `BaseScheduler` directly. Inherited `waiting` exclusively owns unallocated unfinished requests; inherited `running` exclusively owns all allocated resident unfinished requests, including residents not selected for the next forward pass. Auxiliary structures are non-owning indexes only. Mapping occurs at the quiescent pre-mutation boundary with no batch in flight. This avoids SLAI-specific ownership and preserves base unfinished-request and completion behavior while making ownership and allocation cross-checkable. | §§4.1–4.4, 6.4, 12.2–12.5; focused test §15.3; D-24 and §19 govern the future extension |
| D-11 | **RESOLVED** — `scipy.optimize.linprog`/HiGHS behind a project-owned adapter; SciPy must become an explicit reproducible dependency before Phase D execution, and its exact version is not selected here. *Amended 2026-12-08 (user decision):* the adapter calls SciPy's bundled HiGHS directly with a sparse matrix and must return what `linprog` returns for the same LP and options (status mapping and final check included); SciPy is pinned at 1.15.3 in the requirements files. | §9.3; tests §15.1; diagnostics §14.5 |
| D-09 | **RESOLVED 2026-10-12 (R07)** — $c_i^D$ is the exact logical/physical gap in $\{0,1\}$; another gap is an unsupported-state mapping error. The free-block-before-decode gate is the decode prerequisite row, and zero-demand decodes execute before one-block decodes. *Formerly OPEN* between the exact gap and the conservative one-block charge (`conservative_one_block_v1`, retired for the corrected path). | §§7.1, 8.3, 12.3, 13; §15.7 |
| D-10 | **RESOLVED 2026-10-12 (R10, R12)** — the independent planning reserve $W_t$ is removed. Its intended protection is replaced by the admission-watermark rows $H\ge hI_i^P$ ($i\in\mathcal Q_t$), with $h$ read from the shared block manager and the rows omitted when $h=0$. No final-state reserve is imposed. *Formerly OPEN.* | §§5.3, 7.1, 8.1, 12.3; D-30 |
| D-12 | **RESOLVED** — optimal-only: only normalized SciPy `status == 0` may enter validation; only its validated candidate may extract. *Amended 2026-10-12 (R21):* status 2 is reported as solver-reported LP infeasibility, a distinct non-success outcome that retains diagnostics and is not an exact certificate. | §9.3, §11.2, §14.1, §15.1 |
| D-13 | **PARTIAL** — reference: `highs-ds`, presolve off (*amended 2026-12-08, user decision; formerly explicit `presolve=True`*), `dual_feasibility_tolerance=1e-9` on the explicit-$H$ LP (*amended 2026-12-08, user decision*), no project `time_limit`/`maxiter`, and no explicit crossover or undocumented thread/parallel/random-seed controls. Performance/control/basis remainder is **OPEN**. | §9.3; §10.8; §15.1–15.2 |
| D-14 | **SUPERSEDED for extraction 2026-10-12** — $\varepsilon_{\mathrm{int}}=10^{-6}$ remains the configured value but has no classification, locking, or decision role in the corrected path; any remaining use is diagnostic only. *Amended 2026-12-08 (user decision):* one decision role — the chunk rule rounds $\tilde x_i$ up when it is at most $\varepsilon_{\mathrm{int}}$ below the next whole number (§10.2); still no classification or locking role. No classification subsystem is added. *Formerly RESOLVED:* absolute $\varepsilon_{\mathrm{int}}$ for validated indicators only. | §§10.4, 10.8 |
| D-15 | **RESOLVED** — absolute $\varepsilon_{\mathrm{feas}}=10^{-7}$, independent validation, narrow projection, and revalidation only. *Amended 2026-10-12:* validation covers every amended row; the prospective-locking compatibility check is removed; tolerance and projection rules are unchanged. *Amended 2026-12-21 (user decision):* accepted vectors are checked by a vectorized path with bit-identical results; rejections use the reference path (§9.5). | §11.2; §15.1 |
| D-16 | **AMENDED 2026-10-12 (R06, R16)** — `order_key` remains the stable identity, canonical variable order, and final tie-break. Policy preference uses immutable per-decision service and victim ranks (smaller first): execution candidates by descending LP execution value, service rank, identity; victims by descending LP preemption value, victim rank, identity; emitted victims by victim rank, identity; execution groups by service rank, identity. Initial vLLM-oriented profile: service = current running order then arrived waiting order; victim = reverse running order. *Formerly:* ascending immutable lexicographic `order_key` with exact extraction ties. The current engine's unique non-negative integer `Sequence.seq_id` is its verified monotone admission identity; Phase E uses `order_key=(raw_seq_id,)` and the accepted decimal-string request ID. Unsupported live ID shapes fail mapping. Revisit this rule if ID generation changes or one scheduling universe spans independent generators. | §§9–10, 12.3; tests §§15.2–15.3 |
| D-17 | **RESOLVED for the MVP** — every mapping, solver, relaxed-validation, extraction, integer-plan-validation, or fresh-prevalidation failure detected before mutation is fail-stop. The layer returns its immutable structured failure without a plan; the live LP scheduler raises a dedicated exception carrying its immutable diagnostics, produces no `SchedulerOutputs`, and ends the run. It performs no automatic retry or re-planning, empty/all-zero substitution, alternate-policy fallback, patching, or execution. D-18 governs a valid empty plan; D-20 governs failures after mutation begins. Implemented by `LPSchedulingError` (§13, live scheduler integration). | §§13, 14.1–14.3; focused tests §15.4 |
| D-18 | **RESOLVED for the single-stage MVP** — ordinary future-only or completely empty scheduling is handled by the live `LPScheduler` before mapper invocation: when `running` is empty and `waiting` is empty or its head has `arrival_time > now`, the scheduler returns an ordinary empty `SchedulerOutputs` without mapping, LP construction, solving, extraction, precommit validation, or execution. This inherits the audited schedulers' waiting-order and future-request-validity assumptions and adds no separate validation subsystem. It also inherits `BaseScheduler.schedule()` bookkeeping: `_iteration_id` advances and supplies the output ID, while waiting/running ownership, sequence status and progress, block state, and `num_running_batches` remain unchanged. The mapper accepts only a nonempty arrived universe; an empty arrived universe reaching direct mapping is a `MappingFailure`. Future requests may still be filtered from a mixed nonempty snapshot. *Amended 2026-10-12 (R14):* idle is classified by the absence of any arrived unfinished request, not by the waiting head; useful execution is an LP row (D-26), and `no_progress` is a defensive guard. If the arrived universe is nonempty and a successfully validated plan contains no positive prefill or decode action, including an all-zero or preempt-only plan, precommit validation returns `no_progress` before execution mutation and the top-level scheduler applies D-17. No retry, forced action, alternate policy, or mathematical-layer change is added. | §§12.1, 13, 14.2, 15.4; D-20 covers failures after execution mutation |
| D-19 | **RESOLVED for the single-stage MVP; simplification approved 2026-10-04** — the same engine receives no overlapping state-changing public calls; mapping begins with one pipeline stage and zero running batches; and mapping through execution is synchronous within one scheduler decision call. This contract supplies state stability. The snapshot ID (the scheduler iteration number, §9.2) associates the problem and plan but is not a lock or proof of unchanged state. Phase F checks problem/plan identity and fully validates the complete plan against current state immediately before mutation, including combined native memory feasibility in execution order. It does not separately compare live fields with the earlier snapshot or rebuild the mapper for comparison. Identity mismatch or failed prevalidation is a zero-mutation precommit failure followed by the D-17 fail-stop response. The separate comparison's detection of unexpected contract-violating state changes is relinquished. No new lock, version, reservation, or layer-local retry subsystem is required. Pipeline mode and concurrent public calls remain unsupported. | §§12.2, 12.6, 13, 14.2–14.3; focused tests §§15.3–15.4; D-24 and §19 govern the future extension |
| D-20 | **RESOLVED for the single-stage MVP** — Phase F fully prevalidates before mutation and then uses native LPServe operations. Any exception after the first mutation propagates and terminates the run; potentially divergent scheduler, engine, sequence-manager, and worker state is not reused. The MVP adds no rollback, retry, alternate-policy fallback, partial output, recovery, or transaction mechanism. Known control-only output shapes, including preempt-only plans, are rejected before mutation under D-17 rather than sent through this destructive path. | §§13, 14.4, 16.3, 16.5; focused tests §15.4; D-24 and §19 govern the future extension |
| D-21 | **RESOLVED for the single-stage MVP (approved 2026-10-05)** — execute and emit all selected prefills first, then all selected decodes, each ascending by existing `order_key`; central native operations and emitted metadata share this order. Built as a separate ordered action list; the accepted plan, its selected actions, and chunk sizes are unchanged. Rationale: matches prompt-first physical input packing and gives a deterministic within-group order. Inherited mixed-batch/sampler limitations remain under §16.4 and D-25. *Extended 2026-10-10:* all selected victims are preempted before any scheduled action, ascending by `order_key`, and `preempted_seq_ids` uses that order; native front insertion leaves them in `waiting` in reverse call order (§13, native preemption execution). *Amended 2026-10-12 (R07, R16):* victims by victim rank, then identity; then prefills, zero-demand decodes, and one-block decodes, each by service rank, then identity; admissions appended in that order; retained residents keep their relative positions (§13, amended execution order). | §13; focused test `tests/test_lpserve_plan_execution.py` (`test_mixed_output_is_prompt_first_in_native_execution_order`) |
| D-26 | **RESOLVED 2026-10-12 (R01, R14)** — the LP includes $\sum_i(I_i^P+y_i)\ge1$ for every validated nonempty arrived universe; preemption alone does not count; a state without a legal useful integer plan is reported, not given an invented action. Admission validity does not guarantee completion. | §§7.1, 10, 14.2 |
| D-27 | **RESOLVED 2026-10-12 (R08)** — resident capacity is an LP row counting all retained residents, including omitted ones; the precommit resident check remains. | §§6.4, 7.1, 13 |
| D-28 | **RESOLVED 2026-10-12 (R15, R16, P10, user clarification under R15)** — one-pass LP-guided whole-action constructor without an integral fast path; first legal action accepted regardless of utility; strict improvement for later additions with new victims, guarded numerically by $\tau$ from the existing objective tolerances; the two-pass alternative is not adopted; limitations of §10.6 accepted. | §10; §15.7 |
| D-29 | **RESOLVED 2026-10-12 (R13)** — LP-only rejection of provably inadmissible new requests before engine, worker, scheduler, or metric registration; registered or recomputation-expanded violations keep pre-mutation fail-stop. | §§13, 14.1 |
| D-30 | **RESOLVED 2026-10-12 (P10 step 8)** — remove reserve and decode-policy configuration fields and their `lp_*` `EngineArgs` counterparts; reject obsolete supplied arguments, including an explicit zero reserve, with a migration error; no compatibility translation. | §13 |
| D-31 | **RESOLVED 2026-10-12 (user decision, R21)** — SciPy/HiGHS status 2 is solver-reported LP infeasibility with raw status and diagnostics retained; it is not an exact certificate and is distinct from exhaustive no-useful-work; no certificate checker or extra solve. | §§9.3, 10.5, 14.1 |
| D-25 | **RESOLVED** — MVP compatibility mode reuses existing LPServe/SLAI behavior, including native recomputation preemption, without repairing inherited framework defects. Material inherited limitations are documented; only issues that block the selected MVP path require action. | §§2.4, 4.4, 13, 16 |
| D-39 | **RESOLVED 2026-12-21 (user decision)** — the state mapper validates its problem with the per-request field checks off; the problem-level, rank, and completion-bonus checks remain, and later stages reuse the result for the same object. Gives up an independent per-request recheck of the mapper's construction in live runs; the mapper tests check every mapped problem against the full validator, and every other problem is validated in full. | §§9.5, 11.1, 12.3 |

| D-24 | **DESIGN RESOLVED 2026-10-18; implementation and validation pending** — fixed TP, overlapping PP, and combined TP+PP for LP and the adapted-vLLM reference; the inherited execution and preemption mechanisms remain the compatibility basis. No blanket ban on in-flight victims and no stronger LP-only preemption guarantees. Formerly OPEN; source-sensitive mechanics must be checked during implementation. | §19; especially §§19.1–19.4, 19.9 |
| D-32 | **APPROVED for the future extension** — brief shared controller protection for coherent capture and validation/commit; planning on immutable inputs outside that protection. One scheduling decision in progress per engine. No GPU drain, solver-duration lock, or independent competing allocation decision. | §19.3 |
| D-33 | **APPROVED for the future extension** — keep all residents, including outstanding requests, in ownership and resource accounting; execution candidates must be ready at capture; victim eligibility follows the inherited contract and can include in-flight residents. | §§19.4–19.5 |
| D-34 | **APPROVED for the future extension** — tolerate completion and registration during planning, accept older feasible plans, and omit only confirmed completed-and-released victims during fresh commit validation. Preserve the original mathematical proposal separately from actual execution. | §19.6 |
| D-35 | **APPROVED for the future extension** — distinguish dispatch, temporary wait, ordinary idle, and failure. Do not hide solver/numerical errors, fabricate useful work, or add automatic retries or fallback. | §19.7 |
| D-36 | **APPROVED for the future extension** — use per-microbatch token/action budgets, all-resident capacity, and the existing common profiled block pool; no automatic scaling by TP/PP degree and no double charge for outstanding allocations. | §19.5 |
| D-37 | **APPROVED for the future extension** — extend LP and the adapted reference on the same runtime conditions while preserving their distinct policy rules; no upstream whole-engine equivalence claim. | §§19.1, 19.8 |
| D-38 | **APPROVED for the future extension** — bounded CPU and GPU validation of TP-only, genuinely overlapping PP, and combined TP+PP for any combined claim; retain decision-to-completion traces and exact provenance. Performance and recovery evaluation remain separate. | §19.9 |

D-13 provides no basic/extreme-point or fractional-count guarantee, and the
amended LP has none in general (§7.3); its performance, control, and basis
remainder remains OPEN (§9.3).

### 17.1 OPEN decisions

Only OPEN decisions required by the active MVP need an immediate value. A required
value may be supplied as a visible, provisional configuration or scoped
experiment input; it is not thereby a permanent project-wide decision. No listed
candidate is a hidden default.

| ID | Decision | Candidate space stated by sources | Must be resolved by |
|---|---|---|---|
| D-01 | Decode utility $\alpha_i(t)$ | Responsiveness, age, fairness, SLO urgency, or another documented objective; the R17 rank-based family is a candidate only | Before end-to-end policy behavior is evaluated |
| D-02 | Prefill utility $\beta_i(t)$ | Progress, age, fairness, SLO urgency, or another documented objective | Before end-to-end policy behavior is evaluated |
| D-03 | Preemption penalty $\gamma_i(t)$ | Explicit restart/recomputation penalty policy, including the optional R18 discarded-computation term with unselected $\kappa$ | Before runtime preemption is enabled. Runtime preemption was enabled on 2026-10-10 (§13) with $\gamma$ only as an explicit scoped provisional input (uniform 1 in the CPU evidence); the policy remains OPEN and must be resolved before preemption behavior is evaluated as policy |
| D-04 | Utility scaling and normalization | Domains settled 2026-10-12: finite and nonnegative, possibly state-dependent, fixed per decision (manuscript; R17). Scaling and normalization: no canonical choice in sources | Before solver tests using final utilities |
| D-05 | $B_{\max}$ binding | Explicit combined token budget; Sarathi/SLAI-like fields are candidates | Before Phase E completion |
| D-06 | $C_{\max}$ binding | Fixed chunk, dynamic chunk, or explicit new configuration | Before Phase E completion |
| D-07 | $S_{\max}$ binding | Explicit next-forward action limit | Before Phase E completion |
| D-13 | Remaining solver performance, control, and basis policy | Finite live/performance limits; possible `highs`/`highs-ipm`; edge-weight and other tuning; IPM/crossover; basis certification; warm starts/basis reuse; threading/parallelism/random seed; cross-version degenerate-optimum behavior; any solver-output-to-fractional-bound assertion | Does not block initial Phase D; before the relevant performance, control, or structural claim |
| D-22 | Recomputation output contract | Original prompt/generated suffix versus expanded-context representation | Before claiming corrected or public recomputation-output semantics; MVP compatibility mode may use native preemption with the documented inherited limitation |
| D-23 | Approximation guarantee | None for the corrected constructor: the manuscript's utility-limit family has ratio tending to zero; a guarantee would need a different method | Before any theoretical quality claim |
| Q11 | Adapted-policy recovery and overhead evaluation (OPEN, deferred 2026-10-12) | Primary record: `docs/LP Scheduler Research Context.md` §21 | Before any quantified recovery, fidelity, or overhead claim |

D-09 and D-10 moved to the register above as RESOLVED on 2026-10-12.
D-24 moved there as design-resolved on 2026-10-18. Neither that move nor
D-32–D-38 establishes implementation, runtime correctness, or measured overhead.

The decision record for an item MUST include the selected rule, rationale, affected interfaces, tests, and experiment metadata field where relevant.

## 18. Traceability and change control

### 18.1 Source-to-requirement traceability

Trace formulation and continuous $x_i$ to `docs/math/main-llm-serving.tex`;
validation, phase boundaries, mapping, execution, and failure to the Research
Context; and framework facts to the architecture audit. `project_status.md`
is chronology only. Implementations MUST retain the cited mathematical and
audited constraints. Amended requirements (2026-10-12) trace to
`subsec:myopic_ilp` and `subsec:lp_relaxation` at `69e2180` and to discussion
decisions R01–R21; D-09, D-10, D-12, D-14–D-16, D-18, D-21, and D-26–D-31 record
them.

### 18.2 Change-control rules

Changes MUST preserve the formulation (or record an approved amendment), keep
OPEN choices explicit, respect D/E/F boundaries, update affected tests and
records, document observed verification, and re-audit revision-sensitive facts.

An explicit design revision is required to add a global coupling constraint,
alter fixed-charge prefill accounting, broaden $\mathcal Z_t$, permit a new
solver admission outcome, change extraction ordering, or enable a blocked
execution mode. These cannot be incidental implementation choices.

---

This specification is intentionally incomplete only where the source material leaves a genuine research choice or framework blocker. Such incompleteness is represented by explicit OPEN decisions and BLOCKER gates; it must not be replaced by undocumented defaults.


## 19. Approved future TP and PP extension

[Read the approved future TP/PP design](design/future_parallelism.md#19-approved-future-tp-and-pp-extension)

- <a name="191-approval-purpose-and-boundary"></a>[19.1 Approval, purpose, and boundary](design/future_parallelism.md#191-approval-purpose-and-boundary)
- <a name="192-existing-mechanisms-to-reuse-and-limitations-to-inherit"></a>[19.2 Existing mechanisms to reuse and limitations to inherit](design/future_parallelism.md#192-existing-mechanisms-to-reuse-and-limitations-to-inherit)
- <a name="193-protected-capture-unprotected-planning-protected-commit"></a>[19.3 Protected capture, unprotected planning, protected commit](design/future_parallelism.md#193-protected-capture-unprotected-planning-protected-commit)
- <a name="194-request-sets-and-mathematical-alignment"></a>[19.4 Request sets and mathematical alignment](design/future_parallelism.md#194-request-sets-and-mathematical-alignment)
- <a name="195-capacity-and-cache-accounting"></a>[19.5 Capacity and cache accounting](design/future_parallelism.md#195-capacity-and-cache-accounting)
- <a name="196-completion-during-planning-and-effective-execution"></a>[19.6 Completion during planning and effective execution](design/future_parallelism.md#196-completion-during-planning-and-effective-execution)
- <a name="197-dispatch-wait-idle-and-failure"></a>[19.7 Dispatch, wait, idle, and failure](design/future_parallelism.md#197-dispatch-wait-idle-and-failure)
- <a name="198-reference-comparison-and-records"></a>[19.8 Reference comparison and records](design/future_parallelism.md#198-reference-comparison-and-records)
- <a name="199-implementation-sequence-and-acceptance-boundary"></a>[19.9 Implementation sequence and acceptance boundary](design/future_parallelism.md#199-implementation-sequence-and-acceptance-boundary)
