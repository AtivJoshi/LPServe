# ChatGPT task reference for LPServe

| Task | How to start |
| --- | --- |
| Continue work in the LPS project | Use the existing project conversation when the answer depends on a prior decision, an active assignment, or a run already discussed. Name the decision or run and verify the relevant claims against the checkout. |
| Give a focused implementation or review brief | Start with one objective, a revision or run ID, the smallest relevant source set, and an observable completion check. State the limits on edits and execution. If another source is necessary, identify the question it resolves. |
| Explore a research question independently | Start an unpersonalized Temporary Chat outside LPS with the problem, physical constraints, and a concrete deliverable. Develop candidate explanations or designs first. Then cross-check them against the current formulation, implementation contract, and relevant history before using them in LPServe. |

A fresh chat inside LPS can still draw on project history. A regular chat
elsewhere can also reference LPS under Default memory where supported. Use
unpersonalized Temporary Chat when the first pass should start without memory
or custom instructions. Keep the draft you want to compare and paste it into
LPS for the second pass.
[Project memory](https://help.openai.com/en/articles/10169521-projects-in-chatgpt#memory-in-projects) ·
[Temporary Chat](https://help.openai.com/en/articles/8914046-temporary-chat-in-chatgpt)

For repository work, follow the
[project guide’s source authority table](../PROJECT_GUIDE.md#sources-by-claim),
the [decision and blocker rules](../AGENTS.md#decisions-and-evidence), and the
[Unity execution rules](../AGENTS.md#execution-and-reporting). For implementation
briefs, use the [existing workflow](workflow.md#implementation-and-validation).

## Small bug diagnosis

```text
In the LPServe checkout, a resident request has a complete prompt and its next
decode would allocate zero key-value (KV) cache blocks. It is the only request.
There are zero free blocks and no legal preemption. Should the LP planner's
infeasible result be filed as a bug?

Inspect only lp_relaxation_scheduler.py, design §§7.1 and 8.3 in
docs/lp_scheduler_design.md, and test_zero_free_blocks_zero_demand_decode in
tests/test_lp_relaxation_scheduler.py. Cite the checked revision and exact
rule, trace the planner check, and explain what the fixture covers. Use source
inspection only. Make no changes and run no tests.
```

An answer should explain that the inherited scheduler convention requires a
free block before decode even when decode allocates none. The planner’s
`decode_prerequisite` and useful-execution rules make this case infeasible.
The fixture also covers a separate case where a legal victim frees a block.
The design distinguishes the scheduler convention from the allocator’s actual
block demand. [Integer formulation](lp_scheduler_design.md#71-integer-formulation) ·
[Decode demand](lp_scheduler_design.md#83-decode-demand) ·
[Planner](../lp_relaxation_scheduler.py) · [Fixture](../tests/test_lp_relaxation_scheduler.py)

## Experiment interpretation

```text
What did reversing registration order within equal arrival times change in
LPServe's November 3, 2026 PH1 soft-target pilot? For the ample-cache case,
compare timed scheduling with the untimed control in CPU replay and on GPU.

Use the Registration-order check in docs/handoffs/README.md. In the linked run,
use the four ample-case summary.json files, runs.txt, provenance/ and the
tight-first CPU console. Report the tested base plus changes, workload and
execution settings, pass/fail by order, and action differences out of contended
decisions. Explain what failed and how far the observed result generalizes.
Read retained evidence only. Do not rerun the pilot.
```

An answer should identify `5d99fe4` plus the retained pilot and test changes.
In relaxed-first and tight-first order respectively, CPU replay had 12/12 and
0/12 action differences. GPU had 18/44 and 24/44. The tight-first CPU trials
drained, but the comparison required a difference between timed and untimed
actions. Both GPU orders passed. Bound the finding to the 32-block ample-cache
case with four requests in two arrival groups, CPU replay and TinyLlama on an
NVIDIA A16. A claim about latency or service targets needs the corresponding
measured outcomes. [Retained run](../validation_output/soft_slo_pilot/20261103T090031Z_registration_order/) ·
[Launch record](../validation_output/soft_slo_pilot/20261103T090031Z_registration_order/runs.txt)

## Independent research question

Give the first prompt before sharing the LPServe sources.

```text
Can a one-GPU language-model scheduler make better soft latency decisions when
two batches process the same number of tokens but have different mixes of
prompt processing and generation? Give two ways to use estimated batch time,
a small counterexample that distinguishes the approaches, and a measurement
that could falsify your preferred approach. Consider time from arrival to the
first visible token and gaps between visible tokens.

Use only this statement and explicit assumptions for the first pass. Keep
integer actions, at most one generation token per ready request per step, and
the same token and action caps. A new or rebuilding request reserves KV cache
for its full current context even with a short prompt chunk. Preserve the
admission watermark (the minimum free blocks left after admitting a request)
and the one-free-block prerequisite before generation.
```

Once you have the draft, supply the named sources or bring the draft to LPS.

```text
Check this draft against LPServe's mathematical source (myopic ILP and PH1),
design §§7.1 and 8, and the PH1 soft-SLO milestone. Identify which idea could
be tested with the current formulation and which changes would need approval.
Check the relevant decision history if a proposal affects an existing rule.
Return a proposal with no code changes or runs.
```

An answer should show two legal equal-token batches, such as seven prefill
tokens plus one decode versus four plus four, with enough ready residents,
action slots, and cache for both. Give a timing assumption that changes a
decision and check it against measured batches. For example, compare using
estimated time in the rewards fixed before each solve with adding a batch-time
limit to the formulation. Use the current exact integer optimum on the same
snapshots before attributing differences to PH1’s selection of whole actions.
Use visible output events for latency. [Mathematical source](math/main-llm-serving.tex) ·
[Planning-memory rules](lp_scheduler_design.md#8-planning-memory-quantities) ·
[PH1 study plan](plans/ph1_soft_slo_milestone.md#experiments-that-may-change-the-model)

## Evaluate the brief

For a reading comparison, start two fresh LPS chats. Give one the task as
you normally would and the other the focused brief. Use the same model,
tools, checkout revision or evidence bundle, and answer criteria. For research
exploration, score the independent first pass before supplying the history.
Check whether it offers materially different, feasible ideas and a test that
could disprove each one. Record any difference in model or source access.

Check accuracy against the cited passages. Record which passages were visibly
opened or explicitly reported as read, any missing source access, and the extra
turns or corrections needed for a usable answer. Record token counts only if
the interface exposes them. These observations apply to the tasks you tried.
