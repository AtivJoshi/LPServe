# Agent Instructions for LPServe

These rules apply repository-wide. Read the [project guide](PROJECT_GUIDE.md)
to find the sources for the task. Use the LPServe checkout or repository as
the source of truth. Before substantial work, check the branch, commit, and
working tree, then follow the relevant route in the guide.

## Decisions and evidence

- Keep mathematical requirements, normative design, checked-out behavior,
  open decisions, blockers, and observed results distinct. If sources conflict,
  identify the exact claims, sections, and revisions. Pause the affected
  decision and continue independent work.
- Get explicit approval before changing the mathematical formulation or
  implementation contract, or materially changing public semantics or project
  scope. Record approved changes and traceability in the authoritative documents
  within the authorized task. Report any needed follow-up outside that scope.
- Preserve **OPEN** decisions and **BLOCKER** gates. If the active minimum
  viable product (MVP) needs an unresolved input, use the smallest reversible
  value as an explicit, visible provisional configuration, test, or experiment input.
  Record it where it is supplied. Seek approval if the choice materially
  changes the objective, public semantics, or scope. See the [decision register](docs/lp_scheduler_design.md#171-open-decisions).
- Critically examine every implementation plan, including approved plans.
  Report contradictions, counterexamples, and unintended consequences. If an
  existing framework design, requirement, or prior decision adds unnecessary
  MVP complexity, raise it in the active chat before implementing that part.
  Give the exact decision, current evidence for the added complexity, smallest
  alternative, what it gives up, and which authoritative documents would change.
  Pause that choice until the resolution is approved and recorded.

## Implementation and coordination

- Reuse LPServe/SLAI mechanisms when safe. Explain the concrete requirement
  for substantial LP-specific machinery. Keep changes focused on the runnable
  MVP. Follow the design's compatibility policy for inherited limitations.
  Add recovery, fallbacks, or abstractions only for a demonstrated current
  need. Surface unsupported states and unexpected failures through a clear
  error or structured failure result.
- Keep [layer ownership](docs/lp_scheduler_design.md#3-end-to-end-responsibility-decomposition)
  explicit. Solve and extract from immutable inputs in a CPU-testable layer
  independent of live LPServe, GPU state, and machine-specific settings. Keep
  state mapping read-only. Execute native mutations only after successful
  earlier stages and fresh prevalidation. Use responsibility-based names in
  Python files, code, and runtime output. Reserve phase labels for project
  management.
- Use one writer per file. Reread saved changes before editing and inspect the
  working tree again before reporting. Keep edits scoped and preserve unrelated
  changes and historical records. Get explicit authorization to stage, commit,
  push, reset, discard or restore changes, or rewrite history. Follow the
  [commit and evidence procedure](docs/workflow.md#recording-evidence-and-authorized-commits)
  when applicable.
- By default, ChatGPT supports research, mathematics, task preparation, and
  review. Claude implements and runs tasks. Claude Desktop may review the
  mathematics separately. The user handles synchronization. Follow explicit
  assignments, including documentation maintenance.

## Execution and reporting

- Use the local checkout for documentation, inspection, implementation, and
  suitable CPU checks. Codex needs explicit permission for an essential macOS
  rerun of Unity results. Use the [validated Unity setup](docs/unity_setup.md)
  for GPU and serving checks unless another environment is explicitly assigned
  and recorded. On Unity, obtain an allocation only when needed and use an
  allocated node for model initialization, CUDA checks, and benchmarks.
- On an already allocated Unity GPU node, run directly on that node in the
  existing repository Python environment. Load modules and activate it in the
  execution shell. Use `srun`, another allocation, job submission, or SSH only
  by explicit request. Report the exact environment failure. Do not
  automatically change nodes, rebuild, or install dependencies. Follow the
  [existing-allocation procedure](docs/unity_setup.md#working-inside-an-existing-allocation).
- Follow the [implementation and validation workflow](docs/workflow.md#implementation-and-validation).
  Keep native executor implementation, live scheduler integration, GPU
  validation, and explicit user acceptance distinct. Report the tested revision
  and changes, environment, exact commands, and observed results. Review and
  earlier runs do not establish test results at a later revision.
- Use simple, concrete language. Explain terms when first used. Report changed
  files and behavior, why the change matters, and what remains unverified.
  Identify assumptions, blockers, and affected decisions or contracts. For
  manuscript work, follow [the manuscript instructions](docs/math/AGENTS.md).
