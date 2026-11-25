# LPServe workflow reference

Use the sections relevant to the task alongside the [agent rules](../AGENTS.md)
and [project guide](../PROJECT_GUIDE.md).

For choosing context and writing briefs in ChatGPT, see the optional
[ChatGPT task reference](chatgpt_tasks.md).

## Implementation and validation

- Implementation prompts specify the objective, supported behavior, invariants,
  relevant sources, files allowed to change, checks to add or run, out-of-scope
  work, and completion boundary. State which of native execution, live
  integration, and GPU validation are in scope. Tell an implementation agent
  already on an allocated Unity GPU node to use that node and the existing
  repository Python environment directly. [Execution rules](../AGENTS.md#execution-and-reporting)
- Supply any necessary unresolved inputs visibly. Examples include solver
  choice and status handling, tolerances, tie-breaking and iteration order,
  utility and scaling, capacity mapping, memory coefficients and reserve, and
  failure and stale-state policies. Follow the [decision register](lp_scheduler_design.md#17-decision-register).
- Add focused tests for supported MVP behavior and directly relevant regression
  risks. Use the design's [invariants](lp_scheduler_design.md#11-numerical-and-feasibility-invariants)
  and [testing requirements](lp_scheduler_design.md#15-testing-and-phase-acceptance-requirements),
  especially [§15.7 for the corrected framework](lp_scheduler_design.md#157-corrected-framework-cpu-milestone-checks).
  Run proportionate syntax, import, static, CPU unit, and synthetic checks
  before advancing through the applicable mapper and integration checks. For
  GPU work, start with the smallest useful smoke test and retain its outputs
  before larger experiments. Inspect decisions, feasibility checks, and state
  transitions. Aggregate throughput and latency alone cannot establish correctness.

### CPU checks

Use CPython 3.10 and Make on Linux x86-64 or Apple Silicon macOS. From the
repository root, create a separate environment and install the CPU wheels.

```sh
python3.10 -m venv .venv
. .venv/bin/activate
python -m pip install --only-binary=:all: -r requirements-cpu.txt
make test-cpu
```

`make test-cpu` checks Python syntax in the root LP modules, `scripts/`, and
`tests/`, then discovers `tests/test_*.py` and runs each CPU module in a
fresh Python process. The solver smoke test checks that its process has yet
to import Sarathi. The runner exits when a module fails. To run one module,
pass its name without the `.py` suffix.

```sh
python scripts/run_cpu_tests.py test_lp_scheduler
```

The suite exercises the LP and exact solvers, state mapping, native plan
execution, live scheduler and engine paths using CPU fixtures, and inference
and experiment drivers. The driver tests named `*_gpu.py` here use CPU
replay, synthetic data, or mocked workers. The
[GitHub Actions workflow](../.github/workflows/lint.yml) runs the same
`make test-cpu` target in a separate job from the Black and isort formatting
checks.

The runner announces two exclusions. The model-runner test uses CPU tensors
but imports the CUDA attention and Sarathi extensions. The serialization
test imports the real CUDA-enabled worker and uses Ray's serializer. Run
these modules in the existing Unity environment when their coverage is
needed. Record any new module that requires CUDA in the runner's exclusion
list.

```sh
python -m unittest discover -s tests -p 'test_adapted_vllm_model_runner.py'
python -m unittest discover -s tests -p 'test_compare_scheduler_worker_serialization.py'
```

Real-model inference, CUDA kernels, distributed workers, GPU smoke tests,
and benchmarks belong in the [validated Unity environment](unity_setup.md#working-inside-an-existing-allocation).
Use the [design's acceptance checks](lp_scheduler_design.md#15-testing-and-phase-acceptance-requirements)
to select the relevant GPU runs.

## Recording evidence and authorized commits

- Record the tested commit or base plus exact changes, host/node and current
  allocation when applicable, Python interpreter and environment, commands,
  configuration, workload, and observed results. Distinguish passes, failures,
  skips, and unexecuted checks, with reasons. Link retained machine-generated
  evidence such as `summary.json` that records revision, working-tree state,
  and file hashes. Follow the [phase handoff requirements](lp_scheduler_design.md#156-acceptance-evidence).
- The 2026-10-05 commit workflow decision defaults to one cohesive commit
  with implementation, focused tests, necessary documentation, and the
  material handoff when committing is authorized. This supersedes the earlier
  two-commit convention. Separate commits are optional for independently useful
  review boundaries. Evidence before a commit may use the tested base plus a
  retained diff or full file hashes. Verify that the committed code matches the
  tested code. Rerun applicable checks if the code changed or a check depends
  on committed state. Report the final commit hash in the completion message.
  Handoffs link run evidence and omit commit-status bookkeeping, including the
  final commit hash. Preserve existing handoffs and hashes.

## Maintaining records

- Keep status brief and put dated milestones, evidence, review, and explicit
  acceptance in the status history with their original provenance. Update the
  handoff index when adding a handoff and the [plans index](plans/README.md)
  when changing an assignment's status. Keep material decisions, invariants,
  limitations, and reproducibility facts in their authoritative documents and avoid duplicate summaries. [Status](project_status.md) ·
  [History](project_status_history.md) · [Handoff index](handoffs/README.md)
- Record controlled runs in the experiment reference or a clearly scoped
  successor. Leave the historical architecture audit pinned and record later
  findings in a revisioned audit or dated addendum. For approved changes to
  mathematics or design, record rationale and trace affected interfaces,
  tests, and experiment metadata as applicable. [Experiment reference](experiment_reference.md) ·
  [Design change control](lp_scheduler_design.md#18-traceability-and-change-control)
- Earlier guide reviews inspected `67a3362` on 2026-09-20 and `78d663a` on
  2026-10-04. The 2026-10-05 guide update followed the source review at
  `14a15356e64e175f5def042d582412b40af4de2d` and bounded GPU acceptance.
  The CPU milestone was accepted after review at `4f553b4`. The 2026-11-01
  source and evidence review at `35e0eab` did not rerun experiments.
  [Dated milestones and acceptance](project_status_history.md)
