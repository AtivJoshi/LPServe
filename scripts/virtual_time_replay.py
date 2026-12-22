"""Virtual-time replay of the fixed-load driver on the CPU.

Guidance for calibration, not GPU evidence. The native schedulers (Sarathi,
SLAI, LP with PH1), sequence and block managers, engine step path, workload,
output clock, and analysis are the real ones from ``fixed_load_study``. Only
the clock and the model are replaced: ``time`` in the driver, engine, and
scheduler modules reads a virtual clock, and each nonempty batch advances it
by a linear duration model

    batch = base + per_prefill_token * P + per_decode * D + overhead

with ``overhead`` the assumed scheduling time per batch of that policy (LP
0.0026 s, native 0.0001 s; full-cache means of Unity job 2866975, rounded).
The model has no noise, no dependence on context length, and no dependence
of planning time on the queue. Its three parameters are fitted to retained
Sarathi runs by ``--check-fit``, which also reports how well held-out rates
and policies are reproduced.
"""

import argparse
import contextlib
import json
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict, dataclass
from pathlib import Path
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]

import fixed_load_study as fls  # noqa: E402

FULL_CACHE_BLOCKS = 4096


@dataclass(frozen=True)
class DurationModel:
    base: float
    per_prefill_token: float
    per_decode: float

    def __call__(self, prefill, decodes):
        return (self.base + self.per_prefill_token * prefill
                + self.per_decode * decodes)


# Fitted by --check-fit (see the milestone record).
A16_TINYLLAMA = DurationModel(0.0163, 0.000125, 0.00035)
OVERHEAD = dict(sarathi=0.0001, slai=0.0001, lp=0.0026)


class VirtualTime:
    """The parts of ``time`` the patched modules use."""

    def __init__(self):
        self.now = 1000.0

    def monotonic(self):
        return self.now

    perf_counter = time = monotonic

    def sleep(self, seconds):
        # Always move, so a rounding-size wait cannot stall the loop.
        self.now += max(seconds, 1e-6)


def replay(config, workload, *, model=A16_TINYLLAMA, overhead=None,
           targets=(1.0, 1.0), blocks=FULL_CACHE_BLOCKS, warmup=None,
           save_problems_every=0, drain_seconds=60.0, on_engine=None):
    """One run in virtual time. Returns ``(run, analysis)``."""
    from sarathi.core.scheduler import lp_scheduler, slai_scheduler
    from sarathi.engine import base_llm_engine
    modules = [fls, lp_scheduler, slai_scheduler, base_llm_engine]
    with contextlib.suppress(ImportError):
        from sarathi.core.scheduler import sarathi_scheduler
        if hasattr(sarathi_scheduler, "time"):
            modules.append(sarathi_scheduler)
    extra = OVERHEAD[config["policy"]] if overhead is None else overhead
    clock = VirtualTime()
    with contextlib.ExitStack() as stack:
        for module in modules:
            stack.enter_context(mock.patch.object(module, "time", clock))
        engine = fls.build_cpu_engine(config, blocks)
        native = engine._run_workers

        def run_workers(method, *args, **kwargs):
            result = native(method, *args, **kwargs)
            if method == "execute_model":
                chunks = [m.prompt_chunk_len for m in
                          kwargs["scheduler_outputs"]
                          .scheduled_seq_metadata_list]
                decodes = sum(c == 0 for c in chunks)
                clock.now += model(sum(chunks), decodes) + extra
            return result
        engine._run_workers = run_workers
        if on_engine is not None:
            on_engine(engine)
        if warmup is not None:
            warm = fls.run_workload(engine, config, warmup, targets,
                                    label="warmup")
            fls.check(warm["failure"] is None, f"warm-up: {warm['failure']}")
        run = fls.run_workload(engine, config, workload, targets,
                               label="replay", drain_seconds=drain_seconds,
                               save_problems_every=save_problems_every)
        fls.check(run["failure"] is None, f"replay: {run['failure']}")
        return run, fls.analyze_run(run, config)


def _reference(path):
    """Retained GPU quantities the model is compared with."""
    a = json.loads(Path(path).read_text())["analysis"]
    return _observed(a)


def _observed(a):
    mix = a["batch_mix"]
    tail = a["tail"]["ttft_seconds"]
    return dict(full=mix["full_batch_seconds"]["mean"],
                decode_only=mix["decode_only_batch_seconds"]["mean"],
                batches=mix["nonempty"],
                ttft_miss=a["latency_by_class"]["common"]["ttft"]["miss_rate"],
                p50=tail["p50"], p90=tail["p90"], p99=tail["p99"])


def _fit_case(job):
    arm, rate, seed, model = job
    options = dict(chunk_size=256, max_num_seqs=64)
    if arm == "lp_final":
        config = fls.policy_config("lp", prompt_tokens_per_decode=256,
                                   boost=False, age_order_step=1 / 1024,
                                   reserve_blocks_per_resident=1, **options)
    else:
        config = fls.policy_config("sarathi", **options)
    workload = fls.make_workload(seed=seed, num_requests=256, rate=rate)
    _, a = replay(config, workload, model=model, targets=(0.336, 0.104))
    return _observed(a)


def check_fit(model, references, workers):
    """Compare replay with retained runs, per arm and rate (seed means)."""
    points = [(arm, rate) for arm in ("sarathi", "lp_final")
              for rate in (4, 6, 8)]
    jobs = [(arm, rate, seed, model) for arm, rate in points
            for seed in (101, 102, 103)]
    with ProcessPoolExecutor(workers) as pool:
        replayed = list(pool.map(_fit_case, jobs))
    rows = []
    for i, (arm, rate) in enumerate(points):
        real = [_reference(references / f"{arm}_rate{rate}_s{s}.summary.json")
                for s in (101, 102, 103)]
        sim = replayed[3 * i:3 * i + 3]
        rows.append(dict(arm=arm, rate=rate, **{
            k: dict(gpu=statistics.fmean(r[k] for r in real),
                    replay=statistics.fmean(r[k] for r in sim))
            for k in real[0]}))
    return rows


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--check-fit", type=Path, required=True,
                   help="directory of retained rate-sweep summaries")
    p.add_argument("--model", type=float, nargs=3,
                   default=list(asdict(A16_TINYLLAMA).values()))
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--output", type=Path)
    args = p.parse_args(argv)
    model = DurationModel(*args.model)
    rows = check_fit(model, args.check_fit, args.workers)
    for r in rows:
        print(r["arm"], r["rate"], "  ".join(
            f"{k} {v['gpu']:.4g}/{v['replay']:.4g}" for k, v in r.items()
            if isinstance(v, dict)))
    if args.output:
        args.output.write_text(json.dumps(
            dict(model=asdict(model), rows=rows), indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
