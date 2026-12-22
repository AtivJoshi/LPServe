"""Compare coefficient policies and native schedulers in virtual time.

    PYTHONPATH="$PWD" python -B scripts/coefficient_policy_replay.py \\
        SPEC.json --output OUT.json

SPEC: ``{"workloads": {name: {rate, num_requests, prompt_range,
output_range, groups | ttft_range + tbt_range}}, "seeds": [...],
"arms": {name: {policy, ...policy_config options}}, "limits": {chunk_size,
max_num_seqs}, "blocks": N}``. Every arm serves the same workloads. Results
pool the seeds and are replay guidance, not GPU evidence
(``virtual_time_replay``).
"""

import argparse
import json
import logging
import statistics
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import fixed_load_study as fls
import virtual_time_replay as vtr
from soft_slo_pilot import nearest_rank

SARATHI_LIKE = dict(policy="lp", prompt_tokens_per_decode=256, boost=False,
                    age_order_step=1 / 1024, reserve_blocks_per_resident=1.0)
UNIFORM = dict(policy="lp", prompt_tokens_per_decode=256, boost=False)
NAMED_ARMS = dict(
    sarathi=dict(policy="sarathi"),
    slai_spf=dict(policy="slai", slai_offset=2.0, slai_fcfs=False),
    slai_fcfs=dict(policy="slai", slai_offset=2.0, slai_fcfs=True),
    lp_sarathi_like=SARATHI_LIKE, lp_uniform=UNIFORM)


def build_workload(spec, seed):
    workload = fls.make_workload(
        seed=seed, num_requests=spec["num_requests"], rate=spec["rate"],
        prompt_range=tuple(spec["prompt_range"]),
        output_range=tuple(spec["output_range"]))
    return fls.assign_targets(
        workload,
        groups=[tuple(g) for g in spec["groups"]] if "groups" in spec
        else None,
        ttft_range=spec.get("ttft_range"), tbt_range=spec.get("tbt_range"))


def run_case(job):
    workload_name, spec, seed, arm, options, limits, blocks, overhead = job
    logging.disable(logging.WARNING)
    config = fls.policy_config(**limits, **options)
    _, a = vtr.replay(config, build_workload(spec, seed), blocks=blocks,
                      overhead=overhead)
    return dict(workload=workload_name, seed=seed, arm=arm, analysis=a)


def pool(results):
    """One row per workload and arm over the seeds; ``all`` and per class."""
    groups = {}
    for r in results:
        groups.setdefault((r["workload"], r["arm"]), []).append(r["analysis"])
    rows = []
    for (workload, arm), runs in groups.items():
        requests = [q for a in runs for q in a["per_request"]]
        row = dict(workload=workload, arm=arm, runs=len(runs), **{
            k: sum(a[k] for a in runs)
            for k in ("offered", "finished", "unfinished", "preemptions")})
        row["drained"] = all(a["stop_reason"] == "drained" for a in runs)
        row["output_tokens_per_second"] = statistics.fmean(
            a["decode_service"]["output_tokens_per_second"] for a in runs)
        row["omission_share"] = (
            sum(a["decode_service"]["omissions"] for a in runs)
            / max(1, sum(a["decode_service"]["opportunities"]
                         for a in runs)))
        row["batch_seconds"] = statistics.fmean(
            a["batch_mix"]["batch_seconds"]["mean"] for a in runs)
        row["scheduling_seconds"] = statistics.fmean(
            a["nonempty_scheduling_seconds"]["mean"] for a in runs)
        classes = sorted({q["slo_class"] for q in requests})
        row["classes"] = {c: service([q for q in requests
                                      if c in ("all", q["slo_class"])])
                          for c in ["all"] + classes}
        rows.append(row)
    return rows


def service(requests):
    """Pooled service of per-request latency rows."""
    ttft = [q["ttft"] for q in requests if q["ttft_status"] == "observed"]
    gaps = [g for q in requests for g in q["gaps"]]
    late = [m for q in requests for m in q["gap_misses"]]
    streams = [q for q in requests if q["gaps"]]

    def met(q):
        return (q["finished_by_cutoff"] and q["ttft_miss"] is False
                and not any(q["gap_misses"]))
    return dict(
        requests=len(requests),
        ttft_miss=sum(q["ttft_miss"] is not False for q in requests)
        / len(requests),
        ttft_excess=statistics.fmean(
            q["ttft_excess"] for q in requests
            if q["ttft_status"] == "observed") if ttft else None,
        ttft_mean=statistics.fmean(ttft) if ttft else None,
        **{f"ttft_p{p}": nearest_rank(ttft, p / 100) if ttft else None
           for p in (50, 90, 99)},
        gap_miss=sum(late) / len(late) if late else None,
        gap_excess=statistics.fmean(
            e for q in requests for e in q["gap_excess"]) if gaps else None,
        gap_p50=nearest_rank(gaps, 0.5) if gaps else None,
        gap_p99=nearest_rank(gaps, 0.99) if gaps else None,
        late_streams=sum(any(q["gap_misses"]) for q in streams)
        / max(1, len(streams)),
        all_targets_met=sum(met(q) for q in requests) / len(requests))


def table(rows):
    out = [f"{'workload':10} {'arm':26} {'class':12} {'ttftMiss':>8} "
           f"{'mean':>6} {'p50':>6} {'p90':>6} {'p99':>6} {'gapMiss':>7} "
           f"{'gapP99':>6} {'late':>6} {'allMet':>6} {'skip':>5} {'evict':>5}"
           f" {'tok/s':>6}"]
    for r in rows:
        for c, v in r["classes"].items():
            first = c == "all"
            out.append(
                f"{r['workload'] if first else '':10} "
                f"{r['arm'] if first else '':26} {c:12} "
                f"{100 * v['ttft_miss']:7.1f}% {v['ttft_mean']:6.3f} "
                f"{v['ttft_p50']:6.3f} {v['ttft_p90']:6.3f} "
                f"{v['ttft_p99']:6.3f} {100 * v['gap_miss']:6.2f}% "
                f"{v['gap_p99']:6.3f} {100 * v['late_streams']:5.1f}% "
                f"{100 * v['all_targets_met']:5.1f}%"
                + (f" {100 * r['omission_share']:4.0f}% "
                   f"{r['preemptions']:5d} "
                   f"{r['output_tokens_per_second']:6.0f}"
                   + ("" if r["drained"] else "  NOT DRAINED")
                   if first else ""))
    return "\n".join(out)


def run_spec(spec, workers):
    limits = spec.get("limits", dict(chunk_size=256, max_num_seqs=64))
    arms = {name: dict(NAMED_ARMS[value]) if isinstance(value, str)
            else value for name, value in spec["arms"].items()}
    jobs = [(w, ws, seed, arm, options, limits,
             spec.get("blocks", vtr.FULL_CACHE_BLOCKS),
             spec.get("overhead"))
            for w, ws in spec["workloads"].items()
            for arm, options in arms.items() for seed in spec["seeds"]]
    with ProcessPoolExecutor(workers) as executor:
        return pool(list(executor.map(run_case, jobs)))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("spec", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    spec = json.loads(args.spec.read_text())
    start = time.monotonic()
    rows = run_spec(spec, args.workers)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(
        dict(spec=spec, model=vars(vtr.A16_TINYLLAMA),
             overhead=vtr.OVERHEAD, rows=rows), indent=1))
    text = table(rows)
    args.output.with_suffix(".txt").write_text(text + "\n")
    print(text)
    print(f"{time.monotonic() - start:.0f} s")
    return 0


if __name__ == "__main__":
    sys.exit(main())
