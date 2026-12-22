"""Same-state comparison of PH1, the exact ILP, and native plans.

States come from virtual-time replays (``virtual_time_replay``) driven by
native Sarathi, native SLAI, and the LP scheduler. Before a sampled decision
the script captures the immutable state, request timing, and batch-duration
means, then records the native action. Each state is rebuilt under each
coefficient policy and solved by PH1 and by the exact ILP on the identical
problem. The native action is checked against the ILP's rows before it is
scored. A native SLAI resident outside the last batch is absent from
``scheduler.running``, so residents are read from the block tables.

    PYTHONPATH="$PWD" python -B scripts/coefficient_policy_same_state.py \\
        --output-dir DIR
"""

import argparse
import gzip
import json
import logging
import statistics
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

import coefficient_policy_replay as cpr
import exact_integer_plan as eip
import fixed_load_study as fls
import slo_coefficients as slo
import virtual_time_replay as vtr
from check_lp_scheduler_gpu import to_jsonable

import lp_relaxation_scheduler as lrs
import lpserve_state_mapping as lsm

LIMITS = dict(chunk_size=256, max_num_seqs=128)
CRITICAL = dict(decode_rule="critical", batch_estimate="prefill", offset=2.5)
POLICIES = {
    "constant": slo.SloPolicy("constant"),
    "elapsed_q3": slo.SloPolicy("elapsed", elapsed_scale=3.0),
    "slack_140ms": slo.SloPolicy("slack", slack_seconds=0.14),
    "critical_graded": slo.SloPolicy(**CRITICAL),
    "critical_two_level": slo.SloPolicy(**CRITICAL, graded=False),
    "frozen": slo.SloPolicy("critical", batch_estimate="prefill",
                            offset=2.25, graded=False,
                            prefill_order="remaining"),
    "critical_remaining": slo.SloPolicy(**CRITICAL,
                                        prefill_order="remaining"),
}
SOURCES = {
    "sarathi": cpr.NAMED_ARMS["sarathi"],
    "slai": dict(policy="slai", slai_offset=4.0, slai_fcfs=True),
    "lp": dict(policy="lp", slo_policy=CRITICAL),
}
GROUPS = [["tight", 0.5, 0.4, 0.1], ["relaxed", 0.5, 0.4, 0.5]]
WORKLOADS = {
    "two_group": dict(rate=6, num_requests=200, prompt_range=[64, 768],
                      output_range=[64, 256], groups=GROUPS),
    "varied": dict(rate=6.5, num_requests=200, prompt_range=[64, 768],
                   output_range=[64, 256], ttft_range=[0.2, 1.0],
                   tbt_range=[0.08, 0.8]),
}


def capture(scheduler, seq_map):
    residents = scheduler.running
    if hasattr(scheduler, "decode_queue"):
        residents = [seq_map[sid] for sid in
                     sorted(scheduler.block_manager.block_tables)]
    view = SimpleNamespace(
        scheduler_config=scheduler.scheduler_config,
        num_running_batches=scheduler.num_running_batches,
        _iteration_id=scheduler._iteration_id, waiting=scheduler.waiting,
        running=residents, block_manager=scheduler.block_manager)
    return lsm.capture_scheduler_state(view, snapshot_time=fls.time.monotonic())


def collect(source, workload, blocks, every, seed=1):
    """Sampled ``(captured, timing, means, native action)`` records."""
    records, box = [], {}

    class Recorder(fls.SchedulingRecorder):
        def __init__(self, scheduler, config, clock):
            super().__init__(scheduler, config, clock)
            inner, count = scheduler.schedule, [0]

            def schedule():
                state = None
                if count[0] % every == 0 and fls.has_unfinished(scheduler):
                    state = capture(scheduler, box["engine"].seq_manager
                                    .seq_map)
                    timing = fls.timing_inputs(clock, fls.time.monotonic())
                    means = {n: self.durations.mean(n)
                             for n in slo.BATCH_ESTIMATES}
                count[0] += 1
                out = inner()
                if state is not None and not out.is_empty():
                    action = {str(m.seq_id): (
                        f"prefill:{m.prompt_chunk_len}" if m.prompt_chunk_len
                        else "decode") for m in
                        out.scheduled_seq_metadata_list}
                    action.update({str(i): "preempt"
                                   for i in out.preempted_seq_ids})
                    records.append((state, timing, means, action))
                return out
            self._set(scheduler, "schedule", schedule)

    config = fls.policy_config(**LIMITS, **SOURCES[source])
    with mock.patch.object(fls, "SchedulingRecorder", Recorder):
        vtr.replay(config, cpr.build_workload(WORKLOADS[workload], seed),
                   blocks=blocks, on_engine=lambda e: box.update(engine=e))
    return records


def build_problem(captured, timing, means, policy):
    coefficients = lsm.construct_coefficients(captured, slo.slo_utilities(
        policy, captured, timing, b_max=LIMITS["chunk_size"],
        c_max=LIMITS["chunk_size"],
        mean_batch=means[policy.batch_estimate]))
    snapshot = lsm.build_state_snapshot(
        captured, ranks=lsm.vllm_oriented_ranks(captured),
        coefficients=coefficients, b_max=LIMITS["chunk_size"],
        c_max=LIMITS["chunk_size"], s_max=LIMITS["max_num_seqs"],
        numerical_policy=lrs.NumericalPolicy(
            **fls.pilot.NUMERICAL_POLICY_FIELDS))
    fls.check(isinstance(snapshot, lsm.StateSnapshot), f"mapping: {snapshot}")
    return snapshot.lp_problem


def counts(actions):
    kinds = [a.split(":")[0] for a in actions.values()]
    return dict(decodes=kinds.count("decode"),
                prefill_tokens=sum(int(a.split(":")[1]) for a in
                                   actions.values() if ":" in a),
                victims=kinds.count("preempt"))


def compare_state(captured, timing, means, native, policy):
    problem = build_problem(captured, timing, means, policy)
    c = eip.compare_same_state(problem, lrs.solve_and_extract(problem),
                               eip.solve_integer_plan(problem))
    score = eip.evaluate_assignment(problem, native)
    row = dict(attribution=c["attribution"], exact=c.get("integer_objective"),
               loss=c.get("extraction_loss"),
               ph1=counts(c["lp_actions"]) if "lp_actions" in c else None,
               ilp=(counts(c["integer_actions"])
                    if "integer_actions" in c else None),
               native=dict(counts(native), feasible=score["feasible"],
                           violated=score["domain_violations"]
                           + score["violated_rows"],
                           objective=score["objective"]))
    return row


def run_case(job):
    source, workload, cache, blocks, every = job
    logging.disable(logging.WARNING)
    rows, saved = [], []
    for i, (captured, timing, means, native) in enumerate(
            collect(source, workload, blocks, every)):
        decode = sum(r.decode_eligible for r in captured.requests)
        prompt = sum(r.prompt_tokens_remaining for r in captured.requests
                     if r.prefill_eligible)
        meta = dict(source=source, workload=workload, cache=cache, state=i,
                    requests=len(captured.requests), decode_ready=decode,
                    prompt_backlog=prompt,
                    contended=decode > 0 and decode + prompt
                    > LIMITS["chunk_size"])
        for name, policy in POLICIES.items():
            rows.append(dict(meta, policy=name, **compare_state(
                captured, timing, means, native, policy)))
        saved.append(dict(meta, captured=to_jsonable(captured),
                          timing=to_jsonable(dict(timing)), means=means,
                          native=native))
    return rows, saved


def summarize(rows):
    out = []
    keys = sorted({(r["cache"], r["source"], r["policy"]) for r in rows})
    for key in keys:
        part = [r for r in rows
                if (r["cache"], r["source"], r["policy"]) == key]
        busy = [r for r in part if r["contended"] and r["ilp"]]
        relative = [r["loss"] / max(1e-12, abs(r["exact"])) for r in part
                    if r["loss"] is not None]
        legal = [r for r in part if r["native"]["feasible"]
                 and r["exact"] is not None]
        tally = {}
        for r in part:
            tally[r["attribution"]] = tally.get(r["attribution"], 0) + 1
        out.append(dict(
            cache=key[0], source=key[1], policy=key[2], states=len(part),
            contended=len(busy), attribution=tally,
            max_relative_loss=max(relative, default=None),
            contended_decode_share={
                who: (sum(r[who]["decodes"] for r in busy)
                      / max(1, sum(r["decode_ready"] for r in busy)))
                for who in ("ph1", "ilp", "native")} if busy else None,
            native_legal=len(legal),
            native_score_share=statistics.fmean(
                r["native"]["objective"] / r["exact"] for r in legal)
            if legal else None,
            native_violations=sorted({v.split(":")[-1].strip()
                                      for r in part
                                      for v in r["native"]["violated"]})))
    return out


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--output-dir", type=Path, required=True)
    p.add_argument("--every", type=int, default=25)
    p.add_argument("--tight-blocks", type=int, default=900)
    p.add_argument("--workers", type=int, default=8)
    args = p.parse_args(argv)
    jobs = [(s, w, cache, blocks, args.every) for s in SOURCES
            for w in WORKLOADS for cache, blocks in
            (("ample", vtr.FULL_CACHE_BLOCKS), ("tight", args.tight_blocks))]
    with ProcessPoolExecutor(args.workers) as executor:
        results = list(executor.map(run_case, jobs))
    rows = [r for part, _ in results for r in part]
    summary = summarize(rows)
    args.output_dir.mkdir(parents=True, exist_ok=True)
    (args.output_dir / "same_state.json").write_text(json.dumps(
        dict(tight_blocks=args.tight_blocks, every=args.every,
             policies=to_jsonable(POLICIES), summary=summary, rows=rows)))
    with gzip.open(args.output_dir / "states.json.gz", "wt") as f:
        json.dump([s for _, part in results for s in part], f)
    for r in summary:
        share = r["contended_decode_share"] or {}
        native = r["native_score_share"]
        print(f"{r['cache']:6} {r['source']:8} {r['policy']:19} "
              f"n={r['states']:3d} busy={r['contended']:3d} "
              + " ".join(f"{k}={100 * v:3.0f}%" for k, v in share.items())
              + f" maxloss={r['max_relative_loss']:.1e} "
              f"legal={r['native_legal']} native/opt="
              + (f"{native:.3f}" if native is not None else "-")
              + f" {r['attribution']} {r['native_violations']}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
