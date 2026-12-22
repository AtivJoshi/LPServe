"""Pool coefficient-policy GPU runs and apply the calibration rule.

    PYTHONPATH="$PWD" python -B scripts/coefficient_policy_pool.py \\
        RUNS_DIR --output OUT.json [--select PREFIX]

RUNS_DIR holds ``ARM__WORKLOAD__sSEED/`` directories written by
``fixed_load_study.py``. Only runs whose driver checks passed are pooled;
others are listed. ``--select PREFIX`` applies the rule fixed on 2026-12-22
before the calibration runs to the arms starting with PREFIX, and prints the
chosen arm: gap misses at most 0.1% in every target class of every workload;
then the lowest first-token miss rate averaged over workloads; among arms
within 0.5 points of it, the lowest first-token p99 averaged over workloads.
"""

import argparse
import json
import statistics
import sys
from pathlib import Path

import coefficient_policy_replay as cpr

MAX_GAP_MISS = 0.001
MISS_TOLERANCE = 0.005


def load(runs_dir):
    results, rejected = [], []
    for d in sorted(Path(runs_dir).iterdir()):
        parts = d.name.split("__")
        if len(parts) != 3 or not d.is_dir():
            continue
        path = d / "summary.json"
        summary = json.loads(path.read_text()) if path.exists() else {}
        if not summary.get("validation_passed"):
            rejected.append(dict(run=d.name, failure=(
                summary.get("failure") or {}).get("message", "no summary")))
            continue
        analysis = dict(summary["analysis"], per_request=json.loads(
            (d / "per_request.json").read_text()))
        results.append(dict(arm=parts[0], workload=parts[1],
                            seed=int(parts[2][1:]), analysis=analysis))
    return results, rejected


def select(rows, prefix):
    """``(chosen arm or None, candidate records)`` under the rule. An arm
    must cover every workload seen among the candidates."""
    arms = {}
    for r in rows:
        if r["arm"].startswith(prefix):
            arms.setdefault(r["arm"], []).append(r)
    workloads = {r["workload"] for part in arms.values() for r in part}
    table = []
    for arm, part in sorted(arms.items()):
        table.append(dict(
            arm=arm,
            complete={r["workload"] for r in part} == workloads,
            worst_gap_miss=max(v["gap_miss"] or 0.0 for r in part
                               for v in r["classes"].values()),
            ttft_miss=statistics.fmean(
                r["classes"]["all"]["ttft_miss"] for r in part),
            ttft_p99=statistics.fmean(
                r["classes"]["all"]["ttft_p99"] for r in part)))
    ok = [t for t in table
          if t["complete"] and t["worst_gap_miss"] <= MAX_GAP_MISS]
    if not ok:
        return None, table
    best = min(t["ttft_miss"] for t in ok)
    near = [t for t in ok if t["ttft_miss"] <= best + MISS_TOLERANCE]
    return min(near, key=lambda t: (t["ttft_p99"], t["arm"]))["arm"], table


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("runs", type=Path)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--select")
    args = p.parse_args(argv)
    results, rejected = load(args.runs)
    rows = cpr.pool(results)
    out = dict(rows=rows, rejected=rejected)
    print(cpr.table(rows), file=sys.stderr)
    for r in rejected:
        print("REJECTED", r["run"], r["failure"], file=sys.stderr)
    if args.select:
        out["selected"], out["candidates"] = select(rows, args.select)
        if out["selected"] is not None:
            print(out["selected"])
    args.output.write_text(json.dumps(out, indent=1))
    return 1 if args.select and out["selected"] is None else 0


if __name__ == "__main__":
    sys.exit(main())
