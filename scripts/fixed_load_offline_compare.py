"""Offline exact ILP versus PH1 on saved fixed-load LP problems.

Input: a JSON object ``{label: [{decision, lp_problem}, ...]}`` of problems
saved by ``fixed_load_study.py --save-problems-every`` (same rewards and
constraints as the live decision). For each problem, both planners run on
the identical problem through a validated plan: PH1 is
``lp_relaxation_scheduler.solve_and_extract`` and the exact ILP is
``exact_integer_plan.solve_integer_plan`` (HiGHS MILP, 10 s limit). Each is
timed ``--repeats`` times with ``perf_counter``; the median is reported.
``compare_same_state`` gives objective values, PH1's loss against the exact
optimum, and action differences. This runs outside any timed serving run.

    PYTHONPATH="$PWD" python -B scripts/fixed_load_offline_compare.py \\
        problems.json --output-dir <dir>
"""

import argparse
import json
import platform
import statistics
import sys
import time
from pathlib import Path

import exact_integer_plan as eip
from check_lp_scheduler_gpu import to_jsonable

import lp_relaxation_scheduler as lrs


def _timed(fn, problem, repeats):
    times, result = [], None
    for _ in range(repeats):
        start = time.perf_counter()
        result = fn(problem)
        times.append(time.perf_counter() - start)
    return result, statistics.median(times)


def compare_problem(record, repeats=5):
    """One saved problem: statuses, median planning times (seconds), and
    the ``compare_same_state`` record."""
    problem = eip.problem_from_record(record)
    canonical = lrs.validate_problem(problem)
    if isinstance(canonical, lrs.Failure):
        return dict(problem_id=problem.problem_id, invalid=canonical.reason)
    ph1, ph1_seconds = _timed(lrs.solve_and_extract, problem, repeats)
    exact, exact_seconds = _timed(eip.solve_integer_plan, problem, repeats)
    comparison = eip.compare_same_state(problem, ph1, exact)
    return dict(problem_id=problem.problem_id,
                requests=len(problem.requests),
                ph1_status=type(ph1).__name__,
                exact_status=type(exact).__name__,
                ph1_seconds=ph1_seconds, exact_seconds=exact_seconds,
                comparison=to_jsonable(comparison))


def summarize(rows):
    ok = [r for r in rows if r.get("comparison", {}).get("attribution")
          not in (None, "not_comparable")]
    loss = [r["comparison"]["extraction_loss"] for r in ok]
    rel = [r["comparison"]["extraction_loss"]
           / max(1e-12, abs(r["comparison"]["integer_objective"]))
           for r in ok]

    def stats(values):
        return None if not values else dict(
            median=statistics.median(values), max=max(values),
            mean=statistics.fmean(values))
    attributions = {}
    for r in rows:
        a = r.get("comparison", {}).get("attribution", "invalid")
        attributions[a] = attributions.get(a, 0) + 1
    return dict(
        problems=len(rows), comparable=len(ok),
        ph1_failures=sum(r.get("ph1_status") != "SchedulingSuccess"
                         for r in rows),
        exact_failures=sum(r.get("exact_status") != "IntegerOptimum"
                           for r in rows),
        attributions=attributions,
        requests=stats([r["requests"] for r in rows if "requests" in r]),
        ph1_seconds=stats([r["ph1_seconds"] for r in rows
                           if "ph1_seconds" in r]),
        exact_seconds=stats([r["exact_seconds"] for r in rows
                             if "exact_seconds" in r]),
        exact_over_ph1=stats([r["exact_seconds"] / r["ph1_seconds"]
                              for r in rows if "ph1_seconds" in r]),
        extraction_loss=stats(loss), relative_extraction_loss=stats(rel))


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("problems")
    p.add_argument("--output-dir", required=True)
    p.add_argument("--repeats", type=int, default=5)
    args = p.parse_args(argv)
    data = json.loads(Path(args.problems).read_text())
    out = dict(input=str(args.problems), repeats=args.repeats,
               host=platform.node(), machine=platform.machine(),
               python=sys.version.split()[0], groups={})
    for label, entries in data.items():
        rows = []
        for e in entries:
            row = compare_problem(e["lp_problem"], args.repeats)
            row["decision"] = e["decision"]
            rows.append(row)
        out["groups"][label] = dict(summary=summarize(rows), rows=rows)
    full = [r for k, g in out["groups"].items() if "tight" not in k
            for r in g["rows"]]
    tight = [r for k, g in out["groups"].items() if "tight" in k
             for r in g["rows"]]
    out["by_cache"] = dict(full=summarize(full), tight=summarize(tight))
    d = Path(args.output_dir)
    d.mkdir(parents=True, exist_ok=True)
    (d / "offline_compare.json").write_text(json.dumps(out, indent=1))
    print(json.dumps(out["by_cache"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
