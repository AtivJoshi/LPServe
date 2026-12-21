"""Pool fixed-load runs by arm and cache across seeds.

Usage: fixed_load_pool.py SUMMARY_DIR OUTPUT_JSON [PER_REQUEST_DIR]
Labels are ARM_POINT_sSEED, where POINT is a cache (full | bNNN) or a rate
(rateN). Prints one row per arm and
cache and writes the rows to OUTPUT_JSON.
TTFT percentiles pool every request of the three seeds when per-request
files are given (PER_REQUEST_DIR/LABEL/per_request.json); otherwise they are
seed means of the per-run percentiles.
"""
import glob
import json
import math
import os
import re
import statistics
import sys
from collections import defaultdict

summ = sys.argv[1]
out_path = sys.argv[2]
per_dir = sys.argv[3] if len(sys.argv) > 3 else None


def nearest(values, q):
    v = sorted(values)
    return v[max(0, math.ceil(q * len(v)) - 1)]


groups = defaultdict(list)
for f in sorted(glob.glob(os.path.join(summ, "*.summary.json"))):
    label = os.path.basename(f)[:-len(".summary.json")]
    m = re.match(r"(.+)_(full|b\d+|rate\d+)_s(\d+)$", label)
    if not m:
        continue
    groups[(m.group(2), m.group(1))].append((label, json.load(open(f))))

order = ["full", "b690", "b517"] + [f"rate{r}" for r in range(1, 33)]
rows = []
for (cache, arm), runs in sorted(groups.items(), key=lambda k: (order.index(k[0][0]) if k[0][0] in order else 9, k[0][1])):
    ok = all(d["validation_passed"] for _, d in runs)
    an = [d["analysis"] for _, d in runs]
    ttft = []
    miss = obs = 0
    for (label, d), a in zip(runs, an):
        t = a["latency_by_class"]["common"]["ttft"]
        miss += round(t["miss_rate"] * t["cohort"]); obs += t["cohort"]
        if per_dir:
            p = os.path.join(per_dir, label, "per_request.json")
            if os.path.exists(p):
                ttft += [r["ttft"] for r in json.load(open(p)) if r.get("ttft") is not None]
    if ttft:
        p50, p90, p99 = (nearest(ttft, q) for q in (0.5, 0.9, 0.99))
    else:
        p50, p90, p99 = (statistics.fmean(a["tail"]["ttft_seconds"][k] for a in an) for k in ("p50", "p90", "p99"))
    mp = [a["memory_and_pressure"] for a in an]
    gap99 = statistics.fmean(a["tail"]["stream_max_gap_seconds"]["p99"] for a in an)
    late = statistics.fmean(a["latency_by_class"]["common"]["tbt"]["share_streams_with_late_gap"] for a in an)
    readm = [x for m in mp if m["preemption_to_readmission_seconds"] for x in [m["preemption_to_readmission_seconds"]["median"]]]
    sched = statistics.fmean(a["scheduling_seconds"]["mean"] for a in an) * 1000
    lpb = None
    if an[0].get("lp_breakdown_seconds"):
        lpb = {k: statistics.fmean(a["lp_breakdown_seconds"][k]["mean"] for a in an) * 1000 for k in an[0]["lp_breakdown_seconds"]}
    rows.append(dict(cache=cache, arm=arm, n=len(runs), ok=ok, miss=miss / obs,
                     p50=p50, p90=p90, p99=p99,
                     evict=sum(m["preemptions"] for m in mp),
                     redone=sum(m["repeated_prefill_tokens"] for m in mp),
                     late=late, gap99=gap99,
                     readmit=statistics.fmean(readm) if readm else None,
                     peak=max(m["peak_used_blocks"] for m in mp),
                     sched=sched, lpb=lpb,
                     per_seed_miss=[round(a["latency_by_class"]["common"]["ttft"]["miss_rate"] * 100, 1) for a in an]))

print(f"{'cache':5} {'arm':16} {'n':>2} ok  miss   p50    p90    p99   evict redone  late%  gap99  readm  peak  sched  seeds")
for r in rows:
    rd = f"{r['readmit']:.2f}" if r["readmit"] is not None else "  -"
    print(f"{r['cache']:5} {r['arm']:16} {r['n']:2d} {'Y' if r['ok'] else 'N'}  {100*r['miss']:5.1f} {r['p50']:6.3f} {r['p90']:6.3f} {r['p99']:6.3f} {r['evict']:5d} {r['redone']:6d} {100*r['late']:5.1f} {r['gap99']:6.3f} {rd:>5} {r['peak']:5d} {r['sched']:5.2f}  {r['per_seed_miss']}")
for r in rows:
    if r["lpb"]:
        print(r["cache"], r["arm"], {k: round(v, 3) for k, v in r["lpb"].items()})
with open(out_path, "w") as f:
    json.dump(rows, f, indent=1)
