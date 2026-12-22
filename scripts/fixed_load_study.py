"""Fixed-load service study: native Sarathi versus the LP scheduler (PH1)
in the same LPServe engine, one policy and one workload per process.

Plan and agreed settings: docs/plans/fixed_load_service_milestone.md
("Agreed run plan"). Every policy setting here is a provisional study input;
D-01 to D-04 stay OPEN.

Matched limits. Sarathi runs first-come first-served with a fixed
``chunk_size`` (its combined per-batch token budget, dynamic chunking off).
The LP scheduler uses ``b_max = c_max = chunk_size`` and
``s_max = max_num_seqs``. ``max_num_seqs < chunk_size`` is required because
Sarathi schedules every running decode even past its budget. Both use the
same block manager (``SarathiBlockSpaceManager`` is an empty subclass of the
LP scheduler's ``VLLMBlockSpaceManager``), watermark, and cache.

LP coefficients (``fixed_load_utility``). The existing timed policy
``soft_slo_timed_utility`` with batch forecast 0 gives
``boost = 1 + clamp(elapsed / target, 0, 2)``, where elapsed is time since
arrival before the first verified token and time since the last verified
token afterward. Decode reward is ``rho * boost`` and prompt-token reward is
``boost / K`` (``K = chunk_size``), with ``rho = Q / K`` for
``--prompt-tokens-per-decode Q``. ``--no-boost`` uses ``boost = 1``. The
preemption penalty is ``1 + kappa * L_i`` (P07 family), where ``L_i`` is the
computed context lost by the eviction and ``kappa`` is
``--discard-penalty-per-token`` (default 0). ``--age-order-step eps``
multiplies the prompt-token reward by ``1 + eps * k_i``, where ``k_i`` counts
the arrived unfinished requests that arrived after request ``i`` (0 for the
newest; an evicted request keeps its arrival time). It orders prompt work
oldest first; ``eps * (n - 1) < 1`` is required so the spread stays below
the eviction penalty. The fixed-load study uses one common target class.

Per-request targets and SLO policies (coefficient-policy milestone,
docs/plans/direct_scheduling_milestone_1_coefficient_policies.md).
``--target-group NAME:SHARE:TTFT:TBT`` (repeated) assigns classes at random
and ``--ttft-range``/``--tbt-range`` draw log-uniform targets per request,
reported in three equal-width log bins of the gap target. The draw uses its
own random stream, so arrivals, lengths, and tokens are unchanged. Every
request's gap target is passed to the engine as ``time_between_tokens``;
native SLAI reads it and the other schedulers ignore it. ``--policy slai``
runs native SLAI with a fixed offset under the same limits.
``--slo-policy JSON`` gives the LP scheduler the policy
``slo_coefficients.SloPolicy(**JSON)`` in place of ``fixed_load_utility``.
Its batch-duration mean covers the engine steps of the same run, starting
empty; native SLAI's own mean also includes the warm-up.

Admission reserve. ``--reserve-blocks-per-resident r`` (both policies) sets
the shared block manager's admission watermark before every decision to
``h + floor(r * residents)``, where ``h`` is the native watermark and
residents are the running requests at decision start. Sarathi's admission
check and the LP watermark row read the same value.

Workload. Seeded Poisson (or fixed-interval) arrivals with uniform prompt
and output lengths, written to ``workload.json`` with its hash. Requests are
added to the engine when their arrival time passes, so neither scheduler
sees future requests. TTFT and gaps are measured from the scheduled arrival
time by the pilot's ``OutputClock`` (verified tokens at the engine output),
and scored by the pilot's ``latency_metrics`` with a fixed drain limit.

Timing. One ``perf_counter`` wrapper around ``scheduler.schedule()`` gives
the total scheduling time of both policies. For the LP scheduler, wrappers
on the module-level stage functions split it into state capture, reward
calculation, problem build, solve, whole-action selection, precommit
validation, and plan application. The wrappers add a few microseconds per
decision to the LP total. ``--no-validation-reuse`` makes the planner
revalidate its immutable problem at each of its three stages, as before the
reuse in ``lp_relaxation_scheduler.validate_problem``; decisions are the
same either way.

GPU run, from the repository root, on an allocated node:

    PYTHONPATH="$PWD" python -B scripts/fixed_load_study.py --policy sarathi \\
        --chunk-size 256 --rate 4 --seed 1 --ttft-target 0.5 \\
        --tbt-target 0.1 --model-path <TinyLlama snapshot> --output-dir <dir>
"""

import argparse
import contextlib
import copy
import dataclasses
import functools
import hashlib
import json
import os
import statistics
import sys
import tempfile
import time
import traceback
from pathlib import Path
from types import MappingProxyType
from unittest import mock

REPO_ROOT = Path(__file__).resolve().parents[1]

import check_adapted_vllm_gpu as adapted  # noqa: E402
import slo_coefficients as slo  # noqa: E402
import soft_slo_pilot as pilot  # noqa: E402
from check_adapted_vllm_gpu import (central_state,  # noqa: E402
                                    instrument_block_manager,
                                    worker_validation_state)
from check_lp_scheduler_gpu import (CheckFailure, check,  # noqa: E402
                                    environment_record, to_jsonable)
from check_lp_scheduler_preemption_gpu import CacheCapacitySelection  # noqa: E402

# ---------------------------------------------------------------------------
# Fixed settings shared by both policies
# ---------------------------------------------------------------------------

SLO_CLASS = "common"
PRIORITY = 1
TOKEN_ID_RANGE = (1000, 30000)  # ordinary TinyLlama vocabulary IDs
MAX_MODEL_LEN = 1024
DEFAULT_MAX_NUM_SEQS = 64
DEFAULT_NUM_REQUESTS = 256
DEFAULT_PROMPT_RANGE = (64, 768)
DEFAULT_OUTPUT_RANGE = (16, 128)
DEFAULT_DRAIN_SECONDS = 60.0
DEFAULT_WARMUP_REQUESTS = 16
WARMUP_SEED_OFFSET = 1_000_000
START_DELAY_SECONDS = 0.2
CONFIGURED_TRIPLE = pilot.CONFIGURED_TRIPLE  # unused: the hook overrides it
POLICIES = ("sarathi", "slai", "lp")
TARGET_SEED_OFFSET = 2_000_000
TARGET_BINS = ("t1_tightest", "t2_middle", "t3_loosest")

LP_STAGE_FUNCTIONS = (
    ("lsm", "map_scheduler_state"),
    ("lsm", "capture_scheduler_state"),
    ("lsm", "construct_coefficients"),
    ("lsm", "build_state_snapshot"),
    ("lrs", "solve_and_extract"),
    ("lrs", "solve_relaxation"),
    ("lpe", "execute_plan"),
    ("lpe", "_validate_before_mutation"),
    ("lpe", "_execute"),
)


# ---------------------------------------------------------------------------
# Workload
# ---------------------------------------------------------------------------


def make_workload(*, seed, num_requests, rate=None, interval=None,
                  prompt_range=DEFAULT_PROMPT_RANGE,
                  output_range=DEFAULT_OUTPUT_RANGE):
    """Deterministic request list. Exactly one of ``rate`` (Poisson,
    requests per second) or ``interval`` (fixed spacing, seconds) is set.
    Lengths are uniform over the inclusive ranges. The first arrival is at
    offset 0."""
    import numpy as np
    check((rate is None) != (interval is None),
          "set exactly one of rate or interval")
    check(num_requests > 0, "num_requests must be positive")
    check(1 <= prompt_range[0] <= prompt_range[1]
          and 1 <= output_range[0] <= output_range[1], "bad length ranges")
    rng = np.random.default_rng(seed)
    if rate is not None:
        check(rate > 0, "rate must be positive")
        gaps = rng.exponential(1.0 / rate, num_requests - 1)
    else:
        check(interval >= 0, "interval must be non-negative")
        gaps = np.full(num_requests - 1, float(interval))
    offsets = [0.0] + [float(x) for x in np.cumsum(gaps)]
    prompts = rng.integers(prompt_range[0], prompt_range[1] + 1, num_requests)
    outputs = rng.integers(output_range[0], output_range[1] + 1, num_requests)
    requests = []
    for i in range(num_requests):
        ids = rng.integers(*TOKEN_ID_RANGE, int(prompts[i]))
        requests.append(dict(name=f"r{i:04d}", arrival_offset=offsets[i],
                             prompt_len=int(prompts[i]),
                             max_tokens=int(outputs[i]),
                             prompt_token_ids=[int(t) for t in ids]))
    return dict(seed=seed, num_requests=num_requests, rate=rate,
                interval=interval, prompt_range=list(prompt_range),
                output_range=list(output_range), requests=requests)


def assign_targets(workload, *, groups=None, ttft_range=None,
                   tbt_range=None):
    """A copy of ``workload`` whose requests carry ``slo_class``,
    ``ttft_target``, and ``tbt_target``. ``groups`` is a list of
    ``(name, share, ttft, tbt)`` with shares summing to 1; otherwise both
    ranges are given and targets are independent log-uniform draws."""
    import numpy as np
    check((groups is None) == (ttft_range is not None)
          == (tbt_range is not None), "set target groups or both ranges")
    rng = np.random.default_rng(workload["seed"] + TARGET_SEED_OFFSET)
    n = len(workload["requests"])
    if groups is not None:
        check(abs(sum(g[1] for g in groups) - 1) < 1e-9
              and all(g[1] > 0 and g[2] > 0 and g[3] > 0 for g in groups)
              and len({g[0] for g in groups}) == len(groups),
              f"bad target groups {groups}")
        picks = rng.choice(len(groups), size=n, p=[g[1] for g in groups])
        targets = [(groups[i][0], float(groups[i][2]), float(groups[i][3]))
                   for i in picks]
        spec = dict(groups=[list(g) for g in groups])
    else:
        for low, high in (ttft_range, tbt_range):
            check(0 < low < high, "target ranges must be positive")
        logs = [np.log(ttft_range), np.log(tbt_range)]
        draws = [np.exp(rng.uniform(lo, hi, n)) for lo, hi in logs]
        low, high = logs[1]
        targets = []
        for ttft, tbt in zip(*draws):
            b = min(2, int(3 * (np.log(tbt) - low) / (high - low)))
            targets.append((TARGET_BINS[b], float(ttft), float(tbt)))
        spec = dict(ttft_range=list(ttft_range), tbt_range=list(tbt_range))
    requests = [dict(r, slo_class=c, ttft_target=a, tbt_target=b)
                for r, (c, a, b) in zip(workload["requests"], targets)]
    return dict(workload, target_spec=spec, requests=requests)


def workload_hash(workload):
    text = json.dumps(workload, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(text.encode()).hexdigest()


# ---------------------------------------------------------------------------
# Policy configuration and LP coefficients
# ---------------------------------------------------------------------------


def policy_config(policy, *, chunk_size, max_num_seqs,
                  prompt_tokens_per_decode=None, boost=True,
                  schedule_delay=0.0, discard_penalty_per_token=0.0,
                  age_order_step=0.0, reserve_blocks_per_resident=0.0,
                  validation_reuse=True, slo_policy=None, slai_offset=None,
                  slai_fcfs=None):
    """The matched limits of one run. Unsupported combinations fail.
    ``schedule_delay`` (seconds) adds a busy wait after every nonempty
    ``schedule()`` call: the overhead-matched control.
    ``discard_penalty_per_token`` is ``kappa`` in the LP eviction penalty
    ``1 + kappa * L_i`` (P07 family). ``age_order_step`` is the LP
    oldest-first step ``eps``; ``reserve_blocks_per_resident`` is the
    admission reserve ``r`` of both policies (module docstring).
    ``validation_reuse`` False makes the LP planner revalidate its problem at
    every stage, as before the reuse (planning-time control)."""
    check(policy in POLICIES, f"unknown policy {policy!r}")
    check(isinstance(schedule_delay, (int, float)) and schedule_delay >= 0,
          "schedule_delay must be non-negative")
    kappa = discard_penalty_per_token
    check(isinstance(kappa, (int, float)) and not isinstance(kappa, bool)
          and kappa >= 0, "discard_penalty_per_token must be non-negative")
    for name, value in (("age_order_step", age_order_step),
                        ("reserve_blocks_per_resident",
                         reserve_blocks_per_resident)):
        check(isinstance(value, (int, float)) and not isinstance(value, bool)
              and value >= 0, f"{name} must be non-negative")
    check(isinstance(chunk_size, int) and chunk_size > 0, "chunk_size")
    check(isinstance(max_num_seqs, int) and 0 < max_num_seqs < chunk_size,
          f"max_num_seqs ({max_num_seqs}) must be positive and below "
          f"chunk_size ({chunk_size}) so Sarathi stays within its budget")
    check(policy == "slai" or (slai_offset is None and slai_fcfs is None),
          "SLAI options apply only to SLAI")
    check(policy == "lp" or slo_policy is None,
          "slo_policy applies only to the LP scheduler")
    config = dict(policy=policy, chunk_size=chunk_size,
                  max_num_seqs=max_num_seqs,
                  schedule_delay_seconds=float(schedule_delay),
                  reserve_blocks_per_resident=float(
                      reserve_blocks_per_resident))
    if policy != "lp":
        check(prompt_tokens_per_decode is None and boost and kappa == 0
              and age_order_step == 0 and validation_reuse,
              "LP options do not apply to Sarathi or SLAI")
    if policy == "sarathi":
        config.update(fcfs=True, enable_dynamic_chunking_schedule=False)
    elif policy == "slai":
        check(isinstance(slai_offset, (int, float)) and slai_offset > 0
              and isinstance(slai_fcfs, bool),
              "SLAI needs a positive slai_offset and slai_fcfs")
        check(reserve_blocks_per_resident == 0,
              "the reserve counts scheduler.running, which SLAI limits to "
              "the last batch")
        config.update(slai_offset=slai_offset, slai_fcfs=slai_fcfs)
    elif slo_policy is not None:
        check(prompt_tokens_per_decode is None and boost and kappa == 0
              and age_order_step == 0,
              "slo_policy replaces the fixed-load coefficient options")
        config.update(b_max=chunk_size, c_max=chunk_size, s_max=max_num_seqs,
                      slo_policy=dataclasses.asdict(
                          slo.SloPolicy(**slo_policy)),
                      validation_reuse=bool(validation_reuse))
    else:
        q = prompt_tokens_per_decode
        check(isinstance(q, (int, float)) and not isinstance(q, bool)
              and q > 0, "LP needs a positive prompt_tokens_per_decode")
        config.update(b_max=chunk_size, c_max=chunk_size, s_max=max_num_seqs,
                      prompt_tokens_per_decode=float(q),
                      decode_weight=float(q) / chunk_size, boost=bool(boost),
                      batch_forecast=0.0, preemption_penalty=1.0,
                      discard_penalty_per_token=float(kappa),
                      age_order_step=float(age_order_step),
                      validation_reuse=bool(validation_reuse))
    return config


def discarded_tokens(request):
    """``L_i`` of P07: computed context tokens lost by evicting ``request``
    now. Prompt tokens processed for a partial prefill; for a request whose
    prompt is done, the prompt plus outputs except the latest, which has not
    yet been fed back as input."""
    if request.prompt_processing_finished:
        return request.prompt_len + max(request.output_len - 1, 0)
    return request.prompt_tokens_processed


def arrival_ranks(captured):
    """``k_i`` of the oldest-first step: the number of captured (arrived,
    unfinished) requests that arrived after request ``i``, by arrival time
    and then sequence ID. 0 is the newest."""
    order = sorted(captured.requests,
                   key=lambda r: (r.arrival_time, r.raw_seq_id))
    n = len(order)
    return {r.raw_seq_id: n - 1 - pos for pos, r in enumerate(order)}


def fixed_load_utility(captured, request, *, timing, b_max, c_max,
                       decode_weight, boost, discard_penalty_per_token=0.0,
                       age_order_step=0.0, rank_cache=None):
    """Study coefficient policy: decode ``decode_weight * boost``, prompt
    token ``boost / K * (1 + eps * k_i)``, penalty ``1 + kappa * L_i`` (0 for
    an ineligible term). With ``boost`` False the boost is 1; ``eps`` is
    ``age_order_step`` and ``k_i`` is ``arrival_ranks``. ``rank_cache`` (a
    dict) memoizes the ranks per snapshot. Reads only immutable inputs."""
    import lpserve_state_mapping as lsm
    if boost:
        base = lsm.soft_slo_timed_utility(
            captured, request, timing=timing, batch_forecast=0.0,
            b_max=b_max, c_max=c_max)
    else:
        base = lsm.soft_slo_untimed_utility(captured, request, b_max=b_max,
                                            c_max=c_max)
    penalty = base.preemption_penalty
    if penalty > 0:
        penalty += discard_penalty_per_token * discarded_tokens(request)
    prefill = base.prefill_token_utility
    if age_order_step and prefill > 0:
        cache = {} if rank_cache is None else rank_cache
        ranks = cache.get(captured.snapshot_id)
        if ranks is None:
            check(age_order_step * (len(captured.requests) - 1) < 1,
                  f"age_order_step {age_order_step} with "
                  f"{len(captured.requests)} requests gives a reward "
                  "spread of 2 or more")
            ranks = cache[captured.snapshot_id] = arrival_ranks(captured)
        prefill *= 1 + age_order_step * ranks[request.raw_seq_id]
    return lsm.RequestUtility(
        decode_utility=base.decode_utility * decode_weight,
        prefill_token_utility=prefill,
        preemption_penalty=penalty)


def timing_inputs(clock, now):
    """Timing copies of the arrived, unfinished registered requests."""
    import lpserve_state_mapping as lsm
    return MappingProxyType({
        sid: lsm.RequestTiming(
            raw_seq_id=sid, slo_class=r["slo_class"],
            ttft_target=r["ttft_target"], tbt_target=r["tbt_target"],
            priority=r["priority"], arrival_time=r["arrival_time"],
            last_visible=r["last_visible"])
        for sid, r in clock.requests.items()
        if r["finish_time"] is None and r["arrival_time"] <= now})


# ---------------------------------------------------------------------------
# Scheduling-time recorder
# ---------------------------------------------------------------------------


class SchedulingRecorder:
    """Times ``scheduler.schedule()`` for either policy. For the LP
    scheduler it also installs the coefficient hook and times the stage
    functions. ``close`` restores everything it replaced."""

    def __init__(self, scheduler, config, clock):
        self.current = None
        self.durations = slo.BatchDurations()
        self.keep_problem = False
        self._restore = []
        native_schedule = scheduler.schedule
        delay = config.get("schedule_delay_seconds", 0.0)
        reserve = config.get("reserve_blocks_per_resident", 0.0)
        manager = scheduler.block_manager
        base_watermark = manager.watermark_blocks
        if reserve:
            self._set(manager, "watermark_blocks", base_watermark)

        def schedule():
            start = time.perf_counter()
            outputs = None
            if reserve:
                # Shared admission reserve: read by Sarathi's can_allocate
                # and by the LP mapper and precommit validation alike.
                manager.watermark_blocks = base_watermark + int(
                    reserve * len(scheduler.running))
            if self.current is not None:
                self.current["watermark_blocks"] = manager.watermark_blocks
            try:
                outputs = native_schedule()
                if delay and outputs.scheduled_seq_metadata_list:
                    # Busy wait: CPU-bound like LP planning, on the
                    # critical path after the decision is made.
                    native_end = time.perf_counter()
                    while time.perf_counter() - native_end < delay:
                        pass
                    if self.current is not None:
                        self.current["added_delay_seconds"] = (
                            time.perf_counter() - native_end)
                return outputs
            finally:
                if self.current is not None:
                    self.current["schedule_seconds"] = (
                        time.perf_counter() - start)
                    self.current["outputs"] = outputs
        self._set(scheduler, "schedule", schedule)
        if config["policy"] != "lp":
            return
        import lp_relaxation_scheduler as lrs
        import lpserve_plan_execution as lpe
        import lpserve_state_mapping as lsm
        modules = dict(lsm=lsm, lrs=lrs, lpe=lpe)

        slo_policy = (slo.SloPolicy(**config["slo_policy"])
                      if config.get("slo_policy") else None)

        def slo_hook():
            start = time.perf_counter()
            timing = timing_inputs(clock, time.monotonic())
            mean_batch = self.durations.mean(slo_policy.batch_estimate)
            policy = slo.coefficient_policy(
                slo_policy, timing, b_max=config["b_max"],
                c_max=config["c_max"], mean_batch=mean_batch)
            if self.current is not None:
                self.current["mean_batch"] = mean_batch
                self.current["timing"] = timing
            self._add("coefficient_hook", time.perf_counter() - start)
            return policy

        def hook():
            start = time.perf_counter()
            timing = timing_inputs(clock, time.monotonic())
            if self.current is not None:
                self.current["timing"] = timing
            policy = functools.partial(
                fixed_load_utility, timing=timing, b_max=config["b_max"],
                c_max=config["c_max"], decode_weight=config["decode_weight"],
                boost=config["boost"],
                discard_penalty_per_token=config.get(
                    "discard_penalty_per_token", 0.0),
                age_order_step=config.get("age_order_step", 0.0),
                rank_cache={})
            self._add("coefficient_hook", time.perf_counter() - start)
            return policy
        self._set(scheduler, "_coefficient_policy",
                  hook if slo_policy is None else slo_hook)
        if not config.get("validation_reuse", True):
            native_validate = lrs.validate_problem

            def validate_without_reuse(problem, **options):
                lrs._last_validated = None
                return native_validate(problem, **options)
            self._set(lrs, "validate_problem", validate_without_reuse)
        for module, name in LP_STAGE_FUNCTIONS:
            self._time(modules[module], name)

    def _set(self, owner, name, value):
        had = name in vars(owner)
        self._restore.append((owner, name, had, vars(owner).get(name)))
        setattr(owner, name, value)

    def _add(self, name, seconds):
        if self.current is not None:
            stages = self.current["stages"]
            stages[name] = stages.get(name, 0.0) + seconds

    def _time(self, owner, name):
        native = getattr(owner, name)

        def wrapper(*args, **kwargs):
            start = time.perf_counter()
            result = native(*args, **kwargs)
            self._add(name, time.perf_counter() - start)
            if (name == "map_scheduler_state" and self.keep_problem
                    and self.current is not None):
                self.current["problem"] = getattr(result, "lp_problem", None)
                self.current["snapshot"] = result
            return result
        self._set(owner, name, wrapper)

    def begin(self, keep_problem=False):
        self.keep_problem = keep_problem
        self.current = dict(schedule_seconds=None, stages={}, problem=None,
                            outputs=None, added_delay_seconds=0.0,
                            watermark_blocks=None, snapshot=None,
                            timing=None, mean_batch=None)

    def end(self):
        record, self.current = self.current, None
        return record

    def close(self):
        for owner, name, had, value in reversed(self._restore):
            if had:
                setattr(owner, name, value)
            else:
                delattr(owner, name)
        del self._restore[:]


def lp_breakdown(stages):
    """Planning time by responsibility (seconds) from one decision's stage
    sums. Nested stages are subtracted from their callers."""
    g = stages.get
    return dict(
        state_capture=g("capture_scheduler_state", 0.0),
        reward_calculation=(g("coefficient_hook", 0.0)
                            + g("construct_coefficients", 0.0)),
        problem_build=g("build_state_snapshot", 0.0),
        mapping_other=(g("map_scheduler_state", 0.0)
                       - g("capture_scheduler_state", 0.0)
                       - g("construct_coefficients", 0.0)
                       - g("build_state_snapshot", 0.0)),
        solve=g("solve_relaxation", 0.0),
        whole_action_selection=(g("solve_and_extract", 0.0)
                                - g("solve_relaxation", 0.0)),
        precommit_validation=g("_validate_before_mutation", 0.0),
        plan_application=g("_execute", 0.0),
    )


# ---------------------------------------------------------------------------
# Run loop
# ---------------------------------------------------------------------------


def has_unfinished(scheduler):
    """Unfinished work of any policy. Native SLAI keeps only the last batch
    in ``running`` and queues its other residents separately."""
    return bool(scheduler.has_unfinished_seqs()
                or getattr(scheduler, "decode_queue", None)
                or getattr(scheduler, "paused_prefills", None))


def run_workload(engine, config, workload, targets, *, label,
                 drain_seconds=DEFAULT_DRAIN_SECONDS, worker_state=None,
                 save_problems_every=0):
    """Serve ``workload`` once. Requests are added when their arrival time
    passes. Stops when every request has finished, or at the drain limit
    (last arrival plus ``drain_seconds``). Returns the run record; a failure
    is recorded in it, not raised."""
    from sarathi.core.datatypes.sampling_params import SamplingParams
    scheduler = engine.scheduler
    seq_map = engine.seq_manager.seq_map
    total_blocks = scheduler.block_manager.num_total_gpu_blocks
    check(not scheduler.waiting and not scheduler.running and not seq_map
          and scheduler.block_manager.get_num_free_gpu_blocks()
          == total_blocks, f"{label}: engine is not empty at start")
    if worker_state is not None:
        start_state = worker_state()
        check(start_state["seqs"] == {} and start_state["block_tables"] == {},
              f"{label}: worker not empty at start")
    ttft_target, tbt_target = targets
    clock = pilot.OutputClock()
    recorder = SchedulingRecorder(scheduler, config, clock)
    requests = workload["requests"]
    run = dict(label=label, steps=[], stop_reason=None, failure=None,
               cohort=[], total_blocks=total_blocks)
    try:
        t0 = time.monotonic() + START_DELAY_SECONDS
        cutoff = t0 + requests[-1]["arrival_offset"] + drain_seconds
        clock.cutoff = cutoff
        run.update(t0=t0, cutoff=cutoff)
        next_request, index, lp_decisions = 0, 0, 0
        while True:
            now = time.monotonic()
            while (next_request < len(requests)
                   and t0 + requests[next_request]["arrival_offset"] <= now):
                r = requests[next_request]
                arrival = t0 + r["arrival_offset"]
                before = set(seq_map)
                engine.add_request(
                    prompt=None, prompt_token_ids=list(r["prompt_token_ids"]),
                    sampling_params=SamplingParams(
                        temperature=pilot.TEMPERATURE,
                        max_tokens=r["max_tokens"],
                        ignore_eos=pilot.IGNORE_EOS, stop=None),
                    arrival_time=arrival,
                    time_between_tokens=r.get("tbt_target", tbt_target))
                added = set(seq_map) - before
                check(len(added) == 1, f"{label}: registration of {r['name']}")
                sid = added.pop()
                clock.register(seq_map[sid], r["name"],
                               r.get("slo_class", SLO_CLASS),
                               r.get("ttft_target", ttft_target),
                               r.get("tbt_target", tbt_target), PRIORITY)
                run["cohort"].append(dict(
                    seq_id=sid, name=r["name"], arrival_time=arrival,
                    registered_at=time.monotonic(), prompt_len=r["prompt_len"],
                    max_tokens=r["max_tokens"]))
                next_request += 1
            if (next_request == len(requests)
                    and not has_unfinished(scheduler)):
                run["stop_reason"] = "drained"
                break
            if now >= cutoff:
                run["stop_reason"] = "drain_limit"
                break
            if not has_unfinished(scheduler):
                wake = min(t0 + requests[next_request]["arrival_offset"],
                           cutoff)
                time.sleep(max(0.0, wake - time.monotonic()))
                continue
            keep = (config["policy"] == "lp" and save_problems_every > 0
                    and lp_decisions % save_problems_every == 0)
            recorder.begin(keep_problem=keep)
            engine.validation_sampler_outputs = None
            started = time.monotonic()
            try:
                step_outputs = engine.step()
                returned = time.monotonic()
            except BaseException:
                run["failed_step"] = dict(index=index, started=started,
                                          record=_timing_record(
                                              recorder.end()))
                raise
            record = recorder.end()
            outputs = [(o.seq_id, list(o.token_ids), o.finished)
                       for o in step_outputs]
            emitted = record["outputs"]
            check(emitted is not None, f"{label} decision {index}: "
                  "schedule() was not called exactly once")
            scheduled = [(m.seq_id, m.prompt_chunk_len)
                         for m in emitted.scheduled_seq_metadata_list]
            preempted = list(emitted.preempted_seq_ids)
            step = dict(index=index, started=started, returned=returned,
                        scheduled=scheduled, preempted=preempted,
                        free_blocks=(scheduler.block_manager
                                     .get_num_free_gpu_blocks()),
                        added_delay_seconds=record["added_delay_seconds"],
                        watermark_blocks=record["watermark_blocks"],
                        # Context length of each victim (prompt plus
                        # outputs, merged by recomputation).
                        victim_context={
                            sid: clock.requests[sid]["seq"].get_len()
                            for sid in preempted},
                        **_timing_record(record))
            if record["problem"] is not None:
                step["lp_problem"] = to_jsonable(record["problem"])
                step["snapshot"] = to_jsonable({
                    k: v for k, v in vars(record["snapshot"]).items()
                    if k != "lp_problem"})
                step["timing"] = {str(k): to_jsonable(v)
                                  for k, v in record["timing"].items()}
                step["mean_batch"] = record["mean_batch"]
            if config["policy"] == "lp" and scheduled:
                lp_decisions += 1
            if scheduled:
                prefill_tokens = sum(chunk for _, chunk in scheduled)
                recorder.durations.observe(
                    returned - started, prefill_tokens=prefill_tokens,
                    tokens=prefill_tokens + sum(
                        chunk == 0 for _, chunk in scheduled),
                    budget=config["chunk_size"])
            step["events"] = len(clock.observe(
                returned, index, scheduled, preempted,
                engine.validation_sampler_outputs, outputs))
            run["steps"].append(step)
            index += 1
    except BaseException as err:
        run["failure"] = dict(type=type(err).__name__, message=str(err),
                              traceback=traceback.format_exc())
        for name in ("stage", "category", "reason"):
            if hasattr(err, name):
                run["failure"][name] = getattr(err, name)
    finally:
        recorder.close()
        run["clock"] = clock
    try:
        run["final_central"] = central_state(scheduler, seq_map)
        if worker_state is not None:
            run["final_worker"] = worker_state()
    except BaseException as err:  # keep the original failure visible
        run["probe_failure"] = repr(err)
    return run


def _timing_record(record):
    out = dict(schedule_seconds=record["schedule_seconds"],
               stages=dict(record["stages"]))
    if record["stages"]:
        out["lp_breakdown"] = lp_breakdown(record["stages"])
    return out


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------


def _stats(values):
    values = [v for v in values if v is not None]
    if not values:
        return None
    return dict(count=len(values), total=sum(values),
                mean=statistics.fmean(values),
                median=statistics.median(values),
                p99=pilot.nearest_rank(values, 0.99), max=max(values))


def tail_metrics(rows, cutoff):
    """Observed TTFT percentiles and the per-stream largest gap between
    verified tokens (events after ``cutoff`` excluded)."""
    ttft, max_gap = [], []
    for r in rows:
        within = [t for t in r["event_times"] if t <= cutoff]
        if within:
            ttft.append(within[0] - r["arrival_time"])
        gaps = [b - a for a, b in zip(within, within[1:])]
        if gaps:
            max_gap.append(max(gaps))

    def pct(values):
        if not values:
            return None
        return {f"p{int(q * 100)}": pilot.nearest_rank(values, q)
                for q in (0.5, 0.9, 0.99)} | dict(max=max(values))
    return dict(ttft_seconds=pct(ttft), stream_max_gap_seconds=pct(max_gap),
                ttft_by_arrival_quarter=ttft_by_arrival_quarter(rows, cutoff))


def decode_service(run):
    """Decode omissions and useful output rate. A stream is ready from the
    step after its prompt completes (or completes again after an eviction)
    until it finishes. An omission is a ready stream left out of a nonempty
    batch."""
    clock = run["clock"]
    left = {c["seq_id"]: c["prompt_len"] for c in run["cohort"]}
    outputs = {c["seq_id"]: 0 for c in run["cohort"]}
    total = {c["seq_id"]: c["max_tokens"] for c in run["cohort"]}
    ready, by_class = set(), {}
    batches_with = opportunities = omitted = 0
    for s in run["steps"]:
        for sid in s["preempted"]:
            # Recomputation merges the outputs into the prompt.
            ready.discard(sid)
            left[sid] = s["victim_context"][sid]
        if not s["scheduled"]:
            continue
        decoded = {sid for sid, chunk in s["scheduled"] if chunk == 0}
        opportunities += len(ready)
        skipped = ready - decoded
        omitted += len(skipped)
        batches_with += bool(skipped)
        for sid in ready:
            row = by_class.setdefault(
                clock.requests[sid]["slo_class"], [0, 0])
            row[0] += 1
            row[1] += sid in skipped
        for sid, chunk in s["scheduled"]:
            if chunk == 0:
                outputs[sid] += 1
                if outputs[sid] >= total[sid]:
                    ready.discard(sid)
            else:
                left[sid] -= chunk
                if left[sid] == 0:
                    ready.add(sid)
    times = [e["time"] for e in clock.events]
    span = max(times) - run["t0"] if times else None
    return dict(
        opportunities=opportunities, omissions=omitted,
        batches_with_omission=batches_with,
        omission_share_by_class={c: o / n for c, (n, o)
                                 in sorted(by_class.items())},
        output_tokens=len(times), span_seconds=span,
        output_tokens_per_second=len(times) / span if span else None)


def ttft_by_arrival_quarter(rows, cutoff):
    """Split the requests into four arrival-order groups of near-equal size
    (stability check: TTFT should not grow through the run). Each group
    reports its observed median TTFT, the number of requests, and the number
    without a first token by ``cutoff``."""
    order = sorted(rows, key=lambda r: (r["arrival_time"], r["name"]))
    n = len(order)
    quarters = []
    for q in range(4):
        group = order[q * n // 4:(q + 1) * n // 4]
        ttft = []
        for r in group:
            first = next((t for t in r["event_times"] if t <= cutoff), None)
            if first is not None:
                ttft.append(first - r["arrival_time"])
        quarters.append(dict(
            requests=len(group), unobserved=len(group) - len(ttft),
            median=statistics.median(ttft) if ttft else None))
    return quarters


def analyze_run(run, config):
    """Service, batch-mix, scheduling-time, and memory summaries."""
    clock = run["clock"]
    rows = [dict(name=r["name"], slo_class=r["slo_class"],
                 arrival_time=r["arrival_time"], ttft_target=r["ttft_target"],
                 tbt_target=r["tbt_target"], event_times=list(r["event_times"]),
                 finish_time=r["finish_time"])
            for r in clock.requests.values()]
    latency = pilot.latency_metrics(rows, run["cutoff"])
    chunk = config["chunk_size"]
    nonempty = [s for s in run["steps"] if s["scheduled"]]
    batches = []
    for s in nonempty:
        prefill = sum(c for _, c in s["scheduled"] if c > 0)
        decodes = sum(1 for _, c in s["scheduled"] if c == 0)
        batches.append(dict(tokens=prefill + decodes, prefill=prefill,
                            decodes=decodes,
                            seconds=s["returned"] - s["started"]))
    full = [b for b in batches if b["tokens"] >= chunk]
    mixed = [b for b in batches if b["prefill"] and b["decodes"]]
    full_mixed = [b for b in full if b["prefill"] and b["decodes"]]
    decode_only = [b for b in batches if not b["prefill"]]
    n = len(batches)
    lp = None
    if config["policy"] == "lp":
        parts = [s["lp_breakdown"] for s in nonempty if "lp_breakdown" in s]
        lp = {k: _stats([p[k] for p in parts]) for k in
              (parts[0] if parts else {})}
    schedule = [s["schedule_seconds"] for s in run["steps"]]
    wall = (run["steps"][-1]["returned"] - run["steps"][0]["started"]
            if run["steps"] else None)
    preemptions = sum(len(s["preempted"]) for s in run["steps"])
    pressure = memory_and_pressure(run)
    finished = sum(r["finish_time"] is not None
                   for r in clock.requests.values())
    return dict(
        stop_reason=run["stop_reason"], failure=run["failure"],
        offered=len(run["cohort"]), finished=finished,
        unfinished=len(run["cohort"]) - finished, preemptions=preemptions,
        decisions=len(run["steps"]), empty_decisions=len(run["steps"]) - n,
        latency_by_class=latency["by_class"],
        tail=tail_metrics(rows, run["cutoff"]),
        tail_by_class={c: tail_metrics([r for r in rows
                                        if r["slo_class"] == c],
                                       run["cutoff"])
                       for c in sorted({r["slo_class"] for r in rows})},
        decode_service=decode_service(run),
        watermark_blocks=_stats([s.get("watermark_blocks")
                                 for s in run["steps"]]),
        events_after_cutoff=len(latency["events_after_cutoff"]),
        batch_mix=dict(
            nonempty=n,
            share_full=len(full) / n if n else None,
            share_mixed=len(mixed) / n if n else None,
            share_full_and_mixed=len(full_mixed) / n if n else None,
            full_batch_seconds=_stats([b["seconds"] for b in full]),
            decode_only_batch_seconds=_stats(
                [b["seconds"] for b in decode_only]),
            batch_seconds=_stats([b["seconds"] for b in batches])),
        scheduling_seconds=_stats(schedule),
        nonempty_scheduling_seconds=_stats(
            [s["schedule_seconds"] for s in nonempty]),
        scheduling_share_of_wall=(sum(v for v in schedule if v) / wall
                                  if wall else None),
        lp_breakdown_seconds=lp,
        added_delay_seconds=_stats([s.get("added_delay_seconds")
                                    for s in nonempty]),
        memory_and_pressure=pressure,
        per_request=latency["per_request"])


def memory_and_pressure(run):
    """Peak cache use, repeated prompt work, resumption after preemption,
    and verified output counts that differ from the requested limit."""
    clock = run["clock"]
    cohort = {c["seq_id"]: c for c in run["cohort"]}
    free = [s["free_blocks"] for s in run["steps"] if "free_blocks" in s]
    executed = {}
    for s in run["steps"]:
        for sid, chunk in s["scheduled"]:
            executed[sid] = executed.get(sid, 0) + chunk
    repeated = {sid: n - cohort[sid]["prompt_len"]
                for sid, n in executed.items()
                if n > cohort[sid]["prompt_len"]}
    resumes, readmits, contexts, after_output = [], [], [], 0
    per_request = {}
    steps = run["steps"]
    for i, s in enumerate(steps):
        for sid in s["preempted"]:
            per_request[sid] = per_request.get(sid, 0) + 1
            times = clock.requests[sid]["event_times"]
            if any(t <= s["started"] for t in times):
                after_output += 1
            later = [t for t in times if t > s["returned"]]
            resumes.append(later[0] - s["returned"] if later else None)
            back = next((t["started"] for t in steps[i + 1:]
                         if any(x == sid for x, _ in t["scheduled"])), None)
            readmits.append(back - s["returned"] if back is not None
                            else None)
            if sid in s.get("victim_context", {}):
                contexts.append(s["victim_context"][sid])
    mismatched = [
        dict(name=r["name"], verified=len(r["event_times"]),
             requested=cohort[sid]["max_tokens"])
        for sid, r in clock.requests.items()
        if r["finish_time"] is not None
        and len(r["event_times"]) != cohort[sid]["max_tokens"]]
    return dict(
        total_blocks=run["total_blocks"],
        peak_used_blocks=(run["total_blocks"] - min(free)) if free else None,
        preemptions=len(resumes), preemptions_after_output=after_output,
        preempted_requests=len({sid for s in run["steps"]
                                for sid in s["preempted"]}),
        repeated_prefill_tokens=sum(repeated.values()),
        requests_with_repeated_work=len(repeated),
        max_preemptions_per_request=max(per_request.values(), default=0),
        victim_context_tokens=_stats(contexts),
        preemption_to_readmission_seconds=_stats(readmits),
        resume_to_next_token_seconds=_stats(resumes),
        never_resumed=sum(r is None for r in resumes),
        output_count_mismatches=mismatched)


def run_record(run):
    """JSON record of a run's raw steps, cohort, and verified events."""
    clock = run["clock"]
    return dict(
        {k: v for k, v in run.items() if k != "clock"},
        requests=[dict({k: v for k, v in r.items() if k != "seq"}, seq_id=sid)
                  for sid, r in clock.requests.items()],
        events=clock.events)


# ---------------------------------------------------------------------------
# Engines
# ---------------------------------------------------------------------------


def engine_args(config, model_path, metrics_dir, max_model_len=MAX_MODEL_LEN):
    from lp_relaxation_scheduler import NumericalPolicy
    from sarathi.engine.arg_utils import EngineArgs
    common = dict(
        model=str(model_path), tokenizer=str(model_path),
        tokenizer_mode=pilot.TOKENIZER_MODE,
        trust_remote_code=pilot.TRUST_REMOTE_CODE,
        load_format=pilot.LOAD_FORMAT, dtype=pilot.DTYPE, seed=pilot.SEED,
        pipeline_parallel_size=1, tensor_parallel_size=1,
        block_size=pilot.BLOCK_SIZE,
        gpu_memory_utilization=pilot.GPU_MEMORY_UTILIZATION,
        max_model_len=max_model_len, max_num_seqs=config["max_num_seqs"],
        write_metrics=True, output_dir=str(metrics_dir),
        enable_op_level_metrics=False, enable_cpu_op_level_metrics=False,
        enable_chrome_trace=False, enable_request_outputs=False,
        keep_individual_batch_metrics=True,
        attention_backend=pilot.ATTENTION_BACKEND)
    if config["policy"] == "sarathi":
        return EngineArgs(
            scheduler_type="sarathi", chunk_size=config["chunk_size"],
            fcfs=config["fcfs"],
            enable_dynamic_chunking_schedule=config[
                "enable_dynamic_chunking_schedule"], **common)
    if config["policy"] == "slai":
        # Every request carries its own gap target. The default is used only
        # by a request without one, which this driver never submits.
        return EngineArgs(
            scheduler_type="slai_scheduler",
            token_budget=config["chunk_size"], fcfs=config["slai_fcfs"],
            fixed_offset=True,
            below_memory_limit_offset=config["slai_offset"],
            above_memory_limit_offset=config["slai_offset"],
            memory_limit=0.96, user_priority=False,
            time_between_tokens=1.0,
            limit_total_decodes=config["max_num_seqs"], **common)
    return EngineArgs(
        scheduler_type="lp", lp_b_max=config["b_max"],
        lp_c_max=config["c_max"], lp_s_max=config["s_max"],
        lp_decode_utility=CONFIGURED_TRIPLE["decode_utility"],
        lp_prefill_token_utility=CONFIGURED_TRIPLE["prefill_token_utility"],
        lp_preemption_penalty=CONFIGURED_TRIPLE["preemption_penalty"],
        lp_numerical_policy=NumericalPolicy(**pilot.NUMERICAL_POLICY_FIELDS),
        **common)


def cpu_configs(config, tmp, max_model_len=MAX_MODEL_LEN):
    """Native engine configurations with model metadata mocked (CPU)."""
    from sarathi.engine import arg_utils
    model_config = mock.Mock()
    model_config.get_max_model_len.return_value = max_model_len
    model_config.get_total_num_layers.return_value = 2
    with mock.patch.object(arg_utils, "ModelConfig",
                           return_value=model_config):
        return engine_args(config, Path(tmp) / "model", Path(tmp) / "metrics",
                           max_model_len).create_engine_configs()


class _DiscardingSeries:
    def __getitem__(self, name):
        return self

    def put(self, *args):
        pass


class _CpuMetrics(pilot._NullMetrics):
    """The engine also records queue sizes for a scheduler that reports them
    (native SLAI), through an indexed time series."""

    completion_metrics_time_series = _DiscardingSeries()


def build_cpu_engine(config, num_gpu_blocks, max_model_len=MAX_MODEL_LEN,
                     sampler=pilot.distinct_sampler):
    """The pilot's CPU engine for either scheduler: native central
    scheduler, engine sequence manager, and single-stage step/completion
    path; a worker sequence manager replays copies; synthetic samples."""
    from sarathi.core.datatypes.sequence import SamplerOutput
    from sarathi.core.scheduler.scheduler_registry import SchedulerRegistry
    from sarathi.core.sequence_manager.engine_sequence_manager import (
        EngineSequenceManager)
    from sarathi.core.sequence_manager.worker_sequence_manager import (
        WorkerSequenceManager)
    from sarathi.engine.base_llm_engine import BaseLLMEngine
    from sarathi.metrics.metrics_store import MetricsStore
    from sarathi.utils import Counter
    from sarathi.utils.singleton import Singleton

    if MetricsStore not in Singleton._instances:
        MetricsStore(None)

    class _NoTextSequenceManager(EngineSequenceManager):
        def __init__(self):
            super().__init__(tokenizer=None)

        def _decode_seq(self, seq):
            pass

    class CpuEngine(BaseLLMEngine):
        validation_sampler_outputs = None

        def __init__(self):  # no model, Ray worker, or GPU
            with tempfile.TemporaryDirectory() as tmp:
                configs = cpu_configs(config, tmp, max_model_len)
            (self.model_config, self.cache_config, self.parallel_config,
             self.scheduler_config, self.metrics_config) = configs
            self.cache_config.num_gpu_blocks = num_gpu_blocks
            self.tokenizer = mock.Mock(eos_token_id=2)
            self.seq_manager = _NoTextSequenceManager()
            self.seq_counter = Counter()
            self.metrics_store = _CpuMetrics()
            self.scheduler = SchedulerRegistry.get(
                self.scheduler_config.type, self.scheduler_config,
                self.cache_config)
            self._scheduler_timer = contextlib.nullcontext()
            self._process_model_outputs_timer = contextlib.nullcontext()
            self.worker_seqs = WorkerSequenceManager(self.cache_config,
                                                     self.scheduler_config)
            self.worker_ops = []
            instrument_block_manager(self.worker_seqs.block_manager,
                                     self.worker_ops)
            self.worker_steps = 0

        def _run_workers(self, method, *args, get_all_outputs=False,
                         ignore_output=False, **kwargs):
            if method == "add_seq":
                self.worker_seqs.add_seq(copy.deepcopy(kwargs["seq"]))
                return None
            if method == "execute_model":
                outputs = kwargs["scheduler_outputs"]
                self.worker_seqs.on_schedule(outputs)
                samples = [SamplerOutput(m.seq_id,
                                         sampler(m.seq_id, self.worker_steps))
                           for m in outputs.scheduled_seq_metadata_list]
                self.worker_steps += 1
                self.worker_seqs.on_step_completed(outputs, samples)
                self.validation_sampler_outputs = [
                    [s.seq_id, s.output_token] for s in samples]
                return samples
            if method == adapted.WORKER_STATE_METHOD:
                state = worker_validation_state(self.worker_seqs,
                                                self.worker_ops)
                return [state] if get_all_outputs else state
            raise CheckFailure(f"CPU worker has no method {method!r}")

    return CpuEngine()


class ProfiledCapacity(CacheCapacitySelection):
    """Initializes the full profiled cache (no smaller pool is chosen)."""

    def __init__(self):
        super().__init__(chosen=None)

    def select(self, results):
        check(isinstance(results, list) and results
              and all(isinstance(r, int) for r in results),
              f"unexpected profiling result {results!r}")
        self.chosen = min(results)
        return super().select(results)


def worker_state_of(engine):
    states = engine._run_workers(adapted.WORKER_STATE_METHOD,
                                 get_all_outputs=True)
    check(len(states) == 1, f"expected one worker, got {len(states)}")
    return states[0]


# ---------------------------------------------------------------------------
# Process
# ---------------------------------------------------------------------------


def target_group(text):
    name, share, ttft, tbt = text.split(":")
    return (name, float(share), float(ttft), float(tbt))


def with_targets(args, workload):
    """The workload with per-request targets, if any were requested."""
    if args.target_group or args.ttft_range or args.tbt_range:
        return assign_targets(workload, groups=args.target_group,
                              ttft_range=args.ttft_range,
                              tbt_range=args.tbt_range)
    return workload


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--policy", required=True, choices=POLICIES)
    p.add_argument("--chunk-size", type=int, required=True)
    p.add_argument("--max-num-seqs", type=int, default=DEFAULT_MAX_NUM_SEQS)
    p.add_argument("--prompt-tokens-per-decode", type=float,
                   help="LP: prompt tokens one decode is worth (rho * K)")
    p.add_argument("--no-boost", action="store_true",
                   help="LP: boost fixed at 1")
    p.add_argument("--schedule-delay-ms", type=float, default=0.0,
                   help="busy wait after each nonempty schedule() "
                   "(overhead-matched control)")
    p.add_argument("--discard-penalty-per-token", type=float, default=0.0,
                   help="LP: kappa in the eviction penalty 1 + kappa * L_i")
    p.add_argument("--age-order-step", type=float, default=0.0,
                   help="LP: eps in the oldest-first prompt-token factor "
                   "1 + eps * k_i")
    p.add_argument("--reserve-blocks-per-resident", type=float, default=0.0,
                   help="both: admission watermark h + floor(r * residents)")
    p.add_argument("--no-validation-reuse", action="store_true",
                   help="LP: revalidate the problem at every stage "
                   "(planning-time control)")
    p.add_argument("--num-gpu-blocks", type=int,
                   help="GPU: initialize this many cache blocks instead of "
                   "the profiled capacity (cache-pressure diagnostic)")
    p.add_argument("--slo-policy", type=json.loads,
                   help="LP: JSON settings of slo_coefficients.SloPolicy")
    p.add_argument("--slai-offset", type=float,
                   help="SLAI: fixed offset in mean batch durations")
    p.add_argument("--slai-fcfs", action="store_true",
                   help="SLAI: first-come first-served admission (default: "
                   "shortest prompt first)")
    p.add_argument("--ttft-target", type=float, help="seconds")
    p.add_argument("--tbt-target", type=float, help="seconds")
    p.add_argument("--target-group", action="append", type=target_group,
                   help="NAME:SHARE:TTFT:TBT (repeat; shares sum to 1)")
    p.add_argument("--ttft-range", type=float, nargs=2)
    p.add_argument("--tbt-range", type=float, nargs=2)
    p.add_argument("--seed", type=int, required=True)
    arrivals = p.add_mutually_exclusive_group(required=True)
    arrivals.add_argument("--rate", type=float, help="Poisson requests/s")
    arrivals.add_argument("--interval", type=float,
                          help="fixed spacing in seconds")
    p.add_argument("--num-requests", type=int, default=DEFAULT_NUM_REQUESTS)
    p.add_argument("--prompt-range", type=int, nargs=2,
                   default=list(DEFAULT_PROMPT_RANGE))
    p.add_argument("--output-range", type=int, nargs=2,
                   default=list(DEFAULT_OUTPUT_RANGE))
    p.add_argument("--drain-seconds", type=float,
                   default=DEFAULT_DRAIN_SECONDS)
    p.add_argument("--warmup-requests", type=int,
                   default=DEFAULT_WARMUP_REQUESTS,
                   help="requests in the unmeasured warm-up run (0: none)")
    p.add_argument("--save-problems-every", type=int, default=0,
                   help="LP: keep every Nth decision's LP problem (0: none)")
    p.add_argument("--allow-preemption", action="store_true",
                   help="do not fail the run on preemption (cache-pressure "
                   "diagnostic)")
    p.add_argument("--cpu", action="store_true",
                   help="CPU engine with synthetic samples")
    p.add_argument("--cpu-blocks", type=int, default=4096,
                   help="cache blocks of the CPU engine")
    p.add_argument("--model-path", help="local TinyLlama snapshot (GPU)")
    p.add_argument("--output-dir", required=True)
    return p, p.parse_args(argv)


def main(argv=None):
    parser, args = parse_args(argv)
    if not args.cpu and not args.model_path:
        parser.error("--model-path is required without --cpu")
    common_targets = args.ttft_target is not None and (
        args.tbt_target is not None)
    varied = bool(args.target_group or (args.ttft_range and args.tbt_range))
    if common_targets == varied:
        parser.error("give --ttft-target and --tbt-target, or per-request "
                     "targets")
    out_dir = Path(args.output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    if (out_dir / "summary.json").exists():
        parser.error(f"{out_dir} already holds run artifacts")
    os.environ["HF_HUB_OFFLINE"] = "1"
    os.environ["TRANSFORMERS_OFFLINE"] = "1"
    summary = dict(validation_passed=False, argv=sys.argv, cpu=args.cpu,
                   failure=None, driver_sha256=pilot.sha256(Path(__file__)),
                   provenance=pilot.provenance_record())
    engine = None
    try:
        config = policy_config(
            args.policy, chunk_size=args.chunk_size,
            max_num_seqs=args.max_num_seqs,
            prompt_tokens_per_decode=args.prompt_tokens_per_decode,
            boost=not args.no_boost,
            schedule_delay=args.schedule_delay_ms / 1000.0,
            discard_penalty_per_token=args.discard_penalty_per_token,
            age_order_step=args.age_order_step,
            reserve_blocks_per_resident=args.reserve_blocks_per_resident,
            validation_reuse=not args.no_validation_reuse,
            slo_policy=args.slo_policy, slai_offset=args.slai_offset,
            slai_fcfs=args.slai_fcfs if args.policy == "slai" else None)
        targets = (args.ttft_target, args.tbt_target)
        check(varied or all(t > 0 for t in targets),
              "targets must be positive")
        gen = dict(num_requests=args.num_requests, rate=args.rate,
                   interval=args.interval,
                   prompt_range=tuple(args.prompt_range),
                   output_range=tuple(args.output_range))
        workload = with_targets(args, make_workload(seed=args.seed, **gen))
        check(max(r["prompt_len"] + r["max_tokens"]
                  for r in workload["requests"]) <= MAX_MODEL_LEN,
              f"a request exceeds max_model_len {MAX_MODEL_LEN}")
        summary.update(config=config, targets=dict(
            ttft=targets[0], tbt=targets[1]),
            workload=dict({k: v for k, v in workload.items()
                           if k != "requests"},
                          sha256=workload_hash(workload)),
            drain_seconds=args.drain_seconds)
        (out_dir / "workload.json").write_text(json.dumps(workload))
        if args.cpu:
            engine = build_cpu_engine(config, args.cpu_blocks)
            summary["environment"] = dict(
                hostname=os.uname().nodename, python=sys.executable)
            worker_state = None
        else:
            from ray import cloudpickle
            model_path = Path(args.model_path).resolve()
            check((model_path / "config.json").is_file()
                  and (model_path / "model.safetensors").is_file(),
                  f"{model_path} lacks config.json/model.safetensors")
            summary["model_path"] = str(model_path)
            summary["environment"] = environment_record()
            cloudpickle.register_pickle_by_value(adapted)
            cloudpickle.register_pickle_by_value(pilot)
            if __name__ != "__main__":
                cloudpickle.register_pickle_by_value(sys.modules[__name__])
            record = engine_args(config, model_path, out_dir / "metrics_store")
            configs = record.create_engine_configs()
            selection = (ProfiledCapacity() if args.num_gpu_blocks is None
                         else CacheCapacitySelection(
                             chosen=args.num_gpu_blocks))
            t_init = time.monotonic()
            engine = pilot.build_gpu_engine_class(selection)(*configs)
            summary["engine_init_seconds"] = time.monotonic() - t_init
            identity = engine._run_workers(
                pilot.IDENTITY_METHOD, get_all_outputs=True,
                names=list(pilot.WEIGHT_PROBES))
            check(len(identity) == 1, "expected one worker identity")
            summary["worker_identity"] = identity[0]
            summary["weight_check"] = pilot.check_weights(identity[0],
                                                          model_path)
            summary["cache_capacity"] = to_jsonable(selection.record())
            summary["engine"] = dict(
                engine_args=to_jsonable(vars(record)),
                scheduler_class=type(engine.scheduler).__name__,
                scheduler_config=to_jsonable(vars(configs[3])),
                watermark_blocks=engine.scheduler.block_manager
                .watermark_blocks)
            worker_state = functools.partial(worker_state_of, engine)
        if args.warmup_requests:
            warm = with_targets(args, make_workload(
                seed=args.seed + WARMUP_SEED_OFFSET,
                **dict(gen, num_requests=args.warmup_requests)))
            warm_run = run_workload(engine, config, warm, targets,
                                    label="warmup",
                                    drain_seconds=args.drain_seconds,
                                    worker_state=worker_state)
            summary["warmup"] = dict(stop_reason=warm_run["stop_reason"],
                                     failure=warm_run["failure"])
            check(warm_run["failure"] is None
                  and warm_run["stop_reason"] == "drained",
                  f"warm-up did not drain: {summary['warmup']}")
        run = run_workload(engine, config, workload, targets,
                           label="measured", drain_seconds=args.drain_seconds,
                           worker_state=worker_state,
                           save_problems_every=args.save_problems_every)
        (out_dir / "run.json").write_text(
            json.dumps(to_jsonable(run_record(run))))
        analysis = analyze_run(run, config)
        (out_dir / "per_request.json").write_text(
            json.dumps(to_jsonable(analysis.pop("per_request"))))
        summary["analysis"] = to_jsonable(analysis)
        check(run["failure"] is None, f"run failed: {run['failure']}")
        check("probe_failure" not in run,
              f"final state probe failed: {run.get('probe_failure')}")
        check(args.allow_preemption or analysis["preemptions"] == 0,
              f"{analysis['preemptions']} preemptions with ample cache")
        mismatches = analysis["memory_and_pressure"]["output_count_mismatches"]
        check(not mismatches,
              f"finished requests with output counts other than max_tokens: "
              f"{mismatches}")
        if run["stop_reason"] == "drained":
            fc = run["final_central"]
            check(fc["waiting"] == [] and fc["running"] == []
                  and fc["block_tables"] == {}
                  and fc["free_blocks"] == run["total_blocks"],
                  "drained run did not release everything")
        summary["validation_passed"] = True
    except BaseException as err:
        summary["failure"] = dict(type=type(err).__name__, message=str(err),
                                  traceback=traceback.format_exc())
        print("CHECK FAILED:", type(err).__name__, err, file=sys.stderr,
              flush=True)
        traceback.print_exc()
    finally:
        cleanup = dict(engine_constructed=engine is not None)
        try:
            (out_dir / "summary.json").write_text(
                json.dumps(to_jsonable(summary), indent=1))
        finally:
            if "ray" in sys.modules:
                ray = sys.modules["ray"]
                cleanup["ray_initialized_before_shutdown"] = ray.is_initialized()
                ray.shutdown()
            (out_dir / "cleanup.json").write_text(json.dumps(cleanup))
    print("RESULT:", "PASS" if summary["validation_passed"] else "FAIL",
          flush=True)
    return 0 if summary["validation_passed"] else 1


if __name__ == "__main__":
    sys.exit(main())
