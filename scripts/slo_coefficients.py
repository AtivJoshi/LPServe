"""Coefficient policies for arbitrary per-request TTFT and TBT targets.

Milestone 1 of the direct integer scheduling research
(docs/plans/direct_scheduling_milestone_1_coefficient_policies.md). Every
formula and scale here is a provisional study input; D-01 to D-04 stay OPEN.
The functions are pure: they read one immutable captured state, the immutable
per-request timing records, and one batch-duration estimate, and return
finite non-negative rewards. They never read a native scheduler's choice.

Units. ``K = min(b_max, c_max)`` is the nominal chunk. Every reward is
written as a value in prompt tokens divided by ``K``, so a base prompt token
earns ``1 / K`` and a full chunk earns 1. A decode uses one token of the
batch budget, as a prompt token does. When the budget is the binding
constraint, a decode therefore runs ahead of prompt work exactly when its
value exceeds the value of the prompt token it displaces (about 1).

Decode value, for a stream with target ``T``, last verified output ``l``,
decision time ``t``, elapsed ``e = t - l`` and slack ``s = l + T - t``:

- ``constant``: ``K`` (a decode is worth a full chunk; always first).
- ``elapsed``: ``clamp(q * e / T, floor, K)``. Crosses 1 at ``e = T / q``.
- ``slack``: ``clamp(2 - s / s0, floor, K)``. Crosses 1 at ``s = s0``.
- ``critical``: with ``theta = offset * d`` and ``d`` a running mean of
  observed batch durations, a stream is critical when ``s <= theta``.
  ``batch_estimate`` selects the batches averaged: ``all`` (as native SLAI),
  ``prefill`` (batches with prompt work), or ``full`` (batches that used the
  whole token budget). A stream is only deferred in favor of prompt work, so
  the batch it waits for is a prompt batch. ``prefill`` and ``full`` fall
  back to the mean of all batches until one has been observed.
  Critical: ``K * (1 + min(2, (theta - s) / T))``.
  Noncritical: ``floor + (ceiling - floor) * min(1, e / (T - theta))`` with
  ``ceiling < 1``.
  ``graded=False`` uses ``K`` and ``ceiling`` instead (two levels).

A decode of a request with no verified token yet delivers its first token
and is always worth ``K``. Without a duration estimate every stream is
critical.

Prompt-token value: ``1 + spread * rank / n`` over the ``n`` eligible
prefills, rank 0 for the least preferred. The rank orders requests by
``prefill_order``: ``none`` (all 1), ``arrival`` (oldest first),
``shortest`` (prompt length), ``remaining`` (prompt tokens left), or
``ttft`` (earliest first-token due time). Ties go to the older request.
``continue_first`` puts partially processed prefills ahead of new ones. A
request rebuilding its cache after visible output always comes first, unless
the order is ``none``. The value stays below ``1 + spread`` for any ``n``.

Preemption penalty: ``penalty`` (in chunks, so already on the objective's
scale). ``penalty > 1 + spread`` is required: one batch's prompt work can
then never pay for an eviction by itself.
"""

import math
from dataclasses import dataclass

DECODE_RULES = ("constant", "elapsed", "slack", "critical")
BATCH_ESTIMATES = ("all", "prefill", "full")
PREFILL_ORDERS = ("none", "arrival", "shortest", "remaining", "ttft")
MAX_OVERDUE_GRADE = 2.0


@dataclass(frozen=True)
class SloPolicy:
    """Frozen settings of one coefficient policy (module docstring)."""

    decode_rule: str
    elapsed_scale: float = 2.0        # q
    slack_seconds: float = 0.1        # s0
    offset: float = 2.0               # batches of protection
    batch_estimate: str = "all"
    graded: bool = True
    floor: float = 0.25               # prompt tokens
    ceiling: float = 0.75             # prompt tokens, noncritical maximum
    prefill_order: str = "arrival"
    continue_first: bool = False
    spread: float = 0.0625
    penalty: float = 2.0

    def __post_init__(self):
        def need(ok, what):
            if not ok:
                raise ValueError(f"invalid SloPolicy: {what}")
        need(self.decode_rule in DECODE_RULES, "decode_rule")
        need(self.batch_estimate in BATCH_ESTIMATES, "batch_estimate")
        need(self.prefill_order in PREFILL_ORDERS, "prefill_order")
        for name in ("elapsed_scale", "slack_seconds", "offset", "floor",
                     "ceiling", "spread", "penalty"):
            value = getattr(self, name)
            need(isinstance(value, (int, float)) and math.isfinite(value)
                 and value > 0, f"{name} must be finite and positive")
        need(self.floor <= self.ceiling < 1, "need floor <= ceiling < 1")
        need(self.penalty > 1 + self.spread,
             "penalty must exceed 1 + spread, or prompt work could pay for "
             "an eviction")


class BatchDurations:
    """Running means of observed batch durations, as native SLAI keeps: a
    batch lasts from the start of its engine step (scheduling included) to
    the step's end. One mean per ``BATCH_ESTIMATES`` choice, each O(1) per
    batch."""

    def __init__(self):
        self._means = {name: (0, 0.0) for name in BATCH_ESTIMATES}

    def observe(self, seconds, *, prefill_tokens, tokens, budget):
        for name, include in (("all", True), ("prefill", prefill_tokens > 0),
                              ("full", tokens >= budget)):
            if include:
                n, mean = self._means[name]
                self._means[name] = (n + 1, mean + (seconds - mean) / (n + 1))

    def mean(self, name):
        """The selected mean, the mean of all batches if that selection is
        still empty, or ``None`` before the first batch."""
        for choice in (name, "all"):
            n, mean = self._means[choice]
            if n:
                return mean
        return None


def decode_value(policy, timing, now, k, mean_batch):
    """Value of one decode in prompt tokens."""
    if policy.decode_rule == "constant" or timing.last_visible is None:
        return float(k)
    target = float(timing.tbt_target)
    elapsed = now - timing.last_visible
    slack = target - elapsed
    if policy.decode_rule == "elapsed":
        raw = policy.elapsed_scale * elapsed / target
        return min(max(raw, policy.floor), float(k))
    if policy.decode_rule == "slack":
        raw = 2.0 - slack / policy.slack_seconds
        return min(max(raw, policy.floor), float(k))
    if mean_batch is None:
        return float(k)
    theta = policy.offset * mean_batch
    if slack <= theta:
        if not policy.graded:
            return float(k)
        return k * (1.0 + min(MAX_OVERDUE_GRADE, (theta - slack) / target))
    if not policy.graded:
        return policy.ceiling
    # slack > theta and elapsed >= 0 give target - theta > 0.
    share = min(1.0, max(0.0, elapsed / (target - theta)))
    return policy.floor + (policy.ceiling - policy.floor) * share


def prefill_values(policy, captured, timing):
    """``{raw_seq_id: value per prompt token}`` of the eligible prefills."""
    eligible = [r for r in captured.requests if r.prefill_eligible]
    if policy.prefill_order == "none":
        return {r.raw_seq_id: 1.0 for r in eligible}

    def preference(r):  # ascending: most preferred first
        t = timing[r.raw_seq_id]
        if t.last_visible is not None:
            group = 0
        elif (policy.continue_first and r.preemption_eligible
              and r.prompt_tokens_processed > 0):
            group = 1
        else:
            group = 2
        key = {"arrival": 0.0, "shortest": r.prompt_len,
               "remaining": r.prompt_tokens_remaining,
               "ttft": t.arrival_time + t.ttft_target}[policy.prefill_order]
        return (group, key, r.arrival_time, r.raw_seq_id)

    order = sorted(eligible, key=preference)
    n = len(order)
    return {r.raw_seq_id: 1.0 + policy.spread * (n - 1 - i) / n
            for i, r in enumerate(order)}


def slo_utilities(policy, captured, timing, *, b_max, c_max, mean_batch):
    """``{raw_seq_id: RequestUtility}`` for one decision: the mapping form
    accepted by ``lpserve_state_mapping.construct_coefficients``."""
    import lpserve_state_mapping as lsm
    k = min(b_max, c_max)
    now = captured.snapshot_time
    prefill = prefill_values(policy, captured, timing)
    out = {}
    for r in captured.requests:
        t = timing[r.raw_seq_id]
        if r.output_len > 0 and t.last_visible is None:
            raise ValueError(f"seq {r.raw_seq_id}: output without a verified "
                             "output time")
        out[r.raw_seq_id] = lsm.RequestUtility(
            decode_utility=(decode_value(policy, t, now, k, mean_batch) / k
                            if r.decode_eligible else 0.0),
            prefill_token_utility=prefill.get(r.raw_seq_id, 0.0) / k,
            preemption_penalty=(policy.penalty if r.preemption_eligible
                                else 0.0))
    return out


def coefficient_policy(policy, timing, *, b_max, c_max, mean_batch):
    """The per-request callable the mapper takes. All rewards of a decision
    are computed once, on the first request."""
    cache = {}

    def utility(captured, request):
        if captured.snapshot_id not in cache:
            cache.clear()
            cache[captured.snapshot_id] = slo_utilities(
                policy, captured, timing, b_max=b_max, c_max=c_max,
                mean_batch=mean_batch)
        return cache[captured.snapshot_id][request.raw_seq_id]
    return utility
