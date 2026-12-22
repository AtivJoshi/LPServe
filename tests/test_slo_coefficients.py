"""CPU checks for the per-request-target coefficient policies, the driver's
target groups and native SLAI arm, and the calibration rule. Uses fixtures,
the CPU engine, and virtual time; no model or GPU."""

import json
import sys
import tempfile
import unittest
from dataclasses import replace
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import coefficient_policy_pool as cpp  # noqa: E402
import coefficient_policy_replay as cpr  # noqa: E402
import coefficient_policy_same_state as css  # noqa: E402
import exact_integer_plan as eip  # noqa: E402
import fixed_load_study as fls  # noqa: E402
import slo_coefficients as slo  # noqa: E402
import virtual_time_replay as vtr  # noqa: E402
from check_lp_scheduler_gpu import CheckFailure  # noqa: E402

import lp_relaxation_scheduler as lrs  # noqa: E402
import lpserve_state_mapping as lsm  # noqa: E402

NOW = 10.0
K = 256
MEAN = 0.05
CRITICAL = slo.SloPolicy("critical", offset=2.0)


def timing(raw_id, *, tbt=0.5, elapsed=None, ttft=0.4, arrival=1.0):
    return lsm.RequestTiming(
        raw_id, "c", ttft_target=ttft, tbt_target=tbt, priority=1,
        arrival_time=arrival,
        last_visible=None if elapsed is None else NOW - elapsed)


def request(raw_id, *, remaining=0, prompt=300, output=5, arrival=1.0,
            waiting=False):
    decode = remaining == 0
    return lsm.CapturedRequest(
        raw_seq_id=raw_id, request_id=str(raw_id), order_key=(raw_id,),
        ownership=lsm.OWNERSHIP_WAITING if waiting else lsm.OWNERSHIP_RUNNING,
        queue_position=raw_id, status="WAITING" if waiting else "PAUSED",
        arrival_time=arrival, prompt_len=prompt,
        prompt_tokens_processed=prompt - remaining,
        prompt_tokens_remaining=remaining, prompt_processing_finished=decode,
        output_len=output if decode else 0, context_len=prompt + output,
        logical_block_count=20, physical_block_count=0 if waiting else 20,
        prefill_eligible=not decode, decode_eligible=decode,
        preemption_eligible=not waiting,
        prefill_fixed_charge=20 if waiting else 0, decode_demand=0,
        preemption_recovery=0 if waiting else 20)


def captured(requests, free=2000):
    residents = [r for r in requests if r.preemption_eligible]
    used = sum(r.physical_block_count for r in residents)
    return lsm.CapturedState(
        snapshot_id="s", snapshot_time=NOW, scheduler_iteration_id=0,
        num_pipeline_stages=1, num_running_batches=0,
        resident_count=len(residents), resident_limit=128,
        max_model_len=1024, block_size=16, total_blocks=free + used,
        free_physical_blocks=free, watermark_blocks=0,
        requests=tuple(requests),
        running_order=tuple(r.raw_seq_id for r in residents),
        arrived_waiting_order=tuple(r.raw_seq_id for r in requests
                                    if not r.preemption_eligible))


def plans(policy, state, times):
    """PH1 and exact actions on the identical problem."""
    problem = css.build_problem(state, times, dict.fromkeys(
        slo.BATCH_ESTIMATES, MEAN), policy)
    ph1 = lrs.solve_and_extract(problem)
    exact = eip.solve_integer_plan(problem)
    return eip.plan_actions(ph1.plan), eip.plan_actions(exact.plan)


class DecodeValueTest(unittest.TestCase):

    def value(self, policy, *, tbt, elapsed, mean=MEAN):
        return slo.decode_value(policy, timing(0, tbt=tbt, elapsed=elapsed),
                                NOW, K, mean)

    def test_first_token_and_missing_estimate_are_urgent(self):
        for rule in slo.DECODE_RULES:
            self.assertEqual(slo.decode_value(
                slo.SloPolicy(rule), timing(0), NOW, K, MEAN), K)
        self.assertEqual(self.value(CRITICAL, tbt=9, elapsed=0, mean=None), K)

    def test_each_rule_crosses_one_prompt_token_where_documented(self):
        cases = [(slo.SloPolicy("elapsed", elapsed_scale=4.0), 0.5, 0.125),
                 (slo.SloPolicy("slack", slack_seconds=0.2), 0.5, 0.3),
                 (CRITICAL, 0.5, 0.4)]
        for policy, tbt, crossing in cases:
            self.assertLess(self.value(policy, tbt=tbt,
                                       elapsed=crossing - 1e-3), 1)
            self.assertGreater(self.value(policy, tbt=tbt,
                                          elapsed=crossing + 1e-3), 1)

    def test_threshold_uses_each_requests_own_target(self):
        # Same elapsed time, arbitrary targets: only slack decides.
        for tbt in (0.03, 0.11, 0.149, 0.151, 0.37, 2.0):
            critical = self.value(CRITICAL, tbt=tbt, elapsed=0.05) >= K
            self.assertEqual(critical, tbt - 0.05 <= 0.1, tbt)

    def test_values_are_bounded_positive_and_monotone_in_elapsed(self):
        for rule in slo.DECODE_RULES:
            for graded in (True, False):
                policy = slo.SloPolicy(rule, graded=graded)
                values = [self.value(policy, tbt=0.5, elapsed=e)
                          for e in (0, 0.1, 0.2, 0.39, 0.41, 0.6, 5, 500)]
                self.assertEqual(values, sorted(values), rule)
                self.assertGreater(values[0], 0)
                self.assertLessEqual(values[-1], 3 * K)

    def test_invalid_settings_are_rejected(self):
        for bad in (dict(decode_rule="x"), dict(ceiling=1.0),
                    dict(floor=0.0), dict(offset=float("nan")),
                    dict(penalty=1.05), dict(batch_estimate="x"),
                    dict(prefill_order="x")):
            with self.assertRaises(ValueError):
                slo.SloPolicy(**{"decode_rule": "critical", **bad})


class PrefillOrderTest(unittest.TestCase):

    def setUp(self):
        self.state = captured([
            request(0, remaining=250, prompt=300, arrival=3.0),
            request(1, remaining=400, prompt=400, arrival=1.0, waiting=True),
            request(2, remaining=100, prompt=100, arrival=2.0, waiting=True),
            request(3, remaining=305, prompt=305, arrival=4.0, waiting=True)])
        self.times = {0: timing(0, arrival=3.0, ttft=0.9),
                      1: timing(1, arrival=1.0, ttft=9.0),
                      2: timing(2, arrival=2.0, ttft=5.0),
                      3: timing(3, arrival=4.0, elapsed=1.0)}  # rebuild

    def order(self, **options):
        values = slo.prefill_values(slo.SloPolicy("critical", **options),
                                    self.state, self.times)
        self.assertTrue(all(1 <= v < 1.0625 for v in values.values()))
        return sorted(values, key=lambda i: -values[i])

    def test_orders_put_a_rebuilding_stream_first(self):
        self.assertEqual(self.order(prefill_order="arrival"), [3, 1, 2, 0])
        self.assertEqual(self.order(prefill_order="shortest"), [3, 2, 0, 1])
        self.assertEqual(self.order(prefill_order="remaining"), [3, 2, 0, 1])
        self.assertEqual(self.order(prefill_order="ttft"), [3, 0, 2, 1])
        self.assertEqual(self.order(prefill_order="arrival",
                                    continue_first=True), [3, 0, 1, 2])

    def test_no_order_gives_equal_values(self):
        values = slo.prefill_values(
            slo.SloPolicy("critical", prefill_order="none"), self.state,
            self.times)
        self.assertEqual(set(values.values()), {1.0})


class SameStateTest(unittest.TestCase):

    def state(self, backlog):
        requests = [request(0), request(1), request(2),
                    request(3, remaining=backlog, prompt=backlog,
                            waiting=True)]
        times = {0: timing(0, tbt=0.1, elapsed=0.001),
                 1: timing(1, tbt=0.5, elapsed=0.001),
                 2: timing(2, tbt=0.5, elapsed=0.45), 3: timing(3)}
        return captured(requests), times

    def test_relaxed_stream_yields_only_to_prompt_work(self):
        state, times = self.state(600)
        for actions in plans(CRITICAL, state, times):
            # Tight and nearly due streams decode; the relaxed one waits.
            self.assertEqual(actions, {"0": "decode", "2": "decode",
                                       "3": "prefill:254"})
        for actions in plans(slo.SloPolicy("constant"), state, times):
            self.assertEqual(actions["1"], "decode")
            self.assertEqual(actions["3"], "prefill:253")
        state, times = self.state(100)
        for actions in plans(CRITICAL, state, times):
            self.assertEqual(actions, {"0": "decode", "1": "decode",
                                       "2": "decode", "3": "prefill:100"})

    def test_prompt_work_never_evicts_for_a_resident_slot(self):
        state, times = self.state(600)
        state = replace(state, resident_limit=3)
        for actions in plans(CRITICAL, state, times):
            self.assertEqual(actions, {str(i): "decode" for i in range(3)})


class TargetsAndSlaiTest(unittest.TestCase):

    SPEC = dict(rate=50, num_requests=30, prompt_range=[20, 80],
                output_range=[4, 12],
                groups=[["tight", 0.5, 0.4, 0.08], ["relaxed", 0.5, 0.4, 0.6]])
    LIMITS = dict(chunk_size=64, max_num_seqs=32)

    def test_targets_leave_the_requests_unchanged(self):
        plain = fls.make_workload(seed=5, num_requests=300, rate=5)
        a = fls.assign_targets(plain, ttft_range=(0.2, 1), tbt_range=(0.1, 1))
        self.assertEqual(a, fls.assign_targets(
            plain, ttft_range=(0.2, 1), tbt_range=(0.1, 1)))
        for x, y in zip(plain["requests"], a["requests"]):
            self.assertEqual(x, {k: y[k] for k in x})
            self.assertTrue(0.2 <= y["ttft_target"] <= 1
                            and 0.1 <= y["tbt_target"] <= 1)
        self.assertEqual({r["slo_class"] for r in a["requests"]},
                         set(fls.TARGET_BINS))
        with self.assertRaises(CheckFailure):
            fls.assign_targets(plain, groups=[("a", 0.5, 1, 1)])

    def test_native_slai_uses_each_requests_target(self):
        config = fls.policy_config("slai", slai_offset=3.0, slai_fcfs=True,
                                   **self.LIMITS)
        workload = cpr.build_workload(self.SPEC, 1)
        seen, thresholds = {}, []

        def watch(engine):
            native = engine.scheduler._post_batch_processing

            def post():
                native()
                s = engine.scheduler
                for lst, _, seq in s.decode_queue:
                    if seq in s.running:
                        thresholds.append(
                            (lst, s.last_batch_end_time
                             + seq.time_between_tokens
                             - 3.0 * s._mean_batch_dur))
                    seen[seq.seq_id] = seq.time_between_tokens
            engine.scheduler._post_batch_processing = post
        run, a = vtr.replay(config, workload, on_engine=watch)
        self.assertEqual((a["stop_reason"], a["unfinished"],
                          a["preemptions"]), ("drained", 0, 0))
        targets = [r["tbt_target"] for r in workload["requests"]]
        self.assertEqual(seen, dict(enumerate(targets)))
        for used, expected in thresholds:
            self.assertAlmostEqual(used, expected)
        self.assertGreater(a["decode_service"]["omissions"], 0)
        shares = a["decode_service"]["omission_share_by_class"]
        self.assertGreater(shares["relaxed"], shares["tight"])

    def test_equal_overhead_control_matches_native_sarathi(self):
        workload = cpr.build_workload(self.SPEC, 2)
        rows = []
        for arm in ("sarathi", "lp_sarathi_like"):
            options = dict(cpr.NAMED_ARMS[arm])
            if arm == "lp_sarathi_like":
                options["prompt_tokens_per_decode"] = 64
            _, a = vtr.replay(fls.policy_config(**self.LIMITS, **options),
                              workload, overhead=0.0)
            rows.append(a)
        self.assertEqual(rows[0]["tail"], rows[1]["tail"])
        self.assertEqual(rows[0]["decode_service"]["omissions"], 0)

    def test_policy_options_do_not_mix(self):
        for bad in (dict(policy="sarathi", slo_policy={}),
                    dict(policy="slai"),
                    dict(policy="lp", slai_offset=2.0),
                    dict(policy="slai", slai_offset=2.0, slai_fcfs=True,
                         reserve_blocks_per_resident=1.0),
                    dict(policy="lp", prompt_tokens_per_decode=1,
                         slo_policy=dict(decode_rule="critical"))):
            with self.assertRaises(CheckFailure):
                fls.policy_config(**self.LIMITS, **bad)

    def test_cli_runs_with_per_request_targets(self):
        policy = json.dumps(dict(decode_rule="critical",
                                 batch_estimate="prefill", graded=False))
        for name, options in (("slai", ["--policy", "slai", "--slai-offset",
                                        "2.5"]),
                              ("slo", ["--policy", "lp", "--slo-policy",
                                       policy])):
            with tempfile.TemporaryDirectory() as tmp:
                out = Path(tmp) / f"{name}__w__s1"
                self.assertEqual(fls.main(options + [
                    "--chunk-size", "32", "--max-num-seqs", "8", "--seed",
                    "1", "--rate", "500", "--num-requests", "10",
                    "--prompt-range", "8", "40", "--output-range", "2", "4",
                    "--ttft-range", "0.1", "0.5", "--tbt-range", "0.02",
                    "0.2", "--drain-seconds", "10", "--warmup-requests", "3",
                    "--cpu", "--cpu-blocks", "256", "--output-dir",
                    str(out)]), 0)
                results, rejected = cpp.load(tmp)
                self.assertEqual(rejected, [])
                row = cpr.pool(results)[0]
                self.assertEqual((row["arm"], row["finished"]), (name, 10))


class CalibrationRuleTest(unittest.TestCase):

    def row(self, arm, miss, p99, gap=0.0, workload="w"):
        cls = dict(ttft_miss=miss, ttft_p99=p99, gap_miss=gap)
        return dict(arm=arm, workload=workload,
                    classes=dict(all=dict(cls, gap_miss=0.0), tight=cls))

    def test_rule(self):
        rows = [self.row("a_late", 0.01, 0.1, gap=0.002),
                self.row("a_best", 0.100, 0.9), self.row("a_near", 0.104, 0.5),
                self.row("a_far", 0.106, 0.1), self.row("b", 0.0, 0.0)]
        self.assertEqual(cpp.select(rows, "a_")[0], "a_near")
        self.assertIsNone(cpp.select(rows[:1], "a_")[0])
        partial = rows + [self.row("a_best", 0.1, 0.9, workload="v")]
        self.assertEqual(cpp.select(partial, "a_")[0], "a_best")


if __name__ == "__main__":
    unittest.main()
