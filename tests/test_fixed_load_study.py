"""CPU checks for the fixed-load study driver: workload generation, matched
limits, the study coefficient policy, the scheduling-time recorder, and live
CPU runs of both schedulers through the native engine step path.

No model, Ray worker, or GPU is used. CPU latencies are synthetic.
"""

import functools
import json
from dataclasses import replace as dataclass_replace
import sys
import tempfile
import unittest
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(REPO_ROOT))
sys.path.insert(0, str(REPO_ROOT / "scripts"))

import exact_integer_plan as eip  # noqa: E402
import fixed_load_offline_compare as flo  # noqa: E402
import fixed_load_study as fls  # noqa: E402
import soft_slo_pilot as pilot  # noqa: E402
from check_lp_scheduler_gpu import CheckFailure, to_jsonable  # noqa: E402

import lp_relaxation_scheduler as lrs  # noqa: E402
import lpserve_plan_execution as lpe  # noqa: E402
import lpserve_state_mapping as lsm  # noqa: E402


def _resident(raw_id, *, remaining, output_len, arrival=0.0):
    """A captured resident: partial prefill if ``remaining`` else decode."""
    decode = remaining == 0
    return lsm.CapturedRequest(
        raw_seq_id=raw_id, request_id=str(raw_id), order_key=(raw_id,),
        ownership=lsm.OWNERSHIP_RUNNING, queue_position=raw_id,
        status="PAUSED", arrival_time=arrival, prompt_len=32,
        prompt_tokens_processed=32 - remaining,
        prompt_tokens_remaining=remaining,
        prompt_processing_finished=decode, output_len=output_len,
        context_len=32 + output_len, logical_block_count=2,
        physical_block_count=2, prefill_eligible=not decode,
        decode_eligible=decode, preemption_eligible=True,
        prefill_fixed_charge=0, decode_demand=0, preemption_recovery=2)


def _captured(requests, now):
    return lsm.CapturedState(
        snapshot_id="t", snapshot_time=now, scheduler_iteration_id=0,
        num_pipeline_stages=1, num_running_batches=0,
        resident_count=len(requests), resident_limit=4, max_model_len=64,
        block_size=16, total_blocks=32, free_physical_blocks=20,
        watermark_blocks=0, requests=tuple(requests),
        running_order=tuple(r.raw_seq_id for r in requests),
        arrived_waiting_order=())


def _timing(raw_id, *, ttft, tbt, last_visible=None, arrival=0.0):
    return lsm.RequestTiming(raw_id, fls.SLO_CLASS, ttft_target=ttft,
                             tbt_target=tbt, priority=1, arrival_time=arrival,
                             last_visible=last_visible)


SMALL = dict(num_requests=12, interval=0.002, prompt_range=(8, 40),
             output_range=(2, 5))


def _small_config(policy, q=1.0):
    slai = dict(slai_offset=2.0, slai_fcfs=True) if policy == "slai" else {}
    return fls.policy_config(policy, chunk_size=32, max_num_seqs=8,
                             prompt_tokens_per_decode=(
                                 q if policy == "lp" else None), **slai)


class WorkloadTest(unittest.TestCase):

    def test_seeded_poisson_is_reproducible_and_in_range(self):
        a = fls.make_workload(seed=3, num_requests=50, rate=10.0)
        b = fls.make_workload(seed=3, num_requests=50, rate=10.0)
        c = fls.make_workload(seed=4, num_requests=50, rate=10.0)
        self.assertEqual(fls.workload_hash(a), fls.workload_hash(b))
        self.assertNotEqual(fls.workload_hash(a), fls.workload_hash(c))
        offsets = [r["arrival_offset"] for r in a["requests"]]
        self.assertEqual(offsets[0], 0.0)
        self.assertEqual(offsets, sorted(offsets))
        for r in a["requests"]:
            self.assertTrue(64 <= r["prompt_len"] <= 768)
            self.assertTrue(16 <= r["max_tokens"] <= 128)
            self.assertEqual(len(r["prompt_token_ids"]), r["prompt_len"])
            self.assertTrue(all(fls.TOKEN_ID_RANGE[0] <= t
                                < fls.TOKEN_ID_RANGE[1]
                                for t in r["prompt_token_ids"]))

    def test_fixed_interval_and_exclusive_arrival_choice(self):
        w = fls.make_workload(seed=1, num_requests=4, interval=0.5)
        self.assertEqual([r["arrival_offset"] for r in w["requests"]],
                         [0.0, 0.5, 1.0, 1.5])
        with self.assertRaises(CheckFailure):
            fls.make_workload(seed=1, num_requests=4, interval=0.5, rate=1.0)
        with self.assertRaises(CheckFailure):
            fls.make_workload(seed=1, num_requests=4)

    def test_rates_share_requests_and_scale_arrival_gaps(self):
        # The rate sweep relies on this: one seed gives the same requests at
        # every rate, with arrival times scaled by the rate ratio.
        fast = fls.make_workload(seed=101, num_requests=40, rate=8.0)
        slow = fls.make_workload(seed=101, num_requests=40, rate=5.0)
        for a, b in zip(fast["requests"], slow["requests"]):
            self.assertEqual((a["prompt_len"], a["max_tokens"],
                              a["prompt_token_ids"]),
                             (b["prompt_len"], b["max_tokens"],
                              b["prompt_token_ids"]))
            self.assertAlmostEqual(b["arrival_offset"],
                                   a["arrival_offset"] * 8.0 / 5.0)


class ArrivalQuarterTest(unittest.TestCase):

    def test_quarters_follow_arrival_order_and_count_unobserved(self):
        rows = [dict(name=f"r{i}", arrival_time=float(i),
                     event_times=[float(i) + 0.1 * (i + 1)])
                for i in range(8)]
        rows[7]["event_times"] = [100.0]  # after the cutoff
        rows.reverse()
        quarters = fls.ttft_by_arrival_quarter(rows, cutoff=50.0)
        self.assertEqual([q["requests"] for q in quarters], [2, 2, 2, 2])
        self.assertEqual([q["unobserved"] for q in quarters], [0, 0, 0, 1])
        expected = [0.15, 0.35, 0.55, 0.7]
        for q, e in zip(quarters, expected):
            self.assertAlmostEqual(q["median"], e)

    def test_uneven_and_empty_groups(self):
        rows = [dict(name=f"r{i}", arrival_time=float(i), event_times=[])
                for i in range(3)]
        quarters = fls.ttft_by_arrival_quarter(rows, cutoff=10.0)
        self.assertEqual(sum(q["requests"] for q in quarters), 3)
        self.assertTrue(all(q["median"] is None for q in quarters))


class ConfigTest(unittest.TestCase):

    def test_matched_limits(self):
        lp = fls.policy_config("lp", chunk_size=256, max_num_seqs=64,
                               prompt_tokens_per_decode=2)
        self.assertEqual((lp["b_max"], lp["c_max"], lp["s_max"]),
                         (256, 256, 64))
        self.assertAlmostEqual(lp["decode_weight"], 2 / 256)
        self.assertEqual((lp["boost"], lp["batch_forecast"],
                          lp["preemption_penalty"]), (True, 0.0, 1.0))
        sarathi = fls.policy_config("sarathi", chunk_size=256,
                                    max_num_seqs=64)
        self.assertEqual((sarathi["fcfs"],
                          sarathi["enable_dynamic_chunking_schedule"]),
                         (True, False))

    def test_rejects_unsafe_or_mixed_options(self):
        with self.assertRaises(CheckFailure):  # Sarathi could pass budget
            fls.policy_config("sarathi", chunk_size=64, max_num_seqs=64)
        with self.assertRaises(CheckFailure):
            fls.policy_config("lp", chunk_size=64, max_num_seqs=8)
        with self.assertRaises(CheckFailure):
            fls.policy_config("sarathi", chunk_size=64, max_num_seqs=8,
                              prompt_tokens_per_decode=1)
        with self.assertRaises(CheckFailure):
            fls.policy_config("sarathi", chunk_size=64, max_num_seqs=8,
                              boost=False)
        with self.assertRaises(CheckFailure):
            fls.policy_config("sarathi", chunk_size=64, max_num_seqs=8,
                              discard_penalty_per_token=0.01)
        with self.assertRaises(CheckFailure):
            fls.policy_config("lp", chunk_size=64, max_num_seqs=8,
                              prompt_tokens_per_decode=64,
                              discard_penalty_per_token=-0.01)

    def test_discard_penalty_is_recorded(self):
        lp = fls.policy_config("lp", chunk_size=256, max_num_seqs=64,
                               prompt_tokens_per_decode=256,
                               discard_penalty_per_token=1 / 256)
        self.assertEqual((lp["preemption_penalty"],
                          lp["discard_penalty_per_token"]), (1.0, 1 / 256))
        self.assertEqual(fls.policy_config(
            "lp", chunk_size=256, max_num_seqs=64,
            prompt_tokens_per_decode=256)["discard_penalty_per_token"], 0.0)

    def test_native_engine_configs_carry_the_matched_limits(self):
        from sarathi.config import LPSchedulerConfig, SarathiSchedulerConfig
        with tempfile.TemporaryDirectory() as tmp:
            s = fls.cpu_configs(_small_config("sarathi"), tmp)[3]
            lp = fls.cpu_configs(_small_config("lp"), tmp)[3]
        self.assertIsInstance(s, SarathiSchedulerConfig)
        self.assertEqual((s.chunk_size, s.fcfs, s.max_num_seqs,
                          s.enable_dynamic_chunking_schedule),
                         (32, True, 8, False))
        self.assertIsInstance(lp, LPSchedulerConfig)
        self.assertEqual((lp.b_max, lp.c_max, lp.s_max, lp.max_num_seqs),
                         (32, 32, 8, 8))
        self.assertEqual(s.max_model_len, lp.max_model_len)


class UtilityTest(unittest.TestCase):

    def _policy(self, timing, q, k, boost=True):
        return functools.partial(fls.fixed_load_utility, timing=timing,
                                 b_max=k, c_max=k, decode_weight=q / k,
                                 boost=boost)

    def test_boost_without_forecast_is_elapsed_over_target(self):
        decode = _resident(0, remaining=0, output_len=2)
        prefill = _resident(1, remaining=30, output_len=0)
        timing = {0: _timing(0, ttft=0.1, tbt=0.04, last_visible=0.0),
                  1: _timing(1, ttft=0.1, tbt=0.04)}
        # Elapsed 0.02 s of a 0.04 s gap target: boost 1.5. Elapsed 0.02 s
        # of a 0.1 s first-token target: boost 1.2, whatever the remainder.
        out = lsm.construct_coefficients(_captured([decode, prefill], 0.02),
                                         self._policy(timing, q=2, k=32))
        self.assertAlmostEqual(out[0].decode_utility, 2 / 32 * 1.5)
        self.assertEqual(out[0].prefill_token_utility, 0.0)
        self.assertAlmostEqual(out[1].prefill_token_utility, 1.2 / 32)
        self.assertEqual(out[1].decode_utility, 0.0)
        self.assertEqual((out[0].preemption_penalty,
                          out[1].preemption_penalty), (1.0, 1.0))
        capped = lsm.construct_coefficients(_captured([decode], 1.0),
                                            self._policy(timing, q=2, k=32))
        self.assertAlmostEqual(capped[0].decode_utility, 2 / 32 * 3.0)

    def test_no_boost(self):
        decode = _resident(0, remaining=0, output_len=2)
        prefill = _resident(1, remaining=30, output_len=0)
        timing = {0: _timing(0, ttft=0.1, tbt=0.04, last_visible=0.0),
                  1: _timing(1, ttft=0.1, tbt=0.04)}
        out = lsm.construct_coefficients(
            _captured([decode, prefill], 5.0),
            self._policy(timing, q=0.5, k=32, boost=False))
        self.assertAlmostEqual(out[0].decode_utility, 0.5 / 32)
        self.assertAlmostEqual(out[1].prefill_token_utility, 1 / 32)

    def test_discard_penalty_prices_lost_context(self):
        # Decode resident: 32-token prompt and 3 outputs, the latest not yet
        # fed back, so L = 32 + 2. Partial prefill with 20 of 32 processed:
        # L = 20. A waiting request is not a victim: penalty 0.
        decode = _resident(0, remaining=0, output_len=3)
        prefill = _resident(1, remaining=12, output_len=0)
        waiting = dataclass_replace(
            _resident(2, remaining=32, output_len=0),
            ownership=lsm.OWNERSHIP_WAITING, status="WAITING",
            preemption_eligible=False, prompt_tokens_processed=0,
            physical_block_count=0)
        self.assertEqual([fls.discarded_tokens(r)
                          for r in (decode, prefill)], [34, 20])
        timing = {i: _timing(i, ttft=0.1, tbt=0.04,
                             last_visible=(0.0 if i == 0 else None))
                  for i in range(3)}
        kappa = 1 / 32
        for boost in (True, False):
            policy = functools.partial(
                fls.fixed_load_utility, timing=timing, b_max=32, c_max=32,
                decode_weight=1.0, boost=boost,
                discard_penalty_per_token=kappa)
            captured = lsm.CapturedState(
                snapshot_id="t", snapshot_time=0.02, scheduler_iteration_id=0,
                num_pipeline_stages=1, num_running_batches=0,
                resident_count=2, resident_limit=4, max_model_len=64,
                block_size=16, total_blocks=32, free_physical_blocks=20,
                watermark_blocks=0, requests=(decode, prefill, waiting),
                running_order=(0, 1), arrived_waiting_order=(2,))
            out = lsm.construct_coefficients(captured, policy)
            self.assertAlmostEqual(out[0].preemption_penalty, 1 + 34 * kappa)
            self.assertAlmostEqual(out[1].preemption_penalty, 1 + 20 * kappa)
            self.assertEqual(out[2].preemption_penalty, 0.0)

    def test_decode_value_decides_a_full_budget(self):
        """Budget 4: one decode plus 3 prompt tokens, or 4 prompt tokens.
        Equal boosts. Q = 2 keeps the decode; Q = 0.5 drops it. PH1 and the
        exact optimum agree."""
        k = 4
        decode = _resident(0, remaining=0, output_len=2)
        prefill = _resident(1, remaining=4, output_len=0)
        captured = _captured([decode, prefill], 0.0)
        timing = {0: _timing(0, ttft=0.1, tbt=0.04, last_visible=0.0),
                  1: _timing(1, ttft=0.1, tbt=0.04)}
        expected = {2.0: {0: "decode", 1: "prefill:3"},
                    0.5: {1: "prefill:4"}}
        for q, actions in expected.items():
            coefficients = lsm.construct_coefficients(
                captured, self._policy(timing, q=q, k=k))
            snap = lsm.build_state_snapshot(
                captured, ranks=lsm.vllm_oriented_ranks(captured),
                coefficients=coefficients,
                numerical_policy=lrs.NumericalPolicy(
                    **pilot.NUMERICAL_POLICY_FIELDS),
                b_max=k, c_max=k, s_max=2)
            self.assertIsInstance(snap, lsm.StateSnapshot)
            ph1 = lrs.solve_and_extract(snap.lp_problem)
            exact = eip.solve_integer_plan(snap.lp_problem)
            self.assertIsInstance(ph1, lrs.SchedulingSuccess)
            self.assertIsInstance(exact, eip.IntegerOptimum)
            got = pilot._problem_actions(snap.lp_problem, ph1.plan)
            self.assertEqual(got, actions, f"Q={q}")
            self.assertEqual(
                pilot._problem_actions(snap.lp_problem, exact.plan), actions)


class RecorderTest(unittest.TestCase):

    def test_close_restores_every_wrapped_function(self):
        modules = dict(lsm=lsm, lrs=lrs, lpe=lpe)
        engine = fls.build_cpu_engine(_small_config("lp"), 64)
        scheduler = engine.scheduler
        originals = {(m, n): getattr(modules[m], n)
                     for m, n in fls.LP_STAGE_FUNCTIONS}
        recorder = fls.SchedulingRecorder(scheduler, _small_config("lp"),
                                          pilot.OutputClock())
        self.assertIn("schedule", vars(scheduler))
        self.assertIsNot(lsm.map_scheduler_state,
                         originals[("lsm", "map_scheduler_state")])
        recorder.close()
        self.assertNotIn("schedule", vars(scheduler))
        self.assertNotIn("_coefficient_policy", vars(scheduler))
        for (m, n), fn in originals.items():
            self.assertIs(getattr(modules[m], n), fn)


class LiveCpuTest(unittest.TestCase):

    def _run(self, policy, workload, q=1.0, **kwargs):
        config = _small_config(policy, q)
        engine = fls.build_cpu_engine(config, 256)
        run = fls.run_workload(
            engine, config, workload, (0.05, 0.02), label=policy,
            worker_state=functools.partial(fls.worker_state_of, engine),
            **kwargs)
        return run, fls.analyze_run(run, config)

    def test_both_policies_drain_the_same_workload_without_preemption(self):
        workload = fls.make_workload(seed=7, **SMALL)
        expected_events = sum(r["max_tokens"] for r in workload["requests"])
        for policy in fls.POLICIES:
            run, a = self._run(policy, workload, drain_seconds=10.0)
            self.assertIsNone(run["failure"], policy)
            self.assertEqual((a["stop_reason"], a["finished"], a["unfinished"],
                              a["preemptions"]), ("drained", 12, 0, 0))
            self.assertEqual(len(run["clock"].events), expected_events)
            self.assertTrue(all(s["schedule_seconds"] is not None
                                for s in run["steps"]))
            self.assertEqual(run["final_worker"]["seqs"], {})
            if policy == "lp":
                self.assertEqual(set(a["lp_breakdown_seconds"]), {
                    "state_capture", "reward_calculation", "problem_build",
                    "mapping_other", "solve", "whole_action_selection",
                    "precommit_validation", "plan_application"})
                self.assertGreater(
                    a["lp_breakdown_seconds"]["solve"]["total"], 0)
            else:
                self.assertIsNone(a["lp_breakdown_seconds"])
                self.assertTrue(all(s["stages"] == {} for s in run["steps"]))
            ttft = a["latency_by_class"][fls.SLO_CLASS]["ttft"]
            self.assertEqual((ttft["cohort"], ttft["observed"]), (12, 12))

    def test_requests_enter_only_after_their_arrival(self):
        workload = fls.make_workload(seed=2, num_requests=3, interval=0.05,
                                     prompt_range=(8, 16),
                                     output_range=(2, 2))
        run, _ = self._run("lp", workload, drain_seconds=5.0)
        self.assertIsNone(run["failure"])
        for c in run["cohort"]:
            self.assertGreaterEqual(c["registered_at"], c["arrival_time"])

    def test_saved_lp_problem_round_trips(self):
        workload = fls.make_workload(seed=5, **SMALL)
        run, _ = self._run("lp", workload, drain_seconds=10.0,
                           save_problems_every=3)
        saved = [s for s in run["steps"] if "lp_problem" in s]
        self.assertTrue(saved)
        record = saved[0]["lp_problem"]
        problem = eip.problem_from_record(record)
        self.assertNotIsInstance(lrs.validate_problem(problem), lrs.Failure)
        self.assertEqual(to_jsonable(problem), record)
        self.assertIsInstance(lrs.solve_and_extract(problem),
                              lrs.SchedulingSuccess)

    def test_drain_limit_keeps_unfinished_work_visible(self):
        workload = fls.make_workload(seed=1, num_requests=4, interval=0.0,
                                     prompt_range=(8, 8),
                                     output_range=(50, 50))
        run, a = self._run("sarathi", workload, drain_seconds=0.0)
        self.assertEqual(a["stop_reason"], "drain_limit")
        self.assertEqual((a["offered"], a["unfinished"]), (4, 4))
        ttft = a["latency_by_class"][fls.SLO_CLASS]["ttft"]
        self.assertEqual(ttft["observed"], 0)

    def test_schedule_delay_control_waits_after_each_decision(self):
        workload = fls.make_workload(seed=3, **SMALL)
        config = fls.policy_config("sarathi", chunk_size=32, max_num_seqs=8,
                                   schedule_delay=0.002)
        engine = fls.build_cpu_engine(config, 256)
        run = fls.run_workload(engine, config, workload, (0.05, 0.02),
                               label="delay", drain_seconds=10.0)
        self.assertIsNone(run["failure"])
        steps = [s for s in run["steps"] if s["scheduled"]]
        self.assertTrue(steps)
        for s in steps:
            self.assertGreaterEqual(s["added_delay_seconds"], 0.002)
            self.assertGreaterEqual(s["schedule_seconds"],
                                    s["added_delay_seconds"])
        a = fls.analyze_run(run, config)
        self.assertGreaterEqual(a["added_delay_seconds"]["median"], 0.002)
        with self.assertRaises(CheckFailure):
            fls.policy_config("sarathi", chunk_size=32, max_num_seqs=8,
                              schedule_delay=-1.0)

    def test_tight_cache_reports_preemption_repeated_work_and_resume(self):
        # Four 30-token prompts with 40 outputs each need 5 blocks apiece
        # (20 in all); 12 blocks force Sarathi to preempt and recompute.
        workload = fls.make_workload(seed=1, num_requests=4, interval=0.0,
                                     prompt_range=(30, 30),
                                     output_range=(40, 40))
        config = _small_config("sarathi")
        engine = fls.build_cpu_engine(config, 12)
        run = fls.run_workload(engine, config, workload, (0.05, 0.02),
                               label="tight", drain_seconds=10.0)
        self.assertIsNone(run["failure"])
        a = fls.analyze_run(run, config)
        m = a["memory_and_pressure"]
        self.assertEqual(a["stop_reason"], "drained")
        self.assertGreater(m["preemptions"], 0)
        self.assertEqual(m["preemptions"], a["preemptions"])
        self.assertGreater(m["repeated_prefill_tokens"], 0)
        self.assertLessEqual(m["peak_used_blocks"], 12)
        self.assertEqual(m["total_blocks"], 12)
        self.assertEqual(m["never_resumed"], 0)
        self.assertIsNotNone(m["resume_to_next_token_seconds"])
        self.assertIsNotNone(m["preemption_to_readmission_seconds"])
        # Victims had their 30-token prompt plus some outputs.
        self.assertGreater(m["victim_context_tokens"]["median"], 30)
        # Shared stop rule: evicted requests stop at max_tokens.
        self.assertEqual(m["output_count_mismatches"], [])
        self.assertEqual(len(run["clock"].events), 4 * 40)

    def test_discard_penalty_reduces_lp_evictions_under_pressure(self):
        workload = fls.make_workload(seed=1, num_requests=4, interval=0.0,
                                     prompt_range=(30, 30),
                                     output_range=(40, 40))
        results = {}
        for kappa in (0.0, 1 / 32):
            config = fls.policy_config(
                "lp", chunk_size=32, max_num_seqs=8,
                prompt_tokens_per_decode=32, discard_penalty_per_token=kappa)
            engine = fls.build_cpu_engine(config, 12)
            run = fls.run_workload(engine, config, workload, (0.05, 0.02),
                                   label=f"k{kappa}", drain_seconds=10.0)
            self.assertIsNone(run["failure"])
            a = fls.analyze_run(run, config)
            m = a["memory_and_pressure"]
            self.assertEqual((a["stop_reason"], a["finished"]), ("drained", 4))
            self.assertEqual(m["output_count_mismatches"], [])
            results[kappa] = m
        self.assertLessEqual(results[1 / 32]["preemptions"],
                             results[0.0]["preemptions"])
        self.assertLessEqual(results[1 / 32]["repeated_prefill_tokens"],
                             results[0.0]["repeated_prefill_tokens"])

    def test_ample_cache_reports_no_pressure(self):
        workload = fls.make_workload(seed=7, **SMALL)
        _, a = self._run("sarathi", workload, drain_seconds=10.0)
        m = a["memory_and_pressure"]
        self.assertEqual((m["preemptions"], m["repeated_prefill_tokens"],
                          m["output_count_mismatches"]), (0, 0, []))
        self.assertGreater(m["peak_used_blocks"], 0)

    def test_offline_compare_times_both_planners_on_saved_problems(self):
        workload = fls.make_workload(seed=5, **SMALL)
        run, _ = self._run("lp", workload, drain_seconds=10.0,
                           save_problems_every=4)
        saved = [s["lp_problem"] for s in run["steps"] if "lp_problem" in s]
        self.assertTrue(saved)
        rows = [flo.compare_problem(r, repeats=2) for r in saved]
        for row in rows:
            self.assertEqual((row["ph1_status"], row["exact_status"]),
                             ("SchedulingSuccess", "IntegerOptimum"))
            self.assertGreater(row["ph1_seconds"], 0)
            self.assertGreater(row["exact_seconds"], 0)
            self.assertIn(row["comparison"]["attribution"], {
                "identical_actions", "tied_optimum_different_actions",
                "extraction_loss"})
        summary = flo.summarize(rows)
        self.assertEqual((summary["problems"], summary["comparable"],
                          summary["ph1_failures"], summary["exact_failures"]),
                         (len(rows), len(rows), 0, 0))
        self.assertGreaterEqual(summary["extraction_loss"]["max"], -1e-9)

    def test_cli_cpu_run_writes_artifacts(self):
        with tempfile.TemporaryDirectory() as tmp:
            out = Path(tmp) / "run"
            argv = ["--policy", "lp", "--chunk-size", "32", "--max-num-seqs",
                    "8", "--prompt-tokens-per-decode", "1",
                    "--ttft-target", "0.05", "--tbt-target", "0.02",
                    "--seed", "1", "--rate", "500", "--num-requests", "10",
                    "--prompt-range", "8", "40", "--output-range", "2", "4",
                    "--drain-seconds", "10", "--warmup-requests", "3",
                    "--cpu", "--cpu-blocks", "256", "--output-dir", str(out)]
            self.assertEqual(fls.main(argv), 0)
            summary = json.loads((out / "summary.json").read_text())
            self.assertTrue(summary["validation_passed"])
            self.assertEqual(summary["warmup"]["stop_reason"], "drained")
            workload = json.loads((out / "workload.json").read_text())
            self.assertEqual(summary["workload"]["sha256"],
                             fls.workload_hash(workload))
            for name in ("run.json", "per_request.json", "cleanup.json"):
                self.assertTrue((out / name).is_file(), name)
            tail = summary["analysis"]["tail"]
            self.assertEqual(set(tail["ttft_seconds"]),
                             {"p50", "p90", "p99", "max"})
            self.assertIsNotNone(tail["stream_max_gap_seconds"])
            self.assertEqual(len(tail["ttft_by_arrival_quarter"]), 4)
            nonempty = summary["analysis"]["nonempty_scheduling_seconds"]
            self.assertEqual(nonempty["count"],
                             summary["analysis"]["batch_mix"]["nonempty"])


class OldestFirstAndReserveTest(unittest.TestCase):

    def _captured(self):
        # A resident decode (arrived 3rd), a resident partial prefill
        # (arrived 2nd), and a waiting request evicted earlier (arrived 1st,
        # so it keeps the oldest place).
        decode = _resident(0, remaining=0, output_len=2, arrival=0.3)
        prefill = _resident(1, remaining=12, output_len=0, arrival=0.2)
        evicted = dataclass_replace(
            _resident(2, remaining=34, output_len=0, arrival=0.1),
            ownership=lsm.OWNERSHIP_WAITING, status="WAITING",
            preemption_eligible=False, prompt_tokens_processed=0,
            physical_block_count=0)
        newest = dataclass_replace(evicted, raw_seq_id=3, request_id="3",
                                   order_key=(3,), arrival_time=0.4)
        return lsm.CapturedState(
            snapshot_id="t", snapshot_time=1.0, scheduler_iteration_id=0,
            num_pipeline_stages=1, num_running_batches=0, resident_count=2,
            resident_limit=4, max_model_len=64, block_size=16,
            total_blocks=32, free_physical_blocks=20, watermark_blocks=0,
            requests=(decode, prefill, evicted, newest),
            running_order=(0, 1), arrived_waiting_order=(2, 3))

    def test_ranks_count_later_arrivals(self):
        self.assertEqual(fls.arrival_ranks(self._captured()),
                         {2: 3, 1: 2, 0: 1, 3: 0})

    def test_prompt_reward_steps_by_age_and_decodes_are_unchanged(self):
        cache = {}
        policy = functools.partial(
            fls.fixed_load_utility, timing={}, b_max=32, c_max=32,
            decode_weight=1.0, boost=False, age_order_step=1 / 16,
            rank_cache=cache)
        out = lsm.construct_coefficients(self._captured(), policy)
        self.assertEqual(out[0].decode_utility, 1.0)  # decode: no factor
        self.assertEqual(out[0].prefill_token_utility, 0.0)
        self.assertAlmostEqual(out[1].prefill_token_utility, (1 + 2 / 16) / 32)
        self.assertAlmostEqual(out[2].prefill_token_utility, (1 + 3 / 16) / 32)
        self.assertAlmostEqual(out[3].prefill_token_utility, 1 / 32)
        self.assertEqual(list(cache), ["t"])  # ranks computed once
        self.assertEqual([u.preemption_penalty for u in out],
                         [1.0, 1.0, 0.0, 0.0])

    def test_step_too_large_for_the_universe_fails(self):
        policy = functools.partial(
            fls.fixed_load_utility, timing={}, b_max=32, c_max=32,
            decode_weight=1.0, boost=False, age_order_step=1 / 3)
        # 4 requests: spread 1 + 3 * eps must stay below 2.
        with self.assertRaises(CheckFailure):
            policy(self._captured(), self._captured().requests[1])
        failure = lsm.construct_coefficients(self._captured(), policy)
        self.assertIsInstance(failure, lsm.MappingFailure)
        self.assertIn("spread", failure.reason)

    def test_options_are_recorded_and_checked(self):
        lp = fls.policy_config("lp", chunk_size=32, max_num_seqs=8,
                               prompt_tokens_per_decode=32,
                               age_order_step=1 / 1024,
                               reserve_blocks_per_resident=0.5)
        self.assertEqual((lp["age_order_step"],
                          lp["reserve_blocks_per_resident"]), (1 / 1024, 0.5))
        sarathi = fls.policy_config("sarathi", chunk_size=32, max_num_seqs=8,
                                    reserve_blocks_per_resident=1.0)
        self.assertEqual(sarathi["reserve_blocks_per_resident"], 1.0)
        for bad in (dict(age_order_step=0.1), dict(age_order_step=-1.0),
                    dict(reserve_blocks_per_resident=-1.0)):
            with self.assertRaises(CheckFailure):
                fls.policy_config("sarathi", chunk_size=32, max_num_seqs=8,
                                  **bad)

    def _tight(self, config):
        workload = fls.make_workload(seed=1, num_requests=4, interval=0.0,
                                     prompt_range=(30, 30),
                                     output_range=(40, 40))
        engine = fls.build_cpu_engine(config, 12)
        run = fls.run_workload(engine, config, workload, (0.05, 0.02),
                               label="tight", drain_seconds=10.0)
        self.assertIsNone(run["failure"])
        a = fls.analyze_run(run, config)
        self.assertEqual((a["stop_reason"], a["finished"]), ("drained", 4))
        self.assertEqual(a["memory_and_pressure"]["output_count_mismatches"],
                         [])
        return engine, run, a

    def test_reserve_sets_the_shared_watermark_for_both_policies(self):
        for policy in ("sarathi", "lp"):
            base = dict(chunk_size=32, max_num_seqs=8)
            if policy == "lp":
                base.update(prompt_tokens_per_decode=32,
                            age_order_step=1 / 1024)
            plain = fls.policy_config(policy, **base)
            reserved = fls.policy_config(policy, **base,
                                         reserve_blocks_per_resident=1.0)
            _, _, a0 = self._tight(plain)
            engine, run, a1 = self._tight(reserved)
            # 12 blocks: native watermark 0, so the reserve is one block per
            # resident at decision start.
            for s in run["steps"]:
                self.assertIsNotNone(s["watermark_blocks"], policy)
            self.assertGreater(a1["watermark_blocks"]["max"], 0, policy)
            self.assertEqual(engine.scheduler.block_manager.watermark_blocks,
                             0, policy)  # restored after the run
            self.assertLessEqual(a1["preemptions"], a0["preemptions"], policy)
            self.assertEqual(a0["watermark_blocks"]["max"], 0, policy)

    def test_validation_reuse_leaves_decisions_unchanged(self):
        workload = fls.make_workload(seed=1, num_requests=4, interval=0.0,
                                     prompt_range=(30, 30),
                                     output_range=(40, 40))
        traces = {}
        native = lrs.validate_problem
        for reuse in (True, False):
            # Boost off: the boost reads wall-clock time, so with it on the
            # two runs could differ for reasons unrelated to validation.
            config = fls.policy_config("lp", chunk_size=32, max_num_seqs=8,
                                       prompt_tokens_per_decode=32,
                                       boost=False, validation_reuse=reuse)
            self.assertEqual(config["validation_reuse"], reuse)
            engine = fls.build_cpu_engine(config, 12)
            run = fls.run_workload(engine, config, workload, (0.05, 0.02),
                                   label=f"reuse{reuse}", drain_seconds=10.0)
            self.assertIsNone(run["failure"])
            self.assertIs(lrs.validate_problem, native)  # restored
            traces[reuse] = [(s["scheduled"], s["preempted"])
                             for s in run["steps"]]
        self.assertTrue(any(p for _, p in traces[True]))  # evictions occur
        self.assertEqual(traces[True], traces[False])
        with self.assertRaises(CheckFailure):
            fls.policy_config("sarathi", chunk_size=32, max_num_seqs=8,
                              validation_reuse=False)

    def test_oldest_first_lp_drains_under_pressure(self):
        config = fls.policy_config("lp", chunk_size=32, max_num_seqs=8,
                                   prompt_tokens_per_decode=32,
                                   age_order_step=1 / 1024)
        _, run, a = self._tight(config)
        self.assertEqual(len(run["clock"].events), 4 * 40)


if __name__ == "__main__":
    unittest.main()
