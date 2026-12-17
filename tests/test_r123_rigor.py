# -*- coding: utf-8 -*-
"""Stage-3 OTTER rigor utilities and arm/metadata invariants."""
import math
import unittest

from benchmarks import e4_dataset, run_stage3_otter


class TestValidateSeedSplits(unittest.TestCase):
    def test_disjoint_splits_pass(self):
        result = run_stage3_otter.validate_seed_splits(
            (0, 1), (2, 3), (100, 101, 102, 103, 104))
        self.assertTrue(result)

    def test_overlap_calib_vs_search_raises(self):
        with self.assertRaises(ValueError):
            run_stage3_otter.validate_seed_splits(
                (0, 1), (1, 2), (100, 101, 102, 103, 104))

    def test_overlap_calib_vs_holdout_raises(self):
        with self.assertRaises(ValueError):
            run_stage3_otter.validate_seed_splits(
                (0, 1), (2, 3), (1, 101, 102, 103, 104))

    def test_overlap_search_vs_holdout_raises(self):
        with self.assertRaises(ValueError):
            run_stage3_otter.validate_seed_splits(
                (0, 1), (2, 3), (100, 101, 102, 103, 2))

    def test_allow_overlap_bypasses_check(self):
        result = run_stage3_otter.validate_seed_splits(
            (0, 1), (1, 2), (2, 3), allow_overlap=True)
        self.assertTrue(result)


class TestWilsonCI(unittest.TestCase):
    def test_wilson_ci_cases_are_valid(self):
        for k, n in ((0, 10), (10, 10), (5, 10)):
            with self.subTest(k=k, n=n):
                lo, hi = run_stage3_otter.wilson_ci(k, n)
                self.assertIsInstance(lo, float)
                self.assertIsInstance(hi, float)
                self.assertTrue(0.0 <= lo <= 100.0, (lo, hi))
                self.assertTrue(0.0 <= hi <= 100.0, (lo, hi))
                self.assertLessEqual(lo, hi)


class TestMcNemarExactP(unittest.TestCase):
    def test_identical_lists_return_one(self):
        flags = [True, False, True, False, True]
        p_value = run_stage3_otter.mcnemar_exact_p(flags, list(flags))
        self.assertAlmostEqual(p_value, 1.0, places=12)

    def test_strongly_discordant_is_significant(self):
        a_flags = [True] * 10
        b_flags = [False] * 10
        p_value = run_stage3_otter.mcnemar_exact_p(a_flags, b_flags)
        self.assertLess(p_value, 0.01)


class TestPairedBootstrapCI(unittest.TestCase):
    def test_paired_bootstrap_ci_is_finite_and_ordered(self):
        a_vals = [1.0, 2.5, 3.0, 4.2, 5.5, 6.0, 7.3, 8.1]
        b_vals = [0.5, 1.5, 2.0, 3.2, 4.0, 5.5, 6.0, 7.0]
        mean_diff, lo, hi = run_stage3_otter.paired_bootstrap_ci(a_vals, b_vals)
        for value in (mean_diff, lo, hi):
            self.assertTrue(math.isfinite(value), value)
        self.assertLessEqual(lo, mean_diff)
        self.assertLessEqual(mean_diff, hi)


class TestArmAndRigorMetadata(unittest.TestCase):
    def test_arm_order_contains_new_arms(self):
        self.assertIn("apf_bo", run_stage3_otter.ARM_ORDER)
        self.assertIn("single_agent_e2e", run_stage3_otter.ARM_ORDER)

    def test_arm_budget_group_covers_all_arms(self):
        allowed = {"cold_start", "offline_calib_warmstart"}
        for arm in run_stage3_otter.ARM_ORDER:
            with self.subTest(arm=arm):
                self.assertIn(arm, run_stage3_otter.ARM_BUDGET_GROUP)
                self.assertIn(run_stage3_otter.ARM_BUDGET_GROUP[arm], allowed)

    def test_rigor18_ids_are_eighteen_unique_e4_cases(self):
        rigor_ids = run_stage3_otter.RIGOR18_IDS
        self.assertEqual(len(rigor_ids), 18)
        self.assertEqual(len(set(rigor_ids)), 18)
        e4_ids = {str(case.get("id")) for case in e4_dataset.E4_CASES}
        for case_id in rigor_ids:
            with self.subTest(case_id=case_id):
                self.assertIn(case_id, e4_ids)


class TestHybridLlamboStep1(unittest.TestCase):
    def test_cbo_extra_candidates_llm_pick_and_fallback(self):
        from unittest import mock

        import numpy as np

        from downstream import solver, strategies

        strategy = strategies.get_strategy("sector_lock")
        searcher = solver.BOSearcher(
            strategy, budget=6, seed=0, n_init=1, constrained=True)
        searcher.ask()
        self.assertEqual(searcher.last_debug.get("picked_source"), "init")
        self.assertEqual(searcher.last_debug.get("n_llm_cand"), 0)
        searcher.tell({"goal_r": 6.0}, 5.0, is_safe=True, perf_score=5.0)
        searcher.tell({"goal_r": 7.0}, 6.0, is_safe=True, perf_score=6.0)
        extra = [{
            "goal_r": 10.0, "mix": 0.5, "phase": 10.0,
            "speed_far": 0.6, "speed_min": 0.3, "damp_r": 12.0,
        }]

        def fake_predict(searcher_obj, X, y, Xs):
            n = Xs.shape[0]
            return np.full(n, -2.0, dtype=float), np.ones(n, dtype=float)

        with mock.patch.object(
                solver.BOSearcher, "_fit", lambda *a, **k: None), \
                mock.patch.object(solver.BOSearcher, "_predict", fake_predict):
            searcher.ask(extra_candidates=extra)
            llm_debug = dict(searcher.last_debug)
            searcher.ask(extra_candidates=["invalid", None])
            rand_debug = dict(searcher.last_debug)

        self.assertEqual(llm_debug.get("phase"), "gp_eic")
        self.assertEqual(llm_debug.get("n_llm_cand"), 1)
        self.assertEqual(llm_debug.get("picked_source"), "llm")
        self.assertTrue(np.isfinite(llm_debug.get("llm_best_acq")))
        self.assertTrue(np.isfinite(llm_debug.get("rand_best_acq")))
        self.assertEqual(rand_debug.get("n_llm_cand"), 0)
        self.assertEqual(rand_debug.get("picked_source"), "random")
        self.assertIsNone(rand_debug.get("llm_best_acq"))
        self.assertTrue(np.isfinite(rand_debug.get("rand_best_acq")))

    def test_propose_llambo_candidates_contrastive_and_clip(self):
        import json

        from downstream import llambo_warmstart, strategies

        class _Client(object):
            def __init__(self, payload):
                self.payload = payload
                self.calls = []

            def ask_json(self, sys_msg, user_msg, tag=""):
                self.calls.append({"user_msg": user_msg, "tag": tag})
                return self.payload

        def _row(score, captured, collided, capture_time):
            return {
                "params": {"goal_r": 6.0, "mix": 1.0},
                "score": score,
                "metrics": {
                    "captured": captured,
                    "capture_time": capture_time,
                    "min_pair_dist": 4.0,
                    "sector_gap": 50.0,
                    "collision_steps": collided,
                },
            }

        history = [
            _row(10.0, True, 0.0, 42.0),
            _row(20.0, True, 0.0, 55.0),
            _row(1000.0, True, 5.0, 30.0),
            _row(500.0, False, 0.0, 90.0),
        ]
        clipped_goal = {
            "goal_r": 999.0, "mix": -5.0, "phase": 500.0,
            "speed_far": 0.95, "speed_min": 0.5, "damp_r": 10.0,
        }
        second = {
            "goal_r": 8.0, "mix": 1.0, "phase": 20.0,
            "speed_far": 0.7, "speed_min": 0.3, "damp_r": 12.0,
        }
        payload = json.dumps({
            "candidates": [clipped_goal, dict(clipped_goal), second],
            "rationale": "Trade speed for clearance.",
        })
        client = _Client(payload)
        result = llambo_warmstart.propose_llambo_candidates(
            client, "encircle quickly", {"constraints": [], "objectives": [],
                                        "priority": []},
            "straight", "sector_lock", history,
            n_candidates=2, alpha=0.1)

        self.assertAlmostEqual(result["y_target"], 9.0, places=9)
        self.assertTrue(result["raw_valid"])
        self.assertEqual(len(result["candidates"]), 2)
        self.assertEqual(client.calls[0]["tag"], "llambo_cand_sample_diag")
        prompt = client.calls[0]["user_msg"]
        for marker in ("[SAFE & CAPTURED]", "[CAPTURED BUT COLLIDED]",
                       "[UNCAPTURED]"):
            self.assertIn(marker, prompt)
        for text in ("score=10.000", "capture_time=42.000",
                     "min_pair_dist=4.000", "sector_gap=50.000",
                     "collision_steps=5.000", "score <= 9.000",
                     "collision_steps == 0", "captured == True"):
            self.assertIn(text, prompt)
        st = strategies.get_strategy("sector_lock")
        expected_first = st.clip(clipped_goal)
        expected_second = st.clip(second)
        for actual, expected in zip(
                result["candidates"], [expected_first, expected_second]):
            for name in st.names:
                self.assertAlmostEqual(
                    actual[name], expected[name], places=12)

    def test_hybrid_llambo_arm_registered(self):
        self.assertIn("hybrid_llambo", run_stage3_otter.ARM_ORDER)
        self.assertEqual(
            run_stage3_otter.ARM_LABELS.get("hybrid_llambo"),
            "Hybrid-LLAMBO")
        self.assertEqual(
            run_stage3_otter.ARM_BUDGET_GROUP.get("hybrid_llambo"),
            "cold_start")
        self.assertIn(
            ("hybrid_llambo", "calib_bo"),
            run_stage3_otter._PAIRED_COMPARISONS)


class TestTrajectoryDiagInjection(unittest.TestCase):
    def test_rollout_otter_returns_trajectory_diag_fields(self):
        from downstream import sim_env, strategies

        params = strategies.get_strategy("sector_lock").default()
        r = sim_env.rollout(
            "straight", 0, params, strategy="sector_lock",
            fidelity="B2", executor="otter")
        keys = (
            "first_collision_t", "collision_type",
            "first_collision_speed", "first_collision_sideslip_deg",
            "min_dist_t", "min_dist_speed", "min_dist_sideslip_deg",
        )
        for key in keys:
            self.assertIn(key, r)
        self.assertIsInstance(r["first_collision_t"], float)
        self.assertIsInstance(r["collision_type"], str)
        for key in ("first_collision_speed", "first_collision_sideslip_deg",
                    "min_dist_t", "min_dist_speed",
                    "min_dist_sideslip_deg"):
            self.assertIsInstance(r[key], float)
            self.assertTrue(math.isfinite(r[key]), (key, r[key]))
            self.assertGreaterEqual(r[key], 0.0, (key, r[key]))
        self.assertIn(r["collision_type"],
                      ("none", "usv_usv", "usv_target", "both"))
        self.assertGreaterEqual(r["first_collision_t"], -1.0)
        if r["first_collision_t"] < 0.0:
            self.assertEqual(r["collision_type"], "none")

    def test_aggregate_rollouts_first_collision_and_type(self):
        from downstream import solver

        rows = [
            {
                "captured": True,
                "collision_steps": 2.0,
                "first_collision_t": 30.0,
                "collision_type": "usv_usv",
                "first_collision_speed": 2.0,
                "first_collision_sideslip_deg": 10.0,
                "max_sideslip_deg": 12.0,
                "min_dist_t": 20.0,
                "min_dist_speed": 1.5,
                "min_dist_sideslip_deg": 5.0,
            },
            {
                "captured": True,
                "collision_steps": 1.0,
                "first_collision_t": 12.5,
                "collision_type": "usv_target",
                "first_collision_speed": 3.0,
                "first_collision_sideslip_deg": 20.0,
                "max_sideslip_deg": 8.0,
                "min_dist_t": 10.0,
                "min_dist_speed": 2.5,
                "min_dist_sideslip_deg": 15.0,
            },
            {
                "captured": True,
                "collision_steps": 0.0,
                "first_collision_t": -1.0,
                "collision_type": "none",
                "first_collision_speed": 0.0,
                "first_collision_sideslip_deg": 0.0,
                "max_sideslip_deg": 4.0,
                "min_dist_t": 40.0,
                "min_dist_speed": 1.0,
                "min_dist_sideslip_deg": 2.0,
            },
        ]
        agg = solver._aggregate_rollouts(rows)
        self.assertAlmostEqual(agg["first_collision_t"], 12.5, places=9)
        self.assertEqual(agg["collision_type"], "both")
        self.assertAlmostEqual(agg["first_collision_speed"], 2.5, places=9)
        self.assertAlmostEqual(
            agg["first_collision_sideslip_deg"], 15.0, places=9)
        self.assertAlmostEqual(agg["max_sideslip_deg"], 12.0, places=9)
        self.assertAlmostEqual(agg["min_dist_t"], 70.0 / 3.0, places=9)

        safe_only = solver._aggregate_rollouts([{
            "captured": True,
            "collision_steps": 0.0,
            "first_collision_t": -1.0,
            "collision_type": "none",
        }])
        self.assertEqual(safe_only["first_collision_t"], -1.0)
        self.assertEqual(safe_only["collision_type"], "none")
        self.assertEqual(safe_only["first_collision_speed"], 0.0)
        self.assertEqual(safe_only["first_collision_sideslip_deg"], 0.0)

    def test_contrastive_history_block_contains_traj_diag(self):
        from downstream import llambo_warmstart

        rows = [
            {
                "params": {"goal_r": 6.0},
                "score": 10.0,
                "metrics": {
                    "captured": True,
                    "capture_time": 42.0,
                    "min_pair_dist": 4.0,
                    "sector_gap": 50.0,
                    "collision_steps": 0.0,
                    "first_collision_t": -1.0,
                    "collision_type": "none",
                    "max_sideslip_deg": 5.0,
                    "min_dist_t": 20.0,
                    "min_dist_speed": 1.2,
                    "min_dist_sideslip_deg": 3.0,
                },
            },
            {
                "params": {"goal_r": 8.0},
                "score": 1000.0,
                "metrics": {
                    "captured": True,
                    "capture_time": 30.0,
                    "min_pair_dist": 1.5,
                    "sector_gap": 60.0,
                    "collision_steps": 2.0,
                    "first_collision_t": 18.0,
                    "collision_type": "usv_usv",
                    "first_collision_speed": 2.4,
                    "first_collision_sideslip_deg": 12.0,
                    "max_sideslip_deg": 14.0,
                    "min_dist_t": 17.5,
                    "min_dist_speed": 2.3,
                    "min_dist_sideslip_deg": 11.0,
                },
            },
            {
                "params": {"goal_r": 10.0},
                "score": 500.0,
                "metrics": {
                    "captured": False,
                    "capture_time": 90.0,
                    "min_pair_dist": 5.0,
                    "sector_gap": 70.0,
                    "collision_steps": 0.0,
                    "first_collision_t": -1.0,
                    "collision_type": "none",
                    "mean_dist_end": 18.0,
                    "sectors_max": 2,
                    "max_sideslip_deg": 4.0,
                    "min_dist_t": 25.0,
                    "min_dist_speed": 1.1,
                    "min_dist_sideslip_deg": 2.0,
                },
            },
        ]
        block = llambo_warmstart._contrastive_history_block(rows)
        for marker in ("[SAFE & CAPTURED]", "[CAPTURED BUT COLLIDED]",
                       "[UNCAPTURED]"):
            self.assertIn(marker, block)
        self.assertEqual(block.count("diag="), 3)
        self.assertIn("collision_type=usv_usv", block)
        self.assertIn("early-approach", block)
        self.assertIn("end_mean_dist=18.000", block)
        self.assertIn("sectors_max=2/3", block)
        self.assertIn("min_dist_t=20.000", block)
        self.assertIn("min_dist_speed=1.200", block)
        self.assertIn("min_dist_sideslip=3.000", block)
        self.assertIn("max_sideslip=5.000", block)


class TestUcbSymmetricTop2(unittest.TestCase):
    def test_optimize_ucb_strategies_allocates_to_safe_arm(self):
        from unittest import mock

        from downstream import sim_env, solver

        def fake_rollout(scenario, seed, params, strategy=None,
                         fidelity=None, executor=None, ctrl_params=None):
            if strategy == "apf":
                return {
                    "captured": False,
                    "collision_steps": 3.0,
                    "capture_time": 90.0,
                    "min_pair_dist": 1.0,
                    "sector_gap": 10.0,
                }
            return {
                "captured": True,
                "collision_steps": 0.0,
                "capture_time": 30.0,
                "min_pair_dist": 6.0,
                "sector_gap": 40.0,
            }

        def score_fn(metrics):
            if not metrics.get("captured"):
                return 1000.0 + float(metrics.get("collision_steps", 0.0))
            if float(metrics.get("collision_steps", 0.0)) > 0.0:
                return 500.0
            return float(metrics.get("capture_time", 0.0))

        budget = 12
        with mock.patch.object(
                sim_env, "rollout", side_effect=fake_rollout):
            result = solver.optimize_ucb_strategies(
                ["apf", "sector_lock"], "straight", score_fn,
                budget=budget, eval_seeds=(0, 1), racing=True,
                n_init_per_arm=3, c_ucb=0.5, lazy_activate=True)

        self.assertEqual(result["strategy"], "sector_lock")
        self.assertGreater(
            result["ucb_alloc"]["sector_lock"],
            result["ucb_alloc"]["apf"])
        self.assertEqual(result["n_evals"], budget)
        self.assertEqual(sum(result["ucb_alloc"].values()), budget)
        self.assertIn("ucb_trace", result)

    def test_lazy_ucb_skips_secondary_when_primary_healthy(self):
        from unittest import mock

        from downstream import sim_env, solver

        seen_strategies = []

        def fake_rollout(scenario, seed, params, strategy=None,
                         fidelity=None, executor=None, ctrl_params=None):
            seen_strategies.append(strategy)
            return {
                "captured": True,
                "collision_steps": 0.0,
                "capture_time": 0.2,
                "min_pair_dist": 6.0,
                "sector_gap": 40.0,
            }

        def score_fn(metrics):
            return float(metrics.get("capture_time", 0.2))

        budget = 12
        with mock.patch.object(
                sim_env, "rollout", side_effect=fake_rollout):
            result = solver.optimize_ucb_strategies(
                ["apf", "sector_lock"], "straight", score_fn,
                budget=budget, lazy_activate=True)

        self.assertEqual(result["n_evals"], budget)
        self.assertEqual(result["ucb_alloc"]["apf"], budget)
        self.assertEqual(result["ucb_alloc"]["sector_lock"], 0)
        self.assertNotIn("sector_lock", seen_strategies)
        events = [
            evt for evt in result["ucb_trace"]
            if evt.get("event") == "lazy_skip_secondary"
        ]
        self.assertEqual(len(events), 1)
        self.assertEqual(events[0]["primary"], "apf")
        self.assertEqual(events[0]["n_safe"], 4)
        self.assertAlmostEqual(events[0]["best_safe_score"], 0.2, places=4)

    def test_ucb_arms_registered_symmetric_cold_start(self):
        for arm in ("calib_ucb_cbo", "hybrid_llambo_ucb"):
            with self.subTest(arm=arm):
                self.assertIn(arm, run_stage3_otter.ARM_ORDER)
                self.assertIn(arm, run_stage3_otter.ARM_LABELS)
                self.assertEqual(
                    run_stage3_otter.ARM_BUDGET_GROUP.get(arm),
                    "cold_start")
        self.assertEqual(
            run_stage3_otter.ARM_LABELS.get("calib_ucb_cbo"),
            "Calib-UCB-CBO")
        self.assertEqual(
            run_stage3_otter.ARM_LABELS.get("hybrid_llambo_ucb"),
            "Hybrid-LLAMBO-UCB")
        pairs = set(run_stage3_otter._PAIRED_COMPARISONS)
        self.assertIn(("hybrid_llambo_ucb", "calib_ucb_cbo"), pairs)
        self.assertIn(("hybrid_llambo_ucb", "calib_bo"), pairs)


if __name__ == "__main__":
    unittest.main()
