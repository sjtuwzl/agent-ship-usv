# -*- coding: utf-8 -*-
"""Fast unit tests for Day 3 Prior-LGBO (decaying GP prior mean bias)."""

import json
import unittest
from unittest import mock

import numpy as np

from downstream import llambo_warmstart, solver, strategies


def _unit_point(strategy, overrides=None):
    """Build a normalized ``[0, 1]^d`` point with optional per-param values."""
    unit = np.full(strategy.dim, 0.5, dtype=float)
    for name, value in (overrides or {}).items():
        unit[strategy.names.index(name)] = float(value)
    return unit


def _calib_with_safe_rate(strategy_name, safe_count, total_count):
    """Build a minimal calibration archive with a known safe rate."""
    params = strategies.get_strategy(strategy_name).default()
    rows = []
    for idx in range(int(total_count)):
        rows.append({
            "strategy": strategy_name,
            "param_idx": int(idx),
            "seed": 0,
            "capture_time": 80.0 + float(idx),
            "min_pair_dist": 3.0,
            "sector_gap": 180.0,
            "collision_steps": 0.0 if idx < int(safe_count) else 4.0,
            "path_length": 100.0,
            "thrust_peak": 10.0,
            "turn_time": 2.0,
            "params": dict(params),
        })
    return {
        "fidelity": "B2",
        "executor": "otter",
        "n_samples_per_strategy": int(total_count),
        "seeds": [0],
        "strategies": [strategy_name],
        "scenarios": ["straight"],
        "by_scenario": {
            "straight": {
                "capture_rate": 1.0,
                "quantiles": {},
                "by_strategy": {
                    strategy_name: {
                        "capture_rate": 1.0,
                        "quantiles": {},
                    },
                },
                "feasible_samples": rows,
                "n_samples": len(rows),
            },
        },
    }


class TestPriorMeanBias(unittest.TestCase):
    def test_prior_mean_shifts_mean_preserves_covariance(self):
        strategy = strategies.get_strategy("sector_lock")
        rng = np.random.default_rng(11)
        preferred = _unit_point(strategy, {"goal_r": 1.0 / 6.0})
        X = np.vstack([preferred, rng.random((7, strategy.dim))])
        y = rng.normal(size=8)
        Xs = np.vstack([
            preferred,
            _unit_point(strategy, {"goal_r": 5.0 / 6.0}),
            rng.random((20, strategy.dim)),
        ])
        prefs = {
            "goal_r": {"bin": "low", "confidence": 1.0},
        }
        plain = solver.BOSearcher(strategy, budget=10, seed=0)
        biased = solver.BOSearcher(
            strategy, budget=10, seed=0,
            prior_prefs=prefs, prior_weight=0.6, prior_decay=0.25)
        plain._fit(X, y)
        biased._fit(X, y)
        self.assertTrue(np.allclose(plain.ls, biased.ls))

        m_plain, s_plain = plain._predict(X, y, Xs)
        m_biased, s_biased = biased._predict(X, y, Xs)

        # Covariance kernel and posterior std are strictly unchanged.
        self.assertTrue(np.allclose(s_plain, s_biased, atol=1e-12, rtol=0.0))
        # Minimization: the preferred region is shifted downward.
        self.assertLess(float(m_biased[0]), float(m_plain[0]) - 1e-6)
        prior_at_pref = biased._prior_mean(preferred.reshape(1, -1), 8)
        self.assertLess(float(prior_at_pref[0]), 0.0)

        # Direct prior mean checks: disabled / neutral / zero weight -> zeros.
        self.assertTrue(np.all(plain._prior_mean(Xs, 8) == 0.0))
        neutral = solver.BOSearcher(
            strategy, budget=10, seed=0,
            prior_prefs={"goal_r": {"bin": "neutral", "confidence": 1.0}})
        self.assertTrue(np.all(neutral._prior_mean(Xs, 8) == 0.0))
        disabled = solver.BOSearcher(
            strategy, budget=10, seed=0,
            prior_prefs=prefs, prior_weight=0.0)
        self.assertTrue(np.all(disabled._prior_mean(Xs, 8) == 0.0))

    def test_prior_weight_decays_and_observations_override(self):
        strategy = strategies.get_strategy("sector_lock")
        prefs = {"goal_r": {"bin": "low", "confidence": 1.0}}
        searcher = solver.BOSearcher(
            strategy, budget=10, seed=0,
            prior_prefs=prefs, prior_weight=0.6, prior_decay=0.25)
        query = _unit_point(strategy, {"goal_r": 1.0 / 6.0}).reshape(1, -1)

        # Effective weight w(n) = w0 / (1 + gamma * n): strictly decaying.
        n_values = (0, 1, 2, 4, 8, 16)
        magnitudes = []
        for n_obs in n_values:
            mean = searcher._prior_mean(query, n_obs)
            magnitudes.append(abs(float(mean[0])))
            expected = 0.6 / (1.0 + 0.25 * float(n_obs))
            self.assertAlmostEqual(magnitudes[-1], expected, places=12)
        for earlier, later in zip(magnitudes, magnitudes[1:]):
            self.assertGreater(earlier, later)
        self.assertGreater(magnitudes[0], 0.0)

        # Injecting high-score (bad) observations in the preferred region can
        # override the downward prior mean via the GP residual correction.
        X = np.tile(0.5, (6, strategy.dim))
        goal_values = (1.0 / 6.0, 0.2, 0.8, 0.9, 0.5, 0.7)
        for row, value in enumerate(goal_values):
            X[row, strategy.names.index("goal_r")] = value
        y_low = np.array([0.0, 0.5, 1.0, 1.2, 0.6, 0.9], dtype=float)
        y_high = np.array([10.0, 9.0, 1.0, 1.2, 0.6, 0.9], dtype=float)

        m_low, _ = searcher._predict(X, y_low, query)
        m_high, _ = searcher._predict(X, y_high, query)
        prior_only = float(searcher._prior_mean(query, X.shape[0])[0])
        self.assertLess(prior_only, 0.0)
        self.assertGreater(float(m_high[0]), prior_only)
        self.assertGreater(float(m_high[0]), float(m_low[0]) + 1.0)


class TestAdaptivePriorWeight(unittest.TestCase):
    def test_adaptive_prior_weight_scales_with_b3_and_safe_rate(self):
        from downstream import prior_distiller

        healthy = _calib_with_safe_rate("sector_lock", 8, 10)
        profile = prior_distiller.distill_strategy_profile(
            healthy, "straight", "sector_lock")
        self.assertGreaterEqual(float(profile["safe_rate"]), 0.35)

        healthy_b2 = solver.compute_adaptive_prior_weight(
            healthy, "straight", "sector_lock",
            fidelity="B2", base_weight=0.6)
        self.assertAlmostEqual(healthy_b2, 0.6, places=12)

        healthy_b3 = solver.compute_adaptive_prior_weight(
            healthy, "straight", "sector_lock",
            fidelity="B3", base_weight=0.6)
        self.assertLessEqual(healthy_b3, 0.18)
        self.assertGreater(healthy_b3, 0.0)

        low = _calib_with_safe_rate("sector_lock", 1, 10)
        low_b2 = solver.compute_adaptive_prior_weight(
            low, "straight", "sector_lock",
            fidelity="B2", base_weight=0.6)
        self.assertLessEqual(low_b2, 0.18)
        self.assertGreater(low_b2, 0.0)

        default_b2 = solver.compute_adaptive_prior_weight(
            None, "straight", "sector_lock",
            fidelity="B2", base_weight=0.6)
        self.assertAlmostEqual(default_b2, 0.6, places=12)


class TestSelectLgboPrior(unittest.TestCase):
    def test_select_lgbo_prior_parses_and_fallbacks(self):
        payload = {
            "strategy_order": ["apf", "not_a_strategy", "apf", "intercept"],
            "region_preferences": {
                "r_ring": {"bin": "low", "confidence": 1.7},
                "k_att": {"bin": "high", "confidence": -0.4},
                "k_rep": {"bin": "extreme", "confidence": 0.9},
                "d_rep": {"bin": "neutral", "confidence": "bad"},
                "not_a_param": {"bin": "mid", "confidence": 0.5},
            },
        }
        client = mock.Mock()
        client.ask_json.return_value = json.dumps(payload)

        result = llambo_warmstart.select_lgbo_prior(
            client,
            "目标直线逃跑，尽快围住并保持间距。",
            {
                "constraints": [
                    {"metric": "min_pair_dist", "level": "high"}],
                "objectives": [
                    {"metric": "capture_time", "level": "medium"}],
                "priority": ["min_pair_dist", "capture_time"],
            },
            "straight",
            calib=None,
        )

        self.assertEqual(result["strategy"], "apf")
        self.assertTrue(result["raw_valid"])
        self.assertFalse(result["used_fallback"])
        self.assertEqual(
            set(result["strategy_order"]),
            set(strategies.STRATEGY_NAMES))
        self.assertEqual(len(result["strategy_order"]), len(
            strategies.STRATEGY_NAMES))
        self.assertNotIn("not_a_strategy", result["strategy_order"])
        self.assertEqual(result["strategy_order"][0], "apf")

        prefs = result["region_preferences"]
        self.assertEqual(set(prefs.keys()), {"r_ring", "k_att", "d_rep"})
        self.assertEqual(prefs["r_ring"]["bin"], "low")
        self.assertAlmostEqual(prefs["r_ring"]["confidence"], 1.0)
        self.assertEqual(prefs["k_att"]["bin"], "high")
        self.assertAlmostEqual(prefs["k_att"]["confidence"], 0.0)
        self.assertEqual(prefs["d_rep"]["bin"], "neutral")
        self.assertAlmostEqual(prefs["d_rep"]["confidence"], 0.0)

        self.assertEqual(client.ask_json.call_count, 1)
        call = client.ask_json.call_args
        self.assertEqual(call.kwargs.get("tag"), "lgbo_prior")
        user_msg = call.args[1]
        self.assertIn("strategy_order", user_msg)
        self.assertIn("region_preferences", user_msg)
        self.assertNotIn("Physical prior cards", user_msg)

        # Malformed response: safe fallback, complete order, no preferences.
        bad_client = mock.Mock()
        bad_client.ask_json.return_value = "not a JSON object"
        bad = llambo_warmstart.select_lgbo_prior(
            bad_client, "任务", {"constraints": [], "objectives": [],
                                "priority": []}, "straight", calib=None)
        self.assertFalse(bad["raw_valid"])
        self.assertTrue(bad["used_fallback"])
        self.assertIn(bad["strategy"], strategies.STRATEGY_NAMES)
        self.assertEqual(
            set(bad["strategy_order"]), set(strategies.STRATEGY_NAMES))
        self.assertEqual(bad["region_preferences"], {})

        # Client failure: swallowed and falls back safely as well.
        boom_client = mock.Mock()
        boom_client.ask_json.side_effect = RuntimeError("llm down")
        boom = llambo_warmstart.select_lgbo_prior(
            boom_client, "任务", {}, "straight", calib=None)
        self.assertFalse(boom["raw_valid"])
        self.assertTrue(boom["used_fallback"])
        self.assertIn(boom["strategy"], strategies.STRATEGY_NAMES)


class TestStage3PriorLgboRegistration(unittest.TestCase):
    def test_prior_lgbo_arm_registered_in_stage3(self):
        from benchmarks import run_stage3_otter

        self.assertIn("prior_lgbo", run_stage3_otter.ARM_ORDER)
        self.assertEqual(
            run_stage3_otter.ARM_LABELS["prior_lgbo"], "Prior-LGBO")
        self.assertEqual(
            run_stage3_otter.ARM_BUDGET_GROUP["prior_lgbo"], "cold_start")
        self.assertTrue(callable(
            getattr(run_stage3_otter, "_run_prior_lgbo", None)))
        pairs = run_stage3_otter._PAIRED_COMPARISONS
        self.assertIn(("prior_lgbo", "calib_bo"), pairs)
        self.assertIn(("prior_lgbo", "hybrid_llambo"), pairs)


class TestSeedPassAggregation(unittest.TestCase):
    def test_per_seed_pass_rate_reports_four_of_five_as_point_eight(self):
        from benchmarks import run_stage3_otter

        holdout_seeds = (100, 101, 102, 103, 104)
        four_of_five = [
            {
                "seed": seed,
                "passed": (index < 4),
                "captured": True,
                "collision_steps": 0.0,
            }
            for index, seed in enumerate(holdout_seeds)
        ]
        five_of_five = [
            {
                "seed": seed,
                "passed": True,
                "captured": True,
                "collision_steps": 0.0,
            }
            for seed in holdout_seeds
        ]
        rows = [{
            "id": "cx_01",
            "arms": {
                "calib_bo": {
                    "passed": False,
                    "captured": True,
                    "collision_steps": 0.0,
                    "strategy": "sector_lock",
                    "n_search_evals": 12,
                    "holdout_per_seed": four_of_five,
                    "bo_trace": [],
                    "bo_trace_summary": {},
                },
                "prior_lgbo": {
                    "passed": True,
                    "captured": True,
                    "collision_steps": 0.0,
                    "strategy": "sector_lock",
                    "n_search_evals": 12,
                    "holdout_per_seed": five_of_five,
                    "bo_trace": [],
                    "bo_trace_summary": {},
                },
            },
        }]

        summary = run_stage3_otter._summarize_rows(
            rows, budget=12, arms=["calib_bo", "prior_lgbo"])
        pooled = run_stage3_otter._pooled_holdout_summary(
            rows, arms=["calib_bo", "prior_lgbo"])

        self.assertAlmostEqual(
            summary["calib_bo"]["per_seed_pass_rate"], 0.8, places=12)
        self.assertAlmostEqual(
            pooled["calib_bo"]["per_seed_pass_rate"], 0.8, places=12)
        self.assertAlmostEqual(
            summary["prior_lgbo"]["per_seed_pass_rate"], 1.0, places=12)
        self.assertAlmostEqual(
            pooled["prior_lgbo"]["per_seed_pass_rate"], 1.0, places=12)

        # Strict conjunction remains separate from the per-seed rate.
        self.assertEqual(summary["calib_bo"]["holdout_passed"], 0)
        self.assertEqual(pooled["calib_bo"]["passed"], 0)
        self.assertEqual(pooled["prior_lgbo"]["passed"], 1)

        compact = run_stage3_otter._compact_per_seed(four_of_five)
        self.assertEqual(
            [item["passed"] for item in compact],
            [True, True, True, True, False])
        self.assertEqual(
            [item["seed"] for item in compact], list(holdout_seeds))

        multi = run_stage3_otter._summarize_across_seeds(
            {0: summary}, [0], arms=["calib_bo"])
        self.assertAlmostEqual(
            multi["calib_bo"]["per_seed_pass_rate"]["mean"],
            0.8, places=12)


class TestComplexStraitPilotModule(unittest.TestCase):
    def test_complex_tasks_valid_and_seed_isolation_rejects_overlap(self):
        from benchmarks import run_complex_lgbo
        from downstream import spec_eval

        self.assertEqual(
            [str(task["id"]) for task in run_complex_lgbo.TASKS],
            ["cx_01", "cx_02", "cx_03"])
        expected = {
            "cx_01": {
                "capture_time": 95.0,
                "min_pair_dist": 2.5,
                "collision_steps": 0.0,
            },
            "cx_02": {
                "capture_time": 110.0,
                "min_pair_dist": 3.5,
                "collision_steps": 0.0,
            },
            "cx_03": {
                "capture_time": 85.0,
                "sector_gap": 240.0,
                "collision_steps": 0.0,
            },
        }
        expected_priority = {
            "cx_01": ["collision_steps", "capture_time", "min_pair_dist"],
            "cx_02": ["collision_steps", "min_pair_dist", "capture_time"],
            "cx_03": ["collision_steps", "capture_time", "sector_gap"],
        }
        for task in run_complex_lgbo.TASKS:
            task_id = str(task["id"])
            self.assertEqual(task["scenario"], "strait_blockade")
            self.assertTrue(str(task.get("text") or "").strip())
            self.assertEqual(task["thresholds"], expected[task_id])
            self.assertEqual(task["priority"], expected_priority[task_id])

            semantic_spec, grounded_spec = (
                run_complex_lgbo.build_task_specs(task))
            self.assertTrue(
                spec_eval.validate_spec(semantic_spec)["valid"])
            self.assertTrue(
                spec_eval.validate_spec(grounded_spec)["valid"])
            self.assertEqual(
                grounded_spec["priority"], expected_priority[task_id])
            self.assertEqual(
                float(grounded_spec["thresholds"]["collision_steps"]), 0.0)
            for metric, threshold in expected[task_id].items():
                self.assertAlmostEqual(
                    float(grounded_spec["thresholds"][metric]),
                    threshold, places=9)
            cached = run_complex_lgbo.TASK_SPECS[task_id]
            self.assertEqual(cached[0], semantic_spec)
            self.assertEqual(cached[1], grounded_spec)

        self.assertTrue(run_complex_lgbo.validate_seed_isolation(
            (0, 1), (2, 3), (100, 101, 102, 103, 104)))
        with self.assertRaises(ValueError):
            run_complex_lgbo.validate_seed_isolation(
                (0, 1), (1, 2), (100, 101, 102, 103, 104))
        with self.assertRaises(ValueError):
            run_complex_lgbo.validate_seed_isolation(
                (0, 1), (2, 3), (0, 101, 102, 103, 104))
        with self.assertRaises(ValueError):
            run_complex_lgbo.validate_seed_isolation(
                (0, 1), (2, 3), (3, 101, 102, 103, 104))


if __name__ == "__main__":
    unittest.main()
