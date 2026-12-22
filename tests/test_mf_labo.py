# -*- coding: utf-8 -*-
"""Fast unit tests for Week 2 MF-LABO helpers, gating and Stage 3 arms."""

import unittest
from unittest import mock

import numpy as np

from downstream import sim_env, solver, strategies


class TestMFMath(unittest.TestCase):
    def test_discrepancy_dominance_ratio_and_rho(self):
        self.assertAlmostEqual(
            solver.discrepancy_dominance_ratio(1.0, 1.0, 1.0), 0.5,
            places=12)
        self.assertAlmostEqual(
            solver.discrepancy_dominance_ratio(2.0, 9.0, 1.0),
            9.0 / 11.0, places=12)

        # Boundary cases.
        self.assertEqual(
            solver.discrepancy_dominance_ratio(1.0, 0.0, 1.0), 0.0)
        self.assertEqual(
            solver.discrepancy_dominance_ratio(0.0, 1.0, 1.0), 1.0)
        self.assertEqual(
            solver.discrepancy_dominance_ratio(0.0, 0.0, 1.0), 1.0)

        # Array support and output clipping in [0, 1].
        out = solver.discrepancy_dominance_ratio(
            np.array([0.0, 1.0, 0.0, 2.0, 4.0]),
            np.array([1.0, 0.0, 0.0, 1.0, 0.0]),
            1.0)
        self.assertEqual(out.shape, (5,))
        self.assertTrue(np.all(out >= 0.0))
        self.assertTrue(np.all(out <= 1.0))
        self.assertTrue(np.allclose(
            out, np.array([1.0, 0.0, 1.0, 1.0 / 3.0, 0.0])))

        # Centered ridge regression recovers a positive linear scale.
        x = np.linspace(0.0, 1.0, 20)
        y = 1.2 * x + 0.2
        rho = solver._estimate_koh_rho(x, y, ridge=1e-8)
        self.assertGreater(rho, 0.0)
        self.assertAlmostEqual(rho, 1.2, places=3)

        # Clipping at [lo, hi].
        self.assertAlmostEqual(
            solver._estimate_koh_rho(x, 3.0 * x, ridge=1e-8), 1.5,
            places=12)
        self.assertAlmostEqual(
            solver._estimate_koh_rho(x, -x, ridge=1e-8), 0.0,
            places=12)

        # Sample count < 3 or near-zero variance returns the default.
        self.assertEqual(
            solver._estimate_koh_rho([1.0, 2.0], [1.0, 2.0]), 0.8)
        self.assertEqual(
            solver._estimate_koh_rho(
                [0.5, 0.5, 0.5], [1.0, 2.0, 3.0], default=0.77),
            0.77)


class TestMFLABOGatingMocked(unittest.TestCase):
    def test_optimize_mf_labo_budget_and_gating_mocked(self):
        def fake_rollout(scenario, seed, params, strategy="sector_lock",
                         fidelity="B2", executor="ideal", ctrl_params=None,
                         **kwargs):
            vals = np.array(
                [float(params[k]) for k in sorted(params)], dtype=float)
            low = 0.05 + float(
                np.mean((np.tanh(vals * 0.08) - 0.15) ** 2))
            if executor == "otter":
                score = 1.2 * low + 0.2
            else:
                score = low
            return {
                "captured": True,
                "capture_time": float(score),
                "min_pair_dist": 2.0,
                "sector_gap": 120.0,
                "collision_steps": 0,
                "path_length": 10.0,
                "thrust_peak": 0.0,
                "turn_time": 0.0,
                "sectors_max": 3,
                "mean_dist_end": 0.0,
                "decisions": 1,
                "min_target_dist": 2.0,
                "target_collision_steps": 0,
                "first_collision_t": -1.0,
                "collision_type": "none",
                "first_collision_speed": 0.0,
                "first_collision_sideslip_deg": 0.0,
                "min_dist_t": 0.0,
                "min_dist_speed": 0.0,
                "min_dist_sideslip_deg": 0.0,
                "max_sideslip_deg": 0.0,
                "fidelity": str(fidelity),
                "executor": str(executor),
                "strategy": str(strategy),
            }

        def score_fn(metrics):
            return float(metrics["capture_time"])

        with mock.patch.object(
                sim_env, "rollout", side_effect=fake_rollout):
            result = solver.optimize_mf_labo(
                "sector_lock",
                "straight",
                score_fn,
                budget=8,
                lf_budget=16,
                n_lf_init=8,
                n_hf_init=3,
                search_seed=0,
                eval_seeds=(0,),
                racing=True,
            )

        self.assertEqual(result["searcher"], "mf_labo")
        self.assertEqual(result["n_evals"], 8)
        self.assertEqual(result["n_hf_evals"], 8)
        self.assertLessEqual(result["n_lf_evals"], 16)
        self.assertGreater(result["n_lf_evals"], 0)
        self.assertIsInstance(result["history"], list)
        self.assertIsInstance(result["mf_trace"], list)
        fidelities = {entry.get("fidelity")
                      for entry in result["mf_trace"]}
        self.assertIn("lf", fidelities)
        self.assertIn("hf", fidelities)

        summary = result["mf_summary"]
        for key in ("avg_rho", "avg_p_delta",
                    "lf_gated_steps", "hf_steps"):
            self.assertIn(key, summary)
        self.assertTrue(np.isfinite(float(summary["avg_rho"])))
        self.assertTrue(np.isfinite(float(summary["avg_p_delta"])))
        self.assertGreaterEqual(int(summary["lf_gated_steps"]), 0)
        self.assertGreaterEqual(int(summary["hf_steps"]), 0)


class TestPIDCurrentAndRhoGate(unittest.TestCase):
    def test_pid_current_executor_runs_with_sideslip_and_otter_vmax(self):
        params = strategies.get_strategy("sector_lock").default()
        result = sim_env.rollout(
            "straight", 0, params, strategy="sector_lock",
            fidelity="B2", executor="pid_current", T=10.0)
        self.assertEqual(result["executor"], "pid_current")
        self.assertTrue(np.isfinite(float(result["max_sideslip_deg"])))
        self.assertGreater(float(result["max_sideslip_deg"]), 0.0)
        self.assertTrue(np.isfinite(float(result["thrust_peak"])))
        self.assertTrue(np.isfinite(float(result["turn_time"])))

    def test_mf_labo_rho_gate_triggers_fallback_on_uncorrelated_lf(self):
        seen_executors = set()
        spec = strategies.get_strategy("sector_lock")

        def fake_rollout(scenario, seed, params, strategy="sector_lock",
                         fidelity="B2", executor="ideal", ctrl_params=None,
                         **kwargs):
            seen_executors.add(str(executor))
            unit_vals = []
            for name in spec.names:
                lo, hi = spec.params[name]
                unit_vals.append(
                    (float(params[name]) - float(lo))
                    / max(float(hi) - float(lo), 1e-12))
            signal = float(np.mean(unit_vals))
            if executor == "pid_current":
                score = 1.0 + 4.0 * signal
            else:
                # Flat HF response: uncorrelated with the LF trend.
                score = 7.0
            return {
                "captured": True,
                "capture_time": float(score),
                "min_pair_dist": 3.0,
                "sector_gap": 180.0,
                "collision_steps": 0,
                "path_length": 10.0,
                "thrust_peak": 0.0,
                "turn_time": 0.0,
                "sectors_max": 3,
                "mean_dist_end": 0.0,
                "decisions": 1,
                "min_target_dist": 2.0,
                "target_collision_steps": 0,
                "first_collision_t": -1.0,
                "collision_type": "none",
                "first_collision_speed": 0.0,
                "first_collision_sideslip_deg": 0.0,
                "min_dist_t": 0.0,
                "min_dist_speed": 0.0,
                "min_dist_sideslip_deg": 0.0,
                "max_sideslip_deg": 0.0,
                "fidelity": str(fidelity),
                "executor": str(executor),
                "strategy": str(strategy),
            }

        def score_fn(metrics):
            return float(metrics["capture_time"])

        with mock.patch.object(
                sim_env, "rollout", side_effect=fake_rollout):
            result = solver.optimize_mf_labo(
                "sector_lock",
                "straight",
                score_fn,
                budget=8,
                lf_budget=16,
                n_lf_init=8,
                n_hf_init=3,
                rho_gate=0.35,
                search_seed=0,
                eval_seeds=(0,),
                racing=True,
            )

        summary = result["mf_summary"]
        self.assertEqual(summary["low_executor"], "pid_current")
        self.assertAlmostEqual(float(summary["rho_gate"]), 0.35, places=12)
        self.assertGreater(int(summary["rho_gate_fallback_steps"]), 0)
        self.assertIn("pid_current", seen_executors)

    def test_mf_labo_prior_shift_scaled_to_residual_std(self):
        spec = strategies.get_strategy("sector_lock")

        def fake_rollout(scenario, seed, params, strategy="sector_lock",
                         fidelity="B2", executor="ideal", ctrl_params=None,
                         **kwargs):
            unit_vals = []
            for name in spec.names:
                lo, hi = spec.params[name]
                unit_vals.append(
                    (float(params[name]) - float(lo))
                    / max(float(hi) - float(lo), 1e-12))
            signal = float(np.mean(unit_vals))
            # 低方差安全得分（约 0.05~0.06），使残差标准差很小。
            score = 0.05 + 0.01 * signal
            return {
                "captured": True,
                "capture_time": float(score),
                "min_pair_dist": 3.0,
                "sector_gap": 180.0,
                "collision_steps": 0,
                "path_length": 10.0,
                "thrust_peak": 0.0,
                "turn_time": 0.0,
                "sectors_max": 3,
                "mean_dist_end": 0.0,
                "decisions": 1,
                "min_target_dist": 2.0,
                "target_collision_steps": 0,
                "first_collision_t": -1.0,
                "collision_type": "none",
                "first_collision_speed": 0.0,
                "first_collision_sideslip_deg": 0.0,
                "min_dist_t": 0.0,
                "min_dist_speed": 0.0,
                "min_dist_sideslip_deg": 0.0,
                "max_sideslip_deg": 0.0,
                "fidelity": str(fidelity),
                "executor": str(executor),
                "strategy": str(strategy),
            }

        def score_fn(metrics):
            return float(metrics["capture_time"])

        prior_prefs = {"goal_r": {"bin": "low", "confidence": 1.0}}
        with mock.patch.object(
                sim_env, "rollout", side_effect=fake_rollout):
            result = solver.optimize_mf_labo(
                "sector_lock",
                "straight",
                score_fn,
                budget=8,
                lf_budget=16,
                n_lf_init=8,
                n_hf_init=3,
                search_seed=0,
                eval_seeds=(0,),
                racing=True,
                prior_prefs=prior_prefs,
                prior_weight=0.6,
                prior_decay=0.25,
            )

        self.assertEqual(result["searcher"], "mf_labo")
        self.assertEqual(result["n_evals"], 8)
        self.assertGreaterEqual(float(result["best_score"]), 0.05)
        self.assertLessEqual(float(result["best_score"]), 0.061)
        summary = result["mf_summary"]
        self.assertIn("avg_r_corr", summary)
        self.assertIn("lf_safe_count", summary)
        self.assertTrue(np.isfinite(float(summary["avg_r_corr"])))
        self.assertGreater(int(summary["lf_safe_count"]), 0)


class TestStage3MFLABORegistration(unittest.TestCase):
    def test_mf_labo_arms_registered_in_stage3(self):
        from benchmarks import run_stage3_otter

        expected = (
            ("mf_labo", "MF-LABO"),
            ("prior_mf_labo", "Prior-MF-LABO"),
        )
        for arm, label in expected:
            self.assertIn(arm, run_stage3_otter.ARM_ORDER)
            self.assertEqual(run_stage3_otter.ARM_LABELS[arm], label)
            self.assertEqual(
                run_stage3_otter.ARM_BUDGET_GROUP[arm], "cold_start")
        self.assertTrue(callable(
            getattr(run_stage3_otter, "_run_mf_labo", None)))
        self.assertTrue(callable(
            getattr(run_stage3_otter, "_run_prior_mf_labo", None)))
        pairs = run_stage3_otter._PAIRED_COMPARISONS
        self.assertIn(("mf_labo", "calib_bo"), pairs)
        self.assertIn(("prior_mf_labo", "calib_bo"), pairs)
        self.assertIn(("prior_mf_labo", "prior_lgbo"), pairs)


if __name__ == "__main__":
    unittest.main()
