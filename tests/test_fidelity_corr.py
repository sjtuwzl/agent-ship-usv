# -*- coding: utf-8 -*-
"""Day 1 双保真度相关性摸底脚本的快速单元测试。

测试不运行真实 6-DOF 仿真：统计工具用纯数值输入，端到端测试用 mock 替换
``downstream.sim_env.rollout`` 并使用微型内存标定档案。
"""

import math
import unittest
from unittest import mock

from benchmarks import analyze_fidelity_corr as fidelity_corr
from downstream import strategies


class TestCorrelationStats(unittest.TestCase):
    def test_spearman_and_pearson(self):
        xs = [1.0, 2.0, 3.0, 4.0]
        ys = [10.0, 20.0, 30.0, 40.0]
        self.assertAlmostEqual(fidelity_corr.pearson_r(xs, ys), 1.0, places=9)
        self.assertAlmostEqual(fidelity_corr.spearman_rho(xs, ys), 1.0, places=9)

        ys_dec = [40.0, 30.0, 20.0, 10.0]
        self.assertAlmostEqual(
            fidelity_corr.pearson_r(xs, ys_dec), -1.0, places=9)
        self.assertAlmostEqual(
            fidelity_corr.spearman_rho(xs, ys_dec), -1.0, places=9)

        # tie-aware average ranks: xs -> [1.5, 1.5, 3, 4], ys -> [1, 2, 3, 4]
        # Pearson on ranks: cov=4.5, ss_x=4.5, ss_y=5.0
        x_tie = [1.0, 1.0, 2.0, 3.0]
        y_tie = [1.0, 2.0, 3.0, 4.0]
        expected_rho = 4.5 / math.sqrt(4.5 * 5.0)
        self.assertAlmostEqual(
            fidelity_corr.spearman_rho(x_tie, y_tie),
            expected_rho, places=9)
        # ties in both sequences preserve perfect monotone rank order
        self.assertAlmostEqual(
            fidelity_corr.spearman_rho(
                [1.0, 2.0, 2.0, 3.0], [10.0, 20.0, 20.0, 30.0]),
            1.0, places=9)

        # length < 3 -> None
        self.assertIsNone(fidelity_corr.pearson_r([1.0, 2.0], [1.0, 2.0]))
        self.assertIsNone(fidelity_corr.spearman_rho([1.0, 2.0], [1.0, 2.0]))
        # zero variance -> None
        self.assertIsNone(
            fidelity_corr.pearson_r([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
        self.assertIsNone(
            fidelity_corr.spearman_rho([1.0, 1.0, 1.0], [1.0, 2.0, 3.0]))
        self.assertIsNone(
            fidelity_corr.pearson_r([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]))
        self.assertIsNone(
            fidelity_corr.spearman_rho([1.0, 2.0, 3.0], [5.0, 5.0, 5.0]))


class TestBinaryAgreement(unittest.TestCase):
    def test_exact_confusion_and_rates(self):
        low = [True, True, False, False, True]
        high = [True, False, True, False, True]
        out = fidelity_corr.binary_agreement(low, high)

        self.assertEqual(
            set(out.keys()),
            {"n", "tp", "fp", "tn", "fn", "accuracy", "precision",
             "recall", "f1", "low_rate", "high_rate"})
        self.assertEqual(out["n"], 5)
        self.assertEqual(out["tp"], 2)
        self.assertEqual(out["fp"], 1)
        self.assertEqual(out["tn"], 1)
        self.assertEqual(out["fn"], 1)
        self.assertAlmostEqual(out["accuracy"], 3.0 / 5.0)
        self.assertAlmostEqual(out["precision"], 2.0 / 3.0)
        self.assertAlmostEqual(out["recall"], 2.0 / 3.0)
        self.assertAlmostEqual(out["f1"], 2.0 / 3.0)
        self.assertAlmostEqual(out["low_rate"], 3.0 / 5.0)
        self.assertAlmostEqual(out["high_rate"], 3.0 / 5.0)

        # all-negative edge case: zero-division rates degrade to 0.0
        empty_hit = fidelity_corr.binary_agreement(
            [False, False], [False, False])
        self.assertEqual(empty_hit["tn"], 2)
        self.assertAlmostEqual(empty_hit["accuracy"], 1.0)
        self.assertEqual(empty_hit["precision"], 0.0)
        self.assertEqual(empty_hit["recall"], 0.0)
        self.assertEqual(empty_hit["f1"], 0.0)


def _mini_calib():
    """微型内存标定档案：省略 params 以覆盖 reconstruct_sample_params 分支。"""
    scenarios = ["straight", "greedy"]
    strategy_names = ["sector_lock", "apf"]
    n_per = 2
    seeds = [0, 1]
    by_scenario = {}
    for si, scenario in enumerate(scenarios):
        feasible = []
        for gi, strategy_name in enumerate(strategy_names):
            for param_idx in range(n_per):
                for seed in seeds:
                    if (si + gi + param_idx + seed) % 5 == 0:
                        continue
                    collision = 0.0 if (param_idx + seed + gi) % 2 == 0 else 2.0
                    feasible.append({
                        "strategy": strategy_name,
                        "capture_time": float(
                            40.0 + 4.0 * param_idx + 2.0 * seed
                            + 3.0 * si + float(gi)),
                        "min_pair_dist": float(
                            3.0 + 0.4 * param_idx + 0.2 * seed
                            + 0.1 * si),
                        "sector_gap": float(
                            230.0 - 3.0 * param_idx + 2.0 * seed
                            + float(gi)),
                        "path_length": float(
                            500.0 + 8.0 * param_idx + 5.0 * seed
                            + 2.0 * si),
                        "collision_steps": collision,
                        "param_idx": int(param_idx),
                        "seed": int(seed),
                    })
        by_scenario[scenario] = {"feasible_samples": feasible}
    return {
        "fidelity": "B2",
        "executor": "otter",
        "n_samples_per_strategy": n_per,
        "seeds": list(seeds),
        "strategies": list(strategy_names),
        "scenarios": list(scenarios),
        "by_scenario": by_scenario,
    }


class TestAnalyzeFidelityPairEndToEnd(unittest.TestCase):
    def test_end_to_end_with_mocked_rollout(self):
        calib = _mini_calib()
        calls = []

        def fake_rollout(scenario, seed, params, strategy="sector_lock",
                         fidelity="B2", executor="ideal", **kwargs):
            calls.append({
                "scenario": scenario,
                "seed": int(seed),
                "params": dict(params),
                "strategy": strategy,
                "fidelity": fidelity,
                "executor": executor,
            })
            spec = strategies.get_strategy(strategy)
            base = sum(float(params[name]) for name in spec.names)
            captured = not (scenario == "greedy" and seed == 1)
            if captured:
                if executor == "ideal":
                    capture_time = 38.0 + (base % 11.0)
                else:
                    capture_time = 41.0 + (base % 9.0)
            else:
                capture_time = 120.0
            if seed == 0 and strategy == "sector_lock":
                collision_steps = 0
            else:
                collision_steps = 1 if executor == "ideal" else 2
            return {
                "captured": bool(captured),
                "capture_time": float(capture_time),
                "min_pair_dist": float(2.5 + (base % 4.0)),
                "sector_gap": float(215.0 + (base % 45.0)),
                "path_length": float(460.0 + (base % 70.0)),
                "collision_steps": int(collision_steps),
                "strategy": str(strategy),
                "fidelity": str(fidelity),
                "executor": str(executor),
            }

        with mock.patch("downstream.sim_env.rollout", fake_rollout):
            result = fidelity_corr.analyze_fidelity_pair(
                calib, fidelity="B2", low_executor="ideal")

        expected_pairs = (
            len(calib["scenarios"])
            * len(calib["strategies"])
            * int(calib["n_samples_per_strategy"])
            * len(calib["seeds"])
        )
        self.assertEqual(len(calls), expected_pairs)
        for call in calls:
            self.assertEqual(call["fidelity"], "B2")
            self.assertEqual(call["executor"], "ideal")
            self.assertTrue(call["params"])

        self.assertEqual(result["fidelity"], "B2")
        self.assertEqual(result["low_executor"], "ideal")
        for key in ("overall", "by_scenario", "by_strategy"):
            self.assertIn(key, result)

        overall = result["overall"]
        self.assertEqual(overall["n_pairs"], expected_pairs)
        self.assertGreater(overall["n_co_captured"], 0)
        self.assertLessEqual(overall["n_co_captured"], expected_pairs)
        self.assertIsInstance(overall["avg_low_ms"], float)
        self.assertGreater(overall["avg_low_ms"], 0.0)

        binary_keys = {
            "n", "tp", "fp", "tn", "fn", "accuracy", "precision",
            "recall", "f1", "low_rate", "high_rate",
        }
        self.assertEqual(
            set(overall["capture_agreement"].keys()), binary_keys)
        self.assertEqual(set(overall["safe_agreement"].keys()), binary_keys)

        self.assertEqual(
            set(overall["metrics_corr"].keys()),
            set(fidelity_corr.CORR_METRICS))
        metric_row_keys = {
            "n", "spearman_rho", "pearson_r", "mean_low", "mean_otter",
            "mean_bias_otter_minus_low",
        }
        for metric in fidelity_corr.CORR_METRICS:
            self.assertEqual(
                set(overall["metrics_corr"][metric].keys()),
                metric_row_keys)

        all_ct = overall["all_pairs_capture_time_corr"]
        self.assertEqual(all_ct["n"], expected_pairs)
        self.assertIn("spearman_rho", all_ct)
        self.assertIn("pearson_r", all_ct)

        self.assertEqual(
            set(result["by_scenario"].keys()), set(calib["scenarios"]))
        self.assertEqual(
            set(result["by_strategy"].keys()), set(calib["strategies"]))
        for group in (result["by_scenario"], result["by_strategy"]):
            for entry in group.values():
                self.assertEqual(entry["n_pairs"], expected_pairs // 2)
                self.assertIn("capture_agreement", entry)
                self.assertIn("safe_agreement", entry)
                self.assertIn("capture_time", entry)
                self.assertIn("spearman_rho", entry["capture_time"])
                self.assertIn("pearson_r", entry["capture_time"])


if __name__ == "__main__":
    unittest.main()
