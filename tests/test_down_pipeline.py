# -*- coding: utf-8 -*-
"""Downstream A 完整流水线单元测试（由主 Agent 维护，dsh 不可修改）。"""
import unittest

from downstream import api, calibrate, diagnose, grounder, solver, spec_eval, strategies


class TestPipeline(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        # 快速小样本标定（仅 straight 场景、每策略 12 个样本），保证单测数秒内完成
        cls.calib = calibrate.calibrate_environment(
            fidelity="B2", executor="ideal",
            strategy_names=("apf", "sector_lock", "intercept", "wide_spread"),
            scenarios=("straight",),
            n_samples_per_strategy=12, seeds=(0,),
        )

    def test_calibration_structure_and_query(self):
        self.assertIn("straight", self.calib["by_scenario"])
        sc = self.calib["by_scenario"]["straight"]
        self.assertGreater(len(sc["feasible_samples"]), 0)
        q50 = calibrate.get_quantile_value(self.calib, "straight", "capture_time", 0.5)
        self.assertIsNotNone(q50)
        self.assertGreater(q50, 0.0)
        # 严格单调性回归测试：防止分位数键与位置错位
        qs = [calibrate.get_quantile_value(self.calib, "straight", "capture_time", q)
              for q in (0.0, 0.10, 0.25, 0.50, 0.75, 0.80, 0.90, 1.0)]
        for a, b in zip(qs, qs[1:]):
            self.assertLessEqual(a, b + 1e-9, f"Non-monotonic quantiles: {qs}")
        txt = calibrate.format_calibration_summary(self.calib, "straight")
        self.assertIn("capture_time", txt)
        self.assertIn("min_pair_dist", txt)

    def test_grounder_rules_and_user_conflict_and_relax(self):
        sem = {
            "task": "encircle",
            "objectives": [{"metric": "capture_time", "dir": "min", "level": "medium"}],
            "constraints": [
                {"metric": "min_pair_dist", "dir": ">=", "level": "high", "src": "别撞"},
                {"metric": "sector_gap", "dir": "<=", "level": "medium", "src": "铺开"},
            ],
            "soft": [{"metric": "path_length", "dir": "min", "level": "low", "src": "省油"}],
            "priority": ["min_pair_dist", "capture_time", "sector_gap", "path_length"],
            "user_numbers": {"min_pair_dist": {"value": 40.0, "src": "间距至少40米"}},
            "unmeasurable": [{"src": "别翻船", "candidates": ["thrust_peak"], "action": "ask_user"}],
        }
        g = grounder.ground_by_rules(sem, self.calib, "straight")
        self.assertTrue(g["needs_user"])
        self.assertGreater(len(g["user_conflicts"]), 0)
        self.assertEqual(len(g["unmeasurable"]), 1)
        self.assertIn("capture_time", g["thresholds"])

        # 放松非用户硬数约束应成功降级（sector_gap medium -> low）
        sem_ok = {
            "task": "encircle",
            "objectives": [{"metric": "capture_time", "dir": "min", "level": "high"}],
            "constraints": [
                {"metric": "min_pair_dist", "dir": ">=", "level": "high"},
                {"metric": "sector_gap", "dir": "<=", "level": "medium"},
            ],
            "priority": ["min_pair_dist", "capture_time", "sector_gap"],
            "user_numbers": {},
            "unmeasurable": [],
        }
        rx = grounder.relax_spec(sem_ok, stuck_metric="sector_gap")
        self.assertTrue(rx["relaxed"])
        self.assertEqual(rx["relaxed_metric"], "sector_gap")
        self.assertEqual(rx["new_level"], "low")

        # 若试图放松用户明说的数字约束，必须拒绝篡改并 ask_user
        rx_user = grounder.relax_spec(sem, stuck_metric="min_pair_dist")
        self.assertFalse(rx_user["relaxed"])
        self.assertEqual(rx_user["action"], "ask_user")

    def test_bo_solver_runs_on_apf(self):
        gs = spec_eval.make_grounded_spec({"capture_time": 80.0, "min_pair_dist": 3.0})
        fn = spec_eval.compile_score(gs)
        res = solver.optimize_strategy(
            "apf", "straight", fn, fidelity="B2", executor="ideal",
            searcher="bo", budget=10, search_seed=0, eval_seeds=(0,)
        )
        self.assertEqual(res["strategy"], "apf")
        self.assertEqual(res["n_evals"], 10)
        self.assertIn("capture_time", res["best_metrics"])

    def test_diagnose_detects_spec_infeasible(self):
        impossible = spec_eval.make_grounded_spec(
            {"capture_time": 5.0, "min_pair_dist": 25.0},
            priority=["min_pair_dist", "capture_time"],
        )
        diag = diagnose.diagnose_failure(
            impossible, self.calib, "straight", "sector_lock",
            fidelity="B2", executor="ideal", n_probe=15, all_strategies_tried=True
        )
        self.assertEqual(diag["root_cause"], "spec_infeasible")
        self.assertEqual(diag["recommended_action"], "relax_or_ask")
        self.assertIn(diag["stuck_metric"], ("min_pair_dist", "capture_time"))

    def test_api_end_to_end_pass_and_relax(self):
        # 宽松语义规约应直接通过
        easy_sem = {
            "task": "encircle",
            "objectives": [{"metric": "capture_time", "dir": "min", "level": "low"}],
            "constraints": [{"metric": "min_pair_dist", "dir": ">=", "level": "low"}],
            "priority": ["min_pair_dist", "capture_time"],
            "user_numbers": {},
            "unmeasurable": [],
        }
        out = api.solve_and_verify(
            easy_sem, "straight", self.calib, fidelity="B2", executor="ideal",
            strategies_to_try=["apf", "sector_lock"], bo_budget=10, eval_seeds=(0, 1)
        )
        self.assertTrue(out["passed"], f"Easy spec should pass: {out.get('violations')}")
        self.assertFalse(out["needs_user"])
        self.assertIn(out["best_strategy"], ("apf", "sector_lock"))


if __name__ == "__main__":
    unittest.main()
