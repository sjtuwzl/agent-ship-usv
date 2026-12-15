# -*- coding: utf-8 -*-
"""Stage-B Otter 沙盘增强的单元测试。

覆盖：
1. ``downstream.calibrate`` 的样本元数据（params / max_sideslip_deg）与
   增量标定 ``augment_calibration`` 的干净重算；
2. ``sandbox.sim_multi.rollout_map`` 的 ``executor="otter"`` 闭环运行；
3. ``sandbox.allocator.allocate_tasks`` 的 ``dynamics_aware`` 代价偏好；
4. ``sandbox.planner`` 的解析时间下界与 Otter 微标定；
5. ``OtterExecutor`` 的 ILOS/ALOS 侧滑补偿（急转 + 横向海流）；
6. Stage-3 的 Calib-WarmBO 第七臂注册与实现。
"""
import math
import unittest

from downstream import calibrate
from downstream.sim_core import otter_adapter
from sandbox import allocator, map_spec, planner, sim_multi


def _sandbox_map(usvs, target, obstacle=None, world=None):
    """构造最小合法 map_spec（world 宽高均需 >= 80 m）。"""
    return {
        "name": "test_stageB",
        "world": list(world or [0.0, 200.0, 0.0, 200.0]),
        "usvs": list(usvs),
        "targets": [target],
        "obstacles": list([obstacle] if obstacle else []),
    }


class TestCalibrateParamsAndAugment(unittest.TestCase):
    def test_calibrate_stores_params_then_augment_increments_cleanly(self):
        base = calibrate.calibrate_environment(
            fidelity="B2", executor="ideal",
            strategy_names=("intercept",), scenarios=("straight",),
            n_samples_per_strategy=1, seeds=(0,))
        block = base["by_scenario"]["straight"]
        self.assertGreater(block["n_samples"], 0)
        self.assertIn("by_strategy", block)
        self.assertIn("intercept", block["by_strategy"])
        # 每个可行样本都必须携带参数向量与侧滑角极值
        feasible = block["feasible_samples"]
        for item in feasible:
            self.assertIn("params", item)
            self.assertIn("max_sideslip_deg", item)
            self.assertIsInstance(item["params"], dict)
            self.assertGreaterEqual(float(item["max_sideslip_deg"]), 0.0)

        # 追加 1 个新 LHS 点：无论是否捕获，样本计数必须单调且聚合自洽
        aug = calibrate.augment_calibration(
            base, extra_samples_per_strategy=1)
        aug_block = aug["by_scenario"]["straight"]
        self.assertGreaterEqual(
            int(aug["n_samples"]), int(base["n_samples"]),
            "augment_calibration 的样本总数不应减少")
        self.assertEqual(int(aug["n_samples"]), int(aug_block["n_samples"]))
        self.assertGreaterEqual(int(aug["n_samples_per_strategy"]),
                                int(base["n_samples_per_strategy"]))
        self.assertGreaterEqual(len(aug_block["feasible_samples"]), len(feasible))
        for item in aug_block["feasible_samples"]:
            self.assertIn("params", item)
            self.assertIn("max_sideslip_deg", item)
        # 原始 calib 不得被原地修改
        self.assertEqual(int(base["by_scenario"]["straight"]["n_samples"]),
                         int(block["n_samples"]))


class TestOtterRolloutMap(unittest.TestCase):
    def test_rollout_map_otter_runs_and_reports_sideslip(self):
        spec = _sandbox_map(
            usvs=[
                {"id": 1, "x": 40.0, "y": 40.0, "heading": 45.0},
                {"id": 2, "x": 40.0, "y": 100.0, "heading": 0.0},
                {"id": 3, "x": 40.0, "y": 160.0, "heading": 315.0},
            ],
            target={"id": "T1", "x": 150.0, "y": 100.0,
                    "heading": 0.0, "v": 1.0, "policy": "straight"},
            obstacle={"id": "O1", "x": 100.0, "y": 100.0, "r": 8.0},
        )
        alloc = allocator.allocate_tasks(spec, method="greedy")
        rec = sim_multi.rollout_map(
            spec, alloc, {"strategy": "apf"},
            fidelity="B2", executor="otter", T=15.0, seed=0)
        self.assertTrue(rec["feasible"])
        self.assertEqual(rec["executor"], "otter")
        self.assertIn("max_sideslip_deg", rec)
        self.assertGreaterEqual(float(rec["max_sideslip_deg"]), 0.0)


class TestDynamicsAwareAllocation(unittest.TestCase):
    def test_prefers_target_facing_downstream_usv(self):
        # 目标固定在 (100, 100)，海流沿 +x（beta=0°），v_max=3.0864，
        # v_current=0.8：
        #   USV 1 在目标正西 32 m 处、船头朝东：正对目标且顺流，
        #       v_eff = 3.0864 + 0.8 = 3.8864，turn = 0
        #       -> cost = 32 / 3.8864 ~ 8.23 s；
        #   USV 2 在目标正东 30 m 处、船头仍朝东：背对目标且逆流，
        #       bearing = 180°，v_eff = 3.0864 - 0.8 = 2.2864，turn = pi
        #       -> cost = 30 / 2.2864 + 2.5 * pi ~ 13.12 + 7.85 ~ 20.97 s。
        # 尽管 USV 2 更近，动力学期望仍应选择 USV 1。
        u1 = {"id": 1, "x": 68.0, "y": 100.0, "heading": 0.0}
        u2 = {"id": 2, "x": 130.0, "y": 100.0, "heading": 0.0}
        dyn_kw = dict(dynamics_aware=True, v_current=0.8,
                      beta_current_deg=0.0)
        cost1 = allocator._pair_cost(u1, 100.0, 100.0, [], **dyn_kw)
        cost2 = allocator._pair_cost(u2, 100.0, 100.0, [], **dyn_kw)
        self.assertAlmostEqual(cost1, 32.0 / 3.8864, places=3)
        self.assertAlmostEqual(
            cost2, 30.0 / 2.2864 + 2.5 * math.pi, places=3)
        self.assertLess(cost1, cost2)

        # 双目标双艇：T1 由顺流正对的 USV 1 合围，T2 由顺流正对的 USV 2
        # 合围，need_per_target=1 时每个目标恰好分到 1 艘 USV。
        spec = {
            "name": "test_stageB_dynamics_two_targets",
            "world": [0.0, 200.0, 0.0, 200.0],
            "usvs": [dict(u1), dict(u2)],
            "targets": [
                {"id": "T1", "x": 100.0, "y": 100.0,
                 "heading": 0.0, "v": 1.0, "policy": "straight"},
                {"id": "T2", "x": 160.0, "y": 100.0,
                 "heading": 0.0, "v": 1.0, "policy": "straight"},
            ],
            "obstacles": [],
        }
        alloc = allocator.allocate_tasks(
            spec, method="milp", need_per_target=1, **dyn_kw)
        self.assertTrue(alloc["feasible"])
        self.assertEqual(len(alloc["groups"]), 2)
        by_target = {g["target_id"]: g for g in alloc["groups"]}
        self.assertEqual(sorted(by_target), ["T1", "T2"])
        for tid in ("T1", "T2"):
            self.assertEqual(len(by_target[tid]["usv_ids"]), 1)
        self.assertEqual(
            sorted(uid for g in alloc["groups"] for uid in g["usv_ids"]),
            [1, 2])


class TestPlannerOtterHooks(unittest.TestCase):
    def setUp(self):
        self.spec = _sandbox_map(
            usvs=[
                {"id": 1, "x": 40.0, "y": 40.0, "heading": 45.0},
                {"id": 2, "x": 40.0, "y": 100.0, "heading": 0.0},
                {"id": 3, "x": 40.0, "y": 160.0, "heading": 315.0},
            ],
            target={"id": "T1", "x": 150.0, "y": 100.0,
                    "heading": 0.0, "v": 1.0, "policy": "straight"},
            obstacle={"id": "O1", "x": 100.0, "y": 100.0, "r": 8.0},
        )
        self.alloc = allocator.allocate_tasks(self.spec, method="greedy")

    def test_lower_bound_positive_finite(self):
        lb = planner.estimate_otter_time_lower_bound(self.spec, self.alloc)
        self.assertIsInstance(lb, float)
        self.assertTrue(math.isfinite(lb))
        self.assertGreater(lb, 0.0)
        # 空分配必须退化为 0.0，便于上游当作“无下界”
        self.assertEqual(
            planner.estimate_otter_time_lower_bound(self.spec, {}), 0.0)

    def test_micro_calibrate_otter_attaches_lower_bound(self):
        calib = planner.micro_calibrate_map(
            self.spec, self.alloc, fidelity="B2", executor="otter",
            n_per_strategy=1, T=15.0, seed=0)
        self.assertEqual(calib["executor"], "otter")
        self.assertEqual(calib["n_samples_per_strategy"], 1)
        self.assertIn("analytic_lower_bound_s", calib)
        self.assertGreater(float(calib["analytic_lower_bound_s"]), 0.0)
        block = calib["by_scenario"]["custom"]
        self.assertIn("feasible_samples", block)
        self.assertIn("by_strategy", block)
        for item in block["feasible_samples"]:
            self.assertIn("params", item)
            self.assertIn("max_sideslip_deg", item)


class TestOtterIlosSideslip(unittest.TestCase):
    def test_enable_ilos_bounds_sideslip_on_sharp_turn_and_cross_current(self):
        # 航向正东（ENU 0°），0.25 m/s 海流沿正北（NED 0°）吹，构成横向流。
        ex = otter_adapter.OtterExecutor(
            x0=0.0, y0=0.0, psi_enu0=0.0,
            V_current=0.25, beta_current_deg=0.0,
            noise_std=0.0, seed=0, enable_ilos=True)
        self.assertTrue(ex.enable_ilos)
        self.assertEqual(float(ex._beta_hat), 0.0)
        self.assertAlmostEqual(ex._psi_ref_filt, math.pi / 2.0, places=9)

        # 先直线加速 3 s 到巡航速度（0.8 * U_MAX ~ 2.47 m/s）。
        for _ in range(60):
            ex.step(0.0, 0.8, 0.05)
        # 120° 急转 20 s，全程叠加横向海流。
        target = math.radians(120.0)
        for _ in range(400):
            ex.step(target, 0.8, 0.05)

        self.assertGreater(float(ex.max_sideslip_deg), 0.0)
        self.assertLess(float(ex.max_sideslip_deg), 30.0,
                        "ILOS 侧滑补偿应把急转侧滑限制在 30° 以内")
        self.assertLessEqual(abs(float(ex._beta_hat)),
                             math.radians(20.0) + 1e-9)
        self.assertTrue(math.isfinite(float(ex._psi_ref_filt)))


class TestStage3WarmBoArm(unittest.TestCase):
    def test_calib_warm_bo_is_registered_and_implemented(self):
        from benchmarks import run_stage3_otter

        self.assertIn("calib_warm_bo", run_stage3_otter.ARM_ORDER)
        self.assertIn("calib_warm_bo", run_stage3_otter.ARM_LABELS)
        self.assertEqual(
            run_stage3_otter.ARM_LABELS["calib_warm_bo"], "Calib-WarmBO")
        self.assertEqual(
            run_stage3_otter.ARM_ORDER.index("calib_warm_bo"),
            run_stage3_otter.ARM_ORDER.index("calib_bo") + 1)
        self.assertTrue(callable(
            getattr(run_stage3_otter, "_run_calib_warm_bo", None)))


class TestStage3DebugSummaryAndMedian(unittest.TestCase):
    def test_solve_and_verify_returns_bo_debug_summary_dict(self):
        from unittest import mock

        from downstream import api, spec_eval, strategies

        grounded = spec_eval.make_grounded_spec({
            "capture_time": 120.0,
            "min_pair_dist": 2.0,
        })
        metrics = {
            "captured": True,
            "capture_time": 10.0,
            "min_pair_dist": 5.0,
            "sector_gap": 30.0,
            "path_length": 40.0,
            "collision_steps": 0.0,
            "turn_time": 1.0,
            "thrust_peak": 5.0,
            "min_target_dist": 5.0,
            "target_collision_steps": 0.0,
            "sectors_max": 0.0,
            "mean_dist_end": 0.0,
            "decisions": 0.0,
        }
        fake_result = {
            "strategy": "intercept",
            "n_evals": 2,
            "best_params": strategies.get_strategy("intercept").default(),
            "best_metrics": dict(metrics),
            "history": [{
                "iteration": 0,
                "score": 0.1,
                "metrics": dict(metrics),
                "bo_debug": {
                    "phase": "lhs",
                    "p_safe": 1.0,
                    "ls_mean": 0.1,
                },
            }],
        }
        with mock.patch.object(
                api.solver, "optimize_strategy", return_value=fake_result), \
                mock.patch.object(
                    api, "_aggregate",
                    return_value=(dict(metrics), [dict(metrics)])):
            out = api.solve_and_verify(
                grounded, "straight", {},
                fidelity="B2", executor="ideal",
                strategies_to_try=["intercept"], bo_budget=4,
                eval_seeds=(0,), auto_attribute=False)
        self.assertTrue(out.get("passed"))
        self.assertIn("bo_debug_summary", out)
        self.assertIsInstance(out["bo_debug_summary"], dict)

    def test_summarize_rows_computes_median_score(self):
        from benchmarks import run_stage3_otter

        rows = [
            {"id": "c1", "arms": {"random_all": {
                "passed": True, "captured": True,
                "collision_steps": 0.0, "best_score": 1.0,
                "n_search_evals": 4}}},
            {"id": "c2", "arms": {"random_all": {
                "passed": True, "captured": True,
                "collision_steps": 0.0, "best_score": 1000.0,
                "n_search_evals": 4}}},
            {"id": "c3", "arms": {"random_all": {
                "passed": True, "captured": True,
                "collision_steps": 0.0, "best_score": 3.0,
                "n_search_evals": 4}}},
            {"id": "c4", "arms": {"random_all": {
                "passed": False, "captured": False,
                "collision_steps": 1.0, "best_score": None,
                "n_search_evals": 4}}},
        ]
        summary = run_stage3_otter._summarize_rows(
            rows, budget=4, arms=["random_all"])
        item = summary["random_all"]
        self.assertIn("median_score", item)
        self.assertAlmostEqual(item["median_score"], 3.0, places=6)
        multi = run_stage3_otter._summarize_across_seeds(
            {0: summary}, [0], arms=["random_all"])
        self.assertIn("median_score", multi["random_all"])
        self.assertAlmostEqual(
            multi["random_all"]["median_score"]["mean"], 3.0, places=6)


if __name__ == "__main__":
    unittest.main()
