# -*- coding: utf-8 -*-
"""Downstream A 核心层单元测试与验收门（由主 Agent 维护，dsh 不可修改）。"""
import math
import time
import unittest

from downstream import config, controller, sim_env, spec_eval, strategies


class TestController(unittest.TestCase):
    def test_wrap_pi_continuity(self):
        self.assertAlmostEqual(controller.wrap_pi(math.radians(359.0)), math.radians(-1.0), places=6)
        self.assertAlmostEqual(controller.wrap_pi(math.radians(-181.0)), math.radians(179.0), places=6)

    def test_pid_aw_lpf_tracks_step_and_wraparound(self):
        ex = controller.HeadingExecutor(
            psi0=math.radians(170.0), mode="pid_aw_lpf",
            disturbance=0.05, noise_std=math.radians(0.5), seed=42
        )
        psi_ref = math.radians(-170.0)  # 实际只差 +20 deg，绝不能绕 340 deg
        max_err_after = 0.0
        for step in range(200):  # 10 s @ 20 Hz
            psi, r, d_deg = ex.step(psi_ref, dt=0.05)
            self.assertLessEqual(abs(d_deg), 30.01)
            if step >= 120:
                max_err_after = max(max_err_after, abs(math.degrees(controller.wrap_pi(psi_ref - psi))))
        self.assertLess(max_err_after, 6.0)
        s = ex.summary()
        self.assertIn("thrust_peak", s)
        self.assertIn("turn_time", s)

    def test_tune_fixed_pid_aw_robust(self):
        res = controller.tune_fixed_pid_aw(seed=0)
        self.assertTrue(res["all_stable"], f"Offline tuned controller unstable on perturbation: {res}")
        self.assertLess(res["nominal_rmse_deg"], 5.0)
        self.assertLess(res["max_perturbed_rmse_deg"], 10.0)


class TestStrategies(unittest.TestCase):
    def test_all_four_strategies_interface(self):
        view = {
            "target": {"x": 80.0, "y": 60.0, "t": 0.0},
            "usvs": [
                {"id": 1, "x": 40.0, "y": 30.0},
                {"id": 2, "x": 40.0, "y": 60.0},
                {"id": 3, "x": 40.0, "y": 90.0},
            ],
        }
        for name in strategies.list_strategies():
            st = strategies.get_strategy(name)
            p = st.default()
            state = {}
            acts, goals = st.act(view, p, state)
            self.assertEqual(set(acts.keys()), {1, 2, 3})
            self.assertEqual(set(goals.keys()), {1, 2, 3})
            for uid, (sr, hd) in acts.items():
                self.assertGreaterEqual(sr, 0.0)
                self.assertLessEqual(sr, 1.0)
                self.assertGreaterEqual(hd, 0.0)
                self.assertLess(hd, 360.0)


class TestSimEnv(unittest.TestCase):
    REQUIRED_KEYS = {
        "captured", "capture_time", "min_pair_dist", "sector_gap",
        "path_length", "collision_steps", "thrust_peak", "turn_time",
        "sectors_max", "mean_dist_end", "decisions", "fidelity", "executor", "strategy"
    }

    def test_rollout_all_strategies_and_executors(self):
        for st_name in strategies.list_strategies():
            p = strategies.get_strategy(st_name).default()
            r = sim_env.rollout("straight", 0, p, strategy=st_name, fidelity="B2", executor="ideal")
            self.assertTrue(self.REQUIRED_KEYS.issubset(r.keys()))
            self.assertGreater(r["path_length"], 0.0)
            self.assertGreaterEqual(r["sector_gap"], 120.0 - 1e-3)
            self.assertLessEqual(r["sector_gap"], 360.0 + 1e-3)
            self.assertGreaterEqual(r["collision_steps"], 0)

    def test_closed_loop_speed_and_validity(self):
        p = strategies.get_strategy("sector_lock").default()
        t0 = time.perf_counter()
        r = sim_env.rollout("straight", 0, p, strategy="sector_lock",
                            fidelity="B2", executor="pid_aw_lpf")
        dt = time.perf_counter() - t0
        self.assertTrue(self.REQUIRED_KEYS.issubset(r.keys()))
        self.assertGreater(r["thrust_peak"], 0.0)
        # 必须保证单次闭环 rollout 足够快（< 0.25 s），避免后续 BO/E4 拖垮
        self.assertLess(dt, 0.25, f"Closed-loop rollout too slow: {dt:.3f}s")

    def test_target_collision_avoidance_and_accounting(self):
        # B2/B3 ideal 下全部 3 场景 × 4 策略均不得撞穿目标船（min_target_dist >= 2.0 m）
        for fid in ("B2", "B3"):
            for sc in ("straight", "greedy", "cross"):
                for st_name in strategies.list_strategies():
                    p = strategies.get_strategy(st_name).default()
                    r = sim_env.rollout(sc, 0, p, strategy=st_name, fidelity=fid, executor="ideal")
                    self.assertIn("min_target_dist", r)
                    self.assertIn("target_collision_steps", r)
                    self.assertGreaterEqual(r["collision_steps"], r["target_collision_steps"])
                    self.assertEqual(
                        r["target_collision_steps"], 0,
                        f"Target collision in {fid}/{sc}/{st_name}: min_target_dist={r['min_target_dist']:.2f}m"
                    )
                    self.assertGreaterEqual(r["min_target_dist"], 2.0)


class TestSpecEval(unittest.TestCase):
    def test_t_max_truly_affects_score(self):
        # 修复 F1 验收：同一指标下，改变 t_max 必须真正改变分数
        m = {"captured": True, "capture_time": 75.0, "min_pair_dist": 5.0,
             "sector_gap": 135.0, "path_length": 400.0, "collision_steps": 0,
             "thrust_peak": 15.0, "turn_time": 2.0}
        sp_loose = spec_eval.make_grounded_spec({"capture_time": 100.0, "min_pair_dist": 4.0})
        sp_tight = spec_eval.make_grounded_spec({"capture_time": 50.0, "min_pair_dist": 4.0})
        s_loose = spec_eval.compile_score(sp_loose)(m)
        s_tight = spec_eval.compile_score(sp_tight)(m)
        self.assertLess(s_loose, s_tight, "t_max did not affect score (F1 bug still present!)")

    def test_priority_lexicographic_order(self):
        # "撞了比没围住还糟"：min_pair_dist 排在 capture_time 之前
        sp = spec_eval.make_grounded_spec(
            {"capture_time": 50.0, "min_pair_dist": 5.0},
            priority=["min_pair_dist", "capture_time"],
        )
        fn = spec_eval.compile_score(sp)
        # 样本 A：快但间距违约 2m；样本 B：慢 30s 但间距达标
        m_fast_unsafe = {"captured": True, "capture_time": 40.0, "min_pair_dist": 3.0,
                         "sector_gap": 140.0, "path_length": 300.0, "collision_steps": 0}
        m_slow_safe = {"captured": True, "capture_time": 80.0, "min_pair_dist": 5.5,
                       "sector_gap": 140.0, "path_length": 300.0, "collision_steps": 0}
        self.assertLess(fn(m_slow_safe), fn(m_fast_unsafe),
                        "Priority order violated: unsafe fast beat safe slow")

    def test_extra_predicates_and_unexecutable_rejection(self):
        # 修复 F2 验收：path_length / sector_gap 真影响分数，白名单外字段被拦截
        sp = spec_eval.make_grounded_spec(
            {"capture_time": 80.0, "min_pair_dist": 3.0},
            soft=[{"metric": "path_length", "dir": "min", "weight": 1.0},
                  {"metric": "sector_gap", "dir": "min", "weight": 1.0}],
        )
        fn = spec_eval.compile_score(sp)
        m_good = {"captured": True, "capture_time": 60.0, "min_pair_dist": 4.0,
                  "sector_gap": 125.0, "path_length": 250.0, "collision_steps": 0}
        m_bad = {"captured": True, "capture_time": 60.0, "min_pair_dist": 4.0,
                 "sector_gap": 240.0, "path_length": 600.0, "collision_steps": 0}
        self.assertLess(fn(m_good), fn(m_bad))

        bad_spec = {
            "objectives": [{"metric": "roll_angle", "dir": "min", "level": "high"}],
            "constraints": [{"metric": "min_pair_dist", "dir": ">=", "level": "high"}],
            "priority": ["min_pair_dist", "roll_angle"],
        }
        v = spec_eval.validate_spec(bad_spec)
        self.assertFalse(v["valid"])
        self.assertTrue(any(u["metric"] == "roll_angle" for u in v["unexecutable"]))


if __name__ == "__main__":
    unittest.main()
