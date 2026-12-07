# -*- coding: utf-8 -*-
"""自定义地图沙盘与多目标战术围捕单元测试（1A~6A 全面验收）。"""
import os
import tempfile
import unittest

from downstream import strategies
from sandbox import allocator, map_spec, planner, sim_multi


class _MockClient:
    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = 0

    def ask_json(self, system_prompt, user_prompt, **kwargs):
        self.calls += 1
        if self._responses:
            return self._responses.pop(0)
        return {}


class TestSandboxMapSpecAndAllocator(unittest.TestCase):
    def test_preset_maps_valid_and_json_roundtrip(self):
        names = map_spec.list_preset_maps()
        self.assertGreaterEqual(len(names), 3)
        for name in ("island_dual", "strait_blockade", "force_limited_seq"):
            self.assertIn(name, names)
            m = map_spec.get_preset_map(name)
            val = map_spec.validate_map_spec(m)
            self.assertTrue(val["valid"], f"Preset {name} invalid: {val}")

        m0 = map_spec.get_preset_map("island_dual")
        with tempfile.TemporaryDirectory() as tmp:
            p = os.path.join(tmp, "custom_map.json")
            map_spec.save_map_file(m0, p)
            loaded = map_spec.load_map_file(p)
            self.assertEqual(len(loaded["usvs"]), len(m0["usvs"]))
            self.assertEqual(len(loaded["targets"]), len(m0["targets"]))
            self.assertEqual(len(loaded["obstacles"]), len(m0["obstacles"]))

    def test_normalize_pushes_usv_outside_obstacle(self):
        raw = {
            "name": "overlap_test",
            "world": [0, 150, 0, 150],
            "usvs": [
                {"id": 1, "x": 75.0, "y": 75.0},  # 正好落在障碍物圆心
                {"id": 2, "x": 30.0, "y": 40.0},
                {"id": 3, "x": 30.0, "y": 90.0},
            ],
            "targets": [{"id": "T1", "x": 120.0, "y": 75.0, "v": 1.2, "policy": "straight"}],
            "obstacles": [{"id": "O1", "x": 75.0, "y": 75.0, "r": 10.0}],
        }
        norm = map_spec.normalize_map_spec(raw)
        u1 = norm["usvs"][0]
        dist = ((u1["x"] - 75.0) ** 2 + (u1["y"] - 75.0) ** 2) ** 0.5
        self.assertGreaterEqual(dist, 12.5)

    def test_allocator_simultaneous_surplus_milp_fixed_and_sequential(self):
        # 1) 兵力有余（4 USV vs 1 Target）：全部 4 艘 USV 必须参与分配，无闲置艇
        m_strait = map_spec.get_preset_map("strait_blockade")
        for meth in ("greedy", "hungarian", "milp"):
            alloc = allocator.allocate_tasks(m_strait, method=meth)
            self.assertTrue(alloc["feasible"])
            self.assertEqual(alloc["mode"], "simultaneous")
            assigned_ids = sorted(uid for g in alloc["groups"] for uid in g["usv_ids"])
            self.assertEqual(assigned_ids, [1, 2, 3, 4], f"{meth} left idle USV: {assigned_ids}")

        # 2) MILP 严格遵守自然语言局部硬指派 + 禁止指派
        m_dual = map_spec.get_preset_map("island_dual")
        alloc_fixed = allocator.allocate_tasks(
            m_dual, method="milp",
            target_priority=["T2", "T1"],
            fixed_assignments=[(1, "T1")],
            forbidden_assignments=[(2, "T1")],
        )
        self.assertTrue(alloc_fixed["feasible"])
        by_tid = {g["target_id"]: g["usv_ids"] for g in alloc_fixed["groups"]}
        self.assertIn(1, by_tid["T1"])
        self.assertNotIn(2, by_tid["T1"])

        # 3) 兵力受限（4 USV vs 2 Targets）：自动进入 sequential 序贯模式
        m_seq = map_spec.get_preset_map("force_limited_seq")
        alloc_seq = allocator.allocate_tasks(m_seq, method="milp")
        self.assertTrue(alloc_seq["feasible"])
        self.assertEqual(alloc_seq["mode"], "sequential")
        self.assertTrue(len(alloc_seq["queued_targets"]) >= 1)
        enc_groups = [g for g in alloc_seq["groups"] if g["role"] == "encircle"]
        self.assertEqual(len(enc_groups), 1)
        self.assertEqual(len(enc_groups[0]["usv_ids"]), 3)

        # 4) 兵力低于 3 艘：明确不可行拦截
        m_tiny = map_spec.get_preset_map("strait_blockade")
        m_tiny["usvs"] = m_tiny["usvs"][:2]
        alloc_bad = allocator.allocate_tasks(m_tiny, method="milp")
        self.assertFalse(alloc_bad["feasible"])

        # 5) 三算法对比表
        cmp = allocator.compare_allocators(m_dual)
        self.assertEqual(len(cmp["rows"]), 3)


class TestSandboxSimAndPlanner(unittest.TestCase):
    def test_detour_waypoint_avoids_blocking_circle(self):
        obs = [{"id": "O1", "x": 50.0, "y": 50.0, "r": 10.0}]
        wx, wy = sim_multi.detour_waypoint(10.0, 50.0, 90.0, 50.0, obs)
        # 绕行点必须远离障碍物圆心（偏离直线 y=50）
        self.assertGreater(abs(wy - 50.0), 8.0)
        d_obs = ((wx - 50.0) ** 2 + (wy - 50.0) ** 2) ** 0.5
        self.assertGreater(d_obs, 12.0)

    def test_strait_and_sequential_rollouts_zero_obstacle_collision(self):
        # 1) 海峡 4 岛礁绕障合围
        m_strait = map_spec.get_preset_map("strait_blockade")
        alloc = allocator.allocate_tasks(m_strait, method="milp")
        res = sim_multi.rollout_map(
            m_strait, alloc,
            {"strategy": "apf", "params": strategies.get_strategy("apf").default()},
            fidelity="B2", executor="ideal", T=120.0, seed=0, record_frames=True,
        )
        self.assertTrue(res["captured"])
        self.assertEqual(res["obstacle_collision_steps"], 0)
        self.assertEqual(res["target_collision_steps"], 0)
        self.assertGreater(len(res["frames"]), 10)

        # 2) 兵力受限 4 艇序贯转火捕获 2 个目标
        m_seq = map_spec.get_preset_map("force_limited_seq")
        alloc_seq = allocator.allocate_tasks(m_seq, method="milp")
        res_seq = sim_multi.rollout_map(
            m_seq, alloc_seq,
            {"strategy": "sector_lock", "params": strategies.get_strategy("sector_lock").default()},
            fidelity="B2", executor="ideal", T=150.0, seed=0,
        )
        self.assertTrue(res_seq["captured"])
        self.assertEqual(res_seq["captured_count"], 2)
        self.assertGreaterEqual(len(res_seq["switch_events"]), 1)
        self.assertEqual(res_seq["obstacle_collision_steps"], 0)

    def test_captured_group_station_keeps_without_wandering(self):
        # 构造 T1 极近（早早被捕获）、T2 较远（晚捕获）的 6 艇 2 目标场景，验证 T1 编组捕获后原地看守不乱跑
        m = {
            "name": "early_capture_guard_test",
            "world": [0.0, 180.0, 0.0, 180.0],
            "usvs": [
                {"id": 1, "x": 35.0, "y": 145.0, "heading": 0.0},
                {"id": 2, "x": 55.0, "y": 145.0, "heading": 180.0},
                {"id": 3, "x": 45.0, "y": 130.0, "heading": 90.0},
                {"id": 4, "x": 20.0, "y": 25.0, "heading": 0.0},
                {"id": 5, "x": 20.0, "y": 50.0, "heading": 0.0},
                {"id": 6, "x": 20.0, "y": 75.0, "heading": 0.0},
            ],
            "targets": [
                {"id": "T1", "x": 45.0, "y": 142.0, "heading": 0.0, "v": 0.6, "policy": "straight"},
                {"id": "T2", "x": 135.0, "y": 50.0, "heading": 0.0, "v": 1.2, "policy": "greedy"},
            ],
            "obstacles": [{"id": "O1", "x": 85.0, "y": 60.0, "r": 10.0}],
        }
        alloc = allocator.allocate_tasks(m, method="milp")
        res = sim_multi.rollout_map(
            m, alloc,
            {"strategy": "apf", "params": strategies.get_strategy("apf").default()},
            fidelity="B2", executor="ideal", T=120.0, seed=0, record_frames=True,
        )
        self.assertTrue(res["captured"])
        t1_time = res["capture_times"]["T1"]
        t2_time = res["capture_times"]["T2"]
        self.assertIsNotNone(t1_time)
        self.assertIsNotNone(t2_time)
        self.assertGreater(t2_time - t1_time, 10.0, "Expected T1 captured much earlier than T2")

        # 结束时刻，T1 编组的 3 艘艇必须稳稳停留在 T1 捕获圈附近（<= 16 m），且速度已刹停（<= 0.8 m/s）
        last_fr = res["frames"][-1]
        t1_pos = next(t for t in last_fr["targets"] if t["id"] == "T1")
        t1_group = next(g["usv_ids"] for g in alloc["groups"] if g["target_id"] == "T1")
        for uid in t1_group:
            u = next(x for x in last_fr["usvs"] if x["id"] == uid)
            d = ((u["x"] - t1_pos["x"]) ** 2 + (u["y"] - t1_pos["y"]) ** 2) ** 0.5
            self.assertLessEqual(d, 16.0, f"Guarding USV {uid} wandered {d:.2f}m away from captured T1!")
            self.assertLessEqual(u["v"], 0.8, f"Guarding USV {uid} still moving fast v={u['v']}m/s!")

    def test_planner_tactical_directives_and_offline_e2e(self):
        m = map_spec.get_preset_map("island_dual")
        td = planner.extract_tactical_directives("先抓T2，1号追T1，用宽阵面围捕，安全第一", m)
        self.assertEqual(td["fixed_assignments"], [(1, "T1")])
        self.assertEqual(td["target_priority"][0], "T2")
        self.assertEqual(td["strategy_hints"].get("*"), "wide_spread")

        # 1) 不可测物理要求在沙盘模式仍须显式拒识（零求解开销）
        cl_unm = _MockClient([{
            "status": "unmeasurable",
            "scenario": "greedy",
            "reason": "水下噪声分贝不可测",
            "clarification_question": "当前仿真不观测水下噪声分贝。",
            "semantic_spec": {"unmeasurable": [{"raw_text": "静音低于80分贝", "reason": "not_measurable"}]},
        }])
        r_unm = planner.run_sandbox_mission(
            m, "要求静音低于80分贝，同时110秒内全部合围",
            alloc_method="milp", bo_budget=4, micro_calib_per_strat=2, client=cl_unm,
        )
        self.assertEqual(r_unm["status"], "unmeasurable")
        self.assertIsNone(r_unm["downstream"])

        # 2) 清晰多目标战术任务 -> 在线微标定 -> 门控 -> Tier-1 证伪 -> 闭环求解
        cl_ok = _MockClient([{
            "status": "clear",
            "scenario": "greedy",
            "reason": "清晰多目标围捕任务",
            "semantic_spec": {
                "constraints": [
                    {"metric": "capture_time", "level": "low", "dir": "<="},
                    {"metric": "min_pair_dist", "level": "low", "dir": ">="},
                ],
                "priority": ["min_pair_dist", "capture_time"],
                "user_numbers": {"capture_time": 120.0},
                "unmeasurable": [],
                "hard_no_collision": True,
            },
        }])
        r_ok = planner.run_sandbox_mission(
            m, "1号追T1，先抓T2，120秒内合围，安全第一",
            alloc_method="milp", fidelity="B2", executor="ideal",
            bo_budget=4, micro_calib_per_strat=3, client=cl_ok,
        )
        self.assertIn(r_ok["status"], ("solved", "solve_failed"))
        self.assertIsNotNone(r_ok["downstream"])
        self.assertTrue(r_ok["verification"]["passed_tier1"])
        self.assertEqual(r_ok["downstream"]["metrics"]["obstacle_collision_steps"], 0)
        self.assertGreater(len((r_ok.get("replay") or {}).get("frames") or []), 10)


if __name__ == "__main__":
    unittest.main()
