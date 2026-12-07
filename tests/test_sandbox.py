# -*- coding: utf-8 -*-
"""自定义多目标/障碍物战术沙盘全链路单测（100% 离线，零外部依赖）。"""
import os
import tempfile
import unittest

import demo_visual
from downstream import strategies
from sandbox import allocator, map_spec, planner, sim_multi


class _MockLLM(object):
    def __init__(self, payload):
        self.payload = payload

    def ask_json(self, system, user, tag=None):
        return dict(self.payload)


class TestSandboxMapAndAllocator(unittest.TestCase):
    def test_presets_validation_and_json_roundtrip(self):
        names = map_spec.list_preset_maps()
        self.assertEqual(set(names), {"island_dual", "strait_blockade", "force_limited_seq"})
        for name in names:
            m = map_spec.get_preset_map(name)
            val = map_spec.validate_map_spec(m)
            self.assertTrue(val["valid"], f"Preset {name} invalid: {val}")

        # JSON save & reload roundtrip
        m0 = map_spec.get_preset_map("island_dual")
        with tempfile.TemporaryDirectory() as td:
            p = os.path.join(td, "m.json")
            map_spec.save_map_file(m0, p)
            m1 = map_spec.load_map_file(p)
            self.assertEqual(len(m1["usvs"]), len(m0["usvs"]))
            self.assertEqual(len(m1["targets"]), len(m0["targets"]))
            self.assertEqual(len(m1["obstacles"]), len(m0["obstacles"]))

        # Overlapping USV pushed outside obstacle radius
        bad = {
            "name": "overlap_test",
            "world": [0, 150, 0, 150],
            "usvs": [{"id": 1, "x": 50.0, "y": 50.0}],
            "targets": [{"id": "T1", "x": 110.0, "y": 110.0}],
            "obstacles": [{"id": "O1", "x": 50.0, "y": 50.0, "r": 10.0}],
        }
        norm = map_spec.normalize_map_spec(bad)
        u = norm["usvs"][0]
        o = norm["obstacles"][0]
        d = ((u["x"] - o["x"]) ** 2 + (u["y"] - o["y"]) ** 2) ** 0.5
        self.assertGreaterEqual(d, o["r"] + 2.5)

    def test_allocators_simultaneous_sequential_and_fixed(self):
        # 1) strait_blockade: 4 USVs vs 1 target -> all 4 USVs assigned!
        m_strait = map_spec.get_preset_map("strait_blockade")
        for meth in ("greedy", "hungarian", "milp"):
            al = allocator.allocate_tasks(m_strait, method=meth)
            self.assertTrue(al["feasible"])
            self.assertEqual(al["mode"], "simultaneous")
            self.assertEqual(sorted(al["groups"][0]["usv_ids"]), [1, 2, 3, 4])

        # 2) island_dual: MILP honors fixed_assignments (1 -> T1) & compare_allocators works
        m_dual = map_spec.get_preset_map("island_dual")
        al_fix = allocator.allocate_tasks(m_dual, method="milp", fixed_assignments=[(1, "T1")])
        self.assertTrue(al_fix["feasible"])
        t1_grp = [g for g in al_fix["groups"] if g["target_id"] == "T1"][0]
        self.assertIn(1, t1_grp["usv_ids"])
        cmp_res = allocator.compare_allocators(m_dual)
        self.assertEqual(len(cmp_res["rows"]), 3)

        # 3) force_limited_seq: 4 USVs vs 2 targets -> sequential mode
        m_seq = map_spec.get_preset_map("force_limited_seq")
        al_seq = allocator.allocate_tasks(m_seq, method="milp")
        self.assertTrue(al_seq["feasible"])
        self.assertEqual(al_seq["mode"], "sequential")
        self.assertEqual(len(al_seq["queued_targets"]), 1)

        # 4) Insufficient force (2 USVs) rejected cleanly
        m_small = {
            "name": "tiny",
            "world": [0, 150, 0, 150],
            "usvs": [{"id": 1, "x": 20, "y": 40}, {"id": 2, "x": 20, "y": 80}],
            "targets": [{"id": "T1", "x": 100, "y": 60}],
            "obstacles": [],
        }
        al_small = allocator.allocate_tasks(m_small, method="milp")
        self.assertFalse(al_small["feasible"])


class TestSandboxSimAndPlanner(unittest.TestCase):
    def test_multi_target_obstacle_avoidance_and_sequential_switch(self):
        # strait_blockade with 4 USVs & 4 islands -> capture + 0 obstacle collisions
        m_strait = map_spec.get_preset_map("strait_blockade")
        al = allocator.allocate_tasks(m_strait, method="milp")
        res = sim_multi.rollout_map(
            m_strait, al,
            {"strategy": "apf", "params": strategies.get_strategy("apf").default()},
            fidelity="B2", executor="ideal", T=150.0, seed=0, record_frames=True,
        )
        self.assertTrue(res["captured"])
        self.assertEqual(res["obstacle_collision_steps"], 0)
        self.assertEqual(res["target_collision_steps"], 0)
        self.assertGreater(len(res["frames"]), 5)

        # force_limited_seq -> captures both targets via automatic sequential switch
        m_seq = map_spec.get_preset_map("force_limited_seq")
        al_seq = allocator.allocate_tasks(m_seq, method="milp")
        res_seq = sim_multi.rollout_map(
            m_seq, al_seq,
            {"strategy": "sector_lock", "params": strategies.get_strategy("sector_lock").default()},
            fidelity="B2", executor="ideal", T=150.0, seed=0, record_frames=False,
        )
        self.assertTrue(res_seq["captured"])
        self.assertEqual(res_seq["captured_count"], 2)
        self.assertGreaterEqual(len(res_seq["switch_events"]), 1)
        self.assertEqual(res_seq["obstacle_collision_steps"], 0)

    def test_planner_tactical_extraction_unmeasurable_and_e2e(self):
        m_dual = map_spec.get_preset_map("island_dual")
        td = planner.extract_tactical_directives("1号必须追T1，先抓T2，用宽阵面，别撞船", m_dual)
        self.assertIn((1, "T1"), td["fixed_assignments"])
        self.assertEqual(td["target_priority"][0], "T2")
        self.assertEqual(td["strategy_hints"].get("*"), "wide_spread")

        # Unmeasurable refusal preserved in sandbox mode
        r_unm = planner.run_sandbox_mission(
            m_dual, "要求静音航行，水下噪声不超过80分贝",
            client=_MockLLM({"status": "unmeasurable", "scenario": "straight", "reason": "噪声不可测",
                             "semantic_spec": {"unmeasurable": [{"raw_text": "80分贝"}]}}),
            solve=True,
        )
        self.assertEqual(r_unm["status"], "unmeasurable")

        # Full offline E2E on strait_blockade (micro-calib + gate + Tier-1 + BO + frames)
        m_strait = map_spec.get_preset_map("strait_blockade")
        c_ok = _MockLLM({
            "status": "clear", "scenario": "straight", "reason": "清晰",
            "semantic_spec": {
                "constraints": [
                    {"metric": "capture_time", "level": "low", "dir": "<="},
                    {"metric": "min_pair_dist", "level": "low", "dir": ">="},
                ],
                "priority": ["min_pair_dist", "capture_time"],
                "user_numbers": {"capture_time": 100.0, "min_pair_dist": 2.0},
                "unmeasurable": [],
                "hard_no_collision": True,
            },
        })
        r_ok = planner.run_sandbox_mission(
            m_strait, "100秒内通过海峡围住目标，别撞礁石和船",
            alloc_method="milp", fidelity="B2", executor="ideal",
            bo_budget=4, micro_calib_per_strat=3, T=120.0, seed=0,
            client=c_ok, solve=True,
        )
        self.assertEqual(r_ok["status"], "solved")
        self.assertTrue(r_ok["verification"]["passed_tier1"])
        self.assertTrue(r_ok["downstream"]["passed"])
        self.assertEqual(r_ok["downstream"]["metrics"]["obstacle_collision_steps"], 0)
        self.assertGreater(len((r_ok.get("replay") or {}).get("frames", [])), 5)

    def test_demo_visual_dual_mode_html_renders_cleanly(self):
        html = demo_visual._html_template(None, interactive_server=True)
        for token in (
            "standardView", "sandboxView", "btnModeStd", "btnModeSb",
            "sbCanvas", "SB_PRESETS", "/api/sandbox/run", "/api/sandbox/allocate",
            "chartTg", "/api/mid_replan", "worst_seed_passed",
        ):
            self.assertIn(token, html, f"Missing expected UI token: {token}")


if __name__ == "__main__":
    unittest.main()
