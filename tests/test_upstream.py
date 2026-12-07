# -*- coding: utf-8 -*-
"""上游主干单元测试契约（由主 Agent 维护，dsh 不可修改）。"""
import copy
import unittest

from downstream import spec_eval
from upstream import grounding_gate, parser, pipeline, schema, verifier


class _MockClient(object):
    """离线确定性 Mock LLM 客户端，按队列返回预置 JSON。"""

    def __init__(self, responses):
        self._responses = list(responses)
        self.calls = []

    def ask_json(self, sys_msg, user_msg, tag=""):
        self.calls.append((tag, user_msg))
        if not self._responses:
            raise RuntimeError("MockClient ran out of responses")
        return copy.deepcopy(self._responses.pop(0))


class TestUpstreamBackbone(unittest.TestCase):
    def test_schema_scenario_and_surface_numbers(self):
        norm = schema.normalize_semantic_spec({
            "constraints": [
                {"metric": "capture_time", "level": "medium", "dir": "<="},
                {"metric": "radar_stealth", "level": "high", "dir": "<="},
            ],
            "priority": ["capture_time", "radar_stealth"],
            "user_numbers": {"capture_time": 60.0},
        })
        used_metrics = {c["metric"] for c in norm["constraints"]}
        self.assertIn("capture_time", used_metrics)
        self.assertNotIn("radar_stealth", used_metrics)
        self.assertTrue(len(norm["unmeasurable"]) >= 1)

        self.assertEqual(parser.infer_scenario("目标会主动贪心躲避，快点抓")["scenario"], "greedy")
        self.assertEqual(parser.infer_scenario("目标从侧面横穿航道")["scenario"], "cross")
        self.assertEqual(parser.infer_scenario("目标保持直线逃跑")["scenario"], "straight")
        self.assertEqual(parser.infer_scenario("随便说一句", explicit_scenario="cross")["scenario"], "cross")

        surf = parser.extract_surface_assertions("要求一分钟半内捕获目标，最小安全间距不小于4.5米")
        self.assertAlmostEqual(surf["user_numbers"].get("capture_time", -1), 90.0, places=1)
        self.assertAlmostEqual(surf["user_numbers"].get("min_pair_dist", -1), 4.5, places=1)

        surf_db = parser.extract_surface_assertions("要求静音航行，水下噪声不能超过80分贝")
        self.assertNotIn("capture_time", surf_db["user_numbers"])
        self.assertIn("分贝", surf_db["unmeasurable_cues"])

        surf_delay = parser.extract_surface_assertions("两艘船先追，最后一艘10s后再动去追")
        self.assertNotIn("capture_time", surf_delay["user_numbers"])

    def test_cross_env_grounding_gate_b2_vs_b3(self):
        cal_b2 = grounding_gate.load_calib("B2", "ideal")
        cal_b3 = grounding_gate.load_calib("B3", "ideal")
        sem = schema.normalize_semantic_spec({
            "constraints": [
                {"metric": "capture_time", "level": "low", "dir": "<="},
                {"metric": "min_pair_dist", "level": "high", "dir": ">="},
            ],
            "priority": ["min_pair_dist", "capture_time"],
            "user_numbers": {"capture_time": 90.0, "min_pair_dist": 8.5},
        })
        g_b2 = grounding_gate.ground_and_gate(sem, cal_b2, "straight")
        g_b3 = grounding_gate.ground_and_gate(sem, cal_b3, "straight")
        self.assertTrue(g_b2["feasible"], f"Expected feasible in B2, got: {g_b2}")
        self.assertEqual(g_b2["status"], "ok")
        self.assertFalse(g_b3["feasible"], f"Expected infeasible in B3, got: {g_b3}")
        self.assertEqual(g_b3["status"], "infeasible")
        self.assertTrue(bool(g_b3["gap_summary"]))

    def test_battery_zero_fpr_prop6_7_and_mutants(self):
        cal_b2 = grounding_gate.load_calib("B2", "ideal")
        q = cal_b2["by_scenario"]["straight"]["quantiles"]
        ct = round(float(q["capture_time"]["p75"]), 1)
        sep = round(float(q["min_pair_dist"]["p50"]), 2)
        gs = spec_eval.make_grounded_spec(
            {"capture_time": ct, "min_pair_dist": sep},
            priority=["min_pair_dist", "capture_time"],
        )
        gs["unexecutable_clauses"] = []
        ass = schema.normalize_assertions({
            "expected_constraints": {"capture_time": ct, "min_pair_dist": sep},
            "expected_priority": ["min_pair_dist", "capture_time"],
            "expected_dirs": {"capture_time": "<=", "min_pair_dist": ">="},
            "unmeasurable_cues": [],
            "user_numbers": {"capture_time": ct, "min_pair_dist": sep},
        })

        # 1. Faithful -> strictly 0% FPR (including when objectives is non-empty!)
        r_clean = verifier.run_falsification_battery(gs, ass, cal_b2, "straight")
        self.assertFalse(r_clean["flagged"], f"False positive on faithful spec: {r_clean}")

        gs_with_obj = copy.deepcopy(gs)
        gs_with_obj["objectives"] = [{"metric": "sector_gap", "level": "medium", "dir": "<="}]
        r_obj = verifier.run_falsification_battery(gs_with_obj, ass, cal_b2, "straight")
        self.assertFalse(r_obj["flagged"], f"False positive with non-empty objectives: {r_obj}")

        # 2. Prop. 6 control (uniform objective scaling) -> strictly 0%
        r_u8 = verifier.run_falsification_battery(gs, ass, cal_b2, "straight", score_scale=2.5)
        self.assertFalse(r_u8["flagged"], f"Prop 6 control U8 must be 0%: {r_u8}")

        # 3. Prop. 7 control (redundant slack row) -> strictly 0%
        gs_u9 = copy.deepcopy(gs)
        gs_u9["constraints"]["path_length"] = {"metric": "path_length", "threshold": 9999.0, "dir": "<="}
        gs_u9["thresholds"]["path_length"] = 9999.0
        r_u9 = verifier.run_falsification_battery(gs_u9, ass, cal_b2, "straight")
        self.assertFalse(r_u9["flagged"], f"Prop 7 control U9 must be 0%: {r_u9}")

        # 4. Direction flip -> caught by U-A0
        gs_flip = copy.deepcopy(gs)
        gs_flip["constraints"]["min_pair_dist"]["dir"] = "<="
        r_flip = verifier.run_falsification_battery(gs_flip, ass, cal_b2, "straight")
        self.assertTrue(r_flip["flagged"])
        self.assertIn("U-A0", r_flip["convicting_classes"])

        # 5. Priority inversion -> caught by U-A3
        gs_prio = copy.deepcopy(gs)
        gs_prio["priority"] = ["capture_time", "min_pair_dist"]
        r_prio = verifier.run_falsification_battery(gs_prio, ass, cal_b2, "straight")
        self.assertTrue(r_prio["flagged"])
        self.assertIn("U-A3", r_prio["convicting_classes"])

        # 6. Omission -> caught by U-A2 or U-A4
        gs_omit = spec_eval.make_grounded_spec({"min_pair_dist": sep}, priority=["min_pair_dist"])
        r_omit = verifier.run_falsification_battery(gs_omit, ass, cal_b2, "straight")
        self.assertTrue(r_omit["flagged"])
        self.assertTrue({"U-A2", "U-A4"} & set(r_omit["convicting_classes"]))

        # 7. Silent proxy for unmeasurable cue -> caught by U-A0
        ass_unm = copy.deepcopy(ass)
        ass_unm["unmeasurable_cues"] = ["水下静音不超过80分贝"]
        r_unm = verifier.run_falsification_battery(gs, ass_unm, cal_b2, "straight")
        self.assertTrue(r_unm["flagged"])
        self.assertIn("U-A0", r_unm["convicting_classes"])

    def test_binding_consistent_gate(self):
        gs = spec_eval.make_grounded_spec(
            {"capture_time": 60.0, "min_pair_dist": 4.0},
            priority=["min_pair_dist", "capture_time"],
        )
        ass_ok = schema.normalize_assertions({
            "expected_constraints": {"capture_time": 60.0, "min_pair_dist": 4.0},
            "expected_priority": ["min_pair_dist", "capture_time"],
            "user_numbers": {"capture_time": 60.0},
        })
        gate_ok = verifier.check_binding_consistency(gs, ass_ok)
        self.assertTrue(gate_ok["consistent"])
        self.assertTrue(gate_ok["eligible_for_hard_gate"])

        ass_bad = copy.deepcopy(ass_ok)
        ass_bad["user_numbers"] = {"capture_time": 40.0}
        gate_bad = verifier.check_binding_consistency(gs, ass_bad)
        self.assertFalse(gate_bad["consistent"])
        self.assertFalse(gate_bad["eligible_for_hard_gate"])
        self.assertTrue(len(gate_bad["mismatches"]) >= 1)

    def test_pipeline_offline_e2e_with_mock_llm(self):
        # Branch 1: ambiguous
        c_amb = _MockClient([{
            "status": "ambiguous",
            "scenario": "straight",
            "clarification_question": "请说明您希望优先保证捕获速度还是安全间距？",
            "reason": "目标指代不明",
            "semantic_spec": {},
        }])
        res_amb = pipeline.run_mission("按上次的来就行", fidelity="B2", client=c_amb, solve=True)
        self.assertEqual(res_amb["status"], "needs_clarification")
        self.assertTrue(bool(res_amb["parse"]["clarification_question"]))
        self.assertIsNone(res_amb["downstream"])

        # Branch 2: unmeasurable
        c_unm = _MockClient([{
            "status": "unmeasurable",
            "scenario": "straight",
            "clarification_question": "当前仿真不观测水下声学噪声（分贝），无法直接约束。",
            "reason": "超出观测边界",
            "semantic_spec": {"unmeasurable": [{"raw_text": "噪声低于80分贝", "reason": "unmeasurable"}]},
        }])
        res_unm = pipeline.run_mission("要求航行噪声低于80分贝", fidelity="B2", client=c_unm, solve=True)
        self.assertEqual(res_unm["status"], "unmeasurable")
        self.assertIsNone(res_unm["downstream"])

        # Branch 3: B3 physically infeasible -> blocked at grounding gate (0 simulation cost)
        c_inf = _MockClient([{
            "status": "clear",
            "scenario": "straight",
            "reason": "清晰数值需求",
            "semantic_spec": {
                "constraints": [
                    {"metric": "capture_time", "level": "low", "dir": "<="},
                    {"metric": "min_pair_dist", "level": "high", "dir": ">="},
                ],
                "priority": ["min_pair_dist", "capture_time"],
                "user_numbers": {"capture_time": 90.0, "min_pair_dist": 8.5},
                "unmeasurable": [],
            },
        }])
        res_inf = pipeline.run_mission("目标直线逃跑，90秒内抓住且最小安全间距不小于8.5米", fidelity="B3", client=c_inf, solve=True)
        self.assertEqual(res_inf["status"], "infeasible")
        self.assertIsNone(res_inf["downstream"])

        # Branch 4: B2 clear + feasible -> full E2E solve_and_verify!
        c_ok = _MockClient([{
            "status": "clear",
            "scenario": "straight",
            "reason": "清晰可执行需求",
            "semantic_spec": {
                "constraints": [
                    {"metric": "capture_time", "level": "low", "dir": "<="},
                    {"metric": "min_pair_dist", "level": "low", "dir": ">="},
                ],
                "priority": ["min_pair_dist", "capture_time"],
                "user_numbers": {"capture_time": 90.0, "min_pair_dist": 3.0},
                "unmeasurable": [],
            },
        }])
        res_ok = pipeline.run_mission(
            "目标直线逃跑，90秒内抓住就行，安全间距不低于3米，安全优先",
            fidelity="B2",
            client=c_ok,
            solve=True,
            bo_budget=4,
            eval_seeds=(0,),
            max_relax_rounds=0,
        )
        self.assertIn(res_ok["status"], ("solved", "solve_failed"))
        self.assertTrue(res_ok["verification"]["passed_tier1"])
        self.assertTrue(bool(res_ok["confirmation_card"]))
        self.assertEqual(res_ok["spec_state"]["revision"], 1)
        self.assertIsNotNone(res_ok["downstream"])
        self.assertIsNotNone(res_ok["downstream"]["metrics"])
        self.assertIn("worst_seed_metrics", res_ok["downstream"])
        self.assertIn("llm_stats", res_ok)
        self.assertTrue(res_ok["spec_state"]["semantic_spec"]["hard_no_collision"])

    def test_p0_independent_qualitative_and_binding_escalation_and_repair(self):
        cal_b2 = grounding_gate.load_calib("B2", "ideal")
        # 1) Independent Pass-1 qualitative & priority anchor extraction
        surf = parser.extract_surface_assertions("目标横穿，尽量省电，队形尽量铺开，安全第一，千万别撞船")
        self.assertIn("path_length", surf["surface_qualitative"])
        self.assertIn("sector_gap", surf["surface_qualitative"])
        self.assertIn("collision_steps", surf["surface_qualitative"])
        self.assertEqual(surf["surface_priority_anchors"][0], "min_pair_dist")

        # 2) Binding-Consistent Gate (§6.1) escalates to Tier-2 when client cannot align mismatch
        gs = spec_eval.make_grounded_spec(
            {"capture_time": 60.0, "min_pair_dist": 4.0},
            priority=["min_pair_dist", "capture_time"],
        )
        ass_mismatch = schema.normalize_assertions({
            "expected_constraints": {"capture_time": 60.0, "min_pair_dist": 4.0},
            "expected_priority": ["min_pair_dist", "capture_time"],
            "user_numbers": {"capture_time": 42.0},
        })
        v_esc = verifier.verify_and_repair(
            "60秒内抓", {}, gs, ass_mismatch, cal_b2, "straight", client=None, max_repairs=0
        )
        self.assertTrue(v_esc["escalated_to_tier2"])
        self.assertTrue(v_esc["passed_tier1"])
        self.assertIn("Binding Gate", v_esc["confirmation_card"])

        # 3) Online 1-shot targeted repair recovers from independent qualitative omission
        c_rep = _MockClient([
            # Initial parse omits path_length even though text explicitly asked 省电
            {
                "status": "clear",
                "scenario": "straight",
                "semantic_spec": {
                    "constraints": [{"metric": "capture_time", "level": "low", "dir": "<="}],
                    "priority": ["capture_time"],
                    "user_numbers": {"capture_time": 90.0},
                    "unmeasurable": [],
                },
            },
            # Targeted repair response adds path_length back cleanly
            {
                "semantic_spec": {
                    "constraints": [
                        {"metric": "capture_time", "level": "low", "dir": "<=", "threshold": 90.0},
                        {"metric": "path_length", "level": "medium", "dir": "<="},
                    ],
                    "priority": ["capture_time", "path_length"],
                    "user_numbers": {"capture_time": 90.0},
                    "unmeasurable": [],
                    "hard_no_collision": True,
                }
            },
        ])
        res_rep = pipeline.run_mission(
            "目标直线逃跑，90秒内抓住，尽量省电",
            fidelity="B2", client=c_rep, solve=False,
        )
        self.assertEqual(res_rep["status"], "verified_ready")
        self.assertTrue(res_rep["verification"]["repaired"])
        self.assertTrue(res_rep["verification"]["passed_tier1"])
        self.assertIn("path_length", res_rep["spec_state"]["grounded_spec"]["thresholds"])

    def test_fragile_single_seed_gate_and_deterministic_bound_projection(self):
        # 1) Static gate rejects isolated 1-seed fluke when multi_seed_hits == 0
        from downstream import diagnose
        cal_mock = {
            "seeds": [0, 1],
            "by_scenario": {
                "straight": {
                    "quantiles": {
                        "capture_time": {"min": 25.0, "p10": 35.0, "p25": 45.0, "p50": 55.0, "p75": 70.0, "p90": 95.0, "max": 118.0},
                        "min_pair_dist": {"min": 2.0, "p10": 3.0, "p25": 4.0, "p50": 5.0, "p75": 6.5, "p90": 7.5, "max": 8.6},
                    },
                    "feasible_samples": [
                        {"strategy": "wide_spread", "param_idx": 0, "seed": 0, "capture_time": 60.0, "min_pair_dist": 8.55,
                         "sector_gap": 180.0, "path_length": 400.0, "collision_steps": 0.0, "thrust_peak": 0.0, "turn_time": 0.0},
                        {"strategy": "wide_spread", "param_idx": 0, "seed": 1, "capture_time": 65.0, "min_pair_dist": 6.20,
                         "sector_gap": 180.0, "path_length": 410.0, "collision_steps": 0.0, "thrust_peak": 0.0, "turn_time": 0.0},
                    ],
                }
            },
        }
        gs_fluke = spec_eval.make_grounded_spec({"capture_time": 90.0, "min_pair_dist": 8.5})
        rep = diagnose.check_static_feasibility(gs_fluke, cal_mock, "straight")
        self.assertEqual(rep["joint_hits"], 1)
        self.assertEqual(rep["multi_seed_hits"], 0)
        self.assertTrue(rep["fragile_feasibility"])
        sem_fluke = schema.normalize_semantic_spec({
            "constraints": [
                {"metric": "capture_time", "level": "low", "dir": "<="},
                {"metric": "min_pair_dist", "level": "high", "dir": ">="},
            ],
            "priority": ["min_pair_dist", "capture_time"],
            "user_numbers": {"capture_time": 90.0, "min_pair_dist": 8.5},
        })
        gate_fluke = grounding_gate.ground_and_gate(sem_fluke, cal_mock, "straight")
        self.assertFalse(gate_fluke["feasible"])
        self.assertEqual(gate_fluke["status"], "infeasible")
        self.assertIn("单种子偶然命中", gate_fluke["gap_summary"])

        # 2) Deterministic U-A1 projection fallback recovers out-of-bounds threshold if LLM repair stays OOB
        cal_b2 = grounding_gate.load_calib("B2", "ideal")
        q_ct = cal_b2["by_scenario"]["straight"]["quantiles"]["capture_time"]
        bad_ct = round(0.3 * float(q_ct["min"]), 1)
        sem_bad = schema.normalize_semantic_spec({
            "constraints": [{"metric": "capture_time", "level": "high", "dir": "<="}],
            "priority": ["capture_time"],
            "user_numbers": {"capture_time": bad_ct},
        })
        gs_bad = spec_eval.make_grounded_spec({"capture_time": bad_ct}, priority=["capture_time"])
        ass_ok = schema.normalize_assertions({
            "expected_constraints": {"capture_time": round(float(q_ct["p50"]), 1)},
            "expected_priority": ["capture_time"],
            "user_numbers": {},
        })
        # Mock LLM returns still-OOB threshold -> deterministic projection must clamp it cleanly
        c_oob = _MockClient([{
            "semantic_spec": {
                "constraints": [{"metric": "capture_time", "level": "high", "dir": "<="}],
                "priority": ["capture_time"],
                "user_numbers": {"capture_time": bad_ct},
                "unmeasurable": [],
            }
        }])
        vr = verifier.verify_and_repair(
            "目标直线逃跑，尽快抓到", sem_bad, gs_bad, ass_ok, cal_b2, "straight",
            client=c_oob, max_repairs=1,
        )
        self.assertTrue(vr["deterministic_bound_projected"])
        self.assertNotIn("U-A1", vr["tier1_report"]["convicting_classes"])
        self.assertGreaterEqual(vr["repaired_grounded_spec"]["thresholds"]["capture_time"], float(q_ct["min"]))


if __name__ == "__main__":
    unittest.main()
