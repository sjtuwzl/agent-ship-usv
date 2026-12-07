# -*- coding: utf-8 -*-
"""P2.8 多轮增量规约编辑与版本回退单元测试（离线 Mock，零网络依赖）。"""
import copy
import unittest

from upstream import grounding_gate, refiner, schema


class _MockClient(object):
    def __init__(self, responses):
        self._res = list(responses)

    def ask_json(self, sys_msg, user_msg, tag=""):
        return copy.deepcopy(self._res.pop(0))


class TestMultiTurnRefiner(unittest.TestCase):
    def _base_state(self, fidelity="B2"):
        cal = grounding_gate.load_calib(fidelity, "ideal")
        sem = schema.normalize_semantic_spec({
            "constraints": [
                {"metric": "capture_time", "level": "medium", "dir": "<=", "threshold": 65.0},
                {"metric": "min_pair_dist", "level": "medium", "dir": ">=", "threshold": 4.0},
            ],
            "priority": ["min_pair_dist", "capture_time"],
            "user_numbers": {"capture_time": 65.0, "min_pair_dist": 4.0},
            "hard_no_collision": True,
        })
        g = grounding_gate.ground_and_gate(sem, cal, "straight")
        ass = schema.normalize_assertions({
            "expected_constraints": dict(g["thresholds"]),
            "expected_priority": list(sem["priority"]),
            "user_numbers": dict(sem["user_numbers"]),
        })
        return schema.make_spec_state(
            "目标直线逃跑，65秒内抓住，安全间距不低于4米",
            "straight", fidelity, "ideal", sem, g["grounded_spec"], ass, revision=1
        )

    def test_apply_delta_and_rollback(self):
        st1 = self._base_state("B2")
        cl = _MockClient([{
            "action": "patch",
            "add_or_update": [
                {"metric": "capture_time", "level": "low", "threshold": 85.0},
                {"metric": "sector_gap", "level": "medium", "threshold": None},
            ],
            "remove": [],
            "priority": ["min_pair_dist", "sector_gap", "capture_time"],
            "hard_no_collision": None,
            "unmeasurable": [],
            "reason": "时间放宽至85秒并新增扇区铺开要求",
        }])
        res = refiner.refine_mission(st1, "队形再铺开点，时间放宽到85秒，其他不变", client=cl, solve=False)
        self.assertEqual(res["status"], "verified_ready")
        st2 = res["spec_state"]
        self.assertEqual(st2["revision"], 2)
        self.assertEqual(len(st2["history"]), 1)
        thrs = st2["grounded_spec"]["thresholds"]
        self.assertAlmostEqual(thrs["capture_time"], 85.0, places=1)
        self.assertAlmostEqual(thrs["min_pair_dist"], 4.0, places=1)
        self.assertIn("sector_gap", thrs)

        # Rollback cleanly restores v1
        restored = refiner.rollback_spec_state(st2)
        self.assertEqual(restored["revision"], 1)
        self.assertNotIn("sector_gap", restored["grounded_spec"]["thresholds"])
        self.assertAlmostEqual(restored["grounded_spec"]["thresholds"]["capture_time"], 65.0, places=1)

    def test_infeasible_delta_preserves_previous_state(self):
        st1 = self._base_state("B3")
        cl = _MockClient([{
            "action": "patch",
            "add_or_update": [{"metric": "min_pair_dist", "level": "high", "threshold": 9.0}],
            "remove": [],
            "priority": None,
            "reason": "将最小安全间距提高至9米",
        }])
        res = refiner.refine_mission(st1, "把安全间距提高到9米", client=cl, solve=False)
        self.assertEqual(res["status"], "infeasible")
        # Must NOT corrupt original SpecState
        self.assertEqual(res["spec_state"]["revision"], 1)
        self.assertAlmostEqual(res["spec_state"]["grounded_spec"]["thresholds"]["min_pair_dist"], 4.0, places=1)

    def test_unmeasurable_delta_rejected_cleanly(self):
        st1 = self._base_state("B2")
        cl = _MockClient([{
            "action": "unmeasurable",
            "add_or_update": [],
            "remove": [],
            "unmeasurable": [{"raw_text": "水下静音不超过70分贝", "reason": "unmeasurable"}],
            "reason": "包含不可测声学指标",
        }])
        res = refiner.refine_mission(st1, "顺便静音航行不超过70分贝", client=cl, solve=False)
        self.assertEqual(res["status"], "unmeasurable")
        self.assertEqual(res["spec_state"]["revision"], 1)


if __name__ == "__main__":
    unittest.main()
