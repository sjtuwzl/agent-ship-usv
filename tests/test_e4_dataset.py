# -*- coding: utf-8 -*-
"""E4 基准真值锁死单测：用 B2/B3 真实标定档案逐条验证数值与跨环境边界标签 100% 真实无误。"""
import unittest

from benchmarks import e4_dataset, e4_ood_dataset
from downstream import diagnose, spec_eval
from upstream import grounding_gate


class TestE4DatasetGroundTruth(unittest.TestCase):
    def test_e4_size_and_buckets(self):
        cases = e4_dataset.get_e4_cases()
        self.assertEqual(len(cases), 60)
        ids = [c["id"] for c in cases]
        self.assertEqual(len(ids), len(set(ids)))

    def test_ood_dataset_calibration_ground_truth(self):
        cal_b2 = grounding_gate.load_calib("B2", "ideal")
        cal_b3 = grounding_gate.load_calib("B3", "ideal")
        ood = e4_ood_dataset.get_ood_cases()
        self.assertEqual(len(ood), 36)
        for c in ood:
            if not c.get("gold_numbers"):
                continue
            gs = spec_eval.make_grounded_spec(c["gold_numbers"])
            r_b2 = diagnose.check_static_feasibility(gs, cal_b2, c["scenario"])
            r_b3 = diagnose.check_static_feasibility(gs, cal_b3, c["scenario"])
            b2_ok = (not r_b2["single_dim_infeasible"]) and (r_b2["joint_hits"] > 0) and (not r_b2.get("fragile_feasibility"))
            b3_ok = (not r_b3["single_dim_infeasible"]) and (r_b3["joint_hits"] > 0) and (not r_b3.get("fragile_feasibility"))
            if c["bucket"] == "ood_double_neg_unit":
                self.assertTrue(b2_ok, f"OOD {c['id']} should be feasible in B2: {r_b2}")
                self.assertTrue(b3_ok, f"OOD {c['id']} should be feasible in B3: {r_b3}")
            elif c["bucket"] == "ood_cross_env":
                self.assertTrue(b2_ok, f"OOD {c['id']} should be feasible in B2: {r_b2}")
                self.assertFalse(b3_ok, f"OOD {c['id']} should be INFEASIBLE in B3: {r_b3}")

    def test_num_and_cross_env_verified_by_calibration(self):
        cal_b2 = grounding_gate.load_calib("B2", "ideal")
        cal_b3 = grounding_gate.load_calib("B3", "ideal")
        for c in e4_dataset.get_e4_cases():
            if not c["gold_numbers"]:
                continue
            gs = spec_eval.make_grounded_spec(c["gold_numbers"])
            r_b2 = diagnose.check_static_feasibility(gs, cal_b2, c["scenario"])
            r_b3 = diagnose.check_static_feasibility(gs, cal_b3, c["scenario"])
            b2_ok = (not r_b2["single_dim_infeasible"]) and (r_b2["joint_hits"] > 0) and (not r_b2.get("fragile_feasibility"))
            b3_ok = (not r_b3["single_dim_infeasible"]) and (r_b3["joint_hits"] > 0) and (not r_b3.get("fragile_feasibility"))
            if c["bucket"] == "clear_num_unit":
                self.assertTrue(b2_ok, f"{c['id']} should be feasible in B2: {r_b2}")
                self.assertTrue(b3_ok, f"{c['id']} should be feasible in B3: {r_b3}")
            elif c["bucket"] == "cross_env_b2_b3":
                self.assertTrue(b2_ok, f"{c['id']} should be feasible in B2: {r_b2}")
                self.assertFalse(b3_ok, f"{c['id']} should be INFEASIBLE in B3: {r_b3}")


if __name__ == "__main__":
    unittest.main()
