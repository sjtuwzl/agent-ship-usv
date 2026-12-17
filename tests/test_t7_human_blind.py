# -*- coding: utf-8 -*-
"""T7-HumanBlind 评测脚本基础函数的单元测试。"""

import csv
import json
import math
import os
import tempfile
import unittest

from benchmarks import run_t7_human_blind as t7


class TestT7HumanBlind(unittest.TestCase):
    CSV_FIELDS = [
        "id",
        "author",
        "scenario",
        "gold_label",
        "text",
        "gold_label_2",
    ]

    def test_load_human_cases_csv(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "human_blind.csv")
            with open(path, "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle, fieldnames=self.CSV_FIELDS
                )
                writer.writeheader()
                writer.writerow({
                    "id": "h_01",
                    "author": "同学A",
                    "scenario": "straight",
                    "gold_label": "clear",
                    "text": "三艘艇抓紧围住，安全距离留够。",
                    "gold_label_2": "clear",
                })
                writer.writerow({
                    "id": "h_02",
                    "author": "同学A",
                    "scenario": "greedy",
                    "gold_label": "ambiguous",
                    "text": "就照上次那套方案把它困住。",
                    "gold_label_2": "clear",
                })

            cases = t7.load_human_cases(path)
            self.assertEqual(len(cases), 2)
            self.assertEqual(cases[0]["id"], "h_01")
            self.assertEqual(cases[0]["author"], "同学A")
            self.assertEqual(cases[0]["scenario"], "straight")
            self.assertEqual(cases[0]["gold_label"], "clear")
            self.assertEqual(
                cases[0]["text"], "三艘艇抓紧围住，安全距离留够。"
            )
            self.assertEqual(cases[0]["gold_label_2"], "clear")
            self.assertEqual(cases[1]["gold_label_2"], "clear")

    def test_load_human_cases_csv_without_second_annotator(self):
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "human_blind.csv")
            with open(path, "w", encoding="utf-8-sig", newline="") as handle:
                writer = csv.DictWriter(
                    handle,
                    fieldnames=[
                        "id",
                        "author",
                        "scenario",
                        "gold_label",
                        "text",
                    ],
                )
                writer.writeheader()
                writer.writerow({
                    "id": "h_03",
                    "author": "同学B",
                    "scenario": "cross",
                    "gold_label": "infeasible",
                    "text": "目标横穿，八秒内必须合围。",
                })

            cases = t7.load_human_cases(path)
            self.assertEqual(len(cases), 1)
            self.assertEqual(cases[0]["id"], "h_03")
            self.assertNotIn("gold_label_2", cases[0])

    def test_load_human_cases_json(self):
        payload = [
            {
                "id": "h_04",
                "author": "同学C",
                "scenario": "straight",
                "gold_label": "unmeasurable",
                "text": "水下噪音别超过七十分贝。",
                "gold_label_2": "unmeasurable",
            },
            {
                "id": "h_05",
                "author": "同学C",
                "scenario": "greedy",
                "gold_label": "clear",
                "text": "尽量省油，同时别撞船。",
                "gold_label_2": "ambiguous",
            },
        ]
        with tempfile.TemporaryDirectory() as temp_dir:
            path = os.path.join(temp_dir, "human_blind.json")
            with open(path, "w", encoding="utf-8") as handle:
                json.dump(payload, handle, ensure_ascii=False)

            cases = t7.load_human_cases(path)
            self.assertEqual(len(cases), 2)
            self.assertEqual(cases[0]["id"], "h_04")
            self.assertEqual(cases[0]["gold_label"], "unmeasurable")
            self.assertEqual(cases[0]["gold_label_2"], "unmeasurable")
            self.assertEqual(cases[1]["gold_label_2"], "ambiguous")

    def test_cohens_kappa_perfect_agreement(self):
        labels = ["clear", "ambiguous", "infeasible", "unmeasurable"]
        self.assertEqual(t7.cohens_kappa(labels, list(labels)), 1.0)
        self.assertEqual(
            t7.cohens_kappa(["clear", "clear", "clear"], ["clear", "clear", "clear"]),
            1.0,
        )

    def test_cohens_kappa_partial_agreement(self):
        labels_a = ["clear", "clear", "ambiguous", "unmeasurable"]
        labels_b = ["clear", "ambiguous", "ambiguous", "unmeasurable"]
        kappa = t7.cohens_kappa(labels_a, labels_b)
        self.assertTrue(math.isfinite(kappa))
        self.assertGreaterEqual(kappa, -1.0)
        self.assertLessEqual(kappa, 1.0)
        self.assertAlmostEqual(kappa, 7.0 / 11.0, places=9)

    def test_wilson_ci(self):
        lower, upper = t7.wilson_ci(8, 10)
        self.assertGreaterEqual(lower, 0.0)
        self.assertLessEqual(lower, 80.0)
        self.assertGreaterEqual(upper, 80.0)
        self.assertLessEqual(upper, 100.0)
        self.assertLess(lower, upper)

        all_zero = t7.wilson_ci(0, 10)
        self.assertEqual(all_zero[0], 0.0)
        self.assertGreater(all_zero[1], 0.0)

        all_correct = t7.wilson_ci(10, 10)
        self.assertLess(all_correct[0], 100.0)
        self.assertAlmostEqual(all_correct[1], 100.0, places=9)

        self.assertEqual(t7.wilson_ci(0, 0), (0.0, 0.0))


if __name__ == "__main__":
    unittest.main()
