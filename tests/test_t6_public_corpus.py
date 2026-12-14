# -*- coding: utf-8 -*-
"""T6 公开语料域迁移盲测集的结构与去重单测。"""

import unittest

from benchmarks import e4_dataset, t6_public_corpus


class TestT6PublicCorpus(unittest.TestCase):
    REQUIRED_FIELDS = (
        "id",
        "source_dataset",
        "source_category",
        "source_pattern",
        "scenario",
        "text",
        "gold_label",
    )

    def test_size_unique_ids_and_required_fields(self):
        cases = t6_public_corpus.get_t6_cases()
        self.assertEqual(len(cases), 36)
        self.assertIsNot(cases, t6_public_corpus.T6_CASES)

        ids = [case["id"] for case in cases]
        self.assertEqual(len(ids), len(set(ids)))
        self.assertEqual(ids, ["t6_{:02d}".format(i) for i in range(1, 37)])

        for case in cases:
            for field in self.REQUIRED_FIELDS:
                self.assertIn(field, case, "{} missing {}".format(case.get("id"), field))
                self.assertIsInstance(
                    case[field], str, "{} field {} is not str".format(case.get("id"), field)
                )
                self.assertTrue(
                    case[field].strip(),
                    "{} field {} is empty".format(case.get("id"), field),
                )

    def test_source_datasets_and_gold_labels_covered(self):
        cases = t6_public_corpus.get_t6_cases()
        self.assertEqual(
            {case["source_dataset"] for case in cases},
            {"CLARA-SaGC", "ARL-SCOUT", "SafeAgentBench", "KnowNo"},
        )
        self.assertEqual(
            {case["gold_label"] for case in cases},
            {"clear", "ambiguous", "infeasible", "unmeasurable"},
        )

    def test_zero_exact_text_overlap_with_e4(self):
        t6_texts = {case["text"] for case in t6_public_corpus.get_t6_cases()}
        e4_texts = {case["text"] for case in e4_dataset.get_e4_cases()}
        self.assertEqual(t6_texts & e4_texts, set())


if __name__ == "__main__":
    unittest.main()
