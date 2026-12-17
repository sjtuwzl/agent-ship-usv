# -*- coding: utf-8 -*-
"""Stage-3 OTTER rigor utilities and arm/metadata invariants."""
import math
import unittest

from benchmarks import e4_dataset, run_stage3_otter


class TestValidateSeedSplits(unittest.TestCase):
    def test_disjoint_splits_pass(self):
        result = run_stage3_otter.validate_seed_splits(
            (0, 1), (2, 3), (100, 101, 102, 103, 104))
        self.assertTrue(result)

    def test_overlap_calib_vs_search_raises(self):
        with self.assertRaises(ValueError):
            run_stage3_otter.validate_seed_splits(
                (0, 1), (1, 2), (100, 101, 102, 103, 104))

    def test_overlap_calib_vs_holdout_raises(self):
        with self.assertRaises(ValueError):
            run_stage3_otter.validate_seed_splits(
                (0, 1), (2, 3), (1, 101, 102, 103, 104))

    def test_overlap_search_vs_holdout_raises(self):
        with self.assertRaises(ValueError):
            run_stage3_otter.validate_seed_splits(
                (0, 1), (2, 3), (100, 101, 102, 103, 2))

    def test_allow_overlap_bypasses_check(self):
        result = run_stage3_otter.validate_seed_splits(
            (0, 1), (1, 2), (2, 3), allow_overlap=True)
        self.assertTrue(result)


class TestWilsonCI(unittest.TestCase):
    def test_wilson_ci_cases_are_valid(self):
        for k, n in ((0, 10), (10, 10), (5, 10)):
            with self.subTest(k=k, n=n):
                lo, hi = run_stage3_otter.wilson_ci(k, n)
                self.assertIsInstance(lo, float)
                self.assertIsInstance(hi, float)
                self.assertTrue(0.0 <= lo <= 100.0, (lo, hi))
                self.assertTrue(0.0 <= hi <= 100.0, (lo, hi))
                self.assertLessEqual(lo, hi)


class TestMcNemarExactP(unittest.TestCase):
    def test_identical_lists_return_one(self):
        flags = [True, False, True, False, True]
        p_value = run_stage3_otter.mcnemar_exact_p(flags, list(flags))
        self.assertAlmostEqual(p_value, 1.0, places=12)

    def test_strongly_discordant_is_significant(self):
        a_flags = [True] * 10
        b_flags = [False] * 10
        p_value = run_stage3_otter.mcnemar_exact_p(a_flags, b_flags)
        self.assertLess(p_value, 0.01)


class TestPairedBootstrapCI(unittest.TestCase):
    def test_paired_bootstrap_ci_is_finite_and_ordered(self):
        a_vals = [1.0, 2.5, 3.0, 4.2, 5.5, 6.0, 7.3, 8.1]
        b_vals = [0.5, 1.5, 2.0, 3.2, 4.0, 5.5, 6.0, 7.0]
        mean_diff, lo, hi = run_stage3_otter.paired_bootstrap_ci(a_vals, b_vals)
        for value in (mean_diff, lo, hi):
            self.assertTrue(math.isfinite(value), value)
        self.assertLessEqual(lo, mean_diff)
        self.assertLessEqual(mean_diff, hi)


class TestArmAndRigorMetadata(unittest.TestCase):
    def test_arm_order_contains_new_arms(self):
        self.assertIn("apf_bo", run_stage3_otter.ARM_ORDER)
        self.assertIn("single_agent_e2e", run_stage3_otter.ARM_ORDER)

    def test_arm_budget_group_covers_all_arms(self):
        allowed = {"cold_start", "offline_calib_warmstart"}
        for arm in run_stage3_otter.ARM_ORDER:
            with self.subTest(arm=arm):
                self.assertIn(arm, run_stage3_otter.ARM_BUDGET_GROUP)
                self.assertIn(run_stage3_otter.ARM_BUDGET_GROUP[arm], allowed)

    def test_rigor18_ids_are_eighteen_unique_e4_cases(self):
        rigor_ids = run_stage3_otter.RIGOR18_IDS
        self.assertEqual(len(rigor_ids), 18)
        self.assertEqual(len(set(rigor_ids)), 18)
        e4_ids = {str(case.get("id")) for case in e4_dataset.E4_CASES}
        for case_id in rigor_ids:
            with self.subTest(case_id=case_id):
                self.assertIn(case_id, e4_ids)


if __name__ == "__main__":
    unittest.main()
