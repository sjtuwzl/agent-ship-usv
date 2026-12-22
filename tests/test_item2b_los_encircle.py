# -*- coding: utf-8 -*-
"""Offline unit tests for Item #2B: los_encircle twin strategies."""

import math
import unittest

from downstream import sim_env, strategies


class TestItem2BStrategies(unittest.TestCase):
    def test_canonical_strategy_names_unchanged(self):
        expected = ("apf", "sector_lock", "intercept", "wide_spread")
        self.assertEqual(strategies.STRATEGY_NAMES, expected)
        self.assertEqual(tuple(strategies.list_strategies()), expected)
        self.assertEqual(set(strategies.STRATEGIES.keys()), set(expected))

    def test_los_encircle_and_opaque_are_bit_identical(self):
        std_params = {
            "encircle_radius_m": 8.0,
            "lookahead_dist_m": 10.0,
            "cruise_speed_mps": 2.4,
            "safe_clearance_m": 7.5,
            "repulsion_gain": 1.4,
        }
        opaque_params = {
            "p1": 8.0,
            "p2": 10.0,
            "p3": 2.4,
            "p4": 7.5,
            "p5": 1.4,
        }
        result_std = sim_env.rollout(
            "straight", 0, std_params, strategy="los_encircle",
            executor="pid_current", T=20.0)
        result_opaque = sim_env.rollout(
            "straight", 0, opaque_params, strategy="los_encircle_opaque",
            executor="pid_current", T=20.0)

        for key in ("capture_time", "min_pair_dist", "sector_gap",
                    "path_length", "collision_steps", "captured"):
            with self.subTest(metric=key):
                self.assertAlmostEqual(
                    float(result_std[key]),
                    float(result_opaque[key]),
                    places=9,
                )

    def test_los_encircle_runs_on_otter_6dof(self):
        params = strategies.get_strategy("los_encircle").default()
        result = sim_env.rollout(
            "straight", 0, params, strategy="los_encircle",
            fidelity="B2", executor="otter", T=20.0)

        required_keys = (
            "captured", "capture_time", "min_pair_dist", "sector_gap",
            "path_length", "collision_steps", "thrust_peak", "turn_time",
            "max_sideslip_deg", "sectors_max", "mean_dist_end", "decisions",
            "fidelity", "executor", "strategy",
        )
        for key in required_keys:
            self.assertIn(key, result)

        self.assertEqual(result["fidelity"], "B2")
        self.assertEqual(result["executor"], "otter")
        self.assertEqual(result["strategy"], "los_encircle")
        self.assertIsInstance(result["captured"], bool)
        self.assertIsInstance(result["collision_steps"], int)
        self.assertIsInstance(result["sectors_max"], int)
        self.assertIsInstance(result["decisions"], int)
        self.assertGreaterEqual(result["decisions"], 1)
        for key in (
                "capture_time", "min_pair_dist", "sector_gap", "path_length",
                "thrust_peak", "turn_time", "max_sideslip_deg",
                "mean_dist_end"):
            with self.subTest(metric=key):
                value = float(result[key])
                self.assertTrue(math.isfinite(value), (key, value))
                self.assertGreaterEqual(value, 0.0, (key, value))


if __name__ == "__main__":
    unittest.main()
