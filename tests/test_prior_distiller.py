# -*- coding: utf-8 -*-
"""Unit tests for the offline physics prior distiller (Day 2)."""

import json
import math
import os
import unittest

from downstream import strategies
from downstream.prior_distiller import (
    PARAM_SEMANTICS,
    _spearman_rho_and_p,
    _two_prop_p,
    _wilson_ci,
    distill_scenario_prior,
    distill_strategy_profile,
    format_profile_cards,
)


def _synthetic_sector_lock_calib():
    """Synthetic archive where larger goal_r is safer and clears collisions.

    With 3 seeds, low goal_r tertile: 0/6 safe, mid: 0/6 safe,
    high: 6/6 safe.  Larger goal_r also correlates strongly and
    significantly with shorter capture time, larger min_pair_dist and
    fewer collision steps on captured samples.
    """
    n_per = 6
    seeds = [0, 1, 2]
    defaults = strategies.get_strategy("sector_lock").default()
    goal_rs = [3.5, 4.8, 8.0, 9.8, 12.5, 14.5]
    rows = []
    for idx, goal_r in enumerate(goal_rs):
        params = dict(defaults)
        params["goal_r"] = float(goal_r)
        if idx < 2:
            collision_steps = 20.0
        elif idx < 4:
            collision_steps = 4.0
        else:
            collision_steps = 0.0
        for seed in seeds:
            rows.append({
                "strategy": "sector_lock",
                "param_idx": int(idx),
                "seed": int(seed),
                "capture_time": 100.0 - 3.0 * float(goal_r),
                "min_pair_dist": 0.5 * float(goal_r),
                "sector_gap": 200.0,
                "collision_steps": collision_steps,
                "path_length": 120.0,
                "thrust_peak": 10.0,
                "turn_time": 2.0,
                "params": dict(params),
            })
    return {
        "fidelity": "B2",
        "executor": "otter",
        "n_samples_per_strategy": n_per,
        "seeds": seeds,
        "strategies": ["sector_lock"],
        "scenarios": ["straight"],
        "by_scenario": {
            "straight": {
                "capture_rate": 1.0,
                "quantiles": {},
                "by_strategy": {
                    "sector_lock": {
                        "capture_rate": 1.0,
                        "quantiles": {},
                    },
                },
                "feasible_samples": rows,
                "n_samples": len(rows),
            },
        },
    }


def _synthetic_tiny_calib():
    """Tiny archive: 3 captured samples with exactly 1 safe sample total."""
    n_per = 3
    seeds = [0]
    defaults = strategies.get_strategy("sector_lock").default()
    goal_rs = [3.5, 8.0, 14.5]
    collisions = [0.0, 4.0, 4.0]
    rows = []
    for idx, goal_r in enumerate(goal_rs):
        params = dict(defaults)
        params["goal_r"] = float(goal_r)
        rows.append({
            "strategy": "sector_lock",
            "param_idx": int(idx),
            "seed": 0,
            "capture_time": 100.0 - 3.0 * float(goal_r),
            "min_pair_dist": 0.5 * float(goal_r),
            "sector_gap": 200.0,
            "collision_steps": collisions[idx],
            "path_length": 120.0,
            "thrust_peak": 10.0,
            "turn_time": 2.0,
            "params": params,
        })
    return {
        "fidelity": "B2",
        "executor": "otter",
        "n_samples_per_strategy": n_per,
        "seeds": seeds,
        "strategies": ["sector_lock"],
        "scenarios": ["strait_blockade"],
        "by_scenario": {
            "strait_blockade": {
                "capture_rate": 1.0,
                "quantiles": {},
                "by_strategy": {
                    "sector_lock": {
                        "capture_rate": 1.0,
                        "quantiles": {},
                    },
                },
                "feasible_samples": rows,
                "n_samples": len(rows),
            },
        },
    }


def _synthetic_unseparated_calib():
    """All tertiles share exactly the same safe rate 2/4 = 0.5."""
    n_per = 6
    seeds = [0, 1]
    defaults = strategies.get_strategy("sector_lock").default()
    goal_rs = [3.5, 4.8, 8.0, 9.8, 12.5, 14.5]
    rows = []
    for idx, goal_r in enumerate(goal_rs):
        params = dict(defaults)
        params["goal_r"] = float(goal_r)
        collision_steps = 0.0 if idx % 2 == 0 else 4.0
        for seed in seeds:
            rows.append({
                "strategy": "sector_lock",
                "param_idx": int(idx),
                "seed": int(seed),
                "capture_time": 100.0 - 3.0 * float(goal_r),
                "min_pair_dist": 0.5 * float(goal_r),
                "sector_gap": 200.0,
                "collision_steps": collision_steps,
                "path_length": 120.0,
                "thrust_peak": 10.0,
                "turn_time": 2.0,
                "params": dict(params),
            })
    return {
        "fidelity": "B2",
        "executor": "otter",
        "n_samples_per_strategy": n_per,
        "seeds": seeds,
        "strategies": ["sector_lock"],
        "scenarios": ["strait_blockade"],
        "by_scenario": {
            "strait_blockade": {
                "capture_rate": 1.0,
                "quantiles": {},
                "by_strategy": {
                    "sector_lock": {
                        "capture_rate": 1.0,
                        "quantiles": {},
                    },
                },
                "feasible_samples": rows,
                "n_samples": len(rows),
            },
        },
    }


class TestPriorDistiller(unittest.TestCase):
    def test_spearman_rho_and_p_numeric(self):
        rho, p, n = _spearman_rho_and_p([1, 2, 3, 4, 5], [1, 2, 3, 4, 5])
        self.assertEqual(n, 5)
        self.assertAlmostEqual(rho, 1.0, places=9)
        self.assertEqual(p, 0.0)

        rho, p, n = _spearman_rho_and_p([1, 2, 3, 4, 5], [5, 4, 3, 2, 1])
        self.assertEqual(n, 5)
        self.assertAlmostEqual(rho, -1.0, places=9)
        self.assertEqual(p, 0.0)

        self.assertEqual(
            _spearman_rho_and_p([1, 2, 3], [1, 2, 3]),
            (None, None, 3),
        )
        self.assertEqual(
            _spearman_rho_and_p([1, 1, 1, 1], [1, 2, 3, 4]),
            (None, None, 4),
        )

        # Non-perfect tie-aware Spearman: rho = 0.9 with n = 5, df = 3.
        rho, p, n = _spearman_rho_and_p(
            [1, 2, 3, 4, 5], [1, 2, 3, 5, 4])
        self.assertEqual(n, 5)
        self.assertAlmostEqual(rho, 0.9, places=9)
        t_stat = abs(rho) * math.sqrt((n - 2) / (1.0 - rho * rho))
        try:
            from scipy import stats as _stats
            expected_p = float(_stats.t.sf(t_stat, df=n - 2) * 2.0)
        except Exception:
            expected_p = math.erfc(t_stat / math.sqrt(2.0))
        self.assertAlmostEqual(p, expected_p, places=10)
        self.assertGreater(p, 0.0)
        self.assertLess(p, 0.05)

        # Non-finite pairs are dropped before counting n.
        rho, p, n = _spearman_rho_and_p(
            [1, 2, 3, 4, float("nan")], [1, 2, 3, 4, 5])
        self.assertEqual(n, 4)
        self.assertAlmostEqual(rho, 1.0, places=9)
        self.assertEqual(p, 0.0)

    def test_wilson_ci_numeric(self):
        self.assertEqual(_wilson_ci(0, 0), (0.0, 0.0))
        self.assertEqual(_wilson_ci(0, -3), (0.0, 0.0))

        lo, hi = _wilson_ci(3, 10)
        self.assertAlmostEqual(lo, 0.10779, places=4)
        self.assertAlmostEqual(hi, 0.60322, places=4)
        self.assertLess(lo, 0.3)
        self.assertGreater(hi, 0.3)

        lo0, hi0 = _wilson_ci(0, 6)
        self.assertAlmostEqual(lo0, 0.0, places=12)
        self.assertAlmostEqual(hi0, 0.39034, places=3)

        lo6, hi6 = _wilson_ci(6, 6)
        self.assertAlmostEqual(lo6, 0.60966, places=3)
        self.assertAlmostEqual(hi6, 1.0, places=12)

        lo95, hi95 = _wilson_ci(5, 10)
        lo90, hi90 = _wilson_ci(5, 10, z=1.6448536269514722)
        self.assertLess(lo95, lo90)
        self.assertGreater(hi95, hi90)

    def test_two_prop_p_numeric(self):
        p = _two_prop_p(6, 6, 0, 6)
        self.assertGreaterEqual(p, 0.0)
        self.assertLess(p, 0.05)
        z_stat = (1.0 - 0.0) / math.sqrt(
            0.5 * 0.5 * (1.0 / 6.0 + 1.0 / 6.0))
        try:
            from scipy import stats as _stats
            expected_p = float(_stats.norm.sf(abs(z_stat)) * 2.0)
        except Exception:
            expected_p = math.erfc(abs(z_stat) / math.sqrt(2.0))
        self.assertAlmostEqual(p, expected_p, places=10)

        self.assertEqual(_two_prop_p(0, 6, 0, 6), 1.0)
        self.assertEqual(_two_prop_p(0, 0, 0, 6), 1.0)
        self.assertEqual(_two_prop_p(1, 1, 0, 1), 1.0)
        self.assertEqual(_two_prop_p(3, 10, 3, 10), 1.0)

    def test_all_strategy_params_have_semantics(self):
        for strategy_name in strategies.STRATEGY_NAMES:
            spec = strategies.get_strategy(strategy_name)
            self.assertIn(strategy_name, PARAM_SEMANTICS)
            for param_name in spec.names:
                semantics = PARAM_SEMANTICS[strategy_name].get(param_name)
                self.assertIsInstance(
                    semantics, dict,
                    "missing semantics for {}.{}".format(
                        strategy_name, param_name))
                for key in ("label", "unit", "physics_hint"):
                    value = semantics.get(key)
                    self.assertIsInstance(
                        value, str,
                        "{}.{}.{} must be a string".format(
                            strategy_name, param_name, key))
                    self.assertTrue(
                        value.strip(),
                        "{}.{}.{} must be non-empty".format(
                            strategy_name, param_name, key))

    def test_distill_synthetic_monotonic_and_tertiles(self):
        calib = _synthetic_sector_lock_calib()
        profile = distill_strategy_profile(
            calib, "straight", "sector_lock")

        self.assertEqual(profile["n_total"], 18)
        self.assertEqual(profile["n_captured"], 18)
        self.assertEqual(profile["n_safe"], 6)
        self.assertAlmostEqual(profile["safe_rate"], 6.0 / 18.0, places=6)
        self.assertEqual(profile["basin_risk"], "moderate")

        by_name = {
            item["name"]: item for item in profile["param_profiles"]
        }
        goal_r = by_name["goal_r"]
        counts = goal_r["tertile_safe_counts"]
        self.assertEqual(tuple(counts["low"]), (0, 6))
        self.assertEqual(tuple(counts["mid"]), (0, 6))
        self.assertEqual(tuple(counts["high"]), (6, 6))
        rates = goal_r["tertile_safe_rates"]
        self.assertAlmostEqual(rates["low"], 0.0, places=6)
        self.assertAlmostEqual(rates["mid"], 0.0, places=6)
        self.assertAlmostEqual(rates["high"], 1.0, places=6)
        wilson = goal_r["tertile_wilson_ci"]
        self.assertGreater(wilson["high"][0], wilson["low"][1])
        self.assertEqual(goal_r["safest_bin"], "high")
        self.assertEqual(
            goal_r["safest_bin_reason"], "statistically_separated")

        trends = goal_r["monotonic_trends"]
        for metric in ("capture_time", "min_pair_dist", "collision_steps"):
            item = trends[metric]
            self.assertEqual(item["n"], 18)
            self.assertLess(item["p"], 0.05)
            self.assertGreaterEqual(abs(item["rho"]), 0.30)
            self.assertTrue(item["significant"])
            self.assertIsInstance(item["label"], str)
        self.assertGreater(trends["min_pair_dist"]["rho"], 0.0)
        self.assertAlmostEqual(
            trends["min_pair_dist"]["rho"], 1.0, places=6)
        self.assertEqual(
            trends["min_pair_dist"]["label"],
            "increasing -> larger min_pair_dist")
        self.assertLess(trends["collision_steps"]["rho"], 0.0)
        self.assertEqual(
            trends["collision_steps"]["label"],
            "increasing -> lower collision risk")
        self.assertLess(trends["capture_time"]["rho"], 0.0)
        self.assertEqual(
            trends["capture_time"]["label"],
            "increasing -> faster capture")

    def test_distill_tiny_sample_blocks_false_trend_and_safest_bin(self):
        calib = _synthetic_tiny_calib()
        profile = distill_strategy_profile(
            calib, "strait_blockade", "sector_lock")

        self.assertEqual(profile["n_total"], 3)
        self.assertEqual(profile["n_safe"], 1)
        by_name = {
            item["name"]: item for item in profile["param_profiles"]
        }
        goal_r = by_name["goal_r"]
        counts = goal_r["tertile_safe_counts"]
        self.assertEqual(tuple(counts["low"]), (1, 1))
        self.assertEqual(tuple(counts["mid"]), (0, 1))
        self.assertEqual(tuple(counts["high"]), (0, 1))
        self.assertEqual(goal_r["safest_bin"], "unknown")
        self.assertEqual(
            goal_r["safest_bin_reason"], "insufficient_safe_samples")

        for metric in ("capture_time", "min_pair_dist", "collision_steps"):
            item = goal_r["monotonic_trends"][metric]
            self.assertEqual(item["n"], 3)
            self.assertIsNone(item["rho"])
            self.assertIsNone(item["p"])
            self.assertFalse(item["significant"])
            self.assertIsNone(item["label"])

        card = format_profile_cards(calib, "strait_blockade")
        self.assertIn(
            "recommended_safe_interval: unknown "
            "(not statistically separated; rely on physics_hint)", card)
        self.assertIn(
            "no statistically significant trend (p >= 0.05)", card)
        self.assertNotIn("(p<0.05)", card)
        self.assertNotIn("increasing ->", card)

    def test_distill_unseparated_tertiles_stay_unknown(self):
        calib = _synthetic_unseparated_calib()
        profile = distill_strategy_profile(
            calib, "strait_blockade", "sector_lock")
        by_name = {
            item["name"]: item for item in profile["param_profiles"]
        }
        goal_r = by_name["goal_r"]
        counts = goal_r["tertile_safe_counts"]
        self.assertEqual(tuple(counts["low"]), (2, 4))
        self.assertEqual(tuple(counts["mid"]), (2, 4))
        self.assertEqual(tuple(counts["high"]), (2, 4))
        self.assertEqual(goal_r["safest_bin"], "unknown")
        self.assertEqual(
            goal_r["safest_bin_reason"], "not_statistically_separated")

    def test_format_profile_cards_zero_raw_table(self):
        calib = _synthetic_sector_lock_calib()
        card = format_profile_cards(calib, "straight")
        self.assertTrue(card.strip())
        self.assertIn("sector_lock", card)
        self.assertIn("goal_r", card)
        self.assertIn("target encirclement ring radius (m)", card)
        self.assertIn("low", card)
        self.assertIn("mid", card)
        self.assertIn("high", card)
        self.assertIn("basin_risk", card)
        self.assertIn("recommended_safe_interval", card)
        self.assertIn("(p<0.05)", card)
        self.assertNotIn("(m) (m)", card)
        self.assertNotIn("(deg) (deg)", card)
        self.assertNotIn("(s) (s)", card)
        self.assertNotIn("params=", card)
        self.assertNotIn("param_idx", card)
        self.assertNotIn("{'goal_r'", card)
        self.assertNotIn('"goal_r":', card)

    def test_distill_real_otter_archives(self):
        root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
        for filename in ("calib_B2_otter.json", "calib_B3_otter.json"):
            path = os.path.join(root, "data", filename)
            with open(path, "r", encoding="utf-8") as fh:
                calib = json.load(fh)
            for scenario in ("straight", "greedy", "cross"):
                self.assertIn(scenario, calib.get("by_scenario") or {})
                prior = distill_scenario_prior(calib, scenario)
                self.assertEqual(prior["scenario"], scenario)
                self.assertEqual(prior["fidelity"], calib.get("fidelity"))
                self.assertEqual(prior["executor"], calib.get("executor"))
                profiles = prior["profiles"]
                self.assertEqual(
                    set(profiles.keys()), set(strategies.STRATEGY_NAMES))
                self.assertEqual(
                    set(prior["recommended_order"]), set(profiles.keys()))
                for name in strategies.STRATEGY_NAMES:
                    profile = profiles[name]
                    spec = strategies.get_strategy(name)
                    self.assertGreater(profile["n_total"], 0)
                    self.assertEqual(
                        len(profile["param_profiles"]), spec.dim)
                card = format_profile_cards(calib, scenario)
                self.assertTrue(card.strip())
                self.assertIn("low / mid / high", card)
                self.assertNotIn("(s) (s)", card)
                self.assertNotIn("(m) (m)", card)
                self.assertNotIn("(deg) (deg)", card)
                self.assertNotIn("params=", card)
                self.assertNotIn("param_idx", card)


if __name__ == "__main__":
    unittest.main()
