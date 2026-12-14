# -*- coding: utf-8 -*-
"""Unit tests for BO warm starts and LLAMBO-style strategy selection."""

import json
import unittest
from unittest import mock

import numpy as np

from downstream import llambo_warmstart, solver, strategies


class _DummyClient(object):
    """Minimal LLM client double that records prompts and returns one payload."""

    def __init__(self, payload):
        self.payload = payload
        self.calls = []

    def ask_json(self, sys_msg, user_msg, tag=""):
        self.calls.append({
            "sys_msg": sys_msg,
            "user_msg": user_msg,
            "tag": tag,
        })
        return self.payload


def _synthetic_calib(n_per=4, scenarios=("straight", "cross"),
                     strategy_names=None):
    """Minimal calibration archive with the metadata needed for LHS replay."""
    names = list(strategy_names or strategies.STRATEGY_NAMES)
    return {
        "fidelity": "B2",
        "executor": "otter",
        "n_samples_per_strategy": int(n_per),
        "scenarios": list(scenarios),
        "strategies": names,
        "by_scenario": {},
    }


def _expected_sample_params(calib, scenario, strategy_name, param_idx):
    """Independent replay of the calibrate.py deterministic LHS formula."""
    st = strategies.get_strategy(strategy_name)
    si = list(calib["scenarios"]).index(scenario)
    gi = list(calib["strategies"]).index(strategy_name)
    rng = np.random.default_rng(0x5EED + 1009 * si + 97 * gi)
    pts = solver.lhs(int(calib["n_samples_per_strategy"]), st.dim, rng)
    u = pts[int(param_idx)]
    return st.clip({
        name: float(st.params[name][0] +
                    float(u[i]) * (st.params[name][1] - st.params[name][0]))
        for i, name in enumerate(st.names)
    })


def _fake_rollout(scenario, seed, params, strategy="sector_lock",
                  fidelity="B2", executor="ideal", ctrl_params=None,
                  **kwargs):
    """Fast deterministic surrogate replacing ``sim_env.rollout`` in tests."""
    st = strategies.get_strategy(strategy)
    params = params if isinstance(params, dict) else {}
    loss = 0.0
    for name in st.names:
        lo, hi = st.params[name]
        span = max(float(hi) - float(lo), 1e-12)
        try:
            value = float(params.get(name, lo))
        except (TypeError, ValueError):
            value = float(lo)
        loss += ((value - lo) / span - 0.35) ** 2
    return {
        "captured": True,
        "capture_time": 40.0 + 20.0 * loss,
        "min_pair_dist": 5.0 - 2.0 * loss,
        "sector_gap": 30.0 + 10.0 * loss,
        "path_length": 120.0,
        "collision_steps": 0,
        "thrust_peak": 8.0,
        "turn_time": 4.0,
        "strategy": str(strategy),
        "fidelity": str(fidelity),
        "executor": str(executor),
    }


class TestBOSearcherWarmStart(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.strategy = strategies.get_strategy("sector_lock")
        cls.init_points = [
            {
                "goal_r": 4.5,
                "mix": 0.5,
                "phase": 10.0,
                "speed_far": 0.90,
                "speed_min": 0.30,
                "damp_r": 12.0,
            },
            {
                "goal_r": 12.0,
                "mix": 1.2,
                "phase": 100.0,
                "speed_far": 0.60,
                "speed_min": 0.70,
                "damp_r": 25.0,
            },
        ]

    def _assert_valid_params(self, params):
        self.assertIsInstance(params, dict)
        self.assertEqual(set(params.keys()), set(self.strategy.names))
        for name in self.strategy.names:
            lo, hi = self.strategy.params[name]
            self.assertGreaterEqual(params[name], lo - 1e-12)
            self.assertLessEqual(params[name], hi + 1e-12)

    def _assert_same_params(self, actual, expected):
        self.assertEqual(set(actual.keys()), set(expected.keys()))
        for name in self.strategy.names:
            self.assertAlmostEqual(actual[name], expected[name], places=12)

    def test_first_two_asks_use_clipped_init_points_and_fill_with_lhs(self):
        budget = 6
        searcher = solver.BOSearcher(
            self.strategy,
            budget=budget,
            seed=17,
            init_points=self.init_points,
        )

        clipped = [self.strategy.clip(p) for p in self.init_points]
        self.assertEqual(searcher.n_init, budget)

        first_two = [searcher.ask() for _ in range(2)]
        for actual, expected in zip(first_two, clipped):
            self._assert_same_params(actual, expected)

        # With budget == n_init, the remaining slots are the four LHS points.
        remaining = [searcher.ask() for _ in range(budget - 2)]
        self.assertEqual(len(remaining), 4)
        for params in remaining:
            self._assert_valid_params(params)

        # LHS design points are distinct.
        self.assertEqual(
            len({tuple(round(p[n], 10) for n in self.strategy.names)
                 for p in remaining}),
            len(remaining),
        )
        self.assertEqual(searcher.i, budget)

    def test_default_init_points_is_identical_to_explicit_none(self):
        implicit = solver.BOSearcher(self.strategy, budget=6, seed=23)
        explicit = solver.BOSearcher(
            self.strategy, budget=6, seed=23, init_points=None)

        self.assertEqual(implicit.n_init, 6)
        self.assertEqual(explicit.n_init, 6)
        for _ in range(6):
            self._assert_same_params(implicit.ask(), explicit.ask())

    def test_warm_observations_skip_init_design_and_ask_uses_gp_ei(self):
        observations = [
            (self.init_points[0], 12.0),
            (self.init_points[1], 30.0),
        ]
        searcher = solver.BOSearcher(
            self.strategy,
            budget=4,
            seed=5,
            warm_observations=observations,
        )

        self.assertEqual(len(searcher.X), 2)
        self.assertEqual(len(searcher.y), 2)
        self.assertEqual(searcher.n_init, 0)
        self.assertEqual(len(searcher.probe), 0)

        calls = {"predict": 0}

        def fake_predict(searcher_obj, X, y, Xs):
            calls["predict"] += 1
            return (np.zeros(Xs.shape[0], dtype=float),
                    np.ones(Xs.shape[0], dtype=float))

        with mock.patch.object(
                solver.BOSearcher, "_predict", fake_predict):
            params = searcher.ask()

        self.assertEqual(calls["predict"], 1)
        self._assert_valid_params(params)

    def test_fit_clips_lengthscales_inside_healthy_bounds_on_small_6d_data(self):
        strategy = strategies.get_strategy("sector_lock")
        self.assertEqual(strategy.dim, 6)
        searcher = solver.BOSearcher(strategy, budget=10, seed=3)

        rng = np.random.default_rng(123)
        X = rng.random((5, 6))
        y = rng.normal(size=5)

        searcher._fit(X, y)

        ls = np.asarray(searcher.ls, dtype=float)
        self.assertEqual(ls.shape, (6,))
        self.assertTrue(np.all(np.isfinite(ls)))
        self.assertTrue(np.all(ls >= 0.08 - 1e-12))
        self.assertTrue(np.all(ls <= 2.0 + 1e-12))
        self.assertLess(float(np.mean(ls)), 2.0)


class TestCalibSummary(unittest.TestCase):
    def test_format_calib_summary_minimal_mock(self):
        calib = {
            "fidelity": "B2",
            "executor": "otter",
            "by_scenario": {
                "cross": {
                    "by_strategy": {
                        "intercept": {
                            "capture_rate": 0.5,
                            "quantiles": {
                                "capture_time": {
                                    "p10": 10.0, "p50": 20.0, "p90": 30.0,
                                },
                                "min_pair_dist": {
                                    "p10": 2.0, "p50": 3.0, "p90": 4.0,
                                },
                                "sector_gap": {
                                    "p10": 120.0, "p50": 150.0, "p90": 180.0,
                                },
                            },
                        },
                    },
                },
            },
        }

        text = llambo_warmstart.format_calib_summary(calib, "cross")

        self.assertIn(
            "Calibration (scenario=cross | fidelity=B2 | executor=otter;", text)
        self.assertIn("intercept", text)
        self.assertIn("capture_rate=50.0%", text)
        self.assertIn(
            "capture_time[p10=10.000,p50=20.000,p90=30.000]", text)
        self.assertIn(
            "min_pair_dist[p10=2.000,p50=3.000,p90=4.000]", text)
        self.assertIn(
            "sector_gap[p10=120.000,p50=150.000,p90=180.000]", text)

    def test_format_calib_summary_missing_scenario_is_graceful(self):
        text = llambo_warmstart.format_calib_summary({}, "straight")
        self.assertIn("no calibration data available", text)


class TestSelectAndWarmstart(unittest.TestCase):
    def test_valid_json_uses_requested_strategy_and_clips_points(self):
        payload = json.dumps({
            "selected_strategy": "sector_lock",
            "rationale": "Stable geometry for a straight target.",
            "init_points": [
                {
                    "goal_r": 99.0,
                    "mix": -3.0,
                    "phase": 500.0,
                    "speed_far": 0.95,
                    "speed_min": 0.50,
                    "damp_r": 10.0,
                },
                {"goal_r": 3.0},
            ],
        })
        client = _DummyClient(payload)
        result = llambo_warmstart.select_and_warmstart(
            client,
            "目标直线逃跑，尽快围住并保持间距。",
            {
                "constraints": [{"metric": "min_pair_dist", "level": "high"}],
                "objectives": [{"metric": "capture_time", "level": "medium"}],
                "priority": ["min_pair_dist", "capture_time"],
            },
            "straight",
            calib=None,
            k_init=2,
            blind=False,
        )

        strategy = strategies.get_strategy("sector_lock")
        expected = [
            strategy.clip(point)
            for point in json.loads(payload)["init_points"]
        ]

        self.assertEqual(result["strategy"], "sector_lock")
        self.assertEqual(len(result["init_points"]), 2)
        for actual, want in zip(result["init_points"], expected):
            self.assertEqual(set(actual.keys()), set(strategy.names))
            for name in strategy.names:
                self.assertAlmostEqual(actual[name], want[name], places=12)

        self.assertTrue(result["raw_valid"])
        self.assertFalse(result["used_fallback"])
        self.assertEqual(len(client.calls), 1)
        self.assertEqual(client.calls[0]["tag"], "llambo_warmstart")

    def test_invalid_strategy_falls_back_to_highest_capture_rate(self):
        calib = {
            "fidelity": "B2",
            "executor": "otter",
            "by_scenario": {
                "greedy": {
                    "by_strategy": {
                        "apf": {"capture_rate": 0.50},
                        "sector_lock": {"capture_rate": 0.25},
                        "intercept": {"capture_rate": 0.125},
                        "wide_spread": {"capture_rate": 0.875},
                    },
                },
            },
        }
        payload = json.dumps({
            "selected_strategy": "not_a_known_strategy",
            "rationale": "ignore me",
            "init_points": [
                {
                    "r_wide": 999.0,
                    "r_tight": 0.5,
                    "align_tol": 30.0,
                    "speed_cruise": 0.80,
                    "speed_hold": 0.40,
                },
            ],
        })
        client = _DummyClient(payload)
        result = llambo_warmstart.select_and_warmstart(
            client,
            "目标贪心躲避，队形尽量铺开。",
            {
                "constraints": [{"metric": "sector_gap", "level": "medium"}],
                "objectives": [{"metric": "capture_time", "level": "medium"}],
                "priority": ["sector_gap", "capture_time"],
            },
            "greedy",
            calib=calib,
            k_init=2,
            blind=False,
        )

        self.assertEqual(result["strategy"], "wide_spread")
        self.assertTrue(result["used_fallback"])
        self.assertFalse(result["raw_valid"])

        strategy = strategies.get_strategy("wide_spread")
        expected = strategy.clip(json.loads(payload)["init_points"][0])
        self.assertEqual(len(result["init_points"]), 1)
        for name in strategy.names:
            self.assertAlmostEqual(
                result["init_points"][0][name], expected[name], places=12)


class TestRefineFromFeedback(unittest.TestCase):
    def _history_rows(self):
        return [
            {
                "params": {
                    "goal_r": 4.0, "mix": 0.5, "phase": 10.0,
                    "speed_far": 0.95, "speed_min": 0.30, "damp_r": 10.0,
                },
                "metrics": {
                    "captured": True,
                    "capture_time": 42.0,
                    "min_pair_dist": 2.0,
                    "sector_gap": 45.0,
                    "collision_steps": 3.0,
                },
                "score": 7.5,
                "violations": [
                    {"metric": "min_pair_dist", "actual": 2.0,
                     "threshold": 3.0},
                    {"metric": "collision_steps", "actual": 3.0,
                     "threshold": 0.0},
                ],
            },
        ]

    def test_valid_json_returns_clipped_points_and_prompt_evidence(self):
        payload = json.dumps({
            "init_points": [
                {
                    "goal_r": 99.0, "mix": -5.0, "phase": 500.0,
                    "speed_far": 0.9, "speed_min": 0.4, "damp_r": 20.0,
                },
                {
                    "goal_r": 8.0, "mix": 1.0, "phase": 30.0,
                    "speed_far": 0.7, "speed_min": 0.4, "damp_r": 18.0,
                },
            ],
            "rationale": "Increase clearance and reduce approach speed.",
        })
        client = _DummyClient(payload)
        result = llambo_warmstart.refine_from_feedback(
            client,
            "目标直线逃跑，尽快围住并保持间距。",
            {"constraints": [], "objectives": [], "priority": []},
            "straight",
            "sector_lock",
            self._history_rows(),
            grounded_spec={
                "constraints": [
                    {"metric": "min_pair_dist", "dir": ">=", "threshold": 3.0},
                    {"metric": "collision_steps", "dir": "<=", "threshold": 0.0},
                ],
            },
            k_next=2,
        )

        st = strategies.get_strategy("sector_lock")
        expected = [st.clip(point)
                    for point in json.loads(payload)["init_points"]]
        self.assertEqual(len(result["init_points"]), 2)
        for actual, want in zip(result["init_points"], expected):
            self.assertEqual(set(actual), set(st.names))
            for name in st.names:
                self.assertAlmostEqual(actual[name], want[name], places=12)
        self.assertTrue(result["raw_valid"])
        self.assertIn("Increase clearance", result["rationale"])
        self.assertEqual(client.calls[0]["tag"], "llambo_iter_refine")

        prompt = client.calls[0]["user_msg"]
        self.assertIn("Chosen strategy: sector_lock", prompt)
        self.assertIn("Physical mechanism", prompt)
        self.assertIn("goal_r", prompt)
        self.assertIn("capture_time=42.000", prompt)
        self.assertIn("min_pair_dist=2.000", prompt)
        self.assertIn("collision_steps=3.000", prompt)
        self.assertIn("min_pair_dist", prompt)
        self.assertIn("violations=", prompt)

    def test_invalid_json_returns_empty_refinement_safely(self):
        client = _DummyClient("not a JSON object")
        result = llambo_warmstart.refine_from_feedback(
            client,
            "目标直线逃跑。",
            {"constraints": [], "objectives": [], "priority": []},
            "straight",
            "sector_lock",
            self._history_rows(),
            k_next=3,
        )

        self.assertEqual(result["init_points"], [])
        self.assertFalse(result["raw_valid"])
        self.assertEqual(client.calls[0]["tag"], "llambo_iter_refine")


class TestCalibAnchors(unittest.TestCase):
    def test_reconstruct_sample_params_matches_calibrate_lhs_seed(self):
        calib = _synthetic_calib(n_per=5)
        scenario = "cross"
        strategy_name = "sector_lock"
        st = strategies.get_strategy(strategy_name)
        expected = _expected_sample_params(
            calib, scenario, strategy_name, 3)

        actual = llambo_warmstart.reconstruct_sample_params(
            calib, scenario, strategy_name, 3)

        self.assertIsInstance(actual, dict)
        self.assertEqual(set(actual), set(st.names))
        for name in st.names:
            self.assertAlmostEqual(actual[name], expected[name], places=12)

    def test_reconstruct_sample_params_returns_none_when_invalid(self):
        calib = _synthetic_calib(n_per=4)
        self.assertIsNone(llambo_warmstart.reconstruct_sample_params(
            calib, "missing", "sector_lock", 0))
        self.assertIsNone(llambo_warmstart.reconstruct_sample_params(
            calib, "straight", "not_a_strategy", 0))
        self.assertIsNone(llambo_warmstart.reconstruct_sample_params(
            calib, "straight", "sector_lock", 4))
        self.assertIsNone(llambo_warmstart.reconstruct_sample_params(
            calib, "straight", "sector_lock", -1))
        self.assertIsNone(llambo_warmstart.reconstruct_sample_params(
            {}, "straight", "sector_lock", 0))

    def test_retrieve_calib_anchors_averages_seeds_and_ranks(self):
        calib = _synthetic_calib(n_per=4)
        calib["by_scenario"]["straight"] = {
            "feasible_samples": [
                {"strategy": "sector_lock", "param_idx": 0, "seed": 0,
                 "capture_time": 50.0, "min_pair_dist": 4.0,
                 "sector_gap": 60.0},
                {"strategy": "sector_lock", "param_idx": 0, "seed": 1,
                 "capture_time": 54.0, "min_pair_dist": 6.0,
                 "sector_gap": 70.0},
                {"strategy": "sector_lock", "param_idx": 2, "seed": 0,
                 "capture_time": 30.0, "min_pair_dist": 5.0,
                 "sector_gap": 40.0},
                {"strategy": "sector_lock", "param_idx": 2, "seed": 1,
                 "capture_time": 34.0, "min_pair_dist": 7.0,
                 "sector_gap": 50.0},
                {"strategy": "apf", "param_idx": 1, "seed": 0,
                 "capture_time": 1.0, "min_pair_dist": 9.0,
                 "sector_gap": 5.0},
            ],
        }
        st = strategies.get_strategy("sector_lock")
        anchors = llambo_warmstart.retrieve_calib_anchors(
            calib, "straight", "sector_lock", top_k=2)
        self.assertEqual(len(anchors), 2)

        best = anchors[0]
        self.assertAlmostEqual(best["metrics"]["capture_time"], 32.0)
        self.assertAlmostEqual(best["metrics"]["min_pair_dist"], 6.0)
        self.assertAlmostEqual(best["metrics"]["sector_gap"], 45.0)
        self.assertAlmostEqual(best["score"], 32.0)
        expected_best = _expected_sample_params(
            calib, "straight", "sector_lock", 2)
        for name in st.names:
            self.assertAlmostEqual(best["params"][name],
                                   expected_best[name], places=12)

        second = anchors[1]
        self.assertAlmostEqual(second["metrics"]["capture_time"], 52.0)
        expected_second = _expected_sample_params(
            calib, "straight", "sector_lock", 0)
        for name in st.names:
            self.assertAlmostEqual(second["params"][name],
                                   expected_second[name], places=12)

        reversed_anchors = llambo_warmstart.retrieve_calib_anchors(
            calib, "straight", "sector_lock",
            score_fn=lambda m: -float(m.get("capture_time", 0.0)),
            top_k=1)
        self.assertEqual(len(reversed_anchors), 1)
        for name in st.names:
            self.assertAlmostEqual(reversed_anchors[0]["params"][name],
                                   expected_second[name], places=12)
        self.assertAlmostEqual(reversed_anchors[0]["score"], -52.0)

        self.assertEqual(llambo_warmstart.retrieve_calib_anchors(
            calib, "missing", "sector_lock"), [])
        self.assertEqual(llambo_warmstart.retrieve_calib_anchors(
            calib, "straight", "not_a_strategy"), [])

    def test_retrieve_calib_anchors_prefers_explicit_params_dict(self):
        calib = _synthetic_calib(n_per=2)
        st = strategies.get_strategy("sector_lock")
        explicit = {
            "goal_r": 999.0, "mix": -5.0, "phase": 500.0,
            "speed_far": 0.9, "speed_min": 0.4, "damp_r": 12.0,
        }
        calib["by_scenario"]["straight"] = {
            "feasible_samples": [
                {"strategy": "sector_lock", "param_idx": -1, "seed": 0,
                 "params": explicit, "capture_time": 20.0},
            ],
        }
        anchors = llambo_warmstart.retrieve_calib_anchors(
            calib, "straight", "sector_lock", top_k=1)
        self.assertEqual(len(anchors), 1)
        expected = st.clip(explicit)
        for name in st.names:
            self.assertAlmostEqual(anchors[0]["params"][name],
                                   expected[name], places=12)


class TestCalibSummaryStaticReport(unittest.TestCase):
    def test_static_report_section_ranks_by_joint_hits(self):
        calib = {
            "fidelity": "B2",
            "executor": "otter",
            "by_scenario": {
                "cross": {
                    "by_strategy": {
                        "intercept": {
                            "capture_rate": 0.5,
                            "quantiles": {
                                "capture_time": {
                                    "p10": 10.0, "p50": 20.0, "p90": 30.0,
                                },
                                "min_pair_dist": {
                                    "p10": 2.0, "p50": 3.0, "p90": 4.0,
                                },
                                "sector_gap": {
                                    "p10": 120.0, "p50": 150.0,
                                    "p90": 180.0,
                                },
                            },
                        },
                    },
                },
            },
        }
        static_report = {
            "by_strategy": {
                "apf": {"joint_hits": 2, "n_samples": 5,
                        "avg_violation": 1.5},
                "intercept": {"joint_hits": 7, "n_samples": 10,
                              "avg_violation": 0.25},
                "wide_spread": {"joint_hits": 0, "n_samples": 4,
                                "avg_violation": 3.0},
            },
        }

        text = llambo_warmstart.format_calib_summary(
            calib, "cross", static_report=static_report)

        # Existing per-strategy evidence is preserved.
        self.assertIn("capture_rate=50.0%", text)
        self.assertIn(
            "capture_time[p10=10.000,p50=20.000,p90=30.000]", text)
        self.assertIn("Joint constraint feasibility (current mission):", text)

        section = text.split(
            "Joint constraint feasibility (current mission):", 1)[1]
        rows = [line for line in section.strip().splitlines() if line.strip()]
        self.assertEqual(len(rows), 3)
        self.assertIn("intercept", rows[0])
        self.assertIn("joint_hits=7/10", rows[0])
        self.assertIn("joint_rate=70.0%", rows[0])
        self.assertIn("avg_violation=0.250", rows[0])
        self.assertIn("apf", rows[1])
        self.assertIn("joint_hits=2/5", rows[1])
        self.assertIn("wide_spread", rows[2])
        self.assertIn("joint_hits=0/4", rows[2])


class TestSelectAnchorInjection(unittest.TestCase):
    def _calib_with_feasible_samples(self):
        calib = _synthetic_calib(n_per=4)
        calib["by_scenario"]["straight"] = {
            "by_strategy": {
                "sector_lock": {"capture_rate": 0.5, "quantiles": {}},
            },
            "feasible_samples": [
                {"strategy": "sector_lock", "param_idx": 0, "seed": 0,
                 "capture_time": 60.0, "min_pair_dist": 4.0,
                 "sector_gap": 80.0},
                {"strategy": "sector_lock", "param_idx": 1, "seed": 0,
                 "capture_time": 40.0, "min_pair_dist": 6.0,
                 "sector_gap": 50.0},
            ],
        }
        return calib

    def test_anchor_is_injected_first_and_blind_mode_stays_blind(self):
        calib = self._calib_with_feasible_samples()
        anchor = _expected_sample_params(
            calib, "straight", "sector_lock", 1)
        other = {
            "goal_r": 12.0, "mix": 0.2, "phase": 30.0,
            "speed_far": 0.8, "speed_min": 0.3, "damp_r": 20.0,
        }
        payload = json.dumps({
            "selected_strategy": "sector_lock",
            "rationale": "Anchored warm start.",
            "init_points": [anchor, other],
        })
        static_report = {
            "by_strategy": {
                "sector_lock": {"joint_hits": 3, "n_samples": 4,
                                "avg_violation": 0.0},
                "apf": {"joint_hits": 1, "n_samples": 4,
                        "avg_violation": 0.5},
            },
        }
        grounded_spec = {
            "constraints": [
                {"metric": "min_pair_dist", "dir": ">=", "threshold": 3.0},
            ],
        }
        score_fn = lambda metrics: float(metrics.get("capture_time", 1e12))

        client = _DummyClient(payload)
        result = llambo_warmstart.select_and_warmstart(
            client,
            "目标直线逃跑，尽快围住并保持间距。",
            {"constraints": [], "objectives": [], "priority": []},
            "straight",
            calib=calib,
            k_init=2,
            blind=False,
            grounded_spec=grounded_spec,
            score_fn=score_fn,
            static_report=static_report,
        )

        self.assertEqual(result["strategy"], "sector_lock")
        self.assertEqual(result["n_anchors_used"], 1)
        self.assertEqual(len(result["init_points"]), 2)
        st = strategies.get_strategy("sector_lock")
        for name in st.names:
            self.assertAlmostEqual(result["init_points"][0][name],
                                   anchor[name], places=12)
            self.assertAlmostEqual(result["init_points"][1][name],
                                   st.clip(other)[name], places=12)

        prompt = client.calls[0]["user_msg"]
        self.assertIn(
            "In-Context Few-shot Calibration Anchors", prompt)
        self.assertIn(
            "Joint constraint feasibility (current mission):", prompt)
        self.assertIn("joint_hits=3/4", prompt)
        self.assertIn("(a)", prompt)
        self.assertIn("(b)", prompt)
        self.assertEqual(client.calls[0]["tag"], "llambo_warmstart")

        blind_client = _DummyClient(payload)
        blind = llambo_warmstart.select_and_warmstart(
            blind_client,
            "目标直线逃跑，尽快围住并保持间距。",
            {"constraints": [], "objectives": [], "priority": []},
            "straight",
            calib=calib,
            k_init=2,
            blind=True,
            grounded_spec=grounded_spec,
            score_fn=score_fn,
            static_report=static_report,
        )

        self.assertEqual(blind["n_anchors_used"], 0)
        self.assertEqual(len(blind["init_points"]), 2)
        blind_prompt = blind_client.calls[0]["user_msg"]
        self.assertNotIn("Calibration evidence", blind_prompt)
        self.assertNotIn("In-Context", blind_prompt)
        self.assertNotIn("Joint constraint", blind_prompt)
        self.assertNotIn("joint_hits", blind_prompt)
        self.assertEqual(blind_client.calls[0]["tag"], "llm_blind")


class TestOptimizeStrategyNInit(unittest.TestCase):
    def test_n_init_one_with_tiny_budget_runs_gp_ei(self):
        calls = {"predict": 0}
        original_predict = solver.BOSearcher._predict

        def counting_predict(searcher, X, y, Xs):
            calls["predict"] += 1
            return original_predict(searcher, X, y, Xs)

        score_fn = lambda metrics: float(metrics.get("capture_time", 1e12))
        with mock.patch("downstream.sim_env.rollout", _fake_rollout):
            with mock.patch.object(
                    solver.BOSearcher, "_predict", counting_predict):
                bo = solver.optimize_strategy(
                    "sector_lock", "straight", score_fn,
                    fidelity="B2", executor="ideal", searcher="bo",
                    budget=3, search_seed=0, eval_seeds=(0,), n_init=1)
            random_result = solver.optimize_strategy(
                "sector_lock", "straight", score_fn,
                fidelity="B2", executor="ideal", searcher="random",
                budget=3, search_seed=0, eval_seeds=(0,))

        self.assertEqual(bo["n_evals"], 3)
        self.assertEqual(random_result["n_evals"], 3)
        self.assertGreaterEqual(calls["predict"], 1)
        self.assertNotEqual(
            [row["params"] for row in bo["history"]],
            [row["params"] for row in random_result["history"]],
        )


class TestConstrainedBOSearcher(unittest.TestCase):
    def setUp(self):
        self.strategy = strategies.get_strategy("sector_lock")

    def test_constrained_separates_safe_gp_and_populates_last_debug(self):
        searcher = solver.BOSearcher(
            self.strategy, budget=6, seed=0, n_init=1, constrained=True)
        self.assertTrue(searcher.constrained)

        # Two collision-free observations plus one severely colliding point.
        searcher.tell({"goal_r": 6.0}, 5.0, is_safe=True, perf_score=5.0)
        searcher.tell({"goal_r": 9.0}, 900.0, is_safe=False, perf_score=900.0)
        searcher.tell({"goal_r": 7.0}, 7.0, is_safe=True, perf_score=7.0)
        self.assertEqual(len(searcher.X), 3)
        self.assertEqual(searcher.safe_flags, [1.0, 0.0, 1.0])

        predicted = []

        def fake_fit(searcher_obj, X, y):
            return None

        def fake_predict(searcher_obj, X, y, Xs):
            predicted.append(np.asarray(y, dtype=float).copy())
            return (np.zeros(Xs.shape[0], dtype=float),
                    np.ones(Xs.shape[0], dtype=float))

        # Consume the single LHS initial-design point so the next ask() enters
        # the constrained GP-EIC branch.
        searcher.ask()
        with mock.patch.object(solver.BOSearcher, "_fit", fake_fit):
            with mock.patch.object(
                    solver.BOSearcher, "_predict", fake_predict):
                params = searcher.ask()

        self.assertIsInstance(params, dict)
        self.assertEqual(set(params.keys()), set(self.strategy.names))
        # Safety GP first (all 3 labels), then the performance GP fitted on the
        # two safe points only: the 900-penalty colliding point is excluded.
        self.assertEqual(len(predicted), 2)
        self.assertEqual(len(predicted[0]), 3)
        self.assertEqual(len(predicted[1]), 2)
        # perf GP sees only the two safe scores (5.0, 7.0) -> normalised +-1.
        self.assertTrue(np.allclose(np.sort(predicted[1]), [-1.0, 1.0]))

        debug = searcher.last_debug
        for key in ("phase", "p_safe", "eic", "ls_mean"):
            self.assertIn(key, debug)
        self.assertEqual(debug["phase"], "gp_eic")
        self.assertGreaterEqual(float(debug["p_safe"]), 0.0)
        self.assertLessEqual(float(debug["p_safe"]), 1.0)
        self.assertTrue(np.isfinite(float(debug["eic"])))
        self.assertGreater(float(debug["ls_mean"]), 0.0)

    def test_optimize_strategy_cbo_stores_bo_debug_in_history(self):
        score_fn = lambda metrics: float(metrics.get("capture_time", 1e12))
        with mock.patch("downstream.sim_env.rollout", _fake_rollout):
            result = solver.optimize_strategy(
                "sector_lock", "straight", score_fn,
                fidelity="B2", executor="ideal", searcher="cbo",
                budget=4, search_seed=0, eval_seeds=(0,), n_init=1)

        self.assertEqual(result["n_evals"], 4)
        self.assertTrue(result["history"])
        for row in result["history"]:
            self.assertIn("bo_debug", row)
            self.assertIsInstance(row["bo_debug"], dict)
        gp_steps = [row["bo_debug"] for row in result["history"]
                    if row["bo_debug"].get("phase") == "gp_eic"]
        self.assertTrue(gp_steps)
        for key in ("phase", "p_safe", "eic", "ls_mean"):
            self.assertIn(key, gp_steps[0])


class TestStage3CalibShCboArm(unittest.TestCase):
    def test_arm_order_includes_calib_sh_cbo(self):
        from benchmarks import run_stage3_otter

        self.assertIn("calib_sh_cbo", run_stage3_otter.ARM_ORDER)
        self.assertIn("calib_sh_cbo", run_stage3_otter.ARM_LABELS)
        self.assertEqual(
            run_stage3_otter.ARM_LABELS["calib_sh_cbo"], "Calib-SH-CBO")
        self.assertTrue(callable(
            getattr(run_stage3_otter, "_run_calib_sh_cbo", None)))


if __name__ == "__main__":
    unittest.main()
