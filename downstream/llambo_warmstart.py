# -*- coding: utf-8 -*-
"""LLAMBO-style zero-shot warmstarting for the four USV strategies.

The module turns a natural-language mission, a semantic specification and
(optionally) the current calibration archive into a policy recommendation plus
a few diverse parameter points.  The points are clipped by the same
``StrategySpec`` used by the downstream solver, so they can be handed directly
to ``solver.optimize_strategy(..., init_points=...)``.

This module depends only on ``numpy`` plus modules inside ``ship_code``
(``downstream.strategies`` / ``downstream.solver`` / ``downstream.diagnose``);
it never imports anything outside ``ship_code`` except numpy.
"""
import json
import math

import numpy as np

from . import diagnose, solver, strategies


# Physical mechanism, strengths and cross-model caveats for each strategy.
# The caveat text is intentionally explicit: the simulator/OTTER-style model is
# a surrogate for the real USV plant, so a policy that looks good in the model
# can still fail after actuator lag, hydrodynamic coupling or sensing noise.
STRATEGY_DESCRIPTIONS = {
    "apf": (
        "Physical mechanism: Artificial potential field (APF).  Each USV is "
        "pulled toward a ring around the target, pushed away from neighbouring "
        "USVs, and rotated "
        "toward a stable angular slot by a tangential term.  r_ring sets the "
        "ring radius, k_att/k_rep scale attraction/repulsion, d_rep sets the "
        "repulsion range, k_tan controls how quickly the formation spreads, "
        "and speed_gain scales the approach speed.  Strengths: smooth reactive "
        "encirclement, good spread and clump avoidance, and graceful behaviour "
        "when target motion is uncertain.  OTTER-model/surrogate caveat: the "
        "model may under-represent actuator lag and hydrodynamic coupling; "
        "large k_rep or small d_rep can cause oscillation/local minima, and "
        "high speed_gain can inflate collisions under B3 sensing noise."
    ),
    "sector_lock": (
        "Physical mechanism: Fixed sector lock.  Assigns each USV a fixed "
        "angular sector on a ring around the target, then drives it to that "
        "sector with a two-stage "
        "far/near speed law.  goal_r sets the ring radius, mix scales the "
        "angular spacing, phase rotates the whole pattern, speed_far/speed_min "
        "set the speed envelope, and damp_r sets where the slow-down begins.  "
        "Strengths: deterministic, low-variance geometry with predictable "
        "safety spacing and easy reproducibility.  OTTER-model/surrogate "
        "caveat: the rigid wheel can lag a fast or turning target, and a poor "
        "phase/mix can collapse the formation; the surrogate may not capture "
        "yaw-rate limits or the true turn dynamics, so the nominal geometry "
        "can overstate real encirclement performance."
    ),
    "intercept": (
        "Physical mechanism: Velocity feed-forward intercept.  Estimates "
        "target velocity from successive positions, predicts the target "
        "position lead_s seconds "
        "ahead, and encircles that predicted point.  lead_s controls the "
        "look-ahead, goal_r sets the ring radius, phase rotates the ring, "
        "speed_far sets the far-field speed and damp_r the slow-down range.  "
        "Strengths: fast against a moving/escaping target and often shorter "
        "than pure pursuit.  OTTER-model/surrogate caveat: finite-difference "
        "velocity is noisy, so a large lead_s can overshoot or cut corners; "
        "the model may understate target acceleration and sensing latency, "
        "and aggressive feed-forward can reduce the realised safety margin."
    ),
    "wide_spread": (
        "Physical mechanism: Wide spread then tighten.  First sends USVs to a "
        "large ring to occupy well-separated angular slots, then switches to "
        "a tighter ring once "
        "the angular alignment error is within align_tol.  r_wide/r_tight set "
        "the two radii, align_tol sets the switching tolerance, and "
        "speed_cruise/speed_hold set the cruise and tightening speeds.  "
        "Strengths: high minimum pair distance and low sector gap, with good "
        "robustness to initial formation errors.  OTTER-model/surrogate "
        "caveat: spreading costs capture time and can let a fast target slip "
        "through; the model may not reproduce alignment hysteresis, and a too "
        "low speed_hold or too large align_tol can make the final tightening "
        "slow or incomplete."
    ),
}

_STRATEGY_ORDER = tuple(strategies.STRATEGY_NAMES)
_CALIB_METRICS = ("capture_time", "min_pair_dist", "sector_gap")


def _safe_float(value, default=None):
    """Return a finite float or ``default`` for missing/invalid input."""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def _fmt(value):
    out = _safe_float(value)
    if out is None:
        return "n/a"
    return "{:.3f}".format(out)


def _fmt_rate(value):
    out = _safe_float(value)
    if out is None:
        return "n/a"
    return "{:.1f}%".format(100.0 * out)


def _quantile_triple(quantiles, metric):
    item = quantiles.get(metric) if isinstance(quantiles, dict) else None
    if not isinstance(item, dict):
        return "p10=n/a,p50=n/a,p90=n/a"
    return "p10={},p50={},p90={}".format(
        _fmt(item.get("p10")),
        _fmt(item.get("p50")),
        _fmt(item.get("p90")),
    )


def reconstruct_sample_params(calib, scenario, strategy_name, param_idx):
    """Rebuild the exact parameter dict used by ``calibrate.py`` for a sample.

    ``calibrate.calibrate_environment`` derives a deterministic LHS design per
    ``(scenario, strategy)`` from ``default_rng(0x5EED + 1009 * si + 97 * gi)``.
    Replaying that formula lets the warm-start prompt quote the *real* verified
    parameters behind a calibration row without storing them in the archive.

    Returns ``None`` for any missing field or out-of-range ``param_idx``.
    """
    try:
        calib = calib if isinstance(calib, dict) else {}
        scenarios = list(calib.get("scenarios") or [])
        strat_list = list(calib.get("strategies") or [])
        n_per = int(calib.get("n_samples_per_strategy") or 0)
        if n_per <= 0:
            return None
        si = scenarios.index(scenario)
        gi = strat_list.index(strategy_name)
        idx = int(param_idx)
        if idx < 0 or idx >= n_per:
            return None
        st = strategies.get_strategy(strategy_name)
        rng = np.random.default_rng(0x5EED + 1009 * si + 97 * gi)
        pts = solver.lhs(n_per, st.dim, rng)
        u = pts[idx]
        return st.clip({
            n: float(st.params[n][0] +
                     float(u[i]) * (st.params[n][1] - st.params[n][0]))
            for i, n in enumerate(st.names)
        })
    except Exception:
        return None


def _anchor_sort_key(score_fn, candidate):
    """Score one candidate anchor; lower is better (``inf`` when unknown)."""
    metrics = candidate.get("metrics") or {}
    if score_fn is not None:
        # Feasible calibration rows are captured rollouts; ``compile_score``
        # expects that flag, while the archive row may omit it.
        rank_metrics = dict(metrics)
        rank_metrics.setdefault("captured", True)
        try:
            score = float(score_fn(rank_metrics))
        except Exception:
            score = float("inf")
    else:
        try:
            score = float(metrics.get("capture_time", float("inf")))
        except (TypeError, ValueError):
            score = float("inf")
    if not math.isfinite(score):
        score = float("inf")
    return (score, int(candidate.get("_order", 0)))


def retrieve_calib_anchors(calib, scenario, strategy_name, score_fn=None,
                           grounded_spec=None, top_k=2):
    """Return up to ``top_k`` real calibration anchors for one strategy.

    Rows in ``calib["by_scenario"][scenario]["feasible_samples"]`` belonging to
    ``strategy_name`` are grouped by ``param_idx`` (seed replicates of the same
    parameter point) and their numeric metrics are averaged.  Parameters come
    from an explicit ``params`` dict when present, otherwise they are rebuilt
    with :func:`reconstruct_sample_params`.

    Ranking is ``score_fn(metrics)`` ascending when ``score_fn`` is given, and
    ``capture_time`` ascending otherwise.  Each returned item is
    ``{"params": dict, "metrics": dict, "score": float}``.
    """
    try:
        top_k = int(top_k)
    except (TypeError, ValueError):
        return []
    if top_k <= 0:
        return []
    calib = calib if isinstance(calib, dict) else {}
    sc = ((calib.get("by_scenario") or {}).get(scenario) or {})
    sc = sc if isinstance(sc, dict) else {}
    rows = sc.get("feasible_samples") or []
    if not isinstance(rows, (list, tuple)):
        return []
    try:
        st = strategies.get_strategy(strategy_name)
    except Exception:
        return []

    _skip = frozenset(("strategy", "param_idx", "seed", "params"))
    groups = {}
    order = []
    unindexed = 0
    for row in rows:
        if not isinstance(row, dict):
            continue
        if str(row.get("strategy")) != str(strategy_name):
            continue
        try:
            idx = int(row.get("param_idx"))
        except (TypeError, ValueError):
            idx = -1
        if idx >= 0:
            key = ("idx", idx)
        else:
            key = ("row", unindexed)
            unindexed += 1
        group = groups.get(key)
        if group is None:
            group = {"params": None, "sums": {}, "counts": {},
                     "order": len(order)}
            groups[key] = group
            order.append(key)

        raw_params = row.get("params")
        if isinstance(raw_params, dict):
            try:
                params = st.clip(raw_params)
            except Exception:
                params = None
        elif idx >= 0:
            params = reconstruct_sample_params(
                calib, scenario, strategy_name, idx)
        else:
            params = None
        if params is not None and group["params"] is None:
            group["params"] = params

        for name, value in row.items():
            if name in _skip:
                continue
            try:
                numeric = float(value)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(numeric):
                continue
            group["sums"][name] = group["sums"].get(name, 0.0) + numeric
            group["counts"][name] = group["counts"].get(name, 0) + 1

    candidates = []
    for key in order:
        group = groups[key]
        if group["params"] is None:
            continue
        metrics = {
            name: group["sums"][name] / float(max(1, group["counts"][name]))
            for name in group["sums"]
        }
        candidates.append({
            "params": dict(group["params"]),
            "metrics": metrics,
            "_order": int(group["order"]),
        })

    candidates.sort(key=lambda c: _anchor_sort_key(score_fn, c))
    anchors = []
    for candidate in candidates[:top_k]:
        score = _anchor_sort_key(score_fn, candidate)[0]
        anchors.append({
            "params": dict(candidate["params"]),
            "metrics": dict(candidate["metrics"]),
            "score": float(score),
        })
    return anchors


def format_calib_summary(calib, scenario, static_report=None):
    """Format per-strategy calibration evidence as a compact prompt block.

    The summary reports ``capture_rate`` and the P10/P50/P90 values of
    ``capture_time``, ``min_pair_dist`` and ``sector_gap`` for each strategy
    available in the requested scenario.  When ``static_report`` (the output of
    ``diagnose.check_static_feasibility``) carries a ``by_strategy`` mapping, a
    second section ranks the same strategies by their joint-constraint hits for
    the current mission.  Missing fields are rendered as ``n/a`` rather than
    raising.
    """
    calib = calib if isinstance(calib, dict) else {}
    by_scenario = calib.get("by_scenario")
    by_scenario = by_scenario if isinstance(by_scenario, dict) else {}
    sc = by_scenario.get(scenario)
    sc = sc if isinstance(sc, dict) else {}

    stats = (static_report.get("by_strategy")
             if isinstance(static_report, dict) else None)
    has_stats = isinstance(stats, dict)
    if not has_stats:
        stats = {}

    if not sc:
        lines = ["Calibration (scenario={}): no calibration data available."
                 .format(scenario)]
    else:
        lines = [
            "Calibration (scenario={} | fidelity={} | executor={}; "
            "capture_rate and p10/p50/p90 per strategy):".format(
                scenario, calib.get("fidelity", "n/a"),
                calib.get("executor", "n/a")),
        ]
        by_strategy = sc.get("by_strategy")
        by_strategy = by_strategy if isinstance(by_strategy, dict) else {}

        any_row = False
        for name in _STRATEGY_ORDER:
            item = by_strategy.get(name)
            if not isinstance(item, dict):
                continue
            any_row = True
            quantiles = item.get("quantiles")
            quantiles = quantiles if isinstance(quantiles, dict) else {}
            parts = ["  %-12s capture_rate=%s" % (
                name, _fmt_rate(item.get("capture_rate")))]
            for metric in _CALIB_METRICS:
                parts.append("%s[%s]" % (
                    metric, _quantile_triple(quantiles, metric)))
            lines.append(" | ".join(parts))

        if not any_row:
            lines.append("  no per-strategy calibration data")

    if has_stats:
        lines.append("Joint constraint feasibility (current mission):")

        def _stat_key(item):
            name, value = item
            value = value if isinstance(value, dict) else {}
            try:
                hits = int(value.get("joint_hits", 0) or 0)
            except (TypeError, ValueError):
                hits = 0
            try:
                avg = float(value.get("avg_violation", 0.0) or 0.0)
            except (TypeError, ValueError):
                avg = 0.0
            if not math.isfinite(avg):
                avg = 0.0
            return (-hits, avg, str(name))

        for name, value in sorted(stats.items(), key=_stat_key):
            value = value if isinstance(value, dict) else {}
            try:
                hits = int(value.get("joint_hits", 0) or 0)
            except (TypeError, ValueError):
                hits = 0
            try:
                n_samples = int(value.get("n_samples", 0) or 0)
            except (TypeError, ValueError):
                n_samples = 0
            rate = float(hits) / float(n_samples) if n_samples > 0 else 0.0
            lines.append(
                "  %-12s joint_hits=%d/%d joint_rate=%s avg_violation=%s" % (
                    str(name), hits, n_samples, _fmt_rate(rate),
                    _fmt(value.get("avg_violation"))))
    return "\n".join(lines)


def _strategy_catalog_text():
    """Describe every strategy with its actual parameter bounds."""
    lines = []
    for name in _STRATEGY_ORDER:
        try:
            st = strategies.get_strategy(name)
        except Exception:
            continue
        bounds = []
        for pname in st.names:
            lo, hi = st.params[pname]
            bounds.append("%s=[%s,%s]" % (
                pname, _fmt(lo), _fmt(hi)))
        lines.append("- %s | bounds: %s\n  %s" % (
            name, ", ".join(bounds),
            STRATEGY_DESCRIPTIONS.get(name, getattr(st, "desc", ""))))
    return "\n".join(lines)


def _build_sys_msg(k_init):
    return (
        "You are an expert in multi-USV encirclement and Bayesian "
        "optimization.  Select exactly one policy family from: {}.\n"
        "Use the physical mechanism of each policy, the scenario, the "
        "semantic constraints/objectives/priority, and (when supplied) the "
        "calibration evidence.  Prefer a policy that can satisfy the hard "
        "safety constraints while keeping capture time low.  Safety note: "
        "under OTTER underactuated dynamics (current drift + sideslip), "
        "overly aggressive speed or a tiny ring radius often causes "
        "collisions on unseen seeds, so candidates must preserve safe "
        "clearance (collision_steps == 0).\n"
        "Return ONLY a JSON object with these keys: selected_strategy "
        "(one of the valid names), rationale (short string), and init_points "
        "(a list of at most {} distinct parameter objects for the selected "
        "policy).  Use only parameter names shown in the strategy catalog.  "
        "Values outside the stated bounds will be clipped and missing values "
        "will use defaults, so choose diverse, physically plausible points "
        "rather than repeating the default.".format(
            ", ".join(_STRATEGY_ORDER), int(k_init))
    )


def _strategy_sort_key(name):
    """Stable catalog ordering for prompt sections and anchor collection."""
    name = str(name)
    try:
        return (0, _STRATEGY_ORDER.index(name))
    except ValueError:
        return (1, name)


def _format_anchor_block(anchor_examples, limit):
    """Render real calibration anchors plus the two grounding instructions."""
    lines = [
        "In-Context Few-shot Calibration Anchors "
        "(real verified params -> metrics):",
    ]
    for name in sorted(anchor_examples, key=_strategy_sort_key):
        lines.append("- strategy={}".format(name))
        for rank, anchor in enumerate(anchor_examples[name], 1):
            params = anchor.get("params") or {}
            metrics = anchor.get("metrics") or {}
            params_text = json.dumps(
                params, ensure_ascii=False, sort_keys=True, default=str)
            metric_text = ", ".join(
                "{}={}".format(metric, _fmt(metrics.get(metric)))
                for metric in _CALIB_METRICS)
            lines.append(
                "  anchor{} params={} -> {} | score={}".format(
                    rank, params_text, metric_text, _fmt(anchor.get("score"))))
    lines.append("Instructions for init_points:")
    lines.append(
        "  (a) prioritize strategies with high joint_hits (see the joint "
        "constraint feasibility section) unless the user priority clearly "
        "favors another feasible strategy;")
    lines.append(
        "  (b) generate k_init={} refined parameter candidates grounded in "
        "(and exploring around) the real working anchor params above, rather "
        "than guessing from scratch.".format(int(limit)))
    return "\n".join(lines)


def _collect_anchor_examples(calib, scenario, score_fn=None,
                             grounded_spec=None):
    """Collect up to two real anchors for every strategy with feasible rows."""
    calib = calib if isinstance(calib, dict) else {}
    sc = ((calib.get("by_scenario") or {}).get(scenario) or {})
    sc = sc if isinstance(sc, dict) else {}
    names = []
    for row in sc.get("feasible_samples") or []:
        if not isinstance(row, dict):
            continue
        name = row.get("strategy")
        if name is None:
            continue
        name = str(name)
        if name not in names:
            names.append(name)
    out = {}
    for name in sorted(names, key=_strategy_sort_key):
        anchors = retrieve_calib_anchors(
            calib, scenario, name, score_fn=score_fn,
            grounded_spec=grounded_spec, top_k=2)
        if anchors:
            out[name] = anchors
    return out


def _params_equal(left, right):
    """Exact-match comparison used to de-duplicate anchor/LLM points."""
    if not (isinstance(left, dict) and isinstance(right, dict)):
        return False
    for name in set(left) | set(right):
        try:
            if abs(float(left[name]) - float(right[name])) > 1e-12:
                return False
        except (KeyError, TypeError, ValueError):
            return False
    return True


def _build_user_msg(user_text, semantic_spec, scenario, calib,
                    blind, k_init, static_report=None, anchors_text=None):
    sem = semantic_spec if isinstance(semantic_spec, dict) else {}
    semantic_payload = {
        "constraints": sem.get("constraints", []),
        "objectives": sem.get("objectives", []),
        "priority": sem.get("priority", []),
    }
    sem_text = json.dumps(
        semantic_payload, ensure_ascii=False, default=str, sort_keys=True)

    pieces = [
        "User request: {}".format(user_text if user_text is not None else ""),
        "Scenario: {}".format(scenario),
        "Semantic spec (constraints / objectives / priority): {}".format(
            sem_text),
    ]
    if not blind and calib is not None:
        pieces.append("Calibration evidence:\n{}".format(
            format_calib_summary(calib, scenario, static_report=static_report)))
        if anchors_text:
            pieces.append(anchors_text)
    pieces.append(
        "Safety note: under OTTER underactuated dynamics (current drift + "
        "sideslip), overly aggressive speed or a tiny ring radius often "
        "causes collisions on unseen seeds; keep safe clearance "
        "(collision_steps == 0) while chasing capture time.")
    pieces.append(
        "Return the JSON object now (at most {} init_points).".format(
            int(k_init)))
    return "\n".join(pieces)


def _fallback_strategy(calib, scenario):
    """Pick the highest calibration capture rate, else the intercept default."""
    calib = calib if isinstance(calib, dict) else {}
    by_scenario = calib.get("by_scenario")
    by_scenario = by_scenario if isinstance(by_scenario, dict) else {}
    sc = by_scenario.get(scenario)
    sc = sc if isinstance(sc, dict) else {}
    by_strategy = sc.get("by_strategy")
    by_strategy = by_strategy if isinstance(by_strategy, dict) else {}

    best_name = None
    best_rate = None
    for name in _STRATEGY_ORDER:
        item = by_strategy.get(name)
        if not isinstance(item, dict):
            continue
        rate = _safe_float(item.get("capture_rate"))
        if rate is None:
            continue
        if best_rate is None or rate > best_rate:
            best_rate = rate
            best_name = name
    return best_name or "intercept"


def _clip_points(raw_points, strategy_name, k_init):
    """Clip up to ``k_init`` raw parameter dicts to the chosen strategy."""
    try:
        limit = max(0, int(k_init))
    except (TypeError, ValueError):
        limit = 0
    if limit <= 0 or not isinstance(raw_points, (list, tuple)):
        return []

    try:
        st = strategies.get_strategy(strategy_name)
    except Exception:
        return []

    out = []
    for point in raw_points:
        if len(out) >= limit:
            break
        if not isinstance(point, dict):
            continue
        try:
            out.append(st.clip(point))
        except Exception:
            continue
    return out


def _point_unit_vector(st, point):
    """Clip one parameter dict and map it into the strategy's unit cube."""
    if not isinstance(point, dict):
        return None
    try:
        clipped = st.clip(point)
    except Exception:
        return None
    coords = []
    for name in st.names:
        try:
            lo, hi = st.params[name]
            lo = float(lo)
            hi = float(hi)
            span = hi - lo
            value = float(clipped[name])
        except (KeyError, TypeError, ValueError):
            return None
        if not math.isfinite(span) or abs(span) < 1e-12:
            span = 1e-12 if span >= 0.0 else -1e-12
        if not math.isfinite(value):
            return None
        unit = (value - lo) / span
        if not math.isfinite(unit):
            return None
        coords.append(min(1.0, max(0.0, unit)))
    if not coords:
        return None
    return np.asarray(coords, dtype=float)


def compute_init_diversity(strategy_name, points):
    """Return the minimum pairwise normalized [0,1]^d Euclidean distance.

    Every valid parameter dict is clipped by ``strategy_name``'s
    :class:`StrategySpec` and normalized with ``(val - lo) / (hi - lo)``.
    Fewer than two valid points (or an unknown strategy) gives ``0.0``.
    """
    try:
        st = strategies.get_strategy(strategy_name)
    except Exception:
        return 0.0
    if points is None:
        return 0.0
    try:
        point_list = list(points)
    except Exception:
        return 0.0
    vectors = []
    for point in point_list:
        vector = _point_unit_vector(st, point)
        if vector is not None:
            vectors.append(vector)
    if len(vectors) < 2:
        return 0.0
    min_dist = float("inf")
    for i in range(len(vectors)):
        for j in range(i + 1, len(vectors)):
            dist = float(np.linalg.norm(vectors[i] - vectors[j]))
            if dist < min_dist:
                min_dist = dist
    if not math.isfinite(min_dist):
        return 0.0
    return float(min_dist)


def _json_compact(value, sort_keys=False):
    """Compact JSON rendering that never raises on exotic values."""
    try:
        return json.dumps(value, ensure_ascii=False, default=str,
                          sort_keys=bool(sort_keys))
    except Exception:
        return str(value)


def _feedback_history_text(history_rows):
    """Render evaluated Batch-1 rows with the metrics needed for diagnosis."""
    rows = history_rows if isinstance(history_rows, (list, tuple)) else []
    if not rows:
        return "  (no Batch-1 evaluations were supplied)"
    lines = []
    for idx, row in enumerate(rows, 1):
        row = row if isinstance(row, dict) else {}
        params = row.get("params")
        params = params if isinstance(params, dict) else {}
        metrics = row.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        violations = row.get("violations")
        if violations is None:
            violations = []
        captured = metrics.get("captured")
        captured_text = "n/a" if captured is None else str(bool(captured))
        lines.append(
            "  candidate {}: params={}".format(
                idx, _json_compact(params, sort_keys=True)))
        lines.append(
            "    metrics: captured={} capture_time={} min_pair_dist={} "
            "sector_gap={} collision_steps={}".format(
                captured_text,
                _fmt(metrics.get("capture_time")),
                _fmt(metrics.get("min_pair_dist")),
                _fmt(metrics.get("sector_gap")),
                _fmt(metrics.get("collision_steps"))))
        lines.append(
            "    score={} violations={}".format(
                _fmt(row.get("score")), _json_compact(violations)))
    return "\n".join(lines)


def refine_from_feedback(client, user_text, semantic_spec, scenario,
                         strategy_name, history_rows, grounded_spec=None,
                         k_next=4):
    """Ask the LLM for a feedback-driven refinement of evaluated points.

    ``history_rows`` items are expected to contain ``params``, ``metrics``,
    ``score`` and ``violations``.  The returned points are clipped by the same
    chosen ``StrategySpec`` used by the solver.  LLM/JSON failures are swallowed
    and reported as an empty refinement with ``raw_valid=False``.
    """
    empty = {"init_points": [], "rationale": "", "raw_valid": False}
    try:
        limit = max(0, int(k_next))
    except (TypeError, ValueError):
        limit = 0
    if limit <= 0:
        return empty

    try:
        st = strategies.get_strategy(strategy_name)
    except Exception:
        return empty

    try:
        bounds_text = ", ".join(
            "{} in [{}, {}]".format(name, _fmt(st.params[name][0]),
                                    _fmt(st.params[name][1]))
            for name in st.names)
        mechanism = STRATEGY_DESCRIPTIONS.get(
            str(strategy_name), getattr(st, "desc", ""))
        grounded_text = (
            _json_compact(grounded_spec, sort_keys=True)
            if grounded_spec is not None else "(not provided)")
        sem = semantic_spec if isinstance(semantic_spec, dict) else {}
        semantic_payload = {
            "constraints": sem.get("constraints", []),
            "objectives": sem.get("objectives", []),
            "priority": sem.get("priority", []),
        }

        sys_msg = (
            "You are an expert in multi-USV encirclement, OTTER underactuated "
            "dynamics, and Bayesian optimization.  Diagnose the evaluated "
            "Batch-1 candidates and propose refined parameter points for the "
            "chosen policy.  Return ONLY a JSON object with keys init_points "
            "(a list of parameter objects) and rationale (a short string).  "
            "Use only parameter names shown in the bounds, and choose diverse, "
            "physically plausible points.  Values outside bounds will be "
            "clipped.  Safety note: under OTTER underactuated dynamics "
            "(current drift + sideslip), overly aggressive speed or a tiny "
            "ring radius often causes collisions on unseen seeds; candidates "
            "must preserve safe clearance (collision_steps == 0)."
        )
        user_msg = "\n".join([
            "Mission: {}".format(
                user_text if user_text is not None else ""),
            "Scenario: {}".format(scenario),
            "Chosen strategy: {}".format(strategy_name),
            "Semantic spec: {}".format(
                _json_compact(semantic_payload, sort_keys=True)),
            "Parameter bounds: {}".format(bounds_text),
            "Physical mechanism: {}".format(mechanism),
            "Grounded thresholds: {}".format(grounded_text),
            "Batch-1 evaluated candidates:",
            _feedback_history_text(history_rows),
            "Refinement instructions:",
            "  1. Fix every listed violation; do not merely repeat failed "
            "points.",
            "  2. If collision_steps > 0 or min_pair_dist is below its "
            "threshold, increase the applicable ring/repulsion radius "
            "(e.g. goal_r, r_ring, d_rep, r_wide or r_tight) and/or reduce "
            "aggressive speed (e.g. speed_far, speed_gain, speed_cruise or "
            "speed_hold).",
            "  3. If capture_time is exceeded or the target was not captured, "
            "increase speed_far/lead_s/speed_cruise where applicable, or "
            "tighten damp_r/r_wide/align_tol where applicable.",
            "  4. Keep parameters and metrics that already satisfy the "
            "constraints intact; change only what is needed to repair the "
            "observed failures.",
            "  5. Propose up to {} diverse refined parameter dicts for the "
            "chosen strategy.".format(limit),
            "Return the JSON object now.",
        ])

        raw = client.ask_json(sys_msg, user_msg, tag="llambo_iter_refine")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError):
                return empty
        if not isinstance(raw, dict):
            return empty

        raw_points = raw.get("init_points")
        clipped = _clip_points(raw_points, str(strategy_name), limit)
        rationale = raw.get("rationale", "")
        if rationale is None:
            rationale = ""
        elif not isinstance(rationale, str):
            rationale = str(rationale)
        return {
            "init_points": clipped,
            "rationale": rationale.strip(),
            "raw_valid": bool(isinstance(raw_points, (list, tuple))),
        }
    except Exception:
        return empty


def _history_score_range(history_rows):
    """Return (y_min, y_max) preferring safe finite rows when at least two exist."""
    finite = []
    safe = []
    rows = history_rows if isinstance(history_rows, (list, tuple)) else []
    for row in rows:
        if not isinstance(row, dict):
            continue
        score = _safe_float(row.get("score"))
        if score is None:
            continue
        finite.append(score)
        if solver._metrics_safe(row.get("metrics") or {}):
            safe.append(score)
    chosen = safe if len(safe) >= 2 else finite
    if not chosen:
        return 0.0, 0.0
    return float(min(chosen)), float(max(chosen))


def _format_traj_diag(metrics):
    """Compress trajectory-level physical failure diagnostics into one line."""
    metrics = metrics if isinstance(metrics, dict) else {}
    parts = []

    captured = bool(metrics.get("captured", False))
    coll_steps = _safe_float(metrics.get("collision_steps"), 0.0)
    if coll_steps is None:
        coll_steps = 0.0
    first_t = _safe_float(metrics.get("first_collision_t"), -1.0)
    if first_t is None:
        first_t = -1.0

    if coll_steps > 0.0 or first_t >= 0.0:
        ctype = str(metrics.get("collision_type", "none") or "none")
        if first_t < 0.0:
            phase = "unknown-time"
        elif first_t < 25.0:
            phase = "early-approach"
        elif first_t <= 60.0:
            phase = "mid-pursuit"
        else:
            phase = "late-tightening"
        parts.append(
            "collision_type={} first_collision_t={} ({}) "
            "speed={} sideslip={}".format(
                ctype, _fmt(first_t), phase,
                _fmt(metrics.get("first_collision_speed")),
                _fmt(metrics.get("first_collision_sideslip_deg"))))

    if not captured:
        sm_val = _safe_float(metrics.get("sectors_max"), 0.0)
        if sm_val is None:
            sm_val = 0.0
        sm_text = "{:.0f}".format(sm_val) if abs(sm_val - round(sm_val)) < 1e-9 \
            else _fmt(sm_val)
        parts.append(
            "end_mean_dist={} sectors_max={}/3 sideslip_max={}".format(
                _fmt(metrics.get("mean_dist_end")), sm_text,
                _fmt(metrics.get("max_sideslip_deg"))))

    parts.append(
        "min_dist_t={} min_dist_speed={} min_dist_sideslip={} "
        "max_sideslip={}".format(
            _fmt(metrics.get("min_dist_t")),
            _fmt(metrics.get("min_dist_speed")),
            _fmt(metrics.get("min_dist_sideslip_deg")),
            _fmt(metrics.get("max_sideslip_deg"))))
    return "; ".join(parts)


def _contrastive_history_block(history_rows):
    """Render history rows into SAFE / COLLIDED / UNCAPTURED buckets."""
    buckets = {
        "safe": [],
        "collided": [],
        "uncaptured": [],
    }
    rows = history_rows if isinstance(history_rows, (list, tuple)) else []
    for row in rows:
        if not isinstance(row, dict):
            continue
        metrics = row.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        captured = bool(metrics.get("captured", False))
        if not captured:
            bucket = "uncaptured"
        elif solver._metrics_safe(metrics):
            bucket = "safe"
        else:
            bucket = "collided"
        buckets[bucket].append(row)

    lines = []
    for key, header in (
            ("safe", "[SAFE & CAPTURED]"),
            ("collided", "[CAPTURED BUT COLLIDED]"),
            ("uncaptured", "[UNCAPTURED]")):
        lines.append(header)
        if not buckets[key]:
            lines.append("  (none)")
            continue
        for row in buckets[key]:
            params = row.get("params")
            params = params if isinstance(params, dict) else {}
            metrics = row.get("metrics")
            metrics = metrics if isinstance(metrics, dict) else {}
            lines.append(
                "  params={} | score={} capture_time={} min_pair_dist={} "
                "sector_gap={} collision_steps={}".format(
                    _json_compact(params, sort_keys=True),
                    _fmt(row.get("score")),
                    _fmt(metrics.get("capture_time")),
                    _fmt(metrics.get("min_pair_dist")),
                    _fmt(metrics.get("sector_gap")),
                    _fmt(metrics.get("collision_steps"))))
            lines.append("    diag={}".format(_format_traj_diag(metrics)))
    return "\n".join(lines)


def propose_llambo_candidates(client, user_text, semantic_spec, scenario,
                              strategy_name, history_rows, n_candidates=12,
                              alpha=0.1, calib=None):
    """Ask the LLM for target-conditioned cBO candidate points.

    The prompt separates evaluated points into ``[SAFE & CAPTURED]``,
    ``[CAPTURED BUT COLLIDED]`` and ``[UNCAPTURED]`` buckets, computes a
    target improvement ``y_target`` from the safe finite scores when available,
    and asks for diverse in-bounds candidates that keep
    ``collision_steps == 0`` and ``captured == True`` on unseen seeds.
    Malformed LLM output or client failures return an empty candidate list
    with ``raw_valid=False`` and never raise.
    """
    try:
        limit = max(0, int(n_candidates))
    except (TypeError, ValueError):
        limit = 0
    alpha_val = _safe_float(alpha, 0.1)
    try:
        y_min, y_max = _history_score_range(history_rows)
        spread = max(
            y_max - y_min,
            0.1 * max(abs(y_min), 1.0),
        )
        y_target = max(0.0, y_min - float(alpha_val) * spread)
    except Exception:
        y_min = y_max = 0.0
        y_target = 0.0

    empty = {
        "candidates": [],
        "y_target": float(y_target),
        "rationale": "",
        "raw_valid": False,
    }
    if limit <= 0:
        return empty

    try:
        st = strategies.get_strategy(strategy_name)
        bounds_text = ", ".join(
            "{} in [{}, {}]".format(
                name, _fmt(st.params[name][0]), _fmt(st.params[name][1]))
            for name in st.names)
        mechanism = STRATEGY_DESCRIPTIONS.get(
            str(strategy_name), getattr(st, "desc", ""))
        sem = semantic_spec if isinstance(semantic_spec, dict) else {}
        semantic_payload = {
            "constraints": sem.get("constraints", []),
            "objectives": sem.get("objectives", []),
            "priority": sem.get("priority", []),
        }
        history_text = _contrastive_history_block(history_rows)

        sys_msg = (
            "You are an expert in multi-USV encirclement, OTTER underactuated "
            "dynamics, and Bayesian optimization.  You are the LLAMBO "
            "target-conditioned candidate sampler inside a constrained BO "
            "(cBO/EIC) loop.  Propose up to {} diverse parameter dicts for "
            "the chosen policy.  Return ONLY a JSON object with keys "
            "candidates (a list of parameter objects) and rationale (a short "
            "string).  Use only parameter names shown in the bounds; values "
            "outside bounds will be clipped.  Every candidate must strictly "
            "maintain collision_steps == 0 and captured == True across unseen "
            "seeds, avoiding narrow high-speed/tiny-radius collision "
            "traps.".format(limit)
        )
        pieces = [
            "Mission: {}".format(
                user_text if user_text is not None else ""),
            "Scenario: {}".format(scenario),
            "Chosen strategy: {}".format(strategy_name),
            "Parameter bounds: {}".format(bounds_text),
            "Physical mechanism: {}".format(mechanism),
            "Semantic spec: {}".format(
                _json_compact(semantic_payload, sort_keys=True)),
        ]
        if isinstance(calib, dict) and calib:
            try:
                pieces.append("Calibration evidence:\n{}".format(
                    format_calib_summary(calib, scenario)))
            except Exception:
                pass
        pieces.extend([
            "Evaluated search history (contrastive buckets):",
            history_text,
            "Target improvement: y_min={} y_max={} -> y_target={} "
            "(aim for score <= {}).".format(
                _fmt(y_min), _fmt(y_max), _fmt(y_target), _fmt(y_target)),
            "Candidate sampling instructions:",
            "  1. Propose up to {} diverse parameter dicts inside the bounds."
                .format(limit),
            "  2. Target score <= {} while strictly maintaining "
            "collision_steps == 0 and captured == True across unseen seeds."
                .format(_fmt(y_target)),
            "  3. Avoid narrow high-speed/tiny-radius collision traps: stay "
            "clear of the [CAPTURED BUT COLLIDED] and [UNCAPTURED] regions.",
            "  4. Physical causal tuning rules from trajectory diagnostics:",
            "     - collided(usv_usv) in early-approach/mid-pursuit with high "
            "speed or large sideslip -> reduce speed (speed_far / "
            "speed_cruise), or increase damp_r / d_rep.",
            "     - collided(usv_target) or late-tightening collision -> "
            "increase encirclement radius (goal_r / r_tight / r_ring) or "
            "reduce lead_s.",
            "     - uncaptured with no collision and large end_mean_dist -> "
            "moderately increase speed or lead_s; if end_mean_dist is small "
            "but sectors_max < 3 -> increase angular spread "
            "(mix / k_tan / r_wide / phase).",
            "  5. Return the JSON object now with keys candidates and "
            "rationale.",
        ])
        user_msg = "\n".join(pieces)

        raw = client.ask_json(
            sys_msg, user_msg, tag="llambo_cand_sample_diag")
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (TypeError, ValueError):
                raw = None
        if not isinstance(raw, dict):
            return empty
        raw_candidates = raw.get("candidates")
        raw_valid = isinstance(raw_candidates, (list, tuple))
        rationale = raw.get("rationale", "")
        if rationale is None:
            rationale = ""
        elif not isinstance(rationale, str):
            rationale = str(rationale)
        rationale = rationale.strip()

        clipped = []
        if raw_valid:
            for point in raw_candidates:
                if len(clipped) >= limit:
                    break
                if not isinstance(point, dict):
                    continue
                try:
                    candidate = st.clip(point)
                except Exception:
                    continue
                if any(_params_equal(candidate, kept) for kept in clipped):
                    continue
                clipped.append(candidate)
        return {
            "candidates": clipped,
            "y_target": float(y_target),
            "rationale": rationale,
            "raw_valid": bool(raw_valid),
        }
    except Exception:
        return empty


def select_and_warmstart(client, user_text, semantic_spec, scenario,
                         calib=None, k_init=4, blind=False,
                         grounded_spec=None, score_fn=None,
                         static_report=None):
    """Select a USV strategy and produce clipped warm-start parameters.

    Parameters
    ----------
    client : object
        Must expose ``ask_json(sys_msg, user_msg, tag=...)``.
    user_text : str
        Natural-language mission request.
    semantic_spec : dict
        Semantic specification containing at least ``constraints``,
        ``objectives`` and ``priority`` when available.
    scenario : str
        Current scenario name (``straight`` / ``greedy`` / ``cross`` / custom).
    calib : dict, optional
        Calibration archive.  It is shown to the LLM only when ``blind`` is
        False, and it is used for the fallback policy ranking.
    k_init : int
        Maximum number of warm-start points to return.
    blind : bool
        If True, stay completely blind: no calibration evidence, no static
        report, no anchors, and no calibration-based fallback; the
        ``llm_blind`` cache/log tag is used.
    grounded_spec : dict, optional
        Grounded mission spec.  When supplied with ``calib`` and no explicit
        ``static_report``, the static feasibility report is computed here.
    score_fn : callable, optional
        Compiled score function used to rank real calibration anchors.
    static_report : dict, optional
        Pre-computed ``diagnose.check_static_feasibility`` output.  Its
        ``by_strategy`` hits are shown to the LLM.

    Returns
    -------
    dict
        ``{"strategy": str, "init_points": list, "rationale": str,
        "used_fallback": bool, "raw_valid": bool, "n_anchors_used": int}``.
        ``raw_valid`` is True only when the response is an object whose
        ``selected_strategy`` is one of ``strategies.STRATEGY_NAMES``;
        ``used_fallback`` is the negation.  ``n_anchors_used`` counts how many
        verified calibration anchors were injected into ``init_points``.
    """
    try:
        limit = max(0, int(k_init))
    except (TypeError, ValueError):
        limit = 0
    blind = bool(blind)

    # ``blind=True`` must ignore calibration entirely (prompt, fallback and
    # anchor injection alike).
    effective_calib = None if blind else calib
    if not isinstance(effective_calib, dict):
        effective_calib = None
    if not isinstance(static_report, dict):
        static_report = None

    anchor_examples = {}
    anchors_text = None
    if effective_calib is not None:
        if static_report is None and grounded_spec is not None:
            try:
                static_report = diagnose.check_static_feasibility(
                    grounded_spec, effective_calib, scenario)
            except Exception:
                static_report = None
        try:
            anchor_examples = _collect_anchor_examples(
                effective_calib, scenario, score_fn=score_fn,
                grounded_spec=grounded_spec)
        except Exception:
            anchor_examples = {}
        if anchor_examples:
            anchors_text = _format_anchor_block(anchor_examples, limit)

    sys_msg = _build_sys_msg(limit)
    user_msg = _build_user_msg(
        user_text, semantic_spec, scenario, effective_calib, blind, limit,
        static_report=static_report, anchors_text=anchors_text)
    tag = "llm_blind" if blind else "llambo_warmstart"

    raw = None
    try:
        raw = client.ask_json(sys_msg, user_msg, tag=tag)
    except Exception:
        raw = None

    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = None
    if not isinstance(raw, dict):
        raw = {}

    raw_strategy = raw.get("selected_strategy")
    if isinstance(raw_strategy, str):
        raw_strategy = raw_strategy.strip()
    raw_valid = (isinstance(raw_strategy, str) and
                 raw_strategy in _STRATEGY_ORDER)

    rationale = raw.get("rationale", "")
    if rationale is None:
        rationale = ""
    elif not isinstance(rationale, str):
        rationale = str(rationale)
    rationale = rationale.strip()

    if raw_valid:
        selected_strategy = str(raw_strategy)
    else:
        selected_strategy = _fallback_strategy(effective_calib, scenario)
        rationale = (
            "Fallback policy selection for {} using the calibration "
            "capture-rate prior (or the intercept default).".format(
                selected_strategy)
        )

    init_points = _clip_points(
        raw.get("init_points"), selected_strategy, limit)

    # Inject real *verified* anchors first, then the LLM's targeted refinements:
    # k_init >= 4 gets up to two anchors (leaving >= 2 LLM slots); k_init 2/3
    # keeps a single anchor.  Exact duplicates are dropped from both sources.
    n_anchors_used = 0
    anchor_params = []
    max_anchors = 2 if limit >= 4 else (1 if limit >= 2 else 0)
    if (not blind) and effective_calib is not None and max_anchors > 0:
        try:
            top = retrieve_calib_anchors(
                effective_calib, scenario, selected_strategy,
                score_fn=score_fn, grounded_spec=grounded_spec,
                top_k=max_anchors)
        except Exception:
            top = []
        try:
            st = strategies.get_strategy(selected_strategy)
        except Exception:
            st = None
        for anchor in top or []:
            if len(anchor_params) >= max_anchors:
                break
            if not isinstance(anchor, dict) or st is None:
                continue
            raw_params = anchor.get("params")
            if not isinstance(raw_params, dict):
                continue
            try:
                params = st.clip(raw_params)
            except Exception:
                continue
            if not any(_params_equal(params, kept) for kept in anchor_params):
                anchor_params.append(params)

    if anchor_params:
        merged = list(anchor_params)
        n_anchors_used = len(merged)
        for point in init_points:
            if len(merged) >= limit:
                break
            if any(_params_equal(point, kept) for kept in merged):
                continue
            merged.append(point)
        init_points = merged

    return {
        "strategy": selected_strategy,
        "init_points": init_points,
        "rationale": rationale,
        "used_fallback": bool(not raw_valid),
        "raw_valid": bool(raw_valid),
        "n_anchors_used": int(n_anchors_used),
    }


_LGBO_BINS = ("low", "mid", "high", "neutral")


def _lgbo_candidate_names(strategy_names):
    """Resolve the candidate strategy list for the one-shot LGBO prior."""
    if strategy_names is None:
        raw_names = list(strategies.STRATEGY_NAMES)
    else:
        raw_names = strategy_names
        if isinstance(raw_names, str):
            raw_names = [raw_names]
        try:
            raw_names = list(raw_names)
        except TypeError:
            raw_names = []
    known = set(_STRATEGY_ORDER)
    experimental = getattr(strategies, "EXPERIMENTAL_STRATEGIES", None)
    if isinstance(experimental, dict):
        known.update(str(key) for key in experimental.keys())
    names = []
    seen = set()
    for item in raw_names:
        name = str(item).strip()
        if name in known and name not in seen:
            seen.add(name)
            names.append(name)
    if not names:
        names = list(strategies.STRATEGY_NAMES)
    return names


def _lgbo_normalize_order(raw_order, candidate_names):
    """Filter illegal names, de-duplicate, and append missing candidates."""
    ordered = []
    seen = set()
    if isinstance(raw_order, (list, tuple)):
        for item in raw_order:
            if not isinstance(item, str):
                continue
            name = item.strip()
            if name in candidate_names and name not in seen:
                seen.add(name)
                ordered.append(name)
    for name in candidate_names:
        if name not in seen:
            seen.add(name)
            ordered.append(name)
    return ordered


def _lgbo_fallback_order(calib, scenario, candidate_names, static_report=None):
    """Fallback pruning order when the single LLM decision is unusable."""
    fallback = []
    if isinstance(calib, dict) and calib:
        try:
            from . import prior_distiller
            prior = prior_distiller.distill_scenario_prior(
                calib, scenario, strategy_names=candidate_names)
            if isinstance(prior, dict):
                fallback = list(prior.get("recommended_order") or [])
        except Exception:
            fallback = []
    if not fallback and isinstance(static_report, dict):
        try:
            from . import api
            fallback = list(api._strategy_priority(
                static_report, candidate_names) or [])
        except Exception:
            fallback = []
    if not fallback:
        fallback = list(candidate_names)
    return _lgbo_normalize_order(fallback, candidate_names)


def _lgbo_static_hits_text(static_report, candidate_names):
    """Compact by_strategy joint-hit summary (no numeric parameter tables)."""
    if not isinstance(static_report, dict):
        return None
    stats = static_report.get("by_strategy")
    if not isinstance(stats, dict) or not stats:
        return None
    rows = []
    for name in candidate_names:
        item = stats.get(name)
        if not isinstance(item, dict):
            continue
        try:
            hits = int(item.get("joint_hits", 0) or 0)
        except (TypeError, ValueError):
            hits = 0
        try:
            n_samples = int(item.get("n_samples", 0) or 0)
        except (TypeError, ValueError):
            n_samples = 0
        rate = (100.0 * hits / n_samples) if n_samples > 0 else 0.0
        rows.append((-hits, name, hits, n_samples, rate))
    if not rows:
        return None
    rows.sort()
    lines = ["Static constraint feasibility hits (current mission):"]
    for _, name, hits, n_samples, rate in rows:
        lines.append(
            "  %s: joint_hits=%d/%d (%.1f%%)" % (
                name, hits, n_samples, rate))
    return "\n".join(lines)


def select_lgbo_prior(client, user_text, semantic_spec, scenario, calib=None,
                      grounded_spec=None, static_report=None,
                      strategy_names=None):
    """One-shot upfront qualitative decision for Prior-LGBO (Day 3).

    The LLM receives only distilled qualitative physical profile cards (no raw
    per-sample numeric tables, no lengthy reflection) together with the
    mission text, semantic constraints/objectives/priority and an optional
    compact static-feasibility hit summary.  It returns a pruning order over
    candidate strategies and qualitative region preferences (low/mid/high/
    neutral + confidence) for the top-ranked strategy's parameters.  The
    preferences are later injected as a decaying GP prior mean bias by
    ``solver.BOSearcher`` without changing the covariance kernel.

    Returns
    -------
    dict
        ``{"strategy": str, "strategy_order": list[str],
        "region_preferences": dict, "raw_valid": bool,
        "used_fallback": bool}``.
    """
    names = _lgbo_candidate_names(strategy_names)

    prior_distiller = None
    try:
        from . import prior_distiller
    except Exception:
        prior_distiller = None

    cards_text = None
    if calib is not None and prior_distiller is not None:
        try:
            cards_text = prior_distiller.format_profile_cards(
                calib, scenario, strategy_names=names)
        except Exception:
            cards_text = None

    catalog_lines = []
    for name in names:
        try:
            st = strategies.get_strategy(name)
            params_text = ", ".join(str(p) for p in st.names)
        except Exception:
            params_text = "(unknown)"
        catalog_lines.append("- %s: parameters=[%s]" % (name, params_text))

    sem = semantic_spec if isinstance(semantic_spec, dict) else {}
    semantic_payload = {
        "constraints": sem.get("constraints", []),
        "objectives": sem.get("objectives", []),
        "priority": sem.get("priority", []),
    }
    sem_text = _json_compact(semantic_payload, sort_keys=True)

    sys_msg = (
        "You are an expert in multi-USV encirclement, OTTER underactuated "
        "dynamics, and Bayesian optimization.  Make EXACTLY ONE upfront "
        "qualitative decision for a Prior-LGBO optimizer; do not write a "
        "long reflection or rationale.  Rank the candidate policy families "
        "and give qualitative parameter-region preferences for the top-ranked "
        "policy only.\n"
        "Return ONLY a JSON object with exactly these keys:\n"
        "- strategy_order: list of candidate strategy names ranked from most "
        "to least recommended (pruning order), using only: {}.\n"
        "- region_preferences: object keyed by parameter names of "
        "strategy_order[0]; each value must be "
        "{{\"bin\": \"low\"|\"mid\"|\"high\"|\"neutral\", "
        "\"confidence\": float in [0.0, 1.0]}}.\n"
        "Only use parameter names listed for the chosen strategy.  Profile "
        "cards mark unseparated parameters as 'unknown': for any parameter "
        "whose card says recommended_safe_interval: unknown, use "
        "\"neutral\" with confidence 0.0 unless the mission text states an "
        "overwhelming physical requirement; NEVER fabricate a high-confidence "
        "preference for unknown parameters.  Safety note: under OTTER "
        "underactuated dynamics, overly aggressive speed or a tiny ring "
        "radius often causes collisions on unseen seeds; preserve safe "
        "clearance (collision_steps == 0).".format(", ".join(names))
    )

    pieces = [
        "Mission: {}".format(user_text if user_text is not None else ""),
        "Scenario: {}".format(scenario),
        "Candidate strategies and parameter names:\n{}".format(
            "\n".join(catalog_lines)),
        "Semantic spec (constraints / objectives / priority): {}".format(
            sem_text),
    ]
    if cards_text:
        pieces.append(
            "Physical prior cards (qualitative distilled priors only; no raw "
            "sample rows):\n{}".format(cards_text))
    static_text = _lgbo_static_hits_text(static_report, names)
    if static_text:
        pieces.append(static_text)
    pieces.append(
        "Make the single upfront decision now and return the JSON object "
        "with strategy_order and region_preferences for strategy_order[0].")

    user_msg = "\n".join(pieces)

    raw = None
    try:
        raw = client.ask_json(sys_msg, user_msg, tag="lgbo_prior")
    except Exception:
        raw = None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = None
    if not isinstance(raw, dict):
        raw = {}

    candidate_order = raw.get("strategy_order")
    raw_valid = False
    if isinstance(candidate_order, (list, tuple)):
        for item in candidate_order:
            if isinstance(item, str) and item.strip() in names:
                raw_valid = True
                break
    if raw_valid:
        ordered = _lgbo_normalize_order(candidate_order, names)
    else:
        ordered = _lgbo_fallback_order(
            calib, scenario, names, static_report=static_report)
    selected_strategy = ordered[0]

    prefs = {}
    try:
        st = strategies.get_strategy(selected_strategy)
        valid_params = set(st.names)
    except Exception:
        valid_params = set()
    raw_prefs = raw.get("region_preferences")
    if isinstance(raw_prefs, dict):
        for key, item in raw_prefs.items():
            pname = str(key).strip()
            if pname not in valid_params:
                continue
            if not isinstance(item, dict):
                continue
            bin_raw = item.get("bin")
            if not isinstance(bin_raw, str):
                continue
            bin_name = bin_raw.strip()
            if bin_name not in _LGBO_BINS:
                continue
            try:
                conf = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            if not math.isfinite(conf):
                conf = 0.0
            conf = min(1.0, max(0.0, float(conf)))
            prefs[pname] = {"bin": bin_name, "confidence": float(conf)}

    return {
        "strategy": str(selected_strategy),
        "strategy_order": list(ordered),
        "region_preferences": prefs,
        "raw_valid": bool(raw_valid),
        "used_fallback": bool(not raw_valid),
    }


def select_diverse_warmstart(client, user_text, semantic_spec, scenario,
                             strategy_name, calib=None, k_init=4,
                             min_norm_dist=0.25, search_seed=0):
    """Controlled Stage-1 warmstart for one FIXED policy family.

    Unlike :func:`select_and_warmstart`, this helper never injects specific
    calibration anchor parameter vectors.  The LLM sees only the strategy's
    physical mechanism, bounds, the mission context and (when supplied) the
    aggregate p10/p50/p90 calibration summary, and is asked for globally spread
    points covering conservative, nominal, fast-safe and wide/robust regimes.
    Returned points are clipped, filtered in normalized ``[0,1]^d`` space by
    ``min_norm_dist``, and any shortfall is filled by farthest-point selection
    from a deterministic LHS pool.
    """
    empty = {
        "strategy": str(strategy_name),
        "init_points": [],
        "init_diversity": 0.0,
        "n_llm_kept": 0,
        "n_lhs_backfill": 0,
        "rationale": "",
        "raw_valid": False,
    }
    try:
        limit = max(0, int(k_init))
    except (TypeError, ValueError):
        limit = 0
    if limit <= 0:
        return empty

    try:
        st = strategies.get_strategy(strategy_name)
    except Exception:
        return empty

    min_dist = _safe_float(min_norm_dist, 0.25)
    if min_dist is None:
        min_dist = 0.25
    try:
        seed_int = int(search_seed)
    except (TypeError, ValueError):
        seed_int = 0

    bounds_text = ", ".join(
        "{} in [{}, {}]".format(
            name, _fmt(st.params[name][0]), _fmt(st.params[name][1]))
        for name in st.names)
    mechanism = STRATEGY_DESCRIPTIONS.get(
        str(strategy_name), getattr(st, "desc", ""))
    sem = semantic_spec if isinstance(semantic_spec, dict) else {}
    semantic_payload = {
        "constraints": sem.get("constraints", []),
        "objectives": sem.get("objectives", []),
        "priority": sem.get("priority", []),
    }
    sem_text = _json_compact(semantic_payload, sort_keys=True)

    sys_msg = (
        "You are an expert in multi-USV encirclement, OTTER underactuated "
        "dynamics, and Bayesian optimization.  Propose globally spread, "
        "physically plausible warm-start parameter points for the FIXED "
        "strategy '{}'.  Cover four distinct operating regimes: "
        "(1) conservative high-clearance (low speed, wide radius/damping), "
        "(2) balanced nominal, (3) fast pursuit with safe margin, and "
        "(4) wide-spread / anti-sideslip robust under OTTER current.  Use "
        "only the listed parameter names.  Return ONLY a JSON object with "
        "keys init_points (a list of exactly {} parameter objects) and "
        "rationale (a short string).  Values outside the stated bounds will "
        "be clipped.  Safety note: under OTTER underactuated dynamics "
        "(current drift + sideslip), overly aggressive speed or a tiny ring "
        "radius often causes collisions on unseen seeds, so candidates must "
        "preserve safe clearance (collision_steps == 0).".format(
            str(strategy_name), int(limit))
    )

    pieces = [
        "Mission: {}".format(
            user_text if user_text is not None else ""),
        "Scenario: {}".format(scenario),
        "Fixed strategy: {}".format(strategy_name),
        "Parameter bounds: {}".format(bounds_text),
        "Strategy physical mechanism: {}".format(mechanism),
        "Semantic spec (constraints / objectives / priority): {}".format(
            sem_text),
    ]
    if isinstance(calib, dict):
        try:
            calib_text = format_calib_summary(calib, scenario)
        except Exception:
            calib_text = (
                "Calibration (scenario={}): aggregate summary unavailable."
                .format(scenario))
        pieces.append(
            "Calibration aggregate p10/p50/p90 summary only (no specific "
            "parameter points):\n{}".format(calib_text))
    pieces.extend([
        "Warm-start regimes to cover with distinct points:",
        "  1. Conservative high-clearance: low speed, wide radius/damping.",
        "  2. Balanced nominal: moderate speed and geometry.",
        "  3. Fast pursuit with safe margin: higher speed while preserving "
        "clearance.",
        "  4. Wide-spread / anti-sideslip robust under OTTER current: wider "
        "geometry with robust speed/damping.",
        "Propose exactly {} distinct parameter dicts in init_points.  Return "
        "the JSON object now.".format(int(limit)),
    ])
    user_msg = "\n".join(pieces)

    raw = None
    try:
        raw = client.ask_json(sys_msg, user_msg, tag="llambo_divwarm")
    except Exception:
        raw = None
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = None
    if not isinstance(raw, dict):
        raw = {}

    raw_points = raw.get("init_points")
    raw_valid = isinstance(raw_points, (list, tuple))
    rationale = raw.get("rationale", "")
    if rationale is None:
        rationale = ""
    elif not isinstance(rationale, str):
        rationale = str(rationale)
    rationale = rationale.strip()

    accepted = []
    accepted_units = []
    n_llm_kept = 0
    if raw_valid:
        for point in raw_points:
            if len(accepted) >= limit:
                break
            if not isinstance(point, dict):
                continue
            try:
                candidate = st.clip(point)
            except Exception:
                continue
            vector = _point_unit_vector(st, candidate)
            if vector is None:
                continue
            if accepted_units:
                min_seen = min(
                    float(np.linalg.norm(vector - kept))
                    for kept in accepted_units)
                if min_seen < float(min_dist) - 1e-12:
                    continue
            accepted.append(candidate)
            accepted_units.append(vector)
            n_llm_kept += 1

    if len(accepted) < limit:
        rng = np.random.default_rng(0xD170 + seed_int)
        pool_units = solver.lhs(32, st.dim, rng)
        pool = []
        for row in pool_units:
            try:
                params = st.clip({
                    name: float(
                        st.params[name][0] +
                        float(row[i]) *
                        (st.params[name][1] - st.params[name][0]))
                    for i, name in enumerate(st.names)
                })
            except Exception:
                continue
            vector = _point_unit_vector(st, params)
            if vector is not None:
                pool.append((params, vector))

        while len(accepted) < limit and pool:
            if accepted_units:
                best_idx = 0
                best_dist = -1.0
                for idx, (_, vector) in enumerate(pool):
                    dist = min(
                        float(np.linalg.norm(vector - kept))
                        for kept in accepted_units)
                    if dist > best_dist:
                        best_dist = dist
                        best_idx = idx
            else:
                best_idx = 0
            params, vector = pool.pop(best_idx)
            accepted.append(params)
            accepted_units.append(vector)

    n_lhs_backfill = len(accepted) - n_llm_kept
    return {
        "strategy": str(strategy_name),
        "init_points": accepted,
        "init_diversity": compute_init_diversity(
            strategy_name, accepted),
        "n_llm_kept": int(n_llm_kept),
        "n_lhs_backfill": int(n_lhs_backfill),
        "rationale": rationale,
        "raw_valid": bool(raw_valid),
    }
