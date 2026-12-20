# -*- coding: utf-8 -*-
"""Complex-scenario pilot: Calib-BO vs Prior-LGBO on ``strait_blockade``.

Self-contained small pilot on the built-in complex preset ``strait_blockade``
(4 USVs / 1 target / 4 obstacles, B2 + OTTER dynamics) using the offline LHS
calibration archive ``data/calib_complex_B2_otter.json`` (``seeds=(0,1)``,
``n_per=60`` per strategy).

Strict zero-leakage seed split (asserted disjoint):

* offline calibration : ``(0, 1)``
* search evaluation   : ``(2, 3)``
* unseen holdout audit: ``(100, 101, 102, 103, 104)``

Two symmetric cold-start arms (``budget=12``, ``n_init=4``, ``searcher="cbo"``
= constrained BO / EIC, ``racing=True``, identical ``search_seed=0``):

* ``calib_bo``  : Top-1 strategy ranked from the offline calibration
  ``static_report`` via ``api._strategy_priority`` (as in Stage 3 Calib-BO),
  pure LHS + cBO/EIC with no prior/warm start (``prior_prefs=None``).
* ``prior_lgbo``: one upfront ``llambo_warmstart.select_lgbo_prior`` call over
  the distilled zero-raw-table physical profile cards of ``strait_blockade``,
  then the same LHS + cBO/EIC loop with the decaying GP prior mean bias
  (``prior_prefs`` from the LLM decision, ``prior_weight=0.6``,
  ``prior_decay=0.25``).

The optimization loop mirrors ``solver.optimize_strategy`` (BOSearcher cBO/EIC,
per-seed racing pruning, ``solver._tell_searcher`` safety label) but evaluates
candidates through ``sandbox.sim_multi.rollout_map`` instead of the single-map
``sim_env.rollout``.

Run from the ``ship_code`` directory::

    python -m benchmarks.run_complex_lgbo
    python -m benchmarks.run_complex_lgbo --out-json results/pilot_complex_strait_B2.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

from downstream import (
    api,
    diagnose,
    llambo_warmstart,
    solver,
    spec_eval,
    strategies,
)
from llm_client import LLMClient
from sandbox import allocator, map_spec, sim_multi

SCENARIO = "strait_blockade"
EXECUTOR = "otter"
DEFAULT_FIDELITY = "B2"
DEFAULT_BUDGET = 12
DEFAULT_N_INIT = 4
DEFAULT_SEARCHER = "cbo"
DEFAULT_SEARCH_SEED = 0
CALIB_SEEDS = (0, 1)
DEFAULT_SEARCH_ENV_SEEDS = (2, 3)
DEFAULT_HOLDOUT_SEEDS = (100, 101, 102, 103, 104)
DEFAULT_CALIB_JSON = "data/calib_complex_B2_otter.json"
DEFAULT_OUT_JSON = "results/pilot_complex_strait_B2.json"
DEFAULT_T_HORIZON = 150.0
DEFAULT_ALLOC_METHOD = "milp"
PRIOR_WEIGHT = 0.6
PRIOR_DECAY = 0.25
ARM_ORDER = ("calib_bo", "prior_lgbo")
ARM_LABELS = {
    "calib_bo": "Calib-BO",
    "prior_lgbo": "Prior-LGBO",
}


# ----------------------------------------------------------------------
# Built-in representative strait_blockade tasks (Chinese mission texts)
# ----------------------------------------------------------------------
TASKS = (
    {
        "id": "cx_01",
        "title": "常规围捕（零碰撞）",
        "scenario": SCENARIO,
        "text": (
            "海峡通道拦截围捕：四艘无人艇合围一艘横穿海峡的目标。"
            "全程零碰撞排第一，在零碰撞前提下尽快完成围捕，"
            "95 秒内完成捕获，并保持至少 2.5 米的艇间最小距离。"
        ),
        "thresholds": {
            "capture_time": 95.0,
            "min_pair_dist": 2.5,
            "collision_steps": 0.0,
        },
        "priority": ["collision_steps", "capture_time", "min_pair_dist"],
    },
    {
        "id": "cx_02",
        "title": "安全间距优先",
        "scenario": SCENARIO,
        "text": (
            "海峡通道安全防撞优先：围捕横穿海峡的目标时，"
            "零碰撞与足够的安全间距最关键，全程艇间最小距离不得低于 3.5 米；"
            "在保证安全间距的前提下，尽量在 110 秒内完成围捕。"
        ),
        "thresholds": {
            "capture_time": 110.0,
            "min_pair_dist": 3.5,
            "collision_steps": 0.0,
        },
        "priority": ["collision_steps", "min_pair_dist", "capture_time"],
    },
    {
        "id": "cx_03",
        "title": "紧时间 + 队形铺开",
        "scenario": SCENARIO,
        "text": (
            "海峡通道紧时间围捕：四艘无人艇必须在 85 秒内完成对横穿目标的围捕，"
            "同时把合围扇区间隙控制在 240 度以内、尽量均匀铺开队形，"
            "全程保持零碰撞。"
        ),
        "thresholds": {
            "capture_time": 85.0,
            "sector_gap": 240.0,
            "collision_steps": 0.0,
        },
        "priority": ["collision_steps", "capture_time", "sector_gap"],
    },
)


def build_task_specs(task):
    """Build ``(semantic_spec, grounded_spec)`` for one pilot task."""
    if not isinstance(task, dict):
        raise ValueError("task must be a dict")
    raw_thresholds = task.get("thresholds") or {}
    raw_priority = task.get("priority") or []
    if not isinstance(raw_thresholds, dict) or not raw_thresholds:
        raise ValueError("task %r has empty thresholds" % task.get("id"))
    if not isinstance(raw_priority, (list, tuple)) or not raw_priority:
        raise ValueError("task %r has empty priority" % task.get("id"))

    thresholds = {}
    for metric, value in raw_thresholds.items():
        thresholds[str(metric)] = float(value)

    priority = []
    for metric in raw_priority:
        name = str(metric)
        if name not in thresholds:
            raise ValueError(
                "task %r priority metric %r missing from thresholds"
                % (task.get("id"), name))
        if name not in priority:
            priority.append(name)
    for metric in thresholds:
        if metric not in priority:
            priority.append(metric)

    constraints = []
    for metric in priority:
        constraints.append({
            "metric": metric,
            "threshold": float(thresholds[metric]),
            "level": "high" if metric == "collision_steps" else "medium",
        })
    objectives = [
        {"metric": metric} for metric in priority
        if metric != "collision_steps"
    ]
    semantic_spec = {
        "constraints": constraints,
        "objectives": objectives,
        "priority": list(priority),
        "hard_no_collision": True,
    }
    grounded_spec = spec_eval.make_grounded_spec(
        thresholds,
        priority=list(priority),
        objectives=objectives,
        hard_no_collision=True,
    )
    return semantic_spec, grounded_spec


TASK_SPECS = {
    str(task["id"]): build_task_specs(task) for task in TASKS
}


# ----------------------------------------------------------------------
# Small helpers
# ----------------------------------------------------------------------
def _maybe_round(value, ndigits=4):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, ndigits)


def _safe_score(score_fn, metrics):
    try:
        out = float(score_fn(metrics))
    except Exception:
        return 1e12
    if not math.isfinite(out):
        return 1e12
    return float(out)


def _mean_finite(values):
    vals = []
    for value in values:
        if value is None:
            continue
        try:
            v = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(v):
            vals.append(v)
    if not vals:
        return None
    return round(sum(vals) / float(len(vals)), 4)


def _resolve_input_path(path):
    path = str(path)
    if os.path.isabs(path):
        return path
    if os.path.isfile(path):
        return os.path.abspath(path)
    root_candidate = os.path.join(_ROOT_DIR, path)
    if os.path.isfile(root_candidate):
        return os.path.abspath(root_candidate)
    return os.path.abspath(path)


def _resolve_output_path(path):
    path = str(path)
    if os.path.isabs(path):
        return path
    return os.path.abspath(path)


def parse_seed_list(raw, default=None):
    """Parse a comma-separated seed list into ordered unique ints."""
    if raw is None:
        raw = default
    if raw is None:
        return []
    items = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    out = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        try:
            seed = int(text)
        except (TypeError, ValueError):
            raise ValueError("invalid seed %r (expected integer)" % (item,))
        if seed not in out:
            out.append(seed)
    if not out:
        raise ValueError("at least one seed is required")
    return out


def validate_seed_isolation(calib_seeds, search_env_seeds, holdout_seeds):
    """Assert that calibration / search-env / holdout seed sets are disjoint."""
    def _as_set(values, label):
        out = set()
        for value in values or ():
            try:
                out.add(int(value))
            except (TypeError, ValueError):
                raise ValueError("invalid %s seed: %r" % (label, value))
        if not out:
            raise ValueError("%s seed set is empty" % label)
        return out

    calib_set = _as_set(calib_seeds, "calib")
    search_set = _as_set(search_env_seeds, "search_env")
    holdout_set = _as_set(holdout_seeds, "holdout")

    overlaps = []
    calib_search = sorted(calib_set & search_set)
    if calib_search:
        overlaps.append("calib vs search_env: %s" % calib_search)
    calib_holdout = sorted(calib_set & holdout_set)
    if calib_holdout:
        overlaps.append("calib vs holdout: %s" % calib_holdout)
    search_holdout = sorted(search_set & holdout_set)
    if search_holdout:
        overlaps.append("search_env vs holdout: %s" % search_holdout)
    if overlaps:
        raise ValueError("seed isolation violation (%s)" % "; ".join(overlaps))

    # Explicit set-disjointness assertions (the hard zero-leakage guard).
    assert calib_set.isdisjoint(search_set)
    assert calib_set.isdisjoint(holdout_set)
    assert search_set.isdisjoint(holdout_set)
    return True


def load_calib(path=None, fidelity=DEFAULT_FIDELITY, executor=EXECUTOR):
    """Load the offline complex-preset calibration archive."""
    calib_path = _resolve_input_path(path or DEFAULT_CALIB_JSON)
    with open(calib_path, "r", encoding="utf-8") as fh:
        calib = json.load(fh)
    if not isinstance(calib, dict):
        raise ValueError(
            "calibration archive must be a JSON object: %s" % calib_path)
    scenario_block = (calib.get("by_scenario") or {}).get(SCENARIO)
    if not isinstance(scenario_block, dict):
        raise ValueError(
            "calibration archive missing by_scenario[%r]: %s"
            % (SCENARIO, calib_path))
    if str(calib.get("fidelity") or fidelity) != str(fidelity):
        raise ValueError(
            "calibration fidelity mismatch: archive=%r, requested=%r"
            % (calib.get("fidelity"), fidelity))
    if str(calib.get("executor") or executor) != str(executor):
        raise ValueError(
            "calibration executor mismatch: archive=%r, requested=%r"
            % (calib.get("executor"), executor))
    return calib, calib_path


def select_tasks(raw_ids=None):
    """Resolve optional comma-separated task ids against :data:`TASKS`."""
    if raw_ids is None:
        return list(TASKS)
    if isinstance(raw_ids, str):
        tokens = [part.strip() for part in raw_ids.split(",") if part.strip()]
    else:
        tokens = [str(part).strip() for part in raw_ids if str(part).strip()]
    if not tokens:
        raise ValueError("at least one task is required")
    by_id = {str(task["id"]): task for task in TASKS}
    unknown = [tid for tid in tokens if tid not in by_id]
    if unknown:
        raise ValueError(
            "unknown task id(s): %s (available: %s)"
            % (", ".join(unknown), ", ".join(sorted(by_id))))
    out = []
    seen = set()
    for tid in tokens:
        if tid in seen:
            continue
        seen.add(tid)
        out.append(by_id[tid])
    return out


# ----------------------------------------------------------------------
# Sandbox rollout + optimization loop (mirrors solver.optimize_strategy)
# ----------------------------------------------------------------------
def rollout_candidate(spec, allocation, strategy_name, params, fidelity,
                      executor, seed, T=DEFAULT_T_HORIZON,
                      alloc_method=DEFAULT_ALLOC_METHOD):
    """Evaluate one ``(strategy, params)`` candidate on ``strait_blockade``."""
    group_cfg = {"strategy": str(strategy_name), "params": dict(params or {})}
    rollout_multi = getattr(sim_multi, "rollout_multi", None)
    if callable(rollout_multi):
        try:
            return rollout_multi(
                spec, allocation, group_cfg,
                fidelity=fidelity, executor=executor, T=float(T),
                seed=int(seed),
            )
        except TypeError:
            pass
    return sim_multi.rollout_map(
        spec, allocation, group_cfg,
        fidelity=fidelity, executor=executor, T=float(T), seed=int(seed),
        alloc_method=alloc_method,
    )


def optimize_on_rollout_map(
        strategy_name, score_fn, spec, allocation, fidelity=DEFAULT_FIDELITY,
        executor=EXECUTOR, budget=DEFAULT_BUDGET, n_init=DEFAULT_N_INIT,
        search_seed=DEFAULT_SEARCH_SEED,
        eval_seeds=DEFAULT_SEARCH_ENV_SEEDS, searcher=DEFAULT_SEARCHER,
        prior_prefs=None, prior_weight=PRIOR_WEIGHT,
        prior_decay=PRIOR_DECAY, T=DEFAULT_T_HORIZON,
        alloc_method=DEFAULT_ALLOC_METHOD):
    """LHS + cBO/EIC optimization loop identical to ``optimize_strategy``.

    The only difference from ``solver.optimize_strategy`` is the simulator
    backend: candidates are evaluated with ``sandbox.sim_multi.rollout_map``
    on the complex map instead of ``sim_env.rollout``.  Searcher construction
    (``BOSearcher`` with ``constrained=(searcher in cbo/eic)``, ``n_init``,
    ``prior_prefs`` / ``prior_weight`` / ``prior_decay``), per-seed racing
    pruning, ``_tell_searcher`` safety labels and best-point bookkeeping all
    match the reference implementation.
    """
    started = time.perf_counter()
    st = strategies.get_strategy(strategy_name)
    budget = max(0, int(budget))
    mode = str(searcher or DEFAULT_SEARCHER).strip().lower()
    constrained = mode in ("cbo", "eic")
    srch = solver.BOSearcher(
        st,
        budget=budget,
        seed=int(search_seed),
        n_init=int(n_init),
        constrained=bool(constrained),
        prior_prefs=prior_prefs,
        prior_weight=float(prior_weight),
        prior_decay=float(prior_decay),
    )

    seeds = tuple(int(s) for s in (eval_seeds or DEFAULT_SEARCH_ENV_SEEDS))
    if not seeds:
        seeds = tuple(int(s) for s in DEFAULT_SEARCH_ENV_SEEDS)

    best_params = st.clip(st.default())
    best_score = float("inf")
    best_metrics = {}
    history = []
    n_evals = 0
    sim_started = time.perf_counter()

    for it in range(budget):
        params = st.clip(srch.ask())
        bo_debug = dict(getattr(srch, "last_debug", {}) or {})
        rows = []

        if len(seeds) > 1 and math.isfinite(best_score):
            # Seed-0-first racing pruning (same rule as optimize_strategy).
            r0 = rollout_candidate(
                spec, allocation, strategy_name, params, fidelity, executor,
                seeds[0], T=T, alloc_method=alloc_method)
            m0 = solver._aggregate_rollouts([r0])
            try:
                sc0 = float(score_fn(m0))
            except Exception:
                sc0 = 1e12
            if not math.isfinite(sc0):
                sc0 = 1e12

            capture_regress = (
                bool(best_metrics.get("captured", False))
                and not bool(r0.get("captured", False)))
            if sc0 > float(best_score) * 1.45 + 2.0 or capture_regress:
                sc_pen = max(float(sc0), float(best_score) * 1.45 + 2.0)
                solver._tell_searcher(srch, params, sc_pen, metrics=m0)
                n_evals += 1
                history.append({
                    "iteration": it,
                    "params": dict(params),
                    "score": float(sc_pen),
                    "metrics": m0,
                    "seeds": list(seeds),
                    "racing_pruned": True,
                    "bo_debug": dict(bo_debug),
                })
                continue

            rows = [r0]
            for seed in seeds[1:]:
                rows.append(rollout_candidate(
                    spec, allocation, strategy_name, params, fidelity,
                    executor, seed, T=T, alloc_method=alloc_method))
        else:
            for seed in seeds:
                rows.append(rollout_candidate(
                    spec, allocation, strategy_name, params, fidelity,
                    executor, seed, T=T, alloc_method=alloc_method))

        metrics = solver._aggregate_rollouts(rows)
        try:
            sc = float(score_fn(metrics))
        except Exception:
            sc = 1e12
        if not math.isfinite(sc):
            sc = 1e12

        solver._tell_searcher(srch, params, sc, metrics=metrics)
        n_evals += 1
        history.append({
            "iteration": it,
            "params": dict(params),
            "score": float(sc),
            "metrics": metrics,
            "seeds": list(seeds),
            "racing_pruned": False,
            "bo_debug": dict(bo_debug),
        })

        if sc < best_score:
            best_score = float(sc)
            best_params = dict(params)
            best_metrics = metrics

    sim_s = max(0.0, time.perf_counter() - sim_started)
    return {
        "strategy": str(strategy_name),
        "searcher": "cbo" if constrained else mode,
        "best_params": dict(best_params),
        "best_score": float(best_score),
        "best_metrics": dict(best_metrics),
        "n_evals": int(n_evals),
        "history": history,
        "sim_s": round(sim_s, 3),
        "total_s": round(max(0.0, time.perf_counter() - started), 3),
    }


def _compact_bo_trace(history):
    """Flatten optimization history into a compact JSON-friendly trace."""
    trace = []
    for row in history or []:
        if not isinstance(row, dict):
            continue
        metrics = row.get("metrics")
        metrics = metrics if isinstance(metrics, dict) else {}
        try:
            score = float(row.get("score"))
        except (TypeError, ValueError):
            score = None
        if score is not None and not math.isfinite(score):
            score = None
        try:
            coll = float(metrics.get("collision_steps", 0.0))
        except (TypeError, ValueError):
            coll = 0.0
        if not math.isfinite(coll):
            coll = 0.0
        debug = row.get("bo_debug")
        trace.append({
            "it": row.get("iteration"),
            "params": dict(row.get("params") or {}),
            "score": score,
            "captured": bool(metrics.get("captured", False)),
            "coll": coll,
            "racing_pruned": bool(row.get("racing_pruned", False)),
            "debug": dict(debug) if isinstance(debug, dict) else {},
        })
    return trace


# ----------------------------------------------------------------------
# Holdout audit
# ----------------------------------------------------------------------
def verify_holdout(grounded_spec, score_fn, spec, allocation, strategy_name,
                   params, fidelity, executor, holdout_seeds,
                   T=DEFAULT_T_HORIZON, alloc_method=DEFAULT_ALLOC_METHOD):
    """Re-check the selected point seed-by-seed on unseen holdout seeds."""
    started = time.perf_counter()
    rows = []
    per_seed = []
    for seed in holdout_seeds:
        rec = rollout_candidate(
            spec, allocation, strategy_name, params, fidelity, executor,
            int(seed), T=T, alloc_method=alloc_method)
        ok, violations = spec_eval.check_satisfied(rec, grounded_spec)
        per_seed.append({
            "seed": int(seed),
            "passed": bool(ok),
            "captured": bool(rec.get("captured", False)),
            "capture_time": _maybe_round(rec.get("capture_time")),
            "min_pair_dist": _maybe_round(rec.get("min_pair_dist")),
            "sector_gap": _maybe_round(rec.get("sector_gap")),
            "collision_steps": _maybe_round(rec.get("collision_steps")),
            "score": _maybe_round(_safe_score(score_fn, rec), 6),
            "violations": violations,
        })
        rows.append(rec)

    agg_metrics = solver._aggregate_rollouts(rows)
    agg_passed, agg_violations = spec_eval.check_satisfied(
        agg_metrics, grounded_spec)
    holdout_score = _safe_score(score_fn, agg_metrics)

    n_seeds = len(per_seed)
    n_pass = sum(1 for item in per_seed if item.get("passed"))
    n_cap = sum(1 for item in per_seed if item.get("captured"))
    n_col0 = 0
    for item in per_seed:
        coll = item.get("collision_steps")
        if coll is None:
            continue
        try:
            coll = float(coll)
        except (TypeError, ValueError):
            continue
        if math.isfinite(coll) and coll <= 0.0:
            n_col0 += 1

    return {
        "passed": bool(agg_passed),
        "violations": agg_violations,
        "metrics": agg_metrics,
        "score": float(holdout_score),
        "per_seed": per_seed,
        "seed_pass_rate": (
            round(float(n_pass) / float(n_seeds), 6) if n_seeds else None),
        "seed_cap_pct": (
            round(100.0 * n_cap / float(n_seeds), 1) if n_seeds else None),
        "seed_col0_pct": (
            round(100.0 * n_col0 / float(n_seeds), 1) if n_seeds else None),
        "all_seed_col0": bool(n_seeds > 0 and n_col0 == n_seeds),
        "n_passed_seeds": int(n_pass),
        "n_seeds": int(n_seeds),
        "sim_s": round(max(0.0, time.perf_counter() - started), 3),
    }


# ----------------------------------------------------------------------
# Calibration static ranking (Calib-BO Top-1)
# ----------------------------------------------------------------------
def _static_report_summary(static_report):
    if not isinstance(static_report, dict):
        return {}
    by_strategy = {}
    for name, item in (static_report.get("by_strategy") or {}).items():
        if not isinstance(item, dict):
            continue
        by_strategy[str(name)] = {
            "joint_hits": int(item.get("joint_hits", 0) or 0),
            "n_samples": int(item.get("n_samples", 0) or 0),
            "avg_violation": item.get("avg_violation"),
        }
    return {
        "joint_hits": static_report.get("joint_hits"),
        "multi_seed_hits": static_report.get("multi_seed_hits"),
        "has_multi_seed": static_report.get("has_multi_seed"),
        "fragile_feasibility": static_report.get("fragile_feasibility"),
        "total_feasible_samples": static_report.get("total_feasible_samples"),
        "joint_rate": static_report.get("joint_rate"),
        "bottleneck_metric": static_report.get("bottleneck_metric"),
        "bottleneck_gap": static_report.get("bottleneck_gap"),
        "best_strategy_hint": static_report.get("best_strategy_hint"),
        "strategy_hits": dict(static_report.get("strategy_hits") or {}),
        "by_strategy": by_strategy,
    }


def select_calib_top1(static_report, calib, scenario=SCENARIO):
    """Pick the calibration Top-1 strategy exactly like Stage 3 Calib-BO."""
    names = list(strategies.STRATEGY_NAMES)
    try:
        ordered = list(api._strategy_priority(static_report or {}, names))
    except Exception:
        ordered = list(names)
    for name in names:
        if name not in ordered:
            ordered.append(name)
    selected = ordered[0] if ordered else names[0]

    stats = (static_report or {}).get("by_strategy") or {}
    static_hits = {}
    for name in names:
        item = stats.get(name) or {}
        static_hits[name] = int(item.get("joint_hits", 0) or 0)

    scenario_block = ((calib or {}).get("by_scenario") or {}).get(scenario) or {}
    capture_rates = {}
    for name in names:
        item = (scenario_block.get("by_strategy") or {}).get(name) or {}
        try:
            capture_rates[name] = float(item.get("capture_rate", 0.0) or 0.0)
        except (TypeError, ValueError):
            capture_rates[name] = 0.0

    return {
        "selected_strategy": str(selected),
        "strategy_order": [str(name) for name in ordered],
        "selection_method": (
            "api._strategy_priority(static_report="
            "diagnose.check_static_feasibility(grounded_spec, calib, "
            "strait_blockade))"),
        "static_joint_hits": static_hits,
        "calib_capture_rate": capture_rates,
        "note": (
            "static_report feasible_samples are captured calibrations; "
            "joint_hits include the grounded collision_steps<=0 constraint. "
            "calib_capture_rate is recorded for audit."),
    }


# ----------------------------------------------------------------------
# Arms
# ----------------------------------------------------------------------
def run_calib_bo_arm(task, grounded_spec, score_fn, spec, allocation, calib,
                     static_report, fidelity=DEFAULT_FIDELITY,
                     executor=EXECUTOR, budget=DEFAULT_BUDGET,
                     n_init=DEFAULT_N_INIT,
                     search_seed=DEFAULT_SEARCH_SEED,
                     search_env_seeds=DEFAULT_SEARCH_ENV_SEEDS,
                     holdout_seeds=DEFAULT_HOLDOUT_SEEDS,
                     searcher=DEFAULT_SEARCHER, T=DEFAULT_T_HORIZON,
                     alloc_method=DEFAULT_ALLOC_METHOD):
    """Calib-BO cold-start arm: calibration Top-1 + LHS + cBO/EIC."""
    started = time.perf_counter()
    selection = select_calib_top1(static_report, calib, SCENARIO)
    strategy_name = str(selection["selected_strategy"])
    st = strategies.get_strategy(strategy_name)

    opt = optimize_on_rollout_map(
        strategy_name,
        score_fn,
        spec,
        allocation,
        fidelity=fidelity,
        executor=executor,
        budget=budget,
        n_init=n_init,
        search_seed=search_seed,
        eval_seeds=search_env_seeds,
        searcher=searcher,
        prior_prefs=None,
        T=T,
        alloc_method=alloc_method,
    )
    best_params = opt.get("best_params") or st.default()
    holdout = verify_holdout(
        grounded_spec, score_fn, spec, allocation, strategy_name, best_params,
        fidelity, executor, holdout_seeds, T=T, alloc_method=alloc_method)

    return {
        "arm": "calib_bo",
        "label": ARM_LABELS["calib_bo"],
        "strategy": strategy_name,
        "best_params": dict(best_params),
        "best_metrics": dict(opt.get("best_metrics") or {}),
        "search_best_score": opt.get("best_score"),
        "n_search_evals": int(opt.get("n_evals", 0) or 0),
        "bo_trace": _compact_bo_trace(opt.get("history")),
        "prior_prefs": {},
        "prior_strategy_order": [],
        "prior_raw_valid": None,
        "prior_used_fallback": None,
        "n_llm_calls": 0,
        "llm_s": 0.0,
        "selection": selection,
        "holdout_passed": bool(holdout["passed"]),
        "holdout_per_seed": holdout["per_seed"],
        "holdout_metrics": holdout["metrics"],
        "holdout_violations": holdout["violations"],
        "holdout_score": holdout["score"],
        "seed_pass_rate": holdout["seed_pass_rate"],
        "seed_cap_pct": holdout["seed_cap_pct"],
        "seed_col0_pct": holdout["seed_col0_pct"],
        "all_seed_col0": holdout["all_seed_col0"],
        "n_passed_seeds": holdout["n_passed_seeds"],
        "n_holdout_seeds": holdout["n_seeds"],
        "search_sim_s": opt.get("sim_s"),
        "holdout_sim_s": holdout["sim_s"],
        "sim_s": round(
            float(opt.get("sim_s", 0.0) or 0.0)
            + float(holdout["sim_s"] or 0.0), 3),
        "total_s": round(max(0.0, time.perf_counter() - started), 3),
        "task_id": str(task.get("id")),
    }


def run_prior_lgbo_arm(task, semantic_spec, grounded_spec, score_fn, spec,
                       allocation, calib, static_report, client,
                       fidelity=DEFAULT_FIDELITY, executor=EXECUTOR,
                       budget=DEFAULT_BUDGET, n_init=DEFAULT_N_INIT,
                       search_seed=DEFAULT_SEARCH_SEED,
                       search_env_seeds=DEFAULT_SEARCH_ENV_SEEDS,
                       holdout_seeds=DEFAULT_HOLDOUT_SEEDS,
                       searcher=DEFAULT_SEARCHER, T=DEFAULT_T_HORIZON,
                       alloc_method=DEFAULT_ALLOC_METHOD):
    """Prior-LGBO arm: exactly ONE upfront LLM call + cBO/EIC with prior."""
    started = time.perf_counter()
    calls_before = int(getattr(client, "n_calls", 0) or 0)
    cache_before = int(getattr(client, "n_cache_hits", 0) or 0)

    llm_started = time.perf_counter()
    selection = llambo_warmstart.select_lgbo_prior(
        client,
        str(task.get("text") or ""),
        semantic_spec,
        SCENARIO,
        calib=calib,
        grounded_spec=grounded_spec,
        static_report=static_report,
    )
    llm_s = round(max(0.0, time.perf_counter() - llm_started), 3)
    calls_after = int(getattr(client, "n_calls", 0) or 0)
    cache_after = int(getattr(client, "n_cache_hits", 0) or 0)

    if not isinstance(selection, dict):
        selection = {}
    strategy_name = str(selection.get("strategy") or "intercept")
    try:
        st = strategies.get_strategy(strategy_name)
    except Exception:
        strategy_name = "intercept"
        st = strategies.get_strategy(strategy_name)

    raw_prefs = selection.get("region_preferences")
    prior_prefs = dict(raw_prefs) if isinstance(raw_prefs, dict) else {}
    raw_order = selection.get("strategy_order")
    strategy_order = (
        [str(item) for item in raw_order]
        if isinstance(raw_order, (list, tuple)) else [])

    opt = optimize_on_rollout_map(
        strategy_name,
        score_fn,
        spec,
        allocation,
        fidelity=fidelity,
        executor=executor,
        budget=budget,
        n_init=n_init,
        search_seed=search_seed,
        eval_seeds=search_env_seeds,
        searcher=searcher,
        prior_prefs=prior_prefs,
        prior_weight=PRIOR_WEIGHT,
        prior_decay=PRIOR_DECAY,
        T=T,
        alloc_method=alloc_method,
    )
    best_params = opt.get("best_params") or st.default()
    holdout = verify_holdout(
        grounded_spec, score_fn, spec, allocation, strategy_name, best_params,
        fidelity, executor, holdout_seeds, T=T, alloc_method=alloc_method)

    return {
        "arm": "prior_lgbo",
        "label": ARM_LABELS["prior_lgbo"],
        "strategy": strategy_name,
        "best_params": dict(best_params),
        "best_metrics": dict(opt.get("best_metrics") or {}),
        "search_best_score": opt.get("best_score"),
        "n_search_evals": int(opt.get("n_evals", 0) or 0),
        "bo_trace": _compact_bo_trace(opt.get("history")),
        "prior_prefs": dict(prior_prefs),
        "prior_strategy_order": list(strategy_order),
        "prior_raw_valid": bool(selection.get("raw_valid", False)),
        "prior_used_fallback": bool(selection.get("used_fallback", False)),
        "prior_selection": {
            "strategy": strategy_name,
            "strategy_order": list(strategy_order),
            "region_preferences": dict(prior_prefs),
            "raw_valid": bool(selection.get("raw_valid", False)),
            "used_fallback": bool(selection.get("used_fallback", False)),
        },
        "n_llm_calls": 1,
        "llm_network_calls": int(max(0, calls_after - calls_before)),
        "llm_cache_hits": int(max(0, cache_after - cache_before)),
        "llm_s": llm_s,
        "holdout_passed": bool(holdout["passed"]),
        "holdout_per_seed": holdout["per_seed"],
        "holdout_metrics": holdout["metrics"],
        "holdout_violations": holdout["violations"],
        "holdout_score": holdout["score"],
        "seed_pass_rate": holdout["seed_pass_rate"],
        "seed_cap_pct": holdout["seed_cap_pct"],
        "seed_col0_pct": holdout["seed_col0_pct"],
        "all_seed_col0": holdout["all_seed_col0"],
        "n_passed_seeds": holdout["n_passed_seeds"],
        "n_holdout_seeds": holdout["n_seeds"],
        "search_sim_s": opt.get("sim_s"),
        "holdout_sim_s": holdout["sim_s"],
        "sim_s": round(
            float(opt.get("sim_s", 0.0) or 0.0)
            + float(holdout["sim_s"] or 0.0), 3),
        "total_s": round(max(0.0, time.perf_counter() - started), 3),
        "task_id": str(task.get("id")),
    }


# ----------------------------------------------------------------------
# Summaries and tables
# ----------------------------------------------------------------------
def summarize_arm(records):
    """Aggregate one arm's task records into the comparison-table metrics."""
    items = [r for r in (records or []) if isinstance(r, dict)]
    n_tasks = len(items)
    strict_pass_tasks = sum(1 for r in items if r.get("holdout_passed"))
    strict_col0_tasks = sum(1 for r in items if r.get("all_seed_col0"))

    total_seeds = 0
    n_seed_pass = 0
    n_seed_cap = 0
    n_seed_col0 = 0
    for record in items:
        per_seed = record.get("holdout_per_seed")
        if not isinstance(per_seed, list):
            continue
        for row in per_seed:
            if not isinstance(row, dict):
                continue
            total_seeds += 1
            if bool(row.get("passed", False)):
                n_seed_pass += 1
            if bool(row.get("captured", False)):
                n_seed_cap += 1
            coll = row.get("collision_steps")
            if coll is None:
                continue
            try:
                coll = float(coll)
            except (TypeError, ValueError):
                continue
            if math.isfinite(coll) and coll <= 0.0:
                n_seed_col0 += 1

    strategy_names = []
    for record in items:
        name = str(record.get("strategy") or "")
        if name and name not in strategy_names:
            strategy_names.append(name)

    return {
        "n_tasks": n_tasks,
        "n_holdout_seed_rows": total_seeds,
        "strict_5of5_passed_tasks": int(strict_pass_tasks),
        "strict_5of5_col0_tasks": int(strict_col0_tasks),
        "strict_5of5_pass_pct": (
            round(100.0 * strict_pass_tasks / float(n_tasks), 1)
            if n_tasks else 0.0),
        "strict_5of5_col0_pct": (
            round(100.0 * strict_col0_tasks / float(n_tasks), 1)
            if n_tasks else 0.0),
        "seed_pass_rate": (
            round(float(n_seed_pass) / float(total_seeds), 6)
            if total_seeds else None),
        "seed_pass_pct": (
            round(100.0 * n_seed_pass / float(total_seeds), 1)
            if total_seeds else None),
        "seed_cap_pct": (
            round(100.0 * n_seed_cap / float(total_seeds), 1)
            if total_seeds else None),
        "seed_col0_pct": (
            round(100.0 * n_seed_col0 / float(total_seeds), 1)
            if total_seeds else None),
        "n_seed_passed": int(n_seed_pass),
        "n_seed_captured": int(n_seed_cap),
        "n_seed_col0": int(n_seed_col0),
        "strategies": strategy_names,
        "strategy_text": ",".join(strategy_names) if strategy_names else "-",
        "mean_score": _mean_finite(
            [r.get("holdout_score") for r in items]),
        "mean_capture_time": _mean_finite(
            [(r.get("holdout_metrics") or {}).get("capture_time")
             for r in items]),
        "mean_collision_steps": _mean_finite(
            [(r.get("holdout_metrics") or {}).get("collision_steps")
             for r in items]),
        "mean_llm_s": _mean_finite([r.get("llm_s") for r in items]),
        "mean_sim_s": _mean_finite([r.get("sim_s") for r in items]),
        "total_llm_s": round(sum(
            float(r.get("llm_s", 0.0) or 0.0) for r in items), 3),
        "total_sim_s": round(sum(
            float(r.get("sim_s", 0.0) or 0.0) for r in items), 3),
        "llm_calls_logical": int(sum(
            1 for r in items if r.get("arm") == "prior_lgbo")),
        "raw_valid_count": int(sum(
            1 for r in items if r.get("prior_raw_valid"))),
        "used_fallback_count": int(sum(
            1 for r in items if r.get("prior_used_fallback"))),
    }


def _fmt_num(value, spec=".4f"):
    if value is None:
        return "n/a"
    try:
        return format(float(value), spec)
    except (TypeError, ValueError):
        return "n/a"


def _fmt_pct(value):
    if value is None:
        return "n/a"
    try:
        return format(float(value), ".1f") + "%"
    except (TypeError, ValueError):
        return "n/a"


def _fmt_rate_pct(rate):
    if rate is None:
        return "n/a"
    try:
        return format(100.0 * float(rate), ".1f") + "%"
    except (TypeError, ValueError):
        return "n/a"


def print_task_table(task_records, arms=ARM_ORDER,
                     holdout_seeds=DEFAULT_HOLDOUT_SEEDS):
    seed_text = ",".join(str(int(s)) for s in holdout_seeds)
    print("")
    print("=" * 176)
    print(
        "Complex {} pilot | Per-task unseen holdout audit "
        "(holdout_seeds={})".format(SCENARIO, seed_text))
    print("=" * 176)
    header = (
        "{:<8} {:<12} {:>6} {:>10} {:>8} {:>9} {:>10} {:<14} "
        "{:>10} {:>7} {:>7} {:>8} {:>8}")
    print(header.format(
        "Case", "Arm", "5/5", "SeedPass%", "5/5Col0", "SeedCap%",
        "SeedCol0%", "Strategy", "Score", "CapT", "Coll", "LLM(s)",
        "Sim(s)"))
    print("-" * 176)
    for task_record in task_records:
        task_id = str(task_record.get("id"))
        record_map = task_record.get("arms") or {}
        for arm in arms:
            record = record_map.get(arm) or {}
            metrics = record.get("holdout_metrics") or {}
            print(header.format(
                task_id,
                ARM_LABELS.get(arm, arm),
                "PASS" if record.get("holdout_passed") else "FAIL",
                _fmt_rate_pct(record.get("seed_pass_rate")),
                "YES" if record.get("all_seed_col0") else "NO",
                _fmt_pct(record.get("seed_cap_pct")),
                _fmt_pct(record.get("seed_col0_pct")),
                str(record.get("strategy") or "-")[:14],
                _fmt_num(record.get("holdout_score"), ".4f"),
                _fmt_num(metrics.get("capture_time"), ".2f"),
                _fmt_num(metrics.get("collision_steps"), ".2f"),
                _fmt_num(record.get("llm_s"), ".2f"),
                _fmt_num(record.get("sim_s"), ".2f"),
            ))
    print("-" * 176)
    print(
        "5/5 = strict 5-seed conjunction verdict; SeedPass% = single-seed "
        "holdout pass rate; SeedCap%/SeedCol0% = single-seed capture / "
        "zero-collision rates.")


def print_summary_table(summary, arms=ARM_ORDER):
    print("")
    print("=" * 176)
    print(
        "Complex {} pilot | Calib-BO vs Prior-LGBO summary "
        "(3 tasks x 5 unseen holdout seeds)".format(SCENARIO))
    print("=" * 176)
    header = (
        "{:<12} {:>10} {:>10} {:>10} {:>9} {:>10} {:<30} "
        "{:>10} {:>7} {:>7} {:>8} {:>8}")
    print(header.format(
        "Arm", "5/5 Pass%", "SeedPass%", "5/5 Col0%", "SeedCap%",
        "SeedCol0%", "Strategy", "Score", "CapT", "Coll", "LLM(s)",
        "Sim(s)"))
    print("-" * 176)
    for arm in arms:
        item = summary.get(arm) or {}
        print(header.format(
            ARM_LABELS.get(arm, arm),
            _fmt_pct(item.get("strict_5of5_pass_pct")),
            _fmt_rate_pct(item.get("seed_pass_rate")),
            _fmt_pct(item.get("strict_5of5_col0_pct")),
            _fmt_pct(item.get("seed_cap_pct")),
            _fmt_pct(item.get("seed_col0_pct")),
            str(item.get("strategy_text") or "-")[:30],
            _fmt_num(item.get("mean_score"), ".4f"),
            _fmt_num(item.get("mean_capture_time"), ".2f"),
            _fmt_num(item.get("mean_collision_steps"), ".2f"),
            _fmt_num(item.get("mean_llm_s"), ".2f"),
            _fmt_num(item.get("mean_sim_s"), ".2f"),
        ))
    print("-" * 176)
    print(
        "5/5 Pass% / 5/5 Col0% = fraction of tasks whose strict 5-seed "
        "conjunction verdict / zero-collision holds on all holdout seeds.")
    print(
        "SeedPass% / SeedCap% / SeedCol0% = pooled single-seed rates over "
        "3 tasks x 5 holdout seeds (4/5 -> 80.0%).")
    print(
        "Score/CapT/Coll = mean holdout aggregated metrics; LLM(s)/Sim(s) = "
        "mean per task.")


def _save_json(path, payload):
    out_path = _resolve_output_path(path)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
        fh.write("\n")
    return out_path


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Complex strait_blockade pilot: Calib-BO vs Prior-LGBO "
            "(budget=12, n_init=4, cBO/EIC, strict zero-leakage seeds)."))
    parser.add_argument(
        "--fidelity", default=DEFAULT_FIDELITY, choices=("B2", "B3"),
        help="simulation fidelity (default: %s)" % DEFAULT_FIDELITY)
    parser.add_argument(
        "--executor", default=EXECUTOR,
        choices=("ideal", "pid_aw_lpf", "pid_bare", "otter"),
        help="dynamics executor (default: %s)" % EXECUTOR)
    parser.add_argument(
        "--budget", type=int, default=DEFAULT_BUDGET,
        help="search evaluations per task per arm (default: %d)"
        % DEFAULT_BUDGET)
    parser.add_argument(
        "--n-init", dest="n_init", type=int, default=DEFAULT_N_INIT,
        help="initial LHS design points (default: %d)" % DEFAULT_N_INIT)
    parser.add_argument(
        "--searcher", default=DEFAULT_SEARCHER, choices=("cbo", "eic", "bo"),
        help="BO variant (default: %s = constrained BO/EIC)" % DEFAULT_SEARCHER)
    parser.add_argument(
        "--search-seed", dest="search_seed", type=int,
        default=DEFAULT_SEARCH_SEED,
        help="BO RNG seed (default: %d)" % DEFAULT_SEARCH_SEED)
    parser.add_argument(
        "--search-env-seeds", dest="search_env_seeds", default="2,3",
        help="comma-separated search-phase racing seeds (default: 2,3)")
    parser.add_argument(
        "--holdout-seeds", dest="holdout_seeds", default="100,101,102,103,104",
        help="comma-separated unseen holdout seeds (default: 100..104)")
    parser.add_argument(
        "--calib-json", dest="calib_json", default=DEFAULT_CALIB_JSON,
        help="offline complex calibration archive (default: %s)"
        % DEFAULT_CALIB_JSON)
    parser.add_argument(
        "--tasks", default=None,
        help="optional comma-separated task ids (default: all 3 tasks)")
    parser.add_argument(
        "--out-json", dest="out_json", default=DEFAULT_OUT_JSON,
        help="full JSON output path (default: %s)" % DEFAULT_OUT_JSON)
    parser.add_argument(
        "--t-horizon", dest="t_horizon", type=float,
        default=DEFAULT_T_HORIZON,
        help="rollout time horizon in seconds (default: %.0f)"
        % DEFAULT_T_HORIZON)
    parser.add_argument(
        "--alloc-method", dest="alloc_method", default=DEFAULT_ALLOC_METHOD,
        choices=("milp", "hungarian", "greedy"),
        help="task allocation method (default: %s)" % DEFAULT_ALLOC_METHOD)
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        search_env_seeds = parse_seed_list(args.search_env_seeds)
        holdout_seeds = parse_seed_list(args.holdout_seeds)
        tasks = select_tasks(args.tasks)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    if int(args.budget) <= 0:
        parser.error("--budget must be a positive integer")
        return 2
    if int(args.n_init) <= 0:
        parser.error("--n-init must be a positive integer")
        return 2

    workload_started = time.perf_counter()
    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    try:
        calib, calib_path = load_calib(
            args.calib_json, fidelity=args.fidelity, executor=args.executor)
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
        return 2

    try:
        calib_seeds = parse_seed_list(calib.get("seeds") or ())
        validate_seed_isolation(calib_seeds, search_env_seeds, holdout_seeds)
        if set(calib_seeds) != set(CALIB_SEEDS):
            raise ValueError(
                "offline calibration seeds must be %s, got %s"
                % (list(CALIB_SEEDS), calib_seeds))
        # Hard disjointness guard on the canonical split constants as well.
        validate_seed_isolation(
            CALIB_SEEDS, DEFAULT_SEARCH_ENV_SEEDS, DEFAULT_HOLDOUT_SEEDS)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    spec = map_spec.get_preset_map(SCENARIO)
    allocation = allocator.allocate_tasks(
        spec,
        method=str(args.alloc_method),
        dynamics_aware=(str(args.executor) == "otter"),
    )
    if not allocation or not allocation.get("feasible"):
        parser.error(
            "task allocation infeasible on %s: %s"
            % (SCENARIO, (allocation or {}).get("reason")))
        return 2

    try:
        client = LLMClient(temperature=0.0, use_cache=True)
    except Exception as exc:
        parser.error("LLM client unavailable: %s" % exc)
        return 2
    calls_before = int(getattr(client, "n_calls", 0) or 0)
    cache_before = int(getattr(client, "n_cache_hits", 0) or 0)

    ref_scales = api._ref_scales(calib, SCENARIO)
    ref_scales_json = {
        str(key): (list(value) if isinstance(value, (tuple, list)) else value)
        for key, value in (ref_scales or {}).items()
    }

    task_records = []
    for index, task in enumerate(tasks, 1):
        task_id = str(task["id"])
        semantic_spec, grounded_spec = TASK_SPECS[task_id]
        sem_validation = spec_eval.validate_spec(semantic_spec)
        grounded_validation = spec_eval.validate_spec(grounded_spec)
        if not sem_validation.get("valid"):
            raise ValueError(
                "invalid semantic_spec for %s: %s"
                % (task_id, sem_validation.get("errors")))
        if not grounded_validation.get("valid"):
            raise ValueError(
                "invalid grounded_spec for %s: %s"
                % (task_id, grounded_validation.get("errors")))

        score_fn = spec_eval.compile_score(
            grounded_spec, ref_scales=ref_scales)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, SCENARIO)

        print(
            "[{}] task {}/{} {} ({}) | static hint={} hits={} | alloc feasible={} mode={}".format(
                SCENARIO, index, len(tasks), task_id,
                task.get("title") or task_id,
                (static_report or {}).get("best_strategy_hint"),
                (static_report or {}).get("strategy_hits"),
                bool((allocation or {}).get("feasible")),
                (allocation or {}).get("mode")),
            flush=True,
        )

        calib_bo_record = run_calib_bo_arm(
            task, grounded_spec, score_fn, spec, allocation, calib,
            static_report, fidelity=args.fidelity, executor=args.executor,
            budget=int(args.budget), n_init=int(args.n_init),
            search_seed=int(args.search_seed),
            search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, searcher=str(args.searcher),
            T=float(args.t_horizon), alloc_method=str(args.alloc_method))
        print(
            "  Calib-BO  : strategy={} seed_pass={} holdout_passed={} "
            "(5 seeds) sim_s={:.1f}".format(
                calib_bo_record["strategy"],
                calib_bo_record["seed_pass_rate"],
                calib_bo_record["holdout_passed"],
                float(calib_bo_record.get("sim_s", 0.0) or 0.0)),
            flush=True,
        )

        prior_lgbo_record = run_prior_lgbo_arm(
            task, semantic_spec, grounded_spec, score_fn, spec, allocation,
            calib, static_report, client, fidelity=args.fidelity,
            executor=args.executor, budget=int(args.budget),
            n_init=int(args.n_init), search_seed=int(args.search_seed),
            search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, searcher=str(args.searcher),
            T=float(args.t_horizon), alloc_method=str(args.alloc_method))
        print(
            "  Prior-LGBO: strategy={} raw_valid={} fallback={} prefs={} "
            "order={} llm_s={:.2f} seed_pass={} holdout_passed={}".format(
                prior_lgbo_record["strategy"],
                prior_lgbo_record["prior_raw_valid"],
                prior_lgbo_record["prior_used_fallback"],
                prior_lgbo_record["prior_prefs"],
                prior_lgbo_record["prior_strategy_order"],
                float(prior_lgbo_record.get("llm_s", 0.0) or 0.0),
                prior_lgbo_record["seed_pass_rate"],
                prior_lgbo_record["holdout_passed"]),
            flush=True,
        )

        task_records.append({
            "id": task_id,
            "title": task.get("title"),
            "scenario": SCENARIO,
            "text": str(task.get("text") or ""),
            "thresholds": dict(task.get("thresholds") or {}),
            "priority": list(task.get("priority") or []),
            "semantic_spec": semantic_spec,
            "grounded_spec": grounded_spec,
            "validation": {
                "semantic": sem_validation,
                "grounded": grounded_validation,
            },
            "static_report_summary": _static_report_summary(static_report),
            "calib_selection": calib_bo_record.get("selection") or {},
            "arms": {
                "calib_bo": calib_bo_record,
                "prior_lgbo": prior_lgbo_record,
            },
        })

    summary = {}
    for arm in ARM_ORDER:
        arm_records = [
            (task_record.get("arms") or {}).get(arm)
            for task_record in task_records
        ]
        summary[arm] = summarize_arm(arm_records)

    print_task_table(task_records, arms=ARM_ORDER,
                     holdout_seeds=holdout_seeds)
    print_summary_table(summary, arms=ARM_ORDER)

    output = {
        "meta": {
            "benchmark": "run_complex_lgbo",
            "generated_at": generated_at,
            "scenario": SCENARIO,
            "fidelity": str(args.fidelity),
            "executor": str(args.executor),
            "budget": int(args.budget),
            "n_init": int(args.n_init),
            "searcher": str(args.searcher),
            "search_seed": int(args.search_seed),
            "calib_seeds": list(calib_seeds),
            "search_env_seeds": list(search_env_seeds),
            "holdout_seeds": list(holdout_seeds),
            "seed_isolation_valid": True,
            "seed_sets": {
                "calib": list(calib_seeds),
                "search_env": list(search_env_seeds),
                "holdout": list(holdout_seeds),
            },
            "calib_path": calib_path,
            "calib_n_per_strategy": calib.get("n_samples_per_strategy"),
            "calib_strategies": list(calib.get("strategies") or []),
            "calib_scenarios": list(calib.get("scenarios") or []),
            "out_json": _resolve_output_path(args.out_json),
            "t_horizon": float(args.t_horizon),
            "alloc_method": str(args.alloc_method),
            "prior_weight": PRIOR_WEIGHT,
            "prior_decay": PRIOR_DECAY,
            "task_ids": [str(task["id"]) for task in tasks],
            "map": {
                "preset": SCENARIO,
                "name": spec.get("name"),
                "n_usvs": len(spec.get("usvs") or []),
                "n_targets": len(spec.get("targets") or []),
                "n_obstacles": len(spec.get("obstacles") or []),
                "allocation_feasible": bool(
                    (allocation or {}).get("feasible")),
                "allocation_mode": (allocation or {}).get("mode"),
                "allocation_method": (allocation or {}).get("method"),
            },
            "ref_scales": ref_scales_json,
            "llm": {
                "model": getattr(client, "model", None),
                "temperature": getattr(client, "temperature", None),
                "use_cache": getattr(client, "use_cache", None),
                "network_calls": int(
                    getattr(client, "n_calls", 0) - calls_before),
                "cache_hits": int(
                    getattr(client, "n_cache_hits", 0) - cache_before),
                "total_latency_s": round(
                    float(getattr(client, "total_latency_s", 0.0) or 0.0),
                    3),
            },
        },
        "tasks": {
            str(task_record["id"]): task_record
            for task_record in task_records
        },
        "summary": summary,
    }
    output["meta"]["wall_s"] = round(
        time.perf_counter() - workload_started, 3)

    out_path = _save_json(args.out_json, output)
    print("")
    print("=" * 126)
    print("Full debug JSON -> {}".format(out_path))
    print("=" * 126)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
