# -*- coding: utf-8 -*-
"""Stage 3 OTTER benchmark: eight budget-aligned strategy-selection arms.

The script is self-contained inside ``ship_code`` (standard library only plus
modules from this repository).  It intentionally keeps the pipeline run,
search budget and final verification accounting separate:

* the upstream pipeline is executed exactly once per (case, fidelity);
* each search arm spends exactly ``--budget`` simulator evaluations, never
  including final verification rollouts;
* all search arms race ``eval_seeds=(0, 1)`` so no arm can overfit seed 0;
* the selected best point is re-checked on ``eval_seeds=(0, 1)``.

Run from the ``ship_code`` directory::

    python -m benchmarks.run_stage3_otter
    python -m benchmarks.run_stage3_otter --mode full --budget 12 \
        --fidelities B2,B3 --out-json results/stage3_otter.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import random
import time
from collections import Counter

from benchmarks import e4_dataset
from downstream import (
    api,
    diagnose,
    grounder,
    llambo_warmstart,
    sim_env,
    solver,
    spec_eval,
    strategies,
)
from llm_client import LLMClient
from upstream import grounding_gate, pipeline


PILOT_IDS = (
    "std_01",
    "std_02",
    "std_03",
    "std_05",
    "std_08",
    "std_09",
)

# Six pilot cases plus six additional clear cases that cover the priority and
# numeric-unit buckets (and all three scenarios).  All 12 are clear in B2/B3.
FULL_IDS = PILOT_IDS + (
    "prio_01",
    "prio_02",
    "prio_03",
    "num_01",
    "num_03",
    "num_05",
)

# Balanced 18-case rigor mode: 6 standard + 6 priority + 6 numeric-unit cases.
RIGOR18_IDS = (
    "std_01", "std_02", "std_03", "std_04", "std_05", "std_06",
    "prio_01", "prio_02", "prio_03", "prio_04", "prio_05", "prio_06",
    "num_01", "num_02", "num_03", "num_04", "num_05", "num_07",
)

# Fast six-case probe covering all scenarios and priority/numeric buckets.
DEV6_IDS = ("std_01", "std_02", "std_03", "prio_01", "prio_02", "num_02")

ARM_ORDER = ("random_all", "bo_all", "prior_lgbo",
             "mf_labo", "prior_mf_labo",
             "calib_bo", "calib_warm_bo",
             "calib_llambo_divwarm", "llm_blind",
             "calib_llambo", "calib_llambo_iter", "calib_sh_cbo",
             "apf_bo", "single_agent_e2e", "hybrid_llambo",
             "calib_ucb_cbo", "hybrid_llambo_ucb")
ARM_LABELS = {
    "random_all": "Random-All",
    "bo_all": "BO-All",
    "prior_lgbo": "Prior-LGBO",
    "mf_labo": "MF-LABO",
    "prior_mf_labo": "Prior-MF-LABO",
    "calib_bo": "Calib-BO",
    "calib_warm_bo": "Calib-WarmBO",
    "calib_llambo_divwarm": "Calib-LLAMBO-DivWarm",
    "llm_blind": "LLM-Blind",
    "calib_llambo": "Calib-LLAMBO",
    "calib_llambo_iter": "Calib-LLAMBO-Iter",
    "calib_sh_cbo": "Calib-SH-CBO",
    "apf_bo": "APF-BO",
    "single_agent_e2e": "SingleAgent-E2E",
    "hybrid_llambo": "Hybrid-LLAMBO",
    "calib_ucb_cbo": "Calib-UCB-CBO",
    "hybrid_llambo_ucb": "Hybrid-LLAMBO-UCB",
}
ARM_BUDGET_GROUP = {
    "random_all": "cold_start",
    "apf_bo": "cold_start",
    "bo_all": "cold_start",
    "prior_lgbo": "cold_start",
    "mf_labo": "cold_start",
    "prior_mf_labo": "cold_start",
    "calib_bo": "cold_start",
    "calib_llambo_divwarm": "cold_start",
    "llm_blind": "cold_start",
    "single_agent_e2e": "cold_start",
    "hybrid_llambo": "cold_start",
    "calib_ucb_cbo": "cold_start",
    "hybrid_llambo_ucb": "cold_start",
    "calib_warm_bo": "offline_calib_warmstart",
    "calib_sh_cbo": "offline_calib_warmstart",
    "calib_llambo": "offline_calib_warmstart",
    "calib_llambo_iter": "offline_calib_warmstart",
}
_PAIRED_COMPARISONS = (
    ("calib_llambo_iter", "calib_warm_bo"),
    ("calib_llambo_iter", "calib_bo"),
    ("calib_sh_cbo", "calib_bo"),
    ("calib_warm_bo", "apf_bo"),
    ("calib_llambo_iter", "single_agent_e2e"),
    ("hybrid_llambo", "calib_bo"),
    ("calib_llambo_divwarm", "calib_bo"),
    ("hybrid_llambo_ucb", "calib_ucb_cbo"),
    ("hybrid_llambo_ucb", "calib_bo"),
    ("prior_lgbo", "calib_bo"),
    ("prior_lgbo", "hybrid_llambo"),
    ("mf_labo", "calib_bo"),
    ("prior_mf_labo", "calib_bo"),
    ("prior_mf_labo", "prior_lgbo"),
)

_EXECUTOR = "otter"
_SEARCH_SEED = 0
_EVAL_SEEDS = (0, 1)
_DEFAULT_SEARCH_ENV_SEEDS = (2, 3)
_DEFAULT_HOLDOUT_SEEDS = (100, 101, 102, 103, 104)
_METRICS = ("capture_time", "min_pair_dist", "sector_gap", "collision_steps")


# ----------------------------------------------------------------------
# CLI and case selection
# ----------------------------------------------------------------------
def _fidelity_list(raw):
    """Parse and validate a comma-separated fidelity list."""
    items = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    out = []
    for item in items:
        fid = str(item).strip().upper()
        if not fid:
            continue
        if fid not in ("B2", "B3"):
            raise ValueError("unsupported fidelity %r (expected B2 or B3)" % item)
        if fid not in out:
            out.append(fid)
    if not out:
        raise ValueError("at least one fidelity is required")
    return out


def _seed_list(raw):
    """Parse and validate a comma-separated search-seed list."""
    items = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    out = []
    for item in items:
        text = str(item).strip()
        if not text:
            continue
        try:
            seed = int(text)
        except (TypeError, ValueError):
            raise ValueError(
                "invalid search seed %r (expected an integer)" % item)
        if seed not in out:
            out.append(seed)
    if not out:
        raise ValueError("at least one search seed is required")
    return out


def _resolve_seed_tuple(seeds, default):
    """Resolve an optional seed sequence to an ordered, de-duplicated tuple."""
    source = default if seeds is None else seeds
    out = []
    for seed in source or ():
        try:
            value = int(seed)
        except (TypeError, ValueError):
            continue
        if value not in out:
            out.append(value)
    if not out:
        out = [int(s) for s in default]
    return tuple(out)


def validate_seed_splits(calib_seeds, search_env_seeds, holdout_seeds,
                         allow_overlap=False):
    """Validate that calibration, search-env and holdout seed sets are disjoint."""
    if allow_overlap:
        return True

    def _as_set(values):
        out = set()
        for value in values or ():
            try:
                out.add(int(value))
            except (TypeError, ValueError):
                continue
        return out

    groups = (
        ("calib", _as_set(calib_seeds)),
        ("search_env", _as_set(search_env_seeds)),
        ("holdout", _as_set(holdout_seeds)),
    )
    overlaps = []
    for index, (name_a, set_a) in enumerate(groups):
        for name_b, set_b in groups[index + 1:]:
            common = sorted(set_a & set_b)
            if common:
                overlaps.append("{} vs {}: {}".format(
                    name_a, name_b, ",".join(str(v) for v in common)))
    if overlaps:
        raise ValueError(
            "seed split overlap detected ({})".format("; ".join(overlaps)))
    return True


def _resolve_arms(arms):
    """Return selected arm keys in canonical ARM_ORDER order."""
    if not arms:
        return list(ARM_ORDER)
    if isinstance(arms, str):
        keys = [part.strip() for part in arms.split(",") if part.strip()]
    else:
        keys = [str(part).strip() for part in arms if str(part).strip()]
    chosen = set(keys)
    return [arm for arm in ARM_ORDER if arm in chosen]


def _arm_list(raw):
    """Parse and validate an optional comma-separated arm-key list."""
    if raw is None:
        return list(ARM_ORDER)
    items = raw if isinstance(raw, (list, tuple)) else str(raw).split(",")
    requested = []
    for item in items:
        key = str(item).strip()
        if not key:
            continue
        if key not in ARM_ORDER:
            raise ValueError(
                "unknown arm %r (expected one of: %s)"
                % (item, ", ".join(ARM_ORDER)))
        if key not in requested:
            requested.append(key)
    if not requested:
        raise ValueError("at least one arm is required")
    return _resolve_arms(requested)


def _select_cases(mode):
    by_id = {str(c.get("id")): c for c in e4_dataset.E4_CASES}
    if mode == "rigor18":
        ids = RIGOR18_IDS
    elif mode == "full":
        ids = FULL_IDS
    elif mode == "dev6":
        ids = DEV6_IDS
    else:
        ids = PILOT_IDS
    missing = [cid for cid in ids if cid not in by_id]
    if missing:
        raise ValueError("E4_CASES is missing ids: %s" % ", ".join(missing))
    cases = [by_id[cid] for cid in ids]
    if mode in ("full", "rigor18"):
        not_clear = [
            c["id"] for c in cases
            if c.get("gold_b2") != "clear" or c.get("gold_b3") != "clear"
        ]
        if not_clear:
            raise ValueError(
                "{} mode must select clear B2/B3 cases only: {}".format(
                    mode, ", ".join(not_clear)))
    return cases


def _non_negative_int(raw):
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("expected an integer, got %r" % raw)
    if value < 0:
        raise argparse.ArgumentTypeError("budget must be >= 0")
    return value


# ----------------------------------------------------------------------
# Rigor statistics (stdlib only; no external dependencies)
# ----------------------------------------------------------------------
def wilson_ci(k, n, z=1.959963984540054):
    """Return the Wilson 95% interval for k/n as (lo_pct, hi_pct)."""
    if n <= 0:
        return (0.0, 0.0)
    if k < 0 or k > n:
        raise ValueError("k must be in [0, n]: k={}, n={}".format(k, n))
    p = float(k) / float(n)
    z2 = z * z
    denominator = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denominator
    margin = (
        z
        * math.sqrt(max(
            0.0,
            (p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n),
        ))
        / denominator
    )
    lower = max(0.0, min(1.0, center - margin))
    upper = max(0.0, min(1.0, center + margin))
    if lower > upper:
        lower, upper = upper, lower
    return (lower * 100.0, upper * 100.0)


def mcnemar_exact_p(a_flags, b_flags):
    """Exact two-sided McNemar p-value on the discordant pairs."""
    n01 = 0
    n10 = 0
    for a, b in zip(list(a_flags or []), list(b_flags or [])):
        a_bool = bool(a)
        b_bool = bool(b)
        if not a_bool and b_bool:
            n01 += 1
        elif a_bool and not b_bool:
            n10 += 1
    n = n01 + n10
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, i) for i in range(min(n01, n10) + 1))
    p_value = 2.0 * tail * (0.5 ** n)
    return float(min(1.0, p_value))


def paired_bootstrap_ci(a_vals, b_vals, n_boot=1000, seed=42):
    """Return (mean_diff, ci_lo, ci_hi) for paired a-b bootstrap 95% CI."""
    diffs = []
    for a, b in zip(list(a_vals or []), list(b_vals or [])):
        try:
            a_val = float(a)
            b_val = float(b)
        except (TypeError, ValueError):
            continue
        if math.isfinite(a_val) and math.isfinite(b_val):
            diffs.append(a_val - b_val)
    if not diffs:
        return (0.0, 0.0, 0.0)
    n = len(diffs)
    mean_diff = sum(diffs) / float(n)
    rng = random.Random(int(seed))
    boots = []
    for _ in range(max(1, int(n_boot))):
        total = 0.0
        for _ in range(n):
            total += diffs[rng.randrange(n)]
        boots.append(total / float(n))
    boots.sort()

    def _quantile(q):
        if len(boots) == 1:
            return boots[0]
        pos = (len(boots) - 1) * q
        lo_idx = int(math.floor(pos))
        hi_idx = int(math.ceil(pos))
        if lo_idx == hi_idx:
            return boots[lo_idx]
        frac = pos - float(lo_idx)
        return boots[lo_idx] * (1.0 - frac) + boots[hi_idx] * frac

    ci_lo = min(_quantile(0.025), mean_diff)
    ci_hi = max(_quantile(0.975), mean_diff)
    return (float(mean_diff), float(ci_lo), float(ci_hi))


def _is_switch_on(value):
    return str(value).strip().lower() in ("on", "true", "1", "yes")


# ----------------------------------------------------------------------
# Small numeric / result helpers
# ----------------------------------------------------------------------
def _maybe_round(value, ndigits=4):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(out):
        return None
    return round(out, ndigits)


def _compact_per_seed(rows, seeds=None):
    """Compact per-seed holdout rows for JSON storage."""
    seed_list = list(seeds or ())
    compact = []
    for index, row in enumerate(rows or []):
        if not isinstance(row, dict):
            continue
        seed = row.get("seed")
        if seed is None:
            seed = seed_list[index] if index < len(seed_list) else index
        try:
            seed = int(seed)
        except (TypeError, ValueError):
            seed = index
        compact.append({
            "seed": seed,
            "passed": bool(row.get("passed", False)),
            "captured": bool(row.get("captured", False)),
            "capture_time": _maybe_round(row.get("capture_time")),
            "min_pair_dist": _maybe_round(row.get("min_pair_dist")),
            "sector_gap": _maybe_round(row.get("sector_gap")),
            "collision_steps": _maybe_round(row.get("collision_steps")),
        })
    return compact


def _safe_score(score_fn, metrics):
    try:
        out = float(score_fn(metrics))
    except Exception:
        return 1e12
    if not math.isfinite(out):
        return 1e12
    return out


def _split_budget(total, n):
    """Split ``total`` as evenly as possible, remainder to the first shares."""
    total = max(0, int(total))
    n = max(1, int(n))
    base, remainder = divmod(total, n)
    return [base + (1 if i < remainder else 0) for i in range(n)]


def _evaluate_single_seed(metrics, grounded_spec):
    """Evaluate one single-seed rollout against the grounded spec.

    Uses ``spec_eval.evaluate_spec`` when available; otherwise falls back to
    ``spec_eval.check_satisfied``, the exact predicate used by the aggregate
    verdict, so per-seed pass matches the aggregate hard-constraint contract.
    """
    evaluator = getattr(spec_eval, "evaluate_spec", None)
    if callable(evaluator):
        try:
            ev = evaluator(metrics, grounded_spec)
            if isinstance(ev, dict):
                return bool(ev.get("passed", False))
        except Exception:
            pass
    try:
        ok, _violations = spec_eval.check_satisfied(metrics, grounded_spec)
    except Exception:
        return False
    return bool(ok)


def _verify_candidate(scenario, params, strategy, fidelity, seeds,
                      grounded_spec, score_fn):
    """Aggregate rollouts and check all hard constraints."""
    metrics, rows = api._aggregate(
        scenario,
        tuple(int(s) for s in seeds),
        params,
        strategy,
        fidelity,
        _EXECUTOR,
        None,
    )
    passed, violations = spec_eval.check_satisfied(metrics, grounded_spec)
    per_seed = []
    for row in rows or []:
        if not isinstance(row, dict):
            continue
        seed_row = dict(row)
        seed_row["passed"] = _evaluate_single_seed(seed_row, grounded_spec)
        per_seed.append(seed_row)
    return {
        "params": dict(params or {}),
        "strategy": str(strategy),
        "metrics": metrics,
        "per_seed": per_seed,
        "seeds": [int(s) for s in (seeds or ())],
        "passed": bool(passed),
        "violations": violations,
        "score": _safe_score(score_fn, metrics),
    }


def _best_candidate(candidates):
    """Pick the best candidate dict from a non-empty list.

    Ranking order: hard-constraint satisfaction first, then capture, then the
    lowest (best) score.  Every call site treats the result as a candidate
    record (``strategy``/``passed``/``score``/``metrics``/``violations``/...).
    """
    pool = [c for c in (candidates or []) if isinstance(c, dict)]
    if not pool:
        raise ValueError("_best_candidate requires a non-empty candidate list")
    return min(pool, key=lambda c: (
        0 if bool(c.get("passed")) else 1,
        0 if bool((c.get("metrics") or {}).get("captured")) else 1,
        api._safe_float(c.get("score"), 1e12),
    ))


def _candidate_from_optimize_result(result, strategy, grounded_spec, score_fn):
    """Build a search-phase candidate from an optimize_strategy result."""
    metrics = dict((result or {}).get("best_metrics") or {})
    passed, violations = spec_eval.check_satisfied(metrics, grounded_spec)
    return {
        "params": dict((result or {}).get("best_params") or {}),
        "strategy": str(strategy),
        "metrics": metrics,
        "per_seed": [],
        "passed": bool(passed),
        "violations": violations,
        "score": _safe_score(score_fn, metrics),
    }


def _candidate_from_rows(params, strategy, grounded_spec, score_fn, rows,
                         score_override=None, racing_pruned=False,
                         seeds=None):
    """Build one candidate record from already-executed rollout rows."""
    metrics = solver._aggregate_rollouts(rows)
    passed, violations = spec_eval.check_satisfied(metrics, grounded_spec)
    if score_override is None:
        score = _safe_score(score_fn, metrics)
    else:
        try:
            score = float(score_override)
        except (TypeError, ValueError):
            score = 1e12
        if not math.isfinite(score):
            score = 1e12
    return {
        "params": dict(params or {}),
        "strategy": str(strategy),
        "metrics": metrics,
        "per_seed": list(rows),
        "passed": bool(passed),
        "violations": violations,
        "score": score,
        "racing_pruned": bool(racing_pruned),
        "seeds": list(seeds or ()),
    }


def _evaluate_candidate_racing(scenario, params, strategy, fidelity, seeds,
                               grounded_spec, score_fn, best_score=1e12):
    """Evaluate one point with seed-0-first racing on ``eval_seeds``.

    Seed 0 is always executed.  Seed 1 (and any later seed) is skipped when the
    first seed was not captured or when its score is more than twice the best
    score seen so far (and that best score is below the ``1e9`` sentinel).  A
    pruned candidate receives a penalty score so it cannot displace a fully
    evaluated good point.
    """
    seed_list = tuple(
        int(s) for s in (seeds or _DEFAULT_SEARCH_ENV_SEEDS))
    if not seed_list:
        seed_list = tuple(int(s) for s in _DEFAULT_SEARCH_ENV_SEEDS)
    params = dict(params or {})

    rows = [sim_env.rollout(
        scenario, seed_list[0], params, strategy=strategy,
        fidelity=fidelity, executor=_EXECUTOR, ctrl_params=None)]
    first_metrics = solver._aggregate_rollouts(rows)
    first_score = _safe_score(score_fn, first_metrics)

    try:
        best = float(best_score)
    except (TypeError, ValueError):
        best = 1e12
    if not math.isfinite(best):
        best = 1e12

    first_captured = bool(rows[0].get("captured", False))
    too_slow = (first_captured and best < 1e9 and
                first_score > 2.0 * best)
    if not first_captured or too_slow:
        if not first_captured:
            penalty = max(float(first_score), 1e12)
        else:
            penalty = max(float(first_score), 2.0 * best)
        return _candidate_from_rows(
            params, strategy, grounded_spec, score_fn, rows,
            score_override=penalty, racing_pruned=True, seeds=seed_list)

    for seed in seed_list[1:]:
        rows.append(sim_env.rollout(
            scenario, seed, params, strategy=strategy,
            fidelity=fidelity, executor=_EXECUTOR, ctrl_params=None))
    return _candidate_from_rows(
        params, strategy, grounded_spec, score_fn, rows,
        score_override=None, racing_pruned=False, seeds=seed_list)


def _fill_random_points(strategy_name, points, k, seed):
    """Clip ``points`` to ``k`` slots, filling any shortfall with RandomSearcher."""
    try:
        limit = max(0, int(k))
    except (TypeError, ValueError):
        limit = 0
    if limit <= 0:
        return []
    st = strategies.get_strategy(strategy_name)
    out = []
    for point in list(points or []):
        if len(out) >= limit:
            break
        if not isinstance(point, dict):
            continue
        try:
            out.append(st.clip(point))
        except Exception:
            continue
    remaining = limit - len(out)
    if remaining > 0:
        random_searcher = solver.RandomSearcher(
            st, budget=remaining, seed=int(seed))
        for _ in range(remaining):
            out.append(st.clip(random_searcher.ask()))
    return out


def _bo_debug_trace(history):
    """Flatten ``result["history"]`` into the lightweight per-iteration trace."""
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
            "score": score,
            "captured": bool(metrics.get("captured", False)),
            "coll": coll,
            "debug": dict(debug) if isinstance(debug, dict) else {},
        })
    return trace


def _trace_llm_pick_counts(trace):
    """Count LLM picks over steps where ``n_llm_cand > 0`` in a bo_trace."""
    n_llm_cand_steps = 0
    n_llm_picks = 0
    for item in trace or []:
        if not isinstance(item, dict):
            continue
        debug = item.get("debug")
        debug = debug if isinstance(debug, dict) else {}
        try:
            n_llm = int(debug.get("n_llm_cand", 0) or 0)
        except (TypeError, ValueError):
            n_llm = 0
        if n_llm > 0:
            n_llm_cand_steps += 1
            if str(debug.get("picked_source")) == "llm":
                n_llm_picks += 1
    return int(n_llm_picks), int(n_llm_cand_steps)


def _bo_trace_summary(trace):
    """Convergence / GP-health summary derived from one arm's ``bo_trace``."""
    items = [t for t in (trace or []) if isinstance(t, dict)]
    first_safe = None
    n_safe = 0
    n_eic = 0
    n_gp_steps = 0
    p_vals = []
    ls_vals = []
    for index, item in enumerate(items, 1):
        debug = item.get("debug")
        debug = debug if isinstance(debug, dict) else {}
        try:
            coll = float(item.get("coll", 0.0))
        except (TypeError, ValueError):
            coll = 0.0
        safe = bool(item.get("captured")) and coll <= 0.0
        if safe:
            n_safe += 1
            if first_safe is None:
                first_safe = index
        phase = str(debug.get("phase"))
        if phase == "gp_eic":
            n_eic += 1
        if phase in ("gp_eic", "gp_feas"):
            n_gp_steps += 1
        try:
            p_safe = float(debug.get("p_safe"))
        except (TypeError, ValueError):
            p_safe = None
        if p_safe is not None and math.isfinite(p_safe):
            p_vals.append(p_safe)
        try:
            ls_mean = float(debug.get("ls_mean"))
        except (TypeError, ValueError):
            ls_mean = None
        if ls_mean is not None and math.isfinite(ls_mean):
            ls_vals.append(ls_mean)
    n_llm_picks, n_llm_cand_steps = _trace_llm_pick_counts(trace)
    return {
        "first_safe_eval": first_safe,
        "n_safe_evals": int(n_safe),
        "n_eic_steps": int(n_eic),
        "llm_pick_rate": (
            round(float(n_llm_picks) / float(n_llm_cand_steps), 6)
            if n_llm_cand_steps > 0 else None),
        "mean_p_safe": (
            round(sum(p_vals) / float(len(p_vals)), 6) if p_vals else None),
        "mean_ls": (
            round(sum(ls_vals) / float(len(ls_vals)), 6) if ls_vals else None),
    }


def _with_bo_trace(record, trace):
    """Attach the rich BO trace plus its summary to one arm record."""
    record["bo_trace"] = list(trace or [])
    record["bo_trace_summary"] = _bo_trace_summary(record["bo_trace"])
    return record


def _relaxed_pass(record, semantic_spec, calib, scenario):
    """1-round priority-relaxed pass check (zero extra simulation)."""
    if not isinstance(record, dict) or record.get("error"):
        return False
    if record.get("passed"):
        return True
    metrics = record.get("metrics")
    if not isinstance(metrics, dict) or not metrics:
        return False
    violations = record.get("violations") or []
    if not isinstance(violations, (list, tuple)) or not violations:
        return False

    stuck = None
    for violation in violations:
        if not isinstance(violation, dict):
            continue
        metric = violation.get("metric")
        if metric and str(metric) not in ("captured", "collision_steps"):
            stuck = str(metric)
            break
    if stuck is None:
        first = violations[0]
        if isinstance(first, dict) and first.get("metric"):
            stuck = str(first.get("metric"))
    if not stuck:
        return False

    try:
        relaxed = grounder.relax_spec(semantic_spec, stuck)
    except Exception:
        return False
    if not isinstance(relaxed, dict) or not relaxed.get("relaxed"):
        return False
    try:
        regrounded = grounder.ground_by_rules(
            relaxed.get("spec"), calib, scenario)
    except Exception:
        return False
    relaxed_gs = (regrounded or {}).get("grounded_spec") or {}
    if not isinstance(relaxed_gs, dict) or not relaxed_gs:
        return False
    try:
        ok, _ = spec_eval.check_satisfied(metrics, relaxed_gs)
    except Exception:
        return False
    return bool(ok)


def _arm_record(candidate, strategy, n_search_evals, started,
                llm_s=0.0, sim_started=None, sim_s=None, holdout_seeds=None):
    ended = time.perf_counter()
    if sim_started is None:
        sim_started = started
    metrics = candidate.get("metrics") or {}
    if sim_s is None:
        sim_s = max(0.0, ended - float(sim_started))
    seed_list = candidate.get("seeds") or holdout_seeds or ()
    record = {
        "passed": bool(candidate.get("passed")),
        "captured": bool(metrics.get("captured", False)),
        "strategy": str(strategy),
        "n_search_evals": int(n_search_evals),
        "llm_s": round(float(llm_s), 3),
        "sim_s": round(float(sim_s), 3),
        "total_s": round(max(0.0, ended - float(started)), 3),
        "capture_time": _maybe_round(metrics.get("capture_time")),
        "min_pair_dist": _maybe_round(metrics.get("min_pair_dist")),
        "sector_gap": _maybe_round(metrics.get("sector_gap")),
        "collision_steps": _maybe_round(metrics.get("collision_steps")),
        "best_score": _maybe_round(candidate.get("score"), 6),
        "n_violations": len(candidate.get("violations") or []),
        "violations": list(candidate.get("violations") or []),
        "metrics": dict(metrics),
        "params": dict(candidate.get("params") or {}),
        "holdout_per_seed": _compact_per_seed(
            candidate.get("per_seed") or [], seed_list),
        "switched_strategy": False,
    }
    record["bo_trace"] = []
    record["bo_trace_summary"] = _bo_trace_summary([])
    return record


def _error_record(message, strategy=None, started=None, llm_s=0.0,
                  sim_started=None):
    ended = time.perf_counter()
    if started is None:
        started = ended
    if sim_started is None:
        sim_started = started
    return {
        "passed": False,
        "captured": False,
        "strategy": strategy,
        "n_search_evals": 0,
        "llm_s": round(float(llm_s), 3),
        "sim_s": round(max(0.0, ended - float(sim_started)), 3),
        "total_s": round(max(0.0, ended - float(started)), 3),
        "capture_time": None,
        "min_pair_dist": None,
        "sector_gap": None,
        "collision_steps": None,
        "best_score": None,
        "n_violations": 0,
        "violations": [],
        "metrics": {},
        "params": {},
        "error": str(message),
        "holdout_per_seed": [],
        "switched_strategy": False,
        "bo_trace": [],
        "bo_trace_summary": _bo_trace_summary([]),
    }


def _history_safe_count(history):
    count = 0
    for row in history or []:
        if not isinstance(row, dict):
            continue
        if solver._metrics_safe(row.get("metrics") or {}):
            count += 1
    return count


def _history_warm_observations(history):
    observations = []
    for row in history or []:
        if not isinstance(row, dict):
            continue
        params = row.get("params")
        if not isinstance(params, dict):
            continue
        try:
            score = float(row.get("score"))
        except (TypeError, ValueError):
            continue
        if not math.isfinite(score):
            continue
        observations.append((
            dict(params),
            score,
            solver._metrics_safe(row.get("metrics") or {}),
        ))
    return observations


def _runner_up_strategy(static_report, current_strategy):
    try:
        ordered = api._strategy_priority(
            static_report or {}, list(strategies.STRATEGY_NAMES))
    except Exception:
        ordered = list(strategies.STRATEGY_NAMES)
    if len(ordered) >= 2 and str(ordered[1]) != str(current_strategy):
        return str(ordered[1])
    return None


def _apply_switch_debug(record, switched, original_strategy=None,
                        switched_to=None):
    record["switched_strategy"] = bool(switched)
    if switched:
        record["switched_from"] = str(original_strategy)
        record["switched_to"] = str(switched_to)
        if isinstance(record.get("bo_trace_summary"), dict):
            record["bo_trace_summary"]["switched_strategy"] = True
    return record


# ----------------------------------------------------------------------
# Search arms
# ----------------------------------------------------------------------
def _run_bo_strategy_with_switch(strategy, scenario, grounded_spec, score_fn,
                                 fidelity, budget, bo_mode, search_seed,
                                 search_env_seeds, holdout_seeds,
                                 static_report=None, runner_up_switch="off",
                                 init_points=None, warm_observations=None,
                                 n_init=None):
    """Run one strategy's BO search, optionally switching after k1 evals."""
    budget = max(0, int(budget))
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    traces = []
    candidates = []
    n_search_evals = 0
    first_history = None
    original_strategy = str(strategy)
    current_strategy = original_strategy
    switched = False
    switched_from = None
    switched_to = None

    def _run_stage(strategy_name, stage_budget, stage_init=None,
                   stage_warm=None):
        nonlocal n_search_evals, first_history
        extra_kwargs = {}
        if n_init is not None:
            extra_kwargs["n_init"] = int(n_init)
        result = solver.optimize_strategy(
            strategy_name,
            scenario,
            score_fn,
            fidelity=fidelity,
            executor=_EXECUTOR,
            searcher=bo_mode,
            budget=stage_budget,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            racing=True,
            ctrl_params=None,
            init_points=stage_init,
            warm_observations=stage_warm,
            **extra_kwargs
        )
        n_search_evals += int(result.get("n_evals", 0) or 0)
        if first_history is None:
            first_history = list(result.get("history") or [])
        traces.extend(_bo_debug_trace(result.get("history")))
        candidates.append(_candidate_from_optimize_result(
            result, strategy_name, grounded_spec, score_fn))
        return result

    if budget <= 0 or not _is_switch_on(runner_up_switch):
        _run_stage(
            current_strategy, budget,
            stage_init=init_points, stage_warm=warm_observations)
    else:
        k1 = min(4, max(1, budget // 3))
        first = _run_stage(
            current_strategy, k1,
            stage_init=init_points, stage_warm=warm_observations)
        remaining = max(0, int(budget) - int(k1))
        fallback = None
        if k1 > 0 and _history_safe_count(first.get("history")) == 0:
            fallback = _runner_up_strategy(static_report, current_strategy)
        if fallback is not None:
            switched = True
            switched_from = original_strategy
            current_strategy = str(fallback)
            switched_to = current_strategy
            if remaining > 0:
                _run_stage(current_strategy, remaining)
        elif remaining > 0:
            warm_obs = _history_warm_observations(first.get("history"))
            _run_stage(
                current_strategy, remaining,
                stage_init=None, stage_warm=warm_obs)

    best = None
    if candidates:
        best = _best_candidate(candidates)
    if best is None:
        best = {
            "params": strategies.get_strategy(current_strategy).default(),
            "strategy": current_strategy,
            "metrics": {},
            "passed": False,
            "violations": [],
            "score": 1e12,
        }
    final_strategy = str(best.get("strategy") or current_strategy)
    return {
        "best_candidate": best,
        "final_strategy": final_strategy,
        "traces": traces,
        "first_history": list(first_history or []),
        "n_search_evals": int(n_search_evals),
        "switched_strategy": bool(switched),
        "switched_from": switched_from,
        "switched_to": switched_to,
    }
def _run_split_arm(scenario, grounded_spec, score_fn, fidelity, budget,
                   searcher, arm_name, search_seed=0,
                   search_env_seeds=None, holdout_seeds=None):
    """Random-All / BO-All: equal four-way budget split."""
    started = time.perf_counter()
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    try:
        names = list(strategies.STRATEGY_NAMES)
        shares = _split_budget(budget, len(names))
        candidates = []
        traces = []
        n_search_evals = 0

        for name, share in zip(names, shares):
            if share <= 0:
                continue
            extra = {}
            if str(searcher).lower() in ("bo", "cbo", "eic"):
                # Split-arm budgets are small (budget / 4), so cap the initial
                # design at half the share to guarantee GP-EI iterations.
                extra["n_init"] = max(1, int(share) // 2)
            result = solver.optimize_strategy(
                name,
                scenario,
                score_fn,
                fidelity=fidelity,
                executor=_EXECUTOR,
                searcher=searcher,
                budget=share,
                search_seed=int(search_seed),
                eval_seeds=search_seeds,
                racing=True,
                ctrl_params=None,
                **extra
            )
            n_search_evals += int(result.get("n_evals", 0) or 0)
            traces.extend(_bo_debug_trace(result.get("history")))
            candidates.append(_candidate_from_optimize_result(
                result, name, grounded_spec, score_fn))

        if not candidates:
            name = names[0]
            candidates.append(_candidate_from_optimize_result(
                {"best_params": strategies.get_strategy(name).default(),
                 "best_metrics": {}},
                name, grounded_spec, score_fn))

        best = _best_candidate(candidates)
        final = _verify_candidate(
            scenario, best.get("params") or {},
            best["strategy"], fidelity, holdout, grounded_spec, score_fn)
        record = _arm_record(
            final, best["strategy"], n_search_evals, started)
        return _with_bo_trace(record, traces)
    except Exception as exc:
        return _error_record(
            "{} failed: {}".format(arm_name, exc), started=started)


def _run_calib_bo(scenario, grounded_spec, score_fn, fidelity, calib, budget,
                  bo_mode="cbo", search_seed=0, search_env_seeds=None,
                  holdout_seeds=None, runner_up_switch="off"):
    """Calib-BO: calibration-ranked Top-1 strategy, full BO budget."""
    started = time.perf_counter()
    try:
        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        top = ordered[0] if ordered else names[0]
        holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)

        n_init = 4
        staged = _run_bo_strategy_with_switch(
            top, scenario, grounded_spec, score_fn, fidelity, budget,
            bo_mode, search_seed, search_env_seeds, holdout,
            static_report=static_report,
            runner_up_switch=runner_up_switch,
            n_init=n_init)
        best = staged["best_candidate"]
        final_strategy = staged["final_strategy"]
        final = _verify_candidate(
            scenario,
            best.get("params") or strategies.get_strategy(
                final_strategy).default(),
            final_strategy, fidelity, holdout, grounded_spec, score_fn)
        record = _arm_record(
            final, final_strategy, staged["n_search_evals"], started)
        record = _with_bo_trace(record, staged["traces"])
        init_params = []
        for row in list(staged.get("first_history") or [])[:n_init]:
            if isinstance(row, dict) and isinstance(
                    row.get("params"), dict):
                init_params.append(row["params"])
        record["init_diversity"] = llambo_warmstart.compute_init_diversity(
            top, init_params)
        return _apply_switch_debug(
            record, staged["switched_strategy"],
            staged["switched_from"], staged["switched_to"])
    except Exception as exc:
        return _error_record("Calib-BO failed: %s" % exc, started=started)


def _run_calib_llambo_divwarm(case_text, semantic_spec, scenario,
                              grounded_spec, score_fn, fidelity, calib,
                              client, budget, bo_mode="cbo", search_seed=0,
                              search_env_seeds=None, holdout_seeds=None,
                              runner_up_switch="off"):
    """Calib-LLAMBO-DivWarm: Top-1 fixed strategy + diverse LLM warm start.

    The strategy is the exact calibration Top-1 used by Calib-BO.  A single
    controlled LLM call proposes globally spread Stage-1 warm-start points for
    that fixed strategy; points are diversity-filtered and LHS-backfilled, then
    handed to plain constrained BO without any ``candidate_proposer``.
    """
    started = time.perf_counter()
    llm_s = 0.0
    llm_ended = started
    try:
        budget = max(0, int(budget))
        search_seeds = _resolve_seed_tuple(
            search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
        holdout = _resolve_seed_tuple(
            holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)

        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        strategy_name = ordered[0] if ordered else names[0]
        st = strategies.get_strategy(strategy_name)

        k_init = min(4, max(2, budget // 3))
        llm_started = time.perf_counter()
        warm = llambo_warmstart.select_diverse_warmstart(
            client,
            case_text,
            semantic_spec,
            scenario,
            strategy_name,
            calib=calib,
            k_init=k_init,
            search_seed=search_seed,
        )
        llm_ended = time.perf_counter()
        llm_s = max(0.0, llm_ended - llm_started)
        if not isinstance(warm, dict):
            warm = {}
        init_points = list(warm.get("init_points") or [])
        n_init = len(init_points)

        result = solver.optimize_strategy(
            strategy_name,
            scenario,
            score_fn,
            fidelity=fidelity,
            executor=_EXECUTOR,
            searcher=bo_mode,
            budget=budget,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            racing=True,
            ctrl_params=None,
            init_points=init_points,
            n_init=n_init,
        )
        traces = _bo_debug_trace(result.get("history"))
        n_search_evals = int(result.get("n_evals", 0) or 0)
        best_params = result.get("best_params") or st.default()
        final = _verify_candidate(
            scenario, best_params, strategy_name, fidelity, holdout,
            grounded_spec, score_fn)
        record = _arm_record(
            final, strategy_name, n_search_evals, started,
            llm_s=llm_s, sim_started=llm_ended)
        record = _with_bo_trace(record, traces)
        init_diversity = warm.get("init_diversity")
        if init_diversity is None:
            init_diversity = llambo_warmstart.compute_init_diversity(
                strategy_name, init_points)
        record["init_diversity"] = init_diversity
        record["n_llm_kept"] = int(warm.get("n_llm_kept", 0) or 0)
        record["n_lhs_backfill"] = int(
            warm.get("n_lhs_backfill", 0) or 0)
        return record
    except Exception as exc:
        return _error_record(
            "Calib-LLAMBO-DivWarm failed: %s" % exc,
            started=started,
            llm_s=llm_s)


def _run_calib_warm_bo(scenario, grounded_spec, score_fn, fidelity, calib,
                       budget, bo_mode="cbo", search_seed=0,
                       search_env_seeds=None, holdout_seeds=None,
                       runner_up_switch="off"):
    """Calib-WarmBO: calibration Top-1 strategy + verified historical warm start.

    This arm is deliberately LLM-free (``llm_s = 0.0``): the BO initial design
    is seeded with up to four real, already-verified calibration anchors for the
    Top-1 strategy, retrieved straight from ``calib`` by
    :func:`llambo_warmstart.retrieve_calib_anchors`.  The remaining budget is
    spent by the standard GP-EI searcher, and the best point is re-verified on
    ``holdout_seeds`` exactly like every other calibration arm.
    """
    started = time.perf_counter()
    try:
        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        top = ordered[0] if ordered else names[0]

        budget = max(0, int(budget))
        top_k = min(4, budget)
        anchors = llambo_warmstart.retrieve_calib_anchors(
            calib,
            scenario,
            top,
            score_fn=score_fn,
            grounded_spec=grounded_spec,
            top_k=top_k,
        )
        anchor_params = []
        for anchor in anchors or []:
            if len(anchor_params) >= top_k:
                break
            if not isinstance(anchor, dict):
                continue
            params = anchor.get("params")
            if isinstance(params, dict) and params:
                anchor_params.append(dict(params))
        holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)

        staged = _run_bo_strategy_with_switch(
            top, scenario, grounded_spec, score_fn, fidelity, budget,
            bo_mode, search_seed, search_env_seeds, holdout,
            static_report=static_report,
            runner_up_switch=runner_up_switch,
            init_points=anchor_params)
        best = staged["best_candidate"]
        final_strategy = staged["final_strategy"]
        final = _verify_candidate(
            scenario,
            best.get("params") or strategies.get_strategy(
                final_strategy).default(),
            final_strategy, fidelity, holdout, grounded_spec, score_fn)
        record = _arm_record(
            final, final_strategy, staged["n_search_evals"], started,
            llm_s=0.0)
        record = _with_bo_trace(record, staged["traces"])
        return _apply_switch_debug(
            record, staged["switched_strategy"],
            staged["switched_from"], staged["switched_to"])
    except Exception as exc:
        return _error_record("Calib-WarmBO failed: %s" % exc, started=started)


def _run_llm_blind(case_text, semantic_spec, scenario, grounded_spec,
                   score_fn, fidelity, calib, client, budget, search_seed=0,
                   search_env_seeds=None, holdout_seeds=None):
    """LLM-Blind: evaluate free-form LLM points, fill rest with LHS."""
    started = time.perf_counter()
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    llm_started = started
    try:
        selection = llambo_warmstart.select_and_warmstart(
            client,
            case_text,
            semantic_spec,
            scenario,
            calib=None,
            k_init=budget,
            blind=True,
        )
    except Exception as exc:
        return _error_record(
            "LLM-Blind selection failed: %s" % exc,
            started=started,
            llm_s=time.perf_counter() - llm_started)

    llm_ended = time.perf_counter()
    llm_s = llm_ended - llm_started

    try:
        strategy = str(selection.get("strategy") or "intercept")
        st = strategies.get_strategy(strategy)
        init_points = list(selection.get("init_points") or [])[:max(0, budget)]

        candidates = []
        n_search_evals = 0
        best_score = float("inf")
        for point in init_points:
            params = st.clip(point)
            candidate = _evaluate_candidate_racing(
                scenario, params, strategy, fidelity, search_seeds,
                grounded_spec, score_fn, best_score=best_score)
            n_search_evals += 1
            candidates.append(candidate)
            best_score = min(best_score, float(candidate.get("score", 1e12)))

        remaining = max(0, int(budget) - n_search_evals)
        if remaining > 0:
            random_searcher = solver.RandomSearcher(
                st, budget=remaining, seed=int(search_seed))
            for _ in range(remaining):
                params = st.clip(random_searcher.ask())
                candidate = _evaluate_candidate_racing(
                    scenario, params, strategy, fidelity, search_seeds,
                    grounded_spec, score_fn, best_score=best_score)
                n_search_evals += 1
                candidates.append(candidate)
                best_score = min(
                    best_score, float(candidate.get("score", 1e12)))

        if candidates:
            best = _best_candidate(candidates)
            final = _verify_candidate(
                scenario, best.get("params") or {}, strategy,
                fidelity, holdout, grounded_spec, score_fn)
        else:
            final = _verify_candidate(
                scenario, st.default(), strategy, fidelity,
                holdout, grounded_spec, score_fn)

        return _arm_record(
            final, strategy, n_search_evals, started,
            llm_s=llm_s, sim_started=llm_ended)
    except Exception as exc:
        return _error_record(
            "LLM-Blind evaluation failed: %s" % exc,
            strategy=str(selection.get("strategy") or ""),
            started=started,
            llm_s=llm_s,
            sim_started=llm_ended,
        )


def _run_calib_llambo(case_text, semantic_spec, scenario, grounded_spec,
                      score_fn, fidelity, calib, client, budget, bo_mode="cbo",
                      search_seed=0, search_env_seeds=None,
                      holdout_seeds=None, runner_up_switch="off"):
    """Calib-LLAMBO: calibrated strategy choice + clipped warm-start BO."""
    started = time.perf_counter()
    llm_started = started
    try:
        try:
            static_rep = diagnose.check_static_feasibility(
                grounded_spec, calib, scenario)
        except Exception:
            static_rep = None
        selection = llambo_warmstart.select_and_warmstart(
            client,
            case_text,
            semantic_spec,
            scenario,
            calib=calib,
            k_init=min(4, budget),
            blind=False,
            grounded_spec=grounded_spec,
            score_fn=score_fn,
            static_report=static_rep,
        )
    except Exception as exc:
        return _error_record(
            "Calib-LLAMBO selection failed: %s" % exc,
            started=started,
            llm_s=time.perf_counter() - llm_started)

    llm_ended = time.perf_counter()
    llm_s = llm_ended - llm_started

    try:
        strategy = str(selection.get("strategy") or "intercept")
        try:
            st = strategies.get_strategy(strategy)
        except Exception:
            strategy = "intercept"
            st = strategies.get_strategy(strategy)
        init_points = list(selection.get("init_points") or [])
        holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)

        staged = _run_bo_strategy_with_switch(
            strategy, scenario, grounded_spec, score_fn, fidelity, budget,
            bo_mode, search_seed, search_env_seeds, holdout,
            static_report=static_rep,
            runner_up_switch=runner_up_switch,
            init_points=init_points)
        best = staged["best_candidate"]
        final_strategy = staged["final_strategy"]
        best_params = best.get("params") or strategies.get_strategy(
            final_strategy).default()
        final = _verify_candidate(
            scenario, best_params, final_strategy, fidelity,
            holdout, grounded_spec, score_fn)
        record = _arm_record(
            final, final_strategy, staged["n_search_evals"], started,
            llm_s=llm_s, sim_started=llm_ended)
        record = _with_bo_trace(record, staged["traces"])
        return _apply_switch_debug(
            record, staged["switched_strategy"],
            staged["switched_from"], staged["switched_to"])
    except Exception as exc:
        return _error_record(
            "Calib-LLAMBO BO failed: %s" % exc,
            strategy=str(selection.get("strategy") or ""),
            started=started,
            llm_s=llm_s,
            sim_started=llm_ended,
        )


def _run_calib_llambo_iter(case_text, semantic_spec, scenario, grounded_spec,
                           score_fn, fidelity, calib, client, budget,
                           bo_mode="cbo", search_seed=0,
                           search_env_seeds=None, holdout_seeds=None,
                           runner_up_switch="off"):
    """Calib-LLAMBO-Iter: LLM warm start -> feedback refinement -> GP-EI."""
    started = time.perf_counter()
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    llm_s = 0.0
    sim_s = 0.0
    selection = None
    strategy = "intercept"

    try:
        budget = max(0, int(budget))
        if budget <= 0:
            k1 = k2 = k3 = 0
        else:
            k1 = min(4, max(1, budget // 3))
            k2 = min(4, max(0, (budget - k1) // 2))
            k3 = max(0, budget - k1 - k2)

        try:
            static_rep = diagnose.check_static_feasibility(
                grounded_spec, calib, scenario)
        except Exception:
            static_rep = None

        llm_started = time.perf_counter()
        selection = llambo_warmstart.select_and_warmstart(
            client,
            case_text,
            semantic_spec,
            scenario,
            calib=calib,
            k_init=k1,
            blind=False,
            grounded_spec=grounded_spec,
            score_fn=score_fn,
            static_report=static_rep,
        )
        llm_s += time.perf_counter() - llm_started

        strategy = str(selection.get("strategy") or "intercept")
        try:
            st = strategies.get_strategy(strategy)
        except Exception:
            strategy = "intercept"
            st = strategies.get_strategy(strategy)

        candidates = []
        history_rows = []
        warm_observations = []
        best_score = float("inf")
        n_stage1_safe = 0
        switched_strategy = False
        original_strategy = str(strategy)

        # Stage 1: evaluate the LLM-chosen warm-start points on both seeds.
        stage1_points = _fill_random_points(
            strategy, selection.get("init_points"), k1, int(search_seed))
        if stage1_points:
            sim_started = time.perf_counter()
            for point in stage1_points:
                params = st.clip(point)
                candidate = _evaluate_candidate_racing(
                    scenario, params, strategy, fidelity, search_seeds,
                    grounded_spec, score_fn, best_score=best_score)
                candidates.append(candidate)
                if solver._metrics_safe(candidate.get("metrics") or {}):
                    n_stage1_safe += 1
                history_rows.append({
                    "params": dict(params),
                    "metrics": dict(candidate.get("metrics") or {}),
                    "score": float(candidate.get("score", 1e12)),
                    "violations": list(candidate.get("violations") or []),
                })
                warm_observations.append(
                    (dict(params), float(candidate.get("score", 1e12)),
                     solver._metrics_safe(candidate.get("metrics") or {})))
                best_score = min(
                    best_score, float(candidate.get("score", 1e12)))
            sim_s += time.perf_counter() - sim_started

        # Escape a stuck strategy only when the symmetric runner-up switch
        # is explicitly enabled: when Batch 1 found zero safe points, switch
        # Batch 2 + Batch 3 to the calibration-priority runner-up.
        if _is_switch_on(runner_up_switch) and k1 > 0 and n_stage1_safe == 0:
            fallback_strategy = _runner_up_strategy(static_rep, strategy)
            if fallback_strategy:
                try:
                    st = strategies.get_strategy(fallback_strategy)
                except Exception:
                    st = None
                if st is not None:
                    strategy = fallback_strategy
                    switched_strategy = True
                    # Points/observations of the old strategy live in a
                    # different parameter space and can no longer be reused.
                    history_rows = []
                    warm_observations = []
                    best_score = float("inf")

        # Stage 2: diagnose the exact violations and refine the candidates.
        if k2 > 0:
            anchor_points = []
            if switched_strategy:
                try:
                    anchors = llambo_warmstart.retrieve_calib_anchors(
                        calib,
                        scenario,
                        strategy,
                        score_fn=score_fn,
                        grounded_spec=grounded_spec,
                        top_k=min(2, k2),
                    )
                except Exception:
                    anchors = []
                for anchor in anchors or []:
                    if len(anchor_points) >= min(2, k2):
                        break
                    if not isinstance(anchor, dict):
                        continue
                    raw_params = anchor.get("params")
                    if not isinstance(raw_params, dict) or not raw_params:
                        continue
                    try:
                        anchor_points.append(st.clip(raw_params))
                    except Exception:
                        continue

            llm_started = time.perf_counter()
            try:
                refined = llambo_warmstart.refine_from_feedback(
                    client,
                    case_text,
                    semantic_spec,
                    scenario,
                    strategy,
                    history_rows,
                    grounded_spec=grounded_spec,
                    k_next=k2,
                )
            except Exception:
                refined = {"init_points": []}
            if not isinstance(refined, dict):
                refined = {"init_points": []}
            llm_s += time.perf_counter() - llm_started

            if switched_strategy:
                raw_stage2_points = list(anchor_points)
                refined_points = refined.get("init_points")
                if isinstance(refined_points, (list, tuple)):
                    raw_stage2_points.extend(refined_points)
            else:
                raw_stage2_points = refined.get("init_points")
            stage2_points = _fill_random_points(
                strategy, raw_stage2_points, k2,
                int(search_seed) + 1)
            if stage2_points:
                sim_started = time.perf_counter()
                for point in stage2_points:
                    params = st.clip(point)
                    candidate = _evaluate_candidate_racing(
                        scenario, params, strategy, fidelity, search_seeds,
                        grounded_spec, score_fn, best_score=best_score)
                    candidates.append(candidate)
                    history_rows.append({
                        "params": dict(params),
                        "metrics": dict(candidate.get("metrics") or {}),
                        "score": float(candidate.get("score", 1e12)),
                        "violations": list(
                            candidate.get("violations") or []),
                    })
                    warm_observations.append(
                        (dict(params), float(candidate.get("score", 1e12)),
                         solver._metrics_safe(candidate.get("metrics") or {})))
                    best_score = min(
                        best_score, float(candidate.get("score", 1e12)))
                sim_s += time.perf_counter() - sim_started

        # Stage 3: GP-EI conditioned on all observed points.
        traces = []
        if k3 > 0:
            sim_started = time.perf_counter()
            result = solver.optimize_strategy(
                strategy,
                scenario,
                score_fn,
                fidelity=fidelity,
                executor=_EXECUTOR,
                searcher=bo_mode,
                budget=k3,
                search_seed=int(search_seed),
                eval_seeds=search_seeds,
                racing=True,
                warm_observations=warm_observations,
            )
            sim_s += time.perf_counter() - sim_started
            traces.extend(_bo_debug_trace(result.get("history")))

            stage3_params = result.get("best_params") or st.default()
            stage3_metrics = result.get("best_metrics") or {}
            passed3, violations3 = spec_eval.check_satisfied(
                stage3_metrics, grounded_spec)
            candidates.append({
                "params": dict(stage3_params),
                "strategy": strategy,
                "metrics": dict(stage3_metrics),
                "passed": bool(passed3),
                "violations": violations3,
                "score": _safe_score(score_fn, stage3_metrics),
            })

        if candidates:
            best = _best_candidate(candidates)
            final_strategy = str(best.get("strategy") or strategy)
            final = _verify_candidate(
                scenario, best.get("params") or {}, final_strategy, fidelity,
                holdout, grounded_spec, score_fn)
        else:
            final_strategy = strategy
            final = _verify_candidate(
                scenario, st.default(), strategy, fidelity,
                holdout, grounded_spec, score_fn)

        total_search_evals = int(k1 + k2 + k3)
        record = _arm_record(
            final, final_strategy, total_search_evals, started,
            llm_s=llm_s, sim_s=sim_s)
        record["total_search_evals"] = total_search_evals
        record = _with_bo_trace(record, traces)
        return _apply_switch_debug(
            record, switched_strategy, original_strategy,
            str(strategy) if switched_strategy else None)
    except Exception as exc:
        return _error_record(
            "Calib-LLAMBO-Iter failed: %s" % exc,
            strategy=strategy,
            started=started,
            llm_s=llm_s,
        )


def _run_calib_sh_cbo(scenario, grounded_spec, score_fn, fidelity, calib,
                      budget, bo_mode="cbo", search_seed=0,
                      search_env_seeds=None, holdout_seeds=None):
    """T5: Top-2 successive halving + constrained BO (Calib-SH-CBO).

    Phase 1 gives each of the two calibration-ranked best strategies
    ``probe_each = max(2, budget // 3)`` constrained-BO evaluations, seeded with
    up to two real verified anchors.  Phase 2 compares the two best scores and
    hands all ``rem = budget - 2 * probe_each`` evaluations to the winner,
    warm-starting its GP with every Phase-1 observation.  The overall best point
    is re-verified on ``holdout_seeds``; no LLM is involved (``llm_s = 0.0``).
    """
    started = time.perf_counter()
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    try:
        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        top = list(ordered[:2]) or names[:1]

        budget = max(0, int(budget))
        probe_each = max(2, budget // 3)
        rem = max(0, budget - 2 * probe_each)
        traces = []

        if budget <= 0:
            best_name = top[0]
            final = _verify_candidate(
                scenario, strategies.get_strategy(best_name).default(),
                best_name, fidelity, holdout, grounded_spec, score_fn)
            record = _arm_record(final, best_name, 0, started, llm_s=0.0)
            return _with_bo_trace(record, traces)

        # ---- Phase 1: two short constrained-BO probes with real anchors ----
        phase_one = []
        for name in top:
            top_k = max(0, min(2, probe_each))
            anchor_params = []
            if top_k > 0:
                try:
                    anchors = llambo_warmstart.retrieve_calib_anchors(
                        calib, scenario, name, score_fn=score_fn,
                        grounded_spec=grounded_spec, top_k=top_k)
                except Exception:
                    anchors = []
                for anchor in anchors or []:
                    if len(anchor_params) >= top_k:
                        break
                    if not isinstance(anchor, dict):
                        continue
                    params = anchor.get("params")
                    if isinstance(params, dict) and params:
                        anchor_params.append(dict(params))
            try:
                result = solver.optimize_strategy(
                    name,
                    scenario,
                    score_fn,
                    fidelity=fidelity,
                    executor=_EXECUTOR,
                    searcher=bo_mode,
                    budget=probe_each,
                    search_seed=int(search_seed),
                    eval_seeds=search_seeds,
                    racing=True,
                    ctrl_params=None,
                    init_points=anchor_params,
                )
            except Exception:
                continue
            traces.extend(_bo_debug_trace(result.get("history")))
            try:
                score = float(result.get("best_score"))
            except (TypeError, ValueError):
                score = 1e12
            if not math.isfinite(score):
                score = 1e12
            phase_one.append({
                "strategy": name,
                "result": result,
                "score": score,
            })

        if not phase_one:
            best_name = top[0]
            final = _verify_candidate(
                scenario, strategies.get_strategy(best_name).default(),
                best_name, fidelity, holdout, grounded_spec, score_fn)
            record = _arm_record(final, best_name, budget, started, llm_s=0.0)
            return _with_bo_trace(record, traces)

        # ---- Phase 2: all remaining evals go to the better probe ----
        winner = min(phase_one, key=lambda item: item["score"])
        winner_name = winner["strategy"]
        winner_result = winner["result"]
        best_score = float(winner["score"])
        best_params = dict(winner_result.get("best_params") or {})

        warm_observations = []
        for row in winner_result.get("history") or []:
            if not isinstance(row, dict):
                continue
            params = row.get("params")
            if not isinstance(params, dict):
                continue
            try:
                score = float(row.get("score"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(score):
                continue
            warm_observations.append((
                dict(params),
                score,
                solver._metrics_safe(row.get("metrics") or {}),
            ))

        if rem > 0:
            try:
                result2 = solver.optimize_strategy(
                    winner_name,
                    scenario,
                    score_fn,
                    fidelity=fidelity,
                    executor=_EXECUTOR,
                    searcher=bo_mode,
                    budget=rem,
                    search_seed=int(search_seed),
                    eval_seeds=search_seeds,
                    racing=True,
                    ctrl_params=None,
                    warm_observations=warm_observations,
                )
            except Exception:
                result2 = None
            if isinstance(result2, dict):
                traces.extend(_bo_debug_trace(result2.get("history")))
                try:
                    score2 = float(result2.get("best_score"))
                except (TypeError, ValueError):
                    score2 = 1e12
                if math.isfinite(score2) and score2 <= best_score:
                    best_score = score2
                    best_params = dict(
                        result2.get("best_params") or best_params)

        if not best_params:
            best_params = strategies.get_strategy(winner_name).default()
        final = _verify_candidate(
            scenario, best_params, winner_name, fidelity,
            holdout, grounded_spec, score_fn)
        record = _arm_record(final, winner_name, budget, started, llm_s=0.0)
        return _with_bo_trace(record, traces)
    except Exception as exc:
        return _error_record("Calib-SH-CBO failed: %s" % exc, started=started)


def _run_apf_bo(scenario, grounded_spec, score_fn, fidelity, budget,
                bo_mode="cbo", search_seed=0, search_env_seeds=None,
                holdout_seeds=None):
    """APF-BO baseline: BO over the APF strategy only."""
    started = time.perf_counter()
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    try:
        staged = _run_bo_strategy_with_switch(
            "apf", scenario, grounded_spec, score_fn, fidelity, budget,
            bo_mode, search_seed, search_env_seeds, holdout,
            static_report=None, runner_up_switch="off")
        best = staged["best_candidate"]
        params = best.get("params") or strategies.get_strategy("apf").default()
        final = _verify_candidate(
            scenario, params, "apf", fidelity, holdout,
            grounded_spec, score_fn)
        record = _arm_record(
            final, "apf", staged["n_search_evals"], started, llm_s=0.0)
        return _with_bo_trace(record, staged["traces"])
    except Exception as exc:
        return _error_record("APF-BO failed: %s" % exc, started=started)


def _run_prior_lgbo(case_text, semantic_spec, scenario, grounded_spec,
                    score_fn, fidelity, calib, client, budget,
                    bo_mode="cbo", search_seed=0, search_env_seeds=None,
                    holdout_seeds=None, runner_up_switch="off"):
    """Prior-LGBO: one upfront qualitative decision + decaying GP prior mean."""
    started = time.perf_counter()
    llm_s = 0.0
    strategy_name = "intercept"
    region_preferences = {}
    strategy_order = []
    try:
        budget = max(0, int(budget))
        search_seeds = _resolve_seed_tuple(
            search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
        holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
        try:
            static_report = diagnose.check_static_feasibility(
                grounded_spec, calib, scenario)
        except Exception:
            static_report = None

        llm_started = time.perf_counter()
        try:
            selection = llambo_warmstart.select_lgbo_prior(
                client,
                case_text,
                semantic_spec,
                scenario,
                calib=calib,
                grounded_spec=grounded_spec,
                static_report=static_report,
                strategy_names=list(strategies.STRATEGY_NAMES),
            )
        except Exception:
            selection = None
        llm_ended = time.perf_counter()
        llm_s += max(0.0, llm_ended - llm_started)

        if not isinstance(selection, dict):
            selection = {}
        strategy_name = str(selection.get("strategy") or "intercept")
        try:
            st = strategies.get_strategy(strategy_name)
        except Exception:
            strategy_name = "intercept"
            st = strategies.get_strategy(strategy_name)
        raw_prefs = selection.get("region_preferences")
        region_preferences = (
            dict(raw_prefs) if isinstance(raw_prefs, dict) else {})
        raw_order = selection.get("strategy_order")
        strategy_order = (
            list(raw_order) if isinstance(raw_order, (list, tuple)) else [])

        w0 = solver.compute_adaptive_prior_weight(
            calib, scenario, strategy_name,
            fidelity=fidelity, base_weight=0.6)
        result = solver.optimize_strategy(
            strategy_name,
            scenario,
            score_fn,
            fidelity=fidelity,
            executor=_EXECUTOR,
            searcher=bo_mode,
            budget=budget,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            racing=True,
            n_init=4,
            prior_prefs=region_preferences,
            prior_weight=w0,
        )
        traces = _bo_debug_trace(result.get("history"))
        n_search_evals = int(result.get("n_evals", 0) or 0)
        best_params = result.get("best_params") or st.default()
        final = _verify_candidate(
            scenario, best_params, strategy_name, fidelity, holdout,
            grounded_spec, score_fn)
        record = _arm_record(
            final, strategy_name, n_search_evals, started,
            llm_s=llm_s, sim_started=llm_ended)
        record = _with_bo_trace(record, traces)
        record["prior_prefs"] = dict(region_preferences)
        record["prior_strategy_order"] = list(strategy_order)
        record["adaptive_prior_weight"] = float(w0)
        return record
    except Exception as exc:
        return _error_record(
            "Prior-LGBO failed: %s" % exc,
            strategy=strategy_name,
            started=started,
            llm_s=llm_s)


def _attach_mf_fields(record, result):
    """Attach MF-LABO accounting fields while preserving the arm record."""
    result = result if isinstance(result, dict) else {}
    record["n_lf_evals"] = int(result.get("n_lf_evals", 0) or 0)
    record["n_hf_evals"] = int(result.get("n_hf_evals", 0) or 0)
    try:
        lf_sim_s = float(result.get("lf_sim_s", 0.0) or 0.0)
    except (TypeError, ValueError):
        lf_sim_s = 0.0
    try:
        hf_sim_s = float(result.get("hf_sim_s", 0.0) or 0.0)
    except (TypeError, ValueError):
        hf_sim_s = 0.0
    record["lf_sim_s"] = float(lf_sim_s)
    record["hf_sim_s"] = float(hf_sim_s)
    summary = result.get("mf_summary")
    record["mf_summary"] = dict(summary) if isinstance(summary, dict) else {}
    return record


def _run_mf_labo(scenario, grounded_spec, score_fn, fidelity, calib, budget,
                 search_seed=0, search_env_seeds=None, holdout_seeds=None):
    """MF-LABO: calibration Top-1 strategy + KOH dual-fidelity GP."""
    started = time.perf_counter()
    strategy_name = "intercept"
    try:
        budget = max(0, int(budget))
        search_seeds = _resolve_seed_tuple(
            search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
        holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        strategy_name = ordered[0] if ordered else names[0]
        st = strategies.get_strategy(strategy_name)
        result = solver.optimize_mf_labo(
            strategy_name,
            scenario,
            score_fn,
            fidelity=fidelity,
            high_executor=_EXECUTOR,
            low_executor="pid_current",
            budget=budget,
            lf_budget=24,
            n_lf_init=16,
            n_hf_init=4,
            tau=0.5,
            rho_gate=0.35,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            ctrl_params=None,
            racing=True,
        )
        traces = _bo_debug_trace(result.get("history"))
        n_search_evals = int(result.get("n_evals", 0) or 0)
        best_params = result.get("best_params") or st.default()
        final = _verify_candidate(
            scenario, best_params, strategy_name, fidelity, holdout,
            grounded_spec, score_fn)
        record = _arm_record(
            final, strategy_name, n_search_evals, started, llm_s=0.0)
        record = _with_bo_trace(record, traces)
        return _attach_mf_fields(record, result)
    except Exception as exc:
        return _error_record(
            "MF-LABO failed: %s" % exc,
            strategy=strategy_name,
            started=started)


def _run_prior_mf_labo(case_text, semantic_spec, scenario, grounded_spec,
                       score_fn, fidelity, calib, client, budget,
                       search_seed=0, search_env_seeds=None,
                       holdout_seeds=None):
    """Prior-MF-LABO: one-shot Prior-LGBO decision + MF-LABO search."""
    started = time.perf_counter()
    llm_s = 0.0
    strategy_name = "intercept"
    region_preferences = {}
    strategy_order = []
    try:
        budget = max(0, int(budget))
        search_seeds = _resolve_seed_tuple(
            search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
        holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
        try:
            static_report = diagnose.check_static_feasibility(
                grounded_spec, calib, scenario)
        except Exception:
            static_report = None

        llm_started = time.perf_counter()
        try:
            selection = llambo_warmstart.select_lgbo_prior(
                client,
                case_text,
                semantic_spec,
                scenario,
                calib=calib,
                grounded_spec=grounded_spec,
                static_report=static_report,
                strategy_names=list(strategies.STRATEGY_NAMES),
            )
        except Exception:
            selection = None
        llm_ended = time.perf_counter()
        llm_s += max(0.0, llm_ended - llm_started)

        if not isinstance(selection, dict):
            selection = {}
        strategy_name = str(selection.get("strategy") or "intercept")
        try:
            st = strategies.get_strategy(strategy_name)
        except Exception:
            strategy_name = "intercept"
            st = strategies.get_strategy(strategy_name)
        raw_prefs = selection.get("region_preferences")
        region_preferences = (
            dict(raw_prefs) if isinstance(raw_prefs, dict) else {})
        raw_order = selection.get("strategy_order")
        strategy_order = (
            list(raw_order) if isinstance(raw_order, (list, tuple)) else [])

        w0 = solver.compute_adaptive_prior_weight(
            calib, scenario, strategy_name,
            fidelity=fidelity, base_weight=0.6)
        result = solver.optimize_mf_labo(
            strategy_name,
            scenario,
            score_fn,
            fidelity=fidelity,
            high_executor=_EXECUTOR,
            low_executor="pid_current",
            budget=budget,
            lf_budget=24,
            n_lf_init=16,
            n_hf_init=4,
            tau=0.5,
            rho_gate=0.35,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            ctrl_params=None,
            racing=True,
            prior_prefs=region_preferences,
            prior_weight=w0,
            prior_decay=0.25,
        )
        traces = _bo_debug_trace(result.get("history"))
        n_search_evals = int(result.get("n_evals", 0) or 0)
        best_params = result.get("best_params") or st.default()
        final = _verify_candidate(
            scenario, best_params, strategy_name, fidelity, holdout,
            grounded_spec, score_fn)
        record = _arm_record(
            final, strategy_name, n_search_evals, started,
            llm_s=llm_s, sim_started=llm_ended)
        record = _with_bo_trace(record, traces)
        record = _attach_mf_fields(record, result)
        record["prior_prefs"] = dict(region_preferences)
        record["prior_strategy_order"] = list(strategy_order)
        record["adaptive_prior_weight"] = float(w0)
        return record
    except Exception as exc:
        return _error_record(
            "Prior-MF-LABO failed: %s" % exc,
            strategy=strategy_name,
            started=started,
            llm_s=llm_s)


def _run_hybrid_llambo(case_text, semantic_spec, scenario, grounded_spec,
                       score_fn, fidelity, calib, client, budget,
                       bo_mode="cbo", search_seed=0,
                       search_env_seeds=None, holdout_seeds=None,
                       runner_up_switch="off"):
    """Hybrid-LLAMBO: Calib-BO cold start + LLAMBO candidates in cBO/EIC."""
    started = time.perf_counter()
    llm_s = 0.0
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    strategy_name = "intercept"
    try:
        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        strategy_name = ordered[0] if ordered else names[0]
        st = strategies.get_strategy(strategy_name)

        def _candidate_proposer(history):
            nonlocal llm_s
            llm_started = time.perf_counter()
            try:
                proposed = llambo_warmstart.propose_llambo_candidates(
                    client,
                    case_text,
                    semantic_spec,
                    scenario,
                    strategy_name,
                    history,
                    n_candidates=12,
                    alpha=0.1,
                    calib=calib,
                )
                if isinstance(proposed, dict):
                    return proposed.get("candidates") or []
                return None
            except Exception:
                return None
            finally:
                llm_s += time.perf_counter() - llm_started

        search_started = time.perf_counter()
        result = solver.optimize_strategy(
            strategy_name,
            scenario,
            score_fn,
            fidelity=fidelity,
            executor=_EXECUTOR,
            searcher=bo_mode,
            budget=budget,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            racing=True,
            ctrl_params=None,
            n_init=4,
            candidate_proposer=_candidate_proposer,
        )
        search_elapsed = time.perf_counter() - search_started
        sim_s = max(0.0, search_elapsed - llm_s)
        n_search_evals = int(result.get("n_evals", 0) or 0)
        traces = _bo_debug_trace(result.get("history"))
        best_params = result.get("best_params") or st.default()
        holdout_started = time.perf_counter()
        final = _verify_candidate(
            scenario, best_params, strategy_name, fidelity,
            holdout, grounded_spec, score_fn)
        sim_s += time.perf_counter() - holdout_started
        record = _arm_record(
            final, strategy_name, n_search_evals, started,
            llm_s=llm_s, sim_s=sim_s)
        return _with_bo_trace(record, traces)
    except Exception as exc:
        return _error_record(
            "Hybrid-LLAMBO failed: %s" % exc,
            strategy=strategy_name,
            started=started,
            llm_s=llm_s)


def _run_calib_ucb_cbo(scenario, grounded_spec, score_fn, fidelity, calib,
                       budget, bo_mode="cbo", search_seed=0,
                       search_env_seeds=None, holdout_seeds=None):
    """Calib-UCB-CBO: symmetric Top-2 UCB allocation over cBO/EIC arms."""
    started = time.perf_counter()
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    try:
        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        top2 = list(ordered[:2]) or names[:1]
        budget = max(0, int(budget))

        result = solver.optimize_ucb_strategies(
            top2,
            scenario,
            score_fn,
            fidelity=fidelity,
            executor=_EXECUTOR,
            searcher=bo_mode,
            budget=budget,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            racing=True,
            n_init_per_arm=3,
            c_ucb=0.35,
            candidate_proposer_factory=None,
            lazy_activate=True,
            n_init_primary=4,
            n_init_secondary=3,
        )
        traces = _bo_debug_trace(result.get("history"))
        n_search_evals = int(result.get("n_evals", 0) or 0)
        winner = str(result.get("strategy") or top2[0])
        best_params = result.get("best_params") or strategies.get_strategy(
            winner).default()
        final = _verify_candidate(
            scenario, best_params, winner, fidelity, holdout,
            grounded_spec, score_fn)
        record = _arm_record(
            final, winner, n_search_evals, started, llm_s=0.0)
        record = _with_bo_trace(record, traces)
        record["ucb_alloc"] = dict(result.get("ucb_alloc") or {})
        record["ucb_trace"] = list(result.get("ucb_trace") or [])
        return record
    except Exception as exc:
        return _error_record("Calib-UCB-CBO failed: %s" % exc, started=started)


def _run_hybrid_llambo_ucb(case_text, semantic_spec, scenario, grounded_spec,
                           score_fn, fidelity, calib, client, budget,
                           bo_mode="cbo", search_seed=0,
                           search_env_seeds=None, holdout_seeds=None,
                           runner_up_switch="off"):
    """Hybrid-LLAMBO-UCB: symmetric Top-2 UCB arms with LLAMBO proposers."""
    started = time.perf_counter()
    llm_s = 0.0
    search_seeds = _resolve_seed_tuple(
        search_env_seeds, _DEFAULT_SEARCH_ENV_SEEDS)
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    strategy_name = None
    try:
        names = list(strategies.STRATEGY_NAMES)
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib, scenario)
        ordered = api._strategy_priority(static_report, names)
        top2 = list(ordered[:2]) or names[:1]
        budget = max(0, int(budget))

        def _proposer_factory(s_name):
            def _candidate_proposer(arm_history):
                nonlocal llm_s
                llm_started = time.perf_counter()
                try:
                    proposed = llambo_warmstart.propose_llambo_candidates(
                        client,
                        case_text,
                        semantic_spec,
                        scenario,
                        s_name,
                        arm_history,
                        n_candidates=12,
                        alpha=0.1,
                        calib=calib,
                    )
                    if isinstance(proposed, dict):
                        return proposed.get("candidates") or []
                    return None
                except Exception:
                    return None
                finally:
                    llm_s += time.perf_counter() - llm_started
            return _candidate_proposer

        search_started = time.perf_counter()
        result = solver.optimize_ucb_strategies(
            top2,
            scenario,
            score_fn,
            fidelity=fidelity,
            executor=_EXECUTOR,
            searcher=bo_mode,
            budget=budget,
            search_seed=int(search_seed),
            eval_seeds=search_seeds,
            racing=True,
            n_init_per_arm=3,
            c_ucb=0.35,
            candidate_proposer_factory=_proposer_factory,
            lazy_activate=True,
            n_init_primary=4,
            n_init_secondary=3,
        )
        search_elapsed = time.perf_counter() - search_started
        sim_s = max(0.0, search_elapsed - llm_s)
        traces = _bo_debug_trace(result.get("history"))
        n_search_evals = int(result.get("n_evals", 0) or 0)
        strategy_name = str(result.get("strategy") or top2[0])
        best_params = result.get("best_params") or strategies.get_strategy(
            strategy_name).default()
        holdout_started = time.perf_counter()
        final = _verify_candidate(
            scenario, best_params, strategy_name, fidelity, holdout,
            grounded_spec, score_fn)
        sim_s += time.perf_counter() - holdout_started
        record = _arm_record(
            final, strategy_name, n_search_evals, started,
            llm_s=llm_s, sim_s=sim_s)
        record = _with_bo_trace(record, traces)
        record["ucb_alloc"] = dict(result.get("ucb_alloc") or {})
        record["ucb_trace"] = list(result.get("ucb_trace") or [])
        return record
    except Exception as exc:
        return _error_record(
            "Hybrid-LLAMBO-UCB failed: %s" % exc,
            strategy=strategy_name,
            started=started,
            llm_s=llm_s)


def _run_single_agent_e2e(case_text, semantic_spec, scenario, grounded_spec,
                          score_fn, fidelity, calib, client, budget,
                          search_seed=0, search_env_seeds=None,
                          holdout_seeds=None):
    """SingleAgent-E2E baseline: one blind LLM call, one point, no BO."""
    started = time.perf_counter()
    llm_started = started
    holdout = _resolve_seed_tuple(holdout_seeds, _DEFAULT_HOLDOUT_SEEDS)
    try:
        selection = llambo_warmstart.select_and_warmstart(
            client,
            case_text,
            semantic_spec,
            scenario,
            calib=None,
            k_init=1,
            blind=True,
        )
    except Exception as exc:
        return _error_record(
            "SingleAgent-E2E selection failed: %s" % exc,
            started=started,
            llm_s=time.perf_counter() - llm_started)

    llm_ended = time.perf_counter()
    llm_s = llm_ended - llm_started
    try:
        strategy = str(selection.get("strategy") or "intercept")
        try:
            st = strategies.get_strategy(strategy)
        except Exception:
            strategy = "intercept"
            st = strategies.get_strategy(strategy)
        init_points = list(selection.get("init_points") or [])
        params = None
        for point in init_points[:1]:
            if isinstance(point, dict):
                params = st.clip(point)
                break
        if not params:
            params = st.default()
        final = _verify_candidate(
            scenario, params, strategy, fidelity, holdout,
            grounded_spec, score_fn)
        record = _arm_record(
            final, strategy, 1, started,
            llm_s=llm_s, sim_started=llm_ended)
        return _with_bo_trace(record, [])
    except Exception as exc:
        return _error_record(
            "SingleAgent-E2E evaluation failed: %s" % exc,
            strategy=str(selection.get("strategy") or ""),
            started=started,
            llm_s=llm_s,
            sim_started=llm_ended,
        )


def _run_arm(arm, case_text, semantic_spec, scenario, grounded_spec,
             score_fn, fidelity, calib, client, budget, bo_mode="cbo",
             search_seed=0, search_env_seeds=None, holdout_seeds=None,
             runner_up_switch="off"):
    if arm == "random_all":
        return _run_split_arm(
            scenario, grounded_spec, score_fn, fidelity, budget,
            "random", "Random-All", search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "bo_all":
        return _run_split_arm(
            scenario, grounded_spec, score_fn, fidelity, budget,
            bo_mode, "BO-All", search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "prior_lgbo":
        return _run_prior_lgbo(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, bo_mode=bo_mode,
            search_seed=search_seed, search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, runner_up_switch=runner_up_switch)
    if arm == "mf_labo":
        return _run_mf_labo(
            scenario, grounded_spec, score_fn, fidelity, calib, budget,
            search_seed=search_seed, search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds)
    if arm == "prior_mf_labo":
        return _run_prior_mf_labo(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "calib_bo":
        return _run_calib_bo(
            scenario, grounded_spec, score_fn, fidelity, calib, budget,
            bo_mode=bo_mode, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds,
            runner_up_switch=runner_up_switch)
    if arm == "calib_warm_bo":
        return _run_calib_warm_bo(
            scenario, grounded_spec, score_fn, fidelity, calib, budget,
            bo_mode=bo_mode, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds,
            runner_up_switch=runner_up_switch)
    if arm == "calib_llambo_divwarm":
        return _run_calib_llambo_divwarm(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, bo_mode=bo_mode,
            search_seed=search_seed, search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, runner_up_switch=runner_up_switch)
    if arm == "llm_blind":
        return _run_llm_blind(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "calib_llambo":
        return _run_calib_llambo(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, bo_mode=bo_mode,
            search_seed=search_seed, search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, runner_up_switch=runner_up_switch)
    if arm == "calib_llambo_iter":
        return _run_calib_llambo_iter(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, bo_mode=bo_mode,
            search_seed=search_seed, search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, runner_up_switch=runner_up_switch)
    if arm == "calib_sh_cbo":
        return _run_calib_sh_cbo(
            scenario, grounded_spec, score_fn, fidelity, calib, budget,
            bo_mode=bo_mode, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "apf_bo":
        return _run_apf_bo(
            scenario, grounded_spec, score_fn, fidelity, budget,
            bo_mode=bo_mode, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "single_agent_e2e":
        return _run_single_agent_e2e(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "hybrid_llambo":
        return _run_hybrid_llambo(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, bo_mode=bo_mode,
            search_seed=search_seed, search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, runner_up_switch=runner_up_switch)
    if arm == "calib_ucb_cbo":
        return _run_calib_ucb_cbo(
            scenario, grounded_spec, score_fn, fidelity, calib, budget,
            bo_mode=bo_mode, search_seed=search_seed,
            search_env_seeds=search_env_seeds, holdout_seeds=holdout_seeds)
    if arm == "hybrid_llambo_ucb":
        return _run_hybrid_llambo_ucb(
            case_text, semantic_spec, scenario, grounded_spec, score_fn,
            fidelity, calib, client, budget, bo_mode=bo_mode,
            search_seed=search_seed, search_env_seeds=search_env_seeds,
            holdout_seeds=holdout_seeds, runner_up_switch=runner_up_switch)
    raise ValueError("unknown arm: %r" % arm)


# ----------------------------------------------------------------------
# Case driver
# ----------------------------------------------------------------------
def _case_error_row(case, fidelity, scenario, message, started,
                    pipeline_status=None, arms=None):
    selected_arms = _resolve_arms(arms)
    return {
        "id": case.get("id"),
        "bucket": case.get("bucket"),
        "fidelity": fidelity,
        "scenario": scenario,
        "text": case.get("text"),
        "pipeline_status": pipeline_status,
        "pipeline_s": round(time.perf_counter() - started, 3),
        "grounding_fallback": False,
        "grounded_spec": {},
        "arms": {
            arm: _error_record(message, started=started)
            for arm in selected_arms
        },
    }


def _run_case(case, fidelity, calib, client, budget, bo_mode="cbo",
              arms=None, search_seed=0, search_env_seeds=None,
              holdout_seeds=None, runner_up_switch="off"):
    selected_arms = _resolve_arms(arms)
    scenario = str(case.get("scenario") or "straight")
    case_text = str(case.get("text") or "")
    started = time.perf_counter()

    try:
        response = pipeline.run_mission(
            case_text,
            fidelity=fidelity,
            executor=_EXECUTOR,
            scenario=scenario,
            client=client,
            solve=False,
        )
    except Exception as exc:
        return _case_error_row(
            case, fidelity, scenario,
            "pipeline.run_mission failed: %s" % exc, started,
            arms=selected_arms)

    parse = response.get("parse") or {}
    semantic_spec = parse.get("semantic_spec") or {}
    grounding = response.get("grounding") or {}
    grounded_spec = grounding.get("grounded_spec") or {}
    grounding_fallback = False

    if not isinstance(grounded_spec, dict) or not grounded_spec:
        grounding_fallback = True
        try:
            fallback = grounder.ground_by_rules(
                semantic_spec, calib, scenario)
            grounded_spec = fallback.get("grounded_spec") or {}
        except Exception as exc:
            return _case_error_row(
                case, fidelity, scenario,
                "grounded_spec fallback failed: %s" % exc, started,
                pipeline_status=response.get("status"),
                arms=selected_arms)

    if not isinstance(semantic_spec, dict) or not semantic_spec:
        return _case_error_row(
            case, fidelity, scenario,
            "pipeline returned no semantic_spec", started,
            pipeline_status=response.get("status"), arms=selected_arms)
    if not isinstance(grounded_spec, dict) or not grounded_spec:
        return _case_error_row(
            case, fidelity, scenario,
            "pipeline returned no grounded_spec and fallback was empty",
            started, pipeline_status=response.get("status"),
            arms=selected_arms)

    score_fn = spec_eval.compile_score(
        grounded_spec, ref_scales=api._ref_scales(calib, scenario))

    arm_records = {}
    for arm in selected_arms:
        try:
            record = _run_arm(
                arm, case_text, semantic_spec, scenario, grounded_spec,
                score_fn, fidelity, calib, client, budget, bo_mode=bo_mode,
                search_seed=search_seed, search_env_seeds=search_env_seeds,
                holdout_seeds=holdout_seeds,
                runner_up_switch=runner_up_switch)
        except Exception as exc:
            record = _error_record("%s failed: %s" % (arm, exc))
        # 1-round priority-relaxed verdict (zero extra simulation).
        record["relaxed_passed"] = _relaxed_pass(
            record, semantic_spec, calib, scenario)
        arm_records[arm] = record

    return {
        "id": case.get("id"),
        "bucket": case.get("bucket"),
        "fidelity": fidelity,
        "scenario": scenario,
        "text": case_text,
        "pipeline_status": response.get("status"),
        "pipeline_s": round(time.perf_counter() - started, 3),
        "grounding_fallback": bool(grounding_fallback),
        "grounded_spec": grounded_spec,
        "arms": arm_records,
    }


# ----------------------------------------------------------------------
# Summaries and output
# ----------------------------------------------------------------------
def _mean_numeric(records, key):
    values = []
    for record in records:
        value = record.get(key)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return None
    return round(sum(values) / float(len(values)), 4)


def _median_numeric(records, key):
    values = []
    for record in records:
        value = record.get(key)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return None
    values.sort()
    n = len(values)
    mid = n // 2
    if n % 2 == 1:
        median = values[mid]
    else:
        median = (values[mid - 1] + values[mid]) / 2.0
    return round(median, 4)


def _mean_trace_field(records, field):
    """Mean of one numeric ``bo_trace_summary`` field across arm records."""
    values = []
    for record in records:
        if not isinstance(record, dict):
            continue
        summary = record.get("bo_trace_summary")
        if not isinstance(summary, dict):
            continue
        value = summary.get(field)
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            values.append(value)
    if not values:
        return None
    return round(sum(values) / float(len(values)), 4)


def _record_llm_pick_rate(record):
    """Per-record LLM pick fraction over steps with ``n_llm_cand > 0``."""
    if not isinstance(record, dict):
        return None
    trace = record.get("bo_trace")
    if isinstance(trace, list) and trace:
        picks, total = _trace_llm_pick_counts(trace)
        if total > 0:
            return float(picks) / float(total)
    summary = record.get("bo_trace_summary")
    if isinstance(summary, dict):
        value = summary.get("llm_pick_rate")
        if value is not None:
            try:
                value = float(value)
            except (TypeError, ValueError):
                return None
            if math.isfinite(value):
                return value
    return None


def _record_holdout_col0(record):
    """True when every holdout rollout of this arm record is collision-free."""
    if not isinstance(record, dict):
        return False
    per_seed = record.get("holdout_per_seed")
    if isinstance(per_seed, list) and per_seed:
        for item in per_seed:
            if not isinstance(item, dict):
                return False
            value = item.get("collision_steps")
            if value is None:
                return False
            try:
                value = float(value)
            except (TypeError, ValueError):
                return False
            if not math.isfinite(value) or value > 0.0:
                return False
        return True
    value = record.get("collision_steps")
    metrics = record.get("metrics")
    if isinstance(metrics, dict) and "collision_steps" in metrics:
        value = metrics.get("collision_steps")
    if value is None:
        return False
    try:
        value = float(value)
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(value) and value <= 0.0)


def _holdout_seed_rates(records):
    """Per-seed holdout pass / capture / zero-collision rates from ``holdout_per_seed``."""
    n_rows = 0
    n_pass = 0
    n_cap = 0
    n_col0 = 0
    for record in records or []:
        if not isinstance(record, dict):
            continue
        per_seed = record.get("holdout_per_seed")
        if not isinstance(per_seed, list):
            continue
        for item in per_seed:
            if not isinstance(item, dict):
                continue
            n_rows += 1
            if bool(item.get("passed", False)):
                n_pass += 1
            if bool(item.get("captured", False)):
                n_cap += 1
            coll = item.get("collision_steps")
            if coll is None:
                continue
            try:
                coll = float(coll)
            except (TypeError, ValueError):
                continue
            if math.isfinite(coll) and coll <= 0.0:
                n_col0 += 1
    if n_rows <= 0:
        return None, None, None
    return (
        round(100.0 * n_cap / float(n_rows), 1),
        round(100.0 * n_col0 / float(n_rows), 1),
        round(float(n_pass) / float(n_rows), 6),
    )


def _summarize_rows(rows, budget, arms=None):
    summary = {}
    selected_arms = _resolve_arms(arms)
    for arm in selected_arms:
        records = [
            row["arms"][arm] for row in rows
            if isinstance(row.get("arms"), dict) and arm in row["arms"]
        ]
        n = len(records)
        passed = sum(1 for record in records if record.get("passed"))
        relaxed = sum(
            1 for record in records if record.get("relaxed_passed"))
        captured = sum(1 for record in records if record.get("captured"))
        zero_collision = 0
        for record in records:
            value = record.get("collision_steps")
            metrics = record.get("metrics")
            if isinstance(metrics, dict) and "collision_steps" in metrics:
                value = metrics.get("collision_steps")
            if value is None:
                continue
            try:
                value = float(value)
            except (TypeError, ValueError):
                continue
            if math.isfinite(value) and value <= 0.0:
                zero_collision += 1
        holdout_col0 = sum(
            1 for record in records if _record_holdout_col0(record))
        holdout_pass_ci = wilson_ci(passed, n)
        holdout_col0_ci = wilson_ci(holdout_col0, n)
        seed_cap_pct, seed_col0_pct, per_seed_pass_rate = _holdout_seed_rates(
            records)
        llm_pick_values = []
        for record in records:
            rate = _record_llm_pick_rate(record)
            if rate is not None:
                llm_pick_values.append(float(rate))
        llm_pick_rate = (
            round(sum(llm_pick_values) / float(len(llm_pick_values)), 4)
            if llm_pick_values else None)
        init_diversity = _mean_numeric(records, "init_diversity")
        strategies_used = [
            record.get("strategy")
            for record in records
            if record.get("strategy")
        ]
        search_evals = [
            int(record.get("n_search_evals", 0) or 0)
            for record in records
        ]
        summary[arm] = {
            "n_cases": n,
            "budget_group": ARM_BUDGET_GROUP.get(arm, "unknown"),
            "passed": passed,
            "pass_rate_pct": (
                round(100.0 * passed / float(n), 1) if n else 0.0),
            "holdout_n": n,
            "holdout_passed": int(passed),
            "holdout_pass_pct": (
                round(100.0 * passed / float(n), 1) if n else 0.0),
            "holdout_pass_wilson95": [
                round(holdout_pass_ci[0], 4),
                round(holdout_pass_ci[1], 4),
            ],
            "holdout_col0": int(holdout_col0),
            "holdout_col0_pct": (
                round(100.0 * holdout_col0 / float(n), 1) if n else 0.0),
            "holdout_col0_wilson95": [
                round(holdout_col0_ci[0], 4),
                round(holdout_col0_ci[1], 4),
            ],
            "per_seed_pass_rate": per_seed_pass_rate,
            "seed_cap_pct": seed_cap_pct,
            "seed_col0_pct": seed_col0_pct,
            "mean_init_diversity": init_diversity,
            "init_diversity": init_diversity,
            "relaxed_passed": int(relaxed),
            "relaxed_pass_rate_pct": (
                round(100.0 * relaxed / float(n), 1) if n else 0.0),
            "capture_rate_pct": (
                round(100.0 * captured / float(n), 1) if n else 0.0),
            "zero_collision_rate_pct": (
                round(100.0 * zero_collision / float(n), 1) if n else 0.0),
            "n_captured": int(captured),
            "n_zero_collision": int(zero_collision),
            "n_errors": sum(1 for r in records if r.get("error")),
            "mean_best_score": _mean_numeric(records, "best_score"),
            "median_score": _median_numeric(records, "best_score"),
            "mean_capture_time": _mean_numeric(records, "capture_time"),
            "mean_min_pair_dist": _mean_numeric(records, "min_pair_dist"),
            "mean_sector_gap": _mean_numeric(records, "sector_gap"),
            "mean_collision_steps": _mean_numeric(records, "collision_steps"),
            "mean_search_evals": _mean_numeric(records, "n_search_evals"),
            "search_evals_total": int(sum(search_evals)),
            "budget_per_case": int(budget),
            "all_cases_within_budget": all(e <= int(budget)
                                           for e in search_evals),
            "mean_llm_s": _mean_numeric(records, "llm_s"),
            "mean_sim_s": _mean_numeric(records, "sim_s"),
            "mean_total_s": _mean_numeric(records, "total_s"),
            "avg_first_safe": _mean_trace_field(records, "first_safe_eval"),
            "avg_safe_evals": _mean_trace_field(records, "n_safe_evals"),
            "avg_eic_steps": _mean_trace_field(records, "n_eic_steps"),
            "llm_pick_rate": llm_pick_rate,
            "mean_llm_pick_rate": llm_pick_rate,
            "mean_p_safe": _mean_trace_field(records, "mean_p_safe"),
            "mean_ls": _mean_trace_field(records, "mean_ls"),
            "strategy_counts": dict(sorted(Counter(strategies_used).items())),
        }
    return summary


def _pooled_holdout_summary(rows, arms=None):
    """Pooled holdout primary metrics across all (case, search_seed) rows."""
    pooled = {}
    selected_arms = _resolve_arms(arms)
    for arm in selected_arms:
        records = [
            row["arms"][arm] for row in rows
            if isinstance(row.get("arms"), dict) and arm in row["arms"]
        ]
        n = len(records)
        passed = sum(1 for record in records if record.get("passed"))
        col0 = sum(1 for record in records if _record_holdout_col0(record))
        pass_ci = wilson_ci(passed, n)
        col0_ci = wilson_ci(col0, n)
        seed_cap_pct, seed_col0_pct, per_seed_pass_rate = _holdout_seed_rates(
            records)
        pooled[arm] = {
            "budget_group": ARM_BUDGET_GROUP.get(arm, "unknown"),
            "n_pairs": n,
            "passed": int(passed),
            "pass_pct": (
                round(100.0 * passed / float(n), 1) if n else 0.0),
            "pass_wilson95": [
                round(pass_ci[0], 4), round(pass_ci[1], 4)],
            "col0": int(col0),
            "col0_pct": (
                round(100.0 * col0 / float(n), 1) if n else 0.0),
            "col0_wilson95": [
                round(col0_ci[0], 4), round(col0_ci[1], 4)],
            "per_seed_pass_rate": per_seed_pass_rate,
            "seed_cap_pct": seed_cap_pct,
            "seed_col0_pct": seed_col0_pct,
        }
    return pooled


def _compute_paired_tests(rows, arms=None):
    """Paired significance comparisons for pre-registered arm pairs."""
    selected_arms = set(_resolve_arms(arms))
    tests = {}
    for arm_a, arm_b in _PAIRED_COMPARISONS:
        if arm_a not in selected_arms or arm_b not in selected_arms:
            continue
        a_flags = []
        b_flags = []
        a_scores = []
        b_scores = []
        n_pairs = 0
        for row in rows or []:
            arm_map = row.get("arms") if isinstance(row, dict) else None
            if not isinstance(arm_map, dict):
                continue
            record_a = arm_map.get(arm_a)
            record_b = arm_map.get(arm_b)
            if not isinstance(record_a, dict) or not isinstance(
                    record_b, dict):
                continue
            n_pairs += 1
            a_flags.append(bool(record_a.get("passed")))
            b_flags.append(bool(record_b.get("passed")))
            try:
                score_a = float(record_a.get("best_score"))
                score_b = float(record_b.get("best_score"))
            except (TypeError, ValueError):
                continue
            if math.isfinite(score_a) and math.isfinite(score_b):
                a_scores.append(score_a)
                b_scores.append(score_b)
        if n_pairs <= 0:
            continue
        a_pass = sum(1 for flag in a_flags if flag)
        b_pass = sum(1 for flag in b_flags if flag)
        delta_pass = 100.0 * float(a_pass - b_pass) / float(n_pairs)
        if a_scores and b_scores:
            mean_diff, ci_lo, ci_hi = paired_bootstrap_ci(
                a_scores, b_scores)
            score_ci = [
                round(mean_diff, 6),
                round(ci_lo, 6),
                round(ci_hi, 6),
            ]
        else:
            score_ci = [None, None, None]
        key = "{}_vs_{}".format(arm_a, arm_b)
        tests[key] = {
            "arm_a": arm_a,
            "arm_b": arm_b,
            "n_pairs": int(n_pairs),
            "delta_pass_pct": round(delta_pass, 4),
            "mcnemar_p": round(
                mcnemar_exact_p(a_flags, b_flags), 6),
            "score_diff_boot95": score_ci,
        }
    return tests


def _fmt_value(value, spec):
    return "n/a" if value is None else format(float(value), spec)


def _fmt_pct_value(value):
    if value is None:
        return "n/a"
    try:
        return "{:.1f}%".format(float(value))
    except (TypeError, ValueError):
        return "n/a"


def _fmt_fraction_pct(value):
    if value is None:
        return "n/a"
    try:
        return "{:.1f}%".format(100.0 * float(value))
    except (TypeError, ValueError):
        return "n/a"


def _fmt_wilson(pct, ci):
    try:
        pct_text = format(float(pct), ".1f") + "%"
    except (TypeError, ValueError):
        pct_text = "n/a"
    if not isinstance(ci, (list, tuple)) or len(ci) < 2:
        return pct_text
    try:
        return "{} [{:.1f}, {:.1f}]".format(
            pct_text, float(ci[0]), float(ci[1]))
    except (TypeError, ValueError):
        return pct_text


def _seed_mean_text(multi_summary, arm, key, fallback_pct):
    item = (multi_summary or {}).get(arm)
    if isinstance(item, dict):
        entry = item.get(key)
        if isinstance(entry, dict) and entry.get("mean") is not None:
            try:
                return format(float(entry["mean"]), ".1f") + "%"
            except (TypeError, ValueError):
                pass
    if fallback_pct is None:
        return "n/a"
    try:
        return format(float(fallback_pct), ".1f") + "%"
    except (TypeError, ValueError):
        return "n/a"


def _print_holdout_primary_table(fidelity, mode, budget, pooled, arms=None,
                                 multi_summary=None, holdout_seeds=None,
                                 n_search_seeds=1):
    selected_arms = _resolve_arms(arms)
    seed_text = ",".join(
        str(int(seed)) for seed in (holdout_seeds or ())) or "n/a"
    print("")
    print("=" * 150)
    print(
        "Pre-registered Primary Metrics (holdout_seeds={}) | fidelity={} | "
        "mode={} | budget={} | search_seeds={}".format(
            seed_text, fidelity, mode, budget, n_search_seeds))
    print("=" * 150)
    print(
        "{:<15} {:<24} {:>27} {:>14} {:>27} {:>14} {:>10} {:>10} {:>10}".format(
            "Arm", "Group", "Holdout Pass% [Wilson 95% CI]",
            "Per-seed Mean", "Holdout Col0% [Wilson 95% CI]",
            "Per-seed Mean", "SeedPass%", "SeedCap%", "SeedCol0%"))
    print("-" * 162)
    for arm in selected_arms:
        item = pooled.get(arm) or {}
        print(
            "{:<15} {:<24} {:>27} {:>14} {:>27} {:>14} {:>10} {:>10} {:>10}".format(
                ARM_LABELS[arm],
                ARM_BUDGET_GROUP.get(arm, "unknown"),
                _fmt_wilson(item.get("pass_pct"),
                            item.get("pass_wilson95")),
                _seed_mean_text(
                    multi_summary, arm, "holdout_pass_pct",
                    item.get("pass_pct")),
                _fmt_wilson(item.get("col0_pct"),
                            item.get("col0_wilson95")),
                _seed_mean_text(
                    multi_summary, arm, "holdout_col0_pct",
                    item.get("col0_pct")),
                _fmt_fraction_pct(item.get("per_seed_pass_rate")),
                _fmt_pct_value(item.get("seed_cap_pct")),
                _fmt_pct_value(item.get("seed_col0_pct")),
            ))
    print("-" * 162)
    print("Pooled across all (case, search_seed) pairs; per-seed mean across "
          "search seeds.")
    print("SeedPass%/SeedCap%/SeedCol0% are single-seed holdout pass / capture "
          "/ zero-collision rates computed from holdout_per_seed.")


def _print_paired_tests(paired_tests):
    if not isinstance(paired_tests, dict) or not paired_tests:
        return
    print("")
    print("Paired Significance Comparisons")
    print("-" * 112)
    print(
        "{:<44} {:>8} {:>14} {:>12} {:>30}".format(
            "Comparison (A vs B)", "n_pairs", "Delta Pass%",
            "McNemar p", "Score diff 95% CI boot"))
    print("-" * 112)
    for key, item in paired_tests.items():
        if not isinstance(item, dict):
            continue
        ci = item.get("score_diff_boot95")
        if isinstance(ci, (list, tuple)) and len(ci) >= 3 and None not in ci:
            ci_text = "{:.4f} [{:.4f}, {:.4f}]".format(
                float(ci[0]), float(ci[1]), float(ci[2]))
        else:
            ci_text = "n/a"
        print(
            "{:<44} {:>8} {:>14} {:>12} {:>30}".format(
                "{} vs {}".format(
                    ARM_LABELS.get(item.get("arm_a"), item.get("arm_a")),
                    ARM_LABELS.get(item.get("arm_b"), item.get("arm_b"))),
                str(item.get("n_pairs", 0)),
                _fmt_value(item.get("delta_pass_pct"), ".2f") + "%",
                _fmt_value(item.get("mcnemar_p"), ".4f"),
                ci_text,
            ))


def _print_fidelity_table(fidelity, mode, budget, rows, summary, arms=None,
                          holdout_seeds=None, search_env_seeds=None):
    selected_arms = _resolve_arms(arms)
    print("")
    print("=" * 176)
    print(
        "Stage 3 | OTTER | fidelity={} | mode={} | budget={} | cases={}".format(
            fidelity, mode, budget, len(rows)))
    if holdout_seeds or search_env_seeds:
        print(
            "search_env_seeds={} | holdout_seeds={}".format(
                ",".join(str(int(s)) for s in (search_env_seeds or ())),
                ",".join(str(int(s)) for s in (holdout_seeds or ()))))
    print("=" * 176)
    print("Secondary Diagnostic Metrics")
    print(
        "{:<24} {:>7} {:>8} {:>8} {:>7} {:>7} {:>10} {:>10} {:>10} {:>8} "
        "{:>8} {:>8} {:>8} {:>8} {:>8}".format(
            "Arm", "Pass", "Rate", "Relax%", "Cap%", "Col0%", "SearchEv",
            "Score", "MedScore", "CapT", "PairD", "Gap", "Coll", "LLM(s)",
            "Sim(s)"))
    print("-" * 176)
    for arm in selected_arms:
        item = summary.get(arm) or {}
        n = int(item.get("n_cases", 0) or 0)
        passed = int(item.get("passed", 0) or 0)
        rate = item.get("pass_rate_pct")
        relaxed_rate = item.get("relaxed_pass_rate_pct")
        capture_rate = item.get("capture_rate_pct")
        zero_collision_rate = item.get("zero_collision_rate_pct")
        print(
            "{:<24} {:>7} {:>8} {:>8} {:>7} {:>7} {:>10} {:>10} {:>10} {:>8} "
            "{:>8} {:>8} {:>8} {:>8} {:>8}".format(
                "{} [{}]".format(
                    ARM_LABELS[arm],
                    ARM_BUDGET_GROUP.get(arm, "unknown")),
                "%d/%d" % (passed, n),
                ("%.1f%%" % float(rate)) if rate is not None else "n/a",
                ("%.1f%%" % float(relaxed_rate))
                if relaxed_rate is not None else "n/a",
                ("%.1f%%" % float(capture_rate))
                if capture_rate is not None else "n/a",
                ("%.1f%%" % float(zero_collision_rate))
                if zero_collision_rate is not None else "n/a",
                _fmt_value(item.get("mean_search_evals"), ".1f"),
                _fmt_value(item.get("mean_best_score"), ".4f"),
                _fmt_value(item.get("median_score"), ".4f"),
                _fmt_value(item.get("mean_capture_time"), ".2f"),
                _fmt_value(item.get("mean_min_pair_dist"), ".2f"),
                _fmt_value(item.get("mean_sector_gap"), ".1f"),
                _fmt_value(item.get("mean_collision_steps"), ".2f"),
                _fmt_value(item.get("mean_llm_s"), ".2f"),
                _fmt_value(item.get("mean_sim_s"), ".2f"),
            ))

    print("")
    print("BO Debug Diagnostics")
    print("-" * 126)
    print(
        "{:<24} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16}".format(
            "Arm", "AvgFirstSafe", "AvgSafeCnt", "AvgEICSteps",
            "MeanPSafe", "MeanLS", "LLMPickRate"))
    print("-" * 126)
    for arm in selected_arms:
        item = summary.get(arm) or {}
        print(
            "{:<24} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16}".format(
                ARM_LABELS[arm],
                _fmt_value(item.get("avg_first_safe"), ".2f"),
                _fmt_value(item.get("avg_safe_evals"), ".2f"),
                _fmt_value(item.get("avg_eic_steps"), ".2f"),
                _fmt_value(item.get("mean_p_safe"), ".4f"),
                _fmt_value(item.get("mean_ls"), ".4f"),
                _fmt_value(item.get("llm_pick_rate"), ".4f")))

    print("")
    print("Stage-1 / Per-Seed Diagnostics")
    print("-" * 100)
    print(
        "{:<24} {:>12} {:>12} {:>12} {:>10} {:>10}".format(
            "Arm", "PerSeedPass%", "PerSeedCap%", "PerSeedCol0%",
            "InitDiv", "LLMPick%"))
    print("-" * 100)
    for arm in selected_arms:
        item = summary.get(arm) or {}
        init_div = item.get("mean_init_diversity")
        if init_div is None:
            init_div = item.get("init_diversity")
        print(
            "{:<24} {:>12} {:>12} {:>12} {:>10} {:>10}".format(
                ARM_LABELS[arm],
                _fmt_fraction_pct(item.get("per_seed_pass_rate")),
                _fmt_pct_value(item.get("seed_cap_pct")),
                _fmt_pct_value(item.get("seed_col0_pct")),
                _fmt_value(init_div, ".4f"),
                _fmt_fraction_pct(item.get("llm_pick_rate"))))

    print("")
    print("Per-case verdicts")
    print(
        "{:<10} {:<14} {:<5} {:<14} {:>6} {:>10}".format(
            "Case", "Arm", "Pass", "Strategy", "Evals", "Score"))
    print("-" * 70)
    for row in rows:
        for arm in selected_arms:
            record = (row.get("arms") or {}).get(arm) or {}
            print(
                "{:<10} {:<14} {:<5} {:<14} {:>6} {:>10}".format(
                    str(row.get("id")),
                    ARM_LABELS[arm],
                    "PASS" if record.get("passed") else "FAIL",
                    str(record.get("strategy") or "-")[:14],
                    str(record.get("n_search_evals", 0)),
                    _fmt_value(record.get("best_score"), ".4f"),
                ))

    errors = []
    for row in rows:
        for arm in selected_arms:
            record = (row.get("arms") or {}).get(arm) or {}
            if record.get("error"):
                errors.append((row.get("id"), ARM_LABELS[arm],
                               record.get("error")))
    if errors:
        print("")
        print("Errors")
        for case_id, arm_label, message in errors:
            print("  {} / {}: {}".format(case_id, arm_label, message))


_MULTI_SEED_STAT_KEYS = (
    "pass_rate_pct",
    "holdout_pass_pct",
    "holdout_col0_pct",
    "per_seed_pass_rate",
    "seed_cap_pct",
    "seed_col0_pct",
    "mean_init_diversity",
    "init_diversity",
    "relaxed_pass_rate_pct",
    "capture_rate_pct",
    "zero_collision_rate_pct",
    "mean_best_score",
    "median_score",
    "avg_first_safe",
    "avg_safe_evals",
    "avg_eic_steps",
    "llm_pick_rate",
    "mean_llm_pick_rate",
    "mean_p_safe",
    "mean_ls",
)


def _mean_std(values):
    """Mean and sample standard deviation of the finite values in ``values``."""
    vals = []
    for value in values:
        if value is None:
            continue
        try:
            value = float(value)
        except (TypeError, ValueError):
            continue
        if math.isfinite(value):
            vals.append(value)
    if not vals:
        return None, None
    mean = sum(vals) / float(len(vals))
    if len(vals) <= 1:
        return round(mean, 6), 0.0
    variance = sum((value - mean) ** 2 for value in vals) / float(
        len(vals) - 1)
    return round(mean, 6), round(math.sqrt(max(0.0, variance)), 6)


def _summarize_across_seeds(seed_summaries, seeds, arms=None):
    """Aggregate each arm's per-seed summary into mean/std across seeds."""
    selected_arms = _resolve_arms(arms)
    seed_list = [int(seed) for seed in seeds]
    multi_summary = {}
    for arm in selected_arms:
        per_seed = []
        for seed in seed_list:
            summary = seed_summaries.get(seed)
            if not isinstance(summary, dict):
                continue
            item = summary.get(arm)
            if isinstance(item, dict):
                per_seed.append(item)
        entry = {}
        for key in _MULTI_SEED_STAT_KEYS:
            mean, std = _mean_std([item.get(key) for item in per_seed])
            entry[key] = {"mean": mean, "std": std}
        entry["budget_group"] = ARM_BUDGET_GROUP.get(arm, "unknown")
        entry["n_seeds"] = len(per_seed)
        entry["seeds"] = seed_list
        multi_summary[arm] = entry
    return multi_summary


def _fmt_mean_std(entry, spec, suffix=""):
    if not isinstance(entry, dict):
        return "n/a"
    mean = entry.get("mean")
    if mean is None:
        return "n/a"
    try:
        mean_text = format(float(mean), spec)
    except (TypeError, ValueError):
        return "n/a"
    std = entry.get("std")
    if std is None:
        return mean_text + suffix
    try:
        std_text = format(float(std), spec)
    except (TypeError, ValueError):
        return mean_text + suffix
    return "{} ± {}{}".format(mean_text, std_text, suffix)


def _fmt_fraction_pct_mean_std(entry):
    """Format a [0,1] fraction entry as mean ± std percentages."""
    if not isinstance(entry, dict):
        return "n/a"
    mean = entry.get("mean")
    if mean is None:
        return "n/a"
    try:
        mean_text = "{:.1f}%".format(100.0 * float(mean))
    except (TypeError, ValueError):
        return "n/a"
    std = entry.get("std")
    if std is None:
        return mean_text
    try:
        return "{} ± {:.1f}%".format(
            mean_text, 100.0 * float(std))
    except (TypeError, ValueError):
        return mean_text


def _print_multi_seed_table(fidelity, mode, budget, seeds, n_cases,
                            multi_summary, arms=None):
    selected_arms = _resolve_arms(arms)
    seed_text = ",".join(str(int(seed)) for seed in seeds)
    print("")
    print("=" * 166)
    print(
        "Stage 3 | OTTER | multi-seed | fidelity={} | mode={} | budget={} | "
        "cases={} | seeds={}".format(
            fidelity, mode, budget, n_cases, seed_text))
    print("=" * 166)
    print("Secondary Diagnostic Metrics")
    print(
        "{:<24} {:>18} {:>18} {:>18} {:>18} {:>24} {:>24}".format(
            "Arm", "Pass%", "Relax%", "Cap%", "Col0%", "Score", "MedScore"))
    print("-" * 166)
    for arm in selected_arms:
        item = multi_summary.get(arm) or {}
        print(
            "{:<24} {:>18} {:>18} {:>18} {:>18} {:>24} {:>24}".format(
                "{} [{}]".format(
                    ARM_LABELS[arm],
                    ARM_BUDGET_GROUP.get(arm, "unknown")),
                _fmt_mean_std(item.get("pass_rate_pct"), ".1f", "%"),
                _fmt_mean_std(item.get("relaxed_pass_rate_pct"), ".1f", "%"),
                _fmt_mean_std(item.get("capture_rate_pct"), ".1f", "%"),
                _fmt_mean_std(item.get("zero_collision_rate_pct"), ".1f", "%"),
                _fmt_mean_std(item.get("mean_best_score"), ".4f"),
                _fmt_mean_std(item.get("median_score"), ".4f"),
            ))
    print("-" * 166)
    print("mean ± std across {} search seeds".format(len(seeds)))
    print("")
    print("BO Debug Diagnostics")
    print("-" * 126)
    print(
        "{:<24} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16}".format(
            "Arm", "AvgFirstSafe", "AvgSafeCnt", "AvgEICSteps",
            "MeanPSafe", "MeanLS", "LLMPickRate"))
    print("-" * 126)
    for arm in selected_arms:
        item = multi_summary.get(arm) or {}
        print(
            "{:<24} {:>16} {:>16} {:>16} {:>16} {:>16} {:>16}".format(
                ARM_LABELS[arm],
                _fmt_mean_std(item.get("avg_first_safe"), ".2f"),
                _fmt_mean_std(item.get("avg_safe_evals"), ".2f"),
                _fmt_mean_std(item.get("avg_eic_steps"), ".2f"),
                _fmt_mean_std(item.get("mean_p_safe"), ".4f"),
                _fmt_mean_std(item.get("mean_ls"), ".4f"),
                _fmt_mean_std(item.get("llm_pick_rate"), ".4f"),
            ))

    print("")
    print("Stage-1 / Per-Seed Diagnostics")
    print("-" * 132)
    print(
        "{:<24} {:>20} {:>20} {:>20} {:>20} {:>20}".format(
            "Arm", "PerSeedPass%", "PerSeedCap%", "PerSeedCol0%",
            "InitDiv", "LLMPick%"))
    print("-" * 132)
    for arm in selected_arms:
        item = multi_summary.get(arm) or {}
        init_entry = item.get("mean_init_diversity")
        if not isinstance(init_entry, dict) or (
                init_entry.get("mean") is None):
            init_entry = item.get("init_diversity")
        print(
            "{:<24} {:>20} {:>20} {:>20} {:>20} {:>20}".format(
                ARM_LABELS[arm],
                _fmt_fraction_pct_mean_std(item.get("per_seed_pass_rate")),
                _fmt_mean_std(item.get("seed_cap_pct"), ".1f", "%"),
                _fmt_mean_std(item.get("seed_col0_pct"), ".1f", "%"),
                _fmt_mean_std(init_entry, ".4f"),
                _fmt_fraction_pct_mean_std(
                    item.get("llm_pick_rate"))))


def _save_json(path, payload):
    out_path = os.path.abspath(path)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
    return out_path


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Stage 3 OTTER eight-arm benchmark")
    parser.add_argument(
        "--mode", choices=("pilot", "full", "rigor18", "dev6"),
        default="pilot",
        help="pilot = 6 cases, dev6 = fast 6-case probe, full = 12 clear E4 "
             "cases, rigor18 = balanced 18 clear E4 cases (default: pilot)")
    parser.add_argument(
        "--budget", type=_non_negative_int, default=12,
        help="search evaluations per case per arm (default: 12)")
    parser.add_argument(
        "--bo-mode", choices=("cbo", "bo"), default="cbo",
        help="BO variant for every BO arm: cbo = constrained BO (default), "
             "bo = plain GP-EI")
    parser.add_argument(
        "--fidelities", default="B2,B3",
        help="comma-separated fidelities (default: B2,B3)")
    parser.add_argument(
        "--seeds", default="0",
        help="comma-separated search seeds for T2 multi-seed statistics "
             "(default: 0; e.g. 0,1)")
    parser.add_argument(
        "--arms", default=None,
        help="Optional comma-separated arm keys from ARM_ORDER")
    parser.add_argument(
        "--search-env-seeds", default="2,3",
        help="comma-separated search-phase racing seeds (default: 2,3)")
    parser.add_argument(
        "--holdout-seeds", default="100,101,102,103,104",
        help="comma-separated final-verification holdout seeds "
             "(default: 100,101,102,103,104)")
    parser.add_argument(
        "--allow-seed-overlap", action="store_true", default=False,
        help="permit overlap between calibration/search/holdout seed sets")
    parser.add_argument(
        "--runner-up-switch", choices=("off", "on"), default="off",
        help="enable symmetric zero-safe runner-up strategy switching "
             "(default: off)")
    parser.add_argument(
        "--out-json", default="results/stage3_otter.json",
        help="full JSON output path (default: results/stage3_otter.json)")
    args = parser.parse_args(argv)

    try:
        fidelities = _fidelity_list(args.fidelities)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        seeds = _seed_list(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        search_env_seeds = _seed_list(args.search_env_seeds)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        holdout_seeds = _seed_list(args.holdout_seeds)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        selected_arms = _arm_list(args.arms)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        cases = _select_cases(args.mode)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    budget = int(args.budget)
    workload_started = time.perf_counter()
    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    client = LLMClient(temperature=0.0, use_cache=True)

    output = {
        "meta": {
            "benchmark": "stage3_otter",
            "generated_at": generated_at,
            "mode": args.mode,
            "budget": budget,
            "bo_mode": str(args.bo_mode),
            "fidelities": list(fidelities),
            "executor": _EXECUTOR,
            "search_seed": int(seeds[0]),
            "eval_seeds": list(search_env_seeds),
            "search_env_seeds": list(search_env_seeds),
            "holdout_seeds": list(holdout_seeds),
            "allow_seed_overlap": bool(args.allow_seed_overlap),
            "runner_up_switch": str(args.runner_up_switch),
            "budget_groups": dict(ARM_BUDGET_GROUP),
            "case_ids": [c["id"] for c in cases],
            "n_cases": len(cases),
            "strict_search_budget": True,
        },
        "fidelities": {},
    }
    if len(seeds) > 1:
        output["meta"]["search_seeds"] = list(seeds)
    if args.arms is not None:
        output["meta"]["arms"] = list(selected_arms)

    for fidelity in fidelities:
        calib = grounding_gate.load_calib(fidelity, _EXECUTOR)
        calib_seeds = list(calib.get("seeds") or ())
        try:
            validate_seed_splits(
                calib_seeds, search_env_seeds, holdout_seeds,
                allow_overlap=bool(args.allow_seed_overlap))
        except ValueError as exc:
            parser.error(str(exc))
            return 2

        if len(seeds) == 1:
            seed = int(seeds[0])
            rows = []
            for index, case in enumerate(cases, 1):
                print(
                    "[{}] case {}/{} {} ({}) ...".format(
                        fidelity, index, len(cases), case["id"],
                        case.get("scenario")),
                    flush=True,
                )
                rows.append(_run_case(
                    case, fidelity, calib, client, budget,
                    bo_mode=str(args.bo_mode), arms=selected_arms,
                    search_seed=seed,
                    search_env_seeds=search_env_seeds,
                    holdout_seeds=holdout_seeds,
                    runner_up_switch=str(args.runner_up_switch)))

            summary = _summarize_rows(rows, budget, arms=selected_arms)
            pooled_holdout = _pooled_holdout_summary(
                rows, arms=selected_arms)
            paired_tests = _compute_paired_tests(
                rows, arms=selected_arms)
            output["fidelities"][fidelity] = {
                "calib_seeds": list(calib_seeds),
                "search_env_seeds": list(search_env_seeds),
                "holdout_seeds": list(holdout_seeds),
                "summary": summary,
                "holdout_primary": pooled_holdout,
                "paired_tests": paired_tests,
                "cases": rows,
            }
            _print_holdout_primary_table(
                fidelity, args.mode, budget, pooled_holdout,
                arms=selected_arms, holdout_seeds=holdout_seeds,
                n_search_seeds=1)
            _print_fidelity_table(
                fidelity, args.mode, budget, rows, summary,
                arms=selected_arms, holdout_seeds=holdout_seeds,
                search_env_seeds=search_env_seeds)
            _print_paired_tests(paired_tests)
            continue

        by_seed = {}
        seed_summaries = {}
        all_rows = []
        for seed in seeds:
            seed = int(seed)
            rows = []
            for index, case in enumerate(cases, 1):
                print(
                    "[{}] seed {} case {}/{} {} ({}) ...".format(
                        fidelity, seed, index, len(cases), case["id"],
                        case.get("scenario")),
                    flush=True,
                )
                rows.append(_run_case(
                    case, fidelity, calib, client, budget,
                    bo_mode=str(args.bo_mode), arms=selected_arms,
                    search_seed=seed,
                    search_env_seeds=search_env_seeds,
                    holdout_seeds=holdout_seeds,
                    runner_up_switch=str(args.runner_up_switch)))

            seed_summary = _summarize_rows(rows, budget, arms=selected_arms)
            seed_summaries[seed] = seed_summary
            by_seed[str(seed)] = {
                "search_seed": seed,
                "summary": seed_summary,
                "cases": rows,
            }
            all_rows.extend(rows)

        multi_summary = _summarize_across_seeds(
            seed_summaries, seeds, arms=selected_arms)
        pooled_holdout = _pooled_holdout_summary(
            all_rows, arms=selected_arms)
        paired_tests = _compute_paired_tests(
            all_rows, arms=selected_arms)
        output["fidelities"][fidelity] = {
            "calib_seeds": list(calib_seeds),
            "search_env_seeds": list(search_env_seeds),
            "holdout_seeds": list(holdout_seeds),
            "by_seed": by_seed,
            "multi_seed_summary": multi_summary,
            "holdout_primary": pooled_holdout,
            "paired_tests": paired_tests,
        }
        _print_holdout_primary_table(
            fidelity, args.mode, budget, pooled_holdout,
            arms=selected_arms, multi_summary=multi_summary,
            holdout_seeds=holdout_seeds, n_search_seeds=len(seeds))
        _print_multi_seed_table(
            fidelity, args.mode, budget, seeds, len(cases), multi_summary,
            arms=selected_arms)
        _print_paired_tests(paired_tests)

    output["meta"]["wall_s"] = round(
        time.perf_counter() - workload_started, 3)
    out_path = _save_json(args.out_json, output)

    print("")
    print("=" * 126)
    print("Full JSON -> {}".format(out_path))
    print("=" * 126)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
