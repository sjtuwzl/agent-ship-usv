# -*- coding: utf-8 -*-
"""Item #2B: controlled comparison of opaque vs textbook physical parameter names.

Four physically identical arms are compared on the same OTTER 6-DOF simulation
environment, the same E4 cases, the same grounded task thresholds, the same
search budget, the same search/racing seeds, and the same unseen holdout seeds.

Arms (all use ``los_encircle`` / its bit-identical black-box twin
``los_encircle_opaque`` and constrained BO ``cbo`` / EIC with ``n_init=4``):

1. ``calib_bo``               : no prior baseline on ``los_encircle``.
2. ``llm_zeroshot_opaque``    : zero offline calibration cards; the LLM sees the
   task description plus anonymous black-box parameter names ``p1..p5`` and
   their numeric bounds, then produces Prior-LGBO region preferences which are
   injected with ``prior_weight=0.45`` into ``los_encircle_opaque``.
3. ``llm_zeroshot_textbook``  : zero offline calibration cards; the LLM sees the
   same task description plus standard textbook Fossen SI parameter names,
   units, physics hints and OTTER platform facts (hull length 2.0 m, max speed
   3.09 m/s, current 0.25 m/s, capture radius 12 m, collision red line 2.0 m),
   then produces Prior-LGBO region preferences injected with
   ``prior_weight=0.45`` into ``los_encircle``.
4. ``distilled_prior_lgbo``   : light offline LHS calibration on disjoint seeds
   ``(0, 1)`` with ``n_per = 50`` per scenario (Loeppky ``10d`` rule for d=5),
   cached at ``data/calib_item2b_los_{fidelity}.json``; its distilled profile
   cards plus ``llambo_warmstart.select_lgbo_prior`` generate the prior, which
   is injected with the adaptive prior weight ``w0`` (base 0.45).

Seed isolation is strict and asserted disjoint:
calibration ``(0, 1)`` / search-env ``(2, 3)`` / holdout
``(100, 101, 102, 103, 104)``.

Task difficulty is NOT changed by the los calibration archive: cases, semantic
specs and grounded thresholds are built exactly like ``run_stage3_otter.py``
using the existing official ``data/calib_{fidelity}_otter.json`` archive.

Run from the ``ship_code`` directory::

    python -m benchmarks.run_item2b_param_semantics --mode pilot --fidelities B2
    python -m benchmarks.run_item2b_param_semantics --mode full --budget 12 \
        --seeds 0 --out-json results/item2b_param_semantics_full.json
"""

from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import sys
import time
from collections import Counter

_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import config
import llm_client
from benchmarks import run_stage3_otter as stage3
from downstream import (
    api,
    calibrate,
    diagnose,
    grounder,
    llambo_warmstart,
    prior_distiller,
    solver,
    spec_eval,
    strategies,
)
from upstream import pipeline

EXECUTOR = "otter"
SEARCHER = "cbo"
N_INIT = 4
PRIOR_DECAY = 0.25
LLM_PRIOR_WEIGHT = 0.45
DISTILL_BASE_WEIGHT = 0.45

CALIB_SEEDS = (0, 1)
DEFAULT_SEARCH_SEEDS = (0,)
DEFAULT_SEARCH_ENV_SEEDS = (2, 3)
DEFAULT_HOLDOUT_SEEDS = (100, 101, 102, 103, 104)
DEFAULT_CALIB_N = 50

STRATEGY_STD = "los_encircle"
STRATEGY_OPAQUE = "los_encircle_opaque"

ARM_ORDER = (
    "calib_bo",
    "llm_zeroshot_opaque",
    "llm_zeroshot_textbook",
    "distilled_prior_lgbo",
)
ARM_LABELS = {
    "calib_bo": "Calib-BO (no prior)",
    "llm_zeroshot_opaque": "LLM-ZeroShot-Opaque",
    "llm_zeroshot_textbook": "LLM-ZeroShot-Textbook",
    "distilled_prior_lgbo": "Distilled-Prior-LGBO",
}

_STANDARD_PARAM_DOCS = {
    "encircle_radius_m": (
        "desired encirclement standoff ring radius around the target", "m"),
    "lookahead_dist_m": (
        "Fossen line-of-sight (LOS) lookahead distance controlling the smooth "
        "tangential blend near the target", "m"),
    "cruise_speed_mps": (
        "cruise speed baseline in SI units (aligned to OTTER max speed)",
        "m/s"),
    "safe_clearance_m": (
        "inter-USV repulsion activation safe clearance distance", "m"),
    "repulsion_gain": (
        "dimensionless quadratic inter-USV repulsion gain", "dimensionless"),
}

_VALID_PRIOR_BINS = ("low", "mid", "high", "neutral")


# ----------------------------------------------------------------------
# CLI parsing helpers
# ----------------------------------------------------------------------
def _arm_list(raw):
    """Parse and validate a comma-separated list of Item #2B arm keys."""
    if raw is None:
        return list(ARM_ORDER)
    if isinstance(raw, str):
        items = raw.split(",")
    else:
        items = list(raw)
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
    return [arm for arm in ARM_ORDER if arm in set(requested)]


def _non_negative_int(raw):
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("expected an integer, got %r" % raw)
    if value < 0:
        raise argparse.ArgumentTypeError("budget must be >= 0")
    return value


def _positive_int(raw):
    try:
        value = int(raw)
    except (TypeError, ValueError):
        raise argparse.ArgumentTypeError("expected an integer, got %r" % raw)
    if value <= 0:
        raise argparse.ArgumentTypeError("value must be > 0")
    return value


# ----------------------------------------------------------------------
# Offline calibration cache (Item #2B los_encircle archive)
# ----------------------------------------------------------------------
def calibration_cache_path(fidelity):
    """Path of the Item #2B los_encircle calibration cache archive."""
    return os.path.join(
        config.DATA_DIR,
        "calib_item2b_los_%s.json" % str(fidelity).upper())


def _as_int_list(values):
    out = []
    for value in values or ():
        try:
            out.append(int(value))
        except (TypeError, ValueError):
            continue
    return out


def _calibration_cache_valid(calib, fidelity, calib_n, calib_seeds,
                             executor=EXECUTOR):
    if not isinstance(calib, dict):
        return False
    if str(calib.get("fidelity")) != str(fidelity):
        return False
    if str(calib.get("executor")) != str(executor):
        return False
    try:
        n_per = int(calib.get("n_samples_per_strategy"))
    except (TypeError, ValueError):
        return False
    if n_per != int(calib_n):
        return False
    if sorted(_as_int_list(calib.get("seeds"))) != sorted(
            int(s) for s in calib_seeds):
        return False
    names = [str(name) for name in (calib.get("strategies") or ())]
    if names != [STRATEGY_STD]:
        return False
    by_scenario = calib.get("by_scenario")
    if not isinstance(by_scenario, dict):
        return False
    for scenario in tuple(config.SCENARIOS):
        if scenario not in by_scenario:
            return False
    return True


def load_or_build_los_calibration(fidelity, calib_n=DEFAULT_CALIB_N,
                                  calib_seeds=CALIB_SEEDS,
                                  executor=EXECUTOR, force_rebuild=False):
    """Load the cached Item #2B calibration or build and save it once."""
    path = calibration_cache_path(fidelity)
    if (not force_rebuild) and os.path.isfile(path):
        try:
            with open(path, "r", encoding="utf-8") as fh:
                cached = json.load(fh)
            if _calibration_cache_valid(
                    cached, fidelity, calib_n, calib_seeds, executor):
                print("[{}] calibration cache hit: {}".format(
                    fidelity, path), flush=True)
                return cached, {
                    "path": path,
                    "cache_hit": True,
                    "strategy": STRATEGY_STD,
                    "n_per": int(calib_n),
                    "n_samples": int(cached.get("n_samples", 0) or 0),
                    "calib_seeds": [int(s) for s in calib_seeds],
                    "executor": str(executor),
                    "fidelity": str(fidelity),
                }
            print("[{}] calibration cache invalid; rebuilding: {}".format(
                fidelity, path), flush=True)
        except Exception as exc:
            print("[{}] calibration cache unreadable ({}); rebuilding: {}"
                  .format(fidelity, exc, path), flush=True)

    started = time.perf_counter()
    print(
        "[{}] building los_encircle LHS calibration (n_per={}, seeds={}, "
        "scenarios={}) ...".format(
            fidelity, int(calib_n), list(calib_seeds),
            list(config.SCENARIOS)),
        flush=True,
    )
    calib = calibrate.calibrate_environment(
        fidelity=str(fidelity),
        executor=str(executor),
        strategy_names=(STRATEGY_STD,),
        scenarios=tuple(config.SCENARIOS),
        n_samples_per_strategy=int(calib_n),
        seeds=tuple(int(s) for s in calib_seeds),
        ctrl_params=None,
        save_path=path,
    )
    wall_s = round(max(0.0, time.perf_counter() - started), 3)
    print("[{}] calibration saved to {} ({:.1f}s)".format(
        fidelity, path, wall_s), flush=True)
    return calib, {
        "path": path,
        "cache_hit": False,
        "build_wall_s": wall_s,
        "strategy": STRATEGY_STD,
        "n_per": int(calib_n),
        "n_samples": int(calib.get("n_samples", 0) or 0),
        "calib_seeds": [int(s) for s in calib_seeds],
        "executor": str(executor),
        "fidelity": str(fidelity),
    }


# ----------------------------------------------------------------------
# Case construction / grounding (mirrors run_stage3_otter.py)
# ----------------------------------------------------------------------
def build_case_spec(case, fidelity, calib_base, client):
    """Build semantic/grounded specs like Stage 3, using the official calib."""
    scenario = str(case.get("scenario") or "straight")
    case_text = str(case.get("text") or "")
    response = pipeline.run_mission(
        case_text,
        fidelity=str(fidelity),
        executor=EXECUTOR,
        scenario=scenario,
        client=client,
        solve=False,
    )
    parse = response.get("parse") or {}
    semantic_spec = parse.get("semantic_spec") or {}
    grounding = response.get("grounding") or {}
    grounded_spec = grounding.get("grounded_spec") or {}
    grounding_fallback = False
    if not isinstance(grounded_spec, dict) or not grounded_spec:
        grounding_fallback = True
        fallback = grounder.ground_by_rules(
            semantic_spec, calib_base, scenario)
        grounded_spec = fallback.get("grounded_spec") or {}
    if not isinstance(semantic_spec, dict) or not semantic_spec:
        raise ValueError("pipeline returned no semantic_spec")
    if not isinstance(grounded_spec, dict) or not grounded_spec:
        raise ValueError(
            "pipeline returned no grounded_spec and fallback was empty")
    score_fn = spec_eval.compile_score(
        grounded_spec,
        ref_scales=api._ref_scales(calib_base, scenario),
    )
    return {
        "id": case.get("id"),
        "bucket": case.get("bucket"),
        "fidelity": str(fidelity),
        "scenario": scenario,
        "text": case_text,
        "pipeline_status": response.get("status"),
        "grounding_fallback": bool(grounding_fallback),
        "semantic_spec": semantic_spec,
        "grounded_spec": grounded_spec,
        "score_fn": score_fn,
    }


# ----------------------------------------------------------------------
# Zero-shot prior prompts (no offline calibration cards)
# ----------------------------------------------------------------------
def _task_context_block(case_text, scenario, grounded_spec):
    """The exact same task description block for opaque and textbook arms."""
    gs = grounded_spec if isinstance(grounded_spec, dict) else {}
    payload = {
        "thresholds": gs.get("thresholds", {}),
        "priority": gs.get("priority", []),
        "constraints": gs.get("constraints", {}),
        "hard_no_collision": bool(gs.get("hard_no_collision", False)),
    }
    return "\n".join([
        "Task description (same for every arm): {}".format(
            case_text if case_text is not None else ""),
        "Scenario: {}".format(scenario),
        "Task specification / hard constraints: {}".format(
            json.dumps(payload, ensure_ascii=False, sort_keys=True,
                       default=str)),
    ])


def _opaque_param_block():
    st = strategies.get_strategy(STRATEGY_OPAQUE)
    lines = [
        "Opaque black-box controller parameters (anonymous names; physical "
        "meanings are deliberately NOT provided):",
    ]
    for name in st.names:
        lo, hi = st.params[name]
        lines.append("- {} in [{:.6g}, {:.6g}]".format(
            name, float(lo), float(hi)))
    lines.append(
        "Only the parameter names, ordering and numeric bounds above are "
        "known about this black-box controller.")
    return "\n".join(lines)


def _textbook_param_block():
    st = strategies.get_strategy(STRATEGY_STD)
    lines = [
        "Standard textbook Fossen LOS encirclement controller with SI "
        "physical parameters:",
    ]
    for name in st.names:
        lo, hi = st.params[name]
        label, unit = _STANDARD_PARAM_DOCS.get(
            name, (name, "dimensionless"))
        lines.append(
            "- {} in [{:.6g}, {:.6g}] ({}): {}".format(
                name, float(lo), float(hi), unit, label))
    lines.extend([
        "Controller physics: a fixed Fossen line-of-sight (LOS) encirclement "
        "controller assigns stable angular slots around the target, blends "
        "tangential LOS avoidance near the target to prevent cutting across/"
        "sideslip, adds quadratic inter-USV repulsion inside the safe "
        "clearance, and ramps speed near the slot aligned to max speed.",
        "OTTER 6-DOF USV platform facts: hull length 2.0 m; maximum speed "
        "3.09 m/s (3.0864 m/s = 6 kn); ocean current 0.25 m/s; encirclement/"
        "capture radius criterion 12 m; collision red line 2.0 m (minimum "
        "hull separation).",
    ])
    return "\n".join(lines)


def _zeroshot_sys_prompt(param_names):
    return (
        "You are an expert in multi-USV encirclement, underactuated marine "
        "vehicle dynamics, and Bayesian optimization. Make EXACTLY ONE "
        "upfront qualitative Prior-LGBO decision for the fixed controller "
        "under test. You receive NO offline calibration cards, NO "
        "calibration statistics, and NO previous evaluation history. "
        "Return ONLY a JSON object with exactly these keys:\n"
        "- prior_prefs: object keyed by exactly these parameter names: {}; "
        "each value must be {{\"bin\": \"low\"|\"mid\"|\"high\"|\"neutral\", "
        "\"confidence\": float in [0.0, 1.0]}} where low/mid/high are the "
        "qualitative tertiles of that parameter's numeric range.\n"
        "- rationale: a short string explaining your qualitative choices.\n"
        "Use 'neutral' with confidence 0.0 when uncertain. The optimizer "
        "minimizes a task score under hard constraints (collision_steps == 0 "
        "is mandatory; keep safe clearance while shortening capture time)."
        .format(", ".join(param_names))
    )


def _zeroshot_user_prompt(case_text, scenario, grounded_spec, param_block,
                          param_names):
    return "\n".join([
        _task_context_block(case_text, scenario, grounded_spec),
        param_block,
        "Give qualitative prior_prefs for these exact parameter names: {}."
        .format(", ".join(param_names)),
        "Return the single JSON object now with prior_prefs and rationale.",
    ])


def _parse_prior_prefs(raw, param_names):
    """Normalize an LLM prior response into LGBO region_preferences."""
    if isinstance(raw, str):
        try:
            raw = json.loads(raw)
        except (TypeError, ValueError):
            raw = None
    if not isinstance(raw, dict):
        return {}, "", False
    raw_prefs = raw.get("prior_prefs")
    if not isinstance(raw_prefs, dict):
        raw_prefs = raw.get("region_preferences")
    if not isinstance(raw_prefs, dict):
        raw_prefs = {}
    rationale = raw.get("rationale")
    if rationale is None:
        rationale = raw.get("reason") or raw.get("explanation") or ""
    if not isinstance(rationale, str):
        rationale = str(rationale)
    rationale = rationale.strip()

    parsed = {}
    for pname in param_names:
        item = raw_prefs.get(pname)
        if not isinstance(item, dict):
            continue
        bin_raw = item.get("bin")
        if bin_raw is None:
            bin_raw = item.get("region")
        if not isinstance(bin_raw, str):
            continue
        bin_name = bin_raw.strip().lower()
        if bin_name not in _VALID_PRIOR_BINS:
            continue
        try:
            conf = float(item.get("confidence", 0.0))
        except (TypeError, ValueError):
            conf = 0.0
        if not math.isfinite(conf):
            conf = 0.0
        conf = min(1.0, max(0.0, float(conf)))
        parsed[pname] = {"bin": bin_name, "confidence": float(conf)}

    raw_valid = bool(parsed)
    # Keep the prior_prefs dictionary complete for every dimension; missing or
    # malformed dimensions become an explicit neutral/zero-confidence entry.
    prefs = {}
    for pname in param_names:
        prefs[pname] = parsed.get(
            pname, {"bin": "neutral", "confidence": 0.0})
    return prefs, rationale, raw_valid


def request_zeroshot_prior(client, case_text, semantic_spec, scenario,
                           grounded_spec, mode):
    """One zero-shot LLM call -> LGBO prior_prefs (no calib cards/history)."""
    del semantic_spec  # task description/thresholds already inside grounded_spec
    if mode == "opaque":
        strategy_name = STRATEGY_OPAQUE
        param_names = list(strategies.get_strategy(STRATEGY_OPAQUE).names)
        param_block = _opaque_param_block()
        tag = "item2b_prior_opaque"
    else:
        strategy_name = STRATEGY_STD
        param_names = list(strategies.get_strategy(STRATEGY_STD).names)
        param_block = _textbook_param_block()
        tag = "item2b_prior_textbook"

    sys_msg = _zeroshot_sys_prompt(param_names)
    user_msg = _zeroshot_user_prompt(
        case_text, scenario, grounded_spec, param_block, param_names)

    calls_before = int(getattr(client, "n_calls", 0) or 0)
    cache_before = int(getattr(client, "n_cache_hits", 0) or 0)
    started = time.perf_counter()
    error = None
    raw = None
    try:
        raw = client.ask_json(sys_msg, user_msg, tag=tag)
    except Exception as exc:  # LLM failure must not crash the whole run
        error = str(exc)
        raw = None
    llm_s = round(max(0.0, time.perf_counter() - started), 3)
    calls_after = int(getattr(client, "n_calls", 0) or 0)
    cache_after = int(getattr(client, "n_cache_hits", 0) or 0)

    if error is None:
        prefs, rationale, raw_valid = _parse_prior_prefs(raw, param_names)
    else:
        prefs, rationale, raw_valid = {}, "", False

    return {
        "strategy": strategy_name,
        "mode": str(mode),
        "param_names": param_names,
        "prompt_tag": tag,
        "prior_prefs": prefs,
        "rationale": rationale,
        "raw_valid": bool(raw_valid),
        "error": error,
        "llm_s": llm_s,
        "llm_network_calls": int(max(0, calls_after - calls_before)),
        "llm_cache_hits": int(max(0, cache_after - cache_before)),
    }


# ----------------------------------------------------------------------
# Distilled prior
# ----------------------------------------------------------------------
def _compact_profile_summary(profile):
    if not isinstance(profile, dict):
        return {}
    out = {}
    for key in (
            "strategy", "n_total", "n_captured", "n_safe", "capture_rate",
            "safe_rate", "basin_risk", "quantiles_summary", "strengths",
            "risks"):
        if key in profile:
            out[key] = profile.get(key)
    param_profiles = {}
    for item in profile.get("param_profiles") or []:
        if not isinstance(item, dict):
            continue
        pname = str(item.get("name"))
        param_profiles[pname] = {
            "label": item.get("label"),
            "unit": item.get("unit"),
            "physics_hint": item.get("physics_hint"),
            "bounds": item.get("bounds"),
            "tertile_safe_counts": item.get("tertile_safe_counts"),
            "tertile_safe_rates": item.get("tertile_safe_rates"),
            "tertile_wilson_ci": item.get("tertile_wilson_ci"),
            "safest_bin": item.get("safest_bin"),
            "safest_bin_reason": item.get("safest_bin_reason"),
            "monotonic_trends": item.get("monotonic_trends"),
        }
    out["param_profiles"] = param_profiles
    return out


def prepare_distilled_contexts(case_specs, calib_los):
    """Distill per-scenario qualitative profiles/cards once per fidelity."""
    contexts = {}
    scenarios = []
    for info in case_specs:
        if not isinstance(info, dict) or info.get("error"):
            continue
        scenario = str(info.get("scenario") or "straight")
        if scenario not in scenarios:
            scenarios.append(scenario)
    for scenario in scenarios:
        profile = prior_distiller.distill_strategy_profile(
            calib_los, scenario, STRATEGY_STD)
        try:
            cards_text = prior_distiller.format_profile_cards(
                calib_los, scenario,
                strategy_names=[STRATEGY_STD])
        except Exception as exc:
            cards_text = "(profile cards unavailable: {})".format(exc)
        contexts[scenario] = {
            "profile_summary": _compact_profile_summary(profile),
            "cards_text": cards_text,
        }
    return contexts


def request_distilled_prior(client, case_text, semantic_spec, scenario,
                            grounded_spec, calib_los, fidelity,
                            distilled_context):
    """Build the distilled prior via select_lgbo_prior + profile profile."""
    context = distilled_context if isinstance(distilled_context, dict) else {}
    profile_summary = dict(context.get("profile_summary") or {})
    static_report = None
    try:
        static_report = diagnose.check_static_feasibility(
            grounded_spec, calib_los, scenario)
    except Exception:
        static_report = None

    calls_before = int(getattr(client, "n_calls", 0) or 0)
    cache_before = int(getattr(client, "n_cache_hits", 0) or 0)
    started = time.perf_counter()
    selection = llambo_warmstart.select_lgbo_prior(
        client,
        case_text,
        semantic_spec,
        scenario,
        calib=calib_los,
        grounded_spec=grounded_spec,
        static_report=static_report,
        strategy_names=[STRATEGY_STD],
    )
    llm_s = round(max(0.0, time.perf_counter() - started), 3)
    calls_after = int(getattr(client, "n_calls", 0) or 0)
    cache_after = int(getattr(client, "n_cache_hits", 0) or 0)
    if not isinstance(selection, dict):
        selection = {}

    valid_names = set(strategies.get_strategy(STRATEGY_STD).names)
    raw_prefs = selection.get("region_preferences")
    prefs = {}
    if isinstance(raw_prefs, dict):
        for pname, item in raw_prefs.items():
            if str(pname) not in valid_names or not isinstance(item, dict):
                continue
            bin_name = str(item.get("bin") or "").strip().lower()
            if bin_name not in _VALID_PRIOR_BINS:
                continue
            try:
                conf = float(item.get("confidence", 0.0))
            except (TypeError, ValueError):
                conf = 0.0
            if not math.isfinite(conf):
                conf = 0.0
            prefs[str(pname)] = {
                "bin": bin_name,
                "confidence": float(min(1.0, max(0.0, conf))),
            }
    for pname in strategies.get_strategy(STRATEGY_STD).names:
        if pname not in prefs:
            prefs[pname] = {"bin": "neutral", "confidence": 0.0}

    strategy_order = list(selection.get("strategy_order") or [])
    try:
        w0 = solver.compute_adaptive_prior_weight(
            calib_los, scenario, STRATEGY_STD,
            fidelity=fidelity, base_weight=DISTILL_BASE_WEIGHT)
    except Exception:
        w0 = float(DISTILL_BASE_WEIGHT)

    safest_bins = []
    for pname, item in (profile_summary.get("param_profiles") or {}).items():
        if isinstance(item, dict):
            safest_bins.append("{}={}".format(
                pname, item.get("safest_bin")))
    rationale = (
        "distilled profile: safe_rate={}, capture_rate={}, basin_risk={}; "
        "safest_bins: {}; select_lgbo_prior raw_valid={} used_fallback={} "
        "order={}".format(
            profile_summary.get("safe_rate"),
            profile_summary.get("capture_rate"),
            profile_summary.get("basin_risk"),
            ", ".join(safest_bins) if safest_bins else "n/a",
            bool(selection.get("raw_valid", False)),
            bool(selection.get("used_fallback", False)),
            ",".join(str(x) for x in strategy_order),
        )
    )
    return {
        "strategy": STRATEGY_STD,
        "prior_prefs": prefs,
        "rationale": rationale,
        "strategy_order": strategy_order,
        "raw_valid": bool(selection.get("raw_valid", False)),
        "used_fallback": bool(selection.get("used_fallback", False)),
        "w0": float(w0),
        "profile_summary": profile_summary,
        "static_report": static_report if isinstance(static_report, dict) else {},
        "llm_s": llm_s,
        "llm_network_calls": int(max(0, calls_after - calls_before)),
        "llm_cache_hits": int(max(0, cache_after - cache_before)),
    }


# ----------------------------------------------------------------------
# BO trace and arm execution
# ----------------------------------------------------------------------
def _bo_trace(history):
    """Rich JSON-friendly BO trace preserving params, metrics and debug info."""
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
            "iteration": row.get("iteration"),
            "params": dict(row.get("params") or {}),
            "score": score,
            "captured": bool(metrics.get("captured", False)),
            "coll": coll,
            "racing_pruned": bool(row.get("racing_pruned", False)),
            "seeds": list(row.get("seeds") or []),
            "debug": dict(debug) if isinstance(debug, dict) else {},
            "metrics": dict(metrics),
        })
    return trace


def _error_arm_record(message, strategy, started, llm_s=0.0,
                      prior_prefs=None, prior_rationale="", prior_meta=None,
                      search_seed=0, case_id=None):
    record = stage3._error_record(
        message, strategy=strategy, started=started, llm_s=llm_s)
    record["prior_prefs"] = dict(prior_prefs) if isinstance(
        prior_prefs, dict) else {}
    record["prior_rationale"] = str(prior_rationale or "")
    record["prior_meta"] = dict(prior_meta) if isinstance(
        prior_meta, dict) else {}
    record["search_seed"] = int(search_seed)
    record["case_id"] = case_id
    return record


def run_arm_for_case(arm, case_info, client, calib_los, fidelity, budget,
                     search_seed, search_env_seeds, holdout_seeds,
                     distilled_context=None):
    """Run one arm on one case: LLM prior (if any) -> cBO/EIC -> holdout."""
    started = time.perf_counter()
    llm_s = 0.0
    sim_started = started
    strategy_name = STRATEGY_STD
    prior_prefs = {}
    prior_rationale = ""
    prior_meta = {}
    prior_weight = 0.0
    prior_decay = 0.0

    scenario = case_info["scenario"]
    case_text = case_info["text"]
    semantic_spec = case_info["semantic_spec"]
    grounded_spec = case_info["grounded_spec"]
    score_fn = case_info["score_fn"]
    case_id = case_info.get("id")

    try:
        if arm == "calib_bo":
            strategy_name = STRATEGY_STD
            prior_rationale = (
                "No-prior baseline: plain LHS + cBO/EIC on los_encircle.")
            prior_meta = {"prior_source": "none"}
            prior_weight = 0.0
            prior_decay = 0.0
        elif arm == "llm_zeroshot_opaque":
            strategy_name = STRATEGY_OPAQUE
            zero = request_zeroshot_prior(
                client, case_text, semantic_spec, scenario, grounded_spec,
                mode="opaque")
            llm_s += float(zero.get("llm_s", 0.0) or 0.0)
            prior_prefs = dict(zero.get("prior_prefs") or {})
            prior_rationale = str(zero.get("rationale") or "")
            prior_weight = float(LLM_PRIOR_WEIGHT)
            prior_decay = float(PRIOR_DECAY)
            prior_meta = {
                "prior_source": "llm_zeroshot",
                "mode": "opaque",
                "strategy": STRATEGY_OPAQUE,
                "param_names": list(zero.get("param_names") or []),
                "prompt_tag": zero.get("prompt_tag"),
                "raw_valid": bool(zero.get("raw_valid", False)),
                "error": zero.get("error"),
                "llm_network_calls": int(
                    zero.get("llm_network_calls", 0) or 0),
                "llm_cache_hits": int(zero.get("llm_cache_hits", 0) or 0),
            }
        elif arm == "llm_zeroshot_textbook":
            strategy_name = STRATEGY_STD
            zero = request_zeroshot_prior(
                client, case_text, semantic_spec, scenario, grounded_spec,
                mode="textbook")
            llm_s += float(zero.get("llm_s", 0.0) or 0.0)
            prior_prefs = dict(zero.get("prior_prefs") or {})
            prior_rationale = str(zero.get("rationale") or "")
            prior_weight = float(LLM_PRIOR_WEIGHT)
            prior_decay = float(PRIOR_DECAY)
            prior_meta = {
                "prior_source": "llm_zeroshot",
                "mode": "textbook",
                "strategy": STRATEGY_STD,
                "param_names": list(zero.get("param_names") or []),
                "prompt_tag": zero.get("prompt_tag"),
                "raw_valid": bool(zero.get("raw_valid", False)),
                "error": zero.get("error"),
                "llm_network_calls": int(
                    zero.get("llm_network_calls", 0) or 0),
                "llm_cache_hits": int(zero.get("llm_cache_hits", 0) or 0),
            }
        elif arm == "distilled_prior_lgbo":
            strategy_name = STRATEGY_STD
            distilled = request_distilled_prior(
                client, case_text, semantic_spec, scenario, grounded_spec,
                calib_los, fidelity, distilled_context)
            llm_s += float(distilled.get("llm_s", 0.0) or 0.0)
            prior_prefs = dict(distilled.get("prior_prefs") or {})
            prior_rationale = str(distilled.get("rationale") or "")
            prior_weight = float(distilled.get("w0", DISTILL_BASE_WEIGHT))
            prior_decay = float(PRIOR_DECAY)
            prior_meta = {
                "prior_source": "distilled_lgbo",
                "strategy": STRATEGY_STD,
                "raw_valid": bool(distilled.get("raw_valid", False)),
                "used_fallback": bool(distilled.get("used_fallback", False)),
                "strategy_order": list(
                    distilled.get("strategy_order") or []),
                "adaptive_prior_weight": float(
                    distilled.get("w0", DISTILL_BASE_WEIGHT)),
                "llm_network_calls": int(
                    distilled.get("llm_network_calls", 0) or 0),
                "llm_cache_hits": int(
                    distilled.get("llm_cache_hits", 0) or 0),
                "distilled_profile": dict(
                    distilled.get("profile_summary") or {}),
                "static_report": dict(
                    distilled.get("static_report") or {}),
            }
        else:
            raise ValueError("unknown arm: %r" % arm)

        optimize_kwargs = {
            "prior_prefs": prior_prefs if arm != "calib_bo" else None,
            "prior_weight": float(prior_weight),
            "prior_decay": float(prior_decay),
        }
        sim_started = time.perf_counter()
        result = solver.optimize_strategy(
            strategy_name,
            scenario,
            score_fn,
            fidelity=str(fidelity),
            executor=EXECUTOR,
            searcher=SEARCHER,
            budget=int(budget),
            search_seed=int(search_seed),
            eval_seeds=tuple(int(s) for s in search_env_seeds),
            racing=True,
            ctrl_params=None,
            n_init=int(N_INIT),
            **optimize_kwargs
        )

        st = strategies.get_strategy(strategy_name)
        best_params = dict(result.get("best_params") or st.default())
        holdout = stage3._verify_candidate(
            scenario,
            best_params,
            strategy_name,
            str(fidelity),
            tuple(int(s) for s in holdout_seeds),
            grounded_spec,
            score_fn,
        )
        trace = _bo_trace(result.get("history"))
        metrics = dict(holdout.get("metrics") or {})
        ended = time.perf_counter()
        record = {
            "passed": bool(holdout.get("passed", False)),
            "captured": bool(metrics.get("captured", False)),
            "strategy": str(strategy_name),
            "n_search_evals": int(result.get("n_evals", 0) or 0),
            "llm_s": round(float(llm_s), 3),
            "sim_s": round(max(0.0, ended - float(sim_started)), 3),
            "total_s": round(max(0.0, ended - float(started)), 3),
            "capture_time": stage3._maybe_round(metrics.get("capture_time")),
            "min_pair_dist": stage3._maybe_round(
                metrics.get("min_pair_dist")),
            "sector_gap": stage3._maybe_round(metrics.get("sector_gap")),
            "collision_steps": stage3._maybe_round(
                metrics.get("collision_steps")),
            "best_score": stage3._maybe_round(holdout.get("score"), 6),
            "search_best_score": stage3._maybe_round(
                result.get("best_score"), 6),
            "n_violations": len(holdout.get("violations") or []),
            "violations": list(holdout.get("violations") or []),
            "metrics": metrics,
            "params": best_params,
            "holdout_per_seed": stage3._compact_per_seed(
                holdout.get("per_seed") or [], holdout_seeds),
            "bo_trace": trace,
            "bo_trace_summary": stage3._bo_trace_summary(trace),
            "prior_prefs": dict(prior_prefs),
            "prior_rationale": str(prior_rationale),
            "prior_weight": float(prior_weight),
            "prior_decay": float(prior_decay),
            "prior_meta": dict(prior_meta),
            "switched_strategy": False,
            "search_seed": int(search_seed),
            "case_id": case_id,
        }
        return record
    except Exception as exc:
        return _error_arm_record(
            "%s failed: %s" % (arm, exc),
            strategy=strategy_name,
            started=started,
            llm_s=llm_s,
            prior_prefs=prior_prefs,
            prior_rationale=prior_rationale,
            prior_meta=prior_meta,
            search_seed=search_seed,
            case_id=case_id,
        )


# ----------------------------------------------------------------------
# Summaries aligned with run_stage3_otter.py / run_complex_lgbo.py
# ----------------------------------------------------------------------
def _record_5of5_passed(record):
    if not isinstance(record, dict):
        return False
    per_seed = record.get("holdout_per_seed")
    if not isinstance(per_seed, list) or not per_seed:
        return False
    for item in per_seed:
        if not isinstance(item, dict) or not bool(item.get("passed", False)):
            return False
    return True


def _record_5of5_col0(record):
    return bool(stage3._record_holdout_col0(record))


def _mean_trace_field(records, field):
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


def _seed_pool_rates(records):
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
        return None, None, None, None, 0
    return (
        round(100.0 * n_cap / float(n_rows), 1),
        round(100.0 * n_col0 / float(n_rows), 1),
        round(float(n_pass) / float(n_rows), 6),
        round(100.0 * n_pass / float(n_rows), 1),
        int(n_rows),
    )


def summarize_rows(rows, arms, budget):
    summary = {}
    for arm in arms:
        records = [
            row["arms"][arm] for row in rows or []
            if isinstance(row, dict)
            and isinstance(row.get("arms"), dict)
            and arm in row["arms"]
        ]
        n = len(records)
        n_pass5 = sum(1 for r in records if _record_5of5_passed(r))
        n_col5 = sum(1 for r in records if _record_5of5_col0(r))
        (seed_cap_pct, seed_col0_pct, per_seed_pass_rate,
         seed_pass_pct, n_seed_rows) = _seed_pool_rates(records)
        pass_pct = round(100.0 * n_pass5 / float(n), 1) if n else 0.0
        col0_pct = round(100.0 * n_col5 / float(n), 1) if n else 0.0
        mean_score = stage3._mean_numeric(records, "best_score")
        summary[arm] = {
            "arm": arm,
            "label": ARM_LABELS.get(arm, arm),
            "n_cases": n,
            "budget_per_case": int(budget),
            "pass_5of5": int(n_pass5),
            "pass_5of5_pct": pass_pct,
            "strict_5of5_pass_pct": pass_pct,
            "col0_5of5": int(n_col5),
            "col0_5of5_pct": col0_pct,
            "col0_pct": col0_pct,
            "strict_5of5_col0_pct": col0_pct,
            "seed_pass_pct": seed_pass_pct,
            "seed_cap_pct": seed_cap_pct,
            "seed_col0_pct": seed_col0_pct,
            "per_seed_pass_rate": per_seed_pass_rate,
            "n_holdout_seed_rows": int(n_seed_rows),
            "avg_first_safe": _mean_trace_field(records, "first_safe_eval"),
            "avg_safe_count": _mean_trace_field(records, "n_safe_evals"),
            "avg_safe_evals": _mean_trace_field(records, "n_safe_evals"),
            "mean_score": mean_score,
            "mean_best_score": mean_score,
            "median_score": stage3._median_numeric(records, "best_score"),
            "mean_capture_time": stage3._mean_numeric(
                records, "capture_time"),
            "mean_min_pair_dist": stage3._mean_numeric(
                records, "min_pair_dist"),
            "mean_sector_gap": stage3._mean_numeric(records, "sector_gap"),
            "mean_collision_steps": stage3._mean_numeric(
                records, "collision_steps"),
            "mean_search_evals": stage3._mean_numeric(
                records, "n_search_evals"),
            "mean_llm_s": stage3._mean_numeric(records, "llm_s"),
            "mean_sim_s": stage3._mean_numeric(records, "sim_s"),
            "n_errors": sum(1 for r in records if r.get("error")),
            "strategy_counts": dict(sorted(Counter(
                str(r.get("strategy")) for r in records
                if r.get("strategy")).items())),
        }
    return summary


_MULTI_KEYS = (
    "pass_5of5_pct",
    "col0_5of5_pct",
    "seed_pass_pct",
    "seed_cap_pct",
    "seed_col0_pct",
    "avg_first_safe",
    "avg_safe_count",
    "mean_score",
    "median_score",
    "mean_capture_time",
    "mean_collision_steps",
    "mean_llm_s",
    "mean_sim_s",
)


def summarize_across_seeds(seed_summaries, seeds, arms):
    out = {}
    for arm in arms:
        per_seed = []
        for seed in seeds:
            summary = seed_summaries.get(int(seed))
            if isinstance(summary, dict) and isinstance(summary.get(arm), dict):
                per_seed.append(summary[arm])
        entry = {
            "n_seeds": len(per_seed),
            "seeds": [int(s) for s in seeds],
        }
        for key in _MULTI_KEYS:
            values = []
            for item in per_seed:
                value = item.get(key)
                if value is None:
                    continue
                try:
                    value = float(value)
                except (TypeError, ValueError):
                    continue
                if math.isfinite(value):
                    values.append(value)
            mean, std = stage3._mean_std(values)
            entry[key] = {"mean": mean, "std": std}
        out[arm] = entry
    return out


# ----------------------------------------------------------------------
# Console tables
# ----------------------------------------------------------------------
def _fmt(value, spec=".4f"):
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
        return "{:.1f}%".format(float(value))
    except (TypeError, ValueError):
        return "n/a"


def _record_seed_pass_pct(record):
    per_seed = record.get("holdout_per_seed")
    if not isinstance(per_seed, list) or not per_seed:
        return None
    passed = sum(
        1 for item in per_seed
        if isinstance(item, dict) and bool(item.get("passed", False)))
    return 100.0 * float(passed) / float(len(per_seed))


def _print_summary_table(fidelity, mode, budget, seeds, n_cases, summary,
                         arms):
    seed_text = ",".join(str(int(s)) for s in seeds)
    print("")
    print("=" * 186)
    print(
        "Item #2B | param semantics controlled experiment | fidelity={} | "
        "mode={} | budget={} | cases={} | search_seeds={}".format(
            fidelity, mode, budget, n_cases, seed_text))
    print("=" * 186)
    header = (
        "{:<26} {:>10} {:>8} {:>10} {:>8} {:>9} {:>12} {:>11} "
        "{:>9} {:>9} {:>8} {:>8} {:>8}")
    print(header.format(
        "Arm", "5/5 Pass%", "Col0%", "SeedPass%", "SeedCap%", "SeedCol0%",
        "AvgFirstSafe", "AvgSafeCnt", "Score", "MedScore", "CapT", "Coll",
        "LLM(s)"))
    print("-" * 186)
    for arm in arms:
        item = summary.get(arm) or {}
        print(header.format(
            ARM_LABELS.get(arm, arm),
            _fmt_pct(item.get("pass_5of5_pct")),
            _fmt_pct(item.get("col0_5of5_pct")),
            _fmt_pct(item.get("seed_pass_pct")),
            _fmt_pct(item.get("seed_cap_pct")),
            _fmt_pct(item.get("seed_col0_pct")),
            _fmt(item.get("avg_first_safe"), ".2f"),
            _fmt(item.get("avg_safe_count"), ".2f"),
            _fmt(item.get("mean_score"), ".4f"),
            _fmt(item.get("median_score"), ".4f"),
            _fmt(item.get("mean_capture_time"), ".2f"),
            _fmt(item.get("mean_collision_steps"), ".2f"),
            _fmt(item.get("mean_llm_s"), ".2f"),
        ))
    print("-" * 186)
    print(
        "5/5 Pass% / Col0% = strict all-holdout-seed conjunction pass / "
        "zero-collision rate; SeedPass%/SeedCap%/SeedCol0% are pooled "
        "single-seed rates; CapT/Coll are mean holdout metrics.")


def _print_multi_summary_table(fidelity, mode, budget, seeds, n_cases,
                               multi_summary, arms):
    seed_text = ",".join(str(int(s)) for s in seeds)
    print("")
    print("=" * 186)
    print(
        "Item #2B | multi-seed | fidelity={} | mode={} | budget={} | "
        "cases={} | search_seeds={}".format(
            fidelity, mode, budget, n_cases, seed_text))
    print("=" * 186)
    for arm in arms:
        item = multi_summary.get(arm) or {}
        print(
            "{:<26} 5/5Pass%={} Col0%={} SeedPass%={} SeedCap%={} "
            "SeedCol0%={} Score={} CapT={} Coll={}".format(
                ARM_LABELS.get(arm, arm),
                _fmt((item.get("pass_5of5_pct") or {}).get("mean"), ".1f"),
                _fmt((item.get("col0_5of5_pct") or {}).get("mean"), ".1f"),
                _fmt((item.get("seed_pass_pct") or {}).get("mean"), ".1f"),
                _fmt((item.get("seed_cap_pct") or {}).get("mean"), ".1f"),
                _fmt((item.get("seed_col0_pct") or {}).get("mean"), ".1f"),
                _fmt((item.get("mean_score") or {}).get("mean"), ".4f"),
                _fmt((item.get("mean_capture_time") or {}).get("mean"),
                     ".2f"),
                _fmt((item.get("mean_collision_steps") or {}).get("mean"),
                     ".2f"),
            ))


def _print_case_table(rows, arms, holdout_seeds):
    seed_text = ",".join(str(int(s)) for s in holdout_seeds)
    print("")
    print("=" * 154)
    print("Per-case unseen holdout audit (holdout_seeds={})".format(
        seed_text))
    print("=" * 154)
    header = (
        "{:<10} {:<26} {:>6} {:>10} {:>10} {:<22} {:>9} {:>8} {:>7}")
    print(header.format(
        "Case", "Arm", "5/5", "SeedPass%", "Col0", "Strategy", "Score",
        "CapT", "Coll"))
    print("-" * 154)
    for row in rows:
        case_id = str(row.get("id"))
        arm_map = row.get("arms") or {}
        for arm in arms:
            record = arm_map.get(arm) or {}
            metrics = record.get("metrics") or {}
            print(header.format(
                case_id,
                ARM_LABELS.get(arm, arm),
                "PASS" if _record_5of5_passed(record) else "FAIL",
                _fmt_pct(_record_seed_pass_pct(record)),
                "YES" if _record_5of5_col0(record) else "NO",
                str(record.get("strategy") or "-")[:22],
                _fmt(record.get("best_score"), ".4f"),
                _fmt(metrics.get("capture_time"), ".2f"),
                _fmt(metrics.get("collision_steps"), ".2f"),
            ))
    print("-" * 154)


def _print_prior_debug(rows, arms):
    """Print per-case prior_prefs + rationale for LLM/distilled arms."""
    debug_arms = [
        arm for arm in arms
        if arm in ("llm_zeroshot_opaque", "llm_zeroshot_textbook",
                   "distilled_prior_lgbo")
    ]
    if not debug_arms:
        return
    print("")
    print("=" * 186)
    print("Prior debug (per case: prior_prefs dictionary + rationale)")
    print("=" * 186)
    for row in rows:
        case_id = str(row.get("id"))
        arm_map = row.get("arms") or {}
        for arm in debug_arms:
            record = arm_map.get(arm) or {}
            prefs = record.get("prior_prefs") or {}
            rationale = str(record.get("prior_rationale") or "")
            if len(rationale) > 360:
                rationale = rationale[:357] + "..."
            print("  {} / {}: prior_prefs={}".format(
                case_id, ARM_LABELS.get(arm, arm),
                json.dumps(prefs, ensure_ascii=False, sort_keys=True)))
            print("    rationale={}".format(rationale or "(none)"))


# ----------------------------------------------------------------------
# JSON output
# ----------------------------------------------------------------------
def _save_json(path, payload):
    out_path = os.path.abspath(path)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, ensure_ascii=False, indent=2, default=str)
        fh.write("\n")
    return out_path


# ----------------------------------------------------------------------
# Main
# ----------------------------------------------------------------------
def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Item #2B: private black-box parameter names vs standard "
            "textbook Fossen SI parameter names controlled experiment."))
    parser.add_argument(
        "--mode", choices=("pilot", "full"), default="pilot",
        help="pilot = 6 standard E4 cases, full = 12 clear E4 cases "
             "(default: pilot)")
    parser.add_argument(
        "--fidelities", default="B2",
        help="comma-separated fidelities (default: B2)")
    parser.add_argument(
        "--budget", type=_non_negative_int, default=12,
        help="search evaluations per case per arm (default: 12)")
    parser.add_argument(
        "--seeds", default="0",
        help="comma-separated search seeds (default: 0)")
    parser.add_argument(
        "--search-env-seeds", default="2,3",
        help="comma-separated search-phase racing seeds (default: 2,3)")
    parser.add_argument(
        "--holdout-seeds", default="100,101,102,103,104",
        help="comma-separated final-verification holdout seeds "
             "(default: 100,101,102,103,104)")
    parser.add_argument(
        "--calib-n", type=_positive_int, default=DEFAULT_CALIB_N,
        help="LHS samples per scenario for the los calibration archive "
             "(default: 50)")
    parser.add_argument(
        "--arms", default=",".join(ARM_ORDER),
        help="comma-separated arms from: " + ",".join(ARM_ORDER))
    parser.add_argument(
        "--out-json", default="results/item2b_param_semantics_pilot.json",
        help="full JSON output path "
             "(default: results/item2b_param_semantics_pilot.json)")
    parser.add_argument(
        "--force-recalib", action="store_true", default=False,
        help="ignore an existing data/calib_item2b_los_{fidelity}.json cache")
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)

    try:
        fidelities = stage3._fidelity_list(args.fidelities)
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    try:
        seeds = stage3._seed_list(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    try:
        search_env_seeds = stage3._seed_list(args.search_env_seeds)
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    try:
        holdout_seeds = stage3._seed_list(args.holdout_seeds)
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    try:
        arms = _arm_list(args.arms)
    except ValueError as exc:
        parser.error(str(exc))
        return 2
    try:
        cases = stage3._select_cases(args.mode)
    except Exception as exc:
        parser.error(str(exc))
        return 2

    try:
        stage3.validate_seed_splits(
            CALIB_SEEDS, search_env_seeds, holdout_seeds)
    except ValueError as exc:
        parser.error(str(exc))
        return 2

    try:
        client = llm_client.DeepSeekClient(temperature=0.0, use_cache=True)
    except Exception as exc:
        parser.error("LLM client unavailable: %s" % exc)
        return 2

    budget = int(args.budget)
    workload_started = time.perf_counter()
    generated_at = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")

    output = {
        "meta": {
            "benchmark": "item2b_param_semantics",
            "item": "2B",
            "generated_at": generated_at,
            "mode": str(args.mode),
            "budget": budget,
            "fidelities": list(fidelities),
            "executor": EXECUTOR,
            "searcher": SEARCHER,
            "n_init": int(N_INIT),
            "search_seeds": [int(s) for s in seeds],
            "search_env_seeds": [int(s) for s in search_env_seeds],
            "holdout_seeds": [int(s) for s in holdout_seeds],
            "calib_seeds": [int(s) for s in CALIB_SEEDS],
            "calib_n": int(args.calib_n),
            "arms": list(arms),
            "case_ids": [str(case.get("id")) for case in cases],
            "n_cases": len(cases),
            "prior_weight_llm": float(LLM_PRIOR_WEIGHT),
            "prior_weight_distilled_base": float(DISTILL_BASE_WEIGHT),
            "prior_decay": float(PRIOR_DECAY),
            "strategies": {
                "standard": STRATEGY_STD,
                "opaque": STRATEGY_OPAQUE,
            },
            "strict_search_budget": True,
        },
        "fidelities": {},
    }

    for fidelity in fidelities:
        calib_base = calibrate.load_calibration(
            config.calibration_path(fidelity, EXECUTOR))
        base_calib_seeds = list(calib_base.get("seeds") or ())
        try:
            stage3.validate_seed_splits(
                base_calib_seeds, search_env_seeds, holdout_seeds)
        except ValueError as exc:
            parser.error(str(exc))
            return 2

        calib_los, calib_meta = load_or_build_los_calibration(
            fidelity=fidelity,
            calib_n=int(args.calib_n),
            calib_seeds=CALIB_SEEDS,
            executor=EXECUTOR,
            force_rebuild=bool(args.force_recalib),
        )

        print("[{}] building/grounding {} cases ...".format(
            fidelity, len(cases)), flush=True)
        case_specs = []
        for index, case in enumerate(cases, 1):
            print(
                "[{}] case {}/{} {} ({}) ...".format(
                    fidelity, index, len(cases), case.get("id"),
                    case.get("scenario")),
                flush=True,
            )
            try:
                info = build_case_spec(case, fidelity, calib_base, client)
            except Exception as exc:
                info = {
                    "id": case.get("id"),
                    "bucket": case.get("bucket"),
                    "fidelity": str(fidelity),
                    "scenario": str(case.get("scenario") or "straight"),
                    "text": str(case.get("text") or ""),
                    "error": "case setup failed: %s" % exc,
                }
            case_specs.append(info)

        distilled_contexts = {}
        distilled_profiles = {}
        distilled_cards = {}
        if "distilled_prior_lgbo" in arms:
            print("[{}] distilling los_encircle profiles ...".format(
                fidelity), flush=True)
            distilled_contexts = prepare_distilled_contexts(
                case_specs, calib_los)
            for scenario, item in distilled_contexts.items():
                distilled_profiles[scenario] = item.get("profile_summary")
                distilled_cards[scenario] = item.get("cards_text")

        def _run_all_cases(search_seed):
            rows = []
            for info in case_specs:
                if info.get("error"):
                    selected = arms
                    row = {
                        "id": info.get("id"),
                        "bucket": info.get("bucket"),
                        "fidelity": str(fidelity),
                        "scenario": info.get("scenario"),
                        "text": info.get("text"),
                        "pipeline_status": None,
                        "grounding_fallback": False,
                        "grounded_spec": {},
                        "semantic_spec": {},
                        "error": info.get("error"),
                        "arms": {
                            arm: _error_arm_record(
                                info.get("error"), strategy=None,
                                started=time.perf_counter(),
                                search_seed=search_seed,
                                case_id=info.get("id"))
                            for arm in selected
                        },
                    }
                    rows.append(row)
                    continue
                row = {
                    "id": info.get("id"),
                    "bucket": info.get("bucket"),
                    "fidelity": str(fidelity),
                    "scenario": info.get("scenario"),
                    "text": info.get("text"),
                    "pipeline_status": info.get("pipeline_status"),
                    "grounding_fallback": bool(
                        info.get("grounding_fallback", False)),
                    "semantic_spec": info.get("semantic_spec"),
                    "grounded_spec": info.get("grounded_spec"),
                    "search_seed": int(search_seed),
                    "arms": {},
                }
                for arm in arms:
                    record = run_arm_for_case(
                        arm, info, client, calib_los, fidelity, budget,
                        search_seed, search_env_seeds, holdout_seeds,
                        distilled_context=distilled_contexts.get(
                            str(info.get("scenario") or "straight")))
                    try:
                        record["relaxed_passed"] = stage3._relaxed_pass(
                            record, info.get("semantic_spec"),
                            calib_base,
                            str(info.get("scenario") or "straight"))
                    except Exception:
                        record["relaxed_passed"] = False
                    row["arms"][arm] = record
                rows.append(row)
            return rows

        if len(seeds) == 1:
            seed = int(seeds[0])
            rows = _run_all_cases(seed)
            summary = summarize_rows(rows, arms, budget)
            output["fidelities"][fidelity] = {
                "calib_seeds": [int(s) for s in CALIB_SEEDS],
                "base_grounding_calib_seeds": base_calib_seeds,
                "search_env_seeds": [int(s) for s in search_env_seeds],
                "holdout_seeds": [int(s) for s in holdout_seeds],
                "site": "OTTER-6DOF",
                "calibration": calib_meta,
                "distilled_profiles": distilled_profiles,
                "distilled_cards": distilled_cards,
                "summary": summary,
                "cases": rows,
            }
            _print_summary_table(
                fidelity, args.mode, budget, seeds, len(cases), summary,
                arms)
            _print_case_table(rows, arms, holdout_seeds)
            _print_prior_debug(rows, arms)
            continue

        by_seed = {}
        seed_summaries = {}
        for seed in seeds:
            seed = int(seed)
            print("[{}] search_seed={} ...".format(fidelity, seed),
                  flush=True)
            rows = _run_all_cases(seed)
            seed_summary = summarize_rows(rows, arms, budget)
            seed_summaries[seed] = seed_summary
            by_seed[str(seed)] = {
                "search_seed": seed,
                "summary": seed_summary,
                "cases": rows,
            }
            _print_summary_table(
                fidelity, args.mode, budget, [seed], len(cases),
                seed_summary, arms)
            _print_case_table(rows, arms, holdout_seeds)
            _print_prior_debug(rows, arms)

        multi_summary = summarize_across_seeds(
            seed_summaries, seeds, arms)
        output["fidelities"][fidelity] = {
            "calib_seeds": [int(s) for s in CALIB_SEEDS],
            "base_grounding_calib_seeds": base_calib_seeds,
            "search_env_seeds": [int(s) for s in search_env_seeds],
            "holdout_seeds": [int(s) for s in holdout_seeds],
            "site": "OTTER-6DOF",
            "calibration": calib_meta,
            "distilled_profiles": distilled_profiles,
            "distilled_cards": distilled_cards,
            "by_seed": by_seed,
            "multi_seed_summary": multi_summary,
        }
        _print_multi_summary_table(
            fidelity, args.mode, budget, seeds, len(cases),
            multi_summary, arms)

    output["meta"]["wall_s"] = round(
        max(0.0, time.perf_counter() - workload_started), 3)
    out_path = _save_json(args.out_json, output)
    print("")
    print("=" * 126)
    print("Full JSON -> {}".format(out_path))
    print("=" * 126)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
