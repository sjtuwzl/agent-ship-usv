# -*- coding: utf-8 -*-
"""Downstream A 冻结对外接口：solve_and_verify(...)。

上游（E4 基准 / 行为方向验证 / 不可行闭环修复）只需调用本模块，无需关心下游内部细节。
"""
import copy
import math

from . import calibrate
from . import config
from . import diagnose
from . import grounder
from . import sim_env
from . import solver
from . import spec_eval
from . import strategies

PREDICATES = tuple(config.PREDICATE_CATALOG.keys())
_EXTRA_METRICS = ("sectors_max", "mean_dist_end", "decisions")


# ----------------------------------------------------------------------
# 内部工具
# ----------------------------------------------------------------------
def _safe_float(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(v):
        return float(default)
    return float(v)


def _aggregate(scenario, seeds, params, strategy, fidelity, executor,
               ctrl_params):
    """在 eval_seeds 上复核并聚合：captured=all，其余数值=均值。"""
    rows = []
    for seed in seeds:
        rows.append(sim_env.rollout(
            scenario, int(seed), params, strategy=strategy,
            fidelity=fidelity, executor=executor, ctrl_params=ctrl_params))
    if not rows:
        return {}, []

    metrics = {"captured": all(bool(r.get("captured", False)) for r in rows)}
    for metric in PREDICATES + _EXTRA_METRICS:
        vals = [_safe_float(r.get(metric, 0.0)) for r in rows]
        metrics[metric] = float(sum(vals) / float(len(vals)))
    metrics["strategy"] = str(strategy)
    metrics["fidelity"] = str(fidelity)
    metrics["executor"] = str(executor)
    return metrics, rows


def _ref_scales(calib, scenario):
    """从标定档案取各谓词的 (min, max) 或 p90 作为归一化尺度。"""
    scales = {}
    for metric in PREDICATES:
        try:
            lo = calibrate.get_quantile_value(calib, scenario, metric, 0.0)
            hi = calibrate.get_quantile_value(calib, scenario, metric, 1.0)
        except Exception:
            lo = hi = None
        if lo is not None and hi is not None:
            lo = _safe_float(lo)
            hi = _safe_float(hi)
            if abs(hi - lo) > 1e-9:
                scales[metric] = (float(lo), float(hi))
                continue
        try:
            p90 = calibrate.get_quantile_value(calib, scenario, metric, 0.90)
        except Exception:
            p90 = None
        if p90 is not None:
            p90 = _safe_float(p90)
            if abs(p90) > 1e-9:
                scales[metric] = float(p90)
    return scales


def _safe_score(score_fn, metrics):
    try:
        sc = float(score_fn(metrics))
    except Exception:
        sc = 1e12
    if not math.isfinite(sc):
        sc = 1e12
    return float(sc)


def _rank(candidate):
    return (0 if candidate.get("passed") else 1,
            float(candidate.get("score", 1e12)))


def _worst_seed_metrics(rows):
    """计算多种子最差指标（用于安全关键指标的最坏情况核验与报告）。"""
    if not rows:
        return {}
    worst = {"captured": all(bool(r.get("captured", False)) for r in rows)}
    for metric in PREDICATES:
        vals = [_safe_float(r.get(metric, 0.0)) for r in rows]
        better = (config.PREDICATE_CATALOG.get(metric) or {}).get("better", "min")
        worst[metric] = float(min(vals) if better == "max" else max(vals))
    return worst


def _check_with_safety(metrics, worst_metrics, gs, strict_safety=False):
    """常规均值判定 + 可选安全指标最差种子严格判定，并返回安全告警列表。"""
    ok, violations = spec_eval.check_satisfied(metrics, gs)
    warnings = []
    if worst_metrics:
        if worst_metrics.get("collision_steps", 0.0) > 0.0:
            warnings.append(
                "存在单一种子发生短暂碰撞（worst collision_steps={}）".format(
                    int(round(worst_metrics["collision_steps"]))))
        if strict_safety:
            w_ok, w_viols = spec_eval.check_satisfied(worst_metrics, gs)
            safety_viols = [
                v for v in w_viols
                if isinstance(v, dict) and v.get("metric") in ("collision_steps", "min_pair_dist")
            ]
            if safety_viols:
                ok = False
                for sv in safety_viols:
                    sv_copy = dict(sv)
                    sv_copy["scope"] = "worst_seed"
                    violations.append(sv_copy)
    return ok, violations, warnings


def _empty_result(grounded_spec, needs_user=True, attribution=None,
                  relax_history=None, total_evals=0):
    return {
        "passed": False,
        "needs_user": bool(needs_user),
        "best_strategy": None,
        "best_params": None,
        "best_score": float("inf"),
        "metrics": None,
        "worst_seed_metrics": {},
        "safety_warnings": [],
        "per_seed": [],
        "violations": [],
        "grounded_spec": grounded_spec,
        "attribution": attribution,
        "relax_history": list(relax_history or []),
        "total_evals": int(total_evals),
    }


# ----------------------------------------------------------------------
# 对外主入口
# ----------------------------------------------------------------------
def solve_and_verify(spec, scenario, calib, fidelity="B2", executor="ideal",
                     strategies_to_try=None, bo_budget=25, eval_seeds=(0, 1, 2),
                     search_seed=0, ctrl_params=None, auto_attribute=True,
                     max_relax_rounds=0, strict_safety=False,
                     retry_on_search_failure=False):
    """端到端运行下游 A：规约落地 -> 静态门控 -> 策略枚举/BO 求解 -> 多种子验证 -> 归因（可选自动放松）。

    参数：
      spec              : 语义规约（含 level/priority，经 grounder.ground_by_rules 落地）
                          或已落地规约（含 thresholds，直接使用）
      scenario          : "straight" | "greedy" | "cross"
      calib             : calibrate.calibrate_environment 产出的标定档案 dict
      fidelity          : "B1" | "B2" | "B3"
      executor          : "ideal" | "pid_bare" | "pid_aw_lpf"
      strategies_to_try : 可选策略名列表，默认遍历全部 4 类策略
      bo_budget         : 每个策略的 BO 评估预算
      eval_seeds        : 最终复核的随机种子元组
      auto_attribute    : 未达标时是否运行 diagnose.diagnose_failure
      max_relax_rounds  : 仅当 spec 为语义规约时，允许按 priority 自动放松的最多轮数（默认 0 不自动放松）

    返回 dict:
      {
        "passed": bool,
        "needs_user": bool,
        "best_strategy": str | None,
        "best_params": dict | None,
        "best_score": float,
        "metrics": dict | None,           # eval_seeds 均值聚合
        "per_seed": list[dict],
        "violations": list[dict],
        "grounded_spec": dict,
        "attribution": dict | None,
        "relax_history": list[dict],
        "total_evals": int,
      }
    """
    if not isinstance(spec, dict):
        return _empty_result({}, needs_user=True)

    chosen = list(strategies_to_try) if strategies_to_try \
        else list(strategies.list_strategies())
    if not chosen:
        chosen = list(strategies.list_strategies())

    seeds = tuple(int(s) for s in (eval_seeds or (search_seed,)))
    if not seeds:
        seeds = (int(search_seed),)

    relax_history = []
    attribution = None
    total_evals = 0
    best = None

    # ---- 1) 规约落地 ----
    is_semantic = ("thresholds" not in spec) and any(
        k in spec for k in ("constraints", "objectives", "level"))

    if is_semantic:
        grounded_result = grounder.ground_by_rules(spec, calib, scenario)
        grounded_spec = grounded_result.get("grounded_spec") or {}
        validation = grounded_result.get("validation") or {}
        unmeasurable = grounded_result.get("unmeasurable") or []
        needs_user = bool(grounded_result.get("needs_user"))
        current_semantic = copy.deepcopy(spec)
        # 不可测项或规约本身非法：直接请人，不浪费仿真预算
        if needs_user and (unmeasurable or
                           not validation.get("valid", True)):
            return _empty_result(grounded_spec, True,
                                 attribution=attribution,
                                 relax_history=relax_history,
                                 total_evals=total_evals)
    else:
        grounded_spec = dict(spec)
        validation = spec_eval.validate_spec(grounded_spec)
        unmeasurable = list(validation.get("unexecutable") or [])
        needs_user = bool(unmeasurable or
                          validation.get("needs_confirmation") or
                          not validation.get("valid", True))
        current_semantic = None
        if unmeasurable or not validation.get("valid", True):
            return _empty_result(grounded_spec, True,
                                 attribution=attribution,
                                 relax_history=relax_history,
                                 total_evals=total_evals)

    ref_scales = _ref_scales(calib, scenario)
    score_fn = spec_eval.compile_score(grounded_spec, ref_scales=ref_scales)

    all_tried = set(chosen) >= set(strategies.list_strategies())

    # ---- 2) 每个策略 BO 优化 + 多种子复核 ----
    def _run_all(gs, sfn):
        nonlocal total_evals
        best_local = None
        for name in chosen:
            try:
                res = solver.optimize_strategy(
                    name, scenario, sfn,
                    fidelity=fidelity, executor=executor, searcher="bo",
                    budget=bo_budget, search_seed=search_seed,
                    eval_seeds=(int(search_seed),),
                    ctrl_params=ctrl_params)
            except Exception:
                continue

            total_evals += int(res.get("n_evals", 0) or 0)
            params = res.get("best_params") or {}
            try:
                metrics, rows = _aggregate(
                    scenario, seeds, params, name,
                    fidelity, executor, ctrl_params)
            except Exception:
                continue
            total_evals += len(seeds)

            worst = _worst_seed_metrics(rows)
            ok, violations, warnings = _check_with_safety(
                metrics, worst, gs, strict_safety=strict_safety)
            score = _safe_score(sfn, metrics)
            candidate = {
                "strategy": str(name),
                "params": dict(params),
                "metrics": metrics,
                "worst_seed_metrics": worst,
                "safety_warnings": warnings,
                "per_seed": rows,
                "violations": violations,
                "passed": bool(ok),
                "score": float(score),
            }
            if best_local is None or _rank(candidate) < _rank(best_local):
                best_local = candidate
        return best_local

    # ---- 3) 自动归因（未达标时）----
    def _attribute(current_best, gs, sfn):
        nonlocal attribution, total_evals
        if not auto_attribute:
            return current_best
        failed = current_best["strategy"] if current_best else chosen[0]
        try:
            attribution = diagnose.diagnose_failure(
                gs, calib, scenario, failed,
                best_metrics=(current_best.get("metrics")
                              if current_best else None),
                fidelity=fidelity, executor=executor,
                ctrl_params=ctrl_params,
                ref_scales=_ref_scales(calib, scenario),
                all_strategies_tried=all_tried)
        except Exception:
            attribution = None
            return current_best

        total_evals += int(attribution.get("probe_evals", 0) or 0)

        if (attribution.get("root_cause") == "search_failure" and
                attribution.get("probe_found_params")):
            params = attribution["probe_found_params"]
            try:
                metrics, rows = _aggregate(
                    scenario, seeds, params, failed,
                    fidelity, executor, ctrl_params)
            except Exception:
                return current_best
            total_evals += len(seeds)

            worst = _worst_seed_metrics(rows)
            ok, violations, warnings = _check_with_safety(
                metrics, worst, gs, strict_safety=strict_safety)
            candidate = {
                "strategy": str(failed),
                "params": dict(params),
                "metrics": metrics,
                "worst_seed_metrics": worst,
                "safety_warnings": warnings,
                "per_seed": rows,
                "violations": violations,
                "passed": bool(ok),
                "score": _safe_score(sfn, metrics),
            }
            if ok or current_best is None or \
                    _rank(candidate) < _rank(current_best):
                current_best = candidate

        # 若归因确认为 search_failure 且仍未达标，可选针对推荐策略执行一次定向增预算多种子精搜
        if (retry_on_search_failure and attribution.get("root_cause") == "search_failure"
                and (current_best is None or not current_best.get("passed"))):
            hint_strat = (
                attribution.get("recommended_strategy")
                or ((attribution.get("static_report") or {}).get("best_strategy_hint"))
                or failed
            )
            if hint_strat not in chosen:
                hint_strat = failed
            boost_budget = max(int(bo_budget) * 2, 20)
            try:
                res_b = solver.optimize_strategy(
                    hint_strat, scenario, sfn,
                    fidelity=fidelity, executor=executor, searcher="bo",
                    budget=boost_budget, search_seed=int(search_seed) + 7,
                    eval_seeds=seeds, ctrl_params=ctrl_params)
                total_evals += int(res_b.get("n_evals", 0) or 0)
                params_b = res_b.get("best_params") or {}
                metrics_b, rows_b = _aggregate(
                    scenario, seeds, params_b, hint_strat,
                    fidelity, executor, ctrl_params)
                total_evals += len(seeds)
                worst_b = _worst_seed_metrics(rows_b)
                ok_b, viols_b, warns_b = _check_with_safety(
                    metrics_b, worst_b, gs, strict_safety=strict_safety)
                cand_b = {
                    "strategy": str(hint_strat),
                    "params": dict(params_b),
                    "metrics": metrics_b,
                    "worst_seed_metrics": worst_b,
                    "safety_warnings": warns_b,
                    "per_seed": rows_b,
                    "violations": viols_b,
                    "passed": bool(ok_b),
                    "score": _safe_score(sfn, metrics_b),
                }
                if ok_b or current_best is None or _rank(cand_b) < _rank(current_best):
                    current_best = cand_b
            except Exception:
                pass
        return current_best

    best = _run_all(grounded_spec, score_fn)

    if best is None or not best.get("passed"):
        best = _attribute(best, grounded_spec, score_fn)

    # ---- 4) 语义规约自动放松闭环 ----
    if (best is None or not best.get("passed")) and \
            int(max_relax_rounds) > 0 and is_semantic:
        current_semantic = copy.deepcopy(spec)
        for rnd in range(int(max_relax_rounds)):
            stuck = attribution.get("stuck_metric") if attribution else None
            rx = grounder.relax_spec(current_semantic, stuck_metric=stuck)
            relax_history.append({
                "round": int(rnd),
                "relaxed": bool(rx.get("relaxed")),
                "action": rx.get("action"),
                "relaxed_metric": rx.get("relaxed_metric"),
                "old_level": rx.get("old_level"),
                "new_level": rx.get("new_level"),
                "reason": rx.get("reason"),
            })
            if not rx.get("relaxed"):
                needs_user = True
                break

            current_semantic = rx.get("spec") or current_semantic
            grounded_result = grounder.ground_by_rules(
                current_semantic, calib, scenario)
            grounded_spec = grounded_result.get("grounded_spec") or \
                grounded_spec
            g_validation = grounded_result.get("validation") or {}
            if grounded_result.get("needs_user") and (
                    grounded_result.get("unmeasurable") or
                    not g_validation.get("valid", True)):
                needs_user = True
                break

            score_fn = spec_eval.compile_score(
                grounded_spec, ref_scales=_ref_scales(calib, scenario))
            candidate = _run_all(grounded_spec, score_fn)
            if candidate is not None:
                best = candidate
            if best is not None and best.get("passed"):
                break

            best = _attribute(best, grounded_spec, score_fn)
            if best is not None and best.get("passed"):
                break

    # ---- 5) 最终 needs_user 判定 ----
    if best is not None and best.get("passed"):
        pass  # 保留落地阶段产生的 needs_user（例如用户数字冲突/代理指标待确认）
    elif attribution is not None:
        if attribution.get("recommended_action") == "relax_or_ask":
            needs_user = True

    return {
        "passed": bool(best is not None and best.get("passed")),
        "needs_user": bool(needs_user),
        "best_strategy": (best.get("strategy") if best is not None else None),
        "best_params": (best.get("params") if best is not None else None),
        "best_score": (float(best.get("score", float("inf")))
                       if best is not None else float("inf")),
        "metrics": (best.get("metrics") if best is not None else None),
        "worst_seed_metrics": (best.get("worst_seed_metrics") if best is not None else {}),
        "safety_warnings": (best.get("safety_warnings") if best is not None else []),
        "per_seed": (best.get("per_seed") if best is not None else []),
        "violations": (best.get("violations") if best is not None else []),
        "grounded_spec": grounded_spec,
        "attribution": attribution,
        "relax_history": relax_history,
        "total_evals": int(total_evals),
    }
