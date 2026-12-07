# -*- coding: utf-8 -*-
"""下游 A 三段式自动归因诊断器（支柱 ① 核心模块，取代旧 exec_layer 的线性网格）。

三段式归因逻辑：
1. Stage 1 — 标定联合可行域静态门控 (< 1 ms):
   在 calib["by_scenario"][scenario]["feasible_samples"] 中检查是否存在满足 grounded_spec
   全部约束的样本（同时检查单维越界与联合越界）。
   - 若单维严格越过标定包络极值（带安全余量 margin）或联合采样命中率为 0 且经低成本
     跨策略反查无解 → 判 "spec_infeasible"，给出精确卡住的约束 `stuck_metric` 及与可行边界的差距 `gap`。
2. Stage 2 — 单策略族低成本反查 (LHS 采样 + 最优点邻域局部精修):
   给定失败的策略族与 grounded_spec，做 `n_probe`（默认 60）次 LHS 探测 + 对前 3 个最好点做局部微调：
   - 若反查找到可行解 → 判 "search_failure"（说明策略族能做到，只是 BO 预算不足/落入坏盆地）；
   - 若反查仍无可行解 → 判 "policy_infeasible"（说明该策略族不适配该规约，应换策略族）。
3. Stage 3 — 跨策略族汇总判定:
   若策略库里存在其他策略在标定样本或反查中有解 → 判 "policy_infeasible" 并推荐 `recommended_strategy`；
   若所有策略均不可行 → 判 "spec_infeasible"，精确定位瓶颈约束 `stuck_metric` 与离可行域的距离，
   返回给上游触发 relax_spec 或请人澄清。
"""
import math

import numpy as np

from . import calibrate
from . import config
from . import sim_env
from . import solver
from . import spec_eval
from . import strategies

PREDICATES = tuple(config.PREDICATE_CATALOG.keys())


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------
def _sample_metrics(sample):
    """把标定 feasible_sample 变成 check_satisfied 能吃的指标字典。"""
    m = {}
    for metric in PREDICATES:
        try:
            v = float(sample.get(metric, 0.0))
        except (TypeError, ValueError):
            v = 0.0
        if not math.isfinite(v):
            v = 0.0
        m[metric] = v
    m["captured"] = True
    return m


def _unit_to_params(st, u):
    u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
    return st.clip({
        n: float(st.params[n][0] +
                 float(u[i]) * (st.params[n][1] - st.params[n][0]))
        for i, n in enumerate(st.names)
    })


def _safe_score(score_fn, metrics):
    try:
        sc = float(score_fn(metrics))
    except Exception:
        sc = 1e12
    if not math.isfinite(sc):
        sc = 1e12
    return float(sc)


# ----------------------------------------------------------------------
# Stage 1
# ----------------------------------------------------------------------
def check_static_feasibility(grounded_spec, calib, scenario, strategy=None):
    """Stage 1: 在标定可行样本集上检查单维与联合可达性（<1 ms）。

    返回 dict:
      {
        "joint_hits": int,
        "multi_seed_hits": int,               # 跨全部标定种子一致命中的参数组数
        "has_multi_seed": bool,               # 档案是否支持跨种子复核
        "fragile_feasibility": bool,          # 仅 1 个单种子偶然命中、跨种子 0 命中
        "total_feasible_samples": int,
        "joint_rate": float,
        "single_dim_infeasible": list[dict],  # 严超单维极值的约束列表
        "bottleneck_metric": str | None,      # 导致最多样本淘汰的瓶颈约束
        "bottleneck_gap": float,              # 阈值距离当前环境可达边界的绝对差值
        "best_strategy_hint": str | None,     # 命中率最高（或最接近可行）的策略族
      }
    """
    sc = ((calib or {}).get("by_scenario") or {}).get(scenario) or {}
    all_feasible = list(sc.get("feasible_samples") or [])

    samples = all_feasible
    if strategy is not None:
        samples = [s for s in all_feasible
                   if str(s.get("strategy")) == str(strategy)]

    constraints = spec_eval._constraint_clauses(grounded_spec or {})

    joint_hits = 0
    violation_counts = {}
    gap_sums = {}
    group_hit_seeds = {}
    for sample in samples:
        metrics = _sample_metrics(sample)
        ok, violations = spec_eval.check_satisfied(metrics, grounded_spec)
        if ok:
            joint_hits += 1
        if "param_idx" in sample:
            try:
                key = (str(sample.get("strategy")),
                       int(sample.get("param_idx")))
            except (TypeError, ValueError):
                key = None
            if key is not None:
                hit_seeds = group_hit_seeds.setdefault(key, set())
                if ok:
                    try:
                        hit_seeds.add(int(sample.get("seed", 0)))
                    except (TypeError, ValueError):
                        pass
        for v in violations:
            metric = str(v.get("metric"))
            violation_counts[metric] = violation_counts.get(metric, 0) + 1
            gap_sums[metric] = gap_sums.get(metric, 0.0) + \
                float(v.get("gap", 0.0))

    # ---- 跨种子一致命中（对抗单样本离群点） ----
    cal_seeds = list((calib or {}).get("seeds") or [])
    has_multi_seed = bool(len(cal_seeds) >= 2 and group_hit_seeds)
    multi_seed_hits = int(joint_hits)
    if has_multi_seed:
        multi_seed_hits = 0
        for _key, hit_seeds in group_hit_seeds.items():
            if len(hit_seeds) >= len(cal_seeds):
                multi_seed_hits += 1
    fragile_feasibility = bool(
        has_multi_seed and joint_hits > 0 and
        multi_seed_hits == 0 and joint_hits < 2)

    # ---- 单维包络硬检查 ----
    single_dim = []
    for clause in constraints:
        metric = clause.get("metric")
        if not metric:
            continue
        metric = str(metric)
        thr = spec_eval._threshold_value(clause, grounded_spec, metric)
        if thr is None:
            continue
        try:
            thr = float(thr)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(thr):
            continue
        dirn = spec_eval._canon_dir(clause.get("dir"), metric)
        try:
            cmin = calibrate.get_quantile_value(
                calib, scenario, metric, 0.0, strategy=strategy)
            cmax = calibrate.get_quantile_value(
                calib, scenario, metric, 1.0, strategy=strategy)
        except Exception:
            cmin = cmax = None
        if cmin is None or cmax is None:
            continue
        try:
            cmin = float(cmin)
            cmax = float(cmax)
        except (TypeError, ValueError):
            continue
        if not (math.isfinite(cmin) and math.isfinite(cmax)):
            continue

        gap = 0.0
        if dirn in ("<=", "<") and thr < cmin * 0.98:
            gap = cmin - thr
        elif dirn in (">=", ">") and thr > cmax * 1.02:
            gap = thr - cmax
        if gap > 0.0:
            single_dim.append({
                "metric": metric,
                "threshold": float(thr),
                "dir": dirn,
                "calib_min": float(cmin),
                "calib_max": float(cmax),
                "gap": float(gap),
            })

    # ---- 瓶颈约束 ----
    bottleneck_metric = None
    bottleneck_gap = 0.0
    if single_dim:
        worst = max(single_dim, key=lambda z: z["gap"])
        bottleneck_metric = worst["metric"]
        bottleneck_gap = float(worst["gap"])
    elif violation_counts:
        def _rank(item):
            metric, count = item
            avg_gap = gap_sums.get(metric, 0.0) / max(count, 1)
            return (count, avg_gap)

        bottleneck_metric, count = max(
            violation_counts.items(), key=_rank)
        bottleneck_gap = float(gap_sums.get(bottleneck_metric, 0.0) /
                               max(count, 1))

    # ---- 跨策略提示（不受 strategy 过滤影响）----
    groups = {}
    for sample in all_feasible:
        nm = str(sample.get("strategy"))
        groups.setdefault(nm, []).append(sample)

    strategy_stats = {}
    for nm, group in groups.items():
        hits = 0
        gap_sum = 0.0
        for sample in group:
            metrics = _sample_metrics(sample)
            ok, violations = spec_eval.check_satisfied(metrics, grounded_spec)
            if ok:
                hits += 1
            else:
                gap_sum += sum(float(v.get("gap", 0.0)) for v in violations)
        strategy_stats[nm] = {
            "joint_hits": int(hits),
            "n_samples": int(len(group)),
            "avg_violation": float(gap_sum / float(len(group))) if group else 0.0,
        }

    best_strategy_hint = None
    if strategy_stats:
        max_hits = max(v["joint_hits"] for v in strategy_stats.values())
        if max_hits > 0:
            candidates = [nm for nm, v in strategy_stats.items()
                          if v["joint_hits"] == max_hits]
        else:
            candidates = list(strategy_stats.keys())
        best_strategy_hint = min(
            candidates,
            key=lambda nm: (strategy_stats[nm]["avg_violation"],
                            -strategy_stats[nm]["joint_hits"]))

    total = len(samples)
    return {
        "joint_hits": int(joint_hits),
        "multi_seed_hits": int(multi_seed_hits),
        "has_multi_seed": bool(has_multi_seed),
        "fragile_feasibility": bool(fragile_feasibility),
        "total_feasible_samples": int(total),
        "joint_rate": float(joint_hits) / float(total) if total else 0.0,
        "single_dim_infeasible": single_dim,
        "bottleneck_metric": bottleneck_metric,
        "bottleneck_gap": float(bottleneck_gap),
        "best_strategy_hint": best_strategy_hint,
        "violation_counts": violation_counts,
        "strategy_hits": {nm: v["joint_hits"]
                          for nm, v in strategy_stats.items()},
        "by_strategy": strategy_stats,
    }


# ----------------------------------------------------------------------
# Stage 2
# ----------------------------------------------------------------------
def probe_strategy_feasibility(strategy_name, scenario, grounded_spec,
                               fidelity="B2", executor="ideal",
                               n_probe=50, seed=101, eval_seed=0,
                               ctrl_params=None, ref_scales=None):
    """Stage 2: 单策略族低成本反查（LHS 探测 + 邻域局部精修）。

    返回 dict:
      {
        "has_feasible": bool,
        "n_evals": int,
        "best_params": dict,
        "best_metrics": dict,
        "best_score": float,
        "violations": list[dict],
      }
    """
    st = strategies.get_strategy(strategy_name)
    n_probe = max(0, int(n_probe))
    rng = np.random.default_rng(int(seed))
    pts = solver.lhs(n_probe, st.dim, rng)

    score_fn = spec_eval.compile_score(grounded_spec, ref_scales=ref_scales)

    records = []
    n_evals = 0

    def evaluate(u):
        nonlocal n_evals
        params = _unit_to_params(st, u)
        metrics = sim_env.rollout(
            scenario, int(eval_seed), params, strategy=strategy_name,
            fidelity=fidelity, executor=executor, ctrl_params=ctrl_params)
        ok, violations = spec_eval.check_satisfied(metrics, grounded_spec)
        sc = _safe_score(score_fn, metrics)
        n_evals += 1
        rec = {
            "u": np.asarray(u, dtype=float).copy(),
            "params": params,
            "metrics": metrics,
            "score": float(sc),
            "ok": bool(ok),
            "violations": violations,
        }
        records.append(rec)
        return rec

    def result(rec, has_feasible):
        return {
            "has_feasible": bool(has_feasible),
            "n_evals": int(n_evals),
            "best_params": dict(rec["params"]) if rec else {},
            "best_metrics": dict(rec["metrics"]) if rec else {},
            "best_score": float(rec["score"]) if rec else float("inf"),
            "violations": list(rec["violations"]) if rec else [],
        }

    # ---- LHS 粗探测：一旦命中立即返回 ----
    for u in pts:
        rec = evaluate(u)
        if rec["ok"]:
            return result(rec, True)

    # ---- 对最优 2 个点做少量邻域扰动精修（总评估 <= n_probe + 12）----
    max_evals = n_probe + 12
    if records and n_evals < max_evals:
        ranked = sorted(records, key=lambda r: r["score"])
        seen = set()
        seeds_u = []
        for rec in ranked:
            key = tuple(np.round(rec["u"], 10))
            if key in seen:
                continue
            seen.add(key)
            seeds_u.append(rec)
            if len(seeds_u) >= 2:
                break

        steps = (0.12, 0.08, 0.05, 0.03, 0.02, 0.01)
        for base in seeds_u:
            for j, step in enumerate(steps):
                if n_evals >= max_evals:
                    break
                u = np.clip(
                    base["u"] + rng.normal(0.0, step, st.dim), 0.0, 1.0)
                rec = evaluate(u)
                if rec["ok"]:
                    return result(rec, True)

    best = None
    for rec in records:
        if best is None or rec["score"] < best["score"]:
            best = rec
    return result(best, bool(best and best["ok"]))


# ----------------------------------------------------------------------
# Stage 3 / 综合入口
# ----------------------------------------------------------------------
def _make_result(root_cause, stuck_metric, gap, action, recommended_strategy,
                 found_params, found_metrics, static_report, probe_evals):
    return {
        "root_cause": str(root_cause),
        "stuck_metric": stuck_metric,
        "gap_to_feasible": float(gap),
        "recommended_action": str(action),
        "recommended_strategy": recommended_strategy,
        "probe_found_params": (dict(found_params)
                               if found_params is not None else None),
        "probe_found_metrics": (dict(found_metrics)
                                if found_metrics is not None else None),
        "static_report": static_report,
        "probe_evals": int(probe_evals),
    }


def diagnose_failure(grounded_spec, calib, scenario, failed_strategy,
                     best_metrics=None, fidelity="B2", executor="ideal",
                     n_probe=50, seed=101, eval_seed=0, ctrl_params=None,
                     ref_scales=None, all_strategies_tried=False):
    """三段式综合归因入口。

    返回 dict:
      {
        "root_cause": "spec_infeasible" | "policy_infeasible" | "search_failure",
        "stuck_metric": str | None,
        "gap_to_feasible": float,
        "recommended_action": "relax_or_ask" | "switch_strategy" | "increase_budget",
        "recommended_strategy": str | None,
        "probe_found_params": dict | None,
        "probe_found_metrics": dict | None,
        "static_report": dict,
        "probe_evals": int,
      }
    """
    # ---- Stage 1: 零成本静态门控 ----
    static_report = check_static_feasibility(
        grounded_spec, calib, scenario)
    if static_report.get("single_dim_infeasible"):
        return _make_result(
            "spec_infeasible",
            static_report.get("bottleneck_metric"),
            static_report.get("bottleneck_gap", 0.0),
            "relax_or_ask",
            None,
            None,
            None,
            static_report,
            0,
        )

    # ---- Stage 2: 单策略低成本反查 ----
    probe = probe_strategy_feasibility(
        failed_strategy, scenario, grounded_spec,
        fidelity=fidelity, executor=executor,
        n_probe=n_probe, seed=seed, eval_seed=eval_seed,
        ctrl_params=ctrl_params, ref_scales=ref_scales,
    )
    probe_evals = int(probe.get("n_evals", 0))

    if probe.get("has_feasible"):
        return _make_result(
            "search_failure",
            None,
            0.0,
            "increase_budget",
            None,
            probe.get("best_params"),
            probe.get("best_metrics"),
            static_report,
            probe_evals,
        )

    # 若标定档案已直接证实 failed_strategy 存在多个可行样本，则仍属搜索未收敛而非策略不可行
    self_hits = int((static_report.get("strategy_hits") or {}).get(str(failed_strategy), 0))
    if self_hits >= 2:
        return _make_result(
            "search_failure",
            None,
            0.0,
            "increase_budget",
            None,
            None,
            None,
            static_report,
            probe_evals,
        )

    # ---- Stage 3: 跨策略汇总判定 ----
    hint = static_report.get("best_strategy_hint")
    hint_hits = int((static_report.get("strategy_hits") or {}).get(hint, 0)) \
        if hint else 0

    if (not all_strategies_tried) and hint and \
            str(hint) != str(failed_strategy) and hint_hits > 0:
        return _make_result(
            "policy_infeasible",
            None,
            0.0,
            "switch_strategy",
            hint,
            None,
            None,
            static_report,
            probe_evals,
        )

    return _make_result(
        "spec_infeasible",
        static_report.get("bottleneck_metric"),
        static_report.get("bottleneck_gap", 0.0),
        "relax_or_ask",
        None,
        None,
        None,
        static_report,
        probe_evals,
    )
