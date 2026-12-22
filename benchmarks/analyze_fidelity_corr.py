# -*- coding: utf-8 -*-
"""Day 1 双保真度相关性摸底脚本。

在统一 LHS 采样点与随机种子上，将低保真执行器（默认 ``ideal`` /
``pid_aw_lpf``）的围捕结果与 6-DOF ``otter`` 标定档案逐点配对，量化：

* 捕获 / 安全（捕获且零碰撞）二分类一致性；
* 共捕获配对上的指标秩相关与 Pearson 相关；
* 全配对（未捕获按 ``T_SIM=120 s`` 截尾）的 capture_time 秩相关；
* 按场景、按策略的分组诊断；
* ideal 与 pid_aw_lpf 的综合推荐（供 Week 2 MF-LABO 选择低保真源）。

在 ``ship_code/`` 根目录运行::

    python -m benchmarks.analyze_fidelity_corr \
        --fidelities B2,B3 --low-executors ideal,pid_aw_lpf \
        --out-json results/day1_fidelity_corr.json
"""
from __future__ import annotations

import argparse
import datetime
import json
import math
import os
import time

import numpy as np

from downstream import calibrate, llambo_warmstart, sim_env, strategies

CORR_METRICS = (
    "capture_time",
    "min_pair_dist",
    "sector_gap",
    "path_length",
    "collision_steps",
)
DEFAULT_TRUNC_CAPTURE_TIME = 120.0
_SCORE_FORMULA = (
    "score = 0.50*((spearman_rho+1)/2) + 0.30*safe_f1 + "
    "0.10*capture_accuracy + 0.10*(min_avg_ms/avg_ms)"
)


# ----------------------------------------------------------------------
# 精确统计工具（纯 numpy / 标准库）
# ----------------------------------------------------------------------
def _safe_float(value, default=0.0):
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def pearson_r(xs, ys):
    """Pearson 相关系数。

    长度（取两序列较短长度）< 3、存在非有限值、或任一序列零方差时返回
    ``None``；否则返回有限 ``float``。
    """
    try:
        xs = list(xs)
        ys = list(ys)
    except TypeError:
        return None
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xv = []
    yv = []
    for i in range(n):
        x = _safe_float(xs[i], None)
        y = _safe_float(ys[i], None)
        if x is None or y is None:
            return None
        xv.append(x)
        yv.append(y)
    xa = np.asarray(xv, dtype=float)
    ya = np.asarray(yv, dtype=float)
    xc = xa - float(np.mean(xa))
    yc = ya - float(np.mean(ya))
    sx = float(np.sqrt(np.dot(xc, xc)))
    sy = float(np.sqrt(np.dot(yc, yc)))
    if sx <= 1e-12 or sy <= 1e-12:
        return None
    r = float(np.dot(xc, yc) / (sx * sy))
    if not math.isfinite(r):
        return None
    return float(min(1.0, max(-1.0, r)))


def _average_ranks(values):
    """返回 tie-aware 平均秩（1-based，并列取平均秩）。"""
    vals = [float(v) for v in values]
    n = len(vals)
    ranks = [0.0] * n
    order = sorted(range(n), key=lambda i: vals[i])
    i = 0
    while i < n:
        j = i + 1
        while j < n and vals[order[j]] == vals[order[i]]:
            j += 1
        avg_rank = 0.5 * ((i + 1) + j)
        for k in range(i, j):
            ranks[order[k]] = avg_rank
        i = j
    return ranks


def spearman_rho(xs, ys):
    """Spearman 秩相关系数（并列用平均秩处理）。

    长度 < 3、存在非有限值或任一序列零方差时返回 ``None``。
    """
    try:
        xs = list(xs)
        ys = list(ys)
    except TypeError:
        return None
    n = min(len(xs), len(ys))
    if n < 3:
        return None
    xv = []
    yv = []
    for i in range(n):
        x = _safe_float(xs[i], None)
        y = _safe_float(ys[i], None)
        if x is None or y is None:
            return None
        xv.append(x)
        yv.append(y)
    if len(set(xv)) < 2 or len(set(yv)) < 2:
        return None
    return pearson_r(_average_ranks(xv), _average_ranks(yv))


def binary_agreement(low_flags, high_flags):
    """二分类一致性统计。

    ``low_flags`` 为低保真预测（正例表示捕获/安全），``high_flags`` 为
    6-DOF Otter 真值。返回 n/tp/fp/tn/fn 与 accuracy/precision/recall/f1
    以及两边的正例率 low_rate/high_rate。
    """
    low = [bool(v) for v in low_flags]
    high = [bool(v) for v in high_flags]
    if len(low) != len(high):
        raise ValueError(
            "low_flags 与 high_flags 长度必须一致：%d vs %d"
            % (len(low), len(high)))
    n = len(low)
    tp = fp = tn = fn = 0
    for lf, hf in zip(low, high):
        if lf and hf:
            tp += 1
        elif lf and not hf:
            fp += 1
        elif (not lf) and (not hf):
            tn += 1
        else:
            fn += 1
    accuracy = float(tp + tn) / n if n else 0.0
    precision = float(tp) / (tp + fp) if (tp + fp) else 0.0
    recall = float(tp) / (tp + fn) if (tp + fn) else 0.0
    f1 = (2.0 * precision * recall / (precision + recall)
          if (precision + recall) else 0.0)
    low_rate = float(tp + fp) / n if n else 0.0
    high_rate = float(tp + fn) / n if n else 0.0
    return {
        "n": int(n),
        "tp": int(tp),
        "fp": int(fp),
        "tn": int(tn),
        "fn": int(fn),
        "accuracy": float(accuracy),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "low_rate": float(low_rate),
        "high_rate": float(high_rate),
    }


# ----------------------------------------------------------------------
# 配对分析与聚合
# ----------------------------------------------------------------------
def _is_zero_collision(value):
    return abs(_safe_float(value, 0.0)) <= 1e-9


def _capped_capture_time(captured, value, trunc):
    """捕获样本取实际 capture_time（不超过 T），未捕获按 trunc 截尾。"""
    trunc = float(trunc)
    if not captured:
        return trunc
    ct = _safe_float(value, trunc)
    if ct < 0.0:
        ct = 0.0
    return float(min(ct, trunc))


def _build_otter_map(calib):
    """建立 (scenario, strategy, param_idx, seed) -> otter feasible 样本索引。"""
    otter_map = {}
    by_scenario = calib.get("by_scenario") or {}
    if not isinstance(by_scenario, dict):
        return otter_map
    for scenario, block in by_scenario.items():
        if not isinstance(block, dict):
            continue
        rows = block.get("feasible_samples") or []
        if not isinstance(rows, (list, tuple)):
            continue
        for item in rows:
            if not isinstance(item, dict):
                continue
            try:
                key = (
                    str(scenario),
                    str(item.get("strategy")),
                    int(item.get("param_idx")),
                    int(item.get("seed")),
                )
            except (TypeError, ValueError):
                continue
            otter_map[key] = item
    return otter_map


def _co_captured(records):
    return [r for r in records
            if r["low_captured"] and r["otter_captured"]]


def _group_summary(records):
    low_cap = [r["low_captured"] for r in records]
    ot_cap = [r["otter_captured"] for r in records]
    all_low_ct = [r["low_capture_time"] for r in records]
    all_ot_ct = [r["otter_capture_time"] for r in records]
    co = _co_captured(records)
    rho_all = spearman_rho(all_low_ct, all_ot_ct)
    pearson_all = pearson_r(all_low_ct, all_ot_ct)
    co_rho = spearman_rho(
        [r["low_metrics"]["capture_time"] for r in co],
        [r["otter_metrics"]["capture_time"] for r in co],
    )
    return {
        "n_pairs": int(len(records)),
        "capture_agreement": binary_agreement(low_cap, ot_cap),
        "safe_agreement": binary_agreement(
            [r["low_safe"] for r in records],
            [r["otter_safe"] for r in records],
        ),
        "capture_time": {
            "n": int(len(records)),
            "spearman_rho": rho_all,
            "pearson_r": pearson_all,
            "n_co_captured": int(len(co)),
            "co_captured_spearman_rho": co_rho,
        },
        "capture_time_spearman_rho": rho_all,
    }


def _overall_summary(records, low_ms_values):
    base = _group_summary(records)
    co = _co_captured(records)
    n_co = len(co)
    metrics_corr = {}
    for metric in CORR_METRICS:
        low_vals = [r["low_metrics"][metric] for r in co]
        otter_vals = [r["otter_metrics"][metric] for r in co]
        if n_co:
            mean_low = float(sum(low_vals) / float(n_co))
            mean_otter = float(sum(otter_vals) / float(n_co))
        else:
            mean_low = 0.0
            mean_otter = 0.0
        metrics_corr[metric] = {
            "n": int(n_co),
            "spearman_rho": spearman_rho(low_vals, otter_vals),
            "pearson_r": pearson_r(low_vals, otter_vals),
            "mean_low": mean_low,
            "mean_otter": mean_otter,
            "mean_bias_otter_minus_low": float(mean_otter - mean_low),
        }
    avg_low_ms = (
        float(sum(low_ms_values) / float(len(low_ms_values)))
        if low_ms_values else 0.0
    )
    base["n_co_captured"] = int(n_co)
    base["avg_low_ms"] = avg_low_ms
    base["metrics_corr"] = metrics_corr
    base["all_pairs_capture_time_corr"] = {
        "n": int(len(records)),
        "spearman_rho": base["capture_time"]["spearman_rho"],
        "pearson_r": base["capture_time"]["pearson_r"],
    }
    return base


def analyze_fidelity_pair(calib, fidelity=None, low_executor="ideal",
                          scenarios=None, strategy_names=None,
                          n_samples_per_strategy=None, seeds=None,
                          trunc_capture_time=None):
    """对单个 (fidelity, low_executor) 与 6-DOF Otter 做逐点对齐分析。

    数据对齐规则：从 ``calib["by_scenario"][sc]["feasible_samples"]`` 建立
    ``(scenario, strategy, param_idx, seed) -> otter_sample`` 索引；出现的点
    视为 ``otter_captured=True``，未出现的点视为未捕获。参数优先取 Otter
    样本中的 ``"params"``，缺失时调用
    :func:`downstream.llambo_warmstart.reconstruct_sample_params` 精确复原
    相同 LHS 参数向量，保证同点同种子严格配对。

    返回 dict 含 ``fidelity``、``low_executor``、``overall``、
    ``by_scenario`` 与 ``by_strategy``。
    """
    if not isinstance(calib, dict):
        raise TypeError("calib 必须是标定档案 dict")
    fidelity = str(
        fidelity if fidelity is not None else calib.get("fidelity", "B2"))
    low_executor = str(low_executor)

    scenarios = [
        str(s) for s in (
            scenarios if scenarios is not None
            else (calib.get("scenarios") or ("straight", "greedy", "cross")))
    ]
    strategy_names = [
        str(s) for s in (
            strategy_names if strategy_names is not None
            else (calib.get("strategies") or strategies.list_strategies()))
    ]

    n_per = (
        n_samples_per_strategy if n_samples_per_strategy is not None
        else calib.get("n_samples_per_strategy"))
    try:
        n_per = int(n_per)
    except (TypeError, ValueError):
        n_per = 0
    if n_per < 0:
        n_per = 0

    seeds = [
        int(s) for s in (
            seeds if seeds is not None
            else (calib.get("seeds") or (0, 1)))
    ]
    if not seeds:
        seeds = [0]

    trunc = float(
        DEFAULT_TRUNC_CAPTURE_TIME if trunc_capture_time is None
        else trunc_capture_time)
    if not math.isfinite(trunc) or trunc <= 0.0:
        trunc = float(DEFAULT_TRUNC_CAPTURE_TIME)

    otter_map = _build_otter_map(calib)
    records = []
    low_ms_values = []
    param_cache = {}

    for scenario in scenarios:
        for strategy_name in strategy_names:
            for param_idx in range(n_per):
                pidx = int(param_idx)
                point_key = (scenario, strategy_name, pidx)
                for seed in seeds:
                    sd = int(seed)
                    key = (scenario, strategy_name, pidx, sd)
                    otter_sample = otter_map.get(key)

                    raw_params = (
                        otter_sample.get("params")
                        if isinstance(otter_sample, dict) else None)
                    if isinstance(raw_params, dict) and raw_params:
                        params = dict(raw_params)
                    else:
                        if point_key in param_cache:
                            cached = param_cache[point_key]
                        else:
                            cached = llambo_warmstart.reconstruct_sample_params(
                                calib, scenario, strategy_name, pidx)
                            param_cache[point_key] = cached
                        if not isinstance(cached, dict) or not cached:
                            raise ValueError(
                                "无法重建参数向量：scenario=%s strategy=%s "
                                "param_idx=%d" % (scenario, strategy_name, pidx))
                        params = dict(cached)

                    t0 = time.perf_counter()
                    raw = sim_env.rollout(
                        scenario, sd, params, strategy=strategy_name,
                        fidelity=fidelity, executor=low_executor)
                    elapsed_ms = (time.perf_counter() - t0) * 1000.0
                    if not math.isfinite(elapsed_ms) or elapsed_ms < 0.0:
                        elapsed_ms = 0.0
                    low_ms_values.append(float(elapsed_ms))

                    raw = raw if isinstance(raw, dict) else {}
                    low_captured = bool(raw.get("captured", False))
                    low_safe = bool(
                        low_captured
                        and _is_zero_collision(raw.get("collision_steps", 0.0)))
                    low_metrics = {
                        metric: _safe_float(raw.get(metric, 0.0), 0.0)
                        for metric in CORR_METRICS
                    }

                    otter_captured = isinstance(otter_sample, dict)
                    if otter_captured:
                        otter_safe = bool(_is_zero_collision(
                            otter_sample.get("collision_steps", 0.0)))
                        otter_metrics = {
                            metric: _safe_float(
                                otter_sample.get(metric, 0.0), 0.0)
                            for metric in CORR_METRICS
                        }
                        otter_ct_raw = otter_sample.get("capture_time", trunc)
                    else:
                        otter_safe = False
                        otter_metrics = {metric: 0.0 for metric in CORR_METRICS}
                        otter_ct_raw = trunc

                    records.append({
                        "scenario": scenario,
                        "strategy": strategy_name,
                        "param_idx": pidx,
                        "seed": sd,
                        "low_executor": low_executor,
                        "low_captured": low_captured,
                        "low_safe": low_safe,
                        "low_metrics": low_metrics,
                        "low_capture_time": _capped_capture_time(
                            low_captured,
                            raw.get("capture_time", trunc), trunc),
                        "low_ms": float(elapsed_ms),
                        "otter_captured": otter_captured,
                        "otter_safe": otter_safe,
                        "otter_metrics": otter_metrics,
                        "otter_capture_time": _capped_capture_time(
                            otter_captured, otter_ct_raw, trunc),
                    })

    return {
        "fidelity": fidelity,
        "low_executor": low_executor,
        "overall": _overall_summary(records, low_ms_values),
        "by_scenario": {
            sc: _group_summary(
                [r for r in records if r["scenario"] == sc])
            for sc in scenarios
        },
        "by_strategy": {
            st: _group_summary(
                [r for r in records if r["strategy"] == st])
            for st in strategy_names
        },
    }


# ----------------------------------------------------------------------
# Week 2 MF-LABO 低保真源推荐
# ----------------------------------------------------------------------
def _executor_components(entry):
    entry = entry if isinstance(entry, dict) else {}
    overall = entry.get("overall")
    overall = overall if isinstance(overall, dict) else {}
    all_ct = overall.get("all_pairs_capture_time_corr")
    all_ct = all_ct if isinstance(all_ct, dict) else {}
    rho = all_ct.get("spearman_rho")
    if rho is None:
        metrics_corr = overall.get("metrics_corr")
        metrics_corr = metrics_corr if isinstance(metrics_corr, dict) else {}
        ct_mc = metrics_corr.get("capture_time")
        if isinstance(ct_mc, dict):
            rho = ct_mc.get("spearman_rho")
    safe_ag = overall.get("safe_agreement")
    safe_ag = safe_ag if isinstance(safe_ag, dict) else {}
    cap_ag = overall.get("capture_agreement")
    cap_ag = cap_ag if isinstance(cap_ag, dict) else {}
    return {
        "spearman_rho": _safe_float(rho, None),
        "safe_f1": _safe_float(safe_ag.get("f1"), 0.0),
        "capture_accuracy": _safe_float(cap_ag.get("accuracy"), 0.0),
        "avg_low_ms": max(
            0.0, _safe_float(overall.get("avg_low_ms"), 0.0)),
    }


def _score_components(components):
    positive_ms = [
        comp["avg_low_ms"] for comp in components.values()
        if comp["avg_low_ms"] > 0.0
    ]
    min_ms = min(positive_ms) if positive_ms else 0.0
    scored = {}
    for name, comp in components.items():
        rho = comp.get("spearman_rho")
        rho_val = _safe_float(rho, 0.0)
        rho_clip = min(1.0, max(-1.0, rho_val))
        rho_norm = 0.5 * (rho_clip + 1.0)
        avg_ms = max(0.0, _safe_float(comp.get("avg_low_ms"), 0.0))
        if avg_ms > 0.0 and min_ms > 0.0:
            speed_term = min_ms / avg_ms
        else:
            speed_term = 1.0 if avg_ms <= 0.0 else 0.0
        safe_f1 = _safe_float(comp.get("safe_f1"), 0.0)
        cap_acc = _safe_float(comp.get("capture_accuracy"), 0.0)
        score = (
            0.50 * rho_norm
            + 0.30 * safe_f1
            + 0.10 * cap_acc
            + 0.10 * speed_term
        )
        scored[name] = {
            "score": float(score),
            "rho_norm": float(rho_norm),
            "speed_term": float(speed_term),
            "spearman_rho_capture_time": rho,
            "safe_agreement_f1": float(safe_f1),
            "capture_agreement_accuracy": float(cap_acc),
            "avg_low_ms": float(avg_ms),
        }
    return scored


def _recommend_from_components(components):
    if not components:
        return {
            "recommended_low_executor": None,
            "scores": {},
            "summary": (
                "无可比较的低保真执行器结果，暂无法给出 Week 2 MF-LABO "
                "推荐。"),
            "score_formula": _SCORE_FORMULA,
        }
    scored = _score_components(components)
    names = list(scored.keys())
    best = max(
        names,
        key=lambda n: (
            scored[n]["score"],
            1.0 if n == "pid_aw_lpf" else 0.0,
            -float(names.index(n)),
        ),
    )
    bits = []
    for name in names:
        detail = scored[name]
        rho_text = _fmt_value(detail.get("spearman_rho_capture_time"), 3)
        bits.append(
            "{}: capture_time Spearman={}，safe_f1={:.3f}，"
            "捕获一致率={:.3f}，均耗={:.2f} ms，综合得分={:.3f}".format(
                name, rho_text, detail["safe_agreement_f1"],
                detail["capture_agreement_accuracy"],
                detail["avg_low_ms"], detail["score"]))
    summary = (
        "综合 capture_time 秩相关（权重 50%）、safe_agreement F1（30%）、"
        "捕获一致率（10%）与单次均耗（10%），Week 2 MF-LABO 推荐低保真源："
        "{}。{}。".format(best, "；".join(bits))
    )
    return {
        "recommended_low_executor": best,
        "scores": scored,
        "summary": summary,
        "score_formula": _SCORE_FORMULA,
    }


def build_recommendation(results_by_executor):
    """对同一保真度下的多个低保真执行器给出综合推荐。"""
    components = {}
    for name, entry in (results_by_executor or {}).items():
        components[str(name)] = _executor_components(entry)
    return _recommend_from_components(components)


def build_global_recommendation(results_by_fidelity):
    """跨保真度汇总各低保真执行器表现并给出全局推荐。"""
    entries_by_executor = {}
    for _fidelity, by_exec in (results_by_fidelity or {}).items():
        if not isinstance(by_exec, dict):
            continue
        for name, entry in by_exec.items():
            entries_by_executor.setdefault(str(name), []).append(entry)
    components = {}
    for name, entries in entries_by_executor.items():
        comps = [_executor_components(entry) for entry in entries]
        if not comps:
            continue
        rhos = [
            c["spearman_rho"] for c in comps
            if c["spearman_rho"] is not None
        ]
        denom = float(len(comps))
        components[name] = {
            "spearman_rho": (
                float(sum(rhos) / float(len(rhos))) if rhos else None),
            "safe_f1": float(sum(c["safe_f1"] for c in comps) / denom),
            "capture_accuracy": float(
                sum(c["capture_accuracy"] for c in comps) / denom),
            "avg_low_ms": float(
                sum(c["avg_low_ms"] for c in comps) / denom),
        }
    rec = _recommend_from_components(components)
    rec["per_fidelity"] = {
        str(fid): build_recommendation(by_exec)
        for fid, by_exec in (results_by_fidelity or {}).items()
    }
    return rec


# ----------------------------------------------------------------------
# Markdown 诊断报表
# ----------------------------------------------------------------------
def _fmt_value(value, digits=3):
    if value is None:
        return "n/a"
    try:
        v = float(value)
    except (TypeError, ValueError):
        return "n/a"
    if not math.isfinite(v):
        return "n/a"
    return ("{:." + str(int(digits)) + "f}").format(v)


def format_markdown_report(payload):
    payload = payload if isinstance(payload, dict) else {}
    cfg = payload.get("config")
    cfg = cfg if isinstance(cfg, dict) else {}
    results = payload.get("results")
    results = results if isinstance(results, dict) else {}

    lines = []
    lines.append("# Day 1 双保真度相关性摸底")
    lines.append("")
    lines.append("- fidelities: `{}`".format(
        ", ".join(str(x) for x in (cfg.get("fidelities") or []))))
    lines.append("- low_executors: `{}`".format(
        ", ".join(str(x) for x in (cfg.get("low_executors") or []))))
    lines.append("- trunc_capture_time: `{} s`".format(
        _fmt_value(cfg.get("trunc_capture_time"), 1)))
    lines.append("")

    lines.append("## Overall")
    lines.append("")
    lines.append(
        "| fidelity | low_executor | n_pairs | n_co_captured | "
        "cap_acc | cap_prec | cap_rec | cap_f1 | "
        "safe_acc | safe_prec | safe_rec | safe_f1 | "
        "ct_rho_all | ct_r_all | ct_rho_co | avg_low_ms |")
    lines.append(
        "|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"
        "---:|---:|---:|---:|")
    for fid, by_exec in results.items():
        if not isinstance(by_exec, dict):
            continue
        for exec_name, entry in by_exec.items():
            entry = entry if isinstance(entry, dict) else {}
            ov = entry.get("overall")
            ov = ov if isinstance(ov, dict) else {}
            ca = ov.get("capture_agreement")
            ca = ca if isinstance(ca, dict) else {}
            sa = ov.get("safe_agreement")
            sa = sa if isinstance(sa, dict) else {}
            cta = ov.get("all_pairs_capture_time_corr")
            cta = cta if isinstance(cta, dict) else {}
            mesh = ov.get("metrics_corr")
            mesh = mesh if isinstance(mesh, dict) else {}
            ct_mc = mesh.get("capture_time")
            ct_mc = ct_mc if isinstance(ct_mc, dict) else {}
            lines.append(
                "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | "
                "{} | {} | {} | {} | {} |".format(
                    fid, exec_name,
                    ov.get("n_pairs", 0), ov.get("n_co_captured", 0),
                    _fmt_value(ca.get("accuracy")),
                    _fmt_value(ca.get("precision")),
                    _fmt_value(ca.get("recall")),
                    _fmt_value(ca.get("f1")),
                    _fmt_value(sa.get("accuracy")),
                    _fmt_value(sa.get("precision")),
                    _fmt_value(sa.get("recall")),
                    _fmt_value(sa.get("f1")),
                    _fmt_value(cta.get("spearman_rho")),
                    _fmt_value(cta.get("pearson_r")),
                    _fmt_value(ct_mc.get("spearman_rho")),
                    _fmt_value(ov.get("avg_low_ms"), 2),
                ))

    lines.append("")
    lines.append("## Metrics correlation (co-captured pairs)")
    lines.append("")
    for fid, by_exec in results.items():
        if not isinstance(by_exec, dict):
            continue
        for exec_name, entry in by_exec.items():
            entry = entry if isinstance(entry, dict) else {}
            ov = entry.get("overall")
            ov = ov if isinstance(ov, dict) else {}
            mesh = ov.get("metrics_corr")
            mesh = mesh if isinstance(mesh, dict) else {}
            lines.append("### {} / {}".format(fid, exec_name))
            lines.append("")
            lines.append(
                "| metric | n | spearman_rho | pearson_r | mean_low | "
                "mean_otter | bias(otter-low) |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|")
            for metric, item in mesh.items():
                item = item if isinstance(item, dict) else {}
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} |".format(
                        metric, item.get("n", 0),
                        _fmt_value(item.get("spearman_rho")),
                        _fmt_value(item.get("pearson_r")),
                        _fmt_value(item.get("mean_low")),
                        _fmt_value(item.get("mean_otter")),
                        _fmt_value(item.get("mean_bias_otter_minus_low")),
                    ))
            lines.append("")

    lines.append("## By scenario")
    lines.append("")
    lines.append(
        "| fidelity | low_executor | scenario | n_pairs | cap_acc | cap_f1 | "
        "safe_acc | safe_f1 | ct_rho_all | ct_r_all | ct_rho_co |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fid, by_exec in results.items():
        if not isinstance(by_exec, dict):
            continue
        for exec_name, entry in by_exec.items():
            entry = entry if isinstance(entry, dict) else {}
            group = entry.get("by_scenario")
            group = group if isinstance(group, dict) else {}
            for sc, item in group.items():
                item = item if isinstance(item, dict) else {}
                ca = item.get("capture_agreement")
                ca = ca if isinstance(ca, dict) else {}
                sa = item.get("safe_agreement")
                sa = sa if isinstance(sa, dict) else {}
                ct = item.get("capture_time")
                ct = ct if isinstance(ct, dict) else {}
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | "
                    "{} |".format(
                        fid, exec_name, sc, item.get("n_pairs", 0),
                        _fmt_value(ca.get("accuracy")),
                        _fmt_value(ca.get("f1")),
                        _fmt_value(sa.get("accuracy")),
                        _fmt_value(sa.get("f1")),
                        _fmt_value(ct.get("spearman_rho")),
                        _fmt_value(ct.get("pearson_r")),
                        _fmt_value(ct.get("co_captured_spearman_rho")),
                    ))

    lines.append("")
    lines.append("## By strategy")
    lines.append("")
    lines.append(
        "| fidelity | low_executor | strategy | n_pairs | cap_acc | cap_f1 | "
        "safe_acc | safe_f1 | ct_rho_all | ct_r_all | ct_rho_co |")
    lines.append("|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|")
    for fid, by_exec in results.items():
        if not isinstance(by_exec, dict):
            continue
        for exec_name, entry in by_exec.items():
            entry = entry if isinstance(entry, dict) else {}
            group = entry.get("by_strategy")
            group = group if isinstance(group, dict) else {}
            for st, item in group.items():
                item = item if isinstance(item, dict) else {}
                ca = item.get("capture_agreement")
                ca = ca if isinstance(ca, dict) else {}
                sa = item.get("safe_agreement")
                sa = sa if isinstance(sa, dict) else {}
                ct = item.get("capture_time")
                ct = ct if isinstance(ct, dict) else {}
                lines.append(
                    "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | "
                    "{} |".format(
                        fid, exec_name, st, item.get("n_pairs", 0),
                        _fmt_value(ca.get("accuracy")),
                        _fmt_value(ca.get("f1")),
                        _fmt_value(sa.get("accuracy")),
                        _fmt_value(sa.get("f1")),
                        _fmt_value(ct.get("spearman_rho")),
                        _fmt_value(ct.get("pearson_r")),
                        _fmt_value(ct.get("co_captured_spearman_rho")),
                    ))

    lines.append("")
    lines.append("## Recommendation")
    lines.append("")
    global_rec = payload.get("recommendation")
    global_rec = global_rec if isinstance(global_rec, dict) else {}
    wrote = False
    if global_rec.get("summary"):
        lines.append("- 全局：{}".format(global_rec.get("summary")))
        wrote = True
    per_fid = global_rec.get("per_fidelity")
    per_fid = per_fid if isinstance(per_fid, dict) else {}
    for fid, rec in per_fid.items():
        if isinstance(rec, dict) and rec.get("summary"):
            lines.append("- {}：{}".format(fid, rec.get("summary")))
            wrote = True
    if not wrote:
        lines.append("- 无")
    return "\n".join(lines)


# ----------------------------------------------------------------------
# CLI
# ----------------------------------------------------------------------
def _parse_csv(raw):
    if raw is None:
        return []
    if isinstance(raw, (list, tuple)):
        parts = raw
    else:
        parts = str(raw).split(",")
    return [str(p).strip() for p in parts if str(p).strip()]


def _parse_seeds(raw):
    out = []
    for token in _parse_csv(raw):
        try:
            out.append(int(token))
        except ValueError:
            raise SystemExit("无效的 seed: %r" % (token,))
    return out


def _data_path(fidelity):
    root = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    return os.path.join(root, "data", "calib_%s_otter.json" % fidelity)


def main(argv=None):
    parser = argparse.ArgumentParser(
        description="Day 1 双保真度（低保真 vs 6-DOF Otter）相关性摸底")
    parser.add_argument(
        "--fidelities", default="B2,B3",
        help="逗号分隔的保真度列表，默认 B2,B3")
    parser.add_argument(
        "--low-executors", default="ideal,pid_aw_lpf",
        help="逗号分隔的低保真执行器列表，默认 ideal,pid_aw_lpf")
    parser.add_argument(
        "--out-json", default="results/day1_fidelity_corr.json",
        help="输出 JSON 路径")
    parser.add_argument(
        "--scenarios", default="",
        help="可选：逗号分隔场景覆盖（默认取标定档案）")
    parser.add_argument(
        "--strategies", default="",
        help="可选：逗号分隔策略覆盖（默认取标定档案）")
    parser.add_argument(
        "--n-samples-per-strategy", type=int, default=0,
        help="可选：覆盖每策略采样点数（0 表示用档案值）")
    parser.add_argument(
        "--seeds", default="",
        help="可选：逗号分隔种子覆盖（默认取标定档案）")
    parser.add_argument(
        "--trunc-capture-time", type=float,
        default=DEFAULT_TRUNC_CAPTURE_TIME,
        help="未捕获 capture_time 截尾值，默认 120.0 s")
    args = parser.parse_args(argv)

    fidelities = _parse_csv(args.fidelities)
    low_executors = _parse_csv(args.low_executors)
    if not fidelities:
        raise SystemExit("--fidelities 不能为空")
    if not low_executors:
        raise SystemExit("--low-executors 不能为空")
    allowed_low = ("ideal", "pid_bare", "pid_aw_lpf", "pid_current")
    for ex in low_executors:
        if ex not in allowed_low:
            raise SystemExit(
                "--low-executors 仅支持 %s，收到 %r"
                % (", ".join(allowed_low), ex))

    scenarios_override = _parse_csv(args.scenarios) or None
    strategies_override = _parse_csv(args.strategies) or None
    seeds_override = _parse_seeds(args.seeds) if args.seeds else None
    n_per_override = (
        int(args.n_samples_per_strategy)
        if args.n_samples_per_strategy and args.n_samples_per_strategy > 0
        else None)

    started = time.perf_counter()
    results = {}
    recommendations = {}
    for fidelity in fidelities:
        calib_path = _data_path(fidelity)
        if not os.path.isfile(calib_path):
            raise SystemExit("缺少标定档案：%s" % calib_path)
        calib = calibrate.load_calibration(calib_path)
        by_executor = {}
        for low_executor in low_executors:
            print(
                "[analyze_fidelity_corr] fidelity=%s low_executor=%s ..."
                % (fidelity, low_executor),
                flush=True,
            )
            by_executor[low_executor] = analyze_fidelity_pair(
                calib,
                fidelity=fidelity,
                low_executor=low_executor,
                scenarios=scenarios_override,
                strategy_names=strategies_override,
                n_samples_per_strategy=n_per_override,
                seeds=seeds_override,
                trunc_capture_time=args.trunc_capture_time,
            )
        results[fidelity] = by_executor
        recommendations[fidelity] = build_recommendation(by_executor)

    global_recommendation = build_global_recommendation(results)
    payload = {
        "day": 1,
        "script": "benchmarks/analyze_fidelity_corr.py",
        "generated_at": datetime.datetime.now().strftime(
            "%Y-%m-%d %H:%M:%S"),
        "config": {
            "fidelities": fidelities,
            "low_executors": low_executors,
            "scenarios": scenarios_override,
            "strategies": strategies_override,
            "n_samples_per_strategy": n_per_override,
            "seeds": seeds_override,
            "trunc_capture_time": float(args.trunc_capture_time),
        },
        "results": results,
        "recommendations": recommendations,
        "recommendation": global_recommendation,
        "elapsed_s": float(time.perf_counter() - started),
    }

    out_path = os.path.abspath(args.out_json)
    out_dir = os.path.dirname(out_path)
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(payload, f, ensure_ascii=False, indent=2)

    print(format_markdown_report(payload))
    print("")
    print("Saved JSON: %s" % out_path)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
