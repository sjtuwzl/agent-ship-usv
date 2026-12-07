# -*- coding: utf-8 -*-
"""确定性标定落地与物理边界门控（封装 grounder 与 diagnose）。"""

from __future__ import annotations

import time

import config

from downstream import calibrate, diagnose, grounder

try:
    from . import schema
except ImportError:  # pragma: no cover
    import schema

_CALIB_CACHE = {}

_QUANTILE_KEYS = ("min", "p10", "p25", "p50", "p75", "p90", "max")


def load_calib(fidelity="B2", executor="ideal"):
    """加载并缓存 data/ 下的官方标定档案。"""
    key = (str(fidelity), str(executor))
    if key in _CALIB_CACHE:
        return _CALIB_CACHE[key]
    path = config.calibration_path(fidelity, executor)
    calib = calibrate.load_calibration(path)
    _CALIB_CACHE[key] = calib
    return calib


def _catalog():
    cat = getattr(config, "PREDICATE_CATALOG", None)
    return cat if isinstance(cat, dict) else {}


def _default_dir(metric):
    return schema.default_dir(metric)


def _unit(metric):
    entry = _catalog().get(metric)
    if isinstance(entry, dict):
        return str(entry.get("unit") or "")
    return ""


def _constraint_map(grounded_spec):
    raw = (grounded_spec or {}).get("constraints")
    if isinstance(raw, dict):
        out = {}
        for key, val in raw.items():
            if isinstance(val, dict):
                out[str(key)] = val
            else:
                out[str(key)] = {"metric": str(key), "threshold": val,
                                 "dir": _default_dir(str(key))}
        return out
    if isinstance(raw, (list, tuple)):
        out = {}
        for item in raw:
            if isinstance(item, dict) and item.get("metric"):
                out[str(item["metric"])] = item
        return out
    return {}


def _quantiles(calib, scenario, metric):
    by_scenario = (calib or {}).get("by_scenario") or {}
    block = by_scenario.get(scenario) or {}
    quantiles = block.get("quantiles") or {}
    entry = None
    if isinstance(quantiles, dict):
        entry = quantiles.get(metric)
    if isinstance(entry, dict):
        return entry
    if isinstance(entry, (list, tuple)):
        return dict(zip(_QUANTILE_KEYS, entry))
    if isinstance(quantiles, (list, tuple)):
        for item in quantiles:
            if not isinstance(item, dict):
                continue
            if item.get("metric") == metric:
                return item
            nested = item.get(metric)
            if isinstance(nested, dict):
                return nested
    return {}


def _num(value):
    try:
        value = float(value)
    except (TypeError, ValueError):
        return None
    if value != value or value in (float("inf"), float("-inf")):
        return None
    return value


def _fmt(value, unit=""):
    value = _num(value)
    if value is None:
        return "未知"
    text = "{:.6g}".format(value)
    return text + unit if unit else text


def _as_infeasible_list(value):
    if not value:
        return []
    if isinstance(value, dict):
        out = []
        for key, val in value.items():
            if isinstance(val, dict):
                item = dict(val)
                item.setdefault("metric", key)
                out.append(item)
            else:
                out.append({"metric": key, "detail": val})
        return out
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _as_conflict_list(value):
    if not value:
        return []
    if isinstance(value, dict):
        out = []
        for key, val in value.items():
            if isinstance(val, dict):
                item = dict(val)
                item.setdefault("metric", key)
                out.append(item)
            else:
                out.append({"metric": key, "detail": val})
        return out
    if isinstance(value, (list, tuple)):
        return list(value)
    return [value]


def _metric_of(item):
    if isinstance(item, dict):
        return item.get("metric") or item.get("name") or item.get("predicate")
    if isinstance(item, str) and item in _catalog():
        return item
    return None


def _build_gap_summary(thresholds, rep, conflicts, calib, scenario):
    parts = []
    seen = set()
    infeasible = _as_infeasible_list(rep.get("single_dim_infeasible"))
    for item in infeasible:
        metric = _metric_of(item)
        if not metric or metric in seen:
            continue
        seen.add(metric)
        parts.append(_one_metric_gap(metric, item, thresholds, calib, scenario))
    for item in conflicts:
        metric = _metric_of(item)
        if not metric or metric in seen:
            continue
        seen.add(metric)
        parts.append(_one_metric_gap(metric, item, thresholds, calib, scenario))

    total = rep.get("total_feasible_samples")
    joint = rep.get("joint_hits")
    fragile = bool(rep.get("fragile_feasibility", False))
    if fragile:
        parts.append(
            ("仅存在 {} 个单种子偶然命中样本（跨种子一致命中为 0），"
             "在多随机种子闭环下无法稳定求解，判定为物理不可行。").format(
                 int(joint) if _num(joint) is not None else 1))
    if not parts:
        bottleneck = rep.get("bottleneck_metric") or "多个约束的联合交集"
        gap = rep.get("bottleneck_gap")
        gap_text = _fmt(gap) if _num(gap) is not None else "未知"
        parts.append(
            "当前场景共有 {} 个可行样本，但没有任何样本能同时满足全部硬约束"
            "（联合命中 {}）；瓶颈指标约为 {}，缺口约 {}。建议放宽低优先级约束"
            "或为指标保留更大裕度。".format(
                total if total is not None else "未知",
                joint if joint is not None else 0,
                bottleneck, gap_text))
    elif _num(total) is not None and int(total) > 0 and not joint:
        parts.append(
            "此外，全部 {} 个可行样本的联合命中为 0，说明多个单维约束之间"
            "存在组合冲突，需同步调整而非只放宽单一指标。".format(int(total)))
    return "静态可行性门控未通过：" + " ".join(parts)


def _one_metric_gap(metric, item, thresholds, calib, scenario):
    direction = _default_dir(metric)
    unit = _unit(metric)
    threshold = _num(thresholds.get(metric))
    if threshold is None and isinstance(item, dict):
        for key in ("threshold", "user_threshold", "value", "user_value"):
            threshold = _num(item.get(key))
            if threshold is not None:
                break
    q = _quantiles(calib, scenario, metric)
    qmin = _num(q.get("min"))
    qmax = _num(q.get("max"))
    p10 = _num(q.get("p10"))
    p90 = _num(q.get("p90"))
    symbol = "<=" if direction == "<=" else ">="
    if direction == "<=":
        suggest = p10 if p10 is not None else qmin
    else:
        suggest = p90 if p90 is not None else qmax
    if suggest is None:
        suggest = threshold

    text = "指标 {}：用户阈值 {} {}{}".format(
        metric, symbol, _fmt(threshold), unit)
    if qmin is not None or qmax is not None:
        text += "，当前标定可达边界 {} ~ {}{}".format(
            _fmt(qmin), _fmt(qmax), unit)
    if p10 is not None or p90 is not None:
        text += "（p10={}，p90={}）".format(_fmt(p10), _fmt(p90))
    if suggest is not None:
        text += "；建议放宽至 {} {}{}".format(symbol, _fmt(suggest), unit)
    return text + "。"


def ground_and_gate(semantic_spec, calib, scenario):
    """按当前环境标定档案落地语义规约，并执行静态可行域门控。"""
    started = time.perf_counter()
    semantic_spec = schema.normalize_semantic_spec(semantic_spec)

    result = grounder.ground_by_rules(semantic_spec, calib, scenario)
    result = result if isinstance(result, dict) else {}
    grounded_spec = result.get("grounded_spec")
    grounded_spec = grounded_spec if isinstance(grounded_spec, dict) else {}
    thresholds = result.get("thresholds")
    if not isinstance(thresholds, dict) or not thresholds:
        thresholds = grounded_spec.get("thresholds")
    thresholds = thresholds if isinstance(thresholds, dict) else {}
    if not thresholds:
        derived = {}
        for metric, entry in _constraint_map(grounded_spec).items():
            threshold = _num(entry.get("threshold")) if isinstance(entry, dict) else None
            if threshold is not None:
                derived[metric] = threshold
        thresholds = derived

    conflicts = _as_conflict_list(result.get("user_conflicts"))
    unmeasurable = []
    seen = set()
    sources = []
    for source in (result.get("unmeasurable"), semantic_spec.get("unmeasurable")):
        if isinstance(source, dict):
            sources.append(source)
        elif isinstance(source, (list, tuple)):
            sources.extend(source)
        elif isinstance(source, str):
            sources.append(source)
    for item in sources:
        if isinstance(item, str):
            item = {"raw_text": item, "reason": "not_measurable"}
        elif isinstance(item, dict):
            item = dict(item)
            if not item.get("raw_text"):
                item["raw_text"] = str(
                    item.get("text") or item.get("clause")
                    or item.get("metric") or "")
        else:
            continue
        key = str(item.get("raw_text", "")).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        unmeasurable.append(item)

    grounded_spec["unexecutable_clauses"] = unmeasurable
    if not grounded_spec.get("thresholds"):
        grounded_spec["thresholds"] = dict(thresholds)

    try:
        report = diagnose.check_static_feasibility(grounded_spec, calib, scenario)
        report = report if isinstance(report, dict) else {}
    except Exception as exc:  # 诊断器异常时按不可判定处理，但保留可审计信息
        report = {
            "joint_hits": 0,
            "total_feasible_samples": 0,
            "joint_rate": 0.0,
            "single_dim_infeasible": [],
            "bottleneck_metric": None,
            "bottleneck_gap": None,
            "best_strategy_hint": None,
            "error": str(exc),
        }

    constraints = _constraint_map(grounded_spec)
    single_dim = _as_infeasible_list(report.get("single_dim_infeasible"))
    total = _num(report.get("total_feasible_samples"))
    joint = _num(report.get("joint_hits"))
    fragile = bool(report.get("fragile_feasibility", False))

    if unmeasurable and not constraints:
        status = "unmeasurable"
        feasible = False
        gap_summary = "任务包含当前 7 项白名单无法测量的物理要求：{}。" \
                      "已显式拒识，未进入求解。".format(
                          "、".join(str(u.get("raw_text", "")) for u in unmeasurable))
    elif (conflicts or single_dim or fragile or
          (total is not None and total > 0 and not joint)):
        status = "infeasible"
        feasible = False
        gap_summary = _build_gap_summary(
            thresholds, report, conflicts, calib, scenario)
    else:
        status = "ok"
        feasible = True
        gap_summary = ""

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return {
        "status": status,
        "feasible": feasible,
        "grounded_spec": grounded_spec,
        "thresholds": thresholds,
        "user_conflicts": conflicts,
        "unmeasurable": unmeasurable,
        "static_report": report,
        "gap_summary": gap_summary,
        "ms": elapsed_ms,
    }
