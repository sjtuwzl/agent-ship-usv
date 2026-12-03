# -*- coding: utf-8 -*-
"""规格落地层（Downstream A 核心：将上游语义规约 + 标定档案 -> 可执行 grounded_spec）。

支持三种模式（用于 E1 / E3 对照与生产主线）：
1. ground_by_rules(semantic_spec, calib, scenario):
   确定性分位数映射（新架构主力，零 LLM 成本）：
   - 先校验谓词白名单与 unmeasurable；
   - 对 constraints / objectives 中带 level ("high"/"medium"/"low") 的项，按
     config.LEVEL_QUANTILES 查标定分位数表得到绝对阈值；
   - 若 user_numbers 给出显式数值，优先采用，但检查是否落入当前环境经验可行域内，
     超界则记录 conflicts（供澄清或报警）；
   - 构造标准 grounded_spec 交给 spec_eval.compile_score。
2. ground_by_llm(client, req_text, calib=None, scenario=None):
   LLM 直接读需求（可选附带标定摘要）吐出绝对阈值与额外约束（用于 E1 对比臂）。
3. relax_spec(semantic_spec, stuck_metric):
   不可行回路（规划 §6.2）：
   - 按 priority 从低到高找到可放松的约束（优先放松卡住的约束，若卡住的是用户明说的
     user_numbers 或已降到最低档 low，则返回 action="ask_user" 拒绝静默篡改用户硬数）；
   - 否则将等级降一档（high -> medium -> low），返回新的 semantic_spec 与放松日志。
"""
import copy
import math

from . import calibrate
from . import config
from . import spec_eval

_LEVELS = ("high", "medium", "low")
_NEXT_LEVEL = {"high": "medium", "medium": "low"}
_NUMERIC_KEYS = ("threshold", "value", "thr", "limit")


def _better(metric):
    item = config.PREDICATE_CATALOG.get(metric) or {}
    return item.get("better", "min")


def _dir_for(metric, clause=None):
    """把 better/dir 统一成可执行方向符。"""
    clause = clause or {}
    raw = clause.get("dir")
    if raw is not None:
        d = str(raw).strip()
        if d == "min":
            return "<="
        if d == "max":
            return ">="
        if d in ("<=", ">=", "<", ">", "=="):
            return d
    return "<=" if _better(metric) == "min" else ">="


def _explicit_number(clause):
    for key in _NUMERIC_KEYS:
        if key in clause and clause[key] is not None:
            try:
                v = float(clause[key])
            except (TypeError, ValueError):
                continue
            if math.isfinite(v):
                return v
    return None


def _parse_user_number(value):
    """兼容 {"capture_time": 60} 与 {"capture_time": {"value": 60, "src": ...}}。"""
    if isinstance(value, dict):
        info = dict(value)
        num = _explicit_number(info)
        return num, info
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None, {}
    if not math.isfinite(num):
        return None, {}
    return num, {"value": num}


def ground_by_rules(semantic_spec, calib, scenario):
    """将上游语义规约按当前环境标定分位数确定性落地为 grounded_spec。

    返回 dict:
      {
        "grounded_spec": dict,
        "thresholds": dict,
        "user_conflicts": list[dict],     # 用户明说数字超出当前环境可行域的冲突记录
        "unmeasurable": list[dict],       # 上游标出的不可测条款（需问人）
        "needs_user": bool,               # 存在不可测项或未确认代理指标或严重用户数字冲突
        "validation": dict,
      }
    """
    semantic_spec = semantic_spec if isinstance(semantic_spec, dict) else {}
    validation = spec_eval.validate_spec(semantic_spec)

    thresholds_simple = {}
    thresholds_struct = {}
    user_conflicts = []

    # ---- 1) objectives + constraints 的 level -> 分位数阈值 ----
    for section in ("objectives", "constraints"):
        for clause in spec_eval._iter_clauses(semantic_spec.get(section), section):
            metric = clause.get("metric")
            if not metric:
                continue
            metric = str(metric)
            if metric not in config.PREDICATE_CATALOG:
                continue

            better = _better(metric)
            dirn = _dir_for(metric, clause)
            level = clause.get("level")
            if level not in _LEVELS:
                level = None

            thr = _explicit_number(clause)
            if thr is None and level is not None:
                q = config.LEVEL_QUANTILES[level].get(better)
                if q is not None:
                    thr = calibrate.get_quantile_value(
                        calib, scenario, metric, q)
            # 既无 level 也无显式数值：保留为纯 objectives/soft 项，不硬造阈值
            if thr is None:
                continue
            try:
                thr = float(thr)
            except (TypeError, ValueError):
                continue
            if not math.isfinite(thr):
                continue

            thresholds_simple[metric] = float(thr)
            thresholds_struct[metric] = {
                "threshold": float(thr),
                "dir": dirn,
                "level": level or "medium",
                "src": clause.get("src") or clause.get("source") or "",
            }

    # ---- 2) 用户明说数字：优先覆盖，但校验是否超出标定极值 ----
    user_numbers = semantic_spec.get("user_numbers") or {}
    if isinstance(user_numbers, dict):
        user_items = list(user_numbers.items())
    else:
        user_items = []

    for metric_raw, value_raw in user_items:
        metric = str(metric_raw)
        num, info = _parse_user_number(value_raw)

        if metric not in config.PREDICATE_CATALOG:
            user_conflicts.append({
                "metric": metric,
                "value": num,
                "calib_min": None,
                "calib_max": None,
                "better": None,
                "src": info.get("src", ""),
                "reason": "metric not in predicate catalog",
            })
            continue
        if num is None:
            user_conflicts.append({
                "metric": metric,
                "value": None,
                "calib_min": None,
                "calib_max": None,
                "better": _better(metric),
                "src": info.get("src", ""),
                "reason": "user number is not a finite number",
            })
            continue

        better = _better(metric)
        cmin = calibrate.get_quantile_value(calib, scenario, metric, 0.0)
        cmax = calibrate.get_quantile_value(calib, scenario, metric, 1.0)

        conflict_reason = None
        if cmin is not None and cmax is not None:
            try:
                cmin = float(cmin)
                cmax = float(cmax)
            except (TypeError, ValueError):
                cmin = cmax = None
        if cmin is not None and cmax is not None:
            if better == "max" and num > cmax * 1.05:
                conflict_reason = (
                    "user value %.4f > reachable max %.4f * 1.05" % (num, cmax))
            elif better == "min" and num < cmin * 0.95:
                conflict_reason = (
                    "user value %.4f < reachable min %.4f * 0.95" % (num, cmin))

        if conflict_reason:
            user_conflicts.append({
                "metric": metric,
                "value": float(num),
                "calib_min": (float(cmin) if cmin is not None else None),
                "calib_max": (float(cmax) if cmax is not None else None),
                "better": better,
                "src": info.get("src", ""),
                "reason": conflict_reason,
            })

        # 用户数字无条件覆盖分位数阈值
        thresholds_simple[metric] = float(num)
        thresholds_struct[metric] = {
            "threshold": float(num),
            "dir": _dir_for(metric, info),
            "level": "user",
            "src": info.get("src", "user_numbers"),
        }

    # 默认安全兜底：围捕任务若语义规约未显式提及 min_pair_dist，则按最低档 low 补齐防撞底线
    if "min_pair_dist" not in thresholds_simple:
        q_low = config.LEVEL_QUANTILES["low"]["max"]
        v_safe = calibrate.get_quantile_value(calib, scenario, "min_pair_dist", q_low)
        if v_safe is not None and math.isfinite(float(v_safe)):
            thresholds_simple["min_pair_dist"] = float(v_safe)
            thresholds_struct["min_pair_dist"] = {
                "threshold": float(v_safe),
                "dir": ">=",
                "level": "low",
                "src": "default_safety_floor",
            }

    # ---- 3) 组装 grounded_spec ----
    objectives = [dict(c) for c in spec_eval._iter_clauses(
        semantic_spec.get("objectives"), "objectives")]
    soft = [dict(c) for c in spec_eval._iter_clauses(
        semantic_spec.get("soft"), "soft")]

    priority = semantic_spec.get("priority")
    if isinstance(priority, dict):
        priority = list(priority.keys())
    if priority is not None:
        priority = [str(m) for m in priority]
        for metric in thresholds_struct.keys():
            if metric not in priority:
                priority.append(metric)

    unmeasurable = list(semantic_spec.get("unmeasurable") or [])
    needs_user = bool(
        unmeasurable or validation.get("needs_confirmation") or
        user_conflicts or (not validation.get("valid", True)))

    grounded_spec = spec_eval.make_grounded_spec(
        thresholds_simple,
        priority=priority,
        objectives=objectives,
        soft=soft,
        hard_no_collision=bool(semantic_spec.get("hard_no_collision", False)),
    )

    return {
        "grounded_spec": grounded_spec,
        "thresholds": dict(thresholds_simple),
        "user_conflicts": user_conflicts,
        "unmeasurable": unmeasurable,
        "needs_user": needs_user,
        "validation": validation,
    }


# ----------------------------------------------------------------------
# 放松
# ----------------------------------------------------------------------
def _locate_clause(spec, metric):
    """返回 spec 中该 metric 对应 clause 的真实引用（用于原地修改）。"""
    for section in ("constraints", "objectives"):
        container = spec.get(section)
        if isinstance(container, list):
            for item in container:
                if isinstance(item, dict) and str(item.get("metric")) == metric:
                    return item
        elif isinstance(container, dict):
            if "metric" in container and str(container.get("metric")) == metric:
                return container
            if metric in container and isinstance(container[metric], dict):
                item = container[metric]
                item.setdefault("metric", metric)
                return item
    return None


def _priority_order(spec):
    priority = spec.get("priority")
    if isinstance(priority, dict):
        priority = list(priority.keys())
    if isinstance(priority, (list, tuple)) and priority:
        return [str(m) for m in priority]

    order = []
    for section in ("constraints", "objectives", "soft"):
        for clause in spec_eval._iter_clauses(spec.get(section), section):
            metric = clause.get("metric")
            if metric and str(metric) not in order:
                order.append(str(metric))
    return order


def relax_spec(semantic_spec, stuck_metric=None):
    """不可行时按优先级放松约束（不篡改 user_numbers）。

    返回 dict:
      {
        "relaxed": bool,
        "action": "relaxed" | "ask_user",
        "relaxed_metric": str | None,
        "old_level": str | None,
        "new_level": str | None,
        "reason": str,
        "spec": dict,   # 放松后的新 semantic_spec（深拷贝）
      }
    """
    spec_copy = copy.deepcopy(semantic_spec) if isinstance(semantic_spec, dict) else {}

    user_numbers = spec_copy.get("user_numbers") or {}
    if isinstance(user_numbers, dict):
        user_set = set(str(k) for k in user_numbers.keys())
    elif isinstance(user_numbers, (list, tuple, set)):
        user_set = set(str(k) for k in user_numbers)
    else:
        user_set = set()

    stuck = str(stuck_metric) if stuck_metric is not None else None

    if stuck is not None and stuck in user_set:
        return {
            "relaxed": False,
            "action": "ask_user",
            "relaxed_metric": stuck,
            "old_level": None,
            "new_level": None,
            "reason": "cannot relax user-specified number",
            "spec": spec_copy,
        }

    order = _priority_order(spec_copy)
    # 先试卡住的谓词，再按 priority 从低到高（列表末尾优先）
    attempts = []
    if stuck is not None:
        attempts.append(stuck)
    for metric in reversed(order):
        if metric != stuck:
            attempts.append(metric)

    for metric in attempts:
        if metric in user_set:
            continue
        clause = _locate_clause(spec_copy, metric)
        if clause is None:
            continue
        old_level = clause.get("level")
        if old_level not in _NEXT_LEVEL:
            continue

        new_level = _NEXT_LEVEL[old_level]
        clause["level"] = new_level
        # 放松后旧显式数值不再成立，移除以免 ground_by_rules 继续采用旧阈值；
        # user_numbers 是独立字段，绝不触碰。
        for key in _NUMERIC_KEYS:
            clause.pop(key, None)

        return {
            "relaxed": True,
            "action": "relaxed",
            "relaxed_metric": metric,
            "old_level": old_level,
            "new_level": new_level,
            "reason": "relaxed %s: %s -> %s" % (metric, old_level, new_level),
            "spec": spec_copy,
        }

    return {
        "relaxed": False,
        "action": "ask_user",
        "relaxed_metric": stuck,
        "old_level": None,
        "new_level": None,
        "reason": "no relaxable constraint/objective found "
                  "(all user-specified or already at low level)",
        "spec": spec_copy,
    }
