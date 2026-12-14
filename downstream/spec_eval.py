# -*- coding: utf-8 -*-
"""统一规约编译器与评估器（解决 F1 / F2，承接《项目评估与总体规划.md》§5.2 契约）。

核心职责：
1. validate_spec(spec): 严格校验输入规约字段、谓词白名单、方向合法性与优先级覆盖，
   显式区分 executable_clauses 与 unexecutable_clauses（绝不静默丢弃或用关键词假覆盖）；
2. check_satisfied(metrics, grounded_spec): 硬判定所有约束是否同时满足，
   返回 (passed: bool, failed_constraints: list[dict])，每条失败约束带实测值、阈值和超限量 gap；
3. compile_score(grounded_spec): 把落地后的规约（含 thresholds 与 priority）编译成标量目标函数
   score_fn(metrics) -> float（越小越好），要求：
   - 所有约束（包括 capture_time <= t_max、min_pair_dist >= sep_req、sector_gap <= gap_max、
     path_length <= len_max、collision_steps <= 0 等）**全部真正参与优化**；
   - 按 priority 实现**词典序分层惩罚**：高优先级约束违约的权重严格高于低优先级约束，
     全部约束满足后再优化 objectives 与 soft 项；
   - 任何未捕获（captured=False）的样本获得明确不可行惩罚。
"""
from . import config

# 浮点比较容差
_TOL = 1e-6

# 默认参考尺度（与任务书量纲对齐）
_DEFAULT_SCALES = {
    "capture_time": 120.0,
    "min_pair_dist": 10.0,
    "sector_gap": 240.0,
    "path_length": 600.0,
    "collision_steps": 20.0,
    "thrust_peak": 30.0,
    "turn_time": 10.0,
}

_ALLOWED_DIRS = ("<=", ">=", "==", "<", ">", "min", "max")


# ----------------------------------------------------------------------
# 规约解析小工具
# ----------------------------------------------------------------------
def _catalog():
    return getattr(config, "PREDICATE_CATALOG", {})


def _default_dir(metric):
    item = _catalog().get(metric)
    if not item:
        return "<="
    return "<=" if item.get("better") == "min" else ">="


def _canon_dir(d, metric):
    if d is None:
        return _default_dir(metric)
    d = str(d).strip()
    if d == "min":
        return "<="
    if d == "max":
        return ">="
    return d


def _iter_clauses(container, section=""):
    """把 list/dict 两种规约写法统一展开为 clause dict 列表。

    支持：
      - constraints = [{"metric": ..., "dir": ..., "threshold": ...}, ...]
      - constraints = {"capture_time": 50.0, ...}
      - constraints = {"capture_time": {"dir": "<=", "threshold": 50.0}, ...}
    """
    out = []
    if container is None:
        return out
    if isinstance(container, dict):
        # 单个 clause 直接传入
        if "metric" in container and (
                "threshold" in container or "value" in container or
                "dir" in container or "confirmed" in container):
            c = dict(container)
            out.append(c)
            return out
        for key, val in container.items():
            if isinstance(val, dict):
                c = dict(val)
                c.setdefault("metric", key)
                out.append(c)
            elif isinstance(val, (list, tuple)) and len(val) == 2 and \
                    section != "thresholds":
                # 兼容 {"metric": [lo, hi]} 这类范围写法：不当作阈值
                out.append({"metric": key, "range": val})
            else:
                out.append({"metric": key, "threshold": val})
        return out
    if isinstance(container, (list, tuple, set)):
        for item in container:
            if isinstance(item, dict):
                out.append(dict(item))
            elif isinstance(item, str):
                out.append({"metric": item})
        return out
    return out


def _threshold_value(clause, spec=None, metric=None):
    for key in ("threshold", "value", "thr", "limit"):
        if key in clause and clause[key] is not None:
            try:
                return float(clause[key])
            except (TypeError, ValueError):
                continue
    if spec and metric:
        ths = spec.get("thresholds") or {}
        if isinstance(ths, dict) and metric in ths:
            v = ths[metric]
            if isinstance(v, dict):
                for key in ("threshold", "value", "thr", "limit"):
                    if key in v:
                        try:
                            return float(v[key])
                        except (TypeError, ValueError):
                            pass
            else:
                try:
                    return float(v)
                except (TypeError, ValueError):
                    pass
    return None


def _constraint_clauses(spec):
    """合并 constraints 与 thresholds，按 metric 去重。"""
    out = []
    seen = set()
    for section, src in (("constraints", spec.get("constraints")),
                         ("thresholds", spec.get("thresholds"))):
        for c in _iter_clauses(src, section):
            m = c.get("metric")
            if not m:
                continue
            m = str(m)
            if m in seen:
                continue
            seen.add(m)
            c = dict(c)
            c["metric"] = m
            c["_section"] = section
            out.append(c)
    return out


def _soft_clauses(spec, key):
    out = []
    for c in _iter_clauses(spec.get(key), key):
        m = c.get("metric")
        if m:
            c = dict(c)
            c["metric"] = str(m)
            out.append(c)
    return out


# ----------------------------------------------------------------------
# 1) 规约校验
# ----------------------------------------------------------------------
def validate_spec(spec):
    """校验语义或落地规约的结构与谓词白名单。

    返回 dict:
      {
        "valid": bool,
        "errors": list[str],
        "unexecutable": list[dict],   # 不在白名单中或未确认的代理指标
        "needs_confirmation": list[dict],
        "metrics_used": list[str],
      }
    """
    result = {
        "valid": True,
        "errors": [],
        "unexecutable": [],
        "needs_confirmation": [],
        "metrics_used": [],
    }
    if not isinstance(spec, dict):
        result["valid"] = False
        result["errors"].append("spec must be a dict, got %s" % type(spec).__name__)
        return result

    catalog = _catalog()
    seen_metrics = set()
    unexec_seen = set()

    def add_metric(m):
        if m not in seen_metrics:
            seen_metrics.add(m)
            result["metrics_used"].append(m)

    def add_unexec(m, section, reason):
        key = (m, section, reason)
        if key in unexec_seen:
            return
        unexec_seen.add(key)
        result["unexecutable"].append(
            {"metric": m, "section": section, "reason": reason})

    for section in ("objectives", "constraints", "soft", "thresholds"):
        for clause in _iter_clauses(spec.get(section), section):
            metric = clause.get("metric")
            if not metric:
                result["valid"] = False
                result["errors"].append("clause in %s missing metric" % section)
                continue
            metric = str(metric)
            add_metric(metric)

            if metric not in catalog:
                add_unexec(metric, section, "not_in_catalog")
                result["valid"] = False
                continue

            confirmed = bool(clause.get("confirmed", spec.get("confirmed", False)))
            if catalog[metric].get("requires_confirmation") and not confirmed:
                result["needs_confirmation"].append({
                    "metric": metric,
                    "section": section,
                    "reason": "requires_confirmation",
                })

            d = clause.get("dir")
            if d is not None and str(d) not in _ALLOWED_DIRS:
                result["valid"] = False
                result["errors"].append(
                    "invalid direction %r for metric %s" % (d, metric))

    # 显式标为不可测的字段：无法编译，但必须显式列出，绝不静默丢弃
    um = spec.get("unmeasurable")
    um_items = []
    if isinstance(um, dict):
        for k, v in um.items():
            um_items.append({"metric": k, "reason": v})
    elif isinstance(um, (list, tuple, set)):
        for item in um:
            if isinstance(item, dict):
                um_items.append(item)
            else:
                um_items.append({"metric": item})
    for item in um_items:
        metric = item.get("metric")
        if not metric:
            continue
        metric = str(metric)
        add_metric(metric)
        reason = item.get("reason", "declared_unmeasurable")
        add_unexec(metric, "unmeasurable", str(reason))
        result["valid"] = False

    # priority 里的未知谓词
    prio = spec.get("priority")
    if isinstance(prio, dict):
        prio = list(prio.keys())
    for metric in (prio or []):
        metric = str(metric)
        add_metric(metric)
        if metric not in catalog:
            result["valid"] = False
            result["errors"].append("priority contains unknown metric: %s" % metric)
            add_unexec(metric, "priority", "not_in_catalog")

    return result


# ----------------------------------------------------------------------
# 2) 标准化 / 落地
# ----------------------------------------------------------------------
def make_grounded_spec(thresholds, priority=None, objectives=None,
                       soft=None, hard_no_collision=False):
    """便捷构造函数：由显式阈值字典生成标准 grounded_spec。

    thresholds 示例:
      {"capture_time": 60.0, "min_pair_dist": 3.5, "sector_gap": 160.0, "path_length": 450.0}
    """
    ths = {}
    if isinstance(thresholds, dict):
        for m, v in thresholds.items():
            if isinstance(v, dict):
                item = dict(v)
                val = _threshold_value(item, {"thresholds": thresholds}, str(m))
                item["threshold"] = 0.0 if val is None else float(val)
                item.setdefault("dir", _default_dir(str(m)))
                ths[str(m)] = item
            else:
                try:
                    ths[str(m)] = float(v)
                except (TypeError, ValueError):
                    ths[str(m)] = v

    constraints = {}
    for m, v in ths.items():
        if isinstance(v, dict):
            item = dict(v)
            item["metric"] = m
            item.setdefault("dir", _default_dir(m))
            constraints[m] = item
        else:
            constraints[m] = {"metric": m, "threshold": v,
                              "dir": _default_dir(m)}

    if hard_no_collision:
        constraints["collision_steps"] = {
            "metric": "collision_steps", "threshold": 0.0, "dir": "<="}

    if priority is None:
        prio = list(ths.keys())
    else:
        prio = [str(m) for m in priority]

    return {
        "thresholds": dict(ths),
        "constraints": constraints,
        "priority": prio,
        "objectives": list(objectives or []),
        "soft": list(soft or []),
        "hard_no_collision": bool(hard_no_collision),
    }


# ----------------------------------------------------------------------
# 3) 硬约束判定
# ----------------------------------------------------------------------
def _gap_of(actual, threshold, d):
    if d in ("<=", "<"):
        gap = actual - threshold
    elif d in (">=", ">"):
        gap = threshold - actual
    elif d == "==":
        gap = abs(actual - threshold)
    else:
        gap = 0.0
    return max(0.0, float(gap))


def check_satisfied(metrics, grounded_spec):
    """判定单次（或多种子聚合）指标是否满足 grounded_spec 全部硬约束。

    返回:
      (passed: bool, violations: list[dict])
      每条 violation: {"metric", "actual", "threshold", "dir", "gap", "rel_gap"}
    """
    metrics = metrics or {}
    spec = grounded_spec or {}
    violations = []

    if not bool(metrics.get("captured", False)):
        violations.append({
            "metric": "captured",
            "actual": 0.0,
            "threshold": 1.0,
            "dir": "==",
            "gap": 1.0,
            "rel_gap": 1.0,
        })

    for clause in _constraint_clauses(spec):
        metric = clause.get("metric")
        thr = _threshold_value(clause, spec, metric)
        if thr is None:
            continue
        d = _canon_dir(clause.get("dir"), metric)
        actual = metrics.get(metric, 0.0)
        try:
            actual = float(actual)
        except (TypeError, ValueError):
            actual = 0.0
        if not (actual == actual):       # NaN
            actual = 0.0
        if not (thr == thr):             # NaN threshold
            continue
        gap = _gap_of(actual, thr, d)
        if gap > _TOL:
            violations.append({
                "metric": metric,
                "actual": float(actual),
                "threshold": float(thr),
                "dir": d,
                "gap": float(gap),
                "rel_gap": float(gap / max(abs(thr), 1.0)),
            })

    return (len(violations) == 0, violations)


# ----------------------------------------------------------------------
# 4) 标量评分编译
# ----------------------------------------------------------------------
def compile_score(grounded_spec, ref_scales=None):
    """把 grounded_spec 编译成可供 BO 最小化的标量评分函数 f(metrics) -> float。

    设计要求：
    - 必须同时响应 capture_time 阈值（彻底修复 F1）以及所有附加约束/软目标（修复 F2）；
    - 按 priority 赋分层递减权重，保证词典序语义（例如 min_pair_dist 排第一时，
      违反间距的代价严格主导捕获时间代价）；
    - ref_scales 可选传入标定尺度字典 {metric: (p10, p90)} 用于归一化，无则使用合理默认尺度。
    """
    spec = grounded_spec or {}
    prio = spec.get("priority")
    if prio is None:
        prio = list((spec.get("thresholds") or {}).keys())
    if isinstance(prio, dict):
        prio = list(prio.keys())
    prio = [str(m) for m in (prio or [])]

    p_count = len(prio)
    weights = {}
    for k, m in enumerate(prio):
        weights[m] = 10.0 ** (p_count - 1 - k)
    max_w = max(weights.values()) if weights else 1.0
    min_w = min(weights.values()) if weights else 1.0

    constraints = _constraint_clauses(spec)
    objectives = _soft_clauses(spec, "objectives")
    softs = _soft_clauses(spec, "soft")
    scales = _DEFAULT_SCALES

    def scale_for(metric):
        base = float(scales.get(metric, 1.0))
        if ref_scales and metric in ref_scales:
            r = ref_scales[metric]
            try:
                if isinstance(r, (tuple, list)) and len(r) == 2:
                    lo, hi = float(r[0]), float(r[1])
                    s = abs(hi - lo)
                    if s < 1e-9:
                        s = max(abs(hi), 1.0)
                else:
                    s = abs(float(r))
                if s > 1e-9 and s == s:
                    base = s
            except (TypeError, ValueError):
                pass
        return max(abs(base), 1e-9)

    def score_fn(metrics):
        metrics = metrics or {}
        captured = bool(metrics.get("captured", False))
        raw_ct = metrics.get("capture_time", None)
        try:
            ct = float(raw_ct) if raw_ct is not None else \
                (float(config.T_SIM) if not captured else 0.0)
        except (TypeError, ValueError):
            ct = float(config.T_SIM) if not captured else 0.0
        if not (ct == ct):
            ct = float(config.T_SIM) if not captured else 0.0
        eff_ct = max(ct, float(config.T_SIM)) if not captured else ct

        score = 0.0

        # ---- 硬约束：按 priority 的词典序分层权重 ----
        for clause in constraints:
            metric = clause.get("metric")
            thr = _threshold_value(clause, spec, metric)
            if thr is None:
                continue
            d = _canon_dir(clause.get("dir"), metric)
            if metric == "capture_time":
                actual = eff_ct
            else:
                actual = metrics.get(metric, 0.0)
                try:
                    actual = float(actual)
                except (TypeError, ValueError):
                    actual = 0.0
                if not (actual == actual):
                    actual = 0.0
            gap = _gap_of(actual, thr, d)
            if gap <= 0.0:
                continue
            w = weights.get(metric, 0.5)
            if metric == "collision_steps":
                # 安全关键约束：default_no_collision 会把 collision_steps <= 0
                # 加进约束，但该指标未必出现在 priority 中（此时 w=0.5）。
                # 而 collision_steps 的尺度约为 200，4.5 步碰撞按原公式只增加
                # 约 0.011 分，BO 会因此优先选择“有碰撞但捕获更快”的点。
                # 因此只要 gap > 0，就用不低于最高优先级的权重，并额外叠加
                # 1.0 的绝对惩罚，保证任何碰撞都严格劣于零碰撞点。
                safety_w = max(w, max_w)
                score += safety_w * (
                    1.0 + gap / max(scale_for(metric), 1.0))
            else:
                score += w * (gap / scale_for(metric))

        # ---- 未捕获的显式不可行惩罚（与 capture_time 计到 T_SIM 叠加） ----
        if not captured:
            score += 2.0 * max(1.0, min_w)

        # ---- objectives / soft：只有硬约束全部满足后才用于区分优劣 ----
        if score <= 1e-12:
            for clause in objectives + softs:
                metric = clause.get("metric")
                if metric not in _catalog():
                    continue
                try:
                    val = float(metrics.get(metric, 0.0))
                except (TypeError, ValueError):
                    continue
                if not (val == val):
                    continue
                d = _canon_dir(clause.get("dir"), metric)
                try:
                    w = abs(float(clause.get("weight", 1.0))) * 0.05
                except (TypeError, ValueError):
                    w = 0.05
                term = val / scale_for(metric)
                if d in (">=", ">"):
                    score -= w * term
                else:
                    score += w * term

        # ---- 微小破平局项：更快捕获始终略好 ----
        score += 0.01 * max(0.0, eff_ct) / max(1.0, float(config.T_SIM))
        return float(score)

    # 保留编译期信息，便于调试/报告（不影响函数行为）
    score_fn.weights = dict(weights)
    score_fn.max_weight = float(max_w)
    score_fn.constraints = list(constraints)
    return score_fn
