# -*- coding: utf-8 -*-
"""上游统一数据契约与 SpecState 容器（预留后续多轮增量修改扩展位）。"""

from __future__ import annotations

import math

import config

_LEVELS = ("high", "medium", "low")
_CATALOG_KEYS = ("metric", "name", "predicate")


def _catalog():
    """返回谓词目录，缺失时退化为空字典。"""
    cat = getattr(config, "PREDICATE_CATALOG", None)
    return cat if isinstance(cat, dict) else {}


def _entry(metric):
    return _catalog().get(metric)


def _better(metric):
    """读取谓词的期望方向标记（min / max），兼容多种目录写法。"""
    e = _entry(metric)
    b = None
    if isinstance(e, dict):
        for key in ("better", "direction", "dir", "kind", "type",
                    "goal", "objective", "prefer", "sense"):
            if key in e and e.get(key) is not None:
                b = e.get(key)
                break
        if b is None:
            if e.get("maximize") or e.get("higher_is_better"):
                b = "max"
            elif e.get("minimize") or e.get("lower_is_better"):
                b = "min"
    elif isinstance(e, str):
        b = e
    elif isinstance(e, (list, tuple)):
        for value in e:
            if isinstance(value, str) and value.strip().lower() in (
                    "min", "max", "minimize", "maximize",
                    "<=", ">=", "<", ">"):
                b = value
                break
    else:
        b = getattr(e, "better", None)
    return str(b).strip().lower() if b is not None else ""


def default_dir(metric):
    """按谓词目录给出默认比较方向。"""
    b = _better(metric)
    if b in ("max", "higher", "greater", "larger", "maximize",
             "higher_is_better", ">=", ">"):
        return ">="
    return "<="


def _finite_float(value):
    if isinstance(value, bool):
        return None
    try:
        f = float(value)
    except (TypeError, ValueError):
        return None
    if math.isfinite(f):
        return f
    return None


def _norm_dir(value):
    if value is None:
        return None
    s = str(value).strip()
    if s in ("<=", "<", "≤"):
        return "<="
    if s in (">=", ">", "≥"):
        return ">="
    low = s.lower()
    if low in ("min", "lower", "smaller", "at_most"):
        return "<="
    if low in ("max", "higher", "larger", "at_least"):
        return ">="
    return None


def _iter_constraint_items(raw_constraints):
    """把 list / dict 两种约束写法统一展开为约束字典。"""
    if raw_constraints is None:
        return
    if isinstance(raw_constraints, dict):
        if any(k in raw_constraints for k in _CATALOG_KEYS):
            item = dict(raw_constraints)
            if item.get("metric") is None:
                item["metric"] = item.get("name") or item.get("predicate")
            yield item
            return
        for key, val in raw_constraints.items():
            if isinstance(val, dict):
                item = dict(val)
                item.setdefault("metric", key)
                yield item
            elif isinstance(val, str):
                yield {"metric": key, "level": val}
            else:
                yield {"metric": key, "threshold": val}
        return
    if isinstance(raw_constraints, (list, tuple, set)):
        for it in raw_constraints:
            if isinstance(it, dict):
                item = dict(it)
                if item.get("metric") is None:
                    item["metric"] = it.get("name") or it.get("predicate")
                yield item
            elif isinstance(it, str):
                yield {"metric": it}


def _unmeasurable_item(value, reason="not_measurable"):
    if isinstance(value, dict):
        item = dict(value)
        text = (item.get("raw_text") or item.get("text") or item.get("clause")
                or item.get("metric") or item.get("name"))
        if text is None:
            text = item.get("reason") or ""
        item["raw_text"] = str(text)
        if not item.get("reason"):
            item["reason"] = reason
        return item
    return {"raw_text": str(value), "reason": reason}


def _dedupe_unmeasurable(items):
    out = []
    seen = set()
    for it in items:
        key = str(it.get("raw_text", "")).strip().lower()
        if not key or key in seen:
            continue
        seen.add(key)
        out.append(it)
    return out


def normalize_semantic_spec(raw):
    """规范化上游语义规约，保证字段齐全、白名单外谓词进入不可测清单。"""
    raw = raw if isinstance(raw, dict) else {}

    constraints = []
    unmeasurable = []
    for item in _iter_constraint_items(raw.get("constraints")):
        metric = item.get("metric")
        if metric is None:
            continue
        metric = str(metric)
        if metric not in _catalog():
            unmeasurable.append(_unmeasurable_item(
                item.get("raw_text") or metric, "not_in_catalog"))
            continue

        raw_level = item.get("level")
        threshold = _finite_float(item.get("threshold"))
        if threshold is None:
            threshold = _finite_float(item.get("value"))
        if threshold is None:
            maybe = _finite_float(raw_level)
            if maybe is not None:
                threshold = maybe
        level = raw_level if raw_level in _LEVELS else "medium"

        direction = _norm_dir(item.get("dir") or item.get("direction"))
        if direction is None:
            direction = default_dir(metric)

        norm = {"metric": metric, "level": level, "dir": direction}
        if threshold is not None:
            norm["threshold"] = threshold
        if item.get("raw_text"):
            norm["raw_text"] = str(item.get("raw_text"))
        constraints.append(norm)

    ordered = {}
    for c in constraints:
        ordered[c["metric"]] = c
    constraints = list(ordered.values())

    objectives = []
    raw_objs = raw.get("objectives")
    if isinstance(raw_objs, dict):
        for key, val in raw_objs.items():
            if isinstance(val, dict):
                d = dict(val)
                d.setdefault("metric", key)
                objectives.append(d)
            elif isinstance(val, str):
                objectives.append({"metric": key, "level": val})
            else:
                objectives.append({"metric": key})
    elif isinstance(raw_objs, (list, tuple)):
        for it in raw_objs:
            if isinstance(it, dict):
                objectives.append(dict(it))
            elif isinstance(it, str):
                objectives.append({"raw_text": it})

    user_numbers = {}
    raw_numbers = raw.get("user_numbers")
    if isinstance(raw_numbers, dict):
        for key, val in raw_numbers.items():
            key = str(key)
            number = _finite_float(val)
            if key not in _catalog():
                unmeasurable.append(_unmeasurable_item(key, "not_in_catalog"))
                continue
            if number is not None:
                user_numbers[key] = number

    for field in ("unmeasurable", "unexecutable_clauses"):
        value = raw.get(field)
        if isinstance(value, dict):
            value = [value]
        if isinstance(value, (list, tuple, set)):
            for it in value:
                unmeasurable.append(_unmeasurable_item(it))
        elif isinstance(value, str) and value.strip():
            unmeasurable.append(_unmeasurable_item(value))

    unmeasurable = _dedupe_unmeasurable(unmeasurable)

    priority = []
    seen = set()
    raw_priority = raw.get("priority")
    if isinstance(raw_priority, (list, tuple)):
        for p in raw_priority:
            p = str(p)
            if p in _catalog() and p not in seen:
                seen.add(p)
                priority.append(p)
    for c in constraints:
        metric = c["metric"]
        if metric not in seen:
            seen.add(metric)
            priority.append(metric)

    hard_no_collision = raw.get("hard_no_collision", False)
    if isinstance(hard_no_collision, str):
        hard_no_collision = hard_no_collision.strip().lower() in (
            "true", "1", "yes", "y", "是")
    else:
        hard_no_collision = bool(hard_no_collision)

    return {
        "constraints": constraints,
        "objectives": objectives,
        "priority": priority,
        "user_numbers": user_numbers,
        "unmeasurable": unmeasurable,
        "hard_no_collision": hard_no_collision,
    }


def normalize_assertions(raw):
    """规范化表面断言表，供一致性门与 Tier-1 证伪电池使用。"""
    raw = raw if isinstance(raw, dict) else {}

    constraints = {}
    levels = {}
    dirs = {}

    for item in _iter_constraint_items(raw.get("constraints")):
        metric = item.get("metric")
        if metric is None:
            continue
        metric = str(metric)
        if metric not in _catalog():
            continue
        threshold = _finite_float(item.get("threshold"))
        if threshold is None:
            threshold = _finite_float(item.get("value"))
        if threshold is not None:
            constraints[metric] = threshold
        if item.get("level") in _LEVELS:
            levels[metric] = item["level"]
        direction = _norm_dir(item.get("dir") or item.get("direction"))
        if direction:
            dirs[metric] = direction

    raw_ec = raw.get("expected_constraints")
    if isinstance(raw_ec, dict):
        for key, val in raw_ec.items():
            key = str(key)
            number = _finite_float(val)
            if key in _catalog() and number is not None:
                constraints[key] = number
    elif isinstance(raw_ec, (list, tuple)):
        for item in _iter_constraint_items(raw_ec):
            metric = item.get("metric")
            if metric is None or str(metric) not in _catalog():
                continue
            number = _finite_float(item.get("threshold"))
            if number is None:
                number = _finite_float(item.get("value"))
            if number is not None:
                constraints[str(metric)] = number

    raw_levels = raw.get("expected_levels")
    if isinstance(raw_levels, dict):
        for key, val in raw_levels.items():
            key = str(key)
            if key in _catalog() and val in _LEVELS:
                levels[key] = val

    priority = []
    raw_priority = raw.get("expected_priority")
    if isinstance(raw_priority, (list, tuple)):
        for p in raw_priority:
            p = str(p)
            if p in _catalog() and p not in priority:
                priority.append(p)

    raw_dirs = raw.get("expected_dirs")
    if isinstance(raw_dirs, dict):
        for key, val in raw_dirs.items():
            key = str(key)
            if key not in _catalog():
                continue
            direction = _norm_dir(val)
            if direction:
                dirs[key] = direction

    all_dirs = {metric: default_dir(metric) for metric in _catalog()}
    all_dirs.update(dirs)

    cues = []
    raw_cues = raw.get("unmeasurable_cues")
    if isinstance(raw_cues, str):
        raw_cues = [raw_cues]
    if isinstance(raw_cues, (list, tuple)):
        for cue in raw_cues:
            if isinstance(cue, dict):
                cue = (cue.get("raw_text") or cue.get("text")
                       or cue.get("clause") or "")
            cue = str(cue).strip()
            if cue and cue not in cues:
                cues.append(cue)

    numbers = {}
    raw_numbers = raw.get("user_numbers")
    if isinstance(raw_numbers, dict):
        for key, val in raw_numbers.items():
            key = str(key)
            number = _finite_float(val)
            if key in _catalog() and number is not None:
                numbers[key] = number

    return {
        "expected_constraints": constraints,
        "expected_levels": levels,
        "expected_priority": priority,
        "expected_dirs": all_dirs,
        "unmeasurable_cues": cues,
        "user_numbers": numbers,
    }


def make_spec_state(mission_text, scenario, fidelity, executor,
                    semantic_spec, grounded_spec, assertions,
                    revision=1, history=None):
    """构造可持久化的 SpecState 容器。"""
    return {
        "mission_text": mission_text,
        "scenario": scenario,
        "fidelity": fidelity,
        "executor": executor,
        "semantic_spec": semantic_spec,
        "grounded_spec": grounded_spec,
        "assertions": assertions,
        "revision": int(revision),
        "history": list(history or []),
    }
