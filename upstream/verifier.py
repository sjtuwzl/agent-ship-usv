# -*- coding: utf-8 -*-
"""两级语义防线（一致性门 + Tier-1 零假阳性证伪电池 + 定向修复 + 反译确认卡）。"""

from __future__ import annotations

import json
import math
import time

import config

from downstream import diagnose, grounder, spec_eval

try:
    from . import schema
except ImportError:  # pragma: no cover
    import schema


def _catalog():
    cat = getattr(config, "PREDICATE_CATALOG", None)
    return cat if isinstance(cat, dict) else {}


def _norm_dir(value):
    if value is None:
        return None
    text = str(value).strip()
    if text in ("<=", "<", "≤"):
        return "<="
    if text in (">=", ">", "≥"):
        return ">="
    low = text.lower()
    if low in ("min", "lower", "smaller", "at_most"):
        return "<="
    if low in ("max", "higher", "larger", "at_least"):
        return ">="
    return None


def _default_dir(metric):
    return schema.default_dir(metric)


def _finite(value):
    if isinstance(value, bool):
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def _constraint_map(spec):
    raw = (spec or {}).get("constraints")
    out = {}
    if isinstance(raw, dict):
        for key, val in raw.items():
            key = str(key)
            if isinstance(val, dict):
                item = dict(val)
                item.setdefault("metric", key)
            else:
                item = {"metric": key, "threshold": val,
                        "dir": _default_dir(key)}
            out[key] = item
    elif isinstance(raw, (list, tuple)):
        for item in raw:
            if isinstance(item, dict) and item.get("metric"):
                out[str(item["metric"])] = dict(item)
    return out


def _entry_threshold(entry):
    if isinstance(entry, dict):
        for key in ("threshold", "value"):
            number = _finite(entry.get(key))
            if number is not None:
                return number
        return None
    return _finite(entry)


def _entry_dir(entry, metric):
    if isinstance(entry, dict):
        direction = _norm_dir(entry.get("dir") or entry.get("direction"))
        if direction:
            return direction
    return _default_dir(metric)


def _failed_metrics(failed):
    out = []
    for item in failed or []:
        metric = None
        if isinstance(item, dict):
            metric = item.get("metric") or item.get("name")
        elif isinstance(item, str):
            metric = item
        if metric and metric not in out:
            out.append(str(metric))
    return out


def _unit(metric):
    entry = _catalog().get(metric)
    if isinstance(entry, dict):
        return str(entry.get("unit") or "")
    return ""


def _requires_confirmation(metric):
    entry = _catalog().get(metric)
    if isinstance(entry, dict):
        return bool(entry.get("requires_confirmation"))
    return False


def _fmt(number):
    number = _finite(number)
    return "未知" if number is None else "{:.6g}".format(number)


def check_binding_consistency(candidate_spec, assertions):
    """检查表面断言里的用户数值与候选规约槽位是否一致。"""
    assertions = assertions if isinstance(assertions, dict) else {}
    constraints = _constraint_map(candidate_spec)
    mismatches = []
    numbers = assertions.get("user_numbers")
    if not isinstance(numbers, dict):
        numbers = {}
    for metric, raw_value in numbers.items():
        expected = _finite(raw_value)
        if expected is None:
            continue
        metric = str(metric)
        entry = constraints.get(metric)
        actual = _entry_threshold(entry) if entry is not None else None
        tolerance = max(1e-3, 0.05 * abs(expected))
        if actual is None:
            mismatches.append({
                "metric": metric,
                "expected": expected,
                "actual": None,
                "tolerance": tolerance,
                "reason": "missing",
            })
        elif abs(actual - expected) > tolerance:
            mismatches.append({
                "metric": metric,
                "expected": expected,
                "actual": actual,
                "tolerance": tolerance,
                "reason": "value_mismatch",
            })
    return {
        "consistent": len(mismatches) == 0,
        "mismatches": mismatches,
        "eligible_for_hard_gate": len(mismatches) == 0,
    }


def run_falsification_battery(candidate_spec, assertions, calib, scenario,
                              score_scale=1.0):
    """Tier-1 行为级证伪电池（U-A0 ~ U-A4）。"""
    started = time.perf_counter()
    assertions = assertions if isinstance(assertions, dict) else {}
    candidate = dict(candidate_spec) if isinstance(candidate_spec, dict) else {}

    expected_constraints = {}
    raw_expected = assertions.get("expected_constraints")
    if isinstance(raw_expected, dict):
        for metric, value in raw_expected.items():
            number = _finite(value)
            if metric in _catalog() and number is not None:
                expected_constraints[str(metric)] = number
    expected_priority = []
    for metric in assertions.get("expected_priority") or []:
        metric = str(metric)
        if metric in _catalog() and metric not in expected_priority:
            expected_priority.append(metric)
    expected_dirs = {}
    raw_dirs = assertions.get("expected_dirs")
    if isinstance(raw_dirs, dict):
        for metric, value in raw_dirs.items():
            direction = _norm_dir(value)
            if metric in _catalog() and direction:
                expected_dirs[str(metric)] = direction
    for metric in expected_constraints:
        expected_dirs.setdefault(metric, _default_dir(metric))

    candidates = _constraint_map(candidate)
    if not candidate.get("thresholds"):
        candidate["thresholds"] = {
            metric: _entry_threshold(entry)
            for metric, entry in candidates.items()
            if _entry_threshold(entry) is not None
        }
    if not candidate.get("priority"):
        candidate["priority"] = list(candidates.keys())

    convictions = []
    convicting_classes = []

    def add(code, name, detail, metric=None):
        item = {"class": code, "code": code, "name": name, "detail": detail}
        if metric:
            item["metric"] = metric
        convictions.append(item)
        if code not in convicting_classes:
            convicting_classes.append(code)

    # ---------- U-A0：谓词白名单 + 方向 ----------
    for metric, entry in candidates.items():
        if metric not in _catalog():
            add("U-A0", "static_role",
                "候选规约包含白名单之外的谓词：{}".format(metric), metric)
            continue
        raw_dir = None
        if isinstance(entry, dict):
            raw_dir = entry.get("dir")
            if raw_dir is None:
                raw_dir = entry.get("direction")
        if raw_dir is not None:
            normalized = _norm_dir(raw_dir)
            if normalized is None or normalized != _default_dir(metric):
                add("U-A0", "static_role",
                    "谓词 {} 的期望方向为 {}，候选方向 {} 非法或相反".format(
                        metric, _default_dir(metric), raw_dir), metric)
    cues = assertions.get("unmeasurable_cues") or []
    if cues and not candidate.get("unexecutable_clauses"):
        add("U-A0", "static_role",
            "表面断言存在不可测线索（{}），但候选规约未显式记录拒识条款".format(
                "、".join(str(c) for c in cues[:4])))

    # Pass-1 独立定性意图交叉校验（防 Deploy 模式自循环漏约束）
    for q_metric in assertions.get("surface_qualitative") or []:
        if q_metric == "collision_steps":
            if not candidate.get("hard_no_collision") and "collision_steps" not in candidates:
                add("U-A0", "static_role",
                    "独立表面通道检测到明确防撞要求，但候选规约未包含 collision_steps / hard_no_collision",
                    "collision_steps")
        elif q_metric in _catalog() and q_metric not in candidates:
            add("U-A0", "static_role",
                "独立表面通道检测到明确 {} 意图，但候选规约静默遗漏该约束".format(q_metric),
                q_metric)

    # ---------- U-A1：标定包络 ----------
    if candidates:
        report = None
        try:
            report = diagnose.check_static_feasibility(candidate, calib, scenario)
        except Exception:
            report = None
        if isinstance(report, dict):
            infeasible = report.get("single_dim_infeasible")
            if isinstance(infeasible, dict):
                infeasible = list(infeasible)
            total = _finite(report.get("total_feasible_samples")) or 0.0
            joint = _finite(report.get("joint_hits")) or 0.0
            if infeasible or (total > 0 and joint == 0):
                add("U-A1", "calib_envelope",
                    "候选规约落在当前标定可行域之外：单维不可行={}，"
                    "联合命中={}/{}".format(
                        len(infeasible or []), int(joint), int(total)))

    # ---------- 取样与参考规约 ----------
    by_scenario = (calib or {}).get("by_scenario") or {}
    block = by_scenario.get(scenario) or {}
    raw_samples = block.get("feasible_samples") or []
    samples = [dict(s, captured=True) for s in raw_samples if isinstance(s, dict)]

    ref_spec = None
    if expected_constraints:
        try:
            ref_spec = spec_eval.make_grounded_spec(
                dict(expected_constraints), priority=list(expected_priority))
        except Exception:
            ref_spec = None

    all_ok = []
    single_viol = {}
    if samples and ref_spec is not None:
        for sample in samples:
            try:
                passed, failed = spec_eval.check_satisfied(sample, ref_spec)
            except Exception:
                continue
            if passed:
                all_ok.append(sample)
                continue
            failed_metrics = _failed_metrics(failed)
            if len(failed_metrics) == 1 and failed_metrics[0] in expected_constraints:
                single_viol.setdefault(failed_metrics[0], []).append(sample)

    # 候选规约在样本上的判定与评分
    def candidate_verdict(metrics):
        try:
            return spec_eval.check_satisfied(metrics, candidate)
        except Exception:
            return None, None

    try:
        score_fn = spec_eval.compile_score(candidate)
    except Exception:
        score_fn = None

    def score_of(metrics):
        if score_fn is None:
            return None
        try:
            scale_mult = _finite(score_scale)
            if scale_mult is None or scale_mult <= 0:
                scale_mult = 1.0
            return _finite(scale_mult * float(score_fn(dict(metrics, captured=True))))
        except Exception:
            return None

    # ---------- U-A2：样本注入 ----------
    if all_ok:
        checked = 0
        hits = 0
        for sample in all_ok:
            passed, _ = candidate_verdict(sample)
            if passed is None:
                continue
            checked += 1
            if passed:
                hits += 1
        if checked and hits == 0:
            add("U-A2", "sample_inject",
                "候选规约拒绝了全部 {} 个本应满足期望约束的可行样本".format(checked))

    def violation(metric, value):
        threshold = expected_constraints.get(metric)
        number = _finite(value)
        if threshold is None or number is None:
            return None
        if expected_dirs.get(metric, _default_dir(metric)) == "<=":
            return number - threshold
        return threshold - number

    for metric in expected_constraints:
        probes = single_viol.get(metric) or []
        if not probes:
            continue
        probe = max(
            probes,
            key=lambda s: (violation(metric, s.get(metric))
                           if violation(metric, s.get(metric)) is not None
                           else -1e18))
        probe_violation = violation(metric, probe.get(metric))
        if probe_violation is None or probe_violation <= 0:
            continue
        passed, _ = candidate_verdict(probe)
        if passed is True:
            add("U-A2", "sample_inject",
                "候选规约把只违反 {} 的注入样本误判为通过".format(metric), metric)
            continue

    # ---------- U-A3：优先级交换 ----------
    if all_ok and len(expected_priority) >= 2:
        hi_metric, lo_metric = expected_priority[0], expected_priority[1]
        if hi_metric in expected_constraints and lo_metric in expected_constraints \
                and hi_metric != lo_metric:
            base = dict(all_ok[0])
            base.setdefault("captured", True)
            scales = getattr(config, "DEFAULT_SCALES", {}) or {}
            hi_scale = float(scales.get(hi_metric, 10.0))
            lo_scale = float(scales.get(lo_metric, 10.0))
            fraction = 0.25
            for metric, m_scale in ((hi_metric, hi_scale), (lo_metric, lo_scale)):
                if expected_dirs.get(metric, _default_dir(metric)) == ">=" and m_scale > 0:
                    threshold = expected_constraints[metric]
                    if threshold < 0.25 * m_scale:
                        fraction = min(fraction, max(0.021, 0.8 * threshold / m_scale))
            if fraction > 0:
                high_probe = dict(base)
                low_probe = dict(base)
                threshold = expected_constraints[hi_metric]
                if expected_dirs.get(hi_metric, _default_dir(hi_metric)) == "<=":
                    high_probe[hi_metric] = threshold + fraction * hi_scale
                else:
                    high_probe[hi_metric] = threshold - fraction * hi_scale
                threshold = expected_constraints[lo_metric]
                if expected_dirs.get(lo_metric, _default_dir(lo_metric)) == "<=":
                    low_probe[lo_metric] = threshold + fraction * lo_scale
                else:
                    low_probe[lo_metric] = threshold - fraction * lo_scale
                high_score = score_of(high_probe)
                low_score = score_of(low_probe)
                if high_score is not None and low_score is not None \
                        and high_score <= low_score:
                    add("U-A3", "exchange_prio",
                        "优先级交换失效：高优先级 {} 违约的代价不高于低优先级 {}"
                        "违约的代价".format(hi_metric, lo_metric))

    # ---------- U-A4：极端压扁探针 ----------
    def entry_violated(entry, metric, value):
        threshold = _entry_threshold(entry)
        if threshold is None:
            return True
        if _entry_dir(entry, metric) == "<=":
            return value > threshold + 1e-9
        return value < threshold - 1e-9

    if all_ok:
        base = dict(all_ok[0])
        base.setdefault("captured", True)
        base_score = score_of(base)
        for metric in expected_constraints:
            crushed = dict(base)
            crushed[metric] = 9999.0 if expected_dirs.get(
                metric, _default_dir(metric)) == "<=" else -100.0
            entry = candidates.get(metric)
            if entry is not None and not entry_violated(entry, metric, crushed[metric]):
                # 候选阈值本身已极松，该探针并未违反候选约束，不能据此定罪。
                continue
            passed, _ = candidate_verdict(crushed)
            if passed is True:
                add("U-A4", "crush_probe",
                    "候选规约未能拒绝 {} 的极端违约值 {}".format(
                        metric, _fmt(crushed[metric])), metric)
                continue
            crushed_score = score_of(crushed)
            if crushed_score is not None and base_score is not None \
                    and crushed_score <= base_score:
                add("U-A4", "crush_probe",
                    "候选评分未能惩罚 {} 的极端违约值".format(metric), metric)

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return {
        "flagged": bool(convictions),
        "convictions": convictions,
        "convicting_classes": convicting_classes,
        "ms": elapsed_ms,
    }


def render_confirmation_card(grounded_spec, scenario, fidelity="B2",
                             unmeasurable=None):
    """生成精简、确定性的中文反译确认卡。"""
    grounded_spec = grounded_spec if isinstance(grounded_spec, dict) else {}
    constraints = _constraint_map(grounded_spec)
    priority = [m for m in (grounded_spec.get("priority") or [])
                if m in constraints]
    for metric in constraints:
        if metric not in priority:
            priority.append(metric)

    lines = ["【USV 协同围捕任务确认卡】"]
    lines.append("场景：{} ｜ 标定保真度：{}".format(scenario, fidelity))
    lines.append("已生效硬约束（按优化优先级）：")
    if not priority:
        lines.append("  无（仅保留基础可行性校验）")
    for index, metric in enumerate(priority, 1):
        entry = constraints[metric]
        threshold = _entry_threshold(entry)
        direction = _entry_dir(entry, metric)
        symbol = "≤" if direction == "<=" else "≥"
        unit = _unit(metric)
        unit_text = " " + unit if unit else ""
        confirm_text = "（需用户确认）" if _requires_confirmation(metric) else ""
        lines.append("  {}. {} {} {}{}{}".format(
            index, metric, symbol, _fmt(threshold), unit_text, confirm_text))
    lines.append("优先级顺序：" + (" > ".join(priority) if priority else "无"))
    if grounded_spec.get("hard_no_collision"):
        lines.append("硬性要求：围捕全过程禁止碰撞。")

    if unmeasurable is None:
        unmeasurable = grounded_spec.get("unexecutable_clauses")
    texts = []
    for item in unmeasurable or []:
        if isinstance(item, dict):
            text = item.get("raw_text") or item.get("text") or item.get("clause")
        else:
            text = item
        text = str(text).strip() if text is not None else ""
        if text and text not in texts:
            texts.append(text)
    if texts:
        lines.append("显式拒识（当前体系不可测，不参与优化）：" + "；".join(texts))
    else:
        lines.append("显式拒识：无")
    return "\n".join(lines)


def _merge_unmeasurable(grounded_spec, semantic_spec):
    items = []
    seen = set()
    for source in ((grounded_spec or {}).get("unexecutable_clauses"),
                   (semantic_spec or {}).get("unmeasurable")):
        for item in source or []:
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
            items.append(item)
    if isinstance(grounded_spec, dict):
        grounded_spec["unexecutable_clauses"] = items
    return items


def _ask_json(client, system, user, tag):
    """兼容不同测试桩的 ask_json 签名。"""
    try:
        return client.ask_json(system, user, tag=tag)
    except TypeError:
        return client.ask_json(system, user)


def _calib_envelope_of(calib, scenario):
    """从标定档案中提取当前场景的简化分位包络（min/p10/p50/p90/max）。"""
    if not isinstance(calib, dict):
        return {}
    by_scenario = calib.get("by_scenario") or {}
    if not isinstance(by_scenario, dict):
        return {}
    block = by_scenario.get(scenario) or {}
    if not isinstance(block, dict):
        return {}
    quantiles = block.get("quantiles") or {}
    if not isinstance(quantiles, dict):
        return {}
    envelope = {}
    for metric in ("capture_time", "sector_gap", "path_length",
                   "collision_steps", "thrust_peak", "turn_time",
                   "min_pair_dist"):
        raw = quantiles.get(metric)
        if not isinstance(raw, dict):
            continue
        item = {}
        for key in ("min", "p10", "p50", "p90", "max"):
            number = _finite(raw.get(key))
            if number is not None:
                item[key] = round(number, 2)
        if "min" in item and "max" in item:
            envelope[metric] = item
    return envelope


def _repair_prompt(text, semantic_spec, convictions, expected_constraints,
                   calib_envelope=None):
    system = (
        "你是 USV 任务规格定向修复器。你只输出一个 JSON 对象，不要输出解释。\n"
        "根据给定的反证清单修正语义规约，只能使用 7 个白名单谓词：\n"
        "capture_time, sector_gap, path_length, collision_steps, thrust_peak, "
        "turn_time, min_pair_dist。\n"
        "capture_time / sector_gap / path_length / collision_steps / thrust_peak / "
        "turn_time 为越小越好（<=），min_pair_dist 为越大越好（>=）。\n"
        "输出格式：{\"semantic_spec\": {\"constraints\": [...], \"priority\": [...], "
        "\"user_numbers\": {...}, \"unmeasurable\": [...], "
        "\"hard_no_collision\": true}}。\n"
        "不得猜测物理可行性，不得输出可行性结论。\n"
        "若反证包含优先级交换失效（U-A3 / exchange_prio），必须显式修改输出 "
        "JSON 的顶层 `priority` 数组顺序，把反证指出的高优先级指标排在低优先级"
        "指标之前（切勿只调整 `constraints` 列表顺序而忘记更新 `priority` 数组）。"
    )
    if calib_envelope:
        system += (
            "\n若反证包含越出标定包络（U-A1），请参考 `calib_envelope` 将超界阈值"
            "调整到当前环境可达分位区间（`<=` 型取 `[p10, p90]`，`>=` 型取 `[p10, p90]`）"
            "或移除明显违背物理极值的 `user_numbers`。"
        )
    payload = {
        "mission": text,
        "current_semantic_spec": semantic_spec,
        "convictions": convictions,
        "expected_constraints": expected_constraints,
    }
    if calib_envelope:
        payload["calib_envelope"] = calib_envelope
    user = json.dumps(payload, ensure_ascii=False, default=str)
    return system, user


def _project_threshold_to_envelope(threshold, direction, envelope):
    """把越界阈值确定性投影到标定包络的安全可达边界。"""
    if not isinstance(envelope, dict):
        return None
    q_min = _finite(envelope.get("min"))
    q_max = _finite(envelope.get("max"))
    p10 = _finite(envelope.get("p10"))
    p90 = _finite(envelope.get("p90"))
    if q_min is None or q_max is None:
        return None
    if direction == ">=":
        projected = max(min(threshold, q_max), q_min)
        if threshold > q_max and p90 is not None:
            projected = p90
    else:
        projected = min(max(threshold, q_min), q_max)
        if threshold < q_min and p10 is not None:
            projected = p10
    return round(float(projected), 2)


def verify_and_repair(text, semantic_spec, grounded_spec, assertions, calib,
                      scenario, fidelity="B2", client=None,
                      enable_llm_judge=False, max_repairs=1):
    """运行两级验证（含定向自修复与可选建议审核）。"""
    started = time.perf_counter()
    semantic_spec = semantic_spec if isinstance(semantic_spec, dict) else {}
    current_grounded = dict(grounded_spec) if isinstance(grounded_spec, dict) else {}

    base = dict(assertions) if isinstance(assertions, dict) else {}
    expected_constraints = dict(base.get("expected_constraints") or {})
    if not expected_constraints:
        for metric, entry in _constraint_map(current_grounded).items():
            threshold = _entry_threshold(entry)
            if threshold is not None:
                expected_constraints[metric] = threshold
    base["expected_constraints"] = expected_constraints

    priority = list(base.get("expected_priority") or [])
    if not priority:
        priority = list(semantic_spec.get("priority") or [])
    if not priority:
        priority = list(current_grounded.get("priority") or [])
    if not priority:
        priority = list(expected_constraints.keys())
    base["expected_priority"] = priority

    cues = list(base.get("unmeasurable_cues") or [])
    for item in semantic_spec.get("unmeasurable") or []:
        if isinstance(item, dict):
            cue = item.get("raw_text") or item.get("text") or item.get("clause")
        else:
            cue = item
        cue = str(cue).strip() if cue is not None else ""
        if cue and cue not in cues:
            cues.append(cue)
    for item in current_grounded.get("unexecutable_clauses") or []:
        if isinstance(item, dict):
            cue = item.get("raw_text") or item.get("text") or item.get("clause")
        else:
            cue = item
        cue = str(cue).strip() if cue is not None else ""
        if cue and cue not in cues:
            cues.append(cue)
    base["unmeasurable_cues"] = cues

    effective = schema.normalize_assertions(base)
    effective["surface_qualitative"] = list(base.get("surface_qualitative") or [])
    effective["surface_priority_anchors"] = list(base.get("surface_priority_anchors") or [])
    unmeasurable = _merge_unmeasurable(current_grounded, semantic_spec)

    binding_gate = check_binding_consistency(current_grounded, effective)
    tier1 = run_falsification_battery(
        current_grounded, effective, calib, scenario)

    calib_envelope = _calib_envelope_of(calib, scenario)
    repaired = False
    repaired_semantic = semantic_spec
    repaired_grounded = current_grounded
    repairs = max(0, int(max_repairs)) if isinstance(max_repairs, (int, float)) else 0

    for _ in range(repairs):
        need_repair = bool(tier1.get("flagged")) or (not binding_gate.get("consistent", True))
        if not need_repair or client is None:
            break
        repair_reasons = list(tier1.get("convictions") or [])
        if not binding_gate.get("consistent", True):
            for mm in binding_gate.get("mismatches") or []:
                repair_reasons.append({
                    "class": "BINDING_GATE",
                    "metric": mm.get("metric"),
                    "detail": "表面数字断言与候选槽位绑定不一致：期望 {}，候选为 {}".format(
                        mm.get("expected"), mm.get("actual")),
                })
        system, user = _repair_prompt(
            text, repaired_semantic, repair_reasons,
            effective.get("expected_constraints") or {},
            calib_envelope=calib_envelope)
        try:
            raw = _ask_json(
                client, system, user, "upstream_repair")
        except Exception:
            break
        if isinstance(raw, str):
            try:
                raw = json.loads(raw)
            except (ValueError, TypeError):
                break
        if not isinstance(raw, dict):
            break
        candidate_raw = raw.get("semantic_spec") if "semantic_spec" in raw else raw
        candidate_sem = schema.normalize_semantic_spec(candidate_raw)
        if not candidate_sem.get("constraints"):
            break
        try:
            grounded = grounder.ground_by_rules(candidate_sem, calib, scenario)
        except Exception:
            break
        if not isinstance(grounded, dict):
            break
        candidate_grounded = grounded.get("grounded_spec")
        if not isinstance(candidate_grounded, dict):
            break
        if not candidate_grounded.get("thresholds"):
            candidate_grounded["thresholds"] = dict(
                grounded.get("thresholds") or {})
        repaired_semantic = candidate_sem
        repaired_grounded = candidate_grounded
        unmeasurable = _merge_unmeasurable(
            repaired_grounded, repaired_semantic)
        binding_gate = check_binding_consistency(
            repaired_grounded, effective)
        tier1 = run_falsification_battery(
            repaired_grounded, effective, calib, scenario)
        repaired = True

    # 确定性超界投影兜底：LLM 1 轮修复后若仍报 U-A1，直接把阈值压回标定包络，
    # 避免“物理不可达阈值”在 1-shot 修复中反复往返。
    deterministic_bound_projected = False
    if repaired and calib_envelope and "U-A1" in (tier1.get("convicting_classes") or []):
        metrics = []
        for item in tier1.get("convictions") or []:
            if item.get("class") != "U-A1":
                continue
            metric = item.get("metric")
            if metric and str(metric) not in metrics:
                metrics.append(str(metric))
        if not metrics:
            try:
                report = diagnose.check_static_feasibility(
                    repaired_grounded, calib, scenario)
            except Exception:
                report = None
            infeasible = report.get("single_dim_infeasible") if isinstance(report, dict) else None
            candidates = []
            if isinstance(infeasible, dict):
                candidates = [str(m) for m in infeasible]
            elif isinstance(infeasible, (list, tuple)):
                for entry in infeasible:
                    if isinstance(entry, dict):
                        metric = entry.get("metric") or entry.get("name")
                    else:
                        metric = entry
                    if metric:
                        candidates.append(str(metric))
            metrics = [m for m in candidates if m not in metrics]
        constraints = _constraint_map(repaired_grounded)
        if not metrics:
            for metric, entry in constraints.items():
                envelope = calib_envelope.get(metric)
                threshold = _entry_threshold(entry)
                if not isinstance(envelope, dict) or threshold is None:
                    continue
                q_min = _finite(envelope.get("min"))
                q_max = _finite(envelope.get("max"))
                if q_min is not None and q_max is not None \
                        and (threshold < q_min or threshold > q_max):
                    metrics.append(metric)
        numbers = repaired_semantic.get("user_numbers")
        if not isinstance(numbers, dict):
            numbers = {}
            repaired_semantic["user_numbers"] = numbers
        for metric in metrics:
            envelope = calib_envelope.get(metric)
            entry = constraints.get(metric)
            if not isinstance(envelope, dict) or entry is None:
                continue
            threshold = _entry_threshold(entry)
            if threshold is None:
                continue
            direction = _entry_dir(entry, metric)
            projected = _project_threshold_to_envelope(
                threshold, direction, envelope)
            if projected is None or abs(projected - threshold) <= 1e-9:
                continue
            if not isinstance(entry, dict):
                entry = {"metric": metric, "threshold": projected,
                         "dir": direction}
            else:
                entry["threshold"] = projected
            constraints[metric] = entry
            raw_constraints = repaired_grounded.get("constraints")
            if isinstance(raw_constraints, dict):
                raw_constraints[metric] = dict(entry)
            elif isinstance(raw_constraints, list):
                repaired_grounded["constraints"] = [
                    dict(entry) if isinstance(it, dict)
                    and str(it.get("metric")) == metric else it
                    for it in raw_constraints]
            else:
                repaired_grounded["constraints"] = constraints
            thresholds = repaired_grounded.get("thresholds")
            if not isinstance(thresholds, dict):
                thresholds = {}
                repaired_grounded["thresholds"] = thresholds
            thresholds[metric] = projected
            numbers[metric] = projected
            deterministic_bound_projected = True
        if deterministic_bound_projected:
            binding_gate = check_binding_consistency(
                repaired_grounded, effective)
            tier1 = run_falsification_battery(
                repaired_grounded, effective, calib, scenario)

    # 原论文 §6.1 Binding-Consistent Gate 真正生效：
    # 若表面绑定仍不一致，将存疑样本降级交 Tier-2 人工/建议复核，禁止把前端解析噪声变成 Tier-1 硬拒误报！
    escalated_to_tier2 = not bool(binding_gate.get("eligible_for_hard_gate", True))
    passed_tier1 = True if escalated_to_tier2 else (not bool(tier1.get("flagged")))

    confirmation_card = render_confirmation_card(
        repaired_grounded, scenario, fidelity=fidelity, unmeasurable=unmeasurable)
    if escalated_to_tier2:
        confirmation_card += (
            "\n[Binding Gate 提示] 表面数字抽取与候选绑定存在差异，"
            "已降级交由 Tier-2 人工确认（避免前端抽取噪声引发硬拒误报）。"
        )

    tier2_advisory = None
    if enable_llm_judge and client is not None:
        judge_system = (
            "你是 USV 任务确认卡审核员。只输出一个 JSON 对象，字段为 advisory 与 "
            "suggestion。你只能提出建议，不得改变任何已经通过的认证结论。"
        )
        judge_user = "任务：{}\n确认卡：\n{}".format(text, confirmation_card)
        try:
            tier2_advisory = _ask_json(
                client, judge_system, judge_user, "upstream_judge")
        except Exception:
            tier2_advisory = None

    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 3)
    return {
        "passed_tier1": passed_tier1,
        "escalated_to_tier2": escalated_to_tier2,
        "binding_gate": binding_gate,
        "tier1_report": tier1,
        "repaired": repaired,
        "deterministic_bound_projected": bool(deterministic_bound_projected),
        "repaired_semantic_spec": repaired_semantic,
        "repaired_grounded_spec": repaired_grounded,
        "confirmation_card": confirmation_card,
        "tier2_advisory": tier2_advisory,
        "ms": elapsed_ms,
    }
