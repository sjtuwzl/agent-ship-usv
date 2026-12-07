# -*- coding: utf-8 -*-
"""P2.8 多轮增量规约编辑与版本回退（基于 SpecState + SpecDelta + Tier-1 回归证伪防漏约束）。"""

from __future__ import annotations

import copy
import json
import time

import config
from downstream import api
from llm_client import LLMClient

try:
    from . import grounding_gate, parser, schema, verifier
except ImportError:  # pragma: no cover
    import grounding_gate
    import parser
    import schema
    import verifier


def _delta_sys_prompt():
    return (
        "你是水面无人艇（USV）协同围捕多轮任务增量编辑器。\n"
        "用户已有当前规约，现在在交互中途提出了补充、修改或放宽要求。\n"
        "你必须只输出增量补丁 SpecDelta JSON（不要输出 markdown 或额外解释），严禁静默丢弃用户未要求删除的旧约束！\n\n"
        "【白名单谓词（仅 7 项）】\n"
        "- capture_time(s, <=): 捕获时间/快慢\n"
        "- min_pair_dist(m, >=): 安全间距/防碰距离\n"
        "- sector_gap(deg, <=): 队形铺开/均匀包围角间隙\n"
        "- path_length(m, <=): 官方能耗代理（省电/省油/节能/总航程）\n"
        "- collision_steps(steps, <=): 零碰撞/别撞船\n"
        "- turn_time(s, <=): 转向快/灵活\n"
        "- thrust_peak(deg, <=): 推力/舵角峰值\n\n"
        "【规则】\n"
        "1. 若追问包含超出 7 项白名单的不可测传感器（噪声分贝/水深/横倾/雷达）或单艇分时/异构编排，\n"
        "   设 action=\"unmeasurable\" 并在 unmeasurable 列出原文；\n"
        "2. 若追问完全指代不清或自相矛盾，设 action=\"ambiguous\" 并填 clarification_question；\n"
        "3. 否则设 action=\"patch\"，只在 add_or_update 中列出需要新增或修改的约束，\n"
        "   只在 remove 中列出用户明确要求取消的约束（如“不管能耗了”-> remove: [\"path_length\"]）；\n"
        "   若用户调整了优先级，填新的完整 priority 列表，否则 priority 填 null 表示沿用原顺序。\n\n"
        "【输出 JSON 格式】\n"
        "{\"action\": \"patch|unmeasurable|ambiguous\", "
        "\"add_or_update\": [{\"metric\": \"...\", \"level\": \"high|medium|low\", \"threshold\": 可选数值或null}], "
        "\"remove\": [], \"priority\": null或[\"...\"], \"hard_no_collision\": null或true或false, "
        "\"unmeasurable\": [], \"clarification_question\": \"\", \"reason\": \"简短中文说明\"}"
    )


def apply_spec_delta(spec_state, delta, followup_text=""):
    """确定性地将 SpecDelta 补丁合入当前 SpecState，返回 (new_semantic, untouched_metrics, diff_summary)。"""
    if not isinstance(spec_state, dict):
        raise ValueError("spec_state must be a dict")
    delta = delta if isinstance(delta, dict) else {}
    cur_sem = schema.normalize_semantic_spec(spec_state.get("semantic_spec") or {})
    new_sem = copy.deepcopy(cur_sem)

    old_map = {c["metric"]: dict(c) for c in new_sem.get("constraints") or []}
    old_nums = dict(new_sem.get("user_numbers") or {})
    removed = []
    updated = []
    added = []

    # 1) 删除用户明确取消的约束
    remove_set = {str(m) for m in (delta.get("remove") or []) if m in config.PREDICATE_CATALOG}
    for m in sorted(remove_set):
        if m in old_map:
            old_map.pop(m, None)
            old_nums.pop(m, None)
            removed.append(m)

    # 2) 新增或更新约束
    touched = set(remove_set)
    for item in delta.get("add_or_update") or []:
        if not isinstance(item, dict):
            continue
        m = str(item.get("metric") or "")
        if m not in config.PREDICATE_CATALOG:
            new_sem.setdefault("unmeasurable", []).append(
                {"raw_text": str(item.get("raw_text") or m), "reason": "not_in_catalog"})
            continue
        touched.add(m)
        better = (config.PREDICATE_CATALOG[m] or {}).get("better", "min")
        default_d = "<=" if better == "min" else ">="
        existed = m in old_map
        entry = dict(old_map.get(m) or {"metric": m, "level": "medium", "dir": default_d})
        if item.get("level") in ("high", "medium", "low"):
            entry["level"] = item["level"]
        thr = item.get("threshold")
        if thr is not None:
            try:
                fthr = float(thr)
                entry["threshold"] = fthr
                old_nums[m] = fthr
            except (TypeError, ValueError):
                pass
        elif "threshold" in item and item["threshold"] is None:
            # 明确改为纯定性等级
            entry.pop("threshold", None)
            old_nums.pop(m, None)
        old_map[m] = entry
        if existed:
            updated.append(m)
        else:
            added.append(m)

    new_sem["constraints"] = list(old_map.values())
    new_sem["user_numbers"] = old_nums

    # 3) 优先级更新（保底保留所有现存约束）
    if isinstance(delta.get("priority"), list) and delta["priority"]:
        prio = [str(m) for m in delta["priority"] if str(m) in old_map]
    else:
        prio = [m for m in (new_sem.get("priority") or []) if m in old_map]
    for m in old_map:
        if m not in prio:
            prio.append(m)
    new_sem["priority"] = prio

    if delta.get("hard_no_collision") is not None:
        new_sem["hard_no_collision"] = bool(delta["hard_no_collision"])

    for u in delta.get("unmeasurable") or []:
        if isinstance(u, str):
            new_sem.setdefault("unmeasurable", []).append({"raw_text": u, "reason": "unmeasurable"})
        elif isinstance(u, dict):
            new_sem.setdefault("unmeasurable", []).append(dict(u))

    new_sem = schema.normalize_semantic_spec(new_sem)
    untouched = [m for m in (cur_sem.get("priority") or []) if m in old_map and m not in touched]

    parts = []
    if added:
        parts.append("新增：" + "、".join(added))
    if updated:
        parts.append("调整：" + "、".join(updated))
    if removed:
        parts.append("移除：" + "、".join(removed))
    if isinstance(delta.get("priority"), list) and delta["priority"]:
        parts.append("新优先级：" + " > ".join(new_sem["priority"]))
    diff_summary = "；".join(parts) if parts else (delta.get("reason") or "规约微调")
    return new_sem, untouched, diff_summary


def rollback_spec_state(spec_state, target_revision=None):
    """回退 SpecState 到指定历史版本（默认上一版），返回新的 SpecState 副本。"""
    if not isinstance(spec_state, dict):
        raise ValueError("spec_state must be a dict")
    history = list(spec_state.get("history") or [])
    if not history:
        return copy.deepcopy(spec_state)
    if target_revision is None:
        snap = copy.deepcopy(history[-1])
        rest_hist = copy.deepcopy(history[:-1])
    else:
        idx = None
        for i, h in enumerate(history):
            if int(h.get("revision", -1)) == int(target_revision):
                idx = i
                break
        if idx is None:
            raise ValueError(f"Revision {target_revision} not found in history")
        snap = copy.deepcopy(history[idx])
        rest_hist = copy.deepcopy(history[:idx])
    snap["history"] = rest_hist
    return snap


def refine_mission(spec_state, followup_text, client=None, solve=True,
                   bo_budget=18, eval_seeds=(0, 1, 2), max_relax_rounds=1,
                   strict_safety=False, retry_on_search_failure=True):
    """在已有 SpecState 基础上处理多轮中文修改要求，执行增量落地、防回归证伪与重求解。"""
    started = time.perf_counter()
    if not isinstance(spec_state, dict):
        raise ValueError("spec_state must be a valid SpecState dict")

    fidelity = spec_state.get("fidelity", "B2")
    executor = spec_state.get("executor", "ideal")
    scenario = spec_state.get("scenario", "straight")
    calib = grounding_gate.load_calib(fidelity, executor)

    active_client = client
    if active_client is None:
        active_client = LLMClient(temperature=0.0, use_cache=True)

    # 1) 抽取增量 SpecDelta
    t_p = time.perf_counter()
    surf = parser.extract_surface_assertions(followup_text)
    cur_card = verifier.render_confirmation_card(
        spec_state.get("grounded_spec") or {}, scenario, fidelity=fidelity)
    user_msg = json.dumps({
        "current_revision": spec_state.get("revision", 1),
        "current_semantic_spec": spec_state.get("semantic_spec"),
        "current_confirmation_card": cur_card,
        "followup_request": followup_text,
        "surface_numbers_hint": surf.get("user_numbers") or {},
    }, ensure_ascii=False, default=str)
    delta = active_client.ask_json(_delta_sys_prompt(), user_msg, tag="upstream_refine")
    if not isinstance(delta, dict):
        delta = {"action": "ambiguous", "clarification_question": "未能理解您的修改要求，请说明要调整哪项指标。"}
    parse_ms = round((time.perf_counter() - t_p) * 1000.0, 2)

    action = str(delta.get("action") or "patch").strip().lower()
    if action == "ambiguous":
        return {
            "status": "needs_clarification",
            "scenario": scenario,
            "fidelity": fidelity,
            "executor": executor,
            "spec_state": spec_state,
            "delta": delta,
            "diff_summary": "",
            "confirmation_card": cur_card,
            "parse": {"status": "ambiguous", "scenario": scenario, "scenario_source": "state",
                      "clarification_question": delta.get("clarification_question") or "请明确要修改的约束或优先级。",
                      "reason": delta.get("reason", ""), "semantic_spec": spec_state.get("semantic_spec")},
            "grounding": None,
            "verification": None,
            "downstream": None,
            "user_summary": "修改指令存在歧义，已保留原规约：" + str(delta.get("clarification_question") or ""),
            "timings_ms": {"parse": parse_ms, "grounding": 0.0, "verification": 0.0, "solve": 0.0,
                           "total": round((time.perf_counter() - started) * 1000.0, 2)},
        }

    if action == "unmeasurable" or (surf.get("unmeasurable_cues") and not delta.get("add_or_update")):
        cues = [u.get("raw_text") if isinstance(u, dict) else str(u)
                for u in (delta.get("unmeasurable") or [])] + list(surf.get("unmeasurable_cues") or [])
        cues = list(dict.fromkeys(c for c in cues if c))
        return {
            "status": "unmeasurable",
            "scenario": scenario,
            "fidelity": fidelity,
            "executor": executor,
            "spec_state": spec_state,
            "delta": delta,
            "diff_summary": "",
            "confirmation_card": cur_card,
            "parse": {"status": "unmeasurable", "scenario": scenario, "scenario_source": "state",
                      "reason": delta.get("reason", "包含不可测或超纲战术修改"),
                      "semantic_spec": {"unmeasurable": [{"raw_text": c, "reason": "unmeasurable"} for c in cues]}},
            "grounding": None,
            "verification": None,
            "downstream": None,
            "user_summary": "修改指令包含当前体系无法支持的要求，已保留原规约：" + "；".join(cues),
            "timings_ms": {"parse": parse_ms, "grounding": 0.0, "verification": 0.0, "solve": 0.0,
                           "total": round((time.perf_counter() - started) * 1000.0, 2)},
        }

    # 2) 应用增量补丁 + 标定落地门控
    new_sem, untouched, diff_summary = apply_spec_delta(spec_state, delta, followup_text)
    g = grounding_gate.ground_and_gate(new_sem, calib, scenario)
    if not g["feasible"]:
        return {
            "status": "infeasible",
            "scenario": scenario,
            "fidelity": fidelity,
            "executor": executor,
            "spec_state": spec_state,
            "delta": delta,
            "diff_summary": diff_summary,
            "confirmation_card": cur_card,
            "parse": {"status": "clear", "scenario": scenario, "scenario_source": "state",
                      "reason": diff_summary, "semantic_spec": new_sem},
            "grounding": g,
            "verification": None,
            "downstream": None,
            "user_summary": f"新修改（{diff_summary}）与现有约束在 {fidelity} 下冲突，已保留原规约。{g.get('gap_summary', '')}",
            "timings_ms": {"parse": parse_ms, "grounding": g["ms"], "verification": 0.0, "solve": 0.0,
                           "total": round((time.perf_counter() - started) * 1000.0, 2)},
        }

    # 3) 构造回归断言表（验证未触及的旧约束未被静默丢弃！）并跑 Tier-1 证伪电池
    new_gs = g["grounded_spec"]
    reg_assertions = schema.normalize_assertions({
        "expected_constraints": dict(new_gs.get("thresholds") or {}),
        "expected_priority": list(new_sem.get("priority") or []),
        "unmeasurable_cues": [],
        "user_numbers": dict(new_sem.get("user_numbers") or {}),
    })
    reg_assertions["surface_qualitative"] = list(untouched)

    v = verifier.verify_and_repair(
        f"{spec_state.get('mission_text', '')}\n[增量修改]: {followup_text}",
        new_sem, new_gs, reg_assertions, calib, scenario,
        fidelity=fidelity, client=active_client, enable_llm_judge=False, max_repairs=1,
    )
    if not v["passed_tier1"]:
        return {
            "status": "verification_failed",
            "scenario": scenario,
            "fidelity": fidelity,
            "executor": executor,
            "spec_state": spec_state,
            "delta": delta,
            "diff_summary": diff_summary,
            "confirmation_card": v["confirmation_card"],
            "parse": {"status": "clear", "scenario": scenario, "scenario_source": "state",
                      "reason": diff_summary, "semantic_spec": new_sem},
            "grounding": g,
            "verification": v,
            "downstream": None,
            "user_summary": "增量修改未通过 Tier-1 回归证伪，已保留原规约。",
            "timings_ms": {"parse": parse_ms, "grounding": g["ms"], "verification": v["ms"], "solve": 0.0,
                           "total": round((time.perf_counter() - started) * 1000.0, 2)},
        }

    # 4) 生成新版本 SpecState（记录 history 以便一键回退）
    active_sem = v.get("repaired_semantic_spec") or new_sem
    active_gs = v.get("repaired_grounded_spec") or new_gs
    prev_snap = copy.deepcopy(spec_state)
    prev_hist = list(prev_snap.pop("history", []) or [])
    prev_hist.append(prev_snap)

    new_state = schema.make_spec_state(
        f"{spec_state.get('mission_text', '')} ｜ [v{int(spec_state.get('revision', 1)) + 1}: {followup_text}]",
        scenario, fidelity, executor, active_sem, active_gs, reg_assertions,
        revision=int(spec_state.get("revision", 1)) + 1,
        history=prev_hist,
    )

    dn = None
    status = "verified_ready"
    solve_ms = 0.0
    if solve:
        t_s = time.perf_counter()
        dn = api.solve_and_verify(
            active_sem, scenario, calib,
            fidelity=fidelity, executor=executor,
            bo_budget=bo_budget, eval_seeds=eval_seeds,
            auto_attribute=True, max_relax_rounds=max_relax_rounds,
            strict_safety=strict_safety,
            retry_on_search_failure=retry_on_search_failure,
        )
        solve_ms = round((time.perf_counter() - t_s) * 1000.0, 2)
        status = "solved" if dn.get("passed") else "solve_failed"

    return {
        "status": status,
        "scenario": scenario,
        "fidelity": fidelity,
        "executor": executor,
        "spec_state": new_state,
        "delta": delta,
        "diff_summary": diff_summary,
        "confirmation_card": v["confirmation_card"],
        "parse": {"status": "clear", "scenario": scenario, "scenario_source": "state",
                  "reason": diff_summary, "semantic_spec": active_sem},
        "grounding": g,
        "verification": v,
        "downstream": dn,
        "user_summary": f"已升级至规约 v{new_state['revision']}（{diff_summary}），状态：{status}。",
        "timings_ms": {
            "parse": parse_ms,
            "grounding": g["ms"],
            "verification": v["ms"],
            "solve": solve_ms,
            "total": round((time.perf_counter() - started) * 1000.0, 2),
        },
    }
