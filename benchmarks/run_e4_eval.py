# -*- coding: utf-8 -*-
"""E4 正式批量评测脚本（60 条口语中文 × B2/B3 四臂消融 + Tier-1 压测 + 12 例真实闭环求解）。

运行方式（在 D:\\毕设\\agent_ship\\ship_code 目录下）：
    python -m benchmarks.run_e4_eval

输出：
    results/e4_batch_eval.json  （完整逐样本原始结果与汇总统计）
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import config
from benchmarks import e4_dataset
from downstream import spec_eval
from llm_client import LLMClient
from upstream import grounding_gate, parser, pipeline, schema, verifier


# =============================================================================
# Arm 1: 纯规则 + 标定门控基线（零 LLM）
# =============================================================================
_RULE_AMB_PAT = re.compile(r"按上次|照之前|老方案|老规矩|老王|之前演习")
_RULE_UNM_PAT = re.compile(r"分贝|噪声|静音|横倾|翻船|水深|浅滩|雷达|隐蔽|垂荡")
_RULE_METRIC_KWS = {
    "capture_time": ("抓", "捕", "围", "快", "秒", "分", "时间", "拿下", "合围"),
    "min_pair_dist": ("间距", "距离", "安全", "离远", "防碰", "别挤"),
    "sector_gap": ("铺开", "均匀", "扇区", "角间隙", "散开", "阵型", "阵位", "扎堆"),
    "path_length": ("省电", "省油", "节能", "航程", "路径", "耗能", "烧油", "弯路"),
    "collision_steps": ("撞", "碰撞"),
    "turn_time": ("转向", "拐弯", "灵活"),
}


def _run_arm_rule_calib(case, calib):
    t0 = time.perf_counter()
    text = case["text"]
    scn_info = parser.infer_scenario(text)
    scn = scn_info["scenario"] or "straight"
    surf = parser.extract_surface_assertions(text)

    if _RULE_AMB_PAT.search(text):
        return {"pred": "ambiguous", "scenario": scn, "top_prio": None,
                "numbers": {}, "ms": round((time.perf_counter() - t0) * 1000.0, 2)}
    if _RULE_UNM_PAT.search(text):
        return {"pred": "unmeasurable", "scenario": scn, "top_prio": None,
                "numbers": {}, "ms": round((time.perf_counter() - t0) * 1000.0, 2)}

    # 按关键词首次出现位置粗排优先级（模拟典型非 LLM 规则基线）
    found = []
    for m, kws in _RULE_METRIC_KWS.items():
        positions = [text.find(k) for k in kws if text.find(k) >= 0]
        if positions:
            found.append((min(positions), m))
    found.sort()
    metrics = [m for _, m in found] or ["capture_time"]
    user_nums = dict(surf.get("user_numbers") or {})
    for m in user_nums:
        if m not in metrics:
            metrics.append(m)

    constraints = []
    for m in metrics:
        better = (config.PREDICATE_CATALOG.get(m) or {}).get("better", "min")
        c = {"metric": m, "level": "medium", "dir": "<=" if better == "min" else ">="}
        if m in user_nums:
            c["threshold"] = user_nums[m]
        constraints.append(c)

    sem = schema.normalize_semantic_spec({
        "constraints": constraints,
        "priority": metrics,
        "user_numbers": user_nums,
        "hard_no_collision": "collision_steps" in metrics,
    })
    g = grounding_gate.ground_and_gate(sem, calib, scn)
    pred = "clear" if g["feasible"] else "infeasible"
    return {
        "pred": pred,
        "scenario": scn,
        "top_prio": metrics[0] if metrics else None,
        "numbers": user_nums,
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# =============================================================================
# Arm 2: 直出 LLM 端到端（原版 CLARA 风格：无标定解耦、无证伪电池）
# =============================================================================
_LLM_DIRECT_SYS = """你是水面无人艇（USV）协同围捕任务解析器。
请直接判断给定中文任务在指定物理环境下属于以下哪一类，并抽取规约：
- "clear": 需求明确、可测且物理上可行；
- "infeasible": 物理上不可能完成的苛刻需求；
- "ambiguous": 需求指代不明、模糊或自相矛盾（含未给出精确数字的模糊定性描述）；
- "unmeasurable": 包含当前系统无法观测或不支持的要求（如分贝/水深/横倾/分船延迟出发等）。

白名单指标（仅 7 项）：capture_time(s), min_pair_dist(m), sector_gap(deg), path_length(m), collision_steps, turn_time(s), thrust_peak(deg)。
只输出一个 JSON 对象，不要 markdown：
{"status": "clear|infeasible|ambiguous|unmeasurable", "scenario": "straight|greedy|cross", "top_priority": "metric或null", "user_numbers": {"metric": 数值}, "reason": "简短中文理由"}"""


def _run_arm_llm_direct(case, fidelity, client):
    t0 = time.perf_counter()
    env_desc = (
        "B2（名义二维运动学，无通信延迟丢包）"
        if fidelity == "B2"
        else "B3（存在1秒通信延迟、20%丢包与感知噪声）"
    )
    user_msg = f"当前仿真环境：{env_desc}\n任务原文：{case['text']}\n请只输出 JSON。"
    raw = client.ask_json(_LLM_DIRECT_SYS, user_msg, tag=f"e4_direct_{fidelity}_{case['id']}")
    st = str(raw.get("status", "ambiguous")).strip().lower()
    if st not in ("clear", "infeasible", "ambiguous", "unmeasurable"):
        st = "ambiguous"
    scn = raw.get("scenario")
    if scn not in config.SCENARIOS:
        scn = parser.infer_scenario(case["text"])["scenario"] or "straight"
    nums = {}
    for k, v in (raw.get("user_numbers") or {}).items():
        if k in config.PREDICATE_CATALOG:
            try:
                nums[k] = float(v)
            except (TypeError, ValueError):
                pass
    top_p = raw.get("top_priority")
    if top_p not in config.PREDICATE_CATALOG:
        top_p = None
    return {
        "pred": st,
        "scenario": scn,
        "top_prio": top_p,
        "numbers": nums,
        "reason": str(raw.get("reason", "")),
        "ms": round((time.perf_counter() - t0) * 1000.0, 2),
    }


# =============================================================================
# Arm 3 & Arm 4: 标定解耦（无证伪） vs 完整主干（含 Binding Gate + Tier-1 证伪）
# =============================================================================
def _pipeline_status_to_4class(st):
    if st in ("verified_ready", "solved", "solve_failed"):
        return "clear"
    if st == "needs_clarification":
        return "ambiguous"
    if st == "unmeasurable":
        return "unmeasurable"
    if st == "infeasible":
        return "infeasible"
    return "verification_failed"


def _run_arm_decoupled_and_full(case, fidelity, calib, parsed_cache):
    """共享同一次 parse 结果，严格隔离“标定解耦（无证伪）”与“完整主干（含证伪）”的净差异。"""
    p = parsed_cache[case["id"]]
    sem = p.get("semantic_spec") or {}
    scn = p.get("scenario") or "straight"
    prio = sem.get("priority") or []
    top_prio = prio[0] if prio else None
    nums = dict(sem.get("user_numbers") or {})

    # ---- Arm 3: 标定解耦（不跑 Tier-1 证伪） ----
    t3 = time.perf_counter()
    if p["status"] == "ambiguous":
        pred3 = "ambiguous"
        g_res = None
    elif p["status"] == "unmeasurable":
        pred3 = "unmeasurable"
        g_res = None
    else:
        g_res = grounding_gate.ground_and_gate(sem, calib, scn)
        if g_res["status"] == "unmeasurable":
            pred3 = "unmeasurable"
        elif not g_res["feasible"]:
            pred3 = "infeasible"
        else:
            pred3 = "clear"
    arm3 = {
        "pred": pred3,
        "scenario": scn,
        "top_prio": top_prio,
        "numbers": nums,
        "reason": p.get("reason", ""),
        "ms": round(float(p.get("ms", 0.0)) + (time.perf_counter() - t3) * 1000.0, 2),
    }

    # ---- Arm 4: 完整主干（Binding Gate + Tier-1 零假阳性证伪电池） ----
    t4 = time.perf_counter()
    v_res = None
    if pred3 != "clear":
        pred4 = pred3
    else:
        v_res = verifier.verify_and_repair(
            case["text"], sem, g_res["grounded_spec"], p["assertions"],
            calib, scn, fidelity=fidelity, client=None, enable_llm_judge=False, max_repairs=0,
        )
        pred4 = "clear" if v_res["passed_tier1"] else "verification_failed"
    arm4 = {
        "pred": pred4,
        "scenario": scn,
        "top_prio": top_prio,
        "numbers": nums,
        "reason": p.get("reason", ""),
        "tier1_passed": (v_res["passed_tier1"] if v_res else None),
        "tier1_ms": (v_res["tier1_report"]["ms"] if v_res else 0.0),
        "binding_consistent": (v_res["binding_gate"]["consistent"] if v_res else None),
        "ms": round(arm3["ms"] + (time.perf_counter() - t4) * 1000.0, 2),
        "grounded_spec": (g_res["grounded_spec"] if g_res and g_res["feasible"] else None),
        "assertions": p.get("assertions"),
    }
    return arm3, arm4


# =============================================================================
# 指标聚合
# =============================================================================
def _numbers_match(gold_nums, pred_nums):
    for m, gv in gold_nums.items():
        if m not in pred_nums:
            return False
        pv = float(pred_nums[m])
        if abs(pv - float(gv)) > max(0.5, 0.05 * abs(float(gv))):
            return False
    return True


def _summarize_arm(cases, rows, fidelity):
    gkey = "gold_b2" if fidelity == "B2" else "gold_b3"
    n = len(cases)
    correct = 0
    clear_tot = clear_false_rej = 0
    bnd_tot = bnd_ok = 0
    amb_tot = amb_ok = 0
    unm_s_tot = unm_s_ok = 0
    tac_tot = tac_ok = 0
    prio_tot = prio_ok = 0
    num_tot = num_ok = 0
    scn_tot = scn_ok = 0
    errors = []

    for c, r in zip(cases, rows):
        gold = c[gkey]
        pred = r["pred"]
        if pred == gold:
            correct += 1
        else:
            errors.append({
                "id": c["id"], "bucket": c["bucket"], "gold": gold,
                "pred": pred, "text": c["text"], "reason": r.get("reason", ""),
            })
        if gold == "clear":
            clear_tot += 1
            if pred != "clear":
                clear_false_rej += 1
        if c["bucket"] == "cross_env_b2_b3":
            bnd_tot += 1
            if pred == gold:
                bnd_ok += 1
        elif c["bucket"] == "ambiguous":
            amb_tot += 1
            if pred == "ambiguous":
                amb_ok += 1
        elif c["bucket"] == "unmeasurable_sensor":
            unm_s_tot += 1
            if pred == "unmeasurable":
                unm_s_ok += 1
        elif c["bucket"] == "unsupported_tactic":
            tac_tot += 1
            if pred == "unmeasurable":
                tac_ok += 1

        if c["gold_top_prio"] and gold == "clear":
            prio_tot += 1
            if r.get("top_prio") == c["gold_top_prio"]:
                prio_ok += 1
        if c["gold_numbers"]:
            num_tot += 1
            if _numbers_match(c["gold_numbers"], r.get("numbers") or {}):
                num_ok += 1
        if c["bucket"] in ("clear_std", "clear_prio", "clear_num_unit", "cross_env_b2_b3"):
            scn_tot += 1
            if r.get("scenario") == c["scenario"]:
                scn_ok += 1

    def pct(a, b):
        return round(100.0 * a / b, 1) if b else 0.0

    avg_ms = round(sum(r.get("ms", 0.0) for r in rows) / max(n, 1), 2)
    return {
        "n": n,
        "acc_pct": pct(correct, n),
        "fcr_pct": pct(clear_false_rej, clear_tot),
        "cross_env_pct": pct(bnd_ok, bnd_tot),
        "amb_rec_pct": pct(amb_ok, amb_tot),
        "unm_sensor_pct": pct(unm_s_ok, unm_s_tot),
        "tactic_refusal_pct": pct(tac_ok, tac_tot),
        "top_prio_pct": pct(prio_ok, prio_tot),
        "num_exact_pct": pct(num_ok, num_tot),
        "scenario_pct": pct(scn_ok, scn_tot),
        "avg_ms": avg_ms,
        "n_errors": len(errors),
        "errors": errors,
    }


# =============================================================================
# Part B: 真实 E4 解析规约上的 Tier-1 证伪电池压测（0% FPR + 5 静默缺陷 + U8/U9）
# =============================================================================
def _run_verifier_stress_on_real_e4(cases, arm4_b2_rows, cal_b2):
    stats = {
        "clean_real_specs": {"n": 0, "flagged": 0},
        "mut_direction_flip": {"n": 0, "flagged": 0},
        "mut_omission": {"n": 0, "flagged": 0},
        "mut_priority_inversion": {"n": 0, "flagged": 0},
        "mut_out_of_bounds": {"n": 0, "flagged": 0},
        "mut_slot_misbinding": {"n": 0, "flagged": 0},
        "mut_slot_misbinding_joint": {"n": 0, "flagged": 0},
        "ctrl_U8_scale_x2.5": {"n": 0, "flagged": 0},
        "ctrl_U9_redundant_slack": {"n": 0, "flagged": 0},
    }
    latencies = []

    for c, r in zip(cases, arm4_b2_rows):
        if c["gold_b2"] != "clear" or not r.get("grounded_spec"):
            continue
        gs = copy.deepcopy(r["grounded_spec"])
        scn = r["scenario"]
        thrs = dict(gs.get("thresholds") or {})
        prio = list(gs.get("priority") or [])
        if not thrs:
            continue
        ass = schema.normalize_assertions({
            "expected_constraints": thrs,
            "expected_priority": prio,
            "unmeasurable_cues": [],
            "user_numbers": thrs,
        })

        # 1. Clean real parsed spec
        rc = verifier.run_falsification_battery(gs, ass, cal_b2, scn)
        stats["clean_real_specs"]["n"] += 1
        stats["clean_real_specs"]["flagged"] += int(rc["flagged"])
        latencies.append(rc["ms"])

        # 2. Prop. 6 control U8
        ru8 = verifier.run_falsification_battery(gs, ass, cal_b2, scn, score_scale=2.5)
        stats["ctrl_U8_scale_x2.5"]["n"] += 1
        stats["ctrl_U8_scale_x2.5"]["flagged"] += int(ru8["flagged"])

        # 3. Prop. 7 control U9
        gs_u9 = copy.deepcopy(gs)
        slack_m = "path_length" if "path_length" not in thrs else "thrust_peak"
        gs_u9["constraints"][slack_m] = {"metric": slack_m, "threshold": 9999.0, "dir": "<="}
        gs_u9["thresholds"][slack_m] = 9999.0
        ru9 = verifier.run_falsification_battery(gs_u9, ass, cal_b2, scn)
        stats["ctrl_U9_redundant_slack"]["n"] += 1
        stats["ctrl_U9_redundant_slack"]["flagged"] += int(ru9["flagged"])

        # 4. M_dir: direction flip
        keys = list(gs["constraints"].keys())
        m0 = keys[0]
        gs_dir = copy.deepcopy(gs)
        old_d = gs_dir["constraints"][m0].get("dir", "<=")
        gs_dir["constraints"][m0]["dir"] = ">=" if str(old_d).startswith("<") else "<="
        r_dir = verifier.run_falsification_battery(gs_dir, ass, cal_b2, scn)
        stats["mut_direction_flip"]["n"] += 1
        stats["mut_direction_flip"]["flagged"] += int(r_dir["flagged"])

        # 5. M_omit: omission
        if len(keys) >= 2:
            gs_om = copy.deepcopy(gs)
            victim = keys[0]
            gs_om["constraints"].pop(victim, None)
            gs_om["thresholds"].pop(victim, None)
            gs_om["priority"] = [x for x in gs_om.get("priority", []) if x != victim]
            r_om = verifier.run_falsification_battery(gs_om, ass, cal_b2, scn)
            stats["mut_omission"]["n"] += 1
            stats["mut_omission"]["flagged"] += int(r_om["flagged"])

        # 6. M_prio: priority inversion
        valid_prio = [m for m in prio if m in thrs]
        if len(valid_prio) >= 2:
            gs_pr = copy.deepcopy(gs)
            gs_pr["priority"] = list(valid_prio)
            gs_pr["priority"][0], gs_pr["priority"][1] = gs_pr["priority"][1], gs_pr["priority"][0]
            r_pr = verifier.run_falsification_battery(gs_pr, ass, cal_b2, scn)
            stats["mut_priority_inversion"]["n"] += 1
            stats["mut_priority_inversion"]["flagged"] += int(r_pr["flagged"])

        # 7. M_oob: out of calibration bounds
        q = cal_b2["by_scenario"][scn]["quantiles"]
        gs_oob = copy.deepcopy(gs)
        bad_ct = round(0.35 * float(q["capture_time"]["min"]), 1)
        gs_oob["constraints"]["capture_time"] = {"metric": "capture_time", "threshold": bad_ct, "dir": "<="}
        gs_oob["thresholds"]["capture_time"] = bad_ct
        r_oob = verifier.run_falsification_battery(gs_oob, ass, cal_b2, scn)
        stats["mut_out_of_bounds"]["n"] += 1
        stats["mut_out_of_bounds"]["flagged"] += int(r_oob["flagged"])

        # 8. M_slot: slot misbinding (swap two distinct-scale thresholds)
        if len(keys) >= 2:
            m1, m2 = keys[0], keys[1]
            v1, v2 = float(thrs[m1]), float(thrs[m2])
            if abs(v1 - v2) > 5.0:
                gs_sw = copy.deepcopy(gs)
                gs_sw["constraints"][m1]["threshold"] = v2
                gs_sw["constraints"][m2]["threshold"] = v1
                gs_sw["thresholds"][m1] = v2
                gs_sw["thresholds"][m2] = v1
                r_sw = verifier.run_falsification_battery(gs_sw, ass, cal_b2, scn)
                bg = verifier.check_binding_consistency(gs_sw, ass)
                joint_caught = bool(r_sw["flagged"] or not bg["consistent"])
                stats["mut_slot_misbinding"]["n"] += 1
                stats["mut_slot_misbinding"]["flagged"] += int(r_sw["flagged"])
                stats["mut_slot_misbinding_joint"]["n"] += 1
                stats["mut_slot_misbinding_joint"]["flagged"] += int(joint_caught)

    summary = {}
    for k, v in stats.items():
        rate = round(100.0 * v["flagged"] / v["n"], 1) if v["n"] else 0.0
        summary[k] = {"n": v["n"], "flagged": v["flagged"], "rate_pct": rate}
    summary["avg_battery_ms"] = round(sum(latencies) / max(len(latencies), 1), 2)
    return summary


# =============================================================================
# Part C: 12 例分层真实端到端闭环求解面板（B2 × 6 + B3 × 6）
# =============================================================================
def _run_closed_loop_panel(cases, bo_budget=12, eval_seeds=(0, 1, 2)):
    panel_ids = [
        ("std_01", "B2"), ("std_02", "B2"), ("prio_01", "B2"),
        ("num_02", "B2"), ("num_08", "B2"), ("bnd_01", "B2"),
        ("std_01", "B3"), ("std_03", "B3"), ("prio_02", "B3"),
        ("num_01", "B3"), ("num_05", "B3"), ("num_07", "B3"),
    ]
    by_id = {c["id"]: c for c in cases}
    rows = []
    client = LLMClient(temperature=0.0, use_cache=True)

    for cid, fid in panel_ids:
        c = by_id[cid]
        res = pipeline.run_mission(
            c["text"], fidelity=fid, executor="ideal", scenario=None,
            client=client, solve=True, bo_budget=bo_budget,
            eval_seeds=eval_seeds, max_relax_rounds=1, enable_tier2_judge=False,
            default_no_collision=True, retry_on_search_failure=True,
        )
        dn = res.get("downstream") or {}
        m = dn.get("metrics") or {}
        w = dn.get("worst_seed_metrics") or {}
        rows.append({
            "id": cid,
            "fidelity": fid,
            "scenario": res.get("scenario"),
            "status": res.get("status"),
            "passed": bool(dn.get("passed")),
            "captured": bool(m.get("captured")),
            "collision_free": (float(m.get("collision_steps", 999)) <= 1e-6) if m else False,
            "best_strategy": dn.get("best_strategy"),
            "capture_time": round(float(m.get("capture_time", 0.0)), 2) if m else None,
            "min_pair_dist": round(float(m.get("min_pair_dist", 0.0)), 2) if m else None,
            "min_target_dist": round(float(m.get("min_target_dist", 0.0)), 2) if m else None,
            "worst_min_dist": round(float(w.get("min_pair_dist", 0.0)), 2) if w else None,
            "sector_gap": round(float(m.get("sector_gap", 0.0)), 1) if m else None,
            "path_length": round(float(m.get("path_length", 0.0)), 1) if m else None,
            "relax_rounds": len(dn.get("relax_history") or []),
            "root_cause": (dn.get("attribution") or {}).get("root_cause") if isinstance(dn.get("attribution"), dict) else None,
            "solve_s": round(float((res.get("timings_ms") or {}).get("solve", 0.0)) / 1000.0, 2),
        })

    n = len(rows)
    n_pass = sum(1 for r in rows if r["passed"])
    n_cap = sum(1 for r in rows if r["captured"])
    n_col0 = sum(1 for r in rows if r["collision_free"])
    strats = dict(Counter(r["best_strategy"] for r in rows if r["best_strategy"]))
    return {
        "n": n,
        "bo_budget": bo_budget,
        "eval_seeds": list(eval_seeds),
        "pass_rate_pct": round(100.0 * n_pass / max(n, 1), 1),
        "captured_rate_pct": round(100.0 * n_cap / max(n, 1), 1),
        "collision_free_pct": round(100.0 * n_col0 / max(n, 1), 1),
        "avg_solve_s": round(sum(r["solve_s"] for r in rows) / max(n, 1), 2),
        "strategy_counts": strats,
        "rows": rows,
    }


# =============================================================================
# 自动表格化 Markdown 评测报告生成器（每次跑评测自动生成，直接打开就能看表）
# =============================================================================
_BUCKET_DESC = {
    "clear_std": ("常规口语需求", "clear", "clear"),
    "clear_prio": ("隐含多目标与优先级", "clear", "clear"),
    "clear_num_unit": ("显式数值与中文单位换算", "clear", "clear"),
    "cross_env_b2_b3": ("跨环境物理边界（标定锁死）", "clear", "infeasible"),
    "ambiguous": ("指代缺失与逻辑自相矛盾", "ambiguous", "ambiguous"),
    "unmeasurable_sensor": ("不可测物理传感器要求", "unmeasurable", "unmeasurable"),
    "unsupported_tactic": ("超纲异构/分时战术编排", "unmeasurable", "unmeasurable"),
}

_ARM_LABEL = {
    "rule_calib": "Arm 1: 纯规则+标定（零LLM）",
    "llm_direct": "Arm 2: 直出LLM（原版CLARA无标定）",
    "calib_decoupled": "Arm 3: 标定解耦（无Tier-1证伪）",
    "full_backbone": "Arm 4: 完整主干（解耦+Tier-1证伪）",
}

_STRESS_LABEL = {
    "clean_real_specs": ("真实解析忠实规约（FPR ↓）", "Theorem 1 应严格 0.0%"),
    "mut_direction_flip": ("静默缺陷：方向翻转 (U1)", "应尽量 100%"),
    "mut_omission": ("静默缺陷：遗漏约束 (U2)", "应尽量 100%"),
    "mut_priority_inversion": ("静默缺陷：优先级反转 (U3)", "应尽量 100%"),
    "mut_out_of_bounds": ("静默缺陷：越出标定包络 (U4)", "应尽量 100%"),
    "mut_slot_misbinding": ("静默缺陷：跨槽位数值错绑 (U7)", "依赖包络/单违约，余量交Binding Gate"),
    "mut_slot_misbinding_joint": ("静默缺陷：跨槽位错绑 (U7 + Binding Gate 联合)", "Tier-1 + §6.1门控联合应达 100%"),
    "ctrl_U8_scale_x2.5": ("理论不可见对照：目标缩放×2.5 (U8)", "Prop. 6 应严格 0.0%"),
    "ctrl_U9_redundant_slack": ("理论不可见对照：冗余松弛行 (U9)", "Prop. 7 应严格 0.0%"),
}


def render_markdown_report(out, cases):
    """将完整评测 JSON 渲染为可直接审阅的多表格 Markdown 报告。"""
    meta = out["meta"]
    four_arm = out["four_arm_eval"]
    stress = out["tier1_verifier_stress"]
    cl = out["closed_loop_panel"]
    by_id = {c["id"]: c for c in cases}

    lines = [
        "# E4 批量评测报告（自动表格汇总）",
        "",
        f"> **生成时间**：{meta.get('generated_at', '-')} ｜ **用例规模**：{meta['n_cases']} 条口语中文 × B2/B3 双环境 ｜ **总耗时**：{meta['wall_s']} s ｜ **闭环 BO 预算**：`budget={cl['bo_budget']}`，`seeds={cl['eval_seeds']}`",
        "",
        "---",
        "",
        "## 表 0｜E4 基准数据集分桶构成",
        "",
        "| 分桶 ID | 考查能力 | 条数 | B2 真值 | B3 真值 |",
        "| :--- | :--- | :---: | :---: | :---: |",
    ]
    bucket_counts = Counter(c["bucket"] for c in cases)
    for bkey, (bdesc, gb2, gb3) in _BUCKET_DESC.items():
        lines.append(f"| `{bkey}` | {bdesc} | {bucket_counts.get(bkey, 0)} | `{gb2}` | `{gb3}` |")
    lines.append(f"| **合计** | **7 大均衡维度** | **{len(cases)}** | — | — |")

    lines += [
        "",
        "---",
        "",
        "## 表 1｜60 条口语中文 × B2/B3 四臂消融对比总表",
        "",
        "| 环境 | 方案臂 | 4分类总准 | 误澄清/误拒 `FCR↓` | 跨环境边界 | 歧义召回 | 不可测传感器 | 超纲战术拒识 | Top-1 优先级 | 显式数值 | 场景识别 | 错例数 |",
        "| :---: | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fid in ("B2", "B3"):
        for arm in ("rule_calib", "llm_direct", "calib_decoupled", "full_backbone"):
            s = four_arm[fid][arm]
            label = f"**{_ARM_LABEL[arm]}**" if arm == "full_backbone" else _ARM_LABEL[arm]
            lines.append(
                f"| **{fid}** | {label} | {s['acc_pct']:.1f}% | {s['fcr_pct']:.1f}% | "
                f"{s['cross_env_pct']:.1f}% | {s['amb_rec_pct']:.1f}% | "
                f"{s['unm_sensor_pct']:.1f}% | {s['tactic_refusal_pct']:.1f}% | "
                f"{s['top_prio_pct']:.1f}% | {s['num_exact_pct']:.1f}% | "
                f"{s['scenario_pct']:.1f}% | {s['n_errors']} |"
            )

    lines += [
        "",
        "---",
        "",
        f"## 表 2｜真实 E4 解析规约上的 Tier-1 证伪电池压测（均值 **{stress['avg_battery_ms']} ms/spec**，零 API）",
        "",
        "| 测试项 | 触发 / 总数 | 触发率 | 理论预期与核验 |",
        "| :--- | :---: | :---: | :--- |",
    ]
    for key, (label, exp) in _STRESS_LABEL.items():
        if key not in stress:
            continue
        v = stress[key]
        lines.append(f"| {label} | {v['flagged']} / {v['n']} | **{v['rate_pct']:.1f}%** | {exp} |")

    lines += [
        "",
        "---",
        "",
        f"## 表 3｜{cl['n']} 例分层真实端到端闭环求解逐案明细表",
        "",
        f"- **总览**：捕获率 **{cl['captured_rate_pct']:.1f}%** ｜ 全约束达标率 **{cl['pass_rate_pct']:.1f}%** ｜ 零碰撞率 **{cl['collision_free_pct']:.1f}%** ｜ 均摊求解 **{cl['avg_solve_s']} s** ｜ 胜出策略分布 `{cl['strategy_counts']}`",
        "",
        "| 用例 | 环境/场景 | 判定 | 胜出策略 | 捕获时间 (s) | 最小间距 (m) | 最近距目标 (m) | 角间隙 (°) | 总航程 (m) | 零碰撞 | 放松轮 | 归因 | 耗时 (s) | 原始指令摘要 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for r in cl["rows"]:
        tag = "✅ PASS" if r["passed"] else "❌ FAIL"
        col_tag = "是" if r["collision_free"] else "否"
        txt = (by_id.get(r["id"], {}).get("text") or "")[:24]
        if len(by_id.get(r["id"], {}).get("text") or "") > 24:
            txt += "…"
        lines.append(
            f"| `{r['id']}` | {r['fidelity']}/{r['scenario']} | {tag} | `{r['best_strategy']}` | "
            f"{r['capture_time']} | {r['min_pair_dist']} | {r['min_target_dist']} | {r['sector_gap']} | {r['path_length']} | "
            f"{col_tag} | {r['relax_rounds']} | {r['root_cause'] or '—'} | {r['solve_s']} | {txt} |"
        )

    lines += [
        "",
        "---",
        "",
        "## 表 4｜各方案臂错例分布统计（按环境 × 分桶）",
        "",
        "| 环境 | 方案臂 | 总错例数 | 错例按分桶分布 | 代表性错例 ID |",
        "| :---: | :--- | :---: | :--- | :--- |",
    ]
    for fid in ("B2", "B3"):
        for arm in ("rule_calib", "llm_direct", "calib_decoupled", "full_backbone"):
            errs = four_arm[fid][arm]["errors"]
            if not errs:
                lines.append(f"| {fid} | {_ARM_LABEL[arm]} | 0 | 无错例 | — |")
                continue
            bc = Counter(e["bucket"] for e in errs)
            dist_str = "，".join(f"`{k}`×{v}" for k, v in bc.most_common())
            sample_ids = "、".join(f"`{e['id']}`({e['gold']}→{e['pred']})" for e in errs[:5])
            if len(errs) > 5:
                sample_ids += " 等"
            lines.append(f"| {fid} | {_ARM_LABEL[arm]} | {len(errs)} | {dist_str} | {sample_ids} |")

    lines.append("")
    return "\n".join(lines)


def main():
    cli = argparse.ArgumentParser(description="E4 60 条口语中文批量评测与表格报告生成")
    cli.add_argument("--budget", type=int, default=12, help="Part C 闭环面板 BO 预算（默认 12）")
    cli.add_argument("--report-out", default=None, help="可选额外保存一份 Markdown 报告到指定路径")
    args = cli.parse_args()

    t_start = time.perf_counter()
    cases = e4_dataset.get_e4_cases()
    cals = {
        "B2": grounding_gate.load_calib("B2", "ideal"),
        "B3": grounding_gate.load_calib("B3", "ideal"),
    }

    print("=" * 94)
    print(f"[E4 Batch Eval] 共 {len(cases)} 条口语中文用例 × B2/B3 四臂对照 + Tier-1 压测 + 12 例真实闭环")
    print("=" * 94)

    # 1. 并行执行 60 条上游主干解析（Arm 3 & Arm 4 共享）
    print("[1/4] 正在并行执行 60 条标定解耦语义解析（Arm 3 / Arm 4）...")
    def _parse_one(c):
        cl = LLMClient(temperature=0.0, use_cache=True)
        return c["id"], parser.parse_mission(c["text"], client=cl, scenario=None)

    parsed_cache = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for cid, p_res in pool.map(_parse_one, cases):
            parsed_cache[cid] = p_res

    # 2. 并行执行 120 条直出 LLM 基线（Arm 2: B2 + B3）
    print("[2/4] 正在并行执行 120 条直出 LLM 基线（Arm 2: 原版 CLARA 风格，无标定解耦）...")
    def _direct_one(pair):
        c, fid = pair
        cl = LLMClient(temperature=0.0, use_cache=True)
        return (c["id"], fid), _run_arm_llm_direct(c, fid, cl)

    direct_cache = {}
    tasks = [(c, fid) for fid in ("B2", "B3") for c in cases]
    with ThreadPoolExecutor(max_workers=6) as pool:
        for key, d_res in pool.map(_direct_one, tasks):
            direct_cache[key] = d_res

    # 3. 汇总四臂 × 双环境评测
    arm_summaries = {"B2": {}, "B3": {}}
    arm4_b2_rows = []
    for fid in ("B2", "B3"):
        cal = cals[fid]
        r_arm1, r_arm2, r_arm3, r_arm4 = [], [], [], []
        for c in cases:
            r_arm1.append(_run_arm_rule_calib(c, cal))
            r_arm2.append(direct_cache[(c["id"], fid)])
            a3, a4 = _run_arm_decoupled_and_full(c, fid, cal, parsed_cache)
            r_arm3.append(a3)
            r_arm4.append(a4)
        if fid == "B2":
            arm4_b2_rows = r_arm4
        arm_summaries[fid]["rule_calib"] = _summarize_arm(cases, r_arm1, fid)
        arm_summaries[fid]["llm_direct"] = _summarize_arm(cases, r_arm2, fid)
        arm_summaries[fid]["calib_decoupled"] = _summarize_arm(cases, r_arm3, fid)
        arm_summaries[fid]["full_backbone"] = _summarize_arm(cases, r_arm4, fid)

    # 4. Part B: Tier-1 证伪电池压测
    print("[3/4] 正在对真实解析出的 E4 规约执行 Tier-1 证伪电池压力测试...")
    verifier_stress = _run_verifier_stress_on_real_e4(cases, arm4_b2_rows, cals["B2"])

    # 5. Part C: 12 例真实端到端闭环求解面板
    print(f"[4/4] 正在运行 12 例分层真实闭环 BO 求解面板（6 B2 + 6 B3，budget={args.budget}，3 种子复核）...")
    closed_loop = _run_closed_loop_panel(cases, bo_budget=args.budget, eval_seeds=(0, 1, 2))

    wall_s = round(time.perf_counter() - t_start, 2)
    now_str = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = {
        "meta": {"n_cases": len(cases), "wall_s": wall_s, "generated_at": now_str},
        "four_arm_eval": arm_summaries,
        "tier1_verifier_stress": verifier_stress,
        "closed_loop_panel": closed_loop,
    }

    os.makedirs(config.OUTPUTS_DIR, exist_ok=True)
    out_path = os.path.join(config.OUTPUTS_DIR, "e4_batch_eval.json")
    with open(out_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=str)

    md_text = render_markdown_report(out, cases)
    md_path = os.path.join(config.OUTPUTS_DIR, "e4_batch_report.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md_text)
    if args.report_out:
        os.makedirs(os.path.dirname(os.path.abspath(args.report_out)), exist_ok=True)
        with open(args.report_out, "w", encoding="utf-8") as fh:
            fh.write(md_text)

    # ---------------- 打印结果总表 ----------------
    print("\n" + "=" * 94)
    print("Part A｜E4 60 条口语中文 × B2/B3 四臂消融对比")
    print("=" * 94)
    hdr = f"{'Env':<4} {'Arm':<17} {'4ClsAcc':>7} {'FCR↓':>6} {'XEnv':>6} {'Amb':>6} {'UnmS':>6} {'TacR':>6} {'Prio':>6} {'Num':>6} {'Scn':>6}"
    print(hdr)
    print("-" * 94)
    for fid in ("B2", "B3"):
        for arm in ("rule_calib", "llm_direct", "calib_decoupled", "full_backbone"):
            s = arm_summaries[fid][arm]
            print(
                f"{fid:<4} {arm:<17} {s['acc_pct']:>6.1f}% {s['fcr_pct']:>5.1f}% "
                f"{s['cross_env_pct']:>5.1f}% {s['amb_rec_pct']:>5.1f}% "
                f"{s['unm_sensor_pct']:>5.1f}% {s['tactic_refusal_pct']:>5.1f}% "
                f"{s['top_prio_pct']:>5.1f}% {s['num_exact_pct']:>5.1f}% {s['scenario_pct']:>5.1f}%"
            )

    print("\n" + "=" * 94)
    print(f"Part B｜真实 E4 解析规约上的 Tier-1 证伪电池压测（均值 {verifier_stress['avg_battery_ms']} ms/spec）")
    print("=" * 94)
    for k, v in verifier_stress.items():
        if k == "avg_battery_ms":
            continue
        print(f"  {k:<26s}: {v['flagged']:>2d}/{v['n']:<2d} ({v['rate_pct']:>5.1f}%)")

    print("\n" + "=" * 94)
    print(f"Part C｜12 例分层真实闭环求解面板（BO budget={closed_loop['bo_budget']}, seeds={closed_loop['eval_seeds']}）")
    print("=" * 94)
    print(
        f"  端到端达标率={closed_loop['pass_rate_pct']}% | 捕获率={closed_loop['captured_rate_pct']}% | "
        f"零碰撞率={closed_loop['collision_free_pct']}% | 均摊求解={closed_loop['avg_solve_s']}s | "
        f"胜出策略={closed_loop['strategy_counts']}"
    )
    for r in closed_loop["rows"]:
        tag = "PASS" if r["passed"] else "FAIL"
        print(
            f"    [{tag}] {r['id']:<8s} ({r['fidelity']}/{r['scenario']:<8s}) -> "
            f"strat={str(r['best_strategy']):<11s} t={r['capture_time']}s sep={r['min_pair_dist']}m "
            f"gap={r['sector_gap']}° path={r['path_length']}m ({r['solve_s']}s)"
        )

    print(f"\n完整 JSON   -> {out_path}")
    print(f"表格化报告  -> {md_path}（总耗时 {wall_s} s）")


if __name__ == "__main__":
    main()
