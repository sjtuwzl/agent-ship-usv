# -*- coding: utf-8 -*-
"""P1 进阶评测套件：
  1. Exp P1-A: 36 条未见分布盲测集（OOD Blind Test, B2 & B3）+ 4 组两轮澄清闭环验证
  2. Exp P1-B: Tier-1 证伪捕获 -> DeepSeek 1 轮定向自修复端到端恢复率（80 例注入缺陷）
  3. Exp P1-C: B2/B3 × ideal/pid_aw_lpf 闭环求解对照矩阵（12 例/配置 + 最差种子与零目标碰撞核验）
  4. Exp P1-D: 多轮增量规约精炼批量评测（12 组确定性 + 4 组真实 LLM 端到端）
  5. Exp P1-E: 中途动态重规划 9 场景批量评测

运行：
    python -m benchmarks.run_p1_experiments
输出：
    results/p1_benchmarks.json
    REPORT_P1_BENCHMARKS.md
"""

from __future__ import annotations

import copy
import datetime
import json
import os
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import config
from benchmarks import e4_dataset, e4_ood_dataset
from downstream import spec_eval, strategies
from llm_client import LLMClient
from upstream import (grounding_gate, mid_replan, parser, pipeline, refiner,
                      schema, verifier)


def _pct(a, b):
    return round(100.0 * a / b, 1) if b else 0.0


def _map_status(st):
    if st in ("verified_ready", "solved", "solve_failed"):
        return "clear"
    if st == "needs_clarification":
        return "ambiguous"
    if st == "unmeasurable":
        return "unmeasurable"
    if st == "infeasible":
        return "infeasible"
    return "verification_failed"


# =============================================================================
# Exp P1-A: 36 条 OOD 盲测集（B2 & B3）+ 4 组两轮澄清
# =============================================================================
def _run_ood_blind(cals):
    cases = e4_ood_dataset.get_ood_cases()

    def _eval_one(c):
        cl = LLMClient(temperature=0.0, use_cache=True)
        out = {}
        for fid in ("B2", "B3"):
            r = pipeline.run_mission(c["text"], fidelity=fid, client=cl, solve=False)
            out[fid] = {
                "pred": _map_status(r["status"]),
                "raw_status": r["status"],
                "scenario": r["scenario"],
                "reason": (r.get("parse") or {}).get("reason", ""),
                "repaired": bool((r.get("verification") or {}).get("repaired")),
                "escalated": bool((r.get("verification") or {}).get("escalated_to_tier2")),
            }
        # 两轮澄清对测试
        clarify_res = None
        if c.get("followup"):
            merged = f"{c['text']}\n【用户澄清】：以本补充说明为准——{c['followup']}"
            r2 = pipeline.run_mission(merged, fidelity="B2", client=cl, solve=False)
            clarify_res = {
                "turn1_pred": out["B2"]["pred"],
                "turn2_pred": _map_status(r2["status"]),
                "passed": (out["B2"]["pred"] == "ambiguous" and _map_status(r2["status"]) == c["gold_after_clarify"]),
            }
        return c["id"], out, clarify_res

    per_case = {}
    clarify_rows = []
    with ThreadPoolExecutor(max_workers=6) as pool:
        for cid, out, cl_res in pool.map(_eval_one, cases):
            per_case[cid] = out
            if cl_res is not None:
                clarify_rows.append({"id": cid, **cl_res})

    summary = {}
    for fid in ("B2", "B3"):
        gkey = "gold_b2" if fid == "B2" else "gold_b3"
        tot = ok = clear_tot = clear_fp = 0
        by_bucket = {}
        errors = []
        for c in cases:
            gold = c[gkey]
            pred = per_case[c["id"]][fid]["pred"]
            tot += 1
            b = by_bucket.setdefault(c["bucket"], {"n": 0, "ok": 0})
            b["n"] += 1
            if pred == gold:
                ok += 1
                b["ok"] += 1
            else:
                errors.append({
                    "id": c["id"], "bucket": c["bucket"], "gold": gold, "pred": pred,
                    "text": c["text"], "reason": per_case[c["id"]][fid]["reason"],
                })
            if gold == "clear":
                clear_tot += 1
                if pred != "clear":
                    clear_fp += 1
        summary[fid] = {
            "n": tot,
            "acc_pct": _pct(ok, tot),
            "fcr_pct": _pct(clear_fp, clear_tot),
            "by_bucket": {k: {"n": v["n"], "ok": v["ok"], "acc_pct": _pct(v["ok"], v["n"])}
                          for k, v in by_bucket.items()},
            "n_errors": len(errors),
            "errors": errors,
        }

    clarify_ok = sum(1 for r in clarify_rows if r["passed"])
    return {
        "n_cases": len(cases),
        "by_env": summary,
        "clarify_pairs": {
            "n": len(clarify_rows),
            "passed": clarify_ok,
            "rate_pct": _pct(clarify_ok, len(clarify_rows)),
            "rows": clarify_rows,
        },
    }


# =============================================================================
# Exp P1-B: Tier-1 证伪抓错 -> 1 轮 DeepSeek 定向自修复恢复率（80 例缺陷）
# =============================================================================
def _run_repair_recovery(cal_b2):
    cases = [c for c in e4_dataset.get_e4_cases()
             if c["bucket"] in ("clear_std", "clear_prio", "clear_num_unit")][:20]
    cl0 = LLMClient(temperature=0.0, use_cache=True)

    # 收集 20 条真实解析出的多约束 B2 规约
    seeds = []
    for c in cases:
        p = parser.parse_mission(c["text"], client=cl0)
        g = grounding_gate.ground_and_gate(p["semantic_spec"], cal_b2, p["scenario"])
        gs = g["grounded_spec"]
        thrs = dict(gs.get("thresholds") or {})
        if len(thrs) >= 2:
            seeds.append((c, p, g))

    fault_tasks = []
    for c, p, g in seeds:
        scn = p["scenario"]
        sem0 = copy.deepcopy(p["semantic_spec"])
        gs0 = copy.deepcopy(g["grounded_spec"])
        thrs0 = dict(gs0["thresholds"])
        prio0 = [m for m in (gs0.get("priority") or []) if m in thrs0]
        ass0 = schema.normalize_assertions({
            "expected_constraints": thrs0,
            "expected_priority": prio0,
            "unmeasurable_cues": [],
            "user_numbers": dict(thrs0),
        })
        keys = list(gs0["constraints"].keys())

        # Fault 1: direction_flip
        sem_f1 = copy.deepcopy(sem0)
        gs_f1 = copy.deepcopy(gs0)
        m0 = keys[0]
        old_d = gs_f1["constraints"][m0].get("dir", "<=")
        gs_f1["constraints"][m0]["dir"] = ">=" if str(old_d).startswith("<") else "<="
        fault_tasks.append(("direction_flip", c["id"], c["text"], scn, sem_f1, gs_f1, ass0))

        # Fault 2: omission —— 直接从规约中删除 victim，禁止调用 ground_by_rules
        # 把默认 capture_time / min_pair_dist 等兜底约束悄悄补回来。
        sem_f2 = copy.deepcopy(sem0)
        victim = keys[0]
        gs_f2 = copy.deepcopy(gs0)
        gs_f2["constraints"].pop(victim, None)
        gs_f2["thresholds"].pop(victim, None)
        gs_f2["priority"] = [x for x in gs_f2.get("priority", []) if x != victim]
        sem_f2["constraints"] = [x for x in sem_f2["constraints"] if x["metric"] != victim]
        sem_f2["priority"] = [x for x in sem_f2["priority"] if x != victim]
        sem_f2["user_numbers"].pop(victim, None)
        fault_tasks.append(("omission", c["id"], c["text"], scn, sem_f2, gs_f2, ass0))

        # Fault 3: priority_inversion
        if len(prio0) >= 2:
            sem_f3 = copy.deepcopy(sem0)
            gs_f3 = copy.deepcopy(gs0)
            gs_f3["priority"] = list(prio0)
            gs_f3["priority"][0], gs_f3["priority"][1] = gs_f3["priority"][1], gs_f3["priority"][0]
            sem_f3["priority"] = list(gs_f3["priority"])
            fault_tasks.append(("priority_inversion", c["id"], c["text"], scn, sem_f3, gs_f3, ass0))

        # Fault 4: out_of_calib_bounds
        q = cal_b2["by_scenario"][scn]["quantiles"]
        sem_f4 = copy.deepcopy(sem0)
        gs_f4 = copy.deepcopy(gs0)
        bad_ct = round(0.35 * float(q["capture_time"]["min"]), 1)
        gs_f4["constraints"]["capture_time"] = {"metric": "capture_time", "threshold": bad_ct, "dir": "<="}
        gs_f4["thresholds"]["capture_time"] = bad_ct
        sem_f4["user_numbers"]["capture_time"] = bad_ct
        # 断言仍以原始合法期望值评估恢复率，避免“把缺陷当真值”自证恢复。
        ass_f4 = copy.deepcopy(ass0)
        fault_tasks.append(("out_of_calib_bounds", c["id"], c["text"], scn, sem_f4, gs_f4, ass_f4))

    def _run_one_fault(item):
        ftype, cid, text, scn, sem_m, gs_m, ass_m = item
        # 1) 确认修复前 Tier-1 抓住了该缺陷
        pre = verifier.run_falsification_battery(gs_m, ass_m, cal_b2, scn)
        caught = bool(pre["flagged"])
        if not caught:
            return ftype, cid, False, False
        # 2) 运行 1 轮 DeepSeek 定向修复
        cl = LLMClient(temperature=0.0, use_cache=True)
        v_rep = verifier.verify_and_repair(
            text, sem_m, gs_m, ass_m, cal_b2, scn,
            fidelity="B2", client=cl, enable_llm_judge=False, max_repairs=1,
        )
        recovered = bool(v_rep["repaired"] and not v_rep["tier1_report"]["flagged"])
        return ftype, cid, caught, recovered

    stats = {}
    with ThreadPoolExecutor(max_workers=6) as pool:
        for ftype, _cid, caught, recovered in pool.map(_run_one_fault, fault_tasks):
            st = stats.setdefault(ftype, {"n": 0, "caught": 0, "recovered": 0})
            st["n"] += 1
            st["caught"] += int(caught)
            st["recovered"] += int(recovered)

    tot_n = sum(v["n"] for v in stats.values())
    tot_c = sum(v["caught"] for v in stats.values())
    tot_r = sum(v["recovered"] for v in stats.values())
    by_fault = {
        k: {
            "n": v["n"],
            "caught": v["caught"],
            "catch_pct": _pct(v["caught"], v["n"]),
            "recovered": v["recovered"],
            "recovery_pct": _pct(v["recovered"], v["caught"]),
        }
        for k, v in stats.items()
    }
    return {
        "n_seeds": len(seeds),
        "total_faults": tot_n,
        "total_caught": tot_c,
        "catch_pct": _pct(tot_c, tot_n),
        "total_recovered": tot_r,
        "recovery_pct": _pct(tot_r, tot_c),
        "by_fault": by_fault,
    }


# =============================================================================
# Exp P1-C: B2/B3 × ideal/pid_aw_lpf 闭环对照（budget=25 + search_failure 自动重试）
# =============================================================================
def _run_closed_loop_matrix():
    by_id = {c["id"]: c for c in e4_dataset.get_e4_cases()}
    # 每个 (fidelity, executor) 跑 12 条覆盖 straight / greedy / cross × std / prio / num
    selected = [
        "std_01", "std_02", "std_03", "std_04",
        "prio_01", "prio_02", "prio_04",
        "num_01", "num_02", "num_05", "num_07", "num_08",
    ]
    cl = LLMClient(temperature=0.0, use_cache=True)
    matrix = {}

    for fid in ("B2", "B3"):
        for exc in ("ideal", "pid_aw_lpf"):
            key = f"{fid}_{exc}"
            rows = []
            for cid in selected:
                c = by_id[cid]
                res = pipeline.run_mission(
                    c["text"], fidelity=fid, executor=exc, scenario=None,
                    client=cl, solve=True, bo_budget=25, eval_seeds=(0, 1, 2),
                    max_relax_rounds=1, default_no_collision=True,
                    strict_safety=False, retry_on_search_failure=True,
                )
                dn = res.get("downstream") or {}
                m = dn.get("metrics") or {}
                w = dn.get("worst_seed_metrics") or {}
                rows.append({
                    "id": cid,
                    "scenario": res.get("scenario"),
                    "status": res.get("status"),
                    "passed": bool(dn.get("passed")),
                    "captured": bool(m.get("captured")),
                    "collision_free": (float(w.get("collision_steps", 999)) <= 1e-6) if w else False,
                    "worst_seed_passed": bool(dn.get("worst_seed_passed")),
                    "min_target_dist": round(float(w.get("min_target_dist", m.get("min_target_dist", 0.0))), 2) if m else None,
                    "target_collision_free": (float(w.get("target_collision_steps", 999)) <= 1e-6) if w else False,
                    "best_strategy": dn.get("best_strategy"),
                    "capture_time": round(float(m.get("capture_time", 0.0)), 2) if m else None,
                    "min_pair_dist": round(float(m.get("min_pair_dist", 0.0)), 2) if m else None,
                    "worst_min_dist": round(float(w.get("min_pair_dist", 0.0)), 2) if w else None,
                    "sector_gap": round(float(m.get("sector_gap", 0.0)), 1) if m else None,
                    "root_cause": (dn.get("attribution") or {}).get("root_cause") if isinstance(dn.get("attribution"), dict) else None,
                    "solve_s": round(float((res.get("timings_ms") or {}).get("solve", 0.0)) / 1000.0, 2),
                })
            n = len(rows)
            dists = [r["min_target_dist"] for r in rows if r.get("min_target_dist") is not None]
            matrix[key] = {
                "fidelity": fid,
                "executor": exc,
                "n": n,
                "pass_rate_pct": _pct(sum(1 for r in rows if r["passed"]), n),
                "captured_rate_pct": _pct(sum(1 for r in rows if r["captured"]), n),
                "collision_free_pct": _pct(sum(1 for r in rows if r["collision_free"]), n),
                "worst_seed_pass_pct": _pct(sum(1 for r in rows if r["worst_seed_passed"]), n),
                "target_collision_free_pct": _pct(sum(1 for r in rows if r["target_collision_free"]), n),
                "min_target_dist_min": round(min(dists), 2) if dists else None,
                "avg_solve_s": round(sum(r["solve_s"] for r in rows) / max(n, 1), 2),
                "strategy_counts": dict(Counter(r["best_strategy"] for r in rows if r["best_strategy"])),
                "rows": rows,
            }
            print(
                f"  [{key:<13s}] pass={matrix[key]['pass_rate_pct']:>5.1f}% | "
                f"cap={matrix[key]['captured_rate_pct']:>5.1f}% | "
                f"col0={matrix[key]['collision_free_pct']:>5.1f}% | "
                f"worst={matrix[key]['worst_seed_pass_pct']:>5.1f}% | "
                f"tg0={matrix[key]['target_collision_free_pct']:>5.1f}% | "
                f"avg={matrix[key]['avg_solve_s']}s"
            )
    return matrix


# =============================================================================
# Exp P1-D: 多轮增量规约精炼 12 场景批量评测（8 组确定性 + 4 组真实 LLM 端到端）
# =============================================================================
def _run_refiner_batch(cals):
    cal_b2 = cals["B2"]

    def _q(scn, metric, key, fallback):
        block = (cal_b2.get("by_scenario") or {}).get(scn) or {}
        entry = (block.get("quantiles") or {}).get(metric) or {}
        try:
            return round(float(entry.get(key)), 2)
        except (TypeError, ValueError):
            return float(fallback)

    def _base_state(scn):
        thresholds = {
            "capture_time": _q(scn, "capture_time", "p90", 90.0),
            "sector_gap": _q(scn, "sector_gap", "p50", 180.0),
            "path_length": _q(scn, "path_length", "p50", 500.0),
            "min_pair_dist": _q(scn, "min_pair_dist", "p10", 6.0),
        }
        sem = schema.normalize_semantic_spec({
            "constraints": [
                {"metric": m, "level": "medium", "threshold": v}
                for m, v in thresholds.items()
            ],
            "priority": ["min_pair_dist", "capture_time",
                         "sector_gap", "path_length"],
            "user_numbers": dict(thresholds),
            "hard_no_collision": True,
        })
        g = grounding_gate.ground_and_gate(sem, cal_b2, scn)
        if not g.get("feasible"):
            # 离线基准的确定性兜底：直接取标定物理极值，保证上一版 SpecState 初始可行。
            loose = {
                "capture_time": _q(scn, "capture_time", "max", 180.0),
                "sector_gap": _q(scn, "sector_gap", "max", 360.0),
                "path_length": _q(scn, "path_length", "max", 1200.0),
                "min_pair_dist": _q(scn, "min_pair_dist", "min", 0.0),
            }
            sem = schema.normalize_semantic_spec({
                "constraints": [
                    {"metric": m, "level": "medium", "threshold": v}
                    for m, v in loose.items()
                ],
                "priority": ["min_pair_dist", "capture_time",
                             "sector_gap", "path_length"],
                "user_numbers": dict(loose),
                "hard_no_collision": True,
            })
            g = grounding_gate.ground_and_gate(sem, cal_b2, scn)
        ass = schema.normalize_assertions({
            "expected_constraints": dict(g.get("thresholds") or {}),
            "expected_priority": list(sem.get("priority") or []),
            "user_numbers": dict(sem.get("user_numbers") or {}),
            "unmeasurable_cues": [],
        })
        state = schema.make_spec_state(
            "离线确定性多轮精炼基准任务：多艇协同围捕并保持安全间距。",
            scn, "B2", "ideal", sem, g.get("grounded_spec") or {}, ass,
            revision=1,
        )
        return state

    rows = []

    def _record(category, name, passed, regression_ok=True, ms=0.0, detail=""):
        rows.append({
            "category": category,
            "name": name,
            "passed": bool(passed),
            "regression_ok": bool(regression_ok),
            "ms": round(float(ms), 2),
            "detail": detail,
        })

    def _apply_and_check(base, scn, target_metric, target_value, category, name):
        started = time.perf_counter()
        delta = {
            "action": "patch",
            "add_or_update": [{"metric": target_metric, "threshold": target_value}],
            "remove": [],
            "priority": None,
        }
        old_nums = dict((base.get("semantic_spec") or {}).get("user_numbers") or {})
        old_thrs = dict((base.get("grounded_spec") or {}).get("thresholds") or {})
        try:
            new_sem, untouched, diff = refiner.apply_spec_delta(base, delta, name)
        except Exception as exc:
            _record(category, name, False,
                    ms=(time.perf_counter() - started) * 1000.0,
                    detail="apply_spec_delta 失败：{}".format(exc))
            return
        g2 = grounding_gate.ground_and_gate(new_sem, cal_b2, scn)
        new_gs = g2.get("grounded_spec") or {}
        new_nums = dict(new_sem.get("user_numbers") or {})
        new_thrs = dict(new_gs.get("thresholds") or {})
        updated = (target_metric in new_nums and
                   abs(float(new_nums[target_metric]) - float(target_value)) <= 1e-6)
        regressions = []
        for m, v in old_nums.items():
            if m == target_metric:
                continue
            try:
                if abs(float(new_nums.get(m, 1e18)) - float(v)) > 1e-6:
                    regressions.append(m)
            except (TypeError, ValueError):
                regressions.append(m)
        untouched_ok = all(m in untouched for m in old_nums if m != target_metric)
        ass2 = schema.normalize_assertions({
            "expected_constraints": dict(new_thrs),
            "expected_priority": list(new_sem.get("priority") or []),
            "user_numbers": dict(new_nums),
            "unmeasurable_cues": [],
        })
        tier1 = verifier.run_falsification_battery(new_gs, ass2, cal_b2, scn)
        passed = bool(g2.get("feasible") and updated and not regressions
                      and untouched_ok and not tier1.get("flagged"))
        _record(category, name, passed, regression_ok=not regressions,
                ms=(time.perf_counter() - started) * 1000.0,
                detail="diff={}｜阈值 {}->{}｜未触及={}".format(
                    diff, old_thrs.get(target_metric),
                    new_thrs.get(target_metric), untouched))

    # ---------- A. 可行收紧/放宽单指标（4 组） ----------
    scn_a = "straight"
    base_a = _base_state(scn_a)
    q = lambda metric, key, fallback=0.0: _q(scn_a, metric, key, fallback)
    _apply_and_check(base_a, scn_a, "capture_time",
                     q("capture_time", "p75", 75.0), "A_feasible_edit",
                     "A1 收紧捕获时间至 P75")
    _apply_and_check(base_a, scn_a, "min_pair_dist",
                     q("min_pair_dist", "p25", 8.0), "A_feasible_edit",
                     "A2 收紧最小安全间距至 P25")
    base_a_thrs = dict((base_a.get("grounded_spec") or {}).get("thresholds") or {})
    _apply_and_check(base_a, scn_a, "sector_gap",
                     round(max(float(base_a_thrs.get("sector_gap", 180.0)) * 1.15,
                               q("sector_gap", "p90", 260.0)), 2),
                     "A_feasible_edit",
                     "A3 放宽包围角间隙")
    _apply_and_check(base_a, scn_a, "path_length",
                     round(max(float(base_a_thrs.get("path_length", 500.0)) * 1.15,
                               q("path_length", "p90", 800.0)), 2),
                     "A_feasible_edit",
                     "A4 放宽总航程")

    # ---------- B. 优先级动态重排（2 组） ----------
    for idx, scn_b in enumerate(("greedy", "cross"), 1):
        started = time.perf_counter()
        base = _base_state(scn_b)
        new_prio = ["path_length", "sector_gap", "capture_time", "min_pair_dist"]
        delta = {"action": "patch", "add_or_update": [],
                 "remove": [], "priority": new_prio}
        try:
            new_sem, _untouched, diff = refiner.apply_spec_delta(
                base, delta, "重新调整优先级")
            g2 = grounding_gate.ground_and_gate(new_sem, cal_b2, scn_b)
            new_gs = g2.get("grounded_spec") or {}
            old_thrs = dict((base.get("grounded_spec") or {}).get("thresholds") or {})
            new_thrs = dict(new_gs.get("thresholds") or {})
            prio_ok = list(new_sem.get("priority") or [])[:len(new_prio)] == new_prio
            thrs_ok = all(
                abs(float(new_thrs.get(m, 1e18)) - float(v)) <= 1e-6
                for m, v in old_thrs.items())
            ass2 = schema.normalize_assertions({
                "expected_constraints": dict(new_thrs),
                "expected_priority": list(new_sem.get("priority") or []),
                "user_numbers": dict(new_sem.get("user_numbers") or {}),
            })
            tier1 = verifier.run_falsification_battery(new_gs, ass2, cal_b2, scn_b)
            passed = bool(g2.get("feasible") and prio_ok and thrs_ok
                          and not tier1.get("flagged"))
            _record("B_priority_reorder", "B{} 优先级重排（{}）".format(idx, scn_b),
                    passed, ms=(time.perf_counter() - started) * 1000.0,
                    detail="diff={}｜priority={}".format(diff, new_prio))
        except Exception as exc:
            _record("B_priority_reorder", "B{} 优先级重排（{}）".format(idx, scn_b),
                    False, ms=(time.perf_counter() - started) * 1000.0,
                    detail="异常：{}".format(exc))

    # ---------- C. 不可行增量拦截与状态保持（3 组） ----------
    c_cases = [
        ("C1 收紧捕获时间至 <=10s", "straight", {"capture_time": 10.0}),
        ("C2 B3 超界安全间距", "cross",
         {"min_pair_dist": _q("cross", "min_pair_dist", "max", 60.0) * 3.0 + 50.0}),
        ("C3 包围角间隙低于物理下界", "greedy",
         {"sector_gap": max(0.0, _q("greedy", "sector_gap", "min", 20.0) * 0.5)}),
    ]
    for name, scn_c, update in c_cases:
        started = time.perf_counter()
        base = _base_state(scn_c)
        old_thrs = copy.deepcopy((base.get("grounded_spec") or {}).get("thresholds") or {})
        old_rev = int(base.get("revision", 1))
        delta = {"action": "patch",
                 "add_or_update": [{"metric": m, "threshold": v}
                                   for m, v in update.items()],
                 "remove": [], "priority": None}
        try:
            new_sem, _untouched, diff = refiner.apply_spec_delta(base, delta, name)
            g2 = grounding_gate.ground_and_gate(new_sem, cal_b2, scn_c)
            state_kept = (int(base.get("revision", 1)) == old_rev and
                          dict((base.get("grounded_spec") or {}).get("thresholds") or {}) == old_thrs)
            passed = bool((not g2.get("feasible")) and state_kept)
            _record("C_infeasible_guard", name, passed,
                    ms=(time.perf_counter() - started) * 1000.0,
                    detail="gate={}｜gap={}｜旧状态完好={}".format(
                        g2.get("status"), (g2.get("gap_summary") or "")[:48], state_kept))
        except Exception as exc:
            _record("C_infeasible_guard", name, False,
                    ms=(time.perf_counter() - started) * 1000.0,
                    detail="异常：{}".format(exc))

    # ---------- D. 不可测增量拒识 + 一键回滚（3 组） ----------
    started = time.perf_counter()
    base_d = _base_state("straight")
    delta_noise = {"action": "patch",
                   "add_or_update": [{"metric": "noise_db", "threshold": 65.0,
                                      "raw_text": "机舱噪声不超过 65 分贝"}],
                   "remove": [], "priority": None}
    try:
        new_sem, _untouched, _diff = refiner.apply_spec_delta(
            base_d, delta_noise, "把噪声控制在 65 分贝以下")
        metrics = [c.get("metric") for c in (new_sem.get("constraints") or [])]
        cues = [str(u.get("raw_text", "")) for u in (new_sem.get("unmeasurable") or [])
                if isinstance(u, dict)]
        rejected = ("noise_db" not in metrics and
                    any("分贝" in c or "noise" in c.lower() for c in cues))
        _record("D_unmeasurable_rollback", "D1 噪声分贝增量拒识", rejected,
                ms=(time.perf_counter() - started) * 1000.0,
                detail="unmeasurable={}".format(cues))
    except Exception as exc:
        _record("D_unmeasurable_rollback", "D1 噪声分贝增量拒识", False,
                ms=(time.perf_counter() - started) * 1000.0,
                detail="异常：{}".format(exc))

    started = time.perf_counter()
    try:
        v1 = _base_state("straight")
        v2_sem, _u, _d = refiner.apply_spec_delta(
            v1, {"action": "patch", "add_or_update": [
                {"metric": "sector_gap", "threshold": _q("straight", "sector_gap", "p90", 260.0)}],
                "remove": [], "priority": None}, "放宽角间隙")
        v2_gs = grounding_gate.ground_and_gate(v2_sem, cal_b2, "straight")["grounded_spec"]
        v2 = schema.make_spec_state("v2", "straight", "B2", "ideal", v2_sem, v2_gs,
                                    v1["assertions"], revision=2,
                                    history=[copy.deepcopy({k: v for k, v in v1.items() if k != "history"})])
        rolled = refiner.rollback_spec_state(v2)
        v1_thrs = dict((v1.get("grounded_spec") or {}).get("thresholds") or {})
        rolled_thrs = dict((rolled.get("grounded_spec") or {}).get("thresholds") or {})
        ok = (int(rolled.get("revision", -1)) == 1 and
              all(abs(float(rolled_thrs.get(m, 1e18)) - float(v)) <= 1e-6
                  for m, v in v1_thrs.items()))
        _record("D_unmeasurable_rollback", "D2 一键回滚恢复 revision 与旧阈值", ok,
                ms=(time.perf_counter() - started) * 1000.0,
                detail="rev {} -> {}".format(v2.get("revision"), rolled.get("revision")))
    except Exception as exc:
        _record("D_unmeasurable_rollback", "D2 一键回滚恢复 revision 与旧阈值", False,
                ms=(time.perf_counter() - started) * 1000.0,
                detail="异常：{}".format(exc))

    started = time.perf_counter()
    try:
        v1 = _base_state("greedy")
        v1_snap = copy.deepcopy({k: v for k, v in v1.items() if k != "history"})
        v2_sem, _u, _d = refiner.apply_spec_delta(
            v1, {"action": "patch", "add_or_update": [
                {"metric": "path_length", "threshold": _q("greedy", "path_length", "p90", 800.0)}],
                "remove": [], "priority": None}, "放宽航程")
        v2_gs = grounding_gate.ground_and_gate(v2_sem, cal_b2, "greedy")["grounded_spec"]
        v2 = schema.make_spec_state("v2", "greedy", "B2", "ideal", v2_sem, v2_gs,
                                    v1["assertions"], revision=2,
                                    history=[v1_snap])
        v3_sem, _u, _d = refiner.apply_spec_delta(
            v2, {"action": "patch", "add_or_update": [
                {"metric": "capture_time", "threshold": _q("greedy", "capture_time", "p50", 60.0)}],
                "remove": [], "priority": None}, "收紧捕获时间")
        v3_gs = grounding_gate.ground_and_gate(v3_sem, cal_b2, "greedy")["grounded_spec"]
        v3 = schema.make_spec_state("v3", "greedy", "B2", "ideal", v3_sem, v3_gs,
                                    v1["assertions"], revision=3,
                                    history=[v1_snap, copy.deepcopy({k: v for k, v in v2.items() if k != "history"})])
        rolled = refiner.rollback_spec_state(v3, target_revision=1)
        v1_thrs = dict((v1.get("grounded_spec") or {}).get("thresholds") or {})
        rolled_thrs = dict((rolled.get("grounded_spec") or {}).get("thresholds") or {})
        ok = (int(rolled.get("revision", -1)) == 1 and
              all(abs(float(rolled_thrs.get(m, 1e18)) - float(v)) <= 1e-6
                  for m, v in v1_thrs.items()))
        _record("D_unmeasurable_rollback", "D3 指定 revision 精确回滚", ok,
                ms=(time.perf_counter() - started) * 1000.0,
                detail="rev {} -> {}".format(v3.get("revision"), rolled.get("revision")))
    except Exception as exc:
        _record("D_unmeasurable_rollback", "D3 指定 revision 精确回滚", False,
                ms=(time.perf_counter() - started) * 1000.0,
                detail="异常：{}".format(exc))

    # ---------- 4 组真实 LLM 端到端增量中文指令（solve=False，仅规约升级与门控） ----------
    llm_followups = [
        ("E1 收紧捕获时间", "把捕获时间收紧到 45 秒以内"),
        ("E2 安全优先重排", "优先保证安全间距，其次再考虑捕获速度"),
        ("E3 取消能耗约束", "不再限制总航程了，能耗不重要"),
        ("E4 放宽角间隙", "把包围角间隙放宽到 120 度以内"),
    ]
    cl = LLMClient(temperature=0.0, use_cache=True)
    for name, followup in llm_followups:
        started = time.perf_counter()
        try:
            base = _base_state("straight")
            res = refiner.refine_mission(
                base, followup, client=cl, solve=False,
                bo_budget=10, eval_seeds=(0,), max_relax_rounds=1)
            ver = res.get("verification") or {}
            new_rev = int((res.get("spec_state") or {}).get("revision", 1))
            passed = (res.get("status") in ("verified_ready", "solved") and
                      bool(ver.get("passed_tier1")) and new_rev > int(base.get("revision", 1)))
            _record("E_llm_e2e", name, passed,
                    ms=(time.perf_counter() - started) * 1000.0,
                    detail="status={}｜diff={}".format(
                        res.get("status"), res.get("diff_summary", "")))
        except Exception as exc:
            _record("E_llm_e2e", name, False,
                    ms=(time.perf_counter() - started) * 1000.0,
                    detail="LLM 端到端异常：{}".format(exc))

    n = len(rows)
    n_pass = sum(1 for r in rows if r["passed"])
    n_det = sum(1 for r in rows if r["category"] != "E_llm_e2e")
    a_rows = [r for r in rows if r["category"] == "A_feasible_edit"]
    reg_ok = sum(1 for r in a_rows if r["regression_ok"])
    by_category = {}
    for r in rows:
        item = by_category.setdefault(
            r["category"], {"n": 0, "passed": 0, "pass_rate_pct": 0.0})
        item["n"] += 1
        item["passed"] += int(r["passed"])
    for item in by_category.values():
        item["pass_rate_pct"] = _pct(item["passed"], item["n"])
    return {
        "n_total": n,
        "n_passed": n_pass,
        "pass_rate_pct": _pct(n_pass, n),
        "n_deterministic": n_det,
        "n_llm_e2e": n - n_det,
        "regression_zero_break_pct": _pct(reg_ok, len(a_rows)),
        "avg_ms": round(sum(r["ms"] for r in rows) / max(n, 1), 2),
        "by_category": by_category,
        "rows": rows,
    }


# =============================================================================
# Exp P1-E: 中途动态重规划 9 场景批量评测（straight/greedy/cross × seed 0/1/2）
# =============================================================================
def _run_mid_replan_batch():
    cal_b2 = grounding_gate.load_calib("B2", "ideal")

    def _q(scn, metric, key, fallback):
        block = (cal_b2.get("by_scenario") or {}).get(scn) or {}
        entry = (block.get("quantiles") or {}).get(metric) or {}
        try:
            return round(float(entry.get(key)), 2)
        except (TypeError, ValueError):
            return float(fallback)

    def _grounded_spec(scn):
        thresholds = {
            "capture_time": _q(scn, "capture_time", "p90", 120.0),
            "min_pair_dist": _q(scn, "min_pair_dist", "p10", 5.0),
            "sector_gap": _q(scn, "sector_gap", "p90", 260.0),
            "path_length": _q(scn, "path_length", "p90", 900.0),
        }
        return spec_eval.make_grounded_spec(
            thresholds,
            priority=["min_pair_dist", "capture_time", "sector_gap", "path_length"])

    rows = []
    base_strategy = "apf"
    strat = strategies.get_strategy(base_strategy)
    base_params = strat.default()

    for scn in ("straight", "greedy", "cross"):
        gs = _grounded_spec(scn)
        for sd in (0, 1, 2):
            started = time.perf_counter()
            try:
                # 当前 upstream.mid_replan 未提供 run_mid_replan_demo；沿用其内部
                # rollout_segment + _online_replan_from_state 的纯本地快速路径，
                # 避免依赖在线 LLM。n_samples_per_strat=4 兼顾覆盖与批量耗时。
                _m1, _f1, snap = mid_replan.rollout_segment(
                    scn, sd, base_params, strategy=base_strategy,
                    fidelity="B2", t_end=16.0, init_state=None,
                    record_frames=False)
                best = mid_replan._online_replan_from_state(
                    scn, sd, snap, gs, fidelity="B2", n_samples_per_strat=4)
                m_replan, _f2, _ = mid_replan.rollout_segment(
                    scn, sd, best["params"], strategy=best["strategy"],
                    fidelity="B2", t_end=config.T_SIM, init_state=snap,
                    record_frames=False)
                m_base, _f3, _ = mid_replan.rollout_segment(
                    scn, sd, base_params, strategy=base_strategy,
                    fidelity="B2", t_end=config.T_SIM, init_state=snap,
                    record_frames=False)
                pair_replan = float(m_replan.get("min_pair_dist", 0.0))
                pair_base = float(m_base.get("min_pair_dist", 0.0))
                rows.append({
                    "scenario": scn,
                    "seed": sd,
                    "initial_strategy": base_strategy,
                    "replan_strategy": best["strategy"],
                    "replan_ms": float(best.get("replan_ms", 0.0)),
                    "seg2_min_pair_dist": round(pair_replan, 2),
                    "baseline_min_pair_dist": round(pair_base, 2),
                    "min_pair_dist_gain_m": round(pair_replan - pair_base, 2),
                    "captured": bool(m_replan.get("captured")),
                    "min_target_dist": round(float(m_replan.get("min_target_dist", 0.0)), 2),
                    "target_collision_steps": int(m_replan.get("target_collision_steps", 0)),
                    "replan_passed_new_spec": bool(best.get("passed")),
                    "wall_ms": round((time.perf_counter() - started) * 1000.0, 1),
                })
            except Exception as exc:
                rows.append({
                    "scenario": scn,
                    "seed": sd,
                    "initial_strategy": base_strategy,
                    "replan_strategy": None,
                    "replan_ms": 0.0,
                    "seg2_min_pair_dist": 0.0,
                    "baseline_min_pair_dist": 0.0,
                    "min_pair_dist_gain_m": 0.0,
                    "captured": False,
                    "min_target_dist": 0.0,
                    "target_collision_steps": 0,
                    "replan_passed_new_spec": False,
                    "wall_ms": round((time.perf_counter() - started) * 1000.0, 1),
                    "error": str(exc),
                })

    n = len(rows)
    gains = [r["min_pair_dist_gain_m"] for r in rows]
    dts = [r["min_target_dist"] for r in rows]
    return {
        "n": n,
        "avg_replan_ms": round(sum(r["replan_ms"] for r in rows) / max(n, 1), 1),
        "avg_min_pair_dist_gain_m": round(sum(gains) / max(n, 1), 2),
        "capture_rate_pct": _pct(sum(1 for r in rows if r["captured"]), n),
        "target_collision_free_pct": _pct(
            sum(1 for r in rows if float(r["target_collision_steps"]) <= 1e-6), n),
        "min_target_dist_min": round(min(dts), 2) if dts else None,
        "rows": rows,
    }


def _render_report(out):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ood = out["ood_blind"]
    rep = out["repair_recovery"]
    clm = out["closed_loop_matrix"]

    lines = [
        "# P1 进阶实验报告：OOD 盲测 + 自修复恢复率 + 闭环矩阵 + 多轮精炼 + 中途重规划",
        "",
        f"> **生成时间**：{now} ｜ **总耗时**：{out['meta']['wall_s']} s ｜ **原则**：OOD 36 条盲测集零提示词调优，如实记录全部错例。",
        "",
        "---",
        "",
        "## 一、Exp P1-A｜36 条未见分布盲测集（OOD Blind Test）与两轮澄清验证",
        "",
        "| 环境 | 总体准确率 | 误拒/误澄清率 `FCR↓` | 口语/错别字 (8) | 混合不可测 (8) | 双重否定/单位 (6) | 跨环境边界 (6) | 隐蔽歧义 (4) | 澄清首轮 (4) | 错例数 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for fid in ("B2", "B3"):
        s = ood["by_env"][fid]
        bb = s["by_bucket"]
        lines.append(
            f"| **{fid}** | **{s['acc_pct']}%** | **{s['fcr_pct']}%** | "
            f"{bb['ood_colloquial_typo']['acc_pct']}% | {bb['ood_mixed_unm']['acc_pct']}% | "
            f"{bb['ood_double_neg_unit']['acc_pct']}% | {bb['ood_cross_env']['acc_pct']}% | "
            f"{bb['ood_ambiguous_subtle']['acc_pct']}% | {bb['ood_clarify_pairs']['acc_pct']}% | {s['n_errors']} |"
        )
    cp = ood["clarify_pairs"]
    lines += [
        "",
        f"- **两轮澄清闭环成功率**：**{cp['passed']}/{cp['n']}（{cp['rate_pct']}%）**（首轮准确拦为 `ambiguous`，补充后准确转为 `clear` 并通过门控与 Tier-1 证伪）。",
        "",
    ]
    all_errs = [(fid, e) for fid in ("B2", "B3") for e in ood["by_env"][fid]["errors"]]
    if all_errs:
        lines.append("### OOD 盲测错例实录（客观记录）")
        lines.append("")
        lines.append("| 环境 | ID | 分桶 | 真值 | 预测 | 原文摘要 | 原因 |")
        lines.append("| :---: | :--- | :--- | :---: | :---: | :--- | :--- |")
        for fid, e in all_errs:
            lines.append(f"| {fid} | `{e['id']}` | `{e['bucket']}` | `{e['gold']}` | `{e['pred']}` | {e['text'][:28]}… | {e['reason'][:36]} |")
        lines.append("")

    lines += [
        "---",
        "",
        "## 二、Exp P1-B｜Tier-1 证伪抓错 → 1 轮 DeepSeek 定向自修复恢复率",
        "",
        f"- **总计**：在 {rep['n_seeds']} 条真实解析规约上注入 **{rep['total_faults']} 例静默缺陷**，Tier-1 捕出 **{rep['total_caught']}/{rep['total_faults']}（{rep['catch_pct']}%）**，经 1 轮定向自修复后成功恢复至 0 违约 **{rep['total_recovered']}/{rep['total_caught']}（{rep['recovery_pct']}%）**。",
        "",
        "| 注入缺陷类型 | 总数 | Tier-1 捕出 | 捕出率 | 1 轮自修复恢复 | 恢复率 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: |",
    ]
    for k, v in rep["by_fault"].items():
        lines.append(f"| `{k}` | {v['n']} | {v['caught']} | {v['catch_pct']}% | {v['recovered']} | **{v['recovery_pct']}%** |")

    lines += [
        "",
        "---",
        "",
        "## 三、Exp P1-C｜`B2/B3 × ideal/pid_aw_lpf` 闭环对照（`budget=25` + `search_failure` 自动重试 + 默认防撞底线）",
        "",
        "> 每格配置固定 12 例（覆盖 `straight`/`greedy`/`cross` × `std`/`prio`/`num`），并额外核验最差种子达标率、零目标碰撞率与全组最近距目标距离。",
        "",
        "| 配置（保真度 / 执行器） | 用例数 | 全约束达标率 | 捕获率 | 全种子零碰撞率 | 最差种子达标率 | 零目标碰撞率 | 全组最近距目标 (m) | 均摊求解耗时 | 胜出策略分布 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for key in ("B2_ideal", "B2_pid_aw_lpf", "B3_ideal", "B3_pid_aw_lpf"):
        m = clm[key]
        lines.append(
            f"| **{m['fidelity']} / `{m['executor']}`** | {m['n']} | **{m['pass_rate_pct']}%** | "
            f"{m['captured_rate_pct']}% | **{m['collision_free_pct']}%** | "
            f"**{m['worst_seed_pass_pct']}%** | **{m['target_collision_free_pct']}%** | "
            f"**{m['min_target_dist_min']}** | {m['avg_solve_s']} s | `{m['strategy_counts']}` |"
        )
    lines += [
        "",
        "### P1-C 逐案明细",
        "",
        "| 配置 | 用例 | 场景 | 判定 | 最差种子达标 | 捕获 | 艇间零碰撞 | 零目标碰撞 | 最小间距 (m) | 最差种子间距 (m) | 最近距目标 (m) | 捕获时间 (s) | 耗时 (s) |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for key in ("B2_ideal", "B2_pid_aw_lpf", "B3_ideal", "B3_pid_aw_lpf"):
        for r in clm[key]["rows"]:
            lines.append(
                f"| `{key}` | `{r['id']}` | {r['scenario']} | "
                f"{'✅' if r['passed'] else '❌'} | {'是' if r['worst_seed_passed'] else '否'} | "
                f"{'是' if r['captured'] else '否'} | {'是' if r['collision_free'] else '否'} | "
                f"{'是' if r['target_collision_free'] else '否'} | {r['min_pair_dist']} | "
                f"{r['worst_min_dist']} | {r['min_target_dist']} | {r['capture_time']} | {r['solve_s']} |"
            )

    ref = out.get("refiner_batch") or {}
    lines += [
        "",
        "---",
        "",
        "## 四、Exp P1-D｜多轮增量规约精炼批量评测（12 组确定性 + 4 组真实 LLM 端到端）",
        "",
        f"- **总览**：共 **{ref.get('n_total', 0)} 组**（确定性 {ref.get('n_deterministic', 0)} 组 + LLM 端到端 {ref.get('n_llm_e2e', 0)} 组），"
        f"通过 **{ref.get('n_passed', 0)}** 组，通过率 **{ref.get('pass_rate_pct', 0)}%**；"
        f"未修改约束零回归率 **{ref.get('regression_zero_break_pct', 0)}%**；平均耗时 **{ref.get('avg_ms', 0)} ms**。",
        "",
        "| 操作类别 | 用例数 | 通过 | 通过率 |",
        "| :--- | :---: | :---: | :---: |",
    ]
    for cat, v in (ref.get("by_category") or {}).items():
        lines.append(f"| `{cat}` | {v['n']} | {v['passed']} | **{v['pass_rate_pct']}%** |")
    lines += [
        "",
        "### P1-D 逐组明细",
        "",
        "| 类别 | 用例 | 判定 | 未修改约束无回归 | 耗时 (ms) | 说明 |",
        "| :--- | :--- | :---: | :---: | :---: | :--- |",
    ]
    for r in ref.get("rows") or []:
        lines.append(
            f"| `{r['category']}` | {r['name']} | {'✅ PASS' if r['passed'] else '❌ FAIL'} | "
            f"{'是' if r['regression_ok'] else '否'} | {r['ms']} | {str(r.get('detail', ''))[:90]} |"
        )

    mid = out.get("mid_replan_batch") or {}
    lines += [
        "",
        "---",
        "",
        "## 五、Exp P1-E｜中途动态重规划 9 场景批量评测（`straight/greedy/cross` × seed 0/1/2）",
        "",
        f"- **总览**：9 组平均在线重规划耗时 **{mid.get('avg_replan_ms', 0)} ms**；后半程 `min_pair_dist` 平均提升 "
        f"**{mid.get('avg_min_pair_dist_gain_m', 0)} m**（对比不重规划反事实基线）；重规划后捕获率 "
        f"**{mid.get('capture_rate_pct', 0)}%**；零目标碰撞率 **{mid.get('target_collision_free_pct', 0)}%**；"
        f"最小距目标距离 **{mid.get('min_target_dist_min')} m**。",
        "",
        "| 场景 | seed | 初始策略 | 重规划策略 | 在线耗时 (ms) | 后半程间距 (m) | 反事实间距 (m) | 提升 (m) | 捕获 | 零目标碰撞 | 最近距目标 (m) | 新规约可达 |",
        "| :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in mid.get("rows") or []:
        lines.append(
            f"| {r['scenario']} | {r['seed']} | `{r['initial_strategy']}` | `{r['replan_strategy']}` | "
            f"{r['replan_ms']} | {r['seg2_min_pair_dist']} | {r['baseline_min_pair_dist']} | "
            f"{r['min_pair_dist_gain_m']} | {'是' if r['captured'] else '否'} | "
            f"{'是' if float(r['target_collision_steps']) <= 1e-6 else '否'} | "
            f"{r['min_target_dist']} | {'是' if r['replan_passed_new_spec'] else '否'} |"
        )
    lines.append("")
    return "\n".join(lines)


def main():
    t0 = time.perf_counter()
    cals = {
        "B2": grounding_gate.load_calib("B2", "ideal"),
        "B3": grounding_gate.load_calib("B3", "ideal"),
    }
    print("=" * 84)
    print("[P1 Experiments] OOD Blind + Repair Recovery + Closed-Loop Matrix + Refiner Batch + Mid-Replan")
    print("=" * 84)

    print("[1/5] 运行 36 条 OOD 未见盲测集（B2 & B3）+ 4 组两轮澄清...")
    ood = _run_ood_blind(cals)
    print(f"  OOD B2 acc={ood['by_env']['B2']['acc_pct']}% (FCR={ood['by_env']['B2']['fcr_pct']}%) | "
          f"B3 acc={ood['by_env']['B3']['acc_pct']}% (FCR={ood['by_env']['B3']['fcr_pct']}%) | "
          f"两轮澄清={ood['clarify_pairs']['passed']}/{ood['clarify_pairs']['n']}")

    print("[2/5] 运行 Tier-1 证伪 -> 1 轮 DeepSeek 定向自修复恢复率实验...")
    rep = _run_repair_recovery(cals["B2"])
    print(f"  抓出={rep['total_caught']}/{rep['total_faults']} ({rep['catch_pct']}%) | "
          f"1轮自修复恢复={rep['total_recovered']}/{rep['total_caught']} ({rep['recovery_pct']}%)")

    print("[3/5] 运行 B2/B3 × ideal/pid_aw_lpf 闭环对照矩阵（budget=25 + search_failure 自动重试）...")
    clm = _run_closed_loop_matrix()

    print("[4/5] 运行多轮增量规约精炼批量评测（12 组确定性 + 4 组 LLM 端到端）...")
    refb = _run_refiner_batch(cals)
    print(f"  通过={refb['n_passed']}/{refb['n_total']} ({refb['pass_rate_pct']}%) | "
          f"零回归={refb['regression_zero_break_pct']}% | avg={refb['avg_ms']}ms")

    print("[5/5] 运行中途动态重规划 9 场景批量评测...")
    midb = _run_mid_replan_batch()
    print(f"  在线重规划均值={midb['avg_replan_ms']}ms | "
          f"间距平均提升={midb['avg_min_pair_dist_gain_m']}m | "
          f"捕获率={midb['capture_rate_pct']}% | "
          f"零目标碰撞率={midb['target_collision_free_pct']}%")

    wall_s = round(time.perf_counter() - t0, 2)
    out = {
        "meta": {"wall_s": wall_s},
        "ood_blind": ood,
        "repair_recovery": rep,
        "closed_loop_matrix": clm,
        "refiner_batch": refb,
        "mid_replan_batch": midb,
    }
    json_path = os.path.join(config.OUTPUTS_DIR, "p1_benchmarks.json")
    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=str)

    md = _render_report(out)
    md_path = os.path.join(config.ROOT, "REPORT_P1_BENCHMARKS.md")
    with open(md_path, "w", encoding="utf-8") as fh:
        fh.write(md)

    print(f"\n完成！耗时 {wall_s} s | JSON -> {json_path} | 报告 -> {md_path}")


if __name__ == "__main__":
    main()
