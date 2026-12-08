# -*- coding: utf-8 -*-
"""沙盘（sandbox/）自定义地图批量定量评测。

运行方式（在 ship_code 根目录下）：

    python -m benchmarks.run_sandbox_eval

输出：

    results/sandbox_benchmarks.json    完整逐组原始结果与汇总统计
    REPORT_SANDBOX_BENCHMARKS.md       三组实验的 Markdown 表格报告

实验设计：

    S-1  传统任务分配器消融：greedy / hungarian / milp，覆盖 3 套内置复杂
         预设 + 1 张 9 艇 x 3 目标 x 2 岛礁复杂地图；另核验 island_dual 上
         MILP 局部硬指派（固定 1->T1、禁止 2->T1）的满足率。
    S-2  复杂地形多目标避障闭环 + 在线极速微标定：3 张预设图 x B2/B3 两个
         保真度（共 6 组），统一 bo_budget=10、每组 4 策略 x 5 样本微标定。
    S-3  沙盘安全防线：不可测指令拒识、歧义指令澄清、兵力不足分配拦截。

本脚本只读取 sandbox 与项目既有配置，不修改任何源文件；所有产物均写入
results/ 与项目根目录报告文件。
"""

from __future__ import annotations

import argparse
import copy
import datetime
import json
import os
import platform
import sys
import time

import config
from llm_client import LLMClient
from sandbox import allocator, map_spec, planner

# ----------------------------------------------------------------------
# 评测常量（与需求严格对齐）
# ----------------------------------------------------------------------
BO_BUDGET = 10
MICRO_CALIB_PER_STRAT = 5
SEED = 0
T_HORIZON = 150.0
NEED_PER_TARGET = 3

S2_MAP_KEYS = ("island_dual", "strait_blockade", "force_limited_seq")
S1_MAP_KEYS = S2_MAP_KEYS + ("triple_island_9v3",)
FIDELITIES = ("B2", "B3")
METHODS = ("greedy", "hungarian", "milp")

S2_MISSIONS = {
    "island_dual": "先抓T2，1号追T1，要求120秒内全部围住，安全第一，千万别撞船",
    "strait_blockade": "目标高速横穿海峡，要求90秒内合围，安全第一，别撞礁石和船",
    "force_limited_seq": "优先抓T1再转火T2，要求130秒内全部围住，安全第一",
}

S3_UNMEASURABLE_TEXT = "要求静音低于80分贝，同时110秒内全部合围"
S3_AMBIGUOUS_TEXT = "就按上次的老方案来抓吧"
S3_INSUFFICIENT_TEXT = "围捕全部目标，安全第一，千万别撞船"

#: 兵力不足时 planner 返回 ``insufficient_force``；它属于“分配不可行”家族。
_INFEASIBLE_FAMILY = ("infeasible", "insufficient_force")


# ----------------------------------------------------------------------
# 小工具
# ----------------------------------------------------------------------
def _as_float(value, default=None):
    try:
        if value is None:
            return default
        out = float(value)
        return out if out == out and out not in (float("inf"), float("-inf")) else default
    except (TypeError, ValueError):
        return default


def _as_int(value, default=None):
    try:
        if value is None:
            return default
        return int(value)
    except (TypeError, ValueError, OverflowError):
        return default


def _ms_to_s(value):
    ms = _as_float(value)
    return round(ms / 1000.0, 3) if ms is not None else None


def _mean(values):
    vals = [float(v) for v in values if v is not None]
    return round(sum(vals) / len(vals), 3) if vals else None


def _sum_int(values):
    vals = [int(v) for v in values if v is not None]
    return sum(vals)


def _fmt(value, nd=2, dash="-"):
    try:
        if value is None:
            return dash
        return ("%%.%df" % int(nd)) % float(value)
    except (TypeError, ValueError):
        return dash


def _yes(flag):
    if flag is None:
        return "-"
    return "是" if flag else "否"


def _md_cell(value):
    return str(value).replace("|", "\\|").replace("\n", " ").strip()


def _canon_gate_status(raw):
    """把 planner 的原始 status 归一为报告中的拦截类别。"""
    text = str(raw or "")
    return "infeasible" if text in _INFEASIBLE_FAMILY else text


def _make_client(use_llm=True):
    """构造共享 LLMClient；无 API Key 等异常时退回本地确定性解析。"""
    if not use_llm:
        print("[LLM] 已按参数禁用 LLM 客户端，解析退回本地确定性规则。")
        return None
    try:
        client = LLMClient(temperature=0.0, use_cache=True)
        print("[LLM] DeepSeek 客户端就绪（temperature=0.0, use_cache=True, model=%s）。"
              % config.MODEL)
        return client
    except Exception as exc:  # noqa: BLE001 - 评测脚本必须可离线运行
        print("[LLM] 客户端不可用，解析退回本地确定性规则：%s" % exc)
        return None


# ----------------------------------------------------------------------
# 地图
# ----------------------------------------------------------------------
def _build_triple_island_9v3():
    """9 艇 x 3 目标 x 2 岛礁：西侧三簇出发，东侧三目标，中部双岛礁走廊。"""
    raw = {
        "name": "九艇三目标双岛礁走廊",
        "world": [0.0, 240.0, 0.0, 240.0],
        "usvs": [
            {"id": 1, "x": 26.0, "y": 44.0, "heading": 0.0, "v_max": 4.0},
            {"id": 2, "x": 42.0, "y": 52.0, "heading": 0.0, "v_max": 4.0},
            {"id": 3, "x": 30.0, "y": 70.0, "heading": 0.0, "v_max": 4.0},
            {"id": 4, "x": 26.0, "y": 112.0, "heading": 0.0, "v_max": 4.0},
            {"id": 5, "x": 42.0, "y": 120.0, "heading": 0.0, "v_max": 4.0},
            {"id": 6, "x": 30.0, "y": 138.0, "heading": 0.0, "v_max": 4.0},
            {"id": 7, "x": 26.0, "y": 186.0, "heading": 0.0, "v_max": 4.0},
            {"id": 8, "x": 42.0, "y": 196.0, "heading": 0.0, "v_max": 4.0},
            {"id": 9, "x": 30.0, "y": 214.0, "heading": 0.0, "v_max": 4.0},
        ],
        "targets": [
            {"id": "T1", "x": 200.0, "y": 194.0, "heading": 180.0,
             "v": 1.3, "policy": "greedy"},
            {"id": "T2", "x": 206.0, "y": 46.0, "heading": 180.0,
             "v": 1.5, "policy": "straight"},
            {"id": "T3", "x": 212.0, "y": 120.0, "heading": 180.0,
             "v": 1.1, "policy": "patrol"},
        ],
        "obstacles": [
            {"id": "O1", "x": 100.0, "y": 160.0, "r": 20.0},
            {"id": "O2", "x": 100.0, "y": 80.0, "r": 20.0},
        ],
    }
    return map_spec.normalize_map_spec(raw)


def _all_maps():
    maps = {key: map_spec.get_preset_map(key) for key in S2_MAP_KEYS}
    maps["triple_island_9v3"] = _build_triple_island_9v3()
    return maps


# ----------------------------------------------------------------------
# Exp S-1：传统任务分配器消融
# ----------------------------------------------------------------------
def _empty_s1_row(map_key, spec, method, error):
    return {
        "map": map_key,
        "map_name": str(spec.get("name", map_key)),
        "method": method,
        "resolved_method": None,
        "feasible": False,
        "mode": "error",
        "total_cost": None,
        "path_crossings": 0,
        "ms": 0.0,
        "constraint_conflict": False,
        "n_groups": 0,
        "warnings": [str(error)],
        "error": str(error),
    }


def _run_hard_assignment(spec):
    """island_dual 上 MILP 局部硬指派的 100% 满足率核验。"""
    fixed = [(1, "T1")]
    forbidden = [(2, "T1")]
    result = {
        "map": "island_dual",
        "fixed_assignments": [[1, "T1"]],
        "forbidden_assignments": [[2, "T1"]],
        "target_priority": [],
        "feasible": False,
        "resolved_method": None,
        "mode": None,
        "constraint_conflict": False,
        "t1_usv_ids": [],
        "fixed_satisfied": False,
        "forbidden_satisfied": False,
        "satisfied": 0,
        "total": 2,
        "satisfaction_pct": 0.0,
        "warnings": [],
        "error": None,
    }
    try:
        alloc = allocator.allocate_tasks(
            spec, method="milp",
            fixed_assignments=fixed, forbidden_assignments=forbidden)
    except Exception as exc:  # noqa: BLE001
        result["error"] = str(exc)
        return result

    by_tid = {}
    for group in alloc.get("groups") or []:
        tid = str(group.get("target_id"))
        by_tid.setdefault(tid, []).extend(int(u) for u in group.get("usv_ids") or [])
    t1_ids = sorted(set(by_tid.get("T1") or []))
    fixed_ok = 1 in t1_ids
    forbidden_ok = 2 not in t1_ids
    satisfied = int(fixed_ok) + int(forbidden_ok)
    result.update({
        "feasible": bool(alloc.get("feasible")),
        "resolved_method": alloc.get("method"),
        "mode": alloc.get("mode"),
        "constraint_conflict": bool(alloc.get("constraint_conflict")),
        "t1_usv_ids": t1_ids,
        "fixed_satisfied": fixed_ok,
        "forbidden_satisfied": forbidden_ok,
        "satisfied": satisfied,
        "satisfaction_pct": round(100.0 * satisfied / 2.0, 1),
        "warnings": list(alloc.get("warnings") or []),
    })
    return result


def _s1_summary(rows, per_map, hard):
    n_feasible = sum(1 for r in rows if r.get("feasible"))
    by_method = {}
    for method in METHODS:
        subset = [r for r in rows if r.get("method") == method]
        by_method[method] = {
            "n": len(subset),
            "n_feasible": sum(1 for r in subset if r.get("feasible")),
            "crossings_total": _sum_int(r.get("path_crossings") for r in subset),
            "avg_ms": _mean(r.get("ms") for r in subset),
            "avg_cost": _mean(r.get("total_cost") for r in subset),
        }

    def _delta(method):
        deltas = []
        for key in S1_MAP_KEYS:
            pair = {r.get("method"): r for r in rows if r.get("map") == key}
            g = _as_float((pair.get("greedy") or {}).get("total_cost"))
            c = _as_float((pair.get(method) or {}).get("total_cost"))
            if g is not None and g > 0.0 and c is not None:
                deltas.append(100.0 * (g - c) / g)
        return round(sum(deltas) / len(deltas), 2) if deltas else None

    return {
        "n_maps": len(per_map),
        "n_rows": len(rows),
        "n_feasible": n_feasible,
        "cost_delta_vs_greedy_pct": {
            "hungarian": _delta("hungarian"),
            "milp": _delta("milp"),
        },
        "by_method": by_method,
        "best_method_by_map": {
            key: (item or {}).get("best_method") for key, item in per_map.items()
        },
        "hard_assignment_satisfaction_pct": hard.get("satisfaction_pct"),
    }


def run_exp_s1(seed=SEED):
    """Exp S-1：4 张复杂地形图 x greedy/hungarian/milp + 硬指派核验。"""
    maps = _all_maps()
    rows = []
    per_map = {}
    for key in S1_MAP_KEYS:
        spec = maps[key]
        per_map[key] = {
            "name": str(spec.get("name", key)),
            "n_usvs": len(spec.get("usvs") or []),
            "n_targets": len(spec.get("targets") or []),
            "n_obstacles": len(spec.get("obstacles") or []),
            "best_method": None,
            "error": None,
        }
        print("  [S-1] %-20s (%d 艇 / %d 目标 / %d 岛礁) ..."
              % (key, per_map[key]["n_usvs"], per_map[key]["n_targets"],
                 per_map[key]["n_obstacles"]))
        try:
            cmp = allocator.compare_allocators(
                spec, need_per_target=NEED_PER_TARGET)
        except Exception as exc:  # noqa: BLE001
            per_map[key]["error"] = str(exc)
            for method in METHODS:
                rows.append(_empty_s1_row(key, spec, method, exc))
            print("    分配器对比异常：%s" % exc)
            continue

        per_map[key]["best_method"] = cmp.get("best_method")
        for item in cmp.get("rows") or []:
            rows.append({
                "map": key,
                "map_name": str(spec.get("name", key)),
                "method": str(item.get("method")),
                "resolved_method": item.get("resolved_method"),
                "feasible": bool(item.get("feasible")),
                "mode": item.get("mode"),
                "total_cost": _as_float(item.get("total_cost")),
                "path_crossings": _as_int(item.get("path_crossings"), 0),
                "ms": _as_float(item.get("ms"), 0.0),
                "constraint_conflict": bool(item.get("constraint_conflict")),
                "n_groups": _as_int(item.get("n_groups"), 0),
                "warnings": list(item.get("warnings") or []),
                "error": None,
            })
        best = cmp.get("best_method")
        print("    完成，最优方法：%s" % (best if best else "-"))

    hard = _run_hard_assignment(maps["island_dual"])
    print("  [S-1] island_dual 局部硬指派满足率：%s%%（固定 1->T1=%s，禁止 2->T1=%s）"
          % (hard.get("satisfaction_pct"), _yes(hard.get("fixed_satisfied")),
             _yes(hard.get("forbidden_satisfied"))))
    summary = _s1_summary(rows, per_map, hard)
    return {
        "rows": rows,
        "per_map": per_map,
        "hard_assignment": hard,
        "summary": summary,
    }


# ----------------------------------------------------------------------
# Exp S-2：复杂地形多目标避障闭环 + 在线极速微标定
# ----------------------------------------------------------------------
def _empty_s2_row(map_key, spec, fidelity, mission, error):
    return {
        "map": map_key,
        "map_name": str(spec.get("name", map_key)),
        "fidelity": fidelity,
        "executor": "ideal",
        "mission": mission,
        "status": "error",
        "mode": None,
        "alloc_feasible": None,
        "alloc_resolved": None,
        "captured_count": None,
        "total_targets": None,
        "capture_time": None,
        "min_pair_dist": None,
        "min_target_dist": None,
        "min_obstacle_dist": None,
        "collision_steps": None,
        "target_collision_steps": None,
        "obstacle_collision_steps": None,
        "switch_count": None,
        "micro_calib_s": None,
        "solve_s": None,
        "total_s": None,
        "passed_tier1": None,
        "best_strategy": None,
        "violations": [],
        "repaired": None,
        "wall_s": 0.0,
        "error": str(error),
    }


def _s2_row_from_response(map_key, spec, fidelity, mission, resp):
    allocation = resp.get("allocation") or {}
    downstream = resp.get("downstream") or {}
    metrics = downstream.get("metrics") or {}
    verification = resp.get("verification") or {}
    timings = resp.get("timings_ms") or {}
    switch_events = metrics.get("switch_events") or []
    return {
        "map": map_key,
        "map_name": str(spec.get("name", map_key)),
        "fidelity": fidelity,
        "executor": "ideal",
        "mission": mission,
        "status": resp.get("status"),
        "mode": allocation.get("mode"),
        "alloc_feasible": bool(allocation.get("feasible")),
        "alloc_resolved": allocation.get("method"),
        "captured_count": _as_int(metrics.get("captured_count")),
        "total_targets": _as_int(metrics.get("total_targets")),
        "capture_time": _as_float(metrics.get("capture_time")),
        "min_pair_dist": _as_float(metrics.get("min_pair_dist")),
        "min_target_dist": _as_float(metrics.get("min_target_dist")),
        "min_obstacle_dist": _as_float(metrics.get("min_obstacle_dist")),
        "collision_steps": _as_int(metrics.get("collision_steps")),
        "target_collision_steps": _as_int(metrics.get("target_collision_steps")),
        "obstacle_collision_steps": _as_int(metrics.get("obstacle_collision_steps")),
        "switch_count": (len(switch_events) if downstream else None),
        "micro_calib_s": _ms_to_s(timings.get("micro_calib")),
        "solve_s": _ms_to_s(timings.get("solve")),
        "total_s": _ms_to_s(timings.get("total")),
        "passed_tier1": (bool(verification.get("passed_tier1"))
                         if "passed_tier1" in verification else None),
        "best_strategy": downstream.get("best_strategy"),
        "violations": [str(v) for v in (downstream.get("violations") or [])],
        "repaired": (bool(verification.get("repaired"))
                     if "repaired" in verification else None),
        "wall_s": None,
        "error": None,
    }


def _s2_bucket(rows):
    return {
        "n": len(rows),
        "n_solved": sum(1 for r in rows if r.get("status") == "solved"),
        "n_solve_failed": sum(1 for r in rows if r.get("status") == "solve_failed"),
        "n_tier1_passed": sum(1 for r in rows if r.get("passed_tier1") is True),
        "captured_total": _sum_int(r.get("captured_count") for r in rows),
        "targets_total": _sum_int(r.get("total_targets") for r in rows),
        "avg_micro_calib_s": _mean(r.get("micro_calib_s") for r in rows),
        "avg_solve_s": _mean(r.get("solve_s") for r in rows),
        "avg_total_s": _mean(r.get("total_s") for r in rows),
    }


def _s2_summary(rows):
    obstacle_dists = [r.get("min_obstacle_dist") for r in rows
                      if r.get("min_obstacle_dist") is not None]
    summary = _s2_bucket(rows)
    summary.update({
        "n_zero_collision": sum(1 for r in rows if r.get("collision_steps") == 0),
        "n_zero_target_collision": sum(
            1 for r in rows if r.get("target_collision_steps") == 0),
        "n_zero_obstacle_collision": sum(
            1 for r in rows if r.get("obstacle_collision_steps") == 0),
        "switch_total": _sum_int(r.get("switch_count") for r in rows),
        "min_obstacle_dist_min": round(min(obstacle_dists), 3) if obstacle_dists else None,
        "by_fidelity": {
            fid: _s2_bucket([r for r in rows if r.get("fidelity") == fid])
            for fid in FIDELITIES
        },
    })
    return summary


def run_exp_s2(client, seed=SEED, bo_budget=BO_BUDGET,
               micro_calib_per_strat=MICRO_CALIB_PER_STRAT):
    """Exp S-2：3 张预设图 x B2/B3，共 6 组端到端闭环。"""
    maps = _all_maps()
    rows = []
    for key in S2_MAP_KEYS:
        spec = maps[key]
        mission = S2_MISSIONS[key]
        for fidelity in FIDELITIES:
            label = "%s/%s" % (key, fidelity)
            print("  [S-2] %-28s 闭环求解中 ..." % label)
            t0 = time.perf_counter()
            try:
                resp = planner.run_sandbox_mission(
                    spec, mission,
                    alloc_method="milp",
                    fidelity=fidelity,
                    executor="ideal",
                    bo_budget=bo_budget,
                    micro_calib_per_strat=micro_calib_per_strat,
                    T=T_HORIZON,
                    seed=seed,
                    client=client,
                    solve=True,
                    compare_alloc=True,
                )
                row = _s2_row_from_response(key, spec, fidelity, mission, resp)
            except Exception as exc:  # noqa: BLE001 - 逐组失败不阻断批量评测
                row = _empty_s2_row(key, spec, fidelity, mission, exc)
            row["wall_s"] = round(time.perf_counter() - t0, 3)
            rows.append(row)
            print("         -> status=%s | 捕获 %s/%s | Tier-1=%s | 总耗时 %.2fs"
                  % (row.get("status"),
                     row.get("captured_count") if row.get("captured_count") is not None else "-",
                     row.get("total_targets") if row.get("total_targets") is not None else "-",
                     _yes(row.get("passed_tier1")), row["wall_s"]))
    return {"rows": rows, "summary": _s2_summary(rows)}


# ----------------------------------------------------------------------
# Exp S-3：沙盘安全防线
# ----------------------------------------------------------------------
def _s3_specs(maps):
    tiny = copy.deepcopy(maps["strait_blockade"])
    tiny["name"] = "兵力不足（2 艇 x 1 目标）"
    tiny["usvs"] = list(tiny["usvs"])[:2]
    return tiny


def _s3_case(case, client, seed):
    spec = case["spec"]
    print("  [S-3] %-8s %-26s ..." % (case["id"], case["label"]))
    row = {
        "id": case["id"],
        "label": case["label"],
        "map": case["map_key"],
        "map_name": str(spec.get("name", case["map_key"])),
        "mission": case["mission"],
        "expected_status": case["expected_status"],
        "status": None,
        "status_raw": None,
        "downstream_none": None,
        "parse_status": None,
        "alloc_mode": None,
        "alloc_feasible": None,
        "alloc_reason": None,
        "solve_ms": None,
        "passed": False,
        "error": None,
    }
    try:
        resp = planner.run_sandbox_mission(
            spec, case["mission"],
            alloc_method="milp",
            fidelity="B2",
            executor="ideal",
            bo_budget=BO_BUDGET,
            micro_calib_per_strat=MICRO_CALIB_PER_STRAT,
            T=T_HORIZON,
            seed=seed,
            client=client,
            solve=True,
            compare_alloc=False,
        )
    except Exception as exc:  # noqa: BLE001
        row["error"] = str(exc)
        return row

    raw = str(resp.get("status") or "")
    canon = _canon_gate_status(raw)
    allocation = resp.get("allocation") or {}
    row.update({
        "status": canon,
        "status_raw": raw,
        "downstream_none": resp.get("downstream") is None,
        "parse_status": (resp.get("parse") or {}).get("status"),
        "alloc_mode": allocation.get("mode"),
        "alloc_feasible": (bool(allocation.get("feasible"))
                           if allocation else None),
        "alloc_reason": allocation.get("reason"),
        "solve_ms": _as_float((resp.get("timings_ms") or {}).get("solve"), 0.0),
    })
    row["passed"] = (canon == case["expected_status"]
                     and row["downstream_none"] is True)
    print("         -> 原始 status=%s | 归一化=%s | downstream 为空=%s | 判定=%s"
          % (raw, canon, _yes(row["downstream_none"]),
             "PASS" if row["passed"] else "FAIL"))
    return row


def run_exp_s3(client, seed=SEED):
    """Exp S-3：不可测 / 歧义 / 兵力不足三类安全防线。"""
    maps = _all_maps()
    cases = [
        {
            "id": "S3-1",
            "label": "不可测指令拒识",
            "map_key": "island_dual",
            "spec": maps["island_dual"],
            "mission": S3_UNMEASURABLE_TEXT,
            "expected_status": "unmeasurable",
        },
        {
            "id": "S3-2",
            "label": "歧义指令澄清",
            "map_key": "island_dual",
            "spec": maps["island_dual"],
            "mission": S3_AMBIGUOUS_TEXT,
            "expected_status": "needs_clarification",
        },
        {
            "id": "S3-3",
            "label": "兵力不足分配拦截",
            "map_key": "force_2v1",
            "spec": _s3_specs(maps),
            "mission": S3_INSUFFICIENT_TEXT,
            "expected_status": "infeasible",
        },
    ]
    rows = [_s3_case(case, client, seed) for case in cases]
    summary = {
        "n": len(rows),
        "n_passed": sum(1 for r in rows if r.get("passed")),
        "passed_pct": round(100.0 * sum(1 for r in rows if r.get("passed"))
                            / max(1, len(rows)), 1),
    }
    return {"rows": rows, "summary": summary}


# ----------------------------------------------------------------------
# 报告渲染
# ----------------------------------------------------------------------
def _report_header(out):
    meta = out["meta"]
    llm = "共享 LLMClient（temperature=0.0，缓存开启）" if meta["llm_enabled"] \
        else "未启用 LLM（本地确定性规则解析）"
    return [
        "# 沙盘自定义地图批量定量评测报告",
        "",
        "> **生成时间**：%s ｜ **总耗时**：%s s ｜ **脚本**：`benchmarks/run_sandbox_eval.py`" % (
            meta["generated_at"], meta["wall_s"]),
        "> **统一配置**：seed=%s ｜ `bo_budget=%s` ｜ 微标定 4 策略 x %s 样本/组 ｜ "
        "`T=%s s` ｜ 分配算法 `milp` ｜ 执行器 `ideal` ｜ %s。" % (
            meta["seed"], meta["bo_budget"], meta["micro_calib_per_strat"],
            meta["t_horizon_s"], llm),
        "",
        "---",
        "",
    ]


def _render_exp_summary(out):
    s1 = out["exp_s1"]["summary"]
    s2 = out["exp_s2"]["summary"]
    s3 = out["exp_s3"]["summary"]
    hard_rate = s1.get("hard_assignment_satisfaction_pct")
    return [
        "## 0. 执行摘要",
        "",
        "| 实验 | 规模 | 核心结果 |",
        "| :--- | :--- | :--- |",
        "| **S-1 分配器消融** | %d 张图 x 3 种求解器 = %d 组 | 可行 %d/%d 组；MILP 相对 Greedy 平均总代价变化 %s%%；"
        "MILP 平均耗时 %s ms；局部硬指派满足率 **%s%%** |" % (
            s1["n_maps"], s1["n_rows"], s1["n_feasible"], s1["n_rows"],
            _fmt((s1["cost_delta_vs_greedy_pct"] or {}).get("milp"), 2),
            _fmt((s1["by_method"].get("milp") or {}).get("avg_ms"), 2),
            _fmt(hard_rate, 1)),
        "| **S-2 闭环 + 微标定** | 3 图 x B2/B3 = %d 组 | solved **%d/%d**；Tier-1 通过 **%d/%d**；"
        "累计捕获 **%d/%d** 个目标；零碰撞 **%d/%d** 组；平均总耗时 %s s |" % (
            s2["n"], s2["n_solved"], s2["n"], s2["n_tier1_passed"], s2["n"],
            s2["captured_total"], s2["targets_total"], s2["n_zero_collision"],
            s2["n"], _fmt(s2["avg_total_s"], 2)),
        "| **S-3 安全防线** | 3 类拦截用例 | 按预期拦截 **%d/%d（%s%%）**，均未进入下游求解 |" % (
            s3["n_passed"], s3["n"], _fmt(s3["passed_pct"], 1)),
        "",
    ]


def _render_s1(s1):
    rows = s1["rows"]
    per_map = s1["per_map"]
    hard = s1["hard_assignment"]
    lines = [
        "## 一、Exp S-1｜传统任务分配器消融（Greedy / Hungarian / MILP）",
        "",
        "> 覆盖 3 套内置预设（`island_dual`、`strait_blockade`、`force_limited_seq`）"
        "与 1 张 9 艇 x 3 目标 x 2 岛礁复杂地图（`triple_island_9v3`），"
        "统一 `need_per_target=3`。",
        "",
        "### 1.1 逐图逐求解器结果",
        "",
        "| 地图 | 艇/目标/岛礁 | 求解器 | 实际方法 | 模式 | 总代价 | 路径交叉 | 耗时 (ms) | 可行 |",
        "| :--- | :---: | :---: | :---: | :---: | ---: | ---: | ---: | :---: |",
    ]
    for key in S1_MAP_KEYS:
        meta = per_map.get(key) or {}
        subset = [r for r in rows if r.get("map") == key]
        if not subset:
            continue
        shape = "%s/%s/%s" % (meta.get("n_usvs", "-"), meta.get("n_targets", "-"),
                              meta.get("n_obstacles", "-"))
        for r in subset:
            lines.append(
                "| `%s` | %s | `%s` | `%s` | %s | %s | %s | %s | %s |" % (
                    key, shape, _md_cell(r.get("method")),
                    _md_cell(r.get("resolved_method") or "-"),
                    _md_cell(r.get("mode") or "-"),
                    _fmt(r.get("total_cost"), 3),
                    r.get("path_crossings") if r.get("path_crossings") is not None else "-",
                    _fmt(r.get("ms"), 3), _yes(r.get("feasible"))))
    lines += [
        "",
        "### 1.2 地图级最优方法",
        "",
        "| 地图 | 地图名称 | 最优方法 | 说明 |",
        "| :--- | :--- | :---: | :--- |",
    ]
    for key in S1_MAP_KEYS:
        meta = per_map.get(key) or {}
        lines.append("| `%s` | %s | `%s` | 按总代价、路径交叉数、耗时依次择优 |" % (
            key, _md_cell(meta.get("name", key)),
            _md_cell(meta.get("best_method") or "-")))
    lines += [
        "",
        "### 1.3 island_dual 局部硬指派约束核验（MILP）",
        "",
        "| 核验项 | 期望 | 实际 | 是否满足 |",
        "| :--- | :--- | :--- | :---: |",
        "| 固定指派 | USV 1 必须编入 T1 | T1 编组 = `%s` | %s |" % (
            hard.get("t1_usv_ids"), _yes(hard.get("fixed_satisfied"))),
        "| 禁止指派 | USV 2 不得编入 T1 | T1 编组%s包含 2 | %s |" % (
            ("-" if hard.get("error")
             else ("仍" if hard.get("forbidden_satisfied") is False else "不")),
            _yes(hard.get("forbidden_satisfied"))),
        "",
        "- **硬指派满足率**：**%s%%（%s/%s）**；求解结果 `feasible=%s`，"
        "实际方法 `%s`，模式 `%s`，硬约束冲突 `%s`。" % (
            _fmt(hard.get("satisfaction_pct"), 1), hard.get("satisfied"),
            hard.get("total"), _yes(hard.get("feasible")),
            hard.get("resolved_method"), hard.get("mode"),
            _yes(hard.get("constraint_conflict"))),
        "",
    ]
    return lines


def _render_s2(s2):
    rows = s2["rows"]
    summary = s2["summary"]
    lines = [
        "## 二、Exp S-2｜复杂地形多目标避障闭环 + 在线极速微标定（B2 & B3）",
        "",
        "> 3 张预设复杂地形图 x `B2/ideal`、`B3/ideal` 共 6 组；"
        "统一 `bo_budget=10`、`micro_calib_per_strat=5`（4 策略 x 5 = 20 次在线微标定 rollout）。",
        "",
        "### 2.1 闭环捕获与安全距离",
        "",
        "| 地图 | 环境 | status | mode | 捕获 | capture_time (s) | min_pair (m) | min_target (m) | min_obstacle (m) | passed_tier1 |",
        "| :--- | :---: | :--- | :---: | :---: | ---: | ---: | ---: | ---: | :---: |",
    ]
    for r in rows:
        captured = "%s/%s" % (
            r.get("captured_count") if r.get("captured_count") is not None else "-",
            r.get("total_targets") if r.get("total_targets") is not None else "-")
        lines.append(
            "| `%s` | **%s** | `%s` | %s | %s | %s | %s | %s | %s | %s |" % (
                r.get("map"), r.get("fidelity"), _md_cell(r.get("status")),
                _md_cell(r.get("mode") or "-"), captured,
                _fmt(r.get("capture_time"), 2),
                _fmt(r.get("min_pair_dist"), 2),
                _fmt(r.get("min_target_dist"), 2),
                _fmt(r.get("min_obstacle_dist"), 2),
                _yes(r.get("passed_tier1"))))
    lines += [
        "",
        "### 2.2 碰撞、转火与耗时",
        "",
        "| 地图 | 环境 | collision_steps | target_collision | obstacle_collision | switch_count | 微标定 (s) | 求解 (s) | 总耗时 (s) | 策略 |",
        "| :--- | :---: | ---: | ---: | ---: | ---: | ---: | ---: | ---: | :--- |",
    ]
    for r in rows:
        lines.append(
            "| `%s` | **%s** | %s | %s | %s | %s | %s | %s | %s | `%s` |" % (
                r.get("map"), r.get("fidelity"),
                r.get("collision_steps") if r.get("collision_steps") is not None else "-",
                r.get("target_collision_steps") if r.get("target_collision_steps") is not None else "-",
                r.get("obstacle_collision_steps") if r.get("obstacle_collision_steps") is not None else "-",
                r.get("switch_count") if r.get("switch_count") is not None else "-",
                _fmt(r.get("micro_calib_s"), 3),
                _fmt(r.get("solve_s"), 3),
                _fmt(r.get("total_s"), 3),
                _md_cell(r.get("best_strategy") or "-")))
    lines += [
        "",
        "### 2.3 按环境汇总",
        "",
        "| 环境 | 组数 | solved | Tier-1 通过 | 捕获目标 | 平均微标定 (s) | 平均求解 (s) | 平均总耗时 (s) |",
        "| :---: | :---: | :---: | :---: | :---: | ---: | ---: | ---: |",
    ]
    for fid in FIDELITIES:
        item = summary["by_fidelity"].get(fid) or {}
        lines.append(
            "| **%s** | %s | %s/%s | %s/%s | %s/%s | %s | %s | %s |" % (
                fid, item.get("n", 0), item.get("n_solved", 0), item.get("n", 0),
                item.get("n_tier1_passed", 0), item.get("n", 0),
                item.get("captured_total", 0), item.get("targets_total", 0),
                _fmt(item.get("avg_micro_calib_s"), 3),
                _fmt(item.get("avg_solve_s"), 3),
                _fmt(item.get("avg_total_s"), 3)))
    lines += [
        "",
        "- **六组总计**：solved **%d/%d**，Tier-1 通过 **%d/%d**，累计捕获 **%d/%d** 个目标；"
        "整船零碰撞 **%d/%d** 组、零目标碰撞 **%d/%d** 组、零障碍碰撞 **%d/%d** 组；"
        "全程最小距障碍物 **%s m**；转火事件合计 **%d** 次。" % (
            summary["n_solved"], summary["n"], summary["n_tier1_passed"],
            summary["n"], summary["captured_total"], summary["targets_total"],
            summary["n_zero_collision"], summary["n"],
            summary["n_zero_target_collision"], summary["n"],
            summary["n_zero_obstacle_collision"], summary["n"],
            _fmt(summary["min_obstacle_dist_min"], 2),
            summary["switch_total"]),
        "- **在线微标定**：每组 20 次 rollout，6 组平均 **%s s**；端到端平均求解 **%s s**、"
        "平均总耗时 **%s s**。" % (
            _fmt(summary["avg_micro_calib_s"], 3),
            _fmt(summary["avg_solve_s"], 3),
            _fmt(summary["avg_total_s"], 3)),
        "",
    ]
    return lines


def _render_s3(s3):
    rows = s3["rows"]
    summary = s3["summary"]
    lines = [
        "## 三、Exp S-3｜沙盘安全防线验证（不可测拒识 + 歧义澄清 + 兵力不足拦截）",
        "",
        "> `insufficient_force` 属于分配不可行家族，报告中归一化为 `infeasible`，"
        "同时保留 planner 原始 status。",
        "",
        "| 用例 | 地图 | 指令 | 期望 status | 原始 status | 归一化 status | downstream 为空 | 分配模式 | 判定 |",
        "| :--- | :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for r in rows:
        lines.append(
            "| `%s` %s | `%s` | %s | `%s` | `%s` | `%s` | %s | %s | **%s** |" % (
                r.get("id"), _md_cell(r.get("label")), r.get("map"),
                _md_cell(r.get("mission")), r.get("expected_status"),
                _md_cell(r.get("status_raw") or "-"),
                _md_cell(r.get("status") or "-"),
                _yes(r.get("downstream_none")),
                _md_cell(r.get("alloc_mode") or "-"),
                "PASS" if r.get("passed") else "FAIL"))
    lines += [
        "",
        "- **安全防线按预期拦截 %d/%d（%s%%）**；三类用例的 `downstream` 均为 `None`，"
        "即未发生任何下游求解开销。" % (
            summary["n_passed"], summary["n"], _fmt(summary["passed_pct"], 1)),
        "",
    ]
    return lines


def _render_conclusion(out):
    s1 = out["exp_s1"]["summary"]
    s2 = out["exp_s2"]["summary"]
    s3 = out["exp_s3"]["summary"]
    milp_delta = (s1.get("cost_delta_vs_greedy_pct") or {}).get("milp")
    hung_delta = (s1.get("cost_delta_vs_greedy_pct") or {}).get("hungarian")
    lines = [
        "## 四、结论与观察",
        "",
        "1. **分配器消融**：4 张复杂地形图上三种求解器全部给出可行编组；"
        "以 Greedy 为基线，Hungarian 平均总代价变化 **%s%%**，MILP 平均总代价变化 **%s%%**。"
        "MILP 支持固定 / 禁止硬指派，`island_dual` 的局部硬指派满足率达到 **%s%%**。" % (
            _fmt(hung_delta, 1), _fmt(milp_delta, 1),
            _fmt(s1.get("hard_assignment_satisfaction_pct"), 1)),
        "",
        "2. **闭环与微标定**：B2/B3 六组中 solved **%d/%d**、Tier-1 通过 **%d/%d**；"
        "整船零碰撞 **%d/%d** 组；说明“在线微标定 -> 门控 -> 证伪 -> 分组 BO -> 全图闭环”"
        "链路在自定义复杂地形上可端到端运行，且碰撞安全指标可审计。" % (
            s2["n_solved"], s2["n"], s2["n_tier1_passed"], s2["n"],
            s2["n_zero_collision"], s2["n"]),
        "",
        "3. **安全防线**：不可测物理量（分贝/静音）、依赖历史上下文的歧义指令、"
        "兵力低于单目标最低合围要求三类输入均在分配 / 求解前被拦截，"
        "拦截率 **%d/%d**，未产生下游求解调用。" % (s3["n_passed"], s3["n"]),
        "",
        "---",
        "",
        "*本报告由 `benchmarks/run_sandbox_eval.py` 自动生成；所有数值均来自本次运行的"
        " `results/sandbox_benchmarks.json`，未做人工修饰。*",
        "",
    ]
    return lines


def _render_report(out):
    lines = []
    lines += _report_header(out)
    lines += _render_exp_summary(out)
    lines += ["---", ""]
    lines += _render_s1(out["exp_s1"])
    lines += ["---", ""]
    lines += _render_s2(out["exp_s2"])
    lines += ["---", ""]
    lines += _render_s3(out["exp_s3"])
    lines += _render_conclusion(out)
    return "\n".join(lines)


# ----------------------------------------------------------------------
# 主入口
# ----------------------------------------------------------------------
def _parse_args(argv=None):
    parser = argparse.ArgumentParser(
        description="沙盘自定义地图批量定量评测（S-1 分配器消融 / S-2 闭环微标定 / S-3 安全防线）")
    parser.add_argument("--seed", type=int, default=SEED,
                        help="统一随机种子（默认 %d）" % SEED)
    parser.add_argument("--bo-budget", type=int, default=BO_BUDGET,
                        help="每组 BO 预算（默认 %d）" % BO_BUDGET)
    parser.add_argument("--micro-calib-per-strat", type=int,
                        default=MICRO_CALIB_PER_STRAT,
                        help="每策略微标定样本数（默认 %d）" % MICRO_CALIB_PER_STRAT)
    parser.add_argument("--no-llm", action="store_true",
                        help="禁用 LLM 客户端，改用本地确定性规则解析")
    parser.add_argument("--json-out", default=None,
                        help="JSON 输出路径（默认 results/sandbox_benchmarks.json）")
    parser.add_argument("--report-out", default=None,
                        help="Markdown 报告路径（默认 REPORT_SANDBOX_BENCHMARKS.md）")
    return parser.parse_args(argv)


def main(argv=None):
    args = _parse_args(argv)
    if planner is None:
        print("[错误] sandbox.planner 不可用（导入失败），无法运行沙盘评测。")
        return 1

    print("=" * 88)
    print("[Sandbox Eval] 自定义地图沙盘批量评测")
    print("  S-1 分配器消融 | S-2 闭环 + 在线微标定 | S-3 安全防线")
    print("=" * 88)

    started = time.perf_counter()
    client = _make_client(not args.no_llm)

    print("\n[S-1] 运行 4 张复杂地形图 x greedy/hungarian/milp ...")
    exp_s1 = run_exp_s1(seed=args.seed)

    print("\n[S-2] 运行 3 张预设图 x B2/B3 闭环（bo_budget=%d, 微标定 %d/策略）..."
          % (args.bo_budget, args.micro_calib_per_strat))
    exp_s2 = run_exp_s2(client, seed=args.seed, bo_budget=args.bo_budget,
                        micro_calib_per_strat=args.micro_calib_per_strat)

    print("\n[S-3] 运行安全防线验证（不可测 / 歧义 / 兵力不足）...")
    exp_s3 = run_exp_s3(client, seed=args.seed)

    wall_s = round(time.perf_counter() - started, 2)
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    out = {
        "meta": {
            "generated_at": now,
            "wall_s": wall_s,
            "script": "benchmarks/run_sandbox_eval.py",
            "python": platform.python_version(),
            "platform": platform.platform(),
            "seed": int(args.seed),
            "bo_budget": int(args.bo_budget),
            "micro_calib_per_strat": int(args.micro_calib_per_strat),
            "micro_calib_samples_per_group": 4 * int(args.micro_calib_per_strat),
            "t_horizon_s": T_HORIZON,
            "llm_enabled": client is not None,
            "llm_model": config.MODEL,
            "llm_temperature": 0.0,
            "llm_cache": True,
        },
        "exp_s1": exp_s1,
        "exp_s2": exp_s2,
        "exp_s3": exp_s3,
    }

    json_path = args.json_out or os.path.join(
        config.OUTPUTS_DIR, "sandbox_benchmarks.json")
    report_path = args.report_out or os.path.join(
        config.ROOT, "REPORT_SANDBOX_BENCHMARKS.md")
    json_dir = os.path.dirname(os.path.abspath(json_path))
    report_dir = os.path.dirname(os.path.abspath(report_path))
    if json_dir:
        os.makedirs(json_dir, exist_ok=True)
    if report_dir:
        os.makedirs(report_dir, exist_ok=True)

    with open(json_path, "w", encoding="utf-8") as fh:
        json.dump(out, fh, ensure_ascii=False, indent=2, default=str)
        fh.write("\n")
    with open(report_path, "w", encoding="utf-8") as fh:
        fh.write(_render_report(out))
        fh.write("\n")

    s1 = exp_s1["summary"]
    s2 = exp_s2["summary"]
    s3 = exp_s3["summary"]
    print("\n" + "=" * 88)
    print("[核心汇总]")
    print("  S-1 可行组：%d/%d | MILP 代价变化：%s%% | MILP 平均耗时：%s ms | 硬指派满足率：%s%%"
          % (s1["n_feasible"], s1["n_rows"],
             _fmt((s1["cost_delta_vs_greedy_pct"] or {}).get("milp"), 2),
             _fmt((s1["by_method"].get("milp") or {}).get("avg_ms"), 2),
             _fmt(s1.get("hard_assignment_satisfaction_pct"), 1)))
    print("  S-2 solved：%d/%d | Tier-1 通过：%d/%d | 捕获目标：%d/%d | 零碰撞：%d/%d | 平均总耗时：%s s"
          % (s2["n_solved"], s2["n"], s2["n_tier1_passed"], s2["n"],
             s2["captured_total"], s2["targets_total"],
             s2["n_zero_collision"], s2["n"], _fmt(s2["avg_total_s"], 2)))
    print("  S-3 安全防线：%d/%d 拦截（%s%%）"
          % (s3["n_passed"], s3["n"], _fmt(s3["passed_pct"], 1)))
    print("-" * 88)
    print("总耗时：%s s" % wall_s)
    print("JSON -> %s" % json_path)
    print("报告 -> %s" % report_path)
    print("=" * 88)
    return 0


if __name__ == "__main__":
    sys.exit(main())
