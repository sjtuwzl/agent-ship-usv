# -*- coding: utf-8 -*-
"""P1 进阶评测套件：
  1. Exp P1-A: 36 条未见分布盲测集（OOD Blind Test, B2 & B3）+ 4 组两轮澄清闭环验证
  2. Exp P1-B: Tier-1 证伪捕获 -> DeepSeek 1 轮定向自修复端到端恢复率（80 例注入缺陷）
  3. Exp P1-C: B2/B3 × ideal/pid_aw_lpf 闭环求解对照矩阵（bo_budget=25 + search_failure 自动重试 + 默认零碰撞底线）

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
from downstream import grounder
from llm_client import LLMClient
from upstream import grounding_gate, parser, pipeline, schema, verifier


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

        # Fault 2: omission
        sem_f2 = copy.deepcopy(sem0)
        victim = keys[0]
        sem_f2["constraints"] = [x for x in sem_f2["constraints"] if x["metric"] != victim]
        sem_f2["priority"] = [x for x in sem_f2["priority"] if x != victim]
        sem_f2["user_numbers"].pop(victim, None)
        gs_f2 = grounder.ground_by_rules(sem_f2, cal_b2, scn)["grounded_spec"]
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
        fault_tasks.append(("out_of_calib_bounds", c["id"], c["text"], scn, sem_f4, gs_f4, ass0))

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
    # 每个 (fidelity, executor) 跑 6 条覆盖 straight / greedy / cross × std / prio / num
    selected = ["std_01", "std_02", "prio_01", "num_01", "num_05", "num_07"]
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
                    "best_strategy": dn.get("best_strategy"),
                    "capture_time": round(float(m.get("capture_time", 0.0)), 2) if m else None,
                    "min_pair_dist": round(float(m.get("min_pair_dist", 0.0)), 2) if m else None,
                    "worst_min_dist": round(float(w.get("min_pair_dist", 0.0)), 2) if w else None,
                    "sector_gap": round(float(m.get("sector_gap", 0.0)), 1) if m else None,
                    "root_cause": (dn.get("attribution") or {}).get("root_cause") if isinstance(dn.get("attribution"), dict) else None,
                    "solve_s": round(float((res.get("timings_ms") or {}).get("solve", 0.0)) / 1000.0, 2),
                })
            n = len(rows)
            matrix[key] = {
                "fidelity": fid,
                "executor": exc,
                "n": n,
                "pass_rate_pct": _pct(sum(1 for r in rows if r["passed"]), n),
                "captured_rate_pct": _pct(sum(1 for r in rows if r["captured"]), n),
                "collision_free_pct": _pct(sum(1 for r in rows if r["collision_free"]), n),
                "avg_solve_s": round(sum(r["solve_s"] for r in rows) / max(n, 1), 2),
                "strategy_counts": dict(Counter(r["best_strategy"] for r in rows if r["best_strategy"])),
                "rows": rows,
            }
            print(
                f"  [{key:<13s}] pass={matrix[key]['pass_rate_pct']:>5.1f}% | "
                f"cap={matrix[key]['captured_rate_pct']:>5.1f}% | "
                f"col0={matrix[key]['collision_free_pct']:>5.1f}% | "
                f"avg={matrix[key]['avg_solve_s']}s"
            )
    return matrix


def _render_report(out):
    now = datetime.datetime.now().strftime("%Y-%m-%d %H:%M:%S")
    ood = out["ood_blind"]
    rep = out["repair_recovery"]
    clm = out["closed_loop_matrix"]

    lines = [
        "# P1 进阶实验报告：OOD 盲测泛化 + 自修复恢复率 + `pid_aw_lpf` 高预算闭环矩阵",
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
        "| 配置（保真度 / 执行器） | 用例数 | 全约束达标率 | 捕获率 | 全种子零碰撞率 | 均摊求解耗时 | 胜出策略分布 |",
        "| :--- | :---: | :---: | :---: | :---: | :---: | :--- |",
    ]
    for key in ("B2_ideal", "B2_pid_aw_lpf", "B3_ideal", "B3_pid_aw_lpf"):
        m = clm[key]
        lines.append(
            f"| **{m['fidelity']} / `{m['executor']}`** | {m['n']} | **{m['pass_rate_pct']}%** | "
            f"{m['captured_rate_pct']}% | **{m['collision_free_pct']}%** | {m['avg_solve_s']} s | `{m['strategy_counts']}` |"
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
    print("[P1 Experiments] OOD 36-Case Blind + Repair Recovery + B2/B3 × ideal/pid_aw_lpf")
    print("=" * 84)

    print("[1/3] 运行 36 条 OOD 未见盲测集（B2 & B3）+ 4 组两轮澄清...")
    ood = _run_ood_blind(cals)
    print(f"  OOD B2 acc={ood['by_env']['B2']['acc_pct']}% (FCR={ood['by_env']['B2']['fcr_pct']}%) | "
          f"B3 acc={ood['by_env']['B3']['acc_pct']}% (FCR={ood['by_env']['B3']['fcr_pct']}%) | "
          f"两轮澄清={ood['clarify_pairs']['passed']}/{ood['clarify_pairs']['n']}")

    print("[2/3] 运行 Tier-1 证伪 -> 1 轮 DeepSeek 定向自修复恢复率实验...")
    rep = _run_repair_recovery(cals["B2"])
    print(f"  抓出={rep['total_caught']}/{rep['total_faults']} ({rep['catch_pct']}%) | "
          f"1轮自修复恢复={rep['total_recovered']}/{rep['total_caught']} ({rep['recovery_pct']}%)")

    print("[3/3] 运行 B2/B3 × ideal/pid_aw_lpf 闭环对照矩阵（budget=25 + search_failure 自动重试）...")
    clm = _run_closed_loop_matrix()

    wall_s = round(time.perf_counter() - t0, 2)
    out = {
        "meta": {"wall_s": wall_s},
        "ood_blind": ood,
        "repair_recovery": rep,
        "closed_loop_matrix": clm,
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
