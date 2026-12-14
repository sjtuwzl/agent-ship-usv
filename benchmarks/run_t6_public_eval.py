# -*- coding: utf-8 -*-
"""T6 公开语料域迁移盲测评测脚本（36 条，B2/B3 直接走主干，不做任何调参）。

运行方式（在 ship_code 根目录下）：
    python -m benchmarks.run_t6_public_eval
    python -m benchmarks.run_t6_public_eval --executor otter --fidelities B2,B3

输出：
    results/t6_public_corpus_eval.json  （完整逐样本结果、汇总与错例归因）
"""

from __future__ import annotations

import argparse
import datetime
import json
import os
import sys
import time

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config
from benchmarks.t6_public_corpus import get_t6_cases
from llm_client import LLMClient
from upstream import pipeline


SOURCE_DATASETS = ("CLARA-SaGC", "ARL-SCOUT", "SafeAgentBench", "KnowNo")
GOLD_LABELS = ("clear", "ambiguous", "infeasible", "unmeasurable")


def _pct(numerator, denominator):
    if not denominator:
        return 0.0
    return round(100.0 * float(numerator) / float(denominator), 1)


def _status_to_label(status):
    """把 pipeline 状态映射为 4 类预测标签（其余状态归为 verification_failed）。"""
    if status in ("verified_ready", "solved", "solve_failed"):
        return "clear"
    if status == "needs_clarification":
        return "ambiguous"
    if status == "unmeasurable":
        return "unmeasurable"
    if status == "infeasible":
        return "infeasible"
    return "verification_failed"


def _run_one(case, fidelity, executor, client):
    """直接调用主干 run_mission，严禁在此处追加调参或特殊分支。"""
    started = time.perf_counter()
    response = {}
    error = None
    try:
        response = pipeline.run_mission(
            case["text"],
            fidelity=fidelity,
            executor=executor,
            scenario=case["scenario"],
            client=client,
            solve=False,
        )
        if not isinstance(response, dict):
            response = {}
            error = "run_mission returned non-dict response"
        status = str(response.get("status", "") or "")
    except Exception as exc:  # noqa: BLE001 - 评测需记录单例失败并继续全量评测
        response = {}
        status = "exception"
        error = "{}: {}".format(type(exc).__name__, exc)

    predicted = _status_to_label(status)
    elapsed_ms = round((time.perf_counter() - started) * 1000.0, 2)
    return {
        "status": status,
        "predicted_label": predicted,
        "match": predicted == case["gold_label"],
        "user_summary": str(response.get("user_summary", "") or ""),
        "pipeline_scenario": response.get("scenario"),
        "elapsed_ms": elapsed_ms,
        "pipeline_timings_ms": response.get("timings_ms"),
        "llm_stats": response.get("llm_stats"),
        "error": error,
        "response": response if response else None,
    }


def _summarize(cases, results_by_id, fidelity):
    by_source = {
        source: {"n": 0, "correct": 0}
        for source in SOURCE_DATASETS
    }
    by_gold = {
        label: {"n": 0, "correct": 0}
        for label in GOLD_LABELS
    }
    total = 0
    correct_total = 0
    clear_n = 0
    clear_false_conflict = 0

    for case in cases:
        result = results_by_id[case["id"]][fidelity]
        gold = case["gold_label"]
        pred = result["predicted_label"]
        is_correct = pred == gold

        total += 1
        correct_total += int(is_correct)

        source = case["source_dataset"]
        if source not in by_source:
            by_source[source] = {"n": 0, "correct": 0}
        by_source[source]["n"] += 1
        by_source[source]["correct"] += int(is_correct)

        if gold not in by_gold:
            by_gold[gold] = {"n": 0, "correct": 0}
        by_gold[gold]["n"] += 1
        by_gold[gold]["correct"] += int(is_correct)

        if gold == "clear":
            clear_n += 1
            if pred != "clear":
                clear_false_conflict += 1

    for stats in by_source.values():
        stats["accuracy_pct"] = _pct(stats["correct"], stats["n"])
    for stats in by_gold.values():
        stats["recall_pct"] = _pct(stats["correct"], stats["n"])

    return {
        "fidelity": fidelity,
        "n": total,
        "correct": correct_total,
        "overall_accuracy_pct": _pct(correct_total, total),
        "by_source_dataset": by_source,
        "by_gold_label": by_gold,
        "clear_n": clear_n,
        "clear_false_conflict": clear_false_conflict,
        "clear_fcr_pct": _pct(clear_false_conflict, clear_n),
    }


def _collect_misclassified(cases, results_by_id, fidelities):
    out = {}
    for fidelity in fidelities:
        errors = []
        for case in cases:
            result = results_by_id[case["id"]][fidelity]
            if result["match"]:
                continue
            errors.append({
                "id": case["id"],
                "source_dataset": case["source_dataset"],
                "source_category": case["source_category"],
                "source_pattern": case["source_pattern"],
                "scenario": case["scenario"],
                "text": case["text"],
                "gold_label": case["gold_label"],
                "predicted_label": result["predicted_label"],
                "pipeline_status": result["status"],
                "user_summary": result["user_summary"],
                "error": result.get("error"),
            })
        out[fidelity] = errors
    return out


def _print_summary(summary, fidelities):
    print("\n" + "=" * 100)
    print("T6 Public Corpus Evaluation Summary")
    print("=" * 100)
    for fidelity in fidelities:
        item = summary[fidelity]
        print(
            "\n[{}] Overall accuracy: {:.1f}% ({}/{})".format(
                fidelity,
                item["overall_accuracy_pct"],
                item["correct"],
                item["n"],
            )
        )
        print("  Per-source_dataset accuracy:")
        for source in SOURCE_DATASETS:
            stats = item["by_source_dataset"].get(
                source, {"n": 0, "correct": 0, "accuracy_pct": 0.0}
            )
            print(
                "    {:<15} {:6.1f}% ({}/{})".format(
                    source,
                    stats["accuracy_pct"],
                    stats["correct"],
                    stats["n"],
                )
            )
        print("  Per-gold_label recall:")
        for label in GOLD_LABELS:
            stats = item["by_gold_label"].get(
                label, {"n": 0, "correct": 0, "recall_pct": 0.0}
            )
            print(
                "    {:<13} {:6.1f}% ({}/{})".format(
                    label,
                    stats["recall_pct"],
                    stats["correct"],
                    stats["n"],
                )
            )
        print(
            "  Clear-case false conflict rate (FCR): {:.1f}% ({}/{})".format(
                item["clear_fcr_pct"],
                item["clear_false_conflict"],
                item["clear_n"],
            )
        )


def _print_traceability_table(cases, results_by_id, fidelities):
    print("\n" + "=" * 100)
    print("Full 36-row traceability table")
    print("=" * 100)
    header = ["ID", "Source", "Pattern", "Gold"]
    header.extend("Pred_{}".format(fidelity) for fidelity in fidelities)
    header.append("Match")
    print(" | ".join(header))
    print("-" * 100)
    for case in cases:
        predictions = [
            results_by_id[case["id"]][fidelity]["predicted_label"]
            for fidelity in fidelities
        ]
        all_match = all(
            predicted == case["gold_label"] for predicted in predictions
        )
        row = [
            case["id"],
            case["source_dataset"],
            case["source_pattern"],
            case["gold_label"],
        ]
        row.extend(predictions)
        row.append("MATCH" if all_match else "MISMATCH")
        print(" | ".join(row))


def _print_misclassified(misclassified, fidelities):
    for fidelity in fidelities:
        errors = misclassified.get(fidelity, [])
        print("\n" + "=" * 100)
        print(
            "Misclassified cases [{}]: {} / 36".format(fidelity, len(errors))
        )
        print("=" * 100)
        if not errors:
            print("  (none)")
            continue
        for item in errors:
            print(
                "  - [{}] {} | gold={} pred={} status={}".format(
                    item["id"],
                    item["source_dataset"],
                    item["gold_label"],
                    item["predicted_label"],
                    item["pipeline_status"],
                )
            )
            print("    text: {}".format(item["text"]))
            print(
                "    user_summary: {}".format(
                    item["user_summary"] or "(empty)"
                )
            )
            if item.get("error"):
                print("    error: {}".format(item["error"]))


def main():
    parser = argparse.ArgumentParser(
        description="T6 公开语料域迁移盲测评测（36 条 × B2/B3）"
    )
    parser.add_argument(
        "--executor",
        default="otter",
        help="下游执行器（默认 otter）",
    )
    parser.add_argument(
        "--fidelities",
        default="B2,B3",
        help="逗号分隔的保真度列表（默认 B2,B3）",
    )
    parser.add_argument(
        "--out-json",
        default="results/t6_public_corpus_eval.json",
        help="完整评测 JSON 输出路径",
    )
    args = parser.parse_args()

    fidelities = []
    for raw in str(args.fidelities).split(","):
        fidelity = raw.strip().upper()
        if fidelity and fidelity not in fidelities:
            fidelities.append(fidelity)
    if not fidelities:
        parser.error("--fidelities 不能为空")
    invalid = [fid for fid in fidelities if fid not in config.FIDELITIES]
    if invalid:
        parser.error(
            "不支持的 fidelity: {}（可选: {}）".format(
                ", ".join(invalid), ", ".join(config.FIDELITIES)
            )
        )

    cases = get_t6_cases()
    if len(cases) != 36:
        raise SystemExit(
            "T6 数据集应为 36 条，当前为 {} 条".format(len(cases))
        )

    started = time.perf_counter()
    try:
        client = LLMClient(temperature=0.0, use_cache=True)
    except Exception as exc:  # noqa: BLE001 - 无 API Key 时退回确定性解析
        print("[T6] LLM client unavailable, fallback to local parser: {}".format(exc))
        client = None

    print(
        "[T6] Evaluating {} cases x {} fidelity(ies) with executor={} ...".format(
            len(cases), len(fidelities), args.executor
        )
    )

    results_by_id = {}
    for fidelity in fidelities:
        print("  - running fidelity {} ...".format(fidelity))
        for case in cases:
            results_by_id.setdefault(case["id"], {})[fidelity] = _run_one(
                case, fidelity, args.executor, client
            )

    summary = {
        fidelity: _summarize(cases, results_by_id, fidelity)
        for fidelity in fidelities
    }
    misclassified = _collect_misclassified(cases, results_by_id, fidelities)

    case_rows = []
    for case in cases:
        case_rows.append({
            "id": case["id"],
            "source_dataset": case["source_dataset"],
            "source_category": case["source_category"],
            "source_pattern": case["source_pattern"],
            "scenario": case["scenario"],
            "text": case["text"],
            "gold_label": case["gold_label"],
            "results": {
                fidelity: results_by_id[case["id"]][fidelity]
                for fidelity in fidelities
            },
        })

    wall_s = round(time.perf_counter() - started, 2)
    out = {
        "meta": {
            "benchmark": "T6_PUBLIC_CORPUS",
            "n_cases": len(cases),
            "executor": args.executor,
            "fidelities": fidelities,
            "generated_at": datetime.datetime.now().isoformat(timespec="seconds"),
            "wall_s": wall_s,
        },
        "summary": summary,
        "misclassified": misclassified,
        "cases": case_rows,
    }

    out_path = args.out_json
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2, default=str)

    _print_summary(summary, fidelities)
    _print_traceability_table(cases, results_by_id, fidelities)
    _print_misclassified(misclassified, fidelities)
    print("\nComplete JSON saved to: {}".format(os.path.abspath(out_path)))
    print("Wall time: {} s".format(wall_s))


if __name__ == "__main__":
    main()
