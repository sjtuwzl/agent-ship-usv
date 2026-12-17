# -*- coding: utf-8 -*-
"""T7-HumanBlind 外部人工盲测评测脚本。

读取外部同学按《T7_外部真盲测出题指南.md》编写的 CSV / JSON 盲测集，
在完全冻结的主干上逐条运行一次，不做任何调参，并汇报准确率、Wilson
95% 置信区间、clear 类误冲突率（FCR）、分类召回率与标注一致性 kappa。

运行方式（在 ship_code 根目录下）：
    python -m benchmarks.run_t7_human_blind --input path/to/human_blind.csv
    python -m benchmarks.run_t7_human_blind --input path/to/human_blind.json \
        --executor otter --fidelities B2,B3
"""

from __future__ import annotations

import argparse
import csv
import datetime
import json
import math
import os
import sys
import time
from collections import Counter

_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT not in sys.path:
    sys.path.insert(0, _ROOT)

import config
from llm_client import LLMClient
from upstream import pipeline


REQUIRED_FIELDS = ("id", "author", "scenario", "gold_label", "text")
GOLD_LABELS = ("clear", "ambiguous", "infeasible", "unmeasurable")


def _clean(value):
    if value is None:
        return ""
    return str(value).strip()


def _normalize_case(raw_case, index, source):
    if not isinstance(raw_case, dict):
        raise ValueError(
            "{} 第 {} 条记录不是 JSON 对象/CSV 行".format(source, index)
        )

    missing = [field for field in REQUIRED_FIELDS if field not in raw_case]
    if missing:
        raise ValueError(
            "{} 第 {} 条记录缺少字段: {}".format(
                source, index, ", ".join(missing)
            )
        )

    case = {}
    for field in REQUIRED_FIELDS:
        value = _clean(raw_case.get(field))
        if not value:
            raise ValueError(
                "{} 第 {} 条记录的 {} 字段为空".format(source, index, field)
            )
        case[field] = value

    # 统一标签与场景的大小写，避免外部填写时的首尾空格/大小写差异。
    case["scenario"] = case["scenario"].lower()
    case["gold_label"] = case["gold_label"].lower()

    if "gold_label_2" in raw_case:
        case["gold_label_2"] = _clean(raw_case.get("gold_label_2")).lower()
    return case


def load_human_cases(path):
    """读取 T7 人工盲测 CSV/JSON 文件，返回规范化后的 case 列表。

    CSV 使用 utf-8-sig 读取以兼容 Excel 导出的 BOM；JSON 支持顶层数组，
    以及 {"cases": [...]} / {"items": [...]} / {"data": [...]} 包装格式。
    """
    path = os.fspath(path)
    ext = os.path.splitext(path)[1].lower()
    if ext == ".csv":
        with open(path, "r", encoding="utf-8-sig", newline="") as handle:
            reader = csv.DictReader(handle)
            if reader.fieldnames is None:
                raise ValueError("CSV 文件缺少表头: {}".format(path))
            reader.fieldnames = [
                (name.strip() if isinstance(name, str) else name)
                for name in reader.fieldnames
            ]
            raw_cases = [
                row for row in reader
                if any(_clean(value) for value in row.values())
            ]
    elif ext == ".json":
        with open(path, "r", encoding="utf-8-sig") as handle:
            payload = json.load(handle)
        if isinstance(payload, list):
            raw_cases = payload
        elif isinstance(payload, dict):
            raw_cases = None
            for key in ("cases", "items", "data", "records"):
                value = payload.get(key)
                if isinstance(value, list):
                    raw_cases = value
                    break
            if raw_cases is None:
                raise ValueError(
                    "JSON 文件必须为记录数组，或包含 cases/items/data/records 数组: {}".format(
                        path
                    )
                )
        else:
            raise ValueError("JSON 文件顶层必须是数组或对象: {}".format(path))
    else:
        raise ValueError(
            "不支持的输入文件类型 '{}'（仅支持 .csv/.json）: {}".format(
                ext, path
            )
        )

    cases = [
        _normalize_case(raw_case, index, path)
        for index, raw_case in enumerate(raw_cases, start=1)
    ]
    ids = [case["id"] for case in cases]
    duplicates = sorted(
        case_id for case_id, count in Counter(ids).items() if count > 1
    )
    if duplicates:
        raise ValueError(
            "输入文件中存在重复 id: {}".format(", ".join(duplicates))
        )
    return cases


def cohens_kappa(labels_a, labels_b):
    """计算两位标注者的 Cohen's kappa（完全一致时定义为 1.0）。"""
    left = list(labels_a)
    right = list(labels_b)
    if len(left) != len(right):
        raise ValueError(
            "labels_a 与 labels_b 长度不一致: {} != {}".format(
                len(left), len(right)
            )
        )
    n = len(left)
    if n == 0:
        raise ValueError("Cohen's kappa 需要至少一条标注")

    counts_a = Counter(left)
    counts_b = Counter(right)
    observed = sum(1 for a, b in zip(left, right) if a == b)
    expected_numerator = sum(
        counts_a[label] * counts_b[label]
        for label in set(counts_a) | set(counts_b)
    )
    denominator = n * n - expected_numerator
    if denominator == 0:
        # 双方都只使用同一个类别且完全一致时，kappa 的 0/0 约定为 1.0。
        return 1.0 if observed == n else 0.0

    kappa = float(observed * n - expected_numerator) / float(denominator)
    return max(-1.0, min(1.0, kappa))


def wilson_ci(k, n, z=1.959963984540054):
    """返回比例 k/n 的 Wilson 置信区间，单位为百分数 (lo_pct, hi_pct)。"""
    if n <= 0:
        return (0.0, 0.0)
    if k < 0 or k > n:
        raise ValueError("k 必须在 [0, n] 范围内: k={}, n={}".format(k, n))

    p = float(k) / float(n)
    z2 = z * z
    denominator = 1.0 + z2 / float(n)
    center = (p + z2 / (2.0 * float(n))) / denominator
    margin = (
        z
        * math.sqrt(
            max(
                0.0,
                (p * (1.0 - p) + z2 / (4.0 * float(n))) / float(n),
            )
        )
        / denominator
    )
    lower = max(0.0, center - margin)
    upper = min(1.0, center + margin)
    return (lower * 100.0, upper * 100.0)


def _pct(numerator, denominator, digits=2):
    if not denominator:
        return 0.0
    return round(100.0 * float(numerator) / float(denominator), digits)


def _rounded_ci(k, n):
    lower, upper = wilson_ci(k, n)
    return [round(lower, 2), round(upper, 2)]


def _status_to_label(status):
    """把 pipeline 状态映射为 4 类标签（异常/未知状态归为 verification_failed）。"""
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
    """直接调用主干 run_mission 一次，不追加任何调参或特殊分支。"""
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
            error = "run_mission returned non-dict response"
            response = {}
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
        predicted = result["predicted_label"]
        is_correct = predicted == gold

        total += 1
        correct_total += int(is_correct)

        if gold not in by_gold:
            by_gold[gold] = {"n": 0, "correct": 0}
        by_gold[gold]["n"] += 1
        by_gold[gold]["correct"] += int(is_correct)

        if gold == "clear":
            clear_n += 1
            if predicted != "clear":
                clear_false_conflict += 1

    for stats in by_gold.values():
        stats["recall_pct"] = _pct(stats["correct"], stats["n"])
        stats["recall_wilson_95ci_pct"] = _rounded_ci(
            stats["correct"], stats["n"]
        )

    return {
        "fidelity": fidelity,
        "n": total,
        "correct": correct_total,
        "overall_accuracy_pct": _pct(correct_total, total),
        "overall_accuracy_wilson_95ci_pct": _rounded_ci(
            correct_total, total
        ),
        "by_gold_label": by_gold,
        "clear_n": clear_n,
        "clear_false_conflict": clear_false_conflict,
        "clear_fcr_pct": _pct(clear_false_conflict, clear_n),
        "clear_fcr_wilson_95ci_pct": _rounded_ci(
            clear_false_conflict, clear_n
        ),
    }


def _collect_errors(cases, results_by_id, fidelities):
    out = {}
    for fidelity in fidelities:
        errors = []
        for case in cases:
            result = results_by_id[case["id"]][fidelity]
            if result["match"] and not result.get("error"):
                continue
            item = {
                "id": case["id"],
                "author": case["author"],
                "scenario": case["scenario"],
                "text": case["text"],
                "gold_label": case["gold_label"],
                "predicted_label": result["predicted_label"],
                "pipeline_status": result["status"],
                "match": result["match"],
                "user_summary": result["user_summary"],
                "elapsed_ms": result["elapsed_ms"],
                "error": result.get("error"),
            }
            if "gold_label_2" in case:
                item["gold_label_2"] = case["gold_label_2"]
            errors.append(item)
        out[fidelity] = errors
    return out


def _paired_labels(cases):
    labels_a = []
    labels_b = []
    for case in cases:
        second = _clean(case.get("gold_label_2", "")).lower()
        if second:
            labels_a.append(case["gold_label"])
            labels_b.append(second)
    return labels_a, labels_b


def _print_summary(summary, inter_annotator, fidelities):
    print("\n" + "=" * 100)
    print("T7-HumanBlind External Blind Evaluation Summary")
    print("=" * 100)

    if inter_annotator["available"]:
        print(
            "\nInter-annotator agreement (gold_label vs gold_label_2): "
            "Cohen's kappa = {:.4f} (n={})".format(
                inter_annotator["cohens_kappa"],
                inter_annotator["n_paired"],
            )
        )
    else:
        print(
            "\nInter-annotator agreement: unavailable "
            "(no non-empty gold_label_2)"
        )

    for fidelity in fidelities:
        item = summary[fidelity]
        accuracy_ci = item["overall_accuracy_wilson_95ci_pct"]
        fcr_ci = item["clear_fcr_wilson_95ci_pct"]
        print(
            "\n[{}] Overall accuracy: {:.2f}% ({}/{}) | "
            "Wilson 95% CI: [{:.2f}%, {:.2f}%]".format(
                fidelity,
                item["overall_accuracy_pct"],
                item["correct"],
                item["n"],
                accuracy_ci[0],
                accuracy_ci[1],
            )
        )
        print(
            "  Clear-case false conflict rate (FCR): {:.2f}% ({}/{}) | "
            "Wilson 95% CI: [{:.2f}%, {:.2f}%]".format(
                item["clear_fcr_pct"],
                item["clear_false_conflict"],
                item["clear_n"],
                fcr_ci[0],
                fcr_ci[1],
            )
        )
        print("  Per-gold_label recall:")
        for label in GOLD_LABELS:
            stats = item["by_gold_label"].get(
                label,
                {
                    "n": 0,
                    "correct": 0,
                    "recall_pct": 0.0,
                    "recall_wilson_95ci_pct": [0.0, 0.0],
                },
            )
            recall_ci = stats["recall_wilson_95ci_pct"]
            print(
                "    {:<13} {:6.2f}% ({}/{}) | Wilson 95% CI: "
                "[{:.2f}%, {:.2f}%]".format(
                    label,
                    stats["recall_pct"],
                    stats["correct"],
                    stats["n"],
                    recall_ci[0],
                    recall_ci[1],
                )
            )


def _print_case_table(cases, results_by_id, fidelities):
    print("\n" + "=" * 100)
    print("Full per-case traceability table")
    print("=" * 100)
    header = ["ID", "Author", "Scenario", "Gold"]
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
            case["author"],
            case["scenario"],
            case["gold_label"],
        ]
        row.extend(predictions)
        row.append("MATCH" if all_match else "MISMATCH")
        print(" | ".join(row))


def _print_errors(errors_by_fidelity, fidelities, n_cases):
    for fidelity in fidelities:
        errors = errors_by_fidelity.get(fidelity, [])
        print("\n" + "=" * 100)
        print(
            "Full per-case error log [{}]: {} / {}".format(
                fidelity, len(errors), n_cases
            )
        )
        print("=" * 100)
        if not errors:
            print("  (none)")
            continue
        for item in errors:
            print(
                "  - [{}] author={} scenario={} | gold={} pred={} status={}".format(
                    item["id"],
                    item["author"],
                    item["scenario"],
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
        description="T7-HumanBlind 外部人工盲测评测（冻结主干，不做调参）"
    )
    parser.add_argument(
        "--input",
        required=True,
        help="外部人工盲测 CSV/JSON 文件路径",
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
        default="results/t7_human_blind_eval.json",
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

    cases = load_human_cases(args.input)
    if not cases:
        raise SystemExit("输入盲测文件没有可用样本: {}".format(args.input))

    started = time.perf_counter()
    try:
        client = LLMClient(temperature=0.0, use_cache=True)
    except Exception as exc:  # noqa: BLE001 - 无 API Key 时退回确定性解析
        print(
            "[T7] LLM client unavailable, fallback to local parser: {}".format(
                exc
            )
        )
        client = None

    print(
        "[T7] Evaluating {} human-written cases x {} fidelity(ies) "
        "with executor={} ...".format(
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
    errors_by_fidelity = _collect_errors(
        cases, results_by_id, fidelities
    )

    labels_a, labels_b = _paired_labels(cases)
    if labels_a:
        inter_annotator = {
            "available": True,
            "n_paired": len(labels_a),
            "cohens_kappa": cohens_kappa(labels_a, labels_b),
        }
    else:
        inter_annotator = {
            "available": False,
            "n_paired": 0,
            "cohens_kappa": None,
        }

    case_rows = []
    for case in cases:
        row = {
            "id": case["id"],
            "author": case["author"],
            "scenario": case["scenario"],
            "text": case["text"],
            "gold_label": case["gold_label"],
            "results": {
                fidelity: results_by_id[case["id"]][fidelity]
                for fidelity in fidelities
            },
        }
        if "gold_label_2" in case:
            row["gold_label_2"] = case["gold_label_2"]
        case_rows.append(row)

    wall_s = round(time.perf_counter() - started, 2)
    out = {
        "meta": {
            "benchmark": "T7_HUMAN_BLIND",
            "input": os.path.abspath(args.input),
            "n_cases": len(cases),
            "authors": sorted({case["author"] for case in cases}),
            "executor": args.executor,
            "fidelities": fidelities,
            "generated_at": datetime.datetime.now().isoformat(
                timespec="seconds"
            ),
            "wall_s": wall_s,
        },
        "summary": summary,
        "inter_annotator": inter_annotator,
        "errors": errors_by_fidelity,
        "cases": case_rows,
    }

    out_path = args.out_json
    parent = os.path.dirname(os.path.abspath(out_path))
    os.makedirs(parent, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as handle:
        json.dump(out, handle, ensure_ascii=False, indent=2, default=str)

    _print_summary(summary, inter_annotator, fidelities)
    _print_case_table(cases, results_by_id, fidelities)
    _print_errors(errors_by_fidelity, fidelities, len(cases))
    print("\nComplete JSON saved to: {}".format(os.path.abspath(out_path)))
    print("Wall time: {} s".format(wall_s))


if __name__ == "__main__":
    main()
