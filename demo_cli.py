# -*- coding: utf-8 -*-
"""命令行演示入口：输入自由中文围捕任务，完整走通上游主干与下游闭环仿真。"""

from __future__ import annotations

import argparse
import json
import sys

from upstream.pipeline import run_mission


def _line():
    return "-" * 68


def _title(text):
    print("\n" + _line())
    print(text)
    print(_line())


def _dump(value):
    try:
        return json.dumps(value, ensure_ascii=False, default=str)
    except (TypeError, ValueError):
        return str(value)


def _print_parse(response):
    parsed = response.get("parse") or {}
    _title("① 语义解析")
    print("状态        : {}".format(parsed.get("status")))
    print("场景        : {}（来源：{}）".format(
        parsed.get("scenario"), parsed.get("scenario_source")))
    if parsed.get("clarification_question"):
        print("澄清问题    : {}".format(parsed.get("clarification_question")))
    semantic = parsed.get("semantic_spec") or {}
    constraints = semantic.get("constraints") or []
    if constraints:
        print("硬约束      :")
        for item in constraints:
            print("  - {} {} {}（{}）".format(
                item.get("metric"), item.get("dir"), item.get("threshold"),
                item.get("level")))
    else:
        print("硬约束      : 无")
    if semantic.get("priority"):
        print("优先级      : {}".format(" > ".join(semantic["priority"])))
    if semantic.get("unmeasurable"):
        print("不可测要求  :")
        for item in semantic["unmeasurable"]:
            if isinstance(item, dict):
                print("  - {}".format(item.get("raw_text")))
            else:
                print("  - {}".format(item))


def _print_grounding(response):
    grounding = response.get("grounding")
    if not grounding:
        return
    _title("② 标定落地与静态门控")
    print("状态        : {}（feasible={}）".format(
        grounding.get("status"), grounding.get("feasible")))
    thresholds = grounding.get("thresholds") or {}
    if thresholds:
        print("生效阈值    : {}".format(_dump(thresholds)))
    report = grounding.get("static_report") or {}
    print("可行样本    : {} / {}（联合命中率 {}）".format(
        report.get("joint_hits"), report.get("total_feasible_samples"),
        report.get("joint_rate")))
    if grounding.get("gap_summary"):
        print("缺口说明    : {}".format(grounding.get("gap_summary")))


def _print_verification(response):
    verification = response.get("verification")
    if not verification:
        return
    _title("③ 两级语义验证")
    gate = verification.get("binding_gate") or {}
    print("Binding Gate: consistent={}，mismatches={}".format(
        gate.get("consistent"), _dump(gate.get("mismatches"))))
    tier1 = verification.get("tier1_report") or {}
    print("Tier-1      : {}（证伪类别：{}）".format(
        "PASS" if not tier1.get("flagged") else "FLAGGED",
        "、".join(tier1.get("convicting_classes") or []) or "无"))
    if tier1.get("convictions"):
        for item in tier1["convictions"]:
            print("  - [{}] {}".format(item.get("class"), item.get("detail")))
    print("定向修复    : {}".format("是" if verification.get("repaired") else "否"))
    if verification.get("tier2_advisory"):
        print("Tier-2 建议 : {}".format(_dump(verification["tier2_advisory"])))


def _print_card(response):
    card = response.get("confirmation_card")
    if card:
        _title("④ 确认卡")
        print(card)


def _print_downstream(response):
    downstream = response.get("downstream")
    if not downstream:
        return
    _title("⑤ 下游闭环求解")
    print("是否通过    : {}".format(downstream.get("passed")))
    print("最优策略    : {}".format(downstream.get("best_strategy")))
    if downstream.get("best_params"):
        print("最优参数    : {}".format(_dump(downstream.get("best_params"))))
    metrics = downstream.get("metrics") or {}
    if metrics:
        print("实测指标    :")
        for key, value in metrics.items():
            print("  - {} = {}".format(key, value))
    if downstream.get("per_seed"):
        print("逐种子      : {}".format(_dump(downstream.get("per_seed"))))
    if downstream.get("violations"):
        print("残余违约    : {}".format(_dump(downstream.get("violations"))))
    attribution = downstream.get("attribution")
    if attribution:
        print("归因建议    : {}".format(_dump(attribution)))
    if downstream.get("error"):
        print("求解异常    : {}".format(downstream.get("error")))


def _print_summary(response):
    _title("⑥ 结果摘要")
    print("总体状态    : {}（{}）".format(
        response.get("status"), response.get("scenario")))
    print("说明        : {}".format(response.get("user_summary")))
    timings = response.get("timings_ms") or {}
    print("耗时(ms)    : {}".format(_dump(timings)))


def _run_once(text, args, seeds):
    response = run_mission(
        text,
        fidelity=args.fidelity,
        executor=args.executor,
        scenario=args.scenario,
        solve=not args.no_solve,
        bo_budget=args.budget,
        eval_seeds=seeds,
        enable_tier2_judge=False,
        default_scenario="straight",
    )
    print("\n任务：{}".format(text))
    _print_parse(response)
    _print_grounding(response)
    _print_verification(response)
    _print_card(response)
    _print_downstream(response)
    _print_summary(response)
    return response


def _parse_seeds(text):
    seeds = []
    for piece in str(text or "").replace(";", ",").split(","):
        piece = piece.strip()
        if not piece:
            continue
        try:
            seeds.append(int(piece))
        except ValueError:
            continue
    return tuple(seeds) if seeds else (0, 1, 2)


def _build_parser():
    cli = argparse.ArgumentParser(
        description="USV 协同围捕端到端演示：自由中文任务 -> 解析 -> 门控 -> 验证 -> 求解")
    cli.add_argument("mission", nargs="?", default=None,
                     help="单次执行一句自由中文任务")
    cli.add_argument("--fidelity", choices=("B2", "B3"), default="B2",
                     help="标定保真度")
    cli.add_argument("--executor", choices=("ideal", "pid_aw_lpf"),
                     default="ideal", help="底层执行器")
    cli.add_argument("--scenario", default=None,
                     help="显式指定场景（straight / greedy / cross）")
    cli.add_argument("--budget", type=int, default=12, help="下游优化预算")
    cli.add_argument("--seeds", default="0,1,2", help="评估种子，逗号分隔")
    cli.add_argument("--no-solve", action="store_true",
                     help="只做上游认证，不执行下游求解")
    cli.add_argument("--interactive", action="store_true",
                     help="进入交互式多轮输入")
    return cli


def main():
    args = _build_parser().parse_args()
    seeds = _parse_seeds(args.seeds)

    if args.mission:
        _run_once(args.mission, args, seeds)
        if not args.interactive:
            return 0

    if args.interactive:
        print("进入交互模式。输入任务后回车执行；输入 exit / quit / 退出 结束。")
        while True:
            try:
                text = input("\nUSV 任务> ").strip()
            except (EOFError, KeyboardInterrupt):
                print()
                break
            if not text:
                continue
            if text.lower() in ("exit", "quit", "q") or text == "退出":
                break
            try:
                _run_once(text, args, seeds)
            except Exception as exc:
                print("执行失败：{}".format(exc), file=sys.stderr)
        return 0

    if not args.mission:
        _build_parser().print_help()
    return 0


if __name__ == "__main__":
    sys.exit(main())
