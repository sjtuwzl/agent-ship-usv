# -*- coding: utf-8 -*-
"""命令行交互演示入口：自由中文围捕任务 -> 解析 -> 标定门控 -> 两级证伪 -> 下游闭环求解。"""

from __future__ import annotations

import argparse
import json
import sys

import config
from sandbox import allocator as sb_allocator
from sandbox import map_spec as sb_map_spec
from sandbox import planner as sb_planner
from upstream.pipeline import run_mission
from upstream.refiner import refine_mission, rollback_spec_state

_CN_NAME = {
    "capture_time": "捕获时间",
    "min_pair_dist": "最小安全间距",
    "sector_gap": "扇区角间隙",
    "path_length": "总航程",
    "collision_steps": "碰撞步数",
    "thrust_peak": "推力峰值",
    "turn_time": "转向时间",
}

_UNIT = {
    "capture_time": "s",
    "min_pair_dist": "m",
    "sector_gap": "deg",
    "path_length": "m",
    "collision_steps": "steps",
    "thrust_peak": "deg",
    "turn_time": "s",
}

_STATUS_BADGE = {
    "solved": "[PASS] 求解通过",
    "solve_failed": "[WARN] 上游通过但闭环未达标",
    "verified_ready": "[OK] 上游认证通过（未运行求解）",
    "infeasible": "[BLOCK] 物理不可行（标定门控拦截）",
    "unmeasurable": "[BLOCK] 包含不可测要求（显式拒识）",
    "needs_clarification": "[ASK] 任务存在歧义（需用户澄清）",
    "verification_failed": "[BLOCK] Tier-1 证伪未通过",
}

_EXAMPLES = [
    ("B2 常规多目标（贪心躲避 + 优先级 + 防撞）",
     "目标会主动贪心躲避，要求七十秒内抓住，队形尽量铺开，安全间距第一，千万别撞船"),
    ("B2/B3 跨环境物理边界（切换 /env B3 看拦截效果）",
     "目标直线逃跑，90秒内抓住，但艇间最小安全间距全程不能低于8.5米"),
    ("不可测物理概念拒识（防大模型偷换代理）",
     "要求静音航行，水下噪声不能超过80分贝，同时尽快合围"),
    ("歧义指令主动澄清",
     "就按上次咱们商量好的老方案抓吧"),
    ("中文单位换算 + 横穿场景",
     "目标从侧面横穿过来，一分半钟内拿下就行，尽量省点油，间距别小于4米"),
]


def _bar(char="-", width=72):
    return char * width


def _title(text):
    print("\n" + _bar("-"))
    print(text)
    print(_bar("-"))


def _fmt_num(val, digits=2):
    if val is None:
        return "-"
    try:
        f = float(val)
    except (TypeError, ValueError):
        return str(val)
    if abs(f - round(f)) < 1e-6:
        return str(int(round(f)))
    return f"{f:.{digits}f}".rstrip("0").rstrip(".")


def _fmt_ms(ms):
    try:
        v = float(ms)
    except (TypeError, ValueError):
        return "-"
    if v >= 1000.0:
        return f"{v / 1000.0:.2f} s"
    return f"{v:.1f} ms"


def _fmt_metric(metric, val):
    u = _UNIT.get(metric, "")
    return f"{_fmt_num(val)} {u}".strip()


def _cn(metric):
    name = _CN_NAME.get(metric)
    return f"{name}({metric})" if name else str(metric)


def _print_parse(response):
    parsed = response.get("parse") or {}
    _title("① 语义解析（场景识别 + 标定解耦分类）")
    print(f"  分类状态  : {parsed.get('status')}")
    print(f"  目标场景  : {parsed.get('scenario')}（来源：{parsed.get('scenario_source')}）")
    if parsed.get("reason"):
        print(f"  解析说明  : {parsed.get('reason')}")
    if parsed.get("clarification_question"):
        print(f"  澄清追问  : {parsed.get('clarification_question')}")

    semantic = parsed.get("semantic_spec") or {}
    constraints = semantic.get("constraints") or []
    user_nums = semantic.get("user_numbers") or {}
    if constraints:
        print("  抽取约束  :")
        for item in constraints:
            m = item.get("metric")
            d = item.get("dir", "<=")
            sym = "≤" if str(d).startswith("<") else "≥"
            thr = item.get("threshold")
            if thr is None and m in user_nums:
                thr = user_nums[m]
            lvl = item.get("level") or "medium"
            if thr is not None:
                print(f"    - {_cn(m)} {sym} {_fmt_metric(m, thr)}（显式数值 / 等级 {lvl}）")
            else:
                print(f"    - {_cn(m)}（定性等级：{lvl}，待标定落地）")
    else:
        print("  抽取约束  : 无")

    if semantic.get("priority"):
        prio_str = " > ".join(_cn(m) for m in semantic["priority"])
        print(f"  优先级序  : {prio_str}")
    if semantic.get("hard_no_collision"):
        print("  碰撞硬约束: 禁止碰撞（collision_steps ≤ 0）")
    if semantic.get("unmeasurable"):
        cues = []
        for item in semantic["unmeasurable"]:
            cues.append(item.get("raw_text") if isinstance(item, dict) else str(item))
        print("  不可测项  : " + "；".join(c for c in cues if c))


def _print_grounding(response):
    grounding = response.get("grounding")
    if not grounding:
        return
    _title("② 标定落地与静态物理门控")
    ok_tag = "可行" if grounding.get("feasible") else "不可行"
    print(f"  门控结果  : {grounding.get('status')}（{ok_tag}）")
    thresholds = grounding.get("thresholds") or {}
    if thresholds:
        parts = []
        for m, v in thresholds.items():
            better = (config.PREDICATE_CATALOG.get(m) or {}).get("better", "min")
            sym = "≤" if better == "min" else "≥"
            parts.append(f"{_CN_NAME.get(m, m)} {sym} {_fmt_metric(m, v)}")
        print("  落地阈值  : " + " ｜ ".join(parts))
    report = grounding.get("static_report") or {}
    hits = report.get("joint_hits")
    tot = report.get("total_feasible_samples")
    rate = report.get("joint_rate")
    if hits is not None and tot is not None:
        pct = f"{float(rate) * 100.0:.1f}%" if rate is not None else "-"
        hint = report.get("best_strategy_hint")
        hint_str = f"，推荐起步策略：{hint}" if hint else ""
        print(f"  标定样本  : {hits} / {tot} 联合命中（{pct}{hint_str}）")
    if grounding.get("gap_summary"):
        print(f"  缺口诊断  : {grounding.get('gap_summary')}")


def _print_verification(response):
    verification = response.get("verification")
    if not verification:
        return
    _title("③ 两级语义防线（Binding Gate + Tier-1 证伪电池）")
    gate = verification.get("binding_gate") or {}
    mismatches = gate.get("mismatches") or []
    gate_txt = "一致（启用硬门控）" if gate.get("consistent") else f"存在 {len(mismatches)} 处绑定偏差（降级核查）"
    print(f"  Binding   : {gate_txt}")
    tier1 = verification.get("tier1_report") or {}
    classes = tier1.get("convicting_classes") or []
    if not tier1.get("flagged"):
        print(f"  Tier-1    : PASS（0 项反证，耗时 {_fmt_ms(tier1.get('ms'))}）")
    else:
        print(f"  Tier-1    : FLAGGED（命中：{'、'.join(classes)}）")
        for item in tier1.get("convictions") or []:
            print(f"    - [{item.get('class')}] {item.get('detail')}")
    if verification.get("repaired"):
        print("  定向修复  : 已触发并完成重验")
    if verification.get("tier2_advisory"):
        adv = verification["tier2_advisory"]
        print(f"  Tier-2建议: faithful={adv.get('faithful')} | {adv.get('reason', '')}")


def _print_card(response):
    card = response.get("confirmation_card")
    if card:
        _title("④ 规约确认卡（确定性中文反译）")
        for line in str(card).splitlines():
            print("  " + line)


def _check_clause_ok(metric, val, thr):
    if val is None or thr is None:
        return ""
    better = (config.PREDICATE_CATALOG.get(metric) or {}).get("better", "min")
    ok = (float(val) <= float(thr) + 1e-6) if better == "min" else (float(val) >= float(thr) - 1e-6)
    return "PASS" if ok else "FAIL"


def _print_downstream(response, verbose=False):
    downstream = response.get("downstream")
    if not downstream:
        return
    _title("⑤ 下游闭环求解与多种子复核")
    passed = bool(downstream.get("passed"))
    print(f"  闭环结论  : {'通过（全部约束达标）' if passed else '未通过（见下方违约与归因）'}")
    print(f"  最优策略  : {downstream.get('best_strategy')}（累计评估 {downstream.get('total_evals', '-')} 次）")

    params = downstream.get("best_params") or {}
    if params:
        p_str = ", ".join(f"{k}={_fmt_num(v, 3)}" for k, v in params.items())
        print(f"  策略参数  : {p_str}")

    metrics = downstream.get("metrics") or {}
    thresholds = (response.get("grounding") or {}).get("thresholds") or {}
    if metrics:
        print("  实测均值  :")
        show_keys = ("capture_time", "min_pair_dist", "sector_gap",
                     "path_length", "collision_steps", "thrust_peak", "turn_time")
        print(f"    captured        : {metrics.get('captured')}")
        for k in show_keys:
            if k not in metrics:
                continue
            val = metrics[k]
            if k in thresholds:
                better = (config.PREDICATE_CATALOG.get(k) or {}).get("better", "min")
                sym = "≤" if better == "min" else "≥"
                tag = _check_clause_ok(k, val, thresholds[k])
                print(f"    {_CN_NAME.get(k, k):<8s} : {_fmt_metric(k, val):<14s} "
                      f"（要求 {sym} {_fmt_metric(k, thresholds[k])}） [{tag}]")
            elif k in ("capture_time", "min_pair_dist", "sector_gap", "path_length", "collision_steps"):
                print(f"    {_CN_NAME.get(k, k):<8s} : {_fmt_metric(k, val)}")

    per_seed = downstream.get("per_seed") or []
    if per_seed:
        print("  逐种子复核:")
        for idx, row in enumerate(per_seed):
            print(
                f"    Seed {idx}: 捕获={str(row.get('captured')):<5s} | "
                f"t={_fmt_num(row.get('capture_time'), 1):>5s}s | "
                f"sep={_fmt_num(row.get('min_pair_dist'), 2):>4s}m | "
                f"gap={_fmt_num(row.get('sector_gap'), 1):>5s}° | "
                f"path={_fmt_num(row.get('path_length'), 1):>5s}m | "
                f"col={_fmt_num(row.get('collision_steps'), 0)}"
            )

    if downstream.get("violations"):
        print("  残余违约  :")
        for v in downstream["violations"]:
            print(f"    - {v}")

    attribution = downstream.get("attribution")
    if isinstance(attribution, dict) and attribution:
        print(
            f"  归因诊断  : 根因={attribution.get('root_cause')} | "
            f"卡点={attribution.get('stuck_metric') or '无'} | "
            f"建议动作={attribution.get('recommended_action') or '无'}"
            + (f" | 推荐策略={attribution.get('recommended_strategy')}"
               if attribution.get("recommended_strategy") else "")
        )
    if downstream.get("error"):
        print(f"  求解异常  : {downstream.get('error')}")
    if verbose:
        print("  [verbose] 原始下游 JSON:")
        print(json.dumps(downstream, ensure_ascii=False, indent=2, default=str))


def _print_summary(response):
    _title("⑥ 总结与耗时")
    st = response.get("status")
    badge = _STATUS_BADGE.get(st, str(st))
    print(f"  最终状态  : {badge}（环境={response.get('fidelity')}/{response.get('executor')}，场景={response.get('scenario')}）")
    t = response.get("timings_ms") or {}
    print(
        f"  阶段耗时  : 总计 {_fmt_ms(t.get('total'))}（"
        f"解析 {_fmt_ms(t.get('parse'))} | "
        f"标定门控 {_fmt_ms(t.get('grounding'))} | "
        f"证伪验证 {_fmt_ms(t.get('verification'))} | "
        f"闭环求解 {_fmt_ms(t.get('solve'))}）"
    )


def _run_once(text, state):
    print("\n" + _bar("="))
    print(f"输入任务：{text}")
    print(_bar("="))
    response = run_mission(
        text,
        fidelity=state["fidelity"],
        executor=state["executor"],
        scenario=state["scenario"],
        solve=state["solve"],
        bo_budget=state["budget"],
        eval_seeds=state["seeds"],
        enable_tier2_judge=state["tier2_judge"],
        default_scenario="straight",
    )
    _print_parse(response)
    _print_grounding(response)
    _print_verification(response)
    _print_card(response)
    _print_downstream(response, verbose=state["verbose"])
    _print_summary(response)
    if state.get("save_path"):
        with open(state["save_path"], "w", encoding="utf-8") as fh:
            json.dump(response, fh, ensure_ascii=False, indent=2, default=str)
        print(f"  已保存结果至：{state['save_path']}")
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


def _print_help():
    print("\n交互模式命令速查：")
    print("  直接输入中文任务      -> 端到端运行（支持自由口语、中文时间/距离单位）")
    print("  1 ~ 5                 -> 直接运行对应编号的内置典型示例")
    print("  /examples             -> 查看 5 个内置典型示例")
    print("  /env B2|B3            -> 实时切换物理保真度环境（测试跨环境边界！）")
    print("  /exec ideal|pid_aw_lpf-> 实时切换底层执行器")
    print("  /scn auto|straight|greedy|cross -> 自动识别或锁定目标机动场景")
    print("  /budget <数字>        -> 调整下游 BO 优化预算（如 /budget 15）")
    print("  /solve on|off         -> 开启/关闭下游闭环求解（off 为极速纯上游体验）")
    print("  /verbose on|off       -> 开启/关闭详细原始 JSON 输出")
    print("  /refine <修改要求>    -> 在当前规约上增量追改（如 /refine 时间放宽到85秒，队形再铺开）")
    print("  /undo                 -> 回退到上一版本规约")
    print("  /map <preset|json_path|off> -> 切换自定义地图沙盘（/map 列出 3 套内置预设）")
    print("  /alloc milp|hungarian|greedy -> 切换沙盘传统任务分配算法（默认 milp）")
    print("  /new                  -> 放弃当前待澄清对话，重新输入新任务")
    print("  /status               -> 查看当前会话配置")
    print("  /help                 -> 显示本帮助")
    print("  exit / quit / q / 退出 -> 退出程序")


def _print_examples():
    print("\n内置典型测试任务（直接输入编号 1~5 回车即可执行）：")
    for idx, (label, text) in enumerate(_EXAMPLES, 1):
        print(f"  [{idx}] {label}")
        print(f"      「{text}」")


def _handle_command(cmd_line, state):
    parts = cmd_line.strip().split()
    cmd = parts[0].lower()
    arg = parts[1].lower() if len(parts) > 1 else ""

    if cmd in ("/help", "/h"):
        _print_help()
    elif cmd in ("/examples", "/ex"):
        _print_examples()
    elif cmd == "/status":
        map_name = (state.get("current_map") or {}).get("name") or "off"
        print(f"当前配置：fidelity={state['fidelity']} | executor={state['executor']} | "
              f"scenario={state['scenario'] or 'auto'} | solve={'ON' if state['solve'] else 'OFF'} | "
              f"budget={state['budget']} | seeds={state['seeds']} | verbose={'ON' if state['verbose'] else 'OFF'} | "
              f"map={map_name} | alloc={state.get('alloc', 'milp')}")
    elif cmd == "/map":
        raw_arg = cmd_line.strip().split(None, 1)[1].strip() if len(parts) > 1 else ""
        if not raw_arg:
            _print_map_list()
        elif raw_arg.lower() in ("off", "none"):
            state["current_map"] = None
            print("已退出自定义地图沙盘模式，恢复原生端到端流程。")
        else:
            try:
                mspec = _load_map_arg(raw_arg)
            except Exception as exc:  # noqa: BLE001 - 输入错误时给出可读提示
                print(f"地图载入失败：{exc}")
                print("用法：/map island_dual | /map my_map.json | /map off")
            else:
                state["current_map"] = mspec
                print(f"已进入自定义地图沙盘模式：{mspec.get('name')}"
                      f"（USV={len(mspec['usvs'])} | 目标={len(mspec['targets'])} | "
                      f"障碍物={len(mspec['obstacles'])}）")
                print("直接输入中文围捕任务即可运行；/map off 退出沙盘模式。")
    elif cmd == "/alloc":
        if arg in ("milp", "hungarian", "greedy"):
            state["alloc"] = arg
            print(f"已切换沙盘任务分配算法为：{state['alloc']}")
        else:
            print("用法：/alloc milp | /alloc hungarian | /alloc greedy")
    elif cmd == "/env":
        if arg.upper() in ("B2", "B3"):
            state["fidelity"] = arg.upper()
            print(f"已切换物理保真度为：{state['fidelity']}")
        else:
            print("用法：/env B2 或 /env B3")
    elif cmd in ("/exec", "/executor"):
        if arg in ("ideal", "pid_aw_lpf"):
            state["executor"] = arg
            print(f"已切换底层执行器为：{state['executor']}")
        else:
            print("用法：/exec ideal 或 /exec pid_aw_lpf")
    elif cmd in ("/scn", "/scenario"):
        if arg == "auto":
            state["scenario"] = None
            print("已切换场景模式为：auto（由输入文本自动识别）")
        elif arg in config.SCENARIOS:
            state["scenario"] = arg
            print(f"已锁定目标场景为：{state['scenario']}")
        else:
            print("用法：/scn auto | straight | greedy | cross")
    elif cmd == "/budget":
        try:
            val = int(arg)
            if val < 1:
                raise ValueError
            state["budget"] = val
            print(f"已设置 BO 预算为：{state['budget']}")
        except ValueError:
            print("用法：/budget <正整数>，如 /budget 12")
    elif cmd == "/solve":
        if arg in ("on", "true", "1"):
            state["solve"] = True
            print("已开启下游闭环求解（完整模式）")
        elif arg in ("off", "false", "0"):
            state["solve"] = False
            print("已关闭下游闭环求解（仅跑上游解析 + 标定门控 + 证伪验证）")
        else:
            print("用法：/solve on 或 /solve off")
    elif cmd == "/verbose":
        if arg in ("on", "true", "1"):
            state["verbose"] = True
            print("已开启详细 JSON 输出")
        elif arg in ("off", "false", "0"):
            state["verbose"] = False
            print("已关闭详细 JSON 输出")
        else:
            print("用法：/verbose on 或 /verbose off")
    else:
        print(f"未知命令：{cmd}（输入 /help 查看可用命令）")


def _build_parser():
    cli = argparse.ArgumentParser(
        description="USV 协同围捕端到端演示：自由中文任务 -> 解析 -> 门控 -> 验证 -> 求解")
    cli.add_argument("mission", nargs="?", default=None,
                     help="单次执行一句自由中文任务（省略则直接进入交互模式）")
    cli.add_argument("--fidelity", choices=("B2", "B3"), default="B2",
                     help="标定保真度（默认 B2）")
    cli.add_argument("--executor", choices=("ideal", "pid_aw_lpf"),
                     default="ideal", help="底层执行器（默认 ideal）")
    cli.add_argument("--scenario", choices=config.SCENARIOS, default=None,
                     help="显式指定场景（默认由自然语言自动识别）")
    cli.add_argument("--budget", type=int, default=12, help="下游 BO 优化预算（默认 12）")
    cli.add_argument("--seeds", default="0,1,2", help="评估种子，逗号分隔（默认 0,1,2）")
    cli.add_argument("--no-solve", action="store_true",
                     help="只做上游认证，不执行下游闭环求解")
    cli.add_argument("--tier2-judge", action="store_true",
                     help="额外开启 Tier-2 LLM 建议审核")
    cli.add_argument("--verbose", action="store_true",
                     help="打印完整原始下游 JSON")
    cli.add_argument("--save", default=None,
                     help="将单次运行结果完整 JSON 保存至指定路径")
    cli.add_argument("--map", dest="map_arg", default=None,
                     help="可选：自定义地图预设名（island_dual/strait_blockade/force_limited_seq）或 JSON 地图文件路径")
    cli.add_argument("--alloc", choices=("milp", "hungarian", "greedy"), default="milp",
                     help="自定义地图传统任务分配算法（默认 milp）")
    cli.add_argument("--interactive", "-i", action="store_true",
                     help="执行完单次任务后继续进入交互模式")
    return cli


def _print_sandbox_response(resp, alloc_method="milp", save_path=None):
    """打印自定义地图沙盘：① 任务分配 ② 标定/门控/证伪 ③ 多目标闭环实测。"""
    mspec = resp.get("map_spec") or {}
    alloc = resp.get("allocation") or {}
    method = resp.get("alloc_method") or alloc_method

    _title("① 传统任务分配（编组 / 角色 / 三算法对比）")
    if mspec:
        print(f"  地图      : {mspec.get('name')}（USV={len(mspec.get('usvs') or [])} | "
              f"目标={len(mspec.get('targets') or [])} | "
              f"障碍物={len(mspec.get('obstacles') or [])}）")
    print(f"  分配算法  : {method}（请求={alloc.get('requested_method', method)}）")
    if alloc.get("mode"):
        print(f"  分配模式  : {alloc.get('mode')}（方法={alloc.get('method')}，"
              f"总代价={_fmt_num(alloc.get('total_cost'))}，"
              f"交叉={alloc.get('path_crossings')}）")
        if alloc.get("queued_targets"):
            print("  后续转火  : " + ", ".join(
                str(t) for t in alloc.get("queued_targets") or []))
        for g in alloc.get("groups") or []:
            print(f"    - {g.get('group_id')}: 目标 {g.get('target_id')} <- "
                  f"USV {g.get('usv_ids')}（{g.get('role')}）")
    else:
        print(f"  分配结果  : 未生成（状态={resp.get('status')}）")

    cmp_rows = (resp.get("alloc_comparison") or {}).get("rows") or []
    if cmp_rows:
        print("  算法对比  : Greedy vs Hungarian vs MILP -> " + " | ".join(
            f"{r['method']}(代价={_fmt_num(r.get('total_cost'))},"
            f"交叉={r.get('path_crossings')})"
            for r in cmp_rows))
        best = (resp.get("alloc_comparison") or {}).get("best_method")
        if best:
            print(f"  最优算法  : {best}")

    _title("② 在线微标定 + 静态门控 + Tier-1 证伪")
    mc = resp.get("micro_calib_summary") or {}
    if mc:
        rate = mc.get("capture_rate")
        rate_txt = f"{float(rate) * 100.0:.1f}%" if rate is not None else "-"
        print(f"  在线微标定: 捕获率={rate_txt}（样本={mc.get('n_samples')}，"
              f"耗时={_fmt_ms(mc.get('ms'))}）")
    else:
        print("  在线微标定: 未执行（前置校验未通过）")
    _print_grounding(resp)
    _print_verification(resp)
    _print_card(resp)

    dn = resp.get("downstream") or {}
    m = dn.get("metrics") or {}
    _title("③ 多目标避障闭环实测")
    if m:
        print(f"  闭环判定  : {'通过' if dn.get('passed') else '未全部达标'} | "
              f"捕获={m.get('captured_count')}/{m.get('total_targets')} | "
              f"总耗时={_fmt_num(m.get('capture_time'))} s")
        print(f"  安全净空  : 最小艇间距={_fmt_num(m.get('min_pair_dist'))} m | "
              f"最近距目标={_fmt_num(m.get('min_target_dist'))} m | "
              f"最近距障碍={_fmt_num(m.get('min_obstacle_dist'))} m")
        print(f"  碰撞步数  : 总计={int(m.get('collision_steps', 0))}"
              f"（友艇={int(m.get('pair_collision_steps', 0))}, "
              f"目标={int(m.get('target_collision_steps', 0))}, "
              f"障碍={int(m.get('obstacle_collision_steps', 0))}）")
        ct = m.get("capture_times") or {}
        if isinstance(ct, dict) and ct:
            print("  各目标耗时: " + " | ".join(
                f"{k}={_fmt_num(v, 2)} s" for k, v in ct.items()))
        sw = m.get("switch_events") or []
        if sw:
            print(f"  序贯转火  : 发生 {len(sw)} 次 -> " + " | ".join(
                f"t={_fmt_num(e.get('t'), 2)}s 捕获 {e.get('captured_target')}"
                for e in sw))
        else:
            print("  序贯转火  : 未发生")
    else:
        print(f"  闭环实测  : 未执行（状态={resp.get('status')}）")
        if dn.get("error"):
            print(f"  求解异常  : {dn.get('error')}")
        for v in dn.get("violations") or []:
            print(f"    - {v}")

    _title("④ 总结与阶段耗时")
    tm = resp.get("timings_ms") or {}
    print(f"  最终状态  : {_STATUS_BADGE.get(resp.get('status'), resp.get('status'))}")
    if resp.get("user_summary"):
        print(f"  结果摘要  : {resp.get('user_summary')}")
    print(f"  阶段耗时  : 总计 {_fmt_ms(tm.get('total'))}（分配 {_fmt_ms(tm.get('alloc'))} | "
          f"微标定 {_fmt_ms(tm.get('micro_calib'))} | 门控 {_fmt_ms(tm.get('gate'))} | "
          f"证伪 {_fmt_ms(tm.get('verify'))} | 求解 {_fmt_ms(tm.get('solve'))}）")
    if save_path:
        with open(save_path, "w", encoding="utf-8") as fh:
            json.dump(resp, fh, ensure_ascii=False, indent=2, default=str)
        print(f"  已保存结果 JSON -> {save_path}")


def _print_map_list():
    print("\n内置自定义地图预设（/map <名称> 载入，也支持 /map <json路径>）：")
    for name in sb_map_spec.list_preset_maps():
        m = sb_map_spec.get_preset_map(name)
        print(f"  - {name:<18s} {m.get('name')}（USV={len(m['usvs'])} | "
              f"目标={len(m['targets'])} | 障碍物={len(m['obstacles'])}）")
    print("  /map off -> 退出沙盘模式，恢复原生端到端流程")


def _load_map_arg(raw_arg):
    """预设名（不区分大小写）或 JSON 文件路径 -> 规范化地图。"""
    key = str(raw_arg)
    presets = set(sb_map_spec.list_preset_maps())
    if key.lower() in presets:
        return sb_map_spec.get_preset_map(key.lower())
    return sb_map_spec.load_map_file(key)


def _run_sandbox_cli(map_arg, mission, args):
    mspec = _load_map_arg(map_arg)
    if not mission:
        print(f"已加载自定义地图：{mspec.get('name')}（USV={len(mspec['usvs'])} | 目标={len(mspec['targets'])} | 障碍物={len(mspec['obstacles'])}）")
        mission = input("请输入自然语言围捕指令> ").strip()
    if not mission:
        print("未输入任务指令，退出。")
        return 0

    print("\n" + _bar("="))
    print(f"自定义地图沙盘：{mspec.get('name')} | 分配算法={args.alloc} | 环境={args.fidelity}/{args.executor}")
    print(f"输入任务：{mission}")
    print(_bar("="))

    resp = sb_planner.run_sandbox_mission(
        mspec,
        mission,
        alloc_method=args.alloc,
        fidelity=args.fidelity,
        executor=args.executor,
        bo_budget=args.budget,
        micro_calib_per_strat=5,
        T=150.0,
        seed=0,
        solve=not args.no_solve,
        compare_alloc=True,
    )
    _print_sandbox_response(resp, args.alloc, save_path=args.save)
    return 0


def _run_sandbox_once(text, state):
    """沙盘模式下交互运行一条中文任务。"""
    mspec = state.get("current_map")
    alloc_method = state.get("alloc") or "milp"
    print("\n" + _bar("="))
    print(f"自定义地图沙盘：{mspec.get('name')} | 分配算法={alloc_method} | "
          f"环境={state['fidelity']}/{state['executor']}")
    print(f"输入任务：{text}")
    print(_bar("="))
    resp = sb_planner.run_sandbox_mission(
        mspec,
        text,
        alloc_method=alloc_method,
        fidelity=state["fidelity"],
        executor=state["executor"],
        bo_budget=state["budget"],
        micro_calib_per_strat=5,
        T=150.0,
        seed=0,
        solve=state["solve"],
        compare_alloc=True,
    )
    _print_sandbox_response(resp, alloc_method, save_path=state.get("save_path"))
    return resp


def main():
    args = _build_parser().parse_args()
    if args.map_arg:
        return _run_sandbox_cli(args.map_arg, args.mission, args)
    state = {
        "fidelity": args.fidelity,
        "executor": args.executor,
        "scenario": args.scenario,
        "budget": args.budget,
        "seeds": _parse_seeds(args.seeds),
        "solve": not args.no_solve,
        "tier2_judge": bool(args.tier2_judge),
        "verbose": bool(args.verbose),
        "save_path": args.save,
        "current_map": None,
        "alloc": args.alloc,
    }

    if args.mission:
        _run_once(args.mission, state)
        if not args.interactive:
            return 0

    print("\n" + _bar("="))
    print("  多 USV 协同围捕自由自然语言交互演示（ship_code 自包含主干）")
    print(_bar("="))
    _print_examples()
    print("\n提示：直接输入中文任务，或输入 1~5 试跑示例；输入 /help 查看切换 B2/B3 等命令；输入 q 退出。")

    pending_mission = None
    active_state = None

    while True:
        scn_tag = state["scenario"] or "auto"
        solve_tag = f"solve:{state['budget']}" if state["solve"] else "no-solve"
        rev_tag = f"|v{active_state['revision']}" if active_state else ""
        map_tag = "|沙盘" if state.get("current_map") is not None else ""
        if pending_mission:
            prompt = "\n[补充澄清 | 输入 /new 重新开始] 你的回答> "
        else:
            prompt = f"\n[{state['fidelity']}|{state['executor']}|{scn_tag}|{solve_tag}{rev_tag}{map_tag}] USV任务> "
        try:
            text = input(prompt).strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in ("exit", "quit", "q") or text == "退出":
            break
        if text.lower() == "/new":
            pending_mission = None
            active_state = None
            print("已重置会话状态，请输入新的 USV 任务。")
            continue
        if text.lower().startswith("/refine "):
            followup = text[len("/refine "):].strip()
            if not active_state:
                print("当前尚无已生效规约，请先运行一条初始任务。")
                continue
            try:
                resp = refine_mission(
                    active_state, followup, solve=state["solve"],
                    bo_budget=state["budget"], eval_seeds=state["seeds"],
                )
                print(f"\n[增量修改] {resp.get('diff_summary', '')}")
                _print_grounding(resp)
                _print_verification(resp)
                _print_card(resp)
                _print_downstream(resp, verbose=state["verbose"])
                _print_summary(resp)
                if resp.get("spec_state"):
                    active_state = resp["spec_state"]
            except Exception as exc:
                print(f"增量修改失败：{exc}", file=sys.stderr)
            continue
        if text.lower() == "/undo":
            if not active_state or not active_state.get("history"):
                print("没有可回退的历史规约版本。")
            else:
                active_state = rollback_spec_state(active_state)
                print(f"已回退至规约版本 v{active_state['revision']}。")
            continue
        if text.startswith("/"):
            _handle_command(text, state)
            continue
        if state.get("current_map") is not None:
            # 沙盘模式：中文任务直接走自定义地图规划链路（原有端到端流程不受影响）
            if text.isdigit() and 1 <= int(text) <= len(_EXAMPLES):
                _, text = _EXAMPLES[int(text) - 1]
            try:
                _run_sandbox_once(text, state)
            except Exception as exc:  # noqa: BLE001 - 单次失败不退出交互
                print(f"沙盘执行失败：{exc}", file=sys.stderr)
            continue
        if not pending_mission and text.isdigit() and 1 <= int(text) <= len(_EXAMPLES):
            _, text = _EXAMPLES[int(text) - 1]
        if pending_mission:
            base_text = pending_mission.split("\n【用户澄清】")[0].split("（补充说明：")[0].strip()
            full_text = f"{base_text}\n【用户澄清】：以本补充说明为准——{text}"
        else:
            full_text = text
        try:
            resp = _run_once(full_text, state)
            if resp.get("status") == "needs_clarification":
                pending_mission = full_text
            else:
                pending_mission = None
                if resp.get("spec_state"):
                    active_state = resp["spec_state"]
        except Exception as exc:
            pending_mission = None
            print(f"执行失败：{exc}", file=sys.stderr)
    return 0


if __name__ == "__main__":
    sys.exit(main())
