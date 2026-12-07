# -*- coding: utf-8 -*-
"""端到端主干编排：解析 -> 标定门控 -> 两级验证 -> 闭环求解与归因。"""

from __future__ import annotations

import copy
import re
import time

from downstream import api
from llm_client import LLMClient

try:
    from . import grounding_gate, parser, schema, verifier
except ImportError:  # pragma: no cover
    import grounding_gate
    import parser
    import schema
    import verifier

_STATUS_LABELS = {
    "needs_clarification": "需要澄清",
    "unmeasurable": "存在不可测要求",
    "infeasible": "静态不可行",
    "verification_failed": "规格证伪未通过",
    "verified_ready": "规格已认证，等待求解",
    "solved": "求解通过",
    "solve_failed": "求解未通过",
}


_OPT_OUT_COLLISION = re.compile(r"允许碰撞|不管碰撞|无所谓撞|不怕撞")


def _client_stats(client):
    if client is None:
        return {"n_calls": 0, "n_cache_hits": 0, "total_latency_s": 0.0}
    return {
        "n_calls": int(getattr(client, "n_calls", 0) or 0),
        "n_cache_hits": int(getattr(client, "n_cache_hits", 0) or 0),
        "total_latency_s": round(float(getattr(client, "total_latency_s", 0.0) or 0.0), 3),
    }


def _empty_response(status, scenario, fidelity, executor):
    return {
        "status": status,
        "scenario": scenario,
        "fidelity": fidelity,
        "executor": executor,
        "spec_state": None,
        "confirmation_card": "",
        "parse": None,
        "grounding": None,
        "verification": None,
        "downstream": None,
        "llm_stats": {"n_calls": 0, "n_cache_hits": 0, "total_latency_s": 0.0},
        "user_summary": "",
        "timings_ms": {},
    }


def _metric_text(metrics):
    if not isinstance(metrics, dict) or not metrics:
        return "无指标数据"
    pieces = []
    for key, value in metrics.items():
        if isinstance(value, (int, float)):
            pieces.append("{}={:.6g}".format(key, value))
        else:
            pieces.append("{}={}".format(key, value))
    return "，".join(pieces)


def _downstream_summary(downstream):
    if not isinstance(downstream, dict):
        return ""
    parts = []
    if downstream.get("best_strategy") is not None:
        parts.append("最优策略：{}".format(downstream.get("best_strategy")))
    if downstream.get("best_params"):
        parts.append("参数：{}".format(downstream.get("best_params")))
    if downstream.get("metrics"):
        parts.append("实测指标：" + _metric_text(downstream.get("metrics")))
    if downstream.get("violations"):
        parts.append("残余违约：{}".format(downstream.get("violations")))
    attribution = downstream.get("attribution")
    if attribution:
        hint = attribution
        if isinstance(attribution, dict):
            hint = (attribution.get("suggestion")
                    or attribution.get("advice")
                    or attribution.get("summary")
                    or attribution)
        parts.append("归因建议：{}".format(hint))
    return "；".join(str(p) for p in parts)


def run_mission(text, fidelity="B2", executor="ideal", scenario=None,
                client=None, solve=True, bo_budget=18, eval_seeds=(0, 1, 2),
                max_relax_rounds=1, enable_tier2_judge=False,
                default_scenario="straight", default_no_collision=True,
                strict_safety=False, retry_on_search_failure=True):
    """执行完整主干任务流并返回可审计的 PipelineResponse。"""
    started = time.perf_counter()
    calib = grounding_gate.load_calib(fidelity, executor)

    # P0.1: 统一共享单个 LLMClient 实例，确保 verifier 定向自修复在线真实可用，并精确统计 API 消耗
    active_client = client
    if active_client is None:
        try:
            active_client = LLMClient(temperature=0.0, use_cache=True)
        except Exception:
            active_client = None

    parsed = parser.parse_mission(
        text, client=active_client, scenario=scenario,
        default_scenario=default_scenario)

    timings = {
        "parse": parsed.get("ms", 0.0),
        "grounding": 0.0,
        "verification": 0.0,
        "solve": 0.0,
        "total": 0.0,
    }

    base = _empty_response("", parsed.get("scenario"), fidelity, executor)
    base["parse"] = parsed
    base["llm_stats"] = _client_stats(active_client)

    if parsed.get("status") == "ambiguous":
        response = dict(base)
        response["status"] = "needs_clarification"
        question = parsed.get("clarification_question") or "请补充任务细节。"
        response["user_summary"] = "任务描述存在歧义，需要澄清：{}".format(question)
        timings["total"] = round((time.perf_counter() - started) * 1000.0, 3)
        response["timings_ms"] = timings
        return response

    if parsed.get("status") == "unmeasurable":
        response = dict(base)
        response["status"] = "unmeasurable"
        cues = []
        for item in (parsed.get("semantic_spec") or {}).get("unmeasurable") or []:
            if isinstance(item, dict):
                cue = item.get("raw_text")
            else:
                cue = item
            if cue:
                cues.append(str(cue))
        response["user_summary"] = (
            "任务包含当前 7 项白名单无法测量的物理要求，已显式拒识，"
            "未进入求解：{}".format("；".join(cues) if cues else "未提供细节"))
        timings["total"] = round((time.perf_counter() - started) * 1000.0, 3)
        response["timings_ms"] = timings
        return response

    # P0.4: 默认启用零碰撞安全底线（除非用户原文明确允许碰撞）
    working_semantic = copy.deepcopy(parsed.get("semantic_spec") or {})
    if default_no_collision and not _OPT_OUT_COLLISION.search(text or ""):
        working_semantic["hard_no_collision"] = True

    grounding = grounding_gate.ground_and_gate(
        working_semantic, calib, parsed.get("scenario"))
    timings["grounding"] = grounding.get("ms", 0.0)
    base["grounding"] = grounding

    if grounding.get("status") == "unmeasurable":
        response = dict(base)
        response["status"] = "unmeasurable"
        response["user_summary"] = (
            "语义落地后仍存在当前体系无法测量的要求，已显式拒识，未进入求解。" +
            ("详情：" + grounding.get("gap_summary", "")
             if grounding.get("gap_summary") else ""))
        timings["total"] = round((time.perf_counter() - started) * 1000.0, 3)
        response["timings_ms"] = timings
        return response

    if not grounding.get("feasible"):
        response = dict(base)
        response["status"] = "infeasible"
        response["confirmation_card"] = ""
        response["user_summary"] = (
            "静态可行性门控未通过，未进入求解。" +
            (" " + grounding.get("gap_summary", "")
             if grounding.get("gap_summary") else ""))
        timings["total"] = round((time.perf_counter() - started) * 1000.0, 3)
        response["timings_ms"] = timings
        return response

    verification = verifier.verify_and_repair(
        text,
        working_semantic,
        grounding.get("grounded_spec"),
        parsed.get("assertions"),
        calib,
        parsed.get("scenario"),
        fidelity=fidelity,
        client=active_client,
        enable_llm_judge=enable_tier2_judge,
        max_repairs=1,
    )
    timings["verification"] = verification.get("ms", 0.0)
    base["verification"] = verification
    base["confirmation_card"] = verification.get("confirmation_card", "")
    base["llm_stats"] = _client_stats(active_client)

    if not verification.get("passed_tier1"):
        response = dict(base)
        response["status"] = "verification_failed"
        classes = (verification.get("tier1_report") or {}).get(
            "convicting_classes") or []
        response["user_summary"] = (
            "Tier-1 证伪电池发现候选规约与任务不一致，未进入求解。" +
            (" 触发的证伪类别：{}。".format("、".join(classes))
             if classes else ""))
        timings["total"] = round((time.perf_counter() - started) * 1000.0, 3)
        response["timings_ms"] = timings
        return response

    active_semantic = verification.get("repaired_semantic_spec") \
        or working_semantic
    active_grounded = verification.get("repaired_grounded_spec") \
        or grounding.get("grounded_spec")

    spec_state = schema.make_spec_state(
        text,
        parsed.get("scenario"),
        fidelity,
        executor,
        active_semantic,
        active_grounded,
        parsed.get("assertions"),
        revision=1,
    )

    downstream = None
    status = "verified_ready"
    if solve:
        solve_started = time.perf_counter()
        try:
            downstream = api.solve_and_verify(
                active_semantic,
                parsed.get("scenario"),
                calib,
                fidelity=fidelity,
                executor=executor,
                bo_budget=bo_budget,
                eval_seeds=eval_seeds,
                auto_attribute=True,
                max_relax_rounds=max_relax_rounds,
                strict_safety=strict_safety,
                retry_on_search_failure=retry_on_search_failure,
            )
        except Exception as exc:
            downstream = {
                "passed": False,
                "error": str(exc),
                "best_strategy": None,
                "best_params": {},
                "metrics": {},
                "violations": [],
                "attribution": None,
            }
        timings["solve"] = round(
            (time.perf_counter() - solve_started) * 1000.0, 3)
        status = "solved" if (isinstance(downstream, dict)
                               and downstream.get("passed")) else "solve_failed"

    timings["total"] = round((time.perf_counter() - started) * 1000.0, 3)

    if status == "solved":
        summary = "任务解析、标定门控与两级验证均已通过，下游求解成功。"
        detail = _downstream_summary(downstream)
        if detail:
            summary += " " + detail
    elif status == "solve_failed":
        summary = "上游认证已通过，但下游求解未通过验证。"
        detail = _downstream_summary(downstream)
        if detail:
            summary += " " + detail
    else:
        summary = ("任务解析、标定门控与两级验证均已通过，规约已就绪；"
                   "本次未执行下游求解。")

    response = dict(base)
    response["status"] = status
    response["spec_state"] = spec_state
    response["downstream"] = downstream
    response["user_summary"] = summary
    response["timings_ms"] = timings
    return response
