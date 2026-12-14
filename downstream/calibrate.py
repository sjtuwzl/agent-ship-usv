# -*- coding: utf-8 -*-
"""流程化标定模块：自动测出给定环境 (fidelity, executor) 下各策略的可行域与分位数表。

产出标定档案（dict / JSON）：
{
  "fidelity": "B2" | "B3",
  "executor": "ideal" | "pid_aw_lpf",
  "n_samples": int,
  "seeds": list[int],
  "strategies": list[str],
  "by_scenario": {
    "straight": {
      "capture_rate": float,
      "quantiles": {
        "capture_time": {"p10": ..., "p25": ..., "p50": ..., "p75": ..., "p90": ..., "min": ..., "max": ...},
        "min_pair_dist": {...},
        "sector_gap": {...},
        "path_length": {...},
        "collision_steps": {...},
        "thrust_peak": {...},
        "turn_time": {...}
      },
      "by_strategy": {
        "apf": {"capture_rate": ..., "quantiles": {...}},
        ...
      },
      "feasible_samples": [   # 所有捕获成功样本的关键谓词向量，供联合可行域门控与 Pareto 检查
        {"strategy": ..., "capture_time": ..., "min_pair_dist": ..., "sector_gap": ...,
         "path_length": ..., "collision_steps": ..., "thrust_peak": ..., "turn_time": ...},
        ...
      ]
    },
    ...
  }
}
"""
import copy
import json
import math
import os

import numpy as np
from . import config
from . import sim_env
from . import solver
from . import strategies

PREDICATES = tuple(config.PREDICATE_CATALOG.keys())

# 捕获成功后才真正有意义的谓词：优先用 captured=True 样本估计分位
_CAPTURE_PREFERRED = ("capture_time", "sector_gap", "path_length", "min_pair_dist")
# 安全 / 执行器代理指标：用全部样本（含失败样本）估计，避免只看到“好样本”
_ALL_SAMPLES = ("collision_steps", "thrust_peak", "turn_time")

_QUANTILE_KEYS = ("p10", "p25", "p50", "p75", "p90", "min", "max")


def _safe_float(value, default=0.0):
    try:
        v = float(value)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(v):
        return float(default)
    return float(v)


def _quantiles(values):
    """返回 7 项分位数字典；空样本或非有限值退化为 0。"""
    vals = [_safe_float(v) for v in values]
    vals = [v for v in vals if math.isfinite(v)]
    if not vals:
        return {k: 0.0 for k in _QUANTILE_KEYS}
    arr = np.asarray(vals, dtype=float)
    p10, p25, p50, p75, p90 = np.percentile(
        arr, [10.0, 25.0, 50.0, 75.0, 90.0])
    return {
        "p10": float(p10),
        "p25": float(p25),
        "p50": float(p50),
        "p75": float(p75),
        "p90": float(p90),
        "min": float(np.min(arr)),
        "max": float(np.max(arr)),
    }


def _metric_values(samples, metric):
    if metric in _CAPTURE_PREFERRED:
        src = [s for s in samples if bool(s.get("captured", False))]
        if not src:
            src = samples
    else:
        src = samples
    return [s.get(metric, 0.0) for s in src]


def _build_quantiles(samples):
    out = {}
    for metric in PREDICATES:
        out[metric] = _quantiles(_metric_values(samples, metric))
    return out


def _capture_rate(samples):
    if not samples:
        return 0.0
    hits = sum(1 for s in samples if bool(s.get("captured", False)))
    return float(hits) / float(len(samples))


def calibrate_environment(fidelity="B2", executor="ideal",
                          strategy_names=None, scenarios=None,
                          n_samples_per_strategy=40, seeds=(0, 1),
                          ctrl_params=None, save_path=None):
    """运行流程化标定并可选保存到 JSON。"""
    strategy_names = tuple(strategy_names or strategies.list_strategies())
    scenarios = tuple(scenarios or config.SCENARIOS)
    seeds = tuple(int(s) for s in (seeds or (0,)))
    if not seeds:
        seeds = (0,)
    n_per = max(0, int(n_samples_per_strategy))

    by_scenario = {}
    n_total = 0

    for si, scenario in enumerate(scenarios):
        all_samples = []
        by_strategy = {}

        for gi, name in enumerate(strategy_names):
            st = strategies.get_strategy(name)
            # 固定派生种子，保证标定可复现
            rng = np.random.default_rng(0x5EED + 1009 * si + 97 * gi)
            pts = solver.lhs(n_per, st.dim, rng)

            samples = []
            for pi, u in enumerate(pts):
                params = st.clip({
                    n: float(st.params[n][0] +
                             float(u[i]) * (st.params[n][1] - st.params[n][0]))
                    for i, n in enumerate(st.names)
                })
                for sd in seeds:
                    raw = sim_env.rollout(
                        scenario, sd, params, strategy=name,
                        fidelity=fidelity, executor=executor,
                        ctrl_params=ctrl_params)
                    row = {
                        "captured": bool(raw.get("captured", False)),
                        "strategy": str(name),
                        "seed": int(sd),
                        "param_idx": int(pi),
                    }
                    for metric in PREDICATES:
                        row[metric] = _safe_float(raw.get(metric, 0.0))
                    # 目标船防撞强化相关的附加指标也进入标定样本，
                    # 供静态门控/诊断按 (strategy, param_idx) 跨种子复核。
                    row["min_target_dist"] = _safe_float(
                        raw.get("min_target_dist", 0.0))
                    row["target_collision_steps"] = _safe_float(
                        raw.get("target_collision_steps", 0.0))
                    # 记录本样本的完整参数向量与侧滑角极值，供后续
                    # augment_calibration / 执行器诊断复用（保留全部既有键）。
                    row["params"] = dict(params)
                    row["max_sideslip_deg"] = _safe_float(
                        raw.get("max_sideslip_deg", 0.0))
                    samples.append(row)
                    all_samples.append(row)

            by_strategy[str(name)] = {
                "capture_rate": _capture_rate(samples),
                "quantiles": _build_quantiles(samples),
                "n_samples": len(samples),
            }

        feasible_samples = []
        for row in all_samples:
            if not bool(row.get("captured", False)):
                continue
            item = {"strategy": str(row.get("strategy"))}
            for metric in PREDICATES:
                item[metric] = _safe_float(row.get(metric, 0.0))
            item["param_idx"] = int(row.get("param_idx", -1))
            item["seed"] = int(row.get("seed", 0))
            item["params"] = dict(row.get("params") or {})
            item["max_sideslip_deg"] = _safe_float(
                row.get("max_sideslip_deg", 0.0))
            feasible_samples.append(item)

        by_scenario[scenario] = {
            "capture_rate": _capture_rate(all_samples),
            "quantiles": _build_quantiles(all_samples),
            "by_strategy": by_strategy,
            "feasible_samples": feasible_samples,
            "n_samples": len(all_samples),
        }
        n_total += len(all_samples)

    calib = {
        "fidelity": str(fidelity),
        "executor": str(executor),
        "n_samples": int(n_total),
        "n_samples_per_strategy": int(n_per),
        "seeds": [int(s) for s in seeds],
        "strategies": [str(s) for s in strategy_names],
        "scenarios": [str(s) for s in scenarios],
        "predicates": list(PREDICATES),
        "by_scenario": by_scenario,
    }

    if save_path:
        directory = os.path.dirname(os.path.abspath(save_path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(calib, f, ensure_ascii=False, indent=2)

    return calib


def load_calibration(path):
    """从 JSON 文件加载标定档案。"""
    with open(path, "r", encoding="utf-8") as f:
        return json.load(f)


def _row_from_feasible(item):
    """把 ``feasible_samples`` 条目还原成可重新聚合的样本行。"""
    row = {
        "captured": True,
        "strategy": str(item.get("strategy")),
        "seed": _safe_int(item.get("seed", 0)),
        "param_idx": _safe_int(item.get("param_idx", -1)),
    }
    for metric in PREDICATES:
        row[metric] = _safe_float(item.get(metric, 0.0))
    row["params"] = dict(item.get("params") or {})
    row["max_sideslip_deg"] = _safe_float(item.get("max_sideslip_deg", 0.0))
    for key in ("min_target_dist", "target_collision_steps"):
        if key in item:
            row[key] = _safe_float(item.get(key, 0.0))
    return row


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _scenario_strategies(block, fallback):
    """按原顺序列出某场景出现过的策略名，缺失时回退到全局策略列表。"""
    names = []
    for item in (block.get("feasible_samples") or []):
        name = str(item.get("strategy"))
        if name not in names:
            names.append(name)
    for name in (block.get("by_strategy") or {}):
        if str(name) not in names:
            names.append(str(name))
    if not names:
        names = [str(n) for n in fallback]
    return names


def augment_calibration(calib, extra_samples_per_strategy=5,
                        ctrl_params=None, save_path=None):
    """在既有标定档案上追加新的 LHS 采样点并重新聚合全部统计量。

    对每个 ``(scenario, strategy)`` 组合，沿用 ``calibrate_environment``
    完全相同的 LHS 参数化方式，只把随机种子偏移到
    ``0x5EED + 1009 * si + 97 * gi + 100003 * existing_n_per``，从而得到
    与已有采样**互不重复**且**确定性可复现**的新点。新样本全部带
    ``params`` 与 ``max_sideslip_deg``，并入 ``feasible_samples`` 后按
    ``n_samples`` / ``n_samples_per_strategy`` / ``capture_rate`` /
    ``quantiles`` / ``by_strategy`` 干净重算。

    参数
    ----
    calib : dict
        ``calibrate_environment`` 的返回值或 ``load_calibration`` 读入的
        JSON 字典（原地不修改，返回新字典）。
    extra_samples_per_strategy : int
        每个 ``(scenario, strategy)`` 追加的 LHS 点数（``0`` 表示只重算）。
    ctrl_params : dict | None
        透传给 ``sim_env.rollout`` 的底层控制器参数。
    save_path : str | None
        给定则把更新后的档案写入该 JSON 路径。
    """
    if not isinstance(calib, dict):
        raise TypeError("calib 必须是 calibrate_environment 返回的 dict")
    out = copy.deepcopy(calib)

    fidelity = str(out.get("fidelity", "B2"))
    executor = str(out.get("executor", "ideal"))
    seeds = [_safe_int(s, 0) for s in (out.get("seeds") or (0,))]
    if not seeds:
        seeds = [0]
    n_extra_per_strategy = max(0, _safe_int(extra_samples_per_strategy, 5))
    # 每个新增 LHS 点都会对 seeds 中每个种子各跑一次 rollout。
    n_points = n_extra_per_strategy

    by_scenario = out.get("by_scenario")
    if not isinstance(by_scenario, dict):
        by_scenario = {}
        out["by_scenario"] = by_scenario

    for si, scenario in enumerate(list(by_scenario.keys())):
        block = by_scenario.get(scenario)
        if not isinstance(block, dict):
            block = {}
            by_scenario[scenario] = block
        block = dict(block)

        # 既有可行样本：补齐 params / max_sideslip_deg 后作为重建基线
        rows = [_row_from_feasible(item)
                for item in (block.get("feasible_samples") or [])]
        old_n_per = _safe_int(block.get("n_samples", 0), 0)

        names = _scenario_strategies(block, out.get("strategies") or ())
        for gi, name in enumerate(names):
            st = strategies.get_strategy(name)
            rng = np.random.default_rng(
                0x5EED + 1009 * si + 97 * gi + 100003 * old_n_per)
            pts = solver.lhs(n_points, st.dim, rng)
            for pi, u in enumerate(pts):
                params = st.clip({
                    n: float(st.params[n][0] +
                             float(u[i]) * (st.params[n][1] - st.params[n][0]))
                    for i, n in enumerate(st.names)
                })
                for sd in seeds:
                    raw = sim_env.rollout(
                        scenario, sd, params, strategy=name,
                        fidelity=fidelity, executor=executor,
                        ctrl_params=ctrl_params)
                    if not bool(raw.get("captured", False)):
                        continue
                    row = {
                        "captured": True,
                        "strategy": str(name),
                        "seed": int(sd),
                        "param_idx": int(pi),
                        "params": dict(params),
                        "max_sideslip_deg": _safe_float(
                            raw.get("max_sideslip_deg", 0.0)),
                    }
                    for metric in PREDICATES:
                        row[metric] = _safe_float(raw.get(metric, 0.0))
                    for key in ("min_target_dist", "target_collision_steps"):
                        if key in raw:
                            row[key] = _safe_float(raw.get(key, 0.0))
                    rows.append(row)

        # ---- 按策略分组并重算 ----
        grouped = {}
        for row in rows:
            grouped.setdefault(str(row.get("strategy")), []).append(row)

        old_by_strategy = block.get("by_strategy") or {}
        new_by_strategy = {}
        for name in list(old_by_strategy.keys()) + [
                n for n in grouped.keys() if n not in old_by_strategy]:
            src = grouped.get(str(name), [])
            entry = dict(old_by_strategy.get(name) or {})
            entry["capture_rate"] = _capture_rate(src)
            entry["quantiles"] = _build_quantiles(src)
            entry["n_samples"] = len(src)
            new_by_strategy[str(name)] = entry

        feasible = []
        for row in rows:
            item = {"strategy": str(row.get("strategy"))}
            for metric in PREDICATES:
                item[metric] = _safe_float(row.get(metric, 0.0))
            item["param_idx"] = _safe_int(row.get("param_idx", -1), -1)
            item["seed"] = _safe_int(row.get("seed", 0), 0)
            item["params"] = dict(row.get("params") or {})
            item["max_sideslip_deg"] = _safe_float(
                row.get("max_sideslip_deg", 0.0))
            if "min_target_dist" in row:
                item["min_target_dist"] = _safe_float(
                    row.get("min_target_dist", 0.0))
            if "target_collision_steps" in row:
                item["target_collision_steps"] = _safe_float(
                    row.get("target_collision_steps", 0.0))
            feasible.append(item)

        block["capture_rate"] = _capture_rate(rows)
        block["quantiles"] = _build_quantiles(rows)
        block["by_strategy"] = new_by_strategy
        block["feasible_samples"] = feasible
        block["n_samples"] = len(rows)
        by_scenario[scenario] = block

    total = sum(_safe_int((b or {}).get("n_samples", 0), 0)
                for b in by_scenario.values() if isinstance(b, dict))
    n_groups = max(1, sum(len(_scenario_strategies(b, out.get("strategies") or ()))
                          for b in by_scenario.values() if isinstance(b, dict)))
    out["n_samples"] = int(total)
    out["n_samples_per_strategy"] = int(round(float(total) / float(n_groups)))
    out.setdefault("seeds", [int(s) for s in seeds])

    if save_path:
        directory = os.path.dirname(os.path.abspath(save_path))
        if directory and not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
        with open(save_path, "w", encoding="utf-8") as f:
            json.dump(out, f, ensure_ascii=False, indent=2)

    return out


def get_quantile_value(calib, scenario, metric, q, strategy=None):
    """从标定档案中查询某场景（或策略）某谓词的分位数数值（q in [0, 1]）。"""
    if not isinstance(calib, dict):
        return None
    sc = (calib.get("by_scenario") or {}).get(scenario)
    if not isinstance(sc, dict):
        return None

    quantile_dict = None
    if strategy:
        bs = (sc.get("by_strategy") or {}).get(strategy)
        if isinstance(bs, dict):
            quantile_dict = bs.get("quantiles")
    if not isinstance(quantile_dict, dict):
        quantile_dict = sc.get("quantiles")

    qm = quantile_dict.get(metric) if isinstance(quantile_dict, dict) else None
    if not isinstance(qm, dict):
        return None

    q_pairs = (
        ("min", 0.0),
        ("p10", 0.10),
        ("p25", 0.25),
        ("p50", 0.50),
        ("p75", 0.75),
        ("p90", 0.90),
        ("max", 1.0),
    )
    xs, ys = [], []
    for q_key, q_pos in q_pairs:
        v = qm.get(q_key)
        if v is None:
            continue
        try:
            fv = float(v)
        except (TypeError, ValueError):
            continue
        if not math.isfinite(fv):
            continue
        xs.append(q_pos)
        ys.append(fv)
    if not xs:
        return None

    try:
        qv = float(q)
    except (TypeError, ValueError):
        return None
    if not math.isfinite(qv):
        return None
    qv = min(max(qv, 0.0), 1.0)

    return float(np.interp(qv, np.asarray(xs, dtype=float),
                           np.asarray(ys, dtype=float)))


def format_calibration_summary(calib, scenario):
    """生成给 LLM 阅读的简洁当前环境标定分布文本（用于 E1 有标定对比臂）。"""
    calib = calib or {}
    sc = (calib.get("by_scenario") or {}).get(scenario) or {}
    lines = []
    lines.append("Calibration summary (标定摘要) — scenario=%s | fidelity=%s | executor=%s"
                 % (scenario, calib.get("fidelity"), calib.get("executor")))
    total = int(sc.get("n_samples", 0) or 0)
    rate = float(sc.get("capture_rate", 0.0) or 0.0)
    lines.append("Overall capture rate (总捕获率): %.1f%% (%d rollouts)"
                 % (100.0 * rate, total))

    by_strategy = sc.get("by_strategy") or {}
    if by_strategy:
        lines.append("Per-strategy capture rate (各策略捕获率):")
        for name in sorted(by_strategy.keys()):
            item = by_strategy.get(name) or {}
            n = int(item.get("n_samples", 0) or 0)
            r = float(item.get("capture_rate", 0.0) or 0.0)
            lines.append("  %-12s : %6.1f%% (n=%d)" % (name, 100.0 * r, n))

    quantiles = sc.get("quantiles") or {}
    lines.append("Predicate distribution (谓词分布, P10 / P50 / P90 / [min, max]):")
    for metric in PREDICATES:
        qd = quantiles.get(metric) or {}
        unit = (config.PREDICATE_CATALOG.get(metric) or {}).get("unit", "")
        better = (config.PREDICATE_CATALOG.get(metric) or {}).get("better", "")
        lines.append(
            "  %-16s %-4s %-6s P10=%9.3f  P50=%9.3f  P90=%9.3f  range=[%9.3f, %9.3f]"
            % (metric, "(%s)" % unit, better,
               float(qd.get("p10", 0.0)), float(qd.get("p50", 0.0)),
               float(qd.get("p90", 0.0)), float(qd.get("min", 0.0)),
               float(qd.get("max", 0.0))))

    feasible = sc.get("feasible_samples") or []
    lines.append("Feasible samples (captured=True): %d" % len(feasible))
    return "\n".join(lines)
