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
