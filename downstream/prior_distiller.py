# -*- coding: utf-8 -*-
"""离线物理先验蒸馏模块（Day 2）。

核心原则：严禁向 LLM 输出裸数值历史表（例如逐样本 parameter/metric 行），
只输出经过统计蒸馏后的**定性物理画像卡**：

- 每个策略在给定场景下的安全捕获率、捕获率与可行盆地风险等级；
- 每个参数的标准控制/导引物理语义（label / unit / physics_hint）；
- 参数三等分区间（low / mid / high）上的 6-DOF 零碰撞安全捕获率、
  Wilson 95% 置信区间，以及仅在统计显著分离（p<0.10 或 CI 不重叠，
  且最优区间至少 2 个安全样本）时给出的推荐最安全定性区间；
- 捕获样本上参数与 capture_time / min_pair_dist / collision_steps 的
  tie-aware Spearman 单调趋势（仅当 p<0.05 且 |rho| >= 0.30 时给出方向）；
- 场景内跨策略的定性强项、风险与推荐排序。

本模块只依赖 Python 标准库、numpy（可选 scipy 用于精确双尾 p 值）以及
ship_code 内部模块 ``downstream.strategies``、``downstream.calibrate``、
``downstream.llambo_warmstart``，不运行任何仿真。
"""
import argparse
import math

import numpy as np

try:  # scipy 仅用于精确的 t / 正态双尾 p 值；缺失时退化为 math.erfc 近似
    from scipy import stats as _scipy_stats
except Exception:  # pragma: no cover - 环境无 scipy 时的纯数学退化路径
    _scipy_stats = None

try:
    from . import llambo_warmstart, strategies
except ImportError:  # 允许作为脚本直接运行
    import os as _os
    import sys as _sys
    _sys.path.insert(0, _os.path.dirname(
        _os.path.dirname(_os.path.abspath(__file__))))
    from downstream import llambo_warmstart, strategies


# ----------------------------------------------------------------------
# 参数标准物理语义
# ----------------------------------------------------------------------
PARAM_SEMANTICS = {
    "sector_lock": {
        "goal_r": {
            "label": "target encirclement ring radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing goal_r enlarges the encirclement ring and improves "
                "inter-USV clearance, but lengthens the approach and capture "
                "time; too small a ring raises collision and sideslip risk."),
        },
        "mix": {
            "label": "sector angular spacing scaling factor",
            "unit": "ratio",
            "physics_hint": (
                "Increasing mix spreads the USVs over wider angular sectors, "
                "improving spacing, but delays simultaneous encirclement and "
                "can leave a sector gap."),
        },
        "phase": {
            "label": "sector pattern phase rotation offset (deg)",
            "unit": "deg",
            "physics_hint": (
                "Rotating phase shifts all assigned slots around the target; "
                "a well-chosen phase fits the target heading, whereas a poor "
                "one can crowd USVs or leave one side uncovered."),
        },
        "speed_far": {
            "label": "far-field approach speed ratio",
            "unit": "ratio",
            "physics_hint": (
                "Increasing speed_far shortens capture time but raises closing "
                "speed, sideslip and collision risk, especially under sensing "
                "noise and actuator lag."),
        },
        "speed_min": {
            "label": "near-target minimum speed ratio",
            "unit": "ratio",
            "physics_hint": (
                "Increasing speed_min prevents stalling during final "
                "tightening, but too high a value blocks controlled slow-down "
                "near the ring and increases collision risk."),
        },
        "damp_r": {
            "label": "radial approach deceleration damping radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing damp_r starts deceleration earlier, improving "
                "safety margin around the target but slowing final capture; "
                "too small causes late braking and overshoot."),
        },
    },
    "apf": {
        "r_ring": {
            "label": "target encirclement ring radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing r_ring expands the potential-field ring, improving "
                "clearance and reducing collisions but increasing capture "
                "time; too small concentrates the formation near the target."),
        },
        "k_att": {
            "label": "radial ring attraction gain",
            "unit": "dimensionless",
            "physics_hint": (
                "Increasing k_att makes the radial pull toward the ring "
                "stiffer, reducing radial lag but risking overshoot and larger "
                "sideslip; too low weakens encirclement."),
        },
        "k_rep": {
            "label": "inter-USV repulsion gain",
            "unit": "dimensionless",
            "physics_hint": (
                "Increasing k_rep pushes neighbouring USVs further apart, "
                "raising minimum pair distance and reducing collisions, but "
                "excessive repulsion can oscillate or block ring closure."),
        },
        "d_rep": {
            "label": "inter-USV repulsion activation range (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing d_rep activates repulsion earlier, improving "
                "clearance between USVs but crowding the approach and slowing "
                "capture; too small gives late avoidance."),
        },
        "k_tan": {
            "label": "tangential angular spreading gain",
            "unit": "dimensionless",
            "physics_hint": (
                "Increasing k_tan drives USVs to their angular slots faster, "
                "improving sector spread, but raises sideslip and oscillation "
                "risk; too low leaves the USVs clumped."),
        },
        "speed_gain": {
            "label": "approach speed scaling gain",
            "unit": "ratio",
            "physics_hint": (
                "Increasing speed_gain raises overall approach speed, "
                "shortening capture time but increasing collision risk and "
                "sideslip under OTTER underactuated dynamics."),
        },
    },
    "intercept": {
        "lead_s": {
            "label": "LOS feed-forward intercept lookahead time (s)",
            "unit": "s",
            "physics_hint": (
                "Increasing lead_s aims further ahead of a moving target and "
                "faster interception, but excessive lookahead overshoots and "
                "cuts corners, shrinking safety margin under noisy velocity."),
        },
        "goal_r": {
            "label": "target encirclement ring radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing goal_r widens the intercept ring, improving "
                "clearance around the predicted target point but increasing "
                "capture time; too small risks collisions during tightening."),
        },
        "phase": {
            "label": "intercept ring phase rotation offset (deg)",
            "unit": "deg",
            "physics_hint": (
                "Rotating phase shifts the intercept ring slots around the "
                "predicted target position; it can better match the approach "
                "geometry or leave a weak side if poorly chosen."),
        },
        "speed_far": {
            "label": "far-field intercept speed ratio",
            "unit": "ratio",
            "physics_hint": (
                "Increasing speed_far shortens intercept time but raises "
                "closing speed and sideslip, increasing collision risk under "
                "B3 sensing noise."),
        },
        "damp_r": {
            "label": "radial approach deceleration damping radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing damp_r begins slowing earlier around the predicted "
                "point, improving safety margin but delaying capture; too "
                "small causes late braking and overshoot."),
        },
    },
    "wide_spread": {
        "r_wide": {
            "label": "wide spread formation radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing r_wide enlarges the initial spread ring, improving "
                "angular alignment and clearance before tightening, but costs "
                "capture time and lets a fast target slip through."),
        },
        "r_tight": {
            "label": "tight final encirclement ring radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing r_tight keeps the final ring farther from the "
                "target, improving safety clearance but lengthening the "
                "tightening phase; too small raises collision risk."),
        },
        "align_tol": {
            "label": "wide-to-tight angular alignment switching tolerance",
            "unit": "deg",
            "physics_hint": (
                "Increasing align_tol switches to the tight ring with looser "
                "alignment, tightening sooner but risking premature closure, "
                "larger sector gaps and collisions."),
        },
        "speed_cruise": {
            "label": "wide-phase cruise speed ratio",
            "unit": "ratio",
            "physics_hint": (
                "Increasing speed_cruise shortens the spread phase but raises "
                "closing speed and collision risk; too low delays occupying "
                "the angular slots."),
        },
        "speed_hold": {
            "label": "tightening-phase hold speed ratio",
            "unit": "ratio",
            "physics_hint": (
                "Increasing speed_hold speeds final tightening and shortens "
                "capture time, but raises collision risk under underactuated "
                "lag; too low slows or stalls closure."),
        },
    },
    "los_encircle": {
        "encircle_radius_m": {
            "label": "encirclement standoff ring radius (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing encircle_radius_m widens the desired standoff ring "
                "around the target, improving clearance and reducing target "
                "collision risk near the 2.0 m red line, but lengthens the "
                "approach and capture time; too small crowds the formation "
                "inside the 12 m encirclement criterion."),
        },
        "lookahead_dist_m": {
            "label": "Fossen LOS lookahead distance (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing lookahead_dist_m smooths the LOS/tangential blend "
                "and reduces sharp turns and sideslip under OTTER dynamics, "
                "but too large weakens final slot precision and delays "
                "capture; too small makes the approach aggressive and can cut "
                "across the target."),
        },
        "cruise_speed_mps": {
            "label": "cruise speed baseline in SI units (m/s)",
            "unit": "m/s",
            "physics_hint": (
                "Increasing cruise_speed_mps shortens capture time but raises "
                "closing speed, sideslip and collision risk under the OTTER "
                "maximum speed 3.0864 m/s and 0.25 m/s current; too low may "
                "miss tight capture-time thresholds."),
        },
        "safe_clearance_m": {
            "label": "inter-USV repulsion activation clearance (m)",
            "unit": "m",
            "physics_hint": (
                "Increasing safe_clearance_m activates repulsion earlier, "
                "raising minimum pair distance and protecting the 2.0 m "
                "collision red line, but can crowd the approach and slow ring "
                "closure; too small leaves late avoidance."),
        },
        "repulsion_gain": {
            "label": "inter-USV quadratic repulsion gain",
            "unit": "dimensionless",
            "physics_hint": (
                "Increasing repulsion_gain pushes neighbouring USVs apart more "
                "strongly, improving clearance and reducing collisions, but "
                "excessive gain can cause oscillation or disturb slot keeping "
                "under current drift; too low gives weak separation."),
        },
    },
}

_STRATEGY_ORDER = tuple(strategies.STRATEGY_NAMES)
_TREND_METRICS = ("capture_time", "min_pair_dist", "collision_steps")
_TREND_ALPHA = 0.05
_TREND_THRESHOLD = 0.30
_SAFEST_SEP_ALPHA = 0.10


# ----------------------------------------------------------------------
# 基础统计工具（纯 numpy）
# ----------------------------------------------------------------------
def _safe_float(value, default=None):
    """把输入转为有限 float；无效或非有限值返回 default。"""
    try:
        out = float(value)
    except (TypeError, ValueError):
        return default
    if not math.isfinite(out):
        return default
    return out


def _safe_int(value, default=0):
    try:
        return int(value)
    except (TypeError, ValueError):
        return int(default)


def _clamp01(value):
    if value < 0.0:
        return 0.0
    if value > 1.0:
        return 1.0
    return float(value)


def _average_ranks(values):
    """tie-aware 平均秩（1-based），纯 numpy 实现。"""
    arr = np.asarray(values, dtype=float)
    n = int(arr.size)
    order = np.argsort(arr, kind="mergesort")
    ranks = np.empty(n, dtype=float)
    i = 0
    while i < n:
        j = i + 1
        while j < n and arr[order[j]] == arr[order[i]]:
            j += 1
        # 位置 i..j-1 对应的 1-based 秩为 i+1..j，取平均。
        avg_rank = 0.5 * ((i + 1) + j)
        ranks[order[i:j]] = avg_rank
        i = j
    return ranks


def _normal_two_tailed_p(z):
    """标准正态双尾 p 值；优先 scipy，缺失时用 ``math.erfc`` 近似。"""
    try:
        z_abs = abs(float(z))
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(z_abs):
        return 1.0
    if _scipy_stats is not None:
        try:
            p = float(_scipy_stats.norm.sf(z_abs) * 2.0)
            if math.isfinite(p):
                return max(0.0, min(1.0, p))
        except Exception:
            pass
    return max(0.0, min(1.0, math.erfc(z_abs / math.sqrt(2.0))))


def _t_two_tailed_p(t_stat, df):
    """Student-t 双尾 p 值；优先 scipy，缺失时用 ``math.erfc`` 近似。"""
    try:
        t_abs = abs(float(t_stat))
        df = int(df)
    except (TypeError, ValueError):
        return 1.0
    if not math.isfinite(t_abs) or df <= 0:
        return 1.0
    if _scipy_stats is not None:
        try:
            p = float(_scipy_stats.t.sf(t_abs, df=df) * 2.0)
            if math.isfinite(p):
                return max(0.0, min(1.0, p))
        except Exception:
            pass
    return max(0.0, min(1.0, math.erfc(t_abs / math.sqrt(2.0))))


def _spearman_rho_and_p(xs, ys):
    """tie-aware Spearman 相关及双尾 p 值，返回 ``(rho, p_value, n)``。

    有效样本数 ``n < 4`` 或零方差返回 ``(None, None, n)``；
    ``|rho| >= 1 - 1e-12`` 时直接返回 ``p_value = 0.0``。
    """
    try:
        x_list = list(xs)
        y_list = list(ys)
    except TypeError:
        return None, None, 0
    n_input = min(len(x_list), len(y_list))
    pairs = []
    for i in range(n_input):
        x = _safe_float(x_list[i])
        y = _safe_float(y_list[i])
        if x is None or y is None:
            continue
        pairs.append((x, y))
    n = len(pairs)
    if n < 4:
        return None, None, n
    x_vals = np.asarray([p[0] for p in pairs], dtype=float)
    y_vals = np.asarray([p[1] for p in pairs], dtype=float)
    if float(np.ptp(x_vals)) <= 1e-12 or float(np.ptp(y_vals)) <= 1e-12:
        return None, None, n
    rx = _average_ranks(x_vals)
    ry = _average_ranks(y_vals)
    rx = rx - float(np.mean(rx))
    ry = ry - float(np.mean(ry))
    denom = float(np.sqrt(np.sum(rx * rx) * np.sum(ry * ry)))
    if not math.isfinite(denom) or denom <= 1e-12:
        return None, None, n
    rho = float(np.sum(rx * ry) / denom)
    if not math.isfinite(rho):
        return None, None, n
    rho = max(-1.0, min(1.0, rho))
    if abs(rho) >= 1.0 - 1e-12:
        return float(rho), 0.0, n
    df = n - 2
    t_stat = abs(rho) * math.sqrt(float(df) / max(1.0 - rho * rho, 1e-300))
    p_value = _t_two_tailed_p(t_stat, df)
    return float(rho), float(p_value), int(n)


def _spearman_rho(xs, ys):
    """兼容旧接口：仅返回 tie-aware Spearman rho。"""
    rho, _p_value, _n = _spearman_rho_and_p(xs, ys)
    return rho


def _wilson_ci(k, n, z=1.959963984540054):
    """二项比例 Wilson 置信区间 ``(lo, hi)``；``n <= 0`` 返回 ``(0, 0)``。"""
    try:
        n_val = float(n)
    except (TypeError, ValueError):
        return (0.0, 0.0)
    if not math.isfinite(n_val) or n_val <= 0.0:
        return (0.0, 0.0)
    try:
        k_val = float(k)
    except (TypeError, ValueError):
        k_val = 0.0
    if not math.isfinite(k_val):
        k_val = 0.0
    k_val = min(max(k_val, 0.0), n_val)
    try:
        z_val = float(z)
    except (TypeError, ValueError):
        z_val = 1.959963984540054
    if not math.isfinite(z_val) or z_val < 0.0:
        z_val = 1.959963984540054
    p_hat = k_val / n_val
    z2 = z_val * z_val
    denom = 1.0 + z2 / n_val
    center = (p_hat + z2 / (2.0 * n_val)) / denom
    half = (z_val * math.sqrt(
        p_hat * (1.0 - p_hat) / n_val + z2 / (4.0 * n_val * n_val)
    ) / denom)
    lo = max(0.0, min(1.0, center - half))
    hi = max(0.0, min(1.0, center + half))
    if lo > hi:
        lo, hi = hi, lo
    return (float(lo), float(hi))


def _two_prop_p(k1, n1, k2, n2):
    """两比例双尾 z 检验 p 值；样本不足或零方差返回 1.0。"""
    try:
        n1_val = float(n1)
        n2_val = float(n2)
        k1_val = float(k1)
        k2_val = float(k2)
    except (TypeError, ValueError):
        return 1.0
    if not all(math.isfinite(v) for v in (n1_val, n2_val, k1_val, k2_val)):
        return 1.0
    if n1_val < 2.0 or n2_val < 2.0:
        return 1.0
    k1_val = min(max(k1_val, 0.0), n1_val)
    k2_val = min(max(k2_val, 0.0), n2_val)
    p1 = k1_val / n1_val
    p2 = k2_val / n2_val
    p_pool = (k1_val + k2_val) / (n1_val + n2_val)
    se = math.sqrt(
        p_pool * (1.0 - p_pool) * (1.0 / n1_val + 1.0 / n2_val))
    if not math.isfinite(se) or se <= 1e-12:
        return 1.0
    z_stat = (p1 - p2) / se
    return float(_normal_two_tailed_p(z_stat))


def _tertile_bin(unit_val):
    """把归一化 [0, 1] 参数值分为 low / mid / high 三个定性区间。"""
    value = _safe_float(unit_val, 0.5)
    if value is None:
        value = 0.5
    value = _clamp01(value)
    if value < 1.0 / 3.0:
        return "low"
    if value < 2.0 / 3.0:
        return "mid"
    return "high"


def _p50(values):
    vals = []
    for value in values:
        fv = _safe_float(value)
        if fv is not None:
            vals.append(fv)
    if not vals:
        return None
    return float(np.percentile(np.asarray(vals, dtype=float), 50.0))


def _trend_label(metric, rho):
    """把 Spearman rho 转成定性方向标签；噪声级相关返回 None。"""
    if rho is None:
        return None
    if abs(float(rho)) < _TREND_THRESHOLD - 1e-12:
        return None
    positive = float(rho) > 0.0
    if metric == "capture_time":
        return ("increasing -> slower capture" if positive
                else "increasing -> faster capture")
    if metric == "min_pair_dist":
        return ("increasing -> larger min_pair_dist" if positive
                else "increasing -> smaller min_pair_dist")
    if metric == "collision_steps":
        return ("increasing -> higher collision risk" if positive
                else "increasing -> lower collision risk")
    return None


def _basin_risk_from_rate(safe_rate):
    if safe_rate >= 0.35:
        return "wide"
    if safe_rate >= 0.15:
        return "moderate"
    if safe_rate > 0.0:
        return "narrow"
    return "empty"


# ----------------------------------------------------------------------
# 标定点构造与单策略蒸馏
# ----------------------------------------------------------------------
def _scenario_block(calib, scenario):
    calib = calib if isinstance(calib, dict) else {}
    by_scenario = calib.get("by_scenario")
    if not isinstance(by_scenario, dict):
        return {}
    block = by_scenario.get(scenario)
    return block if isinstance(block, dict) else {}


def _clip_or_copy_params(raw_params, st):
    if not isinstance(raw_params, dict):
        return None
    if st is not None:
        try:
            return st.clip(raw_params)
        except Exception:
            pass
    out = {}
    for key, value in raw_params.items():
        fv = _safe_float(value)
        if fv is not None:
            out[str(key)] = fv
    return out or None


def _reconstruct_params(calib, scenario, strategy_name, param_idx, st):
    try:
        params = llambo_warmstart.reconstruct_sample_params(
            calib, scenario, strategy_name, param_idx)
    except Exception:
        params = None
    if not isinstance(params, dict):
        return None
    if st is not None:
        try:
            return st.clip(params)
        except Exception:
            return params
    return params


def _point_from_row(row, st, calib, scenario, strategy_name, param_idx=-1):
    params = _clip_or_copy_params(row.get("params"), st)
    if params is None and param_idx >= 0:
        params = _reconstruct_params(
            calib, scenario, strategy_name, param_idx, st)
    capture_time = _safe_float(row.get("capture_time"), 120.0)
    min_pair_dist = _safe_float(row.get("min_pair_dist"), 0.0)
    sector_gap = _safe_float(row.get("sector_gap"), 0.0)
    collision_steps = _safe_float(row.get("collision_steps"), 0.0)
    safe = bool(collision_steps == 0.0)
    return {
        "param_idx": int(param_idx),
        "seed": _safe_int(row.get("seed"), 0),
        "params": params,
        "captured": True,
        "safe": safe,
        "capture_time": float(capture_time),
        "min_pair_dist": float(min_pair_dist),
        "sector_gap": float(sector_gap),
        "collision_steps": float(collision_steps),
    }


def _build_strategy_points(calib, scenario, strategy_name, st):
    """由 feasible_samples + LHS 重放构造该策略的全部标定评估点。"""
    calib = calib if isinstance(calib, dict) else {}
    block = _scenario_block(calib, scenario)
    raw_rows = block.get("feasible_samples") or []
    if not isinstance(raw_rows, (list, tuple)):
        raw_rows = []
    matching = [
        row for row in raw_rows
        if isinstance(row, dict)
        and str(row.get("strategy")) == str(strategy_name)
    ]

    seeds_raw = calib.get("seeds")
    seeds = []
    if isinstance(seeds_raw, (list, tuple)):
        for seed in seeds_raw:
            try:
                seeds.append(int(seed))
            except (TypeError, ValueError):
                continue
    if not seeds:
        seeds = [0, 1]

    n_per = _safe_int(calib.get("n_samples_per_strategy"), 0)
    max_idx = -1
    for row in matching:
        idx = _safe_int(row.get("param_idx"), -1)
        if idx > max_idx:
            max_idx = idx
    if n_per <= 0:
        n_per = max_idx + 1
    elif max_idx >= n_per:
        n_per = max_idx + 1
    n_per = max(0, int(n_per))

    lookup = {}
    orphans = []
    seed_set = set(seeds)
    for row in matching:
        idx = _safe_int(row.get("param_idx"), -1)
        seed = _safe_int(row.get("seed"), seeds[0])
        if 0 <= idx < n_per and seed in seed_set:
            lookup[(idx, seed)] = row
        else:
            orphans.append(row)

    points = []
    for idx in range(n_per):
        for seed in seeds:
            row = lookup.get((idx, seed))
            if row is not None:
                points.append(_point_from_row(
                    row, st, calib, scenario, strategy_name, idx))
                continue
            params = _reconstruct_params(
                calib, scenario, strategy_name, idx, st)
            points.append({
                "param_idx": int(idx),
                "seed": int(seed),
                "params": params,
                "captured": False,
                "safe": False,
                "capture_time": 120.0,
                "min_pair_dist": 0.0,
                "sector_gap": 0.0,
                "collision_steps": 0.0,
            })

    for row in orphans:
        idx = _safe_int(row.get("param_idx"), -1)
        points.append(_point_from_row(
            row, st, calib, scenario, strategy_name, idx))
    return points


def _stats_p50(stats, metric):
    if not isinstance(stats, dict):
        return None
    quantiles = stats.get("quantiles")
    if not isinstance(quantiles, dict):
        return None
    item = quantiles.get(metric)
    if not isinstance(item, dict):
        return None
    return _safe_float(item.get("p50"))


def _build_param_profiles(points, st, semantics, strategy_name):
    if st is None:
        return []
    profiles = []
    for param_name in st.names:
        try:
            lo, hi = st.params[param_name]
            lo = float(lo)
            hi = float(hi)
        except (KeyError, TypeError, ValueError):
            continue
        span = hi - lo
        if not math.isfinite(span) or abs(span) < 1e-12:
            span = 1.0
        sem = semantics.get(param_name) if isinstance(semantics, dict) else None
        sem = sem if isinstance(sem, dict) else {}
        label = str(sem.get("label") or param_name)
        unit = str(sem.get("unit") or "dimensionless")
        hint = str(sem.get("physics_hint") or "")

        bin_counts = {"low": 0, "mid": 0, "high": 0}
        bin_safe = {"low": 0, "mid": 0, "high": 0}
        cap_units = []
        cap_capture_time = []
        cap_min_pair_dist = []
        cap_collision_steps = []

        for point in points:
            params = point.get("params")
            if not isinstance(params, dict):
                continue
            value = _safe_float(params.get(param_name))
            if value is None:
                continue
            unit_val = _clamp01((value - lo) / span)
            bin_name = _tertile_bin(unit_val)
            bin_counts[bin_name] += 1
            if bool(point.get("safe", False)):
                bin_safe[bin_name] += 1
            if bool(point.get("captured", False)):
                cap_units.append(unit_val)
                cap_capture_time.append(point.get("capture_time"))
                cap_min_pair_dist.append(point.get("min_pair_dist"))
                cap_collision_steps.append(point.get("collision_steps"))

        tertile_safe_counts = {
            bin_name: (int(bin_safe[bin_name]), int(bin_counts[bin_name]))
            for bin_name in ("low", "mid", "high")
        }
        tertile_rates = {}
        tertile_wilson_ci = {}
        for bin_name in ("low", "mid", "high"):
            safe_count, count = tertile_safe_counts[bin_name]
            tertile_rates[bin_name] = (
                float(safe_count) / float(count) if count > 0 else 0.0
            )
            ci_lo, ci_hi = _wilson_ci(safe_count, count)
            tertile_wilson_ci[bin_name] = [float(ci_lo), float(ci_hi)]

        bins = ("low", "mid", "high")
        populated_bins = [
            b for b in bins if tertile_safe_counts[b][1] > 0
        ]
        if populated_bins:
            best_bin = max(
                populated_bins,
                key=lambda b: (
                    tertile_rates[b],
                    tertile_safe_counts[b][1],
                    -bins.index(b),
                ),
            )
            worst_bin = min(
                populated_bins,
                key=lambda b: (
                    tertile_rates[b],
                    tertile_safe_counts[b][1],
                    bins.index(b),
                ),
            )
        else:
            best_bin = "low"
            worst_bin = "low"
        k_best, n_best = tertile_safe_counts[best_bin]
        k_worst, n_worst = tertile_safe_counts[worst_bin]
        best_rate = tertile_rates[best_bin]
        worst_rate = tertile_rates[worst_bin]
        best_ci_lo = tertile_wilson_ci[best_bin][0]
        worst_ci_hi = tertile_wilson_ci[worst_bin][1]
        sep_p = _two_prop_p(k_best, n_best, k_worst, n_worst)

        safest_bin = "unknown"
        if int(k_best) < 2:
            safest_bin_reason = "insufficient_safe_samples"
        elif (best_rate > worst_rate and
              (sep_p < _SAFEST_SEP_ALPHA or best_ci_lo > worst_ci_hi)):
            safest_bin = best_bin
            safest_bin_reason = "statistically_separated"
        else:
            safest_bin_reason = "not_statistically_separated"

        metric_values = {
            "capture_time": cap_capture_time,
            "min_pair_dist": cap_min_pair_dist,
            "collision_steps": cap_collision_steps,
        }
        monotonic_trends = {}
        for metric in _TREND_METRICS:
            rho, p_value, n_valid = _spearman_rho_and_p(
                cap_units, metric_values[metric])
            significant = bool(
                rho is not None and p_value is not None and
                float(p_value) < _TREND_ALPHA and
                abs(float(rho)) >= _TREND_THRESHOLD)
            trend_label = _trend_label(metric, rho) if significant else None
            monotonic_trends[metric] = {
                "rho": (float(rho) if rho is not None else None),
                "p": (float(p_value) if p_value is not None else None),
                "n": int(n_valid),
                "significant": bool(significant),
                "label": trend_label,
            }

        profiles.append({
            "name": str(param_name),
            "label": label,
            "unit": unit,
            "physics_hint": hint,
            "bounds": [lo, hi],
            "tertile_safe_counts": tertile_safe_counts,
            "tertile_safe_rates": tertile_rates,
            "tertile_wilson_ci": tertile_wilson_ci,
            "safest_bin": safest_bin,
            "safest_bin_reason": safest_bin_reason,
            "monotonic_trends": monotonic_trends,
        })
    return profiles


def distill_strategy_profile(calib, scenario, strategy_name):
    """蒸馏单个 (scenario, strategy) 的定性物理画像。

    完整标定点由 ``n_samples_per_strategy``、``seeds`` 与
    ``llambo_warmstart.reconstruct_sample_params`` 重放 LHS 参数得到；
    ``feasible_samples`` 中的已捕获点覆盖对应 (param_idx, seed) 网格点，
    其余未捕获点记为 ``captured=False, safe=False, capture_time=120.0``。
    """
    calib = calib if isinstance(calib, dict) else {}
    scenario = str(scenario)
    strategy_name = str(strategy_name)
    try:
        st = strategies.get_strategy(strategy_name)
    except Exception:
        st = None

    block = _scenario_block(calib, scenario)
    by_strategy = block.get("by_strategy")
    stats = {}
    if isinstance(by_strategy, dict):
        item = by_strategy.get(strategy_name)
        if isinstance(item, dict):
            stats = item

    points = _build_strategy_points(
        calib, scenario, strategy_name, st)
    n_total = len(points)
    n_captured = sum(1 for p in points if p.get("captured"))
    n_safe = sum(
        1 for p in points
        if p.get("captured") and float(p.get("collision_steps", 0.0)) == 0.0
    )
    capture_rate = float(n_captured) / float(n_total) if n_total > 0 else 0.0
    safe_rate = float(n_safe) / float(n_total) if n_total > 0 else 0.0

    captured_points = [p for p in points if p.get("captured")]
    quantiles_summary = {}
    for metric in ("capture_time", "min_pair_dist", "sector_gap"):
        value = _p50([p.get(metric) for p in captured_points])
        if value is None:
            value = _stats_p50(stats, metric)
        quantiles_summary[metric] = {"p50": value}

    semantics = PARAM_SEMANTICS.get(strategy_name) or {}
    param_profiles = _build_param_profiles(
        points, st, semantics, strategy_name)

    return {
        "strategy": strategy_name,
        "n_total": int(n_total),
        "n_captured": int(n_captured),
        "n_safe": int(n_safe),
        "capture_rate": float(capture_rate),
        "safe_rate": float(safe_rate),
        "basin_risk": _basin_risk_from_rate(safe_rate),
        "quantiles_summary": quantiles_summary,
        "param_profiles": param_profiles,
        "strengths": [],
        "risks": [],
    }


# ----------------------------------------------------------------------
# 场景级横向对比与画像卡渲染
# ----------------------------------------------------------------------
def _profile_names(calib, scenario, strategy_names=None):
    calib = calib if isinstance(calib, dict) else {}
    block = _scenario_block(calib, scenario)
    if strategy_names is not None:
        raw_names = [str(n) for n in strategy_names]
    else:
        raw_names = []
        calib_names = calib.get("strategies")
        if isinstance(calib_names, (list, tuple)) and calib_names:
            raw_names = [str(n) for n in calib_names]
        if not raw_names:
            by_strategy = block.get("by_strategy")
            if isinstance(by_strategy, dict) and by_strategy:
                raw_names = [str(n) for n in by_strategy.keys()]
        if not raw_names:
            raw_names = list(_STRATEGY_ORDER)
    names = []
    seen = set()
    for name in raw_names:
        if name not in seen:
            seen.add(name)
            names.append(name)
    return names


def _annotate_strengths_risks(profiles):
    """根据场景内横向比较写入 strengths / risks。"""
    names = list(profiles.keys())

    def _take_best(getter, take_max=True):
        pairs = []
        for name in names:
            try:
                value = getter(profiles[name])
            except Exception:
                value = None
            if value is not None and math.isfinite(float(value)):
                pairs.append((name, float(value)))
        if not pairs:
            return set()
        target = (max(v for _, v in pairs) if take_max
                  else min(v for _, v in pairs))
        return {name for name, value in pairs
                if abs(value - target) <= 1e-12}

    safe_best = _take_best(
        lambda p: p.get("safe_rate", 0.0), take_max=True)
    max_safe = max(
        [float(profiles[n].get("safe_rate", 0.0)) for n in names] or [0.0])
    if max_safe <= 0.0:
        safe_best = set()

    def _median_capture(profile):
        if int(profile.get("n_captured", 0)) <= 0:
            return None
        qs = profile.get("quantiles_summary") or {}
        item = qs.get("capture_time") or {}
        return item.get("p50") if isinstance(item, dict) else None

    def _median_clearance(profile):
        qs = profile.get("quantiles_summary") or {}
        item = qs.get("min_pair_dist") or {}
        return item.get("p50") if isinstance(item, dict) else None

    def _median_gap(profile):
        qs = profile.get("quantiles_summary") or {}
        item = qs.get("sector_gap") or {}
        return item.get("p50") if isinstance(item, dict) else None

    fastest = _take_best(_median_capture, take_max=False)
    clearest = _take_best(_median_clearance, take_max=True)
    narrowest = _take_best(_median_gap, take_max=False)

    for name in names:
        profile = profiles[name]
        strengths = []
        if name in safe_best:
            strengths.append("highest_safe_rate")
        if name in fastest:
            strengths.append("fastest_median_capture")
        if name in clearest:
            strengths.append("largest_median_clearance")
        if name in narrowest:
            strengths.append("narrowest_median_gap")
        profile["strengths"] = strengths

        risks = []
        if int(profile.get("n_safe", 0)) <= 0:
            risks.append("zero_safe_samples_in_calib")
        elif profile.get("basin_risk") == "narrow":
            risks.append("narrow_safe_basin")
        profile["risks"] = risks


def distill_scenario_prior(calib, scenario, strategy_names=None):
    """蒸馏某场景下所有策略的画像，并给出横向对比与推荐顺序。"""
    calib = calib if isinstance(calib, dict) else {}
    scenario = str(scenario)
    names = _profile_names(calib, scenario, strategy_names)
    profiles = {}
    for name in names:
        profiles[name] = distill_strategy_profile(
            calib, scenario, name)

    _annotate_strengths_risks(profiles)

    recommended_order = sorted(
        names,
        key=lambda n: (
            float(profiles[n].get("safe_rate", 0.0)),
            float(profiles[n].get("capture_rate", 0.0)),
        ),
        reverse=True,
    )

    return {
        "fidelity": calib.get("fidelity"),
        "executor": calib.get("executor"),
        "scenario": scenario,
        "recommended_order": recommended_order,
        "profiles": profiles,
    }


def _trend_text(monotonic_trends):
    labels = []
    if isinstance(monotonic_trends, dict):
        for metric in _TREND_METRICS:
            item = monotonic_trends.get(metric)
            label = None
            significant = False
            if isinstance(item, dict):
                significant = item.get("significant")
                if significant is None:
                    p_value = _safe_float(item.get("p"))
                    significant = (p_value is not None and
                                   p_value < _TREND_ALPHA)
                if significant:
                    label = item.get("label") or item.get("trend")
            elif isinstance(item, str):
                label = item
            if label:
                suffix = " (p<0.05)" if significant else ""
                labels.append("{}{}".format(str(label), suffix))
    if labels:
        return "; ".join(labels)
    return "no statistically significant trend (p >= 0.05)"


def format_profile_cards(calib, scenario, strategy_names=None,
                         include_param_hints=True):
    """渲染定性物理画像卡文本（适合拼入 Day 3 Prior-LGBO Prompt）。

    输出严格避免裸参数向量与逐样本数值表，只保留策略级安全率、盆地风险、
    定性强项/风险、参数物理语义、定性单调方向与推荐安全区间。
    """
    prior = distill_scenario_prior(
        calib, scenario, strategy_names=strategy_names)
    profiles = prior.get("profiles") or {}
    order = prior.get("recommended_order") or list(profiles.keys())
    lines = [
        "Physical Prior Cards (statistically distilled qualitative priors; "
        "raw sample rows omitted)",
        "scenario={} | fidelity={} | executor={}".format(
            prior.get("scenario"),
            prior.get("fidelity"),
            prior.get("executor"),
        ),
        "recommended_order: {}".format(
            " > ".join(order) if order else "(none)"),
    ]

    for name in order:
        profile = profiles.get(name) or {}
        lines.append("")
        lines.append("Strategy: {}".format(name))
        lines.append(
            "  safe_rate={:.1f}% | capture_rate={:.1f}% | basin_risk={}".format(
                100.0 * float(profile.get("safe_rate", 0.0)),
                100.0 * float(profile.get("capture_rate", 0.0)),
                profile.get("basin_risk", "empty"),
            ))
        strengths = profile.get("strengths") or []
        risks = profile.get("risks") or []
        lines.append(
            "  strengths: {}".format(
                ", ".join(str(s) for s in strengths) if strengths else "none"))
        lines.append(
            "  risks: {}".format(
                ", ".join(str(s) for s in risks) if risks else "none"))
        lines.append("  parameters:")
        lines.append("    tertile_bins: low / mid / high")
        param_profiles = profile.get("param_profiles") or []
        if not param_profiles:
            lines.append("    (none)")
            continue
        for item in param_profiles:
            if not isinstance(item, dict):
                continue
            param_name = str(item.get("name", "parameter"))
            label = str(item.get("label", param_name))
            unit = str(item.get("unit", "dimensionless"))
            unit_suffix = " ({})".format(unit)
            if label.endswith(unit_suffix):
                label_with_unit = label
            else:
                label_with_unit = "{}{}".format(label, unit_suffix)
            lines.append("    - {}: {}".format(param_name, label_with_unit))
            safest_bin = item.get("safest_bin", "unknown")
            if str(safest_bin) == "unknown":
                lines.append(
                    "      recommended_safe_interval: unknown "
                    "(not statistically separated; rely on physics_hint)")
            else:
                lines.append(
                    "      recommended_safe_interval: {} "
                    "(qualitative tertiles: low / mid / high)".format(
                        safest_bin))
            lines.append("      monotonic_direction: {}".format(
                _trend_text(item.get("monotonic_trends"))))
            if include_param_hints:
                hint = str(item.get("physics_hint") or "").strip()
                if hint:
                    lines.append("      physics_hint: {}".format(hint))

    return "\n".join(lines)


# ----------------------------------------------------------------------
# 命令行入口
# ----------------------------------------------------------------------
def _load_calibration(path):
    try:
        from . import calibrate
    except ImportError:
        from downstream import calibrate
    return calibrate.load_calibration(path)


def _main(argv=None):
    parser = argparse.ArgumentParser(
        description=(
            "Offline physics prior distiller: render qualitative physical "
            "profile cards for a calibration archive scenario."))
    parser.add_argument(
        "--calib", required=True,
        help="path to calibration JSON archive")
    parser.add_argument(
        "--scenario", default="straight",
        help="scenario name to distill (default: straight)")
    args = parser.parse_args(argv)
    calib = _load_calibration(args.calib)
    print(format_profile_cards(calib, args.scenario))


if __name__ == "__main__":
    _main()
