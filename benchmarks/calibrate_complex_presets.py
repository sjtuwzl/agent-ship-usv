# -*- coding: utf-8 -*-
"""离线复杂预设场景 LHS 标定脚本。

对内置复杂预设地图（strait_blockade / island_dual / force_limited_seq）
在指定 ``(fidelity, executor)`` 下执行离线 LHS 标定，输出与
``downstream/calibrate.py`` 标准 schema 100% 兼容的 JSON 档案，使
``downstream/prior_distiller.py`` 可零改动直接蒸馏物理画像卡。

设计要点：
* 复用 ``sandbox.allocator.allocate_tasks`` 按预设地图自动分配小组；
* 复用 ``sandbox.sim_multi`` 的 rollout 接口（当前仓库暴露 ``rollout_map``；
  若模块提供 ``rollout_multi`` 则优先调用），通过
  ``{"strategy": ..., "params": ...}`` 把当前候选策略/参数统一应用到全部小组；
* LHS 参数设计严格复刻 ``downstream/calibrate.py`` 的确定性 RNG 派生公式
  ``0x5EED + 1009 * scenario_idx + 97 * strategy_idx``，因此真实捕获样本携带
  ``params``，未捕获点也可由 ``llambo_warmstart.reconstruct_sample_params``
  精确重放；
* 默认 ``--n-per 60``（最大策略维度 d=6，满足 Loeppky 10d=60 准则），
  ``--seeds 0,1``；rollout 种子只来自 ``--seeds``，LHS 设计 RNG 与之独立，
  零种子泄漏。

示例（在 ship_code 根目录下运行）::

    python -m benchmarks.calibrate_complex_presets \
        --presets strait_blockade,island_dual --fidelity B2 --executor otter \
        --n-per 60 --seeds 0,1 --out-json data/calib_complex_B2_otter.json
"""
from __future__ import annotations

import argparse
import json
import os
import sys

# 允许 ``python benchmarks/calibrate_complex_presets.py`` 直接运行时
# 也能从 ship_code 根目录导入 config / downstream / sandbox。
_ROOT_DIR = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
if _ROOT_DIR not in sys.path:
    sys.path.insert(0, _ROOT_DIR)

import numpy as np

import config
from downstream import calibrate as calib_mod
from downstream import solver, strategies
from sandbox import allocator, map_spec, sim_multi

PREDICATES = tuple(config.PREDICATE_CATALOG.keys())
DEFAULT_PRESETS = "strait_blockade,island_dual"
DEFAULT_N_PER = 60
DEFAULT_SEEDS = "0,1"
DEFAULT_T_HORIZON = 150.0
DEFAULT_ALLOC_METHOD = "milp"
LOEPKY_FACTOR = 10


# ----------------------------------------------------------------------
# 参数解析与设计校验
# ----------------------------------------------------------------------
def _parse_presets(raw):
    name = str(raw or "").strip()
    if not name:
        raise ValueError("--presets 不能为空")
    valid = set(map_spec.list_preset_maps())
    preset_ids = []
    for item in name.split(","):
        preset_id = item.strip()
        if not preset_id:
            continue
        if preset_id not in valid:
            raise ValueError(
                "unknown preset map: %r (可选: %s)"
                % (preset_id, ", ".join(sorted(valid))))
        if preset_id not in preset_ids:
            preset_ids.append(preset_id)
    if not preset_ids:
        raise ValueError("--presets 至少需要一个预设地图名")
    return preset_ids


def _parse_seeds(raw):
    text = str(raw or "").strip()
    if not text:
        raise ValueError("--seeds 不能为空")
    seeds = []
    for item in text.split(","):
        token = item.strip()
        if not token:
            continue
        try:
            seed = int(token)
        except ValueError:
            raise ValueError("invalid seed: %r (需要逗号分隔整数)" % (token,))
        if seed not in seeds:
            seeds.append(seed)
    if not seeds:
        raise ValueError("--seeds 至少需要一个整数种子")
    return seeds


def _loepky_10d_info(strategy_names, n_per):
    """返回 Loeppky 10d 准则校验信息（按最大策略维度判定）。"""
    dims = {}
    for name in strategy_names:
        dims[str(name)] = int(strategies.get_strategy(name).dim)
    max_dim = max(dims.values()) if dims else 0
    required = int(LOEPKY_FACTOR * max_dim)
    return {
        "strategy_dims": dims,
        "max_dim": int(max_dim),
        "required_n_per": int(required),
        "n_per": int(n_per),
        "compliant": bool(int(n_per) >= required),
    }


# ----------------------------------------------------------------------
# 与沙盘接口对接
# ----------------------------------------------------------------------
def _rollout_multi(spec, allocation, strategy_name, params,
                   fidelity, executor, seed, T=DEFAULT_T_HORIZON,
                   alloc_method=DEFAULT_ALLOC_METHOD):
    """对全部小组统一应用当前候选 ``(strategy, params)`` 的 rollout。

    说明：当前仓库的 ``sandbox/sim_multi.py`` 暴露的是 ``rollout_map``；
    ``group_strategies={"strategy": name, "params": params}`` 正是“全部小组
    统一应用同一候选”的官方语义。若后续模块新增 ``rollout_multi``，这里会
    优先使用它，否则无差别回退到 ``rollout_map``。
    """
    group_cfg = {"strategy": str(strategy_name), "params": dict(params)}
    rollout_multi = getattr(sim_multi, "rollout_multi", None)
    if callable(rollout_multi):
        try:
            return rollout_multi(
                spec, allocation, group_cfg,
                fidelity=fidelity, executor=executor, T=T, seed=int(seed),
            )
        except TypeError:
            # 兼容 rollout_multi 签名差异时回退到标准 rollout_map。
            pass
    return sim_multi.rollout_map(
        spec, allocation, group_cfg,
        fidelity=fidelity, executor=executor, T=T, seed=int(seed),
        alloc_method=alloc_method,
    )


def _normalize_seeds(seeds):
    if isinstance(seeds, str):
        return _parse_seeds(seeds)
    seed_list = []
    for raw in (seeds or ()):
        try:
            seed = int(raw)
        except (TypeError, ValueError):
            raise ValueError("invalid seed: %r" % (raw,))
        if seed not in seed_list:
            seed_list.append(seed)
    if not seed_list:
        raise ValueError("seeds 至少需要一个整数种子")
    return seed_list


def _normalize_presets(presets):
    if presets is None:
        return _parse_presets(DEFAULT_PRESETS)
    if isinstance(presets, str):
        return _parse_presets(presets)
    joined = ",".join(str(p) for p in presets)
    return _parse_presets(joined)


# ----------------------------------------------------------------------
# 主标定流程
# ----------------------------------------------------------------------
def calibrate_complex_presets(
    presets=None,
    fidelity="B2",
    executor="otter",
    n_per=DEFAULT_N_PER,
    seeds=(0, 1),
    T=DEFAULT_T_HORIZON,
    alloc_method=DEFAULT_ALLOC_METHOD,
    out_json=None,
    progress=True,
):
    """在复杂预设地图上执行离线 LHS 标定并返回标准 calib 字典。"""
    preset_ids = _normalize_presets(presets)
    seed_list = _normalize_seeds(seeds)
    fidelity = str(fidelity)
    executor = str(executor)
    if fidelity not in ("B2", "B3"):
        raise ValueError("unknown fidelity: %r (sandbox 支持 B2/B3)" % (fidelity,))
    if executor not in ("ideal", "pid_aw_lpf", "pid_bare", "otter"):
        raise ValueError("unknown executor: %r" % (executor,))
    n_per = int(n_per)
    if n_per <= 0:
        raise ValueError("n_per 必须为正整数")
    T = float(T)
    alloc_method = str(alloc_method or DEFAULT_ALLOC_METHOD)

    strategy_names = [str(s) for s in strategies.STRATEGY_NAMES]
    loepky = _loepky_10d_info(strategy_names, n_per)
    if not loepky["compliant"]:
        print(
            "[warn] --n-per=%d 低于 Loeppky 10d 准则要求的 %d "
            "（最大策略维度 d=%d；默认 --n-per 60 才严格满足）。"
            % (n_per, loepky["required_n_per"], loepky["max_dim"]),
            file=sys.stderr,
        )

    by_scenario = {}
    scenario_meta = {}
    n_total = 0

    for si, preset_id in enumerate(preset_ids):
        spec = map_spec.get_preset_map(preset_id)
        allocation = allocator.allocate_tasks(
            spec, method=alloc_method,
            dynamics_aware=(executor == "otter"),
        )
        scenario_meta[preset_id] = {
            "name": str(spec.get("name", preset_id)),
            "n_usvs": len(spec.get("usvs") or []),
            "n_targets": len(spec.get("targets") or []),
            "n_obstacles": len(spec.get("obstacles") or []),
            "allocation_feasible": bool((allocation or {}).get("feasible")),
            "allocation_mode": (allocation or {}).get("mode"),
            "allocation_method": (allocation or {}).get("method"),
        }
        if progress:
            print(
                "[calibrate] preset=%s (%d USV / %d target / %d obstacle) "
                "alloc feasible=%s mode=%s method=%s"
                % (
                    preset_id,
                    scenario_meta[preset_id]["n_usvs"],
                    scenario_meta[preset_id]["n_targets"],
                    scenario_meta[preset_id]["n_obstacles"],
                    scenario_meta[preset_id]["allocation_feasible"],
                    scenario_meta[preset_id]["allocation_mode"],
                    scenario_meta[preset_id]["allocation_method"],
                ),
                flush=True,
            )

        all_samples = []
        by_strategy = {}

        for gi, name in enumerate(strategy_names):
            st = strategies.get_strategy(name)
            # 与 downstream/calibrate.py 完全相同的确定性 LHS 设计：
            # 仅依赖 (scenario_idx, strategy_idx)，与 rollout seeds 无关。
            rng = np.random.default_rng(0x5EED + 1009 * si + 97 * gi)
            pts = solver.lhs(n_per, st.dim, rng)
            samples = []
            if progress:
                print(
                    "  [%s] strategy=%s: %d LHS x %d seeds = %d rollouts ..."
                    % (preset_id, name, n_per, len(seed_list),
                       n_per * len(seed_list)),
                    flush=True,
                )

            for pi, unit in enumerate(pts):
                params = st.clip({
                    key: float(
                        st.params[key][0] +
                        float(unit[i]) *
                        (st.params[key][1] - st.params[key][0]))
                    for i, key in enumerate(st.names)
                })
                for seed in seed_list:
                    rec = _rollout_multi(
                        spec, allocation, name, params,
                        fidelity=fidelity, executor=executor,
                        seed=int(seed), T=T, alloc_method=alloc_method,
                    )
                    row = {
                        "captured": bool(rec.get("captured", False)),
                        "strategy": str(name),
                        "seed": int(seed),
                        "param_idx": int(pi),
                    }
                    for metric in PREDICATES:
                        row[metric] = calib_mod._safe_float(
                            rec.get(metric, 0.0))
                    row["min_target_dist"] = calib_mod._safe_float(
                        rec.get("min_target_dist", 0.0))
                    row["target_collision_steps"] = calib_mod._safe_float(
                        rec.get("target_collision_steps", 0.0))
                    row["params"] = dict(params)
                    row["max_sideslip_deg"] = calib_mod._safe_float(
                        rec.get("max_sideslip_deg", 0.0))
                    samples.append(row)
                    all_samples.append(row)

            by_strategy[str(name)] = {
                "capture_rate": calib_mod._capture_rate(samples),
                "quantiles": calib_mod._build_quantiles(samples),
                "n_samples": len(samples),
            }

        feasible_samples = []
        for row in all_samples:
            if not bool(row.get("captured", False)):
                continue
            item = {"strategy": str(row.get("strategy"))}
            for metric in PREDICATES:
                item[metric] = calib_mod._safe_float(row.get(metric, 0.0))
            item["param_idx"] = int(row.get("param_idx", -1))
            item["seed"] = int(row.get("seed", 0))
            item["params"] = dict(row.get("params") or {})
            item["max_sideslip_deg"] = calib_mod._safe_float(
                row.get("max_sideslip_deg", 0.0))
            feasible_samples.append(item)

        by_scenario[preset_id] = {
            "capture_rate": calib_mod._capture_rate(all_samples),
            "quantiles": calib_mod._build_quantiles(all_samples),
            "by_strategy": by_strategy,
            "feasible_samples": feasible_samples,
            "n_samples": len(all_samples),
        }
        n_total += len(all_samples)

    calib = {
        "fidelity": fidelity,
        "executor": executor,
        "n_samples": int(n_total),
        "n_samples_per_strategy": int(n_per),
        "seeds": [int(s) for s in seed_list],
        "strategies": strategy_names,
        "scenarios": [str(s) for s in preset_ids],
        "predicates": list(PREDICATES),
        "by_scenario": by_scenario,
        "source": "benchmarks.calibrate_complex_presets",
        "alloc_method": alloc_method,
        "t_horizon": float(T),
        "preset_meta": scenario_meta,
        "loepky_10d": loepky,
        "seed_policy": {
            "lhs_design_rng": (
                "numpy.default_rng(0x5EED + 1009 * scenario_idx "
                "+ 97 * strategy_idx), independent of rollout seeds"
            ),
            "rollout_seeds": [int(s) for s in seed_list],
            "seed_leakage": (
                "none: LHS design seed is independent of rollout seeds"
            ),
        },
    }

    if out_json:
        output_path = os.path.abspath(str(out_json))
        directory = os.path.dirname(output_path)
        if directory and not os.path.isdir(directory):
            os.makedirs(directory, exist_ok=True)
        with open(output_path, "w", encoding="utf-8") as fh:
            json.dump(calib, fh, ensure_ascii=False, indent=2)
            fh.write("\n")

    return calib


# ----------------------------------------------------------------------
# 命令行入口
# ----------------------------------------------------------------------
def build_arg_parser():
    parser = argparse.ArgumentParser(
        description=(
            "Offline LHS calibration for complex preset maps, producing a "
            "downstream/calibrate.py-compatible JSON archive."))
    parser.add_argument(
        "--presets", default=DEFAULT_PRESETS,
        help=("comma-separated preset map ids (default: %s; also supports "
              "force_limited_seq)" % DEFAULT_PRESETS))
    parser.add_argument(
        "--fidelity", default="B2", choices=("B2", "B3"),
        help="simulation fidelity (default: B2)")
    parser.add_argument(
        "--executor", default="otter",
        choices=("ideal", "pid_aw_lpf", "pid_bare", "otter"),
        help="executor dynamics (default: otter)")
    parser.add_argument(
        "--n-per", dest="n_per", type=int, default=DEFAULT_N_PER,
        help=("LHS samples per strategy (default: %d; Loeppky 10d requires "
              "at least 10 * max strategy dim = 60)" % DEFAULT_N_PER))
    parser.add_argument(
        "--seeds", default=DEFAULT_SEEDS,
        help="comma-separated rollout seeds (default: %s)" % DEFAULT_SEEDS)
    parser.add_argument(
        "--out-json", dest="out_json", default=None,
        help=("output JSON path (default: "
              "data/calib_complex_<fidelity>_<executor>.json)"))
    parser.add_argument(
        "--t-horizon", dest="t_horizon", type=float,
        default=DEFAULT_T_HORIZON,
        help="rollout time horizon in seconds (default: %.0f)"
        % DEFAULT_T_HORIZON)
    return parser


def main(argv=None):
    parser = build_arg_parser()
    args = parser.parse_args(argv)
    try:
        preset_ids = _parse_presets(args.presets)
        seed_list = _parse_seeds(args.seeds)
    except ValueError as exc:
        parser.error(str(exc))
    if args.n_per <= 0:
        parser.error("--n-per must be a positive integer")
    out_json = args.out_json or os.path.join(
        "data",
        "calib_complex_%s_%s.json" % (args.fidelity, args.executor),
    )
    calib = calibrate_complex_presets(
        presets=preset_ids,
        fidelity=args.fidelity,
        executor=args.executor,
        n_per=args.n_per,
        seeds=seed_list,
        T=args.t_horizon,
        out_json=out_json,
        progress=True,
    )
    print(
        "[calibrate] wrote %s | scenarios=%s | n_samples=%d | "
        "n_samples_per_strategy=%d | seeds=%s"
        % (
            out_json,
            calib["scenarios"],
            calib["n_samples"],
            calib["n_samples_per_strategy"],
            calib["seeds"],
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
