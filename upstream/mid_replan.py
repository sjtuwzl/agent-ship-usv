# -*- coding: utf-8 -*-
"""P2.10 任务中途动态重规划外挂模块（零改动 downstream 核心，支持断点快照 -> 在线残余时间重规划 -> 轨迹拼接与反事实对比）。"""

from __future__ import annotations

import copy
import math
import random
import time

import numpy as np

import config
from downstream import controller, spec_eval, strategies
from downstream.sim_core.env import EncircleEnv
from downstream.sim_core.safety import apply_safety, target_guard_command
from downstream.sim_core.scenarios import update_target
from downstream.sim_env import _apply_actions, _pair_stats, _sector_gap, _target_stats, _view
from llm_client import LLMClient

try:
    from . import pipeline, refiner
except ImportError:  # pragma: no cover
    import pipeline
    import refiner


def _snapshot_env(env):
    return {
        "t": float(env.t),
        "step_idx": int(env.step_idx),
        "hold": float(env.hold),
        "captured": bool(env.captured),
        "capture_time": env.capture_time,
        "last_seen": copy.deepcopy(env.last_seen),
        "usvs": [
            {"uid": int(u.uid), "x": float(u.x), "y": float(u.y),
             "v": float(u.v), "heading": float(u.heading)}
            for u in env.usvs
        ],
        "target": {
            "x": float(env.target.x), "y": float(env.target.y),
            "v": float(env.target.v), "heading": float(env.target.heading),
        },
    }


def _restore_env(env, snap):
    env.t = float(snap["t"])
    env.step_idx = int(snap["step_idx"])
    env.hold = float(snap["hold"])
    env.captured = bool(snap["captured"])
    env.capture_time = snap["capture_time"]
    env.last_seen = copy.deepcopy(snap["last_seen"])
    by_uid = {u["uid"]: u for u in snap["usvs"]}
    for u in env.usvs:
        s = by_uid[int(u.uid)]
        u.x, u.y, u.v, u.heading = s["x"], s["y"], s["v"], s["heading"]
    tg = snap["target"]
    env.target.x, env.target.y, env.target.v, env.target.heading = (
        tg["x"], tg["y"], tg["v"], tg["heading"])


def rollout_segment(scenario, seed, params, strategy="apf", fidelity="B2",
                    t_end=config.T_SIM, init_state=None, record_frames=True,
                    frame_every_s=0.2):
    """从初始状态或指定中途快照 init_state 仿真至 t_end 或捕获，返回 (metrics, frames, end_state)。"""
    env = EncircleEnv(scenario=scenario, seed=int(seed))
    if init_state is not None:
        _restore_env(env, init_state)
    sim = env.sim
    dt = float(env.dt)
    index = {u.uid: u for u in env.usvs}
    strat = strategies.get_strategy(strategy)
    pstate = {}

    rng = random.Random(int(seed) * 10007 + 131) if fidelity == "B3" else None
    b3_delay = float(config.B3_DELAY)
    b3_loss = float(config.B3_LOSS)
    b3_sensor = float(config.B3_SENSOR)
    pending = []

    steps_per_dec = max(1, int(round(float(sim.get("decide_every", config.DECIDE_EVERY)) / dt)))
    frame_stride = max(1, int(round(float(frame_every_s) / dt)))
    frames = []
    path_length = 0.0
    minsep = 1e9
    min_tg_dist = 1e9
    collision_steps = 0
    target_collision_steps = 0
    active_goals = {}
    resolve_fn = env._resolve_overlaps
    step_stats = {"minsep": 1e9, "min_tg": 1e9, "collision_steps": 0, "target_collision_steps": 0, "pre": None}

    def _resolve_with_stats():
        pos, dmin, pair_hit = _pair_stats(env.usvs)
        dmin_tg, tg_hit = _target_stats(env.usvs, env.target)
        step_stats["pre"] = pos
        if dmin < step_stats["minsep"]:
            step_stats["minsep"] = dmin
        if dmin_tg < step_stats["min_tg"]:
            step_stats["min_tg"] = dmin_tg
        if tg_hit:
            step_stats["target_collision_steps"] += 1
        if pair_hit or tg_hit:
            step_stats["collision_steps"] += 1
        resolve_fn()

    env._resolve_overlaps = _resolve_with_stats
    valid_gaps = []
    last_gap = _sector_gap(env.usvs, env.target)

    def _cap_frame():
        frames.append({
            "t": round(float(env.t), 2),
            "usvs": [
                {"id": int(u.uid), "x": round(float(u.x), 2), "y": round(float(u.y), 2),
                 "h": round(float(u.heading), 3), "v": round(float(u.v), 2)}
                for u in env.usvs
            ],
            "tg": {
                "x": round(float(env.target.x), 2), "y": round(float(env.target.y), 2),
                "h": round(float(env.target.heading), 3), "v": round(float(env.target.v), 2),
            },
            "occ": sorted(int(s) for s in env.sectors()),
            "hold": round(float(env.hold), 2),
            "min_sep": round(float(env.min_pair_dist()), 2),
            "min_tg": round(float(_target_stats(env.usvs, env.target)[0]), 2),
            "gap": round(float(_sector_gap(env.usvs, env.target)), 1),
            "captured": bool(env.captured),
        })

    if record_frames:
        _cap_frame()

    while env.t < float(t_end) - 1e-9 and not env.captured:
        if fidelity == "B3":
            view = _view(env, rng, b3_sensor)
            drop = rng.random() < b3_loss
        else:
            view = _view(env, None, 0.0)
            drop = False
        if not drop:
            raw_acts, goals = strat.act(view, params, pstate)
            acts, _fix, _damp = apply_safety(env, raw_acts, sim, goals=goals)
            if fidelity == "B3":
                pending.append((env.t + b3_delay, acts, goals))
            else:
                _apply_actions(index, acts)
                active_goals = goals

        for _ in range(steps_per_dec):
            if fidelity == "B3" and pending:
                due = [it for it in pending if it[0] <= env.t + 1e-9]
                if due:
                    pending = [it for it in pending if it[0] > env.t + 1e-9]
                    for _ta, a, g in due:
                        _apply_actions(index, a)
                        active_goals = g
            prev_pos = [(u.x, u.y) for u in env.usvs]
            saved_cmds = []
            if sim.get("sep", True):
                for u in env.usvs:
                    orig_sr, orig_hd = u.cmd_speed_ratio, u.cmd_heading
                    sr_tg, hd_tg, tg_hit = target_guard_command(
                        u, env.target, sim, orig_sr,
                        math.degrees(orig_hd) % 360.0,
                        goal=active_goals.get(u.uid),
                    )
                    if tg_hit:
                        saved_cmds.append((u, orig_sr, orig_hd))
                        u.apply_command(sr_tg, hd_tg)
            env.step(None)
            for u, orig_sr, orig_hd in saved_cmds:
                u.cmd_speed_ratio = orig_sr
                u.cmd_heading = orig_hd
            cur_pos = step_stats["pre"] if step_stats["pre"] is not None else [(u.x, u.y) for u in env.usvs]
            if step_stats["minsep"] < minsep:
                minsep = step_stats["minsep"]
            if step_stats["min_tg"] < min_tg_dist:
                min_tg_dist = step_stats["min_tg"]
            collision_steps = step_stats["collision_steps"]
            target_collision_steps = step_stats["target_collision_steps"]
            for (x0, y0), (x1, y1) in zip(prev_pos, cur_pos):
                path_length += math.hypot(x1 - x0, y1 - y0)
            gap = _sector_gap(env.usvs, env.target)
            last_gap = gap
            if all(u.dist_to(env.target) <= 30.0 for u in env.usvs) or env.t >= 0.7 * float(t_end):
                valid_gaps.append(gap)
            if record_frames and (env.step_idx % frame_stride == 0 or env.captured or env.t >= float(t_end) - 1e-9):
                _cap_frame()
            if env.captured or env.t >= float(t_end) - 1e-9:
                break

    metrics = {
        "captured": bool(env.captured),
        "capture_time": float(env.capture_time) if env.captured and env.capture_time is not None else float(t_end),
        "min_pair_dist": float(minsep) if minsep < 1e8 else 0.0,
        "min_target_dist": float(min_tg_dist) if min_tg_dist < 1e8 else 0.0,
        "sector_gap": float(sum(valid_gaps) / len(valid_gaps)) if valid_gaps else float(last_gap),
        "path_length": float(path_length),
        "collision_steps": int(collision_steps),
        "target_collision_steps": int(target_collision_steps),
        "thrust_peak": 0.0,
        "turn_time": 0.0,
        "strategy": str(strategy),
    }
    return metrics, frames, _snapshot_env(env)


def _online_replan_from_state(scenario, seed, init_state, grounded_spec,
                              fidelity="B2", n_samples_per_strat=16):
    """在实时断点快照 s(t_switch) 上跨全部 4 策略族执行轻量在线 LHS + 局部精修重规划。"""
    t0 = time.perf_counter()
    score_fn = spec_eval.compile_score(grounded_spec)
    rng = np.random.default_rng(int(seed) * 997 + 42)
    best = None

    for st_name in strategies.list_strategies():
        st = strategies.get_strategy(st_name)
        dim = len(st.names)
        # 拉丁超立方采样
        u = np.zeros((n_samples_per_strat, dim))
        for j in range(dim):
            perm = rng.permutation(n_samples_per_strat)
            u[:, j] = (perm + rng.uniform(0.0, 1.0, size=n_samples_per_strat)) / float(n_samples_per_strat)

        local_best = None
        for i in range(n_samples_per_strat):
            params = st.clip({
                n: float(st.params[n][0] + u[i, j] * (st.params[n][1] - st.params[n][0]))
                for j, n in enumerate(st.names)
            })
            m, _, _ = rollout_segment(
                scenario, seed, params, strategy=st_name, fidelity=fidelity,
                t_end=config.T_SIM, init_state=init_state, record_frames=False,
            )
            ok, _ = spec_eval.check_satisfied(m, grounded_spec)
            sc = float(score_fn(m))
            cand = {"strategy": st_name, "params": params, "metrics": m, "passed": bool(ok), "score": sc}
            if local_best is None or (0 if ok else 1, sc) < (0 if local_best["passed"] else 1, local_best["score"]):
                local_best = cand

        # 对该策略最优点做 4 次邻域微调
        if local_best is not None:
            for _ in range(4):
                p_try = {}
                for n in st.names:
                    lo, hi = st.params[n]
                    p_try[n] = float(local_best["params"][n] + rng.normal(0.0, 0.08 * (hi - lo)))
                p_try = st.clip(p_try)
                m, _, _ = rollout_segment(
                    scenario, seed, p_try, strategy=st_name, fidelity=fidelity,
                    t_end=config.T_SIM, init_state=init_state, record_frames=False,
                )
                ok, _ = spec_eval.check_satisfied(m, grounded_spec)
                sc = float(score_fn(m))
                cand = {"strategy": st_name, "params": p_try, "metrics": m, "passed": bool(ok), "score": sc}
                if (0 if ok else 1, sc) < (0 if local_best["passed"] else 1, local_best["score"]):
                    local_best = cand

        if best is None or (0 if local_best["passed"] else 1, local_best["score"]) < (0 if best["passed"] else 1, best["score"]):
            best = local_best

    best["replan_ms"] = round((time.perf_counter() - t0) * 1000.0, 1)
    return best


def run_mid_replan_case(mission_initial, mission_mid, t_switch=18.0,
                        scenario="greedy", seed=0, fidelity="B2",
                        budget_init=12, n_replan_per_strat=16, client=None):
    """运行完整的中途动态重规划案例（含不重规划的反事实基线对比）。"""
    cl = client or LLMClient(temperature=0.0, use_cache=True)

    # 1) 初始任务规划
    r1 = pipeline.run_mission(
        mission_initial, fidelity=fidelity, executor="ideal", scenario=scenario,
        client=cl, solve=True, bo_budget=budget_init, eval_seeds=(int(seed),),
    )
    dn1 = r1.get("downstream") or {}
    strat1 = dn1.get("best_strategy") or "intercept"
    params1 = dn1.get("best_params") or strategies.get_strategy(strat1).default_params()
    scn = r1.get("scenario") or scenario

    # 2) 执行第一段 [0, t_switch] 并抓取实时物理快照
    m_seg1, frames_seg1, snap = rollout_segment(
        scn, seed, params1, strategy=strat1, fidelity=fidelity,
        t_end=float(t_switch), init_state=None, record_frames=True,
    )

    # 3) 中途自然语言增量更新规约（不跑 t=0 求解，改用 s(t_switch) 在线残余时间重规划！）
    r2 = refiner.refine_mission(r1["spec_state"], mission_mid, client=cl, solve=False)
    gs2 = (r2.get("spec_state") or r1["spec_state"])["grounded_spec"]

    # 4) 在线从 s(t_switch) 重规划第二段
    replan_best = _online_replan_from_state(
        scn, seed, snap, gs2, fidelity=fidelity, n_samples_per_strat=n_replan_per_strat,
    )
    m_seg2, frames_seg2, _ = rollout_segment(
        scn, seed, replan_best["params"], strategy=replan_best["strategy"],
        fidelity=fidelity, t_end=config.T_SIM, init_state=snap, record_frames=True,
    )

    # 5) 反事实基线：如果不重规划，继续沿用 (strat1, params1) 跑完剩余时间
    m_base2, frames_base2, _ = rollout_segment(
        scn, seed, params1, strategy=strat1, fidelity=fidelity,
        t_end=config.T_SIM, init_state=snap, record_frames=True,
    )

    # 拼接完整前后两段帧序列
    stitched_replan = frames_seg1 + frames_seg2[1:]
    stitched_baseline = frames_seg1 + frames_base2[1:]

    return {
        "scenario": scn,
        "fidelity": fidelity,
        "seed": int(seed),
        "t_switch": float(t_switch),
        "mission_initial": mission_initial,
        "mission_mid": mission_mid,
        "diff_summary": r2.get("diff_summary", ""),
        "initial_strategy": strat1,
        "replan_strategy": replan_best["strategy"],
        "replan_ms": replan_best["replan_ms"],
        "replan_passed_new_spec": bool(replan_best["passed"]),
        "seg1_metrics": m_seg1,
        "replan_seg2_metrics": m_seg2,
        "baseline_seg2_metrics": m_base2,
        "new_thresholds": dict(gs2.get("thresholds") or {}),
        "frames_replan": stitched_replan,
        "frames_baseline": stitched_baseline,
    }
