# -*- coding: utf-8 -*-
"""闭环围捕仿真封装（本地自包含 sim_core 场景与安全层）。

特性：
1. 三级保真度：B1（几何理想）/ B2（名义运动学）/ B3（通信延迟+丢包+感知噪声）；
2. 五种底层执行器模式：
   - "ideal"      : 一阶运动学限幅（与历史实验完全一致）
   - "pid_bare"   : Nomoto + 裸 PID（无抗饱和，带扰动/噪声）
   - "pid_aw_lpf" : Nomoto + 固定 PID_AW_LPF + 20 Hz LOS 航点制导（带扰动/噪声）
   - "pid_current": pid_aw_lpf 航向律 + Otter 速度包络/海流漂移/转弯侧滑近似（低保真）
   - "otter"      : Fossen Otter 6-DOF 欠驱动 USV 动力学 + 20 Hz LOS 制导（海流/噪声）
3. 输出全部 7 项白名单谓词观测量：
   capture_time, min_pair_dist, sector_gap, path_length, collision_steps, thrust_peak, turn_time
    以及 captured, sectors_max, mean_dist_end, decisions, fidelity, executor, strategy。
4. 碰撞计数在 _resolve_overlaps 几何推开之前精确统计，避免被静默抹平。
"""
import math
import os
import random

from . import config
from . import controller
from . import strategies


# ----------------------------------------------------------------------
# 本地自包含 2D 仿真内核（零外部路径依赖）
# ----------------------------------------------------------------------
from .sim_core.env import EncircleEnv
from .sim_core.otter_adapter import OtterExecutor
from .sim_core.safety import apply_safety, target_guard_command
from .sim_core.scenarios import update_target

DECIDE_EVERY = 2.5
T_SIM = config.T_SIM

# B1 覆盖：几何理想 B1 物理覆盖
B1_OVERRIDE = dict(usv_a_max=1e9, usv_w_max=1e9, sep=False,
                   damp_near_target=False, min_sep=0.0,
                   target_min_sep=0.0, target_safe_dist=0.0, target_guard_dist=0.0)

# 碰撞统计的绝对船体间距门限（m）。B1 的 env min_sep=0，但风险统计仍按 2 m。
COLLISION_SEP = 2.0
# 扇区角间隙统计：三艇都进入 30 m 或 episode 后 30% 时间窗
SECTOR_NEAR_R = 30.0
SECTOR_LATE_FRAC = 0.70


# ----------------------------------------------------------------------
# 视图 / 几何统计
# ----------------------------------------------------------------------
def _view(env, rng, noise):
    """从 env 生成给策略看的视图；noise>0 时加感知噪声（B3）。"""
    tgt = env.target
    if env.target_visible():
        tx, ty = tgt.x, tgt.y
    elif env.last_seen:
        tx, ty = max(env.last_seen.values(), key=lambda r: r[2])[:2]
    else:
        tx, ty = tgt.x, tgt.y
    if noise > 0.0 and rng is not None:
        tx += rng.gauss(0.0, noise)
        ty += rng.gauss(0.0, noise)
    usvs = []
    for u in env.usvs:
        x, y = u.x, u.y
        if noise > 0.0 and rng is not None:
            x += rng.gauss(0.0, noise)
            y += rng.gauss(0.0, noise)
        usvs.append({"id": u.uid, "x": x, "y": y})
    return {"target": {"x": tx, "y": ty, "t": env.t}, "usvs": usvs}


def _pair_stats(usvs):
    """返回 (当前位置列表, 最小艇间距, 是否存在 <2m 的艇间碰撞风险)。

    纯 math 实现，绝不创建 numpy 数组；每步只做 3 次 hypot。
    """
    pos = [(u.x, u.y) for u in usvs]
    dmin = 1.0e9
    hit = False
    n = len(usvs)
    for i in range(n):
        xi, yi = pos[i]
        for j in range(i + 1, n):
            xj, yj = pos[j]
            d = math.hypot(xj - xi, yj - yi)
            if d < dmin:
                dmin = d
            if d < COLLISION_SEP:
                hit = True
    return pos, dmin, hit


def _target_stats(usvs, target):
    """返回 (最小艇-目标距离, 是否存在 <2m 的目标碰撞风险)。"""
    dmin = 1.0e9
    hit = False
    tx, ty = target.x, target.y
    for u in usvs:
        d = math.hypot(u.x - tx, u.y - ty)
        if d < dmin:
            dmin = d
        if d < COLLISION_SEP:
            hit = True
    return dmin, hit


def _sector_gap(usvs, target):
    """三艇相对目标的方位角排序后的最大相邻角间隙（deg），恒在 [120, 360]。"""
    angs = []
    for u in usvs:
        angs.append(math.degrees(math.atan2(u.y - target.y, u.x - target.x)) % 360.0)
    if len(angs) < 2:
        return 120.0
    if len(angs) == 2:
        gap = abs(angs[0] - angs[1])
        return max(120.0, min(360.0, max(gap, 360.0 - gap)))
    angs.sort()
    best = 0.0
    for i in range(len(angs) - 1):
        d = angs[i + 1] - angs[i]
        if d > best:
            best = d
    wrap_gap = 360.0 - (angs[-1] - angs[0])
    if wrap_gap > best:
        best = wrap_gap
    return max(120.0, min(360.0, best))


def _apply_actions(index, acts):
    if not acts:
        return
    for uid, cmd in acts.items():
        u = index.get(uid)
        if u is not None:
            u.apply_command(*cmd)


def _controllers_summary(executors):
    peak = 0.0
    turns = []
    for ex in executors.values():
        if ex.delta_peak_deg > peak:
            peak = ex.delta_peak_deg
        turns.extend(ex.turn_times)
    turn_time = float(sum(turns) / float(len(turns))) if turns else 0.0
    return float(peak), turn_time


# ----------------------------------------------------------------------
# 主 rollout
# ----------------------------------------------------------------------
def rollout(scenario, seed, params, strategy="sector_lock",
            fidelity="B2", executor="ideal", T=config.T_SIM,
            ctrl_params=None, kt=None, disturbance=None, noise_std=None,
            record_frames=False, frame_every_s=0.2,
            v_current=None, beta_current=None):
    """运行单个围捕 episode 并返回完整指标字典。

    参数：
      scenario   : "straight" | "greedy" | "cross"
      seed       : int
      params     : dict（对应 strategy 的参数字典）
      strategy   : "apf" | "sector_lock" | "intercept" | "wide_spread"
      fidelity   : "B1" | "B2" | "B3"
      executor   : "ideal" | "pid_bare" | "pid_aw_lpf" | "pid_current" | "otter"
      T          : 仿真总时长（默认 120.0 s）
      ctrl_params: 可选覆盖底层控制器增益 dict
      kt         : 可选覆盖 Nomoto (K, T) 元组
      disturbance: 可选覆盖风流扰动幅值（默认 executor!="ideal" 时取 0.08 rad/s^2）
      noise_std  : 可选覆盖航向测量噪声标准差（默认 executor!="ideal" 时取 0.5 deg）
      v_current  : 可选覆盖 Otter 海流速度（m/s，默认 0.25）
      beta_current: 可选覆盖 Otter 海流方向（deg，默认 45.0）

    返回 dict 必含键：
      captured (bool), capture_time (float), min_pair_dist (float),
      sector_gap (float, deg), path_length (float, m), collision_steps (int),
      thrust_peak (float, deg), turn_time (float, s),
      max_sideslip_deg (float, deg，otter/pid_current 之外的执行器为 0.0),
      sectors_max (int), mean_dist_end (float), decisions (int),
      fidelity (str), executor (str), strategy (str)
    """
    if fidelity not in ("B1", "B2", "B3"):
        raise ValueError("unknown fidelity: %r" % (fidelity,))
    if executor not in ("ideal", "pid_bare", "pid_aw_lpf", "pid_current",
                        "otter"):
        raise ValueError("unknown executor: %r" % (executor,))

    over = dict(B1_OVERRIDE) if fidelity == "B1" else {}
    env = EncircleEnv(scenario=scenario, seed=int(seed), sim=over)
    sim = env.sim
    T = float(T)
    dt = float(env.dt)
    index = {u.uid: u for u in env.usvs}

    strat = strategies.get_strategy(strategy)
    pstate = {}

    # ---- B3 通信/感知缺陷 ----
    b3_delay = float(getattr(config, "B3_DELAY", 1.0))
    b3_loss = float(getattr(config, "B3_LOSS", 0.20))
    b3_sensor = float(getattr(config, "B3_SENSOR", 1.0))
    rng = random.Random(int(seed) * 7919 + 13) if fidelity == "B3" else None
    pending = []          # [(t_apply, actions, goals)]

    # ---- 底层执行器 ----
    cur_vx = 0.0
    cur_vy = 0.0
    executors = {}
    if executor == "otter":
        cur_v = 0.25 if v_current is None else float(v_current)
        cur_beta = 45.0 if beta_current is None else float(beta_current)
        noise = math.radians(0.5) if noise_std is None else float(noise_std)
        for u in env.usvs:
            # Otter 官方 6 节最大航速 = 3.0864 m/s
            u.v_max = 3.0864
            executors[u.uid] = OtterExecutor(
                u.x, u.y, u.heading,
                V_current=cur_v, beta_current_deg=cur_beta,
                noise_std=noise, seed=int(seed) * 1009 + int(u.uid))
    elif executor != "ideal":
        if kt is None:
            K, Tn = controller.NOMINAL_KT
        else:
            K, Tn = float(kt[0]), float(kt[1])
        dist = 0.08 if disturbance is None else float(disturbance)
        noise = math.radians(0.5) if noise_std is None else float(noise_std)
        if ctrl_params:
            cparams = dict(ctrl_params)
        elif executor in ("pid_aw_lpf", "pid_current"):
            cparams = dict(controller.DEFAULT_PID_AW_LPF)
        else:
            cparams = dict(controller.DEFAULT_BARE_PID)
        if executor == "pid_current":
            cur_v = 0.25 if v_current is None else float(v_current)
            cur_beta = math.radians(
                45.0 if beta_current is None else float(beta_current))
            cur_vx = cur_v * math.cos(cur_beta)
            cur_vy = cur_v * math.sin(cur_beta)
        heading_mode = ("pid_aw_lpf" if executor == "pid_current"
                        else executor)
        for u in env.usvs:
            if executor == "pid_current":
                # 对齐 Otter 物理包络：最大航速 6 节、加减速度上限。
                u.v_max = 3.0864
                u.a_max = 0.8
            executors[u.uid] = controller.HeadingExecutor(
                psi0=u.heading, mode=heading_mode, params=cparams,
                K=K, T=Tn, disturbance=dist, noise_std=noise,
                seed=int(seed) * 1009 + int(u.uid))
    resolve_fn = env._resolve_overlaps

    # ---- 统计量 ----
    stats = {
        "minsep": 1.0e9,
        "min_tg": 1.0e9,
        "collision_steps": 0,
        "target_collision_steps": 0,
        "pair_hit_steps": 0,
        "pre": None,
    }
    if executor == "ideal":
        def _resolve_with_stats():
            pos, dmin, pair_hit = _pair_stats(env.usvs)
            dmin_tg, tg_hit = _target_stats(env.usvs, env.target)
            stats["pre"] = pos
            if dmin < stats["minsep"]:
                stats["minsep"] = dmin
            if dmin_tg < stats["min_tg"]:
                stats["min_tg"] = dmin_tg
            if pair_hit:
                stats["pair_hit_steps"] += 1
            if tg_hit:
                stats["target_collision_steps"] += 1
            if pair_hit or tg_hit:
                stats["collision_steps"] += 1
            resolve_fn()
        env._resolve_overlaps = _resolve_with_stats

    # ---- 轻量级轨迹诊断统计 ----
    first_collision_t = -1.0
    first_collision_speed = 0.0
    first_collision_sideslip_deg = 0.0
    saw_usv_usv_col = False
    saw_usv_target_col = False
    min_dist_t = 0.0
    min_dist_speed = 0.0
    min_dist_sideslip_deg = 0.0
    last_slip_deg = {u.uid: 0.0 for u in env.usvs}
    pid_cur_max_slip_deg = 0.0

    path_length = 0.0
    minsep = 1.0e9
    min_tg_dist = 1.0e9
    collision_steps = 0
    target_collision_steps = 0
    sectors_max = 0
    decisions = 0
    active_goals = {}
    active_override = set()
    last_gap = _sector_gap(env.usvs, env.target)
    valid_gaps = []

    steps_per_dec = max(1, int(round(
        float(sim.get("decide_every", DECIDE_EVERY)) / dt)))
    frame_stride = max(1, int(round(float(frame_every_s) / dt)))
    frames = []

    def _capture_frame():
        frames.append({
            "t": round(float(env.t), 2),
            "usvs": [
                {
                    "id": int(u.uid),
                    "x": round(float(u.x), 2),
                    "y": round(float(u.y), 2),
                    "h": round(float(u.heading), 3),
                    "v": round(float(u.v), 2),
                }
                for u in env.usvs
            ],
            "tg": {
                "x": round(float(env.target.x), 2),
                "y": round(float(env.target.y), 2),
                "h": round(float(env.target.heading), 3),
                "v": round(float(env.target.v), 2),
            },
            "occ": sorted(int(s) for s in env.sectors()),
            "hold": round(float(env.hold), 2),
            "min_sep": round(float(env.min_pair_dist()), 2),
            "min_tg": round(float(_target_stats(env.usvs, env.target)[0]), 2),
            "gap": round(float(_sector_gap(env.usvs, env.target)), 1),
            "captured": bool(env.captured),
        })

    if record_frames:
        _capture_frame()

    def _step_pid():
        nonlocal pid_cur_max_slip_deg
        for u in env.usvs:
            ex = executors[u.uid]
            g = active_goals.get(u.uid)
            if u.uid in active_override:
                psi_ref = u.cmd_heading          # 安全层介入（避碰/避墙/驻留）时必须尊重安全航向
            elif g is not None:
                dx = float(g[0]) - u.x
                dy = float(g[1]) - u.y
                if math.hypot(dx, dy) < 3.0:
                    psi_ref = u.cmd_heading          # 安全层驻留航向
                else:
                    psi_ref = math.atan2(dy, dx)     # 实时 LOS 制导
            else:
                psi_ref = u.cmd_heading

            sr_ref = u.cmd_speed_ratio
            tg_hit = False
            if sim.get("sep", True):
                sr_tg, hd_tg, tg_hit = target_guard_command(
                    u, env.target, sim, sr_ref,
                    math.degrees(psi_ref) % 360.0, goal=g, safe_margin=1.6
                )
                if tg_hit:
                    sr_ref = sr_tg
                    psi_ref = math.radians(hd_tg)

            if executor == "otter":
                x, y, hd, spd, _slip = ex.step(psi_ref, sr_ref, dt)
                last_slip_deg[u.uid] = abs(float(_slip))
                u.x = float(x)
                u.y = float(y)
                u.heading = controller.wrap_pi(float(hd))
                u.v = max(0.0, float(spd))
                u.keep_inside(env.bounds)
                # 触壁反射会改 heading，令 Otter 内部 NED 状态同步
                ex.sync_position(u.x, u.y, u.heading)
                continue

            new_psi, _r, _d = ex.step(psi_ref, dt)
            # 速度仍按一阶加速度限幅逼近安全层给出的速度指令；
            # 近目标紧急倒车制动时允许更大减速度，常规加减速仍保持 a_max。
            accel_max = u.a_max
            decel_max = u.a_max
            if tg_hit and sr_ref <= 0.25 and u.dist_to(env.target) < 4.0:
                decel_max = 1.8 * u.a_max
            v_target = sr_ref * u.v_max
            dv = v_target - u.v
            if dv > accel_max * dt:
                dv = accel_max * dt
            elif dv < -decel_max * dt:
                dv = -decel_max * dt
            u.v = min(max(u.v + dv, 0.0), u.v_max)

            u.heading = controller.wrap_pi(new_psi)
            if executor == "pid_current":
                turn_drag = max(
                    0.70, 1.0 - 0.30 * min(1.0, abs(_r) / 0.5))
                v_surge = u.v * turn_drag
                v_sway = (-0.18 * v_surge
                          * max(-1.0, min(1.0, _r / 0.5)))
                vx = (v_surge * math.cos(u.heading)
                      - v_sway * math.sin(u.heading) + cur_vx)
                vy = (v_surge * math.sin(u.heading)
                      + v_sway * math.cos(u.heading) + cur_vy)
                u.x += vx * dt
                u.y += vy * dt
                if math.hypot(vx, vy) >= 0.4:
                    slip_deg = abs(math.degrees(controller.wrap_pi(
                        math.atan2(vy, vx) - u.heading)))
                    last_slip_deg[u.uid] = slip_deg
                    if slip_deg > pid_cur_max_slip_deg:
                        pid_cur_max_slip_deg = slip_deg
            else:
                u.x += u.v * math.cos(u.heading) * dt
                u.y += u.v * math.sin(u.heading) * dt
            u.keep_inside(env.bounds)
            # 触壁反射会改 heading，令执行器内部航向同步
            ex.psi = controller.wrap_pi(u.heading)

    while env.t < T - 1e-9 and not env.captured:
        # ---- 决策（与 envwrap 一致：B3 丢包则沿用旧指令） ----
        if fidelity == "B3":
            view = _view(env, rng, b3_sensor)
            drop = rng.random() < b3_loss
        else:
            view = _view(env, None, 0.0)
            drop = False

        if not drop:
            raw_acts, goals = strat.act(view, params, pstate)
            acts, _fix, _damp = apply_safety(env, raw_acts, sim, goals=goals)
            ov = set()
            for uid, (_sr, hd_safe) in acts.items():
                if uid in raw_acts:
                    hd_raw = raw_acts[uid][1]
                    if abs(controller.wrap_pi(math.radians(hd_safe - hd_raw))) > math.radians(3.0):
                        ov.add(uid)
            if fidelity == "B3":
                pending.append((env.t + b3_delay, acts, goals, ov))
            else:
                _apply_actions(index, acts)
                active_goals = goals
                active_override = ov
            decisions += 1

        # ---- 决策周期内 20 Hz 推进 ----
        for _k in range(steps_per_dec):
            if fidelity == "B3" and pending:
                due = [item for item in pending if item[0] <= env.t + 1e-9]
                if due:
                    pending = [item for item in pending if item[0] > env.t + 1e-9]
                    for _ta, a, g, ov in due:
                        _apply_actions(index, a)
                        active_goals = g
                        active_override = ov

            prev_pos = [(u.x, u.y) for u in env.usvs]

            if executor == "ideal":
                saved_cmds = None
                if sim.get("sep", True):
                    saved_cmds = []
                    for u in env.usvs:
                        orig_sr = u.cmd_speed_ratio
                        orig_hd = u.cmd_heading
                        sr_tg, hd_tg, tg_hit = target_guard_command(
                            u, env.target, sim, orig_sr,
                            math.degrees(orig_hd) % 360.0,
                            goal=active_goals.get(u.uid),
                        )
                        if tg_hit:
                            saved_cmds.append((u, orig_sr, orig_hd))
                            u.apply_command(sr_tg, hd_tg)
                prev_col_steps = stats["collision_steps"]
                prev_tcol_steps = stats["target_collision_steps"]
                prev_pair_steps = stats["pair_hit_steps"]
                env.step(None)
                if saved_cmds:
                    for u, orig_sr, orig_hd in saved_cmds:
                        u.cmd_speed_ratio = orig_sr
                        u.cmd_heading = orig_hd
                cur_pos = stats["pre"] if stats["pre"] is not None else \
                    [(u.x, u.y) for u in env.usvs]
                if stats["minsep"] < minsep:
                    minsep = stats["minsep"]
                    min_dist_t = float(env.t)
                    min_dist_speed = float(
                        sum(u.v for u in env.usvs) / max(1, len(env.usvs)))
                    min_dist_sideslip_deg = float(
                        max(last_slip_deg.values())) if last_slip_deg else 0.0
                if stats["min_tg"] < min_tg_dist:
                    min_tg_dist = stats["min_tg"]
                col_inc = stats["collision_steps"] - prev_col_steps
                tcol_inc = (stats["target_collision_steps"]
                            - prev_tcol_steps)
                pair_inc = stats["pair_hit_steps"] - prev_pair_steps
                if pair_inc > 0:
                    saw_usv_usv_col = True
                if tcol_inc > 0:
                    saw_usv_target_col = True
                if (col_inc > 0 or pair_inc > 0 or tcol_inc > 0) \
                        and first_collision_t < 0.0:
                    first_collision_t = float(env.t)
                    first_collision_speed = float(
                        sum(u.v for u in env.usvs) / max(1, len(env.usvs)))
                    first_collision_sideslip_deg = float(
                        max(last_slip_deg.values())) if last_slip_deg else 0.0
                collision_steps = stats["collision_steps"]
                target_collision_steps = stats["target_collision_steps"]
            else:
                _step_pid()
                # 目标策略与 env.step 中一致
                update_target(env.target, env.usvs, env.policy, dt, env.bounds)
                # 碰撞统计必须在 _resolve_overlaps 之前
                cur_pos, dmin, pair_hit = _pair_stats(env.usvs)
                dmin_tg, tg_hit = _target_stats(env.usvs, env.target)
                if dmin < minsep:
                    minsep = dmin
                    min_dist_t = float(env.t)
                    min_dist_speed = float(
                        sum(u.v for u in env.usvs) / max(1, len(env.usvs)))
                    min_dist_sideslip_deg = float(
                        max(last_slip_deg.values())) if last_slip_deg else 0.0
                if dmin_tg < min_tg_dist:
                    min_tg_dist = dmin_tg
                if pair_hit:
                    saw_usv_usv_col = True
                if tg_hit:
                    saw_usv_target_col = True
                    target_collision_steps += 1
                if pair_hit or tg_hit:
                    collision_steps += 1
                    if first_collision_t < 0.0:
                        first_collision_t = float(env.t)
                        first_collision_speed = float(
                            sum(u.v for u in env.usvs)
                            / max(1, len(env.usvs)))
                        first_collision_sideslip_deg = float(
                            max(last_slip_deg.values())) if last_slip_deg else 0.0
                resolve_fn()
                if executor == "otter":
                    # 几何推开/边界回推后，保持 Otter 内部 NED 位置同步
                    for u in env.usvs:
                        executors[u.uid].sync_position(u.x, u.y, u.heading)
                env.t += dt
                env.step_idx += 1
                # 可见性更新
                perc = float(sim["perception_r"])
                for u in env.usvs:
                    if u.dist_to(env.target) <= perc:
                        env.last_seen[u.uid] = (env.target.x, env.target.y, env.t)
                env.capture()
                if env.step_idx % env._traj_every == 0:
                    env._record()

            # 总航程（按推进后、几何推开前的位置计算）
            for (x0, y0), (x1, y1) in zip(prev_pos, cur_pos):
                path_length += math.hypot(x1 - x0, y1 - y0)

            if env.sectors_occupied > sectors_max:
                sectors_max = env.sectors_occupied

            # 扇区最大角间隙：全部 30m 内或 episode 后 30% 时间窗
            near = True
            for u in env.usvs:
                if u.dist_to(env.target) > SECTOR_NEAR_R:
                    near = False
                    break
            if near or env.t >= SECTOR_LATE_FRAC * max(T, 1e-9):
                gap = _sector_gap(env.usvs, env.target)
                last_gap = gap
                valid_gaps.append(gap)

            if record_frames and (env.step_idx % frame_stride == 0 or env.captured or env.t >= T - 1e-9):
                _capture_frame()

            if env.captured or env.t >= T - 1e-9:
                break

    # ---- 汇总 ----
    if valid_gaps:
        sector_gap = sum(valid_gaps) / float(len(valid_gaps))
    else:
        sector_gap = last_gap
    sector_gap = max(120.0, min(360.0, float(sector_gap)))

    if executor in ("pid_bare", "pid_aw_lpf", "pid_current", "otter"):
        thrust_peak, turn_time = _controllers_summary(executors)
    else:
        thrust_peak, turn_time = 0.0, 0.0

    max_sideslip_deg = 0.0
    if executor == "otter":
        for ex in executors.values():
            if ex.max_sideslip_deg > max_sideslip_deg:
                max_sideslip_deg = float(ex.max_sideslip_deg)
    elif executor == "pid_current":
        max_sideslip_deg = float(pid_cur_max_slip_deg)

    if minsep > 1.0e8 or not math.isfinite(minsep):
        min_pair_dist = 0.0
    else:
        min_pair_dist = float(minsep)
    if min_tg_dist > 1.0e8 or not math.isfinite(min_tg_dist):
        min_target_dist = 0.0
    else:
        min_target_dist = float(min_tg_dist)

    captured = bool(env.captured)
    capture_time = float(env.capture_time) if captured and env.capture_time is not None \
        else float(T)

    if saw_usv_usv_col and saw_usv_target_col:
        collision_type = "both"
    elif saw_usv_usv_col:
        collision_type = "usv_usv"
    elif saw_usv_target_col:
        collision_type = "usv_target"
    else:
        collision_type = "none"

    out = {
        "captured": captured,
        "capture_time": capture_time,
        "t_capture": capture_time,
        "min_pair_dist": min_pair_dist,
        "min_target_dist": min_target_dist,
        "sector_gap": float(sector_gap),
        "path_length": float(path_length),
        "collision_steps": int(collision_steps),
        "target_collision_steps": int(target_collision_steps),
        "thrust_peak": float(thrust_peak),
        "turn_time": float(turn_time),
        "max_sideslip_deg": float(max_sideslip_deg),
        "sectors_max": int(sectors_max),
        "mean_dist_end": float(env.mean_dist()),
        "decisions": int(decisions),
        "fidelity": str(fidelity),
        "executor": str(executor),
        "strategy": str(strategy),
        "first_collision_t": float(first_collision_t),
        "collision_type": str(collision_type),
        "first_collision_speed": float(first_collision_speed),
        "first_collision_sideslip_deg": float(first_collision_sideslip_deg),
        "min_dist_t": float(min_dist_t),
        "min_dist_speed": float(min_dist_speed),
        "min_dist_sideslip_deg": float(min_dist_sideslip_deg),
    }
    if record_frames:
        out["frames"] = frames
        out["world"] = [float(v) for v in env.bounds]
        out["capture_r"] = float(sim["capture_r"])
        out["target_safe_dist"] = float(sim.get("target_safe_dist", 4.0))
        out["capture_sectors"] = int(sim["capture_sectors"])
        out["capture_hold"] = float(sim["capture_hold"])
    return out
