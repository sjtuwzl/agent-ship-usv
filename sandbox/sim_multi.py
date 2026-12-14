# -*- coding: utf-8 -*-
"""多 USV + 多目标 + 圆形障碍物闭环仿真引擎（sandbox 专用）。

核心能力：
* 防卡死全局切线绕障 ``detour_waypoint``（膨胀圆外切点 + 折线最短侧）；
* 20 Hz 圆形障碍物防撞护栏 ``obstacle_guard_command``（单向锁定的切向绕行）；
* 目标 straight / greedy / patrol 三种运动策略 + 边界 / 礁石平滑规避；
* 每个目标独立维护 4 扇区占用与 3 s 持续捕获判定；
* sequential 分配下的动态序贯转火（捕获后按实时位置立即重编组）；
* B2 / B3 × ideal / pid_aw_lpf 闭环；B3 含 1.0 s 延迟、20% 丢包、1.0 m 感知噪声；
* 碰撞统计严格发生在刚体几何推开 ``_resolve_overlaps`` 之前。

本模块 100% 自包含在 ``ship_code/`` 内：只引用项目根目录 ``config``、
``downstream.sim_core`` / ``downstream.controller`` / ``downstream.strategies``，
以及同包的 ``map_spec`` / ``allocator``。
"""
import copy
import math
import random

import config

from downstream.sim_core.model import Body, clamp, wrap_deg360, wrap_pi
from downstream.sim_core.safety import target_guard_command
from downstream.sim_core import otter_adapter
from downstream import controller
from downstream import strategies

from . import allocator
from .map_spec import normalize_map_spec

DECIDE_EVERY = float(getattr(config, "DECIDE_EVERY", 2.5))
T_SIM = float(getattr(config, "T_SIM", 120.0))
_EPS = 1e-9


# ----------------------------------------------------------------------
# 通用几何工具
# ----------------------------------------------------------------------
def _obs_fields(obs):
    """统一读取障碍物的 (x, y, r, id)，同时兼容 dict 与对象。"""
    if isinstance(obs, dict):
        return (float(obs.get("x", 0.0)), float(obs.get("y", 0.0)),
                float(obs.get("r", 0.0)), str(obs.get("id", "")))
    return (float(getattr(obs, "x", 0.0)), float(getattr(obs, "y", 0.0)),
            float(getattr(obs, "r", 0.0)), str(getattr(obs, "id", "")))


def _segment_circle(ux, uy, gx, gy, ox, oy, radius):
    """线段 (u -> g) 与圆的最近点检测。

    返回 ``(blocked, t_raw, dist)``：
      * ``t_raw`` 是圆心在直线上的投影参数（未裁剪），
      * ``dist`` 是线段上最近点到圆心的距离。
    """
    ux, uy = float(ux), float(uy)
    gx, gy = float(gx), float(gy)
    dx, dy = gx - ux, gy - uy
    l2 = dx * dx + dy * dy
    ox, oy = float(ox), float(oy)
    if l2 < _EPS:
        d = math.hypot(ux - ox, uy - oy)
        return (d < radius, 0.0, d)
    t_raw = ((ox - ux) * dx + (oy - uy) * dy) / l2
    tc = clamp(t_raw, 0.0, 1.0)
    px = ux + tc * dx
    py = uy + tc * dy
    d = math.hypot(px - ox, py - oy)
    return (d < radius, float(t_raw), float(d))


def _heading_to(ux, uy, gx, gy, fallback_deg=0.0):
    """从 (ux, uy) 指向 (gx, gy) 的航向角（度）。"""
    dx = float(gx) - float(ux)
    dy = float(gy) - float(uy)
    if abs(dx) + abs(dy) < 1e-9:
        return wrap_deg360(fallback_deg)
    return wrap_deg360(math.degrees(math.atan2(dy, dx)))


def detour_waypoint(ux, uy, gx, gy, obstacles, margin=3.2):
    """全局切线绕障航点。

    检查线段 ``u -> g`` 是否穿过任何半径 ``o["r"] + margin`` 的膨胀圆。
    若未阻挡直接返回目标；否则取沿 ``u -> g`` 投影距离最近的阻挡障碍物
    ``o``，令 ``R_eff = o["r"] + margin + 1.2``，在圆心两侧沿垂直于
    ``u -> o`` 的方向各偏 ``R_eff * 1.15`` 并略向前推，得到两个外切绕行点，
    选择折线 ``dist(u, wp) + dist(wp, g)`` 更短且不落入其他障碍物内部的一侧。
    """
    ux, uy = float(ux), float(uy)
    gx, gy = float(gx), float(gy)
    if not obstacles:
        return (gx, gy)

    blockers = []
    for idx, obs in enumerate(obstacles):
        ox, oy, r, _oid = _obs_fields(obs)
        if r <= 0.0:
            continue
        blocked, t_raw, dist = _segment_circle(
            ux, uy, gx, gy, ox, oy, r + float(margin))
        if not blocked:
            continue
        # 沿前进方向的投影参数越小，越先遇到；线段外端点按端点计。
        t_eff = clamp(t_raw, 0.0, 1.0)
        blockers.append((float(t_eff), int(idx), ox, oy, r, float(dist)))
    if not blockers:
        return (gx, gy)

    blockers.sort(key=lambda z: (z[0], z[5]))
    _t, blocker_idx, ox, oy, r, _dist = blockers[0]
    r_eff = r + float(margin) + 1.2
    r_way = r_eff * 1.15

    # u -> o 方向；u 与圆心重合时退化为 u -> g 方向。
    dxu, dyu = ox - ux, oy - uy
    dno = math.hypot(dxu, dyu)
    if dno > 1e-9:
        dxu, dyu = dxu / dno, dyu / dno
    else:
        dxg, dyg = gx - ux, gy - uy
        dng = math.hypot(dxg, dyg)
        if dng > 1e-9:
            dxu, dyu = dxg / dng, dyg / dng
        else:
            dxu, dyu = 1.0, 0.0

    # 垂直方向 + 略向前推（沿 u -> o）。
    perp_x, perp_y = -dyu, dxu
    forward = 0.35 * r_eff

    candidates = []
    for side in (1.0, -1.0):
        wx = ox + r_way * perp_x * side + forward * dxu
        wy = oy + r_way * perp_y * side + forward * dyu
        clear = True
        for j, other in enumerate(obstacles):
            if j == blocker_idx:
                continue
            qx, qy, qr, _qid = _obs_fields(other)
            if math.hypot(wx - qx, wy - qy) < qr + 0.05:
                clear = False
                break
        score = math.hypot(wx - ux, wy - uy) + math.hypot(gx - wx, gy - wy)
        candidates.append((0 if clear else 1, float(score), float(wx), float(wy)))

    candidates.sort(key=lambda c: (c[0], c[1]))
    return (candidates[0][2], candidates[0][3])


# ----------------------------------------------------------------------
# 20 Hz 圆形障碍物防撞护栏
# ----------------------------------------------------------------------
def _obstacle_sign_state(u):
    """取 / 建立 USV 上的绕行符号锁存表。"""
    state = getattr(u, "_sim_obstacle_signs", None)
    if isinstance(state, dict):
        return state
    state = {}
    try:
        setattr(u, "_sim_obstacle_signs", state)
    except Exception:  # noqa: BLE001 - 某些对象可能禁止动态属性
        return None
    return state


def _locked_obstacle_sign(u, key, rx, ry, ux_h, uy_h):
    """只用 USV 自身航向叉积锁定绕行符号，锁定后绝不翻转。"""
    state = _obstacle_sign_state(u)
    if state is None:
        return 1.0
    sign = state.get(key)
    if sign is None:
        cross_u = rx * uy_h - ry * ux_h
        # 船头几乎正指圆心时固定取 +1，保证确定性单向绕行。
        sign = 1.0 if cross_u >= 0.0 else -1.0
        state[key] = float(sign)
    return float(sign)


def obstacle_guard_command(u, obstacles, sim, sr, hd_deg, safe_margin=0.0):
    """圆形障碍物防撞护栏，返回 ``(sr_safe, hd_safe, triggered)``。

    只干预真实碰撞风险：
      * 内圈 ``d_edge < safe_edge``：径向外推 + 切向脱离，船头仍朝内时
        降速缩弯，转过垂直线后提速脱离；
      * 外圈 ``safe_edge <= d_edge < guard_edge``：仅在相对静止障碍物的
        CPA 威胁或期望航向射线穿圆时，平滑向切向 + 外推方向偏转。
    """
    sr = clamp(float(sr), 0.0, 1.0)
    hd_deg = wrap_deg360(float(hd_deg))
    if not obstacles or not bool(sim.get("sep", True)):
        return sr, hd_deg, False

    hard_edge = 1.0
    safe_edge = 3.2 + float(safe_margin)
    guard_edge = 7.5 + 1.5 * float(safe_margin)

    hx = math.cos(math.radians(hd_deg))
    hy = math.sin(math.radians(hd_deg))
    ux_h = math.cos(u.heading)
    uy_h = math.sin(u.heading)

    # ---- 找净空 d_edge 最危险的障碍物 ----
    best = None
    for idx, obs in enumerate(obstacles):
        ox, oy, r, oid = _obs_fields(obs)
        if r <= 0.0:
            continue
        dx, dy = u.x - ox, u.y - oy
        d = math.hypot(dx, dy)
        d_edge = d - r
        key = oid if oid else ("idx:%d" % idx)
        state = getattr(u, "_sim_obstacle_signs", None)
        if isinstance(state, dict) and d_edge > guard_edge + 3.0:
            # 已安全远离：允许该障碍物下次重新选择绕行侧。
            state.pop(key, None)
        if d_edge >= guard_edge:
            continue
        if best is None or d_edge < best[0]:
            best = (float(d_edge), ox, oy, r, float(d), key)

    if best is None:
        return sr, hd_deg, False

    d_edge, ox, oy, r, d, key = best
    if d < 1e-6:
        rx, ry, d = -hx, -hy, 1e-6
    else:
        rx, ry = (u.x - ox) / d, (u.y - oy) / d

    sign = _locked_obstacle_sign(u, key, rx, ry, ux_h, uy_h)
    tx, ty = -ry * sign, rx * sign
    approach_vel = -(ux_h * rx + uy_h * ry)

    # ---- 第 1 层：硬禁入内圈 ----
    if d_edge < safe_edge:
        w = clamp((safe_edge - d_edge) / max(safe_edge - hard_edge, 0.5),
                  0.0, 2.0)
        if d_edge < hard_edge + 1.5:
            vx = (2.2 + 1.5 * w) * rx + 0.55 * tx
            vy = (2.2 + 1.5 * w) * ry + 0.55 * ty
        else:
            vx = (0.75 + 0.9 * w) * rx + 1.0 * tx
            vy = (0.75 + 0.9 * w) * ry + 1.0 * ty
        hd_new = wrap_deg360(math.degrees(math.atan2(vy, vx)))

        if approach_vel > 0.25:
            # 船头仍朝圆内：降速缩小转弯半径；二阶执行器允许紧急制动。
            if float(safe_margin) > 0.0 and d_edge < 2.2:
                sr_new = 0.0
            else:
                sr_new = min(sr, 0.30)
        elif approach_vel > 0.05:
            sr_new = min(sr, 0.55)
        else:
            # 船头已转过垂直线：提速脱离，避免被后续艇流顶回。
            sr_new = max(sr, 0.75)
        return clamp(sr_new, 0.0, 1.0), hd_new, True

    # ---- 第 2 层：外圈 CPA / 航迹穿心拦截 ----
    rvx = u.v * ux_h
    rvy = u.v * uy_h
    rv_sq = rvx * rvx + rvy * rvy
    t_cpa = 0.0
    d_cpa = d
    if rv_sq > 1e-4:
        t_cpa = clamp(-((u.x - ox) * rvx + (u.y - oy) * rvy) / rv_sq,
                      0.0, 3.0)
        d_cpa = math.hypot((u.x - ox) + rvx * t_cpa,
                           (u.y - oy) + rvy * t_cpa)
    cpa_threat = (t_cpa > 1e-9 and t_cpa <= 3.0 + 1e-9
                  and d_cpa < r + safe_edge)

    ray_len = max(guard_edge * 2.0, 20.0)
    ray_blocked, _rt, _rd = _segment_circle(
        u.x, u.y, u.x + hx * ray_len, u.y + hy * ray_len, ox, oy, r)
    ray_threat = bool(ray_blocked)

    if cpa_threat or ray_threat:
        blend = clamp((guard_edge - d_edge) /
                      max(guard_edge - safe_edge, 0.5), 0.35, 1.0)
        vx = (1.0 - blend) * hx + blend * (tx + 0.45 * rx)
        vy = (1.0 - blend) * hy + blend * (ty + 0.45 * ry)
        hd_new = wrap_deg360(math.degrees(math.atan2(vy, vx)))
        return sr, hd_new, True

    return sr, hd_deg, False


# ----------------------------------------------------------------------
# 目标运动：straight / greedy / patrol + 边界 / 礁石平滑规避
# ----------------------------------------------------------------------
def _update_targets_with_obstacles(targets, usvs, obstacles, dt, bounds):
    """推进所有未捕获目标；已捕获目标减速停留原地。

    * ``straight``：沿当前航向直行；
    * ``greedy``  ：远离距它最近的 3 艘 USV 的质心；
    * ``patrol``  ：以 0.12 rad/s 的固定角速度缓慢绕圈巡航。

    距边界 < 22 m 时平滑向场内偏转，距障碍物边缘 < 6.5 m 时叠加径向外推
    与切向偏转，并在极端情况下硬外推，防止目标穿岛或卡墙。
    """
    dt = float(dt)
    xmin, xmax, ymin, ymax = bounds
    wall_margin = 22.0

    for tg in targets:
        if bool(getattr(tg, "captured", False)):
            tg.v = 0.0
            continue

        policy = str(getattr(tg, "policy", "straight"))
        if policy == "greedy":
            near = sorted(usvs,
                          key=lambda u: math.hypot(u.x - tg.x, u.y - tg.y))[:3]
            if near:
                cx = sum(u.x for u in near) / float(len(near))
                cy = sum(u.y for u in near) / float(len(near))
                base = math.atan2(tg.y - cy, tg.x - cx)
            else:
                base = float(getattr(tg, "heading", 0.0))
        elif policy == "patrol":
            sign = float(getattr(tg, "_patrol_sign", 1.0))
            base = float(getattr(tg, "heading", 0.0)) + 0.12 * dt * sign
        else:  # straight
            base = float(getattr(tg, "heading", 0.0))

        fx, fy = math.cos(base), math.sin(base)

        # ---- 边界平滑回推 ----
        if tg.x < xmin + wall_margin:
            fx += 2.2 * clamp((xmin + wall_margin - tg.x) / wall_margin,
                              0.0, 1.0)
        if tg.x > xmax - wall_margin:
            fx -= 2.2 * clamp((tg.x - (xmax - wall_margin)) / wall_margin,
                              0.0, 1.0)
        if tg.y < ymin + wall_margin:
            fy += 2.2 * clamp((ymin + wall_margin - tg.y) / wall_margin,
                              0.0, 1.0)
        if tg.y > ymax - wall_margin:
            fy -= 2.2 * clamp((tg.y - (ymax - wall_margin)) / wall_margin,
                              0.0, 1.0)

        # ---- 圆形障碍物平滑绕行：距边缘 < 6.5 m 时叠加径向 + 切向 ----
        for obs in obstacles:
            ox, oy, r, _oid = _obs_fields(obs)
            clear = r + 6.5
            dx, dy = tg.x - ox, tg.y - oy
            d = math.hypot(dx, dy)
            if d >= clear:
                continue
            if d > 1e-6:
                rx, ry = dx / d, dy / d
            else:
                rx, ry = math.cos(base + math.pi), math.sin(base + math.pi)
            w = clamp((clear - d) / max(clear - r, 0.5), 0.0, 1.0)
            cross = math.cos(base) * ry - math.sin(base) * rx
            side = 1.0 if cross >= 0.0 else -1.0
            tx, ty = -ry * side, rx * side
            fx += w * (1.8 * rx + 1.0 * tx)
            fy += w * (1.8 * ry + 1.0 * ty)

        if abs(fx) + abs(fy) < 1e-9:
            hd = wrap_deg360(math.degrees(base))
        else:
            hd = wrap_deg360(math.degrees(math.atan2(fy, fx)))

        tg.apply_command(1.0, hd)
        tg.step(dt)
        tg.x = clamp(tg.x, xmin, xmax)
        tg.y = clamp(tg.y, ymin, ymax)

        # ---- 极端情况下仍被推进圆内：硬外推，保证目标不穿岛 ----
        for obs in obstacles:
            ox, oy, r, _oid = _obs_fields(obs)
            dx, dy = tg.x - ox, tg.y - oy
            d = math.hypot(dx, dy)
            need = r + 0.6
            if d < need:
                if d > 1e-6:
                    nx, ny = dx / d, dy / d
                else:
                    nx = math.cos(math.radians(hd) + math.pi)
                    ny = math.sin(math.radians(hd) + math.pi)
                tg.x = ox + need * nx
                tg.y = oy + need * ny
                tg.x = clamp(tg.x, xmin, xmax)
                tg.y = clamp(tg.y, ymin, ymax)


# ----------------------------------------------------------------------
# 捕获、扇区、碰撞与几何修正
# ----------------------------------------------------------------------
def _target_occupancy(usvs, target, capture_r=15.0, n_sectors=4):
    """统计距目标 <= capture_r 的全部 USV 所占扇区编号集合。"""
    occ = set()
    n_sectors = max(1, int(n_sectors))
    tx, ty = float(target.x), float(target.y)
    for u in usvs:
        d = math.hypot(u.x - tx, u.y - ty)
        if d <= float(capture_r):
            ang = math.atan2(u.y - ty, u.x - tx)
            idx = int((ang + math.pi) / (2.0 * math.pi) * n_sectors) % n_sectors
            occ.add(idx)
    return occ


def _max_gap_deg(usvs, target, radius=30.0):
    """目标周围 radius 内 USV 方位角的最大相邻间隙（度）。"""
    angs = []
    for u in usvs:
        if math.hypot(u.x - target.x, u.y - target.y) <= radius:
            angs.append(math.degrees(math.atan2(u.y - target.y,
                                                u.x - target.x)) % 360.0)
    if len(angs) < 2:
        return None
    if len(angs) == 2:
        gap = abs(angs[0] - angs[1])
        return max(120.0, min(360.0, max(gap, 360.0 - gap)))
    angs.sort()
    best = 0.0
    for i in range(len(angs) - 1):
        best = max(best, angs[i + 1] - angs[i])
    best = max(best, 360.0 - (angs[-1] - angs[0]))
    return max(120.0, min(360.0, float(best)))


def _resolve_overlaps(usvs, targets, obstacles, bounds,
                      pair_sep=2.0, target_sep=2.0, obstacle_margin=1.0):
    """刚体几何推开：USV-USV、USV-Target、USV-Obstacle。"""
    n = len(usvs)
    if pair_sep > 0.0:
        for i in range(n):
            for j in range(i + 1, n):
                a, b = usvs[i], usvs[j]
                dx, dy = b.x - a.x, b.y - a.y
                d = math.hypot(dx, dy)
                if d < pair_sep:
                    if d < 1e-6:
                        dx, dy, d = 1.0, 0.0, 1.0
                    ux, uy = dx / d, dy / d
                    push = (pair_sep - d) * 0.5
                    a.x -= ux * push
                    a.y -= uy * push
                    b.x += ux * push
                    b.y += uy * push

    if target_sep > 0.0:
        for tg in targets:
            for u in usvs:
                dx, dy = u.x - tg.x, u.y - tg.y
                d = math.hypot(dx, dy)
                if d < target_sep:
                    if d < 1e-6:
                        dx, dy, d = 1.0, 0.0, 1.0
                    ux, uy = dx / d, dy / d
                    u.x += ux * (target_sep - d)
                    u.y += uy * (target_sep - d)

    if obstacle_margin > 0.0:
        for obs in obstacles:
            ox, oy, r, _oid = _obs_fields(obs)
            need = r + obstacle_margin
            for u in usvs:
                dx, dy = u.x - ox, u.y - oy
                d = math.hypot(dx, dy)
                if d < need:
                    if d < 1e-6:
                        dx, dy, d = 1.0, 0.0, 1.0
                    ux, uy = dx / d, dy / d
                    u.x = ox + need * ux
                    u.y = oy + need * uy

    xmin, xmax, ymin, ymax = bounds
    for u in usvs:
        u.x = clamp(u.x, xmin, xmax)
        u.y = clamp(u.y, ymin, ymax)


def _collision_stats(usvs, targets, obstacles):
    """返回推开前的 (min_pair, min_target, min_obs, pair_hit, tg_hit, obs_hit)。

    ``min_obs`` 是到障碍物边缘的最小净空 ``d - r``；无障碍物时保持 999.0。
    """
    min_pair = 999.0
    pair_hit = False
    n = len(usvs)
    for i in range(n):
        for j in range(i + 1, n):
            d = math.hypot(usvs[i].x - usvs[j].x,
                           usvs[i].y - usvs[j].y)
            if d < min_pair:
                min_pair = d
            if d < 2.0:
                pair_hit = True

    min_tg = 999.0
    tg_hit = False
    for tg in targets:
        for u in usvs:
            d = math.hypot(u.x - tg.x, u.y - tg.y)
            if d < min_tg:
                min_tg = d
            if d < 2.0:
                tg_hit = True

    min_obs = 999.0
    obs_hit = False
    for obs in obstacles:
        ox, oy, r, _oid = _obs_fields(obs)
        for u in usvs:
            net = math.hypot(u.x - ox, u.y - oy) - r
            if net < min_obs:
                min_obs = net
            if net < 1.0:
                obs_hit = True

    return (float(min_pair), float(min_tg), float(min_obs),
            bool(pair_hit), bool(tg_hit), bool(obs_hit))


def _controllers_summary(executors):
    """汇总执行器峰值舵角与大角度转向平均时间。"""
    peak = 0.0
    turns = []
    for ex in executors.values():
        peak = max(peak, float(ex.delta_peak_deg))
        turns.extend(float(v) for v in ex.turn_times)
    turn_time = float(sum(turns) / len(turns)) if turns else 0.0
    return float(peak), float(turn_time)


# ----------------------------------------------------------------------
# 编组策略解析与安全修正
# ----------------------------------------------------------------------
def _resolve_strategy_cfg(group_strategies, tid, warnings):
    """兼容多种 ``group_strategies`` 写法，缺失时回退 APF 默认参数。

    支持：
      * ``{"strategy": "apf", "params": {...}}``（统一应用到全部编组）；
      * ``{"T1": {"strategy": ..., "params": ...}, ...}``（按目标）。
    """
    cfg = None
    if isinstance(group_strategies, dict):
        if (isinstance(group_strategies.get("strategy"), str) or
                isinstance(group_strategies.get("name"), str)):
            cfg = group_strategies
        else:
            entry = group_strategies.get(tid)
            if entry is None:
                entry = group_strategies.get(str(tid))
            if isinstance(entry, dict):
                cfg = entry
            elif isinstance(entry, str):
                cfg = {"strategy": entry}
    if not isinstance(cfg, dict):
        cfg = {}

    name = str(cfg.get("strategy") or cfg.get("name") or "apf").strip().lower()
    params = cfg.get("params")
    if not isinstance(params, dict):
        params = {k: v for k, v in cfg.items()
                  if k not in ("strategy", "name", "params")}
    try:
        spec = strategies.get_strategy(name)
    except Exception:  # noqa: BLE001
        warnings.append("目标 %s 的策略 %r 不存在，已回退 apf" % (tid, name))
        name = "apf"
        spec = strategies.get_strategy(name)
    return name, spec, spec.clip(params)


def _goal_radius(params):
    """从策略参数里推断围捕环半径。"""
    for key in ("goal_r", "r_ring", "r_tight", "r_wide"):
        if key in params:
            try:
                return clamp(float(params[key]), 4.0, 30.0)
            except (TypeError, ValueError):
                pass
    return 9.0


def _friend_separation(u, usvs, sim, sr, hd):
    """决策层友艇间分离：斥力 + 切向分量。"""
    if not bool(sim.get("sep", True)):
        return sr, hd
    sep_dist = float(sim.get("sep_dist", 6.0))
    if sep_dist <= 0.0:
        return sr, hd
    gain = float(sim.get("sep_gain", 1.0))
    tan = float(sim.get("sep_tangential", 0.6))

    rx = ry = 0.0
    for v in usvs:
        if v is u:
            continue
        dx, dy = u.x - v.x, u.y - v.y
        d = math.hypot(dx, dy)
        if 1e-6 < d < sep_dist:
            w = (sep_dist - d) / sep_dist
            rx += w * dx / d
            ry += w * dy / d
    mag = math.hypot(rx, ry)
    if mag <= 1e-6:
        return sr, hd
    rx, ry = rx / mag, ry / mag
    tx, ty = -ry, rx
    hx = math.cos(math.radians(hd)) + gain * 1.2 * (rx + tan * tx)
    hy = math.sin(math.radians(hd)) + gain * 1.2 * (ry + tan * ty)
    hd_new = wrap_deg360(math.degrees(math.atan2(hy, hx)))
    sr_new = max(0.20, sr * (1.0 - 0.60 * min(1.0, mag)))
    return clamp(sr_new, 0.0, 1.0), hd_new


def _boundary_guard(u, bounds, sr, hd):
    """边界回推：距边界 10 m 内平滑朝场内偏转。"""
    xmin, xmax, ymin, ymax = bounds
    edge = 10.0
    bx = by = 0.0
    if u.x < xmin + edge:
        bx += (xmin + edge - u.x) / edge
    if u.x > xmax - edge:
        bx -= (u.x - (xmax - edge)) / edge
    if u.y < ymin + edge:
        by += (ymin + edge - u.y) / edge
    if u.y > ymax - edge:
        by -= (u.y - (ymax - edge)) / edge
    if abs(bx) + abs(by) <= 1e-9:
        return sr, hd
    hx = math.cos(math.radians(hd)) + 1.8 * bx
    hy = math.sin(math.radians(hd)) + 1.8 * by
    return sr, wrap_deg360(math.degrees(math.atan2(hy, hx)))


def _target_guards(u, targets, sim, sr, hd, goal, safe_margin):
    """遍历全部目标，只采用最近危险目标的 target_guard 修正结果。"""
    if not targets:
        return sr, hd
    best = None
    for tg in targets:
        sr2, hd2, hit = target_guard_command(
            u, tg, sim, sr, hd, goal=goal, safe_margin=safe_margin)
        if not hit:
            continue
        d = math.hypot(u.x - tg.x, u.y - tg.y)
        if best is None or d < best[0]:
            best = (float(d), sr2, hd2)
    if best is None:
        return sr, hd
    return best[1], best[2]


_EMERG_FRIEND_R = 3.2          # 相互逼近友艇的紧急排斥触发距离
_EMERG_FRIEND_INNER = 2.5      # 无论相对速度如何都强制触发的距离
_EMERG_FRIEND_CLOSING = 0.15   # 判定“仍在相互逼近”的相对逼近速度阈值
_EMERG_FRIEND_GUARD_R = 2.6    # 驻泊看守艇只在运动艇逼近至此距离内才微避


def _emergency_friend_guard(u, usvs, sim, sr, hd):
    """20 Hz 紧急友艇防撞：< 3.2 m 时径向外推 + 同侧切向错车 + 内切降速。

    * ``d < 3.2 m`` 且相对逼近速度 ``closing > 0.15``，或 ``d < 2.5 m`` 无条件触发；
    * 切向错车优先沿自身当前航向同侧偏转；近似正对（顶牛）时按 uid 奇偶
      打破对称，让两艇自然分左右；
    * 仍朝对方内切 / 正在逼近的艇适度降速，以缩小转弯半径；
    * 驻泊看守态（``cmd_speed_ratio <= 1e-6`` 且 ``v < 0.15``）的艇，只有在其
      他运动艇逼近到 ``< 2.6 m`` 时才做微避，避免把停在看守环里的船再推跑。
    """
    if not bool(sim.get("sep", True)):
        return sr, hd
    uhx = math.cos(u.heading)
    uhy = math.sin(u.heading)
    guarding = float(u.cmd_speed_ratio) <= 1e-6 and float(u.v) < 0.15
    trig_r = _EMERG_FRIEND_GUARD_R if guarding else _EMERG_FRIEND_R

    best = None
    for v in usvs:
        if v is u:
            continue
        dx, dy = u.x - v.x, u.y - v.y
        d = math.hypot(dx, dy)
        if d < 1e-6 or d >= trig_r:
            continue
        nx, ny = dx / d, dy / d  # 由对方指向自身的外推方向
        # closing > 0 表示两艇仍沿视线相互逼近
        closing = ((u.v * uhx - v.v * math.cos(v.heading)) * nx
                   + (u.v * uhy - v.v * math.sin(v.heading)) * ny)
        if guarding:
            # 驻泊看守艇只对逼近到 < 2.6 m 的运动艇做微避
            if float(v.v) < 0.15:
                continue
        elif not (d < _EMERG_FRIEND_INNER or closing > _EMERG_FRIEND_CLOSING):
            continue
        if best is None or d < best[0]:
            best = (float(d), nx, ny, float(closing))
    if best is None:
        return sr, hd

    d, nx, ny, closing = best
    w = clamp((trig_r - d) / trig_r, 0.0, 1.0)
    cross = uhx * ny - uhy * nx
    inward = -(uhx * nx + uhy * ny)  # > 0 表示航向仍朝对方内切
    if abs(cross) > 0.12:
        # 沿自身当前航向同侧的切线错车，避免硬掉头
        side = -1.0 if cross > 0.0 else 1.0
    else:
        # 近似正对（顶牛）或正背：按 uid 奇偶打破对称，两艇自然分左右
        side = 1.0 if int(getattr(u, "uid", 0)) % 2 == 0 else -1.0
        if inward <= 0.0:
            side = -side
    tx, ty = side * (-ny), side * nx

    if guarding:
        # 微避：小幅外推 + 极低航速，只求脱开 2.6 m，不搅乱驻泊看守环
        hx = uhx + (0.5 + 0.9 * w) * nx + 0.55 * tx
        hy = uhy + (0.5 + 0.9 * w) * ny + 0.55 * ty
        hd_new = wrap_deg360(math.degrees(math.atan2(hy, hx)))
        sr_new = clamp(0.10 + 0.08 * w, 0.0, 0.18)
        return sr_new, hd_new

    hx = uhx + (1.1 + 2.0 * w) * nx + (0.9 + 0.5 * w) * tx
    hy = uhy + (1.1 + 2.0 * w) * ny + (0.9 + 0.5 * w) * ty
    hd_new = wrap_deg360(math.degrees(math.atan2(hy, hx)))
    sr_cap = 0.70 * d / _EMERG_FRIEND_R
    if inward > 0.05 or closing > _EMERG_FRIEND_CLOSING:
        # 仍朝对方内切：适度降速以缩小转弯半径
        sr_cap *= 0.75
    return clamp(min(sr, max(0.10, sr_cap)), 0.0, 1.0), hd_new


# ----------------------------------------------------------------------
# 主仿真入口
# ----------------------------------------------------------------------
def rollout_map(
    map_spec,
    allocation,
    group_strategies,
    fidelity="B2",
    executor="ideal",
    T=150.0,
    seed=0,
    ctrl_params=None,
    record_frames=False,
    frame_every_s=0.25,
    alloc_method="milp",
    target_priority=None,
):
    """多 USV / 多目标 / 圆形障碍物闭环仿真。

    返回指标完全兼容下游 7 项白名单谓词键名，并额外包含
    ``captured`` / ``capture_times`` / 各类碰撞步数 / ``switch_events`` 等。
    ``record_frames=True`` 时追加 ``world``、``obstacles``、``capture_r``、
    ``target_safe_dist``、``capture_hold`` 与 ``frames``。
    """
    if fidelity not in ("B2", "B3"):
        raise ValueError("unknown fidelity: %r (sandbox 支持 B2/B3)" % (fidelity,))
    if executor not in ("ideal", "pid_aw_lpf", "pid_bare", "otter"):
        raise ValueError("unknown executor: %r" % (executor,))

    spec = normalize_map_spec(map_spec)
    warnings = list(spec.get("warnings") or [])
    world = [float(v) for v in spec["world"]]
    bounds = (world[0], world[1], world[2], world[3])
    obstacles = copy.deepcopy(spec["obstacles"])

    sim = dict(getattr(config, "SIM", {}) or {})
    sim["world"] = tuple(world)
    sim["capture_r"] = float(sim.get("capture_r", 15.0))
    sim["capture_sectors"] = int(sim.get("capture_sectors", 4))
    sim["capture_need"] = int(sim.get("capture_need", 3))
    sim["capture_hold"] = float(sim.get("capture_hold", 3.0))
    capture_r = float(sim["capture_r"])
    capture_hold = float(sim["capture_hold"])
    capture_need = max(1, int(sim["capture_need"]))
    n_sectors = max(1, int(sim["capture_sectors"]))
    target_safe_dist = float(sim.get("target_safe_dist", 3.8))

    T = float(T)
    dt = max(1e-4, float(sim.get("dt", 0.05)))
    b3_delay = float(getattr(config, "B3_DELAY", 1.0))
    b3_loss = float(getattr(config, "B3_LOSS", 0.20))
    b3_sensor = float(getattr(config, "B3_SENSOR", 1.0))
    rng = random.Random(int(seed) * 7919 + 13)

    # ---- USV 初始化（seed != 0 时 ±1.5 m 微扰；seed == 0 严格对齐地图） ----
    perturb = (random.Random(int(seed) * 104729 + 7)
               if int(seed) != 0 else None)
    usvs = []
    for item in spec["usvs"]:
        x = float(item["x"])
        y = float(item["y"])
        if perturb is not None:
            x += perturb.uniform(-1.5, 1.5)
            y += perturb.uniform(-1.5, 1.5)
            x = clamp(x, bounds[0], bounds[1])
            y = clamp(y, bounds[2], bounds[3])
            for obs in obstacles:
                ox, oy, r, _oid = _obs_fields(obs)
                dx, dy = x - ox, y - oy
                d = math.hypot(dx, dy)
                need = r + 1.0
                if d < need:
                    if d > 1e-6:
                        x = ox + need * dx / d
                        y = oy + need * dy / d
                    else:
                        x = ox + need
                        y = oy
                    x = clamp(x, bounds[0], bounds[1])
                    y = clamp(y, bounds[2], bounds[3])
        usvs.append(Body(
            uid=int(item["id"]), x=x, y=y,
            heading_deg=float(item.get("heading", 0.0)), v=0.0,
            v_max=float(item.get("v_max", sim.get("usv_v_max", 4.0))),
            a_max=float(sim.get("usv_a_max", 0.6)),
            w_max=float(sim.get("usv_w_max", 0.9)),
        ))
    usv_by_id = {int(u.uid): u for u in usvs}

    # ---- 目标初始化 ----
    targets = []
    for i, item in enumerate(spec["targets"]):
        body = Body(
            uid=int(1000 + i), x=float(item["x"]), y=float(item["y"]),
            heading_deg=float(item.get("heading", 0.0)),
            v=float(item.get("v", 1.2)),
            v_max=float(item.get("v", 1.2)), a_max=1.0, w_max=0.7,
        )
        body.target_id = str(item["id"])
        body.policy = str(item.get("policy", "straight"))
        body.captured = False
        body._straight_heading = body.heading
        body._patrol_sign = 1.0 if i % 2 == 0 else -1.0
        targets.append(body)
    target_by_id = {str(t.target_id): t for t in targets}
    total_targets = len(targets)

    if allocation is None:
        allocation = allocator.allocate_tasks(
            spec, method=alloc_method, target_priority=target_priority)

    # ---- 分配不可行：返回字段完整的占位结果 ----
    if not allocation or not allocation.get("feasible"):
        reason = str((allocation or {}).get("reason") or "任务分配不可行")
        warnings.append(reason)
        out = {
            "feasible": False,
            "reason": reason,
            "captured": False,
            "capture_time": float(T),
            "captured_count": 0,
            "total_targets": int(total_targets),
            "capture_times": {str(t.target_id): None for t in targets},
            "min_pair_dist": 999.0,
            "min_target_dist": 999.0,
            "min_obstacle_dist": 999.0,
            "sector_gap": 120.0,
            "path_length": 0.0,
            "collision_steps": 0,
            "pair_collision_steps": 0,
            "target_collision_steps": 0,
            "obstacle_collision_steps": 0,
            "switch_events": [],
            "thrust_peak": 0.0,
            "turn_time": 0.0,
            "max_sideslip_deg": 0.0,
            "decisions": 0,
            "fidelity": str(fidelity),
            "executor": str(executor),
            "allocation": copy.deepcopy(allocation),
            "warnings": warnings,
        }
        if record_frames:
            out["frames"] = []
            out["world"] = [float(v) for v in world]
            out["obstacles"] = copy.deepcopy(obstacles)
            out["capture_r"] = float(capture_r)
            out["target_safe_dist"] = float(target_safe_dist)
            out["capture_hold"] = float(capture_hold)
        return out

    # ---- 编组映射 ----
    slot_angles_by_target = {}
    assign_by_uid = {}
    role_by_uid = {}
    group_usv_ids = {}
    group_id_by_target = {}

    def rebuild_groups(alloc):
        nonlocal slot_angles_by_target, assign_by_uid, role_by_uid
        nonlocal group_usv_ids, group_id_by_target
        slot_angles_by_target = {}
        assign_by_uid = {}
        role_by_uid = {}
        group_usv_ids = {}
        group_id_by_target = {}

        for g in alloc.get("groups") or []:
            tid = str(g.get("target_id"))
            if tid not in target_by_id:
                continue
            ids = []
            for x in (g.get("usv_ids") or []):
                try:
                    uid = int(x)
                except (TypeError, ValueError):
                    continue
                if uid in usv_by_id:
                    ids.append(uid)
            if not ids:
                continue
            role = str(g.get("role", "encircle"))
            bucket = group_usv_ids.setdefault(tid, [])
            for uid in ids:
                if uid not in bucket:
                    bucket.append(uid)
                assign_by_uid[uid] = tid
                role_by_uid[uid] = role
            try:
                group_id_by_target[tid] = str(g.get("group_id") or tid)
            except Exception:  # noqa: BLE001
                group_id_by_target[tid] = str(tid)

            angles = slot_angles_by_target.setdefault(tid, {})
            for k, v in (g.get("slot_angles") or {}).items():
                try:
                    angles[int(k)] = float(v)
                except (TypeError, ValueError):
                    continue

        # 兜底：任何未分配 USV 归到最近的未捕获目标
        alive = [t for t in targets if not t.captured]
        for u in usvs:
            if u.uid in assign_by_uid or not alive:
                continue
            tg = min(alive, key=lambda z: math.hypot(u.x - z.x, u.y - z.y))
            tid = str(tg.target_id)
            assign_by_uid[u.uid] = tid
            role_by_uid[u.uid] = "encircle"
            group_usv_ids.setdefault(tid, []).append(u.uid)
            group_id_by_target.setdefault(tid, "G_%s" % tid)

    rebuild_groups(allocation)

    # ---- 策略解析（缺失回退 apf） ----
    strategy_cache = {}
    for tid in target_by_id:
        strategy_cache[tid] = _resolve_strategy_cfg(
            group_strategies, tid, warnings)

    pstate = {}
    current_actions = {}
    current_goals = {}
    pending = []                 # B3: [(t_apply, acts, goals)]
    switch_events = []
    decisions = 0

    hold = {str(t.target_id): 0.0 for t in targets}
    occ_map = {str(t.target_id): set() for t in targets}
    capture_times = {str(t.target_id): None for t in targets}

    target_margin = 1.6 if executor != "ideal" else 0.0
    obstacle_margin = 1.2 if executor != "ideal" else 0.0
    if executor == "otter":
        # 6-DOF 侧滑会额外占用横向净空：放大安全裕度。
        target_margin = 1.8
        obstacle_margin = 1.6

    def _lookup_angle(tid, uid, ids):
        d = slot_angles_by_target.get(tid) or {}
        if uid in d:
            return float(d[uid])
        if str(uid) in d:
            return float(d[str(uid)])
        try:
            idx = ids.index(uid)
        except ValueError:
            idx = 0
        n = max(1, len(ids))
        return (360.0 * idx / float(n)) % 360.0

    def _build_commands(t_now, noise=0.0):
        """生成一个决策周期的原始指令，并统一叠加全局安全修正。"""
        acts_out = {}
        goals_out = {}
        guarding_uids = set()    # 本周期转为驻泊看守的艇（目标已被捕获）

        noisy_t = {}
        noisy_u = {}
        if noise > 0.0:
            for tg in targets:
                if tg.captured:
                    continue
                noisy_t[tg.target_id] = (tg.x + rng.gauss(0.0, noise),
                                         tg.y + rng.gauss(0.0, noise))
            for u in usvs:
                noisy_u[u.uid] = (u.x + rng.gauss(0.0, noise),
                                  u.y + rng.gauss(0.0, noise))

        for tid, ids in list(group_usv_ids.items()):
            tg = target_by_id.get(tid)
            if tg is None:
                continue
            ids = [uid for uid in ids if uid in usv_by_id]
            if tg.captured:
                # 本组负责的目标已捕获且未被转火：转入看守驻泊，
                # 避免沿用旧的 cmd_speed_ratio / 航向继续飞离目标。
                guard_r = clamp(capture_r * 0.58,
                                target_safe_dist + 2.5, capture_r * 0.78)
                for uid in ids:
                    u = usv_by_id[uid]
                    guarding_uids.add(int(uid))
                    d_tg = math.hypot(u.x - tg.x, u.y - tg.y)
                    if d_tg > capture_r * 0.85 and d_tg > 1e-6:
                        # 因减速惯性略微漂出捕获圈：低速温和拉回看守点。
                        sr = clamp((d_tg - guard_r) / 25.0, 0.12, 0.30)
                        gx = tg.x + guard_r * (u.x - tg.x) / d_tg
                        gy = tg.y + guard_r * (u.y - tg.y) / d_tg
                        gx, gy = detour_waypoint(u.x, u.y, gx, gy, obstacles)
                        hd = _heading_to(u.x, u.y, gx, gy,
                                         math.degrees(u.cmd_heading))
                        acts_out[uid] = (float(sr), float(hd))
                        goals_out[uid] = (float(gx), float(gy))
                    elif d_tg < target_safe_dist + 0.6 and d_tg > 1e-6:
                        # 离静止目标略近：沿径向轻轻外退。
                        gx = (tg.x + (target_safe_dist + 1.5) *
                              (u.x - tg.x) / d_tg)
                        gy = (tg.y + (target_safe_dist + 1.5) *
                              (u.y - tg.y) / d_tg)
                        gx, gy = detour_waypoint(u.x, u.y, gx, gy, obstacles)
                        hd = _heading_to(u.x, u.y, gx, gy,
                                         math.degrees(u.cmd_heading))
                        acts_out[uid] = (0.15, float(hd))
                        goals_out[uid] = (float(gx), float(gy))
                    else:
                        # 已稳稳停在看守环内：原地驻泊，航向朝向目标；
                        # 目标点设为本艇位置，防止 PID 制导追旧航点。
                        hd = _heading_to(u.x, u.y, tg.x, tg.y,
                                         math.degrees(u.cmd_heading))
                        acts_out[uid] = (0.0, float(hd))
                        goals_out[uid] = (float(u.x), float(u.y))
                continue
            if not ids:
                continue
            role = str(role_by_uid.get(ids[0], "encircle"))
            tx, ty = noisy_t.get(tid, (tg.x, tg.y))

            if role == "shadow":
                # 兵力受限时的外围牵制 / 监视艇：目标外围 capture_r * 1.15
                for uid in ids:
                    u = usv_by_id[uid]
                    ux_obs, uy_obs = noisy_u.get(uid, (u.x, u.y))
                    dx, dy = ux_obs - tx, uy_obs - ty
                    d = math.hypot(dx, dy)
                    if d > 1e-6:
                        nx, ny = dx / d, dy / d
                    else:
                        nx = math.cos(tg.heading + math.pi)
                        ny = math.sin(tg.heading + math.pi)
                    gx = tx + capture_r * 1.15 * nx
                    gy = ty + capture_r * 1.15 * ny
                    gx, gy = detour_waypoint(u.x, u.y, gx, gy, obstacles)

                    sr = clamp((tg.v + 0.35) / max(u.v_max, 0.1), 0.35, 1.0)
                    if math.hypot(gx - u.x, gy - u.y) > 30.0:
                        sr = max(sr, 0.90)
                    hd = _heading_to(u.x, u.y, gx, gy,
                                     math.degrees(u.cmd_heading))
                    acts_out[uid] = (float(sr), float(hd))
                    goals_out[uid] = (float(gx), float(gy))
                continue

            entry = strategy_cache.get(tid)
            if entry is None:
                entry = _resolve_strategy_cfg(
                    group_strategies, tid, warnings)
                strategy_cache[tid] = entry
            name, strat, params = entry

            view_usvs = []
            for uid in ids:
                ux_obs, uy_obs = noisy_u.get(uid,
                                             (usv_by_id[uid].x,
                                              usv_by_id[uid].y))
                view_usvs.append({"id": int(uid),
                                  "x": float(ux_obs),
                                  "y": float(uy_obs)})
            view = {
                "target": {"x": float(tx), "y": float(ty),
                           "t": float(t_now)},
                "usvs": view_usvs,
            }

            gid = group_id_by_target.get(tid, "G_%s" % tid)
            state = pstate.setdefault(gid, {})
            try:
                raw_acts, strat_goals = strat.act(view, params, state)
            except Exception as exc:  # noqa: BLE001
                warnings.append("目标 %s 策略 %s 执行异常：%s"
                                % (tid, name, exc))
                raw_acts, strat_goals = {}, {}

            radius = _goal_radius(params)
            for uid in ids:
                u = usv_by_id[uid]
                raw = None
                if isinstance(raw_acts, dict):
                    raw = raw_acts.get(uid, raw_acts.get(str(uid)))
                if isinstance(raw, (tuple, list)) and raw:
                    try:
                        sr = clamp(float(raw[0]), 0.0, 1.0)
                    except (TypeError, ValueError):
                        sr = 0.75
                else:
                    sr = 0.75

                goal = None
                if isinstance(strat_goals, dict):
                    goal = strat_goals.get(uid, strat_goals.get(str(uid)))
                if isinstance(goal, (tuple, list)) and len(goal) >= 2:
                    try:
                        gx, gy = float(goal[0]), float(goal[1])
                    except (TypeError, ValueError):
                        goal = None
                if goal is None or not (isinstance(goal, (tuple, list)) and
                                        len(goal) >= 2):
                    ang = math.radians(_lookup_angle(tid, uid, ids))
                    gx = tx + radius * math.cos(ang)
                    gy = ty + radius * math.sin(ang)

                gx, gy = detour_waypoint(u.x, u.y, gx, gy, obstacles)
                hd = _heading_to(u.x, u.y, gx, gy,
                                 math.degrees(u.cmd_heading))
                acts_out[uid] = (float(sr), float(hd))
                goals_out[uid] = (float(gx), float(gy))

        # ---- 全局统一安全修正（每决策周期一次） ----
        for uid in list(acts_out.keys()):
            u = usv_by_id.get(int(uid))
            if u is None:
                continue
            sr, hd = acts_out[uid]
            if int(uid) in guarding_uids and sr <= 1e-6:
                # 已驻泊看守：仅在真实风险下触发对应修正；否则保持静泊。
                # 否则 sep_dist=6.0 的友艇分离会把 5.5 m 间距的看守艇再次推跑。
                near_friend = any(
                    v is not u and
                    math.hypot(u.x - v.x, u.y - v.y) < 3.5
                    for v in usvs)
                near_target = any(
                    math.hypot(u.x - tg.x, u.y - tg.y) < target_safe_dist
                    for tg in targets)
                near_obs = False
                for obs in obstacles:
                    ox, oy, r, _oid = _obs_fields(obs)
                    if math.hypot(u.x - ox, u.y - oy) - r < 2.5:
                        near_obs = True
                        break
                if near_friend:
                    sr, hd = _friend_separation(u, usvs, sim, sr, hd)
                if near_friend or near_target or near_obs:
                    sr, hd = _boundary_guard(u, bounds, sr, hd)
                if near_target:
                    sr, hd = _target_guards(
                        u, targets, sim, sr, hd, goals_out.get(uid),
                        target_margin)
                if near_obs:
                    sr, hd, _obs_hit = obstacle_guard_command(
                        u, obstacles, sim, sr, hd,
                        safe_margin=obstacle_margin)
                if near_friend or near_target or near_obs:
                    acts_out[uid] = (clamp(sr, 0.0, 1.0), wrap_deg360(hd))
                else:
                    # 周围全部安全：保持原地静泊看守。
                    acts_out[uid] = (0.0, wrap_deg360(hd))
                continue
            sr, hd = _friend_separation(u, usvs, sim, sr, hd)
            sr, hd = _boundary_guard(u, bounds, sr, hd)
            sr, hd = _target_guards(
                u, targets, sim, sr, hd, goals_out.get(uid), target_margin)
            sr, hd, _obs_hit = obstacle_guard_command(
                u, obstacles, sim, sr, hd, safe_margin=obstacle_margin)
            acts_out[uid] = (clamp(sr, 0.0, 1.0), wrap_deg360(hd))

        return acts_out, goals_out

    def _apply_batch(acts, goals):
        for uid, cmd in (acts or {}).items():
            u = usv_by_id.get(int(uid))
            if u is None:
                continue
            try:
                sr = float(cmd[0])
                hd = float(cmd[1])
            except (TypeError, ValueError, IndexError):
                continue
            sr = clamp(sr, 0.0, 1.0)
            hd = wrap_deg360(hd)
            u.apply_command(sr, hd)
            current_actions[int(uid)] = (sr, hd)
            if goals:
                g = goals.get(int(uid), goals.get(str(uid)))
                if isinstance(g, (tuple, list)) and len(g) >= 2:
                    try:
                        current_goals[int(uid)] = (float(g[0]), float(g[1]))
                    except (TypeError, ValueError):
                        pass

    def _decide(t_now, initial=False):
        nonlocal decisions
        decisions += 1
        if fidelity == "B3" and not initial:
            if rng.random() < b3_loss:
                # 丢包：沿用上一周期指令。
                return
            acts, goals = _build_commands(t_now, b3_sensor)
            if acts:
                pending.append((float(t_now) + b3_delay, acts, goals))
        else:
            noise = b3_sensor if fidelity == "B3" else 0.0
            acts, goals = _build_commands(t_now, noise)
            if acts:
                _apply_batch(acts, goals)

    # ---- 执行器 ----
    executors = {}
    if executor == "otter":
        # 海流参数由 ctrl_params 覆盖（缺省 0.25 m/s / 45°）
        v_cur = float((ctrl_params or {}).get("v_current", 0.25))
        beta_cur = float((ctrl_params or {}).get("beta_current_deg", 45.0))
        for u in usvs:
            # Otter 官方 6 节最大航速 = 3.0864 m/s，与下游 sim_env 保持一致
            u.v_max = float(otter_adapter.U_MAX)
            executors[u.uid] = otter_adapter.OtterExecutor(
                x0=u.x, y0=u.y, psi_enu0=u.heading,
                V_current=v_cur, beta_current_deg=beta_cur,
                seed=int(seed) * 1009 + int(u.uid))
    elif executor != "ideal":
        K, Tn = controller.NOMINAL_KT
        if ctrl_params:
            base_params = dict(ctrl_params)
        elif executor == "pid_aw_lpf":
            base_params = dict(controller.DEFAULT_PID_AW_LPF)
        else:
            base_params = dict(controller.DEFAULT_BARE_PID)
        for u in usvs:
            executors[u.uid] = controller.HeadingExecutor(
                psi0=u.heading, mode=executor, params=base_params,
                K=K, T=Tn, disturbance=0.08,
                noise_std=math.radians(0.5),
                seed=int(seed) * 1009 + int(u.uid))

    def _step_ideal(u):
        sr = u.cmd_speed_ratio
        hd = wrap_deg360(math.degrees(u.cmd_heading))
        goal = current_goals.get(u.uid)
        sr, hd = _target_guards(
            u, targets, sim, sr, hd, goal, target_margin)
        sr, hd = _boundary_guard(u, bounds, sr, hd)
        sr, hd, _obs_hit = obstacle_guard_command(
            u, obstacles, sim, sr, hd, safe_margin=obstacle_margin)
        sr, hd = _emergency_friend_guard(u, usvs, sim, sr, hd)

        saved = (u.cmd_speed_ratio, u.cmd_heading)
        u.apply_command(sr, hd)
        u.step(dt)
        u.keep_inside(bounds)
        u.cmd_speed_ratio, u.cmd_heading = saved

    def _step_pid(u):
        ex = executors.get(u.uid)
        if ex is None:
            _step_ideal(u)
            return
        sr = u.cmd_speed_ratio
        goal = current_goals.get(u.uid)
        if goal is not None:
            dg = math.hypot(goal[0] - u.x, goal[1] - u.y)
            if dg > 3.0:
                psi_ref = math.atan2(goal[1] - u.y, goal[0] - u.x)
            else:
                psi_ref = u.cmd_heading
        else:
            psi_ref = u.cmd_heading
        hd = wrap_deg360(math.degrees(psi_ref))

        sr, hd = _target_guards(
            u, targets, sim, sr, hd, goal, target_margin)
        sr, hd = _boundary_guard(u, bounds, sr, hd)
        sr, hd, obs_hit = obstacle_guard_command(
            u, obstacles, sim, sr, hd, safe_margin=obstacle_margin)
        sr, hd = _emergency_friend_guard(u, usvs, sim, sr, hd)

        if executor == "otter":
            if obs_hit:
                # 欠驱动 Otter 绕障时保留最低舵效航速：刹停会失去
                # 横向阻力平衡而侧滑，因此用 0.22 的航速下限维持舵效。
                sr = clamp(max(sr, 0.22), 0.0, 1.0)
            # 6-DOF 执行器：纵向速度目标 + ENU 期望航向，直接由 Otter 推进
            u_ref = sr * u.v_max
            psi_ref = math.radians(hd)
            # OtterExecutor 的入参是 (psi_ref, speed_ratio_ref)，其内部把
            # 比例换算为 u_ref = ratio * U_MAX，与 u_ref / U_MAX 等价。
            speed_ref = clamp(u_ref / max(float(otter_adapter.U_MAX), 1e-6),
                              0.0, 1.0)
            x, y, psi, speed, _slip = ex.step(psi_ref, speed_ref, dt)
            u.x = float(x)
            u.y = float(y)
            u.heading = wrap_pi(float(psi))
            u.v = float(speed)
            u.keep_inside(bounds)
            # keep_inside 触壁反射可能改航向，回写令 Otter NED 状态同步
            ex.sync_position(u.x, u.y, u.heading)
            return

        new_psi, _r, _d = ex.step(math.radians(hd), dt)
        accel_max = u.a_max
        decel_max = u.a_max
        if obs_hit and sr <= 0.25:
            decel_max = 1.8 * u.a_max
        v_target = sr * u.v_max
        dv = v_target - u.v
        if dv > accel_max * dt:
            dv = accel_max * dt
        elif dv < -decel_max * dt:
            dv = -decel_max * dt
        u.v = min(max(u.v + dv, 0.0), u.v_max)
        u.heading = wrap_pi(new_psi)
        u.x += u.v * math.cos(u.heading) * dt
        u.y += u.v * math.sin(u.heading) * dt
        u.keep_inside(bounds)
        ex.psi = wrap_pi(u.heading)

    def _update_capture(t_now):
        """每个目标独立统计扇区与 hold，满足 >= 3 扇区且 >= 3 s 即捕获。"""
        newly = []
        for tg in targets:
            tid = str(tg.target_id)
            if tg.captured:
                occ_map[tid] = set()
                continue
            occ = _target_occupancy(usvs, tg, capture_r, n_sectors)
            occ_map[tid] = occ
            if len(occ) >= capture_need:
                hold[tid] = hold.get(tid, 0.0) + dt
                if hold[tid] >= capture_hold - 1e-9:
                    tg.captured = True
                    tg.v = 0.0
                    hold[tid] = capture_hold
                    capture_times[tid] = float(t_now)
                    newly.append(tid)
            else:
                hold[tid] = 0.0
        return newly

    def _sector_gap_now():
        gaps = []
        for tg in targets:
            if tg.captured:
                continue
            g = _max_gap_deg(usvs, tg, radius=max(30.0, capture_r * 2.0))
            if g is not None:
                gaps.append(float(g))
        return float(sum(gaps) / len(gaps)) if gaps else 120.0

    def _build_cur_map(remaining_ids):
        """用当前 USV / 目标实时位置构造临时地图，供动态转火重分配。"""
        usv_list = []
        for u in usvs:
            usv_list.append({
                "id": int(u.uid),
                "x": float(u.x),
                "y": float(u.y),
                "heading": float(math.degrees(u.heading) % 360.0),
                "v_max": float(u.v_max),
            })
        target_list = []
        for tid in remaining_ids:
            tg = target_by_id.get(str(tid))
            if tg is None:
                continue
            target_list.append({
                "id": str(tg.target_id),
                "x": float(tg.x),
                "y": float(tg.y),
                "heading": float(math.degrees(tg.heading) % 360.0),
                "v": float(clamp(tg.v, 0.2, 2.5)),
                "policy": str(tg.policy),
            })
        return {
            "name": "dynamic_switch",
            "world": list(world),
            "usvs": usv_list,
            "targets": target_list,
            "obstacles": copy.deepcopy(obstacles),
        }

    def _rebuild_after_switch(t_now, captured_tid):
        nonlocal allocation
        remaining_ids = [str(t.target_id) for t in targets if not t.captured]
        if not remaining_ids:
            return False
        cur_map = _build_cur_map(remaining_ids)
        try:
            new_alloc = allocator.allocate_tasks(
                cur_map, method=alloc_method,
                target_priority=target_priority,
                active_target_ids=remaining_ids)
        except Exception as exc:  # noqa: BLE001
            warnings.append("动态转火重分配异常：%s" % exc)
            return False
        if not new_alloc or not new_alloc.get("feasible"):
            warnings.append("动态转火重分配不可行，沿用原编组")
            return False

        allocation = new_alloc
        rebuild_groups(allocation)
        # 编组已变化：清空策略记忆，避免旧目标的扇区基角 / 速度估计污染新编组。
        pstate.clear()
        switch_events.append({
            "t": round(float(t_now), 2),
            "captured_target": str(captured_tid),
            "remaining_targets": list(remaining_ids),
            "new_groups": copy.deepcopy(new_alloc.get("groups") or []),
        })
        # 转火指令立即下发（B3 下也立即生效），避免空窗。
        acts, goals = _build_commands(t_now, 0.0)
        pending.clear()
        _apply_batch(acts, goals)
        return True

    # ---- 初始指令：立即生效，避免前 1 s 完全无控 ----
    _decide(0.0, initial=True)

    # ---- 统计量 ----
    min_pair_dist = 999.0
    min_target_dist = 999.0
    min_obstacle_dist = 999.0
    pair_collision_steps = 0
    target_collision_steps = 0
    obstacle_collision_steps = 0
    collision_steps = 0
    path_length = 0.0
    valid_gaps = []
    last_stats = _collision_stats(usvs, targets, obstacles)
    last_gap = _sector_gap_now()
    for tg in targets:
        occ_map[str(tg.target_id)] = _target_occupancy(
            usvs, tg, capture_r, n_sectors)
        hold[str(tg.target_id)] = 0.0

    frames = []
    frame_stride = max(1, int(round(max(float(frame_every_s), dt) / dt)))

    def _snapshot(t_now, st, gap):
        links = []
        for uid in sorted(assign_by_uid.keys()):
            tid = str(assign_by_uid[uid])
            tg = target_by_id.get(tid)
            if tg is None or tg.captured:
                continue
            links.append([int(uid), tid,
                          str(role_by_uid.get(uid, "encircle"))])
        return {
            "t": round(float(t_now), 2),
            "usvs": [{
                "id": int(u.uid),
                "x": round(float(u.x), 2),
                "y": round(float(u.y), 2),
                "h": round(float(math.degrees(u.heading) % 360.0), 1),
                "v": round(float(u.v), 2),
            } for u in usvs],
            "targets": [{
                "id": str(tg.target_id),
                "x": round(float(tg.x), 2),
                "y": round(float(tg.y), 2),
                "h": round(float(math.degrees(tg.heading) % 360.0), 1),
                "v": round(float(tg.v), 2),
                "occ": int(len(occ_map.get(str(tg.target_id), set()))),
                "hold": round(float(hold.get(str(tg.target_id), 0.0)), 2),
                "captured": bool(tg.captured),
            } for tg in targets],
            "min_sep": round(float(st[0]), 2),
            "min_tg": round(float(st[1]), 2),
            "min_obs": round(float(st[2]), 2),
            "gap": round(float(gap), 1),
            "links": links,
        }

    if record_frames:
        frames.append(_snapshot(0.0, last_stats, last_gap))

    # ---- 20 Hz 主循环 ----
    t = 0.0
    next_decision_t = DECIDE_EVERY
    step_idx = 0

    while t < T - 1e-9:
        if t + 1e-9 >= next_decision_t:
            _decide(t)
            next_decision_t += DECIDE_EVERY

        if fidelity == "B3" and pending:
            due = [p for p in pending if p[0] <= t + 1e-9]
            if due:
                pending = [p for p in pending if p[0] > t + 1e-9]
                for _ta, acts, goals in due:
                    _apply_batch(acts, goals)

        prev = [(u.x, u.y) for u in usvs]
        for u in usvs:
            if executor == "ideal":
                _step_ideal(u)
            else:
                _step_pid(u)

        _update_targets_with_obstacles(targets, usvs, obstacles, dt, bounds)

        # ---- 碰撞统计：严格在 _resolve_overlaps 之前 ----
        stats = _collision_stats(usvs, targets, obstacles)
        last_stats = stats
        min_pair, min_tg, min_obs, pair_hit, tg_hit, obs_hit = stats
        if min_pair < min_pair_dist:
            min_pair_dist = min_pair
        if min_tg < min_target_dist:
            min_target_dist = min_tg
        if min_obs < min_obstacle_dist:
            min_obstacle_dist = min_obs
        if pair_hit:
            pair_collision_steps += 1
        if tg_hit:
            target_collision_steps += 1
        if obs_hit:
            obstacle_collision_steps += 1
        if pair_hit or tg_hit or obs_hit:
            collision_steps += 1

        for (x0, y0), u in zip(prev, usvs):
            path_length += math.hypot(u.x - x0, u.y - y0)

        _resolve_overlaps(usvs, targets, obstacles, bounds)
        t += dt
        step_idx += 1

        newly = _update_capture(t)
        gap_now = _sector_gap_now()
        last_gap = gap_now
        valid_gaps.append(gap_now)

        for tid in newly:
            seq_mode = (str((allocation or {}).get("mode")) == "sequential")
            remaining_ids = [str(x.target_id) for x in targets
                             if not x.captured]
            if seq_mode and remaining_ids:
                # sequential：捕获后按实时位置动态转火（逻辑不变）。
                _rebuild_after_switch(t, tid)
                continue
            # simultaneous（或无剩余目标）：立即给完成小组下发驻泊刹车，
            # 不等 2.5 s 后的下一决策周期，避免艇滑出 8~10 m。
            parked = set()
            for uid in group_usv_ids.get(tid, []):
                u = usv_by_id.get(int(uid))
                if u is None:
                    continue
                hd = math.degrees(u.heading) % 360.0
                u.apply_command(0.0, hd)
                current_actions[int(uid)] = (0.0, hd)
                current_goals[int(uid)] = (float(u.x), float(u.y))
                parked.add(int(uid))
            if not parked:
                continue
            # 清理 pending 中针对已驻泊艇的延迟旧指令，
            # 避免 B3 下 1 s 后旧飞行指令又把停好的艇重新激活。
            if pending:
                nxt = []
                for ta, acts, goals in pending:
                    acts2 = {k: v for k, v in acts.items()
                             if int(k) not in parked}
                    if not acts2:
                        continue
                    goals2 = {k: v for k, v in (goals or {}).items()
                              if int(k) not in parked}
                    nxt.append((ta, acts2, goals2))
                pending = nxt

        if record_frames and (step_idx % frame_stride == 0 or
                              all(x.captured for x in targets) or
                              t >= T - 1e-9):
            frames.append(_snapshot(t, stats, gap_now))

        if all(x.captured for x in targets):
            break

    if record_frames:
        final_t = round(float(t), 2)
        if not frames or frames[-1]["t"] < final_t - 1e-9:
            frames.append(_snapshot(t, last_stats, last_gap))

    # ---- 汇总 ----
    captured = all(x.captured for x in targets)
    captured_count = sum(1 for x in targets if x.captured)
    if captured:
        done = [float(v) for v in capture_times.values() if v is not None]
        capture_time = max(done) if done else float(T)
    else:
        capture_time = float(T)

    if min_pair_dist >= 998.0:
        min_pair_dist = 999.0
    if min_target_dist >= 998.0:
        min_target_dist = 999.0
    if min_obstacle_dist >= 998.0:
        min_obstacle_dist = 999.0

    sector_gap = (float(sum(valid_gaps) / len(valid_gaps))
                  if valid_gaps else float(last_gap))
    sector_gap = max(120.0, min(360.0, sector_gap))

    if executor != "ideal":
        thrust_peak, turn_time = _controllers_summary(executors)
    else:
        thrust_peak, turn_time = 0.0, 0.0

    out = {
        "feasible": True,
        "captured": bool(captured),
        "capture_time": float(capture_time),
        "captured_count": int(captured_count),
        "total_targets": int(total_targets),
        "capture_times": {str(k): (round(float(v), 2) if v is not None else None)
                          for k, v in capture_times.items()},
        "min_pair_dist": float(min_pair_dist),
        "min_target_dist": float(min_target_dist),
        "min_obstacle_dist": float(min_obstacle_dist),
        "sector_gap": float(sector_gap),
        "path_length": float(path_length),
        "collision_steps": int(collision_steps),
        "pair_collision_steps": int(pair_collision_steps),
        "target_collision_steps": int(target_collision_steps),
        "obstacle_collision_steps": int(obstacle_collision_steps),
        "switch_events": copy.deepcopy(switch_events),
        "thrust_peak": float(thrust_peak),
        "turn_time": float(turn_time),
        "max_sideslip_deg": float(max(
            (float(getattr(ex, "max_sideslip_deg", 0.0))
             for ex in executors.values()), default=0.0)),
        "decisions": int(decisions),
        "fidelity": str(fidelity),
        "executor": str(executor),
        "allocation": copy.deepcopy(allocation),
        "warnings": warnings,
    }
    if record_frames:
        out["frames"] = frames
        out["world"] = [float(v) for v in world]
        out["obstacles"] = copy.deepcopy(obstacles)
        out["capture_r"] = float(capture_r)
        out["target_safe_dist"] = float(target_safe_dist)
        out["capture_hold"] = float(capture_hold)
    return out


# 向后兼容别名（旧调用方使用 _update_targets）
_update_targets = _update_targets_with_obstacles


__all__ = [
    "detour_waypoint",
    "obstacle_guard_command",
    "rollout_map",
    "_update_targets",
    "_update_targets_with_obstacles",
]
