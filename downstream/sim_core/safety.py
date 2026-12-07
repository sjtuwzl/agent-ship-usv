# -*- coding: utf-8 -*-
"""执行前安全层（方案 A）：艇间分离 + 近目标减速 + 边界回推。

它不改 LLM 的输出，只在"下发执行"之前做一次几何修正，
对应文献里"安全验证 Agent"的角色。默认开启，可用 --no-sep 关掉做对照。
"""
import math

from .model import clamp, wrap_deg360


def _pick_orbit_sign(rx, ry, ux_h, uy_h, hx, hy, target, goal=None):
    """锁定单向绕行符号（+1 逆时针 / -1 顺时针），保证避障全程绝不翻转。

    仅用 USV 自身航向 (ux_h, uy_h) 相对径向 (rx, ry) 的叉积决定转向符号
    （t·u_h = sign * cross_u，故沿 cross_u 同号侧转弯后 |cross_u| 只增不减）。
    严禁使用 target.heading / tvx / tvy：目标转向或触壁反弹时它们会变号，
    导致 USV 避障中途反向打舵。
    cross_u 接近 0（船头几乎正指目标中心）时才依次看 goal 侧与期望航向侧，
    仍无依据则固定返回 +1.0（确定性单向绕行）。
    """
    cross_u = rx * uy_h - ry * ux_h
    if abs(cross_u) > 0.12:
        # 沿当前船头已偏的一侧顺势加大转弯
        return 1.0 if cross_u > 0.0 else -1.0
    if goal is not None:
        cross_g = rx * (float(goal[1]) - target.y) - ry * (float(goal[0]) - target.x)
        if abs(cross_g) > 0.5:
            return 1.0 if cross_g > 0.0 else -1.0
    cross_h = rx * hy - ry * hx
    if abs(cross_h) > 0.2:
        return 1.0 if cross_h > 0.0 else -1.0
    return 1.0


def target_guard_command(u, target, sim, sr, hd_deg, goal=None, lookahead_r=None, safe_margin=0.0):
    """近场目标船防撞护栏（可用于 20 Hz 步进实时保护与决策层安全修正）。

    只拦截真实碰撞风险（相对速度 CPA / 航迹穿心），不打扰安全距离外的正常围捕。
    safe_margin 为额外安全裕度（m），供转向速率慢的执行器（如 pid_aw_lpf）放大防线，
    默认 0.0，向后兼容。
    返回: (sr_safe, hd_deg_safe, triggered)
    """
    if not bool(sim.get("sep", True)):
        return clamp(sr, 0.0, 1.0), wrap_deg360(hd_deg), False

    base_safe_r = float(sim.get("target_safe_dist", 3.8))
    if base_safe_r <= 0.0:
        return clamp(sr, 0.0, 1.0), wrap_deg360(hd_deg), False
    safe_r = base_safe_r + float(safe_margin)
    guard_r = (float(sim.get("target_guard_dist", 9.5)) + 1.5 * float(safe_margin)) if lookahead_r is None else float(lookahead_r)
    hard_r = float(sim.get("target_min_sep", 2.0))

    dx = u.x - target.x
    dy = u.y - target.y
    d = math.hypot(dx, dy)
    hx = math.cos(math.radians(hd_deg))
    hy = math.sin(math.radians(hd_deg))
    if d < 1e-6:
        rx, ry, d = -hx, -hy, 1e-6
    else:
        rx, ry = dx / d, dy / d

    ux_h = math.cos(u.heading)
    uy_h = math.sin(u.heading)
    approach_cmd = -(hx * rx + hy * ry)
    approach_vel = -(ux_h * rx + uy_h * ry)

    # 目标船速度矢量与相对速度（仅用于 CPA 判定，绝不参与转向符号）
    tvx = target.v * math.cos(target.heading)
    tvy = target.v * math.sin(target.heading)
    rvx = u.v * ux_h - tvx
    rvy = u.v * uy_h - tvy
    rv_sq = rvx * rvx + rvy * rvy
    closing = -(rvx * rx + rvy * ry)

    # 相对速度 CPA：判断是否会真的穿心相撞
    t_cpa = 0.0
    d_cpa = d
    if rv_sq > 1e-4:
        t_cpa = clamp(-(dx * rvx + dy * rvy) / rv_sq, 0.0, 3.6)
        d_cpa = math.hypot(dx + rvx * t_cpa, dy + rvy * t_cpa)

    sign = _pick_orbit_sign(rx, ry, ux_h, uy_h, hx, hy, target, goal=goal)
    tx, ty = -ry * sign, rx * sign

    v_escape_sr = clamp((target.v + 1.4) / max(u.v_max, 0.1), 0.70, 1.0)

    # 1) 硬禁入内圈（d < safe_r）：强径向外推 + 切向脱离；
    #    二阶执行器在 < hard_r + 1.5 时另有更强的紧急制动分支。
    w = clamp((safe_r - d) / max(safe_r - hard_r, 0.5), 0.0, 2.0)
    if safe_margin > 0.0 and d < hard_r + 1.5:
        # 二阶执行器（pid_aw_lpf）转向惯性大：< 3.5 m 时只做纯强径向外推，
        # 避免切向分量把船头继续带向目标内切。
        vx = (2.2 + 1.5 * w) * rx + 0.55 * tx
        vy = (2.2 + 1.5 * w) * ry + 0.55 * ty
        hd_new = wrap_deg360(math.degrees(math.atan2(vy, vx)))
        if approach_vel > 0.15:
            # 船头仍在向目标内切：紧急倒车制动，先把速度压到 0 再掉头
            sr_new = 0.0
        else:
            # 船头已转开：保持强径向外推 + 满脱离速度
            sr_new = max(sr, v_escape_sr)
        return clamp(sr_new, 0.0, 1.0), hd_new, True
    if d < safe_r:
        if d < hard_r + 1.0:
            # < 3.0 m：以强径向外推为主
            vx = (1.6 + 1.4 * w) * rx + 0.70 * tx
            vy = (1.6 + 1.4 * w) * ry + 0.70 * ty
        else:
            # 3.0 ~ 3.8 m：径向与切向均衡外推绕行
            vx = (0.75 + 0.9 * w) * rx + 1.0 * tx
            vy = (0.75 + 0.9 * w) * ry + 1.0 * ty
        hd_new = wrap_deg360(math.degrees(math.atan2(vy, vx)))
        if approach_vel > 0.25:
            # 船头仍直冲目标内侧：降速缩小转弯半径，快速掉头
            sr_new = min(sr, 0.30)
        elif approach_vel > 0.05:
            # 过渡段：船头仍在内切、d 还在缩小，保持低速转弯，绝不提前加速
            sr_new = min(sr, 0.55)
        else:
            # 船头已转过垂直线、朝侧外方：全力脱离，避免被移动目标顶撞
            sr_new = max(sr, v_escape_sr)
        return clamp(sr_new, 0.0, 1.0), hd_new, True

    # 2) 真实 CPA 碰撞拦截（外圈）：无真实威胁时不干预
    dyn_guard_r = max(guard_r, safe_r + max(0.0, closing) * 2.0)
    if d < dyn_guard_r:
        proj_cmd = -(dx * hx + dy * hy)
        perp_cmd = abs(dx * hy - dy * hx)

        # 若目标点就在目标船近侧（无需穿过目标船），仅在确实逼近时干预
        goal_before_target = False
        if goal is not None:
            d_goal = math.hypot(float(goal[0]) - u.x, float(goal[1]) - u.y)
            if d_goal < max(0.0, proj_cmd - 1.0) and d > safe_r + 1.0:
                goal_before_target = True

        cpa_threat = (0.0 < t_cpa <= 3.6) and (d_cpa < safe_r) and (closing > 0.30)
        cmd_threat = ((not goal_before_target) and (proj_cmd > 0.0)
                      and (perp_cmd < safe_r - 0.1) and (approach_cmd > 0.25)
                      and (d < guard_r))

        if cpa_threat or cmd_threat:
            if d < safe_r + 2.5 or (cpa_threat and t_cpa < 2.2):
                # 紧迫：纯绕行 + 外推，不混回内指航向
                vx = 0.55 * rx + 1.0 * tx
                vy = 0.55 * ry + 1.0 * ty
                hd_new = wrap_deg360(math.degrees(math.atan2(vy, vx)))
                if approach_vel > 0.30:
                    # 船头仍朝目标内侧斜切：缩弯掉头
                    sr_new = min(sr, 0.35)
                elif approach_vel > 0.05:
                    # 过渡段：仍在内切，保持过渡速度，不提前加速放大转弯半径
                    sr_new = min(sr, 0.60)
                else:
                    # 船头已朝侧外方：顺滑加速脱离
                    sr_new = clamp(max(sr, 0.70), 0.70, 0.95)
            else:
                # 中远距：平滑向切向 + 外推方向偏转，不刻意压低速度
                blend = clamp((dyn_guard_r - d) / max(dyn_guard_r - safe_r, 0.5), 0.45, 1.0)
                vx = (1.0 - blend) * hx + blend * (tx + 0.45 * rx)
                vy = (1.0 - blend) * hy + blend * (ty + 0.45 * ry)
                hd_new = wrap_deg360(math.degrees(math.atan2(vy, vx)))
                sr_new = sr
            return clamp(sr_new, 0.0, 1.0), hd_new, True

    return clamp(sr, 0.0, 1.0), wrap_deg360(hd_deg), False


def apply_safety(env, actions, sim, goals=None):
    """返回 (修正后的 actions, 修正条数, 减速条数)。"""
    if not actions:
        return actions, 0, 0

    sep_on = bool(sim.get("sep", True))
    sep_dist = float(sim.get("sep_dist", 5.0))
    gain = float(sim.get("sep_gain", 1.0))
    tan = float(sim.get("sep_tangential", 0.6))
    damp = bool(sim.get("damp_near_target", True))
    capture_r = float(sim["capture_r"])

    out = {}
    n_fix = 0
    n_damp = 0

    for u in env.usvs:
        if u.uid not in actions:
            continue
        sr, hd = actions[u.uid]
        g = (goals or {}).get(u.uid)
        hx = math.cos(math.radians(hd))
        hy = math.sin(math.radians(hd))

        # ---- 1) 艇间分离：斥力 + 切向分量 ----
        if sep_on:
            rx = ry = 0.0
            for v in env.usvs:
                if v is u:
                    continue
                dx, dy = u.x - v.x, u.y - v.y
                d = math.hypot(dx, dy)
                if 1e-6 < d < sep_dist:
                    w = (sep_dist - d) / sep_dist
                    rx += w * dx / d
                    ry += w * dy / d

            mag = math.hypot(rx, ry)
            if mag > 1e-6:
                rx, ry = rx / mag, ry / mag
                tx, ty = -ry, rx                      # 垂直方向，绕开而不是顶牛
                hx2 = hx + gain * 1.2 * (rx + tan * tx)
                hy2 = hy + gain * 1.2 * (ry + tan * ty)
                hd = wrap_deg360(math.degrees(math.atan2(hy2, hx2)))
                sr = max(0.20, sr * (1.0 - 0.60 * min(1.0, mag)))
                n_fix += 1

        # ---- 2) 近目标减速：进圈后降速，方便"占住"而非冲过去 ----
        if damp:
            d_tg = u.dist_to(env.target)
            if d_tg < capture_r:
                # 不是"越慢越好"：要跟住目标的速度，略快一点用于收敛
                v_hold = env.target.v + 0.3
                sr_cap = clamp(v_hold / u.v_max, 0.35, 0.95)
                sr = min(sr, sr_cap)
                n_damp += 1

        # ---- 3) 边界回推 ----
        xmin, xmax, ymin, ymax = env.bounds
        edge = 12.0
        bx = by = 0.0
        if u.x < xmin + edge:
            bx += 1.0
        if u.x > xmax - edge:
            bx -= 1.0
        if u.y < ymin + edge:
            by += 1.0
        if u.y > ymax - edge:
            by -= 1.0
        if abs(bx) + abs(by) > 0:
            hx_cur = math.cos(math.radians(hd))
            hy_cur = math.sin(math.radians(hd))
            hx2 = hx_cur + 1.5 * bx
            hy2 = hy_cur + 1.5 * by
            hd = wrap_deg360(math.degrees(math.atan2(hy2, hx2)))
            n_fix += 1

        # ---- 4) 到达围捕点后驻留：朝内、匹配目标速度，避免绕圈 ----
        if g is not None:
            dg = math.hypot(u.x - g[0], u.y - g[1])
            if dg < 3.0:
                # 与目标同向同速 => 保持相对位置，扇区才不会漂
                hd = env.target.heading_deg
                sr = clamp(env.target.v / u.v_max, 0.30, 0.90)
                n_fix += 1

        # ---- 5) 目标船防撞排斥与绕行（最高优先级，避免横穿目标船圆心） ----
        if sep_on:
            sr_tg, hd_tg, tg_hit = target_guard_command(
                u, env.target, sim, sr, hd, goal=g, lookahead_r=max(12.0, float(sim.get("target_guard_dist", 9.5)))
            )
            if tg_hit:
                sr, hd = sr_tg, hd_tg
                n_fix += 1

        out[u.uid] = (clamp(sr, 0.0, 1.0), hd)

    return out, n_fix, n_damp
