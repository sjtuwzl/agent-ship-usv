# -*- coding: utf-8 -*-
"""执行前安全层（方案 A）：艇间分离 + 近目标减速 + 边界回推。

它不改 LLM 的输出，只在"下发执行"之前做一次几何修正，
对应文献里"安全验证 Agent"的角色。默认开启，可用 --no-sep 关掉做对照。
"""
import math

from .model import clamp, wrap_deg360


def apply_safety(env, actions, sim, goals=None):
    """返回 (修正后的 actions, 修正条数, 减速条数)。"""
    if not actions:
        return actions, 0, 0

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
        hx = math.cos(math.radians(hd))
        hy = math.sin(math.radians(hd))

        # ---- 1) 艇间分离：斥力 + 切向分量 ----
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
            hx2 = hx + 1.5 * bx
            hy2 = hy + 1.5 * by
            if abs(bx) + abs(by) > 0:
                hd = wrap_deg360(math.degrees(math.atan2(hy2, hx2)))
                n_fix += 1

        # ---- 4) 到达围捕点后驻留：朝内、匹配目标速度，避免绕圈 ----
        g = (goals or {}).get(u.uid)
        if g is not None:
            dg = math.hypot(u.x - g[0], u.y - g[1])
            if dg < 3.0:
                # 与目标同向同速 => 保持相对位置，扇区才不会漂
                hd = env.target.heading_deg
                sr = clamp(env.target.v / u.v_max, 0.30, 0.90)
                n_fix += 1

        out[u.uid] = (clamp(sr, 0.0, 1.0), hd)

    return out, n_fix, n_damp
