# -*- coding: utf-8 -*-
"""场景定义：初始构型 + 目标(逃逸者)策略。"""
import math
import random

from .model import Body, wrap_pi

# 三艇从西侧出发，目标在东侧；straight / greedy / cross 三种
SCENARIOS = {
    # 目标匀速直线向东
    "straight": dict(
        usv=[(40.0, 30.0, 0.0), (40.0, 60.0, 0.0), (40.0, 90.0, 0.0)],
        target=(75.0, 60.0, 0.0, 1.6),
        policy="straight",
    ),
    # 目标贪心远离艇群质心
    "greedy": dict(
        usv=[(40.0, 30.0, 0.0), (40.0, 60.0, 0.0), (40.0, 90.0, 0.0)],
        target=(75.0, 60.0, 0.0, 1.6),
        policy="greedy",
    ),
    # 目标从南向北穿越，艇群需要拦截
    "cross": dict(
        usv=[(45.0, 25.0, 0.0), (45.0, 60.0, 0.0), (45.0, 100.0, 0.0)],
        target=(70.0, 10.0, 90.0, 2.0),
        policy="straight",
    ),
}


def build(scenario, seed, sim):
    """按场景与随机种子构造 (usvs, target, policy)。"""
    if scenario not in SCENARIOS:
        raise KeyError("unknown scenario: %s (可选: %s)" % (scenario, ", ".join(SCENARIOS)))

    spec = SCENARIOS[scenario]
    rng = random.Random(seed)

    usvs = []
    for i, (x, y, h) in enumerate(spec["usv"]):
        usvs.append(Body(
            uid=i + 1,
            x=x + rng.uniform(-3.0, 3.0),
            y=y + rng.uniform(-3.0, 3.0),
            heading_deg=h,
            v=0.0,
            v_max=sim["usv_v_max"],
            a_max=sim["usv_a_max"],
            w_max=sim["usv_w_max"],
        ))

    tx, ty, th, tv = spec["target"]
    target = Body(
        uid=99,
        x=tx + rng.uniform(-2.0, 2.0),
        y=ty + rng.uniform(-2.0, 2.0),
        heading_deg=th,
        v=tv,
        v_max=tv,
        a_max=1.0,
        w_max=0.6,
    )
    return usvs, target, spec["policy"]


def _wall_avoid_heading(target, bounds, margin=30.0):
    """靠近边界时把期望航向往场地中心掰，避免目标卡在角落。"""
    xmin, xmax, ymin, ymax = bounds
    w = 0.0
    if target.x < xmin + margin:
        w = max(w, (xmin + margin - target.x) / margin)
    if target.x > xmax - margin:
        w = max(w, (target.x - (xmax - margin)) / margin)
    if target.y < ymin + margin:
        w = max(w, (ymin + margin - target.y) / margin)
    if target.y > ymax - margin:
        w = max(w, (target.y - (ymax - margin)) / margin)
    if w <= 0.0:
        return None
    cx = 0.5 * (xmin + xmax)
    cy = 0.5 * (ymin + ymax)
    to_c = math.atan2(cy - target.y, cx - target.x)
    w = min(1.0, w)
    hx = (1 - w) * math.cos(target.heading) + w * math.cos(to_c)
    hy = (1 - w) * math.sin(target.heading) + w * math.sin(to_c)
    return math.degrees(math.atan2(hy, hx)) % 360.0


def update_target(target, usvs, policy, dt, bounds):
    """目标运动策略。三种：直线、贪心远离质心、穿越。"""
    if policy == "straight":
        target.apply_command(1.0, target.heading_deg)
    elif policy == "greedy":
        cx = sum(u.x for u in usvs) / float(len(usvs))
        cy = sum(u.y for u in usvs) / float(len(usvs))
        away = math.degrees(math.atan2(target.y - cy, target.x - cx))
        target.apply_command(1.0, away)
    else:
        target.apply_command(1.0, target.heading_deg)

    hd_wall = _wall_avoid_heading(target, bounds)
    if hd_wall is not None:
        target.apply_command(1.0, hd_wall)

    target.step(dt)
    target.keep_inside(bounds)
