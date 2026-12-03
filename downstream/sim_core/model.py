# -*- coding: utf-8 -*-
"""二维三自由度运动体与工具函数。"""
import math


def wrap_pi(a):
    """角度归一化到 (-pi, pi]。"""
    while a > math.pi:
        a -= 2.0 * math.pi
    while a <= -math.pi:
        a += 2.0 * math.pi
    return a


def wrap_deg360(d):
    return d % 360.0


def wrap_deg180(d):
    """归一化到 (-180, 180]。"""
    d = d % 360.0
    return d - 360.0 if d > 180.0 else d


def clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else x)


class Body(object):
    """平面运动体：位置 (x, y)、航向 psi、纵向速度 v。

    控制量是一阶的：目标速度比例 + 目标航向，由加速度/角速度限幅逼近。
    这样既简单，又天然满足"指令平滑"，不会因为 LLM 两次决策跳变而画圈。
    """

    def __init__(self, uid, x, y, heading_deg=0.0, v=0.0,
                 v_max=3.0, a_max=0.6, w_max=0.9):
        self.uid = int(uid)
        self.x = float(x)
        self.y = float(y)
        self.heading = math.radians(heading_deg)
        self.v = float(v)
        self.v_max = float(v_max)
        self.a_max = float(a_max)
        self.w_max = float(w_max)
        self.cmd_speed_ratio = clamp(v / v_max, 0.0, 1.0) if v_max > 0 else 0.0
        self.cmd_heading = self.heading

    # ---------------- 控制 ----------------
    def apply_command(self, speed_ratio, heading_deg):
        self.cmd_speed_ratio = clamp(float(speed_ratio), 0.0, 1.0)
        self.cmd_heading = math.radians(wrap_deg360(float(heading_deg)))

    def step(self, dt):
        v_target = self.cmd_speed_ratio * self.v_max
        dv = clamp(v_target - self.v, -self.a_max * dt, self.a_max * dt)
        self.v = clamp(self.v + dv, 0.0, self.v_max)

        dpsi = clamp(wrap_pi(self.cmd_heading - self.heading),
                     -self.w_max * dt, self.w_max * dt)
        self.heading = wrap_pi(self.heading + dpsi)

        self.x += self.v * math.cos(self.heading) * dt
        self.y += self.v * math.sin(self.heading) * dt

    def keep_inside(self, bounds):
        """触壁反射，避免艇跑出场景导致指标失真。"""
        xmin, xmax, ymin, ymax = bounds
        if self.x < xmin or self.x > xmax:
            self.heading = wrap_pi(math.pi - self.heading)
            self.x = clamp(self.x, xmin, xmax)
        if self.y < ymin or self.y > ymax:
            self.heading = wrap_pi(-self.heading)
            self.y = clamp(self.y, ymin, ymax)

    # ---------------- 查询 ----------------
    @property
    def pos(self):
        return (self.x, self.y)

    @property
    def heading_deg(self):
        return math.degrees(self.heading) % 360.0

    def dist_to(self, other):
        return math.hypot(self.x - other.x, self.y - other.y)

    def bearing_to(self, other):
        """本艇指向 other 的方位角(度)。"""
        return math.degrees(math.atan2(other.y - self.y, other.x - self.x)) % 360.0

    def state(self):
        return dict(x=round(self.x, 2), y=round(self.y, 2),
                    v=round(self.v, 2), h=round(self.heading_deg, 1))
