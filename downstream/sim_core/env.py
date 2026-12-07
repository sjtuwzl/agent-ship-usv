# -*- coding: utf-8 -*-
"""围捕环境：状态推进、部分可观测、捕获判定、轨迹记录。"""
import math

from ..config import SIM
from .model import wrap_deg360
from .scenarios import build, update_target


class EncircleEnv(object):
    def __init__(self, scenario="straight", seed=0, sim=None):
        self.sim = dict(SIM)
        if sim:
            self.sim.update(sim)
        self.scenario = scenario
        self.seed = int(seed)
        self.reset()

    # ------------------------------------------------------------------
    def reset(self):
        self.usvs, self.target, self.policy = build(self.scenario, self.seed, self.sim)
        self.bounds = tuple(self.sim["world"])
        self.dt = float(self.sim["dt"])
        self.t = 0.0
        self.step_idx = 0
        self.captured = False
        self.capture_time = None
        self.hold = 0.0
        self.sectors_occupied = 0
        # 每艘艇最近一次看到目标的记录: uid -> (x, y, t)
        self.last_seen = {}
        # 轨迹采样(每 0.5 s 一条)
        self.traj = []
        self._traj_every = max(1, int(round(0.5 / self.dt)))
        self._record()

    # ------------------------------------------------------------------
    def _record(self):
        row = dict(t=round(self.t, 2))
        for u in self.usvs:
            row["u%d" % u.uid] = (round(u.x, 2), round(u.y, 2))
        row["tg"] = (round(self.target.x, 2), round(self.target.y, 2))
        self.traj.append(row)

    # ------------------------------------------------------------------
    def sectors(self):
        """返回被占据的扇区集合（仅统计捕获半径内的艇）。"""
        n = int(self.sim["capture_sectors"])
        r = float(self.sim["capture_r"])
        occ = set()
        for u in self.usvs:
            d = u.dist_to(self.target)
            if d <= r:
                ang = math.atan2(u.y - self.target.y, u.x - self.target.x)
                idx = int((ang + math.pi) / (2.0 * math.pi) * n) % n
                occ.add(idx)
        return occ

    def capture(self):
        occ = self.sectors()
        self.sectors_occupied = len(occ)
        if len(occ) >= int(self.sim["capture_need"]):
            self.hold += self.dt
            if not self.captured and self.hold >= float(self.sim["capture_hold"]):
                self.captured = True
                self.capture_time = self.t
        else:
            self.hold = 0.0
        return self.captured

    # ------------------------------------------------------------------
    def apply_actions(self, actions):
        """actions: {usv_id: (speed_ratio, heading_deg)}；None 表示保持原指令。"""
        if not actions:
            return 0
        n = 0
        for u in self.usvs:
            if u.uid in actions:
                sr, hd = actions[u.uid]
                u.apply_command(sr, hd)
                n += 1
        return n

    def step(self, actions=None):
        self.apply_actions(actions)

        for u in self.usvs:
            u.step(self.dt)
            u.keep_inside(self.bounds)

        update_target(self.target, self.usvs, self.policy, self.dt, self.bounds)
        self._resolve_overlaps()

        self.t += self.dt
        self.step_idx += 1

        # 可见性更新
        for u in self.usvs:
            if u.dist_to(self.target) <= float(self.sim["perception_r"]):
                self.last_seen[u.uid] = (self.target.x, self.target.y, self.t)

        self.capture()

        if self.step_idx % self._traj_every == 0:
            self._record()
        return self.captured

    # ------------------------------------------------------------------
    def _resolve_overlaps(self):
        """船体最小间距：纯几何约束，避免两艇或艇与目标船重叠导致指标失真。"""
        dmin = float(self.sim.get("min_sep", 2.0))
        dmin_tg = float(self.sim.get("target_min_sep", dmin))
        n = len(self.usvs)
        if dmin > 0.0:
            for i in range(n):
                for j in range(i + 1, n):
                    a, b = self.usvs[i], self.usvs[j]
                    dx, dy = b.x - a.x, b.y - a.y
                    d = math.hypot(dx, dy)
                    if d < dmin:
                        if d < 1e-6:
                            dx, dy, d = 1.0, 0.0, 1.0
                        ux, uy = dx / d, dy / d
                        push = (dmin - d) * 0.5
                        a.x -= ux * push
                        a.y -= uy * push
                        b.x += ux * push
                        b.y += uy * push
        if dmin_tg > 0.0:
            tg = self.target
            for u in self.usvs:
                dx, dy = u.x - tg.x, u.y - tg.y
                d = math.hypot(dx, dy)
                if d < dmin_tg:
                    if d < 1e-6:
                        dx, dy, d = 1.0, 0.0, 1.0
                    ux, uy = dx / d, dy / d
                    push = dmin_tg - d
                    u.x += ux * push
                    u.y += uy * push
                    u.keep_inside(self.bounds)

    def target_visible(self):
        r = float(self.sim["perception_r"])
        return any(u.dist_to(self.target) <= r for u in self.usvs)

    def observe(self):
        """给 LLM 的观测（结构化、已做脱敏与舍入以省 token）。"""
        n_sec = int(self.sim["capture_sectors"])
        usvs = []
        for u in self.usvs:
            ang = math.atan2(u.y - self.target.y, u.x - self.target.x)
            sec = int((ang + math.pi) / (2.0 * math.pi) * n_sec) % n_sec
            usvs.append(dict(
                id=u.uid,
                sector=sec,
                x=round(u.x, 1), y=round(u.y, 1),
                speed=round(u.v, 2),
                heading=round(u.heading_deg, 1),
                cmd=(round(u.cmd_speed_ratio, 2), round(math.degrees(u.cmd_heading) % 360.0, 1)),
                dist_tg=round(u.dist_to(self.target), 1),
                bearing_tg=round(u.bearing_to(self.target), 1),
            ))

        visible = self.target_visible()
        if visible:
            tg = dict(id=1, visible=1,
                      x=round(self.target.x, 1), y=round(self.target.y, 1),
                      v=round(self.target.v, 2),
                      heading=round(self.target.heading_deg, 1),
                      age=0.0)
        elif self.last_seen:
            x, y, ts = max(self.last_seen.values(), key=lambda r: r[2])
            tg = dict(id=1, visible=0, x=round(x, 1), y=round(y, 1),
                      age=round(self.t - ts, 1))
        else:
            tg = dict(id=1, visible=0, x=None, y=None, age=-1.0)

        return dict(
            t=round(self.t, 1),
            step=self.step_idx,
            world=[int(v) for v in self.bounds],
            usvs=usvs,
            target=[tg],
            capture=dict(occupied=self.sectors_occupied,
                         total=int(self.sim["capture_sectors"]),
                         need=int(self.sim["capture_need"]),
                         r=float(self.sim["capture_r"]),
                         hold=round(self.hold, 1)),
        )

    # ------------------------------------------------------------------
    def mean_dist(self):
        return sum(u.dist_to(self.target) for u in self.usvs) / float(len(self.usvs))

    def min_pair_dist(self):
        best = 1e9
        for i in range(len(self.usvs)):
            for j in range(i + 1, len(self.usvs)):
                best = min(best, self.usvs[i].dist_to(self.usvs[j]))
        return best if best < 1e8 else 0.0

    def snapshot(self):
        return dict(
            t=round(self.t, 2),
            usvs=[dict(id=u.uid, x=round(u.x, 2), y=round(u.y, 2),
                       heading=round(u.heading_deg, 1), v=round(u.v, 2)) for u in self.usvs],
            target=dict(x=round(self.target.x, 2), y=round(self.target.y, 2),
                        heading=round(self.target.heading_deg, 1), v=round(self.target.v, 2)),
            sectors=self.sectors_occupied,
            captured=self.captured,
        )
