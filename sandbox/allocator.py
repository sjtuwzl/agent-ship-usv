# -*- coding: utf-8 -*-
"""传统多目标任务分配引擎（决策 2A）。

支持三种求解器：

* ``milp``      : 0-1 混合整数线性规划（scipy.optimize.milp），可注入硬指派；
* ``hungarian`` : 槽位展开 + 匈牙利算法（scipy.optimize.linear_sum_assignment）；
* ``greedy``    : 按目标优先级逐组挑选最近 USV。

当 ``N < need_per_target * M`` 时自动进入 sequential 模式：先围最高优先级
目标，剩余艇牵制 / 监视下一个目标，返回 ``queued_targets`` 供仿真引擎在
捕获后动态转火。

当 ``N >= need_per_target * M`` 时进入 simultaneous 模式：富余兵力按目标
优先级轮询成配额（如 4 艇 1 目标 -> 4 艇同围；7 艇 2 目标 -> 4 + 3），保证
全部 N 艘 USV 参与合围、组内槽位均布。
"""
import math
import time
import copy

from downstream.sim_core.model import clamp, wrap_pi

from .map_spec import normalize_map_spec

try:  # pragma: no cover - 环境缺少 scipy 时仍可退化到 greedy
    import numpy as _np
    from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
    from scipy.optimize import milp as _milp
    from scipy.optimize import LinearConstraint as _LinearConstraint
    from scipy.optimize import Bounds as _Bounds
    _HAS_NUMPY = True
    _HAS_HUNGARIAN = True
    _HAS_MILP = True
except Exception:  # noqa: BLE001
    try:
        import numpy as _np
        from scipy.optimize import linear_sum_assignment as _linear_sum_assignment
        _HAS_NUMPY = True
        _HAS_HUNGARIAN = True
    except Exception:  # noqa: BLE001
        _np = None
        _linear_sum_assignment = None
        _HAS_NUMPY = False
        _HAS_HUNGARIAN = False
    _milp = None
    _LinearConstraint = None
    _Bounds = None
    _HAS_MILP = False

_EPS = 1e-9
_BIG = 1.0e8


# ----------------------------------------------------------------------
# 几何 / 代价工具
# ----------------------------------------------------------------------
def _angle_diff_rad(a, b):
    """返回 a-b 归一化到 (-pi, pi] 的角差。"""
    return wrap_pi(float(a) - float(b))


def _usv_xy(usv):
    if isinstance(usv, dict):
        return float(usv.get("x", 0.0)), float(usv.get("y", 0.0))
    return float(getattr(usv, "x", 0.0)), float(getattr(usv, "y", 0.0))


def _usv_heading_deg(usv):
    if isinstance(usv, dict):
        return float(usv.get("heading", 0.0))
    h = getattr(usv, "heading_deg", None)
    if h is not None:
        try:
            return float(h)
        except (TypeError, ValueError):
            pass
    try:
        return math.degrees(float(getattr(usv, "heading", 0.0))) % 360.0
    except (TypeError, ValueError):
        return 0.0


def _obstacle_fields(obs):
    if isinstance(obs, dict):
        return float(obs.get("x", 0.0)), float(obs.get("y", 0.0)), float(obs.get("r", 0.0))
    return (float(getattr(obs, "x", 0.0)), float(getattr(obs, "y", 0.0)),
            float(getattr(obs, "r", 0.0)))


def _segment_blocked_penalty(x1, y1, x2, y2, obstacles):
    """连线穿过圆形障碍物所需的绕障附加路程估计。

    若线段到圆心垂距 ``< obs.r + 2.5`` 且投影落在线段内，累加
    ``1.6 * obs.r`` 的绕行代价。
    """
    if not obstacles:
        return 0.0
    x1, y1, x2, y2 = float(x1), float(y1), float(x2), float(y2)
    dx, dy = x2 - x1, y2 - y1
    l2 = dx * dx + dy * dy
    penalty = 0.0
    for obs in obstacles:
        ox, oy, r = _obstacle_fields(obs)
        if r <= 0.0:
            continue
        if l2 < _EPS:
            t = 0.0
        else:
            t = ((ox - x1) * dx + (oy - y1) * dy) / l2
        if t < -_EPS or t > 1.0 + _EPS:
            continue
        t = clamp(t, 0.0, 1.0)
        px = x1 + t * dx
        py = y1 + t * dy
        if math.hypot(px - ox, py - oy) < r + 2.5:
            penalty += 1.6 * r
    return float(penalty)


def _pair_cost(usv, tx, ty, obstacles, dynamics_aware=False,
               v_max=3.0864, v_current=0.25, beta_current_deg=45.0):
    """欧氏距离 + 绕障附加代价 + 轻微航向转向代价。

    ``dynamics_aware=False``（默认）时返回与原实现 100% 相同的几何代价，
    保证既有调用方 / 单元测试完全不受影响。``dynamics_aware=True`` 时改为
    **预计航行时间**（s）：绕障后的有效航程除以沿方位投影的有效航速，再叠加
    欠驱动转向的时间惩罚 ``2.5 * turn``。
    """
    ux, uy = _usv_xy(usv)
    dist = math.hypot(float(tx) - ux, float(ty) - uy)
    bearing = math.atan2(float(ty) - uy, float(tx) - ux)
    heading = math.radians(_usv_heading_deg(usv))
    turn = abs(_angle_diff_rad(heading, bearing))
    if not dynamics_aware:
        return float(dist + _segment_blocked_penalty(ux, uy, tx, ty, obstacles)
                     + 2.0 * turn)

    eff_dist = float(dist) + _segment_blocked_penalty(
        ux, uy, tx, ty, obstacles)
    beta_rad = math.radians(float(beta_current_deg))
    v_eff = max(0.6, float(v_max) + float(v_current) *
                math.cos(bearing - beta_rad))
    return float(eff_dist / v_eff + 2.5 * turn)


def _target_slots(target, k, r_slot=9.0):
    """围绕目标均匀展开 k 个外围扇区槽位点。

    返回 ``[(sx, sy, slot_idx), ...]``，槽位角为 ``2*pi*s/k``。
    """
    k = max(0, int(k))
    if k <= 0:
        return []
    if isinstance(target, dict):
        tx, ty = float(target.get("x", 0.0)), float(target.get("y", 0.0))
    else:
        tx, ty = float(getattr(target, "x", 0.0)), float(getattr(target, "y", 0.0))
    r_slot = max(0.1, float(r_slot))
    out = []
    for s in range(k):
        ang = 2.0 * math.pi * s / float(k)
        out.append((float(tx + r_slot * math.cos(ang)),
                    float(ty + r_slot * math.sin(ang)), int(s)))
    return out


def _segments_intersect(p1, p2, p3, p4):
    """二维线段是否相交（含端点接触）。"""
    def orient(a, b, c):
        return ((b[0] - a[0]) * (c[1] - a[1]) -
                (b[1] - a[1]) * (c[0] - a[0]))

    def on_seg(a, b, c):
        return (min(a[0], b[0]) - _EPS <= c[0] <= max(a[0], b[0]) + _EPS and
                min(a[1], b[1]) - _EPS <= c[1] <= max(a[1], b[1]) + _EPS)

    o1 = orient(p1, p2, p3)
    o2 = orient(p1, p2, p4)
    o3 = orient(p3, p4, p1)
    o4 = orient(p3, p4, p2)

    if ((o1 > _EPS and o2 < -_EPS) or (o1 < -_EPS and o2 > _EPS)) and \
       ((o3 > _EPS and o4 < -_EPS) or (o3 < -_EPS and o4 > _EPS)):
        return True
    if abs(o1) <= _EPS and on_seg(p1, p2, p3):
        return True
    if abs(o2) <= _EPS and on_seg(p1, p2, p4):
        return True
    if abs(o3) <= _EPS and on_seg(p3, p4, p1):
        return True
    if abs(o4) <= _EPS and on_seg(p3, p4, p2):
        return True
    return False


def _count_path_crossings(segments):
    n = len(segments)
    crossings = 0
    for i in range(n):
        for j in range(i + 1, n):
            if _segments_intersect(segments[i][0], segments[i][1],
                                   segments[j][0], segments[j][1]):
                crossings += 1
    return int(crossings)


def _slot_assignment(usv_by_id, ids, target, obstacles, r_slot=9.0,
                     dynamics_aware=False, v_max=3.0864,
                     v_current=0.25, beta_current_deg=45.0):
    """把一组 USV 对齐到目标周围均匀槽位，返回 uid -> 记录 dict。

    优先使用匈牙利算法求全局最小代价；scipy 不可用时退化为按方位角排序后
    枚举循环移位的确定性匹配。``dynamics_aware`` 等参数原样透传给
    ``_pair_cost``；默认关闭时行为与旧实现完全一致。
    """
    ids = [int(u) for u in ids]
    k = len(ids)
    if k == 0:
        return {}, 0.0
    if isinstance(target, dict):
        tx, ty = float(target.get("x", 0.0)), float(target.get("y", 0.0))
    else:
        tx, ty = float(getattr(target, "x", 0.0)), float(getattr(target, "y", 0.0))
    slots = _target_slots(target, k, r_slot=r_slot)
    costs = [[_pair_cost(usv_by_id[uid], slots[s][0], slots[s][1], obstacles,
                         dynamics_aware=dynamics_aware, v_max=v_max,
                         v_current=v_current,
                         beta_current_deg=beta_current_deg)
              for s in range(k)] for uid in ids]

    pairs = []
    if k > 1 and _HAS_HUNGARIAN and _HAS_NUMPY:
        try:
            mat = _np.asarray(costs, dtype=float)
            rows, cols = _linear_sum_assignment(mat)
            pairs = [(int(r), int(c)) for r, c in zip(rows, cols)]
        except Exception:  # noqa: BLE001
            pairs = []
    if not pairs:
        # 确定性退化：按 USV 相对目标方位角排序，枚举槽位循环移位。
        order = sorted(range(k), key=lambda i: math.atan2(
            _usv_xy(usv_by_id[ids[i]])[1] - ty,
            _usv_xy(usv_by_id[ids[i]])[0] - tx))
        best = None
        for shift in range(k):
            cand = [(order[i], (i + shift) % k) for i in range(k)]
            score = sum(costs[r][c] for r, c in cand)
            if best is None or score < best[0]:
                best = (score, cand)
        pairs = best[1] if best is not None else [(i, i) for i in range(k)]

    assigned = {}
    total = 0.0
    for r, c in pairs:
        uid = ids[r]
        sx, sy, sidx = slots[c]
        cost = float(costs[r][c])
        ang = math.degrees(math.atan2(sy - ty, sx - tx)) % 360.0
        assigned[uid] = {
            "slot_idx": int(sidx),
            "angle": float(round(ang, 3)),
            "point": (float(sx), float(sy)),
            "cost": cost,
        }
        total += cost
    return assigned, float(total)


# ----------------------------------------------------------------------
# 三种求解器
# ----------------------------------------------------------------------
def _allowed(uid, tid, forbidden):
    return (int(uid), str(tid)) not in forbidden


def _solve_greedy(usv_by_id, ids, ordered_targets, need, obstacles,
                  fixed=None, forbidden=None, quotas=None, dynamics_kw=None):
    """按目标优先级逐组挑选最近 USV，多余艇按最近目标归属。

    ``quotas`` 给出每个活跃目标的最终配额（simultaneous 富余兵力已按优先级
    轮询展开），缺省时退化为每目标 ``need`` 艘。``dynamics_kw`` 透传给
    ``_pair_cost``，缺省（None）时保持纯几何代价。
    """
    fixed = dict(fixed or {})
    forbidden = set(forbidden or set())
    quotas = {str(k): max(int(need), int(v)) for k, v in (quotas or {}).items()}
    dkw = dict(dynamics_kw or {})
    ids = [int(u) for u in ids]
    if not ids:
        return {}, []

    def quota_of(tid):
        return int(quotas.get(str(tid), int(need)))

    warnings = []
    assign = {}
    pool = set(ids)
    target_ids = [t["id"] for t in ordered_targets]
    load = {tid: 0 for tid in target_ids}

    for uid in list(pool):
        tid = fixed.get(uid)
        if tid in target_ids:
            assign[uid] = tid
            load[tid] += 1
            pool.discard(uid)

    for target in ordered_targets:
        tid = target["id"]
        quota = quota_of(tid)
        need_more = max(0, quota - int(load.get(tid, 0)))
        if need_more <= 0:
            continue
        candidates = [uid for uid in pool if _allowed(uid, tid, forbidden)]
        candidates.sort(key=lambda uid: (_pair_cost(
            usv_by_id[uid], target["x"], target["y"], obstacles,
            **dkw), uid))
        for uid in candidates[:need_more]:
            assign[uid] = tid
            load[tid] += 1
            pool.discard(uid)
        if len(candidates) < need_more:
            warnings.append("目标 %s 可用 USV 不足 %d 艘" % (tid, need_more))

    for uid in sorted(pool):
        feasible = [tid for tid in target_ids if _allowed(uid, tid, forbidden)]
        if not feasible:
            warnings.append("USV %d 的禁止约束覆盖了全部目标，已放宽" % uid)
            feasible = list(target_ids)
        # 先补足尚未达到配额的目标，再按最近代价归属。
        deficits = [tid for tid in feasible if load.get(tid, 0) < quota_of(tid)]
        candidates = deficits if deficits else feasible
        tid = min(candidates, key=lambda t: (
            _pair_cost(usv_by_id[uid],
                       ordered_targets[target_ids.index(t)]["x"],
                       ordered_targets[target_ids.index(t)]["y"],
                       obstacles, **dkw), t))
        assign[uid] = tid
        load[tid] = load.get(tid, 0) + 1
    return assign, warnings


def _solve_hungarian(usv_by_id, ids, ordered_targets, need, obstacles,
                     fixed=None, forbidden=None, quotas=None,
                     dynamics_kw=None):
    """槽位展开 + 匈牙利一步求全局最优无交叉分配。

    ``quotas`` 决定每个活跃目标展开多少个外围槽位（simultaneous 下富余
    兵力全部参与合围），缺省时每目标 ``need`` 艘。``dynamics_kw`` 透传给
    ``_pair_cost``，缺省（None）时保持纯几何代价。

    返回 ``(assign, warnings)``；无法满足固定指派配额时 ``assign=None``。
    """
    fixed = dict(fixed or {})
    forbidden = set(forbidden or set())
    quotas = {str(k): max(int(need), int(v)) for k, v in (quotas or {}).items()}
    dkw = dict(dynamics_kw or {})
    ids = [int(u) for u in ids]
    target_ids = [t["id"] for t in ordered_targets]
    warnings = []
    if not ids:
        return {}, warnings

    # 固定指派先落地，剩余槽位数 = 目标配额 - 已固定数
    fixed_count = {tid: 0 for tid in target_ids}
    assign = {}
    for uid in ids:
        tid = fixed.get(uid)
        if tid in target_ids:
            if not _allowed(uid, tid, forbidden):
                warnings.append("USV %d 的固定指派与禁止约束冲突，已忽略固定指派" % uid)
                continue
            assign[uid] = tid
            fixed_count[tid] += 1

    counts = {}
    for tid in target_ids:
        base = int(quotas.get(tid, int(need)))
        counts[tid] = max(base, int(fixed_count[tid]))
    if sum(counts.values()) > len(ids):
        warnings.append("固定指派数量超过可用 USV 总数，无法满足所有目标最低兵力")
        return None, warnings

    remainder = len(ids) - sum(counts.values())
    m = len(target_ids)
    for i in range(remainder):
        counts[target_ids[i % m]] += 1

    rows = [uid for uid in ids if uid not in assign]
    slots = []
    for target in ordered_targets:
        tid = target["id"]
        k_rows = int(counts[tid] - fixed_count[tid])
        if k_rows <= 0:
            continue
        for (sx, sy, sidx) in _target_slots(target, k_rows, r_slot=9.0):
            slots.append((tid, sidx, float(sx), float(sy)))
    if len(rows) != len(slots):
        warnings.append("匈牙利槽位数量与待分配 USV 数量不一致")
        return None, warnings

    n = len(rows)
    if n == 0:
        return assign, warnings

    if _HAS_HUNGARIAN and _HAS_NUMPY:
        mat = _np.full((n, n), _BIG, dtype=float)
        for i, uid in enumerate(rows):
            for j, (tid, _sidx, sx, sy) in enumerate(slots):
                if _allowed(uid, tid, forbidden):
                    mat[i, j] = _pair_cost(usv_by_id[uid], sx, sy, obstacles,
                                           **dkw)
        try:
            ri, ci = _linear_sum_assignment(mat)
        except Exception as exc:  # noqa: BLE001
            warnings.append("匈牙利求解异常，已降级为 greedy：%s" % exc)
            return None, warnings
        for r, c in zip(ri, ci):
            if mat[int(r), int(c)] >= _BIG * 0.5:
                warnings.append("匈牙利解违反禁止约束，已降级")
                return None, warnings
            assign[int(rows[int(r)])] = slots[int(c)][0]
    else:
        # 无 scipy 时的确定性退化：按槽位循环挑最近。
        remaining = set(rows)
        for j, (tid, _sidx, sx, sy) in enumerate(slots):
            cand = [uid for uid in remaining if _allowed(uid, tid, forbidden)]
            if not cand:
                warnings.append("禁止约束导致槽位无法分配")
                return None, warnings
            uid = min(cand, key=lambda u: (_pair_cost(usv_by_id[u], sx, sy,
                                                      obstacles, **dkw), u))
            assign[uid] = tid
            remaining.discard(uid)

    # 校验最低兵力
    for tid in target_ids:
        got = sum(1 for v in assign.values() if v == tid)
        if got < int(need):
            warnings.append("目标 %s 仅分到 %d 艘，低于最低 %d 艘"
                            % (tid, got, int(need)))
            return None, warnings
    return assign, warnings


def _solve_milp(usv_by_id, ids, ordered_targets, need, obstacles,
                fixed=None, forbidden=None, sequential=False, quotas=None,
                dynamics_kw=None):
    """0-1 MILP 编组。

    ``quotas`` 给出每个活跃目标的最终兵力；simultaneous 富余时按配额做等式
    约束（固定指派超额时放宽上界），sequential 下沿用原 ``need`` 语义。
    ``dynamics_kw`` 透传给 ``_pair_cost``，缺省（None）时保持纯几何代价。

    返回 ``(assign, warnings, impossible)``；``impossible=True`` 表示硬约束
    本身无解（调用方应记录 constraint_conflict 并降级）。
    """
    fixed = dict(fixed or {})
    forbidden = set(forbidden or set())
    quotas = {str(k): max(int(need), int(v)) for k, v in (quotas or {}).items()}
    dkw = dict(dynamics_kw or {})
    ids = [int(u) for u in ids]
    target_ids = [t["id"] for t in ordered_targets]
    warnings = []
    if not _HAS_MILP or _np is None:
        return None, ["scipy.optimize.milp 不可用，已降级为 hungarian"], False
    if not ids:
        return {}, warnings, False

    n = len(ids)
    m = len(ordered_targets)
    if m == 0:
        return {}, warnings, False
    nvar = n * m
    cost = _np.zeros(nvar, dtype=float)
    for i, uid in enumerate(ids):
        for j, target in enumerate(ordered_targets):
            cost[i * m + j] = _pair_cost(usv_by_id[uid], target["x"],
                                         target["y"], obstacles, **dkw)

    lb = _np.zeros(nvar, dtype=float)
    ub = _np.ones(nvar, dtype=float)
    for i, uid in enumerate(ids):
        for j, tid in enumerate(target_ids):
            idx = i * m + j
            if uid in fixed:
                if fixed[uid] == tid:
                    lb[idx] = ub[idx] = 1.0
                else:
                    ub[idx] = 0.0
            if not _allowed(uid, tid, forbidden):
                if uid in fixed and fixed[uid] == tid:
                    warnings.append("USV %d 对目标 %s 的固定指派与禁止约束冲突"
                                    % (uid, tid))
                    return None, warnings, True
                ub[idx] = 0.0

    a = _np.zeros((n + m, nvar), dtype=float)
    for i in range(n):
        a[i, i * m:(i + 1) * m] = 1.0
    for j in range(m):
        a[n + j, j::m] = 1.0

    row_lb = _np.ones(n + m, dtype=float)
    row_ub = _np.ones(n + m, dtype=float)
    fixed_count = {tid: 0 for tid in target_ids}
    for uid, tid in fixed.items():
        if uid in ids and tid in fixed_count:
            fixed_count[tid] += 1
    for j, tid in enumerate(target_ids):
        quota = int(quotas.get(tid, int(need)))
        if sequential:
            # sequential 下每个主目标恰好 need 艘；若固定指派超额，则允许放宽到固定数
            row_lb[n + j] = float(need)
            row_ub[n + j] = float(max(int(need), int(fixed_count[tid])))
        else:
            # simultaneous：按配额精确分兵（总和恰为 N），固定指派超额时放宽上界
            row_lb[n + j] = float(quota)
            row_ub[n + j] = float(max(quota, int(fixed_count[tid])))

    try:
        res = _milp(
            cost,
            integrality=_np.ones(nvar, dtype=float),
            bounds=_Bounds(lb, ub),
            constraints=_LinearConstraint(a, row_lb, row_ub),
            options={"time_limit": 5.0, "disp": False},
        )
    except Exception as exc:  # noqa: BLE001
        return None, ["MILP 求解异常，已降级为 hungarian：%s" % exc], False

    if not bool(getattr(res, "success", False)) or getattr(res, "x", None) is None:
        status = int(getattr(res, "status", -1))
        impossible = (status == 2)
        msg = "MILP 无可行解" if impossible else (
            "MILP 未成功（status=%s），已降级为 hungarian" % status)
        return None, [msg], bool(impossible)

    x = _np.asarray(res.x, dtype=float).reshape((n, m))
    assign = {}
    for i, uid in enumerate(ids):
        j = int(_np.argmax(x[i]))
        if x[i, j] < 0.5:
            return None, ["MILP 输出存在未分配 USV，已降级"], True
        tid = target_ids[j]
        if not _allowed(uid, tid, forbidden):
            return None, ["MILP 输出违反禁止约束，已降级"], True
        assign[uid] = tid

    for uid, tid in fixed.items():
        if uid in ids and assign.get(uid) != tid:
            return None, ["MILP 输出未满足固定指派，已降级"], True
    for tid in target_ids:
        if sum(1 for v in assign.values() if v == tid) < int(need):
            return None, ["MILP 输出未满足目标 %s 最低兵力" % tid], True
    return assign, warnings, False


# ----------------------------------------------------------------------
# 返回结构 / 主入口
# ----------------------------------------------------------------------
def _empty_result(method, mode, warnings, reason=None, queued=None):
    return {
        "feasible": mode != "insufficient",
        "method": str(method),
        "mode": str(mode),
        "reason": reason,
        "groups": [],
        "queued_targets": list(queued or []),
        "total_cost": 0.0,
        "path_crossings": 0,
        "constraint_conflict": False,
        "warnings": list(warnings or []),
        "ms": 0.0,
    }


def _target_centroid_distance(target, usvs):
    n = max(1, len(usvs))
    cx = sum(float(u.get("x", 0.0)) for u in usvs) / float(n)
    cy = sum(float(u.get("y", 0.0)) for u in usvs) / float(n)
    return math.hypot(float(target.get("x", 0.0)) - cx,
                      float(target.get("y", 0.0)) - cy)


def allocate_tasks(
    map_spec,
    method="milp",
    target_priority=None,
    fixed_assignments=None,
    forbidden_assignments=None,
    need_per_target=3,
    active_target_ids=None,
    dynamics_aware=False,
    v_max=3.0864,
    v_current=0.25,
    beta_current_deg=45.0,
):
    """多目标任务分配主入口。

    返回标准字典（见模块 docstring 与论文 2A 决策输出格式），包含编组、
    槽位角、总代价、航线交叉数、是否发生硬约束冲突、耗时等字段。

    ``dynamics_aware=True`` 时把代价切换为考虑海流投影与欠驱动转向的
    预计航行时间（见 ``_pair_cost``）；默认 ``False`` 与旧行为完全一致。
    """
    t0 = time.perf_counter()
    warnings = []
    dynamics_kw = {
        "dynamics_aware": bool(dynamics_aware),
        "v_max": float(v_max),
        "v_current": float(v_current),
        "beta_current_deg": float(beta_current_deg),
    }
    method = str(method or "milp").strip().lower()
    if method not in ("milp", "hungarian", "greedy"):
        raise ValueError("unknown allocation method: %r (可选 milp/hungarian/greedy)"
                         % (method,))
    need = max(1, int(need_per_target))

    spec = normalize_map_spec(map_spec)
    warnings.extend(spec.get("warnings") or [])
    usvs = list(spec["usvs"])
    targets = list(spec["targets"])
    obstacles = list(spec["obstacles"])
    usv_by_id = {int(u["id"]): u for u in usvs}
    target_by_id = {str(t["id"]): t for t in targets}

    # ---- 1) 目标过滤 + 优先级排序 ----
    priority_ids = []
    for tid in (target_priority or []):
        s = str(tid)
        if s in target_by_id and s not in priority_ids:
            priority_ids.append(s)
    rest = [t for t in targets if t["id"] not in priority_ids]
    rest.sort(key=lambda t: (_target_centroid_distance(t, usvs), str(t["id"])))
    ordered_all = [target_by_id[t] for t in priority_ids] + rest

    if active_target_ids is not None:
        allow = set(str(t) for t in active_target_ids)
        ordered_all = [t for t in ordered_all if t["id"] in allow]

    if not ordered_all:
        out = _empty_result(method, "simultaneous", warnings)
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out

    n_usv = len(usvs)
    m_target = len(ordered_all)
    ordered_ids = [t["id"] for t in ordered_all]

    # ---- 2) 兵力检查 ----
    if n_usv < need:
        reason = ("兵力不足（仅 %d 艘 USV，低于单目标合围最低 %d 艘要求）"
                  % (n_usv, need))
        out = _empty_result(method, "insufficient", warnings,
                            reason=reason, queued=ordered_ids)
        out["ms"] = round((time.perf_counter() - t0) * 1000.0, 3)
        return out

    # ---- 3) 模式判定 ----
    if n_usv >= need * m_target:
        mode = "simultaneous"
        active_targets = list(ordered_all)
        queued_targets = []
        k_active = m_target
    else:
        mode = "sequential"
        k_active = max(1, min(m_target, n_usv // need))
        active_targets = list(ordered_all[:k_active])
        queued_targets = list(ordered_all[k_active:])
    extra = n_usv - k_active * need

    # ---- 3b) 兵力配额：simultaneous 富余时按优先级轮询分完全部 USV ----
    # 例如 4 艇 1 目标 -> {T1: 4}；7 艇 2 目标 -> {T1: 4, T2: 3}。
    # sequential 保持原语义：每个活跃目标 need 艘，extra 留给牵制 / 监视艇。
    quotas = {t["id"]: int(need) for t in active_targets}
    if mode == "simultaneous" and extra > 0 and active_targets:
        n_active = len(active_targets)
        for k in range(int(extra)):
            quotas[active_targets[k % n_active]["id"]] += 1

    active_id_set = set(t["id"] for t in active_targets)
    queued_id_set = set(t["id"] for t in queued_targets)

    # ---- 4) 硬指派 / 禁止约束整理 ----
    fixed_all = {}
    forbidden = set()
    constraint_conflict = False

    for item in (forbidden_assignments or []):
        try:
            uid = int(item[0])
            tid = str(item[1])
        except (TypeError, ValueError, IndexError):
            warnings.append("忽略非法的禁止指派：%r" % (item,))
            continue
        if uid not in usv_by_id or tid not in target_by_id:
            warnings.append("禁止指派引用了不存在的 USV/目标：%r" % (item,))
            continue
        forbidden.add((uid, tid))

    for item in (fixed_assignments or []):
        try:
            uid = int(item[0])
            tid = str(item[1])
        except (TypeError, ValueError, IndexError):
            warnings.append("忽略非法的固定指派：%r" % (item,))
            continue
        if uid not in usv_by_id or tid not in target_by_id:
            warnings.append("固定指派引用了不存在的 USV/目标：%r" % (item,))
            continue
        if (uid, tid) in forbidden:
            constraint_conflict = True
            warnings.append("USV %d -> %s 同时被固定与禁止" % (uid, tid))
            continue
        if uid in fixed_all and fixed_all[uid] != tid:
            constraint_conflict = True
            warnings.append("USV %d 被固定到多个目标，保留首次指派" % uid)
            continue
        fixed_all[uid] = tid

    fixed = {}
    fixed_shadow = {}
    for uid, tid in fixed_all.items():
        if tid in active_id_set:
            fixed[uid] = tid
        elif mode == "sequential" and tid in queued_id_set:
            fixed_shadow[uid] = tid
        else:
            warnings.append("USV %d 的固定目标 %s 不在本阶段活跃目标内，已忽略"
                            % (uid, tid))

    # ---- 5) sequential：预留牵制 / 监视艇 ----
    shadow_ids = []
    if mode == "sequential" and queued_targets:
        q0 = queued_targets[0]
        forced = [uid for uid, tid in fixed_shadow.items() if tid == q0["id"]]
        if len(forced) > extra:
            constraint_conflict = True
            warnings.append("固定到后续目标的 USV 数超过牵制艇配额，已截断")
            forced = forced[:max(0, extra)]
        if extra > 0:
            candidates = [uid for uid in sorted(usv_by_id)
                          if uid not in forced and uid not in fixed
                          and (int(uid), str(q0["id"])) not in forbidden]
            candidates.sort(key=lambda uid: (_pair_cost(
                usv_by_id[uid], q0["x"], q0["y"], obstacles,
                **dynamics_kw), uid))
            need_extra = max(0, extra - len(forced))
            shadow_ids = list(forced) + candidates[:need_extra]
        elif fixed_shadow:
            constraint_conflict = True
            warnings.append("无牵制艇配额，固定到后续目标的指派被忽略")
        # 去重并保证恰好 extra 艘
        seen = set()
        shadow_ids = [u for u in shadow_ids if not (u in seen or seen.add(u))]
        if len(shadow_ids) < extra:
            for uid in sorted(usv_by_id):
                if (uid not in shadow_ids and uid not in fixed
                        and (int(uid), str(q0["id"])) not in forbidden):
                    shadow_ids.append(uid)
                if len(shadow_ids) >= extra:
                    break
        if len(shadow_ids) < extra:
            constraint_conflict = True
            warnings.append("禁止约束导致牵制艇不足，已放宽禁止约束")
            for uid in sorted(usv_by_id):
                if uid not in shadow_ids:
                    shadow_ids.append(uid)
                if len(shadow_ids) >= extra:
                    break
        shadow_ids = shadow_ids[:max(0, extra)]
    else:
        if fixed_shadow:
            warnings.append("当前模式没有 queued 目标，牵制指派已忽略")

    main_ids = [uid for uid in sorted(usv_by_id) if uid not in set(shadow_ids)]
    if mode == "sequential" and len(main_ids) != k_active * need:
        # 仅在 sequential 模式下严格按阶段兵力切分；simultaneous 模式全员参战。
        warnings.append("主攻艇数量与阶段兵力不一致，已自动校正")
        need_main = k_active * need
        if len(main_ids) > need_main:
            shadow_ids.extend(main_ids[need_main:])
            main_ids = main_ids[:need_main]

    # ---- 6) 求解 active_targets ----
    assign = None
    effective_method = method
    solver_warnings = []
    impossible = False

    if method == "greedy":
        assign, solver_warnings = _solve_greedy(
            usv_by_id, main_ids, active_targets, need, obstacles,
            fixed=fixed, forbidden=forbidden, quotas=quotas,
            dynamics_kw=dynamics_kw)
    elif method == "hungarian":
        assign, solver_warnings = _solve_hungarian(
            usv_by_id, main_ids, active_targets, need, obstacles,
            fixed=fixed, forbidden=forbidden, quotas=quotas,
            dynamics_kw=dynamics_kw)
        if assign is None:
            if fixed or forbidden:
                constraint_conflict = True
            warnings.extend(solver_warnings)
            warnings.append("hungarian 无法满足硬约束，已放宽禁止约束重解")
            assign, g_warnings = _solve_greedy(
                usv_by_id, main_ids, active_targets, need, obstacles,
                fixed=fixed, forbidden=set(), quotas=quotas,
                dynamics_kw=dynamics_kw)
            solver_warnings = list(g_warnings)
            effective_method = "greedy"
    else:  # milp
        assign, solver_warnings, impossible = _solve_milp(
            usv_by_id, main_ids, active_targets, need, obstacles,
            fixed=fixed, forbidden=forbidden,
            sequential=(mode == "sequential"), quotas=quotas,
            dynamics_kw=dynamics_kw)
        if assign is None:
            if impossible:
                constraint_conflict = True
            warnings.extend(solver_warnings)
            warnings.append("MILP 硬约束无解/不可用，已自动降级为 hungarian")
            assign, h_warnings = _solve_hungarian(
                usv_by_id, main_ids, active_targets, need, obstacles,
                fixed=fixed, forbidden=forbidden, quotas=quotas,
                dynamics_kw=dynamics_kw)
            solver_warnings = list(h_warnings)
            effective_method = "hungarian"
            if assign is None:
                constraint_conflict = True
                warnings.append("hungarian 仍无法满足硬约束，已放宽禁止约束重解")
                assign, g_warnings = _solve_greedy(
                    usv_by_id, main_ids, active_targets, need, obstacles,
                    fixed=fixed, forbidden=set(), quotas=quotas,
                    dynamics_kw=dynamics_kw)
                solver_warnings = list(g_warnings)
                effective_method = "greedy"
    warnings.extend(solver_warnings)

    if assign is None:
        constraint_conflict = True
        warnings.append("所有求解器均失败，使用确定性轮询兜底")
        assign = {}
        for i, uid in enumerate(main_ids):
            assign[uid] = active_targets[i % len(active_targets)]["id"]
        effective_method = "greedy"

    # 补全漏掉的 USV（固定约束异常时可能发生）
    for i, uid in enumerate(main_ids):
        if uid not in assign or assign[uid] not in active_id_set:
            assign[uid] = active_targets[i % len(active_targets)]["id"]
            warnings.append("USV %d 未获得有效编组，已兜底分配" % uid)

    # ---- 7) 槽位对齐 + 总代价 + 交叉统计 ----
    rank_map = {t["id"]: i + 1 for i, t in enumerate(ordered_all)}
    groups = []
    segments = []
    total_cost = 0.0
    gid = 1

    for target in active_targets:
        tid = target["id"]
        ids = sorted(uid for uid in main_ids if assign.get(uid) == tid)
        if not ids:
            warnings.append("活跃目标 %s 未分到 USV" % tid)
            continue
        slots, sub_cost = _slot_assignment(
            usv_by_id, ids, target, obstacles, r_slot=9.0,
            **dynamics_kw)
        slot_angles = {int(uid): float(rec["angle"])
                       for uid, rec in slots.items()}
        groups.append({
            "group_id": "G%d" % gid,
            "target_id": str(tid),
            "usv_ids": [int(u) for u in ids],
            "slot_angles": slot_angles,
            "role": "encircle",
            "priority_rank": int(rank_map.get(tid, 0)),
        })
        gid += 1
        total_cost += float(sub_cost)
        for uid, rec in slots.items():
            ux, uy = _usv_xy(usv_by_id[uid])
            segments.append(((ux, uy), rec["point"]))

    if mode == "sequential" and queued_targets and shadow_ids:
        q0 = queued_targets[0]
        ids = sorted(int(u) for u in shadow_ids)
        slots, sub_cost = _slot_assignment(
            usv_by_id, ids, q0, obstacles, r_slot=16.5,
            **dynamics_kw)
        slot_angles = {int(uid): float(rec["angle"])
                       for uid, rec in slots.items()}
        groups.append({
            "group_id": "G%d" % gid,
            "target_id": str(q0["id"]),
            "usv_ids": ids,
            "slot_angles": slot_angles,
            "role": "shadow",
            "priority_rank": int(rank_map.get(q0["id"], 0)),
        })
        total_cost += float(sub_cost)
        for uid, rec in slots.items():
            ux, uy = _usv_xy(usv_by_id[uid])
            segments.append(((ux, uy), rec["point"]))

    path_crossings = _count_path_crossings(segments)
    out = {
        "feasible": True,
        "method": effective_method,
        "requested_method": method,
        "mode": mode,
        "groups": groups,
        "queued_targets": [t["id"] for t in queued_targets],
        "active_target_ids": [t["id"] for t in active_targets],
        "total_cost": float(round(total_cost, 6)),
        "path_crossings": int(path_crossings),
        "constraint_conflict": bool(constraint_conflict),
        "warnings": warnings,
        "need_per_target": int(need),
        "ms": round((time.perf_counter() - t0) * 1000.0, 3),
    }
    return out


# ----------------------------------------------------------------------
# 三种分配器对比（UI / 论文消融）
# ----------------------------------------------------------------------
def compare_allocators(
    map_spec,
    target_priority=None,
    fixed_assignments=None,
    forbidden_assignments=None,
    need_per_target=3,
    active_target_ids=None,
    dynamics_aware=False,
    v_max=3.0864,
    v_current=0.25,
    beta_current_deg=45.0,
):
    """一次性运行 greedy / hungarian / milp 并返回对比表。"""
    rows = []
    for name in ("greedy", "hungarian", "milp"):
        t0 = time.perf_counter()
        try:
            res = allocate_tasks(
                map_spec, method=name,
                target_priority=target_priority,
                fixed_assignments=fixed_assignments,
                forbidden_assignments=forbidden_assignments,
                need_per_target=need_per_target,
                active_target_ids=active_target_ids,
                dynamics_aware=dynamics_aware,
                v_max=v_max,
                v_current=v_current,
                beta_current_deg=beta_current_deg,
            )
            rows.append({
                "method": name,
                "resolved_method": res.get("method"),
                "feasible": bool(res.get("feasible")),
                "mode": res.get("mode"),
                "total_cost": float(res.get("total_cost", 0.0)),
                "path_crossings": int(res.get("path_crossings", 0)),
                "ms": float(res.get("ms", (time.perf_counter() - t0) * 1000.0)),
                "constraint_conflict": bool(res.get("constraint_conflict")),
                "n_groups": len(res.get("groups") or []),
                "groups": copy.deepcopy(res.get("groups") or []),
                "warnings": list(res.get("warnings") or []),
            })
        except Exception as exc:  # noqa: BLE001
            rows.append({
                "method": name,
                "resolved_method": None,
                "feasible": False,
                "mode": "error",
                "total_cost": 1.0e12,
                "path_crossings": 0,
                "ms": round((time.perf_counter() - t0) * 1000.0, 3),
                "constraint_conflict": False,
                "n_groups": 0,
                "groups": [],
                "warnings": ["分配器异常：%s" % exc],
            })

    feasible = [r for r in rows if r.get("feasible")]
    best = None
    if feasible:
        best = min(feasible, key=lambda r: (r["total_cost"],
                                            r["path_crossings"], r["ms"]))
    return {
        "rows": rows,
        "table": rows,
        "best_method": (best.get("method") if best is not None else None),
        "n_usvs": len((normalize_map_spec(map_spec).get("usvs") or [])),
        "n_targets": len((normalize_map_spec(map_spec).get("targets") or [])),
        "need_per_target": int(max(1, int(need_per_target))),
    }


__all__ = [
    "allocate_tasks",
    "compare_allocators",
    "_pair_cost",
    "_segment_blocked_penalty",
    "_target_slots",
]
