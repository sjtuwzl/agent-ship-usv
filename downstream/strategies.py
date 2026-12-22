# -*- coding: utf-8 -*-
"""四类机制差异显著的多 USV 围捕策略库（解决 F4 平坦地形 + 满足任务书 APF 基线）。

策略清单：
1. APF         : 人工势场围捕（目标/包围环引力 + 艇间斥力 + 切向环绕势）
2. SectorLock  : 固定扇区分配（原 attribution/policy.py 的兼容实现）
3. Intercept   : 速度前馈预判拦截（估计目标速度矢量提前量截击，高速目标快、省航程，强噪声下易过冲）
4. WideSpread  : 宽阵面先展后收（先大半径占角铺开再同步收紧，牺牲时间换高间距与低 sector_gap）

统一接口：
- STRATEGIES: dict[str, StrategySpec]
- 每个策略提供:
    name: str
    params: dict[str, tuple[float, float]]  # 参数名 -> (lo, hi)
    default() -> dict[str, float]
    clip(p) -> dict[str, float]
    act(view, p, state) -> (actions, goals)
      其中 view = {"target": {"x": float, "y": float, "t": float},
                   "usvs": [{"id": int, "x": float, "y": float}, ...]}
      actions = {uid: (speed_ratio, heading_deg)}
      goals   = {uid: (gx, gy)}   # 供安全层与闭环 LOS 制导使用
"""
import math

STRATEGY_NAMES = ("apf", "sector_lock", "intercept", "wide_spread")

_EPS = 1e-9


# ----------------------------------------------------------------------
# 通用小工具
# ----------------------------------------------------------------------
def _safe_state(state):
    """state 可能是 None / 非 dict；策略必须能在无持久状态时安全退化。"""
    return state if isinstance(state, dict) else {}


def _sorted_usvs(view):
    usvs = list(view.get("usvs") or [])
    return sorted(usvs, key=lambda z: int(z.get("id", 0)))


def _mean_bearing(usvs, tx, ty):
    n = max(1, len(usvs))
    s = 0.0
    for u in usvs:
        s += math.atan2(float(u["y"]) - ty, float(u["x"]) - tx)
    return s / float(n)


def _base_angle(view, state, usvs, tx, ty):
    """稳定的扇区轮盘基准角 b0：只在策略第一次被调用时定死。"""
    st = _safe_state(state)
    if "b0" not in st:
        st["b0"] = _mean_bearing(usvs, tx, ty)
    return float(st["b0"])


def _unit(dx, dy):
    d = math.hypot(dx, dy)
    if d < _EPS:
        return 0.0, 0.0, 0.0
    return dx / d, dy / d, d


def _heading_deg(dx, dy):
    return math.degrees(math.atan2(dy, dx)) % 360.0


def _clamp01(x):
    return 0.0 if x < 0.0 else (1.0 if x > 1.0 else float(x))


def _clamp(x, lo, hi):
    return lo if x < lo else (hi if x > hi else float(x))


# ----------------------------------------------------------------------
# 1) 固定扇区分配（兼容 attribution/policy.py）
# ----------------------------------------------------------------------
def _sector_lock_default():
    return {"goal_r": 7.0, "mix": 1.0, "phase": 0.0,
            "speed_far": 0.85, "speed_min": 0.35, "damp_r": 15.0}


def _sector_lock_act(view, p, state=None):
    tg = view["target"]
    tx, ty = float(tg["x"]), float(tg["y"])
    usvs = _sorted_usvs(view)
    n = len(usvs)
    if n == 0:
        return {}, {}

    b0 = _base_angle(view, state, usvs, tx, ty)
    acts, goals = {}, {}
    for i, u in enumerate(usvs):
        uid = int(u["id"])
        ux, uy = float(u["x"]), float(u["y"])
        th = b0 + (2.0 * math.pi * i / n) * p["mix"] + math.radians(p["phase"])
        gx = tx + p["goal_r"] * math.cos(th)
        gy = ty + p["goal_r"] * math.sin(th)
        goals[uid] = (float(gx), float(gy))

        hd = _heading_deg(gx - ux, gy - uy)
        d = math.hypot(tx - ux, ty - uy)
        if d > p["damp_r"]:
            sr = p["speed_far"]
        else:
            sr = max(p["speed_min"], p["speed_far"] * d / max(p["damp_r"], 1e-6))
        acts[uid] = (_clamp01(sr), float(hd))
    return acts, goals


# ----------------------------------------------------------------------
# 2) 人工势场围捕（APF）
# ----------------------------------------------------------------------
def _apf_default():
    return {"r_ring": 9.0, "k_att": 1.6, "k_rep": 1.8,
            "d_rep": 10.0, "k_tan": 0.8, "speed_gain": 0.85}


def _apf_act(view, p, state=None):
    """目标/包围环引力 + 艇间斥力 + 切向环绕势。

    力场在“环绕环径向误差”和“距理想扇区角的切向误差”上分别构造：
      - 径向：d > r_ring 时朝目标收，d < r_ring 时向外撑；
      - 切向：朝本艇的稳定扇区角旋转，k_tan 越大铺开越快；
      - 斥力：相邻艇进入 d_rep 后相互推开，避免聚成一坨。
    输出 goals 是目标周围半径 r_ring 的环上点，供安全层驻留与闭环 LOS 使用。
    """
    tg = view["target"]
    tx, ty = float(tg["x"]), float(tg["y"])
    usvs = _sorted_usvs(view)
    n = len(usvs)
    if n == 0:
        return {}, {}

    b0 = _base_angle(view, state, usvs, tx, ty)
    r_ring = max(0.5, float(p["r_ring"]))
    k_att = max(0.0, float(p["k_att"]))
    k_rep = max(0.0, float(p["k_rep"]))
    d_rep = max(0.1, float(p["d_rep"]))
    k_tan = max(0.0, float(p["k_tan"]))
    speed_gain = max(0.0, float(p["speed_gain"]))

    acts, goals = {}, {}
    for i, u in enumerate(usvs):
        uid = int(u["id"])
        ux, uy = float(u["x"]), float(u["y"])
        # 稳定扇区：按 uid 顺序均分，避免切向力把三艇都推向同一侧
        slot = b0 + 2.0 * math.pi * i / n
        gx = tx + r_ring * math.cos(slot)
        gy = ty + r_ring * math.sin(slot)
        goals[uid] = (float(gx), float(gy))

        bx, by = ux - tx, uy - ty
        rx, ry, d_tg = _unit(bx, by)
        if d_tg < _EPS:
            rx, ry = 1.0, 0.0

        # --- 径向环引力：距离环越远，向环收/撑的力越大（饱和到 1） ---
        radial_err = (d_tg - r_ring) / max(r_ring, 1.0)
        radial_err = _clamp(radial_err, -1.0, 1.0)
        fx = -k_att * radial_err * rx
        fy = -k_att * radial_err * ry

        # --- 切向环绕：朝本艇的稳定扇区角旋转 ---
        ang = math.atan2(by, bx)
        tang_err = (slot - ang + math.pi) % (2.0 * math.pi) - math.pi
        tang = k_tan * _clamp(tang_err / math.pi * 2.0, -1.0, 1.0)
        fx += tang * (-ry)
        fy += tang * rx

        # --- 艇间斥力 ---
        for v in usvs:
            if int(v["id"]) == uid:
                continue
            dx = ux - float(v["x"])
            dy = uy - float(v["y"])
            nx, ny, d = _unit(dx, dy)
            if d < _EPS or d >= d_rep:
                continue
            w = (1.0 - d / d_rep) ** 2
            fx += k_rep * w * nx
            fy += k_rep * w * ny

        if abs(fx) + abs(fy) < 1e-12:
            hx, hy = gx - ux, gy - uy
        else:
            hx, hy = fx, fy
        hd = _heading_deg(hx, hy)

        # 远距离全速接近，进入包围环附近平滑减速；speed_gain 控制整体速度水平
        sr = speed_gain * (0.35 + 0.65 * min(1.0, d_tg / max(2.0 * r_ring, 1.0)))
        if d_tg < 1.25 * r_ring:
            sr = min(sr, speed_gain * 0.65)
        acts[uid] = (_clamp01(sr), float(hd))
    return acts, goals


# ----------------------------------------------------------------------
# 3) 速度前馈预判拦截（Intercept）
# ----------------------------------------------------------------------
def _intercept_default():
    return {"lead_s": 3.0, "goal_r": 7.0, "phase": 0.0,
            "speed_far": 0.90, "damp_r": 14.0}


def _intercept_act(view, p, state=None):
    """用目标位置差分估计速度，预测 lead_s 秒后的位置再合围。"""
    tg = view["target"]
    tx, ty = float(tg["x"]), float(tg["y"])
    t = float(tg.get("t", 0.0))
    usvs = _sorted_usvs(view)
    n = len(usvs)
    if n == 0:
        return {}, {}

    st = _safe_state(state)
    vx = float(st.get("vx", 0.0))
    vy = float(st.get("vy", 0.0))
    last_tx = st.get("_last_tx", None)
    last_ty = st.get("_last_ty", None)
    last_t = st.get("_last_t", None)

    if last_tx is not None and last_ty is not None and last_t is not None:
        dt = t - float(last_t)
        if 1e-6 < dt < 10.0:
            raw_vx = (tx - float(last_tx)) / dt
            raw_vy = (ty - float(last_ty)) / dt
            # 限幅滤波：B3 感知噪声下位置差分可能爆炸
            raw_vx = _clamp(raw_vx, -6.0, 6.0)
            raw_vy = _clamp(raw_vy, -6.0, 6.0)
            vx = 0.55 * vx + 0.45 * raw_vx
            vy = 0.55 * vy + 0.45 * raw_vy
            sp = math.hypot(vx, vy)
            if sp > 4.0:
                vx *= 4.0 / sp
                vy *= 4.0 / sp
    st["vx"], st["vy"] = float(vx), float(vy)
    st["_last_tx"], st["_last_ty"], st["_last_t"] = tx, ty, t

    b0 = _base_angle(view, st, usvs, tx, ty)
    lead_s = max(0.0, float(p["lead_s"]))
    px = tx + vx * lead_s
    py = ty + vy * lead_s

    acts, goals = {}, {}
    for i, u in enumerate(usvs):
        uid = int(u["id"])
        ux, uy = float(u["x"]), float(u["y"])
        th = b0 + 2.0 * math.pi * i / n + math.radians(p["phase"])
        gx = px + float(p["goal_r"]) * math.cos(th)
        gy = py + float(p["goal_r"]) * math.sin(th)
        goals[uid] = (float(gx), float(gy))

        hd = _heading_deg(gx - ux, gy - uy)
        d_pred = math.hypot(px - ux, py - uy)
        if d_pred > p["damp_r"]:
            sr = p["speed_far"]
        else:
            sr = max(0.25, p["speed_far"] * d_pred / max(p["damp_r"], 1e-6))
        # 目标速度前馈：目标越快，追得越坚决；speed_far 是远距基线
        sr = max(sr, min(1.0, math.hypot(vx, vy) / 4.0 + 0.30))
        acts[uid] = (_clamp01(sr), float(hd))
    return acts, goals


# ----------------------------------------------------------------------
# 4) 宽阵面先展后收（WideSpread）
# ----------------------------------------------------------------------
def _wide_spread_default():
    return {"r_wide": 20.0, "r_tight": 7.0, "align_tol": 35.0,
            "speed_cruise": 0.90, "speed_hold": 0.35}


def _wide_spread_act(view, p, state=None):
    """先大半径占角铺开，角度对齐后再同步收紧。"""
    tg = view["target"]
    tx, ty = float(tg["x"]), float(tg["y"])
    usvs = _sorted_usvs(view)
    n = len(usvs)
    if n == 0:
        return {}, {}

    b0 = _base_angle(view, state, usvs, tx, ty)
    r_wide = max(0.5, float(p["r_wide"]))
    r_tight = max(0.5, float(p["r_tight"]))
    tol = math.radians(max(1.0, min(90.0, float(p["align_tol"]))))
    speed_cruise = float(p["speed_cruise"])
    speed_hold = float(p["speed_hold"])

    acts, goals = {}, {}
    for i, u in enumerate(usvs):
        uid = int(u["id"])
        ux, uy = float(u["x"]), float(u["y"])
        slot = b0 + 2.0 * math.pi * i / n
        ang = math.atan2(uy - ty, ux - tx)
        err = abs((ang - slot + math.pi) % (2.0 * math.pi) - math.pi)
        d_tg = math.hypot(ux - tx, uy - ty)

        aligned = err <= tol
        rg = r_tight if aligned else r_wide
        gx = tx + rg * math.cos(slot)
        gy = ty + rg * math.sin(slot)
        goals[uid] = (float(gx), float(gy))
        hd = _heading_deg(gx - ux, gy - uy)

        # 未对齐：巡航速度去外圈占位；已对齐且已进入外圈：低速收紧
        if aligned and d_tg <= r_wide * 1.15:
            sr = speed_hold
        else:
            sr = speed_cruise
        acts[uid] = (_clamp01(sr), float(hd))
    return acts, goals


# ----------------------------------------------------------------------
# 5) 实验性 Fossen LOS 围捕双胞胎（Item #2B 参数语义控制变量实验）
# ----------------------------------------------------------------------
def _los_encircle_core(view, encircle_radius_m, lookahead_dist_m,
                       cruise_speed_mps, safe_clearance_m, repulsion_gain,
                       state=None):
    """共享物理核：稳定扇区轮盘 + Fossen LOS 切向平滑引导 + 艇间斥力。

    ``los_encircle``（标准 SI 物理参数名）与 ``los_encircle_opaque``（黑盒
    参数名 p1..p5）逐维同构，都只通过本函数执行完全相同的一组浮点运算，
    因此同一组物理参数下两者的动作、目标点与仿真轨迹逐位一致。
    """
    tg = view["target"]
    tx, ty = float(tg["x"]), float(tg["y"])
    t = float(tg.get("t", 0.0))
    usvs = _sorted_usvs(view)
    n = len(usvs)
    if n == 0:
        return {}, {}

    # ---- 目标速度估计：参考 _intercept_act 的限幅指数平滑差分 ----
    st = _safe_state(state)
    vx = float(st.get("vx", 0.0))
    vy = float(st.get("vy", 0.0))
    last_tx = st.get("_last_tx", None)
    last_ty = st.get("_last_ty", None)
    last_t = st.get("_last_t", None)
    if last_tx is not None and last_ty is not None and last_t is not None:
        dt = t - float(last_t)
        if 1e-6 < dt < 10.0:
            raw_vx = (tx - float(last_tx)) / dt
            raw_vy = (ty - float(last_ty)) / dt
            # 限幅滤波：感知噪声下位置差分可能爆炸
            raw_vx = _clamp(raw_vx, -6.0, 6.0)
            raw_vy = _clamp(raw_vy, -6.0, 6.0)
            vx = 0.55 * vx + 0.45 * raw_vx
            vy = 0.55 * vy + 0.45 * raw_vy
            sp = math.hypot(vx, vy)
            if sp > 4.0:
                vx *= 4.0 / sp
                vy *= 4.0 / sp
    st["vx"], st["vy"] = float(vx), float(vy)
    st["_last_tx"], st["_last_ty"], st["_last_t"] = tx, ty, t

    b0 = _base_angle(view, st, usvs, tx, ty)
    radius = float(encircle_radius_m)
    lookahead = float(lookahead_dist_m)
    cruise = float(cruise_speed_mps)
    safe_clear = float(safe_clearance_m)
    k_rep = float(repulsion_gain)

    # ---- 2.5 s 目标速度前馈拦截中心 ----
    px = tx + 2.5 * vx
    py = ty + 2.5 * vy

    acts, goals = {}, {}
    for i, u in enumerate(usvs):
        uid = int(u["id"])
        ux, uy = float(u["x"]), float(u["y"])
        slot = b0 + 2.0 * math.pi * i / n
        gx = px + radius * math.cos(slot)
        gy = py + radius * math.sin(slot)
        goals[uid] = (float(gx), float(gy))

        # ---- 指向槽位的向量与距离 ----
        dx_g = gx - ux
        dy_g = gy - uy
        d_slot = math.hypot(dx_g, dy_g)

        # ---- Fossen LOS 平滑引导：靠近目标且存在明显角差时叠加切向绕行 ----
        bx, by = ux - px, uy - py
        rx, ry, d_tg = _unit(bx, by)
        if d_tg < _EPS:
            rx, ry = 1.0, 0.0
        ang = math.atan2(by, bx)
        ang_err = (slot - ang + math.pi) % (2.0 * math.pi) - math.pi

        hx, hy, _ = _unit(dx_g, dy_g)
        if d_tg < radius * 1.4 and abs(ang_err) > 0.35:
            tang_w = (min(1.0, abs(ang_err))
                      * (lookahead / (lookahead + d_slot)))
            tang_sign = 1.0 if ang_err >= 0.0 else -1.0
            # 以预测拦截中心 (px, py) 为中心的逆时针切向为 (-ry, rx)
            hx += tang_w * tang_sign * (-ry)
            hy += tang_w * tang_sign * rx

        # ---- 艇间安全避碰斥力（安全净距内二次衰减推开） ----
        for v in usvs:
            if int(v.get("id", 0)) == uid:
                continue
            ovx, ovy = float(v["x"]), float(v["y"])
            d_uv = math.hypot(ux - ovx, uy - ovy)
            if d_uv <= _EPS or d_uv >= safe_clear:
                continue
            w = k_rep * ((1.0 - d_uv / safe_clear) ** 2)
            hx += w * (ux - ovx) / d_uv
            hy += w * (uy - ovy) / d_uv

        hd = _heading_deg(hx, hy)

        # ---- 速度曲线：对齐 Otter 最大航速 3.0864 m/s，近槽位平滑减速 ----
        # 移动目标跟踪下限：保证不低于目标速度，但不超过 cruise_speed_mps 上限
        v_base = _clamp01(cruise / 3.0864)
        ramp = min(1.0, max(0.30, d_slot / max(lookahead, 1.0)))
        v_track = min(v_base, (math.hypot(vx, vy) + 0.4) / 3.0864)
        sr = _clamp01(max(v_base * ramp, v_track))
        acts[uid] = (float(sr), float(hd))
    return acts, goals


def _los_encircle_default():
    return {"encircle_radius_m": 8.0, "lookahead_dist_m": 10.0,
            "cruise_speed_mps": 2.4, "safe_clearance_m": 7.5,
            "repulsion_gain": 1.4}


def _los_encircle_act(view, p, state=None):
    return _los_encircle_core(
        view,
        p["encircle_radius_m"],
        p["lookahead_dist_m"],
        p["cruise_speed_mps"],
        p["safe_clearance_m"],
        p["repulsion_gain"],
        state=state,
    )


def _los_encircle_opaque_default():
    return {"p1": 8.0, "p2": 10.0, "p3": 2.4, "p4": 7.5, "p5": 1.4}


def _los_encircle_opaque_act(view, p, state=None):
    return _los_encircle_core(
        view,
        p["p1"],
        p["p2"],
        p["p3"],
        p["p4"],
        p["p5"],
        state=state,
    )


# ----------------------------------------------------------------------
# 注册表
# ----------------------------------------------------------------------
class StrategySpec(object):
    """统一策略族封装。"""

    def __init__(self, name, params_bounds, default_fn, act_fn, desc=""):
        self.name = name
        self.params = dict(params_bounds)
        self.names = list(self.params.keys())
        self.dim = len(self.names)
        self.bounds = [self.params[n] for n in self.names]
        self._default_fn = default_fn
        self._act_fn = act_fn
        self.desc = desc

    def default(self):
        return dict(self._default_fn())

    def clip(self, p):
        """缺失/非法参数用默认值补齐，并逐维裁剪到合法范围。"""
        base = self._default_fn()
        out = {}
        p = p if isinstance(p, dict) else {}
        for n in self.names:
            lo, hi = self.params[n]
            try:
                v = float(p[n]) if n in p else float(base[n])
            except (TypeError, ValueError):
                v = float(base[n])
            if not math.isfinite(v):
                v = float(base[n])
            out[n] = min(max(v, lo), hi)
        return out

    def act(self, view, p, state=None):
        return self._act_fn(view, self.clip(p), state)


STRATEGIES = {
    "sector_lock": StrategySpec(
        "sector_lock",
        {"goal_r": (3.0, 15.0), "mix": (0.0, 1.5), "phase": (0.0, 120.0),
         "speed_far": (0.5, 1.0), "speed_min": (0.2, 0.8), "damp_r": (5.0, 30.0)},
        _sector_lock_default, _sector_lock_act,
        desc="固定扇区分配：稳定轮盘 + 远近两档速度"),
    "apf": StrategySpec(
        "apf",
        {"r_ring": (4.0, 14.0), "k_att": (0.5, 3.0), "k_rep": (0.5, 4.0),
         "d_rep": (5.0, 20.0), "k_tan": (0.0, 2.0), "speed_gain": (0.4, 1.0)},
        _apf_default, _apf_act,
        desc="人工势场：包围环引力 + 艇间斥力 + 切向环绕势"),
    "intercept": StrategySpec(
        "intercept",
        {"lead_s": (0.0, 8.0), "goal_r": (3.0, 14.0), "phase": (0.0, 120.0),
         "speed_far": (0.6, 1.0), "damp_r": (4.0, 25.0)},
        _intercept_default, _intercept_act,
        desc="速度前馈预判拦截：目标速度差分 + lead_s 提前量"),
    "wide_spread": StrategySpec(
        "wide_spread",
        {"r_wide": (12.0, 28.0), "r_tight": (4.0, 12.0),
         "align_tol": (15.0, 60.0), "speed_cruise": (0.4, 1.0),
         "speed_hold": (0.2, 0.7)},
        _wide_spread_default, _wide_spread_act,
        desc="宽阵面先展后收：大半径占角，对齐后低速收紧"),
}


# Item #2B 控制变量实验专用：物理完全同构的标准 SI 参数 / 私有黑盒参数双胞胎。
# 独立于 STRATEGIES 注册，STRATEGY_NAMES / list_strategies() 保持原始四策略不变。
EXPERIMENTAL_STRATEGIES = {
    "los_encircle": StrategySpec(
        "los_encircle",
        {"encircle_radius_m": (4.0, 14.0),
         "lookahead_dist_m": (4.0, 20.0),
         "cruise_speed_mps": (1.2, 3.0),
         "safe_clearance_m": (3.5, 14.0),
         "repulsion_gain": (0.3, 3.0)},
        _los_encircle_default, _los_encircle_act,
        desc="Fossen LOS 平滑引导围捕：稳定扇区 + 切向绕行 + 艇间斥力"),
    "los_encircle_opaque": StrategySpec(
        "los_encircle_opaque",
        {"p1": (4.0, 14.0),
         "p2": (4.0, 20.0),
         "p3": (1.2, 3.0),
         "p4": (3.5, 14.0),
         "p5": (0.3, 3.0)},
        _los_encircle_opaque_default, _los_encircle_opaque_act,
        desc="与 los_encircle 物理同构的私有黑盒参数名对照策略"),
}


def get_strategy(name):
    """按名称获取策略族对象（正式四策略优先，未命中时回退实验策略）。"""
    try:
        return STRATEGIES[name]
    except KeyError:
        pass
    try:
        return EXPERIMENTAL_STRATEGIES[name]
    except KeyError:
        raise KeyError("unknown strategy: %r (可选: %s)"
                       % (name, ", ".join(STRATEGY_NAMES)))


def list_strategies():
    """返回所有策略族名称元组。"""
    return STRATEGY_NAMES
