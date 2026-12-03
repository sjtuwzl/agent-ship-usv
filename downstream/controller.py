# -*- coding: utf-8 -*-
"""固定传统底层控制器模块（用于 E2 闭环验证，不用 LLM）。

实现内容：
1. FirstOrderNomoto + 条件积分 PID_AW_LPF（抗饱和 + 微分低通滤波）与裸 PID 对照；
2. 物理扰动项：常值风流偏置、低频波浪扰动力矩、航向/角速度测量噪声、速率与幅值限幅；
3. 20 Hz 步进接口 HeadingExecutor：供 sim_env.py 中每艘 USV 闭环调用，
   支持实时根据目标点做 LOS 航向跟踪（含 wrap_pi 避免 ±180° 跳变），
   并记录 delta_peak_deg 与大角度转向时间 turn_times；
4. tune_fixed_pid_aw(): 使用离线随机+局部优化一次性整定稳健的固定 PID_AW_LPF 参数，
   并在多组 Nomoto (K, T) 参数摄动下验证稳定性。
"""
import math
import numpy as np

# 默认 Nomoto 文献参数与 6 组摄动参数
NOMINAL_KT = (1.0, 1.0)
PERTURBED_KTS = [
    ("usv_a", 1.0, 1.0),
    ("usv_b", 0.5, 1.0),
    ("usv_c", 2.0, 1.0),
    ("usv_d", 1.0, 0.5),
    ("usv_e", 1.0, 2.0),
    ("usv_f", 0.8, 1.5),
]

# 合理的小型 USV 执行器限幅：最大等效舵角 30 deg，速率限制 35 deg/s
DEFAULT_DELTA_MAX = math.radians(30.0)
DEFAULT_RATE_MAX = math.radians(35.0)

# 默认预设参数（离线整定后可覆盖）
DEFAULT_BARE_PID = {"Kp": 4.5, "Ki": 0.4, "Kd": 2.0, "tau_d": 0.0}
DEFAULT_PID_AW_LPF = {"Kp": 4.0, "Ki": 0.3, "Kd": 2.2, "tau_d": 0.15}


def wrap_pi(a):
    """角度归一化到 (-pi, pi]。"""
    return (a + math.pi) % (2.0 * math.pi) - math.pi


class HeadingExecutor(object):
    """单艘 USV 的航向动力学与底层控制器（20 Hz 闭环步进）。

    mode:
      - "pid_bare"   : 裸 PID（无抗饱和，无微分滤波，用作 E2 负面参照）
      - "pid_aw_lpf" : 条件积分抗饱和 + 微分一阶低通滤波（固定传统控制器主力）
    """

    def __init__(self, psi0=0.0, mode="pid_aw_lpf", params=None,
                 K=1.0, T=1.0, delta_max=DEFAULT_DELTA_MAX, rate_max=DEFAULT_RATE_MAX,
                 disturbance=0.0, noise_std=0.0, seed=0):
        if mode not in ("pid_bare", "pid_aw_lpf"):
            raise ValueError("unknown controller mode: %r" % (mode,))
        self.mode = str(mode)
        self.psi = wrap_pi(float(psi0))
        self.r = 0.0                     # rad/s
        self.xi = 0.0                    # 航向误差积分（rad*s）
        self.delta_act = 0.0             # 当前等效舵角（rad）
        self.r_filt = 0.0                # 一阶低通后的角速度（rad/s）
        self.t = 0.0
        self.delta_peak_deg = 0.0
        self.turn_times = []
        self.rng = np.random.default_rng(int(seed))

        base = DEFAULT_PID_AW_LPF if self.mode == "pid_aw_lpf" else DEFAULT_BARE_PID
        p = dict(base)
        if params:
            for key in ("Kp", "Ki", "Kd", "tau_d"):
                if key in params:
                    try:
                        val = float(params[key])
                    except (TypeError, ValueError):
                        continue
                    if math.isfinite(val):
                        p[key] = val
        self.params = p
        self.Kp = max(0.0, float(p["Kp"]))
        self.Ki = max(0.0, float(p["Ki"]))
        self.Kd = max(0.0, float(p["Kd"]))
        self.tau_d = max(0.0, float(p["tau_d"]))

        self.K = float(K)
        self.T = max(abs(float(T)), 1e-6)
        self.delta_max = max(abs(float(delta_max)), 0.0)
        self.rate_max = max(abs(float(rate_max)), 0.0)
        self.disturbance = float(disturbance)
        self.noise_std = max(0.0, float(noise_std))
        # 低频波浪扰动相位：由独立 rng 固定，保证同 seed 可复现
        self.phase = float(self.rng.uniform(0.0, 2.0 * math.pi))
        self._has_dist = abs(self.disturbance) > 1e-15

        # 大角度转向计时状态
        self._last_ref = None
        self._turning = False
        self._turn_start = 0.0
        self._turn_hold = 0

    # ------------------------------------------------------------------
    def _dist(self, t):
        if not self._has_dist:
            return 0.0
        return self.disturbance * (0.5 + 0.5 * math.sin(0.4 * t + self.phase))

    def step(self, psi_ref, dt=0.05):
        """推进一个步长 dt（内部使用 RK4），返回 (new_psi, r, delta_deg)。

        要求：
        - 误差 e = wrap_pi(psi_ref - psi_meas)，无 359°->1° 跳变；
        - pid_aw_lpf 采用标准条件积分抗饱和：仅当饱和且 (e * delta_cmd > 0) 时冻结积分；
        - 微分项作用于测量角速度 r（并经时间常数 tau_d 的一阶低通滤波）；
        - 统计 peak |delta_deg|，并追踪大角度阶跃(>=45 deg)收敛至 <=5 deg 的 turn_times。
        """
        psi_ref = wrap_pi(float(psi_ref))
        dt = float(dt)
        if not math.isfinite(dt) or dt <= 0.0:
            return (self.psi, self.r, math.degrees(self.delta_act))

        # ---- 测量噪声（航向 + 轻微角速度） ----
        if self.noise_std > 0.0:
            psi_meas = wrap_pi(self.psi + self.noise_std * float(self.rng.standard_normal()))
            r_meas = self.r + 0.2 * self.noise_std * float(self.rng.standard_normal())
        else:
            psi_meas = self.psi
            r_meas = self.r

        e = wrap_pi(psi_ref - psi_meas)

        # ---- 微分项一阶低通 ----
        if self.tau_d > 1e-12:
            alpha = dt / (self.tau_d + dt)
            self.r_filt += alpha * (r_meas - self.r_filt)
        else:
            self.r_filt = r_meas

        d_raw = self.Kp * e + self.Ki * self.xi - self.Kd * self.r_filt

        # ---- 幅值限幅 + 速率限幅 ----
        lo = max(-self.delta_max, self.delta_act - self.rate_max * dt)
        hi = min(self.delta_max, self.delta_act + self.rate_max * dt)
        if lo > hi:                      # 仅当参数异常时兜底
            lo = hi = max(-self.delta_max, min(self.delta_max, self.delta_act))
        if d_raw < lo:
            d_cmd = lo
        elif d_raw > hi:
            d_cmd = hi
        else:
            d_cmd = d_raw

        # ---- 条件积分抗饱和：只有 pid_aw_lpf 才做 ----
        if self.mode == "pid_aw_lpf":
            saturated = abs(d_cmd) >= self.delta_max * 0.999
            if not (saturated and (e * d_raw > 0.0)):
                self.xi += e * dt
                if self.xi > 10.0:
                    self.xi = 10.0
                elif self.xi < -10.0:
                    self.xi = -10.0
        else:
            # 裸 PID 故意不做抗饱和，真实暴露积分饱和风险
            self.xi += e * dt

        # ---- 物理推进：一阶 Nomoto 的 1 步 RK4 ----
        # dpsi/dt = r ; dr/dt = (K*delta - r)/T + dist(t)
        K = self.K
        invT = 1.0 / self.T
        delta = d_cmd
        self.delta_act = d_cmd
        r0 = self.r
        t0 = self.t
        if self._has_dist:
            amp = self.disturbance
            ph = self.phase
            d0 = amp * (0.5 + 0.5 * math.sin(0.4 * t0 + ph))
            dmid = amp * (0.5 + 0.5 * math.sin(0.4 * (t0 + 0.5 * dt) + ph))
            d1 = amp * (0.5 + 0.5 * math.sin(0.4 * (t0 + dt) + ph))
        else:
            d0 = dmid = d1 = 0.0

        h = dt
        k1p = r0
        k1r = (K * delta - r0) * invT + d0
        r2 = r0 + 0.5 * h * k1r
        k2p = r2
        k2r = (K * delta - r2) * invT + dmid
        r3 = r0 + 0.5 * h * k2r
        k3p = r3
        k3r = (K * delta - r3) * invT + dmid
        r4 = r0 + h * k3r
        k4p = r4
        k4r = (K * delta - r4) * invT + d1

        self.psi = wrap_pi(self.psi + (h / 6.0) * (k1p + 2.0 * k2p + 2.0 * k3p + k4p))
        self.r = r0 + (h / 6.0) * (k1r + 2.0 * k2r + 2.0 * k3r + k4r)

        # ---- 峰值舵角 ----
        d_deg = math.degrees(d_cmd)
        ad = abs(d_deg)
        if ad > self.delta_peak_deg:
            self.delta_peak_deg = ad

        # ---- 大角度转向计时 ----
        e_actual = wrap_pi(psi_ref - self.psi)
        jump = (self._last_ref is not None and
                abs(wrap_pi(psi_ref - self._last_ref)) >= math.radians(45.0))
        if jump:
            self._turning = True
            self._turn_start = self.t
            self._turn_hold = 0
        elif (not self._turning) and abs(e_actual) >= math.radians(45.0):
            self._turning = True
            self._turn_start = self.t
            self._turn_hold = 0

        self.t += dt
        if self._turning:
            if abs(wrap_pi(psi_ref - self.psi)) <= math.radians(5.0):
                self._turn_hold += 1
            else:
                self._turn_hold = 0
            if self._turn_hold >= 3:
                elapsed = self.t - self._turn_start
                if elapsed > 0.0:
                    self.turn_times.append(float(elapsed))
                self._turning = False
                self._turn_hold = 0

        self._last_ref = psi_ref
        return (float(self.psi), float(self.r), float(d_deg))

    # ------------------------------------------------------------------
    def summary(self):
        """返回 {"thrust_peak": float(deg), "turn_time": float(s), "n_turns": int}。"""
        turn_time = float(np.mean(self.turn_times)) if self.turn_times else 0.0
        return {
            "thrust_peak": float(self.delta_peak_deg),
            "turn_time": float(turn_time),
            "n_turns": len(self.turn_times),
        }


# ----------------------------------------------------------------------
# 离线整定
# ----------------------------------------------------------------------
_TUNE_BOUNDS = {
    "Kp": (1.0, 8.0),
    "Ki": (0.05, 1.5),
    "Kd": (0.5, 6.0),
    "tau_d": (0.0, 0.5),
}
_TUNE_NAMES = ("Kp", "Ki", "Kd", "tau_d")
_STEP_SIZE = 0.05


def _clip_tune(x):
    out = []
    for j, name in enumerate(_TUNE_NAMES):
        lo, hi = _TUNE_BOUNDS[name]
        try:
            v = float(x[j])
        except (TypeError, ValueError, IndexError):
            v = 0.5 * (lo + hi)
        if not math.isfinite(v):
            v = 0.5 * (lo + hi)
        out.append(min(max(v, lo), hi))
    return out


def _sim_heading_pair(params, K, T, seed, duration=15.0,
                      disturbance=0.08, noise_std=math.radians(0.5)):
    """在阶跃 60deg 与正弦跟踪上评估一组参数，返回 (rmse_deg, overshoot_deg, stable)。"""
    n = max(1, int(round(float(duration) / _STEP_SIZE)))
    ref_step = math.radians(60.0)
    bad = False

    ex = HeadingExecutor(psi0=0.0, mode="pid_aw_lpf", params=params,
                         K=K, T=T, disturbance=disturbance,
                         noise_std=noise_std, seed=int(seed))
    ss_step = 0.0
    cnt_step = 0
    over = 0.0
    final_step_err = 0.0
    max_r = 0.0
    for i in range(n):
        psi, r, _ = ex.step(ref_step, _STEP_SIZE)
        t = (i + 1) * _STEP_SIZE
        if (not math.isfinite(psi)) or (not math.isfinite(r)) or abs(r) > 50.0:
            bad = True
        if abs(r) > max_r:
            max_r = abs(r)
        err = abs(math.degrees(wrap_pi(ref_step - psi)))
        final_step_err = err
        if t >= 4.0:
            ss_step += err * err
            cnt_step += 1
        o = math.degrees(wrap_pi(psi - ref_step))
        if o > over:
            over = o

    ex2 = HeadingExecutor(psi0=0.0, mode="pid_aw_lpf", params=params,
                          K=K, T=T, disturbance=disturbance,
                          noise_std=noise_std, seed=int(seed) + 101)
    ss_sin = 0.0
    cnt_sin = 0
    for i in range(n):
        t = (i + 1) * _STEP_SIZE
        ref = math.radians(30.0) * math.sin(0.15 * t)
        psi, r, _ = ex2.step(ref, _STEP_SIZE)
        if (not math.isfinite(psi)) or (not math.isfinite(r)) or abs(r) > 50.0:
            bad = True
        if abs(r) > max_r:
            max_r = abs(r)
        err = abs(math.degrees(wrap_pi(ref - psi)))
        if t >= 4.0:
            ss_sin += err * err
            cnt_sin += 1

    total = ss_step + ss_sin
    count = cnt_step + cnt_sin
    rmse = math.sqrt(total / float(max(1, count)))
    stable = (not bad) and math.isfinite(rmse) and rmse < 60.0 and final_step_err < 20.0
    return float(rmse), float(max(0.0, over)), bool(stable)


def _nominal_cost(params, seed):
    rmse, over, stable = _sim_heading_pair(
        params, NOMINAL_KT[0], NOMINAL_KT[1], seed,
        disturbance=0.08, noise_std=math.radians(0.5))
    if not stable or not math.isfinite(rmse):
        return 1.0e4
    return rmse + 0.1 * over


def _robust_eval(params, seed):
    rows = {}
    worst = 0.0
    all_stable = True
    for i, (name, K, T) in enumerate(PERTURBED_KTS):
        rmse, over, stable = _sim_heading_pair(
            params, K, T, seed + 17 * i + 3,
            disturbance=0.08, noise_std=math.radians(0.5))
        rows[name] = float(rmse)
        if not stable or not math.isfinite(rmse):
            all_stable = False
            rmse = 1.0e3
        worst = max(worst, float(rmse))
    return float(worst), bool(all_stable), rows


def tune_fixed_pid_aw(seed=0):
    """离线一次性整定稳健的 PID_AW_LPF 参数，在 6 组 (K, T) 摄动 + 噪声/扰动下验证。

    返回 dict: {"params": {...}, "nominal_rmse_deg": ..., "max_perturbed_rmse_deg": ..., "all_stable": bool}
    """
    seed = int(seed)
    rng = np.random.default_rng(seed)

    # ---- 1) LHS 采样 40 组（另加若干人工稳健预设，避免局部最优错过稳定区） ----
    n_lhs = 40
    lhs = np.empty((n_lhs, len(_TUNE_NAMES)), dtype=float)
    for j, name in enumerate(_TUNE_NAMES):
        lo, hi = _TUNE_BOUNDS[name]
        perm = rng.permutation(n_lhs)
        lhs[:, j] = lo + (hi - lo) * ((perm + rng.random(n_lhs)) / float(n_lhs))

    presets = [
        dict(DEFAULT_PID_AW_LPF),
        {"Kp": 3.5, "Ki": 1.2, "Kd": 2.2, "tau_d": 0.20},
        {"Kp": 3.0, "Ki": 0.8, "Kd": 2.0, "tau_d": 0.15},
        {"Kp": 2.5, "Ki": 0.6, "Kd": 1.8, "tau_d": 0.20},
        {"Kp": 4.0, "Ki": 1.0, "Kd": 2.5, "tau_d": 0.15},
        {"Kp": 2.0, "Ki": 0.45, "Kd": 1.5, "tau_d": 0.10},
    ]
    starts = [[float(p[k]) for k in _TUNE_NAMES] for p in presets]
    samples = [list(row) for row in lhs] + starts

    evaluated = []          # [(nominal_cost, params_dict, x), ...]
    cache = {}

    def eval_nominal(x):
        xc = _clip_tune(x)
        key = tuple(round(v, 9) for v in xc)
        if key in cache:
            return cache[key]
        p = {name: float(v) for name, v in zip(_TUNE_NAMES, xc)}
        c = float(_nominal_cost(p, seed))
        cache[key] = c
        evaluated.append((c, p, xc))
        return c

    best_cost = 1.0e18
    best_x = None
    for s in samples:
        c = eval_nominal(s)
        if c is not None and c < best_cost:
            best_cost = c
            best_x = _clip_tune(s)

    # ---- 2) Nelder-Mead 局部精修（目标 rmse + 0.1*overshoot） ----
    if best_x is not None:
        try:
            from scipy.optimize import minimize
            x0 = np.asarray(best_x, dtype=float)
            res = minimize(eval_nominal, x0, method="Nelder-Mead",
                           options={"maxiter": 45, "xatol": 1e-3,
                                    "fatol": 1e-4, "disp": False})
            c = eval_nominal(res.x)
            if c is not None and c < best_cost:
                best_cost = c
                best_x = _clip_tune(res.x)
        except Exception:
            # scipy 不可用时保留 LHS 最优解，整定流程仍可返回可用参数
            pass

    if best_x is None:
        best_x = [float(DEFAULT_PID_AW_LPF[k]) for k in _TUNE_NAMES]
        eval_nominal(best_x)

    # ---- 3) 在全部 6 组摄动上检验；从候选池里挑真正稳健的一组 ----
    evaluated.sort(key=lambda z: z[0])
    preset_keys = set(tuple(round(v, 6) for v in _clip_tune(s)) for s in starts)
    shortlist = []
    used = set()
    for c, p, xc in evaluated:
        key = tuple(round(v, 6) for v in xc)
        if key in used:
            continue
        # 保留名义最优的前 12 个，同时把人工稳健预设全部纳入检验
        if len(shortlist) >= 12 and key not in preset_keys:
            continue
        used.add(key)
        shortlist.append((c, p, xc))

    robust_rows = []
    for c, p, xc in shortlist:
        worst, stable, rows = _robust_eval(p, seed)
        # 名义 RMSE 单独算一份，便于返回与筛选
        nom, nom_over, nom_stable = _sim_heading_pair(
            p, NOMINAL_KT[0], NOMINAL_KT[1], seed,
            disturbance=0.08, noise_std=math.radians(0.5))
        robust_rows.append({
            "params": p, "x": xc, "nominal": float(nom),
            "nominal_over": float(nom_over),
            "nominal_stable": bool(nom_stable), "worst": float(worst),
            "all_stable": bool(stable), "rows": rows, "cost": float(c),
        })

    feasible = [r for r in robust_rows
                if r["all_stable"] and r["nominal_stable"]
                and r["nominal"] < 5.0 and r["worst"] < 10.0]
    if feasible:
        feasible.sort(key=lambda r: (r["worst"] + 0.1 * r["nominal"], r["cost"]))
        best = feasible[0]
        return {
            "params": {k: float(best["params"][k]) for k in _TUNE_NAMES},
            "nominal_rmse_deg": float(best["nominal"]),
            "max_perturbed_rmse_deg": float(best["worst"]),
            "all_stable": True,
            "perturbed_rmse_deg": dict(best["rows"]),
            "overshoot_deg": float(best.get("nominal_over", 0.0)),
            "n_lhs": n_lhs,
            "n_eval": len(evaluated),
        }

    # 若候选池没有直接达标的解，做少量稳健目标的局部精修（以 worst 为主）
    robust_rows.sort(key=lambda r: ((not r["all_stable"]), r["worst"], r["cost"]))
    start = robust_rows[0] if robust_rows else None
    if start is not None:
        try:
            from scipy.optimize import minimize

            def robust_cost(x):
                xc = _clip_tune(x)
                p = {name: float(v) for name, v in zip(_TUNE_NAMES, xc)}
                worst, stable, _rows = _robust_eval(p, seed)
                nom = _nominal_cost(p, seed)
                if not stable or nom >= 1.0e3:
                    return 1.0e4 + worst
                return worst + 0.05 * nom

            res = minimize(robust_cost, np.asarray(start["x"], dtype=float),
                           method="Nelder-Mead",
                           options={"maxiter": 12, "xatol": 1e-3,
                                    "fatol": 1e-3, "disp": False})
            xc = _clip_tune(res.x)
            p = {name: float(v) for name, v in zip(_TUNE_NAMES, xc)}
            worst, stable, rows = _robust_eval(p, seed)
            nom, _over, nom_stable = _sim_heading_pair(
                p, NOMINAL_KT[0], NOMINAL_KT[1], seed,
                disturbance=0.08, noise_std=math.radians(0.5))
            cand = {"params": p, "x": xc, "nominal": float(nom),
                    "nominal_stable": bool(nom_stable), "worst": float(worst),
                    "all_stable": bool(stable), "rows": rows, "cost": 1.0e18}
            if (cand["all_stable"] and cand["nominal_stable"]
                    and cand["nominal"] < 5.0 and cand["worst"] < 10.0):
                start = cand
        except Exception:
            pass

    best = start
    return {
        "params": {k: float(best["params"][k]) for k in _TUNE_NAMES},
        "nominal_rmse_deg": float(best["nominal"]),
        "max_perturbed_rmse_deg": float(best["worst"]),
        "all_stable": bool(best["all_stable"]),
        "perturbed_rmse_deg": dict(best["rows"]),
        "n_lhs": n_lhs,
        "n_eval": len(evaluated),
    }
