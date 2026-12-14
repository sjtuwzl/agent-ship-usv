# -*- coding: utf-8 -*-
"""Otter USV 6-DOF 动力学与围捕仿真执行器接口之间的适配层。

坐标系约定
----------
* 本项目 ``sim_env`` / ``Body`` 为 ENU 平面：
  ``x = East``、``y = North``、``heading_enu``，0° = 东、90° = 北、
  逆时针为正。
* Fossen ``otter`` 为 NED 6-DOF：
  ``eta = [N, E, D, phi, theta, psi_ned]``（0° = 北、90° = 东、顺时针为正），
  ``nu = [u, v, w, p, q, r]``，``u_actual = [n1, n2]``。

因此：

.. code-block:: text

    N = y
    E = x
    psi_ned = ssa(pi / 2 - heading_enu)

反向还原：

.. code-block:: text

    x = eta[1]
    y = eta[0]
    heading_enu = wrap_pi(pi / 2 - eta[5])

速度投影：``p_dot = Rzyx(phi, theta, psi_ned) @ nu[0:3]``，其中
``p_dot[0]`` 为北向速度 ``vy``、``p_dot[1]`` 为东向速度 ``vx``，对地合速度
``speed = hypot(vx, vy)``；侧滑角 ``beta = atan2(v, max(abs(u), 0.1))``。

控制结构
--------
* 航速环：带条件积分抗饱和的 PI/P，输出纵向推力 ``tau_X``（限幅
  ``[-120, 235] N``）；
* 航向环：Fossen 原生临界阻尼极点配置 PID（``wn=2.5, zeta=1.0,
  m_psi=41.4``，对应 ``Kp=258, Ki=32, Kd=165``），误差超过 45° 时冻结
  积分以防超调，输出首摇力矩 ``tau_N``（限幅 ``[-110, 110] N*m``）；
* 控制分配：``craft.controlAllocation(tau_X, tau_N)`` 得到双桨转速
  ``[n1, n2]``，再按物理极限 ``[n_min, n_max]`` 限幅；
* 积分器：每个 ``dt=0.05 s`` 内做 2 次 ``0.025 s`` 的 Forward Euler
  子步进（``dynamics`` + ``attitudeEuler``），保证数值稳定。

统计属性与 ``controller.HeadingExecutor`` 对齐：``delta_peak_deg``、
``turn_times``、``max_sideslip_deg``，可直接被 ``_controllers_summary``
汇总。
"""
import math

import numpy as np

from . import otter_fossen
from .model import clamp, wrap_pi

# Otter 官方最大航速：6 节 = 3.0864 m/s
U_MAX = 6.0 * 0.5144


class OtterExecutor(object):
    """单艘 Otter USV 的 6-DOF 动力学执行器（20 Hz 步进）。

    参数
    ----
    x0, y0 : float
        ENU 初始位置（m）。``x0`` 为东向、``y0`` 为北向。
    psi_enu0 : float
        ENU 初始航向（rad），0 = 东、pi/2 = 北。
    V_current : float
        海流速度（m/s），默认 0.25。
    beta_current_deg : float
        海流方向（deg，Fossen NED 约定），默认 45.0。
    noise_std : float
        航向测量噪声标准差（rad），默认 0.0。
    seed : int
        噪声随机种子，保证同 seed 可复现。
    enable_ilos : bool
        是否启用 ILOS/ALOS 侧滑补偿与平滑制导（默认 ``True``）。关闭后
        退化为原始的纯航向跟踪行为，保持向后兼容。
    """

    U_MAX = 6.0 * 0.5144

    # 航向 PID：Fossen 原生临界阻尼极点配置
    # (otter.py 第 353-363 行, wn=2.5, zeta=1.0, m_psi=41.4)
    #   Kp = m_psi * wn^2 = 258.75, Kd = 2 * m_psi * zeta * wn = 165.6,
    #   Ki = (wn / 10) * Kp = 32.0
    KP_PSI = 258.0
    KI_PSI = 32.0
    KD_PSI = 165.0
    TAU_N_MAX = 110.0
    TAU_N_MIN = -110.0

    # 航速环（带抗饱和 PI/P）
    KP_U = 110.0
    KI_U = 35.0
    TAU_X_MAX = 235.0
    TAU_X_MIN = -120.0

    # 积分限幅
    _E_PSI_INT_MAX = 0.6       # rad*s（45° 内积分，防大阶跃超调）
    _E_U_INT_MAX = 20.0        # (m/s)*s

    def __init__(
        self,
        x0,
        y0,
        psi_enu0,
        V_current=0.25,
        beta_current_deg=45.0,
        noise_std=0.0,
        seed=0,
        enable_ilos=True,
    ):
        # 忠实实例化 Fossen Otter 模型（stepInput 模式，由本适配器下发双桨转速）
        self.craft = otter_fossen.otter(
            controlSystem="stepInput",
            V_current=float(V_current),
            beta_current=float(beta_current_deg),
        )

        # NED 广义位置：eta = [N, E, D, phi, theta, psi_ned]
        self.eta = np.zeros(6, float)
        self.eta[0] = float(y0)                                  # N = y
        self.eta[1] = float(x0)                                  # E = x
        self.eta[5] = otter_fossen.ssa(
            math.pi / 2.0 - float(psi_enu0)
        )                                                        # psi_ned

        # ILOS / ALOS 侧滑补偿状态：侧滑角估计与平滑后的 NED 制导参考
        self.enable_ilos = bool(enable_ilos)
        self._beta_hat = 0.0
        self._psi_ref_filt = float(self.eta[5])

        # NED 广义速度与双桨转速状态
        self.nu = np.zeros(6, float)
        self.u_actual = np.zeros(2, float)
        self.craft.nu = self.nu
        self.craft.u_actual = self.u_actual

        # 控制器积分状态
        self._e_psi_int = 0.0
        self._e_u_int = 0.0

        # 统计属性（与 HeadingExecutor 对齐）
        self.delta_peak_deg = 0.0
        self.turn_times = []
        self.max_sideslip_deg = 0.0

        # 大角度转向计时状态（与 HeadingExecutor 完全一致）
        self._last_ref = None
        self._turning = False
        self._turn_start = 0.0
        self._turn_hold = 0
        self.t = 0.0

        # 测量噪声
        self.noise_std = max(0.0, float(noise_std))
        self.rng = np.random.default_rng(int(seed))

    # ------------------------------------------------------------------
    def step(self, psi_enu_ref, speed_ratio_ref, dt=0.05):
        """推进一个控制步长，返回 ``(x, y, heading_enu, speed, sideslip_deg)``。

        参数
        ----
        psi_enu_ref : float
            ENU 期望航向（rad）。
        speed_ratio_ref : float
            期望航速比例，内部换算为 ``u_ref = clamp(sr, 0, 1) * U_MAX``。
        dt : float
            控制步长（s），默认 0.05；内部做 2 次 ``dt/2`` 子步进。
        """
        try:
            dt = float(dt)
        except (TypeError, ValueError):
            dt = 0.05
        if not math.isfinite(dt) or dt <= 0.0:
            return self._state()

        psi_enu_ref = float(psi_enu_ref)
        sr_ref = clamp(float(speed_ratio_ref), 0.0, 1.0)

        # ENU -> NED 期望航向（原始制导航迹角）
        chi_ned_ref = otter_fossen.ssa(math.pi / 2.0 - psi_enu_ref)
        psi_ned_ref = chi_ned_ref
        u_ref = sr_ref * self.U_MAX
        tau_n_max = self.TAU_N_MAX
        tau_n_min = self.TAU_N_MIN

        if self.enable_ilos:
            # ---- 侧滑（crab）角估计：仅在有效前进速度下更新 ----
            if float(self.nu[0]) > 0.35:
                beta_inst = math.atan2(float(self.nu[1]), float(self.nu[0]))
                alpha = min(1.0, dt / 0.8)
                self._beta_hat = clamp(
                    self._beta_hat + alpha * (beta_inst - self._beta_hat),
                    -math.radians(20.0), math.radians(20.0))
            else:
                # 低速时侧滑估计不可信：平滑衰减到零
                self._beta_hat *= max(0.0, 1.0 - dt / 0.5)

            # ---- 航向补偿：把期望航迹角换算成期望船艏向 ----
            psi_ned_target = otter_fossen.ssa(chi_ned_ref - self._beta_hat)

            # ---- 直接跟踪补偿后的期望船艏向 ----
            # 不再做 55°/s 的制导限速（那会把 B3 的偏航响应拖慢），也不收窄
            # 首摇力矩上限；保留完整 TAU_N_MAX，让 B3 的急转干脆利落。
            psi_ned_ref = psi_ned_target

            # ---- 急转时的纵荡-首摇协调 ----
            if abs(otter_fossen.ssa(
                    psi_ned_target - float(self.eta[5]))) > math.radians(45.0):
                # 欠驱动船体急转时必须保留舵效航速，不能近零速侧滑
                if sr_ref > 0.05:
                    u_ref = max(u_ref, 0.25 * self.U_MAX)

        # ---- 测量：航向与角速度（可选高斯噪声） ----
        if self.noise_std > 0.0:
            psi_meas = otter_fossen.ssa(
                float(self.eta[5]) + self.noise_std * float(self.rng.standard_normal())
            )
            r_meas = float(self.nu[5]) + 0.2 * self.noise_std * float(
                self.rng.standard_normal()
            )
        else:
            psi_meas = float(self.eta[5])
            r_meas = float(self.nu[5])

        # ---- 航速环：抗饱和 PI/P -> tau_X ----
        e_u = u_ref - float(self.nu[0])
        tau_x_raw = self.KP_U * e_u + self.KI_U * self._e_u_int
        tau_x = clamp(tau_x_raw, self.TAU_X_MIN, self.TAU_X_MAX)
        saturated_x = (tau_x_raw > self.TAU_X_MAX) or (tau_x_raw < self.TAU_X_MIN)
        # 条件积分抗饱和：仅当未饱和，或误差会把输出拉回线性区时才积分
        if not (saturated_x and (e_u * tau_x_raw > 0.0)):
            self._e_u_int = clamp(
                self._e_u_int + e_u * dt, -self._E_U_INT_MAX, self._E_U_INT_MAX
            )

        # ---- 航向环：抗饱和 PID -> tau_N ----
        e_psi = otter_fossen.ssa(psi_ned_ref - psi_meas)
        tau_n_raw = (
            self.KP_PSI * e_psi
            + self.KI_PSI * self._e_psi_int
            - self.KD_PSI * r_meas
        )
        tau_n = clamp(tau_n_raw, tau_n_min, tau_n_max)
        saturated_n = (tau_n_raw > tau_n_max) or (tau_n_raw < tau_n_min)
        # 大角度误差（>45°）冻结积分防超调；同时做条件积分抗饱和
        if abs(e_psi) <= math.radians(45.0) and not (
            saturated_n and (e_psi * tau_n_raw > 0.0)
        ):
            self._e_psi_int = clamp(
                self._e_psi_int + e_psi * dt,
                -self._E_PSI_INT_MAX,
                self._E_PSI_INT_MAX,
            )

        # ---- 控制分配：双桨转速并限幅 ----
        n1, n2 = self.craft.controlAllocation(tau_x, tau_n)
        n1 = clamp(float(n1), self.craft.n_min, self.craft.n_max)
        n2 = clamp(float(n2), self.craft.n_min, self.craft.n_max)
        u_control = np.array([n1, n2], float)

        # ---- 2 次 0.025 s Forward Euler 子步进（dt=0.05 时） ----
        h = dt / 2.0
        eta = self.eta
        nu = self.nu
        u_actual = self.u_actual
        for _ in range(2):
            nu, u_actual = self.craft.dynamics(eta, nu, u_actual, u_control, h)
            eta = otter_fossen.attitudeEuler(eta, nu, h)

        self.eta = eta
        self.nu = nu
        self.u_actual = u_actual
        self.craft.nu = nu
        self.craft.u_actual = u_actual

        # ---- 状态还原到 ENU ----
        x = float(eta[1])                    # E
        y = float(eta[0])                    # N
        heading_enu = wrap_pi(math.pi / 2.0 - float(eta[5]))

        # 速度投影到 ENU 平面：p_dot[0] = 北向 vy，p_dot[1] = 东向 vx
        R = otter_fossen.Rzyx(float(eta[3]), float(eta[4]), float(eta[5]))
        p_dot = np.matmul(R, nu[0:3])
        vy = float(p_dot[0])
        vx = float(p_dot[1])
        speed = math.hypot(vx, vy)

        # 侧滑角（相对流速，rad -> deg）
        # 物理上侧滑角以纵向速度为参考，u ~ 0（静止/悬停）时 atan2 会被
        # 横向流（如 0.25 m/s 海流）放大成虚假大角度；仅在航行状态下统计。
        surge = abs(float(nu[0]))
        if surge >= 0.4:
            beta = math.atan2(float(nu[1]), surge)
            sideslip_deg = math.degrees(beta)
            if abs(sideslip_deg) > self.max_sideslip_deg:
                self.max_sideslip_deg = abs(sideslip_deg)
        else:
            sideslip_deg = 0.0

        # ---- 等效差动舵角代理（与 HeadingExecutor 同量纲 0~30°） ----
        delta_deg = 30.0 * abs(n1 - n2) / max(
            self.craft.n_max - self.craft.n_min, 1e-6
        )
        if delta_deg > self.delta_peak_deg:
            self.delta_peak_deg = float(delta_deg)

        # ---- 大角度转向计时（与 HeadingExecutor 保持一致） ----
        psi_ref = wrap_pi(psi_enu_ref)
        e_actual = wrap_pi(psi_ref - heading_enu)
        jump = (
            self._last_ref is not None
            and abs(wrap_pi(psi_ref - self._last_ref)) >= math.radians(45.0)
        )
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
            if abs(wrap_pi(psi_ref - heading_enu)) <= math.radians(5.0):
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
        return (x, y, heading_enu, float(speed), float(sideslip_deg))

    # ------------------------------------------------------------------
    def sync_position(self, x, y, heading_enu):
        """把 ENU 位置/航向回写到 NED ``eta``（几何约束后调用）。

        供 ``keep_inside`` / ``_resolve_overlaps`` 等安全/几何层修改
        ``Body`` 位置后保持动力学状态同步。若几何层造成航向/位置的大幅
        跳变（触壁反射、刚体推开），同时清空 ILOS 记忆，避免滤波参考
        与侧滑估计停留在旧轨迹上。
        """
        x = float(x)
        y = float(y)
        psi_ned_new = otter_fossen.ssa(math.pi / 2.0 - float(heading_enu))
        dpsi = abs(otter_fossen.ssa(psi_ned_new - float(self.eta[5])))
        dpos = math.hypot(x - float(self.eta[1]), y - float(self.eta[0]))
        if dpsi > math.radians(30.0) or dpos > 5.0:
            self._beta_hat = 0.0
            self._psi_ref_filt = psi_ned_new
        self.eta[1] = x
        self.eta[0] = y
        self.eta[5] = psi_ned_new

    # ------------------------------------------------------------------
    def summary(self):
        """返回 ``{"thrust_peak": deg, "turn_time": s, "n_turns": int}``。"""
        turn_time = float(np.mean(self.turn_times)) if self.turn_times else 0.0
        return {
            "thrust_peak": float(self.delta_peak_deg),
            "turn_time": float(turn_time),
            "n_turns": len(self.turn_times),
        }

    # ------------------------------------------------------------------
    def _state(self):
        """返回当前 ENU 状态（无积分时使用）。"""
        eta = self.eta
        heading_enu = wrap_pi(math.pi / 2.0 - float(eta[5]))
        R = otter_fossen.Rzyx(float(eta[3]), float(eta[4]), float(eta[5]))
        p_dot = np.matmul(R, self.nu[0:3])
        speed = math.hypot(float(p_dot[1]), float(p_dot[0]))
        beta = math.atan2(float(self.nu[1]), max(abs(float(self.nu[0])), 0.1))
        return (
            float(eta[1]),
            float(eta[0]),
            heading_enu,
            float(speed),
            float(math.degrees(beta)),
        )
