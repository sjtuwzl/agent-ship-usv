# -*- coding: utf-8 -*-
"""Otter 欠驱动 USV 6-DOF 动力学（Fossen 权威开源模型的 100% 自包含移植）。

出处与版权
----------
本文件忠实迁入 GitHub 开源项目 ``cybergalactic/PythonVehicleSimulator`` 的：

* ``src/python_vehicle_simulator/vehicles/otter.py``（Otter USV 模型）
* ``src/python_vehicle_simulator/lib/gnc.py``（ssa/sat/Smtrx/Hmtrx/Rzyx/Tzyx/
  attitudeEuler/m2c/Hoerner/crossFlowDrag 等 GNC 函数）
* ``src/python_vehicle_simulator/lib/control.py``（PIDpolePlacement）
* ``src/python_vehicle_simulator/lib/guidance.py``（refModel3）

参考：
    T. I. Fossen (2021). *Handbook of Marine Craft Hydrodynamics and Motion
    Control*. 2nd Edition, Wiley. URL: www.fossen.biz/wiley

作者（原始代码）：Thor I. Fossen

MIT License
-----------
Copyright (c) 2018 The Python Packaging Authority

Permission is hereby granted, free of charge, to any person obtaining a copy
of this software and associated documentation files (the "Software"), to deal
in the Software without restriction, including without limitation the rights
to use, copy, modify, merge, publish, distribute, sublicense, and/or sell
copies of the Software, and to permit persons to whom the Software is
furnished to do so, subject to the following conditions:

The above copyright notice and this permission notice shall be included in all
copies or substantial portions of the Software.

THE SOFTWARE IS PROVIDED "AS IS", WITHOUT WARRANTY OF ANY KIND, EXPRESS OR
IMPLIED, INCLUDING BUT NOT LIMITED TO THE WARRANTIES OF MERCHANTABILITY,
FITNESS FOR A PARTICULAR PURPOSE AND NONINFRINGEMENT. IN NO EVENT SHALL THE
AUTHORS OR COPYRIGHT HOLDERS BE LIABLE FOR ANY CLAIM, DAMAGES OR OTHER
LIABILITY, WHETHER IN AN ACTION OF CONTRACT, TORT OR OTHERWISE, ARISING FROM,
OUT OF OR IN CONNECTION WITH THE SOFTWARE OR THE USE OR OTHER DEALINGS IN THE
SOFTWARE.

说明
----
本模块只依赖标准库 ``math`` 与 ``numpy``，绝不 import
``python_vehicle_simulator``。Otter 的质量矩阵 ``M``、科氏矩阵 ``C``、
阻尼矩阵 ``D``、横流阻力 ``crossFlowDrag``、海流参数 ``V_c/beta_c`` 与
双桨推力参数 ``k_pos/k_neg/n_max/n_min`` 均与上游源码保持一致。
"""
import math

import numpy as np

__all__ = [
    "ssa",
    "sat",
    "Smtrx",
    "Hmtrx",
    "Rzyx",
    "Tzyx",
    "attitudeEuler",
    "m2c",
    "Hoerner",
    "crossFlowDrag",
    "refModel3",
    "PIDpolePlacement",
    "otter",
]


# ----------------------------------------------------------------------
# GNC functions (ported from python_vehicle_simulator/lib/gnc.py)
# ----------------------------------------------------------------------
def ssa(angle):
    """
    angle = ssa(angle) returns the smallest-signed angle in [ -pi, pi )
    """
    angle = (angle + math.pi) % (2 * math.pi) - math.pi

    return angle


def sat(x, x_min, x_max):
    """
    x = sat(x,x_min,x_max) saturates a signal x such that x_min <= x <= x_max
    """
    if x > x_max:
        x = x_max
    elif x < x_min:
        x = x_min

    return x


def Smtrx(a):
    """
    S = Smtrx(a) computes the 3x3 vector skew-symmetric matrix S(a) = -S(a)'.
    The cross product satisfies: a x b = S(a)b.
    """

    S = np.array([
        [0, -a[2], a[1]],
        [a[2], 0, -a[0]],
        [-a[1], a[0], 0],
    ])

    return S


def Hmtrx(r):
    """
    H = Hmtrx(r) computes the 6x6 system transformation matrix
    H = [eye(3)     S'
         zeros(3,3) eye(3) ]       Property: inv(H(r)) = H(-r)

    If r = r_bg is the vector from the CO to the CG, the model matrices in CO and
    CG are related by: M_CO = H(r_bg)' * M_CG * H(r_bg). Generalized position and
    force satisfy: eta_CO = H(r_bg)' * eta_CG and tau_CO = H(r_bg)' * tau_CG
    """

    H = np.identity(6, float)
    H[0:3, 3:6] = Smtrx(r).T

    return H


def Rzyx(phi, theta, psi):
    """
    R = Rzyx(phi,theta,psi) computes the Euler angle rotation matrix R in SO(3)
    using the zyx convention
    """

    cphi = math.cos(phi)
    sphi = math.sin(phi)
    cth = math.cos(theta)
    sth = math.sin(theta)
    cpsi = math.cos(psi)
    spsi = math.sin(psi)

    R = np.array([
        [cpsi * cth, -spsi * cphi + cpsi * sth * sphi, spsi * sphi + cpsi * cphi * sth],
        [spsi * cth, cpsi * cphi + sphi * sth * spsi, -cpsi * sphi + sth * spsi * cphi],
        [-sth, cth * sphi, cth * cphi],
    ])

    return R


def Tzyx(phi, theta):
    """
    T = Tzyx(phi,theta) computes the Euler angle attitude
    transformation matrix T using the zyx convention
    """

    cphi = math.cos(phi)
    sphi = math.sin(phi)
    cth = math.cos(theta)
    sth = math.sin(theta)

    try:
        T = np.array([
            [1, sphi * sth / cth, cphi * sth / cth],
            [0, cphi, -sphi],
            [0, sphi / cth, cphi / cth],
        ])

    except ZeroDivisionError:
        print("Tzyx is singular for theta = +-90 degrees.")

    return T


def attitudeEuler(eta, nu, sampleTime):
    """
    eta = attitudeEuler(eta,nu,sampleTime) computes the generalized
    position/Euler angles eta[k+1]
    """

    p_dot = np.matmul(Rzyx(eta[3], eta[4], eta[5]), nu[0:3])
    v_dot = np.matmul(Tzyx(eta[3], eta[4]), nu[3:6])

    # Forward Euler integration
    eta[0:3] = eta[0:3] + sampleTime * p_dot
    eta[3:6] = eta[3:6] + sampleTime * v_dot

    return eta


def m2c(M, nu):
    """
    C = m2c(M,nu) computes the Coriolis and centripetal matrix C from the
    mass matrix M and generalized velocity vector nu (Fossen 2021, Ch. 3)
    """

    M = 0.5 * (M + M.T)  # systematization of the inertia matrix

    if len(nu) == 6:  # 6-DOF model

        M11 = M[0:3, 0:3]
        M12 = M[0:3, 3:6]
        M21 = M12.T
        M22 = M[3:6, 3:6]

        nu1 = nu[0:3]
        nu2 = nu[3:6]
        dt_dnu1 = np.matmul(M11, nu1) + np.matmul(M12, nu2)
        dt_dnu2 = np.matmul(M21, nu1) + np.matmul(M22, nu2)

        # C  = [  zeros(3,3)      -Smtrx(dt_dnu1)
        #       -Smtrx(dt_dnu1)  -Smtrx(dt_dnu2) ]
        C = np.zeros((6, 6))
        C[0:3, 3:6] = -Smtrx(dt_dnu1)
        C[3:6, 0:3] = -Smtrx(dt_dnu1)
        C[3:6, 3:6] = -Smtrx(dt_dnu2)

    else:  # 3-DOF model (surge, sway and yaw)
        # C = [ 0             0            -M(2,2)*nu(2)-M(2,3)*nu(3)
        #       0             0             M(1,1)*nu(1)
        #       M(2,2)*nu(2)+M(2,3)*nu(3)  -M(1,1)*nu(1)          0  ]
        C = np.zeros((3, 3))
        C[0, 2] = -M[1, 1] * nu[1] - M[1, 2] * nu[2]
        C[1, 2] = M[0, 0] * nu[0]
        C[2, 0] = -C[0, 2]
        C[2, 1] = -C[1, 2]

    return C


def Hoerner(B, T):
    """
    CY_2D = Hoerner(B,T)
    Hoerner computes the 2D Hoerner cross-flow form coeff. as a function of beam
    B and draft T.The data is digitized and interpolation is used to compute
    other data point than those in the table
    """

    # DATA = [B/2T  C_D]
    DATA1 = np.array([
        0.0109, 0.1766, 0.3530, 0.4519, 0.4728, 0.4929, 0.4933, 0.5585, 0.6464, 0.8336,
        0.9880, 1.3081, 1.6392, 1.8600, 2.3129, 2.6000, 3.0088, 3.4508, 3.7379, 4.0031,
    ])
    DATA2 = np.array([
        1.9661, 1.9657, 1.8976, 1.7872, 1.5837, 1.2786, 1.2108, 1.0836, 0.9986, 0.8796,
        0.8284, 0.7599, 0.6914, 0.6571, 0.6307, 0.5962, 0.5868, 0.5859, 0.5599, 0.5593,
    ])

    CY_2D = np.interp(B / (2 * T), DATA1, DATA2)

    return CY_2D


def crossFlowDrag(L, B, T, nu_r, *, rho=1026, include_vertical=False):
    """
    tau_crossflow = crossFlowDrag(L,B,T,nu_r) computes the cross-flow drag
    integrals for a marine craft using strip theory.

    M d/dt nu_r + C(nu_r)*nu_r + D*nu_r + g(eta) = tau + tau_crossflow

    Inputs:
        L: craft length (m), spanned by strips from -L/2 to L/2
        B: beam (m), projected strip width for heave flow
        T: draft (m), projected strip width for sway flow
        nu_r: body-fixed relative velocity vector [u_r, v_r, w_r, p, q, r]
              (m/s for linear velocity, rad/s for angular velocity)
        rho: water density (kg/m^3)
        include_vertical: include heave force and pitch moment when True

    Returns:
        tau_crossflow: generalized force vector [0, Y, Z, 0, M, N],
                       with forces in N and moments in N*m
    """

    n = 20  # number of strips

    dx = L / n
    Cd_2D = Hoerner(B, T)  # 2D drag coefficient based on Hoerner's curve
    v_r = nu_r[1]  # relative sway velocity
    w_r = nu_r[2]  # relative heave velocity
    q = nu_r[4]  # pitch rate
    r = nu_r[5]  # yaw rate

    # Vectorized strip theory: same arithmetic as the former 20-strip loop,
    # evaluated once over all strip centres xL = -L/2 + dx/2 + i*dx.
    xL = -0.5 * L + (0.5 + np.arange(n, dtype=float)) * dx
    v_strip = v_r + xL * r
    Ucf = np.abs(v_strip) * v_strip
    c_y = -0.5 * rho * T * Cd_2D * dx
    Yh = float(c_y * np.sum(Ucf))  # sway force
    Nh = float(c_y * np.sum(xL * Ucf))  # yaw moment

    if include_vertical:
        w_strip = w_r - xL * q
        dZ = -0.5 * rho * B * Cd_2D * np.abs(w_strip) * w_strip * dx
        Zh = float(np.sum(dZ))  # heave force
        Mh = float(-np.sum(xL * dZ))  # pitch moment
    else:
        Zh = 0.0
        Mh = 0.0

    tau_crossflow = np.array([0, Yh, Zh, 0, Mh, Nh], float)

    return tau_crossflow


# ----------------------------------------------------------------------
# Guidance (ported from python_vehicle_simulator/lib/guidance.py)
# ----------------------------------------------------------------------
def refModel3(x_d, v_d, a_d, r, wn_d, zeta_d, v_max, sampleTime):
    """3-order reference model for smooth desired position/velocity/acceleration."""

    # desired "jerk"
    j_d = (
        wn_d ** 3 * (r - x_d)
        - (2 * zeta_d + 1) * wn_d ** 2 * v_d
        - (2 * zeta_d + 1) * wn_d * a_d
    )

    # Forward Euler integration
    x_d += sampleTime * v_d  # desired position
    v_d += sampleTime * a_d  # desired velocity
    a_d += sampleTime * j_d  # desired acceleration

    # Velocity saturation
    if v_d > v_max:
        v_d = v_max
    elif v_d < -v_max:
        v_d = -v_max

    return x_d, v_d, a_d


# ----------------------------------------------------------------------
# Control (ported from python_vehicle_simulator/lib/control.py)
# ----------------------------------------------------------------------
def PIDpolePlacement(
    e_int,
    e_x,
    e_v,
    x_d,
    v_d,
    a_d,
    m,
    d,
    k,
    wn_d,
    zeta_d,
    wn,
    zeta,
    r,
    v_max,
    sampleTime,
):
    # PID gains based on pole placement
    Kp = m * wn ** 2.0 - k
    Kd = m * 2.0 * zeta * wn - d
    Ki = (wn / 10.0) * Kp

    # PID control law
    u = -Kp * e_x - Kd * e_v - Ki * e_int

    # Integral error, Euler's method
    e_int += sampleTime * e_x

    # 3rd-order reference model for smooth position, velocity and acceleration
    [x_d, v_d, a_d] = refModel3(x_d, v_d, a_d, r, wn_d, zeta_d, v_max, sampleTime)

    return u, e_int, x_d, v_d, a_d


# ----------------------------------------------------------------------
# Otter USV (ported from python_vehicle_simulator/vehicles/otter.py)
# ----------------------------------------------------------------------
class otter:
    """
    otter()                                           Propeller step inputs
    otter('headingAutopilot',psi_d,V_c,beta_c,tau_X)  Heading autopilot

    Inputs:
        psi_d: desired heading angle (deg)
        V_c: current speed (m/s)
        beta_c: current direction (deg)
        tau_X: surge force, pilot input (N)
    """

    def __init__(
        self,
        controlSystem="stepInput",
        r=0,
        V_current=0,
        beta_current=0,
        tau_X=120,
    ):

        # Constants
        D2R = math.pi / 180  # deg2rad
        self.g = 9.81  # acceleration of gravity (m/s^2)
        self.rho = 1025  # density of water (kg/m^3)

        if controlSystem == "headingAutopilot":
            self.controlDescription = (
                "Heading autopilot, psi_d = " + str(r) + " deg"
            )
        else:
            self.controlDescription = "Step inputs for n1 and n2"
            controlSystem = "stepInput"

        self.ref = r
        self.V_c = V_current
        self.beta_c = beta_current * D2R
        self.controlMode = controlSystem
        self.tauX = tau_X  # surge force (N)

        # Initialize the Otter USV model
        self.T_n = 0.1  # propeller time constants (s)
        self.L = 2.0  # length (m)
        self.B = 1.08  # beam (m)
        self.nu = np.array([0, 0, 0, 0, 0, 0], float)  # velocity vector
        self.u_actual = np.array([0, 0], float)  # propeller revolution states
        self.name = "Otter USV (see 'otter.py' for more details)"

        self.controls = [
            "Left propeller shaft speed (rad/s)",
            "Right propeller shaft speed (rad/s)",
        ]
        self.dimU = len(self.controls)

        # Vehicle parameters
        m = 55.0  # mass (kg)
        self.mp = 25.0  # Payload (kg)
        self.m_total = m + self.mp
        self.rp = np.array([0.05, 0, -0.35], float)  # location of payload (m)
        rg = np.array([0.2, 0, -0.2], float)  # CG for hull only (m)
        rg = (m * rg + self.mp * self.rp) / (m + self.mp)  # CG corrected for payload
        self.S_rg = Smtrx(rg)
        self.H_rg = Hmtrx(rg)
        self.S_rp = Smtrx(self.rp)

        R44 = 0.4 * self.B  # radii of gyration (m)
        R55 = 0.25 * self.L
        R66 = 0.25 * self.L
        T_sway = 1.0  # time constant in sway (s)
        T_yaw = 1.0  # time constant in yaw (s)
        Umax = 6 * 0.5144  # max forward speed (m/s)

        # Data for one pontoon
        self.B_pont = 0.25  # beam of one pontoon (m)
        y_pont = 0.395  # distance from centerline to waterline centroid (m)
        self.H_pontoons = tuple(Hmtrx([0, y, 0]) for y in (-y_pont, y_pont))
        Cw_pont = 0.75  # waterline area coefficient (-)
        Cb_pont = 0.4  # block coefficient, computed from m = 55 kg

        # Inertia dyadic, volume displacement and draft
        nabla = (m + self.mp) / self.rho  # volume
        self.T = nabla / (2 * Cb_pont * self.B_pont * self.L)  # draft
        Ig_CG = m * np.diag(np.array([R44 ** 2, R55 ** 2, R66 ** 2]))
        self.Ig = Ig_CG - m * self.S_rg @ self.S_rg - self.mp * self.S_rp @ self.S_rp

        # Experimental propeller data including lever arms
        self.l1 = -y_pont  # lever arm, left propeller (m)
        self.l2 = y_pont  # lever arm, right propeller (m)
        self.k_pos = 0.02216 / 2  # Positive Bollard, one propeller
        self.k_neg = 0.01289 / 2  # Negative Bollard, one propeller
        self.n_max = math.sqrt((0.5 * 24.4 * self.g) / self.k_pos)  # max. prop. rev.
        self.n_min = -math.sqrt((0.5 * 13.6 * self.g) / self.k_neg)  # min. prop. rev.

        # MRB_CG = [ (m+mp) * I3  O3      (Fossen 2021, Chapter 3)
        #               O3       Ig ]
        MRB_CG = np.zeros((6, 6))
        MRB_CG[0:3, 0:3] = (m + self.mp) * np.identity(3)
        MRB_CG[3:6, 3:6] = self.Ig
        MRB = self.H_rg.T @ MRB_CG @ self.H_rg

        # Hydrodynamic added mass (best practice)
        Xudot = -0.1 * m
        Yvdot = -1.5 * m
        Zwdot = -1.0 * m
        Kpdot = -0.2 * self.Ig[0, 0]
        Mqdot = -0.8 * self.Ig[1, 1]
        Nrdot = -1.7 * self.Ig[2, 2]

        self.MA = -np.diag([Xudot, Yvdot, Zwdot, Kpdot, Mqdot, Nrdot])

        # System mass matrix
        self.M = MRB + self.MA
        self.Minv = np.linalg.inv(self.M)

        # Hydrostatic quantities (Fossen 2021, Chapter 4)
        Aw_pont = Cw_pont * self.L * self.B_pont  # waterline area, one pontoon
        I_T = (
            2
            * (1 / 12)
            * self.L
            * self.B_pont ** 3
            * (6 * Cw_pont ** 3 / ((1 + Cw_pont) * (1 + 2 * Cw_pont)))
            + 2 * Aw_pont * y_pont ** 2
        )
        I_L = 0.8 * 2 * (1 / 12) * self.B_pont * self.L ** 3
        KB = (1 / 3) * (5 * self.T / 2 - 0.5 * nabla / (self.L * self.B_pont))
        BM_T = I_T / nabla  # BM values
        BM_L = I_L / nabla
        KM_T = KB + BM_T  # KM values
        KM_L = KB + BM_L
        KG = self.T - rg[2]
        GM_T = KM_T - KG  # GM values
        GM_L = KM_L - KG

        G33 = self.rho * self.g * (2 * Aw_pont)  # spring stiffness
        G44 = self.rho * self.g * nabla * GM_T
        G55 = self.rho * self.g * nabla * GM_L
        G_CF = np.diag([0, 0, G33, G44, G55, 0])  # spring stiff. matrix in CF
        LCF = -0.2
        H = Hmtrx(np.array([LCF, 0.0, 0.0]))  # transform G_CF from CF to CO
        self.G = H.T @ G_CF @ H

        # Natural frequencies
        w3 = math.sqrt(G33 / self.M[2, 2])
        w4 = math.sqrt(G44 / self.M[3, 3])
        w5 = math.sqrt(G55 / self.M[4, 4])

        # Linear damping terms (hydrodynamic derivatives)
        Xu = -24.4 * self.g / Umax  # specified using the maximum speed
        Yv = -self.M[1, 1] / T_sway  # specified using the time constant in sway
        Zw = -2 * 0.3 * w3 * self.M[2, 2]  # specified using relative damping
        Kp = -2 * 0.2 * w4 * self.M[3, 3]
        Mq = -2 * 0.4 * w5 * self.M[4, 4]
        Nr = -self.M[5, 5] / T_yaw  # specified by the time constant T_yaw

        self.D = -np.diag([Xu, Yv, Zw, Kp, Mq, Nr])

        # Pre-cached constant vectors/scalars used by dynamics() every step.
        # These are the exact same values as the inline expressions they
        # replace, so the equations of motion are numerically unchanged.
        self._f_payload_base = np.array([0, 0, self.mp * self.g], float)
        self._n_damp_yaw = 10 * self.D[5, 5]  # nonlinear yaw damping factor

        # Propeller configuration/input matrix
        B = self.k_pos * np.array([[1, 1], [-self.l1, -self.l2]])
        self.Binv = np.linalg.inv(B)

        # Heading autopilot
        self.e_int = 0  # integral state
        self.wn = 2.5  # PID pole placement
        self.zeta = 1

        # Reference model
        self.r_max = 10 * math.pi / 180  # maximum yaw rate
        self.psi_d = 0  # angle, angular rate and angular acc. states
        self.r_d = 0
        self.a_d = 0
        self.wn_d = 0.5  # desired natural frequency in yaw
        self.zeta_d = 1  # desired relative damping ratio

    def dynamics(self, eta, nu, u_actual, u_control, sampleTime):
        """
        [nu,u_actual] = dynamics(eta,nu,u_actual,u_control,sampleTime) integrates
        the Otter USV equations of motion using Euler's method.
        """

        # Input vector
        n = np.array([u_actual[0], u_actual[1]])

        # Current velocities
        u_c = self.V_c * math.cos(self.beta_c - eta[5])  # current surge vel.
        v_c = self.V_c * math.sin(self.beta_c - eta[5])  # current sway vel.

        nu_c = np.array([u_c, v_c, 0, 0, 0, 0], float)  # current velocity vector
        Dnu_c = np.array([nu[5] * v_c, -nu[5] * u_c, 0, 0, 0, 0], float)  # derivative
        nu_r = nu - nu_c  # relative velocity vector

        # Rigid body and added mass Coriolis and centripetal matrices
        # CRB_CG = [ (m+mp) * Smtrx(nu2)          O3   (Fossen 2021, Chapter 6)
        #              O3                   -Smtrx(Ig*nu2)  ]
        CRB_CG = np.zeros((6, 6))
        CRB_CG[0:3, 0:3] = self.m_total * Smtrx(nu[3:6])
        CRB_CG[3:6, 3:6] = -Smtrx(np.matmul(self.Ig, nu[3:6]))
        CRB = self.H_rg.T @ CRB_CG @ self.H_rg  # transform CRB from CG to CO

        CA = m2c(self.MA, nu_r)
        # Uncomment to cancel the Munk moment in yaw, if stability problems
        # CA[5, 0] = 0
        # CA[5, 1] = 0
        # CA[0, 5] = 0
        # CA[1, 5] = 0

        C = CRB + CA

        # Payload force and moment expressed in BODY
        R = Rzyx(eta[3], eta[4], eta[5])
        f_payload = np.matmul(R.T, self._f_payload_base)
        m_payload = np.matmul(self.S_rp, f_payload)
        g_0 = np.array([
            f_payload[0], f_payload[1], f_payload[2],
            m_payload[0], m_payload[1], m_payload[2],
        ])

        # Control forces and moments - with propeller revolution saturation
        thrust = np.zeros(2)
        for i in range(0, 2):

            n[i] = sat(n[i], self.n_min, self.n_max)  # saturation, physical limits

            if n[i] > 0:  # positive thrust
                thrust[i] = self.k_pos * n[i] * abs(n[i])
            else:  # negative thrust
                thrust[i] = self.k_neg * n[i] * abs(n[i])

        # Control forces and moments
        tau = np.array([
            thrust[0] + thrust[1],
            0,
            0,
            0,
            0,
            -self.l1 * thrust[0] - self.l2 * thrust[1],
        ])

        # Hydrodynamic linear damping + nonlinear yaw damping
        tau_damp = -np.matmul(self.D, nu_r)
        tau_damp[5] = tau_damp[5] - self._n_damp_yaw * abs(nu_r[5]) * nu_r[5]

        # Evaluate each pontoon in its local frame and sum the loads at CO.
        tau_crossflow = np.zeros(6)
        for H_pont in self.H_pontoons:
            nu_pont = H_pont @ nu_r
            tau_pont = crossFlowDrag(
                self.L, self.B_pont, self.T, nu_pont, rho=self.rho, include_vertical=True
            )
            tau_crossflow += H_pont.T @ tau_pont

        # State derivatives (with dimension)
        sum_tau = (
            tau
            + tau_damp
            + tau_crossflow
            - np.matmul(C, nu_r)
            - np.matmul(self.G, eta)
            + g_0
        )

        nu_dot = Dnu_c + np.matmul(self.Minv, sum_tau)  # USV dynamics
        n_dot = (u_control - n) / self.T_n  # propeller dynamics

        # Forward Euler integration [k+1]
        nu = nu + sampleTime * nu_dot
        n = n + sampleTime * n_dot

        u_actual = np.array(n, float)

        return nu, u_actual

    def controlAllocation(self, tau_X, tau_N):
        """
        [n1, n2] = controlAllocation(tau_X, tau_N)
        """
        tau = np.array([tau_X, tau_N])  # tau = B * u_alloc
        u_alloc = np.matmul(self.Binv, tau)  # u_alloc = inv(B) * tau

        # u_alloc = abs(n) * n --> n = sign(u_alloc) * sqrt(u_alloc)
        n1 = np.sign(u_alloc[0]) * math.sqrt(abs(u_alloc[0]))
        n2 = np.sign(u_alloc[1]) * math.sqrt(abs(u_alloc[1]))

        return n1, n2

    def headingAutopilot(self, eta, nu, sampleTime):
        """
        u = headingAutopilot(eta,nu,sampleTime) is a PID controller
        for automatic heading control based on pole placement.

        tau_N = (T/K) * a_d + (1/K) * rd
               - Kp * ( ssa( psi-psi_d ) + Td * (r - r_d) + (1/Ti) * z )

        """
        psi = eta[5]  # yaw angle
        r = nu[5]  # yaw rate
        e_psi = psi - self.psi_d  # yaw angle tracking error
        e_r = r - self.r_d  # yaw rate tracking error
        psi_ref = self.ref * math.pi / 180  # yaw angle setpoint

        wn = self.wn  # PID natural frequency
        zeta = self.zeta  # PID natural relative damping factor
        wn_d = self.wn_d  # reference model natural frequency
        zeta_d = self.zeta_d  # reference model relative damping factor

        m = 41.4  # moment of inertia in yaw including added mass
        T = 1
        K = T / m
        d = 1 / K
        k = 0

        # PID feedback controller with 3rd-order reference model
        tau_X = self.tauX

        [tau_N, self.e_int, self.psi_d, self.r_d, self.a_d] = PIDpolePlacement(
            self.e_int,
            e_psi,
            e_r,
            self.psi_d,
            self.r_d,
            self.a_d,
            m,
            d,
            k,
            wn_d,
            zeta_d,
            wn,
            zeta,
            psi_ref,
            self.r_max,
            sampleTime,
        )

        [n1, n2] = self.controlAllocation(tau_X, tau_N)
        u_control = np.array([n1, n2], float)

        return u_control

    def stepInput(self, t):
        """
        u = stepInput(t) generates propeller step inputs.
        """
        n1 = 100  # rad/s
        n2 = 80

        if t > 30 and t < 100:
            n1 = 80
            n2 = 120
        else:
            n1 = 0
            n2 = 0

        u_control = np.array([n1, n2], float)

        return u_control
