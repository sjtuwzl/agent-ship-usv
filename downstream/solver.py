# -*- coding: utf-8 -*-
"""通用有界参数求解器：支持任意策略族参数空间的 BO (ARD Matérn 5/2 + EI) 与 Random/LHS。"""
import math
import time

import numpy as np

# Healthy GP hyperparameters on [0, 1]^d:
# lengthscale bounds, LogNormal MAP prior and observation noise variance.
_GP_LS_MIN = 0.08
_GP_LS_MAX = 2.0
_GP_LS_PRIOR_MU = math.log(0.35)
_GP_LS_PRIOR_W = 0.5
_GP_NOISE_VAR = 0.02


class StrategySearcher(object):
    """抽象基类：ask() -> params dict; tell(params, score)。"""
    name = "base"

    def __init__(self, strategy_spec, budget=30, seed=0):
        self.strategy = strategy_spec
        self.names = list(strategy_spec.names)
        self.dim = strategy_spec.dim
        self.bounds = np.array(strategy_spec.bounds, dtype=float)
        self.lo = self.bounds[:, 0]
        self.hi = self.bounds[:, 1]
        self.budget = int(budget)
        self.seed = int(seed)

    def to_unit(self, p):
        return np.array([(float(p[n]) - self.lo[i]) / max(self.hi[i] - self.lo[i], 1e-12)
                         for i, n in enumerate(self.names)], dtype=float)

    def from_unit(self, u):
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        return {n: float(self.lo[i] + u[i] * (self.hi[i] - self.lo[i]))
                for i, n in enumerate(self.names)}


def lhs(n, d, rng):
    """Latin Hypercube 采样，返回 (n, d) in [0, 1]。"""
    n = int(n)
    d = int(d)
    if n < 0:
        n = 0
    if d < 0:
        d = 0
    out = np.empty((n, d), dtype=float)
    if n == 0 or d == 0:
        return out
    for j in range(d):
        perm = rng.permutation(n)
        out[:, j] = (perm.astype(float) + rng.random(n)) / float(n)
    return out


# ----------------------------------------------------------------------
# 随机 / LHS 搜索
# ----------------------------------------------------------------------
class RandomSearcher(StrategySearcher):
    name = "random"

    def __init__(self, strategy_spec, budget=30, seed=0):
        super(RandomSearcher, self).__init__(strategy_spec, budget=budget, seed=seed)
        self.rng = np.random.default_rng(self.seed)
        self.pts = lhs(max(0, self.budget), self.dim, self.rng)
        self.i = 0

    def ask(self):
        if self.i < len(self.pts):
            u = self.pts[self.i]
        else:
            u = self.rng.random(self.dim)
        self.i += 1
        return self.from_unit(u)

    def tell(self, params, score):
        return None


# ----------------------------------------------------------------------
# GP-EI (Matérn 5/2, ARD)
# ----------------------------------------------------------------------
def _safe_cholesky(K):
    """Cholesky 分解；失败时逐步加大对角抖动，保证任意 dim / 重复点下数值稳健。"""
    K = np.asarray(K, dtype=float)
    n = K.shape[0]
    eye = np.eye(n)
    jitter = 1e-8
    for _ in range(8):
        try:
            return np.linalg.cholesky(K + jitter * eye)
        except np.linalg.LinAlgError:
            jitter *= 10.0
    return np.linalg.cholesky(K + 1e-1 * eye)


def _norm_cdf(x):
    try:
        from scipy.stats import norm
        return norm.cdf(x)
    except Exception:
        x = np.asarray(x, dtype=float)
        erf = np.vectorize(math.erf, otypes=[float])
        return 0.5 * (1.0 + erf(x / math.sqrt(2.0)))


def _norm_pdf(x):
    try:
        from scipy.stats import norm
        return norm.pdf(x)
    except Exception:
        x = np.asarray(x, dtype=float)
        return np.exp(-0.5 * x * x) / math.sqrt(2.0 * math.pi)


class BOSearcher(StrategySearcher):
    """GP-EI：归一化空间 [0,1]^d + ARD Matérn-5/2 核 + Expected Improvement。"""
    name = "bo"

    def __init__(self, strategy_spec, budget=30, seed=0, n_init=6,
                 init_points=None, warm_observations=None, constrained=False,
                 prior_prefs=None, prior_weight=0.6, prior_decay=0.25):
        super(BOSearcher, self).__init__(strategy_spec, budget=budget, seed=seed)
        self.rng = np.random.default_rng(self.seed)
        # cBO / EIC 模式（Gelbart et al., UAI 2014）：安全 GP 与性能 GP 分离
        self.constrained = bool(constrained)
        # Prior-LGBO（Day 3）：可选的可衰减 GP 先验均值偏置；默认关闭，
        # 完全向后兼容。先验只移动后验均值，绝不修改协方差核 / 安全 GP。
        self.prior_prefs = dict(prior_prefs) if isinstance(prior_prefs, dict) else None
        try:
            self.prior_weight = float(prior_weight)
        except (TypeError, ValueError):
            self.prior_weight = 0.0
        if not math.isfinite(self.prior_weight):
            self.prior_weight = 0.0
        try:
            self.prior_decay = float(prior_decay)
        except (TypeError, ValueError):
            self.prior_decay = 0.0
        if not math.isfinite(self.prior_decay):
            self.prior_decay = 0.0
        self._prior_disabled = False
        self._prior_n_obs_override = None
        budget_i = max(0, int(self.budget))

        # 可选暖启动点：先按策略约束裁剪，再映射到单位空间；不消耗随机数，
        # 因而 init_points=None/[] 时与原 LHS 初始化完全一致。
        warm_u = []
        if init_points is not None:
            try:
                init_iter = iter(init_points)
            except TypeError:
                init_iter = iter(())
            for p in init_iter:
                if len(warm_u) >= budget_i:
                    break
                if not isinstance(p, dict):
                    continue
                try:
                    clipped = self.strategy.clip(p)
                    warm_u.append(np.asarray(self.to_unit(clipped),
                                             dtype=float))
                except Exception:
                    continue

        if budget_i > 0:
            base_init = max(1, int(n_init))
            self.n_init = min(max(base_init, len(warm_u)), budget_i)
            rem = max(0, self.n_init - len(warm_u))
            if warm_u and rem > 0:
                self.probe = np.vstack([
                    np.asarray(warm_u[:self.n_init], dtype=float),
                    lhs(rem, self.dim, self.rng),
                ])
            elif warm_u:
                self.probe = np.asarray(warm_u[:self.n_init], dtype=float)
            else:
                self.probe = lhs(self.n_init, self.dim, self.rng)
        else:
            self.n_init = 0
            self.probe = lhs(self.n_init, self.dim, self.rng)
        self._n_warm = int(len(warm_u))
        self.X = []
        self.y = []
        # 安全/性能解耦记账：safe_flags 为 1.0/0.0，perf_scores 为剔除碰撞
        # 跳变后的干净性能分（安全点的分数即总分）。
        self.safe_flags = []
        self.perf_scores = []
        self.last_debug = {}
        # 可选的已评估观测：只登记合法 (params, score)，不消耗随机数。
        if warm_observations is not None:
            try:
                obs_iter = iter(warm_observations)
            except TypeError:
                obs_iter = iter(())
            for obs in obs_iter:
                if not isinstance(obs, (list, tuple)):
                    continue
                if len(obs) == 2:
                    p, score = obs
                    is_safe = None
                elif len(obs) >= 3:
                    p, score, is_safe = obs[0], obs[1], obs[2]
                else:
                    continue
                if not isinstance(p, dict):
                    continue
                try:
                    score = float(score)
                except (TypeError, ValueError):
                    continue
                if not math.isfinite(score):
                    continue
                try:
                    self.tell(p, score, is_safe=is_safe)
                except Exception:
                    continue

        # 只有暖观测、没有待评估 init_points 时直接跳过 LHS 初始设计，
        # 让第一次 ask() 立刻进入 GP-EI。
        if len(self.X) > 0 and not warm_u:
            self.n_init = 0
            self.probe = lhs(0, self.dim, self.rng)

        self.i = 0
        # log-lengthscale 初值：归一化空间里 0.3 是常用的中等尺度
        self.ls = np.full(max(1, self.dim), 0.3, dtype=float)

    # -- Prior-LGBO 先验均值偏置 ---------------------------------------
    _PRIOR_BIN_CENTERS = {
        "low": 1.0 / 6.0,
        "mid": 0.5,
        "high": 5.0 / 6.0,
    }
    _PRIOR_SIGMA = 0.22

    def _valid_prior_dims(self):
        """Return ``(dim_index, center, confidence)`` for valid preferences."""
        out = []
        prefs = self.prior_prefs
        if not isinstance(prefs, dict):
            return out
        for j, name in enumerate(self.names):
            pref = prefs.get(name)
            if not isinstance(pref, dict):
                continue
            bin_name = pref.get("bin")
            if not isinstance(bin_name, str):
                continue
            bin_name = bin_name.strip()
            center = self._PRIOR_BIN_CENTERS.get(bin_name)
            if center is None:
                continue
            try:
                conf = float(pref.get("confidence"))
            except (TypeError, ValueError):
                continue
            if not math.isfinite(conf) or conf <= 0.0:
                continue
            out.append((int(j), float(center), float(conf)))
        return out

    def _prior_weight_effective(self, n_obs):
        """Decayed prior weight ``w(n) = w0 / (1 + gamma * n)``."""
        try:
            w0 = float(self.prior_weight)
            gamma = float(self.prior_decay)
            n = float(0.0 if n_obs is None else n_obs)
        except (TypeError, ValueError):
            return 0.0
        if not (math.isfinite(w0) and math.isfinite(gamma)
                and math.isfinite(n)):
            return 0.0
        if w0 <= 0.0:
            return 0.0
        if n < 0.0:
            n = 0.0
        denom = 1.0 + gamma * n
        if not math.isfinite(denom) or denom <= 0.0:
            return 0.0
        w_eff = w0 / denom
        if not math.isfinite(w_eff) or w_eff <= 0.0:
            return 0.0
        return float(w_eff)

    def _effective_prior_weight(self, n_obs):
        """Return effective prior weight, or 0.0 when no valid prior exists."""
        if not self._valid_prior_dims():
            return 0.0
        return self._prior_weight_effective(n_obs)

    def _prior_mean(self, U, n_obs):
        """Prior mean bias on normalized candidates ``U`` in ``[0, 1]^d``.

        Each valid preferred dimension contributes a Gaussian bump around the
        bin center, scaled by its confidence; the mean over valid dimensions
        is multiplied by ``-w_eff`` because the optimizer minimizes scores.
        """
        U = np.asarray(U, dtype=float)
        if U.ndim == 1:
            U = U.reshape(1, -1)
        if U.ndim != 2:
            return np.zeros(0, dtype=float)
        zero = np.zeros(U.shape[0], dtype=float)
        dims = self._valid_prior_dims()
        w_eff = self._prior_weight_effective(n_obs)
        if (U.shape[0] == 0 or U.shape[1] == 0
                or not dims or w_eff <= 0.0):
            return zero
        sigma = self._PRIOR_SIGMA
        g_sum = np.zeros(U.shape[0], dtype=float)
        n_used = 0
        for j, center, conf in dims:
            if j >= U.shape[1]:
                continue
            uj = U[:, j]
            bump = conf * np.exp(-0.5 * ((uj - center) / sigma) ** 2)
            g_sum = g_sum + bump
            n_used += 1
        if n_used <= 0:
            return zero
        g_bar = g_sum / float(n_used)
        out = -w_eff * g_bar
        out = np.where(np.isfinite(out), out, 0.0)
        return out

    def _prior_debug_fields(self, Xs, idx, n_obs, applied=True):
        """Build the ``last_debug`` fields describing the active prior bias."""
        w_eff = self._effective_prior_weight(n_obs)
        shift = 0.0
        if applied and w_eff > 0.0 and Xs is not None and idx is not None:
            try:
                m0 = self._prior_mean(Xs, n_obs)
                if m0.size > 0:
                    shift = float(m0[int(idx)])
            except Exception:
                shift = 0.0
        if not math.isfinite(shift):
            shift = 0.0
        if not math.isfinite(w_eff):
            w_eff = 0.0
        return {
            "prior_weight_eff": float(w_eff),
            "prior_mean_shift": float(shift),
        }

    # -- 公共接口 ------------------------------------------------------
    def _extra_unit_candidates(self, extra_candidates):
        """Map optional LLM parameter dicts into finite unit vectors."""
        empty = np.empty((0, max(1, self.dim)), dtype=float)
        if extra_candidates is None:
            return empty
        try:
            iterator = iter(extra_candidates)
        except TypeError:
            return empty
        rows = []
        for p in iterator:
            if not isinstance(p, dict):
                continue
            try:
                vec = np.asarray(self.to_unit(self.strategy.clip(p)),
                                 dtype=float)
            except Exception:
                continue
            if vec.shape != (self.dim,) or not np.all(np.isfinite(vec)):
                continue
            rows.append(vec)
        if not rows:
            return empty
        return np.vstack(rows)

    def ask(self, extra_candidates=None):
        if self.i < self.n_init:
            self.last_debug = {
                "phase": "warm_init" if self.i < self._n_warm else "lhs_init",
                "n_obs": len(self.X),
                "n_safe": int(sum(self.safe_flags)),
                "picked_source": "init",
                "n_llm_cand": 0,
            }
            self.last_debug.update(self._prior_debug_fields(
                None, None, len(self.X), applied=False))
            u = self.probe[self.i]
            self.i += 1
            return self.from_unit(u)

        self.i += 1
        if not self.X:
            self.last_debug = {
                "phase": "gp_ei",
                "n_obs": 0,
                "n_safe": 0,
                "n_llm_cand": 0,
                "picked_source": "random",
                "llm_best_acq": None,
                "rand_best_acq": None,
            }
            self.last_debug.update(self._prior_debug_fields(
                None, None, 0, applied=False))
            return self.from_unit(self.rng.random(self.dim))

        X = np.asarray(self.X, dtype=float)
        y = np.asarray(self.y, dtype=float)

        llm_u = self._extra_unit_candidates(extra_candidates)
        n_llm_cand = int(llm_u.shape[0])
        rand_cand = self.rng.random((2000, max(1, self.dim)))
        if n_llm_cand > 0:
            cand = np.vstack([llm_u, rand_cand])
        else:
            cand = rand_cand

        if not self.constrained:
            # ---- 原始 GP-EI（无约束，保持行为逐字不变）----
            mu = float(y.mean())
            sd = float(y.std()) + 1e-9
            yn = (y - mu) / sd

            self._fit(X, yn)
            m, s = self._predict(X, yn, cand)

            best = float(yn.min())
            xi = 0.01
            z = (best - m - xi) / (s + 1e-9)
            ei = (best - m - xi) * _norm_cdf(z) + s * _norm_pdf(z)
            ei = np.where(np.isfinite(ei), ei, -np.inf)
            acq = ei
            idx = int(np.argmax(acq))
            u = cand[idx]

            self.last_debug = {
                "phase": "gp_ei",
                "pred_mean": float(m[idx]),
                "pred_std": float(s[idx]),
                "ei": float(ei[idx]),
                "ls_mean": float(np.mean(self.ls)),
                "n_obs": len(self.X),
                "n_safe": int(sum(self.safe_flags)),
                "n_llm_cand": int(n_llm_cand),
                "picked_source": (
                    "llm" if (n_llm_cand > 0 and idx < n_llm_cand)
                    else "random"),
                "llm_best_acq": (
                    float(np.max(acq[:n_llm_cand]))
                    if n_llm_cand > 0 else None),
                "rand_best_acq": (
                    float(np.max(acq[n_llm_cand:]))
                    if cand.shape[0] > n_llm_cand else None),
            }
            self.last_debug.update(self._prior_debug_fields(
                cand, idx, len(X), applied=True))

            # 避免 EI 选到已评估点（重复点会让 GP 方差塌缩，浪费预算）
            if X.size:
                d2 = np.sum((X - u) ** 2, axis=1)
                if float(np.min(d2)) < 1e-12:
                    u = self.rng.random(max(1, self.dim))
            return self.from_unit(u)

        # ---- cBO / EIC（Gelbart et al., UAI 2014）----
        z_safe = np.ones(X.shape[0], dtype=float)
        n_flag = min(len(self.safe_flags), X.shape[0])
        if n_flag:
            z_safe[:n_flag] = np.asarray(self.safe_flags[:n_flag], dtype=float)
        y_perf = np.asarray(self.perf_scores, dtype=float)
        if y_perf.shape[0] != X.shape[0]:
            # 兼容只填 X/y 的外部调用：退化为用总分当性能分
            y_perf = y.copy()

        # 1) 安全 GP：对 0/1 安全标记做软分类，得到候选点的 p_safe
        # 安全 GP 绝不施加性能先验偏置（只偏置性能 GP 的后验均值）。
        self._fit(X, z_safe)
        self._prior_disabled = True
        try:
            mc, sc = self._predict(X, z_safe, cand)
        finally:
            self._prior_disabled = False
        p_safe = np.clip(_norm_cdf((mc - 0.5) / (sc + 1e-6)), 1e-4, 1.0)

        idx_safe = [k for k, sf in enumerate(self.safe_flags)
                    if float(sf) > 0.5]

        if len(idx_safe) >= 2:
            # 2) 性能 GP 只吃安全点：碰撞点的惩罚分绝不进入性能模型
            Xs = X[idx_safe]
            ys = y_perf[idx_safe]
            mu = float(ys.mean())
            sd = float(ys.std()) + 1e-9
            yn = (ys - mu) / sd

            self._fit(Xs, yn)
            self._prior_n_obs_override = len(self.X)
            try:
                m, s = self._predict(Xs, yn, cand)
            finally:
                self._prior_n_obs_override = None

            best = float(yn.min())
            xi = 0.01
            z = (best - m - xi) / (s + 1e-9)
            ei = (best - m - xi) * _norm_cdf(z) + s * _norm_pdf(z)
            ei = np.where(np.isfinite(ei), ei, -np.inf)
            eic = ei * p_safe
            eic = np.where(np.isfinite(eic), eic, -np.inf)
            acq = eic
            idx = int(np.argmax(acq))
            u = cand[idx]

            self.last_debug = {
                "phase": "gp_eic",
                "pred_mean": float(m[idx]),
                "pred_std": float(s[idx]),
                "p_safe": float(p_safe[idx]),
                "ei": float(ei[idx]),
                "eic": float(eic[idx]),
                "ls_mean": float(np.mean(self.ls)),
                "n_obs": len(self.X),
                "n_safe": len(idx_safe),
            }
            self.last_debug.update(self._prior_debug_fields(
                cand, idx, len(self.X), applied=True))
        elif len(idx_safe) == 1:
            # 3) 仅一个安全点：全部性能分在 p90 截尾后拟合，避开长尺度爆掉
            p90 = float(np.percentile(y_perf, 90)) if y_perf.size else 0.0
            yn_clipped = np.minimum(y_perf, p90)
            mu = float(yn_clipped.mean())
            sd = float(yn_clipped.std()) + 1e-9
            yn = (yn_clipped - mu) / sd

            self._fit(X, yn)
            self._prior_n_obs_override = len(self.X)
            try:
                m, s = self._predict(X, yn, cand)
            finally:
                self._prior_n_obs_override = None

            best = float(yn.min())
            xi = 0.01
            z = (best - m - xi) / (s + 1e-9)
            ei = (best - m - xi) * _norm_cdf(z) + s * _norm_pdf(z)
            ei = np.where(np.isfinite(ei), ei, -np.inf)
            eic = ei * p_safe
            eic = np.where(np.isfinite(eic), eic, -np.inf)
            acq = eic
            idx = int(np.argmax(acq))
            u = cand[idx]

            self.last_debug = {
                "phase": "gp_eic",
                "pred_mean": float(m[idx]),
                "pred_std": float(s[idx]),
                "p_safe": float(p_safe[idx]),
                "ei": float(ei[idx]),
                "eic": float(eic[idx]),
                "ls_mean": float(np.mean(self.ls)),
                "n_obs": len(self.X),
                "n_safe": 1,
            }
            self.last_debug.update(self._prior_debug_fields(
                cand, idx, len(X), applied=True))
        else:
            # 4) 还没有任何安全点：纯可行性搜索（少量方差奖励鼓励安全探索）
            feas = p_safe + 0.1 * sc
            feas = np.where(np.isfinite(feas), feas, -np.inf)
            acq = feas
            idx = int(np.argmax(acq))
            u = cand[idx]

            self.last_debug = {
                "phase": "gp_feas",
                "pred_mean": float(mc[idx]),
                "pred_std": float(sc[idx]),
                "p_safe": float(p_safe[idx]),
                "ei": 0.0,
                "eic": float(feas[idx]),
                "ls_mean": float(np.mean(self.ls)),
                "n_obs": len(self.X),
                "n_safe": 0,
            }
            self.last_debug.update(self._prior_debug_fields(
                cand, idx, len(X), applied=False))

        self.last_debug.update({
            "n_llm_cand": int(n_llm_cand),
            "picked_source": (
                "llm" if (n_llm_cand > 0 and idx < n_llm_cand)
                else "random"),
            "llm_best_acq": (
                float(np.max(acq[:n_llm_cand]))
                if n_llm_cand > 0 else None),
            "rand_best_acq": (
                float(np.max(acq[n_llm_cand:]))
                if cand.shape[0] > n_llm_cand else None),
        })

        # 避免选到已评估点（重复点会让 GP 方差塌缩，浪费预算）
        if X.size:
            d2 = np.sum((X - u) ** 2, axis=1)
            if float(np.min(d2)) < 1e-12:
                u = self.rng.random(max(1, self.dim))
        return self.from_unit(u)

    def tell(self, params, score, is_safe=None, perf_score=None):
        if not isinstance(params, dict):
            params = {}
        p = self.strategy.clip(params)
        try:
            s = float(score)
        except (TypeError, ValueError):
            s = 1e12
        if not math.isfinite(s):
            s = 1e12
        if is_safe is None:
            # 向后兼容：得分未达到惩罚量级即视为安全
            inferred_safe = bool(s < 1e9)
        else:
            inferred_safe = bool(is_safe)
        try:
            perf = float(perf_score if perf_score is not None else s)
        except (TypeError, ValueError):
            perf = s
        if not math.isfinite(perf):
            perf = s
        self.X.append(self.to_unit(p))
        self.y.append(s)
        self.safe_flags.append(1.0 if inferred_safe else 0.0)
        self.perf_scores.append(float(perf))

    # -- GP ------------------------------------------------------------
    @staticmethod
    def _matern52(A, B, ls):
        ra = np.asarray(A, dtype=float)[:, None, :] / ls
        rb = np.asarray(B, dtype=float)[None, :, :] / ls
        d = np.sqrt(np.maximum(np.sum((ra - rb) ** 2, axis=2), 0.0))
        return (1.0 + np.sqrt(5.0) * d + (5.0 / 3.0) * d * d) * \
            np.exp(-np.sqrt(5.0) * d)

    def _fit(self, X, y):
        try:
            from scipy.optimize import minimize
        except Exception:
            # 没有 scipy 时保留初始 lengthscale，EI 仍可工作
            return

        d = max(1, int(self.dim))

        log_ls_min = math.log(_GP_LS_MIN)
        log_ls_max = math.log(_GP_LS_MAX)

        def nll(logls):
            logls_clipped = np.clip(np.asarray(logls, dtype=float),
                                    log_ls_min, log_ls_max)
            ls = np.exp(logls_clipped)
            K = self._matern52(X, X, ls) + _GP_NOISE_VAR * np.eye(X.shape[0])
            try:
                L = _safe_cholesky(K)
            except np.linalg.LinAlgError:
                return 1e6
            try:
                a = np.linalg.solve(L, y)
            except np.linalg.LinAlgError:
                return 1e6
            if not np.all(np.isfinite(a)):
                return 1e6
            prior = _GP_LS_PRIOR_W * float(
                np.sum((logls_clipped - _GP_LS_PRIOR_MU) ** 2))
            return float(0.5 * np.dot(a, a) +
                         np.sum(np.log(np.diag(L))) + prior)

        x0 = np.log(np.clip(self.ls, _GP_LS_MIN, _GP_LS_MAX))
        bounds = [(log_ls_min, log_ls_max)] * d
        try:
            r = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 60})
        except Exception:
            return
        if r is not None and getattr(r, "x", None) is not None:
            x = np.asarray(r.x, dtype=float)
            if np.all(np.isfinite(x)):
                self.ls = np.clip(np.exp(np.clip(x, log_ls_min, log_ls_max)),
                                  _GP_LS_MIN, _GP_LS_MAX)

    def _predict(self, X, y, Xs, n_obs_prior=None):
        """GP posterior prediction with optional Prior-LGBO mean bias.

        When a valid ``prior_prefs`` is configured, the GP is fitted on the
        residual ``y - m0(X)`` and the prior mean ``m0(Xs)`` is added back.
        The posterior standard deviation ``s`` (and the covariance kernel) is
        computed exactly as in the un-biased GP, so it is unchanged.
        """
        X = np.asarray(X, dtype=float)
        y = np.asarray(y, dtype=float)
        Xs = np.asarray(Xs, dtype=float)
        if n_obs_prior is None:
            override = getattr(self, "_prior_n_obs_override", None)
            if override is not None:
                n_obs = int(override)
            else:
                n_obs = int(X.shape[0]) if X.ndim >= 1 else 0
        else:
            try:
                n_obs = int(n_obs_prior)
            except (TypeError, ValueError):
                n_obs = int(X.shape[0]) if X.ndim >= 1 else 0
        if (not self._prior_disabled) and self._effective_prior_weight(
                n_obs) > 0.0:
            m0_X = self._prior_mean(X, n_obs)
            m0_Xs = self._prior_mean(Xs, n_obs)
            m_res, s = self._predict_gp(X, y - m0_X, Xs)
            return m0_Xs + m_res, s
        return self._predict_gp(X, y, Xs)

    def _predict_gp(self, X, y, Xs):
        ls = np.clip(np.asarray(self.ls, dtype=float),
                     _GP_LS_MIN, _GP_LS_MAX)
        K = self._matern52(X, X, ls) + _GP_NOISE_VAR * np.eye(X.shape[0])
        L = _safe_cholesky(K)
        Ks = self._matern52(X, Xs, ls)
        # Matérn 5/2 在自身距离 0 处恒为 1，直接构造对角线，避免 n×n×d 大数组
        Kss = np.ones(Xs.shape[0], dtype=float) + 1e-6
        alpha = np.linalg.solve(L.T, np.linalg.solve(L, y))
        v = np.linalg.solve(L, Ks)
        m = Ks.T.dot(alpha)
        s = np.sqrt(np.maximum(Kss - np.sum(v * v, axis=0), 1e-12))
        return m, s


# ----------------------------------------------------------------------
# 策略优化入口
# ----------------------------------------------------------------------
_NUM_METRICS = ("capture_time", "min_pair_dist", "sector_gap", "path_length",
                "collision_steps", "thrust_peak", "turn_time")
_EXTRA_NUM_METRICS = ("sectors_max", "mean_dist_end", "decisions",
                      "min_target_dist", "target_collision_steps")


def _aggregate_rollouts(rows):
    """聚合 eval_seeds 的 rollout：captured=all，其余数值=均值。"""
    if not rows:
        return {}
    agg = {"captured": all(bool(r.get("captured", False)) for r in rows)}
    for metric in _NUM_METRICS + _EXTRA_NUM_METRICS:
        vals = []
        for r in rows:
            try:
                v = float(r.get(metric, 0.0))
            except (TypeError, ValueError):
                v = 0.0
            if not math.isfinite(v):
                v = 0.0
            vals.append(v)
        agg[metric] = float(sum(vals) / float(len(vals)))
    for key in ("strategy", "fidelity", "executor"):
        if key in rows[0]:
            agg[key] = rows[0][key]

    # ---- 轨迹级物理失败诊断聚合（不改变已有字段） ----
    def _diag_values(metric):
        out = []
        for r in rows:
            try:
                v = float(r.get(metric, 0.0))
            except (TypeError, ValueError):
                v = 0.0
            if not math.isfinite(v):
                v = 0.0
            out.append(v)
        return out

    def _diag_mean(vals):
        return float(sum(vals) / float(len(vals))) if vals else 0.0

    slip_values = _diag_values("max_sideslip_deg")
    agg["max_sideslip_deg"] = float(max(slip_values)) if slip_values else 0.0
    for metric in ("min_dist_t", "min_dist_speed",
                   "min_dist_sideslip_deg"):
        agg[metric] = _diag_mean(_diag_values(metric))

    collided_rows = []
    for r in rows:
        try:
            coll = float(r.get("collision_steps", 0.0))
        except (TypeError, ValueError):
            coll = 0.0
        try:
            first_t = float(r.get("first_collision_t", -1.0))
        except (TypeError, ValueError):
            first_t = -1.0
        ctype = str(r.get("collision_type", "none") or "none")
        if coll > 0.0 or first_t >= 0.0 or ctype in (
                "usv_usv", "usv_target", "both"):
            collided_rows.append(r)

    for metric in ("first_collision_speed",
                   "first_collision_sideslip_deg"):
        if collided_rows:
            vals = []
            for r in collided_rows:
                try:
                    v = float(r.get(metric, 0.0))
                except (TypeError, ValueError):
                    v = 0.0
                if not math.isfinite(v):
                    v = 0.0
                vals.append(v)
            agg[metric] = _diag_mean(vals)
        else:
            agg[metric] = 0.0

    collision_times = []
    for r in rows:
        try:
            first_t = float(r.get("first_collision_t", -1.0))
        except (TypeError, ValueError):
            first_t = -1.0
        if math.isfinite(first_t) and first_t >= 0.0:
            collision_times.append(first_t)
    agg["first_collision_t"] = (
        float(min(collision_times)) if collision_times else -1.0)

    saw_usv_usv = False
    saw_usv_target = False
    for r in rows:
        ctype = str(r.get("collision_type", "none") or "none")
        if ctype in ("usv_usv", "both"):
            saw_usv_usv = True
        if ctype in ("usv_target", "both"):
            saw_usv_target = True
    if saw_usv_usv and saw_usv_target:
        agg["collision_type"] = "both"
    elif saw_usv_usv:
        agg["collision_type"] = "usv_usv"
    elif saw_usv_target:
        agg["collision_type"] = "usv_target"
    else:
        agg["collision_type"] = "none"
    return agg


def _metrics_safe(metrics):
    """True when a rollout is captured and collision-free (cBO safety label)."""
    if not isinstance(metrics, dict):
        return False
    if not bool(metrics.get("captured", False)):
        return False
    try:
        coll = float(metrics.get("collision_steps", 0.0))
    except (TypeError, ValueError):
        return False
    return bool(math.isfinite(coll) and coll <= 0.0)


def _tell_searcher(srch, params, score, metrics=None):
    """Feed one observation, passing the cBO safety label when supported."""
    is_safe = _metrics_safe(metrics) if metrics is not None else None
    try:
        srch.tell(params, score, is_safe=is_safe)
    except TypeError:
        srch.tell(params, score)


def compute_adaptive_prior_weight(calib, scenario, strategy_name,
                                  fidelity="B2", base_weight=0.6):
    """Adaptive Prior-LGBO prior weight from offline safe rate and fidelity.

    Healthy calibrated strategies (``safe_rate >= 0.35``) under B2 keep the
    full ``base_weight``; low-safety strategies shrink toward 25% of it, and
    noisy B3 runs receive an additional 0.30 factor.  Returns a finite float
    clipped to ``[0.0, base_weight]`` (rounded to 4 decimals).
    """
    default_safe_rate = 0.35
    safe_rate = default_safe_rate
    if isinstance(calib, dict) and calib:
        profile = None
        try:
            from . import prior_distiller
            profile = prior_distiller.distill_strategy_profile(
                calib, scenario, strategy_name)
        except Exception:
            profile = None
        profile_used = False
        if isinstance(profile, dict):
            try:
                rate = float(profile.get("safe_rate"))
            except (TypeError, ValueError):
                rate = None
            if rate is not None and math.isfinite(rate):
                n_total_raw = profile.get("n_total")
                if n_total_raw is None:
                    profile_used = True
                else:
                    try:
                        profile_used = int(n_total_raw) > 0
                    except (TypeError, ValueError):
                        profile_used = True
                if profile_used:
                    safe_rate = max(0.0, min(1.0, rate))
        if not profile_used:
            # Safe fallback: read feasible_samples directly.
            try:
                by_scenario = calib.get("by_scenario")
                block = (by_scenario.get(str(scenario))
                         if isinstance(by_scenario, dict) else None)
                rows = (block.get("feasible_samples")
                        if isinstance(block, dict) else None)
                if isinstance(rows, (list, tuple)):
                    matching = [
                        row for row in rows
                        if isinstance(row, dict)
                        and str(row.get("strategy")) == str(strategy_name)
                    ]
                    if matching:
                        n_safe = 0
                        for row in matching:
                            try:
                                coll = float(row.get(
                                    "collision_steps", 0.0))
                            except (TypeError, ValueError):
                                coll = float("nan")
                            if math.isfinite(coll) and coll <= 0.0:
                                n_safe += 1
                        safe_rate = (
                            float(n_safe) / float(len(matching)))
            except Exception:
                safe_rate = default_safe_rate
    try:
        base = float(base_weight)
    except (TypeError, ValueError):
        base = 0.6
    if not math.isfinite(base):
        base = 0.6
    if base < 0.0:
        base = 0.0
    try:
        rate_v = float(safe_rate)
    except (TypeError, ValueError):
        rate_v = default_safe_rate
    if not math.isfinite(rate_v):
        rate_v = default_safe_rate
    safe_scale = min(1.0, max(0.25, rate_v / 0.35))
    fid_scale = 0.30 if str(fidelity).upper() == "B3" else 1.0
    w = float(base) * safe_scale * fid_scale
    if not math.isfinite(w):
        w = 0.0
    w = max(0.0, min(base, w))
    return float(round(w, 4))


def optimize_strategy(strategy_name, scenario, score_fn, fidelity="B2",
                      executor="ideal", searcher="bo", budget=30,
                      search_seed=0, eval_seeds=(0,), ctrl_params=None,
                      early_stop_fn=None, racing=True, init_points=None,
                      n_init=None, warm_observations=None,
                      candidate_proposer=None,
                      prior_prefs=None, prior_weight=0.6, prior_decay=0.25):
    """在指定策略族上优化参数。

    racing=True 且 eval_seeds 多于 1 个时启用"首种子竞速早剪枝"：
    先只仿真 seeds[0]，若其单种子得分已显著劣于当前最优（或丢失捕获），
    直接跳过剩余种子并把惩罚分数喂给搜索器，降低无效多种子仿真开销。

    n_init 仅对 BO 生效：None 时沿用 BOSearcher 的默认初始化点数；显式给定时
    以 int(n_init) 作为 GP 初始设计点数（预算很小时可强制尽早进入 EI）。

    warm_observations 仅对 BO 生效：可选的可迭代 (params, score) 观测；提供后
    作为已评估点注入 GP。若同时没有待评估的 init_points，则跳过 LHS 初始设计，
    第一次 ask() 即运行 GP-EI。三元组 (params, score, is_safe) 可显式给出 cBO
    安全标签，避免把碰撞点误判为安全点。

    candidate_proposer 仅对 BO 生效：可选的 callable(history) -> 候选参数
    dict 可迭代对象；在初始探测点耗尽后的 GP 阶段，每步把它提供的候选点
    拼接到随机候选池前供 EI/EIC/feas 采集函数筛选。

    searcher="cbo"（或 "eic"）启用约束 BO：安全 GP 与只吃安全点的性能 GP 分离；
    每条 history 记录附带当步的 ``bo_debug``（phase / p_safe / ei / eic / ls_mean）。

    返回 dict:
      {
        "strategy": str,
        "searcher": str,
        "best_params": dict,
        "best_score": float,
        "best_metrics": dict,   # 按 eval_seeds 聚合后的指标
        "n_evals": int,
        "history": list[dict],
      }
    """
    # 延迟导入，避免 solver 在 import 阶段就把 sim_core 仿真挂起来
    from . import sim_env
    from . import strategies

    st = strategies.get_strategy(strategy_name)
    budget = max(0, int(budget))

    mode = str(searcher).lower()
    # "cbo" / "eic" -> constrained BO (Gelbart et al.): separate safety GP and
    # a performance GP that only sees safe points.  "bo" stays unconstrained.
    constrained = mode in ("cbo", "eic")
    if mode == "random":
        srch = RandomSearcher(st, budget=budget, seed=search_seed)
    else:
        bo_kwargs = {
            "init_points": init_points,
            "warm_observations": warm_observations,
            "constrained": bool(constrained),
            "prior_prefs": prior_prefs,
            "prior_weight": prior_weight,
            "prior_decay": prior_decay,
        }
        if n_init is not None:
            bo_kwargs["n_init"] = int(n_init)
        srch = BOSearcher(st, budget=budget, seed=search_seed, **bo_kwargs)

    seeds = tuple(int(s) for s in (eval_seeds or (search_seed,)))
    if not seeds:
        seeds = (int(search_seed),)

    best_params = st.clip(st.default())
    best_score = float("inf")
    best_metrics = {}
    history = []
    n_evals = 0

    for it in range(budget):
        if (callable(candidate_proposer)
                and isinstance(srch, BOSearcher)
                and srch.i >= len(srch.probe)):
            try:
                extra = candidate_proposer(history)
            except Exception:
                extra = None
            params = st.clip(srch.ask(extra_candidates=extra))
        else:
            params = st.clip(srch.ask())
        # Snapshot the searcher diagnostics for the point *about to be* evaluated.
        bo_debug = dict(getattr(srch, "last_debug", {}) or {})

        rows = []
        if bool(racing) and len(seeds) > 1 and math.isfinite(best_score):
            # ---- 首种子竞速：先看 seeds[0]，明显更差则早剪枝 ----
            r0 = sim_env.rollout(
                scenario, seeds[0], params, strategy=strategy_name,
                fidelity=fidelity, executor=executor, ctrl_params=ctrl_params)
            m0 = _aggregate_rollouts([r0])
            try:
                sc0 = float(score_fn(m0))
            except Exception:
                sc0 = 1e12
            if not math.isfinite(sc0):
                sc0 = 1e12

            capture_regress = (bool(best_metrics.get("captured", False))
                               and not bool(r0.get("captured", False)))
            if sc0 > float(best_score) * 1.45 + 2.0 or capture_regress:
                # 惩罚分数：保证该坏点在 GP 中排名靠后，不干扰最优解搜索
                sc_pen = max(float(sc0),
                             float(best_score) * 1.45 + 2.0)
                _tell_searcher(srch, params, sc_pen, metrics=m0)
                n_evals += 1
                history.append({
                    "iteration": it,
                    "params": dict(params),
                    "score": float(sc_pen),
                    "metrics": m0,
                    "seeds": list(seeds),
                    "racing_pruned": True,
                    "bo_debug": dict(bo_debug),
                })
                continue

            # 首种子不差：复用 r0，再补齐其余种子
            rows = [r0]
            for seed in seeds[1:]:
                rows.append(sim_env.rollout(
                    scenario, seed, params, strategy=strategy_name,
                    fidelity=fidelity, executor=executor, ctrl_params=ctrl_params))
        else:
            for seed in seeds:
                rows.append(sim_env.rollout(
                    scenario, seed, params, strategy=strategy_name,
                    fidelity=fidelity, executor=executor, ctrl_params=ctrl_params))
        metrics = _aggregate_rollouts(rows)

        try:
            sc = float(score_fn(metrics))
        except Exception:
            sc = 1e12
        if not math.isfinite(sc):
            sc = 1e12

        _tell_searcher(srch, params, sc, metrics=metrics)
        n_evals += 1

        history.append({
            "iteration": it,
            "params": dict(params),
            "score": float(sc),
            "metrics": metrics,
            "seeds": list(seeds),
            "bo_debug": dict(bo_debug),
        })

        if sc < best_score:
            best_score = float(sc)
            best_params = dict(params)
            best_metrics = metrics

        if early_stop_fn is not None:
            try:
                stop = bool(early_stop_fn(metrics))
            except Exception:
                stop = False
            if stop:
                break

    return {
        "strategy": str(strategy_name),
        "searcher": str(getattr(srch, "name", searcher)),
        "best_params": dict(best_params),
        "best_score": float(best_score),
        "best_metrics": dict(best_metrics),
        "n_evals": int(n_evals),
        "history": history,
    }


# ----------------------------------------------------------------------
# MF-LABO: Kennedy-O'Hagan 双保真 GP + 偏差主导比 p_delta 动态门控
# ----------------------------------------------------------------------
def discrepancy_dominance_ratio(sigma_l_sq, sigma_d_sq, rho):
    """Return LABO discrepancy-dominance ratio ``p_delta`` in ``[0, 1]``.

    ``p_delta(x) = sigma_d^2(x) / (rho^2 * sigma_l^2(x) + sigma_d^2(x))``.
    Both scalar and numpy-array inputs are supported.  A denominator at or
    below ``1e-12`` safely returns ``1.0`` (including the ``0/0`` case).
    """
    is_scalar = (np.ndim(sigma_l_sq) == 0
                 and np.ndim(sigma_d_sq) == 0
                 and np.ndim(rho) == 0)
    try:
        sl = np.asarray(sigma_l_sq, dtype=float)
        sd = np.asarray(sigma_d_sq, dtype=float)
        rh = np.asarray(rho, dtype=float)
        sl, sd, rh = np.broadcast_arrays(sl, sd, rh)
    except (TypeError, ValueError):
        if is_scalar:
            return 1.0
        return np.ones(1, dtype=float)
    sl = np.where(np.isfinite(sl), np.maximum(sl, 0.0), 0.0)
    sd = np.where(np.isfinite(sd), np.maximum(sd, 0.0), 0.0)
    rh = np.where(np.isfinite(rh), rh, 0.0)
    denom = (rh * rh) * sl + sd
    ratio = np.ones_like(denom, dtype=float)
    np.divide(sd, denom, out=ratio, where=denom > 1e-12)
    ratio = np.clip(ratio, 0.0, 1.0)
    if is_scalar:
        return float(ratio)
    return ratio


def _estimate_koh_rho(mu_l, y_h, ridge=0.1, lo=0.0, hi=1.5, default=0.8):
    """Estimate the KOH scale ``rho`` via centered ridge regression."""
    try:
        x = np.asarray(mu_l, dtype=float).reshape(-1)
        y = np.asarray(y_h, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return float(default)
    n = min(int(x.shape[0]), int(y.shape[0]))
    if n < 3:
        return float(default)
    x = x[:n]
    y = y[:n]
    mask = np.isfinite(x) & np.isfinite(y)
    x = x[mask]
    y = y[mask]
    if x.shape[0] < 3:
        return float(default)
    xc = x - float(np.mean(x))
    yc = y - float(np.mean(y))
    var_x = float(np.mean(xc * xc))
    if not math.isfinite(var_x) or var_x <= 1e-12:
        return float(default)
    cov_xy = float(np.mean(xc * yc))
    try:
        ridge_v = float(ridge)
    except (TypeError, ValueError):
        return float(default)
    if not math.isfinite(ridge_v):
        return float(default)
    denom = var_x + ridge_v
    if not math.isfinite(denom) or denom <= 1e-12:
        return float(default)
    rho = cov_xy / denom
    if not math.isfinite(rho):
        return float(default)
    try:
        lo_v = float(lo)
        hi_v = float(hi)
    except (TypeError, ValueError):
        return float(default)
    if not (math.isfinite(lo_v) and math.isfinite(hi_v)) or lo_v > hi_v:
        return float(default)
    return float(min(max(rho, lo_v), hi_v))


def _pearson_corr(x, y):
    """Scale-invariant Pearson correlation coefficient in ``[-1, 1]``."""
    try:
        xa = np.asarray(x, dtype=float).reshape(-1)
        ya = np.asarray(y, dtype=float).reshape(-1)
    except (TypeError, ValueError):
        return 0.0
    n = min(int(xa.shape[0]), int(ya.shape[0]))
    if n < 2:
        return 0.0
    xa = xa[:n]
    ya = ya[:n]
    mask = np.isfinite(xa) & np.isfinite(ya)
    xa = xa[mask]
    ya = ya[mask]
    if xa.shape[0] < 2:
        return 0.0
    xc = xa - float(np.mean(xa))
    yc = ya - float(np.mean(ya))
    var_x = float(np.mean(xc * xc))
    var_y = float(np.mean(yc * yc))
    if (not math.isfinite(var_x) or not math.isfinite(var_y)
            or var_x < 1e-12 or var_y < 1e-12):
        return 0.0
    cov_xy = float(np.mean(xc * yc))
    denom = math.sqrt(var_x * var_y)
    if not math.isfinite(denom) or denom <= 1e-12:
        return 0.0
    corr = cov_xy / denom
    if not math.isfinite(corr):
        return 0.0
    return float(min(max(corr, -1.0), 1.0))


def _smooth_score(s):
    """Monotone smooth compression ``log1p(max(0, score))``."""
    try:
        value = float(s)
    except (TypeError, ValueError):
        return 0.0
    try:
        return float(math.log1p(max(0.0, value)))
    except (TypeError, ValueError, OverflowError):
        return 0.0


def optimize_mf_labo(strategy_name, scenario, score_fn, fidelity="B2",
                     high_executor="otter", low_executor="pid_current",
                     budget=12, lf_budget=24, n_lf_init=16, n_hf_init=4,
                     tau=0.5, search_seed=0, eval_seeds=(0,),
                     ctrl_params=None, early_stop_fn=None, racing=True,
                     prior_prefs=None, prior_weight=0.6, prior_decay=0.25,
                     rho_gate=0.35):
    """MF-LABO: KOH dual-fidelity GP with ``p_delta`` adaptive LF gating."""
    # Lazy imports avoid loading simulator modules at import time.
    from . import sim_env
    from . import strategies

    st = strategies.get_strategy(strategy_name)
    try:
        rho_gate = float(rho_gate)
    except (TypeError, ValueError):
        rho_gate = 0.35
    if not math.isfinite(rho_gate):
        rho_gate = 0.35

    def _from_unit(u):
        u = np.clip(np.asarray(u, dtype=float), 0.0, 1.0)
        p = {}
        for i, name in enumerate(st.names):
            lo, hi = st.params[name]
            p[name] = float(lo + u[i] * (hi - lo))
        return st.clip(p)

    budget = max(0, int(budget))
    lf_budget = max(0, int(lf_budget))
    try:
        tau = float(tau)
    except (TypeError, ValueError):
        tau = 0.5
    if not math.isfinite(tau):
        tau = 0.5
    seeds = tuple(int(s) for s in (eval_seeds or (search_seed,)))
    if not seeds:
        seeds = (int(search_seed),)
    rng = np.random.default_rng(int(search_seed))

    X_L = []
    y_L_raw = []
    z_L = []
    safe_L = []
    X_H = []
    y_H_raw = []
    z_H = []
    safe_H = []

    n_lf_evals = 0
    n_hf_evals = 0
    rho_gate_fallback_steps = 0
    lf_sim_s = 0.0
    hf_sim_s = 0.0
    best_lf_raw = float("inf")
    best_params = st.clip(st.default())
    best_score = float("inf")
    best_metrics = {}
    history = []
    mf_trace = []
    stop_early = False

    def _safe_float_or_penalty(value):
        try:
            out = float(value)
        except (TypeError, ValueError):
            return 1e12
        return out if math.isfinite(out) else 1e12

    def _check_early(metrics):
        nonlocal stop_early
        if stop_early or early_stop_fn is None:
            return
        try:
            stop = bool(early_stop_fn(metrics))
        except Exception:
            stop = False
        if stop:
            stop_early = True

    def _evaluate(unit_u, is_low):
        """Evaluate one point on one executor; return params/metrics/score."""
        nonlocal lf_sim_s, hf_sim_s
        executor = low_executor if is_low else high_executor
        params = _from_unit(unit_u)
        ref_score = best_lf_raw if is_low else best_score
        t0 = time.perf_counter()
        rows = []
        racing_pruned = False
        metrics = {}
        score = 1e12
        if bool(racing) and len(seeds) > 1 and math.isfinite(ref_score):
            r0 = sim_env.rollout(
                scenario, seeds[0], params, strategy=strategy_name,
                fidelity=fidelity, executor=executor, ctrl_params=ctrl_params)
            m0 = _aggregate_rollouts([r0])
            sc0 = _safe_float_or_penalty(score_fn(m0))
            capture_regress = (
                (not is_low)
                and bool(best_metrics.get("captured", False))
                and not bool(r0.get("captured", False)))
            if sc0 > float(ref_score) * 1.45 + 2.0 or capture_regress:
                score = max(float(sc0), float(ref_score) * 1.45 + 2.0)
                metrics = m0
                racing_pruned = True
            else:
                rows = [r0]
                for seed in seeds[1:]:
                    rows.append(sim_env.rollout(
                        scenario, seed, params, strategy=strategy_name,
                        fidelity=fidelity, executor=executor,
                        ctrl_params=ctrl_params))
        else:
            for seed in seeds:
                rows.append(sim_env.rollout(
                    scenario, seed, params, strategy=strategy_name,
                    fidelity=fidelity, executor=executor,
                    ctrl_params=ctrl_params))
        if not racing_pruned:
            metrics = _aggregate_rollouts(rows)
            score = _safe_float_or_penalty(score_fn(metrics))
        elapsed = max(0.0, time.perf_counter() - t0)
        if is_low:
            lf_sim_s += elapsed
        else:
            hf_sim_s += elapsed
        return params, metrics, float(score), bool(racing_pruned)

    def _append_trace(phase, fidelity_tag, params, metrics, score,
                      racing_pruned, rho=None, p_delta=None, p_safe=None):
        entry = {
            "step": int(len(mf_trace)),
            "iteration": int(len(mf_trace)),
            "phase": str(phase),
            "fidelity": str(fidelity_tag),
            "params": dict(params),
            "score": float(score),
            "z_score": float(_smooth_score(score)),
            "metrics": dict(metrics) if isinstance(metrics, dict) else {},
            "seeds": list(seeds),
            "racing_pruned": bool(racing_pruned),
            "rho": None if rho is None else float(rho),
            "p_delta": None if p_delta is None else float(p_delta),
            "tau": float(tau),
            "p_safe": None if p_safe is None else float(p_safe),
            "n_lf_evals": int(n_lf_evals),
            "n_hf_evals": int(n_hf_evals),
        }
        mf_trace.append(entry)
        return entry

    def _make_bo_debug(phase, rho=None, p_delta=None, p_safe=None,
                       eic=None, ls_mean=0.0):
        return {
            "phase": str(phase),
            "rho": None if rho is None else float(rho),
            "p_delta": None if p_delta is None else float(p_delta),
            "tau": float(tau),
            "p_safe": None if p_safe is None else float(p_safe),
            "eic": None if eic is None else float(eic),
            "ls_mean": float(ls_mean),
            "n_obs": int(len(X_H)),
            "n_safe": int(sum(safe_H)) if safe_H else 0,
            "n_lf_evals": int(n_lf_evals),
            "n_hf_evals": int(n_hf_evals),
        }

    if budget > 0:
        # ---- Stage 1a: cheap LF broad exploration ----
        n_lf_init_eff = min(max(0, int(n_lf_init)), lf_budget)
        for u in lhs(n_lf_init_eff, st.dim, rng):
            if stop_early or n_lf_evals >= lf_budget:
                break
            u = np.asarray(u, dtype=float)
            params_l, metrics_l, score_l, pruned_l = _evaluate(u, True)
            n_lf_evals += 1
            z_l = _smooth_score(score_l)
            safe_l = _metrics_safe(metrics_l)
            X_L.append(u.copy())
            y_L_raw.append(float(score_l))
            z_L.append(float(z_l))
            safe_L.append(1.0 if safe_l else 0.0)
            if score_l < best_lf_raw:
                best_lf_raw = float(score_l)
            _append_trace("init_lf", "lf", params_l, metrics_l, score_l,
                          pruned_l)
            _check_early(metrics_l)

        # ---- Stage 1b: interior coverage HF initialization ----
        n_hf_target = min(max(0, int(n_hf_init)), budget)
        hf_init_u = []
        if n_hf_target > 0:
            # 独立随机数器：使用干净 LHS 生成全部 HF 初始内点，与同
            # search_seed 的 BOSearcher 保持完全一致的初始空间覆盖，
            # 不再用最激进的 min(y_L_raw) LF 点替换 LHS 槽位。
            hf_init_rng = np.random.default_rng(int(search_seed))
            hf_init_u.extend(
                np.asarray(u, dtype=float).copy()
                for u in lhs(int(n_hf_target), st.dim, hf_init_rng))

        for u in hf_init_u:
            if stop_early or n_hf_evals >= budget:
                break
            u = np.asarray(u, dtype=float)
            in_lf = False
            if X_L:
                XL_arr = np.asarray(X_L, dtype=float)
                in_lf = bool(float(np.min(
                    np.linalg.norm(XL_arr - u, axis=1))) < 1e-12)
            if not in_lf and n_lf_evals < lf_budget:
                params_lp, metrics_lp, score_lp, pruned_lp = _evaluate(
                    u, True)
                n_lf_evals += 1
                z_lp = _smooth_score(score_lp)
                safe_lp = _metrics_safe(metrics_lp)
                X_L.append(u.copy())
                y_L_raw.append(float(score_lp))
                z_L.append(float(z_lp))
                safe_L.append(1.0 if safe_lp else 0.0)
                if score_lp < best_lf_raw:
                    best_lf_raw = float(score_lp)
                _append_trace("init_pair_lf", "lf", params_lp, metrics_lp,
                              score_lp, pruned_lp)
                _check_early(metrics_lp)
                if stop_early:
                    break
            if n_hf_evals >= budget:
                break
            params_h, metrics_h, score_h, pruned_h = _evaluate(u, False)
            n_hf_evals += 1
            z_h = _smooth_score(score_h)
            safe_h = _metrics_safe(metrics_h)
            X_H.append(u.copy())
            y_H_raw.append(float(score_h))
            z_H.append(float(z_h))
            safe_H.append(1.0 if safe_h else 0.0)
            if score_h < best_score:
                best_score = float(score_h)
                best_params = dict(params_h)
                best_metrics = dict(metrics_h)
            dbg = _make_bo_debug(
                "mf_init_hf", p_safe=(1.0 if safe_h else 0.0))
            row = {
                "iteration": int(len(history)),
                "params": dict(params_h),
                "score": float(score_h),
                "metrics": dict(metrics_h),
                "seeds": list(seeds),
                "bo_debug": dbg,
            }
            if pruned_h:
                row["racing_pruned"] = True
            history.append(row)
            _append_trace("init_hf", "hf", params_h, metrics_h, score_h,
                          pruned_h)
            _check_early(metrics_h)

        # Safeguard when n_hf_init == 0 but budget > 0.
        if not stop_early and n_hf_evals < budget and not X_H:
            u = rng.random(max(1, int(st.dim)))
            params_h, metrics_h, score_h, pruned_h = _evaluate(u, False)
            n_hf_evals += 1
            z_h = _smooth_score(score_h)
            safe_h = _metrics_safe(metrics_h)
            X_H.append(np.asarray(u, dtype=float))
            y_H_raw.append(float(score_h))
            z_H.append(float(z_h))
            safe_H.append(1.0 if safe_h else 0.0)
            if score_h < best_score:
                best_score = float(score_h)
                best_params = dict(params_h)
                best_metrics = dict(metrics_h)
            dbg = _make_bo_debug(
                "mf_init_hf", p_safe=(1.0 if safe_h else 0.0))
            history.append({
                "iteration": int(len(history)),
                "params": dict(params_h),
                "score": float(score_h),
                "metrics": dict(metrics_h),
                "seeds": list(seeds),
                "bo_debug": dbg,
            })
            if pruned_h:
                history[-1]["racing_pruned"] = True
            _append_trace("init_hf", "hf", params_h, metrics_h, score_h,
                          pruned_h)
            _check_early(metrics_h)

        # ---- Stage 2: KOH dual-fidelity GP + p_delta gating ----
        max_consec_lf = 3
        consec_lf = 0
        lf_gated_steps = 0
        hf_steps = 0
        rho_history = []
        r_corr_history = []
        p_delta_history = []
        prior_gp = None
        if isinstance(prior_prefs, dict) and prior_prefs:
            try:
                prior_gp = BOSearcher(
                    st, budget=max(1, budget),
                    seed=int(search_seed) + 701,
                    prior_prefs=prior_prefs,
                    prior_weight=prior_weight,
                    prior_decay=prior_decay)
            except Exception:
                prior_gp = None

        def _predict_safe_gp(X_obs, safe_obs, seed_offset):
            if not X_obs:
                return (np.full(cand.shape[0], 0.5, dtype=float),
                        np.ones(cand.shape[0], dtype=float))
            X_arr = np.asarray(X_obs, dtype=float)
            s_arr = np.asarray(safe_obs, dtype=float)
            sg = BOSearcher(
                st, budget=max(1, budget),
                seed=int(search_seed) + int(seed_offset))
            sg._fit(X_arr, s_arr)
            mc, sc = sg._predict(X_arr, s_arr, cand)
            p_safe = np.clip(
                _norm_cdf((mc - 0.5) / (sc + 1e-6)), 1e-4, 1.0)
            return p_safe, np.asarray(sc, dtype=float)

        while not stop_early and n_hf_evals < budget:
            XL_arr = (np.asarray(X_L, dtype=float) if X_L
                      else np.empty((0, st.dim), dtype=float))
            XH_arr = (np.asarray(X_H, dtype=float) if X_H
                      else np.empty((0, st.dim), dtype=float))
            zL_arr = np.asarray(z_L, dtype=float)
            zH_arr = np.asarray(z_H, dtype=float)
            # Promote LF-discovered points by prepending any X_L points
            # that have not yet been evaluated on HF.
            cand_rand = rng.random((2000, max(1, int(st.dim))))
            if XL_arr.shape[0] > 0:
                if XH_arr.shape[0] > 0:
                    d2_lh = np.min(
                        np.sum(
                            (XL_arr[:, None, :] - XH_arr[None, :, :]) ** 2,
                            axis=2), axis=1)
                    lf_only = XL_arr[d2_lh >= 1e-12]
                else:
                    lf_only = XL_arr
                if lf_only.shape[0] > 0:
                    cand = np.vstack([lf_only, cand_rand])
                else:
                    cand = cand_rand
            else:
                cand = cand_rand

            # LF performance GP (standardized).
            mu_l_cand = np.zeros(cand.shape[0], dtype=float)
            sigma_l_cand = np.zeros(cand.shape[0], dtype=float)
            mu_l_h = np.zeros(XH_arr.shape[0], dtype=float)
            lf_gp = None
            if XL_arr.shape[0] > 0:
                idx_safe_l = [k for k, v in enumerate(safe_L)
                              if float(v) > 0.5]
                if len(idx_safe_l) >= 3:
                    # 仅用安全 LF 点拟合，避免撞船阶跃罚分污染核函数与尺度。
                    XL_fit = XL_arr[idx_safe_l]
                    zL_fit = zL_arr[idx_safe_l]
                else:
                    # 安全 LF 点不足时，对 zL 在 p75 处截尾抑制撞船跳变。
                    XL_fit = XL_arr
                    p75 = float(np.percentile(zL_arr, 75))
                    zL_fit = np.minimum(zL_arr, p75)
                lf_gp = BOSearcher(
                    st, budget=max(1, budget),
                    seed=int(search_seed) + 101)
                l_mu = float(np.mean(zL_fit))
                l_sd = float(np.std(zL_fit)) + 1e-9
                zL_norm = (zL_fit - l_mu) / l_sd
                lf_gp._fit(XL_fit, zL_norm)
                m_l, s_l = lf_gp._predict(XL_fit, zL_norm, cand)
                mu_l_cand = m_l * l_sd + l_mu
                sigma_l_cand = s_l * l_sd
                if XH_arr.shape[0] > 0:
                    m_lh, _s_lh = lf_gp._predict(XL_fit, zL_norm, XH_arr)
                    mu_l_h = m_lh * l_sd + l_mu

            idx_safe_h = [k for k, v in enumerate(safe_H)
                          if float(v) > 0.5]
            n_safe_h = len(idx_safe_h)
            mu_d_cand = np.zeros(cand.shape[0], dtype=float)
            sigma_d_cand = np.ones(cand.shape[0], dtype=float)
            res_gp = None
            best_inc = 0.0
            d_sd = 1.0
            if n_safe_h >= 2:
                # Fit rho and the residual GP on HF-safe points only.
                # 使用尺度无关的 Pearson 相关做门控，避免 rho 估计尺度失配。
                r_corr = _pearson_corr(
                    mu_l_h[idx_safe_h], zH_arr[idx_safe_h])
                if r_corr >= float(rho_gate):
                    rho = float(_estimate_koh_rho(
                        mu_l_h[idx_safe_h], zH_arr[idx_safe_h], lo=0.0))
                else:
                    rho = 0.0
                    rho_gate_fallback_steps += 1
                d_H = (zH_arr[idx_safe_h]
                       - rho * mu_l_h[idx_safe_h])
                d_mu = float(np.mean(d_H)) if d_H.size else 0.0
                d_sd = (float(np.std(d_H)) + 1e-9) if d_H.size else 1.0
                d_norm = (d_H - d_mu) / d_sd
                X_safe_h = XH_arr[idx_safe_h]
                res_gp = BOSearcher(
                    st, budget=max(1, budget),
                    seed=int(search_seed) + 211)
                res_gp._fit(X_safe_h, d_norm)
                m_d, s_d = res_gp._predict(X_safe_h, d_norm, cand)
                mu_d_cand = m_d * d_sd + d_mu
                sigma_d_cand = s_d * d_sd
                best_inc = float(np.min(zH_arr[idx_safe_h]))
            elif n_safe_h == 1:
                # Only one safe HF point: clip z_H at p90 before fitting.
                p90 = (float(np.percentile(zH_arr, 90))
                       if zH_arr.size else 0.0)
                zH_clip = np.minimum(zH_arr, p90)
                if XH_arr.shape[0] >= 2:
                    r_corr = _pearson_corr(mu_l_h, zH_clip)
                    if r_corr >= float(rho_gate):
                        rho = float(_estimate_koh_rho(
                            mu_l_h, zH_clip, lo=0.0))
                    else:
                        rho = 0.0
                        rho_gate_fallback_steps += 1
                else:
                    r_corr = 0.0
                    rho = 0.0
                d_H = zH_clip - rho * mu_l_h
                d_mu = float(np.mean(d_H)) if d_H.size else 0.0
                d_sd = (float(np.std(d_H)) + 1e-9) if d_H.size else 1.0
                d_norm = (d_H - d_mu) / d_sd
                if XH_arr.shape[0] > 0:
                    res_gp = BOSearcher(
                        st, budget=max(1, budget),
                        seed=int(search_seed) + 211)
                    res_gp._fit(XH_arr, d_norm)
                    m_d, s_d = res_gp._predict(XH_arr, d_norm, cand)
                    mu_d_cand = m_d * d_sd + d_mu
                    sigma_d_cand = s_d * d_sd
                best_inc = float(zH_arr[idx_safe_h[0]])
            else:
                # No safe HF point yet: collision penalties never enter the
                # KOH performance / residual GP; use feasibility acquisition.
                r_corr = 0.0
                rho = 0.0
                d_sd = 1.0

            mu_R = rho * mu_l_cand + mu_d_cand
            if prior_gp is not None:
                try:
                    prior_shift = np.asarray(
                        prior_gp._prior_mean(cand, len(X_H)),
                        dtype=float)
                    if prior_shift.shape == mu_R.shape:
                        scale_d = (
                            float(d_sd)
                            if (res_gp is not None
                                and math.isfinite(float(d_sd))
                                and float(d_sd) > 1e-6)
                            else 1.0)
                        mu_R = mu_R + scale_d * prior_shift
                except Exception:
                    pass
            sigma_R_sq = ((rho * rho) * (sigma_l_cand ** 2)
                          + (sigma_d_cand ** 2))
            sigma_R = np.sqrt(np.maximum(sigma_R_sq, 1e-12))

            # Joint safety probability (multiplicative safety guard).
            p_safe_L, sc_L = _predict_safe_gp(X_L, safe_L, 307)
            p_safe_H, sc_H = _predict_safe_gp(X_H, safe_H, 401)
            n_safe_l = int(sum(1 for v in safe_L if float(v) > 0.5))
            if n_safe_h >= 1 and rho == 0.0:
                # KOH gated off: use pure high-fidelity safety probability.
                p_safe_R = np.clip(p_safe_H, 1e-4, 1.0)
            elif n_safe_h == 0 and n_safe_l < 4:
                # 稀疏 LF 安全样本保护：避免噪声 LF 劫持可行性探索。
                p_safe_R = np.clip(p_safe_H, 1e-4, 1.0)
            elif n_safe_h == 0 and n_safe_l >= 4:
                p_safe_R = np.clip(
                    p_safe_H * (0.80 + 0.20 * p_safe_L), 1e-4, 1.0)
            else:
                p_safe_R = np.clip(
                    p_safe_H * (0.65 + 0.35 * p_safe_L), 1e-4, 1.0)

            if n_safe_h > 0:
                xi = 0.01
                improve = best_inc - mu_R - xi
                z_ei = improve / (sigma_R + 1e-9)
                ei = (improve * _norm_cdf(z_ei)
                      + sigma_R * _norm_pdf(z_ei))
                ei = np.where(
                    np.isfinite(ei), np.maximum(ei, 0.0), -np.inf)
                eic = ei * p_safe_R
                eic = np.where(np.isfinite(eic), eic, -np.inf)
                phase = "mf_koh_eic"
            else:
                # Pure feasibility exploration (aligned with BOSearcher
                # gp_feas): focus on finding the first safe HF point.
                eic = p_safe_R + 0.1 * sc_H
                eic = np.where(np.isfinite(eic), eic, -np.inf)
                phase = "mf_koh_feas"

            # Pick a non-duplicate candidate; only XH_arr blocks HF picks.
            if XH_arr.shape[0] > 0:
                diff = cand[:, None, :] - XH_arr[None, :, :]
                d2_all = np.min(np.sum(diff * diff, axis=2), axis=1)
                acq = np.where(d2_all < 1e-12, -np.inf, eic)
            else:
                d2_all = None
                acq = eic
            idx = int(np.argmax(acq))
            if not np.isfinite(acq[idx]) and d2_all is not None:
                idx = int(np.argmax(d2_all))
            u_star = np.asarray(cand[idx], dtype=float)
            if XH_arr.shape[0] > 0:
                if float(np.min(np.sum(
                        (XH_arr - u_star) ** 2, axis=1))) < 1e-12:
                    u_star = rng.random(max(1, int(st.dim)))

            p_delta = float(discrepancy_dominance_ratio(
                float(sigma_l_cand[idx] ** 2),
                float(sigma_d_cand[idx] ** 2),
                float(rho)))
            p_safe_star = float(p_safe_R[idx])
            eic_star = float(eic[idx])
            if not math.isfinite(eic_star):
                eic_star = 0.0
            ls_mean = 0.0
            if res_gp is not None:
                ls_mean = float(np.mean(res_gp.ls))
            elif lf_gp is not None:
                ls_mean = float(np.mean(lf_gp.ls))

            rho_history.append(float(rho))
            r_corr_history.append(float(r_corr))
            p_delta_history.append(float(p_delta))

            if XL_arr.shape[0] > 0:
                d_lf_star = float(np.min(
                    np.linalg.norm(XL_arr - u_star, axis=1)))
            else:
                d_lf_star = float("inf")
            lf_unseen = bool(d_lf_star >= 1e-6)
            if (lf_unseen and p_delta <= tau and n_lf_evals < lf_budget
                    and consec_lf < max_consec_lf):
                params_l, metrics_l, score_l, pruned_l = _evaluate(
                    u_star, True)
                n_lf_evals += 1
                z_l = _smooth_score(score_l)
                safe_l = _metrics_safe(metrics_l)
                X_L.append(u_star.copy())
                y_L_raw.append(float(score_l))
                z_L.append(float(z_l))
                safe_L.append(1.0 if safe_l else 0.0)
                if score_l < best_lf_raw:
                    best_lf_raw = float(score_l)
                consec_lf += 1
                lf_gated_steps += 1
                _append_trace(
                    "mf_labo_lf_gate", "lf", params_l, metrics_l,
                    score_l, pruned_l, rho=rho, p_delta=p_delta,
                    p_safe=p_safe_star)
                _check_early(metrics_l)
            else:
                params_h, metrics_h, score_h, pruned_h = _evaluate(
                    u_star, False)
                n_hf_evals += 1
                z_h = _smooth_score(score_h)
                safe_h = _metrics_safe(metrics_h)
                X_H.append(u_star.copy())
                y_H_raw.append(float(score_h))
                z_H.append(float(z_h))
                safe_H.append(1.0 if safe_h else 0.0)
                if score_h < best_score:
                    best_score = float(score_h)
                    best_params = dict(params_h)
                    best_metrics = dict(metrics_h)
                consec_lf = 0
                hf_steps += 1
                dbg = _make_bo_debug(
                    phase, rho=rho, p_delta=p_delta,
                    p_safe=p_safe_star, eic=eic_star,
                    ls_mean=ls_mean)
                row = {
                    "iteration": int(len(history)),
                    "params": dict(params_h),
                    "score": float(score_h),
                    "metrics": dict(metrics_h),
                    "seeds": list(seeds),
                    "bo_debug": dbg,
                }
                if pruned_h:
                    row["racing_pruned"] = True
                history.append(row)
                _append_trace(
                    "mf_labo_hf_gate", "hf", params_h, metrics_h,
                    score_h, pruned_h, rho=rho, p_delta=p_delta,
                    p_safe=p_safe_star)
                _check_early(metrics_h)

        mf_summary = {
            "avg_rho": (float(sum(rho_history) / len(rho_history))
                        if rho_history else 0.0),
            "avg_r_corr": (float(sum(r_corr_history) / len(r_corr_history))
                           if r_corr_history else 0.0),
            "avg_p_delta": (float(sum(p_delta_history)
                                    / len(p_delta_history))
                            if p_delta_history else 0.0),
            "lf_gated_steps": int(lf_gated_steps),
            "hf_steps": int(hf_steps),
            "low_executor": str(low_executor),
            "rho_gate": float(rho_gate),
            "rho_gate_fallback_steps": int(rho_gate_fallback_steps),
            "lf_safe_count": int(
                sum(1 for v in safe_L if float(v) > 0.5)),
        }
    else:
        mf_summary = {
            "avg_rho": 0.0,
            "avg_r_corr": 0.0,
            "avg_p_delta": 0.0,
            "lf_gated_steps": 0,
            "hf_steps": 0,
            "low_executor": str(low_executor),
            "rho_gate": float(rho_gate),
            "rho_gate_fallback_steps": int(rho_gate_fallback_steps),
            "lf_safe_count": int(
                sum(1 for v in safe_L if float(v) > 0.5)),
        }

    return {
        "strategy": str(strategy_name),
        "searcher": "mf_labo",
        "best_params": dict(best_params),
        "best_score": float(best_score),
        "best_metrics": dict(best_metrics),
        "n_evals": int(n_hf_evals),
        "history": history,
        "n_hf_evals": int(n_hf_evals),
        "n_lf_evals": int(n_lf_evals),
        "lf_sim_s": float(lf_sim_s),
        "hf_sim_s": float(hf_sim_s),
        "mf_trace": mf_trace,
        "mf_summary": mf_summary,
    }


def _ucb_safe_reward(score, metrics):
    """Map one evaluation into the bounded [0.0, 1.0] UCB reward."""
    try:
        value = float(score)
    except (TypeError, ValueError):
        value = 1e12
    if not math.isfinite(value):
        value = 1e12
    denom = 1.0 + max(0.0, value)
    if _metrics_safe(metrics):
        return float(0.5 + 0.5 / denom)
    return float(0.25 / denom)


def optimize_ucb_strategies(strategy_names, scenario, score_fn, fidelity="B2",
                            executor="ideal", searcher="cbo", budget=12,
                            search_seed=0, eval_seeds=(0,), ctrl_params=None,
                            early_stop_fn=None, racing=True,
                            n_init_per_arm=3, c_ucb=0.35,
                            candidate_proposer_factory=None,
                            lazy_activate=True, n_init_primary=4,
                            n_init_secondary=3, healthy_score_thresh=1.5):
    """Symmetric Top-2 UCB multi-strategy allocator (Calib-UCB / Hybrid-UCB).

    When ``lazy_activate=True`` and at least two candidate strategies exist,
    the primary strategy (``clean[0]``) first runs its own LHS initial design
    (``n_init_primary`` points).  If it already found >= 2 safe points with a
    best safe score <= ``healthy_score_thresh``, the secondary strategies are
    not pulled in and the entire remaining budget stays on the primary (a
    ``lazy_skip_secondary`` event is recorded in ``ucb_trace``).  Otherwise the
    secondary strategies are activated with their own LHS initial design
    (``n_init_secondary`` points) and the remaining budget is dynamically
    shared with a UCB score computed from bounded per-arm rewards.  With
    ``lazy_activate=False`` the original round-robin initial exploration is
    kept.  Every evaluation is charged against the single shared ``budget`` so
    total evaluations never exceed it.
    """
    from . import sim_env
    from . import strategies

    names = []
    seen = set()
    for raw_name in list(strategy_names or []):
        try:
            name = str(raw_name)
        except Exception:
            continue
        if name in seen:
            continue
        try:
            strategies.get_strategy(name)
        except Exception:
            continue
        seen.add(name)
        names.append(name)
    if not names:
        raise ValueError(
            "optimize_ucb_strategies requires at least one valid strategy")

    budget = max(0, int(budget))

    if len(names) == 1:
        name = names[0]
        proposer = None
        if callable(candidate_proposer_factory):
            try:
                proposer = candidate_proposer_factory(name)
            except Exception:
                proposer = None
        res = optimize_strategy(
            name,
            scenario,
            score_fn,
            fidelity=fidelity,
            executor=executor,
            searcher=searcher,
            budget=budget,
            search_seed=search_seed,
            eval_seeds=eval_seeds,
            ctrl_params=ctrl_params,
            early_stop_fn=early_stop_fn,
            racing=racing,
            candidate_proposer=proposer,
        )
        res["ucb_alloc"] = {name: int(res.get("n_evals", 0) or 0)}
        res["ucb_trace"] = []
        return res

    mode = str(searcher).lower()
    constrained = mode in ("cbo", "eic")
    seeds = tuple(int(s) for s in (eval_seeds or (search_seed,)))
    if not seeds:
        seeds = (int(search_seed),)

    n_arms = len(names)
    use_lazy = bool(lazy_activate) and n_arms >= 2
    clean = list(names)
    if use_lazy:
        n_init = 0
    else:
        n_init = min(int(n_init_per_arm),
                     max(1, budget // max(1, n_arms)))

    arms = {}
    for arm_idx, name in enumerate(names):
        st = strategies.get_strategy(name)
        if use_lazy and arm_idx > 0:
            # 次优策略的 BOSearcher 延迟到健康检查判定需要激活时再创建，
            # 以便按其激活时的剩余预算设置 n_init。
            srch = None
        elif use_lazy:
            srch = BOSearcher(
                st,
                budget=budget,
                seed=int(search_seed) + 101 * arm_idx,
                constrained=constrained,
                n_init=min(max(0, int(n_init_primary)), budget),
            )
        else:
            srch = BOSearcher(
                st,
                budget=budget,
                seed=int(search_seed) + 101 * arm_idx,
                constrained=constrained,
                n_init=n_init,
            )
        proposer = None
        if callable(candidate_proposer_factory):
            try:
                proposer = candidate_proposer_factory(name)
            except Exception:
                proposer = None
        arms[name] = {
            "name": name,
            "arm_idx": int(arm_idx),
            "strategy": st,
            "searcher": srch,
            "proposer": proposer,
            "history": [],
            "rewards": [],
            "best_score": float("inf"),
            "best_params": st.default(),
            "best_metrics": {},
            "best_safe_score": float("inf"),
            "best_safe_params": None,
            "best_safe_metrics": {},
            "n_evals": 0,
        }

    all_history = []
    ucb_trace = []
    total_evals = 0
    global_best_score = float("inf")
    global_best_metrics = {}
    stop_early = False

    def _update_arm(name, params, score, metrics):
        nonlocal global_best_score, global_best_metrics
        arm = arms[name]
        if float(score) < float(arm["best_score"]):
            arm["best_score"] = float(score)
            arm["best_params"] = dict(params)
            arm["best_metrics"] = dict(metrics)
        if _metrics_safe(metrics) and float(score) < float(
                arm["best_safe_score"]):
            arm["best_safe_score"] = float(score)
            arm["best_safe_params"] = dict(params)
            arm["best_safe_metrics"] = dict(metrics)
        if float(score) < float(global_best_score):
            global_best_score = float(score)
            global_best_metrics = dict(metrics)

    def _evaluate_arm(name, iteration):
        nonlocal total_evals, stop_early
        arm = arms[name]
        st = arm["strategy"]
        srch = arm["searcher"]
        proposer = arm["proposer"]
        arm_history = arm["history"]

        extra = None
        if (callable(proposer)
                and isinstance(srch, BOSearcher)
                and srch.i >= len(srch.probe)):
            try:
                extra = proposer(arm_history)
            except Exception:
                extra = None
        if extra is not None:
            params = st.clip(srch.ask(extra_candidates=extra))
        else:
            params = st.clip(srch.ask())
        bo_debug = dict(getattr(srch, "last_debug", {}) or {})

        if float(arm["best_score"]) <= float(global_best_score):
            ref_score = float(arm["best_score"])
            ref_metrics = arm["best_metrics"]
        else:
            ref_score = float(global_best_score)
            ref_metrics = global_best_metrics

        rows = []
        if bool(racing) and len(seeds) > 1 and math.isfinite(ref_score):
            r0 = sim_env.rollout(
                scenario, seeds[0], params, strategy=name,
                fidelity=fidelity, executor=executor, ctrl_params=ctrl_params)
            m0 = _aggregate_rollouts([r0])
            try:
                sc0 = float(score_fn(m0))
            except Exception:
                sc0 = 1e12
            if not math.isfinite(sc0):
                sc0 = 1e12
            capture_regress = (
                bool((ref_metrics or {}).get("captured", False))
                and not bool(r0.get("captured", False)))
            if sc0 > float(ref_score) * 1.45 + 2.0 or capture_regress:
                sc_pen = max(float(sc0), float(ref_score) * 1.45 + 2.0)
                _tell_searcher(srch, params, sc_pen, metrics=m0)
                arm["rewards"].append(_ucb_safe_reward(sc_pen, m0))
                total_evals += 1
                arm["n_evals"] += 1
                record = {
                    "iteration": int(iteration),
                    "strategy": name,
                    "params": dict(params),
                    "score": float(sc_pen),
                    "metrics": m0,
                    "seeds": list(seeds),
                    "racing_pruned": True,
                    "bo_debug": dict(bo_debug),
                }
                arm_history.append(record)
                all_history.append(record)
                return
            rows = [r0]
            for seed in seeds[1:]:
                rows.append(sim_env.rollout(
                    scenario, seed, params, strategy=name,
                    fidelity=fidelity, executor=executor,
                    ctrl_params=ctrl_params))
        else:
            for seed in seeds:
                rows.append(sim_env.rollout(
                    scenario, seed, params, strategy=name,
                    fidelity=fidelity, executor=executor,
                    ctrl_params=ctrl_params))

        metrics = _aggregate_rollouts(rows)
        try:
            sc = float(score_fn(metrics))
        except Exception:
            sc = 1e12
        if not math.isfinite(sc):
            sc = 1e12

        _tell_searcher(srch, params, sc, metrics=metrics)
        arm["rewards"].append(_ucb_safe_reward(sc, metrics))
        total_evals += 1
        arm["n_evals"] += 1
        record = {
            "iteration": int(iteration),
            "strategy": name,
            "params": dict(params),
            "score": float(sc),
            "metrics": metrics,
            "seeds": list(seeds),
            "bo_debug": dict(bo_debug),
        }
        arm_history.append(record)
        all_history.append(record)
        _update_arm(name, params, sc, metrics)
        if early_stop_fn is not None:
            try:
                if bool(early_stop_fn(metrics)):
                    stop_early = True
            except Exception:
                stop_early = False

    if use_lazy:
        # ---- Stage 1a: primary-only LHS initial exploration ----
        primary = clean[0]
        n_init_p = min(max(0, int(n_init_primary)), budget)
        for _ in range(n_init_p):
            if stop_early or total_evals >= budget:
                break
            _evaluate_arm(primary, total_evals)

        p_arm = arms[primary]
        n_safe_primary = sum(
            1 for rec in p_arm["history"]
            if not rec.get("racing_pruned")
            and _metrics_safe(rec.get("metrics")))
        best_safe_primary = float(p_arm["best_safe_score"])
        primary_healthy = (
            n_safe_primary >= 2
            and math.isfinite(best_safe_primary)
            and best_safe_primary <= float(healthy_score_thresh))

        if primary_healthy:
            # 首选策略健康：不激活次优策略，剩余预算全部留在 primary 上。
            ucb_trace.append({
                "step": int(total_evals),
                "event": "lazy_skip_secondary",
                "primary": primary,
                "n_safe": int(n_safe_primary),
                "best_safe_score": round(best_safe_primary, 4),
            })
            while not stop_early and total_evals < budget:
                _evaluate_arm(primary, total_evals)
            active_names = [primary]
        else:
            # ---- Stage 1b: activate secondary strategies ----
            active_names = [primary]
            for name in clean[1:]:
                if stop_early or total_evals >= budget:
                    break
                remaining = max(0, budget - total_evals)
                if remaining <= 0:
                    break
                arm = arms[name]
                arm["searcher"] = BOSearcher(
                    arm["strategy"],
                    budget=budget,
                    seed=int(search_seed) + 101 * int(arm["arm_idx"]),
                    constrained=constrained,
                    n_init=min(int(n_init_secondary), max(1, remaining)),
                )
                active_names.append(name)
                steps = max(0, min(int(n_init_secondary), remaining))
                for _ in range(steps):
                    if stop_early or total_evals >= budget:
                        break
                    _evaluate_arm(name, total_evals)
    else:
        # ---- Stage 1: fair round-robin LHS initial exploration ----
        for _ in range(int(n_init)):
            if stop_early or total_evals >= budget:
                break
            for name in names:
                if stop_early or total_evals >= budget:
                    break
                _evaluate_arm(name, total_evals)
        active_names = list(names)

    # ---- Stage 2: UCB dynamic allocation over the remaining budget ----
    while not stop_early and total_evals < budget:
        ucb_scores = {}
        chosen = None
        chosen_val = None
        for name in active_names:
            rewards_k = arms[name]["rewards"]
            mean_k = (sum(rewards_k) / float(len(rewards_k))
                      if rewards_k else 0.0)
            bonus_k = float(c_ucb) * math.sqrt(
                math.log(max(2, total_evals))
                / float(max(1, len(rewards_k))))
            value = float(mean_k + bonus_k)
            ucb_scores[name] = value
            if chosen is None or value > chosen_val:
                chosen = name
                chosen_val = value
        ucb_trace.append({
            "step": int(total_evals),
            "chosen": chosen,
            "ucb_scores": {
                name: round(float(ucb_scores[name]), 4)
                for name in active_names
            },
        })
        _evaluate_arm(chosen, total_evals)

    # ---- Final winner selection ----
    safe_arms = []
    for name in names:
        arm = arms[name]
        if math.isfinite(float(arm["best_safe_score"])):
            safe_arms.append((float(arm["best_safe_score"]), name))
    if safe_arms:
        best_val, winner_name = min(safe_arms, key=lambda item: item[0])
        winner = arms[winner_name]
        best_score = float(winner["best_safe_score"])
        best_params = dict(winner["best_safe_params"] or winner["best_params"])
        best_metrics = dict(winner["best_safe_metrics"])
    else:
        fallbacks = [
            (float(arms[name]["best_score"]), name) for name in names
        ]
        best_val, winner_name = min(fallbacks, key=lambda item: item[0])
        winner = arms[winner_name]
        best_score = float(winner["best_score"])
        best_params = dict(winner["best_params"])
        best_metrics = dict(winner["best_metrics"])

    return {
        "strategy": str(winner_name),
        "searcher": "ucb_%s" % mode,
        "best_params": best_params,
        "best_score": best_score,
        "best_metrics": best_metrics,
        "n_evals": int(total_evals),
        "history": all_history,
        "ucb_alloc": {
            name: int(arms[name]["n_evals"]) for name in names
        },
        "ucb_trace": ucb_trace,
    }
