# -*- coding: utf-8 -*-
"""通用有界参数求解器：支持任意策略族参数空间的 BO (ARD Matérn 5/2 + EI) 与 Random/LHS。"""
import math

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
                 init_points=None, warm_observations=None, constrained=False):
        super(BOSearcher, self).__init__(strategy_spec, budget=budget, seed=seed)
        self.rng = np.random.default_rng(self.seed)
        # cBO / EIC 模式（Gelbart et al., UAI 2014）：安全 GP 与性能 GP 分离
        self.constrained = bool(constrained)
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

    # -- 公共接口 ------------------------------------------------------
    def ask(self):
        if self.i < self.n_init:
            self.last_debug = {
                "phase": "warm_init" if self.i < self._n_warm else "lhs_init",
                "n_obs": len(self.X),
                "n_safe": int(sum(self.safe_flags)),
            }
            u = self.probe[self.i]
            self.i += 1
            return self.from_unit(u)

        self.i += 1
        if not self.X:
            self.last_debug = {"phase": "gp_ei", "n_obs": 0, "n_safe": 0}
            return self.from_unit(self.rng.random(self.dim))

        X = np.asarray(self.X, dtype=float)
        y = np.asarray(self.y, dtype=float)

        if not self.constrained:
            # ---- 原始 GP-EI（无约束，保持行为逐字不变）----
            mu = float(y.mean())
            sd = float(y.std()) + 1e-9
            yn = (y - mu) / sd

            self._fit(X, yn)
            cand = self.rng.random((2000, max(1, self.dim)))
            m, s = self._predict(X, yn, cand)

            best = float(yn.min())
            xi = 0.01
            z = (best - m - xi) / (s + 1e-9)
            ei = (best - m - xi) * _norm_cdf(z) + s * _norm_pdf(z)
            ei = np.where(np.isfinite(ei), ei, -np.inf)
            idx = int(np.argmax(ei))
            u = cand[idx]

            self.last_debug = {
                "phase": "gp_ei",
                "pred_mean": float(m[idx]),
                "pred_std": float(s[idx]),
                "ei": float(ei[idx]),
                "ls_mean": float(np.mean(self.ls)),
                "n_obs": len(self.X),
                "n_safe": int(sum(self.safe_flags)),
            }

            # 避免 EI 选到已评估点（重复点会让 GP 方差塌缩，浪费预算）
            if X.size:
                d2 = np.sum((X - u) ** 2, axis=1)
                if float(np.min(d2)) < 1e-12:
                    u = self.rng.random(max(1, self.dim))
            return self.from_unit(u)

        # ---- cBO / EIC（Gelbart et al., UAI 2014）----
        cand = self.rng.random((2000, max(1, self.dim)))
        z_safe = np.ones(X.shape[0], dtype=float)
        n_flag = min(len(self.safe_flags), X.shape[0])
        if n_flag:
            z_safe[:n_flag] = np.asarray(self.safe_flags[:n_flag], dtype=float)
        y_perf = np.asarray(self.perf_scores, dtype=float)
        if y_perf.shape[0] != X.shape[0]:
            # 兼容只填 X/y 的外部调用：退化为用总分当性能分
            y_perf = y.copy()

        # 1) 安全 GP：对 0/1 安全标记做软分类，得到候选点的 p_safe
        self._fit(X, z_safe)
        mc, sc = self._predict(X, z_safe, cand)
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
            m, s = self._predict(Xs, yn, cand)

            best = float(yn.min())
            xi = 0.01
            z = (best - m - xi) / (s + 1e-9)
            ei = (best - m - xi) * _norm_cdf(z) + s * _norm_pdf(z)
            ei = np.where(np.isfinite(ei), ei, -np.inf)
            eic = ei * p_safe
            eic = np.where(np.isfinite(eic), eic, -np.inf)
            idx = int(np.argmax(eic))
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
        elif len(idx_safe) == 1:
            # 3) 仅一个安全点：全部性能分在 p90 截尾后拟合，避开长尺度爆掉
            p90 = float(np.percentile(y_perf, 90)) if y_perf.size else 0.0
            yn_clipped = np.minimum(y_perf, p90)
            mu = float(yn_clipped.mean())
            sd = float(yn_clipped.std()) + 1e-9
            yn = (yn_clipped - mu) / sd

            self._fit(X, yn)
            m, s = self._predict(X, yn, cand)

            best = float(yn.min())
            xi = 0.01
            z = (best - m - xi) / (s + 1e-9)
            ei = (best - m - xi) * _norm_cdf(z) + s * _norm_pdf(z)
            ei = np.where(np.isfinite(ei), ei, -np.inf)
            eic = ei * p_safe
            eic = np.where(np.isfinite(eic), eic, -np.inf)
            idx = int(np.argmax(eic))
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
        else:
            # 4) 还没有任何安全点：纯可行性搜索（少量方差奖励鼓励安全探索）
            feas = p_safe + 0.1 * sc
            feas = np.where(np.isfinite(feas), feas, -np.inf)
            idx = int(np.argmax(feas))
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

    def _predict(self, X, y, Xs):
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


def optimize_strategy(strategy_name, scenario, score_fn, fidelity="B2",
                      executor="ideal", searcher="bo", budget=30,
                      search_seed=0, eval_seeds=(0,), ctrl_params=None,
                      early_stop_fn=None, racing=True, init_points=None,
                      n_init=None, warm_observations=None):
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
