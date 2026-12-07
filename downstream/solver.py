# -*- coding: utf-8 -*-
"""通用有界参数求解器：支持任意策略族参数空间的 BO (ARD Matérn 5/2 + EI) 与 Random/LHS。"""
import math

import numpy as np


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

    def __init__(self, strategy_spec, budget=30, seed=0, n_init=6):
        super(BOSearcher, self).__init__(strategy_spec, budget=budget, seed=seed)
        self.rng = np.random.default_rng(self.seed)
        budget_i = max(0, int(self.budget))
        self.n_init = min(max(1, int(n_init)), budget_i) if budget_i > 0 else 0
        self.probe = lhs(self.n_init, self.dim, self.rng)
        self.X = []
        self.y = []
        self.i = 0
        # log-lengthscale 初值：归一化空间里 0.3 是常用的中等尺度
        self.ls = np.full(max(1, self.dim), 0.3, dtype=float)

    # -- 公共接口 ------------------------------------------------------
    def ask(self):
        if self.i < self.n_init:
            u = self.probe[self.i]
            self.i += 1
            return self.from_unit(u)

        self.i += 1
        if not self.X:
            return self.from_unit(self.rng.random(self.dim))

        X = np.asarray(self.X, dtype=float)
        y = np.asarray(self.y, dtype=float)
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

        # 避免 EI 选到已评估点（重复点会让 GP 方差塌缩，浪费预算）
        if X.size:
            d2 = np.sum((X - u) ** 2, axis=1)
            if float(np.min(d2)) < 1e-12:
                u = self.rng.random(max(1, self.dim))
        return self.from_unit(u)

    def tell(self, params, score):
        if not isinstance(params, dict):
            params = {}
        p = self.strategy.clip(params)
        try:
            s = float(score)
        except (TypeError, ValueError):
            s = 1e12
        if not math.isfinite(s):
            s = 1e12
        self.X.append(self.to_unit(p))
        self.y.append(s)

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

        def nll(logls):
            ls = np.exp(np.clip(np.asarray(logls, dtype=float), -4.0, 4.0))
            K = self._matern52(X, X, ls)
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
            return float(0.5 * np.dot(a, a) + np.sum(np.log(np.diag(L))))

        x0 = np.log(np.clip(self.ls, math.exp(-4.0), math.exp(4.0)))
        bounds = [(-4.0, 4.0)] * d
        try:
            r = minimize(nll, x0, method="L-BFGS-B", bounds=bounds,
                         options={"maxiter": 60})
        except Exception:
            return
        if r is not None and getattr(r, "x", None) is not None:
            x = np.asarray(r.x, dtype=float)
            if np.all(np.isfinite(x)):
                self.ls = np.exp(np.clip(x, -4.0, 4.0))

    def _predict(self, X, y, Xs):
        ls = np.clip(np.asarray(self.ls, dtype=float), 1e-4, 1e4)
        K = self._matern52(X, X, ls)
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


def optimize_strategy(strategy_name, scenario, score_fn, fidelity="B2",
                      executor="ideal", searcher="bo", budget=30,
                      search_seed=0, eval_seeds=(0,), ctrl_params=None,
                      early_stop_fn=None, racing=True):
    """在指定策略族上优化参数。

    racing=True 且 eval_seeds 多于 1 个时启用"首种子竞速早剪枝"：
    先只仿真 seeds[0]，若其单种子得分已显著劣于当前最优（或丢失捕获），
    直接跳过剩余种子并把惩罚分数喂给搜索器，降低无效多种子仿真开销。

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

    if str(searcher).lower() == "random":
        srch = RandomSearcher(st, budget=budget, seed=search_seed)
    else:
        srch = BOSearcher(st, budget=budget, seed=search_seed)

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
                srch.tell(params, sc_pen)
                n_evals += 1
                history.append({
                    "iteration": it,
                    "params": dict(params),
                    "score": float(sc_pen),
                    "metrics": m0,
                    "seeds": list(seeds),
                    "racing_pruned": True,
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

        srch.tell(params, sc)
        n_evals += 1

        history.append({
            "iteration": it,
            "params": dict(params),
            "score": float(sc),
            "metrics": metrics,
            "seeds": list(seeds),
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
