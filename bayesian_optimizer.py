import numpy as np
import logging
from math_utils import pairwise_sqeuclidean, norm_cdf, norm_pdf

logger = logging.getLogger("ts_forecast")


class GaussianProcess:
    def __init__(self, length_scale=1.0, sigma_f=1.0, noise=1e-5):
        self.ls = length_scale
        self.sf = sigma_f
        self.noise = noise
        self.X = []
        self.y = []

    def kernel(self, X1, X2):
        sqdist = pairwise_sqeuclidean(X1, X2)
        return self.sf**2 * np.exp(-0.5 / self.ls**2 * sqdist)

    def fit(self, X, y):
        self.X = np.array(X)
        self.y = np.array(y)
        K = self.kernel(self.X, self.X) + self.noise * np.eye(len(self.X))
        self.L = np.linalg.cholesky(K)
        self.alpha = np.linalg.solve(K, self.y)

    def predict(self, X_new):
        X_new = np.atleast_2d(X_new)
        K_s = self.kernel(X_new, self.X)
        K_ss = self.kernel(X_new, X_new)
        mu = K_s @ self.alpha
        v = np.linalg.solve(self.L @ self.L.T, K_s.T)
        sigma2 = np.diag(K_ss) - np.sum(K_s * v.T, axis=1)
        sigma2 = np.maximum(sigma2, 1e-10)
        return mu.flatten(), np.sqrt(sigma2).flatten()


class BayesianOptimizer:
    def __init__(self, param_bounds, n_init=8, n_iter=15, xi=0.01):
        self.bounds = param_bounds
        self.n_init = n_init
        self.n_iter = n_iter
        self.xi = xi
        self.X = []
        self.y = []
        self.gp = GaussianProcess()

    def _scale(self, params_dict):
        vec = []
        for name, (low, high) in self.bounds.items():
            val = params_dict[name]
            if isinstance(low, list):
                idx = low.index(val)
                vec.append(idx / max(len(low) - 1, 1))
            else:
                vec.append((val - low) / (high - low + 1e-10))
        return np.array(vec)

    def _unscale(self, vec):
        params = {}
        i = 0
        for name, (low, high) in self.bounds.items():
            if isinstance(low, list):
                idx = int(round(vec[i] * max(len(low) - 1, 1)))
                idx = min(idx, len(low) - 1)
                params[name] = self._to_native(low[idx])
            else:
                params[name] = self._to_native(low + vec[i] * (high - low + 1e-10))
            i += 1
        return params

    def _to_native(self, val):
        if isinstance(val, (np.integer,)):
            return int(val)
        if isinstance(val, (np.floating,)):
            return float(val)
        if isinstance(val, np.ndarray):
            return val.tolist()
        return val

    def _random_params(self):
        params = {}
        for name, (low, high) in self.bounds.items():
            if isinstance(low, list):
                val = np.random.choice(low)
            else:
                val = float(np.random.uniform(low, high))
            params[name] = self._to_native(val)
        return params

    def _expected_improvement(self, x):
        mu, sigma = self.gp.predict([x])
        mu, sigma = mu[0], sigma[0]
        if sigma <= 0:
            return 0.0
        f_min = np.min(self.y)
        Z = (f_min - mu - self.xi) / sigma
        ei = (f_min - mu - self.xi) * norm_cdf(Z) + sigma * norm_pdf(Z)
        return max(float(ei), 0.0)

    def optimize(self, objective_func, verbose=True):
        # Initial random
        for i in range(self.n_init):
            params = self._random_params()
            score = objective_func(params)
            self.X.append(self._scale(params))
            self.y.append(score)
            if verbose:
                logger.info(f"BO init {i+1}/{self.n_init}: score={score:.6f}")

        # Main loop
        for it in range(self.n_iter):
            self.gp.fit(np.array(self.X), np.array(self.y))
            best_ei = -1.0
            best_candidate = None
            for _ in range(1000):
                candidate = np.random.uniform(0, 1, len(self.bounds))
                ei = self._expected_improvement(candidate)
                if ei > best_ei:
                    best_ei = ei
                    best_candidate = candidate
            if best_candidate is None:
                logger.warning("Не найдено кандидатов с EI>0")
                break
            params = self._unscale(best_candidate)
            score = objective_func(params)
            self.X.append(best_candidate)
            self.y.append(score)
            if verbose:
                logger.info(f"BO iter {it+1}/{self.n_iter}: EI={best_ei:.6f}, score={score:.6f}")
            if best_ei < 1e-6:
                logger.info("Ранняя остановка BO: EI < 1e-6")
                break

        best_idx = int(np.argmin(self.y))
        best_params = self._unscale(self.X[best_idx])
        best_score = self.y[best_idx]
        if verbose:
            logger.info(f"BO завершён: лучший score={best_score:.6f}, params={best_params}")
        return best_params, best_score