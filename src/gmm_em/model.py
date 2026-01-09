# Author: Emrullah Erce Dutkan

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Dict, List, Optional, Tuple

import numpy as np

from .io import load_model, save_model


@dataclass
class FitResult:
    log_likelihoods: List[float]
    n_iter: int
    converged: bool


def _logsumexp(a: np.ndarray, axis: Optional[int] = None, keepdims: bool = False) -> np.ndarray:
    a_max = np.max(a, axis=axis, keepdims=True)
    stable = a - a_max
    s = np.log(np.sum(np.exp(stable), axis=axis, keepdims=True)) + a_max
    if not keepdims:
        s = np.squeeze(s, axis=axis)
    return s


def _cholesky_with_reg(cov: np.ndarray, reg_eps: float, max_tries: int = 5) -> np.ndarray:
    d = cov.shape[0]
    jitter = reg_eps
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(d))
        except np.linalg.LinAlgError:
            jitter *= 10.0
    return np.linalg.cholesky(cov + jitter * np.eye(d))


def _log_gaussian_full(x: np.ndarray, mean: np.ndarray, cov: np.ndarray, reg_eps: float) -> np.ndarray:
    d = x.shape[1]
    chol = _cholesky_with_reg(cov, reg_eps)
    diff = x - mean
    sol = np.linalg.solve(chol, diff.T)
    maha = np.sum(sol ** 2, axis=0)
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det + maha)


def _log_gaussian_diag(x: np.ndarray, mean: np.ndarray, var: np.ndarray, reg_eps: float) -> np.ndarray:
    var_safe = np.maximum(var, reg_eps)
    diff = x - mean
    maha = np.sum((diff ** 2) / var_safe, axis=1)
    log_det = np.sum(np.log(var_safe))
    d = x.shape[1]
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det + maha)


def _log_gaussian_spherical(
    x: np.ndarray, mean: np.ndarray, var: float, reg_eps: float
) -> np.ndarray:
    var_safe = max(var, reg_eps)
    diff = x - mean
    maha = np.sum(diff ** 2, axis=1) / var_safe
    d = x.shape[1]
    log_det = d * math.log(var_safe)
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det + maha)


def _param_count(k: int, d: int, covariance_type: str) -> int:
    weight_params = k - 1
    mean_params = k * d
    if covariance_type == "full":
        cov_params = k * (d * (d + 1)) // 2
    elif covariance_type == "diag":
        cov_params = k * d
    elif covariance_type == "spherical":
        cov_params = k
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")
    return weight_params + mean_params + cov_params


def _global_covariance(x: np.ndarray, reg_eps: float) -> np.ndarray:
    return np.cov(x.T, bias=True) + reg_eps * np.eye(x.shape[1])


def _kmeans_like_init(x: np.ndarray, k: int, rng: np.random.Generator, n_iter: int = 5) -> np.ndarray:
    n = x.shape[0]
    centers = x[rng.choice(n, size=k, replace=False)].copy()
    for _ in range(n_iter):
        dists = np.sum((x[:, None, :] - centers[None, :, :]) ** 2, axis=2)
        labels = np.argmin(dists, axis=1)
        for j in range(k):
            mask = labels == j
            if np.any(mask):
                centers[j] = np.mean(x[mask], axis=0)
            else:
                centers[j] = x[rng.integers(0, n)]
    return centers


def _initialize_params(
    x: np.ndarray,
    k: int,
    rng: np.random.Generator,
    init_method: str,
    covariance_type: str,
    reg_eps: float,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    n, d = x.shape
    weights = np.ones(k) / k
    if init_method == "kmeans-like":
        means = _kmeans_like_init(x, k, rng)
    else:
        means = x[rng.choice(n, size=k, replace=False)].copy()

    full_cov = _global_covariance(x, reg_eps)
    if covariance_type == "full":
        covariances = np.stack([full_cov.copy() for _ in range(k)], axis=0)
    elif covariance_type == "diag":
        diag = np.diag(full_cov)
        covariances = np.stack([diag.copy() for _ in range(k)], axis=0)
    elif covariance_type == "spherical":
        covariances = np.full(k, float(np.mean(np.diag(full_cov))))
    else:
        raise ValueError(f"Unsupported covariance_type: {covariance_type}")

    return weights, means, covariances


class GaussianMixtureEM:
    """Gaussian Mixture Model trained with Expectation-Maximization."""

    def __init__(
        self,
        n_components: int,
        covariance_type: str = "full",
        max_iter: int = 100,
        tol: float = 1e-4,
        reg_eps: float = 1e-6,
        n_init: int = 1,
        init_method: str = "random",
        random_state: Optional[int] = None,
    ) -> None:
        self.n_components = n_components
        self.covariance_type = covariance_type
        self.max_iter = max_iter
        self.tol = tol
        self.reg_eps = reg_eps
        self.n_init = n_init
        self.init_method = init_method
        self.random_state = random_state

        self.weights_: Optional[np.ndarray] = None
        self.means_: Optional[np.ndarray] = None
        self.covariances_: Optional[np.ndarray] = None
        self.converged_: bool = False
        self.n_iter_: int = 0
        self.log_likelihoods_: List[float] = []
        self.lower_bound_: float = -np.inf

    def _estimate_log_prob(self, x: np.ndarray) -> np.ndarray:
        if self.means_ is None or self.covariances_ is None:
            raise RuntimeError("Model is not fitted")
        k = self.n_components
        log_prob = np.zeros((x.shape[0], k))
        for j in range(k):
            if self.covariance_type == "full":
                log_prob[:, j] = _log_gaussian_full(x, self.means_[j], self.covariances_[j], self.reg_eps)
            elif self.covariance_type == "diag":
                log_prob[:, j] = _log_gaussian_diag(x, self.means_[j], self.covariances_[j], self.reg_eps)
            elif self.covariance_type == "spherical":
                log_prob[:, j] = _log_gaussian_spherical(x, self.means_[j], float(self.covariances_[j]), self.reg_eps)
            else:
                raise ValueError(f"Unsupported covariance_type: {self.covariance_type}")
        return log_prob

    def _estimate_log_weights(self) -> np.ndarray:
        if self.weights_ is None:
            raise RuntimeError("Model is not fitted")
        return np.log(self.weights_)

    def _e_step(self, x: np.ndarray) -> Tuple[np.ndarray, float]:
        log_prob = self._estimate_log_prob(x)
        log_weights = self._estimate_log_weights()
        log_resp = log_prob + log_weights
        log_norm = _logsumexp(log_resp, axis=1, keepdims=True)
        resp = np.exp(log_resp - log_norm)
        log_likelihood = float(np.sum(log_norm))
        return resp, log_likelihood

    def _m_step(
        self,
        x: np.ndarray,
        resp: np.ndarray,
        min_nk: float,
        rng: np.random.Generator,
        global_cov: np.ndarray,
    ) -> None:
        n, d = x.shape
        nk = np.sum(resp, axis=0)
        weights = nk / n
        means = np.zeros((self.n_components, d))

        if self.covariance_type == "full":
            covariances = np.zeros((self.n_components, d, d))
        elif self.covariance_type == "diag":
            covariances = np.zeros((self.n_components, d))
        elif self.covariance_type == "spherical":
            covariances = np.zeros(self.n_components)
        else:
            raise ValueError(f"Unsupported covariance_type: {self.covariance_type}")

        for j in range(self.n_components):
            if nk[j] < min_nk:
                means[j] = x[rng.integers(0, n)]
                if self.covariance_type == "full":
                    covariances[j] = global_cov
                elif self.covariance_type == "diag":
                    covariances[j] = np.diag(global_cov)
                else:
                    covariances[j] = float(np.mean(np.diag(global_cov)))
                weights[j] = 1.0 / self.n_components
                continue

            resp_j = resp[:, j][:, None]
            means[j] = np.sum(resp_j * x, axis=0) / nk[j]
            diff = x - means[j]

            if self.covariance_type == "full":
                cov = (resp_j * diff).T @ diff / nk[j]
                covariances[j] = cov + self.reg_eps * np.eye(d)
            elif self.covariance_type == "diag":
                var = np.sum(resp_j * diff ** 2, axis=0) / nk[j]
                covariances[j] = var + self.reg_eps
            else:
                var = np.sum(resp_j * np.sum(diff ** 2, axis=1, keepdims=True)) / (nk[j] * d)
                covariances[j] = float(var + self.reg_eps)

        weights = np.maximum(weights, 1e-12)
        weights /= np.sum(weights)
        self.weights_ = weights
        self.means_ = means
        self.covariances_ = covariances

    def fit(self, x: np.ndarray) -> FitResult:
        """Fit the model to data."""
        x = np.asarray(x, dtype=float)
        rng = np.random.default_rng(self.random_state)
        best_ll = -np.inf
        best_state: Dict[str, object] = {}

        for init_idx in range(self.n_init):
            init_rng = np.random.default_rng(rng.integers(0, 2**32 - 1))
            weights, means, covariances = _initialize_params(
                x,
                self.n_components,
                init_rng,
                self.init_method,
                self.covariance_type,
                self.reg_eps,
            )
            self.weights_ = weights
            self.means_ = means
            self.covariances_ = covariances

            log_likelihoods: List[float] = []
            prev_ll: Optional[float] = None
            converged = False
            global_cov = _global_covariance(x, self.reg_eps)
            min_nk = max(1e-6, 1e-3 * x.shape[0] / self.n_components)

            for iteration in range(1, self.max_iter + 1):
                resp, ll = self._e_step(x)
                log_likelihoods.append(ll)
                if prev_ll is not None:
                    improvement = ll - prev_ll
                    if abs(improvement) <= self.tol * (1.0 + abs(prev_ll)):
                        converged = True
                        break
                self._m_step(x, resp, min_nk, init_rng, global_cov)
                prev_ll = ll

            if log_likelihoods:
                final_ll = log_likelihoods[-1]
            else:
                final_ll = -np.inf

            if final_ll > best_ll:
                best_ll = final_ll
                best_state = {
                    "weights": self.weights_.copy(),
                    "means": self.means_.copy(),
                    "covariances": self.covariances_.copy(),
                    "log_likelihoods": log_likelihoods,
                    "n_iter": iteration,
                    "converged": converged,
                }

        self.weights_ = best_state["weights"]
        self.means_ = best_state["means"]
        self.covariances_ = best_state["covariances"]
        self.log_likelihoods_ = best_state["log_likelihoods"]
        self.n_iter_ = best_state["n_iter"]
        self.converged_ = bool(best_state["converged"])
        self.lower_bound_ = best_ll
        return FitResult(self.log_likelihoods_, self.n_iter_, self.converged_)

    def predict_proba(self, x: np.ndarray) -> np.ndarray:
        """Return responsibilities for each sample."""
        x = np.asarray(x, dtype=float)
        log_prob = self._estimate_log_prob(x)
        log_resp = log_prob + self._estimate_log_weights()
        log_norm = _logsumexp(log_resp, axis=1, keepdims=True)
        return np.exp(log_resp - log_norm)

    def predict(self, x: np.ndarray) -> np.ndarray:
        """Predict component labels for each sample."""
        resp = self.predict_proba(x)
        return np.argmax(resp, axis=1)

    def score_samples(self, x: np.ndarray) -> np.ndarray:
        """Compute per-sample log density under the model."""
        x = np.asarray(x, dtype=float)
        log_prob = self._estimate_log_prob(x)
        log_resp = log_prob + self._estimate_log_weights()
        return _logsumexp(log_resp, axis=1, keepdims=False)

    def score(self, x: np.ndarray) -> float:
        """Return average log-likelihood per sample."""
        return float(np.mean(self.score_samples(x)))

    def bic(self, x: np.ndarray) -> float:
        """Bayesian Information Criterion for data."""
        n, d = x.shape
        log_likelihood = float(np.sum(self.score_samples(x)))
        p = _param_count(self.n_components, d, self.covariance_type)
        return -2.0 * log_likelihood + p * math.log(n)

    def aic(self, x: np.ndarray) -> float:
        """Akaike Information Criterion for data."""
        n, d = x.shape
        log_likelihood = float(np.sum(self.score_samples(x)))
        p = _param_count(self.n_components, d, self.covariance_type)
        return -2.0 * log_likelihood + 2.0 * p

    def sample(self, n_samples: int, seed: Optional[int] = None) -> Tuple[np.ndarray, np.ndarray]:
        """Sample from the fitted model."""
        if self.weights_ is None or self.means_ is None or self.covariances_ is None:
            raise RuntimeError("Model is not fitted")
        rng = np.random.default_rng(seed)
        labels = rng.choice(self.n_components, size=n_samples, p=self.weights_)
        x = np.zeros((n_samples, self.means_.shape[1]))
        for k in range(self.n_components):
            idx = np.where(labels == k)[0]
            if idx.size == 0:
                continue
            if self.covariance_type == "full":
                samples = rng.multivariate_normal(self.means_[k], self.covariances_[k], size=idx.size)
            elif self.covariance_type == "diag":
                std = np.sqrt(np.maximum(self.covariances_[k], self.reg_eps))
                samples = rng.normal(loc=self.means_[k], scale=std, size=(idx.size, len(std)))
            else:
                std = math.sqrt(float(max(self.covariances_[k], self.reg_eps)))
                samples = rng.normal(loc=self.means_[k], scale=std, size=(idx.size, self.means_.shape[1]))
            x[idx] = samples
        return x, labels

    def save(self, path: str) -> None:
        """Save model parameters to disk."""
        if self.weights_ is None or self.means_ is None or self.covariances_ is None:
            raise RuntimeError("Model is not fitted")
        save_model(
            path,
            weights=self.weights_,
            means=self.means_,
            covariances=self.covariances_,
            metadata={
                "n_components": self.n_components,
                "covariance_type": self.covariance_type,
                "reg_eps": self.reg_eps,
            },
        )

    @classmethod
    def load(cls, path: str) -> "GaussianMixtureEM":
        """Load model parameters from disk."""
        data = load_model(path)
        n_components = int(data["metadata"]["n_components"])
        covariance_type = str(data["metadata"]["covariance_type"])
        reg_eps = float(data["metadata"]["reg_eps"])

        model = cls(n_components=n_components, covariance_type=covariance_type, reg_eps=reg_eps)
        model.weights_ = data["weights"]
        model.means_ = data["means"]
        model.covariances_ = data["covariances"]
        return model
