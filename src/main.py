# Author: Emrullah Erce Dutkan

import argparse
import math
from dataclasses import dataclass

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
except Exception:  # pragma: no cover - optional for --plot
    plt = None
    Ellipse = None


@dataclass
class GMMParams:
    weights: np.ndarray
    means: np.ndarray
    covariances: np.ndarray


def logsumexp(a, axis=None, keepdims=False):
    a_max = np.max(a, axis=axis, keepdims=True)
    stable = a - a_max
    s = np.log(np.sum(np.exp(stable), axis=axis, keepdims=True)) + a_max
    if not keepdims:
        s = np.squeeze(s, axis=axis)
    return s


def cholesky_with_reg(cov, reg_eps, max_tries=5):
    d = cov.shape[0]
    jitter = reg_eps
    for _ in range(max_tries):
        try:
            return np.linalg.cholesky(cov + jitter * np.eye(d)), jitter
        except np.linalg.LinAlgError:
            jitter *= 10.0
    return np.linalg.cholesky(cov + jitter * np.eye(d)), jitter


def log_gaussian_density(x, mean, cov, reg_eps):
    d = x.shape[1]
    chol, _ = cholesky_with_reg(cov, reg_eps)
    diff = x - mean
    sol = np.linalg.solve(chol, diff.T)
    maha = np.sum(sol ** 2, axis=0)
    log_det = 2.0 * np.sum(np.log(np.diag(chol)))
    return -0.5 * (d * math.log(2.0 * math.pi) + log_det + maha)


def e_step(x, params, reg_eps):
    n, k = x.shape[0], params.weights.shape[0]
    log_resp = np.zeros((n, k))
    for j in range(k):
        log_prob = log_gaussian_density(x, params.means[j], params.covariances[j], reg_eps)
        log_resp[:, j] = math.log(params.weights[j]) + log_prob
    log_norm = logsumexp(log_resp, axis=1, keepdims=True)
    resp = np.exp(log_resp - log_norm)
    log_likelihood = np.sum(log_norm)
    return resp, log_likelihood


def m_step(x, resp, reg_eps, min_nk, rng):
    n, d = x.shape
    k = resp.shape[1]
    nk = np.sum(resp, axis=0)
    weights = nk / n
    means = np.zeros((k, d))
    covariances = np.zeros((k, d, d))

    empirical_cov = np.cov(x.T, bias=True) + reg_eps * np.eye(d)

    for j in range(k):
        if nk[j] < min_nk:
            means[j] = x[rng.integers(0, n)]
            covariances[j] = empirical_cov
            weights[j] = 1.0 / k
            continue
        resp_j = resp[:, j][:, None]
        means[j] = np.sum(resp_j * x, axis=0) / nk[j]
        diff = x - means[j]
        cov = (resp_j * diff).T @ diff / nk[j]
        covariances[j] = cov + reg_eps * np.eye(d)

    weights = np.maximum(weights, 1e-12)
    weights /= np.sum(weights)
    return GMMParams(weights=weights, means=means, covariances=covariances)


def kmeans_like_init(x, k, rng, n_iter=5):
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


def initialize_params(x, k, rng, init_method, reg_eps):
    n, d = x.shape
    weights = np.ones(k) / k
    if init_method == "kmeans-like":
        means = kmeans_like_init(x, k, rng)
    else:
        means = x[rng.choice(n, size=k, replace=False)].copy()
    empirical_cov = np.cov(x.T, bias=True) + reg_eps * np.eye(d)
    covariances = np.stack([empirical_cov.copy() for _ in range(k)], axis=0)
    return GMMParams(weights=weights, means=means, covariances=covariances)


def generate_synthetic_data(n_samples, k_true, seed):
    rng = np.random.default_rng(seed)
    weights = rng.dirichlet(alpha=np.ones(k_true))
    means = rng.uniform(-6.0, 6.0, size=(k_true, 2))
    covariances = []
    for _ in range(k_true):
        a = rng.normal(size=(2, 2))
        cov = a @ a.T + 0.5 * np.eye(2)
        covariances.append(cov)
    covariances = np.stack(covariances, axis=0)

    counts = rng.multinomial(n_samples, weights)
    x = []
    labels = []
    for k, count in enumerate(counts):
        samples = rng.multivariate_normal(means[k], covariances[k], size=count)
        x.append(samples)
        labels.extend([k] * count)
    x = np.vstack(x)
    labels = np.array(labels)
    order = rng.permutation(n_samples)
    return x[order], labels[order]


def standardize_data(x):
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std_safe = np.where(std > 0.0, std, 1.0)
    return (x - mean) / std_safe, mean, std_safe


def plot_clusters(x, labels, params):
    if plt is None:
        raise RuntimeError("matplotlib is required for plotting")
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x[:, 0], x[:, 1], c=labels, s=18, cmap="tab10", alpha=0.8)
    ax.set_title("GMM clustering results")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

    if Ellipse is not None:
        for k in range(params.means.shape[0]):
            mean = params.means[k]
            cov = params.covariances[k]
            vals, vecs = np.linalg.eigh(cov)
            order = vals.argsort()[::-1]
            vals = vals[order]
            vecs = vecs[:, order]
            angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
            width, height = 2.0 * 2.0 * np.sqrt(np.maximum(vals, 0.0))
            ell = Ellipse(xy=mean, width=width, height=height, angle=angle, fill=False, lw=2)
            ax.add_patch(ell)
    return fig


def plot_log_likelihood(log_likelihoods):
    if plt is None:
        raise RuntimeError("matplotlib is required for plotting")
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(log_likelihoods) + 1), log_likelihoods, marker="o")
    ax.set_xlabel("iteration")
    ax.set_ylabel("log-likelihood")
    ax.set_title("EM convergence")
    return fig


def fit_gmm(x, k, max_iter, tol, reg_eps, init_method, seed):
    rng = np.random.default_rng(seed)
    params = initialize_params(x, k, rng, init_method, reg_eps)
    log_likelihoods = []
    prev_ll = None
    min_nk = max(1e-6, 1e-3 * x.shape[0] / k)

    for iteration in range(1, max_iter + 1):
        resp, ll = e_step(x, params, reg_eps)
        log_likelihoods.append(ll)
        if prev_ll is not None:
            improvement = ll - prev_ll
            if abs(improvement) < tol * (1.0 + abs(prev_ll)):
                return params, resp, log_likelihoods, iteration
        params = m_step(x, resp, reg_eps, min_nk, rng)
        prev_ll = ll

    return params, resp, log_likelihoods, max_iter


def summarize_params(params):
    lines = []
    for k in range(params.weights.shape[0]):
        lines.append(f"component {k}: weight={params.weights[k]:.4f}")
        lines.append(f"  mean={np.array2string(params.means[k], precision=4)}")
        lines.append(f"  cov diag={np.array2string(np.diag(params.covariances[k]), precision=4)}")
    return "\n".join(lines)


def parse_args():
    parser = argparse.ArgumentParser(description="GMM with EM from scratch")
    parser.add_argument("--n-samples", type=int, default=600)
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--k-true", type=int, default=3)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--reg-eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--init", type=str, default="random", choices=["random", "kmeans-like"])
    return parser.parse_args()


def main():
    args = parse_args()

    x, _ = generate_synthetic_data(args.n_samples, args.k_true, args.seed)
    if args.standardize:
        x, _, _ = standardize_data(x)

    params, resp, log_likelihoods, iters = fit_gmm(
        x,
        args.k,
        args.max_iter,
        args.tol,
        args.reg_eps,
        args.init,
        args.seed,
    )

    labels = np.argmax(resp, axis=1)
    print(f"final iterations: {iters}")
    print(f"final log-likelihood: {log_likelihoods[-1]:.6f}")
    print("parameter summary:")
    print(summarize_params(params))

    if args.plot:
        plot_clusters(x, labels, params)
        plot_log_likelihood(log_likelihoods)
        plt.show()


if __name__ == "__main__":
    main()
