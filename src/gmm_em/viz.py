# Author: Emrullah Erce Dutkan

from __future__ import annotations

import math
from typing import Iterable, List, Optional

import numpy as np

try:
    import matplotlib.pyplot as plt
    from matplotlib.patches import Ellipse
except Exception:  # pragma: no cover - optional plotting
    plt = None
    Ellipse = None


def _require_matplotlib() -> None:
    if plt is None or Ellipse is None:
        raise RuntimeError("matplotlib is required for plotting")


def plot_clusters_2d(
    x: np.ndarray,
    labels: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    covariance_type: str,
    title: str,
) -> "plt.Figure":
    """Plot 2D clustered data with covariance ellipses."""
    _require_matplotlib()
    fig, ax = plt.subplots(figsize=(7, 6))
    ax.scatter(x[:, 0], x[:, 1], c=labels, s=18, cmap="tab10", alpha=0.8)
    ax.set_title(title)
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")

    for k in range(means.shape[0]):
        if covariance_type == "full":
            cov = covariances[k]
        elif covariance_type == "diag":
            cov = np.diag(covariances[k])
        else:
            cov = np.eye(2) * float(covariances[k])
        _add_ellipse(ax, means[k], cov)

    return fig


def _add_ellipse(ax: "plt.Axes", mean: np.ndarray, cov: np.ndarray) -> None:
    vals, vecs = np.linalg.eigh(cov)
    order = vals.argsort()[::-1]
    vals = vals[order]
    vecs = vecs[:, order]
    angle = math.degrees(math.atan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2.0 * 2.0 * np.sqrt(np.maximum(vals, 0.0))
    ell = Ellipse(xy=mean, width=width, height=height, angle=angle, fill=False, lw=2)
    ax.add_patch(ell)


def plot_log_likelihood(log_likelihoods: Iterable[float], title: str) -> "plt.Figure":
    """Plot EM log-likelihood over iterations."""
    _require_matplotlib()
    log_list = list(log_likelihoods)
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(range(1, len(log_list) + 1), log_list, marker="o")
    ax.set_xlabel("iteration")
    ax.set_ylabel("log-likelihood")
    ax.set_title(title)
    return fig


def plot_model_selection(
    ks: List[int],
    scores: List[float],
    criterion: str,
) -> "plt.Figure":
    """Plot model selection scores over K."""
    _require_matplotlib()
    fig, ax = plt.subplots(figsize=(7, 4))
    ax.plot(ks, scores, marker="o")
    ax.set_xlabel("k")
    ax.set_ylabel(criterion)
    ax.set_title("Model selection")
    return fig
