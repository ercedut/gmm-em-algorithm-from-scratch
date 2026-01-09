# Author: Emrullah Erce Dutkan

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass
class PCAResult:
    components: np.ndarray
    mean: np.ndarray


def fit_pca(x: np.ndarray, n_components: int = 2) -> PCAResult:
    """Fit PCA using SVD and return components and mean."""
    x = np.asarray(x, dtype=float)
    mean = np.mean(x, axis=0)
    centered = x - mean
    _, _, vt = np.linalg.svd(centered, full_matrices=False)
    components = vt[:n_components]
    return PCAResult(components=components, mean=mean)


def transform_pca(x: np.ndarray, pca: PCAResult) -> np.ndarray:
    """Project data onto PCA components."""
    x = np.asarray(x, dtype=float)
    return (x - pca.mean) @ pca.components.T
