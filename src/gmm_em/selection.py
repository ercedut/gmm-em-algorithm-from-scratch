# Author: Emrullah Erce Dutkan

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Sequence, Tuple

import numpy as np

from .model import GaussianMixtureEM


@dataclass
class SelectionResult:
    best_model: GaussianMixtureEM
    records: List[Dict[str, object]]


def select_model(
    x: np.ndarray,
    k_min: int,
    k_max: int,
    criterion: str,
    covariance_types: Sequence[str],
    base_params: Dict[str, float],
) -> SelectionResult:
    """Fit models across K and covariance types using BIC or AIC."""
    records: List[Dict[str, object]] = []
    best_score = float("inf")
    best_model = None

    for k in range(k_min, k_max + 1):
        for cov_type in covariance_types:
            model = GaussianMixtureEM(
                n_components=k,
                covariance_type=cov_type,
                max_iter=int(base_params["max_iter"]),
                tol=float(base_params["tol"]),
                reg_eps=float(base_params["reg_eps"]),
                n_init=int(base_params["n_init"]),
                init_method=str(base_params["init_method"]),
                random_state=int(base_params["seed"]),
            )
            model.fit(x)
            if criterion == "bic":
                score = model.bic(x)
            else:
                score = model.aic(x)
            records.append({"k": int(k), "score": float(score), "covariance_type": cov_type})
            if score < best_score:
                best_score = score
                best_model = model

    if best_model is None:
        raise RuntimeError("Model selection failed to fit any model")

    return SelectionResult(best_model=best_model, records=records)
