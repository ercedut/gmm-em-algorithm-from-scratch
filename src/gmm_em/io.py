# Author: Emrullah Erce Dutkan

from __future__ import annotations

import json
from typing import Any, Dict

import numpy as np


def save_model(
    path: str,
    weights: np.ndarray,
    means: np.ndarray,
    covariances: np.ndarray,
    metadata: Dict[str, Any],
) -> None:
    """Save model arrays and metadata to a NPZ file."""
    payload = json.dumps(metadata)
    np.savez(
        path,
        weights=weights,
        means=means,
        covariances=covariances,
        metadata=np.array(payload, dtype=object),
    )


def load_model(path: str) -> Dict[str, Any]:
    """Load model arrays and metadata from a NPZ file."""
    with np.load(path, allow_pickle=True) as data:
        metadata_raw = data["metadata"].item()
        metadata = json.loads(metadata_raw)
        return {
            "weights": data["weights"],
            "means": data["means"],
            "covariances": data["covariances"],
            "metadata": metadata,
        }
