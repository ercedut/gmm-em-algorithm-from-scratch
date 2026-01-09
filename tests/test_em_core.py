# Author: Emrullah Erce Dutkan

import numpy as np

from gmm_em.model import GaussianMixtureEM


def make_dataset(seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    x1 = rng.normal(loc=[-2.0, 0.0], scale=[0.5, 1.0], size=(100, 2))
    x2 = rng.normal(loc=[2.0, 3.0], scale=[1.0, 0.6], size=(120, 2))
    return np.vstack([x1, x2])


def test_log_likelihood_non_decreasing() -> None:
    x = make_dataset(1)
    model = GaussianMixtureEM(
        n_components=2,
        covariance_type="full",
        max_iter=30,
        tol=0.0,
        reg_eps=1e-6,
        n_init=1,
        init_method="random",
        random_state=1,
    )
    model.fit(x)
    diffs = np.diff(model.log_likelihoods_)
    assert np.all(diffs >= -1e-6)


def test_predict_proba_rows_sum_to_one() -> None:
    x = make_dataset(2)
    model = GaussianMixtureEM(n_components=2, random_state=2)
    model.fit(x)
    resp = model.predict_proba(x)
    row_sums = np.sum(resp, axis=1)
    assert np.allclose(row_sums, 1.0, atol=1e-6)


def test_save_load_round_trip(tmp_path) -> None:
    x = make_dataset(3)
    model = GaussianMixtureEM(n_components=2, random_state=3)
    model.fit(x)
    path = tmp_path / "model.npz"
    model.save(str(path))

    loaded = GaussianMixtureEM.load(str(path))
    preds_original = model.predict(x)
    preds_loaded = loaded.predict(x)
    assert np.array_equal(preds_original, preds_loaded)
