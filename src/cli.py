# Author: Emrullah Erce Dutkan

from __future__ import annotations

import argparse
import csv
import json
import os
from dataclasses import dataclass
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np

try:
    from gmm_em.model import GaussianMixtureEM
    from gmm_em.pca import PCAResult, fit_pca, transform_pca
    from gmm_em.selection import select_model
    from gmm_em.viz import plot_clusters_2d, plot_log_likelihood, plot_model_selection
except ImportError:  # pragma: no cover - fallback for python -m src.cli
    from .gmm_em.model import GaussianMixtureEM
    from .gmm_em.pca import PCAResult, fit_pca, transform_pca
    from .gmm_em.selection import select_model
    from .gmm_em.viz import plot_clusters_2d, plot_log_likelihood, plot_model_selection


@dataclass
class DatasetResult:
    x: np.ndarray
    rows: List[Dict[str, str]]
    header: List[str]


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="GMM-EM clustering and model selection")
    parser.add_argument("--demo-2d", action="store_true")
    parser.add_argument("--input", type=str, default=None)
    parser.add_argument("--output", type=str, default="clustered.csv")
    parser.add_argument("--columns", type=str, default=None)
    parser.add_argument("--use-all-numeric", action="store_true")
    parser.add_argument("--dropna", action="store_true")
    parser.add_argument("--impute-mean", action="store_true")
    parser.add_argument("--standardize", action="store_true")
    parser.add_argument("--k", type=int, default=3)
    parser.add_argument("--k-min", type=int, default=None)
    parser.add_argument("--k-max", type=int, default=None)
    parser.add_argument("--criterion", type=str, default="bic", choices=["bic", "aic"])
    parser.add_argument("--covariance-type", type=str, default="full", choices=["full", "diag", "spherical"])
    parser.add_argument("--covariance-types", type=str, default=None)
    parser.add_argument("--n-init", type=int, default=1)
    parser.add_argument("--max-iter", type=int, default=100)
    parser.add_argument("--tol", type=float, default=1e-4)
    parser.add_argument("--reg-eps", type=float, default=1e-6)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--init", type=str, default="random", choices=["random", "kmeans-like"])
    parser.add_argument("--plot", action="store_true")
    parser.add_argument("--save-model", type=str, default=None)
    parser.add_argument("--reports-dir", type=str, default="reports")
    return parser.parse_args()


def generate_synthetic_2d(n_samples: int, k_true: int, seed: int) -> Tuple[np.ndarray, np.ndarray]:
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


def _is_float(value: str) -> bool:
    if value == "":
        return True
    try:
        float(value)
        return True
    except ValueError:
        return False


def _to_float(value: str) -> float:
    if value == "":
        return float("nan")
    try:
        return float(value)
    except ValueError:
        return float("nan")


def load_csv(path: str) -> Tuple[List[Dict[str, str]], List[str]]:
    with open(path, "r", newline="") as f:
        reader = csv.DictReader(f)
        rows = [row for row in reader]
        header = reader.fieldnames or []
    return rows, header


def select_columns(rows: List[Dict[str, str]], header: List[str], columns: Optional[str], use_all_numeric: bool) -> List[str]:
    if columns:
        requested = [c.strip() for c in columns.split(",") if c.strip()]
        missing = [c for c in requested if c not in header]
        if missing:
            raise ValueError(f"Columns not found in CSV: {missing}")
        return requested
    if use_all_numeric:
        numeric_cols: List[str] = []
        for col in header:
            if all(_is_float(row.get(col, "")) for row in rows):
                numeric_cols.append(col)
        if not numeric_cols:
            raise ValueError("No fully numeric columns found")
        return numeric_cols
    raise ValueError("Provide --columns or --use-all-numeric")


def build_matrix(rows: List[Dict[str, str]], columns: Sequence[str]) -> np.ndarray:
    data = [[_to_float(row.get(col, "")) for col in columns] for row in rows]
    return np.asarray(data, dtype=float)


def handle_missing_values(
    x: np.ndarray,
    rows: List[Dict[str, str]],
    dropna: bool,
    impute_mean: bool,
) -> DatasetResult:
    if dropna and impute_mean:
        raise ValueError("Choose only one of --dropna or --impute-mean")
    if np.isnan(x).any():
        if dropna:
            mask = ~np.isnan(x).any(axis=1)
            x = x[mask]
            rows = [row for row, keep in zip(rows, mask) if keep]
        elif impute_mean:
            col_means = np.nanmean(x, axis=0)
            col_means = np.where(np.isnan(col_means), 0.0, col_means)
            inds = np.where(np.isnan(x))
            x[inds] = np.take(col_means, inds[1])
        else:
            raise ValueError("Missing values found. Use --dropna or --impute-mean.")
    return DatasetResult(x=x, rows=rows, header=list(rows[0].keys()) if rows else [])


def standardize(x: np.ndarray) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    mean = np.mean(x, axis=0)
    std = np.std(x, axis=0)
    std_safe = np.where(std > 0.0, std, 1.0)
    return (x - mean) / std_safe, mean, std_safe


def project_for_plot(
    x: np.ndarray,
    model: GaussianMixtureEM,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, str]:
    d = x.shape[1]
    if d == 2:
        return x, model.means_, _to_full_covariances(model), model.covariance_type

    pca = fit_pca(x, n_components=2)
    x_proj = transform_pca(x, pca)
    means_proj, covs_proj = _project_params(pca, model)
    return x_proj, means_proj, covs_proj, "full"


def _to_full_covariances(model: GaussianMixtureEM) -> np.ndarray:
    if model.covariance_type == "full":
        return model.covariances_
    if model.covariance_type == "diag":
        return np.stack([np.diag(v) for v in model.covariances_], axis=0)
    d = model.means_.shape[1]
    return np.stack([np.eye(d) * float(v) for v in model.covariances_], axis=0)


def _project_params(pca: PCAResult, model: GaussianMixtureEM) -> Tuple[np.ndarray, np.ndarray]:
    means_centered = model.means_ - pca.mean
    means_proj = means_centered @ pca.components.T
    full_covs = _to_full_covariances(model)
    covs_proj = []
    for cov in full_covs:
        cov2 = pca.components @ cov @ pca.components.T
        covs_proj.append(cov2)
    return means_proj, np.stack(covs_proj, axis=0)


def save_clustered_csv(
    path: str,
    rows: List[Dict[str, str]],
    header: List[str],
    labels: np.ndarray,
    max_resp: np.ndarray,
) -> None:
    out_header = list(header) + ["cluster_label", "max_responsibility"]
    with open(path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=out_header)
        writer.writeheader()
        for row, label, resp in zip(rows, labels, max_resp):
            out_row = dict(row)
            out_row["cluster_label"] = str(int(label))
            out_row["max_responsibility"] = f"{resp:.6f}"
            writer.writerow(out_row)


def save_run_summary(path: str, summary: Dict[str, object]) -> None:
    with open(path, "w", encoding="utf-8") as f:
        for key, value in summary.items():
            f.write(f"{key}: {value}\n")


def main() -> None:
    args = parse_args()

    if not args.demo_2d and args.input is None:
        raise ValueError("Provide --demo-2d or --input")

    if args.demo_2d:
        x, _ = generate_synthetic_2d(n_samples=600, k_true=3, seed=args.seed)
        rows = []
        header = []
    else:
        rows, header = load_csv(args.input)
        columns = select_columns(rows, header, args.columns, args.use_all_numeric)
        x = build_matrix(rows, columns)
        dataset = handle_missing_values(x, rows, args.dropna, args.impute_mean)
        x, rows = dataset.x, dataset.rows

    if args.standardize:
        x, _, _ = standardize(x)

    reports_dir = args.reports_dir
    os.makedirs(reports_dir, exist_ok=True)

    selection_used = args.k_min is not None and args.k_max is not None
    if selection_used:
        covariance_types = (
            [c.strip() for c in args.covariance_types.split(",") if c.strip()]
            if args.covariance_types
            else ["full", "diag", "spherical"]
        )
        result = select_model(
            x,
            args.k_min,
            args.k_max,
            args.criterion,
            covariance_types,
            {
                "max_iter": args.max_iter,
                "tol": args.tol,
                "reg_eps": args.reg_eps,
                "n_init": args.n_init,
                "init_method": args.init,
                "seed": args.seed,
            },
        )
        model = result.best_model
        selection_records = result.records
    else:
        model = GaussianMixtureEM(
            n_components=args.k,
            covariance_type=args.covariance_type,
            max_iter=args.max_iter,
            tol=args.tol,
            reg_eps=args.reg_eps,
            n_init=args.n_init,
            init_method=args.init,
            random_state=args.seed,
        )
        model.fit(x)
        selection_records = []

    responsibilities = model.predict_proba(x)
    labels = np.argmax(responsibilities, axis=1)
    max_resp = np.max(responsibilities, axis=1)

    if args.input is not None:
        save_clustered_csv(args.output, rows, header, labels, max_resp)

    if args.save_model:
        model.save(args.save_model)

    print(f"final iterations: {model.n_iter_}")
    print(f"final log-likelihood: {model.lower_bound_:.6f}")
    print(f"covariance_type: {model.covariance_type}")

    if args.plot:
        x_plot, means_plot, covs_plot, cov_type_plot = project_for_plot(x, model)
        fig_clusters = plot_clusters_2d(
            x_plot,
            labels,
            means_plot,
            covs_plot,
            cov_type_plot,
            "GMM clustering",
        )
        fig_clusters.savefig(os.path.join(reports_dir, "clusters.png"), dpi=150, bbox_inches="tight")

        fig_ll = plot_log_likelihood(model.log_likelihoods_, "EM convergence")
        fig_ll.savefig(os.path.join(reports_dir, "loglik.png"), dpi=150, bbox_inches="tight")

        if selection_used:
            best_by_k: Dict[int, float] = {}
            for record in selection_records:
                k_val = int(record["k"])
                score_val = float(record["score"])
                best_by_k[k_val] = min(score_val, best_by_k.get(k_val, float("inf")))
            ks = sorted(best_by_k.keys())
            scores = [best_by_k[k_val] for k_val in ks]
            fig_sel = plot_model_selection(ks, scores, args.criterion)
            fig_sel.savefig(os.path.join(reports_dir, "model_selection.png"), dpi=150, bbox_inches="tight")

    summary = {
        "n_samples": x.shape[0],
        "n_features": x.shape[1],
        "n_components": model.n_components,
        "covariance_type": model.covariance_type,
        "max_iter": args.max_iter,
        "tol": args.tol,
        "reg_eps": args.reg_eps,
        "n_init": args.n_init,
        "final_iter": model.n_iter_,
        "final_log_likelihood": f"{model.lower_bound_:.6f}",
        "selection_used": selection_used,
    }
    save_run_summary(os.path.join(reports_dir, "run_summary.txt"), summary)

    if selection_records:
        table_path = os.path.join(reports_dir, "model_selection.json")
        with open(table_path, "w", encoding="utf-8") as f:
            json.dump(selection_records, f, indent=2)


if __name__ == "__main__":
    main()
