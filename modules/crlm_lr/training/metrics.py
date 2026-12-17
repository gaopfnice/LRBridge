"""Binary interaction metrics and fold-level cross-validation summaries."""

from typing import Any

import numpy as np
from sklearn.metrics import (
    accuracy_score,
    average_precision_score,
    f1_score,
    precision_score,
    recall_score,
    roc_auc_score,
)


METRIC_NAMES = ("auc", "aupr", "precision", "recall", "accuracy", "f1")


def compute_binary_metrics(
    y_true: np.ndarray, y_prob: np.ndarray, threshold: float = 0.5,
) -> dict[str, float]:
    y_true, y_prob = np.asarray(y_true), np.asarray(y_prob)
    if y_true.shape != y_prob.shape or y_true.size == 0:
        raise ValueError(f"expected matching, nonempty labels and probabilities, got {y_true.shape}, {y_prob.shape}")
    if not np.isfinite(y_prob).all():
        raise ValueError("y_prob contains NaN or Inf")
    if not np.isfinite(threshold):
        raise ValueError(f"threshold must be finite, got {threshold}")
    if np.unique(y_true).size != 2:
        raise ValueError("binary metrics require exactly two classes in y_true")

    y_pred = (y_prob >= threshold).astype(np.int64)
    return {
        "auc": float(roc_auc_score(y_true, y_prob)),
        "aupr": float(average_precision_score(y_true, y_prob)),
        "precision": float(precision_score(y_true, y_pred, zero_division=0)),
        "recall": float(recall_score(y_true, y_pred, zero_division=0)),
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "f1": float(f1_score(y_true, y_pred, zero_division=0)),
    }


def _metric_stats(rows: list[dict[str, float]]) -> dict[str, dict[str, float]]:
    values = np.array([[row[m] for m in METRIC_NAMES] for row in rows], dtype=np.float64)
    if not np.isfinite(values).all():
        raise ValueError("fold metrics contain NaN or Inf")
    means = values.mean(axis=0)
    stds = values.std(axis=0, ddof=1 if len(rows) > 1 else 0)
    return {
        "mean": dict(zip(METRIC_NAMES, means.tolist(), strict=True)),
        "std": dict(zip(METRIC_NAMES, stds.tolist(), strict=True)),
    }


def aggregate_cv_metrics(
    fold_results: list[dict[str, Any]], benchmark_targets: dict[str, float] | None = None,
) -> dict[str, Any]:
    """Weight each completed fold equally. SD uses ddof=1 for multiple folds and is 0.0 for one."""
    if not fold_results:
        raise ValueError("cannot aggregate metrics without a completed fold")
    summary: dict[str, Any] = {
        "n_folds": len(fold_results), **_metric_stats([fold["metrics"] for fold in fold_results]),
    }
    for branch in ("seq", "graph"):
        key = f"{branch}_metrics"
        rows = [fold[key] for fold in fold_results if fold.get(key) is not None]
        if rows:
            summary[f"{branch}_branch"] = _metric_stats(rows)

    weights = [fold["fusion_weights"] for fold in fold_results if fold.get("fusion_weights") is not None]
    if weights:
        values = np.asarray(weights, dtype=np.float64)
        if values.shape != (len(weights), 2) or not np.isfinite(values).all():
            raise ValueError("expected two finite fusion weights per fold")
        summary["fusion_weights"] = values.mean(axis=0).tolist()

    brier_scores = [fold["brier_score"] for fold in fold_results if fold.get("brier_score") is not None]
    if brier_scores:
        brier_arr = np.asarray(brier_scores, dtype=np.float64)
        if brier_arr.ndim != 1 or not np.isfinite(brier_arr).all():
            raise ValueError("fold brier_score values contain NaN or Inf")
        summary["brier_score"] = {
            "mean": float(brier_arr.mean()),
            "std": float(brier_arr.std(ddof=1 if len(brier_arr) > 1 else 0)),
        }

    if benchmark_targets is not None:
        if not all(np.isfinite(target) for target in benchmark_targets.values()):
            raise ValueError("benchmark targets contain NaN or Inf")
        delta = {m: summary["mean"][m] - target for m, target in benchmark_targets.items()}
        summary["benchmark_targets"] = dict(benchmark_targets)
        summary["delta_vs_target"] = delta
        summary["within_002"] = {m: difference >= -0.02 for m, difference in delta.items()}
    return summary


def format_summary_markdown(
    dataset_display_name: str, extractor_name: str, mode: str, summary: dict[str, Any],
) -> str:
    branches = [
        (key, label) for key, label in (("seq_branch", "Sequence"), ("graph_branch", "Graph"))
        if key in summary
    ]
    targets = summary.get("benchmark_targets", {})
    columns = ["Metric", "Mean", "SD", *(f"{label} (mean ± SD)" for _, label in branches)]
    if targets:
        columns.extend(["Target", "Mean − target", "At least target − 0.02"])
    lines = [
        f"# {dataset_display_name} cross-validation",
        "",
        f"Extractor `{extractor_name}` · Mode `{mode}` · {summary['n_folds']} completed folds",
        "",
        "| " + " | ".join(columns) + " |",
        "| " + " | ".join(["---", *["---:"] * (len(columns) - 1)]) + " |",
    ]
    for m in METRIC_NAMES:
        name = m.upper() if m in ("auc", "aupr", "f1") else m.capitalize()
        cells = [name, f"{summary['mean'][m]:.4f}", f"{summary['std'][m]:.4f}"]
        for key, _ in branches:
            branch = summary[key]
            cells.append(f"{branch['mean'][m]:.4f} ± {branch['std'][m]:.4f}")
        if m in targets:
            cells.extend([
                f"{targets[m]:.4f}", f"{summary['delta_vs_target'][m]:+.4f}",
                "Yes" if summary["within_002"][m] else "No",
            ])
        elif targets:
            cells.extend(["—", "—", "—"])
        lines.append("| " + " | ".join(cells) + " |")
    if "fusion_weights" in summary:
        seq, graph = summary["fusion_weights"]
        lines.extend(["", f"Mean fusion weights were {seq:.4f} for sequence and {graph:.4f} for graph."])
    return "\n".join(lines) + "\n"
