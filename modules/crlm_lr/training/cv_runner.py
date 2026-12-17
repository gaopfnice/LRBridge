"""Run or resume repeated cross-validation over persisted dataset splits."""

import json
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any, BinaryIO

import numpy as np
import torch
import yaml

from crlm_lr.data.schema import content_sha256, load_canonical
from crlm_lr.data.splits import load_splits
from crlm_lr.features.store import FeatureBundle, load_feature_bundle
from crlm_lr.training.metrics import aggregate_cv_metrics, format_summary_markdown
from crlm_lr.training.trainer import prepare_model_inputs, train_and_evaluate_fold


PROJECT_ROOT = Path(__file__).resolve().parents[3]


def feature_bundle_sha256(features: FeatureBundle) -> str:
    """Hash global feature matrices and bundle metadata to detect regenerated .h5 files."""
    return content_sha256(
        {
            "dataset_name": features.dataset_name,
            "dataset_sha256": features.dataset_sha256,
            "extractor_name": features.extractor_name,
            "has_residue_features": features.has_residue_features,
            "hidden_dim": features.hidden_dim,
            "residue_cap": features.residue_cap,
            "metadata": features.metadata,
        },
        {
            "ligand_global": features.ligand_global,
            "receptor_global": features.receptor_global,
        },
    )


@contextmanager
def _atomic_file(path: Path) -> Iterator[BinaryIO]:
    tmp = NamedTemporaryFile(dir=path.parent, prefix=f".{path.name}.", delete=False)
    tmp_path = Path(tmp.name)
    try:
        with tmp:
            yield tmp
        tmp_path.replace(path)
    finally:
        tmp_path.unlink(missing_ok=True)


def _write_json(path: Path, data: dict[str, Any]) -> None:
    with _atomic_file(path) as stream:
        stream.write((json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False) + "\n").encode("utf-8"))


def _completed_fold(path: Path, identity: dict[str, Any], expected_n_test: int) -> dict[str, Any] | None:
    if not path.exists():
        return None
    with path.open(encoding="utf-8") as stream:
        result = json.load(stream)
    if any(result.get(key) != value for key, value in identity.items()):
        return None
    predictions = path.with_name(f"{path.stem}_preds.npz")
    if not predictions.is_file():
        raise FileNotFoundError(f"missing predictions for completed fold {path}: {predictions}")
    with np.load(predictions, allow_pickle=False) as archive:
        for key in ("test_probs", "test_labels", "test_pairs"):
            if key not in archive or len(archive[key]) != expected_n_test:
                raise ValueError(
                    f"{predictions}: expected {expected_n_test} entries for {key}, "
                    f"got {len(archive[key]) if key in archive else 'missing'}"
                )
    return result


def run_cv_experiment(
    dataset_key: str, extractor_h5: Path, out_dir: Path, datasets_config: Path, model_config: Path,
    device_str: str = "auto", repeat_start: int = 0, repeat_end: int | None = None,
    overrides: dict[str, Any] | None = None, splits_path: Path | None = None,
) -> dict[str, Any]:
    """Run the half-open repeat range. Each model configuration has its own output directory."""
    with datasets_config.open(encoding="utf-8") as stream:
        datasets_cfg = yaml.safe_load(stream)
    with model_config.open(encoding="utf-8") as stream:
        cfg = yaml.safe_load(stream)
    for section, options in (overrides or {}).items():
        cfg[section].update(options)

    spec = datasets_cfg["datasets"][dataset_key]
    processed_dir = PROJECT_ROOT / datasets_cfg["processed_root"] / dataset_key
    dataset = load_canonical(processed_dir)
    if dataset.dataset_name != dataset_key:
        raise ValueError(f"{processed_dir}: expected dataset {dataset_key}, got {dataset.dataset_name}")
    resolved_splits = splits_path if splits_path is not None else processed_dir / "splits.npz"
    splits = load_splits(resolved_splits, expected_dataset_sha256=dataset.dataset_sha256)
    features = load_feature_bundle(
        extractor_h5, expected_dataset_sha256=dataset.dataset_sha256,
        expected_n_ligands=len(dataset.ligand_ids), expected_n_receptors=len(dataset.receptor_ids),
    )
    if repeat_end is None:
        repeat_end = splits.n_repeats
    if not 0 <= repeat_start <= repeat_end <= splits.n_repeats:
        raise ValueError(f"repeat range [{repeat_start}, {repeat_end}) outside {splits.n_repeats} repeats")
    if device_str == "auto":
        device_str = "cuda" if torch.cuda.is_available() else "cpu"
    device = torch.device(device_str)

    folds_dir = out_dir / "folds"
    folds_dir.mkdir(parents=True, exist_ok=True)
    metadata = {
        "dataset_key": dataset_key,
        "dataset_sha256": dataset.dataset_sha256,
        "splits_sha256": splits.splits_sha256,
        "extractor_name": features.extractor_name,
        "features_sha256": feature_bundle_sha256(features),
    }
    identity = {**metadata, "cfg": cfg}
    _write_json(out_dir / "run_meta.json", identity)
    for r in range(repeat_start, repeat_end):
        for f in range(splits.n_folds):
            stem = f"r{r:02d}_f{f}"
            checkpoint = folds_dir / f"{stem}.json"
            expected_n_test = int((splits.fold_ids[r] == f).sum())
            if _completed_fold(checkpoint, identity, expected_n_test) is not None:
                continue
            result = train_and_evaluate_fold(dataset, splits, features, r, f, cfg, device)
            predictions = {key: result.pop(key) for key in ("test_probs", "test_labels", "test_pairs")}
            # Publish the JSON completion marker only after all predictions are in place.
            with _atomic_file(folds_dir / f"{stem}_preds.npz") as stream:
                np.savez_compressed(stream, **predictions)
                checkpoint.unlink(missing_ok=True)
            _write_json(checkpoint, {**identity, **result})

    folds = []
    completed_folds = []
    for r in range(splits.n_repeats):
        for f in range(splits.n_folds):
            stem = f"r{r:02d}_f{f}"
            path = folds_dir / f"{stem}.json"
            expected_n_test = int((splits.fold_ids[r] == f).sum())
            result = _completed_fold(path, identity, expected_n_test)
            if result is not None:
                folds.append(result)
                completed_folds.append(stem)
    mode = cfg["model"]["mode"]
    summary = {
        **metadata, "mode": mode, "completed_folds": completed_folds,
        **aggregate_cv_metrics(folds, spec.get("benchmark_targets")),
    }
    _write_json(out_dir / "summary.json", summary)
    markdown = format_summary_markdown(dataset.display_name, features.extractor_name, mode, summary)
    with _atomic_file(out_dir / "summary.md") as stream:
        stream.write(markdown.encode("utf-8"))
    return summary
