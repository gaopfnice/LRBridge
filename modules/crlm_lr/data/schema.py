"""Canonical ligand and receptor data in interaction-matrix order."""

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np


@dataclass(frozen=True)
class CanonicalDataset:
    dataset_name: str
    display_name: str
    species: str
    ligand_ids: list[str]
    receptor_ids: list[str]
    ligand_seqs: list[str]
    receptor_seqs: list[str]
    ligand_genes: list[str]
    receptor_genes: list[str]
    positive_pairs: np.ndarray  # [N_pos, 2], int64
    dataset_sha256: str
    audit_report: dict[str, Any]


def content_sha256(metadata: object, arrays: dict[str, np.ndarray]) -> str:
    """Hash logical content, including array names, shapes and dtypes."""
    layout = [(key, arr.dtype.str, arr.shape) for key, arr in sorted(arrays.items())]
    header = json.dumps([metadata, layout], sort_keys=True, separators=(",", ":"))
    digest = hashlib.sha256(header.encode("utf-8"))
    for key, _, _ in layout:
        digest.update(arrays[key].tobytes(order="C"))
    return digest.hexdigest()


def canonical_sha256(
    ligand_ids: list[str],
    receptor_ids: list[str],
    ligand_seqs: list[str],
    receptor_seqs: list[str],
    positive_pairs: np.ndarray,
) -> str:
    return content_sha256(
        [ligand_ids, receptor_ids, ligand_seqs, receptor_seqs],
        {"positive_pairs": positive_pairs},
    )


_TEXT_ARRAYS = (
    "ligand_ids", "receptor_ids", "ligand_seqs", "receptor_seqs",
    "ligand_genes", "receptor_genes",
)


def save_canonical(dataset: CanonicalDataset, out_dir: Path) -> None:
    out_dir.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_dir / "canonical.npz",
        **{key: getattr(dataset, key) for key in _TEXT_ARRAYS},
        positive_pairs=dataset.positive_pairs,
    )
    metadata = {
        "dataset_name": dataset.dataset_name,
        "display_name": dataset.display_name,
        "species": dataset.species,
        "dataset_sha256": dataset.dataset_sha256,
        "audit_report": dataset.audit_report,
    }
    with (out_dir / "metadata.json").open("w", encoding="utf-8") as stream:
        json.dump(metadata, stream, indent=2, ensure_ascii=False)
        stream.write("\n")


def load_canonical(out_dir: Path) -> CanonicalDataset:
    with (out_dir / "metadata.json").open(encoding="utf-8") as stream:
        metadata = json.load(stream)
    with np.load(out_dir / "canonical.npz", allow_pickle=False) as archive:
        text = {key: archive[key].tolist() for key in _TEXT_ARRAYS}
        pairs = archive["positive_pairs"]
    dataset = CanonicalDataset(**metadata, **text, positive_pairs=pairs)
    actual = canonical_sha256(
        dataset.ligand_ids, dataset.receptor_ids,
        dataset.ligand_seqs, dataset.receptor_seqs, pairs,
    )
    if dataset.dataset_sha256 != actual:
        raise ValueError(
            f"{out_dir}: dataset_sha256 mismatch, stored {dataset.dataset_sha256}, "
            f"computed {actual}"
        )
    return dataset
