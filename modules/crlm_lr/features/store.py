"""Atomic HDF5 storage for feature rows in canonical ligand and receptor order."""

import json
import math
import os
import re
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from tempfile import NamedTemporaryFile
from typing import Any

import h5py
import numpy as np


@dataclass(frozen=True)
class FeatureBundle:
    dataset_name: str
    dataset_sha256: str
    extractor_name: str
    has_residue_features: bool
    hidden_dim: int
    residue_cap: int
    ligand_global: np.ndarray             # [N_L, D], float32
    receptor_global: np.ndarray           # [N_R, D], float32
    ligand_residue: np.ndarray | None     # [N_L, L_cap, D], float16
    ligand_mask: np.ndarray | None        # [N_L, L_cap], bool
    receptor_residue: np.ndarray | None   # [N_R, L_cap, D], float16
    receptor_mask: np.ndarray | None      # [N_R, L_cap], bool
    metadata: dict[str, Any]


_ATTRS = (
    "dataset_name", "dataset_sha256", "extractor_name",
    "has_residue_features", "hidden_dim", "residue_cap",
)
_ARRAYS = (
    "ligand_global", "receptor_global", "ligand_residue",
    "ligand_mask", "receptor_residue", "receptor_mask",
)


def _validate_layout(
    attrs: dict[str, Any], arrays: Mapping[str, np.ndarray | h5py.Dataset | None],
    expected_dataset_sha256: str | None = None,
    expected_n_ligands: int | None = None, expected_n_receptors: int | None = None,
) -> None:
    sha = attrs["dataset_sha256"]
    if not isinstance(sha, str) or not re.fullmatch(r"[0-9a-fA-F]{64}", sha):
        raise ValueError(f"invalid dataset_sha256: {sha!r}")
    if expected_dataset_sha256 is not None and sha != expected_dataset_sha256:
        raise ValueError(f"dataset_sha256 mismatch: expected {expected_dataset_sha256}, got {sha}")
    has_residue = attrs["has_residue_features"]
    dim, cap = attrs["hidden_dim"], attrs["residue_cap"]
    if not isinstance(has_residue, (bool, np.bool_)):
        raise ValueError(f"has_residue_features must be boolean, got {has_residue!r}")
    if not isinstance(dim, (int, np.integer)) or dim < 1:
        raise ValueError(f"expected a positive hidden_dim, got {dim!r}")
    if not isinstance(cap, (int, np.integer)) or cap < 0 or (has_residue and cap == 0):
        raise ValueError(f"invalid residue_cap {cap!r} for has_residue_features={has_residue}")

    for role, expected_rows in (("ligand", expected_n_ligands), ("receptor", expected_n_receptors)):
        global_emb = arrays[f"{role}_global"]
        if global_emb is None or global_emb.ndim != 2:
            raise ValueError(f"{role}_global: expected shape [N, {dim}]")
        rows = global_emb.shape[0]
        if expected_rows is not None and rows != expected_rows:
            raise ValueError(f"{role}_global: expected {expected_rows} rows, got {rows}")
        for kind, shape, dtype in (
            ("global", (rows, dim), np.float32),
            ("residue", (rows, cap, dim), np.float16),
            ("mask", (rows, cap), np.bool_),
        ):
            name = f"{role}_{kind}"
            array = arrays[name]
            if kind != "global" and not has_residue:
                if array is not None:
                    raise ValueError(f"{name} must be absent when has_residue_features is False")
            elif array is None:
                raise ValueError(f"missing required feature array {name}")
            elif array.shape != shape or array.dtype != dtype:
                raise ValueError(
                    f"{name}: expected shape {shape} and {np.dtype(dtype)}, got {array.shape} and {array.dtype}"
                )


def _check_finite(name: str, array: np.ndarray) -> None:
    if array.dtype.kind == "f":
        # Bound temporary memory to one protein even for multi-GB residue arrays.
        for i, row in enumerate(array):
            if not np.isfinite(row).all():
                raise ValueError(f"{name} contains NaN or Inf in row {i}")


def _metadata_float(token: str) -> float:
    value = float(token)
    if not math.isfinite(value):
        raise ValueError(f"feature metadata contains a non-finite number: {token}")
    return value


def save_feature_bundle(bundle: FeatureBundle, h5_path: Path) -> None:
    attrs = {name: getattr(bundle, name) for name in _ATTRS}
    arrays = {name: getattr(bundle, name) for name in _ARRAYS}
    _validate_layout(attrs, arrays)
    for name, array in arrays.items():
        if array is not None:
            _check_finite(name, array)
    if not isinstance(bundle.metadata, dict):
        raise ValueError("feature metadata must be a JSON object")
    attrs["metadata_json"] = json.dumps(bundle.metadata, allow_nan=False, sort_keys=True)

    h5_path.parent.mkdir(parents=True, exist_ok=True)
    with NamedTemporaryFile(dir=h5_path.parent, prefix=f".{h5_path.name}.", delete=False) as tmp:
        tmp_path = Path(tmp.name)
    try:
        with h5py.File(tmp_path, "w") as archive:
            archive.attrs.update(attrs)
            for name, array in arrays.items():
                if array is not None:
                    archive.create_dataset(name, data=array)
        os.replace(tmp_path, h5_path)
    finally:
        tmp_path.unlink(missing_ok=True)


def load_feature_bundle(
    h5_path: Path, expected_dataset_sha256: str | None = None,
    expected_n_ligands: int | None = None, expected_n_receptors: int | None = None,
) -> FeatureBundle:
    with h5py.File(h5_path, "r") as archive:
        missing = set((*_ATTRS, "metadata_json")).difference(archive.attrs)
        if missing:
            raise ValueError(f"{h5_path}: missing HDF5 attributes {sorted(missing)}")
        attrs = {name: archive.attrs[name] for name in _ATTRS}
        datasets = {name: archive.get(name) for name in _ARRAYS}
        _validate_layout(attrs, datasets, expected_dataset_sha256, expected_n_ligands, expected_n_receptors)
        metadata = json.loads(
            archive.attrs["metadata_json"], parse_float=_metadata_float, parse_constant=_metadata_float,
        )
        if not isinstance(metadata, dict):
            raise ValueError(f"{h5_path}: feature metadata must be a JSON object")

        arrays = {}
        for name, dataset in datasets.items():
            array = None if dataset is None else dataset[...]
            if array is not None:
                _check_finite(name, array)
            arrays[name] = array
    return FeatureBundle(
        dataset_name=attrs["dataset_name"], dataset_sha256=attrs["dataset_sha256"],
        extractor_name=attrs["extractor_name"], has_residue_features=bool(attrs["has_residue_features"]),
        hidden_dim=int(attrs["hidden_dim"]), residue_cap=int(attrs["residue_cap"]),
        **arrays, metadata=metadata,
    )
