"""Sequence descriptors and the published D1 feature matrices."""

from pathlib import Path

import numpy as np

from crlm_lr.data.schema import CanonicalDataset
from crlm_lr.features.base import BaseFeatureExtractor, normalize_sequence_for_alphabet
from crlm_lr.features.store import FeatureBundle


_AMINO_ACIDS = "ACDEFGHIKLMNPQRSTVWY"
_AA_INDEX = {aa: i for i, aa in enumerate(_AMINO_ACIDS + "X")}
_CTD_GROUPS = (
    ("RKEDQN", "GASTPHY", "CLVIMFW"),    # Hydrophobicity
    ("GASCTPD", "NVEQIL", "MHKFRYW"),    # Normalized van der Waals volume
    ("LIFWCMVY", "PATGS", "HQRKNED"),    # Polarity
    ("GASDT", "CPNVEQIL", "KMHFRYW"),   # Polarizability
    ("KR", "ANCQGHILMFPSTWYV", "DE"),   # Charge
    ("EALMQKRH", "VIYCWFT", "GNPSD"),   # Secondary structure
    ("ALFCGIVW", "RKQEND", "MPSTHY"),   # Solvent accessibility
)


def _ctd_lookup(groups: tuple[str, str, str]) -> list[int]:
    group_of = {aa: i for i, members in enumerate(groups) for aa in members}
    return [group_of[aa] for aa in _AMINO_ACIDS] + [3]  # X belongs to no group.


_CTD_CODES = np.array([_ctd_lookup(groups) for groups in _CTD_GROUPS], dtype=np.intp)


def _pair_frequencies(codes: np.ndarray, lag: int, alphabet_size: int) -> np.ndarray:
    """Count ordered pairs at their original spacing using only known endpoints."""
    left, right = codes[:-lag], codes[lag:]
    valid = (left < alphabet_size) & (right < alphabet_size)
    pairs = left[valid] * alphabet_size + right[valid]
    counts = np.bincount(pairs, minlength=alphabet_size**2).astype(np.float64)
    if pairs.size:
        counts /= pairs.size
    return counts.reshape(alphabet_size, alphabet_size)


def _ctd(residues: np.ndarray, n_standard: int) -> np.ndarray:
    descriptors = np.zeros((7, 21), dtype=np.float32)
    for row, groups in zip(descriptors, _CTD_CODES[:, residues], strict=True):
        pairs = _pair_frequencies(groups, lag=1, alphabet_size=3)
        row[3:6] = (pairs + pairs.T)[(0, 0, 1), (1, 2, 2)]  # 1-2, 1-3, 2-3
        distribution = row[6:].reshape(3, 5)
        for group in range(3):
            positions = np.flatnonzero(groups == group) + 1
            count = positions.size
            row[group] = count / n_standard
            if count:
                # First, floor-quartile and last occurrences in original sequence coordinates.
                ranks = np.maximum(1, np.arange(5) * count // 4)
                distribution[group] = 100 * positions[ranks - 1] / len(residues)
    return descriptors.ravel()


class TraditionalSequenceExtractor(BaseFeatureExtractor):
    name = "traditional"
    has_residue_features = False
    hidden_dim = 967

    def extract_unique(self, unique_seqs: list[str], residue_cap: int = 256) -> dict[str, np.ndarray]:
        """Return AAC, DPC, seven CTD blocks and one-spaced pairs in alphabetic AA order."""
        global_emb = np.empty((len(unique_seqs), self.hidden_dim), dtype=np.float32)
        for i, seq in enumerate(unique_seqs):
            try:
                seq = normalize_sequence_for_alphabet(seq)
            except ValueError as exc:
                raise ValueError(f"unique sequence {i}: {exc}") from exc
            residues = np.fromiter((_AA_INDEX[aa] for aa in seq), dtype=np.intp, count=len(seq))
            counts = np.bincount(residues, minlength=21)[:20]
            n_standard = int(counts.sum())
            if n_standard == 0:
                raise ValueError(f"unique sequence {i} contains no standard amino acids")
            global_emb[i] = np.concatenate((
                counts / n_standard,
                _pair_frequencies(residues, lag=1, alphabet_size=20).ravel(),
                _ctd(residues, n_standard),
                _pair_frequencies(residues, lag=2, alphabet_size=20).ravel(),
            ))
        return {"global_emb": global_emb}


def _load_d1_matrix(feature_dir: Path, prefix: str, rows: int) -> np.ndarray:
    blocks = []
    for number, width in enumerate((420, 147, 720, 672), start=1):
        path = feature_dir / f"{prefix}{number}.csv"
        block = np.loadtxt(path, delimiter=",", dtype=np.float32, ndmin=2)
        if block.shape != (rows, width):
            raise ValueError(f"{path}: expected shape {(rows, width)}, got {block.shape}")
        if not np.isfinite(block).all():
            raise ValueError(f"{path}: precomputed features contain NaN or Inf")
        blocks.append(block)
    return np.concatenate(blocks, axis=1)


def load_d1_precomputed_traditional(dataset: CanonicalDataset, feature_dir: Path) -> FeatureBundle:
    """Load D1's four headerless blocks per role in their published matrix order."""
    if dataset.dataset_name != "d1_human":
        raise ValueError(f"D1 precomputed features require d1_human, got {dataset.dataset_name!r}")
    shape = (len(dataset.ligand_ids), len(dataset.receptor_ids))
    if shape != (812, 780):
        raise ValueError(f"d1_human: expected 812 ligands and 780 receptors, got {shape}")
    return FeatureBundle(
        dataset_name=dataset.dataset_name, dataset_sha256=dataset.dataset_sha256,
        extractor_name="traditional_precomputed", has_residue_features=False,
        hidden_dim=1959, residue_cap=0,
        ligand_global=_load_d1_matrix(feature_dir, "l", 812),
        receptor_global=_load_d1_matrix(feature_dir, "r", 780),
        ligand_residue=None, ligand_mask=None, receptor_residue=None, receptor_mask=None,
        metadata={"source": str(feature_dir)},
    )
