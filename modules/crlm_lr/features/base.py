"""Sequence normalization, full-length encoding and pooling shared by extractors."""

from abc import ABC, abstractmethod
from collections.abc import Callable

import numpy as np

from crlm_lr.data.preprocess import ALLOWED_EXTENDED_AA


def normalize_sequence_for_alphabet(
    seq: str, map_u_to_c: bool = True, allow_x: bool = True,
) -> str:
    seq = seq.strip().upper()
    if not seq:
        raise ValueError("empty protein sequence")
    illegal = set(seq) - ALLOWED_EXTENDED_AA
    if illegal:
        raise ValueError(f"illegal amino acids {sorted(illegal)}")
    if not allow_x and "X" in seq:
        raise ValueError("X is not allowed in this alphabet")
    return seq.replace("U", "C") if map_u_to_c else seq


def _validate_residue_matrix(emb: np.ndarray, source: str) -> None:
    if not isinstance(emb, np.ndarray) or emb.ndim != 2 or 0 in emb.shape:
        raise ValueError(f"{source}: expected a nonempty [L, D] array, got shape {np.shape(emb)}")
    if emb.dtype != np.float32:
        raise ValueError(f"{source}: expected float32 residues, got {emb.dtype}")
    if not np.isfinite(emb).all():
        raise ValueError(f"{source}: residue embeddings contain NaN or Inf")


def encode_with_sliding_window(
    seq: str, encode_fn: Callable[[str], np.ndarray], window_size: int, stride: int,
) -> np.ndarray:
    if window_size < 16 or not 0 < stride <= window_size:
        raise ValueError(f"expected window_size >= 16 and 0 < stride <= window_size, got {window_size}, {stride}")
    if not seq:
        raise ValueError("cannot encode an empty protein sequence")

    def encode_window(subseq: str, start: int) -> np.ndarray:
        emb = encode_fn(subseq)  # [len(subseq), D]
        source = f"encode_fn[{start}:{start + len(subseq)}]"
        _validate_residue_matrix(emb, source)
        if emb.shape[0] != len(subseq):
            raise ValueError(f"{source}: expected {len(subseq)} residue rows, got {emb.shape[0]}")
        return emb

    length = len(seq)
    if length <= window_size:
        return encode_window(seq, 0)

    first = encode_window(seq[:window_size], 0)
    dim = first.shape[1]
    sums = np.zeros((length, dim), dtype=np.float64)
    counts = np.zeros(length, dtype=np.int32)
    sums[:window_size] = first
    counts[:window_size] = 1
    tail_start = length - window_size
    for start in [*range(stride, tail_start, stride), tail_start]:
        stop = start + window_size
        window = encode_window(seq[start:stop], start)
        if window.shape[1] != dim:
            raise ValueError(f"encode_fn[{start}:{stop}]: expected hidden dimension {dim}, got {window.shape[1]}")
        sums[start:stop] += window
        counts[start:stop] += 1
    sums /= counts[:, None]
    return sums.astype(np.float32)  # [L, D]


def pool_residue_to_fixed_cap(
    residue_emb: np.ndarray, residue_cap: int = 256,
) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    _validate_residue_matrix(residue_emb, "pool_residue_to_fixed_cap")
    if residue_cap < 1:
        raise ValueError(f"residue_cap must be positive, got {residue_cap}")
    length, dim = residue_emb.shape
    global_emb = residue_emb.mean(axis=0, dtype=np.float64).astype(np.float32)
    pooled = residue_emb
    if length > residue_cap:
        bins = np.array_split(np.arange(length), residue_cap)
        pooled = np.stack([residue_emb[indices].mean(axis=0, dtype=np.float64) for indices in bins])

    binned_emb = np.zeros((residue_cap, dim), dtype=np.float16)
    try:
        with np.errstate(over="raise"):
            binned_emb[:len(pooled)] = pooled
    except FloatingPointError as exc:
        raise ValueError("pooled residue embeddings exceed the float16 range") from exc
    mask = np.arange(residue_cap) < len(pooled)
    return global_emb, binned_emb, mask


def deduplicate_sequences(
    ligand_seqs: list[str], receptor_seqs: list[str],
) -> tuple[list[str], np.ndarray, np.ndarray]:
    unique_seqs = list(dict.fromkeys(ligand_seqs + receptor_seqs))
    index = {seq: i for i, seq in enumerate(unique_seqs)}
    ligand_idx = np.array([index[seq] for seq in ligand_seqs], dtype=np.int64)
    receptor_idx = np.array([index[seq] for seq in receptor_seqs], dtype=np.int64)
    return unique_seqs, ligand_idx, receptor_idx


class BaseFeatureExtractor(ABC):
    name: str
    has_residue_features: bool

    @abstractmethod
    def extract_unique(self, unique_seqs: list[str], residue_cap: int = 256) -> dict[str, np.ndarray]:
        """Return global_emb in unique-sequence order and any extractor-specific arrays."""
