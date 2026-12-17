"""Label-free cosine support; thresholds fit only on explicit inner calibration positives."""

import math
from collections import defaultdict
from typing import Any

import numpy as np

from crlm_lr.data.schema import CanonicalDataset
from crlm_lr.data.splits import CVSplits, get_fold_data
from crlm_lr.features.store import FeatureBundle


def _check_pair_indices(pairs: np.ndarray, name: str, n_ligands: int, n_receptors: int) -> None:
    if pairs.ndim != 2 or pairs.shape[1] != 2 or pairs.dtype != np.int64:
        raise ValueError(f"{name} must be an int64 [N, 2] array, got {pairs.shape}, {pairs.dtype}")
    if (pairs < 0).any() or (pairs[:, 0] >= n_ligands).any() or (pairs[:, 1] >= n_receptors).any():
        raise ValueError(f"{name} index out of bounds for {n_ligands} ligands and {n_receptors} receptors")


def _unlabeled_mask(n_ligands: int, n_receptors: int, positive_pairs: np.ndarray) -> np.ndarray:
    _check_pair_indices(positive_pairs, "positive_pairs", n_ligands, n_receptors)
    mask = np.ones((n_ligands, n_receptors), dtype=bool)
    mask[tuple(positive_pairs.T)] = False
    return mask


def _cosine_matrix(features: np.ndarray, name: str) -> np.ndarray:
    if features.ndim != 2 or min(features.shape) < 1 or features.dtype != np.float32:
        raise ValueError(f"{name} must be a nonempty float32 [N, D] matrix, got {features.shape}, {features.dtype}")
    if not np.isfinite(features).all():
        raise ValueError(f"{name} contains NaN or Inf")
    norms = np.linalg.norm(features.astype(np.float64), axis=1, keepdims=True)  # [N, 1]
    if (norms == 0).any():
        raise ValueError(f"{name} has a zero-norm embedding in row {np.flatnonzero(norms == 0)[0]}")
    unit = (features / norms).astype(np.float32)  # [N, D]
    return unit @ unit.T  # [N, N]


def _side_support(
    similarity: np.ndarray, neighbors: np.ndarray, endpoints: np.ndarray, n_endpoints: int,
) -> tuple[np.ndarray, np.ndarray]:
    """Group reference neighbors by endpoint, then reduce each incident group."""
    order = np.argsort(endpoints, kind="stable")
    active, starts = np.unique(endpoints[order], return_index=True)
    support = np.full((len(similarity), n_endpoints), -1.0, dtype=np.float32)
    support[:, active] = np.maximum.reduceat(similarity[neighbors[order]], starts, axis=0).T
    return support, active


def compute_prescreen_scores(
    ligand_global: np.ndarray, receptor_global: np.ndarray, ref_pos_pairs: np.ndarray,
    receptor_chunk: int = 128,
) -> dict[str, np.ndarray]:
    """Compute exact side and joint support for every ligand–receptor pair."""
    if receptor_chunk < 1:
        raise ValueError(f"receptor_chunk must be positive, got {receptor_chunk}")
    if ligand_global.ndim != 2 or receptor_global.ndim != 2 or ligand_global.shape[1] != receptor_global.shape[1]:
        raise ValueError(f"expected [N_L, D] and [N_R, D] features, got {ligand_global.shape}, {receptor_global.shape}")
    n_ligands, n_receptors = len(ligand_global), len(receptor_global)
    _check_pair_indices(ref_pos_pairs, "ref_pos_pairs", n_ligands, n_receptors)
    if not len(ref_pos_pairs):
        raise ValueError("ref_pos_pairs must contain at least one positive pair")
    sim_ll = _cosine_matrix(ligand_global, "ligand_global")  # [N_L, N_L]
    sim_rr = _cosine_matrix(receptor_global, "receptor_global")  # [N_R, N_R]
    ligands, receptors = ref_pos_pairs.T
    ligand_side, active = _side_support(sim_ll, ligands, receptors, n_receptors)  # [N_L, N_R], [A]
    receptor_side, _ = _side_support(sim_rr, receptors, ligands, n_ligands)  # [N_R, N_L]

    support = np.ascontiguousarray(ligand_side[:, active])  # [N_L, A]
    similarity = np.ascontiguousarray(sim_rr[:, active])  # [N_R, A]
    pair_support = np.empty_like(ligand_side)  # [N_L, N_R]
    # Tile both query axes so the temporary has at most chunk² × A float32 entries.
    for r in range(0, n_receptors, receptor_chunk):
        cols = slice(r, r + receptor_chunk)
        for l in range(0, n_ligands, receptor_chunk):
            rows = slice(l, l + receptor_chunk)
            maxima = (support[rows, None, :] + similarity[None, cols, :]).max(axis=2)  # [B_L, B_R]
            pair_support[rows, cols] = 0.5 * maxima
    return {
        "pair_support": pair_support,
        "ligand_side_support": ligand_side,
        "receptor_side_support": receptor_side.T,
    }


def _recall_threshold(scores: np.ndarray, target_recall: float) -> float:
    sorted_scores = np.sort(scores)
    return float(sorted_scores[max(0, len(sorted_scores) - math.ceil(target_recall * len(sorted_scores)))])



def calibrate_prescreen_on_inner(features,train_pos,val_pos,target_recall=.98,*,dataset):
    if not 0<target_recall<1 or not len(val_pos):raise ValueError('invalid internal calibration partition')
    if set(map(tuple,train_pos))&set(map(tuple,val_pos)):raise ValueError('calibration positives overlap reference graph')
    from crlm_lr.data.strict_protocol import physical_pair_groups
    if set(physical_pair_groups(dataset,train_pos))&set(physical_pair_groups(dataset,val_pos)):raise ValueError('physical calibration group leakage')
    scores=compute_prescreen_scores(features.ligand_global,features.receptor_global,train_pos)['pair_support']
    held=scores[tuple(val_pos.T)];threshold=_recall_threshold(held,target_recall)
    return dict(threshold=threshold,target_recall=target_recall,internal_calibration_recall=float((held.astype(np.float64)>=threshold).mean()),n_calibration_positives=len(val_pos),interpretation='Internal calibration statistic; not independent test performance.')
