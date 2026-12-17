"""Train on sampled working negatives and rank unlabeled interactions out of bag."""

from collections.abc import Sequence
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import torch
import yaml
from sklearn.model_selection import train_test_split

from crlm_lr.data.schema import CanonicalDataset, load_canonical
from crlm_lr.data.splits import load_splits
from crlm_lr.features.store import load_feature_bundle
from crlm_lr.graph.builder import HeteroGraphData
from crlm_lr.inference.prescreen import (
    _check_pair_indices, _unlabeled_mask, compute_prescreen_scores,
)
from crlm_lr.models.crlm_model import CRLMModel
from crlm_lr.training.cv_runner import PROJECT_ROOT, _atomic_file, _write_json
from crlm_lr.training.trainer import ModelInputs, fit_model, prepare_model_inputs, training_amp_dtype


def sample_oob_negative_bags(
    n_ligands: int, n_receptors: int, positive_pairs: np.ndarray, n_bags: int, base_seed: int,
    ligand_ids: Sequence[str] | None = None, receptor_ids: Sequence[str] | None = None,
    exclude_self_interactions: bool = True,
) -> tuple[np.ndarray, np.ndarray]:
    """Draw one balanced, without-replacement negative sample per independent seed."""
    if min(n_ligands, n_receptors, n_bags) < 1:
        raise ValueError(f"OOB sampling requires positive node and bag counts, got {n_ligands}, {n_receptors}, {n_bags}")
    mask = _unlabeled_mask(n_ligands, n_receptors, positive_pairs)
    n_pos = len(positive_pairs)
    if n_pos == 0:
        raise ValueError("positive_pairs must contain at least one interaction")
    if int((~mask).sum()) != n_pos:
        raise ValueError("positive_pairs contains duplicate interactions")
    if (ligand_ids is None) != (receptor_ids is None):
        raise ValueError("ligand_ids and receptor_ids must be provided together")
    if ligand_ids is not None and (len(ligand_ids), len(receptor_ids)) != (n_ligands, n_receptors):
        raise ValueError(f"ligand_ids and receptor_ids must match the node counts {(n_ligands, n_receptors)}")
    if exclude_self_interactions:
        if ligand_ids is None:
            raise ValueError("ligand_ids and receptor_ids are required to exclude self-interactions")
        mask &= np.asarray(ligand_ids)[:, None] != np.asarray(receptor_ids)[None, :]
    unlabeled = np.argwhere(mask).astype(np.int64, copy=False)  # [N_u, 2], in canonical row order
    if len(unlabeled) < n_pos:
        raise ValueError(f"need {n_pos} working negatives per bag, only {len(unlabeled)} unlabeled pairs")
    bags = np.empty((n_bags, n_pos), dtype=np.int64)
    for m in range(n_bags):
        bags[m] = np.random.default_rng(base_seed + m).choice(len(unlabeled), n_pos, replace=False)
    in_every_bag = np.bincount(bags.ravel(), minlength=len(unlabeled)) == n_bags
    if in_every_bag.any():
        raise ValueError(f"{in_every_bag.sum()} unlabeled pairs have zero OOB coverage across {n_bags} bags")
    return unlabeled, bags


@torch.inference_mode()
def score_pairs_fast(
    model: CRLMModel, ligand_global: torch.Tensor, receptor_global: torch.Tensor,
    full_graph: HeteroGraphData, pair_indices: np.ndarray, batch_size: int, device: torch.device,
    residues: dict[str, torch.Tensor], amp_dtype: torch.dtype | None,
) -> tuple[np.ndarray, np.ndarray | None, np.ndarray | None]:
    """Score pairs in input order, sharing one node encoding across all batches."""
    _check_pair_indices(pair_indices, "pair_indices", len(ligand_global), len(receptor_global))
    pairs = torch.as_tensor(pair_indices, device=device)  # [N, 2]
    logits = model.predict_logits(ligand_global, receptor_global, pairs, full_graph, residues, batch_size, amp_dtype)
    for name, values in logits.items():
        if not torch.isfinite(values).all():
            raise ValueError(f"non-finite {name} in pair scoring")
    probs = {name: values.sigmoid().numpy() for name, values in logits.items()}
    return probs["final_logit"], probs.get("seq_logit"), probs.get("graph_logit")



def _rank_candidates(
    dataset: CanonicalDataset, unlabeled: np.ndarray, prescreen: np.ndarray, passed: np.ndarray,
    eligible: np.ndarray, count: np.ndarray, sum_final: np.ndarray, sum_seq: np.ndarray | None,
    sum_graph: np.ndarray | None, exclude_self_interactions: bool,
) -> pd.DataFrame:
    rows = np.flatnonzero(eligible)
    if (count[rows] < 1).any():
        raise RuntimeError("a candidate selected for ranking has zero OOB scores")
    mean = sum_final[rows] / count[rows]
    order = np.argsort(-mean, kind="stable")
    rows = rows[order]
    l, r = unlabeled[rows].T
    ligand_ids = np.asarray(dataset.ligand_ids, dtype=object)
    receptor_ids = np.asarray(dataset.receptor_ids, dtype=object)
    pos_l, pos_r = dataset.positive_pairs.T
    known_seqs = {(dataset.ligand_seqs[i], dataset.receptor_seqs[j]) for i, j in zip(pos_l, pos_r, strict=True)}
    ranked = pd.DataFrame({
        "rank": np.arange(1, len(rows) + 1),
        "ligand_id": ligand_ids[l], "receptor_id": receptor_ids[r],
        "ligand_gene": np.asarray(dataset.ligand_genes, dtype=object)[l],
        "receptor_gene": np.asarray(dataset.receptor_genes, dtype=object)[r],
        "final_score": mean[order],
        "seq_score": None if sum_seq is None else sum_seq[rows] / count[rows],
        "graph_score": None if sum_graph is None else sum_graph[rows] / count[rows],
        "prescreen_score": prescreen[rows], "passed_prescreen": passed[rows], "oob_model_count": count[rows],
        "is_seq_alias_of_known_pos": np.fromiter(
            ((dataset.ligand_seqs[i], dataset.receptor_seqs[j]) in known_seqs for i, j in zip(l, r, strict=True)),
            dtype=bool, count=len(rows),
        ),
    })
    candidate_ids = pd.MultiIndex.from_frame(ranked[["ligand_id", "receptor_id"]])
    known_ids = pd.MultiIndex.from_arrays([ligand_ids[pos_l], receptor_ids[pos_r]])
    if not candidate_ids.is_unique or known_ids.isin(candidate_ids).any():
        raise RuntimeError("candidate ranking contains duplicate ID pairs or known positive interactions")
    if exclude_self_interactions and not (ranked["ligand_id"] != ranked["receptor_id"]).all():
        raise RuntimeError("candidate ranking contains self-interactions")
    return ranked


def run_oob_candidate_discovery(
    dataset_key: str, extractor_h5: Path, out_dir: Path, datasets_config: Path, model_config: Path,
    device_str: str = "auto", n_bags: int = 10, base_seed: int = 3026, target_prescreen_recall: float = 0.98,
    fixed_epochs: int | None = None, score_batch_size: int = 2048, prescreen_only_scoring: bool = False,
    overrides: dict[str, Any] | None = None, exclude_self_interactions: bool = True,
) -> dict[str, Any]:
    """Compatibility entry point to current internally calibrated group-OOB discovery."""
    from crlm_lr.inference.current_discovery import run_discovery
    if fixed_epochs is not None or prescreen_only_scoring or not exclude_self_interactions:
        raise ValueError('current discovery requires full early-stopped/refit training and all-candidate scoring with original self exclusions')
    cfg=yaml.safe_load(model_config.read_text());datasets=yaml.safe_load(datasets_config.read_text())
    for section,values in (overrides or {}).items():cfg[section].update(values)
    ds=load_canonical(PROJECT_ROOT/datasets['processed_root']/dataset_key)
    feats=load_feature_bundle(extractor_h5,expected_dataset_sha256=ds.dataset_sha256,expected_n_ligands=len(ds.ligand_ids),expected_n_receptors=len(ds.receptor_ids))
    device=torch.device('cuda' if torch.cuda.is_available() else 'cpu') if device_str=='auto' else torch.device(device_str)
    return run_discovery(ds,feats,cfg,out_dir,device,n_bags=n_bags,seed=base_seed,score_batch=min(score_batch_size,cfg['training']['batch_size']),target_prescreen_recall=target_prescreen_recall)
