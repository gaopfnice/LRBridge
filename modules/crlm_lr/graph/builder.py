"""Construct a fold's interaction and within-role similarity edges."""

import math
from dataclasses import dataclass, fields, replace

import numpy as np
import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class HeteroGraphData:
    """Fold edge lists and sequence-derived similarities populated by build_hetero_graph."""

    num_ligands: int
    num_receptors: int
    lr_edge_index: torch.Tensor  # [2, E_lr]
    rl_edge_index: torch.Tensor  # [2, E_lr]
    ll_edge_index: torch.Tensor  # [2, E_ll]
    ll_edge_weight: torch.Tensor  # [E_ll]
    rr_edge_index: torch.Tensor  # [2, E_rr]
    rr_edge_weight: torch.Tensor  # [E_rr]
    sim_ll_5_rn: torch.Tensor | None = None  # [N_L, N_L]
    sim_ll_15_rn: torch.Tensor | None = None  # [N_L, N_L]
    sim_ll_30_rn: torch.Tensor | None = None  # [N_L, N_L]
    sim_ll_15_sn: torch.Tensor | None = None  # [N_L, N_L]
    sim_ll_p16: torch.Tensor | None = None  # [N_L, N_L]
    sim_rr_5_rn: torch.Tensor | None = None  # [N_R, N_R]
    sim_rr_15_rn: torch.Tensor | None = None  # [N_R, N_R]
    sim_rr_30_rn: torch.Tensor | None = None  # [N_R, N_R]
    sim_rr_15_sn: torch.Tensor | None = None  # [N_R, N_R]
    sim_rr_p16: torch.Tensor | None = None  # [N_R, N_R]

    def to(self, device: torch.device) -> "HeteroGraphData":
        return replace(self, **{
            field.name: getattr(self, field.name).to(device)
            for field in fields(self) if isinstance(getattr(self, field.name), torch.Tensor)
        })

    def with_interactions(self, train_pos_pairs: np.ndarray | torch.Tensor) -> "HeteroGraphData":
        lr = _interaction_edges(train_pos_pairs, self.num_ligands, self.num_receptors, self.lr_edge_index.device)
        return replace(self, lr_edge_index=lr, rl_edge_index=lr.flip(0))


def _validate_embeddings(emb: torch.Tensor, name: str) -> None:
    if emb.ndim != 2 or min(emb.shape) < 1 or emb.dtype != torch.float32:
        raise ValueError(f"{name} must be a nonempty float32 [N, D] matrix, got {emb.shape}, {emb.dtype}")
    if not torch.isfinite(emb).all():
        raise ValueError(f"{name} contains NaN or Inf")


def build_similarity_edges(
    emb: torch.Tensor, top_k: int, min_cosine: float = 0.0, zscore_center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    return _edges_from_cosine(_cosine_similarity(emb, zscore_center), top_k, min_cosine)


def _edges_from_cosine(cosine: torch.Tensor, top_k: int, min_cosine: float) -> tuple[torch.Tensor, torch.Tensor]:
    n = cosine.size(0)
    if n < 2 or top_k < 1:
        raise ValueError(f"similarity requires N >= 2 and top_k >= 1, got N={n}, top_k={top_k}")
    if not math.isfinite(min_cosine):
        raise ValueError(f"min_cosine must be finite, got {min_cosine}")

    cosine.fill_diagonal_(-torch.inf)
    scores, neighbors = cosine.topk(min(top_k, n - 1), dim=1)  # [N, K]
    directed = torch.full_like(cosine, -torch.inf).scatter_(1, neighbors, scores)  # [N, N]
    symmetric = torch.maximum(directed, directed.T)  # [N, N]
    src, dst = torch.where(symmetric >= min_cosine)  # [E], [E]
    raw = (symmetric[src, dst] - min_cosine).clamp(min=1e-6)  # [E]
    incoming = raw.new_zeros(n).index_add_(0, dst, raw)  # [N]
    return torch.stack((src, dst)), raw / incoming[dst]  # [2, E], [E]


def _cosine_similarity(emb: torch.Tensor, zscore_center: bool) -> torch.Tensor:
    _validate_embeddings(emb, "emb")
    with torch.autocast(emb.device.type, enabled=False):
        if zscore_center:
            emb = (emb - emb.mean(0, keepdim=True)) / emb.std(0, unbiased=False, keepdim=True).clamp(min=1e-6)
        unit = F.normalize(emb, dim=-1, eps=1e-8)  # [N, D]
        return unit @ unit.T  # [N, N]


def build_multiscale_sim_matrices(
    emb: torch.Tensor, use_sim_edges: bool, top_k: int = 15, zscore_center: bool = True,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Return three row-normalized scales, the middle symmetric scale and cosine powers."""
    if not use_sim_edges:
        _validate_embeddings(emb, "emb")
        return tuple(emb.new_zeros((len(emb), len(emb))) for _ in range(5))
    return _scales_from_cosine(_cosine_similarity(emb, zscore_center), top_k, 0.0)


def _scales_from_cosine(
    cosine: torch.Tensor, top_k: int, min_cosine: float,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    n = cosine.size(0)
    if n < 2 or top_k < 1:
        raise ValueError(f"similarity requires N >= 2 and top_k >= 1, got N={n}, top_k={top_k}")
    cosine.masked_fill_(cosine < max(0.0, min_cosine), 0)
    cosine.fill_diagonal_(0)
    k_mid = min(top_k, n - 1)
    ks = (min(5, k_mid), k_mid, min(30, n - 1))
    computed: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
    for k in ks:
        if k not in computed:
            scores, neighbors = cosine.topk(k, dim=1)  # [N, K]
            directed = torch.zeros_like(cosine).scatter_(1, neighbors, scores)  # [N, N]
            symmetric = torch.maximum(directed, directed.T)  # [N, N]
            degree = symmetric.sum(1).clamp(min=1e-12)  # [N]
            computed[k] = (symmetric / degree[:, None], symmetric, degree)  # [N, N], [N, N], [N]
    row_normalized = [computed[k][0] for k in ks]  # 3 x [N, N]
    _, mid_sym, mid_deg = computed[k_mid]
    inv_sqrt = mid_deg.rsqrt()  # [N]
    middle_symmetric = inv_sqrt[:, None] * mid_sym * inv_sqrt[None, :]  # [N, N]
    return (*row_normalized, middle_symmetric, cosine.pow(16))  # 5 x [N, N]


def _interaction_edges(
    train_pos_pairs: np.ndarray | torch.Tensor, n_ligands: int, n_receptors: int, device: torch.device,
) -> torch.Tensor:
    pairs = torch.as_tensor(train_pos_pairs, device=device)  # [E_lr, 2]
    if pairs.ndim != 2 or pairs.shape[1] != 2:
        raise ValueError(f"train_pos_pairs must have shape [E, 2], got {pairs.shape}")
    if pairs.dtype == torch.bool or pairs.is_floating_point() or pairs.is_complex():
        raise ValueError(f"train_pos_pairs must contain integer indices, got {pairs.dtype}")
    lr = pairs.long().T.contiguous()  # [2, E_lr]
    if (lr < 0).any() or (lr[0] >= n_ligands).any() or (lr[1] >= n_receptors).any():
        raise ValueError(f"train_pos_pairs index out of bounds for {n_ligands} ligands and {n_receptors} receptors")
    keys = lr[0] * n_receptors + lr[1]  # [E_lr]
    if keys.unique().numel() != keys.numel():
        raise ValueError("train_pos_pairs contains duplicate ligand-receptor pairs")
    return lr


def build_hetero_graph(
    ligand_global: torch.Tensor,
    receptor_global: torch.Tensor,
    train_pos_pairs: np.ndarray | torch.Tensor,
    sim_top_k: int = 15,
    sim_min_cosine: float = 0.0,
    use_sim_edges: bool = True,
    zscore_similarity: bool = True,
) -> HeteroGraphData:
    if ligand_global.ndim != 2 or receptor_global.ndim != 2 or ligand_global.shape[1] != receptor_global.shape[1]:
        raise ValueError(f"expected global features [N_L, D] and [N_R, D], got {ligand_global.shape}, {receptor_global.shape}")
    if ligand_global.device != receptor_global.device:
        raise ValueError("ligand_global and receptor_global must be on the same device")
    n_ligands, n_receptors = ligand_global.size(0), receptor_global.size(0)
    lr = _interaction_edges(train_pos_pairs, n_ligands, n_receptors, ligand_global.device)

    def role_similarity(emb: torch.Tensor):
        if use_sim_edges:
            cosine = _cosine_similarity(emb, zscore_similarity)  # [N, N]
            edges, weights = _edges_from_cosine(cosine, sim_top_k, sim_min_cosine)
            scales = _scales_from_cosine(cosine, sim_top_k, sim_min_cosine)
        else:
            edges, weights = lr.new_empty((2, 0)), emb.new_empty((0,))  # [2, 0], [0]
            scales = build_multiscale_sim_matrices(emb, False)
        return edges, weights, scales

    ll, ll_weight, l_sim = role_similarity(ligand_global)
    rr, rr_weight, r_sim = role_similarity(receptor_global)
    return HeteroGraphData(n_ligands, n_receptors, lr, lr.flip(0), ll, ll_weight, rr, rr_weight, *l_sim, *r_sim)
