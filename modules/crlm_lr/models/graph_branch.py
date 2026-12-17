"""Relation-specific message passing on the ligand–receptor graph."""

import math

import torch
from torch import nn
from torch.nn import functional as F

from crlm_lr.graph.builder import HeteroGraphData


def segment_softmax(scores: torch.Tensor, dst: torch.Tensor, num_nodes: int) -> torch.Tensor:
    """Normalize incoming edge scores independently for each destination and head."""
    if scores.ndim not in (1, 2) or dst.shape != (scores.shape[0],):
        raise ValueError(f"expected scores [E] or [E, H] and dst [E], got {scores.shape}, {dst.shape}")
    if not scores.is_floating_point() or dst.dtype != torch.int64:
        raise ValueError("segment_softmax requires floating-point scores and int64 destinations")

    logits = scores.float() if scores.dtype in (torch.float16, torch.bfloat16) else scores
    indices = dst if logits.ndim == 1 else dst[:, None].expand_as(logits)  # [E] or [E, H]
    maxima = logits.new_zeros((num_nodes, *logits.shape[1:]))  # [N] or [N, H]
    maxima.scatter_reduce_(0, indices, logits.detach(), reduce="amax", include_self=False)
    numerators = (logits - maxima.index_select(0, dst)).exp()  # [E] or [E, H]
    sums = torch.zeros_like(maxima).index_add_(0, dst, numerators)  # [N] or [N, H]
    return (numerators / sums.index_select(0, dst).clamp(min=1e-12)).to(scores.dtype)


def _interaction_matrix(lr_edge_index: torch.Tensor, graph: HeteroGraphData) -> torch.Tensor:
    if lr_edge_index.ndim != 2 or lr_edge_index.shape[0] != 2 or lr_edge_index.dtype != torch.int64:
        raise ValueError("lr_edge_index must be an int64 [2, E] tensor")
    l, r = lr_edge_index.unbind(0)  # [E], [E]
    adjacency = torch.zeros(
        (graph.num_ligands, graph.num_receptors), dtype=torch.float32, device=lr_edge_index.device,
    )  # [N_L, N_R]
    adjacency[l, r] = 1.0
    return adjacency


def _normalized_interactions(adjacency: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    d_l, d_r = adjacency.sum(1), adjacency.sum(0)  # [N_L], [N_R]
    normalized = adjacency * d_l.clamp(min=1).rsqrt()[:, None] * d_r.clamp(min=1).rsqrt()[None, :]  # [N_L, N_R]
    return normalized, d_l, d_r


def compute_hetero_relational_features(
    lr_edge_index: torch.Tensor, graph: HeteroGraphData, use_sim_edges: bool = True, inv_scale: float = 1.0,
    pair_indices: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute diffusion and support features using only the supplied message-passing edges.

    When ``pair_indices`` [B, 2] is supplied, restricts every matrix product to the unique
    ligands and receptors present in the batch and returns float32 [B, 21] matching
    ``full[pair_indices[:, 0], pair_indices[:, 1]]``.
    """
    if not math.isfinite(inv_scale) or inv_scale <= 0:
        raise ValueError(f"inv_scale must be finite and positive, got {inv_scale}")
    if pair_indices is not None:
        if pair_indices.ndim != 2 or pair_indices.shape[1] != 2 or pair_indices.dtype != torch.int64:
            raise ValueError(f"expected int64 pair_indices [B, 2], got {pair_indices.dtype} {pair_indices.shape}")
    use_bfloat16 = lr_edge_index.is_cuda and torch.is_autocast_enabled("cuda")
    with torch.autocast(device_type=lr_edge_index.device.type, enabled=False):
        adjacency = _interaction_matrix(lr_edge_index, graph)  # [N_L, N_R]
        normalized, d_l, d_r = _normalized_interactions(adjacency)  # [N_L, N_R], [N_L], [N_R]
        if use_sim_edges:
            scales = ("5_rn", "15_rn", "30_rn", "15_sn", "p16")
            l_sim = [getattr(graph, f"sim_ll_{scale}") for scale in scales]
            r_sim = [getattr(graph, f"sim_rr_{scale}") for scale in scales]
            if any(matrix is None for matrix in (*l_sim, *r_sim)):
                raise ValueError("similarity features require a graph built from the role embeddings")
        else:
            l_sim = [adjacency.new_zeros((graph.num_ligands, graph.num_ligands))] * 5
            r_sim = [adjacency.new_zeros((graph.num_receptors, graph.num_receptors))] * 5

        if pair_indices is None:
            u_l = inv_l = u_r = inv_r = None
            n_rows, n_cols = graph.num_ligands, graph.num_receptors
        else:
            u_l, inv_l = torch.unique(pair_indices[:, 0], return_inverse=True)  # [K_L], [B]
            u_r, inv_r = torch.unique(pair_indices[:, 1], return_inverse=True)  # [K_R], [B]
            n_rows, n_cols = len(u_l), len(u_r)
            r_cols = graph.num_ligands + u_r  # [K_R]

        features = []
        discounted = []
        for alpha in (0.15, 0.50):
            block = torch.cat((
                torch.cat((alpha * l_sim[3], adjacency), dim=1),
                torch.cat((adjacency.T, alpha * r_sim[3]), dim=1),
            ), dim=0)  # [N_L+N_R, N_L+N_R]
            inv_degree = block.sum(1).clamp(min=1e-12).rsqrt()  # [N_L+N_R]
            transition = inv_degree[:, None] * block * inv_degree[None, :]  # [N_L+N_R, N_L+N_R]
            if use_bfloat16:
                transition = transition.bfloat16()
            power = transition[:graph.num_ligands] if u_l is None else transition.index_select(0, u_l)  # [K_L, N_L+N_R]
            diffusion = adjacency.new_zeros((n_rows, n_cols))  # [K_L, K_R]
            for hop in range(2, 7):
                power = power @ transition  # [K_L, N_L+N_R]
                cross = (power[:, graph.num_ligands:] if u_r is None else power.index_select(1, r_cols)).float()  # [K_L, K_R]
                if alpha == 0.15:
                    features.append(torch.log1p(cross.clamp(min=0) * 50.0))  # [K_L, K_R]
                diffusion = diffusion + 0.2 * (0.8 ** (hop - 1)) * cross  # [K_L, K_R]
            discounted.append(torch.log1p(diffusion.clamp(min=0) * 50.0))  # [K_L, K_R]
        features.extend(discounted)

        if u_l is None:
            scaled = adjacency * inv_scale  # [N_L, N_R]
            features.extend(matrix @ scaled for matrix in l_sim[:3])  # 3 x [N_L, N_R]
            features.extend(scaled @ matrix.T for matrix in r_sim[:3])  # 3 x [N_L, N_R]
            features.extend((
                (l_sim[4] @ adjacency).clamp(min=0).pow(1 / 16),  # [N_L, N_R]
                (adjacency @ r_sim[4].T).clamp(min=0).pow(1 / 16),  # [N_L, N_R]
            ))
            l3 = normalized @ normalized.T @ normalized  # [N_L, N_R]
            ra = (adjacency / d_r.clamp(min=1)[None, :]) @ adjacency.T @ (adjacency / d_l.clamp(min=1)[:, None])  # [N_L, N_R]
            sim_bridge = l_sim[1] @ normalized @ r_sim[1].T  # [N_L, N_R]
            features.extend((
                torch.log1p(l3.clamp(min=0) * 20.0),  # [N_L, N_R]
                torch.log1p(ra.clamp(min=0) * 20.0),  # [N_L, N_R]
                sim_bridge,  # [N_L, N_R]
            ))
            dl = torch.log1p(d_l * inv_scale)[:, None].expand(n_rows, n_cols)  # [N_L, N_R]
            dr = torch.log1p(d_r * inv_scale)[None, :].expand(n_rows, n_cols)  # [N_L, N_R]
            features.extend((dl, dr, dl * dr))  # 3 x [N_L, N_R]
            relational = torch.stack(features, dim=-1).float()  # [N_L, N_R, 21]
        else:
            adj_l = adjacency.index_select(0, u_l)  # [K_L, N_R]
            adj_r = adjacency.index_select(1, u_r)  # [N_L, K_R]
            scaled_l = adj_l * inv_scale  # [K_L, N_R]
            scaled_r = adj_r * inv_scale  # [N_L, K_R]
            features.extend(matrix.index_select(0, u_l) @ scaled_r for matrix in l_sim[:3])  # 3 x [K_L, K_R]
            features.extend(scaled_l @ matrix.index_select(0, u_r).T for matrix in r_sim[:3])  # 3 x [K_L, K_R]
            features.extend((
                (l_sim[4].index_select(0, u_l) @ adj_r).clamp(min=0).pow(1 / 16),  # [K_L, K_R]
                (adj_l @ r_sim[4].index_select(0, u_r).T).clamp(min=0).pow(1 / 16),  # [K_L, K_R]
            ))
            norm_l = normalized.index_select(0, u_l)  # [K_L, N_R]
            norm_r = normalized.index_select(1, u_r)  # [N_L, K_R]
            l3 = (norm_l @ normalized.T) @ norm_r  # [K_L, K_R]
            ra = ((adj_l / d_r.clamp(min=1)[None, :]) @ adjacency.T) @ (adj_r / d_l.clamp(min=1)[:, None])  # [K_L, K_R]
            sim_bridge = (l_sim[1].index_select(0, u_l) @ normalized) @ r_sim[1].index_select(0, u_r).T  # [K_L, K_R]
            features.extend((
                torch.log1p(l3.clamp(min=0) * 20.0),  # [K_L, K_R]
                torch.log1p(ra.clamp(min=0) * 20.0),  # [K_L, K_R]
                sim_bridge,  # [K_L, K_R]
            ))
            dl = torch.log1p(d_l.index_select(0, u_l) * inv_scale)[:, None].expand(n_rows, n_cols)  # [K_L, K_R]
            dr = torch.log1p(d_r.index_select(0, u_r) * inv_scale)[None, :].expand(n_rows, n_cols)  # [K_L, K_R]
            features.extend((dl, dr, dl * dr))  # 3 x [K_L, K_R]
            relational = torch.stack(features, dim=-1).float()[inv_l, inv_r]  # [B, 21]

        return relational


class HeteroRelGNNLayer(nn.Module):
    def __init__(self, hidden_dim: int, dropout: float = 0.30):
        super().__init__()
        self.lr_w = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rl_w = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.ll_w = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.rr_w = nn.Linear(hidden_dim, hidden_dim, bias=False)
        self.norm_l = nn.LayerNorm(hidden_dim)
        self.norm_r = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)

    def forward(
        self,
        h_l: torch.Tensor,
        h_r: torch.Tensor,
        normalized: torch.Tensor,
        sim_ll: torch.Tensor,
        sim_rr: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        l_update = self.rl_w(normalized @ h_r) + self.ll_w(sim_ll @ h_l)  # [N_L, d]
        r_update = self.lr_w(normalized.T @ h_l) + self.rr_w(sim_rr @ h_r)  # [N_R, d]
        return (
            self.drop(F.gelu(self.norm_l(h_l + l_update))),  # [N_L, d]
            self.drop(F.gelu(self.norm_r(h_r + r_update))),  # [N_R, d]
        )


class HeteroGraphBranch(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int = 128, num_layers: int = 3,
        dropout: float = 0.30, rel_dim: int = 21, use_topology_features: bool = True,
    ):
        super().__init__()
        if num_layers < 0:
            raise ValueError(f"num_layers must be nonnegative, got {num_layers}")
        if rel_dim != 21:
            raise ValueError(f"heterogeneous relational features require rel_dim=21, got {rel_dim}")
        self.in_dim = in_dim
        self.use_topology_features = use_topology_features
        self.proj_l = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.proj_r = nn.Sequential(nn.Linear(in_dim, hidden_dim), nn.LayerNorm(hidden_dim), nn.GELU(), nn.Dropout(dropout))
        self.layers = nn.ModuleList(
            HeteroRelGNNLayer(hidden_dim, dropout) for _ in range(num_layers)
        )
        self.jk_l = nn.Linear((num_layers + 1) * hidden_dim, hidden_dim)
        self.jk_r = nn.Linear((num_layers + 1) * hidden_dim, hidden_dim)
        self.rel_mlp = nn.Sequential(nn.Linear(rel_dim, hidden_dim), nn.GELU()) if use_topology_features else None
        self.scorer = nn.Sequential(
            nn.Linear((5 if use_topology_features else 4) * hidden_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout),
            nn.Linear(hidden_dim, 1),
        )

    def encode_nodes_and_rel(
        self,
        ligand_global: torch.Tensor,
        receptor_global: torch.Tensor,
        lr_edge_index: torch.Tensor,
        graph: HeteroGraphData,
        use_sim_edges: bool = True,
        inv_scale: float = 1.0,
        precomputed_rel: torch.Tensor | None = None,
        pair_indices: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        for role, features in (("ligand", ligand_global), ("receptor", receptor_global)):
            if features.ndim != 2 or features.shape[1] != self.in_dim:
                raise ValueError(f"{role}_global must have shape [N, {self.in_dim}], got {features.shape}")
        if (ligand_global.shape[0], receptor_global.shape[0]) != (graph.num_ligands, graph.num_receptors):
            raise ValueError("global feature node counts must match the graph")
        adjacency = _interaction_matrix(lr_edge_index, graph)  # [N_L, N_R]
        normalized, _, _ = _normalized_interactions(adjacency)  # [N_L, N_R]
        if use_sim_edges:
            sim_ll, sim_rr = graph.sim_ll_15_rn, graph.sim_rr_15_rn  # [N_L, N_L], [N_R, N_R]
            if sim_ll is None or sim_rr is None:
                raise ValueError("similarity features require a graph built from the role embeddings")
        else:
            sim_ll = adjacency.new_zeros((graph.num_ligands, graph.num_ligands))  # [N_L, N_L]
            sim_rr = adjacency.new_zeros((graph.num_receptors, graph.num_receptors))  # [N_R, N_R]
        h_l0 = self.proj_l(ligand_global)  # [N_L, d]
        h_r0 = self.proj_r(receptor_global)  # [N_R, d]
        l_hops, r_hops = [h_l0], [h_r0]
        for layer in self.layers:
            h_l, h_r = layer(
                l_hops[-1], r_hops[-1], normalized, sim_ll, sim_rr,
            )  # [N_L, d], [N_R, d]
            l_hops.append(h_l)
            r_hops.append(h_r)
        if not self.use_topology_features:
            return (
                self.jk_l(torch.cat(l_hops, dim=-1)),  # [N_L, d]
                self.jk_r(torch.cat(r_hops, dim=-1)),  # [N_R, d]
                None,
            )
        relational = precomputed_rel
        if relational is None:
            relational = compute_hetero_relational_features(
                lr_edge_index, graph, use_sim_edges, inv_scale, pair_indices,
            )
        expected_shape = (
            (len(pair_indices), 21) if precomputed_rel is None and pair_indices is not None
            else (graph.num_ligands, graph.num_receptors, 21)
        )
        if relational.shape != expected_shape or relational.dtype != torch.float32:
            raise ValueError(f"relational features must be float32 {expected_shape}, got {relational.dtype} {relational.shape}")
        return (
            self.jk_l(torch.cat(l_hops, dim=-1)),  # [N_L, d]
            self.jk_r(torch.cat(r_hops, dim=-1)),  # [N_R, d]
            relational,  # [B, 21] or [N_L, N_R, 21]
        )

    def score_pairs(
        self, z_L: torch.Tensor, z_R: torch.Tensor, rel_full: torch.Tensor, pair_indices: torch.Tensor,
    ) -> torch.Tensor:
        if pair_indices.ndim != 2 or pair_indices.shape[1] != 2 or pair_indices.dtype != torch.int64:
            raise ValueError(f"expected int64 pair_indices [B, 2], got {pair_indices.dtype} {pair_indices.shape}")
        for name, embeddings in (("z_L", z_L), ("z_R", z_R)):
            if embeddings.ndim != 2 or embeddings.shape[1] != self.jk_l.out_features:
                raise ValueError(f"expected {name} [N, {self.jk_l.out_features}], got {embeddings.shape}")
        z_l = z_L.index_select(0, pair_indices[:, 0])  # [B, d]
        z_r = z_R.index_select(0, pair_indices[:, 1])  # [B, d]
        if not self.use_topology_features:
            pair = torch.cat((z_l, z_r, z_l * z_r, (z_l - z_r).abs()), dim=-1)  # [B, 4*d]
            return self.scorer(pair).squeeze(-1)  # [B]
        if rel_full.ndim == 2:
            if rel_full.shape != (len(pair_indices), 21):
                raise ValueError(f"expected batch relational features {(len(pair_indices), 21)}, got {rel_full.shape}")
            pair_rel = rel_full  # [B, 21]
        elif rel_full.ndim == 3:
            pair_rel = rel_full[pair_indices[:, 0], pair_indices[:, 1]]  # [B, 21]
        else:
            raise ValueError(f"expected relational features [B, 21] or [N_L, N_R, 21], got {rel_full.shape}")
        relational = self.rel_mlp(pair_rel)  # [B, d]
        pair = torch.cat((z_l, z_r, z_l * z_r, (z_l - z_r).abs(), relational), dim=-1)  # [B, 5*d]
        return self.scorer(pair).squeeze(-1)  # [B]
