"""Score a batch of ligand-receptor pairs against one fold's node tables."""

from typing import Any

import torch
from torch import nn

from crlm_lr.graph.builder import HeteroGraphData
from crlm_lr.graph.edge_masking import mask_supervision_edges
from crlm_lr.models.fusion import ScoreLevelFusion
from crlm_lr.models.graph_branch import HeteroGraphBranch
from crlm_lr.models.sequence_branch import SequenceBranch
from crlm_lr.models.topology_only import TopologyOnlyBranch


class CRLMModel(nn.Module):
    def __init__(
        self, in_dim: int, mode: str = "full", use_residue_branch: bool = True,
        use_sim_edges: bool = True, fusion_type: str = "learned",
        seq_hidden_dim: int = 256, seq_res_hidden_dim: int = 96, seq_conv_kernels: tuple[int, ...] = (3, 5),
        seq_attn_heads: int = 4, seq_dropout: float = 0.35,
        graph_hidden_dim: int = 128, graph_num_layers: int = 3, graph_dropout: float = 0.30,
        use_cross_attention: bool = True, use_topology_features: bool = True,
    ):
        super().__init__()
        if mode not in {"full", "seq_only", "graph_only", "topology_only"}:
            raise ValueError(f"unknown mode {mode!r}")
        self.mode = mode
        self.use_sim_edges = use_sim_edges
        self.use_residue_branch = use_residue_branch
        self.seq_branch = SequenceBranch(
            in_dim, hidden_dim=seq_hidden_dim, res_hidden_dim=seq_res_hidden_dim, conv_kernels=seq_conv_kernels,
            attn_heads=seq_attn_heads, dropout=seq_dropout, use_residue_branch=use_residue_branch,
            use_cross_attention=use_cross_attention,
        ) if mode not in {"graph_only", "topology_only"} else None
        self.graph_branch = TopologyOnlyBranch(graph_hidden_dim, graph_dropout) if mode == "topology_only" else HeteroGraphBranch(
            in_dim, hidden_dim=graph_hidden_dim, num_layers=graph_num_layers, dropout=graph_dropout,
            use_topology_features=use_topology_features,
        ) if mode != "seq_only" else None
        self.fusion = ScoreLevelFusion(fusion_type) if mode == "full" else None

    def forward(
        self, ligand_global: torch.Tensor, receptor_global: torch.Tensor,
        pair_indices: torch.Tensor, graph: HeteroGraphData | None = None, *,
        ligand_res: torch.Tensor | None = None, ligand_mask: torch.Tensor | None = None,
        receptor_res: torch.Tensor | None = None, receptor_mask: torch.Tensor | None = None,
        edge_dropout: float = 0.0, precomputed_rel: torch.Tensor | None = None, inv_scale: float = 1.0,
    ) -> dict[str, Any]:
        """Score [B, 2] node IDs using node-indexed global, residue and mask tables.

        Supply the graph for the current fold. During training, scored interactions
        are removed before applying edge dropout. Evaluation uses the fold graph as supplied.
        """
        if pair_indices.ndim != 2 or pair_indices.size(1) != 2 or pair_indices.dtype != torch.int64:
            raise ValueError("pair_indices must be an int64 [B, 2] tensor")
        encoded = None
        if self.graph_branch is not None:
            if graph is None:
                raise ValueError(f"{self.mode} mode requires a fold graph")
            lr = graph.lr_edge_index  # [2, E]
            if self.training:
                orig_e = lr.size(1)
                expected_keep = max((1.0 - 0.5 * len(pair_indices) / max(orig_e, 1)) * (1.0 - edge_dropout), 0.5)
                inv_scale = 1.0 / expected_keep
                lr, _ = mask_supervision_edges(lr, pair_indices, graph.num_receptors, edge_dropout)
                precomputed_rel = None
            encoded = self.graph_branch.encode_nodes_and_rel(
                ligand_global, receptor_global, lr, graph, self.use_sim_edges, inv_scale, precomputed_rel,
                pair_indices=pair_indices if precomputed_rel is None else None,
            )  # [N_L, d], [N_R, d], [B, 21] or [N_L, N_R, 21]
        return self._score_encoded_pairs(
            ligand_global, receptor_global, pair_indices, encoded,
            ligand_res=ligand_res, ligand_mask=ligand_mask, receptor_res=receptor_res, receptor_mask=receptor_mask,
        )

    def _score_encoded_pairs(
        self, ligand_global: torch.Tensor, receptor_global: torch.Tensor, pair_indices: torch.Tensor,
        encoded: tuple[torch.Tensor, torch.Tensor, torch.Tensor] | None, *,
        ligand_res: torch.Tensor | None = None, ligand_mask: torch.Tensor | None = None,
        receptor_res: torch.Tensor | None = None, receptor_mask: torch.Tensor | None = None,
    ) -> dict[str, Any]:
        ligand_idx, receptor_idx = pair_indices.unbind(dim=1)  # [B], [B]
        seq_logit = graph_logit = fusion_weights = None

        if self.seq_branch is not None:
            residues = ()
            if self.use_residue_branch:
                if ligand_res is None or ligand_mask is None or receptor_res is None or receptor_mask is None:
                    raise ValueError("the residue branch requires ligand and receptor residue features and masks")
                if ligand_res.size(0) != ligand_global.size(0) or ligand_mask.shape != ligand_res.shape[:2]:
                    raise ValueError("ligand residue and mask tables must align with ligand_global")
                if receptor_res.size(0) != receptor_global.size(0) or receptor_mask.shape != receptor_res.shape[:2]:
                    raise ValueError("receptor residue and mask tables must align with receptor_global")
                residues = (
                    ligand_res.index_select(0, ligand_idx), ligand_mask.index_select(0, ligand_idx),
                    receptor_res.index_select(0, receptor_idx), receptor_mask.index_select(0, receptor_idx),
                )  # [B, L, D], [B, L], [B, R, D], [B, R]
            seq_logit = self.seq_branch(
                ligand_global.index_select(0, ligand_idx), receptor_global.index_select(0, receptor_idx),
                *residues,
            )  # [B]

        if self.graph_branch is not None:
            graph_logit = self.graph_branch.score_pairs(*encoded, pair_indices)  # [B]

        if self.fusion is not None:
            final_logit, fusion_weights = self.fusion(seq_logit.float(), graph_logit.float())
        else:
            final_logit = seq_logit if self.mode == "seq_only" else graph_logit
        return {
            "final_logit": final_logit, "seq_logit": seq_logit,
            "graph_logit": graph_logit, "fusion_weights": fusion_weights,
        }

    @torch.inference_mode()
    def predict_logits(
        self, ligand: torch.Tensor, receptor: torch.Tensor, pairs: torch.Tensor, graph: HeteroGraphData,
        residues: dict[str, torch.Tensor], batch_size: int, amp_dtype: torch.dtype | None = None,
        precomputed_rel: torch.Tensor | None = None, inv_scale: float = 1.0,
    ) -> dict[str, torch.Tensor]:
        """Return float32 CPU logits in pair order, encoding this evaluation graph once."""
        if batch_size < 1:
            raise ValueError(f"score batch_size must be positive, got {batch_size}")
        self.eval()
        logits = {"final_logit": torch.empty(len(pairs), device="cpu", dtype=torch.float32)}
        if self.seq_branch is not None:
            logits["seq_logit"] = torch.empty_like(logits["final_logit"])
        if self.graph_branch is not None:
            logits["graph_logit"] = torch.empty_like(logits["final_logit"])
        with torch.autocast(ligand.device.type, dtype=amp_dtype, enabled=amp_dtype is not None):
            encoded = None
            if self.graph_branch is not None:
                encoded = self.graph_branch.encode_nodes_and_rel(
                    ligand, receptor, graph.lr_edge_index, graph, self.use_sim_edges,
                    inv_scale=inv_scale, precomputed_rel=precomputed_rel,
                )  # [N_L, d], [N_R, d], [N_L, N_R, 21]
            for start in range(0, len(pairs), batch_size):
                rows = slice(start, start + batch_size)
                scores = self._score_encoded_pairs(ligand, receptor, pairs[rows], encoded, **residues)
                for name, buffer in logits.items():
                    buffer[rows] = scores[name].float().cpu()  # [B]
        # Single CPU output boundary finiteness check (not inside nn.Module.forward).
        for name, buffer in logits.items():
            if not torch.isfinite(buffer).all():
                raise RuntimeError(f"predict_logits produced non-finite {name}")
        return logits
