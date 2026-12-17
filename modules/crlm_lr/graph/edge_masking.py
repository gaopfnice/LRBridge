"""Remove supervised interactions from both message-passing directions."""

import torch


def mask_supervision_edges(
    lr_edge_index: torch.Tensor, batch_pos_pairs: torch.Tensor, num_receptors: int,
    edge_dropout: float = 0.0, training: bool = True,
) -> tuple[torch.Tensor, torch.Tensor]:
    if lr_edge_index.ndim != 2 or lr_edge_index.size(0) != 2 or lr_edge_index.dtype != torch.int64:
        raise ValueError("lr_edge_index must be an int64 [2, E] tensor")
    if batch_pos_pairs.ndim != 2 or batch_pos_pairs.size(1) != 2 or batch_pos_pairs.dtype != torch.int64:
        raise ValueError("batch_pos_pairs must be an int64 [B_pos, 2] tensor")
    if num_receptors < 1 or not 0 <= edge_dropout <= 1:
        raise ValueError(f"expected num_receptors >= 1 and dropout in [0, 1], got {num_receptors}, {edge_dropout}")
    if lr_edge_index.device != batch_pos_pairs.device:
        raise ValueError("lr_edge_index and batch_pos_pairs must be on the same device")

    graph_keys = lr_edge_index[0] * num_receptors + lr_edge_index[1]  # [E]
    sup_keys = batch_pos_pairs[:, 0] * num_receptors + batch_pos_pairs[:, 1]  # [B_pos]
    masked_lr = lr_edge_index[:, ~torch.isin(graph_keys, sup_keys)]  # [2, E_kept]
    if training and edge_dropout > 0.0:
        keep = torch.rand(masked_lr.size(1), device=masked_lr.device) >= edge_dropout  # [E_kept]
        masked_lr = masked_lr[:, keep]  # [2, E']
    return masked_lr, masked_lr.flip(0)  # [2, E'], [2, E']
