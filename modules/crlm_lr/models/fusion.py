"""Combine branch logits with positive scalar weights."""

import math

import torch
from torch import nn
from torch.nn import functional as F


class ScoreLevelFusion(nn.Module):
    def __init__(self, fusion_type: str = "learned"):
        super().__init__()
        if fusion_type not in {"learned", "fixed_equal"}:
            raise ValueError(f"unknown fusion_type {fusion_type!r}")
        self.fusion_type = fusion_type
        if fusion_type == "learned":
            initial = math.log(math.expm1(0.5))
            self.raw_w_seq = nn.Parameter(torch.tensor(initial))
            self.raw_w_graph = nn.Parameter(torch.tensor(initial))
            self.bias = nn.Parameter(torch.zeros(()))

    @torch.no_grad()
    def get_weights(self) -> tuple[float, float]:
        if self.fusion_type == "fixed_equal":
            return (0.5, 0.5)
        weights = F.softplus(torch.stack((self.raw_w_seq, self.raw_w_graph))).tolist()
        return (float(weights[0]), float(weights[1]))

    def forward(
        self, seq_logit: torch.Tensor, graph_logit: torch.Tensor,
    ) -> tuple[torch.Tensor, tuple[float, float] | None]:
        if seq_logit.ndim != 1 or seq_logit.shape != graph_logit.shape:
            raise ValueError(f"branch logits must have matching shapes [B], got {seq_logit.shape}, {graph_logit.shape}")
        if self.fusion_type == "fixed_equal":
            final = 0.5 * seq_logit + 0.5 * graph_logit  # [B]
        else:
            w_seq, w_graph = F.softplus(self.raw_w_seq), F.softplus(self.raw_w_graph)
            final = w_seq * seq_logit + w_graph * graph_logit + self.bias  # [B]
        return final, None if self.training else self.get_weights()
