"""Standardized role-specific global and hotspot residue pair representations."""

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F


def standardize_global_features(
    emb: np.ndarray | torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    values = torch.as_tensor(emb, dtype=torch.float32)  # [N, D]
    if values.ndim != 2 or min(values.shape) < 1 or not torch.isfinite(values).all():
        raise ValueError("global embeddings must be a nonempty finite [N, D] matrix")
    mean = values.mean(dim=0, keepdim=True)  # [1, D]
    std = values.std(dim=0, unbiased=False, keepdim=True).clamp(min=1e-6)  # [1, D]
    standardized = (values - mean) / std  # [N, D]
    if not torch.isfinite(mean).all() or not torch.isfinite(std).all() or not torch.isfinite(standardized).all():
        raise ValueError("global standardization produced non-finite embeddings")
    return standardized, mean, std


def compress_and_standardize_residues(
    res: np.ndarray | torch.Tensor, mask: np.ndarray | torch.Tensor,
    mean: torch.Tensor, std: torch.Tensor, target_segments: int = 64,
) -> tuple[torch.Tensor, torch.Tensor]:
    values = torch.as_tensor(res)  # [N, L, D]
    valid = torch.as_tensor(mask, device=values.device)  # [N, L]
    if values.ndim != 3 or min(values.shape) < 1 or not values.is_floating_point():
        raise ValueError("residues must be a nonempty finite [N, L, D] tensor")
    if valid.dtype != torch.bool or valid.shape != values.shape[:2]:
        raise ValueError("residue mask must be bool and match [N, L]")
    if not valid.any(dim=1).all():
        raise ValueError("residue mask contains an empty sequence")
    if target_segments < 1:
        raise ValueError("target_segments must be positive")
    mean = mean.to(device=values.device, dtype=torch.float32)  # [1, D]
    std = std.to(device=values.device, dtype=torch.float32)  # [1, D]
    if (
        mean.shape != (1, values.size(2)) or std.shape != mean.shape
        or not torch.isfinite(mean).all() or not torch.isfinite(std).all() or (std <= 0).any()
    ):
        raise ValueError("residue standardization requires finite [1, D] mean and positive std")
    n, length, dim = values.shape
    segments = min(length, target_segments)
    standardized = values.new_empty((n, segments, dim), dtype=torch.float32)  # [N, S, D]
    segment_mask = valid.new_empty((n, segments))  # [N, S]
    # Reduce one contiguous slice at a time to bound memory for full protein tables.
    for i in range(segments):
        start = (i * length + segments - 1) // segments
        end = ((i + 1) * length + segments - 1) // segments
        tokens, present = values[:, start:end], valid[:, start:end]  # [N, K, D], [N, K]
        if not torch.isfinite(tokens).all():
            raise ValueError(f"non-finite residue embeddings at positions {start} to {end - 1}")
        count = present.sum(1, keepdim=True)  # [N, 1]
        pooled = tokens.masked_fill(~present.unsqueeze(-1), 0).sum(1, dtype=torch.float32) / count.clamp(min=1)  # [N, D]
        standardized[:, i] = ((pooled - mean) / std).masked_fill(count == 0, 0)  # [N, D]
        segment_mask[:, i] = count.squeeze(1) > 0  # [N]
    # A constant global channel can still have residue variation amplified by 1 / 1e-6.
    low, high = torch.aminmax(standardized)
    half_limit = torch.finfo(torch.float16).max
    dtype = torch.bfloat16 if values.dtype == torch.bfloat16 or low < -half_limit or high > half_limit else torch.float16
    compact = standardized.to(dtype)  # [N, S, D]
    if not torch.isfinite(compact).all():
        raise ValueError("residue standardization produced non-finite embeddings")
    return compact, segment_mask  # [N, S, D], [N, S]


def _projection(in_dim: int, hidden_dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(
        nn.Linear(in_dim, hidden_dim),
        nn.LayerNorm(hidden_dim),
        nn.GELU(),
        nn.Dropout(dropout),
    )


class _ResidueEncoder(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int, kernels: tuple[int, ...], heads: int, dropout: float,
    ) -> None:
        super().__init__()
        self.projection = _projection(in_dim, hidden_dim, dropout)
        self.convs = nn.ModuleList(
            nn.Conv1d(hidden_dim, hidden_dim, kernel, padding="same") for kernel in kernels
        )
        self.merge = nn.Linear(len(kernels) * hidden_dim, hidden_dim)
        self.conv_norm = nn.LayerNorm(hidden_dim)
        self.cross_attention = nn.MultiheadAttention(
            hidden_dim, heads, dropout=dropout, bias=False, batch_first=True,
        )
        self.cross_norm = nn.LayerNorm(hidden_dim)
        self.score = nn.Linear(hidden_dim, 1, bias=False)

    def encode_residues(
        self, residues: torch.Tensor, mask: torch.Tensor, global_shape: torch.Size, role: str,
    ) -> torch.Tensor:
        if residues.ndim != 3 or (residues.shape[0], residues.shape[2]) != global_shape:
            raise ValueError(
                f"{role}_res must be [B, L, D] matching global shape {global_shape}, "
                f"got {residues.shape}"
            )
        if mask.dtype != torch.bool or mask.shape != residues.shape[:2]:
            raise ValueError(f"{role}_mask must be bool with shape {residues.shape[:2]}")
        if not residues.is_floating_point():
            raise ValueError(f"{role}_res must contain floating-point embeddings")

        padding = ~mask.unsqueeze(-1)  # [B, L, 1]
        residues = residues.masked_fill(padding, 0)  # [B, L, D]
        dev_type = residues.device.type
        autocast_on = torch.is_autocast_enabled(dev_type)
        if autocast_on and residues.dtype == torch.bfloat16 and torch.get_autocast_dtype(dev_type) == torch.float16:
            with torch.autocast(device_type=dev_type, enabled=False):
                linear, norm = self.projection[0], self.projection[1]
                projected = norm(linear(residues.to(linear.weight.dtype)))  # [B, L, d]
            tokens = self.projection[3](self.projection[2](projected)).masked_fill(padding, 0)  # [B, L, d]
        else:
            if not autocast_on:
                residues = residues.to(self.projection[0].weight.dtype)  # [B, L, D]
            tokens = self.projection(residues).masked_fill(padding, 0)  # [B, L, d]
        channels = tokens.transpose(1, 2)  # [B, d, L]
        scales = torch.cat([F.gelu(conv(channels)) for conv in self.convs], dim=1)  # [B, K*d, L]
        merged = self.merge(scales.transpose(1, 2))  # [B, L, d]
        return self.conv_norm(tokens + merged).masked_fill(padding, 0)  # [B, L, d]

    def attend(
        self, tokens: torch.Tensor, mask: torch.Tensor, partner: torch.Tensor,
        partner_mask: torch.Tensor,
    ) -> torch.Tensor:
        attended, _ = self.cross_attention(
            tokens, partner, partner, key_padding_mask=~partner_mask, need_weights=False,
        )  # [B, L, d]
        return self.cross_norm(tokens + attended).masked_fill(~mask.unsqueeze(-1), 0)  # [B, L, d]

    def pool(self, tokens: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
        scores = self.score(tokens).squeeze(-1).float().masked_fill(~mask, -1e9)  # [B, L]
        weights = scores.softmax(dim=1).to(tokens.dtype)  # [B, L]
        return (weights.unsqueeze(-1) * tokens).sum(dim=1)  # [B, d]


class SequenceBranch(nn.Module):
    def __init__(
        self, in_dim: int, hidden_dim: int = 256, res_hidden_dim: int = 96,
        conv_kernels: tuple[int, ...] = (3, 5), attn_heads: int = 4,
        dropout: float = 0.35, use_residue_branch: bool = True, use_cross_attention: bool = True,
    ) -> None:
        super().__init__()
        if in_dim < 1 or hidden_dim < 1:
            raise ValueError(f"in_dim and hidden_dim must be positive, got {in_dim} and {hidden_dim}")
        self.in_dim = in_dim
        self.use_residue_branch = use_residue_branch
        self.use_cross_attention = use_cross_attention
        self.global_l = _projection(in_dim, hidden_dim, dropout)
        self.global_r = _projection(in_dim, hidden_dim, dropout)
        if use_residue_branch:
            if not conv_kernels or any(kernel < 1 for kernel in conv_kernels):
                raise ValueError(f"conv_kernels must contain positive kernel sizes, got {conv_kernels}")
            if res_hidden_dim < 1 or attn_heads < 1 or res_hidden_dim % attn_heads:
                raise ValueError(f"res_hidden_dim={res_hidden_dim} must be divisible by attn_heads={attn_heads} > 0")
            self.residue_l = _ResidueEncoder(in_dim, res_hidden_dim, conv_kernels, attn_heads, dropout)
            self.residue_r = _ResidueEncoder(in_dim, res_hidden_dim, conv_kernels, attn_heads, dropout)
            self.r_to_s_l = nn.Linear(res_hidden_dim, hidden_dim)
            self.r_to_s_r = nn.Linear(res_hidden_dim, hidden_dim)
            self.res_gate = nn.Parameter(torch.tensor(-2.0))
            self.hotspot_mlp = nn.Sequential(nn.Linear(3, 16), nn.GELU())
        pair_dim = 4 * hidden_dim + (16 if use_residue_branch else 0)
        self.pair_mlp = nn.Sequential(
            nn.Linear(pair_dim, hidden_dim), nn.GELU(), nn.Dropout(dropout), nn.Linear(hidden_dim, 1),
        )

    def _hotspot_features(
        self, h_l: torch.Tensor, h_r: torch.Tensor, l_mask: torch.Tensor, r_mask: torch.Tensor,
    ) -> torch.Tensor:
        with torch.autocast(device_type=h_l.device.type, enabled=False):
            l_fp = h_l.float() if h_l.dtype in (torch.float16, torch.bfloat16) else h_l  # [B, L, d_r]
            r_fp = h_r.float() if h_r.dtype in (torch.float16, torch.bfloat16) else h_r  # [B, R, d_r]
            affinity = torch.bmm(
                F.normalize(l_fp, dim=-1), F.normalize(r_fp, dim=-1).transpose(1, 2),
            )  # [B, L, R]
            valid = l_mask.unsqueeze(2) & r_mask.unsqueeze(1)  # [B, L, R]
            flattened = affinity.flatten(1)  # [B, L*R]
            valid_flat = valid.flatten(1)  # [B, L*R]
            count = valid_flat.sum(dim=1)  # [B]
            masked = flattened.masked_fill(~valid_flat, -1e9)  # [B, L*R]
            top = masked.topk(min(4, masked.size(1)), dim=1).values  # [B, K]
            top_valid = torch.arange(top.size(1), device=top.device)[None, :] < count[:, None]  # [B, K]
            top_mean = top.masked_fill(~top_valid, 0).sum(dim=1) / count.clamp(min=1, max=4)  # [B]
            mean = flattened.masked_fill(~valid_flat, 0).sum(dim=1) / count.clamp(min=1)  # [B]
            statistics = torch.stack((masked.max(dim=1).values, top_mean, mean), dim=1)  # [B, 3]
        return self.hotspot_mlp(statistics)  # [B, 16]

    def forward(
        self, ligand_global: torch.Tensor, receptor_global: torch.Tensor,
        ligand_res: torch.Tensor | None = None, ligand_mask: torch.Tensor | None = None,
        receptor_res: torch.Tensor | None = None, receptor_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        if (
            ligand_global.ndim != 2 or ligand_global.size(1) != self.in_dim
            or receptor_global.shape != ligand_global.shape
        ):
            raise ValueError(
                f"ligand_global and receptor_global must both be [B, {self.in_dim}], "
                f"got {ligand_global.shape} and {receptor_global.shape}"
            )
        if not ligand_global.is_floating_point() or not receptor_global.is_floating_point():
            raise ValueError("ligand_global and receptor_global must contain floating-point embeddings")
        z_l = self.global_l(ligand_global)  # [B, d]
        z_r = self.global_r(receptor_global)  # [B, d]
        if self.use_residue_branch:
            if ligand_res is None or ligand_mask is None or receptor_res is None or receptor_mask is None:
                raise ValueError(
                    "residue branch requires ligand_res, ligand_mask, receptor_res, and receptor_mask"
                )
            h_l = self.residue_l.encode_residues(
                ligand_res, ligand_mask, ligand_global.shape, "ligand",
            )  # [B, L, d_r]
            h_r = self.residue_r.encode_residues(
                receptor_res, receptor_mask, receptor_global.shape, "receptor",
            )  # [B, R, d_r]
            if self.use_cross_attention:
                attended_l = self.residue_l.attend(h_l, ligand_mask, h_r, receptor_mask)  # [B, L, d_r]
                attended_r = self.residue_r.attend(h_r, receptor_mask, h_l, ligand_mask)  # [B, R, d_r]
            else:
                attended_l, attended_r = h_l, h_r  # [B, L, d_r], [B, R, d_r]
            gate = self.res_gate.sigmoid()
            z_l = z_l + gate * self.r_to_s_l(self.residue_l.pool(attended_l, ligand_mask))  # [B, d]
            z_r = z_r + gate * self.r_to_s_r(self.residue_r.pool(attended_r, receptor_mask))  # [B, d]
        pair = torch.cat((z_l, z_r, z_l * z_r, (z_l - z_r).abs()), dim=-1)  # [B, 4*d]
        if self.use_residue_branch:
            hot_feat = self._hotspot_features(attended_l, attended_r, ligand_mask, receptor_mask)  # [B, 16]
            pair = torch.cat((pair, hot_feat), dim=-1)  # [B, 4*d+16]
        return self.pair_mlp(pair).squeeze(-1)  # [B]
