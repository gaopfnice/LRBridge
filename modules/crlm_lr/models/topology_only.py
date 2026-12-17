"""Classifier on the exact 21 engineered features with no node encoder or GNN."""
import torch
from torch import nn
from crlm_lr.models.graph_branch import compute_hetero_relational_features


class TopologyOnlyBranch(nn.Module):
    def __init__(self, hidden_dim=128, dropout=.30):
        super().__init__()
        self.use_topology_features=True
        self.classifier=nn.Sequential(nn.Linear(21,hidden_dim),nn.GELU(),
                                      nn.Linear(hidden_dim,hidden_dim),nn.GELU(),
                                      nn.Dropout(dropout),nn.Linear(hidden_dim,1))

    def encode_nodes_and_rel(self, ligand_global,receptor_global,lr_edge_index,graph,
                             use_sim_edges=True,inv_scale=1.,precomputed_rel=None,pair_indices=None):
        relational=precomputed_rel
        if relational is None:
            relational=compute_hetero_relational_features(lr_edge_index,graph,use_sim_edges,inv_scale,pair_indices)
        expected=((len(pair_indices),21) if pair_indices is not None and precomputed_rel is None
                  else (graph.num_ligands,graph.num_receptors,21))
        if relational.shape!=expected or relational.dtype!=torch.float32:
            raise ValueError(f'expected float32 topology features {expected}, got {relational.shape} {relational.dtype}')
        return None,None,relational  # no node representations; [B,21] or [N_L,N_R,21]

    def score_pairs(self,z_l,z_r,relational,pairs):
        if z_l is not None or z_r is not None:
            raise ValueError('topology_only has no encoded node inputs')
        features=relational if relational.ndim==2 else relational[pairs[:,0],pairs[:,1]]  # [B,21]
        if features.shape!=(len(pairs),21): raise ValueError('topology-only pair feature shape mismatch')
        return self.classifier(features).squeeze(-1)  # [B]
