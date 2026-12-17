"""Training-endpoint-only preprocessing; canonical query rows are never dropped."""
import hashlib
import numpy as np
import torch
from crlm_lr.graph.builder import build_hetero_graph,HeteroGraphData
from crlm_lr.models.sequence_branch import compress_and_standardize_residues

def fit_stage_inputs(features,cfg,device,train_pairs,input_class):
    pairs=np.asarray(train_pairs)
    if pairs.ndim!=2 or pairs.shape[1]!=2 or len(pairs)==0:raise ValueError('nonempty training endpoint pairs required')
    raw_l=torch.as_tensor(features.ligand_global,device=device);raw_r=torch.as_tensor(features.receptor_global,device=device)
    ids=[torch.tensor(np.unique(pairs[:,i]),device=device,dtype=torch.long) for i in range(2)]
    if min(len(v) for v in ids)<2:raise ValueError('similarity context needs at least two training nodes per role')
    transformed=[];statistics=[]
    for raw,idx in zip([raw_l,raw_r],ids):
        if raw.ndim!=2 or raw.dtype!=torch.float32 or not torch.isfinite(raw).all():raise ValueError('invalid raw features')
        training=raw.index_select(0,idx);mean=training.mean(0,keepdim=True);std=training.std(0,unbiased=False,keepdim=True).clamp(min=1e-6)
        transformed.append((raw-mean)/std);statistics.append((mean,std))  # [N,D], 2 x [1,D]
    use_sim=cfg['model']['use_sim_edges'] and cfg['model']['mode']!='seq_only'
    g=build_hetero_graph(raw_l.index_select(0,ids[0]),raw_r.index_select(0,ids[1]),torch.empty((0,2),device=device,dtype=torch.long),sim_top_k=cfg['graph']['sim_top_k'],sim_min_cosine=cfg['graph']['sim_min_cosine'],use_sim_edges=use_sim,zscore_similarity=cfg['graph'].get('zscore_similarity',True))
    # Scatter train-only graph into complete canonical node coordinates.
    values=dict(num_ligands=len(raw_l),num_receptors=len(raw_r),lr_edge_index=g.lr_edge_index,rl_edge_index=g.rl_edge_index)
    for prefix,idx,raw in [('ll',ids[0],raw_l),('rr',ids[1],raw_r)]:
        values[prefix+'_edge_index']=idx[getattr(g,prefix+'_edge_index')]  # [2,E]
        values[prefix+'_edge_weight']=getattr(g,prefix+'_edge_weight')  # [E]
        for scale in ['5_rn','15_rn','30_rn','15_sn','p16']:
            name='sim_'+prefix+'_'+scale;matrix=raw.new_zeros((len(raw),len(raw)))
            matrix[idx[:,None],idx[None,:]]=getattr(g,name);values[name]=matrix  # [N,N]
    graph=HeteroGraphData(**values);residues={}
    if cfg['model']['use_residue_branch'] and cfg['model']['mode'] not in {'graph_only','topology_only'}:
        if not features.has_residue_features:raise ValueError('use_residue_branch requires residue features')
        for role,(mean,std) in zip(['ligand','receptor'],statistics):
            compact,mask=compress_and_standardize_residues(getattr(features,role+'_residue'),getattr(features,role+'_mask'),mean.cpu(),std.cpu(),cfg['features'].get('residue_segments',64))
            residues[role+'_res']=compact.to(device);residues[role+'_mask']=mask.to(device)
    inputs=input_class(transformed[0],transformed[1],residues,graph)
    audit={}
    for role,idx,(mean,std) in zip(['ligand','receptor'],ids,statistics):
        audit[role]=dict(training_nodes=len(idx),node_indices_sha256=hashlib.sha256(idx.cpu().numpy().tobytes()).hexdigest(),statistics_sha256=hashlib.sha256(np.concatenate([mean.cpu().numpy(),std.cpu().numpy()]).tobytes()).hexdigest())
    return inputs,audit
