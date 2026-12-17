"""Nested inductive cold partitions sharing protein identity across both roles."""
import numpy as np
from crlm_lr.data.schema import content_sha256
from crlm_lr.data.splits import CVSplits,_partition_groups_balanced
from crlm_lr.data.strict_protocol import protein_identity_codes,physical_pair_groups

def group_disjoint(dataset,train,test,role,groups=None):
    l,r,n=protein_identity_codes(dataset)
    if groups is not None:l,r=groups[l],groups[r]
    a=np.unique(l[test[:,0]] if role=='ligand' else r[test[:,1]] if role=='receptor' else np.concatenate([l[test[:,0]],r[test[:,1]]]))
    b=np.unique(np.concatenate([l[train[:,0]],r[train[:,1]]]))
    return not np.intersect1d(a,b).size

def generate_cold(dataset,role,groups=None,n_repeats=20,n_folds=5,base_seed=2026,inner_val_ratio=.1):
    if role not in {'ligand','receptor','both'}:raise ValueError(role)
    l,r,n=protein_identity_codes(dataset)
    if groups is not None:
        if len(groups)!=n or np.min(groups)<0:raise ValueError('joint cluster mapping must cover both roles')
        l,r=groups[l],groups[r]
    ng=int(max(l.max(),r.max()))+1;pos=dataset.positive_pairs;np_=len(pos)
    all_pairs=np.column_stack(np.divmod(np.arange(len(dataset.ligand_ids)*len(dataset.receptor_ids)),len(dataset.receptor_ids)))
    kg=physical_pair_groups(dataset,all_pairs);keep=~np.isin(kg,physical_pair_groups(dataset,pos));pool=all_pairs[keep];kg=kg[keep]
    distinct,first=np.unique(kg,return_index=True)
    if len(first)<np_:raise ValueError('not enough distinct working-negative physical pairs')
    # Select one canonical representative per unknown physical group; no contradictory aliases.
    pool=pool[first]
    labels=np.repeat(np.array([1,0],dtype=np.int64),np_);seeds=np.arange(base_seed,base_seed+n_repeats,dtype=np.int64)
    negative=np.empty((n_repeats,np_,2),np.int64);foldids=np.full((n_repeats,2*np_),-1,np.int8)
    shape=(n_repeats,n_folds,2*np_);outer=np.zeros(shape,bool);inner=np.zeros(shape,bool);val=np.zeros(shape,bool)
    for rep,seed in enumerate(seeds):
        rng=np.random.RandomState(seed);negative[rep]=pool[rng.choice(len(pool),np_,replace=False)];pairs=np.concatenate([pos,negative[rep]]);a,b=l[pairs[:,0]],r[pairs[:,1]]
        weights=np.bincount(l[pos[:,0]],minlength=ng) if role=='ligand' else np.bincount(r[pos[:,1]],minlength=ng) if role=='receptor' else np.bincount(np.concatenate([l[pos[:,0]],r[pos[:,1]]]),minlength=ng)
        if np.count_nonzero(weights)<n_folds:raise ValueError('fewer than5 positive protein/cluster groups; strict CV cannot be supported')
        assignment=_partition_groups_balanced(weights,n_folds,rng)
        for f in range(n_folds):
            focus=l if role=='ligand' else r if role=='receptor' else np.concatenate([l,r])
            held=np.unique(focus[assignment[focus]==f])
            test=(assignment[a]==f)&(assignment[b]==f) if role=='both' else assignment[a if role=='ligand' else b]==f
            train=~np.isin(a,held)&~np.isin(b,held)
            foldids[rep,test]=f;outer[rep,f]=train
            innerweights=np.bincount((a[:np_] if role=='ligand' else b[:np_])[train[:np_]],minlength=ng) if role!='both' else np.bincount(np.concatenate([a[:np_][train[:np_]],b[:np_][train[:np_]]]),minlength=ng)
            eligible=np.unique(a[train] if role=='ligand' else b[train] if role=='receptor' else np.concatenate([a[train],b[train]]))
            blocks=3 if role=='both' else round(1/inner_val_ratio)
            if np.count_nonzero(innerweights[eligible])<blocks:raise ValueError('insufficient inner positive groups for matched cold validation')
            ia=np.full(ng,-1,np.int16);ia[eligible]=_partition_groups_balanced(innerweights[eligible],blocks,rng)
            ih=eligible[ia[eligible]==0]
            valid=train & ((ia[a]==0)&(ia[b]==0) if role=='both' else ia[a if role=='ligand' else b]==0)
            it=train & ~np.isin(a,ih)&~np.isin(b,ih)
            inner[rep,f]=it;val[rep,f]=valid
            for mask in [test,train,valid,it]:
                if set(labels[mask])!={0,1}:raise ValueError('strict cold partition lacks both classes; no sample or seed replacement performed')
            if not group_disjoint(dataset,pairs[train],pairs[test],role,groups) or not group_disjoint(dataset,pairs[it],pairs[valid],role,groups):raise RuntimeError('cross-role protein leakage')
    metadata=dict(dataset_name=dataset.dataset_name,dataset_sha256=dataset.dataset_sha256,n_repeats=n_repeats,n_folds=n_folds,base_seed=base_seed,inner_val_ratio=inner_val_ratio)
    arrays=dict(repeat_seeds=seeds,neg_pairs=negative,fold_ids=foldids,inner_val_mask=val,outer_train_mask=outer,inner_train_mask=inner)
    return CVSplits(**metadata,**arrays,splits_sha256=content_sha256(metadata,arrays))
