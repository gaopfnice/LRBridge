"""Role-shared normalized identities and leakage-safe physical-pair partitions."""
import numpy as np
from sklearn.model_selection import StratifiedGroupKFold
from crlm_lr.data.schema import content_sha256
from crlm_lr.data.splits import CVSplits

_IDENTITY_CACHE = {}

class EquivalentStratifiedGroupKFold(StratifiedGroupKFold):
    """Vectorize the installed sklearn fold objective, preserving ordered tie-breaking."""
    def _find_best_fold(self,y_counts_per_fold,y_cnt,group_y_counts):
        n=self.n_splits
        trial=np.broadcast_to(y_counts_per_fold,(n,*y_counts_per_fold.shape)).copy()
        trial[np.arange(n),np.arange(n)]+=group_y_counts
        evaluations=np.std(trial/y_cnt.reshape(1,1,-1),axis=1).mean(axis=1)
        sizes=y_counts_per_fold.sum(axis=1)
        best=None;minimum=np.inf;minimum_size=np.inf
        for i in range(n):
            value=evaluations[i];size=sizes[i]
            if value<minimum or (np.isclose(value,minimum) and size<minimum_size):
                best=i;minimum=value;minimum_size=size
        return best

def protein_identity_codes(dataset):
    if dataset.dataset_sha256 in _IDENTITY_CACHE:
        return _IDENTITY_CACHE[dataset.dataset_sha256]
    seq=[s.strip().upper().replace('U','C') for s in dataset.ligand_seqs+dataset.receptor_seqs]
    if any(not s for s in seq):raise ValueError('empty protein sequence')
    _,inverse=np.unique(seq,return_inverse=True)
    inverse.flags.writeable=False
    result=(inverse[:len(dataset.ligand_ids)],inverse[len(dataset.ligand_ids):],int(inverse.max())+1)
    _IDENTITY_CACHE[dataset.dataset_sha256]=result
    return result

def physical_pair_groups(dataset,pairs):
    ligand,receptor,n=protein_identity_codes(dataset)
    a,b=ligand[pairs[:,0]],receptor[pairs[:,1]]
    return np.minimum(a,b)*n+np.maximum(a,b)  # [N_pairs]

def generate_strict_cv_splits(dataset,n_repeats=20,n_folds=5,base_seed=2026,inner_val_ratio=.1):
    n_pos=len(dataset.positive_pairs)
    if n_repeats<1 or n_folds<2 or not 0<inner_val_ratio<1:raise ValueError('invalid CV specification')
    all_pairs=np.column_stack(np.divmod(np.arange(len(dataset.ligand_ids)*len(dataset.receptor_ids)),len(dataset.receptor_ids)))
    groups_all=physical_pair_groups(dataset,all_pairs);positive_groups=physical_pair_groups(dataset,dataset.positive_pairs)
    candidates=all_pairs[~np.isin(groups_all,np.unique(positive_groups))]
    if len(candidates)<n_pos:raise ValueError('insufficient conflict-free working negatives')
    labels=np.repeat(np.array([1,0],dtype=np.int64),n_pos)
    seeds=np.arange(base_seed,base_seed+n_repeats,dtype=np.int64)
    negative=np.empty((n_repeats,n_pos,2),dtype=np.int64);folds=np.empty((n_repeats,2*n_pos),dtype=np.int8);val=np.zeros((n_repeats,n_folds,2*n_pos),dtype=bool)
    for r,seed in enumerate(seeds):
        rng=np.random.RandomState(seed);negative[r]=candidates[rng.choice(len(candidates),n_pos,replace=False)]
        pairs=np.concatenate([dataset.positive_pairs,negative[r]]);groups=physical_pair_groups(dataset,pairs)
        splitter=EquivalentStratifiedGroupKFold(n_splits=n_folds,shuffle=True,random_state=rng)
        for f,(train,test) in enumerate(splitter.split(pairs,labels,groups)):
            inner=EquivalentStratifiedGroupKFold(n_splits=round(1/inner_val_ratio),shuffle=True,random_state=rng)
            inner_train,inner_val=next(inner.split(pairs[train],labels[train],groups[train]))
            for subset in [test,train[inner_train],train[inner_val]]:
                if set(labels[subset])!={0,1}:raise ValueError('split lacks both classes')
            if set(groups[test])&set(groups[train]) or set(groups[train[inner_train]])&set(groups[train[inner_val]]):raise RuntimeError('physical pair group leakage')
            folds[r,test]=f;val[r,f,train[inner_val]]=True
    metadata=dict(dataset_name=dataset.dataset_name,dataset_sha256=dataset.dataset_sha256,n_repeats=n_repeats,n_folds=n_folds,base_seed=base_seed,inner_val_ratio=inner_val_ratio)
    arrays=dict(repeat_seeds=seeds,neg_pairs=negative,fold_ids=folds,inner_val_mask=val)
    return CVSplits(**metadata,**arrays,splits_sha256=content_sha256(metadata,arrays))
