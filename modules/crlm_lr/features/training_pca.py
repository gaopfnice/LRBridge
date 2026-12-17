"""Full300-component covariance PCA fitted only on stage-training endpoint rows."""
import hashlib
import numpy as np

def fit_training_pca(raw,training_indices,components=300):
    raw=np.asarray(raw,dtype=np.float64);idx=np.unique(np.asarray(training_indices,dtype=np.int64))
    if raw.ndim!=2 or not np.isfinite(raw).all() or len(idx)<2 or raw.shape[1]<components:raise ValueError('invalid full-rank descriptor dimensions or training endpoints')
    train=raw[idx];mean=train.mean(0);center=train-mean
    covariance=center.T@center/(len(idx)-1)
    values,vectors=np.linalg.eigh(covariance)
    order=np.argsort(values)[::-1][:components];basis=vectors[:,order].T
    signs=np.sign(basis[np.arange(components),np.argmax(abs(basis),axis=1)]);basis*=np.where(signs==0,1,signs)[:,None]
    transformed=((raw-mean)@basis.T).astype(np.float32)
    audit=dict(training_nodes=len(idx),components=components,numerical_training_rank=int(np.count_nonzero(values>max(float(values.max()),0.)*max(center.shape)*np.finfo(np.float64).eps)),fitting_rows_sha256=hashlib.sha256(idx.tobytes()).hexdigest(),mean_sha256=hashlib.sha256(mean.tobytes()).hexdigest(),basis_sha256=hashlib.sha256(basis.tobytes()).hexdigest(),zero_variance_components_are_covariance_nullspace=bool(len(idx)-1<components))
    if not np.isfinite(transformed).all():raise ValueError('nonfinite train-only PCA projections')
    return transformed,audit
