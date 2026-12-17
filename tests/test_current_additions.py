from dataclasses import replace
from pathlib import Path
import importlib.util
import numpy as np
import pytest
import torch
from crlm_lr.features.training_pca import fit_training_pca
from crlm_lr.data.strict_clusters import strict_clusters,exact_identity

def fixture():
    spec=importlib.util.spec_from_file_location('strict_fixture',Path(__file__).parent/'test_strict_protocol.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    return mod.sample.__wrapped__()

def test_stage_specific_dual_ensemble_integration():
    from crlm_lr.data.strict_protocol import generate_strict_cv_splits
    from crlm_lr.models.multi_plm import _ensemble_fold
    ds,feats,cfg=fixture();cfg['training'].update(epochs=1,min_refit_epochs=1)
    other=replace(feats,extractor_name='second',ligand_global=feats.ligand_global*2,receptor_global=feats.receptor_global*2)
    splits=generate_strict_cv_splits(ds,n_repeats=1,n_folds=2)
    result=_ensemble_fold(ds,splits,[feats,other],None,0,0,cfg,torch.device('cpu'))
    assert len(result['preprocessing_audit']['inner'])==len(result['preprocessing_audit']['outer'])==2
    assert np.isfinite(result['test_probs']).all()

@pytest.mark.parametrize('override',[
    dict(mode='seq_only',use_residue_branch=False),dict(mode='seq_only'),
    dict(use_cross_attention=False),dict(use_topology_features=False),
    dict(mode='graph_only'),dict(mode='topology_only'),dict(use_residue_branch=False)])
def test_all_current_ablations_train_and_score(override):
    from crlm_lr.data.strict_protocol import generate_strict_cv_splits
    from crlm_lr.training.trainer import train_and_evaluate_fold
    ds,feats,cfg=fixture();cfg['training'].update(epochs=1,min_refit_epochs=1);cfg['model'].update(override)
    splits=generate_strict_cv_splits(ds,n_repeats=1,n_folds=2)
    result=train_and_evaluate_fold(ds,splits,feats,0,0,cfg,torch.device('cpu'))
    assert np.isfinite(result['test_probs']).all() and set(result['metrics'])=={'auc','aupr','precision','recall','accuracy','f1'}

def test_pca_held_nodes_do_not_change_training_projection():
    rng=np.random.default_rng(9);raw=rng.normal(size=(18,310));idx=np.arange(12)
    a,info=fit_training_pca(raw,idx);raw[12:]+=3000
    b,other=fit_training_pca(raw,idx)
    np.testing.assert_array_equal(a[:12],b[:12]);assert info==other
    assert a.shape==(18,300) and info['numerical_training_rank']<=11

def test_exhaustive_clusters_and_cache(tmp_path):
    seq=['AAAAAA','AAAACC','CCCCCC','ACACAC','GGGGGG','AAAAAA']
    ids,upper=strict_clusters(seq,tmp_path)
    for i,a in enumerate(seq):
        for j,b in enumerate(seq):
            m,n=exact_identity(a,b)
            assert upper[i,j]>=m/n
            if m/n>=.4:assert ids[i]==ids[j]
    x,y=strict_clusters(seq,tmp_path);np.testing.assert_array_equal(x,ids);np.testing.assert_array_equal(y,upper)
    with pytest.raises(ValueError):strict_clusters(seq+['TTTTTT'],tmp_path)

def test_discovery_full_training_and_group_oob(tmp_path):
    spec=importlib.util.spec_from_file_location('strict_fixture',Path(__file__).parent/'test_strict_protocol.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ds,feats,cfg=mod.sample.__wrapped__()
    # A small synthetic integration test uses every training stage and every query.
    cfg['training'].update(epochs=1,patience=1,min_refit_epochs=1)
    from crlm_lr.inference.current_discovery import run_discovery
    from crlm_lr.data.strict_protocol import physical_pair_groups
    result=run_discovery(ds,feats,cfg,tmp_path,torch.device('cpu'),n_bags=10)
    assert result['stage']=='complete'
    with np.load(tmp_path/'bag_assignments.npz') as z:
        pairs=z['unlabeled_pairs'];bags=z['bag_neg_indices'];g=physical_pair_groups(ds,pairs)
        for i,bag in enumerate(bags):
            with np.load(tmp_path/f'bag{i:02d}_preds.npz') as pred:
                assert not set(g[pred['indices']])&set(g[bag])
    assert run_discovery(ds,feats,cfg,tmp_path,torch.device('cpu'),n_bags=10)['stage']=='complete'
    with pytest.raises(ValueError):run_discovery(ds,feats,{**cfg,'new_setting':True},tmp_path,torch.device('cpu'),n_bags=10)
