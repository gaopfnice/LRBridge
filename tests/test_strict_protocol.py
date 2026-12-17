from dataclasses import replace
from pathlib import Path
import numpy as np
import pytest,torch,yaml
from crlm_lr.data.schema import CanonicalDataset,canonical_sha256
from crlm_lr.data.splits import get_fold_data
from crlm_lr.data.strict_protocol import generate_strict_cv_splits,physical_pair_groups,protein_identity_codes
from crlm_lr.features.store import FeatureBundle
from crlm_lr.training import trainer

def test_vectorized_fold_assignment_matches_installed_native_implementation():
    from sklearn.model_selection import StratifiedGroupKFold
    from crlm_lr.data.strict_protocol import EquivalentStratifiedGroupKFold
    rng=np.random.default_rng(789)
    for n in [2,5,10]:
        native=StratifiedGroupKFold(n_splits=n);fast=EquivalentStratifiedGroupKFold(n_splits=n)
        for _ in range(200):
            counts=rng.integers(0,100,(n,2)).astype(np.float64);group=rng.integers(0,5,2).astype(np.float64);totals=counts.sum(0)+group+1
            original=counts.copy()
            assert native._find_best_fold(counts,totals,group)==fast._find_best_fold(counts,totals,group)
            np.testing.assert_array_equal(counts,original)
    for seed in [2026,2027]:
        groups=np.repeat(np.arange(250),rng.integers(1,5,250));labels=(groups%2).astype(np.int64);x=np.zeros((len(groups),1))
        for n in [5,10]:
            native=StratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed)
            fast=EquivalentStratifiedGroupKFold(n_splits=n,shuffle=True,random_state=seed)
            for (a,b),(c,d) in zip(native.split(x,labels,groups),fast.split(x,labels,groups)):
                np.testing.assert_array_equal(a,c);np.testing.assert_array_equal(b,d)

@pytest.fixture
def sample():
    torch.set_num_threads(2);rng=np.random.default_rng(901);nl,nr,dim,cap=16,18,8,4
    lid=[f'L{i}' for i in range(nl)];rid=[f'R{i}' for i in range(nr)]
    ls=['A'*(i+2)+'CDE' for i in range(nl)];rs=['G'*(i+2)+'HIK' for i in range(nr)]
    ls[1]=ls[0];rs[0]=ls[2];rs[1]=ls[3];ls[4]='ACUDE';rs[4]='ACCDE'
    p=np.column_stack(np.divmod(np.sort(rng.choice(nl*nr,64,replace=False)),nr));sha=canonical_sha256(lid,rid,ls,rs,p)
    ds=CanonicalDataset('audit','audit','audit',lid,rid,ls,rs,lid,rid,p,sha,{})
    a=rng.normal(size=(nl+nr,cap,dim)).astype(np.float16);g=a.mean(1).astype(np.float32);mask=np.ones((nl+nr,cap),dtype=bool)
    feats=FeatureBundle('audit',sha,'audit',True,dim,cap,g[:nl],g[nl:],a[:nl],mask[:nl],a[nl:],mask[nl:],{})
    cfg=yaml.safe_load((Path(trainer.__file__).resolve().parents[3]/'configs/model_default.yaml').read_text())
    cfg['model'].update(seq_hidden_dim=8,seq_res_hidden_dim=8,seq_attn_heads=2,seq_conv_kernels=[3],graph_hidden_dim=8,graph_num_layers=1)
    cfg['features']['residue_segments']=4;cfg['graph']['sim_top_k']=3;cfg['training'].update(epochs=2,min_refit_epochs=2,batch_size=32)
    return ds,feats,cfg

def test_normalized_cross_role_and_physical_groups(sample):
    ds,_,_=sample;l,r,_=protein_identity_codes(ds)
    assert l[0]==l[1] and l[2]==r[0] and l[4]==r[4]
    g=physical_pair_groups(ds,np.array([[2,1],[3,0],[0,5],[1,5]]))
    assert g[0]==g[1] and g[2]==g[3]

def test_complete_grouped_partitions_and_negative_conflicts(sample):
    ds,_,_=sample;s=generate_strict_cv_splits(ds,n_repeats=2,n_folds=5)
    assert s.splits_sha256==generate_strict_cv_splits(ds,n_repeats=2,n_folds=5).splits_sha256
    positives=set(physical_pair_groups(ds,ds.positive_pairs))
    for r in range(2):
        assert not positives&set(physical_pair_groups(ds,s.neg_pairs[r]))
        for f in range(5):
            d=get_fold_data(ds,s,r,f)
            for a,b in [('train_outer','test_outer'),('train_inner','val_inner')]:
                assert not set(physical_pair_groups(ds,d[a+'_pairs']))&set(physical_pair_groups(ds,d[b+'_pairs']))
            assert len(d['train_outer_pairs'])+len(d['test_outer_pairs'])==2*len(ds.positive_pairs)

def test_heldout_features_do_not_affect_training_context(sample):
    ds,features,cfg=sample;pairs=np.array([[i,i] for i in range(10)])
    cpu=torch.device('cpu');base=trainer.prepare_model_inputs(features,cfg,cpu,pairs)
    lg=features.ligand_global.copy();rg=features.receptor_global.copy();lr=features.ligand_residue.copy();rr=features.receptor_residue.copy()
    lg[10:]+=1000;rg[10:]-=1000;lr[10:]+=100;rr[10:]-=100
    mutated=trainer.prepare_model_inputs(replace(features,ligand_global=lg,receptor_global=rg,ligand_residue=lr,receptor_residue=rr),cfg,cpu,pairs)
    torch.testing.assert_close(base.ligand[:10],mutated.ligand[:10],rtol=0,atol=0)
    torch.testing.assert_close(base.receptor[:10],mutated.receptor[:10],rtol=0,atol=0)
    torch.testing.assert_close(base.residues['ligand_res'][:10],mutated.residues['ligand_res'][:10],rtol=0,atol=0)
    for name,value in vars(base.graph).items():
        if isinstance(value,torch.Tensor):torch.testing.assert_close(value,getattr(mutated.graph,name),rtol=0,atol=0)
    model=trainer.CRLMModel(8,**cfg['model']).eval();g=base.graph.with_interactions(pairs);gm=mutated.graph.with_interactions(pairs)
    query=torch.tensor([[0,1],[2,3]],dtype=torch.long)
    a=model.predict_logits(base.ligand,base.receptor,query,g,base.residues,32)
    b=model.predict_logits(mutated.ligand,mutated.receptor,query,gm,mutated.residues,32)
    for k in a:torch.testing.assert_close(a[k],b[k],rtol=0,atol=0)
    assert base.preprocessing_audit==mutated.preprocessing_audit
    with pytest.raises(ValueError,match='train_pairs'):trainer.prepare_model_inputs(features,cfg,cpu)

def test_test_labels_cannot_change_training_or_selection(sample,monkeypatch):
    ds,features,cfg=sample;sp=generate_strict_cv_splits(ds,n_repeats=1,n_folds=2)
    original=trainer.get_fold_data
    a=trainer.train_and_evaluate_fold(ds,sp,features,0,0,cfg,torch.device('cpu'))
    def flipped(*args):
        d=original(*args);d['test_outer_labels']=1-d['test_outer_labels'];return d
    monkeypatch.setattr(trainer,'get_fold_data',flipped)
    b=trainer.train_and_evaluate_fold(ds,sp,features,0,0,cfg,torch.device('cpu'))
    np.testing.assert_array_equal(a['test_probs'],b['test_probs'])
    for k in ['best_epoch','best_val_score','refit_epochs','fusion_weights','fusion_bias','preprocessing_audit']:assert a[k]==b[k]
