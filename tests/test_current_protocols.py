from pathlib import Path
from dataclasses import replace
import hashlib,json
import numpy as np
import torch,pytest
from crlm_lr.data.schema import CanonicalDataset,canonical_sha256
from crlm_lr.data.splits import get_fold_data
from crlm_lr.data.current_protocols import generate_cold,group_disjoint
from crlm_lr.data.strict_protocol import physical_pair_groups,protein_identity_codes
from crlm_lr.models.multi_plm import prepare_concat_multi_plm_inputs

@pytest.fixture
def cold_data():
    rng=np.random.default_rng(578);aa=np.array(list('ACDEFGHIKLMNPQRSTVWY'));seq=[''.join(rng.choice(aa,30)) for _ in range(152)]
    ls=seq[:80];rs=seq[70:];lid=['L'+str(i) for i in range(len(ls))];rid=['R'+str(i) for i in range(len(rs))]
    p=np.column_stack(np.divmod(np.sort(rng.choice(len(ls)*len(rs),1200,False)),len(rs)));sha=canonical_sha256(lid,rid,ls,rs,p)
    return CanonicalDataset('cold_test','cold_test','test',lid,rid,ls,rs,lid,rid,p,sha,{})

@pytest.mark.parametrize('role',['ligand','receptor','both'])
@pytest.mark.parametrize('clustered',[False,True])
def test_cross_role_nested_cold(cold_data,role,clustered):
    ds=cold_data;_,_,n=protein_identity_codes(ds);groups=np.arange(n)//2 if clustered else None
    sp=generate_cold(ds,role,groups,n_repeats=1)
    for f in range(5):
        d=get_fold_data(ds,sp,0,f)
        for a,b in [('train_inner','val_inner'),('train_outer','test_outer')]:
            assert group_disjoint(ds,d[a+'_pairs'],d[b+'_pairs'],role,groups)
            assert not set(physical_pair_groups(ds,d[a+'_pairs']))&set(physical_pair_groups(ds,d[b+'_pairs']))
        for key in ['train_inner','train_outer','val_inner','test_outer']:assert set(d[key+'_labels'])=={0,1}
    assert sp.splits_sha256==generate_cold(ds,role,groups,n_repeats=1).splits_sha256

def test_full_default_numerical_and_gradient_reference():
    from crlm_lr.models.crlm_model import CRLMModel
    from crlm_lr.graph.builder import build_hetero_graph
    torch.set_num_threads(2);torch.manual_seed(1729)
    l,r=torch.randn(7,1536),torch.randn(9,1536);lr,rr=torch.randn(7,64,1536),torch.randn(9,64,1536)
    g=build_hetero_graph(l,r,torch.tensor([[0,0],[1,1],[2,2],[3,3]]),sim_top_k=3)
    m=CRLMModel(1536).eval();pairs=torch.tensor([[4,4],[5,5]])
    out=m(l,r,pairs,g,ligand_res=lr,receptor_res=rr,ligand_mask=torch.ones(7,64,dtype=torch.bool),receptor_mask=torch.ones(9,64,dtype=torch.bool))
    out['final_logit'].sum().backward();expected=json.loads((Path(__file__).parent/'data/default_model_reference.json').read_text())
    def digest(items):
        h=hashlib.sha256()
        for name,value in items:h.update(name.encode());h.update(value.detach().cpu().numpy().tobytes())
        return h.hexdigest()
    assert digest(m.state_dict().items())==expected['state_sha256']
    assert digest((n,p.grad) for n,p in m.named_parameters() if p.grad is not None)==expected['gradient_sha256']
    for name in ['final_logit','seq_logit','graph_logit']:torch.testing.assert_close(out[name].detach(),torch.tensor(expected[name]),rtol=1e-6,atol=1e-6)

def test_concat_member_training_context_isolation():
    import importlib.util
    spec=importlib.util.spec_from_file_location('strict_test',Path(__file__).parent/'test_strict_protocol.py');mod=importlib.util.module_from_spec(spec);spec.loader.exec_module(mod)
    ds,feats,cfg=mod.sample.__wrapped__();p=np.array([[i,i] for i in range(10)])
    other=replace(feats,extractor_name='other',ligand_global=feats.ligand_global*2,receptor_global=feats.receptor_global*2,ligand_residue=feats.ligand_residue*2,receptor_residue=feats.receptor_residue*2)
    a=prepare_concat_multi_plm_inputs([feats,other],cfg,torch.device('cpu'),p)
    x=other.ligand_global.copy();x[10:]+=1000;y=other.ligand_residue.copy();y[10:]+=100
    b=prepare_concat_multi_plm_inputs([feats,replace(other,ligand_global=x,ligand_residue=y)],cfg,torch.device('cpu'),p)
    torch.testing.assert_close(a.ligand[:10],b.ligand[:10],rtol=0,atol=0)
    torch.testing.assert_close(a.graph.sim_ll_15_rn,b.graph.sim_ll_15_rn,rtol=0,atol=0)
    assert a.preprocessing_audit==b.preprocessing_audit
