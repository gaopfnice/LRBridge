"""LIANA consensus (own consensus resource), ICELLNET input, no training."""
import argparse
from pathlib import Path
import pandas as pd,numpy as np
from part1 import core,cfg_load,sample,save,KEY

def run(base,out,p):
    import liana as li, anndata as ad
    c=core(base);cfg=cfg_load(base);X,o,g=sample(base,c,p);Y,lib=c.normalize(X);del X
    n=o.loc[lib>0,'cell_type'].value_counts();keep=o.cell_type.isin([ct for ct in cfg['cell_types'] if n.get(ct,0)>=20]).to_numpy()&(lib>0)
    obs=o.loc[keep,['barcode','cell_type']].set_index('barcode');obs['cell_type']=obs.cell_type.astype('category')
    A=ad.AnnData(Y[keep],obs=obs,var=pd.DataFrame(index=g));z=li.mt.rank_aggregate(A,groupby='cell_type',resource_name='consensus',expr_prop=.1,min_cells=20,use_raw=False,n_perms=None,n_jobs=1,seed=2026,inplace=False,verbose=True)
    assert isinstance(z,pd.DataFrame) and 'magnitude_rank' in z
    save(z,out/'extra_raw'/f'consensus_{p}.tsv');x=z.rename(columns={'source':'sender','target':'receiver','ligand_complex':'ligand','receptor_complex':'receptor'}).copy();v=pd.to_numeric(x.magnitude_rank,errors='raise');assert v.dropna().between(0,1).all();x['score']=1/(1+v);x=x[x.score.notna()];assert not x.duplicated(KEY).any();save(x[KEY+['score']],out/'liana'/'own'/f'consensus_{p}.tsv')

def ic_input(out,p):
    x=pd.read_csv(out/'celltype_expression.tsv',sep='\t');x=x[(x.patient==p)&(x.n_cells>=20)].copy();x.loc[x.det<.1,'mean']=0;d=x.pivot(index='gene',columns='cell_type',values='mean');assert d.notna().all().all();d.to_csv(out/'extra_raw'/f'icellnet_expr_{p}.tsv',sep='\t')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--base',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--patient',required=True);a.add_argument('--stage',choices=['consensus','ic_input'],required=True);v=a.parse_args();(v.out/'extra_raw').mkdir(exist_ok=True);run(v.base,v.out,v.patient) if v.stage=='consensus' else ic_input(v.out,v.patient)
