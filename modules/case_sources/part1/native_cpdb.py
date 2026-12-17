"""Official CellPhoneDB v5 method 1, no permutation; strict directional subset."""
import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from part1 import save
from importlib.metadata import version
from cellphonedb.src.core.methods import cpdb_analysis_method
p=argparse.ArgumentParser();p.add_argument('--input',type=Path,required=True);p.add_argument('--db',type=Path,required=True);p.add_argument('--work',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();a.work.mkdir(parents=True,exist_ok=False)
meta=pd.read_csv(a.input/'meta.tsv',sep='\t');meta=meta.rename(columns={'barcode':'Cell'});assert {'Cell','cell_type'}<=set(meta);meta.to_csv(a.work/'meta.tsv',sep='\t',index=False)
res=cpdb_analysis_method.call(cpdb_file_path=str(a.db),meta_file_path=str(a.work/'meta.tsv'),counts_file_path=str(a.input/'cp10k.h5ad'),counts_data='hgnc_symbol',output_path=str(a.work),threshold=.1,threads=1,result_precision=8,separator='|',score_interactions=False)
assert 'means' in res, list(res);m=res['means'];assert {'partner_a','partner_b','gene_a','gene_b','receptor_a','receptor_b'}<=set(m)
for col in ['receptor_a','receptor_b']:
    v=m[col].astype(str).str.lower();assert v.isin(['true','false','1','0']).all();m[col]=v.isin(['true','1'])
# Use only unambiguous ligand -> receptor annotation. Retain complexes as intact partner IDs.
cts=set(meta.cell_type);cols=[f'{s}|{r}' for s in sorted(cts) for r in sorted(cts) if f'{s}|{r}' in m.columns];assert cols
z=m[m.receptor_a^m.receptor_b].copy();z['a']=z.gene_a.fillna('').replace('',np.nan).fillna(z.partner_a);z['b']=z.gene_b.fillna('').replace('',np.nan).fillna(z.partner_b)
z=z.melt(id_vars=['a','b','receptor_a'],value_vars=cols,var_name='edge',value_name='score');z[['sender','receiver']]=z.edge.str.split('|',regex=False,expand=True);rev=z.receptor_a;z.loc[rev,['sender','receiver']]=z.loc[rev,['receiver','sender']].to_numpy();z['ligand']=np.where(rev,z.b,z.a);z['receptor']=np.where(rev,z.a,z.b);z['score']=pd.to_numeric(z.score,errors='raise');z=z[np.isfinite(z.score)&(z.score>0)];save(z,a.work/'directed_raw.tsv');save(z.groupby(['sender','receiver','ligand','receptor'],as_index=False).score.max(),a.out);(a.work/'version.txt').write_text(version('cellphonedb')+'\n')
