"""Compute only missing genes; preserve accepted all-gene library normalization and G1 results."""
from pathlib import Path
import sys,json,shutil,importlib.util
import numpy as np
import pandas as pd
from common import ROOT,read,save,sha256,write_json
O=ROOT.parent/'part4_discovery';B=ROOT.parent
sys.path.append(str(O))
def original_missing(genes):
 spec=importlib.util.spec_from_file_location('accepted_part3',B/'part3_remodeling/core_part3.py');m=importlib.util.module_from_spec(spec);sys.modules[spec.name]=m;spec.loader.exec_module(m);rows=[]
 for r in read(B/'part3_remodeling/inputs/samples.tsv').itertuples():
  X,g,obs=m.load_sample(r);s,comp=m.expression_stats(X,g,obs,genes);s['patient']=r.patient;s['condition']=r.condition;rows.append(s);print('ORIGINAL_ADDITIONAL',r.sample,len(s),flush=True)
 return pd.concat(rows,ignore_index=True)
def external_missing(wanted):
 from external_expression import chunks,verify_integer_counts
 meta=read(O/'inputs/external_cell_metadata.tsv');lib=read(O/'results/external_library_sizes_all_genes.tsv.gz');meta=meta.set_index('cell_id').loc[lib.cell_id].reset_index();library=lib.library_size.to_numpy();keep=meta.include.eq(1).to_numpy()&(library>0)&meta.lineage.notna().to_numpy();cols=['patient','condition','lineage'];groups=meta.loc[keep,cols].drop_duplicates().sort_values(cols).reset_index(drop=True);groups['group_id']=np.arange(len(groups));meta['cell_index']=np.arange(len(meta));mapping=meta.merge(groups,on=cols,how='left',validate='many_to_one').sort_values('cell_index');ids=mapping.loc[keep,'group_id'].to_numpy(int);n=np.bincount(ids,minlength=len(groups));scale=np.divide(1e4,library,out=np.zeros_like(library,dtype=float),where=library>0);rows=[]
 matrix=O/'inputs/external/GSE132465/GSE132465_GEO_processed_CRC_10X_raw_UMI_count_matrix.txt.gz'
 for block in chunks(matrix,wanted=set(wanted)):
  assert list(block.columns)==list(lib.cell_id)
  for gene,raw in block.iterrows():
   x=raw.to_numpy(float);verify_integer_counts(x);v=np.log1p(x*scale)[keep];z=groups.copy();z['gene']=gene;z['n_cells']=n;z['mean']=np.bincount(ids,weights=v,minlength=len(n))/n;z['det']=np.bincount(ids,weights=(x[keep]>0),minlength=len(n))/n;rows.append(z.drop(columns='group_id'))
 return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame()
def run():
 from communication_part4 import run as communicate
 controls=read(ROOT/'results/tables/extended_controls.tsv');targets=read(O/'inputs/hypotheses.tsv');targets=targets[targets.group.eq('G1')].copy();genes=set(controls.ligand)|set(controls.receptor)|set(targets.ligand)|set(targets.receptor);save(pd.DataFrame({'gene':sorted(genes)}),ROOT/'inputs/extended_required_genes.tsv')
 stats={};audit={}
 for cohort,src,compute in [('original',O/'inputs/original_expression.tsv.gz',original_missing),('external',O/'results/external_expression.tsv.gz',external_missing)]:
  prior=read(src);missing=sorted(genes-set(prior.gene));print('MISSING_GENES',cohort,missing,flush=True)
  extra_path=ROOT/'results/tables'/(cohort+'_additional_gene_expression.tsv.gz')
  if missing:
   extra=read(extra_path) if extra_path.exists() else compute(missing);save(extra,extra_path);assert set(extra.gene)<=set(missing);combined=pd.concat([prior,extra],ignore_index=True)
  else:combined=prior
  keys=['patient','condition','lineage','gene'];assert not combined.duplicated(keys).any();stats[cohort]=ROOT/'inputs'/(cohort+'_extended_expression.tsv.gz');save(combined,stats[cohort]);audit[cohort]={'reused_source':str(src),'source_sha256':sha256(src),'missing_genes':missing,'new_rows':len(combined)-len(prior),'all_gene_library_cache_reused':cohort=='external'}
 for protocol in ['B','C']:
  inputs=ROOT/'inputs'/('protocol_'+protocol);inputs.mkdir(exist_ok=True);hs=pd.concat([targets,controls[controls.protocol.eq(protocol)]],ignore_index=True);save(hs,inputs/'hypotheses.tsv');shutil.copyfile(O/'inputs/frozen_disease_direction.tsv',inputs/'frozen_disease_direction.tsv');out=ROOT/'results/tables'/('communication_'+protocol)
  for cohort in ['original','external']:
   communicate(inputs,stats[cohort],cohort,out);shutil.copyfile(out/(cohort+'_matched.tsv'),ROOT/'results/tables'/(cohort+'_protocol_'+protocol+'_matched.tsv'))
   if cohort=='external':
    old=read(O/'results/external_replication.tsv').sort_values('target_id').reset_index(drop=True);new=read(out/'external_replication.tsv').sort_values('target_id').reset_index(drop=True);pd.testing.assert_frame_equal(old,new,check_dtype=False,rtol=1e-12,atol=1e-12)
 for cohort in ['original','external']:shutil.copyfile(O/'results'/(cohort+'_matched.tsv'),ROOT/'results/tables'/(cohort+'_protocol_A_matched.tsv'))
 write_json(audit,ROOT/'reports/EXTENDED_EXPRESSION_AUDIT.json');print('EXTENDED_COMMUNICATION_COMPLETE_ORIGINAL_REPLICATION_IDENTICAL',flush=True)
if __name__=='__main__':run()
