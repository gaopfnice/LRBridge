"""Cross-check existing D1 ranking against model-wise prediction/exposure manifests.
No model fit. Model exposure lists must be exported from actual training, graph,
and validation artifacts; flags in this script alone cannot establish provenance.
"""
import argparse
from pathlib import Path
import pandas as pd
from crc_core import tsv, boolean, numeric, require, atomic, dump, sha

def main():
    p=argparse.ArgumentParser(); p.add_argument('--audit-dir',required=True); p.add_argument('--ranking',required=True); p.add_argument('--out',required=True); a=p.parse_args(); d=Path(a.audit_dir)
    m=tsv(d/'models.tsv',['model_id','dataset','feature','model','exposure_manifest_complete','source_path']); require(len(m)==10 and m.model_id.is_unique,'Expected ten distinct D1 OOB models'); require(m.dataset.eq('D1').all()&m.feature.eq('ESM3').all()&m.model.eq('full_CRLM-LR').all(),'Wrong model provenance'); require(boolean(m.exposure_manifest_complete).all(),'Incomplete model exposure provenance')
    x=tsv(d/'exposures.tsv',['model_id','physical_pair_id','role']); y=tsv(d/'oob_scores.tsv',['model_id','physical_pair_id','ligand','receptor','score','eligible_record']); require(x.model_id.isin(m.model_id).all() and y.model_id.isin(m.model_id).all(),'Unknown model ID'); require(set(x.model_id)==set(m.model_id),'Every model must have exposure records'); require((x.physical_pair_id!='').all() and (x.role!='').all(),'Exposure provenance incomplete'); require(not y.duplicated(['model_id','physical_pair_id','ligand','receptor']).any(),'Duplicate model-wise prediction'); numeric(y.score)
    key=['model_id','physical_pair_id']; z=y.merge(x[key].drop_duplicates().assign(exposed=True),on=key,how='left',validate='many_to_one'); z['eligible_verified']=boolean(z.eligible_record)&z.exposed.isna(); counts=z[z.eligible_verified].groupby(['physical_pair_id','ligand','receptor']).model_id.nunique().rename('verified_oob_n').reset_index()
    r=tsv(a.ranking,['physical_pair_id','ligand','receptor','score','oob_n','eligible']); require(not r.duplicated(['physical_pair_id','ligand','receptor']).any(),'Ranking duplicates'); r=r.merge(counts,on=['physical_pair_id','ligand','receptor'],how='left',validate='one_to_one'); r.verified_oob_n=r.verified_oob_n.fillna(0).astype(int); claim=boolean(r.eligible); require((numeric(r.loc[claim,'oob_n'])==r.loc[claim,'verified_oob_n']).all(),'Claimed eligible ranking has inconsistent OOB counts: inspect original aggregation before export'); require((r.loc[claim,'verified_oob_n']>0).all(),'Eligible ranking contains zero OOB models'); r['oob_n']=r.verified_oob_n; r['eligible']=claim&(r.verified_oob_n>0)
    # Preserve original score; separate score-aggregation audit must verify original definition.
    out=Path(a.out); require(not out.exists(),'Output exists'); out.mkdir(parents=True); atomic(r.drop(columns='verified_oob_n'),out/'candidates.tsv'); atomic(z,out/'oob_membership_audit.tsv'); dump({'models':len(m),'verified_eligible_rows':int(r.eligible.sum()),'excluded_exposures':int(z.exposed.notna().sum()),'input_hashes':{str(p):sha(p) for p in [d/'models.tsv',d/'exposures.tsv',d/'oob_scores.tsv',Path(a.ranking)]},'limitation':'Original score aggregation and sequence-hash construction require independent server audit.'},out/'oob_audit.json')
if __name__=='__main__': main()
