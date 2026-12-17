"""Case overlap only from positive, finite, eligible actually scored LR rows.\nNo decomposition of complexes. Unresolved native identifiers are explicitly counted.\n"""
import argparse,itertools,json
from pathlib import Path
import pandas as pd
import numpy as np
from part1 import PATIENTS,EVAL,KEY,PAIR,compare,edge_summary,tumor_ranks,save,cfg_load


def canon_rows(x,genes,method,mapping):
    """Exact HGNC gene or audited method-specific alias/complex; no guessed split."""
    x=x.copy(); x['score']=pd.to_numeric(x.score,errors='raise')
    if not np.isfinite(x.score).all() or (x.score<0).any(): raise ValueError('invalid score')
    x=x[x.score>0].copy()
    for side in PAIR:
        def resolve(v):
            v=str(v); key=(method,side,v)
            if key in mapping:
                candidate=mapping[key];return candidate if all(g in genes for g in candidate.split('&')) else None
            if method=='Native_icellnet' and '&' in v and all(g in genes for g in v.split('&')):return '&'.join(sorted(set(v.split('&'))))
            return v if v in genes else None
        x[side+'_canonical']=x[side].map(resolve)
    x['comparable']=x[['ligand_canonical','receptor_canonical']].notna().all(axis=1)
    return x


def overlap_rows(a,b):
    return dict(n_a=len(a),n_b=len(b),intersection=len(a&b),union=len(a|b),jaccard=len(a&b)/len(a|b) if a|b else np.nan,coverage_a=len(a&b)/len(a) if a else np.nan,coverage_b=len(a&b)/len(b) if b else np.nan)


def load_methods(out,p):
    u=pd.read_csv(out/'uniform_scores.tsv',sep='\t');u=u[u.patient==p]
    d={}
    for rn in ['Expanded','Known','Context','ContextExpanded','Predicted']:
        d['CRLM_'+rn]=u[u.resource==rn][KEY+['expression_product']].rename(columns={'expression_product':'score'})
    for f in sorted((out/'liana'/'own').glob(f'*_{p}.tsv')):
        d['LIANA_'+f.stem.removesuffix('_'+p)]=pd.read_csv(f,sep='\t')[KEY+['score']]
    for f in sorted((out/'native').glob(f'*_{p}.tsv')):
        d['Native_'+f.stem.removesuffix('_'+p)]=pd.read_csv(f,sep='\t')[KEY+['score']]
    return d


def main(base,out):
    cfg=cfg_load(base); stats=pd.read_csv(out/'celltype_expression.tsv',sep='\t'); m={}
    f=out/'entity_mapping.tsv'
    if f.exists():
        z=pd.read_csv(f,sep='\t',dtype=str,keep_default_na=False)
        assert {'method','side','raw_id','canonical','source','reviewed'}<=set(z)
        assert z.reviewed.eq('TRUE').all() and z.source.ne('').all() and z.canonical.ne('').all() and not z.duplicated(['method','side','raw_id']).any()
        m={(r.method,r.side,r.raw_id):r.canonical for r in z.itertuples()}
    overlaps=[]; edges=[]; ranks=[]; cor=[]; coverage=[]; effective=[]; common_scores=[]
    for p in PATIENTS:
        st=stats[(stats.patient==p)&(stats.n_cells>=cfg['min_cells'])]; allowed=set(st.cell_type); genes=set(st.gene)
        d=load_methods(out,p); valid={}; matrices={}
        for name,x in d.items():
            assert not x.duplicated(KEY).any(),name
            assert (set(x.sender)|set(x.receiver))<=allowed, name
            z=canon_rows(x,genes,name,m); effective.append(z.assign(patient=p,method=name)); v=z[z.comparable].copy(); v['ligand']=v.ligand_canonical;v['receptor']=v.receptor_canonical
            valid[name]=v.groupby(KEY,as_index=False).score.max(); coverage.append(dict(patient=p,method=name,n_scored=len(x),n_positive=len(z),n_mapped=len(v),n_canonical=len(valid[name]),n_unresolved=len(z)-len(v)))
            # Full native matrix retains unresolved complexes; scores are method-specific.
            e=edge_summary(z[KEY+['score']],cfg['cell_types'],allowed); e['relative_total']=e.total/e.total.sum() if e.total.sum()>0 else np.nan
            matrices[name]=e;edges.append(e.assign(patient=p,method=name));ranks.append(tumor_ranks(e).assign(patient=p,method=name))
        direction_sets={name:{(s,r):set(g[PAIR].itertuples(index=False,name=None)) for (s,r),g in z.groupby(['sender','receiver'])} for name,z in valid.items()}
        for (a,A),(b,B) in itertools.combinations(valid.items(),2):
            for scope in ['all_LR','all_directions']:
                keys=PAIR if scope=='all_LR' else KEY
                overlaps.append(dict(patient=p,a=a,b=b,scope=scope,sender='',receiver='',**overlap_rows(set(A[keys].itertuples(index=False,name=None)),set(B[keys].itertuples(index=False,name=None)))))
            for s,r in itertools.product(sorted(allowed),repeat=2):
                aa=direction_sets[a].get((s,r),set());bb=direction_sets[b].get((s,r),set());overlaps.append(dict(patient=p,a=a,b=b,scope='cell_direction',sender=s,receiver=r,**overlap_rows(aa,bb)))
            ea,eb=matrices[a],matrices[b]
            scopes=[('network',ea[ea.sender.ne(ea.receiver)],eb[eb.sender.ne(eb.receiver)],['sender','receiver'])]
            for direction in ['incoming','outgoing']:
                scopes.append((direction,tumor_ranks(ea).query('direction==@direction'),tumor_ranks(eb).query('direction==@direction'),['partner']))
            for ct in sorted(allowed):
                for side,other in [('sender','receiver'),('receiver','sender')]:
                    scopes.append((side+':'+ct,ea[(ea[side]==ct)&(ea.sender!=ea.receiver)],eb[(eb[side]==ct)&(eb.sender!=eb.receiver)],[other]))
            for scope,aa,bb,keys in scopes:
                for metric in ['mean','total']:
                    cor.append(dict(patient=p,a=a,b=b,scope=scope,metric=metric,**compare(aa,bb,keys,metric)))
            j=A.merge(B,on=KEY,suffixes=('_a','_b'),validate='one_to_one')
            # Only exact shared LR/directions, ranked scores not absolute units.
            if len(j):
                common_scores.append(dict(patient=p,a=a,b=b,**compare(j[KEY+['score_a']].rename(columns={'score_a':'score'}),j[KEY+['score_b']].rename(columns={'score_b':'score'}),KEY,'score',(20,50))))
        print('Compared',p,len(d),flush=True)
    folder=out/'case_comparison';folder.mkdir(exist_ok=True)
    for name,data in [('effective_lr',effective),('network_strength',edges),('tumor_ranks',ranks)]:save(pd.concat(data,ignore_index=True),folder/f'{name}.tsv')
    for name,data in [('lr_overlap',overlaps),('concordance',cor),('mapping_coverage',coverage),('common_lr_score_concordance',common_scores)]:save(pd.DataFrame(data),folder/f'{name}.tsv')
    q=pd.DataFrame(cor);save(q[q.patient.isin(EVAL)].groupby(['a','b','scope','metric'],as_index=False).agg(n_patients=('rho','count'),median_rho=('rho','median'),median_tau=('tau','median'),median_top3=('top3_jaccard','median'),median_top5=('top5_jaccard','median')),folder/'concordance_eval_summary.tsv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);a=p.parse_args();main(a.base,a.out)
