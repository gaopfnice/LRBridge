"""Complete Consensus coverage, independent high-rank overlap, and conservative coverage bounds."""
from pathlib import Path
import itertools
import pandas as pd,numpy as np
from scipy.stats import spearmanr
from part1 import save,KEY,PAIR,EVAL
P=Path(__file__).resolve().parent;O=Path((P/'current_run.txt').read_text().strip());D=O/'case_comparison';n=pd.read_csv(D/'network_strength.tsv',sep='\t');r=pd.read_csv(D/'tumor_ranks.tsv',sep='\t');eff=pd.read_csv(D/'effective_lr.tsv',sep='\t');delta=[];high=[];bounds=[]
for patient,g in n.groupby('patient'):
    methods=sorted(set(g.method)-{'CRLM_Known','CRLM_Expanded','CRLM_Context','CRLM_ContextExpanded','CRLM_Predicted'})
    for method in methods:
        for scope in ['network','incoming','outgoing']:
            t=g[g.sender.ne(g.receiver)]
            if scope=='incoming':t=t[t.receiver.eq('Tumor')]
            elif scope=='outgoing':t=t[t.sender.eq('Tumor')]
            for metric in ['mean','total','n_edges']:
                z=t.copy();z.loc[z.n_edges.eq(0)|~z.cell_types_available,metric]=np.nan
                z=z[z.method.isin(['CRLM_Known','CRLM_Expanded',method])].pivot(index=['sender','receiver'],columns='method',values=metric).dropna()
                def rho(a,b):return spearmanr(a,b).statistic if len(a)>=3 and a.nunique()>1 and b.nunique()>1 else np.nan
                if all(v in z for v in ['CRLM_Known','CRLM_Expanded',method]):rk=rho(z.CRLM_Known,z[method]);re=rho(z.CRLM_Expanded,z[method])
                else:rk=re=np.nan
                delta.append(dict(patient=patient,other=method,scope=scope,metric=metric,n_common=len(z),rho_known=rk,rho_expanded=re,delta_rho=re-rk,universe='identical finite cell directions for Known,Expanded,reference'))
for patient,x in eff.groupby('patient'):
    d={}
    for method,z in x[x.comparable].groupby('method'):
        z=z.copy();z['ligand']=z.ligand_canonical;z['receptor']=z.receptor_canonical;d[method]=z.groupby(KEY,as_index=False).score.max()
    for (a,A),(b,B) in itertools.combinations(d.items(),2):
        scopes=[('all_directions','ALL','ALL',A,B)]
        available=n[(n.patient==patient)&n.cell_types_available][['sender','receiver']].drop_duplicates()
        for s,t in available.itertuples(index=False,name=None):scopes.append(('cell_direction',s,t,A[(A.sender==s)&(A.receiver==t)],B[(B.sender==s)&(B.receiver==t)]))
        for scope,s,t,aa,bb in scopes:
            for k in [20,50]:
                def tops(z):
                    if len(z)<k:return None
                    cutoff=z.score.nlargest(k).iloc[-1];return set(z.loc[z.score.ge(cutoff),KEY].itertuples(index=False,name=None))
                a1,b1=tops(aa),tops(bb);ok=a1 is not None and b1 is not None
                high.append(dict(patient=patient,a=a,b=b,scope=scope,sender=s,receiver=t,k=k,n_a=len(aa),n_b=len(bb),actual_top_a=len(a1) if a1 is not None else np.nan,actual_top_b=len(b1) if b1 is not None else np.nan,intersection=len(a1&b1) if ok else np.nan,jaccard=len(a1&b1)/len(a1|b1) if ok else np.nan,definition='top sets selected independently from each full mapped method output; boundary ties retained'))
        for scope,keys in [('all_LR',PAIR),('all_directions',KEY)]:
            inter=len(set(A[keys].itertuples(index=False,name=None))&set(B[keys].itertuples(index=False,name=None)));rawa=x[x.method==a][keys].drop_duplicates().shape[0];rawb=x[x.method==b][keys].drop_duplicates().shape[0]
            bounds.append(dict(patient=patient,a=a,b=b,scope=scope,verified_intersection=inter,raw_positive_a=rawa,raw_positive_b=rawb,jaccard_lower_bound=inter/(rawa+rawb-inter) if rawa+rawb>inter else np.nan,coverage_a_lower_bound=inter/rawa if rawa else np.nan,coverage_b_lower_bound=inter/rawb if rawb else np.nan))
save(pd.DataFrame(delta),D/'expanded_vs_known_same_universe.tsv');save(pd.DataFrame(high),D/'high_rank_overlap.tsv');save(pd.DataFrame(bounds),D/'overlap_lower_bounds.tsv')
agg=pd.DataFrame(delta);agg=agg[agg.patient.isin(EVAL)].groupby(['other','scope','metric'],as_index=False).agg(n_patients=('delta_rho','count'),median_delta_rho=('delta_rho','median'),min_delta_rho=('delta_rho','min'),max_delta_rho=('delta_rho','max'));save(agg,D/'expanded_vs_known_eval_summary.tsv')
print('Additional metrics',len(delta),len(high),len(bounds),flush=True)
