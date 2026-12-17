"""CRC part 1 only. Use the audited server crc_core.py; no spatial work or training."""
import argparse, json, sys, itertools
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import spearmanr, kendalltau
PATIENTS=['P1CRC','P2CRC','P3CRC','P4CRC','P5CRC']
EVAL=['P1CRC','P2CRC','P5CRC']; DISC=['P3CRC','P4CRC']
PAIR=['ligand','receptor']; KEY=['sender','receiver']+PAIR
MIN_CANDIDATE_SCORE=0.99  # Inclusive threshold on original OOB aggregate score; not calibrated probability.
METHODS={'natmi':'expr_prod','singlecellsignalr':'lrscore','cellphonedb':'lr_means','cellchat':'lr_probs'}
# Exact audited resource labels must be mapped in resources.json, not guessed.

def read(p): return pd.read_csv(p,sep='\t',keep_default_na=False)
def save(d,p):
    p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);tmp=p.with_name(p.name+'.tmp');d.to_csv(tmp,sep='\t',index=False,na_rep='NA');tmp.replace(p)
def core(base):
    sys.path.insert(0,str(base)); import crc_core as c;return c

def context_top(a,stats,cfg,min_score=MIN_CANDIDATE_SCORE):
    pool=a[a.eligible_main&~a.in_reference].copy()
    scores=pd.to_numeric(pool.score,errors='raise')
    if not (np.isfinite(scores).all() and scores.between(0,1).all()):
        raise ValueError('Original eligible OOB scores must be finite and in [0,1]; do not rescale or round')
    pool['score']=scores
    pool=pool.loc[pool.score.ge(min_score)].copy(); blocks=[]
    for s,r in cfg['spatial_directions']:
        q=pool[['physical_pair_id']+PAIR+['score','rank_D1_new']].copy()
        for p in DISC:
            for ct,gene in [(s,'ligand'),(r,'receptor')]:
                z=stats[(stats.patient==p)&(stats.cell_type==ct)&(stats.n_cells>=cfg['min_cells'])&(stats.det>=cfg['min_detection'])]
                q=q.merge(z[['gene']].rename(columns={'gene':gene}),on=gene,validate='many_to_one')
        q['sender']=s;q['receiver']=r;blocks.append(q)
    q=pd.concat(blocks,ignore_index=True).sort_values(['rank_D1_new','physical_pair_id','sender','receiver'],kind='stable')
    ids=q.physical_pair_id.drop_duplicates(); out=q.copy();out['context_rank']=out.physical_pair_id.map({v:i+1 for i,v in enumerate(ids)})
    return out

def sample(base,c,p):
    s=c.tsv(base/'inputs/samples.tsv'); assert s.accession.eq('GSE280318').all()
    s=s[(s.patient==p)&(s.condition=='tumor')&(s.modality=='Flex')]; assert len(s)==1
    return c.load_matrix(base/'inputs'/s.iloc[0].path)

def resources(out): return {p.stem:read(p)[PAIR] for p in sorted((out/'resources').glob('*.tsv'))}
def cfg_load(base):
    cfg=json.loads((base/'config/analysis.json').read_text()); assert (cfg['dataset'],cfg['feature'],cfg['model'],cfg['crc_accession'])==('D1','ESM3','full_CRLM-LR','GSE280318');assert cfg['min_cells']==20 and cfg['min_detection']==.1;return cfg

def overlap_table(sets,targets):
    rows=[]
    for a,A in sets.items():
        other=set().union(*(sets[b] for b in targets if b!=a))
        for b,B in sets.items():
            rows.append(dict(a=a,b=b,n_a=len(A),n_b=len(B),intersection=len(A&B),union=len(A|B),jaccard=len(A&B)/len(A|B) if A|B else np.nan,coverage_a=len(A&B)/len(A) if A else np.nan,external_union_overlap=len(A&other),external_union_fraction=len(A&other)/len(A) if A else np.nan))
    return pd.DataFrame(rows)

def prepare(base,out):
    c=core(base);cfg=cfg_load(base);root=base/'inputs';out.mkdir(parents=True,exist_ok=False)
    k=c.tsv(root/'known.tsv');ref=c.tsv(root/'references.tsv'); a=c.rank_candidates(c.tsv(root/'candidates.tsv'),k,ref,cfg)
    assert len(a)==629970 and a.eligible_main.sum()==403960 and len(k)==3390
    stats=[]; coverage=[]
    for p in PATIENTS:
        X,o,g=sample(base,c,p); stats.append(c.cell_stats(X,o,g,p,'tumor',{**cfg,'min_cells':1}));
        for ct,n in o.cell_type.value_counts().items():coverage.append(dict(patient=p,cell_type=ct,n_cells=int(n)))
        print('Prepared',p,len(o),flush=True);del X
    stats=pd.concat(stats,ignore_index=True); save(stats,out/'celltype_expression.tsv');save(pd.DataFrame(coverage),out/'cell_counts.tsv')
    top=context_top(a,stats,cfg)
    assert top.score.ge(MIN_CANDIDATE_SCORE).all()
    assert not top.duplicated(['physical_pair_id','sender','receiver']).any()
    save(top,out/'context_score_ge_099.tsv')
    assert a.loc[a.eligible_main,'score'].between(0,1).all()
    high_all=a[a.eligible_main & a.score.ge(MIN_CANDIDATE_SCORE)].copy()
    save(high_all,out/'global_high_score.tsv')
    rr={'Known':k[PAIR],'Context':top[PAIR],'ContextExpanded':pd.concat([k[PAIR],top[PAIR]]),'Predicted':high_all[PAIR],'Expanded':pd.concat([k[PAIR],high_all[PAIR]])}
    for name,z in ref.groupby('resource'):
        if not str(name).replace('_','').replace('-','').isalnum():raise ValueError('Unsafe resource label')
        rr['DB_'+name]=z[PAIR]
    assert len(rr)==12
    rr={n:z.drop_duplicates().sort_values(PAIR) for n,z in rr.items()}
    K=set(rr['Known'].itertuples(index=False,name=None)); C=set(rr['Context'].itertuples(index=False,name=None)); E=set(rr['Expanded'].itertuples(index=False,name=None))
    assert not K&C and E==K|set(high_all[PAIR].itertuples(index=False,name=None))
    pool=a[a.eligible_main & ~a.in_reference]
    high=pool.loc[pool.score.ge(MIN_CANDIDATE_SCORE)]
    c.dump({'selection':'inclusive_original_score_threshold','min_score':MIN_CANDIDATE_SCORE,'operator':'>=','calibration':'not established','max_candidates':None,'eligible_unannotated_rows':len(pool),'score_qualified_rows_before_expression':len(high),'score_qualified_physical_pairs_before_expression':int(high.physical_pair_id.nunique()),'context_physical_pairs':int(top.physical_pair_id.nunique()),'context_discovery_directions':len(top),'context_directed_gene_pairs':len(C),'known_directed_gene_pairs':len(K),'expanded_directed_gene_pairs':len(E),'context_expanded_directed_gene_pairs':len(K|C),'global_high_physical_pairs':int(high_all.physical_pair_id.nunique()),'score_min':float(top.score.min()) if len(top) else None,'score_max':float(top.score.max()) if len(top) else None,'score_equal_threshold_physical_pairs':int(top.loc[top.score.eq(MIN_CANDIDATE_SCORE),'physical_pair_id'].nunique()),'discovery':DISC,'evaluation':EVAL,'context_status':'OK' if len(top) else 'NO_ELIGIBLE_CANDIDATES'},out/'candidate_selection.json')
    for n,z in rr.items():save(z,out/'resources'/f'{n}.tsv')
    sets={n:set(z.itertuples(index=False,name=None)) for n,z in rr.items()}; external=[n for n in rr if n.startswith('DB_')]
    save(overlap_table({n:z for n,z in sets.items() if n not in ['Context','ContextExpanded']},external),out/'model_performance'/'database_overlap.tsv')
    save(high_all.assign(recovered_reference=high_all.in_reference),out/'model_performance'/'high_score_recovery.tsv')
    recovery=[]
    for name in external:
        B=sets[name]; P=sets['Predicted']; K=sets['Known']; E=sets['Expanded']; new=B-K
        recovery.append(dict(reference=name,reference_pairs=len(B),known_overlap=len(K&B),expanded_overlap=len(E&B),new_to_D1_recovered=len(P&new),new_to_D1_reference_count=len(new),new_reference_coverage=len(P&new)/len(new) if new else np.nan,predicted_overlap_fraction=len(P&B)/len(P) if P else np.nan))
    save(pd.DataFrame(recovery),out/'model_performance'/'reference_recovery_summary.tsv')
    for name in ['Known','Predicted','Expanded']:
        save(rr[name],out/'model_performance'/f'{name}.tsv')
    # Expression-filtered directional overlap: same cells and score, all 10x10 directions.
    stats=stats[stats.n_cells>=cfg['min_cells']]; frames=[]
    for name,z in rr.items():
        z=z.assign(physical_pair_id=z.ligand+'|'+z.receptor);x=c.sc_scores(stats,z,cfg);x['resource']=name;frames.append(x[['patient']+KEY+['resource','expression_product','specificity_product','detection_product']]);print('Resource',name,len(x),flush=True)
    x=pd.concat(frames,ignore_index=True);save(x,out/'uniform_scores.tsv');r=[]
    for p in PATIENTS:
        y=x[x.patient==p];ss={n:set(y[y.resource==n][KEY].itertuples(index=False,name=None)) for n in rr};r.append(overlap_table(ss,external).assign(patient=p,unit='directional_LR'))
        ss={n:set(y[y.resource==n][PAIR].itertuples(index=False,name=None)) for n in rr};r.append(overlap_table(ss,external).assign(patient=p,unit='expressed_LR'))
    save(pd.concat(r,ignore_index=True),out/'case_uniform_resource_overlap.tsv')
    files=[root/f for f in ['candidates.tsv','known.tsv','references.tsv','samples.tsv']]+[base/'crc_core.py',base/'config/analysis.json']; s=c.tsv(root/'samples.tsv');s=s[(s.modality=='Flex')&(s.condition=='tumor')]
    for row in s.itertuples():files.extend(root/row.path/f for f in ['counts.npz','genes.tsv','obs.tsv','provenance.json'])
    files+=list((out/'resources').glob('*.tsv'))+[out/'context_score_ge_099.tsv',out/'global_high_score.tsv',out/'candidate_selection.json',Path(__file__).resolve(),out/'uniform_scores.tsv',out/'celltype_expression.tsv',out/'cell_counts.tsv']
    c.dump({'inputs':{str(f):c.sha(f) for f in files},'config':cfg,'candidate_selection':{'min_score':MIN_CANDIDATE_SCORE,'operator':'>=','max_candidates':None},'discovery':DISC,'evaluation':EVAL},out/'frozen.json')

def liana_run(base,out,p,method,track):
    import liana as li,anndata as ad
    c=core(base);cfg=cfg_load(base); X,o,g=sample(base,c,p);Y,lib=c.normalize(X);del X
    counts=o.loc[lib>0,'cell_type'].value_counts();keep=o.cell_type.isin([ct for ct in cfg['cell_types'] if counts.get(ct,0)>=20]).to_numpy()&(lib>0)
    obs=o.loc[keep,['barcode','cell_type']].set_index('barcode').copy();obs['cell_type']=obs.cell_type.astype('category');A=ad.AnnData(Y[keep],obs=obs,var=pd.DataFrame(index=g));del Y
    rr=resources(out);mapping=json.loads((out/'method_resources.json').read_text());rn='Expanded' if track=='shared' else mapping[method]
    z=getattr(li.mt,method)(A,groupby='cell_type',resource=rr[rn],expr_prop=.1,min_cells=20,use_raw=False,n_perms=None,n_jobs=1,seed=2026,inplace=False,verbose=True)
    assert isinstance(z,pd.DataFrame); col=METHODS[method]; cols=['source','target','ligand_complex','receptor_complex',col];assert set(cols)<=set(z)
    x=z[cols].rename(columns=dict(source='sender',target='receiver',ligand_complex='ligand',receptor_complex='receptor',**{col:'score'}));x['score']=pd.to_numeric(x.score,errors='raise');assert not x.duplicated(KEY).any() and np.isfinite(x.score).all() and (x.score>=0).all();assert set(x[PAIR].itertuples(index=False,name=None))<=set(rr[rn][PAIR].itertuples(index=False,name=None))
    x['patient']=p;x['method']=method;x['track']=track;x['resource']=rn
    path=out/'liana'/track/f'{method}_{p}.tsv';save(x,path);c.dump({'version':li.__version__,'resource':rn,'resource_sha':c.sha(out/'resources'/f'{rn}.tsv'),'n_perms':None,'n_rows':len(x),'score':col},path.with_suffix('.json'))

def edge_summary(x,cts,allowed):
    # x contains only scored rows. Missing cell types and empty LR sets remain NA.
    assert not x.duplicated(KEY).any();z=x.groupby(['sender','receiver']).score.agg(n_edges='size',mean='mean',total='sum').reset_index()
    grid=pd.DataFrame(itertools.product(cts,repeat=2),columns=['sender','receiver']);z=grid.merge(z,how='left',on=['sender','receiver']);z['cell_types_available']=z.sender.isin(allowed)&z.receiver.isin(allowed);z['n_edges']=z.n_edges.fillna(0).astype(int);z.loc[~z.cell_types_available,['mean','total']]=np.nan
    return z

def tumor_ranks(z):
    z=z[(z.sender=='Tumor')^(z.receiver=='Tumor')].copy();z['direction']=np.where(z.sender=='Tumor','outgoing','incoming');z['partner']=np.where(z.sender=='Tumor',z.receiver,z.sender)
    for m in ['mean','total','n_edges']:
        v=z[m].where(z.cell_types_available & z.n_edges.gt(0));z['rank_'+m]=v.groupby(z.direction).rank(ascending=False,method='average')
    return z

def compare(a,b,keys,metric='mean',ks=(3,5)):
    x=a[keys+[metric]].merge(b[keys+[metric]],on=keys,suffixes=('_a','_b'),validate='one_to_one');x=x.dropna(subset=[metric+'_a',metric+'_b']);n=len(x);u=x[metric+'_a'];v=x[metric+'_b']; valid=n>=3 and u.nunique()>1 and v.nunique()>1
    r=dict(n_common=n,n_a=int(a[metric].notna().sum()),n_b=int(b[metric].notna().sum()),rho=float(spearmanr(u,v).statistic) if valid else np.nan,tau=float(kendalltau(u,v).statistic) if valid else np.nan)
    for k in ks:
        # Include all ties at the boundary; report realized set sizes and Jaccard.
        if n<k:r.update({f'top{k}_a':np.nan,f'top{k}_b':np.nan,f'top{k}_intersection':np.nan,f'top{k}_jaccard':np.nan});continue
        A=set(x.loc[u>=u.nlargest(k).iloc[-1],keys].itertuples(index=False,name=None));B=set(x.loc[v>=v.nlargest(k).iloc[-1],keys].itertuples(index=False,name=None));r.update({f'top{k}_a':len(A),f'top{k}_b':len(B),f'top{k}_intersection':len(A&B),f'top{k}_jaccard':len(A&B)/len(A|B)})
    return r

def summarize(base,out):
    c=core(base);cfg=cfg_load(base);f=json.loads((out/'frozen.json').read_text());assert all(c.sha(Path(p))==h for p,h in f['inputs'].items()),'Frozen input changed'
    x=pd.read_csv(out/'uniform_scores.tsv',sep='\t');rr=resources(out); stats=pd.read_csv(out/'celltype_expression.tsv',sep='\t'); edges=[]; ranks=[]; comp=[]; lrcomp=[]; missing=[]; shared_comp=[]; incremental=[]
    for p in PATIENTS:
        allowed=set(stats[(stats.patient==p)&(stats.n_cells>=20)].cell_type); y=x[x.patient==p];sets={}
        # Include zero-coverage resources as empty scored tables, never fabricated zeros.
        for rn in rr:
            z=y[y.resource==rn].copy(); metrics=['expression_product','specificity_product','detection_product']; qrank=z[metrics].rank(pct=True,method='average'); z['rank_mean_quality_global']=qrank.mean(axis=1);z['rank_geometric_quality_global']=np.exp(np.log(qrank).mean(axis=1));z['rank_three_point_quality_global']=(qrank.min(axis=1)+4*qrank.median(axis=1)+qrank.max(axis=1))/6
            for m in metrics+['rank_mean_quality_global','rank_geometric_quality_global','rank_three_point_quality_global']:
                sets['uniform:'+rn+':'+m]=z[KEY+[m]].rename(columns={m:'score'})
        # Network reliability: separately compare own resource and shared resource.
        for track in ['own','shared']:
            for method in METHODS:
                path=out/'liana'/track/f'{method}_{p}.tsv'
                if not path.exists():missing.append(dict(patient=p,track=track,method=method));continue
                t=pd.read_csv(path,sep='\t');sets[track+':'+method]=t[KEY+['score']]
        for path in sorted((out/'native').glob(f'*_{p}.tsv')):
            t=pd.read_csv(path,sep='\t');sets['native:'+path.name.removesuffix('_'+p+'.tsv')]=t[KEY+['score']]
        # Same exact L-R direction universe for fixed-resource score comparison.
        baseline='uniform:Expanded:expression_product'
        for other in [v for v in sets if v.startswith('shared:')]:
            u=sets[baseline];v=sets[other];joined=u.merge(v,on=KEY,suffixes=('_a','_b'),validate='one_to_one');
            ea=edge_summary(joined[KEY+['score_a']].rename(columns={'score_a':'score'}),cfg['cell_types'],allowed);eb=edge_summary(joined[KEY+['score_b']].rename(columns={'score_b':'score'}),cfg['cell_types'],allowed)
            for scope in ['incoming','outgoing','network']:
                if scope=='network':aa=ea[ea.sender.ne(ea.receiver)];bb=eb[eb.sender.ne(eb.receiver)];keys=['sender','receiver']
                else:aa=tumor_ranks(ea).query('direction==@scope');bb=tumor_ranks(eb).query('direction==@scope');keys=['partner']
                shared_comp.append(dict(patient=p,baseline=baseline,other=other,scope=scope,n_common_lr_directions=len(joined),n_a_lr_directions=len(u),n_b_lr_directions=len(v),**compare(aa,bb,keys,'mean')))
        summaries={n:edge_summary(z,cfg['cell_types'],allowed) for n,z in sets.items()}
        for n,z in summaries.items():edges.append(z.assign(patient=p,method=n));ranks.append(tumor_ranks(z).assign(patient=p,method=n))
        # Does adding predicted pairs change agreement? Same partners for all three networks.
        kn=tumor_ranks(summaries['uniform:Known:expression_product']);ex=tumor_ranks(summaries['uniform:Expanded:expression_product'])
        for name in summaries:
            if not name.startswith(('own:','native:')):continue
            ref=tumor_ranks(summaries[name])
            for direction in ['incoming','outgoing']:
                t=kn[kn.direction==direction][['partner','mean']].rename(columns={'mean':'known'}).merge(ex[ex.direction==direction][['partner','mean']].rename(columns={'mean':'expanded'}),on='partner').merge(ref[ref.direction==direction][['partner','mean']].rename(columns={'mean':'reference'}),on='partner').dropna()
                def rho(a,b):return float(spearmanr(a,b).statistic) if len(a)>=3 and a.nunique()>1 and b.nunique()>1 else np.nan
                rk=rho(t.known,t.reference);re=rho(t.expanded,t.reference);incremental.append(dict(patient=p,other=name,direction=direction,n_common=len(t),rho_known=rk,rho_expanded=re,delta_rho=re-rk))

        for baseline in ['uniform:Known:expression_product','uniform:Expanded:expression_product','uniform:Context:expression_product']:
            for other in summaries:
                if other==baseline:continue
                a,b=summaries[baseline],summaries[other]
                for m in ['mean','total','n_edges']:
                    for scope in ['incoming','outgoing','network']:
                        if scope=='network':aa=a[a.sender.ne(a.receiver)];bb=b[b.sender.ne(b.receiver)];keys=['sender','receiver']
                        else:aa=tumor_ranks(a).query('direction==@scope');bb=tumor_ranks(b).query('direction==@scope');keys=['partner']
                        aa=aa.copy();bb=bb.copy();aa.loc[~aa.cell_types_available|aa.n_edges.eq(0),m]=np.nan;bb.loc[~bb.cell_types_available|bb.n_edges.eq(0),m]=np.nan
                        comp.append(dict(patient=p,baseline=baseline,other=other,scope=scope,metric=m,**compare(aa,bb,keys,m)))
                # Native tools may retain complex identifiers; do not compare these to monomer keys.
                if other.startswith('native:'):continue
                # L-R directional overlap vs independent tool output, and same-universe LR scores.
                A=set(sets[baseline][KEY].itertuples(index=False,name=None));B=set(sets[other][KEY].itertuples(index=False,name=None));lrcomp.append(dict(patient=p,baseline=baseline,other=other,n_a=len(A),n_b=len(B),intersection=len(A&B),jaccard=len(A&B)/len(A|B) if A|B else np.nan,**{k:v for k,v in compare(sets[baseline],sets[other],KEY,'score',(20,50)).items() if k not in ['n_a','n_b']}))
    e=pd.concat(edges,ignore_index=True);r=pd.concat(ranks,ignore_index=True);q=pd.DataFrame(comp);save(e,out/'network_strength.tsv');save(r,out/'tumor_rank_by_patient.tsv');save(q,out/'concordance_by_patient.tsv');save(pd.DataFrame(lrcomp),out/'lr_concordance.tsv');save(pd.DataFrame(missing,columns=['patient','track','method']),out/'missing_methods.tsv')
    save(pd.DataFrame(shared_comp),out/'shared_common_universe_concordance.tsv');save(pd.DataFrame(incremental),out/'expanded_vs_known_agreement.tsv')
    # Primary evaluation donors, plus all five as secondary description, never cell-weighted.
    agg=[];rankagg=[]
    for label,ps in [('evaluation',EVAL),('all_descriptive',PATIENTS)]:
        t=q[q.patient.isin(ps)];cols=['baseline','other','scope','metric'];agg.append(t.groupby(cols).agg(n_patients=('rho','count'),median_rho=('rho','median'),median_tau=('tau','median'),median_top3_jaccard=('top3_jaccard','median'),median_top5_jaccard=('top5_jaccard','median')).reset_index().assign(cohort=label))
        t=r[r.patient.isin(ps)];rankagg.append(t.groupby(['method','direction','partner']).agg(n_patients=('rank_mean','count'),mean_rank=('rank_mean','mean'),median_rank=('rank_mean','median'),median_mean_strength=('mean','median'),median_sum_strength=('total','median')).reset_index().assign(cohort=label))
    save(pd.concat(agg),out/'concordance_summary.tsv');save(pd.concat(rankagg),out/'tumor_rank_summary.tsv')

if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--base',type=Path,required=True);a.add_argument('--out',type=Path,required=True);a.add_argument('--stage',choices=['prepare','liana','summarize'],required=True);a.add_argument('--patient',choices=PATIENTS);a.add_argument('--method',choices=METHODS);a.add_argument('--track',choices=['own','shared']);v=a.parse_args()
    if v.stage=='prepare':prepare(v.base,v.out)
    elif v.stage=='liana':liana_run(v.base,v.out,v.patient,v.method,v.track)
    else:summarize(v.base,v.out)
