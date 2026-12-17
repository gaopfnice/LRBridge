"""Training-free CRC case analysis. Explicit contracts; no guessing identifiers.
Scores are descriptive, not binding probabilities or evidence of causal signaling.
"""
import argparse, hashlib, json, os, time
from pathlib import Path
import numpy as np
import pandas as pd
from scipy import sparse, ndimage, signal
from scipy.stats import rankdata
from sklearn.metrics import roc_auc_score, average_precision_score


def require(ok, msg):
    if not ok: raise ValueError(msg)


def tsv(path, cols=()):
    a = pd.read_csv(path, sep='\t', dtype=str, keep_default_na=False)
    require(set(cols) <= set(a), f'{path}: missing {set(cols)-set(a)}')
    return a


def boolean(s):
    z = s.astype(str).str.lower()
    require(z.isin(['true','false','1','0']).all(), f'Invalid boolean: {s.name}')
    return z.isin(['true','1'])


def numeric(s):
    z = pd.to_numeric(s, errors='raise')
    require(np.isfinite(z).all(), f'Nonfinite: {s.name}')
    return z


def atomic(df, path):
    p = Path(path); p.parent.mkdir(parents=True, exist_ok=True)
    q = p.with_name(p.name+'.tmp'); df.to_csv(q, sep='\t', index=False, na_rep='NA'); os.replace(q,p)


def dump(obj, path):
    p=Path(path); p.parent.mkdir(parents=True,exist_ok=True); q=p.with_suffix('.tmp')
    q.write_text(json.dumps(obj,indent=2,ensure_ascii=False,allow_nan=False)); os.replace(q,p)


def sha(path):
    h=hashlib.sha256()
    with open(path,'rb') as f:
        for b in iter(lambda:f.read(2**20),b''): h.update(b)
    return h.hexdigest()


def check_time(t,cfg):
    if time.monotonic()-t > cfg['max_stage_seconds']:
        raise TimeoutError('Stage time budget exceeded; do not relax frozen rules. Inspect log and completed sections.')


def pairset(df):
    return set(zip(df.ligand, df.receptor))


def rank_candidates(c, known, refs, cfg):
    fields=['dataset','feature','model','ligand','receptor','physical_pair_id','score','oob_n','eligible','extracellular_ok','ligand_class','receptor_class','receptor_degree','evidence_audit_id']
    require(set(fields)<=set(c),'Candidate schema incomplete')
    require((c.dataset==cfg['dataset']).all() and (c.feature==cfg['feature']).all() and (c.model==cfg['model']).all(),'Wrong model or dataset')
    require((c[['ligand','receptor','physical_pair_id','evidence_audit_id']]!='').all().all(),'Missing IDs or audit provenance')
    require(not c.duplicated(['ligand','receptor']).any(),'Ambiguous gene mapping: resolve before running')
    c=c.copy(); c['score']=numeric(c.score); c['oob_n']=numeric(c.oob_n); c['receptor_degree']=numeric(c.receptor_degree)
    require(((c.oob_n%1==0)&c.oob_n.between(0,10)&(c.receptor_degree>=0)).all(),'Invalid OOB count or degree')
    k=pairset(known); rev={(r,l) for l,r in k}; known_both=k|rev; old=set(known.physical_pair_id)
    c['in_D1']=c.physical_pair_id.isin(old)|pd.Series([(l,r) in known_both for l,r in zip(c.ligand,c.receptor)],index=c.index)
    ref=pairset(refs); ref_both=ref|{(r,l) for l,r in ref}
    c['in_reference']=pd.Series([(l,r) in ref_both for l,r in zip(c.ligand,c.receptor)],index=c.index)
    c['eligible_main']=boolean(c.eligible)&boolean(c.extracellular_ok)&(c.oob_n>=cfg['min_oob'])&~c.in_D1
    # Audit independent assays on the entire eligible ranking, before any assay label is used.
    if 'original_rank' in c:
        c['original_rank']=numeric(c.original_rank)
        require(c.original_rank.is_unique and (c.original_rank>0).all(),'Invalid source ranking order')
        c=c.sort_values(['score','original_rank'],ascending=[False,True],kind='stable').reset_index(drop=True)
    else:
        c=c.sort_values(['score','physical_pair_id','ligand','receptor'],ascending=[False,True,True,True]).reset_index(drop=True)
    c['rank_D1_new']=np.nan; idx=c.index[c.eligible_main]; c.loc[idx,'rank_D1_new']=np.arange(1,len(idx)+1)
    # One direction per physical pair for the unannotated primary set; ambiguity must be resolved upstream.
    un=c[c.eligible_main & ~c.in_reference].copy()
    require(not un.physical_pair_id.duplicated().any(),'Multiple directions for one unannotated physical pair; audit direction, do not silently choose')
    c['rank_unannotated']=np.nan; c.loc[un.index,'rank_unannotated']=np.arange(1,len(un)+1)
    return c


def overlap(sets):
    rows=[]
    for a,A in sets.items():
        others=set().union(*(B for b,B in sets.items() if b!=a))
        for b,B in sets.items():
            rows.append(dict(resource_a=a,resource_b=b,n_a=len(A),n_b=len(B),intersection=len(A&B),union=len(A|B),jaccard=len(A&B)/len(A|B) if A|B else np.nan,overlap_with_union_of_others=len(A&others),fraction_supported_elsewhere=len(A&others)/len(A) if A else np.nan))
    return pd.DataFrame(rows)


def assay_eval(c, assay):
    # Physical identity only. Independent/exposure audit must be produced by the server adapter.
    require(set(assay.label)<= {'detected','not_detected','untested'},'Unknown assay label')
    require((assay[['assay','physical_pair_id','evidence_id']]!='').all().all(),'Assay provenance missing')
    q=c[c.eligible_main].sort_values(['score','physical_pair_id'],ascending=[False,True]).drop_duplicates('physical_pair_id')
    a=assay[boolean(assay.independent)&assay.label.ne('untested')].copy()
    a=a.groupby(['assay','physical_pair_id'],as_index=False).agg(label=('label',lambda x: x.iloc[0] if x.nunique()==1 else 'mixed'),observations=('label','size'),evidence_ids=('evidence_id',lambda x:';'.join(sorted(set(x)))))
    joined=a.merge(q[['physical_pair_id','ligand','receptor','score','rank_D1_new','in_reference','oob_n']],on='physical_pair_id',how='left',validate='many_to_one')
    metrics=[]; top=[]; sensitivity=[]; ranks=[]
    for name,g in joined.groupby('assay'):
        x=g[g.score.notna()&g.label.ne('mixed')].sort_values(['score','physical_pair_id'],ascending=[False,True]).copy()
        x['assay_rank']=np.arange(1,len(x)+1); ranks.append(x)
        y=x.label.eq('detected').to_numpy(); s=x.score.to_numpy(); p=int(y.sum()); n=len(y)-p
        m=dict(assay=name,eligible_assayed=len(x),positive=p,not_detected=n,mixed=int(g.label.eq('mixed').sum()),unmapped_or_ineligible=int(g.score.isna().sum()),prevalence=p/len(x) if len(x) else np.nan,auroc=np.nan,average_precision=np.nan)
        if p and n:
            m.update(auroc=roc_auc_score(y,s),average_precision=average_precision_score(y,s),leave_positive_out_status='DONE' if p<=20 else 'SKIPPED_MANY_POSITIVES')
            for j in (np.flatnonzero(y) if p<=20 else []):
                keep=np.arange(len(y))!=j
                sensitivity.append(dict(assay=name,omitted=x.iloc[j].physical_pair_id,auroc=roc_auc_score(y[keep],s[keep]) if p>1 else np.nan,average_precision=average_precision_score(y[keep],s[keep]) if p>1 else np.nan))
            for k in [10,20,50,100,200,500]:
                kk=min(k,len(y)); hits=int(y[:kk].sum())
                top.append(dict(assay=name,k=k,k_effective=kk,hits=hits,precision=hits/kk,recall=hits/p,enrichment=(hits/kk)/(p/len(y)),ties_at_boundary=int((s==s[kk-1]).sum())))
        metrics.append(m)
    return joined,pd.DataFrame(metrics),pd.DataFrame(top),pd.DataFrame(sensitivity),pd.concat(ranks,ignore_index=True) if ranks else pd.DataFrame()


def load_matrix(folder):
    p=Path(folder); obs=tsv(p/'obs.tsv',['barcode','cell_type']); genes=tsv(p/'genes.tsv',['gene']).gene.tolist(); X=sparse.load_npz(p/'counts.npz').tocsr()
    require(X.shape==(len(obs),len(genes)),'Matrix and metadata mismatch')
    require(obs.barcode.is_unique and len(set(genes))==len(genes),'Duplicate barcode or gene')
    require(np.isfinite(X.data).all() and (X.data>=0).all() and np.allclose(X.data,np.rint(X.data),rtol=0,atol=1e-6),'Expected raw nonnegative integer counts')
    X.eliminate_zeros(); return X,obs,genes


def normalize(X):
    # Size factor uses ALL input genes, not only candidate genes.
    lib=np.asarray(X.sum(1)).ravel(); f=np.divide(1e4,lib,out=np.zeros(len(lib),float),where=lib>0)
    Y=X.astype(np.float64).multiply(f[:,None]).tocsr(); Y.data=np.log1p(Y.data); return Y,lib


def cell_stats(X,obs,genes,patient,condition,cfg):
    Y,lib=normalize(X); rows=[]
    for ct in cfg['cell_types']:
        idx=np.flatnonzero((obs.cell_type.to_numpy()==ct)&(lib>0)); n=len(idx)
        if n<cfg['min_cells']: continue
        z=Y[idx]; raw=X[idx]
        mean=np.asarray(z.mean(0)).ravel(); det=np.asarray(raw.getnnz(0)).ravel()/n
        rows.append(pd.DataFrame(dict(patient=patient,condition=condition,cell_type=ct,gene=genes,n_cells=n,mean=mean,det=det)))
    require(rows,'No eligible annotated cell types'); return pd.concat(rows,ignore_index=True)


def sc_scores(stats,pairs,cfg):
    rows=[]
    for (patient,condition),g in stats.groupby(['patient','condition']):
        if condition!='tumor': continue
        # Gene specificity across available cell types, not across all patients.
        g=g.copy(); g['specificity']=g['mean']/g.groupby('gene')['mean'].transform('sum').replace(0,np.nan)
        for s in cfg['cell_types']:
            l=g[g.cell_type.eq(s)][['gene','mean','det','specificity']].rename(columns={'gene':'ligand','mean':'lm','det':'ld','specificity':'ls'})
            p=pairs.merge(l,on='ligand',validate='many_to_one')
            for r in cfg['cell_types']:
                rr=g[g.cell_type.eq(r)][['gene','mean','det','specificity']].rename(columns={'gene':'receptor','mean':'rm','det':'rd','specificity':'rs'})
                q=p.merge(rr,on='receptor',validate='many_to_one')
                q=q[(q.ld>=cfg['min_detection'])&(q.rd>=cfg['min_detection'])].copy()
                if q.empty: continue
                q['patient']=patient; q['sender']=s; q['receiver']=r
                q['expression_product']=q.lm*q.rm; q['specificity_product']=q.ls*q.rs; q['detection_product']=q.ld*q.rd
                rows.append(q)
    return pd.concat(rows,ignore_index=True) if rows else pd.DataFrame(columns=list(pairs)+['patient','sender','receiver','expression_product','specificity_product','detection_product'])


def match_controls(c,stats,cfg):
    # Same ligand, alternate receptor, same localization class; descriptive matched comparator, not a true negative.
    main=c[c.rank_unannotated.le(max(cfg['sensitivity_k']+[cfg['top_k']]))].copy()
    pool=c[c.eligible_main & ~c.in_reference & c.rank_unannotated.gt(max(cfg['sensitivity_k']+[cfg['top_k']]))].copy()
    st=stats[stats.condition.eq('tumor')].groupby('gene')[['mean','det']].mean()
    used=set(); out=[]
    for a in main.itertuples():
        d=dict(ligand=a.ligand,receptor=a.receptor,physical_pair_id=a.physical_pair_id,rank=a.rank_unannotated,control_receptor='',control_pair_id='',status='NO_COMMON_SUPPORT',log_mean_gap=np.nan,detection_gap=np.nan,log_degree_gap=np.nan)
        if a.receptor not in st.index or not a.receptor_class: out.append(d); continue
        p=pool[(pool.ligand==a.ligand)&(pool.receptor_class==a.receptor_class)&(pool.receptor!=a.receptor)&~pool.physical_pair_id.isin(used)].copy()
        p=p.join(st,on='receptor'); t=st.loc[a.receptor]; p=p[p['mean'].notna() & p.det.notna()]
        p['em']=abs(np.log1p(p['mean'])-np.log1p(t['mean'])); p['ed']=abs(p.det-t.det); p['eg']=abs(np.log1p(p.receptor_degree)-np.log1p(a.receptor_degree))
        p=p[(p.em<=cfg['log_expression_caliper'])&(p.ed<=cfg['detection_caliper'])&(p.eg<=cfg['log_degree_caliper'])].copy()
        if len(p):
            p['distance']=p.em/cfg['log_expression_caliper']+p.ed/cfg['detection_caliper']+p.eg/cfg['log_degree_caliper']; b=p.sort_values(['distance','physical_pair_id']).iloc[0]; used.add(b.physical_pair_id)
            d.update(control_receptor=b.receptor,control_pair_id=b.physical_pair_id,status='MATCHED',log_mean_gap=b.em,detection_gap=b.ed,log_degree_gap=b.eg)
        out.append(d)
    return pd.DataFrame(out,columns=['ligand','receptor','physical_pair_id','rank','control_receptor','control_pair_id','status','log_mean_gap','detection_gap','log_degree_gap'])


def disk_kernel(lo,hi,spacing):
    k=int(np.ceil(hi/spacing)); r,c=np.ogrid[-k:k+1,-k:k+1]; d=np.hypot(r,c)*spacing
    return ((d>lo)&(d<=hi)).astype(float)


def grid_setup(obs,cfg):
    r=numeric(obs.row).to_numpy(); c=numeric(obs.col).to_numpy()
    require(np.all(r==np.floor(r)) and np.all(c==np.floor(c)),'Expected integer 8um row/col')
    r=r.astype(int)-int(r.min()); c=c.astype(int)-int(c.min()); sh=(int(r.max())+1,int(c.max())+1)
    require(np.prod(sh)<=cfg['max_grid_pixels'],'Unexpected grid dimensions or memory budget')
    require(len(set(zip(r,c)))==len(r),'Duplicate spatial bins')
    tissue=np.zeros(sh,bool); tissue[r,c]=True
    comp,n=ndimage.label(tissue); edge=ndimage.distance_transform_edt(np.pad(tissue,1))[1:-1,1:-1]*cfg['grid_um']
    return r,c,sh,tissue,comp,ndimage.find_objects(comp),edge[r,c]


def masked_conv(values,sender,setup,kernel):
    # Separate connected tissue components; zeros outside observed tissue never enter denominator.
    r,c,sh,tissue,comp,objects,_=setup
    v=np.zeros(sh,float); m=np.zeros(sh,float); v[r,c]=values*sender; m[r,c]=sender
    num=np.zeros(sh,float); den=np.zeros(sh,float)
    for i,sl in enumerate(objects,1):
        if sl is None: continue
        mask=comp[sl]==i; sm=m[sl]*mask
        if not sm.any(): continue
        a=signal.fftconvolve(v[sl]*mask,kernel,mode='same'); a[np.abs(a)<1e-10]=0; b=signal.fftconvolve(sm,kernel,mode='same')
        num[sl]+=np.maximum(a,0)*mask; den[sl]+=np.maximum(np.rint(b),0)*mask
    d=den[r,c]; n=num[r,c]; n[d==0]=0
    return np.divide(n,d,out=np.zeros_like(n),where=d>0),d


def spatial_patient(X,obs,genes,patient,pairs,matches,sc,cfg,t):
    require(set(['row','col','region'])<=set(obs),'Missing spatial metadata')
    require(set(obs.region)<= {'tumor','interface','other','unknown'},'Unmapped region')
    setup=grid_setup(obs,cfg); Y,lib=normalize(X); ix={g:i for i,g in enumerate(genes)}
    needed=set(pairs.ligand)|set(pairs.receptor)|set(matches.control_receptor)-{''}
    absent=needed-set(ix)
    yc=Y[:,[ix[g] for g in sorted(needed&set(ix))]].tocsc(); lookup={g:i for i,g in enumerate(sorted(needed&set(ix)))}
    def gene(g): return yc[:,lookup[g]].toarray().ravel() # one vector only
    near=disk_kernel(0,cfg['near_um'],cfg['grid_um']); far=disk_kernel(cfg['near_um'],cfg['far_um'],cfg['grid_um'])
    cell=obs.cell_type.to_numpy(); region=obs.region.to_numpy(); edge=setup[-1]; rows=[]; paired=[]
    match=matches.set_index('physical_pair_id').to_dict('index') if len(matches) else {}
    for sender,receiver in cfg['spatial_directions']:
        base=(cell==receiver)&(lib>0); send=(cell==sender)&(lib>0)
        if base.sum()<cfg['min_receivers'] or send.sum()<cfg['min_cells']: continue
        # Known anchors were selected from Flex (not spatial scores); candidate set unchanged.
        for ligand,p in pairs.groupby('ligand',sort=True):
            check_time(t,cfg)
            if ligand not in lookup: continue
            v=gene(ligand); nn,nd=masked_conv(v,send,setup,near); ff,fd=masked_conv(v,send,setup,far)
            common=base&(nd>0)&(fd>0)
            for a in p.itertuples():
                if a.receptor not in lookup: continue
                rv=gene(a.receptor); b=match.get(a.physical_pair_id,{})
                ctrl=b.get('control_receptor',''); cv=gene(ctrl) if ctrl in lookup else None
                for label,rmask in [('all',np.ones(len(obs),bool)),('interface',region=='interface'),('tumor',region=='tumor'),('other',region=='other'),('interior_safe',edge>cfg['far_um'])]:
                    m=common&rmask; n=int(m.sum())
                    if n<cfg['min_receivers']: continue
                    def calc(rval):
                        sn=float(np.mean(nn[m]*rval[m])); sf=float(np.mean(ff[m]*rval[m])); den=sn+sf
                        return sn,sf,(sn-sf)/den if den>0 else np.nan, float(np.mean((nn[m]>1e-10)&(rval[m]>0)))
                    sn,sf,eff,co=calc(rv)
                    rows.append(dict(patient=patient,sender=sender,receiver=receiver,region=label,ligand=ligand,receptor=a.receptor,physical_pair_id=a.physical_pair_id,group=a.group,rank=a.rank_unannotated,n_receivers=n,n_sender_near=float(nd[m].mean()),near_score=sn,far_score=sf,near_far_effect=eff,codetection=co))
                    if cv is not None:
                        cs,cf,ce,cc=calc(cv)
                        paired.append(dict(patient=patient,sender=sender,receiver=receiver,region=label,ligand=ligand,receptor=a.receptor,physical_pair_id=a.physical_pair_id,control_receptor=ctrl,rank=a.rank_unannotated,n_common_receivers=n,candidate_effect=eff,control_effect=ce,effect_difference=eff-ce,candidate_codetection=co,control_codetection=cc,receiver_log_mean_gap=float(abs(np.log1p(rv[m].mean())-np.log1p(cv[m].mean()))),receiver_detection_gap=float(abs((rv[m]>0).mean()-(cv[m]>0).mean())),receiver_balanced=bool(abs(np.log1p(rv[m].mean())-np.log1p(cv[m].mean()))<=cfg['log_expression_caliper'] and abs((rv[m]>0).mean()-(cv[m]>0).mean())<=cfg['detection_caliper'])))
        print(f'{patient} {sender}->{receiver}: {len(rows)} spatial rows',flush=True)
    return pd.DataFrame(rows),pd.DataFrame(paired),dict(patient=patient,n_bins=len(obs),missing_genes=sorted(absent),n_components=len(setup[5]),grid_shape=setup[2])


def whole_tissue_coloc(X,obs,genes,pairs,cfg,t):
    setup=grid_setup(obs,cfg); r,c,sh,tissue,comp,objects,_=setup
    Y,lib=normalize(X); ix={g:i for i,g in enumerate(genes)}
    wanted=sorted((set(pairs.ligand)|set(pairs.receptor))&set(ix)); Y=Y[:,[ix[g] for g in wanted]].tocsc(); ix={g:i for i,g in enumerate(wanted)}
    keep=lib>0; labels=comp[r,c]; rows=[]; order=np.argsort(labels,kind="stable"); counts=np.bincount(labels,minlength=len(objects)+1); ends=np.cumsum(counts); starts=ends-counts
    def high(g):
        v=Y[:,ix[g]].toarray().ravel(); nz=(v>0)&keep
        return nz, (nz & (v>=np.quantile(v[nz],.8))) if nz.any() else nz.copy()
    for receptor,p in pairs.groupby('receptor'):
        check_time(t,cfg)
        if receptor not in ix: continue
        rn,rh=high(receptor); dist=np.full(len(obs),np.nan)
        # Whole-tissue, same-component distance; same-bin zero is allowed here only.
        for j,sl in enumerate(objects,1):
            idx=order[starts[j]:ends[j]]; hit=idx[rh[idx]]
            if not len(hit): continue
            a=np.ones(comp[sl].shape,bool); a[r[hit]-sl[0].start,c[hit]-sl[1].start]=False
            d=ndimage.distance_transform_edt(a)*cfg['grid_um']; dist[idx]=d[r[idx]-sl[0].start,c[idx]-sl[1].start]
        for x in p.itertuples():
            if x.ligand not in ix: continue
            ln,lh=high(x.ligand); valid=lh&np.isfinite(dist)
            rows.append(dict(ligand=x.ligand,receptor=receptor,physical_pair_id=x.physical_pair_id,group=x.group,rank=x.rank_unannotated,n_tissue=int(keep.sum()),ligand_high_n=int(lh.sum()),receptor_high_n=int(rh.sum()),distance_coverage=float(valid.sum()/lh.sum()) if lh.any() else np.nan,mean_nearest_high_um=float(dist[valid].mean()) if valid.any() else np.nan,high_coexpression_ratio=float((lh&rh).sum()/keep.sum()) if keep.any() else np.nan,codetection_product=float(ln.sum()*rn.sum()/float(keep.sum())**2) if keep.any() else np.nan))
    return pd.DataFrame(rows)

def main():
    ap=argparse.ArgumentParser(); ap.add_argument('--inputs',required=True); ap.add_argument('--config',default='config/analysis.json'); ap.add_argument('--out',required=True); ap.add_argument('--stage',choices=['molecular','sc','spatial','all'],default='all'); a=ap.parse_args()
    cfg=json.loads(Path(a.config).read_text()); root=Path(a.inputs).resolve(); out=Path(a.out).resolve(); out.mkdir(parents=True,exist_ok=True); t=time.monotonic()
    require(out!=root and root not in out.parents,'Keep results outside input directory')
    c=tsv(root/'candidates.tsv'); k=tsv(root/'known.tsv',['ligand','receptor','physical_pair_id']); ref=tsv(root/'references.tsv',['resource','ligand','receptor']); assay=tsv(root/'assays.tsv',['assay','physical_pair_id','label','independent','evidence_id'])
    require(not k.duplicated(['ligand','receptor']).any(),'D1 known duplicated'); require((k.physical_pair_id!='').all(),'Known physical IDs missing')
    c=rank_candidates(c,k,ref,cfg); maxk=max(cfg['sensitivity_k']+[cfg['top_k']]); new=c[c.rank_unannotated.le(maxk)].copy(); primary=new[new.rank_unannotated.le(cfg['top_k'])]
    # References are directional single-protein pairs, no complex flattening.
    sets={name:pairset(g) for name,g in ref.groupby('resource')}; sets['D1_known']=pairset(k); sets['D1_expanded']=pairset(k)|pairset(primary); sets['CRLM_unannotated']=pairset(primary)
    for n,df in [('candidate_audit',c),('reference_overlap',overlap(sets))]: atomic(df,out/f'{n}.tsv')
    for n,df in zip(['assay_join','assay_metrics','assay_topk','assay_leave_positive_out','assay_ranks'],assay_eval(c,assay)): atomic(df,out/f'{n}.tsv')
    dump(dict(primary_count=len(primary),sensitivity_pool=len(new),eligible_D1_new=int(c.eligible_main.sum()),reference_files={p.name:sha(p) for p in [root/'candidates.tsv',root/'known.tsv',root/'references.tsv',root/'assays.tsv',Path(a.config)]}),out/'molecular_manifest.json')
    if a.stage=='molecular': return
    samples=tsv(root/'samples.tsv',['accession','patient','modality','condition','path']); require(samples.accession.eq(cfg['crc_accession']).all(),'Other CRC cohort present')
    require(not samples.duplicated(['patient','modality','condition']).any(),'One prepared matrix per patient/modality/condition required')
    sc=[]; t=time.monotonic()
    for s in samples[samples.modality.eq('Flex')].itertuples():
        check_time(t,cfg); X,obs,genes=load_matrix(root/s.path); sc.append(cell_stats(X,obs,genes,s.patient,s.condition,cfg)); print(f'Flex {s.patient} {s.condition}',flush=True)
    require(sc,'No Flex data'); stats=pd.concat(sc,ignore_index=True); atomic(stats,out/'celltype_expression.tsv')
    matched=match_controls(c,stats,cfg); atomic(matched,out/'matched_controls.tsv')
    kp=k[['ligand','receptor','physical_pair_id']].assign(group='known',rank_unannotated=np.nan)
    npair=new[['ligand','receptor','physical_pair_id','rank_unannotated']].assign(group='predicted')
    cp=c[c.physical_pair_id.isin(matched.control_pair_id)][['ligand','receptor','physical_pair_id','rank_unannotated']].assign(group='control')
    full=pd.concat([kp,npair,cp],ignore_index=True); sc=sc_scores(stats,full,cfg); atomic(sc,out/'sc_network.tsv')
    # Per-patient, per-group scoring with pair count explicitly separated from mean strength.
    if len(sc):
        ss=sc[(sc.group!='predicted')|sc.rank_unannotated.le(cfg['top_k'])].copy()
        for col in ['expression_product','specificity_product','detection_product']:
            ss[col+'_rank']=ss.groupby(['patient','sender','receiver','group'])[col].rank(ascending=False,method='average',pct=True)
        ss['consensus_rank']=ss[[x+'_rank' for x in ['expression_product','specificity_product','detection_product']]].mean(1)
        atomic(ss,out/'sc_primary_rankings.tsv'); atomic(ss.sort_values(['consensus_rank','physical_pair_id']).groupby(['patient','sender','receiver','group']).head(3),out/'sc_top3.tsv')
        net=ss.groupby(['patient','sender','receiver','group']).agg(n_pairs=('physical_pair_id','nunique'),sum_strength=('expression_product','sum'),mean_strength=('expression_product','mean')).reset_index(); atomic(net,out/'sc_network_summary.tsv')
        for axis in ['sender','receiver']:
            z=ss.groupby(['patient',axis,'group']).agg(n_pair_direction_rows=('physical_pair_id','size'),n_unique_pairs=('physical_pair_id','nunique'),sum_strength=('expression_product','sum'),mean_strength=('expression_product','mean')).reset_index(); atomic(z,out/f'{axis}_ranking.tsv')
    # Resource overlap after identical gene-level expression filtering in tumor Flex, no method-performance claims.
    ov=[]
    for patient,g in stats[(stats.condition=='tumor')&(stats.det>=cfg['min_detection'])].groupby('patient'):
        obs_genes=set(g.gene); z=overlap({n:{(l,r) for l,r in s if l in obs_genes and r in obs_genes} for n,s in sets.items()}); z['patient']=patient; ov.append(z)
    if ov: atomic(pd.concat(ov,ignore_index=True),out/'reference_overlap_expression_filtered.tsv')
    if a.stage=='sc': return
    # Spatial anchors: select fixed top known by mean Flex product for each predeclared direction.
    anchors=[]
    for s,r in cfg['spatial_directions']:
        g=sc[(sc.sender==s)&(sc.receiver==r)&(sc.group=='known')].groupby('physical_pair_id').expression_product.mean().sort_values(ascending=False,kind='stable'); anchors.extend(g.head(cfg['known_per_direction']).index)
    independent=assay_eval(c,assay)[0]; recovered_ids=set(independent.loc[independent.label.eq('detected') & independent.score.notna(),'physical_pair_id']); recovered=c[c.eligible_main & c.physical_pair_id.isin(recovered_ids) & ~c.physical_pair_id.isin(npair.physical_pair_id)][['ligand','receptor','physical_pair_id','rank_unannotated']].assign(group='binding_supported'); spatial_pairs=pd.concat([kp[kp.physical_pair_id.isin(anchors)],npair,recovered],ignore_index=True)
    require(len(spatial_pairs)<=cfg['max_spatial_pairs'],'Too many spatial pairs for frozen budget; stop')
    spatial_samples=samples[samples.modality.eq('VisiumHD8')]; require(set(spatial_samples.patient)==set(cfg['spatial_patients']) and len(spatial_samples)==len(cfg['spatial_patients']),'Incorrect spatial patient manifest')
    t=time.monotonic(); all_s=[]; all_p=[]; all_col=[]; audit=[]
    for s in spatial_samples.itertuples():
        require(s.condition=='tumor','Expected tumor section'); X,obs,genes=load_matrix(root/s.path); x,y,z=spatial_patient(X,obs,genes,s.patient,spatial_pairs,matched,sc,cfg,t); atomic(x,out/f'spatial_{s.patient}.tsv'); atomic(y,out/f'paired_{s.patient}.tsv'); all_s.append(x); all_p.append(y); audit.append(z); col=whole_tissue_coloc(X,obs,genes,pd.concat([spatial_pairs,cp],ignore_index=True),cfg,t); col['patient']=s.patient; atomic(col,out/f'colocalization_{s.patient}.tsv'); all_col.append(col); print(f'Finished {s.patient}',flush=True)
    S=pd.concat(all_s,ignore_index=True); P=pd.concat(all_p,ignore_index=True); atomic(S,out/'spatial_all.tsv'); atomic(P,out/'spatial_matched.tsv'); atomic(pd.concat(all_col,ignore_index=True),out/'whole_tissue_colocalization.tsv'); dump(audit,out/'spatial_audit.json')
    if len(P):
        summaries=[]
        for K in sorted(set(cfg['sensitivity_k']+[cfg['top_k']])):
            p=P[P['rank'].le(K)&P.receiver_balanced].dropna(subset=['effect_difference']); z=p.groupby(['patient','sender','receiver','region']).agg(n_pairs=('physical_pair_id','nunique'),median_delta=('effect_difference','median'),mean_delta=('effect_difference','mean'),fraction_positive=('effect_difference',lambda v:float((v>0).mean()))).reset_index(); z['top_k']=K; summaries.append(z)
        atomic(pd.concat(summaries,ignore_index=True),out/'spatial_matched_summary.tsv')
    # Every planned candidate/direction remains visible, including unobservable and negative cases.
    priority_pairs=pd.concat([npair[npair.rank_unannotated.le(cfg['top_k'])],recovered],ignore_index=True).drop_duplicates('physical_pair_id')
    key=['physical_pair_id','ligand','receptor','sender','receiver']
    q=priority_pairs.merge(pd.DataFrame(cfg['spatial_directions'],columns=['sender','receiver']),how='cross').rename(columns={'rank_unannotated':'rank'})
    if len(S):
        z=S[(S.region=='all')&S.physical_pair_id.isin(priority_pairs.physical_pair_id)].dropna(subset=['near_far_effect']); z=z.groupby(key).agg(n_patients=('patient','nunique'),n_positive=('near_far_effect',lambda v:int((v>0).sum())),median_near_far=('near_far_effect','median'),mean_codetection=('codetection','mean')).reset_index(); q=q.merge(z,on=key,how='left')
    else:
        for col in ['n_patients','n_positive','median_near_far','mean_codetection']: q[col]=np.nan
    q[['n_patients','n_positive']]=q[['n_patients','n_positive']].fillna(0).astype(int)
    if len(P):
        z=P[(P.region=='all')&P.receiver_balanced].dropna(subset=['effect_difference']).groupby(key).agg(n_matched_patients=('patient','nunique'),n_matched_positive=('effect_difference',lambda x:int((x>0).sum())),median_matched_delta=('effect_difference','median')).reset_index(); q=q.merge(z,on=key,how='left')
    else:
        for col in ['n_matched_patients','n_matched_positive','median_matched_delta']: q[col]=np.nan
    q[['n_matched_patients','n_matched_positive']]=q[['n_matched_patients','n_matched_positive']].fillna(0).astype(int)
    # Include recovered pairs in Flex evidence separately if not in the main network.
    sc_extra=sc_scores(stats,recovered,cfg) if len(recovered) else pd.DataFrame()
    sq=pd.concat([sc,sc_extra],ignore_index=True)
    if len(sq):
        z=sq.groupby(key).patient.nunique().rename('n_Flex_patients').reset_index(); q=q.merge(z,on=key,how='left')
    else: q['n_Flex_patients']=0
    q['n_Flex_patients']=q.n_Flex_patients.fillna(0).astype(int)
    ev=independent[independent.label.eq('detected')&independent.score.notna()].groupby('physical_pair_id').assay.agg(lambda x:';'.join(sorted(set(x))))
    q=q.join(ev.rename('independent_binding_assays'),on='physical_pair_id'); q['binding_supported']=q.independent_binding_assays.notna()
    q['descriptive_priority']=(q.n_patients==len(cfg['spatial_patients']))&(q.n_positive>=2)&(q.n_Flex_patients>=2)&((q.n_matched_positive>=2)|q.binding_supported)
    q=q.sort_values(['descriptive_priority','binding_supported','n_positive','rank','physical_pair_id'],ascending=[False,False,False,True,True]); atomic(q,out/'candidate_evidence_matrix.tsv')
    selected=q[q.descriptive_priority].drop_duplicates('physical_pair_id').head(3); atomic(selected,out/'prioritized_axes.tsv')
    dump({'status':'COMPLETED_DESCRIPTIVE' if len(S) else 'INSUFFICIENT_SPATIAL_SUPPORT','note':'No causal claims or patient-level significance; no model fitting. External evidence and final candidate review remain separate.'},out/'status.json')

if __name__=='__main__': main()
