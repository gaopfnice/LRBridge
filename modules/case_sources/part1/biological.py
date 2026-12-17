"""Fixed-panel recovery + independent spatial type-neighborhood evidence, no training.
Spatial bins are proxies. Geometry alone cannot prove direction or binding.
"""
import argparse,time
from pathlib import Path
import numpy as np,pandas as pd
from part1 import core,cfg_load,save,KEY,compare,EVAL


def panel(out):
    p=out/'reference_panel'/'crc_reference_panel.tsv';dst=out/'biology';dst.mkdir(exist_ok=True)
    if not p.exists():
        (dst/'panel_pending.txt').write_text('Freeze source-reviewed CRC reference panel before evaluation; no recovery claimed.\n');return
    z=pd.read_csv(p,sep='\t',dtype=str,keep_default_na=False);required=set(KEY+['reference_id','source_url','evidence_type','reviewed']);assert required<=set(z) and z.reviewed.eq('TRUE').all() and z[list(required)].ne('').all().all() and not z.duplicated(KEY).any()
    x=pd.read_csv(out/'case_comparison'/'effective_lr.tsv',sep='\t');stats=pd.read_csv(out/'celltype_expression.tsv',sep='\t');rows=[]
    for (p,m),g in x.groupby(['patient','method']):
        v=g[g.comparable].copy();v['ligand']=v.ligand_canonical;v['receptor']=v.receptor_canonical;v=v.groupby(KEY,as_index=False).score.max();v['percentile']=v.groupby(['sender','receiver']).score.rank(pct=True,method='average');q=z.merge(v,on=KEY,how='left',validate='one_to_one');st=stats[(stats.patient==p)&(stats.n_cells>=20)].set_index(['cell_type','gene']);
        def eligible(ct,entity):
            genes=entity.split('&');idx=[(ct,gene) for gene in genes]
            if not all(i in st.index for i in idx):return 'UNOBSERVABLE'
            return 'EXPRESSION_PASS' if all(st.loc[i,'det']>=.1 for i in idx) else 'EXPRESSION_LOW'
        q['ligand_eligibility']=[eligible(a,b) for a,b in zip(q.sender,q.ligand)];q['receptor_eligibility']=[eligible(a,b) for a,b in zip(q.receiver,q.receptor)];q['detected']=q.score.notna();q['patient']=p;q['method']=m;rows.append(q)
    save(pd.concat(rows,ignore_index=True),dst/'reference_recovery.tsv')


def spatial(base,out,patient):
    c=core(base);cfg=cfg_load(base);s=c.tsv(base/'inputs/samples.tsv');s=s[(s.patient==patient)&(s.modality=='VisiumHD8')&(s.condition=='tumor')];assert len(s)==1
    X,o,g=c.load_matrix(base/'inputs'/s.iloc[0].path);setup=c.grid_setup(o,cfg);Y,lib=c.normalize(X);del X;cell=o.cell_type.to_numpy();valid=lib>0;near=c.disk_kernel(0,50,8);far=c.disk_kernel(50,100,8);rows=[];t=time.monotonic();
    # All observed tissue bins are denominator, even Unknown cell labels (not senders/receivers).
    _,dn=c.masked_conv(np.ones(len(o)),valid,setup,near);_,df=c.masked_conv(np.ones(len(o)),valid,setup,far)
    for sender in cfg['cell_types']:
        send=(cell==sender)&valid
        if send.sum()<20:continue
        _,sn=c.masked_conv(np.ones(len(o)),send,setup,near);_,sf=c.masked_conv(np.ones(len(o)),send,setup,far)
        for receiver in cfg['cell_types']:
            mask=(cell==receiver)&valid&(dn>0)&(df>0)
            if mask.sum()<20:continue
            pn=float(np.mean(sn[mask]/dn[mask]));pf=float(np.mean(sf[mask]/df[mask]));bg=float(send.sum()/valid.sum());rows.append(dict(patient=patient,sender=sender,receiver=receiver,n_receivers=int(mask.sum()),near_fraction=pn,far_fraction=pf,global_sender_fraction=bg,near_over_global=pn/bg,near_far_effect=(pn-pf)/(pn+pf) if pn+pf>0 else np.nan))
    dst=out/'biology';dst.mkdir(exist_ok=True);save(pd.DataFrame(rows),dst/f'geometry_{patient}.tsv')
    # Same frozen monomer panel and candidate directions, measured on identical near/far receiver mask.
    panel_file=out/'reference_panel'/'crc_reference_panel.tsv';q=pd.read_csv(out/'context_score_ge_099.tsv',sep='\t')[KEY].assign(group='Context');
    if panel_file.exists():q=pd.concat([q,pd.read_csv(panel_file,sep='\t')[KEY].assign(group='Literature')],ignore_index=True)
    q=q.drop_duplicates(KEY+['group']);ix={v:i for i,v in enumerate(g)};needed=sorted((set(q.ligand)|set(q.receptor))&set(ix));ys=Y[:,[ix[v] for v in needed]].tocsc();del Y;idx={v:i for i,v in enumerate(needed)};records=[]
    def gene(v):return ys[:,idx[v]].toarray().ravel()
    for (sender,lig),block in q.groupby(['sender','ligand']):
        if time.monotonic()-t>1800:raise TimeoutError('Spatial budget exceeded; geometry already saved')
        send=(cell==sender)&valid
        if lig in idx and send.sum()>=20:
            nn,nd=c.masked_conv(gene(lig),send,setup,near);ff,fd=c.masked_conv(gene(lig),send,setup,far)
        for a in block.itertuples():
            row=dict(patient=patient,sender=sender,receiver=a.receiver,ligand=lig,receptor=a.receptor,group=a.group,status='UNOBSERVABLE',n_receivers=0,near_score=np.nan,far_score=np.nan,effect=np.nan)
            if lig in idx and a.receptor in idx and send.sum()>=20:
                m=(cell==a.receiver)&valid&(nd>0)&(fd>0);row['n_receivers']=int(m.sum())
                if m.sum()>=20:
                    rv=gene(a.receptor);n=float(np.mean(nn[m]*rv[m]));f=float(np.mean(ff[m]*rv[m]));row.update(near_score=n,far_score=f,effect=(n-f)/(n+f) if n+f>0 else np.nan,status='OK' if n+f>0 else 'ZERO_SIGNAL')
            records.append(row)
        print(patient,sender,lig,len(records),flush=True)
    save(pd.DataFrame(records),dst/f'pair_spatial_{patient}.tsv')


def summarize(out):
    d=out/'biology';g=[pd.read_csv(f,sep='\t') for f in sorted(d.glob('geometry_*.tsv'))];
    if not g:return
    g=pd.concat(g,ignore_index=True);net=pd.read_csv(out/'case_comparison'/'network_strength.tsv',sep='\t');rows=[]
    for (p,m),x in net[net.patient.isin(EVAL)].groupby(['patient','method']):
        y=g[g.patient==p].rename(columns={'near_far_effect':'mean'});x=x[x.sender!=x.receiver];y=y[y.sender!=y.receiver]
        for scope in ['network','incoming','outgoing']:
            a,b=x,y
            if scope=='incoming':a=a[a.receiver=='Tumor'];b=b[b.receiver=='Tumor']
            if scope=='outgoing':a=a[a.sender=='Tumor'];b=b[b.sender=='Tumor']
            rows.append(dict(patient=p,method=m,scope=scope,**compare(a,b,['sender','receiver'],'mean')))
    save(pd.DataFrame(rows),d/'network_spatial_concordance.tsv')
    q=pd.read_csv(out/'context_score_ge_099.tsv',sep='\t'); q=pd.concat([q.assign(patient=p) for p in EVAL],ignore_index=True)
    sc=pd.read_csv(out/'uniform_scores.tsv',sep='\t');sc=sc[sc.resource=='Context'][['patient']+KEY+['expression_product']];assert not sc.duplicated(['patient']+KEY).any()
    q=q.merge(sc,on=['patient']+KEY,how='left',validate='one_to_one');q['sc_support']=q.expression_product.notna()
    fs=[pd.read_csv(f,sep='\t') for f in sorted(d.glob('pair_spatial_*.tsv'))]
    if fs:
        sp=pd.concat(fs,ignore_index=True);sp=sp[sp.group=='Context'].drop(columns='group');q=q.merge(sp,on=['patient']+KEY,how='left',validate='one_to_one')
    save(q,d/'candidate_direction_support.tsv')

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--stage',choices=['panel','spatial','summarize'],required=True);p.add_argument('--patient');a=p.parse_args();panel(a.out) if a.stage=='panel' else spatial(a.base,a.out,a.patient) if a.stage=='spatial' else summarize(a.out)

