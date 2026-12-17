"""A/B/C fairness: recalculate both effects on the exact intersection of receiver bins."""
import sys,json,hashlib,importlib.util,argparse
import numpy as np
import pandas as pd
from common import ROOT,read,save,write_json,sha256
def run(patient):
 B=ROOT.parent;O=B/'part4_discovery';spec=importlib.util.spec_from_file_location('accepted_crc_spatial',B/'crc_core.py');c=importlib.util.module_from_spec(spec);spec.loader.exec_module(c);cfg=json.loads((O/'config/spatial.json').read_text());sample=B/'inputs'/(patient+'_HD8');before={n:sha256(sample/n) for n in ['counts.npz','genes.tsv','obs.tsv','provenance.json']}
 targets=read(O/'inputs/frozen_targets.tsv');controls=pd.concat([read(O/'inputs/controls.tsv').assign(protocol='A'),read(ROOT/'results/tables/extended_controls.tsv')],ignore_index=True);controls=controls.sort_values(['target_id','protocol','group','match_order']).groupby(['target_id','protocol','group'],sort=False).head(1);lookup=controls.set_index(['target_id','protocol','group']);genes_needed=set(targets.ligand)|set(targets.receptor)|set(controls.ligand)|set(controls.receptor)
 X,obs,genes=c.load_matrix(sample);setup=c.grid_setup(obs,cfg);library=np.asarray(X.sum(axis=1)).ravel();valid=library>0;scale=np.divide(1e4,library,out=np.zeros(len(library),float),where=valid);gn={str(g):i for i,g in enumerate(genes)};selected=sorted(genes_needed&set(gn));Y=X[:,[gn[g] for g in selected]].tocsc();del X;ix={g:i for i,g in enumerate(selected)};cell=obs.cell_type.to_numpy();kn=c.disk_kernel(0,50,8);kf=c.disk_kernel(50,100,8);exprcache={};conv={}
 def expression(g):
  if g not in ix:return None
  if g not in exprcache:exprcache[g]=np.log1p(Y[:,ix[g]].toarray().ravel()*scale)
  return exprcache[g]
 def convolution(sender,g):
  key=(sender,g)
  if key not in conv:
   lv=expression(g);sm=valid&(cell==sender)
   if lv is None or sm.sum()<20:conv[key]=None
   else:
    near,nd=c.masked_conv(lv,sm,setup,kn);far,fd=c.masked_conv(lv,sm,setup,kf);conv[key]=(near,far,nd,fd)
  return conv[key]
 def maps(sender,receiver,l,r):
  cc=convolution(sender,l);rr=expression(r)
  if cc is None or rr is None:return None
  n,f,nd,fd=cc;mask=valid&(cell==receiver)&(nd>0)&(fd>0);return mask,n*rr,f*rr
 frozen=read(O/'results/spatial/G1_reused_360.tsv');frozen=frozen[frozen.patient.eq(patient)].set_index('target_id');records=[];verification=[];masks={}
 for t in targets.itertuples():
  cand=maps(t.sender,t.receiver,t.ligand,t.receptor)
  if cand is not None:
   mask,n,f=cand;count=int(mask.sum());nn=n[mask].mean() if count>=20 else np.nan;ff=f[mask].mean() if count>=20 else np.nan;eff=(nn-ff)/(nn+ff) if nn+ff>0 else np.nan;old=frozen.loc[t.target_id]
   if old.status=='OK':assert count==old.n_receivers and np.allclose([nn,ff,eff],[old.near_score,old.far_score,old.effect],rtol=1e-10,atol=1e-11)
   verification.append(dict(patient=patient,target_id=t.target_id,n_receivers=count,near_score=nn,far_score=ff,effect=eff,frozen_effect=old.effect))
  for protocol in ['A','B','C']:
   for group in ['G2','G3']:
    row=dict(patient=patient,target_id=t.target_id,protocol=protocol,group=group,n_common=0,candidate_effect=np.nan,control_effect=np.nan,difference=np.nan)
    key=(t.target_id,protocol,group)
    if key not in lookup.index:row['status']='NO_MATCHED_CONTROL';records.append(row);continue
    b=lookup.loc[key];row['control_hypothesis_id']=b.hypothesis_id;bg=maps(t.sender,t.receiver,b.ligand,b.receptor)
    if cand is None or bg is None:row['status']='GENE_OR_SENDER_NOT_EVALUABLE';records.append(row);continue
    cm,cn,cf=cand;bm,bn,bf=bg;keep=cm&bm&np.isfinite(cn)&np.isfinite(cf)&np.isfinite(bn)&np.isfinite(bf);count=int(keep.sum());row['n_common']=count;maskid='_'.join(key);masks[maskid]=np.packbits(keep);row['mask_key']=maskid;row['receiver_mask_sha256']=hashlib.sha256(np.packbits(keep).tobytes()).hexdigest()
    if count<20:row['status']='NO_COMMON_SUPPORT'
    else:
     a,d,e,f=cn[keep].mean(),cf[keep].mean(),bn[keep].mean(),bf[keep].mean();row.update(candidate_near=a,candidate_far=d,control_near=e,control_far=f)
     if a+d<=0 or e+f<=0:row['status']='ZERO_SIGNAL'
     else:ce=(a-d)/(a+d);be=(e-f)/(e+f);row.update(status='OK',candidate_effect=ce,control_effect=be,difference=ce-be)
    records.append(row)
  print('SPATIAL_COMMON_RECEIVERS',patient,t.target_id,flush=True)
 out=ROOT/'results/spatial';z=pd.DataFrame(records);save(z,out/(patient+'_matched_all_protocols.tsv'));save(pd.DataFrame(verification),out/(patient+'_all120_reproduction.tsv'));np.savez_compressed(out/(patient+'_matched_receiver_masks.npz'),**masks);after={n:sha256(sample/n) for n in before};assert before==after;write_json({'patient':patient,'source_hashes':before,'grid_rows':len(obs),'grid_row_col_sha256':hashlib.sha256(obs[['row','col']].to_numpy(dtype='<i8').tobytes()).hexdigest(),'mask_encoding':'np.packbits in exact original obs row order, unpack and truncate to grid_rows','all_genes_normalization':True,'connected_components_retained':True},out/(patient+'_matched_input_audit.json'));print('SPATIAL_MATCHED_COMPLETE',patient,z.status.value_counts().to_dict(),flush=True)
if __name__=='__main__':
 a=argparse.ArgumentParser();a.add_argument('--patient',required=True);run(a.parse_args().patient)
