"""Independent matching balance, spatial common-support comparison and audit joins."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.stats import binomtest
from prepare_part4 import read,save,sha256
P=Path(__file__).resolve().parent

def balance():
    hs=read(P/'inputs/hypotheses.tsv');targets=hs[hs.group.eq('G1')].set_index('target_id');pool=read(P/'inputs/strict_unknown_pool.tsv').set_index('physical_pair_id');stats=read(P/'inputs/discovery_expression.tsv');stats=stats[stats.patient.isin(['P3CRC','P4CRC'])&stats.condition.eq('tumor')].set_index(['patient','cell_type','gene']);rows=[]
    for r in hs[hs.group.ne('G1')].itertuples():
        t=targets.loc[r.target_id];b=pool.loc[t.physical_pair_id];c=pool.loc[r.physical_pair_id]
        assert c.ligand==t.ligand and c.receptor_class==b.receptor_class and c.score<(.5 if r.group=='G3' else .99)
        deg=abs(np.log2(c.receptor_degree+1)-np.log2(b.receptor_degree+1));assert deg<=1+1e-12
        for pat in ['P3CRC','P4CRC']:
            tr=stats.loc[(pat,t.receiver,t.receptor)];cr=stats.loc[(pat,t.receiver,r.receptor)];lig=stats.loc[(pat,t.sender,t.ligand)]
            em=abs(np.log2(cr['mean']+1e-6)-np.log2(tr['mean']+1e-6));dt=abs(cr.det-tr.det)
            elig=lambda x:x.n_cells>=20 and x.det>=.1 and x['mean']>0
            assert em<=1+1e-12 and dt<=.1+1e-12 and elig(tr)==elig(cr) and elig(lig)
            rows.append(dict(target_id=r.target_id,hypothesis_id=r.hypothesis_id,group=r.group,patient=pat,expression_log2_gap=em,detection_abs_gap=dt,degree_log2_gap=deg,localization_match=True,eligibility_match=True,target_n_cells=tr.n_cells,control_n_cells=cr.n_cells,target_det=tr.det,control_det=cr.det))
    save(pd.DataFrame(rows),P/'results/MATCHING_BALANCE.tsv')

def spatial():
    target=read(P/'inputs/frozen_targets.tsv');hist=read(P/'inputs/original_spatial.tsv').merge(target[['physical_pair_id','sender','receiver','target_id']],on=['physical_pair_id','sender','receiver'],validate='many_to_one')
    hist['hypothesis_id']=hist.target_id;hist['group']='G1';save(hist,P/'results/spatial/G1_reused_360.tsv')
    panel=read(P/'inputs/spatial_control_panel.tsv');blocks=[read(P/'results/spatial'/f'{pat}_spatial.tsv') for pat in ['P1CRC','P2CRC','P5CRC']]
    bg=pd.concat(blocks,ignore_index=True);assert len(bg)==len(panel)*3
    q=bg.merge(hist[['patient','target_id','effect','status','n_receivers']],on=['patient','target_id'],suffixes=('_control','_target'),validate='many_to_one')
    q['same_receiver_support']=q.n_receivers_control.eq(q.n_receivers_target)
    common=q.status_control.eq('OK')&q.status_target.eq('OK')&q.same_receiver_support
    q['comparison_status']=np.where(common,'COMMON_RECEIVERS_OK','NO_COMMON_SUPPORT')
    q['candidate_minus_control']=np.where(common,q.effect_target-q.effect_control,np.nan)
    # The mask does not use receptor expression. For exact same sender/ligand/
    # receiver, a measured receptor gives the same observed support positions.
    assert q.loc[q.status_control.eq('OK')&q.status_target.eq('OK'),'same_receiver_support'].all()
    save(q,P/'results/spatial/SPATIAL_MATCHED_COMMON_RECEIVERS.tsv')
    summary=q[common].groupby(['patient','group'],as_index=False).agg(n_targets=('target_id','nunique'),median_difference=('candidate_minus_control','median'),candidate_median=('effect_target','median'),control_median=('effect_control','median'))
    save(summary,P/'results/spatial/SPATIAL_MATCHED_PATIENT_SUMMARY.tsv')
    evidence=hist.assign(positive=hist.status.eq('OK')&hist.effect.gt(0),evaluable=hist.status.eq('OK')&hist.effect.notna()).groupby('target_id',as_index=False).agg(n_spatial_positive=('positive','sum'),n_spatial_evaluable=('evaluable','sum'),spatial_median_effect=('effect','median'))
    rep=read(P/'results/external_replication.tsv');selection=target.merge(rep,on='target_id',validate='one_to_one').merge(evidence,on='target_id',validate='one_to_one');save(selection,P/'results/EXPRESSION_SPATIAL_CANDIDATES.tsv')
    print('CONTEXT_GATES',selection[selection.directional_replication&selection.n_spatial_positive.ge(2)][['target_id','ligand','receptor','sender','receiver','n_same_direction','n_paired_evaluable','qvalue','n_spatial_positive']].to_dict('records'),flush=True)

if __name__=='__main__':balance();spatial()
