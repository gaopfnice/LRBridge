from pathlib import Path
import pandas as pd,numpy as np,json
from core_part3 import read_tsv as read,write_tsv as save,bounded_effect
P=Path(__file__).resolve().parent;O=Path((P/'current_run.txt').read_text().strip())
def run():
 rows=[]
 contrasts={'tumor_side_vs_non_tumor_side_50um':((-50,0),(0,50)),'near_interface_vs_far_same_section':('abs_lt_50','abs_200_400')}
 (O/'SPATIAL_CONTRAST_PROTOCOL.json').write_text(json.dumps({'contrasts':contrasts,'min_evaluable_bins':20,'definition_time':'Fixed before inspecting contrast results','meaning':'Within-section descriptive contrasts, not CRC-vs-NAT or independent patient repetitions','regional_basis':'Author tumor Periphery labels, independent of communication and expression'},indent=2))
 for patient in ['P1CRC','P2CRC','P5CRC']:
  g=read(O/'spatial'/f'{patient}_boundary_bins.tsv.gz');d=g.distance_um
  for ct in ['CAF','TAM']:
   g['fraction_'+ct]=g.cell_type.eq(ct).astype(float).where(g.cell_type.notna())
  for comparison in contrasts:
   if comparison=='tumor_side_vs_non_tumor_side_50um':a=d.ge(-50)&d.lt(0);b=d.ge(0)&d.lt(50)
   else:a=d.abs().lt(50);b=d.abs().ge(200)&d.abs().lt(400)
   for k in ['collagen_expression','core_matrisome_expression','fraction_CAF','fraction_TAM','spp1_tumor_near_score','spp1_cd8_near_score']:
    x=g.loc[a,k].dropna();y=g.loc[b,k].dropna();xm=x.mean() if len(x)>=20 else np.nan;ym=y.mean() if len(y)>=20 else np.nan
    rows.append(dict(patient=patient,comparison=comparison,feature=k,n_bins_A=int(a.sum()),n_bins_B=int(b.sum()),n_evaluable_A=len(x),n_evaluable_B=len(y),mean_A=xm,mean_B=ym,effect=float(bounded_effect([xm],[ym])[0])))
 save(pd.DataFrame(rows),O/'spatial_patient_contrasts.tsv')
 cat=read(O/'ligand_categories.tsv');q=cat[cat.family.isin(['Collagen','Other core matrisome'])]
 v=q.groupby(['patient','sender','receiver','condition','support'],as_index=False).agg(n_lr=('n_lr','sum'),score_sum=('score_sum','sum'),score_share=('score_share','sum'))
 v['score_mean']=v.score_sum/v.n_lr;v['family']='Core matrisome including collagen';save(v,O/'core_matrisome_total.tsv')
 z=cat[cat.sender.eq('Fibroblast')&cat.receiver.eq('Epithelial')&cat.support.eq('common')]
 z=pd.concat([z,v[v.sender.eq('Fibroblast')&v.receiver.eq('Epithelial')&v.support.eq('common')]],ignore_index=True)
 a=z[z.condition.eq('CRC')].drop(columns='condition');b=z[z.condition.eq('NAT')].drop(columns='condition');k=['patient','sender','receiver','support','family'];x=a.merge(b,on=k,how='outer',suffixes=('_CRC','_NAT'),validate='one_to_one')
 for key in ['score_sum','score_mean','score_share']:x['effect_'+key]=bounded_effect(x[key+'_CRC'],x[key+'_NAT'])
 save(x,O/'fibroblast_epithelial_matrisome_paired.tsv')
 print('SPATIAL_AND_CORE_TOTAL_SUMMARIES_COMPLETE',flush=True)
if __name__=='__main__':run()
