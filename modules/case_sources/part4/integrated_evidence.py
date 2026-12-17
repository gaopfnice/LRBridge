"""Honest partial-review integration: pending/blocked are never converted to negative evidence."""
from pathlib import Path
import json,hashlib
import numpy as np
import pandas as pd
from prepare_part4 import read,save
from molecular_evidence import summarize_review
P=Path(__file__).resolve().parent

def literature_snapshot():
 from molecular_evidence import literature_query
 q=read(P/'inputs/evidence/review_queue.tsv');a=read(P/'inputs/evidence/gene_aliases.tsv');am=a.groupby('gene').alias.apply(list).to_dict();rows=[];hits=[]
 for r in q.itertuples():
  query=literature_query(r.ligand,r.receptor,am.get(r.ligand,[]),am.get(r.receptor,[]));f=P/'results/literature/cache'/(hashlib.sha256(query.encode()).hexdigest()+'.json')
  z=json.loads(f.read_text()) if f.exists() else {'status':'PENDING_OR_RETRYING','results':[]}
  rows.append(dict(review_id=r.review_id,query=query,status=z['status'],hit_count=z.get('hit_count'),retrieved_records=len(z['results'])))
  for x in z['results']:hits.append(dict(review_id=r.review_id,pmid=x.get('pmid'),pmcid=x.get('pmcid'),doi=x.get('doi'),title=x.get('title'),year=x.get('pubYear'),abstract=x.get('abstractText'),record_id=x.get('id')))
 save(pd.DataFrame(rows),P/'results/literature/RETRIEVAL_SNAPSHOT.tsv');save(pd.DataFrame(hits),P/'results/literature/HITS_SNAPSHOT.tsv')
 return pd.DataFrame(rows)

def run():
 status=literature_snapshot();q=read(P/'inputs/evidence/review_queue.tsv');pairs=read(P/'inputs/evidence/uniform_resource_pairs.tsv').set_index('physical_pair_id');review=[]
 # A specific reviewed primary experiment is a record, not a claim that the entire
 # literature for this physical pair has been adjudicated. Every pair retains an
 # explicit outstanding comprehensive-review record.
 for r in q.itertuples():
  review.append(dict(review_id=r.review_id,evidence_type='PENDING',review_status='PENDING',independence_status='PENDING',identity_status='PENDING_CONSTRUCT_REVIEW',primary_publication_id='',experiment_id='',source_url='',evidence_description='Uniform search coverage is recorded separately. Retrieval/gene co-occurrence is not direct binding. Comprehensive construct-aware literature adjudication is incomplete.'))
  if (r.ligand,r.receptor)==('MDK','CD44'):
   review.append(dict(review_id=r.review_id,evidence_type='RECEPTOR_DEPENDENT_FUNCTION',review_status='REVIEWED',independence_status='INDEPENDENT_PAIR_LEVEL_ONLY',identity_status='GENE_LEVEL_COMPLEX_AUDITED_ISOFORM_UNRESOLVED',primary_publication_id='DOI:10.7150/thno.49547',experiment_id='Fig7_MD K_SFB_coIP_and_SuppFigS7H_CD44_SRGN_knockdown'.replace('MD K','MDK'),source_url='https://www.thno.org/v11p2722.htm',evidence_description='Human ESCC cells: recombinant MDK ERK response requires CD44 and SRGN; co-IP supports a SRGN/MDK/CD44 complex. SRGN chondroitin-sulfate GAGs participate. This is functional/complex evidence, not purified binary binding or CRC proof; CD44 isoform/glycoform remains unresolved.'))
  if (r.ligand,r.receptor)==('COL1A2','ITGA6'):
   review.append(dict(review_id=r.review_id,evidence_type='MOLECULAR_CONFLICT',review_status='REVIEWED',independence_status='INDEPENDENT_PAIR_LEVEL_ONLY',identity_status='INCOMPLETE_COLLAGEN_HETEROTRIMER_AND_INTEGRIN_HETERODIMER',primary_publication_id='PMID:1533398;PMID:16413178',experiment_id='Inherited_construct_specificity_audit',source_url='https://pubmed.ncbi.nlm.nih.gov/1533398/',evidence_description='Reused frozen Part II construct/specificity audit: COL1A2 alone does not define native collagen I; ITGA6 requires a beta partner. Laminin specificity versus collagen and the missing native complexes remain unresolved. Not a universal experimental declaration of no interaction.'))
 review_path=P/'results/evidence_reviewed.tsv'
 # A later adjudicator's reviewed records are authoritative and must not be
 # overwritten by this adapter's initial pending template on resume.
 rev=read(review_path) if review_path.exists() else pd.DataFrame(review)
 for r in q[q.ligand.eq('RSPO3')&q.receptor.eq('ZNRF3')].itertuples():
  for pmid,doi in [('24050775','10.1021/bi401090h'),('25504990','10.1124/mol.114.095133')]:
   if not ((rev.review_id==r.review_id)&(rev.primary_publication_id=='PMID:'+pmid)).any():
    record=dict(review_id=r.review_id,evidence_type='DIRECT_BINDING',review_status='ABSTRACT_SCREENED_FULLTEXT_PENDING',independence_status='INDEPENDENT_PAIR_LEVEL_ONLY',identity_status='HUMAN_PURIFIED_DOMAIN_CONSTRUCT_BOUNDARIES_PENDING',primary_publication_id='PMID:'+pmid,experiment_id='Purified_human_RSPO_Fu1_Fu2_ZNRF3_ECD_binding',source_url='https://doi.org/'+doi,evidence_description='Primary abstract explicitly reports purified human RSPO3/ZNRF3 domain binding or native complex formation. Full-text construct boundaries and final eligibility remain pending; do not convert a curated hit into completed A-grade adjudication.')
    rev=pd.concat([rev,pd.DataFrame([record])],ignore_index=True)
 save(rev,review_path)
 summarize_review(P/'inputs/evidence/review_queue.tsv',P/'results/evidence_reviewed.tsv',P/'results/molecular_summary.tsv')
 mol=read(P/'results/molecular_summary.tsv');identity=read(P/'results/PROTEIN_IDENTITY_AUDIT.tsv').set_index(['role','index']);rows=[]
 for r in mol.itertuples():
  p=pairs.loc[r.physical_pair_id];canonical=all(bool(identity.loc[(role,getattr(p,role+'_idx')),'approved_entity_identity']) for role in ['ligand','receptor'])
  flags=[]
  if r.ligand.startswith('COL'):flags.append('COLLAGEN_NATIVE_OLIGOMER_REVIEW_REQUIRED')
  if r.receptor.startswith('ITGA'):flags.append('INTEGRIN_BETA_PARTNER_REVIEW_REQUIRED')
  if r.receptor.startswith('ITGB'):flags.append('INTEGRIN_ALPHA_PARTNER_REVIEW_REQUIRED')
  if r.receptor=='CD44':flags.append('CD44_ISOFORM_GLYCOFORM_REVIEW_REQUIRED')
  if (r.ligand,r.receptor)==('MDK','CD44'):flags.append('SRGN_CS_GAG_COFACTOR_REQUIRED')
  rows.append(dict(physical_pair_id=r.physical_pair_id,canonical_entities_verified=canonical,identity_approved=False,construct_audit_status='PENDING_COMPLEX_AND_CONSTRUCT_REVIEW',construct_flags=';'.join(flags) or 'PRIMARY_CONSTRUCT_IDENTITY_REVIEW_REQUIRED'))
 identity_path=P/'inputs/evidence/construct_identity_review.tsv'
 if identity_path.exists():
  reviewed_identity=read(identity_path);assert reviewed_identity.physical_pair_id.is_unique
  for r in rows:
   a=reviewed_identity[reviewed_identity.physical_pair_id.eq(r['physical_pair_id'])]
   if len(a) and bool(a.iloc[0].identity_approved):
    assert a.iloc[0].review_status=='REVIEWED' and pd.notna(a.iloc[0].source_url)
    r.update(identity_approved=True,construct_audit_status='REVIEWED',construct_flags=str(a.iloc[0].construct_notes))
 else:
  template=pd.DataFrame(rows)[['physical_pair_id','identity_approved']];template['review_status']='PENDING';template['source_url']='';template['construct_notes']='';save(template,identity_path)
 mol=mol.merge(pd.DataFrame(rows),on='physical_pair_id',validate='one_to_one');save(mol,P/'results/molecular_summary.tsv')
 from prioritize import run as prioritize
 prioritize(P/'inputs',P/'results/molecular_summary.tsv',P/'results/external_replication.tsv',P/'results/prioritized_directions.tsv')
 z=read(P/'results/prioritized_directions.tsv');z['molecular_gate_status']=np.where(z.molecular_conflict,'UNRESOLVED_CONFLICT',np.where(z.review_complete&z.identity_approved,'REVIEWED','PENDING'))
 z['disease_gate_status']=np.select([z.frozen_direction.eq(0),z.n_paired_evaluable.lt(6),z.directional_replication],['NOT_EVALUABLE_NO_FROZEN_DIRECTION','NOT_EVALUABLE_LT6','SUPPORTED'],default='NOT_REPLICATED')
 z['spatial_gate_status']=np.where(z.n_spatial_evaluable.lt(2),'NOT_EVALUABLE',np.where(z.n_spatial_positive.ge(2),'SUPPORTED','NOT_SUPPORTED'))
 orig=read(P/'results/original_paired.tsv.gz');orig=orig[orig.group.eq('G1')].pivot(index='target_id',columns='patient',values='paired_effect').add_prefix('original_effect_')
 spatial=read(P/'results/spatial/G1_reused_360.tsv').pivot(index='target_id',columns='patient',values='effect').add_prefix('spatial_effect_')
 z=z.merge(orig,on='target_id',validate='one_to_one').merge(spatial,on='target_id',validate='one_to_one')
 for name in ['original','external']:
  bg=read(P/'results'/(name+'_matched.tsv'));bs=bg.groupby(['target_id','group']).agg(n_common=('status',lambda s:int(s.eq('OK').sum())),median_effect_difference=('raw_effect_difference','median')).unstack('group');bs.columns=[name+'_'+a+'_'+b for a,b in bs.columns];z=z.merge(bs,on='target_id',how='left',validate='one_to_one')
 sb=read(P/'results/spatial/SPATIAL_MATCHED_COMMON_RECEIVERS.tsv');bs=sb.groupby(['target_id','group']).candidate_minus_control.median().unstack().add_prefix('spatial_median_difference_');z=z.merge(bs,on='target_id',how='left',validate='one_to_one')
 save(z.sort_values('target_id'),P/'results/ALL_120_EVIDENCE.tsv')
 # Two-stage statuses ensure Tier 3 does not imply a negative binding result.
 save(z[z.tier.eq('Tier 3')][['target_id','ligand','receptor','molecular_gate_status','disease_gate_status','spatial_gate_status']],P/'results/TIER3_REASONS.tsv')
 print('INTEGRATED',len(z),z.tier.value_counts().to_dict(),'LITERATURE',status.status.value_counts().to_dict(),flush=True)
if __name__=='__main__':run()
