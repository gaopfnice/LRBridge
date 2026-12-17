import pandas as pd
from common import ROOT,read,save,write_json,sha256
def run():
 B=ROOT.parent;pairs=read(ROOT/'inputs/evidence/all_resource_pairs.tsv');ids=set(pairs.physical_pair_id);parts=[]
 for c in pd.read_csv(B/'audit/oob_checked/oob_membership_audit.tsv',sep='\t',chunksize=100000):parts.append(c[c.physical_pair_id.isin(ids)])
 membership=pd.concat(parts,ignore_index=True);exposure=read(B/'audit/oob_exports/exposures.tsv');exposure=exposure[exposure.physical_pair_id.isin(ids)];rows=[]
 for r in pairs.itertuples():
  m=membership[membership.physical_pair_id.eq(r.physical_pair_id)];e=exposure[exposure.physical_pair_id.eq(r.physical_pair_id)];eligible=m[m.eligible_verified.eq(True)];scoring=set(eligible.model_id);trained=set(e.model_id);roles=set(e.role)
  assert len(scoring)==r.oob_n,(r.physical_pair_id,len(scoring),r.oob_n)
  assert not scoring&trained and not any('positive' in str(x) for x in roles)
  rows.append(dict(physical_pair_id=r.physical_pair_id,ligand=r.ligand,receptor=r.receptor,n_scoring_members=len(scoring),scoring_members=';'.join(sorted(scoring)),other_training_members=';'.join(sorted(trained)),training_roles=';'.join(sorted(roles)),independence_scope='Exact pair excluded from its scoring members training exposures. Shared protein graph nodes remain; PLM pretraining exposure not audited.',status='EXACT_PAIR_OOB_VERIFIED'))
 save(pd.DataFrame(rows),ROOT/'results/evidence/expanded_training_exposure_audit.tsv');save(membership,ROOT/'results/evidence/expanded_scoring_membership.tsv.gz');save(exposure,ROOT/'results/evidence/expanded_training_exposures.tsv.gz');write_json({'status':'PASS','n_physical_pairs':len(rows),'source_manifest_sha256':sha256(ROOT/'inputs/evidence/all_resource_pairs.tsv'),'protein_node_inductive_claim':False},ROOT/'reports/EXPANDED_OOB_VALIDATION.json');print('EXPANDED_OOB_VERIFIED',len(rows),flush=True)
if __name__=='__main__':run()
