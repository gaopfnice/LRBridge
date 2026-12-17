"""Exact resource comparison from official 2025/2026 files; no model or Context rescreening."""
from pathlib import Path
import re,json,hashlib
import pandas as pd
from resource_entity_mapping import accession_entity,official_complex_entity
P=Path(__file__).resolve().parent;B=P.parent;O=Path((P/'current_run.txt').read_text().strip());N=P/'recent_database_audit';D=O/'recent_database_comparison';D.mkdir(exist_ok=True);F=N/'downloads'
def sha(f):return hashlib.sha256(Path(f).read_bytes()).hexdigest()
def rd(f):return pd.read_csv(f,sep='\t',dtype=str,keep_default_na=False)
u=rd(B/'data/raw/protein_annotations/uniprot_human_reviewed.tsv');assert u['Organism (ID)'].eq('9606').all();assert not u.Entry.duplicated().any();good=u['Gene Names (primary)'].ne('')&~u['Gene Names (primary)'].str.contains(r'[,&;\s]',regex=True);u.loc[~good,['Entry','Gene Names (primary)']].assign(reason='No unique primary human gene symbol; not guessed').to_csv(D/'uniprot_reference_exclusions.tsv',sep='\t',index=False);uid=dict(zip(u.loc[good,'Entry'],u.loc[good,'Gene Names (primary)']));genes=set(uid.values())
def entity(value):
 return accession_entity(value,uid)
sets={};source_rows=[];records=[];mapping=[]
def register(name,z,source,version,direction,role_scope):
 z=z.drop_duplicates(['ligand','receptor']).sort_values(['ligand','receptor']);z.to_csv(D/(name+'.tsv'),sep='\t',index=False);sets[name]=set(map(tuple,z[['ligand','receptor']].to_numpy()));source_rows.append({'resource':name,'source':str(source),'source_sha256':sha(source),'version_or_release':version,'direction_contract':direction,'scope':role_scope,'n_exact_pairs':len(z)})
a=pd.read_excel(F/'CCCdb_2025_Human.xlsx',dtype=str).fillna('');assert a.Species.eq('Human').all()
for i,r in a.iterrows():
 l=entity(r.ProteinA_UniProt_ID);rec=entity(r.ProteinB_UniProt_ID);mapping.append({'resource':'CCCdb_2025','row':i+2,'raw_A':r.ProteinA,'raw_A_accession':r.ProteinA_UniProt_ID,'raw_B':r.ProteinB,'raw_B_accession':r.ProteinB_UniProt_ID,'ligand_or_A_canonical':l,'receptor_or_B_canonical':rec,'mapped':bool(l and rec),'status':'EXACT_HUMAN_ACCESSIONS' if l and rec else 'MISSING_OR_UNRESOLVED_ID_NO_ALIAS_GUESS','direction':'ProteinA/ProteinB source order; biological ligand-receptor orientation not guaranteed'})
 if l and rec:records.append({'resource':'CCCdb_2025_ProteinA_B_ordered','ligand':l,'receptor':rec,'source_row':i+2,'reference':r.PMID,'source_gene_A':r.ProteinA,'source_gene_B':r.ProteinB})
cc=pd.DataFrame([r for r in records if r['resource']=='CCCdb_2025_ProteinA_B_ordered']);register('CCCdb_2025_ProteinA_B_ordered',cc[['ligand','receptor']],F/'CCCdb_2025_Human.xlsx','Zenodo16877264; 2025-08-14; NAR2026','SOURCE_COLUMN_ORDER_ONLY','Human CCC context records; not an independently verified directional LR truth set; physical recovery reported separately')
x=pd.read_excel(F/'LR_DB_2025_Supplementary_Data1.xlsx',dtype=str).fillna('');assert x.is_directed.eq('1').all()
rows=[]
for i,r in x.iterrows():
 l=entity(r.ligand_uniprot);rec=entity(r.receptor_uniprot);mapping.append({'resource':'LR_DB_2025','row':i+2,'raw_A':r.ligand,'raw_A_accession':r.ligand_uniprot,'raw_B':r.receptor,'raw_B_accession':r.receptor_uniprot,'ligand_or_A_canonical':l,'receptor_or_B_canonical':rec,'mapped':bool(l and rec),'status':'EXACT_HUMAN_ACCESSIONS_COMPLETE_COMPLEX' if l and rec else 'UNRESOLVED_ACCESSION_NO_ORTHOLOGY_GUESS','direction':'Source ligand->receptor; labels are mouse-style, identities resolved only by supplied human UniProt IDs'})
 if l and rec:
  rows.append({'ligand':l,'receptor':rec});records.append({'resource':'LR_DB_2025_human_accession_resolved','ligand':l,'receptor':rec,'source_row':i+2,'reference':r.references,'source_gene_A':r.ligand,'source_gene_B':r.receptor})
register('LR_DB_2025_human_accession_resolved',pd.DataFrame(rows),F/'LR_DB_2025_Supplementary_Data1.xlsx','NatCommun2026;10.1038/s41467-025-68059-8;SupplementaryData1','LIGAND_TO_RECEPTOR','Full database, not brain-filtered subset; published accession-based mapping only; complete complexes retained, no mouse-symbol uppercasing')
cellhub=N/'cellhub_human_interactions.tsv'
if cellhub.exists():
 z=rd(cellhub);complexes=rd(N/'cellhub_human_complexes.tsv');complexmap={r[0]:'&'.join(sorted({str(v) for v in r[1:] if str(v)})) for r in complexes.itertuples(index=False,name=None)}
 def resolve(v):
  return official_complex_entity(v,complexmap,genes)
 mapped=[]
 for i,r in z.iterrows():
  l=resolve(r.ligand);rec=resolve(r.receptor);mapping.append({'resource':'CellHubDB_2_1_2','row':i+2,'raw_A':r.ligand,'raw_B':r.receptor,'ligand_or_A_canonical':l,'receptor_or_B_canonical':rec,'mapped':bool(l and rec),'status':'OFFICIAL_COMPLEX_COMPOSITION' if l and rec else 'UNRESOLVED_GENE_OR_COMPLEX','direction':'Published CellChat-format ligand/receptor roles; integrated provenance retained'})
  if l and rec:
   row={'ligand':l,'receptor':rec,'confidence_tier':r.confidence_tier,'role_corroborated':r.role_corroborated,'predicted_only':r.predicted_only,'sources':r.sources,'curated_sources':r.curated_sources};mapped.append(row);records.append({'resource':'CellHubDB_2_1_2_human_all_mapped','ligand':l,'receptor':rec,'source_row':i+2,'reference':r.evidence,'sources':r.sources,'confidence_tier':r.confidence_tier})
 z=pd.DataFrame(mapped);src=F/'CellHubDB_2.1.2.rds'
 register('CellHubDB_2_1_2_human_all_mapped',z[['ligand','receptor']],src,'Zenodo24283592;2026-11-16;v2.1.2','PUBLISHED_LIGAND_RECEPTOR_ROLES_INTEGRATED','Exploratory full set, includes predicted-only records; not primary external experimental support')
 curated=z[z.confidence_tier.isin(['high','medium'])&z.predicted_only.str.lower().eq('false')]
 register('CellHubDB_2_1_2_human_curated',curated[['ligand','receptor']],src,'Zenodo24283592;2026-11-16;v2.1.2','PUBLISHED_LIGAND_RECEPTOR_ROLES_INTEGRATED','Source-curated tier high/medium only; not independent of ConnectomeDB/CellChat/CellPhoneDB/CellTalk')
 recommended=curated[curated.confidence_tier.eq('high')|(curated.confidence_tier.eq('medium')&curated.role_corroborated.str.lower().eq('true'))]
 register('CellHubDB_2_1_2_human_recommended',recommended[['ligand','receptor']],src,'Zenodo24283592;2026-11-16;v2.1.2','PUBLISHED_LIGAND_RECEPTOR_ROLES_INTEGRATED','Official recommended high plus role-corroborated medium; sensitivity, not independent replication')
pd.DataFrame(mapping).to_csv(D/'mapping_audit.tsv',sep='\t',index=False);pd.DataFrame(records).to_csv(D/'matched_source_records.tsv',sep='\t',index=False);pd.DataFrame(source_rows).to_csv(D/'resource_provenance.tsv',sep='\t',index=False)
K=set(map(tuple,rd(O/'resources/Known.tsv')[['ligand','receptor']].to_numpy()));pred=rd(O/'global_high_score.tsv');pred['score']=pd.to_numeric(pred.score);H=set(map(tuple,pred[['ligand','receptor']].to_numpy()));assert len(H)==887
base={f.stem:set(map(tuple,rd(f)[['ligand','receptor']].to_numpy())) for f in (O/'resources').glob('DB_*.tsv')};baseline=set().union(*base.values());original=H&baseline;assert len(original)==134
physical=lambda pairs:{tuple(sorted(p)) for p in pairs};rows=[];matrix=pred[[c for c in ['physical_pair_id','ligand','receptor','score'] if c in pred]].copy();strict=[]
for name,A in sets.items():
 hits=H&A;physical_hits=physical(H)&physical(A);is_directional=name!='CCCdb_2025_ProteinA_B_ordered';primary=is_directional and name not in ['CellHubDB_2_1_2_human_all_mapped','CellHubDB_2_1_2_human_recommended']
 rows.append({'resource':name,'resource_exact_pairs':len(A),'known_overlap':len(K&A),'prediction_ordered_overlap':len(hits),'prediction_fraction':len(hits)/len(H),'jaccard_vs_predictions':len(hits)/len(H|A),'additional_ordered_pairs_beyond_original_134':len(hits-original),'physical_unordered_prediction_overlap':len(physical_hits),'direction_contract_verified':is_directional,'include_in_primary_directional_union':primary})
 matrix[name]=[tuple(v) in A for v in matrix[['ligand','receptor']].to_numpy()]
 if primary:strict.append(name)
pd.DataFrame(rows).to_csv(D/'recent_resource_recovery_summary.tsv',sep='\t',index=False)
newset=set().union(*(sets[n] for n in strict));combined=H&(baseline|newset);matrix['original_seven_reference_support']=[tuple(v) in baseline for v in matrix[['ligand','receptor']].to_numpy()];matrix['recent_primary_directional_support']=[tuple(v) in newset for v in matrix[['ligand','receptor']].to_numpy()];matrix['combined_directional_support']=matrix.original_seven_reference_support|matrix.recent_primary_directional_support;matrix.to_csv(D/'prediction_887_recent_membership.tsv',sep='\t',index=False);matrix[matrix.combined_directional_support].to_csv(D/'combined_recovered_pairs.tsv',sep='\t',index=False)
mc=pd.DataFrame(mapping).groupby('resource').agg(source_rows=('mapped','size'),mapped_rows=('mapped','sum')).reset_index();mc['unresolved_rows']=mc.source_rows-mc.mapped_rows;mc.to_csv(D/'mapping_coverage.tsv',sep='\t',index=False)
summary={'status':'PASS','original_seven_unique_recovery':134,'recent_primary_directional_resources':strict,'recent_primary_directional_unique_recovery':len(H&newset),'additional_unique_beyond_original_seven':len(combined-original),'combined_unique_directional_recovery':len(combined),'CCCdb':'ProteinA/B ordered overlap and unordered physical overlap are supplementary, excluded from directional union without a stronger role contract','CellHub':'integrated resource, not independent evidence; full/predicted and recommended variants separate','candidate_scores_and_context_unchanged':True}
(P/'reports/recent_database_comparison_acceptance.json').write_text(json.dumps(summary,indent=2));print(pd.DataFrame(rows).to_string(index=False));print(json.dumps(summary),flush=True)
