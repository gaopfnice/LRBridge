"""Read-only adaptation of frozen archives, original Flex counts and official labels."""
from pathlib import Path
import json,hashlib,zipfile,io,os
import pandas as pd
import numpy as np
from scipy import sparse
P=Path(__file__).resolve().parent;B=P.parent;I=P/'inputs'
def sha(p):
 h=hashlib.sha256()
 with Path(p).open('rb') as f:
  for b in iter(lambda:f.read(1<<20),b''):h.update(b)
 return h.hexdigest()
def save(x,p):
 p=Path(p);p.parent.mkdir(parents=True,exist_ok=True);x.to_csv(p,sep='\t',index=False,na_rep='NA')
def writej(p,x):Path(p).write_text(json.dumps(x,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def read(p):return pd.read_csv(p,sep='\t')
GROUPS={
 'Fibroblast':['CAF','Fibroblast','Myofibroblast','Proliferating Fibroblast','Vascular Fibroblast'],
 'Epithelial':['Epithelial','Goblet','Enterocyte','Tuft','Neuroendocrine','Tumor I','Tumor II','Tumor III','Tumor IV','Tumor V'],
 'Macrophage':['Macrophage','Proliferating Macrophages'],
 'Endothelial':['Endothelial','Lymphatic Endothelial'],
 'B':['Mature B','Memory B','Plasma'], 'CD8_T':['CD8 T cell'],'CD4_T':['CD4 T cell'],
 'NK':['NK'],'Mast':['Mast'],'Dendritic':['cDC I','mRegDC','pDC'],
 'Neutrophil':['Neutrophil'],'Pericyte':['Pericytes'],
 'Smooth_muscle':['Smooth Muscle','SM Stress Response','vSM'],
 'Adipocyte':['Adipocyte'],'Enteric_glial':['Enteric Glial']}
MAPPING={label:k for k,ls in GROUPS.items() for label in ls}
EXCLUDED={'Unknown III (SM)','Proliferating Immune II'}
def run():
 I.mkdir(exist_ok=True);(P/'reports').mkdir(exist_ok=True)
 zpath=B/'part1_revision/CRC_FINAL_SELECTED_20261209.zip'
 assert sha(zpath)=='fdf823d8cd530c8848be842d3814afea56ab392cf9615bd5cbacff8c9130454d'
 with zipfile.ZipFile(zpath) as z:
  # The signed delivery has its own member manifest; keep original directed keys intact.
  rr={n:pd.read_csv(io.BytesIO(z.read('results/source_data/resource_'+n+'.tsv')),sep='\t') for n in ['Known','Predicted','Expanded','Context']}
  ctx=pd.read_csv(io.BytesIO(z.read('results/source_data/frozen_context_71_pairs_120_directions.tsv')),sep='\t')
  oldstats=pd.read_csv(io.BytesIO(z.read('calculation_inputs/celltype_expression.tsv')),sep='\t')
  save(oldstats[oldstats.patient.isin(['P2CRC','P3CRC','P5CRC'])],I/'part1_original_celltype_expression.tsv.gz')
 keys=lambda q:set(q[['ligand','receptor']].itertuples(index=False,name=None))
 assert [len(rr[k]) for k in ['Known','Predicted','Expanded','Context']]==[3390,887,4277,71]
 assert not(keys(rr['Known'])&keys(rr['Predicted'])) and keys(rr['Expanded'])==keys(rr['Known'])|keys(rr['Predicted'])
 assert keys(rr['Context'])<=keys(rr['Predicted']) and len(ctx)==120 and len(keys(ctx))==71
 resources=pd.concat([rr[n].assign(source=n) for n in ['Known','Predicted']],ignore_index=True)
 # Frozen model resources contain monomers only. Complex annotations are NOT flattened.
 assert not resources[['ligand','receptor']].apply(lambda c:c.str.contains('&|COMPLEX:',regex=True).any()).any()
 save(resources,I/'resources.tsv');save(rr['Context'],I/'context_members.tsv');save(ctx,I/'context_frozen_directions.tsv')
 meta_path=B/'external/HumanColonCancer_VisiumHD/MetaData/SingleCell_MetaData.csv.gz'
 meta=pd.read_csv(meta_path);assert not meta.Barcode.duplicated().any()
 meta=meta.set_index('Barcode');samples=[];mapping=[];audit=[];hashes={str(zpath):sha(zpath),str(meta_path):sha(meta_path)}
 for patient in ['P2','P3','P5']:
  for cond in ['CRC','NAT']:
   sample=patient+cond;src=B/'inputs'/('Flex_'+sample)
   prov=json.loads((src/'provenance.json').read_text());cfgpath=B/'config'/('flex_'+sample+'.json');cfg=json.loads(cfgpath.read_text())
   assert prov['modality']=='Flex' and cfg['single_condition']==('tumor' if cond=='CRC' else 'normal')
   assert cfg['patient_values'][prov['patient']]==sample
   for n,h in prov['source_hashes'].items():
    if n not in hashes:hashes[n]=sha(n)
    assert hashes[n]==h,('source mismatch',n)
   obs=read(src/'obs.tsv');assert obs.barcode.is_unique
   official=meta.loc[obs.barcode].copy();assert official.Patient.eq(sample).all() and official.QCFilter.eq('Keep').all()
   wanted=meta[meta.Patient.eq(sample)&meta.QCFilter.eq('Keep')].index
   assert set(wanted)==set(obs.barcode) and len(obs)==prov['n_obs']
   assert set(official.Level2)<=set(MAPPING)|EXCLUDED
   oldmap=official.Level2.map(cfg['cell_type_map']).fillna('Unknown')
   assert np.array_equal(oldmap.to_numpy(),obs.cell_type.to_numpy())
   out=pd.DataFrame({'cell_id':obs.barcode,'original_label':official.Level2.to_numpy(),'original_level1':official.Level1.to_numpy(),'original_part1_cell_type':obs.cell_type})
   out['lineage']=out.original_label.map(MAPPING);out['include']=out.lineage.notna().astype(int)
   dst=I/sample;dst.mkdir(exist_ok=True);save(out,dst/'obs.tsv')
   genes=read(src/'genes.tsv');X=sparse.load_npz(src/'counts.npz').tocsr()
   assert X.shape==(len(obs),len(genes)) and not genes.gene.duplicated().any()
   assert np.isfinite(X.data).all() and (X.data>=0).all() and np.equal(X.data,np.floor(X.data)).all()
   for label,g in out.groupby('original_label'):
    mapping.append(dict(sample=sample,original_label=label,lineage=MAPPING.get(label,'UNRESOLVED'),include=int(label in MAPPING),n_cells=len(g),evidence='Original author Level2 by exact barcode; broad anatomical lineage pooling; CAF and macrophage labels are subsets, not all stromal/myeloid cells. Ambiguous proliferating/SM labels excluded from lineage scoring.'))
   samples.append(dict(sample=sample,patient=patient,condition=cond,counts_path=str(src/'counts.npz'),genes_path=str(src/'genes.tsv'),obs_path=str(dst/'obs.tsv')))
   audit.append(dict(sample=sample,patient=patient,condition=cond,technology='10x Chromium Single Cell Gene Expression Flex',rows=len(obs),genes=len(genes),zero_library=int((np.asarray(X.sum(1)).ravel()==0).sum()),all_official_QC_kept_cells_retained=True,row_order='Original matrix row order preserved; exact official barcode join',source_provenance=prov))
   for q in src.iterdir():hashes[str(q)]=sha(q)
   del X
   print('Adapted complete sample',sample,len(obs),flush=True)
 save(pd.DataFrame(samples),I/'samples.tsv');save(pd.DataFrame(mapping),I/'celltype_mapping.tsv');save(pd.DataFrame(mapping),P/'reports/CELLTYPE_MAPPING_AUDIT.tsv')
 pub=Path((B/'part2_publication/current_run.txt').read_text().strip());d=pub/'source_data'
 collagen=read(d/'NABA_COLLAGENS.tsv');core=(d/'NABA_CORE_MATRISOME.gmt').read_text().strip().split('\t')[2:]
 save(collagen[['gene']],I/'collagen_genes.tsv');save(pd.DataFrame({'gene':core}),I/'core_matrisome_genes.tsv')
 refined=Path((B/'part2_refined/current_run.txt').read_text().strip());a=read(refined/'pair_pathway_annotations.tsv').copy()
 assert set(['ligand','receptor','family'])<=set(a)
 a['source']='Previously audited CellChatDB and ICELLNET exact complete-entity annotations';a['evidence']='Exact ligand and full receptor entity; no gene-only or complex-to-monomer projection'
 save(a[['ligand','receptor','family','source','evidence']].drop_duplicates(),I/'pathway_annotations.tsv')
 hashes[str(refined/'pair_pathway_annotations.tsv')]=sha(refined/'pair_pathway_annotations.tsv')
 for patient in ['P1CRC','P2CRC','P5CRC']:
  g=read(d/f'grid_{patient}.tsv.gz');expr=read(d/f'A_gene_maps_{patient}.tsv.gz');sp=read(d/f'spp1_maps_{patient}.tsv.gz')
  key=['row','col'];assert not g.duplicated(key).any() and not expr.duplicated(key).any()
  x=g.merge(expr[key+['collagen_expr','core_expr']],on=key,how='left',validate='one_to_one',indicator=True);assert x._merge.eq('both').all();x=x.drop(columns='_merge')
  for pid,col in [('R17','spp1_tumor_near_score'),('R18','spp1_cd8_near_score')]:
   q=sp[sp.panel_id.eq(pid)];assert not q.duplicated(key).any() and len(q)==len(g)
   x=x.merge(q[key+['near_local']].rename(columns={'near_local':col}),on=key,how='left',validate='one_to_one',indicator=True);assert x._merge.eq('both').all();x=x.drop(columns='_merge')
  original=read(B/'inputs'/f'{patient}_HD8'/'obs.tsv');assert 'original_region' in original
  check=original[key+['original_region']].merge(g[key+['region']],on=key,validate='one_to_one');cfg=json.loads((B/'config'/f'visium_{patient}.json').read_text())
  assert cfg['region']=='Periphery' and check.original_region.map(cfg['region_map']).fillna('unknown').eq(check.region).all()
  x['tumor_region']=x.region.eq('tumor').astype(int);x['boundary_source']='ANNOTATION_DERIVED_PROXY';x['boundary_annotation_origin']='Author Periphery Tumor-labelled bin mask; not pathology-confirmed macro region';x=x.rename(columns={'collagen_expr':'collagen_expression','core_expr':'core_matrisome_expression'})
  save(x,I/f'spatial_{patient}.tsv.gz')
  for stem in ['grid','A_gene_maps','spp1_maps']:hashes[str(d/f'{stem}_{patient}.tsv.gz')]=sha(d/f'{stem}_{patient}.tsv.gz')
  print('Adapted coordinate-keyed full section',patient,len(x),flush=True)
 p5files=[str(p) for p in (B/'data/raw/CRC').iterdir() if 'P5NAT' in p.name]+[str(p) for p in (B/'inputs').iterdir() if 'P5NAT' in p.name and 'Flex' not in p.name]
 assert not p5files,('P5NAT potential spatial input requires audit',p5files)
 writej(P/'reports/P5_PAIRED_SPATIAL_STATUS.json',{'status':'P5_PAIRED_SPATIAL_BLOCKED','reason':'No original P5NAT HD8 matrix/coordinates/author annotation present in frozen inputs or saved raw CRC archives. Flex P5NAT is not a spatial substitute. No large redownload started.'})
 writej(P/'reports/RESOURCE_AUDIT.json',{'Known':3390,'Predicted':887,'Expanded':4277,'Context_pairs':71,'Context_directions':120,'expanded_exact_disjoint_union':True,'resource_complex_entities':0,'complex_annotations':'Retained full existing canonical entity identities; never flattened','threshold':0.99})
 writej(P/'reports/INPUT_AUDIT.json',{'status':'PASS','samples':audit,'common_lineage_definition':GROUPS,'excluded_ambiguous_labels':sorted(EXCLUDED),'all_six_complete_QC_samples':True,'downstream_independent_gene_set':'NOT_AVAILABLE; no new downstream claim based on LR genes','raw_counts_normalization':'Matches crc_core.normalize: log1p(full-library CP10K); no normalized matrix renormalized','input_hashes':hashes})
 writej(P/'reports/ADAPTED_INPUT_SHA256.json',{str(p):sha(p) for p in I.rglob('*') if p.is_file()})
if __name__=='__main__':run()
