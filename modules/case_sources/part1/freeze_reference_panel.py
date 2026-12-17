"""Freeze a source-reviewed CRC reference panel before any panel/spatial evaluation."""
from pathlib import Path
import json,time,hashlib
import pandas as pd
P=Path(__file__).resolve().parent;O=Path((P/'current_run.txt').read_text().strip());D=O/'reference_panel';D.mkdir(exist_ok=True)
assert not (O/'biology/reference_recovery.tsv').exists()
assert not list((O/'biology').glob('pair_spatial_*.tsv'))
rows=[]
def add(s,r,l,rec,ref,url,ev,note,scope):
    rows.append(dict(sender=s,receiver=r,ligand=l,receptor=rec,reference_id=ref,source_url=url,evidence_type=ev,reviewed='TRUE',review_note=note,scope=scope,not_binding_ground_truth='TRUE'))
add('CAF','Tumor','HGF','MET','10.1186/s12935-019-0914-y','https://link.springer.com/article/10.1186/s12935-019-0914-y','receptor_dependent','CRC-derived CAF conditioned medium; anti-HGF and c-MET inhibitor SU11274 reduced MET/AKT activation, adhesion and migration (Fig 4).','human_CRC_primary_CAF_and_cell_lines')
add('CAF','Tumor','CXCL12','CXCR4','10.3390/cells13161334','https://www.mdpi.com/2073-4409/13/16/1334','receptor_dependent','Patient CAF-derived SDF-1 promoted CRC invasion/stemness; AMD3100 reversed phenotypes (Figs 2-5). SDF-1 is CXCL12.','human_CRC_CAF_and_HT29_HCT116')
add('TAM','CD8_T','SPP1','CD44','10.1186/s43556-026-00581-7','https://link.springer.com/article/10.1186/s43556-026-00581-7','context_only','Fig 3: SPP1 macrophage perturbation/co-culture and CD44/CD8/CD68 mIHC; CD44-specific blockade was not established in the inspected results. Not receptor-specific proof.','CRC_liver_metastasis_human_spatial_mouse_function')
for lig in ['CXCL9','CXCL10','CXCL11']:
    for rec in ['CD8_T','CD4_T']:
        add('Tumor',rec,lig,'CXCR3','10.1016/j.cell.2021.08.003','https://pmc.ncbi.nlm.nih.gov/articles/PMC8772395/','context_only','Figs 2/7: malignant CXCR3-ligand programs near activated CXCL13-positive CD4/CD8 T cells. Coarse T-cell subset projection; not proof of every individual ligand/subset interaction.','primary_human_CRC_expression_spatial_coarse_subset_projection')
z=pd.DataFrame(rows);path=D/'crc_reference_panel.tsv';assert not path.exists();z.to_csv(path,sep='\t',index=False)
audit=[dict(axis='CD274-PDCD1',status='NOT_INCLUDED_DIRECTION_UNRESOLVED',reference_id='PMID:30228206',source_url='https://pubmed.ncbi.nlm.nih.gov/30228206/',reason='Original work supports mesenchymal stromal-cell PD-L1/CD8 effects; inspected material does not justify equating this population with our CAF label or defining Tumor as sender.'),dict(axis='TGFB1-TGFBR1&TGFBR2',status='NOT_INCLUDED_DIRECTION_UNRESOLVED',reference_id='PMID:29443964;10.1038/nature25492',source_url='https://www.nature.com/articles/nature25492',reason='Primary abstract supports stromal TGF-beta-mediated immune exclusion; full text access failed and does not establish a unique ligand isoform, sender and receiver combination. Preserve full receptor complex; never decompose to monomers.'),dict(axis='SPP1-CD44 TAM-CAF',status='NOT_INCLUDED_UNSUPPORTED_DIRECTION',reference_id='10.1038/s41467-022-29366-6',source_url='https://pmc.ncbi.nlm.nih.gov/articles/PMC8976074/',reason='SPP1 macrophage/CAF co-localization is not sufficient to assert this exact direction or pair. No assumption that CAF must rank first.')]
pd.DataFrame(audit).to_csv(D/'reference_panel_exclusions.tsv',sep='\t',index=False)
(P/'reports/reference_panel_frozen.json').write_text(json.dumps({'frozen_utc':time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime()),'sha256':hashlib.sha256(path.read_bytes()).hexdigest(),'n_directions':len(z),'n_axes':z[['ligand','receptor']].drop_duplicates().shape[0],'selection':'provided initial axes, original-source review before evaluating recovery/spatial outcomes','binding_truth':False,'unsupported_axes_recorded':True},indent=2))
print('Frozen',len(z),flush=True)
