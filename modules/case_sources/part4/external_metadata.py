"""Map author-annotated cell subtypes; never infer lineage from candidate expression."""
from pathlib import Path
import json
import pandas as pd
from prepare_part4 import save
P=Path(__file__).resolve().parent
def run():
    root=P/'inputs/external/GSE132465';a=pd.read_csv(root/'GSE132465_GEO_processed_CRC_10X_cell_annotation.txt.gz',sep='\t')
    assert len(a)==63689 and a.Index.is_unique
    assert set(a.Class)=={'Tumor','Normal'}
    # Author Fig. 3 explicitly locates Myofibroblasts and Stromal 1/2/3 within
    # fibroblasts, and separates pericytes, smooth muscle and endothelial cells.
    # Author Fig. 4 explicitly names Pro-inflammatory, SPP1+ and Proliferating
    # groups as macrophages; cDC and Unknown remain distinct.
    direct={'Epithelial cells':'Epithelial','B cells':'B','Mast cells':'Mast'}
    sub={'Myofibroblasts':'Fibroblast','Stromal 1':'Fibroblast','Stromal 2':'Fibroblast','Stromal 3':'Fibroblast',
         'Tip-like ECs':'Endothelial','Stalk-like ECs':'Endothelial','Lymphatic ECs':'Endothelial','Proliferative ECs':'Endothelial',
         'Pericytes':'Pericyte','Smooth muscle cells':'Smooth_muscle','Enteric glial cells':'Glial',
         'CD4+ T cells':'CD4_T','Regulatory T cells':'CD4_T','T helper 17 cells':'CD4_T','T follicular helper cells':'CD4_T',
         'CD8+ T cells':'CD8_T','NK cells':'NK','gamma delta T cells':'Gamma_delta_T',
         'SPP1+':'Macrophage','Pro-inflammatory':'Macrophage','Proliferating':'Macrophage','cDC':'Dendritic'}
    lineage=[];approved=[];evidence=[]
    for r in a.itertuples():
        if r.Cell_type in direct:v=direct[r.Cell_type]
        elif r.Cell_subtype in sub:v=sub[r.Cell_subtype]
        elif r.Cell_subtype=='Unknown':v=None
        else:raise ValueError((r.Cell_type,r.Cell_subtype))
        lineage.append(v);approved.append(int(v is not None))
        evidence.append('GEO GSE132465 original Cell_type/Cell_subtype; Lee et al. 2020 doi:10.1038/s41588-020-0636-z; original Figs.3-5. Unknown annotations are unmapped, not renamed as macrophages or CD4/CD8 cells.')
    out=pd.DataFrame({'cell_id':a.Index,'patient':a.Patient,'condition':a.Class.map({'Tumor':'CRC','Normal':'NAT'}),'original_cell_type':a.Cell_type,'original_cell_subtype':a.Cell_subtype,'lineage':lineage,'include':approved,'mapping_evidence':evidence})
    assert out.loc[out.condition.eq('CRC'),'patient'].nunique()==23
    assert set(out.loc[out.condition.eq('NAT'),'patient'])=={f'SMC{i:02d}' for i in range(1,11)}
    save(out,P/'inputs/external_cell_metadata.tsv')
    summary=out.groupby(['original_cell_type','original_cell_subtype','lineage'],dropna=False).size().rename('n_cells').reset_index();save(summary,P/'results/EXTERNAL_CELLTYPE_MAPPING.tsv')
    (P/'logs/EXTERNAL_METADATA_AUDIT.json').write_text(json.dumps({'cells':len(out),'tumor_patients':23,'paired_patients':10,'unmapped_cells_retained_in_input':int(out.include.eq(0).sum()),'candidate_expression_used_for_annotation':False,'original_figures_3_4_visually_checked':True},indent=2))
    print('EXTERNAL_METADATA',len(out),summary.to_dict('records'),flush=True)
if __name__=='__main__':run()
