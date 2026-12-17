"""Convert actual 10x filtered feature-barcode H5 + audited annotation table.
No inferred cell type, condition, barcode prefix or patient mapping.
"""
import argparse, json
from pathlib import Path
import h5py
import numpy as np
import pandas as pd
from scipy import sparse
from crc_core import require, atomic, dump, sha


def read10x(path):
    with h5py.File(path,'r') as h:
        m=h['matrix']; shape=tuple(m['shape'][:]); X=sparse.csc_matrix((m['data'][:],m['indices'][:],m['indptr'][:]),shape=shape).T.tocsr()
        decode=lambda x: np.array([v.decode() if isinstance(v,bytes) else str(v) for v in x])
        bc=decode(m['barcodes'][:]); gene=decode(m['features']['name'][:]); ids=decode(m['features']['id'][:]); ft=decode(m['features']['feature_type'][:])
    keep=ft=='Gene Expression'; X=X[:,keep]; gene=gene[keep]; ids=ids[keep]
    require(len(gene)==len(set(gene)),'Duplicate gene symbols: resolve explicitly by audited ID mapping before conversion')
    require(len(bc)==len(set(bc)),'Duplicate matrix barcodes'); return X,bc,gene,ids


def main():
    p=argparse.ArgumentParser(); p.add_argument('--h5',required=True); p.add_argument('--metadata',required=True); p.add_argument('--mapping',required=True); p.add_argument('--patient',required=True); p.add_argument('--condition',required=True); p.add_argument('--modality',choices=['Flex','VisiumHD8','Xenium'],required=True); p.add_argument('--out',required=True); a=p.parse_args()
    cfg=json.loads(Path(a.mapping).read_text()); X,bc,genes,ids=read10x(a.h5)
    meta=pd.read_parquet(a.metadata) if str(a.metadata).endswith('.parquet') else pd.read_csv(a.metadata,sep=cfg.get('sep',','),dtype=str,keep_default_na=False)
    for col in [cfg['barcode'],cfg['cell_type']]+list(cfg.get('filters',{})): require(col in meta,f'Missing metadata {col}')
    for col,allowed in cfg.get('filters',{}).items(): meta=meta[meta[col].astype(str).isin(list(map(str,allowed)))]
    if cfg.get('patient_column'):
        col=cfg['patient_column']; require(col in meta,'Missing patient column'); require(a.patient in cfg['patient_values'],'No audited patient mapping'); meta=meta[meta[col].astype(str)==str(cfg['patient_values'][a.patient])]
    else: require(cfg.get('single_patient')==a.patient,'Single-patient source identity must be explicitly attested')
    if cfg.get('condition_column'):
        col=cfg['condition_column']; require(a.condition in cfg['condition_values'],'Unknown condition map'); meta=meta[meta[col].astype(str).isin(list(map(str,cfg['condition_values'][a.condition])))]
    else: require(cfg.get('single_condition')==a.condition,'Condition must be explicitly attested; never infer from patient label')
    meta=meta.copy(); meta['barcode']=meta[cfg['barcode']].astype(str); require(meta.barcode.is_unique,'Duplicate metadata barcode after filtering')
    loc=pd.Series(np.arange(len(bc)),index=bc); require(meta.barcode.isin(loc.index).all(),'Annotation barcodes absent from H5: inspect unfiltered matrix / exact ID mapping')
    require(len(meta)>0,'No metadata rows match filters'); ii=loc.loc[meta.barcode].to_numpy(); X=X[ii]; out=Path(a.out); require(not out.exists(),'Refusing to overwrite prepared input'); out.mkdir(parents=True)
    obs=pd.DataFrame({'barcode':meta.barcode.to_numpy(),'cell_type':meta[cfg['cell_type']].astype(str).map(cfg['cell_type_map']).fillna('Unknown').to_numpy()})
    if a.modality=='VisiumHD8':
        # Keep ALL in-tissue bins, including reject and doublets, for tissue connectivity.
        require(cfg.get('class_column') in meta,'Explicit deconvolution class required'); cls=meta[cfg['class_column']].astype(str); obs['cell_type']=obs.cell_type.where(cls.isin(cfg['singlet_values']).to_numpy(),'Unknown'); obs['original_class']=cls.to_numpy()
        rc=obs.barcode.str.extract(r'^s_008um_(\d+)_(\d+)(?:-\d+)?$'); require(rc.notna().all().all(),'Not canonical 8um barcode grid; inspect real spatial positions rather than inventing conversion'); obs['row']=rc[0].astype(int); obs['col']=rc[1].astype(int)
        reg=meta[cfg['region']].astype(str); obs['region']=reg.map(cfg['region_map']).fillna('unknown').to_numpy(); obs['original_region']=reg.to_numpy()
        require(cfg.get('tissue_filter_verified') is True,'In-tissue filtering must be verified before conversion')
    if a.modality=='Xenium':
        require(cfg.get('coordinates_um_verified') is True,'Coordinate unit must be verified'); obs['x_um']=pd.to_numeric(meta[cfg['x_um']]).to_numpy(); obs['y_um']=pd.to_numeric(meta[cfg['y_um']]).to_numpy()
    atomic(obs,out/'obs.tsv'); atomic(pd.DataFrame({'gene':genes,'gene_id':ids}),out/'genes.tsv'); sparse.save_npz(out/'counts.npz',X)
    dump(dict(patient=a.patient,condition=a.condition,modality=a.modality,n_obs=len(obs),n_genes=len(genes),annotation_counts=obs.cell_type.value_counts().to_dict(),source_hashes={str(x):sha(x) for x in [a.h5,a.metadata,a.mapping]},matrix_rows_unselected=len(bc)-len(obs)),out/'provenance.json')

if __name__=='__main__': main()
