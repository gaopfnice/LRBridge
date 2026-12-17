import argparse
from pathlib import Path
import pandas as pd
import numpy as np
from scipy.io import mmwrite
from part1 import core,cfg_load,sample
p=argparse.ArgumentParser();p.add_argument('--base',type=Path,required=True);p.add_argument('--out',type=Path,required=True);p.add_argument('--patient',required=True);a=p.parse_args()
c=core(a.base);cfg=cfg_load(a.base);X,o,g=sample(a.base,c,a.patient);Y,lib=c.normalize(X);del X
n=o.loc[lib>0,'cell_type'].value_counts();keep=o.cell_type.isin([ct for ct in cfg['cell_types'] if n.get(ct,0)>=20]).to_numpy()&(lib>0)
folder=a.out/a.patient;folder.mkdir(parents=True,exist_ok=False);obs=o.loc[keep,['barcode','cell_type']].set_index('barcode');Y=Y[keep];mmwrite(folder/'logcounts.mtx',Y.T);pd.Series(g).to_csv(folder/'genes.tsv',index=False,header=False);obs.to_csv(folder/'meta.tsv',sep='\t');
# CellPhoneDB method 1 expects normalized non-log expression; preserve full library size.
import anndata as ad
Z=Y.copy();Z.data=np.expm1(Z.data);ad.AnnData(Z,obs=obs.copy(),var=pd.DataFrame(index=g)).write_h5ad(folder/'cp10k.h5ad',compression='gzip')
