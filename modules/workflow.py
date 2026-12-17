"""Shared data checks and repeat-level reporting."""
import json
from pathlib import Path
import numpy as np
import pandas as pd
import yaml
from crlm_lr.data.preprocess import preprocess_dataset
from crlm_lr.data.schema import save_canonical
from crlm_lr.data.splits import load_splits, get_fold_data

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT/'configs/datasets.yaml'
MODEL = ROOT/'configs/model_default.yaml'
OUT = ROOT/'output'
ARCHIVE = OUT/'published/main_model'
KEYS = list(yaml.safe_load(DATA.read_text('utf8'))['datasets'])
METRICS = ['auc','aupr','precision','recall','accuracy','f1']

def split_path(key):
    return ROOT/'input/splits'/key/'splits.npz'

def prepare(key, save=False):
    dataset = preprocess_dataset(key, DATA, ROOT)
    split = load_splits(split_path(key), dataset.dataset_sha256)
    if (split.n_repeats, split.n_folds) != (20,5):
        raise ValueError(key)
    if save:
        save_canonical(dataset, OUT/'processed'/key)
    return dataset, split

def evaluate(datasets, train=False):
    if train:
        records = []
        for key in KEYS:
            for repeat in range(20):
                for fold in range(5):
                    path = OUT/'runs'/key/'folds'/f'r{repeat:02d}_f{fold}.json'
                    obj = json.loads(path.read_text())
                    records.append(dict(dataset=key, repeat=repeat, fold=fold,
                        splits_sha256=obj['splits_sha256'], **obj['metrics']))
        folds = pd.DataFrame(records)
    else:
        folds = pd.read_csv(ARCHIVE/'fold_metrics.tsv', sep='\t')
    expected = pd.MultiIndex.from_product([KEYS,range(20),range(5)])
    actual = pd.MultiIndex.from_frame(folds[['dataset','repeat','fold']])
    if len(actual)!=400 or not actual.sort_values().equals(expected.sort_values()):
        raise ValueError('Missing or duplicated folds')
    if not folds[METRICS].apply(lambda col: col.between(0,1)).all().all():
        raise ValueError('Invalid metric')
    for row in folds.itertuples():
        ds, split = datasets[row.dataset]
        if row.splits_sha256 != split.splits_sha256:
            raise ValueError(row.dataset)
        test = get_fold_data(ds,split,row.repeat,row.fold)['test_outer_labels']
        if not train and (len(test),test.sum()) != (row.n_test,row.n_positive):
            raise ValueError('Test label mismatch')
    repeats = folds.groupby(['dataset','repeat'])[METRICS].mean().reset_index()
    summary = repeats.groupby('dataset')[METRICS].agg(['mean','std'])
    summary.columns = ['_'.join(k) for k in summary.columns]
    dest = OUT/('runs' if train else 'review')
    dest.mkdir(parents=True,exist_ok=True)
    for name,frame in [('fold_metrics',folds),('repeat_metrics',repeats),('summary',summary.reset_index())]:
        frame.to_csv(dest/f'{name}.tsv',sep='\t',index=False)
    return summary

