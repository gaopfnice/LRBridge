"""Part IV input adapters. Frozen Parts I-III are loaded read-only."""
from pathlib import Path
import importlib.util,json,hashlib,sys,os,datetime
import numpy as np
import pandas as pd
from prepare_part4 import read,save,sha256

P=Path(__file__).resolve().parent;B=P.parent;R=B.parent
def load(path,name):
    spec=importlib.util.spec_from_file_location(name,path);m=importlib.util.module_from_spec(spec);sys.modules[name]=m;spec.loader.exec_module(m);return m

def recover_pool():
    core=load(B/'crc_core.py','accepted_crc_core');cfg=json.loads((B/'config/analysis.json').read_text())
    raw=read(B/'inputs/candidates.tsv');known=read(B/'inputs/known.tsv');refs=read(B/'inputs/references.tsv')
    ranked=core.rank_candidates(raw,known,refs,cfg)
    pool=ranked[ranked.eligible_main&~ranked.in_reference&~ranked.in_D1].copy()
    assert pool.physical_pair_id.is_unique and not pool.duplicated(['ligand','receptor']).any()
    globalp=read(P/'inputs/predicted.tsv');targets=read(P/'inputs/frozen_targets.tsv')
    paircols=['ligand','receptor']
    global_ranked=ranked[ranked.eligible_main&ranked.score.ge(.99)].copy()
    assert set(global_ranked[paircols].itertuples(index=False,name=None))==set(globalp[paircols].itertuples(index=False,name=None))
    assert set(targets.physical_pair_id)<=set(pool.physical_pair_id)
    ann=read(B/'audit/protein_annotation_audit.tsv');identity=read(B/'audit/protein_identity_mapping.tsv')
    for role in ['ligand','receptor']:
        a=ann[ann.role==role].rename(columns={'index':role+'_idx','uniprot':role+'_accession','sequence_sha256':role+'_sequence_sha256'})
        pool=pool.merge(a[[role+'_idx',role+'_accession',role+'_sequence_sha256']],on=role+'_idx',validate='many_to_one')
        global_ranked=global_ranked.merge(a[[role+'_idx',role+'_accession',role+'_sequence_sha256']],on=role+'_idx',validate='many_to_one')
    assert pool[['ligand_accession','receptor_accession']].notna().all().all()
    save(pool,P/'inputs/strict_unknown_pool.tsv')
    save(global_ranked,P/'inputs/global_887_audited.tsv')
    protein=identity.merge(ann[['role','index','gene','uniprot','identity_status','location']],on=['role','index'],validate='one_to_one')
    needed=set(pool.ligand)|set(pool.receptor);save(protein[protein.gene.isin(needed)],P/'inputs/protein_sequences_audited.tsv')
    audit={'source':str(B/'inputs/candidates.tsv'),'source_sha256':sha256(B/'inputs/candidates.tsv'),'core_sha256':sha256(B/'crc_core.py'),'reference_sha256':sha256(B/'inputs/references.tsv'),'config_sha256':sha256(B/'config/analysis.json'),'n_source':len(raw),'n_strict_unknown':len(pool),'n_score_ge099':int(pool.score.ge(.99).sum()),'n_below099':int(pool.score.lt(.99).sum()),'n_below05':int(pool.score.lt(.5).sum()),'selection_uses_evaluation_expression':False}
    (P/'logs/STRICT_POOL_AUDIT.json').write_text(json.dumps(audit,indent=2));print(json.dumps(audit,indent=2),flush=True)

def freeze_hypotheses():
    from match_controls import run
    run(P/'inputs',P/'inputs')
    hs=read(P/'inputs/hypotheses.tsv');co=read(P/'inputs/controls.tsv');audit=read(P/'inputs/matching_audit.tsv')
    assert not co.duplicated(['target_id','group','physical_pair_id']).any()
    assert not co.duplicated(['target_id','physical_pair_id']).any()
    assert co.groupby(['target_id','group']).size().max()<=3
    save(co.groupby('physical_pair_id').agg(n_uses=('hypothesis_id','size'),n_targets=('target_id','nunique')).reset_index(),P/'results/control_reuse.tsv')
    freeze={'sha256':sha256(P/'inputs/hypotheses.tsv'),'timestamp_utc':datetime.datetime.now(datetime.timezone.utc).isoformat(),'groups':hs.group.value_counts().to_dict(),'matched_targets':audit[audit.n_matched>0].groupby('group').target_id.nunique().to_dict(),'no_common_support':int(audit.status.eq('NO_COMMON_SUPPORT').sum()),'matching_patients':['P3CRC','P4CRC'],'calipers':{'log2_degree':1,'log2_expression':1,'detection_abs':.10,'min_cells':20,'min_detection':.10},'target_score_min':.99,'G2_score_max_exclusive':.99,'G3_score_max_exclusive':.5}
    (P/'logs/HYPOTHESES_FROZEN.json').write_text(json.dumps(freeze,indent=2));print(json.dumps(freeze,indent=2),flush=True)
    queue=hs[['physical_pair_id','ligand','receptor']].drop_duplicates().sort_values('physical_pair_id').reset_index(drop=True)
    rng=np.random.default_rng(2027);queue=queue.iloc[rng.permutation(len(queue))].reset_index(drop=True);queue['review_id']=[f'R{i:04d}' for i in range(1,len(queue)+1)]
    save(queue[['review_id','physical_pair_id','ligand','receptor']],P/'inputs/evidence/review_queue.tsv')
    key=hs.merge(queue[['physical_pair_id','review_id']],on='physical_pair_id',validate='many_to_one');save(key,P/'inputs/evidence/review_group_key.tsv')
    save(pd.DataFrame({'gene':sorted(set(hs.ligand)|set(hs.receptor))}),P/'inputs/required_genes.tsv')
    print('BLINDED_PAIRS',len(queue),flush=True)

def original_expression():
    core=load(B/'part3_remodeling/core_part3.py','accepted_part3_core');samples=read(B/'part3_remodeling/inputs/samples.tsv');genes=read(P/'inputs/required_genes.tsv').gene.tolist();rows=[]
    for r in samples.itertuples():
        X,gn,obs=core.load_sample(r);stat,composition=core.expression_stats(X,gn,obs,genes)
        stat['patient']=r.patient;stat['condition']=r.condition;rows.append(stat)
        print('ORIGINAL_EXPRESSION',r.sample,len(stat),flush=True)
    q=pd.concat(rows,ignore_index=True)
    save(q,P/'inputs/original_expression.tsv.gz')
    from communication_part4 import score_all,paired
    hs=read(P/'inputs/hypotheses.tsv');scores=score_all(q,hs,'original');pair=paired(scores)
    old=read(P/'inputs/original_context_joined.tsv');old=old[['target_id','patient','score_CRC','score_NAT','paired_effect']]
    comparison=pair[pair.group.eq('G1')].merge(old,on=['target_id','patient'],validate='one_to_one',suffixes=('_new','_frozen'))
    assert len(comparison)==360
    for col in ['score_CRC','score_NAT','paired_effect']:
        assert np.allclose(comparison[col+'_new'],comparison[col+'_frozen'],rtol=1e-10,atol=1e-11,equal_nan=True),col
    save(comparison,P/'results/ORIGINAL_G1_REPRODUCTION.tsv')
    from communication_part4 import run
    run(P/'inputs',P/'inputs/original_expression.tsv.gz','original',P/'results')

if __name__=='__main__':
    import argparse
    ap=argparse.ArgumentParser();ap.add_argument('stage',choices=['pool','match','original']);a=ap.parse_args()
    {'pool':recover_pool,'match':freeze_hypotheses,'original':original_expression}[a.stage]()
