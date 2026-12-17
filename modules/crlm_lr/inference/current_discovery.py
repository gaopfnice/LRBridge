"""Full10bag discovery with internal group calibration and physical-group OOB scoring."""
from pathlib import Path
from dataclasses import replace
import json,hashlib,time
import numpy as np,pandas as pd,torch
from crlm_lr.data.schema import load_canonical
from crlm_lr.data.strict_protocol import physical_pair_groups,EquivalentStratifiedGroupKFold
from crlm_lr.features.store import load_feature_bundle
from crlm_lr.training.trainer import prepare_model_inputs,fit_model,training_amp_dtype
from crlm_lr.inference.prescreen import compute_prescreen_scores,calibrate_prescreen_on_inner

def atomic_json(path,value):
    tmp=path.with_suffix('.tmp');tmp.write_text(json.dumps(value,indent=2,allow_nan=False));tmp.replace(path)

def run_discovery(dataset,features,cfg,out,device,n_bags=10,seed=3026,score_batch=128,target_prescreen_recall=.98):
    out=Path(out);out.mkdir(parents=True,exist_ok=True)
    from crlm_lr.training.cv_runner import feature_bundle_sha256
    identity=dict(dataset_sha256=dataset.dataset_sha256,features_sha256=feature_bundle_sha256(features),cfg=cfg,n_bags=n_bags,seed=seed,target_prescreen_recall=target_prescreen_recall,protocol='physical_group_oob_internal_calibration_v1')
    manifest=out/'run_meta.json'
    if manifest.exists() and json.loads(manifest.read_text())!=identity:raise ValueError('discovery resume identity mismatch')
    atomic_json(manifest,identity)
    positive=dataset.positive_pairs;nl=len(dataset.ligand_ids);nr=len(dataset.receptor_ids)
    grid=np.ones((nl,nr),bool);grid[tuple(positive.T)]=False;grid &= np.asarray(dataset.ligand_ids)[:,None]!=np.asarray(dataset.receptor_ids)[None,:]
    candidates=np.argwhere(grid).astype(np.int64);groups=physical_pair_groups(dataset,candidates);known=physical_pair_groups(dataset,positive);aliases=np.isin(groups,known)
    eligible=np.flatnonzero(~aliases);unique_groups,first=np.unique(groups[eligible],return_index=True);representatives=eligible[first]
    if len(representatives)<len(positive):raise ValueError('not enough distinct nonalias working negatives')
    bags=np.stack([np.random.default_rng(seed+i).choice(representatives,len(positive),False) for i in range(n_bags)])
    np.savez_compressed(out/'bag_assignments.npz',unlabeled_pairs=candidates,bag_neg_indices=bags,bag_seeds=np.arange(seed,seed+n_bags),dataset_sha256=np.array(dataset.dataset_sha256))
    sums={k:np.zeros(len(candidates),np.float64) for k in ['final','seq','graph']};counts=np.zeros(len(candidates),np.int64);amp=training_amp_dtype(device,cfg['training']);calibration=None
    for bag,negative_indices in enumerate(bags):
        stem=f'bag{bag:02d}';prediction=out/(stem+'_preds.npz');record=out/(stem+'.json')
        pairs=np.concatenate([positive,candidates[negative_indices]]);labels=np.repeat(np.array([1,0],dtype=np.int64),len(positive));pairgroups=physical_pair_groups(dataset,pairs)
        split=EquivalentStratifiedGroupKFold(n_splits=10,shuffle=True,random_state=seed+bag)
        tr,va=next(split.split(pairs,labels,pairgroups));ref=pairs[tr][labels[tr]==1];held=pairs[va][labels[va]==1]
        if bag==0:calibration=calibrate_prescreen_on_inner(features,ref,held,target_prescreen_recall,dataset=dataset)
        oob=~np.isin(groups,groups[negative_indices]);indices=np.flatnonzero(oob)
        if record.exists() and prediction.exists():
            with np.load(prediction,allow_pickle=False) as z:
                np.testing.assert_array_equal(z['indices'],indices)
                for k in sums:sums[k][indices]+=z[k]
            counts[indices]+=1;continue
        atomic_json(out/'progress.json',dict(stage='training_bag',bag=bag+1,completed_bags=bag,n_bags=n_bags,updated=time.time()))
        inner_inputs=prepare_model_inputs(features,cfg,device,pairs[tr]);inner_graph=inner_inputs.graph.with_interactions(ref)
        inner,best,score=fit_model(replace(inner_inputs,graph=inner_graph),pairs[tr],labels[tr],cfg,seed+bag,cfg['training']['epochs'],amp,validation=(pairs[va],labels[va]))
        outer_inputs=prepare_model_inputs(features,cfg,device,pairs);outer_graph=outer_inputs.graph.with_interactions(positive)
        epochs=max(best,cfg['training'].get('min_refit_epochs',4))
        outer,_,_=fit_model(replace(outer_inputs,graph=outer_graph),pairs,labels,cfg,seed+bag+10000,epochs,amp)
        if inner.fusion is not None:outer.fusion.load_state_dict(inner.fusion.state_dict())
        del inner,inner_inputs,inner_graph
        query=torch.tensor(candidates[indices],device=device,dtype=torch.long)
        logits=outer.predict_logits(outer_inputs.ligand,outer_inputs.receptor,query,outer_graph,outer_inputs.residues,score_batch,amp)
        if not all(name+'_logit' in logits for name in ['final','seq','graph']):raise ValueError('full discovery requires both original model branches')
        values={name:logits[name+'_logit'].sigmoid().numpy() for name in ['final','seq','graph']}
        tmp=prediction.with_suffix('.tmp')
        with tmp.open('wb') as stream:np.savez_compressed(stream,indices=indices,**values)
        tmp.replace(prediction)
        atomic_json(record,dict(seed=seed+bag,selected_epoch=best,refit_epochs=epochs,best_inner_score=score,all_known_positive_rows=len(positive),working_negatives=len(negative_indices),physical_group_oob=True,score_batch=score_batch,preprocessing_audit=outer_inputs.preprocessing_audit,finished=time.time()))
        for name in sums:sums[name][indices]+=values[name]
        counts[indices]+=1;del outer,outer_inputs,outer_graph,logits,query
        torch.cuda.empty_cache()
    if (counts==0).any():raise RuntimeError('zero physical-group OOB coverage')
    support=compute_prescreen_scores(features.ligand_global,features.receptor_global,positive)['pair_support'][tuple(candidates.T)]
    l,r=candidates.T;frame=pd.DataFrame(dict(ligand_idx=l,receptor_idx=r,ligand_id=np.asarray(dataset.ligand_ids)[l],receptor_id=np.asarray(dataset.receptor_ids)[r],ligand_gene=np.asarray(dataset.ligand_genes)[l],receptor_gene=np.asarray(dataset.receptor_genes)[r],final_score=sums['final']/counts,seq_score=sums['seq']/counts,graph_score=sums['graph']/counts,oob_model_count=counts,prescreen_score=support,passed_prescreen=support.astype(np.float64)>=calibration['threshold'],is_seq_alias_of_known_pos=aliases))
    frame=frame.sort_values('final_score',ascending=False,kind='stable').reset_index(drop=True);frame.insert(0,'rank',np.arange(1,len(frame)+1));frame.to_csv(out/'candidates_all_oob_ranked.csv',index=False)
    filtered=frame.loc[frame.passed_prescreen].copy();filtered['rank_all']=filtered['rank'];filtered['rank']=np.arange(1,len(filtered)+1)
    filtered.to_csv(out/'candidates_prescreened_ranked.csv',index=False)
    atomic_json(out/'prescreen_calibration.json',calibration)
    atomic_json(out/'summary.json',dict(stage='complete',dataset_sha256=dataset.dataset_sha256,n_bags=n_bags,n_scored=len(frame),n_known_sequence_aliases=int(aliases.sum()),n_known_positive_rows=len(positive),all_matrix_zero_candidates_except_original_ID_self_exclusions_scored=True,score_interpretation='Out-of-bag candidate priority score, not calibrated experimental interaction probability.',finished=time.time()))
    atomic_json(out/'progress.json',dict(stage='complete',completed_bags=n_bags,n_bags=n_bags,n_scored=len(frame)))
    summary=json.loads((out/'summary.json').read_text());summary.update(dataset_key=dataset.dataset_name,extractor_name=features.extractor_name,n_unlabeled=len(candidates),n_passed_prescreen=int(frame.passed_prescreen.sum()),prescreen_threshold=calibration['threshold'],cfg=cfg,selected_epochs=[json.loads((out/f'bag{i:02d}.json').read_text())['selected_epoch'] for i in range(n_bags)])
    atomic_json(out/'discovery_summary.json',summary)
    return summary
