"""CRC analyses from frozen molecular, patient and section tables."""
from pathlib import Path
import json
import numpy as np
import pandas as pd
from scipy.spatial import cKDTree
from scipy.stats import binomtest, false_discovery_control

ROOT = Path(__file__).resolve().parent
DATA = ROOT/'input/case_study'
OUT = ROOT/'output/case_study'

def read(name):
    return pd.read_csv(DATA/name,sep='\t')

def save(name, df):
    df.to_csv(OUT/(name+'.tsv'),sep='\t',index=False)

def catalogue():
    pairs = read('supplement_2.tsv')
    resources = pairs.iloc[:,4:10]
    hits = resources.sum(axis=1)
    if not hits.equals(pairs.n_sources) or pairs.physical_pair_id.duplicated().any():
        raise ValueError('Invalid six-resource membership')
    save('database_overlap',resources.sum().rename('pairs').reset_index())
    save('predicted_pairs',pairs.sort_values('score',ascending=False))
    overlap = read('part1/actual_LR_overlap_vs_Expanded.tsv').query("scope=='all_LR'")
    ranking = read('part1/actual_network_concordance_vs_Expanded.tsv').query("scope=='network' and metric=='mean'")
    comparison = overlap.merge(ranking,on=['patient','a','b'])
    selected = comparison.groupby('b').jaccard.transform('median') >= .10
    save('methods',comparison[selected])
    for source,keys,value in [
        ('six_score_stability',['resource','scope','score'],'rho'),
        ('increment_71_vs_known_common_universe',['other','scope'],'delta_rho'),
        ('actual_tumor_ranks',['method','direction','partner'],'rank_mean')]:
        frame = read('part1/'+source+'.tsv')
        save(source,frame.groupby(keys)[value].median().reset_index())
    assays = read('part4/Shilts2022_selected_original_records.tsv')
    tested = assays[assays.physical_pair_id.isin(pairs.physical_pair_id) & assays.construct_compatible].copy()
    tested['context'] = tested.physical_pair_id.isin(read('supplement_3.tsv').physical_pair_id)
    save('binding',tested.groupby(['assay','context','label']).physical_pair_id.nunique().reset_index(name='pairs'))
    save('assay_records',tested)
    return int((hits>0).sum())

def biology():
    edges = read('part2/A_CAF_Tumor_LR.tsv')
    edges = edges[edges.patient.isin(['P1CRC','P2CRC','P5CRC'])]
    for field in ['ligand_class','origin']:
        totals = edges.groupby(['patient',field]).expression_product.sum().reset_index()
        totals['share'] = totals.expression_product / totals.groupby('patient').expression_product.transform('sum')
        save(field,totals)
    spatial = read('part2/B_whole_section_effects.tsv')
    spatial['contrast'] = (spatial.near_score-spatial.far_score)/(spatial.near_score+spatial.far_score)
    save('SPP1_CD44',spatial)
    panel = read('part2/C_reference_all_950.tsv')
    save('literature_panel',panel.groupby(['method','role','scope','status'],dropna=False).size().reset_index(name='n'))

def remodeling():
    net = read('part3/network_by_patient.tsv')
    net = net[(net.sender!=net.receiver)&(net.resource=='Expanded')]
    net['contrast'] = (net.crc_mean_common-net.nat_mean_common)/(net.crc_mean_common+net.nat_mean_common)
    wide = net.pivot(index=['sender','receiver'],columns='patient',values='contrast').dropna()
    wide['increase'] = wide.gt(0).sum(axis=1)
    save('paired_network',wide.reset_index())
    families = read('part3/pathway_contribution_paired.tsv')
    save('pathways',families.groupby(['sender','receiver','family']).effect_score_share.median().reset_index())
    save('paired_lr',read('part3/figure_lr_selection.tsv'))

def evidence():
    targets = read('supplement_3.tsv').set_index('target_id')
    donors = read('part4/external_paired.tsv.gz').query("group=='G1' and paired_status=='COMMON'")
    effects = donors.pivot(index='target_id',columns='patient',values='paired_effect').reindex(targets.index)
    signs = np.sign(effects).mul(targets.frozen_direction,axis=0)
    n = effects.count(axis=1)
    same = signs.gt(0).sum(axis=1)
    median = effects.median(axis=1)
    replicated = (n>=6)&(same>=.7*n)&(median*targets.frozen_direction>0)
    nonzero = effects.fillna(0).ne(0).sum(axis=1)
    tested = (nonzero>=6)&targets.frozen_direction.isin([-1,1])
    pvalues = [binomtest(int(same[i]),int(nonzero[i]),alternative='greater').pvalue for i in targets.index[tested]]
    targets.loc[tested,'adjusted_p'] = false_discovery_control(pvalues)
    sections = read('part1/context_spatial_all_360_observations.tsv')
    sections['delta'] = (sections.near_score-sections.far_score)/(sections.near_score+sections.far_score)
    keys = ['physical_pair_id','sender','receiver']
    counts = sections.assign(positive=sections.delta.gt(0)).groupby(keys).positive.sum()
    targets = targets.join(counts,on=keys)
    if not (targets.positive==targets.n_spatial_positive).all() or not (replicated==targets.directional_replication).all():
        raise ValueError('Tissue reconstruction disagrees with Supplementary Data 3')
    joint = targets[replicated & targets.positive.ge(2)]
    save('replication',targets.reset_index())
    save('joint_support',joint.reset_index())
    save('distance',pd.concat([read(f'part4/P{k}CRC_distance_profiles.tsv') for k in (1,2,5)]))
    for name in ['disease_matched_patient_summary','SPATIAL_MATCHED_PATIENT_SUMMARY']:
        table = read(f'part4/{name}.tsv')
        save(name,table)
    return len(joint),joint.physical_pair_id.nunique()

def structure():
    rows = []
    for file in sorted((DATA/'part4').glob('*.cif')):
        chains = {'L':[], 'R':[]}
        for line in file.read_text().splitlines():
            parts = line.split()
            if parts and parts[0]=='ATOM' and parts[2]!='H':
                chains[parts[9]].append((parts[7],list(map(float,parts[10:13]))))
        a,b = chains.values()
        trees = [cKDTree([xyz for _,xyz in chain]) for chain in (a,b)]
        contacts = {(a[i][0],b[j][0]) for i,indices in enumerate(trees[0].query_ball_tree(trees[1],4.0)) for j in indices}
        confidence = json.loads(file.with_name('confidence_'+file.stem+'.json').read_text())
        rows.append([file.stem,confidence['iptm'],len(contacts)])
    if len(rows)!=5:
        raise ValueError('Expected five Boltz-2 structures')
    save('RSPO3_ZNRF3',pd.DataFrame(rows,columns=['model','ipTM','contacts_4A']))

def main():
    OUT.mkdir(exist_ok=True,parents=True)
    matched = catalogue()
    biology()
    remodeling()
    directions,pairs = evidence()
    structure()
    print(f'{matched} catalogue matches | {directions} supported directions | {pairs} molecular pairs')

if __name__=='__main__':
    main()

