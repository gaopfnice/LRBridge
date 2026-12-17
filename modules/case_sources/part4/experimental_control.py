"""Real human EGF-EGFR biological assembly; explicitly a known positive control."""
from pathlib import Path
import os,sys,json,gzip,hashlib
P=Path(__file__).resolve().parent;sys.path.insert(0,str(P/'vendor'))
import pandas as pd
from Bio.PDB.MMCIF2Dict import MMCIF2Dict
from prepare_part4 import read,save,sha256
from retrieve_evidence import request

def run():
    root=P/'inputs/structures/positive_control';root.mkdir(parents=True,exist_ok=True)
    queried=json.loads((P/'inputs/structures/positive_control_query_ids.json').read_text());assert '1IVO' in queried
    # Deterministic control selection from the actual exact-accession query,
    # followed by explicit species, construct and biological-assembly review.
    assert '1IVO'==sorted(queried)[0]
    objects={}
    for section in ['entry/1IVO','polymer_entity/1IVO/1','polymer_entity/1IVO/2','assembly/1IVO/1']:
        raw=request('https://data.rcsb.org/rest/v1/core/'+section,root/(section.replace('/','_')+'.json'));assert raw is not None;objects[section]=json.loads(raw)
    for i,acc in [('1','P00533'),('2','P01133')]:
        obj=objects['polymer_entity/1IVO/'+i];assert obj['rcsb_polymer_entity_container_identifiers']['uniprot_ids']==[acc]
        assert all(z['ncbi_taxonomy_id']==9606 for z in obj['rcsb_entity_source_organism'])
    ass=objects['assembly/1IVO/1']['pdbx_struct_assembly'];assert ass['details']=='author_and_software_defined_assembly' and ass['oligomeric_count']==4
    f=root/'1IVO-assembly1.cif.gz';raw=request('https://files.rcsb.org/download/1IVO-assembly1.cif.gz',f);assert raw is not None
    cif=root/'1IVO-assembly1.cif';cif.write_bytes(gzip.decompress(raw));d=MMCIF2Dict(str(cif))
    ligand=objects['polymer_entity/1IVO/2']['rcsb_polymer_entity_container_identifiers']['auth_asym_ids'];receptor=objects['polymer_entity/1IVO/1']['rcsb_polymer_entity_container_identifiers']['auth_asym_ids']
    assert set(ligand).isdisjoint(receptor)
    audit={'job_id':'POS_EGF_EGFR','job_group':'POSITIVE_CONTROL','PDB_id':'1IVO','assembly_id':'1','selection':'Lexicographically first exact EGF/EGFR RCSB search result; then audited full biological assembly','biological_assembly_details':ass,'species':'Homo sapiens both entities','ligand_accession':'P01133','receptor_accession':'P00533','ligand_chains':ligand,'receptor_chains':receptor,'resolution_A':objects['entry/1IVO']['rcsb_entry_info']['resolution_combined'][0],'method':objects['entry/1IVO']['exptl'][0]['method'],'pmid':objects['entry/1IVO']['rcsb_entry_container_identifiers']['pubmed_id'],'sha256':sha256(cif),'interpretation':'Known positive experimental structure control; not a predicted CRC candidate, not independent model validation. No AF3 ipTM, pTM or PAE exists for this experimental structure.','modifications':'Deposited glycan atoms retained in mmCIF and overview; protein-only pairwise buried SASA excludes nonprotein hetero-residues.'}
    (root/'CONTROL_AUDIT.json').write_text(json.dumps(audit,indent=2))
    # Explicit residue mapping uses the RCSB SIFTS entity alignment and atom label/auth IDs.
    mappings=[]
    for entity,role,acc in [('1','receptor','P00533'),('2','ligand','P01133')]:
        obj=objects['polymer_entity/1IVO/'+entity];align=[z for z in obj['rcsb_polymer_entity_align'] if z['reference_database_accession']==acc and z['reference_database_name']=='UniProt'];assert len(align)==1
        spans=align[0]['aligned_regions'];index={}
        for a in spans:
            for j in range(a['length']):index[a['entity_beg_seq_id']+j]=a['ref_beg_seq_id']+j
        seen=set()
        for i,e in enumerate(d['_atom_site.label_entity_id']):
            if e!=entity or d['_atom_site.label_seq_id'][i] in ['.','?']:continue
            label=int(d['_atom_site.label_seq_id'][i]);chain=d['_atom_site.auth_asym_id'][i];auth=int(d['_atom_site.auth_seq_id'][i]);ins=d['_atom_site.pdbx_PDB_ins_code'][i];key=(chain,auth,ins)
            if key in seen:continue
            seen.add(key);assert label in index
            mappings.append(dict(job_id='POS_EGF_EGFR',role=role,chain=chain,auth_residue=auth,insertion='' if ins in ['?','.'] else ins,label_seq_id=label,accession=acc,uniprot_residue=index[label],resname=d['_atom_site.auth_comp_id'][i]))
    save(pd.DataFrame(mappings),P/'results/structures/RESIDUE_UNIPROT_MAPPING.tsv')
    manifest=pd.DataFrame([dict(job_id='POS_EGF_EGFR',job_group='POSITIVE_CONTROL',model_id='PDB_1IVO_assembly1',source_type='EXPERIMENTAL_PDB',seed='NA',cif_path=str(cif),summary_json='NA',confidence_json='NA',ligand_chains=','.join(ligand),receptor_chains=','.join(receptor),representative=1)])
    save(manifest,P/'results/structure_model_manifest.tsv')
    from structure_part4 import analyze_models
    analyze_models(P/'results/structure_model_manifest.tsv',P/'results/structures')
    print('EXPERIMENTAL_POSITIVE_CONTROL_ANALYZED',audit,flush=True)
if __name__=='__main__':run()
