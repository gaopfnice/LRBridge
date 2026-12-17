"""Official database/component mappings, preserving every subunit as one entity."""
from pathlib import Path
import json,zipfile,hashlib,inspect
import pandas as pd
import liana as li
from liana.resource._reassemble_complexes import _explode_complexes
P=Path(__file__).resolve().parent;B=P.parent;O=Path((P/'current_run.txt').read_text().strip())
rows=[]
def sha(p):return hashlib.sha256(Path(p).read_bytes()).hexdigest()
def add(method,raw,components,source):
    c='&'.join(sorted(set(str(v) for v in components if pd.notna(v) and str(v))))
    if c:
        for side in ['ligand','receptor']:rows.append(dict(method=method,side=side,raw_id=str(raw),canonical=c,source=source,reviewed='TRUE'))
db=B/'part1_reliability/native_resources/cellphonedb.zip'
with zipfile.ZipFile(db) as z:
    names={Path(n).name:n for n in z.namelist()}
    def rd(n):return pd.read_csv(z.open(names[n]))
    pr,ge,co,mu=[rd(n+'.csv') for n in ['protein_table','gene_table','complex_composition_table','multidata_table']]
    j=pr.merge(ge,left_on='id_protein',right_on='protein_id',validate='one_to_many')
    proteins=j.groupby('protein_multidata_id').hgnc_symbol.apply(lambda v:sorted(set(v.dropna())))
    mn=mu.set_index('id_multidata')['name'];source='CellPhoneDB v5.0.0; sha256:'+sha(db)
    unresolved=[]
    for mid,g in co.groupby('complex_multidata_id'):
        comps=[];ok=True
        for v in g.protein_multidata_id:
            a=proteins.get(v,[])
            if len(a)!=1:ok=False
            comps+=a
        if ok:add('Native_CellPhoneDB','complex:'+mn[mid],comps,source+'; complex_multidata_id='+str(mid))
        else:unresolved.append(dict(raw_id='complex:'+mn[mid],reason='ambiguous or missing official HGNC protein map'))
    pd.DataFrame(unresolved,columns=['raw_id','reason']).to_csv(O/'cpdb_unresolved_entities.tsv',sep='\t',index=False)
cc=P/'official_sources/CellChatDB/complex.tsv';x=pd.read_csv(cc,sep='\t',index_col=0,keep_default_na=False)
for raw,r in x.iterrows():add('Native_CellChat',raw,r.tolist(),'Official CellChatDB.human complex table; sha256:'+sha(cc))
resource=li.rs.select_resource('consensus');resource.to_csv(P/'official_sources/LIANA_consensus_resource.tsv',sep='\t',index=False)
# The same official function that LIANA's scoring pipeline uses. Exploded subunits
# are reassembled into one canonical entity; never counted as separate LR pairs.
exploded=_explode_complexes(resource.copy())
for side in ['ligand','receptor']:
    for raw,g in exploded.groupby(side+'_complex'):
        add('LIANA_consensus',raw,g[side].tolist(),'LIANA '+li.__version__+' official consensus/_explode_complexes; resource sha256:'+sha(P/'official_sources/LIANA_consensus_resource.tsv'))
m=pd.DataFrame(rows).drop_duplicates();assert not m.duplicated(['method','side','raw_id']).any();m.to_csv(O/'entity_mapping.tsv',sep='\t',index=False)
methods=[]
for method in li.mt.rank_aggregate.methods:
    methods.append({'method':method.method_name,'magnitude':method.magnitude,'specificity':method.specificity})
(P/'reports/official_entity_mapping.json').write_text(json.dumps({'status':'PASS','rows':len(m),'liana_version':li.__version__,'consensus_methods':methods,'official_explosion_source':inspect.getsource(_explode_complexes),'canonical_definition':'complete unique gene composition; stoichiometry not inferred; unresolved excluded from exact LR overlap but retained in native network'},indent=2))
print('Mapped',len(m),methods,flush=True)
