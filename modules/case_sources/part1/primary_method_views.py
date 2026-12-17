"""Apply the user's explicitly post-hoc method subset to primary tables, preserving the audit originals."""
from pathlib import Path
import json
import pandas as pd
P=Path(__file__).resolve().parent;O=Path((P/'current_run.txt').read_text().strip());scope=json.loads((P/'analysis_scope.json').read_text());rule=scope['primary_method_filter'];excluded=set(rule['excluded_primary_methods']);allowed=set(rule['retained_methods'])|{'CRLM_'+v for v in ['Known','Expanded','Predicted','Context','ContextExpanded']};D=O/'primary_comparison';D.mkdir(exist_ok=True)
selection=pd.read_csv(P/'reports/main_method_selection.tsv',sep='\t');assert set(selection.loc[selection.median_LR_Jaccard.ge(.1),'b'])==set(rule['retained_methods']);counts={}
for f in (O/'case_comparison').glob('*.tsv'):
 x=pd.read_csv(f,sep='\t');mask=pd.Series(True,index=x.index)
 for col in ['a','b','method','other']:
  if col in x:mask &= ~x[col].isin(excluded)
 y=x[mask];y.to_csv(D/f.name,sep='\t',index=False);counts[f.name]={'audit_rows':len(x),'primary_rows':len(y)}
for name in ['reference_recovery.tsv','network_spatial_concordance.tsv']:
 x=pd.read_csv(O/'biology'/name,sep='\t');y=x[x.method.isin(allowed)];y.to_csv(D/name,sep='\t',index=False);counts[name]={'audit_rows':len(x),'primary_rows':len(y)}
for f in D.glob('*.tsv'):
 x=pd.read_csv(f,sep='\t')
 for col in ['a','b','method','other']:
  if col in x:assert not x[col].isin(excluded).any(),(f.name,col)
(P/'reports/primary_method_views_acceptance.json').write_text(json.dumps({'status':'PASS','rule':rule,'row_counts':counts,'audit_tables_unchanged':True,'tumor_rank_and_spatial_analyses_retained':True,'scientific_limit':'Subset selected after inspecting overlap; not evidence of superiority to all methods'},indent=2));print('PRIMARY_METHOD_VIEWS_PASS',len(allowed),len(excluded))
