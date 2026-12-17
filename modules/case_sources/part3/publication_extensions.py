"""Tissue-dominant publication panels using the accepted Part II grid primitives."""
from pathlib import Path
import importlib.util,json
import numpy as np,pandas as pd
import matplotlib.pyplot as plt
from matplotlib import colors
from matplotlib.collections import LineCollection
from matplotlib.lines import Line2D
from matplotlib.patches import FancyArrowPatch
P=Path(__file__).resolve().parent;B=P.parent
spec=importlib.util.spec_from_file_location('accepted_publication',P/'accepted_part2/publication.py');pub=importlib.util.module_from_spec(spec);spec.loader.exec_module(pub)
ABBR={'Fibroblast':'Fib','Epithelial':'Epi','Macrophage':'Mac','Endothelial':'End','CD8_T':'CD8','CD4_T':'CD4','B':'B','Dendritic':'DC','Neutrophil':'Neut','Pericyte':'Peri','Smooth_muscle':'SM','Adipocyte':'Adip','Enteric_glial':'Glia','Mast':'Mast','NK':'NK'}
CELL={**pub.CELL,'Fibroblast':'#008B88','Macrophage':'#864FA3','Epithelial':'#D86B49','Dendritic':'#7E8791','Neutrophil':'#9F9A5C','Pericyte':'#8F807B','Smooth_muscle':'#A8A38F','Adipocyte':'#C5B69E','Enteric_glial':'#688A93'}
def read(p):return pd.read_csv(p,sep='\t')
def initialize():return pub.configure()
def node_legend(f,nodes):
 f.legend(handles=[Line2D([],[],marker='o',ls='',color=CELL.get(n,'#9EA7AC'),label=ABBR.get(n,n)+': '+n.replace('_',' '),markersize=3) for n in nodes],ncol=3,fontsize=5.8,loc='lower center',bbox_to_anchor=(.5,.036),frameon=False,columnspacing=1)
def edges(g):
 xy=g[['row','col']].to_numpy(int);sh=tuple(xy.max(0)+1);present=np.zeros(sh,bool);t=np.zeros(sh,bool);present[xy[:,0],xy[:,1]]=True;t[xy[:,0],xy[:,1]]=g.tumor_region.eq(1)
 h=present[:,:-1]&present[:,1:]&(t[:,:-1]!=t[:,1:]);r,c=np.nonzero(h);v=[np.stack([np.c_[c*8+4,r*8-4],np.c_[c*8+4,r*8+4]],axis=1)]
 h=present[:-1,:]&present[1:,:]&(t[:-1,:]!=t[1:,:]);r,c=np.nonzero(h);v.append(np.stack([np.c_[c*8-4,r*8+4],np.c_[c*8+4,r*8+4]],axis=1));return np.concatenate(v)
def boundary_lines(ax,segments,color='#20262D',width=.18):ax.add_collection(LineCollection(segments,colors=color,linewidths=width,zorder=5,rasterized=False))
def spatial_tissue_page(pdf,out):
 pats=['P1CRC','P2CRC','P5CRC'];frames={p:read(out/'spatial'/f'{p}_boundary_bins.tsv.gz') for p in pats}
 norm={k:colors.Normalize(0,pub.vmax_shared([g[k].to_numpy() for g in frames.values()]),clip=True) for k in ['collagen_expression','core_matrisome_expression']};cmap=pub.cmap_seq('#AC4979');roi=[]
 f=pub.page('Tumor interfaces | tissue context and matrix expression',248)
 gs=f.add_gridspec(4,3,left=.18,right=.90,bottom=.10,top=.91,hspace=.30,wspace=.14)
 for i,p in enumerate(pats):
  g=frames[p];seg=edges(g);r=pub.roi_rule(g,np.where(np.isfinite(g.distance_um)&(abs(g.distance_um)<=4),1.,0.));assert r is not None
  roi.append({'patient':p,'row':r[0],'col':r[1],'tile_um':800,'rule':'Most internal-interface bins; tie row then col; independent of expression and communication'})
  ax=f.add_subplot(gs[0,i]);pub.setup_map(ax,g);pub.im_grid(ax,pub.grid_array(g,g.tumor_region),colors.ListedColormap(['#DDE7E6','#D86B49']),colors.Normalize(0,1));boundary_lines(ax,seg,width=.035)
  ax.add_patch(pub.Rectangle((r[1]*8-4,r[0]*8-4),800,800,fill=False,lw=1.8,ec='white',zorder=8));ax.add_patch(pub.Rectangle((r[1]*8-4,r[0]*8-4),800,800,fill=False,ls='--',lw=.75,ec='#2E6CAF',zorder=9));ax.set_title(p[:2],fontsize=8,fontweight='bold')
  for j,k in enumerate(['collagen_expression','core_matrisome_expression'],1):
   ax=f.add_subplot(gs[j,i]);pub.map_value(ax,g,g[k],norm[k],cmap)
  ax=f.add_subplot(gs[3,i]);pub.setup_map(ax,g,roi=r,scale=200)
  vals=np.full(len(g),np.nan)
  for j,k in enumerate(['CAF','Tumor','TAM']):vals[g.cell_type.eq(k)]=j
  pub.im_grid(ax,pub.grid_array(g,vals),colors.ListedColormap([pub.CELL[k] for k in ['CAF','Tumor','TAM']]),colors.BoundaryNorm(np.arange(4)-.5,3));boundary_lines(ax,seg,width=.12)
  # imshow must not reset the crop limits after reuse of the accepted grid helper.
  x0,x1,y1,y0=pub.bounds(g,r);ax.set(xlim=(x0,x1),ylim=(y1,y0),aspect='equal')
 for j,title in enumerate(['Tumor-label proxy\ninternal interface','Collagen\nexpression','Core ECM\nexpression','Interface detail\ncell labels']):
  pos=gs[j,0].get_position(f);f.text(.04,(pos.y0+pos.y1)/2,'abcd'[j],fontsize=9,fontweight='bold',va='center');f.text(.065,(pos.y0+pos.y1)/2,title,fontsize=6.8,va='center')
 for j,k in enumerate(['collagen_expression','core_matrisome_expression'],1):
  pos=gs[j,2].get_position(f);cbax=f.add_axes([.92,pos.y0+.12*pos.height,.01,.76*pos.height]);cb=f.colorbar(plt.cm.ScalarMappable(norm=norm[k],cmap=cmap),cax=cbax,extend='max');cb.ax.tick_params(labelsize=5.5);cb.set_label('Mean log1p(CP10K)',fontsize=6)
 f.legend(handles=[Line2D([],[],color=pub.CELL[k],marker='s',ls='',label=k,markersize=4) for k in ['CAF','Tumor','TAM']],loc='lower center',bbox_to_anchor=(.5,.059),frameon=False,ncol=3,fontsize=6.5)
 pub.foot(f,'ANNOTATION_DERIVED_PROXY from author Periphery labels; not a pathology-confirmed boundary. Shared expression scale per row.\nFull sections: 500 µm; fixed illustrative local tiles: 200 µm. No signal-based region selection or smoothing.')
 pdf.savefig(f,dpi=600);plt.close(f);pd.DataFrame(roi).to_csv(out/'spatial/figure_interface_roi.tsv',sep='\t',index=False)
def spatial_profiles_page(pdf,out):
 pats=['P1CRC','P2CRC','P5CRC'];z=pd.concat([read(out/'spatial'/f'{p}_distance_profiles.tsv') for p in pats]);f=pub.page('Tumor interfaces | distance-dependent tissue profiles',198)
 gs=f.add_gridspec(3,2,left=.14,right=.95,bottom=.13,top=.90,hspace=.55,wspace=.45)
 features=[('collagen_expression','Collagen expression'),('core_matrisome_expression','Core ECM expression'),('fraction_CAF','CAF-labelled bin fraction'),('fraction_TAM','Macrophage-labelled bin fraction'),('spp1_tumor_near_score','SPP1–CD44 | tumor receivers'),('spp1_cd8_near_score','SPP1–CD44 | CD8 receivers')]
 for i,(k,title) in enumerate(features):
  ax=f.add_subplot(gs[i//2,i%2]);pub.panel(ax,'abcdef'[i],title)
  for p,c in zip(pats,['#008B88','#D86B49','#864FA3']):
   q=z[z.patient.eq(p)&z.feature.eq(k)].sort_values('mid_um');ax.plot(q.mid_um,q['mean'],color=c,lw=1,label=p[:2])
  ax.axvline(0,color='#656D75',ls='--',lw=.6);ax.set_xlabel('Signed distance (µm)',fontsize=6.5);ax.set_ylabel('Mean log1p(CP10K)' if 'expression' in k else 'Bin fraction' if 'fraction' in k else 'Mean near score',fontsize=6.5);ax.set_xlim(-400,400);ax.grid(axis='y',color='#E4E6E8',lw=.4)
 f.legend(handles=[Line2D([],[],color=c,label=p[:2]) for p,c in zip(pats,['#008B88','#D86B49','#864FA3'])],loc='lower center',bbox_to_anchor=(.5,.065),ncol=3,frameon=False,fontsize=6.5)
 pub.foot(f,'Negative = tumor side. Annotation-derived interface proxy; tissue-path checked; 50 µm bands.\nMeans require ≥20 evaluable bins; NA and receiver eligibility retained. Curves are descriptive, without bin-level P values.')
 pdf.savefig(f,dpi=600);plt.close(f)
def molecular_page(pdf,out):
 z=read(out/'figure_lr_selection.tsv')
 if z.empty:return False
 f=pub.page('Disease-associated communication | molecular directions',185);gs=f.add_gridspec(1,2,left=.07,right=.95,bottom=.14,top=.88,wspace=.18)
 for sign,ax in zip([1,-1],[f.add_subplot(gs[0,0]),f.add_subplot(gs[0,1])]):
  q=z[z.median_effect*sign>0].copy();pub.panel(ax,'a' if sign==1 else 'b','Three-patient increase' if sign==1 else 'Three-patient decrease');ax.set(xlim=(0,1),ylim=(0,1));ax.axis('off')
  for i,r in enumerate(q.itertuples()):
   yy=.88-i*.16;clr='#CB654B' if sign==1 else '#3975AD'
   texts=[(r.sender.replace('_',' '),.10),(r.ligand,.37),(r.receptor,.63),(r.receiver.replace('_',' '),.90)]
   for text,x in texts:ax.text(x,yy,text,ha='center',va='center',fontsize=6.1,bbox=dict(fc='white',ec='none',pad=1))
   for x0,x1 in [(.22,.27),(.46,.54),(.73,.79)]:ax.add_patch(FancyArrowPatch((x0,yy),(x1,yy),arrowstyle='-|>',mutation_scale=5,lw=.7+abs(r.median_effect),color=clr,linestyle='--' if r.source=='Predicted' else '-'))
   ax.text(.5,yy-.04,f'{r.source}  |  median effect {r.median_effect:+.3f}',fontsize=5.8,ha='center',color=clr)
  for text,x in [('Sender',.10),('Ligand',.37),('Receptor',.63),('Receiver',.90)]:ax.text(x,.97,text,ha='center',fontsize=6.3,color='#656D75')
 pub.foot(f,'Balanced descriptive display: up to five all-three-positive and five all-three-negative directions; full LR tables retained.\nDashed = Predicted resource member, unvalidated binding. Concordance across three patients is not statistical significance.')
 pdf.savefig(f,dpi=600);plt.close(f);return True
def function_composition_page(pdf,out):
 x=read(out/'ligand_categories.tsv');f=pub.page('Functional remodeling | score composition and paired distributions',220);gs=f.add_gridspec(3,3,left=.13,right=.94,bottom=.14,top=.88,hspace=.60,wspace=.38)
 family=['Collagen','Other core matrisome','Other ligands'];palette=['#008B88','#7597BD','#A9ADB1'];focus=x[x.sender.eq('Fibroblast')&x.receiver.eq('Epithelial')]
 for i,p in enumerate(['P2','P3','P5']):
  ax=f.add_subplot(gs[0,i]);q=focus[focus.patient.eq(p)&focus.support.eq('common')];base=np.zeros(2)
  for fam,c in zip(family,palette):
   v=q[q.family.eq(fam)].set_index('condition').score_share.reindex(['NAT','CRC']).to_numpy();ax.bar([0,1],v,bottom=base,width=.48,color=c,label=fam);base+=np.nan_to_num(v)
  ax.set(xticks=[0,1],xticklabels=['NAT','CRC'],ylim=(0,1))
  if i==0:ax.set_ylabel('Score contribution')
  pub.panel(ax,'abc'[i],p+' | Fib → Epi')
  q=read(out/'paired_lr'/f'{p}_Expanded.tsv.gz');q=q[q.status.eq('COMMON')&q.sender.eq('Fibroblast')&q.receiver.eq('Epithelial')]
  ax=f.add_subplot(gs[1,i]);pub.panel(ax,'def'[i],p+' | common L–R scores')
  for condition,c in [('NAT','#3975AD'),('CRC','#CB654B')]:
   v=np.sort(q['score_'+condition].dropna().to_numpy());ax.step(v,np.arange(1,len(v)+1)/len(v),where='post',color=c,lw=1,label=condition)
  ax.set_xscale('symlog',linthresh=.01);ax.set_xlabel('L–R expression product');ax.set_ylim(0,1)
  if i==0:ax.set_ylabel('ECDF');ax.legend(fontsize=5.8,frameon=False)
  ax=f.add_subplot(gs[2,i]);pub.panel(ax,'ghi'[i],p+' | functional families')
  pw=read(out/'pathway_contribution_paired.tsv');pw=pw[pw.patient.eq(p)&pw.sender.eq('Macrophage')&pw.receiver.eq('Epithelial')&pw.support.eq('common')]
  # Fixed audited family vocabulary; unannotated is displayed rather than hidden.
  names=['Chemokine','Growth factor','Immune checkpoint','ECM-receptor','TGF-beta','Unannotated'];u=pw.set_index('family').reindex(names)
  for j,(name,row) in enumerate(u.iterrows()):
   v=row.effect_score_sum
   if np.isfinite(v):ax.plot([0,v],[j,j],color='#CB654B' if v>0 else '#3975AD',lw=.8);ax.plot(v,j,'o',ms=3,color='#CB654B' if v>0 else '#3975AD')
   else:ax.text(.7,j,'NA',fontsize=5.5,color='#656D75',ha='center',va='center')
  ax.set(yticks=range(len(names)),yticklabels=names if i==0 else ['']*len(names),xlim=(-1.05,1.05),xlabel='Paired total-score effect');ax.tick_params(axis='y',labelsize=5.8);ax.axvline(0,color='#656D75',lw=.5,ls='--');ax.invert_yaxis()
 f.legend(handles=[Line2D([],[],color=c,lw=4,label=k) for k,c in zip(family,palette)],loc='lower center',bbox_to_anchor=(.5,.065),ncol=3,frameon=False,fontsize=6)
 pub.foot(f,'All rows use common eligible L–R support. Fib → Epi: broad pooled lineages, not CAF-specific communication.\nFunctional families: Macrophage → Epithelial; missing families remain unevaluable. Fractions are not independent validation.')
 pdf.savefig(f,dpi=600);plt.close(f)
