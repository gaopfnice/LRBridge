"""Render benchmark distributions and tissue evidence from tabular outputs."""
from pathlib import Path
import argparse
import matplotlib as mpl
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

OUT = Path(__file__).resolve().parent/'output'
NAVY, TEAL, RUST = '#233d58','#207167','#ad5039'

def export(fig, folder, name):
    for ext in ['pdf','png','svg']:
        fig.savefig(folder/f'{name}.{ext}',dpi=280,bbox_inches='tight')
    plt.close(fig)

def render(source='review'):
    folder = OUT/'figures'/source
    folder.mkdir(exist_ok=True,parents=True)
    table = pd.read_table(OUT/source/'repeat_metrics.tsv')
    mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9,'axes.spines.top':False,
        'axes.spines.right':False,'pdf.fonttype':42,'svg.fonttype':'none','axes.edgecolor':'#b1bfc8'})
    fig,axes = plt.subplots(2,3,figsize=(10.4,5.6),layout='constrained')
    for ax,metric in zip(axes.flat,['auc','aupr','precision','recall','accuracy','f1']):
        for i,(_,group) in enumerate(table.groupby('dataset')):
            y = group[metric]
            ax.scatter(i+np.linspace(-.2,.2,len(y)),y,c=TEAL,s=12,alpha=.65,linewidths=0)
            ax.plot([i-.25,i+.25],[y.mean()]*2,color=NAVY,lw=2)
        ax.set_xticks(range(4),['D1','D2','D3','D4'])
        ax.set_title({'auc':'AUROC','aupr':'Average precision'}.get(metric,metric.capitalize()),loc='left',color=NAVY)
        ax.yaxis.set_major_formatter(mpl.ticker.FormatStrFormatter('%.3f'))
    fig.suptitle('LRBridge   /   20 repeats of fivefold cross-validation',color=NAVY,fontsize=14)
    export(fig,folder,'performance')
    df = pd.read_table(OUT/'case_study/joint_support.tsv').sort_values('median_effect')
    y = np.arange(len(df))
    fig,axes = plt.subplots(1,2,figsize=(9.2,3.6),sharey=True,layout='constrained')
    for ax,cols,title in [(axes[0],['median_effect'],'External paired contrast'),
                          (axes[1],['spatial_effect_P1CRC','spatial_effect_P2CRC','spatial_effect_P5CRC'],'Spatial contrast')]:
        ax.axvline(0,color='#b1bfc8',lw=.9)
        for i,col in enumerate(cols):
            ax.scatter(df[col],y+(i-(len(cols)-1)/2)*.17,c=[NAVY,TEAL,RUST][i],
                       label=col.split('_')[-1][:2],s=30,marker=['o','s','^'][i])
        ax.set_title(title,color=NAVY,loc='left')
    axes[0].set_yticks(y,df.ligand+'–'+df.receptor+'    '+df.sender+' → '+df.receiver)
    axes[1].legend(frameon=False,ncol=3,loc='upper center',bbox_to_anchor=(.5,-.08))
    export(fig,folder,'tissue_evidence')
    return folder

if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--source',choices=['review','runs'],default='review')
    print(render(parser.parse_args().source))

