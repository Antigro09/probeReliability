"""Rebuild the two manuscript plots from anonymized input and simulation records."""
from pathlib import Path
import numpy as np
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.ticker import PercentFormatter
from check_pairs import p2, keys, differences, xor, top
out=Path(__file__).resolve().parent/'figures'
out.mkdir(exist_ok=True)
mpl.rcParams.update({'font.family':'DejaVu Sans','font.size':9.4,'pdf.fonttype':42,
    'axes.spines.top':False,'axes.spines.right':False,'axes.linewidth':.65,
    'axes.edgecolor':'#77838b','axes.labelpad':3.8,'xtick.major.size':2.5,
    'ytick.major.size':2.5,'xtick.labelsize':8.8,'ytick.labelsize':8.8,
    'lines.linewidth':1.65,'lines.markersize':4.2})
navy='#154878'; rust='#A04319'; gray='#505965'
def start(labels):
    fig,axes=plt.subplots(1,2,figsize=(6.12,2.13))
    fig.subplots_adjust(wspace=.29,top=.855,left=.078,right=.975,bottom=.222)
    for ax,label in zip(axes,labels):
        ax.set_title(label,fontsize=9.5,fontweight='bold',loc='left',pad=6)
        ax.grid(axis='y',lw=.5,color='#d1d9dd');ax.set_axisbelow(True)
        ax.set(ylim=(-.038,1.04),yticks=[0,.25,.5,.75,1])
        ax.yaxis.set_major_formatter(PercentFormatter(1,decimals=0))
    return fig,axes
def save(fig,name):
    fig.savefig(out/name,bbox_inches='tight',pad_inches=.035,metadata={'CreationDate':None,'ModDate':None})
    plt.close(fig)
r=np.genfromtxt(out.parent/'summary.csv',delimiter=',',names=True)
fig,axes=start(['(a) Accuracy after the shift','(b) Best of the two edit scores'])
for ax,field in zip(axes,('shift_post','R2')):
    for typ,label,color,ls in [('m','Reused',rust,'o-'),('s','Separate',navy,'s--')]:
        ax.plot(r['r'],r[field+'_'+typ],ls,color=color,label=label,markerfacecolor='white' if typ=='s' else color,markeredgewidth=1.05)
    ax.set(xlabel='Edit radius',xticks=[0,.5,1,1.5,2,2.5,3])
    ax.set_xticklabels(['0','0.5','1','1.5','2','2.5','3'])
axes[0].axhline(.5,color=gray,ls=':',lw=1.1)
axes[0].text(2.95,.55,'Chance',color=gray,ha='right',fontsize=8.6)
axes[1].legend(loc='lower right',fontsize=8.7,frameon=False)
axes[1].yaxis.set_major_formatter(mpl.ticker.StrMethodFormatter('{x:g}'))
save(fig,'strength.pdf')
fig,axes=start(['(a) Transformer probes','(b) Synthetic XOR probes'])
for ax,curves,xticks in zip(axes,[
    [(differences(p2,keys),'All pairs'),(differences(p2,keys+('arch',)),'Same architecture')],
    [(differences(xor,('replicate','alpha_train')),'All pairs'), (differences(top,('replicate','alpha_train')),'Top third by recovery')]],
    [[0,.025,.05,.075,.1],[0,.005,.01,.015,.02]]):
    for (values,label),color,ls in zip(curves,(navy,rust),('-','--')):
        xx=np.linspace(0,xticks[-1],901)
        yy=1-np.searchsorted(np.sort(values), xx,side='right')/len(values)
        ax.plot(xx,yy,color=color,ls=ls,label=label)
    ax.set(xlabel='Score tolerance',xlim=(0,xticks[-1]),xticks=xticks)
    ax.set_xticklabels([f'{x:g}' for x in xticks])
axes[0].legend(loc='upper right',fontsize=8.3,frameon=False,handlelength=1.8)
axes[1].legend(loc='upper right',fontsize=8.3,frameon=False,handlelength=1.8)
save(fig,'resolution.pdf')
