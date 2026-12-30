"""From the repository root, run python figures.py. Reads archived estimates only."""
from pathlib import Path
import csv
import matplotlib as mpl
mpl.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
def read(f):
    with open(f,encoding='utf-8-sig') as inp:return list(csv.DictReader(inp))
p=Path('figures')
p.mkdir(exist_ok=True)
mpl.rcParams.update({'font.size':10,'font.family':'DejaVu Sans','pdf.fonttype':42,'axes.spines.top':False,'axes.spines.right':False,'axes.spines.left':False,'axes.edgecolor':'#a4acb2','text.color':'#142b42','axes.labelcolor':'#142b42'})
def panel(h):
    fig,ax=plt.subplots(figsize=(7.2,h))
    ax.grid(axis='x',color='#dde4e8',lw=.65)
    ax.set_axisbelow(True)
    ax.tick_params(axis='both',length=0,pad=6)
    ax.axvline(0,color='#546675',lw=1,zorder=1)
    return fig,ax
def export(fig,name):
    fig.tight_layout(pad=.6)
    for ext in ('pdf','png'):fig.savefig(p/(name+'.'+ext),dpi=320,metadata={'Creator':'figures.py'} if ext=='pdf' else None)
    plt.close(fig)
blue,amber='#006b77','#ac4917'
data=read('validation/results/summary.csv')
fig,ax=panel(3.15)
for k,(c,label,col,mark) in enumerate([('V','V-Cache',blue,'o'),('F','Frequency',amber,'s')]):
    for j,n in enumerate([24,128,512]):
        row,=[row for row in data if (row['ccd'],row['tokens'],row['reference'],row['action'])==(c,str(n),'base','mb1')]
        m,l,u=map(float,(row['mean_pct'],row['lo95'],row['hi95']))
        y=2-j+.15-.30*k
        ax.errorbar(m,y,xerr=[[m-l],[u-m]],fmt=mark,color=col,ms=5,capsize=4,lw=1.6,label=label if j==0 else None)
        ax.text(u+1.25,y,f'{m:+.2f}%',va='center',color=col,fontsize=9)
ax.set(yticks=[2,1,0],yticklabels=['24 tokens','128 tokens','512 tokens'],xlim=(-41,29),ylim=(-.48,2.45),xticks=range(-40,21,10),xlabel='Latency reduction vs. clean upstream (%)     ·     positive favors MB1')
ax.legend(ncol=2,frameon=False,loc='lower center',bbox_to_anchor=(.5,.98))
export(fig,'latency')
fig,ax=panel(2.8)
entries=[('metrics','joint_tree','Original split  /  Joint tree'),('metrics','heuristic','Original split  /  Heuristic'),('fold_summary','joint_tree','Leave one length out  /  Joint tree'),('fold_summary','threshold','Leave one length out  /  Threshold')]
for i,(f,k,label) in enumerate(entries):
    row,=[x for x in read('analysis/policy/'+f+'.csv') if x['policy']==k]
    m=float(row['worst_regression_pct'])
    col=blue if k=='joint_tree' else '#626b79'
    ax.barh(3-i,m,color=col,height=.53)
    ax.text(m+.5,3-i,f'{m:.3f}%',va='center',fontsize=9)
ax.set(xlim=(0,44),xticks=range(0,41,10),yticks=range(3,-1,-1),yticklabels=[x[2] for x in entries],xlabel='Worst slowdown vs. patched fused (%)')
ax.axhline(1.5,color='#bec7cd',lw=.8)
export(fig,'scheduler')

