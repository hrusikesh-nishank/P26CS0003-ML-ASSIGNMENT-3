"""Figures are regenerated from saved CSV/NPZ files without training."""
from pathlib import Path
import argparse
import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
import pandas as pd
import numpy as np

root=Path(__file__).resolve().parents[1]
parser=argparse.ArgumentParser()
parser.add_argument('--output',default='figures_rebuilt')
args=parser.parse_args()
out=root/args.output; out.mkdir(parents=True,exist_ok=True)
r=root/'results'
fig,axes=plt.subplots(1,2,figsize=(10,3.5))
for kind in ['mlp','cnn']:
    log=pd.read_csv(r/'q1'/f'{kind}_clean_log.csv')
    for ax,key in zip(axes,['acc','loss']):
        line,=ax.plot(log.epoch,log['train_'+key],label=kind+' train')
        ax.plot(log.epoch,log['val_'+key],'--',color=line.get_color(),label=kind+' val')
for ax,label in zip(axes,['Accuracy (%)','Cross-entropy']):
    ax.set(xlabel='Epoch',ylabel=label);ax.legend()
fig.tight_layout();fig.savefig(out/'q1_comparison.pdf');plt.close(fig)
h=pd.read_csv(r/'q1/memory_log.csv')
fig,ax=plt.subplots(figsize=(7,4))
for key in ['clean_fit','wrong_fit','original_accuracy','val_acc']:
    ax.plot(h.epoch,h[key],label=key)
ax.set(xlabel='Epoch',ylabel='Accuracy (%)');ax.legend()
fig.tight_layout();fig.savefig(out/'q1_memory.pdf');plt.close(fig)
table=pd.read_csv(r/'q2/comparison.csv')
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for ax,key in zip(axes,['test_acc','wrong_confidence']):
    table.pivot(index='condition',columns='model',values=key).plot.bar(ax=ax,rot=0)
    ax.set_ylabel('Accuracy (%)' if key=='test_acc' else 'Mean confidence on errors')
fig.tight_layout();fig.savefig(out/'q2_conditions.pdf');plt.close(fig)
panels=np.load(r/'q3/example_images.npz')
import json
chosen=json.loads((r/'q3/settings.json').read_text())['selected_clean']
fig,axes=plt.subplots(4,6,figsize=(9,6))
for i,name in enumerate(['clean','corrupted',chosen,'denoiser']):
    for j in range(6):
        axes[i,j].imshow(panels[name][j].transpose(1,2,0));axes[i,j].set_xticks([]);axes[i,j].set_yticks([])
    axes[i,0].set_ylabel(name)
fig.tight_layout();fig.savefig(out/'q3_recovery.pdf');plt.close(fig)
fig,axes=plt.subplots(1,2,figsize=(9,3.5))
for kernel,part in pd.read_csv(r/'q4/sweep.csv').groupby('kernel'):
    axes[0].semilogx(part.C,part.val_acc,'o-',label=kernel)
    axes[1].semilogx(part.C,part.support_fraction,'o-',label=kernel)
for ax,label in zip(axes,['Validation accuracy (%)','Support-vector fraction']):
    ax.set(xlabel='C',ylabel=label);ax.legend()
fig.tight_layout();fig.savefig(out/'q4_sweep.pdf');plt.close(fig)
examples=pd.read_csv(r/'q4/examples.csv')
images=np.load(r/'q4/example_images.npz')['images']
names=['airplane','automobile','bird','cat','deer','dog','frog','horse','ship','truck']
fig,axes=plt.subplots(3,4,figsize=(10,8))
for i,row in enumerate(examples.itertuples()):
    ax=axes.flat[i];ax.imshow(images[i]);ax.set_xticks([]);ax.set_yticks([])
    title=row.source+': '+names[row.label]+'\nscore '+str(round(row.score,4))
    if row.prediction>=0:title+='\npred '+names[row.prediction]
    ax.set_title(title,fontsize=8)
fig.tight_layout();fig.savefig(out/'q4_examples.pdf');plt.close(fig)
print('Six figures regenerated in',out)
