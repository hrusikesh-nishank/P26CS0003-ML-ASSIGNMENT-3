"""Saved scores and split integrity are checked without retraining."""
from pathlib import Path
import json,ast
import numpy as np
import pandas as pd
from sklearn.metrics import adjusted_rand_score,normalized_mutual_info_score
root=Path(__file__).resolve().parents[1];r=root/'results'
s=np.load(root/'splits/cifar10.npz');tr,va=s['train'],s['validation']
assert int(s['seed'])==260003 and len(tr)==45000 and len(va)==5000
assert np.array_equal(np.sort(np.r_[tr,va]),np.arange(50000))
assert np.array_equal(np.sort(np.load(root/'splits/pixel_order.npy')),np.arange(1024))
n=np.load(r/'q1/noisy_labels.npz')
assert len(np.unique(n['indices']))==2000 and np.isin(n['indices'],tr).all()
assert n['noisy'].sum()==800
assert np.all(n['original'][n['noisy']]!=n['assigned'][n['noisy']])
assert np.array_equal(n['original'][~n['noisy']],n['assigned'][~n['noisy']])
for q in ['q1','q2']:
    for row in pd.read_csv(r/q/'comparison.csv').itertuples():
        folder='q1' if row.condition=='clean' else 'q2'
        v=np.load(r/folder/f'{row.model}_{row.condition}_predictions.npz')
        correct=v['labels']==v['predictions']
        assert len(correct)==10000 and np.isclose(100*correct.mean(),row.test_acc)
        assert (~correct).sum()==row.errors
        assert np.isclose(v['confidence'][~correct].mean(),row.wrong_confidence)
        assert np.isclose(100*((~correct)&(v['confidence']>=.9)).mean(),row.high_confidence_error_pct)
for row in pd.read_csv(r/'q3/representations.csv').itertuples():
    v=np.load(r/'q3'/f'{row.model}_probe_predictions.npz')
    assert np.isclose(100*(v['labels']==v['predictions']).mean(),row.probe_test)
for row in pd.read_csv(r/'q3/recovery.csv').itertuples():
    v=np.load(r/'q3'/f'{row.input}_recovery_predictions.npz')
    assert np.isclose(100*(v['labels']==v['predictions']).mean(),row.test_acc)
ids=np.load(r/'q4/subset.npy')
assert len(np.unique(ids))==2000 and np.isin(ids,tr).all()
f=np.load(r/'q4/features.npz');assert f['train'].shape==(2000,96)
assert np.array_equal(np.bincount(f['train_labels']),np.full(10,200))
svm=json.loads((r/'q4/selected.json').read_text())
v=np.load(r/'q4/predictions.npz')
assert np.isclose(100*(v['labels']==v['predictions']).mean(),svm['test_acc'])
sweep=pd.read_csv(r/'q4/sweep.csv');assert len(sweep)==15
best=sweep.loc[sweep.val_acc.idxmax()]
assert best.kernel==svm['kernel'] and best.C==svm['C']
v=np.load(r/'q4/cluster_predictions.npz');c=json.loads((r/'q4/cluster_metrics.json').read_text())
assert np.isclose(adjusted_rand_score(v['labels'],v['clusters']),c['ARI'])
assert np.isclose(normalized_mutual_info_score(v['labels'],v['clusters']),c['NMI'])
assert np.isclose(100*(v['labels']==v['mapped']).mean(),c['mapped_accuracy'])
assert len(pd.read_csv(r/'q4/examples.csv'))==12
nb=json.loads((root/'P26CS0003_ML_Assignment_3.ipynb').read_text(encoding='utf-8'))
for cell in nb['cells']:
    if cell['cell_type']=='code':
        ast.parse(''.join(cell['source']))
        assert not any(o.get('output_type')=='error' for o in cell.get('outputs',[]))
print('PASS: split, permutations, noisy labels, accuracies, model selection, clustering and notebook syntax.')
