"""The notebook is executed in a separate folder to preserve submitted evidence."""
import argparse
import json
import os
import shutil
from pathlib import Path
import matplotlib
matplotlib.use('Agg')

root = Path(__file__).resolve().parents[1]
parser = argparse.ArgumentParser()
parser.add_argument('--output', default='reproduced')
args = parser.parse_args()
out = (root / args.output).resolve()
if out == root:
    raise ValueError('A separate output folder must be used.')
dataset = root / 'dataset'
if not ((dataset / 'cifar-10-python.tar.gz').exists() or
        (dataset / 'cifar-10-batches-py').exists()):
    raise FileNotFoundError('Place the CIFAR-10 Python archive or extracted folder in dataset/ first.')
out.mkdir(parents=True, exist_ok=True)
(out / 'splits').mkdir(exist_ok=True)
shutil.copy2(root / 'splits/cifar10.npz', out / 'splits/cifar10.npz')
nb = json.loads((root / 'P26CS0003_ML_Assignment_3.ipynb').read_text(encoding='utf-8'))
scope = {'__name__': '__main__', 'display': print}
os.chdir(out)
for i, cell in enumerate(nb['cells']):
    if cell['cell_type'] != 'code':
        continue
    code = ''.join(cell['source'])
    if not code.strip():
        continue
    # The dataset path is redirected; experimental settings are retained.
    code = code.replace("CIFAR10('dataset',", 'CIFAR10(' + repr(str(dataset)) + ',')
    code = code.replace("Path('dataset/", 'Path(' + repr(str(dataset).replace('\\', '/') + '/')[0:-1])
    print(f'\nNotebook cell {i}', flush=True)
    exec(compile(code, f'cell_{i}', 'exec'), scope)
print('Completed:', out)
