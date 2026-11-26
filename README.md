# Classification and representation learning on CIFAR-10

**Hrusikesh Nishank | P26CS0003 | IIT Jodhpur**

The executed notebook covers Q1–Q4 of Machine Learning Assignment 3. All result files come from this run, with seed **260003**. No results from another submission are included.

## Files

- `P26CS0003_ML_Assignment_3.ipynb`: complete code, experiment choices and executed outputs.
- `splits/`: the fixed 45,000/5,000 stratified split and spatial permutation.
- `results/`: configurations, final epoch logs, selected checkpoints, predictions and tables.
- `figures/`: the six figures produced by the notebook.
- `scripts/`: reproduction, figure generation and saved-result checking.
- `environment.yml` and `requirements.txt`: environment setup and recorded package versions.
- `DELIVERABLES.md`: mapping from each question to its evidence.

CIFAR-10 is excluded from Git. Put `cifar-10-python.tar.gz` or its extracted `cifar-10-batches-py` folder inside `dataset/`. Use the Python version from https://www.cs.toronto.edu/~kriz/cifar.html. The notebook verifies and extracts a complete local archive.

## Environment and exact commands

The run used the RTX 4050 Laptop GPU and the existing `mirnet` environment, with Python 3.10.18 and CUDA-enabled PyTorch. The recorded versions are in `results/environment_versions.json`.

From this repository folder:

```powershell
conda env create -f environment.yml
conda activate p26cs0003-ml3
python -c "import torch; print(torch.__version__); print(torch.cuda.is_available())"
```

If the matching `mirnet` environment is already installed, use `conda activate mirnet` instead.

After placing the dataset in `dataset/`, run:

```powershell
python scripts/reproduce.py --output reproduced
```

This executes the notebook code in order, reuses the saved split and writes a new run into `reproduced/`. Original submitted evidence is preserved. Alternatively, run the notebook cells in order from this folder; doing so overwrites its original result paths.

To check the existing results and regenerate all figures without training or downloading the dataset:

```powershell
python scripts/check_results.py
python scripts/make_figures.py --output figures_rebuilt
```

Saved sample images support figure regeneration without CIFAR-10. GPU deterministic-algorithm mode was not enabled; fresh training may produce slightly different numbers. The submitted checkpoints, logs and predictions identify the reported run. Full training was not repeated while packaging; saved-score checks and figure regeneration were executed.

## Experiment summary

Q1 uses a 603,018-parameter MLP and a 597,210-parameter CNN. Both use Adam, learning rate 0.001, weight decay 0.0001, batch size 256 and 12 epochs. Clean models are selected by highest validation accuracy, keeping the earliest tie. The separate memorisation experiment fits a larger MLP to 2,000 images with 800 guaranteed incorrect labels over 80 epochs.

Q2 reuses the Q1 clean models. Both architectures are retrained for the same fixed spatial permutation and for grayscale conversion. The same input transformation is applied at training, validation and test time.

Q3 compares dense bottlenecks of 32, 128 and 512 values inside otherwise matching convolutional encoder/decoder designs. Clean AEs and the salt-and-pepper denoiser use eight epochs. Denoising corrupts a spatial location to black or white with probability 0.075 each, shared across RGB channels. Linear probes train for 12 epochs with frozen encoders. The fixed classifier is the Q1 CNN.

Q4 uses the spatial average of the Q1 CNN's 96 final feature maps. A fixed stratified 2,000-image training subset is used for every SVM and clustering fit. Scaling is fitted only on those training features. Five C values and three kernels are compared using validation accuracy. MiniBatchKMeans cluster counts are selected using validation silhouette without class labels. The representation itself was learned with supervised Q1 training.

| Test comparison | Result |
|---|---:|
| Clean MLP / CNN | 52.92% / 74.21% |
| Permuted MLP / CNN | 53.58% / 51.06% |
| Grayscale MLP / CNN | 43.99% / 71.01% |
| Corrupted / clean-AE reconstruction / denoiser classification | 21.59% / 41.90% / 42.01% |
| Selected SVM: polynomial, C=1 | 54.66% |
| Clustering ARI / NMI | 0.1001 / 0.1821 |

The denoiser's 0.11-point classification advantage over the clean AE is small. No significance or convergence claim is made from these single-seed, fixed-budget experiments. The final report will use the measured results and identify this repository's final code commit.
