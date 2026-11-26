# Evidence for each deliverable

| Requirement | Saved evidence |
|---|---|
| Common stratified split, seed 260003 | `splits/cifar10.npz` |
| Q1 fair comparison, specifications and parameter counts | Notebook model definitions and planned comparison; `results/classifier_settings.json`; `results/q1/comparison.csv` |
| Q1 train/validation curves and test scores | Classifier epoch logs, prediction files, `figures/q1_comparison.pdf` |
| Q1 memorisation trajectory | `noisy_labels.npz`, `memory_settings.json`, `memory_log.csv`, `memory_final.pt`, `figures/q1_memory.pdf` |
| Q2 expectation, identical train/test transformations and retraining | Notebook plan; `results/q2/design.json`; permutation; transformed-model logs/checkpoints |
| Q2 six-condition test results, errors and confidence | `results/q2/comparison.csv` and per-condition predictions |
| Q2 colour explanation versus spatial explanation | Clean/permuted/grayscale results; `figures/q2_conditions.pdf` |
| Q3 three bottlenecks, counts, validation MSE and selected clean test MSE | `autoencoders.csv`, `representations.csv`, AE logs and settings |
| Q3 denoising protocol and frozen-CNN evaluation | `settings.json`, `recovery.csv`, predictions and `figures/q3_recovery.pdf` |
| Q3 frozen-encoder class information comparison | Probe logs/checkpoints/predictions and `representations.csv` |
| Q4 complete C/kernel sweep and support-vector fractions | `sweep.csv`, `selected.json`, `figures/q4_sweep.pdf` |
| Q4 three difficult pairs, support vectors and near-boundary test examples | `examples.csv`, `example_images.npz`, `figures/q4_examples.pdf` |
| Q4 cluster-count selection, ARI/NMI and contingency table | `cluster_selection.csv`, `cluster_metrics.json`, `contingency.csv` |
| Q4 quantitative classification/clustering disagreement | `disagreement.csv`, cluster assignments and training-label mapping |
| Reproduction | Executed notebook, configs, logs, weights, environment, scripts and README commands |

## Interpretation limits

The parameter difference is about 0.96%; equal update budgets do not imply equal FLOPs. The fixed pixel permutation preserves pixel values; grayscale intentionally removes colour for the third experiment. Small single-run differences should not be described as significant.

The noisy-label MLP reached 100% training accuracy. Early original-label and validation improvement precedes strong memorisation, but there is no sharply measured onset time.

AE bottleneck-adjacent parameter counts necessarily change with width. Eight epochs are a common training budget, not proof of convergence. Clean test reconstruction and noisy-image restoration are different evaluations. A linear probe measures information accessible to that probe, not all information in a representation.

Q4 uses supervised CNN features, even though clustering itself is label-free during fitting and selection. Pairwise decision scores are not probabilities; a near-zero pairwise score may coexist with a third-class multiclass prediction. Cluster identifiers are arbitrary, and mapped accuracy uses majority TRAINING labels only after clustering.

The concise interpretation and figures will be assembled in the report after the code repository is pushed. Its page 1 will contain the actual URL and commit hash.
