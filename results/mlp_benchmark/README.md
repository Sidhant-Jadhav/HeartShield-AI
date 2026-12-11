# MLP benchmark and final classifier choice

## Decision

**Keep logistic regression for HeartSheild AI.** The benchmark used mean validation accuracy across the ten federated settings to select the classifier, then checked the selection on held-out records. Logistic regression led on validation by **0.03 percentage points**. The MLP led on the held-out test set by **0.04 percentage points**, so their overall accuracy was effectively tied on this dataset. With added privacy, their average test accuracy was within **0.01 percentage points**.

| Algorithm | Mean validation accuracy | Mean test accuracy | Test accuracy with added privacy | Repeat-run top-three input overlap |
| --- | ---: | ---: | ---: | ---: |
| **Logistic regression** | **70.67%** | 70.19% | 69.67% | 80.69% |
| Multilayer perceptron | 70.64% | **70.23%** | **69.68%** | **83.31%** |
| Gradient boosting | 70.50% | 70.10% | 69.36% | 74.50% |
| Random forest | 69.87% | 69.32% | 68.76% | 78.74% |

The MLP highlighted more of the same leading inputs across repeated runs. It also classified more held-out records correctly in nine of the ten conditions than logistic regression did. Its largest setback was the **Strongest Non-IID** setting, where its accuracy was **59.42%** and logistic regression reached **62.22%**. The decision follows the validation rule, which weights every condition equally.

### Held-out accuracy for the two finalists

| Data split | Privacy | Logistic regression | Multilayer perceptron |
| --- | --- | ---: | ---: |
| IID | No added privacy | 72.31% | 72.49% |
| IID | Light | 72.31% | 72.47% |
| IID | Moderate | 72.42% | 72.52% |
| IID | Strong | 71.24% | 71.93% |
| IID | Strongest | 63.74% | 64.48% |
| Non-IID | No added privacy | 72.24% | 72.35% |
| Non-IID | Light | 72.26% | 72.35% |
| Non-IID | Moderate | 72.26% | 72.44% |
| Non-IID | Strong | 70.89% | 71.79% |
| Non-IID | Strongest | 62.22% | 59.42% |

## How the MLP was tested

The multilayer perceptron (MLP) used a single hidden layer with a tanh activation and one output for the recorded disease label. The hidden layer lets it learn interactions among the inputs. It used the same encoded inputs, 48,006 training rows, 6,858 validation rows, 13,717 test rows, five simulated clients, and IID and Non-IID partition seeds as the [three-algorithm benchmark](../algorithm_benchmark/README.md).

The tuning stage tried two hidden-layer widths and two learning rates. Each combination used all five partition seeds in both federated splits without added privacy. The runner chose the configuration with the highest average validation accuracy and reused it across all five privacy settings. Each private condition was fitted three times per partition with fresh noise. The final comparison includes 131 MLP fits and the frozen 393 fits for the three earlier candidates. Selection uses mean validation accuracy across the ten federated conditions with equal weight for each. The test set provides a separate accuracy check.

### Federated training and privacy

The clients train both layers locally with the same number of server rounds and local updates as logistic regression. The server combines the returned parameter arrays using each client’s training-set size. For a private fit, each complete per-record gradient, across both layers and biases, is clipped to the existing bound before the client averages gradients and adds Gaussian noise. The accountant uses the project’s original privacy budgets and the number of local updates. The comparison is a simulation conditioned on the recorded preprocessing and client assignments. The target budget applies to one fit. [FedAvg](https://proceedings.mlr.press/v54/mcmahan17a.html) · [Differential privacy for neural network training](https://arxiv.org/abs/1607.00133)

### Explanation stability

The MLP’s grouped SHAP estimates use the same 512 test profiles and ten input groups as the earlier per-profile analysis. Every MLP fit uses the same 32 sampled validation references and matching forward and reverse feature orders. Each SHAP explanation reconstructs the MLP’s score on the log-odds scale. The reported top-three overlap estimates how much the leading inputs agree across repeated fits. The MLP dataset-wide columns in the stability CSV summarize this 512-profile sample. The earlier algorithms used the full test set for their dataset-wide columns, so the final comparison uses per-profile overlap across all four algorithms. [Permutation SHAP](https://shap.readthedocs.io/en/stable/generated/shap.PermutationExplainer.html)

### Prediction differences

The paired comparison compares the predicted labels record by record. Logistic regression and the MLP disagreed on **9.37%** of held-out records on average across the ten conditions. Under **Non-IID** with **Strongest** privacy, their matched fits disagreed on **4,476 of 13,717 records (32.63%)**. Accuracy measures agreement with the recorded label. Prediction disagreement measures how often two classifiers give different labels.

Each setting uses one fresh fit of each algorithm on the same first client partition seed and the same test records. There are six pairs in each of the ten settings. Filtering to several settings averages the percentages equally. The accuracy and SHAP graphs use the original repeated-fit benchmarks.

Across all ten settings, the logistic regression and MLP scores had average Pearson correlation **0.884**, and their labels agreed on **90.63%** of the same records. The pairwise CSVs preserve this benchmark. The dashboard’s line chart uses the saved logistic predictions on shared held-out profiles.

## Reproduce and inspect the comparison

Run `python benchmark_mlp.py --output results/mlp_benchmark_recheck` from the project root. The runner uses NumPy and reads the existing three-algorithm benchmark from its saved results. Fresh noise can change the private scores.

Run `python compare_algorithm_predictions.py --output results/mlp_benchmark_recheck/prediction_disagreement.csv` to repeat the paired comparisons. The two CSVs store aggregate counts, rates, and correlations.

| File | What it contains |
| --- | --- |
| [ranking.json](ranking.json) | Accuracy-based selection, settings, and four-algorithm rankings |
| [performance.csv](performance.csv) | Held-out accuracy and other predictive metrics for each algorithm, split, and privacy setting |
| [mlp_per_fit.csv](mlp_per_fit.csv) | Validation and held-out metrics for every MLP fit |
| [mlp_shap_stability.csv](mlp_shap_stability.csv) | SHAP agreement after rerunning a condition, changing privacy, changing the split, or drawing fresh noise |
| [prediction_disagreement.csv](prediction_disagreement.csv) | Label differences and score correlations for every pair of classifiers and federated setting |
| [variant_prediction_comparison.csv](variant_prediction_comparison.csv) | Label differences and score correlations for every pair of saved logistic regression models |
| [tuning.csv](tuning.csv) | Validation accuracy from the configuration search |
