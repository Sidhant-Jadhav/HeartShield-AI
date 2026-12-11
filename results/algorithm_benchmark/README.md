# Federated algorithm benchmark

## Decision

**Select logistic regression for HeartSheild AI’s accuracy-first federated study.** It had the highest mean validation accuracy across all ten federated conditions and the highest average accuracy on the held-out test set. Gradient boosting led the initial five-fit-per-condition pilot. The larger confirmation ran three fresh noise draws for each private setting and each partition, with the pilot kept separate. The final margin over boosting was small, at **0.09 percentage points on the test set**.

| Algorithm | Mean validation accuracy | Mean test accuracy | Test accuracy with added privacy |
| --- | ---: | ---: | ---: |
| **Logistic regression** | **70.67%** | **70.19%** | **69.67%** |
| Gradient boosting | 70.50% | 70.10% | 69.36% |
| Random forest | 69.87% | 69.32% | 68.76% |

Boosting reached **73.09%** without added privacy on both client splits. Logistic regression led at Moderate privacy on both splits, with **72.42%** on IID and **72.26%** on Non-IID. The accuracy-based selection treats each deployment condition equally.

### Held-out accuracy by condition

| Data split | Privacy | Logistic regression | Random forest | Gradient boosting |
| --- | --- | ---: | ---: | ---: |
| IID | No added privacy | 72.31% | 71.59% | 73.09% |
| IID | Light | 72.31% | 71.08% | 72.62% |
| IID | Moderate | 72.42% | 71.23% | 71.91% |
| IID | Strong | 71.24% | 71.15% | 71.26% |
| IID | Strongest | 63.74% | 61.04% | 60.93% |
| Non-IID | No added privacy | 72.24% | 71.54% | 73.09% |
| Non-IID | Light | 72.26% | 71.09% | 72.64% |
| Non-IID | Moderate | 72.26% | 71.11% | 72.02% |
| Non-IID | Strong | 70.89% | 71.17% | 71.42% |
| Non-IID | Strongest | 62.22% | 62.23% | 62.05% |

### How consistently the explanations highlighted the same inputs

These are averages across the relevant federated conditions. Higher percentages mean two explanations shared more of their leading inputs.

| Compared explanations | Scope | Logistic regression | Random forest | Gradient boosting |
| --- | --- | ---: | ---: | ---: |
| Repeated fits, same condition | Per profile | 80.69% | 78.74% | 74.50% |
| Repeated fits, same condition | Across the test set | 85.41% | 83.67% | 80.85% |
| With privacy vs without | Per profile | 79.69% | 78.20% | 70.04% |
| With privacy vs without | Across the test set | 83.61% | 85.83% | 63.06% |
| IID vs Non-IID | Per profile | 79.96% | 80.75% | 77.43% |
| IID vs Non-IID | Across the test set | 85.33% | 84.44% | 83.11% |

For example, at Moderate privacy on IID data, the average agreement on the leading inputs across repeated fits was **84.7%** for logistic regression, **81.2%** for random forest and **80.9%** for boosting. The explanation results are reported alongside accuracy. The selection rule uses accuracy alone.

## Experimental design

All three algorithms used 48,006 training records, 6,858 validation records and 13,717 held-out test records. The benchmark reuses the original encoded inputs, five clients, partition seeds and IID and Non-IID allocation functions. The Non-IID allocation gives clients different shares of the recorded disease label. Every model uses the same decision cutoff. The centralized runs pool the training rows and serve as references.

| Algorithm | What the simulated clients share |
| --- | --- |
| **Logistic regression** | The client returns updated coefficients. The server averages them using client training-set sizes as weights. |
| **Histogram random forest** | Each tree uses a random subset of rows and candidate features. Clients send binned statistics for finding the splits and estimating the leaves. The forest averages the resulting trees’ probabilities. |
| **Histogram gradient boosting** | Each new tree uses the current predictions to compute local gradient and curvature statistics. Clients send binned statistics, and the server sums them to build a tree that improves the shared prediction score. |

The tree candidates are fixed shallow histogram implementations. The earlier centralized experiment used tuned scikit-learn estimators. The tree count, binning, depth and decision cutoff were fixed before evaluation, and algorithm selection used validation accuracy. In the histogram training protocol, boosted split counts without added privacy reproduce pooled statistics up to arithmetic effects when clients use the same candidate splits. This reduces the expected difference between IID and Non-IID for that algorithm.

### Privacy settings

The five settings are no added privacy, Light, Moderate, Strong and Strongest. Each private fit targets the original project’s corresponding epsilon and common delta. Matching the budget lets the study compare the algorithms at the same intended privacy level. Each algorithm needs noise calibrated for the statistics it releases.

The histogram protocol fixes the bin edges in advance. Each record contributes a two-number vector with Euclidean norm at most one to one bin per candidate feature at each tree level. A single record replacement therefore has sensitivity at most twice the square root of the number of candidate features. Each record contributes to one final leaf, so the leaf-vector sensitivity is at most two. The client adds independently sampled Gaussian noise before sharing its vectors. The accountant allocates the fit’s zCDP budget across at most four releases per tree and converts the total to the target epsilon and delta. The server’s split selection and tree predictions use the released statistics. [Gaussian calibration and composition](https://arxiv.org/abs/1605.02065) · [Federated gradient histograms](https://fedtree.readthedocs.io/en/stable/Frameworks.html)

This is a simulation with fixed client membership and preprocessing. The bounds apply to a single record replacement in a fixed training client, for one fit under the Gaussian mechanism. Benchmark repeats and different algorithms reuse the same public study dataset. Releasing several fitted private models or their outputs together on confidential data would require accounting for their combined privacy budget.

### Prediction and explanation measures

The selection rule weights the ten federated conditions equally and picks the algorithm with the highest **mean validation accuracy**. The held-out results show accuracy, ROC-AUC, precision, recall, F1 and probability error. Each private condition uses three fresh noise draws per partition. No-added-privacy federation uses one fit per partition and each centralized reference uses one fit.

The SHAP comparison uses the same ten input groups and validation reference records. It computes exact interventional contributions on the additive score each algorithm produces. Logistic and boosting explain log-odds. The forest explains the mean tree probability. The comparison uses ranked inputs instead of comparing SHAP magnitudes across those scales. [Tree-based SHAP and interventional explanations](https://www.nature.com/articles/s42256-019-0138-9)

Global stability uses all test records. Per-profile stability uses the same fixed sample of 512 test records for all models. It measures the share of leading nonzero inputs two fits have in common, up to three. When both explanations are empty, the comparison is excluded and the table reports the share of usable profiles. The code checks that the contributions reconstruct the score for every test record in every fit.

## Files and reproduction

| File | Contents |
| --- | --- |
| [ranking.json](ranking.json) | Validation-based selection, held-out averages and experiment settings |
| [performance.csv](performance.csv) | Mean performance for each algorithm, split and privacy setting |
| [per_fit.csv](per_fit.csv) | Validation accuracy and held-out metrics for individual fits |
| [shap_stability.csv](shap_stability.csv) | SHAP agreement after rerunning a condition, adding privacy, switching splits or changing the noise draw |

From the project root, run `python benchmark_algorithms.py --output results/algorithm_benchmark_recheck`. The runner uses the project’s existing NumPy dependency. Fresh noise draws produce some variation in the private scores.
