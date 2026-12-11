# Saved models

[index.json](index.json) maps each benchmark condition to its model file and corresponding held-out SHAP file. Each JSON stores the ordered feature names, feature groups, coefficients, validation reference, prediction threshold, privacy budget when applicable, and the saved fit's test metrics.

| Condition | Centralized | IID federated | Non-IID federated |
| --- | --- | --- | --- |
| No DP | [model.json](centralized/model.json) | [iid-off.json](iid/iid-off.json) | [noniid-off.json](noniid/noniid-off.json) |
| ε = 0.05 |  | [iid-0.05.json](iid/iid-0.05.json) | [noniid-0.05.json](noniid/noniid-0.05.json) |
| ε = 0.25 |  | [iid-0.25.json](iid/iid-0.25.json) | [noniid-0.25.json](noniid/noniid-0.25.json) |
| ε = 1 |  | [iid-1.json](iid/iid-1.json) | [noniid-1.json](noniid/noniid-1.json) |
| ε = 4 |  | [iid-4.json](iid/iid-4.json) | [noniid-4.json](noniid/noniid-4.json) |

The original study retained one representative set of coefficients per condition. The federated files contain the first fit, which used partition seed 11. The complete [per-fit metrics](../results/test_metrics.csv) cover all 51 fits. Condition averages in [study.json](../results/study.json) may differ from the metrics attached to a single saved model.

Run `python export_model_results.py` from the project root to re-create these files from the saved study without training again. To create new model weights from the exported train/client files, use the [separate training commands](../training/README.md).
