# Model training

Run the commands below from the project root with the project Python environment active. Each command trains one model from the exact CSVs under [DATA](../DATA/README.md) and evaluates it on the shared test split.

| File | What it does | Data used for training |
| --- | --- | --- |
| `centralized.py` | Runs the centralized baseline with the entire training set treated as one cohort. | `DATA/partitions/train.csv` |
| `federated_iid.py` | Trains five simulated clients with similar positive-label prevalence and combines their weights with FedAvg. | `DATA/partitions/iid/seed_<seed>/client_*.csv*` |
| `federated_noniid.py` | Trains five simulated clients with deliberately different positive-label prevalence and combines their weights with FedAvg. | `DATA/partitions/noniid/seed_<seed>/client_*.csv*` |
| `run_fit.py` | Shared runner. Loads and verifies the exported data, trains one model, scores it, checks SHAP additivity, and writes a JSON result. | The requested training cohort plus `validation.csv` and `test.csv` |

```powershell
python -m training.centralized
python -m training.federated_iid --seed 11
python -m training.federated_noniid --seed 23 --epsilon 1
```

- Federated seeds are **11, 23, 37, 53, and 71**. Omitting `--epsilon` runs without differential privacy. Supported private budgets are **0.05, 0.25, 1, and 4**.
- These commands write new fits to `results/retrained/`. Use `--output path/to/fit.json` to choose a different destination. Each fit stores coefficients, the reference vector, validation AUC by checkpoint, test metrics, and mean absolute SHAP.
- The main experiment runner, `python run_experiments.py`, runs the original 51-fit study. After a full study run, use `python export_model_results.py` to refresh the separated model and explanation exports. Rebuild the data exports as well if the raw data or the feature schema changed.

## Shared implementation

| File | Responsibility |
| --- | --- |
| [src/model.py](../src/model.py) | Logistic updates, optional per-example clipping and Gaussian noise, and weighted FedAvg. |
| [src/privacy.py](../src/privacy.py) | Allowed budgets, display labels, clipping/delta constants, and zCDP calibration. |
| [src/shap_values.py](../src/shap_values.py) | Exact grouped SHAP for one or more feature vectors relative to the validation reference. |
| [src/tabular.py](../src/tabular.py) | Reads model-ready CSVs against the manifest and writes plain or gzip-compressed exports. |
| [src/evaluate.py](../src/evaluate.py) | Classification metrics, ROC data, and explanation agreement measurements. |

The committed [model files](../models/README.md) come from the delivered study. A new private fit uses fresh Gaussian noise and may produce different weights and metrics. The [recorded DP settings](../results/dp_settings.json) describe the fixed-size client, full-batch benchmark.
