# Data pipeline

These are the data files used to trace the HeartSheild AI benchmark from the supplied CSV to each federated training client. The exporter and training runner share the same cleaning, encoding, and partitioning functions.

| Step | File or folder | Contents |
| --- | --- | --- |
| 1. Raw data | [raw/cardio_train.csv](raw/cardio_train.csv) | Original semicolon-separated file, **70,000 rows**. Kept byte-for-byte. |
| 2. Preprocessed data | [preprocessed/cardio_preprocessed.csv](preprocessed/cardio_preprocessed.csv) | **68,581** valid, unique records with readable measurements, age converted to years, and BMI added. |
| 3. Processed data | [processed/cardio_features.csv](processed/cardio_features.csv) | The exact encoded feature matrix for the **68,581** clean records. |
| 4. Train, validation, and test | [train.csv](partitions/train.csv), [validation.csv](partitions/validation.csv), [test.csv](partitions/test.csv) | **48,006** training rows, **6,858** validation rows, and **13,717** test rows. |
| 5. Federated clients | [IID](partitions/iid/) and [Non-IID](partitions/noniid/) | Five clients for each distribution and partition seed. Every client file contains the full encoded feature rows for that client. |
| 6. Training and evaluation results | [results/](../results/) | Saved model weights by condition in `study.json` and the recorded test metrics, training progress, and SHAP agreement in CSVs. |

## Trace one record

1. Find its original `id` in the raw CSV.
2. Find the same `id` in the preprocessed CSV to see its retained fields and derived BMI. The audit records 1,395 invalid rows and 24 duplicate profiles removed from the source.
3. Find the same `id` in the processed CSV to see the exact inputs passed to the model. The data has one `intercept` column, 30 encoded terms, and the binary `cardio` target. The `id` column is for record tracing.
4. Find the record in its train, validation, or test file. Only records in `train.csv` appear in client files. At each fixed seed and distribution, the five client files form a disjoint partition of `train.csv`.

Columns such as `age_ramp_29_40` are the centred ramp terms described by `src/data.py`. Columns such as `cholesterol_is_2` are centred category indicators. The feature columns appear in exactly the same order as the model weights in `results/study.json`.

## Open a client dataset

Start with [IID seed 11 client 1](partitions/iid/seed_11/client_1.csv) and [Non-IID seed 11 client 1](partitions/noniid/seed_11/client_1.csv). Seed 11 is stored as plain CSV for both distributions. The other four seeds (23, 37, 53, and 71) are stored as `.csv.gz` to keep the folder smaller. Each compressed file contains a complete CSV. Open it after decompression or read it directly with a gzip-aware reader.

File examples:

```text
partitions/iid/seed_11/client_1.csv
partitions/noniid/seed_11/client_1.csv
partitions/iid/seed_23/client_1.csv.gz
partitions/noniid/seed_71/client_5.csv.gz
```

There are **50 client files** in total. Each group of five at a fixed mode and seed is reused across the study’s privacy settings. The centralized baseline uses all of `train.csv`.

## Rebuild and verify

From the project root with the Python environment set up, run:

```powershell
python export_data_stages.py
```

This rebuilds the derived data files from `DATA/raw/cardio_train.csv`. The training runner reads the same raw file and applies the same transformations in memory. The export does not retrain the models. [manifest.json](manifest.json) records each data file’s SHA-256, exact row count, ordered schema, and client/split metadata. [results/clients.csv](../results/clients.csv) records the cohort sizes and label prevalence used by the saved experiment.

To train directly from the saved CSVs, use the [centralized, IID, or Non-IID training entry point](../training/README.md).

Dataset reference. [Svetlana Ulianova, Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset).
