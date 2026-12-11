# SHAP results

These are signed grouped SHAP contributions in **log-odds units**, computed with the same validation reference and encoded inputs as the project. Positive values move a model score toward the positive dataset label. Negative values move it in the other direction.

| File | What it contains |
| --- | --- |
| [global_importance.csv](global_importance.csv) | One row per condition and group. Includes the global rank, mean absolute SHAP across the original study's fits, and mean absolute SHAP for the representative saved fit. |
| [example_contributions.csv](example_contributions.csv) | Signed contributions for the three fictional dashboard profiles across all 11 saved models. Includes each model's baseline, logit, score, and predicted label. |
| [stability_summary.csv](stability_summary.csv) | Mean, sample standard deviation, and comparison count for global top-three overlap, Spearman rank agreement, and per-profile top-three overlap. |
| [held_out/](held_out/) | One compressed CSV per model, with all 13,717 held-out records. Includes record ID, actual and predicted labels, model score, logit, reference logit, and ten signed SHAP columns. |
| [../stability_pairs.csv](../stability_pairs.csv) | The original pair-level results used to calculate the stability summaries. |

Each file under `held_out/` is named for its condition ID. `central.csv.gz` is the centralized model. Names beginning `iid-` and `noniid-` match the [saved model index](../../models/index.json), including `off` and the four numeric epsilon budgets. Gzip files can be decompressed to ordinary CSVs.

For a held-out row, add its ten `shap_*` columns to `reference_logit` to recover `logit` up to floating-point rounding. The score is the sigmoid of that logit. Join using `id` to [the exported test dataset](../../DATA/partitions/test.csv) to find its encoded inputs.

`python export_model_results.py` regenerates these exports from the saved coefficients, the exported train/validation/test lineage, and the existing study summaries. The per-profile tables use the representative fit for each condition. They cover the models preserved in the original study snapshot.
