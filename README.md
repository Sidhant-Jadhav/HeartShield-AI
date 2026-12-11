# HeartSheild AI

HeartSheild AI is an educational cardiovascular disease classification project. It studies how splitting training records across five simulated healthcare clients and adding differential privacy affect prediction accuracy and the consistency of SHAP explanations. The dashboard uses saved **logistic regression** models trained under centralized, federated IID, and federated Non-IID conditions. Its predictions refer to the labels in the study dataset.

## Try the dashboard https://heart-shield-ai-sepia.vercel.app/

Download or clone the repository and open `Dashboard.html` in a browser. The offline build embeds the models and runs locally. The GitHub Pages entry point is `docs/index.html`.

- **Overview** runs the centralized, federated IID, and federated Non-IID baselines on the same fictional profile. Open **View explanation** to see the three leading inputs in plain language and the signed SHAP chart.
- **Compare Models** shows held-out test performance, average SHAP importance, and how consistently the models highlighted the same inputs.
- **Compare graph** draws a separate line for each selected model across the same 24 test profiles. Use the slider or tap a point to inspect the exact model scores. The profiles are ordered by the centralized score.
- **About the study** describes how the models were trained and links to the evaluator guide.

[IEEE study report](docs/Study%20Report%20and%20Evaluator%20Guide.pdf) · [Editable report and figure sources](reporting/ieee/README.md) · [Developer Guide](docs/Developer%20Guide.pdf)

## Study design

The [Cardiovascular Disease dataset](https://www.kaggle.com/datasets/sulianova/cardiovascular-disease-dataset) contains 70,000 supplied records. The pipeline excluded 1,395 records that failed validity checks and 24 duplicates, leaving 68,581. It converted age from days to years, derived BMI from height and weight, and encoded the measurements and categorical answers in a fixed input order. [Data lineage and checksums](DATA/README.md)

| Dataset | Records | Role |
| --- | ---: | --- |
| Training | 48,006 | Fit model weights. The federated runs split these records among five clients. |
| Validation | 6,858 | Monitor training, provide the SHAP reference, and select the classifier in the separate algorithm benchmark. |
| Held-out test | 13,717 | Evaluate prediction performance and explanations on the same records across conditions. |

```mermaid
flowchart LR
  Raw["Public dataset"] --> Prep["Validate, deduplicate and encode"]
  Prep --> Split["Stratified train / validation / test split"]
  Split --> Central["Pooled training records"]
  Split --> Clients["Five disjoint IID or Non-IID clients"]
  Central --> Base["Centralized baseline"]
  Clients --> Local["Local training with optional gradient clipping and noise"]
  Local --> Avg["Server averages model weights"]
  Base --> Eval["Common test metrics and SHAP"]
  Avg --> Eval
  Eval --> UI["Offline dashboard and GitHub Pages"]
```

The IID clients have nearly equal shares of records with the disease label. The Non-IID clients have the same near-equal sizes but different label mixes. In the seed-11 Non-IID partition, the positive share ranges from **14.48% to 84.47%** across clients. This isolates label imbalance in the simulation. [Client counts and label shares](results/clients.csv)

## Why we made these technical decisions

| Decision | Reason and trade-off |
| --- | --- |
| **A centralized baseline plus fixed train, validation, and test splits** | Pooled training gives a reference for the federated results. A shared, stratified split keeps label balance comparable and lets every saved model face the same test records. A single source dataset and split limit what the results say about other populations. |
| **Bounded feature encoding and regularized logistic regression** | Fixed transforms keep Python and browser inputs in the same order and allow piecewise effects for measurements such as age and blood pressure. One small coefficient vector fits FedAvg and exact grouped SHAP. The additive model has limited ability to learn interactions across input groups. L2 regularization shrinks coefficients, with the intercept left unpenalized. [Feature encoding](src/data.py) · [Training](src/model.py) |
| **Five clients and a size-weighted FedAvg server** | Each client starts from the shared weights, fits on its own records, and returns a parameter vector. The server weights each vector by the client’s training record count. This models collaboration with local records and gives larger client datasets proportionate weight. Different label mixes can still make local updates point in different directions. [FedAvg paper](https://proceedings.mlr.press/v54/mcmahan17a.html) |
| **A common training schedule and five partition seeds** | Each federated condition uses 36 rounds and three local full-batch updates per round, with learning rate 1.5 and an L2 coefficient of 0.003. No-added-privacy and private fits share the same partition for a given seed. Changing the split or privacy budget while keeping training fixed makes differences easier to interpret. Fresh privacy noise adds variation even with fixed partitions. [Experiment runner](run_experiments.py) |
| **Client-side clipping and Gaussian noise** | Clipping bounds how much one record can affect a gradient. Adding noise before the client returns weights targets record-level privacy. Clipping changes the update, and stronger privacy adds more noise, which can reduce both score quality and explanation stability. [Privacy implementation](src/privacy.py) |
| **Accuracy at a common cutoff, with supporting metrics** | A cutoff of 0.50 makes the saved labels and accuracy checks easy to reproduce. ROC-AUC measures ranking across cutoffs. Precision, recall, F1, and the Brier score reveal differences that accuracy alone can miss. The cutoff is a project convention for a nearly balanced study dataset. [Evaluation code](src/evaluate.py) |
| **Exact grouped SHAP with a shared validation reference** | Contributions sum to the logistic score relative to the reference on the log-odds scale. Grouping encoded columns back into inputs such as blood pressure makes the explanation readable. Attribution describes how the model used inputs, while its magnitude and rank depend on the reference and the fitted model. [SHAP implementation](src/shap_values.py) |
| **A static dashboard with saved weights** | The browser can run the same inference offline or on GitHub Pages, and the entered profile stays in browser memory. Each available condition uses one saved representative fit, while the study charts aggregate repeat fits. Hosting a new model requires regenerating the HTML. [Dashboard source](dashboard/) |

### Privacy accounting and its scope

For a private fit, each local update clips the per-record gradient to an L2 norm of **3**. With a fixed client size of `n`, replacing one record can change the mean clipped gradient by at most `2 × 3 / n`. The implementation adds Gaussian noise to that mean before updating the local weights. It allocates a zCDP budget across **108 local updates per client** and converts the total to the chosen epsilon at **δ = 10⁻⁶**. At fixed delta, a smaller epsilon gives a tighter privacy bound and requires more noise. [Calibration code](src/privacy.py) · [Recorded budgets](results/dp_settings.json) · [Bun and Steinke on zCDP](https://arxiv.org/abs/1605.02065)

The target budget applies to a single private fit under fixed preprocessing, client assignment, client size, and record replacement. The implementation is a local simulation. A deployment would need separate controls for secure communication and access. Publishing outputs from multiple private runs on the same confidential records would require accounting for their combined privacy loss.

## Measured privacy and performance trade-off

![Line charts of accuracy and SHAP stability versus privacy setting for IID and Non-IID](reporting/figures/privacy_tradeoff.png)

The chart and table use the **51-fit dashboard benchmark**. The centralized reference is one fit. Each of the ten federated conditions averages five fits. SHAP stability below is the mean overlap among the three most influential inputs for the same profile across repeated fits, evaluated on 512 fixed test profiles. [Study results](results/study.json) · [Per-fit metrics](results/test_metrics.csv) · [SHAP comparisons](results/stability_pairs.csv)

| Privacy setting | ε | IID accuracy | Non-IID accuracy | IID SHAP overlap | Non-IID SHAP overlap |
| --- | ---: | ---: | ---: | ---: | ---: |
| No added privacy | — | 72.31% | 72.24% | 99.92% | 98.55% |
| Light | 4 | 72.34% | 72.28% | 95.77% | 95.64% |
| Moderate | 1 | 72.36% | 72.23% | 84.61% | 83.01% |
| Strong | 0.25 | 70.18% | 70.79% | 63.77% | 61.03% |
| Strongest | 0.05 | 65.70% | 62.98% | 53.27% | 59.69% |

- **Moderate privacy kept accuracy near the centralized baseline of 72.30%.** Explanation stability still fell. For IID, overlap dropped from 99.92% without added privacy to 84.61% at moderate privacy.
- **The strongest privacy setting had the largest accuracy cost in these runs.** Relative to no added privacy within each split, accuracy dropped by about 6.61 percentage points for IID and 9.26 for Non-IID, based on the displayed figures. The test ROC-AUC fell to 0.711 and 0.674 respectively, against 0.791 for the centralized baseline.
- **Why the global SHAP view initially selects IID with moderate privacy.** It gives the demo a private example whose test performance stayed close to the centralized fit, while still showing how much explanation stability can change. Overview presents all three baselines so the viewer has a reference before changing the privacy setting. [Study configuration](run_experiments.py)

### Why logistic regression is the dashboard classifier

![Validation and held-out accuracy for the four benchmark classifiers](reporting/figures/classifier_selection.png)

The separate classifier benchmark evaluated logistic regression, a multilayer perceptron, histogram gradient boosting, and a histogram random forest. Its predeclared rule was to select the highest mean **validation accuracy**, giving equal weight to the ten federated settings. Held-out accuracy served as a separate check. The tree classifiers aggregate histograms, while logistic regression and the MLP use FedAvg. The privacy budgets and partition design were matched across algorithms. [Classifier benchmark details](results/mlp_benchmark/README.md) · [Tree benchmark details](results/algorithm_benchmark/README.md)

| Classifier | Mean validation accuracy | Mean held-out accuracy |
| --- | ---: | ---: |
| **Logistic regression** | **70.67%** | 70.19% |
| Multilayer perceptron | 70.64% | **70.23%** |
| Gradient boosting | 70.50% | 70.10% |
| Random forest | 69.87% | 69.32% |

Logistic regression led the MLP by **0.03 percentage points on validation**. The MLP led by **0.04 percentage points on the held-out test set** and showed more stable explanations on average. These small margins support following the validation rule while retaining the simpler model and its exact browser-side explanations. The classifier benchmark used independent private fits, so its averaged scores and SHAP results belong to a separate run from the dashboard study above.

### What the explanation and prediction graphs show

For encoded inputs `x`, the model forms an additive score from an intercept and weighted inputs, then applies the sigmoid. SHAP compares each encoded input with its validation-reference value. The signed terms for each input group add up to the change from the reference logit. The global chart averages the absolute contributions on test records. The stability report measures agreement of the top three inputs per profile, overlap of the global top three, and Spearman agreement across the full global rankings. [SHAP result files](results/shap/README.md) · [Original SHAP paper](https://proceedings.neurips.cc/paper/2017/hash/8a20a8621978632d76c43dfd28b67767-Abstract.html)

![Predicted scores for three saved logistic models on 24 shared held-out profiles](reporting/figures/prediction_profiles.png)

The line chart uses the saved representative coefficients and the same 24 held-out profiles for each line. The horizontal axis orders the profiles by the centralized score. At a given position, the vertical gap shows how far the models’ scores differ on that profile. These scores illustrate model behavior on a fixed sample. The accuracy table above uses the full test split.

## Sample test cases

Run these checks against the supplied `Dashboard.html`. The score column gives the reference values from the [saved example predictions](results/shap/example_contributions.csv) or the line chart. The same fictional profiles are available through the buttons in Overview.

| Case | What to do | Expected result |
| --- | --- | --- |
| **A. Lower-scoring example** | Load **example A** (age 44, blood pressure 112/72) and select **Show prediction**. Open the centralized explanation. | The three baselines predict **Without recorded cardiovascular disease**. The centralized score is **16.16%**. Its leading SHAP inputs are upper blood pressure, age, and lower blood pressure. |
| **B. Higher-scoring example** | Load **example B** (age 61, blood pressure 153/94) and select **Show prediction**. Open the centralized explanation. | The three baselines predict **With recorded cardiovascular disease**. The centralized score is **95.23%**. Upper blood pressure, cholesterol, and age lead its SHAP explanation. |
| **C. Borderline prediction** | Load the **borderline example** (age 55, blood pressure 127/82), predict, then use **Compare predictions** with **Centralized baseline** and **Federated IID · Moderate**. | The centralized fit predicts **with** at **55.38%**. The IID moderate fit predicts **without** at **47.65%**. The same profile falls on different sides of the 50% cutoff. |
| **D. Compare the lines** | On **Compare graph**, choose **Centralized baseline**, **Federated IID · Moderate**, and **Federated Non-IID · Strongest**. Generate the graph and inspect **profile 13**. | Three colored lines appear. The displayed values are **42.45%**, **40.65%**, and **2.25%** in that order. A selection with fewer than two models prompts for another choice. |
| **E. Validate the form** | Load example A, change the upper blood pressure to **70** while the lower stays **72**, and select **Show prediction**. | The form asks you to check the pressure readings. Changing a profile clears its earlier prediction so a new result uses the current inputs. |
| **F. Check SHAP additivity** | In the example contributions CSV, filter to `central` and `lower`. Add the ten SHAP values to the reference logit. | The sum is approximately **−1.64654** log-odds. Applying the sigmoid recovers the **16.16%** centralized score. |

## Reproduce the study and figures

Create a Python 3.11 or newer environment in the **HeartSheild-AI** folder. These PowerShell commands set up the dependencies and regenerate the dashboard from the supplied study and dataset.

```powershell
py -3.11 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
.\.venv\Scripts\python.exe run_experiments.py --dashboard-only
```

On macOS or Linux, create the environment with `python3 -m venv .venv` and use `.venv/bin/python` for the remaining commands.

- Run `python run_experiments.py` for a full rerun. It writes new metrics, saves new representative weights, and builds the dashboard. Preserve a copy of `results/` to keep the delivered run. Private fits use fresh noise.
- Run `python export_data_stages.py` to recreate the stage-by-stage dataset exports and client partition files.
- Run `python export_model_results.py` to recreate the individual saved-model, DP, and SHAP exports from the current study. [Single-model training commands](training/README.md)
- To rebuild the figures, install the optional plotting dependency with `python -m pip install matplotlib==3.10.8`, then run `python reporting/build_readme_figures.py`. The training dependency list stays small, and the PNGs are committed with the README.

## Publish to GitHub Pages

1. Create an empty GitHub repository, for example **heartsheild-ai**. Leave the automatic README and `.gitignore` unselected because this folder already contains them. GitHub Free supports Pages for public repositories. [GitHub Pages publishing options](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site)
2. In PowerShell, open the **HeartSheild-AI** folder and run the following commands. Replace the remote with your repository URL.

```powershell
git init -b main
git add .
git status --short
git commit -m "Add HeartSheild AI"
git remote add origin https://github.com/YOUR-USERNAME/heartsheild-ai.git
git push -u origin main
```

3. In GitHub, go to **Settings → Pages**. Select **Deploy from a branch**, then choose **main** and **/docs** and save. When deployment finishes, select **Visit site**. [GitHub branch publishing instructions](https://docs.github.com/en/pages/getting-started-with-github-pages/configuring-a-publishing-source-for-your-github-pages-site#publishing-from-a-branch)

Pages serves `docs/index.html` and the PDF guides. The `docs/.nojekyll` marker serves the generated files as static content. The rest of the repository remains accessible through GitHub according to the repository’s visibility, including the supplied data and results in a public repository.

## Project structure

| Path | Contents |
| --- | --- |
| [Dashboard.html](Dashboard.html) and [docs/index.html](docs/index.html) | Offline dashboard and GitHub Pages entry point |
| [dashboard/](dashboard/) | Source markup, styles, browser inference, and interactive charts |
| [DATA/](DATA/) | Raw CSV, processed data, per-client partitions, and file checksums |
| [src/data.py](src/data.py) | Validation, deduplication, feature encoding, and data partitioning |
| [src/model.py](src/model.py), [src/privacy.py](src/privacy.py) | Local gradients, FedAvg, and Gaussian noise calibration |
| [src/shap_values.py](src/shap_values.py), [src/evaluate.py](src/evaluate.py) | Grouped contributions, test metrics, and explanation agreement |
| [run_experiments.py](run_experiments.py) | Benchmark runner and dashboard builder |
| [training/](training/) and [models/](models/) | Individual training entry points and representative model weights |
| [results/](results/) | Main 51-fit study, additional classifier benchmarks, and exact SHAP exports |
| [reporting/](reporting/) | README figures, IEEE report source, and reproducible figures |
| [docs/](docs/) | Published static assets and evaluator and developer guides |
