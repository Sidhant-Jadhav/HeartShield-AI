# IEEE study report

The [published PDF](../../docs/Study%20Report%20and%20Evaluator%20Guide.pdf) uses the IEEEtran conference class in its two-column US Letter layout. Edit [study_report.tex](study_report.tex) to revise the manuscript or replace the project-team byline with your author names and affiliations. The eleven vector figures are in [figures/](figures/).

| Figure | Evidence shown |
| --- | --- |
| Data workflow | Cleaning, encoding, and fixed study splits |
| Client distributions | IID and Non-IID positive-label shares |
| Federated round | Five local client updates, optional privacy noise, and server averaging |
| Test metrics | Accuracy, ROC-AUC, precision, recall, F1, and Brier score by privacy setting |
| Evaluation curves | Validation progress and held-out ROC curves |
| Confusion matrices | Recorded versus predicted labels for three representative fits |
| SHAP contributions | Global importance and the signed borderline example |
| SHAP stability | Repeat runs, private versus no-added-privacy fits, and IID versus Non-IID fits |
| Classifier selection | Validation and held-out accuracy across ten federated conditions |
| Paired predictions | Archived label agreement and score correlation |
| Saved prediction lines | Shared held-out profile scores as shown in the dashboard |

To regenerate the figures, run these commands from the project root in the Python environment used for reporting.

```text
python -m pip install matplotlib==3.10.8
python reporting/ieee/build_figures.py
```

To compile the report, use an IEEEtran-equipped TeX distribution. Change into `reporting/ieee` and run `pdflatex -interaction=nonstopmode -halt-on-error study_report.tex` twice to resolve cross-references. Place the verified PDF at `docs/Study Report and Evaluator Guide.pdf` to update the dashboard link target.

The figure script uses `results/study.json`, the client and SHAP exports, the separate classifier benchmark, and the line-chart values embedded in `docs/index.html`. It reads the delivered experiment snapshots to produce the figures.
