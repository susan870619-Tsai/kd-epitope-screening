# Analysis code

Code for classifier benchmarking, model development and validation reported in:

> *Discovery of Key Epitopes in Kawasaki Disease through Systematic SARS-CoV-2 Peptide Screening*
> Communications Medicine, Manuscript ID COMMSMED-26-1690A-Z
> Corresponding author: Guan-Da Syu (guanda@gs.ncku.edu.tw)

SARS-CoV-2 peptide microarray profiling of plasma IgG and IgM in Kawasaki
disease (KD) and controls, with an independent validation cohort and a
MIS-C / COVID-19 cohort.

---

## Which script produces what

| Script | Output in the paper |
|---|---|
| `20261214_multi_model_comparison(DCA).py` | Supplementary Figure 1 — six-classifier benchmark and decision curve analysis |
| `2026Final KD predction model (paper use 7)_top30.py` | Figure 2 — model performance and feature stability; Figure 3a–3b — final coefficients and t-SNE |
| `clinical_predict -KD(2026).py` | Figure 4 — locked model applied to the independent validation cohort |
| `clinical_predict -MIS-C(2026).py` | Figure 5a–5b — locked model applied to the MIS-C and COVID-19 cohorts |

The scripts also write intermediate plots (for example per-marker bar-chart
grids and heatmaps) and diagnostic plots that are not reproduced as figures in
the paper, such as the regularization-strength sweep, the calibration curves,
the discovery-cohort ROC curve and the t-SNE embeddings at perplexity 40 and
50.

Two of these resemble published panels but are not them.
`Final_Model_BarChart_Grid_AllContributing.png` and
`MISC_12_markers_barchart.png` show the same markers as Figures 3c and 5c, but
are drawn with significance stars rather than the exact P values of the
published panels, and the bar-chart grid is drawn on the normalization of the
model input rather than that of the published panel. Figures 3c and 5c were
drawn separately; the values and exact P values underlying them are given in
Supplementary Data 1.

Code for the remaining analyses and figures is available from the
corresponding author on request.

---

## Requirements

Python 3.13.14. Install the pinned versions with:

```
pip install -r requirements.txt
```

These are the versions used for the reported analyses and match those stated
in the Methods section of the paper.

---

## Running the scripts

Each script reads its input and writes its output to paths set in a
configuration block near the **top of the file** (within the first ~100
lines). These are relative paths under `data/` and `output/`; place the input
workbooks accordingly or edit the paths for your own machine.

Run order matters: the two `clinical_predict` scripts load the locked model
saved by the main model script, so run

```
python "2026Final KD predction model (paper use 7)_top30.py"
```

first. It writes `final_model.joblib`, `final_scaler.joblib`,
`feature_names.joblib` and `risk_threshold.joblib` to `output/20260430/`,
which

```
python "clinical_predict -KD(2026).py"
python "clinical_predict -MIS-C(2026).py"
```

then read. The model, its coefficients and its threshold are applied
unchanged to both cohorts. `20261214_multi_model_comparison(DCA).py` is
independent of the other three.

Some output filenames carry dates or figure numbers from earlier drafts. The
table above is authoritative for which script produces which figure in the
published paper.

---

## Input format

Every input workbook has one row per subject, one numeric column per array
feature (562 columns: IgG and IgM against 281 peptides) and a `Group` column
holding the class label. No subject identifiers are used by the scripts.

| Script | Input workbook (`data/`) | Subjects | `Group` values |
|---|---|---|---|
| Main model | `2025KD predction model.xlsx` | 114 (discovery cohort) | `C`, `KD` |
| `clinical_predict -KD(2026).py` | `KD_test.xlsx` | 24 (independent validation cohort) | `C`, `KD` |
| `clinical_predict -MIS-C(2026).py` | `MIS-C_test  model.xlsx` | 16 | `COVID-19`, `MIS-C` |
| `20261214_multi_model_comparison(DCA).py` | `KD_all data.xlsx` | 138 (discovery and validation cohorts combined) | `C`, `KD` |

Feature columns are matched to the model by name, so the column names of the
validation workbooks must match those of the discovery workbook. A feature
missing from a validation workbook is filled with 0.

---

## Data

The participant data files are not in this repository. Individual-level
clinical records are not publicly available because the informed consent
obtained from participants and their guardians does not cover public release
of identifiable clinical data.

The underlying numerical values are published with the paper as
Supplementary Data: the peptide microarray intensities, the source data for
every figure, and the participant characteristics underlying Table 1 and the
Supplementary Tables. Requests for further data should be addressed to the
corresponding author, as described in the Data Availability statement of the
paper.

---

## Model parameters

L1-penalized multinomial logistic regression with the SAGA solver and
balanced class weights. The regularization strength was selected by a sweep
over C = 0.01–10 scored by macro F1 and fixed at C = 0.1. Model optimization
and stability testing used 100 iterations of stratified 80 % / 20 %
training–test splits (split seeds 42 + i). The final model was fitted on all
114 discovery subjects with random seed 42, and the classification threshold
was fixed at the value maximizing Youden's index in the discovery cohort
(risk score = 0.4891). t-SNE used perplexity 30, learning rate 200 and 1,500
iterations with a fixed seed (42).

The SAGA solver inside the 100-iteration validation loop is not seeded, so
selection frequencies of borderline markers and pooled metrics beyond the
reported precision can differ slightly between runs; the final model and its
threshold are unaffected.

---

## License

MIT License (see `LICENSE`).
