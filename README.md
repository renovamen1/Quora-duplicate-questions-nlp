# Quora Duplicate Questions NLP

## Research question

How far can classical lexical, syntactic, and statistical representations take us on semantic duplicate detection, and what specific linguistic phenomena cause surface-level models to fail?

Target Metrics: Log-Loss is used(the original competition metric, which tests probability calibration) alongside F1-Score and ROC-AUC (since the dataset is moderately imbalanced at ~37% duplicates).

Run the notebooks in order:

1. `notebooks/01_eda_and_graph_split.ipynb` explores the data and creates question-ID-disjoint splits.
2. `notebooks/02_classical_baselines.ipynb` compares classical baselines and feature groups.
3. `notebooks/03_error_analysis.ipynb` evaluates calibration and inspects exported errors.

The source helpers can also be imported directly from the repository root, for example `from src.split import split_by_question_id`.

## Experiment summary

| Model / features | Validation F1 | Validation log-loss | Test F1 | Test log-loss |
|---|---:|---:|---:|---:|
| Baseline model with bow + no preprocess | 0.66 | Pending run | Pending run | Pending run |
| Bow + basic features+ no preprocess|0.71| — | 0.71 | — |
| Word TF-IDF + logistic regression | Pending run | Pending run | Pending run | Pending run |
| TF-IDF + lexical pair features | Pending run | Pending run | Pending run | Pending run |
| TF-IDF + lexical + syntactic features | Pending run | Pending run | Pending run | Pending run |

Metrics are intentionally left unfilled until the experiment is run against the downloaded data; no results are assumed or fabricated.

## Key findings to report

- Compare random pair-level evaluation with the question-ID-disjoint split before drawing conclusions. Shared question IDs can make pair-level scores optimistic.
- Report both thresholded F1 and probability-sensitive log-loss. Use the calibration plot to assess whether predicted probabilities are trustworthy.
- Use the error taxonomy in [REPORT.md](./REPORT.md) to distinguish lexical overlap, paraphrase, entity/number, and annotation ambiguity errors.
- Record the split seed, model settings, and threshold alongside each result so the comparison is reproducible.
