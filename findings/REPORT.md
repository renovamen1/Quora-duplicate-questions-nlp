# Quora Question Pairs: Technical Report

## Research question and evaluation design

This study asks whether lexical, IDF-weighted, and lightweight syntactic signals help classify Quora question pairs as duplicates, and whether measured performance remains reliable when evaluation prevents a question from appearing in more than one partition.

The Kaggle Quora Question Pairs data represents each example as two question IDs, two text fields, and a binary duplicate label. The unit of observation is a pair, but the unit of potential leakage is a question. A conventional random row split can place one question in training and a pair containing that same question in evaluation. To avoid this, each pair is treated as an edge in a graph whose vertices are question IDs. Connected components are assigned wholly to train, validation, or test. This is a deliberately conservative split: it tests generalization to questions not observed during fitting. Component sizes can make exact requested percentages unattainable, so the realized row counts should be reported.

The split is created by `src/split.py` and uses a fixed random seed. It does not stratify labels; class proportions and row counts must therefore be inspected after splitting. The validation set is used for model selection and threshold decisions. The test set is reserved for the final comparison.

## Models and measurements

Begin with a majority-class baseline to establish the value of the task distribution. Compare it with a word TF-IDF logistic-regression model, then add pairwise lexical features and IDF-weighted overlap. A final feature comparison may add POS/syntactic signals from `src/features.py`. Keep preprocessing and model-selection decisions inside the training/validation workflow; do not use test results to tune them.

The baseline notebook applies scikit-learn's default `CountVectorizer` to question text, builds a pair representation by horizontally concatenating the two questions' sparse bag-of-words vectors, and fits:

- Logistic regression with `solver="liblinear"` and `max_iter=10000`.
- `LinearSVC` with `max_iter=10000`.

Report F1 at the selected decision threshold and log-loss from the predicted probabilities. F1 summarizes the precision/recall trade-off for a particular threshold, while log-loss penalizes confident incorrect predictions. The calibration plot groups predictions into probability bins and compares each bin's mean predicted probability with its observed duplicate rate. Include the number of examples in each bin when interpreting the curve.

### Results

Populate this table . Keep settings and split seed fixed across rows.
 for each model, we have implemented two algorithms: logistic regression and SVM(LinearSVC)
 we would only be reporting the metrics for logistic regression because it performed 
 better on this dataset across all the different models. 

Since our dataset is imbalanced, to give the classes equal importance.  
we have  noted the metrics as macro average of accuracy and F1 score for  validation and test.  
 this would be a common  measure to evaluate performance across different builds and  versions of the model. 

| Model / features | Validation F1 | Validation log-loss | Test F1 | Test log-loss |
|---|---:|---:|---:|---:|
| Baseline model with bow + no preprocess|0.66| — | — | — |
| bow + basic features+ no preprocess|0.71| — | 0.71 | — |
| preprocess+bow+basic+adv features                                   | 0.74   |   | 0.73     |   |
| Word TF-IDF + logistic regression | — | — | — | — |
| TF-IDF + lexical pair features | — | — | — | — |
| TF-IDF + lexical + syntactic features | — | — | — | — |

No measured results are included here because the dataset is not bundled with the repository. Notebook 02 produces the model comparison plot, and notebook 03 produces the calibration plot; save or embed those notebook figures here after execution. For an auditable report, include the realized split sizes and class proportions with the figures.

## Error taxonomy

Inspect false positives and false negatives separately using the exports from notebook 03. Assign examples to one primary category, and allow an “ambiguous annotation” label when the source pair itself is unclear.

| Category | Typical failure | Likely signal limitation |
|---|---|---|
| Lexical-overlap false positive | The questions share many words but ask different things. | Bag-of-words and overlap features ignore compositional meaning and word order. |
| Paraphrase false negative | Different wording expresses the same intent. | Sparse lexical features do not represent semantic equivalence. |
| Entity or number mismatch | Questions differ by a person, place, date, product, or quantity. | High token overlap can obscure a small but decisive substitution. |
| Negation / scope mismatch | A negation or qualifier reverses or narrows the request. | Simple overlap and coarse syntax may not encode scope. |
| Broad versus specific intent | One question is a general form of the other. | The binary label may force a distinction that surface features do not capture. |
| Ambiguous or noisy label | The duplicate judgment is subjective or inconsistent. | Model error cannot be separated from annotation uncertainty without review. |

For each reviewed error, record the true label, predicted probability, thresholded prediction, category, and a short rationale. Prioritize high-confidence errors: they expose cases in which the model is not merely uncertain but systematically misled. Do not treat a handful of examples as estimates of category prevalence; use a documented sampling rule if reporting counts.

## Figures and interpretation

Include two plots from the notebooks:

1. **Model comparison:** validation and test F1 and log-loss by feature set. Keep metric scales labeled and do not compare scores from different split protocols as if they were directly equivalent.
2. **Calibration:** mean predicted probability against empirical duplicate frequency, with the diagonal as the ideal reference. Note bin counts or confidence intervals, especially for sparsely populated high-probability bins.

The question-ID-disjoint split answers a stricter generalization question than a random pair split. If its score is lower, the difference is evidence that pair-level evaluation benefited from repeated question identities; it is not, on its own, evidence that the features are defective. Conversely, strong scores do not establish semantic understanding. Error categories and calibration should qualify the headline metrics.

## Limitations and conclusion

Connected-component splitting can create very large components and uneven partitions, especially in a dataset with highly reused questions. The split helper preserves disjoint IDs but does not guarantee class balance or exact row proportions. POS features depend on an external NLTK tagger model and are a shallow syntactic approximation. Finally, the task's binary labels compress a nuanced notion of duplicate intent.

Conclude only after filling in the measured results: identify which feature groups improve held-out performance, whether calibration supports using the probabilities, and which error categories remain common in the reviewed sample. Report the seed, split sizes, class proportions, and decision threshold with those conclusions.
