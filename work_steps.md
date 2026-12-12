# this covers my working and approaches in chronological order

1. In `notebooks/01_eda_and_graph_split.ipynb` , i explored the dataset, did EDA, and to keep connected questions in the same split to prevent data lekage. i also identified and learned how to import dataset splitter fn from src/split.py and call it in the EDA notebook.

2. In `models/01_baseline model.ipynb`,i just imported the updated lekage free dataset from '01_eda_and_graph_split.ipynb'.
split in train_df, val_df, test_df. did almost no preprocessing and feature engineering. grouped question1 and question2 of train_df to questions. and directly applied bag of words uisng count vectorizer. i used the whole train_df. so, i used scipy sparse matirx instead of convereting them to numpy as converting matirx of shape (290782, 145312) was too big for memory to handle. then, i applied logistic regression and linearSVC(svm) and evaluated on validation set. the baseline macro avg f1_score was 0.65 and avg accuracy was ~0.70. it was enough to build a basline evaluation metric to improve upon. so evaluation on test set was skipped.  

3. In `models/02_bow with basic features.ipynb`, 


4. In `models/03_bow with adv preprocessing.ipynb`,

|Buildups | Validation F1(macro_avg)|
|---|---:| 
|V1(preprocess + basic_features + bow) | 0.71 |
|V1 + ngram_range=(1,2) | 0.70|
|V2 = V1+ token features + no ngram | 0.73 |
| V3  = V2 + length features                             | 0.73     |
| V3  +     fuzzy features                                                       | 0.74         |