# Decision Tree Evaluation and Hyperparameter Tuning

An Iris classification experiment comparing a default DecisionTreeClassifier with a model selected by GridSearchCV.

## Experimental design

- Dataset: scikit-learn Iris dataset.
- Holdout: 20% test set, random_state=42.
- Search: five-fold cross-validation on training data, optimized for accuracy.

| Parameter | Candidate values |
| --- | --- |
| max_depth | 2, 3, 4, 5, 6, None |
| criterion | gini, entropy |
| min_samples_split | 2, 5, 10 |

The grid contains 36 combinations. Both models are evaluated on the held-out test set using accuracy, weighted precision, recall and F1, classification reports and confusion matrices.

## Reproduce

```bash
pip install jupyter scikit-learn matplotlib seaborn
jupyter notebook "Model Evaluation & Tuning.ipynb"
```

Run all cells to obtain the selected parameters and measured scores. Tuning does not guarantee improved test accuracy; the small dataset and single holdout limit generalization claims.
