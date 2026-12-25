# Ensemble Learning from Scratch

Binary classification with **five ensemble methods implemented manually in NumPy**: Voting, Bagging, AdaBoost, Gradient Boosting and Stacking. Each method has its own Jupyter Notebook, and a main notebook compares all of them with a single decision tree.

## Notebooks

| # | Notebook | Content |
|---|----------|---------|
| 0 | [`00_Main_Comparison.ipynb`](00_Main_Comparison.ipynb) | **Main notebook**: all methods side by side (metrics, decision boundaries, scikit-learn check) |
| 1 | [`01_Voting.ipynb`](01_Voting.ipynb) | Hard and soft voting over logistic regression, a decision tree and KNN |
| 2 | [`02_Bagging.ipynb`](02_Bagging.ipynb) | 50 trees trained on bootstrap samples |
| 3 | [`03_AdaBoost.ipynb`](03_AdaBoost.ipynb) | 50 weighted decision stumps |
| 4 | [`04_Gradient_Boosting.ipynb`](04_Gradient_Boosting.ipynb) | 50 small trees fitted to residuals |
| 5 | [`05_Stacking.ipynb`](05_Stacking.ipynb) | Logistic regression meta-model on out-of-fold predictions |

Every notebook is saved **with its outputs**, so the results show directly on GitHub.

## Pipeline

1. **Dataset**: 100 synthetic 2D points generated with NumPy (fixed seed). The label is 1 inside a noisy circle. No internet connection is needed.
2. **Preprocessing**: stratified 70/30 train/test split, then `PolynomialFeatures(degree=2)` and `StandardScaler` fitted on the training set only.
3. **Training**: all models and ensembles are written in NumPy. Scikit-learn is used for preprocessing and for a final sanity check.
4. **Evaluation**: Loss (Binary Cross-Entropy), Accuracy, Precision, Recall and F1 Score.
5. **Visualization**: loss plots and decision boundaries.

## How Each Method Combines Models

| Method | Training | Combination |
|--------|----------|-------------|
| Voting | Different models, same data | Average of probabilities (soft) or votes (hard) |
| Bagging | Same model, bootstrap samples | Average of trees |
| AdaBoost | One after another, with larger weights on mistakes | Weighted vote, `α = ½ ln((1−ε)/ε)` |
| Gradient Boosting | One after another, fitted to residuals `y − p` | Sum of trees × learning rate |
| Stacking | Different models with 5-fold cross-validation | Learned by a meta-model |

## Results (Test Set)

| Method | Loss | Accuracy | Precision | Recall | F1 |
|--------|------|----------|-----------|--------|----|
| Single Tree (baseline) | 0.7675 | 0.9667 | 1.0000 | 0.9091 | 0.9524 |
| Voting (soft) | **0.1301** | 0.9667 | 1.0000 | 0.9091 | 0.9524 |
| Bagging | 0.1450 | 0.9667 | 1.0000 | 0.9091 | 0.9524 |
| AdaBoost | 0.6513 | 0.9667 | 1.0000 | 0.9091 | 0.9524 |
| Gradient Boosting | 0.1708 | 0.9667 | 1.0000 | 0.9091 | 0.9524 |
| Stacking | 0.1516 | 0.9667 | 1.0000 | 0.9091 | 0.9524 |

Every method misclassifies one test sample out of 30, so the classification metrics are identical and the test set is too small to rank the methods by accuracy. The loss shows the difference: most ensembles give much better probabilities than a single tree, while AdaBoost becomes overconfident after about 10 rounds.

## Requirements

```
numpy
matplotlib
scikit-learn
```

## How to Run

Open any notebook in Kaggle, Colab or Jupyter and choose **Run All**. Each notebook stands on its own.
