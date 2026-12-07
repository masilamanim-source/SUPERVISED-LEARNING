"""
Supervised Model Comparison - Breast Cancer Wisconsin (Diagnostic) dataset.

Compares Logistic Regression, Decision Tree, Random Forest, SVM and
Gradient Boosting using a fair, reproducible protocol:
  * one stratified train/test split (fixed seed), test set untouched until the end
  * stratified 5-fold cross-validation on the training set (fixed seed)
  * hyperparameter tuning (GridSearchCV / RandomizedSearchCV) for 4 models
  * accuracy, precision, recall, F1, ROC-AUC, confusion matrix on the test set
  * train-vs-CV-vs-test gap as an overfitting check

Run:  python model_comparison.py
"""
import warnings
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")  # save figures without needing a display
import matplotlib.pyplot as plt

from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import (train_test_split, StratifiedKFold,
                                     GridSearchCV, RandomizedSearchCV,
                                     cross_validate)
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, GradientBoostingClassifier
from sklearn.svm import SVC
from sklearn.metrics import (accuracy_score, precision_score, recall_score,
                             f1_score, roc_auc_score, roc_curve,
                             confusion_matrix, ConfusionMatrixDisplay)

warnings.filterwarnings("ignore")
SEED = 42
np.random.seed(SEED)

# ------------------------------------------------------------------ 1. DATA
data = load_breast_cancer(as_frame=True)
X, y = data.data, data.target          # target: 1 = benign, 0 = malignant
print("Dataset shape:", X.shape)
print("Missing values:", int(X.isnull().sum().sum()))
print("Class balance:\n", y.value_counts(normalize=True).round(3).to_string(), "\n")

X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.2, stratify=y, random_state=SEED)

cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=SEED)

# ---------------------------------------------------------------- 2. MODELS
# Scale-sensitive models (LR, SVM) get a StandardScaler inside the pipeline,
# so scaling is fit only on training folds (no data leakage).
models = {
    "Logistic Regression": (
        Pipeline([("sc", StandardScaler()),
                  ("clf", LogisticRegression(max_iter=2000, random_state=SEED))]),
        {"clf__C": [0.01, 0.1, 1, 10, 100]}, "grid"),
    "Decision Tree": (
        DecisionTreeClassifier(random_state=SEED),
        {"max_depth": [2, 3, 4, 5, 7, None],
         "min_samples_leaf": [1, 3, 5, 10]}, "grid"),
    "Random Forest": (
        RandomForestClassifier(random_state=SEED, n_jobs=-1),
        {"n_estimators": [100, 200, 300, 500],
         "max_depth": [None, 4, 6, 8, 12],
         "min_samples_leaf": [1, 2, 4],
         "max_features": ["sqrt", "log2"]}, "random"),
    "SVM (RBF)": (
        Pipeline([("sc", StandardScaler()),
                  ("clf", SVC(probability=True, random_state=SEED))]),
        {"clf__C": [0.1, 1, 10, 100],
         "clf__gamma": ["scale", 0.001, 0.01, 0.1]}, "grid"),
    "Gradient Boosting (extra)": (
        GradientBoostingClassifier(random_state=SEED),
        None, None),
}

# -------------------------------------------- 3. TUNE + CROSS-VALIDATE + TEST
rows, fitted, best_params = [], {}, {}
for name, (est, grid, kind) in models.items():
    if grid is None:
        est.fit(X_train, y_train)
        best = est
    else:
        if kind == "grid":
            search = GridSearchCV(est, grid, cv=cv, scoring="roc_auc", n_jobs=-1)
        else:
            search = RandomizedSearchCV(est, grid, n_iter=20, cv=cv,
                                        scoring="roc_auc", n_jobs=-1,
                                        random_state=SEED)
        search.fit(X_train, y_train)
        best, best_params[name] = search.best_estimator_, search.best_params_

    # cross-validated scores of the chosen model (train folds only)
    cvres = cross_validate(best, X_train, y_train, cv=cv, n_jobs=-1,
                           scoring=["accuracy", "f1", "roc_auc"])
    best.fit(X_train, y_train)
    pred = best.predict(X_test)
    proba = best.predict_proba(X_test)[:, 1]
    fitted[name] = (best, pred, proba)

    rows.append({
        "Model": name,
        "CV Acc": cvres["test_accuracy"].mean(),
        "CV Acc std": cvres["test_accuracy"].std(),
        "CV F1": cvres["test_f1"].mean(),
        "CV AUC": cvres["test_roc_auc"].mean(),
        "Train Acc": accuracy_score(y_train, best.predict(X_train)),
        "Test Acc": accuracy_score(y_test, pred),
        "Precision": precision_score(y_test, pred),
        "Recall": recall_score(y_test, pred),
        "F1": f1_score(y_test, pred),
        "ROC-AUC": roc_auc_score(y_test, proba),
    })

res = pd.DataFrame(rows).set_index("Model")
res["Overfit gap (Train-CV)"] = res["Train Acc"] - res["CV Acc"]
res = res.sort_values("CV AUC", ascending=False)

pd.set_option("display.width", 220, "display.max_columns", 20)
print("=== Best hyperparameters ===")
for k, v in best_params.items():
    print(f"{k}: {v}")
print("\n=== Comparison table ===")
print(res.round(4).to_string())
res.round(4).to_csv("results_table.csv")

# ----------------------------------------------------------- 4. CONFUSION MATS
print("\n=== Confusion matrices (rows=actual, cols=predicted; 0=malignant, 1=benign) ===")
for name, (_, pred, _) in fitted.items():
    print(name, "\n", confusion_matrix(y_test, pred))

# ------------------------------------------------------------------- 5. PLOTS
fig, ax = plt.subplots(figsize=(7, 6))
for name, (_, _, proba) in fitted.items():
    fpr, tpr, _ = roc_curve(y_test, proba)
    ax.plot(fpr, tpr, label=f"{name} (AUC={roc_auc_score(y_test, proba):.3f})")
ax.plot([0, 1], [0, 1], "k--", alpha=.4)
ax.set(xlabel="False positive rate", ylabel="True positive rate",
       title="ROC curves (test set)")
ax.legend(loc="lower right", fontsize=8)
fig.tight_layout(); fig.savefig("roc_curves.png", dpi=150); plt.close(fig)

fig, axes = plt.subplots(1, len(fitted), figsize=(4 * len(fitted), 3.6))
for a, (name, (_, pred, _)) in zip(axes, fitted.items()):
    ConfusionMatrixDisplay(confusion_matrix(y_test, pred),
                           display_labels=["malignant", "benign"]).plot(
        ax=a, colorbar=False, cmap="Blues")
    a.set_title(name, fontsize=9)
fig.tight_layout(); fig.savefig("confusion_matrices.png", dpi=150); plt.close(fig)

ax = res[["CV Acc", "Test Acc", "F1", "ROC-AUC"]].plot.bar(figsize=(9, 5), rot=20)
ax.set_ylim(0.88, 1.01); ax.set_title("Model comparison")
plt.tight_layout(); plt.savefig("model_comparison.png", dpi=150); plt.close()

# ----------------------------------------------------- 6. RECOMMENDATION
# Choose by cross-validated AUC (not the test set, to avoid selecting on test
# data); a small train-CV gap and high recall on malignant cases break ties.
best_name = res["CV AUC"].idxmax()
print(f"\nRecommended model: {best_name}")
print(res.loc[best_name, ["CV AUC", "CV Acc", "Test Acc", "F1", "ROC-AUC",
                          "Overfit gap (Train-CV)"]].round(4).to_string())
