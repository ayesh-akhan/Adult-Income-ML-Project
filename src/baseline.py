"""Steps 2-3: preprocessing + baseline Logistic Regression. All numbers are printed, nothing is hard-coded."""
import sys, time, json
sys.path.insert(0, ".")
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.metrics import (accuracy_score, precision_score, recall_score, f1_score, roc_auc_score,
                             confusion_matrix, ConfusionMatrixDisplay, classification_report)
from adult_utils import *

df = load_data()
X_train, X_test, y_train, y_test = split_data(df)
print("train/test:", X_train.shape, X_test.shape, "| positive rate train/test:", round(y_train.mean(),4), round(y_test.mean(),4))
joblib.dump((X_train, X_test, y_train, y_test), "data/split.joblib")

# --- ablation on TRAIN ONLY (5-fold CV): do the derived features help? (test set untouched)
cv = StratifiedKFold(5, shuffle=True, random_state=RANDOM_STATE)
for flag in (False, True):
    p = Pipeline([("prep", build_preprocessor(flag)), ("clf", LogisticRegression(max_iter=1000))])
    s = cross_val_score(p, X_train, y_train, cv=cv, scoring="roc_auc")
    print(f"CV ROC-AUC with derived features={flag}: {s.mean():.4f} +/- {s.std():.4f}")

# --- final baseline
baseline = Pipeline([("prep", build_preprocessor(True)), ("clf", LogisticRegression(max_iter=1000))])
t0 = time.time(); baseline.fit(X_train, y_train); fit_time = time.time() - t0
pred = baseline.predict(X_test); proba = baseline.predict_proba(X_test)[:, 1]
m = dict(model="Logistic Regression baseline", accuracy=accuracy_score(y_test, pred),
         precision=precision_score(y_test, pred), recall=recall_score(y_test, pred), f1=f1_score(y_test, pred),
         roc_auc=roc_auc_score(y_test, proba), train_time_sec=fit_time,
         n_features_after_preprocessing=int(baseline.named_steps["prep"].transform(X_test.head(5)).shape[1]),
         n_parameters=int(baseline.named_steps["clf"].coef_.size + 1))
print(json.dumps(m, indent=2)); print(classification_report(y_test, pred, target_names=["<=50K", ">50K"]))
cm = confusion_matrix(y_test, pred); print("confusion matrix [[TN FP],[FN TP]]:\n", cm)
ConfusionMatrixDisplay(cm, display_labels=["<=50K", ">50K"]).plot(cmap="Blues"); plt.title("Baseline confusion matrix (test)")
plt.tight_layout(); plt.savefig("results/07_baseline_confusion.png", dpi=130)
# majority-class reference to show why accuracy alone is misleading
print("Majority-class accuracy on test:", round(1 - y_test.mean(), 4))
json.dump(m, open("results/baseline_metrics.json", "w"), indent=2)
joblib.dump(baseline, "models/baseline_logreg.joblib")
