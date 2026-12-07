"""Steps 5-6: compare baseline vs TPOT, pick the best by TRAIN cross-validation, save it,
verify the reload, and compute permutation feature importance. Also writes choices.json for the API/UI."""
import sys, json, time
sys.path.insert(0, ".")
import joblib, numpy as np, pandas as pd, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from sklearn.model_selection import cross_val_score, StratifiedKFold
from sklearn.inspection import permutation_importance
from sklearn.metrics import roc_curve, roc_auc_score
from adult_utils import *

X_train, X_test, y_train, y_test = joblib.load("data/split.joblib")
base = joblib.load("models/baseline_logreg.joblib"); auto = joblib.load("models/tpot_pipeline.joblib")
bm = json.load(open("results/baseline_metrics.json")); am = json.load(open("results/tpot_metrics.json"))

# 1) model selection uses TRAINING data only (3-fold CV ROC-AUC); the test set is not used to choose
cv = StratifiedKFold(3, shuffle=True, random_state=RANDOM_STATE)
cvs = {n: cross_val_score(m, X_train, y_train, cv=cv, scoring="roc_auc").mean() for n, m in [("baseline", base), ("automl", auto)]}
print("train CV ROC-AUC:", cvs)
best_key = max(cvs, key=cvs.get); best, bmet = (base, bm) if best_key == "baseline" else (auto, am)
print("SELECTED:", best_key)

# 2) comparison table + charts (test set)
cols = ["accuracy", "precision", "recall", "f1", "roc_auc", "train_time_sec"]
table = pd.DataFrame([{k: bm[k] for k in cols}, {k: am[k] for k in cols}], index=["Logistic Regression (baseline)", "TPOT best pipeline"])
table["train_cv_roc_auc"] = [cvs["baseline"], cvs["automl"]]
table.to_csv("results/model_comparison.csv"); print(table.round(4).to_string())
ax = table[["accuracy", "precision", "recall", "f1", "roc_auc"]].T.plot.bar(figsize=(9, 5), rot=0)
ax.set_ylim(0.5, 1); ax.set_title("Baseline vs AutoML on the same untouched test set"); plt.tight_layout(); plt.savefig("results/08_model_comparison.png", dpi=130); plt.close()
plt.figure(figsize=(6, 5))
for name, m in [("Baseline LogReg", base), ("TPOT best", auto)]:
    p = m.predict_proba(X_test)[:, 1]; f, t, _ = roc_curve(y_test, p); plt.plot(f, t, label=f"{name} (AUC={roc_auc_score(y_test, p):.4f})")
plt.plot([0, 1], [0, 1], "k--"); plt.xlabel("False positive rate"); plt.ylabel("True positive rate"); plt.legend(); plt.title("ROC curves (test)")
plt.tight_layout(); plt.savefig("results/09_roc_curves.png", dpi=130); plt.close()

# 3) save best model (full pipeline = preprocessing + classifier) and verify the reload
joblib.dump(best, "models/best_model.joblib")
loaded = joblib.load("models/best_model.joblib")
same_pred = np.array_equal(best.predict(X_test), loaded.predict(X_test))
same_proba = np.allclose(best.predict_proba(X_test), loaded.predict_proba(X_test))
print("RELOAD CHECK -> identical predictions:", same_pred, "| identical probabilities:", same_proba)
assert same_pred and same_proba

# 4) permutation importance on RAW input columns (12), full pipeline, test set, scoring = ROC-AUC, 10 repeats
t0 = time.time()
pi = permutation_importance(loaded, X_test, y_test, scoring="roc_auc", n_repeats=10, random_state=RANDOM_STATE, n_jobs=1)
imp = pd.DataFrame({"feature": X_test.columns, "importance": pi.importances_mean, "std": pi.importances_std}).sort_values("importance", ascending=False)
print(imp.round(4).to_string(index=False)); print(f"(permutation importance took {time.time()-t0:.0f}s)")
imp.to_csv("results/feature_importance.csv", index=False)
plt.figure(figsize=(7, 5)); i5 = imp.iloc[::-1]; plt.barh(i5["feature"], i5["importance"], xerr=i5["std"]); plt.xlabel("Drop in test ROC-AUC when column is shuffled")
plt.title("Permutation importance (raw features)"); plt.tight_layout(); plt.savefig("results/10_permutation_importance.png", dpi=130); plt.close()

# 5) files the API / Streamlit read
bkey = best_key
info = dict(model_name="Logistic Regression (baseline)" if bkey == "baseline" else "TPOT best pipeline",
            selection_rule="highest 3-fold CV ROC-AUC on the training split",
            test_metrics={k: bmet[k] for k in ["accuracy", "precision", "recall", "f1", "roc_auc"]},
            comparison={"baseline": {k: bm[k] for k in cols}, "automl": {k: am[k] for k in cols}},
            importance_method="Permutation importance: each raw input column is shuffled 10 times on the held-out test set; "
                              "importance = mean drop in ROC-AUC of the full pipeline. Higher = the model relies on it more.",
            top5_features=imp.head(5).round(5).to_dict(orient="records"))
json.dump(info, open("models/model_info.json", "w"), indent=2)
df = load_data(); choices = {c: sorted(df[c].dropna().unique().tolist()) for c in CATEGORICAL}
choices["education-num"] = {int(r["education-num"]): r["education"] for _, r in df[["education", "education-num"]].drop_duplicates().iterrows()}
json.dump(choices, open("models/choices.json", "w"), indent=2); print("saved best_model.joblib, model_info.json, choices.json")
