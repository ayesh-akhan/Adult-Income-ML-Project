"""Step 4: AutoML with TPOT 1.1. The search sees ONLY the training split (internal 3-fold CV).
The test set is touched once, after the search has finished, for the final comparison."""
import sys, time, json
sys.path.insert(0, ".")
import joblib, numpy as np, pandas as pd, tpot
from sklearn.pipeline import Pipeline
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, roc_auc_score
from adult_utils import *

def main():
    MAX_MINS = int(sys.argv[1]) if len(sys.argv) > 1 else 30
    X_train, X_test, y_train, y_test = joblib.load("data/split.joblib")

    # Preprocessing is fitted on the training data only, then TPOT searches for the best model on top of it.
    prep = build_preprocessor(True).fit(X_train)
    Xtr = prep.transform(X_train)
    print("TPOT version:", tpot.__version__, "| features:", Xtr.shape, flush=True)

    # search on a stratified 15,000-row subsample of the TRAINING split (1 CPU core); best pipeline is refit on all training rows below
    from sklearn.model_selection import train_test_split as _tts
    Xs, _, ys, _ = _tts(Xtr, y_train, train_size=15000, stratify=y_train, random_state=RANDOM_STATE)
    est = tpot.TPOTClassifier(search_space="linear-light", scorers=["roc_auc"], scorers_weights=[1],
                              cv=3, max_time_mins=MAX_MINS, max_eval_time_mins=3, n_jobs=1,
                              population_size=10, random_state=RANDOM_STATE, verbose=2)
    t0 = time.time(); est.fit(Xs, ys); search_time = time.time() - t0
    print(f"\nSearch finished in {search_time/60:.1f} min", flush=True)

    best = est.fitted_pipeline_
    best.fit(Xtr, y_train)   # refit winner on the full training split
    print("BEST PIPELINE:\n", best, flush=True)
    full = Pipeline([("prep", prep), ("automl", best)])          # preprocessing + AutoML model together

    # time to refit ONLY the winning pipeline once (fair 'training time' vs the baseline)
    from sklearn.base import clone
    t0 = time.time(); clone(best).fit(Xtr, y_train); refit_time = time.time() - t0

    pred = full.predict(X_test); proba = full.predict_proba(X_test)[:, 1]
    m = dict(model="TPOT best pipeline", accuracy=accuracy_score(y_test, pred), precision=precision_score(y_test, pred),
             recall=recall_score(y_test, pred), f1=f1_score(y_test, pred), roc_auc=roc_auc_score(y_test, proba),
             search_time_min=search_time/60, train_time_sec=refit_time, pipeline=str(best).replace("\n", " "),
             n_steps=len(best.steps) if hasattr(best, "steps") else 1)
    print(json.dumps(m, indent=2), flush=True)
    json.dump(m, open("results/tpot_metrics.json", "w"), indent=2)
    joblib.dump(full, "models/tpot_pipeline.joblib")
    try:
        ev = est.evaluated_individuals
        ev.to_csv("results/tpot_evaluated_individuals.csv"); print("evaluated pipelines:", len(ev), flush=True)
        print(ev.sort_values(ev.columns[ev.columns.str.contains("roc_auc")][0], ascending=False).head(5).iloc[:, :6].to_string(), flush=True)
    except Exception as e:
        print("could not export evaluated individuals:", e)
    print("DONE", flush=True)


if __name__ == "__main__":
    import traceback
    try:
        main()
    except BaseException:
        traceback.print_exc(); sys.stdout.flush(); raise
