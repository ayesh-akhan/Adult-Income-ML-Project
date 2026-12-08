"""Deployment helper. TPOT's winning pipeline contains TPOT helper objects (Passthrough / SkipTransformer) that do nothing
for this model, but they force the deployed API to install TPOT. This script rebuilds the same fitted model from plain
scikit-learn parts (Normalizer + LogisticRegression), PROVES the predictions are identical on the whole test set,
and saves it as models/best_model.joblib (the file the API loads). The original is kept as models/tpot_pipeline.joblib."""
import sys
sys.path.insert(0, ".")
import joblib, numpy as np
from sklearn.pipeline import Pipeline

X_train, X_test, y_train, y_test = joblib.load("data/split.joblib")
full = joblib.load("models/tpot_pipeline.joblib")                    # Pipeline([prep, automl])
prep, automl = full.steps[0][1], full.steps[1][1]
keep = [(n, s) for n, s in automl.steps if type(s).__module__.startswith("sklearn") and type(s).__name__ != "FeatureUnion"]
print("kept steps:", [(n, type(s).__name__) for n, s in keep])
slim = Pipeline([("prep", prep), ("automl", Pipeline(keep))])

same_pred = np.array_equal(full.predict(X_test), slim.predict(X_test))
same_proba = np.allclose(full.predict_proba(X_test), slim.predict_proba(X_test), atol=1e-12)
print("identical predictions:", same_pred, "| identical probabilities (1e-12):", same_proba)
assert same_pred and same_proba, "Not equivalent - do NOT use the slim model"
joblib.dump(slim, "models/best_model.joblib")
loaded = joblib.load("models/best_model.joblib")
assert np.array_equal(loaded.predict(X_test), full.predict(X_test)); print("saved models/best_model.joblib (scikit-learn only) and reload verified")
