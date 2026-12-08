# Final checklist – Question 3 (all 10 steps)
Legend: ✅ done and executed here · 🧑 needs your manual action · ⚠️ limitation

| # | Requirement | Status | Evidence |
|---|---|---|---|
| 1 | Load data + EDA | ✅ | `src/eda.py`, `notebooks/EDA.ipynb`, `results/01–06*.png`, `results/eda_output.txt` |
| 2 | Preprocessing + feature engineering | ✅ | `adult_utils.py` (imputer, one-hot, scaler, 3 derived features, ColumnTransformer/Pipeline, fit on train only) |
| 3 | Baseline sklearn model + metrics | ✅ | `src/baseline.py`; acc 0.8548, P 0.7433, R 0.6059, F1 0.6676, AUC 0.9068 (32,561-row Kaggle file) |
| 4 | AutoML (TPOT) ~30–60 min | ✅ ⚠️ | TPOT 1.1.0, 25.9 min search, 110 pipelines. ⚠️ Search ran on a 15,000-row subsample of the training split (1 CPU core), 25-min budget (slightly below the 30–60 min suggestion); a first full-data run died silently and was discarded |
| 5 | Model comparison | ✅ | `results/model_comparison.csv`, `08`, `09` plots |
| 6 | Save with joblib + reload check | ✅ | `models/best_model.joblib`; identical predictions/probabilities verified |
| 7 | FastAPI `/predict` | ✅ | Tested with valid, missing-optional, invalid, out-of-range input; matches direct model on 230/230 test rows (re-run on the Kaggle-data model); works in a clean virtualenv |
| 8 | Streamlit UI (inputs, prediction, test metric, top-5 importance) | ✅ | Tested headlessly against the live API (Streamlit AppTest). 🧑 Take real screenshots in a browser |
| 9 | Deploy to HF Spaces / Streamlit Cloud + live link | 🧑 | Instructions in README (single Streamlit Cloud deployment; the app starts the API itself). Tested here in a clean virtualenv with only `streamlit_app/requirements.txt`. **No live link exists** – only you can deploy |
| 10 | Report | ✅ (text) 🧑 | Report delivered as a document; you must add screenshots, GitHub link, live link |

Also 🧑: push to GitHub; take screenshots (suggested places listed in the report); re-run once on your own machine to confirm the environment works.
Not tested: browser rendering of Streamlit (only headless), and the actual Hugging Face / Streamlit Cloud builds.
