# Adult Income Prediction – End-to-End ML Project (Programming for AI, Midterm Q3)

Predicts whether a person's annual income is **>50K** from census data (Adult / Census Income dataset, 32,561 rows in the Kaggle file used).
Pipeline: EDA → preprocessing → Logistic Regression baseline → TPOT AutoML → comparison → joblib → FastAPI → Streamlit → deployment.

## Folder guide
| Path | Purpose |
|---|---|
| `adult_utils.py` | Shared loading, feature engineering and preprocessing pipeline (used by training, API and tests) |
| `data/adult-all.csv` | Dataset (headerless; mirror of UCI Adult). `data/split.joblib` = the fixed train/test split |
| `src/eda.py` · `src/baseline.py` · `src/automl_tpot.py` · `src/finalize.py` | Steps 1, 2-3, 4, and 5-6 as runnable scripts |
| `notebooks/EDA.ipynb`, `Model_Training.ipynb` | Executed notebooks (outputs included) |
| `models/best_model.joblib` | Saved full pipeline (preprocessing + classifier), scikit-learn parts only (`src/export_sklearn_only.py`); `tpot_pipeline.joblib` is the original TPOT object. `model_info.json` = test metrics + top-5 importance; `choices.json` = allowed category values |
| `api/main.py` | FastAPI service (`/predict`, `/health`, `/model-info`) |
| `streamlit_app/app.py` | Streamlit UI (calls the API only) |
| `results/` | All plots, tables and logs produced by the scripts |
| `Dockerfile`, `requirements*.txt` | Deployment of the API / environments |
| `VIVA_PREP.md`, `CHECKLIST.md` | Viva questions and the requirement-by-requirement checklist |

## Dataset
Kaggle "Adult Income Prediction Dataset" (https://www.kaggle.com/datasets/mosapabdelghany/adult-income-prediction-dataset), file `adult.csv`: 32,561 rows, 15 columns (dotted names such as `education.num`). Original source: UCI Adult (https://archive.ics.uci.edu/dataset/2/adult).
Put your download anywhere and convert it with `python src/prepare_kaggle_data.py path/to/adult.csv` (renames columns, writes `data/adult-all.csv`, prints a sanity report: expect 32,561 rows, 24,720 `<=50K`, 7,841 `>50K`). The original file is also kept as `data/adult_kaggle_original.csv`.
(An earlier run on a 48,842-row UCI mirror is archived in `data/original_uci_mirror/` and `results/old_uci_mirror_run/`; it is NOT the reported result.)

## Run locally (VS Code terminal, Python 3.12 recommended)
```bash
python -m venv venv && source venv/bin/activate        # Windows: venv\Scripts\activate
pip install -r requirements.txt
python src/eda.py            # Step 1
python src/baseline.py       # Steps 2-3  (also creates data/split.joblib)
python src/automl_tpot.py 25 # Step 4: 25-minute TPOT search (set minutes as you like)
python src/finalize.py       # Steps 5-6 + feature importance
uvicorn api.main:app --reload --port 8000                       # terminal A  -> http://127.0.0.1:8000/docs
streamlit run streamlit_app/app.py                              # terminal B  -> http://localhost:8501
```
Windows note: run `src/automl_tpot.py` from a terminal (not inside a notebook); TPOT uses Dask worker processes.
Results will differ slightly if you re-run TPOT (it is a stochastic search); the saved model in `models/` is the one reported.

## API
`POST /predict` example:
```json
{"age":50,"workclass":"Private","education_num":14,"marital_status":"Married-civ-spouse","occupation":"Exec-managerial",
 "relationship":"Husband","race":"White","sex":"Male","capital_gain":15000,"capital_loss":0,"hours_per_week":55,"native_country":"United-States"}
```
Response (actually returned in testing): `{"prediction":1,"income_class":">50K","message":"The model predicts this person earns MORE than $50,000 per year.","probability_over_50k":0.9998}`
Swagger UI: open `http://127.0.0.1:8000/docs` → `POST /predict` → *Try it out* → paste JSON → *Execute*.
Invalid input (unknown category, age out of range, missing fields) returns HTTP 422 with a readable message.

## Deployment (manual – must be done by you)
**Recommended (free, no card): one deployment on Streamlit Community Cloud.** The Streamlit app starts the FastAPI service
(`api/main.py`) in a background thread when no external API address is configured, and still calls it over HTTP (`POST /predict`,
`GET /model-info`). Nothing else has to be hosted.
1. **GitHub**: push the project (`git add .`, `git commit`, `git push`). Required files: `streamlit_app/` (with its `requirements.txt`), `api/`,
   `adult_utils.py`, and `models/best_model.joblib`, `models/model_info.json`, `models/choices.json`.
2. **Streamlit Community Cloud** (share.streamlit.io): sign in with GitHub → *Create app* → pick your repo, branch `main`,
   **main file path `streamlit_app/app.py`**. Under *Advanced settings* choose **Python 3.12**. Do not add an `API_URL` secret.
3. Click *Deploy* and wait for the build. Open the app link, press *Predict income*, and check the sidebar metrics and the top-5 table.
4. Put the app link in your report. The first load after idle can be slow (the app wakes up and starts the API).
**Optional – separate public API** (only if your teacher wants the API on its own URL): build the `Dockerfile` on any Docker host (Hugging Face Docker Space,
Render, Railway), then add the secret `API_URL = "https://<your-api-host>"` in Streamlit Cloud so the app uses it instead of the built-in one.
Hugging Face *Static* Spaces cannot run Python, and some hosts ask for a payment card for web services.
**Important after retraining:** `src/finalize.py` saves the TPOT pipeline (which contains TPOT helper objects). Run `python src/export_sklearn_only.py` afterwards:
it rebuilds the same model from plain scikit-learn parts, proves the predictions are identical, and overwrites `models/best_model.joblib` so the deployment does not need TPOT.
I could not deploy to your accounts, so **no live link exists until you do it**.

## Troubleshooting
- `ModuleNotFoundError: pkg_resources` when running `src/automl_tpot.py` or loading `models/tpot_pipeline.joblib` → `pip install "setuptools<81"` (needed by TPOT's `stopit`; not needed for the API/Streamlit).
- `Cannot reach the API` in Streamlit → start uvicorn first, or check the `API_URL` secret (no trailing path).
- `ModuleNotFoundError: adult_utils` when loading the model → run commands from the project root.
- Unpickling errors → use the same scikit-learn/tpot versions as `requirements.txt`.
- 422 from `/predict` → a category spelling or number range is invalid; see the `detail` message.
- Port busy → change `--port`.
