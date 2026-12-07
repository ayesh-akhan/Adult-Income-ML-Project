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
| `models/best_model.joblib` | Saved full pipeline (preprocessing + classifier). `model_info.json` = test metrics + top-5 importance; `choices.json` = allowed category values |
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
A Streamlit app deployed online cannot reach `127.0.0.1` on your laptop, so the API must be hosted publicly first.
1. **GitHub**: create a repo, push this folder (`git init; git add .; git commit -m "adult income"; git remote add origin <url>; git push -u origin main`). Keep `models/best_model.joblib`, `model_info.json`, `choices.json` committed.
2. **API on Hugging Face Spaces (Docker)**: New Space → SDK *Docker* → upload `Dockerfile`, `requirements-api.txt`, `adult_utils.py`, `api/`, and the three files from `models/`. Add this header to the Space's `README.md`:
   ```
   ---
   title: Adult Income API
   sdk: docker
   app_port: 7860
   ---
   ```
   When built, test `https://<user>-<space>.hf.space/health` and `/docs`. (Render/Railway also work: build from the Dockerfile.)
3. **Streamlit Community Cloud** (share.streamlit.io): New app → your GitHub repo → main file `streamlit_app/app.py` (it uses `streamlit_app/requirements.txt`). In *Advanced settings → Secrets* add: `API_URL = "https://<user>-<space>.hf.space"`.
4. **Test**: open the app link, press *Predict income*, confirm the metrics sidebar and top-5 features appear. Put both links in your report. Free hosts sleep when idle – open the API URL first to wake it.
I could not perform these steps (no access to your accounts), so **no live links exist yet**.

## Troubleshooting
- `ModuleNotFoundError: pkg_resources` → `pip install "setuptools<81"` (needed by TPOT's `stopit`).
- `Cannot reach the API` in Streamlit → start uvicorn first, or check the `API_URL` secret (no trailing path).
- `ModuleNotFoundError: adult_utils` when loading the model → run commands from the project root.
- Unpickling errors → use the same scikit-learn/tpot versions as `requirements.txt`.
- 422 from `/predict` → a category spelling or number range is invalid; see the `detail` message.
- Port busy → change `--port`.
