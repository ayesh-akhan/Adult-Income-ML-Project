"""FastAPI service: loads the saved pipeline once at start-up and exposes /predict."""
import json, os, sys
from pathlib import Path
from typing import Optional

import joblib, numpy as np, pandas as pd
from fastapi import FastAPI, HTTPException
from pydantic import BaseModel, Field, field_validator

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))                      # makes `adult_utils` importable (needed to unpickle the pipeline)
from adult_utils import INPUT_COLUMNS, CATEGORICAL  # noqa: E402

MODEL_PATH = Path(os.getenv("MODEL_PATH", ROOT / "models" / "best_model.joblib"))
model = joblib.load(MODEL_PATH)                                    # full pipeline: preprocessing + classifier
info = json.load(open(ROOT / "models" / "model_info.json"))
choices = json.load(open(ROOT / "models" / "choices.json"))

app = FastAPI(title="Adult Income Prediction API", version="1.0",
              description="Predicts whether annual income exceeds $50K (Adult/Census Income dataset).")


class Person(BaseModel):
    """Input schema. Pydantic validates types and ranges BEFORE the model sees anything."""
    age: int = Field(..., ge=17, le=100, examples=[39])
    workclass: Optional[str] = Field(None, examples=["State-gov"])
    education_num: int = Field(..., ge=1, le=16, description="1=Preschool ... 9=HS-grad ... 13=Bachelors ... 16=Doctorate", examples=[13])
    marital_status: str = Field(..., examples=["Never-married"])
    occupation: Optional[str] = Field(None, examples=["Adm-clerical"])
    relationship: str = Field(..., examples=["Not-in-family"])
    race: str = Field(..., examples=["White"])
    sex: str = Field(..., examples=["Male"])
    capital_gain: int = Field(0, ge=0, le=99999, examples=[2174])
    capital_loss: int = Field(0, ge=0, le=4356, examples=[0])
    hours_per_week: int = Field(..., ge=1, le=99, examples=[40])
    native_country: Optional[str] = Field(None, examples=["United-States"])

    @field_validator("workclass", "marital_status", "occupation", "relationship", "race", "sex", "native_country")
    @classmethod
    def must_be_known_category(cls, v, info_):
        if v is None:
            return v
        col = info_.field_name.replace("_", "-")
        if v not in choices[col]:
            raise ValueError(f"'{v}' is not a valid {col}. Allowed: {choices[col]}")
        return v


class Prediction(BaseModel):
    prediction: int
    income_class: str
    message: str
    probability_over_50k: float


@app.get("/health")
def health():
    return {"status": "ok", "model": info["model_name"]}


@app.get("/model-info")
def model_info():
    """Test metrics, top-5 permutation importances and the allowed category values (used by Streamlit)."""
    return {**info, "choices": choices}


@app.post("/predict", response_model=Prediction)
def predict(person: Person):
    try:
        row = {col: getattr(person, col.replace("-", "_")) for col in INPUT_COLUMNS}
        # JSON null arrives as Python None, but scikit-learn's imputer only recognises NaN in text columns.
        row = {k: (np.nan if v is None else v) for k, v in row.items()}
        X = pd.DataFrame([row], columns=INPUT_COLUMNS)            # None -> NaN -> handled by the pipeline's imputer
        proba = float(model.predict_proba(X)[0, 1])
        pred = int(proba >= 0.5)
    except Exception as exc:                                       # unexpected model/pipeline failure
        raise HTTPException(status_code=500, detail=f"Prediction failed: {exc}")
    label = ">50K" if pred else "<=50K"
    msg = ("The model predicts this person earns MORE than $50,000 per year." if pred
           else "The model predicts this person earns $50,000 per year or LESS.")
    return Prediction(prediction=pred, income_class=label, message=msg, probability_over_50k=round(proba, 4))
