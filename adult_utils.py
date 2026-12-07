"""
Shared code for the whole project (training, API, Streamlit).
Keeping data loading, feature engineering and the preprocessing pipeline in ONE
module guarantees that training and prediction use exactly the same steps.
"""
import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.model_selection import train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import FunctionTransformer, OneHotEncoder, StandardScaler

RANDOM_STATE = 42
DATA_PATH = "data/adult-all.csv"
RAW_COLUMNS = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status",
               "occupation", "relationship", "race", "sex", "capital-gain", "capital-loss",
               "hours-per-week", "native-country", "income"]

# Columns the model receives as INPUT (what the API / Streamlit form collects).
# Dropped on purpose: fnlwgt (census sampling weight, ~0 correlation with income) and
# education (a text duplicate of education-num).
INPUT_COLUMNS = ["age", "workclass", "education-num", "marital-status", "occupation", "relationship",
                 "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country"]
NUMERIC_BASE = ["age", "education-num", "capital-gain", "capital-loss", "hours-per-week"]
CATEGORICAL = ["workclass", "marital-status", "occupation", "relationship", "race", "sex", "native-country"]
DERIVED = ["net_capital", "has_capital_gain", "has_capital_loss"]


def load_data(path: str = DATA_PATH) -> pd.DataFrame:
    """Read the headerless CSV, turn '?' into NaN, and create a 0/1 target."""
    df = pd.read_csv(path, header=None, names=RAW_COLUMNS, na_values="?", skipinitialspace=True)
    df["target"] = df["income"].str.strip().str.startswith(">50K").astype(int)
    return df


def split_data(df: pd.DataFrame, test_size: float = 0.2):
    """Stratified 80/20 split. The test set is never used for fitting or model selection."""
    X, y = df[INPUT_COLUMNS], df["target"]
    return train_test_split(X, y, test_size=test_size, stratify=y, random_state=RANDOM_STATE)


def add_features(X: pd.DataFrame) -> pd.DataFrame:
    """Row-wise derived features (no statistics learned from data -> no leakage possible)."""
    X = X.copy()
    X["net_capital"] = X["capital-gain"] - X["capital-loss"]
    X["has_capital_gain"] = (X["capital-gain"] > 0).astype(int)
    X["has_capital_loss"] = (X["capital-loss"] > 0).astype(int)
    return X


def build_preprocessor(use_derived: bool = True) -> Pipeline:
    """Raw input DataFrame -> numeric matrix. Fit on TRAINING data only."""
    num_cols = NUMERIC_BASE + (DERIVED if use_derived else [])
    numeric = Pipeline([("impute", SimpleImputer(strategy="median")), ("scale", StandardScaler())])
    categorical = Pipeline([
        ("impute", SimpleImputer(strategy="constant", fill_value="Missing")),
        ("onehot", OneHotEncoder(handle_unknown="ignore", sparse_output=False)),
    ])
    ct = ColumnTransformer([("num", numeric, num_cols), ("cat", categorical, CATEGORICAL)],
                           verbose_feature_names_out=False)
    steps = ([("features", FunctionTransformer(add_features))] if use_derived else []) + [("columns", ct)]
    return Pipeline(steps)
