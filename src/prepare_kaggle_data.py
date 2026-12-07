"""Convert the Kaggle 'Adult Income Prediction Dataset' CSV into the format this project expects.
Usage:  python src/prepare_kaggle_data.py path/to/downloaded.csv
Writes data/adult-all.csv (headerless, 15 columns, '?' for missing) and prints a sanity report."""
import sys
import pandas as pd

ORDER = ["age", "workclass", "fnlwgt", "education", "education-num", "marital-status", "occupation",
         "relationship", "race", "sex", "capital-gain", "capital-loss", "hours-per-week", "native-country", "income"]
ALIASES = {"educational-num": "education-num", "educational_num": "education-num", "education_num": "education-num",
           "gender": "sex", "marital_status": "marital-status", "capital_gain": "capital-gain",
           "capital_loss": "capital-loss", "hours_per_week": "hours-per-week", "native_country": "native-country",
           "class": "income", "salary": "income", "target": "income"}

df = pd.read_csv(sys.argv[1], skipinitialspace=True)
norm = lambda c: c.strip().lower().replace(".", "-").replace("_", "-")   # education.num -> education-num
ALIASES = {k.replace("_", "-"): v for k, v in ALIASES.items()}
df.columns = [ALIASES.get(norm(c), norm(c)) for c in df.columns]
missing_cols = [c for c in ORDER if c not in df.columns]
if missing_cols:
    sys.exit(f"Missing columns after renaming: {missing_cols}\nFound: {list(df.columns)}")
df = df[ORDER]
df["income"] = df["income"].astype(str).str.strip().str.rstrip(".")          # '>50K.' -> '>50K' (UCI test-file style)
df = df.fillna("?")
assert set(df["income"].unique()) <= {"<=50K", ">50K"}, f"Unexpected income labels: {df['income'].unique()}"
df.to_csv("data/adult-all.csv", header=False, index=False)
print("rows, cols:", df.shape, "| income counts:", df["income"].value_counts().to_dict())
print("'?' per column:", {c: int((df[c] == '?').sum()) for c in df.columns if (df[c] == '?').any()})
