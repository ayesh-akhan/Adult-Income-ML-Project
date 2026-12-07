"""Step 1: Load the Adult Income dataset and run EDA. Saves figures to results/."""
import pandas as pd, numpy as np, matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt, seaborn as sns

COLS = ["age","workclass","fnlwgt","education","education-num","marital-status","occupation",
        "relationship","race","sex","capital-gain","capital-loss","hours-per-week","native-country","income"]
df = pd.read_csv("data/adult-all.csv", header=None, names=COLS, na_values="?", skipinitialspace=True)

print("SHAPE:", df.shape)
print("\nDTYPES:\n", df.dtypes)
print("\nMISSING VALUES:\n", df.isna().sum()[df.isna().sum() > 0])
print("\nDUPLICATE ROWS:", df.duplicated().sum())
print("\nTARGET DISTRIBUTION:\n", df["income"].value_counts(), "\n", df["income"].value_counts(normalize=True).round(4))
print("\nNUMERIC SUMMARY:\n", df.describe().T.round(2))
for c in ["workclass","occupation","native-country","sex","race","marital-status"]:
    print(f"\n{c}:\n", df[c].value_counts(dropna=False).head(8))
print("\nZERO capital-gain %:", round((df["capital-gain"]==0).mean()*100,2), " zero capital-loss %:", round((df["capital-loss"]==0).mean()*100,2))

df["target"] = (df["income"].str.strip().str.startswith(">50K")).astype(int)
num = ["age","fnlwgt","education-num","capital-gain","capital-loss","hours-per-week"]
cat = ["workclass","education","marital-status","occupation","relationship","race","sex","native-country"]

# Fig 1: target balance
fig, ax = plt.subplots(figsize=(5,4)); sns.countplot(x="income", data=df, ax=ax); ax.set_title("Target class balance")
for p in ax.patches: ax.annotate(int(p.get_height()), (p.get_x()+p.get_width()/2, p.get_height()), ha="center", va="bottom")
fig.tight_layout(); fig.savefig("results/01_target_balance.png", dpi=130); plt.close(fig)
# Fig 2: numeric histograms
fig, axes = plt.subplots(2,3, figsize=(13,7))
for a,c in zip(axes.ravel(), num): sns.histplot(df[c], bins=40, ax=a); a.set_title(c)
fig.tight_layout(); fig.savefig("results/02_numeric_distributions.png", dpi=130); plt.close(fig)
# Fig 3: numeric by income (boxplots)
fig, axes = plt.subplots(2,3, figsize=(13,7))
for a,c in zip(axes.ravel(), num): sns.boxplot(x="income", y=c, data=df, ax=a); a.set_title(c+" by income")
fig.tight_layout(); fig.savefig("results/03_numeric_by_income.png", dpi=130); plt.close(fig)
# Fig 4: categorical counts
fig, axes = plt.subplots(4,2, figsize=(14,18))
for a,c in zip(axes.ravel(), cat):
    order = df[c].value_counts().index[:12]; sns.countplot(y=c, data=df, order=order, ax=a); a.set_title(c)
fig.tight_layout(); fig.savefig("results/04_categorical_distributions.png", dpi=110); plt.close(fig)
# Fig 5: share earning >50K per category
fig, axes = plt.subplots(2,2, figsize=(14,10))
for a,c in zip(axes.ravel(), ["education","marital-status","occupation","sex"]):
    r = df.groupby(c)["target"].mean().sort_values(); r.plot.barh(ax=a); a.set_title(f"Share earning >50K by {c}")
fig.tight_layout(); fig.savefig("results/05_income_rate_by_category.png", dpi=110); plt.close(fig)
# Fig 6: correlation
fig, ax = plt.subplots(figsize=(7,6)); cm = df[num+["target"]].corr()
sns.heatmap(cm, annot=True, fmt=".2f", cmap="coolwarm", ax=ax); ax.set_title("Correlation (numeric + target)")
fig.tight_layout(); fig.savefig("results/06_correlation.png", dpi=130); plt.close(fig)
print("\nCORRELATION WITH TARGET:\n", cm["target"].sort_values(ascending=False).round(3))
print("\nRATE >50K by sex:\n", df.groupby("sex")["target"].mean().round(3))
print("\nRATE >50K by education-num:\n", df.groupby("education-num")["target"].mean().round(3))
print("\nMissing rows (any):", df.isna().any(axis=1).sum(), " education vs education-num consistent:", df.groupby("education")["education-num"].nunique().max()==1)
