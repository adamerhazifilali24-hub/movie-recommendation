import pandas as pd

df = pd.read_csv("data/raw/top10K-TMDB-movies.csv")

print(df.head())
print(df.shape)
print(df.info())
print(df.isnull().sum())
print(df.duplicated().sum())
df = df.dropna(subset=["genre", "overview"], how="all").copy()

df["genre"] = df["genre"].fillna("")
df["overview"] = df["overview"].fillna("")

print(df.shape)
print(df.isnull().sum())
from pathlib import Path

Path("data/processed").mkdir(parents=True, exist_ok=True)

df.to_csv("data/processed/cleaned.csv", index=False)