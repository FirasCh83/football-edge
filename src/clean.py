
"""Merge raw season CSVs into one clean Premier League Parquet file."""

from pathlib import Path

import pandas as pd


RAW = Path("data/raw")
OUT = Path("data/processed/pl_matches.parquet")

KEEP = [
    "Date",
    "Time",
    "HomeTeam",
    "AwayTeam",
    "FTHG",
    "FTAG",
    "FTR",
    "HS",
    "AS",
    "HST",
    "AST",
    "B365H",
    "B365D",
    "B365A",
    "PSH",
    "PSD",
    "PSA",
    "PSCH",
    "PSCD",
    "PSCA",
    "AvgCH",
    "AvgCD",
    "AvgCA",
    "HxG",
    "AxG", 
]


# --- Load and merge season CSVs ---

frames = []

for file_path in sorted(RAW.glob("E0_*.csv")):
    df = pd.read_csv(file_path, encoding="latin-1")

    df = df[[col for col in KEEP if col in df.columns]].copy()
    df["season"] = file_path.stem.split("_")[1]

    frames.append(df)


df = pd.concat(frames, ignore_index=True)


# --- Data cleaning ---

df["date"] = pd.to_datetime(
    df["Date"],
    dayfirst=True,
    errors="coerce",
)

df = df.dropna(
    subset=["date", "HomeTeam", "AwayTeam", "FTR"]
)

df = df.rename(
    columns={
        "HomeTeam": "home",
        "AwayTeam": "away",
        "FTHG": "home_goals",
        "FTAG": "away_goals",
        "FTR": "result",
    }
)

df = df.drop(columns=["Date", "Time"])

df = df.sort_values(
    ["date", "home"]
).reset_index(drop=True)


# --- Sanity checks ---

print("Rows:", len(df))

print(
    "Date range:",
    df["date"].min().date(),
    "->",
    df["date"].max().date(),
)

print(
    "Duplicates:",
    df.duplicated(subset=["date", "home", "away"]).sum(),
)

print(
    "Result distribution:\n",
    df["result"].value_counts(normalize=True).round(3),
)

missing_values = df.isna().sum()
missing_values = missing_values[missing_values > 0]

print("Missing values:\n", missing_values)


# --- Export cleaned dataset ---

OUT.parent.mkdir(parents=True, exist_ok=True)

df.to_parquet(OUT, index=False)

print("Saved:", OUT)
