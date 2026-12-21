# src/inspect_data.py
import pandas as pd
from pathlib import Path

p = sorted(Path("data/raw").glob("E0_*.csv"))[-1]   # oldest file
df = pd.read_csv(p, encoding="latin-1")
print(p.name, df.shape)
print("first row:", df["Date"].iloc[0], "| last row:", df["Date"].iloc[-1])
print(list(df.columns))