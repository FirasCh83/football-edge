# football-edge

Premier League 1X2 probability forecasting — calibrated fair odds, backtested
against the bookmaker closing line. No betting advice; evaluation only.

## Pipeline

```
data/raw/*.csv            football-data.co.uk E0 season CSVs (gitignored)
   │  src/download.py
   ▼
data/processed/pl_matches.parquet      5,470 matches, 2012/13 → 2026/27
   │  src/features.py  (leakage-safe, point-in-time)
   ▼
data/processed/pl_features.parquet     56 features per match
   │
   ├── src/train_lgbm.py    LightGBM: no_odds / open_odds / close_odds
   ├── src/dixon_coles.py   Dixon-Coles (time decay, weekly refit)
   ├── src/dc_all.py        full-history rolling DC → stacking features
   └── src/stack.py         LightGBM + DC probabilities
   ▼
src/compare.py            one backtest table, all models, same test window
```

## Reproduce

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install pandas numpy pyarrow scipy scikit-learn lightgbm matplotlib requests

python src/download.py        # fetch 15 seasons
python src/clean.py           # → pl_matches.parquet
python src/features.py        # → pl_features.parquet
python src/dixon_coles.py     # → dc_test_predictions.parquet (test window)
python src/train_lgbm.py      # → lgbm_*_test_predictions.parquet
python src/dc_all.py          # → dc_all_predictions.parquet (2012→2026, ~10 min)
python src/stack.py           # → lgbm_stacked_test_predictions.parquet
python src/compare.py         # the table
```

## Evaluation protocol

- Train: matches before 2023-08-01. Validation (early stopping): 2022/23.
- Test: 1,290 matches from 2023-08-01 to 2026-12-14, never shuffled.
- Metrics: log loss (headline), Brier, accuracy, calibration bins.
- Benchmark: vig-free bookmaker closing line (AvgC for 2019+, Pinnacle PSC
  before), log loss 0.9693.

## Notes

- Closing odds are only known at kickoff. `close_odds` and `stacked` variants
  are diagnostic ("can we match the market?"). Any live prediction must use
  `open_odds` or features available at prediction time.
- DC fits carry an L2 penalty (0.05) so early-season ratings stay finite when
  a team has played only a few matches.
