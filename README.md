# football-edge

Premier League 1X2 probability forecasting — calibrated fair odds, backtested
against the bookmaker closing line. No betting advice; evaluation only.

## Pipeline

```
data/raw/*.csv            football-data.co.uk E0 season CSVs (gitignored)
   │  src/download.py
   ▼
data/processed/pl_matches.parquet      5,480 matches, 2012/13 → 2026/27
   │  src/features.py  (leakage-safe, point-in-time)
   ▼
data/processed/pl_features.parquet     56 features per match
   │
   ├── src/train_lgbm.py    LightGBM: no_odds / open_odds / close_odds
   ├── src/dixon_coles.py   Dixon-Coles (time decay, weekly refit)
   ├── src/dc_all.py        full-history rolling DC → stacking features
   ├── src/stack.py         LightGBM + DC probabilities
   ├── src/predict_fixtures.py  match-day predictions for upcoming fixtures
   └── src/api.py           FastAPI service over stored predictions
   ▼
src/compare.py            one backtest table, all models, same test window
```

## Reproduce

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install pandas numpy pyarrow scipy scikit-learn lightgbm matplotlib requests fastapi uvicorn httpx2

python src/download.py        # fetch 15 seasons
python src/clean.py           # → pl_matches.parquet
python src/features.py        # → pl_features.parquet
python src/dixon_coles.py     # → dc_test_predictions.parquet (test window)
python src/train_lgbm.py      # → lgbm_*_test_predictions.parquet
python src/dc_all.py          # → dc_all_predictions.parquet (2012→2026, ~10 min)
python src/stack.py           # → lgbm_stacked_test_predictions.parquet
python src/compare.py         # the table
```

Match-day use:

```bash
# refresh results + fixtures, then predict upcoming E0 fixtures
python src/download.py && python src/clean.py && python src/features.py
curl -sL -o data/raw/fixtures.csv https://www.football-data.co.uk/fixtures.csv
python src/predict_fixtures.py            # → predictions.parquet (today onward)
uvicorn src.api:app --reload              # http://127.0.0.1:8000/
```

## Evaluation protocol

- Train: matches before 2023-08-01. Validation (early stopping): 2022/23.
- Test: 1,300 matches from 2023-08-01 to 2026-12-21, never shuffled.
- Metrics: log loss (headline), Brier, accuracy, calibration bins.
- Benchmark: vig-free bookmaker closing line (AvgC for 2019+, Pinnacle PSC
  before), log loss 0.9685.

## Backtest (test window, log loss)

| model | log_loss | brier | accuracy |
|---|---|---|---|
| bookmaker_close | 0.9685 | 0.5759 | 0.5408 |
| bookmaker_open_B365 | 0.9740 | 0.5799 | 0.5338 |
| lgbm_stacked | 0.9804 | 0.5829 | 0.5346 |
| lgbm_close_odds | 0.9809 | 0.5821 | 0.5292 |
| lgbm_open_odds | 0.9842 | 0.5845 | 0.5308 |
| dixon_coles | 0.9886 | 0.5881 | 0.5215 |
| lgbm_no_odds | 1.0095 | 0.6019 | 0.5200 |
| base_rates | 1.0746 | 0.6505 | 0.4315 |
| uniform | 1.0986 | 0.6667 | 0.4315 |

## Notes

- Closing odds are only known at kickoff. `close_odds` and `stacked` variants
  are diagnostic ("can we match the market?"). Any live prediction must use
  `open_odds` or features available at prediction time.
- DC fits carry an L2 penalty (0.05) so early-season ratings stay finite when
  a team has played only a few matches.
