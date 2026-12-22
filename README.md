# football-edge

Premier League 1X2 probability forecasting — calibrated fair odds, backtested
against the bookmaker closing line. Analytics only; not betting advice.

## Pipeline

```
data/raw/*.csv            football-data.co.uk E0 season CSVs (gitignored)
   │  src/download.py
   ▼
data/processed/pl_matches.parquet      5,480 matches, 2012/13 → 2026/27
   │  src/features.py  (leakage-safe, point-in-time)
   ▼
data/processed/pl_features.parquet     50 features per match
   │
   ├── src/train_lgbm.py    LightGBM: no_odds / open_odds / close_odds
   ├── src/dixon_coles.py   Dixon-Coles (time decay, weekly refit)
   ├── src/dc_all.py        full-history rolling DC → stacking features (incremental)
   ├── src/stack.py         LightGBM + DC probabilities (backtest)
   ├── src/model.py         production models: odds stacked + no-odds fallback
   ├── src/evaluate_markets.py  DC-derived O/U 2.5, BTTS, top scoreline backtest
   ├── src/predict_fixtures.py  match-day predictions for upcoming fixtures
   ├── src/settle.py        grade stored snapshots against results
   ├── src/refresh.py       daily refresh: results → features → predict → settle
   └── src/api.py           FastAPI service over stored predictions
   ▼
src/compare.py            one backtest table, all models, same test window
```

## Reproduce

```bash
python -m venv .venv && source .venv/Scripts/activate
pip install pandas numpy pyarrow scipy scikit-learn lightgbm matplotlib requests fastapi uvicorn httpx2 pytest

python src/download.py        # fetch 15 seasons
python src/clean.py           # → pl_matches.parquet
python src/features.py        # → pl_features.parquet
python src/dixon_coles.py     # → dc_test_predictions.parquet (test window)
python src/train_lgbm.py      # → lgbm_*_test_predictions.parquet
python src/dc_all.py --full   # → dc_all_predictions.parquet (2012→now, ~10 min)
python src/stack.py           # → lgbm_stacked_test_predictions.parquet
python src/compare.py         # the table
python src/evaluate_markets.py  # DC O/U, BTTS, scoreline backtest
python src/model.py           # → models/stacked_*.txt + stacked_meta.json
```

Match-day use:

```bash
python src/refresh.py                    # refresh results + features + predict + settle
python src/refresh.py --dc               # also recompute full-history DC (~10 min)
python src/refresh.py --no-predict       # refresh data and settle only
python src/predict_fixtures.py --since 2026-12-26 --limit 20   # predict next N fixtures
uvicorn src.api:app --reload             # http://127.0.0.1:8000/
```

Fixture sources: football-data.co.uk `fixtures.csv` when fresh (includes
Bet365 opening odds), otherwise the openfootball/football.json schedule
(always current, no odds). Fixtures without odds automatically use the
no-odds model path (no-odds GBM blended 50/50 with Dixon-Coles).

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
| no_odds_blend (GBM+DC) | 0.9917 | 0.5909 | 0.5269 |
| lgbm_no_odds | 1.0095 | 0.6019 | 0.5200 |
| base_rates | 1.0746 | 0.6505 | 0.4315 |
| uniform | 1.0986 | 0.6667 | 0.4315 |

## Derived markets (Dixon-Coles score matrix, test window)

Weekly-refit DC score matrices give over/under 2.5, BTTS and top scoreline
probabilities. These are the model's own fair prices — the bookmaker's O/U
market is still the benchmark (lower log loss is better):

| market | model | benchmark |
|---|---|---|
| Over/Under 2.5 — log loss | 0.6856 | 0.6709 (closing AvgC) |
| Over/Under 2.5 — accuracy | 57.7% | 58.7% |
| BTTS — log loss | 0.6905 | 0.6815 (base rate) |
| Exact top scoreline hit rate | 11.1% | mean top-score probability 11.9% |

## API

| endpoint | what |
|---|---|
| `GET /` | dashboard (fixtures, probability bars, backtest chart, model info) |
| `GET /predictions` | upcoming fixtures: 1X2, fair odds, market, O/U 2.5, BTTS, top score |
| `GET /predictions/{home}/{away}` | one fixture, full row |
| `GET /fixtures/{home}/{away}/markets` | DC scoreline markets for one fixture |
| `GET /backtest` | model comparison table |
| `GET /models` | production model metadata |
| `GET /settled` | predictions graded against actual results |
| `GET /health` | liveness and artefact counts |

## Tests

```bash
PYTHONPATH=src pytest tests -q     # 12 tests: metrics, leakage, DC, fixtures, model, settle, API
```

## Notes

- Closing odds are only known at kickoff. `close_odds` and `stacked` variants
  are diagnostic ("can we match the market?"). Any live prediction must use
  `open_odds` or features available at prediction time.
- DC fits carry an L2 penalty (0.05) so early-season ratings stay finite when
  a team has played only a few matches.
- `prediction_history.parquet` keeps every pre-kickoff snapshot (audit trail);
  `settle.py` grades the last snapshot taken before kickoff, never a
  post-kickoff one.
- `predictions.parquet` covers the next 220 fixtures (through 2027-05-30)
  when only the openfootball schedule is available; those rows have no market
  comparison (`mkt_*` empty) and use `no_odds_dc_blend`.
