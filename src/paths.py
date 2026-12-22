"""Shared paths and constants for the football-edge pipeline."""

from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
DATA = ROOT / "data"
RAW = DATA / "raw"
PROCESSED = DATA / "processed"
MODELS = ROOT / "models"

RAW.mkdir(parents=True, exist_ok=True)
PROCESSED.mkdir(parents=True, exist_ok=True)
MODELS.mkdir(parents=True, exist_ok=True)

MATCHES = PROCESSED / "pl_matches.parquet"
FEATURES = PROCESSED / "pl_features.parquet"
DC_ALL = PROCESSED / "dc_all_predictions.parquet"
PREDICTIONS = PROCESSED / "predictions.parquet"
PREDICTION_HISTORY = PROCESSED / "prediction_history.parquet"
RESULT_LOG = PROCESSED / "result_log.parquet"
MODEL_META = MODELS / "stacked_meta.json"

# Evaluation protocol
TEST_START = "2023-08-01"
VALID_START = "2022-08-01"

# Stacked model configuration (best_iteration chosen on 2022/23 validation)
N_ROUNDS = 75
# Blend weight for the no-odds fallback path: GBM * W + DC * (1 - W)
NO_ODDS_BLEND = 0.5
