"""
train_nifty_v18.py — NiftyEdge Structural Alpha Brain v18
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Trains TWO separate XGBoost models:
  • nifty_ce_brain_v18.pkl  — CE (bullish) signal classifier
  • nifty_pe_brain_v18.pkl  — PE (bearish) signal classifier

Why two models?
  A CE model trained on "+25 pt up moves" is NOT valid for PE signals.
  PE signals need a model trained on "-25 pt down moves" separately.
  Using CE probability for PE entries was the core flaw in v16/v17.

Key fixes vs v16:
  ✅ Chronological train/test split (no look-ahead leakage)
  ✅ merge_asof for RSI join (no silent row loss)
  ✅ ema_spread = (EMA9-EMA20)/EMA20 in BOTH training and live bot
  ✅ bw_ratio and rsi computed from real data (not hardcoded 1.2, 50.0)
  ✅ All feature engineering via shared nifty_features.py

CSV format expected:
  timestamp, open, high, low, close
  (no volume column required)
"""

import pandas as pd
import numpy as np
from xgboost import XGBClassifier
from sklearn.metrics import accuracy_score, classification_report
import joblib
import logging

from nifty_features import build_features_df, FEATURE_NAMES

# ── Logging ───────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s  %(levelname)s  %(message)s',
    datefmt='%H:%M:%S'
)
logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────
TARGET_MOVE_PTS  = 25    # Points Nifty must move to label as 1
TARGET_CANDLES   = 3     # How many 5-min candles ahead to check (= 15 mins)
TRAIN_SPLIT_FRAC = 0.80  # First 80% of dates = train, last 20% = test
MODEL_CE_PATH    = "nifty_ce_brain_v18.pkl"
MODEL_PE_PATH    = "nifty_pe_brain_v18.pkl"


# ══════════════════════════════════════════════════════════════════
# DATA LOADING
# ══════════════════════════════════════════════════════════════════

def load_data(path_1m: str, path_3m: str):
    """
    Loads 1-min and 3-min CSVs.
    Expected columns: timestamp, open, high, low, close
    """
    logger.info(f"Loading 1-min data from: {path_1m}")
    df1 = pd.read_csv(path_1m, parse_dates=['timestamp'])
    df1.set_index('timestamp', inplace=True)
    df1 = df1[['open', 'high', 'low', 'close']].sort_index()

    logger.info(f"Loading 3-min data from: {path_3m}")
    df3 = pd.read_csv(path_3m, parse_dates=['timestamp'])
    df3.set_index('timestamp', inplace=True)
    df3 = df3[['open', 'high', 'low', 'close']].sort_index()

    logger.info(f"  1-min rows: {len(df1):,}  |  Date range: {df1.index[0]} → {df1.index[-1]}")
    logger.info(f"  3-min rows: {len(df3):,}  |  Date range: {df3.index[0]} → {df3.index[-1]}")
    return df1, df3


# ══════════════════════════════════════════════════════════════════
# FEATURE + TARGET PREPARATION
# ══════════════════════════════════════════════════════════════════

def prepare_dataset(df1: pd.DataFrame, df3: pd.DataFrame):
    """
    1. Resamples 1-min → 5-min
    2. Builds features via shared nifty_features.build_features_df()
    3. Creates dual targets:
         target_ce = 1 if close moves UP   >= TARGET_MOVE_PTS in next TARGET_CANDLES candles
         target_pe = 1 if close moves DOWN >= TARGET_MOVE_PTS in next TARGET_CANDLES candles
    4. Returns X, y_ce, y_pe all with matching index
    """
    logger.info("Resampling 1-min → 5-min...")
    df5 = df1.resample('5min').agg({
        'open':  'first',
        'high':  'max',
        'low':   'min',
        'close': 'last'
    }).dropna()

    logger.info("Building features via nifty_features.py...")
    X = build_features_df(df5, df3)

    logger.info("Defining CE and PE targets...")
    # Align 5-min close with X's index (post-dropna alignment)
    close_aligned = df5['close'].reindex(X.index)

    future_close = close_aligned.shift(-TARGET_CANDLES)

    y_ce = (future_close > (close_aligned + TARGET_MOVE_PTS)).astype(int)
    y_pe = (future_close < (close_aligned - TARGET_MOVE_PTS)).astype(int)

    # Drop last TARGET_CANDLES rows where future_close is NaN
    valid_mask = future_close.notna()
    X    = X[valid_mask]
    y_ce = y_ce[valid_mask]
    y_pe = y_pe[valid_mask]

    logger.info(f"  Total samples  : {len(X):,}")
    logger.info(f"  CE positives   : {y_ce.sum():,} ({y_ce.mean()*100:.1f}%)")
    logger.info(f"  PE positives   : {y_pe.sum():,} ({y_pe.mean()*100:.1f}%)")
    return X, y_ce, y_pe


# ══════════════════════════════════════════════════════════════════
# CHRONOLOGICAL TRAIN / TEST SPLIT
# ══════════════════════════════════════════════════════════════════

def chronological_split(X: pd.DataFrame, y: pd.Series, split_frac: float = 0.80):
    """
    Splits by DATE — not by random shuffle.
    First split_frac of unique trading dates → train
    Remaining dates → test

    This prevents look-ahead leakage that random split causes on time-series data.
    """
    unique_dates = sorted(X.index.normalize().unique())
    split_idx    = int(len(unique_dates) * split_frac)
    cutoff_date  = unique_dates[split_idx]

    train_mask = X.index < cutoff_date
    test_mask  = X.index >= cutoff_date

    logger.info(f"  Train period: {unique_dates[0].date()} → {unique_dates[split_idx-1].date()}  ({train_mask.sum():,} rows)")
    logger.info(f"  Test  period: {cutoff_date.date()} → {unique_dates[-1].date()}  ({test_mask.sum():,} rows)")

    return (
        X[train_mask], X[test_mask],
        y[train_mask], y[test_mask]
    )


# ══════════════════════════════════════════════════════════════════
# MODEL TRAINING
# ══════════════════════════════════════════════════════════════════

def train_model(X_train, X_test, y_train, y_test, label: str) -> XGBClassifier:
    """
    Trains a single XGBoost binary classifier.
    label = "CE" or "PE" (used only for logging)
    """
    pos_weight = max(1, int((y_train == 0).sum() / max((y_train == 1).sum(), 1)))
    logger.info(f"  [{label}] scale_pos_weight = {pos_weight}  (class balance adjustment)")

    model = XGBClassifier(
        n_estimators      = 200,
        max_depth         = 4,
        learning_rate     = 0.05,
        subsample         = 0.8,
        colsample_bytree  = 0.8,
        objective         = 'binary:logistic',
        eval_metric       = 'logloss',
        scale_pos_weight  = pos_weight,
        random_state      = 42,
        n_jobs            = -1
    )

    logger.info(f"  [{label}] Training XGBoost on {len(X_train):,} samples...")
    model.fit(
        X_train, y_train,
        eval_set=[(X_test, y_test)],
        verbose=False
    )

    y_pred = model.predict(X_test)
    acc    = accuracy_score(y_test, y_pred)
    logger.info(f"  [{label}] Test Accuracy: {acc:.2%}")
    print(f"\n── {label} Classification Report ──")
    print(classification_report(y_test, y_pred, zero_division=0))

    # Feature importance
    importance = dict(zip(FEATURE_NAMES, model.feature_importances_))
    print(f"── {label} Feature Importance ──")
    for feat, score in sorted(importance.items(), key=lambda x: -x[1]):
        bar = "█" * int(score * 40)
        print(f"  {feat:<12} {score:.4f}  {bar}")

    return model


# ══════════════════════════════════════════════════════════════════
# MAIN
# ══════════════════════════════════════════════════════════════════

def train_alpha_brain(path_1m: str, path_3m: str):
    try:
        # ── Load ──────────────────────────────────────────────────
        df1, df3 = load_data(path_1m, path_3m)

        # ── Features + Targets ────────────────────────────────────
        X, y_ce, y_pe = prepare_dataset(df1, df3)

        # ── Train CE Brain ────────────────────────────────────────
        logger.info("\n🧠 Training CE Brain (bullish move predictor)...")
        X_train, X_test, y_train, y_test = chronological_split(X, y_ce, TRAIN_SPLIT_FRAC)
        ce_model = train_model(X_train, X_test, y_train, y_test, label="CE")
        joblib.dump(ce_model, MODEL_CE_PATH)
        logger.info(f"✅ CE Brain saved → {MODEL_CE_PATH}")

        # ── Train PE Brain ────────────────────────────────────────
        logger.info("\n🧠 Training PE Brain (bearish move predictor)...")
        X_train, X_test, y_train, y_test = chronological_split(X, y_pe, TRAIN_SPLIT_FRAC)
        pe_model = train_model(X_train, X_test, y_train, y_test, label="PE")
        joblib.dump(pe_model, MODEL_PE_PATH)
        logger.info(f"✅ PE Brain saved → {MODEL_PE_PATH}")

        logger.info("\n🎯 Training complete. Both brains are ready for NiftyLogic_Pro_v18.py")

    except FileNotFoundError as e:
        logger.error(f"CSV file not found: {e}")
        logger.error("Make sure nifty_1min_24months.csv and nifty_3min_24months.csv are in the same folder.")
    except Exception as e:
        logger.error(f"Training Error: {e}")
        raise


if __name__ == "__main__":
    train_alpha_brain(
        path_1m="nifty_1min_24months.csv",
        path_3m="nifty_3min_24months.csv"
    )
