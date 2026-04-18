"""
nifty_features.py — Shared Feature Engineering for NiftyEdge v18
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Single source of truth used by BOTH train_nifty_v18.py and NiftyLogic_Pro_v18.py
This guarantees identical feature calculation in training and live trading.

Features:
  gap_pct    — Gap % from previous close to current open
  ema_spread — (EMA9 - EMA20) / EMA20  [trend direction & strength]
  bw_ratio   — Body / Wick ratio        [candle structure]
  rsi        — RSI(14) on 3-min closes  [momentum]
  open, high, low, close                [raw OHLC]

Feature order (must never change after model is trained):
  [gap_pct, ema_spread, bw_ratio, rsi, open, high, low, close]
"""

import numpy as np
import pandas as pd

FEATURE_NAMES = ['gap_pct', 'ema_spread', 'bw_ratio', 'rsi', 'open', 'high', 'low', 'close']


# ──────────────────────────────────────────────────────────────────
# RSI CALCULATION
# ──────────────────────────────────────────────────────────────────

def compute_rsi(series: pd.Series, period: int = 14) -> pd.Series:
    """
    Standard Wilder RSI on any price series.
    Uses rolling mean (SMA-smoothed for simplicity & stability).
    Returns NaN for the first `period` rows.
    """
    delta = series.diff()
    gain = delta.where(delta > 0, 0.0).rolling(window=period).mean()
    loss = (-delta.where(delta < 0, 0.0)).rolling(window=period).mean()
    rs = gain / loss.replace(0, 0.001)
    return 100 - (100 / (1 + rs))


# ──────────────────────────────────────────────────────────────────
# FULL DATAFRAME FEATURE BUILDER  (used by training script)
# ──────────────────────────────────────────────────────────────────

def build_features_df(df5: pd.DataFrame, df3: pd.DataFrame) -> pd.DataFrame:
    """
    Builds a complete feature DataFrame from:
      df5 — 5-minute OHLC candles (resampled from 1-min)
      df3 — 3-minute OHLC candles (for RSI)

    Returns a DataFrame with columns = FEATURE_NAMES, index = timestamps.
    Rows with NaN are dropped.
    """
    df5 = df5.copy()
    df3 = df3.copy()

    # ── EMAs ──────────────────────────────────────────────────────
    df5['ema9']  = df5['close'].ewm(span=9,  adjust=False).mean()
    df5['ema20'] = df5['close'].ewm(span=20, adjust=False).mean()

    # ── Gap % ─────────────────────────────────────────────────────
    df5['gap_pct'] = (
        (df5['open'] - df5['close'].shift(1)) / df5['close'].shift(1)
    ) * 100

    # ── EMA Spread ────────────────────────────────────────────────
    # Formula: (EMA9 - EMA20) / EMA20
    # Positive = bullish bias, Negative = bearish bias
    df5['ema_spread'] = (df5['ema9'] - df5['ema20']) / df5['ema20']

    # ── Body / Wick Ratio ─────────────────────────────────────────
    df5['body']     = abs(df5['close'] - df5['open'])
    total_range     = df5['high'] - df5['low']
    df5['wick']     = (total_range - df5['body']).clip(lower=0)
    df5['bw_ratio'] = df5['body'] / df5['wick'].replace(0, 0.001)

    # ── RSI on 3-min closes ───────────────────────────────────────
    df3 = df3.copy()
    df3['rsi'] = compute_rsi(df3['close'], period=14)

    # ── Merge RSI onto 5-min candles ──────────────────────────────
    # merge_asof aligns 3-min RSI to the nearest preceding 5-min timestamp
    # This avoids losing rows that plain .join() would drop
    df5_reset  = df5.reset_index()
    df3_reset  = df3[['rsi']].reset_index()

    # Ensure datetime dtype for merge_asof
    df5_reset['timestamp'] = pd.to_datetime(df5_reset['timestamp'])
    df3_reset['timestamp'] = pd.to_datetime(df3_reset['timestamp'])

    df5_reset = df5_reset.sort_values('timestamp')
    df3_reset = df3_reset.sort_values('timestamp')

    merged = pd.merge_asof(
        df5_reset,
        df3_reset,
        on='timestamp',
        direction='backward'
    ).set_index('timestamp')

    # ── Select & clean ────────────────────────────────────────────
    merged = merged[FEATURE_NAMES].dropna()
    return merged


# ──────────────────────────────────────────────────────────────────
# SINGLE-ROW FEATURE BUILDER  (used by live bot)
# ──────────────────────────────────────────────────────────────────

def build_features_live(
    df_5m: pd.DataFrame,
    rsi_3m_series: pd.Series,
    row_idx: int
) -> list:
    """
    Builds a single feature vector for live inference.

    Args:
        df_5m         — DataFrame with columns: open, high, low, close, ema9, ema20
                        Must have at least (row_idx + 1) rows.
        rsi_3m_series — pd.Series of RSI values aligned to 5-min timestamps
                        (use compute_rsi on 3-min closes, then resample/ffill)
        row_idx       — Index of the candle to build features for

    Returns:
        List of 8 floats in FEATURE_NAMES order, or None if data insufficient.
    """
    if row_idx < 1:
        return None

    row  = df_5m.iloc[row_idx]
    prev = df_5m.iloc[row_idx - 1]

    # gap_pct
    gap_pct = ((row['open'] - prev['close']) / prev['close']) * 100

    # ema_spread  — (EMA9 - EMA20) / EMA20
    ema_spread = (row['ema9'] - row['ema20']) / row['ema20']

    # bw_ratio
    body      = abs(row['close'] - row['open'])
    wick      = max((row['high'] - row['low']) - body, 0)
    bw_ratio  = body / max(wick, 0.001)

    # rsi — take the latest available RSI value
    rsi_val = float(rsi_3m_series.iloc[-1]) if len(rsi_3m_series) > 0 else 50.0

    return [
        gap_pct,
        ema_spread,
        bw_ratio,
        rsi_val,
        float(row['open']),
        float(row['high']),
        float(row['low']),
        float(row['close']),
    ]
