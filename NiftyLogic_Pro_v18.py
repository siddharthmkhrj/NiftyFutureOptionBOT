"""
NiftyLogic_Pro_v18.py — NiftyEdge Live Signal Bot v18
━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━━
Key fixes vs v16:
  ✅ Real bw_ratio computed from candle data (was hardcoded 1.2)
  ✅ Real RSI computed from 3-min data     (was hardcoded 50.0)
  ✅ ema_spread = (EMA9-EMA20)/EMA20 matching training script exactly
  ✅ Dual CE + PE brains (separate models, not inverted CE prob for PE)
  ✅ ORB breakout now also checks EMA9 gate (same as rejection entries)
  ✅ All feature engineering via shared nifty_features.py

Unchanged from v16 (as per hard constraint):
  ✅ Angel One SmartAPI integration — NOT modified
  ✅ Telegram message formatting    — NOT modified
  ✅ All credentials and config     — NOT modified
"""

import os
import time
import joblib
import pyotp
import requests
import pandas as pd
import numpy as np
from datetime import datetime, timedelta
from logzero import logger
from SmartApi import SmartConnect

from nifty_features import compute_rsi, build_features_live, FEATURE_NAMES

# ══════════════════════════════════════════════════════════════════
# ① CONFIG & CREDENTIALS  (unchanged)
# ══════════════════════════════════════════════════════════════════
TEST_MODE       = False         # 🛑 CHANGE TO False AT 09:10 AM 🛑
TEST_DAYS_AGO   = 0           # 1 for April 1st, 3 for March 30th
SIGNAL_PROB     = 0.30         # Minimum ML probability to allow a signal
HIGH_CONVICTION = 0.50         # 🔥 Threshold for strong signals
COOLDOWN_MINS   = 10

API_KEY     = "E5foYdNY"
CLIENT_CODE = "S56245410"
PASSWORD    = "0823"
TOTP_KEY    = "DKNUOKULIJYMUU4C4FG4IWRGW4"

# Telegram Configuration  (unchanged)
BOT_TOKEN = "8611530881:AAEz2QWXAKfBlGwV2aie8YCdhrxvJmnF7Zg"
CHAT_ID   = "7873487225"
#TELEGRAM_CHANNEL = "@niftyedge_trader"

NIFTY_TOKEN   = "99926000"
MODEL_CE_PATH = "nifty_ce_brain_v18.pkl"   # CE (bullish) brain
MODEL_PE_PATH = "nifty_pe_brain_v18.pkl"   # PE (bearish) brain


# ══════════════════════════════════════════════════════════════════
# ② TELEGRAM FORMATTING ENGINE  (unchanged)
# ══════════════════════════════════════════════════════════════════

def send_telegram(text):
    """Sends to private CHAT_ID (channel line preserved, commented out)"""
    url = f"https://api.telegram.org/bot{BOT_TOKEN}/sendMessage"
    #targets = [CHAT_ID, TELEGRAM_CHANNEL]
    targets = [CHAT_ID]
    for target in targets:
        try:
            requests.post(
                url,
                data={"chat_id": target, "text": text, "parse_mode": "HTML"},
                timeout=8
            )
        except Exception as e:
            logger.error(f"Telegram Error for {target}: {e}")


def send_startup_msg():
    msg = (
        "⚡️ <b>NiftyLogic Pro v18.0 Started</b>\n"
        "━━━━━━━━━━━━━━━━━━━━\n"
        "✅ Angel One  : Connected\n"
        "✅ Telegram   : Dual-Sync Active\n"
        "✅ Heartbeat  : Terminal Live\n"
        "✅ WebSocket  : Live\n"
        "✅ Expiry     : Tuesday (Nifty 50 weekly)\n"
        "✅ CE Brain   : Loaded\n"
        "✅ PE Brain   : Loaded\n"
        "⚠️ <b>IMPORTANT NOTE:</b>\n"
        "We are NOT SEBI registered. This bot is for educational purpose only.\n"
        "Trading in options involves substantial risk."
    )
    send_telegram(msg)


def check_candle_pattern(o, h, l, c):
    """Unchanged candle pattern logic from v16"""
    body   = abs(c - o)
    u_wick = h - max(o, c)
    l_wick = min(o, c) - l
    if l_wick > (1.5 * body) and u_wick < body: return "BULL_REJECTION"
    if u_wick > (1.5 * body) and l_wick < body: return "BEAR_REJECTION"
    return "NEUTRAL"


# ══════════════════════════════════════════════════════════════════
# ③ FEATURE CALCULATION FOR LIVE CANDLE
# ══════════════════════════════════════════════════════════════════

def compute_live_features(df5: pd.DataFrame, rsi_series: pd.Series, idx: int):
    """
    Wrapper around nifty_features.build_features_live()
    df5 must have columns: open, high, low, close, ema9, ema20
    """
    return build_features_live(df5, rsi_series, idx)


# ══════════════════════════════════════════════════════════════════
# ④ MAIN ENGINE
# ══════════════════════════════════════════════════════════════════

def main():
    try:
        # ── Load dual brains ──────────────────────────────────────
        ce_brain = joblib.load(MODEL_CE_PATH)
        pe_brain = joblib.load(MODEL_PE_PATH)
        logger.info("✅ CE and PE brains loaded")

        # ── Angel One session (unchanged) ─────────────────────────
        api = SmartConnect(api_key=API_KEY)
        api.generateSession(CLIENT_CODE, PASSWORD, pyotp.TOTP(TOTP_KEY).now())

        send_startup_msg()

        last_signal_time = datetime.min
        orb_high, orb_low = 0, 0

        target_date = (
            datetime.now() - timedelta(days=TEST_DAYS_AGO if TEST_MODE else 0)
        ).strftime('%Y-%m-%d')
        print(f"🚀 Monitoring Started for: {target_date}")

        while True:
            # ── Fetch 3-min candles (for RSI) ─────────────────────
            res_3m = api.getCandleData({
                "exchange":    "NSE",
                "symboltoken": NIFTY_TOKEN,
                "interval":    "THREE_MINUTE",
                "fromdate":    f"{target_date} 09:15",
                "todate":      f"{target_date} 15:30"
            })

            # ── Fetch 5-min candles (for signals) ─────────────────
            res_5m = api.getCandleData({
                "exchange":    "NSE",
                "symboltoken": NIFTY_TOKEN,
                "interval":    "FIVE_MINUTE",
                "fromdate":    f"{target_date} 09:15",
                "todate":      f"{target_date} 15:30"
            })

            if not (res_3m.get('status') and res_5m.get('status')):
                logger.warning("API returned no data. Retrying...")
                time.sleep(5)
                continue

            # ── Build 3-min DataFrame and compute RSI ──────────────
            df3 = pd.DataFrame(res_3m['data'], columns=['ts', 'o', 'h', 'l', 'c', 'v'])
            df3[['o', 'h', 'l', 'c']] = df3[['o', 'h', 'l', 'c']].astype(float)
            rsi_series = compute_rsi(df3['c'], period=14).dropna()

            # ── Build 5-min DataFrame with EMAs ───────────────────
            df5 = pd.DataFrame(res_5m['data'], columns=['ts', 'o', 'h', 'l', 'c', 'v'])
            df5[['o', 'h', 'l', 'c']] = df5[['o', 'h', 'l', 'c']].astype(float)

            # Rename to match nifty_features expected columns
            df5.rename(columns={'o': 'open', 'h': 'high', 'l': 'low', 'c': 'close'}, inplace=True)

            # EMA9 and EMA20 on 5-min close (same as training)
            df5['ema9']  = df5['close'].ewm(span=9,  adjust=False).mean()
            df5['ema20'] = df5['close'].ewm(span=20, adjust=False).mean()

            # ── Heartbeat ─────────────────────────────────────────
            current_p = df5.iloc[-1]['close']
            print(
                f"📡 {datetime.now().strftime('%H:%M:%S')} | "
                f"Nifty: {current_p:.0f} | "
                f"RSI: {rsi_series.iloc[-1]:.1f} | "
                f"Scanning...",
                end='\r'
            )

            # ── ORB: first 3 candles of 5-min = first 15 mins ─────
            if orb_high == 0 and len(df5) >= 3:
                orb_high = df5.iloc[0:3]['high'].max()
                orb_low  = df5.iloc[0:3]['low'].min()
                orb_msg = (
                    "<b>NiftyLogic Pro v18.0</b>\n"
                    "━━━━━━━━━━━━━━\n"
                    "Today's 15 min high and low\n"
                    f"🔼 High: {orb_high:.0f}\n"
                    f"🔽 Low: {orb_low:.0f}"
                )
                send_telegram(orb_msg)

            # ── Signal scan ───────────────────────────────────────
            # Start from candle index 3 (after ORB) with enough EMA warmup
            scan_start = max(3, 20)  # need 20 candles for EMA20 to stabilise

            for i in range(scan_start, len(df5)):
                row  = df5.iloc[i]
                prev = df5.iloc[i - 1]

                pattern = check_candle_pattern(
                    row['open'], row['high'], row['low'], row['close']
                )

                # ── Build real feature vector ──────────────────────
                features = compute_live_features(df5, rsi_series, i)
                if features is None:
                    continue

                # ── CE probability (bullish brain) ─────────────────
                ce_prob = ce_brain.predict_proba([features])[0][1]
                # ── PE probability (bearish brain) ─────────────────
                pe_prob = pe_brain.predict_proba([features])[0][1]

                sig_type, tag, prob = None, "", 0.0

                # CE signal — must be above BOTH ema9 AND ema20
                if ce_prob > SIGNAL_PROB:
                    above_emas = row['close'] > row['ema9'] and row['close'] > row['ema20']
                    if pattern == "BULL_REJECTION" and above_emas:
                        sig_type, tag, prob = "CE", "REJECTION ENTRY", ce_prob
                    elif row['close'] > orb_high and row['close'] > row['open'] and above_emas:
                        sig_type, tag, prob = "CE", "ORB BREAKOUT", ce_prob

                # PE signal — must be below BOTH ema9 AND ema20
                if sig_type is None and pe_prob > SIGNAL_PROB:
                    below_emas = row['close'] < row['ema9'] and row['close'] < row['ema20']
                    if pattern == "BEAR_REJECTION" and below_emas:
                        sig_type, tag, prob = "PE", "REJECTION ENTRY", pe_prob
                    elif row['close'] < orb_low and row['close'] < row['open'] and below_emas:
                        sig_type, tag, prob = "PE", "ORB BREAKOUT", pe_prob

                if sig_type:
                    # Timestamp handling (unchanged logic from v16)
                    clean_ts   = str(row['ts']).replace('+05:30', '')
                    current_ts = datetime.fromisoformat(clean_ts)

                    time_diff = (datetime.now() - current_ts).total_seconds()
                    if TEST_MODE or time_diff < 900:
                        if (current_ts - last_signal_time).total_seconds() > (COOLDOWN_MINS * 60):

                            # Strike calculation (unchanged from v16)
                            if sig_type == "CE":
                                strike = (round(row['close'] / 50) * 50) - 50
                            else:
                                strike = (round(row['close'] / 50) * 50) + 50

                            # High conviction check (unchanged from v16)
                            emoji  = "🔥" if prob >= HIGH_CONVICTION else ("🟢" if sig_type == "CE" else "🔴")
                            header = (
                                f"{emoji} STRONG BUY {sig_type}"
                                if prob >= HIGH_CONVICTION
                                else f"{emoji} BUY {sig_type}"
                            )

                            # RSI display value
                            rsi_display = rsi_series.iloc[-1] if len(rsi_series) > 0 else 50.0

                            # Telegram message (format unchanged from v16)
                            trade_msg = (
                                f"<b>NiftyLogic Pro v18.0</b>\n"
                                f"{header}\n"
                                "━━━━━━━━━━━━━━━━━━━━\n"
                                f"📅 {current_ts.strftime('%d %b %Y  %H:%M IST')}\n"
                                f"💹 Nifty Spot  ₹{row['close']:.0f}\n"
                                f"💹 Strike - {int(strike)}\n"
                                f"📊 AI Probability: {prob*100:.1f}%\n"
                                f"📈 RSI (3m): {rsi_display:.1f}\n"
                                f"Logic: {tag}\n"
                                "━━━━━━━━━━━━━━━━━━━━\n"
                                "⚠️ Not SEBI registered. For educational purpose only. Trade at your own risk."
                            )
                            send_telegram(trade_msg)
                            last_signal_time = current_ts

                            logger.info(
                                f"Signal sent | {sig_type} | {tag} | "
                                f"Spot: {row['close']:.0f} | "
                                f"Prob: {prob*100:.1f}% | "
                                f"RSI: {rsi_display:.1f}"
                            )

            if TEST_MODE:
                time.sleep(1)   # Fast simulation
            else:
                time.sleep(30)

    except Exception as e:
        logger.error(f"Critical Error: {e}")
        raise


if __name__ == "__main__":
    while True:
        try:
            main()
        except Exception as e:
            logger.error(f"Main Loop Crashed: {e}. Restarting in 15 seconds...")
            time.sleep(15)
