from SmartApi import SmartConnect
import pyotp
import pandas as pd
from datetime import datetime, timedelta
import time
import os

# --- CONFIGURATION & CREDENTIALS ---
API_KEY     = "E5foYdNY"
CLIENT_ID   = "S56245410"
PASSWORD    = "0823"
TOTP_SECRET = "DKNUOKULIJYMUU4C4FG4IWRGW4"

# ── Change interval and filename here as needed ───────────────────
INTERVAL    = "THREE_MINUTE"          # ONE_MINUTE / THREE_MINUTE / FIVE_MINUTE
OUTPUT_FILE = "nifty_3min_24months.csv"   # your existing CSV filename
SYMBOL_TOKEN = "99926000"           # Nifty 50


def get_angel_session():
    """Logs in and returns a valid SmartApi session object."""
    smartApi = SmartConnect(api_key=API_KEY)
    try:
        totp = pyotp.TOTP(TOTP_SECRET).now()
        data = smartApi.generateSession(CLIENT_ID, PASSWORD, totp)
        if data['status']:
            print("✅ Login Successful!")
            return smartApi
        else:
            print(f"❌ Login Failed: {data.get('message')}")
            return None
    except Exception as e:
        print(f"❗ Error during login: {e}")
        return None


def get_last_date_in_csv(filepath):
    """
    Reads the last timestamp from existing CSV.
    Returns a datetime object or None if file doesn't exist.
    """
    if not os.path.exists(filepath):
        print(f"📂 File not found: {filepath} — will do fresh download")
        return None

    df = pd.read_csv(filepath, usecols=['timestamp'])
    if df.empty:
        return None

    # Parse last timestamp — handles both ISO format and +05:30 suffix
    last_ts_str = df['timestamp'].iloc[-1]
    last_ts_str = str(last_ts_str).replace('+05:30', '').strip()

    try:
        last_dt = pd.to_datetime(last_ts_str)
        print(f"📅 Last date in existing CSV: {last_dt}")
        return last_dt
    except Exception as e:
        print(f"⚠️ Could not parse last timestamp: {e}")
        return None


def download_range(smartApi, from_dt, to_dt, interval):
    """
    Downloads candle data in 30-day chunks between from_dt and to_dt.
    Returns a DataFrame of all downloaded rows.
    """
    all_data = []
    current_from = from_dt

    chunk_num = 0
    while current_from < to_dt:
        current_to = min(current_from + timedelta(days=30), to_dt)
        chunk_num += 1

        params = {
            "exchange":    "NSE",
            "symboltoken": SYMBOL_TOKEN,
            "interval":    interval,
            "fromdate":    current_from.strftime("%Y-%m-%d %H:%M"),
            "todate":      current_to.strftime("%Y-%m-%d %H:%M")
        }

        print(f"📥 Chunk {chunk_num}: {current_from.date()} → {current_to.date()}")

        response = smartApi.getCandleData(params)

        if response.get("status") and response.get("data"):
            rows = response["data"]
            all_data.extend(rows)
            print(f"   ✅ {len(rows)} candles received")
        else:
            print(f"   ⚠️ Error: {response.get('message', 'No data')}")

        current_from = current_to
        time.sleep(1)  # respect API rate limits

    if not all_data:
        return pd.DataFrame()

    df = pd.DataFrame(all_data, columns=['timestamp', 'open', 'high', 'low', 'close', 'volume'])
    return df


def append_new_data(smartApi):
    """
    Main function — checks last date in CSV and downloads only missing data.
    Appends new rows to existing file without duplicates.
    """
    last_dt = get_last_date_in_csv(OUTPUT_FILE)

    if last_dt is None:
        # Fresh download — last 24 months
        from_dt = datetime.now() - timedelta(days=730)
        print(f"🚀 Fresh download from {from_dt.date()} to today")
    else:
        # Append mode — start from 1 minute after last candle
        from_dt = last_dt + timedelta(minutes=1)
        print(f"🔄 Append mode — downloading from {from_dt} to today")

    to_dt = datetime.now()

    if from_dt >= to_dt:
        print("✅ CSV is already up to date. Nothing to download.")
        return

    # Download new data
    new_df = download_range(smartApi, from_dt, to_dt, INTERVAL)

    if new_df.empty:
        print("⚠️ No new data returned from API.")
        return

    print(f"\n📊 New rows downloaded: {len(new_df)}")

    if os.path.exists(OUTPUT_FILE):
        # Append to existing file
        existing_df = pd.read_csv(OUTPUT_FILE)
        print(f"📂 Existing rows in CSV: {len(existing_df)}")

        combined_df = pd.concat([existing_df, new_df], ignore_index=True)

        # Remove duplicates based on timestamp
        combined_df = combined_df.drop_duplicates(subset=['timestamp'])
        combined_df = combined_df.sort_values('timestamp').reset_index(drop=True)

        combined_df.to_csv(OUTPUT_FILE, index=False)
        print(f"✅ Appended! Total rows now: {len(combined_df)}")
    else:
        # Save as fresh file
        new_df = new_df.drop_duplicates(subset=['timestamp']).sort_values('timestamp')
        new_df.to_csv(OUTPUT_FILE, index=False)
        print(f"✅ Fresh file saved! Total rows: {len(new_df)}")

    print(f"🏁 Done! File saved: {OUTPUT_FILE}")


if __name__ == "__main__":
    session = get_angel_session()
    if session:
        append_new_data(session)
